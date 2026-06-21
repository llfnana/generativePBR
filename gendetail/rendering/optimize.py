from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from gendetail.rendering.losses import masked_l1, masked_l2, reinhard_tonemap, total_variation
from gendetail.rendering.mesh import apply_asset_normalization, compute_vertex_normals, load_mesh_with_uv
from gendetail.rendering.nvdiffrast_renderer import NVDiffRasterPBR
from gendetail.utils.image_io import mask_erode, numpy01_to_pil


def load_image_tensor(path: str | Path, device: str | torch.device) -> torch.Tensor:
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr)[None].to(device=device, dtype=torch.float32)


def load_mask_tensor(path: str | Path, device: str | torch.device, erode_pixels: int = 0) -> torch.Tensor:
    arr = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    mask = arr > 0.5
    if erode_pixels > 0:
        mask = mask_erode(mask, erode_pixels)
    return torch.from_numpy(mask[None, :, :, None]).to(device=device)


def load_texture_or_default(path: str | Path | None, resolution: tuple[int, int], channels: int, default: float, device: str | torch.device) -> torch.Tensor:
    h, w = resolution
    if path is not None and Path(path).exists():
        img = Image.open(path).convert("RGB" if channels == 3 else "L").resize((w, h), Image.BICUBIC)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        if channels == 1:
            arr = arr[..., None]
        return torch.from_numpy(arr).to(device=device, dtype=torch.float32)
    return torch.full((h, w, channels), float(default), device=device, dtype=torch.float32)


def save_texture(path: str | Path, tex: torch.Tensor, channels: int) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = tex.detach().clamp(0, 1).cpu().numpy()
    if channels == 1:
        arr = arr[..., 0]
        Image.fromarray((arr * 255 + 0.5).astype(np.uint8), mode="L").save(path)
    else:
        Image.fromarray((arr * 255 + 0.5).astype(np.uint8), mode="RGB").save(path)


def read_camera_json(path: str | Path, device: str | torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    with open(path, "r", encoding="utf-8") as f:
        cam = json.load(f)
    w2c = torch.tensor(cam["world_to_clip"], device=device, dtype=torch.float32)
    cpos = torch.tensor(cam["camera_position"], device=device, dtype=torch.float32)
    return w2c, cpos


def optimize_material(cfg: dict[str, Any]) -> None:
    device = torch.device(cfg["project"].get("device", "cuda"))
    inv = cfg["inverse_rendering"]
    paths = cfg["paths"]
    render_dir = Path(paths["render_dir"])
    diff_dir = Path(paths["diffusion_dir"])
    inverse_dir = Path(paths["inverse_dir"])
    inverse_dir.mkdir(parents=True, exist_ok=True)

    rows = int(cfg["views"]["grid_rows"])
    cols = int(cfg["views"]["grid_cols"])
    n_views = rows * cols
    view_res = tuple(int(x) for x in cfg["views"]["resolution"])
    tex_res = tuple(int(x) for x in inv["texture_resolution"])

    mesh = load_mesh_with_uv(paths["asset_path"], device=device)
    mesh["vertices"] = apply_asset_normalization(mesh["vertices"], render_dir / "views.json")
    mesh["normals"] = compute_vertex_normals(mesh["vertices"], mesh["faces"])

    renderer = NVDiffRasterPBR(
        vertices=mesh["vertices"],
        faces=mesh["faces"],
        uvs=mesh["uvs"],
        normals=mesh["normals"],
        resolution=(view_res[1], view_res[0]),
        device=device,
    )

    targets = []
    masks = []
    cameras = []
    for i in range(n_views):
        enhanced = diff_dir / "enhanced_views" / f"enhanced_view_{i:03d}.png"
        if not enhanced.exists():
            # fallback: use original RGB if enhanced views are not split yet.
            enhanced = render_dir / f"view_{i:03d}" / "rgb.png"
        targets.append(load_image_tensor(enhanced, device))
        masks.append(load_mask_tensor(render_dir / f"view_{i:03d}" / "mask.png", device, int(inv.get("edge_erode_pixels", 4))))
        cameras.append(read_camera_json(render_dir / f"view_{i:03d}" / "camera.json", device))

    albedo_init = load_texture_or_default(paths.get("input_albedo"), tex_res, 3, 0.5, device)
    rough_init = load_texture_or_default(paths.get("input_roughness"), tex_res, 1, float(inv.get("roughness_init", 0.65)), device)
    height_init = torch.full((tex_res[0], tex_res[1], 1), 0.5, device=device, dtype=torch.float32)

    albedo_param = torch.nn.Parameter(torch.logit(albedo_init.clamp(1e-4, 1 - 1e-4)))
    rough_param = torch.nn.Parameter(torch.logit(rough_init.clamp(1e-4, 1 - 1e-4)))
    height_param = torch.nn.Parameter(torch.logit(height_init.clamp(1e-4, 1 - 1e-4)))

    params = []
    if inv.get("optimize_albedo", True):
        params.append({"params": [albedo_param], "lr": float(inv.get("lr_albedo", 0.02))})
    if inv.get("optimize_roughness", True):
        params.append({"params": [rough_param], "lr": float(inv.get("lr_roughness", 0.01))})
    if inv.get("optimize_height", True):
        params.append({"params": [height_param], "lr": float(inv.get("lr_height", 0.005))})
    if not params:
        raise ValueError("No optimizable texture parameters enabled")
    opt = torch.optim.Adam(params)

    iterations = int(inv.get("iterations", 1000))
    save_every = int(inv.get("save_every", 100))
    rough_min = float(inv.get("roughness_min", 0.2))
    rough_max = float(inv.get("roughness_max", 0.95))

    pbar = tqdm(range(iterations), desc="inverse-render")
    for it in pbar:
        vi = it % n_views
        w2clip, cpos = cameras[vi]
        target = targets[vi]
        mask = masks[vi]

        albedo = torch.sigmoid(albedo_param)
        rough01 = torch.sigmoid(rough_param)
        rough = rough_min + (rough_max - rough_min) * rough01
        height = torch.sigmoid(height_param)
        out = renderer.render(
            world_to_clip=w2clip,
            albedo_tex=albedo,
            roughness_tex=rough,
            height_tex=height if inv.get("optimize_height", True) else None,
            camera_pos_world=cpos,
            height_strength=float(inv.get("height_strength", 0.05)),
        )
        pred = reinhard_tonemap(out.color)
        valid_mask = mask * out.mask
        l1 = masked_l1(pred, target, valid_mask)
        l2 = masked_l2(pred, target, valid_mask)
        loss = float(inv.get("loss_l1", 1.0)) * l1 + float(inv.get("loss_l2", 0.2)) * l2
        loss = loss + float(inv.get("tv_albedo", 0.0005)) * total_variation(albedo)
        loss = loss + float(inv.get("tv_roughness", 0.001)) * total_variation(rough)
        loss = loss + float(inv.get("tv_height", 0.001)) * total_variation(height)
        loss = loss + float(inv.get("keep_albedo", 0.05)) * torch.mean(torch.abs(albedo - albedo_init))

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        pbar.set_postfix({"loss": f"{float(loss):.4f}", "view": vi})

        if (it + 1) % save_every == 0 or it == iterations - 1:
            save_texture(inverse_dir / "albedo.png", torch.sigmoid(albedo_param), 3)
            rough_save = rough_min + (rough_max - rough_min) * torch.sigmoid(rough_param)
            save_texture(inverse_dir / "roughness.png", rough_save, 1)
            save_texture(inverse_dir / "height.png", torch.sigmoid(height_param), 1)

    print(f"Saved textures to {inverse_dir}")
