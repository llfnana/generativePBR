from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from gendetail.diffusion.attention_bias import (
    MultiViewGridLayout,
    build_attention_biases_for_unet_scales,
    install_geometry_bias_processors,
    load_view_proj_matrices,
    load_world_pos_views,
    resize_world_pos_and_valid,
)
from gendetail.diffusion.pipeline import load_controlnet_img2img_pipeline, run_controlnet_img2img, torch_dtype_from_string
from gendetail.diffusion.uv_noise import create_uv_noise_texture, load_uv_grid_as_torch, project_uv_noise_to_latent_supersampled
from gendetail.utils.config import ensure_dir, load_config


def maybe_install_attention_bias(pipe, cfg: dict) -> None:
    att_cfg = cfg.get("attention_bias", {})
    if not att_cfg.get("enabled", False):
        return
    device = cfg["project"].get("device", "cuda")
    dtype = torch_dtype_from_string(cfg["project"].get("dtype", "float16"))
    rows = int(cfg["views"]["grid_rows"])
    cols = int(cfg["views"]["grid_cols"])
    n_views = rows * cols
    view_w, view_h = cfg["views"]["resolution"]
    local_h = int(view_h) // 8
    local_w = int(view_w) // 8
    layout = MultiViewGridLayout(rows, cols, [(i // cols, i % cols) for i in range(n_views)])
    world_pos_full, valid_full = load_world_pos_views(cfg["paths"]["render_dir"], n_views, device=device, dtype=torch.float32)
    world_pos_latent, valid_latent = resize_world_pos_and_valid(world_pos_full, valid_full, local_h, local_w)
    view_proj = load_view_proj_matrices(Path(cfg["paths"]["grid_dir"]) / "grid_meta.json", device=device, dtype=torch.float32)

    pts = world_pos_full[valid_full]
    bbox_diag = torch.linalg.norm(pts.amin(dim=0) - pts.amax(dim=0)).item() if pts.numel() else 1.0
    world_eps = float(att_cfg.get("world_eps", bbox_diag * float(att_cfg.get("world_eps_ratio", 0.005))))
    biases = build_attention_biases_for_unet_scales(
        world_pos_latent_base=world_pos_latent,
        valid_latent_base=valid_latent,
        view_proj_matrices=view_proj,
        layout=layout,
        scales=att_cfg.get("scales", [1, 2, 4]),
        world_eps=world_eps,
        pixel_radius=int(att_cfg.get("pixel_radius", 1)),
        bias_value=float(att_cfg.get("bias_value", 1.2)),
        max_dense_tokens=int(att_cfg.get("max_dense_tokens", 4096)),
        ndc_z_range=str(att_cfg.get("ndc_z_range", "zero_to_one")),
        dtype=dtype,
    )
    install_geometry_bias_processors(pipe.unet, biases, bias_scale=float(att_cfg.get("bias_scale", 1.0)))


def build_custom_uv_noise(cfg: dict, width: int, height: int) -> torch.Tensor:
    uv_cfg = cfg["uv_noise"]
    device = cfg["project"].get("device", "cuda")
    dtype = torch_dtype_from_string(cfg["project"].get("dtype", "float16"))
    grid_dir = Path(cfg["paths"]["grid_dir"])
    uv, mask = load_uv_grid_as_torch(grid_dir / "uv_grid.exr", device=device, dtype=dtype)
    noise_h, noise_w = uv_cfg.get("uv_noise_resolution", [1024, 1024])
    uv_noise = create_uv_noise_texture(
        channels=4,
        height=int(noise_h),
        width=int(noise_w),
        device=device,
        dtype=dtype,
        seed=int(uv_cfg.get("seed", 1234)),
    )
    return project_uv_noise_to_latent_supersampled(
        uv_buffer=uv,
        valid_mask=mask,
        uv_noise_texture=uv_noise,
        latent_h=height // 8,
        latent_w=width // 8,
        samples_per_axis=int(uv_cfg.get("samples_per_axis", 2)),
        flip_v=bool(uv_cfg.get("flip_v", True)),
        normalize=bool(uv_cfg.get("normalize", True)),
        background_seed=int(uv_cfg.get("background_seed", 5678)),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--mode", choices=["baseline", "uvnoise"], default="baseline")
    args = parser.parse_args()
    cfg = load_config(args.config)
    diff_cfg = cfg["diffusion"]
    grid_dir = Path(cfg["paths"]["grid_dir"])
    out_dir = ensure_dir(cfg["paths"]["diffusion_dir"])
    rgb_grid = Image.open(grid_dir / "rgb_grid.png").convert("RGB")
    normal_grid = Image.open(grid_dir / "normal_grid.png").convert("RGB")
    width = int(diff_cfg.get("width", rgb_grid.size[0]))
    height = int(diff_cfg.get("height", rgb_grid.size[1]))

    pipe = load_controlnet_img2img_pipeline(cfg)
    maybe_install_attention_bias(pipe, cfg)
    custom_noise = None
    if args.mode == "uvnoise":
        custom_noise = build_custom_uv_noise(cfg, width=width, height=height)

    out_path = out_dir / "enhanced_grid.png"
    image = run_controlnet_img2img(
        pipe=pipe,
        rgb_image=rgb_grid,
        normal_image=normal_grid,
        prompt=diff_cfg["prompt"],
        negative_prompt=diff_cfg.get("negative_prompt", ""),
        output_path=out_path,
        custom_noise=custom_noise,
        width=width,
        height=height,
        steps=int(diff_cfg.get("steps", 30)),
        strength=float(diff_cfg.get("strength", 0.52)),
        guidance_scale=float(diff_cfg.get("guidance_scale", 7.0)),
        tile_scale=float(diff_cfg.get("tile_scale", 0.60)),
        normal_scale=float(diff_cfg.get("normal_scale", 0.75)),
        control_guidance_start=float(diff_cfg.get("control_guidance_start", 0.0)),
        control_guidance_end=float(diff_cfg.get("control_guidance_end", 1.0)),
        seed=int(cfg["project"].get("seed", 1234)),
    )
    meta = {"mode": args.mode, "output": str(out_path), "config": diff_cfg}
    with open(out_dir / "run_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
