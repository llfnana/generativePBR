from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F


@dataclass
class RenderOutput:
    color: torch.Tensor        # [1,H,W,3]
    mask: torch.Tensor         # [1,H,W,1]
    uv: torch.Tensor           # [1,H,W,2]
    normal: torch.Tensor       # [1,H,W,3]
    world_pos: torch.Tensor    # [1,H,W,3]


class NVDiffRasterPBR:
    """Small differentiable raster renderer for texture optimization.

    It intentionally implements a simple stable material model first:
        ambient + Lambert diffuse + simplified Blinn/GGX-like specular.

    This is not a full path tracer. It is a controllable inverse-texture
    renderer intended for recovering game-ready maps from enhanced views.
    """

    def __init__(
        self,
        vertices: torch.Tensor,
        faces: torch.Tensor,
        uvs: torch.Tensor,
        normals: torch.Tensor,
        resolution: tuple[int, int],
        device: str | torch.device = "cuda",
    ) -> None:
        try:
            import nvdiffrast.torch as dr
        except Exception as exc:  # pragma: no cover - optional GPU dependency
            raise ImportError("nvdiffrast is required: pip install git+https://github.com/NVlabs/nvdiffrast.git") from exc
        self.dr = dr
        self.device = torch.device(device)
        self.vertices = vertices.to(self.device, dtype=torch.float32)
        self.faces = faces.to(self.device, dtype=torch.int32)
        self.uvs = uvs.to(self.device, dtype=torch.float32)
        self.normals = F.normalize(normals.to(self.device, dtype=torch.float32), dim=-1, eps=1e-6)
        self.resolution = resolution
        self.ctx = dr.RasterizeCudaContext(device=self.device)

    def _clip_positions(self, world_to_clip: torch.Tensor) -> torch.Tensor:
        v = self.vertices
        ones = torch.ones((v.shape[0], 1), device=v.device, dtype=v.dtype)
        v4 = torch.cat([v, ones], dim=-1)
        clip = v4 @ world_to_clip.T
        return clip[None]

    @staticmethod
    def _sample_texture(dr: Any, tex: torch.Tensor, uv: torch.Tensor, boundary_mode: str = "repeat") -> torch.Tensor:
        # nvdiffrast texture expects texture [B,H,W,C], uv [B,H,W,2].
        if tex.ndim == 3:
            tex = tex[None]
        return dr.texture(tex.contiguous(), uv.contiguous(), filter_mode="linear", boundary_mode=boundary_mode)

    def render(
        self,
        world_to_clip: torch.Tensor,
        albedo_tex: torch.Tensor,
        roughness_tex: torch.Tensor | None = None,
        height_tex: torch.Tensor | None = None,
        light_dir_world: torch.Tensor | None = None,
        camera_pos_world: torch.Tensor | None = None,
        ambient: float = 0.35,
        diffuse_strength: float = 0.85,
        specular_strength: float = 0.10,
        height_strength: float = 0.0,
    ) -> RenderOutput:
        dr = self.dr
        h, w = self.resolution
        world_to_clip = world_to_clip.to(self.device, dtype=torch.float32)
        pos_clip = self._clip_positions(world_to_clip)
        rast, _ = dr.rasterize(self.ctx, pos_clip, self.faces, resolution=[h, w])

        uv, _ = dr.interpolate(self.uvs[None], rast, self.faces)
        nrm, _ = dr.interpolate(self.normals[None], rast, self.faces)
        wpos, _ = dr.interpolate(self.vertices[None], rast, self.faces)
        nrm = F.normalize(nrm, dim=-1, eps=1e-6)
        mask = (rast[..., 3:4] > 0).to(dtype=torch.float32)

        albedo = self._sample_texture(dr, albedo_tex, uv).clamp(0, 1)
        if roughness_tex is None:
            roughness = torch.full_like(albedo[..., :1], 0.65)
        else:
            roughness = self._sample_texture(dr, roughness_tex, uv)[..., :1].clamp(0.02, 1.0)

        # A deliberately conservative normal perturbation path. We keep it weak
        # because without tangents this is a screen-independent approximation.
        if height_tex is not None and height_strength > 0:
            # Sample neighbor heights in UV space to estimate a tangent-space-like bump.
            tex_h = height_tex.shape[0] if height_tex.ndim == 3 else height_tex.shape[1]
            tex_w = height_tex.shape[1] if height_tex.ndim == 3 else height_tex.shape[2]
            du = torch.tensor([1.0 / max(tex_w, 1), 0.0], device=self.device, dtype=uv.dtype)
            dv = torch.tensor([0.0, 1.0 / max(tex_h, 1)], device=self.device, dtype=uv.dtype)
            h0 = self._sample_texture(dr, height_tex, uv)[..., :1]
            hx = self._sample_texture(dr, height_tex, uv + du)[..., :1]
            hy = self._sample_texture(dr, height_tex, uv + dv)[..., :1]
            # Approximation: use screen x/y derivatives to gently perturb normals.
            bump = torch.cat([(h0 - hx), (h0 - hy), torch.zeros_like(h0)], dim=-1) * height_strength
            nrm = F.normalize(nrm + bump, dim=-1, eps=1e-6)

        if light_dir_world is None:
            light_dir_world = torch.tensor([0.35, -0.45, 0.82], device=self.device, dtype=torch.float32)
        light_dir_world = F.normalize(light_dir_world.to(self.device, dtype=torch.float32), dim=0, eps=1e-6)
        l = light_dir_world.view(1, 1, 1, 3)
        ndotl = (nrm * l).sum(dim=-1, keepdim=True).clamp_min(0.0)

        if camera_pos_world is None:
            camera_pos_world = torch.tensor([0.0, -2.5, 0.4], device=self.device, dtype=torch.float32)
        vdir = F.normalize(camera_pos_world.view(1, 1, 1, 3) - wpos, dim=-1, eps=1e-6)
        half_vec = F.normalize(vdir + l, dim=-1, eps=1e-6)
        ndoth = (nrm * half_vec).sum(dim=-1, keepdim=True).clamp_min(0.0)
        shininess = torch.lerp(torch.tensor(16.0, device=self.device), torch.tensor(128.0, device=self.device), 1.0 - roughness)
        spec = torch.pow(ndoth, shininess) * (1.0 - roughness) * specular_strength
        color = albedo * (ambient + diffuse_strength * ndotl) + spec
        color = color * mask
        return RenderOutput(color=color, mask=mask, uv=uv, normal=nrm, world_pos=wpos)
