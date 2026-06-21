from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from gendetail.utils.image_io import load_uv_mask_from_exr, read_exr


def create_uv_noise_texture(
    channels: int = 4,
    height: int = 1024,
    width: int = 1024,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.float16,
    seed: int = 1234,
) -> torch.Tensor:
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return torch.randn(1, channels, height, width, device=device, dtype=dtype, generator=generator)


def uv_to_grid(uv: torch.Tensor, flip_v: bool = True) -> torch.Tensor:
    u = uv[..., 0]
    v = uv[..., 1]
    x = u * 2.0 - 1.0
    y = (1.0 - v) * 2.0 - 1.0 if flip_v else v * 2.0 - 1.0
    return torch.stack([x, y], dim=-1)


def masked_normalize_noise(noise: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    mask_f = mask.to(dtype=noise.dtype)
    denom = mask_f.sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
    mean = (noise * mask_f).sum(dim=(2, 3), keepdim=True) / denom
    var = ((noise - mean) ** 2 * mask_f).sum(dim=(2, 3), keepdim=True) / denom
    std = torch.sqrt(var + eps)
    return (noise - mean) / std


def project_uv_noise_to_latent(
    uv_buffer: torch.Tensor,
    valid_mask: torch.Tensor,
    uv_noise_texture: torch.Tensor,
    latent_h: int,
    latent_w: int,
    flip_v: bool = True,
    normalize: bool = True,
    background_seed: int = 5678,
) -> torch.Tensor:
    device = uv_buffer.device
    dtype = uv_noise_texture.dtype
    b = uv_buffer.shape[0]
    if uv_noise_texture.shape[0] == 1:
        uv_noise_texture = uv_noise_texture.expand(b, -1, -1, -1)
    uv_chw = uv_buffer.permute(0, 3, 1, 2).to(dtype=torch.float32)
    uv_latent = F.interpolate(uv_chw, size=(latent_h, latent_w), mode="bilinear", align_corners=False)
    uv_latent = uv_latent.permute(0, 2, 3, 1).to(dtype=dtype)
    mask_chw = valid_mask[:, None].to(dtype=dtype)
    mask_latent = F.interpolate(mask_chw, size=(latent_h, latent_w), mode="nearest") > 0.5
    grid = uv_to_grid(uv_latent, flip_v=flip_v)
    projected = F.grid_sample(
        uv_noise_texture,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )
    generator = torch.Generator(device=device)
    generator.manual_seed(background_seed)
    white = torch.randn(projected.shape, device=device, dtype=dtype, generator=generator)
    projected = torch.where(mask_latent, projected, white)
    if normalize:
        projected = masked_normalize_noise(projected, mask_latent)
        projected = torch.where(mask_latent, projected, white)
    return projected


def project_uv_noise_to_latent_supersampled(
    uv_buffer: torch.Tensor,
    valid_mask: torch.Tensor,
    uv_noise_texture: torch.Tensor,
    latent_h: int,
    latent_w: int,
    samples_per_axis: int = 2,
    flip_v: bool = True,
    normalize: bool = True,
    background_seed: int = 5678,
) -> torch.Tensor:
    device = uv_buffer.device
    dtype = uv_noise_texture.dtype
    b, h, w, _ = uv_buffer.shape
    if uv_noise_texture.shape[0] == 1:
        uv_noise_texture = uv_noise_texture.expand(b, -1, -1, -1)

    scale_y = h / latent_h
    scale_x = w / latent_w
    yy = torch.arange(latent_h, device=device, dtype=torch.float32)
    xx = torch.arange(latent_w, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(yy, xx, indexing="ij")

    uv_chw = uv_buffer.permute(0, 3, 1, 2).to(dtype=torch.float32)
    mask_chw = valid_mask[:, None].to(dtype=torch.float32)

    noise_samples: list[torch.Tensor] = []
    mask_samples: list[torch.Tensor] = []
    k = int(samples_per_axis)
    if k < 1:
        raise ValueError("samples_per_axis must be >= 1")
    for sy in range(k):
        for sx in range(k):
            img_y = yy * scale_y + (sy + 0.5) / k * scale_y
            img_x = xx * scale_x + (sx + 0.5) / k * scale_x
            gx = (img_x + 0.5) / w * 2.0 - 1.0
            gy = (img_y + 0.5) / h * 2.0 - 1.0
            sample_grid = torch.stack([gx, gy], dim=-1)[None].expand(b, -1, -1, -1)
            uv_sample = F.grid_sample(uv_chw, sample_grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            uv_sample = uv_sample.permute(0, 2, 3, 1).to(dtype=dtype)
            mask_sample = F.grid_sample(mask_chw, sample_grid, mode="nearest", padding_mode="zeros", align_corners=False) > 0.5
            uv_grid = uv_to_grid(uv_sample, flip_v=flip_v)
            noise_sample = F.grid_sample(
                uv_noise_texture,
                uv_grid,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            )
            noise_samples.append(noise_sample)
            mask_samples.append(mask_sample)

    noise_stack = torch.stack(noise_samples, dim=0)
    mask_stack = torch.stack(mask_samples, dim=0)
    mask_f = mask_stack.to(dtype=noise_stack.dtype)
    projected = (noise_stack * mask_f).sum(dim=0) / mask_f.sum(dim=0).clamp_min(1.0)
    mask_latent = mask_stack.any(dim=0)

    generator = torch.Generator(device=device)
    generator.manual_seed(background_seed)
    white = torch.randn(projected.shape, device=device, dtype=dtype, generator=generator)
    projected = torch.where(mask_latent, projected, white)
    if normalize:
        projected = masked_normalize_noise(projected, mask_latent)
        projected = torch.where(mask_latent, projected, white)
    return projected


def load_uv_grid_as_torch(
    uv_exr_path: str | Path,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.float16,
) -> tuple[torch.Tensor, torch.Tensor]:
    uv, mask = load_uv_mask_from_exr(uv_exr_path)
    uv_t = torch.from_numpy(uv[None]).to(device=device, dtype=dtype)
    mask_t = torch.from_numpy(mask[None]).to(device=device)
    return uv_t, mask_t
