from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from gendetail.utils.image_io import read_exr


@dataclass
class MultiViewGridLayout:
    grid_rows: int
    grid_cols: int
    view_tile_rc: list[tuple[int, int]]


def flatten_local_index(y: torch.Tensor, x: torch.Tensor, width: int) -> torch.Tensor:
    return y * width + x


def local_token_to_global_token(
    view_id: int,
    local_y: torch.Tensor,
    local_x: torch.Tensor,
    local_h: int,
    local_w: int,
    layout: MultiViewGridLayout,
) -> torch.Tensor:
    tile_r, tile_c = layout.view_tile_rc[view_id]
    grid_w = layout.grid_cols * local_w
    global_y = tile_r * local_h + local_y
    global_x = tile_c * local_w + local_x
    return global_y * grid_w + global_x


def project_world_to_view_latent(
    points_world: torch.Tensor,
    view_proj: torch.Tensor,
    local_h: int,
    local_w: int,
    ndc_z_range: str = "zero_to_one",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device = points_world.device
    dtype = points_world.dtype
    p4 = torch.cat([points_world, torch.ones((points_world.shape[0], 1), device=device, dtype=dtype)], dim=-1)
    clip = p4 @ view_proj.T
    w = clip[:, 3]
    front = w > 1e-6
    ndc = clip[:, :3] / w.clamp_min(1e-6).unsqueeze(-1)
    x = (ndc[:, 0] * 0.5 + 0.5) * local_w - 0.5
    y = (1.0 - (ndc[:, 1] * 0.5 + 0.5)) * local_h - 0.5
    inside_xy = (x >= 0) & (x <= local_w - 1) & (y >= 0) & (y <= local_h - 1)
    if ndc_z_range == "zero_to_one":
        inside_z = (ndc[:, 2] >= 0) & (ndc[:, 2] <= 1)
    elif ndc_z_range == "minus_one_to_one":
        inside_z = (ndc[:, 2] >= -1) & (ndc[:, 2] <= 1)
    else:
        raise ValueError(ndc_z_range)
    return torch.stack([x, y], dim=-1), front & inside_xy & inside_z, ndc


def resize_world_pos_and_valid(world_pos: torch.Tensor, valid: torch.Tensor, out_h: int, out_w: int) -> tuple[torch.Tensor, torch.Tensor]:
    valid_f = valid.to(dtype=world_pos.dtype)
    wp = world_pos * valid_f[..., None]
    wp_chw = wp.permute(0, 3, 1, 2)
    mask_chw = valid_f[:, None]
    wp_sum = F.interpolate(wp_chw, size=(out_h, out_w), mode="area")
    mask_sum = F.interpolate(mask_chw, size=(out_h, out_w), mode="area")
    out_valid = mask_sum[:, 0] > 0.5
    out_wp = (wp_sum / mask_sum.clamp_min(1e-6)).permute(0, 2, 3, 1)
    return out_wp, out_valid


@torch.no_grad()
def build_geometry_correspondence_pairs(
    world_pos_latent: torch.Tensor,
    valid_latent: torch.Tensor,
    view_proj_matrices: torch.Tensor,
    layout: MultiViewGridLayout,
    world_eps: float = 0.02,
    pixel_radius: int = 1,
    ndc_z_range: str = "zero_to_one",
    bidirectional: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    device = world_pos_latent.device
    v_count, local_h, local_w, _ = world_pos_latent.shape
    grid_h = layout.grid_rows * local_h
    grid_w = layout.grid_cols * local_w
    total_tokens = grid_h * grid_w
    all_src: list[torch.Tensor] = []
    all_dst: list[torch.Tensor] = []
    yy, xx = torch.meshgrid(torch.arange(local_h, device=device), torch.arange(local_w, device=device), indexing="ij")
    local_y_flat = yy.reshape(-1)
    local_x_flat = xx.reshape(-1)

    for src_view in range(v_count):
        src_valid_flat = valid_latent[src_view].reshape(-1)
        if src_valid_flat.sum() == 0:
            continue
        src_local_y = local_y_flat[src_valid_flat]
        src_local_x = local_x_flat[src_valid_flat]
        src_points = world_pos_latent[src_view].reshape(-1, 3)[src_valid_flat]
        src_global = local_token_to_global_token(src_view, src_local_y, src_local_x, local_h, local_w, layout)
        for dst_view in range(v_count):
            if dst_view == src_view:
                continue
            xy, inside, _ = project_world_to_view_latent(src_points, view_proj_matrices[dst_view], local_h, local_w, ndc_z_range)
            if inside.sum() == 0:
                continue
            x0 = torch.round(xy[:, 0]).long()
            y0 = torch.round(xy[:, 1]).long()
            for oy in range(-pixel_radius, pixel_radius + 1):
                for ox in range(-pixel_radius, pixel_radius + 1):
                    tx = x0 + ox
                    ty = y0 + oy
                    in_bounds = inside & (tx >= 0) & (tx < local_w) & (ty >= 0) & (ty < local_h)
                    if in_bounds.sum() == 0:
                        continue
                    idx = torch.nonzero(in_bounds, as_tuple=False).squeeze(-1)
                    ty_v = ty[idx]
                    tx_v = tx[idx]
                    dst_valid = valid_latent[dst_view, ty_v, tx_v]
                    if dst_valid.sum() == 0:
                        continue
                    idx = idx[dst_valid]
                    ty_v = ty_v[dst_valid]
                    tx_v = tx_v[dst_valid]
                    dst_points = world_pos_latent[dst_view, ty_v, tx_v]
                    dist = torch.linalg.norm(dst_points - src_points[idx], dim=-1)
                    same = dist < world_eps
                    if same.sum() == 0:
                        continue
                    idx = idx[same]
                    ty_v = ty_v[same]
                    tx_v = tx_v[same]
                    s_global = src_global[idx]
                    d_global = local_token_to_global_token(dst_view, ty_v, tx_v, local_h, local_w, layout)
                    all_src.append(s_global)
                    all_dst.append(d_global)
                    if bidirectional:
                        all_src.append(d_global)
                        all_dst.append(s_global)
    if not all_src:
        return torch.empty(0, dtype=torch.long, device=device), torch.empty(0, dtype=torch.long, device=device), total_tokens
    src = torch.cat(all_src).long()
    dst = torch.cat(all_dst).long()
    pairs = torch.unique(torch.stack([src, dst], dim=1), dim=0)
    return pairs[:, 0], pairs[:, 1], total_tokens


def pairs_to_dense_attention_bias(
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    total_tokens: int,
    bias_value: float,
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    bias = torch.zeros(1, 1, total_tokens, total_tokens, device=src_indices.device, dtype=dtype)
    if src_indices.numel() > 0:
        bias[0, 0, src_indices, dst_indices] = bias_value
    return bias


@torch.no_grad()
def build_attention_biases_for_unet_scales(
    world_pos_latent_base: torch.Tensor,
    valid_latent_base: torch.Tensor,
    view_proj_matrices: torch.Tensor,
    layout: MultiViewGridLayout,
    scales: Iterable[int],
    world_eps: float,
    pixel_radius: int,
    bias_value: float,
    max_dense_tokens: int,
    ndc_z_range: str,
    dtype: torch.dtype,
) -> dict[int, torch.Tensor]:
    _, h_base, w_base, _ = world_pos_latent_base.shape
    result: dict[int, torch.Tensor] = {}
    for scale in scales:
        local_h = h_base // int(scale)
        local_w = w_base // int(scale)
        if local_h <= 0 or local_w <= 0:
            continue
        wp_s, valid_s = resize_world_pos_and_valid(world_pos_latent_base, valid_latent_base, local_h, local_w)
        src, dst, total = build_geometry_correspondence_pairs(
            wp_s, valid_s, view_proj_matrices, layout, world_eps, pixel_radius, ndc_z_range, bidirectional=True
        )
        if total > max_dense_tokens:
            print(f"[attention-bias] skip total_tokens={total}; max_dense_tokens={max_dense_tokens}")
            continue
        result[total] = pairs_to_dense_attention_bias(src, dst, total, bias_value, dtype)
        print(f"[attention-bias] scale={scale} local={local_h}x{local_w} tokens={total} pairs={src.numel()}")
    return result


class GeometryBiasAttnProcessor:
    def __init__(self, bias_by_seq_len: dict[int, torch.Tensor], bias_scale: float = 1.0, force_fp32_softmax: bool = True) -> None:
        self.bias_by_seq_len = bias_by_seq_len
        self.bias_scale = bias_scale
        self.force_fp32_softmax = force_fp32_softmax

    def __call__(
        self,
        attn: Any,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        temb: torch.Tensor | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        residual = hidden_states
        if getattr(attn, "spatial_norm", None) is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)
        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            b, c, h, w = hidden_states.shape
            hidden_states = hidden_states.view(b, c, h * w).transpose(1, 2)
        else:
            b = hidden_states.shape[0]
            c = hidden_states.shape[-1]
            h = w = None
        if getattr(attn, "group_norm", None) is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)
        is_self = encoder_hidden_states is None
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        elif getattr(attn, "norm_cross", False):
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)

        q = attn.to_q(hidden_states)
        k = attn.to_k(encoder_hidden_states)
        v = attn.to_v(encoder_hidden_states)
        heads = attn.heads
        inner = k.shape[-1]
        head_dim = inner // heads
        q = q.view(b, -1, heads, head_dim).transpose(1, 2)
        k = k.view(b, -1, heads, head_dim).transpose(1, 2)
        v = v.view(b, -1, heads, head_dim).transpose(1, 2)
        scale = getattr(attn, "scale", 1.0 / math.sqrt(head_dim))
        scores = torch.matmul(q, k.transpose(-1, -2)) * scale
        if attention_mask is not None:
            scores = scores + attention_mask
        q_len = scores.shape[-2]
        k_len = scores.shape[-1]
        if is_self and q_len == k_len and q_len in self.bias_by_seq_len:
            bias = self.bias_by_seq_len[q_len].to(device=scores.device, dtype=scores.dtype)
            scores = scores + self.bias_scale * bias
        probs = torch.softmax(scores.float(), dim=-1).to(dtype=v.dtype) if self.force_fp32_softmax else torch.softmax(scores, dim=-1)
        hidden_states = torch.matmul(probs, v).transpose(1, 2).reshape(b, -1, heads * head_dim)
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        if input_ndim == 4:
            hidden_states = hidden_states.transpose(1, 2).reshape(b, c, h, w)
        if getattr(attn, "residual_connection", False):
            hidden_states = hidden_states + residual
        return hidden_states / getattr(attn, "rescale_output_factor", 1.0)


def install_geometry_bias_processors(unet: Any, bias_by_seq_len: dict[int, torch.Tensor], bias_scale: float = 1.0) -> None:
    processors: dict[str, Any] = {}
    for name, old in unet.attn_processors.items():
        if name.endswith("attn1.processor"):
            processors[name] = GeometryBiasAttnProcessor(bias_by_seq_len, bias_scale=bias_scale)
        else:
            processors[name] = old
    unet.set_attn_processor(processors)


def load_world_pos_views(render_dir: str | Path, num_views: int, device: str | torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    wps = []
    masks = []
    for i in range(num_views):
        arr = read_exr(Path(render_dir) / f"view_{i:03d}" / "world_pos.exr")
        if arr.ndim != 3 or arr.shape[-1] < 3:
            raise ValueError("world_pos.exr must have RGB world coordinates")
        wp = arr[..., :3].astype(np.float32)
        mask = arr[..., 3] > 0.5 if arr.shape[-1] > 3 else np.linalg.norm(wp, axis=-1) > 1e-8
        wps.append(torch.from_numpy(wp))
        masks.append(torch.from_numpy(mask))
    return torch.stack(wps).to(device=device, dtype=dtype), torch.stack(masks).to(device=device)


def load_view_proj_matrices(grid_meta_path: str | Path, device: str | torch.device, dtype: torch.dtype) -> torch.Tensor:
    with open(grid_meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    mats = [cam["world_to_clip"] for cam in meta["cameras"]]
    return torch.tensor(mats, device=device, dtype=dtype)
