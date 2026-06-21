from __future__ import annotations

import torch
import torch.nn.functional as F


def total_variation(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 4:
        dx = torch.mean(torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :]))
        dy = torch.mean(torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1]))
    elif x.ndim == 3:
        dx = torch.mean(torch.abs(x[1:, :, :] - x[:-1, :, :]))
        dy = torch.mean(torch.abs(x[:, 1:, :] - x[:, :-1, :]))
    else:
        raise ValueError(f"Unsupported TV tensor shape: {x.shape}")
    return dx + dy


def masked_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(dtype=pred.dtype)
    while mask.ndim < pred.ndim:
        mask = mask.unsqueeze(-1)
    denom = mask.sum().clamp_min(1.0) * pred.shape[-1]
    return torch.sum(torch.abs(pred - target) * mask) / denom


def masked_l2(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(dtype=pred.dtype)
    while mask.ndim < pred.ndim:
        mask = mask.unsqueeze(-1)
    denom = mask.sum().clamp_min(1.0) * pred.shape[-1]
    return torch.sum((pred - target) ** 2 * mask) / denom


def reinhard_tonemap(x: torch.Tensor) -> torch.Tensor:
    return x / (1.0 + x.clamp_min(0.0))
