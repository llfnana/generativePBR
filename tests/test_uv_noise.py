from __future__ import annotations

import torch

from gendetail.diffusion.uv_noise import create_uv_noise_texture, project_uv_noise_to_latent_supersampled


def test_uv_noise_projection_shape_cpu():
    device = "cpu"
    uv = torch.rand(1, 64, 64, 2, device=device)
    mask = torch.ones(1, 64, 64, dtype=torch.bool, device=device)
    noise_tex = create_uv_noise_texture(4, 32, 32, device=device, dtype=torch.float32, seed=1)
    out = project_uv_noise_to_latent_supersampled(uv, mask, noise_tex, 8, 8, samples_per_axis=2, background_seed=2)
    assert out.shape == (1, 4, 8, 8)
    assert torch.isfinite(out).all()
