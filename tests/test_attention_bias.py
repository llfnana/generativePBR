from __future__ import annotations

import torch

from gendetail.diffusion.attention_bias import MultiViewGridLayout, pairs_to_dense_attention_bias


def test_dense_bias_shape():
    src = torch.tensor([0, 1], dtype=torch.long)
    dst = torch.tensor([2, 3], dtype=torch.long)
    b = pairs_to_dense_attention_bias(src, dst, 4, 1.2, dtype=torch.float32)
    assert b.shape == (1, 1, 4, 4)
    assert abs(float(b[0, 0, 0, 2]) - 1.2) < 1e-5
