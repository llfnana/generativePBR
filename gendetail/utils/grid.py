from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image

from .image_io import read_exr, write_exr


def make_image_grid(paths: Sequence[str | Path], rows: int, cols: int, out_path: str | Path) -> Image.Image:
    if len(paths) != rows * cols:
        raise ValueError(f"Need {rows*cols} paths, got {len(paths)}")
    imgs = [Image.open(p).convert("RGB") for p in paths]
    w, h = imgs[0].size
    for img in imgs:
        if img.size != (w, h):
            raise ValueError("All images must have the same size")
    grid = Image.new("RGB", (w * cols, h * rows))
    for idx, img in enumerate(imgs):
        r, c = divmod(idx, cols)
        grid.paste(img, (c * w, r * h))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out_path)
    return grid


def make_exr_grid(paths: Sequence[str | Path], rows: int, cols: int, out_path: str | Path) -> np.ndarray:
    if len(paths) != rows * cols:
        raise ValueError(f"Need {rows*cols} paths, got {len(paths)}")
    arrays = [read_exr(p) for p in paths]
    h, w = arrays[0].shape[:2]
    ch = 1 if arrays[0].ndim == 2 else arrays[0].shape[2]
    norm_arrays = []
    for arr in arrays:
        if arr.shape[:2] != (h, w):
            raise ValueError("All EXR arrays must have the same size")
        if arr.ndim == 2:
            arr = arr[..., None]
        if arr.shape[2] != ch:
            raise ValueError("All EXR arrays must have the same channels")
        norm_arrays.append(arr)
    grid = np.zeros((h * rows, w * cols, ch), dtype=np.float32)
    for idx, arr in enumerate(norm_arrays):
        r, c = divmod(idx, cols)
        grid[r*h:(r+1)*h, c*w:(c+1)*w] = arr
    write_exr(out_path, grid)
    return grid


def split_image_grid(path: str | Path, rows: int, cols: int, out_dir: str | Path, prefix: str = "view") -> list[Path]:
    img = Image.open(path).convert("RGB")
    w, h = img.size
    tile_w = w // cols
    tile_h = h // rows
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_paths: list[Path] = []
    for idx in range(rows * cols):
        r, c = divmod(idx, cols)
        crop = img.crop((c * tile_w, r * tile_h, (c + 1) * tile_w, (r + 1) * tile_h))
        out = out_dir / f"{prefix}_{idx:03d}.png"
        crop.save(out)
        out_paths.append(out)
    return out_paths
