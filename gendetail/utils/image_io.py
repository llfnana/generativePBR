from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import imageio.v3 as iio
import numpy as np
from PIL import Image


def load_rgb(path: str | Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def save_rgb_array(path: str | Path, arr: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(arr)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0.0, 1.0)
        arr = (arr * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(arr).save(path)


def read_exr(path: str | Path) -> np.ndarray:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    # cv2 reads EXR only when OPENCV_IO_ENABLE_OPENEXR=1 in some builds.
    try:
        img = iio.imread(path).astype(np.float32)
        return img
    except Exception:
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise RuntimeError(f"Failed to read EXR: {path}")
        if img.ndim == 3:
            img = img[..., ::-1]
        return img.astype(np.float32)


def write_exr(path: str | Path, arr: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(arr, dtype=np.float32)
    try:
        iio.imwrite(path, arr)
    except Exception:
        out = arr
        if out.ndim == 3 and out.shape[-1] >= 3:
            out = out[..., ::-1]
        ok = cv2.imwrite(str(path), out)
        if not ok:
            raise RuntimeError(f"Failed to write EXR: {path}")


def load_uv_mask_from_exr(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    img = read_exr(path)
    if img.ndim != 3 or img.shape[-1] < 3:
        raise ValueError(f"UV EXR must have at least 3 channels: {path}")
    uv = img[..., :2].astype(np.float32)
    mask = img[..., 2] > 0.5
    return uv, mask


def mask_erode(mask: np.ndarray, pixels: int) -> np.ndarray:
    mask_u8 = (mask.astype(np.uint8) * 255)
    if pixels <= 0:
        return mask.astype(bool)
    kernel = np.ones((pixels * 2 + 1, pixels * 2 + 1), np.uint8)
    eroded = cv2.erode(mask_u8, kernel, iterations=1)
    return eroded > 127


def pil_to_numpy01(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0


def numpy01_to_pil(arr: np.ndarray) -> Image.Image:
    arr = np.clip(arr, 0.0, 1.0)
    return Image.fromarray((arr * 255.0 + 0.5).astype(np.uint8))
