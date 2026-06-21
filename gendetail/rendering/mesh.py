from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch


def load_mesh_with_uv(path: str | Path, device: str | torch.device = "cuda") -> dict[str, torch.Tensor]:
    """Load a mesh as per-vertex position/normal/uv and triangular faces.

    Uses trimesh because it supports OBJ/GLB/FBX-like common formats. For best
    results, export an OBJ/GLB with UVs and triangulated faces.
    """
    import trimesh

    mesh_obj = trimesh.load(str(path), force="mesh", process=False)
    if isinstance(mesh_obj, trimesh.Scene):
        mesh_obj = trimesh.util.concatenate([g for g in mesh_obj.geometry.values()])
    if not isinstance(mesh_obj, trimesh.Trimesh):
        raise TypeError(f"Unsupported mesh object: {type(mesh_obj)}")
    if not mesh_obj.is_watertight:
        pass  # not required; avoid being overly strict
    vertices = np.asarray(mesh_obj.vertices, dtype=np.float32)
    faces = np.asarray(mesh_obj.faces, dtype=np.int32)
    normals = np.asarray(mesh_obj.vertex_normals, dtype=np.float32)
    uv = None
    if getattr(mesh_obj.visual, "uv", None) is not None:
        uv = np.asarray(mesh_obj.visual.uv, dtype=np.float32)
    if uv is None or uv.shape[0] != vertices.shape[0]:
        raise ValueError("Mesh must have per-vertex UVs. Export with duplicated seam vertices if necessary.")
    return {
        "vertices": torch.from_numpy(vertices).to(device=device),
        "faces": torch.from_numpy(faces).to(device=device, dtype=torch.int32),
        "normals": torch.from_numpy(normals).to(device=device),
        "uvs": torch.from_numpy(uv).to(device=device),
    }


def apply_asset_normalization(vertices: torch.Tensor, views_json_path: str | Path | None) -> torch.Tensor:
    if views_json_path is None:
        return vertices
    path = Path(views_json_path)
    if not path.exists():
        return vertices
    with open(path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    norm = meta.get("normalization")
    if not norm:
        return vertices
    center = torch.tensor(norm["center"], device=vertices.device, dtype=vertices.dtype)
    scale = float(norm["scale"])
    return (vertices - center) * scale


def compute_vertex_normals(vertices: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    fn = torch.cross(v1 - v0, v2 - v0, dim=-1)
    normals = torch.zeros_like(vertices)
    normals.index_add_(0, faces[:, 0].long(), fn)
    normals.index_add_(0, faces[:, 1].long(), fn)
    normals.index_add_(0, faces[:, 2].long(), fn)
    return torch.nn.functional.normalize(normals, dim=-1, eps=1e-6)
