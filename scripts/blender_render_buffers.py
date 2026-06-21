"""
Blender multi-view G-buffer renderer.

Run:
    blender --background --python scripts/blender_render_buffers.py -- --config configs/default.yaml

Outputs per view:
    rgb.png
    normal_control.png
    uv.exr
    mask.png
    world_pos.exr
    camera.json

This script intentionally avoids AI. It produces deterministic buffers for the
subsequent diffusion and inverse-rendering stages.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

# Blender-only imports. They are unavailable during normal Python linting.
import bpy  # type: ignore
import mathutils  # type: ignore
import yaml


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    return parser.parse_args(argv)


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def clear_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()


def import_asset(path: str | Path) -> list[Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    ext = path.suffix.lower()
    if ext in {".glb", ".gltf"}:
        bpy.ops.import_scene.gltf(filepath=str(path))
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=str(path))
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(path))
    else:
        raise ValueError(f"Unsupported asset format: {ext}")
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not meshes:
        raise RuntimeError("No mesh objects imported")
    return meshes


def compute_scene_bbox(objects: list[Any]) -> tuple[mathutils.Vector, mathutils.Vector]:
    mins = mathutils.Vector((float("inf"), float("inf"), float("inf")))
    maxs = mathutils.Vector((-float("inf"), -float("inf"), -float("inf")))
    for obj in objects:
        for corner in obj.bound_box:
            p = obj.matrix_world @ mathutils.Vector(corner)
            mins.x = min(mins.x, p.x); mins.y = min(mins.y, p.y); mins.z = min(mins.z, p.z)
            maxs.x = max(maxs.x, p.x); maxs.y = max(maxs.y, p.y); maxs.z = max(maxs.z, p.z)
    return mins, maxs


def normalize_objects(objects: list[Any]) -> dict[str, Any]:
    bbox_min, bbox_max = compute_scene_bbox(objects)
    center = (bbox_min + bbox_max) * 0.5
    diag = (bbox_max - bbox_min).length
    if diag <= 1e-8:
        raise RuntimeError("Degenerate asset bounding box")
    scale = 1.0 / diag
    empty = bpy.data.objects.new("AssetNormalizationRoot", None)
    bpy.context.collection.objects.link(empty)
    for obj in objects:
        obj.parent = empty
    empty.location = -center
    bpy.context.view_layer.update()
    empty.scale = (scale, scale, scale)
    bpy.context.view_layer.update()
    nbmin, nbmax = compute_scene_bbox(objects)
    return {
        "original_bbox_min": list(bbox_min),
        "original_bbox_max": list(bbox_max),
        "center": list(center),
        "scale": scale,
        "normalized_bbox_min": list(nbmin),
        "normalized_bbox_max": list(nbmax),
    }


def set_render_settings(width: int, height: int, file_format: str = "OPEN_EXR") -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 64
    scene.cycles.use_denoising = False
    scene.render.resolution_x = int(width)
    scene.render.resolution_y = int(height)
    scene.render.film_transparent = True
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    scene.render.image_settings.file_format = file_format
    scene.render.image_settings.color_depth = "16"


def create_camera(name: str, position: tuple[float, float, float], target: tuple[float, float, float], ortho_scale: float) -> Any:
    cam_data = bpy.data.cameras.new(name)
    cam = bpy.data.objects.new(name, cam_data)
    bpy.context.collection.objects.link(cam)
    cam.location = position
    direction = mathutils.Vector(target) - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = ortho_scale
    cam_data.clip_start = 0.01
    cam_data.clip_end = 100.0
    return cam


def orbit_position(azimuth_deg: float, elevation_deg: float, radius: float) -> tuple[float, float, float]:
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    x = radius * math.cos(el) * math.sin(az)
    y = -radius * math.cos(el) * math.cos(az)
    z = radius * math.sin(el)
    return (x, y, z)


def camera_matrix_json(cam: Any) -> dict[str, Any]:
    scene = bpy.context.scene
    depsgraph = bpy.context.evaluated_depsgraph_get()
    view = cam.matrix_world.inverted()
    proj = cam.calc_matrix_camera(
        depsgraph,
        x=scene.render.resolution_x,
        y=scene.render.resolution_y,
        scale_x=1.0,
        scale_y=1.0,
    )
    world_to_clip = proj @ view
    def mat_to_list(m: Any) -> list[list[float]]:
        return [[float(m[r][c]) for c in range(4)] for r in range(4)]
    return {
        "camera_position": [float(v) for v in cam.location],
        "world_to_camera": mat_to_list(view),
        "camera_to_world": mat_to_list(cam.matrix_world),
        "projection_matrix": mat_to_list(proj),
        "world_to_clip": mat_to_list(world_to_clip),
        "near": float(cam.data.clip_start),
        "far": float(cam.data.clip_end),
        "orthographic": cam.data.type == "ORTHO",
        "orthographic_scale": float(cam.data.ortho_scale),
    }


def save_camera_json(cam: Any, out_path: Path, view_id: int, resolution: tuple[int, int]) -> None:
    data = camera_matrix_json(cam)
    data["view_id"] = view_id
    data["resolution"] = list(resolution)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def make_emission_material(name: str, mode: str) -> Any:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emission = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(emission.outputs["Emission"], out.inputs["Surface"])

    if mode == "mask":
        emission.inputs["Color"].default_value = (1, 1, 1, 1)
        emission.inputs["Strength"].default_value = 1
    elif mode == "normal":
        geom = nt.nodes.new("ShaderNodeNewGeometry")
        mapping = nt.nodes.new("ShaderNodeVectorMath")
        mapping.operation = "MULTIPLY_ADD"
        mapping.inputs[1].default_value = (0.5, 0.5, 0.5)
        mapping.inputs[2].default_value = (0.5, 0.5, 0.5)
        nt.links.new(geom.outputs["Normal"], mapping.inputs[0])
        nt.links.new(mapping.outputs["Vector"], emission.inputs["Color"])
    elif mode == "position":
        geom = nt.nodes.new("ShaderNodeNewGeometry")
        nt.links.new(geom.outputs["Position"], emission.inputs["Color"])
    elif mode == "uv":
        attr = nt.nodes.new("ShaderNodeAttribute")
        attr.attribute_name = "UVMap"
        # The Vector output carries U,V,0. Attribute name must match mesh UV layer.
        nt.links.new(attr.outputs["Vector"], emission.inputs["Color"])
    else:
        raise ValueError(mode)
    return mat


def assign_override_material(objects: list[Any], mat: Any) -> list[list[Any]]:
    previous: list[list[Any]] = []
    for obj in objects:
        slots = [slot.material for slot in obj.material_slots]
        previous.append(slots)
        if not obj.material_slots:
            obj.data.materials.append(mat)
        for slot in obj.material_slots:
            slot.material = mat
    return previous


def restore_materials(objects: list[Any], previous: list[list[Any]]) -> None:
    for obj, mats in zip(objects, previous):
        obj.data.materials.clear()
        for mat in mats:
            obj.data.materials.append(mat)


def render_to(path: Path, file_format: str) -> None:
    scene = bpy.context.scene
    path.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(path)
    if file_format == "PNG":
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGBA"
        scene.render.image_settings.color_depth = "8"
    else:
        scene.render.image_settings.file_format = "OPEN_EXR"
        scene.render.image_settings.color_mode = "RGBA"
        scene.render.image_settings.color_depth = "16"
    bpy.ops.render.render(write_still=True)


def add_simple_lighting() -> None:
    world = bpy.context.scene.world or bpy.data.worlds.new("World")
    bpy.context.scene.world = world
    world.color = (0.05, 0.05, 0.05)
    light_data = bpy.data.lights.new("KeyArea", type="AREA")
    light = bpy.data.objects.new("KeyArea", light_data)
    bpy.context.collection.objects.link(light)
    light.location = (2.5, -3.0, 3.0)
    light_data.energy = 500.0
    light_data.size = 5.0


def render_all_views(cfg: dict[str, Any]) -> None:
    width, height = cfg["views"]["resolution"]
    render_dir = Path(cfg["paths"]["render_dir"])
    asset_path = Path(cfg["paths"]["asset_path"])

    clear_scene()
    objects = import_asset(asset_path)
    normalization = normalize_objects(objects)
    add_simple_lighting()
    set_render_settings(width, height)

    bbox_min, bbox_max = compute_scene_bbox(objects)
    bbox_size = max((bbox_max - bbox_min).x, (bbox_max - bbox_min).y, (bbox_max - bbox_min).z)
    ortho_scale = bbox_size * float(cfg["views"].get("orthographic_scale_multiplier", 1.25))
    distance = bbox_size * float(cfg["views"].get("camera_distance_multiplier", 2.5))
    elevation = float(cfg["views"].get("elevation_degrees", 15.0))
    azimuths = list(cfg["views"].get("azimuth_degrees", [0, 90, 180, 270]))

    uv_mat = make_emission_material("Pass_UV", "uv")
    normal_mat = make_emission_material("Pass_Normal", "normal")
    position_mat = make_emission_material("Pass_Position", "position")
    mask_mat = make_emission_material("Pass_Mask", "mask")

    views_meta = {
        "asset": str(asset_path),
        "resolution": [width, height],
        "num_views": len(azimuths),
        "grid_rows": cfg["views"].get("grid_rows", 2),
        "grid_cols": cfg["views"].get("grid_cols", 2),
        "normalization": normalization,
        "views": [],
    }

    for view_id, az in enumerate(azimuths):
        out_dir = render_dir / f"view_{view_id:03d}"
        out_dir.mkdir(parents=True, exist_ok=True)
        cam = create_camera(
            f"Camera_{view_id:03d}",
            orbit_position(float(az), elevation, distance),
            (0, 0, 0),
            ortho_scale,
        )
        bpy.context.scene.camera = cam

        # RGB beauty render using original materials.
        render_to(out_dir / "rgb.png", "PNG")

        # Normal control PNG.
        prev = assign_override_material(objects, normal_mat)
        render_to(out_dir / "normal_control.png", "PNG")
        render_to(out_dir / "normal.exr", "OPEN_EXR")
        restore_materials(objects, prev)

        # UV EXR.
        prev = assign_override_material(objects, uv_mat)
        render_to(out_dir / "uv.exr", "OPEN_EXR")
        restore_materials(objects, prev)

        # Mask PNG + EXR.
        prev = assign_override_material(objects, mask_mat)
        render_to(out_dir / "mask.png", "PNG")
        render_to(out_dir / "mask.exr", "OPEN_EXR")
        restore_materials(objects, prev)

        # World position EXR.
        prev = assign_override_material(objects, position_mat)
        render_to(out_dir / "world_pos.exr", "OPEN_EXR")
        restore_materials(objects, prev)

        save_camera_json(cam, out_dir / "camera.json", view_id, (width, height))
        views_meta["views"].append({"view_id": view_id, "azimuth": az, "path": str(out_dir)})

    render_dir.mkdir(parents=True, exist_ok=True)
    with open(render_dir / "views.json", "w", encoding="utf-8") as f:
        json.dump(views_meta, f, indent=2)


if __name__ == "__main__":
    args = parse_args()
    cfg = load_config(args.config)
    render_all_views(cfg)
