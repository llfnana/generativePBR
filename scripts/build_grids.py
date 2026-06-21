from __future__ import annotations

import argparse
import json
from pathlib import Path

from gendetail.utils.config import ensure_dir, load_config
from gendetail.utils.grid import make_exr_grid, make_image_grid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)

    render_dir = Path(cfg["paths"]["render_dir"])
    grid_dir = ensure_dir(cfg["paths"].get("grid_dir", render_dir / "grid"))
    rows = int(cfg["views"]["grid_rows"])
    cols = int(cfg["views"]["grid_cols"])
    n = rows * cols

    views = [render_dir / f"view_{i:03d}" for i in range(n)]
    for v in views:
        if not v.exists():
            raise FileNotFoundError(v)

    make_image_grid([v / "rgb.png" for v in views], rows, cols, grid_dir / "rgb_grid.png")
    make_image_grid([v / "normal_control.png" for v in views], rows, cols, grid_dir / "normal_grid.png")
    make_image_grid([v / "mask.png" for v in views], rows, cols, grid_dir / "mask_grid.png")
    make_exr_grid([v / "uv.exr" for v in views], rows, cols, grid_dir / "uv_grid.exr")
    make_exr_grid([v / "world_pos.exr" for v in views], rows, cols, grid_dir / "world_pos_grid.exr")

    cameras = []
    for i, v in enumerate(views):
        with open(v / "camera.json", "r", encoding="utf-8") as f:
            cameras.append(json.load(f))

    meta = {
        "rows": rows,
        "cols": cols,
        "views": [str(v) for v in views],
        "cameras": cameras,
        "tiles": [{"view_id": i, "row": i // cols, "col": i % cols} for i in range(n)],
    }
    with open(grid_dir / "grid_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Wrote grids to {grid_dir}")


if __name__ == "__main__":
    main()
