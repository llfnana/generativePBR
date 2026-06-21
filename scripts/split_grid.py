from __future__ import annotations

import argparse
from pathlib import Path

from gendetail.utils.config import ensure_dir, load_config
from gendetail.utils.grid import split_image_grid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--image", required=True, help="Grid image to split")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    rows = int(cfg["views"]["grid_rows"])
    cols = int(cfg["views"]["grid_cols"])
    out_dir = Path(args.out_dir) if args.out_dir else Path(cfg["paths"]["diffusion_dir"]) / "enhanced_views"
    ensure_dir(out_dir)
    paths = split_image_grid(args.image, rows, cols, out_dir, prefix="enhanced_view")
    for p in paths:
        print(p)


if __name__ == "__main__":
    main()
