from __future__ import annotations

import argparse

from gendetail.rendering.optimize import optimize_material
from gendetail.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    optimize_material(cfg)


if __name__ == "__main__":
    main()
