"""Standalone real-time webcam gesture recognition script."""

from __future__ import annotations

import argparse

from src.config import load_config
from src.inference import run_webcam_loop


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time webcam hand gesture recognition.")
    parser.add_argument("--camera", type=int, default=None, help="Webcam index (default from config.yaml).")
    args = parser.parse_args()

    cfg = load_config()
    run_webcam_loop(cfg=cfg, camera_index=args.camera)


if __name__ == "__main__":
    main()
