"""Standalone feature extraction script delegating to src.feature_extraction."""

from __future__ import annotations

import argparse
import json

from src.config import load_config
from src.data_cleaning import clean_dataset
from src.feature_extraction import extract_features_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract MediaPipe hand landmarks from dataset.")
    parser.add_argument("--max-per-class", type=int, default=None, help="Optional per-class cap.")
    parser.add_argument("--workers", type=int, default=None, help="Parallel worker count.")
    args = parser.parse_args()

    cfg = load_config()
    if not cfg.cleaned_manifest.exists():
        print("Cleaned manifest not found — running dataset cleaning first...")
        clean_dataset(cfg)

    report = extract_features_dataset(cfg, max_per_class=args.max_per_class, workers=args.workers)
    print(json.dumps({k: v for k, v in report.items() if k != "per_class_stats"}, indent=2))


if __name__ == "__main__":
    main()
