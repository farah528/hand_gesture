"""Phase 3: Parallel MediaPipe hand landmark feature extraction across the cleaned dataset."""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.config import ProjectConfig, load_config
from src.data_loader import natural_label_key, read_image_safe
from src.hand_detector import FEATURE_COLUMNS, HandLandmarkExtractor

_WORKER_EXTRACTOR: HandLandmarkExtractor | None = None
_WORKER_CFG: ProjectConfig | None = None


def _init_worker(config_path: str | None) -> None:
    global _WORKER_EXTRACTOR, _WORKER_CFG
    _WORKER_CFG = load_config(config_path)
    _WORKER_EXTRACTOR = HandLandmarkExtractor(cfg=_WORKER_CFG, static_image_mode=True)


def _process_chunk(rows: list[dict[str, Any]]) -> tuple[list[list[Any]], list[dict[str, str]]]:
    assert _WORKER_EXTRACTOR is not None
    extracted: list[list[Any]] = []
    failures: list[dict[str, str]] = []

    for row in rows:
        img = read_image_safe(row["path"], cv2.IMREAD_UNCHANGED)
        if img is None:
            failures.append(
                {
                    "image_id": row["image_id"],
                    "split": row["split"],
                    "label": str(row["label"]),
                    "path": row["path"],
                    "reason": "unreadable_image",
                }
            )
            continue

        det = _WORKER_EXTRACTOR.extract_from_image(img)
        if not det.detected or det.features is None:
            failures.append(
                {
                    "image_id": row["image_id"],
                    "split": row["split"],
                    "label": str(row["label"]),
                    "path": row["path"],
                    "reason": "no_hand_detected",
                }
            )
            continue

        extracted.append(
            [
                row["image_id"],
                row["split"],
                str(row["label"]),
                row["path"],
                det.handedness,
                round(det.detection_score, 4),
                det.detection_pass,
                *[float(v) for v in det.features],
            ]
        )
    return extracted, failures


def _plot_extraction_stats(per_class_stats: dict[str, dict[str, Any]], out_path: Path) -> None:
    classes = sorted(per_class_stats.keys(), key=natural_label_key)
    rates = [per_class_stats[c]["detection_rate_pct"] for c in classes]
    detected = [per_class_stats[c]["detected"] for c in classes]
    failed = [per_class_stats[c]["failed"] for c in classes]

    fig, axes = plt.subplots(2, 1, figsize=(13, 8))
    x = np.arange(len(classes))

    axes[0].bar(x, detected, label="Detected", color="#10B981")
    axes[0].bar(x, failed, bottom=detected, label="No Hand Detected", color="#EF4444", alpha=0.8)
    axes[0].set_title("MediaPipe Hand Detection Counts per Class", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Images")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(classes)
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    bars = axes[1].bar(x, rates, color="#3B82F6")
    axes[1].set_title("Hand Detection Success Rate (%) per Class", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Gesture Class")
    axes[1].set_ylabel("Detection Rate (%)")
    axes[1].set_ylim(0, 108)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(classes)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, rates):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.0f}%", ha="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def extract_features_dataset(
    cfg: ProjectConfig,
    *,
    max_per_class: int | None = None,
    workers: int | None = None,
    config_path: str | None = None,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Extract 21 normalized hand landmarks for all images in cleaned_manifest.csv."""
    if not cfg.cleaned_manifest.exists():
        raise FileNotFoundError(
            f"Cleaned manifest not found at {cfg.cleaned_manifest}. Run cleaning first."
        )

    manifest_df = pd.read_csv(cfg.cleaned_manifest, dtype={"label": str, "split": str})
    if max_per_class is not None and max_per_class > 0:
        manifest_df = (
            manifest_df.groupby(["split", "label"], sort=False, group_keys=False)
            .head(max_per_class)
            .reset_index(drop=True)
        )

    records = manifest_df[["image_id", "split", "label", "path"]].to_dict("records")
    n_workers = workers if workers is not None else max(1, min(os.cpu_count() or 2, 4))

    chunk_size = max(50, min(250, len(records) // max(1, n_workers * 4)))
    chunks = [records[i : i + chunk_size] for i in range(0, len(records), chunk_size)]

    all_rows: list[list[Any]] = []
    all_failures: list[dict[str, str]] = []

    if n_workers == 1 or len(records) <= 60:
        with HandLandmarkExtractor(cfg=cfg, static_image_mode=True) as extractor:
            iterator = tqdm(records, desc="Extracting landmarks", disable=not show_progress)
            for row in iterator:
                img = read_image_safe(row["path"], cv2.IMREAD_UNCHANGED)
                if img is None:
                    all_failures.append({**row, "reason": "unreadable_image"})
                    continue
                det = extractor.extract_from_image(img)
                if not det.detected or det.features is None:
                    all_failures.append({**row, "reason": "no_hand_detected"})
                    continue
                all_rows.append(
                    [
                        row["image_id"],
                        row["split"],
                        str(row["label"]),
                        row["path"],
                        det.handedness,
                        round(det.detection_score, 4),
                        det.detection_pass,
                        *[float(v) for v in det.features],
                    ]
                )
    else:
        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_worker,
            initargs=(config_path,),
        ) as pool:
            iterator = pool.map(_process_chunk, chunks)
            if show_progress:
                iterator = tqdm(iterator, total=len(chunks), desc=f"Extracting ({n_workers} workers)")
            for ext_rows, fail_rows in iterator:
                all_rows.extend(ext_rows)
                all_failures.extend(fail_rows)

    meta_cols = ["image_id", "split", "label", "image_path", "handedness", "detection_score", "detection_pass"]
    landmarks_df = pd.DataFrame(all_rows, columns=meta_cols + FEATURE_COLUMNS)
    landmarks_df.to_csv(cfg.landmarks_csv, index=False)

    failures_df = pd.DataFrame(all_failures, columns=["image_id", "split", "label", "path", "reason"])
    failures_df.to_csv(cfg.extraction_failures_csv, index=False)

    # Compute per-class and per-split statistics
    per_class_stats: dict[str, dict[str, Any]] = {}
    all_classes = sorted(manifest_df["label"].unique(), key=natural_label_key)
    for cls in all_classes:
        tot = int((manifest_df["label"] == cls).sum())
        det_cnt = int((landmarks_df["label"] == cls).sum()) if not landmarks_df.empty else 0
        fail_cnt = tot - det_cnt
        per_class_stats[cls] = {
            "total": tot,
            "detected": det_cnt,
            "failed": fail_cnt,
            "detection_rate_pct": round(100.0 * det_cnt / tot, 2) if tot else 0.0,
        }

    split_stats: dict[str, dict[str, Any]] = {}
    for sp in sorted(manifest_df["split"].unique()):
        tot = int((manifest_df["split"] == sp).sum())
        det_cnt = int((landmarks_df["split"] == sp).sum()) if not landmarks_df.empty else 0
        split_stats[sp] = {
            "total": tot,
            "detected": det_cnt,
            "failed": tot - det_cnt,
            "detection_rate_pct": round(100.0 * det_cnt / tot, 2) if tot else 0.0,
        }

    pass_breakdown = (
        {str(k): int(v) for k, v in landmarks_df["detection_pass"].value_counts().items()}
        if not landmarks_df.empty
        else {}
    )

    total_processed = len(manifest_df)
    total_detected = len(landmarks_df)
    report: dict[str, Any] = {
        "total_processed": total_processed,
        "total_detected": total_detected,
        "total_failed": total_processed - total_detected,
        "overall_detection_rate_pct": round(100.0 * total_detected / total_processed, 2) if total_processed else 0.0,
        "classes_with_detections": int(sum(1 for s in per_class_stats.values() if s["detected"] > 0)),
        "total_classes": len(all_classes),
        "feature_dim": len(FEATURE_COLUMNS),
        "pass_breakdown": pass_breakdown,
        "split_stats": split_stats,
        "per_class_stats": per_class_stats,
        "landmarks_csv": str(cfg.landmarks_csv),
        "failures_csv": str(cfg.extraction_failures_csv),
    }

    (cfg.reports_dir / "extraction_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _plot_extraction_stats(per_class_stats, cfg.figures_dir / "extraction_stats.png")
    return report
