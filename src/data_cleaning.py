"""Phase 1: Dataset inspection, quality auditing, cleaning, and visualization."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import ProjectConfig
from src.data_loader import load_dataset_records, natural_label_key, read_image_safe


def _compute_md5(file_path: Path) -> str:
    return hashlib.md5(file_path.read_bytes()).hexdigest()


def _imbalance_stats(counts: dict[str, int]) -> dict[str, Any]:
    if not counts:
        return {"min_count": 0, "max_count": 0, "imbalance_ratio": 0.0, "is_balanced": False}
    vals = list(counts.values())
    min_c, max_c = min(vals), max(vals)
    ratio = round(max_c / min_c, 4) if min_c > 0 else float("inf")
    return {
        "min_count": int(min_c),
        "max_count": int(max_c),
        "mean_count": round(float(np.mean(vals)), 2),
        "std_count": round(float(np.std(vals)), 2),
        "imbalance_ratio": ratio,
        "is_balanced": bool(ratio <= 1.25),
    }


def _plot_class_distribution(manifest_df: pd.DataFrame, out_path: Path) -> None:
    classes = sorted(manifest_df["label"].unique(), key=natural_label_key)
    train_counts = manifest_df[manifest_df["split"] == "train"]["label"].value_counts()
    test_counts = manifest_df[manifest_df["split"] == "test"]["label"].value_counts()

    x = np.arange(len(classes))
    width = 0.42
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.bar(x - width / 2, [train_counts.get(c, 0) for c in classes], width, label="Train", color="#2563EB")
    ax.bar(x + width / 2, [test_counts.get(c, 0) for c in classes], width, label="Test", color="#10B981")
    ax.set_title("Gesture Class Distribution (Train vs Test)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Gesture Class")
    ax.set_ylabel("Number of Images")
    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_dimensions_distribution(manifest_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    dim_labels = manifest_df["width"].astype(str) + "x" + manifest_df["height"].astype(str)
    dim_counts = dim_labels.value_counts()
    axes[0].bar(dim_counts.index, dim_counts.values, color="#6366F1")
    axes[0].set_title("Image Dimensions (W x H)", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Count")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    axes[1].hist(manifest_df["mean_intensity"], bins=30, color="#F59E0B", edgecolor="#1F2937", alpha=0.85)
    axes[1].set_title("Mean Pixel Intensity Distribution", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Mean Pixel Intensity (0-255)")
    axes[1].set_ylabel("Number of Images")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_class_examples(manifest_df: pd.DataFrame, out_path: Path) -> None:
    classes = sorted(manifest_df["label"].unique(), key=natural_label_key)
    n_classes = len(classes)
    cols = min(5, max(1, n_classes))
    rows = int(np.ceil(n_classes / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.3, rows * 2.4))
    axes_flat = np.array(axes).reshape(-1) if n_classes > 1 else [axes]

    for idx, cls in enumerate(classes):
        ax = axes_flat[idx]
        sub = manifest_df[manifest_df["label"] == cls]
        sample_row = sub.iloc[0]
        img = read_image_safe(sample_row["path"], cv2.IMREAD_COLOR)
        if img is not None:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            ax.imshow(img_rgb)
        ax.set_title(f"Class {cls} (n={len(sub)})", fontsize=10, fontweight="bold")
        ax.axis("off")

    for j in range(len(classes), len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle("Representative Sample per Gesture Class", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_quality_summary(report: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    labels = ["Valid Clean", "Corrupted", "Duplicates Removed", "Invalid Labels"]
    values = [
        report["clean_images"],
        report["corrupted_images"],
        report["duplicates_removed"],
        report["invalid_label_entries"],
    ]
    colors = ["#10B981", "#EF4444", "#F59E0B", "#8B5CF6"]
    bars = axes[0].bar(labels, values, color=colors)
    axes[0].set_title("Dataset Quality Audit Summary", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("File Count")
    axes[0].tick_params(axis="x", rotation=15)
    for bar, val in zip(bars, values):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(values) * 0.015,
            f"{val:,}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    fmt_counts = report["formats"]
    axes[1].pie(
        list(fmt_counts.values()),
        labels=list(fmt_counts.keys()),
        autopct="%1.1f%%",
        startangle=90,
        colors=["#3B82F6", "#06B6D4", "#6366F1", "#14B8A6"][: len(fmt_counts)],
    )
    axes[1].set_title("Image Formats Breakdown", fontsize=12, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def inspect_dataset(cfg: ProjectConfig) -> dict[str, Any]:
    """Run non-destructive dataset inspection and write inspection_report.json."""
    records, invalid_entries = load_dataset_records(cfg)
    ext_counts = Counter(r.extension for r in records)
    split_counts = Counter(r.split for r in records)
    class_by_split: dict[str, dict[str, int]] = defaultdict(dict)
    for split_name in sorted(split_counts):
        cls_cnt = Counter(r.label for r in records if r.split == split_name)
        class_by_split[split_name] = {
            k: cls_cnt[k] for k in sorted(cls_cnt, key=natural_label_key)
        }

    classes = sorted({r.label for r in records}, key=natural_label_key)
    report: dict[str, Any] = {
        "train_dir": str(cfg.train_dir),
        "test_dir": str(cfg.test_dir),
        "total_discovered_files": len(records),
        "invalid_label_entries": len(invalid_entries),
        "num_classes": len(classes),
        "classes": classes,
        "splits": dict(split_counts),
        "formats": dict(ext_counts),
        "class_distribution": dict(class_by_split),
        "imbalance": {
            split_name: _imbalance_stats(cnts) for split_name, cnts in class_by_split.items()
        },
        "total_size_mb": round(sum(r.file_size_bytes for r in records) / (1024 * 1024), 2),
    }

    out_json = cfg.reports_dir / "inspection_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def clean_dataset(cfg: ProjectConfig, generate_plots: bool = True) -> dict[str, Any]:
    """Validate every image, detect corrupted/duplicate files, and save clean manifest & plots."""
    records, invalid_entries = load_dataset_records(cfg)

    seen_hashes: dict[str, str] = {}
    corrupted_files: list[dict[str, str]] = []
    duplicate_files: list[dict[str, str]] = []
    clean_rows: list[dict[str, Any]] = []

    dimensions_counter: Counter[str] = Counter()
    channels_counter: Counter[int] = Counter()
    formats_counter: Counter[str] = Counter()

    for rec in records:
        formats_counter[rec.extension] += 1
        img = read_image_safe(rec.path, cv2.IMREAD_UNCHANGED)
        if img is None or img.size == 0:
            corrupted_files.append({"image_id": rec.image_id, "path": str(rec.path), "reason": "unreadable_or_empty"})
            continue

        h, w = img.shape[:2]
        ch = 1 if img.ndim == 2 else int(img.shape[2])
        if h < cfg.min_image_dim or w < cfg.min_image_dim:
            corrupted_files.append(
                {
                    "image_id": rec.image_id,
                    "path": str(rec.path),
                    "reason": f"below_min_dim:{w}x{h}",
                }
            )
            continue

        md5 = _compute_md5(rec.path)
        if md5 in seen_hashes:
            duplicate_files.append(
                {
                    "image_id": rec.image_id,
                    "path": str(rec.path),
                    "duplicate_of": seen_hashes[md5],
                    "md5": md5,
                }
            )
            continue
        seen_hashes[md5] = rec.image_id

        dimensions_counter[f"{w}x{h}"] += 1
        channels_counter[ch] += 1
        clean_rows.append(
            {
                "image_id": rec.image_id,
                "split": rec.split,
                "label": rec.label,
                "path": str(rec.path),
                "extension": rec.extension,
                "width": int(w),
                "height": int(h),
                "channels": ch,
                "file_size_bytes": rec.file_size_bytes,
                "mean_intensity": round(float(img.mean()), 2),
                "std_intensity": round(float(img.std()), 2),
                "md5": md5,
            }
        )

    manifest_df = pd.DataFrame(clean_rows)
    manifest_df.to_csv(cfg.cleaned_manifest, index=False)

    classes = sorted(manifest_df["label"].unique(), key=natural_label_key)
    class_by_split: dict[str, dict[str, int]] = {}
    for split_name in sorted(manifest_df["split"].unique()):
        cnts = manifest_df[manifest_df["split"] == split_name]["label"].value_counts().to_dict()
        class_by_split[split_name] = {k: int(cnts[k]) for k in sorted(cnts, key=natural_label_key)}

    report: dict[str, Any] = {
        "total_scanned": len(records),
        "clean_images": len(manifest_df),
        "corrupted_images": len(corrupted_files),
        "duplicates_removed": len(duplicate_files),
        "invalid_label_entries": len(invalid_entries),
        "num_classes": len(classes),
        "classes": classes,
        "formats": dict(formats_counter),
        "dimensions": dict(dimensions_counter),
        "channels": {str(k): int(v) for k, v in channels_counter.items()},
        "splits": {k: int(v) for k, v in manifest_df["split"].value_counts().to_dict().items()},
        "class_distribution": class_by_split,
        "imbalance": {s: _imbalance_stats(c) for s, c in class_by_split.items()},
        "corrupted_samples": corrupted_files[:50],
        "duplicate_samples": duplicate_files[:50],
        "cleaned_manifest_path": str(cfg.cleaned_manifest),
    }

    report_path = cfg.reports_dir / "cleaning_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if generate_plots and not manifest_df.empty:
        _plot_class_distribution(manifest_df, cfg.figures_dir / "class_distribution.png")
        _plot_dimensions_distribution(manifest_df, cfg.figures_dir / "dimensions_distribution.png")
        _plot_class_examples(manifest_df, cfg.figures_dir / "class_examples.png")
        _plot_quality_summary(report, cfg.figures_dir / "dataset_quality_summary.png")

    return report
