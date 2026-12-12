"""Dataset discovery and raw image loading utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from src.config import ProjectConfig


def natural_label_key(label: str) -> tuple[int, int | str]:
    """Sort numeric class names (e.g. '0'..'19') numerically before text names."""
    return (0, int(label)) if label.isdigit() else (1, label)


@dataclass(frozen=True)
class ImageRecord:
    """Raw dataset file entry discovered on disk."""

    image_id: str
    split: str
    label: str
    path: Path
    extension: str
    file_size_bytes: int


def discover_split_records(
    split_dir: Path,
    split_name: str,
    supported_extensions: Iterable[str],
) -> tuple[list[ImageRecord], list[dict[str, str]]]:
    """Scan a split directory (<split_dir>/<class>/<image>) for image records and stray files."""
    if not split_dir.exists():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")

    exts = {e.lower() for e in supported_extensions}
    records: list[ImageRecord] = []
    invalid_entries: list[dict[str, str]] = []

    for entry in sorted(split_dir.iterdir(), key=lambda p: natural_label_key(p.name)):
        if not entry.is_dir():
            invalid_entries.append(
                {
                    "split": split_name,
                    "path": str(entry),
                    "reason": "missing_or_invalid_label_non_directory",
                }
            )
            continue

        label = entry.name.strip()
        if not label:
            invalid_entries.append(
                {"split": split_name, "path": str(entry), "reason": "empty_label_name"}
            )
            continue

        for file_path in sorted(entry.iterdir(), key=lambda p: natural_label_key(p.stem)):
            if not file_path.is_file():
                continue
            ext = file_path.suffix.lower()
            if ext not in exts:
                invalid_entries.append(
                    {
                        "split": split_name,
                        "path": str(file_path),
                        "reason": f"unsupported_extension:{ext or 'none'}",
                    }
                )
                continue

            image_id = f"{split_name}/{label}/{file_path.name}"
            records.append(
                ImageRecord(
                    image_id=image_id,
                    split=split_name,
                    label=label,
                    path=file_path,
                    extension=ext,
                    file_size_bytes=file_path.stat().st_size,
                )
            )

    return records, invalid_entries


def load_dataset_records(cfg: ProjectConfig) -> tuple[list[ImageRecord], list[dict[str, str]]]:
    """Discover all records across train and test splits."""
    all_records: list[ImageRecord] = []
    invalid_entries: list[dict[str, str]] = []

    for split_name, split_dir in (("train", cfg.train_dir), ("test", cfg.test_dir)):
        if split_dir.exists():
            recs, inv = discover_split_records(split_dir, split_name, cfg.supported_extensions)
            all_records.extend(recs)
            invalid_entries.extend(inv)

    if not all_records:
        raise RuntimeError(
            f"No dataset images found in {cfg.train_dir} or {cfg.test_dir}."
        )
    return all_records, invalid_entries


def read_image_safe(image_path: str | Path, flags: int = cv2.IMREAD_UNCHANGED) -> np.ndarray | None:
    """Read an image safely using imdecode to support Unicode/Windows paths."""
    path = Path(image_path)
    if not path.is_file():
        return None
    try:
        raw = np.fromfile(str(path), dtype=np.uint8)
        if raw.size == 0:
            return None
        return cv2.imdecode(raw, flags)
    except Exception:
        return None
