"""Phase 4: Dataset preparation, splitting, mirror augmentation, scaling, and serialization."""

from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.config import ProjectConfig
from src.data_loader import natural_label_key
from src.hand_detector import FEATURE_COLUMNS


def _mirror_landmarks_batch(X: np.ndarray) -> np.ndarray:
    """Apply horizontal hand mirror augmentation (x -> -x) on 63-D landmark vectors."""
    mirrored = X.copy().reshape(-1, 21, 3)
    mirrored[:, :, 0] *= -1.0
    return mirrored.reshape(-1, 63)


def prepare_dataset(
    cfg: ProjectConfig,
    *,
    use_mirror_augmentation: bool | None = None,
    test_size: float | None = None,
    min_samples_per_class: int = 5,
) -> dict[str, Any]:
    """
    Separate features and labels, encode classes, create leak-free splits,
    fit StandardScaler strictly on X_train, and persist preparation artifacts.
    """
    if not cfg.landmarks_csv.exists():
        raise FileNotFoundError(
            f"Landmarks dataset not found at {cfg.landmarks_csv}. Run feature extraction first."
        )

    df = pd.read_csv(cfg.landmarks_csv, dtype={"label": str, "split": str})
    if df.empty:
        raise ValueError("Landmarks CSV is empty; cannot prepare dataset.")

    # Filter out NaNs/infs in landmark features if any
    valid_mask = np.isfinite(df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)).all(axis=1)
    df = df[valid_mask].reset_index(drop=True)

    mirror_aug = (
        cfg.use_mirror_augmentation
        if use_mirror_augmentation is None
        else use_mirror_augmentation
    )
    split_ratio = cfg.test_size if test_size is None else test_size

    has_predefined_splits = set(df["split"].unique()) >= {"train", "test"}
    dropped_classes: list[str] = []

    if has_predefined_splits:
        train_df = df[df["split"] == "train"].copy()
        test_df = df[df["split"] == "test"].copy()

        # Keep classes represented adequately in train and present in test
        train_counts = train_df["label"].value_counts()
        test_counts = test_df["label"].value_counts()
        valid_classes = sorted(
            [
                c
                for c in set(train_counts.index) & set(test_counts.index)
                if train_counts[c] >= min_samples_per_class and test_counts[c] >= 1
            ],
            key=natural_label_key,
        )
        all_classes = sorted(df["label"].unique(), key=natural_label_key)
        dropped_classes = [c for c in all_classes if c not in valid_classes]

        train_df = train_df[train_df["label"].isin(valid_classes)].reset_index(drop=True)
        test_df = test_df[test_df["label"].isin(valid_classes)].reset_index(drop=True)
        split_strategy = "predefined_train_test_split"
    else:
        counts = df["label"].value_counts()
        valid_classes = sorted(
            [c for c, n in counts.items() if n >= max(2, min_samples_per_class)],
            key=natural_label_key,
        )
        dropped_classes = [c for c in sorted(df["label"].unique(), key=natural_label_key) if c not in valid_classes]
        if len(valid_classes) < 2:
            raise RuntimeError(
                f"Need at least 2 valid gesture classes after extraction, found {len(valid_classes)}."
            )
        df = df[df["label"].isin(valid_classes)].reset_index(drop=True)
        train_df, test_df = train_test_split(
            df,
            test_size=split_ratio,
            stratify=df["label"],
            random_state=cfg.random_state,
        )
        train_df = train_df.reset_index(drop=True)
        test_df = test_df.reset_index(drop=True)
        split_strategy = "stratified_random_split"

    if len(valid_classes) < 2:
        raise RuntimeError(
            f"Need at least 2 valid gesture classes after extraction, found {len(valid_classes)}."
        )

    label_encoder = LabelEncoder()
    label_encoder.classes_ = np.array(valid_classes, dtype=object)

    X_train_raw = train_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_train = label_encoder.transform(train_df["label"].to_numpy())
    X_test_raw = test_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_test = label_encoder.transform(test_df["label"].to_numpy())

    raw_train_samples = len(X_train_raw)
    if mirror_aug:
        X_mirror = _mirror_landmarks_batch(X_train_raw)
        X_train_aug = np.vstack([X_train_raw, X_mirror])
        y_train_aug = np.concatenate([y_train, y_train])
    else:
        X_train_aug = X_train_raw
        y_train_aug = y_train

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_aug)
    X_test_scaled = scaler.transform(X_test_raw)

    prepared_bundle = {
        "X_train": X_train_scaled,
        "y_train": y_train_aug,
        "X_test": X_test_scaled,
        "y_test": y_test,
        "X_train_unscaled": X_train_aug,
        "X_test_unscaled": X_test_raw,
        "test_image_ids": test_df["image_id"].tolist(),
        "test_image_paths": test_df["image_path"].tolist(),
        "classes": valid_classes,
        "feature_columns": FEATURE_COLUMNS,
        "split_strategy": split_strategy,
        "mirror_augmented": mirror_aug,
        "random_state": cfg.random_state,
    }

    joblib.dump(prepared_bundle, cfg.prepared_dataset)
    joblib.dump(scaler, cfg.scaler)
    joblib.dump(label_encoder, cfg.label_encoder)

    report = {
        "split_strategy": split_strategy,
        "random_state": cfg.random_state,
        "mirror_augmentation": mirror_aug,
        "num_classes": len(valid_classes),
        "classes": valid_classes,
        "dropped_classes": dropped_classes,
        "feature_dim": len(FEATURE_COLUMNS),
        "raw_train_samples": raw_train_samples,
        "train_samples_after_augmentation": int(len(X_train_scaled)),
        "test_samples": int(len(X_test_scaled)),
        "train_class_counts": {
            c: int((train_df["label"] == c).sum()) for c in valid_classes
        },
        "test_class_counts": {
            c: int((test_df["label"] == c).sum()) for c in valid_classes
        },
        "prepared_dataset_path": str(cfg.prepared_dataset),
        "scaler_path": str(cfg.scaler),
        "label_encoder_path": str(cfg.label_encoder),
    }
    (cfg.reports_dir / "preparation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
