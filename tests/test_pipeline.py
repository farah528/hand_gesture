"""Automated tests for the Hand Gesture Recognition pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from src.config import ProjectConfig, load_config
from src.data_cleaning import clean_dataset, inspect_dataset
from src.data_loader import load_dataset_records, natural_label_key, read_image_safe
from src.dataset_preparation import prepare_dataset
from src.evaluation import evaluate_model
from src.feature_extraction import extract_features_dataset
from src.hand_detector import FEATURE_DIM, HandLandmarkExtractor, landmarks_to_features
from src.inference import GesturePredictor
from src.preprocessing import is_silhouette_image, pad_to_square, preprocess_for_mediapipe
from src.training import train_and_compare_models


def _make_synthetic_hand_silhouette(seed: int = 0, variant: int = 0, split_offset: int = 0) -> np.ndarray:
    """Create a 50x50 unique synthetic hand silhouette for fast deterministic testing."""
    canvas = np.zeros((50, 50), dtype=np.uint8)
    # Palm
    cv2.ellipse(canvas, (25, 34), (9, 11), 0, 0, 360, 255, -1)
    # Wrist
    cv2.rectangle(canvas, (19, 40), (31, 49), 255, -1)
    # Fingers depending on variant (0=open 5 fingers, 1=2-finger V)
    if variant == 0:
        fingers = [((14, 28), (9, 16)), ((20, 24), (18, 7)), ((25, 22), (25, 5)), ((30, 24), (32, 8)), ((34, 28), (39, 14))]
    else:
        fingers = [((21, 24), (16, 7)), ((28, 24), (33, 7))]
    for p1, p2 in fingers:
        cv2.line(canvas, p1, p2, 255, 3)
    # Unique pixel tag inside wrist so each synthetic image has a distinct MD5
    tag_x = 20 + (seed % 10)
    tag_y = 42 + ((seed + split_offset) % 6)
    canvas[tag_y, tag_x] = 200
    return canvas


def _build_temp_config(tmp_path: Path) -> ProjectConfig:
    train_dir = tmp_path / "raw" / "train"
    test_dir = tmp_path / "raw" / "test"
    for s_off, (split_dir, count) in enumerate(((train_dir, 8), (test_dir, 3))):
        for cls in ("0", "1"):
            cls_dir = split_dir / cls
            cls_dir.mkdir(parents=True, exist_ok=True)
            for idx in range(count):
                img = _make_synthetic_hand_silhouette(seed=idx, variant=int(cls), split_offset=s_off * 100)
                cv2.imwrite(str(cls_dir / f"img_{idx}.jpg"), img)

    cfg = ProjectConfig(
        project_root=tmp_path,
        train_dir=train_dir,
        test_dir=test_dir,
        processed_dir=tmp_path / "data" / "processed",
        cleaned_manifest=tmp_path / "data" / "processed" / "cleaned_manifest.csv",
        landmarks_csv=tmp_path / "data" / "processed" / "landmarks.csv",
        extraction_failures_csv=tmp_path / "data" / "processed" / "extraction_failures.csv",
        prepared_dataset=tmp_path / "data" / "processed" / "prepared_dataset.joblib",
        models_dir=tmp_path / "models",
        best_model=tmp_path / "models" / "best_model.joblib",
        legacy_model=tmp_path / "models" / "gesture_model.joblib",
        svm_model=tmp_path / "models" / "svm_model.joblib",
        rf_model=tmp_path / "models" / "rf_model.joblib",
        scaler=tmp_path / "models" / "scaler.joblib",
        label_encoder=tmp_path / "models" / "label_encoder.joblib",
        model_metadata=tmp_path / "models" / "model_metadata.json",
        results_dir=tmp_path / "results",
        figures_dir=tmp_path / "results" / "figures",
        reports_dir=tmp_path / "results" / "reports",
        cv_folds=2,
    )
    cfg.ensure_dirs()
    return cfg


def test_natural_label_sorting() -> None:
    labels = ["10", "2", "0", "19", "1"]
    assert sorted(labels, key=natural_label_key) == ["0", "1", "2", "10", "19"]


def test_dataset_loading_and_cleaning(tmp_path: Path) -> None:
    cfg = _build_temp_config(tmp_path)
    # Add a corrupted image and an exact duplicate to verify cleaning catches both
    corrupted = cfg.train_dir / "0" / "broken.jpg"
    corrupted.write_bytes(b"not_an_image")
    dup_src = cfg.train_dir / "0" / "img_0.jpg"
    dup_dst = cfg.train_dir / "0" / "img_0_copy.jpg"
    dup_dst.write_bytes(dup_src.read_bytes())

    records, invalid = load_dataset_records(cfg)
    assert len(records) == 24  # 22 valid + 1 corrupted + 1 duplicate
    assert len(invalid) == 0

    insp = inspect_dataset(cfg)
    assert insp["num_classes"] == 2

    clean_rep = clean_dataset(cfg, generate_plots=False)
    assert clean_rep["corrupted_images"] == 1
    assert clean_rep["duplicates_removed"] == 1
    assert clean_rep["clean_images"] == 22
    assert cfg.cleaned_manifest.exists()


def test_image_preprocessing() -> None:
    sil = _make_synthetic_hand_silhouette()
    assert is_silhouette_image(sil)
    rgb_sil, used_sil = preprocess_for_mediapipe(sil, target_size=192)
    assert used_sil is True
    assert rgb_sil.shape == (192, 192, 3)
    assert rgb_sil.dtype == np.uint8

    # Natural RGB photo should not trigger silhouette conditioning
    natural = np.random.randint(40, 210, size=(240, 320, 3), dtype=np.uint8)
    assert is_silhouette_image(natural) is False
    rgb_nat, used_sil_nat = preprocess_for_mediapipe(natural, target_size=192)
    assert used_sil_nat is False
    assert rgb_nat.shape == (192, 192, 3)

    sq = pad_to_square(np.zeros((60, 100, 3), dtype=np.uint8))
    assert sq.shape == (100, 100, 3)

    with pytest.raises(ValueError):
        preprocess_for_mediapipe(np.array([], dtype=np.uint8))


def test_landmark_extraction_and_feature_dimensions() -> None:
    class _Lm:
        def __init__(self, x: float, y: float, z: float) -> None:
            self.x, self.y, self.z = x, y, z

    class _HandLm:
        def __init__(self) -> None:
            self.landmark = [_Lm(0.5 + 0.01 * i, 0.5 - 0.01 * i, -0.005 * i) for i in range(21)]

    feats = landmarks_to_features(_HandLm(), width=192, height=192)
    assert feats.shape == (FEATURE_DIM,)
    assert np.allclose(feats[:3], [0.0, 0.0, 0.0])  # wrist centered at origin
    assert np.isfinite(feats).all()

    # Also test real MediaPipe extraction on an existing dataset sample if available
    real_cfg = load_config()
    sample_path = real_cfg.train_dir / "0" / "1.jpg"
    if sample_path.exists():
        img = read_image_safe(sample_path, cv2.IMREAD_UNCHANGED)
        assert img is not None
        with HandLandmarkExtractor(cfg=real_cfg, static_image_mode=True) as ext:
            res = ext.extract_from_image(img)
            assert res.detected is True
            assert res.features is not None
            assert res.features.shape == (FEATURE_DIM,)


def test_training_loading_and_prediction_end_to_end(tmp_path: Path) -> None:
    cfg = _build_temp_config(tmp_path)
    clean_dataset(cfg, generate_plots=False)

    # Create deterministic 63-D landmark CSV representing 2 distinct classes
    rng = np.random.default_rng(42)
    rows = []
    manifest = pd.read_csv(cfg.cleaned_manifest)
    for _, r in manifest.iterrows():
        cls = int(r["label"])
        base = np.zeros(FEATURE_DIM, dtype=np.float32)
        base[3::3] = 0.25 if cls == 0 else -0.25
        base[4::3] = -0.35 if cls == 0 else 0.45
        noise = rng.normal(0, 0.03, size=FEATURE_DIM).astype(np.float32)
        vec = base + noise
        vec[:3] = 0.0
        rows.append([r["image_id"], r["split"], str(cls), r["path"], "Right", 0.99, 1, *vec.tolist()])

    cols = ["image_id", "split", "label", "image_path", "handedness", "detection_score", "detection_pass"] + [
        f"f{i}" for i in range(FEATURE_DIM)
    ]
    pd.DataFrame(rows, columns=cols).to_csv(cfg.landmarks_csv, index=False)

    prep_rep = prepare_dataset(cfg, use_mirror_augmentation=False)
    assert prep_rep["num_classes"] == 2
    assert prep_rep["feature_dim"] == FEATURE_DIM

    train_rep = train_and_compare_models(
        cfg,
        models_to_train=("SVM", "RandomForest"),
        svm_params={"C": 1.0, "gamma": "scale", "kernel": "rbf"},
        rf_params={"n_estimators": 20, "max_depth": 5, "min_samples_split": 2},
        use_grid_search=False,
    )
    assert train_rep["best_model_name"] in ("SVM", "RandomForest")
    assert cfg.best_model.exists()
    assert cfg.scaler.exists()
    assert cfg.label_encoder.exists()

    eval_rep = evaluate_model(cfg)
    assert eval_rep["accuracy"] >= 0.8

    with GesturePredictor(cfg=cfg, static_image_mode=True) as predictor:
        # Invalid input should raise ValueError
        with pytest.raises(ValueError):
            predictor.predict_image(np.array([], dtype=np.uint8))

        # Blank image should cleanly return hand_detected=False
        blank = np.zeros((100, 100, 3), dtype=np.uint8)
        pred_blank = predictor.predict_image(blank)
        assert pred_blank.hand_detected is False

        # Video inference on a synthetic MP4 file
        vid_path = tmp_path / "sample.mp4"
        out_vid_path = tmp_path / "out.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(vid_path), fourcc, 10.0, (120, 120))
        for _ in range(6):
            writer.write(np.zeros((120, 120, 3), dtype=np.uint8))
        writer.release()

        vid_res = predictor.predict_video(vid_path, output_path=out_vid_path, frame_stride=2)
        assert vid_res["processed_frames"] == 3
        assert out_vid_path.exists()
        assert len(vid_res["timeline"]) == 3


def test_missing_model_files_raises_file_not_found(tmp_path: Path) -> None:
    cfg = _build_temp_config(tmp_path)
    with pytest.raises(FileNotFoundError):
        GesturePredictor(cfg=cfg, static_image_mode=True)


def test_real_dataset_extraction_smoke(tmp_path: Path) -> None:
    """Verify full feature extraction module on 2 real dataset samples."""
    real_cfg = load_config()
    sample0 = real_cfg.train_dir / "0" / "1.jpg"
    sample5 = real_cfg.train_dir / "5" / "1.jpg"
    if not (sample0.exists() and sample5.exists()):
        pytest.skip("Real dataset not available")

    cfg = _build_temp_config(tmp_path)
    manifest = pd.DataFrame(
        [
            {"image_id": "train/0/1.jpg", "split": "train", "label": "0", "path": str(sample0)},
            {"image_id": "train/5/1.jpg", "split": "train", "label": "5", "path": str(sample5)},
        ]
    )
    manifest.to_csv(cfg.cleaned_manifest, index=False)
    rep = extract_features_dataset(cfg, workers=1, show_progress=False)
    assert rep["total_processed"] == 2
    assert rep["total_detected"] == 2
    df = pd.read_csv(cfg.landmarks_csv)
    assert len(df) == 2
    assert len([c for c in df.columns if c.startswith("f")]) == FEATURE_DIM
