"""Centralized configuration and path management for the Hand Gesture Recognition project."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_path(base: Path, raw_path: str) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (base / p).resolve()


@dataclass
class ProjectConfig:
    """Resolved project paths and pipeline hyperparameters."""

    project_root: Path = PROJECT_ROOT
    random_state: int = 42

    train_dir: Path = field(default_factory=lambda: (PROJECT_ROOT / "../train/train").resolve())
    test_dir: Path = field(default_factory=lambda: (PROJECT_ROOT / "../test/test").resolve())
    processed_dir: Path = field(default_factory=lambda: (PROJECT_ROOT / "data/processed").resolve())
    cleaned_manifest: Path = field(default_factory=lambda: (PROJECT_ROOT / "data/processed/cleaned_manifest.csv").resolve())
    landmarks_csv: Path = field(default_factory=lambda: (PROJECT_ROOT / "data/processed/landmarks.csv").resolve())
    extraction_failures_csv: Path = field(default_factory=lambda: (PROJECT_ROOT / "data/processed/extraction_failures.csv").resolve())
    prepared_dataset: Path = field(default_factory=lambda: (PROJECT_ROOT / "data/processed/prepared_dataset.joblib").resolve())

    models_dir: Path = field(default_factory=lambda: (PROJECT_ROOT / "models").resolve())
    best_model: Path = field(default_factory=lambda: (PROJECT_ROOT / "models/best_model.joblib").resolve())
    legacy_model: Path = field(default_factory=lambda: (PROJECT_ROOT / "models/gesture_model.joblib").resolve())
    svm_model: Path = field(default_factory=lambda: (PROJECT_ROOT / "models/svm_model.joblib").resolve())
    rf_model: Path = field(default_factory=lambda: (PROJECT_ROOT / "models/rf_model.joblib").resolve())
    scaler: Path = field(default_factory=lambda: (PROJECT_ROOT / "models/scaler.joblib").resolve())
    label_encoder: Path = field(default_factory=lambda: (PROJECT_ROOT / "models/label_encoder.joblib").resolve())
    model_metadata: Path = field(default_factory=lambda: (PROJECT_ROOT / "models/model_metadata.json").resolve())

    results_dir: Path = field(default_factory=lambda: (PROJECT_ROOT / "results").resolve())
    figures_dir: Path = field(default_factory=lambda: (PROJECT_ROOT / "results/figures").resolve())
    reports_dir: Path = field(default_factory=lambda: (PROJECT_ROOT / "results/reports").resolve())

    supported_extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    min_image_dim: int = 16
    max_sample_images_per_class: int = 5

    # Preprocessing parameters
    target_size: int = 192
    silhouette_max_dim: int = 96
    silhouette_upscale: int = 128
    silhouette_threshold: int = 90
    wrist_extension_px: int = 30
    pad_ratio: float = 0.50
    shade_min: float = 0.60
    blur_kernel: int = 5

    # MediaPipe parameters
    max_num_hands: int = 1
    model_complexity: int = 1
    static_min_detection_confidence: float = 0.05
    video_min_detection_confidence: float = 0.50
    video_min_tracking_confidence: float = 0.50
    enable_fallback_passes: bool = True

    # Training parameters
    test_size: float = 0.25
    use_mirror_augmentation: bool = True
    cv_folds: int = 3
    svm_grid: dict[str, Any] = field(
        default_factory=lambda: {"C": [1, 10, 50], "gamma": ["scale", 0.01], "kernel": ["rbf"]}
    )
    rf_grid: dict[str, Any] = field(
        default_factory=lambda: {"n_estimators": [150, 300], "max_depth": [None, 25], "min_samples_split": [2, 5]}
    )

    # Inference parameters
    smoothing_window: int = 7
    confidence_threshold: float = 0.35
    webcam_index: int = 0

    def ensure_dirs(self) -> None:
        """Create output directories if they do not exist."""
        for directory in (self.processed_dir, self.models_dir, self.results_dir, self.figures_dir, self.reports_dir):
            directory.mkdir(parents=True, exist_ok=True)


def load_config(config_path: str | Path | None = None) -> ProjectConfig:
    """Load configuration from config.yaml and resolve dataset directories."""
    cfg_file = Path(config_path) if config_path else (PROJECT_ROOT / "config.yaml")
    raw: dict[str, Any] = {}
    if cfg_file.exists():
        with cfg_file.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}

    paths = raw.get("paths", {})
    data = raw.get("data", {})
    prep = raw.get("preprocessing", {})
    mp_cfg = raw.get("mediapipe", {})
    train_cfg = raw.get("training", {})
    inf_cfg = raw.get("inference", {})
    proj_cfg = raw.get("project", {})

    train_dir = _resolve_path(PROJECT_ROOT, paths.get("train_dir", "../train/train"))
    if not train_dir.exists():
        fallback_train = _resolve_path(PROJECT_ROOT, paths.get("fallback_train_dir", "data/test/train/train"))
        if fallback_train.exists():
            train_dir = fallback_train

    test_dir = _resolve_path(PROJECT_ROOT, paths.get("test_dir", "../test/test"))
    if not test_dir.exists():
        fallback_test = _resolve_path(PROJECT_ROOT, paths.get("fallback_test_dir", "data/test/test"))
        if fallback_test.exists():
            test_dir = fallback_test

    cfg = ProjectConfig(
        project_root=PROJECT_ROOT,
        random_state=int(proj_cfg.get("random_state", 42)),
        train_dir=train_dir,
        test_dir=test_dir,
        processed_dir=_resolve_path(PROJECT_ROOT, paths.get("processed_dir", "data/processed")),
        cleaned_manifest=_resolve_path(PROJECT_ROOT, paths.get("cleaned_manifest", "data/processed/cleaned_manifest.csv")),
        landmarks_csv=_resolve_path(PROJECT_ROOT, paths.get("landmarks_csv", "data/processed/landmarks.csv")),
        extraction_failures_csv=_resolve_path(
            PROJECT_ROOT, paths.get("extraction_failures_csv", "data/processed/extraction_failures.csv")
        ),
        prepared_dataset=_resolve_path(PROJECT_ROOT, paths.get("prepared_dataset", "data/processed/prepared_dataset.joblib")),
        models_dir=_resolve_path(PROJECT_ROOT, paths.get("models_dir", "models")),
        best_model=_resolve_path(PROJECT_ROOT, paths.get("best_model", "models/best_model.joblib")),
        legacy_model=_resolve_path(PROJECT_ROOT, paths.get("legacy_model", "models/gesture_model.joblib")),
        svm_model=_resolve_path(PROJECT_ROOT, paths.get("svm_model", "models/svm_model.joblib")),
        rf_model=_resolve_path(PROJECT_ROOT, paths.get("rf_model", "models/rf_model.joblib")),
        scaler=_resolve_path(PROJECT_ROOT, paths.get("scaler", "models/scaler.joblib")),
        label_encoder=_resolve_path(PROJECT_ROOT, paths.get("label_encoder", "models/label_encoder.joblib")),
        model_metadata=_resolve_path(PROJECT_ROOT, paths.get("model_metadata", "models/model_metadata.json")),
        results_dir=_resolve_path(PROJECT_ROOT, paths.get("results_dir", "results")),
        figures_dir=_resolve_path(PROJECT_ROOT, paths.get("figures_dir", "results/figures")),
        reports_dir=_resolve_path(PROJECT_ROOT, paths.get("reports_dir", "results/reports")),
        supported_extensions=tuple(data.get("supported_extensions", [".jpg", ".jpeg", ".png", ".bmp", ".webp"])),
        min_image_dim=int(data.get("min_image_dim", 16)),
        max_sample_images_per_class=int(data.get("max_sample_images_per_class", 5)),
        target_size=int(prep.get("target_size", 224)),
        silhouette_max_dim=int(prep.get("silhouette_max_dim", 96)),
        silhouette_upscale=int(prep.get("silhouette_upscale", 128)),
        silhouette_threshold=int(prep.get("silhouette_threshold", 90)),
        wrist_extension_px=int(prep.get("wrist_extension_px", 30)),
        pad_ratio=float(prep.get("pad_ratio", 0.50)),
        shade_min=float(prep.get("shade_min", 0.60)),
        blur_kernel=int(prep.get("blur_kernel", 5)),
        max_num_hands=int(mp_cfg.get("max_num_hands", 1)),
        model_complexity=int(mp_cfg.get("model_complexity", 1)),
        static_min_detection_confidence=float(mp_cfg.get("static_min_detection_confidence", 0.05)),
        video_min_detection_confidence=float(mp_cfg.get("video_min_detection_confidence", 0.50)),
        video_min_tracking_confidence=float(mp_cfg.get("video_min_tracking_confidence", 0.50)),
        enable_fallback_passes=bool(mp_cfg.get("enable_fallback_passes", True)),
        test_size=float(train_cfg.get("test_size", 0.25)),
        use_mirror_augmentation=bool(train_cfg.get("use_mirror_augmentation", True)),
        cv_folds=int(train_cfg.get("cv_folds", 3)),
        svm_grid=train_cfg.get("svm", {"C": [1, 10, 50], "gamma": ["scale", 0.01], "kernel": ["rbf"]}),
        rf_grid=train_cfg.get("random_forest", {"n_estimators": [150, 300], "max_depth": [None, 25], "min_samples_split": [2, 5]}),
        smoothing_window=int(inf_cfg.get("smoothing_window", 7)),
        confidence_threshold=float(inf_cfg.get("confidence_threshold", 0.35)),
        webcam_index=int(inf_cfg.get("webcam_index", 0)),
    )
    cfg.ensure_dirs()
    return cfg
