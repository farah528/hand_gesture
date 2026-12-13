"""Unified CLI runner allowing every pipeline phase to run independently."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import load_config
from src.data_cleaning import clean_dataset, inspect_dataset
from src.dataset_preparation import prepare_dataset
from src.evaluation import evaluate_model
from src.feature_extraction import extract_features_dataset
from src.inference import GesturePredictor, run_webcam_loop
from src.preprocessing import run_preprocessing_showcase
from src.training import train_and_compare_models


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Hand Gesture Recognition Pipeline CLI (independent phase execution)."
    )
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("inspect", help="Inspect raw dataset classes, splits, formats, and imbalance.")
    sub.add_parser("clean", help="Validate images, detect duplicates/corrupted files, save clean manifest & plots.")
    sub.add_parser("preprocess", help="Run preprocessing showcase and generate before/after examples.")

    p_ext = sub.add_parser("extract", help="Run MediaPipe Hands landmark extraction on cleaned dataset.")
    p_ext.add_argument("--max-per-class", type=int, default=None, help="Optional cap per split/class for quick runs.")
    p_ext.add_argument("--workers", type=int, default=None, help="Number of parallel worker processes.")

    p_prep = sub.add_parser("prepare", help="Prepare train/test splits, encoding, and StandardScaler.")
    p_prep.add_argument("--no-mirror", action="store_true", help="Disable horizontal mirror augmentation.")

    p_train = sub.add_parser("train", help="Train and compare SVM and Random Forest classifiers.")
    p_train.add_argument(
        "--models",
        nargs="+",
        choices=["SVM", "RandomForest"],
        default=["SVM", "RandomForest"],
        help="Models to train and compare.",
    )
    p_train.add_argument("--no-grid-search", action="store_true", help="Use default hyperparameters without CV grid search.")

    sub.add_parser("evaluate", help="Evaluate best model on test set and run error analysis.")

    p_img = sub.add_parser("predict-image", help="Predict gesture from a single image file.")
    p_img.add_argument("--image", required=True, help="Path to input image.")
    p_img.add_argument("--output", default=None, help="Optional path to save annotated output image.")

    p_vid = sub.add_parser("predict-video", help="Predict gestures across a video file.")
    p_vid.add_argument("--video", required=True, help="Path to input video.")
    p_vid.add_argument("--output", default=None, help="Optional path to save annotated MP4 video.")
    p_vid.add_argument("--stride", type=int, default=2, help="Process every Nth frame.")

    p_cam = sub.add_parser("webcam", help="Run live webcam hand gesture recognition.")
    p_cam.add_argument("--camera", type=int, default=None, help="Webcam device index.")

    sub.add_parser("all", help="Execute full end-to-end training pipeline (inspect -> evaluate).")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    cfg = load_config(args.config)

    if args.command == "inspect":
        report = inspect_dataset(cfg)
        print(json.dumps(report, indent=2))
    elif args.command == "clean":
        report = clean_dataset(cfg)
        print(json.dumps({k: v for k, v in report.items() if k not in ("corrupted_samples", "duplicate_samples")}, indent=2))
    elif args.command == "preprocess":
        report = run_preprocessing_showcase(cfg)
        print(json.dumps(report, indent=2))
    elif args.command == "extract":
        report = extract_features_dataset(
            cfg,
            max_per_class=args.max_per_class,
            workers=args.workers,
            config_path=args.config,
        )
        print(json.dumps({k: v for k, v in report.items() if k != "per_class_stats"}, indent=2))
    elif args.command == "prepare":
        report = prepare_dataset(cfg, use_mirror_augmentation=not args.no_mirror)
        print(json.dumps(report, indent=2))
    elif args.command == "train":
        report = train_and_compare_models(
            cfg,
            models_to_train=tuple(args.models),
            use_grid_search=not args.no_grid_search,
        )
        print(json.dumps(report, indent=2))
    elif args.command == "evaluate":
        report = evaluate_model(cfg)
        summary = {k: v for k, v in report.items() if k not in ("per_class", "confusion_matrix")}
        print(json.dumps(summary, indent=2))
    elif args.command == "predict-image":
        import cv2
        with GesturePredictor(cfg=cfg, static_image_mode=True) as predictor:
            pred = predictor.predict_image_path(args.image)
            if args.output and pred.annotated_bgr is not None:
                out_p = Path(args.output)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out_p), pred.annotated_bgr)
            print(
                json.dumps(
                    {
                        "hand_detected": pred.hand_detected,
                        "predicted_label": pred.predicted_label,
                        "confidence": pred.confidence,
                        "top_k": pred.top_k,
                        "handedness": pred.handedness,
                        "latency_ms": pred.latency_ms,
                        "status_message": pred.status_message,
                    },
                    indent=2,
                )
            )
    elif args.command == "predict-video":
        with GesturePredictor(cfg=cfg, static_image_mode=False) as predictor:
            res = predictor.predict_video(args.video, output_path=args.output, frame_stride=args.stride)
            summary = {k: v for k, v in res.items() if k not in ("timeline", "sample_frames")}
            print(json.dumps(summary, indent=2))
    elif args.command == "webcam":
        run_webcam_loop(cfg=cfg, camera_index=args.camera)
    elif args.command == "all":
        print("[1/6] Inspecting dataset...")
        inspect_dataset(cfg)
        print("[2/6] Cleaning dataset...")
        clean_dataset(cfg)
        print("[3/6] Generating preprocessing showcase...")
        run_preprocessing_showcase(cfg)
        print("[4/6] Extracting MediaPipe hand landmarks...")
        extract_features_dataset(cfg, config_path=args.config)
        print("[5/6] Preparing dataset splits and scaler...")
        prepare_dataset(cfg)
        print("[6/6] Training, comparing, and evaluating models...")
        train_and_compare_models(cfg)
        eval_rep = evaluate_model(cfg)
        print(
            f"Pipeline complete! Accuracy={eval_rep['accuracy']:.4f}, "
            f"Weighted F1={eval_rep['f1_weighted']:.4f}"
        )


if __name__ == "__main__":
    main()
