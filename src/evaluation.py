"""Phase 6: Standalone model evaluation, per-class breakdown, and error analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import ProjectConfig
from src.data_loader import read_image_safe


def _plot_per_class_f1(per_class_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(13, 4.8))
    colors = ["#10B981" if v >= 0.85 else ("#F59E0B" if v >= 0.65 else "#EF4444") for v in per_class_df["f1_score"]]
    bars = ax.bar(per_class_df["class"], per_class_df["f1_score"], color=colors)
    ax.set_ylim(0, 1.1)
    ax.set_title("Per-Class F1-Score on Test Set", fontsize=13, fontweight="bold")
    ax.set_xlabel("Gesture Class")
    ax.set_ylabel("F1-Score")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, per_class_df["f1_score"]):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.015, f"{val:.2f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_misclassified_examples(errors: list[dict[str, Any]], out_path: Path) -> None:
    if not errors:
        return
    samples = errors[:12]
    cols = min(4, len(samples))
    rows = int(np.ceil(len(samples) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.8, rows * 2.8))
    axes_flat = np.array(axes).reshape(-1) if len(samples) > 1 else [axes]

    for idx, err in enumerate(samples):
        ax = axes_flat[idx]
        img = read_image_safe(err["image_path"], cv2.IMREAD_COLOR)
        if img is not None:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(
            f"True: {err['true_label']} | Pred: {err['predicted_label']}\nConf: {err['confidence']:.2f}",
            fontsize=9,
            color="#B91C1C",
        )
        ax.axis("off")

    for j in range(len(samples), len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle("Sample Misclassified Test Images", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate_model(cfg: ProjectConfig, model_path: Path | None = None) -> dict[str, Any]:
    """Run full evaluation and error analysis on the held-out test set."""
    target_model_path = model_path or cfg.best_model
    if not target_model_path.exists():
        raise FileNotFoundError(f"Trained model not found at {target_model_path}. Run training first.")
    if not cfg.prepared_dataset.exists():
        raise FileNotFoundError(f"Prepared dataset not found at {cfg.prepared_dataset}. Run prepare first.")

    model = joblib.load(target_model_path)
    bundle = joblib.load(cfg.prepared_dataset)
    label_encoder = joblib.load(cfg.label_encoder)

    X_test: np.ndarray = bundle["X_test"]
    y_test: np.ndarray = bundle["y_test"]
    test_ids: list[str] = bundle.get("test_image_ids", [f"test_{i}" for i in range(len(y_test))])
    test_paths: list[str] = bundle.get("test_image_paths", ["" for _ in range(len(y_test))])
    class_names = [str(c) for c in label_encoder.classes_]

    y_pred = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_test)
        confidences = probs.max(axis=1)
    else:
        confidences = np.ones(len(y_pred), dtype=np.float32)

    acc = float(accuracy_score(y_test, y_pred))
    prec_macro = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    prec_weighted = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
    rec_macro = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    rec_weighted = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
    f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    f1_weighted = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

    labels_idx = list(range(len(class_names)))
    cm = confusion_matrix(y_test, y_pred, labels=labels_idx)
    rep_dict = classification_report(
        y_test,
        y_pred,
        labels=labels_idx,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    per_class_rows = [
        {
            "class": cls,
            "precision": round(float(rep_dict[cls]["precision"]), 4),
            "recall": round(float(rep_dict[cls]["recall"]), 4),
            "f1_score": round(float(rep_dict[cls]["f1-score"]), 4),
            "support": int(rep_dict[cls]["support"]),
        }
        for cls in class_names
    ]
    per_class_df = pd.DataFrame(per_class_rows)
    per_class_df.to_csv(cfg.reports_dir / "per_class_metrics.csv", index=False)

    # Plot evaluation confusion matrix and per-class F1
    fig_size = max(7.0, min(14.0, len(class_names) * 0.55 + 2.5))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_title("Test Set Evaluation Confusion Matrix", fontsize=13, fontweight="bold")
    ax.set_ylabel("True Class")
    ax.set_xlabel("Predicted Class")
    fig.tight_layout()
    fig.savefig(cfg.figures_dir / "evaluation_confusion_matrix.png", dpi=150)
    plt.close(fig)

    _plot_per_class_f1(per_class_df, cfg.figures_dir / "per_class_f1.png")

    # Error analysis
    mis_idx = np.where(y_test != y_pred)[0]
    correct_idx = np.where(y_test == y_pred)[0]

    errors: list[dict[str, Any]] = []
    pair_counts: dict[tuple[str, str], int] = {}
    for idx in mis_idx:
        true_lbl = class_names[int(y_test[idx])]
        pred_lbl = class_names[int(y_pred[idx])]
        pair_counts[(true_lbl, pred_lbl)] = pair_counts.get((true_lbl, pred_lbl), 0) + 1
        errors.append(
            {
                "image_id": test_ids[idx],
                "image_path": test_paths[idx],
                "true_label": true_lbl,
                "predicted_label": pred_lbl,
                "confidence": round(float(confidences[idx]), 4),
            }
        )

    errors.sort(key=lambda e: e["confidence"], reverse=True)
    top_confusions = [
        {"true_label": t, "predicted_label": p, "count": cnt}
        for (t, p), cnt in sorted(pair_counts.items(), key=lambda kv: kv[1], reverse=True)[:10]
    ]

    if errors:
        _plot_misclassified_examples(errors, cfg.figures_dir / "misclassified_examples.png")

    error_report = {
        "total_test_samples": int(len(y_test)),
        "correct_predictions": int(len(correct_idx)),
        "misclassified_predictions": int(len(mis_idx)),
        "error_rate_pct": round(100.0 * len(mis_idx) / max(1, len(y_test)), 2),
        "mean_confidence_correct": round(float(confidences[correct_idx].mean()), 4) if len(correct_idx) else 0.0,
        "mean_confidence_incorrect": round(float(confidences[mis_idx].mean()), 4) if len(mis_idx) else 0.0,
        "top_confused_pairs": top_confusions,
        "sample_misclassified": errors[:30],
    }
    (cfg.reports_dir / "error_analysis.json").write_text(json.dumps(error_report, indent=2), encoding="utf-8")

    evaluation_report = {
        "model_path": str(target_model_path),
        "num_classes": len(class_names),
        "test_samples": int(len(y_test)),
        "accuracy": round(acc, 4),
        "precision_macro": round(prec_macro, 4),
        "precision_weighted": round(prec_weighted, 4),
        "recall_macro": round(rec_macro, 4),
        "recall_weighted": round(rec_weighted, 4),
        "f1_macro": round(f1_macro, 4),
        "f1_weighted": round(f1_weighted, 4),
        "per_class": per_class_rows,
        "confusion_matrix": cm.tolist(),
        "classes": class_names,
        "error_analysis": error_report,
    }
    (cfg.reports_dir / "evaluation_report.json").write_text(
        json.dumps(evaluation_report, indent=2), encoding="utf-8"
    )
    return evaluation_report
