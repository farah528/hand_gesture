"""Phase 5: Machine Learning model training, comparison (SVM vs Random Forest), and serialization."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.config import ProjectConfig


def _plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    title: str,
    out_path: Path,
) -> None:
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
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_ylabel("True Class")
    ax.set_xlabel("Predicted Class")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_model_comparison(results: dict[str, dict[str, Any]], out_path: Path) -> None:
    model_names = list(results.keys())
    metrics = [
        ("accuracy", "Accuracy"),
        ("precision_weighted", "Precision (Weighted)"),
        ("recall_weighted", "Recall (Weighted)"),
        ("f1_weighted", "F1-Score (Weighted)"),
        ("f1_macro", "F1-Score (Macro)"),
    ]

    x = np.arange(len(metrics))
    width = 0.34 if len(model_names) == 2 else 0.5
    colors = ["#2563EB", "#10B981", "#F59E0B"]

    fig, ax = plt.subplots(figsize=(11, 5))
    for i, name in enumerate(model_names):
        vals = [results[name][k] for k, _ in metrics]
        offset = (i - (len(model_names) - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width, label=name, color=colors[i % len(colors)])
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.01,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_ylim(0, 1.12)
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metrics])
    ax.set_ylabel("Score")
    ax.set_title("SVM vs Random Forest Performance Comparison", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _evaluate_estimator(
    estimator: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: list[str],
    train_seconds: float,
    best_params: dict[str, Any],
) -> tuple[dict[str, Any], np.ndarray, dict[str, Any]]:
    t0 = time.perf_counter()
    y_pred = estimator.predict(X_test)
    inf_total_ms = (time.perf_counter() - t0) * 1000.0
    inf_per_sample_ms = inf_total_ms / max(1, len(X_test))

    acc = float(accuracy_score(y_test, y_pred))
    prec_w = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
    rec_w = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
    f1_w = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
    f1_m = float(f1_score(y_test, y_pred, average="macro", zero_division=0))

    labels_idx = list(range(len(class_names)))
    cm = confusion_matrix(y_test, y_pred, labels=labels_idx)
    cls_rep = classification_report(
        y_test,
        y_pred,
        labels=labels_idx,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    metrics = {
        "accuracy": round(acc, 4),
        "precision_weighted": round(prec_w, 4),
        "recall_weighted": round(rec_w, 4),
        "f1_weighted": round(f1_w, 4),
        "f1_macro": round(f1_m, 4),
        "train_time_sec": round(train_seconds, 2),
        "inference_ms_per_sample": round(inf_per_sample_ms, 4),
        "best_params": best_params,
    }
    return metrics, cm, cls_rep


def train_and_compare_models(
    cfg: ProjectConfig,
    *,
    models_to_train: tuple[str, ...] = ("SVM", "RandomForest"),
    svm_params: dict[str, Any] | None = None,
    rf_params: dict[str, Any] | None = None,
    use_grid_search: bool = True,
) -> dict[str, Any]:
    """
    Train SVM and/or Random Forest on the prepared dataset, compare on the same test set,
    select the best model objectively, and persist all models and reports via Joblib.
    """
    if not cfg.prepared_dataset.exists():
        raise FileNotFoundError(
            f"Prepared dataset not found at {cfg.prepared_dataset}. Run dataset preparation first."
        )

    bundle = joblib.load(cfg.prepared_dataset)
    scaler = joblib.load(cfg.scaler)
    label_encoder = joblib.load(cfg.label_encoder)

    X_train: np.ndarray = bundle["X_train"]
    y_train: np.ndarray = bundle["y_train"]
    X_test: np.ndarray = bundle["X_test"]
    y_test: np.ndarray = bundle["y_test"]
    class_names: list[str] = [str(c) for c in label_encoder.classes_]

    min_cls_train = int(np.bincount(y_train).min())
    cv_folds = max(2, min(cfg.cv_folds, min_cls_train))
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=cfg.random_state)

    comparison: dict[str, dict[str, Any]] = {}
    trained_estimators: dict[str, Any] = {}

    if "SVM" in models_to_train:
        t0 = time.perf_counter()
        if svm_params is not None or not use_grid_search:
            params = svm_params or {"C": 10.0, "gamma": "scale", "kernel": "rbf"}
            svm_est = SVC(
                C=float(params.get("C", 10.0)),
                gamma=params.get("gamma", "scale"),
                kernel=str(params.get("kernel", "rbf")),
                probability=True,
                class_weight="balanced",
                random_state=cfg.random_state,
            )
            svm_est.fit(X_train, y_train)
            best_svm_params = params
        else:
            gs_svm = GridSearchCV(
                SVC(probability=True, class_weight="balanced", random_state=cfg.random_state),
                param_grid=cfg.svm_grid,
                cv=cv,
                scoring="f1_weighted",
                n_jobs=-1,
            )
            gs_svm.fit(X_train, y_train)
            svm_est = gs_svm.best_estimator_
            best_svm_params = dict(gs_svm.best_params_)
        train_sec = time.perf_counter() - t0

        metrics, cm, cls_rep = _evaluate_estimator(
            svm_est, X_test, y_test, class_names, train_sec, best_svm_params
        )
        comparison["SVM"] = metrics
        trained_estimators["SVM"] = svm_est
        joblib.dump(svm_est, cfg.svm_model)
        _plot_confusion_matrix(cm, class_names, "Confusion Matrix - SVM", cfg.figures_dir / "cm_svm.png")
        (cfg.reports_dir / "classification_report_svm.json").write_text(
            json.dumps(cls_rep, indent=2), encoding="utf-8"
        )

    if "RandomForest" in models_to_train:
        t0 = time.perf_counter()
        if rf_params is not None or not use_grid_search:
            params = rf_params or {"n_estimators": 200, "max_depth": None, "min_samples_split": 2}
            rf_est = RandomForestClassifier(
                n_estimators=int(params.get("n_estimators", 200)),
                max_depth=params.get("max_depth", None),
                min_samples_split=int(params.get("min_samples_split", 2)),
                class_weight="balanced",
                random_state=cfg.random_state,
                n_jobs=-1,
            )
            rf_est.fit(X_train, y_train)
            best_rf_params = params
        else:
            gs_rf = GridSearchCV(
                RandomForestClassifier(
                    class_weight="balanced",
                    random_state=cfg.random_state,
                    n_jobs=-1,
                ),
                param_grid=cfg.rf_grid,
                cv=cv,
                scoring="f1_weighted",
                n_jobs=-1,
            )
            gs_rf.fit(X_train, y_train)
            rf_est = gs_rf.best_estimator_
            best_rf_params = dict(gs_rf.best_params_)
        train_sec = time.perf_counter() - t0

        metrics, cm, cls_rep = _evaluate_estimator(
            rf_est, X_test, y_test, class_names, train_sec, best_rf_params
        )
        comparison["RandomForest"] = metrics
        trained_estimators["RandomForest"] = rf_est
        joblib.dump(rf_est, cfg.rf_model)
        _plot_confusion_matrix(
            cm, class_names, "Confusion Matrix - Random Forest", cfg.figures_dir / "cm_random_forest.png"
        )
        (cfg.reports_dir / "classification_report_random_forest.json").write_text(
            json.dumps(cls_rep, indent=2), encoding="utf-8"
        )

    if not comparison:
        raise ValueError("No valid models selected for training.")

    # Select best model by weighted F1, breaking ties with accuracy
    best_name = max(
        comparison.keys(),
        key=lambda m: (comparison[m]["f1_weighted"], comparison[m]["accuracy"]),
    )
    best_est = trained_estimators[best_name]
    best_metrics = comparison[best_name]

    joblib.dump(best_est, cfg.best_model)

    # Also save an end-to-end Pipeline (scaler + best classifier) for legacy compatibility
    legacy_pipeline = Pipeline([("scaler", scaler), ("classifier", best_est)])
    joblib.dump(legacy_pipeline, cfg.legacy_model)

    y_pred_best = best_est.predict(X_test)
    best_cm = confusion_matrix(y_test, y_pred_best, labels=list(range(len(class_names))))
    _plot_confusion_matrix(
        best_cm,
        class_names,
        f"Confusion Matrix - Best Model ({best_name})",
        cfg.figures_dir / "cm_best_model.png",
    )
    if len(comparison) > 1:
        _plot_model_comparison(comparison, cfg.figures_dir / "model_comparison.png")

    metadata = {
        "best_model_name": best_name,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "num_classes": len(class_names),
        "classes": class_names,
        "feature_dim": int(X_train.shape[1]),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "split_strategy": bundle.get("split_strategy", "unknown"),
        "mirror_augmented": bool(bundle.get("mirror_augmented", False)),
        "best_metrics": best_metrics,
        "all_models": comparison,
    }
    cfg.model_metadata.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    (cfg.reports_dir / "model_comparison.json").write_text(
        json.dumps({"best_model": best_name, "models": comparison}, indent=2),
        encoding="utf-8",
    )
    (cfg.reports_dir / "training_metrics.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metadata
