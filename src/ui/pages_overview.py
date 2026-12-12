"""Streamlit pages: Home/Dashboard, Dataset Explorer, Data Preprocessing, and About."""

from __future__ import annotations

import platform
import sys

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.config import ProjectConfig
from src.data_loader import natural_label_key, read_image_safe
from src.hand_detector import HandLandmarkExtractor, draw_hand_landmarks
from src.preprocessing import preprocess_for_mediapipe
from src.ui.styles import (
    load_csv_safe,
    load_json_report,
    pipeline_status,
    render_hero,
    render_kpi_card,
    render_section,
)


def page_home(cfg: ProjectConfig) -> None:
    render_hero(
        "Hand Gesture Recognition Studio",
        "End-to-end Computer Vision system using OpenCV preprocessing, MediaPipe 21-point hand landmarks, "
        "and Scikit-learn classification (SVM & Random Forest) — optimized for CPU.",
    )

    clean_rep = load_json_report(cfg.reports_dir / "cleaning_report.json")
    insp_rep = load_json_report(cfg.reports_dir / "inspection_report.json")
    meta_rep = load_json_report(cfg.model_metadata)
    eval_rep = load_json_report(cfg.reports_dir / "evaluation_report.json")

    total_imgs = (
        clean_rep["clean_images"]
        if clean_rep
        else (insp_rep["total_discovered_files"] if insp_rep else 0)
    )
    num_classes = (
        clean_rep["num_classes"]
        if clean_rep
        else (insp_rep["num_classes"] if insp_rep else 0)
    )
    best_acc = (
        f"{eval_rep['accuracy'] * 100:.2f}%"
        if eval_rep
        else (f"{meta_rep['best_metrics']['accuracy'] * 100:.2f}%" if meta_rep else "Not trained")
    )
    best_name = meta_rep["best_model_name"] if meta_rep else "Pending"
    train_samples = f"{meta_rep['train_samples']:,}" if meta_rep else "Pending"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Total Dataset Images", f"{total_imgs:,}" if total_imgs else "N/A", "Validated clean images")
    with c2:
        render_kpi_card("Gesture Classes", str(num_classes) if num_classes else "N/A", "Actual dataset classes")
    with c3:
        render_kpi_card("Best Model Accuracy", best_acc, f"Model: {best_name}")
    with c4:
        render_kpi_card("Training Samples", train_samples, "Normalized 63-D landmarks")

    render_section("Pipeline Execution Status")
    status_map = pipeline_status(cfg)
    cols = st.columns(len(status_map))
    for col, (stage, ready) in zip(cols, status_map.items()):
        badge_cls = "status-ok" if ready else "status-missing"
        badge_txt = "Ready" if ready else "Pending"
        col.markdown(
            f"**{stage}**<br><span class='status-pill {badge_cls}'>{badge_txt}</span>",
            unsafe_allow_html=True,
        )

    render_section("System Overview & Methodology")
    ov1, ov2 = st.columns([1.2, 1])
    with ov1:
        st.markdown(
            """
            1. **Data Inspection & Cleaning**: Audits image integrity, duplicates (MD5), formats, dimensions, and class balance while preserving the original dataset.
            2. **OpenCV Preprocessing**: Consistent square padding, resizing, and non-destructive distance-transform conditioning for cropped binary silhouettes.
            3. **MediaPipe Hands Feature Extraction**: Detects 21 hand keypoints `(x, y, z)`, normalizes relative to the wrist and 2D hand scale (63 features).
            4. **Dataset Preparation**: Leak-free split handling, label encoding, train-only horizontal mirror augmentation, and `StandardScaler` normalization.
            5. **Model Training & Evaluation**: Trains and compares **SVM** and **Random Forest** on identical test splits and serializes the best model via Joblib.
            6. **Inference Suite**: Supports single images, uploaded videos with temporal smoothing, and live webcam recognition.
            """
        )
    with ov2:
        class_fig = cfg.figures_dir / "class_examples.png"
        if class_fig.exists():
            st.image(str(class_fig), caption="Representative Samples Across All Gesture Classes", use_container_width=True)
        else:
            st.info("Run dataset cleaning (`run_pipeline.py clean`) to generate the class gallery.")


def page_dataset_explorer(cfg: ProjectConfig) -> None:
    render_hero("Dataset Explorer", "Audit image distributions, dimensions, quality checks, and inspect real samples by class.")

    clean_rep = load_json_report(cfg.reports_dir / "cleaning_report.json")
    manifest_df = load_csv_safe(cfg.cleaned_manifest)

    if clean_rep is None or manifest_df is None:
        st.warning("Cleaning report or manifest not found. Run `python run_pipeline.py clean` first.")
        return

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Clean Images", f"{clean_rep['clean_images']:,}", f"Scanned: {clean_rep['total_scanned']:,}")
    with c2:
        render_kpi_card("Corrupted Files", str(clean_rep["corrupted_images"]), "Unreadable / below min dim")
    with c3:
        render_kpi_card("Duplicates Removed", str(clean_rep["duplicates_removed"]), "Exact MD5 deduplication")
    with c4:
        train_imb = clean_rep.get("imbalance", {}).get("train", {})
        ratio = train_imb.get("imbalance_ratio", "N/A")
        bal = "Balanced" if train_imb.get("is_balanced") else "Imbalanced"
        render_kpi_card("Train Balance Ratio", str(ratio), bal)

    render_section("Class Distribution & Quality Visualizations")
    t1, t2, t3 = st.tabs(["Class Distribution", "Dimensions & Intensity", "Quality Summary"])
    with t1:
        dist_df = (
            manifest_df.groupby(["label", "split"])
            .size()
            .unstack(fill_value=0)
        )
        dist_df = dist_df.reindex(sorted(dist_df.index.astype(str), key=natural_label_key))
        st.bar_chart(dist_df)
        fig_p = cfg.figures_dir / "class_distribution.png"
        if fig_p.exists():
            st.image(str(fig_p), use_container_width=True)
    with t2:
        st.json({"formats": clean_rep["formats"], "dimensions": clean_rep["dimensions"], "channels": clean_rep["channels"]})
        dim_p = cfg.figures_dir / "dimensions_distribution.png"
        if dim_p.exists():
            st.image(str(dim_p), use_container_width=True)
    with t3:
        qual_p = cfg.figures_dir / "dataset_quality_summary.png"
        if qual_p.exists():
            st.image(str(qual_p), use_container_width=True)

    render_section("Interactive Sample Browser")
    b1, b2, b3 = st.columns(3)
    splits = sorted(manifest_df["split"].unique().tolist())
    sel_split = b1.selectbox("Split", splits)
    classes = sorted(manifest_df["label"].astype(str).unique().tolist(), key=natural_label_key)
    sel_class = b2.selectbox("Gesture Class", classes)
    n_samples = b3.slider("Samples to preview", min_value=4, max_value=16, value=8, step=4)

    sub = manifest_df[(manifest_df["split"] == sel_split) & (manifest_df["label"].astype(str) == sel_class)]
    st.caption(f"Showing {min(n_samples, len(sub))} of {len(sub)} images in `{sel_split}` / class `{sel_class}`.")
    grid_cols = st.columns(4)
    for idx, (_, row) in enumerate(sub.head(n_samples).iterrows()):
        img = read_image_safe(row["path"], cv2.IMREAD_COLOR)
        if img is not None:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            grid_cols[idx % 4].image(rgb, caption=f"{row['image_id']} ({row['width']}x{row['height']})", use_container_width=True)


def page_preprocessing(cfg: ProjectConfig) -> None:
    render_hero(
        "Data Preprocessing & Landmark Extraction",
        "Inspect OpenCV conditioning, live MediaPipe 21-landmark detection, and dataset extraction statistics.",
    )

    ext_rep = load_json_report(cfg.reports_dir / "extraction_report.json")
    manifest_df = load_csv_safe(cfg.cleaned_manifest)

    if ext_rep:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_kpi_card("Images Processed", f"{ext_rep['total_processed']:,}")
        with c2:
            render_kpi_card("Hands Detected", f"{ext_rep['total_detected']:,}", f"{ext_rep['overall_detection_rate_pct']}% success")
        with c3:
            render_kpi_card("Failed Extractions", f"{ext_rep['total_failed']:,}", "No hand detected")
        with c4:
            render_kpi_card("Classes Covered", f"{ext_rep['classes_with_detections']} / {ext_rep['total_classes']}", "63 features/sample")

    render_section("Interactive Before / After Preprocessing & Landmark Preview")
    if manifest_df is not None and not manifest_df.empty:
        p1, p2 = st.columns(2)
        classes = sorted(manifest_df["label"].astype(str).unique().tolist(), key=natural_label_key)
        sel_cls = p1.selectbox("Choose Class", classes, key="prep_cls")
        sub = manifest_df[manifest_df["label"].astype(str) == sel_cls]
        sample_idx = p2.slider("Sample Index", 0, max(0, len(sub) - 1), 0, key="prep_idx")
        row = sub.iloc[sample_idx]
        raw = read_image_safe(row["path"], cv2.IMREAD_UNCHANGED)
        if raw is not None:
            proc_rgb, used_sil = preprocess_for_mediapipe(raw, cfg=cfg)
            with HandLandmarkExtractor(cfg=cfg, static_image_mode=True) as ext:
                det = ext.extract_from_image(raw)

            col_a, col_b, col_c = st.columns(3)
            raw_rgb = cv2.cvtColor(raw, cv2.COLOR_GRAY2RGB) if raw.ndim == 2 else cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
            col_a.image(raw_rgb, caption=f"1. Original ({raw.shape[1]}x{raw.shape[0]})", use_container_width=True)
            col_b.image(
                proc_rgb,
                caption=f"2. Preprocessed ({'Silhouette Conditioned' if used_sil else 'Standard RGB'})",
                use_container_width=True,
            )
            if det.detected and det.rgb_processed is not None:
                ann = draw_hand_landmarks(cv2.cvtColor(det.rgb_processed, cv2.COLOR_RGB2BGR), det.landmarks)
                col_c.image(
                    cv2.cvtColor(ann, cv2.COLOR_BGR2RGB),
                    caption=f"3. Landmarks Detected (Pass {det.detection_pass}, {det.handedness})",
                    use_container_width=True,
                )
            else:
                col_c.warning("No hand landmarks detected on this sample.")

    render_section("Extraction Statistics")
    if ext_rep:
        stat_fig = cfg.figures_dir / "extraction_stats.png"
        if stat_fig.exists():
            st.image(str(stat_fig), use_container_width=True)
        per_cls_df = pd.DataFrame.from_dict(ext_rep["per_class_stats"], orient="index")
        per_cls_df.index.name = "class"
        st.dataframe(per_cls_df, use_container_width=True)
    else:
        st.info("Run `python run_pipeline.py extract` to generate extraction statistics.")

    prep_fig = cfg.figures_dir / "preprocessing_examples.png"
    if prep_fig.exists():
        render_section("Saved Preprocessing Showcase")
        st.image(str(prep_fig), use_container_width=True)


def page_about(cfg: ProjectConfig) -> None:
    render_hero("About & Technical Architecture", "System design, methodology, technology stack, and model metadata.")

    meta_rep = load_json_report(cfg.model_metadata)
    c1, c2 = st.columns(2)
    with c1:
        render_section("Pipeline Architecture")
        st.markdown(
            """
            - **Data Loading & Cleaning** (`src/data_loader.py`, `src/data_cleaning.py`): Validates images, computes MD5 duplicates, checks dimensions and class balance.
            - **Image Preprocessing** (`src/preprocessing.py`): Adapts consistently between cropped binary silhouettes (distance-transform shading + wrist margin + padding) and natural RGB camera/video frames (square padding + resize).
            - **Hand Detection & Feature Engineering** (`src/hand_detector.py`, `src/feature_extraction.py`): MediaPipe Hands extracts 21 3D keypoints, normalized relative to wrist `landmark[0]` and 2D hand scale (63 features).
            - **Dataset Preparation** (`src/dataset_preparation.py`): Separates train/test splits cleanly, applies train-only horizontal mirror augmentation, encodes labels, and fits `StandardScaler` on training data only.
            - **Training & Evaluation** (`src/training.py`, `src/evaluation.py`): Compares SVM (RBF) and Random Forest via stratified CV, serializes artifacts with Joblib, and computes confusion matrices and error analysis.
            - **Inference Engine** (`src/inference.py`): Reusable `GesturePredictor` for images, videos (with temporal probability smoothing), and live webcam streams.
            """
        )
    with c2:
        render_section("Environment & Technologies")
        st.markdown(
            f"""
            - **Python**: `{sys.version.split()[0]}` on `{platform.system()} {platform.release()}` (CPU execution)
            - **Computer Vision**: OpenCV, MediaPipe Hands (21 landmarks)
            - **Machine Learning**: Scikit-learn (`SVC`, `RandomForestClassifier`, `StandardScaler`), Joblib
            - **Data & Visualization**: NumPy, Pandas, Matplotlib, Seaborn
            - **Frontend**: Streamlit
            """
        )

    render_section("Model Metadata & Known Limitations")
    if meta_rep:
        st.json(meta_rep)
    else:
        st.info("No trained model metadata found yet.")

    st.info(
        "**Technical Note on Silhouette Datasets**: MediaPipe Hands was trained on natural RGB photographs of hands. "
        "Because this dataset contains 50×50 cropped binary silhouettes, our preprocessing applies smooth upscaling, "
        "wrist extension, padding, and distance-transform shading so MediaPipe can localize 21 anatomical landmarks. "
        "Completely featureless closed-fist silhouettes (e.g., classes `11`, `14`) naturally have lower landmark detection "
        "recall than open-finger gestures, whereas live RGB webcam and natural hand photos achieve high detection rates directly."
    )
