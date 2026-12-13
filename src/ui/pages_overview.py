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
from src.ui import charts
from src.ui.styles import (
    dataset_available,
    dataset_warning,
    goto,
    load_manifest,
    load_csv_safe,
    load_json_report,
    pipeline_status,
    render_hero,
    render_kpi_card,
    render_section,
)


@st.cache_data(show_spinner="Sampling pixel intensities...")
def _intensity_sample(manifest_path: str, mtime: float, train_dir: str, test_dir: str, per_class: int = 30) -> pd.DataFrame:
    """Mean grayscale intensity for a fixed random sample of images per class."""
    from src.ui.styles import _load_manifest_cached

    df = _load_manifest_cached(manifest_path, mtime, train_dir, test_dir)
    rows = []
    for label, grp in df.groupby(df["label"].astype(str)):
        for _, r in grp.sample(min(per_class, len(grp)), random_state=42).iterrows():
            img = read_image_safe(r["path"], cv2.IMREAD_GRAYSCALE)
            if img is not None:
                rows.append({"label": label, "mean_intensity": float(img.mean())})
    return pd.DataFrame(rows, columns=["label", "mean_intensity"])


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
        render_kpi_card("Training Samples", train_samples, "63-D landmarks, incl. mirror copies")

    render_section("Pipeline Execution Status")
    status_map = pipeline_status(cfg)
    cols = st.columns(len(status_map))
    for col, (stage, ready) in zip(cols, status_map.items()):
        badge_cls = "status-ok" if ready else "status-missing"
        badge_txt = "Ready" if ready else "Pending"
        col.markdown(
            f'<div class="stage-card"><div class="stage-name">{stage}</div>'
            f'<span class="status-pill {badge_cls}">{badge_txt}</span></div>',
            unsafe_allow_html=True,
        )

    ext_rep = load_json_report(cfg.reports_dir / "extraction_report.json")
    comp_home = load_json_report(cfg.reports_dir / "model_comparison.json")
    per_cls = load_csv_safe(cfg.reports_dir / "per_class_metrics.csv")

    render_section("Quick actions")
    qa_cols = st.columns(3)
    actions = [
        ("🖼️", "Test an image", "Upload a photo or pick a test sample and see the predicted gesture.", "Image Recognition"),
        ("📷", "Try the webcam", "Live hand tracking and gesture classification.", "Live Recognition"),
        ("📈", "Explore the model", "Confusion matrix, per-class metrics and retraining.", "Model Training"),
    ]
    for col, (icon, title, desc, target) in zip(qa_cols, actions):
        with col:
            st.markdown(
                f'<div class="action-card"><div class="action-icon">{icon}</div>'
                f'<div class="action-title">{title}</div><div class="action-desc">{desc}</div></div>',
                unsafe_allow_html=True,
            )
            st.button(f"Open {target}", key=f"qa_{target}", on_click=goto, args=(target,), use_container_width=True)

    if eval_rep:
        render_section("Performance at a glance")
        test_split = (ext_rep or {}).get("split_stats", {}).get("test")
        e2e = None
        correct = eval_rep.get("error_analysis", {}).get("correct_predictions")
        if test_split and test_split.get("total") and correct is not None:
            e2e = correct / test_split["total"]
        g1, g2, g3 = st.columns([1, 1, 1.6])
        with g1:
            charts.render(charts.gauge(eval_rep["accuracy"], "Accuracy on detected hands"))
        with g2:
            if e2e is not None:
                charts.render(charts.gauge(e2e, "End-to-end accuracy"))
        with g3:
            if comp_home and comp_home.get("models"):
                charts.render(charts.model_comparison(comp_home["models"]))
        if e2e is not None:
            st.info(
                f"The {eval_rep['accuracy'] * 100:.2f}% score covers the {test_split['detected']:,} test images where "
                f"MediaPipe found a hand. The other {test_split['failed']:,} of {test_split['total']:,} test images "
                f"({100 - test_split['detection_rate_pct']:.0f}%) had no hand detected and are not scored. "
                f"Counting them as errors, end-to-end accuracy is {e2e * 100:.2f}%."
            )

    if per_cls is not None and eval_rep:
        render_section("Class insight")
        classes = [str(c) for c in eval_rep["classes"]]
        sel = st.selectbox("Choose a gesture class", classes, key="home_cls")
        row = per_cls[per_cls["class"].astype(str) == sel]
        if not row.empty:
            r = row.iloc[0]
            det = ((ext_rep or {}).get("per_class_stats", {}).get(sel, {}) or {}).get("detection_rate_pct")
            k1, k2, k3, k4, k5 = st.columns(5)
            with k1:
                render_kpi_card("Precision", f"{r['precision']:.3f}", icon="🎯")
            with k2:
                render_kpi_card("Recall", f"{r['recall']:.3f}", icon="🔎")
            with k3:
                render_kpi_card("F1-score", f"{r['f1_score']:.3f}", icon="📊")
            with k4:
                render_kpi_card("Scored images", f"{int(r['support']):,}", "test images with a hand", icon="🖼️")
            with k5:
                render_kpi_card("Hand detection", f"{det:.1f}%" if det is not None else "N/A", "train + test", icon="🖐️")
            charts.render(charts.class_confusions(eval_rep["confusion_matrix"][classes.index(sel)], classes, sel))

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
    manifest_df = load_manifest(cfg)

    if clean_rep is None or manifest_df is None:
        st.warning("Cleaning report or manifest not found. Run `python run_pipeline.py clean` first.")
        return

    if not dataset_available(cfg):
        dataset_warning(cfg)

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
        charts.render(charts.class_distribution(manifest_df, natural_label_key))
    with t2:
        dims = list(clean_rep["dimensions"].keys())
        fmts = list(clean_rep["formats"].keys())
        chans = list(clean_rep["channels"].keys())
        chan_txt = ", ".join({"1": "1 (grayscale)", "3": "3 (color)"}.get(str(k), str(k)) for k in chans)
        f1, f2, f3 = st.columns(3)
        with f1:
            render_kpi_card("Image size", ", ".join(d.replace("x", " × ") for d in dims) + " px",
                            "one size for all images" if len(dims) == 1 else "mixed sizes", icon="📐")
        with f2:
            render_kpi_card("File format", ", ".join(fmts), "one format" if len(fmts) == 1 else "mixed formats", icon="🗜️")
        with f3:
            render_kpi_card("Color channels", chan_txt, "", icon="🎨")
        df_int = _intensity_sample(
            str(cfg.cleaned_manifest), cfg.cleaned_manifest.stat().st_mtime, str(cfg.train_dir), str(cfg.test_dir)
        )
        if df_int.empty:
            dataset_warning(cfg)
        else:
            charts.render(charts.intensity_box(df_int))
    with t3:
        total = clean_rep["total_scanned"]
        q1, q2 = st.columns(2)
        with q1:
            charts.render(charts.gauge(clean_rep["clean_images"] / total if total else 0.0, "Clean images out of scanned"))
        with q2:
            charts.render(charts.donut(clean_rep["splits"], "Train / test split", f"{total:,}"))
        st.caption(
            f"{clean_rep['corrupted_images']} corrupted files, {clean_rep['duplicates_removed']} duplicates removed, "
            f"{clean_rep.get('invalid_label_entries', 0)} invalid labels."
        )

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
    shown = 0
    for idx, (_, row) in enumerate(sub.head(n_samples).iterrows()):
        img = read_image_safe(row["path"], cv2.IMREAD_COLOR)
        if img is not None:
            shown += 1
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            grid_cols[idx % 4].image(rgb, caption=f"{row['image_id']} ({row['width']}x{row['height']})", use_container_width=True)
    if shown == 0 and len(sub):
        dataset_warning(cfg)


def page_preprocessing(cfg: ProjectConfig) -> None:
    render_hero(
        "Data Preprocessing & Landmark Extraction",
        "Inspect OpenCV conditioning, live MediaPipe 21-landmark detection, and dataset extraction statistics.",
    )

    ext_rep = load_json_report(cfg.reports_dir / "extraction_report.json")
    manifest_df = load_manifest(cfg)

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
        else:
            dataset_warning(cfg)

    render_section("Extraction Statistics")
    if ext_rep:
        charts.render(charts.detection_rate(ext_rep["per_class_stats"]))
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
