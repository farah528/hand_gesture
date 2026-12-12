"""Streamlit pages: Model Training & Evaluation, Image, Video, and Live Recognition."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.config import ProjectConfig
from src.data_loader import natural_label_key, read_image_safe
from src.dataset_preparation import prepare_dataset
from src.evaluation import evaluate_model
from src.inference import GesturePredictor
from src.training import train_and_compare_models
from src.ui.styles import (
    get_cached_predictor_or_none,
    load_csv_safe,
    load_json_report,
    render_hero,
    render_kpi_card,
    render_section,
)


def page_training_eval(cfg: ProjectConfig) -> None:
    render_hero(
        "Model Training & Evaluation",
        "Configure Scikit-learn classifiers (SVM and Random Forest), run real CPU training, "
        "compare performance, and inspect confusion matrices and error analysis.",
    )

    if not cfg.landmarks_csv.exists():
        st.warning("Extracted landmarks (`data/processed/landmarks.csv`) not found. Run `python run_pipeline.py extract` first.")
        return

    render_section("Training Configuration")
    c_mode, c_aug, c_gs = st.columns(3)
    model_choice = c_mode.selectbox(
        "Classifier Selection",
        ["Compare Both (SVM & RandomForest)", "SVM", "RandomForest"],
    )
    use_mirror = c_aug.checkbox("Mirror Augmentation (Train Only)", value=cfg.use_mirror_augmentation)
    use_grid_search = c_gs.checkbox("Use GridSearchCV", value=False, help="Uncheck to use exact custom hyperparameters below (faster).")

    svm_params = None
    rf_params = None
    p_col1, p_col2 = st.columns(2)
    if model_choice in ("Compare Both (SVM & RandomForest)", "SVM"):
        with p_col1:
            st.markdown("**SVM Hyperparameters**")
            svm_c = st.select_slider("Regularization C", options=[0.1, 1.0, 5.0, 10.0, 50.0, 100.0], value=10.0)
            svm_gamma = st.selectbox("Gamma", ["scale", "auto", 0.01, 0.001])
            svm_kernel = st.selectbox("Kernel", ["rbf", "linear", "poly"])
            svm_params = None if use_grid_search else {"C": svm_c, "gamma": svm_gamma, "kernel": svm_kernel}

    if model_choice in ("Compare Both (SVM & RandomForest)", "RandomForest"):
        with p_col2:
            st.markdown("**Random Forest Hyperparameters**")
            rf_trees = st.slider("n_estimators", min_value=50, max_value=500, value=200, step=50)
            rf_depth_opt = st.selectbox("max_depth", ["None (Unlimited)", 10, 20, 30, 40])
            rf_split = st.slider("min_samples_split", min_value=2, max_value=10, value=2)
            rf_params = None if use_grid_search else {
                "n_estimators": rf_trees,
                "max_depth": None if rf_depth_opt == "None (Unlimited)" else int(rf_depth_opt),
                "min_samples_split": rf_split,
            }

    models_tuple = (
        ("SVM", "RandomForest")
        if model_choice.startswith("Compare")
        else (model_choice,)
    )

    if st.button("Start Model Training & Evaluation", type="primary", use_container_width=True):
        with st.spinner("Preparing dataset and training models on CPU..."):
            prepare_dataset(cfg, use_mirror_augmentation=use_mirror)
            train_and_compare_models(
                cfg,
                models_to_train=models_tuple,
                svm_params=svm_params,
                rf_params=rf_params,
                use_grid_search=use_grid_search,
            )
            evaluate_model(cfg)
            st.cache_resource.clear()
        st.success("Training and evaluation complete! Artifacts saved to `models/` and `results/`.")

    meta_rep = load_json_report(cfg.model_metadata)
    eval_rep = load_json_report(cfg.reports_dir / "evaluation_report.json")
    comp_rep = load_json_report(cfg.reports_dir / "model_comparison.json")

    if not eval_rep or not meta_rep:
        st.info("No evaluation results found yet. Click 'Start Model Training & Evaluation' above.")
        return

    render_section("Evaluation Summary (Best Model)")
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Best Model", meta_rep["best_model_name"])
    with k2:
        render_kpi_card("Accuracy", f"{eval_rep['accuracy'] * 100:.2f}%")
    with k3:
        render_kpi_card("Weighted F1", f"{eval_rep['f1_weighted']:.4f}")
    with k4:
        render_kpi_card("Macro F1", f"{eval_rep['f1_macro']:.4f}")
    with k5:
        render_kpi_card("Test Samples", f"{eval_rep['test_samples']:,}")

    if comp_rep and comp_rep.get("models"):
        render_section("SVM vs Random Forest Comparison")
        comp_df = pd.DataFrame.from_dict(comp_rep["models"], orient="index")
        st.dataframe(comp_df, use_container_width=True)
        comp_fig = cfg.figures_dir / "model_comparison.png"
        if comp_fig.exists():
            st.image(str(comp_fig), use_container_width=True)

    render_section("Confusion Matrix & Classification Report")
    tab_cm, tab_cls, tab_err = st.tabs(["Confusion Matrix", "Per-Class Report", "Error Analysis"])
    with tab_cm:
        cm_opts = {
            "Best Model": cfg.figures_dir / "evaluation_confusion_matrix.png",
            "SVM": cfg.figures_dir / "cm_svm.png",
            "Random Forest": cfg.figures_dir / "cm_random_forest.png",
        }
        avail = {k: v for k, v in cm_opts.items() if v.exists()}
        if avail:
            sel_cm = st.radio("Select Matrix", list(avail.keys()), horizontal=True)
            st.image(str(avail[sel_cm]), use_container_width=True)
    with tab_cls:
        per_cls_df = load_csv_safe(cfg.reports_dir / "per_class_metrics.csv")
        if per_cls_df is not None:
            st.dataframe(per_cls_df, use_container_width=True)
        f1_fig = cfg.figures_dir / "per_class_f1.png"
        if f1_fig.exists():
            st.image(str(f1_fig), use_container_width=True)
    with tab_err:
        err_rep = eval_rep.get("error_analysis", {})
        ec1, ec2, ec3 = st.columns(3)
        ec1.metric("Errors", f"{err_rep.get('misclassified_predictions', 0):,}")
        ec2.metric("Error Rate", f"{err_rep.get('error_rate_pct', 0.0)}%")
        ec3.metric("Mean Conf (Errors)", f"{err_rep.get('mean_confidence_incorrect', 0.0):.3f}")
        if err_rep.get("top_confused_pairs"):
            st.markdown("**Top Confused Class Pairs**")
            st.dataframe(pd.DataFrame(err_rep["top_confused_pairs"]), use_container_width=True)
        err_fig = cfg.figures_dir / "misclassified_examples.png"
        if err_fig.exists():
            st.image(str(err_fig), use_container_width=True)


def page_image_recognition(cfg: ProjectConfig) -> None:
    render_hero(
        "Image Gesture Recognition",
        "Upload any hand image (or test a held-out dataset sample) to detect 21 MediaPipe landmarks and classify the gesture.",
    )

    predictor = get_cached_predictor_or_none(cfg)
    if predictor is None:
        st.error("Trained model artifacts are missing. Train the model first on the 'Model Training & Evaluation' page.")
        return

    src_mode = st.radio("Input Source", ["Upload Image", "Pick Sample from Test Set"], horizontal=True)
    input_bgr = None
    true_label_hint = None

    if src_mode == "Upload Image":
        uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp", "webp"])
        if uploaded is not None:
            file_bytes = np.frombuffer(uploaded.read(), dtype=np.uint8)
            input_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_UNCHANGED)
    else:
        manifest_df = load_csv_safe(cfg.cleaned_manifest)
        if manifest_df is not None:
            test_df = manifest_df[manifest_df["split"] == "test"]
            if test_df.empty:
                test_df = manifest_df
            classes = sorted(test_df["label"].astype(str).unique().tolist(), key=natural_label_key)
            s1, s2 = st.columns(2)
            sel_cls = s1.selectbox("Test Class", classes)
            cls_sub = test_df[test_df["label"].astype(str) == sel_cls].reset_index(drop=True)
            idx = s2.slider("Sample Index", 0, max(0, len(cls_sub) - 1), 0)
            row = cls_sub.iloc[idx]
            input_bgr = read_image_safe(row["path"], cv2.IMREAD_UNCHANGED)
            true_label_hint = sel_cls
        else:
            st.warning("Cleaned manifest not found.")

    if input_bgr is None:
        st.info("Upload an image or select a test sample to run gesture recognition.")
        return

    pred = predictor.predict_image(input_bgr)

    col1, col2, col3 = st.columns(3)
    orig_rgb = cv2.cvtColor(input_bgr, cv2.COLOR_GRAY2RGB) if input_bgr.ndim == 2 else cv2.cvtColor(input_bgr[:, :, :3], cv2.COLOR_BGR2RGB)
    col1.image(orig_rgb, caption=f"Original ({input_bgr.shape[1]}x{input_bgr.shape[0]})", use_container_width=True)
    if pred.preprocessed_rgb is not None:
        col2.image(pred.preprocessed_rgb, caption="Preprocessed Input", use_container_width=True)
    if pred.annotated_bgr is not None:
        col3.image(cv2.cvtColor(pred.annotated_bgr, cv2.COLOR_BGR2RGB), caption="Detected 21 Landmarks", use_container_width=True)

    render_section("Prediction Output")
    if pred.hand_detected:
        gt_note = f" | Ground Truth: Class {true_label_hint}" if true_label_hint is not None else ""
        st.markdown(
            f"""
            <div class="prediction-box">
                <h3 style="margin:0 0 0.35rem 0;">Predicted Gesture: Class {pred.predicted_label}</h3>
                <p style="margin:0;font-size:0.95rem;">
                    Confidence: <strong>{pred.confidence * 100:.2f}%</strong> |
                    Handedness: <strong>{pred.handedness}</strong> |
                    Latency: <strong>{pred.latency_ms:.1f} ms</strong>{gt_note}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(min(1.0, max(0.0, pred.confidence)))
        if pred.top_k:
            top_df = pd.DataFrame(
                [{"Gesture Class": f"Class {lbl}", "Probability": prob} for lbl, prob in pred.top_k]
            ).set_index("Gesture Class")
            st.bar_chart(top_df)
    else:
        st.warning("No hand was detected in this image. Ensure the hand is clearly visible and unobstructed.")


def page_video_recognition(cfg: ProjectConfig) -> None:
    render_hero(
        "Video Gesture Recognition",
        "Upload a video to track hand landmarks, classify gestures frame-by-frame with temporal smoothing, and inspect frequency timelines.",
    )

    if not (cfg.best_model.exists() and cfg.scaler.exists() and cfg.label_encoder.exists()):
        st.error("Trained model artifacts are missing. Train the model first.")
        return

    uploaded_vid = st.file_uploader("Upload a video file", type=["mp4", "avi", "mov", "mkv"])
    c1, c2 = st.columns(2)
    stride = c1.slider("Frame Stride (process every Nth frame)", min_value=1, max_value=10, value=2)
    max_frames = c2.slider("Max Processed Frames", min_value=30, max_value=600, value=200, step=30)

    if uploaded_vid is None:
        st.info("Upload an `.mp4`, `.avi`, `.mov`, or `.mkv` video to analyze gestures over time.")
        return

    if st.button("Analyze Video", type="primary", use_container_width=True):
        suffix = Path(uploaded_vid.name).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_in:
            tmp_in.write(uploaded_vid.read())
            in_path = Path(tmp_in.name)

        out_path = cfg.results_dir / "annotated_video.mp4"
        progress_bar = st.progress(0.0)

        def _on_prog(done: int, total: int) -> None:
            progress_bar.progress(min(1.0, done / max(1, total)))

        with st.spinner("Processing video frames on CPU..."):
            with GesturePredictor(cfg=cfg, static_image_mode=False) as predictor:
                res = predictor.predict_video(
                    in_path,
                    output_path=out_path,
                    frame_stride=stride,
                    max_frames=max_frames,
                    progress_callback=_on_prog,
                )

        progress_bar.progress(1.0)
        st.success(f"Processed {res['processed_frames']} frames (detected hands in {res['detection_rate_pct']}%).")

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card("Processed Frames", str(res["processed_frames"]))
        with k2:
            render_kpi_card("Hand Detection Rate", f"{res['detection_rate_pct']}%")
        with k3:
            render_kpi_card("Dominant Gesture", f"Class {res['dominant_gesture']}" if res["dominant_gesture"] else "None")
        with k4:
            render_kpi_card("Source FPS", str(res["fps"]))

        if res["gesture_frequencies"]:
            render_section("Gesture Frequency Statistics")
            freq_df = pd.DataFrame(
                [{"Class": f"Class {k}", "Frames": v} for k, v in res["gesture_frequencies"].items()]
            ).set_index("Class")
            st.bar_chart(freq_df)

        timeline_df: pd.DataFrame = res["timeline"]
        if not timeline_df.empty:
            render_section("Confidence & Prediction Timeline")
            st.line_chart(timeline_df.set_index("timestamp_sec")[["confidence"]])
            st.dataframe(timeline_df, use_container_width=True)
            st.download_button(
                "Download Predictions CSV",
                data=timeline_df.to_csv(index=False).encode("utf-8"),
                file_name="video_gesture_timeline.csv",
                mime="text/csv",
            )

        if res["sample_frames"]:
            render_section("Annotated Sample Frames")
            f_cols = st.columns(4)
            for idx, (f_idx, lbl, conf, rgb_img) in enumerate(res["sample_frames"]):
                f_cols[idx % 4].image(
                    rgb_img,
                    caption=f"Frame {f_idx}: Class {lbl} ({conf * 100:.0f}%)",
                    use_container_width=True,
                )

        if out_path.exists():
            st.download_button(
                "Download Annotated Video (.mp4)",
                data=out_path.read_bytes(),
                file_name="annotated_gestures.mp4",
                mime="video/mp4",
            )


def page_live_recognition(cfg: ProjectConfig) -> None:
    render_hero(
        "Live Webcam Gesture Recognition",
        "Real-time CPU hand landmark tracking and gesture classification directly from your webcam.",
    )

    if not (cfg.best_model.exists() and cfg.scaler.exists() and cfg.label_encoder.exists()):
        st.error("Trained model artifacts are missing. Train the model first.")
        return

    if "webcam_running" not in st.session_state:
        st.session_state["webcam_running"] = False

    c1, c2, c3, c4 = st.columns([1, 1, 1, 1])
    cam_index = c1.number_input("Camera Index", min_value=0, max_value=5, value=cfg.webcam_index, step=1)
    mirror_cam = c2.checkbox("Mirror Video", value=True)
    if c3.button("Start Webcam", type="primary", use_container_width=True):
        st.session_state["webcam_running"] = True
    if c4.button("Stop Webcam", use_container_width=True):
        st.session_state["webcam_running"] = False

    status_box = st.empty()
    frame_box = st.empty()
    metric_cols = st.columns(3)
    pred_box = metric_cols[0].empty()
    conf_box = metric_cols[1].empty()
    fps_box = metric_cols[2].empty()

    if st.session_state["webcam_running"]:
        cap = cv2.VideoCapture(int(cam_index))
        if not cap.isOpened():
            st.session_state["webcam_running"] = False
            status_box.error(f"Could not access webcam at index {cam_index}. Check camera permissions or use the snapshot mode below.")
        else:
            status_box.success("Webcam stream active. Click 'Stop Webcam' to stop.")
            try:
                with GesturePredictor(cfg=cfg, static_image_mode=False) as predictor:
                    prev_t = time.perf_counter()
                    while st.session_state.get("webcam_running", False) and cap.isOpened():
                        ok, frame = cap.read()
                        if not ok:
                            status_box.warning("Failed to read frame from webcam.")
                            break
                        if mirror_cam:
                            frame = cv2.flip(frame, 1)
                        pred = predictor.process_frame(frame, smooth=True)
                        now = time.perf_counter()
                        fps = 1.0 / max(1e-6, now - prev_t)
                        prev_t = now

                        vis = pred.annotated_bgr if pred.annotated_bgr is not None else frame
                        frame_box.image(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)

                        if pred.hand_detected:
                            pred_box.metric("Predicted Gesture", f"Class {pred.predicted_label}")
                            conf_box.metric("Confidence", f"{pred.confidence * 100:.1f}%")
                            status_box.success("Hand detected — tracking live")
                        else:
                            pred_box.metric("Predicted Gesture", "None")
                            conf_box.metric("Confidence", "0.0%")
                            status_box.info("No hand detected — show your hand to the camera")
                        fps_box.metric("FPS", f"{fps:.1f}")
            finally:
                cap.release()
    else:
        status_box.info("Webcam stopped. Click 'Start Webcam' above or use browser snapshot capture below.")

    with st.expander("Browser Camera Snapshot (Alternative if local OpenCV webcam is unavailable)"):
        cam_img = st.camera_input("Take a hand gesture photo")
        if cam_img is not None:
            predictor = get_cached_predictor_or_none(cfg)
            if predictor is not None:
                arr = np.frombuffer(cam_img.getvalue(), dtype=np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                pred = predictor.predict_image(bgr)
                if pred.annotated_bgr is not None:
                    st.image(cv2.cvtColor(pred.annotated_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
                if pred.hand_detected:
                    st.success(f"Predicted: Class {pred.predicted_label} ({pred.confidence * 100:.1f}%)")
                else:
                    st.warning("No hand detected in snapshot.")
