"""Phase 7: Reusable CPU-optimized gesture inference for images, videos, and live webcam."""

from __future__ import annotations

import collections
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import joblib
import numpy as np
import pandas as pd

from src.config import ProjectConfig, load_config
from src.data_loader import read_image_safe
from src.hand_detector import HandLandmarkExtractor, draw_hand_landmarks


@dataclass
class GesturePrediction:
    """Structured prediction output for a single image or video frame."""

    hand_detected: bool
    predicted_label: str | None = None
    confidence: float = 0.0
    top_k: list[tuple[str, float]] = field(default_factory=list)
    handedness: str = "Unknown"
    latency_ms: float = 0.0
    annotated_bgr: np.ndarray | None = None
    preprocessed_rgb: np.ndarray | None = None
    status_message: str = "OK"


class GesturePredictor:
    """Loads ML artifacts and MediaPipe Hands once and performs CPU inference."""

    def __init__(
        self,
        cfg: ProjectConfig | None = None,
        *,
        static_image_mode: bool = True,
        smoothing_window: int | None = None,
        confidence_threshold: float | None = None,
    ) -> None:
        self.cfg = cfg or load_config()
        self.static_image_mode = static_image_mode
        self.smoothing_window = smoothing_window or self.cfg.smoothing_window
        self.confidence_threshold = (
            confidence_threshold
            if confidence_threshold is not None
            else self.cfg.confidence_threshold
        )

        self._load_artifacts()
        self.extractor = HandLandmarkExtractor(
            cfg=self.cfg,
            static_image_mode=static_image_mode,
        )
        self._prob_history: collections.deque[np.ndarray] = collections.deque(
            maxlen=max(1, self.smoothing_window)
        )

    def _load_artifacts(self) -> None:
        missing = [
            str(p)
            for p in (self.cfg.best_model, self.cfg.scaler, self.cfg.label_encoder)
            if not p.exists()
        ]
        if missing:
            raise FileNotFoundError(
                "Required model artifacts are missing. Run training first. Missing: "
                + ", ".join(missing)
            )

        self.model = joblib.load(self.cfg.best_model)
        self.scaler = joblib.load(self.cfg.scaler)
        self.label_encoder = joblib.load(self.cfg.label_encoder)
        self.classes = [str(c) for c in self.label_encoder.classes_]

    def reset_smoothing(self) -> None:
        self._prob_history.clear()

    def close(self) -> None:
        if self.extractor is not None:
            self.extractor.close()

    def __enter__(self) -> GesturePredictor:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def _classify_features(
        self, features: np.ndarray, *, smooth: bool = False
    ) -> tuple[str, float, list[tuple[str, float]]]:
        X_scaled = self.scaler.transform(features.reshape(1, -1))
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(X_scaled)[0]
        elif hasattr(self.model, "decision_function"):
            scores = self.model.decision_function(X_scaled)[0]
            exp_scores = np.exp(scores - np.max(scores))
            probs = exp_scores / exp_scores.sum()
        else:
            pred_idx = int(self.model.predict(X_scaled)[0])
            probs = np.zeros(len(self.classes), dtype=np.float32)
            probs[pred_idx] = 1.0

        if smooth:
            self._prob_history.append(probs)
            probs = np.mean(self._prob_history, axis=0)

        top_indices = np.argsort(probs)[::-1][:5]
        best_idx = int(top_indices[0])
        predicted_label = self.classes[best_idx]
        confidence = float(probs[best_idx])
        top_k = [(self.classes[int(i)], float(probs[int(i)])) for i in top_indices]
        return predicted_label, confidence, top_k

    def predict_image(self, img_bgr_or_gray: np.ndarray, top_k_count: int = 5) -> GesturePrediction:
        """Predict gesture from an uploaded or loaded image."""
        if img_bgr_or_gray is None or not isinstance(img_bgr_or_gray, np.ndarray) or img_bgr_or_gray.size == 0:
            raise ValueError("Invalid or empty image provided for prediction.")

        t0 = time.perf_counter()
        det = self.extractor.extract_from_image(img_bgr_or_gray)
        if not det.detected or det.features is None:
            latency = (time.perf_counter() - t0) * 1000.0
            base_bgr = (
                cv2.cvtColor(det.rgb_processed, cv2.COLOR_RGB2BGR)
                if det.rgb_processed is not None
                else (
                    cv2.cvtColor(img_bgr_or_gray, cv2.COLOR_GRAY2BGR)
                    if img_bgr_or_gray.ndim == 2
                    else img_bgr_or_gray.copy()
                )
            )
            return GesturePrediction(
                hand_detected=False,
                latency_ms=round(latency, 2),
                annotated_bgr=base_bgr,
                preprocessed_rgb=det.rgb_processed,
                status_message="No hand detected in image.",
            )

        pred_label, conf, top_k = self._classify_features(det.features, smooth=False)
        latency = (time.perf_counter() - t0) * 1000.0

        base_bgr = (
            cv2.cvtColor(det.rgb_processed, cv2.COLOR_RGB2BGR)
            if det.rgb_processed is not None
            else img_bgr_or_gray.copy()
        )
        annotated = draw_hand_landmarks(base_bgr, det.landmarks)
        return GesturePrediction(
            hand_detected=True,
            predicted_label=pred_label,
            confidence=round(conf, 4),
            top_k=top_k[:top_k_count],
            handedness=det.handedness,
            latency_ms=round(latency, 2),
            annotated_bgr=annotated,
            preprocessed_rgb=det.rgb_processed,
            status_message="OK" if conf >= self.confidence_threshold else "Low confidence prediction",
        )

    def predict_image_path(self, image_path: str | Path) -> GesturePrediction:
        img = read_image_safe(image_path, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f"Could not read image at {image_path}")
        return self.predict_image(img)

    def process_frame(self, frame_bgr: np.ndarray, *, smooth: bool = True) -> GesturePrediction:
        """Process a single video or webcam frame with optional temporal smoothing."""
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Empty video frame received.")

        t0 = time.perf_counter()
        det = self.extractor.extract_from_frame(frame_bgr)
        if not det.detected or det.features is None:
            if smooth:
                self._prob_history.clear()
            latency = (time.perf_counter() - t0) * 1000.0
            annotated = frame_bgr.copy()
            cv2.putText(
                annotated,
                "No hand detected",
                (14, 38),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 140, 255),
                2,
            )
            return GesturePrediction(
                hand_detected=False,
                latency_ms=round(latency, 2),
                annotated_bgr=annotated,
                status_message="No hand detected",
            )

        pred_label, conf, top_k = self._classify_features(det.features, smooth=smooth)
        latency = (time.perf_counter() - t0) * 1000.0
        annotated = draw_hand_landmarks(frame_bgr, det.landmarks)

        color = (16, 185, 129) if conf >= self.confidence_threshold else (0, 165, 255)
        cv2.putText(
            annotated,
            f"Class {pred_label} ({conf * 100:.1f}%)",
            (14, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.95,
            color,
            2,
        )
        return GesturePrediction(
            hand_detected=True,
            predicted_label=pred_label,
            confidence=round(conf, 4),
            top_k=top_k,
            handedness=det.handedness,
            latency_ms=round(latency, 2),
            annotated_bgr=annotated,
            status_message="OK",
        )

    def predict_video(
        self,
        video_path: str | Path,
        *,
        output_path: str | Path | None = None,
        frame_stride: int = 2,
        max_frames: int | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> dict[str, Any]:
        """Process an uploaded or local video file and return timeline, stats, and annotated path."""
        vpath = Path(video_path)
        if not vpath.exists():
            raise FileNotFoundError(f"Video file not found: {vpath}")

        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video file: {vpath}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

        writer = None
        if output_path is not None:
            out_p = Path(output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_p), fourcc, max(1.0, fps / max(1, frame_stride)), (width, height))

        self.reset_smoothing()
        timeline_rows: list[dict[str, Any]] = []
        sample_frames_rgb: list[tuple[int, str, float, np.ndarray]] = []
        frame_idx = 0
        processed_count = 0

        try:
            while cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_idx % max(1, frame_stride) == 0:
                    pred = self.process_frame(frame, smooth=True)
                    processed_count += 1
                    ts_sec = round(frame_idx / fps, 3) if fps > 0 else 0.0
                    timeline_rows.append(
                        {
                            "frame_index": frame_idx,
                            "timestamp_sec": ts_sec,
                            "hand_detected": pred.hand_detected,
                            "predicted_label": pred.predicted_label if pred.hand_detected else "None",
                            "confidence": pred.confidence,
                            "latency_ms": pred.latency_ms,
                        }
                    )
                    if writer is not None and pred.annotated_bgr is not None:
                        writer.write(pred.annotated_bgr)
                    if len(sample_frames_rgb) < 12 and pred.annotated_bgr is not None and (
                        processed_count == 1 or processed_count % max(1, (max_frames or 120) // 10) == 0
                    ):
                        sample_frames_rgb.append(
                            (
                                frame_idx,
                                pred.predicted_label or "None",
                                pred.confidence,
                                cv2.cvtColor(pred.annotated_bgr, cv2.COLOR_BGR2RGB),
                            )
                        )
                    if progress_callback is not None and total_frames > 0:
                        progress_callback(min(frame_idx + 1, total_frames), total_frames)
                    if max_frames is not None and processed_count >= max_frames:
                        break
                frame_idx += 1
        finally:
            cap.release()
            if writer is not None:
                writer.release()

        timeline_df = pd.DataFrame(timeline_rows)
        detected_df = timeline_df[timeline_df["hand_detected"]] if not timeline_df.empty else pd.DataFrame()
        freq_counts = (
            detected_df["predicted_label"].value_counts().to_dict()
            if not detected_df.empty
            else {}
        )

        return {
            "video_path": str(vpath),
            "output_path": str(output_path) if output_path else None,
            "fps": round(float(fps), 2),
            "total_frames": total_frames,
            "processed_frames": processed_count,
            "detected_frames": int(len(detected_df)),
            "detection_rate_pct": round(100.0 * len(detected_df) / max(1, processed_count), 2),
            "gesture_frequencies": {str(k): int(v) for k, v in freq_counts.items()},
            "dominant_gesture": next(iter(freq_counts.keys()), None),
            "timeline": timeline_df,
            "sample_frames": sample_frames_rgb,
        }


def run_webcam_loop(cfg: ProjectConfig | None = None, camera_index: int | None = None) -> None:
    """OpenCV real-time webcam recognition loop (press 'q' to quit)."""
    resolved_cfg = cfg or load_config()
    cam_idx = resolved_cfg.webcam_index if camera_index is None else camera_index

    with GesturePredictor(cfg=resolved_cfg, static_image_mode=False) as predictor:
        cap = cv2.VideoCapture(cam_idx)
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open webcam index {cam_idx}.")

        prev_t = time.perf_counter()
        try:
            while cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    break
                frame = cv2.flip(frame, 1)
                pred = predictor.process_frame(frame, smooth=True)
                now = time.perf_counter()
                fps = 1.0 / max(1e-6, now - prev_t)
                prev_t = now

                display = pred.annotated_bgr if pred.annotated_bgr is not None else frame
                cv2.putText(
                    display,
                    f"FPS: {fps:.1f}",
                    (14, 74),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (245, 158, 11),
                    2,
                )
                cv2.imshow("Hand Gesture Recognition (Press 'q' to quit)", display)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()
