"""MediaPipe Hands detection, landmark normalization, and visualization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

from src.config import ProjectConfig
from src.preprocessing import condition_silhouette_to_rgb, is_silhouette_image, preprocess_for_mediapipe

NUM_LANDMARKS = 21
FEATURE_DIM = NUM_LANDMARKS * 3  # 63 normalized (x, y, z) values
FEATURE_COLUMNS = [f"f{i}" for i in range(FEATURE_DIM)]

_SILHOUETTE_FALLBACK_PRESETS: tuple[dict[str, Any], ...] = (
    {
        "bg_rgb": (20, 22, 26),
        "fg_rgb": (235, 225, 215),
        "pad_ratio": 0.85,
        "wrist_extension_px": 45,
        "shade_min": 0.40,
        "edge_dark": 0.25,
        "out_size": 192,
    },
)


@dataclass
class HandDetectionResult:
    """Result of MediaPipe hand landmark detection and feature extraction."""

    detected: bool
    features: np.ndarray | None = None
    landmarks: Any = None
    handedness: str = "Unknown"
    detection_score: float = 0.0
    detection_pass: int = 0
    rgb_processed: np.ndarray | None = None


def landmarks_to_features(hand_landmarks: Any, width: int, height: int) -> np.ndarray:
    """
    Convert 21 MediaPipe hand landmarks into a 63-D wrist-centered, scale-normalized vector.

    Coordinates are scaled to pixel units, translated so landmark 0 (wrist) is the origin,
    and divided by the maximum 2D Euclidean distance from the wrist to any landmark.
    """
    pts = np.array(
        [[lm.x * width, lm.y * height, lm.z * width] for lm in hand_landmarks.landmark],
        dtype=np.float32,
    )
    pts = pts - pts[0]
    scale = float(np.linalg.norm(pts[:, :2], axis=1).max())
    if scale < 1e-6:
        scale = 1.0
    pts = pts / scale
    return pts.flatten()


def draw_hand_landmarks(image_bgr: np.ndarray, hand_landmarks: Any) -> np.ndarray:
    """Draw 21 hand landmarks and connections on a copy of a BGR image."""
    annotated = image_bgr.copy()
    if hand_landmarks is None:
        return annotated
    mp_drawing = mp.solutions.drawing_utils
    mp_hands = mp.solutions.hands
    mp_drawing.draw_landmarks(
        annotated,
        hand_landmarks,
        mp_hands.HAND_CONNECTIONS,
        mp_drawing.DrawingSpec(color=(16, 185, 129), thickness=2, circle_radius=3),
        mp_drawing.DrawingSpec(color=(59, 130, 246), thickness=2),
    )
    return annotated


class HandLandmarkExtractor:
    """Reusable MediaPipe Hands wrapper for static images, video frames, and live streams."""

    def __init__(
        self,
        cfg: ProjectConfig | None = None,
        *,
        static_image_mode: bool = True,
        max_num_hands: int | None = None,
        model_complexity: int | None = None,
        min_detection_confidence: float | None = None,
        min_tracking_confidence: float | None = None,
        enable_fallback_passes: bool | None = None,
    ) -> None:
        self.cfg = cfg
        self.static_image_mode = static_image_mode
        self.max_num_hands = max_num_hands or (cfg.max_num_hands if cfg else 1)
        self.model_complexity = (
            model_complexity if model_complexity is not None else (cfg.model_complexity if cfg else 1)
        )
        if min_detection_confidence is not None:
            det_conf = min_detection_confidence
        elif static_image_mode:
            det_conf = cfg.static_min_detection_confidence if cfg else 0.05
        else:
            det_conf = cfg.video_min_detection_confidence if cfg else 0.50

        trk_conf = (
            min_tracking_confidence
            if min_tracking_confidence is not None
            else (cfg.video_min_tracking_confidence if cfg else 0.50)
        )
        self.enable_fallback_passes = (
            enable_fallback_passes
            if enable_fallback_passes is not None
            else (cfg.enable_fallback_passes if cfg else True)
        )

        self._mp_hands = mp.solutions.hands
        self._hands = self._mp_hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=self.max_num_hands,
            model_complexity=self.model_complexity,
            min_detection_confidence=det_conf,
            min_tracking_confidence=trk_conf,
        )

    def close(self) -> None:
        if self._hands is not None:
            self._hands.close()
            self._hands = None

    def __enter__(self) -> HandLandmarkExtractor:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def _run_mediapipe(self, rgb_image: np.ndarray, pass_idx: int) -> HandDetectionResult | None:
        res = self._hands.process(rgb_image)
        if not res.multi_hand_landmarks:
            return None

        hand_lm = res.multi_hand_landmarks[0]
        h, w = rgb_image.shape[:2]
        features = landmarks_to_features(hand_lm, w, h)

        handedness = "Unknown"
        det_score = 0.0
        if res.multi_handedness:
            cls_info = res.multi_handedness[0].classification[0]
            handedness = cls_info.label
            det_score = float(cls_info.score)

        return HandDetectionResult(
            detected=True,
            features=features,
            landmarks=hand_lm,
            handedness=handedness,
            detection_score=det_score,
            detection_pass=pass_idx,
            rgb_processed=rgb_image,
        )

    def extract_from_image(self, img_bgr_or_gray: np.ndarray) -> HandDetectionResult:
        """Detect a hand and extract normalized 63-D features from an image."""
        if img_bgr_or_gray is None or img_bgr_or_gray.size == 0:
            return HandDetectionResult(detected=False)

        rgb_primary, used_sil = preprocess_for_mediapipe(img_bgr_or_gray, cfg=self.cfg)
        result = self._run_mediapipe(rgb_primary, pass_idx=1)
        if result is not None:
            return result

        if used_sil and self.static_image_mode and self.enable_fallback_passes:
            for idx, preset in enumerate(_SILHOUETTE_FALLBACK_PRESETS, start=2):
                rgb_fb = condition_silhouette_to_rgb(img_bgr_or_gray, **preset)
                fb_result = self._run_mediapipe(rgb_fb, pass_idx=idx)
                if fb_result is not None:
                    return fb_result

        return HandDetectionResult(detected=False, rgb_processed=rgb_primary)

    def extract_from_frame(self, frame_bgr: np.ndarray) -> HandDetectionResult:
        """Fast extraction path for live video/webcam frames (already full RGB/BGR)."""
        if frame_bgr is None or frame_bgr.size == 0:
            return HandDetectionResult(detected=False)
        if is_silhouette_image(frame_bgr, max_dim=self.cfg.silhouette_max_dim if self.cfg else 96):
            return self.extract_from_image(frame_bgr)
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self._run_mediapipe(rgb, pass_idx=1)
        return res if res is not None else HandDetectionResult(detected=False, rgb_processed=rgb)
