"""Backward-compatible helper module delegating to src.preprocessing and src.hand_detector."""

from src.hand_detector import draw_hand_landmarks, landmarks_to_features
from src.preprocessing import pad_to_square, preprocess_for_mediapipe


def preprocess(img_bgr, size=224, gray=False):
    """Preprocess a BGR image for MediaPipe hand detection."""
    rgb, _ = preprocess_for_mediapipe(img_bgr, target_size=size, apply_clahe=gray)
    import cv2
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


__all__ = [
    "pad_to_square",
    "preprocess",
    "preprocess_for_mediapipe",
    "landmarks_to_features",
    "draw_hand_landmarks",
]
