"""Phase 2: Consistent OpenCV preprocessing for natural images and silhouette masks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import ProjectConfig
from src.data_loader import natural_label_key, read_image_safe


def pad_to_square(img: np.ndarray, pad_value: tuple[int, int, int] | int = (0, 0, 0)) -> np.ndarray:
    """Pad an image symmetrically with constant borders to produce a square aspect ratio."""
    h, w = img.shape[:2]
    size = max(h, w)
    top = (size - h) // 2
    bottom = size - h - top
    left = (size - w) // 2
    right = size - w - left
    val = pad_value[0] if img.ndim == 2 and isinstance(pad_value, tuple) else pad_value
    return cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=val)


def is_silhouette_image(img: np.ndarray, max_dim: int = 96) -> bool:
    """Detect whether an image is a small binary/grayscale hand silhouette vs a natural photo."""
    if img is None or img.size == 0:
        return False
    h, w = img.shape[:2]
    if img.ndim == 2:
        gray = img
        is_achromatic = True
    elif img.shape[2] == 1:
        gray = img[:, :, 0]
        is_achromatic = True
    else:
        b, g, r = cv2.split(img[:, :, :3])
        max_diff = max(
            int(np.abs(b.astype(np.int16) - g.astype(np.int16)).max()),
            int(np.abs(g.astype(np.int16) - r.astype(np.int16)).max()),
        )
        is_achromatic = max_diff <= 15
        gray = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)

    if not is_achromatic:
        return False

    # Check bimodal foreground/background distribution typical of silhouette datasets
    near_black = float((gray < 40).mean())
    near_white = float((gray > 200).mean())
    is_bimodal = (near_black + near_white) >= 0.72 and near_black >= 0.20 and near_white >= 0.10
    return (max(h, w) <= max_dim) or is_bimodal


def condition_silhouette_to_rgb(
    img_bgr_or_gray: np.ndarray,
    *,
    upscale: int = 128,
    threshold: int = 90,
    wrist_extension_px: int = 30,
    pad_ratio: float = 0.50,
    shade_min: float = 0.60,
    edge_dark: float = 0.0,
    bg_rgb: tuple[int, int, int] = (12, 12, 12),
    fg_rgb: tuple[int, int, int] = (245, 245, 245),
    blur_kernel: int = 5,
    out_size: int = 224,
) -> np.ndarray:
    """Convert a cropped binary hand silhouette into a smoothly shaded RGB image for MediaPipe."""
    if img_bgr_or_gray.ndim == 3:
        gray = cv2.cvtColor(img_bgr_or_gray[:, :, :3], cv2.COLOR_BGR2GRAY)
    else:
        gray = img_bgr_or_gray

    # Invert if white background / black hand
    border_mean = float(
        np.mean(
            np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
        )
    )
    if border_mean > 180 and float(gray.mean()) > 127:
        gray = 255 - gray

    up = cv2.resize(gray, (upscale, upscale), interpolation=cv2.INTER_CUBIC)
    k = blur_kernel if blur_kernel % 2 == 1 else blur_kernel + 1
    up = cv2.GaussianBlur(up, (k, k), 0)
    _, mask = cv2.threshold(up, threshold, 255, cv2.THRESH_BINARY)

    if wrist_extension_px > 0:
        bottom_row = mask[-1:, :]
        ext = np.repeat(bottom_row, wrist_extension_px, axis=0)
        mask = np.vstack([mask, ext])

    mh, mw = mask.shape
    pt = int(mh * pad_ratio * 0.55)
    pb = int(mh * pad_ratio * 0.35)
    pl = int(mw * pad_ratio * 0.50)
    pr = int(mw * pad_ratio * 0.50)
    mask_pad = cv2.copyMakeBorder(mask, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=0)

    dist = cv2.distanceTransform(mask_pad, cv2.DIST_L2, 5)
    dist_norm = np.clip(dist / (dist.max() * 0.75 + 1e-6), 0.0, 1.0)
    shade = shade_min + (1.0 - shade_min) * dist_norm
    if edge_dark > 0:
        yy = np.linspace(1.0, 1.0 - edge_dark, mask_pad.shape[0])[:, None]
        shade = shade * yy

    alpha = cv2.GaussianBlur(mask_pad.astype(np.float32) / 255.0, (k, k), 0)
    canvas = np.zeros((*mask_pad.shape, 3), dtype=np.float32)
    canvas[:, :] = bg_rgb
    hand_col = np.zeros_like(canvas)
    for ch in range(3):
        hand_col[:, :, ch] = fg_rgb[ch] * shade

    out_rgb = canvas * (1.0 - alpha[..., None]) + hand_col * alpha[..., None]
    out_rgb = np.clip(out_rgb, 0, 255).astype(np.uint8)
    return cv2.resize(out_rgb, (out_size, out_size), interpolation=cv2.INTER_AREA)


def preprocess_for_mediapipe(
    img: np.ndarray,
    cfg: ProjectConfig | None = None,
    *,
    target_size: int | None = None,
    apply_clahe: bool = False,
) -> tuple[np.ndarray, bool]:
    """
    Preprocess an image (BGR or Grayscale) into an RGB square image ready for MediaPipe.

    Returns (rgb_image, used_silhouette_conditioning).
    """
    if img is None or img.size == 0:
        raise ValueError("Input image is empty or None.")

    size = target_size or (cfg.target_size if cfg else 224)
    max_dim = cfg.silhouette_max_dim if cfg else 96

    if is_silhouette_image(img, max_dim=max_dim):
        rgb = condition_silhouette_to_rgb(
            img,
            upscale=cfg.silhouette_upscale if cfg else 128,
            threshold=cfg.silhouette_threshold if cfg else 90,
            wrist_extension_px=cfg.wrist_extension_px if cfg else 30,
            pad_ratio=cfg.pad_ratio if cfg else 0.50,
            shade_min=cfg.shade_min if cfg else 0.60,
            blur_kernel=cfg.blur_kernel if cfg else 5,
            out_size=size,
        )
        return rgb, True

    if img.ndim == 2:
        bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        bgr = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    else:
        bgr = img

    if apply_clahe:
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_ch = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_ch)
        bgr = cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    sq = pad_to_square(bgr, pad_value=(0, 0, 0))
    interp = cv2.INTER_AREA if max(sq.shape[:2]) > size else cv2.INTER_LINEAR
    resized = cv2.resize(sq, (size, size), interpolation=interp)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB), False


def run_preprocessing_showcase(cfg: ProjectConfig, num_samples: int = 8) -> dict[str, Any]:
    """Generate before/after preprocessing examples and report from the cleaned manifest."""
    if not cfg.cleaned_manifest.exists():
        raise FileNotFoundError(
            f"Cleaned manifest not found at {cfg.cleaned_manifest}. Run cleaning first."
        )

    df = pd.read_csv(cfg.cleaned_manifest, dtype={"label": str})
    classes = sorted(df["label"].unique(), key=natural_label_key)
    chosen_classes = classes[:num_samples]

    fig, axes = plt.subplots(2, len(chosen_classes), figsize=(len(chosen_classes) * 2.2, 4.8))
    silhouette_count = 0
    processed_count = 0

    for idx, cls in enumerate(chosen_classes):
        row = df[df["label"] == cls].iloc[0]
        raw = read_image_safe(row["path"], cv2.IMREAD_UNCHANGED)
        if raw is None:
            continue
        proc_rgb, used_sil = preprocess_for_mediapipe(raw, cfg=cfg)
        processed_count += 1
        if used_sil:
            silhouette_count += 1

        raw_vis = cv2.cvtColor(raw, cv2.COLOR_GRAY2RGB) if raw.ndim == 2 else cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
        axes[0, idx].imshow(raw_vis)
        axes[0, idx].set_title(f"Raw C{cls} ({raw.shape[1]}x{raw.shape[0]})", fontsize=9)
        axes[0, idx].axis("off")

        axes[1, idx].imshow(proc_rgb)
        axes[1, idx].set_title(f"Preprocessed ({proc_rgb.shape[0]}x{proc_rgb.shape[1]})", fontsize=9)
        axes[1, idx].axis("off")

    fig.suptitle("Image Preprocessing: Raw vs MediaPipe-Ready Input", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig_path = cfg.figures_dir / "preprocessing_examples.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    report = {
        "target_size": cfg.target_size,
        "silhouette_max_dim": cfg.silhouette_max_dim,
        "wrist_extension_px": cfg.wrist_extension_px,
        "pad_ratio": cfg.pad_ratio,
        "shade_min": cfg.shade_min,
        "samples_previewed": processed_count,
        "silhouette_conditioned": silhouette_count,
        "figure_path": str(fig_path),
    }
    (cfg.reports_dir / "preprocessing_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
