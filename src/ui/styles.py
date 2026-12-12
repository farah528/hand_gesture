"""Streamlit visual theme, reusable metric cards, and cached backend loaders."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.config import ProjectConfig, load_config
from src.inference import GesturePredictor


CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1320px;
}

.hero-banner {
    background: linear-gradient(135deg, #0F172A 0%, #1E293B 55%, #1D4ED8 100%);
    border: 1px solid rgba(148, 163, 184, 0.25);
    border-radius: 16px;
    padding: 1.75rem 2rem;
    color: #F8FAFC;
    margin-bottom: 1.25rem;
    box-shadow: 0 10px 28px rgba(15, 23, 42, 0.20);
}

.hero-title {
    font-size: 1.85rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    margin: 0 0 0.35rem 0;
}

.hero-subtitle {
    color: #CBD5E1;
    font-size: 0.98rem;
    margin: 0;
    line-height: 1.5;
}

.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 1rem 1.15rem;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}

.kpi-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 18px rgba(15, 23, 42, 0.08);
}

.kpi-label {
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #64748B;
    margin-bottom: 0.25rem;
}

.kpi-value {
    font-size: 1.65rem;
    font-weight: 800;
    color: #0F172A;
    line-height: 1.2;
}

.kpi-delta {
    font-size: 0.80rem;
    color: #10B981;
    font-weight: 600;
    margin-top: 0.25rem;
}

.status-pill {
    display: inline-block;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
}

.status-ok {
    background: #DCFCE7;
    color: #166534;
    border: 1px solid #86EFAC;
}

.status-warn {
    background: #FEF3C7;
    color: #92400E;
    border: 1px solid #FCD34D;
}

.status-missing {
    background: #FEE2E2;
    color: #991B1B;
    border: 1px solid #FCA5A5;
}

.section-header {
    font-size: 1.2rem;
    font-weight: 700;
    color: #0F172A;
    border-left: 4px solid #2563EB;
    padding-left: 0.65rem;
    margin: 1.25rem 0 0.75rem 0;
}

.prediction-box {
    background: linear-gradient(135deg, #EFF6FF 0%, #ECFDF5 100%);
    border: 1px solid #BFDBFE;
    border-radius: 14px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1rem;
}

@media (prefers-color-scheme: dark) {
    .kpi-card {
        background: #1E293B;
        border-color: #334155;
    }
    .kpi-label { color: #94A3B8; }
    .kpi-value { color: #F8FAFC; }
    .section-header { color: #F1F5F9; }
    .prediction-box {
        background: linear-gradient(135deg, #1E293B 0%, #064E3B 100%);
        border-color: #334155;
    }
}
</style>
"""


def inject_theme() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_hero(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-title">{title}</div>
            <p class="hero-subtitle">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, delta: str = "") -> None:
    delta_html = f'<div class="kpi-delta">{delta}</div>' if delta else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section(title: str) -> None:
    st.markdown(f'<div class="section-header">{title}</div>', unsafe_allow_html=True)


@st.cache_resource
def get_config() -> ProjectConfig:
    return load_config()


def load_json_report(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def load_csv_safe(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


@st.cache_resource
def get_static_predictor(model_mtime: float) -> GesturePredictor:
    """Cache predictor in memory; invalidates automatically when model file changes."""
    _ = model_mtime
    cfg = load_config()
    return GesturePredictor(cfg=cfg, static_image_mode=True)


def get_cached_predictor_or_none(cfg: ProjectConfig) -> GesturePredictor | None:
    if not (cfg.best_model.exists() and cfg.scaler.exists() and cfg.label_encoder.exists()):
        return None
    mtime = cfg.best_model.stat().st_mtime
    return get_static_predictor(mtime)


def pipeline_status(cfg: ProjectConfig) -> dict[str, bool]:
    return {
        "Dataset Inspection": (cfg.reports_dir / "inspection_report.json").exists(),
        "Data Cleaning": cfg.cleaned_manifest.exists(),
        "Image Preprocessing": (cfg.reports_dir / "preprocessing_report.json").exists(),
        "Feature Extraction": cfg.landmarks_csv.exists(),
        "Dataset Preparation": cfg.prepared_dataset.exists(),
        "Model Training": cfg.best_model.exists() and cfg.model_metadata.exists(),
        "Model Evaluation": (cfg.reports_dir / "evaluation_report.json").exists(),
    }
