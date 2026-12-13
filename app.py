"""Streamlit Application Entry Point for Hand Gesture Recognition."""

from __future__ import annotations

import streamlit as st

from src.ui.pages_ml import (
    page_image_recognition,
    page_live_recognition,
    page_training_eval,
    page_video_recognition,
)
from src.ui.pages_overview import (
    page_about,
    page_dataset_explorer,
    page_home,
    page_preprocessing,
)
from src.ui.styles import get_config, inject_theme, load_json_report, pipeline_status

st.set_page_config(
    page_title="Gesture Studio",
    page_icon="🖐️",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_theme()
cfg = get_config()

PAGES = {
    "🏠  Dashboard": page_home,
    "🗂️  Dataset Explorer": page_dataset_explorer,
    "🧪  Preprocessing": page_preprocessing,
    "📈  Model Training": page_training_eval,
    "🖼️  Image Recognition": page_image_recognition,
    "🎞️  Video Recognition": page_video_recognition,
    "📷  Live Recognition": page_live_recognition,
    "ℹ️  About": page_about,
}

with st.sidebar:
    st.markdown(
        """
        <div class="brand">
            <div class="brand-logo">🖐️</div>
            <div><div class="brand-name">Gesture Studio</div>
            <div class="brand-sub">MediaPipe + Scikit-learn</div></div>
        </div>
        <div class="nav-title">Navigation</div>
        """,
        unsafe_allow_html=True,
    )
    st.session_state["_nav_options"] = list(PAGES.keys())
    selected_page = st.radio("Navigation", list(PAGES.keys()), key="nav", label_visibility="collapsed")

    meta = load_json_report(cfg.model_metadata)
    if meta:
        st.markdown(
            f"""
            <div class="side-card">
                <div class="t">Active model</div>
                <div class="v">{meta["best_model_name"]} · {meta["best_metrics"]["accuracy"] * 100:.2f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    status = pipeline_status(cfg)
    done = sum(status.values())
    steps = "".join(
        f'<div class="step"><span class="dot {"" if ok else "off"}"></span>{name}</div>' for name, ok in status.items()
    )
    st.markdown(
        f"""
        <div class="side-card">
            <div class="t">Pipeline status · {done}/{len(status)} ready</div>
            <div class="meter"><span style="width:{done / len(status) * 100:.0f}%"></span></div>
            {steps}
        </div>
        """,
        unsafe_allow_html=True,
    )

PAGES[selected_page](cfg)
