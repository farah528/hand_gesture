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
from src.ui.styles import get_config, inject_theme, pipeline_status

st.set_page_config(
    page_title="Hand Gesture Recognition Studio",
    page_icon="🖐️",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_theme()
cfg = get_config()

PAGES = {
    "Home / Dashboard": page_home,
    "Dataset Explorer": page_dataset_explorer,
    "Data Preprocessing": page_preprocessing,
    "Model Training & Evaluation": page_training_eval,
    "Image Recognition": page_image_recognition,
    "Video Recognition": page_video_recognition,
    "Live Recognition": page_live_recognition,
    "About / Technical Info": page_about,
}

with st.sidebar:
    st.title("Gesture CV Studio")
    st.caption("MediaPipe Hands + Scikit-learn (CPU)")
    selected_page = st.radio("Navigation", list(PAGES.keys()), label_visibility="collapsed")

    st.divider()
    st.subheader("Pipeline Status")
    for stage_name, is_ready in pipeline_status(cfg).items():
        icon = "[OK]" if is_ready else "[--]"
        st.caption(f"{icon} {stage_name}")

PAGES[selected_page](cfg)
