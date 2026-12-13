"""Streamlit visual theme, reusable metric cards, and cached backend loaders."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.config import ProjectConfig, load_config
from src.inference import GesturePredictor


CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&family=Sora:wght@500;600;700;800&display=swap');

:root {
    --m900:#2A2140; --m700:#4C3490; --m600:#6A4BB5; --m500:#7C5CBF; --m400:#9B7FD6;
    --m300:#C9B8EA; --m200:#DDD0F3; --m100:#EDE6F8; --m50:#F6F2FC;
    --muted:#6E6585; --line:#E4DCF3; --ok:#2E9E6B; --bad:#D6456B;
    --shadow:0 6px 24px rgba(124,92,191,.12); --shadow-lg:0 14px 36px rgba(124,92,191,.22);
    --grad:linear-gradient(135deg,#9B7FD6 0%,#7C5CBF 55%,#5F3FAA 100%);
}
html, body, [class*="css"], .stApp { font-family:'Manrope',-apple-system,sans-serif; color:var(--m900); }
.stApp { background: radial-gradient(1200px 500px at 85% -10%, #EFE7FB 0%, transparent 60%), #FBF9FE; }
.block-container { padding-top:1.6rem; padding-bottom:3rem; max-width:1360px; }
header[data-testid="stHeader"] { background:transparent; }
::-webkit-scrollbar { width:10px; height:10px; }
::-webkit-scrollbar-thumb { background:var(--m300); border-radius:10px; }
::-webkit-scrollbar-thumb:hover { background:var(--m400); }

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] { background:linear-gradient(180deg,#F3EDFB 0%,#FFFFFF 70%); border-right:1px solid var(--line); }
[data-testid="stSidebar"] > div:first-child { padding-top:0; }
[data-testid="stSidebarContent"] { padding-top:0; }
[data-testid="stSidebarUserContent"] { padding-top:1rem; }
.brand { display:flex; align-items:center; gap:.75rem; padding:.4rem .25rem 1rem; }
.brand-logo { width:44px; height:44px; border-radius:14px; background:var(--grad); display:flex; align-items:center;
    justify-content:center; font-size:1.4rem; box-shadow:0 8px 18px rgba(124,92,191,.35); }
.brand-name { font-weight:800; font-size:1.12rem; color:var(--m700); line-height:1.1; }
.brand-sub { font-size:.78rem; color:var(--muted); }
.nav-title { font-size:.8rem; font-weight:700; color:var(--muted); margin:.9rem .4rem .4rem; }

[data-testid="stSidebar"] [role="radiogroup"] { gap:.3rem; }
[data-testid="stSidebar"] [role="radiogroup"] > label {
    width:100%; padding:.62rem .85rem; border-radius:12px; border:1px solid transparent; cursor:pointer;
    transition:all .18s ease; background:transparent; margin:0; }
[data-testid="stSidebar"] [role="radiogroup"] > label > div:first-child { display:none; }
[data-testid="stSidebar"] [role="radiogroup"] > label p { font-weight:600; font-size:.95rem; color:var(--m900); }
[data-testid="stSidebar"] [role="radiogroup"] > label:hover { background:var(--m100); transform:translateX(4px); border-color:var(--m200); }
[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) {
    background:var(--grad); box-shadow:0 8px 20px rgba(124,92,191,.35); transform:translateX(4px); }
[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) p { color:#fff; font-weight:700; }

.side-card { background:#fff; border:1px solid var(--line); border-radius:14px; padding:.9rem 1rem; margin-top:.6rem; box-shadow:var(--shadow); }
.side-card .t { font-size:.8rem; color:var(--muted); font-weight:600; }
.side-card .v { font-size:1.35rem; font-weight:800; color:var(--m700); }
.meter { height:8px; border-radius:99px; background:var(--m100); overflow:hidden; margin:.45rem 0 .6rem; }
.meter > span { display:block; height:100%; border-radius:99px; background:var(--grad); transition:width .6s ease; }
.step { display:flex; align-items:center; gap:.5rem; font-size:.84rem; padding:.18rem 0; color:var(--m900); }
.dot { width:9px; height:9px; border-radius:50%; background:var(--ok); box-shadow:0 0 0 3px rgba(46,158,107,.18); }
.dot.off { background:#C9C2D8; box-shadow:none; }

/* ---------- Hero ---------- */
.hero-banner { position:relative; overflow:hidden; background:linear-gradient(120deg,#FFFFFF 0%,#F3ECFC 100%);
    border:1px solid var(--line); border-radius:20px; padding:1.7rem 2rem; margin-bottom:1.3rem; box-shadow:var(--shadow); }
.hero-banner::after { content:""; position:absolute; right:-60px; top:-70px; width:240px; height:240px; border-radius:50%;
    background:radial-gradient(circle,rgba(155,127,214,.45),rgba(155,127,214,0) 70%); }
.hero-banner::before { content:""; position:absolute; left:0; top:0; bottom:0; width:6px; background:var(--grad); }
.hero-title { font-size:1.8rem; font-weight:800; letter-spacing:-.02em; color:var(--m700); margin:0 0 .3rem; position:relative; z-index:1; }
.hero-subtitle { color:var(--muted); font-size:.98rem; margin:0; line-height:1.6; max-width:80ch; position:relative; z-index:1; }

/* ---------- KPI cards ---------- */
.kpi-card { position:relative; display:flex; gap:.9rem; align-items:center; background:#fff; border:1px solid var(--line);
    border-radius:16px; padding:1rem 1.1rem; box-shadow:var(--shadow); transition:all .22s ease; overflow:hidden; min-height:112px; }
.kpi-card::before { content:""; position:absolute; left:0; top:0; right:0; height:4px; background:var(--grad); opacity:.0; transition:opacity .2s; }
.kpi-card:hover { transform:translateY(-4px); box-shadow:var(--shadow-lg); border-color:var(--m300); }
.kpi-card:hover::before { opacity:1; }
.kpi-icon { flex:0 0 auto; width:46px; height:46px; border-radius:14px; background:var(--m100); display:flex; align-items:center; justify-content:center; font-size:1.3rem; }
.kpi-label { font-size:.84rem; font-weight:600; color:var(--muted); }
.kpi-value { font-size:1.55rem; font-weight:800; color:var(--m700); line-height:1.15; }
.kpi-delta { font-size:.8rem; color:var(--m500); font-weight:600; margin-top:.15rem; }

/* ---------- Pills & sections ---------- */
.status-pill { display:inline-block; padding:.22rem .7rem; border-radius:999px; font-size:.78rem; font-weight:700; }
.status-ok { background:#E7F7EF; color:#1F7A52; border:1px solid #B5E6CD; }
.status-warn { background:#FEF3C7; color:#92400E; border:1px solid #FCD34D; }
.status-missing { background:#FDE8EC; color:#9B1C3A; border:1px solid #F5B5C2; }
.section-header { font-size:1.18rem; font-weight:800; color:var(--m900); margin:1.7rem 0 .85rem; display:flex; align-items:center; gap:.6rem; }
.section-header::before { content:""; width:10px; height:24px; border-radius:6px; background:var(--grad); }
.prediction-box { background:linear-gradient(120deg,#F6F2FC,#fff); border:1px solid var(--m300); border-radius:18px; padding:1.3rem 1.6rem;
    margin-bottom:1rem; box-shadow:var(--shadow); }
.prediction-box h3 { color:var(--m700); font-weight:800; }

/* ---------- Chart cards (only our keyed containers) ---------- */
[class*="st-key-chartcard"] { background:#fff; border:1px solid var(--line); border-radius:16px; padding:.9rem 1rem .5rem;
    box-shadow:var(--shadow); transition:box-shadow .2s ease, border-color .2s, transform .2s; }
[class*="st-key-chartcard"]:hover { box-shadow:var(--shadow-lg); border-color:var(--m300); transform:translateY(-2px); }

/* ---------- Pipeline stage cards ---------- */
.stage-card { background:#fff; border:1px solid var(--line); border-radius:14px; padding:.8rem .9rem; height:100%;
    box-shadow:var(--shadow); transition:all .2s ease; }
.stage-card:hover { transform:translateY(-3px); box-shadow:var(--shadow-lg); border-color:var(--m300); }
.stage-name { font-weight:700; font-size:.9rem; color:var(--m900); margin-bottom:.5rem; min-height:2.5em; line-height:1.25; }

/* ---------- Buttons ---------- */
.stButton > button, .stDownloadButton > button { border-radius:12px; font-weight:700; border:1px solid var(--m300); background:#fff; color:var(--m700);
    padding:.55rem 1.1rem; transition:all .18s ease; box-shadow:0 2px 6px rgba(124,92,191,.08); }
.stButton > button:hover, .stDownloadButton > button:hover { border-color:var(--m500); color:var(--m600); transform:translateY(-2px);
    box-shadow:0 8px 18px rgba(124,92,191,.22); }
.stButton > button:active { transform:translateY(0) scale(.98); }
.stButton > button[kind="primary"] { background:var(--grad); color:#fff; border:none; box-shadow:0 8px 20px rgba(124,92,191,.38); }
.stButton > button[kind="primary"]:hover { color:#fff; filter:brightness(1.08); box-shadow:0 12px 26px rgba(124,92,191,.5); }
.stButton > button:focus-visible { outline:3px solid var(--m300); outline-offset:2px; }

/* ---------- Tabs ---------- */
.stTabs [data-baseweb="tab-list"] { gap:.4rem; background:var(--m50); padding:.3rem; border-radius:14px; border:1px solid var(--line); }
.stTabs [data-baseweb="tab"] { border-radius:10px; padding:.45rem 1rem; font-weight:700; color:var(--muted); transition:all .15s; }
.stTabs [data-baseweb="tab"]:hover { background:var(--m100); color:var(--m700); }
.stTabs [aria-selected="true"] { background:#fff !important; color:var(--m600) !important; box-shadow:0 3px 10px rgba(124,92,191,.18); }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display:none; }

/* ---------- Inputs ---------- */
[data-baseweb="select"] > div, .stNumberInput input, .stTextInput input { border-radius:12px !important; border-color:var(--line) !important; background:#fff !important; }
[data-baseweb="select"] > div:hover { border-color:var(--m400) !important; }
[data-testid="stFileUploaderDropzone"] { border:2px dashed var(--m300); border-radius:16px; background:var(--m50); transition:all .2s; }
[data-testid="stFileUploaderDropzone"]:hover { border-color:var(--m500); background:var(--m100); }
.stSlider [data-baseweb="slider"] div[role="slider"] { background:var(--m500); box-shadow:0 0 0 6px rgba(124,92,191,.18); }
.stProgress > div > div > div > div { background:var(--grad); border-radius:99px; }
.stProgress > div > div > div { background:var(--m100); border-radius:99px; }
[data-testid="stMetric"] { background:#fff; border:1px solid var(--line); border-radius:14px; padding:.8rem 1rem; box-shadow:var(--shadow); }
[data-testid="stMetricValue"] { color:var(--m700); font-weight:800; }
[data-testid="stExpander"] { border:1px solid var(--line); border-radius:14px; background:#fff; box-shadow:var(--shadow); }
[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:14px; overflow:hidden; }
[data-testid="stImage"] img { border-radius:14px; }
div[data-testid="stAlert"] { border-radius:14px; }
/* ---------- Typography ---------- */
h1, h2, h3, h4 { font-family:'Sora','Manrope',sans-serif; letter-spacing:-.01em; color:var(--m900); }
h1 { font-weight:800; } h2, h3 { font-weight:700; } h4 { font-weight:600; }
.hero-title, .kpi-value, .brand-name, .section-header, .side-card .v, .action-title, .stage-name { font-family:'Sora','Manrope',sans-serif; }
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li { line-height:1.7; }
[data-testid="stWidgetLabel"] p { font-weight:700; font-size:.88rem; color:var(--m700); }
[data-testid="stCaptionContainer"] { color:var(--muted); font-size:.86rem; }
code { background:var(--m100); color:var(--m700); padding:.12rem .45rem; border-radius:6px; font-size:.85em; }
[data-testid="stDataFrame"] { font-family:'Manrope',sans-serif; }

/* ---------- Sidebar flush to the top ---------- */
[data-testid="stSidebarHeader"] { position:absolute; top:.4rem; right:.4rem; padding:0 !important; height:auto !important; min-height:0 !important; z-index:20; }
[data-testid="stSidebarContent"] { padding-top:0 !important; }
[data-testid="stSidebarUserContent"] { padding-top:.9rem !important; }
.brand { padding-right:2rem; }
[data-testid="stSidebar"] ::-webkit-scrollbar { width:6px; }

/* ---------- Quick-action cards ---------- */
.action-card { background:#fff; border:1px solid var(--line); border-radius:16px; padding:1.1rem 1.2rem; margin-bottom:.5rem;
    box-shadow:var(--shadow); transition:all .22s ease; min-height:150px; }
.action-card:hover { transform:translateY(-4px); box-shadow:var(--shadow-lg); border-color:var(--m300); }
.action-icon { width:44px; height:44px; border-radius:13px; background:var(--m100); display:flex; align-items:center; justify-content:center; font-size:1.3rem; margin-bottom:.6rem; }
.action-title { font-weight:700; font-size:1.02rem; color:var(--m700); margin-bottom:.2rem; }
.action-desc { font-size:.88rem; color:var(--muted); line-height:1.55; }

/* ---------- Page entrance (once) ---------- */
@keyframes pageIn { from { opacity:0; transform:translateY(8px); } to { opacity:1; transform:none; } }
.block-container { animation:pageIn .4s ease both; }
@media (prefers-reduced-motion: reduce) { .block-container { animation:none; } * { transition:none !important; } }
</style>
"""


def inject_theme() -> None:
    st.session_state["_card_n"] = 0
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def goto(name: str) -> None:
    """Callback for buttons: switch the sidebar navigation to the page whose label contains `name`."""
    for opt in st.session_state.get("_nav_options", []):
        if name in opt:
            st.session_state["nav"] = opt
            return


def render_hero(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="hero-banner"><div class="hero-title">{title}</div><p class="hero-subtitle">{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


ICONS = {"image": "🖼️", "class": "🏷️", "acc": "🎯", "train": "🧠", "model": "🤖", "ok": "✅", "bad": "⚠️",
         "hand": "🖐️", "f1": "📊", "time": "⏱️", "frame": "🎞️", "default": "✨"}


def _icon_for(label: str) -> str:
    l = label.lower()
    for key, words in {
        "acc": ("accuracy",), "image": ("image", "processed"), "class": ("class", "gesture"),
        "train": ("training", "samples"), "model": ("model",), "bad": ("corrupt", "fail", "duplicate"),
        "hand": ("hand", "detect"), "f1": ("f1", "balance"), "time": ("fps", "latency"), "frame": ("frame",),
    }.items():
        if any(w in l for w in words):
            return ICONS[key]
    return ICONS["default"]


def render_kpi_card(label: str, value: str, delta: str = "", icon: str = "") -> None:
    delta_html = f'<div class="kpi-delta">{delta}</div>' if delta else ""
    html = (
        '<div class="kpi-card">'
        f'<div class="kpi-icon">{icon or _icon_for(label)}</div>'
        f'<div><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div>{delta_html}</div>'
        "</div>"
    )
    st.markdown(html, unsafe_allow_html=True)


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


def _file_name(row: pd.Series) -> str:
    image_id = str(row.get("image_id", "")).replace("\\", "/")
    name = image_id.split("/")[-1] if image_id else ""
    return name or re.split(r"[\\/]", str(row["path"]))[-1]


@st.cache_data(show_spinner=False)
def _load_manifest_cached(manifest_path: str, mtime: float, train_dir: str, test_dir: str) -> pd.DataFrame:
    """Read the manifest and rebuild image paths from the local dataset folders when the
    stored absolute paths come from another computer."""
    _ = mtime
    df = pd.read_csv(manifest_path)
    bases = {"train": Path(train_dir), "test": Path(test_dir)}

    def fix(row: pd.Series) -> str:
        stored = Path(str(row["path"]))
        if stored.is_file():
            return str(stored)
        base = bases.get(str(row["split"]), bases["test"])
        return str(base / str(row["label"]) / _file_name(row))

    df["path"] = df.apply(fix, axis=1)
    return df


def load_manifest(cfg: ProjectConfig) -> pd.DataFrame | None:
    if not cfg.cleaned_manifest.exists():
        return None
    try:
        return _load_manifest_cached(
            str(cfg.cleaned_manifest), cfg.cleaned_manifest.stat().st_mtime, str(cfg.train_dir), str(cfg.test_dir)
        )
    except Exception:
        return None


def dataset_available(cfg: ProjectConfig) -> bool:
    return cfg.train_dir.is_dir() and cfg.test_dir.is_dir()


def dataset_warning(cfg: ProjectConfig) -> None:
    st.warning(
        "The image files of the dataset were not found, so images cannot be displayed. "
        f"Expected folders: `{cfg.train_dir}` and `{cfg.test_dir}`. "
        "Extract `data.rar` so that both folders exist (each containing the class folders 0 to 19), "
        "or place them in `data/test/train/train` and `data/test/test` inside the project."
    )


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
