"""Interactive Plotly charts using the light mauve theme."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PURPLE = "#7C5CBF"
PURPLE_DARK = "#4C3490"
PURPLE_LIGHT = "#C9B8EA"
LILAC = "#EDE6F8"
ROSE = "#D6456B"
INK = "#2A2140"
MUTED = "#6E6585"
PALETTE = [PURPLE, "#B79CE8", "#4C3490", "#E0A6D6", "#8FA3E8", "#F0C987"]
SCALE_CM = [[0.0, "#F1EBFA"], [0.08, "#E3D8F5"], [0.35, "#B9A2E3"], [0.7, "#7C5CBF"], [1.0, "#3D2A7A"]]
SCALE = [[0.0, "#FBF9FE"], [0.35, "#DCCFF3"], [0.7, "#9B7FD6"], [1.0, "#3D2A7A"]]


PLOT_CONFIG = {"displaylogo": False, "displayModeBar": "hover", "responsive": True,
               "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"]}


def render(fig: go.Figure, key: str | None = None) -> None:
    """Draw a figure inside a hover-lift card; never crash the page on a bad figure."""
    n = st.session_state.get("_card_n", 0) + 1
    st.session_state["_card_n"] = n
    try:
        box = st.container(key=f"chartcard_{n}")
    except TypeError:  # very old Streamlit without keyed containers
        box = st.container()
    with box:
        try:
            st.plotly_chart(fig, use_container_width=True, config=PLOT_CONFIG, key=key)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Chart could not be drawn: {exc}")


def _style(fig: go.Figure, height: int = 380, legend: bool = False) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Manrope, Inter, sans-serif", color=INK, size=13),
        margin=dict(l=10, r=10, t=86 if legend else 62, b=10),
        showlegend=legend,
        colorway=PALETTE,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, title_text=""),
        transition=dict(duration=450, easing="cubic-in-out"),
        hovermode="closest",
        hoverlabel=dict(bgcolor="white", font_size=13, bordercolor=PURPLE_LIGHT),
        title_font=dict(size=16, color=PURPLE_DARK, family="Sora, Manrope, sans-serif"),
        title_x=0, title_y=0.97, title_yanchor="top",
    )
    fig.update_xaxes(gridcolor=LILAC, zeroline=False, linecolor=PURPLE_LIGHT)
    fig.update_yaxes(gridcolor=LILAC, zeroline=False, linecolor=PURPLE_LIGHT)
    return fig


def class_distribution(manifest_df: pd.DataFrame, key) -> go.Figure:
    df = manifest_df.assign(label=manifest_df["label"].astype(str))
    counts = df.groupby(["label", "split"]).size().reset_index(name="images")
    order = sorted(counts["label"].unique(), key=key)
    fig = px.bar(counts, x="label", y="images", color="split", barmode="group",
                 category_orders={"label": order},
                 color_discrete_map={"train": PURPLE, "test": PURPLE_LIGHT},
                 labels={"label": "Gesture class", "images": "Images", "split": "Split"},
                 title="Images per class (train vs test)")
    fig.update_xaxes(type="category")
    return _style(fig, legend=True)


def confusion_matrix(cm: list, classes: list[str], normalize: bool = True) -> go.Figure:
    arr = np.array(cm, dtype=float)
    rates = arr / np.maximum(arr.sum(axis=1, keepdims=True), 1)
    z = rates if normalize else arr
    labels = [f"Class {c}" for c in classes]
    top = float(z.max()) or 1.0

    # One number per cell: counts, or rounded percentages in rate mode.
    annotations = []
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            value = z[i, j]
            if value == 0:
                text, color = "0", "#CDBFE8"
            else:
                text = (f"{value * 100:.0f}" if value >= 0.005 else "<1") if normalize else f"{int(arr[i, j])}"
                color = "#FFFFFF" if value > 0.45 * top else "#2A2140"
            annotations.append(dict(x=labels[j], y=labels[i], text=text, showarrow=False, xref="x", yref="y",
                                    font=dict(size=11, color=color, family="Manrope, sans-serif")))

    fig = go.Figure(go.Heatmap(
        z=z, x=labels, y=labels, colorscale=SCALE_CM, zmin=0, zmax=top, xgap=2, ygap=2, customdata=arr,
        hovertemplate=("True: %{y}<br>Predicted: %{x}<br>Images: %{customdata:.0f}<br>Rate: %{z:.1%}<extra></extra>"
                       if normalize else "True: %{y}<br>Predicted: %{x}<br>Images: %{z:.0f}<extra></extra>"),
        colorbar=dict(title="Rate" if normalize else "Images", tickformat=".0%" if normalize else "d", thickness=14)))
    fig.update_yaxes(autorange="reversed", type="category")
    fig.update_xaxes(type="category", side="bottom", tickangle=-45)
    fig.update_layout(title="Confusion matrix" + (" (% of each true class)" if normalize else " (number of images)"),
                      xaxis_title="Predicted class", yaxis_title="True class", annotations=annotations)
    return _style(fig, 720)


def per_class_f1(df: pd.DataFrame) -> go.Figure:
    d = df.copy()
    d["class"] = d["class"].astype(str)
    fig = px.bar(d, x="class", y="f1_score", color="f1_score",
                 color_continuous_scale=SCALE, hover_data=["precision", "recall", "support"],
                 labels={"class": "Gesture class", "f1_score": "F1-score"},
                 title="F1-score per class")
    fig.update_yaxes(range=[max(0.0, float(d["f1_score"].min()) - 0.05), 1.005])
    fig.update_coloraxes(showscale=False)
    fig.update_xaxes(type="category")
    return _style(fig)


def model_comparison(models: dict) -> go.Figure:
    rows = []
    for name, m in models.items():
        for metric in ("accuracy", "f1_weighted", "f1_macro"):
            if metric in m:
                rows.append({"Model": name, "Metric": metric, "Score": m[metric]})
    fig = px.bar(pd.DataFrame(rows), x="Metric", y="Score", color="Model", barmode="group",
                 color_discrete_sequence=[PURPLE, PURPLE_LIGHT], title="SVM vs Random Forest",
                 text_auto=".3f")
    fig.update_yaxes(range=[0.95, 1.0])
    fig.update_xaxes(title_text="")
    return _style(fig, 360, legend=True)


def top_k(top: list[tuple[str, float]]) -> go.Figure:
    d = pd.DataFrame(top, columns=["label", "prob"])
    d["name"] = "Class " + d["label"].astype(str)
    fig = px.bar(d.iloc[::-1], x="prob", y="name", orientation="h", text=d.iloc[::-1]["prob"].map("{:.1%}".format),
                 labels={"prob": "Probability", "name": ""}, title="Top predictions")
    fig.update_traces(marker_color=PURPLE, textposition="outside")
    fig.update_xaxes(range=[0, 1.1], tickformat=".0%")
    return _style(fig, 300)


def gesture_frequency(freqs: dict) -> go.Figure:
    d = pd.DataFrame([{"name": f"Class {k}", "frames": v} for k, v in freqs.items()])
    fig = px.bar(d, x="name", y="frames", labels={"name": "Gesture", "frames": "Frames"},
                 title="Gesture frequency")
    fig.update_traces(marker_color=PURPLE)
    return _style(fig, 320)


def timeline(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["timestamp_sec"], y=df["confidence"], mode="lines+markers",
                             line=dict(color=PURPLE, width=2), fill="tozeroy",
                             fillcolor="rgba(124,92,191,0.12)", customdata=df["predicted_label"],
                             hovertemplate="t=%{x:.2f}s<br>Confidence %{y:.1%}<br>Class %{customdata}<extra></extra>"))
    fig.update_yaxes(range=[0, 1.02], tickformat=".0%", title="Confidence")
    fig.update_xaxes(title="Time (s)")
    fig.update_layout(title="Confidence over time")
    return _style(fig, 340)


def donut(values: dict, title: str, center: str = "") -> go.Figure:
    items = {str(k): v for k, v in values.items() if v}
    fig = go.Figure(go.Pie(labels=list(items), values=list(items.values()), hole=0.64, sort=False,
                           marker=dict(colors=PALETTE, line=dict(color="white", width=3)),
                           textinfo="percent", textfont=dict(color="white", size=13),
                           hovertemplate="%{label}<br>%{value:,} images (%{percent})<extra></extra>"))
    fig.update_layout(title=title, annotations=[dict(text=center, x=0.5, y=0.5, showarrow=False,
                                                      font=dict(size=20, color=PURPLE_DARK, family="Sora, Manrope"))])
    return _style(fig, 340, legend=True)


def detection_rate(per_class: dict) -> go.Figure:
    d = pd.DataFrame([{"class": str(k), "rate": v["detection_rate_pct"], "detected": v["detected"],
                       "failed": v["failed"]} for k, v in per_class.items()])
    fig = px.bar(d, x="class", y="rate", color="rate", color_continuous_scale=SCALE,
                 hover_data=["detected", "failed"], labels={"class": "Gesture class", "rate": "Detection rate (%)"},
                 title="MediaPipe detection rate per class")
    fig.update_yaxes(range=[0, 101])
    fig.update_coloraxes(showscale=False)
    fig.update_xaxes(type="category")
    return _style(fig)


def gauge(value: float, title: str) -> go.Figure:
    fig = go.Figure(go.Indicator(mode="gauge+number", value=value * 100, number=dict(suffix="%", font=dict(color=PURPLE_DARK)),
                                 gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=PURPLE),
                                            bgcolor=LILAC, borderwidth=0)))
    fig.update_layout(title_text=title)
    return _style(fig, 300)


def intensity_box(df: pd.DataFrame) -> go.Figure:
    order = sorted(df["label"].unique(), key=lambda v: int(v) if str(v).isdigit() else 10**6)
    fig = px.box(df, x="label", y="mean_intensity", category_orders={"label": order}, points="outliers",
                 labels={"label": "Gesture class", "mean_intensity": "Mean pixel intensity (0-255)"},
                 title="Pixel intensity per class (sample of up to 30 images per class)")
    fig.update_traces(marker_color=PURPLE, line_color=PURPLE_DARK, fillcolor="rgba(124,92,191,0.25)")
    fig.update_xaxes(type="category")
    return _style(fig)


def per_class_metric(df: pd.DataFrame, metric: str = "f1_score", threshold: float = 0.0, label: str = "F1-score") -> go.Figure:
    d = df.copy()
    d["class"] = d["class"].astype(str)
    colors = [ROSE if v < threshold else PURPLE for v in d[metric]]
    fig = go.Figure(go.Bar(
        x=d["class"], y=d[metric], marker_color=colors,
        customdata=d[["precision", "recall", "f1_score", "support"]].values,
        hovertemplate="Class %{x}<br>Precision %{customdata[0]:.3f}<br>Recall %{customdata[1]:.3f}"
                      "<br>F1 %{customdata[2]:.3f}<br>Support %{customdata[3]}<extra></extra>"))
    if threshold:
        fig.add_hline(y=threshold, line_dash="dash", line_color=ROSE, annotation_text=f"threshold {threshold:.2f}")
    fig.update_yaxes(range=[max(0.0, float(d[metric].min()) - 0.05), 1.005], title=label)
    fig.update_xaxes(type="category", title="Gesture class")
    fig.update_layout(title=f"{label} per class")
    return _style(fig)


def class_confusions(row: list, classes: list[str], true_label: str) -> go.Figure:
    colors = [PURPLE if str(c) == str(true_label) else ROSE for c in classes]
    fig = go.Figure(go.Bar(x=[f"Class {c}" for c in classes], y=row, marker_color=colors,
                           hovertemplate="%{x}<br>%{y} test images<extra></extra>"))
    fig.update_layout(title=f"Predictions for test images of class {true_label}", yaxis_title="Images")
    fig.update_xaxes(type="category")
    return _style(fig, 320)
