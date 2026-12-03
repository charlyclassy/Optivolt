import streamlit as st
import os
import sys
import platform
from datetime import datetime
import pandas as pd
import json
import hashlib
import numpy as np
import plotly.graph_objects as go
import re
from html import escape as _html_escape
from pathlib import Path
from datetime import datetime, timedelta
from io import BytesIO
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow import keras
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle



# Global accessibility safeguards: keep text legible on navy panels and controls.
st.markdown("""<style>
/* Dark card titles and body copy must not inherit the light-page ink colour. */
.ov-depot-navy, .ov-depot-navy :is(h1,h2,h3,h4,h5,h6,p,span,strong,small,div),
.ov-result-card, .ov-result-card :is(h1,h2,h3,h4,h5,h6,p,span,strong,small,div),
.optivolt-info-card, .optivolt-info-card :is(h1,h2,h3,h4,h5,h6,p,span,strong,small,div) {
  color:#F7FAFF !important; -webkit-text-fill-color:#F7FAFF !important;
}
/* All buttons remain legible, including disabled model-version actions. */
section[data-testid="stMain"] [data-testid="stButton"] button:disabled,
section[data-testid="stMain"] [data-testid="stDownloadButton"] button:disabled {
  background:#E2E8F0 !important; color:#243449 !important;
  -webkit-text-fill-color:#243449 !important; opacity:1 !important;
  border:1px solid #8295AA !important;
}
section[data-testid="stMain"] [data-testid="stButton"] button:disabled *,
section[data-testid="stMain"] [data-testid="stDownloadButton"] button:disabled * {
  color:#243449 !important; -webkit-text-fill-color:#243449 !important;
}
/* Avoid low-contrast secondary descriptions and table headers on light surfaces. */
section[data-testid="stMain"] [data-testid="stCaptionContainer"] p {
  color:#334155 !important; -webkit-text-fill-color:#334155 !important;
}
</style>""", unsafe_allow_html=True)

def _depot_workspace_navy_style():
    """Scoped cards: preserve the sidebar, navigation, and other pages."""
    st.markdown("""<style>
    section[data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"]:has(> div [data-testid="stMetric"]),
    section[data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"]:has(> div [data-testid="stDataFrame"]) {
        border-radius:16px;
    }
    .ov-depot-navy {background:linear-gradient(120deg,#102449,#1c4674);
        border:1px solid #345d89;border-radius:16px;padding:20px 24px;margin:12px 0 20px;
        box-shadow:0 6px 22px rgba(12,34,69,.13);}
    .ov-depot-navy, .ov-depot-navy * {color:#fff!important;-webkit-text-fill-color:#fff!important;}
    .ov-depot-navy .ov-muted {color:#d6e7f6!important;-webkit-text-fill-color:#d6e7f6!important;}
    .ov-depot-navy h3 {margin:0 0 8px;font-size:20px;}
    .ov-result-card {background:#102B50;border:1px solid #3B6085;border-radius:15px;
        padding:18px 21px;margin:12px 0 18px;color:#F4F8FF!important;}
    .ov-result-title {font-weight:800;font-size:1.1rem;color:#FFFFFF!important;margin-bottom:9px;}
    .ov-result-body,.ov-result-advice {color:#E4EFFA!important;line-height:1.6;font-size:1rem;}
    .ov-result-advice {margin-top:12px;border-top:1px solid #496786;padding-top:10px;}
    section[data-testid="stMain"] [data-testid="stButton"] button:disabled {
        background:#D9E3ED!important;color:#334155!important;border:1px solid #8295AA!important;
        opacity:1!important;-webkit-text-fill-color:#334155!important;}
    section[data-testid="stMain"] [data-testid="stButton"] button:disabled * {
        color:#334155!important;-webkit-text-fill-color:#334155!important;}
    section[data-testid="stMain"] [data-testid="stDataFrame"] {border:1px solid #8298B2;border-radius:12px;}
    </style>""", unsafe_allow_html=True)


def _optivolt_result_card(title, message, advice=None, level="info"):
    """Accessible, escaped operational interpretation, not a model score."""
    palette = {"info": "#22B8C5", "warning": "#F2B84B", "critical": "#F28B82"}
    accent = palette.get(level, palette["info"])
    parts = [f'<div class="ov-result-card" style="border-left:5px solid {accent}">',
             f'<div class="ov-result-title">{_html_escape(str(title))}</div>',
             f'<div class="ov-result-body">{_html_escape(str(message))}</div>']
    if advice:
        parts.append(f'<div class="ov-result-advice"><strong>Recommended action:</strong> {_html_escape(str(advice))}</div>')
    parts.append('</div>')
    st.markdown(''.join(parts), unsafe_allow_html=True)


def _four_model_advanced_settings(prefix):
    """Optional, validated overrides; unchanged defaults when not enabled."""
    defaults = {"batch_size": 64, "learning_rate": 0.001, "lstm_units": 24,
                "lstm_layers": 1, "dropout": 0.0, "patience": 4,
                "optimizer": "Adam", "seed": 42, "rf_trees": 100,
                "rf_min_leaf": 2, "xgb_rounds": 160, "xgb_depth": 4,
                "xgb_learning_rate": 0.05}
    with st.expander("⚙️ Advanced training settings (optional)", expanded=False):
        st.caption("Recommended defaults apply unless you enable overrides. Changes affect the next training run only; saved experiments remain unchanged.")
        enabled = st.checkbox("Override recommended training settings", value=False, key=f"{prefix}_override")
        if not enabled:
            st.info("Defaults: batch size 64, learning rate 0.001, 24 LSTM units, 1 layer, no dropout, patience 4, Adam, seed 42; Random Forest 100 trees; XGBoost 160 rounds.")
            return None
        st.markdown("**LSTM settings**")
        left, right = st.columns(2)
        with left:
            batch = st.selectbox("Batch size", [16, 32, 64, 128, 256], index=2, key=f"{prefix}_batch")
            rate = st.selectbox("Learning rate", [0.0001, 0.0005, 0.001, 0.005], index=2, key=f"{prefix}_rate")
            units = st.selectbox("LSTM units per layer", [16, 24, 32, 48, 64, 128], index=1, key=f"{prefix}_units")
            layers = st.selectbox("LSTM layers", [1, 2, 3], key=f"{prefix}_layers")
        with right:
            dropout = st.slider("Dropout", 0.0, 0.5, 0.0, 0.05, key=f"{prefix}_dropout")
            patience = st.number_input("Early stopping patience (epochs)", 1, 30, 4, key=f"{prefix}_patience")
            optimizer = st.selectbox("Optimizer", ["Adam", "RMSprop"], key=f"{prefix}_optimizer")
            seed = st.number_input("Random seed", 0, 2147483647, 42, key=f"{prefix}_seed")
        st.markdown("**Other model settings**")
        left, right = st.columns(2)
        with left:
            trees = st.number_input("Random Forest trees", 10, 1000, 100, 10, key=f"{prefix}_trees")
            leaf = st.number_input("Random Forest minimum leaf size", 1, 30, 2, key=f"{prefix}_leaf")
        with right:
            rounds = st.number_input("XGBoost boosting rounds", 10, 1000, 160, 10, key=f"{prefix}_rounds")
            depth = st.number_input("XGBoost maximum depth", 1, 12, 4, key=f"{prefix}_depth")
            xrate = st.selectbox("XGBoost learning rate", [0.01, 0.03, 0.05, 0.1], index=2, key=f"{prefix}_xrate")
        st.caption("The 96-reading lookback is fixed for compatibility with saved model inference. Epoch count is configurable above. The baseline has no trainable parameters.")
        return {"batch_size": batch, "learning_rate": rate, "lstm_units": units,
                "lstm_layers": layers, "dropout": dropout, "patience": patience,
                "optimizer": optimizer, "seed": seed, "rf_trees": trees,
                "rf_min_leaf": leaf, "xgb_rounds": rounds, "xgb_depth": depth,
                "xgb_learning_rate": xrate}


def _comparison_evidence_cards(metrics, selected_metrics):
    """Readable evidence cards, computed only from the saved held-out scores."""
    directions = {"MAE (kW)": False, "RMSE (kW)": False, "R²": True,
                  "Breach recall (%)": True, "False alarm ratio (%)": False,
                  "Breach precision (%)": True, "F1-score (%)": True,
                  "Balanced accuracy (%)": True, "Specificity (%)": True,
                  "Mean bias error (kW)": None}
    explanations = {
        "MAE (kW)": "Average absolute demand error; lower is better.",
        "RMSE (kW)": "Penalises large demand errors; lower is better.",
        "R²": "Explained variation in demand; higher is better.",
        "Breach recall (%)": "Share of actual capacity breaches detected; higher is better.",
        "False alarm ratio (%)": "Share of predicted breaches that were false; lower is better.",
        "Breach precision (%)": "Share of predicted breaches that really occurred; higher is better.",
        "F1-score (%)": "Balances breach precision and recall; higher is better.",
        "Balanced accuracy (%)": "Average of breach sensitivity and specificity; higher is better.",
        "Specificity (%)": "Share of non-breach readings correctly recognised; higher is better.",
        "Mean bias error (kW)": "Systematic over- or underprediction; closer to zero is better."
    }
    score = {str(name): 0 for name in metrics['Model'].astype(str)}
    winners = {}
    for column, higher in directions.items():
        if column not in metrics:
            continue
        values = pd.to_numeric(metrics[column], errors='coerce')
        if higher is None:
            values = values.abs()
        valid = values.dropna()
        if valid.empty:
            winners[column] = ([], None)
            continue
        best = valid.max() if higher else valid.min()
        # Tolerate floating point ties; do not create winners by rounding the scores.
        names = metrics.loc[valid.index[np.isclose(valid.to_numpy(dtype=float), float(best), rtol=1e-9, atol=1e-12)], 'Model'].astype(str).tolist()
        winners[column] = (names, float(best))
        if len(names) == 1:
            score[names[0]] += 1
    overall = sorted(score.items(), key=lambda item: item[1], reverse=True)
    leaders = [name for name, points in overall if points == overall[0][1]] if overall else []
    if len(leaders) == 1 and overall[0][1] > 0:
        _optivolt_result_card('Overall comparison leader · ' + leaders[0],
            f"Leads {overall[0][1]} of the available criteria outright. This is a count of metric wins, not a validated composite safety score. Check error and breach detection separately.",
            'Review the full held-out metrics and missed breaches before activating any model.')
    else:
        _optivolt_result_card('Overall result · no unique leader',
            'The available criteria do not identify a single outright winner. Some measures may be tied or undefined.',
            'Compare error, breach detection and training time separately.')
    available = [column for column in selected_metrics if column in directions and column in metrics.columns]
    for start in range(0, len(available), 2):
        cols = st.columns(2)
        for container, column in zip(cols, available[start:start+2]):
            names, best = winners.get(column, ([], None))
            with container:
                if not names:
                    _optivolt_result_card(column + ' · not measurable',
                        explanations[column] + ' No valid score is available in this held-out experiment.',
                        'Check whether the test set contains actual capacity breaches and predicted breach alerts.')
                else:
                    label = ' and '.join(names) + (' (tie)' if len(names) > 1 else '')
                    _optivolt_result_card(column + ' · ' + label,
                        f"Best recorded value: {best:.4f}. {explanations[column]}")


def _comparison_plot_explanation(predictions, metrics, capacity_kw):
    actual = pd.to_numeric(predictions['actual_kw'], errors='coerce').to_numpy(dtype=float)
    n_breach = int(np.sum(actual >= capacity_kw))
    _optivolt_result_card('How to read the demand chart',
        'The dark-blue line is measured demand. Other lines are predictions from the four models. '
        'The closer a model follows actual demand at each date and time, the smaller its error. '
        'The dashed threshold is the depot planning capacity, not necessarily a contracted connection limit.')
    if n_breach == 0:
        _optivolt_result_card('Capacity-breach evidence is unavailable',
            f'None of the {len(actual):,} held-out readings exceeds the {capacity_kw:g} kW planning threshold. '
            'Breach recall and related detection scores cannot be reliably compared without actual breaches.',
            'Use a longer representative real-data test period containing genuine breaches; do not fabricate breach events.', 'warning')
    else:
        _optivolt_result_card('Capacity-breach evidence',
            f'{n_breach:,} of {len(actual):,} held-out readings meet or exceed the {capacity_kw:g} kW planning threshold. '
            'Compare breach recall with false alarms: fewer missed breaches can come at the cost of more false alerts.',
            'Inspect missed breach windows before operational use.')
    mae = pd.to_numeric(metrics.set_index('Model')['MAE (kW)'], errors='coerce').dropna()
    if not mae.empty:
        best = mae.idxmin()
        _optivolt_result_card('What the prediction errors mean',
            f'{best} has the lowest full-test MAE ({mae.min():.4f} kW). The error chart shows when individual '
            'predictions deviate from measured demand; zero error is ideal. A low average does not guarantee correct peak timing.',
            'Inspect large error spikes and confirm peak detection before using forecasts for capacity decisions.')


def _four_model_training_diagnostics(metrics, history=None, archived_lstm_image=None):
    """Compare real training evidence without inventing unavailable learning curves."""
    st.markdown("#### Four-model training and validation diagnostics")
    st.caption("Training loss is not directly comparable between different algorithms. "
               "The held-out error chart below uses the same evaluation scope for every model.")
    labels = ["Previous-day baseline", "Random Forest", "XGBoost", "LSTM"]
    model_names = metrics["Model"].astype(str).tolist()
    def match(name):
        for candidate in model_names:
            if candidate == name or (name == "Previous-day baseline" and "Previous-day" in candidate):
                return candidate
        return None
    history_df = history if isinstance(history, pd.DataFrame) else pd.DataFrame()
    tabs = st.tabs(labels)
    for tab, name in zip(tabs, labels):
        with tab:
            actual_name = match(name)
            if name == "Previous-day baseline":
                st.markdown("**No model fitting required.** This method repeats demand from the same time on the previous day; no training or validation loss curve exists.")
            elif name == "Random Forest":
                st.markdown("**Tree-based training.** Standard Random Forest does not train over epochs, so an epoch-by-epoch loss curve would be misleading. Its held-out accuracy and training duration are shown below.")
            elif name == "XGBoost":
                xgb_cols = {"boosting_round", "training_loss", "validation_loss"}
                if xgb_cols.issubset(history_df.columns) and "model" in history_df.columns:
                    xgb_hist = history_df.loc[history_df["model"].astype(str).str.lower() == "xgboost"]
                    if not xgb_hist.empty:
                        fig = go.Figure()
                        for col, label, color in (("training_loss", "Training loss", "#155EAA"), ("validation_loss", "Validation loss", "#D97706")):
                            fig.add_scatter(x=xgb_hist["boosting_round"], y=xgb_hist[col], mode="lines", name=label, line=dict(color=color, width=3))
                        fig.update_layout(xaxis_title="Boosting round", yaxis_title="Recorded loss", height=340, font=dict(color="#172033"), paper_bgcolor="white", plot_bgcolor="white")
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.info("XGBoost training history was not saved for this experiment. Record evaluation metrics at each boosting round in future training runs to show this curve.")
                else:
                    st.info("XGBoost boosting-round loss history is not available in the saved results. No curve has been fabricated.")
            else:
                lstm_hist = history_df
                if "model" in lstm_hist.columns:
                    lstm_hist = lstm_hist.loc[lstm_hist["model"].astype(str).str.lower() == "lstm"]
                if {"epoch", "training_loss", "validation_loss"}.issubset(lstm_hist.columns) and not lstm_hist.empty:
                    fig = go.Figure()
                    for col, label, color in (("training_loss", "Training loss", "#155EAA"), ("validation_loss", "Validation loss", "#D97706")):
                        fig.add_scatter(x=lstm_hist["epoch"], y=lstm_hist[col], mode="lines+markers", name=label, line=dict(color=color, width=3))
                    best_idx = pd.to_numeric(lstm_hist["validation_loss"], errors="coerce").idxmin()
                    best_epoch = lstm_hist.loc[best_idx, "epoch"]
                    fig.add_vline(x=best_epoch, line_dash="dash", line_color="#0F766E")
                    fig.update_layout(xaxis_title="Epoch", yaxis_title="Scaled mean squared error", height=380, font=dict(color="#172033"), paper_bgcolor="white", plot_bgcolor="white")
                    st.plotly_chart(fig, use_container_width=True)
                    st.caption(f"Best recorded validation epoch: {best_epoch}. The validation curve helps assess convergence and overfitting; it does not replace held-out testing.")
                elif archived_lstm_image is not None and Path(archived_lstm_image).exists():
                    st.image(str(archived_lstm_image), use_container_width=True)
                    st.caption("Archived LSTM training/validation history, not a new training run.")
                else:
                    st.info("No LSTM training history was saved for this experiment.")
            if actual_name:
                row = metrics.loc[metrics["Model"].astype(str) == actual_name].iloc[0]
                fields = []
                for col in ("MAE (kW)", "RMSE (kW)", "MAE_kW", "RMSE_kW", "Training duration (s)", "Training time (s)", "Training_Time_Seconds"):
                    if col in row.index and pd.notna(row[col]):
                        fields.append(f"{col}: {float(row[col]):.3f}")
                if fields:
                    st.caption(" · ".join(fields))
    st.markdown("**Comparable held-out prediction error across all four approaches**")
    mae_col = next((c for c in ("MAE (kW)", "MAE_kW") if c in metrics.columns), None)
    rmse_col = next((c for c in ("RMSE (kW)", "RMSE_kW") if c in metrics.columns), None)
    if mae_col and rmse_col:
        comparison = metrics.loc[metrics["Model"].astype(str).map(lambda v: v in labels or "Previous-day" in v), ["Model", mae_col, rmse_col]].copy()
        comparison[mae_col] = pd.to_numeric(comparison[mae_col], errors="coerce")
        comparison[rmse_col] = pd.to_numeric(comparison[rmse_col], errors="coerce")
        fig = go.Figure()
        for col, label, color in ((mae_col, "MAE", "#155EAA"), (rmse_col, "RMSE", "#D97706")):
            fig.add_bar(x=comparison["Model"], y=comparison[col], name=label, marker_color=color,
                        text=comparison[col].map(lambda x: f"{x:.3f}" if pd.notna(x) else ""), textposition="outside")
        fig.update_layout(barmode="group", yaxis_title="Held-out error (kW) · lower is better", height=390,
                          font=dict(color="#172033"), paper_bgcolor="white", plot_bgcolor="white",
                          legend=dict(orientation="h", y=1.12), margin=dict(t=65, b=75))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Unlike training loss, held-out MAE and RMSE are directly comparable when all four models use the same targets.")


def _model_version_id(depot_name: str, metadata: dict) -> str:
    """Deterministic traceability ID derived from depot and model metadata."""
    seed = "|".join([
        str(depot_name),
        str(metadata.get("model_type", "LSTM")),
        str(metadata.get("training_date", "")),
        str(metadata.get("train_period", "")),
        str(metadata.get("validation_period", "")),
    ])
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:8].upper()
    slug = re.sub(r"[^A-Za-z0-9]+", "-", str(depot_name)).strip("-").upper()
    return f"LSTM-{slug}-{digest}"


def _consecutive_index_runs(indices):
    """Return inclusive consecutive-index runs as (start_index, end_index)."""
    values = np.asarray(indices, dtype=int)
    if values.size == 0:
        return []
    runs = []
    start = prev = int(values[0])
    for value in values[1:]:
        value = int(value)
        if value == prev + 1:
            prev = value
            continue
        runs.append((start, prev))
        start = prev = value
    runs.append((start, prev))
    return runs


def _format_duration(minutes: int) -> str:
    minutes = int(max(0, minutes))
    if minutes == 0:
        return "0 minutes"
    hours, mins = divmod(minutes, 60)
    if hours and mins:
        return f"{hours} h {mins} min"
    if hours:
        return f"{hours} h"
    return f"{mins} min"


def _operational_recommendation(
    predicted_peak_kw: float,
    warning_kw: float,
    planning_kw: float,
    first_breach_time=None,
    first_breach_end=None,
) -> str:
    """Decision-support wording only; no automatic control action is implied."""
    if predicted_peak_kw >= planning_kw:
        excess = max(0.0, predicted_peak_kw - planning_kw)
        window = ""
        if first_breach_time is not None and first_breach_end is not None:
            window = (
                f" during the forecast breach window "
                f"({pd.Timestamp(first_breach_time):%d %b %H:%M}–"
                f"{pd.Timestamp(first_breach_end):%H:%M})"
            )
        return (
            f"Review whether flexible charging can be staggered or shifted{window}. "
            f"The forecast peak is {excess:.1f} kW above the grid capacity threshold. "
            "Any charging adjustment should be confirmed against operational requirements."
        )
    if predicted_peak_kw >= warning_kw:
        margin = max(0.0, planning_kw - predicted_peak_kw)
        return (
            "Review the charging schedule for avoidable coincidence during the forecast peak. "
            f"The forecast remains {margin:.1f} kW below the grid capacity threshold, "
            "so early load staggering may preserve additional headroom."
        )
    headroom = max(0.0, planning_kw - predicted_peak_kw)
    return (
        f"No capacity intervention is indicated by the current forecast. "
        f"Forecast headroom to the grid capacity threshold is approximately {headroom:.1f} kW. "
        "Continue routine monitoring."
    )


def _build_operational_pdf(report_rows, title: str) -> bytes:
    """Create a concise traceable PDF report in memory."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=16 * mm,
        leftMargin=16 * mm,
        topMargin=15 * mm,
        bottomMargin=15 * mm,
        title=title,
        author="Optivolt Solutions Limited",
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "OptivoltTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=18,
        leading=22,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=10,
    )
    sub_style = ParagraphStyle(
        "OptivoltSub",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#475569"),
        alignment=TA_CENTER,
        spaceAfter=10,
    )
    body_style = ParagraphStyle(
        "OptivoltBody",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#0F172A"),
    )

    story = [
        Paragraph("Optivolt EV Depot Intelligence Portal", title_style),
        Paragraph(title, styles["Heading2"]),
        Paragraph(
            "Forecast status is based on the historical project dataset and does not represent live grid telemetry.",
            sub_style,
        ),
        Spacer(1, 4),
    ]

    table_data = [
        [Paragraph("<b>Report Field</b>", body_style), Paragraph("<b>Value</b>", body_style)]
    ]
    for field, value in report_rows:
        table_data.append([
            Paragraph(str(field), body_style),
            Paragraph(str(value).replace("&", "&amp;"), body_style),
        ])

    table = Table(table_data, colWidths=[62 * mm, 112 * mm], repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F2A43")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F8FAFC")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [
            colors.HexColor("#F8FAFC"), colors.HexColor("#EFF6FF")
        ]),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(table)
    story.append(Spacer(1, 8))
    story.append(Paragraph(
        "Grid Capacity Threshold is an application planning value and is not presented as a verified contracted grid connection limit.",
        body_style,
    ))
    doc.build(story)
    return buffer.getvalue()




st.markdown("""
<style>
.optivolt-info-card-grid {display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:12px 0 18px}
.optivolt-info-card {background:linear-gradient(160deg,#102B50,#1B4269);border:1px solid #42688E;border-top:3px solid #42CED1;border-radius:14px;padding:16px;min-width:0;box-shadow:0 2px 7px rgba(15,42,67,.035)}
.optivolt-info-card-label {font-size:.79rem;font-weight:700;letter-spacing:.035em;text-transform:uppercase;color:#D6E7F6;line-height:1.45;margin-bottom:8px}
.optivolt-info-card-value {font-size:1.55rem;font-weight:750;color:#FFFFFF;line-height:1.15;overflow-wrap:anywhere}
.optivolt-info-table-wrap {background:linear-gradient(145deg,#F5FAFF,#EAF3FB);border:1px solid #D2E2F0;padding:8px;border-radius:14px;overflow-x:auto;margin:8px 0 14px}
.optivolt-info-table {width:100%;border-collapse:separate;border-spacing:0;border-radius:9px;overflow:hidden;font-size:.94rem}
.optivolt-info-table th {background:#E2EDF7;text-align:left;color:#334155;padding:12px 14px;font-weight:700;border-bottom:1px solid #CDDDEB}
.optivolt-info-table td {padding:11px 14px;border-bottom:1px solid #DFE9F3;color:#243247;overflow-wrap:anywhere}
.optivolt-info-table td:first-child {font-weight:600;color:#334155}
.optivolt-info-table tbody tr:nth-child(odd) {background:#FFFFFF}
.optivolt-info-table tbody tr:nth-child(even) {background:#F3F8FD}
.optivolt-info-table tbody tr:last-child td {border-bottom:0}
@media(max-width:950px){.optivolt-info-card-grid{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:540px){.optivolt-info-card-grid{grid-template-columns:1fr}.optivolt-info-card-value{font-size:1.35rem}}
</style>
""",unsafe_allow_html=True)


st.markdown("""
<style>
/* Keep full model-performance metric names visible on summary cards */
div[data-testid="stMetricLabel"] p {
    font-size: 0.82rem !important;
    line-height: 1.15 !important;
    white-space: normal !important;
}
</style>
""", unsafe_allow_html=True)

# ===================================================================== #
# REAL UK POWER NETWORKS OPTIMISE PRIME DATA                             #
# ===================================================================== #
REAL_DEPOTS = [
    "Bexleyheath", "Dartford", "Islington", "Mount Pleasant",
    "Orpington", "Premier Park", "Whitechapel", "Camden", "Victoria",
]

# These are default PLANNING thresholds derived from the training-period
# demand profile. They are not claimed to be contracted grid connection limits.
DEPOT_CAPACITY_KW = {
    "Bexleyheath": 17.0,
    "Dartford": 45.0,
    "Islington": 13.0,
    "Mount Pleasant": 260.0,
    "Orpington": 14.0,
    "Premier Park": 70.0,
    "Whitechapel": 55.0,
    "Camden": 21.0,
    "Victoria": 29.0,
}
WARNING_ALPHA = 0.80
SAMPLING_MINUTES = 15

# Fixed chronological project periods for the real Optimise Prime data.
DATA_START = pd.Timestamp("2021-07-08 00:00:00")
TRAIN_END = pd.Timestamp("2022-04-01")
VALID_END = pd.Timestamp("2022-05-10")
TEST_END = pd.Timestamp("2022-07-26")
STEPS_PER_HOUR = 60 // SAMPLING_MINUTES
STEPS_PER_DAY = 24 * STEPS_PER_HOUR
STEPS_PER_WEEK = 7 * STEPS_PER_DAY

# Selected final model configuration
LSTM_LOOKBACK = STEPS_PER_DAY  # 96 x 15-minute intervals = 24 hours
LSTM_EPOCHS = 40
LSTM_BATCH_SIZE = 256
MODEL_SEED = 42

np.random.seed(MODEL_SEED)
tf.keras.utils.set_random_seed(MODEL_SEED)
try:
    tf.config.experimental.enable_op_determinism()
except Exception:
    pass

FINAL_METRICS_FILE = Path("model_comparison_metrics.csv")
FINAL_SELECTION_FILE = Path("model_selection_decision.csv")
FINAL_PREDICTIONS_FILE = Path("heldout_predictions_all_models.csv")
FINAL_FUTURE_FILE = Path("lstm_24h_recursive_forecast.csv")
MODEL_DIR = Path("models")

# The app supports either one combined processed file or the nine
# individual real depot CSVs placed at the repository root.
BUNDLED_DATA_CANDIDATES = [
    Path("data/processed/depot_demand.csv"),
    Path("UKPN_OptimisePrime_9_Depots_Processed.csv"),
]

INDIVIDUAL_DEPOT_FILES = {
    "Bexleyheath": Path("UKPN_OptimisePrime_Bexleyheath.csv"),
    "Camden": Path("UKPN_OptimisePrime_Camden.csv"),
    "Dartford": Path("UKPN_OptimisePrime_Dartford.csv"),
    "Islington": Path("UKPN_OptimisePrime_Islington.csv"),
    "Mount Pleasant": Path("UKPN_OptimisePrime_Mount_Pleasant.csv"),
    "Orpington": Path("UKPN_OptimisePrime_Orpington.csv"),
    "Premier Park": Path("UKPN_OptimisePrime_Premier_Park.csv"),
    "Victoria": Path("UKPN_OptimisePrime_Victoria.csv"),
    "Whitechapel": Path("UKPN_OptimisePrime_Whitechapel.csv"),
}


@st.cache_data(show_spinner=False)
def load_real_depot_data(depot_name: str) -> pd.DataFrame:
    """Load one genuine Optimise Prime depot."""
    # Prefer a combined dataset if one exists.
    for path in BUNDLED_DATA_CANDIDATES:
        if path.exists():
            raw = pd.read_csv(path, parse_dates=["timestamp"], dtype={"depot_id": str})
            required = {"timestamp", "depot_id", "demand_kw"}
            missing = required.difference(raw.columns)
            if missing:
                raise ValueError(f"Real depot file is missing columns: {sorted(missing)}")

            df = raw.loc[
                raw["depot_id"].astype(str) == depot_name,
                ["timestamp", "demand_kw"],
            ].copy()
            if not df.empty:
                df = df.rename(columns={"timestamp": "Timestamp", "demand_kw": "Demand_kW"})
                return df.sort_values("Timestamp").reset_index(drop=True)

    # Otherwise load the matching individual depot CSV from repo root.
    path = INDIVIDUAL_DEPOT_FILES.get(depot_name)
    if path is None:
        raise ValueError(f"Unknown depot: {depot_name}")
    if not path.exists():
        raise FileNotFoundError(
            f"Real data file for {depot_name} was not found. Expected: {path}"
        )

    raw = pd.read_csv(path, parse_dates=["timestamp"], dtype={"depot_id": str})
    required = {"timestamp", "demand_kw"}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")

    df = raw[["timestamp", "demand_kw"]].copy()
    df = df.rename(columns={"timestamp": "Timestamp", "demand_kw": "Demand_kW"})
    return df.sort_values("Timestamp").reset_index(drop=True)


def _standardise_input(data_df: pd.DataFrame) -> pd.DataFrame:
    df = data_df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    if "Timestamp" not in df.columns or "Demand_kW" not in df.columns:
        time_candidates = [c for c in df.columns if "time" in c.lower() or "date" in c.lower()]
        demand_candidates = [c for c in df.columns if "demand" in c.lower() or "load" in c.lower() or "kw" in c.lower()]
        if not time_candidates or not demand_candidates:
            raise ValueError("The data needs a timestamp column and a demand/load kW column.")
        df = df[[time_candidates[0], demand_candidates[0]]].rename(
            columns={time_candidates[0]: "Timestamp", demand_candidates[0]: "Demand_kW"}
        )

    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    df["Demand_kW"] = pd.to_numeric(df["Demand_kW"], errors="coerce")
    df = df.dropna(subset=["Timestamp", "Demand_kW"])
    df = df.groupby("Timestamp", as_index=False)["Demand_kW"].mean().sort_values("Timestamp")
    df["Demand_kW"] = df["Demand_kW"].clip(lower=0)

    # Harmonise uploaded data to the real model's 15-minute grid.
    df = df.set_index("Timestamp").resample(f"{SAMPLING_MINUTES}min").mean()
    df["Demand_kW"] = df["Demand_kW"].interpolate(limit=4, limit_direction="forward").ffill()
    df = df.dropna(subset=["Demand_kW"])
    return df




@st.cache_data(show_spinner=False, max_entries=8)
def _cached_parse_uploaded_telemetry(content: bytes, filename: str) -> pd.DataFrame:
    """Parse unchanged uploaded files once, even when Streamlit widgets rerun."""
    import io
    if filename.lower().endswith(".csv"):
        return pd.read_csv(io.BytesIO(content))
    return pd.read_excel(io.BytesIO(content))


@st.cache_data(show_spinner=False, max_entries=8)
def _cached_validate_uploaded_telemetry(raw_df: pd.DataFrame, min_history_days: int):
    """Reuse cleaning and quality assessment until file/minimum history changes."""
    return validate_uploaded_telemetry(raw_df)

def validate_uploaded_telemetry(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Validate and standardise an uploaded depot telemetry file.

    Required logical fields:
      - timestamp/date/time
      - demand/load/kW

    The returned dataframe is harmonised to the model's 15-minute grid.
    """
    if raw_df is None or raw_df.empty:
        raise ValueError("The uploaded file is empty.")

    original = raw_df.copy()
    original.columns = [str(c).strip() for c in original.columns]

    time_candidates = [
        c for c in original.columns
        if c == "Timestamp" or "time" in c.lower() or "date" in c.lower()
    ]
    demand_candidates = [
        c for c in original.columns
        if c == "Demand_kW"
        or "demand" in c.lower()
        or "load" in c.lower()
        or "kw" in c.lower()
    ]

    if not time_candidates:
        raise ValueError(
            "No timestamp/date/time column was detected. "
            "Add a timestamp column and upload the file again."
        )
    if not demand_candidates:
        raise ValueError(
            "No demand/load kW column was detected. "
            "Add a demand or load kW column and upload the file again."
        )

    raw_rows = len(original)
    time_col = time_candidates[0]
    demand_col = demand_candidates[0]

    work = original[[time_col, demand_col]].rename(
        columns={time_col: "Timestamp", demand_col: "Demand_kW"}
    )
    work["Timestamp"] = pd.to_datetime(work["Timestamp"], errors="coerce")
    work["Demand_kW"] = pd.to_numeric(work["Demand_kW"], errors="coerce")

    missing_timestamps = int(work["Timestamp"].isna().sum())
    missing_demand_values = int(work["Demand_kW"].isna().sum())
    invalid_rows = int(work[["Timestamp", "Demand_kW"]].isna().any(axis=1).sum())
    negative_values = int((work["Demand_kW"] < 0).fillna(False).sum())

    valid_timestamp_series = work["Timestamp"].dropna().sort_values()
    duplicate_timestamps = int(valid_timestamp_series.duplicated().sum())
    if len(valid_timestamp_series) >= 3:
        sampling_deltas = valid_timestamp_series.diff().dropna()
        sampling_consistency_pct = float(
            100.0 * (sampling_deltas == pd.Timedelta(minutes=15)).mean()
        )
    else:
        sampling_consistency_pct = 0.0

    standardised = _standardise_input(original)

    if standardised.empty:
        raise ValueError("No usable demand observations remain after validation.")

    coverage_days = (
        standardised.index.max() - standardised.index.min()
    ).total_seconds() / 86400.0

    # A one-week lag is used by the feature set. Require enough history for
    # feature construction plus meaningful chronological train/validation/test splits.
    minimum_days = int(st.session_state.get("min_upload_history_days", 28))
    if coverage_days < minimum_days:
        raise ValueError(
            f"At least {minimum_days} days of telemetry are required. "
            f"The uploaded file covers approximately {coverage_days:.1f} days."
        )

    report = {
        "timestamp_column": time_col,
        "demand_column": demand_col,
        "raw_rows": raw_rows,
        "missing_timestamps": missing_timestamps,
        "missing_demand_values": missing_demand_values,
        "duplicate_timestamps": duplicate_timestamps,
        "sampling_consistency_pct": sampling_consistency_pct,
        "invalid_rows_removed": invalid_rows,
        "negative_values_clipped": negative_values,
        "standardised_rows": len(standardised),
        "start": standardised.index.min(),
        "end": standardised.index.max(),
        "coverage_days": coverage_days,
        "sampling_interval": "15 minutes",
    }
    return standardised, report


def derive_uploaded_planning_threshold(standardised_df: pd.DataFrame) -> float:
    """
    Derive a default grid capacity for a newly uploaded depot from the
    development portion only: 75th percentile of daily peak demand.
    """
    n = len(standardised_df)
    development_end = max(1, int(n * 0.85))
    development = standardised_df.iloc[:development_end]["Demand_kW"]
    daily_peaks = development.resample("1D").max().dropna()
    if daily_peaks.empty:
        return float(max(1.0, development.quantile(0.75)))
    return float(max(1.0, daily_peaks.quantile(0.75)))

def _build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Causal time-series features: every demand feature uses past observations only."""
    feat = df.copy()
    hour_decimal = feat.index.hour + feat.index.minute / 60.0
    feat["hour_sin"] = np.sin(2 * np.pi * hour_decimal / 24.0)
    feat["hour_cos"] = np.cos(2 * np.pi * hour_decimal / 24.0)
    feat["day_of_week"] = feat.index.dayofweek
    feat["weekend_flag"] = (feat.index.dayofweek >= 5).astype(int)
    feat["month"] = feat.index.month

    feat["Lag_1"] = feat["Demand_kW"].shift(1)
    feat["Lag_4"] = feat["Demand_kW"].shift(STEPS_PER_HOUR)
    feat["Lag_96"] = feat["Demand_kW"].shift(STEPS_PER_DAY)
    feat["Lag_672"] = feat["Demand_kW"].shift(STEPS_PER_WEEK)
    past = feat["Demand_kW"].shift(1)
    feat["Rolling_mean_4"] = past.rolling(STEPS_PER_HOUR).mean()
    feat["Rolling_mean_24"] = past.rolling(6 * STEPS_PER_HOUR).mean()
    feat["Rolling_mean_96"] = past.rolling(STEPS_PER_DAY).mean()
    feat["Rolling_std_96"] = past.rolling(STEPS_PER_DAY).std()

    features = [
        "hour_sin", "hour_cos", "day_of_week", "weekend_flag", "month",
        "Lag_1", "Lag_4", "Lag_96", "Lag_672",
        "Rolling_mean_4", "Rolling_mean_24", "Rolling_mean_96", "Rolling_std_96",
    ]
    return feat.dropna(subset=features + ["Demand_kW"]), features


def _make_lstm_sequences(scaled_values, index, target_times):
    """Build 96-step LSTM inputs ending immediately before each target timestamp."""
    positions = pd.Series(np.arange(len(index)), index=index)
    X, times = [], []
    for ts in pd.DatetimeIndex(target_times):
        if ts not in positions.index:
            continue
        pos = int(positions.loc[ts])
        if pos < LSTM_LOOKBACK:
            continue
        X.append(scaled_values[pos - LSTM_LOOKBACK:pos])
        times.append(ts)
    if not X:
        raise ValueError("No valid LSTM sequences could be constructed from this dataset.")
    return np.asarray(X, dtype=np.float32).reshape(-1, LSTM_LOOKBACK, 1), pd.DatetimeIndex(times)


def _new_lstm_model(learning_rate: float = 0.001):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(MODEL_SEED)
    model = keras.Sequential([
        keras.layers.Input(shape=(LSTM_LOOKBACK, 1)),
        keras.layers.LSTM(
            48,
            activation="tanh",
            recurrent_activation="sigmoid",
            kernel_initializer=keras.initializers.GlorotUniform(seed=MODEL_SEED),
            recurrent_initializer=keras.initializers.Orthogonal(seed=MODEL_SEED),
        ),
        keras.layers.Dense(
            24,
            activation="relu",
            kernel_initializer=keras.initializers.HeUniform(seed=MODEL_SEED),
        ),
        keras.layers.Dense(1),
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=float(learning_rate)), loss="mse")
    return model


def _recursive_forecast(model, history: pd.Series, scaler_bundle: dict, horizon_hours: int):
    """Fast, genuine autoregressive LSTM inference without Keras predict() setup per step.

    Inference values are unchanged in meaning: each 15-minute prediction feeds the
    next input. Model weights and fitted StandardScaler statistics are not modified.
    """
    x_scaler = scaler_bundle["x_scaler"]
    y_scaler = scaler_bundle["y_scaler"]
    x_mean, x_scale = float(x_scaler.mean_[0]), max(float(x_scaler.scale_[0]), 1e-12)
    y_mean, y_scale = float(y_scaler.mean_[0]), float(y_scaler.scale_[0])
    window = np.asarray(history.sort_index().iloc[-LSTM_LOOKBACK:], dtype=np.float32)
    if window.size != LSTM_LOOKBACK:
        raise ValueError("At least 96 observed intervals are needed for LSTM forecasting")
    steps = int(horizon_hours * STEPS_PER_HOUR)
    start = history.index.max() + pd.Timedelta(minutes=SAMPLING_MINUTES)
    future_times = pd.date_range(start=start, periods=steps, freq=f"{SAMPLING_MINUTES}min")
    preds = np.empty(steps, dtype=np.float64)
    # The compiled TensorFlow graph is attached to the cached model. Building a
    # fresh tf.function for each horizon previously retraced the network and
    # slowed down repeated 24 -> 48 -> 72 hour selections on Streamlit Cloud.
    predict_interval = getattr(model, "_optivolt_compiled_step", None)
    if predict_interval is None:
        @tf.function(input_signature=[tf.TensorSpec((1, LSTM_LOOKBACK, 1), tf.float32)])
        def predict_interval(x):
            return model(x, training=False)
        model._optivolt_compiled_step = predict_interval

    for i in range(steps):
        scaled = ((window - x_mean) / x_scale).reshape(1, LSTM_LOOKBACK, 1)
        prediction = predict_interval(tf.convert_to_tensor(scaled, dtype=tf.float32))
        pred = max(0.0, float(prediction.numpy().reshape(-1)[0]) * y_scale + y_mean)
        preds[i] = pred
        window[:-1] = window[1:]
        window[-1] = pred
    return pd.DatetimeIndex(future_times), preds


def _forecast_with_60_day_context(model, history: pd.Series, scaler_bundle: dict,
                                  horizon_hours: int, target_start=None):
    """Long-range hybrid: saved 96-step LSTM plus 60-day weekday/time profile.

    The existing LSTM is NOT silently represented as a retrained 5,760-input
    network. First 72h use its original autoregressive output. Later values
    transition to the median observed demand for matching weekdays and slots.
    """
    hours = int(horizon_hours)
    if hours <= 72:
        return _recursive_forecast(model, history, scaler_bundle, hours)
    ordered = history.sort_index().dropna()
    if not isinstance(ordered.index, pd.DatetimeIndex):
        raise ValueError("Historical demand must have a datetime index")
    if ordered.empty:
        raise ValueError("Historical demand is empty")
    end = ordered.index.max()
    start = end - pd.Timedelta(days=60) + pd.Timedelta(minutes=15)
    grid = pd.date_range(start, end, freq="15min")
    recent = ordered.reindex(grid)
    # A long forecast needs real, regularly spaced historical coverage.
    if len(grid) != 5760 or recent.notna().sum() < 0.95 * 5760:
        raise ValueError("A 7–30 day forecast requires 60 days of 15-minute readings (at least 95% complete).")
    recent = recent.interpolate(limit_direction="both").clip(lower=0)
    if target_start is None:
        target_start = end + pd.Timedelta(minutes=15)
    target_start = pd.Timestamp(target_start)
    steps = hours * STEPS_PER_HOUR
    times = pd.date_range(target_start, periods=steps, freq="15min")
    # Observed weekday and quarter-hour seasonality from the previous 60 days.
    slots = recent.index.weekday * 96 + recent.index.hour * 4 + recent.index.minute // 15
    profile = pd.DataFrame({"slot": slots, "value": recent.to_numpy()}).groupby("slot")["value"].median()
    global_median = float(recent.median())
    target_slots = times.weekday * 96 + times.hour * 4 + times.minute // 15
    seasonal = profile.reindex(target_slots).fillna(global_median).to_numpy(dtype=float)
    # Compute at most 72h recursively to prevent a 2,880-step feedback loop.
    seed = pd.Series(recent.iloc[-96:].to_numpy(),
                     index=pd.date_range(end=target_start - pd.Timedelta(minutes=15), periods=96, freq="15min"))
    _, first = _recursive_forecast(model, seed, scaler_bundle, 72)
    values = seasonal.copy()
    values[:len(first)] = first
    # Smooth transition from the LSTM to the 60-day historical profile.
    transition = min(96, steps - len(first))
    if transition:
        offset = float(first[-1] - seasonal[len(first)-1])
        values[len(first):len(first)+transition] += offset * np.linspace(1, 0, transition)
    return pd.DatetimeIndex(times), np.maximum(values, 0.0)


def _saved_lstm_artifact_signature(depot_name):
    """Fingerprint source artifacts; return None when either is unavailable."""
    slug = _model_slug(depot_name)
    artifacts = (MODEL_DIR / f"{slug}.keras", MODEL_DIR / f"{slug}_scalers.npz")
    digest = hashlib.sha256()
    for path in artifacts:
        try:
            info = path.stat()
        except OSError:
            return None  # Removed or inaccessible source: invalidate without crashing the page.
        digest.update(path.name.encode("utf-8"))
        digest.update(str(info.st_size).encode("ascii"))
        digest.update(str(info.st_mtime_ns).encode("ascii"))
    return digest.hexdigest()


def _evaluate_transfer_lstm(model, scalers, observations, capacity_kw, max_targets=384):
    """Evaluate borrowed weights on target-depot readings, without fitting or mixing depots.

    Use the most recent contiguous, valid one-step windows, up to max_targets.
    This is a transfer diagnostic, not an independently trained depot model.
    """
    series = observations.sort_index().dropna()
    series = series[~series.index.duplicated(keep="last")]
    values = series.to_numpy(dtype=float)
    dates = series.index
    step_ns = pd.Timedelta(minutes=SAMPLING_MINUTES).value
    valid_ends = []
    for end in range(LSTM_LOOKBACK, len(series)):
        if np.all(np.diff(dates[end-LSTM_LOOKBACK:end+1].asi8) == step_ns):
            valid_ends.append(end)
    valid_ends = valid_ends[-max_targets:]
    if len(valid_ends) < 2:
        raise ValueError("At least two valid 96-reading windows with subsequent observed targets are required.")
    x = np.asarray([values[end-LSTM_LOOKBACK:end] for end in valid_ends], dtype=np.float32)
    actual = values[valid_ends]
    xsc, ysc = scalers["x_scaler"], scalers["y_scaler"]
    scaled = xsc.transform(x.reshape(-1, 1)).reshape(-1, LSTM_LOOKBACK, 1)
    predicted_scaled = model(tf.convert_to_tensor(scaled, dtype=tf.float32), training=False)
    predicted = np.maximum(0.0, ysc.inverse_transform(
        np.asarray(predicted_scaled).reshape(-1, 1)).reshape(-1))
    baseline = values[np.asarray(valid_ends) - 1]
    actual_breach, predicted_breach = actual >= capacity_kw, predicted >= capacity_kw
    tp = int(np.sum(actual_breach & predicted_breach))
    fn = int(np.sum(actual_breach & ~predicted_breach))
    fp = int(np.sum(~actual_breach & predicted_breach))
    return {
        "targets": len(valid_ends),
        "MAE (kW)": float(mean_absolute_error(actual, predicted)),
        "RMSE (kW)": float(np.sqrt(mean_squared_error(actual, predicted))),
        "Persistence MAE (kW)": float(mean_absolute_error(actual, baseline)),
        "Breach recall (%)": 100 * tp / (tp + fn) if tp + fn else None,
        "False alarm ratio (%)": 100 * fp / (tp + fp) if tp + fp else None,
        "actual_breaches": int(actual_breach.sum()),
        "timestamps": dates[valid_ends],
        "actual": actual,
        "predicted": predicted,
    }


def _compute_metrics(y_true, y_pred, capacity_kw: float):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = round(float(mean_absolute_error(y_true, y_pred)), 2)
    rmse = round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 2)
    actual_breach = y_true >= capacity_kw
    pred_breach = y_pred >= capacity_kw
    tp = int(np.sum(actual_breach & pred_breach))
    fp = int(np.sum((~actual_breach) & pred_breach))
    fn = int(np.sum(actual_breach & (~pred_breach)))
    recall = f"{100 * tp / (tp + fn):.2f}%" if (tp + fn) else "N/A"
    far = f"{100 * fp / (tp + fp):.2f}%" if (tp + fp) else "N/A"
    return mae, rmse, recall, far


def _load_final_bexleyheath_evidence(horizon_hours: int):
    """Use the final comparison CSV outputs so normal Bexleyheath navigation is immediate."""
    if not (FINAL_METRICS_FILE.exists() and FINAL_PREDICTIONS_FILE.exists() and FINAL_FUTURE_FILE.exists()):
        return None
    try:
        metrics = pd.read_csv(FINAL_METRICS_FILE)
        preds = pd.read_csv(FINAL_PREDICTIONS_FILE, parse_dates=["timestamp"])
        future = pd.read_csv(FINAL_FUTURE_FILE, parse_dates=["timestamp"])
        lstm_row = metrics.loc[metrics["Model"] == "LSTM"].iloc[0]
        base_row = metrics.loc[metrics["Model"] == "Previous-day same-time"].iloc[0]
        raw = _standardise_input(load_real_depot_data("Bexleyheath"))
        steps = min(len(future), int(horizon_hours * STEPS_PER_HOUR))
        future = future.head(steps)
        meta = {
            "model_type": "LSTM Depot Demand Forecast Model",
            "training_date": "Final comparison run",
            "dataset_source": "UK Power Networks / Optimise Prime WS2 depot trial",
            "split_strategy": "Fixed Optimise Prime project periods",
            "selected_depot": "Bexleyheath",
            "total_rows": len(raw),
            "sampling_interval": "15 minutes",
            "target_variable": "Demand_kW",
            "features_used": ["Previous 96 demand intervals (24-hour LSTM sequence)"],
        "training_epochs_requested": training_epochs if "training_epochs" in locals() else LSTM_EPOCHS,
        "training_batch_size": training_batch_size if "training_batch_size" in locals() else LSTM_BATCH_SIZE,
        "early_stopping_patience": training_patience if "training_patience" in locals() else 5,
        "early_stopping_min_delta": training_min_delta if "training_min_delta" in locals() else 1e-5,
        "learning_rate": training_learning_rate if "training_learning_rate" in locals() else 0.001,
            "train_period": "2021-07-08 to 2022-03-31",
            "validation_period": "2022-04-01 to 2022-05-09",
            "final_fit_period": "Training with validation used for early stopping",
            "test_period": "2022-05-10 to 2022-07-25",
            "test_observations": int(len(preds)),
            "metric_scope": "LSTM and baseline metrics use the same held-out test rows",
            "forecast_horizon_hours": int(horizon_hours),
            "synthetic_data_used": False,
            "metrics_xgb": {
                "mae": round(float(lstm_row["MAE_kW"]), 2),
                "rmse": round(float(lstm_row["RMSE_kW"]), 2),
                "recall": f"{100*float(lstm_row['Breach_Recall']):.2f}%",
                "far": f"{100*float(lstm_row['False_Alarm_Ratio']):.2f}%",
            },
            "metrics_baseline": {
                "mae": round(float(base_row["MAE_kW"]), 2),
                "rmse": round(float(base_row["RMSE_kW"]), 2),
                "recall": f"{100*float(base_row['Breach_Recall']):.2f}%",
                "far": f"{100*float(base_row['False_Alarm_Ratio']):.2f}%",
            },
            "final_comparison_metrics": metrics.to_dict(orient="records"),
        }
        if FINAL_SELECTION_FILE.exists():
            meta["model_selection_decision"] = pd.read_csv(FINAL_SELECTION_FILE).to_dict(orient="records")
        return {
            "metadata": meta,
            "history": raw["Demand_kW"].copy(),
            "y_test": pd.Series(preds["actual_kw"].to_numpy(float), index=pd.DatetimeIndex(preds["timestamp"])),
            "xgb_preds": preds["lstm_kw"].to_numpy(float),  # legacy internal key retained for UI compatibility
            "baseline_preds": preds["baseline_kw"].to_numpy(float),
            "errors": preds["actual_kw"].to_numpy(float) - preds["lstm_kw"].to_numpy(float),
            "future_times": pd.DatetimeIndex(future["timestamp"]),
            "future_forecast": future["lstm_forecast_kw"].to_numpy(float),
            "model": None,
            "feature_cols": None,
        }
    except Exception:
        return None



def _model_slug(depot_name: str) -> str:
    return depot_name.lower().replace("&", "and").replace(" ", "_").replace("-", "_")


def _restore_standard_scaler(mean_value: float, scale_value: float) -> StandardScaler:
    scaler = StandardScaler()
    scaler.mean_ = np.asarray([float(mean_value)], dtype=float)
    scaler.scale_ = np.asarray([float(scale_value)], dtype=float)
    scaler.var_ = np.asarray([float(scale_value) ** 2], dtype=float)
    scaler.n_features_in_ = 1
    scaler.n_samples_seen_ = np.int64(1)
    return scaler


@st.cache_resource(show_spinner=False)
def _load_saved_builtin_model(depot_name: str, artifact_signature: str | None = None):
    """Load saved weights; an optional artifact signature refreshes cached transfer models.

    The signature is part of Streamlit's resource-cache key, so replacing model
    weights or scalers cannot leave a borrowed forecast using stale cached weights.
    """
    slug = _model_slug(depot_name)
    model_path = MODEL_DIR / f"{slug}.keras"
    scaler_path = MODEL_DIR / f"{slug}_scalers.npz"
    metadata_path = MODEL_DIR / f"{slug}_metadata.json"

    missing = [p.name for p in (model_path, scaler_path) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"LSTM model artifacts for {depot_name} are not available: {', '.join(missing)}. "
            "Run the supplied built-in model training workflow once, commit the generated "
            "models folder to GitHub, then reboot the app."
        )

    model = keras.models.load_model(model_path, compile=False)
    scalers = np.load(scaler_path)
    x_scaler = _restore_standard_scaler(
        float(scalers["x_mean"][0]), float(scalers["x_scale"][0])
    )
    y_scaler = _restore_standard_scaler(
        float(scalers["y_mean"][0]), float(scalers["y_scale"][0])
    )

    saved_metadata = {}
    if metadata_path.exists():
        try:
            saved_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except Exception:
            saved_metadata = {}

    return model, {"x_scaler": x_scaler, "y_scaler": y_scaler}, saved_metadata


def _load_pretrained_builtin_pipeline_uncached(
    depot_name: str,
    capacity_kw: float,
    horizon_hours: int,
):
    """Run inference/evaluation from a depot-specific LSTM model; never call fit()."""
    source_df = load_real_depot_data(depot_name)
    df = _standardise_input(source_df)

    train_times = df.index[(df.index >= DATA_START) & (df.index < TRAIN_END)]
    valid_times = df.index[(df.index >= TRAIN_END) & (df.index < VALID_END)]
    test_times = df.index[(df.index >= VALID_END) & (df.index < TEST_END)]
    if not len(train_times) or not len(valid_times) or not len(test_times):
        raise ValueError(
            f"{depot_name} does not contain the expected chronological project periods."
        )

    model, scaler_bundle, saved_metadata = _load_saved_builtin_model(depot_name)
    x_scaler = scaler_bundle["x_scaler"]
    y_scaler = scaler_bundle["y_scaler"]

    scaled_all = x_scaler.transform(df[["Demand_kW"]]).ravel()
    X_test, t_test = _make_lstm_sequences(scaled_all, df.index, test_times)
    y_test = df.loc[t_test, "Demand_kW"].astype(float)

    pred_scaled = model.predict(
        X_test, batch_size=LSTM_BATCH_SIZE, verbose=0
    ).reshape(-1, 1)
    lstm_preds = np.clip(
        y_scaler.inverse_transform(pred_scaled).ravel(), 0, None
    )

    baseline_preds = np.asarray(
        [
            float(df.loc[ts - pd.Timedelta(days=1), "Demand_kW"])
            if ts - pd.Timedelta(days=1) in df.index
            else np.nan
            for ts in t_test
        ],
        dtype=float,
    )
    valid_mask = np.isfinite(baseline_preds)
    t_test = t_test[valid_mask]
    y_test = pd.Series(y_test.to_numpy()[valid_mask], index=t_test)
    lstm_preds = lstm_preds[valid_mask]
    baseline_preds = baseline_preds[valid_mask]
    errors = y_test.to_numpy() - lstm_preds

    mae_lstm, rmse_lstm, recall_lstm, far_lstm = _compute_metrics(
        y_test, lstm_preds, capacity_kw
    )
    mae_base, rmse_base, recall_base, far_base = _compute_metrics(
        y_test, baseline_preds, capacity_kw
    )

    history_series = df["Demand_kW"].copy()
    # Model evaluation is independent of the requested forecast horizon.
    # Forecasting is carried out and cached separately only when needed.
    future_times = pd.DatetimeIndex([])
    future_forecast = np.empty(0, dtype=float)

    trained_at = saved_metadata.get("trained_at", "Model artifact")
    summary_metadata = {
        "model_type": "LSTM Depot Demand Forecast Model",
        "training_date": trained_at,
        "dataset_source": "UK Power Networks / Optimise Prime WS2 depot trial",
        "split_strategy": "Fixed Optimise Prime project periods",
        "selected_depot": depot_name,
        "total_rows": len(df),
        "sampling_interval": "15 minutes",
        "target_variable": "Demand_kW",
        "features_used": ["Previous 96 demand intervals (24-hour LSTM sequence)"],
        "train_period": f"{train_times[0]:%Y-%m-%d} to {train_times[-1]:%Y-%m-%d}",
        "validation_period": f"{valid_times[0]:%Y-%m-%d} to {valid_times[-1]:%Y-%m-%d}",
        "final_fit_period": "Training set with validation used for early stopping",
        "test_period": f"{t_test[0]:%Y-%m-%d} to {t_test[-1]:%Y-%m-%d}",
        "test_observations": int(len(t_test)),
        "metric_scope": "LSTM and baseline metrics use the same held-out test rows",
        "forecast_horizon_hours": horizon_hours,
        "synthetic_data_used": False,
        "metrics_xgb": {
            "mae": mae_lstm,
            "rmse": rmse_lstm,
            "recall": recall_lstm,
            "far": far_lstm,
        },
        "metrics_baseline": {
            "mae": mae_base,
            "rmse": rmse_base,
            "recall": recall_base,
            "far": far_base,
        },
    }

    return {
        "metadata": summary_metadata,
        "history": history_series,
        "y_test": y_test,
        "xgb_preds": lstm_preds,
        "baseline_preds": baseline_preds,
        "errors": errors,
        "future_times": future_times,
        "future_forecast": future_forecast,
        "model": model,
        "feature_cols": scaler_bundle,
    }


def _execute_production_ml_pipeline_core(
    depot_name: str,
    capacity_kw: float,
    horizon_hours: int,
    uploaded_df=None,
    _progress_callback=None,
):
    """Train/evaluate the selected LSTM on real depot demand; no synthetic demand is created."""
    def report_progress(percent: int, message: str):
        if _progress_callback is not None:
            _progress_callback(int(percent), message)

    report_progress(5, "Loading depot telemetry")
    source_df = uploaded_df.copy() if uploaded_df is not None else load_real_depot_data(depot_name)
    report_progress(12, "Standardising timestamps and demand to the 15-minute model grid")
    df = _standardise_input(source_df)
    is_uploaded = uploaded_df is not None

    report_progress(25, "Creating chronological training, validation and held-out test periods")
    if is_uploaded:
        available = df.index[LSTM_LOOKBACK:]
        n = len(available)
        train_end_idx = int(n * 0.70)
        valid_end_idx = int(n * 0.85)
        train_times = available[:train_end_idx]
        valid_times = available[train_end_idx:valid_end_idx]
        test_times = available[valid_end_idx:]
        split_strategy = "Relative chronological split: 70% train / 15% validation / 15% held-out test"
    else:
        train_times = df.index[(df.index >= DATA_START) & (df.index < TRAIN_END)]
        valid_times = df.index[(df.index >= TRAIN_END) & (df.index < VALID_END)]
        test_times = df.index[(df.index >= VALID_END) & (df.index < TEST_END)]
        split_strategy = "Fixed Optimise Prime project periods"

    if not len(train_times) or not len(valid_times) or not len(test_times):
        raise ValueError("The dataset does not contain enough chronological observations for the LSTM split.")

    development_end = pd.DatetimeIndex(valid_times).max()
    development = df.loc[df.index <= development_end, ["Demand_kW"]]
    x_scaler = StandardScaler().fit(development[["Demand_kW"]])
    y_scaler = StandardScaler().fit(development[["Demand_kW"]])
    scaled_all = x_scaler.transform(df[["Demand_kW"]]).ravel()

    X_train, t_train = _make_lstm_sequences(scaled_all, df.index, train_times)
    X_valid, t_valid = _make_lstm_sequences(scaled_all, df.index, valid_times)
    X_test, t_test = _make_lstm_sequences(scaled_all, df.index, test_times)
    y_train = y_scaler.transform(df.loc[t_train, ["Demand_kW"]]).ravel().astype(np.float32)
    y_valid = y_scaler.transform(df.loc[t_valid, ["Demand_kW"]]).ravel().astype(np.float32)
    y_test = df.loc[t_test, "Demand_kW"].astype(float)

    report_progress(40, "Training LSTM with early stopping")

    if is_uploaded:
        training_epochs = int(st.session_state.get("retrain_epochs", LSTM_EPOCHS))
        training_batch_size = int(st.session_state.get("retrain_batch_size", LSTM_BATCH_SIZE))
        training_patience = int(st.session_state.get("retrain_patience", 5))
        training_min_delta = float(st.session_state.get("retrain_min_delta", 1e-5))
        training_learning_rate = float(st.session_state.get("retrain_learning_rate", 0.001))
    else:
        training_epochs = LSTM_EPOCHS
        training_batch_size = LSTM_BATCH_SIZE
        training_patience = 5
        training_min_delta = 1e-5
        training_learning_rate = 0.001

    model = _new_lstm_model(learning_rate=training_learning_rate)
    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=training_patience,
        min_delta=training_min_delta,
        restore_best_weights=True,
    )
    class _StreamlitEpochProgress(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            # Report within 40–75%; 76% is reserved for inference/evaluation.
            fraction = (epoch + 1) / max(1, training_epochs)
            pct = min(75, 40 + round(35 * fraction))
            loss = logs.get("loss")
            val_loss = logs.get("val_loss")
            details = f"Epoch {epoch + 1}/{training_epochs}"
            if loss is not None:
                details += f" · train loss {loss:.4f}"
            if val_loss is not None:
                details += f" · validation loss {val_loss:.4f}"
            report_progress(pct, details)

    model.fit(
        X_train, y_train,
        validation_data=(X_valid, y_valid),
        epochs=training_epochs,
        batch_size=training_batch_size,
        shuffle=False,
        verbose=0,
        callbacks=[early_stop, _StreamlitEpochProgress()],
    )

    report_progress(76, "LSTM training complete — generating held-out predictions")
    pred_scaled = model.predict(
        X_test,
        batch_size=training_batch_size,
        verbose=0,
    ).reshape(-1, 1)
    lstm_preds = np.clip(y_scaler.inverse_transform(pred_scaled).ravel(), 0, None)
    baseline_preds = np.asarray([
        float(df.loc[ts - pd.Timedelta(days=1), "Demand_kW"])
        if ts - pd.Timedelta(days=1) in df.index else np.nan
        for ts in t_test
    ], dtype=float)
    valid_mask = np.isfinite(baseline_preds)
    t_test = t_test[valid_mask]
    y_test = pd.Series(y_test.to_numpy()[valid_mask], index=t_test)
    lstm_preds = lstm_preds[valid_mask]
    baseline_preds = baseline_preds[valid_mask]
    errors = y_test.to_numpy() - lstm_preds

    mae_lstm, rmse_lstm, recall_lstm, far_lstm = _compute_metrics(y_test, lstm_preds, capacity_kw)
    mae_base, rmse_base, recall_base, far_base = _compute_metrics(y_test, baseline_preds, capacity_kw)

    report_progress(90, f"Generating the {horizon_hours}-hour recursive LSTM demand forecast")
    history_series = df["Demand_kW"].copy()
    scaler_bundle = {"x_scaler": x_scaler, "y_scaler": y_scaler}
    future_times, future_forecast = _forecast_with_60_day_context(model, history_series, scaler_bundle, horizon_hours)
    report_progress(100, "LSTM retraining and evaluation completed")

    summary_metadata = {
        "model_type": "LSTM Depot Demand Forecast Model",
        "training_date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "dataset_source": ("Uploaded depot telemetry" if is_uploaded else "UK Power Networks / Optimise Prime WS2 depot trial"),
        "split_strategy": split_strategy,
        "selected_depot": depot_name,
        "total_rows": len(df),
        "sampling_interval": "15 minutes",
        "target_variable": "Demand_kW",
        "features_used": ["Previous 96 demand intervals (24-hour LSTM sequence)"],
        "train_period": f"{t_train[0]:%Y-%m-%d} to {t_train[-1]:%Y-%m-%d}",
        "validation_period": f"{t_valid[0]:%Y-%m-%d} to {t_valid[-1]:%Y-%m-%d}",
        "final_fit_period": "Training set with validation used for early stopping",
        "test_period": f"{t_test[0]:%Y-%m-%d} to {t_test[-1]:%Y-%m-%d}",
        "test_observations": int(len(t_test)),
        "metric_scope": "LSTM and baseline metrics use the same held-out test rows",
        "forecast_horizon_hours": horizon_hours,
        "synthetic_data_used": False,
        "metrics_xgb": {"mae": mae_lstm, "rmse": rmse_lstm, "recall": recall_lstm, "far": far_lstm},
        "metrics_baseline": {"mae": mae_base, "rmse": rmse_base, "recall": recall_base, "far": far_base},
    }

    return {
        "metadata": summary_metadata,
        "history": history_series,
        "y_test": y_test,
        "xgb_preds": lstm_preds,  # legacy internal key retained so original UI layout remains unchanged
        "baseline_preds": baseline_preds,
        "errors": errors,
        "future_times": future_times,
        "future_forecast": future_forecast,
        "model": model,
        "feature_cols": scaler_bundle,
    }



@st.cache_resource(show_spinner=False, max_entries=18)
def _cached_builtin_evaluation(depot_name: str, capacity_kw: float):
    """Load saved LSTM and evaluate observed windows once, independently of horizon."""
    return _load_pretrained_builtin_pipeline_uncached(depot_name, capacity_kw, 24)


@st.cache_data(show_spinner=False, max_entries=36)
def _cached_extended_builtin_forecast(depot_name: str, horizon_hours: int):
    """Cached, incremental autoregressive LSTM horizon; weights never change.

    For a 48- or 72-hour request, reuse the 24-hour portion from the cache
    and predict only the missing intervals. All predictions remain genuinely
    autoregressive and chronologically consecutive.
    """
    hours = int(horizon_hours)
    if hours < 1:
        raise ValueError("Forecast horizon must be at least one hour")
    model, scalers, _ = _load_saved_builtin_model(depot_name)
    base = _cached_builtin_evaluation(depot_name, float(DEPOT_CAPACITY_KW[depot_name]))
    history = base["history"]
    if hours <= 24:
        return _recursive_forecast(model, history, scalers, hours)
    if hours > 72:
        return _forecast_with_60_day_context(model, history, scalers, hours)

    # Incremental extension is useful if the user has already requested 24h;
    # otherwise a single rollout avoids splitting work and extra graph setup.
    # st.cache_data currently has no public cache-contains API, so compute 24h
    # as a reusable starting point once, then extend for longer horizons.
    prior_times, prior_forecast = _cached_extended_builtin_forecast(depot_name, 24)
    future_history = pd.concat([history, pd.Series(prior_forecast, index=prior_times)])
    more_times, more_forecast = _recursive_forecast(model, future_history, scalers, hours - 24)
    return prior_times.append(more_times), np.concatenate([prior_forecast, more_forecast])


def _load_pretrained_builtin_pipeline(depot_name: str, capacity_kw: float, horizon_hours: int):
    """Reuse cached one-step evaluation; calculate only requested horizon."""
    base = _cached_builtin_evaluation(depot_name, capacity_kw)
    result = dict(base)
    result["metadata"] = dict(base["metadata"])
    times, forecast = _cached_extended_builtin_forecast(depot_name, int(horizon_hours))
    result["future_times"] = times
    result["future_forecast"] = forecast
    result["metadata"]["forecast_horizon_hours"] = int(horizon_hours)
    return result

def execute_production_ml_pipeline(
    depot_name: str,
    capacity_kw: float,
    horizon_hours: int,
    uploaded_df=None,
):
    """
    Normal dashboard path.

    Built-in depots load depot-specific LSTM model artifacts and never train when
    the user changes navigation or selects a depot. Training remains an explicit
    action for uploaded data.
    """
    if uploaded_df is None and depot_name in REAL_DEPOTS:
        return _load_pretrained_builtin_pipeline(
            depot_name, capacity_kw, horizon_hours
        )

    return _execute_production_ml_pipeline_core(
        depot_name, capacity_kw, horizon_hours, uploaded_df, _progress_callback=None
    )


def _clear_cached_pipeline():
    """Legacy callbacks expect execute_production_ml_pipeline.clear()."""
    _cached_extended_builtin_forecast.clear()
    _cached_builtin_evaluation.clear()


execute_production_ml_pipeline.clear = _clear_cached_pipeline


def execute_production_ml_pipeline_with_progress(
    depot_name: str,
    capacity_kw: float,
    horizon_hours: int,
    uploaded_df,
    progress_callback,
):
    return _execute_production_ml_pipeline_core(
        depot_name, capacity_kw, horizon_hours, uploaded_df, _progress_callback=progress_callback
    )


def _ensure_project_lstm_for_unseen_eval(pipeline):
    """Return an already loaded model for unseen-data evaluation; never fit here."""
    if pipeline.get("model") is not None and pipeline.get("feature_cols") is not None:
        return pipeline["model"], pipeline["feature_cols"]

    active_depot = st.session_state.get("current_depot", "Bexleyheath")
    if active_depot not in REAL_DEPOTS:
        raise ValueError(f"No saved native LSTM for {active_depot}. Choose a compatible source model explicitly.")
    model, scaler_bundle, _ = _load_saved_builtin_model(active_depot)
    return model, scaler_bundle


def evaluate_existing_model_on_uploaded_data(
    current_model,
    expected_feature_cols,
    raw_uploaded_df: pd.DataFrame,
    capacity_kw: float,
) -> dict:
    """Evaluate the fitted LSTM on uploaded telemetry without fitting to the uploaded observations."""
    if current_model is None or not isinstance(expected_feature_cols, dict):
        raise ValueError("The existing LSTM must be prepared before unseen-data evaluation.")
    x_scaler = expected_feature_cols["x_scaler"]
    y_scaler = expected_feature_cols["y_scaler"]
    df = _standardise_input(raw_uploaded_df)
    scaled = x_scaler.transform(df[["Demand_kW"]]).ravel()
    target_times = df.index[LSTM_LOOKBACK:]
    X, times = _make_lstm_sequences(scaled, df.index, target_times)
    pred_scaled = current_model.predict(X, batch_size=LSTM_BATCH_SIZE, verbose=0).reshape(-1, 1)
    preds = np.clip(y_scaler.inverse_transform(pred_scaled).ravel(), 0, None)
    actual = df.loc[times, "Demand_kW"].to_numpy(float)
    baseline = np.asarray([
        float(df.loc[ts - pd.Timedelta(days=1), "Demand_kW"])
        if ts - pd.Timedelta(days=1) in df.index else np.nan
        for ts in times
    ], dtype=float)
    mask = np.isfinite(baseline)
    times = times[mask]
    actual, preds, baseline = actual[mask], preds[mask], baseline[mask]

    def metrics(y_true, y_pred):
        mae = float(mean_absolute_error(y_true, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        r2 = float(r2_score(y_true, y_pred))
        actual_breach = y_true >= capacity_kw
        pred_breach = y_pred >= capacity_kw
        tp = int(np.sum(actual_breach & pred_breach))
        fp = int(np.sum((~actual_breach) & pred_breach))
        fn = int(np.sum(actual_breach & (~pred_breach)))
        recall = (100.0 * tp / (tp + fn)) if (tp + fn) else None
        far = (100.0 * fp / (tp + fp)) if (tp + fp) else None
        return {"mae": mae, "rmse": rmse, "r2": r2, "recall": recall, "far": far, "tp": tp, "fp": fp, "fn": fn}

    return {
        "start": times.min(), "end": times.max(), "rows": len(times),
        "timestamps": times.to_numpy(), "actual": actual, "predictions": preds,
        "baseline": baseline, "xgb_metrics": metrics(actual, preds),
        "baseline_metrics": metrics(actual, baseline),
    }


def regression_metrics_for_comparison(y_true, y_pred) -> dict:
    """Metrics used for before-vs-after retraining comparison on identical rows."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


# ===================================================================== #
# PERSISTED UPLOADED-DEPOT REGISTRY                                     #
# ===================================================================== #
# Tenant-scoped Optivolt uploaded telemetry. The platform owner uses a separate scope.
_active_user = st.session_state.get("user") or {}
_scope = re.sub(r"[^0-9A-Za-z_-]", "_", str(_active_user.get("org_id", "unknown")))
APP_STATE_DIR = Path(os.environ.get("OPTIVOLT_STATE_DIR", ".app_state")) / "organisations" / _scope
UPLOADED_DEPOTS_DIR = APP_STATE_DIR / "uploaded_depots"
UPLOADED_DEPOTS_REGISTRY_FILE = APP_STATE_DIR / "uploaded_depots_registry.json"


def _safe_uploaded_depot_id(depot_name: str) -> str:
    """Stable filesystem-safe identifier for an uploaded depot."""
    return hashlib.sha256(depot_name.strip().lower().encode("utf-8")).hexdigest()[:16]


def load_uploaded_depots_registry() -> dict:
    """
    Load metadata for all persisted uploaded depots.
    Built-in Optimise Prime depots are never stored in this registry.
    """
    if not UPLOADED_DEPOTS_REGISTRY_FILE.exists():
        return {}

    try:
        registry = json.loads(
            UPLOADED_DEPOTS_REGISTRY_FILE.read_text(encoding="utf-8")
        )
        if not isinstance(registry, dict):
            return {}

        valid = {}
        for depot_name, meta in registry.items():
            if (
                isinstance(meta, dict)
                and depot_name not in REAL_DEPOTS
                and meta.get("data_file")
                and Path(meta["data_file"]).exists()
            ):
                valid[depot_name] = meta
        return valid
    except Exception:
        return {}


def _write_uploaded_depots_registry(registry: dict):
    APP_STATE_DIR.mkdir(parents=True, exist_ok=True)
    UPLOADED_DEPOTS_DIR.mkdir(parents=True, exist_ok=True)
    UPLOADED_DEPOTS_REGISTRY_FILE.write_text(
        json.dumps(registry, indent=2),
        encoding="utf-8",
    )


def save_uploaded_depot_state(
    depot_name: str,
    capacity_kw: float,
    raw_df: pd.DataFrame,
    filename: str,
    upload_id: str,
):
    """
    Add or update one uploaded depot without affecting any other uploaded depot.
    """
    clean_name = depot_name.strip()
    if not clean_name:
        raise ValueError("Uploaded depot name cannot be blank.")
    if clean_name in REAL_DEPOTS:
        raise ValueError(
            f"{clean_name} is a protected built-in Optimise Prime depot name. "
            "Choose a different name for uploaded telemetry."
        )

    APP_STATE_DIR.mkdir(parents=True, exist_ok=True)
    UPLOADED_DEPOTS_DIR.mkdir(parents=True, exist_ok=True)

    registry = load_uploaded_depots_registry()
    depot_id = _safe_uploaded_depot_id(clean_name)
    data_path = UPLOADED_DEPOTS_DIR / f"{depot_id}.csv"
    raw_df.to_csv(data_path, index=False)

    registry[clean_name] = {
        "depot_name": clean_name,
        "capacity_kw": float(capacity_kw),
        "warning_kw": round(WARNING_ALPHA * float(capacity_kw), 1),
        "filename": filename,
        "upload_id": upload_id,
        "data_file": str(data_path),
    }
    _write_uploaded_depots_registry(registry)
    return registry


def load_uploaded_depot_dataframe(depot_name: str, registry: dict | None = None):
    """Load telemetry for one uploaded depot from the persistent registry."""
    registry = registry if registry is not None else load_uploaded_depots_registry()
    meta = registry.get(depot_name)
    if not meta:
        return None

    data_path = Path(meta.get("data_file", ""))
    if not data_path.exists():
        return None

    try:
        df = pd.read_csv(data_path)
        return None if df.empty else df
    except Exception:
        return None


def remove_persisted_uploaded_depot(depot_name: str) -> dict:
    """
    Remove exactly one uploaded depot. Built-in depots cannot be removed here.
    Returns the updated registry.
    """
    if depot_name in REAL_DEPOTS:
        raise ValueError("Built-in Optimise Prime depots cannot be removed.")

    registry = load_uploaded_depots_registry()
    meta = registry.pop(depot_name, None)

    if meta:
        try:
            data_path = Path(meta.get("data_file", ""))
            if data_path.exists():
                data_path.unlink()
        except Exception:
            pass

    _write_uploaded_depots_registry(registry)
    return registry


def find_uploaded_depot_by_upload_id(upload_id: str, registry: dict | None = None):
    registry = registry if registry is not None else load_uploaded_depots_registry()
    for depot_name, meta in registry.items():
        if meta.get("upload_id") == upload_id:
            return depot_name, meta
    return None, None


_persisted_uploaded_depots = load_uploaded_depots_registry()


def _optivolt_plotly_chart(fig, *args, **kwargs):
    """Display Plotly figures using the administrator-selected chart height."""
    try:
        preferred_height = int(st.session_state.get("preferred_chart_height", 450))
        fig.update_layout(height=preferred_height)
    except Exception:
        pass
    # Apply consistent high-contrast labels across all legacy Plotly screens.
    # This affects presentation only; no traces, thresholds or metrics are recalculated.
    fig.update_layout(font=dict(color="#14213D", size=14),
                      legend=dict(font=dict(color="#14213D", size=14)),
                      hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#64748B", font=dict(color="#102449", size=14)))
    fig.update_xaxes(tickfont=dict(color="#1E293B", size=13),
                     title_font=dict(color="#14213D", size=14))
    fig.update_yaxes(tickfont=dict(color="#1E293B", size=13),
                     title_font=dict(color="#14213D", size=14))
    for annotation in fig.layout.annotations or []:
        annotation.font = dict(color="#14213D", size=13)
    return st.plotly_chart(fig, *args, **kwargs)



def _optivolt_styled_table(frame: pd.DataFrame):
    """Read-only blue-grey information table; escape source values for HTML safety."""
    headers = "".join(f"<th>{_html_escape(str(c))}</th>" for c in frame.columns)
    rows = "".join(
        "<tr>" + "".join(f"<td>{_html_escape(str(v))}</td>" for v in values) + "</tr>"
        for values in frame.itertuples(index=False, name=None)
    )
    st.markdown(
        f"""<div class="optivolt-info-table-wrap"><table class="optivolt-info-table">
        <thead><tr>{headers}</tr></thead><tbody>{rows}</tbody></table></div>""",
        unsafe_allow_html=True,
    )


def _optivolt_info_cards(items):
    """Concise responsive KPI cards for read-only operational summaries."""
    cards = "".join(
        '<div class="optivolt-info-card">'
        f'<div class="optivolt-info-card-label">{_html_escape(str(label))}</div>'
        f'<div class="optivolt-info-card-value">{_html_escape(str(value))}</div>'
        '</div>' for label, value in items
    )
    st.markdown(f'<div class="optivolt-info-card-grid">{cards}</div>', unsafe_allow_html=True)


def _format_admin_value(value):
    if isinstance(value, float):
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return str(value)


def _record_admin_changes(section, changes):
    """Append human-readable Settings/Admin changes to the session audit trail."""
    if not changes:
        return

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    active_depot = st.session_state.get("current_depot", "Not available")

    log = list(st.session_state.get("admin_change_log", []))
    for setting_name, old_value, new_value in changes:
        if _format_admin_value(old_value) == _format_admin_value(new_value):
            continue
        log.append(
            {
                "Timestamp": timestamp,
                "Section": section,
                "Setting": setting_name,
                "Previous Value": _format_admin_value(old_value),
                "New Value": _format_admin_value(new_value),
                "Active Depot": active_depot,
            }
        )

    # Keep the latest 500 entries in the current application session.
    st.session_state["admin_change_log"] = log[-500:]


# ===================================================================== #
# SESSION STATE / UI                                                     #
# ===================================================================== #
if "authenticated" not in st.session_state: st.session_state["authenticated"] = False
if "current_depot" not in st.session_state: st.session_state["current_depot"] = "Bexleyheath"
if "org_name" not in st.session_state: st.session_state["org_name"] = "Optivolt Solutions Limited"
if "grid_limit" not in st.session_state: st.session_state["grid_limit"] = DEPOT_CAPACITY_KW.get(st.session_state["current_depot"], 17.0)
if "warn_threshold" not in st.session_state: st.session_state["warn_threshold"] = round(WARNING_ALPHA * st.session_state["grid_limit"], 1)
if "forecast_horizon" not in st.session_state: st.session_state["forecast_horizon"] = 24
if "forecast_horizon_sync_target" not in st.session_state:
    st.session_state["forecast_horizon_sync_target"] = None

# Apply a horizon change before any horizon widget is instantiated.
# Both the sidebar selectbox and Demand Forecast radio use this same source.
_horizon_options_global = [2, 4, 6, 12, 24, 48, 72, 168, 336, 720]
_horizon_target = st.session_state.get("forecast_horizon_sync_target")
if _horizon_target is None:
    _horizon_target = int(st.session_state.get("forecast_horizon", 24))
_horizon_target = int(_horizon_target)
if _horizon_target not in _horizon_options_global:
    _horizon_target = 24

st.session_state["forecast_horizon"] = _horizon_target
st.session_state["forecast_horizon_selector"] = _horizon_target
st.session_state["demand_forecast_horizon_compare"] = _horizon_target
st.session_state["forecast_horizon_sync_target"] = None


def _request_horizon_from_sidebar():
    target = int(st.session_state["forecast_horizon_selector"])
    st.session_state["forecast_horizon"] = target
    st.session_state["forecast_horizon_sync_target"] = target


def _request_horizon_from_forecast_page():
    target = int(st.session_state["demand_forecast_horizon_compare"])
    st.session_state["forecast_horizon"] = target
    st.session_state["forecast_horizon_sync_target"] = target
if "portal_title" not in st.session_state: st.session_state["portal_title"] = "Optivolt EV Depot Intelligence Portal"
if "depot_threshold_overrides" not in st.session_state:
    st.session_state["depot_threshold_overrides"] = {}
if "preferred_chart_height" not in st.session_state: st.session_state["preferred_chart_height"] = 450
if "display_density" not in st.session_state: st.session_state["display_density"] = "Compact"
if "display_theme" not in st.session_state: st.session_state["display_theme"] = "Optivolt Blue / Teal"
if "min_upload_history_days" not in st.session_state: st.session_state["min_upload_history_days"] = 28
if "retrain_epochs" not in st.session_state: st.session_state["retrain_epochs"] = LSTM_EPOCHS
if "retrain_batch_size" not in st.session_state: st.session_state["retrain_batch_size"] = LSTM_BATCH_SIZE
if "retrain_patience" not in st.session_state: st.session_state["retrain_patience"] = 5
if "retrain_min_delta" not in st.session_state: st.session_state["retrain_min_delta"] = 1e-5
if "retrain_learning_rate" not in st.session_state: st.session_state["retrain_learning_rate"] = 0.001

if "pending_admin_settings" not in st.session_state:
    st.session_state["pending_admin_settings"] = None
if "settings_flash_message" not in st.session_state:
    st.session_state["settings_flash_message"] = None
if "admin_change_log" not in st.session_state:
    st.session_state["admin_change_log"] = []

# Apply Settings/Admin changes BEFORE sidebar widgets are created.
# This prevents an older widget value from immediately overwriting a
# newly applied administrator setting on the next Streamlit rerun.
_pending_admin = st.session_state.get("pending_admin_settings")
if _pending_admin:
    for _key, _value in _pending_admin.items():
        st.session_state[_key] = _value

    # Keep the sidebar forecast selector synchronized with the administrator
    # forecast-horizon setting.
    if "forecast_horizon" in _pending_admin:
        _admin_horizon = int(_pending_admin["forecast_horizon"])
        st.session_state["forecast_horizon"] = _admin_horizon
        st.session_state["forecast_horizon_selector"] = _admin_horizon
        st.session_state["demand_forecast_horizon_compare"] = _admin_horizon
        st.session_state["forecast_horizon_sync_target"] = None

    # Remove stale Settings/Admin widget values so the controls are rebuilt
    # from the newly applied source-of-truth values.
    for _widget_key in [
        "admin_org_name",
        "admin_portal_title",
        "admin_capacity_kw",
        "admin_warning_percent",
        "admin_default_horizon",
        "admin_display_density",
        "admin_chart_height",
        "admin_display_theme",
        "admin_min_upload_days",
        "admin_retrain_epochs",
        "admin_retrain_batch",
        "admin_retrain_patience",
        "admin_retrain_lr",
        "admin_retrain_delta",
    ]:
        st.session_state.pop(_widget_key, None)

    st.session_state["pending_admin_settings"] = None

# Registry of ALL user-uploaded depots. Each depot is independently removable.
if "uploaded_depots_registry" not in st.session_state:
    st.session_state["uploaded_depots_registry"] = _persisted_uploaded_depots.copy()

# The following fields represent the currently active or currently processed upload.
if "uploaded_df" not in st.session_state: st.session_state["uploaded_df"] = None
if "upload_meta" not in st.session_state: st.session_state["upload_meta"] = None
if "uploaded_depot_name" not in st.session_state: st.session_state["uploaded_depot_name"] = None
if "uploaded_capacity_kw" not in st.session_state: st.session_state["uploaded_capacity_kw"] = None
if "last_activated_upload_id" not in st.session_state: st.session_state["last_activated_upload_id"] = None
if "upload_activation_notice" not in st.session_state: st.session_state["upload_activation_notice"] = None
if "last_evaluated_upload_key" not in st.session_state: st.session_state["last_evaluated_upload_key"] = None
if "uploaded_evaluation_summary" not in st.session_state: st.session_state["uploaded_evaluation_summary"] = None
if "trained_upload_id" not in st.session_state: st.session_state["trained_upload_id"] = None
if "trained_upload_filename" not in st.session_state: st.session_state["trained_upload_filename"] = None
if "active_uploaded_pipeline" not in st.session_state:
    st.session_state["active_uploaded_pipeline"] = None
if "active_uploaded_pipeline_depot" not in st.session_state:
    st.session_state["active_uploaded_pipeline_depot"] = None

if "retraining_completion_summary" not in st.session_state: st.session_state["retraining_completion_summary"] = None
if "data_source_status" not in st.session_state: st.session_state["data_source_status"] = "Real UKPN Optimise Prime bundled data"

st.markdown("""
<style>
 @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
 html, body, [data-testid="stAppViewContainer"] { font-family: 'Inter', sans-serif !important; background-color: #F8FAFC !important; color: #1E293B !important; }
 [data-testid="stSidebar"] { background-color: #0F172A !important; }
 [data-testid="stSidebar"] *, [data-testid="stSidebar"] label, [data-testid="stSidebar"] p { color: #E2E8F0 !important; }
 [data-testid="stMetricValue"] { font-size: 22px !important; font-weight: 600 !important; color: #0F172A !important; }
 [data-testid="stMetricLabel"] { font-size: 11px !important; font-weight: 500 !important; color: #64748B !important; text-transform: uppercase !important; letter-spacing: 0.5px !important; }
 [data-testid="stMetric"] { background-color: #FFFFFF !important; border: 1px solid #E2E8F0 !important; border-radius: 8px !important; padding: 10px 14px !important; box-shadow: 0 1px 2px 0 rgba(0, 0, 0, 0.05) !important; }
 .stButton>button { background-color: #2563EB !important; color: white !important; border-radius: 6px !important; font-weight: 500 !important; border: none !important; }
 .commercial-footer { position: fixed; bottom: 0; left: 0; width: 100%; background-color: #FFFFFF; border-top: 1px solid #E2E8F0; padding: 6px 20px; text-align: right; font-size: 11px; color: #64748B; z-index: 999; }
 .status-badge { padding: 4px 10px; border-radius: 4px; font-size: 12px; font-weight: 600; display: inline-block; }
 .badge-safe { background-color: #DCFCE7; color: #15803D; }
 .badge-warning { background-color: #FEF9C3; color: #A16207; }
 .badge-danger { background-color: #FEE2E2; color: #B91C1C; }
</style>
""", unsafe_allow_html=True)


st.markdown("""
<style>
/* ================================================================
   OPTIVOLT PREMIUM ENTERPRISE DASHBOARD — VISUAL OVERRIDES ONLY
   ================================================================ */
:root {
    --ov-navy:#071426;
    --ov-navy2:#0A1D33;
    --ov-blue:#2563EB;
    --ov-cyan:#06B6D4;
    --ov-teal:#14B8A6;
    --ov-slate:#0F172A;
    --ov-muted:#64748B;
    --ov-border:#DCE5EF;
    --ov-bg:#F4F7FB;
    --ov-white:#FFFFFF;
}

html, body, [data-testid="stAppViewContainer"] {
    font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif !important;
}
[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(circle at 86% 2%, rgba(6,182,212,.08), transparent 22rem),
        radial-gradient(circle at 27% 5%, rgba(37,99,235,.055), transparent 27rem),
        var(--ov-bg) !important;
}
[data-testid="stHeader"] {
    background: rgba(244,247,251,.86) !important;
    backdrop-filter: blur(12px);
    border-bottom: 1px solid rgba(220,229,239,.78);
}
.block-container {
    max-width: 1500px !important;
    padding-top: 2rem !important;
    padding-bottom: 4.2rem !important;
}
h1 {
    color: var(--ov-slate) !important;
    font-weight: 850 !important;
    font-size: clamp(2rem,3.1vw,3rem) !important;
    line-height: 1.05 !important;
    letter-spacing: -.035em !important;
}
h2, h3 {
    color: var(--ov-slate) !important;
    font-weight: 760 !important;
    letter-spacing: -.02em !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background:
        radial-gradient(circle at 15% 0%, rgba(20,184,166,.18), transparent 18rem),
        linear-gradient(180deg,#071426 0%,#0A1D33 55%,#0B213A 100%) !important;
    border-right: 1px solid rgba(148,163,184,.13) !important;
    box-shadow: 14px 0 40px rgba(15,23,42,.08);
}
[data-testid="stSidebar"] h3 { color:#F8FAFC !important; }
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span { color:#D8E4EF !important; }
[data-testid="stSidebar"] hr {
    border-color:rgba(148,163,184,.16) !important;
    margin:1.15rem 0 !important;
}
[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background:rgba(255,255,255,.075) !important;
    border:1px solid rgba(148,163,184,.24) !important;
    border-radius:12px !important;
    min-height:46px !important;
}
[data-testid="stSidebar"] [data-baseweb="select"] > div:hover {
    border-color:rgba(45,212,191,.58) !important;
    background:rgba(255,255,255,.105) !important;
}
[data-testid="stSidebar"] div[role="radiogroup"] { gap:.32rem !important; }
[data-testid="stSidebar"] div[role="radiogroup"] label {
    border:1px solid transparent !important;
    border-radius:11px !important;
    padding:.46rem .58rem !important;
    margin-bottom:.1rem !important;
    transition:all .18s ease !important;
}
[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background:rgba(255,255,255,.075) !important;
    border-color:rgba(148,163,184,.16) !important;
    transform:translateX(2px);
}
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background:linear-gradient(90deg,rgba(37,99,235,.27),rgba(20,184,166,.14)) !important;
    border-color:rgba(45,212,191,.36) !important;
    box-shadow:inset 3px 0 0 #2DD4BF,0 8px 20px rgba(2,6,23,.12);
}

/* Cards, metrics, bordered containers */
[data-testid="stMetric"],
[data-testid="stVerticalBlockBorderWrapper"] {
    background:rgba(255,255,255,.97) !important;
    border:1px solid rgba(203,213,225,.72) !important;
    border-radius:16px !important;
    box-shadow:0 9px 30px rgba(15,23,42,.055) !important;
}
[data-testid="stMetric"] {
    padding:1rem 1.05rem !important;
    min-height:108px !important;
    transition:transform .18s ease,box-shadow .18s ease !important;
}
[data-testid="stMetric"]:hover {
    transform:translateY(-2px);
    box-shadow:0 14px 35px rgba(15,23,42,.085) !important;
}
[data-testid="stMetricValue"] {
    color:#0F172A !important;
    font-size:1.55rem !important;
    font-weight:850 !important;
    letter-spacing:-.025em !important;
}
[data-testid="stMetricLabel"] {
    color:#64748B !important;
    font-size:.71rem !important;
    font-weight:800 !important;
    text-transform:uppercase !important;
    letter-spacing:.075em !important;
}
div[data-testid="stMetricLabel"] p {
    font-size:.71rem !important;
    line-height:1.25 !important;
    white-space:normal !important;
}

/* Plotly */
[data-testid="stPlotlyChart"] {
    background:rgba(255,255,255,.985);
    border:1px solid rgba(203,213,225,.72);
    border-radius:18px;
    padding:.42rem .48rem .2rem;
    box-shadow:0 10px 34px rgba(15,23,42,.055);
    overflow:hidden;
    margin-bottom:.8rem;
}

/* Buttons */
.stButton > button,
.stDownloadButton > button {
    border:0 !important;
    border-radius:11px !important;
    min-height:42px !important;
    font-weight:780 !important;
    color:#FFFFFF !important;
    background:linear-gradient(135deg,#2563EB 0%,#0EA5E9 52%,#14B8A6 100%) !important;
    box-shadow:0 8px 22px rgba(37,99,235,.20) !important;
    transition:all .16s ease !important;
}
.stButton > button:hover,
.stDownloadButton > button:hover {
    transform:translateY(-1px);
    box-shadow:0 12px 27px rgba(37,99,235,.27) !important;
}
.stButton > button:disabled {
    opacity:.5 !important;
    transform:none !important;
    box-shadow:none !important;
}

/* Forms and tabs */
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input,
[data-testid="stFileUploader"] section,
textarea { border-radius:11px !important; }

[data-baseweb="tab-list"] {
    gap:.35rem !important;
    border-bottom:1px solid #E2E8F0 !important;
}
[data-baseweb="tab"] {
    border-radius:10px 10px 0 0 !important;
    font-weight:700 !important;
}
[data-baseweb="tab"][aria-selected="true"] {
    background:rgba(37,99,235,.075) !important;
}

/* Dataframes / alerts */
[data-testid="stDataFrame"],
[data-testid="stTable"] {
    border-radius:14px !important;
    overflow:hidden !important;
    border:1px solid rgba(203,213,225,.75) !important;
    box-shadow:0 8px 24px rgba(15,23,42,.04);
}
[data-testid="stAlert"] {
    border-radius:13px !important;
    box-shadow:0 6px 22px rgba(15,23,42,.035);
}

/* Progress */
[data-testid="stProgress"] > div > div > div {
    background:linear-gradient(90deg,#2563EB,#06B6D4,#14B8A6) !important;
}

/* Premium reusable blocks */
.ov-hero {
    position:relative;
    overflow:hidden;
    background:
        radial-gradient(circle at 92% 10%,rgba(45,212,191,.24),transparent 16rem),
        linear-gradient(120deg,#0A1D33 0%,#123B65 55%,#0E7490 100%);
    color:white;
    border:1px solid rgba(148,163,184,.17);
    border-radius:22px;
    padding: 14px 16px;
    margin:.4rem 0 1.25rem;
    box-shadow:0 18px 48px rgba(15,23,42,.16);
}
.ov-kicker {
    color:#99F6E4;
    font-size:.75rem;
    font-weight:850;
    letter-spacing:.12em;
    text-transform:uppercase;
    margin-bottom:.45rem;
}
.ov-title {
    color:#FFFFFF;
    font-size:clamp(1.75rem,2.7vw,2.5rem);
    font-weight:880;
    letter-spacing:-.035em;
    line-height:1.05;
    margin-bottom:.55rem;
}
.ov-subtitle {
    color:#DCEAF5;
    font-size:.96rem;
    max-width:900px;
    margin:0;
}
.ov-summary {
    background:rgba(255,255,255,.98);
    border:1px solid rgba(203,213,225,.72);
    border-radius:17px;
    padding:17px 19px;
    margin-bottom:1.1rem;
    box-shadow:0 9px 30px rgba(15,23,42,.05);
}
.ov-summary-grid {
    display:grid;
    grid-template-columns:1.2fr .9fr 1.15fr;
    gap:14px;
}
.ov-label {
    color:#64748B;
    font-size:.68rem;
    font-weight:850;
    letter-spacing:.08em;
    text-transform:uppercase;
    margin-bottom:.42rem;
}
.ov-value {
    color:#0F172A;
    font-size:.98rem;
    font-weight:780;
}
.status-badge {
    display:inline-flex !important;
    align-items:center;
    padding:5px 10px !important;
    border-radius:999px !important;
    font-size:.73rem !important;
    font-weight:850 !important;
}
.badge-safe { background:#DCFCE7 !important; color:#166534 !important; border:1px solid #BBF7D0; }
.badge-warning { background:#FEF3C7 !important; color:#92400E !important; border:1px solid #FDE68A; }
.badge-danger { background:#FEE2E2 !important; color:#991B1B !important; border:1px solid #FECACA; }

/* Existing home KPI cards upgraded */
.home-metric-grid {
    gap:16px !important;
    margin:16px 0 28px !important;
}
.home-metric-card {
    position:relative !important;
    overflow:hidden !important;
    background:linear-gradient(180deg,#FFFFFF 0%,#FBFDFF 100%) !important;
    border:1px solid rgba(203,213,225,.75) !important;
    border-radius:17px !important;
    padding:18px 19px 17px !important;
    min-height:116px !important;
    box-shadow:0 9px 28px rgba(15,23,42,.055) !important;
    transition:all .18s ease !important;
}
.home-metric-card::before {
    content:"";
    position:absolute;
    left:0; top:0; right:0;
    height:4px;
    background:linear-gradient(90deg,#2563EB,#06B6D4,#14B8A6);
}
.home-metric-card:hover {
    transform:translateY(-2px);
    box-shadow:0 14px 34px rgba(15,23,42,.08) !important;
}
.home-metric-label {
    color:#64748B !important;
    font-size:.69rem !important;
    font-weight:850 !important;
    letter-spacing:.08em !important;
    margin-bottom:11px !important;
}
.home-metric-value {
    color:#0F172A !important;
    font-size:1.66rem !important;
    font-weight:880 !important;
    letter-spacing:-.035em !important;
}

/* Footer */
.commercial-footer {
    background:rgba(7,20,38,.95) !important;
    color:#CBD5E1 !important;
    border-top:1px solid rgba(148,163,184,.18) !important;
    padding:7px 20px !important;
    backdrop-filter:blur(12px);
    box-shadow:0 -8px 30px rgba(15,23,42,.08);
}

/* Responsive */
@media(max-width:1000px) {
    .ov-summary-grid { grid-template-columns:1fr; }
}
@media(max-width:620px) {
    .block-container { padding-left:.9rem !important; padding-right:.9rem !important; }
    .ov-hero { padding:20px 18px; border-radius:17px; }
}
</style>
""", unsafe_allow_html=True)



st.markdown("""
<style>
/* ================================================================
   COMPACT SPACING OVERRIDES
   Keeps the premium theme but removes excess vertical whitespace.
   ================================================================ */

/* Main page density */
.block-container {
    max-width: 1500px !important;
    padding-top: 1.15rem !important;
    padding-bottom: 2.4rem !important;
}

/* Headings */
h1 {
    margin-top: 0 !important;
    margin-bottom: 0.35rem !important;
    line-height: 1.0 !important;
}
h2 {
    margin-top: 0.75rem !important;
    margin-bottom: 0.35rem !important;
}
h3 {
    margin-top: 0.55rem !important;
    margin-bottom: 0.3rem !important;
}

/* General paragraph/caption spacing */
p {
    margin-top: 0.18rem !important;
    margin-bottom: 0.42rem !important;
}
[data-testid="stCaptionContainer"] {
    margin-top: 0.1rem !important;
    margin-bottom: 0.45rem !important;
}

/* Reduce Streamlit block gaps */
[data-testid="stVerticalBlock"] {
    gap: 0.55rem !important;
}
[data-testid="stHorizontalBlock"] {
    gap: 0.75rem !important;
}

/* Premium hero tighter */
.ov-hero {
    padding: 18px 22px !important;
    margin: 0.15rem 0 0.75rem !important;
    border-radius: 18px !important;
}
.ov-kicker {
    margin-bottom: 0.25rem !important;
}
.ov-title {
    margin-bottom: 0.3rem !important;
    font-size: clamp(1.65rem, 2.35vw, 2.2rem) !important;
}
.ov-subtitle {
    font-size: 0.9rem !important;
    line-height: 1.4 !important;
}

/* Summary card tighter */
.ov-summary {
    padding: 13px 16px !important;
    margin-bottom: 0.7rem !important;
    border-radius: 14px !important;
}
.ov-summary-grid {
    gap: 10px !important;
}
.ov-label {
    margin-bottom: 0.22rem !important;
}

/* KPI cards tighter */
.home-metric-grid {
    gap: 12px !important;
    margin: 10px 0 16px !important;
}
.home-metric-card {
    padding: 14px 16px 13px !important;
    min-height: 92px !important;
    border-radius: 14px !important;
}
.home-metric-label {
    margin-bottom: 7px !important;
}
.home-metric-value {
    font-size: 1.48rem !important;
}

/* Streamlit metric cards tighter */
[data-testid="stMetric"] {
    padding: 0.75rem 0.9rem !important;
    min-height: 88px !important;
    border-radius: 14px !important;
}
[data-testid="stMetricValue"] {
    font-size: 1.42rem !important;
}
[data-testid="stMetricLabel"] {
    margin-bottom: 0.15rem !important;
}

/* Bordered containers */
[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 14px !important;
}
[data-testid="stVerticalBlockBorderWrapper"] > div {
    padding-top: 0.55rem !important;
    padding-bottom: 0.55rem !important;
}

/* Plotly chart spacing */
[data-testid="stPlotlyChart"] {
    margin-top: 0.15rem !important;
    margin-bottom: 0.45rem !important;
    padding: 0.25rem 0.35rem 0.12rem !important;
    border-radius: 15px !important;
}

/* Tables */
[data-testid="stDataFrame"],
[data-testid="stTable"] {
    margin-top: 0.2rem !important;
    margin-bottom: 0.45rem !important;
    border-radius: 12px !important;
}

/* Alerts */
[data-testid="stAlert"] {
    margin-top: 0.25rem !important;
    margin-bottom: 0.45rem !important;
    padding-top: 0.65rem !important;
    padding-bottom: 0.65rem !important;
}

/* Tabs */
[data-baseweb="tab-list"] {
    margin-bottom: 0.4rem !important;
}

/* Dividers */
hr {
    margin-top: 0.65rem !important;
    margin-bottom: 0.65rem !important;
}

/* Sidebar also a little tighter */
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    padding-top: 0.85rem !important;
}
[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 0.18rem !important;
}
[data-testid="stSidebar"] div[role="radiogroup"] label {
    padding-top: 0.36rem !important;
    padding-bottom: 0.36rem !important;
}

/* Mobile */
@media(max-width:620px) {
    .block-container {
        padding-top: 0.8rem !important;
        padding-bottom: 1.8rem !important;
    }
    .ov-hero {
        padding: 15px 16px !important;
    }
}
</style>
""", unsafe_allow_html=True)


st.markdown("""
<style>
/* ================================================================
   GLOBAL DENSITY REFINEMENT
   Applies across all pages to reduce unnecessary whitespace while
   retaining readability and visual hierarchy.
   ================================================================ */

/* Overall page spacing */
.block-container {
    padding-top: 0.9rem !important;
    padding-bottom: 1.6rem !important;
}

/* Main vertical layout */
[data-testid="stVerticalBlock"] {
    gap: 0.38rem !important;
}
[data-testid="stHorizontalBlock"] {
    gap: 0.6rem !important;
}

/* Headings and text */
h1 {
    margin-top: 0 !important;
    margin-bottom: 0.22rem !important;
}
h2 {
    margin-top: 0.48rem !important;
    margin-bottom: 0.24rem !important;
}
h3 {
    margin-top: 0.34rem !important;
    margin-bottom: 0.18rem !important;
}
h4 {
    margin-top: 0.28rem !important;
    margin-bottom: 0.16rem !important;
}
p {
    margin-top: 0.08rem !important;
    margin-bottom: 0.26rem !important;
    line-height: 1.45 !important;
}
[data-testid="stCaptionContainer"] {
    margin-top: 0.04rem !important;
    margin-bottom: 0.22rem !important;
}

/* Markdown blocks */
[data-testid="stMarkdownContainer"] {
    margin-bottom: 0 !important;
}

/* Metric/KPI cards */
[data-testid="stMetric"] {
    min-height: 78px !important;
    padding: 0.62rem 0.78rem !important;
}
[data-testid="stMetricValue"] {
    font-size: 1.32rem !important;
}
[data-testid="stMetricLabel"] {
    font-size: 0.66rem !important;
    margin-bottom: 0.08rem !important;
}

/* Home custom KPI cards */
.home-metric-grid {
    gap: 10px !important;
    margin: 7px 0 10px !important;
}
.home-metric-card {
    min-height: 82px !important;
    padding: 12px 14px 11px !important;
}
.home-metric-label {
    margin-bottom: 4px !important;
}
.home-metric-value {
    font-size: 1.36rem !important;
}

/* Custom hero/summary sections */
.ov-hero {
    padding: 14px 18px !important;
    margin: 0 0 0.45rem !important;
}
.ov-kicker {
    margin-bottom: 0.12rem !important;
}
.ov-title {
    margin-bottom: 0.16rem !important;
}
.ov-subtitle {
    line-height: 1.35 !important;
}
.ov-summary {
    padding: 10px 13px !important;
    margin-bottom: 0.42rem !important;
}
.ov-summary-grid {
    gap: 8px !important;
}
.ov-label {
    margin-bottom: 0.12rem !important;
}

/* Generic bordered containers */
[data-testid="stVerticalBlockBorderWrapper"] {
    margin-top: 0.08rem !important;
    margin-bottom: 0.18rem !important;
}
[data-testid="stVerticalBlockBorderWrapper"] > div {
    padding-top: 0.42rem !important;
    padding-bottom: 0.42rem !important;
}

/* Tables and charts */
[data-testid="stDataFrame"],
[data-testid="stTable"] {
    margin-top: 0.08rem !important;
    margin-bottom: 0.24rem !important;
}
[data-testid="stPlotlyChart"] {
    margin-top: 0.06rem !important;
    margin-bottom: 0.28rem !important;
    padding: 0.16rem 0.24rem 0.08rem !important;
}

/* Alerts/info/success/warning */
[data-testid="stAlert"] {
    margin-top: 0.1rem !important;
    margin-bottom: 0.24rem !important;
    padding-top: 0.52rem !important;
    padding-bottom: 0.52rem !important;
}

/* Buttons and controls */
.stButton,
.stDownloadButton {
    margin-top: 0.08rem !important;
    margin-bottom: 0.12rem !important;
}
.stButton > button,
.stDownloadButton > button {
    min-height: 38px !important;
}

/* Inputs */
[data-testid="stTextInput"],
[data-testid="stNumberInput"],
[data-testid="stSelectbox"],
[data-testid="stFileUploader"] {
    margin-bottom: 0.18rem !important;
}

/* Tabs */
[data-baseweb="tab-list"] {
    margin-bottom: 0.18rem !important;
}
[data-baseweb="tab"] {
    padding-top: 0.52rem !important;
    padding-bottom: 0.52rem !important;
}

/* Expanders */
[data-testid="stExpander"] {
    margin-top: 0.08rem !important;
    margin-bottom: 0.18rem !important;
}

/* Dividers */
hr {
    margin-top: 0.4rem !important;
    margin-bottom: 0.4rem !important;
}

/* Sidebar density */
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    padding-top: 0.62rem !important;
}
[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 0.08rem !important;
}
[data-testid="stSidebar"] div[role="radiogroup"] label {
    padding-top: 0.3rem !important;
    padding-bottom: 0.3rem !important;
}

/* Reduce excess whitespace around st.columns groups */
[data-testid="column"] {
    padding-top: 0 !important;
    padding-bottom: 0 !important;
}

/* Mobile */
@media(max-width:620px) {
    .block-container {
        padding-top: 0.65rem !important;
        padding-bottom: 1.2rem !important;
    }
}
</style>
""", unsafe_allow_html=True)


st.markdown("""
<style>
/* ================================================================
   COLOUR-RICH ENTERPRISE THEME
   Adds visual colour depth without making the dashboard look flashy.
   ================================================================ */

/* Richer page canvas */
[data-testid="stAppViewContainer"] {
    background:
        linear-gradient(135deg, rgba(37,99,235,.06), rgba(20,184,166,.05) 35%, rgba(99,102,241,.04) 70%),
        #EEF4FA !important;
}

/* Section banding */
.block-container > div > div > div[data-testid="stVerticalBlock"] > div:nth-child(odd) {
    border-radius: 16px;
}

/* Bordered containers get subtle tinted surfaces */
[data-testid="stVerticalBlockBorderWrapper"] {
    background:
        linear-gradient(180deg, rgba(255,255,255,.96), rgba(241,247,253,.98)) !important;
    border: 1px solid rgba(148,163,184,.32) !important;
}

/* Metric cards alternate richer tints */
[data-testid="stMetric"] {
    background:
        linear-gradient(145deg, rgba(255,255,255,.97), rgba(235,245,255,.95)) !important;
    border-top: 4px solid #3B82F6 !important;
}
[data-testid="stHorizontalBlock"] [data-testid="column"]:nth-child(2) [data-testid="stMetric"] {
    background:
        linear-gradient(145deg, rgba(255,255,255,.97), rgba(235,250,247,.96)) !important;
    border-top-color: #14B8A6 !important;
}
[data-testid="stHorizontalBlock"] [data-testid="column"]:nth-child(3) [data-testid="stMetric"] {
    background:
        linear-gradient(145deg, rgba(255,255,255,.97), rgba(243,240,255,.96)) !important;
    border-top-color: #8B5CF6 !important;
}
[data-testid="stHorizontalBlock"] [data-testid="column"]:nth-child(4) [data-testid="stMetric"] {
    background:
        linear-gradient(145deg, rgba(255,255,255,.97), rgba(255,247,232,.97)) !important;
    border-top-color: #F59E0B !important;
}

/* Home KPI cards each get a richer surface */
.home-metric-card:nth-child(1) {
    background: linear-gradient(145deg,#FFFFFF,#EAF3FF) !important;
}
.home-metric-card:nth-child(2) {
    background: linear-gradient(145deg,#FFFFFF,#E9FBF6) !important;
}
.home-metric-card:nth-child(3) {
    background: linear-gradient(145deg,#FFFFFF,#F3EEFF) !important;
}
.home-metric-card:nth-child(4) {
    background: linear-gradient(145deg,#FFFFFF,#FFF5E5) !important;
}

/* Model comparison score cards */
.perf-card {
    background: linear-gradient(145deg,#FFFFFF,#EEF5FF) !important;
    border: 1px solid #C7DBF7 !important;
    box-shadow: 0 8px 24px rgba(37,99,235,.08) !important;
}
.perf-card-grid .perf-card:nth-child(2) {
    background: linear-gradient(145deg,#FFFFFF,#EAFBF6) !important;
    border-color:#BDEBDD !important;
}
.perf-card-grid .perf-card:nth-child(3) {
    background: linear-gradient(145deg,#FFFFFF,#F4EEFF) !important;
    border-color:#DCCCFB !important;
}

/* Comparison/result information boxes */
[data-testid="stAlert"] {
    background: linear-gradient(90deg, rgba(236,253,245,.98), rgba(239,246,255,.98)) !important;
    border-left: 5px solid #14B8A6 !important;
}

/* Tables */
[data-testid="stDataFrame"],
[data-testid="stTable"] {
    background: #FFFFFF !important;
    box-shadow: 0 10px 28px rgba(37,99,235,.06) !important;
}

/* Plotly panels on soft blue glass */
[data-testid="stPlotlyChart"] {
    background:
        linear-gradient(180deg, rgba(255,255,255,.98), rgba(244,249,255,.98)) !important;
    border-color: rgba(96,165,250,.28) !important;
}

/* Sidebar selected item stronger */
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(90deg, rgba(37,99,235,.38), rgba(20,184,166,.22)) !important;
    border-color: rgba(45,212,191,.52) !important;
}

/* Select and input surfaces */
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input,
[data-baseweb="select"] > div {
    background: #F8FBFF !important;
}

/* Section titles get a subtle accent line */
h2, h3 {
    position: relative;
}
h2::after {
    content:"";
    display:block;
    width:54px;
    height:3px;
    margin-top:6px;
    border-radius:999px;
    background:linear-gradient(90deg,#2563EB,#14B8A6);
}

/* Colour-coded model comparison headline cards */
.model-lead-blue {
    background: linear-gradient(135deg,#EAF3FF,#F8FBFF);
    border:1px solid #BFDBFE;
}
.model-lead-green {
    background: linear-gradient(135deg,#EAFBF6,#F8FFFC);
    border:1px solid #BBF7D0;
}
.model-lead-purple {
    background: linear-gradient(135deg,#F3EEFF,#FBF9FF);
    border:1px solid #DDD6FE;
}

/* Footer slightly richer */
.commercial-footer {
    background: linear-gradient(90deg,#071426,#0A2440) !important;
}
</style>
""", unsafe_allow_html=True)


st.markdown("""
<style>
/* ================================================================
   LEGIBILITY + COLOUR REFINEMENT
   Fixes truncated metric text and reduces plain-white surfaces.
   ================================================================ */

/* Richer page canvas */
[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(circle at 82% 4%, rgba(14,165,233,.10), transparent 24rem),
        radial-gradient(circle at 22% 8%, rgba(20,184,166,.08), transparent 28rem),
        linear-gradient(135deg, #EEF5FC 0%, #EAF7F6 46%, #F3F0FB 100%) !important;
}

/* Metric cards: slightly smaller type, more room, no ellipsis */
[data-testid="stMetric"] {
    min-height: 108px !important;
    padding: 0.78rem 0.88rem !important;
    border-radius: 16px !important;
    background: linear-gradient(145deg, #F9FCFF 0%, #EAF3FF 100%) !important;
    border: 1px solid rgba(96,165,250,.34) !important;
    border-top: 4px solid #3B82F6 !important;
    overflow: visible !important;
}
[data-testid="stHorizontalBlock"] [data-testid="column"]:nth-child(2) [data-testid="stMetric"] {
    background: linear-gradient(145deg, #FBFFFE 0%, #E8F8F4 100%) !important;
    border-color: rgba(20,184,166,.30) !important;
    border-top-color: #14B8A6 !important;
}
[data-testid="stHorizontalBlock"] [data-testid="column"]:nth-child(3) [data-testid="stMetric"] {
    background: linear-gradient(145deg, #FDFBFF 0%, #F1ECFF 100%) !important;
    border-color: rgba(139,92,246,.27) !important;
    border-top-color: #8B5CF6 !important;
}
[data-testid="stHorizontalBlock"] [data-testid="column"]:nth-child(4) [data-testid="stMetric"] {
    background: linear-gradient(145deg, #FFFDFC 0%, #FFF3E1 100%) !important;
    border-color: rgba(245,158,11,.28) !important;
    border-top-color: #F59E0B !important;
}

/* Labels */
[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] p {
    font-size: 0.66rem !important;
    line-height: 1.12 !important;
    font-weight: 800 !important;
    letter-spacing: .055em !important;
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: clip !important;
    word-break: normal !important;
}

/* Metric values */
[data-testid="stMetricValue"],
[data-testid="stMetricValue"] > div,
[data-testid="stMetricValue"] p {
    font-size: 1.15rem !important;
    line-height: 1.12 !important;
    font-weight: 800 !important;
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: clip !important;
    word-break: break-word !important;
    overflow-wrap: anywhere !important;
    max-width: 100% !important;
}

/* Long metric text specifically gets more breathing room */
[data-testid="stMetricValue"] {
    min-height: 2.5rem !important;
}

/* Tables: less stark white */
[data-testid="stDataFrame"],
[data-testid="stTable"] {
    background: linear-gradient(180deg, #FBFDFF 0%, #F1F7FD 100%) !important;
    border: 1px solid rgba(96,165,250,.24) !important;
    box-shadow: 0 10px 28px rgba(37,99,235,.06) !important;
}

/* Bordered containers use tinted surfaces */
[data-testid="stVerticalBlockBorderWrapper"] {
    background:
        linear-gradient(180deg, rgba(250,253,255,.98), rgba(237,246,252,.98)) !important;
    border: 1px solid rgba(125,166,208,.27) !important;
}

/* Chart panels */
[data-testid="stPlotlyChart"] {
    background:
        linear-gradient(180deg, rgba(251,254,255,.99), rgba(239,247,253,.99)) !important;
    border: 1px solid rgba(59,130,246,.22) !important;
}

/* Alerts use stronger but restrained colour */
[data-testid="stAlert"] {
    background: linear-gradient(90deg, rgba(236,253,245,.98), rgba(239,246,255,.98)) !important;
}

/* Section headings */
h2::after {
    content:"";
    display:block;
    width:62px;
    height:3px;
    margin-top:5px;
    border-radius:999px;
    background:linear-gradient(90deg,#2563EB,#14B8A6);
}

/* Table text slightly smaller for better fit */
[data-testid="stTable"] table,
[data-testid="stDataFrame"] {
    font-size: 0.86rem !important;
}

/* On narrower screens, shrink metric text further */
@media (max-width: 1100px) {
    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] > div,
    [data-testid="stMetricValue"] p {
        font-size: 1.02rem !important;
    }
    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] p {
        font-size: 0.61rem !important;
    }
}
</style>
""", unsafe_allow_html=True)


st.markdown("""
<style>
/* ================================================================
   WRAP-SAFE INFO CARDS
   Replaces long-text st.metric cards that can truncate with ellipses.
   ================================================================ */
.ov-info-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 14px;
    margin: 8px 0 10px 0;
}
.ov-info-grid-4 {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 14px;
    margin: 8px 0 10px 0;
}
.ov-info-card {
    min-width: 0;
    background: linear-gradient(145deg, #F9FCFF 0%, #EAF3FF 100%);
    border: 1px solid rgba(59,130,246,.26);
    border-top: 4px solid #3B82F6;
    border-radius: 16px;
    padding: 15px 17px;
    box-shadow: 0 9px 26px rgba(15,23,42,.06);
}
.ov-info-card:nth-child(2) {
    background: linear-gradient(145deg, #FBFFFE 0%, #E8F8F4 100%);
    border-color: rgba(20,184,166,.28);
    border-top-color: #14B8A6;
}
.ov-info-card:nth-child(3) {
    background: linear-gradient(145deg, #FDFBFF 0%, #F1ECFF 100%);
    border-color: rgba(139,92,246,.24);
    border-top-color: #8B5CF6;
}
.ov-info-card:nth-child(4) {
    background: linear-gradient(145deg, #FFFDFC 0%, #FFF3E1 100%);
    border-color: rgba(245,158,11,.26);
    border-top-color: #F59E0B;
}
.ov-info-label {
    color: #64748B;
    font-size: .68rem;
    line-height: 1.18;
    font-weight: 800;
    letter-spacing: .07em;
    text-transform: uppercase;
    margin-bottom: 8px;
    white-space: normal;
    overflow-wrap: anywhere;
}
.ov-info-value {
    color: #0F172A;
    font-size: 1.00rem;
    line-height: 1.24;
    font-weight: 760;
    letter-spacing: -.02em;
    white-space: normal;
    overflow-wrap: anywhere;
    word-break: normal;
}
.ov-info-value-small {
    font-size: 0.90rem;
    line-height: 1.26;
    font-weight: 740;
}
@media (max-width: 1100px) {
    .ov-info-grid-4 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 760px) {
    .ov-info-grid,
    .ov-info-grid-4 { grid-template-columns: 1fr; }
}
</style>
""", unsafe_allow_html=True)


st.markdown("""
<style>
/* ================================================================
   FINAL MODEL COMPARISON TABLE
   Blue header, restrained alternating rows, pale-teal selected LSTM row.
   ================================================================ */
.ov-model-table-wrap {
    width: 100%;
    overflow-x: auto;
    border-radius: 14px;
    border: 1px solid rgba(59,130,246,.24);
    box-shadow: 0 10px 28px rgba(37,99,235,.07);
    margin: 8px 0 12px 0;
    background: #F8FBFF;
}

.ov-model-table {
    width: 100%;
    border-collapse: separate;
    border-spacing: 0;
    table-layout: auto;
    font-size: 0.86rem;
    color: #0F172A;
}

.ov-model-table thead th {
    background: linear-gradient(180deg, #1E4F7A 0%, #173E63 100%);
    color: #FFFFFF;
    font-weight: 800;
    text-align: left;
    padding: 11px 12px;
    border-right: 1px solid rgba(255,255,255,.12);
    white-space: nowrap;
}

.ov-model-table thead th:first-child {
    border-top-left-radius: 13px;
}
.ov-model-table thead th:last-child {
    border-top-right-radius: 13px;
    border-right: 0;
}

.ov-model-table tbody td {
    padding: 10px 12px;
    border-right: 1px solid #E2E8F0;
    border-bottom: 1px solid #E2E8F0;
    background: rgba(255,255,255,.96);
    vertical-align: middle;
}

.ov-model-table tbody tr:nth-child(even):not(.selected-model-row) td {
    background: #F3F8FD;
}

.ov-model-table tbody tr.selected-model-row td {
    background: linear-gradient(90deg, #DDF7F1 0%, #E9FBF7 100%);
    font-weight: 800;
    color: #0F172A;
    border-top: 1px solid #9DE2D2;
    border-bottom: 1px solid #9DE2D2;
}

.ov-model-table tbody tr.selected-model-row td:first-child {
    box-shadow: inset 4px 0 0 #14B8A6;
}

.ov-model-table tbody td:last-child,
.ov-model-table thead th:last-child {
    border-right: 0;
}

.ov-model-table tbody tr:last-child td:first-child {
    border-bottom-left-radius: 13px;
}
.ov-model-table tbody tr:last-child td:last-child {
    border-bottom-right-radius: 13px;
}

@media(max-width:900px) {
    .ov-model-table {
        font-size: 0.78rem;
    }
    .ov-model-table thead th,
    .ov-model-table tbody td {
        padding: 9px 9px;
    }
}
</style>
""", unsafe_allow_html=True)


st.markdown("""
<style>
/* ================================================================
   SIDEBAR CONTROL VISIBILITY + CONSISTENT COLOURED TABLES
   ================================================================ */

/* Sidebar control labels remain bright on navy */
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
    color: #E6EEF7 !important;
    font-weight: 700 !important;
}

/* Select boxes: light surface + dark, readable selected value */
[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background: linear-gradient(180deg, #FFFFFF 0%, #F1F7FD 100%) !important;
    border: 1px solid #8CB9E8 !important;
    border-radius: 12px !important;
    min-height: 48px !important;
    box-shadow: 0 5px 16px rgba(2, 6, 23, .16) !important;
}

/* Override earlier sidebar-wide light text rules INSIDE the white select */
[data-testid="stSidebar"] [data-baseweb="select"] span,
[data-testid="stSidebar"] [data-baseweb="select"] div,
[data-testid="stSidebar"] [data-baseweb="select"] input {
    color: #0F2742 !important;
    -webkit-text-fill-color: #0F2742 !important;
    font-weight: 750 !important;
    opacity: 1 !important;
}

[data-testid="stSidebar"] [data-baseweb="select"] svg {
    fill: #2563EB !important;
    color: #2563EB !important;
}

[data-testid="stSidebar"] [data-baseweb="select"] > div:hover,
[data-testid="stSidebar"] [data-baseweb="select"] > div:focus-within {
    border-color: #2F80ED !important;
    box-shadow: 0 0 0 3px rgba(47, 128, 237, .15), 0 6px 18px rgba(2,6,23,.16) !important;
}

/* Dropdown menu is rendered outside sidebar, so style the popover too */
div[data-baseweb="popover"] ul[role="listbox"] {
    background: #FFFFFF !important;
    border: 1px solid #B8D2EC !important;
    box-shadow: 0 12px 28px rgba(15,23,42,.18) !important;
}
div[data-baseweb="popover"] [role="option"] {
    color: #0F2742 !important;
    background: #FFFFFF !important;
    font-weight: 600 !important;
}
div[data-baseweb="popover"] [role="option"]:hover,
div[data-baseweb="popover"] [aria-selected="true"] {
    background: #E8F3FF !important;
    color: #123F6B !important;
}

/* Small horizon confirmation pill */
.ov-sidebar-status-pill {
    display: inline-block;
    margin: 4px 0 10px 0;
    padding: 6px 10px;
    border-radius: 999px;
    background: linear-gradient(90deg, rgba(37,99,235,.28), rgba(20,184,166,.22));
    border: 1px solid rgba(94,234,212,.35);
    color: #DDF9F4;
    font-size: .74rem;
    line-height: 1.2;
    letter-spacing: .01em;
}

/* Architecture comparison table */
.ov-architecture-table-wrap {
    width: 100%;
    overflow-x: auto;
    border-radius: 14px;
    border: 1px solid rgba(59,130,246,.24);
    box-shadow: 0 10px 26px rgba(37,99,235,.07);
    margin: 8px 0 12px 0;
}

.ov-architecture-table {
    width: 100%;
    border-collapse: separate;
    border-spacing: 0;
    font-size: .87rem;
    color: #0F172A;
}

.ov-architecture-table thead th {
    padding: 11px 12px;
    text-align: left;
    color: #FFFFFF;
    background: linear-gradient(180deg, #1E4F7A 0%, #173E63 100%);
    font-weight: 800;
    border-right: 1px solid rgba(255,255,255,.13);
    white-space: normal;
}

.ov-architecture-table thead th:first-child {
    border-top-left-radius: 13px;
}
.ov-architecture-table thead th:last-child {
    border-top-right-radius: 13px;
    border-right: 0;
}

/* Metric name column */
.ov-architecture-table tbody td:first-child {
    background: #EAF3FF;
    color: #274C72;
    font-weight: 720;
    width: 32%;
}

/* Baseline column */
.ov-architecture-table tbody td:nth-child(2) {
    background: #F5F9FD;
}

/* Selected LSTM column */
.ov-architecture-table tbody td:nth-child(3) {
    background: #E8F8F4;
    font-weight: 760;
    color: #123D36;
}

.ov-architecture-table tbody td {
    padding: 10px 12px;
    border-right: 1px solid #DCE6EF;
    border-bottom: 1px solid #DCE6EF;
    vertical-align: middle;
}
.ov-architecture-table tbody td:last-child {
    border-right: 0;
}

/* Similar standard tables get a subtle blue header where Streamlit exposes table cells */
[data-testid="stTable"] thead th {
    background: #1E4F7A !important;
    color: #FFFFFF !important;
    font-weight: 800 !important;
}
[data-testid="stTable"] tbody tr:nth-child(even) td {
    background: #F3F8FD !important;
}

/* Inputs on main pages: stronger contrast too */
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input {
    background: #F8FBFF !important;
    color: #0F2742 !important;
    -webkit-text-fill-color: #0F2742 !important;
    border-color: #B8D2EC !important;
}

/* Keep report/other dataframe panels softly tinted, not stark white */
[data-testid="stDataFrame"] {
    background: linear-gradient(180deg, #F9FCFF 0%, #EEF5FB 100%) !important;
}
</style>
""", unsafe_allow_html=True)


st.markdown("""
<style>
/* High-contrast sidebar selectors */
[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background: #F8FBFF !important;
    border: 1px solid #78A7D6 !important;
}

[data-testid="stSidebar"] [data-baseweb="select"] > div *,
[data-testid="stSidebar"] [data-baseweb="select"] span,
[data-testid="stSidebar"] [data-baseweb="select"] input {
    color: #0B2540 !important;
    -webkit-text-fill-color: #0B2540 !important;
    opacity: 1 !important;
    font-weight: 800 !important;
}

[data-testid="stSidebar"] [data-baseweb="select"] svg {
    color: #2563EB !important;
    fill: #2563EB !important;
}

div[data-baseweb="popover"] [role="option"],
div[data-baseweb="popover"] [role="option"] * {
    color: #0B2540 !important;
    -webkit-text-fill-color: #0B2540 !important;
    opacity: 1 !important;
}
</style>
""", unsafe_allow_html=True)

# Apply administrator-selected display preferences.
_display_density = st.session_state.get("display_density", "Compact")
_display_theme = st.session_state.get("display_theme", "Optivolt Blue / Teal")

if _display_density == "Compact":
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: .75rem !important;
            padding-bottom: 1.35rem !important;
            max-width: 1450px !important;
        }
        [data-testid="stVerticalBlock"] { gap: .34rem !important; }
        [data-testid="stMetric"] { padding: .35rem .45rem !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.8rem !important;
            padding-bottom: 3rem !important;
            max-width: 1250px !important;
        }
        [data-testid="stVerticalBlock"] { gap: .95rem !important; }
        [data-testid="stMetric"] { padding: .8rem .8rem !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )

if _display_theme == "High Contrast Navy":
    st.markdown(
        """
        <style>
        [data-testid="stAppViewContainer"] {
            background: linear-gradient(135deg,#D9E7F4 0%,#E4EEF7 48%,#DDEFEA 100%) !important;
        }
        .block-container h1,
        .block-container h2,
        .block-container h3 {
            color:#071A2E !important;
        }
        div[data-testid="stMetric"],
        [data-testid="stDataFrame"],
        .ov-info-card,
        .ov-card,
        .ov-model-table-wrap,
        .ov-architecture-table-wrap {
            border-color:#6B8FB4 !important;
            box-shadow:0 8px 20px rgba(7,26,46,.12) !important;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg,#06172A 0%,#0A2340 100%) !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        """
        <style>
        [data-testid="stAppViewContainer"] {
            background: linear-gradient(135deg,#F2F8FD 0%,#EDF7F8 58%,#F5F8FC 100%) !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


st.markdown("""
<style>
/* ================================================================
   GLOBAL STATUS COLOUR SYSTEM
   green = safe | amber = warning | red = breach | blue = info |
   teal = selected / model-positive
   ================================================================ */
.ov-status-strip {
    display:grid;
    grid-template-columns:repeat(5,minmax(0,1fr));
    gap:10px;
    margin:10px 0 18px 0;
}
.ov-status-card {
    border-radius:12px;
    padding:11px 13px;
    border:1px solid #D7E3EC;
    min-height:84px;
    box-shadow:0 5px 14px rgba(15,23,42,.05);
}
.ov-status-card .label {
    font-size:.70rem;
    text-transform:uppercase;
    letter-spacing:.06em;
    font-weight:800;
    margin-bottom:6px;
}
.ov-status-card .value {
    font-size:1.08rem;
    line-height:1.15;
    font-weight:850;
}
.ov-safe { background:#EAF8F0; border-color:#A9DEC0; color:#17643A; }
.ov-warning { background:#FFF6DD; border-color:#F4D487; color:#805B09; }
.ov-danger { background:#FDECEC; border-color:#F3B4B4; color:#9B1C1C; }
.ov-info { background:#EAF3FF; border-color:#B9D5F3; color:#174F7A; }
.ov-model { background:#E7F8F4; border-color:#A9E2D4; color:#145A50; }

.ov-explanation-panel {
    border-radius:14px;
    padding:14px 16px;
    border:1px solid #B9D5F3;
    background:linear-gradient(135deg,#EEF6FF,#E9F8F5);
    margin:10px 0 16px 0;
}
.ov-explanation-panel .title {
    color:#164D75;
    font-weight:850;
    font-size:.92rem;
    margin-bottom:5px;
}
.ov-explanation-panel .body {
    color:#29475F;
    line-height:1.55;
    font-size:.90rem;
}

.ov-quality-grid {
    display:grid;
    grid-template-columns:repeat(4,minmax(0,1fr));
    gap:10px;
    margin:10px 0 14px 0;
}
.ov-quality-card {
    background:#F8FBFF;
    border:1px solid #C9DDED;
    border-radius:12px;
    padding:10px 12px;
}
.ov-quality-card .q-label {
    color:#56728A;
    text-transform:uppercase;
    font-size:.67rem;
    font-weight:800;
    letter-spacing:.05em;
}
.ov-quality-card .q-value {
    color:#102A43;
    font-size:1rem;
    font-weight:850;
    margin-top:4px;
}
@media(max-width:950px) {
    .ov-status-strip { grid-template-columns:repeat(2,minmax(0,1fr)); }
    .ov-quality-grid { grid-template-columns:repeat(2,minmax(0,1fr)); }
}
</style>
""", unsafe_allow_html=True)


st.markdown("""
<style>
/* ================================================================
   BASELINE VS SCENARIO COMPARISON TABLE
   ================================================================ */
.ov-scenario-table-wrap {
    width: 100%;
    overflow-x: auto;
    border: 1px solid #B9D5F3;
    border-radius: 14px;
    box-shadow: 0 8px 24px rgba(30, 79, 122, .07);
    margin: 8px 0 10px 0;
    background: #F8FBFF;
}

.ov-scenario-table {
    width: 100%;
    border-collapse: separate;
    border-spacing: 0;
    font-size: .88rem;
    color: #0F172A;
}

.ov-scenario-table thead th {
    background: linear-gradient(180deg, #1E4F7A 0%, #173E63 100%);
    color: #FFFFFF;
    padding: 11px 13px;
    text-align: left;
    font-weight: 800;
    border-right: 1px solid rgba(255,255,255,.14);
    white-space: nowrap;
}

.ov-scenario-table thead th:first-child {
    border-top-left-radius: 13px;
}

.ov-scenario-table thead th:last-child {
    border-top-right-radius: 13px;
    border-right: 0;
}

.ov-scenario-table tbody td {
    padding: 11px 13px;
    border-right: 1px solid #DCE6EF;
    border-bottom: 1px solid #DCE6EF;
    vertical-align: middle;
}

.ov-scenario-table tbody td:last-child {
    border-right: 0;
}

.ov-scenario-table .scenario-measure {
    background: #F8FBFF;
    color: #23384D;
    font-weight: 760;
}

.ov-scenario-table .scenario-baseline {
    background: #EDF5FF;
    color: #244A70;
    text-align: right;
    font-weight: 700;
}

.ov-scenario-table .scenario-current {
    background: #E8F8F4;
    color: #17594F;
    text-align: right;
    font-weight: 760;
}

.ov-scenario-table .scenario-positive {
    background: #EAF8F0;
    color: #17643A;
    text-align: right;
    font-weight: 850;
}

.ov-scenario-table .scenario-negative {
    background: #FFF1E6;
    color: #9A4B0F;
    text-align: right;
    font-weight: 850;
}

.ov-scenario-table .scenario-neutral {
    background: #F2F4F7;
    color: #5E6875;
    text-align: right;
    font-weight: 760;
}

.ov-scenario-table tbody tr:last-child td:first-child {
    border-bottom-left-radius: 13px;
}

.ov-scenario-table tbody tr:last-child td:last-child {
    border-bottom-right-radius: 13px;
}

@media(max-width:900px) {
    .ov-scenario-table {
        font-size: .80rem;
    }
    .ov-scenario-table thead th,
    .ov-scenario-table tbody td {
        padding: 9px 9px;
    }
}
</style>
""", unsafe_allow_html=True)


st.markdown("""
<style>
/* ================================================================
   OPERATIONAL ALERT LEDGER
   ================================================================ */
.ov-ledger-table-wrap {
    width: 100%;
    overflow-x: auto;
    border: 1px solid #B9D5F3;
    border-radius: 14px;
    box-shadow: 0 8px 24px rgba(30,79,122,.07);
    margin: 8px 0 14px 0;
    background: #F8FBFF;
}

.ov-ledger-table {
    width: 100%;
    border-collapse: separate;
    border-spacing: 0;
    font-size: .84rem;
    color: #0F172A;
}

.ov-ledger-table thead th {
    background: linear-gradient(180deg,#1E4F7A 0%,#173E63 100%);
    color: #FFFFFF;
    padding: 11px 12px;
    text-align: left;
    font-weight: 800;
    border-right: 1px solid rgba(255,255,255,.14);
    white-space: nowrap;
}

.ov-ledger-table thead th:first-child {
    border-top-left-radius: 13px;
}

.ov-ledger-table thead th:last-child {
    border-top-right-radius: 13px;
    border-right: 0;
}

.ov-ledger-table tbody td {
    padding: 11px 12px;
    border-right: 1px solid #DCE6EF;
    border-bottom: 1px solid #DCE6EF;
    background: #FFFFFF;
    vertical-align: middle;
    white-space: nowrap;
}

.ov-ledger-table tbody td:last-child {
    border-right: 0;
    white-space: normal;
    min-width: 220px;
}

.ov-ledger-table .ledger-info {
    background: #EDF5FF;
    color: #244A70;
    font-weight: 760;
}

.ov-ledger-table .ledger-model {
    background: #E8F8F4;
    color: #17594F;
    font-weight: 820;
}

.ov-ledger-table .ledger-warning {
    background: #FFF6DD;
    color: #805B09;
    font-weight: 820;
}

.ov-ledger-table .ledger-capacity {
    background: #FDECEC;
    color: #8E2525;
    font-weight: 820;
}

.ov-ledger-table .ledger-safe {
    background: #EAF8F0;
    color: #17643A;
    font-weight: 850;
}

.ov-ledger-table .ledger-danger {
    background: #FDECEC;
    color: #9B1C1C;
    font-weight: 850;
}

.ov-ledger-table tbody tr:last-child td:first-child {
    border-bottom-left-radius: 13px;
}

.ov-ledger-table tbody tr:last-child td:last-child {
    border-bottom-right-radius: 13px;
}

@media(max-width:900px) {
    .ov-ledger-table {
        font-size: .77rem;
    }

    .ov-ledger-table thead th,
    .ov-ledger-table tbody td {
        padding: 9px 9px;
    }
}
</style>
""", unsafe_allow_html=True)


st.markdown("""
<style>
/* ================================================================
   SCENARIO ANALYSIS INTERFACE REFINEMENT
   ================================================================ */
[data-testid="stSelectbox"] > div > div,
[data-testid="stNumberInput"] > div > div,
[data-testid="stTextInput"] > div > div {
    border-radius: 12px !important;
}

div[data-baseweb="select"] > div {
    min-height: 48px !important;
}

[data-testid="stSlider"] {
    padding-top: 0.15rem;
    padding-bottom: 0.35rem;
}

.scenario-section-note {
    background: linear-gradient(135deg,#F3F8FD,#EDF8F6);
    border: 1px solid #C9DDED;
    border-radius: 12px;
    padding: 10px 13px;
    color: #45647D;
    font-size: .84rem;
    line-height: 1.45;
    margin: 4px 0 14px 0;
}

.scenario-assumption-grid {
    border: 1px solid #C9DDED;
    background: rgba(255,255,255,.60);
    border-radius: 16px;
    padding: 12px 14px 4px 14px;
    box-shadow: 0 6px 18px rgba(30,79,122,.05);
    margin-bottom: 10px;
}

/* Make scenario headings slightly more compact and consistent */
.block-container h3 {
    margin-top: 1.15rem !important;
    margin-bottom: .55rem !important;
}

/* Neutralise overly aggressive red focus outlines on scenario select controls */
[data-baseweb="select"] > div:focus-within {
    border-color: #4F8CC9 !important;
    box-shadow: 0 0 0 2px rgba(79,140,201,.12) !important;
}

/* Scenario checkbox accent */
[data-testid="stCheckbox"] label {
    font-weight: 650;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<style>\n/* Optivolt accessible action controls; scoped to actual action widgets. */\n[data-testid="stApp"] :is([data-testid="stButton"],[data-testid="stDownloadButton"],[data-testid="stFormSubmitButton"]) button:not(:disabled):not([aria-disabled="true"]):is(#ov-contrast-override,button),\n[data-testid="stApp"] :is([data-testid="stButton"],[data-testid="stDownloadButton"],[data-testid="stFormSubmitButton"]) button:not(:disabled):not([aria-disabled="true"]):is(#ov-contrast-override,button) * {\n color:#ffffff!important;-webkit-text-fill-color:#ffffff!important;opacity:1!important;text-shadow:none!important;\n}\n[data-testid="stApp"] :is([data-testid="stButton"],[data-testid="stDownloadButton"],[data-testid="stFormSubmitButton"]) button:not(:disabled):not([aria-disabled="true"]):is(#ov-contrast-override,button) {\n background:#174b85!important;background-image:none!important;border:1px solid #174b85!important;filter:none!important;\n}\n[data-testid="stApp"] :is([data-testid="stButton"],[data-testid="stDownloadButton"],[data-testid="stFormSubmitButton"]) button:is(:disabled,[aria-disabled="true"]):is(#ov-contrast-override,button),\n[data-testid="stApp"] :is([data-testid="stButton"],[data-testid="stDownloadButton"],[data-testid="stFormSubmitButton"]) button:is(:disabled,[aria-disabled="true"]):is(#ov-contrast-override,button) * {\n color:#334155!important;-webkit-text-fill-color:#334155!important;opacity:1!important;text-shadow:none!important;\n}\n[data-testid="stApp"] :is([data-testid="stButton"],[data-testid="stDownloadButton"],[data-testid="stFormSubmitButton"]) button:is(:disabled,[aria-disabled="true"]):is(#ov-contrast-override,button) {\n background:#e2e8f0!important;background-image:none!important;border:1px solid #94a3b8!important;filter:none!important;box-shadow:none!important;\n}\n[data-testid="stApp"] .ov-model-summary:is(#ov-contrast-override,.ov-model-summary),\n[data-testid="stApp"] .ov-model-summary:is(#ov-contrast-override,.ov-model-summary) * {color:#f7faff!important;-webkit-text-fill-color:#f7faff!important;opacity:1!important;}\n[data-testid="stApp"] .ov-model-summary:is(#ov-contrast-override,.ov-model-summary) {background:#17365d!important;}\n[data-testid="stApp"] .ov-model-summary:is(#ov-contrast-override,.ov-model-summary) > div:nth-child(3) {background:#21466f!important;}\n[data-testid="stApp"] .ov-model-summary:is(#ov-contrast-override,.ov-model-summary) > div:nth-child(4) {color:#ffd28a!important;-webkit-text-fill-color:#ffd28a!important;}\n</style>', unsafe_allow_html=True)

# Authentication is enforced by the unified entry point before this module runs.
if not st.session_state.get("user") or not st.session_state.get("authenticated"):
    st.error("Sign in through the main Optivolt workspace.")
    st.stop()

# Registered-depot archive must never fall through to the bundled depot pipeline.
if (st.session_state.get("_optivolt_requested_section") == "📜 Archive History"
        and st.session_state.get("_optivolt_integrated_navigation")
        and st.session_state["current_depot"] not in REAL_DEPOTS):
    import depot_updates as _archive_dep
    import json as _archive_json
    _archive_target = st.session_state["current_depot"]
    st.sidebar.caption(f"Active depot: {_archive_target} (main sidebar selector)")
    st.title("📜 Archive History")
    st.caption(f"Selected depot: {_archive_target} · Saved historical evaluation")
    if _archive_target not in _archive_dep.visible_depots():
        st.warning("Selected depot is unavailable. Review Depot Setup.")
        st.stop()
    try:
        import long_term_lstm as _archive_long
        # Archive evidence is independent of inference artifact availability.
        _archive_root = _archive_dep.depot_dir(_archive_target)
        _archive_records = {"LSTM 1": {}, "LSTM 2": {}}
        _archive_issues = []
        for _family_name, _folder_name in (("LSTM 1", "versions"), ("LSTM 2", "long_versions")):
            for _path in sorted((_archive_root / _folder_name).glob("v*/metadata.json")):
                try:
                    _meta = _archive_json.loads(_path.read_text(encoding="utf-8"))
                    if _meta.get("depot") != _archive_target or _meta.get("version") != _path.parent.name:
                        _archive_issues.append(f"{_family_name} {_path.parent.name}: ownership or version mismatch")
                        continue
                    if not isinstance(_meta.get("candidate_metrics"), dict) or not _meta["candidate_metrics"]:
                        _archive_issues.append(f"{_family_name} {_path.parent.name}: evaluation metrics missing")
                        continue
                    _archive_records[_family_name][_path.parent.name] = _meta
                except (OSError, ValueError, AttributeError):
                    _archive_issues.append(f"{_family_name} {_path.parent.name}: unreadable metadata")
        _archive_families = [k for k,v in _archive_records.items() if v]
        st.caption("Archive reader: dual-model evaluation metadata")
        if not _archive_families:
            st.warning("No saved evaluation metadata was found for this depot in the current organisation storage. A model may have been trained previously but its files may no longer be present.")
            with st.expander("Archive storage diagnostics", expanded=True):
                for _label, _sub in (("LSTM 1", "versions"), ("LSTM 2", "long_versions")):
                    _dirs = [p for p in (_archive_root / _sub).glob("v*") if p.is_dir()]
                    st.write(f"{_label}: {len(_dirs)} version folders; {sum((p / 'metadata.json').is_file() for p in _dirs)} metadata files")
                st.write("Registered LSTM 1 version: " + str(_archive_dep.registry().get(_archive_target, {}).get("active", "Not recorded")))
                st.write("Registered LSTM 2 version: " + str(_archive_long.active_version(_archive_target)))
                for _issue in _archive_issues: st.write(_issue)
            st.info("Check Depot Setup and restore a saved model/data backup if files were lost. Retrain only if evaluation evidence cannot be recovered.")
            st.stop()
        _archive_family = st.radio("Forecasting model", _archive_families, horizontal=True, key=f"archive_family_v2_{_archive_target}")
        _archive_is_long = _archive_family == "LSTM 2"
        _archive_active = (_archive_long.active_version(_archive_target) if _archive_is_long else _archive_dep.registry().get(_archive_target, {}).get("active"))
        _archive_versions = sorted(_archive_records[_archive_family], key=lambda v: int(v[1:]) if v[1:].isdigit() else -1, reverse=True)
        _archive_version = st.selectbox("Saved evaluation version", _archive_versions, index=_archive_versions.index(_archive_active) if _archive_active in _archive_versions else 0, key=f"registered_archive_v2_{_archive_target}_{_archive_family}")
        _archive_meta = _archive_records[_archive_family][_archive_version]
        if _archive_issues:
            with st.expander("Other archive records requiring attention"):
                for _issue in _archive_issues: st.write(_issue)
        from html import escape as _ae
        _archive_count = _archive_meta.get("test_windows" if _archive_is_long else "heldout_rows")
        _archive_metrics = _archive_meta["candidate_metrics"]
        _archive_base = _archive_meta.get("baseline_metrics" if _archive_is_long else "previous_day_baseline_metrics") or {}
        _archive_basename = "30-day persistence" if _archive_is_long else "Previous-day baseline"
        def _archive_num(value):
            try:
                n = float(value)
                return n if np.isfinite(n) else None
            except (ValueError, TypeError):
                return None
        def _archive_fmt(value):
            n = _archive_num(value)
            return f"{n:,.3f}".rstrip("0").rstrip(".") if n is not None else "N/A"
        _archive_tiles = [("Model version", _archive_version), ("Activation status", "Registered active" if _archive_version == _archive_active else "Archived"), ("Held-out windows" if _archive_is_long else "Held-out observations", f"{int(_archive_count):,}" if _archive_count is not None else "Not recorded")]
        _archive_cards = ''.join(f'<div class="tile"><small>{_ae(str(k))}</small><strong style="color:#ffffff!important;-webkit-text-fill-color:#ffffff!important">{_ae(str(v))}</strong></div>' for k,v in _archive_tiles)
        _archive_rows = []
        for _k in dict.fromkeys([*_archive_metrics, *_archive_base]):
            _v = _archive_metrics.get(_k)
            _bv = _archive_base.get(_k)
            _archive_rows.append(f'<tr><td>{_ae(str(_k))}</td><td>{_archive_fmt(_v)}</td>' + (f'<td>{_archive_fmt(_bv)}</td>' if _archive_base else '') + '</tr>')
        _archive_date = _ae(str(_archive_meta.get('last_observation' if _archive_is_long else 'data_through', 'Not recorded')))
        _archive_improvements = []
        for _k in ("MAE (kW)", "RMSE (kW)"):
            _v, _bv = _archive_num(_archive_metrics.get(_k)), _archive_num(_archive_base.get(_k))
            if _v is not None and _bv is not None and _bv > 0:
                _change = 100 * (_bv - _v) / _bv
                _archive_improvements.append(f"{_k.split(' ')[0]}: {abs(_change):.1f}% {'lower' if _change >= 0 else 'higher'} than baseline")
        _archive_recall = _archive_num(_archive_metrics.get("Breach recall (%)"))
        if _archive_recall == 0:
            _archive_improvements.append("Breach recall: 0% — no successful breach detections recorded by this metric.")
        _archive_summary = _ae(" · ".join(_archive_improvements))
        _archive_head = f'<th>{_ae(_archive_basename)}</th>' if _archive_base else ''
        st.markdown(f'''<div class="ov-archive"><style>
        .ov-archive {{background:#102b50;border-radius:18px;padding:22px;margin:12px 0;color:#fff;font-family:Arial,sans-serif}}
        .ov-archive * {{box-sizing:border-box;opacity:1!important;-webkit-text-fill-color:currentColor!important}}
        .ov-archive h3 {{color:#9ce9e2!important;margin:0 0 12px;font-size:24px}}
        .ov-archive .tiles {{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:16px 0}}
        .ov-archive .tile {{background:#21466b;border-radius:12px;padding:16px;border-top:3px solid #35c4c7}}
        .ov-archive small {{display:block;color:#bce5ed!important;font-size:14px}}
        .ov-archive .tile strong {{display:block;color:#fff!important;-webkit-text-fill-color:#fff!important;font-size:23px;margin-top:8px}}
        .ov-archive p {{color:#dce8f5!important;margin:12px 0}}
        .ov-archive table {{width:100%;border-collapse:collapse;background:#173858;border:0!important;font-size:15px}}
        .ov-archive th,.ov-archive td {{padding:12px!important;border:0!important;border-bottom:1px solid #365573!important;color:#fff!important;text-align:left}}
        .ov-archive th {{background:#21466b;color:#a5e8e3!important}}
        .ov-archive tr:nth-child(even) td {{background:#1c4062}}
        .ov-archive td:not(:first-child) {{font-variant-numeric:tabular-nums}}
        </style><div role="heading" aria-level="3" style="color:#9ce9e2!important;-webkit-text-fill-color:#9ce9e2!important;font-size:24px;font-weight:750;margin:0 0 12px">Archived model evaluation</div><p>{_ae(_archive_target)} · {_ae(_archive_family)}</p><div class="tiles">{_archive_cards}</div><p>Historical data through: {_archive_date}</p><div role="heading" aria-level="3" style="color:#9ce9e2!important;-webkit-text-fill-color:#9ce9e2!important;font-size:24px;font-weight:750;margin:16px 0 12px">Saved historical evaluation</div><div style="overflow-x:auto"><table><thead><tr><th>Criterion</th><th>{_ae(_archive_family)}</th>{_archive_head}</tr></thead><tbody>{''.join(_archive_rows)}</tbody></table></div><p>N/A = unavailable or undefined in saved evaluation.</p><p>{_archive_summary}</p></div>''', unsafe_allow_html=True)
        st.caption("Saved training-time metrics only. Individual timestamped predictions and residuals are not stored by this model version. No other depot's data is substituted.")
    except Exception as _archive_exc:
        st.error(f"Archive unavailable for {_archive_target}: {_archive_exc}")
    st.stop()

def _registered_card_grid(title, subtitle, tiles, performance=False):
    _columns = "repeat(auto-fit,minmax(min(100%,240px),1fr))" if title == "Capacity Outlook" else "repeat(auto-fit,minmax(190px,1fr))"
    _cards = "".join(f'<div style="background:#21466b;border-radius:12px;padding:16px;min-width:0"><div style="color:#a5e8e3!important;-webkit-text-fill-color:#a5e8e3!important;font-size:14px">{_html_escape(str(label))}</div><div style="color:#fff!important;-webkit-text-fill-color:#fff!important;font-size:26px;font-weight:750;margin:6px 0">{_html_escape(str(value))}</div><div style="color:#dce8f5!important;-webkit-text-fill-color:#dce8f5!important;font-size:13px">{_html_escape(str(detail))}</div></div>' for label,value,detail in tiles)
    if performance or title == "Shared Demand Prediction baseline":
        from streamlit.components.v1 import html as _registered_frame
        # Isolate card colours from application-wide Streamlit CSS.
        _document = f'''<!doctype html><html><head><meta name="viewport" content="width=device-width,initial-scale=1"><style>
        * {{box-sizing:border-box}} body {{margin:0;font-family:Arial,sans-serif;background:transparent;color:#fff}} 
        .ov-grid {{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}}
        @media(max-width:540px) {{.ov-grid {{grid-template-columns:repeat(3,minmax(0,1fr))}}}}
        .ov-grid > div {{overflow-wrap:anywhere}}
        </style></head><body><div style="background:#102b50;border-radius:16px;padding:20px"><div style="color:#8ee8de!important;-webkit-text-fill-color:#8ee8de!important;font-size:23px;font-weight:750">{_html_escape(title)}</div><div style="color:#dce8f5!important;-webkit-text-fill-color:#dce8f5!important;margin:8px 0 16px">{_html_escape(subtitle)}</div><div class="ov-grid">{_cards}</div></div></body></html>'''
        _rows = (len(tiles) + 1) // 2
        _registered_frame(_document, height=(170 + 155 * ((len(tiles) + 2) // 3)) if performance else 300, scrolling=False)
        return
    st.markdown(f'<div class="ov-registered-card" style="background:#102b50;border-radius:16px;padding:20px;margin:12px 0"><div style="color:#8ee8de!important;-webkit-text-fill-color:#8ee8de!important;font-size:23px;font-weight:750">{_html_escape(title)}</div><div style="color:#dce8f5!important;-webkit-text-fill-color:#dce8f5!important;margin:8px 0 16px">{_html_escape(subtitle)}</div><div style="display:grid;grid-template-columns:{_columns};gap:12px">{_cards}</div></div><style>[data-testid="stApp"] .ov-registered-card div {{opacity:1!important;}}</style>', unsafe_allow_html=True)

# Registered-depot performance uses saved depot-specific evaluation evidence.
if (st.session_state.get("_optivolt_requested_section") == "⚙️ Model Performance"
        and st.session_state.get("_optivolt_integrated_navigation")
        and st.session_state["current_depot"] not in REAL_DEPOTS):
    import depot_updates as _perf_dep
    import json as _perf_json
    _target = st.session_state["current_depot"]
    st.title(f"Model Performance · {_target}")
    if _target not in _perf_dep.visible_depots():
        st.warning("The selected depot is not available. Review Depot Setup.")
        st.stop()
    try:
        _record = _perf_dep.registry().get(_target, {})
        _active = _record.get("active", "Not activated")
        import long_term_lstm as _perf_long
        _family = st.radio("Forecasting model", ["LSTM 1", "LSTM 2"], horizontal=True, key=f"perf_family_{_target}")
        _is_long = _family == "LSTM 2"
        if _is_long: _active = _perf_long.active_version(_target)
        _versions = _perf_long.evaluation_versions(_target) if _is_long else _perf_dep.available_versions(_target)
        _cap, _warn = _perf_dep.configured_thresholds(_target)
        st.caption(f"Selected depot: {_target} · Active model: {_active} · Current planning threshold: {_cap:g} kW")
        if not _versions:
            st.info("No saved depot-specific training evaluation is available. Train and evaluate a model in Depot Setup. No other depot's results are substituted.")
            st.stop()
        _version = st.selectbox("Saved evaluation version", _versions,
            index=_versions.index(_active) if _active in _versions else 0,
            key=f"registered_performance_version_{_target}_{_family}")
        _meta_path = _perf_dep.depot_dir(_target) / ("long_versions" if _is_long else "versions") / _version / "metadata.json"
        if not _meta_path.is_file():
            st.info("No saved held-out evaluation metadata is available for this model version.")
            st.stop()
        _meta = _perf_json.loads(_meta_path.read_text(encoding="utf-8"))
        if _meta.get("depot") != _target or not _meta.get("candidate_metrics"):
            st.warning("Verified evaluation results for this depot and version are unavailable.")
            st.stop()
        _rows = [{"Model": f"{_family} {_version}", **_meta["candidate_metrics"]}]
        for _label, _key in [("Previous active model", "previous_active_metrics"),
                             ("30-day persistence" if _is_long else "Previous-day baseline", "baseline_metrics" if _is_long else "previous_day_baseline_metrics")]:
            if _meta.get(_key):
                _rows.append({"Model": _label, **_meta[_key]})
        _results = pd.DataFrame(_rows)
        st.markdown("### Saved held-out evaluation results")
        st.caption("Recorded at training time; changing the current capacity does not recalculate these saved breach metrics. No retraining occurs on this page.")
        _candidate = _meta["candidate_metrics"]
        _baseline = _meta.get("baseline_metrics" if _is_long else "previous_day_baseline_metrics") or {}
        def _saved_number(record, key):
            try:
                v = float(record.get(key))
                return v if np.isfinite(v) else None
            except (TypeError, ValueError):
                return None
        _tiles = []
        _criteria = [("MAE (kW)", "MAE", " kW", False), ("RMSE (kW)", "RMSE", " kW", False), ("R²", "R²", "", True), ("Breach recall (%)", "Breach recall", "%", True), ("False alarm ratio (%)", "False alarm ratio", "%", False), ("F1-score", "F1-score", "", True), ("Balanced accuracy (%)", "Balanced accuracy", "%", True), ("Peak-demand MAE (kW)", "Peak-demand MAE", " kW", False), ("Training duration (s)", "Training duration", " s", False)]
        for _metric, _label, _unit, _higher in _criteria:
            _v = _saved_number(_candidate, _metric)
            _base = _saved_number(_baseline, _metric)
            _digits = 1 if _unit == "%" else 3
            _value = f"{_v:.{_digits}f}{_unit}" if _v is not None else "Not recorded"
            _detail = f"Baseline: {_base:.{_digits}f}{_unit}" if _base is not None else "Saved held-out evaluation"
            if _metric in ("MAE (kW)", "RMSE (kW)") and _v is not None and _base is not None and _base > 0:
                _change = 100 * (_base - _v) / _base
                _detail += f" · {abs(_change):.1f}% {'lower' if _change >= 0 else 'higher'} error"
            _tiles.append((_label, _value, _detail))
        _registered_card_grid("Held-out model evaluation", f"{_target} · {_family} {_version} · " + ("Direct 30-day prediction" if _is_long else "One-step prediction"), _tiles, performance=True)
        _score = _results.set_index("Model").T.reset_index().rename(columns={"index":"Evaluation criterion"})
        _directions = {m: (1 if higher else -1) for m, _, _, higher in _criteria}
        _directions.update({"Breach precision (%)": 1, "Specificity (%)": 1})
        _score_html = []
        for _, _row in _score.iterrows():
            _metric = str(_row.iloc[0])
            _vals = [_saved_number({"v": v}, "v") for v in _row.iloc[1:]]
            _direction = _directions.get(_metric)
            _finite = [v for v in _vals if v is not None]
            _best = (max(_finite) if _direction == 1 else min(_finite)) if _direction and len(_finite) > 1 else None
            if _metric == "Mean bias error (kW)" and len(_finite) > 1:
                _best = min(_finite, key=abs)
            _cells = []
            for _v, _raw in zip(_vals, _row.iloc[1:]):
                _winner = _best is not None and _v is not None and np.isclose(_v, _best)
                _display = "N/A" if _v is None else (f"{_v:,.0f}" if _metric == "Observations" else f"{_v:.1f}" if "(%)" in _metric else f"{_v:.3f}")
                _cells.append(f'<td class="{"best" if _winner else ""}">{_html_escape(_display)}</td>')
            _score_html.append(f'<tr><td>{_html_escape(_metric)}</td>{"".join(_cells)}</tr>')
        _headers = "".join(f'<th>{_html_escape(str(c))}</th>' for c in _score.columns)
        _insights = []
        for _metric in ("MAE (kW)", "RMSE (kW)"):
            _v, _b = _saved_number(_candidate, _metric), _saved_number(_baseline, _metric)
            if _v is not None and _b is not None and _b > 0:
                _change = 100 * (_b - _v) / _b
                _insights.append(f"{_metric}: {abs(_change):.1f}% {'lower' if _change >= 0 else 'higher'} than persistence.")
        _specificity = _saved_number(_candidate, "Specificity (%)")
        _recall = _saved_number(_candidate, "Breach recall (%)")
        if _recall is not None:
            _insights.append(f"Breach recall: {_recall:.1f}%.")
        if _specificity is not None:
            _insights.append(f"Specificity: {_specificity:.1f}%." + (" The saved specificity indicates no successful identification of non-breach intervals; check class counts before interpreting." if _specificity == 0 else ""))
        st.markdown(f'''<div class="ov-score"><style>
        .ov-score {{background:#102b50;color:white;border-radius:18px;padding:22px;margin:12px 0;font-family:Arial,sans-serif}}
        .ov-score * {{box-sizing:border-box;opacity:1!important;-webkit-text-fill-color:currentColor!important}}
        .ov-score h3 {{color:#9ce9e2!important;margin:0 0 14px;font-size:23px}}
        .ov-score table {{width:100%;border-collapse:collapse;background:#173858;font-size:15px}}
        .ov-score th,.ov-score td {{padding:12px!important;border:0!important;border-bottom:1px solid #365573!important;color:#fff!important;text-align:left}}
        .ov-score th {{background:#21466b;color:#a5e8e3!important}}
        .ov-score tr:nth-child(even) td {{background:#1c4062}}
        .ov-score td.best {{color:#a7f3d0!important;font-weight:700;background:#164e50!important}}
        .ov-score p {{color:#dce8f5!important;margin:12px 0}}
        </style><h3>Model comparison scorecard</h3><div style="overflow-x:auto"><table><thead><tr>{_headers}</tr></thead><tbody>{"".join(_score_html)}</tbody></table></div><p>Green = best available comparable result. N/A = unavailable or undefined.</p><div style="background:#21466b;border-radius:12px;padding:16px"><h3>Performance interpretation</h3><p>{_html_escape(" ".join(_insights) or "No comparable metrics available.")}</p></div></div>''', unsafe_allow_html=True)
        st.markdown("#### Model comparison charts")
        with st.expander("Detailed model comparison charts", expanded=False):
            _chart_metrics = [m for m in ("MAE (kW)", "RMSE (kW)", "R²", "Breach recall (%)", "False alarm ratio (%)", "F1-score", "Balanced accuracy (%)", "Peak-demand MAE (kW)", "Training duration (s)") if m in _results and _results[m].notna().any()]
            for _start in range(0, len(_chart_metrics), 2):
                for _col, _metric in zip(st.columns(2), _chart_metrics[_start:_start+2]):
                    with _col:
                        _plot = _results[["Model", _metric]].copy()
                        _plot[_metric] = pd.to_numeric(_plot[_metric], errors="coerce")
                        _plot = _plot.dropna()
                        _fig = go.Figure(go.Bar(x=_plot["Model"], y=_plot[_metric], marker_color=["#0F827F" if str(n).startswith("LSTM ") else "#64748B" if n == "Previous-day baseline" else "#2563EB" for n in _plot["Model"]], text=[f"{v:.3g}" for v in _plot[_metric]], textposition="outside", cliponaxis=False))
                        _fig.update_layout(title=_metric, height=300, margin=dict(l=45,r=20,t=55,b=65), paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF", font=dict(color="#172033"), yaxis=dict(rangemode="tozero",gridcolor="#E2E8F0"), xaxis=dict(tickfont=dict(size=11)))
                        st.plotly_chart(_fig, use_container_width=True, config={"displayModeBar":False})
        if _is_long:
            st.caption(f"Direct 30-day held-out evaluation · {_meta.get('test_windows', 'Unknown')} test windows. Overlapping windows count forecast instances, not unique readings. Peak-demand MAE uses actual intervals at or above the training capacity. Missing metrics are not inferred.")
        else:
            st.caption("Saved one-step evaluation results, not validated multi-day forecasts. Missing metrics are not inferred.")
    except Exception as _exc:
        st.error(f"Model Performance unavailable for {_target}: {_exc}")
    st.stop()

with st.sidebar:
    st.markdown(
        f"""
        <div style="
            margin:2px 0 16px 0;
            padding:15px 15px 14px;
            border:1px solid rgba(148,163,184,.16);
            border-radius:15px;
            background:linear-gradient(135deg,rgba(37,99,235,.16),rgba(20,184,166,.08));
            box-shadow:0 12px 28px rgba(2,6,23,.12);">
            <div style="color:#5EEAD4;font-size:.68rem;font-weight:800;letter-spacing:.08em;text-transform:uppercase;margin-bottom:5px;">
                {st.session_state.get('portal_title', 'Optivolt EV Depot Intelligence Portal')}
            </div>
            <div style="color:#FFFFFF;font-size:1.02rem;font-weight:800;line-height:1.2;margin-bottom:6px;">
                {st.session_state['org_name']}
            </div>
            <div style="color:#BFD0E2;font-size:.76rem;line-height:1.35;">
                UK Power Networks Optimise Prime
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    # Built-in project depots are protected; uploaded depots are appended.
    uploaded_registry = st.session_state.get("uploaded_depots_registry", {})
    _planning_registered = False
    if (st.session_state.get("_optivolt_requested_section") == "🚗 Scenario Analysis"
            and st.session_state.get("_optivolt_integrated_navigation")
            and st.session_state["current_depot"] not in REAL_DEPOTS):
        import depot_updates as _planning_dep
        _target = st.session_state["current_depot"]
        if _target not in _planning_dep.visible_depots():
            st.error(f"Selected depot {_target} is not available for planning.")
            st.stop()
        try:
            _path = _planning_dep.data_path(_target)
            if _path is None or not _path.is_file():
                raise ValueError("Upload historical readings before planning.")
            _capacity, _warning = _planning_dep.configured_thresholds(_target)
            uploaded_registry = {_target: {"data_file": str(_path), "capacity_kw": _capacity, "warning_kw": _warning}}
            _planning_registered = True
        except Exception as _exc:
            st.error(f"Planning unavailable for {_target}: {_exc}")
            st.stop()
    uploaded_depot_names = sorted(uploaded_registry.keys())
    depot_options = REAL_DEPOTS.copy() + [
        name for name in uploaded_depot_names if name not in REAL_DEPOTS
    ]

    if st.session_state["current_depot"] not in depot_options:
        st.session_state["current_depot"] = "Bexleyheath"

    if st.session_state.get("_optivolt_integrated_navigation", False):
        selected_depot = st.session_state["current_depot"]
        st.caption(f"Active depot: {selected_depot} (main sidebar selector)")
    else:
        current_index = depot_options.index(st.session_state["current_depot"])
        selected_depot = st.selectbox(
            "Select Active Depot Node:", depot_options, index=current_index,
        )

    if selected_depot in uploaded_registry:
        st.caption(f"Uploaded depot active: {selected_depot}")

    horizon_options = [2, 4, 6, 12, 24, 48, 72, 168, 336, 720]

    st.selectbox(
        "Forecast Horizon:",
        horizon_options,
        format_func=lambda h: f"{h // 24} days" if h >= 168 else f"{h} hours",
        help="Choose how many hours of the recursive LSTM forecast to display.",
        key="forecast_horizon_selector",
        on_change=_request_horizon_from_sidebar,
    )

    st.markdown(
        f"""
        <div class="ov-sidebar-status-pill">
            Active horizon: <strong>{st.session_state['forecast_horizon']} hours</strong>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if selected_depot != st.session_state["current_depot"]:
        st.session_state["current_depot"] = selected_depot

    if selected_depot in DEPOT_CAPACITY_KW:
        st.session_state["uploaded_df"] = None
        st.session_state["uploaded_depot_name"] = None
        st.session_state["uploaded_capacity_kw"] = None

        depot_override = st.session_state.get("depot_threshold_overrides", {}).get(
            selected_depot
        )

        if depot_override:
            st.session_state["grid_limit"] = float(depot_override["capacity_kw"])
            st.session_state["warn_threshold"] = float(depot_override["warning_kw"])
        else:
            st.session_state["grid_limit"] = float(DEPOT_CAPACITY_KW[selected_depot])
            st.session_state["warn_threshold"] = round(
                WARNING_ALPHA * float(DEPOT_CAPACITY_KW[selected_depot]), 1
            )
    elif selected_depot in uploaded_registry:
        selected_meta = uploaded_registry[selected_depot]
        selected_uploaded_df = load_uploaded_depot_dataframe(
            selected_depot,
            uploaded_registry,
        )
        if selected_uploaded_df is None:
            st.error(
                f"Stored telemetry for {selected_depot} could not be loaded."
            )
            st.stop()

        st.session_state["uploaded_df"] = selected_uploaded_df
        st.session_state["uploaded_depot_name"] = selected_depot
        st.session_state["uploaded_capacity_kw"] = float(
            selected_meta["capacity_kw"]
        )
        st.session_state["grid_limit"] = float(
            selected_meta["capacity_kw"]
        )
        st.session_state["warn_threshold"] = float(
            selected_meta.get(
                "warning_kw",
                round(WARNING_ALPHA * float(selected_meta["capacity_kw"]), 1),
            )
        )
    st.markdown("---")
    # The integrated application supplies first-class Optivolt navigation pages.
    # A standalone launch still displays the original navigation selector.
    _optivolt_navigation = ["🏠 Home / Overview", "🏢 Depots Setup", "📊 Upload Depot Data", "📈 Demand Forecast", "🚗 Scenario Analysis", "⚙️ Model Performance", "🚨 System Alerts", "📋 Reports", "📜 Archive History", "⚙️ Settings / Admin"]
    if st.session_state.get("_optivolt_integrated_navigation", False):
        nav_selection = st.session_state.get("_optivolt_requested_section", _optivolt_navigation[0])
        if nav_selection not in _optivolt_navigation:
            nav_selection = _optivolt_navigation[0]
        pass  # Main application already provides the page navigation and label.
    else:
        nav_selection = st.radio("Navigation Menu:", _optivolt_navigation)

try:
    with st.spinner(f"Preparing {st.session_state['current_depot']} forecast from real Optimise Prime data..."):
        active_uploaded_df = (
            st.session_state.get("uploaded_df")
            if st.session_state["current_depot"]
            in uploaded_registry
            else None
        )

        active_pipeline_in_session = (
            st.session_state.get("active_uploaded_pipeline")
            if (
                active_uploaded_df is not None
                and st.session_state.get("active_uploaded_pipeline_depot")
                == st.session_state["current_depot"]
            )
            else None
        )

        if active_pipeline_in_session is not None and not _planning_registered:
            pipeline = dict(active_pipeline_in_session)
            requested_horizon = int(st.session_state["forecast_horizon"])
            current_pipeline_horizon = int(
                pipeline.get("metadata", {}).get("forecast_horizon_hours", requested_horizon)
            )
            if current_pipeline_horizon != requested_horizon:
                # Keep already-produced horizons within this browser session.
                # Retraining replaces active_uploaded_pipeline and clears this cache.
                forecast_cache_key = (
                    st.session_state["current_depot"],
                    id(active_pipeline_in_session["model"]),
                )
                cache = st.session_state.setdefault("_uploaded_horizon_cache", {})
                if cache.get("identity") != forecast_cache_key:
                    cache.clear()
                    cache["identity"] = forecast_cache_key
                if requested_horizon not in cache:
                    cache[requested_horizon] = _forecast_with_60_day_context(
                        pipeline["model"], pipeline["history"],
                        pipeline["feature_cols"], requested_horizon,
                    )
                refreshed_times, refreshed_forecast = cache[requested_horizon]
                pipeline["future_times"] = refreshed_times
                pipeline["future_forecast"] = refreshed_forecast
                pipeline["metadata"] = dict(pipeline["metadata"])
                pipeline["metadata"]["forecast_horizon_hours"] = requested_horizon
        else:
            if st.session_state["current_depot"] not in REAL_DEPOTS:
                # A newly uploaded depot must be able to open planning without
                # being redirected to Bexleyheath. Keep its readings/capacity.
                if nav_selection == "⚙️ Model Performance":
                    _depot = st.session_state["current_depot"]
                    st.title(f"Model Performance · {_depot}")
                    _optivolt_info_cards([("SELECTED DEPOT", _depot),
                        ("EVALUATION", "Not yet evaluated"),
                        ("MODEL SOURCE", "No native saved LSTM"),
                        ("RESULTS", "No held-out scores")])
                    _optivolt_result_card("No verified model evaluation",
                        f"There are no verified held-out model results for {_depot}. Results from another depot must not be presented as this depot's accuracy.",
                        "Use the depot's own readings to train and evaluate the four models. A borrowed model must be evaluated on this depot's held-out readings before scores can be shown.", "warning")
                    st.info("Open the depot-specific training workflow to create and save evaluation evidence. Minimum eligible training observations: 1,000.")
                    st.stop()
                if nav_selection == "🚗 Scenario Analysis":
                    _depot = st.session_state["current_depot"]
                    st.title("🚗 Fleet Growth & Capacity Planning")
                    st.caption(f"Selected depot: {_depot}. Planning uses only {_depot}'s uploaded demand history.")
                    if active_uploaded_df is None or active_uploaded_df.empty:
                        st.warning("This depot has no saved readings. Upload data before planning.")
                        st.stop()
                    _observations = (_planning_dep._regular(_planning_dep.observations(_depot))
                                     if _planning_registered else _standardise_input(active_uploaded_df)["Demand_kW"].sort_index().dropna())
                    _observations = _observations[~_observations.index.duplicated(keep="last")]
                    _cap = float(st.session_state["grid_limit"])
                    st.markdown("### Depot Data & Forecasting Model")
                    _optivolt_info_cards([("SELECTED DEPOT", _depot),
                        ("HISTORICAL READINGS", f"{len(_observations):,}"),
                        ("GRID CAPACITY", f"{_cap:.1f} kW"),
                        ("MODEL STATUS", "Saved baseline" if _planning_registered else "Source required")])
                    import long_term_lstm as _planning_long
                    _native = _planning_registered and (all(p.is_file() for p in _planning_dep.active_paths(_depot)) or _planning_long.model_available(_depot))
                    if _planning_registered and not _native:
                        st.warning("No active saved LSTM is available for this depot. Activate a compatible model in Depot Setup before planning.")
                        st.stop()
                    if _native:
                        st.caption(f"Historical data: uploaded readings for {_depot} · Model: active saved LSTM for {_depot} (may be transferred).")
                    else:
                        st.warning("No active LSTM has been trained for this depot. Choose a saved source model explicitly to generate a transfer forecast.")
                    _sources = [
                        _name for _name in sorted(set(REAL_DEPOTS) | set(st.session_state.get("uploaded_depots_registry", {})))
                        if _name != _depot
                        and (MODEL_DIR / f"{_model_slug(_name)}.keras").is_file()
                        and (MODEL_DIR / f"{_model_slug(_name)}_scalers.npz").is_file()
                    ]
                    _source = _depot if _native else st.selectbox("Borrow a saved LSTM trained on", ["Select a source depot"] + _sources,
                                           key="uploaded_planning_source")
                    _future_start = None
                    _shared_result = None
                    if _native:
                        import forecast_results_store as _shared_store
                        try:
                            _payload = _shared_store.load(_depot)
                            if not _payload:
                                raise ValueError("No saved forecast exists for this depot.")
                            _long_baseline = str(_payload.get("model", "")).startswith("LSTM 2")
                            _baseline_revision = _planning_long.artifact_revision(_depot) if _long_baseline else _planning_dep.model_revision(_depot)
                            if (_payload.get("model_revision") != list(_baseline_revision)
                                    or _payload.get("dataset_revision") != list(_planning_dep.dataset_revision(_depot))):
                                raise ValueError("The saved forecast predates this model or data revision, or has no revision metadata.")
                            _times = pd.DatetimeIndex(pd.to_datetime(_payload["timestamps"], errors="raise"))
                            _values = np.asarray(_payload["demand_kw"], dtype=float)
                            if len(_times) < 8 or len(_times) != len(_values) or _values.ndim != 1:
                                raise ValueError("Saved forecast has insufficient intervals or mismatched timestamps and demand values.")
                            if _times.hasnans or not _times.is_unique:
                                raise ValueError("Saved forecast contains missing or duplicate timestamps.")
                            if not np.isfinite(_values).all():
                                raise ValueError("Saved forecast contains non-finite demand values.")
                            # Compare timedeltas directly: pandas datetime storage may use us or ns.
                            _steps = _times[1:] - _times[:-1]
                            _bad_steps = np.flatnonzero(_steps != pd.Timedelta(minutes=SAMPLING_MINUTES))
                            if len(_bad_steps):
                                _i = int(_bad_steps[0])
                                raise ValueError(f"Saved forecast has {len(_bad_steps)} irregular intervals; first: {_times[_i]} to {_times[_i+1]} (expected 15 minutes).")
                            _hours = len(_times) * SAMPLING_MINUTES / 60
                            _ref = _shared_store.forecast_reference(_payload)
                            _shared_result = {"depot": _depot, "source": _source, "hours": _hours,
                                "future_start": str(_future_start), "source_artifacts": _baseline_revision,
                                "times": _times, "values": _values, "history_end": str(_observations.index.max()),
                                "history_fingerprint": hashlib.sha256(pd.util.hash_pandas_object(_observations, index=True).values.tobytes()).hexdigest(),
                                "forecast_reference": _ref}
                        except (OSError, ValueError, TypeError, KeyError) as _exc:
                            st.info(f"{_exc} Open Demand Prediction, select this depot and generate a forecast before planning.")
                            st.stop()
                        st.markdown("### Step 1 — Saved baseline forecast")
                        _registered_card_grid("Shared Demand Prediction baseline", f"{_depot} · {_payload.get('model', 'Saved forecast')}", [("Forecast duration", f"{_hours:g} hours", f"{len(_times)} readings"), ("Baseline peak", f"{np.max(_values):.2f} kW", "Unchanged saved forecast"), ("Model version", str(_payload.get('model_version', 'active')), f"Reference: {_ref}")], performance=True)
                        st.caption(f"Forecast window: {_times[0]:%d %b %Y %H:%M} to {(_times[-1]+pd.Timedelta(minutes=SAMPLING_MINUTES)):%d %b %Y %H:%M} (end exclusive). To change dates or duration, generate a new forecast in Demand Prediction.")
                    else:
                        _hours = st.selectbox("Forecast duration", [24, 48, 72, 168, 336, 720], key="uploaded_planning_hours", format_func=lambda n: f"{n} hours")
                    st.markdown("### Step 2 — Apply planning conditions")
                    st.caption("These adjustments apply to the selected depot's baseline forecast. They do not retrain the LSTM.")
                    _preset = st.selectbox("Planning preset", ["Custom", "No operational changes", "Fleet expansion", "Managed charging"], key="uploaded_plan_preset")
                    _preset_values = {"Custom": (20, 0, 0, 0, 0, 0), "No operational changes": (0, 0, 0, 0, 0, 0), "Fleet expansion": (40, 0, 15, 0, 0, 0), "Managed charging": (20, 0, 0, 20, 30, 2)}
                    _pg, _pf, _pc, _pr, _pflex, _pshift = _preset_values[_preset]
                    st.markdown("""<style>
                    .st-key-ov_registered_growth, .st-key-ov_registered_flexibility {
                      background:#102B50 !important; border:1px solid #315578 !important;
                      border-radius:16px !important; padding:18px 20px !important;
                      box-shadow:0 8px 20px rgba(16,43,80,.12);
                    }
                    .st-key-ov_registered_growth label p, .st-key-ov_registered_flexibility label p,
                    .st-key-ov_registered_growth [data-testid="stMarkdownContainer"] p,
                    .st-key-ov_registered_flexibility [data-testid="stMarkdownContainer"] p {
                      color:#FFFFFF !important;
                    }
                    .st-key-ov_registered_growth h4, .st-key-ov_registered_flexibility h4 {color:#8EE8DE !important;}
                    /* Contrast only: widget labels, slider values, checkbox captions and help icons. */
                    .st-key-ov_registered_growth [data-testid="stWidgetLabel"],
                    .st-key-ov_registered_flexibility [data-testid="stWidgetLabel"],
                    .st-key-ov_registered_growth [data-testid="stWidgetLabel"] *,
                    .st-key-ov_registered_flexibility [data-testid="stWidgetLabel"] *,
                    .st-key-ov_registered_growth [data-testid="stSlider"] [data-testid="stTickBar"] *,
                    .st-key-ov_registered_flexibility [data-testid="stSlider"] [data-testid="stTickBar"] *,
                    .st-key-ov_registered_growth [data-testid="stSlider"] [data-testid="stThumbValue"],
                    .st-key-ov_registered_flexibility [data-testid="stSlider"] [data-testid="stThumbValue"],
                    .st-key-ov_registered_growth [data-testid="stCheckbox"] label,
                    .st-key-ov_registered_flexibility [data-testid="stCheckbox"] label,
                    .st-key-ov_registered_growth [data-testid="stCheckbox"] label *,
                    .st-key-ov_registered_flexibility [data-testid="stCheckbox"] label * {
                      color:#FFFFFF !important;
                      -webkit-text-fill-color:#FFFFFF !important;
                      opacity:1 !important;
                    }
                    .st-key-ov_registered_growth [data-testid="stSlider"] [data-baseweb="slider"] *,
                    .st-key-ov_registered_flexibility [data-testid="stSlider"] [data-baseweb="slider"] * {
                      --text-color:#FFFFFF;
                      color:#FFFFFF !important;
                      -webkit-text-fill-color:#FFFFFF !important;
                    }
                    .st-key-ov_registered_growth [data-testid="stSlider"],
.st-key-ov_registered_growth [data-testid="stSlider"] div,
.st-key-ov_registered_growth [data-testid="stSlider"] span,
.st-key-ov_registered_growth [data-testid="stSlider"] [role="slider"],
.st-key-ov_registered_growth [data-testid="stSlider"] [role="slider"] *,
.st-key-ov_registered_growth [data-testid="stSlider"] [data-testid="stThumbValue"] *,
.st-key-ov_registered_flexibility [data-testid="stSlider"],
.st-key-ov_registered_flexibility [data-testid="stSlider"] div,
.st-key-ov_registered_flexibility [data-testid="stSlider"] span,
.st-key-ov_registered_flexibility [data-testid="stSlider"] [role="slider"],
.st-key-ov_registered_flexibility [data-testid="stSlider"] [role="slider"] *,
.st-key-ov_registered_flexibility [data-testid="stSlider"] [data-testid="stThumbValue"] * { color:#FFFFFF !important; -webkit-text-fill-color:#FFFFFF !important; opacity:1 !important; --text-color:#FFFFFF !important; }
.st-key-ov_registered_growth [data-testid="stTooltipIcon"] svg,
                    .st-key-ov_registered_flexibility [data-testid="stTooltipIcon"] svg,
                    .st-key-ov_registered_growth [data-testid="stWidgetLabel"] svg,
                    .st-key-ov_registered_flexibility [data-testid="stWidgetLabel"] svg {
                      color:#8EE8DE !important;
                      stroke:#8EE8DE !important;
                      opacity:1 !important;
                    }
                    /* Keep light input/select controls dark-on-light. */
                    .st-key-ov_registered_growth input,
                    .st-key-ov_registered_flexibility input,
                    .st-key-ov_registered_growth [data-baseweb="select"] *,
                    .st-key-ov_registered_flexibility [data-baseweb="select"] * {
                      color:#102B50 !important;
                      -webkit-text-fill-color:#102B50 !important;
                    }
                    </style>""", unsafe_allow_html=True)
                    _left, _right = st.columns(2, gap="medium")
                    with _left:
                        with st.container(key="ov_registered_growth"):
                            st.markdown("#### Demand & Site Growth")
                            _growth = st.slider("Fleet / charging demand growth (%)", 0, 200, _pg, 5, key="uploaded_planning_growth")
                            _fixed = st.number_input("Additional fixed site load (kW)", 0.0, 1000.0, float(_pf), 0.5, key="uploaded_planning_fixed")
                            _coincidence = st.slider("Peak charging coincidence uplift (%)", 0, 100, _pc, 5, key="uploaded_planning_coincidence")
                            _reduction = st.slider("Managed charging reduction (%)", 0, 60, _pr, 5, key="uploaded_planning_reduction")
                    with _right:
                        with st.container(key="ov_registered_flexibility"):
                            st.markdown("#### Flexibility, Events & Peak Management")
                            _flexible = st.slider("Flexible charging available (%)", 0, 100, _pflex, 5, key="uploaded_planning_flexible")
                            _shift = st.selectbox("Charging time shift (hours)", [0.0, 0.5, 1.0, 2.0, 4.0], index=[0.0, 0.5, 1.0, 2.0, 4.0].index(float(_pshift)), key="uploaded_planning_shift")
                            _surge_enabled = st.checkbox("Add temporary charging surge", key="uploaded_planning_surge_enabled")
                            _surge_start = st.number_input("Surge starts after (hours)", 0.0, float(_hours)-0.25, min(2.0, float(_hours)-0.25), 0.5, disabled=not _surge_enabled, key="uploaded_planning_surge_start")
                            _surge_duration = st.number_input("Surge duration (hours)", 0.25, float(_hours), 1.0, 0.25, disabled=not _surge_enabled, key="uploaded_planning_surge_duration")
                            _surge_uplift = st.slider("Temporary surge uplift (%)", 0, 150, 25, 5, disabled=not _surge_enabled, key="uploaded_planning_surge_uplift")
                            _cap_enabled = st.checkbox("Apply peak-period load cap", key="uploaded_planning_cap_enabled")
                            _load_cap = st.number_input("Load cap (kW)", 0.1, max(0.1, _cap), max(0.1, _cap), 0.5, disabled=not _cap_enabled, key="uploaded_planning_load_cap")
                    _interval = pd.Timedelta(minutes=SAMPLING_MINUTES)
                    _valid_seed = len(_observations) >= LSTM_LOOKBACK and bool(np.all(
                        (_observations.index[-LSTM_LOOKBACK+1:] - _observations.index[-LSTM_LOOKBACK:-1]) == _interval))
                    if _native and _future_start is not None:
                        try:
                            _planning_dep._windows(_observations)
                            _valid_seed = True
                        except ValueError:
                            _valid_seed = False
                    if not _valid_seed and not _native:
                        st.warning("The latest 24-hour input window is incomplete after 15-minute alignment. Upload valid consecutive readings covering the latest 24 hours in Depot Setup, then return here. Missing demand is not filled.")
                    if not _sources and not _native:
                        st.info("No compatible saved source-model artifacts are currently available.")
                    # Optional transfer evaluation: uses this depot's observed targets,
                    # not the source depot's archived model-comparison metrics.
                    if not _native and _source != "Select a source depot":
                        if st.button("Evaluate borrowed LSTM on this depot's readings",
                                     key="uploaded_planning_transfer_evaluate"):
                            try:
                                with st.spinner("Evaluating saved model on the selected depot's own observations..."):
                                    _signature = _saved_lstm_artifact_signature(_source)
                                    if _signature is None:
                                        raise FileNotFoundError("The selected source model or scalers are no longer available.")
                                    _tm, _ts, _ = _load_saved_builtin_model(_source, _signature)
                                    if tuple(_tm.input_shape[1:]) != (LSTM_LOOKBACK, 1):
                                        raise ValueError("Source LSTM input shape is incompatible.")
                                    _transfer = _evaluate_transfer_lstm(_tm, _ts, _observations, _cap)
                                    _transfer["depot"] = _depot
                                    _transfer["source"] = _source
                                    _transfer["source_artifacts"] = _saved_lstm_artifact_signature(_source)
                                    _transfer["capacity_kw"] = _cap
                                    _transfer["fingerprint"] = hashlib.sha256(
                                        pd.util.hash_pandas_object(_observations, index=True).values.tobytes()
                                    ).hexdigest()
                                    st.session_state["uploaded_transfer_evaluation"] = _transfer
                            except Exception as _exc:
                                st.error(f"Transfer evaluation unavailable: {_exc}")
                        _transfer = st.session_state.get("uploaded_transfer_evaluation")
                        _current_hash = hashlib.sha256(
                            pd.util.hash_pandas_object(_observations, index=True).values.tobytes()
                        ).hexdigest()
                        if (_transfer and _transfer.get("depot") == _depot
                                and _transfer.get("source") == _source
                                and _transfer.get("fingerprint") == _current_hash
                                and _transfer.get("capacity_kw") == _cap
                                and _transfer.get("source_artifacts") is not None
                                and _transfer.get("source_artifacts") == _saved_lstm_artifact_signature(_source)):
                            st.markdown("### Borrowed-model transfer evaluation")
                            st.caption(f"{_transfer['targets']:,} recent, consecutive-window, one-step targets from {_depot}. "
                                       "This is an in-sample transfer diagnostic for the pre-trained source model, "
                                       "not a chronologically held-out evaluation of a model trained on this depot.")
                            _tc1, _tc2, _tc3 = st.columns(3)
                            _tc1.metric("Transfer LSTM MAE", f"{_transfer['MAE (kW)']:.3f} kW")
                            _tc2.metric("Transfer LSTM RMSE", f"{_transfer['RMSE (kW)']:.3f} kW")
                            _tc3.metric("Last-reading baseline MAE", f"{_transfer['Persistence MAE (kW)']:.3f} kW")
                            if _transfer["actual_breaches"]:
                                st.caption(f"Breach recall: {_transfer['Breach recall (%)']:.1f}% "
                                           f"across {_transfer['actual_breaches']} actual capacity breaches.")
                            else:
                                st.caption("No actual capacity breaches in the evaluated windows; breach recall is undefined.")
                            if _transfer["MAE (kW)"] >= _transfer["Persistence MAE (kW)"]:
                                st.warning("The transferred LSTM does not beat the last-reading persistence baseline on MAE. "
                                           "Do not rely on its capacity projections without further validation.")
                            else:
                                st.info("The transferred LSTM beats the last-reading persistence baseline on MAE in this "
                                        "limited diagnostic. This does not establish operational suitability.")
                            st.line_chart(pd.DataFrame({"Observed (kW)": _transfer["actual"],
                                                        "Borrowed LSTM (kW)": _transfer["predicted"]},
                                                       index=_transfer["timestamps"]))
                    if not _native and st.button("Generate baseline forecast", type="primary",
                                 disabled=(_source == "Select a source depot" or not _valid_seed),
                                 key="uploaded_planning_generate"):
                        try:
                            with st.spinner(f"Forecasting {_depot} with the {_source}-trained model..."):
                                _signature = _saved_lstm_artifact_signature(_source)
                                if _signature is None:
                                    raise FileNotFoundError("The selected source model or scalers are no longer available.")
                                if not _native:
                                    _borrow_model, _borrow_scalers, _ = _load_saved_builtin_model(_source, _signature)
                                    if tuple(_borrow_model.input_shape[1:]) != (LSTM_LOOKBACK, 1):
                                        raise ValueError("The source LSTM is not compatible with 96-reading demand windows.")
                                    if not all(k in _borrow_scalers for k in ("x_scaler", "y_scaler")):
                                        raise ValueError("The source model's demand scalers are unavailable.")
                                    _times, _values = _recursive_forecast(_borrow_model, _observations,
                                                                           _borrow_scalers, _hours)
                            st.session_state["uploaded_planning_result"] = {
                                "depot": _depot, "source": _source, "hours": _hours, "future_start": str(_future_start),
                                "source_artifacts": _planning_dep.model_revision(_depot) if _native else _saved_lstm_artifact_signature(_source),
                                "times": _times, "values": _values,
                                "history_end": str(_observations.index.max()),
                                "history_fingerprint": hashlib.sha256(
                                    pd.util.hash_pandas_object(_observations, index=True).values.tobytes()
                                ).hexdigest(),
                            }
                        except Exception as _err:
                            st.error(f"Forecast could not be generated: {_err}")
                    _result = _shared_result if _native else st.session_state.get("uploaded_planning_result")
                    if (_result and _result["depot"] == _depot and _result["source"] == _source
                            and _result["hours"] == _hours and _result.get("future_start") == str(_future_start)
                            and _result.get("source_artifacts") is not None
                            and _result.get("source_artifacts") == (_baseline_revision if _native else _saved_lstm_artifact_signature(_source))
                            and _result["history_end"] == str(_observations.index.max())
                            and _result.get("history_fingerprint") == hashlib.sha256(
                                pd.util.hash_pandas_object(_observations, index=True).values.tobytes()
                            ).hexdigest()):
                        _planning_signature = hashlib.sha256(repr((_depot, _source, _hours, _future_start, _result.get("source_artifacts"), _result.get("history_fingerprint"), _result.get("forecast_reference"), np.asarray(_result["values"], dtype=float).tobytes(), _cap, _preset, _growth, _fixed, _coincidence, _reduction, _flexible, _shift, _surge_enabled, _surge_start, _surge_duration, _surge_uplift, _cap_enabled, _load_cap)).encode()).hexdigest()
                        if st.button("Generate planning forecast", type="primary", key="uploaded_planning_scenario_generate"):
                            st.session_state["uploaded_planning_scenario_signature"] = _planning_signature
                        if st.session_state.get("uploaded_planning_scenario_signature") != _planning_signature:
                            st.info("Baseline ready. Generate the planning forecast to apply the current conditions.")
                            st.stop()
                        _base = np.asarray(_result["values"], dtype=float)
                        _scenario = _base.copy() * (1 + _growth / 100)
                        _scenario += float(_fixed)
                        if _coincidence and np.ptp(_scenario) > 0:
                            _normalised = (_scenario - np.min(_scenario)) / np.ptp(_scenario)
                            _scenario *= 1 + (_coincidence / 100) * _normalised ** 2
                        _scenario *= 1 - _reduction / 100
                        if _flexible and _shift:
                            _shift_steps = int(round(float(_shift) * 60 / SAMPLING_MINUTES))
                            if 0 < _shift_steps < len(_scenario):
                                _movable = _scenario * (_flexible / 100)
                                _scenario -= _movable
                                _scenario[_shift_steps:] += _movable[:-_shift_steps]
                                st.caption("Flexible load shifted beyond the forecast window is not counted in window energy.")
                        if _surge_enabled:
                            _begin = int(round(float(_surge_start) * 60 / SAMPLING_MINUTES))
                            _end = min(len(_scenario), _begin + int(round(float(_surge_duration) * 60 / SAMPLING_MINUTES)))
                            _scenario[_begin:_end] *= 1 + _surge_uplift / 100
                        if _cap_enabled:
                            _scenario = np.minimum(_scenario, float(_load_cap))
                        _scenario = np.maximum(_scenario, 0)
                        st.markdown("### Step 3 — Capacity impact and comparison")
                        st.caption(f"Target depot: {_depot} · LSTM source: {_source} · Scenario: {_preset} · {len(_base)} 15-minute intervals")
                        _registered_card_grid("Planning Results Summary", f"{_depot} · {_preset}", [("Baseline forecast peak", f"{np.max(_base):.2f} kW", "Baseline"), ("Planning scenario peak", f"{np.max(_scenario):.2f} kW", "Scenario"), ("Capacity breach intervals", str(int(np.sum(_scenario > _cap))), "15-minute intervals")], performance=True)
                        _plot_times = pd.DatetimeIndex(_result["times"])
                        _plan_fig = go.Figure()
                        # Shade only modelled scenario exceedances, using the original readings.
                        _above = np.where(_scenario > _cap, _scenario, _cap)
                        _plan_fig.add_trace(go.Scatter(x=_plot_times, y=np.full(len(_base), _cap), mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
                        _plan_fig.add_trace(go.Scatter(x=_plot_times, y=_above, mode="lines", line=dict(width=0, shape="linear"), fill="tonexty", fillcolor="rgba(220,38,38,0.12)", name="Above capacity", hoverinfo="skip", showlegend=bool(np.any(_scenario > _cap))))
                        _plan_fig.add_trace(go.Scatter(x=_plot_times, y=_base, mode="lines", name="Baseline forecast" if _native else "Borrowed LSTM forecast", line=dict(color="#2563EB", width=2.5, shape="linear")))
                        _plan_fig.add_trace(go.Scatter(x=_plot_times, y=_scenario, mode="lines", name="Planning scenario", line=dict(color="#0F766E", width=2.8, shape="linear")))
                        _plan_fig.add_trace(go.Scatter(x=_plot_times, y=np.full(len(_base), _cap), mode="lines", name=f"Grid capacity ({_cap:g} kW)", line=dict(color="#DC2626", width=2, dash="dash")))
                        _peak_idx = int(np.argmax(_scenario))
                        _plan_fig.add_trace(go.Scatter(x=[_plot_times[_peak_idx]], y=[_scenario[_peak_idx]], mode="markers", marker=dict(color="#0F766E", size=9, symbol="diamond"), name=f"Scenario peak: {_scenario[_peak_idx]:.2f} kW"))
                        _plan_fig.update_layout(title="Forecast demand and capacity impact", template="plotly_white", paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF", margin=dict(l=75,r=30,t=65,b=100), hovermode="x unified", legend=dict(orientation="h", x=0, y=-0.23), yaxis_title="Demand (kW)", xaxis_title="Forecast time")
                        _plan_fig.update_xaxes(range=[_plot_times[0], _plot_times[-1]], showgrid=True, gridcolor="#E2E8F0")
                        _plan_fig.update_yaxes(range=[0, max(float(np.max(_base)), float(np.max(_scenario)), _cap, 1.0)*1.12], gridcolor="#E2E8F0")
                        _optivolt_plotly_chart(_plan_fig, use_container_width=True, key="registered_planning_capacity_chart")
                        st.caption("Original 15-minute forecast values; no curve smoothing or artificial peaks. " + ("The baseline is the exact saved Demand Prediction forecast; only the planning scenario is adjusted." if _native else "The baseline uses the selected borrowed LSTM."))
                        if _native:
                            st.caption(f"Shared forecast reference: {_ref} · {_payload.get('model', 'Saved forecast')}")
                        with st.expander("Compare with recent observed demand", expanded=False):
                            _recent_observed = _observations.tail(7*24*60//SAMPLING_MINUTES)
                            _hist_fig = go.Figure(go.Scatter(x=_recent_observed.index, y=_recent_observed.to_numpy(), mode="lines", name="Observed demand", line=dict(color="#2563EB", width=1.6, shape="linear")))
                            _hist_fig.add_hline(y=_cap, line_dash="dash", line_color="#DC2626", annotation_text=f"Capacity: {_cap:g} kW")
                            _hist_fig.update_layout(title="Recent historical demand", template="plotly_white", paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF", yaxis_title="Demand (kW)", xaxis_title="Historical time", margin=dict(l=75,r=30,t=65,b=65))
                            _hist_fig.update_yaxes(rangemode="tozero")
                            _optivolt_plotly_chart(_hist_fig, use_container_width=True, key="registered_planning_observed_chart")
                            st.caption("Observed readings and future predictions cover different periods. Recursive forecasts can smooth short-term fluctuations; this comparison is not an accuracy evaluation.")
                        _registered_card_grid("Capacity Outlook", f"Planning threshold: {_cap:g} kW", [("Baseline energy", f"{np.sum(_base)*SAMPLING_MINUTES/60:.1f} kWh", "Forecast window"), ("Scenario energy", f"{np.sum(_scenario)*SAMPLING_MINUTES/60:.1f} kWh", "Forecast window"), ("Peak headroom", f"{_cap-np.max(_scenario):.2f} kW", "Capacity minus scenario peak"), ("Time above capacity", f"{np.sum(_scenario > _cap)*SAMPLING_MINUTES} min", "Cumulative duration")], performance=True)
                        from streamlit.components.v1 import html as _capacity_status_frame
                        _status_peak = float(np.max(_scenario))
                        _status_headroom = float(_cap - _status_peak)
                        _status_spare = 100 * _status_headroom / _cap if _cap > 0 else 0.0
                        _status_minutes = int(np.sum(_scenario > _cap) * SAMPLING_MINUTES)
                        _status_h, _status_m = divmod(_status_minutes, 60)
                        if _status_peak > _cap:
                            _status_title = "Capacity exceeded — High risk"
                            _status_colour, _status_bg = "#991B1B", "#FDE8E8"
                            _status_detail = f"The scenario peak exceeds grid capacity by {-_status_headroom:.2f} kW. Predicted time above capacity: {_status_h} h {_status_m:02d} min (cumulative)."
                            _status_action = "Consider managed or staggered charging and review grid capacity before increasing demand."
                        elif _status_peak >= 0.8 * _cap:
                            _status_title = "Approaching grid capacity"
                            _status_colour, _status_bg = "#854D0E", "#FFF4D6"
                            _status_detail = f"The scenario reaches at least 80% of grid capacity. Remaining peak headroom: {_status_headroom:.2f} kW ({_status_spare:.1f}%). No intervals are predicted above capacity."
                            _status_action = "Monitor peak demand and consider staggering charging before further growth."
                        else:
                            _status_title = "Within grid capacity"
                            _status_colour, _status_bg = "#166534", "#E7F6ED"
                            _status_detail = f"The scenario remains within grid capacity, with {_status_headroom:.2f} kW ({_status_spare:.1f}%) of peak capacity available. No capacity exceedance is predicted."
                            _status_action = "Continue monitoring demand as fleet charging requirements increase."
                        _status_note = "Planning estimates, not measured demand."
                        if _cap_enabled:
                            _status_note += " Charging energy restricted by the load cap may need to be delivered later or elsewhere."
                        if not _native:
                            _status_note += " The borrowed model has not been validated for this depot."
                        _capacity_status_frame(f'''<div style="box-sizing:border-box;background:{_status_bg};border:1px solid {_status_colour};border-left:6px solid {_status_colour};border-radius:14px;padding:18px;font-family:Arial,sans-serif;color:{_status_colour};line-height:1.5">
                        <div style="font-size:22px;font-weight:750">{_status_title}</div>
                        <div style="margin:8px 0">Scenario peak: <b>{_status_peak:.2f} kW</b> &nbsp;·&nbsp; Grid capacity: <b>{_cap:.2f} kW</b></div>
                        <div>{_status_detail}</div>
                        <div style="margin-top:10px"><b>Recommended action:</b> {_status_action}</div>
                        <div style="font-size:13px;margin-top:8px">{_status_note}</div></div>''', height=290 if (_cap_enabled or not _native) else 240, scrolling=True)
                    else:
                        st.info("Generate a baseline forecast to view the growth scenario." if _native else "Select a source model and generate a forecast to view the growth scenario.")
                    st.stop()
                if nav_selection == "⚙️ Model Performance":
                    _depot = st.session_state["current_depot"]
                    st.title(f"⚙️ Model Performance · {_depot}")
                    st.caption("Only this depot's uploaded historical readings are used. No model is trained when you switch depots.")
                    if active_uploaded_df is None or active_uploaded_df.empty:
                        st.warning("Upload and save this depot's historical readings before comparing models.")
                        st.stop()
                    _series = _standardise_input(active_uploaded_df)["Demand_kW"].sort_index().dropna()
                    _series = _series[~_series.index.duplicated(keep="last")]
                    import depot_model_comparison as _dc
                    _metrics = ["MAE (kW)", "RMSE (kW)", "R²", "Breach recall (%)", "False alarm ratio (%)", "Breach precision (%)", "F1-score (%)", "Balanced accuracy (%)", "Specificity (%)", "Mean bias error (kW)"]
                    _chosen = st.multiselect("Evaluation metrics", _metrics, default=_metrics[:5], key="uploaded_four_model_metrics")
                    _cmp_source = st.radio("Training data source", ["Synthetic sample data", "Actual historical depot readings (July where available)"], horizontal=True, key="uploaded_four_model_source")
                    _cmp_source_key = "synthetic" if _cmp_source.startswith("Synthetic") else "historical"
                    _saved = _dc.load(_depot)
                    if _saved is not None:
                        _meta = _saved["metadata"]
                        if (_meta.get("source", "historical") != _cmp_source_key or _meta.get("data_fingerprint") != _dc.data_fingerprint(_dc.synthetic_history(_series) if _cmp_source_key == "synthetic" else _series)
                                or abs(float(_meta.get("capacity_kw", float("nan"))) - float(st.session_state["grid_limit"])) > 1e-9):
                            st.warning("The saved experiment is outdated for these readings or this capacity setting. Retrain explicitly to update it.")
                            _saved = None
                    st.caption("Synthetic data is for workflow testing only; July readings are actual historical data, not current measurements.")
                    _cmp_input = _series
                    _cmp_report = _dc.inspect(_dc.synthetic_history(_cmp_input) if _cmp_source_key == "synthetic" else _cmp_input)
                    _stat_cols = st.columns(3)
                    _stat_cols[0].metric("Input readings", f"{_cmp_report['rows']:,}")
                    _stat_cols[1].metric("Eligible targets", f"{_cmp_report['eligible_targets']:,}")
                    _stat_cols[2].metric("Timestamp gaps", f"{_cmp_report['gaps']:,}")
                    with st.expander("Detailed data cleaning and preprocessing results", expanded=True):
                        _quality = _dc.diagnose(_dc.synthetic_history(_cmp_input) if _cmp_source_key == "synthetic" else _cmp_input, min_targets=int(st.session_state.get("uploaded_four_model_min_targets", 1000)))
                        st.dataframe(pd.DataFrame(_quality["steps"]), hide_index=True, use_container_width=True)
                        st.caption("Timestamp gaps are measured against the expected 15-minute interval. Missing intervals are not silently treated as consecutive training windows.")
                        if not _quality["ready"]:
                            st.warning(_quality["recommendation"])
                        st.download_button("Export preprocessing report (CSV)", pd.DataFrame(_quality["steps"]).to_csv(index=False), file_name=f"{_depot}_preprocessing.csv", mime="text/csv", key="uploaded_quality_csv")
                    with st.expander("Preprocessing checks and training stages", expanded=False):
                        st.write("Load readings → check missing values and 15-minute intervals → construct 96-reading windows → chronological 70/15/15 split → fit scalers on training data → evaluate baseline → train Random Forest (100 trees) → train XGBoost (160 rounds) → train LSTM (epochs shown live) → evaluate and save all four models.")
                    _minimum = st.slider("Minimum eligible training targets", min_value=1000, max_value=200000, value=1000, step=1000, key="uploaded_four_model_min_targets", help="Each target requires 96 preceding consecutive 15-minute readings. Chronological train/validation/test safeguards still apply.")
                    _epochs = st.number_input("Maximum LSTM epochs", 4, 100, 12, 1, key="uploaded_four_model_epochs")
                    _advanced_uploaded = _four_model_advanced_settings("uploaded_cmp")
                    if st.button("Train and compare four models for this depot", type="primary", key="uploaded_four_model_train"):
                        try:
                            _progress_area = st.empty()
                            _progress_bar = st.progress(0)
                            def _on_comparison_progress(stage, fraction, detail):
                                _progress_bar.progress(min(100, max(0, int(fraction*100))))
                                _progress_area.info(f"{stage}: {detail}")
                            with st.spinner("Training and evaluating four models on this depot's chronological data..."):
                                _saved = _dc.run(_depot, _series, float(st.session_state["grid_limit"]), int(_epochs), min_targets=int(_minimum), source=_cmp_source_key, progress=_on_comparison_progress, training_config=_advanced_uploaded)
                            st.success("Versioned comparison saved for the selected depot.")
                        except Exception as _exc:
                            st.error(f"Four-model comparison failed: {_exc}")
                    if _saved is None:
                        st.info("No current depot-specific four-model comparison is available. The minimum eligible 15-minute target count is configurable above.")
                    else:
                        st.caption(f"Experiment version: {_saved['metadata']['run_id']} · Held-out targets: {_saved['metadata']['test_targets']:,} · One-step-ahead evaluation only")
                        st.dataframe(_saved["metrics"][["Model"] + _chosen].round(3), hide_index=True, use_container_width=True)
                        _pred = _saved["predictions"]
                        _display = _pred.set_index("timestamp")[["actual_kw", "Previous-day baseline", "Random Forest", "XGBoost", "LSTM"]].iloc[:500]
                        st.line_chart(_display)
                        with st.expander("Per-model residual diagnostics"):
                            for _name in ["Previous-day baseline", "Random Forest", "XGBoost", "LSTM"]:
                                _errors = _pred["actual_kw"] - _pred[_name]
                                st.markdown(f"**{_name} — residuals (actual minus predicted)**")
                                st.line_chart(pd.DataFrame({"Residual (kW)": _errors.to_numpy()[:500]}))
                        st.download_button("Export complete model comparison (ZIP)", _dc.export_bundle(_saved, _depot), file_name=f"{_depot}_four_model_comparison.zip", mime="application/zip", key="uploaded_comparison_zip")
                        st.download_button("Download comparison metrics", _saved["metrics"].to_csv(index=False), file_name=f"{_depot}_model_comparison.csv", mime="text/csv")
                        st.download_button("Download held-out predictions", _pred.to_csv(index=False), file_name=f"{_depot}_heldout_predictions.csv", mime="text/csv")
                        with st.expander("Select a trained model for forecasting", expanded=False):
                            st.caption("Select from the four saved models. Synthetic-only models cannot be activated for operational forecasting. Activation is explicit and depot-specific.")
                            _selected_cmp_model = st.selectbox("Model", ["Previous-day baseline", "Random Forest", "XGBoost", "LSTM"], key="dc_activate_choice")
                            _active_cmp = _dc.active_selection(_depot)
                            st.write("Currently selected comparison model:", _active_cmp['model'] if _active_cmp else "None — existing saved production LSTM unchanged")
                            if st.button("Activate selected comparison model", disabled=_saved['metadata'].get('source') == 'synthetic', key="dc_activate_btn"):
                                try:
                                    _dc.activate(_depot, _selected_cmp_model, _saved['metadata']['run_id'])
                                    st.success("Model selection saved for this depot. Use the selected-model forecast preview below; the existing production forecasting pages remain unchanged.")
                                except Exception as _activate_error:
                                    st.error(str(_activate_error))
                        with st.expander("Forecast with activated comparison model", expanded=False):
                            _selection_preview = _dc.active_selection(_depot)
                            if not _selection_preview:
                                st.info("Activate a trained historical-data model above to enable forecasting here.")
                            else:
                                st.caption(f"Activated: {_selection_preview['model']} · {_selection_preview['run_id']}. This is a recursive scenario forecast, not a validated multi-day accuracy claim.")
                                _preview_hours = st.selectbox("Forecast horizon (hours)", [24, 48, 72, 168, 336, 720], key="dc_preview_hours")
                                if st.button("Generate selected-model forecast", key="dc_preview_run"):
                                    try:
                                        _values_preview = _dc.forecast_selected(_depot, _series, int(_preview_hours)*4)
                                        _times_preview = pd.date_range(pd.Series(_series).index.max()+pd.Timedelta(minutes=15), periods=len(_values_preview), freq='15min')
                                        st.caption(f"Forecast generated: {pd.Timestamp.now(tz='UTC'):%d %b %Y %H:%M UTC} · Forecast period: {_times_preview[0]:%d %b %Y %H:%M} to {_times_preview[-1]:%d %b %Y %H:%M}")
                                        st.line_chart(pd.DataFrame({'Forecast demand (kW)':_values_preview}, index=_times_preview))
                                        st.metric("Predicted peak demand", f"{np.max(_values_preview):.2f} kW")
                                        st.download_button("Download selected-model forecast CSV", pd.DataFrame({'timestamp':_times_preview, 'forecast_kw':_values_preview}).to_csv(index=False), file_name="selected_model_forecast.csv", mime="text/csv", key="dc_preview_csv")
                                    except Exception as _preview_error:
                                        st.error(str(_preview_error))
                        st.caption("These comparison models are not automatically activated as production forecasting models.")
                    st.stop()
                st.info("This uploaded depot has no trained LSTM active in this session. "
                        "Uploading or selecting depot data never starts training automatically. "
                        "Select a built-in depot, open Upload Data, and explicitly run the evaluation/retraining workflow.")
                if st.button("Use Bexleyheath to open the upload workflow", key="ov_upload_recovery"):
                    st.session_state["current_depot"] = "Bexleyheath"
                    st.session_state["optivolt_portfolio_selection"] = "Bexleyheath"
                    st.rerun()
                st.stop()
            pipeline = execute_production_ml_pipeline(
                st.session_state["current_depot"],
                float(st.session_state["grid_limit"]),
                int(st.session_state["forecast_horizon"]),
                active_uploaded_df,
            )
except Exception as exc:
    st.error(str(exc))
    st.info("Real Optimise Prime data is loaded from the depot CSV files included in this GitHub repository.")
    st.stop()

model_meta = pipeline["metadata"]
# An uploaded pipeline is only valid for the depot that produced it.  In particular,
# never present cached Bexleyheath test results as a newly selected depot's evidence.
if active_uploaded_df is not None and st.session_state.get("active_uploaded_pipeline_depot") not in (None, st.session_state["current_depot"]):
    st.error("The saved pipeline belongs to a different depot. Select or train a model for this depot.")
    st.stop()
history_series = pipeline["history"]
y_test = pipeline["y_test"]
xgb_predictions = pipeline["xgb_preds"]
baseline_predictions = pipeline["baseline_preds"]
future_times = pipeline["future_times"]
horizon_forecast = pipeline["future_forecast"]

current_demand = float(history_series.iloc[-1])  # latest observed historical demand
predicted_peak = float(np.max(horizon_forecast))

# Empirical forecast uncertainty from untouched held-out residuals.
heldout_residuals = np.asarray(y_test.values, dtype=float) - np.asarray(xgb_predictions, dtype=float)
finite_residuals = heldout_residuals[np.isfinite(heldout_residuals)]
if finite_residuals.size >= 20:
    residual_q10, residual_q90 = np.quantile(finite_residuals, [0.10, 0.90])
else:
    fallback_rmse = float(model_meta.get("metrics_xgb", {}).get("rmse", 0.0) or 0.0)
    residual_q10, residual_q90 = -fallback_rmse, fallback_rmse

forecast_lower = np.clip(np.asarray(horizon_forecast, dtype=float) + residual_q10, 0, None)
forecast_upper = np.clip(np.asarray(horizon_forecast, dtype=float) + residual_q90, 0, None)
peak_index = int(np.argmax(horizon_forecast))
forecast_peak_lower = float(forecast_lower[peak_index])
forecast_peak_upper = float(forecast_upper[peak_index])

model_version = _model_version_id(st.session_state["current_depot"], model_meta)

model_mae = float(model_meta.get("metrics_xgb", {}).get("mae", np.nan))
model_rmse = float(model_meta.get("metrics_xgb", {}).get("rmse", np.nan))
baseline_mae = float(model_meta.get("metrics_baseline", {}).get("mae", np.nan))
baseline_rmse = float(model_meta.get("metrics_baseline", {}).get("rmse", np.nan))
if np.isfinite(model_mae) and np.isfinite(model_rmse) and np.isfinite(baseline_mae) and np.isfinite(baseline_rmse):
    if model_mae < baseline_mae and model_rmse < baseline_rmse:
        model_health_status = "Performing above baseline"
    elif model_mae < baseline_mae or model_rmse < baseline_rmse:
        model_health_status = "Mixed relative to baseline"
    else:
        model_health_status = "Review recommended"
else:
    model_health_status = "Performance status unavailable"

try:
    model_r2 = float(r2_score(np.asarray(y_test.values, dtype=float), np.asarray(xgb_predictions, dtype=float)))
except Exception:
    model_r2 = float("nan")

future_times_index = pd.DatetimeIndex(pd.to_datetime(future_times))
breaches = np.where(horizon_forecast >= st.session_state["grid_limit"])[0]
warnings = np.where(horizon_forecast >= st.session_state["warn_threshold"])[0]

breach_runs = _consecutive_index_runs(breaches)
total_breach_minutes = int(len(breaches) * SAMPLING_MINUTES)
if breach_runs:
    first_breach_start_idx, first_breach_end_idx = breach_runs[0]
    first_breach_start_time = future_times_index[first_breach_start_idx]
    first_breach_end_time = future_times_index[first_breach_end_idx] + pd.Timedelta(minutes=SAMPLING_MINUTES)
    first_breach_duration_minutes = int(
        (first_breach_end_idx - first_breach_start_idx + 1) * SAMPLING_MINUTES
    )
else:
    first_breach_start_time = None
    first_breach_end_time = None
    first_breach_duration_minutes = 0

operational_recommendation = _operational_recommendation(
    predicted_peak,
    float(st.session_state["warn_threshold"]),
    float(st.session_state["grid_limit"]),
    first_breach_start_time,
    first_breach_end_time,
)

if len(breaches) > 0:
    op_status, status_badge = "CRITICAL RISK", "badge-danger"
    breach_minutes = int((breaches[0] + 1) * SAMPLING_MINUTES)
    breach_time = f"+{breach_minutes / 60:.2f} Hours"
    first_warning = warnings[0] if len(warnings) > 0 else breaches[0]
    lead_minutes = max(0, (breaches[0] - first_warning) * SAMPLING_MINUTES)
    lead_time = f"{lead_minutes / 60:.2f} Hours"
elif len(warnings) > 0:
    op_status, status_badge = "WARNING THRESHOLD FORECAST", "badge-warning"
    breach_time = "No capacity breach predicted"
    lead_time = "N/A"
else:
    op_status, status_badge = "OPTIMAL SAFE", "badge-safe"
    breach_time = "No capacity breach predicted"
    lead_time = "No breach predicted"

if nav_selection == "🏠 Home / Overview":
    st.markdown(
        f"""
        <div class="ov-hero">
            <div class="ov-kicker">Depot Operations Intelligence</div>
            <div class="ov-title">🏢 {st.session_state['current_depot']} Operations Dashboard</div>
            <p class="ov-subtitle">
                Demand forecasting, capacity risk visibility and operational planning powered by
                <strong>{model_meta['model_type']}</strong>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("Forecast status is based on the historical project dataset and does not represent live grid telemetry.")

    st.markdown(
        f"""
        <div class="ov-summary">
            <div class="ov-summary-grid">
                <div>
                    <div class="ov-label">Organisation</div>
                    <div class="ov-value">{st.session_state['org_name']}</div>
                </div>
                <div>
                    <div class="ov-label">Operational Status</div>
                    <div class="ov-value"><span class="status-badge {status_badge}">{op_status}</span></div>
                </div>
                <div>
                    <div class="ov-label">Expected Capacity Breach</div>
                    <div class="ov-value">{breach_time}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    
    current_demand_text = f"{round(current_demand, 1)} kW"
    predicted_peak_text = f"{round(predicted_peak, 1)} kW"
    planning_threshold_text = f"{float(st.session_state['grid_limit']):.1f} kW"
    warning_lead_text = str(lead_time)

    st.markdown(
        f"""
        <style>
        .home-metric-grid {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 18px;
            margin: 18px 0 28px 0;
        }}
        .home-metric-card {{
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 18px 20px;
            min-height: 108px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }}
        .home-metric-label {{
            color: #64748B;
            font-size: 0.78rem;
            font-weight: 600;
            line-height: 1.18;
            letter-spacing: 0.02em;
            text-transform: uppercase;
            white-space: normal;
            overflow: visible;
            text-overflow: clip;
            margin-bottom: 8px;
        }}
        .home-metric-value {{
            color: #0F172A;
            font-size: 1.58rem;
            font-weight: 700;
            line-height: 1.12;
            white-space: normal;
            overflow-wrap: anywhere;
        }}
        @media (max-width: 950px) {{
            .home-metric-grid {{
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }}
        }}
        @media (max-width: 560px) {{
            .home-metric-grid {{
                grid-template-columns: 1fr;
            }}
        }}
        </style>

        <div class="home-metric-grid">
            <div class="home-metric-card">
                <div class="home-metric-label">Latest Observed Demand</div>
                <div class="home-metric-value">{current_demand_text}</div>
            </div>
            <div class="home-metric-card">
                <div class="home-metric-label">Predicted Peak Demand</div>
                <div class="home-metric-value">{predicted_peak_text}</div>
            </div>
            <div class="home-metric-card">
                <div class="home-metric-label">Grid Capacity Threshold</div>
                <div class="home-metric-value">{planning_threshold_text}</div>
            </div>
            <div class="home-metric-card">
                <div class="home-metric-label">Warning Lead Time</div>
                <div class="home-metric-value">{warning_lead_text}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    planning_threshold = float(st.session_state["grid_limit"])
    warning_threshold = float(st.session_state["warn_threshold"])

    def build_home_history_chart(series: pd.Series, xaxis_title: str, peak_label: str = "Historical Peak", show_peak: bool = True) -> go.Figure:
        series = series.dropna().sort_index()
        hist_x = series.index
        hist_y = series.to_numpy(dtype=float)
        peak_time = series.idxmax()
        peak_value = float(series.max())

        fig_home = go.Figure()
        fig_home.add_trace(
            go.Scatter(
                x=hist_x,
                y=hist_y,
                name="Actual Demand",
                mode="lines",
                line=dict(color="#2563EB", width=2.4),
                hovertemplate="%{x|%d %b %Y %H:%M}<br>Actual demand: %{y:.2f} kW<extra></extra>",
            )
        )
        fig_home.add_trace(
            go.Scatter(
                x=[hist_x[0], hist_x[-1]],
                y=[warning_threshold, warning_threshold],
                name="Warning Threshold",
                mode="lines",
                line=dict(color="#F59E0B", width=1.8, dash="dash"),
                hovertemplate=f"Warning threshold: {warning_threshold:.1f} kW<extra></extra>",
            )
        )
        fig_home.add_trace(
            go.Scatter(
                x=[hist_x[0], hist_x[-1]],
                y=[planning_threshold, planning_threshold],
                name="Grid Capacity Threshold",
                mode="lines",
                line=dict(color="#EF4444", width=1.8, dash="dash"),
                hovertemplate=f"Grid capacity threshold: {planning_threshold:.1f} kW<extra></extra>",
            )
        )
        if show_peak:
            fig_home.add_trace(
                go.Scatter(
                    x=[peak_time],
                    y=[peak_value],
                    name=peak_label,
                    mode="markers",
                    marker=dict(size=8, symbol="diamond", color="#7C3AED"),
                    hovertemplate="%{x|%d %b %Y %H:%M}<br>Peak demand: %{y:.2f} kW<extra></extra>",
                )
            )
        fig_home.update_layout(
            template="plotly_white",
            height=430,
            xaxis_title=xaxis_title,
            yaxis_title="Demand (kW)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
            margin=dict(l=25, r=25, t=70, b=45),
            hovermode="x unified",
        )
        fig_home.update_yaxes(
            rangemode="tozero",
            showgrid=True,
            gridcolor="rgba(148,163,184,0.18)",
        )
        fig_home.update_xaxes(
            showgrid=True,
            gridcolor="rgba(148,163,184,0.12)",
        )
        return fig_home

    st.subheader("Historical Headroom Footprint Profile")
    st.caption(
        "Show both a short operational view and the full multi-month held-out test profile "
        "for the selected depot."
    )

    recent_lookback = min(192, len(history_series))
    recent_series = history_series.iloc[-recent_lookback:]
    full_test_series = y_test.copy()

    recent_start_label = recent_series.index.min().strftime("%d %b %Y")
    recent_end_label = recent_series.index.max().strftime("%d %b %Y")
    heldout_start_label = full_test_series.index.min().strftime("%d %b %Y")
    heldout_end_label = full_test_series.index.max().strftime("%d %b %Y")

    st.markdown(
        f"**Recent operational view — {recent_start_label} to {recent_end_label}**"
    )
    recent_max_value = float(recent_series.max())
    recent_max_time = recent_series.idxmax()

    st.caption(
        f"Latest {recent_lookback} fifteen-minute intervals for "
        f"{st.session_state['current_depot']}. "
        f"Recent-window peak: {recent_max_value:.2f} kW "
        f"on {recent_max_time:%d %b %Y at %H:%M}."
    )
    _optivolt_plotly_chart(
        build_home_history_chart(
            recent_series,
            xaxis_title="Time",
            peak_label="Recent-window peak",
            show_peak=True,
        ),
        use_container_width=True,
    )

    st.markdown(
        f"**Full held-out test view — {heldout_start_label} to {heldout_end_label}**"
    )
    st.caption(
        f"Full untouched held-out test period used for evaluation "
        f"({model_meta['test_observations']:,} observations). "
        f"This period includes the recent operational window shown above."
    )
    heldout_peak_value = float(full_test_series.max())
    heldout_peak_time = full_test_series.idxmax()

    st.caption(
        f"Held-out-period peak: {heldout_peak_value:.2f} kW "
        f"on {heldout_peak_time:%d %b %Y at %H:%M}."
    )
    _optivolt_plotly_chart(
        build_home_history_chart(
            full_test_series,
            xaxis_title="Date",
            peak_label="Held-out-period peak",
            show_peak=True,
        ),
        use_container_width=True,
    )


    st.subheader("Operational Outlook")
    st.markdown(
        f"""
        <div class="ov-info-grid-4">
            <div class="ov-info-card">
                <div class="ov-info-label">Model Health</div>
                <div class="ov-info-value ov-info-value-small">{model_health_status.replace("Performing above baseline", "Above baseline")}</div>
            </div>
            <div class="ov-info-card">
                <div class="ov-info-label">Model Version</div>
                <div class="ov-info-value ov-info-value-small">{model_version}</div>
            </div>
            <div class="ov-info-card">
                <div class="ov-info-label">Forecast Horizon</div>
                <div class="ov-info-value">{int(st.session_state["forecast_horizon"])} hours</div>
            </div>
            <div class="ov-info-card">
                <div class="ov-info-label">Forecast Breach Duration</div>
                <div class="ov-info-value">{_format_duration(total_breach_minutes) if total_breach_minutes else "None"}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if len(breaches):
        st.warning(operational_recommendation)
    elif len(warnings):
        st.info(operational_recommendation)
    else:
        st.success(operational_recommendation)

elif nav_selection == "🏢 Depots Setup":
    st.title("🏢 Depot Configuration Registry")
    st.caption(
        "Configure grid capacitys for the currently selected depot. "
        "The organisation shown below is the company that owns and operates this application."
    )

    with st.container(border=True):
        st.text_input(
            "Selected Depot",
            value=st.session_state["current_depot"],
            disabled=True,
        )

        st.text_input(
            "Organisation",
            value=st.session_state["org_name"],
            disabled=True,
        )

        st.session_state["grid_limit"] = st.number_input(
            "Grid Capacity Threshold (kW)",
            value=float(st.session_state["grid_limit"]),
            min_value=0.0,
            step=1.0,
        )

        st.session_state["warn_threshold"] = st.number_input(
            "Warning Threshold (kW)",
            value=float(st.session_state["warn_threshold"]),
            min_value=0.0,
            step=1.0,
        )

        if st.button("Save Depot Configuration"):
            active_depot = st.session_state["current_depot"]
            current_capacity = float(st.session_state["grid_limit"])
            current_warning = float(st.session_state["warn_threshold"])

            if active_depot in DEPOT_CAPACITY_KW:
                overrides = dict(st.session_state.get("depot_threshold_overrides", {}))
                overrides[active_depot] = {
                    "capacity_kw": current_capacity,
                    "warning_kw": current_warning,
                    "warning_percent": (
                        int(round(100.0 * current_warning / current_capacity))
                        if current_capacity > 0 else 80
                    ),
                }
                st.session_state["depot_threshold_overrides"] = overrides

            elif active_depot in st.session_state.get("uploaded_depots_registry", {}):
                registry = dict(st.session_state.get("uploaded_depots_registry", {}))
                if active_depot in registry:
                    registry[active_depot] = dict(registry[active_depot])
                    registry[active_depot]["capacity_kw"] = current_capacity
                    registry[active_depot]["warning_kw"] = current_warning
                    st.session_state["uploaded_depots_registry"] = registry

            execute_production_ml_pipeline.clear()
            st.toast(
                f"{active_depot} configuration updated successfully."
            )
            st.rerun()

elif nav_selection == "📊 Upload Depot Data":
    st.title("📊 Upload Depot Data")

    saved_registry = st.session_state.get("uploaded_depots_registry", {})

    if saved_registry:
        with st.container(border=True):
            st.markdown("### Uploaded Depot Records")
            st.caption(
                "Only user-uploaded depots can be removed. The nine built-in "
                "Optimise Prime depots are protected."
            )

            registry_rows = []
            for depot_name, meta in sorted(saved_registry.items()):
                registry_rows.append(
                    {
                        "Uploaded Depot": depot_name,
                        "Grid Capacity (kW)": float(meta["capacity_kw"]),
                        "Source File": meta.get("filename", "N/A"),
                    }
                )
            st.dataframe(
                pd.DataFrame(registry_rows),
                use_container_width=True,
                hide_index=True,
            )

            depot_to_remove = st.selectbox(
                "Choose an uploaded depot to remove",
                sorted(saved_registry.keys()),
                key="uploaded_depot_remove_selector",
            )

            confirm_remove = st.checkbox(
                f"I confirm that I want to remove {depot_to_remove}.",
                key="confirm_remove_uploaded_depot",
            )

            if st.button(
                f"Remove {depot_to_remove}",
                use_container_width=True,
                disabled=not confirm_remove,
            ):
                updated_registry = remove_persisted_uploaded_depot(
                    depot_to_remove
                )
                st.session_state["uploaded_depots_registry"] = updated_registry

                # If the removed depot is active, return to a protected built-in depot.
                if st.session_state["current_depot"] == depot_to_remove:
                    fallback_depot = "Bexleyheath"
                    st.session_state["current_depot"] = fallback_depot
                    st.session_state["uploaded_df"] = None
                    st.session_state["uploaded_depot_name"] = None
                    st.session_state["uploaded_capacity_kw"] = None
                    st.session_state["grid_limit"] = DEPOT_CAPACITY_KW[fallback_depot]
                    st.session_state["warn_threshold"] = round(
                        WARNING_ALPHA * DEPOT_CAPACITY_KW[fallback_depot],
                        1,
                    )

                if st.session_state.get("active_uploaded_pipeline_depot") == depot_to_remove:
                    st.session_state["active_uploaded_pipeline"] = None
                    st.session_state["active_uploaded_pipeline_depot"] = None

                # Clear transient results only when they belong to the removed depot.
                completion = st.session_state.get("retraining_completion_summary")
                if completion and completion.get("depot") == depot_to_remove:
                    st.session_state["retraining_completion_summary"] = None

                execute_production_ml_pipeline.clear()
                st.rerun()

    st.markdown("### Import depot telemetry data")
    st.caption(
        "Upload telemetry for a new depot or newer observations. "
        "Evaluate the currently fitted model on the unseen data first; retrain only "
        "when adaptation is required."
    )
    st.markdown(
        "**Supported formats:** CSV, XLSX  •  **Maximum file size:** 200 MB"
    )

    uploaded_depot_label = st.text_input(
        "Uploaded depot name",
        value="New Depot",
        help=(
            "Enter a unique name for a new uploaded depot. If you deliberately use "
            "the name of an existing uploaded depot, its stored telemetry will be updated."
        ),
    )

    uploaded_file = st.file_uploader(
        "Upload depot telemetry file",
        type=["csv", "xlsx"],
        label_visibility="collapsed",
    )

    if uploaded_file is not None:
        try:
            file_bytes = uploaded_file.getvalue()
            upload_id = hashlib.sha256(file_bytes).hexdigest()
            raw_uploaded_df = _cached_parse_uploaded_telemetry(file_bytes, uploaded_file.name)
            standardised_upload, validation = _cached_validate_uploaded_telemetry(
                raw_uploaded_df, int(st.session_state.get("min_upload_history_days", 28))
            )

            st.success("File validation passed.")

            st.markdown("#### Data Quality Status")
            quality_status = (
                "PASS"
                if validation["sampling_consistency_pct"] >= 95.0
                and validation["missing_timestamps"] == 0
                and validation["missing_demand_values"] == 0
                else "PASS WITH CLEANING"
            )
            st.markdown(
                f"""
                <div class="ov-quality-grid">
                    <div class="ov-quality-card"><div class="q-label">Rows Loaded</div><div class="q-value">{validation['raw_rows']:,}</div></div>
                    <div class="ov-quality-card"><div class="q-label">Missing Timestamps</div><div class="q-value">{validation['missing_timestamps']:,}</div></div>
                    <div class="ov-quality-card"><div class="q-label">Missing Demand</div><div class="q-value">{validation['missing_demand_values']:,}</div></div>
                    <div class="ov-quality-card"><div class="q-label">Duplicate Timestamps</div><div class="q-value">{validation['duplicate_timestamps']:,}</div></div>
                    <div class="ov-quality-card"><div class="q-label">15-min Consistency</div><div class="q-value">{validation['sampling_consistency_pct']:.1f}%</div></div>
                    <div class="ov-quality-card"><div class="q-label">Prepared Rows</div><div class="q-value">{validation['standardised_rows']:,}</div></div>
                    <div class="ov-quality-card"><div class="q-label">Date Range</div><div class="q-value">{validation['coverage_days']:.1f} days</div></div>
                    <div class="ov-quality-card"><div class="q-label">Validation Outcome</div><div class="q-value">{quality_status}</div></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            validation_table = pd.DataFrame(
                [
                    ("Timestamp column detected", validation["timestamp_column"]),
                    ("Demand column detected", validation["demand_column"]),
                    ("Prepared sampling interval", validation["sampling_interval"]),
                    ("Sampling consistency", f"{validation['sampling_consistency_pct']:.1f}% at 15-minute intervals"),
                    ("Missing timestamps", validation["missing_timestamps"]),
                    ("Missing demand values", validation["missing_demand_values"]),
                    ("Duplicate timestamps", validation["duplicate_timestamps"]),
                    ("Start", validation["start"].strftime("%d %b %Y %H:%M")),
                    ("End", validation["end"].strftime("%d %b %Y %H:%M")),
                    (
                        "Negative demand values clipped",
                        validation["negative_values_clipped"],
                    ),
                    ("Minimum history check", f"Passed (≥ {int(st.session_state.get('min_upload_history_days', 28))} days)"),
                ],
                columns=["Validation Check", "Result"],
            )
            st.dataframe(
                validation_table,
                use_container_width=True,
                hide_index=True,
            )

            default_capacity = derive_uploaded_planning_threshold(
                standardised_upload
            )

            uploaded_capacity = st.number_input(
                "Grid Capacity Threshold for uploaded depot (kW)",
                min_value=0.1,
                value=float(round(default_capacity, 1)),
                step=1.0,
                help=(
                    "A default is derived from the development portion of the uploaded "
                    "telemetry. Replace it with a verified planning value if available."
                ),
            )

            evaluation_key = (
                f"{upload_id}:{float(uploaded_capacity):.3f}:"
                f"{st.session_state['current_depot']}:"
                f"{model_meta.get('training_date', '')}"
            )
            evaluation_done = (
                st.session_state.get("last_evaluated_upload_key")
                == evaluation_key
            )

            st.markdown("#### Step 1 — Evaluate the existing model")

            previously_trained_depot, previously_trained_meta = (
                find_uploaded_depot_by_upload_id(
                    upload_id,
                    st.session_state.get("uploaded_depots_registry", {}),
                )
            )
            upload_already_used_for_training = (
                st.session_state.get("trained_upload_id") == upload_id
                or previously_trained_depot is not None
            )

            if upload_already_used_for_training:
                st.warning(
                    "This uploaded dataset has already been used to train the active "
                    "model, so it can no longer be treated as unseen data. "
                    "Upload newer observations that were not used for fitting to assess "
                    "generalisation."
                )
                st.caption(
                    f"Previously trained file: "
                    f"**{(previously_trained_meta or {}).get('filename') or st.session_state.get('trained_upload_filename') or uploaded_file.name}**"
                )
            else:
                st.caption(
                    f"This tests the model currently active for "
                    f"**{st.session_state['current_depot']}** on observations that have "
                    "not been used to fit that model."
                )

            st.markdown(
                """
                <style>
                div[data-testid="stButton"] button[kind="primary"] {
                    background-color: #2563EB !important;
                    border-color: #2563EB !important;
                    color: #FFFFFF !important;
                }
                div[data-testid="stButton"] button[kind="primary"]:hover {
                    background-color: #1D4ED8 !important;
                    border-color: #1D4ED8 !important;
                    color: #FFFFFF !important;
                }
                div[data-testid="stButton"] button[kind="primary"]:focus {
                    box-shadow: 0 0 0 0.2rem rgba(37, 99, 235, 0.22) !important;
                }
                </style>
                """,
                unsafe_allow_html=True,
            )

            evaluate_clicked = st.button(
                "Evaluate Existing Model on Uploaded Data",
                type="primary",
                use_container_width=True,
                disabled=upload_already_used_for_training,
                help=(
                    "This file has already been used for training. Upload newer unseen "
                    "observations to evaluate generalisation."
                    if upload_already_used_for_training
                    else "Evaluate the currently fitted model without retraining."
                ),
            )

            if evaluate_clicked:
                eval_progress = st.progress(
                    0,
                    text="0% — Starting unseen-data evaluation",
                )
                eval_status = st.status(
                    "🔎 Evaluating existing model",
                    state="running",
                    expanded=True,
                )

                try:
                    eval_progress.progress(
                        20,
                        text="20% — Standardising uploaded telemetry",
                    )
                    eval_status.write(
                        "**20%** — Standardising timestamps and 15-minute demand"
                    )

                    eval_progress.progress(
                        45,
                        text="45% — Building 96-step LSTM demand sequences",
                    )
                    eval_status.write(
                        "**45%** — Building 24-hour LSTM input sequences"
                    )

                    eval_progress.progress(
                        65,
                        text="65% — Running the existing LSTM without retraining",
                    )
                    eval_status.write(
                        "**65%** — Predicting with the currently fitted LSTM model"
                    )

                    _eval_model, _eval_bundle = _ensure_project_lstm_for_unseen_eval(pipeline)
                    evaluation = evaluate_existing_model_on_uploaded_data(
                        _eval_model,
                        _eval_bundle,
                        raw_uploaded_df,
                        float(uploaded_capacity),
                    )

                    eval_progress.progress(
                        90,
                        text="90% — Comparing LSTM with the previous-day baseline",
                    )
                    eval_status.write(
                        "**90%** — Calculating held-out-style error and breach metrics"
                    )

                    xgb_eval = evaluation["xgb_metrics"]
                    base_eval = evaluation["baseline_metrics"]

                    st.session_state["last_evaluated_upload_key"] = evaluation_key
                    st.session_state["uploaded_evaluation_summary"] = {
                        "depot_name": uploaded_depot_label.strip() or "Uploaded Depot",
                        "source_model_depot": st.session_state["current_depot"],
                        "start": evaluation["start"],
                        "end": evaluation["end"],
                        "rows": evaluation["rows"],
                        "xgb_metrics": xgb_eval,
                        "baseline_metrics": base_eval,
                        "timestamps": evaluation["timestamps"],
                        "actual": evaluation["actual"],
                        "predictions": evaluation["predictions"],
                        "baseline": evaluation["baseline"],
                    }

                    eval_progress.progress(
                        100,
                        text="100% — Existing-model evaluation completed",
                    )
                    eval_status.update(
                        label="✅ Existing-model evaluation completed",
                        state="complete",
                        expanded=True,
                    )

                except Exception as eval_exc:
                    eval_progress.empty()
                    eval_status.update(
                        label="❌ Existing-model evaluation failed",
                        state="error",
                        expanded=True,
                    )
                    eval_status.write(str(eval_exc))

            # Persist evaluation results below the button on subsequent reruns.
            evaluation_done = (
                st.session_state.get("last_evaluated_upload_key")
                == evaluation_key
                and not upload_already_used_for_training
            )
            eval_summary = (
                st.session_state.get("uploaded_evaluation_summary")
                if evaluation_done
                else None
            )

            if upload_already_used_for_training:
                st.session_state["last_evaluated_upload_key"] = None
                st.session_state["uploaded_evaluation_summary"] = None

            if eval_summary:
                xgb_eval = eval_summary["xgb_metrics"]
                base_eval = eval_summary["baseline_metrics"]

                e1, e2, e3, e4 = st.columns(4)
                e1.metric("Unseen-data MAE", f"{xgb_eval['mae']:.2f} kW")
                e2.metric("Unseen-data RMSE", f"{xgb_eval['rmse']:.2f} kW")
                e3.metric("R²", f"{xgb_eval['r2']:.3f}")
                e4.metric("Evaluated rows", f"{eval_summary['rows']:,}")

                comparison = pd.DataFrame(
                    {
                        "Metric": [
                            "MAE",
                            "RMSE",
                            "Breach Recall",
                            "False Alarm Ratio",
                        ],
                        "Existing LSTM": [
                            f"{xgb_eval['mae']:.2f} kW",
                            f"{xgb_eval['rmse']:.2f} kW",
                            (
                                f"{xgb_eval['recall']:.2f}%"
                                if xgb_eval["recall"] is not None
                                else "N/A"
                            ),
                            (
                                f"{xgb_eval['far']:.2f}%"
                                if xgb_eval["far"] is not None
                                else "N/A"
                            ),
                        ],
                        "Previous-Day Baseline": [
                            f"{base_eval['mae']:.2f} kW",
                            f"{base_eval['rmse']:.2f} kW",
                            (
                                f"{base_eval['recall']:.2f}%"
                                if base_eval["recall"] is not None
                                else "N/A"
                            ),
                            (
                                f"{base_eval['far']:.2f}%"
                                if base_eval["far"] is not None
                                else "N/A"
                            ),
                        ],
                    }
                )
                st.dataframe(
                    comparison,
                    use_container_width=True,
                    hide_index=True,
                )

                st.caption(
                    f"Evaluation period: "
                    f"{eval_summary['start']:%d %b %Y %H:%M} to "
                    f"{eval_summary['end']:%d %b %Y %H:%M}. "
                    "No fitting was performed on these uploaded observations during this evaluation."
                )

                # ---------------------------------------------------------
                # Visual generalisation checks on the genuinely unseen data
                # ---------------------------------------------------------
                eval_timestamps = pd.to_datetime(eval_summary["timestamps"])
                eval_actual = np.asarray(eval_summary["actual"], dtype=float)
                eval_pred = np.asarray(eval_summary["predictions"], dtype=float)
                eval_baseline = np.asarray(eval_summary["baseline"], dtype=float)
                eval_residuals = eval_actual - eval_pred

                st.markdown("##### Unseen-data visual evaluation")

                # Plot 1: actual demand vs existing LSTM vs previous-day baseline.
                fig_eval_ts = go.Figure()
                fig_eval_ts.add_trace(
                    go.Scatter(
                        x=eval_timestamps,
                        y=eval_actual,
                        mode="lines",
                        name="Actual Demand",
                        line=dict(width=1.5),
                    )
                )
                fig_eval_ts.add_trace(
                    go.Scatter(
                        x=eval_timestamps,
                        y=eval_pred,
                        mode="lines",
                        name="Existing LSTM",
                        line=dict(width=1.3),
                    )
                )
                fig_eval_ts.add_trace(
                    go.Scatter(
                        x=eval_timestamps,
                        y=eval_baseline,
                        mode="lines",
                        name="Previous-Day Baseline",
                        line=dict(width=1.0, dash="dot"),
                    )
                )
                fig_eval_ts.update_layout(
                    title="Actual vs Existing LSTM vs Previous-Day Baseline",
                    xaxis_title="Timestamp",
                    yaxis_title="Demand (kW)",
                    hovermode="x unified",
                    height=440,
                    margin=dict(l=40, r=20, t=65, b=40),
                    legend=dict(orientation="h", y=1.12, x=0),
                )
                _optivolt_plotly_chart(fig_eval_ts, use_container_width=True)

                # Plot 2: actual vs predicted scatter, with y=x ideal line.
                # Use identical zero-based axes so the visual comparison is not distorted.
                scatter_data_max = float(
                    max(np.max(eval_actual), np.max(eval_pred), 1.0)
                )
                scatter_max = scatter_data_max * 1.05

                fig_eval_scatter = go.Figure()
                fig_eval_scatter.add_trace(
                    go.Scatter(
                        x=eval_actual,
                        y=eval_pred,
                        mode="markers",
                        name="Unseen Observations",
                        marker=dict(size=5, opacity=0.30),
                    )
                )
                fig_eval_scatter.add_trace(
                    go.Scatter(
                        x=[0, scatter_max],
                        y=[0, scatter_max],
                        mode="lines",
                        name="Ideal: Predicted = Actual",
                        line=dict(dash="dash"),
                    )
                )
                fig_eval_scatter.update_layout(
                    title=dict(
                        text="Actual vs Predicted Demand on Unseen Data",
                        x=0.0,
                        xanchor="left",
                    ),
                    xaxis_title="Actual Demand (kW)",
                    yaxis_title="Predicted Demand (kW)",
                    height=460,
                    margin=dict(l=65, r=30, t=95, b=65),
                    legend=dict(
                        orientation="h",
                        y=1.08,
                        x=0,
                        yanchor="bottom",
                        xanchor="left",
                    ),
                )
                fig_eval_scatter.update_xaxes(
                    range=[0, scatter_max],
                    zeroline=False,
                )
                fig_eval_scatter.update_yaxes(
                    range=[0, scatter_max],
                    zeroline=False,
                )
                _optivolt_plotly_chart(fig_eval_scatter, use_container_width=True)

                # Plot 3: residual distribution to show error bias/spread.
                # Reference lines are placed in the legend to avoid overlapping labels.
                mean_residual = float(np.mean(eval_residuals))
                median_residual = float(np.median(eval_residuals))
                residual_ymax = max(
                    1,
                    int(np.histogram(eval_residuals, bins=60)[0].max() * 1.08),
                )

                fig_eval_resid = go.Figure()
                fig_eval_resid.add_trace(
                    go.Histogram(
                        x=eval_residuals,
                        nbinsx=60,
                        name="Residuals",
                        opacity=0.80,
                        showlegend=False,
                    )
                )

                for x_value, label, dash_style in [
                    (0.0, "Zero error", "dash"),
                    (mean_residual, f"Mean: {mean_residual:.2f} kW", "dot"),
                    (median_residual, f"Median: {median_residual:.2f} kW", "dashdot"),
                ]:
                    fig_eval_resid.add_trace(
                        go.Scatter(
                            x=[x_value, x_value],
                            y=[0, residual_ymax],
                            mode="lines",
                            name=label,
                            line=dict(dash=dash_style, width=2),
                            hoverinfo="skip",
                        )
                    )

                fig_eval_resid.update_layout(
                    title=dict(
                        text="Unseen-Data Residual Distribution (Actual − Predicted)",
                        x=0.0,
                        xanchor="left",
                    ),
                    xaxis_title="Residual (kW)",
                    yaxis_title="Frequency",
                    height=440,
                    margin=dict(l=65, r=30, t=120, b=65),
                    bargap=0.03,
                    legend=dict(
                        orientation="h",
                        y=1.04,
                        x=0,
                        yanchor="bottom",
                        xanchor="left",
                    ),
                )
                _optivolt_plotly_chart(fig_eval_resid, use_container_width=True)

                st.caption(
                    "Residual = Actual − Predicted. Values near zero indicate small "
                    "prediction errors; a distribution centred near zero indicates low systematic bias."
                )

                if xgb_eval["mae"] < base_eval["mae"]:
                    st.success(
                        "The existing LSTM model outperforms the previous-day "
                        "baseline on this uploaded dataset. Retraining is optional."
                    )
                else:
                    st.warning(
                        "The existing LSTM model does not outperform the "
                        "previous-day baseline on MAE. Review the results before retraining."
                    )

            st.markdown("#### Step 2 — Retrain only if adaptation is needed")
            st.caption(
                "Retraining fits a new LSTM model to this uploaded dataset "
                "using a chronological 70% training / 15% validation / 15% held-out "
                "test split. The final 15% remains untouched during fitting."
            )

            retrain_clicked = st.button(
                "Retrain LSTM Using Uploaded Data",
                use_container_width=True,
                disabled=(not evaluation_done) or upload_already_used_for_training,
                help=(
                    "This exact file has already been used for model fitting."
                    if upload_already_used_for_training
                    else (
                        "Evaluate the existing model first. Retraining is enabled after "
                        "the unseen-data evaluation has completed."
                    )
                ),
            )

            if upload_already_used_for_training:
                st.caption(
                    "This file has already been used for retraining. Upload newer data "
                    "to perform another genuine unseen-data evaluation."
                )
            elif not evaluation_done:
                st.caption(
                    "Complete Step 1 before retraining so generalisation is measured "
                    "before the model is adapted to the uploaded data."
                )

            if retrain_clicked:
                clean_name = uploaded_depot_label.strip() or "Uploaded Depot"

                if clean_name in REAL_DEPOTS:
                    st.error(
                        f"{clean_name} is a protected built-in Optimise Prime depot. "
                        "Choose a different name for uploaded telemetry."
                    )
                    st.stop()

                progress_bar = st.progress(
                    0,
                    text="Preparing retraining workflow...",
                )
                retrain_status = st.status(
                    "⏳ Retraining in progress",
                    expanded=True,
                    state="running",
                )

                last_message = {"text": None}

                def update_retraining_progress(percent: int, message: str):
                    progress_bar.progress(
                        min(max(percent, 0), 100),
                        text=f"{percent}% — {message}",
                    )
                    if message != last_message["text"]:
                        retrain_status.write(
                            f"**{percent}%** — {message}"
                        )
                        last_message["text"] = message

                try:
                    retrain_status.write(
                        "Model configuration: **LSTM, 96-step lookback with early stopping**"
                    )
                    retrain_status.write(
                        "Uploaded-data split: **70% training / 15% validation / "
                        "15% untouched held-out test**"
                    )

                    # Preserve the existing model's unseen-data predictions before
                    # retraining. These will later be aligned to the NEW model's exact
                    # held-out test timestamps for an apples-to-apples comparison.
                    _eval_model, _eval_bundle = _ensure_project_lstm_for_unseen_eval(pipeline)
                    pre_retrain_eval = evaluate_existing_model_on_uploaded_data(
                        _eval_model,
                        _eval_bundle,
                        raw_uploaded_df,
                        float(uploaded_capacity),
                    )

                    pre_existing_series = pd.Series(
                        np.asarray(pre_retrain_eval["predictions"], dtype=float),
                        index=pd.to_datetime(pre_retrain_eval["timestamps"]),
                    )

                    # This button means retrain, so clear the cached fitted pipeline
                    # to guarantee a new fit rather than returning a cached result.
                    execute_production_ml_pipeline.clear()

                    retrained_pipeline = execute_production_ml_pipeline_with_progress(
                        clean_name,
                        float(uploaded_capacity),
                        int(st.session_state["forecast_horizon"]),
                        raw_uploaded_df,
                        update_retraining_progress,
                    )

                    st.session_state["uploaded_df"] = raw_uploaded_df
                    st.session_state["uploaded_depot_name"] = clean_name
                    st.session_state["uploaded_capacity_kw"] = float(uploaded_capacity)
                    st.session_state["upload_meta"] = {
                        "filename": uploaded_file.name,
                        "rows": len(raw_uploaded_df),
                        "columns": list(raw_uploaded_df.columns),
                        "validation": validation,
                        "split_strategy": (
                            "70% train / 15% validation / 15% held-out test"
                        ),
                        "pre_retrain_evaluation": eval_summary,
                    }
                    st.session_state["current_depot"] = clean_name
                    st.session_state["grid_limit"] = float(uploaded_capacity)
                    st.session_state["warn_threshold"] = round(
                        WARNING_ALPHA * float(uploaded_capacity),
                        1,
                    )
                    st.session_state["last_activated_upload_id"] = upload_id
                    st.session_state["trained_upload_id"] = upload_id
                    st.session_state["trained_upload_filename"] = uploaded_file.name
                    st.session_state["active_uploaded_pipeline"] = retrained_pipeline
                    st.session_state["active_uploaded_pipeline_depot"] = clean_name

                    updated_registry = save_uploaded_depot_state(
                        clean_name,
                        float(uploaded_capacity),
                        raw_uploaded_df,
                        uploaded_file.name,
                        upload_id,
                    )
                    st.session_state["uploaded_depots_registry"] = updated_registry

                    st.session_state["upload_activation_notice"] = {
                        "depot": clean_name,
                        "filename": uploaded_file.name,
                        "completed": True,
                    }

                    completed_meta = retrained_pipeline["metadata"]

                    progress_bar.progress(
                        94,
                        text="94% — Finalising evaluation outputs",
                    )
                    retrain_status.update(
                        label=f"⏳ Finalising results for {clean_name}",
                        state="running",
                        expanded=True,
                    )

                    retrain_status.write(
                        f"Held-out MAE: "
                        f"**{completed_meta['metrics_xgb']['mae']} kW**"
                    )
                    retrain_status.write(
                        f"Held-out RMSE: "
                        f"**{completed_meta['metrics_xgb']['rmse']} kW**"
                    )
                    retrain_status.write(
                        f"Breach Recall: "
                        f"**{completed_meta['metrics_xgb']['recall']}**"
                    )
                    retrain_status.write(
                        f"False Alarm Ratio: "
                        f"**{completed_meta['metrics_xgb']['far']}**"
                    )

                    st.caption(
                        f"Training: {completed_meta.get('train_period', 'N/A')}  |  "
                        f"Validation: {completed_meta.get('validation_period', 'N/A')}  |  "
                        f"Held-out test: {completed_meta.get('test_period', 'N/A')}"
                    )

                    retrained_y_test = retrained_pipeline["y_test"]
                    retrained_test_index = pd.to_datetime(retrained_y_test.index)
                    retrained_actual = np.asarray(retrained_y_test, dtype=float)
                    retrained_pred = np.asarray(
                        retrained_pipeline["xgb_preds"],
                        dtype=float,
                    )

                    existing_on_same_test = (
                        pre_existing_series.reindex(retrained_test_index).to_numpy(dtype=float)
                    )

                    valid_compare = np.isfinite(existing_on_same_test)
                    compare_index = retrained_test_index[valid_compare]
                    compare_actual = retrained_actual[valid_compare]
                    compare_existing = existing_on_same_test[valid_compare]
                    compare_retrained = retrained_pred[valid_compare]

                    progress_bar.progress(
                        97,
                        text="97% — Comparing pre-retraining and retrained performance",
                    )
                    retrain_status.write(
                        "**97%** — Preparing the before-versus-after held-out comparison"
                    )

                    existing_same_metrics = regression_metrics_for_comparison(
                        compare_actual,
                        compare_existing,
                    )
                    retrained_same_metrics = regression_metrics_for_comparison(
                        compare_actual,
                        compare_retrained,
                    )

                    st.session_state["retraining_completion_summary"] = {
                        "upload_id": upload_id,
                        "depot": clean_name,
                        "mae": completed_meta["metrics_xgb"]["mae"],
                        "rmse": completed_meta["metrics_xgb"]["rmse"],
                        "recall": completed_meta["metrics_xgb"]["recall"],
                        "far": completed_meta["metrics_xgb"]["far"],
                        "train_period": completed_meta.get("train_period", "N/A"),
                        "validation_period": completed_meta.get("validation_period", "N/A"),
                        "test_period": completed_meta.get("test_period", "N/A"),
                        "compare_timestamps": compare_index.to_numpy(),
                        "compare_actual": compare_actual,
                        "compare_existing": compare_existing,
                        "compare_retrained": compare_retrained,
                        "existing_same_metrics": existing_same_metrics,
                        "retrained_same_metrics": retrained_same_metrics,
                    }

                    progress_bar.progress(
                        100,
                        text="100% — Retraining, evaluation and result preparation completed",
                    )
                    retrain_status.update(
                        label=f"✅ Retraining completed for {clean_name}",
                        state="complete",
                        expanded=True,
                    )

                    # Rerun so the sidebar is rebuilt immediately with the newly
                    # activated uploaded depot included in the selector. The completed
                    # in-session pipeline is reused, so this rerun does not fit again.
                    st.rerun()

                except Exception as retrain_exc:
                    progress_bar.empty()
                    retrain_status.update(
                        label="❌ Retraining failed",
                        state="error",
                        expanded=True,
                    )
                    retrain_status.write(str(retrain_exc))

            completion = st.session_state.get("retraining_completion_summary")
            if (
                completion
                and completion.get("upload_id") == upload_id
                and completion.get("depot") == st.session_state.get("uploaded_depot_name")
            ):
                st.success(
                    f"✅ Retraining completed for **{completion['depot']}**. "
                    "The new depot is now active and has been added to the left-hand depot selector."
                )

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Held-out MAE", f"{completion['mae']} kW")
                c2.metric("Held-out RMSE", f"{completion['rmse']} kW")
                c3.metric("Breach Recall", f"{completion['recall']}")
                c4.metric("False Alarm Ratio", f"{completion['far']}")

                st.caption(
                    f"Training: {completion['train_period']}  |  "
                    f"Validation: {completion['validation_period']}  |  "
                    f"Held-out test: {completion['test_period']}"
                )

                st.info(
                    "This uploaded file has now contributed to model fitting and is no "
                    "longer valid as unseen data. Upload later/newer telemetry for the "
                    "next genuine generalisation test."
                )

                if (
                    completion.get("compare_timestamps") is not None
                    and completion.get("existing_same_metrics") is not None
                    and completion.get("retrained_same_metrics") is not None
                ):
                    st.markdown("#### Before vs After Retraining")
                    st.caption(
                        "The plots below compare the existing model and the retrained "
                        "model on the exact same untouched held-out test rows. This makes "
                        "the improvement comparison directly comparable."
                    )

                    comp_ts = pd.to_datetime(completion["compare_timestamps"])
                    comp_actual = np.asarray(completion["compare_actual"], dtype=float)
                    comp_existing = np.asarray(completion["compare_existing"], dtype=float)
                    comp_retrained = np.asarray(completion["compare_retrained"], dtype=float)

                    before_m = completion["existing_same_metrics"]
                    after_m = completion["retrained_same_metrics"]

                    # Plot 1: exact same held-out time series before vs after retraining.
                    fig_retrain_ts = go.Figure()
                    fig_retrain_ts.add_trace(
                        go.Scatter(
                            x=comp_ts,
                            y=comp_actual,
                            mode="lines",
                            name="Actual Demand",
                            line=dict(width=1.6),
                        )
                    )
                    fig_retrain_ts.add_trace(
                        go.Scatter(
                            x=comp_ts,
                            y=comp_existing,
                            mode="lines",
                            name="Existing Model Before Retraining",
                            line=dict(width=1.1, dash="dot"),
                        )
                    )
                    fig_retrain_ts.add_trace(
                        go.Scatter(
                            x=comp_ts,
                            y=comp_retrained,
                            mode="lines",
                            name="Retrained LSTM",
                            line=dict(width=1.4),
                        )
                    )
                    fig_retrain_ts.update_layout(
                        title=dict(
                            text="Held-Out Demand: Before vs After Retraining",
                            x=0.0,
                            xanchor="left",
                            y=0.98,
                            yanchor="top",
                        ),
                        xaxis_title="Timestamp",
                        yaxis_title="Demand (kW)",
                        hovermode="x unified",
                        height=470,
                        margin=dict(l=60, r=30, t=125, b=60),
                        legend=dict(
                            orientation="h",
                            y=1.04,
                            x=0,
                            yanchor="bottom",
                            xanchor="left",
                        ),
                    )
                    _optivolt_plotly_chart(fig_retrain_ts, use_container_width=True)

                    # Plot 2: MAE and RMSE before vs after on identical held-out rows.
                    metric_compare = pd.DataFrame(
                        {
                            "Metric": ["MAE", "RMSE"],
                            "Before Retraining": [
                                before_m["mae"],
                                before_m["rmse"],
                            ],
                            "After Retraining": [
                                after_m["mae"],
                                after_m["rmse"],
                            ],
                        }
                    )
                    fig_metric_compare = go.Figure()
                    fig_metric_compare.add_trace(
                        go.Bar(
                            x=metric_compare["Metric"],
                            y=metric_compare["Before Retraining"],
                            name="Before Retraining",
                            text=[
                                f"{v:.2f} kW"
                                for v in metric_compare["Before Retraining"]
                            ],
                            textposition="outside",
                        )
                    )
                    fig_metric_compare.add_trace(
                        go.Bar(
                            x=metric_compare["Metric"],
                            y=metric_compare["After Retraining"],
                            name="After Retraining",
                            text=[
                                f"{v:.2f} kW"
                                for v in metric_compare["After Retraining"]
                            ],
                            textposition="outside",
                        )
                    )
                    fig_metric_compare.update_layout(
                        title=dict(
                            text="Error Metrics Before vs After Retraining",
                            x=0.0,
                            xanchor="left",
                            y=0.98,
                            yanchor="top",
                        ),
                        xaxis_title="Metric",
                        yaxis_title="Error (kW) — lower is better",
                        barmode="group",
                        height=420,
                        margin=dict(l=60, r=30, t=120, b=60),
                        legend=dict(
                            orientation="h",
                            y=1.04,
                            x=0,
                            yanchor="bottom",
                            xanchor="left",
                        ),
                    )
                    _optivolt_plotly_chart(
                        fig_metric_compare,
                        use_container_width=True,
                    )

                    # Plot 3: residual distributions on identical held-out rows.
                    before_resid = comp_actual - comp_existing
                    after_resid = comp_actual - comp_retrained

                    resid_min = float(min(np.min(before_resid), np.min(after_resid)))
                    resid_max = float(max(np.max(before_resid), np.max(after_resid)))
                    bin_size = max((resid_max - resid_min) / 45.0, 0.25)

                    before_mean = float(np.mean(before_resid))
                    after_mean = float(np.mean(after_resid))
                    before_median = float(np.median(before_resid))
                    after_median = float(np.median(after_resid))

                    fig_resid_compare = go.Figure()
                    fig_resid_compare.add_trace(
                        go.Histogram(
                            x=before_resid,
                            xbins=dict(
                                start=resid_min,
                                end=resid_max,
                                size=bin_size,
                            ),
                            name="Before Retraining",
                            opacity=0.50,
                        )
                    )
                    fig_resid_compare.add_trace(
                        go.Histogram(
                            x=after_resid,
                            xbins=dict(
                                start=resid_min,
                                end=resid_max,
                                size=bin_size,
                            ),
                            name="After Retraining",
                            opacity=0.50,
                        )
                    )

                    # Zero-error reference as a trace so it appears cleanly in the legend.
                    hist_max = max(
                        np.histogram(before_resid, bins=45, range=(resid_min, resid_max))[0].max(),
                        np.histogram(after_resid, bins=45, range=(resid_min, resid_max))[0].max(),
                    )
                    fig_resid_compare.add_trace(
                        go.Scatter(
                            x=[0, 0],
                            y=[0, float(hist_max) * 1.08],
                            mode="lines",
                            name="Zero Error",
                            line=dict(dash="dash", width=2),
                            hoverinfo="skip",
                        )
                    )

                    fig_resid_compare.update_layout(
                        title=dict(
                            text="Held-Out Residual Distribution Before vs After Retraining",
                            x=0.0,
                            xanchor="left",
                            y=0.98,
                            yanchor="top",
                        ),
                        xaxis_title="Residual (Actual − Predicted) kW",
                        yaxis_title="Frequency",
                        barmode="overlay",
                        height=440,
                        margin=dict(l=60, r=30, t=125, b=60),
                        legend=dict(
                            orientation="h",
                            y=1.04,
                            x=0,
                            yanchor="bottom",
                            xanchor="left",
                        ),
                    )
                    _optivolt_plotly_chart(
                        fig_resid_compare,
                        use_container_width=True,
                    )
                    st.caption(
                        f"Residual = Actual − Predicted. "
                        f"Before retraining: mean {before_mean:.2f} kW, median {before_median:.2f} kW. "
                        f"After retraining: mean {after_mean:.2f} kW, median {after_median:.2f} kW. "
                        "A tighter distribution centred closer to zero indicates better calibration."
                    )

                    mae_change = before_m["mae"] - after_m["mae"]
                    rmse_change = before_m["rmse"] - after_m["rmse"]

                    if mae_change > 0 and rmse_change > 0:
                        st.success(
                            f"Retraining improved performance on the identical held-out "
                            f"rows: MAE reduced by **{mae_change:.2f} kW** and RMSE "
                            f"reduced by **{rmse_change:.2f} kW**."
                        )
                    else:
                        st.warning(
                            "Retraining did not improve both MAE and RMSE on the identical "
                            "held-out rows. Review the plots and metrics before adopting "
                            "the retrained model operationally."
                        )

        except Exception as exc:
            st.error(f"Upload validation failed: {exc}")

    elif st.session_state.get("uploaded_depots_registry"):
        st.info(
            f"{len(st.session_state['uploaded_depots_registry'])} uploaded depot(s) are "
            "available. Select any of them from the left-hand depot selector."
        )

elif nav_selection == "📈 Demand Forecast":
    st.markdown(
        '<div class="ov-forecast-banner">'
        '<span class="ov-forecast-eyebrow">OPTIVOLT · FORECAST INTELLIGENCE</span>'
        '<strong>Demand forecast &amp; capacity planning</strong>'
        '<span>Explore observed charging demand and saved LSTM projections, with configurable forecast horizons.</span>'
        '</div>', unsafe_allow_html=True,
    )
    st.markdown("### Forecast Comparison Horizon")
    st.caption(
        "Use either control to change the active forecast horizon. "
        "The Demand Forecast selector and sidebar Forecast Horizon are synchronised. "
        "Changing the horizon refreshes the recursive forecast without retraining the LSTM."
    )

    st.caption("7–30 day forecasts combine the saved LSTM's first 72 hours with weekday/time-of-day patterns from the previous 60 days (5,760 readings). The saved LSTM still uses its original 96-reading input window.")
    comparison_horizons = [2, 4, 6, 12, 24, 48, 72, 168, 336, 720]

    st.radio(
        "Compare horizon",
        comparison_horizons,
        format_func=lambda h: f"{h // 24}d" if h >= 168 else f"{h}h",
        horizontal=True,
        label_visibility="collapsed",
        key="demand_forecast_horizon_compare",
        on_change=_request_horizon_from_forecast_page,
    )

    forecast_compare_horizon = int(st.session_state["forecast_horizon"])

    # The main production pipeline has already been prepared using the same
    # canonical horizon. Built-in depots use pretrained LSTM artifacts; uploaded
    # depots reuse the already-trained in-session model and only regenerate the
    # recursive forecast when the horizon changes.
    compare_future_times = pd.DatetimeIndex(pd.to_datetime(pipeline["future_times"]))
    compare_forecast = np.asarray(pipeline["future_forecast"], dtype=float)

    compare_steps = int(forecast_compare_horizon * 60 / SAMPLING_MINUTES)
    compare_future_times = compare_future_times[:compare_steps]
    compare_forecast = compare_forecast[:compare_steps]

    if compare_forecast.size == 0:
        st.error("No forecast values are available for the selected horizon.")
        st.stop()

    compare_lower = np.clip(compare_forecast + residual_q10, 0, None)
    compare_upper = np.clip(compare_forecast + residual_q90, 0, None)

    compare_peak_index = int(np.argmax(compare_forecast))
    compare_predicted_peak = float(compare_forecast[compare_peak_index])
    compare_peak_lower = float(compare_lower[compare_peak_index])
    compare_peak_upper = float(compare_upper[compare_peak_index])

    compare_breaches = np.where(
        compare_forecast >= float(st.session_state["grid_limit"])
    )[0]
    compare_warnings = np.where(
        compare_forecast >= float(st.session_state["warn_threshold"])
    )[0]

    compare_breach_runs = _consecutive_index_runs(compare_breaches)
    compare_total_breach_minutes = int(
        len(compare_breaches) * SAMPLING_MINUTES
    )

    if compare_breach_runs:
        compare_first_breach_start_idx, _ = compare_breach_runs[0]
        compare_first_breach_start_time = compare_future_times[
            compare_first_breach_start_idx
        ]
    else:
        compare_first_breach_start_time = None

    st.markdown(
        f"""
        <h1 style="
            font-size: 2.65rem;
            line-height: 1.08;
            margin-bottom: 0.35rem;
            white-space: nowrap;
            color: #0F172A;
        ">
            📈 Historical Demand & {forecast_compare_horizon}-Hour Forecast
        </h1>
        """,
        unsafe_allow_html=True,
    )

    st.caption(
        "Historical observed demand is shown up to the forecast start. "
        f"The dashed green line is the {forecast_compare_horizon}-hour LSTM forecast based on the "
        "latest available project data. The shaded area is an empirical 80% forecast range "
        "derived from held-out residuals."
    )

    compare_available_headroom = (
        float(st.session_state["grid_limit"]) - compare_predicted_peak
    )
    compare_first_warning_text = (
        compare_future_times[compare_warnings[0]].strftime("%d %b %H:%M")
        if len(compare_warnings) > 0
        else "None"
    )
    compare_first_breach_text = (
        compare_first_breach_start_time.strftime("%d %b %H:%M")
        if compare_first_breach_start_time is not None
        else "None"
    )
    compare_breach_duration_text = (
        f"{compare_total_breach_minutes // 60}h "
        f"{compare_total_breach_minutes % 60:02d}m"
        if compare_total_breach_minutes > 0
        else "0 min"
    )

    headroom_class = (
        "ov-safe" if compare_available_headroom > 0 else "ov-danger"
    )
    warning_class = (
        "ov-warning" if len(compare_warnings) > 0 else "ov-safe"
    )
    breach_class = (
        "ov-danger" if len(compare_breaches) > 0 else "ov-safe"
    )

    st.markdown(
        f"""
        <div class="ov-status-strip">
            <div class="ov-status-card ov-model">
                <div class="label">Predicted Peak</div>
                <div class="value">{compare_predicted_peak:.1f} kW</div>
            </div>
            <div class="ov-status-card {headroom_class}">
                <div class="label">Available Headroom</div>
                <div class="value">{compare_available_headroom:.1f} kW</div>
            </div>
            <div class="ov-status-card {warning_class}">
                <div class="label">First Warning</div>
                <div class="value">{compare_first_warning_text}</div>
            </div>
            <div class="ov-status-card {breach_class}">
                <div class="label">First Breach</div>
                <div class="value">{compare_first_breach_text}</div>
            </div>
            <div class="ov-status-card {breach_class}">
                <div class="label">Breach Duration</div>
                <div class="value">{compare_breach_duration_text}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    fig = go.Figure()
    hist_x = history_series.index[-192:]
    fig.add_trace(
        go.Scatter(
            x=hist_x,
            y=history_series.values[-192:],
            name="Actual Demand",
            line=dict(color="#0F172A"),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=compare_future_times,
            y=compare_upper,
            mode="lines",
            line=dict(width=0),
            hoverinfo="skip",
            showlegend=False,
            name="Upper forecast range",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=compare_future_times,
            y=compare_lower,
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(16,185,129,0.16)",
            name="Empirical 80% Forecast Range",
            hovertemplate=(
                "%{x|%d %b %H:%M}<br>Lower range: %{y:.2f} kW<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=compare_future_times,
            y=compare_forecast,
            name="LSTM Forecast",
            line=dict(color="#10B981", width=2.4, dash="dash"),
            hovertemplate=(
                "%{x|%d %b %H:%M}<br>Forecast: %{y:.2f} kW<extra></extra>"
            ),
        )
    )

    fig.add_shape(
        type="line",
        x0=hist_x[0],
        y0=st.session_state["grid_limit"],
        x1=compare_future_times[-1],
        y1=st.session_state["grid_limit"],
        line=dict(color="#EF4444", width=2),
    )
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="lines",
            line=dict(color="#EF4444", width=2),
            name="Grid Capacity Threshold",
        )
    )

    fig.add_shape(
        type="line",
        x0=hist_x[0],
        y0=st.session_state["warn_threshold"],
        x1=compare_future_times[-1],
        y1=st.session_state["warn_threshold"],
        line=dict(color="#F59E0B", dash="dot"),
    )
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="lines",
            line=dict(color="#F59E0B", dash="dot"),
            name="Warning Threshold",
        )
    )

    fig.add_shape(
        type="line",
        x0=hist_x[-1],
        y0=0,
        x1=hist_x[-1],
        y1=compare_predicted_peak * 1.2,
        line=dict(color="#64748B", dash="dash"),
    )
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="lines",
            line=dict(color="#64748B", dash="dash"),
            name="Forecast Start",
        )
    )

    fig.update_layout(
        template="plotly_white",
        height=440,
        legend=dict(orientation="h", y=1.15),
    )
    _optivolt_plotly_chart(fig, use_container_width=True)

    with st.expander("About the empirical 80% forecast range"):
        st.write(
            f"At the predicted peak, the empirical range is "
            f"{compare_peak_lower:.1f}–{compare_peak_upper:.1f} kW. "
            "It is calculated by applying the 10th and 90th percentiles of "
            "held-out forecast residuals to the recursive LSTM forecast. "
            "It is an uncertainty indicator for operational interpretation "
            "and is not a formal probabilistic confidence interval."
        )
        st.caption(
            "Held-out residuals come from the same historical project dataset "
            "used for model evaluation."
        )

elif nav_selection == "🚗 Scenario Analysis":
    _depot_workspace_navy_style()
    st.title("🚗 Fleet Growth & Capacity Planning")
    st.caption(
        "First predict the selected depot’s future electricity demand with its saved LSTM. "
        "Then apply operational changes and compare the resulting demand against grid capacity."
    )
    st.markdown("**How this page works:** Historical depot readings → saved LSTM baseline → "
                "planning adjustments → forecast and capacity comparison")

    # Forecast dates are independently editable, but default to the last period
    # selected in Demand Prediction when it is available.
    _planning_depot = st.session_state.get("current_depot")
    # Read the same saved thresholds as Demand Prediction, not a forecast snapshot.
    from depot_updates import configured_thresholds as _configured_thresholds
    try:
        st.session_state["grid_limit"], st.session_state["warn_threshold"] = _configured_thresholds(_planning_depot)
    except (ValueError, OSError) as exc:
        st.error(f"Check Depot Setup: {exc}")
        st.stop()

    try:
        import forecast_results_store as _planning_forecast_store
        _planning_payload = _planning_forecast_store.load(_planning_depot) if _planning_depot else None
    except (ImportError, FileNotFoundError, OSError, ValueError, KeyError):
        _planning_payload = None

    _default_start = pd.Timestamp("2026-11-09 00:00")
    _default_end = _default_start + pd.Timedelta(hours=72)
    if _planning_payload:
        try:
            _saved_times = pd.DatetimeIndex(pd.to_datetime(_planning_payload["timestamps"]))
            if len(_saved_times):
                _default_start = _saved_times[0]
                _default_end = _saved_times[-1] + pd.Timedelta(minutes=SAMPLING_MINUTES)
        except (KeyError, ValueError, TypeError):
            pass

    # Show the real source and model used, rather than implying the dates below are historical data.
    _source_history = history_series.sort_index().dropna()
    _source_start = _source_history.index.min() if len(_source_history) else None
    _source_end = _source_history.index.max() if len(_source_history) else None
    _source_label = ("UKPN / Optimise Prime historical depot demand"
                     if _planning_depot in REAL_DEPOTS else "Uploaded depot historical demand")
    _model_ready = pipeline.get("model") is not None and isinstance(pipeline.get("feature_cols"), dict)
    # Do not silently borrow another depot's trained pipeline for planning.
    _active_name = st.session_state.get("current_depot")
    if _active_name != _planning_depot:
        st.error("The active forecasting pipeline does not match the selected depot. Please reselect the depot.")
        st.stop()
    # Explicit model borrowing: keep selected depot's own history and capacity.
    _planning_model = pipeline.get("model")
    _planning_scalers = pipeline.get("feature_cols")
    _borrowed_from = None
    if not _model_ready:
        st.warning("No active LSTM is available for this depot. You may choose a compatible saved model from another depot, while retaining this depot's own historical readings.")
        # Only offer source depots with actual saved artifacts. A displayed option
        # must be a loadable model, not merely a depot name.
        _borrow_options = [
            name for name in sorted(set(REAL_DEPOTS) | set(st.session_state.get("uploaded_depots_registry", {})))
            if name != _planning_depot
            and (MODEL_DIR / f"{_model_slug(name)}.keras").is_file()
            and (MODEL_DIR / f"{_model_slug(name)}_scalers.npz").is_file()
        ]
        if not _borrow_options:
            st.info("No other depot currently has a compatible saved LSTM model available to borrow.")
        _borrow_choice = st.selectbox("Borrow a saved LSTM model trained on", ["Do not borrow"] + _borrow_options, key="planning_borrow_source")
        if _borrow_choice != "Do not borrow":
            try:
                _planning_model, _planning_scalers, _borrow_meta = _load_saved_builtin_model(_borrow_choice, _saved_lstm_artifact_signature(_borrow_choice))
                _input_shape = tuple(_planning_model.input_shape[1:])
                if _input_shape != (LSTM_LOOKBACK, 1):
                    raise ValueError(f"Source model expects {_input_shape}; this workflow requires ({LSTM_LOOKBACK}, 1).")
                if not all(key in _planning_scalers for key in ("x_scaler", "y_scaler")):
                    raise ValueError("Source model does not contain the required demand scalers.")
                # The 96 input readings must be consecutive, not merely present.
                _candidate_history = _source_history[~_source_history.index.duplicated(keep="last")]
                _step = pd.Timedelta(minutes=SAMPLING_MINUTES)
                _model_ready = any(
                    bool(np.all(np.diff(_candidate_history.index[i-LSTM_LOOKBACK:i].asi8)
                                == _step.value))
                    for i in range(LSTM_LOOKBACK, len(_candidate_history) + 1)
                )
                _borrowed_from = _borrow_choice
                if _model_ready:
                    st.info(f"Using {_borrow_choice}-trained LSTM with {_planning_depot}'s own observations. Transfer accuracy has not been established; validate before operational use.")
                else:
                    st.warning("The selected depot needs at least 96 valid consecutive readings to initialise a forecast.")
            except Exception as _borrow_error:
                st.error(f"Could not load the borrowed model: {_borrow_error}")
                _model_ready = False
    else:
        st.caption(f"Forecast model source: {_planning_depot} (own saved LSTM)")
    if _borrowed_from:
        st.caption(f"Planning target depot: {_planning_depot} · Trained model source: {_borrowed_from} (transfer forecast; accuracy on this depot is unverified)")
    # Presentation only: model, source and observation values are taken from the
    # existing pipeline and data series; no forecast calculations are changed.
    from html import escape as _esc_card
    _date_range = (f"{_source_start:%d %b %Y} – {_source_end:%d %b %Y}"
                   if _source_start is not None else "No observations available")
    st.markdown("""<style>
    .ov-plan-panel{background:linear-gradient(115deg,#102449,#1b4777);padding:22px;
      border-radius:18px;box-shadow:0 8px 22px rgba(12,34,69,.13);margin:12px 0 18px}
    .ov-plan-panel *{color:#fff!important;-webkit-text-fill-color:#fff!important}
    .ov-plan-panel h3{font-size:22px!important;margin:0 0 6px!important}
    .ov-plan-panel .sub{font-size:13px;color:#d6e7f6!important;-webkit-text-fill-color:#d6e7f6!important}
    .ov-plan-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:17px 0}
    .ov-plan-item{background:#204b7b;border:1px solid #3a6491;border-radius:13px;padding:16px}
    .ov-plan-item small{display:block;color:#a5eee7!important;-webkit-text-fill-color:#a5eee7!important;
      font-weight:800;letter-spacing:.08em;margin-bottom:8px}
    .ov-plan-item strong{font-size:19px;font-weight:800;overflow-wrap:anywhere}
    .ov-plan-footer{border-top:1px solid #41658d;padding-top:12px;font-size:13px;line-height:1.5}
    @media(max-width:760px){.ov-plan-grid{grid-template-columns:1fr}}
    </style>""", unsafe_allow_html=True)
    st.markdown(f"""<section class="ov-plan-panel">
    <h3>Depot Data &amp; Forecasting Model</h3>
    <div class="sub">Verified inputs for the selected depot's baseline demand forecast</div>
    <div class="ov-plan-grid">
      <div class="ov-plan-item"><small>SELECTED DEPOT</small><strong>{_esc_card(str(_planning_depot or 'Not selected'))}</strong></div>
      <div class="ov-plan-item"><small>HISTORICAL DATA SOURCE</small><strong>{_esc_card(str(_source_label))}</strong></div>
      <div class="ov-plan-item"><small>MODEL SOURCE</small><strong>{_esc_card(str(_borrowed_from or _planning_depot)) if _model_ready else 'No compatible model'}</strong></div>
    </div>
    <div class="ov-plan-footer">Observed data: {_esc_card(_date_range)} · {len(_source_history):,} readings · {SAMPLING_MINUTES}-minute intervals.<br>
    Future forecast dates are separate from historical observations.</div>
    </section>""", unsafe_allow_html=True)

    if not _model_ready:
        st.warning(f"No usable LSTM baseline for {_planning_depot}. Choose a compatible saved model above or train a model for this depot. Forecast generation must remain disabled until inputs are valid.")
    st.markdown("""<style>
    .st-key-ov_baseline_config {background:#10294b !important;border:1px solid #315578 !important;border-radius:18px !important;padding:22px !important;}
    .st-key-ov_baseline_config [data-testid="stMarkdownContainer"] :is(p,h3,span),
    .st-key-ov_baseline_config [data-testid="stCaptionContainer"] *,
    .st-key-ov_baseline_config [data-testid="stWidgetLabel"] *,
    .st-key-ov_baseline_config [data-testid="stRadio"] label * {color:#e5efff !important;-webkit-text-fill-color:#e5efff !important;}
    .st-key-ov_baseline_config [data-testid="stMarkdownContainer"] h3 {color:#8ce3da !important;-webkit-text-fill-color:#8ce3da !important;}
    .st-key-ov_baseline_config [data-testid="stWidgetLabel"] svg,
    .st-key-ov_baseline_config [data-testid="stTooltipIcon"] svg {color:#8ce3da !important;fill:currentColor !important;}
    .st-key-ov_baseline_config [data-testid="stMetric"] {background:#1c4068;border-radius:12px;padding:14px;}
    .st-key-ov_baseline_config [data-testid="stMetricLabel"] * {color:#cbdcf0 !important;-webkit-text-fill-color:#cbdcf0 !important;}
    .st-key-ov_baseline_config [data-testid="stMetricValue"] * {color:#8ce3da !important;-webkit-text-fill-color:#8ce3da !important;}
    .st-key-ov_baseline_config input,.st-key-ov_baseline_config [data-baseweb="select"] * {color:#17365d !important;-webkit-text-fill-color:#17365d !important;}
    .st-key-ov_baseline_config [data-testid="stAlert"] [data-testid="stMarkdownContainer"] * {color:#17365d !important;-webkit-text-fill-color:#17365d !important;}
    .st-key-ov_baseline_config button[kind="primary"] * {color:white !important;-webkit-text-fill-color:white !important;}
    </style>""", unsafe_allow_html=True)
    with st.container(key="ov_baseline_config"):
        st.markdown("### Step 1 — LSTM Baseline Demand Forecast")
        from streamlit.components.v1 import html as _baseline_intro_frame
        _baseline_intro_frame(
            '<!doctype html><html><head><style>html,body{margin:0;background:#10294b !important;}'
            'body p{margin:0;color:#ffffff !important;-webkit-text-fill-color:#ffffff !important;'
            'font:16px/1.5 Arial,sans-serif;}</style></head><body>'
            '<p>Generate an electricity demand forecast before applying fleet growth and charging-management scenarios. No model retraining occurs.</p></body></html>',
            height=64, scrolling=False)
        _time_choices = [f"{hour:02d}:{minute:02d}" for hour in range(24) for minute in (0, 15, 30, 45)]
        _duration_label = st.radio(
            "Forecast duration",
            ["24 hours", "48 hours", "72 hours", "7 days", "14 days", "30 days", "Custom date range"],
            index=2, horizontal=True, key="planning_duration_choice",

        )
        _baseline_intro_frame(
            '<html><body style="margin:0;background:#10294b"><p style="margin:0;color:#e5efff !important;-webkit-text-fill-color:#e5efff !important;font:14px/1.4 Arial,sans-serif">Choose a quick duration or select Custom date range to specify an end date and time.</p></body></html>',
            height=44, scrolling=False)
        _date_col1, _time_col1 = st.columns([2, 1])
        with _date_col1:
            _start_day = st.date_input("Forecast From — date", value=_default_start.date(), key="planning_from_date")
        with _time_col1:
            _start_clock = st.selectbox("From — time", _time_choices,
                index=_time_choices.index(_default_start.strftime("%H:%M")), key="planning_from_clock")
        _period_start = pd.Timestamp(f"{_start_day} {_start_clock}")
        if _duration_label == "Custom date range":
            _date_col2, _time_col2 = st.columns([2, 1])
            with _date_col2:
                _end_day = st.date_input("Forecast To — date", value=_default_end.date(), key="planning_to_date")
            with _time_col2:
                _end_clock = st.selectbox("To — time", _time_choices,
                    index=_time_choices.index(_default_end.strftime("%H:%M")), key="planning_to_clock")
            _period_end = pd.Timestamp(f"{_end_day} {_end_clock}")
        else:
            _duration_hours = int(_duration_label.split()[0]) * (24 if "days" in _duration_label else 1)
            _period_end = _period_start + pd.Timedelta(hours=_duration_hours)


        _steps = int((_period_end - _period_start) / pd.Timedelta(minutes=SAMPLING_MINUTES))
        if _steps < 1 or _steps > 2880:
            st.error("Choose a forecast period greater than zero and no longer than 30 days.")
            st.stop()
        _requested_times = pd.date_range(_period_start, periods=_steps, freq=f"{SAMPLING_MINUTES}min")
        from streamlit.components.v1 import html as _baseline_frame
        _hours = _steps / STEPS_PER_HOUR
        _horizon_display = f"{_hours / 24:g} days" if _hours >= 24 and _hours % 24 == 0 else f"{_hours:g} hours"
        _baseline_tiles = "".join(
            f'<div class="tile"><div class="label">{label}</div><strong>{value}</strong></div>'
            for label, value in (("Forecast duration", _horizon_display),
                                 ("Forecast intervals", f"{_steps:,}"),
                                 ("Interval resolution", f"{SAMPLING_MINUTES} min")))
        _baseline_frame(
            '<style>body{margin:0;font:16px Arial,sans-serif;color:#fff;background:#10294b}'
            '.tiles{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}'
            '.tile{background:#1c4068;border:1px solid #41658d;border-radius:12px;padding:14px;min-width:0}'
            '.label{color:#d5e4f5;font-size:13px;margin-bottom:8px}strong{color:#8ce3da;font-size:24px}'
            '.dates{color:#e5efff;line-height:1.5;margin-top:12px;font-size:14px}'
            '</style><div class="tiles">' + _baseline_tiles + '</div>'
            f'<div class="dates">Forecast starts: {_period_start:%d %b %Y, %H:%M}<br>'
            f'Forecast ends: {_period_end:%d %b %Y, %H:%M} (end exclusive)</div>',
            height=165, scrolling=True)

        planning_threshold = float(st.session_state["grid_limit"])
        warning_threshold = float(st.session_state["warn_threshold"])
        _saved_valid = False
        if _planning_payload:
            try:
                _candidate_times = pd.DatetimeIndex(pd.to_datetime(_planning_payload["timestamps"]))
                _candidate_values = np.asarray(_planning_payload["demand_kw"], dtype=float)
                _saved_valid = (len(_candidate_values) == len(_requested_times)
                    and bool(np.all(np.isfinite(_candidate_values)))
                    and _candidate_times.equals(_requested_times))
            except (KeyError, ValueError, TypeError):
                _saved_valid = False

        _planning_cache = st.session_state.setdefault("planning_generated_baselines", {})
        _planning_history_hash = hashlib.sha256(
            pd.util.hash_pandas_object(_source_history, index=True).values.tobytes()
        ).hexdigest()[:16]
        _planning_model_source = _borrowed_from or _planning_depot
        _planning_model_file = MODEL_DIR / f"{_model_slug(_planning_model_source)}.keras"
        _planning_model_stamp = (
            (_planning_model_file.stat().st_size, _planning_model_file.stat().st_mtime_ns)
            if _planning_model_file.exists() else id(_planning_model)
        )
        _planning_key = (_planning_depot, _planning_model_source, _planning_model_stamp,
                         _planning_history_hash, _period_start.isoformat(), _period_end.isoformat())
        if st.button("Generate LSTM baseline demand forecast", type="primary", key="planning_generate_baseline", disabled=not _model_ready):
            try:
                # Prefer a matching weekday, but do not require a complete calendar
                # day: the LSTM needs 96 *consecutive* 15-minute observations.
                _hist = history_series.sort_index().dropna()
                _hist = _hist[~_hist.index.duplicated(keep="last")]
                _target_weekday = (_period_start - pd.Timedelta(days=1)).weekday()
                _eligible = []
                _interval = pd.Timedelta(minutes=SAMPLING_MINUTES)
                for _end_pos in range(LSTM_LOOKBACK - 1, len(_hist)):
                    _window = _hist.iloc[_end_pos - LSTM_LOOKBACK + 1:_end_pos + 1]
                    _deltas = _window.index[1:] - _window.index[:-1]
                    if bool(np.all(_deltas == _interval)) and bool(np.isfinite(_window.to_numpy(dtype=float)).all()):
                        _eligible.append(_window)
                if not _eligible:
                    raise ValueError(
                        "No 96 consecutive valid 15-minute historical readings are available "
                        "to initialise the saved LSTM. Check depot demand data and timestamps."
                    )
                # Prioritise a complete window ending on the target weekday,
                # otherwise use the most recent valid 24-hour window.
                _weekday_matches = [w for w in _eligible if w.index[-1].weekday() == _target_weekday]
                _reference_day = (_weekday_matches or _eligible)[-1]
                _seed_times = pd.date_range(end=_period_start - _interval,
                    periods=LSTM_LOOKBACK, freq=f"{SAMPLING_MINUTES}min")
                _seed = pd.Series(_reference_day.to_numpy(dtype=float), index=_seed_times)
                _model = _planning_model
                _scalers = _planning_scalers
                with st.spinner("Running the saved LSTM over the selected forecast period..."):
                    # Round up to full hours, then trim to the requested 15-minute end.
                    _, _values = (_forecast_with_60_day_context(
                        _model, _source_history, _scalers, int(np.ceil(_steps / STEPS_PER_HOUR)),
                        target_start=_period_start) if _steps > 288 else
                        _recursive_forecast(_model, _seed, _scalers, int(np.ceil(_steps / STEPS_PER_HOUR))))
                _planning_cache[_planning_key] = np.asarray(_values[:_steps], dtype=float)

            except Exception as exc:
                st.error(f"Could not generate the LSTM baseline: {exc}")

        _has_model_baseline = False
        if _planning_key in _planning_cache and len(_planning_cache[_planning_key]) == _steps:
            _has_model_baseline = True
            scenario_time_index = _requested_times
            base_forecast = np.asarray(_planning_cache[_planning_key], dtype=float)

        elif (_saved_valid and _borrowed_from is None and _model_ready
              and str(_planning_payload.get("depot", _planning_depot)) == str(_planning_depot)
              and str(_planning_payload.get("source_model_depot", _planning_depot)) == str(_planning_depot)):
            # A forecast saved using this depot's own model must never be silently
            # relabelled as a forecast from a borrowed model.
            _has_model_baseline = True
            scenario_time_index = _requested_times
            base_forecast = _candidate_values

        else:
            # Planning controls remain visible before inference. This is a historical
            # pattern reference, explicitly NOT an LSTM-generated forecast.
            _history_reference = history_series.sort_index().dropna()
            _reference = pd.Series(_history_reference.to_numpy(dtype=float), index=_history_reference.index)
            _weekday_hour = _reference.groupby([_reference.index.weekday,
                _reference.index.hour, _reference.index.minute]).median()
            _overall = float(_reference.median())
            base_forecast = np.asarray([
                float(_weekday_hour.get((t.weekday(), t.hour, t.minute), _overall))
                for t in _requested_times], dtype=float)
            scenario_time_index = _requested_times
            st.warning("Awaiting baseline forecast — generate the LSTM baseline before assessing planning changes. "
                       "The historical-pattern reference is for context only, not an LSTM prediction.")
        if _has_model_baseline:
            _baseline_origin = "Generated baseline" if _planning_key in _planning_cache else "Saved Demand Prediction forecast"
            _baseline_frame(
                '<style>body{margin:0;background:#10294b;font:16px Arial,sans-serif;color:#fff}'
                '.ready{border-top:1px solid #496786;padding:12px 0;line-height:1.5}'
                'strong{color:#86efac;font-size:20px}small{color:#d5e4f5}</style>'
                '<div class="ready"><strong>✓ Baseline forecast ready</strong><br>'
                f'{_esc_card(str(_planning_depot))} · {_steps:,} forecast intervals<br>'
                f'<small>{_baseline_origin} · Model: {_esc_card(str(_planning_model_source))}<br>'
                'Proceed to the planning conditions below.</small></div>', height=130, scrolling=True)

    # ------------------------------------------------------------
    # Wide-range scenario presets
    # ------------------------------------------------------------
    scenario_presets = {
        "Current operations": {
            "growth_pct": 0,
            "reduction_pct": 0,
            "fixed_load_kw": 0.0,
            "coincidence_pct": 0,
            "flexible_pct": 0,
            "shift_hours": 0.0,
            "stress_enabled": False,
            "stress_start_hour": 2.0,
            "stress_duration_hours": 1.0,
            "stress_uplift_pct": 0,
            "cap_enabled": False,
            "load_cap_kw": warning_threshold,
        },
        "+10% fleet growth": {
            "growth_pct": 10,
            "reduction_pct": 0,
            "fixed_load_kw": 0.0,
            "coincidence_pct": 0,
            "flexible_pct": 0,
            "shift_hours": 0.0,
            "stress_enabled": False,
            "stress_start_hour": 2.0,
            "stress_duration_hours": 1.0,
            "stress_uplift_pct": 0,
            "cap_enabled": False,
            "load_cap_kw": warning_threshold,
        },
        "+20% fleet growth": {
            "growth_pct": 20,
            "reduction_pct": 0,
            "fixed_load_kw": 0.0,
            "coincidence_pct": 0,
            "flexible_pct": 0,
            "shift_hours": 0.0,
            "stress_enabled": False,
            "stress_start_hour": 2.0,
            "stress_duration_hours": 1.0,
            "stress_uplift_pct": 0,
            "cap_enabled": False,
            "load_cap_kw": warning_threshold,
        },
        "Managed charging": {
            "growth_pct": 0,
            "reduction_pct": 15,
            "fixed_load_kw": 0.0,
            "coincidence_pct": 0,
            "flexible_pct": 35,
            "shift_hours": 1.0,
            "stress_enabled": False,
            "stress_start_hour": 2.0,
            "stress_duration_hours": 1.0,
            "stress_uplift_pct": 0,
            "cap_enabled": False,
            "load_cap_kw": warning_threshold,
        },
        "20% growth + managed charging": {
            "growth_pct": 20,
            "reduction_pct": 15,
            "fixed_load_kw": 0.0,
            "coincidence_pct": 0,
            "flexible_pct": 40,
            "shift_hours": 1.0,
            "stress_enabled": False,
            "stress_start_hour": 2.0,
            "stress_duration_hours": 1.0,
            "stress_uplift_pct": 0,
            "cap_enabled": False,
            "load_cap_kw": warning_threshold,
        },
        "High coincidence charging": {
            "growth_pct": 0,
            "reduction_pct": 0,
            "fixed_load_kw": 0.0,
            "coincidence_pct": 35,
            "flexible_pct": 0,
            "shift_hours": 0.0,
            "stress_enabled": False,
            "stress_start_hour": 2.0,
            "stress_duration_hours": 1.0,
            "stress_uplift_pct": 0,
            "cap_enabled": False,
            "load_cap_kw": warning_threshold,
        },
        "Temporary charging surge": {
            "growth_pct": 0,
            "reduction_pct": 0,
            "fixed_load_kw": 0.0,
            "coincidence_pct": 0,
            "flexible_pct": 0,
            "shift_hours": 0.0,
            "stress_enabled": True,
            "stress_start_hour": 2.0,
            "stress_duration_hours": 2.0,
            "stress_uplift_pct": 50,
            "cap_enabled": False,
            "load_cap_kw": warning_threshold,
        },
        "New fixed site load": {
            "growth_pct": 0,
            "reduction_pct": 0,
            "fixed_load_kw": 5.0,
            "coincidence_pct": 0,
            "flexible_pct": 0,
            "shift_hours": 0.0,
            "stress_enabled": False,
            "stress_start_hour": 2.0,
            "stress_duration_hours": 1.0,
            "stress_uplift_pct": 0,
            "cap_enabled": False,
            "load_cap_kw": warning_threshold,
        },
        "Capacity-protection strategy": {
            "growth_pct": 20,
            "reduction_pct": 10,
            "fixed_load_kw": 0.0,
            "coincidence_pct": 0,
            "flexible_pct": 50,
            "shift_hours": 2.0,
            "stress_enabled": False,
            "stress_start_hour": 2.0,
            "stress_duration_hours": 1.0,
            "stress_uplift_pct": 0,
            "cap_enabled": True,
            "load_cap_kw": warning_threshold,
        },
        "High-growth stress test": {
            "growth_pct": 50,
            "reduction_pct": 0,
            "fixed_load_kw": 2.0,
            "coincidence_pct": 30,
            "flexible_pct": 0,
            "shift_hours": 0.0,
            "stress_enabled": True,
            "stress_start_hour": 3.0,
            "stress_duration_hours": 2.0,
            "stress_uplift_pct": 40,
            "cap_enabled": False,
            "load_cap_kw": warning_threshold,
        },
    }

    scenario_state_defaults = {
        "scenario_growth_pct": 0,
        "scenario_reduction_pct": 0,
        "scenario_fixed_load_kw": 0.0,
        "scenario_coincidence_pct": 0,
        "scenario_flexible_pct": 0,
        "scenario_shift_hours": 0.0,
        "scenario_stress_enabled": False,
        "scenario_stress_start_hour": 2.0,
        "scenario_stress_duration_hours": 1.0,
        "scenario_stress_uplift_pct": 0,
        "scenario_cap_enabled": False,
        "scenario_load_cap_kw": warning_threshold,
    }
    for _key, _default in scenario_state_defaults.items():
        if _key not in st.session_state:
            st.session_state[_key] = _default

    st.session_state["scenario_load_cap_kw"] = max(0.1, min(float(st.session_state["scenario_load_cap_kw"]), planning_threshold))

    def _apply_scenario_preset():
        selected = st.session_state.get("scenario_preset_selector", "Current operations")
        if selected == "Custom":
            return
        values = scenario_presets[selected]
        for _field, _value in [
            ("scenario_growth_pct", int(values["growth_pct"])),
            ("scenario_reduction_pct", int(values["reduction_pct"])),
            ("scenario_fixed_load_kw", float(values["fixed_load_kw"])),
            ("scenario_coincidence_pct", int(values["coincidence_pct"])),
            ("scenario_flexible_pct", int(values["flexible_pct"])),
            ("scenario_shift_hours", float(values["shift_hours"])),
            ("scenario_stress_enabled", bool(values["stress_enabled"])),
            ("scenario_stress_start_hour", float(values["stress_start_hour"])),
            ("scenario_stress_duration_hours", float(values["stress_duration_hours"])),
            ("scenario_stress_uplift_pct", int(values["stress_uplift_pct"])),
            ("scenario_cap_enabled", bool(values["cap_enabled"])),
            ("scenario_load_cap_kw", min(float(values["load_cap_kw"]), planning_threshold)),
        ]:
            st.session_state[_field] = _value

    # ------------------------------------------------------------
    # Scenario setup
    # ------------------------------------------------------------
    st.markdown("### Step 2 — Apply planning conditions")
    st.caption("Choose a preset or adjust the eight operational controls. "
               "These conditions modify the LSTM baseline; they do not retrain the model.")
    preset_name = st.selectbox(
        "Planning Preset",
        list(scenario_presets.keys()) + ["Custom"],
        index=0,
        key="scenario_preset_selector",
        on_change=_apply_scenario_preset,
        help="Choose a ready-made operating case or Custom for manual configuration.",
    )

    st.markdown("#### Operational changes to assess")

    st.markdown("""<style>
    .st-key-ov_planning_growth, .st-key-ov_planning_flexibility {
      background:#102B50 !important; border:1px solid #315578 !important;
      border-radius:16px !important; padding:18px 20px !important;
      box-shadow:0 8px 20px rgba(16,43,80,.12);
    }
    .st-key-ov_planning_growth label p, .st-key-ov_planning_flexibility label p,
    .st-key-ov_planning_growth [data-testid="stMarkdownContainer"] p,
    .st-key-ov_planning_flexibility [data-testid="stMarkdownContainer"] p {
      color:#FFFFFF !important;
    }
    .st-key-ov_planning_growth h4, .st-key-ov_planning_flexibility h4 {color:#8EE8DE !important;}
    /* Contrast only: widget labels, slider values, checkbox captions and help icons. */
    .st-key-ov_planning_growth [data-testid="stWidgetLabel"],
    .st-key-ov_planning_flexibility [data-testid="stWidgetLabel"],
    .st-key-ov_planning_growth [data-testid="stWidgetLabel"] *,
    .st-key-ov_planning_flexibility [data-testid="stWidgetLabel"] *,
    .st-key-ov_planning_growth [data-testid="stSlider"] [data-testid="stTickBar"] *,
    .st-key-ov_planning_flexibility [data-testid="stSlider"] [data-testid="stTickBar"] *,
    .st-key-ov_planning_growth [data-testid="stSlider"] [data-testid="stThumbValue"],
    .st-key-ov_planning_flexibility [data-testid="stSlider"] [data-testid="stThumbValue"],
    .st-key-ov_planning_growth [data-testid="stCheckbox"] label,
    .st-key-ov_planning_flexibility [data-testid="stCheckbox"] label,
    .st-key-ov_planning_growth [data-testid="stCheckbox"] label *,
    .st-key-ov_planning_flexibility [data-testid="stCheckbox"] label * {
      color:#FFFFFF !important;
      -webkit-text-fill-color:#FFFFFF !important;
      opacity:1 !important;
    }
    .st-key-ov_planning_growth [data-testid="stSlider"] [data-baseweb="slider"] *,
    .st-key-ov_planning_flexibility [data-testid="stSlider"] [data-baseweb="slider"] * {
      --text-color:#FFFFFF;
    }
    .st-key-ov_planning_growth [data-testid="stSlider"],
.st-key-ov_planning_growth [data-testid="stSlider"] div,
.st-key-ov_planning_growth [data-testid="stSlider"] span,
.st-key-ov_planning_growth [data-testid="stSlider"] [role="slider"],
.st-key-ov_planning_growth [data-testid="stSlider"] [role="slider"] *,
.st-key-ov_planning_growth [data-testid="stSlider"] [data-testid="stThumbValue"] *,
.st-key-ov_planning_flexibility [data-testid="stSlider"],
.st-key-ov_planning_flexibility [data-testid="stSlider"] div,
.st-key-ov_planning_flexibility [data-testid="stSlider"] span,
.st-key-ov_planning_flexibility [data-testid="stSlider"] [role="slider"],
.st-key-ov_planning_flexibility [data-testid="stSlider"] [role="slider"] *,
.st-key-ov_planning_flexibility [data-testid="stSlider"] [data-testid="stThumbValue"] * { color:#FFFFFF !important; -webkit-text-fill-color:#FFFFFF !important; opacity:1 !important; --text-color:#FFFFFF !important; }
.st-key-ov_planning_growth [data-testid="stTooltipIcon"] svg,
    .st-key-ov_planning_flexibility [data-testid="stTooltipIcon"] svg,
    .st-key-ov_planning_growth [data-testid="stWidgetLabel"] svg,
    .st-key-ov_planning_flexibility [data-testid="stWidgetLabel"] svg {
      color:#8EE8DE !important;
      stroke:#8EE8DE !important;
      opacity:1 !important;
    }
    /* Keep light input/select controls dark-on-light. */
    .st-key-ov_planning_growth input,
    .st-key-ov_planning_flexibility input,
    .st-key-ov_planning_growth [data-baseweb="select"] *,
    .st-key-ov_planning_flexibility [data-baseweb="select"] * {
      color:#102B50 !important;
      -webkit-text-fill-color:#102B50 !important;
    }
    </style>""", unsafe_allow_html=True)
    left, right = st.columns(2, gap="medium")

    with left:
        with st.container(key="ov_planning_growth"):
            st.markdown("#### Demand & Site Growth")

            scenario_growth_pct = st.slider(
                "Fleet / Charging Demand Growth (%)",
                min_value=0,
                max_value=100,
                step=5,
                key="scenario_growth_pct",
                help="Scales the genuine LSTM forecast upward to represent fleet or charging-demand growth.",
            )

            scenario_fixed_load_kw = st.number_input(
                "Additional Fixed Site Load (kW)",
                min_value=0.0,
                max_value=max(1000.0, planning_threshold * 2.0),
                step=0.5,
                key="scenario_fixed_load_kw",
                help="Adds a constant site load, for example new equipment or non-EV electrical demand.",
            )

            scenario_coincidence_pct = st.slider(
                "Peak Charging Coincidence Uplift (%)",
                min_value=0,
                max_value=100,
                step=5,
                key="scenario_coincidence_pct",
                help="Increases the higher-demand periods more strongly to simulate more vehicles charging at the same time.",
            )

            scenario_reduction_pct = st.slider(
                "Managed Charging Reduction (%)",
                min_value=0,
                max_value=60,
                step=5,
                key="scenario_reduction_pct",
                help="Reduces charging demand across the scenario to represent managed charging or operational efficiency.",
            )

    with right:
        with st.container(key="ov_planning_flexibility"):
            st.markdown("#### Flexibility, Events & Peak Management")

            flexible_pct = st.slider(
                "Flexible Charging Available (%)",
                min_value=0,
                max_value=100,
                step=5,
                key="scenario_flexible_pct",
                help="Share of scenario demand that can be moved later in the forecast window.",
            )

            shift_hours = st.selectbox(
                "Charging Time Shift",
                [0.0, 0.5, 1.0, 2.0, 4.0],
                format_func=lambda v: "No shift" if v == 0 else f"{v:g} hour" + ("s" if v != 1 else ""),
                key="scenario_shift_hours",
            )

            stress_enabled = st.checkbox(
                "Add temporary charging surge",
                key="scenario_stress_enabled",
                help="Adds a temporary demand uplift to simulate concentrated arrivals or an operational surge.",
            )

            if stress_enabled:
                s1, s2 = st.columns(2)
                with s1:
                    stress_start_hour = st.number_input(
                        "Surge starts after (hours)",
                        min_value=0.0,
                        max_value=max(0.0, float(st.session_state["forecast_horizon"]) - 0.25),
                        step=0.5,
                        key="scenario_stress_start_hour",
                    )
                with s2:
                    stress_duration_hours = st.number_input(
                        "Surge duration (hours)",
                        min_value=0.25,
                        max_value=max(0.25, float(st.session_state["forecast_horizon"])),
                        step=0.25,
                        key="scenario_stress_duration_hours",
                    )

                stress_uplift_pct = st.slider(
                    "Temporary Surge Uplift (%)",
                    min_value=0,
                    max_value=150,
                    step=5,
                    key="scenario_stress_uplift_pct",
                )
            else:
                stress_start_hour = float(st.session_state.get("scenario_stress_start_hour", 2.0))
                stress_duration_hours = float(st.session_state.get("scenario_stress_duration_hours", 1.0))
                stress_uplift_pct = int(st.session_state.get("scenario_stress_uplift_pct", 0))

            cap_enabled = st.checkbox(
                "Apply peak-period load cap",
                key="scenario_cap_enabled",
                help="Tests a managed-charging ceiling without changing the trained LSTM.",
            )

            scenario_load_cap_kw = st.number_input(
                "Peak-period load cap (kW)",
                min_value=0.1,
                max_value=float(planning_threshold),
                step=0.5,
                key="scenario_load_cap_kw",
                disabled=not cap_enabled,
            )

    # Explicit second stage: only display model-based planning results after
    # the user confirms the currently selected assumptions.
    _planning_inputs = {
        "depot": str(_planning_depot), "period": list(map(str, _planning_key)),
        "baseline": hashlib.sha256(np.asarray(base_forecast, dtype=np.float64).tobytes()).hexdigest(),
        "growth": scenario_growth_pct, "fixed": scenario_fixed_load_kw,
        "coincidence": scenario_coincidence_pct, "reduction": scenario_reduction_pct,
        "flexible": flexible_pct, "shift": shift_hours,
        "surge": [stress_enabled, stress_start_hour, stress_duration_hours, stress_uplift_pct],
        "cap": [cap_enabled, scenario_load_cap_kw],
        "capacity": planning_threshold, "warning": warning_threshold,
    }
    _planning_signature = hashlib.sha256(json.dumps(_planning_inputs, sort_keys=True, default=str).encode()).hexdigest()
    st.markdown("### Step 3 — Generate planning-based demand forecast")
    st.caption("Apply the selected operational changes to the LSTM baseline, then compare "
               "both forecasts, peak timing, headroom and grid-capacity risk.")
    if st.button("Generate planning-based demand forecast", type="primary",
                 key="planning_generate_adjusted", disabled=not _has_model_baseline):
        st.session_state["planning_confirmed_signature"] = _planning_signature
    if not _has_model_baseline:
        st.markdown("""<div style="background:#102B50;border-radius:16px;padding:20px;margin:12px 0;">
        <div style="color:#8EE8DE;font-weight:800;letter-spacing:.06em;">FORECAST &amp; CAPACITY IMPACT</div>
        <div style="color:#FFFFFF;font-size:1.1rem;font-weight:700;margin:8px 0;">Results awaiting LSTM baseline</div>
        <div style="color:#DCEBFA;">The four KPI cards, capacity assessment, comparison chart, utilisation, energy impact, capacity risk and recommendation will appear here after Steps 1 and 3 are complete.</div>
        </div>""", unsafe_allow_html=True)
        st.markdown('<div style="background:#102B50;color:#FFFFFF;border-radius:14px;padding:18px;">'
                    '<strong style="color:#8EE8DE;">Step 1: LSTM baseline required</strong>'
                    '<p style="color:#FFFFFF;">Generate the baseline with the saved LSTM above. '
                    'Then generate the planning-based forecast to display the six results sections.</p></div>',
                    unsafe_allow_html=True)
        st.stop()
    if st.session_state.get("planning_confirmed_signature") != _planning_signature:
        # Explicit text fill prevents the global theme from rendering navy-on-navy.
        st.markdown(
            '<div style="background:#102B50 !important; color:#FFFFFF !important; '
            '-webkit-text-fill-color:#FFFFFF !important; border:1px solid #456B98; '
            'border-radius:14px; padding:18px 22px; line-height:1.6;">'
            '<div style="color:#8EE8DE !important; '
            '-webkit-text-fill-color:#8EE8DE !important; font-weight:800; '
            'font-size:1.1rem; margin-bottom:8px;">'
            'Step 3: Generate planning-based results</div>'
            '<div style="color:#FFFFFF !important; '
            '-webkit-text-fill-color:#FFFFFF !important;">'
            'Your LSTM baseline is ready. Click '
            '<strong style="color:#FFFFFF !important; '
            '-webkit-text-fill-color:#FFFFFF !important;">'
            'Generate planning-based demand forecast</strong> above '
            'to display the six results sections.</div></div>',
            unsafe_allow_html=True,
        )
        st.stop()

    # ------------------------------------------------------------
    # Apply scenario transformations
    # ------------------------------------------------------------
    scenario_y = base_forecast.copy()

    # 1. Fleet / charging growth.
    scenario_y *= 1.0 + float(scenario_growth_pct) / 100.0

    # 2. Additional fixed site load.
    scenario_y += float(scenario_fixed_load_kw)

    # 3. Peak coincidence uplift.
    #    The uplift grows with the relative demand level, so low-load periods
    #    are affected less than already-high charging periods.
    if scenario_coincidence_pct > 0 and np.max(scenario_y) > np.min(scenario_y):
        normalised_load = (
            (scenario_y - np.min(scenario_y))
            / (np.max(scenario_y) - np.min(scenario_y))
        )
        coincidence_multiplier = (
            1.0
            + (float(scenario_coincidence_pct) / 100.0)
            * np.power(normalised_load, 2)
        )
        scenario_y *= coincidence_multiplier

    # 4. Managed charging reduction.
    scenario_y *= 1.0 - float(scenario_reduction_pct) / 100.0

    # 5. Shift the flexible component later in time.
    shifted_beyond_horizon_kwh = 0.0
    if flexible_pct > 0 and shift_hours > 0:
        shift_steps = int(round(float(shift_hours) * 60 / SAMPLING_MINUTES))
        flexible_share = np.clip(float(flexible_pct) / 100.0, 0.0, 1.0)

        fixed_component = scenario_y * (1.0 - flexible_share)
        flexible_component = scenario_y * flexible_share
        shifted_component = np.zeros_like(flexible_component)

        if shift_steps < len(flexible_component):
            shifted_component[shift_steps:] = flexible_component[:-shift_steps]
            shifted_beyond_horizon_kwh = float(
                np.sum(flexible_component[-shift_steps:])
                * (SAMPLING_MINUTES / 60.0)
            )
        else:
            shifted_beyond_horizon_kwh = float(
                np.sum(flexible_component) * (SAMPLING_MINUTES / 60.0)
            )

        scenario_y = fixed_component + shifted_component

    # 6. Temporary charging surge.
    stress_mask = np.zeros(len(scenario_y), dtype=bool)
    if stress_enabled and stress_uplift_pct > 0:
        stress_start_step = int(round(float(stress_start_hour) * 60 / SAMPLING_MINUTES))
        stress_duration_steps = max(
            1,
            int(round(float(stress_duration_hours) * 60 / SAMPLING_MINUTES)),
        )
        stress_end_step = min(len(scenario_y), stress_start_step + stress_duration_steps)

        if stress_start_step < len(scenario_y):
            stress_mask[stress_start_step:stress_end_step] = True
            scenario_y[stress_mask] *= 1.0 + float(stress_uplift_pct) / 100.0

    # 7. Optional peak load cap.
    pre_cap_scenario = scenario_y.copy()
    capped_energy_kwh = 0.0
    if cap_enabled:
        cap_value = float(scenario_load_cap_kw)
        capped_energy_kwh = float(
            np.sum(np.clip(pre_cap_scenario - cap_value, 0.0, None))
            * (SAMPLING_MINUTES / 60.0)
        )
        scenario_y = np.minimum(scenario_y, cap_value)

    # Physical safeguard.
    scenario_y = np.clip(scenario_y, 0.0, None)

    # ------------------------------------------------------------
    # Metrics and timing
    # ------------------------------------------------------------
    base_peak_time = pd.Timestamp(scenario_time_index[int(np.argmax(base_forecast))])
    planning_peak_time = pd.Timestamp(scenario_time_index[int(np.argmax(scenario_y))])
    base_peak = float(np.max(base_forecast))
    scenario_peak = float(np.max(scenario_y))

    base_headroom = planning_threshold - base_peak
    scenario_headroom = planning_threshold - scenario_peak

    base_warning_intervals = int(np.sum(base_forecast >= warning_threshold))
    scenario_warning_intervals = int(np.sum(scenario_y >= warning_threshold))

    base_breach_intervals = int(np.sum(base_forecast >= planning_threshold))
    scenario_breach_intervals = int(np.sum(scenario_y >= planning_threshold))

    base_warning_minutes = base_warning_intervals * SAMPLING_MINUTES
    scenario_warning_minutes = scenario_warning_intervals * SAMPLING_MINUTES

    base_breach_minutes = base_breach_intervals * SAMPLING_MINUTES
    scenario_breach_minutes = scenario_breach_intervals * SAMPLING_MINUTES

    base_first_warning = (
        scenario_time_index[np.where(base_forecast >= warning_threshold)[0][0]]
        if base_warning_intervals > 0 else None
    )
    scenario_first_warning = (
        scenario_time_index[np.where(scenario_y >= warning_threshold)[0][0]]
        if scenario_warning_intervals > 0 else None
    )

    base_first_breach = (
        scenario_time_index[np.where(base_forecast >= planning_threshold)[0][0]]
        if base_breach_intervals > 0 else None
    )
    scenario_first_breach = (
        scenario_time_index[np.where(scenario_y >= planning_threshold)[0][0]]
        if scenario_breach_intervals > 0 else None
    )

    base_energy_kwh = float(np.sum(base_forecast) * SAMPLING_MINUTES / 60.0)
    scenario_energy_kwh = float(np.sum(scenario_y) * SAMPLING_MINUTES / 60.0)

    peak_delta = scenario_peak - base_peak
    headroom_delta = scenario_headroom - base_headroom
    energy_delta = scenario_energy_kwh - base_energy_kwh

    # ------------------------------------------------------------
    # Outcome strip
    # ------------------------------------------------------------
    # Four KPI cards are rendered in the consolidated navy results section
    # immediately after the forecast comparison chart.

    # ------------------------------------------------------------
    # Decision-focused capacity and headroom visualisations
    # ------------------------------------------------------------
    # Baseline and scenario are derived from the same forecast window.
    # These are application planning values, not verified connection limits.
    base_headroom_series = planning_threshold - base_forecast
    scenario_headroom_series = planning_threshold - scenario_y
    warning_headroom = max(0.0, planning_threshold - warning_threshold)
    baseline_peak = float(base_peak)
    projected_peak = float(scenario_peak)
    peak_change = projected_peak - baseline_peak
    headroom_to_warning = warning_threshold - projected_peak
    headroom_to_planning = planning_threshold - projected_peak

    if projected_peak >= planning_threshold:
        risk_status = "Grid capacity exceeded"
        risk_colour = "#DC2626"
        risk_description = (
            f"Scenario peak is {projected_peak - planning_threshold:.1f} kW above "
            "the grid capacity. Review the proposed charging schedule."
        )
    elif projected_peak >= warning_threshold:
        risk_status = "Warning: approaching grid capacity"
        risk_colour = "#D97706"
        risk_description = (
            f"Scenario peak is within the warning band, with "
            f"{headroom_to_planning:.1f} kW remaining before the grid capacity."
        )
    else:
        risk_status = "Within grid capacity"
        risk_colour = "#0F766E"
        risk_description = (
            f"Scenario peak remains below the warning level and leaves "
            f"{headroom_to_planning:.1f} kW of grid headroom."
        )

    # Presentation-only planning summary. All values come from the existing
    # forecast and planning calculations; no forecasting logic is changed.
    from html import escape as _planning_escape

    def _planning_navy_card(label, value, detail, accent="#8EE8DE"):
        return (
            '<div style="background:#1D426D;border:1px solid #365C84;'
            'border-radius:14px;padding:17px 18px;min-height:126px;">'
            f'<div style="color:#C7DCEF;font-size:.79rem;font-weight:750;'
            f'letter-spacing:.06em;">{_planning_escape(label)}</div>'
            f'<div style="color:{accent};font-size:1.85rem;line-height:1.3;'
            f'font-weight:800;margin:8px 0 4px;">{_planning_escape(value)}</div>'
            f'<div style="color:#DFECF8;font-size:.85rem;">{_planning_escape(detail)}</div>'
            '</div>'
        )

    _planning_peak_pct = 100.0 * peak_change / baseline_peak if baseline_peak > 1e-9 else None
    _planning_peak_detail = (
        f"{peak_change:+.1f} kW ({_planning_peak_pct:+.1f}%) vs baseline"
        if _planning_peak_pct is not None else f"{peak_change:+.1f} kW vs baseline"
    )
    _planning_util_pct = 100.0 * projected_peak / planning_threshold
    _planning_cards = [
        ("LSTM BASELINE PEAK", f"{baseline_peak:.1f} kW", "Without planning adjustments", "#FFFFFF"),
        ("PLANNING-BASED PEAK", f"{projected_peak:.1f} kW", _planning_peak_detail, "#8EE8DE"),
        ("REMAINING HEADROOM", f"{headroom_to_planning:.1f} kW", "Capacity minus planning-based peak", "#FFFFFF"),
        ("CAPACITY UTILISATION", f"{_planning_util_pct:.1f}%", f"Of {planning_threshold:.1f} kW configured limit", "#8EE8DE"),
    ]
    _planning_cards_html = ''.join(
        _planning_navy_card(label, value, detail, accent)
        for label, value, detail, accent in _planning_cards
    )
    st.markdown(
        '<div style="background:#102B50;border-radius:18px;padding:20px;'
        'margin:14px 0 20px;box-shadow:0 8px 24px rgba(16,43,80,.12);">'
        '<div style="color:#8EE8DE;font-size:.77rem;letter-spacing:.1em;'
        'font-weight:800;">PLANNING IMPACT ASSESSMENT</div>'
        '<div style="color:#FFFFFF;font-size:1.45rem;font-weight:800;'
        'margin:5px 0 5px;">Forecast &amp; Capacity Impact</div>'
        '<div style="color:#C7DCEF;margin-bottom:15px;">'
        'Saved LSTM baseline versus demand adjusted for selected planning conditions</div>'
        '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));'
        f'gap:12px;">{_planning_cards_html}</div></div>',
        unsafe_allow_html=True,
    )
    # ------------------------------------------------------------
    # Main forecast impact chart
    # ------------------------------------------------------------
    st.markdown("#### Demand Forecast Comparison")

    fig_sc = go.Figure()

    fig_sc.add_trace(
        go.Scatter(
            x=scenario_time_index,
            y=base_forecast,
            name="LSTM Baseline Demand Forecast",
            line=dict(color="#64748B", width=2.0, dash="dot"),
        )
    )

    fig_sc.add_trace(
        go.Scatter(
            x=scenario_time_index,
            y=scenario_y,
            name="Planning-Based Demand Forecast",
            line=dict(color="#2563EB", width=2.8),
            fill="tonexty",
            fillcolor="rgba(37,99,235,0.06)",
        )
    )

    if stress_enabled and np.any(stress_mask):
        stress_times = scenario_time_index[stress_mask]
        fig_sc.add_vrect(
            x0=stress_times[0],
            x1=stress_times[-1],
            fillcolor="rgba(245,158,11,0.10)",
            line_width=0,
            annotation_text="Temporary surge",
            annotation_position="outside top left",
        )

    fig_sc.add_hline(
        y=planning_threshold,
        line_dash="dash",
        line_color="#EF4444",
        annotation_text=f"Grid Capacity Threshold — {planning_threshold:.1f} kW",
        annotation_position="top right",
    )
    fig_sc.add_hline(
        y=warning_threshold,
        line_dash="dash",
        line_color="#F59E0B",
        annotation_text=f"Warning Threshold — {warning_threshold:.1f} kW",
        annotation_position="top right",
    )

    demand_upper = float(max(np.max(base_forecast), np.max(scenario_y), planning_threshold))
    demand_upper = demand_upper + max(1.0, 0.08 * max(demand_upper, 1.0))
    fig_sc.add_hrect(
        y0=0, y1=warning_threshold,
        fillcolor="rgba(15,159,143,0.05)", line_width=0, layer="below",
    )
    fig_sc.add_hrect(
        y0=warning_threshold, y1=planning_threshold,
        fillcolor="rgba(245,158,11,0.08)", line_width=0, layer="below",
    )
    fig_sc.add_hrect(
        y0=planning_threshold, y1=demand_upper,
        fillcolor="rgba(220,38,38,0.06)", line_width=0, layer="below",
    )

    fig_sc.update_layout(
        template="plotly_white",
        height=460,
        paper_bgcolor="#F4F8FC",
        plot_bgcolor="#F4F8FC",
        font=dict(color="#334155", size=12),
        margin=dict(t=90, b=55, l=55, r=35),
        legend=dict(orientation="h", y=1.20),
        xaxis=dict(
            title="Forecast Time",
            gridcolor="rgba(148,163,184,0.20)",
            zeroline=False,
        ),
        yaxis=dict(
            title="Demand (kW)",
            range=[0, demand_upper],
            gridcolor="rgba(148,163,184,0.20)",
            zeroline=False,
        ),
        hovermode="x unified",
    )
    _optivolt_plotly_chart(fig_sc, use_container_width=True)


    _risk_color = "#FCA5A5" if scenario_peak >= planning_threshold else ("#FCD34D" if scenario_peak >= warning_threshold else "#8EE8DE")
    _risk_bg = "#622D3B" if scenario_peak >= planning_threshold else ("#5B472B" if scenario_peak >= warning_threshold else "#174C52")
    _risk_icon = "⚠" if scenario_peak >= warning_threshold else "✓"
    st.markdown(
        '<div style="background:#102B50;border-radius:16px;padding:10px;'
        'margin:12px 0 18px;">'
        f'<div style="background:{_risk_bg};border-left:5px solid {_risk_color};'
        'border-radius:11px;padding:15px 18px;">'
        f'<div style="color:{_risk_color};font-size:1.1rem;font-weight:800;">'
        f'{_risk_icon} Capacity assessment: {_planning_escape(risk_status)}</div>'
        f'<div style="color:#FFFFFF;margin-top:6px;line-height:1.55;">'
        f'{_planning_escape(risk_description)}</div></div></div>',
        unsafe_allow_html=True,
    )


    st.markdown("#### Grid Capacity Utilisation")

    # Horizontal bars express percentage utilisation while the hover also
    # preserves absolute kW values. Values above 100% remain visible.
    util_baseline = 100.0 * baseline_peak / planning_threshold
    util_scenario = 100.0 * projected_peak / planning_threshold
    warning_pct = 100.0 * warning_threshold / planning_threshold
    axis_max = max(110.0, util_baseline * 1.12, util_scenario * 1.12)

    fig_util = go.Figure()
    # Muted risk bands avoid an empty white canvas; their boundaries are
    # calculated from the selected depot's actual warning/grid capacitys.
    fig_util.add_vrect(
        x0=0, x1=warning_pct,
        fillcolor="rgba(15, 159, 143, 0.08)", line_width=0, layer="below",
    )
    fig_util.add_vrect(
        x0=warning_pct, x1=100,
        fillcolor="rgba(245, 158, 11, 0.13)", line_width=0,
        layer="below",
    )
    if axis_max > 100:
        fig_util.add_vrect(
            x0=100, x1=axis_max,
            fillcolor="rgba(220,38,38,0.08)", line_width=0,
            layer="below",
        )
    fig_util.add_trace(go.Bar(
        y=["Baseline Peak Demand Forecast", "Adjusted Demand Peak Demand Forecast"],
        x=[util_baseline, util_scenario],
        orientation="h",
        marker_color=["#2563EB", "#0F766E"],
        customdata=np.array([[baseline_peak], [projected_peak]]),
        text=[f"{baseline_peak:.1f} kW · {util_baseline:.1f}%", f"{projected_peak:.1f} kW · {util_scenario:.1f}%"],
        textposition="outside", cliponaxis=False,
        hovertemplate=(
            "%{y}: %{customdata[0]:.2f} kW peak"
            "<br>Grid capacity used: %{x:.1f}%<extra></extra>"
        ),
        showlegend=False,
    ))
    fig_util.add_vline(
        x=warning_pct, line_dash="dash", line_color="#D97706",
        annotation_text=f"Warning ({warning_pct:.0f}%)",
        annotation_position="top left",
    )
    fig_util.add_vline(
        x=100, line_dash="dash", line_color="#DC2626",
        annotation_text="Grid capacity (100%)",
        annotation_position="top right",
    )
    fig_util.update_layout(
        template="plotly_white", height=285,
        paper_bgcolor="#F4F8FC", plot_bgcolor="#F4F8FC",
        font=dict(color="#334155", size=12),
        margin=dict(t=57, b=45, l=26, r=115),
        xaxis=dict(
            title="Grid capacity used (%)", range=[0, axis_max],
            ticksuffix="%", zeroline=False,
            gridcolor="rgba(148,163,184,0.20)",
        ),
        yaxis=dict(title=None, autorange="reversed", showgrid=False),
        bargap=0.56,
    )
    _optivolt_plotly_chart(fig_util, use_container_width=True)
    # ------------------------------------------------------------
    # Time-varying risk: headroom is capacity minus demand.
    # ------------------------------------------------------------
    st.markdown("#### Remaining Grid Headroom")
    _base_min = float(np.min(base_headroom_series))
    _growth_min = float(np.min(scenario_headroom_series))
    _optivolt_info_cards([("GRID CAPACITY", f"{float(st.session_state['grid_limit']):.1f} kW"),
        ("BASELINE MIN HEADROOM", f"{_base_min:+.2f} kW"),
        ("GROWTH MIN HEADROOM", f"{_growth_min:+.2f} kW"),
        ("HEADROOM STATUS", "Capacity risk" if min(_base_min, _growth_min) < 0 else "Within limit")])
    if min(_base_min, _growth_min) < 0:
        _optivolt_result_card("Grid capacity may be exceeded",
            "Negative headroom means forecast demand is above the configured grid limit.",
            "Check the connection limit, investigate managed charging and validate the forecast before committing to fleet expansion.", "critical")
    else:
        _optivolt_result_card("Positive forecast headroom",
            "Forecast demand remains below the configured grid limit in these scenarios.",
            "Continue monitoring demand and refresh the forecast when depot operations change.")
    st.caption("Remaining headroom is grid capacity minus forecast demand; zero is the capacity boundary.")
    fig_headroom = go.Figure()
    min_headroom = float(min(
        np.min(base_headroom_series), np.min(scenario_headroom_series), 0.0
    ))
    max_headroom = float(max(
        np.max(base_headroom_series), np.max(scenario_headroom_series),
        warning_headroom, 1.0,
    ))
    spread = max(max_headroom - min_headroom, 1.0)
    lower_bound = min_headroom - max(0.4, 0.05 * spread)
    upper_bound = max_headroom + max(0.6, 0.08 * spread)
    xmin, xmax = scenario_time_index[0], scenario_time_index[-1]

    # Risk bands are tied to the actual threshold arithmetic.
    fig_headroom.add_hrect(
        y0=warning_headroom, y1=upper_bound,
        fillcolor="rgba(15,159,143,0.07)", line_width=0, layer="below",
    )
    if warning_headroom > 0:
        fig_headroom.add_hrect(
            y0=0, y1=warning_headroom,
            fillcolor="rgba(245,158,11,0.12)", line_width=0, layer="below",
        )
    if lower_bound < 0:
        fig_headroom.add_hrect(
            y0=lower_bound, y1=0,
            fillcolor="rgba(220,38,38,0.09)", line_width=0, layer="below",
        )

    # Draw the solid scenario first. The baseline dotted line must be on TOP:
    # otherwise identical forecasts hide the dotted baseline completely.
    fig_headroom.add_trace(go.Scatter(
        x=scenario_time_index, y=scenario_headroom_series,
        name="Adjusted Demand Remaining Headroom",
        mode="lines", line=dict(color="#0F9F8F", width=3),
        hovertemplate="Planning-based remaining headroom: %{y:.2f} kW<extra></extra>",
        legendrank=2,
    ))
    fig_headroom.add_trace(go.Scatter(
        x=scenario_time_index, y=base_headroom_series,
        name="LSTM Baseline Remaining Headroom",
        mode="lines+markers", line=dict(color="#334155", width=3.5, dash="dot"),
        marker=dict(size=5, color="#334155"),
        hovertemplate="LSTM baseline remaining headroom: %{y:.2f} kW<extra></extra>",
        legendrank=1,
    ))
    if np.allclose(base_headroom_series, scenario_headroom_series, rtol=0, atol=0.02):
        st.caption("The forecasts overlap at this scale; use the markers or hover to distinguish them.")
    fig_headroom.add_hline(
        y=warning_headroom, line_dash="dash", line_color="#D97706",
        annotation_text=f"Warning begins ({warning_headroom:.1f} kW left)",
        annotation_position="top left",
    )
    fig_headroom.add_hline(
        y=0, line_dash="dash", line_color="#DC2626",
        annotation_text="Grid capacity reached (0 kW)",
        annotation_position="bottom left",
    )
    fig_headroom.update_layout(
        template="plotly_white", height=370,
        paper_bgcolor="#F4F8FC", plot_bgcolor="#F4F8FC",
        font=dict(color="#334155", size=12),
        margin=dict(t=60, b=55, l=55, r=35),
        legend=dict(orientation="h", y=1.16, x=0),
        xaxis=dict(
            title="Forecast time", range=[xmin, xmax],
            gridcolor="rgba(148,163,184,0.20)", zeroline=False,
        ),
        yaxis=dict(
            title="Remaining grid headroom (kW)", range=[lower_bound, upper_bound],
            gridcolor="rgba(148,163,184,0.20)", zeroline=False,
        ),
        hovermode="x unified",
    )
    _optivolt_plotly_chart(fig_headroom, use_container_width=True)

    minimum_scenario_headroom = float(np.min(scenario_headroom_series))
    if minimum_scenario_headroom < 0:
        st.caption(f"**Headroom assessment:** Scenario demand exceeds the grid capacity by up to {abs(minimum_scenario_headroom):.1f} kW.")
    elif minimum_scenario_headroom <= warning_headroom:
        st.caption(f"**Headroom assessment:** The scenario enters the warning zone; minimum remaining headroom is {minimum_scenario_headroom:.1f} kW.")
    else:
        st.caption(f"**Headroom assessment:** Minimum remaining headroom is {minimum_scenario_headroom:.1f} kW; no warning is projected.")

    # ------------------------------------------------------------
    # Timing and operational interpretation
    # ------------------------------------------------------------
    st.markdown("#### Risk Assessment — Warning and Breach Timing")
    st.caption(f"Warning level: {warning_threshold:.1f} kW · Grid capacity: {planning_threshold:.1f} kW. Times refer to the selected forecast window. Durations are cumulative, not countdowns; warning duration includes any breach intervals.")

    timing_rows = [
        (
            "First predicted warning",
            base_first_warning.strftime("%d %b %Y %H:%M") if base_first_warning is not None else "No warning projected",
            scenario_first_warning.strftime("%d %b %Y %H:%M") if scenario_first_warning is not None else "No warning projected",
        ),
        (
            "First predicted breach",
            base_first_breach.strftime("%d %b %Y %H:%M") if base_first_breach is not None else "No breach projected",
            scenario_first_breach.strftime("%d %b %Y %H:%M") if scenario_first_breach is not None else "No breach projected",
        ),
    ]

    timing_rows.extend([
        ("Total time at or above warning threshold",
         _format_duration(base_warning_minutes), _format_duration(scenario_warning_minutes)),
        ("Total predicted breach duration",
         _format_duration(base_breach_minutes), _format_duration(scenario_breach_minutes)),
        ("Minimum remaining headroom",
         f"{base_headroom:.1f} kW", f"{scenario_headroom:.1f} kW"),
    ])
    # Compact, readable navy cards retain both baseline and adjusted timings.
    _risk_cards_html = []
    for _measure, _base_value, _adjusted_value in timing_rows:
        _risk_cards_html.append(
            '<div style="background:#1D426D;border:1px solid #365C84;'
            'border-radius:12px;padding:15px;min-width:0;">'
            f'<div style="color:#8EE8DE;font-weight:800;font-size:.86rem;margin-bottom:11px;">{_planning_escape(_measure)}</div>'
            '<div style="color:#C7DCEF;font-size:.75rem;">LSTM BASELINE</div>'
            f'<div style="color:#FFFFFF;font-weight:700;margin:3px 0 12px;">{_planning_escape(_base_value)}</div>'
            '<div style="color:#C7DCEF;font-size:.75rem;">PLANNING-BASED</div>'
            f'<div style="color:#FFFFFF;font-weight:800;margin-top:3px;">{_planning_escape(_adjusted_value)}</div>'
            '</div>'
        )
    st.markdown(
        '<div style="background:#102B50;border-radius:16px;padding:16px;'
        'display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));'
        'gap:12px;margin:12px 0 20px;">' + ''.join(_risk_cards_html) + '</div>',
        unsafe_allow_html=True,
    )

    st.markdown("#### Operational Recommendation")

    recommendation_parts = []

    if scenario_breach_minutes > 0:
        recommendation_parts.append(
            "Increase managed charging, shift a larger flexible share, lower the peak load cap, "
            "or review additional grid headroom."
        )
    elif scenario_warning_minutes > 0:
        recommendation_parts.append(
            "Review coincident charging during the warning window and prioritise flexible charging "
            "outside the forecast peak."
        )
    else:
        recommendation_parts.append(
            "No immediate capacity intervention is indicated under this scenario."
        )

    if scenario_peak < base_peak:
        recommendation_parts.append(
            f"The scenario reduces predicted peak demand by {base_peak - scenario_peak:.1f} kW."
        )
    elif scenario_peak > base_peak:
        recommendation_parts.append(
            f"The scenario increases predicted peak demand by {scenario_peak - base_peak:.1f} kW."
        )

    if scenario_breach_minutes < base_breach_minutes:
        recommendation_parts.append(
            f"Predicted breach duration is reduced by {base_breach_minutes - scenario_breach_minutes} minutes."
        )

    if shifted_beyond_horizon_kwh > 0:
        recommendation_parts.append(
            f"Approximately {shifted_beyond_horizon_kwh:.2f} kWh of flexible charging is shifted beyond "
            "the selected forecast window."
        )

    if cap_enabled and capped_energy_kwh > 0:
        recommendation_parts.append(
            f"The selected load cap suppresses approximately {capped_energy_kwh:.2f} kWh within this forecast window; "
            "that energy would need to be delivered later or elsewhere operationally."
        )

    _planning_energy_pct = (100.0 * energy_delta / base_energy_kwh) if base_energy_kwh > 1e-9 else None
    _planning_energy_detail = (
        f"{_planning_energy_pct:+.1f}% vs baseline forecast"
        if _planning_energy_pct is not None else "Difference in forecast-window energy"
    )
    _planning_extra_cards = [
        ("ENERGY IMPACT", f"{energy_delta:+.1f} kWh", _planning_energy_detail, "#8EE8DE"),
        ("PREDICTED BREACH DURATION", _format_duration(scenario_breach_minutes), "Across the selected forecast window", "#FFFFFF"),
    ]
    st.markdown(
        '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));'
        'gap:12px;margin:10px 0 15px;">'
        + ''.join(_planning_navy_card(*card) for card in _planning_extra_cards)
        + '</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div style="background:#102B50;border-radius:16px;padding:20px;'
        'margin:10px 0 18px;">'
        '<div style="color:#8EE8DE;font-weight:800;font-size:1.1rem;'
        'margin-bottom:8px;">Operational Recommendation</div>'
        f'<div style="color:#FFFFFF;line-height:1.6;">'
        f'{_planning_escape(" ".join(recommendation_parts))}</div></div>',
        unsafe_allow_html=True,
    )

    with st.expander("Detailed Forecast Comparison & Methodology", expanded=False):
        st.markdown("**How planning-based forecasting works**")
        st.caption("For 7–30 day horizons generated on this page, Optivolt uses the previous 60 days of depot readings to build a weekday/time-of-day demand profile alongside the saved LSTM.")
        st.write(
            "The LSTM baseline demand forecast is used to assess the effect of selected "
            "charging and depot operating conditions. Adjust the inputs to compare peak demand, "
            "capacity utilisation and remaining headroom."
        )
        st.caption("Planning scenarios adjust the saved LSTM baseline; they are not independently trained or validated forecasts.")
        st.markdown("**Applied planning assumptions**")
        mechanics_rows = [
            ("Fleet / charging growth", f"{scenario_growth_pct}%"),
            ("Additional fixed site load", f"{scenario_fixed_load_kw:.1f} kW"),
            ("Peak charging coincidence uplift", f"{scenario_coincidence_pct}%"),
            ("Managed charging reduction", f"{scenario_reduction_pct}%"),
            ("Flexible charging available", f"{flexible_pct}%"),
            ("Charging time shift", "None" if shift_hours == 0 else f"{shift_hours:g} hours"),
            ("Temporary charging surge", (
                f"{stress_uplift_pct}% uplift from +{stress_start_hour:g}h for {stress_duration_hours:g}h"
                if stress_enabled and stress_uplift_pct > 0 else "Not applied"
            )),
            ("Peak-period load cap", f"{scenario_load_cap_kw:.1f} kW" if cap_enabled else "Not applied"),
        ]
        _assumption_cards = ''.join(
            '<div style="background:#1D426D;border:1px solid #365C84;'
            'border-radius:11px;padding:12px;">'
            f'<div style="color:#C7DCEF;font-size:.8rem;">{_planning_escape(label)}</div>'
            f'<div style="color:#FFFFFF;font-weight:800;font-size:1.05rem;margin-top:6px;">{_planning_escape(value)}</div>'
            '</div>' for label, value in mechanics_rows
        )
        st.markdown(
            '<div style="background:#102B50;border-radius:15px;padding:14px;'
            'display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));'
            'gap:10px;margin:10px 0 16px;">' + _assumption_cards + '</div>',
            unsafe_allow_html=True,
        )
        st.markdown("**Detailed forecast comparison**")
        # ------------------------------------------------------------
        # Baseline vs scenario comparison table
        # ------------------------------------------------------------
        scenario_comparison = pd.DataFrame(
            [
                ("Peak demand (kW)", base_peak, scenario_peak, scenario_peak - base_peak),
                ("Remaining headroom (kW)", base_headroom, scenario_headroom, scenario_headroom - base_headroom),
                ("Energy in forecast window (kWh)", base_energy_kwh, scenario_energy_kwh, energy_delta),
                ("Time at or above warning threshold (minutes)", base_warning_minutes, scenario_warning_minutes, scenario_warning_minutes - base_warning_minutes),
                ("Predicted breach duration (minutes)", base_breach_minutes, scenario_breach_minutes, scenario_breach_minutes - base_breach_minutes),
            ],
            columns=["Measure", "Baseline Demand Forecast", "Adjusted Demand Forecast", "Difference"],
        )

        st.markdown("#### LSTM Baseline Demand Forecast vs Planning-Based Demand Forecast")
        st.caption(f"Baseline peak: {base_peak_time:%d %b %Y, %H:%M} · Planning-based peak: {planning_peak_time:%d %b %Y, %H:%M}")

        def _scenario_difference_class(measure, difference):
            measure_text = str(measure).lower()
            diff = float(difference)

            if abs(diff) < 1e-9:
                return "scenario-neutral"

            if "headroom" in measure_text:
                return "scenario-positive" if diff > 0 else "scenario-negative"

            # Lower peak / warning / breach is positive.
            if any(token in measure_text for token in ["peak", "warning", "breach"]):
                return "scenario-positive" if diff < 0 else "scenario-negative"

            return "scenario-neutral"

        scenario_rows_html = []
        for _, scenario_row in scenario_comparison.iterrows():
            measure_name = str(scenario_row["Measure"])
            baseline_value = float(scenario_row["Baseline Demand Forecast"])
            scenario_value = float(scenario_row["Adjusted Demand Forecast"])
            difference_value = float(scenario_row["Difference"])
            difference_class = _scenario_difference_class(
                measure_name,
                difference_value,
            )

            scenario_rows_html.append(
                "<tr>"
                f'<td class="scenario-measure">{measure_name}</td>'
                f'<td class="scenario-baseline">{baseline_value:.1f}</td>'
                f'<td class="scenario-current">{scenario_value:.1f}</td>'
                f'<td class="{difference_class}">{difference_value:+.1f}</td>'
                "</tr>"
            )

        scenario_table_html = (
            '<div class="ov-scenario-table-wrap">'
            '<table class="ov-scenario-table">'
            "<thead><tr>"
            "<th>Measure</th>"
            "<th>LSTM Baseline Demand Forecast</th>"
            "<th>Planning-Based Demand Forecast</th>"
            "<th>Difference</th>"
            "</tr></thead>"
            "<tbody>"
            + "".join(scenario_rows_html)
            + "</tbody></table></div>"
        )
        st.markdown(scenario_table_html, unsafe_allow_html=True)

    # Permanently visible summary, outside the methodology expander.
    peak_pct = (scenario_peak - base_peak) / base_peak * 100 if base_peak > 0 else None
    energy_pct = energy_delta / base_energy_kwh * 100 if base_energy_kwh > 0 else None
    if scenario_breach_minutes > 0:
        status, accent = 'Forecast capacity limit reached or exceeded', '#FCA5A5'
        conclusion = f'Demand is forecast at or above the {planning_threshold:.1f} kW capacity limit for {_format_duration(scenario_breach_minutes)}.'
        action = 'Revise the planning scenario before expansion. Consider managed charging, staggered charging or additional grid capacity.'
    elif scenario_warning_minutes > 0:
        status, accent = 'Within capacity — warning threshold reached', '#FFD28A'
        conclusion = f'The combined planning conditions remain below the {planning_threshold:.1f} kW grid capacity, with no predicted breaches. Demand reaches the {warning_threshold:.1f} kW warning threshold during the forecast period.'
        action = 'Consider staggered charging and monitor peak-demand periods. Consider phased expansion where headroom is limited.'
    else:
        status, accent = 'Positive forecast headroom', '#86EFAC'
        conclusion = f'The combined planning conditions remain below the {planning_threshold:.1f} kW grid capacity, with no predicted warnings or breaches.'
        action = 'Consider progressing the selected scenario, retaining a margin for forecast uncertainty.'
    if cap_enabled and capped_energy_kwh > 0:
        action += f' Arrange delivery of the {capped_energy_kwh:.2f} kWh suppressed by the load cap later or elsewhere.'
    if shifted_beyond_horizon_kwh > 0:
        action += f' Account for {shifted_beyond_horizon_kwh:.2f} kWh shifted beyond the forecast window.'
    action += ' Review historical peak-demand risk and independently verify available capacity before committing to expansion.'
    if scenario_peak < base_peak and scenario_growth_pct > 0:
        action += ' Peak demand fell despite positive growth; review the combined charging controls and model sensitivity before relying on this result.'
    summary_metrics = [
        ('Peak demand change', f'{peak_pct:+.1f}%' if peak_pct is not None else f'{scenario_peak-base_peak:+.1f} kW', '#FFFFFF'),
        ('Energy consumption change', f'{energy_pct:+.1f}%' if energy_pct is not None else f'{energy_delta:+.1f} kWh', '#FFFFFF'),
        ('Remaining forecast headroom', f'{scenario_headroom:.1f} kW', accent),
        ('Total time at or above warning threshold', _format_duration(scenario_warning_minutes), accent),
    ]
    summary_tiles = ''.join(
        f'<div style="background:#1D4068;border-radius:12px;padding:14px;">'
        f'<div style="color:#CBDCF0!important;font-size:15px;">{_planning_escape(label)}</div>'
        f'<div style="color:{colour}!important;font-size:26px;font-weight:800;margin-top:5px;">{_planning_escape(value)}</div></div>'
        for label, value, colour in summary_metrics
    )
    from streamlit.components.v1 import html as _summary_frame
    _summary_html = (
        '<div style="background:#10294B;border-radius:18px;padding:24px;margin:0;color:#FFFFFF!important;">'
        '<div style="color:#FFFFFF!important;font-size:24px;font-weight:800;">Planning Results Summary</div>'
        f'<div style="color:{accent}!important;font-weight:700;margin:10px 0 16px;">{_planning_escape(status)}</div>'
        '<div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;">' + summary_tiles + '</div>'
        '<div style="border-top:1px solid #496786;margin:18px 0 12px;"></div>'
        '<div style="color:#FFFFFF!important;font-weight:700;">Overall conclusion</div>'
        f'<div style="color:#FFFFFF!important;margin:8px 0;">{_planning_escape(conclusion)}</div>'
        '<div style="color:#CBDCF0!important;font-size:14px;">Warning duration is cumulative across the forecast period, not a countdown.</div>'
        '<div style="border-top:1px solid #496786;margin:18px 0 12px;"></div>'
        '<div style="color:#8CE3DA!important;font-weight:700;">Recommended action</div>'
        f'<div style="color:#FFFFFF!important;margin-top:8px;">{_planning_escape(action)}</div></div>'
    )
    _summary_frame(
        '<!doctype html><html><head><meta charset="utf-8"><style>'
        'html,body{margin:0;padding:0;background:transparent;font-family:Arial,sans-serif;line-height:1.5;}'
        '*{box-sizing:border-box;} @media(max-width:480px){div[style*="grid-template-columns"]{grid-template-columns:1fr!important;}}'
        '</style></head><body>' + _summary_html + '</body></html>',
        height=850 if len(action) > 400 else 720, scrolling=True,
    )


elif nav_selection == "⚙️ Model Performance":
    _depot_workspace_navy_style()
    st.title("⚙️ Model Performance")
    _historical_dates = pd.to_datetime(y_test.index, errors="coerce")
    _performance_period = (f"{_historical_dates.min():%d %b %Y} – {_historical_dates.max():%d %b %Y}"
                           if len(_historical_dates) and not pd.isna(_historical_dates.min()) else "Not recorded")

    st.markdown("""
    <style>
    .ov-model-table-wrap { background: #102449; border: 1px solid #345d89; border-radius: 14px; padding: 12px; }
    .ov-model-table thead th { background: #1c4674; color: #FFFFFF; }
    .ov-model-table tbody tr:not(.selected-model-row):nth-child(odd) td { background: #19365e; color: #FFFFFF; }
    .ov-model-table tbody tr:not(.selected-model-row):nth-child(even) td { background: #214575; color: #FFFFFF; }
    </style>
    """, unsafe_allow_html=True)


    # Only display results derived from the selected depot's active pipeline.
    _performance_depot = st.session_state.get("current_depot", "")
    with st.container(border=True):
        _depot_actual = np.asarray(y_test.values, dtype=float)
        _depot_lstm = np.asarray(xgb_predictions, dtype=float)  # Legacy pipeline key; contains LSTM predictions.
        _depot_baseline = np.asarray(baseline_predictions, dtype=float)
        _valid = (np.isfinite(_depot_actual) & np.isfinite(_depot_lstm) & np.isfinite(_depot_baseline))
        if _valid.sum() >= 2:
            _a, _l, _b = _depot_actual[_valid], _depot_lstm[_valid], _depot_baseline[_valid]
            _rows = []
            for _name, _pred in (("Previous-day baseline", _b), ("Saved LSTM", _l)):
                _ab = _a >= float(st.session_state["grid_limit"])
                _pb = _pred >= float(st.session_state["grid_limit"])
                _tp = int((_ab & _pb).sum())
                _fn = int((_ab & ~_pb).sum())
                _fp = int((~_ab & _pb).sum())
                _tn = int((~_ab & ~_pb).sum())
                _precision = _tp / (_tp + _fp) if (_tp + _fp) else None
                _recall = _tp / (_tp + _fn) if (_tp + _fn) else None
                _specificity = _tn / (_tn + _fp) if (_tn + _fp) else None
                _f1 = (2 * _precision * _recall / (_precision + _recall)
                       if _precision is not None and _recall is not None and _precision + _recall else None)
                _rows.append({"Model": _name,
                    "MAE (kW)": float(mean_absolute_error(_a, _pred)),
                    "RMSE (kW)": float(np.sqrt(mean_squared_error(_a, _pred))),
                    "R²": float(r2_score(_a, _pred)),
                    "Breach recall (%)": 100 * _recall if _recall is not None else None,
                    "False alarm ratio (%)": 100 * _fp / (_tp + _fp) if _tp + _fp else None,
                    "Breach precision (%)": 100 * _precision if _precision is not None else None,
                    "F1-score (%)": 100 * _f1 if _f1 is not None else None,
                    "Balanced accuracy (%)": 50 * (_recall + _specificity) if _recall is not None and _specificity is not None else None,
                    "Specificity (%)": 100 * _specificity if _specificity is not None else None,
                    "Mean bias error (kW)": float(np.mean(_pred - _a)),
                })
            _depot_metrics = pd.DataFrame(_rows)
            from streamlit.components.v1 import html as _performance_frame
            from html import escape as _perf_escape
            _pm = _depot_metrics.iloc[1]
            _bm = _depot_metrics.iloc[0]
            _reduction = (100 * (1 - _pm['MAE (kW)'] / _bm['MAE (kW)'])
                          if _bm['MAE (kW)'] > 0 else float('nan'))
            _reduction_text = f"{_reduction:+.1f}%" if np.isfinite(_reduction) else "N/A"
            _assessment = ("Lower MAE and RMSE than the previous-day baseline."
                           if _pm['MAE (kW)'] < _bm['MAE (kW)'] and _pm['RMSE (kW)'] < _bm['RMSE (kW)']
                           else "Review the comparison table for relative model performance.")
            _rmse_reduction = (100 * (1 - _pm['RMSE (kW)'] / _bm['RMSE (kW)']) if _bm['RMSE (kW)'] > 0 else float('nan'))
            _recall_value = _pm['Breach recall (%)']
            def _performance_reduction_note(value):
                if not np.isfinite(value):
                    return "Baseline reduction unavailable"
                return f"{abs(value):.1f}% {'lower' if value >= 0 else 'higher'} than baseline"
            _tiles = [
                ("Mean absolute error", f"{_pm['MAE (kW)']:.2f} kW", _performance_reduction_note(_reduction)),
                ("Root mean squared error", f"{_pm['RMSE (kW)']:.2f} kW", _performance_reduction_note(_rmse_reduction)),
                ("Within ±3 kW", f"{100 * np.mean(np.abs(_a - _l) <= 3):.1f}%", "Descriptive error tolerance"),
                ("Breach recall", f"{_recall_value:.1f}%" if pd.notna(_recall_value) else "N/A", "Share of observed capacity breaches detected"),
                ("Evaluation coverage", f"{int(_valid.sum()):,}", "Paired held-out readings"),
                ("Grid capacity", f"{float(st.session_state['grid_limit']):.1f} kW", "Current breach evaluation threshold"),
            ]
            _tile_html = ''.join(f'<div class="tile"><small>{_perf_escape(k)}</small><strong>{_perf_escape(v)}</strong><span>{_perf_escape(n)}</span></div>' for k,v,n in _tiles)
            _performance_frame('<!doctype html><html><head><meta charset="utf-8"><style>'
                '*{box-sizing:border-box}body{margin:0;font:16px Arial,sans-serif;color:#fff}section{background:#17365a;border-radius:16px;padding:18px}'
                'h2{margin:0 0 8px;font-size:23px}p{margin:10px 0;line-height:1.4}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}'
                '.tile{background:#20466d;border-radius:10px;padding:13px;border-top:3px solid #42ced1}small,span{color:#d3e2f4;display:block;font-size:13px}strong{display:block;font-size:25px;margin:7px 0} @media(max-width:650px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}}'
                '</style></head><body><section><h2>' + _perf_escape(str(_performance_depot)) + ' — Model Performance Dashboard</h2>'
                '<p style="color:#c9dcef">Original saved model · Historical held-out evaluation · Selected depot readings only</p><div class="grid">' + _tile_html + '</div>'
                '<p style="color:#91e5da">' + _perf_escape(_assessment) + '</p><p style="font-size:13px;color:#d3e2f4">Not validation of multi-step or hybrid forecasts. Average error alone does not establish breach detection reliability.</p></section></body></html>', height=540, scrolling=True)
            # The duplicate two-model score table and the coloured review/retrain
            # banner are intentionally omitted from the presentation view.
            # Scores remain computed above for traceability and are shown in the
            # dedicated historical evaluation below.
            st.caption("Historical saved-model diagnostic · same held-out readings as the accuracy summary below; not a live forecast.")
            _plot = go.Figure()
            _plot_times = pd.DatetimeIndex(y_test.index)[_valid][:400]
            _plot.add_scatter(x=_plot_times, y=_a[:400], mode="lines", name="Actual", line=dict(color="#174b91", width=2.5))
            _plot.add_scatter(x=_plot_times, y=_l[:400], mode="lines", name="Saved LSTM", line=dict(color="#009c91", width=2))
            _plot.add_scatter(x=_plot_times, y=_b[:400], mode="lines", name="Previous-day baseline", line=dict(color="#dc2626", dash="dash"))
            _plot.update_layout(title="Historical Demand — Actual vs Predicted (first 400 readings)",
                                xaxis_title="Held-out date and time", yaxis_title="Demand (kW)", height=400,
                                font=dict(color="#17263B", size=14),
                                legend=dict(orientation="h", y=1.02, x=0, font=dict(color="#17263B", size=13)),
                                xaxis=dict(tickfont=dict(color="#334155", size=12)),
                                yaxis=dict(tickfont=dict(color="#334155", size=12)))
            st.plotly_chart(_plot, use_container_width=True)
            with st.expander("Additional depot-specific diagnostic plots", expanded=False):
                _scatter = go.Figure()
                _scatter.add_scatter(x=_a, y=_l, mode="markers", name="LSTM predictions",
                                     marker=dict(opacity=0.35, size=5))
                _scatter.add_scatter(x=[float(min(_a.min(), _l.min())), float(max(_a.max(), _l.max()))],
                                     y=[float(min(_a.min(), _l.min())), float(max(_a.max(), _l.max()))],
                                     mode="lines", name="Perfect prediction")
                _scatter.update_layout(title="Actual vs predicted demand", xaxis_title="Actual (kW)",
                                       yaxis_title="Predicted (kW)")
                st.plotly_chart(_scatter, use_container_width=True)
                _residuals = _a - _l
                _res = go.Figure()
                _res.add_histogram(x=_residuals, nbinsx=45, name="LSTM residuals")
                _res.update_layout(title="LSTM residual distribution", xaxis_title="Actual minus predicted (kW)")
                st.plotly_chart(_res, use_container_width=True)
                _error = go.Figure()
                _error.add_scatter(y=_residuals[:400], mode="lines", name="Residual")
                _error.add_hline(y=0, line_dash="dash")
                _error.update_layout(title="Residuals over held-out observations", xaxis_title="15-minute observation",
                                     yaxis_title="Error (kW)")
                st.plotly_chart(_error, use_container_width=True)
        else:
            st.info("No valid held-out observations are available for this depot.")
    with st.expander("How to interpret evaluation metrics", expanded=False):
        st.write("Lower MAE and RMSE mean smaller prediction errors. Breach recall measures the proportion of actual capacity breaches detected. Compare models on the same held-out readings; low average error does not guarantee breach detection.")
    _available_metrics = ["MAE (kW)", "RMSE (kW)", "R²", "Breach recall (%)",
                          "False alarm ratio (%)", "Breach precision (%)", "F1-score (%)",
                          "Balanced accuracy (%)", "Specificity (%)", "Mean bias error (kW)"]
    with st.expander("Adjust evaluation metrics (optional)", expanded=False):
        _selected_metrics = st.multiselect(
            "Choose evaluation metrics", _available_metrics,
            default=_available_metrics[:5], key="depot_performance_metric_selection",
            help="Five criteria are selected by default. Choose any combination of ten."
        )
    # Use the latest experiment rows only for Bexleyheath performance diagnostics.
    _latest_prediction_rows = None
    if _performance_depot == "Bexleyheath":
        _prediction_root = Path(__file__).resolve().parent
        _prediction_path = _prediction_root / "bexleyheath_latest" / "predictions.csv"
        if not _prediction_path.exists():
            _prediction_path = _prediction_root / "experiments" / "short_term_and_30day_forecasting" / "tables" / "short_term_test_predictions.csv"
        try:
            _latest_prediction_rows = pd.read_csv(_prediction_path, parse_dates=["timestamp"]).sort_values("timestamp")
            _fields = ["actual_kw", "baseline_kw", "random_forest_kw", "xgboost_kw", "lstm_kw"]
            if (len(_latest_prediction_rows) != 5616 or _latest_prediction_rows["timestamp"].isna().any()
                    or _latest_prediction_rows["timestamp"].duplicated().any()
                    or not np.isfinite(_latest_prediction_rows[_fields].to_numpy(dtype=float)).all()):
                raise ValueError("Expected 5,616 complete unique held-out readings")
            _actual_check = _latest_prediction_rows["actual_kw"].to_numpy(dtype=float)
            _pred_check = _latest_prediction_rows["lstm_kw"].to_numpy(dtype=float)
            if not (round(float(mean_absolute_error(_actual_check, _pred_check)), 3) == 0.562
                    and round(float(np.sqrt(mean_squared_error(_actual_check, _pred_check))), 3) == 1.352
                    and round(float(r2_score(_actual_check, _pred_check)), 3) == 0.924):
                raise ValueError("Prediction rows do not match the latest experiment metrics")
        except Exception as _prediction_error:
            _latest_prediction_rows = None
            st.warning(f"Latest Bexleyheath diagnostic predictions unavailable: {_prediction_error}")
    # Final four-model comparison is archived Bexleyheath evidence only.
    if _performance_depot == "Bexleyheath":
        try:
            _latest_dir = Path(__file__).resolve().parent / "bexleyheath_latest"
            _cmp = pd.read_csv(_latest_dir / "metrics.csv")
            # Never substitute the duration of a different training run. The archived
            # comparison CSV is the source of truth for this historical table.
            _required = {"Model", "Training_Time_Seconds", "MAE_kW", "RMSE_kW", "R2",
                         "Breach_Recall", "False_Alarm_Ratio", "F1_Score", "Balanced_Accuracy"}
            _missing = _required.difference(_cmp.columns)
            if _missing:
                raise ValueError(f"Archived comparison is missing columns: {sorted(_missing)}")
            _cmp["Training_Time_Seconds"] = pd.to_numeric(_cmp["Training_Time_Seconds"], errors="raise")
            if _cmp["Model"].duplicated().any():
                raise ValueError("Archived comparison contains duplicate model rows")
            st.subheader("Final Model Comparison · archived experiment")
            st.caption(
                "Latest four-model held-out experiment: 5,616 readings, 176 observed breaches at 17 kW. "
                "These are saved one-step evaluation results, not a live or recursive forecast. "
                "Training durations are from the supplied experiment results."
            )
            st.caption(
                "Previous-day same-time is the operational baseline. Random Forest and XGBoost "
                "are conventional machine-learning alternatives; LSTM is the selected deep-learning model."
            )
            _show = _cmp.copy()
            _show.loc[_show["Model"].astype(str).str.upper() == "LSTM", "Role"] = "Selected deep-learning model"
            _show["MAE (kW)"] = _show["MAE_kW"].map(lambda v: f"{v:.3f}")
            _show["RMSE (kW)"] = _show["RMSE_kW"].map(lambda v: f"{v:.3f}")
            _show["R²"] = _show["R2"].map(lambda v: f"{v:.3f}")
            _show["Breach Recall"] = _show["Breach_Recall"].map(lambda v: f"{100*v:.1f}%")
            _show["False Alarm Ratio"] = _show["False_Alarm_Ratio"].map(lambda v: f"{100*v:.1f}%")
            _show["F1"] = _show["F1_Score"].map(lambda v: f"{100*v:.1f}%")
            _show["Balanced Accuracy"] = _show["Balanced_Accuracy"].map(lambda v: f"{100*v:.1f}%")
            _show["Peak-demand MAE (kW)"] = _show["PeakDemandMAE_kW"].map(lambda v: f"{v:.3f}")
            _show["Training Duration (s)"] = _show["Training_Time_Seconds"].map(lambda v: f"{v:.1f}")

            _comparison_view = _show[
                ["Model","Role","MAE (kW)","RMSE (kW)","R²","Breach Recall",
                 "False Alarm Ratio","F1","Balanced Accuracy","Peak-demand MAE (kW)","Training Duration (s)"]
            ].copy()

            # Render as a custom HTML table so header and selected-model styling
            # remain consistent across Streamlit versions.
            _headers = list(_comparison_view.columns)
            _table_html = """
            <div class="ov-model-table-wrap">
                <table class="ov-model-table">
                    <thead><tr>
            """
            for _col in _headers:
                _table_html += f"<th>{_col}</th>"
            _table_html += "</tr></thead><tbody>"

            for _, _row in _comparison_view.iterrows():
                _row_class = "selected-model-row" if str(_row["Model"]).upper() == "LSTM" else ""
                _table_html += f'<tr class="{_row_class}">'
                for _col in _headers:
                    _table_html += f"<td>{_row[_col]}</td>"
                _table_html += "</tr>"

            _table_html += "</tbody></table></div>"
            st.markdown(_table_html, unsafe_allow_html=True)

            # Metric-winner scorecard: computed from the same archived CSV as the table.
            # A light background and white text on dark winning cells keep every label readable.
            _scorecard_models = ["Previous-day same-time", "Random Forest", "XGBoost", "LSTM"]
            _scorecard_criteria = [
                ("Lowest MAE", "MAE_kW", False),
                ("Lowest RMSE", "RMSE_kW", False),
                ("Highest R²", "R2", True),
                ("Highest breach recall", "Breach_Recall", True),
                ("Lowest false alarm ratio", "False_Alarm_Ratio", False),
                ("Highest F1-score", "F1_Score", True),
                ("Highest balanced accuracy", "Balanced_Accuracy", True),
                ("Fastest training", "Training_Time_Seconds", False),
                ("Lowest peak-demand MAE", "PeakDemandMAE_kW", False),
            ]
            _scorecard_rows = _cmp.set_index("Model").reindex(_scorecard_models)
            _wins = dict.fromkeys(_scorecard_models, 0)
            _body = []
            for _label, _column, _higher in _scorecard_criteria:
                _values = pd.to_numeric(_scorecard_rows[_column], errors="coerce")
                if _column == "Training_Time_Seconds":
                    _values.loc["Previous-day same-time"] = np.nan
                _valid = _values.dropna()
                _best = (_valid.max() if _higher else _valid.min()) if len(_valid) else None
                _cells = []
                for _name, _v in _values.items():
                    _win = _best is not None and pd.notna(_v) and np.isclose(_v, _best, rtol=1e-9, atol=1e-12)
                    if _win: _wins[_name] += 1
                    if pd.isna(_v):
                        _text = "No training" if _column == "Training_Time_Seconds" and _name == "Previous-day same-time" else "N/A"
                    elif _column in ("Breach_Recall", "False_Alarm_Ratio", "F1_Score", "Balanced_Accuracy"):
                        _text = f"{100*_v:.1f}%"
                    else:
                        _text = f"{_v:.3f}" if _column != "Training_Time_Seconds" else f"{_v:.2f} s"
                    _cells.append(f'<td style="padding:10px 6px;text-align:center;border:2px solid white;background:{"#0F766E" if _win else "#EDF2F7"};color:{"#FFFFFF" if _win else "#172033"};font-weight:{700 if _win else 400}">{_text}{" · Best" if _win else ""}</td>')
                _body.append(f'<tr><th style="text-align:left;padding:10px;color:#172033;background:#F8FAFC">{_label}</th>{"".join(_cells)}</tr>')
            _short_names = ["Baseline", "Random Forest", "XGBoost", "LSTM"]
            _headers = "".join(f'<th style="padding:12px 6px;color:white;background:#23496d">{label}<div style="color:#a5e8e3;font-size:12px">{_wins[name]} / 9 wins</div></th>' for name,label in zip(_scorecard_models,_short_names))
            st.markdown(f'<div style="border-radius:14px;overflow:hidden;background:#173557;padding:16px;margin:16px 0"><div style="color:white;font-size:22px;font-weight:750;margin-bottom:8px">Nine-criteria model scorecard</div><div style="color:#dce8f5;margin-bottom:14px">Saved Bexleyheath held-out experiment · Best values highlighted in teal</div><div style="overflow-x:auto"><table style="width:100%;min-width:580px;border-collapse:collapse;font-size:14px;background:white"><thead><tr><th style="background:#23496d;color:white;padding:12px;text-align:left">Evaluation criterion</th>{_headers}</tr></thead><tbody>{"".join(_body)}</tbody></table></div></div>', unsafe_allow_html=True)
            st.caption("MAE, RMSE and peak-demand MAE are in kW. The baseline requires no training and is excluded from the fitted-model training-speed comparison. Tied best values share a win.")
            _optivolt_result_card("Why LSTM was selected", f"LSTM leads {_wins['LSTM']} of 9 criteria in the saved comparison. Metric wins are descriptive; review breach detection and error separately for operational decisions.")

            # Four-model historical charts: always derive values from the archived
            # comparison CSV and held-out predictions, never from screenshot labels.
            _plot_order = ["Previous-day same-time", "Random Forest", "XGBoost", "LSTM"]
            _plot_labels = ["Baseline", "Random Forest", "XGBoost", "LSTM"]
            _plot_cmp = _cmp.set_index("Model").reindex(_plot_order)
            _plot_colors = ["#64748B", "#2563EB", "#D97706", "#0F766E"]
            _chart_layout = dict(
                paper_bgcolor="white", plot_bgcolor="white",
                font=dict(color="#172033", size=14),
                legend=dict(font=dict(color="#172033", size=13)),
                margin=dict(l=55, r=30, t=60, b=65), height=440,
            )
            def _archived_bars(title, series, ytitle, *, percent=False, zero_line=False):
                _fig = go.Figure()
                for _field, _legend, _color in series:
                    _vals = pd.to_numeric(_plot_cmp[_field], errors="coerce")
                    if percent:
                        _vals = _vals * 100
                    _fig.add_bar(
                        x=_plot_labels, y=_vals.tolist(), name=_legend,
                        marker_color=_color,
                        text=[f"{v:.1f}%" if percent else f"{v:.3f}" for v in _vals],
                        textposition="outside", textfont=dict(color="#172033", size=13),
                    )
                _fig.update_layout(**_chart_layout, title=title, barmode="group",
                                   yaxis_title=ytitle, uniformtext_minsize=11,
                                   uniformtext_mode="show")
                _fig.update_yaxes(zeroline=zero_line, zerolinecolor="#334155",
                                  gridcolor="#E2E8F0", rangemode="tozero")
                _fig.update_xaxes(tickfont=dict(color="#172033", size=12))
                return _fig

            st.markdown("#### Forecasting Accuracy")
            _error_fig = _archived_bars(
                "Forecast error — four approaches",
                [("MAE_kW", "MAE (kW)", "#2563EB"),
                 ("RMSE_kW", "RMSE (kW)", "#EA580C")],
                "Error (kW) · lower is better")
            _optivolt_plotly_chart(_error_fig, use_container_width=True)
            st.caption("MAE is the average absolute error; RMSE penalises large errors more strongly. "
                       "Both are computed from the archived held-out evaluation.")

            st.markdown("#### Capacity-Breach Detection")
            _breach_fig = _archived_bars(
                "Breach recall and false alarm ratio",
                [("Breach_Recall", "Breach recall · higher is better", "#2563EB"),
                 ("False_Alarm_Ratio", "False alarm ratio · lower is better", "#EA580C")],
                "Percent (%)", percent=True)
            _breach_fig.update_yaxes(range=[0, 100])
            _optivolt_plotly_chart(_breach_fig, use_container_width=True)
            st.caption("Breach recall measures the share of actual capacity breaches detected. "
                       "False alarm ratio measures the share of predicted breaches that did not occur. "
                       "Higher recall and lower false alarm ratio are desirable.")

            st.markdown("#### Held-Out Residual Distribution Across Four Approaches")
            st.image(str(_latest_dir / "residual.png"), use_container_width=True)
            st.caption("Latest experiment residuals (5,616 readings).")

            st.markdown("#### Additional Four-Model Performance Comparisons")
            _r2_fig = _archived_bars(
                "Held-out R² across four approaches",
                [("R2", "R²", "#2563EB")],
                "R² · higher is better", zero_line=True)
            _r2_fig.update_yaxes(rangemode="normal")
            _optivolt_plotly_chart(_r2_fig, use_container_width=True)
            st.caption("R² compares explained variance with a constant-mean predictor; "
                       "negative values indicate performance worse than that reference.")

            _counts_fig = _archived_bars(
                "Capacity-breach detection counts",
                [("TP", "True positives (detected breaches)", "#2563EB"),
                 ("FP", "False positives (false alarms)", "#EA580C"),
                 ("FN", "False negatives (missed breaches)", "#0F766E")],
                "Number of held-out 15-minute intervals")
            _optivolt_plotly_chart(_counts_fig, use_container_width=True)
            st.caption("True positives are correctly identified breaches; false positives "
                       "are false alarms; false negatives are missed actual breaches.")

            _f1_fig = go.Figure()
            for _label, _value, _color in zip(_plot_labels, 100*_plot_cmp["F1_Score"], _plot_colors):
                _f1_fig.add_scatter(x=[0, _value], y=[_label, _label], mode="lines", line=dict(color=_color, width=4), showlegend=False)
                _f1_fig.add_scatter(x=[_value], y=[_label], mode="markers+text", marker=dict(color=_color, size=15), text=[f"{_value:.1f}%"], textposition="middle right", showlegend=False)
            _f1_fig.update_layout(**_chart_layout, title="Capacity-breach F1-score", xaxis_title="F1-score (%) · higher is better")
            _f1_fig.update_xaxes(range=[0, 110], gridcolor="#E2E8F0")
            _f1_fig.update_yaxes(autorange="reversed")
            _optivolt_plotly_chart(_f1_fig, use_container_width=True)
            st.caption("F1 combines breach precision and recall; higher values indicate a better balance between missed breaches and false alarms.")

            _balanced_fig = go.Figure()
            for _i, (_label, _value, _color) in enumerate(zip(_plot_labels, 100*_plot_cmp["Balanced_Accuracy"], _plot_colors)):
                _balanced_fig.add_trace(go.Indicator(mode="gauge+number", value=float(_value), number=dict(suffix="%", valueformat=".1f"), title=dict(text=_label), gauge=dict(axis=dict(range=[0,100]), bar=dict(color=_color), bgcolor="#E2E8F0"), domain=dict(x=[(_i%2)*.52, (_i%2)*.52+.46], y=[.60,.92] if _i<2 else [.05,.37])))
            _balanced_fig.update_layout(**_chart_layout, title="Balanced accuracy for capacity-breach detection")
            _balanced_fig.update_layout(height=760, margin=dict(t=100, b=65, l=45, r=45), title=dict(y=0.98, yanchor="top"))
            st.plotly_chart(_balanced_fig, use_container_width=True)
            # Decision-focused commentary is available on demand, not shown by default.
            with st.expander("Interpret model performance plots · decision guidance", expanded=False):
                def _metric_leader(field, higher=False, percent=False):
                    values = pd.to_numeric(_plot_cmp[field], errors="coerce")
                    if values.dropna().empty:
                        return "Not available"
                    idx = values.idxmax() if higher else values.idxmin()
                    val = float(values.loc[idx]) * (100 if percent else 1)
                    return f"{idx} ({val:.2f}{'%' if percent else ''})"
                st.markdown(
                    "**Forecast accuracy:** The lowest MAE is **" + _metric_leader("MAE_kW") +
                    "** and the lowest RMSE is **" + _metric_leader("RMSE_kW") +
                    "**. Prefer lower errors for energy scheduling, but check errors during peaks before committing capacity.\n\n"
                    "**Explained variation:** The highest held-out R² is **" + _metric_leader("R2", True) +
                    "**. A negative R² means the method underperforms a constant-mean reference.\n\n"
                    "**Breach detection:** Highest recall: **" + _metric_leader("Breach_Recall", True, True) +
                    "**; lowest false-alarm ratio: **" + _metric_leader("False_Alarm_Ratio", False, True) +
                    "**. For grid protection, missed breaches deserve particular scrutiny; false alerts also carry an operational cost.\n\n"
                    "**Detection balance:** Best F1: **" + _metric_leader("F1_Score", True, True) +
                    "**; best balanced accuracy: **" + _metric_leader("Balanced_Accuracy", True, True) +
                    "**. Review the TP/FP/FN chart to see the actual number of missed and false alerts.\n\n"
                    "**Residual distribution:** A box centred near zero with a narrow spread indicates smaller, less biased errors. "
                    "Long whiskers indicate occasional large misses; assess whether those coincide with charging peaks.\n\n"
                    "**Decision guidance:** Select a model only after reviewing held-out error, missed capacity breaches, "
                    "false alarms and operating constraints together. These historical results do not validate future fleet-growth scenarios."
                )
            st.caption("Balanced accuracy averages sensitivity and specificity, "
                       "so the relatively rare breach class is not overwhelmed by non-breach intervals.")

            _peak_values = _plot_cmp["PeakDemandMAE_kW"].tolist()
            _peak_fig = go.Figure(go.Bar(x=_peak_values, y=_plot_labels, orientation="h", marker_color=_plot_colors, text=[f"{v:.3f}" for v in _peak_values], textposition="outside", cliponaxis=False))
            _peak_fig.update_layout(**_chart_layout, title="Peak-demand MAE", xaxis_title="Error during observed breaches (kW) · lower is better")
            _peak_fig.update_xaxes(range=[0, max(_peak_values)*1.2], gridcolor="#E2E8F0")
            _peak_fig.update_yaxes(autorange="reversed", automargin=True)
            _optivolt_plotly_chart(_peak_fig, use_container_width=True)
            _training_fig = _archived_bars("Training duration", [("Training_Time_Seconds", "Training duration", "#2563EB")], "Seconds")
            _optivolt_plotly_chart(_training_fig, use_container_width=True)
            st.caption("Baseline requires no fitting; XGBoost is the fastest fitted model.")
            for _col, _name in zip(st.columns(4), _scorecard_models):
                _col.metric(_name + " wins", int(_wins[_name]))
            # Supplementary archived figures use the same saved held-out rows as
            # the comparison table. No fitting or model evaluation runs on page load.
            st.markdown("#### Supplementary evaluation evidence")
            if _latest_prediction_rows is not None:
                _arch = _latest_prediction_rows.copy()
                _needed = {"timestamp", "actual_kw", "random_forest_kw", "xgboost_kw", "lstm_kw"}
                if _needed.issubset(_arch.columns):
                    _arch = _arch.dropna(subset=list(_needed)).sort_values("timestamp")
                    _actual = _arch["actual_kw"].to_numpy(dtype=float)
                    _limit = 17.0
                    with st.expander("Additional historical plots (optional)", expanded=False):
                        st.markdown("#### 1. Capacity-breach confusion matrices — 17.0 kW")
                        st.caption("Same held-out observations and threshold for every model. Rows are actual status; columns are predicted status.")
                        # Show all four matrices without hidden tabs.
                        _cm_tabs = [*st.columns(2), *st.columns(2)]
                        for _tab, _name, _field in zip(_cm_tabs,
                                tuple(_plot_order),
                                ("baseline_kw", "random_forest_kw", "xgboost_kw", "lstm_kw")):
                            with _tab:
                                _tn, _fp, _fn, _tp = (int(_plot_cmp.loc[_name, c]) for c in ("TN", "FP", "FN", "TP"))
                                _neg_total = max(1, _tn + _fp)
                                _pos_total = max(1, _fn + _tp)
                                _fig = go.Figure(go.Heatmap(z=[[0,1],[2,0]], x=["Predicted no breach", "Predicted breach"], y=["Actual no breach", "Actual breach"], zmin=0, zmax=2, colorscale=[[0,"#0F766E"],[.2499,"#0F766E"],[.25,"#FCE8C3"],[.7499,"#FCE8C3"],[.75,"#FBD6D6"],[1,"#FBD6D6"]], showscale=False, hoverinfo="skip"))
                                for _row, _counts, _denom in ((0, (_tn, _fp), _neg_total), (1, (_fn, _tp), _pos_total)):
                                    for _col_idx, _count in enumerate(_counts):
                                        _pct = 100*_count/_denom
                                        _fig.add_annotation(x=["Predicted no breach", "Predicted breach"][_col_idx], y=["Actual no breach", "Actual breach"][_row], text=f"<b>{_count:,}</b><br>{_pct:.1f}%", showarrow=False, font=dict(size=19, color="white" if _row==_col_idx else "#14233a"))
                                _fig.update_layout(
                                    title=None,
                                    height=460, margin=dict(l=30, r=35, t=65, b=35),
                                    xaxis=dict(title=dict(text="Predicted status", font=dict(color="#172B4D", size=17)),
                                               tickfont=dict(color="#172B4D", size=15),
                                               side="bottom", fixedrange=True),
                                    yaxis=dict(title=dict(text="Actual status", font=dict(color="#172B4D", size=17)),
                                               tickfont=dict(color="#172B4D", size=15),
                                               autorange="reversed", fixedrange=True,
                                               scaleanchor="x", scaleratio=1),
                                    font=dict(size=15, color="#172B4D"),
                                    paper_bgcolor="white", plot_bgcolor="white")
                                st.markdown(f"**{_name} — capacity-breach confusion matrix**")
                                st.plotly_chart(_fig, use_container_width=True, config={"displayModeBar": False},
                                                key=f"archived_confusion_{_field}")
                                st.caption(f"True negatives: {_tn:,} · False positives: {_fp:,} · "
                                           f"False negatives: {_fn:,} · True positives: {_tp:,}. "
                                           "Teal = correct, amber = false alarm, red = missed breach. Percentages are within each actual class; "
                                           "numbers are held-out 15-minute intervals.")
                        st.caption("LSTM detects more true breaches, although Random Forest produces slightly fewer false alarms.")
                        st.markdown("#### Historical 24-hour prediction comparison")
                        _day = _arch.loc[_arch["timestamp"].dt.normalize() == pd.Timestamp("2022-07-23")]
                        st.caption("Historical one-step predictions and absolute errors for 23 July 2022.")
                        if len(_day) == 96 and _day["timestamp"].diff().dropna().eq(pd.Timedelta(minutes=15)).all():
                            _day_fig = go.Figure()
                            _day_err = go.Figure()
                            _day_fig.add_scatter(x=_day["timestamp"], y=_day["actual_kw"], name="Actual demand", line=dict(color="#172033", width=3.5))
                            for _field, _name, _color, _dash in zip(("baseline_kw", "random_forest_kw", "xgboost_kw", "lstm_kw"), _plot_labels, _plot_colors, ("dot", "dash", "dashdot", "solid")):
                                _err = (_day["actual_kw"]-_day[_field]).abs()
                                _line = dict(color=_color, dash=_dash, width=2.6)
                                _day_fig.add_scatter(x=_day["timestamp"], y=_day[_field], name=_name, line=_line)
                                _day_err.add_scatter(x=_day["timestamp"], y=_err, name=f"{_name} (MAE {_err.mean():.2f} kW)", line=_line)
                            _day_fig.add_hline(y=17, line_dash="dash", line_color="#DC2626", annotation_text="Planning threshold 17 kW", annotation_position="top left")
                            _day_fig.add_hline(y=13.6, line_dash="dot", line_color="#D97706", annotation_text="Warning 13.6 kW", annotation_position="bottom left")
                            for _panel, _title, _axis in ((_day_fig, "Actual versus predicted demand", "Demand (kW)"), (_day_err, "Absolute prediction error", "Absolute error (kW)")):
                                _panel.update_layout(**_chart_layout)
                                _panel.update_layout(title=dict(text=_title, x=0.02, y=0.98, font=dict(size=18)), height=440,
                                    margin=dict(l=70, r=25, t=125, b=60),
                                    legend=dict(orientation="h", x=0, xanchor="left", y=1.04, yanchor="bottom", font=dict(size=12)),
                                    yaxis_title=_axis, xaxis_title="Historical time · 23 July 2022", hovermode="x unified")
                                _panel.update_xaxes(tickformat="%H:%M", dtick=10800000, range=[_day["timestamp"].iloc[0], _day["timestamp"].iloc[-1]+pd.Timedelta(minutes=15)])
                                _panel.update_yaxes(rangemode="tozero")
                            st.plotly_chart(_day_fig, use_container_width=True, key="archived_day_demand_refined")
                            st.plotly_chart(_day_err, use_container_width=True, key="archived_day_error_refined")
                            st.caption("23 July 2022 · 96 historical one-step predictions; not a 24-hour-ahead recursive forecast.")
                        else:
                            st.info("A complete 24-hour comparison is not available for the selected historical day.")
                        st.markdown("#### LSTM daily predictions within ±1 kW")
                        _daily = _arch.assign(within=(_arch["actual_kw"]-_arch["lstm_kw"]).abs().le(1)).groupby(_arch["timestamp"].dt.normalize())["within"].agg(["mean","size"])
                        _daily_fig = go.Figure(go.Scatter(x=_daily.index, y=100*_daily["mean"], mode="lines+markers", name="Daily share", line=dict(color="#0F766E"), customdata=_daily["size"], hovertemplate="%{x|%d %b %Y}: %{y:.1f}% (%{customdata} readings)<extra></extra>"))
                        _daily_fig.add_hline(y=100*_daily["mean"].mean(), line_dash="dash", line_color="#D97706", annotation_text=f"Daily mean {100*_daily['mean'].mean():.1f}%")
                        _daily_fig.update_layout(**_chart_layout, yaxis_title="Predictions within ±1 kW (%)")
                        _daily_fig.update_yaxes(range=[0,105])
                        _optivolt_plotly_chart(_daily_fig, use_container_width=True)
                        st.caption(f"Overall reading-weighted share: {100*np.average(_daily['mean'], weights=_daily['size']):.1f}%. Daily mean weights each date equally; partial days may have fewer readings.")
                        st.markdown("#### Historical observed demand profile")
                        try:
                            _history = load_real_depot_data("Bexleyheath").dropna(subset=["Timestamp","Demand_kW"])
                            _peak_row = _history.loc[_history["Demand_kW"].idxmax()]
                            _hist_fig = go.Figure(go.Scattergl(x=_history["Timestamp"], y=_history["Demand_kW"], mode="lines", name="Observed demand", line=dict(color="#2563EB", width=1)))
                            _hist_fig.add_hline(y=17, line_dash="dash", line_color="#DC2626", annotation_text="Historical planning threshold 17 kW")
                            _hist_fig.add_hline(y=13.6, line_dash="dash", line_color="#D97706", annotation_text="Historical warning 13.6 kW")
                            _hist_fig.add_scatter(x=[_peak_row["Timestamp"]], y=[_peak_row["Demand_kW"]], mode="markers", marker=dict(color="#DC2626", symbol="diamond", size=12), name=f"Peak {_peak_row['Demand_kW']:.1f} kW")
                            _hist_fig.update_layout(**_chart_layout, yaxis_title="Observed demand (kW)")
                            _optivolt_plotly_chart(_hist_fig, use_container_width=True)
                            st.caption("Full observed history, including training observations. Thresholds are the historical experiment settings, not current depot configuration.")
                        except Exception:
                            st.info("Historical demand profile is unavailable.")

                    st.caption("Training durations and held-out errors below use the latest experiment. Earlier archived LSTM training history is not substituted.")
                    _loss_image = Path(__file__).resolve().parent / "21_lstm_training_validation_loss.png"
                    _four_model_training_diagnostics(_cmp)

                    st.markdown("#### 3. Full held-out actual vs LSTM predicted demand")
                    _pred = _arch["lstm_kw"].to_numpy(dtype=float)
                    _fig = go.Figure()
                    _fig.add_trace(go.Scattergl(x=_arch["timestamp"], y=_actual,
                        mode="lines", name="Actual demand"))
                    _fig.add_trace(go.Scattergl(x=_arch["timestamp"], y=_pred,
                        mode="lines", name="LSTM prediction"))
                    _fig.add_hline(y=_limit, line_dash="dash",
                        annotation_text="Planning capacity (17.0 kW)")
                    _fig.update_layout(xaxis_title="Held-out date", yaxis_title="Demand (kW)", height=440)
                    st.plotly_chart(_fig, use_container_width=True)
                    st.caption("Latest 5,616-reading held-out experiment; one-step predictions, not a 24-hour recursive forecast.")
                else:
                    st.info("The archived held-out predictions CSV is missing required columns.")
            else:
                st.warning("Latest held-out predictions are required for these diagnostics.")

            for _image, _caption in (("peak.png", "Latest held-out peak detail"), ("scatter.png", "Latest held-out actual versus LSTM predictions")):
                st.image(str(_latest_dir / _image), use_container_width=True)
                st.caption(_caption)


        except Exception as _comparison_error:
            st.caption(f"Final comparison CSV could not be displayed: {_comparison_error}")


    # This section is the original saved model evaluation, not the experiment being trained above.
    _legacy_start = y_test.index.min().strftime("%d %b %Y %H:%M") if len(y_test) else "Not recorded"
    _legacy_end = y_test.index.max().strftime("%d %b %Y %H:%M") if len(y_test) else "Not recorded"
    from html import escape as _evaluation_escape
    from streamlit.components.v1 import html as _evaluation_scope_frame
    _evaluation_scope_frame(f"""
    <!doctype html><html><head><meta charset="utf-8"><style>
    * {{box-sizing:border-box}} body {{margin:0;font-family:Arial,sans-serif;line-height:1.45}}
    .scope {{background:#17365d;color:#fff;border-radius:16px;border-top:4px solid #28b9bc;padding:20px}}
    h2 {{font-size:23px;margin:0 0 8px;color:#fff}} p {{margin:6px 0;color:#dce9fa;font-size:15px}}
    .facts {{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;margin:14px 0}}
    .fact {{background:#21466e;border-radius:10px;padding:12px;min-width:0;overflow-wrap:anywhere}}
    .fact span {{display:block;color:#c4d9ef;font-size:13px}} .fact strong {{display:block;color:white;font-size:17px;margin-top:4px}}
    @media(max-width:650px) {{.facts {{grid-template-columns:1fr}}}}
    </style></head><body><section class="scope">
    <h2>Saved LSTM Model Evaluation</h2>
    <p>Historical held-out evidence · Previous-day same-time baseline comparison{ " · Separate original evaluation, not the latest four-model experiment" if _performance_depot == "Bexleyheath" else "" }</p>
    <div class="facts">
    <div class="fact"><span>Selected depot</span><strong>{_evaluation_escape(str(st.session_state['current_depot']))}</strong></div>
    <div class="fact"><span>Validation approach</span><strong>Held-out testing</strong></div>
    <div class="fact"><span>Evaluation coverage</span><strong>{len(y_test):,} readings</strong></div>
    </div>
    <p>Both models use the same unseen historical demand readings for a fair comparison. Optional training experiments are separate.</p>
    </section></body></html>
    """, height=255, scrolling=True)
    with st.expander("Model health, traceability & uncertainty", expanded=False):
        st.subheader("Model Health & Traceability")
        st.caption(f"Historical test data period: {_legacy_start} to {_legacy_end}. These are reading timestamps, not the evaluation execution date.")
        st.markdown(
            f"""
            <div class="ov-info-grid-4">
                <div class="ov-info-card">
                    <div class="ov-info-label">Model Health</div>
                    <div class="ov-info-value ov-info-value-small">{model_health_status}</div>
                </div>
                <div class="ov-info-card">
                    <div class="ov-info-label">Model Version</div>
                    <div class="ov-info-value ov-info-value-small">{model_version}</div>
                </div>
                <div class="ov-info-card">
                    <div class="ov-info-label">Held-Out R²</div>
                    <div class="ov-info-value">{f"{model_r2:.3f}" if np.isfinite(model_r2) else "N/A"}</div>
                </div>
                <div class="ov-info-card">
                    <div class="ov-info-label">Peak Forecast Range</div>
                    <div class="ov-info-value">{forecast_peak_lower:.1f}–{forecast_peak_upper:.1f} kW</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(
            "Model health is based on whether held-out MAE and RMSE outperform the previous-day same-time baseline. "
            "The forecast range is an empirical uncertainty indicator derived from held-out residuals."
        )

    if _performance_depot != "Bexleyheath" or _latest_prediction_rows is not None:
        _diagnostic_actual = y_test
        _diagnostic_pred = xgb_predictions
        if _performance_depot == "Bexleyheath" and _latest_prediction_rows is not None:
            _diagnostic_actual = _latest_prediction_rows.set_index("timestamp")["actual_kw"]
            _diagnostic_pred = _latest_prediction_rows["lstm_kw"].to_numpy(dtype=float)
        # Custom metric cards are used instead of st.metric so the full labels
        # remain visible without Streamlit truncating them with ellipses.
        # Accuracy summary is calculated from the complete held-out dataset,
        # not from the 7-day diagnostic zoom or illustrative values.
        _accuracy_actual = np.asarray(_diagnostic_actual.values, dtype=float)
        _accuracy_pred = np.asarray(_diagnostic_pred, dtype=float)
        _accuracy_valid = np.isfinite(_accuracy_actual) & np.isfinite(_accuracy_pred)
        _accuracy_actual = _accuracy_actual[_accuracy_valid]
        _accuracy_pred = _accuracy_pred[_accuracy_valid]
        _accuracy_errors = _accuracy_actual - _accuracy_pred
        _accuracy_abs_errors = np.abs(_accuracy_errors)
        _within_1_pct = (100.0 * np.mean(_accuracy_abs_errors <= 1.0)
                         if _accuracy_abs_errors.size else float("nan"))
        _within_3_pct = (100.0 * np.mean(_accuracy_abs_errors <= 3.0)
                         if _accuracy_abs_errors.size else float("nan"))
        _above_3_pct = (100.0 * np.mean(_accuracy_abs_errors > 3.0)
                        if _accuracy_abs_errors.size else float("nan"))
        _heldout_r2 = (float(r2_score(_accuracy_actual, _accuracy_pred))
                       if _accuracy_actual.size > 1 else float("nan"))
        _heldout_mae = (float(mean_absolute_error(_accuracy_actual, _accuracy_pred))
                        if _accuracy_actual.size else float("nan"))
        _heldout_rmse = (float(np.sqrt(mean_squared_error(_accuracy_actual, _accuracy_pred)))
                         if _accuracy_actual.size else float("nan"))
        from html import escape as _perf_escape
        def _perf_pct(value):
            return f"{value:.1f}%" if np.isfinite(value) else "N/A"
        within_1_value = _perf_pct(_within_1_pct)
        within_3_value = _perf_pct(_within_3_pct)
        above_3_value = _perf_pct(_above_3_pct)
        # Keep the original saved-model diagnostics separate from the latest experiment.
        _comparison_metrics = model_meta
        _comparison_heading = "Comparison with previous-day same-time baseline"
        _comparison_scope = "Both models are evaluated on the same held-out observations, excluded from LSTM training."
        _validation_scope = "Historical held-out validation"
        _comparison_available = True
        if _performance_depot == "Bexleyheath":
            _validation_scope = "Latest four-model experiment · held-out diagnostics"
            _comparison_heading += " · latest four-model experiment"
            _comparison_scope = "Same 5,616 held-out readings and 17 kW threshold as the nine-criteria scorecard. The error-tolerance cards and diagnostic plots use these same readings."
            try:
                _latest_comparison = pd.read_csv(Path(__file__).resolve().parent / "bexleyheath_latest" / "metrics.csv").set_index("Model", verify_integrity=True)
                def _latest_pair_metrics(name):
                    row = _latest_comparison.loc[name]
                    values = [float(row[k]) for k in ("MAE_kW", "RMSE_kW", "Breach_Recall", "False_Alarm_Ratio")]
                    if not np.isfinite(values).all():
                        raise ValueError("Non-finite comparison metrics")
                    return dict(mae=values[0], rmse=values[1], recall=f"{100*values[2]:.2f}%", far=f"{100*values[3]:.2f}%")
                _comparison_metrics = dict(metrics_baseline=_latest_pair_metrics("Previous-day same-time"), metrics_xgb=_latest_pair_metrics("LSTM"))
            except Exception:
                _comparison_available = False
                _comparison_scope = "Latest experiment metrics unavailable; original saved-model values are not substituted."
        mae_improvement = (
            100.0
            * (_comparison_metrics["metrics_baseline"]["mae"] - _comparison_metrics["metrics_xgb"]["mae"])
            / _comparison_metrics["metrics_baseline"]["mae"]
            if _comparison_metrics["metrics_baseline"]["mae"] > 0
            else 0.0
        )
        rmse_improvement = (
            100.0
            * (_comparison_metrics["metrics_baseline"]["rmse"] - _comparison_metrics["metrics_xgb"]["rmse"])
            / _comparison_metrics["metrics_baseline"]["rmse"]
            if _comparison_metrics["metrics_baseline"]["rmse"] > 0
            else 0.0
        )

        _perf_rows = [
            ("Mean absolute error (MAE)", "mae", " kW", f"{mae_improvement:+.1f}% reduction" if mae_improvement >= 0 else f"{abs(mae_improvement):.1f}% increase"),
            ("Root mean squared error (RMSE)", "rmse", " kW", f"{rmse_improvement:+.1f}% reduction" if rmse_improvement >= 0 else f"{abs(rmse_improvement):.1f}% increase"),
            ("Breach recall (TPR)", "recall", "", "Higher is better"),
            ("False alarm ratio", "far", "", "Lower is better"),
        ]
        _perf_table = "".join(
            "<tr><th scope='row'>" + _perf_escape(label) + "</th><td>" + _perf_escape(str(_comparison_metrics['metrics_baseline'][key])+unit) + "</td><td><strong>" + _perf_escape(str(_comparison_metrics['metrics_xgb'][key])+unit) + "</strong></td><td>" + _perf_escape(change) + "</td></tr>"
            for label,key,unit,change in _perf_rows
        )
        if not _comparison_available:
            _perf_table = '<tr><td colspan="4">Latest experiment comparison unavailable.</td></tr>'
        _perf_cards = "".join(
            f'<div class="opv-mini"><span>{label}</span><strong>{_perf_pct(value)}</strong><div class="opv-track"><i style="width:{max(0,min(100,float(value))) if np.isfinite(value) else 0}%;background:{color}"></i></div></div>'
            for label,value,color in [("Within ±1 kW",_within_1_pct,"#087f78"),("Within ±3 kW",_within_3_pct,"#087f78"),("Above 3 kW",_above_3_pct,"#b45309")]
        )
        _perf_conclusion = ("The saved LSTM reduces both MAE and RMSE compared with the previous-day baseline." if mae_improvement > 0 and rmse_improvement > 0 else "Review the error comparison: the saved LSTM does not improve both error metrics.")
        if not _comparison_available:
            _perf_conclusion = "Latest experiment comparison unavailable."
        _comparison_recall = str(_comparison_metrics["metrics_xgb"]["recall"]) if _comparison_available else "N/A"
        from streamlit.components.v1 import html as _validation_frame
        _validation_frame(f"""
        <html><head><meta charset="utf-8"></head><body style="margin:0;font-family:Arial,sans-serif">
        <style>
        .opv-validation {{background:#f7faff;border:1px solid #cddded;border-radius:14px;padding:18px;color:#172b46!important;font-size:15px;line-height:1.45}}
        .opv-validation h3,.opv-validation h4 {{color:#17365d!important;margin:0 0 8px!important;padding:0!important}}
        .opv-validation p {{color:#334155!important;margin:8px 0!important}}
        .opv-mini-grid {{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;margin:10px 0}}
        .opv-mini {{background:white;border:1px solid #d7e3ef;border-radius:10px;padding:12px;color:#334155!important}}
        .opv-mini strong {{display:block;font-size:26px;color:#17365d!important;margin:4px 0}}
        .opv-scope-tile {{background:#17365d;color:#d4e4f5;border-radius:10px;padding:12px;min-width:0;overflow-wrap:anywhere}}
        .opv-scope-tile strong {{display:block;color:#fff;font-size:20px;margin-top:6px}}
        .opv-track {{height:6px;background:#dce4ed;border-radius:8px;overflow:hidden}} .opv-track i {{display:block;height:100%}}
        .opv-table-scroll {{overflow-x:auto;margin:10px 0}}
        .opv-validation table {{width:100%;border-collapse:collapse;background:white;font-size:14px;margin:0!important}}
        .opv-validation th,.opv-validation td {{padding:10px!important;border:1px solid #d7e3ef;color:#17365d!important;text-align:left}}
        .opv-validation thead th {{background:#17365d;color:white!important}}
        .opv-validation tbody td:nth-child(3) {{background:#e8f5f3}}
        .opv-validation .opv-note {{border-left:4px solid #087f78;padding:8px 12px;background:#eaf3fa;margin-top:12px}}
        @media(max-width:650px) {{.opv-mini-grid {{grid-template-columns:1fr}}}}
        </style>
        <section class="opv-validation">
        <h3>Model Performance &amp; Validation Summary</h3>
        <p>{_perf_escape(str(_performance_depot))} · {_perf_escape(_validation_scope)}</p>
        <div class="opv-mini-grid">
        <div class="opv-scope-tile">Validation approach<strong>Held-out testing</strong></div>
        <div class="opv-scope-tile">Evaluation coverage<strong>{len(_diagnostic_actual):,} readings</strong></div>
        <div class="opv-scope-tile">Grid capacity<strong>{float(st.session_state["grid_limit"]):,.1f} kW</strong></div>
        </div>
        <h4>Historical prediction error tolerance</h4>
        <div class="opv-mini-grid">{_perf_cards}</div>
        <p>The bands overlap: within ±1 kW is included in within ±3 kW. These are descriptive error bands, not operational acceptance thresholds or error-free prediction rates.</p>
        <h4>{_perf_escape(_comparison_heading)}</h4>
        <div class="opv-table-scroll"><table><thead><tr><th>Metric</th><th>Baseline</th><th>Saved LSTM</th><th>Comparison</th></tr></thead><tbody>{_perf_table}</tbody></table></div>
        <p>{_perf_escape(_comparison_scope)}</p>
        <div class="opv-note"><h4>Evaluation conclusion</h4><p>{_perf_conclusion} Recorded breach recall: {_perf_escape(_comparison_recall)}. Use for exploratory demand forecasting and capacity planning with supplementary risk checks. These results do not establish multi-step or hybrid forecast accuracy.</p></div>
        </section>
        </body></html>
        """, height=890, scrolling=True)

        st.subheader(
            "Held-Out Test Analysis"
        )

        # Full held-out test metrics. The 7-day plots below are visual zooms only.
        residuals = _diagnostic_actual.values - _diagnostic_pred
        test_start_label = _diagnostic_actual.index.min().strftime("%d %b %Y")
        test_end_label = _diagnostic_actual.index.max().strftime("%d %b %Y")
        r2 = r2_score(_diagnostic_actual.values, _diagnostic_pred)

        zoom_days = 7
        zoom_end = _diagnostic_actual.index.max()
        zoom_start = zoom_end - pd.Timedelta(days=zoom_days)
        zoom_mask = _diagnostic_actual.index >= zoom_start
        y_test_zoom = _diagnostic_actual.loc[zoom_mask]
        xgb_predictions_zoom = np.asarray(_diagnostic_pred)[zoom_mask]
        residuals_zoom = residuals[zoom_mask]
        zoom_start_label = y_test_zoom.index.min().strftime("%d %b %Y %H:%M")
        zoom_end_label = y_test_zoom.index.max().strftime("%d %b %Y %H:%M")

        st.caption("All performance scores and percentage charts use the complete held-out test set; the optional 7-day comparison is for visual inspection.")

        # The dense full-period timeline is intentionally omitted. The scatter plot
        # below evaluates all held-out observations, and the optional 7-day view
        # preserves an interpretable demand-over-time comparison.

        # Primary visual: actual versus predicted across all held-out observations
        # One scatter view is retained to avoid redundant/less-informative zooming.
        scatter_max_raw = float(max(_diagnostic_actual.max(), _diagnostic_pred.max()))
        scatter_max = max(1.0, np.ceil(scatter_max_raw * 1.05))

        st.subheader("LSTM Prediction Agreement — Full Held-Out Test Set")
        st.caption(
            f"R² = **{r2:.3f}** | "
            f"MAE = **{f'{_heldout_mae:.3f}' if _performance_depot == 'Bexleyheath' else model_meta['metrics_xgb']['mae']} kW** | "
            f"RMSE = **{f'{_heldout_rmse:.3f}' if _performance_depot == 'Bexleyheath' else model_meta['metrics_xgb']['rmse']} kW**"
        )

        fig_scat_full = go.Figure()
        fig_scat_full.add_trace(
            go.Scatter(
                x=_diagnostic_actual.values,
                y=_diagnostic_pred,
                mode="markers",
                marker=dict(size=5, opacity=0.42, color="#1D4ED8"),
                name="Held-out observations",
                hovertemplate=(
                    "Actual: %{x:.2f} kW"
                    "<br>Predicted: %{y:.2f} kW"
                    "<extra></extra>"
                ),
            )
        )
        fig_scat_full.add_trace(
            go.Scatter(
                x=[0, scatter_max],
                y=[0, scatter_max],
                mode="lines",
                line=dict(color="#64748B", width=2, dash="dash"),
                name="Ideal prediction (y = x)",
                hoverinfo="skip",
            )
        )
        fig_scat_full.update_layout(
            xaxis_title="Actual Demand (kW)",
            yaxis_title="LSTM Predicted Demand (kW)",
            template="plotly_white",
            height=520,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.01,
                xanchor="left",
                x=0.0,
            ),
            margin=dict(l=25, r=25, t=55, b=45),
            hovermode="closest",
        )
        fig_scat_full.update_xaxes(
            range=[0, scatter_max],
            autorange=False,
            showgrid=True,
            gridcolor="rgba(148,163,184,0.18)",
            zeroline=True,
            zerolinecolor="rgba(100,116,139,0.55)",
        )
        fig_scat_full.update_yaxes(
            range=[0, scatter_max],
            autorange=False,
            showgrid=True,
            gridcolor="rgba(148,163,184,0.18)",
            zeroline=True,
            zerolinecolor="rgba(100,116,139,0.55)",
        )
        fig_scat_full.update_layout(
            paper_bgcolor="#F4F8FC", plot_bgcolor="#F4F8FC",
            font=dict(color="#334155", size=12),
        )
        fig_scat_full.update_xaxes(gridcolor="rgba(148,163,184,0.18)")
        fig_scat_full.update_yaxes(gridcolor="rgba(148,163,184,0.18)")
        _optivolt_plotly_chart(fig_scat_full, use_container_width=True)


        # Percentage-based diagnostics use disjoint bins across the full held-out test period.
        st.subheader("Absolute Prediction Error Distribution")
        st.caption(
            f"All bars represent prediction errors grouped by size, including 0–1 kW. "
            f"**Within ±1 kW: {within_1_value} · Within ±3 kW: {within_3_value} · "
            f"Above 3 kW: {above_3_value}.** "
            "The ±3 kW share combines the first three bars; bars themselves are mutually exclusive."
        )
        _error_edges = [0.0, 1.0, 2.0, 3.0, 5.0, float("inf")]
        _error_names = ["0–1 kW", ">1–2 kW", ">2–3 kW", ">3–5 kW", ">5 kW"]
        _error_counts = [
            int(np.sum((_accuracy_abs_errors >= _error_edges[i] if i == 0
                        else _accuracy_abs_errors > _error_edges[i]) &
                       (_accuracy_abs_errors <= _error_edges[i+1])))
            for i in range(len(_error_names))
        ]
        _error_pcts = [100.0 * n / len(_accuracy_abs_errors) if len(_accuracy_abs_errors) else 0.0
                       for n in _error_counts]
        _error_dist_fig = go.Figure(go.Bar(
            x=_error_names, y=_error_pcts,
            marker_color=["#0F766E", "#0D9488", "#2DD4BF", "#F59E0B", "#DC2626"],
            text=[f"{v:.1f}%" for v in _error_pcts], textposition="outside",
            customdata=_error_counts,
            hovertemplate="Absolute error: %{x}<br>Share: %{y:.1f}%<br>Predictions: %{customdata:,}<extra></extra>",
        ))
        _error_dist_fig.update_layout(
            template="plotly_white", height=320, showlegend=False,
            xaxis_title="Absolute Prediction Error Range",
            yaxis_title="Share of Predictions (%)",
            yaxis=dict(range=[0, max(10, min(110, max(_error_pcts, default=0) * 1.2))], ticksuffix="%"),
            margin=dict(l=15, r=15, t=25, b=40),
        )
        _error_dist_fig.update_layout(
            paper_bgcolor="#F4F8FC", plot_bgcolor="#F4F8FC",
            font=dict(color="#334155", size=12),
        )
        _error_dist_fig.update_xaxes(gridcolor="rgba(148,163,184,0.18)")
        _error_dist_fig.update_yaxes(gridcolor="rgba(148,163,184,0.18)")
        _optivolt_plotly_chart(_error_dist_fig, use_container_width=True)

        st.subheader("Direction of LSTM Prediction Errors")
        st.caption("Within ±1 kW is a separate category. Underprediction and overprediction show errors outside that band.")
        _n_under = int(np.sum(_accuracy_errors > 1.0))
        _n_within = int(np.sum(np.abs(_accuracy_errors) <= 1.0))
        _n_over = int(np.sum(_accuracy_errors < -1.0))
        _direction_counts = [_n_under, _n_within, _n_over]
        _direction_pcts = [100.0 * n / len(_accuracy_errors) if len(_accuracy_errors) else 0.0
                           for n in _direction_counts]
        _direction_fig = go.Figure(go.Bar(
            x=["Underpredicted >1 kW", "Within ±1 kW", "Overpredicted >1 kW"],
            y=_direction_pcts,
            marker_color=["#DC2626", "#0F766E", "#EA580C"],
            text=[f"{v:.1f}%" for v in _direction_pcts], textposition="outside",
            customdata=_direction_counts,
            hovertemplate="%{x}<br>Share: %{y:.1f}%<br>Predictions: %{customdata:,}<extra></extra>",
        ))
        _direction_fig.update_layout(
            template="plotly_white", height=310, showlegend=False,
            xaxis_title=None, yaxis_title="Share of Predictions (%)",
            yaxis=dict(range=[0, max(10, min(110, max(_direction_pcts, default=0) * 1.2))], ticksuffix="%"),
            margin=dict(l=15, r=15, t=25, b=45),
        )
        _direction_fig.update_layout(
            paper_bgcolor="#F4F8FC", plot_bgcolor="#F4F8FC",
            font=dict(color="#334155", size=12),
        )
        _direction_fig.update_xaxes(gridcolor="rgba(148,163,184,0.18)")
        _direction_fig.update_yaxes(gridcolor="rgba(148,163,184,0.18)")
        _optivolt_plotly_chart(_direction_fig, use_container_width=True)

        # ================================================================
        # 7-DAY ZOOMED VIEW
        # ================================================================
        with st.expander("7-Day Detailed View — Demand Comparison", expanded=False):
            st.markdown("### Detailed LSTM Prediction Performance")
            st.caption(
                f"Displayed window: **{zoom_start_label} – {zoom_end_label}**. "
                "This is a visual zoom only; all formal model metrics above still use the full held-out test period."
            )

            fig_avp_zoom = go.Figure()
            fig_avp_zoom.add_trace(
                go.Scatter(
                    x=y_test_zoom.index,
                    y=y_test_zoom.values,
                    name="Actual Demand",
                    mode="lines",
                    line=dict(color="#0F172A", width=1.6),
                    hovertemplate="%{x|%d %b %Y %H:%M}<br>Actual: %{y:.2f} kW<extra></extra>",
                )
            )
            fig_avp_zoom.add_trace(
                go.Scatter(
                    x=y_test_zoom.index,
                    y=xgb_predictions_zoom,
                    name="LSTM Prediction",
                    mode="lines",
                    line=dict(color="#10B981", width=1.4, dash="dash"),
                    hovertemplate="%{x|%d %b %Y %H:%M}<br>Predicted: %{y:.2f} kW<extra></extra>",
                )
            )
            fig_avp_zoom.update_layout(
                title={
                    "text": "LSTM Prediction Accuracy — 7-Day Detailed View",
                    "x": 0.01,
                    "xanchor": "left",
                    "y": 0.97,
                    "yanchor": "top",
                },
                xaxis_title="Date",
                yaxis_title="Demand (kW)",
                template="plotly_white",
                height=450,
                hovermode="x unified",
                legend=dict(orientation="h", y=1.04, x=0.01, xanchor="left"),
                margin=dict(l=20, r=20, t=105, b=35),
            )
            fig_avp_zoom.update_xaxes(
                showgrid=True,
                gridcolor="rgba(148,163,184,0.18)",
            )
            fig_avp_zoom.update_yaxes(
                rangemode="tozero",
                showgrid=True,
                gridcolor="rgba(148,163,184,0.18)",
            )
            fig_avp_zoom.update_layout(
                paper_bgcolor="#F4F8FC", plot_bgcolor="#F4F8FC",
                font=dict(color="#334155", size=12),
            )
            fig_avp_zoom.update_xaxes(gridcolor="rgba(148,163,184,0.18)")
            fig_avp_zoom.update_yaxes(gridcolor="rgba(148,163,184,0.18)")
            _optivolt_plotly_chart(fig_avp_zoom, use_container_width=True)

        # Plot 4A: Residual distribution — full held-out range
        mean_residual = float(np.mean(residuals))
        median_residual = float(np.median(residuals))

        st.subheader("Residual Distribution — Full Held-Out Test Set")
        st.caption(
            "Residual = Actual − Predicted | "
            f"Mean residual = **{mean_residual:.2f} kW** | "
            f"Median residual = **{median_residual:.2f} kW**"
        )

        fig_hist_full = go.Figure()
        fig_hist_full.add_trace(
            go.Histogram(
                x=residuals,
                nbinsx=60,
                name="Residual count",
                marker=dict(color="#4F66F2"),
                hovertemplate="Residual bin: %{x:.2f} kW<br>Count: %{y}<extra></extra>",
                showlegend=False,
            )
        )

        # Keep visible vertical reference lines.
        fig_hist_full.add_vline(
            x=0,
            line=dict(color="#111827", dash="dash", width=1.6),
        )
        fig_hist_full.add_vline(
            x=mean_residual,
            line=dict(color="#2563EB", dash="dot", width=1.5),
        )
        fig_hist_full.add_vline(
            x=median_residual,
            line=dict(color="#059669", dash="dot", width=1.5),
        )

        # Dummy line traces provide clear legend entries for the reference lines.
        fig_hist_full.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="lines",
                line=dict(color="#111827", dash="dash", width=1.6),
                name="Zero error",
                hoverinfo="skip",
            )
        )
        fig_hist_full.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="lines",
                line=dict(color="#2563EB", dash="dot", width=1.5),
                name=f"Mean residual = {mean_residual:.2f} kW",
                hoverinfo="skip",
            )
        )
        fig_hist_full.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="lines",
                line=dict(color="#059669", dash="dot", width=1.5),
                name=f"Median residual = {median_residual:.2f} kW",
                hoverinfo="skip",
            )
        )

        fig_hist_full.update_layout(
            xaxis_title="Residual (Actual - Predicted) kW",
            yaxis_title="Count",
            template="plotly_white",
            height=410,
            bargap=0.04,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.01,
                xanchor="left",
                x=0.0,
            ),
            margin=dict(l=25, r=25, t=65, b=45),
        )
        fig_hist_full.update_xaxes(
            showgrid=True,
            gridcolor="rgba(148,163,184,0.18)",
        )
        fig_hist_full.update_yaxes(
            showgrid=True,
            gridcolor="rgba(148,163,184,0.18)",
            rangemode="tozero",
        )
        fig_hist_full.update_layout(
            paper_bgcolor="#F4F8FC", plot_bgcolor="#F4F8FC",
            font=dict(color="#334155", size=12),
        )
        fig_hist_full.update_xaxes(gridcolor="rgba(148,163,184,0.18)")
        fig_hist_full.update_yaxes(gridcolor="rgba(148,163,184,0.18)")
        _optivolt_plotly_chart(fig_hist_full, use_container_width=True)

        # Plot 4B: Residual distribution — zoomed central view
        zoom_limit = float(np.percentile(np.abs(residuals), 95))
        zoom_limit = max(1.0, min(5.0, zoom_limit))

        zoomed_residuals = residuals[
            (residuals >= -zoom_limit) & (residuals <= zoom_limit)
        ]
        central_share = 100.0 * len(zoomed_residuals) / len(residuals)

        with st.expander("Central Residual Distribution — Optional Zoom", expanded=False):
            st.subheader("Residual Distribution — Zoomed Central View")
            st.caption(
                f"Central range: **−{zoom_limit:.2f} to +{zoom_limit:.2f} kW** | "
                f"Contains **{central_share:.1f}%** of held-out residuals | "
                "Full distribution shown above."
            )

            fig_hist_zoom = go.Figure()
            fig_hist_zoom.add_trace(
                go.Histogram(
                    x=zoomed_residuals,
                    nbinsx=40,
                    xbins=dict(
                        start=-zoom_limit,
                        end=zoom_limit,
                        size=(2 * zoom_limit) / 40,
                    ),
                    name="Residual count",
                    marker=dict(color="#4F66F2"),
                    hovertemplate="Residual bin: %{x:.2f} kW<br>Count: %{y}<extra></extra>",
                    showlegend=False,
                )
            )

            fig_hist_zoom.add_vline(
                x=0,
                line=dict(color="#111827", dash="dash", width=1.6),
            )
            fig_hist_zoom.add_vline(
                x=mean_residual,
                line=dict(color="#2563EB", dash="dot", width=1.5),
            )
            fig_hist_zoom.add_vline(
                x=median_residual,
                line=dict(color="#059669", dash="dot", width=1.5),
            )

            fig_hist_zoom.add_trace(
                go.Scatter(
                    x=[None],
                    y=[None],
                    mode="lines",
                    line=dict(color="#111827", dash="dash", width=1.6),
                    name="Zero error",
                    hoverinfo="skip",
                )
            )
            fig_hist_zoom.add_trace(
                go.Scatter(
                    x=[None],
                    y=[None],
                    mode="lines",
                    line=dict(color="#2563EB", dash="dot", width=1.5),
                    name=f"Mean residual = {mean_residual:.2f} kW",
                    hoverinfo="skip",
                )
            )
            fig_hist_zoom.add_trace(
                go.Scatter(
                    x=[None],
                    y=[None],
                    mode="lines",
                    line=dict(color="#059669", dash="dot", width=1.5),
                    name=f"Median residual = {median_residual:.2f} kW",
                    hoverinfo="skip",
                )
            )

            fig_hist_zoom.update_layout(
                xaxis_title="Residual (Actual - Predicted) kW",
                yaxis_title="Count",
                template="plotly_white",
                height=410,
                bargap=0.04,
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.01,
                    xanchor="left",
                    x=0.0,
                ),
                margin=dict(l=25, r=25, t=65, b=45),
            )
            fig_hist_zoom.update_xaxes(
                range=[-zoom_limit, zoom_limit],
                autorange=False,
                showgrid=True,
                gridcolor="rgba(148,163,184,0.18)",
            )
            fig_hist_zoom.update_yaxes(
                showgrid=True,
                gridcolor="rgba(148,163,184,0.18)",
                rangemode="tozero",
            )
            fig_hist_zoom.update_layout(
                paper_bgcolor="#F4F8FC", plot_bgcolor="#F4F8FC",
                font=dict(color="#334155", size=12),
            )
            fig_hist_zoom.update_xaxes(gridcolor="rgba(148,163,184,0.18)")
            fig_hist_zoom.update_yaxes(gridcolor="rgba(148,163,184,0.18)")
            _optivolt_plotly_chart(fig_hist_zoom, use_container_width=True)

    # New experiments are optional and never displace the original historical evidence.
    with st.expander("Optional research experiments (separate from saved-model evaluation)", expanded=False):
        # Depot-specific four-model experiment: opt-in only, with persistent results.
        st.markdown(f"""<div class="ov-depot-navy"><h3>Four-model evidence · {_html_escape(str(_performance_depot))}</h3>
            <div class="ov-muted">Compare models using this depot's own chronological held-out readings.
            Saved experiments are versioned; switching depots never triggers training.</div></div>""", unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown(f"### Four-model experiment · {_html_escape(str(_performance_depot))}")
            st.caption("Train on this depot's own historical data. Chronological 70/15/15 split; no automatic retraining.")
            import depot_model_comparison as _depot_cmp
            _cmp_source = st.radio("Training data source", ["Synthetic sample data", "Actual historical depot readings (July where available)"], horizontal=True, key="four_model_source")
            _cmp_source_key = "synthetic" if _cmp_source.startswith("Synthetic") else "historical"
            _saved_cmp = _depot_cmp.load(_performance_depot)
            if _saved_cmp is not None:
                _saved_meta = _saved_cmp.get("metadata", {})
                _current_fingerprint = _depot_cmp.data_fingerprint(_depot_cmp.synthetic_history(history_series) if _cmp_source_key == "synthetic" else history_series)
                _same_data = _saved_meta.get("source", "historical") == _cmp_source_key and _saved_meta.get("data_fingerprint") == _current_fingerprint
                _same_capacity = abs(float(_saved_meta.get("capacity_kw", float("nan"))) - float(st.session_state["grid_limit"])) < 1e-9
                if not (_same_data and _same_capacity):
                    st.warning("The saved comparison is outdated: this depot's readings or capacity threshold have changed. Retrain the four models to see current depot-specific results. Old results will not be shown as current.")
                    _saved_cmp = None
            st.caption("Synthetic data is for workflow testing only; July readings are actual historical data, not current measurements.")
            _cmp_input = history_series
            _preprocess_key = f"preprocess_{_performance_depot}_{_cmp_source_key}_{int(st.session_state.get('four_model_min_targets', 1000))}_{_depot_cmp.data_fingerprint(history_series)}"
            if st.button("Run preprocessing checks", key="four_model_preprocess_button"):
                with st.spinner("Validating selected depot readings..."):
                    _source_data = _depot_cmp.synthetic_history(_cmp_input) if _cmp_source_key == "synthetic" else _cmp_input
                    st.session_state[_preprocess_key] = _depot_cmp.diagnose(_source_data, min_targets=int(st.session_state.get("four_model_min_targets", 1000)))
            _quality = st.session_state.get(_preprocess_key)
            _cmp_report = _quality if _quality is not None else None
            if _cmp_report is None:
                st.info("Choose a data source and click Run preprocessing checks to inspect its quality before training.")
            else:
                _stat_cols = st.columns(3)
                _stat_cols[0].metric("Input readings", f"{_cmp_report['rows']:,}")
                _stat_cols[1].metric("Eligible targets", f"{_cmp_report['eligible_targets']:,}")
                _stat_cols[2].metric("Timestamp gaps", f"{_cmp_report['gaps']:,}")
                with st.expander("Detailed data cleaning and preprocessing results", expanded=True):
                    _display_steps = [dict(step) for step in _quality["steps"]]
                    if _saved_cmp is not None and _saved_cmp['metadata'].get('source') == _cmp_source_key and _saved_cmp['metadata'].get('data_fingerprint') == _depot_cmp.data_fingerprint(_source_data if '_source_data' in locals() else (_depot_cmp.synthetic_history(_cmp_input) if _cmp_source_key == 'synthetic' else _cmp_input)):
                        for _step in _display_steps:
                            if _step['Step'] in ('Chronological split', 'Train-only scaling', 'Model training', 'Held-out evaluation'):
                                _step['Status'] = 'Completed (saved experiment)'
                        _display_steps[-2]['Result'] = 'All four models trained; see saved metrics and LSTM epoch history below'
                    st.dataframe(pd.DataFrame(_display_steps), hide_index=True, use_container_width=True)
                    if not _quality["ready"]:
                        st.warning(_quality["recommendation"])
                    st.download_button("Export preprocessing report (CSV)", pd.DataFrame(_quality["steps"]).to_csv(index=False), file_name=f"{_performance_depot}_preprocessing.csv", mime="text/csv", key="main_quality_csv")
            with st.expander("Preprocessing checks and training stages", expanded=False):
                st.write("Load readings → check missing values and 15-minute intervals → construct 96-reading windows → chronological 70/15/15 split → fit scalers on training data → evaluate baseline → train Random Forest (100 trees) → train XGBoost (160 rounds) → train LSTM (epochs shown live) → evaluate and save all four models.")
            _minimum_cmp = st.slider("Minimum eligible training targets", min_value=1000, max_value=200000, value=1000, step=1000, key="four_model_min_targets", help="Each target needs 96 consecutive prior 15-minute readings. The 70/15/15 chronological split and minimum validation/test safeguards remain in force.")
            _epochs_cmp = st.number_input("Maximum LSTM training epochs for comparison", min_value=4, max_value=100, value=12, step=1, key="four_model_epochs")
            _advanced_main = _four_model_advanced_settings("main_cmp")
            if st.button("Train and compare all four models for this depot", key="train_four_models_explicit", type="primary", disabled=not bool(_quality and _quality.get("ready"))):
                try:
                    _progress_area = st.empty()
                    _progress_bar = st.progress(0)
                    def _on_comparison_progress(stage, fraction, detail):
                        _progress_bar.progress(min(100, max(0, int(fraction*100))))
                        _progress_area.info(f"{stage}: {detail}")
                    st.warning("**Training in progress.** Results shown further down are previously saved evaluations, not results from this run. The new comparison will be labelled with its saved date and evaluation period after completion.")
                    with st.spinner("Training four depot-specific models; this may take several minutes..."):
                        _saved_cmp = _depot_cmp.run(_performance_depot, history_series, float(st.session_state["grid_limit"]), int(_epochs_cmp), min_targets=int(_minimum_cmp), source=_cmp_source_key, progress=_on_comparison_progress, training_config=_advanced_main)
                    st.success("Four-model comparison saved for this depot.")
                except Exception as _cmp_error:
                    st.error(f"Comparison could not complete: {_cmp_error}")
            _versions = _depot_cmp.list_versions(_performance_depot)
            if _versions:
                _version_labels = {v['run_id']: f"{v.get('generated_at', v['run_id'])} · {v.get('source', 'historical')} · {v['run_id']}" for v in _versions}
                _version_choice = st.selectbox("View saved experiment (previous results are preserved)",
                    ["Latest result"] + list(_version_labels), format_func=lambda v: "Latest result" if v == "Latest result" else _version_labels[v], key="four_model_version_choice")
                if _version_choice != "Latest result":
                    _saved_cmp = _depot_cmp.load_version(_performance_depot, _version_choice)
                elif _versions:
                    _saved_cmp = _depot_cmp.load_version(_performance_depot, _versions[0]['run_id'])
            if _saved_cmp is not None:
                _cmp_meta = _saved_cmp['metadata']
                st.caption(f"Saved {_cmp_meta['generated_at']} · Version {_cmp_meta.get('run_id', 'legacy')} · {int(_cmp_meta['test_targets']):,} held-out targets · capacity {float(_cmp_meta['capacity_kw']):g} kW")
                st.caption(f"Training period: {_cmp_meta.get('train_start', 'not recorded')} to {_cmp_meta.get('train_end', 'not recorded')} · Held-out evaluation: {_cmp_meta.get('test_start', 'not recorded')} to {_cmp_meta.get('test_end', 'not recorded')}")
                st.success(
                    f"**SAVED experiment — not an in-progress training result.** "
                    f"Data source: **{_cmp_meta.get('source', 'not recorded')}** · "
                    f"Saved: **{_cmp_meta.get('generated_at', 'not recorded')}** · "
                    f"Held-out dates: **{_cmp_meta.get('test_start', 'not recorded')}** to "
                    f"**{_cmp_meta.get('test_end', 'not recorded')}**. "
                    "Any new training run creates a separate version; the previous results remain available."
                )
                st.markdown("#### Four-model comparison · held-out results")
                _view_cols = ['Model'] + [c for c in _selected_metrics if c in _saved_cmp['metrics'].columns]
                if len(_view_cols) > 1:
                    _table_cmp = _saved_cmp['metrics'][_view_cols].copy()
                    for _metric_col in _view_cols[1:]:
                        _table_cmp[_metric_col] = pd.to_numeric(_table_cmp[_metric_col], errors='coerce')
                    st.dataframe(_table_cmp.round(4), hide_index=True, use_container_width=True)
                    st.caption("Blank or unavailable breach metrics mean that the required events were absent; they do not mean zero errors.")
                else:
                    st.info("Choose at least one metric to display the numeric comparison.")
                st.caption("LSTM is the preferred model to review first, but winners are calculated from measured held-out metrics. The application does not alter scores to make LSTM win; activation requires an explicit choice.")
                st.markdown("#### Which model performed best, and why?")
                _comparison_evidence_cards(_saved_cmp['metrics'], _selected_metrics)
                st.caption("Winners are calculated from the selected saved experiment. Synthetic results do not establish operational accuracy.")
                _plot_df = _saved_cmp['predictions'].copy()
                _plot_df['timestamp'] = pd.to_datetime(_plot_df['timestamp'])
                _models_cmp = ['Previous-day baseline', 'Random Forest', 'XGBoost', 'LSTM']
                _shown_cmp = st.multiselect('Models to show on the demand and error charts', _models_cmp,
                    default=_models_cmp, key='four_model_visible_plot_models')
                _window_cmp = st.slider('Number of held-out 15-minute readings to display', 48,
                    max(48, min(len(_plot_df), 2000)), min(len(_plot_df), 400), step=1,
                    key='four_model_plot_window') if len(_plot_df) >= 48 else len(_plot_df)
                _display_cmp = _plot_df.iloc[:_window_cmp]
                _capacity_cmp = float(_cmp_meta['capacity_kw'])
                st.markdown('#### Measured demand compared with predictions')
                _fig_cmp = go.Figure()
                _fig_cmp.add_scatter(x=_display_cmp['timestamp'], y=_display_cmp['actual_kw'],
                    name='Actual measured demand', mode='lines', line=dict(color='#1259b2', width=3))
                for _name_cmp in _shown_cmp:
                    _fig_cmp.add_scatter(x=_display_cmp['timestamp'], y=_display_cmp[_name_cmp],
                        name=_name_cmp, mode='lines')
                _fig_cmp.add_hline(y=_capacity_cmp, line_dash='dash', line_color='#b45309',
                    annotation_text='Planning capacity')
                _fig_cmp.update_layout(xaxis_title='Held-out date and time', yaxis_title='Demand (kW)',
                    height=440, legend=dict(orientation='h', y=-.3), hovermode='x unified')
                _optivolt_plotly_chart(_fig_cmp, use_container_width=True)
                _comparison_plot_explanation(_plot_df, _saved_cmp['metrics'], _capacity_cmp)
                st.caption(f"Displayed: {_display_cmp['timestamp'].iloc[0]} to {_display_cmp['timestamp'].iloc[-1]} "
                    f"({_window_cmp:,} of {len(_plot_df):,} held-out readings). All metrics use the full held-out period.")
                st.markdown('#### Absolute prediction error over time')
                _fig_error_cmp = go.Figure()
                for _name_cmp in _shown_cmp:
                    _fig_error_cmp.add_scatter(x=_display_cmp['timestamp'],
                        y=np.abs(_display_cmp['actual_kw'].to_numpy(dtype=float)-_display_cmp[_name_cmp].to_numpy(dtype=float)),
                        name=_name_cmp, mode='lines')
                st.caption("Each line shows the absolute difference between measured and predicted demand. Values closer to 0 kW indicate smaller errors. Spikes mark intervals where a model performed poorly; use the full held-out comparison table to judge overall performance.")
                _fig_error_cmp.update_layout(xaxis_title='Held-out date and time',
                    yaxis_title='Absolute error (kW) · closer to zero is better', height=350,
                    legend=dict(orientation='h', y=-.3), hovermode='x unified')
                _optivolt_plotly_chart(_fig_error_cmp, use_container_width=True)
                if _shown_cmp and len(_display_cmp):
                    _display_err = {
                        _name: float(np.nanmean(np.abs(_display_cmp['actual_kw'].to_numpy(dtype=float) - _display_cmp[_name].to_numpy(dtype=float))))
                        for _name in _shown_cmp
                    }
                    _best_plot_model = min(_display_err, key=_display_err.get)
                    _optivolt_result_card(
                        "Interpretation · absolute prediction error",
                        f"For the {len(_display_cmp):,} displayed 15-minute readings, {_best_plot_model} has the "
                        f"lowest displayed-window mean absolute error ({_display_err[_best_plot_model]:.3f} kW). "
                        "The error spikes indicate missed demand changes; the full held-out test table above "
                        "is the appropriate basis for choosing an overall model.",
                        "Review intervals with large errors, particularly near the depot capacity limit. "
                        "A low average error alone does not demonstrate reliable breach detection."
                    )

                with st.expander('Further diagnostics · residual distributions and actual-versus-predicted', expanded=False):
                    _fig_err = go.Figure()
                    for _name_cmp in _shown_cmp:
                        _fig_err.add_histogram(x=(_plot_df['actual_kw']-_plot_df[_name_cmp]),
                            name=_name_cmp, opacity=.55, nbinsx=35)
                    _fig_err.update_layout(title='Residual distribution · closer to zero is better',
                        barmode='overlay', xaxis_title='Actual minus predicted (kW)')
                    st.plotly_chart(_fig_err, use_container_width=True)
                    _fig_scatter = go.Figure()
                    for _name_cmp in _shown_cmp:
                        _fig_scatter.add_scatter(x=_plot_df['actual_kw'], y=_plot_df[_name_cmp],
                            mode='markers', name=_name_cmp, marker=dict(size=4, opacity=.35))
                    _fig_scatter.update_layout(title='Actual versus predicted · closer to diagonal is better',
                        xaxis_title='Actual (kW)', yaxis_title='Predicted (kW)')
                    st.plotly_chart(_fig_scatter, use_container_width=True)
                with st.expander("Additional held-out diagnostics for each model", expanded=False):
                    st.caption("These plots use held-out 15-minute targets. They do not validate multi-day recursive forecasts.")
                    _diagnostic_models = ['Previous-day baseline', 'Random Forest', 'XGBoost', 'LSTM']
                    for _diag_name in _diagnostic_models:
                        _diag_actual = _plot_df['actual_kw'].to_numpy(dtype=float)
                        _diag_pred = _plot_df[_diag_name].to_numpy(dtype=float)
                        _diag_res = _diag_actual - _diag_pred
                        _diag_col1, _diag_col2 = st.columns(2)
                        with _diag_col1:
                            _diag_scatter = go.Figure()
                            _diag_scatter.add_scatter(x=_diag_actual, y=_diag_pred, mode='markers',
                                marker=dict(size=4, opacity=.35), name=_diag_name)
                            _diag_max = float(max(np.max(_diag_actual), np.max(_diag_pred)))
                            _diag_scatter.add_scatter(x=[0, _diag_max], y=[0, _diag_max],
                                mode='lines', name='Ideal prediction', line=dict(dash='dash'))
                            _diag_scatter.update_layout(title=f'{_diag_name}: actual vs predicted',
                                xaxis_title='Actual demand (kW)', yaxis_title='Predicted demand (kW)')
                            st.plotly_chart(_diag_scatter, use_container_width=True)
                        with _diag_col2:
                            _diag_timeline = go.Figure()
                            _diag_timeline.add_scatter(x=_plot_df['timestamp'].iloc[:500],
                                y=_diag_res[:500], mode='lines', name='Actual minus predicted')
                            _diag_timeline.add_hline(y=0, line_dash='dash')
                            _diag_timeline.update_layout(title=f'{_diag_name}: residual timeline',
                                xaxis_title='Held-out timestamp', yaxis_title='Residual (kW)')
                            st.plotly_chart(_diag_timeline, use_container_width=True)
                _four_model_training_diagnostics(_saved_cmp['metrics'], _saved_cmp.get('history'))
                st.download_button("Export complete model comparison (ZIP)", _depot_cmp.export_bundle(_saved_cmp, _performance_depot), file_name=f"{_performance_depot}_four_model_comparison.zip", mime="application/zip", key="main_comparison_zip")
                st.download_button('Download depot comparison metrics', _saved_cmp['metrics'].to_csv(index=False), file_name=f"{_performance_depot}_model_comparison.csv", mime='text/csv')
                st.download_button('Download depot held-out predictions', _plot_df.to_csv(index=False), file_name=f"{_performance_depot}_heldout_predictions.csv", mime='text/csv')
                with st.expander("Select a trained model for forecasting", expanded=False):
                    st.caption("Select from the four saved models. Synthetic-only models cannot be activated for operational forecasting. Activation is explicit and depot-specific.")
                    _selected_cmp_model = st.selectbox("Model", ["Previous-day baseline", "Random Forest", "XGBoost", "LSTM"], key="depot_cmp_activate_choice")
                    _active_cmp = _depot_cmp.active_selection(_performance_depot)
                    st.write("Currently selected comparison model:", _active_cmp['model'] if _active_cmp else "None — existing saved production LSTM unchanged")
                    if st.button("Activate selected comparison model", disabled=_saved_cmp['metadata'].get('source') == 'synthetic', key="depot_cmp_activate_btn"):
                        try:
                            _depot_cmp.activate(_performance_depot, _selected_cmp_model, _saved_cmp['metadata']['run_id'])
                            st.success("Model selection saved for this depot. Use the selected-model forecast preview below; the existing production forecasting pages remain unchanged.")
                        except Exception as _activate_error:
                            st.error(str(_activate_error))
                with st.expander("Forecast with activated comparison model", expanded=False):
                    _selection_preview = _depot_cmp.active_selection(_performance_depot)
                    if not _selection_preview:
                        st.info("Activate a trained historical-data model above to enable forecasting here.")
                    else:
                        st.caption(f"Activated: {_selection_preview['model']} · {_selection_preview['run_id']}. This is a recursive scenario forecast, not a validated multi-day accuracy claim.")
                        _preview_hours = st.selectbox("Forecast horizon (hours)", [24, 48, 72, 168, 336, 720], key="depot_cmp_preview_hours")
                        if st.button("Generate selected-model forecast", key="depot_cmp_preview_run"):
                            try:
                                _values_preview = _depot_cmp.forecast_selected(_performance_depot, history_series, int(_preview_hours)*4)
                                _times_preview = pd.date_range(pd.Series(history_series).index.max()+pd.Timedelta(minutes=15), periods=len(_values_preview), freq='15min')
                                st.caption(f"Forecast generated: {pd.Timestamp.now(tz='UTC'):%d %b %Y %H:%M UTC} · Forecast period: {_times_preview[0]:%d %b %Y %H:%M} to {_times_preview[-1]:%d %b %Y %H:%M}")
                                st.line_chart(pd.DataFrame({'Forecast demand (kW)':_values_preview}, index=_times_preview))
                                st.metric("Predicted peak demand", f"{np.max(_values_preview):.2f} kW")
                                st.download_button("Download selected-model forecast CSV", pd.DataFrame({'timestamp':_times_preview, 'forecast_kw':_values_preview}).to_csv(index=False), file_name="selected_model_forecast.csv", mime="text/csv", key="depot_cmp_preview_csv")
                            except Exception as _preview_error:
                                st.error(str(_preview_error))
                st.caption('These are newly trained one-step-ahead models, separate from the saved production forecasting model. Training does not activate or replace that model.')
            else:
                st.info('No four-model comparison has been trained and saved for this depot.')


elif nav_selection == "🚨 System Alerts":
    st.title("🚨 System Alerts")
    st.caption("Forecast-based capacity risk for the selected depot.")

    # Keep the alert summary readable even when the application theme applies
    # light-card text styles or overrides Streamlit's default typography.
    st.markdown("""<style>
    section[data-testid="stMain"] .optivolt-info-card-grid .optivolt-info-card {
        background:linear-gradient(155deg,#102B50,#1B4269) !important;
        border:1px solid #42688E !important;
        border-top:3px solid #42CED1 !important;
    }
    section[data-testid="stMain"] .optivolt-info-card-grid .optivolt-info-card-label {
        color:#D6E7F6 !important;
        -webkit-text-fill-color:#D6E7F6 !important;
        font-weight:800 !important;
    }
    section[data-testid="stMain"] .optivolt-info-card-grid .optivolt-info-card-value {
        color:#FFFFFF !important;
        -webkit-text-fill-color:#FFFFFF !important;
        font-weight:800 !important;
    }
    section[data-testid="stMain"] .ov-result-card {
        background:#102B50 !important;
        border-top:1px solid #3B6085 !important;
        border-right:1px solid #3B6085 !important;
        border-bottom:1px solid #3B6085 !important;
    }
    section[data-testid="stMain"] .ov-result-card .ov-result-title,
    section[data-testid="stMain"] .ov-result-card .ov-result-title * {
        color:#FFFFFF !important;
        -webkit-text-fill-color:#FFFFFF !important;
    }
    section[data-testid="stMain"] .ov-result-card .ov-result-body,
    section[data-testid="stMain"] .ov-result-card .ov-result-advice,
    section[data-testid="stMain"] .ov-result-card .ov-result-advice * {
        color:#E4EFFA !important;
        -webkit-text-fill-color:#E4EFFA !important;
    }
    </style>""", unsafe_allow_html=True)

    planning_threshold = float(st.session_state["grid_limit"])
    warning_threshold = float(st.session_state["warn_threshold"])
    latest_data_timestamp = pd.Timestamp(history_series.index.max())
    alert_headroom = planning_threshold - predicted_peak
    utilisation_pct = (100.0 * predicted_peak / planning_threshold) if planning_threshold > 0 else None
    first_warning_time = future_times_index[int(warnings[0])] if len(warnings) else None
    total_warning_minutes = int(len(warnings) * SAMPLING_MINUTES)

    if predicted_peak >= planning_threshold:
        alert_status = "Capacity Breach Predicted"
        status_reason = "Forecast demand reaches or exceeds the grid capacity."
    elif predicted_peak >= warning_threshold:
        alert_status = "Capacity Warning"
        status_reason = "Forecast demand reaches the warning threshold but stays below the grid capacity."
    else:
        alert_status = "No Capacity Alert Predicted"
        status_reason = "Forecast demand remains below the warning threshold throughout the forecast period."

    status_text = f"**{alert_status}** — {status_reason}"
    if alert_status == "Capacity Breach Predicted":
        st.error(status_text)
    elif alert_status == "Capacity Warning":
        st.warning(status_text)
    else:
        st.success(status_text)

    st.subheader("Capacity Risk Summary")
    _optivolt_info_cards([
        ("LSTM Forecast Peak Demand", f"{predicted_peak:.1f} kW"),
        ("Available Grid Headroom", f"{alert_headroom:.1f} kW"),
        ("Warning Threshold", f"{warning_threshold:.1f} kW"),
        ("Grid Capacity Threshold", f"{planning_threshold:.1f} kW"),
    ])

    _optivolt_result_card(alert_status, status_reason,
        operational_recommendation,
        "critical" if alert_status == "Capacity Breach Predicted" else ("warning" if alert_status == "Capacity Warning" else "info"))

    if utilisation_pct is not None:
        utilisation_fig = go.Figure()
        warning_marker_pct = 100 * warning_threshold / planning_threshold
        alert_axis_max = max(110.0, utilisation_pct * 1.14)
        utilisation_fig.add_vrect(x0=0, x1=warning_marker_pct,
                                  fillcolor="rgba(15,159,143,0.08)", line_width=0, layer="below")
        utilisation_fig.add_vrect(x0=warning_marker_pct, x1=100,
                                  fillcolor="rgba(245,158,11,0.13)", line_width=0, layer="below")
        utilisation_fig.add_vrect(x0=100, x1=alert_axis_max,
                                  fillcolor="rgba(220,38,38,0.08)", line_width=0, layer="below")
        utilisation_fig.add_trace(go.Bar(
            x=[utilisation_pct], y=["Forecast peak"], orientation="h",
            marker_color="#0F766E" if utilisation_pct < 80 else ("#D97706" if utilisation_pct < 100 else "#DC2626"),
            text=[f"{utilisation_pct:.1f}% of grid capacity"],
            textposition="outside", cliponaxis=False, showlegend=False,
            hovertemplate="Capacity utilisation: %{x:.1f}%<extra></extra>",
        ))
        for marker, colour, label in [
            (warning_marker_pct, "#D97706", "Warning"),
            (100.0, "#DC2626", "Grid capacity"),
        ]:
            utilisation_fig.add_vline(x=marker, line_width=2, line_dash="dash", line_color=colour)
            utilisation_fig.add_annotation(
                x=marker, y=1.04, yref="paper", text=label, showarrow=False,
                font=dict(size=11, color=colour), yanchor="bottom",
            )
        utilisation_fig.update_layout(
            height=195, margin=dict(l=24, r=100, t=47, b=42),
            xaxis=dict(range=[0, alert_axis_max], title="Grid capacity used (%)",
                       ticksuffix="%", showgrid=True, gridcolor="rgba(148,163,184,0.20)"),
            yaxis=dict(showticklabels=False, showgrid=False),
            font=dict(color="#172033", size=13),
            bargap=0.55, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
        )
        st.plotly_chart(utilisation_fig, use_container_width=True, config={"displayModeBar": False})
        # Visible, high-contrast legend: shaded zones are planning ranges,
        # while the filled bar represents the forecast peak utilisation.
        st.markdown(
            '<div style="display:flex;flex-wrap:wrap;gap:12px 22px;align-items:center;'
            'background:#FFFFFF;border:1px solid #CBD5E1;border-radius:10px;'
            'padding:12px 16px;margin:-4px 0 16px;">'
            '<span style="font-weight:750;color:#17365D;-webkit-text-fill-color:#17365D;">Chart key</span>'
            '<span style="color:#243247;-webkit-text-fill-color:#243247;">'
            '<span style="display:inline-block;width:14px;height:14px;background:#0F766E;'
            'border-radius:3px;vertical-align:-2px;margin-right:6px;"></span>'
            f'Forecast peak: {utilisation_pct:.1f}% ({predicted_peak:.1f} kW)</span>'
            '<span style="color:#243247;-webkit-text-fill-color:#243247;">'
            '<span style="display:inline-block;width:14px;height:14px;background:#D97706;'
            'border-radius:3px;vertical-align:-2px;margin-right:6px;"></span>'
            f'Warning: {warning_marker_pct:.0f}% ({warning_threshold:.1f} kW)</span>'
            '<span style="color:#243247;-webkit-text-fill-color:#243247;">'
            '<span style="display:inline-block;width:14px;height:14px;background:#DC2626;'
            'border-radius:3px;vertical-align:-2px;margin-right:6px;"></span>'
            f'Grid capacity: 100% ({planning_threshold:.1f} kW)</span>'
            '</div>', unsafe_allow_html=True,
        )
        with st.expander("Interpret capacity utilisation and recommended action", expanded=False):
            _optivolt_result_card(
                "Capacity utilisation assessment",
                f"The forecast peak is {predicted_peak:.1f} kW, representing {utilisation_pct:.1f}% "
                f"of the {planning_threshold:.1f} kW planning threshold. "
                f"Headroom at the peak is {alert_headroom:.1f} kW; "
                f"the warning level is {warning_threshold:.1f} kW. "
                f"Projected warning exposure is {_format_duration(total_warning_minutes)} "
                f"and capacity-breach exposure is {_format_duration(total_breach_minutes)}. "
                "These values describe forecast risk, not a verified connection limit or live measurement.",
                operational_recommendation,
                "critical" if predicted_peak >= planning_threshold else
                ("warning" if predicted_peak >= warning_threshold else "info"),
            )
    else:
        st.info("Capacity utilisation is unavailable because the grid capacity is not positive.")

    st.subheader("Warning and Breach Timing")
    _optivolt_info_cards([
        ("First Warning", f"{first_warning_time:%d %b %H:%M}" if first_warning_time is not None else "Not projected"),
        ("First Capacity Breach", f"{first_breach_start_time:%d %b %H:%M}" if first_breach_start_time is not None else "Not projected"),
        ("Total Breach Duration", _format_duration(total_breach_minutes) if total_breach_minutes else "0 minutes"),
    ])

    st.subheader("Operational Recommendation")
    st.write(operational_recommendation)

    with st.expander("Detailed Alert Record and Forecast Context"):
        details = [
            ("Depot", st.session_state["current_depot"]),
            ("Forecast reference", f"{latest_data_timestamp:%d %b %Y, %H:%M}"),
            ("Forecast horizon", f"{int(st.session_state['forecast_horizon'])} hours"),
            ("LSTM forecast peak demand", f"{predicted_peak:.1f} kW"),
            ("Grid headroom at peak", f"{alert_headroom:.1f} kW"),
            ("Warning threshold", f"{warning_threshold:.1f} kW"),
            ("Grid capacity", f"{planning_threshold:.1f} kW"),
            ("Capacity utilisation", f"{utilisation_pct:.1f}%" if utilisation_pct is not None else "Unavailable"),
            ("Alert status", alert_status),
            ("First warning", f"{first_warning_time:%d %b %Y %H:%M}" if first_warning_time is not None else "Not projected"),
            ("Total warning exposure", _format_duration(total_warning_minutes)),
            ("First breach window", (
                f"{first_breach_start_time:%d %b %Y %H:%M} – {first_breach_end_time:%d %b %Y %H:%M}"
                if first_breach_start_time is not None and first_breach_end_time is not None else "Not projected"
            )),
            ("Total breach exposure", _format_duration(total_breach_minutes)),
            ("Assessment", status_reason),
        ]
        _optivolt_styled_table(pd.DataFrame(details, columns=["Measure", "Value"]))

    st.caption("Forecast-based decision support using application grid capacity thresholds; not live grid telemetry or automatic charging control.")

elif nav_selection == "📋 Reports":
    st.title("📋 Reports")
    st.caption(
        "Export a concise operational model report for the selected depot."
    )

    xgb_metrics = model_meta.get("metrics_xgb", {})

    def _friendly_period(period_text):
        try:
            start_text, end_text = [part.strip() for part in str(period_text).split(" to ", 1)]
            start_dt = pd.to_datetime(start_text)
            end_dt = pd.to_datetime(end_text)
            return f"{start_dt:%d %b %Y} – {end_dt:%d %b %Y}"
        except Exception:
            return str(period_text)

    training_period_raw = model_meta.get("train_period", "Not available")
    validation_period_raw = model_meta.get("validation_period", "Not available")
    test_period_raw = model_meta.get("test_period", "Not available")
    test_rows_value = int(model_meta.get("test_observations", len(y_test)))

    forecast_reference_time = pd.Timestamp(history_series.index.max()).strftime("%d %b %Y %H:%M")
    report_rows_display = [
        ("Depot Name", st.session_state["current_depot"]),
        ("Model", "LSTM"),
        ("Model Version", model_version),
        ("Model Health", model_health_status),
        ("Forecast Reference Time", forecast_reference_time),
        (
            "Grid Capacity Threshold",
            f"{float(st.session_state['grid_limit']):.2f} kW",
        ),
        ("Warning Threshold", f"{float(st.session_state['warn_threshold']):.2f} kW"),
        (
            "Forecast Horizon",
            f"{int(model_meta.get('forecast_horizon_hours', st.session_state['forecast_horizon']))} hours",
        ),
        ("Predicted Peak", f"{float(predicted_peak):.2f} kW"),
        ("Empirical 80% Range at Peak", f"{forecast_peak_lower:.2f}–{forecast_peak_upper:.2f} kW"),
        ("Breach Status", "Predicted" if len(breaches) else "No breach predicted"),
        ("Forecast Breach Duration", _format_duration(total_breach_minutes) if total_breach_minutes else "None"),
        ("Operational Recommendation", operational_recommendation),
        ("MAE", f"{xgb_metrics.get('mae', 'N/A')} kW"),
        ("RMSE", f"{xgb_metrics.get('rmse', 'N/A')} kW"),
        ("Breach Recall", xgb_metrics.get("recall", "N/A")),
        ("False Alarm Ratio", xgb_metrics.get("far", "N/A")),
        ("Training Period", _friendly_period(training_period_raw)),
        ("Validation Period", _friendly_period(validation_period_raw)),
        ("Held-out Test Period", _friendly_period(test_period_raw)),
        ("Test Rows", f"{test_rows_value:,}"),
        (
            "Synthetic Data Used",
            "No" if not bool(model_meta.get("synthetic_data_used", False)) else "Yes",
        ),
    ]

    report_df_display = pd.DataFrame(
        report_rows_display,
        columns=["Report Field", "Value"],
    )

    st.subheader("Operational Asset Report Preview")
    st.dataframe(
        report_df_display,
        use_container_width=True,
        hide_index=True,
        height=560,
    )

    # CSV version keeps Test Rows as a plain integer (7392, not "7,392")
    # while retaining the same reader-friendly report structure.
    report_rows_csv = [
        ("Depot Name", st.session_state["current_depot"]),
        ("Model", "LSTM"),
        ("Model Version", model_version),
        ("Model Health", model_health_status),
        ("Forecast Reference Time", forecast_reference_time),
        ("Grid Capacity Threshold", f"{float(st.session_state['grid_limit']):.2f} kW"),
        ("Warning Threshold", f"{float(st.session_state['warn_threshold']):.2f} kW"),
        (
            "Forecast Horizon",
            f"{int(model_meta.get('forecast_horizon_hours', st.session_state['forecast_horizon']))} hours",
        ),
        ("Predicted Peak", f"{float(predicted_peak):.2f} kW"),
        ("Empirical 80% Range at Peak", f"{forecast_peak_lower:.2f}-{forecast_peak_upper:.2f} kW"),
        ("Breach Status", "Predicted" if len(breaches) else "No breach predicted"),
        ("Forecast Breach Duration", _format_duration(total_breach_minutes) if total_breach_minutes else "None"),
        ("Operational Recommendation", operational_recommendation),
        ("MAE", f"{xgb_metrics.get('mae', 'N/A')} kW"),
        ("RMSE", f"{xgb_metrics.get('rmse', 'N/A')} kW"),
        ("Breach Recall", xgb_metrics.get("recall", "N/A")),
        ("False Alarm Ratio", xgb_metrics.get("far", "N/A")),
        ("Training Period", _friendly_period(training_period_raw)),
        ("Validation Period", _friendly_period(validation_period_raw)),
        ("Held-out Test Period", _friendly_period(test_period_raw)),
        ("Test Rows", test_rows_value),
        (
            "Synthetic Data Used",
            "No" if not bool(model_meta.get("synthetic_data_used", False)) else "Yes",
        ),
    ]

    report_df_csv = pd.DataFrame(
        report_rows_csv,
        columns=["Report Field", "Value"],
    )
    report_csv = report_df_csv.to_csv(index=False).encode("utf-8")

    pdf_bytes = _build_operational_pdf(
        report_rows_display,
        f"{st.session_state['current_depot']} Operational Model Report",
    )

    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            label="⬇️ Download Operational Model Report (CSV)",
            data=report_csv,
            file_name=f"{st.session_state['current_depot'].replace(' ', '_')}_Operational_Model_Report.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with d2:
        st.download_button(
            label="⬇️ Download Operational Model Report (PDF)",
            data=pdf_bytes,
            file_name=f"{st.session_state['current_depot'].replace(' ', '_')}_Operational_Model_Report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

    st.info(
        "Grid capacity is an application grid capacity and not a verified "
        "contracted grid connection limit."
    )

elif nav_selection == "📜 Archive History":
    st.title("📜 Archive History")
    st.caption(
        "Held-out test history for the selected depot. "
        "Residual = Actual Observed − Forecast."
    )

    history_table = pd.DataFrame({
        "Timestamp": y_test.index,
        "Forecast kW": xgb_predictions,
        "Actual Observed kW": y_test.values,
        "Residual (Actual - Predicted) kW": pipeline["errors"],
    })

    # Default to the most recent observations so the table does not open on a
    # long run of overnight zero-demand intervals.
    sort_order = st.selectbox(
        "Display order",
        ["Most recent first", "Oldest first"],
        index=0,
    )

    with st.container(border=True):
        st.markdown("#### 🔎 Archive filter")
        show_non_zero_only = st.checkbox(
            "Show observed-demand intervals only",
            value=True,
            help=(
                "When selected, the table shows only intervals where actual observed "
                "demand is greater than 0.01 kW. Untick it to show all held-out intervals, "
                "including zero-demand periods."
            ),
        )
        st.caption(
            "✓ Checked = observed-demand intervals only  |  "
            "Unchecked = all held-out intervals"
        )

    display_table = history_table.copy()

    if show_non_zero_only:
        # "Non-zero demand" should refer to observed demand, not merely a
        # non-zero model prediction. This keeps the filtered archive focused
        # on intervals where charging demand was actually present.
        display_table = display_table[
            display_table["Actual Observed kW"].abs() > 0.01
        ]

    ascending = sort_order == "Oldest first"
    display_table = display_table.sort_values("Timestamp", ascending=ascending)

    total_rows = len(history_table)
    shown_rows = len(display_table)

    c1, c2, c3 = st.columns(3)
    c1.metric("Held-out observations", f"{total_rows:,}")
    c2.metric("Observed-demand intervals", f"{shown_rows:,}")
    c3.metric(
        "Observed-demand share",
        f"{(shown_rows / total_rows * 100):.1f}%" if show_non_zero_only and total_rows else "100.0%",
    )

    st.dataframe(
        display_table,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Timestamp": st.column_config.DatetimeColumn(
                "Timestamp",
                format="DD MMM YYYY, HH:mm",
            ),
            "Forecast kW": st.column_config.NumberColumn(
                "Forecast kW",
                format="%.2f",
            ),
            "Actual Observed kW": st.column_config.NumberColumn(
                "Actual Observed kW",
                format="%.2f",
            ),
            "Residual (Actual - Predicted) kW": st.column_config.NumberColumn(
                "Residual (Actual - Predicted) kW",
                format="%.2f",
            ),
        },
        height=520,
    )

    st.caption(
        "Tip: untick **Show observed-demand intervals only** to inspect every held-out "
        "15-minute interval, including zero-demand periods."
    )

elif nav_selection == "⚙️ Settings / Admin":
    st.title("⚙️ Settings / Admin")
    st.caption(
        "Manage depot thresholds, forecast display, and upload settings. Advanced model details are available below."
    )

    if st.session_state.get("settings_flash_message"):
        st.success(st.session_state["settings_flash_message"])
        st.session_state["settings_flash_message"] = None

    st.markdown(
        f"""
        <div style="
            background:linear-gradient(135deg,#E8F3FF,#E8F8F4);
            border:1px solid #B7D6EC;
            border-radius:14px;
            padding:14px 16px;
            margin:8px 0 18px 0;">
            <div style="font-size:.72rem;font-weight:800;color:#37627F;
                        text-transform:uppercase;letter-spacing:.08em;margin-bottom:7px;">
                Currently Applied Settings
            </div>
            <div style="font-weight:750;color:#102A43;line-height:1.75;">
                Organisation: {st.session_state.get('org_name', 'Optivolt Solutions Limited')}<br>
                Forecast horizon: {int(st.session_state.get('forecast_horizon', 24))} hours ·
                Chart height: {int(st.session_state.get('preferred_chart_height', 450))} px ·
                Layout: {st.session_state.get('display_density', 'Compact')} ·
                Theme: {st.session_state.get('display_theme', 'Optivolt Blue / Teal')}<br>
                Minimum upload history: {int(st.session_state.get('min_upload_history_days', 28))} days ·
                Uploaded-depot retraining: {int(st.session_state.get('retrain_epochs', LSTM_EPOCHS))} epochs /
                batch {int(st.session_state.get('retrain_batch_size', LSTM_BATCH_SIZE))}
<br>
                Settings audit entries: {len(st.session_state.get('admin_change_log', []))}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Application Controls")

    # Organisation
    with st.expander("Organisation Settings", expanded=True):
        c1, c2 = st.columns(2)
        with c1:
            admin_org_name = st.text_input(
                "Organisation name",
                value=st.session_state.get("org_name", "Optivolt Solutions Limited"),
                key="admin_org_name",
            )
        with c2:
            admin_portal_title = st.text_input(
                "Portal title",
                value=st.session_state.get("portal_title", "Optivolt EV Depot Intelligence Portal"),
                key="admin_portal_title",
            )

        if st.button("Apply organisation settings", key="apply_org_settings"):
            new_org_name = admin_org_name.strip() or "Optivolt Solutions Limited"
            new_portal_title = admin_portal_title.strip() or "Optivolt EV Depot Intelligence Portal"

            _record_admin_changes(
                "Organisation Settings",
                [
                    ("Organisation name", st.session_state.get("org_name", "Optivolt Solutions Limited"), new_org_name),
                    ("Portal title", st.session_state.get("portal_title", "Optivolt EV Depot Intelligence Portal"), new_portal_title),
                ],
            )

            st.session_state["pending_admin_settings"] = {
                "org_name": new_org_name,
                "portal_title": new_portal_title,
            }
            st.session_state["settings_flash_message"] = "Organisation settings applied."
            st.rerun()

    # Depot / alert settings
    with st.expander("Depot & Alert Settings", expanded=True):
        d1, d2 = st.columns(2)
        with d1:
            admin_capacity = st.number_input(
                "Grid Capacity Threshold (kW)",
                min_value=0.1,
                value=float(st.session_state["grid_limit"]),
                step=0.5,
                key="admin_capacity_kw",
            )

        current_warning_pct = (
            int(round(
                100.0 * float(st.session_state["warn_threshold"])
                / float(st.session_state["grid_limit"])
            ))
            if float(st.session_state["grid_limit"]) > 0 else 80
        )
        current_warning_pct = min(max(current_warning_pct, 50), 95)

        with d2:
            admin_warning_percent = st.slider(
                "Warning threshold percentage",
                min_value=50,
                max_value=95,
                value=current_warning_pct,
                step=1,
                key="admin_warning_percent",
            )

        derived_warning = round(
            float(admin_capacity) * float(admin_warning_percent) / 100.0,
            1,
        )
        st.info(
            f"Derived warning threshold: {derived_warning:.1f} kW "
            f"({admin_warning_percent}% of the Grid Capacity Threshold)."
        )
        st.caption(
            f"Current active thresholds — Grid capacity: {float(st.session_state['grid_limit']):.1f} kW | "
            f"Warning: {float(st.session_state['warn_threshold']):.1f} kW"
        )

        threshold_change_pct = (
            abs(float(admin_capacity) - float(st.session_state["grid_limit"]))
            / float(st.session_state["grid_limit"]) * 100.0
            if float(st.session_state["grid_limit"]) > 0 else 0.0
        )
        large_threshold_change = threshold_change_pct >= 20.0

        if large_threshold_change:
            st.warning(
                f"This changes the Grid Capacity Threshold by {threshold_change_pct:.1f}%. "
                "Confirm the change before applying it."
            )
            confirm_large_threshold_change = st.checkbox(
                "I confirm this material threshold change",
                key="confirm_large_threshold_change",
            )
        else:
            confirm_large_threshold_change = True

        if st.button(
            "Apply depot & alert settings",
            key="apply_depot_alert_settings",
            disabled=not confirm_large_threshold_change,
        ):
            active_depot = st.session_state["current_depot"]
            new_capacity = float(admin_capacity)
            new_warning = float(derived_warning)

            old_capacity = float(st.session_state["grid_limit"])
            old_warning = float(st.session_state["warn_threshold"])

            _record_admin_changes(
                "Depot & Alert Settings",
                [
                    ("Grid Capacity Threshold (kW)", old_capacity, new_capacity),
                    ("Warning Threshold (kW)", old_warning, new_warning),
                    ("Warning Threshold (%)", round(100.0 * old_warning / old_capacity, 1) if old_capacity > 0 else "N/A", int(admin_warning_percent)),
                ],
            )

            st.session_state["grid_limit"] = new_capacity
            st.session_state["warn_threshold"] = new_warning

            # Persist built-in depot overrides for the full Streamlit session.
            # This prevents the sidebar rerun from restoring the original defaults.
            if active_depot in DEPOT_CAPACITY_KW:
                overrides = dict(st.session_state.get("depot_threshold_overrides", {}))
                overrides[active_depot] = {
                    "capacity_kw": new_capacity,
                    "warning_kw": new_warning,
                    "warning_percent": int(admin_warning_percent),
                }
                st.session_state["depot_threshold_overrides"] = overrides

            # Uploaded depots keep their active threshold values in session state.
            elif active_depot in st.session_state.get("uploaded_depots_registry", {}):
                registry = dict(st.session_state.get("uploaded_depots_registry", {}))
                if active_depot in registry:
                    registry[active_depot] = dict(registry[active_depot])
                    registry[active_depot]["capacity_kw"] = new_capacity
                    registry[active_depot]["warning_kw"] = new_warning
                    st.session_state["uploaded_depots_registry"] = registry

            execute_production_ml_pipeline.clear()
            st.session_state["settings_flash_message"] = (
                f"{active_depot} thresholds applied: "
                f"{new_capacity:.1f} kW grid capacity / {new_warning:.1f} kW warning."
            )
            # Clear stale widget values on the next rerun.
            st.session_state["pending_admin_settings"] = {}
            st.rerun()

    # Forecast / display settings
    with st.expander("Forecast & Display Settings", expanded=True):
        fd1, fd2 = st.columns(2)
        horizon_choices = [2, 4, 6, 12, 24, 48, 72, 168, 336, 720]
        current_horizon = int(st.session_state.get("forecast_horizon", 24))
        if current_horizon not in horizon_choices:
            current_horizon = 24

        with fd1:
            admin_horizon = st.selectbox(
                "Default forecast horizon",
                horizon_choices,
                index=horizon_choices.index(current_horizon),
                format_func=lambda h: f"{h // 24} days" if h >= 168 else f"{h} hours",
                key="admin_default_horizon",
            )
            admin_density = st.selectbox(
                "Layout density",
                ["Compact", "Standard"],
                index=["Compact", "Standard"].index(
                    st.session_state.get("display_density", "Compact")
                    if st.session_state.get("display_density", "Compact") in ["Compact", "Standard"]
                    else "Compact"
                ),
                key="admin_display_density",
            )

        with fd2:
            chart_choices = [320, 380, 450, 520, 600]
            current_height = int(st.session_state.get("preferred_chart_height", 450))
            if current_height not in chart_choices:
                current_height = 450
            admin_chart_height = st.selectbox(
                "Chart height",
                chart_choices,
                index=chart_choices.index(current_height),
                format_func=lambda h: f"{h} px",
                key="admin_chart_height",
            )
            theme_choices = ["Optivolt Blue / Teal", "High Contrast Navy"]
            current_theme = st.session_state.get("display_theme", "Optivolt Blue / Teal")
            if current_theme not in theme_choices:
                current_theme = "Optivolt Blue / Teal"
            admin_theme = st.selectbox(
                "Theme",
                theme_choices,
                index=theme_choices.index(current_theme),
                key="admin_display_theme",
            )

        if st.button("Apply forecast & display settings", key="apply_forecast_display"):
            _record_admin_changes(
                "Forecast & Display Settings",
                [
                    ("Forecast horizon (hours)", st.session_state.get("forecast_horizon", 24), int(admin_horizon)),
                    ("Chart height (px)", st.session_state.get("preferred_chart_height", 450), int(admin_chart_height)),
                    ("Layout density", st.session_state.get("display_density", "Compact"), admin_density),
                    ("Theme", st.session_state.get("display_theme", "Optivolt Blue / Teal"), admin_theme),
                ],
            )

            st.session_state["pending_admin_settings"] = {
                "forecast_horizon": int(admin_horizon),
                "preferred_chart_height": int(admin_chart_height),
                "display_density": admin_density,
                "display_theme": admin_theme,
            }
            st.session_state["settings_flash_message"] = (
                f"Forecast/display settings applied: {int(admin_horizon)}h horizon, "
                f"{int(admin_chart_height)}px charts, {admin_density.lower()} layout."
            )
            execute_production_ml_pipeline.clear()
            st.rerun()

    # Upload validation settings
    with st.expander("Data Validation Settings — applies to new uploads"):
        min_days = st.number_input(
            "Minimum upload history (days)",
            min_value=14,
            max_value=90,
            value=int(st.session_state.get("min_upload_history_days", 28)),
            step=1,
            key="admin_min_upload_days",
            help="Applies to new uploaded depot datasets.",
        )
        st.caption(
            "Sampling remains fixed at 15 minutes because the deployed LSTM was designed for a 96-step, 24-hour input sequence."
        )
        if st.button("Apply data validation settings", key="apply_data_validation"):
            _record_admin_changes(
                "Data Validation Settings",
                [
                    ("Minimum upload history (days)", st.session_state.get("min_upload_history_days", 28), int(min_days)),
                ],
            )

            st.session_state["pending_admin_settings"] = {
                "min_upload_history_days": int(min_days),
            }
            st.session_state["settings_flash_message"] = (
                f"Minimum upload history changed to {int(min_days)} days."
            )
            st.rerun()

    # Uploaded-depot retraining defaults
    with st.expander("Uploaded-Depot Retraining Defaults — applies to next retraining"):
        st.warning(
            "These controls apply only to future retraining of uploaded depots. "
            "They do not alter the pre-trained built-in depot models."
        )
        rt1, rt2 = st.columns(2)
        with rt1:
            retrain_epochs = st.number_input(
                "Maximum epochs",
                min_value=5,
                max_value=100,
                value=int(st.session_state.get("retrain_epochs", LSTM_EPOCHS)),
                step=5,
                key="admin_retrain_epochs",
            )
            retrain_batch = st.selectbox(
                "Batch size",
                [32, 64, 128, 256, 512],
                index=[32, 64, 128, 256, 512].index(
                    int(st.session_state.get("retrain_batch_size", LSTM_BATCH_SIZE))
                    if int(st.session_state.get("retrain_batch_size", LSTM_BATCH_SIZE)) in [32,64,128,256,512]
                    else 256
                ),
                key="admin_retrain_batch",
            )
            retrain_patience = st.number_input(
                "Early stopping patience",
                min_value=2,
                max_value=15,
                value=int(st.session_state.get("retrain_patience", 5)),
                step=1,
                key="admin_retrain_patience",
            )
        with rt2:
            retrain_lr = st.selectbox(
                "Learning rate",
                [0.0001, 0.0005, 0.001, 0.002, 0.005],
                index=[0.0001,0.0005,0.001,0.002,0.005].index(
                    float(st.session_state.get("retrain_learning_rate", 0.001))
                    if float(st.session_state.get("retrain_learning_rate", 0.001)) in [0.0001,0.0005,0.001,0.002,0.005]
                    else 0.001
                ),
                key="admin_retrain_lr",
            )
            retrain_delta = st.selectbox(
                "Early stopping minimum delta",
                [1e-6, 1e-5, 1e-4, 1e-3],
                index=[1e-6,1e-5,1e-4,1e-3].index(
                    float(st.session_state.get("retrain_min_delta", 1e-5))
                    if float(st.session_state.get("retrain_min_delta", 1e-5)) in [1e-6,1e-5,1e-4,1e-3]
                    else 1e-5
                ),
                format_func=lambda v: f"{v:.0e}",
                key="admin_retrain_delta",
            )

        if st.button("Apply retraining defaults", key="apply_retrain_defaults"):
            _record_admin_changes(
                "Uploaded-Depot Retraining Defaults",
                [
                    ("Maximum epochs", st.session_state.get("retrain_epochs", LSTM_EPOCHS), int(retrain_epochs)),
                    ("Batch size", st.session_state.get("retrain_batch_size", LSTM_BATCH_SIZE), int(retrain_batch)),
                    ("Early stopping patience", st.session_state.get("retrain_patience", 5), int(retrain_patience)),
                    ("Learning rate", st.session_state.get("retrain_learning_rate", 0.001), float(retrain_lr)),
                    ("Early stopping minimum delta", st.session_state.get("retrain_min_delta", 1e-5), float(retrain_delta)),
                ],
            )

            st.session_state["pending_admin_settings"] = {
                "retrain_epochs": int(retrain_epochs),
                "retrain_batch_size": int(retrain_batch),
                "retrain_patience": int(retrain_patience),
                "retrain_learning_rate": float(retrain_lr),
                "retrain_min_delta": float(retrain_delta),
            }
            st.session_state["settings_flash_message"] = (
                "Uploaded-depot retraining defaults applied. "
                "They will be used for the next uploaded-depot retraining run."
            )
            st.rerun()

    st.markdown("---")
    st.subheader("Model and Administration Details")
    with st.expander("Model training summary and performance details"):

        training_summary_rows = [
            ("Active depot", st.session_state["current_depot"]),
            ("Active model", model_meta.get("model_type", "LSTM Depot Demand Forecast Model")),
            ("Model version", model_version),
            ("Training / model date", model_meta.get("training_date", "Not available")),
            ("Data source", model_meta.get("dataset_source", "Not available")),
            ("Split strategy", model_meta.get("split_strategy", "Not available")),
            ("Training period", model_meta.get("train_period", "Not available")),
            ("Validation period", model_meta.get("validation_period", "Not available")),
            ("Held-out test period", model_meta.get("test_period", "Not available")),
            ("Held-out observations", model_meta.get("test_observations", "Not available")),
            ("Sampling interval", model_meta.get("sampling_interval", "15 minutes")),
            ("Target variable", model_meta.get("target_variable", "Demand_kW")),
            ("Lookback", f"{LSTM_LOOKBACK} intervals / 24 hours"),
            ("Forecast horizon", f"{int(st.session_state['forecast_horizon'])} hours"),
            ("Uploaded retraining maximum epochs", str(st.session_state.get("retrain_epochs", LSTM_EPOCHS))),
            ("Uploaded retraining batch size", str(st.session_state.get("retrain_batch_size", LSTM_BATCH_SIZE))),
            ("Uploaded retraining patience", str(st.session_state.get("retrain_patience", 5))),
            ("Uploaded retraining minimum delta", f"{float(st.session_state.get('retrain_min_delta', 1e-5)):.0e}"),
            ("Uploaded retraining learning rate", str(st.session_state.get("retrain_learning_rate", 0.001))),
            ("Held-out MAE", f"{model_meta.get('metrics_xgb', {}).get('mae', 'N/A')} kW"),
            ("Held-out RMSE", f"{model_meta.get('metrics_xgb', {}).get('rmse', 'N/A')} kW"),
            ("Breach recall", model_meta.get("metrics_xgb", {}).get("recall", "N/A")),
            ("False alarm ratio", model_meta.get("metrics_xgb", {}).get("far", "N/A")),
        ]
        _optivolt_styled_table(pd.DataFrame(training_summary_rows, columns=["Pipeline Item", "Value"]))

    with st.expander("Full pipeline metadata (JSON)"):
        st.json(model_meta)

    st.subheader("Read-Only Model Architecture")
    with st.expander("View model architecture and training defaults"):
        architecture_rows = [
            ("Input sequence", "96 × 1"),
            ("LSTM layer", "48 units, tanh / sigmoid"),
            ("Dense layer", "24 units, ReLU"),
            ("Output layer", "1 unit"),
            ("Default optimizer", "Adam"),
            ("Default learning rate", "0.001"),
            ("Default loss", "Mean squared error"),
            ("Default maximum epochs", str(LSTM_EPOCHS)),
            ("Default batch size", str(LSTM_BATCH_SIZE)),
            ("Shuffle", "False"),
            ("Random seed", str(MODEL_SEED)),
        ]
        _optivolt_styled_table(pd.DataFrame(architecture_rows, columns=["Architecture Item", "Value"]))
        st.caption(
            "The deployed built-in model architecture is intentionally read-only. "
            "Editable retraining defaults above affect only future uploaded-depot retraining."
        )

    st.markdown("---")
    st.subheader("Model Management")
    mm1, mm2 = st.columns(2)
    with mm1:
        if st.button("Clear forecast cache", use_container_width=True, key="clear_forecast_cache"):
            execute_production_ml_pipeline.clear()
            st.toast("Forecast cache cleared.")
    with mm2:
        if st.button("Reload model resources", use_container_width=True, key="reload_model_resources"):
            execute_production_ml_pipeline.clear()
            st.session_state["active_uploaded_pipeline"] = None
            st.session_state["active_uploaded_pipeline_depot"] = None
            st.toast("Model resources will reload on the next request.")

    st.markdown("---")
    st.subheader("Export Configuration")

    admin_report_rows = [
        ("Organisation", st.session_state.get("org_name", "Optivolt Solutions Limited")),
        ("Portal title", st.session_state.get("portal_title", "Optivolt EV Depot Intelligence Portal")),
        ("Active depot", st.session_state["current_depot"]),
        ("Model", "LSTM Depot Demand Forecast Model"),
        ("Model version", model_version),
        ("Forecast horizon", f"{int(st.session_state['forecast_horizon'])} hours"),
        ("Grid Capacity Threshold", f"{float(st.session_state['grid_limit']):.1f} kW"),
        ("Warning Threshold", f"{float(st.session_state['warn_threshold']):.1f} kW"),
        ("Model health", model_health_status),
        ("Training period", model_meta.get("train_period", "Not available")),
        ("Validation period", model_meta.get("validation_period", "Not available")),
        ("Held-out test period", model_meta.get("test_period", "Not available")),
        ("Lookback", f"{LSTM_LOOKBACK} intervals / 24 hours"),
        ("Uploaded retraining maximum epochs", st.session_state.get("retrain_epochs", LSTM_EPOCHS)),
        ("Uploaded retraining batch size", st.session_state.get("retrain_batch_size", LSTM_BATCH_SIZE)),
        ("Uploaded retraining patience", st.session_state.get("retrain_patience", 5)),
        ("Uploaded retraining minimum delta", st.session_state.get("retrain_min_delta", 1e-5)),
        ("Uploaded retraining learning rate", st.session_state.get("retrain_learning_rate", 0.001)),
        ("Python", platform.python_version()),
        ("Streamlit", st.__version__),
        ("TensorFlow", tf.__version__),
        ("Data status", "Historical project dataset; not live telemetry"),
    ]
    admin_report_df = pd.DataFrame(admin_report_rows, columns=["Configuration Item", "Value"])

    ar1, ar2 = st.columns(2)
    with ar1:
        st.download_button(
            "Download Admin Configuration (CSV)",
            data=admin_report_df.to_csv(index=False).encode("utf-8"),
            file_name="Optivolt_Admin_Model_Configuration.csv",
            mime="text/csv",
            use_container_width=True,
            key="download_admin_config_csv",
        )

    with ar2:
        admin_pdf_buffer = BytesIO()
        admin_doc = SimpleDocTemplate(
            admin_pdf_buffer,
            pagesize=A4,
            rightMargin=14 * mm,
            leftMargin=14 * mm,
            topMargin=14 * mm,
            bottomMargin=14 * mm,
        )
        admin_styles = getSampleStyleSheet()
        admin_story = [
            Paragraph("Optivolt Admin & Model Configuration Report", admin_styles["Title"]),
            Spacer(1, 8),
            Paragraph(
                "Configuration and traceability snapshot for the historical project dataset.",
                admin_styles["BodyText"],
            ),
            Spacer(1, 10),
        ]
        admin_table_data = [["Configuration Item", "Value"]] + [
            [str(r["Configuration Item"]), str(r["Value"])]
            for _, r in admin_report_df.iterrows()
        ]
        admin_table = Table(admin_table_data, colWidths=[62 * mm, 105 * mm], repeatRows=1)
        admin_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E4F7A")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#C8D6E5")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F8FD")]),
                ]
            )
        )
        admin_story.append(admin_table)
        admin_doc.build(admin_story)
        admin_pdf_bytes = admin_pdf_buffer.getvalue()

        st.download_button(
            "Download Admin Configuration (PDF)",
            data=admin_pdf_bytes,
            file_name="Optivolt_Admin_Model_Configuration.pdf",
            mime="application/pdf",
            use_container_width=True,
            key="download_admin_config_pdf",
        )

    st.markdown("---")
    st.subheader("Settings Audit Trail")
    st.caption(
        "Session-only record of changes made through Settings / Admin."
    )

    admin_log = st.session_state.get("admin_change_log", [])
    if admin_log:
        audit_df = pd.DataFrame(admin_log).iloc[::-1].reset_index(drop=True)
        _optivolt_styled_table(audit_df)

        audit_csv = pd.DataFrame(admin_log).to_csv(index=False).encode("utf-8")
        audit_c1, audit_c2 = st.columns([2, 1])

        with audit_c1:
            st.download_button(
                "Download settings audit log",
                data=audit_csv,
                file_name="Optivolt_Settings_Audit_Log.csv",
                mime="text/csv",
                use_container_width=True,
                key="download_admin_audit_log",
            )

        with audit_c2:
            confirm_clear_audit = st.checkbox(
                "Confirm clear",
                key="confirm_clear_admin_audit",
            )

            if st.button(
                "Clear audit log",
                use_container_width=True,
                disabled=not confirm_clear_audit,
                key="clear_admin_audit_log",
            ):
                st.session_state["admin_change_log"] = []
                st.session_state["settings_flash_message"] = "Settings audit log cleared."
                st.rerun()
    else:
        st.info(
            "No Settings / Admin changes have been recorded in this session yet."
        )

    st.markdown("---")
    st.subheader("System Information")
    system_rows = [
        ("Application", st.session_state.get("portal_title", "Optivolt EV Depot Intelligence Portal")),
        ("Application version", "1.1"),
        ("Python", platform.python_version()),
        ("Streamlit", st.__version__),
        ("TensorFlow", tf.__version__),
        ("Pandas", pd.__version__),
        ("NumPy", np.__version__),
        ("Runtime platform", platform.system()),
    ]
    _optivolt_styled_table(pd.DataFrame(system_rows, columns=["System Item", "Value"]))

    st.markdown("---")
    st.subheader("Audit / Traceability")
    uploaded_registry = st.session_state.get("uploaded_depots_registry", {})
    audit_rows = [
        ("Active depot", st.session_state["current_depot"]),
        ("Active model version", model_version),
        ("Model health", model_health_status),
        ("Forecast horizon", f"{int(st.session_state['forecast_horizon'])} hours"),
        ("Latest observed timestamp", history_series.index.max().strftime("%d %b %Y %H:%M")),
        ("Last uploaded depot", st.session_state.get("uploaded_depot_name") or "None"),
        ("Uploaded depot records", str(len(uploaded_registry))),
        ("Data status", "Historical project dataset; not live telemetry"),
    ]
    _optivolt_styled_table(pd.DataFrame(audit_rows, columns=["Audit Item", "Value"]))

    st.markdown("---")
    st.subheader("Reset Controls")
    st.warning(
        "Reset controls affect the current application session. "
        "Built-in source data and model files are not deleted."
    )
    reset_confirm = st.checkbox(
        "I understand that reset actions restore administrative defaults for this session.",
        key="confirm_admin_reset_actions",
    )

    r1, r2 = st.columns(2)
    with r1:
        if st.button(
            "Reset editable settings",
            use_container_width=True,
            key="reset_editable_settings",
            disabled=not reset_confirm,
        ):
            _record_admin_changes(
                "Reset Controls",
                [
                    ("Organisation name", st.session_state.get("org_name", "Optivolt Solutions Limited"), "Optivolt Solutions Limited"),
                    ("Portal title", st.session_state.get("portal_title", "Optivolt EV Depot Intelligence Portal"), "Optivolt EV Depot Intelligence Portal"),
                    ("Forecast horizon (hours)", st.session_state.get("forecast_horizon", 24), 24),
                    ("Chart height (px)", st.session_state.get("preferred_chart_height", 450), 450),
                    ("Layout density", st.session_state.get("display_density", "Compact"), "Compact"),
                    ("Theme", st.session_state.get("display_theme", "Optivolt Blue / Teal"), "Optivolt Blue / Teal"),
                    ("Minimum upload history (days)", st.session_state.get("min_upload_history_days", 28), 28),
                    ("Maximum epochs", st.session_state.get("retrain_epochs", LSTM_EPOCHS), LSTM_EPOCHS),
                    ("Batch size", st.session_state.get("retrain_batch_size", LSTM_BATCH_SIZE), LSTM_BATCH_SIZE),
                    ("Early stopping patience", st.session_state.get("retrain_patience", 5), 5),
                    ("Early stopping minimum delta", st.session_state.get("retrain_min_delta", 1e-5), 1e-5),
                    ("Learning rate", st.session_state.get("retrain_learning_rate", 0.001), 0.001),
                ],
            )

            st.session_state["depot_threshold_overrides"] = {}
            st.session_state["pending_admin_settings"] = {
                "org_name": "Optivolt Solutions Limited",
                "portal_title": "Optivolt EV Depot Intelligence Portal",
                "forecast_horizon": 24,
                "preferred_chart_height": 450,
                "display_density": "Compact",
                "display_theme": "Optivolt Blue / Teal",
                "min_upload_history_days": 28,
                "retrain_epochs": LSTM_EPOCHS,
                "retrain_batch_size": LSTM_BATCH_SIZE,
                "retrain_patience": 5,
                "retrain_min_delta": 1e-5,
                "retrain_learning_rate": 0.001,
            }
            st.session_state["settings_flash_message"] = "Editable settings reset to defaults."
            execute_production_ml_pipeline.clear()
            st.rerun()

    with r2:
        if st.button(
            "Reset session to Bexleyheath",
            use_container_width=True,
            key="reset_session_default",
            disabled=not reset_confirm,
        ):
            st.session_state["current_depot"] = "Bexleyheath"
            st.session_state["grid_limit"] = DEPOT_CAPACITY_KW["Bexleyheath"]
            st.session_state["warn_threshold"] = round(WARNING_ALPHA * DEPOT_CAPACITY_KW["Bexleyheath"], 1)
            st.session_state["forecast_horizon"] = 24
            st.session_state["pending_admin_settings"] = {
                "forecast_horizon": 24,
            }
            st.session_state["uploaded_df"] = None
            st.session_state["uploaded_depot_name"] = None
            st.session_state["uploaded_capacity_kw"] = None
            st.session_state["active_uploaded_pipeline"] = None
            st.session_state["active_uploaded_pipeline_depot"] = None
            st.session_state["depot_threshold_overrides"] = {}
            execute_production_ml_pipeline.clear()
            st.toast("Session reset to Bexleyheath.")
            st.rerun()

st.markdown(f"<div class='commercial-footer'>🛡️ Security Status: Checked | Core Architecture: {model_meta['model_type']} | Horizon: {st.session_state['forecast_horizon']}H</div>", unsafe_allow_html=True)

