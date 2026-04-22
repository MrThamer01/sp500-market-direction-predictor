import datetime
import logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import seaborn as sns
import streamlit as st

import config
from src.data_loader import fetch_sp500_data
from src.feature_engineer import engineer_features, get_feature_columns
from src.feature_fusion import merge_market_and_knowledge_features
from src.knowledge_diagnostics import (
    build_knowledge_coverage_diagnostics,
    build_news_dataset_profile,
    build_knowledge_importance_diagnostics,
    get_most_likely_no_impact_reason,
)
from src.knowledge_extractor import extract_knowledge_features
from src.model import (
    evaluate_model,
    find_optimal_threshold,
    get_feature_importance,
    predict_next_day,
    prepare_data,
    train_model,
)
from src.news_loader import load_news_data
from src.utils import format_date, save_model, setup_logging
from src.v1_v2_comparison import build_v1_v2_feature_sets, run_v1_v2_comparison

setup_logging()
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="S&P 500 Predictor",
    page_icon="📈",
    layout="wide",
)

# ────────────────────────────────────────────────────────────────
# Helper: run the full pipeline (fetch → features → train → save)
# ────────────────────────────────────────────────────────────────

@st.cache_data(ttl=3600, show_spinner="Fetching market data …")
def load_data(news_data_path: str):
    raw = fetch_sp500_data(config.TICKER, config.START_DATE, config.END_DATE)
    market_features_df = engineer_features(raw)

    if config.USE_KNOWLEDGE_FEATURES:
        news_df = load_news_data(news_data_path)
        knowledge_df = extract_knowledge_features(news_df)
        df = merge_market_and_knowledge_features(market_features_df, knowledge_df)
    else:
        df = market_features_df

    return raw, df


# ────────────────────────────────────────────────────────────────
# Sidebar
# ────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("Controls")

    retrain = st.button("Retrain Model", type="primary", use_container_width=True)
    news_dataset_label = st.selectbox(
        "Knowledge signal dataset",
        options=list(config.NEWS_DATA_PATH_OPTIONS.keys()),
        index=0,
        help="Choose the local financial-headline dataset used for knowledge signals.",
    )
    selected_news_data_path = config.NEWS_DATA_PATH_OPTIONS[news_dataset_label]

    st.markdown("---")
    st.subheader("Historical Chart Range")
    chart_months = st.slider("Months of history", min_value=1, max_value=36, value=6)

    st.markdown("---")
    st.subheader("Model Info")


# ────────────────────────────────────────────────────────────────
# Main pipeline execution
# ────────────────────────────────────────────────────────────────

if retrain:
    st.cache_data.clear()

with st.spinner("Loading data and training model …"):
    raw, df = load_data(selected_news_data_path)
    X_train, X_test, y_train, y_test, features = prepare_data(df)
    model = train_model(X_train, y_train)
    metrics = evaluate_model(model, X_test, y_test)
    fi = get_feature_importance(model, features, X_test, y_test)
    optimal_threshold = find_optimal_threshold(model, X_test, y_test)
    comparison_df = None
    comparison_error = None
    diagnostics = None
    diagnostics_error = None
    likely_reason = None
    try:
        v1_df, v2_df = build_v1_v2_feature_sets(raw, news_data_path=selected_news_data_path)
        comparison_df = run_v1_v2_comparison(v1_df, v2_df)
        news_df_diag = load_news_data(selected_news_data_path)
        knowledge_df_diag = extract_knowledge_features(news_df_diag)
        diagnostics = build_knowledge_coverage_diagnostics(
            market_df=v1_df,
            merged_v2_df=v2_df,
            knowledge_daily_df=knowledge_df_diag,
        )
        diagnostics["dataset_profile"] = build_news_dataset_profile(news_df_diag, v1_df)
        knowledge_ranks_df = build_knowledge_importance_diagnostics(v2_df)
        diagnostics["knowledge_ranks"] = knowledge_ranks_df
        likely_reason = get_most_likely_no_impact_reason(
            diagnostics["coverage_stats"], knowledge_ranks_df
        )
    except Exception as exc:
        logger.warning("Internal validation comparison unavailable: %s", exc)
        comparison_error = str(exc)
        diagnostics_error = str(exc)
    save_model(model)

if retrain:
    st.success("Model retrained successfully!")

# Sidebar model details
with st.sidebar:
    n_trees = model.n_iter_
    st.metric("Trees used", n_trees)
    current_mode = (
        f"Integrated (Market + Knowledge, {config.KNOWLEDGE_MODE})"
        if config.USE_KNOWLEDGE_FEATURES
        else "Integrated (Market-only configuration)"
    )
    st.metric("System Mode", current_mode)
    st.caption(f"News path: `{selected_news_data_path}`")
    st.metric("Training period", f"{df['Date'].iloc[0].date()} → {df['Date'].iloc[-1].date()}")
    st.metric("Data points", f"{len(df):,}")

# ────────────────────────────────────────────────────────────────
# Section 1 — Header & Prediction
# ────────────────────────────────────────────────────────────────

st.title("Integrated AI-Assisted S&P 500 Prediction System")
st.caption(
    "This system combines historical market signals and structured knowledge from "
    "financial headlines to predict next-day S&P 500 direction."
)

latest_features = df[features].iloc[[-1]]
prediction = predict_next_day(model, latest_features, threshold=optimal_threshold)
last_date = df["Date"].iloc[-1]

direction = prediction["direction"]
confidence = prediction["confidence"]
color = "#00c853" if direction == "UP" else "#ff1744"
arrow = "▲" if direction == "UP" else "▼"

col_pred, col_info = st.columns([2, 1])
with col_pred:
    st.markdown(
        f"""
        <div style="
            background: linear-gradient(135deg, {color}22, {color}44);
            border-left: 6px solid {color};
            border-radius: 12px;
            padding: 30px 40px;
            margin-bottom: 10px;
        ">
            <h2 style="margin:0; color:{color};">
                Next Trading Day: {direction} {arrow}
            </h2>
            <h1 style="margin:0; font-size:3rem; color:{color};">
                {confidence:.1%} confidence
            </h1>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col_info:
    st.metric("Last Close", f"${df['Close'].iloc[-1]:,.2f}")
    st.metric("Last Date", format_date(last_date))
    st.metric("Model Accuracy", f"{metrics['accuracy']:.1%}")

# ────────────────────────────────────────────────────────────────
# Section 2 — Recent Market Data
# ────────────────────────────────────────────────────────────────

st.markdown("---")
st.header("Recent Market Data")

cutoff = last_date - pd.DateOffset(months=chart_months)
chart_df = df[df["Date"] >= cutoff]

fig = go.Figure()
sma_med_col = f"SMA_{config.MEDIUM_WINDOW}"
sma_long_col = f"SMA_{config.LONG_WINDOW}"

fig.add_trace(go.Scatter(x=chart_df["Date"], y=chart_df["Close"], name="Close", line=dict(color="#1976d2", width=2)))
fig.add_trace(go.Scatter(x=chart_df["Date"], y=chart_df[sma_med_col], name=sma_med_col, line=dict(color="#ff9800", width=1, dash="dash")))
fig.add_trace(go.Scatter(x=chart_df["Date"], y=chart_df[sma_long_col], name=sma_long_col, line=dict(color="#9c27b0", width=1, dash="dot")))
fig.update_layout(
    title=f"S&P 500 — Last {chart_months} Months",
    yaxis_title="Price",
    xaxis_title="Date",
    template="plotly_white",
    height=450,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
st.plotly_chart(fig, use_container_width=True)

st.subheader("Last 10 Trading Days")
rsi_col = f"RSI_{config.RSI_WINDOW}"
recent = df.tail(10)[["Date", "Close", "Daily_Return", rsi_col, "MACD", "Volume_Ratio"]].copy()
recent["Date"] = recent["Date"].dt.strftime("%Y-%m-%d")
recent["Close"] = recent["Close"].map("${:,.2f}".format)
recent["Daily_Return"] = recent["Daily_Return"].map("{:.2%}".format)
recent[rsi_col] = recent[rsi_col].map("{:.1f}".format)
recent["MACD"] = recent["MACD"].map("{:.2f}".format)
recent["Volume_Ratio"] = recent["Volume_Ratio"].map("{:.2f}".format)
st.dataframe(recent, use_container_width=True, hide_index=True)

# ────────────────────────────────────────────────────────────────
# Section 3 — Model Performance
# ────────────────────────────────────────────────────────────────

st.markdown("---")
st.header("Model Performance")

col_m1, col_m2, col_m3, col_m4 = st.columns(4)
col_m1.metric("Accuracy", f"{metrics['accuracy']:.2%}")
col_m2.metric("Precision", f"{metrics['precision']:.2%}")
col_m3.metric("Recall", f"{metrics['recall']:.2%}")
col_m4.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")

col_cm, col_roc = st.columns(2)

with col_cm:
    st.subheader("Confusion Matrix")
    fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        metrics["confusion_matrix"],
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Down", "Up"],
        yticklabels=["Down", "Up"],
        ax=ax_cm,
    )
    ax_cm.set_xlabel("Predicted")
    ax_cm.set_ylabel("Actual")
    st.pyplot(fig_cm)
    plt.close(fig_cm)

with col_roc:
    st.subheader("ROC Curve")
    fig_roc, ax_roc = plt.subplots(figsize=(5, 4))
    ax_roc.plot(metrics["fpr"], metrics["tpr"], color="#1976d2", lw=2, label=f"AUC = {metrics['roc_auc']:.4f}")
    ax_roc.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.legend(loc="lower right")
    ax_roc.set_xlim([0, 1])
    ax_roc.set_ylim([0, 1.05])
    st.pyplot(fig_roc)
    plt.close(fig_roc)

st.subheader("Classification Report")
report = metrics["classification_report"]
report_df = pd.DataFrame({
    "Class": ["Down", "Up"],
    "Precision": [f"{report['Down']['precision']:.4f}", f"{report['Up']['precision']:.4f}"],
    "Recall": [f"{report['Down']['recall']:.4f}", f"{report['Up']['recall']:.4f}"],
    "F1-Score": [f"{report['Down']['f1-score']:.4f}", f"{report['Up']['f1-score']:.4f}"],
    "Support": [int(report["Down"]["support"]), int(report["Up"]["support"])],
})
st.dataframe(report_df, use_container_width=True, hide_index=True)

# ────────────────────────────────────────────────────────────────
# ────────────────────────────────────────────────────────────────
# Section 4 — Feature Analysis
# ────────────────────────────────────────────────────────────────

st.markdown("---")
st.header("Feature Analysis")

top_fi = fi.head(15)
fig_fi = go.Figure(
    go.Bar(
        x=top_fi["Importance"],
        y=top_fi["Feature"],
        orientation="h",
        marker_color="#1976d2",
    )
)
fig_fi.update_layout(
    title="Top 15 Feature Importances (Permutation)",
    xaxis_title="Mean Importance",
    yaxis=dict(autorange="reversed"),
    template="plotly_white",
    height=500,
)
st.plotly_chart(fig_fi, use_container_width=True)

FEATURE_DESCRIPTIONS = {
    "SMA_5": "5-day simple moving average — short-term trend",
    "SMA_20": "20-day simple moving average — medium-term trend",
    "SMA_50": "50-day simple moving average — long-term trend",
    "EMA_12": "12-day exponential moving average",
    "EMA_26": "26-day exponential moving average",
    "MACD": "Moving Average Convergence Divergence — trend momentum",
    "MACD_Signal": "MACD signal line — triggers buy/sell signals",
    "MACD_Histogram": "MACD minus signal — momentum strength",
    "SMA_5_vs_SMA_20": "Short MA above long MA crossover signal",
    "RSI_14": "Relative Strength Index — overbought/oversold (>70 / <30)",
    "ROC_5": "5-day rate of change — short-term momentum",
    "ROC_20": "20-day rate of change — medium-term momentum",
    "Daily_Return": "Previous day's percentage return",
    "Return_5d": "Cumulative 5-day return",
    "Return_20d": "Cumulative 20-day return",
    "Bollinger_Upper": "Upper Bollinger Band — resistance level",
    "Bollinger_Lower": "Lower Bollinger Band — support level",
    "Bollinger_Width": "Bollinger Band width — volatility measure",
    "ATR_14": "Average True Range — 14-day volatility",
    "Volatility_20d": "20-day rolling standard deviation of returns",
    "Volume_SMA_20": "20-day average trading volume",
    "Volume_Ratio": "Today's volume / 20-day average — volume spike detector",
    "Day_of_Week": "Day of week (0=Mon … 4=Fri)",
    "Month": "Calendar month (1–12)",
    "Is_Month_End": "Last trading day of the month",
    "Is_Quarter_End": "Last trading day of the quarter",
}

st.subheader("Feature Descriptions")
for _, row in top_fi.iterrows():
    desc = FEATURE_DESCRIPTIONS.get(row["Feature"], "")
    if desc:
        st.markdown(f"**{row['Feature']}** — {desc}")

# ────────────────────────────────────────────────────────────────
# Section 5 — Internal Validation (Optional)
# ────────────────────────────────────────────────────────────────
st.markdown("---")
with st.expander("Internal Validation (Optional)", expanded=False):
    st.caption(
        "Optional evidence view for controlled internal validation and knowledge-coverage diagnostics."
    )

    st.subheader("Internal Comparison Summary")
    if comparison_df is not None:
        comparison_display = comparison_df.copy()
        comparison_display["model_version"] = comparison_display["model_version"].replace(
            {
                "V1": "Market-only reference",
                "V2": "Integrated market + knowledge",
                "Delta (V2-V1)": "Delta (Integrated - Reference)",
            }
        )
        for metric_col in ["accuracy", "precision", "recall", "f1"]:
            comparison_display[metric_col] = comparison_display[metric_col].map("{:.2%}".format)
        comparison_display["roc_auc"] = comparison_display["roc_auc"].map("{:.4f}".format)
        st.dataframe(comparison_display, use_container_width=True, hide_index=True)

        delta_row = comparison_df[comparison_df["model_version"] == "Delta (V2-V1)"].iloc[0]
        if delta_row["accuracy"] > 0:
            st.success(
                f"Knowledge component improved test accuracy by {delta_row['accuracy']:.2%} "
                "in this internal validation split."
            )
        elif delta_row["accuracy"] < 0:
            st.warning(
                f"Knowledge component reduced test accuracy by {abs(delta_row['accuracy']):.2%} "
                "in this internal validation split."
            )
        else:
            st.info("Knowledge component produced no accuracy change in this internal validation split.")
    else:
        st.info("Internal comparison is unavailable for this run.")
        if comparison_error:
            st.caption(f"Reason: {comparison_error}")

    st.subheader("Knowledge Coverage Diagnostics")
    if diagnostics is not None:
        overlap = diagnostics["overlap_stats"]
        coverage = diagnostics["coverage_stats"]
        profile = diagnostics["dataset_profile"]

        col_d1, col_d2, col_d3, col_d4 = st.columns(4)
        col_d1.metric("Matched Dates", f"{overlap['matched_date_count']:,}")
        col_d2.metric("Rows With Any Knowledge", f"{coverage['rows_with_any_nonzero_knowledge']:,}")
        col_d3.metric("Rows All Zero Knowledge", f"{coverage['rows_all_zero_knowledge']:,}")
        col_d4.metric("Test Coverage", f"{coverage['test_knowledge_coverage_pct']:.1f}%")

        st.subheader("News Dataset Coverage Profile")
        st.write(
            {
                "dataset_label": news_dataset_label,
                "news_date_range": f"{profile['news_min_date']} -> {profile['news_max_date']}",
                "unique_news_dates": profile["unique_news_dates"],
                "market_overlap_pct": round(profile["market_overlap_pct"], 2),
                "train_overlap_pct": round(profile["train_overlap_pct"], 2),
                "test_overlap_pct": round(profile["test_overlap_pct"], 2),
                "rows_per_date_mean": round(profile["rows_per_date_mean"], 2),
                "rows_per_date_median": round(profile["rows_per_date_median"], 2),
                "rows_per_date_max": profile["rows_per_date_max"],
            }
        )

        st.subheader("Per-Feature Non-Zero Counts")
        st.dataframe(diagnostics["per_feature_nonzero"], use_container_width=True, hide_index=True)

        st.subheader("Knowledge Feature Summary Stats")
        st.dataframe(diagnostics["summary_stats"], use_container_width=True, hide_index=True)

        st.subheader("Knowledge Feature Importance Ranks (Internal Validation)")
        st.dataframe(diagnostics["knowledge_ranks"], use_container_width=True, hide_index=True)

        if likely_reason:
            st.info(f"Diagnostic note: {likely_reason}")
    else:
        st.info("Knowledge diagnostics unavailable for this run.")
        if diagnostics_error:
            st.caption(f"Reason: {diagnostics_error}")

# ────────────────────────────────────────────────────────────────
# Disclaimer
# ────────────────────────────────────────────────────────────────

st.markdown("---")
st.caption(
    "**Disclaimer:** This tool is for educational and research purposes only. "
    "It is NOT financial advice. Past model performance does not guarantee future results. "
    "Always consult a qualified financial advisor before making investment decisions."
)
