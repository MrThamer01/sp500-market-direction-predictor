"""Utilities for fair V1 vs V2 model comparison on the same time split."""

import pandas as pd

import config
from src.feature_engineer import engineer_features
from src.feature_fusion import merge_market_and_knowledge_features
from src.knowledge_extractor import extract_knowledge_features
from src.model import evaluate_model, prepare_data, train_model
from src.news_loader import load_news_data

METRIC_COLUMNS = ["accuracy", "precision", "recall", "f1", "roc_auc"]


def build_v1_v2_feature_sets(
    raw_df: pd.DataFrame, news_data_path: str | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build matched V1 and V2 feature datasets from the same raw market period."""
    v1_df = engineer_features(raw_df)
    effective_news_path = news_data_path or config.NEWS_DATA_PATH
    news_df = load_news_data(effective_news_path)
    knowledge_df = extract_knowledge_features(news_df, mode="rule_based")
    v2_df = merge_market_and_knowledge_features(v1_df, knowledge_df)
    return v1_df, v2_df


def run_v1_v2_comparison(v1_df: pd.DataFrame, v2_df: pd.DataFrame) -> pd.DataFrame:
    """Train/evaluate V1 and V2 with identical pipeline logic and return summary."""
    v1_result = _train_and_score(v1_df, version="V1")
    v2_result = _train_and_score(v2_df, version="V2")

    summary = pd.DataFrame([v1_result, v2_result])
    v1_metrics = summary.loc[summary["model_version"] == "V1", METRIC_COLUMNS].iloc[0]
    v2_metrics = summary.loc[summary["model_version"] == "V2", METRIC_COLUMNS].iloc[0]
    deltas = (v2_metrics - v1_metrics).to_dict()

    delta_row = {"model_version": "Delta (V2-V1)", "feature_count": int(v2_result["feature_count"] - v1_result["feature_count"])}
    for metric_name in METRIC_COLUMNS:
        delta_row[metric_name] = float(deltas[metric_name])

    summary = pd.concat([summary, pd.DataFrame([delta_row])], ignore_index=True)
    return summary


def _train_and_score(df: pd.DataFrame, version: str) -> dict:
    X_train, X_test, y_train, y_test, feature_cols = prepare_data(df)
    model = train_model(X_train, y_train)
    metrics = evaluate_model(model, X_test, y_test)
    return {
        "model_version": version,
        "feature_count": len(feature_cols),
        "accuracy": float(metrics["accuracy"]),
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "f1": float(metrics["f1"]),
        "roc_auc": float(metrics["roc_auc"]),
    }
