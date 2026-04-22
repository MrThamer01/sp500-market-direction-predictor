"""Diagnostics helpers for understanding V2 knowledge feature impact."""

import pandas as pd

import config
from src.feature_fusion import KNOWLEDGE_FEATURE_COLUMNS
from src.model import get_feature_importance, prepare_data, train_model


def build_knowledge_coverage_diagnostics(
    market_df: pd.DataFrame,
    merged_v2_df: pd.DataFrame,
    knowledge_daily_df: pd.DataFrame,
) -> dict:
    """Return report-friendly diagnostics about knowledge feature coverage."""
    market_dates = pd.to_datetime(market_df["Date"], errors="coerce").dt.normalize()
    knowledge_dates = pd.to_datetime(knowledge_daily_df["date"], errors="coerce").dt.normalize()

    matched_dates = set(market_dates.dropna()).intersection(set(knowledge_dates.dropna()))
    overlap_stats = {
        "market_row_count": int(len(merged_v2_df)),
        "knowledge_daily_count": int(len(knowledge_daily_df)),
        "matched_date_count": int(len(matched_dates)),
        "market_dates_without_knowledge_count": int(merged_v2_df["Date"].nunique() - len(matched_dates)),
    }

    feature_df = merged_v2_df[KNOWLEDGE_FEATURE_COLUMNS].copy()
    nonzero_mask = feature_df.ne(0).any(axis=1)
    per_feature_nonzero = feature_df.ne(0).sum().astype(int).rename("nonzero_rows").reset_index()
    per_feature_nonzero = per_feature_nonzero.rename(columns={"index": "knowledge_feature"})

    valid_target = merged_v2_df["Target"].notna()
    valid_df = merged_v2_df.loc[valid_target].copy()
    split_idx = int(len(valid_df) * (1 - config.TEST_SIZE))
    test_df = valid_df.iloc[split_idx:].copy()
    test_nonzero_mask = test_df[KNOWLEDGE_FEATURE_COLUMNS].ne(0).any(axis=1)

    coverage_stats = {
        "rows_with_any_nonzero_knowledge": int(nonzero_mask.sum()),
        "rows_all_zero_knowledge": int((~nonzero_mask).sum()),
        "test_rows": int(len(test_df)),
        "test_rows_with_any_nonzero_knowledge": int(test_nonzero_mask.sum()),
        "test_rows_all_zero_knowledge": int((~test_nonzero_mask).sum()),
        "test_knowledge_coverage_pct": float(test_nonzero_mask.mean() * 100 if len(test_df) > 0 else 0.0),
    }

    summary_stats = feature_df.describe().T.reset_index().rename(columns={"index": "knowledge_feature"})
    return {
        "overlap_stats": overlap_stats,
        "coverage_stats": coverage_stats,
        "per_feature_nonzero": per_feature_nonzero,
        "summary_stats": summary_stats,
    }


def build_news_dataset_profile(news_df: pd.DataFrame, market_df: pd.DataFrame) -> dict:
    """Return data-level coverage profile for the selected local news dataset."""
    news_dates = pd.to_datetime(news_df["date"], errors="coerce").dt.normalize()
    market_dates = pd.to_datetime(market_df["Date"], errors="coerce").dt.normalize()
    market_valid = market_df[market_df["Target"].notna()].copy()
    split_idx = int(len(market_valid) * (1 - config.TEST_SIZE))
    train_dates = pd.to_datetime(market_valid.iloc[:split_idx]["Date"], errors="coerce").dt.normalize()
    test_dates = pd.to_datetime(market_valid.iloc[split_idx:]["Date"], errors="coerce").dt.normalize()

    news_set = set(news_dates.dropna())
    market_set = set(market_dates.dropna())
    train_set = set(train_dates.dropna())
    test_set = set(test_dates.dropna())

    rows_per_date = news_df.groupby(news_dates).size()
    return {
        "unique_news_dates": int(news_dates.nunique()),
        "news_min_date": str(news_dates.min().date()) if news_dates.notna().any() else "N/A",
        "news_max_date": str(news_dates.max().date()) if news_dates.notna().any() else "N/A",
        "market_min_date": str(market_dates.min().date()) if market_dates.notna().any() else "N/A",
        "market_max_date": str(market_dates.max().date()) if market_dates.notna().any() else "N/A",
        "market_overlap_dates": int(len(news_set.intersection(market_set))),
        "market_overlap_pct": float(100 * len(news_set.intersection(market_set)) / len(market_set) if market_set else 0.0),
        "train_overlap_pct": float(100 * len(news_set.intersection(train_set)) / len(train_set) if train_set else 0.0),
        "test_overlap_pct": float(100 * len(news_set.intersection(test_set)) / len(test_set) if test_set else 0.0),
        "rows_per_date_mean": float(rows_per_date.mean() if len(rows_per_date) else 0.0),
        "rows_per_date_median": float(rows_per_date.median() if len(rows_per_date) else 0.0),
        "rows_per_date_max": int(rows_per_date.max() if len(rows_per_date) else 0),
    }


def build_knowledge_importance_diagnostics(v2_df: pd.DataFrame) -> pd.DataFrame:
    """Train on V2 and return ranking positions of knowledge features."""
    X_train, X_test, y_train, y_test, feature_cols = prepare_data(v2_df)
    model = train_model(X_train, y_train)
    fi = get_feature_importance(model, feature_cols, X_test, y_test).copy()
    fi["rank"] = fi.index + 1
    fi["is_knowledge_feature"] = fi["Feature"].isin(KNOWLEDGE_FEATURE_COLUMNS)
    knowledge_ranks = fi[fi["is_knowledge_feature"]].copy()
    return knowledge_ranks[["rank", "Feature", "Importance"]].reset_index(drop=True)


def get_most_likely_no_impact_reason(coverage_stats: dict, knowledge_ranks: pd.DataFrame) -> str:
    """Return a concise diagnosis statement for report-friendly display."""
    if coverage_stats["rows_with_any_nonzero_knowledge"] == 0:
        return "All merged knowledge rows are zero, so V2 effectively equals V1."
    if coverage_stats["test_rows_with_any_nonzero_knowledge"] == 0:
        return "Knowledge signals do not appear in the test split, so V2 and V1 evaluate identically."
    if knowledge_ranks.empty or (knowledge_ranks["Importance"] <= 0).all():
        return "Knowledge features are present but permutation importance is near zero, so they add no measurable signal yet."
    return "Knowledge features are present; identical results likely come from weak or sparse rule-based signals on this sample period."
