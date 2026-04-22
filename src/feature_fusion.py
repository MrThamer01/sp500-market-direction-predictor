import pandas as pd

from src.knowledge_schema import KNOWLEDGE_OUTPUT_COLUMNS

KNOWLEDGE_FEATURE_COLUMNS = [c for c in KNOWLEDGE_OUTPUT_COLUMNS if c != "date"]


def merge_market_and_knowledge_features(
    market_df: pd.DataFrame, knowledge_df: pd.DataFrame
) -> pd.DataFrame:
    """Merge market and knowledge features by date.

    Leakage assumption for date-only headlines:
    - News labeled with date D is treated as available by end of D.
    - Features on D are used to predict D+1 in the existing target setup.
    """
    if "Date" not in market_df.columns:
        raise ValueError("market_df must contain a 'Date' column")
    if "date" not in knowledge_df.columns:
        raise ValueError("knowledge_df must contain a 'date' column")

    merged = market_df.copy()
    merged["Date"] = pd.to_datetime(merged["Date"], errors="coerce").dt.normalize()

    knowledge = knowledge_df.copy()
    knowledge["date"] = pd.to_datetime(knowledge["date"], errors="coerce").dt.normalize()

    merged = merged.merge(
        knowledge,
        how="left",
        left_on="Date",
        right_on="date",
    )

    if "date" in merged.columns:
        merged = merged.drop(columns=["date"])

    fill_defaults = {
        "news_count": 0,
        "positive_headline_count": 0,
        "negative_headline_count": 0,
        "neutral_headline_count": 0,
        "avg_sentiment_score": 0.0,
        "high_impact_event_count": 0,
        "earnings_event_count": 0,
        "macro_event_count": 0,
        "policy_event_count": 0,
    }
    for col, default in fill_defaults.items():
        if col in merged.columns:
            merged[col] = merged[col].fillna(default)

    int_cols = [c for c in KNOWLEDGE_FEATURE_COLUMNS if c != "avg_sentiment_score"]
    for col in int_cols:
        if col in merged.columns:
            merged[col] = merged[col].astype(int)

    merged = merged.sort_values("Date").reset_index(drop=True)
    return merged
