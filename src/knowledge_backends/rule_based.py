"""Rule-based knowledge feature extraction backend."""

import pandas as pd

from src.knowledge_schema import KNOWLEDGE_OUTPUT_COLUMNS, REQUIRED_NEWS_COLUMNS

# Deterministic keyword lists for scaffold-only sentiment and event extraction.
POSITIVE_KEYWORDS = {
    "beats",
    "beat",
    "surge",
    "rally",
    "growth",
    "strong",
    "optimism",
    "record high",
    "upgrade",
    "profit jump",
}
NEGATIVE_KEYWORDS = {
    "misses",
    "miss",
    "drop",
    "falls",
    "decline",
    "recession",
    "downgrade",
    "warning",
    "lawsuit",
    "selloff",
}
HIGH_IMPACT_KEYWORDS = {
    "fed",
    "federal reserve",
    "cpi",
    "inflation",
    "interest rate",
    "jobs report",
    "payrolls",
    "gdp",
    "crisis",
    "war",
}
EARNINGS_KEYWORDS = {"earnings", "eps", "revenue", "guidance", "quarterly results"}
MACRO_KEYWORDS = {"cpi", "inflation", "gdp", "unemployment", "payrolls", "pmi", "retail sales"}
POLICY_KEYWORDS = {"fed", "federal reserve", "rate decision", "white house", "treasury", "regulation", "tariff"}


def extract_rule_based_features(news_df: pd.DataFrame) -> pd.DataFrame:
    """Extract daily knowledge features using deterministic keyword rules."""
    missing = [c for c in REQUIRED_NEWS_COLUMNS if c not in news_df.columns]
    if missing:
        raise ValueError(
            f"rule_based extractor missing required columns: {missing}. "
            f"Required columns: {list(REQUIRED_NEWS_COLUMNS)}"
        )

    df = news_df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    df["headline"] = df["headline"].astype(str)
    df = df.dropna(subset=["date"])
    df["_headline_lower"] = df["headline"].str.lower()

    df["sentiment_score"] = df["_headline_lower"].map(_score_sentiment)
    df["positive_flag"] = (df["sentiment_score"] > 0).astype(int)
    df["negative_flag"] = (df["sentiment_score"] < 0).astype(int)
    df["neutral_flag"] = (df["sentiment_score"] == 0).astype(int)
    df["high_impact_flag"] = df["_headline_lower"].map(lambda h: int(_contains_any(h, HIGH_IMPACT_KEYWORDS)))
    df["earnings_flag"] = df["_headline_lower"].map(lambda h: int(_contains_any(h, EARNINGS_KEYWORDS)))
    df["macro_flag"] = df["_headline_lower"].map(lambda h: int(_contains_any(h, MACRO_KEYWORDS)))
    df["policy_flag"] = df["_headline_lower"].map(lambda h: int(_contains_any(h, POLICY_KEYWORDS)))

    daily = (
        df.groupby("date", as_index=False)
        .agg(
            news_count=("headline", "count"),
            positive_headline_count=("positive_flag", "sum"),
            negative_headline_count=("negative_flag", "sum"),
            neutral_headline_count=("neutral_flag", "sum"),
            avg_sentiment_score=("sentiment_score", "mean"),
            high_impact_event_count=("high_impact_flag", "sum"),
            earnings_event_count=("earnings_flag", "sum"),
            macro_event_count=("macro_flag", "sum"),
            policy_event_count=("policy_flag", "sum"),
        )
        .sort_values("date")
        .reset_index(drop=True)
    )
    return daily.loc[:, list(KNOWLEDGE_OUTPUT_COLUMNS)]


def _score_sentiment(headline_lower: str) -> int:
    score = 0
    if _contains_any(headline_lower, POSITIVE_KEYWORDS):
        score += 1
    if _contains_any(headline_lower, NEGATIVE_KEYWORDS):
        score -= 1
    return score


def _contains_any(text: str, keywords: set[str]) -> bool:
    return any(keyword in text for keyword in keywords)
