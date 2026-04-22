"""Shared schema contract for all knowledge extractor backends."""

REQUIRED_NEWS_COLUMNS = ("date", "headline")

KNOWLEDGE_OUTPUT_COLUMNS = (
    "date",
    "news_count",
    "positive_headline_count",
    "negative_headline_count",
    "neutral_headline_count",
    "avg_sentiment_score",
    "high_impact_event_count",
    "earnings_event_count",
    "macro_event_count",
    "policy_event_count",
)
