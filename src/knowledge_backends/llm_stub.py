"""Placeholder backend for future LLM-based knowledge extraction."""

import pandas as pd


def extract_llm_stub_features(news_df: pd.DataFrame) -> pd.DataFrame:
    """Placeholder extractor that intentionally fails until implemented."""
    _ = news_df
    raise NotImplementedError(
        "KNOWLEDGE_MODE='llm_stub' is not implemented yet. "
        "Use KNOWLEDGE_MODE='rule_based' for the current V2 scaffold."
    )
