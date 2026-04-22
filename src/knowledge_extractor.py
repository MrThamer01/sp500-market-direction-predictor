from collections.abc import Callable

import pandas as pd

import config
from src.knowledge_backends.llm_stub import extract_llm_stub_features
from src.knowledge_backends.rule_based import extract_rule_based_features
from src.knowledge_schema import KNOWLEDGE_OUTPUT_COLUMNS

ExtractorFunc = Callable[[pd.DataFrame], pd.DataFrame]


def get_knowledge_extractor(mode: str | None = None) -> ExtractorFunc:
    """Return the extractor backend function for a given mode.

    This factory keeps backend selection in one place so adding a future
    extractor requires only one new registration entry.
    """
    selected_mode = (mode or config.KNOWLEDGE_MODE).strip().lower()
    backends: dict[str, ExtractorFunc] = {
        "rule_based": extract_rule_based_features,
        "llm_stub": extract_llm_stub_features,
    }
    if selected_mode not in backends:
        supported = ", ".join(sorted(backends.keys()))
        raise ValueError(
            f"Unsupported KNOWLEDGE_MODE '{selected_mode}'. "
            f"Supported modes: {supported}."
        )
    return backends[selected_mode]


def extract_knowledge_features(news_df: pd.DataFrame, mode: str | None = None) -> pd.DataFrame:
    """Extract daily knowledge features via a pluggable backend.

    Contract for all backends:
    - Input includes at least news rows with `date` and `headline`.
    - Output must contain the shared columns in `KNOWLEDGE_OUTPUT_COLUMNS`.
    """
    extractor = get_knowledge_extractor(mode=mode)
    output = extractor(news_df)
    return _validate_knowledge_output_schema(output)


def _validate_knowledge_output_schema(df: pd.DataFrame) -> pd.DataFrame:
    missing = [col for col in KNOWLEDGE_OUTPUT_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            "Knowledge extractor output is missing required columns: "
            f"{missing}. Expected schema: {list(KNOWLEDGE_OUTPUT_COLUMNS)}"
        )
    validated = df.loc[:, list(KNOWLEDGE_OUTPUT_COLUMNS)].copy()
    validated["date"] = pd.to_datetime(validated["date"], errors="coerce").dt.normalize()
    validated = validated.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    return validated
