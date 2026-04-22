"""Lightweight local validation checks for V1/V2 scaffold behavior.

Run:
    python scripts/validate_v2_pipeline.py
"""

from __future__ import annotations

import pathlib
import sys
import traceback

import pandas as pd

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.feature_fusion import merge_market_and_knowledge_features
from src.knowledge_extractor import extract_knowledge_features, get_knowledge_extractor
from src.knowledge_schema import KNOWLEDGE_OUTPUT_COLUMNS
from src.news_loader import load_news_data


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def validate_v1_defaults_unchanged() -> None:
    _assert(
        hasattr(config, "USE_KNOWLEDGE_FEATURES"),
        "config is missing USE_KNOWLEDGE_FEATURES",
    )
    _assert(
        config.USE_KNOWLEDGE_FEATURES is False,
        "V1 default changed: USE_KNOWLEDGE_FEATURES should remain False",
    )


def validate_rule_based_v2_path() -> None:
    news_df = pd.DataFrame(
        {
            "date": ["2024-01-02", "2024-01-02", "2024-01-03"],
            "headline": [
                "Company beats earnings estimates",
                "Stocks drop on recession warning",
                "Fed speaks after CPI release",
            ],
        }
    )
    knowledge_df = extract_knowledge_features(news_df, mode="rule_based")
    _assert(not knowledge_df.empty, "Rule-based extraction returned empty output")
    _assert(
        list(knowledge_df.columns) == list(KNOWLEDGE_OUTPUT_COLUMNS),
        "Rule-based extraction schema mismatch",
    )

    market_df = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
            "Close": [100.0, 101.0],
            "Target": [1, 0],
        }
    )
    merged_df = merge_market_and_knowledge_features(market_df, knowledge_df)
    for col in KNOWLEDGE_OUTPUT_COLUMNS:
        if col != "date":
            _assert(col in merged_df.columns, f"Merged data missing knowledge column '{col}'")


def validate_mode_selection_contract() -> None:
    _ = get_knowledge_extractor(mode="rule_based")

    try:
        get_knowledge_extractor(mode="unsupported_mode")
    except ValueError as exc:
        _assert("Unsupported KNOWLEDGE_MODE" in str(exc), "Unsupported mode error is unclear")
    else:
        raise AssertionError("Unsupported extractor mode should raise ValueError")

    try:
        extract_knowledge_features(
            pd.DataFrame({"date": ["2024-01-02"], "headline": ["test"]}),
            mode="llm_stub",
        )
    except NotImplementedError as exc:
        _assert("not implemented" in str(exc).lower(), "llm_stub error message should be explicit")
    else:
        raise AssertionError("llm_stub mode should raise NotImplementedError")


def validate_news_loader_sample_path() -> None:
    sample_news = load_news_data(config.NEWS_DATA_PATH)
    _assert("date" in sample_news.columns, "Loaded sample news missing 'date'")
    _assert("headline" in sample_news.columns, "Loaded sample news missing 'headline'")


def main() -> None:
    checks = [
        ("V1 defaults unchanged", validate_v1_defaults_unchanged),
        ("Rule-based V2 extraction and merge", validate_rule_based_v2_path),
        ("Extractor mode selection contract", validate_mode_selection_contract),
        ("News loader sample path smoke check", validate_news_loader_sample_path),
    ]

    print("V2 validation checks")
    print("-" * 60)
    passed = 0
    for name, check in checks:
        try:
            check()
            passed += 1
            print(f"[PASS] {name}")
        except Exception as exc:  # noqa: BLE001
            print(f"[FAIL] {name}: {exc}")
            traceback.print_exc()

    print("-" * 60)
    print(f"Passed {passed}/{len(checks)} checks")
    if passed != len(checks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
