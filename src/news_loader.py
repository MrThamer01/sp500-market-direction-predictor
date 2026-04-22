import pathlib

import pandas as pd

REQUIRED_COLUMNS = {"date", "headline"}
OPTIONAL_COLUMNS = {"source", "ticker", "asset"}


def load_news_data(path: str | pathlib.Path) -> pd.DataFrame:
    """Load local news CSV and return a chronologically sorted DataFrame.

    Expected minimum columns:
    - date
    - headline

    Optional:
    - source
    - ticker or asset
    """
    csv_path = pathlib.Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"News CSV not found: {csv_path}")

    news_df = pd.read_csv(csv_path)
    normalized_columns = {c.lower().strip(): c for c in news_df.columns}
    missing = [col for col in REQUIRED_COLUMNS if col not in normalized_columns]
    if missing:
        raise ValueError(
            "Missing required news columns: "
            f"{missing}. Required columns are: {sorted(REQUIRED_COLUMNS)}."
        )

    rename_map = {normalized_columns["date"]: "date", normalized_columns["headline"]: "headline"}
    if "source" in normalized_columns:
        rename_map[normalized_columns["source"]] = "source"
    if "ticker" in normalized_columns:
        rename_map[normalized_columns["ticker"]] = "ticker"
    if "asset" in normalized_columns and "ticker" not in normalized_columns:
        rename_map[normalized_columns["asset"]] = "asset"

    news_df = news_df.rename(columns=rename_map).copy()
    keep_cols = ["date", "headline"] + [c for c in ("source", "ticker", "asset") if c in news_df.columns]
    news_df = news_df[keep_cols]

    news_df["date"] = pd.to_datetime(news_df["date"], errors="coerce").dt.normalize()
    news_df["headline"] = news_df["headline"].astype(str).str.strip()
    news_df = news_df.dropna(subset=["date"])
    news_df = news_df[news_df["headline"] != ""]
    news_df = news_df.sort_values("date").reset_index(drop=True)

    return news_df
