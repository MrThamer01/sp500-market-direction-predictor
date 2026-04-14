import logging

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


def fetch_sp500_data(
    ticker: str, start: str, end: str | None = None
) -> pd.DataFrame:
    """Fetch S&P 500 historical OHLCV data from Yahoo Finance via yfinance."""
    logger.info("Downloading %s data from %s to %s", ticker, start, end or "today")
    raw = yf.download(ticker, start=start, end=end, progress=False)

    if raw.empty:
        raise ValueError(f"No data returned for ticker '{ticker}'")

    df = raw.copy()

    # yfinance may return MultiIndex columns when downloading a single ticker
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.reset_index()

    expected_cols = {"Date", "Open", "High", "Low", "Close", "Volume"}
    missing = expected_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")

    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    _validate_gaps(df)

    logger.info("Fetched %d rows  |  %s → %s", len(df), df["Date"].iloc[0].date(), df["Date"].iloc[-1].date())
    return df


def _validate_gaps(df: pd.DataFrame, max_gap_calendar_days: int = 5) -> None:
    """Warn if any gap between consecutive trading days exceeds the threshold."""
    dates = df["Date"]
    gaps = dates.diff().dt.days
    large_gaps = gaps[gaps > max_gap_calendar_days]
    for idx in large_gaps.index:
        prev = dates.iloc[idx - 1].date()
        curr = dates.iloc[idx].date()
        logger.warning(
            "Large gap of %d calendar days between %s and %s",
            int(gaps.iloc[idx]),
            prev,
            curr,
        )


if __name__ == "__main__":
    import sys, pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
    from config import TICKER, START_DATE, END_DATE

    logging.basicConfig(level=logging.INFO)
    data = fetch_sp500_data(TICKER, START_DATE, END_DATE)
    print(data.shape)
    print(data.head())
