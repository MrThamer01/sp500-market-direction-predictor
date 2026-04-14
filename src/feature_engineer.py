import logging

import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator, ROCIndicator
from ta.trend import MACD, SMAIndicator, EMAIndicator
from ta.volatility import BollingerBands, AverageTrueRange

import config

logger = logging.getLogger(__name__)

# Columns that are features (everything except metadata and target)
NON_FEATURE_COLS = {"Date", "Open", "High", "Low", "Close", "Volume", "Target"}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Transform raw OHLCV data into ML-ready features plus a binary Target column."""
    df = df.copy()
    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    volume = df["Volume"]

    # ── Trend indicators ──
    df["SMA_5"] = SMAIndicator(close, window=config.SHORT_WINDOW).sma_indicator()
    df["SMA_20"] = SMAIndicator(close, window=config.MEDIUM_WINDOW).sma_indicator()
    df["SMA_50"] = SMAIndicator(close, window=config.LONG_WINDOW).sma_indicator()
    df["EMA_12"] = EMAIndicator(close, window=config.MACD_FAST).ema_indicator()
    df["EMA_26"] = EMAIndicator(close, window=config.MACD_SLOW).ema_indicator()

    macd = MACD(
        close,
        window_fast=config.MACD_FAST,
        window_slow=config.MACD_SLOW,
        window_sign=config.MACD_SIGNAL,
    )
    df["MACD"] = macd.macd()
    df["MACD_Signal"] = macd.macd_signal()
    df["MACD_Histogram"] = macd.macd_diff()

    df["SMA_5_vs_SMA_20"] = (df["SMA_5"] > df["SMA_20"]).astype(int)

    # ── Momentum indicators ──
    df["RSI_14"] = RSIIndicator(close, window=config.RSI_WINDOW).rsi()
    df["ROC_5"] = ROCIndicator(close, window=config.SHORT_WINDOW).roc()
    df["ROC_20"] = ROCIndicator(close, window=config.MEDIUM_WINDOW).roc()
    df["Daily_Return"] = close.pct_change()
    df["Return_5d"] = close.pct_change(periods=config.SHORT_WINDOW)
    df["Return_20d"] = close.pct_change(periods=config.MEDIUM_WINDOW)

    # ── Volatility indicators ──
    bb = BollingerBands(
        close,
        window=config.BOLLINGER_WINDOW,
        window_dev=config.BOLLINGER_STD,
    )
    df["Bollinger_Upper"] = bb.bollinger_hband()
    df["Bollinger_Lower"] = bb.bollinger_lband()
    df["Bollinger_Width"] = bb.bollinger_wband()

    df["ATR_14"] = AverageTrueRange(high, low, close, window=config.RSI_WINDOW).average_true_range()
    df["Volatility_20d"] = df["Daily_Return"].rolling(window=config.MEDIUM_WINDOW).std()

    # ── Volume indicators ──
    df["Volume_SMA_20"] = volume.rolling(window=config.MEDIUM_WINDOW).mean()
    df["Volume_Ratio"] = volume / df["Volume_SMA_20"]

    # ── Calendar / temporal features ──
    df["Day_of_Week"] = df["Date"].dt.dayofweek
    df["Month"] = df["Date"].dt.month
    df["Is_Month_End"] = df["Date"].dt.is_month_end.astype(int)
    df["Is_Quarter_End"] = df["Date"].dt.is_quarter_end.astype(int)

    # ── Target: 1 if next day's close > today's close ──
    df["Target"] = (close.shift(-config.PREDICTION_HORIZON) > close).astype(int)

    # Drop rows where FEATURE columns have NaN (from rolling windows at the start).
    # Keep the last row even though its Target is NaN — we need its features for prediction.
    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
    initial_len = len(df)
    df = df.dropna(subset=feature_cols).reset_index(drop=True)
    logger.info("Dropped %d NaN rows  |  %d → %d", initial_len - len(df), initial_len, len(df))

    return df


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return the list of feature column names."""
    return [c for c in df.columns if c not in NON_FEATURE_COLS]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from data_loader import fetch_sp500_data

    raw = fetch_sp500_data(config.TICKER, config.START_DATE, config.END_DATE)
    featured = engineer_features(raw)
    print(f"Shape: {featured.shape}")
    print(f"Columns ({len(featured.columns)}):\n{list(featured.columns)}")
    print(f"\nTarget distribution:\n{featured['Target'].value_counts()}")
