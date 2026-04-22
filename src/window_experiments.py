"""Multi-window V1 vs V2 comparison experiments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import config
from src.feature_fusion import KNOWLEDGE_FEATURE_COLUMNS
from src.model import evaluate_model, prepare_data, train_model
from src.v1_v2_comparison import build_v1_v2_feature_sets

METRIC_COLUMNS = ["accuracy", "precision", "recall", "f1", "roc_auc"]


@dataclass(frozen=True)
class WindowExperimentConfig:
    """Configuration for rolling fixed-size chronological windows."""

    window_size_rows: int = 756  # about 3 trading years
    step_size_rows: int = 126  # about 6 trading months
    min_rows: int = 300
    low_coverage_threshold_pct: float = 20.0


def run_v1_v2_window_experiments(
    raw_df: pd.DataFrame,
    news_data_path: str,
    experiment_config: WindowExperimentConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run rolling-window V1/V2 comparisons and return results + summary."""
    cfg = experiment_config or WindowExperimentConfig()
    v1_df, v2_df = build_v1_v2_feature_sets(raw_df, news_data_path=news_data_path)

    rows: list[dict] = []
    window_id = 1
    total_rows = len(v1_df)
    max_start = total_rows - cfg.window_size_rows
    if max_start < 0:
        raise ValueError(
            f"Not enough rows ({total_rows}) for window_size_rows={cfg.window_size_rows}."
        )

    for start_idx in range(0, max_start + 1, cfg.step_size_rows):
        end_idx = start_idx + cfg.window_size_rows
        v1_window = v1_df.iloc[start_idx:end_idx].copy()
        v2_window = v2_df.iloc[start_idx:end_idx].copy()
        if len(v1_window) < cfg.min_rows:
            continue

        v1_result = _score_single_window(v1_window, window_id=window_id, version="V1")
        v2_result = _score_single_window(v2_window, window_id=window_id, version="V2")

        coverage_pct = _compute_v2_test_knowledge_coverage_pct(v2_window)
        low_coverage = coverage_pct < cfg.low_coverage_threshold_pct

        for row in (v1_result, v2_result):
            row["news_data_path"] = news_data_path
            row["test_knowledge_coverage_pct"] = float(coverage_pct)
            row["low_coverage_flag"] = bool(low_coverage)

        for metric in METRIC_COLUMNS:
            v2_result[f"delta_{metric}_v2_minus_v1"] = float(v2_result[metric] - v1_result[metric])

        rows.extend([v1_result, v2_result])
        window_id += 1

    results_df = pd.DataFrame(rows)
    summary_df = build_window_summary(results_df)
    return results_df, summary_df


def build_window_summary(results_df: pd.DataFrame) -> pd.DataFrame:
    """Build compact cross-window summary with V1/V2 means and outperformance counts."""
    if results_df.empty:
        raise ValueError("No experiment rows available for summary.")

    v1 = results_df[results_df["model_version"] == "V1"].copy()
    v2 = results_df[results_df["model_version"] == "V2"].copy()
    merged = v1.merge(
        v2,
        on="window_id",
        suffixes=("_v1", "_v2"),
    )

    summary = {
        "window_count": int(len(merged)),
        "mean_accuracy_v1": float(merged["accuracy_v1"].mean()),
        "mean_accuracy_v2": float(merged["accuracy_v2"].mean()),
        "mean_precision_v1": float(merged["precision_v1"].mean()),
        "mean_precision_v2": float(merged["precision_v2"].mean()),
        "mean_recall_v1": float(merged["recall_v1"].mean()),
        "mean_recall_v2": float(merged["recall_v2"].mean()),
        "mean_f1_v1": float(merged["f1_v1"].mean()),
        "mean_f1_v2": float(merged["f1_v2"].mean()),
        "mean_roc_auc_v1": float(merged["roc_auc_v1"].mean()),
        "mean_roc_auc_v2": float(merged["roc_auc_v2"].mean()),
        "avg_delta_accuracy_v2_minus_v1": float((merged["accuracy_v2"] - merged["accuracy_v1"]).mean()),
        "avg_delta_f1_v2_minus_v1": float((merged["f1_v2"] - merged["f1_v1"]).mean()),
        "avg_delta_roc_auc_v2_minus_v1": float((merged["roc_auc_v2"] - merged["roc_auc_v1"]).mean()),
        "windows_v2_better_accuracy": int((merged["accuracy_v2"] > merged["accuracy_v1"]).sum()),
        "windows_v2_better_f1": int((merged["f1_v2"] > merged["f1_v1"]).sum()),
        "windows_low_coverage": int(v2["low_coverage_flag"].sum()),
    }
    return pd.DataFrame([summary])


def build_coverage_bucket_summary(
    results_df: pd.DataFrame,
    low_threshold_pct: float = 20.0,
) -> pd.DataFrame:
    """Summarize V1 vs V2 performance by test-period knowledge coverage buckets.

    Bucket design (simple two-way split):
    - low: test_knowledge_coverage_pct < low_threshold_pct
    - adequate: test_knowledge_coverage_pct >= low_threshold_pct
    """
    if results_df.empty:
        raise ValueError("No experiment rows available for coverage bucket summary.")

    required = {
        "window_id",
        "model_version",
        "accuracy",
        "f1",
        "roc_auc",
        "test_knowledge_coverage_pct",
    }
    missing = required - set(results_df.columns)
    if missing:
        raise ValueError(f"Missing required columns for bucket summary: {sorted(missing)}")

    df = results_df.copy()
    df["coverage_bucket"] = df["test_knowledge_coverage_pct"].map(
        lambda x: "low" if x < low_threshold_pct else "adequate"
    )

    v1 = df[df["model_version"] == "V1"].copy()
    v2 = df[df["model_version"] == "V2"].copy()
    merged = v1.merge(
        v2,
        on=["window_id", "coverage_bucket"],
        suffixes=("_v1", "_v2"),
    )

    rows: list[dict] = []
    for bucket, g in merged.groupby("coverage_bucket", sort=False):
        rows.append(
            {
                "coverage_bucket": bucket,
                "window_count": int(len(g)),
                "mean_test_knowledge_coverage_pct": float(g["test_knowledge_coverage_pct_v2"].mean()),
                "mean_accuracy_v1": float(g["accuracy_v1"].mean()),
                "mean_accuracy_v2": float(g["accuracy_v2"].mean()),
                "mean_f1_v1": float(g["f1_v1"].mean()),
                "mean_f1_v2": float(g["f1_v2"].mean()),
                "mean_roc_auc_v1": float(g["roc_auc_v1"].mean()),
                "mean_roc_auc_v2": float(g["roc_auc_v2"].mean()),
                "avg_delta_accuracy_v2_minus_v1": float((g["accuracy_v2"] - g["accuracy_v1"]).mean()),
                "avg_delta_f1_v2_minus_v1": float((g["f1_v2"] - g["f1_v1"]).mean()),
                "avg_delta_roc_auc_v2_minus_v1": float((g["roc_auc_v2"] - g["roc_auc_v1"]).mean()),
                "windows_v2_better_accuracy": int((g["accuracy_v2"] > g["accuracy_v1"]).sum()),
                "windows_v2_better_f1": int((g["f1_v2"] > g["f1_v1"]).sum()),
                "windows_v2_better_roc_auc": int((g["roc_auc_v2"] > g["roc_auc_v1"]).sum()),
            }
        )
    return pd.DataFrame(rows)


def build_significance_summary_from_results(
    results_df: pd.DataFrame,
    low_threshold_pct: float = 20.0,
    metrics: tuple[str, ...] = ("accuracy", "f1", "roc_auc"),
    bootstrap_iterations: int = 5000,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Compute simple robustness statistics for per-window V2-V1 deltas.

    Method:
    - Paired deltas per window: metric_v2 - metric_v1
    - Bootstrap CI for mean delta using resampling with replacement
    """
    required = {"window_id", "model_version", "test_knowledge_coverage_pct", *metrics}
    missing = required - set(results_df.columns)
    if missing:
        raise ValueError(f"Missing required columns for significance summary: {sorted(missing)}")

    df = results_df.copy()
    df["coverage_bucket"] = df["test_knowledge_coverage_pct"].map(
        lambda x: "low" if x < low_threshold_pct else "adequate"
    )

    v1 = df[df["model_version"] == "V1"].copy()
    v2 = df[df["model_version"] == "V2"].copy()
    merged = v1.merge(v2, on=["window_id", "coverage_bucket"], suffixes=("_v1", "_v2"))

    rng = np.random.default_rng(random_seed)
    rows: list[dict] = []
    for bucket_name, bucket_df in [("all", merged), *list(merged.groupby("coverage_bucket", sort=False))]:
        if bucket_df.empty:
            continue
        for metric in metrics:
            deltas = (bucket_df[f"{metric}_v2"] - bucket_df[f"{metric}_v1"]).to_numpy(dtype=float)
            mean_delta = float(deltas.mean())
            std_delta = float(deltas.std(ddof=1)) if len(deltas) > 1 else 0.0
            ci_lower, ci_upper = _bootstrap_mean_ci(
                deltas=deltas,
                rng=rng,
                iterations=bootstrap_iterations,
                ci=95.0,
            )
            rows.append(
                {
                    "metric": metric,
                    "bucket": bucket_name,
                    "n_windows": int(len(deltas)),
                    "mean_delta_v2_minus_v1": mean_delta,
                    "std_delta": std_delta,
                    "method": "paired_window_delta_bootstrap_ci",
                    "bootstrap_iterations": int(bootstrap_iterations),
                    "ci_level_pct": 95.0,
                    "ci_lower": float(ci_lower),
                    "ci_upper": float(ci_upper),
                }
            )
    return pd.DataFrame(rows)


def _bootstrap_mean_ci(
    deltas: np.ndarray,
    rng: np.random.Generator,
    iterations: int,
    ci: float,
) -> tuple[float, float]:
    n = len(deltas)
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        value = float(deltas[0])
        return value, value

    sampled_means = np.empty(iterations, dtype=float)
    for i in range(iterations):
        sample = rng.choice(deltas, size=n, replace=True)
        sampled_means[i] = sample.mean()

    alpha = (100.0 - ci) / 2.0
    lower = np.percentile(sampled_means, alpha)
    upper = np.percentile(sampled_means, 100.0 - alpha)
    return float(lower), float(upper)


def _score_single_window(window_df: pd.DataFrame, window_id: int, version: str) -> dict:
    X_train, X_test, y_train, y_test, feature_cols = prepare_data(window_df)
    model = train_model(X_train, y_train)
    metrics = evaluate_model(model, X_test, y_test)

    valid = window_df["Target"].notna()
    valid_dates = window_df.loc[valid, "Date"].reset_index(drop=True)
    split_idx = int(len(valid_dates) * (1 - config.TEST_SIZE))

    train_start = valid_dates.iloc[0].date()
    train_end = valid_dates.iloc[split_idx - 1].date()
    test_start = valid_dates.iloc[split_idx].date()
    test_end = valid_dates.iloc[-1].date()

    return {
        "window_id": window_id,
        "window_start": str(window_df["Date"].iloc[0].date()),
        "window_end": str(window_df["Date"].iloc[-1].date()),
        "train_start": str(train_start),
        "train_end": str(train_end),
        "test_start": str(test_start),
        "test_end": str(test_end),
        "model_version": version,
        "rows_in_window": int(len(window_df)),
        "feature_count": int(len(feature_cols)),
        "accuracy": float(metrics["accuracy"]),
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "f1": float(metrics["f1"]),
        "roc_auc": float(metrics["roc_auc"]),
    }


def _compute_v2_test_knowledge_coverage_pct(v2_window_df: pd.DataFrame) -> float:
    valid = v2_window_df["Target"].notna()
    valid_df = v2_window_df.loc[valid].copy()
    split_idx = int(len(valid_df) * (1 - config.TEST_SIZE))
    test_df = valid_df.iloc[split_idx:]
    if len(test_df) == 0:
        return 0.0
    nonzero_mask = test_df[KNOWLEDGE_FEATURE_COLUMNS].ne(0).any(axis=1)
    return float(nonzero_mask.mean() * 100)
