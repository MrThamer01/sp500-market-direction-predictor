"""Run rolling-window V1 vs V2 experiments and save CSV outputs."""

from __future__ import annotations

import argparse
import pathlib
import sys

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.data_loader import fetch_sp500_data
from src.window_experiments import (
    WindowExperimentConfig,
    build_coverage_bucket_summary,
    run_v1_v2_window_experiments,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run rolling-window V1 vs V2 experiments.")
    parser.add_argument(
        "--news-path",
        default=config.NEWS_DATA_PATH,
        help="Local news CSV path. Example: data/sample_news_expanded.csv",
    )
    parser.add_argument(
        "--window-size-rows",
        type=int,
        default=756,
        help="Rows per rolling window (default: 756)",
    )
    parser.add_argument(
        "--step-size-rows",
        type=int,
        default=126,
        help="Step between window starts (default: 126)",
    )
    parser.add_argument(
        "--min-rows",
        type=int,
        default=300,
        help="Minimum rows required for a usable window (default: 300)",
    )
    parser.add_argument(
        "--low-coverage-threshold-pct",
        type=float,
        default=20.0,
        help="Threshold used for low-vs-adequate coverage buckets (default: 20.0)",
    )
    args = parser.parse_args()

    report_dir = PROJECT_ROOT / "report" / "experiments"
    report_dir.mkdir(parents=True, exist_ok=True)
    results_path = report_dir / "v1_v2_window_results.csv"
    summary_path = report_dir / "v1_v2_window_summary.csv"
    bucket_summary_path = report_dir / "v1_v2_coverage_bucket_summary.csv"

    raw = fetch_sp500_data(config.TICKER, config.START_DATE, config.END_DATE)
    cfg = WindowExperimentConfig(
        window_size_rows=args.window_size_rows,
        step_size_rows=args.step_size_rows,
        min_rows=args.min_rows,
        low_coverage_threshold_pct=args.low_coverage_threshold_pct,
    )
    results_df, summary_df = run_v1_v2_window_experiments(
        raw_df=raw,
        news_data_path=args.news_path,
        experiment_config=cfg,
    )
    bucket_summary_df = build_coverage_bucket_summary(
        results_df,
        low_threshold_pct=cfg.low_coverage_threshold_pct,
    )

    results_df.to_csv(results_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    bucket_summary_df.to_csv(bucket_summary_path, index=False)

    print(f"Saved window-level results: {results_path}")
    print(f"Saved summary: {summary_path}")
    print(f"Saved coverage-bucket summary: {bucket_summary_path}")
    print(f"News dataset used: {args.news_path}")
    print(
        "Window config: "
        f"window_size_rows={cfg.window_size_rows}, "
        f"step_size_rows={cfg.step_size_rows}, "
        f"min_rows={cfg.min_rows}, "
        f"low_coverage_threshold_pct={cfg.low_coverage_threshold_pct}"
    )
    print("\nSummary:")
    print(summary_df.to_string(index=False))
    print("\nCoverage bucket summary:")
    print(bucket_summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
