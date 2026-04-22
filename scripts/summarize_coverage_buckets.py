"""Build coverage-bucket summary from an existing window-results CSV."""

from __future__ import annotations

import argparse
import pathlib
import sys

import pandas as pd

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.window_experiments import build_coverage_bucket_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize V1/V2 windows by coverage bucket.")
    parser.add_argument(
        "--input",
        default=str(PROJECT_ROOT / "report" / "experiments" / "v1_v2_window_results.csv"),
        help="Path to v1_v2_window_results.csv",
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "report" / "experiments" / "v1_v2_coverage_bucket_summary.csv"),
        help="Output CSV path for bucket summary",
    )
    parser.add_argument(
        "--low-threshold",
        type=float,
        default=20.0,
        help="Low coverage threshold percent (default: 20.0)",
    )
    args = parser.parse_args()

    input_path = pathlib.Path(args.input)
    output_path = pathlib.Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    results_df = pd.read_csv(input_path)
    bucket_df = build_coverage_bucket_summary(
        results_df,
        low_threshold_pct=args.low_threshold,
    )
    bucket_df.to_csv(output_path, index=False)

    print(f"Read: {input_path}")
    print(f"Saved: {output_path}")
    print("\nCoverage bucket summary:")
    print(bucket_df.to_string(index=False))


if __name__ == "__main__":
    main()
