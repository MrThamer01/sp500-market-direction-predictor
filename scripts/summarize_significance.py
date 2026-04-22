"""Build simple robustness/significance summary from window experiment results."""

from __future__ import annotations

import argparse
import pathlib
import sys

import pandas as pd

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.window_experiments import build_significance_summary_from_results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute bootstrap robustness summary for V2-V1 window deltas."
    )
    parser.add_argument(
        "--input",
        default=str(PROJECT_ROOT / "report" / "experiments" / "v1_v2_window_results.csv"),
        help="Path to v1_v2_window_results.csv",
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "report" / "experiments" / "v1_v2_significance_summary.csv"),
        help="Output CSV path",
    )
    parser.add_argument(
        "--low-threshold",
        type=float,
        default=20.0,
        help="Coverage threshold for low vs adequate buckets",
    )
    parser.add_argument(
        "--bootstrap-iters",
        type=int,
        default=5000,
        help="Bootstrap iterations for CI estimation",
    )
    args = parser.parse_args()

    input_path = pathlib.Path(args.input)
    output_path = pathlib.Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    results_df = pd.read_csv(input_path)
    summary_df = build_significance_summary_from_results(
        results_df=results_df,
        low_threshold_pct=args.low_threshold,
        metrics=("accuracy", "f1", "roc_auc"),
        bootstrap_iterations=args.bootstrap_iters,
        random_seed=42,
    )
    summary_df.to_csv(output_path, index=False)

    print(f"Read: {input_path}")
    print(f"Saved: {output_path}")
    print("\nSignificance / robustness summary:")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
