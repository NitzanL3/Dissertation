#!/usr/bin/env python3
"""Append wide-baseline endpoint rows to the retained phase 7 endpoint summary."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASE_SUMMARY = PROJECT_ROOT / "results" / "phase7_robustness_endpoint_summary.csv"
DEFAULT_WIDE_RUN = PROJECT_ROOT / "runs" / "2026-04-10" / "phase7_wide_baseline_263k"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "phase7_robustness_endpoint_summary_with_wide_baseline.csv"

ENDPOINT_LEVELS: Dict[str, Tuple[float, str]] = {
    "axis_rotation": (10.0, "deg"),
    "bias": (0.02, "units"),
    "drift": (0.02, "units"),
    "dropout": (0.2, "fraction"),
    "gaussian_noise": (0.05, "sigma"),
    "quat_drift_random_walk": (0.2, "deg_per_step"),
    "quat_quantization": (8.0, "bits"),
    "quat_rotation_jitter": (5.0, "deg"),
    "quat_session_bias": (10.0, "deg"),
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Append wide-baseline rows to phase 7 endpoint summary")
    parser.add_argument("--base-summary", default=str(DEFAULT_BASE_SUMMARY))
    parser.add_argument("--wide-run-dir", default=str(DEFAULT_WIDE_RUN))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()

    base_summary = pd.read_csv(args.base_summary)
    wide_run_dir = Path(args.wide_run_dir)
    clean_df = pd.read_csv(wide_run_dir / "tables" / "clean_summary.csv")
    robust_df = pd.read_csv(wide_run_dir / "tables" / "robustness_summary.csv")

    wide_clean = float(clean_df.loc[clean_df["model"] == "baseline", "rmse_mean"].iloc[0])
    rows = []
    for perturb_type, (level, unit) in ENDPOINT_LEVELS.items():
        match = robust_df[
            (robust_df["model"] == "baseline")
            & (robust_df["perturb_type"] == perturb_type)
            & (robust_df["level"] == level)
        ]
        if match.empty:
            raise ValueError(f"Missing endpoint row for {perturb_type} level={level}")
        perturbed = float(match["rmse_mean"].iloc[0])
        rows.append(
            {
                "run_model": "wide_baseline",
                "model": "baseline",
                "perturb_type": perturb_type,
                "level": level,
                "level_unit": unit,
                "clean_rmse": wide_clean,
                "perturbed_rmse": perturbed,
                "abs_increase": perturbed - wide_clean,
                "pct_increase": 100.0 * (perturbed - wide_clean) / wide_clean,
            }
        )

    out_df = pd.concat([base_summary, pd.DataFrame(rows)], ignore_index=True)
    out_df.to_csv(args.output, index=False)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
