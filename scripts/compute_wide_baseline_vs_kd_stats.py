#!/usr/bin/env python3
"""Compute paired clean-RMSE statistics: KD models vs wide baseline."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gaitkd.stats import bootstrap_ci, wilcoxon_signed_rank

DEFAULT_INPUT = PROJECT_ROOT / "results" / "figures" / "clean_degree_rmse_six_models_fold_values.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "wide_baseline_vs_kd_stats"

KD_LABELS = ["200k BiGRU", "250k GRU", "450k BiGRU", "550k BiLSTM"]
WIDE_LABEL = "Wide Baseline IMU"


def rank_biserial_from_diffs(diffs: np.ndarray) -> float:
    nonzero = diffs[np.abs(diffs) > 0]
    if nonzero.size == 0:
        return 0.0
    try:
        from scipy.stats import rankdata  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("scipy is required for rank-biserial effect size") from exc
    ranks = rankdata(np.abs(nonzero), method="average")
    pos = float(ranks[nonzero > 0].sum())
    neg = float(ranks[nonzero < 0].sum())
    total = pos + neg
    if total == 0.0:
        return 0.0
    return (pos - neg) / total


def load_paired_fold_values(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"heldout_subject", "rmse", "plot_label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    wide = (
        df[df["plot_label"] == WIDE_LABEL][["heldout_subject", "rmse"]]
        .rename(columns={"rmse": "rmse_wide"})
        .sort_values("heldout_subject")
        .reset_index(drop=True)
    )
    if wide.empty:
        raise ValueError(f"No rows found for {WIDE_LABEL}")
    rows: List[Dict[str, object]] = []
    for kd_label in KD_LABELS:
        kd = (
            df[df["plot_label"] == kd_label][["heldout_subject", "rmse"]]
            .rename(columns={"rmse": "rmse_kd"})
            .sort_values("heldout_subject")
            .reset_index(drop=True)
        )
        merged = wide.merge(kd, on="heldout_subject", how="inner")
        if len(merged) != len(wide):
            raise ValueError(f"Fold mismatch for {kd_label}: found {len(merged)} paired rows, expected {len(wide)}")
        merged["kd_model"] = kd_label
        merged["diff_kd_minus_wide"] = merged["rmse_kd"] - merged["rmse_wide"]
        rows.extend(merged.to_dict("records"))
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute paired KD-vs-wide-baseline clean RMSE statistics")
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--n-bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    paired = load_paired_fold_values(input_path)
    paired.to_csv(output_dir / "wide_baseline_vs_kd_paired_fold_values.csv", index=False)

    summary_rows: List[Dict[str, object]] = []
    for kd_label in KD_LABELS:
        sub = paired[paired["kd_model"] == kd_label].copy().sort_values("heldout_subject")
        diffs = sub["diff_kd_minus_wide"].to_numpy(dtype=float)
        wins = int(np.sum(diffs < 0))
        losses = int(np.sum(diffs > 0))
        ties = int(np.sum(diffs == 0))
        mean_diff, ci_low, ci_high = bootstrap_ci(diffs, n_bootstrap=args.n_bootstrap, ci=0.95, seed=args.seed)
        p_value = wilcoxon_signed_rank(diffs)
        summary_rows.append(
            {
                "comparison": f"{kd_label} vs Wide Baseline IMU",
                "kd_model": kd_label,
                "n_folds": int(len(sub)),
                "wins_kd": wins,
                "losses_kd": losses,
                "ties": ties,
                "mean_diff_kd_minus_wide_deg": float(np.mean(diffs)),
                "median_diff_kd_minus_wide_deg": float(np.median(diffs)),
                "bootstrap_ci_low_deg": ci_low,
                "bootstrap_ci_high_deg": ci_high,
                "wilcoxon_p_two_sided": p_value,
                "rank_biserial": rank_biserial_from_diffs(diffs),
            }
        )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output_dir / "wide_baseline_vs_kd_stats_summary.csv", index=False)
    print((output_dir / "wide_baseline_vs_kd_stats_summary.csv").resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
