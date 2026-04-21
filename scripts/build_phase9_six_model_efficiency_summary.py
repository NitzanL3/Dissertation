#!/usr/bin/env python3
"""Build a six-model phase 9 efficiency summary including the wide baseline."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "phase9_six_model_efficiency_summary.csv"

RUN_SPECS: List[Dict[str, str]] = [
    {
        "model": "baseline_lightweight",
        "run_csv": str(PROJECT_ROOT / "runs/2026-03-16/phase9_200k_bigru/tables/efficiency_summary.csv"),
        "row_model_name": "baseline_student",
    },
    {
        "model": "baseline_wide_263k",
        "run_csv": str(PROJECT_ROOT / "runs/2026-04-10/phase9_wide_baseline_263k/tables/efficiency_summary.csv"),
        "row_model_name": "baseline_student",
    },
    {
        "model": "kd_200k_bigru",
        "run_csv": str(PROJECT_ROOT / "runs/2026-03-16/phase9_200k_bigru/tables/efficiency_summary.csv"),
        "row_model_name": "kd_student",
    },
    {
        "model": "kd_250k_gru",
        "run_csv": str(PROJECT_ROOT / "runs/2026-03-15/phase9_250k_gru/tables/efficiency_summary.csv"),
        "row_model_name": "kd_student",
    },
    {
        "model": "kd_450k_bigru",
        "run_csv": str(PROJECT_ROOT / "runs/2026-03-15/phase9_450k_bigru_full/tables/efficiency_summary.csv"),
        "row_model_name": "kd_student",
    },
    {
        "model": "kd_550k_bilstm",
        "run_csv": str(PROJECT_ROOT / "runs/2026-03-07/phase9_efficiency_kd_compact_550k_est/tables/efficiency_summary.csv"),
        "row_model_name": "kd_student",
    },
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a six-model phase 9 efficiency summary")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()

    rows = []
    for spec in RUN_SPECS:
        df = pd.read_csv(spec["run_csv"])
        row = df[(df["model_name"] == spec["row_model_name"]) & (df["device"] == "cpu") & (df["batch_size"] == 1)]
        if row.empty:
            raise ValueError(f"No cpu batch_size=1 row found in {spec['run_csv']} for {spec['row_model_name']}")
        rec = row.iloc[0].to_dict()
        rec["comparison_model"] = spec["model"]
        rows.append(rec)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(args.output, index=False)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
