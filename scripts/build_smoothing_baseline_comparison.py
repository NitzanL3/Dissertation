#!/usr/bin/env python3
"""Compare original baselines, smoothed-target baselines, and retained KD students."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "results" / "smoothing_baseline_ablation"
PLOTS_DIR = OUTPUT_DIR / "plots"

BASELINE_SPECS = [
    {
        "label": "Baseline IMU",
        "kind": "baseline",
        "fold_csv": PROJECT_ROOT / "results/phase5/per_subject_metrics.csv",
    },
    {
        "label": "Baseline IMU + Smoothed Targets",
        "kind": "baseline",
        "fold_csv": PROJECT_ROOT / "results/phase5_smoothed/per_subject_metrics.csv",
    },
    {
        "label": "Wide Baseline IMU",
        "kind": "baseline",
        "fold_csv": PROJECT_ROOT / "results/phase5_wide_263k/per_subject_metrics.csv",
    },
    {
        "label": "Wide Baseline IMU + Smoothed Targets",
        "kind": "baseline",
        "fold_csv": PROJECT_ROOT / "results/phase5_wide_263k_smoothed/per_subject_metrics.csv",
    },
]

KD_SPECS = [
    {
        "label": "200k KD",
        "kind": "kd",
        "fold_csv": PROJECT_ROOT / "runs/2026-03-15/phase7_200k_bigru/tables/clean_metrics_by_fold.csv",
        "summary_csv": PROJECT_ROOT / "runs/2026-03-15/phase7_200k_bigru/tables/clean_summary.csv",
    },
    {
        "label": "250k KD",
        "kind": "kd",
        "fold_csv": PROJECT_ROOT / "runs/2026-02-21/phase7_evaluate_robustness_115140/tables/clean_metrics_by_fold.csv",
        "summary_csv": PROJECT_ROOT / "runs/2026-02-21/phase7_evaluate_robustness_115140/tables/clean_summary.csv",
    },
    {
        "label": "450k KD",
        "kind": "kd",
        "fold_csv": PROJECT_ROOT / "runs/2026-03-15/phase7_450k_bigru/tables/clean_metrics_by_fold.csv",
        "summary_csv": PROJECT_ROOT / "runs/2026-03-15/phase7_450k_bigru/tables/clean_summary.csv",
    },
    {
        "label": "550k KD",
        "kind": "kd",
        "fold_csv": PROJECT_ROOT / "runs/2026-03-15/phase7_550k_bilstm/tables/clean_metrics_by_fold.csv",
        "summary_csv": PROJECT_ROOT / "runs/2026-03-15/phase7_550k_bilstm/tables/clean_summary.csv",
    },
]

MODEL_ORDER = [
    "Baseline IMU",
    "Baseline IMU + Smoothed Targets",
    "Wide Baseline IMU",
    "Wide Baseline IMU + Smoothed Targets",
    "200k KD",
    "250k KD",
    "450k KD",
    "550k KD",
]

COLORS = {
    "Baseline IMU": "#6c757d",
    "Baseline IMU + Smoothed Targets": "#8d99ae",
    "Wide Baseline IMU": "#264653",
    "Wide Baseline IMU + Smoothed Targets": "#3a5a40",
    "200k KD": "#2a9d8f",
    "250k KD": "#457b9d",
    "450k KD": "#e9c46a",
    "550k KD": "#e76f51",
}


def ensure_dirs() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def load_baseline_fold_metrics(path: Path, label: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"heldout_subject", "rmse", "mae", "r2"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns {sorted(missing)} in {path}")
    out = df[["heldout_subject", "rmse", "mae", "r2"]].copy()
    out["model"] = label
    return out


def load_kd_fold_metrics(path: Path, label: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[df["model"] == "kd"][["heldout_subject", "rmse", "mae", "r2"]].copy()
    df["model"] = label
    return df


def build_fold_table() -> pd.DataFrame:
    rows = []
    for spec in BASELINE_SPECS:
        rows.append(load_baseline_fold_metrics(spec["fold_csv"], spec["label"]))
    for spec in KD_SPECS:
        rows.append(load_kd_fold_metrics(spec["fold_csv"], spec["label"]))
    merged = pd.concat(rows, ignore_index=True)
    merged["model"] = pd.Categorical(merged["model"], categories=MODEL_ORDER, ordered=True)
    return merged.sort_values(["model", "heldout_subject"]).reset_index(drop=True)


def build_summary_table(fold_df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        fold_df.groupby("model", observed=True)[["rmse", "mae", "r2"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = ["model", "rmse_mean", "rmse_std", "mae_mean", "mae_std", "r2_mean", "r2_std"]
    summary["model"] = pd.Categorical(summary["model"], categories=MODEL_ORDER, ordered=True)
    return summary.sort_values("model").reset_index(drop=True)


def build_ablation_table(summary: pd.DataFrame) -> pd.DataFrame:
    lookup = summary.set_index("model")
    rows = []
    for base_label, smooth_label in [
        ("Baseline IMU", "Baseline IMU + Smoothed Targets"),
        ("Wide Baseline IMU", "Wide Baseline IMU + Smoothed Targets"),
    ]:
        base = lookup.loc[base_label]
        smooth = lookup.loc[smooth_label]
        rows.append(
            {
                "pair": f"{base_label} -> {smooth_label}",
                "rmse_gain": base["rmse_mean"] - smooth["rmse_mean"],
                "mae_gain": base["mae_mean"] - smooth["mae_mean"],
                "r2_gain": smooth["r2_mean"] - base["r2_mean"],
            }
        )
    best_kd = lookup.loc["450k KD"] if "450k KD" in lookup.index else lookup.loc["200k KD"]
    for smooth_label in ["Baseline IMU + Smoothed Targets", "Wide Baseline IMU + Smoothed Targets"]:
        smooth = lookup.loc[smooth_label]
        rows.append(
            {
                "pair": f"{smooth_label} -> Best KD",
                "rmse_gain": smooth["rmse_mean"] - best_kd["rmse_mean"],
                "mae_gain": smooth["mae_mean"] - best_kd["mae_mean"],
                "r2_gain": best_kd["r2_mean"] - smooth["r2_mean"],
            }
        )
    return pd.DataFrame(rows)


def plot_rmse(summary: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ax.bar(
        summary["model"],
        summary["rmse_mean"],
        yerr=summary["rmse_std"],
        color=[COLORS[m] for m in summary["model"]],
        capsize=4,
    )
    ax.set_ylabel("RMSE (degrees)")
    ax.set_title("Clean LOSO degree-scale RMSE: baselines, smoothed baselines, and KD students")
    ax.tick_params(axis="x", rotation=25)
    for idx, (_, row) in enumerate(summary.iterrows()):
        ax.text(idx, row["rmse_mean"] + row["rmse_std"] + 0.08, f"{row['rmse_mean']:.2f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "clean_degree_rmse_smoothing_ablation.png", dpi=180, bbox_inches="tight")
    fig.savefig(PLOTS_DIR / "clean_degree_rmse_smoothing_ablation.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    fold_df = build_fold_table()
    summary = build_summary_table(fold_df)
    ablation = build_ablation_table(summary)
    fold_df.to_csv(OUTPUT_DIR / "fold_metrics.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "summary_metrics.csv", index=False)
    ablation.to_csv(OUTPUT_DIR / "ablation_deltas.csv", index=False)
    plot_rmse(summary)


if __name__ == "__main__":
    main()
