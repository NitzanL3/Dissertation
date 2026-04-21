#!/usr/bin/env python3
"""Build combined Phase 5/6 RMSE comparison figures for baseline and final KD students."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "four_model_rmse_comparison"
PLOTS_DIR = OUTPUT_ROOT / "plots"
BASELINE_PARAMS = 119559
WIDE_BASELINE_PARAMS = 263047

STUDENT_MODEL_SPECS = [
    {
        "label": "200k BiGRU",
        "color": "#2a9d8f",
        "phase6_csv": PROJECT_ROOT
        / "runs/2026-02-19/phase6_train_student_distilled_102007/phase6_compact_kd_compact_200k_simple/tables/per_subject_metrics.csv",
    },
    {
        "label": "250k GRU",
        "color": "#457b9d",
        "phase6_csv": PROJECT_ROOT
        / "runs/2026-02-19/phase6_train_student_distilled_102007/phase6_compact_kd_compact_250k_simple/tables/per_subject_metrics.csv",
    },
    {
        "label": "450k BiGRU",
        "color": "#e9c46a",
        "phase6_csv": PROJECT_ROOT / "runs/2026-03-13/phase6_450k_full_single_run/tables/per_subject_metrics.csv",
    },
    {
        "label": "550k BiLSTM",
        "color": "#e76f51",
        "phase6_csv": PROJECT_ROOT
        / "runs/2026-03-07/phase6_compact5_full_run/phase6_compact_kd_compact_550k_est/tables/per_subject_metrics.csv",
    },
]

ALL_MODEL_SPECS = [
    {
        "label": "Baseline IMU",
        "color": "#6c757d",
        "phase6_csv": PROJECT_ROOT / "runs/2026-02-05/phase5_train_student_baseline_231222/tables/per_subject_metrics.csv",
        "params": BASELINE_PARAMS,
    },
    *STUDENT_MODEL_SPECS,
]

OPTIONAL_WIDE_BASELINE_SPEC = {
    "label": "Wide Baseline IMU",
    "color": "#264653",
    "phase6_csv": PROJECT_ROOT / "results" / "phase5_wide_263k" / "per_subject_metrics.csv",
    "params": WIDE_BASELINE_PARAMS,
}


def ensure_dirs() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def load_per_subject_table(path: Path, label: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"heldout_subject", "rmse", "r2", "n_windows"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns {sorted(missing)} in {path}")
    out = df[["heldout_subject", "rmse", "r2", "n_windows"]].copy()
    if "student_params_total" in df.columns:
        out["student_params_total"] = df["student_params_total"]
    out = out.rename(
        columns={
            "rmse": f"rmse_{label}",
            "r2": f"r2_{label}",
            "student_params_total": f"params_{label}",
        }
    )
    return out


def build_merged_table(specs: list[dict[str, object]]) -> pd.DataFrame:
    merged = None
    for spec in specs:
        label_key = spec["label"].lower().replace(" ", "_")
        df = load_per_subject_table(spec["phase6_csv"], label_key)
        merged = df if merged is None else merged.merge(df, on=["heldout_subject", "n_windows"], how="inner")
    if merged is None:
        raise RuntimeError("No model tables loaded.")
    return merged.sort_values("heldout_subject").reset_index(drop=True)


def build_summary_table(merged: pd.DataFrame, specs: list[dict[str, object]]) -> pd.DataFrame:
    rows = []
    for spec in specs:
        label_key = spec["label"].lower().replace(" ", "_")
        rmse_col = f"rmse_{label_key}"
        r2_col = f"r2_{label_key}"
        params_col = f"params_{label_key}"
        params_value = int(spec["params"]) if "params" in spec else int(merged[params_col].iloc[0])
        rows.append(
            {
                "model": spec["label"],
                "rmse_mean": merged[rmse_col].mean(),
                "rmse_std": merged[rmse_col].std(ddof=1),
                "r2_mean": merged[r2_col].mean(),
                "r2_std": merged[r2_col].std(ddof=1),
                "params": params_value,
            }
        )
    return pd.DataFrame(rows)


def plot_per_subject_rmse(merged: pd.DataFrame) -> None:
    subjects = merged["heldout_subject"].tolist()
    x = np.arange(len(subjects))
    width = 0.2
    offsets = (-1.5, -0.5, 0.5, 1.5)

    fig, ax = plt.subplots(figsize=(15, 5.5))
    for spec, offset in zip(STUDENT_MODEL_SPECS, offsets):
        label_key = spec["label"].lower().replace(" ", "_")
        ax.bar(
            x + offset * width,
            merged[f"rmse_{label_key}"],
            width=width,
            label=spec["label"],
            color=spec["color"],
        )
    ax.set_xticks(x)
    ax.set_xticklabels(subjects, rotation=55, ha="right")
    ax.set_ylabel("RMSE")
    ax.set_title("Phase 6 LOSO RMSE per held-out subject")
    ax.legend(ncols=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "phase6_four_model_rmse_per_subject.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_overall_rmse(summary: pd.DataFrame) -> None:
    x = np.arange(len(summary))
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.bar(
        x,
        summary["rmse_mean"],
        yerr=summary["rmse_std"],
        color=[spec["color"] for spec in STUDENT_MODEL_SPECS],
        capsize=5,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(summary["model"], rotation=20, ha="right")
    ax.set_ylabel("RMSE")
    ax.set_title("Phase 6 LOSO overall RMSE (mean ± SD across subjects)")
    for idx, value in enumerate(summary["rmse_mean"]):
        ax.text(idx, value + summary["rmse_std"].iloc[idx] + 0.01, f"{value:.3f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "phase6_four_model_overall_rmse.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_overall_rmse_with_baseline(summary: pd.DataFrame) -> None:
    x = np.arange(len(summary))
    fig, ax = plt.subplots(figsize=(9.5, 5))
    ax.bar(
        x,
        summary["rmse_mean"],
        yerr=summary["rmse_std"],
        color=[spec["color"] for spec in ALL_MODEL_SPECS],
        capsize=5,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(summary["model"], rotation=20, ha="right")
    ax.set_ylabel("RMSE")
    ax.set_title("Clean LOSO overall RMSE: baseline IMU vs four KD students")
    for idx, value in enumerate(summary["rmse_mean"]):
        ax.text(idx, value + summary["rmse_std"].iloc[idx] + 0.01, f"{value:.3f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "phase6_five_model_overall_rmse.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_overall_rmse_with_two_baselines(summary: pd.DataFrame, specs: list[dict[str, object]]) -> None:
    x = np.arange(len(summary))
    fig, ax = plt.subplots(figsize=(10.5, 5.25))
    ax.bar(
        x,
        summary["rmse_mean"],
        yerr=summary["rmse_std"],
        color=[spec["color"] for spec in specs],
        capsize=5,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(summary["model"], rotation=20, ha="right")
    ax.set_ylabel("RMSE")
    ax.set_title("Clean LOSO overall RMSE: two IMU baselines vs four KD students")
    for idx, value in enumerate(summary["rmse_mean"]):
        ax.text(idx, value + summary["rmse_std"].iloc[idx] + 0.01, f"{value:.3f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "phase6_six_model_overall_rmse.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    student_merged = build_merged_table(STUDENT_MODEL_SPECS)
    student_summary = build_summary_table(student_merged, STUDENT_MODEL_SPECS)
    all_merged = build_merged_table(ALL_MODEL_SPECS)
    all_summary = build_summary_table(all_merged, ALL_MODEL_SPECS)
    all_specs = list(ALL_MODEL_SPECS)

    if Path(OPTIONAL_WIDE_BASELINE_SPEC["phase6_csv"]).exists():
        all_specs = [ALL_MODEL_SPECS[0], OPTIONAL_WIDE_BASELINE_SPEC, *STUDENT_MODEL_SPECS]
        all_with_wide_merged = build_merged_table(all_specs)
        all_with_wide_summary = build_summary_table(all_with_wide_merged, all_specs)
        all_with_wide_summary.to_csv(OUTPUT_ROOT / "overall_rmse_summary_with_two_baselines.csv", index=False)
        plot_overall_rmse_with_two_baselines(all_with_wide_summary, all_specs)

    student_merged.to_csv(OUTPUT_ROOT / "per_subject_rmse_comparison.csv", index=False)
    student_summary.to_csv(OUTPUT_ROOT / "overall_rmse_summary.csv", index=False)
    all_summary.to_csv(OUTPUT_ROOT / "overall_rmse_summary_with_baseline.csv", index=False)

    plot_per_subject_rmse(student_merged)
    plot_overall_rmse(student_summary)
    plot_overall_rmse_with_baseline(all_summary)


if __name__ == "__main__":
    main()
