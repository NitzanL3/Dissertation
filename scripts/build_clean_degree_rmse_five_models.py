#!/usr/bin/env python3
"""Build clean LOSO RMSE comparison plots in degree units."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "results" / "figures"

FIVE_MODEL_SPECS = [
    {
        "label": "Baseline IMU",
        "source": PROJECT_ROOT / "runs/2026-03-15/phase7_200k_bigru/tables/clean_summary.csv",
        "row_model": "baseline",
        "color": "#6c757d",
    },
    {
        "label": "200k BiGRU",
        "source": PROJECT_ROOT / "runs/2026-03-15/phase7_200k_bigru/tables/clean_summary.csv",
        "row_model": "kd",
        "color": "#2a9d8f",
    },
    {
        "label": "250k GRU",
        "source": PROJECT_ROOT / "runs/2026-02-21/phase7_evaluate_robustness_115140/tables/clean_summary.csv",
        "row_model": "kd",
        "color": "#457b9d",
    },
    {
        "label": "450k BiGRU",
        "source": PROJECT_ROOT / "runs/2026-03-15/phase7_450k_bigru/tables/clean_summary.csv",
        "row_model": "kd",
        "color": "#e9c46a",
    },
    {
        "label": "550k BiLSTM",
        "source": PROJECT_ROOT / "runs/2026-03-15/phase7_550k_bilstm/tables/clean_summary.csv",
        "row_model": "kd",
        "color": "#e76f51",
    },
]

OPTIONAL_WIDE_BASELINE_SPEC = {
    "label": "Wide Baseline IMU",
    "source": PROJECT_ROOT / "results" / "phase5_wide_263k" / "per_subject_metrics.csv",
    "row_model": None,
    "color": "#264653",
}


def load_summary_rows(specs: list[dict[str, object]]) -> pd.DataFrame:
    rows = []
    for spec in specs:
        source = Path(spec["source"])
        if spec["row_model"] is None:
            df = pd.read_csv(source)
            rows.append(
                {
                    "label": spec["label"],
                    "rmse_mean_deg": float(df["rmse"].mean()),
                    "rmse_sd_deg": float(df["rmse"].std(ddof=1)),
                    "n_folds": int(len(df)),
                    "source_file": str(source.relative_to(PROJECT_ROOT)),
                    "source_row_model": "direct_per_subject_metrics",
                    "error_bar_type": "SD across LOSO folds",
                    "color": spec["color"],
                }
            )
        else:
            df = pd.read_csv(source)
            sub = df[df["model"] == spec["row_model"]]
            if sub.empty:
                raise ValueError(f"Could not find row model={spec['row_model']} in {source}")
            row = sub.iloc[0]
            rows.append(
                {
                    "label": spec["label"],
                    "rmse_mean_deg": float(row["rmse_mean"]),
                    "rmse_sd_deg": float(row["rmse_std"]),
                    "n_folds": int(row["n_folds"]),
                    "source_file": str(source.relative_to(PROJECT_ROOT)),
                    "source_row_model": spec["row_model"],
                    "error_bar_type": "SD across LOSO folds",
                    "color": spec["color"],
                }
            )
    return pd.DataFrame(rows)


def load_fold_level_rows(specs: list[dict[str, object]]) -> pd.DataFrame:
    rows = []
    for spec in specs:
        source = Path(spec["source"])
        if spec["row_model"] is None:
            df = pd.read_csv(source)[["heldout_subject", "rmse", "r2", "mae"]].copy()
            df["plot_label"] = spec["label"]
            df["source_file"] = str(source.relative_to(PROJECT_ROOT))
            rows.append(df)
        else:
            clean_metrics_path = Path(str(source).replace("clean_summary.csv", "clean_metrics_by_fold.csv"))
            df = pd.read_csv(clean_metrics_path)
            sub = df[df["model"] == spec["row_model"]].copy()
            if sub.empty:
                raise ValueError(f"Could not find fold-level row model={spec['row_model']} in {clean_metrics_path}")
            sub = sub[["heldout_subject", "rmse", "r2", "mae"]]
            sub["plot_label"] = spec["label"]
            sub["source_file"] = str(clean_metrics_path.relative_to(PROJECT_ROOT))
            rows.append(sub)
    return pd.concat(rows, ignore_index=True)


def build_merged_per_subject_table(fold_df: pd.DataFrame, labels: list[str]) -> pd.DataFrame:
    merged = None
    for label in labels:
        sub = fold_df[fold_df["plot_label"] == label][["heldout_subject", "rmse", "r2", "mae"]].copy()
        key = label.lower().replace(" ", "_").replace("+", "plus")
        sub = sub.rename(columns={"rmse": f"rmse_{key}", "r2": f"r2_{key}", "mae": f"mae_{key}"})
        merged = sub if merged is None else merged.merge(sub, on="heldout_subject", how="inner")
    if merged is None:
        raise RuntimeError("No fold rows to merge.")
    return merged.sort_values("heldout_subject").reset_index(drop=True)


def make_plot(summary_df: pd.DataFrame, png_name: str, pdf_name: str, title: str) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "figure.dpi": 160,
        }
    )

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    x = range(len(summary_df))
    bars = ax.bar(
        list(x),
        summary_df["rmse_mean_deg"],
        yerr=summary_df["rmse_sd_deg"],
        capsize=5,
        color=summary_df["color"],
        edgecolor="black",
        linewidth=0.7,
        alpha=0.95,
        error_kw={"elinewidth": 1.0, "ecolor": "#333333"},
    )

    ax.set_xticks(list(x))
    ax.set_xticklabels(summary_df["label"], rotation=20, ha="right")
    ax.set_ylabel("Clean LOSO RMSE (degrees)")
    ax.set_title(title)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)

    for bar, mean, sd in zip(bars, summary_df["rmse_mean_deg"], summary_df["rmse_sd_deg"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            mean + sd + 0.12,
            f"{mean:.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    note = "Error bars: SD across 18 LOSO folds"
    fig.text(0.99, 0.01, note, ha="right", va="bottom", fontsize=9, color="#444444")
    fig.tight_layout(rect=(0, 0.03, 1, 1))

    png_path = OUTPUT_DIR / png_name
    pdf_path = OUTPUT_DIR / pdf_name
    fig.savefig(png_path, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)


def make_per_subject_plot(merged_df: pd.DataFrame, labels: list[str], color_lookup: dict[str, str], png_name: str, title: str) -> None:
    import numpy as np

    fig, ax = plt.subplots(figsize=(15.5, 5.6))
    subjects = merged_df["heldout_subject"].tolist()
    x = np.arange(len(subjects))
    width = 0.12 if len(labels) >= 6 else 0.15
    offsets = np.linspace(-(len(labels) - 1) / 2, (len(labels) - 1) / 2, len(labels))

    for offset, label in zip(offsets, labels):
        key = label.lower().replace(" ", "_").replace("+", "plus")
        ax.bar(
            x + offset * width,
            merged_df[f"rmse_{key}"],
            width=width,
            label=label,
            color=color_lookup[label],
        )

    ax.set_xticks(x)
    ax.set_xticklabels(subjects, rotation=55, ha="right")
    ax.set_ylabel("Clean LOSO RMSE (degrees)")
    ax.set_title(title)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.legend(ncols=min(3, len(labels)), frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / png_name, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    five_summary_df = load_summary_rows(FIVE_MODEL_SPECS)
    five_fold_df = load_fold_level_rows(FIVE_MODEL_SPECS)
    five_labels = [spec["label"] for spec in FIVE_MODEL_SPECS]
    five_color_lookup = {spec["label"]: spec["color"] for spec in FIVE_MODEL_SPECS}
    five_merged = build_merged_per_subject_table(five_fold_df, five_labels)
    five_summary_df.drop(columns=["color"]).to_csv(OUTPUT_DIR / "clean_degree_rmse_five_models_summary.csv", index=False)
    five_fold_df.to_csv(OUTPUT_DIR / "clean_degree_rmse_five_models_fold_values.csv", index=False)
    five_merged.to_csv(OUTPUT_DIR / "clean_degree_rmse_five_models_per_subject.csv", index=False)
    make_plot(
        five_summary_df,
        "clean_degree_rmse_five_models.png",
        "clean_degree_rmse_five_models.pdf",
        "Clean LOSO RMSE in Degrees: baseline IMU vs four KD students",
    )
    make_per_subject_plot(
        five_merged,
        five_labels,
        five_color_lookup,
        "clean_degree_rmse_five_models_per_subject.png",
        "Clean LOSO RMSE per Subject: baseline IMU vs four KD students",
    )

    if Path(OPTIONAL_WIDE_BASELINE_SPEC["source"]).exists():
        six_specs = [FIVE_MODEL_SPECS[0], OPTIONAL_WIDE_BASELINE_SPEC, *FIVE_MODEL_SPECS[1:]]
        six_summary_df = load_summary_rows(six_specs)
        six_fold_df = load_fold_level_rows(six_specs)
        six_labels = [spec["label"] for spec in six_specs]
        six_color_lookup = {spec["label"]: spec["color"] for spec in six_specs}
        six_merged = build_merged_per_subject_table(six_fold_df, six_labels)
        six_summary_df.drop(columns=["color"]).to_csv(OUTPUT_DIR / "clean_degree_rmse_six_models_summary.csv", index=False)
        six_fold_df.to_csv(OUTPUT_DIR / "clean_degree_rmse_six_models_fold_values.csv", index=False)
        six_merged.to_csv(OUTPUT_DIR / "clean_degree_rmse_six_models_per_subject.csv", index=False)
        make_plot(
            six_summary_df,
            "clean_degree_rmse_six_models.png",
            "clean_degree_rmse_six_models.pdf",
            "Clean LOSO RMSE in Degrees: two baselines vs four KD students",
        )
        make_per_subject_plot(
            six_merged,
            six_labels,
            six_color_lookup,
            "clean_degree_rmse_six_models_per_subject.png",
            "Clean LOSO RMSE per Subject: two baselines vs four KD students",
        )


if __name__ == "__main__":
    main()
