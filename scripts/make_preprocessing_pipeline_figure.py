#!/usr/bin/env python3
"""Create a compact dissertation-quality preprocessing pipeline figure."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "results" / "figures"
PNG_PATH = OUTPUT_DIR / "preprocessing_pipeline_clean.png"
PDF_PATH = OUTPUT_DIR / "preprocessing_pipeline_clean.pdf"


def add_box(ax, x, y, w, h, title, lines, facecolor="#f7f7f7", edgecolor="#4f555d"):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        linewidth=1.0,
        facecolor=facecolor,
        edgecolor=edgecolor,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h * 0.70,
        title,
        ha="center",
        va="center",
        fontsize=10.0,
        fontweight="semibold",
        color="#20242a",
    )
    ax.text(
        x + w / 2,
        y + h * 0.34,
        "\n".join(lines),
        ha="center",
        va="center",
        fontsize=8.5,
        color="#424851",
        linespacing=1.35,
    )


def add_arrow(ax, x0, y0, x1, y1, color="#6b7280"):
    arrow = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle="-|>",
        mutation_scale=12,
        linewidth=1.2,
        color=color,
        shrinkA=3,
        shrinkB=3,
    )
    ax.add_patch(arrow)


def build_figure():
    fig, ax = plt.subplots(figsize=(10.5, 5.8), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    w = 0.24
    h = 0.20
    x_left = 0.06
    x_mid = 0.38
    x_right = 0.70
    y_top = 0.60
    y_bottom = 0.22

    add_box(
        ax,
        x_left,
        y_top,
        w,
        h,
        "Raw GAITEX Trial",
        [
            "IMU quaternion trajectories",
            "7 joint-angle trajectories",
        ],
    )
    add_box(
        ax,
        x_mid,
        y_top,
        w,
        h,
        "Alignment + Resampling",
        [
            "align + resample to 100 Hz",
        ],
    )
    add_box(
        ax,
        x_right,
        y_top,
        w,
        h,
        "Windowing",
        [
            "2.0 s windows, 0.5 s stride",
        ],
    )
    add_box(
        ax,
        x_left,
        y_bottom,
        w,
        h,
        "Windowed Tensors",
        [
            "input: 200x36, target: 200x7",
        ],
    )
    add_box(
        ax,
        x_mid,
        y_bottom,
        w,
        h,
        "LOSO Fold Split",
        [
            "LOSO: 1 test subject, rest train",
        ],
    )
    add_box(
        ax,
        x_right,
        y_bottom,
        w,
        h,
        "Training / Evaluation",
        [
            "train/val within fold, test on held-out",
        ],
    )

    add_arrow(ax, x_left + w, y_top + h / 2, x_mid, y_top + h / 2)
    add_arrow(ax, x_mid + w, y_top + h / 2, x_right, y_top + h / 2)
    add_arrow(ax, x_right + w / 2, y_top, x_left + w / 2, y_bottom + h)
    add_arrow(ax, x_left + w, y_bottom + h / 2, x_mid, y_bottom + h / 2)
    add_arrow(ax, x_mid + w, y_bottom + h / 2, x_right, y_bottom + h / 2)

    ax.text(
        0.5,
        0.92,
        "Preprocessing and Evaluation Pipeline for IMU-Based Joint-Angle Estimation",
        ha="center",
        va="center",
        fontsize=11.0,
        fontweight="semibold",
        color="#111418",
    )

    ax.text(
        0.5,
        0.08,
        "Phase 2 produces aligned window-level samples used consistently across LOSO training and evaluation.",
        ha="center",
        va="center",
        fontsize=8.2,
        color="#555c66",
    )

    return fig


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig = build_figure()
    fig.savefig(PNG_PATH, bbox_inches="tight", facecolor="white")
    fig.savefig(PDF_PATH, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(PNG_PATH)
    print(PDF_PATH)


if __name__ == "__main__":
    main()
