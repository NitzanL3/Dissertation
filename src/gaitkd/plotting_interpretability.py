"""Plotting helpers for interpretability analysis."""
from __future__ import annotations

from typing import Iterable, List, Optional, Tuple

import numpy as np
import matplotlib
import matplotlib.pyplot as plt


def _apply_style() -> None:
    matplotlib.rcParams.update(
        {
            "font.size": 12,
            "axes.titlesize": 14,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
            "figure.dpi": 120,
        }
    )


def plot_channel_importance_bar(
    channel_names: List[str],
    channel_scores: np.ndarray,
    sensor_names: List[str],
    sensor_scores: np.ndarray,
    out_path: str,
    top_k: int = 15,
) -> None:
    _apply_style()
    top_k = min(top_k, len(channel_names))
    order = np.argsort(channel_scores)[::-1][:top_k]
    ch_names = [channel_names[i] for i in order]
    ch_scores = channel_scores[order]

    sens_order = np.argsort(sensor_scores)[::-1]
    sens_names = [sensor_names[i] for i in sens_order]
    sens_scores = sensor_scores[sens_order]

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    ax = axes[0]
    ax.barh(range(top_k), ch_scores[::-1], color="#3b6ea8")
    ax.set_yticks(range(top_k))
    ax.set_yticklabels(ch_names[::-1])
    ax.set_title("Top Channel Importance")
    ax.set_xlabel("Mean |attribution|")

    ax = axes[1]
    ax.barh(range(len(sens_names)), sens_scores[::-1], color="#6a994e")
    ax.set_yticks(range(len(sens_names)))
    ax.set_yticklabels(sens_names[::-1])
    ax.set_title("Sensor Group Importance")
    ax.set_xlabel("Summed |attribution|")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_time_importance_curve(
    time_values: np.ndarray,
    out_path: str,
    time_axis: Optional[np.ndarray] = None,
    segments: Optional[List[Tuple[float, float, str]]] = None,
) -> None:
    _apply_style()
    if time_axis is None:
        time_axis = np.linspace(0.0, 100.0, len(time_values))

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(time_axis, time_values, color="#22223b", linewidth=2)
    ax.set_xlabel("Window Time (% of window)")
    ax.set_ylabel("Mean |attribution|")
    ax.set_title("Time Importance")
    if segments:
        for start, end, label in segments:
            ax.axvspan(start, end, color="#f2e9e4", alpha=0.6)
            ax.text((start + end) / 2, ax.get_ylim()[1] * 0.9, label, ha="center", va="top")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_time_channel_heatmap(
    heatmap: np.ndarray,
    channel_names: List[str],
    out_path: str,
    top_k: Optional[int] = None,
) -> None:
    _apply_style()
    data = heatmap
    labels = channel_names
    if top_k is not None and top_k < len(channel_names):
        scores = heatmap.mean(axis=0)
        order = np.argsort(scores)[::-1][:top_k]
        data = heatmap[:, order]
        labels = [channel_names[i] for i in order]

    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(data.T, aspect="auto", origin="lower", cmap="viridis")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Time (index)")
    ax.set_title("Time x Channel Attribution")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_joint_importance(
    joint_name: str,
    channel_names: List[str],
    channel_scores: np.ndarray,
    out_path: str,
    top_k: int = 12,
) -> None:
    _apply_style()
    top_k = min(top_k, len(channel_names))
    order = np.argsort(channel_scores)[::-1][:top_k]
    names = [channel_names[i] for i in order]
    scores = channel_scores[order]

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.barh(range(top_k), scores[::-1], color="#bc6c25")
    ax.set_yticks(range(top_k))
    ax.set_yticklabels(names[::-1])
    ax.set_xlabel("Mean |attribution|")
    ax.set_title(f"{joint_name}: Top Channels")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_example_window(
    time_axis: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    time_importance: np.ndarray,
    joint_names: List[str],
    out_path: str,
) -> None:
    _apply_style()
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    ax = axes[0]
    for j, name in enumerate(joint_names):
        ax.plot(time_axis, y_true[:, j], linewidth=1.5, label=f"{name} GT")
        ax.plot(time_axis, y_pred[:, j], linestyle="--", linewidth=1.2, label=f"{name} Pred")
    ax.set_ylabel("Angle (deg)")
    ax.set_title("Ground Truth vs Prediction")
    ax.legend(ncol=2, fontsize=7, frameon=False)

    ax = axes[1]
    ax.plot(time_axis, time_importance, color="#1b4332", linewidth=2)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Mean |attribution|")
    ax.set_title("Time Importance (window)")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
