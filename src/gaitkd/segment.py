"""Segmentation utilities for fixed windows or gait cycles."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


def fixed_windows(
    time: np.ndarray,
    imu: np.ndarray,
    angles: np.ndarray,
    window_seconds: float,
    hop_seconds: float,
    fs: float,
    min_window_seconds: float,
    pad_mode: str,
    drop_incomplete: bool,
) -> List[Dict[str, np.ndarray]]:
    """Generate fixed-length overlapping windows."""
    win = int(round(window_seconds * fs))
    hop = int(round(hop_seconds * fs))
    min_len = int(round(min_window_seconds * fs))
    windows: List[Dict[str, np.ndarray]] = []

    if win <= 0 or hop <= 0:
        return windows

    n = imu.shape[0]
    for start in range(0, n, hop):
        end = start + win
        if end <= n:
            windows.append(
                {
                    "time": time[start:end],
                    "imu": imu[start:end],
                    "angles": angles[start:end],
                    "start_idx": start,
                    "end_idx": end,
                }
            )
        else:
            remaining = n - start
            if remaining < min_len:
                if drop_incomplete:
                    break
                continue
            if drop_incomplete:
                break
            pad_len = win - remaining
            if pad_mode == "edge":
                imu_pad = np.pad(imu[start:n], ((0, pad_len), (0, 0)), mode="edge")
                ang_pad = np.pad(angles[start:n], ((0, pad_len), (0, 0)), mode="edge")
                time_pad = np.pad(time[start:n], (0, pad_len), mode="edge")
            elif pad_mode == "reflect":
                imu_pad = np.pad(imu[start:n], ((0, pad_len), (0, 0)), mode="reflect")
                ang_pad = np.pad(angles[start:n], ((0, pad_len), (0, 0)), mode="reflect")
                time_pad = np.pad(time[start:n], (0, pad_len), mode="reflect")
            else:
                imu_pad = np.pad(imu[start:n], ((0, pad_len), (0, 0)), mode="constant")
                ang_pad = np.pad(angles[start:n], ((0, pad_len), (0, 0)), mode="constant")
                time_pad = np.pad(time[start:n], (0, pad_len), mode="constant")
            windows.append(
                {
                    "time": time_pad,
                    "imu": imu_pad,
                    "angles": ang_pad,
                    "start_idx": start,
                    "end_idx": start + win,
                }
            )
    return windows


def label_window(
    window_start: float,
    window_end: float,
    labels_df: Optional[pd.DataFrame],
) -> Optional[str]:
    """Assign a label string to a window based on overlap or midpoint."""
    if labels_df is None or labels_df.empty:
        return None
    if {"label_alias", "start_time", "end_time"}.issubset(labels_df.columns):
        midpoint = (window_start + window_end) / 2.0
        hits = labels_df[(labels_df["start_time"] <= midpoint) & (labels_df["end_time"] >= midpoint)]
        if not hits.empty:
            return str(hits.iloc[0]["label_alias"])
        overlaps = labels_df[(labels_df["start_time"] < window_end) & (labels_df["end_time"] > window_start)]
        if not overlaps.empty:
            return str(overlaps.iloc[0]["label_alias"])
    return None
