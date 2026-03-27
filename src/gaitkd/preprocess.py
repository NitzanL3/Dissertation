"""Preprocessing utilities: resampling, filtering, alignment, normalization."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import logging

import numpy as np
import pandas as pd

try:
    from scipy.signal import butter, filtfilt  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    butter = None
    filtfilt = None


@dataclass
class AlignmentInfo:
    status: str
    imu_start: Optional[float] = None
    imu_end: Optional[float] = None
    angles_start: Optional[float] = None
    angles_end: Optional[float] = None
    overlap: Optional[float] = None
    start_offset: Optional[float] = None
    end_offset: Optional[float] = None


def estimate_sample_rate(time: np.ndarray) -> Optional[float]:
    """Estimate sample rate from a time vector."""
    if time.size < 2:
        return None
    t = np.sort(time.astype(float))
    dt = np.diff(t)
    dt = dt[dt > 0]
    if dt.size == 0:
        return None
    median_dt = float(np.median(dt))
    if median_dt <= 0:
        return None
    return 1.0 / median_dt


def align_and_trim(
    imu: pd.DataFrame,
    angles: pd.DataFrame,
    max_start_offset: float,
    max_end_offset: float,
    allow_trim: bool,
) -> Tuple[pd.DataFrame, pd.DataFrame, AlignmentInfo]:
    """Align IMU and angles by overlapping time interval."""
    info = AlignmentInfo(status="ok")
    if "time" not in imu.columns or "time" not in angles.columns:
        return imu, angles, AlignmentInfo(status="no_time")

    imu = _sort_and_dedup(imu)
    angles = _sort_and_dedup(angles)

    imu_time = pd.to_numeric(imu["time"], errors="coerce").dropna()
    ang_time = pd.to_numeric(angles["time"], errors="coerce").dropna()
    if imu_time.empty or ang_time.empty:
        return imu, angles, AlignmentInfo(status="empty_time")

    imu_start, imu_end = float(imu_time.iloc[0]), float(imu_time.iloc[-1])
    ang_start, ang_end = float(ang_time.iloc[0]), float(ang_time.iloc[-1])
    overlap_start = max(imu_start, ang_start)
    overlap_end = min(imu_end, ang_end)
    overlap = max(0.0, overlap_end - overlap_start)

    info.imu_start = imu_start
    info.imu_end = imu_end
    info.angles_start = ang_start
    info.angles_end = ang_end
    info.overlap = overlap
    info.start_offset = ang_start - imu_start
    info.end_offset = ang_end - imu_end

    if overlap <= 0:
        return imu, angles, AlignmentInfo(status="no_overlap")

    if abs(info.start_offset) > max_start_offset or abs(info.end_offset) > max_end_offset:
        info.status = "offset_exceeds"
        if not allow_trim:
            return imu, angles, info

    if allow_trim:
        imu = imu[(imu["time"] >= overlap_start) & (imu["time"] <= overlap_end)].reset_index(drop=True)
        angles = angles[(angles["time"] >= overlap_start) & (angles["time"] <= overlap_end)].reset_index(drop=True)

    return imu, angles, info


def resample_to_hz(df: pd.DataFrame, target_hz: float) -> pd.DataFrame:
    """Resample dataframe to a target frequency using linear interpolation."""
    if "time" not in df.columns:
        return df
    df = _sort_and_dedup(df)
    t = pd.to_numeric(df["time"], errors="coerce").values
    if len(t) < 2:
        return df
    t0, t1 = float(np.nanmin(t)), float(np.nanmax(t))
    if t1 <= t0:
        return df
    dt = 1.0 / target_hz
    new_time = np.arange(t0, t1 + 1e-9, dt)

    out = {"time": new_time}
    for col in df.columns:
        if col == "time":
            continue
        series = pd.to_numeric(df[col], errors="coerce").values
        if np.all(np.isnan(series)):
            out[col] = np.full_like(new_time, np.nan, dtype=float)
            continue
        out[col] = np.interp(new_time, t, np.nan_to_num(series, nan=np.nanmean(series)))
    resampled = pd.DataFrame(out)
    if resampled.isna().any().any():
        resampled = resampled.fillna(method="ffill").fillna(method="bfill")
    return resampled


def _sort_and_dedup(df: pd.DataFrame) -> pd.DataFrame:
    """Sort by time and drop duplicate timestamps."""
    if "time" not in df.columns:
        return df
    tmp = df.copy()
    tmp["time"] = pd.to_numeric(tmp["time"], errors="coerce")
    tmp = tmp.dropna(subset=["time"])
    tmp = tmp.sort_values("time")
    tmp = tmp.drop_duplicates(subset=["time"], keep="first").reset_index(drop=True)
    return tmp


def apply_lowpass(data: np.ndarray, fs: float, cutoff: float, order: int) -> np.ndarray:
    """Apply a Butterworth low-pass filter to data if scipy is available."""
    if butter is None or filtfilt is None:
        logging.warning("scipy not available; skipping low-pass filtering")
        return data
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype="low", analog=False)
    return filtfilt(b, a, data, axis=0)


def compute_normalisation_stats(data: np.ndarray, mode: str) -> Dict[str, np.ndarray]:
    """Compute normalization statistics for a data array."""
    if mode == "zscore":
        mean = np.nanmean(data, axis=0)
        std = np.nanstd(data, axis=0)
        std[std == 0] = 1.0
        return {"mean": mean, "std": std}
    if mode == "robust":
        median = np.nanmedian(data, axis=0)
        q1 = np.nanpercentile(data, 25, axis=0)
        q3 = np.nanpercentile(data, 75, axis=0)
        iqr = q3 - q1
        iqr[iqr == 0] = 1.0
        return {"median": median, "iqr": iqr}
    return {}


def apply_normalisation(data: np.ndarray, stats: Dict[str, np.ndarray], mode: str) -> np.ndarray:
    """Apply normalization stats to data."""
    if mode == "zscore":
        return (data - stats["mean"]) / stats["std"]
    if mode == "robust":
        return (data - stats["median"]) / stats["iqr"]
    return data
