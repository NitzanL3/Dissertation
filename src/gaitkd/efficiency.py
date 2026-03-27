"""Efficiency and deployment helper utilities for Phase 9."""
from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Return (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return int(total), int(trainable)


def estimate_model_size(total_params: int) -> Dict[str, float]:
    """Return model size estimates for FP32 and INT8."""
    fp32_bytes = int(total_params) * 4
    int8_bytes = int(total_params)
    mib = float(1024 ** 2)
    return {
        "size_fp32_bytes": float(fp32_bytes),
        "size_fp32_mb": float(fp32_bytes / mib),
        "size_int8_bytes": float(int8_bytes),
        "size_int8_mb": float(int8_bytes / mib),
    }


def checkpoint_file_size(path: str | None) -> Dict[str, float | None]:
    """Return checkpoint file size in bytes/MB if path exists."""
    if not path:
        return {"checkpoint_size_bytes": None, "checkpoint_size_mb": None}
    if not os.path.exists(path):
        return {"checkpoint_size_bytes": None, "checkpoint_size_mb": None}
    sz = os.path.getsize(path)
    return {
        "checkpoint_size_bytes": float(sz),
        "checkpoint_size_mb": float(sz / (1024 ** 2)),
    }


def deterministic_window_subset(
    manifest_df: pd.DataFrame,
    n_windows: int,
    sort_cols: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Select deterministic subset of windows by sorted order."""
    if sort_cols is None:
        sort_cols = ("subject_id", "trial_id", "window_idx", "path")
    used_cols = [c for c in sort_cols if c in manifest_df.columns]
    if not used_cols:
        used_cols = ["path"] if "path" in manifest_df.columns else list(manifest_df.columns)
    out = manifest_df.sort_values(used_cols).reset_index(drop=True)
    return out.head(int(n_windows)).copy()


def load_window_arrays(
    subset_df: pd.DataFrame,
    base_dir: str,
) -> Dict[str, Any]:
    """Load IMU and angle arrays from subset rows."""
    imu_list: List[np.ndarray] = []
    ang_list: List[np.ndarray] = []
    rows_kept: List[Dict[str, Any]] = []
    skipped = 0
    for _, row in subset_df.iterrows():
        rel = str(row["path"])
        p = os.path.join(base_dir, rel)
        try:
            npz = np.load(p, allow_pickle=True)
        except Exception:
            skipped += 1
            continue
        if "imu" not in npz or "angles" not in npz:
            skipped += 1
            continue
        imu = np.asarray(npz["imu"], dtype=np.float32)
        ang = np.asarray(npz["angles"], dtype=np.float32)
        if imu.ndim != 2 or ang.ndim != 2:
            skipped += 1
            continue
        imu_list.append(imu)
        ang_list.append(ang)
        rows_kept.append(dict(row))
    if not imu_list:
        raise ValueError("No valid windows could be loaded for benchmarking.")
    imu_arr = np.stack(imu_list, axis=0)
    ang_arr = np.stack(ang_list, axis=0)
    return {
        "imu": imu_arr,
        "angles": ang_arr,
        "rows": rows_kept,
        "n_kept": len(rows_kept),
        "n_skipped": skipped,
    }


def _iter_batch(pool: torch.Tensor, start_idx: int, batch_size: int) -> torch.Tensor:
    """Return deterministic cyclic batch from pool."""
    n = int(pool.shape[0])
    if n <= 0:
        raise ValueError("Input pool is empty.")
    if batch_size <= n:
        end = start_idx + batch_size
        if end <= n:
            return pool[start_idx:end]
        first = pool[start_idx:]
        second = pool[: end - n]
        return torch.cat([first, second], dim=0)
    reps = int(np.ceil(batch_size / n))
    expanded = torch.cat([pool] * reps, dim=0)
    return expanded[:batch_size]


def benchmark_latency(
    model: nn.Module,
    input_pool: torch.Tensor,
    device: torch.device,
    batch_size: int,
    warmup_iters: int,
    timed_iters: int,
    use_amp: bool = False,
) -> List[Dict[str, float]]:
    """Benchmark latency and return per-iteration rows."""
    model.eval()
    input_pool = input_pool.to(device)
    use_cuda_amp = bool(use_amp and device.type == "cuda")
    idx = 0

    with torch.no_grad():
        for _ in range(int(warmup_iters)):
            x = _iter_batch(input_pool, idx, int(batch_size))
            idx = (idx + int(batch_size)) % int(input_pool.shape[0])
            if use_cuda_amp:
                with torch.cuda.amp.autocast():
                    _ = model(x)
            else:
                _ = model(x)

        rows: List[Dict[str, float]] = []
        for i in range(int(timed_iters)):
            x = _iter_batch(input_pool, idx, int(batch_size))
            idx = (idx + int(batch_size)) % int(input_pool.shape[0])
            if device.type == "cuda":
                torch.cuda.synchronize(device=device)
            t0 = time.perf_counter()
            if use_cuda_amp:
                with torch.cuda.amp.autocast():
                    _ = model(x)
            else:
                _ = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize(device=device)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            rows.append(
                {
                    "iter_idx": float(i),
                    "elapsed_ms": float(elapsed_ms),
                    "windows_processed": float(batch_size),
                }
            )
    return rows


def summarize_latency(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate latency rows by model/device/batch_size."""
    if raw_df.empty:
        return pd.DataFrame()
    df = raw_df.copy()
    df["ms_per_window"] = df["elapsed_ms"] / df["windows_processed"]
    group_cols = ["model_name", "device", "batch_size", "use_amp"]
    rows = []
    for keys, g in df.groupby(group_cols, dropna=False):
        model_name, device, batch_size, use_amp = keys
        elapsed = g["elapsed_ms"].to_numpy(dtype=np.float64)
        per_window = g["ms_per_window"].to_numpy(dtype=np.float64)
        med_batch = float(np.median(elapsed))
        p95_batch = float(np.percentile(elapsed, 95))
        med_win = float(np.median(per_window))
        p95_win = float(np.percentile(per_window, 95))
        throughput = float(1000.0 / med_win) if med_win > 0 else float("inf")
        rows.append(
            {
                "model_name": model_name,
                "device": device,
                "batch_size": int(batch_size),
                "use_amp": bool(use_amp),
                "median_ms_per_batch": med_batch,
                "p95_ms_per_batch": p95_batch,
                "median_ms_per_window": med_win,
                "p95_ms_per_window": p95_win,
                "throughput_windows_per_sec": throughput,
            }
        )
    return pd.DataFrame(rows)


def compute_ms_per_second_data(
    median_ms_per_window: float,
    sample_rate_hz: float,
    stride_samples: int,
) -> float:
    """Compute ms of inference required per second of incoming data."""
    if stride_samples <= 0:
        raise ValueError("stride_samples must be > 0")
    return float(median_ms_per_window * (float(sample_rate_hz) / float(stride_samples)))


def infer_window_and_stride(
    manifest_df: pd.DataFrame,
    phase2_cfg: Dict[str, Any] | None,
    default_sample_rate_hz: float,
) -> Dict[str, Any]:
    """Infer window length and stride from manifest/config."""
    sample_rate_hz = float(default_sample_rate_hz)
    if phase2_cfg is not None:
        sample_rate_hz = float(phase2_cfg.get("resample_hz", sample_rate_hz))

    t_samples = None
    if "n_samples" in manifest_df.columns:
        nvals = manifest_df["n_samples"].dropna().astype(int).unique().tolist()
        if len(nvals) == 1:
            t_samples = int(nvals[0])

    stride_samples = None
    stride_source = "assumed_non_overlap"
    assumption = None
    if phase2_cfg is not None:
        seg = phase2_cfg.get("segmentation", {}) or {}
        hop_seconds = seg.get("hop_seconds")
        if hop_seconds is not None:
            stride_samples = int(round(float(hop_seconds) * sample_rate_hz))
            stride_source = "phase2_config.segmentation.hop_seconds"

    if stride_samples is None and t_samples is not None:
        stride_samples = int(t_samples)
        assumption = "stride not found; assuming non-overlapping windows (S=T)"

    return {
        "sample_rate_hz": float(sample_rate_hz),
        "window_length_samples": int(t_samples) if t_samples is not None else None,
        "stride_samples": int(stride_samples) if stride_samples is not None else None,
        "stride_source": stride_source,
        "stride_assumption": assumption,
    }


def load_yaml_if_exists(path: str | None) -> Dict[str, Any] | None:
    """Load YAML if path exists; otherwise return None."""
    if not path:
        return None
    if not os.path.exists(path):
        return None
    try:
        import yaml  # type: ignore
    except Exception:
        return None
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def hardware_info() -> Dict[str, Any]:
    """Collect lightweight hardware/runtime metadata."""
    cpu_name = platform.processor() or platform.machine()
    if platform.system().lower() == "darwin":
        try:
            cpu_name = (
                subprocess.check_output(
                    ["sysctl", "-n", "machdep.cpu.brand_string"],
                    text=True,
                    stderr=subprocess.STDOUT,
                )
                .strip()
                or cpu_name
            )
        except Exception:
            pass
    info: Dict[str, Any] = {
        "platform": platform.platform(),
        "cpu": cpu_name,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
    }
    if torch.cuda.is_available():
        try:
            info["cuda_device_name"] = torch.cuda.get_device_name(0)
        except Exception:
            info["cuda_device_name"] = "unknown"
    return info


def parse_joint_names(series: Iterable[Any]) -> List[str]:
    """Parse and validate manifest joint_names from a pandas series."""
    parsed: set[Tuple[str, ...]] = set()
    for value in series:
        if isinstance(value, str):
            try:
                loaded = json.loads(value)
                if isinstance(loaded, list):
                    parsed.add(tuple(str(v) for v in loaded))
                    continue
            except json.JSONDecodeError:
                parsed.add((value,))
                continue
        if isinstance(value, list):
            parsed.add(tuple(str(v) for v in value))
        elif value is not None and not (isinstance(value, float) and np.isnan(value)):
            parsed.add((str(value),))
    if len(parsed) != 1:
        raise ValueError(f"Inconsistent joint_names in manifest: {sorted(parsed)}")
    return list(parsed.pop())
