#!/usr/bin/env python3
"""Phase 1: GAITEX dataset audit (discovery, sanity checks, plots)."""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import random
import re
import sys
import time
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    import yaml  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    yaml = None

try:
    from scipy.io import loadmat  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    loadmat = None

# Ensure local src/ is importable when running as a script.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, os.pardir))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from gaitkd.run_tracking import (
    build_run_context,
    resolve_repo_root,
    snapshot_config,
    update_figure_catalog,
    update_results_summary,
    write_command,
    write_git_commit,
    write_metrics_json,
)


DEFAULT_CONFIG_PATH = "./configs/phase1.yaml"


@dataclass
class TrialRecord:
    subject_id: str
    trial_id: str
    root_dir: str
    files: List[str] = field(default_factory=list)
    modalities: Dict[str, List[str]] = field(default_factory=dict)


@dataclass
class ExampleTrial:
    subject_id: str
    trial_id: str
    imu_file: Optional[str] = None
    joint_file: Optional[str] = None
    marker_file: Optional[str] = None
    label_file: Optional[str] = None


def load_yaml_config(path: str) -> Dict[str, Any]:
    """Load YAML config with a minimal fallback parser."""
    if yaml is not None:
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    # Minimal fallback parser for simple YAML
    config: Dict[str, Any] = {}
    current_map = config
    stack: List[Tuple[int, Dict[str, Any]]] = [(0, config)]
    with open(path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.rstrip()
            if not line or line.lstrip().startswith("#"):
                continue
            indent = len(line) - len(line.lstrip(" "))
            key_value = line.strip()
            if key_value.startswith("-"):
                item = key_value[1:].strip()
                if isinstance(current_map, list):
                    current_map.append(_coerce_scalar(item))
                continue
            if ":" not in key_value:
                continue
            key, value = key_value.split(":", 1)
            key = key.strip()
            value = value.strip()
            while stack and indent < stack[-1][0]:
                stack.pop()
            current_map = stack[-1][1]
            if value == "":
                new_map: Dict[str, Any] = {}
                current_map[key] = new_map
                stack.append((indent + 1, new_map))
            else:
                current_map[key] = _coerce_scalar(value)
    return config


def _coerce_scalar(value: str) -> Any:
    """Coerce YAML scalar strings into Python types."""
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    if value.lower() in {"null", "none"}:
        return None
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        return [
            _coerce_scalar(v.strip()) for v in inner.split(",") if v.strip()
        ]
    try:
        if "." in value:
            return float(value)
        return int(value)
    except ValueError:
        return value


def setup_logging(output_dir: str, level: str, run_dir: str | None = None) -> None:
    """Configure logging to file and stdout."""
    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(output_dir, "phase1.log")
    handlers = [
        logging.FileHandler(log_path, mode="w", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ]
    if run_dir:
        handlers.append(logging.FileHandler(os.path.join(run_dir, "logs.txt"), mode="w", encoding="utf-8"))
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=handlers,
    )


def list_subject_dirs(data_root: str) -> List[str]:
    """List top-level subject directories under the data root."""
    try:
        entries = [
            d
            for d in os.listdir(data_root)
            if os.path.isdir(os.path.join(data_root, d)) and not d.startswith(".")
        ]
    except Exception:
        return []
    return sorted(entries)


def is_joint_angle_file(path: str) -> bool:
    """Heuristically identify joint angle files."""
    name = os.path.basename(path).lower()
    parent = os.path.basename(os.path.dirname(path)).lower()
    if os.path.splitext(name)[1].lower() not in {".mot", ".sto", ".csv", ".txt"}:
        return False
    keywords = ["ik", "inverse_kinematics", "joint_angles", "kinematics"]
    if any(k in name for k in keywords) or any(k in parent for k in keywords):
        return True
    if name.endswith(".mot") or name.endswith(".sto"):
        return True
    return False


def detect_modalities(path: str) -> List[str]:
    """Infer modality types from a file path."""
    name = os.path.basename(path).lower()
    modalities = []
    if any(k in name for k in ["imu", "inertial", "xsens"]):
        modalities.append("imu")
    if any(k in name for k in ["marker", "mocap", "vicon", "trajectory", "trc", "c3d"]):
        modalities.append("markers")
    if is_joint_angle_file(path):
        modalities.append("joint_angles")
    if any(k in name for k in ["timestamps_", "label", "class", "annotation", "event"]):
        modalities.append("labels")
    return modalities


def safe_relpath(path: str, root: str) -> str:
    """Compute a safe relative path with fallback."""
    try:
        return os.path.relpath(path, root)
    except Exception:
        return path


def build_index(data_root: str, max_subjects: int) -> Tuple[Dict[str, Any], Dict[str, TrialRecord]]:
    """Scan dataset folders and build a subject/trial index."""
    index: Dict[str, Any] = {
        "data_root": data_root,
        "scanned_at": datetime.utcnow().isoformat() + "Z",
        "subjects": {},
        "file_types": {},
    }
    trials: Dict[str, TrialRecord] = {}
    subjects = list_subject_dirs(data_root)[:max_subjects]
    for subject_id in subjects:
        subject_root = os.path.join(data_root, subject_id)
        index["subjects"].setdefault(subject_id, {"trials": {}})
        for root, _, files in os.walk(subject_root):
            for fname in files:
                full_path = os.path.join(root, fname)
                rel_path = safe_relpath(full_path, data_root)
                ext = os.path.splitext(fname)[1].lower()
                index["file_types"].setdefault(ext or "<no_ext>", 0)
                index["file_types"][ext or "<no_ext>"] += 1

                parts = [p for p in rel_path.split(os.sep) if p]
                if len(parts) >= 2:
                    trial_id = parts[1]
                else:
                    trial_id = "root"
                key = f"{subject_id}::{trial_id}"
                if key not in trials:
                    trials[key] = TrialRecord(
                        subject_id=subject_id,
                        trial_id=trial_id,
                        root_dir=os.path.dirname(full_path),
                    )
                trials[key].files.append(full_path)

                modalities = detect_modalities(full_path)
                if modalities:
                    for mod in modalities:
                        trials[key].modalities.setdefault(mod, []).append(full_path)

                subject_entry = index["subjects"][subject_id]
                trial_entry = subject_entry["trials"].setdefault(
                    trial_id, {"files": []}
                )
                trial_entry["files"].append(rel_path)

    return index, trials


def pick_example_trials(
   
    trials: Dict[str, TrialRecord],
    n_subjects: int,
    n_trials_per_subject: int,
    seed: int,
) -> List[ExampleTrial]:
    """Select example trials for detailed loading/plots."""
    rng = random.Random(seed)
    subjects = {}
    for trial in trials.values():
        subjects.setdefault(trial.subject_id, []).append(trial)

    subject_ids = list(subjects.keys())
    rng.shuffle(subject_ids)
    chosen_subjects = subject_ids[:n_subjects]
    examples: List[ExampleTrial] = []
    for subject_id in chosen_subjects:
        subject_trials = subjects[subject_id]
        rng.shuffle(subject_trials)
        for trial in subject_trials[:n_trials_per_subject]:
            examples.append(
                ExampleTrial(
                    subject_id=trial.subject_id,
                    trial_id=trial.trial_id,
                    imu_file=pick_preferred_file(
                        trial.modalities.get("imu"),
                        prefer=["xsens_imu_data"],
                        avoid=["segment_registered"],
                    ),
                    joint_file=pick_preferred_file(
                        trial.modalities.get("joint_angles"),
                        prefer=["ik", "inverse_kinematics", "joint_angles"],
                        avoid=["results_scaling"],
                    ),
                    marker_file=pick_preferred_file(
                        trial.modalities.get("markers"),
                        prefer=["marker_data", "trc", "mocap"],
                        avoid=[],
                    ),
                    label_file=pick_preferred_file(
                        trial.modalities.get("labels"),
                        prefer=["label", "annotation", "event"],
                        avoid=[],
                    ),
                )
            )
    return examples


def pick_preferred_file(
    paths: Optional[List[str]], prefer: List[str], avoid: List[str]
) -> Optional[str]:
    """Choose the best file among candidates by heuristics."""
    if not paths:
        return None
    scored = []
    for path in paths:
        name = path.lower()
        score = 0
        if any(k in name for k in prefer):
            score += 10
        if any(k in name for k in avoid):
            score -= 10
        size = os.path.getsize(path) if os.path.exists(path) else 0
        scored.append((score, size, path))
    scored.sort(key=lambda x: (-x[0], -x[1]))
    return scored[0][2]


def read_csv_flexible(path: str) -> Optional[pd.DataFrame]:
    """Load delimited text with pandas autodetection."""
    try:
        return pd.read_csv(path, sep=None, engine="python")
    except TypeError:
        try:
            return pd.read_csv(path, sep=None, engine="python", on_bad_lines="skip")
        except Exception:
            return None
    except Exception:
        return None


def read_opensim_table(path: str) -> Optional[pd.DataFrame]:
    """Parse OpenSim .mot/.sto tables."""
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()
    except Exception:
        return None

    endheader_idx = None
    for i, line in enumerate(lines):
        if line.strip().lower() == "endheader":
            endheader_idx = i
            break

    start_idx = endheader_idx + 1 if endheader_idx is not None else 0
    header_idx = None
    data_start_idx = None
    for i in range(start_idx, len(lines)):
        tokens = lines[i].strip().split()
        if not tokens:
            continue
        if tokens[0].lower() == "time":
            header_idx = i
            break
        if any(not _is_float(tok) for tok in tokens):
            header_idx = i
            break
        if data_start_idx is None and all(_is_float(tok) for tok in tokens):
            data_start_idx = i
            break

    if header_idx is not None:
        try:
            return pd.read_csv(
                path,
                sep=r"\s+",
                header=0,
                skiprows=header_idx,
            )
        except Exception:
            return None

    if data_start_idx is not None:
        try:
            df = pd.read_csv(
                path,
                sep=r"\s+",
                header=None,
                skiprows=data_start_idx,
            )
        except Exception:
            return None
        df.columns = [f"col_{i}" for i in range(df.shape[1])]
        return df

    return None


def load_table(path: str) -> Optional[pd.DataFrame]:
    """Load numeric tables from supported formats."""
    ext = os.path.splitext(path)[1].lower()
    if ext in {".csv", ".tsv", ".txt"}:
        return read_csv_flexible(path)
    if ext in {".npy", ".npz"}:
        try:
            data = np.load(path, allow_pickle=False)
            if isinstance(data, np.lib.npyio.NpzFile):
                keys = list(data.keys())
                if not keys:
                    return None
                array = data[keys[0]]
            else:
                array = data
            array = np.asarray(array)
            if array.ndim == 1:
                array = array.reshape(-1, 1)
            columns = [f"col_{i}" for i in range(array.shape[1])]
            return pd.DataFrame(array, columns=columns)
        except Exception:
            return None
    if ext in {".mat"}:
        if loadmat is None:
            logging.warning("scipy not installed; cannot read MAT file: %s", path)
            return None
        try:
            mat = loadmat(path)
        except Exception:
            return None
        candidates = [
            (k, v) for k, v in mat.items() if not k.startswith("__")
        ]
        if not candidates:
            return None
        key, array = sorted(candidates, key=lambda kv: np.size(kv[1]))[-1]
        array = np.asarray(array)
        if array.ndim == 1:
            array = array.reshape(-1, 1)
        columns = [f"{key}_{i}" for i in range(array.shape[1])]
        return pd.DataFrame(array, columns=columns)
    if ext in {".mot", ".sto"}:
        return read_opensim_table(path)
    return None


def load_label_file(path: str) -> Tuple[Optional[pd.DataFrame], List[str]]:
    """Load label data from JSON, timestamps CSV, or tables."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".json":
        try:
            with open(path, "r", encoding="utf-8") as f:
                payload = json.load(f)
        except Exception:
            return None, []
        df, labels = parse_label_payload(payload)
        return df, labels
    if ext == ".csv" and os.path.basename(path).lower().startswith("timestamps_"):
        df = parse_timestamps_csv(path)
        labels = df["label_alias"].dropna().astype(str).unique().tolist() if df is not None else []
        return df, labels
    df = load_table(path)
    if df is None:
        return None, []
    labels = []
    for col in df.columns:
        if col.lower() in {"label", "class", "event"}:
            labels = [str(v) for v in df[col].dropna().unique()]
            break
    return df, labels


def parse_label_payload(payload: Any) -> Tuple[Optional[pd.DataFrame], List[str]]:
    """Parse generic JSON label payloads."""
    if isinstance(payload, dict):
        for key in ["labels", "annotations", "events", "segments"]:
            if key in payload and isinstance(payload[key], list):
                items = payload[key]
                if items and isinstance(items[0], dict):
                    return pd.DataFrame(items), _labels_from_items(items)
                return None, [str(v) for v in items]
        for key in ["label", "class", "event"]:
            if key in payload:
                return None, [str(payload[key])]
        return None, []
    if isinstance(payload, list):
        if payload and isinstance(payload[0], dict):
            return pd.DataFrame(payload), _labels_from_items(payload)
        return None, [str(v) for v in payload]
    return None, []


def _labels_from_items(items: List[Dict[str, Any]]) -> List[str]:
    """Extract label strings from dict items."""
    labels = []
    for item in items:
        for key in ["label", "class", "event", "name"]:
            if key in item:
                labels.append(str(item[key]))
                break
    return labels


def parse_timestamps_csv(path: str) -> Optional[pd.DataFrame]:
    """Parse GAITEX timestamps CSV (long or wide)."""
    try:
        df = pd.read_csv(path)
    except Exception:
        return None
    cols = {c.lower(): c for c in df.columns}

    label_col = None
    for candidate in ["label", "label_alias", "class", "event"]:
        if candidate in cols:
            label_col = cols[candidate]
            break

    def _best_time_col(kind: str) -> Optional[str]:
        # Prefer columns that mention segment + kind, then kind + time, then kind only.
        best = None
        for key, orig in cols.items():
            if kind in key and "segment" in key:
                return orig
            if kind in key and "time" in key:
                best = orig
        if best is not None:
            return best
        for key, orig in cols.items():
            if kind in key:
                return orig
        return None

    start_col = _best_time_col("start")
    end_col = _best_time_col("end")

    # Long format (label column + start/end columns)
    if label_col and start_col and end_col:
        out = pd.DataFrame(
            {
                "label_alias": df[label_col].astype(str),
                "start_time": pd.to_numeric(df[start_col], errors="coerce"),
                "end_time": pd.to_numeric(df[end_col], errors="coerce"),
            }
        )
        return out.dropna(subset=["start_time", "end_time"])

    # Wide format: columns like rd_correct_start, rd_correct_end, etc.
    pattern_start = re.compile(r"^(?P<label>.+?)[_\\- ]+(start|start_time)(_.+)?$")
    pattern_end = re.compile(r"^(?P<label>.+?)[_\\- ]+(end|end_time)(_.+)?$")
    label_pairs: Dict[str, Dict[str, str]] = {}
    for key, orig in cols.items():
        m_start = pattern_start.match(key)
        m_end = pattern_end.match(key)
        if m_start:
            label = m_start.group("label")
            label_pairs.setdefault(label, {})["start"] = orig
        if m_end:
            label = m_end.group("label")
            label_pairs.setdefault(label, {})["end"] = orig

    if not label_pairs:
        return None

    rows: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        for label, pair in label_pairs.items():
            if "start" not in pair or "end" not in pair:
                continue
            start_val = pd.to_numeric(row[pair["start"]], errors="coerce")
            end_val = pd.to_numeric(row[pair["end"]], errors="coerce")
            if pd.isna(start_val) or pd.isna(end_val):
                continue
            rows.append(
                {
                    "label_alias": label,
                    "start_time": float(start_val),
                    "end_time": float(end_val),
                }
            )
    if not rows:
        return None
    return pd.DataFrame(rows)


def _is_float(token: str) -> bool:
    """Return True if token parses as float."""
    try:
        float(token)
        return True
    except ValueError:
        return False


def detect_time_column(columns: Iterable[str]) -> Optional[str]:
    """Detect a time column name by patterns."""
    patterns = [
        r"^time$",
        r"^t$",
        r"^timestamp$",
        r"^seconds$",
        r"^time\s*\[?s\]?$",
        r"^time\s*\(s\)$",
    ]
    for col in columns:
        norm = col.strip().lower()
        norm = re.sub(r"\s+", " ", norm)
        if any(re.match(pat, norm) for pat in patterns):
            return col
        if "time" in norm and any(k in norm for k in ["sec", "s"]):
            return col
    return None


def normalize_time_column(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure a "time" column exists."""
    time_col = detect_time_column(df.columns)
    if time_col:
        if time_col != "time":
            df = df.rename(columns={time_col: "time"})
        return df
    df = df.copy()
    df.insert(0, "time", np.arange(len(df)))
    return df


def estimate_sample_rate(df: pd.DataFrame) -> Optional[float]:
    """Estimate sampling rate from a time column."""
    if "time" not in df.columns:
        return None
    times = pd.to_numeric(df["time"], errors="coerce").dropna()
    if len(times) < 2:
        return None
    times = np.sort(times.values)
    dt = np.diff(times)
    dt = dt[dt > 0]
    if len(dt) == 0:
        return None
    median_dt = float(np.median(dt))
    if median_dt <= 0:
        return None
    return 1.0 / median_dt


def classify_imu_channels(
    df: pd.DataFrame,
) -> Tuple[List[str], List[str], List[str]]:
    """Classify IMU columns into accel/gyro/quaternion."""
    cols = [c for c in df.columns if c != "time"]
    acc_cols: List[str] = []
    gyro_cols: List[str] = []
    quat_cols: List[str] = []
    for col in cols:
        name = col.lower()
        if (
            re.search(r"(^|[_\\-])q[xyzw]($|[_\\-])", name)
            or "quat" in name
            or name.endswith("_q")
        ):
            quat_cols.append(col)
            continue
        if any(k in name for k in ["acc", "accel", "accelerometer", "linacc"]):
            acc_cols.append(col)
            continue
        if any(k in name for k in ["gyro", "gyr", "angvel", "angular_velocity"]):
            gyro_cols.append(col)
    return acc_cols, gyro_cols, quat_cols


def pick_joint_columns(df: pd.DataFrame, max_cols: int = 4) -> List[str]:
    """Pick a few joint angle columns for plotting."""
    cols = [c for c in df.columns if c != "time"]
    numeric_cols = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
    return numeric_cols[:max_cols] if numeric_cols else cols[:max_cols]


def downsample_df(df: pd.DataFrame, max_points: int) -> pd.DataFrame:
    """Downsample rows for plotting performance."""
    if len(df) <= max_points:
        return df
    idx = np.linspace(0, len(df) - 1, max_points).astype(int)
    return df.iloc[idx]


def plot_timeseries(
    df: pd.DataFrame, columns: List[str], title: str, out_path: str, max_points: int
) -> None:
    """Plot time series columns to a PNG."""
    if not columns:
        return
    plot_df = downsample_df(df, max_points)
    time = plot_df["time"] if "time" in plot_df.columns else np.arange(len(plot_df))
    plt.figure(figsize=(10, 4))
    for col in columns:
        if col not in plot_df.columns:
            continue
        plt.plot(time, plot_df[col], label=col, linewidth=1)
    plt.title(title)
    plt.xlabel("time")
    plt.ylabel("value")
    plt.legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_label_summary(df: pd.DataFrame, out_path: str) -> None:
    """Plot label counts or a simple timeline."""
    cols = [c.lower() for c in df.columns]
    label_col = None
    for candidate in ["label", "label_alias", "class", "event"]:
        if candidate in cols:
            label_col = df.columns[cols.index(candidate)]
            break
    start_col = None
    end_col = None
    for candidate in ["start", "start_time", "onset", "begin"]:
        if candidate in cols:
            start_col = df.columns[cols.index(candidate)]
            break
    for candidate in ["end", "end_time", "offset", "stop"]:
        if candidate in cols:
            end_col = df.columns[cols.index(candidate)]
            break

    plt.figure(figsize=(8, 3))
    if start_col and end_col:
        for _, row in df.iterrows():
            label = row[label_col] if label_col else "label"
            start = row[start_col]
            end = row[end_col]
            plt.broken_barh([(start, end - start)], (0, 1), label=str(label))
        plt.yticks([])
        plt.title("Label timeline")
    elif label_col:
        counts = df[label_col].value_counts()
        plt.bar(counts.index.astype(str), counts.values)
        plt.title("Label counts")
        plt.xticks(rotation=45, ha="right")
    else:
        plt.text(0.5, 0.5, "No label columns found", ha="center", va="center")
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_segments_timeline(df: pd.DataFrame, out_path: str) -> None:
    """Plot segment timelines by label."""
    if df is None or df.empty:
        return
    if not {"label_alias", "start_time", "end_time"}.issubset(df.columns):
        return
    labels = sorted(df["label_alias"].dropna().astype(str).unique().tolist())
    label_to_y = {label: i for i, label in enumerate(labels)}
    plt.figure(figsize=(10, max(2.5, 0.35 * len(labels))))
    for _, row in df.iterrows():
        label = str(row["label_alias"])
        start = row["start_time"]
        end = row["end_time"]
        if pd.isna(start) or pd.isna(end):
            continue
        y = label_to_y.get(label, 0)
        plt.broken_barh([(start, end - start)], (y - 0.4, 0.8))
    plt.yticks(range(len(labels)), labels)
    plt.xlabel("time [s]")
    plt.title("Label segments")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def analyze_alignment(imu_df: Optional[pd.DataFrame], joint_df: Optional[pd.DataFrame]) -> Dict[str, Any]:
    """Compute overlap/offset diagnostics between streams."""
    if imu_df is None or joint_df is None:
        return {"status": "missing"}
    if "time" not in imu_df.columns or "time" not in joint_df.columns:
        return {"status": "no_time"}
    imu_time = pd.to_numeric(imu_df["time"], errors="coerce").dropna()
    joint_time = pd.to_numeric(joint_df["time"], errors="coerce").dropna()
    if imu_time.empty or joint_time.empty:
        return {"status": "empty_time"}
    imu_start, imu_end = imu_time.iloc[0], imu_time.iloc[-1]
    joint_start, joint_end = joint_time.iloc[0], joint_time.iloc[-1]
    overlap_start = max(imu_start, joint_start)
    overlap_end = min(imu_end, joint_end)
    overlap = max(0.0, overlap_end - overlap_start)
    return {
        "status": "ok",
        "imu_start": float(imu_start),
        "imu_end": float(imu_end),
        "joint_start": float(joint_start),
        "joint_end": float(joint_end),
        "overlap": float(overlap),
        "start_offset": float(joint_start - imu_start),
    }


def summarize_top_levels(data_root: str) -> List[str]:
    """List top-level entries under data root."""
    try:
        return sorted([p for p in os.listdir(data_root) if not p.startswith(".")])
    except Exception:
        return []


def write_summary_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    """Write a list of dicts to a CSV file."""
    if not rows:
        return
    fieldnames = sorted({k for row in rows for k in row.keys()})
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def log_example_schema(examples: List[ExampleTrial], data_root: str) -> None:
    """Log schema info for one example trial."""
    if not examples:
        logging.info("No example trials available for schema logging.")
        return
    ex = examples[0]
    trial_path = os.path.join(data_root, ex.subject_id, ex.trial_id)
    logging.info("Example trial path: %s", trial_path)
    if ex.imu_file:
        cols = get_table_columns_preview(ex.imu_file)
        logging.info("IMU file: %s", ex.imu_file)
        logging.info("IMU columns: %s", cols)
    else:
        logging.info("No IMU file found for example trial.")
    if ex.joint_file:
        cols = get_table_columns_preview(ex.joint_file)
        logging.info("Joint file: %s", ex.joint_file)
        logging.info("Joint columns: %s", cols)
    else:
        logging.info("No joint file found for example trial.")

    label_path = ex.label_file or find_timestamps_csv(trial_path) or find_metadata_json(trial_path)
    if label_path:
        if label_path.lower().endswith(".csv") and os.path.basename(label_path).lower().startswith("timestamps_"):
            cols = get_table_columns_preview(label_path)
            logging.info("Timestamps CSV: %s", label_path)
            logging.info("Timestamps columns: %s", cols)
        else:
            logging.info("Label/metadata JSON: %s", label_path)
            try:
                with open(label_path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
                if isinstance(payload, dict):
                    logging.info("Label/metadata keys: %s", list(payload.keys()))
                elif isinstance(payload, list):
                    logging.info("Label/metadata list length: %d", len(payload))
                else:
                    logging.info("Label/metadata type: %s", type(payload).__name__)
            except Exception as exc:
                logging.info("Failed to read label/metadata JSON: %s", exc)
    else:
        logging.info("No labels found for example trial.")


def get_table_columns_preview(path: str) -> List[str]:
    """Preview column names without full load."""
    ext = os.path.splitext(path)[1].lower()
    if ext in {".csv", ".tsv", ".txt"}:
        try:
            return pd.read_csv(path, nrows=1, sep=None, engine="python").columns.tolist()
        except Exception:
            return []
    if ext in {".mot", ".sto"}:
        return get_opensim_columns(path)
    if ext in {".npy", ".npz", ".mat"}:
        df = load_table(path)
        return df.columns.tolist() if df is not None else []
    return []


def get_opensim_columns(path: str) -> List[str]:
    """Read column headers from OpenSim files."""
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()
    except Exception:
        return []
    endheader_idx = None
    for i, line in enumerate(lines):
        if line.strip().lower() == "endheader":
            endheader_idx = i
            break
    start_idx = endheader_idx + 1 if endheader_idx is not None else 0
    for i in range(start_idx, len(lines)):
        tokens = lines[i].strip().split()
        if not tokens:
            continue
        if tokens[0].lower() == "time" or any(not _is_float(tok) for tok in tokens):
            return tokens
        if all(_is_float(tok) for tok in tokens):
            return [f"col_{j}" for j in range(len(tokens))]
    return []


def find_metadata_json(trial_path: str) -> Optional[str]:
    """Locate metadata JSON in a trial folder."""
    if not os.path.isdir(trial_path):
        return None
    for fname in os.listdir(trial_path):
        if fname.lower().endswith(".json"):
            return os.path.join(trial_path, fname)
    return None


def find_timestamps_csv(trial_path: str) -> Optional[str]:
    """Locate timestamps CSV in a trial folder."""
    if not os.path.isdir(trial_path):
        return None
    for fname in os.listdir(trial_path):
        if fname.lower().startswith("timestamps_") and fname.lower().endswith(".csv"):
            return os.path.join(trial_path, fname)
    return None


def clear_figures(fig_dir: str) -> None:
    """Remove existing PNGs from the figures directory."""
    try:
        for fname in os.listdir(fig_dir):
            if fname.lower().endswith(".png"):
                os.remove(os.path.join(fig_dir, fname))
    except Exception:
        return


def generate_report(
    output_dir: str,
    config: Dict[str, Any],
    index: Dict[str, Any],
    summary_rows: List[Dict[str, Any]],
    example_results: List[Dict[str, Any]],
    label_counts: Dict[str, int],
    total_segments: int,
    issues: List[str],
) -> None:
    """Write the markdown report for Phase 1."""
    report_path = os.path.join(output_dir, "phase1_dataset_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Phase 1 Dataset Audit\n\n")
        f.write("## Config\n")
        f.write(f"- data_root: {config.get('data_root')}\n")
        f.write(f"- max_subjects_to_scan: {config.get('max_subjects_to_scan')}\n")
        f.write(f"- n_example_subjects: {config.get('n_example_subjects')}\n")
        f.write(f"- n_example_trials_per_subject: {config.get('n_example_trials_per_subject')}\n")
        f.write(f"- random_seed: {config.get('random_seed')}\n\n")

        f.write("## Directory Summary\n")
        top_levels = summarize_top_levels(config.get("data_root", ""))
        f.write("- Top-level entries:\n")
        for item in top_levels:
            f.write(f"  - {item}\n")
        f.write("\n")

        f.write("## Subject/Trial Counts\n")
        subjects = index.get("subjects", {})
        f.write(f"- Subjects discovered: {len(subjects)}\n")
        trial_counts = {k: len(v.get("trials", {})) for k, v in subjects.items()}
        if trial_counts:
            avg_trials = sum(trial_counts.values()) / max(1, len(trial_counts))
            f.write(f"- Avg trials per subject: {avg_trials:.2f}\n")
        trial_ids = sorted({r.get("trial_id") for r in summary_rows if r.get("trial_id")})
        if trial_ids:
            f.write(f"- Trials per subject: {', '.join(trial_ids)}\n")
        f.write("\n")

        f.write("## File Type Distribution\n")
        f.write("| Extension | Count |\n|---|---|\n")
        for ext, count in sorted(index.get("file_types", {}).items()):
            f.write(f"| {ext} | {count} |\n")
        f.write("\n")

        if summary_rows:
            f.write("## Modality Coverage (from scanned trials)\n")
            total_trials = len(summary_rows)
            coverage = {
                "imu": sum(1 for r in summary_rows if r.get("has_imu") == "yes"),
                "joint_angles": sum(
                    1 for r in summary_rows if r.get("has_joint_angles") == "yes"
                ),
                "markers": sum(
                    1 for r in summary_rows if r.get("has_markers") == "yes"
                ),
                "labels": sum(
                    1 for r in summary_rows if r.get("has_labels") == "yes"
                ),
            }
            f.write("| Modality | Trials | Coverage |\n|---|---|---|\n")
            for mod, count in coverage.items():
                pct = (count / total_trials * 100.0) if total_trials else 0.0
                f.write(f"| {mod} | {count} | {pct:.1f}% |\n")
            f.write("\n")

        if label_counts:
            f.write("## Label Counts\n")
            f.write(f"- Total segments: {total_segments}\n")
            f.write("| Label | Count |\n|---|---|\n")
            for label, count in sorted(label_counts.items(), key=lambda x: -x[1]):
                f.write(f"| {label} | {count} |\n")
            f.write("\n")

        f.write("## Example Trials\n")
        for result in example_results:
            f.write(f"### {result['subject_id']} / {result['trial_id']}\n")
            f.write("- Modalities: " + ", ".join(result["modalities"]) + "\n")
            f.write("- IMU sample rate: " + (result.get("imu_fs") or "n/a") + "\n")
            f.write(
                "- Joint sample rate: " + (result.get("joint_fs") or "n/a") + "\n"
            )
            f.write("- Alignment: " + result.get("alignment", "n/a") + "\n")
            for plot_path in result.get("plots", []):
                f.write(f"- Plot: {plot_path}\n")
            if result.get("segments_preview"):
                f.write("\nSegments (first 10):\n")
                f.write("| label_alias | start_time | end_time |\n|---|---|---|\n")
                for row in result["segments_preview"]:
                    f.write(
                        f"| {row['label_alias']} | {row['start_time']} | {row['end_time']} |\n"
                    )
            f.write("\n")

        if issues:
            f.write("## Issues / Assumptions\n")
            for issue in issues:
                f.write(f"- {issue}\n")


def main() -> int:
    """CLI entry point for the Phase 1 audit."""
    parser = argparse.ArgumentParser(description="GAITEX Phase 1 dataset audit")
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG_PATH,
        help="Path to YAML config file",
    )
    parser.add_argument("--run-root", default="runs")
    parser.add_argument("--run-name", default=None)
    args = parser.parse_args()

    if not os.path.exists(args.config):
        print(f"Config not found: {args.config}")
        return 1

    config = load_yaml_config(args.config)
    run_ctx = build_run_context(__file__, args.run_root, args.run_name)
    run_dir = run_ctx["run_dir"]
    output_dir = config.get("output_dir", "./reports/phase1")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "figures"), exist_ok=True)
    clear_figures(os.path.join(output_dir, "figures"))
    os.makedirs(os.path.join(run_dir, "plots"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "tables"), exist_ok=True)

    setup_logging(output_dir, config.get("logging_level", "INFO"), run_dir=run_dir)
    snapshot_config(args.config, config, run_dir)
    write_command(run_dir, sys.argv)
    write_git_commit(run_dir, resolve_repo_root(SCRIPT_DIR))

    data_root = config.get("data_root")
    if not data_root or not os.path.exists(data_root):
        logging.error("Data root does not exist: %s", data_root)
        return 1

    max_subjects = int(config.get("max_subjects_to_scan", 999))
    index, trials = build_index(data_root, max_subjects)

    index_path = os.path.join(output_dir, "dataset_index.json")
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2)

    examples = pick_example_trials(
        trials,
        int(config.get("n_example_subjects", 3)),
        int(config.get("n_example_trials_per_subject", 2)),
        int(config.get("random_seed", 42)),
    )

    plotting_cfg = config.get("plotting", {})
    max_points = int(plotting_cfg.get("max_points", 5000))
    issues: List[str] = []
    summary_rows: List[Dict[str, Any]] = []
    example_results: List[Dict[str, Any]] = []
    label_counts: Dict[str, int] = {}
    segments_rows: List[Dict[str, Any]] = []

    for trial in trials.values():
        summary_rows.append(
            {
                "subject_id": trial.subject_id,
                "trial_id": trial.trial_id,
                "has_imu": "yes" if "imu" in trial.modalities else "no",
                "has_joint_angles": "yes"
                if "joint_angles" in trial.modalities
                else "no",
                "has_markers": "yes" if "markers" in trial.modalities else "no",
                "has_labels": "yes" if "labels" in trial.modalities else "no",
                "file_count": len(trial.files),
            }
        )

        for label_path in trial.modalities.get("labels", []):
            label_df, _ = load_label_file(label_path)
            if label_df is not None and {"label_alias", "start_time", "end_time"}.issubset(
                label_df.columns
            ):
                for _, row in label_df.iterrows():
                    segments_rows.append(
                        {
                            "subject": trial.subject_id,
                            "exercise": trial.trial_id,
                            "label_alias": str(row["label_alias"]),
                            "start_time": row["start_time"],
                            "end_time": row["end_time"],
                        }
                    )

    if all(row.get("has_labels") == "no" for row in summary_rows):
        issues.append("No label files detected via filename heuristics.")

    log_example_schema(examples, data_root)

    for ex in examples:
        result = {
            "subject_id": ex.subject_id,
            "trial_id": ex.trial_id,
            "modalities": [],
            "plots": [],
        }
        imu_df = None
        joint_df = None
        label_df = None
        label_values: List[str] = []

        if ex.imu_file:
            imu_df = load_table(ex.imu_file)
            if imu_df is None:
                issues.append(f"Failed to parse IMU file: {ex.imu_file}")
            else:
                imu_df = normalize_time_column(imu_df)
                result["modalities"].append("imu")

        if ex.joint_file:
            joint_df = load_table(ex.joint_file)
            if joint_df is None:
                issues.append(f"Failed to parse joint file: {ex.joint_file}")
            else:
                joint_df = normalize_time_column(joint_df)
                result["modalities"].append("joint_angles")

        if ex.label_file:
            label_df, label_values = load_label_file(ex.label_file)
            if label_df is None and not label_values:
                issues.append(f"Failed to parse label file: {ex.label_file}")
            else:
                if label_df is not None:
                    label_df = normalize_time_column(label_df)
                result["modalities"].append("labels")

        if ex.marker_file:
            result["modalities"].append("markers")

        if imu_df is not None:
            acc_cols, gyro_cols, quat_cols = classify_imu_channels(imu_df)
            if acc_cols:
                acc_plot = os.path.join(
                    output_dir,
                    "figures",
                    f"{ex.subject_id}_{ex.trial_id}_imu_acc.png",
                )
                plot_timeseries(
                    imu_df,
                    acc_cols,
                    f"IMU Acc: {ex.subject_id} {ex.trial_id}",
                    acc_plot,
                    max_points,
                )
                result["plots"].append(os.path.relpath(acc_plot, output_dir))
            else:
                issues.append(f"No accelerometer columns in IMU file: {ex.imu_file}")

            if gyro_cols:
                gyro_plot = os.path.join(
                    output_dir,
                    "figures",
                    f"{ex.subject_id}_{ex.trial_id}_imu_gyro.png",
                )
                plot_timeseries(
                    imu_df,
                    gyro_cols,
                    f"IMU Gyro: {ex.subject_id} {ex.trial_id}",
                    gyro_plot,
                    max_points,
                )
                result["plots"].append(os.path.relpath(gyro_plot, output_dir))
            else:
                issues.append(f"No gyroscope columns in IMU file: {ex.imu_file}")

            if quat_cols:
                quat_plot = os.path.join(
                    output_dir,
                    "figures",
                    f"{ex.subject_id}_{ex.trial_id}_imu_quat.png",
                )
                plot_timeseries(
                    imu_df,
                    quat_cols,
                    f"IMU Orientation (Quat): {ex.subject_id} {ex.trial_id}",
                    quat_plot,
                    max_points,
                )
                result["plots"].append(os.path.relpath(quat_plot, output_dir))

            imu_fs = estimate_sample_rate(imu_df)
            if imu_fs:
                result["imu_fs"] = f"{imu_fs:.2f} Hz"

        if joint_df is not None:
            joint_cols = pick_joint_columns(joint_df)
            joint_plot = os.path.join(
                output_dir,
                "figures",
                f"{ex.subject_id}_{ex.trial_id}_joint_angles.png",
            )
            plot_timeseries(
                joint_df,
                joint_cols,
                f"Joint Angles: {ex.subject_id} {ex.trial_id}",
                joint_plot,
                max_points,
            )
            result["plots"].append(os.path.relpath(joint_plot, output_dir))
            joint_fs = estimate_sample_rate(joint_df)
            if joint_fs:
                result["joint_fs"] = f"{joint_fs:.2f} Hz"

        if label_df is not None:
            label_plot = os.path.join(
                output_dir,
                "figures",
                f"{ex.subject_id}_{ex.trial_id}_labels.png",
            )
            if {"label_alias", "start_time", "end_time"}.issubset(label_df.columns):
                plot_segments_timeline(label_df, label_plot)
                preview = label_df.head(10)[["label_alias", "start_time", "end_time"]]
                result["segments_preview"] = preview.to_dict(orient="records")
            else:
                plot_label_summary(label_df, label_plot)
            result["plots"].append(os.path.relpath(label_plot, output_dir))
        elif label_values:
            label_plot = os.path.join(
                output_dir,
                "figures",
                f"{ex.subject_id}_{ex.trial_id}_labels.png",
            )
            label_df = pd.DataFrame({"label": label_values})
            plot_label_summary(label_df, label_plot)
            result["plots"].append(os.path.relpath(label_plot, output_dir))

        if "segments_preview" not in result:
            preview_rows = [
                row
                for row in segments_rows
                if row["subject"] == ex.subject_id and row["exercise"] == ex.trial_id
            ]
            if preview_rows:
                result["segments_preview"] = preview_rows[:10]

        alignment = analyze_alignment(imu_df, joint_df)
        result["alignment"] = alignment.get("status", "n/a")
        if alignment.get("status") == "ok":
            result["alignment"] = (
                f"overlap={alignment['overlap']:.2f}, "
                f"start_offset={alignment['start_offset']:.2f}"
            )

        example_results.append(result)

    summary_csv = os.path.join(output_dir, "dataset_summary.csv")
    write_summary_csv(summary_csv, summary_rows)
    try:
        shutil.copyfile(summary_csv, os.path.join(run_dir, "tables", "dataset_summary.csv"))
    except Exception:
        pass

    segments_csv = os.path.join(output_dir, "segments_from_timestamps.csv")
    write_summary_csv(segments_csv, segments_rows)
    try:
        shutil.copyfile(segments_csv, os.path.join(run_dir, "tables", "segments_from_timestamps.csv"))
    except Exception:
        pass

    for row in segments_rows:
        label = row.get("label_alias")
        if label:
            label_counts[label] = label_counts.get(label, 0) + 1

    generate_report(
        output_dir,
        config,
        index,
        summary_rows,
        example_results,
        label_counts,
        len(segments_rows),
        issues,
    )

    metrics_payload = {
        "phase": "phase1_audit",
        "subjects_scanned": len(index.get("subjects", {})),
        "trials_scanned": len(summary_rows),
        "labels_detected": len(label_counts),
        "segments_detected": len(segments_rows),
        "run_dir": run_dir,
    }
    write_metrics_json(run_dir, metrics_payload)
    latest_summary = {
        "phase": "phase1_audit",
        "run_dir": run_dir,
        "subjects_scanned": str(metrics_payload["subjects_scanned"]),
        "trials_scanned": str(metrics_payload["trials_scanned"]),
        "labels_detected": str(metrics_payload["labels_detected"]),
    }
    history_entry = f"- {time.strftime('%Y-%m-%d %H:%M:%S')} phase1_audit run_dir={run_dir} trials_scanned={metrics_payload['trials_scanned']}"
    docs_dir = os.path.join(PROJECT_ROOT, "docs")
    update_results_summary(docs_dir, latest_summary, history_entry=history_entry)
    figure_entries = []
    for res in example_results:
        for plot_path in res.get("plots", []):
            src_path = os.path.join(output_dir, plot_path)
            dst_path = os.path.join(run_dir, "plots", os.path.basename(plot_path))
            try:
                shutil.copyfile(src_path, dst_path)
                figure_entries.append(
                    {
                        "path": dst_path,
                        "caption": "Phase 1 example modality plot for dataset audit.",
                    }
                )
            except Exception:
                continue
    if figure_entries:
        update_figure_catalog(docs_dir, figure_entries)

    logging.info("Phase 1 audit complete. Report: %s", os.path.join(output_dir, "phase1_dataset_report.md"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
