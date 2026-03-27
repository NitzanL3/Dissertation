"""Input/output utilities for GAITEX preprocessing."""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Tuple
import fnmatch
import json
import logging
import os
import re

import numpy as np
import pandas as pd

try:
    from scipy.io import loadmat  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    loadmat = None


def read_csv_flexible(path: str) -> Optional[pd.DataFrame]:
    """Load delimited text with delimiter sniffing."""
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
    """Parse OpenSim .mot/.sto tables by skipping headers."""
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
            return pd.read_csv(path, sep=r"\s+", header=0, skiprows=header_idx)
        except Exception:
            return None

    if data_start_idx is not None:
        try:
            df = pd.read_csv(path, sep=r"\s+", header=None, skiprows=data_start_idx)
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
        candidates = [(k, v) for k, v in mat.items() if not k.startswith("__")]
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


def detect_time_column(columns: Iterable[str]) -> Optional[str]:
    """Detect a time column by common naming patterns."""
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


def standardise_time_column(df: pd.DataFrame, fs_guess: Optional[float] = None) -> pd.DataFrame:
    """Ensure a time column exists and is named 'time'."""
    time_col = detect_time_column(df.columns)
    if time_col:
        if time_col != "time":
            df = df.rename(columns={time_col: "time"})
        return df
    df = df.copy()
    if fs_guess and fs_guess > 0:
        df.insert(0, "time", np.arange(len(df)) / float(fs_guess))
    else:
        df.insert(0, "time", np.arange(len(df)))
    return df


def select_numeric_columns(df: pd.DataFrame, exclude: Optional[List[str]] = None) -> List[str]:
    """Select numeric columns, excluding any provided names."""
    exclude = exclude or []
    cols = [c for c in df.columns if c not in exclude]
    return [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]


def detect_imu_channels(df: pd.DataFrame, allow_numeric_fallback: bool = True) -> Dict[str, List[str]]:
    """Detect IMU channel groups (acc/gyro/quaternion or numeric fallback)."""
    cols = [c for c in df.columns if c != "time"]
    acc_cols: List[str] = []
    gyro_cols: List[str] = []
    quat_cols: List[str] = []

    # Group by prefix for quaternion detection.
    groups: Dict[str, List[str]] = {}
    for col in cols:
        if "_" in col:
            prefix = col.rsplit("_", 1)[0]
        else:
            prefix = col
        groups.setdefault(prefix, []).append(col)

    quat_components = {
        "qw": ["qw", "qx", "qy", "qz"],
        "q": ["q", "x", "y", "z"],
    }
    for prefix, group_cols in sorted(groups.items()):
        suffixes = {c.rsplit("_", 1)[-1].lower(): c for c in group_cols}
        if all(k in suffixes for k in quat_components["qw"]):
            quat_cols.extend([suffixes[k] for k in quat_components["qw"]])
            continue
        if "quat" in prefix.lower() and all(k in suffixes for k in quat_components["q"]):
            quat_cols.extend([suffixes[k] for k in quat_components["q"]])
            continue

    for col in cols:
        name = col.lower()
        if col in quat_cols:
            continue
        if any(k in name for k in ["acc", "accel", "accelerometer", "linacc"]):
            acc_cols.append(col)
            continue
        if any(k in name for k in ["gyro", "gyr", "angvel", "angular_velocity"]):
            gyro_cols.append(col)

    if allow_numeric_fallback and not acc_cols and not gyro_cols and not quat_cols:
        numeric_cols = select_numeric_columns(df, exclude=["time"])
        logging.info(
            "IMU channels fallback to numeric columns: %d", len(numeric_cols)
        )
        return {"acc": numeric_cols, "gyro": [], "quat": []}

    if acc_cols or gyro_cols or quat_cols:
        logging.info(
            "Detected IMU channels: acc=%d gyro=%d quat=%d sensors=%d",
            len(acc_cols),
            len(gyro_cols),
            len(quat_cols) // 4 if quat_cols else 0,
            len(groups),
        )
    return {"acc": acc_cols, "gyro": gyro_cols, "quat": quat_cols}


def _match_imu_patterns(columns: List[str], patterns: List[str]) -> List[str]:
    matched: List[str] = []
    for col in columns:
        lower_col = col.lower()
        for pattern in patterns:
            if not pattern:
                continue
            if pattern.startswith("re:"):
                if re.search(pattern[3:], col, flags=re.IGNORECASE):
                    matched.append(col)
                    break
                continue
            lower_pat = pattern.lower()
            if any(ch in lower_pat for ch in "*?["):
                if fnmatch.fnmatch(lower_col, lower_pat):
                    matched.append(col)
                    break
                continue
            if lower_col.startswith(lower_pat):
                matched.append(col)
                break
    return matched


def _imu_component_order(modality: str, suffix: str) -> int:
    suffix = suffix.lower()
    if modality in {"acc", "gyro"}:
        order = {"x": 0, "y": 1, "z": 2}
        return order.get(suffix, 99)
    if modality == "quat":
        order = {"qw": 0, "qx": 1, "qy": 2, "qz": 3, "q": 0, "x": 1, "y": 2, "z": 3}
        return order.get(suffix, 99)
    return 99


def _imu_sort_key(col: str, modality: str) -> Tuple[int, int, str]:
    lower = col.lower()
    match = re.search(r"\d+", lower)
    sensor_idx = int(match.group(0)) if match else 0
    tokens = re.split(r"[_\\s\\-]+", lower)
    suffix = tokens[-1] if tokens else lower
    component_order = _imu_component_order(modality, suffix)
    return (sensor_idx, component_order, lower)


def _sort_imu_columns(cols: List[str], modality: str) -> List[str]:
    return sorted(cols, key=lambda c: _imu_sort_key(c, modality))


def select_imu_columns(
    df: pd.DataFrame,
    modalities: Optional[List[str]] = None,
    select_mode: str = "auto",
    column_patterns: Optional[Dict[str, List[str]]] = None,
    explicit_columns: Optional[Dict[str, List[str]]] = None,
) -> Tuple[List[str], Dict[str, object]]:
    """Select IMU columns using config-driven modalities and modes."""
    mode = (select_mode or "auto").lower()
    requested = modalities or ["acc", "gyro", "quat"]
    available = [c for c in df.columns if c != "time"]
    column_patterns = column_patterns or {}
    explicit_columns = explicit_columns or {}

    logging.info("IMU selection mode=%s requested_modalities=%s", mode, requested)

    detected = detect_imu_channels(df, allow_numeric_fallback=mode == "auto")
    found: Dict[str, List[str]] = {}
    sources: Dict[str, str] = {}
    for modality in requested:
        if modality in explicit_columns:
            cols = [c for c in explicit_columns[modality] if c in df.columns]
            source = "explicit"
        elif modality in column_patterns:
            cols = _match_imu_patterns(available, column_patterns[modality])
            source = "pattern"
        else:
            cols = detected.get(modality, [])
            source = "auto-detect"
        cols = _sort_imu_columns(cols, modality)
        found[modality] = cols
        sources[modality] = source
        logging.info(
            "IMU modality=%s source=%s count=%d cols=%s",
            modality,
            source,
            len(cols),
            cols,
        )

    if mode == "auto":
        acc_cols = found.get("acc", [])
        if acc_cols:
            selected = acc_cols
            reason = "auto: accelerometer columns detected; legacy behavior uses acc only"
        else:
            selected = detected.get("acc", [])
            reason = "auto: no acc/gyro/quat detected; fallback to numeric columns"
        selected = _sort_imu_columns(selected, "acc")
        logging.info("IMU auto selection reason: %s", reason)
        logging.info("IMU final columns (%d): %s", len(selected), selected)
        return selected, {
            "mode": mode,
            "modalities": requested,
            "found": found,
            "sources": sources,
            "reason": reason,
        }

    missing = [m for m in requested if not found.get(m)]
    if missing:
        message = (
            f"Missing IMU modalities: {missing}. "
            f"Requested={requested}. Available columns: {available}"
        )
        if mode == "strict":
            logging.error(message)
            raise ValueError(message)
        logging.warning(message)

    selected: List[str] = []
    for modality in requested:
        selected.extend(found.get(modality, []))
    logging.info("IMU final columns (%d): %s", len(selected), selected)
    return selected, {
        "mode": mode,
        "modalities": requested,
        "found": found,
        "sources": sources,
    }


def parse_label_payload(payload: Any) -> Tuple[Optional[pd.DataFrame], List[str]]:
    """Parse generic JSON label payloads into dataframe/label list."""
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
    labels: List[str] = []
    for item in items:
        for key in ["label", "class", "event", "name"]:
            if key in item:
                labels.append(str(item[key]))
                break
    return labels


def parse_timestamps_csv(path: str) -> Optional[pd.DataFrame]:
    """Parse GAITEX timestamps CSV into long-format segments."""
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

    if label_col and start_col and end_col:
        out = pd.DataFrame(
            {
                "label_alias": df[label_col].astype(str),
                "start_time": pd.to_numeric(df[start_col], errors="coerce"),
                "end_time": pd.to_numeric(df[end_col], errors="coerce"),
            }
        )
        return out.dropna(subset=["start_time", "end_time"])

    pattern_start = re.compile(r"^(?P<label>.+?)[_\- ]+(start|start_time)(_.+)?$")
    pattern_end = re.compile(r"^(?P<label>.+?)[_\- ]+(end|end_time)(_.+)?$")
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


def load_label_file(path: str) -> Tuple[Optional[pd.DataFrame], List[str]]:
    """Load labels from timestamps CSV, JSON payloads, or tables."""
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
        labels = (
            df["label_alias"].dropna().astype(str).unique().tolist()
            if df is not None
            else []
        )
        return df, labels
    df = load_table(path)
    if df is None:
        return None, []
    labels: List[str] = []
    for col in df.columns:
        if col.lower() in {"label", "class", "event"}:
            labels = [str(v) for v in df[col].dropna().unique()]
            break
    return df, labels


def _is_float(token: str) -> bool:
    """Return True if token parses as float."""
    try:
        float(token)
        return True
    except ValueError:
        return False
