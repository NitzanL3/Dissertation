#!/usr/bin/env python3
"""Phase 2: GAITEX preprocessing to aligned, windowed datasets."""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import re
import sys
import time
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Ensure local src/ is importable when running as a script.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, os.pardir))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

try:
    import yaml  # type: ignore
except Exception:  # pragma: no cover
    yaml = None

from gaitkd.io import (
    load_table,
    load_label_file,
    standardise_time_column,
    select_imu_columns,
)
from gaitkd.preprocess import (
    estimate_sample_rate,
    align_and_trim,
    resample_to_hz,
    apply_lowpass,
    compute_normalisation_stats,
    apply_normalisation,
)

from gaitkd.segment import fixed_windows, label_window
from gaitkd.dataset import save_window_npz, write_manifest, write_json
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


DEFAULT_CONFIG = "./configs/phase2.yaml"

GENERALISE_ALL_JOINTS = [
    "pelvis_tilt",
    "hip_flexion_r",
    "knee_angle_r",
    "ankle_angle_r",
    "hip_flexion_l",
    "knee_angle_l",
    "ankle_angle_l",
]

TASK_REGEX = re.compile(r"(?<![A-Z])(NG|GWO|RGS|RD)(?![A-Z])", re.IGNORECASE)


@dataclass
class TrialSpec:
    subject_id: str
    trial_id: str
    imu_candidates: List[str]
    angle_candidates: List[str]
    label_candidates: List[str]
    root_dir: str


def _extract_task_token(text: str) -> Optional[str]:
    match = TASK_REGEX.search(text)
    if not match:
        return None
    return match.group(1).upper()


def infer_task_label(spec: TrialSpec) -> Optional[str]:
    """Infer task label (NG/GWO/RGS/RD) from trial identifiers or paths."""
    candidates = [spec.trial_id, spec.root_dir]
    candidates += spec.imu_candidates + spec.angle_candidates + spec.label_candidates
    for text in candidates:
        token = _extract_task_token(str(text))
        if token:
            return token
    return None


def filter_trials_by_task(
    specs: List[TrialSpec],
    allowed_tasks: List[str],
    excluded_tasks: List[str],
) -> Tuple[List[TrialSpec], Dict[str, int], Dict[str, int], int]:
    """Filter trials by allowlist/exclude list. Returns (kept, kept_counts, dropped_counts, rd_hits)."""
    allowed = {t.upper() for t in allowed_tasks or []}
    excluded = {t.upper() for t in excluded_tasks or []}
    kept: List[TrialSpec] = []
    kept_counts: Counter[str] = Counter()
    dropped_counts: Counter[str] = Counter()
    rd_hits = 0

    for spec in specs:
        task = infer_task_label(spec)
        if task == "RD":
            rd_hits += 1
        if task is None:
            dropped_counts["<unknown>"] += 1
            continue
        if task in excluded:
            dropped_counts[task] += 1
            continue
        if allowed and task not in allowed:
            dropped_counts[task] += 1
            continue
        kept.append(spec)
        kept_counts[task] += 1

    return kept, dict(kept_counts), dict(dropped_counts), rd_hits


def load_yaml_config(path: str) -> Dict[str, Any]:
    if yaml is not None:
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    raise RuntimeError("PyYAML not installed and no fallback parser for Phase 2")


def setup_logging(output_dir: str, level: str, run_dir: str | None = None) -> None:
    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(output_dir, "phase2.log")
    handlers = [logging.FileHandler(log_path, mode="w"), logging.StreamHandler()]
    if run_dir:
        handlers.append(logging.FileHandler(os.path.join(run_dir, "logs.txt"), mode="w"))
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=handlers,
    )


def load_phase1_index(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_trial_specs(index: Dict[str, Any]) -> List[TrialSpec]:
    specs: List[TrialSpec] = []
    subjects = index.get("subjects", {})
    for subject_id, subj in subjects.items():
        trials = subj.get("trials", {})
        for trial_id, trial in trials.items():
            files = trial.get("files", [])
            imu = [f for f in files if "xsens_imu" in f.lower()]
            angles = [f for f in files if f.lower().endswith((".mot", ".sto"))]
            labels = [f for f in files if os.path.basename(f).lower().startswith("timestamps_")]
            specs.append(
                TrialSpec(
                    subject_id=subject_id,
                    trial_id=trial_id,
                    imu_candidates=imu,
                    angle_candidates=angles,
                    label_candidates=labels,
                    root_dir=os.path.join(index.get("data_root", ""), subject_id, trial_id),
                )
            )
    return specs


def choose_best_file(
    candidates: List[str],
    data_root: str,
    prefer_substrings: Optional[List[str]] = None,
    required_substrings: Optional[List[str]] = None,
    exclude_substrings: Optional[List[str]] = None,
    allowed_extensions: Optional[List[str]] = None,
    required_prefix: Optional[str] = None,
) -> Optional[str]:
    if not candidates:
        return None
    paths = [c if os.path.isabs(c) else os.path.join(data_root, c) for c in candidates]
    paths = [p for p in paths if os.path.exists(p)]
    if not paths:
        return None
    if allowed_extensions:
        allowed = {ext.lower() for ext in allowed_extensions}
        paths = [p for p in paths if os.path.splitext(p)[1].lower() in allowed]
        if not paths:
            return None
    if required_prefix:
        prefix = required_prefix.lower()
        paths = [p for p in paths if os.path.basename(p).lower().startswith(prefix)]
        if not paths:
            return None
    if required_substrings:
        required = [s.lower() for s in required_substrings]
        filtered = []
        for path in paths:
            name = os.path.basename(path).lower()
            if all(sub in name for sub in required):
                filtered.append(path)
        paths = filtered
        if not paths:
            return None
    if exclude_substrings:
        exclude = [s.lower() for s in exclude_substrings]
        paths = [p for p in paths if not any(sub in os.path.basename(p).lower() for sub in exclude)]
        if not paths:
            return None
    if prefer_substrings:
        preferred = []
        for path in paths:
            name = os.path.basename(path).lower()
            if any(sub.lower() in name for sub in prefer_substrings):
                preferred.append(path)
        if preferred:
            preferred.sort(key=lambda p: os.path.getsize(p), reverse=True)
            return preferred[0]
    paths.sort(key=lambda p: os.path.getsize(p), reverse=True)
    return paths[0]


def choose_best_angles_file(candidates: List[str], data_root: str) -> Tuple[Optional[str], str]:
    """Select the most likely IK joint-angle file from candidates."""
    if not candidates:
        return None, "no_candidates"
    paths = [c if os.path.isabs(c) else os.path.join(data_root, c) for c in candidates]
    paths = [p for p in paths if os.path.exists(p)]
    if not paths:
        return None, "no_existing"

    def score(path: str) -> int:
        name = os.path.basename(path).lower()
        if "orientationerror" in name or "orientation_error" in name:
            return -100
        if "ik_segment_registered_imu_data_" in name and name.endswith(".mot"):
            return 100
        if "ik_" in name or "inverse_kinematics" in name:
            return 80 if name.endswith(".mot") else 70
        if any(k in name for k in ["joint", "angle", "kinematics"]):
            return 60 if name.endswith(".mot") else 50
        if name.endswith(".mot"):
            return 40
        return 10

    scored = sorted([(score(p), os.path.getsize(p), p) for p in paths], reverse=True)
    best_score, _, best_path = scored[0]
    reason = f"score={best_score}"
    return best_path, reason


def normalise_by_scope(
    data: np.ndarray,
    mode: str,
    stats_store: Dict[str, Dict[str, np.ndarray]],
    scope_key: str,
) -> np.ndarray:
    if mode == "none":
        return data
    if scope_key not in stats_store:
        stats_store[scope_key] = compute_normalisation_stats(data, mode)
    return apply_normalisation(data, stats_store[scope_key], mode)


def plot_qc(
    out_dir: str,
    trial_id: str,
    imu_before: pd.DataFrame,
    imu_after: pd.DataFrame,
    angles_before: pd.DataFrame,
    angles_after: pd.DataFrame,
) -> str:
    os.makedirs(out_dir, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(10, 6))
    imu_cols = [c for c in imu_before.columns if c != "time"]
    ang_cols = [c for c in angles_before.columns if c != "time"]
    if imu_cols:
        axes[0].plot(imu_before["time"], imu_before[imu_cols[0]], label="imu_before")
        axes[0].plot(imu_after["time"], imu_after[imu_cols[0]], label="imu_after")
        axes[0].legend()
        axes[0].set_title("IMU before/after")
    if ang_cols:
        axes[1].plot(angles_before["time"], angles_before[ang_cols[0]], label="angles_before")
        axes[1].plot(angles_after["time"], angles_after[ang_cols[0]], label="angles_after")
        axes[1].legend()
        axes[1].set_title("Angles before/after")
    fig.tight_layout()
    path = os.path.join(out_dir, f"{trial_id}_resample.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _validate_segmentation_params(window_seconds: float, hop_seconds: float, min_window_seconds: float, resample_hz: float) -> None:
    if window_seconds <= 0 or hop_seconds <= 0 or resample_hz <= 0:
        raise ValueError("window_seconds, hop_seconds, and resample_hz must be > 0.")
    if min_window_seconds <= 0:
        raise ValueError("min_window_seconds must be > 0.")
    if min_window_seconds > window_seconds:
        raise ValueError("min_window_seconds cannot exceed window_seconds.")


def detect_in_degrees(path: str) -> Optional[bool]:
    """Detect OpenSim inDegrees flag in .mot/.sto headers."""
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                lower = line.strip().lower()
                if lower.startswith("endheader"):
                    break
                if "indegrees" in lower:
                    if any(token in lower for token in ["yes", "true", "1"]):
                        return True
                    if any(token in lower for token in ["no", "false", "0"]):
                        return False
    except Exception:
        return None
    return None


def select_target_joints(
    ang_df: pd.DataFrame,
    config: Dict[str, Any],
) -> Tuple[List[str], str, List[str], List[str], List[str], List[str]]:
    """Select target joints (explicit only, no fallbacks)."""
    preset = config.get("target_joint_preset")
    target_joints = list(config.get("target_joints", []) or [])

    if preset == "generalise_all" and not target_joints:
        target_joints = list(GENERALISE_ALL_JOINTS)
    if not target_joints:
        raise ValueError("target_joints must be explicitly configured for Phase 2 preprocessing.")

    available_cols = [c for c in ang_df.columns if c != "time"]
    angle_cols = [c for c in target_joints if c in available_cols]
    missing = [c for c in target_joints if c not in available_cols]
    ignored = [c for c in available_cols if c not in target_joints]
    return angle_cols, "explicit", missing, target_joints, ignored, available_cols


def enforce_required_joints(
    missing_joints: List[str],
    subject_id: str,
    trial_id: str,
    angle_path: str | None,
    available_cols: List[str],
    strict_target_check: bool,
) -> None:
    if not missing_joints:
        return
    message = (
        "Missing required joints for "
        f"{subject_id}/{trial_id} "
        f"(file={angle_path}): missing={missing_joints} "
        f"available={available_cols}"
    )
    if strict_target_check:
        raise MissingTargetJointsError(message)
    logging.warning(message)


def generate_report(
    output_dir: str,
    config: Dict[str, Any],
    stats: Dict[str, Any],
    dropped: List[Dict[str, Any]],
    plots: List[str],
    joint_report: Optional[Dict[str, Any]] = None,
) -> None:
    path = os.path.join(output_dir, "phase2_preprocessing_report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Phase 2 Preprocessing Report\n\n")
        f.write("## Config\n")
        f.write(f"- data_root: {config.get('data_root')}\n")
        f.write(f"- resample_hz: {config.get('resample_hz')}\n")
        f.write(f"- segmentation mode: {config.get('segmentation', {}).get('mode')}\n")
        f.write(f"- imu_select_mode: {config.get('imu_select_mode', 'auto')}\n")
        f.write(f"- imu_modalities: {config.get('imu_modalities', ['acc', 'gyro', 'quat'])}\n\n")
        f.write("## Summary\n")
        for key, value in stats.items():
            f.write(f"- {key}: {value}\n")
        f.write("\n")
        if dropped:
            f.write("## Dropped Trials\n")
            for row in dropped[:50]:
                f.write(f"- {row['subject_id']} / {row['trial_id']}: {row['reason']}\n")
            f.write("\n")
        if plots:
            f.write("## QC Plots\n")
            for plot in plots:
                f.write(f"- {plot}\n")
            f.write("\n")
        if joint_report:
            f.write("## Target joint set for generalisation\n")
            f.write(f"- preset: {joint_report.get('preset')}\n")
            preset_list = joint_report.get("preset_list", [])
            if preset_list:
                f.write(f"- preset_joint_list: {preset_list}\n")
            top_missing = joint_report.get("top_missing_joints", [])
            if top_missing:
                f.write(f"- top_missing_joints: {top_missing}\n")
            indegrees = joint_report.get("indegrees_summary")
            if indegrees:
                f.write(f"- indegrees_summary: {indegrees}\n")


class MissingTargetJointsError(RuntimeError):
    """Raised when required target joints are missing and strict_target_check is enabled."""


def main() -> int:
    parser = argparse.ArgumentParser(description="GAITEX Phase 2 preprocessing")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--run-root", default="runs")
    parser.add_argument("--run-name", default=None)
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    run_ctx = build_run_context(__file__, args.run_root, args.run_name)
    run_dir = run_ctx["run_dir"]
    output_dir = config.get("output_dir", "./reports/phase2")
    processed_dir = config.get("processed_dir", "./data/processed/phase2")
    os.makedirs(os.path.join(output_dir, "figures"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "plots"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "tables"), exist_ok=True)
    os.makedirs(os.path.join(processed_dir, "windows"), exist_ok=True)
    os.makedirs(os.path.join(processed_dir, "manifests"), exist_ok=True)

    setup_logging(output_dir, config.get("logging_level", "INFO"), run_dir=run_dir)
    snapshot_config(args.config, config, run_dir)
    write_command(run_dir, sys.argv)
    write_git_commit(run_dir, resolve_repo_root(SCRIPT_DIR))

    allowed_tasks = [str(t).upper() for t in config.get("allowed_tasks", []) or []]
    excluded_tasks = [str(t).upper() for t in config.get("excluded_tasks", []) or []]
    target_joints = list(config.get("target_joints", []) or [])
    strict_target_check = bool(config.get("strict_target_check", True))

    if not target_joints and config.get("target_joint_preset") == "generalise_all":
        target_joints = list(GENERALISE_ALL_JOINTS)
        config["target_joints"] = target_joints
    if not target_joints:
        logging.error("target_joints must be explicitly set or use target_joint_preset: generalise_all.")
        return 1

    if config.get("include_foot_angles"):
        logging.error("include_foot_angles is not supported in strict target selection.")
        return 1

    logging.info("Allowed tasks: %s", allowed_tasks)
    logging.info("Excluded tasks: %s", excluded_tasks)
    logging.info("Target joints (ordered): %s", target_joints)
    logging.info("Strict target check: %s", strict_target_check)

    data_root = config.get("data_root")
    index_path = config.get("phase1_index_json")
    if not data_root or not index_path or not os.path.exists(index_path):
        logging.error("Missing data_root or phase1_index_json")
        return 1

    index = load_phase1_index(index_path)
    trial_specs = build_trial_specs(index)
    trial_specs, kept_counts, dropped_counts, rd_hits = filter_trials_by_task(
        trial_specs,
        allowed_tasks=allowed_tasks,
        excluded_tasks=excluded_tasks,
    )
    if rd_hits > 0:
        logging.warning("RD task detected in dataset paths/index: %d trial(s). These will be excluded.", rd_hits)
    if kept_counts:
        logging.info("Trials included by task: %s", kept_counts)
    if dropped_counts:
        logging.info("Trials excluded by task: %s", dropped_counts)
    if "RD" in kept_counts:
        logging.error("RD trials detected after filtering. Excluding RD is mandatory.")
        return 1

    random_seed = int(config.get("random_seed", 42))
    random.seed(random_seed)
    max_subjects = int(config.get("max_subjects", 999))
    max_trials_per_subject = int(config.get("max_trials_per_subject", 999))
    exclude_subjects = set(config.get("exclude_subjects", []))
    exclude_trials = set(config.get("exclude_trials", []))
    debug_n_trials = config.get("debug_n_trials")

    resample_hz = float(config.get("resample_hz", 100))
    align_cfg = config.get("alignment", {})

    seg_cfg = config.get("segmentation", {})
    window_seconds = float(seg_cfg.get("window_seconds", 2.0))
    hop_seconds = float(seg_cfg.get("hop_seconds", 0.5))
    min_window_seconds = float(seg_cfg.get("min_window_seconds", 1.5))
    pad_mode = seg_cfg.get("pad_mode", "edge")
    drop_incomplete = bool(seg_cfg.get("drop_incomplete", True))
    try:
        _validate_segmentation_params(window_seconds, hop_seconds, min_window_seconds, resample_hz)
    except ValueError as exc:
        logging.error("Invalid windowing parameters: %s", exc)
        return 1

    norm_mode = config.get("normalise", "none")
    norm_scope = config.get("normalise_scope", "trial")

    imu_lowpass = config.get("imu_lowpass_hz")
    angles_lowpass = config.get("angles_lowpass_hz")
    filter_order = int(config.get("filter_order", 4))

    imu_select_mode = config.get("imu_select_mode", "auto")
    imu_modalities = config.get("imu_modalities", ["acc", "gyro", "quat"])
    imu_column_patterns = config.get("imu_column_patterns", {})
    imu_explicit_columns = config.get("imu_channels", {})
    expected_imu_dim = config.get("expected_imu_dim")
    imu_required_substrings = list(config.get("imu_required_substrings", ["segment_registered"]) or [])
    imu_prefer_substrings = list(config.get("imu_prefer_substrings", ["segment_registered"]) or [])
    imu_allowed_extensions = list(config.get("imu_allowed_extensions", [".csv"]) or [])
    angles_required_substrings = list(config.get("angles_required_substrings", ["ik_segment_registered_imu_data_"]) or [])
    angles_exclude_substrings = list(config.get("angles_exclude_substrings", ["orientationerrors"]) or [])
    angles_allowed_extensions = list(config.get("angles_allowed_extensions", [".mot"]) or [])
    labels_required_prefix = config.get("labels_required_prefix", "timestamps_")

    manifest_rows: List[Dict[str, Any]] = []
    dropped: List[Dict[str, Any]] = []
    plots: List[str] = []
    imu_selection_records: List[Dict[str, object]] = []

    norm_stats: Dict[str, Dict[str, np.ndarray]] = {}
    selection_mode_counts: Dict[str, int] = defaultdict(int)
    missing_joint_counts: Counter[str] = Counter()
    indegrees_counts = {"yes": 0, "no": 0, "unknown": 0}

    # First pass: build deterministic label map.
    label_set: set[str] = set()
    for spec in trial_specs:
        label_path = choose_best_file(spec.label_candidates, data_root)
        if not label_path:
            continue
        labels_df, _ = load_label_file(label_path)
        if labels_df is None:
            continue
        if "label_alias" in labels_df.columns:
            label_set.update(labels_df["label_alias"].dropna().astype(str).tolist())
    label_map = {label: idx for idx, label in enumerate(sorted(label_set))}
    label_map_path = os.path.join(processed_dir, "manifests", "label_map.json")
    write_json(label_map_path, label_map)

    processed_trials = 0
    windows_total = 0

    subject_counts: Dict[str, int] = defaultdict(int)

    for spec in trial_specs:
        if spec.subject_id in exclude_subjects or spec.trial_id in exclude_trials:
            continue
        if subject_counts[spec.subject_id] >= max_trials_per_subject:
            continue
        if len([s for s in subject_counts if subject_counts[s] > 0]) >= max_subjects:
            continue

        try:
            task_label = infer_task_label(spec)
            if task_label is None:
                dropped.append({"subject_id": spec.subject_id, "trial_id": spec.trial_id, "reason": "unknown_task"})
                continue
            imu_path = choose_best_file(
                spec.imu_candidates,
                data_root,
                prefer_substrings=imu_prefer_substrings,
                required_substrings=imu_required_substrings,
                allowed_extensions=imu_allowed_extensions,
            )
            angle_path = choose_best_file(
                spec.angle_candidates,
                data_root,
                required_substrings=angles_required_substrings,
                exclude_substrings=angles_exclude_substrings,
                allowed_extensions=angles_allowed_extensions,
            )
            angle_reason = "strict_match"
            label_path = choose_best_file(
                spec.label_candidates,
                data_root,
                required_prefix=labels_required_prefix,
            )

            if not imu_path or not angle_path:
                dropped.append({"subject_id": spec.subject_id, "trial_id": spec.trial_id, "reason": "missing_imu_or_angles"})
                continue
            if imu_required_substrings and not all(
                sub.lower() in os.path.basename(imu_path).lower() for sub in imu_required_substrings
            ):
                logging.error(
                    "Required IMU substrings %s not found for %s/%s; selected=%s",
                    imu_required_substrings,
                    spec.subject_id,
                    spec.trial_id,
                    os.path.basename(imu_path),
                )
                dropped.append({"subject_id": spec.subject_id, "trial_id": spec.trial_id, "reason": "imu_required_missing"})
                continue
            logging.info("Angles file chosen: %s (%s)", angle_path, angle_reason)

            indegrees_flag = detect_in_degrees(angle_path)
            if indegrees_flag is True:
                indegrees_counts["yes"] += 1
            elif indegrees_flag is False:
                indegrees_counts["no"] += 1
            else:
                indegrees_counts["unknown"] += 1

            imu_df = load_table(imu_path)
            ang_df = load_table(angle_path)
            if imu_df is None or ang_df is None:
                dropped.append({"subject_id": spec.subject_id, "trial_id": spec.trial_id, "reason": "parse_failed"})
                continue

            imu_df = standardise_time_column(imu_df)
            ang_df = standardise_time_column(ang_df)

            imu_df, ang_df, align_info = align_and_trim(
                imu_df,
                ang_df,
                max_start_offset=float(align_cfg.get("max_start_offset_seconds", 0.25)),
                max_end_offset=float(align_cfg.get("max_end_offset_seconds", 0.25)),
                allow_trim=bool(align_cfg.get("allow_trim", True)),
            )
            if align_info.status not in {"ok", "offset_exceeds"}:
                dropped.append({"subject_id": spec.subject_id, "trial_id": spec.trial_id, "reason": align_info.status})
                continue

            imu_before = imu_df.copy()
            ang_before = ang_df.copy()

            imu_df = resample_to_hz(imu_df, resample_hz)
            ang_df = resample_to_hz(ang_df, resample_hz)

            if imu_lowpass:
                imu_data = imu_df.drop(columns=["time"]).values
                imu_filtered = apply_lowpass(imu_data, resample_hz, float(imu_lowpass), filter_order)
                imu_df.loc[:, imu_df.columns != "time"] = imu_filtered
            if angles_lowpass:
                ang_data = ang_df.drop(columns=["time"]).values
                ang_filtered = apply_lowpass(ang_data, resample_hz, float(angles_lowpass), filter_order)
                ang_df.loc[:, ang_df.columns != "time"] = ang_filtered

            imu_cols, imu_selection = select_imu_columns(
                imu_df,
                modalities=imu_modalities,
                select_mode=str(imu_select_mode),
                column_patterns=imu_column_patterns,
                explicit_columns=imu_explicit_columns,
            )
            if not imu_cols:
                dropped.append(
                    {
                        "subject_id": spec.subject_id,
                        "trial_id": spec.trial_id,
                        "reason": f"no_imu_columns(mode={imu_select_mode})",
                    }
                )
                continue
            if len(set(imu_cols)) != len(imu_cols):
                dropped.append({"subject_id": spec.subject_id, "trial_id": spec.trial_id, "reason": "duplicate_imu_columns"})
                continue
            if expected_imu_dim is not None and len(imu_cols) != int(expected_imu_dim):
                dropped.append({"subject_id": spec.subject_id, "trial_id": spec.trial_id, "reason": "imu_dim_mismatch"})
                continue

            angle_cols, joint_mode, missing_joints, requested_joints, ignored_cols, available_cols = select_target_joints(ang_df, config)
            selection_mode_counts[joint_mode] += 1
            if missing_joints:
                missing_joint_counts.update(missing_joints)
            enforce_required_joints(
                missing_joints,
                spec.subject_id,
                spec.trial_id,
                angle_path,
                available_cols,
                strict_target_check,
            )
            if ignored_cols:
                logging.info(
                    "Ignoring %d extra angle columns for %s/%s: %s",
                    len(ignored_cols),
                    spec.subject_id,
                    spec.trial_id,
                    ignored_cols,
                )

            if not angle_cols:
                logging.warning(
                    "No joint columns selected for %s/%s (requested=%s).",
                    spec.subject_id,
                    spec.trial_id,
                    requested_joints,
                )
                dropped.append({"subject_id": spec.subject_id, "trial_id": spec.trial_id, "reason": "no_joint_columns"})
                continue

            imu_arr = imu_df[imu_cols].astype(float).values
            if not np.isfinite(imu_arr).all():
                dropped.append({"subject_id": spec.subject_id, "trial_id": spec.trial_id, "reason": "nonfinite_imu"})
                continue
            ang_arr = ang_df[angle_cols].astype(float).values

            zero_cols = [col for col in angle_cols if np.allclose(ang_df[col].astype(float).values, 0)]
            if zero_cols:
                logging.warning(
                    "Constant-zero joint columns for %s/%s: %s",
                    spec.subject_id,
                    spec.trial_id,
                    zero_cols,
                )

            labels_df = None
            if label_path:
                labels_df, _ = load_label_file(label_path)

            if norm_mode != "none":
                if norm_scope == "trial":
                    imu_arr = normalise_by_scope(imu_arr, norm_mode, norm_stats, f"trial_{spec.subject_id}_{spec.trial_id}")
                    ang_arr = normalise_by_scope(ang_arr, norm_mode, norm_stats, f"trial_{spec.subject_id}_{spec.trial_id}_angles")
                elif norm_scope == "subject":
                    imu_arr = normalise_by_scope(imu_arr, norm_mode, norm_stats, f"subject_{spec.subject_id}")
                    ang_arr = normalise_by_scope(ang_arr, norm_mode, norm_stats, f"subject_{spec.subject_id}_angles")
                else:
                    imu_arr = normalise_by_scope(imu_arr, norm_mode, norm_stats, "global_imu")
                    ang_arr = normalise_by_scope(ang_arr, norm_mode, norm_stats, "global_angles")

            time_arr = imu_df["time"].astype(float).values
            windows = fixed_windows(
                time_arr,
                imu_arr,
                ang_arr,
                window_seconds=window_seconds,
                hop_seconds=hop_seconds,
                fs=resample_hz,
                min_window_seconds=min_window_seconds,
                pad_mode=pad_mode,
                drop_incomplete=drop_incomplete,
            )

            max_windows = config.get("max_windows_per_trial")
            if max_windows:
                windows = windows[: int(max_windows)]

            trial_failed = False
            for idx, win in enumerate(windows):
                if win["imu"].shape[1] != len(imu_cols):
                    dropped.append({"subject_id": spec.subject_id, "trial_id": spec.trial_id, "reason": "imu_window_dim_mismatch"})
                    trial_failed = True
                    break
                label_str = label_window(win["time"][0], win["time"][-1], labels_df)
                label_id = label_map.get(label_str, -1) if label_str is not None else -1
                window_id = f"{spec.subject_id}_{spec.trial_id}_{idx:04d}"
                out_path = os.path.join(processed_dir, "windows", f"{window_id}.npz")
                save_window_npz(
                    out_path,
                    {
                        "imu": win["imu"].astype(np.float32),
                        "angles": win["angles"].astype(np.float32),
                        "time": win["time"].astype(np.float32),
                        "label": int(label_id),
                        "label_str": label_str if label_str is not None else "",
                        "subject_id": spec.subject_id,
                        "trial_id": spec.trial_id,
                        "task": task_label,
                        "imu_file": os.path.basename(imu_path),
                        "angles_file": os.path.basename(angle_path),
                        "labels_file": os.path.basename(label_path) if label_path else "",
                        "start_time": float(win["time"][0]),
                        "end_time": float(win["time"][-1]),
                        "fs": float(resample_hz),
                        "imu_cols": imu_cols,
                        "imu_channels": imu_cols,
                        "joint_names": angle_cols,
                        "joint_selection_mode": joint_mode,
                        "missing_requested_joints": missing_joints,
                        "alignment": align_info.status,
                        "overlap": align_info.overlap,
                        "start_offset": align_info.start_offset,
                    },
                )
                manifest_rows.append(
                    {
                        "path": os.path.relpath(out_path, processed_dir),
                        "subject_id": spec.subject_id,
                        "trial_id": spec.trial_id,
                        "task": task_label,
                        "imu_file": os.path.basename(imu_path),
                        "angles_file": os.path.basename(angle_path),
                        "labels_file": os.path.basename(label_path) if label_path else "",
                        "window_idx": idx,
                        "n_samples": win["imu"].shape[0],
                        "n_imu_channels": win["imu"].shape[1],
                        "n_joints": win["angles"].shape[1],
                        "joint_selection_mode": joint_mode,
                        "joint_names": json.dumps(angle_cols),
                        "label": int(label_id),
                        "label_str": label_str if label_str is not None else "",
                        "alignment": align_info.status,
                        "overlap": align_info.overlap,
                        "start_offset": align_info.start_offset,
                        "filtered": bool(imu_lowpass or angles_lowpass),
                        "normalised": norm_mode,
                        "segmentation": "fixed_windows",
                    }
                )
                windows_total += 1

            if trial_failed:
                continue

            processed_trials += 1
            subject_counts[spec.subject_id] += 1
            imu_selection_records.append(
                {
                    "subject_id": spec.subject_id,
                    "trial_id": spec.trial_id,
                    "imu_cols": imu_cols,
                    "imu_selection": imu_selection,
                }
            )

            if processed_trials <= int(config.get("plots", {}).get("n_example_trials", 6)):
                qc_path = plot_qc(os.path.join(output_dir, "figures"), f"{spec.subject_id}_{spec.trial_id}", imu_before, imu_df, ang_before, ang_df)
                plots.append(f"figures/{spec.subject_id}_{spec.trial_id}_resample.png")
                try:
                    shutil.copyfile(qc_path, os.path.join(run_dir, "plots", os.path.basename(qc_path)))
                except Exception:
                    pass

            if debug_n_trials and processed_trials >= int(debug_n_trials):
                break
        except Exception as exc:
            if isinstance(exc, MissingTargetJointsError):
                raise
            logging.exception("Failed processing trial %s/%s: %s", spec.subject_id, spec.trial_id, exc)
            dropped.append({"subject_id": spec.subject_id, "trial_id": spec.trial_id, "reason": "exception"})
            continue

    stats = {
        "processed_trials": processed_trials,
        "windows_total": windows_total,
        "subjects_processed": len([s for s in subject_counts if subject_counts[s] > 0]),
    }

    manifest_path = os.path.join(processed_dir, "manifests", "windows_manifest.csv")
    write_manifest(manifest_path, manifest_rows)

    stats_path = os.path.join(processed_dir, "manifests", "normalisation_stats.json")
    write_json(stats_path, {k: {kk: vv.tolist() for kk, vv in v.items()} for k, v in norm_stats.items()})
    imu_selection_path = os.path.join(processed_dir, "manifests", "imu_selection.json")
    write_json(imu_selection_path, {"trials": imu_selection_records})

    joint_report = {
        "preset": config.get("target_joint_preset"),
        "preset_list": target_joints or (
            GENERALISE_ALL_JOINTS if config.get("target_joint_preset") == "generalise_all" else []
        ),
        "top_missing_joints": missing_joint_counts.most_common(10),
        "indegrees_summary": indegrees_counts,
        "selection_mode_counts": dict(selection_mode_counts),
    }
    generate_report(output_dir, config, stats, dropped, plots, joint_report=joint_report)

    subject_rows = [{"subject_id": k, "n_trials": v} for k, v in sorted(subject_counts.items()) if v > 0]
    if subject_rows:
        pd.DataFrame(subject_rows).to_csv(os.path.join(run_dir, "tables", "subject_trial_counts.csv"), index=False)
    metrics_payload = {
        "phase": "phase2_preprocess",
        "processed_trials": processed_trials,
        "windows_total": windows_total,
        "subjects_processed": stats["subjects_processed"],
        "manifest_path": manifest_path,
        "label_map_path": label_map_path,
        "run_dir": run_dir,
    }
    write_metrics_json(run_dir, metrics_payload)

    latest_summary = {
        "phase": "phase2_preprocess",
        "run_dir": run_dir,
        "processed_trials": str(processed_trials),
        "windows_total": str(windows_total),
        "subjects_processed": str(stats["subjects_processed"]),
    }
    history_entry = f"- {time.strftime('%Y-%m-%d %H:%M:%S')} phase2_preprocess run_dir={run_dir} windows_total={windows_total}"
    docs_dir = os.path.join(PROJECT_ROOT, "docs")
    update_results_summary(docs_dir, latest_summary, history_entry=history_entry)
    figure_entries = [
        {
            "path": os.path.join(run_dir, "plots", os.path.basename(p)),
            "caption": "Preprocessing QC: IMU/angles before vs after resampling for an example trial.",
        }
        for p in plots
    ]
    if figure_entries:
        update_figure_catalog(docs_dir, figure_entries)

    logging.info("Phase 2 preprocessing complete. Windows: %d", windows_total)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
