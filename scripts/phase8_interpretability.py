#!/usr/bin/env python3
"""Phase 8: Interpretability analysis for IMU->angles student models."""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

try:
    import yaml  # type: ignore
except Exception:  # pragma: no cover
    yaml = None

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, os.pardir))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from gaitkd.models.student import StudentModel, TCNConfig as StudentTCNConfig, BiLSTMConfig as StudentBiLSTMConfig
from gaitkd.run_tracking import (
    build_run_context,
    resolve_repo_root,
    snapshot_config,
    update_figure_catalog,
    write_command,
    write_git_commit,
    write_metrics_json,
)
from gaitkd.interpretability import (
    AttributionSummary,
    build_baseline,
    fallback_channel_names,
    infer_sensor_and_component_names,
    integrated_gradients,
    occlusion_sensitivity,
    parse_imu_channel_meta,
    permutation_importance,
    set_seed,
    summarize_attributions,
)
from gaitkd.plotting_interpretability import (
    plot_channel_importance_bar,
    plot_example_window,
    plot_joint_importance,
    plot_time_channel_heatmap,
    plot_time_importance_curve,
)

DEFAULT_CONFIG = "./configs/phase8_interpretability.yaml"


def load_yaml_config(path: str) -> Dict[str, Any]:
    if yaml is None:
        raise RuntimeError("PyYAML is required to load Phase 8 config.")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def setup_logging(output_dir: str, run_dir: str | None = None) -> None:
    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(output_dir, "phase8.log")
    handlers = [logging.FileHandler(log_path, mode="w"), logging.StreamHandler()]
    if run_dir:
        handlers.append(logging.FileHandler(os.path.join(run_dir, "logs.txt"), mode="w"))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=handlers,
    )


def get_device(device_cfg: str) -> torch.device:
    if device_cfg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_cfg)


def loso_splits(df: pd.DataFrame, subject_column: str) -> List[Tuple[str, pd.DataFrame, pd.DataFrame]]:
    subjects = sorted(df[subject_column].dropna().unique().tolist())
    return [(subj, df[df[subject_column] != subj], df[df[subject_column] == subj]) for subj in subjects]


def _load_joint_names(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        try:
            loaded = json.loads(value)
            if isinstance(loaded, list):
                return [str(v) for v in loaded]
        except json.JSONDecodeError:
            return [value]
    if isinstance(value, list):
        return [str(v) for v in value]
    return [str(value)]


def _resolve_manifest_joints(df: pd.DataFrame) -> List[str]:
    if "joint_names" not in df.columns:
        raise ValueError("Manifest missing joint_names column; Phase 2 must store joint names.")
    unique_vals = df["joint_names"].dropna().unique().tolist()
    parsed = {tuple(_load_joint_names(v)) for v in unique_vals}
    if len(parsed) != 1:
        raise ValueError(f"Inconsistent joint_names in manifest: {sorted(parsed)}")
    return list(parsed.pop())


def _verify_checkpoint_targets(ckpt_path: str, target_joints: List[str], allow_mismatch: bool) -> None:
    meta_path = f"{ckpt_path}.meta.json"
    if not os.path.exists(meta_path):
        message = f"Checkpoint metadata missing: {meta_path}"
        if allow_mismatch:
            logging.warning("%s (override enabled)", message)
            return
        raise ValueError(message)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    ckpt_targets = meta.get("target_joints", [])
    if ckpt_targets != target_joints:
        message = f"Checkpoint target joints mismatch. ckpt={ckpt_targets} expected={target_joints}"
        if allow_mismatch:
            logging.warning("%s (override enabled)", message)
            return
        raise ValueError(message)


def _compute_zscore_stats(x: torch.Tensor, eps: float) -> Tuple[torch.Tensor, torch.Tensor]:
    mean = x.mean(dim=(0, 1), keepdim=True)
    std = x.std(dim=(0, 1), keepdim=True)
    std = torch.where(std < eps, torch.full_like(std, eps), std)
    return mean, std


def _apply_zscore(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (x - mean) / std


def _denormalize(y: np.ndarray, mean: Optional[torch.Tensor], std: Optional[torch.Tensor]) -> np.ndarray:
    if mean is None or std is None:
        return y
    mean_np = mean.cpu().numpy()
    std_np = std.cpu().numpy()
    return y * std_np + mean_np


def resolve_ckpt_path(cfg: Dict[str, Any], heldout_subject: str) -> str:
    if "path_template" in cfg:
        return cfg["path_template"].format(heldout_subject=heldout_subject, run_name=cfg.get("run_name", ""))
    root = cfg.get("root")
    fname = cfg.get("filename", "best.pt")
    if root:
        return os.path.join(root, heldout_subject, fname)
    raise ValueError("Checkpoint config must define path_template or root")


def preload_fold_tensors(
    df: pd.DataFrame,
    base_dir: str,
    max_windows: Optional[int],
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]], List[np.ndarray]]:
    X_list: List[np.ndarray] = []
    Y_list: List[np.ndarray] = []
    meta: List[Dict[str, Any]] = []
    times: List[np.ndarray] = []
    skipped = 0

    if max_windows is not None:
        df = df.head(int(max_windows))

    for _, row in df.iterrows():
        path = os.path.join(base_dir, str(row["path"]))
        try:
            npz = np.load(path, allow_pickle=True)
        except Exception:
            skipped += 1
            continue
        if "imu" not in npz or "angles" not in npz:
            skipped += 1
            continue
        X_list.append(np.array(npz["imu"], dtype=np.float32))
        Y_list.append(np.array(npz["angles"], dtype=np.float32))
        times.append(np.array(npz["time"], dtype=np.float32) if "time" in npz else np.array([]))
        meta_entry = {
            "subject_id": row.get("subject_id"),
            "trial_id": row.get("trial_id"),
            "path": path,
            "window_idx": row.get("window_idx"),
            "meta_raw": npz.get("__meta__", None),
        }
        meta.append(meta_entry)

    if skipped > 0:
        logging.warning("Skipped %d windows due to load errors", skipped)

    X = np.stack(X_list) if X_list else np.zeros((0, 1, 1), dtype=np.float32)
    Y = np.stack(Y_list) if Y_list else np.zeros((0, 1, 1), dtype=np.float32)
    return X, Y, meta, times


def select_examples(df: pd.DataFrame, subject_column: str, n_examples: int) -> pd.DataFrame:
    if n_examples <= 0:
        return df.head(0)
    sort_cols = [subject_column]
    for col in ["trial_id", "window_idx", "path"]:
        if col in df.columns:
            sort_cols.append(col)
    return df.sort_values(sort_cols).head(n_examples)


def _extract_channel_names(meta_list: List[Dict[str, Any]], n_channels: int) -> Tuple[List[str], List[str], List[str]]:
    for meta in meta_list:
        parsed = parse_imu_channel_meta(meta.get("meta_raw"))
        if parsed:
            names = parsed.get("imu_channels") or parsed.get("imu_cols")
            if isinstance(names, list) and len(names) == n_channels:
                sensors, components = infer_sensor_and_component_names([str(n) for n in names])
                return [str(n) for n in names], sensors, components
    return fallback_channel_names(n_channels)


def _build_sensor_groups(sensors: List[str]) -> Tuple[List[str], Dict[str, List[int]]]:
    mapping: Dict[str, List[int]] = {}
    for idx, name in enumerate(sensors):
        mapping.setdefault(name, []).append(idx)
    sensor_names = list(mapping.keys())
    return sensor_names, mapping


def _aggregate_sensor_scores(channel_scores: np.ndarray, sensor_names: List[str], mapping: Dict[str, List[int]]) -> np.ndarray:
    scores = np.zeros((len(sensor_names),), dtype=np.float32)
    for i, name in enumerate(sensor_names):
        idx = mapping[name]
        scores[i] = float(np.sum(channel_scores[idx]))
    return scores


def _compute_ig_for_joint(
    model: torch.nn.Module,
    X: torch.Tensor,
    baseline: torch.Tensor,
    joint_idx: int,
    mode: str,
    steps: int,
    batch_size: int,
) -> torch.Tensor:
    attrs: List[torch.Tensor] = []
    n = X.shape[0]
    for i in range(0, n, batch_size):
        x_batch = X[i : i + batch_size]
        base_batch = baseline[i : i + batch_size]
        attr = integrated_gradients(model, x_batch, base_batch, joint_idx, target_mode=mode, steps=steps)
        attrs.append(attr.cpu())
    return torch.cat(attrs, dim=0)


def _predict_batches(model: torch.nn.Module, X: torch.Tensor, batch_size: int) -> np.ndarray:
    preds: List[np.ndarray] = []
    n = X.shape[0]
    model.eval()
    with torch.no_grad():
        for i in range(0, n, batch_size):
            y = model(X[i : i + batch_size])[0]
            preds.append(y.cpu().numpy())
    return np.concatenate(preds, axis=0) if preds else np.zeros((0, 1, 1), dtype=np.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 8 interpretability analysis (LOSO, eval-only)")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--run-root", default="runs")
    parser.add_argument("--run-name", default=None)
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    run_ctx = build_run_context(__file__, args.run_root, args.run_name)
    run_dir = run_ctx["run_dir"]
    run_name = run_ctx["run_name"]

    setup_logging(config["outputs"]["output_dir"], run_dir=run_dir)
    logging.info("Phase 8 interpretability run_dir=%s", run_dir)

    snapshot_config(args.config, config, run_dir)
    write_command(run_dir, sys.argv)
    write_git_commit(run_dir, resolve_repo_root(SCRIPT_DIR))

    seed = int(config["cv"].get("seed", 42))
    set_seed(seed)

    manifest_path = config["data"]["manifest_path"]
    df = pd.read_csv(manifest_path)
    base_dir = os.path.abspath(os.path.join(os.path.dirname(manifest_path), os.pardir))

    target_joints = config["data"].get("target_joints")
    manifest_joints = _resolve_manifest_joints(df)
    if not target_joints:
        target_joints = manifest_joints
    if list(target_joints) != list(manifest_joints):
        raise ValueError("target_joints mismatch with manifest joint_names")

    subject_column = config["cv"].get("subject_column", "subject_id")
    folds = loso_splits(df, subject_column)
    max_folds = config["explanation"].get("n_folds") or config["explanation"].get("max_folds")
    if max_folds:
        folds = folds[: int(max_folds)]

    model_choice = str(config["explanation"].get("model_to_explain", "kd")).lower()
    model_keys = []
    if model_choice in {"kd", "both"}:
        model_keys.append("kd")
    if model_choice in {"baseline", "both"}:
        model_keys.append("baseline")

    fold_norm_cfg = config["data"].get("fold_normalization", {})
    fold_norm_enabled = bool(fold_norm_cfg.get("enabled", False))
    fold_norm_eps = float(fold_norm_cfg.get("eps", 1e-8))
    fold_norm_max_windows = fold_norm_cfg.get("max_windows")

    ig_cfg = config["explanation"]["integrated_gradients"]
    ig_steps = int(ig_cfg.get("steps", 16))
    ig_baseline_mode = str(ig_cfg.get("baseline", "zeros"))
    ig_mode = str(ig_cfg.get("mode", "per_joint_scalar"))

    occlusion_cfg = config["explanation"].get("occlusion", {})
    occlusion_enabled = bool(occlusion_cfg.get("enabled", True))
    occlusion_segments = int(occlusion_cfg.get("time_segments", 5))

    permutation_cfg = config["explanation"].get("permutation", {})
    permutation_enabled = bool(permutation_cfg.get("enabled", False))

    batch_size = int(config["explanation"].get("batch_size", 16))
    n_examples_per_fold = int(config["explanation"].get("n_examples_per_fold", 5))

    device = get_device(config["explanation"].get("device", "auto"))
    logging.info("Using device: %s", device)

    attribution_rows: List[Dict[str, Any]] = []
    by_joint_rows: List[Dict[str, Any]] = []
    example_rows: List[Dict[str, Any]] = []

    plot_paths: List[str] = []
    model_summaries: Dict[str, Dict[str, Any]] = {}
    global_channel_names: Optional[List[str]] = None
    global_sensor_names: Optional[List[str]] = None
    global_components: Optional[List[str]] = None

    for model_key in model_keys:
        model_summaries[model_key] = {
            "channel_by_fold": [],
            "time_by_fold": [],
            "heatmap_by_fold": [],
            "joint_by_fold": [],
            "occlusion_channel": [],
            "occlusion_time": [],
            "permutation_channel": [],
        }

    for heldout_subject, train_df, test_df in folds:
        logging.info("Fold heldout_subject=%s", heldout_subject)
        example_df = select_examples(test_df, subject_column, n_examples_per_fold)
        X_sel, Y_sel, meta_sel, times_sel = preload_fold_tensors(example_df, base_dir, None)

        if X_sel.size == 0:
            logging.warning("No windows selected for subject=%s", heldout_subject)
            continue

        X_train, Y_train, _, _ = preload_fold_tensors(train_df, base_dir, fold_norm_max_windows) if fold_norm_enabled else (None, None, None, None)
        X_tensor = torch.tensor(X_sel, device=device)
        Y_tensor = torch.tensor(Y_sel, device=device)

        imu_mean = None
        imu_std = None
        ang_mean = None
        ang_std = None
        if fold_norm_enabled and X_train is not None:
            X_train_t = torch.tensor(X_train, device=device)
            Y_train_t = torch.tensor(Y_train, device=device)
            imu_mean, imu_std = _compute_zscore_stats(X_train_t, fold_norm_eps)
            ang_mean, ang_std = _compute_zscore_stats(Y_train_t, fold_norm_eps)
            X_tensor = _apply_zscore(X_tensor, imu_mean, imu_std)
            Y_tensor = _apply_zscore(Y_tensor, ang_mean, ang_std)

        n_channels = X_tensor.shape[2]
        n_joints = Y_tensor.shape[2]
        if n_joints != len(target_joints):
            raise ValueError(f"Joint dim mismatch: {n_joints} expected={len(target_joints)}")

        channel_names, sensor_names_per_channel, components_per_channel = _extract_channel_names(meta_sel, n_channels)
        if global_channel_names is None:
            global_channel_names = channel_names
            global_sensor_names = sensor_names_per_channel
            global_components = components_per_channel
        sensor_group_names, sensor_mapping = _build_sensor_groups(sensor_names_per_channel)

        if ig_baseline_mode == "mean" and fold_norm_enabled and imu_mean is not None:
            baseline_mean = imu_mean.squeeze(0).squeeze(0)
        elif ig_baseline_mode == "mean":
            baseline_mean = X_tensor.mean(dim=(0, 1))
        else:
            baseline_mean = None

        baseline = build_baseline(X_tensor, ig_baseline_mode, mean=baseline_mean)

        for i, meta in enumerate(meta_sel):
            parsed = parse_imu_channel_meta(meta.get("meta_raw"))
            start_time = None
            end_time = None
            if parsed:
                start_time = parsed.get("start_time")
                end_time = parsed.get("end_time")
            example_rows.append(
                {
                    "subject_id": meta.get("subject_id"),
                    "trial_id": meta.get("trial_id"),
                    "window_file": meta.get("path"),
                    "start_time": start_time,
                    "end_time": end_time,
                    "seed": seed,
                    "model_used": model_choice,
                }
            )

        for model_key in model_keys:
            model_cfg = config["distilled_model"] if model_key == "kd" else config["baseline_model"]
            ckpt_cfg = config["checkpoints"]["distilled_student"] if model_key == "kd" else config["checkpoints"]["baseline_student"]
            ckpt_path = resolve_ckpt_path(ckpt_cfg, heldout_subject)
            _verify_checkpoint_targets(ckpt_path, list(target_joints), bool(config["data"].get("allow_mismatched_checkpoint_targets", False)))

            model = StudentModel(
                n_channels=n_channels,
                n_joints=n_joints,
                tcn_cfg=StudentTCNConfig(**model_cfg["tcn"]),
                lstm_cfg=StudentBiLSTMConfig(**model_cfg["bilstm"]),
                use_cls=bool(model_cfg.get("heads", {}).get("classification", False)),
            ).to(device)
            model.load_state_dict(torch.load(ckpt_path, map_location=device))
            model.eval()

            joint_attrs = []
            for joint_idx in range(n_joints):
                attr = _compute_ig_for_joint(model, X_tensor, baseline, joint_idx, ig_mode, ig_steps, batch_size)
                joint_attrs.append(attr)
                joint_scores = attr.abs().mean(dim=(0, 1)).numpy()
                for ch_idx, score in enumerate(joint_scores):
                    by_joint_rows.append(
                        {
                            "model": model_key,
                            "fold": heldout_subject,
                            "joint": target_joints[joint_idx],
                            "channel": channel_names[ch_idx],
                            "sensor_group": sensor_names_per_channel[ch_idx],
                            "component": components_per_channel[ch_idx],
                            "importance": float(score),
                        }
                    )

            joint_stack = torch.stack(joint_attrs, dim=0)  # (J, B, T, C)
            attr_all = joint_stack.abs().mean(dim=0)  # (B, T, C)
            summary = summarize_attributions(attr_all)

            for ch_idx, (mean_val, std_val) in enumerate(zip(summary.channel_importance, summary.channel_importance_std)):
                attribution_rows.append(
                    {
                        "model": model_key,
                        "fold": heldout_subject,
                        "channel": channel_names[ch_idx],
                        "sensor_group": sensor_names_per_channel[ch_idx],
                        "component": components_per_channel[ch_idx],
                        "importance_mean": float(mean_val),
                        "importance_std": float(std_val),
                    }
                )

            model_summaries[model_key]["channel_by_fold"].append(summary.channel_importance)
            model_summaries[model_key]["time_by_fold"].append(summary.time_importance)
            model_summaries[model_key]["heatmap_by_fold"].append(summary.heatmap)

            joint_fold_scores = []
            for joint_idx in range(n_joints):
                joint_scores = joint_attrs[joint_idx].abs().mean(dim=(0, 1)).numpy()
                joint_fold_scores.append(joint_scores)
            model_summaries[model_key]["joint_by_fold"].append(np.stack(joint_fold_scores, axis=0))

            if occlusion_enabled:
                occlusion = occlusion_sensitivity(model, X_tensor, Y_tensor, baseline, time_segments=occlusion_segments)
                model_summaries[model_key]["occlusion_channel"].append(occlusion.channel_delta)
                model_summaries[model_key]["occlusion_time"].append(occlusion.time_delta)

            if permutation_enabled:
                rng = np.random.default_rng(seed)
                delta_perm, _ = permutation_importance(model, X_tensor, Y_tensor, rng)
                model_summaries[model_key]["permutation_channel"].append(delta_perm)

            if model_key == model_keys[0]:
                preds = _predict_batches(model, X_tensor, batch_size)
                preds_denorm = _denormalize(preds, ang_mean, ang_std)
                y_true_denorm = _denormalize(Y_sel, ang_mean, ang_std)
                for idx in range(min(len(X_sel), config["outputs"].get("n_example_plots", 3))):
                    time_axis = times_sel[idx]
                    if time_axis.size == 0:
                        time_axis = np.linspace(0.0, 1.0, X_sel.shape[1])
                    time_importance = attr_all[idx].abs().mean(dim=1).cpu().numpy()
                    out_path = os.path.join(run_dir, "plots", "examples", f"example_{heldout_subject}_{idx:02d}.png")
                    os.makedirs(os.path.dirname(out_path), exist_ok=True)
                    plot_example_window(
                        time_axis,
                        y_true_denorm[idx],
                        preds_denorm[idx],
                        time_importance,
                        list(target_joints),
                        out_path,
                    )
                    plot_paths.append(os.path.relpath(out_path, run_dir))

    tables_dir = os.path.join(run_dir, "tables")
    plots_dir = os.path.join(run_dir, "plots")
    os.makedirs(tables_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    attribution_df = pd.DataFrame(attribution_rows)
    attribution_path = os.path.join(tables_dir, "attribution_summary.csv")
    attribution_df.to_csv(attribution_path, index=False)

    by_joint_df = pd.DataFrame(by_joint_rows)
    by_joint_path = os.path.join(tables_dir, "attribution_by_joint.csv")
    by_joint_df.to_csv(by_joint_path, index=False)

    example_df = pd.DataFrame(example_rows)
    example_path = os.path.join(tables_dir, "example_windows_index.csv")
    example_df.to_csv(example_path, index=False)

    figure_entries = []
    for model_key in model_keys:
        if not model_summaries[model_key]["channel_by_fold"]:
            continue
        channel_mean = np.mean(np.stack(model_summaries[model_key]["channel_by_fold"], axis=0), axis=0)
        time_mean = np.mean(np.stack(model_summaries[model_key]["time_by_fold"], axis=0), axis=0)
        heatmap_mean = np.mean(np.stack(model_summaries[model_key]["heatmap_by_fold"], axis=0), axis=0)
        joint_mean = np.mean(np.stack(model_summaries[model_key]["joint_by_fold"], axis=0), axis=0)

        if global_channel_names is not None and global_sensor_names is not None:
            channel_names = global_channel_names
            sensor_names_per_channel = global_sensor_names
        else:
            channel_names, sensor_names_per_channel, _ = _extract_channel_names(meta_sel, len(channel_mean))
        sensor_group_names, sensor_mapping = _build_sensor_groups(sensor_names_per_channel)
        sensor_scores = _aggregate_sensor_scores(channel_mean, sensor_group_names, sensor_mapping)

        out_bar = os.path.join(plots_dir, f"channel_importance_bar_{model_key}.png")
        plot_channel_importance_bar(channel_names, channel_mean, sensor_group_names, sensor_scores, out_bar)
        plot_paths.append(os.path.relpath(out_bar, run_dir))
        figure_entries.append({"path": out_bar, "caption": f"Phase 8 channel importance ({model_key})"})
        if model_key == model_keys[0]:
            out_bar_primary = os.path.join(plots_dir, "channel_importance_bar.png")
            plot_channel_importance_bar(channel_names, channel_mean, sensor_group_names, sensor_scores, out_bar_primary)
            plot_paths.append(os.path.relpath(out_bar_primary, run_dir))
            figure_entries.append({"path": out_bar_primary, "caption": "Phase 8 channel importance (primary model)"})

        out_time = os.path.join(plots_dir, f"time_importance_curve_{model_key}.png")
        segments = [(0.0, 20.0, "early"), (20.0, 80.0, "mid"), (80.0, 100.0, "late")]
        plot_time_importance_curve(time_mean, out_time, segments=segments)
        plot_paths.append(os.path.relpath(out_time, run_dir))
        figure_entries.append({"path": out_time, "caption": f"Phase 8 time importance ({model_key})"})
        if model_key == model_keys[0]:
            out_time_primary = os.path.join(plots_dir, "time_importance_curve.png")
            plot_time_importance_curve(time_mean, out_time_primary, segments=segments)
            plot_paths.append(os.path.relpath(out_time_primary, run_dir))
            figure_entries.append({"path": out_time_primary, "caption": "Phase 8 time importance (primary model)"})

        out_heat = os.path.join(plots_dir, f"time_x_channel_heatmap_{model_key}.png")
        plot_time_channel_heatmap(heatmap_mean, channel_names, out_heat, top_k=config["outputs"].get("heatmap_top_channels", 20))
        plot_paths.append(os.path.relpath(out_heat, run_dir))
        figure_entries.append({"path": out_heat, "caption": f"Phase 8 time-channel heatmap ({model_key})"})
        if model_key == model_keys[0]:
            out_heat_primary = os.path.join(plots_dir, "time_x_channel_heatmap.png")
            plot_time_channel_heatmap(heatmap_mean, channel_names, out_heat_primary, top_k=config["outputs"].get("heatmap_top_channels", 20))
            plot_paths.append(os.path.relpath(out_heat_primary, run_dir))
            figure_entries.append({"path": out_heat_primary, "caption": "Phase 8 time-channel heatmap (primary model)"})

        joint_dir = os.path.join(plots_dir, "by_joint_channel_importance")
        os.makedirs(joint_dir, exist_ok=True)
        for j_idx, joint_name in enumerate(target_joints):
            out_joint = os.path.join(joint_dir, f"{model_key}_{joint_name}.png")
            plot_joint_importance(joint_name, channel_names, joint_mean[j_idx], out_joint)
            plot_paths.append(os.path.relpath(out_joint, run_dir))
            figure_entries.append({"path": out_joint, "caption": f"Phase 8 joint importance {joint_name} ({model_key})"})

    report_path = os.path.join(run_dir, "phase8_report.md")
    output_report = os.path.join(config["outputs"]["output_dir"], "phase8_report.md")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Phase 8 Interpretability Report\n\n")
        f.write("## Methods\n")
        f.write(f"- Integrated Gradients (steps={ig_steps}, mode={ig_mode}, baseline={ig_baseline_mode}).\n")
        if occlusion_enabled:
            f.write(f"- Occlusion sensitivity (channel + {occlusion_segments} time segments).\n")
        else:
            f.write("- Occlusion sensitivity disabled.\n")
        if permutation_enabled:
            f.write("- Permutation importance enabled.\n")
        else:
            f.write("- Permutation importance disabled.\n")
        f.write("\n## Findings (Summary)\n")
        for model_key in model_keys:
            if not model_summaries[model_key]["channel_by_fold"]:
                continue
            channel_mean = np.mean(np.stack(model_summaries[model_key]["channel_by_fold"], axis=0), axis=0)
            if global_channel_names is not None and global_sensor_names is not None:
                channel_names = global_channel_names
                sensor_names_per_channel = global_sensor_names
            else:
                channel_names, sensor_names_per_channel, _ = _extract_channel_names(meta_sel, len(channel_mean))
            sensor_group_names, sensor_mapping = _build_sensor_groups(sensor_names_per_channel)
            sensor_scores = _aggregate_sensor_scores(channel_mean, sensor_group_names, sensor_mapping)
            top_sensor_idx = int(np.argmax(sensor_scores))
            top_channel_idx = int(np.argmax(channel_mean))
            f.write(f"- {model_key}: top sensor group = {sensor_group_names[top_sensor_idx]}\n")
            f.write(f"- {model_key}: top channel = {channel_names[top_channel_idx]}\n")
        f.write("\n## Time Phases\n")
        f.write("- Gait events not provided; reporting early/mid/late window segments (0-20%, 20-80%, 80-100%).\n")
        f.write("\n## Limitations\n")
        f.write("- Saliency reflects sensitivity, not causal influence.\n")
        f.write("- Stance/swing requires gait events; current analysis uses window segments as proxy.\n")
        f.write("\n## Outputs\n")
        f.write(f"- tables/attribution_summary.csv: {attribution_path}\n")
        f.write(f"- tables/attribution_by_joint.csv: {by_joint_path}\n")
        f.write(f"- tables/example_windows_index.csv: {example_path}\n")
        f.write(f"- plots/: {plots_dir}\n")

    os.makedirs(os.path.dirname(output_report), exist_ok=True)
    with open(output_report, "w", encoding="utf-8") as f_out:
        with open(report_path, "r", encoding="utf-8") as f_in:
            f_out.write(f_in.read())

    if figure_entries:
        update_figure_catalog(os.path.join(PROJECT_ROOT, "docs"), figure_entries)

    metrics_payload = {
        "phase": "phase8_interpretability",
        "run_dir": run_dir,
        "models": model_keys,
        "n_folds": len(folds),
        "n_examples_per_fold": n_examples_per_fold,
        "ig_steps": ig_steps,
    }
    write_metrics_json(run_dir, metrics_payload)

    logging.info("Phase 8 complete. Report: %s", report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
