#!/usr/bin/env python3
"""Phase 6: IMU-only student distilled from teacher with LOSO evaluation."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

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
from gaitkd.eval import rmse, rmse_per_joint, r2_score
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
from gaitkd.distillation import (
    DistillationLoss,
    build_cache_key,
    compute_teacher_outputs,
    count_parameters,
    load_teacher,
    load_teacher_cache,
    resolve_checkpoint_path,
    save_teacher_cache,
)


DEFAULT_CONFIG = "./configs/phase6_student_distilled.yaml"


def load_yaml_config(path: str) -> Dict[str, Any]:
    if yaml is None:
        raise RuntimeError("PyYAML is required to load Phase 6 config.")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def setup_logging(output_dir: str, run_dir: str | None = None) -> None:
    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(output_dir, "phase6.log")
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


def get_amp_enabled(device: torch.device, use_amp: bool, allow_mps: bool) -> bool:
    if not use_amp:
        return False
    if device.type == "cuda":
        return True
    if device.type == "mps" and allow_mps:
        return True
    return False


def loso_splits(df: pd.DataFrame, subject_column: str) -> List[Tuple[str, pd.DataFrame, pd.DataFrame]]:
    subjects = sorted(df[subject_column].dropna().unique().tolist())
    return [(subj, df[df[subject_column] != subj], df[df[subject_column] == subj]) for subj in subjects]


def preload_fold_tensors(
    df: pd.DataFrame,
    base_dir: str,
    max_windows: int | None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    X_list = []
    Y_list = []
    L_list = []
    meta: List[Dict[str, Any]] = []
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
        L_list.append(int(npz["label"]) if "label" in npz else -1)
        meta.append({"subject_id": row.get("subject_id"), "trial_id": row.get("trial_id"), "path": path})

    if skipped > 0:
        logging.warning("Skipped %d windows due to load errors", skipped)

    X = np.stack(X_list) if X_list else np.zeros((0, 1, 1), dtype=np.float32)
    Y = np.stack(Y_list) if Y_list else np.zeros((0, 1, 1), dtype=np.float32)
    L = np.array(L_list, dtype=np.int64) if L_list else np.zeros((0,), dtype=np.int64)
    return X, Y, L, meta


def _compute_zscore_stats(x: torch.Tensor, eps: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-channel z-score stats over (N, T, C) tensor."""
    mean = x.mean(dim=(0, 1), keepdim=True)
    std = x.std(dim=(0, 1), keepdim=True)
    std = torch.where(std < eps, torch.full_like(std, eps), std)
    return mean, std


def _apply_zscore(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (x - mean) / std


def train_one_epoch_distill(
    model: nn.Module,
    teacher: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: DistillationLoss,
    device: torch.device,
    grad_clip: float,
    amp_enabled: bool,
    scaler: torch.cuda.amp.GradScaler | None,
    use_cache: bool,
) -> Tuple[float, float, float, float]:
    model.train()
    total = 0.0
    hard_total = 0.0
    soft_total = 0.0
    smooth_total = 0.0
    count = 0
    for batch in loader:
        if use_cache:
            x, y_true, y_teacher = batch[0], batch[1], batch[2]
        else:
            x, y_true = batch[0], batch[1]
            with torch.no_grad():
                y_teacher = teacher(y_true.to(device))[0].detach()
        x = x.to(device)
        y_true = y_true.to(device)
        y_teacher = y_teacher.to(device)

        optimizer.zero_grad()
        if amp_enabled and scaler is not None:
            with torch.cuda.amp.autocast():
                y_pred, _ = model(x)
                loss, hard_loss, soft_loss, smooth_loss = loss_fn(y_pred, y_true, y_teacher)
            scaler.scale(loss).backward()
            if grad_clip and grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            y_pred, _ = model(x)
            loss, hard_loss, soft_loss, smooth_loss = loss_fn(y_pred, y_true, y_teacher)
            loss.backward()
            if grad_clip and grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        total += float(loss.item())
        hard_total += float(hard_loss.item())
        soft_total += float(soft_loss.item())
        smooth_total += float(smooth_loss.item())
        count += 1
    denom = max(count, 1)
    return total / denom, hard_total / denom, soft_total / denom, smooth_total / denom


def evaluate_regression(model: nn.Module, loader: DataLoader, device: torch.device, amp_enabled: bool) -> Tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    preds = []
    trues = []
    with torch.no_grad():
        for batch in loader:
            x, y = batch[0], batch[1]
            x = x.to(device)
            y = y.to(device)
            if amp_enabled and device.type == "cuda":
                with torch.cuda.amp.autocast():
                    y_pred, _ = model(x)
            else:
                y_pred, _ = model(x)
            preds.append(y_pred.cpu().numpy())
            trues.append(y.cpu().numpy())
    if not preds:
        return 0.0, 0.0, np.array([]), np.array([]), np.array([])
    y_pred = np.concatenate(preds, axis=0)
    y_true = np.concatenate(trues, axis=0)
    return rmse(y_true, y_pred), r2_score(y_true, y_pred), rmse_per_joint(y_true, y_pred), y_true, y_pred


def evaluate_teacher(teacher: nn.Module, loader: DataLoader, device: torch.device, amp_enabled: bool) -> float:
    teacher.eval()
    preds = []
    trues = []
    with torch.no_grad():
        for batch in loader:
            y = batch[1].to(device)
            if amp_enabled and device.type == "cuda":
                with torch.cuda.amp.autocast():
                    y_pred, _ = teacher(y)
            else:
                y_pred, _ = teacher(y)
            preds.append(y_pred.cpu().numpy())
            trues.append(y.cpu().numpy())
    if not preds:
        return 0.0
    y_pred = np.concatenate(preds, axis=0)
    y_true = np.concatenate(trues, axis=0)
    return rmse(y_true, y_pred)


def plot_rmse_per_fold(out_dir: str, rows: List[Dict[str, Any]], plot_subdir: str = "figures") -> str:
    import matplotlib.pyplot as plt

    subjects = [r["heldout_subject"] for r in rows]
    rmses = [r["rmse"] for r in rows]
    plt.figure(figsize=(10, 4))
    plt.bar(subjects, rmses)
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("RMSE")
    plt.title("Distilled student LOSO RMSE per subject")
    plt.tight_layout()
    path = os.path.join(out_dir, plot_subdir, "rmse_per_subject.png")
    plt.savefig(path, dpi=150)
    plt.close()
    return f"{plot_subdir}/rmse_per_subject.png"


def plot_per_joint_rmse(out_dir: str, joint_names: List[str], values_mean: np.ndarray, values_std: np.ndarray, plot_subdir: str = "figures") -> str:
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 4))
    plt.bar(joint_names, values_mean, yerr=values_std)
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("RMSE")
    plt.title("Per-joint RMSE (mean±std)")
    plt.tight_layout()
    path = os.path.join(out_dir, plot_subdir, "rmse_per_joint.png")
    plt.savefig(path, dpi=150)
    plt.close()
    return f"{plot_subdir}/rmse_per_joint.png"


def plot_learning_curve(out_dir: str, histories: List[Dict[str, List[float]]], plot_subdir: str = "figures") -> str | None:
    import matplotlib.pyplot as plt

    if not histories:
        return None
    max_len = max(len(h["train_rmse"]) for h in histories)
    train_mat = np.full((len(histories), max_len), np.nan, dtype=np.float32)
    val_mat = np.full((len(histories), max_len), np.nan, dtype=np.float32)
    for i, hist in enumerate(histories):
        train = np.array(hist["train_rmse"], dtype=np.float32)
        val = np.array(hist["val_rmse"], dtype=np.float32)
        train_mat[i, : train.shape[0]] = train
        val_mat[i, : val.shape[0]] = val
    train_mean = np.nanmean(train_mat, axis=0)
    val_mean = np.nanmean(val_mat, axis=0)

    plt.figure(figsize=(6, 4))
    plt.plot(train_mean, label="train_rmse")
    plt.plot(val_mean, label="val_rmse")
    plt.xlabel("Epoch")
    plt.ylabel("RMSE")
    plt.title("Learning Curves (mean across folds)")
    plt.legend()
    plt.tight_layout()
    path = os.path.join(out_dir, plot_subdir, "learning_curves.png")
    plt.savefig(path, dpi=150)
    plt.close()
    return f"{plot_subdir}/learning_curves.png"


def save_examples(
    out_dir: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_total: int,
    plot_subdir: str = "figures",
) -> List[str]:
    import matplotlib.pyplot as plt

    paths = []
    if y_true.size == 0:
        return paths
    n_total = min(n_total, y_true.shape[0])
    for i in range(n_total):
        plt.figure(figsize=(10, 4))
        plt.plot(y_true[i, :, 0], label="true")
        plt.plot(y_pred[i, :, 0], label="pred")
        plt.legend()
        plt.title(f"Example {i}")
        plt.tight_layout()
        fname = f"{plot_subdir}/example_{i}.png"
        plt.savefig(os.path.join(out_dir, fname), dpi=150)
        plt.close()
        paths.append(fname)
    return paths


def plot_pred_vs_true(out_dir: str, y_true: np.ndarray, y_pred: np.ndarray, plot_subdir: str = "figures") -> str | None:
    """Plot predicted vs true scatter for a single joint."""
    import matplotlib.pyplot as plt

    if y_true.size == 0:
        return None
    y_true_flat = y_true[..., 0].ravel()
    y_pred_flat = y_pred[..., 0].ravel()
    n = min(2000, y_true_flat.shape[0])
    if n == 0:
        return None
    idx = np.linspace(0, y_true_flat.shape[0] - 1, n).astype(int)
    plt.figure(figsize=(5, 5))
    plt.scatter(y_true_flat[idx], y_pred_flat[idx], s=8, alpha=0.5)
    plt.xlabel("True")
    plt.ylabel("Predicted")
    plt.title("Predicted vs True (joint 0)")
    plt.tight_layout()
    path = os.path.join(out_dir, plot_subdir, "pred_vs_true.png")
    plt.savefig(path, dpi=150)
    plt.close()
    return f"{plot_subdir}/pred_vs_true.png"


def plot_error_hist(out_dir: str, y_true: np.ndarray, y_pred: np.ndarray, plot_subdir: str = "figures") -> str | None:
    """Plot error distribution histogram."""
    import matplotlib.pyplot as plt

    if y_true.size == 0:
        return None
    err = (y_pred - y_true).ravel()
    if err.size == 0:
        return None
    plt.figure(figsize=(6, 4))
    plt.hist(err, bins=50, alpha=0.8)
    plt.xlabel("Prediction Error")
    plt.ylabel("Count")
    plt.title("Error Distribution")
    plt.tight_layout()
    path = os.path.join(out_dir, plot_subdir, "error_hist.png")
    plt.savefig(path, dpi=150)
    plt.close()
    return f"{plot_subdir}/error_hist.png"


def _validate_manifest(df: pd.DataFrame, subject_column: str) -> None:
    """Validate manifest structure."""
    required = {"path", subject_column}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Manifest missing required columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("Manifest is empty after filtering.")


def _load_joint_names(value: object) -> List[str]:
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


def _resolve_student_capacity_legacy(model_cfg: Dict[str, Any], capacity_cfg: Dict[str, Any]) -> Dict[str, Any]:
    preset = str(capacity_cfg.get("preset", "baseline")).lower()
    if preset == "baseline":
        return model_cfg
    if preset == "medium":
        return {
            **model_cfg,
            "tcn": {"channels": [64, 64, 128], "kernel_size": 5, "dropout": 0.2},
            "bilstm": {"hidden_size": 128, "num_layers": 1, "dropout": 0.1, "bidirectional": True},
        }
    if preset == "large":
        return {
            **model_cfg,
            "tcn": {"channels": [64, 128, 128], "kernel_size": 5, "dropout": 0.2},
            "bilstm": {"hidden_size": 128, "num_layers": 1, "dropout": 0.1, "bidirectional": True},
        }
    logging.warning("Unknown student capacity preset=%s; using baseline config", preset)
    return model_cfg


def _merge_student_preset(model_cfg: Dict[str, Any], preset_cfg: Dict[str, Any]) -> Dict[str, Any]:
    tcn_cfg = dict(model_cfg.get("tcn", {}))
    if "tcn_channels" in preset_cfg:
        tcn_cfg["channels"] = list(preset_cfg["tcn_channels"])
    if "conv_type" in preset_cfg:
        tcn_cfg["conv_type"] = preset_cfg["conv_type"]
    if "bottleneck_ratio" in preset_cfg:
        tcn_cfg["bottleneck_ratio"] = preset_cfg["bottleneck_ratio"]
    if "conv_groups" in preset_cfg:
        tcn_cfg["conv_groups"] = preset_cfg["conv_groups"]

    rnn_cfg = dict(model_cfg.get("bilstm", {}))
    if "rnn_hidden" in preset_cfg:
        rnn_cfg["hidden_size"] = preset_cfg["rnn_hidden"]
    if "rnn_num_layers" in preset_cfg:
        rnn_cfg["num_layers"] = preset_cfg["rnn_num_layers"]
    if "bidirectional" in preset_cfg:
        rnn_cfg["bidirectional"] = preset_cfg["bidirectional"]
    if "rnn_type" in preset_cfg:
        rnn_cfg["rnn_type"] = preset_cfg["rnn_type"]

    merged = dict(model_cfg)
    merged["tcn"] = tcn_cfg
    merged["bilstm"] = rnn_cfg
    return merged


def _resolve_student_model_cfg(
    config: Dict[str, Any],
    capacity_cfg: Dict[str, Any],
) -> Tuple[Dict[str, Any], Optional[int], str, bool]:
    preset = str(capacity_cfg.get("preset", "baseline"))
    presets_cfg = config.get("student_capacity_presets", {}) or {}
    if preset in presets_cfg:
        preset_cfg = presets_cfg[preset] or {}
        model_cfg = _merge_student_preset(config["model"], preset_cfg)
        param_budget = preset_cfg.get("param_budget", capacity_cfg.get("param_budget"))
        return model_cfg, (int(param_budget) if param_budget is not None else None), preset, True
    model_cfg = _resolve_student_capacity_legacy(config["model"], capacity_cfg)
    param_budget = capacity_cfg.get("param_budget", config.get("param_budget"))
    return model_cfg, (int(param_budget) if param_budget is not None else None), preset, False


def _count_student_params(model_cfg: Dict[str, Any], n_channels: int, n_joints: int) -> Tuple[int, int]:
    student = StudentModel(
        n_channels=n_channels,
        n_joints=n_joints,
        tcn_cfg=StudentTCNConfig(**model_cfg["tcn"]),
        lstm_cfg=StudentBiLSTMConfig(**model_cfg["bilstm"]),
        use_cls=bool(model_cfg.get("heads", {}).get("classification", False)),
        n_classes=model_cfg.get("classification_head", {}).get("num_classes"),
    )
    return count_parameters(student)


def _next_lower_hidden(current: int) -> Optional[int]:
    candidates = [128, 96, 64]
    if current > candidates[0]:
        return candidates[0]
    if current in candidates:
        idx = candidates.index(current)
        if idx + 1 < len(candidates):
            return candidates[idx + 1]
        return None
    for value in candidates:
        if current > value:
            return value
    return None


def _reduce_largest_channel(channels: List[int], step: int = 16, min_ch: int = 16) -> bool:
    if not channels:
        return False
    idx = int(np.argmax(channels))
    if channels[idx] <= min_ch:
        return False
    channels[idx] = max(min_ch, channels[idx] - step)
    return True


def _apply_param_budget_search(
    model_cfg: Dict[str, Any],
    n_channels: int,
    n_joints: int,
    param_budget: int,
) -> Tuple[Dict[str, Any], int, List[str]]:
    adjusted = json.loads(json.dumps(model_cfg))
    adjustments: List[str] = []
    total, _ = _count_student_params(adjusted, n_channels, n_joints)
    if total <= param_budget:
        return adjusted, total, adjustments

    # Step 1: reduce rnn_hidden 128 -> 96 -> 64
    next_hidden = _next_lower_hidden(int(adjusted["bilstm"]["hidden_size"]))
    while next_hidden is not None and total > param_budget:
        adjusted["bilstm"]["hidden_size"] = next_hidden
        adjustments.append(f"rnn_hidden={next_hidden}")
        total, _ = _count_student_params(adjusted, n_channels, n_joints)
        next_hidden = _next_lower_hidden(int(adjusted["bilstm"]["hidden_size"]))

    # Step 2: disable bidirectionality
    if total > param_budget and bool(adjusted["bilstm"].get("bidirectional", True)):
        adjusted["bilstm"]["bidirectional"] = False
        adjustments.append("bidirectional=false")
        total, _ = _count_student_params(adjusted, n_channels, n_joints)

    # Step 3: reduce largest TCN channel once
    if total > param_budget:
        tcn_channels = list(adjusted["tcn"]["channels"])
        if _reduce_largest_channel(tcn_channels):
            adjusted["tcn"]["channels"] = tcn_channels
            adjustments.append(f"tcn_channels={tcn_channels}")
            total, _ = _count_student_params(adjusted, n_channels, n_joints)

    # Step 4: enable depthwise separable conv
    if total > param_budget and adjusted["tcn"].get("conv_type", "standard") != "depthwise_separable":
        adjusted["tcn"]["conv_type"] = "depthwise_separable"
        adjustments.append("conv_type=depthwise_separable")
        total, _ = _count_student_params(adjusted, n_channels, n_joints)

    # Step 5: reduce TCN channels again if still too large
    tcn_channels = list(adjusted["tcn"]["channels"])
    while total > param_budget and _reduce_largest_channel(tcn_channels):
        adjusted["tcn"]["channels"] = tcn_channels
        adjustments.append(f"tcn_channels={tcn_channels}")
        total, _ = _count_student_params(adjusted, n_channels, n_joints)

    return adjusted, total, adjustments


def _load_metrics_map(path: str, subject_column: str) -> Dict[str, float]:
    if not path or not os.path.exists(path):
        return {}
    df = pd.read_csv(path)
    subject_col = None
    if "heldout_subject" in df.columns:
        subject_col = "heldout_subject"
    elif subject_column in df.columns:
        subject_col = subject_column
    if subject_col is None or "rmse" not in df.columns:
        return {}
    return {str(row[subject_col]): float(row["rmse"]) for _, row in df.iterrows()}


def _hash_tensor(tensor: torch.Tensor) -> str:
    data = tensor.detach().cpu().numpy().tobytes()
    return hashlib.sha1(data).hexdigest()[:12]


def _format_suffix(value: float) -> str:
    return f"{value}".replace(".", "p")


def _alpha_schedule_value(alpha: float, schedule: str, epoch: int, total_epochs: int, stage1_epochs: int) -> float:
    if schedule == "constant":
        return alpha
    denom = max(total_epochs - max(stage1_epochs, 0) - 1, 1)
    progress = min(max(epoch - stage1_epochs, 0), denom) / denom
    if schedule == "linear":
        return alpha * progress
    if schedule == "cosine":
        return alpha * (0.5 * (1.0 - np.cos(np.pi * progress)))
    raise ValueError(f"Unsupported alpha_schedule={schedule}")


def _infer_dims_from_manifest(manifest_path: str) -> Tuple[int, int]:
    df = pd.read_csv(manifest_path)
    df = df.dropna(subset=["path"]).reset_index(drop=True)
    if df.empty:
        raise ValueError("Manifest is empty; cannot infer input dimensions.")
    base_dir = os.path.abspath(os.path.join(os.path.dirname(manifest_path), os.pardir))
    for _, row in df.iterrows():
        path = os.path.join(base_dir, str(row["path"]))
        if not os.path.exists(path):
            continue
        npz = np.load(path, allow_pickle=True)
        if "imu" not in npz or "angles" not in npz:
            continue
        imu = np.array(npz["imu"])
        angles = np.array(npz["angles"])
        return int(imu.shape[-1]), int(angles.shape[-1])
    raise ValueError("Unable to infer dimensions from manifest paths.")


def _run_param_sanity_check(config: Dict[str, Any], run_dir: str) -> str:
    presets = config.get("student_capacity_presets", {}) or {}
    if not presets:
        raise ValueError("student_capacity_presets missing for param sanity check.")
    n_channels, n_joints = _infer_dims_from_manifest(config["data"]["manifest_path"])
    rows = []
    for preset_name, preset_cfg in presets.items():
        model_cfg = _merge_student_preset(config["model"], preset_cfg)
        param_budget = preset_cfg.get("param_budget")
        adjustments = []
        total, _ = _count_student_params(model_cfg, n_channels, n_joints)
        if param_budget is not None:
            model_cfg, total, adjustments = _apply_param_budget_search(
                model_cfg, n_channels, n_joints, int(param_budget)
            )
        rows.append(
            {
                "preset": preset_name,
                "total_params": total,
                "param_budget": param_budget,
                "meets_budget": bool(param_budget is not None and total <= int(param_budget)),
                "tcn_channels": model_cfg["tcn"]["channels"],
                "conv_type": model_cfg["tcn"].get("conv_type", "standard"),
                "bottleneck_ratio": model_cfg["tcn"].get("bottleneck_ratio"),
                "rnn_type": model_cfg["bilstm"].get("rnn_type", "bilstm"),
                "rnn_hidden": model_cfg["bilstm"]["hidden_size"],
                "rnn_num_layers": model_cfg["bilstm"]["num_layers"],
                "bidirectional": model_cfg["bilstm"]["bidirectional"],
                "adjustments": ",".join(adjustments),
            }
        )
    out_path = os.path.join(run_dir, "tables", "param_sanity_check.csv")
    pd.DataFrame(rows).to_csv(out_path, index=False)
    logging.info("Param sanity check written: %s", out_path)
    return out_path


def run_phase(
    config: Dict[str, Any],
    args: argparse.Namespace,
    run_dir: str,
    run_name: str,
    distill_overrides: Dict[str, Any] | None = None,
    update_docs: bool = True,
) -> Dict[str, Any]:
    distill_cfg = dict(config.get("distillation", {}))
    if distill_overrides:
        distill_cfg.update(distill_overrides)

    output_base = config["outputs"]["output_dir"]
    results_base = config["outputs"]["results_dir"]
    model_base = config["outputs"]["model_dir"]
    output_dir = os.path.join(output_base, run_name)
    results_dir = os.path.join(results_base, run_name)
    model_dir = os.path.join(model_base, run_name)
    os.makedirs(os.path.join(output_dir, "figures"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "plots"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "tables"), exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    snapshot_config(None, config, run_dir)
    write_command(run_dir, sys.argv)
    write_git_commit(run_dir, resolve_repo_root(SCRIPT_DIR))

    df = pd.read_csv(config["data"]["manifest_path"])
    df = df.dropna(subset=["path", config["cv"]["subject_column"]]).reset_index(drop=True)
    _validate_manifest(df, config["cv"]["subject_column"])

    target_joints = list(config.get("data", {}).get("target_joints", []) or [])
    strict_target_check = bool(config.get("data", {}).get("strict_target_check", True))
    allow_mismatch = bool(config.get("data", {}).get("allow_mismatched_checkpoint_targets", False))
    if not target_joints:
        raise ValueError("target_joints must be set in config for distillation.")
    manifest_joints = _resolve_manifest_joints(df)
    if strict_target_check and manifest_joints != target_joints:
        raise ValueError(f"Manifest joint names do not match target_joints. manifest={manifest_joints} config={target_joints}")
    if "n_joints" in df.columns:
        unique_n = sorted(df["n_joints"].dropna().unique().tolist())
        if len(unique_n) != 1 or int(unique_n[0]) != len(target_joints):
            raise ValueError(f"Manifest n_joints mismatch. manifest={unique_n} expected={len(target_joints)}")

    fold_norm_cfg = config.get("data", {}).get("fold_normalization", {}) or {}
    fold_norm_enabled = bool(fold_norm_cfg.get("enabled", False))
    if fold_norm_enabled and "normalised" in df.columns:
        non_none = df["normalised"].astype(str).str.lower().ne("none").any()
        if non_none:
            raise ValueError("Fold normalization enabled but manifest indicates pre-normalized data.")

    debug_cfg = config.get("debug", {})
    if debug_cfg.get("max_subjects") is not None:
        keep = sorted(df[config["cv"]["subject_column"]].unique())[: int(debug_cfg["max_subjects"])]
        df = df[df[config["cv"]["subject_column"]].isin(keep)]

    device = get_device(config["training"]["device"])
    perf_cfg = config.get("performance", {})
    amp_enabled = get_amp_enabled(device, bool(config["training"].get("use_amp", True)), bool(perf_cfg.get("allow_amp_on_mps", False)))
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    logging.info("Using device: %s", device)
    logging.info("AMP enabled: %s", amp_enabled)
    logging.info("Target joints (ordered): %s", target_joints)

    random.seed(config["cv"]["seed"])
    np.random.seed(config["cv"]["seed"])
    torch.manual_seed(config["cv"]["seed"])

    base_dir = os.path.abspath(os.path.join(os.path.dirname(config["data"]["manifest_path"]), os.pardir))
    splits = loso_splits(df, config["cv"]["subject_column"])
    if debug_cfg.get("max_folds") is not None:
        splits = splits[: int(debug_cfg["max_folds"])]

    alpha = float(distill_cfg.get("alpha", 0.0))
    temperature = float(distill_cfg.get("temperature", 1.0))
    beta = float(distill_cfg.get("beta", 0.0))
    cache_mode = str(distill_cfg.get("cache_mode", "on_the_fly"))
    cache_root = str(distill_cfg.get("cache_dir", "./data/processed/phase6"))
    cache_refresh = bool(distill_cfg.get("cache_refresh", False))
    cache_val = bool(distill_cfg.get("cache_val", False))
    baseline_eps = float(distill_cfg.get("baseline_epsilon", 0.0))
    distill_mode = str(distill_cfg.get("distill_mode", "mse_scaled"))
    if distill_mode != "mse_scaled":
        raise ValueError(f"Unsupported distill_mode={distill_mode}")
    if cache_mode not in {"on_the_fly", "cached"}:
        logging.warning("Unknown cache_mode=%s; falling back to on_the_fly", cache_mode)
        cache_mode = "on_the_fly"
    if cache_mode == "on_the_fly":
        logging.warning("cache_mode=on_the_fly may be less deterministic than cached outputs")

    schedule_cfg = distill_cfg.get("two_stage", distill_cfg.get("schedule", {})) or {}
    stage1_epochs = int(schedule_cfg.get("stage1_epochs", 0)) if schedule_cfg.get("enabled", False) else 0
    min_epochs = int(schedule_cfg.get("min_epochs", 0))
    alpha_schedule = str(distill_cfg.get("alpha_schedule", "constant")).lower()

    capacity_cfg = config.get("student_capacity", {}) or {}
    model_cfg, param_budget, capacity_preset, preset_mode = _resolve_student_model_cfg(config, capacity_cfg)
    logging.info("Student capacity preset: %s", capacity_preset)
    if param_budget is not None:
        logging.info("Student param_budget: %d", param_budget)

    logging.info(
        "Distillation alpha=%.3f temperature=%.3f beta=%.3f mode=%s cache_mode=%s alpha_schedule=%s stage1_epochs=%d",
        alpha,
        temperature,
        beta,
        distill_mode,
        cache_mode,
        alpha_schedule,
        stage1_epochs,
    )

    teacher_ckpt_cfg = distill_cfg.get("teacher_checkpoints", {})
    teacher_metrics_map = _load_metrics_map(distill_cfg.get("teacher_metrics_path", ""), config["cv"]["subject_column"])
    baseline_metrics_map = _load_metrics_map(distill_cfg.get("baseline_metrics_path", ""), config["cv"]["subject_column"])

    metrics_rows: List[Dict[str, Any]] = []
    joint_rmse_all: List[np.ndarray] = []
    example_plots: List[str] = []
    learning_histories: List[Dict[str, List[float]]] = []
    adjusted_model_cfg: Optional[Dict[str, Any]] = None
    student_total_ref: Optional[int] = None
    teacher_total_ref: Optional[int] = None
    reduction_pct_ref: Optional[float] = None
    param_adjustments: List[str] = []
    ref_n_channels: Optional[int] = None
    ref_n_joints: Optional[int] = None

    for heldout_subject, train_df, test_df in splits:
        train_subjects = sorted(train_df[config["cv"]["subject_column"]].unique())
        val_subject = train_subjects[0] if train_subjects else None
        if val_subject is None:
            continue
        val_df = train_df[train_df[config["cv"]["subject_column"]] == val_subject]
        train_df = train_df[train_df[config["cv"]["subject_column"]] != val_subject]
        if heldout_subject in set(train_df[config["cv"]["subject_column"]].unique()):
            raise ValueError(f"Leakage detected: held-out subject {heldout_subject} present in training set.")
        if heldout_subject in set(val_df[config["cv"]["subject_column"]].unique()):
            raise ValueError(f"Leakage detected: held-out subject {heldout_subject} present in validation set.")

        max_windows_per_fold = debug_cfg.get("max_windows_per_fold")

        if not perf_cfg.get("preload_fold_to_ram", True):
            raise RuntimeError("Streaming fallback not implemented for Phase 6")

        X_train, Y_train, _, _ = preload_fold_tensors(train_df, base_dir, max_windows_per_fold)
        X_val, Y_val, _, _ = preload_fold_tensors(val_df, base_dir, max_windows_per_fold)
        X_test, Y_test, _, _ = preload_fold_tensors(test_df, base_dir, max_windows_per_fold)
        if perf_cfg.get("preload_to_device", False):
            X_train = torch.tensor(X_train).to(device)
            Y_train = torch.tensor(Y_train).to(device)
            X_val = torch.tensor(X_val).to(device)
            Y_val = torch.tensor(Y_val).to(device)
            X_test = torch.tensor(X_test).to(device)
            Y_test = torch.tensor(Y_test).to(device)
        else:
            X_train = torch.tensor(X_train)
            Y_train = torch.tensor(Y_train)
            X_val = torch.tensor(X_val)
            Y_val = torch.tensor(Y_val)
            X_test = torch.tensor(X_test)
            Y_test = torch.tensor(Y_test)

        imu_hash = "none"
        ang_hash = "none"
        if fold_norm_enabled:
            eps = float(fold_norm_cfg.get("eps", 1e-8))
            imu_mean, imu_std = _compute_zscore_stats(X_train, eps)
            ang_mean, ang_std = _compute_zscore_stats(Y_train, eps)
            imu_hash = _hash_tensor(imu_mean) + _hash_tensor(imu_std)
            ang_hash = _hash_tensor(ang_mean) + _hash_tensor(ang_std)
            X_train = _apply_zscore(X_train, imu_mean, imu_std)
            X_val = _apply_zscore(X_val, imu_mean, imu_std)
            X_test = _apply_zscore(X_test, imu_mean, imu_std)
            Y_train = _apply_zscore(Y_train, ang_mean, ang_std)
            Y_val = _apply_zscore(Y_val, ang_mean, ang_std)
            Y_test = _apply_zscore(Y_test, ang_mean, ang_std)
            logging.info("Fold %s normalization: zscore stats computed from training set only.", heldout_subject)

        logging.info("Fold %s windows: train=%d val=%d test=%d", heldout_subject, len(X_train), len(X_val), len(X_test))

        num_workers = perf_cfg.get("num_workers_preload", 0)
        loader_args = dict(
            batch_size=config["training"]["batch_size"],
            num_workers=int(num_workers),
            shuffle=True,
            drop_last=False,
        )

        n_channels = X_train.shape[2]
        n_joints = Y_train.shape[2]
        expected_n_joints = len(target_joints)
        if n_joints != expected_n_joints:
            raise ValueError(f"Fold {heldout_subject} joint dim mismatch: {n_joints} (expected {expected_n_joints})")
        logging.info("Fold %s input channels: %d, target joints: %d", heldout_subject, n_channels, n_joints)

        if adjusted_model_cfg is None:
            adjusted_model_cfg = model_cfg
            if param_budget is not None and preset_mode:
                adjusted_model_cfg, adjusted_total, param_adjustments = _apply_param_budget_search(
                    model_cfg, n_channels, n_joints, param_budget
                )
                if param_adjustments:
                    logging.info("Param budget adjustments: %s", ", ".join(param_adjustments))
                if adjusted_total > param_budget:
                    raise ValueError(f"Param budget search failed: total={adjusted_total} budget={param_budget}")
            if param_budget is not None and not preset_mode:
                adjusted_total, _ = _count_student_params(adjusted_model_cfg, n_channels, n_joints)
                if adjusted_total > param_budget:
                    raise ValueError(f"Param budget exceeded: total={adjusted_total} budget={param_budget}")
            logging.info("Student model config (final): tcn=%s bilstm=%s", adjusted_model_cfg["tcn"], adjusted_model_cfg["bilstm"])
            ref_n_channels = n_channels
            ref_n_joints = n_joints
        elif ref_n_channels is not None and ref_n_joints is not None:
            if n_channels != ref_n_channels or n_joints != ref_n_joints:
                logging.warning(
                    "Input/target dims changed across folds: n_channels %d->%d n_joints %d->%d",
                    ref_n_channels,
                    n_channels,
                    ref_n_joints,
                    n_joints,
                )

        student = StudentModel(
            n_channels=n_channels,
            n_joints=n_joints,
            tcn_cfg=StudentTCNConfig(**adjusted_model_cfg["tcn"]),
            lstm_cfg=StudentBiLSTMConfig(**adjusted_model_cfg["bilstm"]),
            use_cls=adjusted_model_cfg["heads"]["classification"],
        ).to(device)
        student_total, student_trainable = count_parameters(student)
        if param_budget is not None and student_total > param_budget:
            raise ValueError(f"Param budget exceeded: total={student_total} budget={param_budget}")

        teacher_ckpt_path = resolve_checkpoint_path(teacher_ckpt_cfg, heldout_subject)
        _verify_checkpoint_targets(teacher_ckpt_path, target_joints, allow_mismatch)
        teacher, teacher_total, teacher_trainable_before = load_teacher(
            n_joints=n_joints,
            model_cfg=config["teacher"],
            ckpt_path=teacher_ckpt_path,
            device=device,
        )
        _, teacher_trainable_after = count_parameters(teacher)
        reduction_pct = 100.0 * (1.0 - float(student_total) / max(float(teacher_total), 1.0))
        if student_total_ref is None:
            student_total_ref = student_total
        if teacher_total_ref is None:
            teacher_total_ref = teacher_total
        if reduction_pct_ref is None:
            reduction_pct_ref = reduction_pct
        logging.info(
            "Fold %s params: teacher_total=%d teacher_trainable_before=%d teacher_trainable_after=%d student_total=%d student_trainable=%d reduction=%.1f%%",
            heldout_subject,
            teacher_total,
            teacher_trainable_before,
            teacher_trainable_after,
            student_total,
            student_trainable,
            reduction_pct,
        )

        norm_spec = {
            "enabled": fold_norm_enabled,
            "mode": fold_norm_cfg.get("mode", "none"),
            "eps": fold_norm_cfg.get("eps", 1e-8),
            "imu_hash": imu_hash,
            "ang_hash": ang_hash,
        }
        cache_key = build_cache_key(teacher_ckpt_path, target_joints, norm_spec)
        cache_dir = os.path.join(cache_root, "teacher_cache", heldout_subject)
        cache_path = os.path.join(cache_dir, f"{cache_key}.npz")
        cache_val_path = os.path.join(cache_dir, f"{cache_key}_val.npz")
        use_cache = cache_mode == "cached"
        cache_hit = 0
        if use_cache:
            if os.path.exists(cache_path) and not cache_refresh:
                teacher_cached = load_teacher_cache(cache_path)
                cache_hit = 1
                logging.info("Loaded teacher cache: %s", cache_path)
            else:
                teacher_cached = compute_teacher_outputs(
                    teacher,
                    Y_train,
                    batch_size=config["training"]["batch_size"],
                    device=device,
                    amp_enabled=amp_enabled,
                )
                save_teacher_cache(cache_path, teacher_cached, meta={"heldout_subject": heldout_subject, "cache_key": cache_key})
                logging.info("Saved teacher cache: %s", cache_path)
            if cache_val:
                teacher_cached_val = compute_teacher_outputs(
                    teacher,
                    Y_val,
                    batch_size=config["training"]["batch_size"],
                    device=device,
                    amp_enabled=amp_enabled,
                )
                save_teacher_cache(cache_val_path, teacher_cached_val, meta={"heldout_subject": heldout_subject, "cache_key": cache_key, "split": "val"})
            cache_size_mb = os.path.getsize(cache_path) / 1e6 if os.path.exists(cache_path) else 0.0
            logging.info("Teacher cache hit_rate=%.2f path=%s size_mb=%.2f", float(cache_hit), cache_path, cache_size_mb)
            train_ds = TensorDataset(X_train, Y_train, torch.tensor(teacher_cached))
        else:
            train_ds = TensorDataset(X_train, Y_train)

        val_ds = TensorDataset(X_val, Y_val)
        test_ds = TensorDataset(X_test, Y_test)

        train_loader = DataLoader(train_ds, **loader_args)
        train_eval_loader = DataLoader(train_ds, **{**loader_args, "shuffle": False})
        val_loader = DataLoader(val_ds, **{**loader_args, "shuffle": False})
        test_loader = DataLoader(test_ds, **{**loader_args, "shuffle": False})

        loss_fn = DistillationLoss(alpha=alpha, temperature=temperature, beta=beta)
        optimizer = torch.optim.Adam(student.parameters(), lr=config["training"]["lr"], weight_decay=config["training"]["weight_decay"])
        history = {"train_rmse": [], "val_rmse": []}

        if not args.eval_only:
            max_epochs = int(debug_cfg["max_epochs"]) if debug_cfg.get("max_epochs") is not None else int(config["training"]["max_epochs"])
            best_val = float("inf")
            patience = int(config["training"]["early_stopping_patience"])
            min_delta = float(config["training"].get("early_stopping_min_delta", 0.0))
            patience_left = patience

            for epoch in range(max_epochs):
                stage = "stage2"
                if stage1_epochs > 0 and epoch < stage1_epochs:
                    loss_fn.alpha = 1.0
                    stage = "stage1"
                else:
                    loss_fn.alpha = _alpha_schedule_value(alpha, alpha_schedule, epoch, max_epochs, stage1_epochs)

                t0 = time.time()
                train_total, train_hard, train_soft, train_smooth = train_one_epoch_distill(
                    student,
                    teacher,
                    train_loader,
                    optimizer,
                    loss_fn,
                    device,
                    config["training"]["grad_clip_norm"],
                    amp_enabled,
                    scaler,
                    use_cache=use_cache,
                )
                train_rmse, _, _, _, _ = evaluate_regression(student, train_eval_loader, device, amp_enabled)
                val_rmse, _, _, _, _ = evaluate_regression(student, val_loader, device, amp_enabled)
                history["train_rmse"].append(train_rmse)
                history["val_rmse"].append(val_rmse)
                epoch_time = time.time() - t0
                throughput = (len(train_ds) / epoch_time) if epoch_time > 0 else 0.0
                logging.info(
                    "fold=%s epoch=%d stage=%s train_loss=%.4f hard=%.4f soft=%.4f smooth=%.4f train_rmse=%.4f val_rmse=%.4f time=%.2fs throughput=%.1f samples/s",
                    heldout_subject,
                    epoch,
                    stage,
                    train_total,
                    train_hard,
                    train_soft,
                    train_smooth,
                    train_rmse,
                    val_rmse,
                    epoch_time,
                    throughput,
                )

                if val_rmse < best_val - min_delta:
                    best_val = val_rmse
                    patience_left = patience
                    ckpt_path = os.path.join(model_dir, heldout_subject, "best.pt")
                    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
                    torch.save(student.state_dict(), ckpt_path)
                    with open(f"{ckpt_path}.meta.json", "w", encoding="utf-8") as f:
                        json.dump({"target_joints": target_joints}, f, indent=2)
                else:
                    if epoch + 1 >= max(min_epochs, 1):
                        patience_left -= 1
                        if patience_left <= 0:
                            break

        ckpt_path = os.path.join(model_dir, heldout_subject, "best.pt")
        if os.path.exists(ckpt_path):
            _verify_checkpoint_targets(ckpt_path, target_joints, allow_mismatch)
            student.load_state_dict(torch.load(ckpt_path, map_location=device))
        elif args.eval_only:
            raise FileNotFoundError(f"Eval-only requested but checkpoint missing: {ckpt_path}")

        test_rmse, test_r2, joint_rmse, y_true, y_pred = evaluate_regression(student, test_loader, device, amp_enabled)
        joint_rmse_all.append(joint_rmse)

        teacher_rmse = teacher_metrics_map.get(str(heldout_subject))
        if teacher_rmse is None:
            teacher_rmse = evaluate_teacher(teacher, test_loader, device, amp_enabled)
            logging.info("Fold %s teacher RMSE computed on held-out subject: %.4f", heldout_subject, teacher_rmse)
        else:
            logging.info("Fold %s teacher RMSE loaded from metrics: %.4f", heldout_subject, teacher_rmse)

        baseline_rmse = baseline_metrics_map.get(str(heldout_subject))
        if baseline_rmse is None:
            baseline_cfg = distill_cfg.get("baseline", {})
            baseline_root = baseline_cfg.get("checkpoints_root", "")
            if baseline_root:
                baseline_ckpt = os.path.join(baseline_root, heldout_subject, "best.pt")
                baseline_model_cfg = baseline_cfg.get("model", {})
                if os.path.exists(baseline_ckpt) and baseline_model_cfg:
                    baseline = StudentModel(
                        n_channels=n_channels,
                        n_joints=n_joints,
                        tcn_cfg=StudentTCNConfig(**baseline_model_cfg["tcn"]),
                        lstm_cfg=StudentBiLSTMConfig(**baseline_model_cfg["bilstm"]),
                        use_cls=baseline_model_cfg.get("heads", {}).get("classification", False),
                    ).to(device)
                    _verify_checkpoint_targets(baseline_ckpt, target_joints, allow_mismatch)
                    baseline.load_state_dict(torch.load(baseline_ckpt, map_location=device))
                    baseline_rmse, _, _, _, _ = evaluate_regression(baseline, test_loader, device, amp_enabled)
                    logging.info("Fold %s baseline RMSE computed on held-out subject: %.4f", heldout_subject, baseline_rmse)
                else:
                    baseline_rmse = float("nan")
                    logging.warning("Baseline checkpoint or model config missing; skipping baseline RMSE for %s", heldout_subject)
            else:
                baseline_rmse = float("nan")
        else:
            logging.info("Fold %s baseline RMSE loaded from metrics: %.4f", heldout_subject, baseline_rmse)

        success_teacher = test_rmse <= 1.15 * teacher_rmse if teacher_rmse is not None else False
        success_baseline = test_rmse < (baseline_rmse - baseline_eps) if baseline_rmse == baseline_rmse else False
        success_params = student_total <= 0.60 * teacher_total
        budget_ok = True if param_budget is None else student_total <= param_budget

        logging.info(
            "Fold %s success checks: distilled_rmse=%.4f teacher_rmse=%.4f baseline_rmse=%.4f teacher_ok=%s baseline_ok=%s params_ok=%s",
            heldout_subject,
            test_rmse,
            teacher_rmse,
            baseline_rmse,
            success_teacher,
            success_baseline,
            success_params,
        )

        metrics_rows.append(
            {
                "heldout_subject": heldout_subject,
                "rmse": test_rmse,
                "r2": test_r2,
                "n_windows": len(test_df),
                "teacher_rmse": teacher_rmse,
                "baseline_rmse": baseline_rmse,
                "teacher_ok": success_teacher,
                "baseline_ok": success_baseline,
                "params_ok": success_params,
                "param_budget": param_budget,
                "param_budget_ok": budget_ok,
                "teacher_params_total": teacher_total,
                "teacher_params_trainable": teacher_trainable_after,
                "student_params_total": student_total,
                "student_params_trainable": student_trainable,
                "param_reduction_pct": reduction_pct,
            }
        )

        learning_histories.append(history)

        if config["outputs"]["make_plots"] and config["outputs"]["n_plot_examples_total"] > 0:
            example_plots.extend(save_examples(output_dir, y_true, y_pred, config["outputs"]["n_plot_examples_total"]))

    metrics_path = os.path.join(results_dir, "student_distilled_loso_metrics.csv")
    pd.DataFrame(metrics_rows).to_csv(metrics_path, index=False)

    mean_rmse = float(np.mean([r["rmse"] for r in metrics_rows])) if metrics_rows else 0.0
    std_rmse = float(np.std([r["rmse"] for r in metrics_rows])) if metrics_rows else 0.0
    mean_r2 = float(np.mean([r["r2"] for r in metrics_rows])) if metrics_rows else 0.0
    mean_teacher_rmse = float(np.mean([r["teacher_rmse"] for r in metrics_rows])) if metrics_rows else 0.0
    mean_baseline_rmse = float(np.nanmean([r["baseline_rmse"] for r in metrics_rows])) if metrics_rows else float("nan")
    mean_reduction_pct = float(np.mean([r["param_reduction_pct"] for r in metrics_rows])) if metrics_rows else 0.0

    joint_rmse_mean = np.mean(np.stack(joint_rmse_all), axis=0) if joint_rmse_all else np.array([])
    joint_rmse_std = np.std(np.stack(joint_rmse_all), axis=0) if joint_rmse_all else np.array([])

    plot_paths = []
    if config["outputs"]["make_plots"]:
        plot_paths.append(plot_rmse_per_fold(output_dir, metrics_rows))
        if joint_rmse_mean.size > 0:
            plot_paths.append(plot_per_joint_rmse(output_dir, target_joints, joint_rmse_mean, joint_rmse_std))

    run_plot_paths: List[str] = []
    run_plot_paths.append(plot_rmse_per_fold(run_dir, metrics_rows, plot_subdir="plots"))
    if joint_rmse_mean.size > 0:
        run_plot_paths.append(plot_per_joint_rmse(run_dir, target_joints, joint_rmse_mean, joint_rmse_std, plot_subdir="plots"))
    curve_plot = plot_learning_curve(run_dir, learning_histories, plot_subdir="plots")
    if curve_plot:
        run_plot_paths.append(curve_plot)
    pred_plot = plot_pred_vs_true(run_dir, y_true, y_pred, plot_subdir="plots")
    if pred_plot:
        run_plot_paths.append(pred_plot)
    err_plot = plot_error_hist(run_dir, y_true, y_pred, plot_subdir="plots")
    if err_plot:
        run_plot_paths.append(err_plot)

    report_path = os.path.join(output_dir, "phase6_student_distilled_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Phase 6 Distilled Student Report\\n\\n")
        f.write("## Summary\\n")
        f.write(f"- folds: {len(metrics_rows)}\\n")
        f.write(f"- mean_rmse: {mean_rmse:.4f}\\n")
        f.write(f"- std_rmse: {std_rmse:.4f}\\n")
        f.write(f"- mean_r2: {mean_r2:.4f}\\n")
        f.write(f"- mean_teacher_rmse: {mean_teacher_rmse:.4f}\\n")
        f.write(f"- mean_baseline_rmse: {mean_baseline_rmse:.4f}\\n")
        f.write(f"- param_reduction_pct: {mean_reduction_pct:.1f}%\\n\\n")
        f.write(f"- target_joints: {target_joints}\\n\\n")
        f.write("## Per-Fold Metrics\\n")
        f.write("| subject | rmse | r2 | teacher_rmse | baseline_rmse | params_ok | n_windows |\\n|---|---|---|---|---|---|---|\\n")
        for row in metrics_rows:
            f.write(
                f"| {row['heldout_subject']} | {row['rmse']:.4f} | {row['r2']:.4f} | {row['teacher_rmse']:.4f} | {row['baseline_rmse']:.4f} | {row['params_ok']} | {row['n_windows']} |\\n"
            )
        f.write("\\n")
        if plot_paths:
            f.write("## Plots\\n")
            for p in plot_paths + example_plots:
                f.write(f"- {p}\\n")

    run_report_path = os.path.join(run_dir, "phase6_results.md")
    with open(run_report_path, "w", encoding="utf-8") as f:
        f.write("# Phase 6 Results\\n\\n")
        f.write(f"- run_name: {run_name}\\n")
        f.write(f"- mean_rmse: {mean_rmse:.4f}\\n")
        f.write(f"- mean_r2: {mean_r2:.4f}\\n")
        f.write(f"- mean_teacher_rmse: {mean_teacher_rmse:.4f}\\n")
        f.write(f"- mean_baseline_rmse: {mean_baseline_rmse:.4f}\\n")
        f.write(f"- param_reduction_pct: {mean_reduction_pct:.1f}%\\n")
        f.write(f"- alpha: {alpha} | T: {temperature} | beta: {beta}\\n")
        f.write(f"- capacity_preset: {capacity_preset}\\n")
        if param_budget is not None:
            f.write(f"- param_budget: {param_budget}\\n")
        if param_adjustments:
            f.write(f"- param_adjustments: {', '.join(param_adjustments)}\\n")
        f.write(f"- cache_mode: {cache_mode}\\n")

    pd.DataFrame(metrics_rows).to_csv(os.path.join(run_dir, "tables", "per_subject_metrics.csv"), index=False)
    metrics_payload = {
        "phase": "phase6_student_distilled",
        "mean_rmse": mean_rmse,
        "std_rmse": std_rmse,
        "mean_r2": mean_r2,
        "n_folds": len(metrics_rows),
        "target_joints": target_joints,
        "run_dir": run_dir,
        "report_path": report_path,
        "distillation": {"alpha": alpha, "temperature": temperature, "beta": beta, "cache_mode": cache_mode},
        "capacity_preset": capacity_preset,
        "param_budget": param_budget,
        "teacher_total_params": teacher_total_ref,
        "student_total_params": student_total_ref,
        "param_reduction_pct": reduction_pct_ref,
    }
    write_metrics_json(run_dir, metrics_payload)

    if update_docs:
        latest_summary = {
            "phase": "phase6_student_distilled",
            "run_dir": run_dir,
            "mean_rmse": f"{mean_rmse:.4f}",
            "mean_r2": f"{mean_r2:.4f}",
            "n_folds": str(len(metrics_rows)),
        }
        history_entry = f"- {time.strftime('%Y-%m-%d %H:%M:%S')} phase6_student_distilled run_dir={run_dir} mean_rmse={mean_rmse:.4f}"
        docs_dir = os.path.join(PROJECT_ROOT, "docs")
        update_results_summary(docs_dir, latest_summary, history_entry=history_entry)
        figure_entries = [
            {"path": os.path.join(run_dir, p), "caption": "LOSO RMSE per held-out subject (student distilled)."}
            for p in run_plot_paths if p.endswith("rmse_per_subject.png")
        ]
        if any(p.endswith("rmse_per_joint.png") for p in run_plot_paths):
            figure_entries.append(
                {"path": os.path.join(run_dir, "plots", "rmse_per_joint.png"), "caption": "Per-joint RMSE mean±std across LOSO folds (student distilled)."}
            )
        if curve_plot:
            figure_entries.append(
                {"path": os.path.join(run_dir, "plots", "learning_curves.png"), "caption": "Learning curves (train/val RMSE, mean across folds)."}
            )
        if pred_plot:
            figure_entries.append(
                {"path": os.path.join(run_dir, "plots", "pred_vs_true.png"), "caption": "Predicted vs true scatter (student distilled, joint 0)."}
            )
        if err_plot:
            figure_entries.append(
                {"path": os.path.join(run_dir, "plots", "error_hist.png"), "caption": "Distribution of prediction errors (student distilled)."}
            )
        if figure_entries:
            update_figure_catalog(docs_dir, figure_entries)

    logging.info("Phase 6 complete. Results: %s", metrics_path)
    return {
        "mean_rmse": mean_rmse,
        "mean_r2": mean_r2,
        "n_folds": len(metrics_rows),
        "teacher_ok_count": int(sum(1 for r in metrics_rows if r["teacher_ok"])),
        "baseline_ok_count": int(sum(1 for r in metrics_rows if r["baseline_ok"])),
        "params_ok_count": int(sum(1 for r in metrics_rows if r["params_ok"])),
        "mean_teacher_rmse": mean_teacher_rmse,
        "mean_baseline_rmse": mean_baseline_rmse,
        "mean_reduction_pct": mean_reduction_pct,
        "run_dir": run_dir,
        "run_name": run_name,
        "alpha": alpha,
        "temperature": temperature,
        "beta": beta,
        "capacity_preset": capacity_preset,
        "param_budget": param_budget,
        "student_total_params": student_total_ref,
        "teacher_total_params": teacher_total_ref,
        "param_reduction_pct": reduction_pct_ref,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 6 distilled student training (LOSO)")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--run-root", default="runs")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--eval-only", action="store_true", help="Skip training and evaluate existing checkpoints.")
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    run_ctx = build_run_context(__file__, args.run_root, args.run_name)
    parent_run_dir = run_ctx["run_dir"]
    parent_run_name = run_ctx["run_name"]
    setup_logging(config["outputs"]["output_dir"], run_dir=parent_run_dir)
    os.makedirs(os.path.join(parent_run_dir, "tables"), exist_ok=True)
    _run_param_sanity_check(config, parent_run_dir)

    compact_sweep = config.get("compact_sweep") or []
    if compact_sweep:
        os.makedirs(os.path.join(parent_run_dir, "tables"), exist_ok=True)
        logging.info("Running compact sweep with %d presets", len(compact_sweep))
        sweep_summaries: List[Dict[str, Any]] = []
        for entry in compact_sweep:
            preset_name = entry.get("preset")
            if not preset_name:
                logging.warning("Compact sweep entry missing preset; skipping.")
                continue
            run_name = f"phase6_compact_{preset_name}"
            run_dir = os.path.join(parent_run_dir, run_name)
            os.makedirs(run_dir, exist_ok=True)
            config["student_capacity"] = {"preset": preset_name}
            summary = run_phase(config, args, run_dir, run_name, distill_overrides=None, update_docs=False)
            summary["preset"] = preset_name
            sweep_summaries.append(summary)

        baseline_ref = float(config.get("distillation", {}).get("baseline_reference_rmse", 0.4893))
        target_rmse = float(config.get("distillation", {}).get("target_rmse", 0.425))
        summary_rows = []
        for summary in sweep_summaries:
            mean_rmse = float(summary["mean_rmse"])
            summary_rows.append(
                {
                    "preset": summary.get("preset"),
                    "mean_rmse": mean_rmse,
                    "mean_r2": summary.get("mean_r2"),
                    "student_params_total": summary.get("student_total_params"),
                    "param_reduction_pct": summary.get("param_reduction_pct"),
                    "beats_baseline": mean_rmse < baseline_ref,
                    "meets_target": mean_rmse <= target_rmse,
                }
            )

        sweep_path = os.path.join(parent_run_dir, "tables", "compact_sweep_summary.csv")
        pd.DataFrame(summary_rows).to_csv(sweep_path, index=False)
        best = min(sweep_summaries, key=lambda r: r["mean_rmse"]) if sweep_summaries else None
        report_path = os.path.join(parent_run_dir, "phase6_results.md")
        if best:
            original_rmse = float(config.get("distillation", {}).get("reference_rmse_original_student", 0.4057))
            original_params = int(config.get("distillation", {}).get("reference_params_original_student", 462343))
            best_rmse = float(best["mean_rmse"])
            rmse_vs_baseline = best_rmse - baseline_ref
            rmse_vs_original = best_rmse - original_rmse
            explanation = ""
            if best_rmse > target_rmse:
                explanation = "Best compact RMSE above target; consider lowering rnn_hidden or enabling depthwise separable TCN for tighter budgets."
            with open(report_path, "w", encoding="utf-8") as f:
                f.write("# Phase 6 Compact Sweep Results\\n\\n")
                f.write(f"- entries: {len(sweep_summaries)}\\n")
                f.write(f"- best_preset: {best['preset']}\\n")
                f.write(f"- best_mean_rmse: {best_rmse:.4f}\\n")
                f.write(f"- best_mean_r2: {best['mean_r2']:.4f}\\n")
                f.write(f"- best_student_params: {best.get('student_total_params')}\\n")
                f.write(f"- param_reduction_pct: {best.get('param_reduction_pct'):.1f}%\\n")
                f.write(f"- rmse_vs_baseline({baseline_ref:.4f}): {rmse_vs_baseline:+.4f}\\n")
                f.write(f"- rmse_vs_original_student({original_rmse:.4f}, params={original_params}): {rmse_vs_original:+.4f}\\n")
                if explanation:
                    f.write(f"- note: {explanation}\\n")
            logging.info("Compact sweep summary saved: %s", sweep_path)
        return 0

    kd_grid = config.get("kd_grid") or []
    summaries: List[Dict[str, Any]] = []
    if kd_grid:
        os.makedirs(os.path.join(parent_run_dir, "tables"), exist_ok=True)
        logging.info("Running KD grid with %d entries", len(kd_grid))
        for entry in kd_grid:
            alpha = float(entry.get("alpha", config["distillation"].get("alpha", 0.0)))
            temperature = float(entry.get("T", entry.get("temperature", config["distillation"].get("temperature", 1.0))))
            beta = float(entry.get("beta", config["distillation"].get("beta", 0.0)))
            capacity_preset = entry.get("capacity_preset", entry.get("capacity", config.get("student_capacity", {}).get("preset", "baseline")))
            suffix = f"a{_format_suffix(alpha)}_T{_format_suffix(temperature)}_b{_format_suffix(beta)}_cap{capacity_preset}"
            run_name = f"phase6_distilled_{suffix}"
            run_dir = os.path.join(parent_run_dir, run_name)
            os.makedirs(run_dir, exist_ok=True)
            override_cfg = {
                "alpha": alpha,
                "temperature": temperature,
                "beta": beta,
            }
            config["student_capacity"] = {"preset": capacity_preset}
            summary = run_phase(config, args, run_dir, run_name, distill_overrides=override_cfg, update_docs=False)
            summaries.append(summary)

        grid_path = os.path.join(parent_run_dir, "tables", "kd_grid_summary.csv")
        pd.DataFrame(summaries).to_csv(grid_path, index=False)
        best = min(summaries, key=lambda r: r["mean_rmse"])
        report_path = os.path.join(parent_run_dir, "phase6_results.md")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("# Phase 6 KD Grid Results\\n\\n")
            f.write(f"- entries: {len(summaries)}\\n")
            f.write(f"- best_run: {best['run_name']}\\n")
            f.write(f"- best_mean_rmse: {best['mean_rmse']:.4f}\\n")
            f.write(f"- best_mean_r2: {best['mean_r2']:.4f}\\n")
            f.write(f"- best_alpha: {best['alpha']} | T: {best['temperature']} | beta: {best['beta']}\\n")
            f.write(f"- capacity_preset: {best['capacity_preset']}\\n")
            f.write(f"- mean_reduction_pct: {best['mean_reduction_pct']:.1f}%\\n")
        # Update docs with best entry only.
        docs_dir = os.path.join(PROJECT_ROOT, "docs")
        latest_summary = {
            "phase": "phase6_student_distilled",
            "run_dir": best["run_dir"],
            "mean_rmse": f"{best['mean_rmse']:.4f}",
            "mean_r2": f"{best['mean_r2']:.4f}",
            "n_folds": str(best["n_folds"]),
        }
        history_entry = f"- {time.strftime('%Y-%m-%d %H:%M:%S')} phase6_student_distilled run_dir={best['run_dir']} mean_rmse={best['mean_rmse']:.4f}"
        update_results_summary(docs_dir, latest_summary, history_entry=history_entry)
        figure_entries = []
        plots_dir = os.path.join(best["run_dir"], "plots")
        rmse_subject = os.path.join(plots_dir, "rmse_per_subject.png")
        if os.path.exists(rmse_subject):
            figure_entries.append(
                {"path": rmse_subject, "caption": "LOSO RMSE per held-out subject (student distilled, best grid run)."}
            )
        rmse_joint = os.path.join(plots_dir, "rmse_per_joint.png")
        if os.path.exists(rmse_joint):
            figure_entries.append(
                {"path": rmse_joint, "caption": "Per-joint RMSE mean±std across LOSO folds (student distilled, best grid run)."}
            )
        if figure_entries:
            update_figure_catalog(docs_dir, figure_entries)
        logging.info("KD grid summary saved: %s", grid_path)
        return 0

    run_phase(config, args, parent_run_dir, parent_run_name, distill_overrides=None, update_docs=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
