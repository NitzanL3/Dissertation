#!/usr/bin/env python3
"""Phase 7: Evaluation & robustness testing (evaluation only)."""
from __future__ import annotations

import argparse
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
from gaitkd.models.teacher import TeacherModel, TCNConfig as TeacherTCNConfig, BiLSTMConfig as TeacherBiLSTMConfig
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
from gaitkd.robustness import apply_perturbations, infer_channel_groups, infer_quat_groups
from gaitkd.stats import bootstrap_ci, paired_t_test, wilcoxon_signed_rank


DEFAULT_CONFIG = "./configs/phase7_eval_robustness.yaml"


def load_yaml_config(path: str) -> Dict[str, Any]:
    if yaml is None:
        raise RuntimeError("PyYAML is required to load Phase 7 config.")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def setup_logging(output_dir: str, run_dir: str | None = None) -> None:
    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(output_dir, "phase7.log")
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
    mean = x.mean(dim=(0, 1), keepdim=True)
    std = x.std(dim=(0, 1), keepdim=True)
    std = torch.where(std < eps, torch.full_like(std, eps), std)
    return mean, std


def _apply_zscore(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (x - mean) / std


def _denormalize(y: np.ndarray, mean: torch.Tensor | None, std: torch.Tensor | None) -> np.ndarray:
    if mean is None or std is None:
        return y
    mean_np = mean.cpu().numpy()
    std_np = std.cpu().numpy()
    return y * std_np + mean_np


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


def _count_parameters(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def resolve_ckpt_path(cfg: Dict[str, Any], heldout_subject: str) -> str:
    if "path_template" in cfg:
        return cfg["path_template"].format(heldout_subject=heldout_subject, run_name=cfg.get("run_name", ""))
    root = cfg.get("root")
    fname = cfg.get("filename", "best.pt")
    if root:
        return os.path.join(root, heldout_subject, fname)
    raise ValueError("Checkpoint config must define path_template or root")


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_enabled: bool,
) -> Tuple[np.ndarray, np.ndarray]:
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
        return np.array([]), np.array([])
    return np.concatenate(trues, axis=0), np.concatenate(preds, axis=0)


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def mae_per_joint(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    return np.mean(np.abs(y_true - y_pred), axis=(0, 1))


def r2_per_joint(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    r2s = []
    for j in range(y_true.shape[-1]):
        r2s.append(r2_score(y_true[..., j], y_pred[..., j]))
    return np.array(r2s, dtype=np.float32)


def error_percentiles(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    abs_err = np.abs(y_true - y_pred).ravel()
    return {
        "p50": float(np.percentile(abs_err, 50)),
        "p75": float(np.percentile(abs_err, 75)),
        "p95": float(np.percentile(abs_err, 95)),
    }


def error_percentiles_per_joint(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, List[float]]:
    abs_err = np.abs(y_true - y_pred)
    p50 = np.percentile(abs_err, 50, axis=(0, 1)).tolist()
    p75 = np.percentile(abs_err, 75, axis=(0, 1)).tolist()
    p95 = np.percentile(abs_err, 95, axis=(0, 1)).tolist()
    return {"p50": p50, "p75": p75, "p95": p95}


def peak_and_rom_errors(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    # Peak error: max abs error per window per joint
    abs_err = np.abs(y_true - y_pred)
    peak = np.max(abs_err, axis=1)  # (N, J)
    # ROM error: |(max-min)_pred - (max-min)_true| per window per joint
    rom_true = np.max(y_true, axis=1) - np.min(y_true, axis=1)
    rom_pred = np.max(y_pred, axis=1) - np.min(y_pred, axis=1)
    rom_err = np.abs(rom_pred - rom_true)
    return peak.mean(axis=0), rom_err.mean(axis=0)


def plot_per_joint_rmse_compare(
    out_dir: str,
    joint_names: List[str],
    mean_map: Dict[str, np.ndarray],
    std_map: Dict[str, np.ndarray],
    plot_subdir: str = "plots",
) -> str:
    import matplotlib.pyplot as plt

    labels = list(mean_map.keys())
    x = np.arange(len(joint_names))
    width = 0.8 / max(len(labels), 1)
    plt.figure(figsize=(12, 4))
    for i, label in enumerate(labels):
        plt.bar(x + i * width, mean_map[label], width=width, yerr=std_map[label], label=label)
    plt.xticks(x + width * (len(labels) - 1) / 2, joint_names, rotation=45, ha="right")
    plt.ylabel("RMSE (deg)")
    plt.title("Per-joint RMSE (mean±std across folds)")
    plt.legend()
    plt.tight_layout()
    path = os.path.join(out_dir, plot_subdir, "per_joint_rmse_compare.png")
    plt.savefig(path, dpi=150)
    plt.close()
    return f"{plot_subdir}/per_joint_rmse_compare.png"


def plot_fold_rmse_distribution(out_dir: str, rows: List[Dict[str, Any]], plot_subdir: str = "plots") -> str:
    import matplotlib.pyplot as plt

    df = pd.DataFrame(rows)
    plt.figure(figsize=(6, 4))
    data = [df[df["model"] == m]["rmse"].values for m in df["model"].unique()]
    labels = df["model"].unique().tolist()
    plt.boxplot(data, labels=labels)
    plt.ylabel("RMSE (deg)")
    plt.title("Fold RMSE distribution")
    plt.tight_layout()
    path = os.path.join(out_dir, plot_subdir, "fold_rmse_distribution.png")
    plt.savefig(path, dpi=150)
    plt.close()
    return f"{plot_subdir}/fold_rmse_distribution.png"


def plot_robustness_curves(out_dir: str, summary_df: pd.DataFrame, plot_subdir: str = "plots") -> List[str]:
    import matplotlib.pyplot as plt

    paths = []
    for perturb_type in summary_df["perturb_type"].unique():
        sub = summary_df[summary_df["perturb_type"] == perturb_type]
        plt.figure(figsize=(6, 4))
        for model in sub["model"].unique():
            sm = sub[sub["model"] == model].sort_values("level")
            plt.plot(sm["level"], sm["rmse_mean"], marker="o", label=model)
        label_map = {
            "gaussian_noise": "component noise (sigma)",
            "quat_rotation_jitter": "rotation jitter (deg)",
            "quat_session_bias": "session bias (deg)",
            "quat_drift_random_walk": "drift (deg/step)",
            "quat_quantization": "quantization (bits)",
            "axis_rotation": "axis rotation (deg)",
            "bias": "bias sigma",
            "drift": "drift sigma",
            "dropout": "dropout p",
        }
        plt.xlabel(label_map.get(perturb_type, "Level"))
        plt.ylabel("RMSE (deg)")
        plt.title(f"Robustness: {perturb_type}")
        plt.legend()
        plt.tight_layout()
        fname = f"{plot_subdir}/robustness_{perturb_type}.png"
        plt.savefig(os.path.join(out_dir, fname), dpi=150)
        plt.close()
        paths.append(fname)
    return paths


def plot_example_trajectories(
    out_dir: str,
    joint_names: List[str],
    y_true: np.ndarray,
    y_base: np.ndarray,
    y_kd: np.ndarray,
    seed: int,
    n_examples: int,
    plot_subdir: str = "plots",
) -> List[str]:
    import matplotlib.pyplot as plt

    paths = []
    if y_true.size == 0:
        return paths
    rng = np.random.default_rng(seed)
    idx = rng.choice(np.arange(y_true.shape[0]), size=min(n_examples, y_true.shape[0]), replace=False)
    joint_idxs = list(range(min(3, y_true.shape[-1])))
    for i, ex in enumerate(idx):
        plt.figure(figsize=(10, 4))
        for j in joint_idxs:
            plt.plot(y_true[ex, :, j], label=f"GT {joint_names[j]}")
            plt.plot(y_base[ex, :, j], linestyle="--", label=f"Baseline {joint_names[j]}")
            plt.plot(y_kd[ex, :, j], linestyle=":", label=f"KD {joint_names[j]}")
        plt.title(f"Example {i}")
        plt.legend(ncol=2, fontsize=8)
        plt.tight_layout()
        fname = f"{plot_subdir}/example_{i}.png"
        plt.savefig(os.path.join(out_dir, fname), dpi=150)
        plt.close()
        paths.append(fname)
    return paths


def _load_indegrees_summary(report_path: str) -> str:
    if not report_path or not os.path.exists(report_path):
        return "unknown"
    with open(report_path, "r", encoding="utf-8") as f:
        for line in f:
            if "indegrees_summary" in line:
                return line.strip().split("indegrees_summary:", 1)[-1].strip()
    return "unknown"


def run_phase(config: Dict[str, Any], args: argparse.Namespace, run_dir: str, run_name: str) -> Dict[str, Any]:
    output_base = config["outputs"]["output_dir"]
    results_base = config["outputs"]["results_dir"]
    output_dir = os.path.join(output_base, run_name)
    results_dir = os.path.join(results_base, run_name)
    os.makedirs(os.path.join(run_dir, "plots"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "tables"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "figures"), exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    snapshot_config(None, config, run_dir)
    write_command(run_dir, sys.argv)
    write_git_commit(run_dir, resolve_repo_root(SCRIPT_DIR))

    df = pd.read_csv(config["data"]["manifest_path"])
    df = df.dropna(subset=["path", config["cv"]["subject_column"]]).reset_index(drop=True)

    target_joints = list(config.get("data", {}).get("target_joints", []) or [])
    strict_target_check = bool(config.get("data", {}).get("strict_target_check", True))
    allow_mismatch = bool(config.get("data", {}).get("allow_mismatched_checkpoint_targets", False))
    if not target_joints:
        raise ValueError("target_joints must be set in config.")
    manifest_joints = _resolve_manifest_joints(df)
    if strict_target_check and manifest_joints != target_joints:
        raise ValueError(f"Manifest joint names do not match target_joints. manifest={manifest_joints} config={target_joints}")

    fold_norm_cfg = config.get("data", {}).get("fold_normalization", {}) or {}
    fold_norm_enabled = bool(fold_norm_cfg.get("enabled", False))

    device = get_device(config["evaluation"]["device"])
    perf_cfg = config.get("evaluation", {})
    amp_enabled = get_amp_enabled(device, bool(perf_cfg.get("use_amp", False)), bool(perf_cfg.get("allow_amp_on_mps", False)))
    logging.info("Using device: %s", device)
    logging.info("AMP enabled: %s", amp_enabled)

    random.seed(config["cv"]["seed"])
    np.random.seed(config["cv"]["seed"])
    torch.manual_seed(config["cv"]["seed"])

    base_dir = os.path.abspath(os.path.join(os.path.dirname(config["data"]["manifest_path"]), os.pardir))
    splits = loso_splits(df, config["cv"]["subject_column"])

    robustness_cfg = config.get("robustness", {})
    robustness_enabled = bool(robustness_cfg.get("enabled", False))
    robustness_seed = int(robustness_cfg.get("seed", 0))
    grouping_mode = str(robustness_cfg.get("channel_grouping", "split_half_if_even6"))
    acc_idx = robustness_cfg.get("acc_channels")
    gyro_idx = robustness_cfg.get("gyro_channels")
    apply_before_norm = bool(robustness_cfg.get("apply_before_normalization", True))
    quat_cfg = robustness_cfg.get("quaternion", {}) or {}
    quat_enabled = bool(quat_cfg.get("enabled", False))
    quat_group_size = int(quat_cfg.get("group_size", 4))
    quat_group_map = quat_cfg.get("group_map")

    baseline_ckpt_cfg = config["checkpoints"]["baseline_student"]
    kd_ckpt_cfg = config["checkpoints"]["distilled_student"]
    teacher_ckpt_cfg = config["checkpoints"]["teacher"]

    teacher_cfg = config["teacher_model"]
    include_teacher = bool(config.get("assessment", {}).get("include_teacher", True))
    baseline_cfg = config["baseline_model"]
    kd_cfg = config["distilled_model"]

    metrics_rows: List[Dict[str, Any]] = []
    robustness_rows: List[Dict[str, Any]] = []
    per_joint_rmse_rows: List[Dict[str, Any]] = []

    example_pack = None

    for heldout_subject, train_df, test_df in splits:
        # validation subject is not used in eval-only phase; keep train_df for normalization
        if heldout_subject in set(train_df[config["cv"]["subject_column"]].unique()):
            raise ValueError(f"Leakage detected: held-out subject {heldout_subject} present in training set.")

        X_train, Y_train, _, _ = preload_fold_tensors(train_df, base_dir, None)
        X_test, Y_test, _, _ = preload_fold_tensors(test_df, base_dir, None)

        X_train = torch.tensor(X_train)
        Y_train = torch.tensor(Y_train)
        X_test = torch.tensor(X_test)
        Y_test = torch.tensor(Y_test)
        X_test_raw = X_test.clone()
        Y_test_raw = Y_test.clone()

        imu_mean = None
        imu_std = None
        ang_mean = None
        ang_std = None
        if fold_norm_enabled:
            eps = float(fold_norm_cfg.get("eps", 1e-8))
            imu_mean, imu_std = _compute_zscore_stats(X_train, eps)
            ang_mean, ang_std = _compute_zscore_stats(Y_train, eps)
            X_test = _apply_zscore(X_test, imu_mean, imu_std)
            Y_test = _apply_zscore(Y_test, ang_mean, ang_std)
            logging.info("Fold %s normalization: zscore stats computed from training set only.", heldout_subject)

        n_channels = X_test.shape[2]
        n_joints = Y_test.shape[2]
        if n_joints != len(target_joints):
            raise ValueError(f"Fold {heldout_subject} joint dim mismatch: {n_joints} expected={len(target_joints)}")

        # Load models
        baseline = StudentModel(
            n_channels=n_channels,
            n_joints=n_joints,
            tcn_cfg=StudentTCNConfig(**baseline_cfg["tcn"]),
            lstm_cfg=StudentBiLSTMConfig(**baseline_cfg["bilstm"]),
            use_cls=bool(baseline_cfg.get("heads", {}).get("classification", False)),
        ).to(device)
        kd_student = StudentModel(
            n_channels=n_channels,
            n_joints=n_joints,
            tcn_cfg=StudentTCNConfig(**kd_cfg["tcn"]),
            lstm_cfg=StudentBiLSTMConfig(**kd_cfg["bilstm"]),
            use_cls=bool(kd_cfg.get("heads", {}).get("classification", False)),
        ).to(device)
        teacher = None
        if include_teacher:
            teacher = TeacherModel(
                n_joints=n_joints,
                tcn_cfg=TeacherTCNConfig(**teacher_cfg["tcn"]),
                lstm_cfg=TeacherBiLSTMConfig(**teacher_cfg["bilstm"]),
                use_cls=bool(teacher_cfg.get("heads", {}).get("classification", False)),
            ).to(device)

        baseline_ckpt = resolve_ckpt_path(baseline_ckpt_cfg, heldout_subject)
        kd_ckpt = resolve_ckpt_path(kd_ckpt_cfg, heldout_subject)
        teacher_ckpt = resolve_ckpt_path(teacher_ckpt_cfg, heldout_subject)

        _verify_checkpoint_targets(baseline_ckpt, target_joints, allow_mismatch)
        _verify_checkpoint_targets(kd_ckpt, target_joints, allow_mismatch)
        if include_teacher:
            _verify_checkpoint_targets(teacher_ckpt, target_joints, allow_mismatch)

        baseline.load_state_dict(torch.load(baseline_ckpt, map_location=device))
        kd_student.load_state_dict(torch.load(kd_ckpt, map_location=device))
        if include_teacher and teacher is not None:
            teacher.load_state_dict(torch.load(teacher_ckpt, map_location=device))

        baseline.eval()
        kd_student.eval()
        if include_teacher and teacher is not None:
            teacher.eval()
            for param in teacher.parameters():
                param.requires_grad = False

        # DataLoaders
        loader_args = dict(batch_size=config["evaluation"]["batch_size"], shuffle=False, drop_last=False)
        test_loader = DataLoader(TensorDataset(X_test, Y_test), **loader_args)
        teacher_loader = DataLoader(TensorDataset(Y_test, Y_test), **loader_args)

        # Clean evaluation
        y_true_base, y_pred_base = evaluate_model(baseline, test_loader, device, amp_enabled)
        y_true_kd, y_pred_kd = evaluate_model(kd_student, test_loader, device, amp_enabled)
        y_true_t, y_pred_t = (np.array([]), np.array([]))
        if include_teacher and teacher is not None:
            y_true_t, y_pred_t = evaluate_model(teacher, teacher_loader, device, amp_enabled)

        # De-normalize to degrees for metrics if normalization is enabled.
        y_true_base = _denormalize(y_true_base, ang_mean, ang_std)
        y_pred_base = _denormalize(y_pred_base, ang_mean, ang_std)
        y_true_kd = _denormalize(y_true_kd, ang_mean, ang_std)
        y_pred_kd = _denormalize(y_pred_kd, ang_mean, ang_std)
        y_true_t = _denormalize(y_true_t, ang_mean, ang_std)
        y_pred_t = _denormalize(y_pred_t, ang_mean, ang_std)

        model_entries = [
            ("baseline", y_true_base, y_pred_base),
            ("kd", y_true_kd, y_pred_kd),
        ]
        if include_teacher:
            model_entries.append(("teacher", y_true_t, y_pred_t))
        for model_name, y_true, y_pred in model_entries:
            if y_true.size == 0:
                continue
            peak_err, rom_err = peak_and_rom_errors(y_true, y_pred)
            row = {
                "heldout_subject": heldout_subject,
                "model": model_name,
                "rmse": rmse(y_true, y_pred),
                "r2": r2_score(y_true, y_pred),
                "mae": mae(y_true, y_pred),
                "rmse_per_joint": rmse_per_joint(y_true, y_pred).tolist(),
                "r2_per_joint": r2_per_joint(y_true, y_pred).tolist(),
                "mae_per_joint": mae_per_joint(y_true, y_pred).tolist(),
                "error_percentiles": error_percentiles(y_true, y_pred),
                "error_percentiles_per_joint": error_percentiles_per_joint(y_true, y_pred),
                "peak_error_per_joint": peak_err.tolist(),
                "rom_error_per_joint": rom_err.tolist(),
            }
            metrics_rows.append(row)
            per_joint_rmse_rows.append(
                {
                    "heldout_subject": heldout_subject,
                    "model": model_name,
                    "rmse_per_joint": rmse_per_joint(y_true, y_pred).tolist(),
                }
            )

        if example_pack is None:
            example_pack = (y_true_base, y_pred_base, y_pred_kd)

        # Robustness evaluation (baseline and KD only)
        if robustness_enabled:
            rng = np.random.default_rng(robustness_seed + hash(heldout_subject) % 10000)
            groups = infer_channel_groups(
                n_channels,
                grouping_mode=grouping_mode,
                acc_idx=acc_idx,
                gyro_idx=gyro_idx,
            )
            quat_groups = []
            if quat_enabled and n_channels % quat_group_size == 0:
                quat_groups = infer_quat_groups(n_channels, group_size=quat_group_size, group_map=quat_group_map)
            perturbations = robustness_cfg.get("perturbations", []) or []
            for perturb in perturbations:
                pert_type = str(perturb.get("type"))
                levels = perturb.get("levels", []) or []
                if pert_type == "gaussian_noise":
                    sigma_levels = perturb.get("sigma", levels)
                    acc_levels = perturb.get("acc_sigma_levels")
                    gyro_levels = perturb.get("gyro_sigma_levels")
                    if acc_levels is None or gyro_levels is None:
                        pairs = [(float(level), float(level)) for level in sigma_levels]
                    else:
                        acc_levels = list(acc_levels)
                        gyro_levels = list(gyro_levels)
                        if len(acc_levels) == len(gyro_levels):
                            pairs = list(zip(acc_levels, gyro_levels))
                        else:
                            pairs = [(a, g) for a in acc_levels for g in gyro_levels]
                    for acc_sigma, gyro_sigma in pairs:
                        pert_cfg = dict(perturb)
                        pert_cfg.pop("levels", None)
                        pert_cfg.pop("sigma", None)
                        pert_cfg["acc_sigma"] = float(acc_sigma)
                        pert_cfg["gyro_sigma"] = float(gyro_sigma)
                        base = X_test_raw if apply_before_norm else X_test
                        X_pert = apply_perturbations(base.cpu().numpy(), pert_cfg, rng, groups, quat_groups=quat_groups)
                        X_pert = torch.tensor(X_pert)
                        if fold_norm_enabled and imu_mean is not None and imu_std is not None and apply_before_norm:
                            X_pert = _apply_zscore(X_pert, imu_mean, imu_std)
                        pert_loader = DataLoader(TensorDataset(X_pert, Y_test), **loader_args)

                        y_true_b, y_pred_b = evaluate_model(baseline, pert_loader, device, amp_enabled)
                        y_true_k, y_pred_k = evaluate_model(kd_student, pert_loader, device, amp_enabled)
                        y_true_b = _denormalize(y_true_b, ang_mean, ang_std)
                        y_pred_b = _denormalize(y_pred_b, ang_mean, ang_std)
                        y_true_k = _denormalize(y_true_k, ang_mean, ang_std)
                        y_pred_k = _denormalize(y_pred_k, ang_mean, ang_std)
                        for model_name, y_true, y_pred in [("baseline", y_true_b, y_pred_b), ("kd", y_true_k, y_pred_k)]:
                            robustness_rows.append(
                                {
                                    "heldout_subject": heldout_subject,
                                    "model": model_name,
                                    "perturb_type": pert_type,
                                    "level": float(acc_sigma),
                                    "level_unit": "component_sigma",
                                    "acc_sigma": float(acc_sigma),
                                    "gyro_sigma": float(gyro_sigma),
                                    "rmse": rmse(y_true, y_pred),
                                    "r2": r2_score(y_true, y_pred),
                                    "rmse_per_joint": rmse_per_joint(y_true, y_pred).tolist(),
                                }
                            )
                    continue

                if pert_type in {"quat_rotation_jitter", "quat_session_bias", "quat_drift_random_walk", "quat_quantization"}:
                    if pert_type == "quat_rotation_jitter":
                        levels = perturb.get("sigma_deg", []) or []
                        level_unit = "deg"
                        key = "sigma_deg"
                    elif pert_type == "quat_session_bias":
                        levels = perturb.get("bias_deg", []) or []
                        level_unit = "deg"
                        key = "bias_deg"
                    elif pert_type == "quat_drift_random_walk":
                        levels = perturb.get("drift_deg_per_step", []) or []
                        level_unit = "deg_per_step"
                        key = "drift_deg_per_step"
                    else:
                        levels = perturb.get("bits", []) or []
                        level_unit = "bits"
                        key = "bits"
                    for level in levels:
                        pert_cfg = dict(perturb)
                        pert_cfg.pop("levels", None)
                        pert_cfg[key] = float(level) if key != "bits" else int(level)
                        base = X_test_raw if apply_before_norm else X_test
                        X_pert = apply_perturbations(base.cpu().numpy(), pert_cfg, rng, groups, quat_groups=quat_groups)
                        X_pert = torch.tensor(X_pert)
                        if fold_norm_enabled and imu_mean is not None and imu_std is not None and apply_before_norm:
                            X_pert = _apply_zscore(X_pert, imu_mean, imu_std)
                        pert_loader = DataLoader(TensorDataset(X_pert, Y_test), **loader_args)
                        y_true_b, y_pred_b = evaluate_model(baseline, pert_loader, device, amp_enabled)
                        y_true_k, y_pred_k = evaluate_model(kd_student, pert_loader, device, amp_enabled)
                        y_true_b = _denormalize(y_true_b, ang_mean, ang_std)
                        y_pred_b = _denormalize(y_pred_b, ang_mean, ang_std)
                        y_true_k = _denormalize(y_true_k, ang_mean, ang_std)
                        y_pred_k = _denormalize(y_pred_k, ang_mean, ang_std)
                        for model_name, y_true, y_pred in [("baseline", y_true_b, y_pred_b), ("kd", y_true_k, y_pred_k)]:
                            robustness_rows.append(
                                {
                                    "heldout_subject": heldout_subject,
                                    "model": model_name,
                                    "perturb_type": pert_type,
                                    "level": float(level),
                                    "level_unit": level_unit,
                                    "rmse": rmse(y_true, y_pred),
                                    "r2": r2_score(y_true, y_pred),
                                    "rmse_per_joint": rmse_per_joint(y_true, y_pred).tolist(),
                                }
                            )
                    continue

                for level in levels if levels else [0.0]:
                    pert_cfg = dict(perturb)
                    pert_cfg.pop("levels", None)
                    if pert_type == "bias":
                        pert_cfg["bias_sigma"] = float(level)
                    elif pert_type == "drift":
                        pert_cfg["drift_sigma"] = float(level)
                    elif pert_type == "axis_rotation":
                        pert_cfg["degrees"] = float(level)
                    elif pert_type == "dropout":
                        pert_cfg["p"] = float(level)
                    else:
                        raise ValueError(f"Unknown perturbation type={pert_type}")

                    base = X_test_raw if apply_before_norm else X_test
                    X_pert = apply_perturbations(base.cpu().numpy(), pert_cfg, rng, groups, quat_groups=quat_groups)
                    X_pert = torch.tensor(X_pert)
                    if fold_norm_enabled and imu_mean is not None and imu_std is not None and apply_before_norm:
                        X_pert = _apply_zscore(X_pert, imu_mean, imu_std)
                    pert_loader = DataLoader(TensorDataset(X_pert, Y_test), **loader_args)

                    y_true_b, y_pred_b = evaluate_model(baseline, pert_loader, device, amp_enabled)
                    y_true_k, y_pred_k = evaluate_model(kd_student, pert_loader, device, amp_enabled)
                    y_true_b = _denormalize(y_true_b, ang_mean, ang_std)
                    y_pred_b = _denormalize(y_pred_b, ang_mean, ang_std)
                    y_true_k = _denormalize(y_true_k, ang_mean, ang_std)
                    y_pred_k = _denormalize(y_pred_k, ang_mean, ang_std)
                    for model_name, y_true, y_pred in [("baseline", y_true_b, y_pred_b), ("kd", y_true_k, y_pred_k)]:
                        robustness_rows.append(
                            {
                                "heldout_subject": heldout_subject,
                                "model": model_name,
                                "perturb_type": pert_type,
                                "level": float(level),
                                "level_unit": "deg" if pert_type == "axis_rotation" else ("fraction" if pert_type == "dropout" else "units"),
                                "rmse": rmse(y_true, y_pred),
                                "r2": r2_score(y_true, y_pred),
                                "rmse_per_joint": rmse_per_joint(y_true, y_pred).tolist(),
                            }
                        )

    # Aggregate metrics
    metrics_df = pd.DataFrame(metrics_rows)
    metrics_path = os.path.join(run_dir, "tables", "clean_metrics_by_fold.csv")
    metrics_df.to_csv(metrics_path, index=False)

    per_joint_df = pd.DataFrame(per_joint_rmse_rows)
    per_joint_path = os.path.join(run_dir, "tables", "per_joint_rmse_by_fold.csv")
    per_joint_df.to_csv(per_joint_path, index=False)

    robustness_df = pd.DataFrame(robustness_rows)
    if robustness_enabled:
        robustness_path = os.path.join(run_dir, "tables", "robustness_by_fold.csv")
        robustness_df.to_csv(robustness_path, index=False)

    # Summary aggregation
    summary_rows = []
    for model in metrics_df["model"].unique():
        sub = metrics_df[metrics_df["model"] == model]
        summary_rows.append(
            {
                "model": model,
                "rmse_mean": float(sub["rmse"].mean()),
                "rmse_std": float(sub["rmse"].std()),
                "r2_mean": float(sub["r2"].mean()),
                "r2_std": float(sub["r2"].std()),
                "mae_mean": float(sub["mae"].mean()),
                "mae_std": float(sub["mae"].std()),
                "n_folds": int(len(sub)),
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    summary_path = os.path.join(run_dir, "tables", "clean_summary.csv")
    summary_df.to_csv(summary_path, index=False)

    if robustness_enabled and not robustness_df.empty:
        agg_rows = []
        group_cols = ["model", "perturb_type", "level"]
        if "level_unit" in robustness_df.columns:
            group_cols.append("level_unit")
        for keys, sub in robustness_df.groupby(group_cols):
            if len(group_cols) == 4:
                model, pert_type, level, level_unit = keys
            else:
                model, pert_type, level = keys
                level_unit = ""
            agg_rows.append(
                {
                    "model": model,
                    "perturb_type": pert_type,
                    "level": float(level),
                    "level_unit": level_unit,
                    "rmse_mean": float(sub["rmse"].mean()),
                    "rmse_std": float(sub["rmse"].std()),
                    "r2_mean": float(sub["r2"].mean()),
                    "r2_std": float(sub["r2"].std()),
                }
            )
        robustness_summary = pd.DataFrame(agg_rows)
        robustness_summary_path = os.path.join(run_dir, "tables", "robustness_summary.csv")
        robustness_summary.to_csv(robustness_summary_path, index=False)
    else:
        robustness_summary = pd.DataFrame([])
        robustness_summary_path = ""

    # Paired stats KD vs baseline
    kd_rmse = metrics_df[metrics_df["model"] == "kd"]["rmse"].values
    base_rmse = metrics_df[metrics_df["model"] == "baseline"]["rmse"].values
    diffs = kd_rmse - base_rmse
    stats_cfg = config.get("stats", {})
    method = str(stats_cfg.get("method", "wilcoxon"))
    n_boot = int(stats_cfg.get("n_bootstrap", 5000))
    mean_diff, ci_low, ci_high = bootstrap_ci(diffs, n_bootstrap=n_boot, ci=0.95, seed=int(stats_cfg.get("seed", 0)))
    if method == "wilcoxon":
        p_value = wilcoxon_signed_rank(diffs)
    elif method == "t_test":
        p_value = paired_t_test(diffs)
    else:
        raise ValueError(f"Unsupported stats method={method}")

    stats_rows = [
        {
            "comparison": "kd_vs_baseline",
            "mean_diff": mean_diff,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "p_value": p_value,
            "n_folds": int(len(diffs)),
        }
    ]
    stats_path = os.path.join(run_dir, "tables", "paired_stats_rmse.csv")
    pd.DataFrame(stats_rows).to_csv(stats_path, index=False)

    # Win rate
    win_count = int(np.sum(kd_rmse < base_rmse))
    win_rate = 100.0 * win_count / max(len(kd_rmse), 1)

    # Plots
    plot_paths = []
    if config["outputs"].get("make_plots", True):
        mean_map = {}
        std_map = {}
        for model in ["baseline", "kd"] + (["teacher"] if include_teacher else []):
            sub = per_joint_df[per_joint_df["model"] == model]
            if sub.empty:
                continue
            values = np.stack(sub["rmse_per_joint"].values, axis=0)
            mean_map[model] = values.mean(axis=0)
            std_map[model] = values.std(axis=0)
        plot_paths.append(plot_per_joint_rmse_compare(run_dir, target_joints, mean_map, std_map))
        plot_paths.append(plot_fold_rmse_distribution(run_dir, metrics_rows))
        if robustness_enabled and not robustness_summary.empty:
            plot_paths.extend(plot_robustness_curves(run_dir, robustness_summary))
        if example_pack is not None:
            y_true_ex, y_base_ex, y_kd_ex = example_pack
            plot_paths.extend(
                plot_example_trajectories(
                    run_dir,
                    target_joints,
                    y_true_ex,
                    y_base_ex,
                    y_kd_ex,
                    seed=int(config["outputs"].get("example_seed", 0)),
                    n_examples=int(config["outputs"].get("n_examples", 3)),
                )
            )

    indegrees_summary = _load_indegrees_summary(config["data"].get("phase2_report_path", ""))
    overlap = df["overlap"].iloc[0] if "overlap" in df.columns and not df.empty else "unknown"
    segmentation = df["segmentation"].iloc[0] if "segmentation" in df.columns and not df.empty else "unknown"

    report_path = os.path.join(run_dir, "phase7_report.md")
    report_copy_path = os.path.join(output_dir, "phase7_report.md")
    report_copy_path = os.path.join(output_dir, "phase7_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Phase 7 Evaluation & Robustness Report\n\n")
        f.write("## Clean Evaluation (LOSO)\n")
        for _, row in summary_df.iterrows():
            f.write(
                f"- {row['model']}: RMSE {row['rmse_mean']:.4f}±{row['rmse_std']:.4f}, R2 {row['r2_mean']:.4f}±{row['r2_std']:.4f}, MAE {row['mae_mean']:.4f}±{row['mae_std']:.4f}\n"
            )
        f.write("\n")
        f.write(f"- KD beats baseline in {win_count}/{len(kd_rmse)} folds ({win_rate:.1f}%)\n\n")
        f.write("## Robustness Highlights\n")
        if robustness_enabled and not robustness_summary.empty:
            f.write("- Robustness evaluated under configured perturbations (see tables/robustness_summary.csv).\n")
            f.write("- Quaternion perturbations use multiplicative rotations to preserve valid orientations.\n")
            f.write("- Component-wise Gaussian noise is kept as a diagnostic and can renormalize quaternions.\n")
        else:
            f.write("- Robustness evaluation disabled.\n")
        f.write("\n")
        f.write("## Paired Statistics (RMSE, KD vs Baseline)\n")
        f.write(f"- mean_diff: {mean_diff:.6f}\n")
        f.write(f"- 95% CI: [{ci_low:.6f}, {ci_high:.6f}]\n")
        f.write(f"- p_value ({method}): {p_value:.6f}\n\n")
        f.write("## Validity Checks\n")
        f.write(f"- Angles are degrees (Phase 2 indegrees_summary): {indegrees_summary}\n")
        f.write("- Checkpoint target joints verified against config target_joints.\n")
        if include_teacher:
            f.write("- Teacher checkpoints loaded per held-out subject (no leakage).\n")
        else:
            f.write("- Teacher comparison disabled in config.\n")
        f.write("- Fold normalization uses train-only stats when enabled.\n")
        f.write(f"- Windowing: segmentation={segmentation}, overlap={overlap}\n\n")
        f.write("## Outputs\n")
        f.write(f"- clean_metrics_by_fold.csv: {metrics_path}\n")
        f.write(f"- per_joint_rmse_by_fold.csv: {per_joint_path}\n")
        if robustness_enabled:
            f.write(f"- robustness_by_fold.csv: {robustness_path}\n")
            f.write(f"- robustness_summary.csv: {robustness_summary_path}\n")
        f.write(f"- paired_stats_rmse.csv: {stats_path}\n")
        f.write(f"- plots: {os.path.join(run_dir, 'plots')}\n")
        f.write("\n")
        f.write("## Teacher Note\n")
        f.write("- Teacher uses angles→angles input/output and is included as context, not as the same inference task.\n")
    with open(report_copy_path, "w", encoding="utf-8") as f:
        with open(report_path, "r", encoding="utf-8") as src:
            f.write(src.read())
    with open(report_copy_path, "w", encoding="utf-8") as f:
        with open(report_path, "r", encoding="utf-8") as src:
            f.write(src.read())

    metrics_payload = {
        "phase": "phase7_eval_robustness",
        "run_dir": run_dir,
        "mean_rmse_baseline": float(summary_df[summary_df["model"] == "baseline"]["rmse_mean"].iloc[0]),
        "mean_rmse_kd": float(summary_df[summary_df["model"] == "kd"]["rmse_mean"].iloc[0]),
        "mean_rmse_teacher": float(summary_df[summary_df["model"] == "teacher"]["rmse_mean"].iloc[0]) if include_teacher else None,
        "n_folds": int(len(kd_rmse)),
        "win_rate_kd_vs_baseline": win_rate,
        "stats_method": method,
        "p_value": p_value,
    }
    write_metrics_json(run_dir, metrics_payload)

    latest_summary = {
        "phase": "phase7_eval_robustness",
        "run_dir": run_dir,
        "mean_rmse_kd": f"{metrics_payload['mean_rmse_kd']:.4f}",
        "mean_rmse_baseline": f"{metrics_payload['mean_rmse_baseline']:.4f}",
        "win_rate_kd_vs_baseline": f"{win_rate:.1f}%",
    }
    history_entry = f"- {time.strftime('%Y-%m-%d %H:%M:%S')} phase7_eval_robustness run_dir={run_dir} mean_rmse_kd={metrics_payload['mean_rmse_kd']:.4f}"
    docs_dir = os.path.join(PROJECT_ROOT, "docs")
    update_results_summary(docs_dir, latest_summary, history_entry=history_entry)

    figure_entries = []
    for p in plot_paths:
        if p.endswith(".png"):
            figure_entries.append({"path": os.path.join(run_dir, p), "caption": f"Phase 7 plot: {os.path.basename(p)}"})
    if figure_entries:
        update_figure_catalog(docs_dir, figure_entries)

    return {
        "run_dir": run_dir,
        "run_name": run_name,
        "mean_rmse_kd": metrics_payload["mean_rmse_kd"],
        "mean_rmse_baseline": metrics_payload["mean_rmse_baseline"],
        "win_rate": win_rate,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 7 robustness evaluation (LOSO, eval-only)")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--run-root", default="runs")
    parser.add_argument("--run-name", default=None)
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    run_ctx = build_run_context(__file__, args.run_root, args.run_name)
    parent_run_dir = run_ctx["run_dir"]
    parent_run_name = run_ctx["run_name"]
    setup_logging(config["outputs"]["output_dir"], run_dir=parent_run_dir)

    run_phase(config, args, parent_run_dir, parent_run_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
