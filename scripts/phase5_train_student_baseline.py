#!/usr/bin/env python3
"""Phase 5: IMU-only student baseline with LOSO evaluation."""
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

from gaitkd.models.student import StudentModel, TCNConfig, BiLSTMConfig, count_parameters
from gaitkd.eval import mae, mae_per_joint, rmse, rmse_per_joint, r2_score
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
from gaitkd.target_smoothing import smooth_targets


DEFAULT_CONFIG = "./configs/phase5_student_baseline.yaml"


def load_yaml_config(path: str) -> Dict[str, Any]:
    if yaml is None:
        raise RuntimeError("PyYAML is required to load Phase 5 config.")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def setup_logging(output_dir: str, run_dir: str | None = None) -> None:
    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(output_dir, "phase5.log")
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


def train_one_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer,
                    loss_fn: nn.Module, device: torch.device, grad_clip: float,
                    amp_enabled: bool, scaler: torch.cuda.amp.GradScaler | None) -> float:
    model.train()
    total = 0.0
    count = 0
    for batch in loader:
        x, y = batch[0], batch[1]
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad()
        if amp_enabled and scaler is not None:
            with torch.cuda.amp.autocast():
                y_pred, _ = model(x)
                loss = loss_fn(y_pred, y)
            scaler.scale(loss).backward()
            if grad_clip and grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            y_pred, _ = model(x)
            loss = loss_fn(y_pred, y)
            loss.backward()
            if grad_clip and grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        total += float(loss.item())
        count += 1
    return total / max(count, 1)


def evaluate_regression(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_enabled: bool,
) -> Tuple[float, float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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
        empty = np.array([])
        return 0.0, 0.0, 0.0, empty, empty, empty, empty
    y_pred = np.concatenate(preds, axis=0)
    y_true = np.concatenate(trues, axis=0)
    return (
        rmse(y_true, y_pred),
        mae(y_true, y_pred),
        r2_score(y_true, y_pred),
        rmse_per_joint(y_true, y_pred),
        mae_per_joint(y_true, y_pred),
        y_true,
        y_pred,
    )


def _compute_zscore_stats(x: torch.Tensor, eps: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-channel z-score stats over (N, T, C) tensor."""
    mean = x.mean(dim=(0, 1), keepdim=True)
    std = x.std(dim=(0, 1), keepdim=True)
    std = torch.where(std < eps, torch.full_like(std, eps), std)
    return mean, std


def _apply_zscore(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (x - mean) / std


def _denormalize(y: np.ndarray, mean: torch.Tensor | None, std: torch.Tensor | None) -> np.ndarray:
    if mean is None or std is None:
        return y
    mean_np = mean.detach().cpu().numpy()
    std_np = std.detach().cpu().numpy()
    return y * std_np + mean_np


def plot_rmse_per_fold(out_dir: str, rows: List[Dict[str, Any]], plot_subdir: str = "figures") -> str:
    import matplotlib.pyplot as plt

    subjects = [r["heldout_subject"] for r in rows]
    rmses = [r["rmse"] for r in rows]
    plt.figure(figsize=(10, 4))
    plt.bar(subjects, rmses)
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("RMSE")
    plt.title("Student LOSO RMSE per subject")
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 5 IMU-only student baseline")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--run-root", default="runs")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--eval-only", action="store_true", help="Skip training and evaluate existing checkpoints.")
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    run_ctx = build_run_context(__file__, args.run_root, args.run_name)
    run_dir = run_ctx["run_dir"]

    output_dir = config["outputs"]["output_dir"]
    results_dir = config["outputs"]["results_dir"]
    model_dir = config["outputs"]["model_dir"]
    os.makedirs(os.path.join(output_dir, "figures"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "plots"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "tables"), exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    setup_logging(output_dir, run_dir=run_dir)
    snapshot_config(args.config, config, run_dir)
    write_command(run_dir, sys.argv)
    write_git_commit(run_dir, resolve_repo_root(SCRIPT_DIR))

    df = pd.read_csv(config["data"]["manifest_path"])
    df = df.dropna(subset=["path", config["cv"]["subject_column"]]).reset_index(drop=True)
    _validate_manifest(df, config["cv"]["subject_column"])

    target_joints = list(config.get("data", {}).get("target_joints", []) or [])
    strict_target_check = bool(config.get("data", {}).get("strict_target_check", True))
    allow_mismatch = bool(config.get("data", {}).get("allow_mismatched_checkpoint_targets", False))
    if not target_joints:
        logging.error("target_joints must be set in config for student baseline.")
        return 1
    manifest_joints = _resolve_manifest_joints(df)
    if strict_target_check and manifest_joints != target_joints:
        logging.error("Manifest joint names do not match target_joints. manifest=%s config=%s", manifest_joints, target_joints)
        return 1
    if "n_joints" in df.columns:
        unique_n = sorted(df["n_joints"].dropna().unique().tolist())
        if len(unique_n) != 1 or int(unique_n[0]) != len(target_joints):
            logging.error("Manifest n_joints mismatch. manifest=%s expected=%d", unique_n, len(target_joints))
            return 1

    fold_norm_cfg = config.get("data", {}).get("fold_normalization", {}) or {}
    fold_norm_enabled = bool(fold_norm_cfg.get("enabled", False))
    smoothing_cfg = config.get("target_smoothing", {}) or {}
    smoothing_enabled = bool(smoothing_cfg.get("enabled", False))
    if fold_norm_enabled and "normalised" in df.columns:
        non_none = df["normalised"].astype(str).str.lower().ne("none").any()
        if non_none:
            logging.error("Fold normalization enabled but manifest indicates pre-normalized data. Re-run Phase 2 with normalise: none.")
            return 1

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
    if smoothing_enabled:
        logging.info(
            "Target smoothing enabled: method=%s sigma=%s kernel_size=%s padding=%s",
            smoothing_cfg.get("method", "gaussian"),
            smoothing_cfg.get("sigma", 1.0),
            smoothing_cfg.get("kernel_size", "auto"),
            smoothing_cfg.get("padding", "reflect"),
        )

    random.seed(config["cv"]["seed"])
    np.random.seed(config["cv"]["seed"])
    torch.manual_seed(config["cv"]["seed"])

    base_dir = os.path.abspath(os.path.join(os.path.dirname(config["data"]["manifest_path"]), os.pardir))
    splits = loso_splits(df, config["cv"]["subject_column"])

    if debug_cfg.get("max_folds") is not None:
        splits = splits[: int(debug_cfg["max_folds"])]

    metrics_rows: List[Dict[str, Any]] = []
    joint_rmse_all: List[np.ndarray] = []
    example_plots: List[str] = []

    for heldout_subject, train_df, test_df in splits:
        train_subjects = sorted(train_df[config["cv"]["subject_column"]].unique())
        val_subject = train_subjects[0] if train_subjects else None
        if val_subject is None:
            continue
        val_df = train_df[train_df[config["cv"]["subject_column"]] == val_subject]
        train_df = train_df[train_df[config["cv"]["subject_column"]] != val_subject]
        if heldout_subject in set(train_df[config["cv"]["subject_column"]].unique()):
            logging.error("Leakage detected: held-out subject %s present in training set.", heldout_subject)
            return 1
        if heldout_subject in set(val_df[config["cv"]["subject_column"]].unique()):
            logging.error("Leakage detected: held-out subject %s present in validation set.", heldout_subject)
            return 1

        max_windows_per_fold = debug_cfg.get("max_windows_per_fold")

        try:
            if perf_cfg.get("preload_fold_to_ram", True):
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
                Y_train_eval = Y_train.clone()
                Y_val_eval = Y_val.clone()
                Y_test_eval = Y_test.clone()
                ang_mean = None
                ang_std = None
                if fold_norm_enabled:
                    eps = float(fold_norm_cfg.get("eps", 1e-8))
                    imu_mean, imu_std = _compute_zscore_stats(X_train, eps)
                    ang_mean, ang_std = _compute_zscore_stats(Y_train, eps)
                    X_train = _apply_zscore(X_train, imu_mean, imu_std)
                    X_val = _apply_zscore(X_val, imu_mean, imu_std)
                    X_test = _apply_zscore(X_test, imu_mean, imu_std)
                    Y_train_eval = _apply_zscore(Y_train_eval, ang_mean, ang_std)
                    Y_val_eval = _apply_zscore(Y_val_eval, ang_mean, ang_std)
                    Y_test_eval = _apply_zscore(Y_test_eval, ang_mean, ang_std)
                    Y_train = Y_train_eval.clone()
                    Y_val = Y_val_eval.clone()
                    Y_test = Y_test_eval.clone()
                if smoothing_enabled:
                    Y_train = smooth_targets(Y_train, smoothing_cfg)
                train_ds = TensorDataset(X_train, Y_train)
                val_ds = TensorDataset(X_val, Y_val_eval)
                test_ds = TensorDataset(X_test, Y_test_eval)
                logging.info("Fold preload_to_ram=True, N_train=%d N_val=%d N_test=%d", len(train_ds), len(val_ds), len(test_ds))
                preloaded = True
            else:
                raise RuntimeError("preload_fold_to_ram disabled")
        except Exception as exc:
            logging.warning("Preload failed, falling back to streaming: %s", exc)
            preloaded = False
            raise RuntimeError("Streaming fallback not implemented for Phase 5")

        num_workers = perf_cfg.get("num_workers_preload", 0) if preloaded else perf_cfg.get("num_workers_stream", 2)
        loader_args = dict(
            batch_size=config["training"]["batch_size"],
            num_workers=int(num_workers),
            shuffle=True,
            drop_last=False,
        )
        train_loader = DataLoader(train_ds, **loader_args)
        val_loader = DataLoader(val_ds, **{**loader_args, "shuffle": False})
        test_loader = DataLoader(test_ds, **{**loader_args, "shuffle": False})

        n_channels = X_train.shape[2]
        n_joints = Y_train.shape[2]
        expected_n_joints = len(target_joints)
        if n_joints != expected_n_joints:
            logging.error("Fold %s joint dim mismatch: %d (expected %d)", heldout_subject, n_joints, expected_n_joints)
            return 1
        logging.info("Fold %s input channels: %d, target joints: %d", heldout_subject, n_channels, n_joints)

        model = StudentModel(
            n_channels=n_channels,
            n_joints=n_joints,
            tcn_cfg=TCNConfig(**config["model"]["tcn"]),
            lstm_cfg=BiLSTMConfig(**config["model"]["bilstm"]),
            use_cls=config["model"]["heads"]["classification"],
        ).to(device)
        logging.info("Student parameters: %d", count_parameters(model))

        loss_fn = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=config["training"]["lr"], weight_decay=config["training"]["weight_decay"])

        if not args.eval_only:
            max_epochs = int(debug_cfg["max_epochs"]) if debug_cfg.get("max_epochs") is not None else int(config["training"]["max_epochs"])
            best_val = float("inf")
            patience = int(config["training"]["early_stopping_patience"])
            patience_left = patience

            for epoch in range(max_epochs):
                t0 = time.time()
                train_loss = train_one_epoch(
                    model,
                    train_loader,
                    optimizer,
                    loss_fn,
                    device,
                    config["training"]["grad_clip_norm"],
                    amp_enabled,
                    scaler,
                )
                val_rmse, _, _, _, _, _, _ = evaluate_regression(model, val_loader, device, amp_enabled)
                epoch_time = time.time() - t0
                throughput = (len(train_ds) / epoch_time) if epoch_time > 0 else 0.0
                logging.info("fold=%s epoch=%d train_loss=%.4f val_rmse=%.4f time=%.2fs throughput=%.1f samples/s", heldout_subject, epoch, train_loss, val_rmse, epoch_time, throughput)

                if val_rmse < best_val:
                    best_val = val_rmse
                    patience_left = patience
                    ckpt_path = os.path.join(model_dir, heldout_subject, "best.pt")
                    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
                    torch.save(model.state_dict(), ckpt_path)
                    with open(f"{ckpt_path}.meta.json", "w", encoding="utf-8") as f:
                        json.dump({"target_joints": target_joints}, f, indent=2)
                else:
                    patience_left -= 1
                    if patience_left <= 0:
                        break

        ckpt_path = os.path.join(model_dir, heldout_subject, "best.pt")
        if os.path.exists(ckpt_path):
            _verify_checkpoint_targets(ckpt_path, target_joints, allow_mismatch)
            model.load_state_dict(torch.load(ckpt_path, map_location=device))
        elif args.eval_only:
            logging.error("Eval-only requested but checkpoint missing: %s", ckpt_path)
            return 1

        _, _, _, _, _, y_true_norm, y_pred_norm = evaluate_regression(model, test_loader, device, amp_enabled)
        y_true = _denormalize(y_true_norm, ang_mean, ang_std)
        y_pred = _denormalize(y_pred_norm, ang_mean, ang_std)
        test_rmse = rmse(y_true, y_pred)
        test_mae = mae(y_true, y_pred)
        test_r2 = r2_score(y_true, y_pred)
        joint_rmse = rmse_per_joint(y_true, y_pred)
        joint_rmse_all.append(joint_rmse)
        metrics_rows.append(
            {
                "heldout_subject": heldout_subject,
                "rmse": test_rmse,
                "mae": test_mae,
                "r2": test_r2,
                "n_windows": len(test_df),
                "student_params_total": count_parameters(model),
                "target_smoothing_enabled": smoothing_enabled,
                "target_smoothing_method": smoothing_cfg.get("method", "none") if smoothing_enabled else "none",
            }
        )

        if config["outputs"]["make_plots"] and config["outputs"]["n_plot_examples_total"] > 0:
            example_plots.extend(save_examples(output_dir, y_true, y_pred, config["outputs"]["n_plot_examples_total"]))

    metrics_path = os.path.join(results_dir, "student_baseline_loso_metrics.csv")
    pd.DataFrame(metrics_rows).to_csv(metrics_path, index=False)

    mean_rmse = float(np.mean([r["rmse"] for r in metrics_rows])) if metrics_rows else 0.0
    std_rmse = float(np.std([r["rmse"] for r in metrics_rows])) if metrics_rows else 0.0
    mean_mae = float(np.mean([r["mae"] for r in metrics_rows])) if metrics_rows else 0.0
    std_mae = float(np.std([r["mae"] for r in metrics_rows])) if metrics_rows else 0.0
    mean_r2 = float(np.mean([r["r2"] for r in metrics_rows])) if metrics_rows else 0.0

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
    pred_plot = plot_pred_vs_true(run_dir, y_true, y_pred, plot_subdir="plots")
    if pred_plot:
        run_plot_paths.append(pred_plot)
    err_plot = plot_error_hist(run_dir, y_true, y_pred, plot_subdir="plots")
    if err_plot:
        run_plot_paths.append(err_plot)

    report_path = os.path.join(output_dir, "phase5_student_baseline_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Phase 5 Student Baseline Report\n\n")
        f.write("## Summary\n")
        f.write(f"- folds: {len(metrics_rows)}\n")
        f.write(f"- mean_rmse_deg: {mean_rmse:.4f}\n")
        f.write(f"- std_rmse_deg: {std_rmse:.4f}\n")
        f.write(f"- mean_mae_deg: {mean_mae:.4f}\n")
        f.write(f"- std_mae_deg: {std_mae:.4f}\n")
        f.write(f"- mean_r2: {mean_r2:.4f}\n\n")
        f.write(f"- target_joints: {target_joints}\n\n")
        f.write("## Supervision\n")
        if smoothing_enabled:
            f.write(
                f"- target smoothing: enabled (`{smoothing_cfg.get('method', 'gaussian')}`, sigma={smoothing_cfg.get('sigma', 1.0)}, kernel_size={smoothing_cfg.get('kernel_size', 'auto')})\n"
            )
            f.write("- smoothing applied to training targets only; validation and final test metrics use unsmoothed targets\n\n")
        else:
            f.write("- target smoothing: disabled\n\n")
        f.write("## Per-Fold Metrics\n")
        f.write("| subject | rmse_deg | mae_deg | r2 | n_windows |\n|---|---|---|---|---|\n")
        for row in metrics_rows:
            f.write(f"| {row['heldout_subject']} | {row['rmse']:.4f} | {row['mae']:.4f} | {row['r2']:.4f} | {row['n_windows']} |\n")
        f.write("\n")
        if plot_paths:
            f.write("## Plots\n")
            for p in plot_paths + example_plots:
                f.write(f"- {p}\n")

    per_subject_df = pd.DataFrame(metrics_rows)
    per_subject_df.to_csv(os.path.join(run_dir, "tables", "per_subject_metrics.csv"), index=False)
    per_subject_df.to_csv(os.path.join(results_dir, "per_subject_metrics.csv"), index=False)
    metrics_payload = {
        "phase": "phase5_student_baseline",
        "mean_rmse": mean_rmse,
        "std_rmse": std_rmse,
        "mean_mae": mean_mae,
        "std_mae": std_mae,
        "mean_r2": mean_r2,
        "n_folds": len(metrics_rows),
        "target_joints": target_joints,
        "target_smoothing": {
            "enabled": smoothing_enabled,
            "method": smoothing_cfg.get("method", "none") if smoothing_enabled else "none",
            "sigma": smoothing_cfg.get("sigma"),
            "kernel_size": smoothing_cfg.get("kernel_size"),
        },
        "run_dir": run_dir,
        "report_path": report_path,
    }
    write_metrics_json(run_dir, metrics_payload)

    latest_summary = {
        "phase": "phase5_student_baseline",
        "run_dir": run_dir,
        "mean_rmse": f"{mean_rmse:.4f}",
        "mean_mae": f"{mean_mae:.4f}",
        "mean_r2": f"{mean_r2:.4f}",
        "n_folds": str(len(metrics_rows)),
    }
    history_entry = f"- {time.strftime('%Y-%m-%d %H:%M:%S')} phase5_student_baseline run_dir={run_dir} mean_rmse={mean_rmse:.4f}"
    docs_dir = os.path.join(PROJECT_ROOT, "docs")
    update_results_summary(docs_dir, latest_summary, history_entry=history_entry)
    figure_entries = [
        {"path": os.path.join(run_dir, p), "caption": "LOSO RMSE per held-out subject (student baseline)."}
        for p in run_plot_paths if p.endswith("rmse_per_subject.png")
    ]
    if any(p.endswith("rmse_per_joint.png") for p in run_plot_paths):
        figure_entries.append(
            {"path": os.path.join(run_dir, "plots", "rmse_per_joint.png"), "caption": "Per-joint RMSE mean±std across LOSO folds (student baseline)."}
        )
    if pred_plot:
        figure_entries.append(
            {"path": os.path.join(run_dir, "plots", "pred_vs_true.png"), "caption": "Predicted vs true scatter (student baseline, joint 0)."}
        )
    if err_plot:
        figure_entries.append(
            {"path": os.path.join(run_dir, "plots", "error_hist.png"), "caption": "Distribution of prediction errors (student baseline)."}
        )
    if figure_entries:
        update_figure_catalog(docs_dir, figure_entries)

    logging.info("Phase 5 complete. Results: %s", metrics_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
