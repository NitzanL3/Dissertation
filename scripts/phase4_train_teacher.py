#!/usr/bin/env python3
"""Phase 4: Teacher model training with LOSO evaluation."""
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

from gaitkd.data import DatasetConfig, WindowDataset, loso_splits
from gaitkd.models.teacher import TeacherModel, TCNConfig, BiLSTMConfig
from gaitkd.eval import rmse, rmse_per_joint, r2_score, classification_accuracy, macro_f1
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


DEFAULT_CONFIG = "./configs/phase4_teacher.yaml"


def load_yaml_config(path: str) -> Dict[str, Any]:
    if yaml is None:
        raise RuntimeError("PyYAML is required to load Phase 4 config.")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def setup_logging(output_dir: str, run_dir: str | None = None) -> None:
    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(output_dir, "phase4.log")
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


def get_amp_enabled(device: torch.device, use_amp: bool) -> bool:
    if not use_amp:
        return False
    if device.type == "cuda":
        return True
    if device.type == "mps":
        logging.info("AMP on MPS is experimental; disabling by default.")
        return False
    return False


def train_one_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer,
                    loss_fn: nn.Module, device: torch.device, grad_clip: float,
                    amp_enabled: bool, scaler: torch.cuda.amp.GradScaler | None) -> float:
    model.train()
    total = 0.0
    count = 0
    for batch in loader:
        valid_mask = None
        if isinstance(batch, dict):
            if "valid" in batch and isinstance(batch["valid"], torch.Tensor):
                valid_mask = batch["valid"].bool()
            x = batch["x"]
            y = batch["y_reg"]
        else:
            # TensorDataset returns tuple (x, y, label)
            x, y = batch[0], batch[1]
        if valid_mask is not None:
            if not valid_mask.any():
                continue
            x = x[valid_mask]
            y = y[valid_mask]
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


def evaluate_regression(model: nn.Module, loader: DataLoader, device: torch.device,
                        amp_enabled: bool) -> Tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    preds = []
    trues = []
    with torch.no_grad():
        for batch in loader:
            valid_mask = None
            if isinstance(batch, dict):
                if "valid" in batch and isinstance(batch["valid"], torch.Tensor):
                    valid_mask = batch["valid"].bool()
                x = batch["x"]
                y = batch["y_reg"]
            else:
                x, y = batch[0], batch[1]
            if valid_mask is not None:
                if not valid_mask.any():
                    continue
                x = x[valid_mask]
                y = y[valid_mask]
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


def plot_rmse_per_fold(out_dir: str, rows: List[Dict[str, Any]], plot_subdir: str = "figures") -> str:
    import matplotlib.pyplot as plt

    subjects = [r["heldout_subject"] for r in rows]
    rmses = [r["rmse"] for r in rows]
    plt.figure(figsize=(10, 4))
    plt.bar(subjects, rmses)
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("RMSE")
    plt.title("LOSO RMSE per subject")
    plt.tight_layout()
    path = os.path.join(out_dir, plot_subdir, "rmse_per_subject.png")
    plt.savefig(path, dpi=150)
    plt.close()
    return f"{plot_subdir}/rmse_per_subject.png"


def plot_per_joint_rmse(out_dir: str, joint_names: List[str], values: np.ndarray, plot_subdir: str = "figures") -> str:
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 4))
    plt.bar(joint_names, values)
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("RMSE")
    plt.title("Per-joint RMSE (mean across folds)")
    plt.tight_layout()
    path = os.path.join(out_dir, plot_subdir, "rmse_per_joint.png")
    plt.savefig(path, dpi=150)
    plt.close()
    return f"{plot_subdir}/rmse_per_joint.png"


def save_pred_examples(
    out_dir: str,
    subject: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_examples: int,
    plot_subdir: str = "figures",
) -> List[str]:
    import matplotlib.pyplot as plt

    paths = []
    if y_true.size == 0:
        return paths
    n_examples = min(n_examples, y_true.shape[0])
    for i in range(n_examples):
        plt.figure(figsize=(10, 4))
        plt.plot(y_true[i, :, 0], label="true")
        plt.plot(y_pred[i, :, 0], label="pred")
        plt.legend()
        plt.title(f"{subject} example {i}")
        plt.tight_layout()
        fname = f"{plot_subdir}/{subject}_example_{i}.png"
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


def _preload_dataset(dataset: WindowDataset, device: torch.device | None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Preload a dataset into memory (optionally onto device)."""
    xs = []
    ys = []
    labels = []
    for i in range(len(dataset)):
        item = dataset[i]
        if not item.get("valid", True):
            continue
        xs.append(item["x"])
        ys.append(item["y_reg"])
        labels.append(item["y_cls"])
    x = torch.tensor(np.stack(xs), dtype=torch.float32)
    y = torch.tensor(np.stack(ys), dtype=torch.float32)
    l = torch.tensor(np.array(labels), dtype=torch.long)
    if device is not None:
        x = x.to(device)
        y = y.to(device)
        l = l.to(device)
    return x, y, l


def _compute_zscore_stats(x: torch.Tensor, eps: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-joint z-score stats over (N, T, C) tensor."""
    mean = x.mean(dim=(0, 1), keepdim=True)
    std = x.std(dim=(0, 1), keepdim=True)
    std = torch.where(std < eps, torch.full_like(std, eps), std)
    return mean, std


def _apply_zscore(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (x - mean) / std


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 4 teacher training (LOSO)")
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

    manifest_path = config["data"]["manifest_path"]
    df = pd.read_csv(manifest_path)
    df = df.dropna(subset=["path", config["cv"]["subject_column"]]).reset_index(drop=True)
    _validate_manifest(df, config["cv"]["subject_column"])

    target_joints = list(config.get("data", {}).get("target_joints", []) or [])
    strict_target_check = bool(config.get("data", {}).get("strict_target_check", True))
    allow_mismatch = bool(config.get("data", {}).get("allow_mismatched_checkpoint_targets", False))
    if not target_joints:
        logging.error("target_joints must be set in config for teacher training.")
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
    if fold_norm_enabled and "normalised" in df.columns:
        non_none = df["normalised"].astype(str).str.lower().ne("none").any()
        if non_none:
            logging.error("Fold normalization enabled but manifest indicates pre-normalized data. Re-run Phase 2 with normalise: none.")
            return 1

    device = get_device(config["training"]["device"])
    perf_cfg = config.get("performance", {})
    amp_enabled = get_amp_enabled(device, bool(perf_cfg.get("use_amp", True)))
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    logging.info("Using device: %s", device)
    logging.info("AMP enabled: %s", amp_enabled)
    logging.info("Target joints (ordered): %s", target_joints)
    torch.manual_seed(config["cv"]["seed"])
    np.random.seed(config["cv"]["seed"])
    random.seed(config["cv"]["seed"])

    base_dir = os.path.abspath(os.path.join(os.path.dirname(manifest_path), os.pardir))

    label_map = {}
    label_map_path = config["data"].get("label_map_path")
    if label_map_path and os.path.exists(label_map_path):
        with open(label_map_path, "r", encoding="utf-8") as f:
            label_map = json.load(f)

    splits = loso_splits(df, config["cv"]["subject_column"])
    if not splits:
        logging.error("No LOSO splits found.")
        return 1

    metrics_rows: List[Dict[str, Any]] = []
    joint_rmse_all: List[np.ndarray] = []
    example_plots: List[str] = []

    for heldout_subject, train_df, test_df in splits:
        # Simple train/val split (random)
        train_df = train_df.sample(frac=1.0, random_state=config["cv"]["seed"]).reset_index(drop=True)
        val_size = max(1, int(0.1 * len(train_df)))
        val_df = train_df.iloc[:val_size]
        train_df = train_df.iloc[val_size:]
        if heldout_subject in set(train_df[config["cv"]["subject_column"]].unique()):
            logging.error("Leakage detected: held-out subject %s present in training set.", heldout_subject)
            return 1
        if heldout_subject in set(val_df[config["cv"]["subject_column"]].unique()):
            logging.error("Leakage detected: held-out subject %s present in validation set.", heldout_subject)
            return 1

        ds_cfg = DatasetConfig(
            manifest_path=config["data"]["manifest_path"],
            label_map_path=config["data"].get("label_map_path"),
            use_labels=config["data"]["use_labels"],
            label_ignore_value=config["data"]["label_ignore_value"],
            angles_input_noise_std=config["data"].get("angles_input_noise_std", 0.0),
        )
        lru_cache_size = int(perf_cfg.get("lru_cache_size", 0))

        preload = bool(perf_cfg.get("preload_fold_to_ram", True))
        max_windows = perf_cfg.get("max_windows_per_fold")
        if max_windows is not None:
            train_df = train_df.head(int(max_windows))
            val_df = val_df.head(int(max_windows))
            test_df = test_df.head(int(max_windows))

        if preload:
            try:
                logging.info("Preloading fold to RAM: %s", heldout_subject)
                train_ds = WindowDataset(train_df, base_dir, ds_cfg, train=True, lru_cache_size=0)
                val_ds = WindowDataset(val_df, base_dir, ds_cfg, train=False, lru_cache_size=0)
                test_ds = WindowDataset(test_df, base_dir, ds_cfg, train=False, lru_cache_size=0)
                X_train, Y_train, L_train = _preload_dataset(train_ds, device if perf_cfg.get("preload_to_device", False) else None)
                X_val, Y_val, L_val = _preload_dataset(val_ds, device if perf_cfg.get("preload_to_device", False) else None)
                X_test, Y_test, L_test = _preload_dataset(test_ds, device if perf_cfg.get("preload_to_device", False) else None)
                if fold_norm_enabled:
                    if not perf_cfg.get("preload_to_device", False):
                        X_train = X_train.float()
                        Y_train = Y_train.float()
                    eps = float(fold_norm_cfg.get("eps", 1e-8))
                    mean, std = _compute_zscore_stats(X_train, eps)
                    X_train = _apply_zscore(X_train, mean, std)
                    Y_train = _apply_zscore(Y_train, mean, std)
                    X_val = _apply_zscore(X_val, mean, std)
                    Y_val = _apply_zscore(Y_val, mean, std)
                    X_test = _apply_zscore(X_test, mean, std)
                    Y_test = _apply_zscore(Y_test, mean, std)
                train_ds = TensorDataset(X_train, Y_train, L_train)
                val_ds = TensorDataset(X_val, Y_val, L_val)
                test_ds = TensorDataset(X_test, Y_test, L_test)
                logging.info("Fold preload_to_ram=True, N_train=%d N_val=%d N_test=%d", len(train_ds), len(val_ds), len(test_ds))
                preloaded = True
            except Exception as exc:
                logging.warning("Preload failed, falling back to LRU cache: %s", exc)
                preloaded = False
                train_ds = WindowDataset(train_df, base_dir, ds_cfg, train=True, lru_cache_size=lru_cache_size)
                val_ds = WindowDataset(val_df, base_dir, ds_cfg, train=False, lru_cache_size=lru_cache_size)
                test_ds = WindowDataset(test_df, base_dir, ds_cfg, train=False, lru_cache_size=lru_cache_size)
        else:
            preloaded = False
            train_ds = WindowDataset(train_df, base_dir, ds_cfg, train=True, lru_cache_size=lru_cache_size)
            val_ds = WindowDataset(val_df, base_dir, ds_cfg, train=False, lru_cache_size=lru_cache_size)
            test_ds = WindowDataset(test_df, base_dir, ds_cfg, train=False, lru_cache_size=lru_cache_size)
        if fold_norm_enabled and not preloaded:
            logging.error("Fold normalization requires preload_fold_to_ram=true for Phase 4.")
            return 1

        num_workers = 0 if preloaded else int(perf_cfg.get("num_workers", config["training"]["num_workers"]))
        pin_memory = bool(perf_cfg.get("pin_memory", device.type == "cuda"))
        if device.type == "mps":
            pin_memory = False
        persistent_workers = bool(perf_cfg.get("persistent_workers", True)) if num_workers > 0 else False
        prefetch_factor = 2 if num_workers > 0 else None

        loader_args = dict(
            batch_size=config["training"]["batch_size"],
            num_workers=num_workers,
            shuffle=True,
            drop_last=False,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
        )
        if prefetch_factor is not None:
            loader_args["prefetch_factor"] = prefetch_factor

        train_loader = DataLoader(train_ds, **loader_args)
        val_loader = DataLoader(val_ds, **{**loader_args, "shuffle": False})
        test_loader = DataLoader(test_ds, **{**loader_args, "shuffle": False})

        # Determine joint count
        expected_n_joints = len(target_joints)
        if preloaded:
            n_joints = X_train.shape[2]
        else:
            sample_item = train_ds[0]
            n_joints = sample_item["x"].shape[1]
        if n_joints != expected_n_joints:
            logging.error("Fold %s joint dim mismatch: %d (expected %d)", heldout_subject, n_joints, expected_n_joints)
            return 1
        logging.info("Fold %s input joints: %d", heldout_subject, n_joints)

        n_classes = config["model"]["classification_head"].get("num_classes")
        if config["model"]["heads"]["classification"] and not n_classes and label_map:
            n_classes = len(label_map)

        model = TeacherModel(
            n_joints=n_joints,
            tcn_cfg=TCNConfig(**config["model"]["tcn"]),
            lstm_cfg=BiLSTMConfig(**config["model"]["bilstm"]),
            use_cls=config["model"]["heads"]["classification"],
            n_classes=n_classes,
        ).to(device)

        loss_fn = nn.MSELoss() if config["loss"]["regression"] == "mse" else nn.SmoothL1Loss()
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config["training"]["lr"],
            weight_decay=config["training"]["weight_decay"],
        )

        if not args.eval_only:
            best_val = float("inf")
            patience = config["training"]["early_stopping_patience"]
            patience_left = patience
            val_every = int(perf_cfg.get("val_every", 1))
            if val_every < 1:
                val_every = 1
            last_val_rmse = None

            for epoch in range(config["training"]["max_epochs"]):
                start_time = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
                end_time = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
                if start_time is not None:
                    start_time.record()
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
                run_val = (epoch % val_every == 0) or (epoch == config["training"]["max_epochs"] - 1)
                if run_val:
                    val_rmse, _, _, _, _ = evaluate_regression(model, val_loader, device, amp_enabled)
                    last_val_rmse = val_rmse
                else:
                    val_rmse = last_val_rmse if last_val_rmse is not None else float("inf")
                if end_time is not None:
                    end_time.record()
                    torch.cuda.synchronize()
                    epoch_time = start_time.elapsed_time(end_time) / 1000.0
                else:
                    epoch_time = None
                if run_val:
                    if epoch_time is not None:
                        logging.info(
                            "%s epoch %d train_loss=%.4f val_rmse=%.4f epoch_time_sec=%.2f",
                            heldout_subject,
                            epoch,
                            train_loss,
                            val_rmse,
                            epoch_time,
                        )
                    else:
                        logging.info(
                            "%s epoch %d train_loss=%.4f val_rmse=%.4f",
                            heldout_subject,
                            epoch,
                            train_loss,
                            val_rmse,
                        )
                else:
                    if epoch_time is not None:
                        logging.info(
                            "%s epoch %d train_loss=%.4f val_rmse=skipped epoch_time_sec=%.2f",
                            heldout_subject,
                            epoch,
                            train_loss,
                            epoch_time,
                        )
                    else:
                        logging.info(
                            "%s epoch %d train_loss=%.4f val_rmse=skipped",
                            heldout_subject,
                            epoch,
                            train_loss,
                        )

                if run_val:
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

        # Load best checkpoint
        ckpt_path = os.path.join(model_dir, heldout_subject, "best.pt")
        if os.path.exists(ckpt_path):
            _verify_checkpoint_targets(ckpt_path, target_joints, allow_mismatch)
            model.load_state_dict(torch.load(ckpt_path, map_location=device))
        elif args.eval_only:
            logging.error("Eval-only requested but checkpoint missing: %s", ckpt_path)
            return 1

        test_rmse, test_r2, joint_rmse, y_true, y_pred = evaluate_regression(model, test_loader, device, amp_enabled)
        joint_rmse_all.append(joint_rmse)
        metrics_rows.append(
            {
                "heldout_subject": heldout_subject,
                "rmse": test_rmse,
                "r2": test_r2,
                "n_windows": len(test_df),
            }
        )

        if config["outputs"]["save_predictions"] and y_true.size > 0 and bool(perf_cfg.get("save_predictions", True)):
            out_pred = os.path.join(results_dir, f"preds_{heldout_subject}.npz")
            np.savez_compressed(out_pred, y_true=y_true, y_pred=y_pred)

        if bool(perf_cfg.get("make_plots_during_training", False)):
            example_plots.extend(
                save_pred_examples(
                    output_dir,
                    heldout_subject,
                    y_true,
                    y_pred,
                    config["outputs"]["n_plot_examples_per_fold"],
                )
            )

    metrics_path = os.path.join(results_dir, "teacher_loso_metrics.csv")
    pd.DataFrame(metrics_rows).to_csv(metrics_path, index=False)

    mean_rmse = float(np.mean([r["rmse"] for r in metrics_rows]))
    std_rmse = float(np.std([r["rmse"] for r in metrics_rows]))
    mean_r2 = float(np.mean([r["r2"] for r in metrics_rows]))

    joint_rmse_mean = np.mean(np.stack(joint_rmse_all), axis=0) if joint_rmse_all else np.array([])

    plot_paths = []
    plot_paths.append(plot_rmse_per_fold(output_dir, metrics_rows))
    if joint_rmse_mean.size > 0:
        plot_paths.append(plot_per_joint_rmse(output_dir, target_joints, joint_rmse_mean))

    run_plot_paths: List[str] = []
    run_plot_paths.append(plot_rmse_per_fold(run_dir, metrics_rows, plot_subdir="plots"))
    if joint_rmse_mean.size > 0:
        run_plot_paths.append(plot_per_joint_rmse(run_dir, target_joints, joint_rmse_mean, plot_subdir="plots"))
    pred_plot = plot_pred_vs_true(run_dir, y_true, y_pred, plot_subdir="plots")
    if pred_plot:
        run_plot_paths.append(pred_plot)
    err_plot = plot_error_hist(run_dir, y_true, y_pred, plot_subdir="plots")
    if err_plot:
        run_plot_paths.append(err_plot)

    # Report
    # Dataset stats for report
    sample_meta = {}
    sample_len = None
    if not df.empty:
        sample_path = os.path.join(base_dir, df.iloc[0]["path"])
        try:
            with np.load(sample_path, allow_pickle=True) as npz:
                if "__meta__" in npz:
                    sample_meta = json.loads(npz["__meta__"][0])
                if "angles" in npz:
                    sample_len = npz["angles"].shape[0]
        except Exception:
            pass

    report_path = os.path.join(output_dir, "phase4_teacher_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Phase 4 Teacher Report\n\n")
        f.write("## Config\n")
        f.write(f"- manifest: {config['data']['manifest_path']}\n")
        f.write(f"- use_labels: {config['data']['use_labels']}\n\n")
        f.write("## Dataset\n")
        f.write(f"- windows: {len(df)}\n")
        f.write(f"- subjects: {df[config['cv']['subject_column']].nunique()}\n")
        f.write(f"- joints: {target_joints}\n")
        f.write(f"- window_length: {sample_len if sample_len is not None else 'unknown'}\n\n")
        f.write("## Summary\n")
        f.write(f"- folds: {len(metrics_rows)}\n")
        f.write(f"- mean_rmse: {mean_rmse:.4f}\n")
        f.write(f"- std_rmse: {std_rmse:.4f}\n")
        f.write(f"- mean_r2: {mean_r2:.4f}\n\n")
        f.write("## Per-Fold Metrics\n")
        f.write("| subject | rmse | r2 | n_windows |\n|---|---|---|---|\n")
        for row in metrics_rows:
            f.write(f"| {row['heldout_subject']} | {row['rmse']:.4f} | {row['r2']:.4f} | {row['n_windows']} |\n")
        f.write("\n")
        if plot_paths or example_plots:
            f.write("## Plots\n")
            for p in plot_paths + example_plots:
                f.write(f"- {p}\n")

    pd.DataFrame(metrics_rows).to_csv(os.path.join(run_dir, "tables", "per_subject_metrics.csv"), index=False)
    metrics_payload = {
        "phase": "phase4_teacher",
        "mean_rmse": mean_rmse,
        "std_rmse": std_rmse,
        "mean_r2": mean_r2,
        "n_folds": len(metrics_rows),
        "target_joints": target_joints,
        "run_dir": run_dir,
        "report_path": report_path,
    }
    write_metrics_json(run_dir, metrics_payload)

    latest_summary = {
        "phase": "phase4_teacher",
        "run_dir": run_dir,
        "mean_rmse": f"{mean_rmse:.4f}",
        "mean_r2": f"{mean_r2:.4f}",
        "n_folds": str(len(metrics_rows)),
    }
    history_entry = f"- {time.strftime('%Y-%m-%d %H:%M:%S')} phase4_teacher run_dir={run_dir} mean_rmse={mean_rmse:.4f}"
    docs_dir = os.path.join(PROJECT_ROOT, "docs")
    update_results_summary(docs_dir, latest_summary, history_entry=history_entry)
    figure_entries = [
        {"path": os.path.join(run_dir, p), "caption": "LOSO RMSE per held-out subject (teacher model)."}
        for p in run_plot_paths if p.endswith("rmse_per_subject.png")
    ]
    if any(p.endswith("rmse_per_joint.png") for p in run_plot_paths):
        figure_entries.append(
            {"path": os.path.join(run_dir, "plots", "rmse_per_joint.png"), "caption": "Per-joint RMSE averaged across LOSO folds (teacher model)."}
        )
    if pred_plot:
        figure_entries.append(
            {"path": os.path.join(run_dir, "plots", "pred_vs_true.png"), "caption": "Predicted vs true scatter (teacher model, joint 0)."}
        )
    if err_plot:
        figure_entries.append(
            {"path": os.path.join(run_dir, "plots", "error_hist.png"), "caption": "Distribution of prediction errors (teacher model)."}
        )
    if figure_entries:
        update_figure_catalog(docs_dir, figure_entries)

    logging.info("Phase 4 complete. Results: %s", metrics_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
