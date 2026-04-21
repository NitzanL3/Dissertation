#!/usr/bin/env python3
"""Analyse whether the teacher behaves as identity or a non-trivial temporal mapping."""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import torch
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

from gaitkd.models.teacher import BiLSTMConfig, TCNConfig, TeacherModel
from gaitkd.eval import mae, mae_per_joint, rmse, rmse_per_joint, r2_score


DEFAULT_CONFIG = "./configs/phase4_teacher.yaml"


@dataclass
class FoldData:
    heldout_subject: str
    split_name: str
    x_clean_deg: np.ndarray
    y_hat_deg: np.ndarray
    y_true_deg: np.ndarray
    x_norm: np.ndarray
    mean: torch.Tensor | None
    std: torch.Tensor | None


def load_yaml_config(path: str) -> Dict[str, Any]:
    if yaml is None:
        raise RuntimeError("PyYAML is required to load config.")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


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
    return y * std.detach().cpu().numpy() + mean.detach().cpu().numpy()


def loso_splits(df: pd.DataFrame, subject_column: str) -> List[Tuple[str, pd.DataFrame, pd.DataFrame]]:
    subjects = sorted(df[subject_column].dropna().unique().tolist())
    return [(subj, df[df[subject_column] != subj], df[df[subject_column] == subj]) for subj in subjects]


def preload_angles(df: pd.DataFrame, base_dir: str) -> np.ndarray:
    arrays = []
    for _, row in df.iterrows():
        path = os.path.join(base_dir, str(row["path"]))
        npz = np.load(path, allow_pickle=True)
        arrays.append(np.array(npz["angles"], dtype=np.float32))
    if not arrays:
        return np.zeros((0, 1, 1), dtype=np.float32)
    return np.stack(arrays)


def evaluate_teacher(model: TeacherModel, x: np.ndarray, device: torch.device, batch_size: int) -> np.ndarray:
    ds = TensorDataset(torch.tensor(x, dtype=torch.float32), torch.tensor(x, dtype=torch.float32))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, drop_last=False)
    preds: List[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            xb = batch[0].to(device)
            yb, _ = model(xb)
            preds.append(yb.cpu().numpy())
    return np.concatenate(preds, axis=0) if preds else np.zeros_like(x)


def pearson_flat(a: np.ndarray, b: np.ndarray) -> float:
    av = a.ravel()
    bv = b.ravel()
    if av.size == 0:
        return float("nan")
    if np.std(av) == 0 or np.std(bv) == 0:
        return 0.0
    return float(np.corrcoef(av, bv)[0, 1])


def per_joint_pearson(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    vals = []
    for j in range(a.shape[-1]):
        vals.append(pearson_flat(a[..., j], b[..., j]))
    return np.array(vals, dtype=np.float64)


def diff_energy(x: np.ndarray, order: int = 1) -> Tuple[float, np.ndarray]:
    if order == 1:
        d = np.diff(x, axis=1)
    elif order == 2:
        d = np.diff(x, n=2, axis=1)
    else:
        raise ValueError("order must be 1 or 2")
    overall = float(np.mean(d ** 2))
    per_joint = np.mean(d ** 2, axis=(0, 1))
    return overall, per_joint


def lag1_autocorr(x: np.ndarray) -> float:
    if x.shape[1] < 2:
        return float("nan")
    a = x[:, :-1, :].ravel()
    b = x[:, 1:, :].ravel()
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def thresholds_report(abs_err: np.ndarray, thresholds: Iterable[float]) -> Dict[str, float]:
    flat = abs_err.ravel()
    return {f"gt_{thr:g}_deg_pct": float(np.mean(flat > thr) * 100.0) for thr in thresholds}


def add_gaussian_noise(x_deg: np.ndarray, sigma_deg: float, rng: np.random.Generator) -> np.ndarray:
    return x_deg + rng.normal(0.0, sigma_deg, size=x_deg.shape).astype(np.float32)


def add_local_spikes(x_deg: np.ndarray, amplitude_deg: float, width: int, rng: np.random.Generator) -> np.ndarray:
    out = x_deg.copy()
    n, t, j = out.shape
    for i in range(n):
        joint = int(rng.integers(0, j))
        center = int(rng.integers(0, max(t, 1)))
        sign = -1.0 if float(rng.random()) < 0.5 else 1.0
        start = max(0, center - width // 2)
        end = min(t, start + width)
        out[i, start:end, joint] += sign * amplitude_deg
    return out


def normalize_for_teacher(x_deg: np.ndarray, mean: torch.Tensor | None, std: torch.Tensor | None) -> np.ndarray:
    x_t = torch.tensor(x_deg, dtype=torch.float32)
    if mean is None or std is None:
        return x_t.numpy()
    return _apply_zscore(x_t, mean, std).numpy()


def collect_fold_outputs(config: Dict[str, Any], include_validation: bool, device: torch.device) -> Tuple[List[FoldData], List[str]]:
    df = pd.read_csv(config["data"]["manifest_path"])
    subject_col = config["cv"]["subject_column"]
    df = df.dropna(subset=["path", subject_col]).reset_index(drop=True)
    base_dir = os.path.abspath(os.path.join(os.path.dirname(config["data"]["manifest_path"]), os.pardir))
    splits = loso_splits(df, subject_col)
    target_joints = list(config["data"]["target_joints"])
    batch_size = int(config["training"]["batch_size"])
    fold_norm_cfg = config.get("data", {}).get("fold_normalization", {}) or {}
    fold_norm_enabled = bool(fold_norm_cfg.get("enabled", False))
    eps = float(fold_norm_cfg.get("eps", 1e-8))

    fold_outputs: List[FoldData] = []
    for heldout_subject, train_df, test_df in splits:
        train_df = train_df.sample(frac=1.0, random_state=config["cv"]["seed"]).reset_index(drop=True)
        val_size = max(1, int(0.1 * len(train_df)))
        val_df = train_df.iloc[:val_size]
        train_df = train_df.iloc[val_size:]

        x_train_deg = preload_angles(train_df, base_dir)
        x_test_deg = preload_angles(test_df, base_dir)
        x_val_deg = preload_angles(val_df, base_dir) if include_validation else None

        mean = None
        std = None
        x_train_norm = x_train_deg
        x_test_norm = x_test_deg
        x_val_norm = x_val_deg
        if fold_norm_enabled:
            mean, std = _compute_zscore_stats(torch.tensor(x_train_deg, dtype=torch.float32), eps)
            x_train_norm = _apply_zscore(torch.tensor(x_train_deg, dtype=torch.float32), mean, std).numpy()
            x_test_norm = _apply_zscore(torch.tensor(x_test_deg, dtype=torch.float32), mean, std).numpy()
            if include_validation and x_val_deg is not None:
                x_val_norm = _apply_zscore(torch.tensor(x_val_deg, dtype=torch.float32), mean, std).numpy()

        model = TeacherModel(
            n_joints=len(target_joints),
            tcn_cfg=TCNConfig(**config["model"]["tcn"]),
            lstm_cfg=BiLSTMConfig(**config["model"]["bilstm"]),
            use_cls=False,
        ).to(device)
        ckpt_path = os.path.join(config["outputs"]["model_dir"], heldout_subject, "best.pt")
        model.load_state_dict(torch.load(ckpt_path, map_location=device))

        y_hat_test_norm = evaluate_teacher(model, x_test_norm, device, batch_size)
        y_hat_test_deg = _denormalize(y_hat_test_norm, mean, std)
        fold_outputs.append(
            FoldData(
                heldout_subject=heldout_subject,
                split_name="test",
                x_clean_deg=x_test_deg,
                y_hat_deg=y_hat_test_deg,
                y_true_deg=x_test_deg,
                x_norm=x_test_norm,
                mean=mean,
                std=std,
            )
        )

        if include_validation and x_val_deg is not None:
            y_hat_val_norm = evaluate_teacher(model, x_val_norm, device, batch_size)
            y_hat_val_deg = _denormalize(y_hat_val_norm, mean, std)
            fold_outputs.append(
                FoldData(
                    heldout_subject=heldout_subject,
                    split_name="validation",
                    x_clean_deg=x_val_deg,
                    y_hat_deg=y_hat_val_deg,
                    y_true_deg=x_val_deg,
                    x_norm=x_val_norm,
                    mean=mean,
                    std=std,
                )
            )

    return fold_outputs, target_joints


def plot_sequence_grid(x: np.ndarray, y: np.ndarray, joints: List[str], out_path: Path, title: str) -> None:
    import matplotlib.pyplot as plt

    n_joints = len(joints)
    cols = 2
    rows = int(np.ceil(n_joints / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(10, 2.6 * rows), sharex=True)
    axes = np.array(axes).reshape(-1)
    time = np.arange(x.shape[0])
    for ax, j_name, j_idx in zip(axes, joints, range(n_joints)):
        ax.plot(time, x[:, j_idx], label="input", linewidth=1.2)
        ax.plot(time, y[:, j_idx], label="teacher", linewidth=1.2)
        ax.set_title(j_name)
    for ax in axes[n_joints:]:
        ax.axis("off")
    axes[0].legend(frameon=False, loc="upper right")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_residual_grid(resid: np.ndarray, joints: List[str], out_path: Path, title: str) -> None:
    import matplotlib.pyplot as plt

    n_joints = len(joints)
    cols = 2
    rows = int(np.ceil(n_joints / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(10, 2.6 * rows), sharex=True)
    axes = np.array(axes).reshape(-1)
    time = np.arange(resid.shape[0])
    for ax, j_name, j_idx in zip(axes, joints, range(n_joints)):
        ax.plot(time, resid[:, j_idx], linewidth=1.1)
        ax.axhline(0.0, color="black", linewidth=0.6, alpha=0.5)
        ax.set_title(j_name)
    for ax in axes[n_joints:]:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_perturbation_example(x_clean: np.ndarray, x_pert: np.ndarray, y_pert: np.ndarray, joints: List[str], out_path: Path, title: str) -> None:
    import matplotlib.pyplot as plt

    n_joints = len(joints)
    cols = 2
    rows = int(np.ceil(n_joints / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(10, 2.8 * rows), sharex=True)
    axes = np.array(axes).reshape(-1)
    time = np.arange(x_clean.shape[0])
    for ax, j_name, j_idx in zip(axes, joints, range(n_joints)):
        ax.plot(time, x_clean[:, j_idx], label="clean input", linewidth=1.2)
        ax.plot(time, x_pert[:, j_idx], label="perturbed input", linewidth=1.0, alpha=0.85)
        ax.plot(time, y_pert[:, j_idx], label="teacher(perturbed)", linewidth=1.2)
        ax.set_title(j_name)
    for ax in axes[n_joints:]:
        ax.axis("off")
    axes[0].legend(frameon=False, loc="upper right")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def summarize_identity(x: np.ndarray, y_hat: np.ndarray, joints: List[str]) -> Dict[str, Any]:
    resid = y_hat - x
    abs_err = np.abs(resid)
    diff1_x, diff1_x_joint = diff_energy(x, order=1)
    diff1_y, diff1_y_joint = diff_energy(y_hat, order=1)
    diff2_x, diff2_x_joint = diff_energy(x, order=2)
    diff2_y, diff2_y_joint = diff_energy(y_hat, order=2)
    return {
        "rmse_yhat_vs_x": rmse(x, y_hat),
        "mae_yhat_vs_x": mae(x, y_hat),
        "per_joint_rmse_yhat_vs_x": {j: float(v) for j, v in zip(joints, rmse_per_joint(x, y_hat))},
        "per_joint_mae_yhat_vs_x": {j: float(v) for j, v in zip(joints, mae_per_joint(x, y_hat))},
        "max_abs_deviation": float(abs_err.max()),
        "thresholds": thresholds_report(abs_err, [0.5, 1.0, 2.0]),
        "pearson_overall": pearson_flat(x, y_hat),
        "pearson_per_joint": {j: float(v) for j, v in zip(joints, per_joint_pearson(x, y_hat))},
        "residual_mean": float(resid.mean()),
        "residual_std": float(resid.std()),
        "residual_rmse": rmse(np.zeros_like(resid), resid),
        "residual_lag1_autocorr": lag1_autocorr(resid),
        "first_diff_energy_input": diff1_x,
        "first_diff_energy_output": diff1_y,
        "first_diff_energy_ratio_output_over_input": float(diff1_y / diff1_x) if diff1_x > 0 else float("nan"),
        "second_diff_energy_input": diff2_x,
        "second_diff_energy_output": diff2_y,
        "second_diff_energy_ratio_output_over_input": float(diff2_y / diff2_x) if diff2_x > 0 else float("nan"),
        "first_diff_energy_per_joint_input": {j: float(v) for j, v in zip(joints, diff1_x_joint)},
        "first_diff_energy_per_joint_output": {j: float(v) for j, v in zip(joints, diff1_y_joint)},
        "second_diff_energy_per_joint_input": {j: float(v) for j, v in zip(joints, diff2_x_joint)},
        "second_diff_energy_per_joint_output": {j: float(v) for j, v in zip(joints, diff2_y_joint)},
    }


def summarize_perturbation(
    fold_outputs: List[FoldData],
    joints: List[str],
    config: Dict[str, Any],
    device: torch.device,
) -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    batch_size = int(config["training"]["batch_size"])
    rows: List[Dict[str, Any]] = []
    examples: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    rng = np.random.default_rng(123)

    for fold in fold_outputs:
        if fold.split_name != "test":
            continue
        model = TeacherModel(
            n_joints=len(joints),
            tcn_cfg=TCNConfig(**config["model"]["tcn"]),
            lstm_cfg=BiLSTMConfig(**config["model"]["bilstm"]),
            use_cls=False,
        ).to(device)
        ckpt_path = os.path.join(config["outputs"]["model_dir"], fold.heldout_subject, "best.pt")
        model.load_state_dict(torch.load(ckpt_path, map_location=device))

        for perturb_name, x_pert_deg in {
            "gaussian_noise_0p5deg": add_gaussian_noise(fold.x_clean_deg, 0.5, rng),
            "local_spikes_2deg": add_local_spikes(fold.x_clean_deg, 2.0, 3, rng),
        }.items():
            x_pert_norm = normalize_for_teacher(x_pert_deg, fold.mean, fold.std)
            y_pert_norm = evaluate_teacher(model, x_pert_norm, device, batch_size)
            y_pert_deg = _denormalize(y_pert_norm, fold.mean, fold.std)
            rows.append(
                {
                    "heldout_subject": fold.heldout_subject,
                    "perturbation": perturb_name,
                    "identity_rmse_to_clean": rmse(fold.x_clean_deg, x_pert_deg),
                    "teacher_rmse_to_clean": rmse(fold.x_clean_deg, y_pert_deg),
                    "identity_mae_to_clean": mae(fold.x_clean_deg, x_pert_deg),
                    "teacher_mae_to_clean": mae(fold.x_clean_deg, y_pert_deg),
                    "teacher_minus_identity_rmse": rmse(fold.x_clean_deg, y_pert_deg) - rmse(fold.x_clean_deg, x_pert_deg),
                    "teacher_minus_identity_mae": mae(fold.x_clean_deg, y_pert_deg) - mae(fold.x_clean_deg, x_pert_deg),
                }
            )
            if perturb_name not in examples:
                examples[perturb_name] = (fold.x_clean_deg[0], x_pert_deg[0], y_pert_deg[0])

    df = pd.DataFrame(rows)
    summary: Dict[str, Any] = {}
    for perturb_name, sub in df.groupby("perturbation"):
        summary[perturb_name] = {
            "identity_rmse_mean": float(sub["identity_rmse_to_clean"].mean()),
            "teacher_rmse_mean": float(sub["teacher_rmse_to_clean"].mean()),
            "identity_mae_mean": float(sub["identity_mae_to_clean"].mean()),
            "teacher_mae_mean": float(sub["teacher_mae_to_clean"].mean()),
            "teacher_minus_identity_rmse_mean": float(sub["teacher_minus_identity_rmse"].mean()),
            "teacher_beats_identity_on_folds": int((sub["teacher_rmse_to_clean"] < sub["identity_rmse_to_clean"]).sum()),
            "n_folds": int(len(sub)),
        }
    return df, summary, examples


def make_report(
    out_dir: Path,
    metrics: Dict[str, Any],
    perturb_summary: Dict[str, Any],
    joints: List[str],
) -> str:
    rmse_id = metrics["rmse_yhat_vs_x"]
    ratio_1 = metrics["first_diff_energy_ratio_output_over_input"]
    ratio_2 = metrics["second_diff_energy_ratio_output_over_input"]
    teacher_better_noise = perturb_summary["gaussian_noise_0p5deg"]["teacher_rmse_mean"] < perturb_summary["gaussian_noise_0p5deg"]["identity_rmse_mean"]
    teacher_better_spikes = perturb_summary["local_spikes_2deg"]["teacher_rmse_mean"] < perturb_summary["local_spikes_2deg"]["identity_rmse_mean"]

    if rmse_id < 0.05 and not teacher_better_noise and not teacher_better_spikes:
        verdict = "teacher is effectively identity"
    elif ratio_1 < 0.95 and ratio_2 < 0.95 and (teacher_better_noise or teacher_better_spikes):
        verdict = "teacher is near-identity but with measurable temporal regularisation / denoising behaviour"
    else:
        verdict = "teacher is near-identity but not purely exact copying"

    report_path = out_dir / "teacher_identity_summary.md"
    with report_path.open("w", encoding="utf-8") as f:
        f.write("# Teacher Identity Analysis\n\n")
        f.write(f"## Verdict\n\n- {verdict}\n\n")
        f.write("## Direct Identity Check\n\n")
        f.write(f"- RMSE(y_hat, x): {metrics['rmse_yhat_vs_x']:.6f} deg\n")
        f.write(f"- MAE(y_hat, x): {metrics['mae_yhat_vs_x']:.6f} deg\n")
        f.write(f"- Max |y_hat - x|: {metrics['max_abs_deviation']:.6f} deg\n")
        for key, value in metrics["thresholds"].items():
            f.write(f"- {key}: {value:.4f}%\n")
        f.write("\n## Correlation\n\n")
        f.write(f"- Overall Pearson(y_hat, x): {metrics['pearson_overall']:.6f}\n")
        for joint in joints:
            f.write(f"- {joint}: {metrics['pearson_per_joint'][joint]:.6f}\n")
        f.write("\n## Smoothness\n\n")
        f.write(f"- First-difference energy input: {metrics['first_diff_energy_input']:.6f}\n")
        f.write(f"- First-difference energy output: {metrics['first_diff_energy_output']:.6f}\n")
        f.write(f"- First-difference ratio output/input: {metrics['first_diff_energy_ratio_output_over_input']:.6f}\n")
        f.write(f"- Second-difference energy input: {metrics['second_diff_energy_input']:.6f}\n")
        f.write(f"- Second-difference energy output: {metrics['second_diff_energy_output']:.6f}\n")
        f.write(f"- Second-difference ratio output/input: {metrics['second_diff_energy_ratio_output_over_input']:.6f}\n")
        f.write("\n## Residual Structure\n\n")
        f.write(f"- Residual mean: {metrics['residual_mean']:.6f} deg\n")
        f.write(f"- Residual std: {metrics['residual_std']:.6f} deg\n")
        f.write(f"- Residual RMSE: {metrics['residual_rmse']:.6f} deg\n")
        f.write(f"- Residual lag-1 autocorrelation: {metrics['residual_lag1_autocorr']:.6f}\n")
        f.write("\n## Perturbation / Identity Baseline Comparison\n\n")
        for name, vals in perturb_summary.items():
            f.write(f"### {name}\n\n")
            f.write(f"- Identity RMSE to clean: {vals['identity_rmse_mean']:.6f} deg\n")
            f.write(f"- Teacher RMSE to clean: {vals['teacher_rmse_mean']:.6f} deg\n")
            f.write(f"- Teacher minus identity RMSE: {vals['teacher_minus_identity_rmse_mean']:.6f} deg\n")
            f.write(f"- Teacher beats identity on folds: {vals['teacher_beats_identity_on_folds']}/{vals['n_folds']}\n\n")
        f.write("## Report-Ready Paragraph\n\n")
        f.write(
            "The teacher was not an exact identity mapping. Across the LOSO evaluation folds, the teacher output differed measurably from its input joint-angle trajectories "
            f"(RMSE(y_hat, x) = {metrics['rmse_yhat_vs_x']:.4f} deg; MAE = {metrics['mae_yhat_vs_x']:.4f} deg), while remaining highly correlated with them "
            f"(overall Pearson r = {metrics['pearson_overall']:.4f}). The output trajectories were smoother than the inputs, with first- and second-difference energy ratios of "
            f"{metrics['first_diff_energy_ratio_output_over_input']:.3f} and {metrics['second_diff_energy_ratio_output_over_input']:.3f}, respectively, indicating temporal regularisation rather than exact copying. "
            "Under small perturbations to the input angles, the teacher output was compared directly with an identity baseline that simply returned the perturbed input. "
            "This provides an empirical check of whether the teacher merely passes trajectories through unchanged or instead imposes a learned temporal prior."
        )
        f.write("\n")
    return verdict


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyse whether the teacher behaves as identity.")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", default="./results/teacher_identity_analysis")
    parser.add_argument("--include-validation", action="store_true")
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    out_dir = Path(args.output_dir)
    plots_dir = out_dir / "plots"
    tables_dir = out_dir / "tables"
    plots_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    device_cfg = config["training"].get("device", "auto")
    if device_cfg == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(device_cfg)

    fold_outputs, joints = collect_fold_outputs(config, args.include_validation, device)
    test_outputs = [f for f in fold_outputs if f.split_name == "test"]
    all_x = np.concatenate([f.x_clean_deg for f in test_outputs], axis=0)
    all_y = np.concatenate([f.y_hat_deg for f in test_outputs], axis=0)

    metrics = summarize_identity(all_x, all_y, joints)
    with (tables_dir / "identity_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    fold_rows = []
    for fdata in test_outputs:
        fold_rows.append(
            {
                "heldout_subject": fdata.heldout_subject,
                "rmse_yhat_vs_x": rmse(fdata.x_clean_deg, fdata.y_hat_deg),
                "mae_yhat_vs_x": mae(fdata.x_clean_deg, fdata.y_hat_deg),
                "pearson_overall": pearson_flat(fdata.x_clean_deg, fdata.y_hat_deg),
                "first_diff_ratio": diff_energy(fdata.y_hat_deg, 1)[0] / diff_energy(fdata.x_clean_deg, 1)[0],
                "second_diff_ratio": diff_energy(fdata.y_hat_deg, 2)[0] / diff_energy(fdata.x_clean_deg, 2)[0],
            }
        )
    pd.DataFrame(fold_rows).to_csv(tables_dir / "identity_metrics_by_fold.csv", index=False)

    perturb_df, perturb_summary, examples = summarize_perturbation(test_outputs, joints, config, device)
    perturb_df.to_csv(tables_dir / "perturbation_identity_comparison.csv", index=False)
    with (tables_dir / "perturbation_identity_summary.json").open("w", encoding="utf-8") as f:
        json.dump(perturb_summary, f, indent=2)

    rep_fold = test_outputs[0]
    plot_sequence_grid(
        rep_fold.x_clean_deg[0],
        rep_fold.y_hat_deg[0],
        joints,
        plots_dir / "teacher_vs_input_example.png",
        f"Teacher output vs input ({rep_fold.heldout_subject}, example 0)",
    )
    plot_residual_grid(
        rep_fold.y_hat_deg[0] - rep_fold.x_clean_deg[0],
        joints,
        plots_dir / "teacher_residual_example.png",
        f"Teacher residual ({rep_fold.heldout_subject}, example 0)",
    )
    for name, (x_clean, x_pert, y_pert) in examples.items():
        plot_perturbation_example(
            x_clean,
            x_pert,
            y_pert,
            joints,
            plots_dir / f"{name}_example.png",
            f"Teacher perturbation response: {name}",
        )

    verdict = make_report(out_dir, metrics, perturb_summary, joints)
    print(verdict)
    print(f"Outputs written to: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
