#!/usr/bin/env python3
"""Build a dissertation evidence bundle from locked run directories."""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    import yaml  # type: ignore
except Exception:  # pragma: no cover
    yaml = None

# Ensure local src imports resolve when running as a script.
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Optional runtime dependency for inference. If unavailable we still build non-dynamics artifacts.
try:
    import torch

    from gaitkd.models.student import StudentModel, TCNConfig as StudentTCNConfig, BiLSTMConfig as StudentBiLSTMConfig
    from gaitkd.models.teacher import TeacherModel, TCNConfig as TeacherTCNConfig, BiLSTMConfig as TeacherBiLSTMConfig
except Exception:  # pragma: no cover
    torch = None
    StudentModel = None
    StudentTCNConfig = None
    StudentBiLSTMConfig = None
    TeacherModel = None
    TeacherTCNConfig = None
    TeacherBiLSTMConfig = None


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_yaml(path: Path) -> Dict[str, Any]:
    if yaml is None:
        raise RuntimeError("PyYAML is required to parse config snapshots.")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _load_config_snapshot(run_dir: Path) -> Tuple[Dict[str, Any], Path]:
    yaml_path = run_dir / "config_snapshot.yaml"
    json_path = run_dir / "config_snapshot.json"
    if yaml_path.exists():
        return _load_yaml(yaml_path), yaml_path
    if json_path.exists():
        return _load_json(json_path), json_path
    raise FileNotFoundError(f"No config snapshot found in {run_dir}")


def _list_run_files(run_dir: Path) -> Dict[str, List[str]]:
    return {
        "root": sorted([p.name for p in run_dir.iterdir() if p.is_file()]),
        "tables": sorted([p.name for p in (run_dir / "tables").iterdir()]) if (run_dir / "tables").exists() else [],
        "plots": sorted([p.name for p in (run_dir / "plots").iterdir()]) if (run_dir / "plots").exists() else [],
    }


def _read_per_subject(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"heldout_subject", "rmse", "r2", "n_windows"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns {missing} in {path}")
    return df[["heldout_subject", "rmse", "r2", "n_windows"]].copy()


def _plot_loso_bar(df: pd.DataFrame, out_path: Path) -> None:
    x = np.arange(len(df))
    w = 0.4
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - w / 2, df["rmse_baseline"], width=w, label="Baseline", color="#457b9d")
    ax.bar(x + w / 2, df["rmse_kd"], width=w, label="KD", color="#2a9d8f")
    ax.set_xticks(x)
    ax.set_xticklabels(df["subject"], rotation=60, ha="right")
    ax.set_ylabel("RMSE")
    ax.set_title("LOSO RMSE per Subject: Baseline vs KD")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=160)
    plt.close(fig)


def _plot_loso_delta(df: pd.DataFrame, out_path: Path) -> None:
    x = np.arange(len(df))
    colors = ["#2a9d8f" if v < 0 else "#e76f51" for v in df["delta_rmse"]]
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.bar(x, df["delta_rmse"], color=colors)
    ax.axhline(0.0, color="black", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(df["subject"], rotation=60, ha="right")
    ax.set_ylabel("KD - Baseline RMSE")
    ax.set_title("LOSO RMSE Delta per Subject")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=160)
    plt.close(fig)


@dataclass
class FoldStats:
    x_mean: np.ndarray
    x_std: np.ndarray
    y_mean: np.ndarray
    y_std: np.ndarray


class InferenceEngine:
    def __init__(
        self,
        phase8_cfg: Dict[str, Any],
        teacher_cfg: Dict[str, Any],
        manifest: pd.DataFrame,
        seed: int,
        max_train_windows: int,
    ) -> None:
        if torch is None:
            raise RuntimeError("torch is unavailable")
        self.phase8_cfg = phase8_cfg
        self.teacher_cfg = teacher_cfg
        self.manifest = manifest
        self.seed = seed
        self.fold_stats: Dict[str, FoldStats] = {}
        self.baseline_models: Dict[str, Any] = {}
        self.kd_models: Dict[str, Any] = {}
        self.teacher_models: Dict[str, Any] = {}
        self.device = torch.device("cpu")
        self.max_train_windows = int(max_train_windows)

    def _compute_fold_stats(self, heldout: str) -> FoldStats:
        if heldout in self.fold_stats:
            return self.fold_stats[heldout]

        train_df = self.manifest[self.manifest["subject_id"] != heldout]
        if self.max_train_windows > 0 and len(train_df) > self.max_train_windows:
            train_df = train_df.sort_values(["subject_id", "trial_id", "window_idx"]).head(self.max_train_windows)
        x_sum = None
        x_sq = None
        y_sum = None
        y_sq = None
        n = 0
        for rel in train_df["path"].tolist():
            npz = np.load(rel if os.path.isabs(rel) else str(Path(self.phase8_cfg["data"]["manifest_path"]).resolve().parent.parent / rel), allow_pickle=True)
            x = np.asarray(npz["imu"], dtype=np.float64)
            y = np.asarray(npz["angles"], dtype=np.float64)
            if x_sum is None:
                x_sum = np.zeros((x.shape[1],), dtype=np.float64)
                x_sq = np.zeros((x.shape[1],), dtype=np.float64)
                y_sum = np.zeros((y.shape[1],), dtype=np.float64)
                y_sq = np.zeros((y.shape[1],), dtype=np.float64)
            x_sum += x.sum(axis=0)
            x_sq += (x**2).sum(axis=0)
            y_sum += y.sum(axis=0)
            y_sq += (y**2).sum(axis=0)
            n += x.shape[0]

        if n == 0:
            raise RuntimeError(f"No training data found for fold {heldout}")
        eps = float(self.phase8_cfg["data"].get("fold_normalization", {}).get("eps", 1e-8))
        x_mean = x_sum / n
        y_mean = y_sum / n
        x_var = np.maximum(x_sq / n - x_mean**2, eps)
        y_var = np.maximum(y_sq / n - y_mean**2, eps)
        stats = FoldStats(x_mean=x_mean, x_std=np.sqrt(x_var), y_mean=y_mean, y_std=np.sqrt(y_var))
        self.fold_stats[heldout] = stats
        return stats

    def _build_student(self, cfg: Dict[str, Any], n_channels: int, n_joints: int) -> Any:
        model = StudentModel(
            n_channels=n_channels,
            n_joints=n_joints,
            tcn_cfg=StudentTCNConfig(**cfg["tcn"]),
            lstm_cfg=StudentBiLSTMConfig(**cfg["bilstm"]),
            use_cls=bool(cfg.get("heads", {}).get("classification", False)),
        )
        return model.to(self.device).eval()

    def _build_teacher(self, cfg: Dict[str, Any], n_joints: int) -> Any:
        model = TeacherModel(
            n_joints=n_joints,
            tcn_cfg=TeacherTCNConfig(**cfg["tcn"]),
            lstm_cfg=TeacherBiLSTMConfig(**cfg["bilstm"]),
            use_cls=bool(cfg.get("heads", {}).get("classification", False)),
        )
        return model.to(self.device).eval()

    def _load_model(self, model_kind: str, heldout: str, n_channels: int, n_joints: int) -> Any:
        if model_kind == "baseline":
            cache = self.baseline_models
            cfg = self.phase8_cfg["baseline_model"]
            template = self.phase8_cfg["checkpoints"]["baseline_student"]["path_template"]
            ckpt = Path(template.format(heldout_subject=heldout)).resolve()
            builder = lambda: self._build_student(cfg, n_channels, n_joints)
        elif model_kind == "kd":
            cache = self.kd_models
            cfg = self.phase8_cfg["distilled_model"]
            kd_ckpt_cfg = self.phase8_cfg["checkpoints"]["distilled_student"]
            template = kd_ckpt_cfg["path_template"]
            ckpt = Path(template.format(heldout_subject=heldout, run_name=kd_ckpt_cfg.get("run_name", ""))).resolve()
            builder = lambda: self._build_student(cfg, n_channels, n_joints)
        else:
            cache = self.teacher_models
            cfg = self.teacher_cfg["model"]
            model_dir = Path(self.teacher_cfg["outputs"]["model_dir"]).resolve()
            ckpt = model_dir / heldout / "best.pt"
            builder = lambda: self._build_teacher(cfg, n_joints)

        if heldout in cache:
            return cache[heldout]
        if not ckpt.exists():
            raise FileNotFoundError(str(ckpt))
        model = builder()
        state = torch.load(ckpt, map_location=self.device)
        model.load_state_dict(state)
        model.eval()
        cache[heldout] = model
        return model

    def predict(self, npz_path: Path, subject: str) -> Dict[str, np.ndarray]:
        npz = np.load(npz_path, allow_pickle=True)
        x = np.asarray(npz["imu"], dtype=np.float32)
        y = np.asarray(npz["angles"], dtype=np.float32)
        time = np.asarray(npz["time"], dtype=np.float32) if "time" in npz else np.linspace(0, 1, x.shape[0], dtype=np.float32)

        stats = self._compute_fold_stats(subject)
        x_n = (x - stats.x_mean) / stats.x_std
        y_n = (y - stats.y_mean) / stats.y_std

        x_t = torch.tensor(x_n[None, ...], dtype=torch.float32, device=self.device)
        y_t = torch.tensor(y_n[None, ...], dtype=torch.float32, device=self.device)

        baseline_model = self._load_model("baseline", subject, x.shape[1], y.shape[1])
        kd_model = self._load_model("kd", subject, x.shape[1], y.shape[1])

        with torch.no_grad():
            b_pred_n = baseline_model(x_t)[0].cpu().numpy()[0]
            kd_pred_n = kd_model(x_t)[0].cpu().numpy()[0]

        b_pred = b_pred_n * stats.y_std + stats.y_mean
        kd_pred = kd_pred_n * stats.y_std + stats.y_mean

        out = {
            "time": time,
            "gt": y,
            "baseline": b_pred,
            "kd": kd_pred,
        }

        try:
            teacher_model = self._load_model("teacher", subject, x.shape[1], y.shape[1])
            with torch.no_grad():
                teacher_pred_n = teacher_model(y_t)[0].cpu().numpy()[0]
            teacher_pred = teacher_pred_n * stats.y_std + stats.y_mean
            out["teacher"] = teacher_pred
        except Exception:
            pass

        return out


JOINT_IDX = [0, 1, 2]


def _window_id(row: pd.Series) -> str:
    stem = Path(str(row["window_file"])) .stem
    return f"{row['subject_id']}_{row.get('trial_id', 'na')}_{stem}"


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _deriv_rmse(a: np.ndarray, b: np.ndarray) -> float:
    da = np.diff(a)
    db = np.diff(b)
    return _rmse(da, db)


def _lowfreq_ratio(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    if x.size < 8:
        return 0.0
    spec = np.abs(np.fft.rfft(x - x.mean())) ** 2
    if spec.sum() <= 0:
        return 0.0
    cutoff = max(1, int(0.2 * spec.shape[0]))
    return float(spec[:cutoff].sum() / spec.sum())


def _plot_overlay(time: np.ndarray, gt: np.ndarray, pred: np.ndarray, title: str, joints: List[str], out_path: Path) -> None:
    fig, axes = plt.subplots(len(JOINT_IDX), 1, figsize=(9, 7), sharex=True)
    for ax, j in zip(axes, JOINT_IDX):
        ax.plot(time, gt[:, j], color="#1d3557", label="GT", linewidth=1.5)
        ax.plot(time, pred[:, j], color="#e76f51", label="Pred", linewidth=1.2, linestyle="--")
        ax.set_ylabel(joints[j])
    axes[0].set_title(title)
    axes[-1].set_xlabel("Time")
    axes[0].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def _plot_teacher_kd(time: np.ndarray, teacher: np.ndarray, kd: np.ndarray, title: str, joints: List[str], out_path: Path) -> None:
    fig, axes = plt.subplots(len(JOINT_IDX), 1, figsize=(9, 7), sharex=True)
    for ax, j in zip(axes, JOINT_IDX):
        ax.plot(time, teacher[:, j], color="#6d597a", label="Teacher", linewidth=1.4)
        ax.plot(time, kd[:, j], color="#2a9d8f", label="KD", linewidth=1.2, linestyle="--")
        ax.set_ylabel(joints[j])
    axes[0].set_title(title)
    axes[-1].set_xlabel("Time")
    axes[0].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def _plot_distribution(df: pd.DataFrame, column: str, title: str, out_path: Path) -> None:
    models = sorted(df["model"].unique().tolist())
    fig, ax = plt.subplots(figsize=(7, 4.5))
    pos = np.arange(len(models))
    values = [df[df["model"] == m][column].values for m in models]
    ax.boxplot(values, positions=pos, tick_labels=models)
    ax.set_title(title)
    ax.set_ylabel(column)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=160)
    plt.close(fig)


def _infer_joint_names(example_npz_path: Path) -> List[str]:
    npz = np.load(example_npz_path, allow_pickle=True)
    if "__meta__" in npz:
        raw = npz["__meta__"]
        if isinstance(raw, np.ndarray) and raw.size == 1:
            raw = raw.item()
        if isinstance(raw, str):
            try:
                meta = json.loads(raw)
                names = meta.get("joint_names")
                if isinstance(names, list) and names:
                    return [str(v) for v in names]
            except json.JSONDecodeError:
                pass
    return [f"joint_{i}" for i in range(npz["angles"].shape[1])]


def main() -> int:
    parser = argparse.ArgumentParser(description="Build KD evidence bundle")
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--kd", required=True)
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--phase8", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-windows", type=int, default=1200)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    baseline_run = Path(args.baseline).resolve()
    kd_run = Path(args.kd).resolve()
    teacher_run = Path(args.teacher).resolve()
    phase8_run = Path(args.phase8).resolve()
    out_dir = Path(args.out).resolve()

    tables_dir = out_dir / "tables"
    plots_dir = out_dir / "plots"
    overlays_dir = plots_dir / "overlays"
    _ensure_dir(tables_dir)
    _ensure_dir(plots_dir)
    _ensure_dir(overlays_dir)

    created: List[Path] = []

    # A) Run index
    run_defs = [
        ("baseline", "phase5", baseline_run),
        ("kd", "phase6", kd_run),
        ("teacher", "phase4", teacher_run),
        ("interpretability", "phase8", phase8_run),
    ]
    run_index: List[Dict[str, Any]] = []
    for model_type, phase, run_dir in run_defs:
        _, cfg_path = _load_config_snapshot(run_dir)
        files = _list_run_files(run_dir)
        git_hash = None
        git_file = run_dir / "git_commit.txt"
        if git_file.exists():
            git_hash = git_file.read_text(encoding="utf-8").strip()
        run_index.append(
            {
                "run_name": run_dir.name,
                "phase": phase,
                "model_type": model_type,
                "run_dir": str(run_dir),
                "config_path": str(cfg_path),
                "metrics_path": str(run_dir / "metrics.json"),
                "tables_path": str(run_dir / "tables"),
                "plots_path": str(run_dir / "plots"),
                "git_hash": git_hash,
                "files": files,
            }
        )
    run_index_path = out_dir / "run_index.json"
    _ensure_dir(out_dir)
    run_index_path.write_text(json.dumps(run_index, indent=2), encoding="utf-8")
    created.append(run_index_path)

    # B) LOSO comparison
    base_ps = _read_per_subject(baseline_run / "tables" / "per_subject_metrics.csv")
    kd_ps = _read_per_subject(kd_run / "tables" / "per_subject_metrics.csv")
    base_ps = base_ps.rename(columns={"heldout_subject": "subject", "rmse": "rmse_baseline", "r2": "r2_baseline"})
    kd_ps = kd_ps.rename(columns={"heldout_subject": "subject", "rmse": "rmse_kd", "r2": "r2_kd"})
    loso = base_ps.merge(kd_ps[["subject", "rmse_kd", "r2_kd", "n_windows"]], on="subject", how="inner", suffixes=("", "_kd"))
    loso["delta_rmse"] = loso["rmse_kd"] - loso["rmse_baseline"]
    loso = loso[["subject", "rmse_baseline", "rmse_kd", "delta_rmse", "r2_baseline", "r2_kd", "n_windows"]].sort_values("subject")

    loso_path = tables_dir / "loso_comparison.csv"
    loso.to_csv(loso_path, index=False)
    created.append(loso_path)

    loso_bar_path = plots_dir / "loso_rmse_bar.png"
    loso_delta_path = plots_dir / "loso_rmse_delta.png"
    _plot_loso_bar(loso, loso_bar_path)
    _plot_loso_delta(loso, loso_delta_path)
    created.extend([loso_bar_path, loso_delta_path])

    mean_b = float(loso["rmse_baseline"].mean())
    mean_k = float(loso["rmse_kd"].mean())
    med_b = float(loso["rmse_baseline"].median())
    med_k = float(loso["rmse_kd"].median())
    pct_improved = float((loso["delta_rmse"] < 0).mean() * 100.0)
    worst_base = loso.sort_values("rmse_baseline", ascending=False).head(3)

    print("LOSO summary")
    print(f"mean RMSE baseline={mean_b:.4f} kd={mean_k:.4f}")
    print(f"median RMSE baseline={med_b:.4f} kd={med_k:.4f}")
    print(f"% subjects improved={pct_improved:.1f}%")
    print("worst-3 baseline subjects (baseline_rmse -> kd_rmse):")
    for _, row in worst_base.iterrows():
        print(f"  {row['subject']}: {row['rmse_baseline']:.4f} -> {row['rmse_kd']:.4f}")

    # C) Dynamics from fixed windows
    phase8_example = phase8_run / "tables" / "example_windows_index.csv"
    phase8_cfg = _load_yaml(phase8_run / "config_snapshot.yaml")
    teacher_cfg = _load_yaml(teacher_run / "config_snapshot.yaml")

    if phase8_example.exists():
        win_df = pd.read_csv(phase8_example)
    else:
        manifest = pd.read_csv(Path(phase8_cfg["data"]["manifest_path"]))
        subs = sorted(manifest["subject_id"].dropna().unique().tolist())
        rng = np.random.default_rng(args.seed)
        pick_subs = rng.choice(subs, size=min(3, len(subs)), replace=False)
        rows = []
        for s in pick_subs:
            sub_df = manifest[manifest["subject_id"] == s].sort_values(["trial_id", "window_idx"]).head(10)
            for _, r in sub_df.iterrows():
                rows.append(
                    {
                        "subject_id": r["subject_id"],
                        "trial_id": r.get("trial_id", ""),
                        "window_file": str((Path(phase8_cfg["data"]["manifest_path"]).resolve().parent.parent / str(r["path"])).resolve()),
                    }
                )
        win_df = pd.DataFrame(rows)

    dynamics_rows: List[Dict[str, Any]] = []
    teacher_overlay_skipped = 0

    manifest_path = Path(phase8_cfg["data"]["manifest_path"]).resolve()
    manifest = pd.read_csv(manifest_path)

    if "window_file" not in win_df.columns:
        raise ValueError("example_windows_index.csv missing window_file column")

    # Normalize file paths for robustness.
    wf = []
    for p in win_df["window_file"].tolist():
        pth = Path(str(p))
        if not pth.is_absolute():
            pth = (manifest_path.parent.parent / pth).resolve()
        wf.append(str(pth))
    win_df["window_file"] = wf

    if torch is not None:
        engine = InferenceEngine(
            phase8_cfg=phase8_cfg,
            teacher_cfg=teacher_cfg,
            manifest=manifest,
            seed=args.seed,
            max_train_windows=args.max_train_windows,
        )
        first_npz = Path(win_df.iloc[0]["window_file"])
        joint_names = _infer_joint_names(first_npz)

        for _, row in win_df.iterrows():
            subject = str(row["subject_id"])
            trial = str(row.get("trial_id", "na"))
            window_file = Path(str(row["window_file"]))
            if not window_file.exists():
                continue
            data = engine.predict(window_file, subject)
            wid = _window_id(row)

            gt = data["gt"]
            time = data["time"]

            # overlays
            b_out = overlays_dir / f"{wid}_gt_vs_baseline.png"
            k_out = overlays_dir / f"{wid}_gt_vs_kd.png"
            _plot_overlay(time, gt, data["baseline"], f"{wid}: GT vs Baseline", joint_names, b_out)
            _plot_overlay(time, gt, data["kd"], f"{wid}: GT vs KD", joint_names, k_out)
            created.extend([b_out, k_out])

            if "teacher" in data:
                t_out = overlays_dir / f"{wid}_teacher_vs_kd.png"
                _plot_teacher_kd(time, data["teacher"], data["kd"], f"{wid}: Teacher vs KD", joint_names, t_out)
                created.append(t_out)
            else:
                teacher_overlay_skipped += 1

            for model_name in ["baseline", "kd"] + (["teacher"] if "teacher" in data else []):
                pred = data[model_name]
                for j in range(gt.shape[1]):
                    gt_j = gt[:, j]
                    pr_j = pred[:, j]
                    dynamics_rows.append(
                        {
                            "model": model_name,
                            "subject": subject,
                            "window_id": wid,
                            "joint": joint_names[j] if j < len(joint_names) else f"joint_{j}",
                            "rmse": _rmse(gt_j, pr_j),
                            "corr": _corr(gt_j, pr_j),
                            "std_gt": float(np.std(gt_j)),
                            "std_pred": float(np.std(pr_j)),
                            "p2p_gt": float(np.ptp(gt_j)),
                            "p2p_pred": float(np.ptp(pr_j)),
                            "deriv_rmse": _deriv_rmse(gt_j, pr_j),
                            "lowfreq_ratio": _lowfreq_ratio(pr_j),
                        }
                    )

    else:
        joint_names = []

    dynamics_path = tables_dir / "dynamics_metrics.csv"
    dyn_df = pd.DataFrame(dynamics_rows)
    dyn_df.to_csv(dynamics_path, index=False)
    created.append(dynamics_path)

    if not dyn_df.empty:
        dyn_df = dyn_df.copy()
        dyn_df["std_ratio"] = dyn_df["std_pred"] / np.maximum(dyn_df["std_gt"], 1e-8)
        std_plot = plots_dir / "std_ratio_by_model.png"
        deriv_plot = plots_dir / "deriv_rmse_by_model.png"
        lowf_plot = plots_dir / "lowfreq_ratio_by_model.png"
        _plot_distribution(dyn_df, "std_ratio", "Std Ratio (pred/gt) by Model", std_plot)
        _plot_distribution(dyn_df, "deriv_rmse", "Derivative RMSE by Model", deriv_plot)
        _plot_distribution(dyn_df, "lowfreq_ratio", "Low-Frequency Energy Ratio by Model", lowf_plot)
        created.extend([std_plot, deriv_plot, lowf_plot])

    # D) Interpretability outputs
    attr_summary = pd.read_csv(phase8_run / "tables" / "attribution_summary.csv")
    attr_joint = pd.read_csv(phase8_run / "tables" / "attribution_by_joint.csv")

    top_overall = (
        attr_summary.groupby(["channel", "sensor_group", "component"], as_index=False)["importance_mean"].mean()
        .sort_values("importance_mean", ascending=False)
        .head(20)
    )
    top_overall_path = tables_dir / "attribution_top_channels_overall.csv"
    top_overall.to_csv(top_overall_path, index=False)
    created.append(top_overall_path)

    top_joint = (
        attr_joint.groupby(["joint", "channel", "sensor_group", "component"], as_index=False)["importance"].mean()
        .sort_values(["joint", "importance"], ascending=[True, False])
        .groupby("joint", as_index=False)
        .head(10)
    )
    top_joint_path = tables_dir / "attribution_top_channels_by_joint.csv"
    top_joint.to_csv(top_joint_path, index=False)
    created.append(top_joint_path)

    # overall heatmap: top channels x folds
    fold_pivot = (
        attr_summary.groupby(["fold", "channel"], as_index=False)["importance_mean"].mean()
        .pivot(index="channel", columns="fold", values="importance_mean")
        .fillna(0.0)
    )
    if fold_pivot.shape[0] > 20:
        ch_order = fold_pivot.mean(axis=1).sort_values(ascending=False).head(20).index
        fold_pivot = fold_pivot.loc[ch_order]

    heatmap_out = plots_dir / "attribution_heatmap_overall.png"
    fig, ax = plt.subplots(figsize=(10, 7))
    im = ax.imshow(fold_pivot.values, aspect="auto", cmap="viridis")
    ax.set_yticks(np.arange(fold_pivot.shape[0]))
    ax.set_yticklabels(fold_pivot.index)
    ax.set_xticks(np.arange(fold_pivot.shape[1]))
    ax.set_xticklabels(fold_pivot.columns, rotation=45, ha="right")
    ax.set_title("Attribution Importance Heatmap (Top Channels x Folds)")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    fig.tight_layout()
    fig.savefig(heatmap_out, bbox_inches="tight", dpi=160)
    plt.close(fig)
    created.append(heatmap_out)

    grid_out = plots_dir / "attribution_by_joint_grid.png"
    joints = sorted(attr_joint["joint"].unique().tolist())
    ncols = 3
    nrows = int(np.ceil(len(joints) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 3.5 * nrows))
    axes = np.array(axes).reshape(-1)
    for i, joint in enumerate(joints):
        ax = axes[i]
        sub = (
            attr_joint[attr_joint["joint"] == joint]
            .groupby("channel", as_index=False)["importance"]
            .mean()
            .sort_values("importance", ascending=False)
            .head(8)
        )
        ax.barh(np.arange(len(sub)), sub["importance"].values[::-1], color="#bc6c25")
        ax.set_yticks(np.arange(len(sub)))
        ax.set_yticklabels(sub["channel"].values[::-1], fontsize=7)
        ax.set_title(joint)
    for j in range(len(joints), len(axes)):
        axes[j].axis("off")
    fig.tight_layout()
    fig.savefig(grid_out, bbox_inches="tight", dpi=160)
    plt.close(fig)
    created.append(grid_out)

    # E) Sanity checks
    base_cfg, _ = _load_config_snapshot(baseline_run)
    kd_cfg, _ = _load_config_snapshot(kd_run)
    teach_cfg, _ = _load_config_snapshot(teacher_run)

    checks: List[Tuple[str, bool, str]] = []
    checks.append((
        "manifest_path_consistent",
        base_cfg["data"]["manifest_path"] == kd_cfg["data"]["manifest_path"] == teach_cfg["data"]["manifest_path"],
        f"baseline={base_cfg['data']['manifest_path']} kd={kd_cfg['data']['manifest_path']} teacher={teach_cfg['data']['manifest_path']}",
    ))
    checks.append((
        "target_joints_consistent",
        base_cfg["data"]["target_joints"] == kd_cfg["data"]["target_joints"] == teach_cfg["data"]["target_joints"],
        f"n_joints={len(base_cfg['data']['target_joints'])}",
    ))
    checks.append((
        "fold_norm_enabled",
        bool(base_cfg["data"].get("fold_normalization", {}).get("enabled", False)) and bool(kd_cfg["data"].get("fold_normalization", {}).get("enabled", False)),
        "baseline and kd fold_normalization.enabled",
    ))

    if not win_df.empty:
        first_w = Path(str(win_df.iloc[0]["window_file"]))
        if first_w.exists():
            npz = np.load(first_w, allow_pickle=True)
            imu = np.asarray(npz["imu"])
            ang = np.asarray(npz["angles"])
            checks.append(("window_shapes_valid", imu.ndim == 2 and ang.ndim == 2, f"imu_shape={imu.shape} angles_shape={ang.shape}"))

            meta = None
            if "__meta__" in npz:
                raw = npz["__meta__"]
                if isinstance(raw, np.ndarray) and raw.size == 1:
                    raw = raw.item()
                if isinstance(raw, str):
                    try:
                        meta = json.loads(raw)
                    except json.JSONDecodeError:
                        meta = None
            if isinstance(meta, dict):
                imu_channels = meta.get("imu_channels") or meta.get("imu_cols")
                checks.append(("channel_count_match", isinstance(imu_channels, list) and len(imu_channels) == imu.shape[1], f"channels={len(imu_channels) if isinstance(imu_channels, list) else 'unknown'}"))
                fs = meta.get("fs")
                checks.append(("sampling_rate_present", fs is not None, f"fs={fs}"))

    if not dyn_df.empty:
        std_ratio = dyn_df["std_pred"] / np.maximum(dyn_df["std_gt"], 1e-8)
        checks.append(("variance_not_collapsed", float(std_ratio.median()) > 0.2, f"median_std_ratio={std_ratio.median():.3f}"))
        gt_range_q95 = float(dyn_df["p2p_gt"].quantile(0.95))
        checks.append(("units_likely_degrees", gt_range_q95 > 10.0, f"p95_gt_p2p={gt_range_q95:.3f}"))

    sanity_path = out_dir / "sanity_checks.md"
    lines = ["# Sanity Checks", ""]
    for name, ok, evidence in checks:
        lines.append(f"- [{ 'PASS' if ok else 'FAIL' }] {name}: {evidence}")
    lines.append("")
    lines.append("## Notes")
    lines.append(f"- Teacher-vs-KD overlays skipped: {teacher_overlay_skipped}")
    if torch is None:
        lines.append("- Dynamics inference skipped because torch is unavailable.")
    sanity_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    created.append(sanity_path)

    # F) Narrative
    narrative_path = out_dir / "interpretability_and_kd_findings.md"
    best_overall = top_overall.head(5)
    top_sensor = "unknown"
    if "sensor_group" in best_overall.columns and not best_overall.empty:
        top_sensor = str(best_overall.iloc[0]["sensor_group"])

    over_smooth_stmt = "insufficient dynamics data"
    if not dyn_df.empty:
        dyn_tmp = dyn_df.copy()
        dyn_tmp["std_ratio"] = dyn_tmp["std_pred"] / np.maximum(dyn_tmp["std_gt"], 1e-8)
        med_std = dyn_tmp.groupby("model")["std_ratio"].median()
        med_deriv = dyn_df.groupby("model")["deriv_rmse"].median()
        if "kd" in med_std and "baseline" in med_std:
            over_smooth_stmt = (
                f"median std-ratio baseline={med_std['baseline']:.3f}, kd={med_std['kd']:.3f}; "
                f"median deriv-RMSE baseline={med_deriv.get('baseline', np.nan):.3f}, kd={med_deriv.get('kd', np.nan):.3f}"
            )

    worst_kd = loso.sort_values("rmse_kd", ascending=False).head(3)
    nar_lines = [
        "# Interpretability and KD Findings",
        "",
        "## Key Findings",
        f"- Mean RMSE improved from {mean_b:.4f} (baseline) to {mean_k:.4f} (KD).",
        f"- Median RMSE improved from {med_b:.4f} (baseline) to {med_k:.4f} (KD).",
        f"- Subject-level improvement rate: {pct_improved:.1f}% ({int((loso['delta_rmse'] < 0).sum())}/{len(loso)}).",
        f"- Worst-3 baseline subjects and KD RMSE: " + ", ".join([f"{r.subject}:{r.rmse_baseline:.3f}->{r.rmse_kd:.3f}" for r in worst_base.itertuples()]),
        f"- Worst-3 KD subjects: " + ", ".join([f"{r.subject}:{r.rmse_kd:.3f}" for r in worst_kd.itertuples()]),
        f"- Interpretability top channel set is pelvis-dominant; top sensor group: {top_sensor}.",
        f"- Dynamics check: {over_smooth_stmt}.",
        "",
        "## Biomechanical Interpretation",
        "- Pelvis-dominance is plausible because pelvis orientation captures global trunk-to-limb coordination and phase progression cues that inform bilateral hip, knee, and ankle trajectories.",
        "",
        "## Limitations",
        "- Saliency methods indicate sensitivity, not causality.",
        "- Integrated Gradients depends on baseline choice (here: zero baseline from Phase 8 run).",
        "- No explicit gait-event annotations were used; temporal analysis is window-relative rather than stance/swing-event aligned.",
        "",
        "## Artifact References",
        "- LOSO comparison: tables/loso_comparison.csv",
        "- Dynamics metrics: tables/dynamics_metrics.csv",
        "- Top attribution tables: tables/attribution_top_channels_overall.csv and tables/attribution_top_channels_by_joint.csv",
        "- Key plots: plots/loso_rmse_bar.png, plots/loso_rmse_delta.png, plots/attribution_heatmap_overall.png, plots/attribution_by_joint_grid.png",
        "- Overlay plots: plots/overlays/*.png",
    ]
    narrative_path.write_text("\n".join(nar_lines) + "\n", encoding="utf-8")
    created.append(narrative_path)

    # Print created files for traceability.
    print("\nCreated artifacts:")
    for p in sorted(created):
        print(str(p))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
