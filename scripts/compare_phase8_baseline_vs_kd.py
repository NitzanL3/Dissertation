#!/usr/bin/env python3
"""Compare phase 8 baseline interpretability against retained KD runs."""
from __future__ import annotations

import json
import os
import sys
import argparse
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from gaitkd.interpretability import build_baseline, integrated_gradients, occlusion_sensitivity, summarize_attributions
from phase8_interpretability import (
    StudentBiLSTMConfig,
    StudentModel,
    StudentTCNConfig,
    _apply_zscore,
    _compute_ig_for_joint,
    _compute_zscore_stats,
    _extract_channel_names,
    _verify_checkpoint_targets,
    get_device,
    load_yaml_config,
    loso_splits,
    preload_fold_tensors,
    resolve_ckpt_path,
)


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "phase8_baseline_vs_kd"
DEFAULT_RUN_SPECS: Dict[str, Dict[str, Any]] = {
    "baseline": {
        "run_dir": PROJECT_ROOT / "runs/2026-04-05/phase8_baseline_lightweight",
        "model_key": "baseline",
    },
    "200k_kd": {
        "run_dir": PROJECT_ROOT / "runs/2026-03-16/phase8_200k_bigru",
        "model_key": "kd",
    },
    "250k_kd": {
        "run_dir": PROJECT_ROOT / "runs/2026-02-21/phase8_interpretability_153009",
        "model_key": "kd",
    },
    "450k_kd": {
        "run_dir": PROJECT_ROOT / "runs/2026-03-15/phase8_450k_bigru",
        "model_key": "kd",
    },
    "550k_kd": {
        "run_dir": PROJECT_ROOT / "runs/2026-03-15/phase8_550k_bilstm",
        "model_key": "kd",
    },
}
LOCAL_SENSOR_MAP = {
    "pelvis_tilt": {"XSens_Pelvis", "XSens_Sternum"},
    "hip_flexion_r": {"XSens_Pelvis", "XSens_UpperLeg_Right"},
    "knee_angle_r": {"XSens_UpperLeg_Right", "XSens_LowerLeg_Right"},
    "ankle_angle_r": {"XSens_LowerLeg_Right", "XSens_Foot_Right"},
    "hip_flexion_l": {"XSens_Pelvis", "XSens_UpperLeg_Left"},
    "knee_angle_l": {"XSens_UpperLeg_Left", "XSens_LowerLeg_Left"},
    "ankle_angle_l": {"XSens_LowerLeg_Left", "XSens_Foot_Left"},
}
BODY_SEGMENT_MAP = {
    "pelvis": {"XSens_Pelvis", "XSens_Sternum"},
    "left_proximal": {"XSens_UpperLeg_Left"},
    "left_distal": {"XSens_LowerLeg_Left", "XSens_Foot_Left"},
    "right_proximal": {"XSens_UpperLeg_Right"},
    "right_distal": {"XSens_LowerLeg_Right", "XSens_Foot_Right"},
    "upper_body_other": {"XSens_Hand_Right"},
}


def _normalize(v: np.ndarray) -> np.ndarray:
    total = float(np.sum(v))
    if total <= 0.0:
        return np.zeros_like(v)
    return v / total


def _entropy(p: np.ndarray) -> float:
    p = p[p > 0]
    if p.size == 0:
        return 0.0
    return float(-np.sum(p * np.log(p)))


def _gini(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    if np.allclose(x.sum(), 0.0):
        return 0.0
    x = np.sort(x)
    n = x.size
    idx = np.arange(1, n + 1)
    return float((2 * np.sum(idx * x) / (n * np.sum(x))) - (n + 1) / n)


def _topk_share(x: np.ndarray, k: int) -> float:
    x = np.asarray(x, dtype=float)
    total = x.sum()
    if total <= 0.0:
        return 0.0
    return float(np.sort(x)[::-1][:k].sum() / total)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    da = float(np.linalg.norm(a))
    db = float(np.linalg.norm(b))
    if da == 0.0 or db == 0.0:
        return 0.0
    return float(np.dot(a, b) / (da * db))


def _spearman_like(a: np.ndarray, b: np.ndarray) -> float:
    ar = pd.Series(a).rank().to_numpy()
    br = pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ar, br)[0, 1])


def _sensor_mass(df: pd.DataFrame, value_col: str = "importance_mean") -> pd.Series:
    return df.groupby("sensor_group")[value_col].sum().sort_values(ascending=False)


def _load_attr_tables(run_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    return (
        pd.read_csv(run_dir / "tables" / "attribution_summary.csv"),
        pd.read_csv(run_dir / "tables" / "attribution_by_joint.csv"),
    )


def _channel_summary(attr_df: pd.DataFrame) -> pd.DataFrame:
    return (
        attr_df.groupby(["channel", "sensor_group", "component"], as_index=False)["importance_mean"]
        .mean()
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )


def _joint_summary(attr_joint_df: pd.DataFrame) -> pd.DataFrame:
    return (
        attr_joint_df.groupby(["joint", "channel", "sensor_group", "component"], as_index=False)["importance"]
        .mean()
        .sort_values(["joint", "importance"], ascending=[True, False])
        .reset_index(drop=True)
    )


def _compute_time_and_occlusion(run_name: str, run_dir: Path, model_key: str) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame]:
    cfg = load_yaml_config(str(run_dir / "config_snapshot.yaml"))
    manifest_path = (PROJECT_ROOT / str(cfg["data"]["manifest_path"]).replace("./", "")).resolve()
    df = pd.read_csv(manifest_path)
    base_dir = os.path.abspath(os.path.join(manifest_path.parent, os.pardir))
    subject_column = cfg["cv"].get("subject_column", "subject_id")
    target_joints = list(cfg["data"]["target_joints"])
    folds = loso_splits(df, subject_column)
    ex_df = pd.read_csv(run_dir / "tables" / "example_windows_index.csv")
    fold_examples = {s: g for s, g in ex_df.groupby("subject_id")}

    fold_norm_cfg = cfg["data"].get("fold_normalization", {})
    fold_norm_enabled = bool(fold_norm_cfg.get("enabled", False))
    fold_norm_eps = float(fold_norm_cfg.get("eps", 1e-8))
    ig_cfg = cfg["explanation"]["integrated_gradients"]
    ig_steps = int(ig_cfg.get("steps", 16))
    ig_mode = str(ig_cfg.get("mode", "per_joint_scalar"))
    baseline_mode = str(ig_cfg.get("baseline", "zeros"))
    occlusion_segments = int(cfg["explanation"]["occlusion"].get("time_segments", 5))

    time_rows: List[Dict[str, Any]] = []
    occ_rows: List[Dict[str, Any]] = []
    device = get_device("cpu")

    for heldout_subject, train_df, test_df in folds:
        wanted_df = fold_examples.get(heldout_subject)
        if wanted_df is None:
            continue
        wanted = {Path(str(p)).name for p in wanted_df["window_file"].astype(str)}
        example_df = test_df[test_df["path"].astype(str).map(lambda p: Path(p).name).isin(wanted)].copy()
        X_sel, Y_sel, meta_sel, _ = preload_fold_tensors(example_df, base_dir, None)
        if X_sel.size == 0:
            continue

        X_tensor = torch.tensor(X_sel, device=device)
        Y_tensor = torch.tensor(Y_sel, device=device)

        imu_mean = imu_std = ang_mean = ang_std = None
        if fold_norm_enabled:
            X_train, Y_train, _, _ = preload_fold_tensors(train_df, base_dir, None)
            X_train_t = torch.tensor(X_train, device=device)
            Y_train_t = torch.tensor(Y_train, device=device)
            imu_mean, imu_std = _compute_zscore_stats(X_train_t, fold_norm_eps)
            ang_mean, ang_std = _compute_zscore_stats(Y_train_t, fold_norm_eps)
            X_tensor = _apply_zscore(X_tensor, imu_mean, imu_std)
            Y_tensor = _apply_zscore(Y_tensor, ang_mean, ang_std)

        n_channels = X_tensor.shape[2]
        n_joints = Y_tensor.shape[2]
        channel_names, sensor_names, components = _extract_channel_names(meta_sel, n_channels)

        if baseline_mode == "mean" and fold_norm_enabled and imu_mean is not None:
            baseline_mean = imu_mean.squeeze(0).squeeze(0)
        elif baseline_mode == "mean":
            baseline_mean = X_tensor.mean(dim=(0, 1))
        else:
            baseline_mean = None
        baseline = build_baseline(X_tensor, baseline_mode, mean=baseline_mean)

        model_cfg = cfg["baseline_model"] if model_key == "baseline" else cfg["distilled_model"]
        ckpt_cfg = cfg["checkpoints"]["baseline_student"] if model_key == "baseline" else cfg["checkpoints"]["distilled_student"]
        ckpt_path = resolve_ckpt_path(ckpt_cfg, heldout_subject)
        _verify_checkpoint_targets(ckpt_path, target_joints, bool(cfg["data"].get("allow_mismatched_checkpoint_targets", False)))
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
            attr = _compute_ig_for_joint(model, X_tensor, baseline, joint_idx, ig_mode, ig_steps, int(cfg["explanation"].get("batch_size", 8)))
            joint_attrs.append(attr)
        joint_stack = torch.stack(joint_attrs, dim=0)
        attr_all = joint_stack.abs().mean(dim=0)
        summary = summarize_attributions(attr_all)
        for tidx, val in enumerate(summary.time_importance):
            time_rows.append({"run_model": run_name, "fold": heldout_subject, "time_idx": tidx, "importance": float(val)})

        occ = occlusion_sensitivity(model, X_tensor, Y_tensor, baseline, time_segments=occlusion_segments)
        for seg_idx, val in enumerate(occ.time_delta):
            occ_rows.append({"run_model": run_name, "fold": heldout_subject, "segment": seg_idx, "delta_rmse": float(val)})

    time_df = pd.DataFrame(time_rows)
    occ_df = pd.DataFrame(occ_rows)
    if time_df.empty:
        return np.array([]), np.array([]), time_df, occ_df
    time_curve = time_df.groupby("time_idx")["importance"].mean().to_numpy()
    occ_curve = occ_df.groupby("segment")["delta_rmse"].mean().to_numpy() if not occ_df.empty else np.array([])
    return time_curve, occ_curve, time_df, occ_df


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare phase 8 baseline interpretability against retained KD runs")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--include-wide-baseline", action="store_true")
    parser.add_argument("--wide-baseline-run-dir", default=str(PROJECT_ROOT / "runs/2026-04-10/phase8_wide_baseline_263k"))
    args = parser.parse_args()

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    run_specs = dict(DEFAULT_RUN_SPECS)
    if args.include_wide_baseline:
        run_specs["wide_baseline"] = {
            "run_dir": Path(args.wide_baseline_run_dir).resolve(),
            "model_key": "baseline",
        }

    records = []
    joint_records = []
    temporal_curves = {}
    occlusion_curves = {}
    temporal_rows = []
    occlusion_rows = []

    baseline_channel_summary = None
    baseline_time_curve = None

    for run_name, spec in run_specs.items():
        run_dir = spec["run_dir"]
        attr_df, joint_df = _load_attr_tables(run_dir)
        ch = _channel_summary(attr_df)
        ch.to_csv(output_dir / f"{run_name}_channel_summary.csv", index=False)
        jh = _joint_summary(joint_df)
        jh.to_csv(output_dir / f"{run_name}_joint_summary.csv", index=False)

        channel_vals = ch["importance_mean"].to_numpy()
        sensor_mass = _sensor_mass(ch)
        pelvis_qz = ch.loc[ch["channel"] == "XSens_Pelvis_QZ", "importance_mean"].iloc[0]
        record = {
            "model": run_name,
            "top_sensor_group": sensor_mass.index[0],
            "top_channel": ch.iloc[0]["channel"],
            "pelvis_qz_importance": float(pelvis_qz),
            "top1_share": _topk_share(channel_vals, 1),
            "top3_share": _topk_share(channel_vals, 3),
            "top5_share": _topk_share(channel_vals, 5),
            "entropy": _entropy(_normalize(channel_vals)),
            "gini": _gini(channel_vals),
        }
        for seg_name, sensors in BODY_SEGMENT_MAP.items():
            record[f"mass_{seg_name}"] = float(sensor_mass[sensor_mass.index.isin(sensors)].sum() / sensor_mass.sum())
        records.append(record)

        for joint_name in sorted(jh["joint"].unique()):
            sub = jh[jh["joint"] == joint_name].copy()
            local_mass = float(sub[sub["sensor_group"].isin(LOCAL_SENSOR_MAP[joint_name])]["importance"].sum() / sub["importance"].sum())
            joint_records.append(
                {
                    "model": run_name,
                    "joint": joint_name,
                    "top_channel": sub.iloc[0]["channel"],
                    "top_sensor_group": sub.iloc[0]["sensor_group"],
                    "top3_share": _topk_share(sub["importance"].to_numpy(), 3),
                    "entropy": _entropy(_normalize(sub["importance"].to_numpy())),
                    "gini": _gini(sub["importance"].to_numpy()),
                    "local_mass": local_mass,
                }
            )

        time_curve, occ_curve, time_df, occ_df = _compute_time_and_occlusion(run_name, run_dir, spec["model_key"])
        temporal_curves[run_name] = time_curve
        occlusion_curves[run_name] = occ_curve
        if not time_df.empty:
            temporal_rows.append(time_df)
        if not occ_df.empty:
            occlusion_rows.append(occ_df)
        if run_name == "baseline":
            baseline_channel_summary = ch
            baseline_time_curve = time_curve

    summary_df = pd.DataFrame(records).sort_values("model")
    joint_summary_df = pd.DataFrame(joint_records).sort_values(["joint", "model"])
    summary_df.to_csv(output_dir / "global_comparison_summary.csv", index=False)
    joint_summary_df.to_csv(output_dir / "joint_comparison_summary.csv", index=False)

    temporal_comp_rows = []
    channel_comp_rows = []
    baseline_vals = baseline_channel_summary["importance_mean"].to_numpy()
    baseline_map = baseline_channel_summary.set_index("channel")["importance_mean"]
    for model, ch in [(m, _channel_summary(_load_attr_tables(run_specs[m]["run_dir"])[0])) for m in summary_df["model"] if m != "baseline"]:
        aligned = ch.set_index("channel")["importance_mean"].reindex(baseline_map.index).fillna(0.0).to_numpy()
        channel_comp_rows.append(
            {
                "model": model,
                "channel_cosine_vs_baseline": _cosine(baseline_vals, aligned),
                "channel_spearman_vs_baseline": _spearman_like(baseline_vals, aligned),
                "pelvis_qz_delta": float(ch.set_index("channel").loc["XSens_Pelvis_QZ", "importance_mean"] - baseline_map["XSens_Pelvis_QZ"]),
            }
        )
        temporal_comp_rows.append(
            {
                "model": model,
                "time_cosine_vs_baseline": _cosine(baseline_time_curve, temporal_curves[model]),
                "time_spearman_vs_baseline": _spearman_like(baseline_time_curve, temporal_curves[model]),
                "early_minus_mid": float(temporal_curves[model][:40].mean() - temporal_curves[model][40:160].mean()),
                "late_minus_mid": float(temporal_curves[model][160:].mean() - temporal_curves[model][40:160].mean()),
                "occlusion_peak_segment": int(np.argmax(occlusion_curves[model])),
                "occlusion_peak_delta": float(np.max(occlusion_curves[model])),
            }
        )
    temporal_base = {
        "model": "baseline",
        "time_cosine_vs_baseline": 1.0,
        "time_spearman_vs_baseline": 1.0,
        "early_minus_mid": float(baseline_time_curve[:40].mean() - baseline_time_curve[40:160].mean()),
        "late_minus_mid": float(baseline_time_curve[160:].mean() - baseline_time_curve[40:160].mean()),
        "occlusion_peak_segment": int(np.argmax(occlusion_curves["baseline"])),
        "occlusion_peak_delta": float(np.max(occlusion_curves["baseline"])),
    }
    temporal_comp_rows.insert(0, temporal_base)
    channel_comp_rows.insert(0, {"model": "baseline", "channel_cosine_vs_baseline": 1.0, "channel_spearman_vs_baseline": 1.0, "pelvis_qz_delta": 0.0})

    pd.DataFrame(channel_comp_rows).to_csv(output_dir / "channel_similarity_vs_baseline.csv", index=False)
    pd.DataFrame(temporal_comp_rows).to_csv(output_dir / "temporal_similarity_vs_baseline.csv", index=False)

    if temporal_rows:
        pd.concat(temporal_rows, ignore_index=True).to_csv(output_dir / "temporal_importance_curves.csv", index=False)
    if occlusion_rows:
        pd.concat(occlusion_rows, ignore_index=True).to_csv(output_dir / "temporal_occlusion_curves.csv", index=False)

    report = {
        "baseline_run": str(run_specs["baseline"]["run_dir"]),
        "comparison_runs": {k: str(v["run_dir"]) for k, v in run_specs.items() if k != "baseline"},
        "outputs": [
            "global_comparison_summary.csv",
            "joint_comparison_summary.csv",
            "channel_similarity_vs_baseline.csv",
            "temporal_similarity_vs_baseline.csv",
            "temporal_importance_curves.csv",
            "temporal_occlusion_curves.csv",
        ],
    }
    (output_dir / "comparison_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
