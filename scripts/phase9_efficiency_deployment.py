#!/usr/bin/env python3
"""Phase 9: Efficiency and deployment analysis (evaluation only)."""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import time
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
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

from gaitkd.efficiency import (
    benchmark_latency,
    checkpoint_file_size,
    compute_ms_per_second_data,
    count_parameters,
    deterministic_window_subset,
    estimate_model_size,
    hardware_info,
    infer_window_and_stride,
    load_window_arrays,
    load_yaml_if_exists,
    parse_joint_names,
    summarize_latency,
)
from gaitkd.models.student import StudentModel, TCNConfig as StudentTCNConfig, BiLSTMConfig as StudentBiLSTMConfig
from gaitkd.models.teacher import TeacherModel, TCNConfig as TeacherTCNConfig, BiLSTMConfig as TeacherBiLSTMConfig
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


DEFAULT_CONFIG = "./configs/phase9_efficiency_deployment.yaml"


def load_yaml_config(path: str) -> Dict[str, Any]:
    if yaml is None:
        raise RuntimeError("PyYAML is required to load Phase 9 config.")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def setup_logging(output_dir: str, run_dir: str | None = None) -> None:
    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(output_dir, "phase9.log")
    handlers = [logging.FileHandler(log_path, mode="w"), logging.StreamHandler()]
    if run_dir:
        handlers.append(logging.FileHandler(os.path.join(run_dir, "logs.txt"), mode="w"))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=handlers,
    )


def resolve_ckpt_path(cfg: Dict[str, Any], heldout_subject: str) -> str:
    if "path" in cfg and cfg["path"]:
        return str(cfg["path"])
    if "path_template" in cfg:
        return str(cfg["path_template"]).format(
            heldout_subject=heldout_subject,
            run_name=cfg.get("run_name", ""),
        )
    root = cfg.get("root")
    fname = cfg.get("filename", "best.pt")
    if root:
        return os.path.join(str(root), heldout_subject, str(fname))
    raise ValueError("Checkpoint config must define path, path_template, or root.")


def _load_target_joints(manifest_df: pd.DataFrame, config: Dict[str, Any]) -> List[str]:
    cfg_targets = list(config.get("data", {}).get("target_joints", []) or [])
    if cfg_targets:
        return cfg_targets
    if "joint_names" not in manifest_df.columns:
        raise ValueError("target_joints missing in config and manifest has no joint_names column.")
    return parse_joint_names(manifest_df["joint_names"].dropna().tolist())


def _build_models(n_channels: int, n_joints: int, cfg: Dict[str, Any]) -> Dict[str, torch.nn.Module]:
    teacher_cfg = cfg["models"]["teacher"]
    baseline_cfg = cfg["models"]["baseline_student"]
    kd_cfg = cfg["models"]["kd_student"]
    models: Dict[str, torch.nn.Module] = {
        "teacher": TeacherModel(
            n_joints=n_joints,
            tcn_cfg=TeacherTCNConfig(**teacher_cfg["tcn"]),
            lstm_cfg=TeacherBiLSTMConfig(**teacher_cfg["bilstm"]),
            use_cls=bool(teacher_cfg.get("heads", {}).get("classification", False)),
        ),
        "baseline_student": StudentModel(
            n_channels=n_channels,
            n_joints=n_joints,
            tcn_cfg=StudentTCNConfig(**baseline_cfg["tcn"]),
            lstm_cfg=StudentBiLSTMConfig(**baseline_cfg["bilstm"]),
            use_cls=bool(baseline_cfg.get("heads", {}).get("classification", False)),
        ),
        "kd_student": StudentModel(
            n_channels=n_channels,
            n_joints=n_joints,
            tcn_cfg=StudentTCNConfig(**kd_cfg["tcn"]),
            lstm_cfg=StudentBiLSTMConfig(**kd_cfg["bilstm"]),
            use_cls=bool(kd_cfg.get("heads", {}).get("classification", False)),
        ),
    }
    return models


def _load_state(model: torch.nn.Module, ckpt_path: str) -> None:
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    model.eval()


def _plot_latency_distribution(raw_df: pd.DataFrame, out_path: str) -> bool:
    if raw_df.empty:
        return False
    df = raw_df.copy()
    df["ms_per_window"] = df["elapsed_ms"] / df["windows_processed"]
    labels = []
    groups = []
    for keys, g in df.groupby(["model_name", "device", "batch_size"], dropna=False):
        model_name, device, batch_size = keys
        labels.append(f"{model_name}\n{device}\nbs={int(batch_size)}")
        groups.append(g["ms_per_window"].to_numpy())
    if not groups:
        return False
    plt.figure(figsize=(12, 5))
    plt.boxplot(groups, tick_labels=labels, showfliers=False)
    plt.ylabel("Latency (ms per window)")
    plt.title("Phase 9 Latency Distribution")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()
    return True


def _compute_required_inferences_per_sec(sample_rate_hz: float, stride_samples: int | None, window_length: int | None) -> Tuple[float, str]:
    if stride_samples is not None and stride_samples > 0:
        return float(sample_rate_hz / float(stride_samples)), "inferred_stride"
    if window_length is not None and window_length > 0:
        return float(sample_rate_hz / float(window_length)), "assumed_non_overlap"
    return 0.0, "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 9 efficiency and deployment analysis")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--run-root", default="runs")
    parser.add_argument("--run-name", default=None)
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    run_ctx = build_run_context(__file__, args.run_root, args.run_name)
    run_dir = run_ctx["run_dir"]
    run_name = run_ctx["run_name"]
    os.makedirs(os.path.join(run_dir, "tables"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "plots"), exist_ok=True)
    os.makedirs(config["outputs"]["output_dir"], exist_ok=True)
    os.makedirs(config["outputs"]["results_dir"], exist_ok=True)

    setup_logging(config["outputs"]["output_dir"], run_dir=run_dir)
    logging.info("Phase 9 efficiency run_dir=%s", run_dir)

    snapshot_config(args.config, config, run_dir)
    write_command(run_dir, sys.argv)
    write_git_commit(run_dir, resolve_repo_root(SCRIPT_DIR))

    seed = int(config.get("cv", {}).get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    manifest_path = config["data"]["manifest_path"]
    manifest_df = pd.read_csv(manifest_path)
    if manifest_df.empty:
        raise ValueError("Manifest is empty.")
    if "path" not in manifest_df.columns:
        raise ValueError("Manifest missing required column: path")

    subject_col = str(config.get("cv", {}).get("subject_column", "subject_id"))
    if subject_col in manifest_df.columns:
        manifest_df = manifest_df.dropna(subset=["path", subject_col]).reset_index(drop=True)
    else:
        manifest_df = manifest_df.dropna(subset=["path"]).reset_index(drop=True)
    if manifest_df.empty:
        raise ValueError("Manifest has no usable rows after filtering.")

    target_joints = _load_target_joints(manifest_df, config)
    base_dir = os.path.abspath(os.path.join(os.path.dirname(manifest_path), os.pardir))
    n_windows = int(config["benchmarking"]["n_windows"])
    subset_df = deterministic_window_subset(manifest_df, n_windows=n_windows)
    loaded = load_window_arrays(subset_df, base_dir=base_dir)
    imu_np = loaded["imu"]
    ang_np = loaded["angles"]
    bench_rows = pd.DataFrame(loaded["rows"])
    if bench_rows.empty:
        raise ValueError("No benchmark windows loaded.")

    n_channels = int(imu_np.shape[-1])
    n_joints = int(ang_np.shape[-1])
    t_len = int(imu_np.shape[1])
    if n_joints != len(target_joints):
        raise ValueError(f"Target joint count mismatch: manifest={n_joints}, target_joints={len(target_joints)}")

    representative_subject = str(config["cv"]["representative_heldout_subject"])
    unique_subjects = sorted(manifest_df[subject_col].dropna().astype(str).unique().tolist()) if subject_col in manifest_df.columns else [representative_subject]
    avg_over_folds = bool(config["cv"].get("average_over_folds", False))
    footprint_subjects = unique_subjects if avg_over_folds else [representative_subject]

    models = _build_models(n_channels=n_channels, n_joints=n_joints, cfg=config)

    ckpt_cfg = config["checkpoints"]
    ckpt_paths: Dict[str, str] = {
        "teacher": resolve_ckpt_path(ckpt_cfg["teacher"], representative_subject),
        "baseline_student": resolve_ckpt_path(ckpt_cfg["baseline_student"], representative_subject),
        "kd_student": resolve_ckpt_path(ckpt_cfg["kd_student"], representative_subject),
    }

    for model_name, model in models.items():
        _load_state(model, ckpt_paths[model_name])

    # Footprint metrics (single representative or average over folds).
    footprint_rows: List[Dict[str, Any]] = []
    for model_name, model in models.items():
        per_fold_records = []
        for subj in footprint_subjects:
            ckpt_path = resolve_ckpt_path(ckpt_cfg[model_name], subj)
            if not os.path.exists(ckpt_path):
                continue
            total, trainable = count_parameters(model)
            size_est = estimate_model_size(total)
            size_disk = checkpoint_file_size(ckpt_path)
            rec = {
                "heldout_subject": subj,
                "checkpoint_path": ckpt_path,
                "total_params": total,
                "trainable_params": trainable,
            }
            rec.update(size_est)
            rec.update(size_disk)
            per_fold_records.append(rec)

        if not per_fold_records:
            raise FileNotFoundError(f"No checkpoints found for model '{model_name}' on subjects={footprint_subjects}")

        fp_df = pd.DataFrame(per_fold_records)
        row: Dict[str, Any] = {
            "model_name": model_name,
            "modality": "angles->angles (context model)" if model_name == "teacher" else "imu->angles",
            "checkpoint_path_used_for_latency": ckpt_paths[model_name],
            "footprint_averaged_over_folds": avg_over_folds,
            "n_folds_footprint": int(len(fp_df)),
            "total_params": float(fp_df["total_params"].mean()),
            "trainable_params": float(fp_df["trainable_params"].mean()),
            "size_fp32_bytes": float(fp_df["size_fp32_bytes"].mean()),
            "size_fp32_mb": float(fp_df["size_fp32_mb"].mean()),
            "size_int8_bytes": float(fp_df["size_int8_bytes"].mean()),
            "size_int8_mb": float(fp_df["size_int8_mb"].mean()),
            "checkpoint_size_bytes": float(fp_df["checkpoint_size_bytes"].dropna().mean()) if fp_df["checkpoint_size_bytes"].notna().any() else np.nan,
            "checkpoint_size_mb": float(fp_df["checkpoint_size_mb"].dropna().mean()) if fp_df["checkpoint_size_mb"].notna().any() else np.nan,
        }
        footprint_rows.append(row)
    footprint_df = pd.DataFrame(footprint_rows)

    # Latency benchmark.
    imu_pool = torch.from_numpy(imu_np.astype(np.float32))
    ang_pool = torch.from_numpy(ang_np.astype(np.float32))
    warmup_iters = int(config["benchmarking"]["warmup_iters"])
    timed_iters = int(config["benchmarking"]["timed_iters"])
    batch_sizes = [int(v) for v in config["benchmarking"]["batch_sizes"]]
    use_amp_cfg = bool(config["benchmarking"].get("use_amp", False))
    device_cfg = config["benchmarking"]["devices"]
    devices: List[torch.device] = []
    if bool(device_cfg.get("cpu", True)):
        devices.append(torch.device("cpu"))
    if bool(device_cfg.get("cuda", False)) and torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    raw_rows: List[Dict[str, Any]] = []
    model_inputs = {
        "teacher": ang_pool,
        "baseline_student": imu_pool,
        "kd_student": imu_pool,
    }
    for model_name, model in models.items():
        pool = model_inputs[model_name]
        for device in devices:
            model = model.to(device)
            for bs in batch_sizes:
                amp_enabled = bool(use_amp_cfg and device.type == "cuda")
                iter_rows = benchmark_latency(
                    model=model,
                    input_pool=pool,
                    device=device,
                    batch_size=bs,
                    warmup_iters=warmup_iters,
                    timed_iters=timed_iters,
                    use_amp=amp_enabled,
                )
                for row in iter_rows:
                    raw_rows.append(
                        {
                            "model_name": model_name,
                            "device": device.type,
                            "batch_size": int(bs),
                            "iter_idx": int(row["iter_idx"]),
                            "elapsed_ms": float(row["elapsed_ms"]),
                            "windows_processed": int(row["windows_processed"]),
                            "use_amp": bool(amp_enabled),
                        }
                    )
            model = model.to("cpu")

    latency_raw_df = pd.DataFrame(raw_rows)
    if latency_raw_df.empty:
        raise RuntimeError("No latency rows were generated.")
    latency_summary_df = summarize_latency(latency_raw_df)

    # Window/stride metadata and deployment metrics.
    phase2_cfg = load_yaml_if_exists(config.get("data", {}).get("phase2_config_path"))
    ws = infer_window_and_stride(
        manifest_df=manifest_df,
        phase2_cfg=phase2_cfg,
        default_sample_rate_hz=float(config["data"].get("sample_rate_hz", 100.0)),
    )
    sample_rate_hz = float(ws["sample_rate_hz"])
    window_length_samples = ws["window_length_samples"] if ws["window_length_samples"] is not None else t_len
    stride_samples = ws["stride_samples"]
    non_overlap_stride = int(window_length_samples) if window_length_samples else None
    inferred_overlap_50_stride = int(window_length_samples // 2) if window_length_samples else None

    if stride_samples is None and non_overlap_stride is not None:
        stride_samples = non_overlap_stride

    merged = latency_summary_df.merge(footprint_df, on="model_name", how="left")
    merged["sample_rate_hz"] = sample_rate_hz
    merged["window_length_samples"] = window_length_samples
    merged["window_length_seconds"] = float(window_length_samples / sample_rate_hz) if window_length_samples else np.nan
    merged["stride_samples"] = stride_samples if stride_samples is not None else np.nan
    merged["stride_source"] = ws["stride_source"]
    merged["stride_assumption"] = ws["stride_assumption"] if ws["stride_assumption"] else ""
    merged["ms_per_second_data_stride"] = np.nan
    merged["ms_per_second_data_non_overlap"] = np.nan
    merged["ms_per_second_data_worstcase_50pct_overlap"] = np.nan

    for idx, row in merged.iterrows():
        if str(row["model_name"]) == "teacher":
            continue
        med_ms = float(row["median_ms_per_window"])
        if stride_samples is not None and stride_samples > 0:
            merged.loc[idx, "ms_per_second_data_stride"] = compute_ms_per_second_data(med_ms, sample_rate_hz, int(stride_samples))
        if non_overlap_stride is not None and non_overlap_stride > 0:
            merged.loc[idx, "ms_per_second_data_non_overlap"] = compute_ms_per_second_data(med_ms, sample_rate_hz, int(non_overlap_stride))
        if inferred_overlap_50_stride is not None and inferred_overlap_50_stride > 0:
            merged.loc[idx, "ms_per_second_data_worstcase_50pct_overlap"] = compute_ms_per_second_data(med_ms, sample_rate_hz, int(inferred_overlap_50_stride))

    # Save tables.
    eff_table_path = os.path.join(run_dir, "tables", "efficiency_summary.csv")
    raw_table_path = os.path.join(run_dir, "tables", "latency_raw.csv")
    merged.to_csv(eff_table_path, index=False)
    latency_raw_df.to_csv(raw_table_path, index=False)

    # Optional plot.
    latency_plot_rel = "plots/latency_distribution.png"
    latency_plot_abs = os.path.join(run_dir, latency_plot_rel)
    made_plot = False
    if bool(config.get("plots", {}).get("make_latency_plot", True)):
        made_plot = _plot_latency_distribution(latency_raw_df, latency_plot_abs)

    # Deployment feasibility paragraph (based on KD student CPU batch_size=1 when available).
    kd_row = merged[
        (merged["model_name"] == "kd_student")
        & (merged["device"] == "cpu")
        & (merged["batch_size"] == 1)
    ]
    if kd_row.empty:
        kd_row = merged[(merged["model_name"] == "kd_student") & (merged["device"] == "cpu")]
    kd_row = kd_row.head(1)

    if not kd_row.empty:
        kd = kd_row.iloc[0]
        req_inf_per_sec, req_source = _compute_required_inferences_per_sec(sample_rate_hz, int(stride_samples) if stride_samples else None, int(window_length_samples) if window_length_samples else None)
        achieved_inf_per_sec = float(kd["throughput_windows_per_sec"])
        feasible = achieved_inf_per_sec >= req_inf_per_sec if req_inf_per_sec > 0 else False
        ms_per_sec_data = kd["ms_per_second_data_stride"]
        if pd.isna(ms_per_sec_data):
            ms_per_sec_data = kd["ms_per_second_data_non_overlap"]
        feasibility_sentence = (
            "indicating feasible real-time deployment on CPU."
            if feasible
            else "indicating CPU real-time deployment is currently not met."
        )
        mitigation = ""
        if not feasible:
            mitigation = " Mitigations: reduce overlap (larger stride), use quantization, or further shrink the student."
        deployment_paragraph = (
            f"At {sample_rate_hz:.0f} Hz, with window length T={int(window_length_samples)} and stride "
            f"S={int(stride_samples) if stride_samples else int(window_length_samples)}, the pipeline requires "
            f"{req_inf_per_sec:.2f} inferences/sec ({req_source}). On CPU, the compact KD student achieves "
            f"{achieved_inf_per_sec:.2f} inferences/sec (median), corresponding to {float(ms_per_sec_data):.2f} ms "
            f"of inference per second of data, {feasibility_sentence}{mitigation}"
        )
    else:
        deployment_paragraph = (
            "KD student CPU latency row (batch_size=1) was not produced, so deployment feasibility could not be "
            "computed from the required real-time profile."
        )

    # Report.
    report_path = os.path.join(run_dir, "phase9_report.md")
    hw = hardware_info()
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Phase 9 Efficiency & Deployment Report\n\n")
        f.write("## Scope\n")
        f.write("- Analysis-only (no training).\n")
        f.write("- Models: teacher (angles->angles), baseline student (imu->angles), compact KD student (imu->angles).\n")
        f.write("- Note: teacher latency is not directly comparable for IMU deployment.\n\n")
        f.write("## Reproducibility\n")
        f.write(f"- manifest_path: {manifest_path}\n")
        f.write(f"- deterministic_window_selection_n: {n_windows}\n")
        f.write(f"- windows_loaded: {loaded['n_kept']} (skipped={loaded['n_skipped']})\n")
        f.write(f"- benchmark_batch_sizes: {batch_sizes}\n")
        f.write(f"- warmup_iters: {warmup_iters}\n")
        f.write(f"- timed_iters: {timed_iters}\n")
        f.write(f"- representative_heldout_subject: {representative_subject}\n")
        f.write(f"- footprint_average_over_folds: {avg_over_folds}\n")
        f.write(f"- checkpoint_paths: {json.dumps(ckpt_paths, ensure_ascii=True)}\n")
        f.write(
            f"- benchmark_input_shapes: "
            f"imu={tuple(int(v) for v in imu_np.shape)} angles={tuple(int(v) for v in ang_np.shape)}\n"
        )
        f.write(
            f"- inferred_window_stride: T={window_length_samples}, S={stride_samples}, "
            f"sample_rate_hz={sample_rate_hz}, source={ws['stride_source']}\n"
        )
        if ws["stride_assumption"]:
            f.write(f"- stride_assumption: {ws['stride_assumption']}\n")
        f.write("\n")
        f.write("## Hardware\n")
        for k, v in hw.items():
            f.write(f"- {k}: {v}\n")
        f.write("\n")
        f.write("## Outputs\n")
        f.write(f"- tables/efficiency_summary.csv: {eff_table_path}\n")
        f.write(f"- tables/latency_raw.csv: {raw_table_path}\n")
        if made_plot:
            f.write(f"- plots/latency_distribution.png: {latency_plot_abs}\n")
        f.write("\n")
        f.write("## Deployment Feasibility\n")
        f.write(deployment_paragraph + "\n")

    # Run metrics and docs updates.
    mean_kd_cpu_ms = None
    tmp = merged[(merged["model_name"] == "kd_student") & (merged["device"] == "cpu")]
    if not tmp.empty:
        mean_kd_cpu_ms = float(tmp["median_ms_per_window"].mean())

    metrics_payload = {
        "phase": "phase9_efficiency_deployment",
        "run_dir": run_dir,
        "run_name": run_name,
        "report_path": report_path,
        "efficiency_summary_csv": eff_table_path,
        "latency_raw_csv": raw_table_path,
        "latency_plot": latency_plot_abs if made_plot else None,
        "mean_kd_cpu_median_ms_per_window": mean_kd_cpu_ms,
        "sample_rate_hz": sample_rate_hz,
        "window_length_samples": window_length_samples,
        "stride_samples": stride_samples,
    }
    write_metrics_json(run_dir, metrics_payload)

    latest_summary = {
        "phase": "phase9_efficiency_deployment",
        "run_dir": run_dir,
        "kd_cpu_median_ms_per_window": f"{mean_kd_cpu_ms:.4f}" if mean_kd_cpu_ms is not None else "n/a",
    }
    history_entry = (
        f"- {time.strftime('%Y-%m-%d %H:%M:%S')} phase9_efficiency_deployment "
        f"run_dir={run_dir} kd_cpu_median_ms_per_window="
        f"{f'{mean_kd_cpu_ms:.4f}' if mean_kd_cpu_ms is not None else 'n/a'}"
    )
    docs_dir = os.path.join(PROJECT_ROOT, "docs")
    update_results_summary(docs_dir, latest_summary, history_entry=history_entry)

    figure_entries = []
    if made_plot:
        figure_entries.append(
            {
                "path": os.path.join(run_dir, latency_plot_rel),
                "caption": "Phase 9 latency distribution (ms per window) by model/device/batch size.",
            }
        )
    if figure_entries:
        update_figure_catalog(docs_dir, figure_entries)

    logging.info("Phase 9 complete. Report: %s", report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
