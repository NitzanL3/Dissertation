#!/usr/bin/env python3
"""Phase 3 scaffold: validate inputs and defer OpenSim augmentation."""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import time
import sys
from typing import Any, Dict, List

import pandas as pd

try:
    import yaml  # type: ignore
except Exception:  # pragma: no cover
    yaml = None

# Ensure local src/ is importable when running as a script.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, os.pardir))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from gaitkd.run_tracking import (
    build_run_context,
    resolve_repo_root,
    snapshot_config,
    update_results_summary,
    write_command,
    write_git_commit,
    write_metrics_json,
)


DEFAULT_CONFIG = "./configs/phase3.yaml"


def load_yaml_config(path: str) -> Dict[str, Any]:
    if yaml is None:
        raise RuntimeError("PyYAML is required to load Phase 3 config.")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def setup_logging(output_dir: str, level: str, run_dir: str | None = None) -> None:
    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(output_dir, "phase3.log")
    handlers = [logging.FileHandler(log_path, mode="w"), logging.StreamHandler()]
    if run_dir:
        handlers.append(logging.FileHandler(os.path.join(run_dir, "logs.txt"), mode="w"))
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=handlers,
    )


def validate_manifest(manifest_path: str) -> pd.DataFrame:
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"Phase 2 manifest not found: {manifest_path}")
    df = pd.read_csv(manifest_path)
    required = {"path", "subject_id", "trial_id", "label", "n_samples"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Manifest missing required columns: {sorted(missing)}")
    return df


def sample_paths_exist(df: pd.DataFrame, base_dir: str, n: int, seed: int) -> int:
    random.seed(seed)
    if df.empty:
        return 0
    sample = df.sample(n=min(n, len(df)), random_state=seed)
    ok = 0
    for _, row in sample.iterrows():
        rel = str(row["path"])
        full = os.path.join(base_dir, rel)
        if os.path.exists(full):
            ok += 1
    return ok


def write_summary_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def generate_report(
    output_dir: str,
    config: Dict[str, Any],
    summary: Dict[str, Any],
    sample_ok: int,
    sample_total: int,
) -> None:
    path = os.path.join(output_dir, "phase3_augmentation_report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Phase 3 Augmentation Report\n\n")
        f.write("## Config\n")
        f.write(f"- phase2_manifest: {config.get('phase2_manifest')}\n")
        f.write(f"- phase2_label_map: {config.get('phase2_label_map')}\n")
        f.write(f"- enabled: {config.get('enabled')}\n")
        f.write(f"- dry_run: {config.get('dry_run')}\n\n")

        f.write("## Input Validation\n")
        for key, value in summary.items():
            f.write(f"- {key}: {value}\n")
        f.write(f"- sample_paths_ok: {sample_ok}/{sample_total}\n\n")

        f.write("## Status\n")
        f.write("Phase 3 augmentation is deferred. This scaffold validates inputs only.\n\n")

        f.write("## Output Contract (Future Phase 3)\n")
        f.write("When implemented, Phase 3 will produce:\n")
        f.write("- synthetic windows: data/augmented/phase3/synthetic_windows/*.npz\n")
        f.write("- synthetic manifest: data/augmented/phase3/manifests/synthetic_manifest.csv\n")
        f.write("- merged manifest: data/augmented/phase3/manifests/merged_manifest.csv\n")
        f.write("- metadata fields per synthetic window:\n")
        f.write("  - source_subject_id\n")
        f.write("  - perturbation_type (rom/timing/asymmetry)\n")
        f.write("  - perturbation_params (JSON string)\n")
        f.write("  - seed\n")
        f.write("  - opensim_model_id\n")
        f.write("  - simulation_version\n")
        f.write("- QC figures (planned):\n")
        f.write("  - kinematics before/after perturbation\n")
        f.write("  - simulated IMU before/after perturbation\n")
        f.write("  - distribution shifts (angles/IMU stats)\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 3 OpenSim augmentation scaffold")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--run-root", default="runs")
    parser.add_argument("--run-name", default=None)
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    run_ctx = build_run_context(__file__, args.run_root, args.run_name)
    run_dir = run_ctx["run_dir"]
    output_dir = config.get("output_dir", "./reports/phase3")
    augmented_dir = config.get("augmented_dir", "./data/augmented/phase3")

    os.makedirs(os.path.join(output_dir, "figures"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "plots"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "tables"), exist_ok=True)
    os.makedirs(os.path.join(augmented_dir, "synthetic_windows"), exist_ok=True)
    os.makedirs(os.path.join(augmented_dir, "manifests"), exist_ok=True)

    setup_logging(output_dir, config.get("logging_level", "INFO"), run_dir=run_dir)
    snapshot_config(args.config, config, run_dir)
    write_command(run_dir, sys.argv)
    write_git_commit(run_dir, resolve_repo_root(SCRIPT_DIR))

    manifest_path = config.get("phase2_manifest")
    label_map_path = config.get("phase2_label_map")
    processed_dir = config.get("phase2_processed_dir")
    if not manifest_path or not label_map_path or not processed_dir:
        logging.error("Missing phase2 paths in config")
        return 1

    df = validate_manifest(manifest_path)

    if not os.path.exists(label_map_path):
        raise FileNotFoundError(f"Label map not found: {label_map_path}")
    with open(label_map_path, "r", encoding="utf-8") as f:
        label_map = json.load(f)

    summary = {
        "total_windows": len(df),
        "subjects": df["subject_id"].nunique(),
        "labels": len(label_map),
    }

    sample_total = min(10, len(df))
    sample_ok = sample_paths_exist(df, processed_dir, sample_total, int(config.get("random_seed", 42)))

    summary_rows = [
        {
            "total_windows": summary["total_windows"],
            "subjects": summary["subjects"],
            "labels": summary["labels"],
            "sample_paths_ok": sample_ok,
            "sample_paths_total": sample_total,
        }
    ]
    write_summary_csv(os.path.join(output_dir, "phase3_input_summary.csv"), summary_rows)
    write_summary_csv(os.path.join(run_dir, "tables", "phase3_input_summary.csv"), summary_rows)

    generate_report(output_dir, config, summary, sample_ok, sample_total)

    metrics_payload = {
        "phase": "phase3_scaffold",
        "total_windows": summary["total_windows"],
        "subjects": summary["subjects"],
        "labels": summary["labels"],
        "sample_paths_ok": sample_ok,
        "sample_paths_total": sample_total,
        "run_dir": run_dir,
    }
    write_metrics_json(run_dir, metrics_payload)
    latest_summary = {
        "phase": "phase3_scaffold",
        "run_dir": run_dir,
        "total_windows": str(summary["total_windows"]),
        "subjects": str(summary["subjects"]),
        "labels": str(summary["labels"]),
    }
    history_entry = f"- {time.strftime('%Y-%m-%d %H:%M:%S')} phase3_scaffold run_dir={run_dir} total_windows={summary['total_windows']}"
    docs_dir = os.path.join(PROJECT_ROOT, "docs")
    update_results_summary(docs_dir, latest_summary, history_entry=history_entry)

    if not config.get("enabled", False) or config.get("dry_run", True):
        logging.info("Phase 3 augmentation deferred (enabled=false or dry_run=true).")
        return 0

    raise NotImplementedError("OpenSim augmentation not implemented yet; this is a placeholder scaffold.")


if __name__ == "__main__":
    raise SystemExit(main())
