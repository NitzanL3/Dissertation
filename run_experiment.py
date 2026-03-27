#!/usr/bin/env python3
"""Entrypoint for running phase scripts with consistent run tracking."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys


SCRIPT_MAP = {
    "phase1": "scripts/phase1_dataset_audit.py",
    "phase2": "scripts/phase2_preprocess.py",
    "phase3": "scripts/phase3_opensim_augment.py",
    "phase4": "scripts/phase4_train_teacher.py",
    "phase5": "scripts/phase5_train_student_baseline.py",
    "phase6": "scripts/phase6_train_student_distilled.py",
    "phase7": "scripts/phase7_evaluate_robustness.py",
    "phase8": "scripts/phase8_interpretability.py",
    "phase9": "scripts/phase9_efficiency_deployment.py",
}


def infer_phase_from_config(config_path: str) -> str | None:
    base = os.path.basename(config_path).lower()
    for key in SCRIPT_MAP:
        if key in base:
            return key
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a GAITKD experiment with run tracking.")
    parser.add_argument("--config", required=True, help="Path to YAML/JSON config file.")
    parser.add_argument("--phase", default=None, help="Phase key (phase1..phase9).")
    parser.add_argument("--script", default=None, help="Override script path.")
    parser.add_argument("--run-root", default="runs", help="Root directory for run outputs.")
    parser.add_argument("--run-name", default=None, help="Run name (optional).")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and evaluate existing checkpoints.")
    args = parser.parse_args()

    script_path = args.script
    if not script_path:
        phase = args.phase or infer_phase_from_config(args.config)
        if not phase:
            print("Could not infer phase from config; specify --phase or --script.")
            return 2
        script_path = SCRIPT_MAP.get(phase)
        if not script_path:
            print(f"Unknown phase: {phase}")
            return 2

    cmd = [
        sys.executable,
        script_path,
        "--config",
        args.config,
        "--run-root",
        args.run_root,
    ]
    if args.run_name:
        cmd.extend(["--run-name", args.run_name])
    if args.eval_only:
        cmd.append("--eval-only")

    print("Running:", " ".join(cmd))
    result = subprocess.run(cmd, check=False)
    return int(result.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
