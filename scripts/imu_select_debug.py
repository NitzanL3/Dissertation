#!/usr/bin/env python3
"""Debug IMU column selection for a single IMU CSV."""
from __future__ import annotations

import argparse
import logging
import os
import sys
from typing import Any, Dict

# Ensure local src/ is importable when running as a script.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, os.pardir))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

try:
    import yaml  # type: ignore
except Exception:  # pragma: no cover
    yaml = None

from gaitkd.io import load_table, select_imu_columns


def load_yaml_config(path: str) -> Dict[str, Any]:
    if yaml is not None:
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    raise RuntimeError("PyYAML not installed and no fallback parser for IMU debug")


def main() -> int:
    parser = argparse.ArgumentParser(description="Debug IMU channel selection")
    parser.add_argument("--config", default=os.path.join(PROJECT_ROOT, "configs", "phase2.yaml"))
    parser.add_argument("--imu-path", required=True)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    if not os.path.exists(args.imu_path):
        logging.error("IMU path not found: %s", args.imu_path)
        return 1

    config = load_yaml_config(args.config)
    imu_df = load_table(args.imu_path)
    if imu_df is None:
        logging.error("Failed to parse IMU file: %s", args.imu_path)
        return 1

    imu_cols, _ = select_imu_columns(
        imu_df,
        modalities=config.get("imu_modalities", ["acc", "gyro", "quat"]),
        select_mode=str(config.get("imu_select_mode", "auto")),
        column_patterns=config.get("imu_column_patterns", {}),
        explicit_columns=config.get("imu_channels", {}),
    )
    logging.info("Selected IMU columns (%d): %s", len(imu_cols), imu_cols)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
