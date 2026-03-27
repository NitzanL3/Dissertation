"""Placeholder OpenSim augmentation API (Phase 3)."""
from __future__ import annotations

from typing import Any, Dict, List


def plan_perturbations(config: dict) -> list[dict]:
    """Return a list of perturbation configs derived from the Phase 3 config."""
    raise NotImplementedError("OpenSim augmentation not implemented yet; placeholder API only.")


def simulate_imu_from_kinematics(*args: Any, **kwargs: Any) -> Any:
    """Simulate IMU signals from kinematics; returns simulated IMU data."""
    raise NotImplementedError("OpenSim augmentation not implemented yet; placeholder API only.")


def generate_synthetic_samples(*args: Any, **kwargs: Any) -> Any:
    """Generate synthetic samples based on perturbations and OpenSim outputs."""
    raise NotImplementedError("OpenSim augmentation not implemented yet; placeholder API only.")


def merge_manifests(real_manifest_path: str, synthetic_manifest_path: str, out_path: str) -> None:
    """Merge real and synthetic manifests into a single CSV file."""
    raise NotImplementedError("OpenSim augmentation not implemented yet; placeholder API only.")
