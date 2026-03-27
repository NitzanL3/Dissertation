"""Attribution and interpretability utilities for IMU->angles models."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple
import json

import numpy as np
import torch


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _extract_regression_output(model_output: object) -> torch.Tensor:
    if isinstance(model_output, (tuple, list)):
        return model_output[0]
    if isinstance(model_output, torch.Tensor):
        return model_output
    raise TypeError(f"Unsupported model output type: {type(model_output)}")


@dataclass
class AttributionSummary:
    channel_importance: np.ndarray
    channel_importance_std: np.ndarray
    time_importance: np.ndarray
    heatmap: np.ndarray


@dataclass
class OcclusionResult:
    baseline_rmse: float
    baseline_rmse_per_joint: np.ndarray
    channel_delta: np.ndarray
    channel_delta_per_joint: np.ndarray
    time_delta: np.ndarray
    time_delta_per_joint: np.ndarray


def build_baseline(
    inputs: torch.Tensor,
    mode: str,
    mean: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if mode == "zeros":
        return torch.zeros_like(inputs)
    if mode == "mean":
        if mean is None:
            mean = inputs.mean(dim=(0, 1), keepdim=True)
        if mean.dim() == 1:
            mean = mean.view(1, 1, -1)
        return mean.expand_as(inputs)
    raise ValueError(f"Unknown baseline mode: {mode}")


def integrated_gradients(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    baseline: torch.Tensor,
    target_joint: int,
    target_mode: str = "per_joint_scalar",
    steps: int = 16,
) -> torch.Tensor:
    """Compute Integrated Gradients attributions for a target joint.

    Returns attribution tensor with same shape as inputs (B, T, C).
    """
    if steps < 1:
        raise ValueError("steps must be >= 1")
    model.eval()
    inputs = inputs.clone().detach()
    baseline = baseline.clone().detach()
    delta = inputs - baseline

    grads_sum = torch.zeros_like(inputs)
    alphas = torch.linspace(0.0, 1.0, steps, device=inputs.device)

    for alpha in alphas:
        x = baseline + alpha * delta
        x.requires_grad_(True)
        model.zero_grad(set_to_none=True)
        y = _extract_regression_output(model(x))
        if target_mode == "per_joint_scalar":
            scalar = y[:, :, target_joint].mean(dim=1)
        elif target_mode == "per_joint_time":
            scalar = y[:, :, target_joint].sum(dim=1)
        else:
            raise ValueError(f"Unknown target_mode: {target_mode}")
        loss = scalar.sum()
        grad = torch.autograd.grad(loss, x, retain_graph=False, create_graph=False)[0]
        grads_sum += grad.detach()

    avg_grads = grads_sum / float(steps)
    attr = delta * avg_grads
    return attr.detach()


def summarize_attributions(attributions: torch.Tensor) -> AttributionSummary:
    """Summarize attributions into channel/time/heatmap statistics.

    attributions: (B, T, C)
    """
    attr_abs = attributions.abs()
    channel_per_example = attr_abs.mean(dim=1)  # (B, C)
    channel_mean = channel_per_example.mean(dim=0).cpu().numpy()
    channel_std = channel_per_example.std(dim=0).cpu().numpy()

    time_importance = attr_abs.mean(dim=2).mean(dim=0).cpu().numpy()  # (T,)
    heatmap = attr_abs.mean(dim=0).cpu().numpy()  # (T, C)
    return AttributionSummary(
        channel_importance=channel_mean,
        channel_importance_std=channel_std,
        time_importance=time_importance,
        heatmap=heatmap,
    )


def occlusion_sensitivity(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    baseline: torch.Tensor,
    time_segments: int = 5,
) -> OcclusionResult:
    """Compute occlusion sensitivity for channels and time segments.

    Returns delta RMSE values relative to baseline performance.
    """
    model.eval()
    with torch.no_grad():
        base_pred = _extract_regression_output(model(inputs))
    base_pred_np = base_pred.cpu().numpy()
    targets_np = targets.cpu().numpy()
    baseline_rmse = float(np.sqrt(np.mean((targets_np - base_pred_np) ** 2)))
    baseline_rmse_per_joint = np.sqrt(np.mean((targets_np - base_pred_np) ** 2, axis=(0, 1)))

    b, t, c = inputs.shape
    _, _, j = targets.shape

    channel_delta = np.zeros((c,), dtype=np.float32)
    channel_delta_per_joint = np.zeros((j, c), dtype=np.float32)

    for ch in range(c):
        masked = inputs.clone()
        masked[:, :, ch] = baseline[:, :, ch]
        with torch.no_grad():
            pred = _extract_regression_output(model(masked))
        pred_np = pred.cpu().numpy()
        rmse_val = float(np.sqrt(np.mean((targets_np - pred_np) ** 2)))
        channel_delta[ch] = rmse_val - baseline_rmse
        per_joint = np.sqrt(np.mean((targets_np - pred_np) ** 2, axis=(0, 1)))
        channel_delta_per_joint[:, ch] = per_joint - baseline_rmse_per_joint

    segs = max(1, int(time_segments))
    seg_len = max(1, int(np.ceil(t / segs)))
    time_delta = np.zeros((segs,), dtype=np.float32)
    time_delta_per_joint = np.zeros((j, segs), dtype=np.float32)

    for idx in range(segs):
        start = idx * seg_len
        end = min(t, (idx + 1) * seg_len)
        masked = inputs.clone()
        masked[:, start:end, :] = baseline[:, start:end, :]
        with torch.no_grad():
            pred = _extract_regression_output(model(masked))
        pred_np = pred.cpu().numpy()
        rmse_val = float(np.sqrt(np.mean((targets_np - pred_np) ** 2)))
        time_delta[idx] = rmse_val - baseline_rmse
        per_joint = np.sqrt(np.mean((targets_np - pred_np) ** 2, axis=(0, 1)))
        time_delta_per_joint[:, idx] = per_joint - baseline_rmse_per_joint

    return OcclusionResult(
        baseline_rmse=baseline_rmse,
        baseline_rmse_per_joint=baseline_rmse_per_joint,
        channel_delta=channel_delta,
        channel_delta_per_joint=channel_delta_per_joint,
        time_delta=time_delta,
        time_delta_per_joint=time_delta_per_joint,
    )


def permutation_importance(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Permutation importance by shuffling each channel across time within window.

    Returns (delta_rmse, delta_rmse_per_joint) arrays with shape (C,) and (J, C).
    """
    model.eval()
    with torch.no_grad():
        base_pred = _extract_regression_output(model(inputs))
    base_pred_np = base_pred.cpu().numpy()
    targets_np = targets.cpu().numpy()
    base_rmse = float(np.sqrt(np.mean((targets_np - base_pred_np) ** 2)))
    base_rmse_per_joint = np.sqrt(np.mean((targets_np - base_pred_np) ** 2, axis=(0, 1)))

    b, t, c = inputs.shape
    _, _, j = targets.shape

    delta = np.zeros((c,), dtype=np.float32)
    delta_per_joint = np.zeros((j, c), dtype=np.float32)

    for ch in range(c):
        permuted = inputs.clone()
        for i in range(b):
            idx = rng.permutation(t)
            permuted[i, :, ch] = permuted[i, idx, ch]
        with torch.no_grad():
            pred = _extract_regression_output(model(permuted))
        pred_np = pred.cpu().numpy()
        rmse_val = float(np.sqrt(np.mean((targets_np - pred_np) ** 2)))
        delta[ch] = rmse_val - base_rmse
        per_joint = np.sqrt(np.mean((targets_np - pred_np) ** 2, axis=(0, 1)))
        delta_per_joint[:, ch] = per_joint - base_rmse_per_joint

    return delta, delta_per_joint


def parse_imu_channel_meta(meta_value: object) -> Optional[Dict[str, object]]:
    """Parse __meta__ value from npz; returns dict if present."""
    if meta_value is None:
        return None
    if isinstance(meta_value, np.ndarray) and meta_value.size == 1:
        meta_value = meta_value.item()
    if isinstance(meta_value, (bytes, bytearray)):
        meta_value = meta_value.decode("utf-8")
    if isinstance(meta_value, str):
        try:
            return json.loads(meta_value)
        except json.JSONDecodeError:
            return None
    if isinstance(meta_value, dict):
        return meta_value
    return None


def infer_sensor_and_component_names(channel_names: List[str]) -> Tuple[List[str], List[str]]:
    sensors: List[str] = []
    components: List[str] = []
    for name in channel_names:
        sensor = name
        comp = ""
        if "_" in name:
            prefix, suffix = name.rsplit("_", 1)
            if suffix.lower() in {"qw", "qx", "qy", "qz"}:
                sensor = prefix
                comp = suffix.lower()
        sensors.append(sensor)
        components.append(comp)
    return sensors, components


def fallback_channel_names(n_channels: int, group_size: int = 4) -> Tuple[List[str], List[str], List[str]]:
    channel_names = [f"ch_{i:02d}" for i in range(n_channels)]
    sensors = []
    components = []
    comps = ["qw", "qx", "qy", "qz"]
    for i in range(n_channels):
        sensor_id = i // group_size
        sensors.append(f"sensor_{sensor_id:02d}")
        components.append(comps[i % group_size] if group_size == 4 else "")
    return channel_names, sensors, components
