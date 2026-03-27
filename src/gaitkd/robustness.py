"""Robustness transforms for IMU perturbation evaluation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math

import numpy as np


@dataclass
class ChannelGroups:
    acc_idx: np.ndarray
    gyro_idx: np.ndarray
    triads: List[np.ndarray]


def infer_quat_groups(
    n_channels: int,
    group_size: int = 4,
    group_map: Optional[List[List[int]]] = None,
) -> List[np.ndarray]:
    if group_map:
        groups = []
        for group in group_map:
            if len(group) != group_size:
                raise ValueError("Quaternion group must have size 4.")
            groups.append(np.array(group, dtype=int))
        return groups
    if n_channels % group_size != 0:
        raise ValueError(f"n_channels={n_channels} not divisible by group_size={group_size}")
    return [np.arange(i, i + group_size, dtype=int) for i in range(0, n_channels, group_size)]


def normalize_quat(q: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    norm = np.where(norm < eps, eps, norm)
    return q / norm


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    # Quaternion multiplication q = q1 ⊗ q2 (w, x, y, z)
    w1, x1, y1, z1 = np.split(q1, 4, axis=-1)
    w2, x2, y2, z2 = np.split(q2, 4, axis=-1)
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    return np.concatenate([w, x, y, z], axis=-1)


def axis_angle_to_quat(axis: np.ndarray, angle_rad: np.ndarray) -> np.ndarray:
    axis = axis / np.maximum(np.linalg.norm(axis, axis=-1, keepdims=True), 1e-12)
    half = angle_rad / 2.0
    w = np.cos(half)[..., None]
    xyz = axis * np.sin(half)[..., None]
    return np.concatenate([w, xyz], axis=-1).astype(np.float32)


def infer_channel_groups(
    n_channels: int,
    grouping_mode: str = "split_half_if_even6",
    acc_idx: Optional[List[int]] = None,
    gyro_idx: Optional[List[int]] = None,
) -> ChannelGroups:
    if acc_idx is not None:
        acc = np.array(acc_idx, dtype=int)
    else:
        acc = np.array([], dtype=int)
    if gyro_idx is not None:
        gyro = np.array(gyro_idx, dtype=int)
    else:
        gyro = np.array([], dtype=int)

    if acc.size == 0 and gyro.size == 0:
        if grouping_mode == "split_half_if_even6" and n_channels % 6 == 0:
            half = n_channels // 2
            acc = np.arange(0, half, dtype=int)
            gyro = np.arange(half, n_channels, dtype=int)
        else:
            acc = np.arange(0, n_channels, dtype=int)
            gyro = np.array([], dtype=int)

    triads = []
    if n_channels % 3 == 0:
        for i in range(0, n_channels, 3):
            triads.append(np.array([i, i + 1, i + 2], dtype=int))
    return ChannelGroups(acc_idx=acc, gyro_idx=gyro, triads=triads)


def _rotation_matrix(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    axis = axis / max(np.linalg.norm(axis), 1e-12)
    x, y, z = axis
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    C = 1.0 - c
    return np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ],
        dtype=np.float32,
    )


def add_gaussian_noise(
    x: np.ndarray,
    acc_sigma: float,
    gyro_sigma: float,
    groups: ChannelGroups,
    rng: np.random.Generator,
    renormalize_quat_groups: bool = False,
    quat_groups: Optional[List[np.ndarray]] = None,
) -> np.ndarray:
    out = x.copy()
    if acc_sigma > 0 and groups.acc_idx.size > 0:
        out[..., groups.acc_idx] += rng.normal(0.0, acc_sigma, size=out[..., groups.acc_idx].shape).astype(np.float32)
    if gyro_sigma > 0 and groups.gyro_idx.size > 0:
        out[..., groups.gyro_idx] += rng.normal(0.0, gyro_sigma, size=out[..., groups.gyro_idx].shape).astype(np.float32)
    if groups.gyro_idx.size == 0 and acc_sigma > 0 and gyro_sigma > 0:
        out += rng.normal(0.0, max(acc_sigma, gyro_sigma), size=out.shape).astype(np.float32)
    if renormalize_quat_groups and quat_groups:
        for g in quat_groups:
            out[..., g] = normalize_quat(out[..., g])
    return out


def add_quat_rotation_jitter(
    x: np.ndarray,
    sigma_deg: float,
    rng: np.random.Generator,
    quat_groups: List[np.ndarray],
    renorm: bool = True,
) -> np.ndarray:
    if sigma_deg <= 0:
        return x
    out = x.copy()
    sigma_rad = math.radians(sigma_deg)
    for g in quat_groups:
        q = out[..., g]
        axis = rng.normal(0.0, 1.0, size=q[..., 1:].shape).astype(np.float32)
        angle = rng.normal(0.0, sigma_rad, size=q[..., :1].shape).astype(np.float32)
        delta_q = axis_angle_to_quat(axis, angle.squeeze(-1))
        q_noisy = quat_multiply(delta_q, q)
        out[..., g] = normalize_quat(q_noisy) if renorm else q_noisy
    return out


def add_quat_session_bias(
    x: np.ndarray,
    bias_deg: float,
    rng: np.random.Generator,
    quat_groups: List[np.ndarray],
    per: str = "window",
    renorm: bool = True,
) -> np.ndarray:
    if bias_deg <= 0:
        return x
    out = x.copy()
    bias_rad = math.radians(bias_deg)
    n, t, _ = out.shape
    for g in quat_groups:
        q = out[..., g]
        if per == "fold":
            axis = rng.normal(0.0, 1.0, size=(1, 1, 3)).astype(np.float32)
            angle = rng.normal(0.0, bias_rad, size=(1, 1)).astype(np.float32)
            delta_q = axis_angle_to_quat(axis, angle)
            delta_q = np.tile(delta_q, (n, t, 1))
        else:
            axis = rng.normal(0.0, 1.0, size=(n, 1, 3)).astype(np.float32)
            angle = rng.normal(0.0, bias_rad, size=(n, 1)).astype(np.float32)
            delta_q = axis_angle_to_quat(axis, angle)
            delta_q = np.repeat(delta_q, t, axis=1)
        q_noisy = quat_multiply(delta_q, q)
        out[..., g] = normalize_quat(q_noisy) if renorm else q_noisy
    return out


def add_quat_drift_random_walk(
    x: np.ndarray,
    drift_deg_per_step: float,
    rng: np.random.Generator,
    quat_groups: List[np.ndarray],
    renorm: bool = True,
) -> np.ndarray:
    if drift_deg_per_step <= 0:
        return x
    out = x.copy()
    sigma_rad = math.radians(drift_deg_per_step)
    n, t, _ = out.shape
    for g in quat_groups:
        q = out[..., g]
        q_noisy = np.zeros_like(q)
        for i in range(n):
            cumulative = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            for k in range(t):
                axis = rng.normal(0.0, 1.0, size=(3,)).astype(np.float32)
                angle = rng.normal(0.0, sigma_rad, size=(1,)).astype(np.float32)
                delta_q = axis_angle_to_quat(axis[None, :], angle)[0]
                cumulative = quat_multiply(delta_q[None, :], cumulative[None, :])[0]
                q_step = quat_multiply(cumulative[None, :], q[i, k][None, :])[0]
                q_noisy[i, k] = q_step
        out[..., g] = normalize_quat(q_noisy) if renorm else q_noisy
    return out


def add_quat_quantization(
    x: np.ndarray,
    bits: int,
    quat_groups: List[np.ndarray],
    renorm: bool = True,
) -> np.ndarray:
    if bits <= 0:
        return x
    out = x.copy()
    levels = max(2**bits - 1, 1)
    step = 2.0 / levels
    for g in quat_groups:
        q = out[..., g]
        q = np.clip(q, -1.0, 1.0)
        q = np.round((q + 1.0) / step) * step - 1.0
        out[..., g] = normalize_quat(q) if renorm else q
    return out


def add_bias_offset(x: np.ndarray, bias_sigma: float, rng: np.random.Generator) -> np.ndarray:
    if bias_sigma <= 0:
        return x
    out = x.copy()
    n, _, c = out.shape
    offsets = rng.normal(0.0, bias_sigma, size=(n, 1, c)).astype(np.float32)
    return out + offsets


def add_drift(x: np.ndarray, drift_sigma: float, rng: np.random.Generator) -> np.ndarray:
    if drift_sigma <= 0:
        return x
    out = x.copy()
    n, t, c = out.shape
    end = rng.normal(0.0, drift_sigma, size=(n, 1, c)).astype(np.float32)
    ramp = np.linspace(0.0, 1.0, num=t, dtype=np.float32).reshape(1, t, 1)
    return out + ramp * end


def apply_axis_rotation(
    x: np.ndarray,
    degrees: float,
    groups: ChannelGroups,
    rng: np.random.Generator,
) -> np.ndarray:
    if degrees <= 0 or not groups.triads:
        return x
    out = x.copy()
    n, t, _ = out.shape
    max_rad = math.radians(degrees)
    for triad in groups.triads:
        vecs = out[..., triad]
        for i in range(n):
            axis = rng.normal(0.0, 1.0, size=3).astype(np.float32)
            angle = rng.uniform(-max_rad, max_rad)
            rot = _rotation_matrix(axis, angle)
            out[i][:, triad] = vecs[i].dot(rot.T)
    return out


def apply_dropout(
    x: np.ndarray,
    p: float,
    fill: str,
    rng: np.random.Generator,
) -> np.ndarray:
    if p <= 0:
        return x
    out = x.copy()
    n, t, c = out.shape
    mask = rng.random(size=(n, t)) < p
    if fill == "zero":
        out[mask] = 0.0
        return out
    if fill == "linear":
        for i in range(n):
            for ch in range(c):
                y = out[i, :, ch]
                m = mask[i]
                if m.all():
                    out[i, :, ch] = 0.0
                    continue
                idx = np.arange(t)
                y[m] = np.interp(idx[m], idx[~m], y[~m]).astype(np.float32)
                out[i, :, ch] = y
        return out
    raise ValueError(f"Unsupported dropout fill={fill}")


def apply_perturbations(
    x: np.ndarray,
    perturb_cfg: Dict[str, object],
    rng: np.random.Generator,
    groups: ChannelGroups,
    quat_groups: Optional[List[np.ndarray]] = None,
) -> np.ndarray:
    out = x
    if perturb_cfg.get("type") == "gaussian_noise":
        out = add_gaussian_noise(
            out,
            acc_sigma=float(perturb_cfg.get("acc_sigma", 0.0)),
            gyro_sigma=float(perturb_cfg.get("gyro_sigma", 0.0)),
            groups=groups,
            rng=rng,
            renormalize_quat_groups=bool(perturb_cfg.get("renormalize_quat_groups", False)),
            quat_groups=quat_groups,
        )
    elif perturb_cfg.get("type") == "quat_rotation_jitter":
        out = add_quat_rotation_jitter(
            out,
            sigma_deg=float(perturb_cfg.get("sigma_deg", 0.0)),
            rng=rng,
            quat_groups=quat_groups or [],
            renorm=bool(perturb_cfg.get("renorm", True)),
        )
    elif perturb_cfg.get("type") == "quat_session_bias":
        out = add_quat_session_bias(
            out,
            bias_deg=float(perturb_cfg.get("bias_deg", 0.0)),
            rng=rng,
            quat_groups=quat_groups or [],
            per=str(perturb_cfg.get("per", "window")),
            renorm=bool(perturb_cfg.get("renorm", True)),
        )
    elif perturb_cfg.get("type") == "quat_drift_random_walk":
        out = add_quat_drift_random_walk(
            out,
            drift_deg_per_step=float(perturb_cfg.get("drift_deg_per_step", 0.0)),
            rng=rng,
            quat_groups=quat_groups or [],
            renorm=bool(perturb_cfg.get("renorm", True)),
        )
    elif perturb_cfg.get("type") == "quat_quantization":
        out = add_quat_quantization(
            out,
            bits=int(perturb_cfg.get("bits", 16)),
            quat_groups=quat_groups or [],
            renorm=bool(perturb_cfg.get("renorm", True)),
        )
    elif perturb_cfg.get("type") == "bias":
        out = add_bias_offset(out, bias_sigma=float(perturb_cfg.get("bias_sigma", 0.0)), rng=rng)
    elif perturb_cfg.get("type") == "drift":
        out = add_drift(out, drift_sigma=float(perturb_cfg.get("drift_sigma", 0.0)), rng=rng)
    elif perturb_cfg.get("type") == "axis_rotation":
        out = apply_axis_rotation(out, degrees=float(perturb_cfg.get("degrees", 0.0)), groups=groups, rng=rng)
    elif perturb_cfg.get("type") == "dropout":
        out = apply_dropout(out, p=float(perturb_cfg.get("p", 0.0)), fill=str(perturb_cfg.get("fill", "zero")), rng=rng)
    else:
        raise ValueError(f"Unknown perturbation type={perturb_cfg.get('type')}")
    return out
