"""Knowledge distillation utilities for regression models."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import hashlib
import json
import logging
import os

import numpy as np
import torch
from torch import nn

from gaitkd.models.teacher import TeacherModel, TCNConfig as TeacherTCNConfig, BiLSTMConfig as TeacherBiLSTMConfig


@dataclass
class DistillationConfig:
    alpha: float
    temperature: float
    soft_loss: str = "mse_scaled"
    beta: float = 0.0


class DistillationLoss(nn.Module):
    """Regression distillation loss with temperature-scaled soft targets.

    For regression, temperature scaling is applied as a multiplicative factor
    on the soft MSE term (T^2), which modulates its contribution while keeping
    targets in the same scale as y_true.
    """

    def __init__(
        self,
        alpha: float,
        temperature: float,
        beta: float = 0.0,
        hard_loss: Optional[nn.Module] = None,
        soft_loss: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        if temperature <= 0:
            raise ValueError("temperature must be > 0")
        if beta < 0:
            raise ValueError("beta must be >= 0")
        self.alpha = float(alpha)
        self.temperature = float(temperature)
        self.beta = float(beta)
        self.hard_loss = hard_loss or nn.MSELoss()
        self.soft_loss = soft_loss or nn.MSELoss()

    def forward(
        self,
        y_student: torch.Tensor,
        y_true: torch.Tensor,
        y_teacher: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        hard = self.hard_loss(y_student, y_true)
        soft = self.soft_loss(y_student, y_teacher) * (self.temperature ** 2)
        smooth = torch.zeros((), device=y_student.device, dtype=y_student.dtype)
        if self.beta > 0:
            dy_student = y_student[:, 1:, :] - y_student[:, :-1, :]
            dy_teacher = y_teacher[:, 1:, :] - y_teacher[:, :-1, :]
            smooth = self.soft_loss(dy_student, dy_teacher)
        total = (1.0 - self.alpha) * hard + self.alpha * soft + self.beta * smooth
        return total, hard, soft, smooth


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Return (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def resolve_checkpoint_path(ckpt_cfg: Dict[str, str], heldout_subject: str) -> str:
    """Resolve a checkpoint path from a config template or root/filename pair."""
    if "path_template" in ckpt_cfg:
        return ckpt_cfg["path_template"].format(heldout_subject=heldout_subject)
    root = ckpt_cfg.get("root")
    fname = ckpt_cfg.get("filename", "best.pt")
    if root:
        return os.path.join(root, heldout_subject, fname)
    raise ValueError("Checkpoint config must define path_template or root")


def load_teacher(
    n_joints: int,
    model_cfg: Dict[str, Dict[str, object]],
    ckpt_path: str,
    device: torch.device,
) -> Tuple[TeacherModel, int, int]:
    """Load teacher model from checkpoint."""
    tcn_cfg = TeacherTCNConfig(**model_cfg["tcn"])
    lstm_cfg = TeacherBiLSTMConfig(**model_cfg["bilstm"])
    model = TeacherModel(
        n_joints=n_joints,
        tcn_cfg=tcn_cfg,
        lstm_cfg=lstm_cfg,
        use_cls=bool(model_cfg.get("heads", {}).get("classification", False)),
        n_classes=model_cfg.get("classification_head", {}).get("num_classes"),
    ).to(device)
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Teacher checkpoint not found: {ckpt_path}")
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    total_params, trainable_params = count_parameters(model)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    logging.info("Loaded teacher checkpoint: %s", ckpt_path)
    return model, total_params, trainable_params


def compute_teacher_outputs(
    teacher: TeacherModel,
    angles: torch.Tensor,
    batch_size: int,
    device: torch.device,
    amp_enabled: bool,
) -> np.ndarray:
    """Compute teacher outputs for a full tensor of angles (N, T, J)."""
    teacher.eval()
    outputs: list[np.ndarray] = []
    n = angles.shape[0]
    with torch.no_grad():
        for i in range(0, n, batch_size):
            batch = angles[i : i + batch_size].to(device)
            if amp_enabled and device.type == "cuda":
                with torch.cuda.amp.autocast():
                    y_teacher, _ = teacher(batch)
            else:
                y_teacher, _ = teacher(batch)
            outputs.append(y_teacher.cpu().numpy())
    if not outputs:
        return np.zeros((0,) + tuple(angles.shape[1:]), dtype=np.float32)
    return np.concatenate(outputs, axis=0).astype(np.float32)


def save_teacher_cache(path: str, teacher_outputs: np.ndarray, meta: Optional[Dict[str, object]] = None) -> str:
    """Save teacher outputs to cache."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {"teacher_outputs": teacher_outputs}
    if meta:
        for key, value in meta.items():
            payload[str(key)] = value
    np.savez_compressed(path, **payload)
    return path


def load_teacher_cache(path: str) -> np.ndarray:
    """Load teacher outputs from cache."""
    with np.load(path, allow_pickle=True) as npz:
        if "teacher_outputs" not in npz:
            raise ValueError(f"teacher_outputs missing in cache: {path}")
        return np.array(npz["teacher_outputs"], dtype=np.float32)


def hash_file(path: str, chunk_size: int = 1 << 20) -> str:
    """Return a short SHA1 hash of a file for cache keys."""
    sha1 = hashlib.sha1()
    with open(path, "rb") as f:
        while True:
            data = f.read(chunk_size)
            if not data:
                break
            sha1.update(data)
    return sha1.hexdigest()[:12]


def build_cache_key(
    teacher_ckpt_path: str,
    target_joints: list[str],
    norm_spec: Dict[str, object],
) -> str:
    """Build a deterministic cache key for teacher outputs."""
    payload = {
        "teacher_ckpt": os.path.basename(teacher_ckpt_path),
        "teacher_hash": hash_file(teacher_ckpt_path),
        "target_joints": target_joints,
        "norm_spec": norm_spec,
    }
    encoded = json.dumps(payload, sort_keys=True)
    return hashlib.sha1(encoded.encode("utf-8")).hexdigest()[:16]
