"""Target smoothing helpers for supervised baseline ablations."""
from __future__ import annotations

import math
from typing import Any, Dict

import torch
import torch.nn.functional as F


def _gaussian_kernel_1d(kernel_size: int, sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if kernel_size <= 1 or sigma <= 0:
        return torch.ones((1,), device=device, dtype=dtype)
    center = (kernel_size - 1) / 2.0
    xs = torch.arange(kernel_size, device=device, dtype=dtype) - center
    kernel = torch.exp(-(xs ** 2) / (2.0 * sigma ** 2))
    kernel = kernel / kernel.sum().clamp_min(torch.finfo(dtype).eps)
    return kernel


def smooth_targets(y: torch.Tensor, cfg: Dict[str, Any] | None) -> torch.Tensor:
    """Smooth (N, T, J) targets independently over time for each joint."""
    if not cfg or not bool(cfg.get("enabled", False)):
        return y

    method = str(cfg.get("method", "gaussian")).lower()
    if method != "gaussian":
        raise ValueError(f"Unsupported target smoothing method: {method}")

    sigma = float(cfg.get("sigma", 1.0))
    kernel_size = int(cfg.get("kernel_size", max(3, int(math.ceil(6.0 * sigma)) | 1)))
    if kernel_size % 2 == 0:
        kernel_size += 1
    if kernel_size <= 1 or sigma <= 0:
        return y.clone()

    n, t, j = y.shape
    pad = kernel_size // 2
    kernel = _gaussian_kernel_1d(kernel_size, sigma, y.device, y.dtype).view(1, 1, kernel_size)
    weight = kernel.repeat(j, 1, 1)
    y_ch_first = y.permute(0, 2, 1)
    if t <= pad:
        pad_mode = "replicate"
    else:
        pad_mode = str(cfg.get("padding", "reflect"))
    y_padded = F.pad(y_ch_first, (pad, pad), mode=pad_mode)
    y_smoothed = F.conv1d(y_padded, weight, groups=j)
    return y_smoothed.permute(0, 2, 1)
