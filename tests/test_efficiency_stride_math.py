from __future__ import annotations

import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
SRC_DIR = os.path.join(REPO_ROOT, "src")
for path in (REPO_ROOT, SRC_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

from gaitkd.efficiency import compute_ms_per_second_data


def test_ms_per_second_data_stride_math() -> None:
    # 2.5 ms per window, 100 Hz, stride=50 samples => 2 windows/sec => 5 ms/sec.
    out = compute_ms_per_second_data(median_ms_per_window=2.5, sample_rate_hz=100.0, stride_samples=50)
    assert abs(out - 5.0) < 1e-9


def test_ms_per_second_data_nonoverlap_case() -> None:
    # Non-overlap with T=200 at 100Hz => stride 200 => 0.5 windows/sec.
    out = compute_ms_per_second_data(median_ms_per_window=3.0, sample_rate_hz=100.0, stride_samples=200)
    assert abs(out - 1.5) < 1e-9
