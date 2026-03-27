"""Dataset saving utilities for Phase 2 preprocessing."""
from __future__ import annotations

from typing import Dict, List, Optional
import json
import os

import numpy as np


def save_window_npz(path: str, payload: Dict[str, object]) -> None:
    """Save a window payload to a compressed NPZ."""
    arrays = {}
    meta = {}
    for key, value in payload.items():
        if isinstance(value, np.ndarray):
            arrays[key] = value
        else:
            meta[key] = value
    arrays["__meta__"] = np.array([json.dumps(meta)])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **arrays)


def write_manifest(path: str, rows: List[Dict[str, object]]) -> None:
    """Write manifest rows to CSV."""
    if not rows:
        return
    import csv

    fieldnames = sorted({k for row in rows for k in row.keys()})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: str, payload: Dict[str, object]) -> None:
    """Write JSON payload to disk."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
