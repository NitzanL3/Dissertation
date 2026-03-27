"""Dataset and LOSO splitting utilities."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import json
import logging
import os

import numpy as np
import pandas as pd
import torch
from functools import lru_cache
from torch.utils.data import Dataset


@dataclass
class DatasetConfig:
    manifest_path: str
    label_map_path: Optional[str]
    use_labels: bool
    label_ignore_value: int
    angles_input_noise_std: float = 0.0


class WindowDataset(Dataset):
    """Window dataset backed by Phase 2 manifest and .npz files."""

    def __init__(
        self,
        df: pd.DataFrame,
        base_dir: str,
        cfg: DatasetConfig,
        train: bool = True,
        lru_cache_size: int = 0,
    ):
        self.df = df.reset_index(drop=True)
        self.base_dir = base_dir
        self.cfg = cfg
        self.train = train
        self.label_map = None
        self.lru_cache_size = lru_cache_size
        if cfg.label_map_path and os.path.exists(cfg.label_map_path):
            with open(cfg.label_map_path, "r", encoding="utf-8") as f:
                self.label_map = json.load(f)
        if self.lru_cache_size > 0:
            self._load_npz = lru_cache(maxsize=self.lru_cache_size)(self._load_npz)  # type: ignore[misc]

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        row = self.df.iloc[idx]
        rel_path = str(row["path"])
        path = os.path.join(self.base_dir, rel_path)
        npz = self._load_npz(path)
        if npz is None:
            return {
                "x": np.zeros((1, 1), dtype=np.float32),
                "y_reg": np.zeros((1, 1), dtype=np.float32),
                "y_cls": self.cfg.label_ignore_value,
                "meta": {"path": path, "subject_id": row.get("subject_id"), "trial_id": row.get("trial_id")},
                "valid": False,
            }

        angles = np.array(npz["angles"], dtype=np.float32)
        x = angles.copy()
        if self.train and self.cfg.angles_input_noise_std > 0:
            x = x + np.random.normal(0, self.cfg.angles_input_noise_std, size=x.shape).astype(np.float32)

        label = int(npz["label"]) if "label" in npz else self.cfg.label_ignore_value
        if not self.cfg.use_labels:
            label = self.cfg.label_ignore_value

        return {
            "x": x,
            "y_reg": angles,
            "y_cls": label,
            "meta": {"path": path, "subject_id": row.get("subject_id"), "trial_id": row.get("trial_id")},
            "valid": True,
        }

    def _load_npz(self, path: str) -> Optional[np.lib.npyio.NpzFile]:
        try:
            return np.load(path, allow_pickle=True)
        except Exception as exc:
            logging.warning("Failed to load %s: %s", path, exc)
            return None


def loso_splits(df: pd.DataFrame, subject_column: str) -> List[Tuple[str, pd.DataFrame, pd.DataFrame]]:
    """Return LOSO splits as (heldout_subject, train_df, test_df)."""
    subjects = sorted(df[subject_column].dropna().unique().tolist())
    splits = []
    for subj in subjects:
        test_df = df[df[subject_column] == subj].reset_index(drop=True)
        train_df = df[df[subject_column] != subj].reset_index(drop=True)
        splits.append((subj, train_df, test_df))
    return splits
