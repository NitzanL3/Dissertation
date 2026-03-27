from __future__ import annotations

import os
import sys

from torch import nn

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
SRC_DIR = os.path.join(REPO_ROOT, "src")
for path in (REPO_ROOT, SRC_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

from gaitkd.efficiency import count_parameters


def test_count_parameters_toy_model() -> None:
    model = nn.Sequential(
        nn.Linear(4, 3, bias=True),   # 12 + 3 = 15
        nn.ReLU(),
        nn.Linear(3, 2, bias=False),  # 6
    )
    total, trainable = count_parameters(model)
    assert total == 21
    assert trainable == 21

    # Freeze second linear layer to verify trainable count.
    for p in model[2].parameters():
        p.requires_grad = False
    total2, trainable2 = count_parameters(model)
    assert total2 == 21
    assert trainable2 == 15
