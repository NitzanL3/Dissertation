import os
import sys
import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
SRC_DIR = os.path.join(REPO_ROOT, "src")
for path in (REPO_ROOT, SRC_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

from gaitkd.interpretability import integrated_gradients, build_baseline, set_seed


class DummyModel(torch.nn.Module):
    def forward(self, x):
        y = x.mean(dim=2, keepdim=True)
        return y, None


def test_ig_shapes_and_determinism():
    set_seed(123)
    x = torch.randn(4, 10, 6)
    model = DummyModel()
    baseline = build_baseline(x, "zeros")

    attr1 = integrated_gradients(model, x, baseline, target_joint=0, target_mode="per_joint_scalar", steps=8)
    attr2 = integrated_gradients(model, x, baseline, target_joint=0, target_mode="per_joint_scalar", steps=8)

    assert attr1.shape == x.shape
    assert torch.allclose(attr1, attr2)
    assert torch.isfinite(attr1).all()
