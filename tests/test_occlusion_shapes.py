import os
import sys
import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
SRC_DIR = os.path.join(REPO_ROOT, "src")
for path in (REPO_ROOT, SRC_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

from gaitkd.interpretability import occlusion_sensitivity, build_baseline, set_seed


class DummyModel(torch.nn.Module):
    def forward(self, x):
        y = x.mean(dim=2, keepdim=True)
        return y, None


def test_occlusion_shapes_and_determinism():
    set_seed(42)
    x = torch.randn(3, 12, 5)
    y = torch.randn(3, 12, 1)
    model = DummyModel()
    baseline = build_baseline(x, "zeros")

    res1 = occlusion_sensitivity(model, x, y, baseline, time_segments=4)
    res2 = occlusion_sensitivity(model, x, y, baseline, time_segments=4)

    assert res1.channel_delta.shape == (x.shape[2],)
    assert res1.channel_delta_per_joint.shape == (y.shape[2], x.shape[2])
    assert res1.time_delta.shape == (4,)
    assert res1.time_delta_per_joint.shape == (y.shape[2], 4)
    assert np.allclose(res1.channel_delta, res2.channel_delta)
    assert np.isfinite(res1.channel_delta).all()
