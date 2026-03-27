import os
import sys
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
SRC_DIR = os.path.join(REPO_ROOT, "src")
for path in (REPO_ROOT, SRC_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

from gaitkd.robustness import (
    add_gaussian_noise,
    add_bias_offset,
    add_drift,
    apply_axis_rotation,
    apply_dropout,
    apply_perturbations,
    infer_channel_groups,
    infer_quat_groups,
    add_quat_rotation_jitter,
    add_quat_session_bias,
    add_quat_drift_random_walk,
    add_quat_quantization,
)


def _dummy_data():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, size=(2, 10, 8)).astype(np.float32)
    return x


def test_transforms_shape_and_determinism():
    x = _dummy_data()
    groups = infer_channel_groups(x.shape[-1])
    quat_groups = infer_quat_groups(x.shape[-1], group_size=4)
    rng1 = np.random.default_rng(123)
    rng2 = np.random.default_rng(123)

    y1 = add_gaussian_noise(x, 0.1, 0.1, groups, rng1)
    y2 = add_gaussian_noise(x, 0.1, 0.1, groups, rng2)
    assert y1.shape == x.shape
    assert np.allclose(y1, y2)

    rng1 = np.random.default_rng(123)
    rng2 = np.random.default_rng(123)
    y1 = add_bias_offset(x, 0.05, rng1)
    y2 = add_bias_offset(x, 0.05, rng2)
    assert y1.shape == x.shape
    assert np.allclose(y1, y2)

    rng1 = np.random.default_rng(123)
    rng2 = np.random.default_rng(123)
    y1 = add_drift(x, 0.05, rng1)
    y2 = add_drift(x, 0.05, rng2)
    assert y1.shape == x.shape
    assert np.allclose(y1, y2)

    rng1 = np.random.default_rng(123)
    rng2 = np.random.default_rng(123)
    y1 = apply_axis_rotation(x, 5.0, groups, rng1)
    y2 = apply_axis_rotation(x, 5.0, groups, rng2)
    assert y1.shape == x.shape
    assert np.allclose(y1, y2)

    rng1 = np.random.default_rng(123)
    rng2 = np.random.default_rng(123)
    y1 = apply_dropout(x, 0.2, "linear", rng1)
    y2 = apply_dropout(x, 0.2, "linear", rng2)
    assert y1.shape == x.shape
    assert np.allclose(y1, y2)
    assert np.isfinite(y1).all()

    rng1 = np.random.default_rng(123)
    rng2 = np.random.default_rng(123)
    y1 = add_quat_rotation_jitter(x, 2.0, rng1, quat_groups, renorm=True)
    y2 = add_quat_rotation_jitter(x, 2.0, rng2, quat_groups, renorm=True)
    assert y1.shape == x.shape
    assert np.allclose(y1, y2)
    for g in quat_groups:
        norms = np.linalg.norm(y1[..., g], axis=-1)
        assert np.all(np.abs(norms - 1.0) < 1e-3)

    rng1 = np.random.default_rng(123)
    rng2 = np.random.default_rng(123)
    y1 = add_quat_session_bias(x, 5.0, rng1, quat_groups, per="window", renorm=True)
    y2 = add_quat_session_bias(x, 5.0, rng2, quat_groups, per="window", renorm=True)
    assert y1.shape == x.shape
    assert np.allclose(y1, y2)

    rng1 = np.random.default_rng(123)
    rng2 = np.random.default_rng(123)
    y1 = add_quat_drift_random_walk(x, 0.1, rng1, quat_groups, renorm=True)
    y2 = add_quat_drift_random_walk(x, 0.1, rng2, quat_groups, renorm=True)
    assert y1.shape == x.shape
    assert np.allclose(y1, y2)

    yq = add_quat_quantization(x, 8, quat_groups, renorm=True)
    assert yq.shape == x.shape
    # quantization should reduce unique values on a component
    uniq_before = np.unique(np.round(x[..., 0], 6)).size
    uniq_after = np.unique(np.round(yq[..., 0], 6)).size
    assert uniq_after <= uniq_before


def test_apply_perturbations_wrapper():
    x = _dummy_data()
    groups = infer_channel_groups(x.shape[-1])
    rng = np.random.default_rng(123)
    cfg = {"type": "gaussian_noise", "acc_sigma": 0.1, "gyro_sigma": 0.1}
    y = apply_perturbations(x, cfg, rng, groups)
    assert y.shape == x.shape
    assert np.isfinite(y).all()
