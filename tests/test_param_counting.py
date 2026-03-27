import os
import sys

import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
SRC_DIR = os.path.join(REPO_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from gaitkd.distillation import count_parameters
from gaitkd.models.teacher import TeacherModel, TCNConfig, BiLSTMConfig


def test_freeze_does_not_change_total_params():
    model = TeacherModel(
        n_joints=7,
        tcn_cfg=TCNConfig(channels=[8, 8], kernel_size=3, dropout=0.0),
        lstm_cfg=BiLSTMConfig(hidden_size=16, num_layers=1, dropout=0.0),
        use_cls=False,
    )
    total_before, trainable_before = count_parameters(model)
    for p in model.parameters():
        p.requires_grad = False
    total_after, trainable_after = count_parameters(model)
    assert total_before == total_after
    assert trainable_after == 0
    assert trainable_before > 0
