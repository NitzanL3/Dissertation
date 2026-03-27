import os
import sys
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
SRC_DIR = os.path.join(REPO_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from gaitkd.distillation import DistillationLoss


def test_alpha_zero_pure_hard_loss():
    y_student = torch.tensor([[1.0, 2.0]])
    y_true = torch.tensor([[1.0, 0.0]])
    y_teacher = torch.tensor([[0.0, 0.0]])
    loss_fn = DistillationLoss(alpha=0.0, temperature=2.0)
    total, hard, soft, smooth = loss_fn(y_student, y_true, y_teacher)
    assert torch.isclose(total, hard)
    assert not torch.isclose(total, soft)
    assert torch.isclose(smooth, torch.tensor(0.0))


def test_alpha_one_pure_soft_loss():
    y_student = torch.tensor([[1.0, 2.0]])
    y_true = torch.tensor([[1.0, 0.0]])
    y_teacher = torch.tensor([[0.0, 0.0]])
    loss_fn = DistillationLoss(alpha=1.0, temperature=2.0)
    total, hard, soft, smooth = loss_fn(y_student, y_true, y_teacher)
    assert torch.isclose(total, soft)
    assert not torch.isclose(total, hard)
    assert torch.isclose(smooth, torch.tensor(0.0))


def test_temperature_scales_soft_loss():
    y_student = torch.tensor([[1.0, 2.0]])
    y_true = torch.tensor([[0.0, 0.0]])
    y_teacher = torch.tensor([[0.0, 0.0]])

    loss_t1 = DistillationLoss(alpha=1.0, temperature=1.0)
    loss_t2 = DistillationLoss(alpha=1.0, temperature=2.0)

    total1, _, _, _ = loss_t1(y_student, y_true, y_teacher)
    total2, _, _, _ = loss_t2(y_student, y_true, y_teacher)

    assert torch.isclose(total2, total1 * 4.0)


def test_beta_adds_smooth_loss():
    y_student = torch.tensor([[[1.0], [3.0], [2.0]]])
    y_true = torch.tensor([[[0.0], [0.0], [0.0]]])
    y_teacher = torch.tensor([[[0.0], [1.0], [0.0]]])
    loss_fn = DistillationLoss(alpha=0.0, temperature=1.0, beta=1.0)
    total, hard, soft, smooth = loss_fn(y_student, y_true, y_teacher)
    assert smooth > 0
    assert torch.isclose(total, hard + smooth)
