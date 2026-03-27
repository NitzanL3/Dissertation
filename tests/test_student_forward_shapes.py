import torch
import pytest

from gaitkd.models.student import StudentModel, TCNConfig, BiLSTMConfig


@pytest.mark.parametrize(
    "rnn_type,bidirectional",
    [
        ("bilstm", True),
        ("bigru", True),
        ("gru", False),
    ],
)
@pytest.mark.parametrize("conv_type", ["standard", "grouped", "depthwise_separable"])
def test_student_forward_shapes(rnn_type, bidirectional, conv_type):
    n_channels = 8
    n_joints = 7
    tcn_cfg = TCNConfig(
        channels=[8, 8, 16],
        kernel_size=3,
        dropout=0.1,
        conv_type=conv_type,
        bottleneck_ratio=None,
        conv_groups=2 if conv_type == "grouped" else None,
    )
    rnn_cfg = BiLSTMConfig(
        hidden_size=16,
        num_layers=1,
        dropout=0.1,
        bidirectional=bidirectional,
        rnn_type=rnn_type,
    )
    model = StudentModel(
        n_channels=n_channels,
        n_joints=n_joints,
        tcn_cfg=tcn_cfg,
        lstm_cfg=rnn_cfg,
        use_cls=False,
    )
    x = torch.randn(2, 10, n_channels)
    y_reg, y_cls = model(x)
    assert y_reg.shape == (2, 10, n_joints)
    assert y_cls is None
