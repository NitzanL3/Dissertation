import os
import sys
import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.phase6_train_student_distilled import (
    _apply_param_budget_search,
    _count_student_params,
    _resolve_student_model_cfg,
)


def _load_config():
    with open("configs/phase6_student_distilled.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_student_presets_within_budget():
    config = _load_config()
    presets = config.get("student_capacity_presets", {})
    assert presets, "student_capacity_presets missing in config"

    n_channels = 12
    n_joints = len(config["data"]["target_joints"])

    for preset_name in presets:
        config["student_capacity"] = {"preset": preset_name}
        model_cfg, param_budget, _, preset_mode = _resolve_student_model_cfg(
            config, config["student_capacity"]
        )
        assert param_budget is not None
        if preset_mode:
            model_cfg, total, _ = _apply_param_budget_search(
                model_cfg, n_channels, n_joints, param_budget
            )
        else:
            total, _ = _count_student_params(model_cfg, n_channels, n_joints)
        assert total <= param_budget
