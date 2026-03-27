import importlib.util
import os
import pandas as pd
import pytest
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
PHASE2_PATH = os.path.join(REPO_ROOT, "scripts", "phase2_preprocess.py")

spec = importlib.util.spec_from_file_location("phase2_preprocess", PHASE2_PATH)
phase2 = importlib.util.module_from_spec(spec)
assert spec and spec.loader
sys.modules["phase2_preprocess"] = phase2
spec.loader.exec_module(phase2)


def test_task_filtering_excludes_rd_and_unknown():
    specs = [
        phase2.TrialSpec(
            subject_id="S01",
            trial_id="NG01",
            imu_candidates=["xsens_imu_data_ng01.csv"],
            angle_candidates=["ik_ng01.mot"],
            label_candidates=[],
            root_dir="/tmp/S01/NG01",
        ),
        phase2.TrialSpec(
            subject_id="S02",
            trial_id="RD02",
            imu_candidates=["xsens_imu_data_rd02.csv"],
            angle_candidates=["ik_rd02.mot"],
            label_candidates=[],
            root_dir="/tmp/S02/RD02",
        ),
        phase2.TrialSpec(
            subject_id="S03",
            trial_id="XYZ",
            imu_candidates=["xsens_imu_data_xyz.csv"],
            angle_candidates=["ik_xyz.mot"],
            label_candidates=[],
            root_dir="/tmp/S03/XYZ",
        ),
    ]

    kept, kept_counts, dropped_counts, rd_hits = phase2.filter_trials_by_task(
        specs,
        allowed_tasks=["NG", "GWO", "RGS"],
        excluded_tasks=["RD"],
    )

    assert len(kept) == 1
    assert kept[0].trial_id == "NG01"
    assert kept_counts == {"NG": 1}
    assert rd_hits == 1
    assert dropped_counts.get("RD") == 1
    assert dropped_counts.get("<unknown>") == 1


def test_select_target_joints_order_and_ignore():
    df = pd.DataFrame(
        {
            "time": [0.0, 0.01],
            "hip_flexion_r": [1.0, 1.1],
            "pelvis_tilt": [0.5, 0.6],
            "extra_angle": [0.0, 0.0],
        }
    )
    config = {"target_joints": ["pelvis_tilt", "hip_flexion_r"]}
    angle_cols, mode, missing, requested, ignored, available = phase2.select_target_joints(df, config)

    assert angle_cols == ["pelvis_tilt", "hip_flexion_r"]
    assert mode == "explicit"
    assert missing == []
    assert requested == ["pelvis_tilt", "hip_flexion_r"]
    assert ignored == ["extra_angle"]
    assert "pelvis_tilt" in available


def test_missing_targets_raise_when_strict():
    df = pd.DataFrame(
        {
            "time": [0.0, 0.01],
            "hip_flexion_r": [1.0, 1.1],
        }
    )
    config = {"target_joints": ["pelvis_tilt", "hip_flexion_r"]}
    angle_cols, mode, missing, requested, ignored, available = phase2.select_target_joints(df, config)

    assert "pelvis_tilt" in missing
    with pytest.raises(phase2.MissingTargetJointsError):
        phase2.enforce_required_joints(
            missing,
            subject_id="S01",
            trial_id="NG01",
            angle_path="/tmp/S01/NG01/ik.mot",
            available_cols=available,
            strict_target_check=True,
        )
