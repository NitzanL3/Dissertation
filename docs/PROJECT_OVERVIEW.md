# Project Overview

## Problem
Estimate lower-limb joint angles from wearable IMU data, with a focus on subject-generalization. The system uses IMU time-series windows and predicts joint-angle trajectories (regression), with optional activity labels for classification.

## Dataset
GAITEX-style dataset with:
- IMU sensor streams (acc/gyro/quaternion; specific channels selected in preprocessing)
- OpenSim joint-angle outputs (from .mot/.sto)
- Optional timestamped labels (if available per trial)

Primary data artifacts are produced in:
- `data/processed/phase2/windows/*.npz`
- `data/processed/phase2/manifests/windows_manifest.csv`

## Task Definition
Given an IMU window `X` (windowed and aligned to joint angles), predict joint-angle trajectories `Y` for each time step. Evaluation uses leave-one-subject-out (LOSO) cross-validation.

## Pipeline Overview
1. Phase 1 (`scripts/phase1_dataset_audit.py`): Scan dataset structure, verify modalities, and generate audit report/figures.
2. Phase 2 (`scripts/phase2_preprocess.py`): Align IMU and joint angles, resample, normalize, window, and write manifests.
3. Phase 3 (`scripts/phase3_opensim_augment.py`): Scaffold for OpenSim augmentation (currently validation-only).
4. Phase 4 (`scripts/phase4_train_teacher.py`): Train teacher model with LOSO; save per-subject metrics and plots.
5. Phase 5 (`scripts/phase5_train_student_baseline.py`): Train IMU-only student baseline with LOSO.

## TODO / Evidence Needed
- Confirm dataset source/version and licensing.
- Confirm exact IMU sensor layout and channel naming conventions.
- Confirm joint-angle units (degrees vs radians) per trial.
