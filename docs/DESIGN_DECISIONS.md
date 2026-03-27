# Design Decisions

Template:
- **Decision**: What was chosen?
- **Rationale**: Why this choice?
- **Tradeoffs**: What was sacrificed?
- **Evidence**: Pointers to configs/scripts.

## Phase 2 Preprocessing
- **Decision**: Data file selection rules in `data/` (IMU, joint angles, labels).
  - **Rationale**: Enforces explicit, reproducible file selection so the pipeline consistently uses segment-registered IMU inputs and IK joint angles.
  - **Tradeoffs**: Strict rules will drop trials if required files are missing or misnamed.
  - **Evidence**: `scripts/phase1_dataset_audit.py` (indexes `data_root`), `scripts/phase2_preprocess.py` (`build_trial_specs` selects IMU files containing `xsens_imu`, angle files with `.mot/.sto`, label files named `timestamps_*`; `choose_best_file` enforces required substrings and extensions; selection rules logged to manifests), `configs/phase2.yaml` (`imu_required_substrings`, `angles_required_substrings`, `angles_allowed_extensions`, `labels_required_prefix`).

- **Decision**: Resample IMU + joint angles to `100 Hz`.
  - **Rationale**: Standardizes sampling rate across modalities.
  - **Tradeoffs**: Potential interpolation artifacts if original rates differ.
  - **Evidence**: `configs/phase2.yaml` (`resample_hz: 100`).

- **Decision**: Fixed-window segmentation (2.0s window, 0.5s hop).
  - **Rationale**: Simplifies model input shape; sufficient coverage of gait cycles.
  - **Tradeoffs**: Potential boundary effects; discards partial windows if configured.
  - **Evidence**: `configs/phase2.yaml` (`segmentation.window_seconds`, `hop_seconds`).

- **Decision**: Subject-level normalization (`zscore`).
  - **Rationale**: Reduces inter-subject scale variance while preserving within-subject dynamics.
  - **Tradeoffs**: May leak subject statistics into evaluation if not careful.
  - **Evidence**: `configs/phase2.yaml` (`normalise: zscore`, `normalise_scope: subject`).

- **Decision**: Train-only, per-fold z-score normalization for Phases 4/5 (leakage mitigation).
  - **Rationale**: This appears to be designed to prevent test-window influence on normalization statistics.
  - **Tradeoffs**: Requires Phase 2 windows to be unnormalized; adds per-fold preprocessing cost.
  - **Evidence**: `configs/phase2.yaml` (`normalise: none`), `configs/phase4_teacher.yaml` (`data.fold_normalization.enabled: true`), `configs/phase5_student_baseline.yaml` (`data.fold_normalization.enabled: true`), `scripts/phase4_train_teacher.py` (train-fold stats applied to train/val/test), `scripts/phase5_train_student_baseline.py` (train-fold stats applied to train/val/test).

- **Decision**: Target joint preset `generalise_all` (excluding foot angles by default).
  - **Rationale**: Focus on main lower-limb joints for generalization.
  - **Tradeoffs**: Excludes potentially informative distal joints unless enabled.
  - **Evidence**: `configs/phase2.yaml` (`target_joint_preset: generalise_all`, `include_foot_angles: false`).

## Phase 4 Teacher Model
- **Decision**: TCN + BiLSTM architecture, regression head only.
  - **Rationale**: Temporal modeling with local (TCN) and long-range (BiLSTM) context.
  - **Tradeoffs**: Higher compute vs. simpler models.
  - **Evidence**: `configs/phase4_teacher.yaml` (`model.arch: tcn_bilstm`, `heads.regression: true`).

- **Decision**: LOSO cross-validation.
  - **Rationale**: Measures subject-generalization.
  - **Tradeoffs**: Training time increases with number of subjects.
  - **Evidence**: `configs/phase4_teacher.yaml` (`cv.scheme: loso`).

## Phase 5 Student Baseline
- **Decision**: IMU-only student (light TCN + BiLSTM).
  - **Rationale**: Baseline to compare against teacher or distillation variants.
  - **Tradeoffs**: Lower capacity than teacher.
  - **Evidence**: `configs/phase5_student_baseline.yaml` (`model.arch: tcn_bilstm_light`).

## TODO / Evidence Needed
- Verify joint-angle units (degrees vs radians) used throughout.
- Confirm label availability and if classification head is used in any experiments.
- Document the exact IMU channel ordering and mapping to sensor locations.
