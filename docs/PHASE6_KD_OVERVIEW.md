# Phase 6 Knowledge Distillation Overview

This document explains Phase 6 in plain language. It is based on the actual code and config in this repo. If anything is unclear in code, I call it out and point to the exact file/function.

## 1) What Phase 6 is trying to achieve (in simple terms)

Phase 6 trains a smaller “student” model to predict joint angles from IMU data, while also learning from a larger “teacher” model. This is called **knowledge distillation**: the student learns both from the real targets and from the teacher’s outputs. The goal is to keep accuracy high while using fewer parameters. (scripts/phase6_train_student_distilled.py: run_phase; src/gaitkd/distillation.py: DistillationLoss)

In this project:
- **Teacher**: a larger model trained earlier (Phase 4) that takes joint angles and outputs joint angles. It acts like a motion prior or denoiser. (src/gaitkd/distillation.py: load_teacher; src/gaitkd/models/teacher.py: TeacherModel)
- **Student**: a smaller IMU-only model trained in Phase 6, which predicts joint angles from IMU windows. (src/gaitkd/models/student.py: StudentModel)
- **Distilled IMU-only model**: a student model that uses only IMU inputs at test time, but learned with guidance from the teacher during training. (scripts/phase6_train_student_distilled.py: run_phase)

## 2) What inputs and outputs Phase 6 uses

**Where the data comes from**
- Phase 6 reads the Phase 2 manifest CSV file (windowed data list). The manifest path is in the config: `data.manifest_path`. (configs/phase6_student_distilled.yaml; scripts/phase6_train_student_distilled.py: run_phase)
- Each row points to a window `.npz` file produced in Phase 2. (scripts/phase6_train_student_distilled.py: preload_fold_tensors)

**What is inside each window**
- Each `.npz` is expected to contain:
  - `imu`: IMU window array (time x channels)
  - `angles`: joint angles window array (time x joints)
  - `label`: optional class label (used only if classification is enabled)
  - metadata like `path`, `subject_id`, `trial_id` is stored in the manifest, not in the `.npz` itself
  (scripts/phase6_train_student_distilled.py: preload_fold_tensors)

**What the student predicts**
- The student predicts a time series of joint angles for each window (same time length as input). (src/gaitkd/models/student.py: StudentModel.forward)

**What “target joints” are**
- `data.target_joints` defines the ordered joint list used for training and evaluation. The manifest must match this list when `strict_target_check` is true. (configs/phase6_student_distilled.yaml; scripts/phase6_train_student_distilled.py: run_phase, _resolve_manifest_joints)

## 3) How the teacher is used during training

**What the teacher expects as input**
- In this repo, the teacher model is called with *angles* as input and outputs predicted angles. It is not fed IMU data. This is an important design choice: the teacher is a motion prior/denoiser. (scripts/phase6_train_student_distilled.py: train_one_epoch_distill uses `teacher(y_true)` when cache is off)

**How teacher outputs are produced**
- The teacher is loaded from a checkpoint and set to eval mode with gradients disabled. (src/gaitkd/distillation.py: load_teacher)
- Teacher outputs are computed either:
  - **On-the-fly** each batch (when `distillation.cache_mode` is `on_the_fly`), or
  - **Cached** once for the whole fold and reused (when `cache_mode` is `cached`, the default). (scripts/phase6_train_student_distilled.py: run_phase)

**Caching behavior (default = cached)**
- Cache files are written under `distillation.cache_dir` (default `./data/processed/phase6`) in a per-subject folder:
  - `teacher_cache/<heldout_subject>/<cache_key>.npz`
- The cache key is derived from the teacher checkpoint hash, target joints, and normalization settings. (src/gaitkd/distillation.py: build_cache_key; scripts/phase6_train_student_distilled.py: run_phase)
- If cache exists and `cache_refresh` is false, it is reused. (scripts/phase6_train_student_distilled.py: run_phase)

## 4) The distillation loss, explained step-by-step

Phase 6 uses a combined loss with three parts:

1) **Hard loss**: student prediction vs ground-truth angles (real labels)
2) **Soft loss**: student prediction vs teacher output (teacher guidance)
3) **Velocity (temporal) loss**: difference between frame-to-frame changes in student vs teacher

**Exact formula (from code)**
From `src/gaitkd/distillation.py: DistillationLoss.forward`:

```
hard = MSE(y_student, y_true)
soft = MSE(y_student, y_teacher) * (T ** 2)
if beta > 0:
  smooth = MSE(Δy_student, Δy_teacher)
else:
  smooth = 0

total = (1 - alpha) * hard + alpha * soft + beta * smooth
```

**What each term means (plain language)**
- **Hard loss** keeps the student honest to the real labels.
- **Soft loss** makes the student follow the teacher’s “smoothed” targets.
- **Velocity loss** compares how predictions *change over time*, which helps avoid noisy or jittery outputs.

**What the knobs do**
- `alpha`: how much to trust the teacher vs real labels. Higher alpha means more teacher guidance. (src/gaitkd/distillation.py: DistillationLoss)
- `temperature` (T): scales the soft loss by `T^2` in this repo. It does not change targets, only the weight. (src/gaitkd/distillation.py: DistillationLoss)
- `beta`: weight for velocity loss. Higher beta enforces smoother motion but can oversmooth. (src/gaitkd/distillation.py: DistillationLoss)
- `distill_mode`: only `mse_scaled` is supported in this codebase. (scripts/phase6_train_student_distilled.py: run_phase)

## 5) Training and evaluation procedure (LOSO)

**What LOSO means**
- **LOSO** stands for **Leave-One-Subject-Out**. Each fold uses one subject as test, and the rest for training/validation. This tests how well the model generalizes to unseen subjects. (scripts/phase6_train_student_distilled.py: loso_splits, run_phase)

**What happens in one fold**
- Training subjects = all subjects except the held-out one.
- A single validation subject is chosen from the training set (the first in sorted order). (scripts/phase6_train_student_distilled.py: run_phase)
- The student is trained on training windows, validated on the validation subject, and tested on the held-out subject. (scripts/phase6_train_student_distilled.py: run_phase)

**Leakage-safe normalization**
- If enabled, normalization is computed **only from training data** in each fold, then applied to train/val/test. This avoids leakage. (scripts/phase6_train_student_distilled.py: _compute_zscore_stats, _apply_zscore, run_phase)

**Early stopping**
- Monitors validation RMSE (Root Mean Squared Error).
- Stops if no improvement beyond `early_stopping_min_delta` for `early_stopping_patience` epochs, after `min_epochs`. (scripts/phase6_train_student_distilled.py: run_phase)

**Checkpoints**
- Best model per fold is saved to:
  - `models/phase6_student_distilled/<run_name>/<heldout_subject>/best.pt`
  - Metadata: `best.pt.meta.json` contains `target_joints`. (scripts/phase6_train_student_distilled.py: run_phase)

## 6) Compact model / parameter budgeting (if present)

Phase 6 can enforce a parameter budget to create smaller students.

**student_capacity and presets**
- `student_capacity.preset` selects a preset model configuration.
- `student_capacity_presets` defines named presets with RNN and TCN settings and a `param_budget`. (configs/phase6_student_distilled.yaml)

**compact_sweep**
- If `compact_sweep` is non-empty, the script trains each preset in the sweep and writes a summary table. (scripts/phase6_train_student_distilled.py: main)

**Parameter budget check**
- Before training, the code counts the student’s parameters and raises an error if it exceeds the budget. (scripts/phase6_train_student_distilled.py: _count_student_params, _apply_param_budget_search, run_phase)

**Budget search helper (automatic adjustments)**
For presets, if the student exceeds the budget, the helper adjusts the architecture in this order:
1) Reduce `rnn_hidden` (128 → 96 → 64)
2) Disable bidirectionality
3) Reduce largest TCN channel
4) Enable depthwise separable conv
5) Reduce TCN channels further
(scripts/phase6_train_student_distilled.py: _apply_param_budget_search)

**Where param counts are logged**
- Logged per fold in the training logs.
- Stored in `per_subject_metrics.csv` columns:
  - `student_params_total`, `teacher_params_total`, `param_reduction_pct`, `param_budget`, `param_budget_ok`
  (scripts/phase6_train_student_distilled.py: run_phase)

## 7) Outputs: what files get written and how to read them

**Run directory layout**
Each run lives under: `runs/<date>/<run_name>/`

Key files:
- `metrics.json`: summary of mean RMSE/R2, params, and distillation settings. (scripts/phase6_train_student_distilled.py: write_metrics_json)
- `tables/per_subject_metrics.csv`: per-fold metrics (RMSE, R2, params). (scripts/phase6_train_student_distilled.py: run_phase)
- `tables/compact_sweep_summary.csv`: summary for compact sweep presets (if run). (scripts/phase6_train_student_distilled.py: main)
- `tables/kd_grid_summary.csv`: summary for KD grid (if run). (scripts/phase6_train_student_distilled.py: main)
- `phase6_results.md`: short summary for the run. (scripts/phase6_train_student_distilled.py: run_phase)
- `plots/`: plots like `rmse_per_subject.png`, `rmse_per_joint.png`, `learning_curves.png`, etc. (scripts/phase6_train_student_distilled.py: plot_* functions)

Other output roots:
- `reports/phase6`: report markdowns and figures. (scripts/phase6_train_student_distilled.py)
- `results/phase6`: CSVs like `student_distilled_loso_metrics.csv`. (scripts/phase6_train_student_distilled.py)
- `models/phase6_student_distilled`: saved checkpoints by fold. (scripts/phase6_train_student_distilled.py)

**How to read key metrics**
- **RMSE** (Root Mean Squared Error): lower is better; it measures average prediction error magnitude.
- **R2**: higher is better; it measures how much variance in the true angles is explained by the model.

## 8) Common gotchas / reasons results vary by subject

These are common reasons results differ across LOSO folds:
- **Teacher bias**: the teacher may not generalize equally across subjects, so the student may inherit that bias. (scripts/phase6_train_student_distilled.py: run_phase)
- **Subject outliers**: some subjects have different motion styles or sensor noise, making them harder. (data-dependent; not explicit in code)
- **Oversmoothing**: if `beta` is too high, predictions can become too smooth and lose detail. (src/gaitkd/distillation.py: DistillationLoss)
- **IMU placement variation**: real-world IMU alignment differences can reduce accuracy even if the model is correct. (data-dependent; not explicit in code)

## 9) How to run Phase 6 (copy/paste commands)

**Single run (default config)**
```
python run_experiment.py --config configs/phase6_student_distilled.yaml
```

**Disable compact_sweep and kd_grid**
Set in `configs/phase6_student_distilled.yaml`:
- `compact_sweep: []`
- `kd_grid: []`
Then run the same command above.

**Select a compact preset**
Set:
- `student_capacity.preset: kd_compact_250k_simple` (or another preset)
Then run the same command above.

**Quick smoke test (reduce epochs)**
Set in config:
- `debug.max_epochs: 1`
- optionally `debug.max_folds: 1`
Then run the same command above.

## 10) If you only remember 5 things

- Phase 6 trains a small IMU-only student, guided by a larger teacher.
- The teacher predicts angles from angles; the student predicts angles from IMU.
- Loss = hard (labels) + soft (teacher) + optional velocity smoothing.
- LOSO splits prevent leakage; normalization uses train-only stats per fold.
- Outputs are in `runs/<date>/<run_name>/` with per-fold metrics and summary files.

