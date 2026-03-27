# Phase 6: Knowledge Distillation (Student IMU-Only)

## Overview
Phase 6 distills a teacher model that operates on joint-angle sequences into an IMU-only student. The teacher is used as a motion prior during training only. At inference time, the student uses IMU windows alone.

Key idea:
- Teacher input is ground-truth joint angles (per window).
- Teacher output is a smoothed/denoised angle trajectory.
- Student is trained to match both ground truth and teacher outputs.

## Distillation Loss
For regression, we use a temperature-scaled soft loss:

`L = (1 - alpha) * L_hard(y_student, y_true) + alpha * L_soft(y_student, y_teacher, T)`

Where:
- `L_hard` is MSE between student and ground truth.
- `L_soft` is MSE between student and teacher outputs scaled by `T^2`.
- `alpha` in `[0,1]` controls hard vs soft weighting.
- `T > 0` scales the soft target contribution for regression (analogous to temperature in classification but applied as a scaling factor).

This keeps the regression targets in the same scale while tuning the relative strength of the soft loss.

## LOSO Procedure
For each held-out subject:
- Split subjects into train/val/test (val is one subject from train set).
- Compute fold normalization statistics using training windows only.
- Load the teacher checkpoint trained without the held-out subject.
- Train the student with distillation loss using IMU inputs.
- Evaluate on the held-out subject for early stopping and metrics.

## Caching Modes
Configurable via `distillation.cache_mode`:
- `on_the_fly`: teacher outputs are computed per batch during training.
- `cached`: teacher outputs are precomputed for training windows and stored at:
  `data/processed/phase6/<run_name>/<heldout_subject>/teacher_cache.npz`

Caching is recommended when teacher inference is a bottleneck.

## Success Criteria
Phase 6 computes and logs per-fold checks:
- Distilled RMSE within 15% of teacher RMSE.
- Distilled RMSE better than Phase 5 baseline (by `baseline_epsilon`).
- Student parameter count <= 60% of teacher parameter count.

Teacher and baseline RMSE are read from CSV metrics when available, otherwise evaluated on the held-out subject.

## How to Run
Training:

```bash
python run_experiment.py --config configs/phase6_student_distilled.yaml
```

Eval-only:

```bash
python run_experiment.py --config configs/phase6_student_distilled.yaml --eval-only
```

## Outputs
- Checkpoints: `models/phase6_student_distilled/<run_name>/<heldout_subject>/best.pt`
- Metrics CSV: `results/phase6/student_distilled_loso_metrics.csv`
- Run tracking: `runs/<date>/<run_name>/` with plots, tables, and metrics JSON.
- Docs updates: `docs/RESULTS_SUMMARY.md` and `docs/FIGURE_CATALOG.md`
