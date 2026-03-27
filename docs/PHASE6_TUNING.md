# Phase 6 Tuning Guide

## Goals
Phase 6 targets improved IMU-only performance via knowledge distillation while preserving LOSO integrity and reproducibility.

## Core knobs
- `alpha`: weight of soft (teacher) loss vs hard loss.
- `temperature`: scales the soft loss term as `T^2` to control its influence (common KD practice; for regression this acts as a stable knob).
- `beta`: optional velocity/derivative loss weight to align temporal dynamics.
- `student_capacity.preset`: baseline | medium | large.

## Recommended sweeps
Use the built-in KD grid in `configs/phase6_student_distilled.yaml`:

- `alpha`: 0.3, 0.6, 0.7
- `T`: 2.0, 1.0, 0.5
- `beta`: 0.0, 0.1, 0.2
- `capacity_preset`: baseline, medium, large

Grid runs write an aggregate summary to:
- `runs/<date>/<parent_run>/tables/kd_grid_summary.csv`

## Two-stage schedule
The schedule can stabilize learning:

- Stage 1: imitation (alpha=1.0) for `stage1_epochs`
- Stage 2: combined loss for remaining epochs

Configured under `distillation.schedule`.

## Caching
Use cached teacher outputs for speed and determinism:

- `distillation.cache_mode: cached`
- Cache files: `data/processed/phase6/teacher_cache/<fold_id>/<cache_key>.npz`

The cache key includes teacher checkpoint hash, target joints, and normalization spec.

## Reports
Each run writes a summary to:
- `runs/<date>/<run_name>/phase6_results.md`

Grid runs also write:
- `runs/<date>/<parent_run>/phase6_results.md`

## How to run
Single run:

```bash
python run_experiment.py --config configs/phase6_student_distilled.yaml
```

Eval-only:

```bash
python run_experiment.py --config configs/phase6_student_distilled.yaml --eval-only
```
