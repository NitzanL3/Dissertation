# Dissertation Repository

Code, configuration, and analysis artifacts for a dissertation on estimating lower-limb joint angles from wearable IMU data, with an emphasis on subject generalization and knowledge distillation.

## Project Scope

The project implements a multi-phase pipeline for:

- auditing and indexing the dataset
- preprocessing IMU and joint-angle data into aligned windows
- training a teacher model
- training student baselines
- distilling compact student models
- evaluating robustness, interpretability, and deployment efficiency

The main Python package lives in `src/gaitkd/`, with experiment entrypoints in `scripts/`.

## Repository Layout

- `src/gaitkd/`: core library code
- `scripts/`: phase-specific experiment scripts
- `configs/`: YAML experiment configurations
- `tests/`: unit tests
- `docs/`: project and pipeline documentation
- `reports/`: compact written reports by phase
- `results/`: summary result tables
- `outputs/`: generated bundles for poster/dissertation evidence
- `run_experiment.py`: wrapper for dispatching pipeline phases

## Reproducibility

Representative commands are documented in `docs/pipeline/REPRO.md`.

Typical usage follows this pattern:

```bash
python scripts/phase2_preprocess.py --config configs/phase2.yaml --run-root runs
python scripts/phase4_train_teacher.py --config configs/phase4_teacher.yaml --run-root runs
python scripts/phase5_train_student_baseline.py --config configs/phase5_student_baseline.yaml --run-root runs
python scripts/phase6_train_student_distilled.py --config configs/phase6_student_distilled.yaml --run-root runs
python scripts/phase7_evaluate_robustness.py --config configs/phase7_eval_robustness.yaml --run-root runs
```

## GitHub Notes

This repository intentionally excludes large or private artifacts such as:

- raw and processed datasets in `data/`
- trained checkpoints in `models/`
- local virtual environments and caches

If you later want to publish selected large artifacts, use GitHub Releases, an external storage bucket, or Git LFS for carefully chosen files only.
