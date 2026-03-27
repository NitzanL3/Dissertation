# Experiments

## How To Run
Recommended entrypoint:
```bash
python run_experiment.py --config configs/phase4_teacher.yaml
```

Phase-specific examples:
```bash
python run_experiment.py --config configs/phase2.yaml
python run_experiment.py --config configs/phase3.yaml
python run_experiment.py --config configs/phase4_teacher.yaml
python run_experiment.py --config configs/phase5_student_baseline.yaml
python run_experiment.py --config configs/phase6_student_distilled.yaml
python run_experiment.py --config configs/phase7_eval_robustness.yaml
```

## Run Naming
Runs are stored as:
```
runs/<YYYY-MM-DD>/<run_name>/
```

`run_name` defaults to `<script>_<HHMMSS>` unless `--run-name` is supplied.

## Expected Outputs Per Run
```
config_snapshot.yaml or config_snapshot.json
git_commit.txt
command.txt
metrics.json
plots/
tables/
logs.txt
```

Additional phase outputs (outside `runs/`) remain in their existing locations:
- Phase 1: `reports/phase1/*`
- Phase 2: `data/processed/phase2/*`, `reports/phase2/*`
- Phase 3: `reports/phase3/*`
- Phase 4: `models/teacher/loso/*`, `results/phase4/*`, `reports/phase4/*`
- Phase 5: `models/student_baseline/loso/*`, `results/phase5/*`, `reports/phase5/*`
- Phase 6: `models/phase6_student_distilled/*`, `results/phase6/*`, `reports/phase6/*`
- Phase 7: `results/phase7/*`, `reports/phase7/*`

## Evaluation-Only Runs
For phases 4 and 5, you can skip training and evaluate saved checkpoints:
```bash
python run_experiment.py --config configs/phase4_teacher.yaml --eval-only
python run_experiment.py --config configs/phase5_student_baseline.yaml --eval-only
```

Phase 7 is evaluation-only and always loads existing checkpoints:
```bash
python run_experiment.py --config configs/phase7_eval_robustness.yaml
```

Phase 7 robustness includes quaternion-specific perturbations (for IMU quaternion inputs):
- Rotation jitter (deg): small per-timestep multiplicative rotations.
- Session bias (deg): fixed rotation per window (or per fold if configured).
- Drift (deg/step): random-walk rotation drift over time.
- Quantization (bits): component quantization with renormalization.
- Component noise: additive noise on quaternion components (optional renormalization).

## Regenerating Plots/Tables
Re-run the corresponding phase with the same config and `--eval-only` (phases 4/5) or standard run (phases 1/2/3). The run directory will capture the new plots/tables.
