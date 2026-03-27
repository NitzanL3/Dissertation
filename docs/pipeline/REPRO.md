# Reproducibility Guide

## Provenance (Ground Truth Runs)
The following commands were captured in `runs/.../command.txt`:

- Phase 2: `scripts/phase2_preprocess.py --config configs/phase2.yaml` (`runs/2026-02-05/phase2_preprocess_184833/command.txt:1`)
- Phase 4: `scripts/phase4_train_teacher.py --config configs/phase4_teacher.yaml` (`runs/2026-02-05/phase4_train_teacher_184944/command.txt:1`)
- Phase 5: `scripts/phase5_train_student_baseline.py --config configs/phase5_student_baseline.yaml` (`runs/2026-02-05/phase5_train_student_baseline_231222/command.txt:1`)
- Phase 6 compact run: `scripts/phase6_train_student_distilled.py --config configs/phase6_student_distilled.yaml --run-root runs` (`runs/2026-02-19/phase6_train_student_distilled_102007/phase6_compact_kd_compact_250k_simple/command.txt:1`)
- Phase 7: `scripts/phase7_evaluate_robustness.py --config configs/phase7_eval_robustness.yaml --run-root runs` (`runs/2026-02-21/phase7_evaluate_robustness_115140/command.txt:1`)

## Environment
Known from code imports:
- Python 3
- `numpy`, `pandas`, `torch`, `matplotlib`, `pyyaml`
- Optional in parts: `scipy` (filtering/stat tests and MAT parsing fallback)

Evidence: import blocks in phase scripts and modules (`scripts/phase2_preprocess.py:18-33`, `scripts/phase4_train_teacher.py:14-23`, `scripts/phase7_evaluate_robustness.py:14-23`, `src/gaitkd/preprocess.py:11-15`, `src/gaitkd/stats.py:39-56`).

`requirements.txt`/`pyproject.toml` was not found at repository root; exact pinned package versions are unknown from repository state alone.

## Data + Checkpoint Prerequisites
- Processed manifest must exist: `data/processed/phase2/manifests/windows_manifest.csv`.
- Teacher checkpoints: `models/teacher/loso/<heldout_subject>/best.pt`.
- Baseline checkpoints: `models/student_baseline/loso/<heldout_subject>/best.pt`.
- Distilled checkpoints: `models/phase6_student_distilled/<run>/<heldout_subject>/best.pt`.

Evidence: config templates and checkpoint resolution (`configs/phase4_teacher.yaml:2`, `configs/phase5_student_baseline.yaml:54`, `configs/phase6_student_distilled.yaml:98`, `configs/phase7_eval_robustness.yaml:20-25`; `scripts/phase7_evaluate_robustness.py:203-210`).

## How To Reproduce Baseline Pipeline
1. Phase 1 (raw audit/index):
```bash
python scripts/phase1_dataset_audit.py --config configs/phase1.yaml --run-root runs
```
Expected key outputs:
- `reports/phase1/dataset_index.json` (`scripts/phase1_dataset_audit.py:1060-1063`)
- `runs/<date>/phase1_dataset_audit_*/metrics.json` (`scripts/phase1_dataset_audit.py:1301-1309`)

2. Phase 2 (preprocess/windows):
```bash
python scripts/phase2_preprocess.py --config configs/phase2.yaml --run-root runs
```
Expected key outputs:
- `data/processed/phase2/windows/*.npz` (`scripts/phase2_preprocess.py:771-798`)
- `data/processed/phase2/manifests/windows_manifest.csv` (`scripts/phase2_preprocess.py:863-864`)
- `data/processed/phase2/manifests/label_map.json` (`scripts/phase2_preprocess.py:559-560`)

3. Phase 4 (teacher train):
```bash
python scripts/phase4_train_teacher.py --config configs/phase4_teacher.yaml --run-root runs
```
Expected key outputs:
- `models/teacher/loso/<subject>/best.pt` (`scripts/phase4_train_teacher.py:643-647`)
- `results/phase4/teacher_loso_metrics.csv` (`scripts/phase4_train_teacher.py:688-689`)

4. Phase 5 (student baseline train):
```bash
python scripts/phase5_train_student_baseline.py --config configs/phase5_student_baseline.yaml --run-root runs
```
Expected key outputs:
- `models/student_baseline/loso/<subject>/best.pt` (`scripts/phase5_train_student_baseline.py:550-554`)
- `results/phase5/student_baseline_loso_metrics.csv` (`scripts/phase5_train_student_baseline.py:582-583`)

## How To Reproduce KD (Phase 6)
```bash
python scripts/phase6_train_student_distilled.py --config configs/phase6_student_distilled.yaml --run-root runs
```
Notes:
- Current config has `compact_sweep` entries (`configs/phase6_student_distilled.yaml:132-134`), so this run produces sub-runs under one parent run dir (`scripts/phase6_train_student_distilled.py:1314-1375`).
- KD defaults are `alpha=0.6`, `temperature=1.0`, `beta=0.1`, cached teacher outputs (`configs/phase6_student_distilled.yaml:88-95`).

Expected key outputs:
- `models/phase6_student_distilled/<run>/<subject>/best.pt` (`scripts/phase6_train_student_distilled.py:1050-1054`)
- `results/phase6/<run>/student_distilled_loso_metrics.csv` (`scripts/phase6_train_student_distilled.py:1147-1148`)
- `data/processed/phase6/teacher_cache/<subject>/*.npz` when `cache_mode: cached` (`scripts/phase6_train_student_distilled.py:951-983`)

## How To Reproduce Robustness / Noise Evaluation (Phase 7)
```bash
python scripts/phase7_evaluate_robustness.py --config configs/phase7_eval_robustness.yaml --run-root runs
```
Expected key outputs:
- `runs/<date>/phase7_evaluate_robustness_*/tables/clean_metrics_by_fold.csv` (`scripts/phase7_evaluate_robustness.py:759-761`)
- `runs/<date>/phase7_evaluate_robustness_*/tables/robustness_summary.csv` (`scripts/phase7_evaluate_robustness.py:815-817`)
- `runs/<date>/phase7_evaluate_robustness_*/tables/paired_stats_rmse.csv` (`scripts/phase7_evaluate_robustness.py:847-848`)
- `runs/<date>/phase7_evaluate_robustness_*/phase7_report.md` (`scripts/phase7_evaluate_robustness.py:888-931`)

## Most Recent Recorded Metrics (for sanity checks)
- Phase 2: `processed_trials=54`, `windows_total=28316` (`runs/2026-02-05/phase2_preprocess_184833/metrics.json:5-8`)
- Phase 4: `mean_rmse=0.1595` (`runs/2026-02-05/phase4_train_teacher_184944/metrics.json:3`)
- Phase 5: `mean_rmse=0.4893` (`runs/2026-02-05/phase5_train_student_baseline_231222/metrics.json:3`)
- Phase 6 compact 250k: `mean_rmse=0.4061`, `student_total_params=234055` (`runs/2026-02-19/phase6_train_student_distilled_102007/phase6_compact_kd_compact_250k_simple/metrics.json:10`, `runs/2026-02-19/phase6_train_student_distilled_102007/phase6_compact_kd_compact_250k_simple/metrics.json:18`)
- Phase 7: `mean_rmse_kd=7.3068`, `mean_rmse_baseline=8.8498`, `p=0.00233` (`runs/2026-02-21/phase7_evaluate_robustness_115140/metrics.json:2-7`)

## Optional Entrypoint Wrapper
Equivalent wrapper form:
```bash
python run_experiment.py --config configs/phase7_eval_robustness.yaml --phase phase7 --run-root runs
```
Dispatch behavior evidence: `run_experiment.py:42-49`, `run_experiment.py:53-68`.
