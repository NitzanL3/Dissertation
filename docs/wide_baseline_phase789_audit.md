# Wide Baseline Phase 7/8/9 Audit

## Scope

This note audits what is already available for the retained wide baseline IMU model and what is still missing for phases 7, 8, and 9.

## Retained Wide Baseline Artefacts Already Available

- Architecture/config:
  - `configs/phase5_student_baseline_wide_263k.yaml`
- Fold checkpoints:
  - `models/student_baseline_wide_263k/loso/{heldout_subject}/best.pt`
- Clean LOSO evaluation:
  - `results/phase5_wide_263k/per_subject_metrics.csv`
  - `results/phase5_wide_263k/student_baseline_loso_metrics.csv`
  - `reports/phase5_wide_263k/phase5_student_baseline_report.md`

These artefacts are sufficient to identify the retained wide baseline checkpoint family and confirm that the model exists for all 18 LOSO folds.

## What Is Missing

The retained dissertation evidence for the wide baseline does not yet include:

- Phase 7 robustness outputs
- Phase 8 interpretability outputs
- Phase 9 latency benchmarking outputs

More specifically, the following run-style artefacts do not currently exist for the wide baseline:

- `runs/.../phase7_*` wide-baseline robustness run with `tables/clean_summary.csv` and `tables/robustness_summary.csv`
- `runs/.../phase8_*` wide-baseline interpretability run with `tables/attribution_summary.csv` and `tables/attribution_by_joint.csv`
- `runs/.../phase9_*` wide-baseline efficiency run with `tables/efficiency_summary.csv`

## Retained Pipelines To Reuse

### Phase 7

- Script:
  - `scripts/phase7_evaluate_robustness.py`
- Reference configs:
  - `configs/phase7_eval_robustness.yaml`
  - `configs/phase7_compact_models/phase7_200k_bigru.yaml`
  - `configs/phase7_compact_models/phase7_450k_bigru.yaml`
  - `configs/phase7_compact_models/phase7_550k_bilstm.yaml`
- Expected outputs:
  - `tables/clean_metrics_by_fold.csv`
  - `tables/clean_summary.csv`
  - `tables/per_joint_rmse_by_fold.csv`
  - `tables/robustness_by_fold.csv`
  - `tables/robustness_summary.csv`
  - `tables/paired_stats_rmse.csv`
  - plots under `plots/`
  - `phase7_report.md`

### Phase 8

- Script:
  - `scripts/phase8_interpretability.py`
- Reference configs:
  - `configs/phase8_baseline_lightweight.yaml`
  - `configs/phase8_compact_models/phase8_200k_bigru.yaml`
  - `configs/phase8_compact_models/phase8_450k_bigru.yaml`
  - `configs/phase8_compact_models/phase8_550k_bilstm.yaml`
- Existing multi-model comparison script:
  - `scripts/compare_phase8_baseline_vs_kd.py`
- Expected outputs:
  - `tables/attribution_summary.csv`
  - `tables/attribution_by_joint.csv`
  - `tables/example_windows_index.csv`
  - plots under `plots/`
  - `phase8_report.md`

### Phase 9

- Script:
  - `scripts/phase9_efficiency_deployment.py`
- Reference configs:
  - `configs/phase9_efficiency_deployment.yaml`
  - `configs/phase9_compact_models/phase9_200k_bigru.yaml`
  - `configs/phase9_compact_models/phase9_250k_gru.yaml`
  - `configs/phase9_compact_models/phase9_450k_bigru_full.yaml`
- Expected outputs:
  - `tables/efficiency_summary.csv`
  - `tables/latency_raw.csv`
  - `plots/latency_distribution.png`
  - `phase9_report.md`

## Code/Config Gaps Preventing Direct Wide-Baseline Runs

### Phase 7

The phase 7 script already supports an alternative baseline architecture through config, but there is no retained config that points `checkpoints.baseline_student` at `models/student_baseline_wide_263k/loso/...` or swaps `baseline_model` to the wide architecture.

Additional caveat:

- `scripts/phase7_evaluate_robustness.py` always evaluates both a `baseline_student` and a `distilled_student`.
- Therefore a wide-baseline run can be executed without core logic changes by placing the wide baseline in the `baseline_student` slot and keeping a valid retained KD checkpoint in the required comparison slot.
- Cross-model summaries should extract only the wide-baseline `model=baseline` rows from that run.

### Phase 8

The phase 8 script can already explain a baseline model via `explanation.model_to_explain: baseline`, but there is no retained config for the wide baseline architecture/checkpoint family.

The existing comparison script `scripts/compare_phase8_baseline_vs_kd.py` is hard-coded to the lightweight baseline plus four KD runs. It needs a small extension so a second baseline run can be included without duplicating the pipeline.

### Phase 9

The phase 9 script already supports alternative model architectures through config, but `_build_models(...)` always instantiates `teacher`, `baseline_student`, and `kd_student`. There is no retained config that places the wide baseline in the `baseline_student` slot.

Additional caveat:

- As with phase 7, a wide-baseline phase 9 run can be produced without core logic changes by using the wide baseline as `baseline_student` and keeping a valid retained KD checkpoint in the required `kd_student` slot.
- Cross-model efficiency summaries should extract only the `baseline_student` row from that run.

## Assumptions Needed

1. The retained wide baseline is the checkpoint family produced by:
   - `configs/phase5_student_baseline_wide_263k.yaml`
   - `models/student_baseline_wide_263k/loso/{heldout_subject}/best.pt`
2. For phase 7 and phase 9, the existing scripts are reused unchanged where possible, even though they require a comparison model slot in addition to the baseline slot.
3. When building six-model summaries, only the wide-baseline rows are taken from the new phase 7 and phase 9 runs; the auxiliary KD rows produced by those runs are not treated as new dissertation evidence.
4. The lightweight baseline remains the anchor baseline for “vs baseline” interpretability similarity metrics in `scripts/compare_phase8_baseline_vs_kd.py`; the wide baseline is added as an additional model, not as a replacement anchor.
