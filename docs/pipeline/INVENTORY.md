# Pipeline Inventory (Pipeline-Relevant Files)

## Top-Level Structure
- `configs/`: phase configs (`phase1`..`phase9`).
- `scripts/`: phase entrypoints and analysis builders.
- `src/gaitkd/`: reusable pipeline modules (I/O, preprocess, models, KD, robustness, eval, stats).
- `data/`: raw and processed data.
- `models/`: trained checkpoints.
- `results/`: phase-level aggregate CSVs.
- `reports/`: phase-level markdown + figures.
- `runs/`: per-run tracked artifacts (`command/config/git/metrics/tables/plots`).

## Entrypoints
| File | Category | Purpose | Key Functions/Classes | Called By |
|---|---|---|---|---|
| `run_experiment.py` | orchestration | Dispatch phase key to script path. | `SCRIPT_MAP`, `infer_phase_from_config`, `main` | user CLI |
| `scripts/phase1_dataset_audit.py` | data | Build dataset index + audit. | `build_index`, `pick_example_trials`, `main` | `run_experiment.py` / direct CLI |
| `scripts/phase2_preprocess.py` | preprocess/windowing | Build aligned, windowed NPZ dataset + manifest. | `build_trial_specs`, `filter_trials_by_task`, `main` | `run_experiment.py` / direct CLI |
| `scripts/phase3_opensim_augment.py` | augmentation scaffold | Validate phase2 inputs; augmentation deferred. | `validate_manifest`, `generate_report`, `main` | `run_experiment.py` / direct CLI |
| `scripts/phase4_train_teacher.py` | train loop | LOSO teacher training/evaluation. | `train_one_epoch`, `evaluate_regression`, `main` | `run_experiment.py` / direct CLI |
| `scripts/phase5_train_student_baseline.py` | train loop | LOSO baseline student training/evaluation. | `preload_fold_tensors`, `train_one_epoch`, `main` | `run_experiment.py` / direct CLI |
| `scripts/phase6_train_student_distilled.py` | distillation/train loop | LOSO KD training, grid/compact sweeps. | `run_phase`, `train_one_epoch_distill`, `_apply_param_budget_search`, `main` | `run_experiment.py` / direct CLI |
| `scripts/phase7_evaluate_robustness.py` | eval/robustness | Clean + perturbation eval, paired stats. | `evaluate_model`, `run_phase`, `main` | `run_experiment.py` / direct CLI |
| `scripts/phase8_interpretability.py` | interpretability/reporting | IG/occlusion attribution over fold checkpoints. | `_compute_ig_for_joint`, `main` | `run_experiment.py` / direct CLI |
| `scripts/phase9_efficiency_deployment.py` | efficiency/reporting | Latency/footprint feasibility analysis. | `_build_models`, `_plot_latency_distribution`, `main` | `run_experiment.py` / direct CLI |

## Core Modules
| File | Category | Purpose | Key Functions/Classes | Called By |
|---|---|---|---|---|
| `src/gaitkd/run_tracking.py` | utils | Run dir creation + command/config/git/metrics snapshots. | `build_run_context`, `snapshot_config`, `write_metrics_json` | phases 1-9 scripts |
| `src/gaitkd/io.py` | data/preprocess | Parse raw tables/labels and select IMU columns. | `load_table`, `load_label_file`, `select_imu_columns` | phase1, phase2, imu debug |
| `src/gaitkd/preprocess.py` | preprocess | Align, resample, lowpass, normalization stats/apply. | `align_and_trim`, `resample_to_hz`, `apply_lowpass` | phase2 |
| `src/gaitkd/segment.py` | windowing | Fixed windows + label assignment. | `fixed_windows`, `label_window` | phase2 |
| `src/gaitkd/dataset.py` | datasets | Save window NPZ + write manifest/json. | `save_window_npz`, `write_manifest`, `write_json` | phase2 |
| `src/gaitkd/data.py` | datasets/splits | Runtime dataset class + LOSO split helper. | `WindowDataset`, `loso_splits` | phase4 |
| `src/gaitkd/models/teacher.py` | models | Teacher architecture. | `TeacherModel`, `TCNConfig`, `BiLSTMConfig` | phase4, phase6, phase7, phase9 |
| `src/gaitkd/models/student.py` | models | Student architecture variants + param count. | `StudentModel`, `count_parameters` | phase5, phase6, phase7, phase8, phase9 |
| `src/gaitkd/eval.py` | metrics | RMSE/R2/classification metrics. | `rmse`, `rmse_per_joint`, `r2_score` | phases 4-7 |
| `src/gaitkd/distillation.py` | KD/losses | KD loss, teacher loading, teacher output cache helpers. | `DistillationLoss`, `load_teacher`, `compute_teacher_outputs`, `build_cache_key` | phase6 |
| `src/gaitkd/robustness.py` | robustness | Perturbation transforms over IMU/quaternion signals. | `apply_perturbations`, `infer_channel_groups`, `infer_quat_groups` | phase7 |
| `src/gaitkd/stats.py` | statistics | Bootstrap CI + paired tests. | `bootstrap_ci`, `paired_t_test`, `wilcoxon_signed_rank` | phase7 |
| `src/gaitkd/interpretability.py` | interpretability | IG/occlusion/permutation methods. | `integrated_gradients`, `occlusion_sensitivity`, `summarize_attributions` | phase8 |
| `src/gaitkd/plotting_interpretability.py` | plots | Interpretability plotting primitives. | `plot_channel_importance_bar`, `plot_time_channel_heatmap` | phase8 |
| `src/gaitkd/efficiency.py` | efficiency | Latency benchmark + model footprint/window-stride inference. | `benchmark_latency`, `summarize_latency`, `infer_window_and_stride` | phase9 |

## Configs
| File | Category | Purpose | Called By |
|---|---|---|---|
| `configs/phase1.yaml` | config | Phase 1 scan/audit settings. | phase1 |
| `configs/phase2.yaml` | config | Phase 2 preprocessing/windowing constants + selection rules. | phase2 |
| `configs/phase3.yaml` | config | Phase 3 scaffold settings. | phase3 |
| `configs/phase4_teacher.yaml` | config | Teacher training/eval config. | phase4 |
| `configs/phase5_student_baseline.yaml` | config | Baseline student config. | phase5 |
| `configs/phase6_student_distilled.yaml` | config | KD config (alpha/T/beta/cache/presets/grid/sweeps). | phase6 |
| `configs/phase7_eval_robustness.yaml` | config | Robustness perturbation grid + checkpoints + stats config. | phase7 |
| `configs/phase8_interpretability.yaml` | config | IG/occlusion settings + checkpoint selection. | phase8 |
| `configs/phase9_efficiency_deployment.yaml` | config | Benchmark settings and deployment assumptions. | phase9 |

## Data + Artifacts
| Path | Category | Purpose |
|---|---|---|
| `reports/phase1/dataset_index.json` | data artifact | Phase 1 discovered subject/trial/files index consumed by phase2. |
| `data/processed/phase2/windows/*.npz` | processed dataset | Window tensors and metadata. |
| `data/processed/phase2/manifests/windows_manifest.csv` | processed dataset | Master window manifest consumed by phases 4-9. |
| `data/processed/phase2/manifests/label_map.json` | processed dataset | Label mapping generated in phase2. |
| `models/teacher/loso/*/best.pt` | checkpoints | Teacher fold checkpoints. |
| `models/student_baseline/loso/*/best.pt` | checkpoints | Baseline student fold checkpoints. |
| `models/phase6_student_distilled/<run>/*/best.pt` | checkpoints | Distilled student fold checkpoints. |
| `results/phase4/teacher_loso_metrics.csv` | eval artifact | Teacher per-fold metrics. |
| `results/phase5/student_baseline_loso_metrics.csv` | eval artifact | Baseline student per-fold metrics. |
| `results/phase6/*/student_distilled_loso_metrics.csv` | eval artifact | Distilled student per-fold metrics by run variant. |
| `runs/<date>/<run_name>/...` | run artifacts | Ground-truth command/config snapshots, metrics JSON, tables, plots, logs. |

## Ground-Truth Recent Runs (Observed)
- Phase 2 latest with metrics: `runs/2026-02-05/phase2_preprocess_184833`.
- Phase 4 latest with metrics: `runs/2026-02-05/phase4_train_teacher_184944`.
- Phase 5 latest with metrics: `runs/2026-02-05/phase5_train_student_baseline_231222`.
- Phase 6 latest with metrics: `runs/2026-02-19/phase6_train_student_distilled_102007/phase6_compact_kd_compact_250k_simple`.
- Phase 7 latest with metrics: `runs/2026-02-21/phase7_evaluate_robustness_115140`.
- Phase 8 latest with metrics: `runs/2026-02-21/phase8_interpretability_153009`.
- Phase 9 latest with metrics: `runs/2026-02-28/phase9_efficiency_deployment_125008`.
