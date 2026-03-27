# GAITKD Pipeline (Repository-Traced)

## Overview
This repository implements a phase-based pipeline where raw GAITEX files are audited (Phase 1), transformed into aligned fixed windows (Phase 2), then used for LOSO teacher training (Phase 4), student baseline training (Phase 5), KD training (Phase 6), and robustness evaluation (Phase 7), with additional post-hoc interpretability (Phase 8) and deployment/latency analysis (Phase 9). Entrypoints are phase scripts executed directly or via `run_experiment.py` script dispatch (`run_experiment.py:11-21`, `run_experiment.py:53-68`).

## Entry Points
| Entrypoint | Purpose | Main Output Artifacts | Evidence |
|---|---|---|---|
| `run_experiment.py` | Maps phase key to script and forwards `--config/--run-root/--run-name/--eval-only`. | Delegated phase run. | `run_experiment.py:11-21`, `run_experiment.py:32-68` |
| `scripts/phase1_dataset_audit.py` | Scans raw `data_root`, builds trial/file index and audit report. | `reports/phase1/dataset_index.json`, `dataset_summary.csv`, run `metrics.json`. | `scripts/phase1_dataset_audit.py:200-247`, `scripts/phase1_dataset_audit.py:1060-1063`, `scripts/phase1_dataset_audit.py:1301-1309` |
| `scripts/phase2_preprocess.py` | Reads Phase 1 index, aligns/resamples/windows data, writes NPZ + manifest. | `data/processed/phase2/windows/*.npz`, `manifests/windows_manifest.csv`, `label_map.json`. | `scripts/phase2_preprocess.py:471-483`, `scripts/phase2_preprocess.py:745-823`, `scripts/phase2_preprocess.py:863-870` |
| `scripts/phase3_opensim_augment.py` | Validation scaffold only (no augmentation execution). | input summary/report; placeholder contract. | `scripts/phase3_opensim_augment.py:116-123`, `scripts/phase3_opensim_augment.py:218-223` |
| `scripts/phase4_train_teacher.py` | LOSO teacher training/eval. | `models/teacher/loso/<subject>/best.pt`, `results/phase4/teacher_loso_metrics.csv`. | `scripts/phase4_train_teacher.py:553-566`, `scripts/phase4_train_teacher.py:640-647`, `scripts/phase4_train_teacher.py:688-689` |
| `scripts/phase5_train_student_baseline.py` | LOSO IMU student baseline. | `models/student_baseline/loso/<subject>/best.pt`, `results/phase5/student_baseline_loso_metrics.csv`. | `scripts/phase5_train_student_baseline.py:512-523`, `scripts/phase5_train_student_baseline.py:547-554`, `scripts/phase5_train_student_baseline.py:582-583` |
| `scripts/phase6_train_student_distilled.py` | LOSO student KD with teacher outputs (cached/on-the-fly), optional sweeps. | `models/phase6_student_distilled/<run>/<subject>/best.pt`, `results/phase6/<run>/student_distilled_loso_metrics.csv`. | `scripts/phase6_train_student_distilled.py:681-699`, `scripts/phase6_train_student_distilled.py:951-983`, `scripts/phase6_train_student_distilled.py:994-1003`, `scripts/phase6_train_student_distilled.py:1147-1148` |
| `scripts/phase7_evaluate_robustness.py` | Eval-only clean + perturbation robustness + paired stats. | run `tables/clean_summary.csv`, `robustness_summary.csv`, `paired_stats_rmse.csv`. | `scripts/phase7_evaluate_robustness.py:758-790`, `scripts/phase7_evaluate_robustness.py:792-817`, `scripts/phase7_evaluate_robustness.py:823-848` |
| `scripts/phase8_interpretability.py` | IG/occlusion attribution over KD/baseline checkpoints. | run attribution tables and plots. | `scripts/phase8_interpretability.py:331-338`, `scripts/phase8_interpretability.py:532-542`, `scripts/phase8_interpretability.py:650-658` |
| `scripts/phase9_efficiency_deployment.py` | Latency/footprint/deployment feasibility analysis. | run `tables/efficiency_summary.csv`, `latency_raw.csv`, report/plot. | `scripts/phase9_efficiency_deployment.py:385-389`, `scripts/phase9_efficiency_deployment.py:438-479`, `scripts/phase9_efficiency_deployment.py:486-499` |

## Config System (How Params Flow)
1. CLI reads `--config` in each phase script (`scripts/phase2_preprocess.py:427-434`, `scripts/phase4_train_teacher.py:363-372`, `scripts/phase6_train_student_distilled.py:1298-1307`, `scripts/phase7_evaluate_robustness.py:979-987`).
2. YAML is loaded into dict (`load_yaml_config`) and used directly throughout script logic (`scripts/phase2_preprocess.py:138-143`, `scripts/phase4_train_teacher.py:49-53`, `scripts/phase6_train_student_distilled.py:59-63`).
3. Run tracking snapshots config and command per run (`src/gaitkd/run_tracking.py:45-54`, `src/gaitkd/run_tracking.py:57-63`).
4. Distillation can override config dynamically for sweeps (`scripts/phase6_train_student_distilled.py:689-692`, `scripts/phase6_train_student_distilled.py:1377-1398`).

## Data Contract
### Input Schema (to Phase 2)
- Phase 2 consumes Phase 1 index JSON (`phase1_index_json`) and raw files under `data_root` (`scripts/phase2_preprocess.py:471-478`, `configs/phase2.yaml:1-2`).
- Trial file selection is heuristic+rules (IMU/angles/labels substrings/extensions/prefixes) (`scripts/phase2_preprocess.py:580-599`, `scripts/phase2_preprocess.py:529-535`, `configs/phase2.yaml:31-33`, `configs/phase2.yaml:63-68`).

### Window NPZ Output Schema (Phase 2 -> Training)
- Each saved window includes arrays: `imu`, `angles`, `time` and metadata in `__meta__` (`src/gaitkd/dataset.py:11-23`, `scripts/phase2_preprocess.py:772-798`).
- Manifest rows store path and dimensions (`n_samples`, `n_imu_channels`, `n_joints`) plus subject/trial/task metadata (`scripts/phase2_preprocess.py:799-823`).
- Manifest confirms per-window shape metadata `n_samples=200`, `n_imu_channels=36`, `n_joints=7` (`data/processed/phase2/manifests/windows_manifest.csv:1-3`).

### Model I/O Schema
- Teacher input: `angles` tensor `(B,T,J)` and output `(B,T,J)` (`src/gaitkd/models/teacher.py:74-87`).
- Student input: `imu` tensor `(B,T,C)` and output `(B,T,J)` (`src/gaitkd/models/student.py:161-172`).
- Robustness evaluation explicitly runs teacher on `TensorDataset(Y_test, Y_test)` (angles→angles context model) (`scripts/phase7_evaluate_robustness.py:551`, `scripts/phase7_evaluate_robustness.py:930-931`).

## Data Ingestion & Splits
- Phase 1 builds `dataset_index.json` by scanning `data_root/<subject>/<trial>/...` and storing relative file lists (`scripts/phase1_dataset_audit.py:200-247`, `scripts/phase1_dataset_audit.py:1060-1063`).
- Phase 2 builds `TrialSpec` from that index and filters tasks (`NG/GWO/RGS` allowlist, `RD` excluded) (`scripts/phase2_preprocess.py:163-183`, `scripts/phase2_preprocess.py:106-135`, `configs/phase2.yaml:18-19`).
- LOSO split logic: held-out subject vs all others (`src/gaitkd/data.py:91-99` and local equivalents in phase 5/6/7 at `scripts/phase5_train_student_baseline.py:88-90`, `scripts/phase6_train_student_distilled.py:99-101`, `scripts/phase7_evaluate_robustness.py:91-93`).
- Additional val split:
  - Phase 4: random 10% from training windows (`scripts/phase4_train_teacher.py:447-450`).
  - Phase 5/6: first training subject used as validation subject (`scripts/phase5_train_student_baseline.py:437-442`, `scripts/phase6_train_student_distilled.py:811-816`).

## Preprocessing
- Time normalization and detection: `standardise_time_column` (`src/gaitkd/io.py:145-157`).
- Alignment/trim by overlap + offset thresholds (`src/gaitkd/preprocess.py:45-91`; called at `scripts/phase2_preprocess.py:635-644`).
- Resampling to fixed Hz via interpolation (`src/gaitkd/preprocess.py:94-120`; called at `scripts/phase2_preprocess.py:649-650`).
- Optional Butterworth lowpass (`src/gaitkd/preprocess.py:135-143`; called at `scripts/phase2_preprocess.py:652-659`).
- IMU channel selection modes (`auto/strict/permissive`) and modality matching (`src/gaitkd/io.py:273-352`; called at `scripts/phase2_preprocess.py:661-667`).
- Normalization modes (`none/zscore/robust`) and scopes (`trial/subject/global`) (`src/gaitkd/preprocess.py:146-169`; `scripts/phase2_preprocess.py:734-743`).

## Windowing
- Fixed window logic: `win=round(window_seconds*fs)`, `hop=round(hop_seconds*fs)`, optional pad/drop incomplete (`src/gaitkd/segment.py:21-72`).
- Configured values in Phase 2: `window_seconds=2.0`, `hop_seconds=0.5`, `resample_hz=100`, `min_window_seconds=1.5` (`configs/phase2.yaml:21`, `configs/phase2.yaml:45-48`).
- Therefore expected default samples: `T=200`, `S=50` (confirmed in Phase 9 run metrics: `window_length_samples=200`, `stride_samples=50`) (`runs/2026-02-28/phase9_efficiency_deployment_125008/metrics.json:10-11`).

## Models (Teacher / Student / KD) + Losses
### Teacher
- Class: `TeacherModel` (`src/gaitkd/models/teacher.py:37-91`).
- Architecture: stacked TCN blocks + BiLSTM + linear regression head (`src/gaitkd/models/teacher.py:49-65`).
- Config default: TCN channels `[64,64,128]`, BiLSTM hidden `128` (`configs/phase4_teacher.yaml:33-39`).

### Student Baseline
- Class: `StudentModel` (`src/gaitkd/models/student.py:104-189`).
- Architecture: configurable TCN conv type (`standard/grouped/depthwise_separable`) + configurable RNN (`bilstm/bigru/gru`) (`src/gaitkd/models/student.py:65-80`, `src/gaitkd/models/student.py:133-148`).
- Baseline default: TCN `[32,32,64]`, BiLSTM hidden `64` bidirectional (`configs/phase5_student_baseline.yaml:22-29`).

### Distilled Student (Phase 6)
- Uses same `StudentModel` with capacity presets and optional parameter-budget search (`scripts/phase6_train_student_distilled.py:487-500`, `scripts/phase6_train_student_distilled.py:540-587`).
- Distillation loss: `(1-alpha)*hard + alpha*T^2*soft + beta*smooth` (`src/gaitkd/distillation.py:61-69`).
- KD defaults: `alpha=0.6`, `temperature=1.0`, `beta=0.1`, `cache_mode=cached` (`configs/phase6_student_distilled.yaml:88-95`).

## Training Loop
- Optimizer for phases 4/5/6: Adam (`scripts/phase4_train_teacher.py:562-566`, `scripts/phase5_train_student_baseline.py:522`, `scripts/phase6_train_student_distilled.py:995`).
- Losses:
  - Phase 4 teacher: MSE (or SmoothL1 by config) (`scripts/phase4_train_teacher.py:561`).
  - Phase 5 baseline: MSE (`scripts/phase5_train_student_baseline.py:521`).
  - Phase 6 KD: `DistillationLoss` (`scripts/phase6_train_student_distilled.py:994`).
- Early stopping + best checkpoint by validation RMSE (all train phases) (`scripts/phase4_train_teacher.py:640-651`, `scripts/phase5_train_student_baseline.py:547-558`, `scripts/phase6_train_student_distilled.py:1047-1059`).
- Gradient clipping supported in train loops (`scripts/phase4_train_teacher.py:119-130`, `scripts/phase5_train_student_baseline.py:147-158`, `scripts/phase6_train_student_distilled.py:189-200`).
- AMP device handling (`scripts/phase4_train_teacher.py:79-87`, `scripts/phase5_train_student_baseline.py:78-85`, `scripts/phase6_train_student_distilled.py:89-96`).

## Evaluation & Metrics
- Core metric implementations:
  - RMSE / RMSE-per-joint / R2 in `src/gaitkd/eval.py:8-20`.
  - Additional Phase 7 metrics: MAE, per-joint R2, error percentiles, peak/ROM errors (`scripts/phase7_evaluate_robustness.py:239-279`).
- Metric aggregation outputs:
  - Phase 4/5/6 fold CSV in results dir (`scripts/phase4_train_teacher.py:688-689`, `scripts/phase5_train_student_baseline.py:582-583`, `scripts/phase6_train_student_distilled.py:1147-1148`).
  - Phase 7 clean and robustness summaries (`scripts/phase7_evaluate_robustness.py:758-790`, `scripts/phase7_evaluate_robustness.py:815-817`).
- Paired KD-vs-baseline statistics (bootstrap CI + Wilcoxon/t-test) in Phase 7 (`scripts/phase7_evaluate_robustness.py:823-835`, `scripts/phase7_evaluate_robustness.py:847-848`).

## Robustness / Noise
- Perturbation implementations live in `src/gaitkd/robustness.py` (gaussian noise, quaternion jitter/session bias/drift/quantization, bias, drift, axis rotation, dropout) (`src/gaitkd/robustness.py:107-126`, `src/gaitkd/robustness.py:129-224`, `src/gaitkd/robustness.py:227-355`).
- Phase 7 injects perturbations into IMU input, optionally before fold normalization (`scripts/phase7_evaluate_robustness.py:450`, `scripts/phase7_evaluate_robustness.py:639-644`).
- Configured perturbation grid in `configs/phase7_eval_robustness.yaml:99-120`.

## Artifacts & Reporting
- Run tracking standard artifacts: `command.txt`, `config_snapshot.*`, `git_commit.txt`, `metrics.json` (`src/gaitkd/run_tracking.py:45-87`).
- Phase reports: `phase4_teacher_report.md`, `phase5_student_baseline_report.md`, `phase6_student_distilled_report.md`, `phase7_report.md` (`scripts/phase4_train_teacher.py:728-753`, `scripts/phase5_train_student_baseline.py:609-627`, `scripts/phase6_train_student_distilled.py:1180-1203`, `scripts/phase7_evaluate_robustness.py:888-931`).
- Plot/table outputs written into both fixed report/result dirs and run-local dirs (`scripts/phase4_train_teacher.py:697-711`, `scripts/phase5_train_student_baseline.py:592-607`, `scripts/phase6_train_student_distilled.py:1160-1178`, `scripts/phase7_evaluate_robustness.py:855-882`).

## Reproducibility Checklist
- Deterministic seeds set in train/eval phases (`scripts/phase2_preprocess.py:494-495`, `scripts/phase4_train_teacher.py:424-426`, `scripts/phase5_train_student_baseline.py:422-424`, `scripts/phase6_train_student_distilled.py:746-748`, `scripts/phase7_evaluate_robustness.py:437-439`).
- Run command + config snapshot automatically persisted (`src/gaitkd/run_tracking.py:45-63`).
- Checkpoint target-joint compatibility enforced before load (`scripts/phase4_train_teacher.py:310-327`, `scripts/phase5_train_student_baseline.py:336-352`, `scripts/phase6_train_student_distilled.py:421-438`, `scripts/phase7_evaluate_robustness.py:178-195`).
- Known non-implemented branch: Phase 3 augmentation is scaffold-only (`scripts/phase3_opensim_augment.py:116-123`, `scripts/phase3_opensim_augment.py:222`).

### Single Source Of Truth (Critical Constants)
| Constant | Source of Truth | Value (current) |
|---|---|---|
| Sampling rate | `configs/phase2.yaml:21` | `100 Hz` |
| Window length | `configs/phase2.yaml:45` | `2.0 s` (`200` samples at 100 Hz) |
| Stride / hop | `configs/phase2.yaml:46` | `0.5 s` (`50` samples) |
| Min window | `configs/phase2.yaml:47` | `1.5 s` |
| Fold split seed | `configs/phase4_teacher.yaml:18`, `configs/phase5_student_baseline.yaml:17`, `configs/phase6_student_distilled.yaml:17`, `configs/phase7_eval_robustness.yaml:16` | `42` |
| Target joints list | `configs/phase2.yaml:16` (and mirrored in phase4/5/6/7 configs) | 7 joints |
| Teacher dims | `configs/phase4_teacher.yaml:33-39` | TCN `[64,64,128]`, hidden `128` |
| Baseline student dims | `configs/phase5_student_baseline.yaml:22-29` | TCN `[32,32,64]`, hidden `64`, BiLSTM |
| KD defaults (`alpha`,`T`,`beta`) | `configs/phase6_student_distilled.yaml:88-90` | `0.6`, `1.0`, `0.1` |
| KD cache mode | `configs/phase6_student_distilled.yaml:93` | `cached` |
| Robustness perturbation levels | `configs/phase7_eval_robustness.yaml:99-120` | Quaternion + gaussian/bias/drift/rotation/dropout grids |
| Teacher cache key components | `src/gaitkd/distillation.py:174-187` | ckpt hash + joints + normalization spec |

## Appendix: File-to-Responsibility Map
- `scripts/phase1_dataset_audit.py`: raw-data inventory and index generation.
- `scripts/phase2_preprocess.py`: true preprocessing/windowing pipeline.
- `src/gaitkd/io.py`: table/label parsing + IMU channel selection.
- `src/gaitkd/preprocess.py`: align/resample/filter/normalize transforms.
- `src/gaitkd/segment.py`: fixed-window generator + window labeling.
- `src/gaitkd/dataset.py`: NPZ write + manifest write helpers.
- `scripts/phase4_train_teacher.py`: teacher LOSO training + eval.
- `scripts/phase5_train_student_baseline.py`: baseline LOSO training + eval.
- `src/gaitkd/models/teacher.py`, `src/gaitkd/models/student.py`: model definitions.
- `src/gaitkd/distillation.py`, `scripts/phase6_train_student_distilled.py`: KD loss + KD training/control flow.
- `src/gaitkd/robustness.py`, `scripts/phase7_evaluate_robustness.py`: perturbation transforms + robustness experiment.
- `src/gaitkd/eval.py`, `src/gaitkd/stats.py`: metrics and paired stats.
- `scripts/phase8_interpretability.py`, `src/gaitkd/interpretability.py`, `src/gaitkd/plotting_interpretability.py`: attribution analyses.
- `scripts/phase9_efficiency_deployment.py`, `src/gaitkd/efficiency.py`: latency/footprint/deployment metrics.
