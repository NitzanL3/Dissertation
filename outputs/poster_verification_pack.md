# Poster Verification Pack

## 1. Executive summary

This repository contains a coherent end-to-end pipeline for IMU-based lower-limb joint-angle estimation with phases for dataset audit, preprocessing, teacher training, IMU baseline training, knowledge distillation, robustness evaluation, interpretability, and efficiency benchmarking.

The strongest internal evidence for poster verification comes from:
- Phase configs and source code that define the actual pipeline
- Phase 1-2 reports and the Phase 2 manifest
- Locked run artifacts under `runs/2026-02-*` and `runs/2026-03-*`
- Result CSVs under `results/phase4`, `results/phase5`, `results/phase6`
- The four-model comparison outputs under `outputs/four_model_rmse_comparison`

Main verified high-confidence facts:
- Final processed dataset used for modeling: `18` subjects, `54` trials, tasks `NG`, `GWO`, `RGS`, `28,316` windows
- Input representation for the final trained student models: quaternion-only IMU windows with shape `(200, 36)`
- Targets: `7` joint-angle trajectories with shape `(200, 7)`
- Sampling/windowing: `100 Hz`, `2.0 s` windows, `0.5 s` hop
- Teacher is an angle-to-angle model, not an IMU model
- Distillation uses hard MSE + soft MSE to frozen teacher outputs + optional temporal smoothness loss
- Phase 7 metrics are computed after de-normalizing predictions back to degrees
- Phase 9 deployment numbers are measured on a macOS ARM CPU, not on Raspberry Pi 4

Main ambiguities / risks for poster claims:
- No poster `.tex` or dissertation source text was found in the repo; verification is against internal project evidence only
- The repo does not establish a single exact formal project title
- The exact public dataset name/source/version is not pinned down; `GAITEX-style` is used, but this is not a definitive dataset citation
- There is no single unambiguous “final KD model” for all poster sections:
  - downstream robustness/interpretability use the `250k` model
  - best clean LOSO RMSE comes from the later `550k` model
  - a later comparison doc recommends `450k` as the best overall balance
- A poster-facing internal doc contains at least one factual error: it says `200k BiGRU` beats `250k GRU` on clean LOSO, but the actual Phase 6 metrics show the opposite

## 2. Most reliable files to use for verification

Highest-authority implementation/config files:
- `configs/phase2.yaml`
- `configs/phase4_teacher.yaml`
- `configs/phase5_student_baseline.yaml`
- `configs/phase6_student_distilled.yaml`
- `configs/phase7_eval_robustness.yaml`
- `configs/phase9_efficiency_deployment.yaml`
- `scripts/phase2_preprocess.py`
- `scripts/phase6_train_student_distilled.py`
- `scripts/phase7_evaluate_robustness.py`
- `scripts/phase8_interpretability.py`
- `scripts/phase9_efficiency_deployment.py`
- `src/gaitkd/models/student.py`
- `src/gaitkd/models/teacher.py`
- `src/gaitkd/distillation.py`

Highest-authority dataset/result artifacts:
- `data/processed/phase2/manifests/windows_manifest.csv`
- `data/processed/phase2/manifests/imu_selection.json`
- `reports/phase1/phase1_dataset_report.md`
- `reports/phase2/phase2_preprocessing_report.md`
- `results/phase4/teacher_loso_metrics.csv`
- `results/phase5/student_baseline_loso_metrics.csv`
- `results/phase6/phase6_compact_kd_compact_200k_simple/student_distilled_loso_metrics.csv`
- `results/phase6/phase6_compact_kd_compact_250k_simple/student_distilled_loso_metrics.csv`
- `results/phase6/phase6_450k_full_single_run/student_distilled_loso_metrics.csv`
- `results/phase6/phase6_compact_kd_compact_550k_est/student_distilled_loso_metrics.csv`
- `runs/2026-03-15/phase7_450k_bigru/tables/clean_summary.csv`
- `runs/2026-03-15/phase7_450k_bigru/tables/robustness_summary.csv`
- `runs/2026-02-21/phase7_evaluate_robustness_115140/tables/clean_summary.csv`
- `runs/2026-02-21/phase8_interpretability_153009/tables/attribution_summary.csv`
- `runs/2026-02-21/phase8_interpretability_153009/tables/attribution_by_joint.csv`
- `runs/2026-03-15/phase9_250k_gru/tables/efficiency_summary.csv`
- `runs/2026-03-15/phase9_450k_bigru_full/tables/efficiency_summary.csv`
- `runs/2026-03-07/phase9_efficiency_kd_compact_550k_est/tables/efficiency_summary.csv`
- `outputs/four_model_rmse_comparison/overall_rmse_summary.csv`
- `outputs/four_model_rmse_comparison/overall_rmse_summary_with_baseline.csv`
- `outputs/four_model_rmse_comparison/per_subject_rmse_comparison.csv`

Useful but lower-authority synthesis docs:
- `docs/MODEL_ARCHITECTURE_REPORT.md`
- `docs/THREE_MODEL_RESULTS_COMPARISON_REPORT.md`
- `docs/DESIGN_DECISIONS.md`
- `docs/PROJECT_OVERVIEW.md`

Lower-authority because they contain admitted TODOs, interpretive language, or contradictions.

## 3. Poster verification table

| Poster topic | Candidate claim | Verified value | Evidence file(s) | Confidence | Notes / caveats |
|---|---|---|---|---|---|
| Project identity | Exact project title | No single canonical title found | `docs/PROJECT_OVERVIEW.md`; `docs/THREE_MODEL_RESULTS_COMPARISON_REPORT.md` | Low | Directly evidenced titles are generic/internal: `Project Overview`, `Dissertation Four-Model Results Comparison Report`. Unsupported to claim a single exact dissertation title from repo alone. |
| Project identity | Main aim | Estimate lower-limb joint angles from wearable IMU data with focus on subject generalization | `docs/PROJECT_OVERVIEW.md:3-5`; `scripts/phase6_train_student_distilled.py:2`; `reports/phase2/phase2_preprocessing_report.md:23-26` | High | Directly evidenced. |
| Project identity | Final stated objective | Keep IMU-only accuracy high while reducing student size via knowledge distillation | `docs/PHASE6_KD_OVERVIEW.md`; `src/gaitkd/distillation.py:26-69` | Medium | Objective is evidenced for Phase 6; broader dissertation objective wording is inferred. |
| Dataset and preprocessing | Dataset name | `GAITEX-style dataset` | `docs/PROJECT_OVERVIEW.md:6-10`; `scripts/phase1_dataset_audit.py:2` | Low | Repo does not pin a formal public dataset citation/version. Use external source before naming dataset definitively. |
| Dataset and preprocessing | Subjects discovered vs used | `21` discovered top-level subjects/trials in audit; `18` processed subjects used for modeling | `reports/phase1/phase1_dataset_report.md:34-37`; `reports/phase2/phase2_preprocessing_report.md:10-13`; `configs/phase2.yaml:18-19` | High | Direct contradiction risk if poster says `21 subjects` without clarifying that `18` were used after excluding `RD` and non-modeled entries. |
| Dataset and preprocessing | Number of processed trials | `54` | `reports/phase2/phase2_preprocessing_report.md:10-13`; `data/processed/phase2/manifests/windows_manifest.csv` | High | Directly evidenced. |
| Dataset and preprocessing | Task types used by final models | `NG`, `GWO`, `RGS` | `configs/phase2.yaml:18-19`; `data/processed/phase2/manifests/windows_manifest.csv` | High | `RD` was excluded from processed modeling data. |
| Dataset and preprocessing | Sensor setup | `9` IMU sensor groups, quaternion-only, `36` channels total | `configs/phase2.yaml:28-33`; `data/processed/phase2/manifests/imu_selection.json`; `data/processed/phase2/manifests/windows_manifest.csv` | High | Directly evidenced sensor groups: `XSens_Foot_Left`, `XSens_Foot_Right`, `XSens_Hand_Right`, `XSens_LowerLeg_Left`, `XSens_LowerLeg_Right`, `XSens_Pelvis`, `XSens_Sternum`, `XSens_UpperLeg_Left`, `XSens_UpperLeg_Right`. |
| Dataset and preprocessing | Ground truth source | OpenSim inverse-kinematics joint angles from `.mot` files | `docs/PROJECT_OVERVIEW.md:7-10`; `configs/phase2.yaml:63-65`; `scripts/phase2_preprocess.py:239-265` | High | Directly evidenced. |
| Dataset and preprocessing | Angle units | Degrees for all `54` processed trials | `reports/phase2/phase2_preprocessing_report.md:23-26`; `scripts/phase2_preprocess.py:319-334`; `reports/phase7/phase7_evaluate_robustness_165843/phase7_report.md` | High | Directly evidenced for processed trials via `indegrees_summary`. |
| Dataset and preprocessing | Exact input representation | IMU quaternion windows, shape `(200, 36)` | `configs/phase2.yaml:28-33,43-49`; `docs/MODEL_ARCHITECTURE_REPORT.md:34-35`; `outputs/evidence_bundle/sanity_checks.md` | High | Directly evidenced. |
| Dataset and preprocessing | Sampling rate | `100 Hz` | `configs/phase2.yaml:21`; `reports/phase2/phase2_preprocessing_report.md:3-8` | High | Directly evidenced. |
| Dataset and preprocessing | Window length | `2.0 s` = `200` samples | `configs/phase2.yaml:43-49`; `data/processed/phase2/manifests/windows_manifest.csv`; `scripts/phase9_efficiency_deployment.py:347-366` | High | Directly evidenced. |
| Dataset and preprocessing | Stride / hop | `0.5 s` = `50` samples | `configs/phase2.yaml:43-49`; `scripts/phase9_efficiency_deployment.py:349-353,425-429` | High | Directly evidenced. |
| Dataset and preprocessing | Number of targets | `7` | `configs/phase2.yaml:15-17`; `data/processed/phase2/manifests/windows_manifest.csv`; `reports/phase2/phase2_preprocessing_report.md:23-26` | High | Directly evidenced. |
| Dataset and preprocessing | Exact target joints | `pelvis_tilt`, `hip_flexion_r`, `knee_angle_r`, `ankle_angle_r`, `hip_flexion_l`, `knee_angle_l`, `ankle_angle_l` | `configs/phase2.yaml:15-17`; `configs/phase4_teacher.yaml:7-8`; `configs/phase5_student_baseline.yaml:6-7`; `configs/phase6_student_distilled.yaml:6-7` | High | Directly evidenced. |
| Dataset and preprocessing | Total processed windows | `28,316` | `reports/phase2/phase2_preprocessing_report.md:10-13`; `docs/RESULTS_SUMMARY.md` | High | Directly evidenced. |
| Dataset and preprocessing | Alignment / preprocessing | Standardize time column, trim to overlap, resample, optional filtering, select target joints, save windows | `scripts/phase2_preprocess.py:632-652,715-820`; `src/gaitkd/preprocess.py:45-116` | High | Directly evidenced. |
| Dataset and preprocessing | Normalization used in final modeling | Phase 2 windows saved with `normalise: none`; per-fold train-only z-score normalization applied during Phases 4-8 | `configs/phase2.yaml:26-27`; `configs/phase4_teacher.yaml:10-13`; `configs/phase5_student_baseline.yaml:9-12`; `configs/phase6_student_distilled.yaml:9-12`; `scripts/phase7_evaluate_robustness.py:490-496` | High | Important contradiction: `docs/DESIGN_DECISIONS.md:25-28` still mentions Phase 2 subject-level z-score. That looks outdated. |
| Models | Teacher architecture role | Angle-to-angle temporal regressor | `src/gaitkd/models/teacher.py:37-91`; `docs/MODEL_ARCHITECTURE_REPORT.md:55-75` | High | Directly evidenced. |
| Models | Baseline architecture | TCN `[32,32,64]` + 1-layer BiLSTM h=`64`; input `(200,36)` output `(200,7)` | `configs/phase5_student_baseline.yaml:19-33`; `src/gaitkd/models/student.py:104-176`; `docs/MODEL_ARCHITECTURE_REPORT.md:31-53` | High | Directly evidenced. |
| Models | Teacher architecture | TCN `[64,64,128]` + 1-layer BiLSTM h=`128`; input `(200,7)` output `(200,7)` | `configs/phase4_teacher.yaml:30-49`; `src/gaitkd/models/teacher.py:49-65` | High | Directly evidenced. |
| Models | 200k student architecture | TCN `[48,64,64]` + 1-layer BiGRU h=`96`; `191,975` params | `runs/2026-02-19/phase6_train_student_distilled_102007/tables/param_sanity_check.csv`; `runs/2026-02-19/phase6_train_student_distilled_102007/phase6_compact_kd_compact_200k_simple/metrics.json` | High | Directly evidenced. |
| Models | 250k student architecture | TCN `[64,64,128]` + 1-layer GRU h=`64`, unidirectional; `234,055` params | `runs/2026-02-19/phase6_train_student_distilled_102007/tables/param_sanity_check.csv`; `configs/phase7_eval_robustness.yaml:47-63`; `docs/MODEL_ARCHITECTURE_REPORT.md:84-91` | High | Important: preset name says `bigru`, but actual instantiated config later sets `bidirectional: false`, so poster should call this `GRU`, not `BiGRU`. |
| Models | 450k student architecture | TCN `[64,128,128]` + 1-layer BiGRU h=`96`; `450,887` params | `runs/2026-03-13/phase6_450k_full_single_run/tables/param_sanity_check.csv`; `runs/2026-03-13/phase6_450k_full_single_run/metrics.json` | High | Directly evidenced. |
| Models | 550k student architecture | TCN `[96,128,128]` + 1-layer BiLSTM h=`96`; `546,183` params | `runs/2026-03-07/phase6_compact5_full_run/tables/param_sanity_check.csv`; `runs/2026-03-07/phase6_compact5_full_run/phase6_compact_kd_compact_550k_est/metrics.json` | High | Directly evidenced. |
| Models | Teacher supervision source | Teacher was trained on ground-truth joint angles as both input and target | `src/gaitkd/models/teacher.py:49-65`; `scripts/phase6_train_student_distilled.py:177-179,233-251` | High | Directly evidenced. Teacher is not IMU-based and not using privileged extra modalities beyond angle trajectories. |
| Models | Exact KD loss | `(1-alpha)*MSE(student, truth) + alpha*MSE(student, teacher)*T^2 + beta*MSE(Δstudent, Δteacher)` | `src/gaitkd/distillation.py:55-69`; `configs/phase6_student_distilled.yaml:86-95` | High | Directly evidenced. |
| Models | Teacher frozen during student training | Yes | `src/gaitkd/distillation.py:110-115`; `scripts/phase6_train_student_distilled.py:177-179` | High | Directly evidenced. |
| Models | Baseline/student target compatibility | Baseline and KD students share the same `(200,36)->(200,7)` task and same `7` targets | `configs/phase5_student_baseline.yaml:1-33`; `configs/phase6_student_distilled.yaml:1-59` | High | Directly evidenced. |
| Evaluation protocol | LOSO used | Yes | `configs/phase4_teacher.yaml:15-18`; `configs/phase5_student_baseline.yaml:14-17`; `configs/phase6_student_distilled.yaml:14-17`; `configs/phase7_eval_robustness.yaml:13-16` | High | Directly evidenced. |
| Evaluation protocol | Exact LOSO meaning in this repo | One held-out subject for test, remaining subjects for train; one training subject used for validation in Phase 6 | `scripts/phase6_train_student_distilled.py:99-101`; `docs/PHASE6_KD_OVERVIEW.md` | High | Directly evidenced for Phase 6. |
| Evaluation protocol | Phase 7 clean evaluation setup | Eval-only LOSO loading saved baseline/KD/teacher checkpoints on test windows | `scripts/phase7_evaluate_robustness.py:471-592`; `reports/phase7/phase7_evaluate_robustness_165843/phase7_report.md` | High | Directly evidenced. |
| Evaluation protocol | Robustness perturbations before or after normalization | Before normalization | `configs/phase7_eval_robustness.yaml:88-121`; `scripts/phase7_evaluate_robustness.py:444-450,639-644,690-695,731-735` | High | Directly evidenced. |
| Evaluation protocol | Metrics normalized or de-normalized | Phase 7 metrics are de-normalized back to degrees before RMSE/MAE/R² | `scripts/phase7_evaluate_robustness.py:560-566,648-651,698-701,740-743` | High | Directly evidenced. |
| Evaluation protocol | Final reporting metrics | Clean LOSO uses RMSE and R² in Phase 4-6; Phase 7 adds MAE and paired stats; Phase 8 uses IG + occlusion; Phase 9 uses latency/throughput/size | `results/phase4/teacher_loso_metrics.csv`; `results/phase5/student_baseline_loso_metrics.csv`; `results/phase6/*`; `runs/2026-02-21/phase7_evaluate_robustness_115140/tables/clean_summary.csv`; `reports/phase8/phase8_report.md`; `runs/2026-03-15/phase9_250k_gru/tables/efficiency_summary.csv` | High | Directly evidenced. |
| Final results | Baseline clean LOSO RMSE | `0.4893` mean RMSE | `reports/phase5/phase5_student_baseline_report.md`; `outputs/four_model_rmse_comparison/overall_rmse_summary_with_baseline.csv` | High | Directly evidenced. |
| Final results | Best clean LOSO RMSE among four KD models | `550k BiLSTM`, mean RMSE `0.39097046272622216` | `results/phase6/phase6_compact_kd_compact_550k_est/student_distilled_loso_metrics.csv`; `outputs/four_model_rmse_comparison/overall_rmse_summary.csv` | High | Directly evidenced. |
| Final results | Runner-up clean LOSO RMSE | `450k BiGRU`, mean RMSE `0.39422695752647186` | `results/phase6/phase6_450k_full_single_run/student_distilled_loso_metrics.csv`; `outputs/four_model_rmse_comparison/overall_rmse_summary.csv` | High | Directly evidenced. |
| Final results | Did all KD models beat baseline overall? | Yes, on mean clean LOSO RMSE | `outputs/four_model_rmse_comparison/overall_rmse_summary_with_baseline.csv` | High | Directly evidenced at overall mean level. |
| Final results | Did all KD models beat baseline on every subject? | No | `results/phase5/student_baseline_loso_metrics.csv`; `results/phase6/*/student_distilled_loso_metrics.csv` | High | Directly evidenced. Per-subject improvement counts: `200k` 13/18, `250k` 15/18, `450k` 15/18, `550k` 17/18. |
| Final results | Best robustness clean RMSE | `450k BiGRU`, clean Phase 7 KD RMSE `7.0973` | `runs/2026-03-15/phase7_450k_bigru/tables/clean_summary.csv` | High | Directly evidenced. |
| Final results | Robustness runner-up | `550k BiLSTM`, clean Phase 7 KD RMSE `7.1112` | `runs/2026-03-15/phase7_550k_bilstm/tables/clean_summary.csv` | High | Directly evidenced. |
| Final results | Is `200k` better than `250k` on clean LOSO? | No; `250k` is better (`0.4061` vs `0.4131`) | `outputs/four_model_rmse_comparison/overall_rmse_summary.csv`; `docs/THREE_MODEL_RESULTS_COMPARISON_REPORT.md:25,101` | High | Direct contradiction. The internal comparison doc is wrong on this point. |
| Interpretability | Methods actually run | Integrated Gradients + occlusion sensitivity; permutation importance disabled | `reports/phase8/phase8_report.md`; `src/gaitkd/interpretability.py:61-184` | High | Directly evidenced. |
| Interpretability | Top overall sensor/channel | `XSens_Pelvis` and `XSens_Pelvis_QZ` | `runs/2026-02-21/phase8_interpretability_153009/tables/attribution_summary.csv`; `outputs/evidence_bundle/tables/attribution_top_channels_overall.csv` | High | Directly evidenced. |
| Interpretability | Is “pelvis IMU dominance” supported? | Yes, as a global attribution pattern | `outputs/evidence_bundle/tables/attribution_top_channels_overall.csv`; aggregated `attribution_summary.csv` | High | Directly evidenced as sensitivity/attribution, not causality. |
| Interpretability | Is biomechanical hierarchy directly evidenced? | Partly | `outputs/evidence_bundle/tables/attribution_top_channels_by_joint.csv`; `runs/2026-02-21/phase8_interpretability_153009/tables/attribution_by_joint.csv` | Medium | Directly evidenced that ankle joints emphasize foot/lower-leg channels and hip/pelvis outputs emphasize pelvis/upper-leg channels. Calling this a “biomechanical hierarchy” is an interpretation that should be softened. |
| Deployment / efficiency | Actual measured hardware | macOS ARM CPU, Python `3.11.5`, Torch `2.8.0`, no CUDA | `runs/2026-03-15/phase9_250k_gru/phase9_report.md:21-27`; `runs/2026-03-16/phase9_200k_bigru/phase9_report.md:21-27` | High | Directly evidenced. |
| Deployment / efficiency | Raspberry Pi 4 latency | Not measured in repo | repo-wide search; no matching artifact | High | Unsupported. Any Pi 4 claim would be speculative unless externally benchmarked. |
| Deployment / efficiency | Real-time edge deployment feasible | CPU real-time feasibility is directly justified for the tested macOS ARM CPU and the stride assumption `S=50`; broader edge claims are inferred | `scripts/phase9_efficiency_deployment.py:398-430`; `runs/2026-03-15/phase9_250k_gru/phase9_report.md:34-35` | Medium | Strong for this hardware/profile. Do not generalize to “Raspberry Pi 4” or all edge devices without new measurements. |
| References / citation support | Which claims need external support | Formal dataset name/version, literature framing, any biomechanics theory claim, any Raspberry Pi or edge-hardware claim | repo-wide audit | High | Internal repo alone is insufficient for these. |

## 4. Confirmed final numbers

### 4.1 Final processed dataset

Directly evidenced:
- Subjects used for modeling: `18`
- Trials used for modeling: `54`
- Tasks used for modeling: `18 NG + 18 GWO + 18 RGS`
- Total processed windows: `28,316`
- Window shape: `200 x 36` IMU, `200 x 7` angles
- Sampling rate: `100 Hz`
- Window length: `2.0 s`
- Hop/stride: `0.5 s`

### 4.2 Clean LOSO summary

| Model | Mean RMSE | Mean R² | Params |
|---|---:|---:|---:|
| Baseline IMU | `0.4893323514` | `0.7354133235` | `119,559` |
| 200k BiGRU | `0.4131384616` | `0.7902245135` | `191,975` |
| 250k GRU | `0.4060691910` | `0.7787388597` | `234,055` |
| 450k BiGRU | `0.3942269575` | `0.8071857882` | `450,887` |
| 550k BiLSTM | `0.3909704627` | `0.8053522362` | `546,183` |

Most defensible summary:
- Best clean RMSE: `550k BiLSTM`
- Best clean R²: `450k BiGRU`
- All four KD models beat the baseline on mean RMSE

### 4.3 Robustness clean-summary numbers

| Model | Phase 7 KD clean RMSE | Phase 7 KD clean MAE | Phase 7 KD clean R² |
|---|---:|---:|---:|
| 200k BiGRU | `7.2416531112` | `4.1415769921` | `0.8319017976` |
| 250k GRU | `7.3067543772` | `4.0648122165` | `0.8222304650` |
| 450k BiGRU | `7.0973155366` | `3.9370888935` | `0.8385485206` |
| 550k BiLSTM | `7.1112254196` | `3.9371226894` | `0.8348180988` |

Most defensible summary:
- Best robustness clean RMSE: `450k BiGRU`
- Runner-up: `550k BiLSTM`
- Strongest compact model under this metric: `200k BiGRU`

### 4.4 Interpretability headline numbers/patterns

Directly evidenced overall attribution pattern from the bundled tables:
- Top overall channel: `XSens_Pelvis_QZ`
- Top overall sensor group: `XSens_Pelvis`
- Top quaternion component overall: `QZ`

Directly evidenced joint-wise pattern examples:
- `ankle_angle_l`: strongest channels are `XSens_Foot_Left_QZ`, `XSens_LowerLeg_Left_QZ`
- `ankle_angle_r`: strongest channels are `XSens_Foot_Right_QZ`, `XSens_LowerLeg_Right_QZ`
- `hip_flexion_l`: strongest channel is `XSens_Pelvis_QZ`, followed by left upper-leg/left distal channels

### 4.5 Deployment / efficiency headline numbers

CPU, batch size `1`, measured on macOS ARM CPU:

| Model | Median ms/window | Throughput win/s | Checkpoint MB | ms per second of data (`S=50`) |
|---|---:|---:|---:|---:|
| 200k BiGRU | `4.2267` | `236.59` | `0.7383` | `8.4534` |
| 250k GRU | `2.6191` | `381.81` | `0.8980` | `5.2382` |
| 450k BiGRU | `5.6634` | `176.57` | `1.7260` | `11.3268` |
| 550k BiLSTM | `4.8827` | `204.81` | `2.0895` | `9.7654` |

Most defensible summary:
- Fastest measured student: `250k GRU`
- Smallest checkpoint among compared KD students: `200k BiGRU`
- All four compared students meet the repo’s CPU real-time feasibility criterion for `100 Hz`, `T=200`, `S=50` on this tested machine

## 5. Contradictions and ambiguities

### 5.1 Direct contradictions

1. `200k` vs `250k` clean LOSO
- Contradiction:
  - `docs/THREE_MODEL_RESULTS_COMPARISON_REPORT.md:25` says the `200k BiGRU` improves on the `250k GRU` in clean LOSO
  - `docs/THREE_MODEL_RESULTS_COMPARISON_REPORT.md:101` repeats that `200k BiGRU` is better than `250k GRU` on mean RMSE
- Actual evidence:
  - `outputs/four_model_rmse_comparison/overall_rmse_summary.csv` shows `200k = 0.413138...`, `250k = 0.406069...`
- Judgment:
  - The CSV/result artifacts are more authoritative than the summary writeup
  - Poster should not say `200k` beats `250k` on clean LOSO

2. Phase 2 normalization description
- Contradiction:
  - `docs/DESIGN_DECISIONS.md:25-28` says subject-level z-score normalization was chosen in Phase 2
  - `configs/phase2.yaml:26-27` sets `normalise: "none"` and defers normalization
- Judgment:
  - Config and downstream code are more authoritative
  - Poster should say preprocessing windows were saved unnormalized, then fold-wise train-only z-score normalization was applied during modeling/evaluation

3. Classification head framing
- Potentially misleading:
  - `docs/PROJECT_OVERVIEW.md:4` mentions optional activity labels/classification
  - Actual configs for teacher, baseline, KD, robustness, and efficiency all set classification off
- Judgment:
  - Classification exists in code but was not used in the reported runs
  - Poster should avoid implying classification results were part of the dissertation evaluation unless you have separate evidence

### 5.2 Unresolved ambiguity

1. Which KD model is “the final model”?
- Evidence for `250k`:
  - Used in Phase 7 robustness and Phase 8 interpretability
  - Presented in architecture report as the main downstream dissertation-analysis KD model
- Evidence for `550k`:
  - Best clean LOSO RMSE
  - Explicitly archived in later full Phase 6 run
- Evidence for `450k`:
  - Best robustness clean RMSE
  - Recommended in the four-model comparison report as the best overall balance
- Judgment:
  - There is no single automatically dominant “final” model across all poster sections
  - Poster must choose one framing:
    - compact/downstream-analysis model = `250k`
    - best clean performance = `550k`
    - best overall balance = `450k`

2. Formal dataset identity
- The repo repeatedly implies a GAITEX-type dataset structure, but no definitive dataset citation/version is locked
- Judgment:
  - Do not rely on repo alone for the exact dataset citation

3. Teacher interpretation as “denoiser” or “motion prior”
- Strongly supported by implementation and internal docs
- But not labeled that way in the core training code itself
- Judgment:
  - Safe to say “teacher operates in angle space and provides a temporal prior”
  - Slightly safer than a stronger “denoiser” claim

## 6. Claims that should be rewritten or softened

Rewrite or remove:
- “The 200k BiGRU outperforms the 250k GRU on clean LOSO.”
  - Replace with: “The `250k GRU` is slightly better on clean LOSO RMSE, while the `200k BiGRU` is smaller and slightly better on the Phase 7 clean robustness RMSE.”

- “The project used a [specific public dataset name]” if that name is not separately verified.
  - Replace with: “The repo uses a GAITEX-style wearable-IMU/OpenSim dataset with 18 modeled subjects and 54 processed trials.”

- “Raspberry Pi 4 deployment was demonstrated.”
  - Replace with: “CPU deployment was benchmarked on a macOS ARM machine; Raspberry Pi 4 feasibility was not directly measured in this repo.”

- “Real-time edge deployment is proven.”
  - Replace with: “Real-time feasibility is directly supported for the tested CPU setup at `100 Hz`, `T=200`, `S=50`; broader edge deployment claims should be framed as promising rather than proven.”

- “Interpretability proves biomechanical hierarchy / causal dependence.”
  - Replace with: “Attribution analyses are anatomically plausible and show pelvis-dominant global sensitivity plus distal lower-limb importance for ankle/knee outputs.”

- “The final dissertation model is X” without clarifying the selection criterion.
  - Replace with one explicit criterion:
    - “best clean LOSO model”
    - “main downstream analysis model”
    - “best overall balance model”

## 7. Missing information I should locate manually

- The exact poster source file or draft text you want checked
- The exact dissertation/report title to print on the poster
- The formal dataset citation/name/version and any licensing statement
- Any external references used for biomechanical interpretation claims
- Any external benchmark or hardware evidence if you want to mention Raspberry Pi, embedded ARM, or edge-device deployment beyond the tested macOS ARM CPU
- Any rationale from your supervisor or latest draft explaining whether the poster should center `250k`, `450k`, or `550k`

## 8. Appendix: file-by-file evidence notes

### Core docs

- `docs/PROJECT_OVERVIEW.md`
  - Useful for the broad project aim
  - Not authoritative for dataset naming
  - Mentions classification as optional, which could be misleading for final reported runs

- `docs/DESIGN_DECISIONS.md`
  - Useful for intended rationale
  - Contains outdated normalization wording

- `docs/MODEL_ARCHITECTURE_REPORT.md`
  - Best internal synthesis of architecture and KD-role logic
  - Very useful for distinguishing the teacher from the IMU student
  - Explicitly admits ambiguity about which KD model is “final”

- `docs/THREE_MODEL_RESULTS_COMPARISON_REPORT.md`
  - Useful for high-level comparison framing
  - Not fully reliable for clean LOSO compact-model ranking because it incorrectly says `200k` beats `250k`

### Dataset / preprocessing

- `reports/phase1/phase1_dataset_report.md`
  - Best source for discovered subjects/trials, modality coverage, and example alignment
  - Shows `21` discovered subject/trial roots, but this is not the final modeled dataset

- `reports/phase2/phase2_preprocessing_report.md`
  - Best source for the final processed dataset counts
  - Confirms `54` processed trials, `18` subjects, `28,316` windows, `7` targets, and `indegrees_summary`

- `data/processed/phase2/manifests/windows_manifest.csv`
  - Best artifact for exact final window count, task distribution, sample count, channel count, and target count
  - Confirms `54` subject-trial pairs, `18` subjects, `28,316` windows, `36` channels, `7` joints, `200` samples

- `data/processed/phase2/manifests/imu_selection.json`
  - Best artifact for exact channel names and sensor groups
  - Confirms quaternion-only setup and the `9` sensor groups used

### Model definitions

- `src/gaitkd/models/student.py`
  - Authoritative for student forward shape and how `rnn_type`/`bidirectional` determine GRU vs BiGRU vs BiLSTM

- `src/gaitkd/models/teacher.py`
  - Authoritative for teacher being angle-to-angle and always bidirectional LSTM

- `src/gaitkd/distillation.py`
  - Authoritative for KD loss formula and teacher freezing

### Training / evaluation scripts

- `scripts/phase2_preprocess.py`
  - Authoritative for file selection rules, task filtering, alignment, resampling, target-joint selection, and saved metadata

- `scripts/phase6_train_student_distilled.py`
  - Authoritative for LOSO setup, teacher usage, cached teacher outputs, and distillation training logic

- `scripts/phase7_evaluate_robustness.py`
  - Authoritative for:
    - perturbations applied before normalization
    - train-only fold normalization
    - de-normalization to degrees before metrics
    - Phase 7 clean/robustness metric generation

- `scripts/phase8_interpretability.py`
  - Authoritative for actual interpretability methods and fold/model loading

- `scripts/phase9_efficiency_deployment.py`
  - Authoritative for:
    - benchmarking protocol
    - hardware reporting
    - feasibility calculation
    - confirming that deployment numbers are measured, not estimated

### Key result artifacts

- `results/phase4/teacher_loso_metrics.csv`
  - Authoritative teacher clean LOSO result table

- `results/phase5/student_baseline_loso_metrics.csv`
  - Authoritative baseline clean LOSO result table

- `results/phase6/phase6_compact_kd_compact_200k_simple/student_distilled_loso_metrics.csv`
  - Authoritative clean LOSO result table for `200k`

- `results/phase6/phase6_compact_kd_compact_250k_simple/student_distilled_loso_metrics.csv`
  - Authoritative clean LOSO result table for `250k`

- `results/phase6/phase6_450k_full_single_run/student_distilled_loso_metrics.csv`
  - Authoritative clean LOSO result table for `450k`

- `results/phase6/phase6_compact_kd_compact_550k_est/student_distilled_loso_metrics.csv`
  - Authoritative clean LOSO result table for `550k`

- `runs/2026-02-19/phase6_train_student_distilled_102007/tables/param_sanity_check.csv`
  - Critical for proving the actual 250k architecture is unidirectional GRU after budget search

- `runs/2026-03-13/phase6_450k_full_single_run/tables/param_sanity_check.csv`
  - Critical for the actual `450k` architecture

- `runs/2026-03-07/phase6_compact5_full_run/tables/param_sanity_check.csv`
  - Critical for the actual `550k` architecture

- `runs/2026-02-21/phase7_evaluate_robustness_115140/tables/clean_summary.csv`
  - Authoritative robustness clean-summary table for `250k`

- `runs/2026-03-15/phase7_200k_bigru/tables/clean_summary.csv`
  - Authoritative robustness clean-summary table for `200k`

- `runs/2026-03-15/phase7_450k_bigru/tables/clean_summary.csv`
  - Authoritative robustness clean-summary table for `450k`

- `runs/2026-03-15/phase7_550k_bilstm/tables/clean_summary.csv`
  - Authoritative robustness clean-summary table for `550k`

- `runs/2026-02-21/phase8_interpretability_153009/tables/attribution_summary.csv`
  - Best single source for the downstream-analysis model’s top channels/sensors

- `runs/2026-02-21/phase8_interpretability_153009/tables/attribution_by_joint.csv`
  - Best source for joint-specific attribution evidence

- `outputs/evidence_bundle/tables/attribution_top_channels_overall.csv`
  - Best condensed table for the overall pelvis/QZ dominance claim

- `outputs/evidence_bundle/tables/attribution_top_channels_by_joint.csv`
  - Best condensed table for joint-wise channel hierarchy claims

- `runs/2026-03-15/phase9_250k_gru/tables/efficiency_summary.csv`
  - Best latency table for the fastest measured student

- `runs/2026-03-16/phase9_200k_bigru/tables/efficiency_summary.csv`
  - Best latency table for the smaller compact student

- `runs/2026-03-15/phase9_450k_bigru_full/tables/efficiency_summary.csv`
  - Best latency table for the `450k` model

- `runs/2026-03-07/phase9_efficiency_kd_compact_550k_est/tables/efficiency_summary.csv`
  - Best latency table for the `550k` model

- `runs/2026-03-15/phase9_250k_gru/phase9_report.md`
  - Best human-readable hardware and feasibility summary for the `250k` benchmark

- `outputs/four_model_rmse_comparison/overall_rmse_summary.csv`
  - Best compact combined clean LOSO comparison across the four KD models

- `outputs/four_model_rmse_comparison/overall_rmse_summary_with_baseline.csv`
  - Best compact combined clean LOSO comparison including baseline

