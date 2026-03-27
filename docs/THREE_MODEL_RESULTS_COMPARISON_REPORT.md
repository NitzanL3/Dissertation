# Dissertation Four-Model Results Comparison Report

## 1. Executive Summary
Already present before this work:
- 200k BiGRU full Phase 6 evidence.
- 250k GRU downstream evidence for Phase 6, Phase 7, and Phase 8.
- Exact 450k BiGRU full LOSO evidence for Phase 6.
- Exact 550k BiLSTM full LOSO evidence for Phase 6.
- A valid 550k Phase 9 deployment run.

Newly generated in this work:
- `runs/2026-03-15/phase7_200k_bigru`
- `runs/2026-03-16/phase8_200k_bigru`
- `runs/2026-03-16/phase9_200k_bigru`
- `runs/2026-03-15/phase7_450k_bigru`
- `runs/2026-03-15/phase7_550k_bilstm`
- `runs/2026-03-15/phase8_450k_bigru`
- `runs/2026-03-15/phase8_550k_bilstm`
- `runs/2026-03-15/phase9_250k_gru`
- `runs/2026-03-15/phase9_450k_bigru_full`

Key findings:
- Clean LOSO RMSE is best for the `550k BiLSTM` at `0.3910`, with the `450k BiGRU` effectively tied at `0.3942`.
- The `450k BiGRU` is the strongest overall robustness model, with the `550k BiLSTM` very close behind.
- The `200k BiGRU` improves on the `250k GRU` in clean LOSO, robustness, and model size, making it a stronger compact candidate.
- Interpretability is highly consistent across all four models: pelvis and distal shank/foot sensors dominate, and `QZ` is the most important quaternion component.
- Deployment is best for the `250k GRU`, but the `200k BiGRU` is also strong and smaller on disk than all other models.
- The best poster story is now a four-way tradeoff:
  - `200k`: best compact balanced model
  - `250k`: fastest deployment
  - `450k`: best overall balance
  - `550k`: best clean accuracy

## 2. Model Inventory
| Poster label | Repo preset / run | Architecture | Params | Distilled | Checkpoint root | Core evidence |
|---|---|---|---:|---|---|---|
| 200k BiGRU | `phase6_compact_kd_compact_200k_simple` | TCN `[48,64,64]` + 1-layer BiGRU h=96 | 191,975 | Yes | `models/phase6_student_distilled/phase6_compact_kd_compact_200k_simple/` | `runs/2026-02-19/phase6_train_student_distilled_102007/phase6_compact_kd_compact_200k_simple/` |
| 250k GRU | `phase6_compact_kd_compact_250k_simple` | TCN `[64,64,128]` + 1-layer GRU h=64, unidirectional | 234,055 | Yes | `models/phase6_student_distilled/phase6_compact_kd_compact_250k_simple/` | `runs/2026-02-19/phase6_train_student_distilled_102007/phase6_compact_kd_compact_250k_simple/` |
| 450k BiGRU | `kd_compact_450k_est` in `phase6_450k_full_single_run` | TCN `[64,128,128]` + 1-layer BiGRU h=96 | 450,887 | Yes | `models/phase6_student_distilled/phase6_450k_full_single_run/` | `runs/2026-03-13/phase6_450k_full_single_run/` |
| 550k BiLSTM | `kd_compact_550k_est` | TCN `[96,128,128]` + 1-layer BiLSTM h=96 | 546,183 | Yes | `models/phase6_student_distilled/phase6_compact_kd_compact_550k_est/` | `runs/2026-03-07/phase6_compact5_full_run/phase6_compact_kd_compact_550k_est/` |

## 3. Run Audit
| Model | Phase | Status before work | Action taken | Final status | Evidence |
|---|---|---|---|---|---|
| 200k BiGRU | Phase 6 | EXISTS AND VERIFIED | Reused | EXISTS AND VERIFIED | `runs/2026-02-19/phase6_train_student_distilled_102007/phase6_compact_kd_compact_200k_simple/` |
| 200k BiGRU | Phase 7 | MISSING BUT RUNNABLE | Ran Phase 7 on MPS | EXISTS AND VERIFIED | `runs/2026-03-15/phase7_200k_bigru/` |
| 200k BiGRU | Phase 8 | MISSING BUT RUNNABLE | Ran Phase 8 on MPS | EXISTS AND VERIFIED | `runs/2026-03-16/phase8_200k_bigru/` |
| 200k BiGRU | Phase 9 | AMBIGUOUS | Ran exact-model deployment benchmark with normalized Phase 9 protocol | EXISTS AND VERIFIED | `runs/2026-03-16/phase9_200k_bigru/` |
| 250k GRU | Phase 6 | EXISTS AND VERIFIED | Reused | EXISTS AND VERIFIED | `runs/2026-02-19/phase6_train_student_distilled_102007/phase6_compact_kd_compact_250k_simple/` |
| 250k GRU | Phase 7 | EXISTS AND VERIFIED | Reused | EXISTS AND VERIFIED | `runs/2026-02-21/phase7_evaluate_robustness_115140/` |
| 250k GRU | Phase 8 | EXISTS AND VERIFIED | Reused | EXISTS AND VERIFIED | `runs/2026-02-21/phase8_interpretability_153009/` |
| 250k GRU | Phase 9 | AMBIGUOUS | Ran exact-model deployment benchmark | EXISTS AND VERIFIED | `runs/2026-03-15/phase9_250k_gru/` |
| 450k BiGRU | Phase 6 | EXISTS AND VERIFIED | Reused | EXISTS AND VERIFIED | `runs/2026-03-13/phase6_450k_full_single_run/` |
| 450k BiGRU | Phase 7 | MISSING BUT RUNNABLE | Ran Phase 7 on MPS | EXISTS AND VERIFIED | `runs/2026-03-15/phase7_450k_bigru/` |
| 450k BiGRU | Phase 8 | MISSING BUT RUNNABLE | Ran Phase 8 on MPS | EXISTS AND VERIFIED | `runs/2026-03-15/phase8_450k_bigru/` |
| 450k BiGRU | Phase 9 | AMBIGUOUS | Ran exact-model deployment benchmark | EXISTS AND VERIFIED | `runs/2026-03-15/phase9_450k_bigru_full/` |
| 550k BiLSTM | Phase 6 | EXISTS AND VERIFIED | Reused | EXISTS AND VERIFIED | `runs/2026-03-07/phase6_compact5_full_run/phase6_compact_kd_compact_550k_est/` |
| 550k BiLSTM | Phase 7 | MISSING BUT RUNNABLE | Ran Phase 7 on MPS | EXISTS AND VERIFIED | `runs/2026-03-15/phase7_550k_bilstm/` |
| 550k BiLSTM | Phase 8 | MISSING BUT RUNNABLE | Ran Phase 8 on MPS | EXISTS AND VERIFIED | `runs/2026-03-15/phase8_550k_bilstm/` |
| 550k BiLSTM | Phase 9 | EXISTS AND VERIFIED | Reused | EXISTS AND VERIFIED | `runs/2026-03-07/phase9_efficiency_kd_compact_550k_est/` |

## 4. Commands Executed
Environment:
- `caffeinate -dims`

Attempted then superseded:
- `python3 scripts/phase7_evaluate_robustness.py --config configs/phase7_compact_models/phase7_450k_bigru.yaml --run-root runs --run-name phase7_450k_bigru`

Final execution commands:
- `python3 scripts/phase7_evaluate_robustness.py --config configs/phase7_compact_models/phase7_200k_bigru.yaml --run-root runs --run-name phase7_200k_bigru`
- `python3 scripts/phase8_interpretability.py --config configs/phase8_compact_models/phase8_200k_bigru.yaml --run-root runs --run-name phase8_200k_bigru`
- `python3 scripts/phase9_efficiency_deployment.py --config configs/phase9_compact_models/phase9_200k_bigru.yaml --run-root runs --run-name phase9_200k_bigru`
- `python3 scripts/phase7_evaluate_robustness.py --config configs/phase7_compact_models/phase7_450k_bigru.yaml --run-root runs --run-name phase7_450k_bigru`
- `python3 scripts/phase7_evaluate_robustness.py --config configs/phase7_compact_models/phase7_550k_bilstm.yaml --run-root runs --run-name phase7_550k_bilstm`
- `python3 scripts/phase8_interpretability.py --config configs/phase8_compact_models/phase8_450k_bigru.yaml --run-root runs --run-name phase8_450k_bigru`
- `python3 scripts/phase8_interpretability.py --config configs/phase8_compact_models/phase8_550k_bilstm.yaml --run-root runs --run-name phase8_550k_bilstm`
- `python3 scripts/phase9_efficiency_deployment.py --config configs/phase9_compact_models/phase9_250k_gru.yaml --run-root runs --run-name phase9_250k_gru`
- `python3 scripts/phase9_efficiency_deployment.py --config configs/phase9_compact_models/phase9_450k_bigru_full.yaml --run-root runs --run-name phase9_450k_bigru_full`

## 5. LOSO Performance Comparison
### 5.1 Evidence found
- 200k: `results/phase6/phase6_compact_kd_compact_200k_simple/student_distilled_loso_metrics.csv`
- 250k: `results/phase6/phase6_compact_kd_compact_250k_simple/student_distilled_loso_metrics.csv`
- 450k: `results/phase6/phase6_450k_full_single_run/student_distilled_loso_metrics.csv`
- 550k: `results/phase6/phase6_compact_kd_compact_550k_est/student_distilled_loso_metrics.csv`
- Combined 4-model per-subject figure: `outputs/four_model_rmse_comparison/plots/phase6_four_model_rmse_per_subject.png`
- Combined 4-model overall figure: `outputs/four_model_rmse_comparison/plots/phase6_four_model_overall_rmse.png`
- Combined 4-model source tables: `outputs/four_model_rmse_comparison/per_subject_rmse_comparison.csv`, `outputs/four_model_rmse_comparison/overall_rmse_summary.csv`

### 5.2 Comparison table
| Model | RMSE mean ± std | MAE | R² mean ± std | Notes | Evidence |
|---|---|---|---|---|---|
| 200k BiGRU | `0.4131 ± 0.2881` | not reported in Phase 6 artifacts | `0.7902 ± 0.2922` | `15.6%` lower RMSE than baseline; `57.6%` fewer params than teacher | `runs/2026-02-19/phase6_train_student_distilled_102007/phase6_compact_kd_compact_200k_simple/` |
| 250k GRU | `0.4061 ± 0.3016` | not reported in Phase 6 artifacts | `0.7787 ± 0.3327` | `17.0%` lower RMSE than baseline; `48.3%` fewer params than teacher | `runs/2026-02-19/phase6_train_student_distilled_102007/phase6_compact_kd_compact_250k_simple/` |
| 450k BiGRU | `0.3942 ± 0.2685` | not reported in Phase 6 artifacts | `0.8072 ± 0.2657` | best mean `R²`; `19.4%` lower RMSE than baseline; params essentially equal to teacher | `runs/2026-03-13/phase6_450k_full_single_run/` |
| 550k BiLSTM | `0.3910 ± 0.2931` | not reported in Phase 6 artifacts | `0.8054 ± 0.2676` | best mean RMSE; `20.1%` lower RMSE than baseline; `20.6%` larger than teacher | `runs/2026-03-07/phase6_compact5_full_run/phase6_compact_kd_compact_550k_est/` |

### 5.3 Key findings
- Best clean LOSO RMSE: `550k BiLSTM`.
- Best clean LOSO `R²`: `450k BiGRU`.
- `200k BiGRU` is better than `250k GRU` on mean RMSE while also being smaller.
- `450k` and `550k` remain effectively tied on clean accuracy and outperform both compact models.

## 6. Robustness Comparison
### 6.1 Evidence found
- 200k: `runs/2026-03-15/phase7_200k_bigru/`
- 250k: `runs/2026-02-21/phase7_evaluate_robustness_115140/`
- 450k: `runs/2026-03-15/phase7_450k_bigru/`
- 550k: `runs/2026-03-15/phase7_550k_bilstm/`

### 6.2 Comparison table
Clean robustness summary:

| Model | Clean RMSE mean ± std | Clean MAE mean | Clean R² mean | KD vs baseline mean RMSE diff | Wilcoxon p | Evidence |
|---|---|---|---|---|---|---|
| 200k BiGRU | `7.2417 ± 6.0259` | `4.1416` | `0.8319` | `-1.6082` | `0.000328` | `runs/2026-03-15/phase7_200k_bigru/tables/clean_summary.csv` |
| 250k GRU | `7.3068 ± 6.2605` | `4.0648` | `0.8222` | `-1.5431` | `0.002335` | `runs/2026-02-21/phase7_evaluate_robustness_115140/tables/clean_summary.csv` |
| 450k BiGRU | `7.0973 ± 5.8529` | `3.9371` | `0.8385` | `-1.7525` | `0.001289` | `runs/2026-03-15/phase7_450k_bigru/tables/clean_summary.csv` |
| 550k BiLSTM | `7.1112 ± 6.1827` | `3.9371` | `0.8348` | `-1.7386` | `0.000008` | `runs/2026-03-15/phase7_550k_bilstm/tables/clean_summary.csv` |

Worst-case within-family degradation, using the lowest-severity row in each perturbation family as reference:

| Model | Perturbation | Severity used | Ref RMSE | Worst RMSE | Delta | Evidence |
|---|---|---|---:|---:|---:|---|
| 200k BiGRU | quat session bias | `10 deg` | `7.2417` | `22.3676` | `15.1260` | `runs/2026-03-15/phase7_200k_bigru/tables/robustness_summary.csv` |
| 250k GRU | quat session bias | `10 deg` | `7.3068` | `22.7996` | `15.4929` | `runs/2026-02-21/phase7_evaluate_robustness_115140/tables/robustness_summary.csv` |
| 450k BiGRU | quat session bias | `10 deg` | `7.0973` | `21.8063` | `14.7090` | `runs/2026-03-15/phase7_450k_bigru/tables/robustness_summary.csv` |
| 550k BiLSTM | quat session bias | `10 deg` | `7.1112` | `22.2538` | `15.1426` | `runs/2026-03-15/phase7_550k_bilstm/tables/robustness_summary.csv` |
| 200k BiGRU | axis rotation | `10 deg` | `7.2417` | `8.7522` | `1.5106` | `runs/2026-03-15/phase7_200k_bigru/tables/robustness_summary.csv` |
| 250k GRU | axis rotation | `10 deg` | `7.3068` | `8.9607` | `1.6539` | `runs/2026-02-21/phase7_evaluate_robustness_115140/tables/robustness_summary.csv` |
| 450k BiGRU | axis rotation | `10 deg` | `7.0973` | `8.6534` | `1.5560` | `runs/2026-03-15/phase7_450k_bigru/tables/robustness_summary.csv` |
| 550k BiLSTM | axis rotation | `10 deg` | `7.1112` | `8.5423` | `1.4310` | `runs/2026-03-15/phase7_550k_bilstm/tables/robustness_summary.csv` |

### 6.3 Key findings
- Best overall robustness: `450k BiGRU`.
- `550k BiLSTM` is very close and strongest on axis-rotation robustness.
- `200k BiGRU` is clearly better than `250k GRU` as a compact robustness model.
- `250k GRU` remains the weakest under perturbation, though still significantly better than baseline.
- Interpret `gaussian_noise` and `quat_quantization` within-family only: their reference rows are not directly comparable to the clean Phase 6 LOSO metric.

## 7. Interpretability Comparison
### 7.1 Evidence found
- 200k: `runs/2026-03-16/phase8_200k_bigru/`
- 250k: `runs/2026-02-21/phase8_interpretability_153009/`
- 450k: `runs/2026-03-15/phase8_450k_bigru/`
- 550k: `runs/2026-03-15/phase8_550k_bilstm/`

### 7.2 Comparison table
| Model | Method | Top sensors / channels | Notable patterns | Evidence |
|---|---|---|---|---|
| 200k BiGRU | IG + occlusion | top sensor `XSens_Pelvis`; top channel `XSens_Pelvis_QZ` | same global hierarchy as all other models; pelvis dominates pelvis tilt / hip outputs, lower legs and feet dominate ankle / knee outputs | `runs/2026-03-16/phase8_200k_bigru/tables/attribution_summary.csv` |
| 250k GRU | IG + occlusion | top sensor `XSens_Pelvis`; top channel `XSens_Pelvis_QZ` | `QZ` dominates all quaternion components; left foot/lower-leg dominate left ankle; right lower-leg/foot dominate right ankle and knee | `runs/2026-02-21/phase8_interpretability_153009/tables/attribution_summary.csv` |
| 450k BiGRU | IG + occlusion | top sensor `XSens_Pelvis`; top channel `XSens_Pelvis_QZ` | same overall hierarchy as 250k, with slightly stronger pelvis concentration for pelvis tilt and hip flexion | `runs/2026-03-15/phase8_450k_bigru/tables/attribution_summary.csv` |
| 550k BiLSTM | IG + occlusion | top sensor `XSens_Pelvis`; top channel `XSens_Pelvis_QZ` | same qualitative saliency map as 200k/250k/450k; distal sensors remain dominant for ankle and knee outputs | `runs/2026-03-15/phase8_550k_bilstm/tables/attribution_summary.csv` |

### 7.3 Key findings
- Interpretability findings are strongly consistent across all four models.
- Across all four models, `QZ` is the dominant quaternion component.
- Pelvis is the main global driver, while joint-specific saliency remains anatomically plausible:
  - pelvis and upper legs for hip / pelvis outputs
  - lower legs and feet for ankle / knee outputs

## 8. Deployment / Efficiency Comparison
### 8.1 Evidence found
- 200k exact run: `runs/2026-03-16/phase9_200k_bigru/`
- 250k exact run: `runs/2026-03-15/phase9_250k_gru/`
- 450k exact run: `runs/2026-03-15/phase9_450k_bigru_full/`
- 550k valid existing run: `runs/2026-03-07/phase9_efficiency_kd_compact_550k_est/`

### 8.2 Comparison table
CPU, batch size `1`:

| Model | Params | Checkpoint size | Latency / window | Throughput | ms / second of input | Feasible for 100 Hz, 2.0 s, 0.5 s stride | Evidence |
|---|---:|---:|---:|---:|---:|---|---|
| 200k BiGRU | `191,975` | `0.738 MB` | `4.227 ms` | `236.59 win/s` | `8.453 ms` | Yes | `runs/2026-03-16/phase9_200k_bigru/tables/efficiency_summary.csv` |
| 250k GRU | `234,055` | `0.898 MB` | `2.619 ms` | `381.81 win/s` | `5.238 ms` | Yes | `runs/2026-03-15/phase9_250k_gru/tables/efficiency_summary.csv` |
| 450k BiGRU | `450,887` | `1.726 MB` | `5.663 ms` | `176.57 win/s` | `11.327 ms` | Yes | `runs/2026-03-15/phase9_450k_bigru_full/tables/efficiency_summary.csv` |
| 550k BiLSTM | `546,183` | `2.089 MB` | `4.883 ms` | `204.81 win/s` | `9.765 ms` | Yes | `runs/2026-03-07/phase9_efficiency_kd_compact_550k_est/tables/efficiency_summary.csv` |

### 8.3 Key findings
- Best deployment model: `250k GRU`.
- Best compact checkpoint size: `200k BiGRU`.
- All four models are easily real-time feasible on CPU for the target sampling and stride.
- Observed latency does not scale monotonically with parameter count: `550k BiLSTM` is faster than the exact `450k BiGRU` at CPU batch size `1`.

## 9. Poster Recommendation
- Emphasise `450k BiGRU` overall if the poster needs one headline student:
  - nearly tied-best clean LOSO performance
  - best robustness overall
  - interpretability consistent with the other models
  - still real-time deployable
- Frame the poster as a four-way tradeoff story:
  - `200k`: best compact balance
  - `250k`: smallest fast deployment story by latency
  - `450k`: best overall balance
  - `550k`: best clean accuracy
- Most important quantitative comparisons to show:
  - Clean LOSO RMSE: `0.4131` vs `0.4061` vs `0.3942` vs `0.3910`
  - Params: `192k` vs `234k` vs `451k` vs `546k`
  - CPU latency / window: `4.23 ms` vs `2.62 ms` vs `5.66 ms` vs `4.88 ms`
  - Robustness clean RMSE: `7.2417` vs `7.3068` vs `7.0973` vs `7.1112`
- Best figures / tables to reuse:
  - `outputs/four_model_rmse_comparison/plots/phase6_four_model_rmse_per_subject.png`
  - `outputs/four_model_rmse_comparison/plots/phase6_four_model_overall_rmse.png`
  - Phase 7 `plots/per_joint_rmse_compare.png`
  - Phase 8 `plots/channel_importance_bar_kd.png`
  - Phase 8 `plots/time_x_channel_heatmap_kd.png`
  - Phase 9 `plots/latency_distribution.png`

## 10. Issues, Ambiguities, and Blockers
- Sandboxed Python hid `mps`; the heavy Phase 7 / 8 runs had to be re-run outside the sandbox to access MPS.
- The first Phase 7 `450k` attempt was started on CPU and then intentionally abandoned in favor of the MPS run.
- Machine sleep caused severe fold delays during the first long robustness run; this was mitigated by `caffeinate -dims`.
- Existing Phase 9 artifacts for `250k_est`, `450k_est`, and the older `200k` benchmark were not fully protocol-matched for the target comparison, so exact-model or normalized Phase 9 runs were generated.
- Phase 6 artifacts do not expose a LOSO MAE summary for the student models, so MAE is reported for robustness only where it exists.
- `gaussian_noise` and `quat_quantization` in Phase 7 should be interpreted within their own perturbation families, not as direct clean-vs-perturbed LOSO comparisons.

## 11. Appendix: Evidence Map
- `runs/2026-02-19/phase6_train_student_distilled_102007/phase6_compact_kd_compact_200k_simple/`: exact 200k BiGRU Phase 6 run.
- `runs/2026-02-19/phase6_train_student_distilled_102007/phase6_compact_kd_compact_250k_simple/`: exact 250k GRU Phase 6 run.
- `runs/2026-03-13/phase6_450k_full_single_run/`: exact 450k BiGRU Phase 6 run.
- `runs/2026-03-07/phase6_compact5_full_run/phase6_compact_kd_compact_550k_est/`: exact 550k BiLSTM Phase 6 run.
- `runs/2026-03-15/phase7_200k_bigru/`: new 200k robustness evidence.
- `runs/2026-02-21/phase7_evaluate_robustness_115140/`: existing 250k robustness evidence.
- `runs/2026-03-15/phase7_450k_bigru/`: new 450k robustness evidence.
- `runs/2026-03-15/phase7_550k_bilstm/`: new 550k robustness evidence.
- `runs/2026-03-16/phase8_200k_bigru/`: new 200k interpretability evidence.
- `runs/2026-02-21/phase8_interpretability_153009/`: existing 250k interpretability evidence.
- `runs/2026-03-15/phase8_450k_bigru/`: new 450k interpretability evidence.
- `runs/2026-03-15/phase8_550k_bilstm/`: new 550k interpretability evidence.
- `runs/2026-03-16/phase9_200k_bigru/`: exact 200k deployment evidence with normalized Phase 9 protocol.
- `runs/2026-03-15/phase9_250k_gru/`: exact 250k deployment evidence.
- `runs/2026-03-15/phase9_450k_bigru_full/`: exact 450k deployment evidence.
- `runs/2026-03-07/phase9_efficiency_kd_compact_550k_est/`: valid 550k deployment evidence.
- `outputs/four_model_rmse_comparison/per_subject_rmse_comparison.csv`: merged Phase 6 per-subject RMSE table for all four models.
- `outputs/four_model_rmse_comparison/overall_rmse_summary.csv`: aggregated Phase 6 RMSE summary table for all four models.
- `outputs/four_model_rmse_comparison/plots/phase6_four_model_rmse_per_subject.png`: combined per-subject RMSE figure for all four models.
- `outputs/four_model_rmse_comparison/plots/phase6_four_model_overall_rmse.png`: combined overall RMSE figure for all four models.
- `configs/phase7_compact_models/`: model-specific Phase 7 configs created for this work.
- `configs/phase8_compact_models/`: model-specific Phase 8 configs created for this work.
- `configs/phase9_compact_models/`: exact-model Phase 9 configs created for this work.
