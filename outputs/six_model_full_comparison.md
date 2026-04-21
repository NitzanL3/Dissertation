# Six-Model Comparison: Baseline IMU, Wide Baseline IMU, and KD Students

This note consolidates the final evidence-backed comparison across all six retained IMU models:

1. lightweight baseline IMU
2. wide baseline IMU
3. 200k KD student
4. 250k KD student
5. 450k KD student
6. 550k KD student

It now includes clean accuracy, interpretability, robustness, and efficiency for all six models.

## Primary Source Files

Clean degree-scale comparison:

- `results/figures/clean_degree_rmse_six_models_summary.csv`

Interpretability:

- `results/phase8_six_model_interpretability_summary.csv`
- `runs/2026-04-05/phase8_baseline_lightweight/tables/attribution_summary.csv`
- `runs/2026-04-10/phase8_wide_baseline_263k/tables/attribution_summary.csv`
- `runs/2026-03-16/phase8_200k_bigru/tables/attribution_summary.csv`
- `runs/2026-02-21/phase8_interpretability_153009/tables/attribution_summary.csv`
- `runs/2026-03-15/phase8_450k_bigru/tables/attribution_summary.csv`
- `runs/2026-03-15/phase8_550k_bilstm/tables/attribution_summary.csv`

Robustness:

- `results/phase7_robustness_endpoint_summary_with_wide_baseline.csv`
- `results/phase7_robustness_endpoint_six_models_compact.csv`
- `results/phase7_robustness_endpoint_six_models_pivot.csv`
- `runs/2026-04-10/phase7_wide_baseline_263k_rerun/tables/clean_summary.csv`
- `runs/2026-04-10/phase7_wide_baseline_263k_rerun/tables/robustness_summary.csv`

Efficiency:

- `results/phase9_six_model_efficiency_summary.csv`
- `runs/2026-04-10/phase9_wide_baseline_263k/tables/efficiency_summary.csv`

## High-Level Takeaways

- The wide baseline materially strengthens the non-distilled reference point. It is clearly better than the lightweight baseline in clean accuracy, interpretability locality, robustness endpoint RMSE, and absolute memory/latency feasibility.
- Even with that stronger reference, all four retained KD students still outperform the wide baseline on the main clean LOSO RMSE comparison.
- In interpretability, the wide baseline is no longer lightweight-baseline-like. It is pelvis-dominant overall, with `XSens_Pelvis_QZ` as the top channel, and it improves anatomical locality over the lightweight baseline. However, all retained KD students still show higher mean local attribution mass.
- In robustness, the wide baseline improves on the lightweight baseline across all endpoint perturbations, but the best KD model remains stronger under every perturbation family.
- In efficiency, the wide baseline is still real-time feasible, but it is slower than the lightweight baseline and the compact KD students.

## 1. Clean Accuracy

Main clean degree-scale LOSO RMSE:

| Model | Mean RMSE (deg) | SD (deg) |
|---|---:|---:|
| Baseline IMU | 8.8498 | 5.9699 |
| Wide Baseline IMU | 7.6102 | 5.9517 |
| 200k KD | 7.2417 | 6.0259 |
| 250k KD | 7.3068 | 6.2605 |
| 450k KD | 7.0973 | 5.8529 |
| 550k KD | 7.1112 | 6.1827 |

Interpretation:

- The wide baseline closes a meaningful part of the gap to KD relative to the lightweight baseline.
- However, all four KD students still outperform it on the main clean degree-scale comparison.
- The strongest clean models remain the 450k BiGRU and 550k BiLSTM.

## 2. Interpretability

Global interpretability summary:

| Model | Top sensor group | Top channel | Pelvis QZ importance | Top-5 share | Gini | Mean local mass |
|---|---|---|---:|---:|---:|---:|
| Baseline IMU | XSens_LowerLeg_Left | XSens_LowerLeg_Left_QZ | 0.002419 | 0.4353 | 0.4620 | 0.3774 |
| Wide Baseline IMU | XSens_Pelvis | XSens_Pelvis_QZ | 0.003119 | 0.4191 | 0.4392 | 0.4296 |
| 200k KD | XSens_Pelvis | XSens_Pelvis_QZ | 0.002678 | 0.4249 | 0.4470 | 0.4887 |
| 250k KD | XSens_Pelvis | XSens_Pelvis_QZ | 0.002826 | 0.4133 | 0.4328 | 0.4773 |
| 450k KD | XSens_Pelvis | XSens_Pelvis_QZ | 0.002336 | 0.4058 | 0.4266 | 0.4894 |
| 550k KD | XSens_Pelvis | XSens_Pelvis_QZ | 0.002765 | 0.4299 | 0.4591 | 0.5078 |

Interpretation:

- The wide baseline substantially changes the baseline-side interpretability story.
- Unlike the lightweight baseline, it is already pelvis-dominant globally.
- It also improves mean anatomical locality from `0.3774` to `0.4296`.
- However, every KD model still exceeds the wide baseline on mean local attribution mass.
- The strongest interpretability-locality result remains the 550k KD student.

Joint-level qualitative pattern:

- Wide baseline and KD models now agree on the broad biomechanical structure:
  - pelvis tilt and hip flexion: pelvis-dominant
  - knee angle: ipsilateral lower-leg dominant
  - ankle angle: ipsilateral foot dominant
- This means the wide baseline is much more anatomically plausible than the lightweight baseline.
- KD still appears stronger mainly in the *degree* of locality rather than in a wholly different sensor-choice pattern.

## 3. Robustness

### Important metric note

For robustness, the fair clean reference is the clean RMSE inside the phase 7 robustness pipeline, not the standalone phase 5 clean-evaluation table.

Those phase 7 clean RMSE values are:

- Baseline IMU: `8.8498`
- Wide Baseline IMU: `8.1832`
- 200k KD: `7.2417`
- 250k KD: `7.3068`
- 450k KD: `7.0973`
- 550k KD: `7.1112`

So the wide baseline is stronger than the lightweight baseline inside the robustness pipeline as well, but its phase 7 clean RMSE (`8.1832`) is not identical to its standalone phase 5 degree-scale clean RMSE (`7.6102`). Those should not be mixed without stating the evaluation context.

### Endpoint RMSE at highest tested severity

| Model | Axis rot | Bias | Drift | Dropout | Gauss noise | Q drift | Q quant | Q jitter | Q session bias |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline IMU | 10.1090 | 9.4438 | 9.0467 | 8.8505 | 22.1001 | 22.6822 | 22.6724 | 22.6767 | 22.7986 |
| Wide Baseline IMU | 9.3953 | 8.8593 | 8.4145 | 8.1838 | 21.4288 | 22.3268 | 22.3168 | 22.3175 | 22.4716 |
| 200k KD | 8.7522 | 8.0449 | 7.5265 | 7.2428 | 21.8113 | 22.2132 | 22.2044 | 22.2084 | 22.3676 |
| 250k KD | 8.9607 | 8.1734 | 7.5979 | 7.3076 | 22.3284 | 22.6819 | 22.6732 | 22.6742 | 22.7996 |
| 450k KD | 8.6534 | 7.9016 | 7.3799 | 7.0984 | 21.2100 | 21.6437 | 21.6342 | 21.6337 | 21.8063 |
| 550k KD | 8.5423 | 7.9705 | 7.4195 | 7.1122 | 21.5666 | 22.1218 | 22.1119 | 22.1122 | 22.2538 |

Robustness interpretation:

- The wide baseline improves on the lightweight baseline under every endpoint perturbation family.
- The wide baseline is especially better than the lightweight baseline under:
  - axis rotation
  - bias
  - drift
  - gaussian noise
  - all quaternion-specific corruption families
- However, it still does not beat the best KD model on any perturbation family.
- Best endpoint performer by perturbation:
  - axis rotation: 550k KD
  - all other listed perturbations: 450k KD

This is the clearest robustness conclusion:

> widening the non-distilled IMU baseline materially improves robustness, but KD still retains the strongest absolute robustness profile.

## 4. Efficiency And Deployment Feasibility

CPU batch-1 efficiency summary:

| Model | Params | FP32 size (MB) | Median ms/window | Throughput (win/s) | ms per second of streamed data |
|---|---:|---:|---:|---:|---:|
| Baseline IMU | 119,559 | 0.4561 | 3.6606 | 273.18 | 7.3211 |
| Wide Baseline IMU | 263,047 | 1.0034 | 9.9201 | 100.81 | 19.8402 |
| 200k KD | 191,975 | 0.7323 | 4.2267 | 236.59 | 8.4534 |
| 250k KD | 234,055 | 0.8928 | 2.6191 | 381.81 | 5.2382 |
| 450k KD | 450,887 | 1.7200 | 5.6634 | 176.57 | 11.3268 |
| 550k KD | 546,183 | 2.0835 | 4.8827 | 204.81 | 9.7654 |

Efficiency interpretation:

- The wide baseline is still clearly real-time feasible for the project’s `0.5 s` stride deployment regime.
- But it is substantially slower than:
  - the lightweight baseline
  - the 200k KD
  - the 250k KD
  - the 550k KD
- It is faster than the 450k KD in this benchmark.
- The fastest retained model remains the 250k GRU KD student.

## 5. Overall Ranking

### Best clean accuracy

1. 450k KD
2. 550k KD
3. 200k KD
4. 250k KD
5. Wide Baseline IMU
6. Baseline IMU

### Best interpretability locality

1. 550k KD
2. 450k KD
3. 200k KD
4. 250k KD
5. Wide Baseline IMU
6. Baseline IMU

### Best robustness endpoint profile

1. 450k KD overall
2. 550k KD close second
3. Wide Baseline IMU
4. 200k KD
5. 250k KD
6. Baseline IMU

This ordering is based on absolute endpoint RMSE, not relative percentage degradation.

### Best speed

1. 250k KD
2. Baseline IMU
3. 200k KD
4. 550k KD
5. 450k KD
6. Wide Baseline IMU

## Final Interpretation

The six-model comparison is now complete enough to make a stronger statement than before.

The wide baseline is not just a larger version of the lightweight baseline. It changes the baseline-side conclusion meaningfully:

- it reduces the clean accuracy gap to KD,
- becomes pelvis-dominant under interpretability,
- improves anatomical locality,
- improves absolute robustness under all retained perturbation endpoints,
- and remains deployable in real time.

However, it still does not overturn the main dissertation conclusion. The retained KD students continue to define the strongest overall frontier. They preserve better clean accuracy, stronger anatomical locality, and better absolute robustness than either direct-supervision baseline, while remaining practically efficient. The role of the wide baseline is therefore to make the comparison fairer and harder to dismiss, not to replace the KD models as the best overall evidence-backed choices.
