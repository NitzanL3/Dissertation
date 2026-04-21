# Six-Model Comparison: Interpretability, Robustness, and Efficiency

## Scope

This note compares the following six models:

- lightweight baseline IMU student
- wide baseline IMU student
- 200k KD student
- 250k KD student
- 450k KD student
- 550k KD student

The comparison is restricted to repository-supported evidence. Where a model was not evaluated in a given phase, that is stated explicitly rather than inferred.

## Source Files

### Interpretability

- [results/phase8_baseline_vs_kd/global_comparison_summary.csv](/Users/nitzanlahav/Desktop/Dis/results/phase8_baseline_vs_kd/global_comparison_summary.csv)
- [results/phase8_baseline_vs_kd/joint_comparison_summary.csv](/Users/nitzanlahav/Desktop/Dis/results/phase8_baseline_vs_kd/joint_comparison_summary.csv)
- [runs/2026-04-05/phase8_baseline_lightweight/tables/attribution_summary.csv](/Users/nitzanlahav/Desktop/Dis/runs/2026-04-05/phase8_baseline_lightweight/tables/attribution_summary.csv)
- [runs/2026-03-16/phase8_200k_bigru/tables/attribution_summary.csv](/Users/nitzanlahav/Desktop/Dis/runs/2026-03-16/phase8_200k_bigru/tables/attribution_summary.csv)
- [runs/2026-02-21/phase8_interpretability_153009/tables/attribution_summary.csv](/Users/nitzanlahav/Desktop/Dis/runs/2026-02-21/phase8_interpretability_153009/tables/attribution_summary.csv)
- [runs/2026-03-15/phase8_450k_bigru/tables/attribution_summary.csv](/Users/nitzanlahav/Desktop/Dis/runs/2026-03-15/phase8_450k_bigru/tables/attribution_summary.csv)
- [runs/2026-03-15/phase8_550k_bilstm/tables/attribution_summary.csv](/Users/nitzanlahav/Desktop/Dis/runs/2026-03-15/phase8_550k_bilstm/tables/attribution_summary.csv)

### Robustness

- [results/phase7_robustness_endpoint_summary.csv](/Users/nitzanlahav/Desktop/Dis/results/phase7_robustness_endpoint_summary.csv)
- [runs/2026-03-15/phase7_200k_bigru/tables/clean_summary.csv](/Users/nitzanlahav/Desktop/Dis/runs/2026-03-15/phase7_200k_bigru/tables/clean_summary.csv)
- [runs/2026-02-21/phase7_evaluate_robustness_115140/tables/clean_summary.csv](/Users/nitzanlahav/Desktop/Dis/runs/2026-02-21/phase7_evaluate_robustness_115140/tables/clean_summary.csv)
- [runs/2026-03-15/phase7_450k_bigru/tables/clean_summary.csv](/Users/nitzanlahav/Desktop/Dis/runs/2026-03-15/phase7_450k_bigru/tables/clean_summary.csv)
- [runs/2026-03-15/phase7_550k_bilstm/tables/clean_summary.csv](/Users/nitzanlahav/Desktop/Dis/runs/2026-03-15/phase7_550k_bilstm/tables/clean_summary.csv)

### Efficiency

- [runs/2026-03-16/phase9_200k_bigru/tables/efficiency_summary.csv](/Users/nitzanlahav/Desktop/Dis/runs/2026-03-16/phase9_200k_bigru/tables/efficiency_summary.csv)
- [runs/2026-03-15/phase9_250k_gru/tables/efficiency_summary.csv](/Users/nitzanlahav/Desktop/Dis/runs/2026-03-15/phase9_250k_gru/tables/efficiency_summary.csv)
- [runs/2026-03-15/phase9_450k_bigru_full/tables/efficiency_summary.csv](/Users/nitzanlahav/Desktop/Dis/runs/2026-03-15/phase9_450k_bigru_full/tables/efficiency_summary.csv)
- [runs/2026-03-07/phase9_efficiency_kd_compact_550k_est/tables/efficiency_summary.csv](/Users/nitzanlahav/Desktop/Dis/runs/2026-03-07/phase9_efficiency_kd_compact_550k_est/tables/efficiency_summary.csv)
- [results/phase5_wide_263k/per_subject_metrics.csv](/Users/nitzanlahav/Desktop/Dis/results/phase5_wide_263k/per_subject_metrics.csv)

## Comparison Summary

### 1. Interpretability

Only five of the six models have retained phase 8 interpretability outputs. The wide baseline IMU model was not run through the retained phase 8 pipeline, so no evidence-backed IG or occlusion comparison is available for it.

| Model | Phase 8 interpretability available | Top sensor group | Top channel | Pelvis mass | Mean joint local mass | Interpretation |
|---|---|---|---|---:|---:|---|
| Baseline IMU | Yes | `XSens_LowerLeg_Left` | `XSens_LowerLeg_Left_QZ` | `0.1850` | `0.3774` | More distal and left-biased overall attribution |
| Wide Baseline IMU | No | Not evaluated | Not evaluated | Not evaluated | Not evaluated | No retained phase 8 run |
| 200k KD | Yes | `XSens_Pelvis` | `XSens_Pelvis_QZ` | `0.2149` | `0.4887` | Clear pelvis-dominant global attribution and stronger local joint alignment |
| 250k KD | Yes | `XSens_Pelvis` | `XSens_Pelvis_QZ` | `0.2227` | `0.4773` | Same global pattern with strong pelvis weighting |
| 450k KD | Yes | `XSens_Pelvis` | `XSens_Pelvis_QZ` | `0.2217` | `0.4894` | Best-supported combination of global pelvis emphasis and local joint specificity |
| 550k KD | Yes | `XSens_Pelvis` | `XSens_Pelvis_QZ` | `0.2187` | `0.5078` | Highest mean local mass among retained interpretability runs |

Key supported findings:

- The lightweight baseline was globally dominated by the left lower-leg sensor group rather than the pelvis.
- All four KD students were globally pelvis-dominant and consistently selected `XSens_Pelvis_QZ` as the top channel.
- Mean joint-local attribution mass increased from `0.3774` in the baseline to `0.4773` to `0.5078` across the KD models.
- The 550k KD model had the highest average joint-local mass, while the 450k KD model remained close and had stronger performance elsewhere in the pipeline.
- No equivalent interpretability evidence exists for the wide baseline.

### 2. Robustness

Retained robustness evidence exists for the lightweight baseline and the four KD students only. The wide baseline was not run through the retained phase 7 robustness pipeline.

The table below uses the explicit endpoint severities from [phase7_robustness_endpoint_summary.csv](/Users/nitzanlahav/Desktop/Dis/results/phase7_robustness_endpoint_summary.csv).

| Model | Phase 7 robustness available | Mean endpoint perturbed RMSE | Mean endpoint absolute increase | Mean endpoint % increase | Robustness interpretation |
|---|---|---:|---:|---:|---|
| Baseline IMU | Yes | `16.7089` | `7.8590` | `88.80%` | Higher clean error floor, but lower relative degradation |
| Wide Baseline IMU | No | Not evaluated | Not evaluated | Not evaluated | No retained phase 7 run |
| 200k KD | Yes | `15.8190` | `8.5774` | `118.45%` | Better absolute RMSE than baseline, but larger relative degradation |
| 250k KD | Yes | `16.1330` | `8.8262` | `120.80%` | Weakest KD robustness overall |
| 450k KD | Yes | `15.4401` | `8.3428` | `117.55%` | Best overall retained robustness across perturbation families |
| 550k KD | Yes | `15.6901` | `8.5789` | `120.64%` | Strong absolute robustness, second to 450k overall |

KD winner by perturbation family:

- `axis_rotation`: 550k KD
- `bias`: 450k KD
- `drift`: 450k KD
- `dropout`: 450k KD
- `gaussian_noise`: 450k KD
- `quat_drift_random_walk`: 450k KD
- `quat_quantization`: 450k KD
- `quat_rotation_jitter`: 450k KD
- `quat_session_bias`: 450k KD

Key supported findings:

- The 450k KD model was the strongest retained model overall under the endpoint robustness comparison.
- The 550k KD model was best only for `axis_rotation`.
- All KD models improved absolute perturbed RMSE relative to the lightweight baseline in most settings, but they did not improve relative degradation.
- No retained robustness evidence exists for the wide baseline.

### 3. Efficiency

Retained phase 9 latency and footprint benchmarking exists for the lightweight baseline and the four KD students. The wide baseline has a known parameter count from the phase 5 run, but no retained phase 9 latency benchmark.

The table below uses CPU, batch size `1`, which is the most directly relevant setting for online deployment discussion.

| Model | Phase 9 latency available | Params | FP32 size (MB) | Median ms per window | Throughput (windows/s) | ms per second of data at 0.5 s stride |
|---|---|---:|---:|---:|---:|---:|
| Baseline IMU | Yes | `119,559` | `0.4561` | `3.6606` | `273.18` | `7.3211` |
| Wide Baseline IMU | Partial | `263,047` | `1.0034` | Not evaluated | Not evaluated | Not evaluated |
| 200k KD | Yes | `191,975` | `0.7323` | `4.2267` | `236.59` | `8.4534` |
| 250k KD | Yes | `234,055` | `0.8928` | `2.6191` | `381.81` | `5.2382` |
| 450k KD | Yes | `450,887` | `1.7200` | `5.6634` | `176.57` | `11.3268` |
| 550k KD | Yes | `546,183` | `2.0835` | `4.8827` | `204.81` | `9.7654` |

Key supported findings:

- The lightweight baseline remains the smallest measured model.
- Among the KD students, the 250k KD model is the fastest retained phase 9 model at batch size `1`.
- The 450k KD model is the slowest of the retained KD students, but still within a very small per-window latency budget.
- The wide baseline has a known parameter count and approximate FP32 footprint only; no retained latency benchmark was found.

## Cross-Dimension Interpretation

### Lightweight baseline IMU

- Smallest measured model
- Weakest clean accuracy among the retained comparison set
- More distal and left-biased attribution structure than the KD models
- Higher absolute error under robustness perturbations than the KD models, but lower relative degradation

### Wide baseline IMU

- Better clean RMSE than the lightweight baseline
- Still worse than all four retained KD students on clean LOSO RMSE
- Parameter count and approximate footprint are known
- No retained interpretability or robustness run, and no retained phase 9 latency benchmark

### 200k KD

- Strong improvement over the lightweight baseline
- Better interpretability locality than the baseline
- Better absolute robustness than the baseline
- Moderate efficiency cost relative to the lightweight baseline

### 250k KD

- Fastest retained KD model in phase 9
- Good clean accuracy, but weakest robustness among the KD students
- Interpretability better than the baseline, but not strongest among KD models

### 450k KD

- Best clean RMSE in the retained six-model set
- Best overall robustness across the endpoint perturbation families
- Strong interpretability locality and pelvis-focused attribution
- Highest measured latency among the KD students considered here

### 550k KD

- Clean accuracy close to the 450k KD model
- Highest mean local attribution mass in the retained interpretability comparison
- Second-best overall robustness
- Slower and larger than the 200k and 250k KD students

## Most Defensible Overall Ranking

If the aim is pure clean performance:

1. 450k KD
2. 550k KD
3. 200k KD
4. 250k KD
5. Wide Baseline IMU
6. Baseline IMU

If the aim is the best evidence-backed balance across interpretability, robustness, and accuracy:

1. 450k KD
2. 550k KD
3. 200k KD
4. 250k KD
5. Wide Baseline IMU
6. Baseline IMU

If the aim is smallest measured model:

1. Baseline IMU
2. 200k KD
3. 250k KD
4. Wide Baseline IMU
5. 450k KD
6. 550k KD

## Important Limitations

- The wide baseline was not evaluated in the retained phase 7 robustness or phase 8 interpretability pipelines.
- The wide baseline also does not have a retained phase 9 latency benchmark. Only parameter count and approximate FP32 footprint can be stated.
- The lightweight baseline metrics in the clean degree-scale comparison come from the retained phase 7 clean summaries, while the wide baseline comes from the refreshed phase 5 degree-scale evaluation.
- The quaternion-heavy robustness results remain unusually severe in the retained phase 7 artifacts and should be described cautiously.

## Recommended Dissertation Wording

“Across the six-model comparison, the wide baseline improved substantially on the lightweight baseline in clean LOSO accuracy, but it still did not match any of the retained KD students. The strongest overall model was the 450k KD student, which combined the best clean RMSE with the strongest retained endpoint robustness and a clear pelvis-centred, anatomically local attribution pattern. The 550k KD student produced the highest mean local attribution mass, while the 250k KD student offered the best retained latency among the distilled models. The wide baseline remains incomplete as a full comparison target, because no retained phase 7 robustness, phase 8 interpretability, or phase 9 latency benchmark was found for it.” 
