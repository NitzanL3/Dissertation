# Smoothing Baseline Ablation For IMU-Only Students

## Purpose

This note documents the supervised smoothing ablation added for the two IMU-only baseline students. The goal was to test whether the gains observed for the KD students could be explained primarily by smoothing the supervision targets rather than by teacher-guided distillation.

The comparison includes:

- original lightweight baseline IMU model
- lightweight baseline IMU model trained on smoothed targets
- original wide baseline IMU model
- wide baseline IMU model trained on smoothed targets
- retained KD students: 200k, 250k, 450k, and 550k

## Implementation

### Where the change was added

- Trainer: [scripts/phase5_train_student_baseline.py](/Users/nitzanlahav/Desktop/Dis/scripts/phase5_train_student_baseline.py)
- Smoothing utility: [src/gaitkd/target_smoothing.py](/Users/nitzanlahav/Desktop/Dis/src/gaitkd/target_smoothing.py)
- Shared metrics: [src/gaitkd/eval.py](/Users/nitzanlahav/Desktop/Dis/src/gaitkd/eval.py)

### Config flags

The phase 5 trainer now supports a `target_smoothing` block:

```yaml
target_smoothing:
  enabled: true/false
  method: gaussian
  sigma: 1.0
  kernel_size: 7
  padding: reflect
```

Relevant configs:

- Original lightweight baseline: [configs/phase5_student_baseline.yaml](/Users/nitzanlahav/Desktop/Dis/configs/phase5_student_baseline.yaml)
- Smoothed lightweight baseline: [configs/phase5_student_baseline_smoothed.yaml](/Users/nitzanlahav/Desktop/Dis/configs/phase5_student_baseline_smoothed.yaml)
- Original wide baseline: [configs/phase5_student_baseline_wide_263k.yaml](/Users/nitzanlahav/Desktop/Dis/configs/phase5_student_baseline_wide_263k.yaml)
- Smoothed wide baseline: [configs/phase5_student_baseline_wide_263k_smoothed.yaml](/Users/nitzanlahav/Desktop/Dis/configs/phase5_student_baseline_wide_263k_smoothed.yaml)

### Exact smoothing method

The implemented smoother is a Gaussian 1D temporal filter applied independently to each target joint trajectory within each training window:

- method: Gaussian convolution
- sigma: `1.0`
- kernel size: `7`
- padding: `reflect`

The filter is applied over the time axis of the target tensor with shape `(N, T, J)`, where `T = 200` and `J = 7`.

### Where smoothing is applied

Smoothing is applied to `Y_train` only, after optional fold-wise z-score normalisation and before optimisation.

It is **not** applied to:

- IMU inputs
- validation targets
- test targets
- final evaluation outputs

This means the models are trained against smoothed supervision, but are still evaluated against the original unsmoothed ground-truth trajectories.

### What was kept fixed

The ablation preserves the original phase 5 setup:

- same model architectures
- same LOSO subject splits
- same validation-subject selection logic within each fold
- same optimiser and training schedule
- same fold normalisation pipeline
- same degree-scale evaluation against unsmoothed targets

## Run Outputs

Baseline outputs:

- Lightweight baseline: [results/phase5/per_subject_metrics.csv](/Users/nitzanlahav/Desktop/Dis/results/phase5/per_subject_metrics.csv)
- Lightweight baseline + smoothing: [results/phase5_smoothed/per_subject_metrics.csv](/Users/nitzanlahav/Desktop/Dis/results/phase5_smoothed/per_subject_metrics.csv)
- Wide baseline: [results/phase5_wide_263k/per_subject_metrics.csv](/Users/nitzanlahav/Desktop/Dis/results/phase5_wide_263k/per_subject_metrics.csv)
- Wide baseline + smoothing: [results/phase5_wide_263k_smoothed/per_subject_metrics.csv](/Users/nitzanlahav/Desktop/Dis/results/phase5_wide_263k_smoothed/per_subject_metrics.csv)

KD clean summaries:

- 200k KD: [runs/2026-03-15/phase7_200k_bigru/tables/clean_summary.csv](/Users/nitzanlahav/Desktop/Dis/runs/2026-03-15/phase7_200k_bigru/tables/clean_summary.csv)
- 250k KD: [runs/2026-02-21/phase7_evaluate_robustness_115140/tables/clean_summary.csv](/Users/nitzanlahav/Desktop/Dis/runs/2026-02-21/phase7_evaluate_robustness_115140/tables/clean_summary.csv)
- 450k KD: [runs/2026-03-15/phase7_450k_bigru/tables/clean_summary.csv](/Users/nitzanlahav/Desktop/Dis/runs/2026-03-15/phase7_450k_bigru/tables/clean_summary.csv)
- 550k KD: [runs/2026-03-15/phase7_550k_bilstm/tables/clean_summary.csv](/Users/nitzanlahav/Desktop/Dis/runs/2026-03-15/phase7_550k_bilstm/tables/clean_summary.csv)

## Results

All values below are clean LOSO degree-scale metrics.

| Model | RMSE mean | RMSE SD | MAE mean | MAE SD | R² mean | R² SD |
|---|---:|---:|---:|---:|---:|---:|
| Baseline IMU | 8.3579 | 6.0387 | 4.9846 | 2.2600 | 0.7956 | 0.2557 |
| Baseline IMU + Smoothed Targets | 8.0578 | 5.8309 | 4.8008 | 2.0934 | 0.8065 | 0.2512 |
| Wide Baseline IMU | 7.6102 | 5.9517 | 4.2724 | 1.9561 | 0.8204 | 0.2550 |
| Wide Baseline IMU + Smoothed Targets | 7.7452 | 6.2888 | 4.4426 | 2.3034 | 0.8120 | 0.2595 |
| 200k KD | 7.2417 | 6.0259 | 4.1416 | 1.8836 | 0.8319 | 0.2561 |
| 250k KD | 7.3068 | 6.2605 | 4.0648 | 2.1477 | 0.8222 | 0.2736 |
| 450k KD | 7.0973 | 5.8529 | 3.9371 | 1.5361 | 0.8385 | 0.2494 |
| 550k KD | 7.1112 | 6.1827 | 3.9371 | 2.1448 | 0.8348 | 0.2564 |

## Direct Comparison To The KD Students

### Lightweight baseline

Smoothing improved the lightweight baseline modestly:

- RMSE: `8.3579 -> 8.0578`
- absolute RMSE gain: `0.3001`
- MAE: `4.9846 -> 4.8008`
- R²: `0.7956 -> 0.8065`

However, the smoothed lightweight baseline still underperformed every retained KD student:

- versus 200k KD: `+0.8162` RMSE
- versus 250k KD: `+0.7511` RMSE
- versus 450k KD: `+0.9605` RMSE
- versus 550k KD: `+0.9466` RMSE

Fold-wise, smoothing improved 9 of 18 folds for the lightweight baseline.

### Wide baseline

For the wide baseline, smoothing was not beneficial overall:

- RMSE: `7.6102 -> 7.7452`
- absolute RMSE change: `-0.1350` in favour of the original unsmoothed wide baseline
- MAE: `4.2724 -> 4.4426`
- R²: `0.8204 -> 0.8120`

The smoothed wide baseline also underperformed every retained KD student:

- versus 200k KD: `+0.5036` RMSE
- versus 250k KD: `+0.4385` RMSE
- versus 450k KD: `+0.6479` RMSE
- versus 550k KD: `+0.6340` RMSE

Fold-wise, smoothing improved only 7 of 18 folds for the wide baseline.

## Interpretation

The ablation does not support the claim that KD gains can be explained mainly by a smoothing effect on the targets.

What is supported:

- Smoothing gave the lightweight baseline a small improvement.
- Smoothing did not recover the magnitude of the KD gains.
- The wide baseline performed better without smoothing than with smoothing.
- Every retained KD student still outperformed both smoothed baselines on mean clean LOSO RMSE.
- The best retained model in this comparison remained the 450k KD student.

The most defensible conclusion is:

> Simple target smoothing alone does not account for the performance gains observed under knowledge distillation. At best, it provides a modest benefit for the smaller baseline model, while the retained KD students still achieve lower clean degree-scale RMSE, lower MAE, and higher R² overall.

## Suggested Dissertation Wording

“An additional ablation was introduced to test whether the gains attributed to knowledge distillation could instead be explained by smoother supervision targets. For both IMU-only baseline students, the training targets were filtered independently per joint using a Gaussian 1D temporal smoother (`sigma = 1.0`, kernel size `7`), while IMU inputs, LOSO folds, optimisation settings, and final evaluation against the original unsmoothed targets were left unchanged. Smoothing produced only a modest improvement for the lightweight baseline and degraded the wider baseline. In both cases, the resulting smoothed baselines remained worse than all retained KD students on clean degree-scale LOSO RMSE, indicating that the KD gains cannot be explained primarily by simple target smoothing.”
