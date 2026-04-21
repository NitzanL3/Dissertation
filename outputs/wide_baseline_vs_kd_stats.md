# Wide Baseline vs KD Students: Paired Fold-Wise Statistics

## Files Used

Primary fold-level source used for the paired analysis:

- `results/figures/clean_degree_rmse_six_models_fold_values.csv`

This file is the most appropriate source for final reporting because it is the retained fold-level input used to build the dissertation’s clean six-model degree-scale comparison.

Upstream source files feeding that fold-value table:

- wide baseline:
  - `results/phase5_wide_263k/per_subject_metrics.csv`
- KD students:
  - `runs/2026-03-15/phase7_200k_bigru/tables/clean_metrics_by_fold.csv`
  - `runs/2026-02-21/phase7_evaluate_robustness_115140/tables/clean_metrics_by_fold.csv`
  - `runs/2026-03-15/phase7_450k_bigru/tables/clean_metrics_by_fold.csv`
  - `runs/2026-03-15/phase7_550k_bilstm/tables/clean_metrics_by_fold.csv`

Implementation and outputs:

- script:
  - `scripts/compute_wide_baseline_vs_kd_stats.py`
- summary CSV:
  - `results/wide_baseline_vs_kd_stats/wide_baseline_vs_kd_stats_summary.csv`
- raw paired fold values:
  - `results/wide_baseline_vs_kd_stats/wide_baseline_vs_kd_paired_fold_values.csv`

## Analysis Method

- Paired unit of analysis: LOSO held-out subject fold (`n = 18`)
- Metric analysed: clean RMSE in degrees
- Difference definition: `KD RMSE - Wide baseline RMSE`
  - negative values mean the KD model is better
- Wins/losses/ties:
  - win = `KD RMSE < Wide baseline RMSE`
  - loss = `KD RMSE > Wide baseline RMSE`
  - tie = exact equality
- Bootstrap confidence interval:
  - statistic: mean paired difference
  - method: nonparametric bootstrap over the 18 fold differences
  - resamples: `5000`
  - confidence level: `95%`
  - implementation reused from `src/gaitkd/stats.py`
- Hypothesis test:
  - two-sided Wilcoxon signed-rank test
  - implementation reused from `src/gaitkd/stats.py`
- Effect size:
  - matched-pairs rank-biserial correlation computed from the signed-rank structure
  - negative values indicate the KD model tends to have lower RMSE than the wide baseline

No ties occurred in these comparisons.

## Results Table

| Comparison | Wins | Losses | Ties | Mean diff (deg) | Median diff (deg) | 95% bootstrap CI | Wilcoxon p | Rank-biserial |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| 200k KD vs wide baseline | 11 | 7 | 0 | -0.3685 | -0.0469 | [-0.8834, 0.1246] | 0.3692 | -0.2515 |
| 250k KD vs wide baseline | 10 | 8 | 0 | -0.3034 | -0.5737 | [-0.8546, 0.3005] | 0.1674 | -0.3801 |
| 450k KD vs wide baseline | 12 | 6 | 0 | -0.5129 | -0.5667 | [-0.9738, -0.0621] | 0.0432 | -0.5439 |
| 550k KD vs wide baseline | 11 | 7 | 0 | -0.4990 | -0.5841 | [-1.0049, 0.0065] | 0.0483 | -0.5322 |

## Interpretation

### 200k KD vs wide baseline

The 200k KD student is better on average than the wide baseline, with a mean paired difference of `-0.3685 deg`, and it wins in `11/18` folds. However, the confidence interval includes zero and the Wilcoxon test is not significant (`p = 0.3692`). This supports a directional improvement, but not a statistically robust one in the retained fold set.

### 250k KD vs wide baseline

The 250k KD student also improves on average (`-0.3034 deg`) and has a more negative median difference (`-0.5737 deg`), but it wins only `10/18` folds and is not significant (`p = 0.1674`). Again, the result suggests a modest advantage over the wide baseline without strong statistical support.

### 450k KD vs wide baseline

The 450k KD student is the strongest comparison against the wide baseline. It wins `12/18` folds, has mean paired difference `-0.5129 deg`, median paired difference `-0.5667 deg`, and its bootstrap CI remains below zero (`[-0.9738, -0.0621]`). The Wilcoxon test is significant at the 0.05 level (`p = 0.0432`), with a moderate negative rank-biserial effect size (`-0.5439`).

### 550k KD vs wide baseline

The 550k KD student also shows a consistent improvement over the wide baseline, with mean paired difference `-0.4990 deg` and median paired difference `-0.5841 deg`. It wins `11/18` folds and reaches nominal significance (`p = 0.0483`), although its bootstrap interval nearly touches zero (`[-1.0049, 0.0065]`). This should be interpreted as supportive but slightly less stable than the 450k result.

## Overall Interpretation

The wide baseline closes a substantial part of the gap between the lightweight baseline and the KD students, and that changes the statistical story. Against the wide baseline, the compact KD students (200k and 250k) remain better on average, but their advantages are not statistically significant in the retained 18-fold paired analysis. By contrast, the larger KD students (450k and 550k) still show evidence of outperforming the wide baseline, with negative mean paired RMSE differences of approximately half a degree and Wilcoxon `p < 0.05`.

The most defensible summary is therefore:

> the wide baseline narrows the clean-performance gap materially, but it does not eliminate it; the strongest KD students, especially the 450k BiGRU and 550k BiLSTM, still remain ahead and are the most consistently better than the wide baseline across LOSO folds.

## Caveats

1. This analysis deliberately uses the same fold-level clean degree-scale context as the retained six-model reporting figure. It therefore relies on:
   - the wide baseline’s standalone clean evaluation file
   - the KD models’ clean fold metrics retained in phase 7 runs
   rather than on the wide baseline’s separate phase 7 robustness-run clean value.
2. This is appropriate for consistency with the dissertation’s main clean comparison, but it means the wide baseline clean RMSE used here (`7.6102 deg` mean across folds) is not the same as its clean RMSE within the phase 7 robustness pipeline (`8.1832 deg` mean across folds).
3. No multiple-comparison correction was applied here because the retained baseline-side phase 7 workflow did not implement one. If a stricter family-wise correction were required, the nominal significance of the 450k and 550k comparisons should be interpreted more cautiously.
