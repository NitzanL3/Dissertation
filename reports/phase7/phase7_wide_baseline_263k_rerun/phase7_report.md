# Phase 7 Evaluation & Robustness Report

## Clean Evaluation (LOSO)
- baseline: RMSE 8.1832±5.7928, R2 0.8010±0.2561, MAE 4.6922±1.8945
- kd: RMSE 7.3068±6.2605, R2 0.8222±0.2736, MAE 4.0648±2.1477
- teacher: RMSE 2.7501±1.9906, R2 0.9777±0.0296, MAE 1.6309±0.6637

- KD beats baseline in 13/18 folds (72.2%)

## Robustness Highlights
- Robustness evaluated under configured perturbations (see tables/robustness_summary.csv).
- Quaternion perturbations use multiplicative rotations to preserve valid orientations.
- Component-wise Gaussian noise is kept as a diagnostic and can renormalize quaternions.

## Paired Statistics (RMSE, KD vs Baseline)
- mean_diff: -0.876472
- 95% CI: [-1.441746, -0.236927]
- p_value (wilcoxon): 0.015930

## Validity Checks
- Angles are degrees (Phase 2 indegrees_summary): {'yes': 54, 'no': 0, 'unknown': 0}
- Checkpoint target joints verified against config target_joints.
- Teacher checkpoints loaded per held-out subject (no leakage).
- Fold normalization uses train-only stats when enabled.
- Windowing: segmentation=fixed_windows, overlap=404.71

## Outputs
- clean_metrics_by_fold.csv: runs/2026-04-10/phase7_wide_baseline_263k_rerun/tables/clean_metrics_by_fold.csv
- per_joint_rmse_by_fold.csv: runs/2026-04-10/phase7_wide_baseline_263k_rerun/tables/per_joint_rmse_by_fold.csv
- robustness_by_fold.csv: runs/2026-04-10/phase7_wide_baseline_263k_rerun/tables/robustness_by_fold.csv
- robustness_summary.csv: runs/2026-04-10/phase7_wide_baseline_263k_rerun/tables/robustness_summary.csv
- paired_stats_rmse.csv: runs/2026-04-10/phase7_wide_baseline_263k_rerun/tables/paired_stats_rmse.csv
- plots: runs/2026-04-10/phase7_wide_baseline_263k_rerun/plots

## Teacher Note
- Teacher uses angles→angles input/output and is included as context, not as the same inference task.
