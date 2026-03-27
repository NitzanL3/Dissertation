# Phase 7 Evaluation & Robustness Report

## Clean Evaluation (LOSO)
- baseline: RMSE 8.8498±5.9699, R2 0.7750±0.2613, MAE 5.3599±2.2720
- kd: RMSE 7.3068±6.2605, R2 0.8222±0.2736, MAE 4.0648±2.1477
- teacher: RMSE 2.7501±1.9906, R2 0.9777±0.0296, MAE 1.6309±0.6637

- KD beats baseline in 15/18 folds (83.3%)

## Robustness Highlights
- Robustness evaluated under configured perturbations (see tables/robustness_summary.csv).
- Quaternion perturbations use multiplicative rotations to preserve valid orientations.
- Component-wise Gaussian noise is kept as a diagnostic and can renormalize quaternions.

## Paired Statistics (RMSE, KD vs Baseline)
- mean_diff: -1.543093
- 95% CI: [-2.414286, -0.651352]
- p_value (wilcoxon): 0.002335

## Validity Checks
- Angles are degrees (Phase 2 indegrees_summary): {'yes': 54, 'no': 0, 'unknown': 0}
- Checkpoint target joints verified against config target_joints.
- Teacher checkpoints loaded per held-out subject (no leakage).
- Fold normalization uses train-only stats when enabled.
- Windowing: segmentation=fixed_windows, overlap=404.71

## Outputs
- clean_metrics_by_fold.csv: runs/2026-02-21/phase7_evaluate_robustness_115140/tables/clean_metrics_by_fold.csv
- per_joint_rmse_by_fold.csv: runs/2026-02-21/phase7_evaluate_robustness_115140/tables/per_joint_rmse_by_fold.csv
- robustness_by_fold.csv: runs/2026-02-21/phase7_evaluate_robustness_115140/tables/robustness_by_fold.csv
- robustness_summary.csv: runs/2026-02-21/phase7_evaluate_robustness_115140/tables/robustness_summary.csv
- paired_stats_rmse.csv: runs/2026-02-21/phase7_evaluate_robustness_115140/tables/paired_stats_rmse.csv
- plots: runs/2026-02-21/phase7_evaluate_robustness_115140/plots

## Teacher Note
- Teacher uses angles→angles input/output and is included as context, not as the same inference task.
