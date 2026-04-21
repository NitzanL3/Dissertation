# Phase 5 Student Baseline Report

## Summary
- folds: 18
- mean_rmse_deg: 8.0578
- std_rmse_deg: 5.6666
- mean_mae_deg: 4.8008
- std_mae_deg: 2.0344
- mean_r2: 0.8065

- target_joints: ['pelvis_tilt', 'hip_flexion_r', 'knee_angle_r', 'ankle_angle_r', 'hip_flexion_l', 'knee_angle_l', 'ankle_angle_l']

## Supervision
- target smoothing: enabled (`gaussian`, sigma=1.0, kernel_size=7)
- smoothing applied to training targets only; validation and final test metrics use unsmoothed targets

## Per-Fold Metrics
| subject | rmse_deg | mae_deg | r2 | n_windows |
|---|---|---|---|---|
| austra | 27.6749 | 7.7854 | -0.0247 | 1918 |
| darryl | 3.3513 | 2.5351 | 0.9611 | 1463 |
| elodie | 7.1322 | 5.4869 | 0.9122 | 1629 |
| erna | 11.8315 | 8.0084 | 0.6301 | 1478 |
| etsuko | 14.9684 | 8.9736 | 0.3826 | 1471 |
| gregers | 8.8075 | 4.6565 | 0.8338 | 1521 |
| hamit | 3.7548 | 2.7021 | 0.9451 | 1478 |
| julia | 7.6446 | 5.3286 | 0.8439 | 1436 |
| jung-hee | 3.4998 | 2.6489 | 0.9577 | 1392 |
| katee | 7.3845 | 4.2569 | 0.8662 | 1393 |
| latifah | 5.2501 | 3.8834 | 0.9192 | 1579 |
| laurel | 5.9497 | 3.9766 | 0.8568 | 1262 |
| marquise | 6.3700 | 3.7212 | 0.8742 | 1781 |
| neves | 4.5799 | 3.2828 | 0.9382 | 1916 |
| rehema | 5.7420 | 3.8165 | 0.9279 | 1522 |
| rushda | 5.1261 | 3.8246 | 0.9207 | 1600 |
| yaxkin | 11.6226 | 8.3990 | 0.8126 | 1771 |
| ziri | 4.3508 | 3.1286 | 0.9588 | 1706 |

## Plots
- figures/rmse_per_subject.png
- figures/rmse_per_joint.png
- figures/example_0.png
- figures/example_1.png
- figures/example_2.png
- figures/example_3.png
- figures/example_4.png
- figures/example_5.png
- figures/example_6.png
- figures/example_7.png
- figures/example_8.png
- figures/example_9.png
- figures/example_10.png
- figures/example_11.png
- figures/example_0.png
- figures/example_1.png
- figures/example_2.png
- figures/example_3.png
- figures/example_4.png
- figures/example_5.png
- figures/example_6.png
- figures/example_7.png
- figures/example_8.png
- figures/example_9.png
- figures/example_10.png
- figures/example_11.png
- figures/example_0.png
- figures/example_1.png
- figures/example_2.png
- figures/example_3.png
- figures/example_4.png
- figures/example_5.png
- figures/example_6.png
- figures/example_7.png
- figures/example_8.png
- figures/example_9.png
- figures/example_10.png
- figures/example_11.png
- figures/example_0.png
- figures/example_1.png
- figures/example_2.png
- figures/example_3.png
- figures/example_4.png
- figures/example_5.png
- figures/example_6.png
- figures/example_7.png
- figures/example_8.png
- figures/example_9.png
- figures/example_10.png
- figures/example_11.png
- figures/example_0.png
- figures/example_1.png
- figures/example_2.png
- figures/example_3.png
- figures/example_4.png
- figures/example_5.png
- figures/example_6.png
- figures/example_7.png
- figures/example_8.png
- figures/example_9.png
- figures/example_10.png
- figures/example_11.png
- figures/example_0.png
- figures/example_1.png
- figures/example_2.png
- figures/example_3.png
- figures/example_4.png
- figures/example_5.png
- figures/example_6.png
- figures/example_7.png
- figures/example_8.png
- figures/example_9.png
- figures/example_10.png
- figures/example_11.png
- figures/example_0.png
- figures/example_1.png
- figures/example_2.png
- figures/example_3.png
- figures/example_4.png
- figures/example_5.png
- figures/example_6.png
- figures/example_7.png
- figures/example_8.png
- figures/example_9.png
- figures/example_10.png
- figures/example_11.png
- figures/example_0.png
- figures/example_1.png
- figures/example_2.png
- figures/example_3.png
- figures/example_4.png
- figures/example_5.png
- figures/example_6.png
- figures/example_7.png
- figures/example_8.png
- figures/example_9.png
- figures/example_10.png
- figures/example_11.png
- figures/example_0.png
- figures/example_1.png
- figures/example_2.png
- figures/example_3.png
- figures/example_4.png
- figures/example_5.png
- figures/example_6.png
- figures/example_7.png
- figures/example_8.png
- figures/example_9.png
- figures/example_10.png
- figures/example_11.png
- figures/example_0.png
- figures/example_1.png
- figures/example_2.png
- figures/example_3.png
- figures/example_4.png
- figures/example_5.png
- figures/example_6.png
- figures/example_7.png
- figures/example_8.png
- figures/example_9.png
- figures/example_10.png
- figures/example_11.png
- figures/example_0.png
- figures/example_1.png
- figures/example_2.png
- figures/example_3.png
- figures/example_4.png
- figures/example_5.png
- figures/example_6.png
- figures/example_7.png
- figures/example_8.png
- figures/example_9.png
- figures/example_10.png
- figures/example_11.png
- figures/example_0.png
- figures/example_1.png
- figures/example_2.png
- figures/example_3.png
- figures/example_4.png
- figures/example_5.png
- figures/example_6.png
- figures/example_7.png
- figures/example_8.png
- figures/example_9.png
- figures/example_10.png
- figures/example_11.png
- figures/example_0.png
- figures/example_1.png
- figures/example_2.png
- figures/example_3.png
- figures/example_4.png
- figures/example_5.png
- figures/example_6.png
- figures/example_7.png
- figures/example_8.png
- figures/example_9.png
- figures/example_10.png
- figures/example_11.png
- figures/example_0.png
- figures/example_1.png
- figures/example_2.png
- figures/example_3.png
- figures/example_4.png
- figures/example_5.png
- figures/example_6.png
- figures/example_7.png
- figures/example_8.png
- figures/example_9.png
- figures/example_10.png
- figures/example_11.png
- figures/example_0.png
- figures/example_1.png
- figures/example_2.png
- figures/example_3.png
- figures/example_4.png
- figures/example_5.png
- figures/example_6.png
- figures/example_7.png
- figures/example_8.png
- figures/example_9.png
- figures/example_10.png
- figures/example_11.png
- figures/example_0.png
- figures/example_1.png
- figures/example_2.png
- figures/example_3.png
- figures/example_4.png
- figures/example_5.png
- figures/example_6.png
- figures/example_7.png
- figures/example_8.png
- figures/example_9.png
- figures/example_10.png
- figures/example_11.png
- figures/example_0.png
- figures/example_1.png
- figures/example_2.png
- figures/example_3.png
- figures/example_4.png
- figures/example_5.png
- figures/example_6.png
- figures/example_7.png
- figures/example_8.png
- figures/example_9.png
- figures/example_10.png
- figures/example_11.png
- figures/example_0.png
- figures/example_1.png
- figures/example_2.png
- figures/example_3.png
- figures/example_4.png
- figures/example_5.png
- figures/example_6.png
- figures/example_7.png
- figures/example_8.png
- figures/example_9.png
- figures/example_10.png
- figures/example_11.png
