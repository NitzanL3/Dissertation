# Phase 5 Student Baseline Report

## Summary
- folds: 18
- mean_rmse_deg: 7.7452
- std_rmse_deg: 6.1116
- mean_mae_deg: 4.4426
- std_mae_deg: 2.2385
- mean_r2: 0.8120

- target_joints: ['pelvis_tilt', 'hip_flexion_r', 'knee_angle_r', 'ankle_angle_r', 'hip_flexion_l', 'knee_angle_l', 'ankle_angle_l']

## Supervision
- target smoothing: enabled (`gaussian`, sigma=1.0, kernel_size=7)
- smoothing applied to training targets only; validation and final test metrics use unsmoothed targets

## Per-Fold Metrics
| subject | rmse_deg | mae_deg | r2 | n_windows |
|---|---|---|---|---|
| austra | 28.0416 | 7.2217 | -0.0520 | 1918 |
| darryl | 2.5819 | 1.9260 | 0.9769 | 1463 |
| elodie | 5.4624 | 4.1694 | 0.9485 | 1629 |
| erna | 9.8785 | 6.6834 | 0.7421 | 1478 |
| etsuko | 14.5084 | 8.2296 | 0.4200 | 1471 |
| gregers | 12.5211 | 7.5555 | 0.6642 | 1521 |
| hamit | 3.6117 | 2.5022 | 0.9492 | 1478 |
| julia | 4.4431 | 2.9505 | 0.9473 | 1436 |
| jung-hee | 3.3082 | 2.5738 | 0.9622 | 1392 |
| katee | 6.7710 | 3.2504 | 0.8875 | 1393 |
| latifah | 3.7080 | 2.8244 | 0.9597 | 1579 |
| laurel | 6.6430 | 4.3692 | 0.8215 | 1262 |
| marquise | 6.3400 | 3.5523 | 0.8753 | 1781 |
| neves | 5.8028 | 4.2400 | 0.9008 | 1916 |
| rehema | 5.3440 | 3.6501 | 0.9375 | 1522 |
| rushda | 3.5692 | 2.6673 | 0.9615 | 1600 |
| yaxkin | 13.8872 | 9.3491 | 0.7324 | 1771 |
| ziri | 2.9919 | 2.2523 | 0.9805 | 1706 |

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
