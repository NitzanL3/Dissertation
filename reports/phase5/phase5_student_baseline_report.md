# Phase 5 Student Baseline Report

## Summary
- folds: 18
- mean_rmse_deg: 8.3579
- std_rmse_deg: 5.8685
- mean_mae_deg: 4.9846
- std_mae_deg: 2.1964
- mean_r2: 0.7956

- target_joints: ['pelvis_tilt', 'hip_flexion_r', 'knee_angle_r', 'ankle_angle_r', 'hip_flexion_l', 'knee_angle_l', 'ankle_angle_l']

## Supervision
- target smoothing: disabled

## Per-Fold Metrics
| subject | rmse_deg | mae_deg | r2 | n_windows |
|---|---|---|---|---|
| austra | 28.1433 | 7.5481 | -0.0597 | 1918 |
| darryl | 3.8173 | 2.8790 | 0.9496 | 1463 |
| elodie | 8.3543 | 6.6042 | 0.8796 | 1629 |
| erna | 11.4757 | 7.9518 | 0.6520 | 1478 |
| etsuko | 14.2910 | 8.1319 | 0.4372 | 1471 |
| gregers | 13.2779 | 7.8472 | 0.6224 | 1521 |
| hamit | 4.1522 | 2.9631 | 0.9329 | 1478 |
| julia | 5.9844 | 4.1489 | 0.9044 | 1436 |
| jung-hee | 5.0718 | 3.7534 | 0.9112 | 1392 |
| katee | 6.9025 | 3.4584 | 0.8831 | 1393 |
| latifah | 4.6793 | 3.5382 | 0.9358 | 1579 |
| laurel | 6.0600 | 4.0260 | 0.8514 | 1262 |
| marquise | 5.4522 | 3.1177 | 0.9078 | 1781 |
| neves | 4.2730 | 2.9588 | 0.9462 | 1916 |
| rehema | 5.6491 | 3.9797 | 0.9302 | 1522 |
| rushda | 3.1221 | 2.3945 | 0.9706 | 1600 |
| yaxkin | 12.9673 | 9.3833 | 0.7667 | 1771 |
| ziri | 6.7692 | 5.0390 | 0.9002 | 1706 |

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
