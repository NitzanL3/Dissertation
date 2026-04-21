# Phase 5 Student Baseline Report

## Summary
- folds: 18
- mean_rmse_deg: 7.6102
- std_rmse_deg: 5.7841
- mean_mae_deg: 4.2724
- std_mae_deg: 1.9010
- mean_r2: 0.8204

- target_joints: ['pelvis_tilt', 'hip_flexion_r', 'knee_angle_r', 'ankle_angle_r', 'hip_flexion_l', 'knee_angle_l', 'ankle_angle_l']

## Supervision
- target smoothing: disabled

## Per-Fold Metrics
| subject | rmse_deg | mae_deg | r2 | n_windows |
|---|---|---|---|---|
| austra | 28.0914 | 7.1404 | -0.0558 | 1918 |
| darryl | 2.3595 | 1.7349 | 0.9807 | 1463 |
| elodie | 5.3792 | 4.0033 | 0.9501 | 1629 |
| erna | 10.9164 | 7.3681 | 0.6851 | 1478 |
| etsuko | 14.4234 | 8.3932 | 0.4268 | 1471 |
| gregers | 9.1986 | 4.5350 | 0.8188 | 1521 |
| hamit | 3.4925 | 2.5335 | 0.9525 | 1478 |
| julia | 6.4617 | 4.1204 | 0.8885 | 1436 |
| jung-hee | 3.9807 | 2.9909 | 0.9453 | 1392 |
| katee | 6.6680 | 2.4945 | 0.8909 | 1393 |
| latifah | 5.3675 | 4.0041 | 0.9156 | 1579 |
| laurel | 6.1383 | 4.0130 | 0.8476 | 1262 |
| marquise | 6.2757 | 3.4866 | 0.8779 | 1781 |
| neves | 4.7639 | 3.1976 | 0.9332 | 1916 |
| rehema | 5.4910 | 3.8862 | 0.9340 | 1522 |
| rushda | 2.3832 | 1.7704 | 0.9828 | 1600 |
| yaxkin | 9.9176 | 7.0115 | 0.8635 | 1771 |
| ziri | 5.6748 | 4.2195 | 0.9299 | 1706 |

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
