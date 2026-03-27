# Phase 6 Distilled Student Report

## Summary
- folds: 18
- mean_rmse: 0.4672
- std_rmse: 0.2844
- mean_r2: 0.7547

- target_joints: ['pelvis_tilt', 'hip_flexion_r', 'knee_angle_r', 'ankle_angle_r', 'hip_flexion_l', 'knee_angle_l', 'ankle_angle_l']

## Per-Fold Metrics
| subject | rmse | r2 | teacher_rmse | baseline_rmse | params_ok | n_windows |
|---|---|---|---|---|---|---|
| austra | 1.2806 | 0.3030 | 0.4793 | 1.2778 | False | 1918 |
| darryl | 0.1875 | 0.9429 | 0.0790 | 0.2334 | False | 1463 |
| elodie | 0.3876 | 0.9028 | 0.1930 | 0.5494 | False | 1629 |
| erna | 0.8115 | 0.1720 | 0.1162 | 0.7324 | False | 1478 |
| etsuko | 0.7012 | 0.2628 | 0.0855 | 0.7879 | False | 1471 |
| gregers | 0.6800 | 0.7055 | 0.3954 | 0.8867 | False | 1521 |
| hamit | 0.3158 | 0.9116 | 0.1066 | 0.2547 | False | 1478 |
| julia | 0.2833 | 0.8977 | 0.1309 | 0.3697 | False | 1436 |
| jung-hee | 0.2040 | 0.9556 | 0.0798 | 0.2896 | False | 1392 |
| katee | 0.3518 | 0.8331 | 0.1698 | 0.3709 | False | 1393 |
| latifah | 0.3314 | 0.8471 | 0.1304 | 0.3110 | False | 1579 |
| laurel | 0.3453 | 0.8753 | 0.1191 | 0.3608 | False | 1262 |
| marquise | 0.4208 | 0.7960 | 0.1743 | 0.3164 | False | 1781 |
| neves | 0.3333 | 0.9029 | 0.1345 | 0.2635 | False | 1916 |
| rehema | 0.4339 | 0.7920 | 0.1154 | 0.3586 | False | 1522 |
| rushda | 0.1957 | 0.9487 | 0.0858 | 0.1927 | False | 1600 |
| yaxkin | 0.8906 | 0.6071 | 0.1770 | 0.8408 | False | 1771 |
| ziri | 0.2557 | 0.9294 | 0.0988 | 0.4117 | False | 1706 |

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
