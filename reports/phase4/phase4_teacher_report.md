# Phase 4 Teacher Report

## Config
- manifest: ./data/processed/phase2/manifests/windows_manifest.csv
- use_labels: False

## Dataset
- windows: 28316
- subjects: 18
- joints: ['pelvis_tilt', 'hip_flexion_r', 'knee_angle_r', 'ankle_angle_r', 'hip_flexion_l', 'knee_angle_l', 'ankle_angle_l']
- window_length: 200

## Summary
- folds: 18
- mean_rmse: 0.1595
- std_rmse: 0.1048
- mean_r2: 0.9720

## Per-Fold Metrics
| subject | rmse | r2 | n_windows |
|---|---|---|---|
| austra | 0.4793 | 0.9037 | 1918 |
| darryl | 0.0790 | 0.9890 | 1463 |
| elodie | 0.1930 | 0.9753 | 1629 |
| erna | 0.1162 | 0.9827 | 1478 |
| etsuko | 0.0855 | 0.9885 | 1471 |
| gregers | 0.3954 | 0.8914 | 1521 |
| hamit | 0.1066 | 0.9887 | 1478 |
| julia | 0.1309 | 0.9776 | 1436 |
| jung-hee | 0.0798 | 0.9923 | 1392 |
| katee | 0.1698 | 0.9563 | 1393 |
| latifah | 0.1304 | 0.9751 | 1579 |
| laurel | 0.1191 | 0.9835 | 1262 |
| marquise | 0.1743 | 0.9612 | 1781 |
| neves | 0.1345 | 0.9824 | 1916 |
| rehema | 0.1154 | 0.9851 | 1522 |
| rushda | 0.0858 | 0.9894 | 1600 |
| yaxkin | 0.1770 | 0.9845 | 1771 |
| ziri | 0.0988 | 0.9888 | 1706 |

## Plots
- figures/rmse_per_subject.png
- figures/rmse_per_joint.png
