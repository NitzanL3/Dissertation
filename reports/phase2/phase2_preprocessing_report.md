# Phase 2 Preprocessing Report

## Config
- data_root: ./data
- resample_hz: 100
- segmentation mode: fixed_windows
- imu_select_mode: strict
- imu_modalities: ['quat']

## Summary
- processed_trials: 54
- windows_total: 28316
- subjects_processed: 18

## QC Plots
- figures/austra_ng_resample.png
- figures/austra_gwo_resample.png
- figures/austra_rgs_resample.png
- figures/darryl_ng_resample.png
- figures/darryl_gwo_resample.png
- figures/darryl_rgs_resample.png

## Target joint set for generalisation
- preset: generalise_all
- preset_joint_list: ['pelvis_tilt', 'hip_flexion_r', 'knee_angle_r', 'ankle_angle_r', 'hip_flexion_l', 'knee_angle_l', 'ankle_angle_l']
- indegrees_summary: {'yes': 54, 'no': 0, 'unknown': 0}
