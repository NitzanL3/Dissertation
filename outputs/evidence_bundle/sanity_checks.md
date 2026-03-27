# Sanity Checks

- [PASS] manifest_path_consistent: baseline=./data/processed/phase2/manifests/windows_manifest.csv kd=./data/processed/phase2/manifests/windows_manifest.csv teacher=./data/processed/phase2/manifests/windows_manifest.csv
- [PASS] target_joints_consistent: n_joints=7
- [PASS] fold_norm_enabled: baseline and kd fold_normalization.enabled
- [PASS] window_shapes_valid: imu_shape=(200, 36) angles_shape=(200, 7)
- [PASS] channel_count_match: channels=36
- [PASS] sampling_rate_present: fs=100.0
- [PASS] variance_not_collapsed: median_std_ratio=1.745
- [PASS] units_likely_degrees: p95_gt_p2p=24.448

## Notes
- Teacher-vs-KD overlays skipped: 0
