# Phase 8 Interpretability Report

## Methods
- Integrated Gradients (steps=16, mode=per_joint_scalar, baseline=zeros).
- Occlusion sensitivity (channel + 5 time segments).
- Permutation importance disabled.

## Findings (Summary)
- baseline: top sensor group = XSens_Pelvis
- baseline: top channel = XSens_Pelvis_QZ

## Time Phases
- Gait events not provided; reporting early/mid/late window segments (0-20%, 20-80%, 80-100%).

## Limitations
- Saliency reflects sensitivity, not causal influence.
- Stance/swing requires gait events; current analysis uses window segments as proxy.

## Outputs
- tables/attribution_summary.csv: runs/2026-04-10/phase8_wide_baseline_263k/tables/attribution_summary.csv
- tables/attribution_by_joint.csv: runs/2026-04-10/phase8_wide_baseline_263k/tables/attribution_by_joint.csv
- tables/example_windows_index.csv: runs/2026-04-10/phase8_wide_baseline_263k/tables/example_windows_index.csv
- plots/: runs/2026-04-10/phase8_wide_baseline_263k/plots
