# Interpretability and KD Findings

## Key Findings
- Mean RMSE improved from 0.4893 (baseline) to 0.4061 (KD).
- Median RMSE improved from 0.3653 (baseline) to 0.2713 (KD).
- Subject-level improvement rate: 83.3% (15/18).
- Worst-3 baseline subjects and KD RMSE: austra:1.278->1.280, gregers:0.887->0.546, yaxkin:0.841->0.611
- Worst-3 KD subjects: austra:1.280, etsuko:0.935, erna:0.696
- Interpretability top channel set is pelvis-dominant; top sensor group: XSens_Pelvis.
- Dynamics check: median std-ratio baseline=2.016, kd=1.440; median deriv-RMSE baseline=0.140, kd=0.105.

## Biomechanical Interpretation
- Pelvis-dominance is plausible because pelvis orientation captures global trunk-to-limb coordination and phase progression cues that inform bilateral hip, knee, and ankle trajectories.

## Limitations
- Saliency methods indicate sensitivity, not causality.
- Integrated Gradients depends on baseline choice (here: zero baseline from Phase 8 run).
- No explicit gait-event annotations were used; temporal analysis is window-relative rather than stance/swing-event aligned.

## Artifact References
- LOSO comparison: tables/loso_comparison.csv
- Dynamics metrics: tables/dynamics_metrics.csv
- Top attribution tables: tables/attribution_top_channels_overall.csv and tables/attribution_top_channels_by_joint.csv
- Key plots: plots/loso_rmse_bar.png, plots/loso_rmse_delta.png, plots/attribution_heatmap_overall.png, plots/attribution_by_joint_grid.png
- Overlay plots: plots/overlays/*.png
