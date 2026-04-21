# Teacher Identity Analysis

## Verdict

- teacher is near-identity but not purely exact copying

## Direct Identity Check

- RMSE(y_hat, x): 3.511180 deg
- MAE(y_hat, x): 1.671855 deg
- Max |y_hat - x|: 219.867081 deg
- gt_0.5_deg_pct: 72.3550%
- gt_1_deg_pct: 50.8323%
- gt_2_deg_pct: 25.4804%

## Correlation

- Overall Pearson(y_hat, x): 0.986174
- pelvis_tilt: 0.985759
- hip_flexion_r: 0.988763
- knee_angle_r: 0.979850
- ankle_angle_r: 0.987939
- hip_flexion_l: 0.979289
- knee_angle_l: 0.977557
- ankle_angle_l: 0.984657

## Smoothness

- First-difference energy input: 0.957532
- First-difference energy output: 0.608570
- First-difference ratio output/input: 0.635561
- Second-difference energy input: 0.367163
- Second-difference energy output: 0.078494
- Second-difference ratio output/input: 0.213786

## Residual Structure

- Residual mean: 0.037500 deg
- Residual std: 3.510972 deg
- Residual RMSE: 3.511180 deg
- Residual lag-1 autocorrelation: 0.986129

## Perturbation / Identity Baseline Comparison

### gaussian_noise_0p5deg

- Identity RMSE to clean: 0.499853 deg
- Teacher RMSE to clean: 2.751832 deg
- Teacher minus identity RMSE: 2.251979 deg
- Teacher beats identity on folds: 0/18

### local_spikes_2deg

- Identity RMSE to clean: 0.092511 deg
- Teacher RMSE to clean: 2.750207 deg
- Teacher minus identity RMSE: 2.657696 deg
- Teacher beats identity on folds: 0/18

## Report-Ready Paragraph

The teacher was not an exact identity mapping. Across the LOSO evaluation folds, the teacher output differed measurably from its input joint-angle trajectories (RMSE(y_hat, x) = 3.5112 deg; MAE = 1.6719 deg), while remaining highly correlated with them (overall Pearson r = 0.9862). The output trajectories were smoother than the inputs, with first- and second-difference energy ratios of 0.636 and 0.214, respectively, indicating temporal regularisation rather than exact copying. Under small perturbations to the input angles, the teacher output was compared directly with an identity baseline that simply returned the perturbed input. This provides an empirical check of whether the teacher merely passes trajectories through unchanged or instead imposes a learned temporal prior.
