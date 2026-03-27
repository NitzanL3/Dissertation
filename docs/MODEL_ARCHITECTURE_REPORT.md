# Model Architecture Report

## 1. Executive Summary
The repo implements three distinct model roles.

- **Teacher**: a **joint-angle-to-joint-angle** temporal regressor, implemented as a 3-block TCN followed by a **bidirectional LSTM** and a per-time-step linear head. The actual recorded LOSO run is [phase4 teacher run]( /Users/nitzanlahav/Desktop/Dis/runs/2026-02-05/phase4_train_teacher_184944/config_snapshot.yaml ) using [phase4 config]( /Users/nitzanlahav/Desktop/Dis/configs/phase4_teacher.yaml ).
- **Baseline student**: an **IMU-to-angle** model with the same overall pattern but smaller width: 3-block TCN + **bidirectional LSTM** + linear head. The actual recorded LOSO run is [phase5 baseline run]( /Users/nitzanlahav/Desktop/Dis/runs/2026-02-05/phase5_train_student_baseline_231222/config_snapshot.yaml ) using [phase5 config]( /Users/nitzanlahav/Desktop/Dis/configs/phase5_student_baseline.yaml ).
- **KD student**: the same `StudentModel` class, but trained with a mixed hard/soft regression loss against the frozen teacher. There are **two evidence-backed KD endpoints**:
  - **Downstream dissertation-analysis KD model**: `phase6_compact_kd_compact_250k_simple`, used again in Phases 7 and 8.
  - **Later best-performance Phase 6 sweep variant**: `kd_compact_550k_est`, saved in the March 7 full run and explicitly archived in [SAVED_550K_OUTPUTS.md]( /Users/nitzanlahav/Desktop/Dis/runs/2026-03-07/phase6_compact5_full_run/SAVED_550K_OUTPUTS.md ).

Why these models were chosen, based on code and runs: the teacher supplies a strong temporal prior in angle space; the baseline tests pure IMU-to-angle learning; KD transfers the teacher's smoother trajectory behavior into an IMU-only student.

## 2. Evidence Map
- [student architecture]( /Users/nitzanlahav/Desktop/Dis/src/gaitkd/models/student.py ): core student class, TCN block, recurrent block, regression head.
- [teacher architecture]( /Users/nitzanlahav/Desktop/Dis/src/gaitkd/models/teacher.py ): core teacher class.
- [distillation utilities]( /Users/nitzanlahav/Desktop/Dis/src/gaitkd/distillation.py ): KD loss, teacher freezing/loading, teacher-output caching.
- [Phase 2 preprocessing]( /Users/nitzanlahav/Desktop/Dis/scripts/phase2_preprocess.py ): actual input channels, windowing, target joints, saved manifest fields.
- [Phase 2 config]( /Users/nitzanlahav/Desktop/Dis/configs/phase2.yaml ): 100 Hz, 2.0 s windows, 0.5 s hop, quaternion-only IMU selection, 7 target joints.
- [teacher training script]( /Users/nitzanlahav/Desktop/Dis/scripts/phase4_train_teacher.py ): teacher training loop and validation logic.
- [baseline training script]( /Users/nitzanlahav/Desktop/Dis/scripts/phase5_train_student_baseline.py ): baseline training loop and subject-level validation choice.
- [KD training script]( /Users/nitzanlahav/Desktop/Dis/scripts/phase6_train_student_distilled.py ): KD losses, cache mode, parameter-budget search, sweep logic.
- [teacher run snapshot]( /Users/nitzanlahav/Desktop/Dis/runs/2026-02-05/phase4_train_teacher_184944/config_snapshot.yaml ) and [metrics]( /Users/nitzanlahav/Desktop/Dis/runs/2026-02-05/phase4_train_teacher_184944/metrics.json ): actual teacher run.
- [baseline run snapshot]( /Users/nitzanlahav/Desktop/Dis/runs/2026-02-05/phase5_train_student_baseline_231222/config_snapshot.yaml ) and [metrics]( /Users/nitzanlahav/Desktop/Dis/runs/2026-02-05/phase5_train_student_baseline_231222/metrics.json ): actual baseline run.
- [KD compact 250k run]( /Users/nitzanlahav/Desktop/Dis/runs/2026-02-19/phase6_train_student_distilled_102007/phase6_compact_kd_compact_250k_simple/metrics.json ) and [config snapshot]( /Users/nitzanlahav/Desktop/Dis/runs/2026-02-19/phase6_train_student_distilled_102007/phase6_compact_kd_compact_250k_simple/config_snapshot.json ): downstream KD model.
- [KD 250k param sanity table]( /Users/nitzanlahav/Desktop/Dis/runs/2026-02-19/phase6_train_student_distilled_102007/tables/param_sanity_check.csv ): shows actual post-budget architecture.
- [Phase 7 robustness snapshot]( /Users/nitzanlahav/Desktop/Dis/runs/2026-02-21/phase7_evaluate_robustness_115140/config_snapshot.json ) and [Phase 8 interpretability snapshot]( /Users/nitzanlahav/Desktop/Dis/runs/2026-02-21/phase8_interpretability_153009/config_snapshot.yaml ): prove Phases 7 and 8 use the 250k KD architecture.
- [March 7 compact full run snapshot]( /Users/nitzanlahav/Desktop/Dis/runs/2026-03-07/phase6_compact5_full_run/phase6_compact_kd_compact_550k_est/config_snapshot.json ) and [metrics]( /Users/nitzanlahav/Desktop/Dis/runs/2026-03-07/phase6_compact5_full_run/phase6_compact_kd_compact_550k_est/metrics.json ): later best-performing full Phase 6 run.
- [Phase 9 efficiency config]( /Users/nitzanlahav/Desktop/Dis/configs/phase9_efficiency_deployment.yaml ) and [March 7 phase9 run]( /Users/nitzanlahav/Desktop/Dis/runs/2026-03-07/phase9_efficiency_kd_compact_150k_est/config_snapshot.yaml ): deployment-oriented model choice.

## 3. Baseline Student Architecture
**Class/file**: `StudentModel` in [student.py]( /Users/nitzanlahav/Desktop/Dis/src/gaitkd/models/student.py )  
**Actual run/config**: [phase5 run snapshot]( /Users/nitzanlahav/Desktop/Dis/runs/2026-02-05/phase5_train_student_baseline_231222/config_snapshot.yaml ), [phase5 config]( /Users/nitzanlahav/Desktop/Dis/configs/phase5_student_baseline.yaml )  
**Input/output**: `(B, 200, 36)` IMU quaternion window -> `(B, 200, 7)` joint-angle trajectories.  
**Targets**: `pelvis_tilt`, `hip_flexion_r`, `knee_angle_r`, `ankle_angle_r`, `hip_flexion_l`, `knee_angle_l`, `ankle_angle_l`.  
**Trainable params**: **119,559** (computed by instantiating the configured model).

**Layers in order**
1. TCN block 1: Conv1d `36 -> 32`, kernel `5`, ReLU, Dropout `0.2`, Conv1d `32 -> 32`, ReLU, Dropout `0.2`
2. TCN block 2: Conv1d `32 -> 32`, kernel `5`, ReLU, Dropout `0.2`, Conv1d `32 -> 32`, ReLU, Dropout `0.2`
3. TCN block 3: Conv1d `32 -> 64`, kernel `5`, ReLU, Dropout `0.2`, Conv1d `64 -> 64`, ReLU, Dropout `0.2`
4. Recurrent block: **1-layer bidirectional LSTM**, hidden size `64`
5. Regression head: Linear `128 -> 7` at every time step

**Important structural choices**
- No residual or skip connections
- No batch/layer normalization
- Activation is always `ReLU`
- Classification head exists in code but is **disabled**
- Config says recurrent dropout `0.1`, but because `num_layers=1`, PyTorch applies **effective recurrent dropout = 0.0**

**Forward pass**
The baseline receives a 2-second IMU quaternion window from Phase 2. The 36 channels are transposed into channel-first form and passed through three temporal convolution blocks to learn local motion patterns. The features are transposed back to sequence-first form and fed to a bidirectional LSTM, which adds longer-range temporal context from both past and future within the window. A linear layer then maps each time-step feature vector to the 7 output angles, producing a full 200-sample trajectory per joint.

## 4. Teacher Architecture
**Class/file**: `TeacherModel` in [teacher.py]( /Users/nitzanlahav/Desktop/Dis/src/gaitkd/models/teacher.py )  
**Actual run/config**: [phase4 run snapshot]( /Users/nitzanlahav/Desktop/Dis/runs/2026-02-05/phase4_train_teacher_184944/config_snapshot.yaml ), [phase4 config]( /Users/nitzanlahav/Desktop/Dis/configs/phase4_teacher.yaml )  
**Input/output**: `(B, 200, 7)` angle window -> `(B, 200, 7)` angle window.  
**Trainable params**: **453,063**.

**Layers in order**
1. TCN block 1: Conv1d `7 -> 64`, kernel `5`, ReLU, Dropout `0.2`, Conv1d `64 -> 64`, ReLU, Dropout `0.2`
2. TCN block 2: Conv1d `64 -> 64`, kernel `5`, ReLU, Dropout `0.2`, Conv1d `64 -> 64`, ReLU, Dropout `0.2`
3. TCN block 3: Conv1d `64 -> 128`, kernel `5`, ReLU, Dropout `0.2`, Conv1d `128 -> 128`, ReLU, Dropout `0.2`
4. Recurrent block: **1-layer bidirectional LSTM**, hidden size `128`
5. Regression head: Linear `256 -> 7` per time step

**Important structural choices**
- Same no-residual/no-normalization pattern as the student
- Always bidirectional LSTM
- Classification head available in code, **disabled in the actual run**
- Same PyTorch nuance: configured LSTM dropout `0.1`, but effective recurrent dropout is `0.0` because there is only one recurrent layer

**Forward pass**
The teacher receives the target angle trajectory itself, not IMU data. It first learns local temporal patterns in joint-angle space via the TCN, then refines them with a bidirectional LSTM. The output linear head reconstructs the 7 angle trajectories time step by time step. In practice this makes the teacher an angle-space temporal smoother/denoiser, which is why its outputs are useful KD targets.

## 5. KD Student Architecture
### Main downstream dissertation KD model
**Class/file**: still `StudentModel` in [student.py]( /Users/nitzanlahav/Desktop/Dis/src/gaitkd/models/student.py )  
**Actual run/config**: [phase6 compact 250k metrics]( /Users/nitzanlahav/Desktop/Dis/runs/2026-02-19/phase6_train_student_distilled_102007/phase6_compact_kd_compact_250k_simple/metrics.json ), [phase6 snapshot]( /Users/nitzanlahav/Desktop/Dis/runs/2026-02-19/phase6_train_student_distilled_102007/phase6_compact_kd_compact_250k_simple/config_snapshot.json ), [param sanity table]( /Users/nitzanlahav/Desktop/Dis/runs/2026-02-19/phase6_train_student_distilled_102007/tables/param_sanity_check.csv )  
**Input/output**: `(B, 200, 36)` -> `(B, 200, 7)`  
**Actual params**: **234,055**

**Actual architecture used after parameter-budget search**
1. TCN block 1: Conv1d `36 -> 64`, kernel `5`, ReLU, Dropout `0.2`, Conv1d `64 -> 64`, ReLU, Dropout `0.2`
2. TCN block 2: Conv1d `64 -> 64`, kernel `5`, ReLU, Dropout `0.2`, Conv1d `64 -> 64`, ReLU, Dropout `0.2`
3. TCN block 3: Conv1d `64 -> 128`, kernel `5`, ReLU, Dropout `0.2`, Conv1d `128 -> 128`, ReLU, Dropout `0.2`
4. Recurrent block: **1-layer unidirectional GRU**, hidden size `64`
5. Regression head: Linear `64 -> 7`

Important nuance: the preset name uses `rnn_type: bigru`, but the actual final config used later in Phases 7 and 8 sets `bidirectional: false`, so the instantiated block is a **plain GRU**, not a bidirectional GRU.

### Later Phase 6 best-performance variant
The March 7 full run [550k snapshot]( /Users/nitzanlahav/Desktop/Dis/runs/2026-03-07/phase6_compact5_full_run/phase6_compact_kd_compact_550k_est/config_snapshot.json ) used:
- TCN channels `[96, 128, 128]`
- **1-layer bidirectional LSTM**, hidden `96`
- Params **546,183**
- Mean RMSE **0.3910**

This is better-performing than the 250k model, but it is **larger than the teacher**, so it is a different trade-off.

## 6. Knowledge Distillation Pipeline
**Teacher input**: normalized angle windows `(B,200,7)`  
**Student input**: normalized IMU quaternion windows `(B,200,36)`  
**Teacher frozen?** Yes. [distillation.py]( /Users/nitzanlahav/Desktop/Dis/src/gaitkd/distillation.py ) sets `model.eval()` and `requires_grad=False` for all teacher parameters.  
**What is matched?** Only the **teacher regression outputs**. Hidden features are **not** matched, even though `forward_features()` exists for both models.  
**Teacher used at inference?** No. Only during KD training or teacher-only evaluation.

**Losses actually used**
- Hard loss: `MSE(student_pred, ground_truth)`
- Soft loss: `MSE(student_pred, teacher_pred) * T^2`
- Smoothness loss: `MSE(Δ student_pred, Δ teacher_pred)` if `beta > 0`

**Actual KD hyperparameters**
- 250k downstream KD model: `alpha=0.6`, `temperature=1.0`, `beta=0.1`, `cache_mode=cached`, `alpha_schedule=constant`, `early_stopping_patience=6`, `max_epochs=30`, [metrics]( /Users/nitzanlahav/Desktop/Dis/runs/2026-02-19/phase6_train_student_distilled_102007/phase6_compact_kd_compact_250k_simple/metrics.json )
- 550k March full run: same KD hyperparameters, [metrics]( /Users/nitzanlahav/Desktop/Dis/runs/2026-03-07/phase6_compact5_full_run/phase6_compact_kd_compact_550k_est/metrics.json )

**Training differences**
- **Teacher training**: angle->angle, plain regression loss, random 10% validation split from remaining windows.
- **Baseline training**: IMU->angle, plain regression loss, one whole training subject used as validation subject.
- **KD training**: IMU->angle, same student backbone family, but each batch also uses teacher outputs from angle windows and optimizes the combined KD loss above.

**What matters most architecturally**
- The **teacher's angle-space input** lets it learn a cleaner temporal prior than an IMU-only model.
- The **student TCN** captures short-term local motion patterns; the **RNN** captures window-level temporal context.
- In the compact KD model, the main compression lever is the recurrent block: the pipeline moves from BiLSTM to a **smaller unidirectional GRU** while retaining the wider TCN.

## 7. Architecture Comparison Table

| Model | Actual run | Input | Backbone | Recurrent block | Output | Params | Training regime | Inference |
|---|---|---|---|---|---|---:|---|---|
| Teacher | Feb 5 Phase 4 | `200x7` angles | TCN `[64,64,128]`, k=5 | 1-layer BiLSTM, h=128 | `200x7` angles | 453,063 | Supervised regression | Teacher only |
| Baseline student | Feb 5 Phase 5 | `200x36` IMU quats | TCN `[32,32,64]`, k=5 | 1-layer BiLSTM, h=64 | `200x7` angles | 119,559 | Supervised regression | Yes |
| KD student, downstream analysis | Feb 19 Phase 6 `250k_simple` | `200x36` IMU quats | TCN `[64,64,128]`, k=5 | 1-layer GRU, h=64, uni | `200x7` angles | 234,055 | KD: hard + soft + smooth | Yes |
| KD student, later best Phase 6 sweep | Mar 7 Phase 6 `550k_est` | `200x36` IMU quats | TCN `[96,128,128]`, k=5 | 1-layer BiLSTM, h=96 | `200x7` angles | 546,183 | KD: hard + soft + smooth | Yes |
| Deployment KD model | Mar 7 Phase 9 `150k_est` | `200x36` IMU quats | TCN `[48,64,64]`, k=5 | 1-layer BiGRU, h=64 | `200x7` angles | 148,135 | Loaded checkpoint only | Yes |

## 8. Poster-Ready Summary
The dissertation uses a temporal convolutional plus recurrent pipeline to estimate 7 lower-limb joint-angle trajectories from 2-second IMU windows. The teacher model operates in joint-angle space: it takes a 200-sample, 7-channel angle sequence, passes it through three 1D convolutional blocks and a bidirectional LSTM, and reconstructs the same 7 trajectories. The baseline student uses the same idea for IMU-to-angle regression, but with a smaller TCN and recurrent block and a 36-channel quaternion IMU input. Knowledge distillation trains the student not only against ground truth angles, but also against the frozen teacher's smoother output trajectories. This improves the IMU-only model by transferring temporal structure learned in angle space, while allowing smaller student variants for robustness and deployment studies.

## 9. Dissertation-Ready Technical Summary
Phase 2 preprocessing fixes the model interface. Trials are resampled to 100 Hz, segmented into fixed 2.0 s windows with 0.5 s hop, and restricted to quaternion IMU channels only, yielding 36-channel inputs. Each window contains 200 time steps and 7 target joint trajectories: pelvis tilt, bilateral hip flexion, knee angle, and ankle angle. The teacher and student models both use temporal convolution followed by sequence modeling, but they differ in modality and capacity.

The teacher model is implemented in `TeacherModel` and was trained in the recorded LOSO run on February 5, 2026. Its input is the ground-truth 7-channel angle trajectory itself. The architecture consists of three Conv1d blocks with channel widths 64, 64, and 128, each block using two kernel-size-5 convolutions with ReLU activations and dropout 0.2. These features are passed to a single-layer bidirectional LSTM with hidden size 128, and a linear head maps the 256-dimensional recurrent output at each time step back to 7 angle values. In the recorded configuration, only the regression head is enabled; the optional classification head is unused.

The baseline IMU student is implemented by `StudentModel` and shares the same overall structure. In the actual Phase 5 run, it receives a 36-channel IMU quaternion sequence, applies three TCN blocks with widths 32, 32, and 64, then a single-layer bidirectional LSTM with hidden size 64, and finally a linear projection to 7 joint outputs per time step. This model has 119,559 trainable parameters. No residual links or normalization layers are used in either teacher or student; all temporal modeling is handled by the TCN and recurrent block.

Knowledge distillation reuses the student architecture but changes the training objective. The teacher is loaded from the corresponding LOSO checkpoint, switched to evaluation mode, and fully frozen. During training, the teacher receives the normalized target angle window and produces a soft angle trajectory. The student receives the normalized IMU window and is optimized with a composite loss: `(1-alpha)` times hard MSE to the ground truth, plus `alpha` times soft MSE to the teacher output scaled by `T^2`, plus an optional derivative-matching term weighted by `beta`. In the main compact downstream KD run, `alpha=0.6`, `T=1.0`, and `beta=0.1`, with cached teacher outputs. The compact 250k model ultimately used a wider TCN `[64,64,128]` but a smaller single-layer unidirectional GRU with hidden size 64, reducing the model to 234,055 parameters while improving mean RMSE over the baseline. Later Phase 6 sweeps explored larger KD students, including a 546,183-parameter bidirectional LSTM variant with the best full-run RMSE, showing that the repo contains both compact and accuracy-first distilled endpoints.

## 10. Open Questions / Ambiguities
- **Which KD model is the final dissertation model?**  
  Evidence conflicts slightly:
  - Phases 7 and 8 explicitly use [the 250k KD model]( /Users/nitzanlahav/Desktop/Dis/runs/2026-02-21/phase8_interpretability_153009/config_snapshot.yaml ).
  - The later March 7 Phase 6 full run explicitly archives [the 550k KD model]( /Users/nitzanlahav/Desktop/Dis/runs/2026-03-07/phase6_compact5_full_run/SAVED_550K_OUTPUTS.md ).  
  Manual decision needed: use `250k_simple` if the poster/dissertation emphasizes compactness and downstream analyses; use `550k_est` if it emphasizes best final RMSE.
- **Units of the angle targets** are not stated explicitly in the inspected training/config files. This would require manual confirmation from the raw OpenSim export conventions or extra preprocessing docs.
- **Teacher interpretation** is inferred from the code path `x=angles`, `y_reg=angles`; the repo does not explicitly label it as "denoiser" in training code, though that behavior is strongly supported by the implementation.

## Figure/Diagram Suggestions
- A single pipeline diagram: `36-channel IMU window -> TCN -> RNN -> linear head -> 7 angle trajectories`, with a parallel teacher branch `7 angles -> TCN -> BiLSTM -> 7 angles`.
- A compact architecture table comparing teacher, baseline student, and KD student widths/hidden sizes/params.
- A KD training-only schematic showing `ground-truth angles -> frozen teacher -> soft targets` and the three loss terms.
- A Phase 2 input panel showing `2.0 s`, `100 Hz`, `200 samples`, `36 quaternion channels`, `7 targets`.
- One small results callout box: baseline RMSE vs KD RMSE vs teacher RMSE for the chosen final KD variant.
