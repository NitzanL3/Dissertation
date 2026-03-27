# Phase 1 Dataset Audit

## Config
- data_root: ./data
- max_subjects_to_scan: 999
- n_example_subjects: 3
- n_example_trials_per_subject: 2
- random_seed: 42

## Directory Summary
- Top-level entries:
  - augmented
  - austra
  - darryl
  - elodie
  - erna
  - etsuko
  - gregers
  - hamit
  - hans
  - julia
  - jung-hee
  - katee
  - latifah
  - laurel
  - marquise
  - neves
  - processed
  - rehema
  - rushda
  - yaxkin
  - ziri

## Subject/Trial Counts
- Subjects discovered: 21
- Avg trials per subject: 3.52
- Trials per subject: gwo, ng, phase2, rd, rgs

## File Type Distribution
| Extension | Count |
|---|---|
| .csv | 293 |
| .json | 76 |
| .mot | 146 |
| .npz | 36760 |
| .osim | 146 |
| .sto | 146 |
| .trc | 73 |
| .vtp | 6059 |
| .xml | 146 |

## Modality Coverage (from scanned trials)
| Modality | Trials | Coverage |
|---|---|---|
| imu | 74 | 100.0% |
| joint_angles | 73 | 98.6% |
| markers | 73 | 98.6% |
| labels | 74 | 100.0% |

## Label Counts
- Total segments: 1593
| Label | Count |
|---|---|
| rd_correct | 191 |
| rd_toes | 190 |
| rd_pronation | 190 |
| rd_supination | 189 |
| rgs_flexion | 186 |
| rgs_correct | 182 |
| rgs_abduction | 180 |
| rgs_stork | 176 |
| ng_v0 | 18 |
| ng_v1 | 18 |
| ng_v2 | 18 |
| gwo_v0 | 18 |
| gwo_v1 | 18 |
| gwo_v2 | 18 |
| ng_v3 | 1 |

## Example Trials
### ziri / ng
- Modalities: imu, joint_angles, labels, markers
- IMU sample rate: 100.00 Hz
- Joint sample rate: 100.00 Hz
- Alignment: overlap=210.10, start_offset=0.00
- Plot: figures/ziri_ng_imu_quat.png
- Plot: figures/ziri_ng_joint_angles.png
- Plot: figures/ziri_ng_labels.png

Segments (first 10):
| label_alias | start_time | end_time |
|---|---|---|
| ng_v0 | 6.94 | 44.87 |
| ng_v1 | 45.3 | 74.25 |
| ng_v2 | 74.26 | 105.06 |

### ziri / rgs
- Modalities: imu, joint_angles, labels, markers
- IMU sample rate: 100.00 Hz
- Joint sample rate: 100.00 Hz
- Alignment: overlap=452.39, start_offset=0.00
- Plot: figures/ziri_rgs_imu_quat.png
- Plot: figures/ziri_rgs_joint_angles.png
- Plot: figures/ziri_rgs_labels.png

Segments (first 10):
| label_alias | start_time | end_time |
|---|---|---|
| rgs_correct | 36.636 | 41.12039 |
| rgs_correct | 41.12 | 46.38956 |
| rgs_correct | 46.39 | 51.02424 |
| rgs_correct | 51.024 | 56.44236 |
| rgs_correct | 56.442 | 61.59103 |
| rgs_correct | 61.591 | 66.32504 |
| rgs_correct | 66.325 | 70.62018 |
| rgs_correct | 70.62 | 75.14499 |
| rgs_correct | 75.145 | 79.47922 |
| rgs_correct | 79.479 | 83.96234 |

### gregers / ng
- Modalities: imu, joint_angles, labels, markers
- IMU sample rate: 100.00 Hz
- Joint sample rate: 100.00 Hz
- Alignment: overlap=264.06, start_offset=0.00
- Plot: figures/gregers_ng_imu_quat.png
- Plot: figures/gregers_ng_joint_angles.png
- Plot: figures/gregers_ng_labels.png

Segments (first 10):
| label_alias | start_time | end_time |
|---|---|---|
| ng_v0 | 5.58 | 36.58 |
| ng_v1 | 81.5 | 101.11 |
| ng_v2 | 101.54 | 132.03 |

### gregers / rd
- Modalities: imu, joint_angles, labels, markers
- IMU sample rate: 100.00 Hz
- Joint sample rate: 100.00 Hz
- Alignment: overlap=181.11, start_offset=0.00
- Plot: figures/gregers_rd_imu_quat.png
- Plot: figures/gregers_rd_joint_angles.png
- Plot: figures/gregers_rd_labels.png

Segments (first 10):
| label_alias | start_time | end_time |
|---|---|---|
| rd_correct | 23.099 | 25.01961 |
| rd_correct | 25.02 | 27.40654 |
| rd_correct | 27.407 | 29.79174 |
| rd_correct | 29.792 | 32.19199 |
| rd_correct | 32.192 | 34.52833 |
| rd_correct | 34.528 | 37.30742 |
| rd_correct | 37.307 | 39.88882 |
| rd_correct | 39.889 | 42.24909 |
| rd_correct | 42.249 | 45.15939 |
| rd_correct | 45.159 | 47.66352 |

### neves / rd
- Modalities: imu, joint_angles, labels, markers
- IMU sample rate: 100.00 Hz
- Joint sample rate: 100.00 Hz
- Alignment: overlap=234.96, start_offset=0.00
- Plot: figures/neves_rd_imu_quat.png
- Plot: figures/neves_rd_joint_angles.png
- Plot: figures/neves_rd_labels.png

Segments (first 10):
| label_alias | start_time | end_time |
|---|---|---|
| rd_correct | 61.789 | 64.26186 |
| rd_correct | 64.262 | 66.50568 |
| rd_correct | 66.506 | 69.29108 |
| rd_correct | 69.291 | 71.64345 |
| rd_correct | 71.643 | 74.35812 |
| rd_correct | 74.358 | 76.77435 |
| rd_correct | 76.774 | 79.07688 |
| rd_correct | 79.077 | 81.51969 |
| rd_correct | 81.52 | 83.92859 |
| rd_correct | 83.929 | 86.25256 |

### neves / gwo
- Modalities: imu, joint_angles, labels, markers
- IMU sample rate: 100.00 Hz
- Joint sample rate: 100.00 Hz
- Alignment: overlap=225.89, start_offset=0.00
- Plot: figures/neves_gwo_imu_quat.png
- Plot: figures/neves_gwo_joint_angles.png
- Plot: figures/neves_gwo_labels.png

Segments (first 10):
| label_alias | start_time | end_time |
|---|---|---|
| gwo_v0 | 6.43 | 44.29 |
| gwo_v1 | 44.71 | 70.87 |
| gwo_v2 | 70.88 | 112.94 |

## Issues / Assumptions
- No accelerometer columns in IMU file: ./data/ziri/ng/xsens_imu_data_ziri_ng.csv
- No gyroscope columns in IMU file: ./data/ziri/ng/xsens_imu_data_ziri_ng.csv
- No accelerometer columns in IMU file: ./data/ziri/rgs/xsens_imu_data_ziri_rgs.csv
- No gyroscope columns in IMU file: ./data/ziri/rgs/xsens_imu_data_ziri_rgs.csv
- No accelerometer columns in IMU file: ./data/gregers/ng/xsens_imu_data_gregers_ng.csv
- No gyroscope columns in IMU file: ./data/gregers/ng/xsens_imu_data_gregers_ng.csv
- No accelerometer columns in IMU file: ./data/gregers/rd/xsens_imu_data_gregers_rd.csv
- No gyroscope columns in IMU file: ./data/gregers/rd/xsens_imu_data_gregers_rd.csv
- No accelerometer columns in IMU file: ./data/neves/rd/xsens_imu_data_neves_rd.csv
- No gyroscope columns in IMU file: ./data/neves/rd/xsens_imu_data_neves_rd.csv
- No accelerometer columns in IMU file: ./data/neves/gwo/xsens_imu_data_neves_gwo.csv
- No gyroscope columns in IMU file: ./data/neves/gwo/xsens_imu_data_neves_gwo.csv
