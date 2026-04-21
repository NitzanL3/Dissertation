# Wide Baseline Phase 7/8/9 Completion Report

## What Was Implemented

Wide-baseline support was added for the retained evaluation pipelines in phases 7, 8, and 9 using config-only model substitution wherever possible.

Added configs:

- `configs/phase7_wide_baseline_263k.yaml`
- `configs/phase8_wide_baseline_263k.yaml`
- `configs/phase9_wide_baseline_263k.yaml`

Added/updated summary tooling:

- `scripts/compare_phase8_baseline_vs_kd.py`
  - extended with `--include-wide-baseline`
  - supports a second baseline run without changing the original default output path
- `scripts/build_phase7_wide_baseline_summary.py`
  - appends wide-baseline endpoint rows to the retained phase 7 endpoint summary format
- `scripts/build_phase9_six_model_efficiency_summary.py`
  - builds a six-model phase 9 comparison CSV including the wide baseline

## Checkpoint And Config Used

Retained wide-baseline checkpoint family:

- `models/student_baseline_wide_263k/loso/{heldout_subject}/best.pt`

Source architecture definition:

- `configs/phase5_student_baseline_wide_263k.yaml`

The wide baseline inserted into phases 7/8/9 uses:

- TCN channels `[48, 48, 96]`
- BiLSTM hidden size `96`
- bidirectional recurrent layer
- `263,047` trainable parameters

## What Was Run

### Phase 8

Command run:

```bash
python scripts/phase8_interpretability.py --config configs/phase8_wide_baseline_263k.yaml --run-root runs --run-name phase8_wide_baseline_263k
```

Completed successfully.

Run directory:

- `runs/2026-04-10/phase8_wide_baseline_263k`

Key outputs now available:

- `runs/2026-04-10/phase8_wide_baseline_263k/tables/attribution_summary.csv`
- `runs/2026-04-10/phase8_wide_baseline_263k/tables/attribution_by_joint.csv`
- `runs/2026-04-10/phase8_wide_baseline_263k/tables/example_windows_index.csv`
- `runs/2026-04-10/phase8_wide_baseline_263k/plots/channel_importance_bar_baseline.png`
- `runs/2026-04-10/phase8_wide_baseline_263k/plots/time_importance_curve_baseline.png`
- `runs/2026-04-10/phase8_wide_baseline_263k/plots/time_x_channel_heatmap_baseline.png`
- `runs/2026-04-10/phase8_wide_baseline_263k/phase8_report.md`

Key wide-baseline interpretability findings now directly supported:

- top global sensor group: `XSens_Pelvis`
- top global channel: `XSens_Pelvis_QZ`
- `XSens_Pelvis_QZ` mean importance: `0.003119`
- mean joint-local attribution mass: `0.4296`

Per-joint top sensor groups:

- pelvis tilt: pelvis
- hip flexion left/right: pelvis
- knee angle left/right: ipsilateral lower leg
- ankle angle left/right: ipsilateral foot

These values were computed directly from the new wide-baseline phase 8 tables.

### Phase 9

Command run:

```bash
python scripts/phase9_efficiency_deployment.py --config configs/phase9_wide_baseline_263k.yaml --run-root runs --run-name phase9_wide_baseline_263k
```

Completed successfully.

Run directory:

- `runs/2026-04-10/phase9_wide_baseline_263k`

Key outputs now available:

- `runs/2026-04-10/phase9_wide_baseline_263k/tables/efficiency_summary.csv`
- `runs/2026-04-10/phase9_wide_baseline_263k/tables/latency_raw.csv`
- `runs/2026-04-10/phase9_wide_baseline_263k/plots/latency_distribution.png`
- `runs/2026-04-10/phase9_wide_baseline_263k/phase9_report.md`

Derived six-model summary:

- `results/phase9_six_model_efficiency_summary.csv`

Wide-baseline CPU batch-1 metrics now directly available:

- median latency: `9.9201 ms/window`
- throughput: `100.8054 windows/s`
- parameters: `263,047`
- FP32 footprint: `1.0034 MB`
- `ms_per_second_data_stride`: `19.8402`

### Phase 7

Command run:

```bash
python scripts/phase7_evaluate_robustness.py --config configs/phase7_wide_baseline_263k.yaml --run-root runs --run-name phase7_wide_baseline_263k
```

Status at the end of this turn:

- support implemented
- run started successfully
- run directory created:
  - `runs/2026-04-10/phase7_wide_baseline_263k`
- log confirms fold progression:
  - `austra` started
  - later advanced to `darryl`

However, the retained phase 7 robustness sweep is very slow on CPU because it evaluates every perturbation family and severity over all LOSO folds. The wide-baseline run had not yet completed by the end of this turn, so final phase 7 tables were not yet available to aggregate.

## Is The Wide Baseline Now Fully Comparable?

### Phase 8

Yes at the per-model artefact level.

The wide baseline now has the same standard retained phase 8 outputs as the lightweight baseline and KD students.

### Phase 9

Yes.

The wide baseline now has the same standard retained phase 9 efficiency artefacts as the other evaluated models.

### Phase 7

Not yet at the final artefact level within this turn.

The repo now supports running the wide baseline through the retained phase 7 pipeline, and the run has been started successfully, but the final robustness tables were still pending at turn end.

## Remaining Caveats

1. `scripts/phase7_evaluate_robustness.py` and `scripts/phase9_efficiency_deployment.py` still expect both a baseline slot and a comparison-model slot. The wide baseline was inserted into the baseline slot, while a valid retained KD checkpoint remained in the required comparison slot so the scripts could run without core logic changes.
2. For dissertation use, only the wide-baseline rows should be taken from the new phase 7 and phase 9 runs; the auxiliary KD rows in those runs are not new evidence.
3. The extended phase 8 comparison script was started with the wide baseline included, but the full six-model temporal comparison summaries were still being generated at turn end.
4. Final phase 7 cross-model endpoint summaries depend on the robustness run finishing and then running:

```bash
python scripts/build_phase7_wide_baseline_summary.py
```

## Practical Status Summary

- Phase 8 wide baseline: complete
- Phase 9 wide baseline: complete
- Phase 7 wide baseline: implemented and running, but not yet completed in-turn
