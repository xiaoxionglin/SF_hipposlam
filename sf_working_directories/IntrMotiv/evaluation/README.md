# IntrMotiv Evaluation

This package is the reusable, TensorBoard-first evaluation layer for IntrMotiv.
It is separate from `analysis/`, whose scripts and reports describe individual
historical batches.

## Current Core

The initial core reads existing TensorBoard event files and writes:

- `per_run_terminal.csv`: one terminal-window row per policy run;
- `family_terminal_summary.csv`: family means, standard deviations, and counts;
- `condition_terminal_summary.csv`: schedule, half-life, and reward-method cells;
- `diagnostic_report.md`: conclusions supported by existing scalars and the
  causal probes that are not observable retrospectively;
- `manifest.json`: schema version, source batches, and observed metrics.

The terminal window is the final `min(10M frames, 20% of observed frames)`,
with a 1M-frame minimum. TensorBoard is authoritative; W&B upload state is
irrelevant to the analysis.

Run it from the Sample Factory repository with the `SFgit` interpreter:

```bash
PYTHONPATH=. /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python -m \
  sf_working_directories.IntrMotiv.evaluation \
  /work/classic/fr_xl1014-train/IntrMotiv/SF_hipposlam/train_dir/intrmotiv_flat_iterative_baseline_nopbt_20260820 \
  /work/classic/fr_xl1014-train/IntrMotiv/SF_hipposlam/train_dir/intrmotiv_hrl_persistence_comparison_20260821 \
  --output /work/classic/fr_xl1014-train/IntrMotiv/SF_hipposlam/train_dir/analysis/evaluation_recent_batches_20260824 \
  --workers 4
```

All analysis outputs belong in the allocated workspace, never the source
checkout or NEMO home directory.

TensorBoard event parsing is CPU-bound. `--workers 4` is a reasonable offline
default for a completed batch; use `--workers 1` on a constrained login node.

## DG Place Fields

`place_fields.py` is a checkpoint rollout evaluator for current DG activity.
It records DMLab position telemetry, hooks the shift-register core, and uses
the first register slot of every feature as the current DG activation. It
writes occupancy, occupancy-corrected rate maps, per-DG spatial information,
and active fraction. For example:

```bash
PYTHONPATH=. /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python \
  sf_working_directories/IntrMotiv/evaluation/place_fields.py \
  --run-dir /work/.../run_dir \
  --out-dir /work/.../analysis/place_fields_example \
  --max-num-frames 10000 --checkpoint-rank 0
```

It is intentionally a real DMLab rollout, so run it through Slurm rather than
on the login node. Use `--save-raw-activations` only when downstream analyses
need the rollout matrix; it is substantially larger than the normal map
artifact.

On NEMO2, submit manifest rows as ordinary independent Slurm jobs with
`submit_place_field_sweep.py`. The command is print-only unless `--submit` is
present, and it writes a job-ID manifest when it submits. Do not use a Slurm
array for new telemetry sweeps: ordinary jobs are evaluated more reliably by
the current NEMO2 scheduler. For example:

```bash
PYTHONPATH=. /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python \
  sf_working_directories/IntrMotiv/evaluation/submit_place_field_sweep.py \
  --manifest /work/.../analysis/place_fields_example/analysis_manifest.tsv \
  --output-dir /work/.../analysis/place_fields_example \
  --row 0-6

# After reviewing the printed ordinary sbatch commands:
PYTHONPATH=. /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python \
  sf_working_directories/IntrMotiv/evaluation/submit_place_field_sweep.py \
  --manifest /work/.../analysis/place_fields_example/analysis_manifest.tsv \
  --output-dir /work/.../analysis/place_fields_example \
  --row 0-6 --submit
```

`run_place_field_sweep_single.sh` is the worker invoked by each job. The older
`run_place_field_sweep_array.sh` remains only as a compatibility wrapper for
already submitted and historical arrays.

This path is distinct from the legacy
`dmlab/experiments/run_generate_telemetry.py`. That file is still an unchanged
copy of Jannek's run description with `fr_js1764` paths and the older telemetry
entry point. The manifest evaluator keeps explicit checkpoint selection and
the current NPZ/pre-threshold-map contract, while adopting the same important
scheduling property: one ordinary Slurm job per evaluation.

`summarize_place_fields.py` reads existing `place_fields.npz` artifacts, with
no environment rollout. It writes `place_field_summary.csv` and a concise
Markdown report containing active fraction, spatial information, map
redundancy, and the number of distinct peak cells. By default it also writes
one clearly labelled `place_fields_<run>.png` grid per run plus a
`place_field_comparison.png` overview. The figures use the `Pillow` package
already present in `SFgit`; they do not alter the training environment:

```bash
PYTHONPATH=. /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python \
  sf_working_directories/IntrMotiv/evaluation/summarize_place_fields.py \
  --input-dir /work/.../analysis/place_fields_example \
  --out-dir /work/.../analysis/place_fields_example
```

`analyze_place_field_manifest.py` is the reusable second-stage analyzer for a
replicated checkpoint manifest. It excludes silent units from thresholded-map
cosine and peak metrics, adds normalized peak-bin entropy and pairwise peak
distance, computes the same diagnostics for pre-threshold logit maps, and
writes terminal mean/standard-deviation and numerically ordered trajectory
tables:

```bash
PYTHONPATH=. /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python \
  sf_working_directories/IntrMotiv/evaluation/analyze_place_field_manifest.py \
  --input-dir /work/.../analysis/place_fields_example \
  --manifest /work/.../analysis/place_fields_example/analysis_manifest.tsv \
  --out-dir /work/.../analysis/place_fields_example/summary
```

The canonical end-to-end protocol, manifest/NPZ contracts, Slurm preflight,
interpretation rules, and extension points are documented in the IntrMotiv
Obsidian vault at `04_implementation/reusable_place_field_telemetry.md`.
Future analyses should extend these contracts compatibly instead of creating a
batch-specific rollout path.

Spatial information and map cosine are trajectory-conditioned descriptive
statistics. To make a stability claim, evaluate several checkpoints on the
same scripted coverage trajectory and add split-half and cross-checkpoint map
correlations.

### Architecture Trajectories

`build_place_field_sweep.py` writes the explicit architecture x checkpoint
manifest for the completed IntrMotiv batches. It selects the nearest retained
milestone to 5M, 25M, 50M, 75M, and 100M frames. The accompanying
`submit_place_field_sweep.py` creates one ordinary Slurm job per manifest row,
and `run_place_field_sweep_single.sh` evaluates that row.
`plot_place_field_trajectories.py` then creates a five-checkpoint DG-map contact
sheet per condition and family-level spatial-information/map-cosine
trajectories. All tools require an explicit workspace output directory.

## Bounded common-prefix command evaluation

`matched_process_evaluation.py` extends the existing manifest backend without
changing training. A discovery job records the first exclusive DG event per
source in each prespecified random-action prefix. It merges disjoint seed
chunks, retains the earliest witnesses per source, and rotates independently
calibrated target IDs across repeats. Missing sources and repeats stay explicit.
No command outcome participates in source selection.

Set `INTRMOTIV_TARGET_REGIONS` to the independent calibration JSON and either
`INTRMOTIV_PREFIX_DISCOVERY_SEEDS` (for collection) or
`INTRMOTIV_COMMON_PREFIX_PANEL` (for execution). Use the established
`submit_place_field_sweep.py` and `run_target_control_intervention_single.sh`,
including print-only review. These settings are explicitly exported in the
reviewed Slurm command. `INTRMOTIV_PREFIX_WORKERS` allows one to four child
processes inside the ordinary job; it does not create a Slurm array.

Each discovery child creates at most sixteen fresh engines. Each execution
child handles at most four starts and sixteen fresh engines. A common start
digest binds actual observations and physical pose across models. The optional
previous-action observation is verified against the retained action word;
baseline environments omit that field. Each model reconstructs its own
recurrent state and retains the original exact within-model branch checks.

The parent audits every planned source/repeat/command/target row before merging
outputs. Completed child artifacts survive failures; existing parent outputs
are never silently reused or overwritten. Censoring bounds retain the fixed
physical-entry denominator alongside complete-pair summaries. The total
per-model budget includes the shared discovery cost and reference replays.
Unit tests cover source coverage, cross-model state differences, tampering,
duplicate/missing shards, censored denominators and explicit submission flags.
Native qualification is required before a new analysis release is used.

## Prediction context labels

`physical_prediction_strata.py` writes a small, panel-hash-bound sidecar for
`ca3_action_prediction.py --strata`. For the legacy fixed map it verifies the
active third Lua map and requires every recorded player center to occupy an
archived floor cell. Free-space transitions have both endpoints at least 75
world units from a wall; wall-adjacent transitions have an endpoint within 25.
These are geometric proximity labels, not native collision flags. For longer
forecasts they describe the initial transition, not every future step.

The loop diagnostic records same-episode returns to a 50-unit/15-degree pose
bin after at least one full CA3 window, a 200-unit excursion, and a distinct
preceding action word. It preserves the paired observation indices. A pose-bin
return is not a certificate of identical sensory views or exact route aliasing.
Reset transitions are excluded. Poses and masks are evaluation metadata only;
the predictor retains its explicit test that privileged pose does not affect
encoded sensory features.

## Current Limits

Existing online scalars cannot prove that a target match was intentional, that
DG units have stable place fields, or that graph deadlines are calibrated.
Those claims require the future checkpoint evaluator and bounded trajectory
artifacts described in `05_plans/reusable_evaluation_and_diagnostics_plan.md`.

Do not compare coverage measurements across `physical_episode` and
`telemetry_window` scope. The report records the source tag and scope for each
run so that this incompatibility remains visible.

Per-row factual recording uses the canonical submitter's
`--record-observation-panel-dir DIR`. Each selected row receives a unique
`<label_suffix>.npz`, with overwrite/path checks before submission. The thin
`hpc_runs/run_ca3_action_field_analysis.sh` adapter runs the canonical collector
then terminal prediction diagnostics on that same recorded rollout. It derives
the immutable study identity from the manifest, partitions calibration/test by
episode, and preserves every horizon and failed/unsupported denominator.

`hpc_runs/ca3_action_control_analysis.py` aggregates the common-prefix trial and
executed-sensory outputs by paired learning seed. It requires the complete study,
terminal manifest and sealed prefix panel. Unobserved future sensory outcomes
remain explicit; observed-only errors are separate from complete-panel errors.
Physical entry, DG hits and command sensitivity remain distinct.
