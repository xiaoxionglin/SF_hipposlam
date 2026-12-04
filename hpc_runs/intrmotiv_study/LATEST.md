# Latest Standardized Workflow

- Implementation: `1.18.0` (optional complete-denominator analysis; production releases remain pinned)
- Study schema: `intrmotiv/study/v1`
- Canonical package: `hpc_runs/intrmotiv_study/`
- NEMO2 verified 1.14.0 source: `/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/source_merge_20260926/global_defaults_v114/hpc_runs/intrmotiv_study/`
- NEMO2 verified 1.14.1 source: `/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/source_odor_ca3_v2_20261007/hpc_runs/intrmotiv_study/`
- NEMO2 verified 1.15.0 source: `/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/source_cue_expanded_20261104/hpc_runs/intrmotiv_study/` (runtime `be7fcbab`; 147 training/workflow tests and four launcher tests pass locally and on NEMO2)
- NEMO2 verified 1.15.2 audit source: `/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/source_cue_audit_v1152_20261104/hpc_runs/intrmotiv_study/` (runtime `d5fe0218`; 113 focused tests plus six negative subtests pass locally and on NEMO2; the training release above remains unchanged)
- NEMO2 active checkout: `/home/fr/fr_xl1014/SF_git_XXL/SF_hipposlam/` (still workflow 1.10.1 while jobs use it)
- Canonical guide: `04_implementation/standardized_study_workflow.md`
- Reference study: `hpc_runs/studies/graph_stabilized_recruitment.study.json`

## 1.18.0 complete-denominator analysis

The shared `summarize_records` and `linear_contrasts` APIs accept
`require_complete=True`. This mode retains expected/missing replicate counts,
keeps all-missing contrasts visible, and leaves mean/SD undefined if a declared
replicate is nonfinite. Existing callers retain the historical finite-subset
behavior unless they request the new mode.

`hpc_runs/ca3_action_transport_analysis.py` is a thin StudySpec/report adapter.
It requires the complete declared cohort and canonical terminal checkpoint
manifest, verifies frozen models and common sensory data, weights streams by
actual target support, and uses the complete-denominator APIs. Baseline arms
without an auxiliary and unsupported action controls remain explicit. Paired
bootstrap intervals use learning seeds, not forecast rows, as replicates.
This analysis release does not change the submitted 80-cell StudySpec or its
training runtime, which remain pinned to workflow 1.17.1 and `998bdcee`.

## 1.17.1 DG-only source interface audit

The fixed-DG action-memory audit exempts only the source goal-decoder mode
when transfer is DG-only and workers are fresh. It retains all sensory,
action-set, temporal, source-hash and exact frozen-tensor checks. The general
worker-transfer audit still requires the source goal interface. This corrects
a qualification-audit mismatch; training and submitted StudySpecs are unchanged.
The audit also distinguishes the graph's three declared positive-infinity
unavailable-state buffers from nonfinite learned parameters; invalid anchors
and uncalibrated thresholds retain their explicit sentinels. NaN, negative
infinity and nonfinite available entries still fail.
The fixed legacy-batch, recruitment-disabled audit records six zero-initialized
recruitment/version counters separately from source sensory tensors; all other
encoder tensors must match the source, and the complete encoder state must
remain unchanged during qualification.

## 1.17.0 declared metric applicability

Optional `analysis.metric_where` maps metric names to exact selectors over
run identity, factors and metadata. The collector requires histories only for
applicable cells and emits explicit applicability flags. An inapplicable metric
remains NaN with zero observations, never a zero-valued result. Applicable
missing histories still fail strict common-window and full-history collection.
Selectors must reference declared metrics/fields and select at least one cell.
This permits a no-auxiliary baseline in a study with auxiliary diagnostics.


## 1.16.0 fixed-DG action-memory qualification

`python -m hpc_runs.intrmotiv_study.action_memory_audit STUDY BATCH_ROOT
--output REPORT` checks the declared fixed-DG arms against their source, initial
and terminal checkpoints. It reuses canonical source/checkpoint discovery and
tensor comparisons, checks frozen encoder/BatchNorm equality, and requires
worker, critic, predictor and declared transport updates with finite sensory
telemetry. It does not impose the unrelated external-task-vector requirements
of `transfer_audit`. Initial checkpoints must be explicitly enabled.

The eight-cell qualification remains separate from the 80 production cells.
Exact learner reload and native sensory qualification remain independent gates.
Remote deployment and outcomes are recorded in the action-transport execution
record. Historical submitted StudySpecs remain unchanged.

## 1.15.3 writable path audit

Submission audit now checks explicit DMLab cache, W&B, and online spatial
workspace paths as well as training and Slurm paths. Study output paths and
audited write paths reject parent traversal (`..`). Source checkpoint paths
remain read-only inputs and may point to historical allocations. These are
lexical checks: the release preflight must still resolve remote symlinks and
inspect generated job environment/cache/temp paths. This release has not yet
been qualified on NEMO2; synchronize and run focused tests before use.

The release also reconciles runtime-only graph-export and explicit discovery
options into canonical source. `render-graph` retains explicit matrix keys,
evidence labels, SVG export and input validation. `--run-discovery-mode=legacy`
remains available; the canonical default is `training`, which excludes
generated `analysis/` folders while rejecting genuine duplicate run payloads.
Study fingerprints remain unchanged by these analysis options. The combined
local workflow, matrix and reuse-options suite passes 51 tests plus 14 subtests.

## 1.15.2 checkpoint restoration semantics

Learner initialization restores optimizer state, then reapplies saved `curr_lr`
with each parameter group's scale. A last minibatch's valid-sample LR reduction
can therefore make the raw optimizer dictionaries differ after a correct
restart. The certificate reports raw `exact_restore`/`optimizer_exact`
truthfully and separately verifies the complete expected learner-init
transition. Model/buffers, Adam moments, optimizer steps, parameter groups and
counters remain exact; unexpected differences fail. Existing raw-exact
certificates remain valid with their original checkpoint and job provenance.

## 1.15.1 BN-only projection constraint qualification

The existing learner re-normalizes DG projection rows after each optimizer step,
including zero-gradient steps. BN-only audits now distinguish float32 roundoff
from learning: source and final rows must already be unit length; elementwise
and row-direction changes must remain within four float32 machine epsilons.
The initial optimizer must be fresh, DG Adam moments exactly zero, and weight
decay zero. All other non-BN projection tensors remain exact. Frozen DG controls
still require bitwise equality. Existing StudySpecs, training code, and hashes
are unchanged; failed strict audits remain part of the qualification record.

## 1.15.0 explicit transfer-plasticity qualification

`transfer_audit` retains the strict frozen-source check and now derives DG
ownership from explicit freeze, calibration, PPO-gradient, and encoder-gradient
settings. It checks weights separately from BatchNorm moments, once-only random
calibration, fresh scratch modules, exact frozen workers, and observed zero or
nonzero gradient paths. The main intrinsic DG loss requires
`encoder_grad_coeff=0` for a PPO-only or normalization-only control;
`extra_encoder_losses=False` alone does not disable it. The expanded cue-transfer
study is the reference. Original StudySpecs and hashes remain unchanged.

## 1.14.1 run discovery with online-spatial artifacts

The launcher stores `RUN_/00_RUN` beside `RUN_/analysis/online_spatial/unbatched/RUN`.
The second `RUN` is an artifact folder; exact discovery now skips directories
below `analysis/`, while still rejecting two actual run payloads. This fixes
`render-telemetry` after online snapshots begin without changing StudySpec
fingerprints or training commands. The corrected 40-run odor/CA3 study exposed
the case at its 5M/10M/25M seed-99 milestones. All 38 canonical tests passed
locally and in the synchronized NEMO2 source; the study's declared 1.14.0
version and SHA-256 remain unchanged.

## 1.14.0 planned milestones and telemetry consistency

Fresh IntrMotiv runs default to eight evaluation milestones at roughly equal
intervals of `train_for_env_steps`. The last target is the planned horizon.
Use `--checkpoint_frame_targets=` to disable frame milestones or provide a
comma-separated schedule. An explicit positive `--save_milestones_sec` retains
the historical time-based schedule when no frame targets are specified. Saved
configs and StudySpecs declaring workflow 1.13 or earlier retain their old
milestone behavior without changing their fingerprints. The controller keeps
at most eight automatic evaluation milestones and omits replay from them;
rolling restart checkpoints keep replay.

New runs place the DMLab level cache under `train_dir/runtime/dmlab_cache`
unless an explicit path is supplied. On NEMO2, `train_dir` must be in an
allocated workspace. Version 1.14 StudySpecs that enable online spatial
telemetry must declare their snapshot targets, and the validator checks that
these match the runtime setting, including its automatic cadence. The
offline place-field evaluator now derives its grid and bounds from verified
geometry: 19-by-19 for the corridor and 9-by-9 for the landmark map. NEMO2
preflight job `8218673` completed with exit code zero and wrote a 9-by-9 NPZ
with bounds `[100, 1000, 100, 1000]`, matched geometry and pre-threshold
arrays, and a valid summary. The 12-row 10k-decision plan passed print-only
validation; its 75M production sweep later completed all twelve field and
matched-episode jobs on 6 October 2026. See the
[easy-landmark production report](../../06_experiments/environments_transfer/easy_landmark_maze_production_analysis_20261006.md).

## 1.13.0 depth-default compatibility

Fresh IntrMotiv runs with depth enabled now use inverse depth by default. A
study declaring workflow version 1.12 or earlier and requesting depth without
an explicit inverse switch renders `--depth_sensor_inverse=False`; its old
scientific condition remains pass-through. A version 1.13 study omitting the
switch uses the fresh-run inverse default. Old study files retain their SHA-256.
Saved experiment configurations also retain their historical depth response.

## 1.12.0 landmark geometry and cue-aware telemetry

Map geometry v2 adds an optional, privileged cue-site contract while retaining
the v1 reader for corridor artifacts. Online and offline NPZ files remain schema
v1 with optional cue arrays. Spatial collection now reports cue visitation,
traversable-geodesic peak distance, one-to-one cue/peak assignments, raw and
capacity-normalized cue coverage, and decal/color subsets. Standard field rows
remain separate from matched-command intervention rows.

The reference implementation is the easy-landmark screen: a fixed native
11-by-11 entity map produced by DMLab's original random-maze algorithm at 85%
wall removal. Its 9-by-9 interior has 74 accessible cells, with 10 decals and
10 colored wall faces plus a same-sites neutral control. Its three StudySpecs,
exact fingerprints, local native evidence, and
remaining NEMO2 gates are recorded in
`06_experiments/environments_transfer/easy_landmark_maze_implementation_20260923.md`. Version 1.12.0
is synchronized to an isolated NEMO2 worktree. The 53-test canonical suite,
six-test native DMLab suite, and workspace-resident submission audit pass. A
dedicated 4.6 TB workspace at `/work/classic/fr_xl1014-easy-landmark-maze`
contains all future landmark artifacts. Six 2M qualification jobs are active
under StudySpec `546c8aa71462861681537efb5d9a597ebf6ecd3ecc2e8c8700ab038bc5199bc0`
and must pass before production release.

## 1.11.0 flat tracking identity

New Sample Factory studies declaring workflow 1.11 or later emit `study_id`,
`study_condition`, and `study_base` by default as
ordinary saved/W&B configuration fields. `study_condition` is the canonical
flat, seed-independent dashboard grouping key. Existing studies remain
byte-for-byte command compatible because earlier declared workflow versions
default the option off.

The workflow also emits one `wandb_tags` entry equal to `study_condition`.
Sample Factory duplicates this into `config.wandb_tags`, giving each condition
one flat list value shared by all seeds. Keep it to that single generated value;
additional tags would make the complete config list a different group.

The IntrMotiv runtime registers these fields as metadata-only arguments; they
do not participate in model or environment behavior. A changed StudySpec must
still be revalidated and reviewed before submission.


## 1.10.1 scalar-history export

`collect-online --export-histories` saves every selected scalar event and input
file provenance during the existing scan. `--loader-backend process` permits an
execution-only override recorded in analysis metadata without changing the
training StudySpec. Use these for learning curves and additional windows without
repeated multi-gigabyte TensorBoard reads. Study definitions remain unchanged.

## 1.10.0 corridor geometry

Adds verified geometry archives, accessible-area episode coverage helpers,
traversability-aware field components, isolated DMLab runfiles, and wall overlays.
Existing study/NPZ schemas remain v1; geometry fields are optional additions.
The 27-run screen and nine-run qualification are `corridor_geometry.study.json`
and `corridor_geometry_preflight.study.json`. Deployment and qualification
status: `06_experiments/environments_transfer/corridor_geometry_20260919.md`. Do not infer production
qualification from a rendered plan or a successful unit test.

## 1.9.0 standardized atlas figures — verified CPU2048 regeneration

All online atlas figure recipes now live in `spatial.py`: all-unit normalized
field pages, colored independent-segment occupancy/trajectory overviews,
four deterministic segment examples, and directed prospective-outcome matrices.
The CPU2048 adapter calls these recipes instead of duplicating plotting logic.
Style identifier: `segmented-atlas/v1`. See the canonical guide for encodings.
38 tests pass both locally and in the isolated NEMO2 copy (atlas, target
declarations, and canonical workflow). All 24 CPU2048 entries were regenerated
at the original 25M comparison, with F16/F64 visual checks and stable figure
URLs. The scientific tables are unchanged. Shared training code remains
untouched; do not infer shared-checkout deployment from the analysis version.

For isolated test staging, include both `graph_stabilized_recruitment.study.json`
and `ca3_memory_novelty_goal.study.json` plus the legacy manifest adapter. An
initial remote test run failed only because the second fixture was absent;
the unchanged 38-test suite passed after copying it. The authentication pause
was resolved by the user's manual OTP login before automated access resumed.

## September 15 canonical source consolidation

September 17 patch: spatial collection now honors all declared telemetry targets,
including 150M/300M. Previously it intersected them with historical 5M–100M
defaults, rejecting actual late snapshots and undercounting expected artifacts.
Regression: `hpc_runs.test_spatial_target_declarations`. The shared training
checkout is unchanged; use the isolated CPU2048 analysis copy pending deployment.

Workflow 1.8.1 is now in the canonical NEMO2 `SF_hipposlam` checkout on
`codex/nemo-consolidation-20260915`. Integrated NEMO runtime/workflow/world-model
verification passed 573 tests with 10 CUDA skips; desktop passed 583 tests.
Earlier deployment notes below are historical. See the root `infra.md` entry
and the runtime's `docs/intrmotiv_source_consolidation.md` for retirement records.

## 1.8.1 checkpoint target discovery

Checkpoint discovery now passes the StudySpec's telemetry and intervention
targets to the existing NEMO2 selector. The old selector defaulted to historical
5M/25M/50M/75M/100M targets, causing nonstandard preflights and the 150M/300M
production targets to fail `render-telemetry`. The selector retains its original
default for legacy callers. Synchronize both `intrmotiv_study/telemetry.py` and
`evaluation/build_place_field_sweep.py`; focused tests cover custom and late
horizon targets. Deployed to the isolated `SF_hipposlam_controller_compatibility_20260912`
checkout: 35 focused canonical/target/audit tests pass remotely. The original
shared checkout remains at 1.7.1. The real one-row 327,680-frame manifest rendered
successfully; ordinary Slurm evaluator job 8057320 completed its rollout and
produced validated DG, worker and pre-threshold maps across six episodes.

## Deployment status

Version 1.8.0 is staged locally: optional `analysis.loader_backend: "process"`
uses spawned workers for TensorBoard parsing; the default remains `"thread"`.
Both backends preserve row order and shared-window semantics, and the CLI
reports each completed run. All 43 focused tests pass locally, including
real-event process/thread equivalence and error propagation. Not yet deployed
or benchmarked on NEMO2; synchronize and rerun tests there before use.

Version 1.7.1 fixes exact run discovery for the standard nested launcher layout
`RUN_/00_RUN`: an empty outer container is excluded when its declared experiment
is nested inside. Ancestors with their own config, summary, or checkpoint payload
and distinct duplicate directories still fail as ambiguous. This is an
analysis/discovery-only fix; training code and study fingerprints are unchanged.

Synchronized and tested on NEMO2 on 2026-09-11: 41 tests passed locally and
remotely (canonical, common-window, repeat-8, and DG-capacity suites). Separately,
the DG-capacity study's analysis tag paths and grouping were corrected after
checking actual TensorBoard tags. Its revised fingerprint is recorded in the
interim report; submission audit confirms the original training commands.

Version 1.7.0 adds `collect-online --latest-common`: it loads each run once,
uses the latest step covered by every declared run and metric, and applies
`analysis.terminal_width` to that common endpoint. This mode disables scalar
reservoir sampling and fails on missing histories or empty/nonfinite window
means. Existing explicit-window and per-run-terminal modes remain available.
The fixed-reward repeat-8 study is the reference application; its StudySpec and
fingerprint are unchanged. See the canonical guide for the repeatable command.
Synchronized to NEMO2 on 2026-09-11; all 35 canonical, common-window, and
repeat-8 tests passed both locally and on NEMO2.


Version 1.6.0 accepts sorted, unique intervention checkpoint targets and
requires exactly one row per selected condition, seed, and target. This supports
the DG-capacity study's 75M and 300M intervention panels (54 rows). Single-target
studies retain their existing row contract. Local canonical/study suite: 30 tests
passed; NEMO2 synchronization verification is recorded in the DG-capacity launch
record.

Version 1.5.0 adds optional `telemetry.intervention.where` selection by validated
RunSpec context. Selected runs receive the intervention checkpoint in the
standard inventory even when their seeds are outside the ordinary field-map
subset. This supports all-seed goal probes without evaluating flat policies as
goal-conditioned policies. Local and synchronized NEMO2 focused suites:
27 tests passed. The updated IntrMotiv runtime passed 257 tests. Ten CA3-memory
training preflight jobs completed with exit 0 and passed the 2M-frame scientific
runtime audit. Exact deployment and production records are in
`06_experiments/ca3_goals/ca3_memory_novelty_goal_implementation.md`.

The previous vault source and NEMO2 runtime copy were synchronized at `1.4.1`. Version
1.4 extends the compact online-spatial snapshot contract with cached place-field
and graph diagnostics while retaining compatibility with older 1.x studies and
v1 snapshots. The synchronized NEMO2 suites passed 26 workflow tests and 196
IntrMotiv tests. Ordinary Slurm preflight job `7983229` completed with exit
`0:0`; its workspace NPZ retained the configured 4,096-sample artifact window,
the scalar series used the latest 1,024 samples, both graph summaries were
present, and no image series was written.
For a later version, synchronize the complete package and rerun:

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest hpc_runs.test_intrmotiv_study
python -m hpc_runs.intrmotiv_study validate \
  hpc_runs/studies/graph_stabilized_recruitment.study.json
```

The full-data collector benchmark was intentionally stopped once synchronization
and contract verification were complete. Runtime acceleration is secondary to
reducing repeated Codex discovery and code generation.

## Version policy

- Patch: compatible bug fix with no study-file changes.
- Minor: backward-compatible component or optional field.
- Major: incompatible schema or artifact contract. Introduce a new schema ID
  and migration notes; do not silently reinterpret existing studies.

Update this file, `version.py`, tests, and the guide together when the standard
changes, then synchronize and test the NEMO2 runtime copy.

## 1.4.1

- Increased the default milestone artifact window to 100,000 behavior samples
  while retaining a separately configurable latest-10,000 scalar window.
- Replaced repeated concatenate-and-truncate buffering with a fixed circular
  buffer and recorded the effective scalar window in new snapshots.
- Retained full backward compatibility with existing v1 snapshots and custom
  smaller preflight windows.

## 1.4.0

- Added the canonical 5M, 25M, 50M, 75M, and 100M online snapshot milestones.
- Added occupancy-normalized multilevel field components, mono-field and peak
  separation diagnostics, complete graph buffers, prospective edge outcomes,
  reliable global efficiency, grounded controllability, and cached detailed
  graph diagnostics to optional v1 snapshot fields.
- Added `collect-spatial --include-details` for per-unit, per-field, and
  directed graph-edge CSVs without another DMLab rollout.

## 1.3.0

- Added `intrmotiv/online-spatial/v1` validation and shared online/offline
  spatial calculations for 19×19 occupancy-corrected DG maps and segmented
  trajectories.
- Added `collect-spatial`, which discovers exact StudySpec run identities,
  writes per-snapshot, condition, and seed CSVs, preserves the study SHA-256,
  and renders figures only for explicitly selected runs and targets.
- Added readable selected-run DG contact sheets and occupancy/trajectory
  panels. Training never renders or uploads images.

## 1.2.0

- Added optional `target-control-intervention-v1` manifest generation. The
  intervention rows are selected from the standard checkpoint inventory and
  must contain exactly one declared checkpoint for every study run.
- Added the controllability study’s provenance-aware plan and runtime-gate
  auditors as thin study-specific adapters.

## 1.1.0

- Added bounded parallel TensorBoard loading, configurable with
  `analysis.max_workers` and defaulting to four workers.
- Added `audit-submission` for exact matrix, command, job-ID, and workspace-path
  validation against real Sample Factory `jobs.tsv` files.

## Full-system controller qualification

The active clean R5 qualification uses the isolated source
`/home/fr/fr_xl1014/SF_git_XXL/SF_hipposlam_controller_stable_head_20260912`
with workflow 1.8.1. Study: `hpc_runs/studies/full_system_controller_preflight_r5.study.json`;
SHA `b68edd0bcb84fd25d2779013e17511c2a97dfb0624741f0a56e48343a6d0d4d9`.
Its 379 runtime and 5 controller-audit tests pass remotely; canonical print-only
and submitted audits pass. Both PPO preflights completed and passed DG, frozen
trunk and spatial telemetry gates. R4 is debugging evidence only after optimizer
ownership drift was found. The optional collated-input performance candidate
was not deployed. All six exact GPU reload checks passed in job 8057366; the four DDQN runs
resumed as 8057362–8057365 and have advanced beyond their saved checkpoints.
Follow the current experiment record for the final 2M production gate; do not
reuse historical R4 launch helpers.

## Approved decoder-only waypoint revision

The user replaced goal-write waypoint F64 with goal-independent worker memory
and the existing target-ID FiLM decoder. See
`04_implementation/decoder_only_worker_goals_20260912.md`. This supersedes the
waypoint architecture in the earlier controller qualification section.
Three new 2M preflights use `full_system_controller_decoder_preflight.study.json`
(SHA `581955c17e808cffb2a038bbbdaa21da70eb13d6ea9aab6b264124fb5bca5159`),
jobs 8057437–8057439, isolated `SF_hipposlam_controller_decoder_only_20260912`
source. Fifty-one focused runtime/workflow tests and submission audits pass.
The direct R5 cells are unchanged and retained through
`full_system_controller_direct_qualification.study.json` (SHA
`fa9df8f17b3bcc1acad2f03458e20621e5ec3274f6afb9f9f32a7f9d26539b85`).
Require both three-cell qualifications before the revised 18-run production
matrix. Do not launch the superseded goal-write matrix.

Use the ordinary SF launcher `--submit` after print-only generation.
`resume_slurm_submission.py` operates on pending rows and skips rows still marked
`generated`; it is not the first-submission entry point for a print-only manifest.

Decoder-only checkpoint qualification: new waypoint PPO completed 2,048,000
frames with fixed trunk, learned DG/decoder and finite 1M/2M snapshots. Both
DDQN arms stopped at 327,680 with identical 1,023 main updates; HER added
13,077 positions. They resumed as 8057450/8057451. All three exact GPU reloads
passed in 8057452. See the experiment record for the remaining full 2M gates.
