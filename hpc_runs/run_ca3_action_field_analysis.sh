#!/usr/bin/env bash
set -euo pipefail
source_root=${INTRMOTIV_RUNTIME_SOURCE:?Canonical submitter must export its source}
manifest=${1:?Manifest required}
row=${2:?Row required}
output=${3:?Output required}
panel=${PLACE_FIELD_RECORD_PANEL:?Record one observation panel per manifest row}
bash "$source_root/sf_working_directories/IntrMotiv/evaluation/run_place_field_sweep_single.sh" "$manifest" "$row" "$output"
# The canonical shell owns environment/cache setup in its own process. Reuse
# the same allocated source and binding for the independent prediction child.
workspace=${INTRMOTIV_WORKSPACE_ROOT:-/work/classic/fr_xl1014-corridor-geometry}
export PYTHONPATH="$source_root:$workspace/IntrMotiv/SF_hipposlam/runtime/controller_terminal_binding_v1"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MESA_SHADER_CACHE_DISABLE=true WANDB_MODE=disabled
export TORCH_HOME="$workspace/IntrMotiv/SF_hipposlam/runtime/cache/torch"
export TMPDIR="$workspace/tmp/pred_${SLURM_JOB_ID}_${row}" TMP="$workspace/tmp/pred_${SLURM_JOB_ID}_${row}" TEMP="$workspace/tmp/pred_${SLURM_JOB_ID}_${row}"
export MPLCONFIGDIR="$output/cache/matplotlib"
export WANDB_CACHE_DIR="$output/cache/wandb" WANDB_DATA_DIR="$output/cache/wandb_data"
mkdir -p "$TMPDIR"
cd "$source_root"
/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python -m hpc_runs.ca3_action_observation_analysis \
  --manifest "$manifest" --row-index "$row" --panel "$panel" --output-dir "$output/sensory"
