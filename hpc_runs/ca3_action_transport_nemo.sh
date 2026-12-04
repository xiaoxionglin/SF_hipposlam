#!/bin/bash
#SBATCH --job-name=$NAME
#SBATCH --time=$TIMEOUT
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=$CPU
#SBATCH --mem=$MEMORY
set -euo pipefail
source /home/fr/fr_xl1014/miniforge3/etc/profile.d/conda.sh
conda activate SFgit
cd /work/classic/fr_xl1014-corridor-geometry/IntrMotiv/source_ca3_action_transport_20261113
export PYTHONPATH="$$PWD:/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/runtime/controller_terminal_binding_v1"
export INTRMOTIV_WORKSPACE_ROOT=/work/classic/fr_xl1014-corridor-geometry
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# Mesa's shared shader database can deadlock on distributed filesystem locks
# when many native DMLab processes initialize together. Compile in memory.
export MESA_SHADER_CACHE_DISABLE=true
export XDG_CACHE_HOME=/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/runtime/ca3_action_transport/cache
export TORCH_HOME=/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/runtime/cache/torch
export MPLCONFIGDIR="$$XDG_CACHE_HOME/matplotlib"
export WANDB_CACHE_DIR="$$XDG_CACHE_HOME/wandb"
export WANDB_DATA_DIR="$$XDG_CACHE_HOME/wandb_data"
export WANDB_DIR="$$XDG_CACHE_HOME/wandb_runs"
export TMPDIR=/work/classic/fr_xl1014-corridor-geometry/tmp/$${SLURM_JOB_ID}
export TMP="$$TMPDIR" TEMP="$$TMPDIR"
mkdir -p "$$TMPDIR" "$$XDG_CACHE_HOME" "$$MPLCONFIGDIR" "$$WANDB_CACHE_DIR" "$$WANDB_DATA_DIR" "$$WANDB_DIR"
# These roots must remain in the allocation even when symlinks are present.
python - <<'AUDIT'
import os
from pathlib import Path
root = Path(os.environ['INTRMOTIV_WORKSPACE_ROOT']).resolve(strict=True)
for name in ('TMPDIR', 'TMP', 'TEMP', 'XDG_CACHE_HOME', 'TORCH_HOME', 'MPLCONFIGDIR', 'WANDB_CACHE_DIR', 'WANDB_DATA_DIR', 'WANDB_DIR'):
    Path(os.environ[name]).resolve().relative_to(root)
probe = Path(os.environ['TMPDIR']) / 'write_fsync_probe'
with probe.open('xb') as handle:
    handle.write(b'workspace-write-fsync-ok\n')
    handle.flush()
    os.fsync(handle.fileno())
probe.unlink()
AUDIT
exec python -m sf_working_directories.IntrMotiv.dmlab.train_hipposlam $CMD
