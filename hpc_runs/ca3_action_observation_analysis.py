"""Run terminal sensory diagnostics on a canonical row's recorded observations.

This thin adapter supplies whole-episode splits and geometry sidecars to the
existing evaluator. Field collection stays in the canonical manifest worker.
It requires a compute allocation and never changes training or model weights.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from hpc_runs.intrmotiv_study import load_study


def episode_partition(dones):
    dones = np.asarray(dones, dtype=bool)
    if dones.ndim != 2 or not dones.size:
        raise ValueError("Recorded episode boundaries must have time and stream axes")
    episode = np.concatenate((np.zeros((1,dones.shape[1]),dtype=int),np.cumsum(dones[:-1],axis=0)))
    common = set.intersection(*(set(episode[:,index].tolist()) for index in range(episode.shape[1])))
    if not {0,1,2}.issubset(common):
        raise ValueError("Need two calibration episodes and at least one separate test episode in every stream")
    return [0,1], sorted(common-{0,1})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--row-index", type=int, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Native prediction analysis requires a compute allocation")
    root = Path(__file__).resolve().parents[1]
    provenance = json.loads(args.manifest.with_name('study_manifest.json').read_text())
    study_path = root/'hpc_runs/studies'/(provenance['study_id']+'.study.json')
    study = load_study(study_path)
    if study.fingerprint != provenance['study_sha256']:
        raise ValueError("Analysis manifest differs from its immutable StudySpec")
    with args.manifest.open() as stream:
        rows = list(csv.DictReader(stream,delimiter='\t'))
    if not 0 <= args.row_index < len(rows):
        raise ValueError("Manifest row index out of bounds")
    row = rows[args.row_index]
    from sf_working_directories.IntrMotiv.evaluation.submit_place_field_sweep import workspace_path
    panel = workspace_path(args.panel,'Factual sensory panel')
    output = workspace_path(args.output_dir,'Sensory diagnostics')/row['label_suffix']
    output.mkdir(parents=True,exist_ok=False)
    # Geometry is needed for readable field/trajectory figures at every saved
    # age. Derive it from this row's actual panel; only terminal rows proceed
    # to predictor loading and whole-episode calibration/test partitioning.
    strata = output/'physical_strata.npz'
    subprocess.run([sys.executable,'-m','sf_working_directories.IntrMotiv.evaluation.physical_prediction_strata',
        '--panel',str(panel),'--lua-source',str(root/'deepmindlab_patch/game_scripts/levels/openfield_map2_fixed_loc3_noreward.lua'),
        '--output',str(strata)],cwd=root,check=True)
    if int(row['target_frames']) != study.telemetry['target_frames'][-1]:
        (output/'protocol.json').write_text(json.dumps({**study.provenance(),
            'scope':'geometry for nonterminal field figures; no sensory model evaluation'},indent=2)+'\n')
        print('Nonterminal field row: retained panel and geometry; terminal sensory analysis not requested.')
        return
    with np.load(panel,allow_pickle=False) as archive:
        train,test = episode_partition(archive['dones'])
    split = dict(calibration_episodes=train,test_episodes=test,source_stride=8,horizons=[1,2,4,8,16,32,64],
        scope='whole-episode partition; valid windows within any truncated final episode retained')
    (output/'protocol.json').write_text(json.dumps({**study.provenance(),**split},indent=2)+'\n')
    run_name=Path(row['run_dir']).name.removeprefix('00_')
    command=[sys.executable,'-m','sf_working_directories.IntrMotiv.evaluation.ca3_action_prediction',
        '--study',str(study_path),'--run-dir',row['run_dir'],'--checkpoint',row['checkpoint'],
        '--panel',str(panel),'--strata',str(strata),'--output',str(output/(run_name+'_prediction.json')),
        '--source-stride','8','--train-episodes',*map(str,train),'--test-episodes',*map(str,test)]
    subprocess.run(command,cwd=root,check=True)


if __name__ == '__main__':
    main()
