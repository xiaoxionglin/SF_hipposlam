import numpy as np
import pytest

from hpc_runs.ca3_action_observation_analysis import episode_partition


def test_partition_uses_complete_episode_identity_without_crossing_stream_splits():
    done=np.zeros((12,2),bool);done[[2,5,8],0]=True;done[[3,6,9],1]=True
    assert episode_partition(done)==([0,1],[2,3])
    done[:,1]=False
    with pytest.raises(ValueError,match='two calibration episodes'):
        episode_partition(done)


def test_nonterminal_panel_gets_geometry_without_model_or_episode_split(tmp_path, monkeypatch):
    import csv
    import json
    import sys
    from pathlib import Path
    from types import SimpleNamespace
    from hpc_runs import ca3_action_observation_analysis as analysis
    from sf_working_directories.IntrMotiv.evaluation import submit_place_field_sweep as submitter

    manifest=tmp_path/'manifest.tsv'
    row={'target_frames':'5000000','label_suffix':'early','run_dir':'unused','checkpoint':'unused'}
    with manifest.open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=row,delimiter='\t');writer.writeheader();writer.writerow(row)
    (tmp_path/'study_manifest.json').write_text(json.dumps({'study_id':'fixture','study_sha256':'test'}))
    study=SimpleNamespace(fingerprint='test',telemetry={'target_frames':[5000000,75000000]},
                          provenance=lambda:{'study_sha256':'test'})
    monkeypatch.setattr(analysis,'load_study',lambda _:study)
    monkeypatch.setattr(submitter,'workspace_path',lambda path,*_:Path(path))
    monkeypatch.setenv('SLURM_JOB_ID','test')
    monkeypatch.setattr(sys,'argv',['test','--manifest',str(manifest),'--row-index','0',
                        '--panel',str(tmp_path/'panel.npz'),'--output-dir',str(tmp_path/'out')])
    calls=[]
    monkeypatch.setattr(analysis.subprocess,'run',lambda command,**kwargs:calls.append(command))
    monkeypatch.setattr(analysis,'episode_partition',lambda _:pytest.fail('Nonterminal row must not fit a predictor'))
    analysis.main()
    assert len(calls)==1 and calls[0][2].endswith('.physical_prediction_strata')
    assert json.loads((tmp_path/'out/early/protocol.json').read_text())['study_sha256']=='test'
