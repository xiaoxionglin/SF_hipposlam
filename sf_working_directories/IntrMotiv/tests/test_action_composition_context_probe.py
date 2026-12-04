import json
from pathlib import Path
import hashlib
import numpy as np
import pytest
from hpc_runs.intrmotiv_study import load_study
from sf_working_directories.IntrMotiv.evaluation.action_composition_context_probe import prepare
from sf_working_directories.IntrMotiv.evaluation.action_composition_probe import digest,selected_runs
from sf_working_directories.IntrMotiv.evaluation.ca3_action_prediction import export_encoded_panel,file_sha256


def fixture(path,changing=False):
    path.mkdir()
    study=load_study(Path(__file__).resolve().parents[3]/'hpc_runs/studies/ca3_action_transport_80_20261113.study.json')
    head=np.zeros((20,1,29),np.float32);head[:,:,:16]=1;head[:,:,-1]=9
    if changing:head[-1,0,-3:]=[9,0,0]
    metadata=dict(schema='intrmotiv/encoded-sensory-panel/v1',policy_and_graph_frozen=True,
        pose_perturbation_leaves_policy_features_exact=True,config={'Hippo_n_feature':16},bypass_size=13,
        encoded_sensory_sha256=hashlib.sha256(head.tobytes()).hexdigest())
    panel=path/'panel.npz';export_encoded_panel(panel,head,np.zeros((20,1),np.int64),np.zeros((20,1),bool),metadata)
    original=dict(study_sha256=study.fingerprint,encoded_panel=str(panel),encoded_panel_sha256=file_sha256(panel),horizons=[1,8],source_stride=8)
    (path/'protocol.json').write_text(json.dumps(original))
    receipts=[]
    for run in selected_runs(study):
        folder=path/run.name;folder.mkdir();weight=folder/'final.pth';weight.write_bytes(b'frozen-test-weights')
        (folder/'result.json').write_text(json.dumps(dict(protocol_sha256=digest(original),final_sha256=file_sha256(weight),reference_run=run.name,seed=run.seed,memory=run.factors['memory'])))
        receipts.append(dict(reference_run=run.name,returncode=0))
    (path/'fit_receipts.json').write_text(json.dumps(receipts))
    return study,path


def test_static_context_is_verified_from_observations_and_known_interface(tmp_path):
    protocol,*_=prepare(*fixture(tmp_path/'fixed'))
    assert protocol['known_bypass_indices']==[10,11,12]
    assert protocol['known_source_values']==[0,0,9]
    assert protocol['additional_optimizer_steps']==0 and len(protocol['sources'])==20
    with pytest.raises(ValueError,match='constant one-hot'):
        prepare(*fixture(tmp_path/'changing',changing=True))


def test_reevaluation_rejects_modified_fitted_weights(tmp_path):
    study,path=fixture(tmp_path/'fixed')
    (path/selected_runs(study)[0].name/'final.pth').write_bytes(b'changed')
    with pytest.raises(ValueError,match='frozen weight digest'):
        prepare(study,path)
