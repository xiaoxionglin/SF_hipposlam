"""Fixed-data fitting must retain production timing and exclude test targets."""
from types import SimpleNamespace
import copy
import hashlib

import numpy as np
import pytest
import torch

from sf_working_directories.IntrMotiv.evaluation.action_composition_probe import (
    PredictorCore, fit_predictor, load_encoded, pack_training, selected_runs,
)
from sf_working_directories.IntrMotiv.evaluation.ca3_action_prediction import export_encoded_panel


def fixture(mode='per_action'):
    cfg = SimpleNamespace(ca3_action_memory=mode, ca3_action_memory_rank=2, ca3_action_memory_tag_dim=4,
        Hippo_n_feature=2, Hippo_R=2, Hippo_L=3, dmlab_reduced_action_set=True,
        recurrence=4, learning_rate=.001, adam_eps=1e-6, adam_beta1=.9, adam_beta2=.999,
        ca3_state_readout_active_coeff=1., ca3_state_readout_zero_coeff=.1, ca3_action_memory_bypass_coeff=1.)
    rng=np.random.default_rng(42)
    head=rng.uniform(size=(18,1,3)).astype(np.float32)
    head[:,:,:2]*=(rng.uniform(size=(18,1,2))>.5)
    done=np.zeros((18,1),bool);done[[5,11,17]]=True
    data=dict(head=head,actions=(np.arange(18)%5)[:,None],dones=done)
    return cfg,data


def test_pose_free_export_is_exclusive_hashed_and_strict(tmp_path):
    cfg,data=fixture()
    metadata=dict(schema='intrmotiv/encoded-sensory-panel/v1', policy_and_graph_frozen=True,
        pose_perturbation_leaves_policy_features_exact=True,
        encoded_sensory_sha256=hashlib.sha256(data['head'].tobytes()).hexdigest(),
        config=dict(Hippo_n_feature=2),bypass_size=1)
    path=tmp_path/'panel.npz'
    export_encoded_panel(path,**data,metadata=metadata)
    restored,meta=load_encoded(path)
    assert np.array_equal(restored['head'],data['head']) and meta==metadata
    with pytest.raises(FileExistsError):export_encoded_panel(path,**data,metadata=metadata)
    with np.load(path) as archive:values={key:archive[key] for key in archive.files}
    values['position']=np.zeros((18,1,2))
    np.savez(tmp_path/'leak.npz',**values)
    with pytest.raises(ValueError,match='timing only'):load_encoded(tmp_path/'leak.npz')


def test_padding_resets_and_training_targets_do_not_cross_episodes():
    cfg,data=fixture()
    head,action,valid,done,scalar=pack_training(data,cfg,[0,1])
    assert head.shape==(2,8,4) and valid.sum()==12
    assert (head[:,0,-1]==5).all() and (head[:,1:6,-1].long()==action[:,:5]).all()
    assert torch.equal(scalar[:,0,:,0],head[:,0,:2])
    assert not valid[:,6:].any() and done[:,5:].all()
    # Four usable pairs per episode: boundary between 64-like chunks excluded.
    expected=sum(int((valid[:,offset:offset+3]&valid[:,offset+1:offset+4]&~done[:,offset:offset+3]).sum()) for offset in (0,4))
    assert expected==8


@pytest.mark.parametrize('mode',['parallel','per_action'])
def test_canonical_replay_updates_only_fresh_predictor_and_transport(mode):
    torch.set_num_threads(1)
    cfg,data=fixture(mode)
    torch.manual_seed(7);core=PredictorCore(cfg,1)
    initial={key:value.clone() for key,value in core.state_dict().items()}
    report=fit_predictor(core,data,dict(train_episodes=[0,1],epochs=2))
    assert report['optimizer_steps']==4
    assert all(row['targets']==8 and row['maximum_replay_error']==0 for row in report['epochs'])
    assert any(not torch.equal(value,core.state_dict()[key]) for key,value in initial.items() if 'prediction' in key)
    if mode=='per_action':
        assert any(not torch.equal(value,core.state_dict()[key]) for key,value in initial.items() if 'transport' in key)
    altered=copy.deepcopy(data);altered['head'][12:]=12345
    torch.manual_seed(7);other=PredictorCore(cfg,1)
    fit_predictor(other,altered,dict(train_episodes=[0,1],epochs=2))
    assert all(torch.equal(value,other.state_dict()[key]) for key,value in core.state_dict().items())


def test_twenty_offline_cells_derive_from_exact_production_seeds():
    from pathlib import Path
    from hpc_runs.intrmotiv_study import load_study
    root=Path(__file__).resolve().parents[3]
    study=load_study(root/'hpc_runs/studies/ca3_action_transport_80_20261113.study.json')
    rows=selected_runs(study)
    assert len(rows)==20
    for condition in ('PAR_LINEAR','TAG_R2'):
        assert sorted(row.seed for row in rows if row.factors['memory']==condition)==sorted(study.seeds)


def test_heldout_words_are_absent_from_all_training_episode_windows(tmp_path):
    from pathlib import Path
    from hpc_runs.intrmotiv_study import load_study
    from sf_working_directories.IntrMotiv.evaluation.action_composition_probe import make_protocol
    study=load_study(Path(__file__).resolve().parents[3]/'hpc_runs/studies/ca3_action_transport_80_20261113.study.json')
    cfg,data=fixture()
    metadata=dict(config=dict(Hippo_n_feature=16,Hippo_R=8,Hippo_L=64,dmlab_reduced_action_set=True,
        dmlab_extended_action_set=False,dmlab_navigation_action_set=False,ca3_action_memory_tag_dim=4,
        ca3_state_readout_active_coeff=1.,ca3_state_readout_zero_coeff=.1,ca3_action_memory_bypass_coeff=1.,
        learning_rate=.0002,recurrence=64,adam_eps=1e-6,adam_beta1=.9,adam_beta2=.999),bypass_size=13)
    head=np.ones((144,1,29),np.float32)
    actions=np.tile(np.arange(12)%5,12)[:,None]
    actions[96:]=4-actions[96:]
    done=np.zeros((144,1),bool);done[11::12]=True
    panel=tmp_path/'panel';panel.write_bytes(b'fixed-data-test')
    protocol=make_protocol(study,panel,dict(head=head,actions=actions,dones=done),metadata)
    counts=protocol['streams'][0]['composition_support']['8']
    assert protocol['train_episodes']==list(range(8)) and protocol['test_episodes']==[8,9,10,11]
    assert counts['training_distinct_words']==4
    assert counts['test_windows']==counts['genuinely_unseen_test_windows']==2
    assert protocol['streams'][0]['composition_support']['1']['genuinely_unseen_test_windows']==0
    assert len(protocol['fits'])==20
