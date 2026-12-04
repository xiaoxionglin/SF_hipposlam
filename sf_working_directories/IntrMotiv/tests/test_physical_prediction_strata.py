import json
from pathlib import Path

import numpy as np
import pytest

from hpc_runs.intrmotiv_study.geometry import entity_record
from sf_working_directories.IntrMotiv.evaluation import physical_prediction_strata as physical


def open_room():
    return entity_record('*******\n*PPPPP*\n*PPPPP*\n*PPPPP*\n*PPPPP*\n*PPPPP*\n*******',
                         map_seed=1,wall_removal_probability=0)


def test_archived_legacy_geometry_selects_actual_third_map():
    source=Path(__file__).resolve().parents[3]/'deepmindlab_patch/game_scripts/levels/openfield_map2_fixed_loc3_noreward.lua'
    record=physical.legacy_map3_geometry(source)
    assert record['selected_map']==3 and record['bounds']==[100,2000,100,2000]
    assert 'G' not in record['entity_layer'] and len(record['lua_source_sha256'])==64


def test_clearance_uses_walls_and_rejects_mismatched_geometry():
    geometry=open_room()
    assert physical.wall_clearance([[120,350],[350,350]],geometry).tolist()==[20,250]
    for bad in ([[50,350]],[[900,350]],[[float('nan'),350]]):
        with pytest.raises(ValueError):
            physical.wall_clearance(bad,geometry)


def test_strata_never_pair_reset_observation_with_preceding_action():
    data=dict(dones=np.array([[False],[True],[False],[False]]),
        obs_pos=np.array([[[350,350,0]],[[350,350,0]],[[120,350,0]],[[350,350,0]]]),
        obs_rot=np.zeros((4,1,3)),actions=np.zeros((4,1,1),int))
    masks,metadata=physical.make_strata(data,open_room(),minimum_lag=2)
    assert masks['stratum_free_space'][:,0].tolist()==[True,False,False,False]
    assert masks['stratum_wall_adjacent_transition'][:,0].tolist()==[False,False,True,False]
    assert 'not certified engine contact' in metadata['wall_scope']


def test_loop_requires_excursion_distinct_word_and_single_episode():
    xy=np.array([[200,200],[200,200],[200,200],[200,200],[450,200],[200,200],[200,200]])
    actions=np.array([0,0,1,1,1,1,0])
    done=np.zeros(7,bool)
    labels,pairs=physical.loop_revisits(xy,np.zeros(7),actions,done,minimum_lag=2)
    assert labels[5] and pairs[0]['earlier']==2 and pairs[0]['lag']==3
    still,_=physical.loop_revisits(np.full((7,2),200),np.zeros(7),actions,done,minimum_lag=2)
    assert not still.any()
    same,_=physical.loop_revisits(xy,np.zeros(7),np.zeros(7,int),done,minimum_lag=2)
    assert not same.any()
    done[4]=True
    reset,_=physical.loop_revisits(xy,np.zeros(7),actions,done,minimum_lag=2)
    assert not reset.any()


def test_strata_sidecar_requires_exact_panel_and_boolean_shape(tmp_path):
    path=tmp_path/'strata.npz'
    np.savez(path,panel_sha256='panel',metadata=json.dumps({'scope':'fixture'}),stratum_free_space=np.ones((4,1),bool))
    masks,metadata=physical.load_strata(path,'panel',(4,1))
    assert masks['stratum_free_space'].all() and metadata['scope']=='fixture'
    with pytest.raises(ValueError,match='different observation panel'):
        physical.load_strata(path,'other',(4,1))
    with pytest.raises(ValueError,match='aligned boolean'):
        physical.load_strata(path,'panel',(3,1))
