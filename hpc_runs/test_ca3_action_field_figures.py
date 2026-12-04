from pathlib import Path
import pandas as pd
import pytest
from hpc_runs.intrmotiv_study import load_study
from hpc_runs.ca3_action_field_figures import selected_rows,frozen_segments


def test_selects_all_declared_conditions_at_prespecified_age_and_seed():
    study=load_study(Path(__file__).with_name('studies')/'ca3_action_transport_80_20261113.study.json')
    rows=[dict(seed=str(run.seed),target_frames='75000000',condition=run.condition,
        run_dir='/workspace/00_'+run.name) for run in study.expand_runs()]
    selected=selected_rows(study,rows,99,75000000)
    assert len(selected)==8 and all(row['seed']=='99' for row in selected)
    with pytest.raises(ValueError,match='exactly once'):
        selected_rows(study,[row for row in rows if row!=selected[0]],99,75000000)
    with pytest.raises(ValueError,match='declared'):
        selected_rows(study,rows,999,75000000)


def test_trajectory_segments_never_cross_agent_or_episode_reset():
    pose=pd.DataFrame(dict(x=[0,1,100,101,500,501],y=[0]*6,agent=[0,0,0,0,1,1],
        num_traj=[0,0,1,1,0,0],frame=[0,1,2,3,0,1]))
    segments=frozen_segments(pose)
    assert [segment[:,0].tolist() for segment in segments]==[[0,1],[100,101],[500,501]]
    with pytest.raises(ValueError,match='Duplicate'):
        frozen_segments(pd.concat([pose,pose.iloc[:1]],ignore_index=True))


def test_archived_walls_keep_world_coordinates_when_field_bounds_are_cropped():
    from hpc_runs.ca3_action_field_figures import overlay_archived_walls
    from hpc_runs.intrmotiv_study.spatial_contract import SpatialBounds
    class Axis:
        def __init__(self):self.patches=[]
        def add_patch(self,patch):self.patches.append(patch)
    axis=Axis()
    data={'certified_geometry':{'entity_layer':'*  \n  *','cell_size':100}}
    overlay_archived_walls(axis,data,SpatialBounds(100,300,0,200))
    assert [patch.get_xy() for patch in axis.patches]==[(0,100),(200,0)]
