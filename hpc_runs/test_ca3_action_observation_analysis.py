import numpy as np
import pytest

from hpc_runs.ca3_action_observation_analysis import episode_partition


def test_partition_uses_complete_episode_identity_without_crossing_stream_splits():
    done=np.zeros((12,2),bool);done[[2,5,8],0]=True;done[[3,6,9],1]=True
    assert episode_partition(done)==([0,1],[2,3])
    done[:,1]=False
    with pytest.raises(ValueError,match='two calibration episodes'):
        episode_partition(done)
