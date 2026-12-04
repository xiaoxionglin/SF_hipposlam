"""Episode integrity and heldout-baseline checks for sensory diagnostics."""

from types import SimpleNamespace
import hashlib

import numpy as np
import pytest
import torch

from sf_working_directories.IntrMotiv.dmlab.ca3_action_memory import (
    ActionMemoryPrediction, FiniteActionMemory,
)
from sf_working_directories.IntrMotiv.evaluation.ca3_action_prediction import (
    calibrated_target_regions, evaluate_stream, file_sha256, fit_state_only,
    repeated_landmark_events, sensory_metrics, valid_starts,
)


def test_physical_calibration_uses_rate_not_occupancy_and_preserves_silence():
    xy = np.array([[10., 10.]] * 10 + [[110., 10.]] * 20 + [[210., 10.]])
    dg = np.zeros((31, 3)); dg[:10, 0] = 2; dg[10:30, 0] = 1.5; dg[-1, 0] = 100
    dg[:, 1] = dg[:, 0]  # coincident units must not be forced into distinct peaks
    report = calibrated_target_regions(dg, xy)
    assert report["regions"] == {"0": [0., 100., 0., 100.], "1": [0., 100., 0., 100.]}
    assert report["units"][2]["status"] == "no_active_supported_cell"
    assert report["supported_cells"] == 2
    assert report["units"][0]["peak_visits"] == 10
from sf_working_directories.IntrMotiv.evaluation.observation_panel import save_panel


def memory():
    return FiniteActionMemory(SimpleNamespace(
        ca3_action_memory="per_action", ca3_action_memory_rank=2,
        ca3_action_memory_tag_dim=4, Hippo_n_feature=2, Hippo_R=2,
        Hippo_L=3, dmlab_reduced_action_set=True,
    ))


def test_recursive_windows_reject_episode_and_invalid_gaps():
    valid = np.array([1, 1, 1, 1, 0, 1, 1, 1], dtype=bool)
    done = np.array([0, 0, 1, 0, 0, 0, 0, 1], dtype=bool)
    episode = np.array([0, 0, 0, 1, 1, 1, 1, 1])
    assert valid_starts(valid, done, episode, 2, [0, 1]).tolist() == [0, 5]
    assert valid_starts(valid, done, episode, 3, [0, 1]).tolist() == []


def test_repeated_landmark_requires_a_gap_and_cannot_cross_reset():
    dg = np.array([[1], [1], [0], [1], [0], [1], [0], [1]])
    done = np.array([0, 0, 0, 0, 1, 0, 0, 1], dtype=bool)
    episode = np.array([0, 0, 0, 0, 0, 1, 1, 1])
    assert repeated_landmark_events(dg, done, episode).tolist() == [False, False, False, True, False, False, False, True]


def test_sparse_metrics_do_not_hide_active_error():
    target = np.zeros((4, 2)); target[0, 0] = 2
    values = sensory_metrics(np.zeros_like(target), target)
    assert values["mse"] == 0.5
    assert values["active_mse"] == 4
    assert values["active_event_mse"] == 2
    assert values["zero_mse"] == 0
    assert values["active_coordinates"] == values["active_events"] == 1
    assert sensory_metrics(np.empty((0, 2)), np.empty((0, 2)))["mse"] is None


def test_recursive_divergence_is_retained_and_never_averaged_away():
    values = sensory_metrics(np.array([[np.inf, 0.], [1., 0.]]), np.array([[1., 0.], [1., 0.]]))
    assert values["rows"] == 2 and values["nonfinite_prediction_rows"] == 1
    assert values["mse"] is None and values["active_mse"] is None
    assert values["zero_mse"] == 0


def test_checkpoint_digest_streams_multiple_blocks_on_python_310(tmp_path):
    content = b"finite-memory" * 100000
    path = tmp_path / "panel.npz"
    path.write_bytes(content)
    assert file_sha256(path) == hashlib.sha256(content).hexdigest()


def test_state_only_baseline_fits_training_intercept_without_test_targets():
    fit = fit_state_only(torch.zeros(4, 3), torch.full((4, 2), 7.0))
    assert torch.equal(fit(torch.randn(6, 3)), torch.full((6, 2), 7.0))


def test_evaluator_uses_complete_episode_split_and_train_frequency():
    torch.manual_seed(4)
    mem = memory(); predictor = ActionMemoryPrediction(mem, bypass_size=1, hidden_size=0)
    dg = torch.zeros(12, 2); dg[:6, 0] = 2; dg[6:, 1] = 3
    bypass = torch.zeros(12, 1)
    actions = torch.arange(12) % 5
    done = np.zeros(12, dtype=bool); done[[5, 11]] = True
    episode = np.repeat([0, 1], 6)
    report = evaluate_stream(mem, predictor, dg, bypass, actions, np.ones(12, bool), done,
                             episode, [0], [1], horizons=[1, 3, 8], batch_size=2)
    assert report["train_pairs"] == 5
    assert report["training_action_support"] == [1, 1, 1, 1, 1]
    frequency = next(row for row in report["metrics"] if row.get("model") == "training_frequency"
                     and row["horizon"] == 1 and row["stratum"] == "all")
    assert frequency["mse"] == 6.5  # [2,0] versus [0,3], never test-mean fitted.
    counts = [row["rows"] for row in report["metrics"]
              if row.get("model") == "trained_model" and row["stratum"] == "all"]
    assert counts == [5, 3, 0]
    assert report["horizons"] == [1, 3, 8] and report["source_stride"] == 1
    unsupported = [row for row in report["metrics"] if row["horizon"] == 8]
    assert unsupported and all(row["rows"] == 0 and row["mse"] is None for row in unsupported)
    assert report["action_control"]["permutation"] == [1, 2, 3, 4, 0]
    assert any(row.get("model") == "candidate_action_relabel_control" for row in report["metrics"])
    assert "wall_contact" in report["missing_certified_strata"]
    with pytest.raises(ValueError, match="disjoint"):
        evaluate_stream(mem, predictor, dg, bypass, actions, np.ones(12, bool), done,
                        episode, [0], [0])


def test_observation_panel_uses_declared_workspace_and_rejects_symlink_escape(tmp_path, monkeypatch):
    from sf_working_directories.IntrMotiv.evaluation import submit_place_field_sweep
    workspace = tmp_path / "active"; workspace.mkdir()
    outside = tmp_path / "outside"; outside.mkdir()
    monkeypatch.setattr(submit_place_field_sweep, "WORKSPACE_ROOT", workspace)
    save_panel(workspace / "panel.npz", {"actions": [np.array([1])]})
    assert (workspace / "panel.npz").is_file()
    with pytest.raises(FileExistsError):
        save_panel(workspace / "panel.npz", {"actions": [np.array([1])]})
    (workspace / "escape").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="must be under"):
        save_panel(workspace / "escape" / "panel.npz", {"actions": [np.array([1])]})


def test_silent_gaps_separate_surviving_trace_from_expiry_and_reset():
    mem=memory()
    dg=torch.zeros(12,2);dg[[0,6],0]=1
    done=np.zeros(12,bool);done[[5,11]]=True
    report=evaluate_stream(mem,None,dg,torch.zeros(12,1),torch.arange(12)%5,
        np.ones(12,bool),done,np.repeat([0,1],6),[0],[1],horizons=[1])
    rows={r['stratum']:r['rows'] for r in report['metrics'] if r['model']=='zero'}
    assert rows['all']==5
    assert rows['DG_silent_gap_within_trace']==2  # gap 2 or 3, not the next episode's reset
    assert rows['long_DG_silent_gap']==1  # gap 4: finite trace is now empty
    assert report['silent_gap_scope']['DG_silent_gap_within_trace']==[2,3]


def test_learned_map_inspection_preserves_weights_and_shared_rank_one_commutes():
    from sf_working_directories.IntrMotiv.evaluation.ca3_action_prediction import transport_diagnostics
    from sf_working_directories.IntrMotiv.dmlab.ca3_action_memory import LowRankActionTransport
    mem=memory()
    mem.mode='shared';mem.transport=LowRankActionTransport(4,1,5,'shared')
    before={key:value.clone() for key,value in mem.state_dict().items()}
    result=transport_diagnostics(mem)
    assert result['nominal_rank']==1 and len(result['matrices_by_action'])==5
    assert max(row['frobenius_norm'] for row in result['commutators'])<1e-12
    assert all(torch.equal(value,mem.state_dict()[key]) for key,value in before.items())
    mem.mode='per_action';mem.transport=LowRankActionTransport(4,1,5,'per_action')
    assert max(row['frobenius_norm'] for row in transport_diagnostics(mem)['commutators'])>1e-8


def test_known_static_context_copies_only_source_values_and_removes_hook():
    from sf_working_directories.IntrMotiv.evaluation.ca3_action_prediction import KnownStaticBypass
    mem=memory();predictor=ActionMemoryPrediction(mem,2,0)
    with torch.no_grad():
        predictor.network.weight.zero_();predictor.network.bias.fill_(1.)
    scalar=torch.zeros(2,mem.n_dg,mem.expanded);state=torch.zeros(2,mem.state_size)
    bypass=torch.tensor([[2.,9.],[3.,7.]])
    actions=torch.zeros(2,3,dtype=torch.long)
    before={key:value.clone() for key,value in predictor.state_dict().items()}
    plain=predictor.imagine(mem,scalar,state,bypass,actions)
    held=KnownStaticBypass(predictor,[1]).imagine(mem,scalar,state,bypass,actions)
    assert torch.equal(plain[0][:,0],held[0][:,0])
    assert torch.equal(held[1][:,:,1],bypass[:,1,None].expand(-1,3))
    assert torch.equal(held[1][:,:,0],plain[1][:,:,0])
    assert not predictor._forward_hooks
    assert all(torch.equal(value,predictor.state_dict()[key]) for key,value in before.items())
    assert torch.equal(predictor.imagine(mem,scalar,state,bypass,actions)[1],plain[1])
    with pytest.raises(ValueError,match='unique valid'):
        KnownStaticBypass(predictor,[1,1])
