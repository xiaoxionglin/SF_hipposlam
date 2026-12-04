from types import SimpleNamespace

import json
import numpy as np
import torch

from sf_working_directories.IntrMotiv.dmlab.ca3_action_memory import ActionMemoryPrediction, FiniteActionMemory
from sf_working_directories.IntrMotiv.evaluation.action_branch_prediction import ActionBranchPrediction
from sf_working_directories.IntrMotiv.evaluation import submit_place_field_sweep


def fixture(tmp_path, monkeypatch, auxiliary=True):
    monkeypatch.setattr(submit_place_field_sweep, "WORKSPACE_ROOT", tmp_path)
    memory = FiniteActionMemory(SimpleNamespace(
        ca3_action_memory="per_action", ca3_action_memory_rank=2, ca3_action_memory_tag_dim=4,
        Hippo_n_feature=2, Hippo_R=2, Hippo_L=3, dmlab_reduced_action_set=True))
    core = SimpleNamespace(Hippo_n_feature=2, bypass_size=1, action_memory=memory,
                           action_memory_prediction=ActionMemoryPrediction(memory, 1, 0) if auxiliary else None,
                           action_state=lambda state: state)
    branch = dict(source=0, repeat=0, prefix_seed=5, command=1, prefix=[0, 1],
                  head=torch.tensor([[1., 0., 2.]]), core_output=torch.zeros(1, 8),
                  state=torch.zeros(1, memory.state_size), actions=[0, 1, 2],
                  sensory=[torch.tensor([[0., 1., 3.]])] * 3,
                  positions=[[0, 0, 0]] * 3, terminal_censored=True)
    return SimpleNamespace(core=core), branch


def test_recursive_forecasts_do_not_consume_future_observations(tmp_path, monkeypatch):
    actor, branch = fixture(tmp_path, monkeypatch)
    first = ActionBranchPrediction(actor, tmp_path / "first", [1, 2, 4])
    first(branch)
    branch["sensory"] = [torch.tensor([[5., 8., -3.]])] * 3
    second = ActionBranchPrediction(actor, tmp_path / "second", [1, 2, 4])
    second(branch)
    with np.load(tmp_path / "first/branch_00000.npz") as a, np.load(tmp_path / "second/branch_00000.npz") as b:
        assert np.array_equal(a["trained_model"], b["trained_model"])
        assert not np.array_equal(a["target_sensory"], b["target_sensory"])
        assert a["actions"].tolist() == [0, 1, 2]
    report = json.loads((tmp_path / "first/summary.json").read_text())
    assert all(row["status"] == "unobserved_horizon" for row in report["metrics"] if row["horizon"] == 4)
    assert {row["model"] for row in report["metrics"] if row["status"] == "scored"} == {
        "trained_model", "wrong_action_control", "persistence", "zero"}


def test_baseline_has_no_fabricated_trained_prediction(tmp_path, monkeypatch):
    actor, branch = fixture(tmp_path, monkeypatch, auxiliary=False)
    observer = ActionBranchPrediction(actor, tmp_path / "baseline", [1])
    observer(branch)
    assert {row["model"] for row in observer.rows} == {"persistence", "zero"}


def test_no_terminal_reset_observation_is_scored(tmp_path, monkeypatch):
    actor, branch = fixture(tmp_path, monkeypatch)
    branch["actions"] = []; branch["sensory"] = []
    observer = ActionBranchPrediction(actor, tmp_path / "empty", [1])
    observer(branch)
    assert observer.rows[0]["status"] == "no_valid_outcome"
    assert not list((tmp_path / "empty").glob("*.npz"))
