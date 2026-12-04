"""Negative controls for release qualification, independent of model fitting."""
import copy

import pytest
import torch

from hpc_runs.intrmotiv_study.action_memory_audit import audit_tensors
from hpc_runs.intrmotiv_study.spec import SpecError


def fixture(mode="per_action"):
    model = {name: torch.ones(2) for name in ("encoder.trunk.weight", "encoder.DG_projection.batchnorm1d.running_mean",
             "decoder.weight", "action_parameterization.weight", "critic_linear.weight")}
    if mode != "off":
        model["core.action_memory_prediction.network.weight"] = torch.ones(2)
    if mode in {"per_action", "shared"}:
        model["core.action_memory.transport.factor_a"] = torch.ones(2)
    initial = {"model": model, "optimizer": {"state": {}}}
    terminal = copy.deepcopy(initial)
    for name in terminal["model"]:
        if not name.startswith("encoder."):
            terminal["model"][name] += 1
    return copy.deepcopy(model), initial, terminal


@pytest.mark.parametrize("mode", ["off", "scalar", "parallel", "per_action", "shared"])
def test_declared_frozen_representation_and_learning(mode):
    assert audit_tensors(*fixture(mode), mode)["encoder_and_bn_exact"]


@pytest.mark.parametrize("defect", ["bn", "source", "nan", "worker", "map", "optimizer", "wrong_arm"])
def test_release_rejects_incorrect_learning(defect):
    source, initial, terminal = fixture()
    mode = "per_action"
    if defect == "bn":
        terminal["model"]["encoder.DG_projection.batchnorm1d.running_mean"] += 1
    elif defect == "source":
        source["encoder.trunk.weight"] += 1
    elif defect == "nan":
        terminal["model"]["critic_linear.weight"][0] = float("nan")
    elif defect == "worker":
        for key in ("decoder.weight", "action_parameterization.weight"):
            terminal["model"][key] = initial["model"][key].clone()
    elif defect == "map":
        terminal["model"]["core.action_memory.transport.factor_a"] = initial["model"]["core.action_memory.transport.factor_a"].clone()
    elif defect == "optimizer":
        initial["optimizer"]["state"][0] = {"step": 1}
    else:
        mode = "off"
    with pytest.raises(SpecError):
        audit_tensors(source, initial, terminal, mode)


def test_dg_only_source_exempts_goal_decoder_but_not_sensory_contract(tmp_path):
    import json
    from hpc_runs.intrmotiv_study.transfer_audit import INTERFACE, _sha256, _source

    checkpoint = tmp_path / "source.pth"
    torch.save({"model": {"encoder.weight": torch.ones(2)}}, checkpoint)
    source_config = {key: "fixture" for key in INTERFACE}
    (tmp_path / "config.json").write_text(json.dumps(source_config))
    config = {**source_config, "transfer_scope": "dg", "transfer_model_path": str(checkpoint),
              "transfer_freeze_worker": False}
    metadata = {"source_checkpoint_sha256": _sha256(checkpoint)}
    config["hrl_goal_conditioning"] = "different_fresh_decoder"
    with pytest.raises(SpecError, match="hrl_goal_conditioning"):
        _source(config, metadata, {})
    assert _source(config, metadata, {}, require_goal_interface=False)[1]
    config["depth_sensor_inverse"] = True
    with pytest.raises(SpecError, match="depth_sensor_inverse"):
        _source(config, metadata, {}, require_goal_interface=False)
    config["depth_sensor_inverse"] = False
    config["transfer_freeze_worker"] = True
    with pytest.raises(SpecError, match="fresh worker"):
        _source(config, metadata, {}, require_goal_interface=False)


@pytest.mark.parametrize("defect", [None, "nan", "negative_inf", "valid_anchor", "ready_threshold", "parameter"])
def test_only_declared_unavailable_graph_entries_allow_infinity(defect):
    from hpc_runs.intrmotiv_study.action_memory_audit import audit_model_state
    model = {"core.policy_graph.anchor_last_score": torch.tensor([float("inf"), 0.1]),
             "core.policy_graph.anchor_valid": torch.tensor([False, True]),
             "core.policy_graph.prediction_absolute_threshold": torch.tensor(float("inf")),
             "core.policy_graph.prediction_excess_threshold": torch.tensor(float("inf")),
             "core.policy_graph.calibration_ready": torch.tensor(False),
             "critic_linear.weight": torch.ones(2)}
    if defect == "nan":
        model["core.policy_graph.anchor_last_score"][0] = float("nan")
    elif defect == "negative_inf":
        model["core.policy_graph.anchor_last_score"][0] = -float("inf")
    elif defect == "valid_anchor":
        model["core.policy_graph.anchor_valid"][0] = True
    elif defect == "ready_threshold":
        model["core.policy_graph.calibration_ready"] = torch.tensor(True)
    elif defect == "parameter":
        model["critic_linear.weight"][0] = float("inf")
    if defect:
        with pytest.raises(SpecError, match="nonfinite"):
            audit_model_state(model, "fixture")
    else:
        assert len(audit_model_state(model, "fixture")) == 3


@pytest.mark.parametrize("defect", [None, "source_feature_mean", "counter_not_reset", "counter_changed_during_training"])
def test_source_recruitment_counters_reset_but_sensory_map_stays_exact(defect):
    source, initial, terminal = fixture()
    key = "encoder.DG_projection.weight_generation"
    source[key] = torch.tensor(16)
    initial["model"][key] = torch.tensor(0)
    terminal["model"][key] = torch.tensor(0)
    if defect == "source_feature_mean":
        name = "encoder.DG_projection.feature_running_mean"
        source[name] = torch.ones(2)
        initial["model"][name] = terminal["model"][name] = torch.zeros(2)
    elif defect == "counter_not_reset":
        initial["model"][key] = terminal["model"][key] = torch.tensor(16)
    elif defect == "counter_changed_during_training":
        terminal["model"][key] = torch.tensor(1)
    if defect:
        with pytest.raises(SpecError):
            audit_tensors(source, initial, terminal, "per_action")
    else:
        result = audit_tensors(source, initial, terminal, "per_action")
        assert result["source_bookkeeping_reset_tensors"] == [key]
