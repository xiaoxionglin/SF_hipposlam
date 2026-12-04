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
