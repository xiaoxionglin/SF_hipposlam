import copy

import pytest
import torch

from sf_working_directories.IntrMotiv.evaluation import matched_prefix_panels as panels
from sf_working_directories.IntrMotiv.evaluation import target_control_interventions as ev
from sf_working_directories.IntrMotiv.tests.test_landmark_matched_interventions import (
    Actor, Env, configure_fake_runtime,
)


REGIONS = {0: [-.5, .5, -1, 1], 1: [.5, 1.5, -1, 1], 2: [1.5, 2.5, -1, 1]}


def collect(monkeypatch, seed=31000, attempts=2):
    cfg = configure_fake_runtime(monkeypatch)
    _, summary = ev.run_landmark_matched_interventions(
        cfg, Env(), None, Actor(), "checkpoint", torch.device("cpu"), 1000, True,
        max_sources=3, targets_per_source=2, repeats=2, prefix_cap=8,
        target_regions=REGIONS, common_target_panel=True, physical_horizon=3,
        collect_prefixes=True, discovery_seed_start=seed, discovery_attempts=attempts)
    return cfg, summary["prefix_panel"]


def test_discovery_records_first_source_per_seed_without_command_outcomes(monkeypatch):
    _, panel = collect(monkeypatch)
    panels.validate_panel(panel, n_nodes=3, n_actions=3, regions=REGIONS)
    assert panel["discovery_seeds"] == [31000, 31001]
    assert panel["discovery_decisions"] == 16
    assert len({(r["source"], r["seed"]) for r in panel["starts"]}) == len(panel["starts"])
    assert all("hit" not in row and "success" not in row for row in panel["starts"])


def test_common_prefix_replays_each_models_own_state(monkeypatch):
    cfg, collected = collect(monkeypatch)
    merged = panels.merge_discovery_panels([collected], seed_start=31000, seed_count=2,
        repeats=2, targets_per_source=2, regions=REGIONS, n_nodes=3, n_actions=3, prefix_cap=8)
    panel = panels.slice_panel(merged, 0, 2)

    class DifferentState(Actor):
        def forward_core(self, h, state):
            out, _ = super().forward_core(h, state)
            return out, state + 2

    rows, summary = ev.run_landmark_matched_interventions(
        cfg, Env(), None, DifferentState(), "checkpoint", torch.device("cpu"), 1000, True,
        target_regions=REGIONS, common_target_panel=True, physical_horizon=3,
        prefix_panel=panel)
    assert summary["exact_start_verified"] and summary["starts_evaluated"] == 2
    assert summary["prefix_panel_sha256"] == merged["sha256"]
    assert set(zip(rows.source, rows.repeat)) == {(r["source"],r["repeat"]) for r in panel["starts"]}
    assert summary["paired_physical_entry_lift"] == 1
    assert summary["missing"] == []


def test_nonzero_repeat_numbers_survive_shard(monkeypatch):
    cfg, panel = collect(monkeypatch)
    panel = panels.slice_panel(panel, 1, 1)
    panel["starts"][0]["repeat"] = 7
    panel = panels.seal_panel(panel)
    rows, summary = ev.run_landmark_matched_interventions(
        cfg, Env(), None, Actor(), "checkpoint", torch.device("cpu"), 1000, True,
        target_regions=REGIONS, common_target_panel=True, physical_horizon=3,
        prefix_panel=panel)
    assert set(rows.repeat) == {7}
    assert summary["paired_comparisons"] == 2


def test_merge_requires_exact_nonoverlapping_seed_intervals(monkeypatch):
    _, first = collect(monkeypatch)
    _, second = collect(monkeypatch, seed=31002)
    kwargs = dict(seed_start=31000, seed_count=4, repeats=3, targets_per_source=2,
                  regions=REGIONS, n_nodes=3, n_actions=3, prefix_cap=8)
    merged = panels.merge_discovery_panels([second, first], **kwargs)
    assert merged["discovery_seeds"] == list(range(31000,31004))
    assert all([r["seed"] for r in merged["starts"] if r["source"] == s]
               == sorted(r["seed"] for r in merged["starts"] if r["source"] == s)
               for s in range(3))
    with pytest.raises(ValueError, match="exactly cover"):
        panels.merge_discovery_panels([first], **kwargs)
    with pytest.raises(ValueError, match="Duplicate"):
        panels.merge_discovery_panels([first, first], **kwargs)


def test_digest_excludes_model_state_and_explicitly_checked_history(monkeypatch):
    a = {"image": torch.zeros(2), "__position": torch.ones(3), "__state": torch.zeros(4)}
    b = dict(a, __state=torch.ones(8))
    assert panels.observation_digest(a) == panels.observation_digest(b)
    b['prev_action'] = torch.tensor([[2]])
    assert panels.observation_digest(a) == panels.observation_digest(b)
    panels.validate_previous_action(b, [1,2], 3)
    with pytest.raises(ValueError,match='Previous-action'):
        panels.validate_previous_action(b, [1], 3)
    with pytest.raises(ValueError,match='Previous-action'):
        panels.validate_previous_action(b, [], 3)
    b["__position"] = torch.zeros(3)
    assert panels.observation_digest(a) != panels.observation_digest(b)
    cfg, panel = collect(monkeypatch)
    panel = panels.slice_panel(panel, 0, 1)
    panel["starts"][0]["observation_sha256"] = "0" * 64
    panel = panels.seal_panel(panel)
    with pytest.raises(RuntimeError, match="did not reproduce"):
        ev.run_landmark_matched_interventions(
            cfg, Env(), None, Actor(), "checkpoint", torch.device("cpu"), 1000, True,
            target_regions=REGIONS, common_target_panel=True, physical_horizon=3,
            prefix_panel=panel)


def test_panel_mutation_and_unbounded_native_work_fail(monkeypatch):
    cfg, panel = collect(monkeypatch)
    changed = copy.deepcopy(panel)
    changed["starts"][0]["prefix"].append(2)
    with pytest.raises(ValueError, match="digest mismatch"):
        panels.validate_panel(changed, n_nodes=3, n_actions=3)
    with pytest.raises(ValueError, match="bounded discovery"):
        ev.run_landmark_matched_interventions(
            cfg, Env(), None, Actor(), "checkpoint", torch.device("cpu"), 1000,
            target_regions=REGIONS, common_target_panel=True, physical_horizon=3,
            collect_prefixes=True)
