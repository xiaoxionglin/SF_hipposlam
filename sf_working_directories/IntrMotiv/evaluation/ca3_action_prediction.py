"""Frozen common-panel sensory prediction; no imagined outcome is a factual label.

Existing observation_panel/place_fields own recording and model loading. This
module owns complete-episode splits, recursive sensory metrics and train-only
baselines. It does not execute alternate commands or certify physical control.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from ..dmlab.ca3_action_memory import FiniteActionMemory, advance_scalar_ca3


def file_sha256(path):
    """Stream large panel/checkpoint files on the runtime's Python 3.10."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def export_encoded_panel(path, head, actions, dones, metadata):
    """Export only factual sensory features and timing, never privileged pose.

    The encoder call and frozen-state checks belong to the existing native
    evaluator. Offline fits consume this small, immutable, explicitly typed
    artifact without rebuilding an environment or a second encoder pipeline.
    """
    head, actions, dones = np.asarray(head), np.asarray(actions), np.asarray(dones)
    if head.ndim != 3 or actions.shape[:2] != head.shape[:2] or dones.shape != head.shape[:2]:
        raise ValueError("Encoded panel requires aligned time and stream axes")
    actions = actions.reshape(head.shape[:2])
    if not np.isfinite(head).all() or actions.dtype.kind not in "iu" or dones.dtype != bool:
        raise ValueError("Require finite sensory features, integer actions and boolean boundaries")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        np.savez_compressed(handle, head=head, actions=actions, dones=dones,
                            metadata=np.asarray(json.dumps(metadata, sort_keys=True, allow_nan=False)))
    return file_sha256(path)


@torch.no_grad()
def transport_diagnostics(memory):
    """Inspect learned maps in their stored tag basis, without pose fitting.

    Singular values are coordinate-dependent magnitudes, not physical gains.
    Re-evaluating the small canonical module in float64 distinguishes the
    shared-rank-one commuting control from float32 roundoff.
    """
    if memory.transport is None:
        return None
    transport = copy.deepcopy(memory.transport).double()
    matrices = transport.matrices()[:memory.action_count].cpu()
    commutators = []
    for first in range(memory.action_count):
        for second in range(first+1, memory.action_count):
            a, b = matrices[first], matrices[second]
            commutators.append(dict(first_action=first, second_action=second,
                                    frobenius_norm=float(torch.linalg.matrix_norm(a@b-b@a))))
    eigenvalues = torch.linalg.eigvals(matrices)
    return dict(mode=memory.mode, nominal_rank=int(transport.factor_a.shape[-2]),
        matrices_by_action=matrices.tolist(), initial_tag=memory.initial_tag.cpu().tolist(),
        singular_values=torch.linalg.svdvals(matrices).tolist(),
        eigenvalues_real=eigenvalues.real.tolist(), eigenvalues_imag=eigenvalues.imag.tolist(),
        commutators=commutators,
        scope='Stored tag coordinates; no geometric coordinate change or pose supervision; magnitudes depend on this basis.')


class KnownStaticBypass:
    """Diagnostic: retain declared static context from the source observation.

    The canonical recursive transition still predicts every changing channel.
    This wrapper receives no future observations and changes no model weights.
    A caller must separately justify that the selected context is static over
    its evaluation protocol; selecting channels by forecast accuracy is invalid.
    """
    def __init__(self, predictor, indices):
        self.predictor = predictor
        self.indices = tuple(indices)
        if (not self.indices or len(set(self.indices)) != len(self.indices)
                or any(not isinstance(index, int) or not 0 <= index < predictor.bypass_size for index in self.indices)):
            raise ValueError('Require unique valid indices of known static bypass context')

    def imagine(self, memory, scalar, state, bypass, actions):
        known = bypass[:, self.indices].clone()
        def retain_context(_module, _inputs, output):
            dg, predicted, shifted_scalar, shifted_memory = output
            predicted = predicted.clone()
            predicted[:, self.indices] = known
            return dg, predicted, shifted_scalar, shifted_memory
        handle = self.predictor.register_forward_hook(retain_context)
        try:
            return self.predictor.imagine(memory, scalar, state, bypass, actions)
        finally:
            handle.remove()


def valid_starts(valid, done, episode, horizon, selected_episodes):
    """Every observation and action in a forecast stays in one valid episode."""
    if horizon < 1 or len(valid) != len(done) or len(valid) != len(episode):
        raise ValueError("Require positive horizon and aligned temporal arrays")
    starts = []
    selected = set(selected_episodes)
    for start in range(len(valid) - horizon):
        stop = start + horizon
        if (int(episode[start]) in selected and bool(valid[start:stop + 1].all())
                and not bool(done[start:stop].any())
                and bool((episode[start:stop + 1] == episode[start]).all())):
            starts.append(start)
    return np.asarray(starts, dtype=np.int64)


def sensory_metrics(prediction, target):
    """Keep zero coordinates, active coordinates and active events separate."""
    prediction, target = np.asarray(prediction), np.asarray(target)
    if prediction.shape != target.shape or not np.isfinite(target).all():
        raise ValueError("Predictions must match finite factual targets")
    active = target > 0
    # Recursive divergence is an outcome, not grounds for dropping that model
    # or scoring only its surviving rows. Undefined means remain null.
    with np.errstate(over="ignore", invalid="ignore"):
        squared = (prediction.astype(np.float64) - target.astype(np.float64)) ** 2
    event = active.any(axis=-1)
    def mean_or_none(values):
        return float(values.mean()) if values.size and np.isfinite(values).all() else None
    return {
        "rows": len(target), "coordinates": int(target.size),
        "active_coordinates": int(active.sum()), "active_events": int(event.sum()),
        "nonfinite_prediction_rows": int((~np.isfinite(prediction).all(axis=-1)).sum()),
        "mse": mean_or_none(squared), "active_mse": mean_or_none(squared[active]),
        "zero_mse": mean_or_none(squared[~active]), "active_event_mse": mean_or_none(squared[event]),
    }


def repeated_landmark_events(dg, done, episode, valid=None):
    """Reappearance after at least one inactive observation in this episode."""
    active = np.asarray(dg) > 0
    result = np.zeros(len(active), dtype=bool)
    seen = np.zeros(active.shape[1], dtype=bool)
    previous = seen.copy()
    valid = np.ones(len(active), dtype=bool) if valid is None else valid
    for t, current in enumerate(active):
        if t == 0 or done[t - 1] or episode[t] != episode[t - 1] or not valid[t - 1] or not valid[t]:
            seen[:] = False
            previous[:] = False
        if not valid[t]:
            continue
        result[t] = bool((current & ~previous & seen).any())
        seen |= current
        previous = current.copy()
    return result


def fit_state_only(source, target, ridge=1e-3):
    """Train-only standardized affine ridge baseline, including intercept.

    This diagnostic is not a resource-matched substitute for a production arm.
    All statistics and coefficients are fit on declared training episodes.
    """
    if len(source) < 2 or ridge <= 0:
        raise ValueError("State-only fit needs at least two train pairs and positive ridge")
    x, y = source.double(), target.double()
    mean, scale = x.mean(0), x.std(0, unbiased=False).clamp_min(1e-6)
    x = (x - mean) / scale
    intercept = y.mean(0)
    y = y - intercept
    if x.shape[0] < x.shape[1]:
        weights = x.T @ torch.linalg.solve(x @ x.T + ridge * torch.eye(len(x), device=x.device), y)
    else:
        weights = torch.linalg.solve(x.T @ x + ridge * torch.eye(x.shape[1], device=x.device), x.T @ y)
    def predict(value):
        return (((value.double() - mean) / scale) @ weights + intercept).to(value)
    return predict


def calibrated_target_regions(dg, positions, *, cell_size=100.0, minimum_visits=10):
    """Independent occupancy-normalized peak cells, with silence/support exposed.

    A peak cell is a bounded physical evaluation destination, not a claim that
    a DG unit is a single place field. Shared peaks and missing units are kept.
    Only explicitly selected calibration observations may be passed here.
    """
    dg, positions = np.asarray(dg), np.asarray(positions)
    if dg.ndim != 2 or positions.ndim != 2 or positions.shape != (len(dg), 2):
        raise ValueError("Calibration requires aligned DG and xy position rows")
    if cell_size <= 0 or minimum_visits < 1 or not np.isfinite(dg).all() or not np.isfinite(positions).all() or (dg < 0).any():
        raise ValueError("Calibration values and sampling bounds must be finite and valid")
    cells, indices, counts = np.unique(np.floor(positions / cell_size).astype(np.int64), axis=0,
                                       return_inverse=True, return_counts=True)
    sums = np.zeros((len(cells), dg.shape[1]))
    np.add.at(sums, indices, dg)
    eligible = counts >= minimum_visits
    regions, units = {}, []
    for unit in range(dg.shape[1]):
        rates = np.divide(sums[:, unit], counts, out=np.zeros(len(cells)), where=eligible)
        if not len(rates) or rates.max() <= 0:
            units.append({"unit": unit, "status": "no_active_supported_cell"})
            continue
        peak = int(rates.argmax())
        x, y = cells[peak] * cell_size
        regions[str(unit)] = [float(x), float(x + cell_size), float(y), float(y + cell_size)]
        units.append({"unit": unit, "status": "available", "peak_rate": float(rates[peak]),
                      "peak_visits": int(counts[peak]), "active_cells": int((rates > 0).sum())})
    return {"protocol": "calibration-occupancy-normalized-peak-cell-v1", "regions": regions,
            "units": units, "calibration_observations": len(dg), "cell_size": cell_size,
            "minimum_visits": minimum_visits, "supported_cells": int(eligible.sum()),
            "scope": "physical destinations from independent calibration; overlapping and missing peaks retained"}


@torch.no_grad()
def evaluate_stream(memory, predictor, dg, bypass, actions, valid, done, episode,
                    train_episodes, test_episodes, horizons=(1, 2, 4, 8, 16, 32, 64),
                    source_stride=1, batch_size=128, strata=None):
    """Evaluate factual action prefixes with recursively predicted sensory input.

    Inputs are one stream [T,...]; action/done at t produced observation t+1.
    The final action has no outcome in the existing panel and is never scored.
    Optional strata are certified per-source boolean masks, not training inputs.
    """
    train_episodes, test_episodes = set(train_episodes), set(test_episodes)
    if not train_episodes or not test_episodes or train_episodes & test_episodes:
        raise ValueError("Train/test episode sets must be nonempty and disjoint")
    if source_stride < 1 or batch_size < 1:
        raise ValueError("Stride and batch_size must be positive")
    count = len(dg)
    if not all(len(x) == count for x in (bypass, actions, valid, done, episode)):
        raise ValueError("Panel arrays must align")
    if dg.ndim != 2 or dg.shape[1] != memory.n_dg or (dg < 0).any():
        raise ValueError("DG must contain nonnegative postthreshold activity")
    if not torch.isfinite(dg).all() or not torch.isfinite(bypass).all():
        raise ValueError("Sensory arrays must be finite")
    if ((actions < 0) | (actions >= memory.action_count)).any():
        raise ValueError("Forecast actions must be executed IDs, not reset sentinels")
    if actions.is_floating_point() or actions.dtype == torch.bool:
        raise ValueError("Executed action IDs require an integer dtype")
    device = dg.device
    scalar = dg.new_zeros(1, memory.n_dg, memory.expanded)
    state = dg.new_zeros(1, memory.state_size)
    scalars, states, silent_gaps = [], [], []
    gap = 0
    for t in range(count):
        reset = t == 0 or bool(done[t - 1]) or not bool(valid[t - 1]) or episode[t] != episode[t - 1]
        if reset:
            scalar.zero_(); state.zero_(); gap = 0
        previous = memory.action_count if reset else int(actions[t - 1])
        scalar = advance_scalar_ca3(scalar, dg[t:t + 1], memory.repeat)
        state = memory.advance(state, dg[t:t + 1], torch.tensor([previous], device=device))
        scalars.append(scalar.clone()); states.append(state.clone())
        gap = 0 if bool(dg[t].gt(0).any()) else gap + 1
        silent_gaps.append(gap)
    scalars, states = torch.cat(scalars), torch.cat(states)
    train = valid_starts(valid, done, episode, 1, train_episodes)
    if len(train) < 2:
        raise ValueError("No sufficient valid training support for heldout baselines")
    features = torch.cat((scalars.flatten(1), bypass), dim=-1)
    fitted = fit_state_only(features[train], torch.cat((dg[train + 1], bypass[train + 1]), -1))
    frequency = dg[train + 1].mean(0)
    support = torch.bincount(actions[train].long(), minlength=memory.action_count).cpu().tolist()
    supported = [action for action, count in enumerate(support) if count]
    relabel = torch.arange(memory.action_count, device=device)
    if len(supported) > 1:
        relabel[supported] = torch.tensor(supported[1:] + supported[:1], device=device)
    rows = []
    supplied_strata = {"repeated_landmark": repeated_landmark_events(dg.cpu().numpy(), done, episode, valid),
                       **(strata or {})}
    if any(len(mask) != count for mask in supplied_strata.values()):
        raise ValueError("Strata must align with source observations")
    for horizon in sorted(set(horizons)):
        test = valid_starts(valid, done, episode, horizon, test_episodes)[::source_stride]
        training_words = {
            tuple(actions[t:t + horizon].cpu().tolist())
            for t in valid_starts(valid, done, episode, horizon, train_episodes)
        }
        if not len(test):
            models = ["zero", "persistence", "training_frequency", "fitted_state_only"]
            if predictor is not None:
                models.append("trained_model")
                if len(supported) > 1:
                    models.append("candidate_action_relabel_control")
            empty = np.empty((0, memory.n_dg))
            for name in models:
                for stratum in ("all", "DG_silent_gap_within_trace", "long_DG_silent_gap", "absent_from_calibration_action_words", *supplied_strata):
                    rows.append(dict(horizon=horizon, model=name, stratum=stratum,
                        status="no_valid_test_windows", bypass_mse=None,
                        nonfinite_bypass_prediction_rows=0, **sensory_metrics(empty, empty)))
            continue
        predictions, relabeled_predictions, baseline = [], [], []
        for offset in range(0, len(test), batch_size):
            index = test[offset:offset + batch_size]
            word = torch.stack([actions[t:t + horizon] for t in index])
            if predictor is not None:
                imagined = predictor.imagine(memory, scalars[index], states[index], bypass[index], word)
                predictions.append(torch.cat((imagined[0][:, -1], imagined[1][:, -1]), -1))
                if len(supported) > 1:
                    changed = predictor.imagine(memory, scalars[index], states[index], bypass[index], relabel[word.long()])
                    relabeled_predictions.append(torch.cat((changed[0][:, -1], changed[1][:, -1]), -1))
            scalar_state, bypass_state = scalars[index], bypass[index]
            for _ in range(horizon):
                prediction = fitted(torch.cat((scalar_state.flatten(1), bypass_state), -1))
                bypass_state = prediction[:, memory.n_dg:]
                scalar_state = advance_scalar_ca3(scalar_state, prediction[:, :memory.n_dg].clamp_min(0), memory.repeat)
            baseline.append(prediction)
        target = dg[test + horizon].cpu().numpy()
        target_bypass = bypass[test + horizon].cpu().numpy()
        alternatives = {
            "zero": (np.zeros_like(target), None),
            "persistence": (dg[test].cpu().numpy(), bypass[test].cpu().numpy()),
            "training_frequency": (frequency.expand(len(test), -1).cpu().numpy(), None),
            "fitted_state_only": (torch.cat(baseline)[:, :memory.n_dg].cpu().numpy(),
                                  torch.cat(baseline)[:, memory.n_dg:].cpu().numpy()),
        }
        if predictor is not None:
            predicted = torch.cat(predictions).cpu().numpy()
            alternatives["trained_model"] = (predicted[:, :memory.n_dg], predicted[:, memory.n_dg:])
            if relabeled_predictions:
                altered = torch.cat(relabeled_predictions).cpu().numpy()
                alternatives["candidate_action_relabel_control"] = (altered[:, :memory.n_dg], altered[:, memory.n_dg:])
        masks = {"all": np.ones(len(test), dtype=bool),
                 "DG_silent_gap_within_trace": ((np.asarray(silent_gaps)[test] >= memory.repeat)
                                                & (np.asarray(silent_gaps)[test] < memory.expanded)),
                 "long_DG_silent_gap": np.asarray(silent_gaps)[test] >= memory.expanded,
                 "absent_from_calibration_action_words": np.asarray([
                     tuple(actions[t:t + horizon].cpu().tolist()) not in training_words for t in test
                 ]),
                 **{name: np.asarray(mask, dtype=bool)[test] for name, mask in supplied_strata.items()}}
        for name, (pred_dg, pred_bypass) in alternatives.items():
            for stratum, selected in masks.items():
                row = dict(horizon=horizon, model=name, stratum=stratum,
                           **sensory_metrics(pred_dg[selected], target[selected]))
                bypass_metrics = (sensory_metrics(pred_bypass[selected], target_bypass[selected])
                                  if pred_bypass is not None else None)
                row["bypass_mse"] = bypass_metrics["mse"] if bypass_metrics else None
                row["nonfinite_bypass_prediction_rows"] = (bypass_metrics["nonfinite_prediction_rows"]
                                                           if bypass_metrics else 0)
                rows.append(row)
    return {"metrics": rows, "horizons": sorted(set(horizons)), "source_stride": source_stride,
            "train_pairs": len(train), "training_action_support": support,
            "episode_split": {"train": sorted(train_episodes), "test": sorted(test_episodes)},
            "missing_certified_strata": sorted({"free_space", "wall_contact", "repeated_landmark", "loop_route_merge"} - set(supplied_strata)),
            "scope": "factual common-panel prediction; no executed alternate-command evidence",
            "action_word_scope": "absence from calibration panel is not absence from prior online training",
            "silent_gap_scope": {"DG_silent_gap_within_trace": [memory.repeat, memory.expanded - 1],
                                 "long_DG_silent_gap": f"at least {memory.expanded} decisions; landmark trace expired"},
            "action_control": {"permutation": relabel.cpu().tolist(), "supported_actions": supported,
                               "scope": "wrong candidate action words scored against factual outcomes; not alternate-action labels"},
            "state_only_baseline": "train-only affine ridge 0.001 with recursive DG and bypass, not parameter matched"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-episodes", type=int, nargs="+", required=True)
    parser.add_argument("--test-episodes", type=int, nargs="+", required=True)
    parser.add_argument("--horizons", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    parser.add_argument("--source-stride", type=int, default=1)
    parser.add_argument("--calibrate-target-regions", type=Path,
                        help="Write physical peak-cell targets from training episodes only")
    parser.add_argument("--strata", type=Path,
                        help="Panel-hash-bound evaluation-only physical-context masks")
    parser.add_argument("--export-encoded-panel", type=Path,
                        help="Write pose-free factual features for separately accounted offline fits")
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Model/environment loading must run in a Slurm compute job")
    from .place_fields import load_policy_env
    from .submit_place_field_sweep import workspace_path
    from sample_factory.algo.utils.rl_utils import prepare_and_normalize_obs
    from hpc_runs.intrmotiv_study import load_study
    study = load_study(args.study)
    run_name = args.run_dir.name.removeprefix("00_")
    expected = {run.name: run for run in study.expand_runs()}
    if run_name not in expected:
        raise ValueError("Run directory does not identify a declared StudySpec cell")
    output = workspace_path(args.output, "Prediction audit")
    if output.exists():
        raise FileExistsError(output)
    with np.load(args.panel, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    panel_sha256 = file_sha256(args.panel)
    strata_metadata = None
    if args.strata:
        from .physical_prediction_strata import load_strata
        masks, strata_metadata = load_strata(args.strata, panel_sha256, data["dones"].shape)
        if any(key in data for key in masks):
            raise ValueError("Physical strata must not silently overwrite embedded panel labels")
        data.update(masks)
    cfg, env, _, actor, checkpoint, device = load_policy_env(args.run_dir, 1, False, 0, args.checkpoint)
    try:
        if getattr(cfg, "study_id", None) != study.study_id:
            raise ValueError("Checkpoint configuration and StudySpec identities differ")
        actor.eval()
        frozen_state = {key: value.detach().clone() for key, value in actor.state_dict().items()}
        keys = [key for key in data if key.startswith("obs_")]
        pose_exclusion = None
        if "obs_pos" in data or "obs_rot" in data:
            initial_obs = {key[4:]: torch.as_tensor(data[key][0], device=device) for key in keys}
            altered = {key: value.clone() for key, value in initial_obs.items()}
            for key in ("pos", "rot"):
                if key in altered:
                    altered[key] = altered[key] + 12345
            with torch.no_grad():
                original_head = actor.forward_head(prepare_and_normalize_obs(actor, initial_obs))
                altered_head = actor.forward_head(prepare_and_normalize_obs(actor, altered))
            if not torch.equal(original_head, altered_head):
                raise RuntimeError("Privileged evaluation pose affected policy sensory features")
            pose_exclusion = True
        with torch.no_grad():
            encoded = torch.stack([actor.forward_head(prepare_and_normalize_obs(actor, {
                key[4:]: torch.as_tensor(data[key][t], device=device) for key in keys
            })).detach() for t in range(len(data["dones"]))])
        core = actor.core
        memory = getattr(core, "action_memory", None)
        if memory is None:
            memory_cfg = copy.copy(cfg); memory_cfg.ca3_action_memory = "scalar"
            memory = FiniteActionMemory(memory_cfg).to(device)
        predictor = getattr(core, "action_memory_prediction", None)
        reports = []
        calibration_dg, calibration_xy = [], []
        for stream in range(encoded.shape[1]):
            done = np.asarray(data["dones"][:, stream], dtype=bool)
            episode = np.r_[0, np.cumsum(done[:-1])]
            head = encoded[:, stream]
            if args.calibrate_target_regions is not None:
                if "obs_pos" not in data:
                    raise ValueError("Independent physical calibration requires recorded evaluation pose")
                selected = np.isin(episode, args.train_episodes)
                calibration_dg.append(head[selected, :memory.n_dg].cpu().numpy())
                calibration_xy.append(data["obs_pos"][selected, stream, :2])
            strata = {key.removeprefix("stratum_"): value[:, stream]
                      for key, value in data.items() if key.startswith("stratum_")}
            reports.append(evaluate_stream(
                memory, predictor, head[:, :memory.n_dg], head[:, memory.n_dg:memory.n_dg + core.bypass_size],
                torch.as_tensor(data["actions"][:, stream], device=device).reshape(-1),
                np.ones(len(done), dtype=bool), done, episode,
                args.train_episodes, args.test_episodes, args.horizons, args.source_stride, strata=strata))
        result = {**study.provenance(), "analysis_schema": "intrmotiv/action-prediction-audit/v1",
                  "run_name": run_name, "checkpoint": str(checkpoint),
                  "checkpoint_sha256": file_sha256(checkpoint), "panel": str(args.panel),
                  "panel_sha256": panel_sha256, "streams": reports,
                  "physical_strata": strata_metadata,
                  "learned_transport": transport_diagnostics(memory),
                  "diagnostic_source_sha256": file_sha256(__file__),
                  "pose_perturbation_leaves_policy_features_exact": pose_exclusion,
                  "resources": {"model_parameters": sum(p.numel() for p in actor.parameters()),
                                "transport_parameters": sum(p.numel() for p in memory.parameters()),
                                "prediction_parameters": sum(p.numel() for p in predictor.parameters()) if predictor else 0,
                                "additional_state_floats_per_stream": memory.state_size,
                                "additional_worker_features": memory.feature_size},
                  "encoded_sensory_sha256": hashlib.sha256(encoded[:, :, :memory.n_dg + core.bypass_size].cpu().numpy().tobytes()).hexdigest()}
        if any(not torch.equal(value, actor.state_dict()[key]) for key, value in frozen_state.items()):
            raise RuntimeError("Prediction evaluation changed the frozen model or graph")
        result["policy_and_graph_frozen"] = True
        if args.export_encoded_panel:
            destination = workspace_path(args.export_encoded_panel, "Encoded factual panel")
            config_keys = ("Hippo_n_feature", "Hippo_R", "Hippo_L", "dmlab_reduced_action_set",
                "dmlab_extended_action_set", "ca3_action_memory_tag_dim",
                "ca3_state_readout_active_coeff", "ca3_state_readout_zero_coeff",
                "ca3_action_memory_bypass_coeff", "learning_rate", "recurrence",
                "adam_eps", "adam_beta1", "adam_beta2")
            metadata = {key: result[key] for key in ("panel_sha256", "checkpoint_sha256",
                "encoded_sensory_sha256", "pose_perturbation_leaves_policy_features_exact",
                "policy_and_graph_frozen")}
            metadata.update(schema="intrmotiv/encoded-sensory-panel/v1", bypass_size=core.bypass_size,
                            config={key: getattr(cfg, key) for key in config_keys})
            metadata["config"]["dmlab_navigation_action_set"] = getattr(cfg, "dmlab_navigation_action_set", False)
            result["encoded_panel_sha256"] = export_encoded_panel(destination,
                encoded[:, :, :memory.n_dg + core.bypass_size].cpu().numpy(),
                data["actions"], np.asarray(data["dones"], dtype=bool), metadata)
            result["encoded_panel"] = str(destination)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        if args.calibrate_target_regions is not None:
            destination = workspace_path(args.calibrate_target_regions, "Calibrated target regions")
            regions = calibrated_target_regions(np.concatenate(calibration_dg), np.concatenate(calibration_xy))
            regions.update(calibration_panel_sha256=result["panel_sha256"],
                           calibration_panel=str(args.panel), calibration_episodes=args.train_episodes,
                           source_checkpoint_sha256=result["checkpoint_sha256"], **study.provenance())
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("x") as handle:
                handle.write(json.dumps(regions, indent=2, allow_nan=False) + "\n")
    finally:
        env.close()


if __name__ == "__main__":
    main()
