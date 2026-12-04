"""Qualify fixed-DG action-memory learning from immutable training artifacts.

This reuses checkpoint discovery and tensor/source audits from transfer_audit.
It does not require the external-task-vector behavior of that separate study.
Prediction accuracy and executed control are evaluated separately.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from .discovery import discover_run_directories
from .spec import SpecError, load_study
from .transfer_audit import (
    WORKER, _changes, _checkpoint, _require, _selected_checkpoints, _sha256, _source,
)


def audit_model_state(model, label):
    """Reject nonfinite parameters while respecting explicit graph sentinels.

    The canonical graph initializes unused anchor scores and uncalibrated
    prediction thresholds to positive infinity. These are buffers, not learned
    tensors. Infinity is allowed only at their declared unavailable entries.
    """
    sentinels = {}
    prefix = "core.policy_graph."
    for key, value in model.items():
        finite = torch.isfinite(value)
        if bool(finite.all()):
            continue
        allowed = torch.zeros_like(value, dtype=torch.bool)
        if key == prefix + "anchor_last_score" and prefix + "anchor_valid" in model:
            allowed = ~model[prefix + "anchor_valid"].bool()
        elif key in {prefix + "prediction_absolute_threshold", prefix + "prediction_excess_threshold"}:
            ready = model.get(prefix + "calibration_ready")
            if ready is not None and not bool(ready):
                allowed = torch.ones_like(value, dtype=torch.bool)
        _require(bool((finite | (allowed & torch.isposinf(value))).all()),
                 f"nonfinite {label} state: {key}")
        sentinels[key] = int((~finite).sum())
    return sentinels


def audit_tensors(source, initial, terminal, mode):
    """Check frozen sensory state and updates to the declared learned modules."""
    _require(mode in {"off", "scalar", "parallel", "per_action", "shared"}, "unknown memory mode")
    before, after = initial["model"], terminal["model"]
    sentinels = {label: audit_model_state(model, label)
                 for label, model in (("initial", before), ("terminal", after))}
    _require(not initial["optimizer"]["state"], "initial optimizer is not fresh")
    # DG-only transfer copies projection/BN, while a fresh learner starts its
    # recruitment/version bookkeeping at zero. These counters do not change
    # the fixed legacy-batch sensory map. All remaining encoder tensors,
    # including the ImageNet trunk and every BN buffer, must match the source.
    reset_names = {"encoder.DG_projection." + suffix for suffix in (
        "recruitment_activation_counts", "recruitment_committed", "recruitment_count",
        "recruitment_row_counts", "statistics_generation", "weight_generation")}
    source_changes = _changes(source, before, ("encoder.",))
    _require(not (set(source_changes) - reset_names),
             f"source sensory encoder was not loaded exactly: {sorted(set(source_changes) - reset_names)}")
    for key in set(before) & reset_names:
        _require(not bool(before[key].ne(0).any()), f"source bookkeeping was not reset: {key}")
    _require(not _changes(before, after, ("encoder.",)), "frozen encoder or BatchNorm changed")
    worker = _changes(before, after, WORKER)
    _require(worker, "worker did not learn")
    _require(_changes(before, after, ("critic_linear.",)), "critic did not learn")
    predictor = [key for key in before if key.startswith("core.action_memory_prediction.")]
    transport = [key for key in before if key.startswith("core.action_memory.transport.")]
    _require(bool(predictor) == (mode != "off"), "prediction head differs from declared arm")
    _require(bool(transport) == (mode in {"per_action", "shared"}), "transport differs from declared arm")
    changed = {}
    for label, keys in (("predictor", predictor), ("transport", transport)):
        changed[label] = [key for key in keys if not torch.equal(before[key], after[key])]
        _require(len(changed[label]) == len(keys), f"some {label} parameters did not learn")
    return {"source_bookkeeping_reset_tensors": source_changes, "declared_graph_sentinels": sentinels, "encoder_and_bn_exact": True, "initial_optimizer_fresh": True,
            "worker_changed_tensors": worker, **{f"{name}_changed_tensors": keys for name, keys in changed.items()}}


def audit_events(run_dir, mode):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    events = EventAccumulator(str(run_dir / ".summary" / "0"), size_guidance={"scalars": 0}).Reload()
    prefix = "intrmotiv/ca3_action_memory/"
    names = [name for name in events.Tags()["scalars"] if name.startswith(prefix)]
    if mode == "off":
        _require(not names, "baseline unexpectedly logged action-memory supervision")
        return {"auxiliary_disabled": True}
    required = ("loss", "dg_loss", "active_loss", "zero_loss", "bypass_loss", "valid_targets",
                "active_fraction", "action_support_min", "action_shuffle_changed_fraction", "replay_max_error")
    summary = {}
    for suffix in required:
        name = prefix + suffix
        _require(name in names, f"missing required telemetry {name}")
        values = [event.value for event in events.Scalars(name)]
        _require(values and all(math.isfinite(value) for value in values), f"invalid telemetry {name}")
        summary[suffix] = {"count": len(values), "min": min(values), "max": max(values), "last": values[-1]}
    for suffix in ("valid_targets", "active_fraction", "action_support_min", "action_shuffle_changed_fraction"):
        _require(summary[suffix]["max"] > 0, f"no observed support for {suffix}")
    return {"auxiliary_telemetry": summary}


def audit(study, batch_root):
    result = {**study.provenance(), "protocol": "fixed-dg-action-memory-qualification-v1", "passed": False, "runs": []}
    directories = discover_run_directories(study, Path(batch_root))
    cache = {}
    for run in study.expand_runs():
        directory = directories[run.name]
        row = {"run_name": run.name, "run_dir": str(directory), "passed": False}
        try:
            config = json.loads((directory / "config.json").read_text())
            declared = dict(argument[2:].split("=", 1) for argument in run.args)
            for name in ("study_id", "study_condition", "ca3_action_memory", "seed", "ca3_action_memory_rank",
                         "ca3_action_memory_hidden_size", "train_for_env_steps"):
                _require(str(config.get(name)) == declared[name], f"saved configuration differs for {name}")
            _require(config["transfer_freeze_dg"] and not config["transfer_calibrate_frozen_dg"], "DG is not frozen")
            _require(config["save_initial_checkpoint"], "initial checkpoint was not requested")
            _require(config["dg_batchnorm_semantics"] == "legacy_batch" and not config["dg_orthogonal_recruitment"],
                     "this fixed-DG audit requires legacy-batch semantics and disabled recruitment")
            source, digest = _source(config, {**study.study_metadata, **run.metadata}, cache, require_goal_interface=False)
            first, last, frames = _selected_checkpoints(directory)
            initial, terminal = _checkpoint(first), _checkpoint(last)
            _require(initial["env_steps"] == initial["train_step"] == 0, "initial checkpoint is after learning")
            _require(terminal["env_steps"] == frames >= config["train_for_env_steps"], "training horizon is incomplete")
            _require(terminal["train_step"] > 0, "no learner update")
            row.update(audit_tensors(source, initial, terminal, config["ca3_action_memory"]))
            row.update(audit_events(directory, config["ca3_action_memory"]))
            row.update(passed=True, frames=frames, train_step=terminal["train_step"],
                       source_checkpoint_sha256=digest, initial_checkpoint=str(first), terminal_checkpoint=str(last),
                       initial_checkpoint_sha256=_sha256(first), terminal_checkpoint_sha256=_sha256(last))
        except (KeyError, OSError, RuntimeError, SpecError, ValueError) as error:
            row["error"] = str(error)
        result["runs"].append(row)
    result["passed"] = len(result["runs"]) == study.expected_runs and all(row["passed"] for row in result["runs"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("batch_root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report = audit(load_study(args.study), args.batch_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"passed": report["passed"], "runs": len(report["runs"]), "output": str(args.output)}))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
