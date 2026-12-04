"""Summarize exact-start control and executed sensory forecasts by learning seed.

This adapter consumes the canonical bounded-process evaluator's outputs. It
does not execute policies or turn unexecuted model branches into observations.
Physical entry, detector hits and predicted sensory error remain distinct.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from hpc_runs.intrmotiv_study import load_study
from hpc_runs.intrmotiv_study.analysis import linear_contrasts, summarize_records
from hpc_runs.intrmotiv_study.cli import _write_csv
from hpc_runs.ca3_action_transport_analysis import (
    METRICS, combine_stream_metrics, finite_json, paired_bootstrap_intervals, validate_checkpoints,
)

HORIZONS = (1, 2, 4, 8, 16, 32, 64)
CONTROL_METRICS = (
    "paired_detector_hit_lift", "paired_physical_entry_lift", "mean_initial_action_total_variation",
    "physical_entry_lift_lower_bound", "physical_entry_lift_upper_bound",
)


def branch_records(run, summary, expected_branches):
    """Keep every planned branch, including missing future factual outcomes."""
    if summary["branches"] != len(expected_branches):
        raise ValueError("Executed branch count differs from the declared command panel")
    branches = {key: {} for key in expected_branches}
    for row in summary["metrics"]:
        key = tuple(int(row[field]) for field in ("source", "repeat", "command"))
        if key not in branches:
            raise ValueError("Unknown executed command branch")
        mapping = branches[key]
        identity = (row.get("horizon"), row.get("model"))
        if identity in mapping:
            raise ValueError("Duplicate executed sensory outcome")
        mapping[identity] = row
    models = ["zero", "persistence"]
    if run.context["memory_auxiliary_enabled"]:
        models.extend(("trained_model", "wrong_action_control"))
    records = []
    for horizon in HORIZONS:
        for model in ("zero", "persistence", "trained_model", "wrong_action_control"):
            applicable = model in models
            observed = []
            unknown = 0
            for mapping in branches.values():
                # BASE has no predictive head; factual support is still known.
                row = mapping.get((horizon, model if applicable else "zero"))
                absent = mapping.get((horizon, None), mapping.get((None, None)))
                if row is not None:
                    if absent is not None or row["status"] != "scored" or row["rows"] != 1:
                        raise ValueError("Malformed factual sensory outcome")
                    observed.append(row)
                elif absent and absent["status"] in {"unobserved_horizon", "no_valid_outcome"}:
                    unknown += 1
                else:
                    raise ValueError("Missing declared executed sensory outcome")
            combined = combine_stream_metrics(observed)
            record = dict(run_name=run.name, condition=run.condition, seed=run.seed, **run.factors,
                base=run.base, horizon=horizon, prediction_model=model,
                expected_branches=len(branches), observed_branches=len(observed), unobserved_branches=unknown,
                applicability="scored" if applicable else "not_applicable_no_predictor", **combined)
            for metric in METRICS:
                record["observed_"+metric] = combined[metric] if applicable else math.nan
                # Censored future senses have no factual target. A conditional
                # observed-only error is reported separately, never silently
                # substituted for the complete-panel estimand.
                if unknown or not applicable:
                    record[metric] = math.nan
            records.append(record)
    return records


def aggregate_control(study, bundles, panel):
    expected = {(run.condition, run.seed): run for run in study.expand_runs()}
    observed = [(b["control"]["condition"], int(b["control"]["seed"])) for b in bundles]
    if len(set(observed)) != len(observed) or set(observed) != set(expected):
        raise ValueError("Control results must cover every declared run exactly once")
    hashes = {b["control"]["prefix_panel_sha256"] for b in bundles}
    if hashes != {panel["sha256"]}:
        raise ValueError("Control comparisons require one identical factual prefix panel")
    expected_trial_keys = {(start["source"], start["repeat"], command, target)
                           for start in panel["starts"] for command in start["targets"] for target in start["targets"]}
    controls, sensory = [], []
    for bundle in bundles:
        report, trials, branches = bundle["control"], bundle["trials"], bundle["branches"]
        run = expected[(report["condition"], int(report["seed"]))]
        if (report["study_sha256"] != study.fingerprint or not all(report[key] for key in
                ("exact_start_verified", "policy_frozen", "graph_frozen"))):
            raise ValueError("Control provenance or frozen exact-start certificate failed")
        if len(trials) != report["rows"] or report["rows"] != report["requested_cross_scores"]:
            raise ValueError("Incomplete control trial denominator")
        trial_keys = [tuple(int(row[field]) for field in ("source", "repeat", "command", "target")) for row in trials]
        if len(trial_keys) != len(set(trial_keys)) or set(trial_keys) != expected_trial_keys:
            raise ValueError("Duplicate or missing declared control trial")
        expected_branches = {key[:3] for key in trial_keys}
        if branches["prefix_panel_sha256"] != report["prefix_panel_sha256"]:
            raise ValueError("Executed sensory outcomes use a different prefix panel")
        bounds = report["physical_entry_lift_identification_bounds"] or [math.nan, math.nan]
        record = dict(run_name=run.name, condition=run.condition, seed=run.seed, **run.factors, base=run.base,
            **{key: report[key] if report[key] is not None else math.nan for key in CONTROL_METRICS[:3]},
            physical_entry_lift_lower_bound=bounds[0], physical_entry_lift_upper_bound=bounds[1],
            **{key:report[key] for key in ("sources_evaluated", "starts_evaluated", "rows", "requested_cross_scores",
                "paired_comparisons", "paired_physical_comparisons", "physical_fixed_denominator_comparisons",
                "censored_rows", "physical_censored_rows")},
            missing_source_or_repeat_entries=len(report["missing"]),
            initially_satisfied_target_comparisons=report["starts_evaluated"] * study.telemetry["intervention"]["targets_per_source"]
                - report["physical_fixed_denominator_comparisons"])
        controls.append(record)
        sensory.extend(branch_records(run, branches, expected_branches))
    output = dict(control_records=controls, executed_prediction_records=sensory)
    for label, records, metrics, groups in (
        ("control", controls, list(CONTROL_METRICS), ["base"]),
        ("executed_prediction", sensory, list(METRICS), ["base", "prediction_model", "horizon"]),
    ):
        output[label+"_condition_summary"] = summarize_records(records, [*groups, "condition"], metrics, require_complete=True)
        # A contrast of lower endpoints is not a lower bound on a contrast.
        # Report condition identification intervals directly; seed-paired
        # point contrasts here apply only to the named point estimands.
        contrast_metrics = metrics[:3] if label == "control" else metrics
        paired, contrasts = linear_contrasts(records, contrast_metrics, groups, ["seed"], study.analysis["contrasts"], require_complete=True)
        paired_bootstrap_intervals(paired, contrasts, groups, len(study.seeds))
        output[label+"_paired_contrasts"] = paired
        output[label+"_contrast_summary"] = contrasts
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-manifest", type=Path, required=True)
    parser.add_argument("--prefix-panel", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    study = load_study(args.study)
    bundles, files = [], []
    for path in sorted(args.input_dir.glob("*/intervention_summary.json")):
        branch_path = path.with_name("sensory_branch_summary.json")
        trial_path = path.with_name("intervention_trials.csv")
        with trial_path.open() as stream:
            trials = list(csv.DictReader(stream))
        bundles.append(dict(control=json.loads(path.read_text()), trials=trials,
                            branches=json.loads(branch_path.read_text())))
        files.extend((path, branch_path, trial_path))
    panel = json.loads(args.prefix_panel.read_text())
    result = aggregate_control(study, bundles, panel)
    identities = {(run.condition, run.seed): run.name for run in study.expand_runs()}
    reports = [dict(run_name=identities[(b["control"]["condition"],int(b["control"]["seed"]))],
                    checkpoint=b["control"]["checkpoint"]) for b in bundles]
    with args.checkpoint_manifest.open() as stream:
        validate_checkpoints(study, reports, list(csv.DictReader(stream, delimiter='\t')))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for name, rows in result.items():
        _write_csv(args.output_dir/(name+".csv"), finite_json(rows))
    metadata = dict(**study.provenance(), reports=len(bundles), complete_seed_denominators=True,
        prefix_panel_sha256=bundles[0]["control"]["prefix_panel_sha256"],
        physical_estimand="requested versus alternative fixed-horizon commands; initially satisfied targets excluded from entry",
        censoring="observed-only point estimates plus fixed-denominator identification bounds; unavailable future senses retained",
        prediction_scope="factual closed-loop action words at common physical starts, not model-planned control",
        uncertainty="paired learning-seed percentile bootstrap, 10000 resamples, fixed RNG 20261113; pointwise",
        prefix_panel_file=str(args.prefix_panel),
        prefix_panel_file_sha256=hashlib.sha256(args.prefix_panel.read_bytes()).hexdigest(),
        files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (args.output_dir/"analysis_manifest.json").write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(metadata,indent=2))


if __name__ == "__main__":
    main()
