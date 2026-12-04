"""Bound native lifetimes inside one ordinary manifest-driven evaluation job.

Each child delegates to target_control_interventions. Collection uses at most
sixteen fresh engines per child; execution uses four starts and at most sixteen
engines. The parent never creates a DMLab environment. Completed child outputs
are retained on failure, and rerunning an existing parent directory is refused.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from .matched_prefix_panels import merge_discovery_panels, seal_panel, slice_panel, validate_panel
from .target_control_interventions import load_manifest_row, workspace_path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def merge_trials(panel, shards):
    """Require every planned cross-score; retain fixed-denominator censor bounds."""
    expected = {(r["source"], r["repeat"], command, target)
                for r in panel["starts"] for command in r["targets"] for target in r["targets"]}
    frames, reports = zip(*shards)
    trials = pd.concat(frames, ignore_index=True)
    keys = [tuple(map(int, row)) for row in trials[["source", "repeat", "command", "target"]].to_numpy()]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("Child trials duplicate or omit declared source/repeat/command/target rows")
    if not all(report["policy_frozen"] and report["graph_frozen"] and report["exact_start_verified"]
               and report["prefix_panel_sha256"] == panel["sha256"] for report in reports):
        raise ValueError("A child lacks matching prefix/frozen/exact-start certification")
    detector, physical, bounds, action_distances = [], [], [], []
    for (source, repeat, target), group in trials.groupby(["source", "repeat", "target"]):
        if group.prefix_seed.nunique() != 1 or group.prefix_actions_sha256.nunique() != 1:
            raise ValueError("Command branches do not share the declared factual prefix")
        own = group[group.command == target]
        alternate = group[group.command != target]
        if len(own) != 1 or alternate.empty:
            raise ValueError("Missing requested or alternative command")
        if not group.censored.any():
            detector.append(float(own.hit.iloc[0]) - float(alternate.hit.mean()))
        if not group.target_region_available.all():
            raise ValueError("Common calibrated target unexpectedly unavailable")
        if group.target_region_start_inside.nunique() != 1:
            raise ValueError("Physical start satisfaction differs across matched commands")
        if bool(group.target_region_start_inside.iloc[0]):
            continue
        if not group.physical_censored.any():
            physical.append(float(own.target_region_entry.iloc[0]) - float(alternate.target_region_entry.mean()))
        low = group.target_region_entry.astype(float)
        high = np.maximum(low, group.physical_censored.astype(float))
        mask = group.command == target
        bounds.append((float(low[mask].iloc[0] - high[~mask].mean()),
                       float(high[mask].iloc[0] - low[~mask].mean())))
    for _, group in trials.groupby(["source", "repeat"]):
        commands = group.drop_duplicates("command")
        probabilities = [np.asarray(json.loads(value)) for value in commands.initial_action_probabilities]
        action_distances.extend(float(np.abs(a - b).sum() / 2)
                                for i, a in enumerate(probabilities) for b in probabilities[i + 1:])
    mean = lambda values: float(np.mean(values)) if values else None
    result = dict(protocol="landmark-matched-commands-v1", process_sharded=True,
        prefix_panel_sha256=panel["sha256"], exact_start_verified=True, policy_frozen=True, graph_frozen=True,
        sources_evaluated=len({r["source"] for r in panel["starts"]}), starts_evaluated=len(panel["starts"]),
        missing=panel.get("missing", []), rows=len(trials), requested_cross_scores=len(expected),
        decisions=sum(r["decisions"] for r in reports), common_discovery_decisions=panel["discovery_decisions"],
        paired_detector_hit_lift=mean(detector), paired_arrival_lift=mean(detector),
        paired_physical_entry_lift=mean(physical), paired_comparisons=len(detector),
        paired_physical_comparisons=len(physical), physical_fixed_denominator_comparisons=len(bounds),
        physical_entry_lift_identification_bounds=(np.asarray(bounds).mean(0).tolist() if bounds else None),
        mean_initial_action_total_variation=mean(action_distances),
        censored_rows=int(trials.censored.sum()), physical_censored_rows=int(trials.physical_censored.sum()),
        command_panel_source="common_calibrated_targets",
        physical_target_scope="independent calibrated regions; fixed horizon; initially satisfied targets excluded from entry")
    return trials, result


def run_child(item):
    log = Path(item["log"])
    log.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    with log.open("x") as stream:
        result = subprocess.run(item["command"], stdout=stream, stderr=subprocess.STDOUT, env=env)
    return dict(index=item["index"], returncode=result.returncode, log=str(log), output=item["output"])


def execute_plan(plan, output, workers):
    completed = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_child, row) for row in plan]
        for future in as_completed(futures):
            completed.append(future.result())
            temporary = output / "children.tmp"
            temporary.write_text(json.dumps(sorted(completed, key=lambda x:x["index"]), indent=2) + "\n")
            temporary.replace(output / "children.json")
    if any(row["returncode"] != 0 for row in completed):
        raise RuntimeError("A native child failed; retained evidence requires an explicit audit before any retry")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--row-index", type=int, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--target-regions", type=Path, required=True)
    parser.add_argument("--decision-cap", type=int, required=True)
    parser.add_argument("--attempts-per-pair", type=int, default=5)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--record-sensory-branches", action="store_true")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prefix-panel", type=Path)
    modes.add_argument("--collect-prefixes", action="store_true")
    parser.add_argument("--discovery-seed-start", type=int, default=31000)
    parser.add_argument("--discovery-seeds", type=int, default=480)
    parser.add_argument("--workers", type=int, default=1)
    return parser.parse_args()


def main():
    args = parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Native evaluation must run in a compute allocation")
    if not 1 <= args.workers <= 4 or args.decision_cap < 1:
        raise ValueError("Require one to four child processes and a positive decision cap")
    row = load_manifest_row(args.manifest, args.row_index)
    provenance = json.loads(args.manifest.with_name("study_manifest.json").read_text())
    protocol = provenance["intervention"]
    if protocol.get("evaluation") != "landmark-matched-commands-v1" or not protocol.get("common_target_panel"):
        raise ValueError("Bounded process evaluation requires a declared common command panel")
    regions_path = workspace_path(args.target_regions, "Independent target regions", must_exist=True)
    calibration = json.loads(regions_path.read_text())
    if not calibration.get("calibration_panel_sha256"):
        raise ValueError("Calibration provenance is required")
    cfg_path = Path(row["run_dir"]) / "config.json"
    if not cfg_path.exists():
        cfg_path = Path(row["run_dir"]) / "cfg.json"
    cfg = json.loads(cfg_path.read_text())
    from sf_working_directories.IntrMotiv.dmlab.ca3_action_memory import discrete_action_count
    from sample_factory.utils.attr_dict import AttrDict
    n_nodes, n_actions = int(cfg["Hippo_n_feature"]), discrete_action_count(AttrDict(cfg))
    output = workspace_path(args.out_dir, "Process evaluation output") / row["label_suffix"]
    output.mkdir(parents=True, exist_ok=False)
    common = [sys.executable, "-m", "sf_working_directories.IntrMotiv.evaluation.target_control_interventions",
              "--manifest", str(args.manifest), "--row-index", str(args.row_index),
              "--target-regions", str(regions_path), "--decision-cap", str(args.decision_cap),
              "--attempts-per-pair", str(args.attempts_per_pair)]
    if args.deterministic:
        common.append("--deterministic")
    if args.record_sensory_branches:
        common.append("--record-sensory-branches")
    plan = []
    panel = None
    if args.collect_prefixes:
        if args.record_sensory_branches or args.discovery_seeds < 1:
            raise ValueError("Discovery requires positive seed count and no command branch observer")
        if args.discovery_seeds * protocol["prefix_cap"] > args.decision_cap // 4:
            raise ValueError("Shared discovery exceeds the declared quarter-budget reserve")
        for start in range(0, args.discovery_seeds, 16):
            count = min(16, args.discovery_seeds - start)
            extra = ["--collect-prefixes", "--discovery-seed-start", str(args.discovery_seed_start + start),
                     "--discovery-attempts", str(count)]
            plan.append(dict(extra=extra))
    else:
        panel_path = workspace_path(args.prefix_panel, "Common prefix panel", must_exist=True)
        panel = json.loads(panel_path.read_text())
        validate_panel(panel, n_nodes=n_nodes, n_actions=n_actions, regions=calibration["regions"])
        if panel.get("calibration_panel_sha256") != calibration["calibration_panel_sha256"]:
            raise ValueError("Prefix panel and calibrated destinations have different provenance")
        if panel["regions"] != calibration["regions"]:
            raise ValueError("Calibrated destination bounds changed")
        bound = panel["discovery_decisions"] + sum(
            (len(r["targets"]) + 1) * len(r["prefix"]) + len(r["targets"]) * protocol["physical_horizon"]
            for r in panel["starts"])
        if not panel["starts"] or bound > args.decision_cap:
            raise ValueError("No common starts or declared per-model decision budget exceeded")
        for start in range(0, len(panel["starts"]), 4):
            sliced = slice_panel(panel, start, min(4, len(panel["starts"]) - start))
            path = output / f"prefix_slice_{len(plan):03d}.json"
            path.write_text(json.dumps(sliced, indent=2) + "\n")
            plan.append(dict(extra=["--prefix-panel", str(path)]))
    for index, item in enumerate(plan):
        child_root = output / "shards" / f"{index:03d}"
        item.update(index=index, output=str(child_root / row["label_suffix"]),
                    log=str(output / "child_logs" / f"{index:03d}.log"),
                    command=common + ["--out-dir", str(child_root)] + item.pop("extra"))
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    (output / "process_plan.json").write_text(json.dumps(dict(
        provenance=provenance, manifest_row=row, runtime_commit=source, workers=args.workers,
        checkpoint_sha256=sha256(row["checkpoint"]), target_regions_sha256=sha256(regions_path),
        commands=plan), indent=2) + "\n")
    execute_plan(plan, output, args.workers)
    reports = [json.loads((Path(item["output"]) / "intervention_summary.json").read_text()) for item in plan]
    if args.collect_prefixes:
        panel = merge_discovery_panels([r["prefix_panel"] for r in reports],
            seed_start=args.discovery_seed_start, seed_count=args.discovery_seeds,
            repeats=protocol["repeats"], targets_per_source=protocol["targets_per_source"],
            regions=calibration["regions"], n_nodes=n_nodes, n_actions=n_actions, prefix_cap=protocol["prefix_cap"])
        panel = seal_panel(dict(panel, calibration_panel_sha256=calibration["calibration_panel_sha256"],
                                source_checkpoint_sha256=sha256(row["checkpoint"]), runtime_commit=source))
        (output / "common_prefix_panel.json").write_text(json.dumps(panel, indent=2) + "\n")
        result = dict(protocol="matched-prefix-discovery-v1", starts=len(panel["starts"]),
                      source_coverage=len({r["source"] for r in panel["starts"]}), missing=panel["missing"],
                      prefix_panel_sha256=panel["sha256"], decisions=panel["discovery_decisions"],
                      policy_frozen=True, graph_frozen=True, runtime_commit=source)
    else:
        trials, result = merge_trials(panel, [(pd.read_csv(Path(item["output"]) / "intervention_trials.csv"), report)
                                              for item, report in zip(plan, reports)])
        trials.to_csv(output / "intervention_trials.csv", index=False)
        if args.record_sensory_branches:
            branch_rows, branches = [], 0
            for item in plan:
                directory = Path(item["output"]) / "sensory_branches"
                report = json.loads((directory / "summary.json").read_text())
                branches += report["branches"]
                for entry in report["metrics"]:
                    entry = dict(entry, process_shard=item["index"])
                    if "artifact" in entry:
                        entry["artifact"] = str((directory / entry["artifact"]).relative_to(output))
                    branch_rows.append(entry)
            expected_branches = sum(len(r["targets"]) for r in panel["starts"])
            if branches != expected_branches:
                raise ValueError("Executed sensory branch count differs from the declared common command panel")
            (output / "sensory_branch_summary.json").write_text(json.dumps(dict(
                schema="intrmotiv/executed-branch-prediction/v1", branches=branches,
                prefix_panel_sha256=panel["sha256"], metrics=branch_rows), indent=2, allow_nan=False) + "\n")
    result.update({k:v for k,v in provenance.items() if k in ("schema","workflow_version","study_id","study_sha256")})
    result.update(condition=row["condition"], seed=int(row["seed"]), checkpoint=row["checkpoint"],
                  checkpoint_frames=int(row["checkpoint_frames"]), manifest_row=args.row_index,
                  runtime_commit=source, physical_calibration=calibration)
    (output / "intervention_summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k:v for k,v in result.items() if k != "physical_calibration"}, indent=2))


if __name__ == "__main__":
    main()
