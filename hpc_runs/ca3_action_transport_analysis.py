"""StudySpec-driven sensory-result aggregation with complete seed denominators.

This adapter consumes the runtime's prediction reports and delegates condition
summaries and paired contrasts to intrmotiv_study. It never schedules training,
selects checkpoints by performance, or treats forecast rows as replicates.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from hpc_runs.intrmotiv_study import load_study
from hpc_runs.intrmotiv_study.analysis import linear_contrasts, summarize_records
from hpc_runs.intrmotiv_study.cli import _write_csv


METRICS = dict(mse="coordinates", active_mse="active_coordinates", zero_mse="zero_coordinates",
               active_event_mse="active_events", bypass_mse="rows")
COUNTS = ("rows", "coordinates", "active_coordinates", "active_events", "nonfinite_prediction_rows")
AUXILIARY_MODELS = {"trained_model", "candidate_action_relabel_control"}


def paired_bootstrap_intervals(detailed, summaries, group_fields, expected_replicates):
    """Attach pointwise intervals to complete paired learning-seed contrasts."""
    values = defaultdict(list)
    identity = [*group_fields, "contrast", "metric"]
    for row in detailed:
        values[tuple(row[field] for field in identity)].append(row["value"])
    for row in summaries:
        row["status"] = "complete" if row["n_missing"] == 0 else "undefined_incomplete_or_inapplicable"
        row["ci95_low"] = row["ci95_high"] = math.nan
        if row["n"] == expected_replicates and row["n"] > 1:
            samples = np.asarray(values[tuple(row[field] for field in identity)])
            indices = np.random.default_rng(20261113).integers(0, len(samples), size=(10000, len(samples)))
            low, high = np.quantile(samples[indices].mean(1), [.025, .975])
            row.update(ci95_low=float(low), ci95_high=float(high))


def finite_json(value):
    if isinstance(value, dict):
        return {key:finite_json(item) for key,item in value.items()}
    if isinstance(value, (tuple,list)):
        return [finite_json(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def combine_stream_metrics(rows):
    if any(any(int(row[key]) < 0 for key in COUNTS)
           or row["active_coordinates"] > row["coordinates"]
           or row["active_events"] > row["rows"]
           or row["nonfinite_prediction_rows"] > row["rows"] for row in rows):
        raise ValueError("Invalid sensory-metric denominators")
    result = {key:sum(int(row[key]) for row in rows) for key in COUNTS}
    result["zero_coordinates"] = result["coordinates"] - result["active_coordinates"]
    for metric, denominator in METRICS.items():
        counts = [(row["coordinates"]-row["active_coordinates"] if denominator=="zero_coordinates"
                   else int(row[denominator])) for row in rows]
        total = sum(counts)
        values = [row[metric] for row,count in zip(rows,counts) if count]
        if not total or any(value is None or not math.isfinite(float(value)) for value in values):
            result[metric] = math.nan
        else:
            result[metric] = sum(float(row[metric])*count for row,count in zip(rows,counts) if count)/total
    return result


def aggregate_reports(study, reports, *, data_regime="common"):
    if data_regime not in {"common", "own_policy"}:
        raise ValueError("Explicit common or own-policy evaluation regime required")
    expected = {run.name:run for run in study.expand_runs()}
    names = [report["run_name"] for report in reports]
    if len(names) != len(set(names)) or set(names) != set(expected):
        raise ValueError("Prediction reports must cover every declared run exactly once")
    for report in reports:
        if (report["study_sha256"] != study.fingerprint or not report["policy_and_graph_frozen"]
                or not report["pose_perturbation_leaves_policy_features_exact"]):
            raise ValueError("Prediction provenance, model freezing or pose exclusion failed")
    if data_regime=="common" and (len({r["panel_sha256"] for r in reports})!=1
                                  or len({r["encoded_sensory_sha256"] for r in reports})!=1):
        raise ValueError("Common-panel comparisons require identical factual data and encoded sensory features")
    keys=set()
    indexed={}
    stream_metadata={}
    resources=[]
    for report in reports:
        streams=[]
        run=expected[report["run_name"]]
        if not report["streams"]:
            raise ValueError("Every report requires factual stream support")
        for stream in report["streams"]:
            mapping={}
            for metric in stream["metrics"]:
                key=(metric["horizon"],metric["model"],metric["stratum"])
                if key in mapping:
                    raise ValueError("Duplicate stream/horizon/model/stratum metric")
                mapping[key]=metric;keys.add(key)
            required_models = ["zero"] + (["trained_model"] if run.context["memory_auxiliary_enabled"] else [])
            if any((horizon, model, "all") not in mapping for horizon in (1, 8) for model in required_models):
                raise ValueError("Missing declared primary or recursive prediction endpoint")
            streams.append(mapping)
        indexed[report["run_name"]]=streams
        stream_metadata[report["run_name"]]=report["streams"]
        resources.append(dict(run_name=run.name,seed=run.seed,condition=run.condition,
                              **run.factors,**report["resources"]))
    records=[]
    context_fields={"base","seed",*(key for run in expected.values() for key in run.factors),
                    *(key for contrast in study.analysis["contrasts"] for term in contrast["terms"] for key in term["where"])}
    for name,run in expected.items():
        streams=indexed[name]
        for horizon,model,stratum in sorted(keys):
            key=(horizon,model,stratum)
            applicable=model not in AUXILIARY_MODELS or bool(run.context["memory_auxiliary_enabled"])
            present=[stream[key] for stream in streams if key in stream]
            unsupported=(model=="candidate_action_relabel_control" and applicable and len(present)!=len(streams)
                         and all(key in stream or ("supported_actions" in meta.get("action_control",{})
                                                  and len(meta["action_control"]["supported_actions"])<2)
                                 for stream,meta in zip(streams,stream_metadata[name])))
            if applicable and len(present)!=len(streams) and not unsupported:
                raise ValueError(f"Missing declared predictive metric/support: {name} {key}")
            if applicable and not unsupported:
                combined=combine_stream_metrics(present)
                status="scored" if combined["rows"] else "no_forecast_support"
            else:
                # Factual denominators remain visible even when the baseline
                # intentionally has no trained predictive head.
                factual=[stream[(horizon,"zero",stratum)] for stream in streams]
                combined=combine_stream_metrics(factual)
                combined.update({metric:math.nan for metric in METRICS})
                combined["nonfinite_prediction_rows"]=0
                status="unsupported_action_control" if unsupported else "not_applicable_no_predictor"
            context={key:run.context[key] for key in context_fields}
            records.append({**context,"run_name":run.name,"condition":run.condition,"seed":run.seed,
                "horizon":horizon,"prediction_model":model,"stratum":stratum,"data_regime":data_regime,
                "availability":status,**combined})
    groups=["base","prediction_model","horizon","stratum"]
    condition=summarize_records(records,[*groups,"condition"],list(METRICS),require_complete=True)
    availability=defaultdict(Counter)
    for row in records:
        availability[tuple(row[field] for field in [*groups,"condition"])][row["availability"]]+=1
    for row in condition:
        row["availability_counts"]=dict(availability[tuple(row[field] for field in [*groups,"condition"])])
    paired, contrasts=linear_contrasts(records,list(METRICS),groups,["seed"],
                                      study.analysis["contrasts"],require_complete=True)
    paired_bootstrap_intervals(paired, contrasts, groups, len(study.seeds))
    return dict(records=records,condition_summary=condition,paired_contrasts=paired,
                contrast_summary=contrasts,resources=resources)


def validate_checkpoints(study,reports,manifest_rows):
    """Use canonical manifest identities and terminal targets, never performance."""
    target=study.telemetry["target_frames"][-1]
    expected={run.name:run for run in study.expand_runs()}
    selected={}
    for row in manifest_rows:
        if int(row["target_frames"])!=target:
            continue
        name=Path(row["run_dir"]).name.removeprefix("00_")
        if name not in expected or name in selected:
            raise ValueError("Unknown or duplicate terminal checkpoint manifest identity")
        run=expected[name]
        if row["condition"]!=run.condition or int(row["seed"])!=run.seed:
            raise ValueError("Checkpoint manifest factors disagree with StudySpec identity")
        selected[name]=row
    if set(selected)!=set(expected):
        raise ValueError("Terminal checkpoint manifest does not cover the complete study")
    for report in reports:
        row=selected[report["run_name"]]
        if Path(report["checkpoint"]).resolve()!=Path(row["checkpoint"]).resolve():
            raise ValueError("Prediction report did not use the declared terminal checkpoint")
    return selected


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study",type=Path,required=True)
    parser.add_argument("--input-dir",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--data-regime",choices=("common","own_policy"),required=True)
    parser.add_argument("--checkpoint-manifest",type=Path,required=True)
    args=parser.parse_args()
    study=load_study(args.study)
    paths=sorted(args.input_dir.rglob("*_prediction.json"))
    reports=[json.loads(path.read_text()) for path in paths]
    result=aggregate_reports(study,reports,data_regime=args.data_regime)
    with args.checkpoint_manifest.open() as stream:
        selected=validate_checkpoints(study,reports,list(csv.DictReader(stream,delimiter='\t')))
    args.output_dir.mkdir(parents=True,exist_ok=False)
    for name,rows in result.items():
        normalized=finite_json(rows)
        normalized=[{key:(json.dumps(value,sort_keys=True) if isinstance(value,(dict,list)) else value)
                     for key,value in row.items()} for row in normalized]
        _write_csv(args.output_dir/(name+".csv"),normalized)
    metadata=dict(**study.provenance(),data_regime=args.data_regime,complete_denominators=True,
        report_count=len(reports),replication_unit="matched learning seeds, conditional on shared DG and environment streams",
        uncertainty="paired-seed percentile bootstrap, 10000 resamples, fixed RNG 20261113; pointwise intervals",
        primary="rank2_vs_parallel; trained_model; horizon=1; stratum=all; active_mse; negative favors rank2",
        secondary="recursive horizon 8; remaining contrasts/strata are exploratory",
        checkpoint_manifest=str(args.checkpoint_manifest),
        checkpoint_manifest_sha256=hashlib.sha256(args.checkpoint_manifest.read_bytes()).hexdigest(),
        target_frames=study.telemetry["target_frames"][-1],
        actual_checkpoint_frame_range=[min(int(r["checkpoint_frames"]) for r in selected.values()),
                                       max(int(r["checkpoint_frames"]) for r in selected.values())],
        dataset_scope="identical common panel" if args.data_regime=="common" else "own-policy trajectories differ; not identical-data fits",
        files={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths})
    (args.output_dir/"analysis_manifest.json").write_text(json.dumps(metadata,indent=2)+'\n')
    (args.output_dir/"summary.json").write_text(json.dumps(finite_json(result["contrast_summary"]),indent=2,allow_nan=False)+'\n')
    print(json.dumps(metadata,indent=2))


if __name__=="__main__":
    main()
