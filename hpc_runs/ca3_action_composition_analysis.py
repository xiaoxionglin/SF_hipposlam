"""Complete-denominator analysis of separately recorded fixed-data fits.

This consumes the sealed offline protocol and fit receipts, not production
checkpoints. StudySpec identities provide conditions/seeds; only the declared
primary memory contrast is estimated. Missing/failed fits remain explicit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from hpc_runs.intrmotiv_study import load_study
from hpc_runs.intrmotiv_study.analysis import linear_contrasts, summarize_records
from hpc_runs.intrmotiv_study.cli import _write_csv
from hpc_runs.ca3_action_transport_analysis import (
    COUNTS, METRICS, combine_stream_metrics, finite_json, paired_bootstrap_intervals,
)


def protocol_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def aggregate_fits(study, protocol, receipts, reports):
    expected = {run.name:run for run in study.expand_runs() if run.factors['memory'] in {'PAR_LINEAR','TAG_R2'}}
    if protocol['study_sha256'] != study.fingerprint or len(expected) != 2*len(study.seeds):
        raise ValueError('Offline protocol must use the immutable primary study contrast')
    names = [row['reference_run'] for row in protocol['fits']]
    actual = [row['reference_run'] for row in receipts]
    if len(names)!=len(set(names)) or set(names)!=set(expected) or len(actual)!=len(set(actual)) or set(actual)!=set(expected):
        raise ValueError('Protocol and receipts must account for every offline fit once')
    indexed = {row['reference_run']:row for row in reports}
    if len(indexed)!=len(reports) or not set(indexed).issubset(expected):
        raise ValueError('Duplicate or undeclared offline result')
    status = {row['reference_run']:row['returncode'] for row in receipts}
    keys = None
    metrics = {}
    for name,report in indexed.items():
        if report['protocol_sha256']!=protocol_digest(protocol) or not report['evaluation_frozen']:
            raise ValueError('Offline report protocol or frozen evaluation mismatch')
        if status[name] or report['seed']!=expected[name].seed or report['memory']!=expected[name].factors['memory']:
            raise ValueError('Result conflicts with its fit receipt or study identity')
        if len(report['training']['epochs'])!=protocol['epochs'] or not report['predictor_changed']:
            raise ValueError('Incomplete fitting budget or unchanged predictor')
        if report['memory']=='TAG_R2' and not report['transport_changed']:
            raise ValueError('TAG_R2 transport did not learn')
        streams=[]
        for stream_index,stream in enumerate(report['streams']):
            if stream['horizons']!=protocol['horizons'] or stream['source_stride']!=protocol['source_stride']:
                raise ValueError('Offline evaluation budget differs from its protocol')
            if stream['episode_split']!={'train':protocol['train_episodes'],'test':protocol['test_episodes']}:
                raise ValueError('Offline fit/evaluation episode partitions differ')
            mapping={(row['horizon'],row['model'],row['stratum']):row for row in stream['metrics']}
            if len(mapping)!=len(stream['metrics']):
                raise ValueError('Duplicated offline metric')
            if keys is None:
                keys=set(mapping)
            if set(mapping)!=keys:
                raise ValueError('Offline metric rows must retain the complete support grid')
            for horizon in protocol['horizons']:
                count=protocol['streams'][stream_index]['composition_support'][str(horizon)]
                if (mapping[horizon,'trained_model','all']['rows']!=count['test_windows']
                        or mapping[horizon,'trained_model','absent_from_calibration_action_words']['rows']
                        !=count['genuinely_unseen_test_windows']):
                    raise ValueError('Unseen-composition support disagrees with the pre-fit audit')
            streams.append(mapping)
        if len(streams)!=len(protocol['streams']):
            raise ValueError('Missing offline sensory stream')
        metrics[name]={key:combine_stream_metrics([stream[key] for stream in streams]) for key in keys}
    if not keys:
        raise ValueError('No completed offline fit supplies an analysis grid; all fit receipts remain authoritative')
    records=[]
    for name,run in expected.items():
        if not status[name] and name not in indexed:
            raise ValueError('Successful fit receipt has no result')
        for horizon,model,stratum in sorted(keys):
            values=metrics[name][horizon,model,stratum] if name in metrics else {
                **{key:0 for key in COUNTS},'zero_coordinates':0,**{key:math.nan for key in METRICS}}
            records.append(dict(reference_run=name,condition=run.condition,seed=run.seed,memory=run.factors['memory'],
                horizon=horizon,prediction_model=model,stratum=stratum,
                status='complete' if name in metrics else 'failed_fit',**values))
    groups=['horizon','prediction_model','stratum']
    conditions=summarize_records(records,[*groups,'condition'],list(METRICS),require_complete=True)
    selected=[contrast for contrast in study.analysis['contrasts'] if contrast['name']=='rank2_vs_parallel']
    if len(selected)!=1:
        raise ValueError('Primary contrast is missing or duplicated')
    pairs,contrasts=linear_contrasts(records,list(METRICS),groups,['seed'],selected,require_complete=True)
    paired_bootstrap_intervals(pairs,contrasts,groups,len(study.seeds))
    return dict(records=records,condition_summary=conditions,paired_contrasts=pairs,contrast_summary=contrasts)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--fit-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    study=load_study(args.study)
    protocol=json.loads((args.fit_dir/'protocol.json').read_text())
    receipts=json.loads((args.fit_dir/'fit_receipts.json').read_text())
    paths=sorted(args.fit_dir.glob('*/result.json'))
    reports=[json.loads(path.read_text()) for path in paths]
    result=aggregate_fits(study,protocol,receipts,reports)
    args.output_dir.mkdir(parents=True,exist_ok=False)
    for name,rows in result.items():
        _write_csv(args.output_dir/(name+'.csv'),finite_json(rows))
    metadata=dict(**study.provenance(),analysis_schema='intrmotiv/fixed-data-composition-analysis/v1',
        protocol_sha256=protocol_digest(protocol),expected_fits=len(protocol['fits']),completed_fits=len(reports),
        additional_production_runs=0,replication_unit='optimizer seeds conditional on one fixed sensory dataset and DG',
        primary='rank2_vs_parallel; trained_model; horizon=8; absent_from_calibration_action_words; active_mse',
        interpretation='Here the action words are absent from all fitting episodes; no test observations enter optimization.',
        limitation='Fresh predictor fits do not establish production policy, reward or planning improvement.',
        files={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths})
    (args.output_dir/'analysis_manifest.json').write_text(json.dumps(metadata,indent=2)+'\n')
    (args.output_dir/'summary.json').write_text(json.dumps(finite_json(result['contrast_summary']),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
