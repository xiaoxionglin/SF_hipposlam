import copy
import math
from pathlib import Path

import pytest

from hpc_runs.ca3_action_transport_analysis import aggregate_reports, combine_stream_metrics, validate_checkpoints
from hpc_runs.intrmotiv_study import load_study


def metric(value,model='trained_model',horizon=1,rows=2):
    return dict(model=model,horizon=horizon,stratum='all',rows=rows,coordinates=rows*2,
        active_coordinates=rows,active_events=rows,nonfinite_prediction_rows=0,
        mse=value,active_mse=value,zero_mse=0,active_event_mse=value,bypass_mse=value)


def cohort():
    study=load_study(Path(__file__).with_name('studies')/'ca3_action_transport_80_20261113.study.json')
    reports=[]
    for run in study.expand_runs():
        value=1 if run.factors['memory']=='TAG_R2' else 2
        metrics=[metric(3,'zero',h) for h in (1,8)]
        if run.context['memory_auxiliary_enabled']:
            metrics.extend(metric(value,'trained_model',h) for h in (1,8))
        reports.append(dict(run_name=run.name,study_sha256=study.fingerprint,policy_and_graph_frozen=True,
            pose_perturbation_leaves_policy_features_exact=True,panel_sha256='panel',encoded_sensory_sha256='sensory',
            streams=[dict(metrics=metrics)],resources={}))
    return study,reports


def primary(result):
    return next(row for row in result['contrast_summary'] if row['contrast']=='rank2_vs_parallel'
                and row['metric']=='active_mse' and row['prediction_model']=='trained_model' and row['horizon']==1)


def test_common_cohort_and_declared_pairs_have_complete_seed_denominators():
    study,reports=cohort();result=aggregate_reports(study,reports)
    row=primary(result)
    assert row['mean']==row['ci95_low']==row['ci95_high']==-1
    assert row['n']==row['n_expected']==10 and row['n_missing']==0
    baseline=[r for r in result['records'] if r['memory']=='BASE' and r['prediction_model']=='trained_model']
    assert len(baseline)==20 and all(r['availability']=='not_applicable_no_predictor' for r in baseline)
    assert all(math.isnan(r['active_mse']) for r in baseline)


def test_diverged_seed_is_retained_and_suppresses_complete_contrast_mean():
    study,reports=cohort()
    report=next(r for r in reports if 'TAG_R2_S8'==r['run_name'].removeprefix('ACT80_'))
    row=next(r for r in report['streams'][0]['metrics'] if r['model']=='trained_model' and r['horizon']==1)
    row.update(active_mse=None,nonfinite_prediction_rows=1)
    result=aggregate_reports(study,reports);contrast=primary(result)
    assert contrast['n']==9 and contrast['n_expected']==10 and contrast['n_missing']==1
    assert math.isnan(contrast['mean']) and math.isnan(contrast['ci95_low'])
    assert any(r['nonfinite_prediction_rows']==1 for r in result['records'])


def test_rejects_missing_duplicate_or_unmatched_factual_reports():
    study,reports=cohort()
    for bad in (reports[:-1],reports+[reports[0]]):
        with pytest.raises(ValueError,match='every declared run exactly once'):
            aggregate_reports(study,bad)
    altered=copy.deepcopy(reports);altered[0]['encoded_sensory_sha256']='different'
    with pytest.raises(ValueError,match='identical factual data'):
        aggregate_reports(study,altered)
    aggregate_reports(study,altered,data_regime='own_policy')
    altered[0]['pose_perturbation_leaves_policy_features_exact']=False
    with pytest.raises(ValueError,match='pose exclusion'):
        aggregate_reports(study,altered,data_regime='own_policy')


def test_stream_weighting_uses_actual_support_and_never_averages_around_missing_value():
    a,b=metric(2,rows=1),metric(8,rows=3)
    assert combine_stream_metrics([a,b])['active_mse']==6.5
    b['active_mse']=None
    assert math.isnan(combine_stream_metrics([a,b])['active_mse'])
    assert combine_stream_metrics([a,b])['active_coordinates']==4


def test_terminal_manifest_binds_checkpoint_and_full_cohort():
    study,reports=cohort();rows=[]
    for run,report in zip(study.expand_runs(),reports):
        report['checkpoint']=f'/workspace/{run.name}/terminal.pth'
        rows.append(dict(condition=run.condition,seed=str(run.seed),run_dir=f'/workspace/00_{run.name}',
            checkpoint=report['checkpoint'],target_frames='75000000',checkpoint_frames='75005952'))
    assert len(validate_checkpoints(study,reports,rows))==80
    with pytest.raises(ValueError,match='complete study'):
        validate_checkpoints(study,reports,rows[:-1])
    reports[0]['checkpoint']='/workspace/best.pth'
    with pytest.raises(ValueError,match='declared terminal checkpoint'):
        validate_checkpoints(study,reports,rows)


def test_missing_wrong_action_support_is_explicit_in_own_policy_analysis():
    study,reports=cohort()
    for run,report in zip(study.expand_runs(),reports):
        stream=report['streams'][0]
        stream['action_control']={'supported_actions':[0,1]}
        if run.context['memory_auxiliary_enabled']:
            stream['metrics'].extend(metric(2,'candidate_action_relabel_control',h) for h in (1,8))
    selected=next(r for r in reports if 'TAG_R2_S8'==r['run_name'].removeprefix('ACT80_'))
    stream=selected['streams'][0]
    stream['metrics']=[r for r in stream['metrics'] if r['model']!='candidate_action_relabel_control']
    stream['action_control']={'supported_actions':[0]}
    result=aggregate_reports(study,reports,data_regime='own_policy')
    rows=[r for r in result['records'] if r['run_name']==selected['run_name']
          and r['prediction_model']=='candidate_action_relabel_control']
    assert len(rows)==2 and all(r['availability']=='unsupported_action_control' for r in rows)
    del stream['action_control']
    with pytest.raises(ValueError,match='Missing declared predictive metric/support'):
        aggregate_reports(study,reports,data_regime='own_policy')
