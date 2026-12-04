import copy
import math
from pathlib import Path

import pytest

from hpc_runs.ca3_action_control_analysis import HORIZONS, aggregate_control, branch_records
from hpc_runs.intrmotiv_study import load_study


def cohort():
    study = load_study(Path(__file__).with_name('studies')/'ca3_action_transport_80_20261113.study.json')
    panel = dict(sha256='common', starts=[dict(source=0, repeat=0, targets=[1, 2, 3])])
    bundles = []
    for run in study.expand_runs():
        control = dict(condition=run.condition, seed=run.seed, study_sha256=study.fingerprint,
            prefix_panel_sha256='common', exact_start_verified=True, policy_frozen=True, graph_frozen=True,
            rows=9, requested_cross_scores=9, physical_entry_lift_identification_bounds=[0, 0],
            paired_detector_hit_lift=0, paired_physical_entry_lift=0, mean_initial_action_total_variation=0,
            sources_evaluated=1, starts_evaluated=1, paired_comparisons=3, paired_physical_comparisons=3,
            physical_fixed_denominator_comparisons=3, censored_rows=0, physical_censored_rows=0, missing=[])
        trials = [dict(source=0, repeat=0, command=c, target=t) for c in (1, 2, 3) for t in (1, 2, 3)]
        models = ['zero', 'persistence']
        if run.context['memory_auxiliary_enabled']:
            models += ['trained_model', 'wrong_action_control']
        metrics = [dict(source=0, repeat=0, command=c, horizon=h, model=m, status='scored',
            rows=1, coordinates=2, active_coordinates=1, active_events=1, nonfinite_prediction_rows=0,
            mse=2, active_mse=4, zero_mse=0, active_event_mse=2, bypass_mse=3)
            for c in (1, 2, 3) for h in HORIZONS for m in models]
        bundles.append(dict(control=control, trials=trials,
            branches=dict(branches=3, prefix_panel_sha256='common', metrics=metrics)))
    return study, bundles, panel


def test_complete_control_and_executed_forecasts_use_learning_seed_denominators():
    study, bundles, panel = cohort()
    result = aggregate_control(study, bundles, panel)
    assert len(result['control_records']) == 80
    primary = next(row for row in result['control_contrast_summary']
                   if row['contrast']=='rank2_vs_parallel' and row['metric']=='paired_physical_entry_lift')
    assert primary['n'] == primary['n_expected'] == 10 and primary['mean'] == 0
    baseline = [r for r in result['executed_prediction_records'] if r['memory']=='BASE' and r['prediction_model']=='trained_model']
    assert len(baseline) == 70 and all(math.isnan(r['mse']) for r in baseline)
    assert not any('bound' in row['metric'] for row in result['control_contrast_summary'])


def test_unknown_future_outcome_is_not_silently_removed_from_forecast_error():
    study, bundles, _ = cohort()
    run = next(run for run in study.expand_runs() if run.context['memory_auxiliary_enabled'])
    summary = next(b['branches'] for b in bundles if b['control']['condition']==run.condition and b['control']['seed']==run.seed)
    summary['metrics'] = [r for r in summary['metrics'] if not (r['command']==1 and r['horizon']==8)]
    summary['metrics'].append(dict(source=0, repeat=0, command=1, horizon=8, status='unobserved_horizon'))
    rows = branch_records(run, summary, {(0,0,c) for c in (1,2,3)})
    row = next(r for r in rows if r['horizon']==8 and r['prediction_model']=='trained_model')
    assert row['expected_branches']==3 and row['observed_branches']==2 and row['unobserved_branches']==1
    assert math.isnan(row['mse']) and row['observed_mse']==2


def test_control_rejects_missing_replicates_duplicate_trials_and_unmatched_panels():
    study, bundles, panel = cohort()
    with pytest.raises(ValueError,match='every declared run'):
        aggregate_control(study,bundles[:-1],panel)
    bad=copy.deepcopy(bundles);bad[0]['trials'][-1]=bad[0]['trials'][0]
    with pytest.raises(ValueError,match='Duplicate or missing'):
        aggregate_control(study,bad,panel)
    bad=copy.deepcopy(bundles);bad[0]['control']['prefix_panel_sha256']='different'
    with pytest.raises(ValueError,match='one identical'):
        aggregate_control(study,bad,panel)


def test_forecast_missing_rows_and_nonfinite_predictions_remain_visible():
    study,bundles,_=cohort();run=next(run for run in study.expand_runs() if run.context['memory_auxiliary_enabled'])
    summary=next(b['branches'] for b in bundles if b['control']['condition']==run.condition and b['control']['seed']==run.seed)
    row=next(r for r in summary['metrics'] if r['model']=='trained_model' and r['horizon']==1)
    row.update(mse=None,nonfinite_prediction_rows=1)
    result=branch_records(run,summary,{(0,0,c) for c in (1,2,3)})
    outcome=next(r for r in result if r['prediction_model']=='trained_model' and r['horizon']==1)
    assert math.isnan(outcome['mse']) and outcome['nonfinite_prediction_rows']==1
    summary['metrics'].remove(row)
    with pytest.raises(ValueError,match='Missing declared'):
        branch_records(run,summary,{(0,0,c) for c in (1,2,3)})
