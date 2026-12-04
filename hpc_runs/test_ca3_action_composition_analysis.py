import copy
import math
from pathlib import Path

import pytest
from hpc_runs.ca3_action_composition_analysis import aggregate_fits,protocol_digest
from hpc_runs.intrmotiv_study import load_study


def fixture():
    study=load_study(Path(__file__).with_name('studies')/'ca3_action_transport_80_20261113.study.json')
    runs=[r for r in study.expand_runs() if r.factors['memory'] in {'PAR_LINEAR','TAG_R2'}]
    fits=[dict(reference_run=r.name,seed=r.seed,memory=r.factors['memory']) for r in runs]
    protocol=dict(study_sha256=study.fingerprint,fits=fits,epochs=100,horizons=[8],source_stride=8,
        train_episodes=list(range(8)),test_episodes=[8,9,10,11],
        streams=[dict(composition_support={'8':dict(test_windows=2,genuinely_unseen_test_windows=2)})])
    receipts=[dict(**fit,returncode=0) for fit in fits]
    reports=[]
    for fit in fits:
        value=1 if fit['memory']=='TAG_R2' else 2
        metrics=[dict(horizon=8,model='trained_model',stratum=stratum,rows=2,coordinates=4,
            active_coordinates=2,active_events=2,nonfinite_prediction_rows=0,
            mse=value,active_mse=value,zero_mse=0,active_event_mse=value,bypass_mse=value)
            for stratum in ('all','absent_from_calibration_action_words')]
        reports.append(dict(**fit,protocol_sha256=protocol_digest(protocol),evaluation_frozen=True,
            predictor_changed=True,transport_changed=fit['memory']=='TAG_R2',training=dict(epochs=[{}]*100),
            streams=[dict(horizons=[8],source_stride=8,metrics=metrics,
                episode_split={'train':protocol['train_episodes'],'test':protocol['test_episodes']})]))
    return study,protocol,receipts,reports


def primary(result):
    return next(row for row in result['contrast_summary'] if row['stratum']=='absent_from_calibration_action_words' and row['metric']=='active_mse')


def test_exact_twenty_fit_pairing_and_production_identity_separation():
    result=aggregate_fits(*fixture())
    row=primary(result)
    assert row['mean']==row['ci95_low']==row['ci95_high']==-1
    assert row['n']==row['n_expected']==10
    assert len(result['records'])==40


def test_failed_fit_is_visible_and_complete_mean_undefined():
    study,protocol,receipts,reports=fixture()
    receipts[0]['returncode']=1
    result=aggregate_fits(study,protocol,receipts,reports[1:])
    row=primary(result)
    assert row['n']==9 and row['n_missing']==1 and math.isnan(row['mean'])
    assert sum(row['status']=='failed_fit' for row in result['records'])==2


def test_receipt_partition_and_support_disagreement_rejected():
    study,protocol,receipts,reports=fixture()
    with pytest.raises(ValueError,match='every offline fit once'):
        aggregate_fits(study,protocol,receipts[:-1],reports)
    bad=copy.deepcopy(reports)
    bad[0]['streams'][0]['metrics'][1]['rows']=1
    with pytest.raises(ValueError,match='pre-fit audit'):
        aggregate_fits(study,protocol,receipts,bad)
    bad=copy.deepcopy(reports)
    bad[0]['streams'][0]['episode_split']['test']=[7,8]
    with pytest.raises(ValueError,match='partitions differ'):
        aggregate_fits(study,protocol,receipts,bad)
