import math

from hpc_runs.intrmotiv_study.analysis import linear_contrasts, summarize_records


def test_incomplete_replicate_does_not_turn_into_finite_subset_mean():
    rows=[dict(condition='a',score=2),dict(condition='a',score=math.nan)]
    legacy=summarize_records(rows,['condition'],['score'])[0]
    strict=summarize_records(rows,['condition'],['score'],require_complete=True)[0]
    assert legacy['score__mean']==2
    assert math.isnan(strict['score__mean'])
    assert strict['score__n']==1 and strict['score__n_expected']==2 and strict['score__n_missing']==1


def test_all_missing_paired_contrast_is_retained_and_complete_pairs_are_unchanged():
    rows=[dict(condition=condition,seed=seed,score=value) for condition,seed,value in
          [('a',1,3),('b',1,1),('a',2,5),('b',2,2)]]
    contrast=[dict(name='a-b',terms=[dict(weight=1,where={'condition':'a'}),dict(weight=-1,where={'condition':'b'})])]
    _,strict=linear_contrasts(rows,['score'],[],['seed'],contrast,require_complete=True)
    assert strict[0]['mean']==2.5 and strict[0]['n_expected']==2 and strict[0]['n_missing']==0
    for row in rows:
        if row['condition']=='b':row['score']=math.nan
    detail,strict=linear_contrasts(rows,['score'],[],['seed'],contrast,require_complete=True)
    assert len(detail)==2 and len(strict)==1
    assert strict[0]['n']==0 and strict[0]['n_expected']==strict[0]['n_missing']==2
    assert math.isnan(strict[0]['mean'])
