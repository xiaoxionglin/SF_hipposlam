import json
from pathlib import Path
import sys

import pandas as pd
import pytest
import torch

from sf_working_directories.IntrMotiv.evaluation import matched_prefix_panels as panels
from sf_working_directories.IntrMotiv.evaluation import matched_process_evaluation as process
from sf_working_directories.IntrMotiv.evaluation import submit_place_field_sweep as submitter
from sf_working_directories.IntrMotiv.evaluation import target_control_interventions as ev
from sf_working_directories.IntrMotiv.tests.test_landmark_matched_interventions import Actor, Env
from sf_working_directories.IntrMotiv.tests.test_matched_prefix_panels import REGIONS, collect


def evaluation(monkeypatch):
    cfg, collected = collect(monkeypatch)
    panel = panels.merge_discovery_panels([collected], seed_start=31000, seed_count=2,
        repeats=2, targets_per_source=2, regions=REGIONS, n_nodes=3, n_actions=3, prefix_cap=8)
    shards=[]
    for start in range(0,len(panel["starts"]),2):
        subset=panels.slice_panel(panel,start,min(2,len(panel["starts"])-start))
        shards.append(ev.run_landmark_matched_interventions(
            cfg,Env(),None,Actor(),"checkpoint",torch.device("cpu"),1000,True,
            target_regions=REGIONS,common_target_panel=True,physical_horizon=3,prefix_panel=subset))
    return panel, shards


def test_merge_has_exact_common_denominators(monkeypatch):
    panel, shards = evaluation(monkeypatch)
    rows, summary = process.merge_trials(panel, shards)
    assert len(rows) == len(panel["starts"])*4
    assert summary["paired_detector_hit_lift"] == 1
    assert summary["paired_physical_entry_lift"] == 1
    assert summary["physical_entry_lift_identification_bounds"] == [1,1]
    assert summary["physical_fixed_denominator_comparisons"] == len(panel["starts"])*2


def test_merge_rejects_missing_duplicate_or_uncertified_shards(monkeypatch):
    panel, shards = evaluation(monkeypatch)
    for broken in (shards[:-1], shards + [shards[0]]):
        with pytest.raises(ValueError,match="duplicate or omit"):
            process.merge_trials(panel,broken)
    frame, report = shards[0]
    with pytest.raises(ValueError,match="certification"):
        process.merge_trials(panel,[(frame,dict(report,policy_frozen=False)),*shards[1:]])


def test_terminal_unknowns_widen_bounds_without_shrinking_fixed_denominator(monkeypatch):
    panel, shards = evaluation(monkeypatch)
    original = process.merge_trials(panel,shards)[1]
    frame, report = shards[0]
    frame = frame.copy()
    index = frame.index[frame.commanded][0]
    frame.loc[index,["hit","target_region_entry"]] = False
    frame.loc[index,["censored","physical_censored"]] = True
    _, summary = process.merge_trials(panel,[(frame,report),*shards[1:]])
    assert summary["physical_fixed_denominator_comparisons"] == original["physical_fixed_denominator_comparisons"]
    assert summary["paired_physical_comparisons"] == original["paired_physical_comparisons"]-1
    low, high = summary["physical_entry_lift_identification_bounds"]
    assert low < high == 1


def test_manifest_submission_exposes_panel_and_process_bounds(monkeypatch,tmp_path):
    regions=tmp_path/'regions.json'; regions.write_text('{}')
    prefix=tmp_path/'prefix.json'; prefix.write_text('{}')
    monkeypatch.setenv('INTRMOTIV_TARGET_REGIONS',str(regions))
    monkeypatch.setenv('INTRMOTIV_COMMON_PREFIX_PANEL',str(prefix))
    monkeypatch.setenv('INTRMOTIV_PREFIX_WORKERS','2')
    kwargs=dict(row=submitter.ManifestRow(0,{'label_suffix':'cell'}),manifest=tmp_path/'manifest.tsv',
        output_dir=tmp_path/'out',runner=tmp_path/'runner.sh',partition='cpu',cpus=4,memory='16G',
        time_limit='08:00:00',max_num_frames=250000,job_name_prefix='control',workspace_root=tmp_path)
    command=submitter.build_sbatch_command(**kwargs)
    exported=next(x for x in command if x.startswith('--export='))
    assert f'INTRMOTIV_COMMON_PREFIX_PANEL={prefix}' in exported
    assert 'INTRMOTIV_PREFIX_WORKERS=2' in exported
    monkeypatch.setenv('INTRMOTIV_PREFIX_DISCOVERY_SEEDS','480')
    with pytest.raises(ValueError,match='collect and consume'):
        submitter.build_sbatch_command(**kwargs)
    monkeypatch.delenv('INTRMOTIV_PREFIX_DISCOVERY_SEEDS')
    monkeypatch.setenv('INTRMOTIV_PREFIX_WORKERS','5')
    with pytest.raises(ValueError,match='PREFIX_WORKERS'):
        submitter.build_sbatch_command(**kwargs)


def test_parent_cli_preserves_calibration_and_bounded_child_contract(monkeypatch,tmp_path):
    _, collected = collect(monkeypatch)
    monkeypatch.setenv('SLURM_JOB_ID','test-only')
    monkeypatch.setattr(ev,'WORKSPACE_ROOT',tmp_path)
    run=tmp_path/'run';run.mkdir()
    (run/'config.json').write_text(json.dumps({'Hippo_n_feature':3,'dmlab_reduced_action_set':True}))
    checkpoint=run/'checkpoint.pth';checkpoint.write_bytes(b'fixture')
    row=dict(run_dir=str(run),checkpoint=str(checkpoint),label_suffix='cell',condition='A',seed='99',checkpoint_frames='100')
    monkeypatch.setattr(process,'load_manifest_row',lambda *args:row)
    manifest=tmp_path/'manifest.tsv';manifest.write_text('fixture')
    (tmp_path/'study_manifest.json').write_text(json.dumps(dict(study_sha256='study-fixture',intervention=dict(
        evaluation='landmark-matched-commands-v1',common_target_panel=True,prefix_cap=8,repeats=2,targets_per_source=2))))
    calibration=tmp_path/'regions.json';calibration.write_text(json.dumps(dict(regions=REGIONS,calibration_panel_sha256='independent')))
    def fake_execute(plan, output, workers):
        assert len(plan)==1 and workers==1
        command=plan[0]['command']
        assert command[command.index('--discovery-attempts')+1]=='2'
        child=Path(plan[0]['output']);child.mkdir(parents=True)
        (child/'intervention_summary.json').write_text(json.dumps(dict(prefix_panel=collected)))
    monkeypatch.setattr(process,'execute_plan',fake_execute)
    monkeypatch.setattr(sys,'argv',['process','--manifest',str(manifest),'--row-index','0','--out-dir',str(tmp_path/'out'),
        '--target-regions',str(calibration),'--decision-cap','1000','--collect-prefixes','--discovery-seeds','2'])
    process.main()
    output=tmp_path/'out/cell'
    panel=json.loads((output/'common_prefix_panel.json').read_text())
    assert panel['calibration_panel_sha256']=='independent'
    assert panel['source_checkpoint_sha256']==process.sha256(checkpoint)
    panels.validate_panel(panel,n_nodes=3,n_actions=5,regions=REGIONS)
    assert json.loads((output/'intervention_summary.json').read_text())['study_sha256']=='study-fixture'
    with pytest.raises(FileExistsError):
        process.main()
