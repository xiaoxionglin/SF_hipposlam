"""Post-hoc static-instruction diagnostic on the twenty existing offline fits.

No optimizer step or native rollout occurs. Original primary predictions are
copied unchanged; extra explicitly named curves hold only the three known map
instruction channels at their source values. All changing depth/DG channels
remain recursively predicted by the original model and transition code.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

from .action_composition_probe import PredictorCore, configuration, digest, load_encoded, selected_runs
from .ca3_action_prediction import KnownStaticBypass, evaluate_stream, file_sha256


def prepare(study, fit_dir):
    original=json.loads((fit_dir/'protocol.json').read_text())
    receipts=json.loads((fit_dir/'fit_receipts.json').read_text())
    runs=selected_runs(study)
    expected={run.name for run in runs}
    if (original['study_sha256']!=study.fingerprint or len(receipts)!=len(expected)
            or {row['reference_run'] for row in receipts}!=expected or any(row['returncode'] for row in receipts)):
        raise ValueError('Require all original fits and unchanged study identity')
    data,metadata=load_encoded(original['encoded_panel'])
    if file_sha256(original['encoded_panel'])!=original['encoded_panel_sha256']:
        raise ValueError('Original fixed sensory dataset changed')
    # The existing numeric-instruction encoder appends three one-hot map-ID
    # channels after the depth bypass. They are exogenous, not DG goal commands.
    args=dict(token[2:].split('=',1) for token in runs[0].args if '=' in token)
    if args['with_number_instruction']!='True' or metadata['bypass_size']<3:
        raise ValueError('This diagnostic requires the original numeric map instruction interface')
    indices=list(range(metadata['bypass_size']-3,metadata['bypass_size']))
    values=data['head'][:,:,metadata['config']['Hippo_n_feature']+np.asarray(indices)]
    current=values[0,0]
    if (not np.array_equal(values,np.broadcast_to(current,values.shape)) or (current!=0).sum()!=1
            or float(current.max())!=float(args['number_instruction_coef'])):
        raise ValueError('Recorded map instruction is not the declared constant one-hot context')
    sources=[]
    for run in runs:
        result_path=fit_dir/run.name/'result.json';report=json.loads(result_path.read_text())
        weights=fit_dir/run.name/'final.pth'
        if (report['protocol_sha256']!=digest(original) or file_sha256(weights)!=report['final_sha256']
                or report['reference_run']!=run.name or report['seed']!=run.seed
                or report['memory']!=run.factors['memory']):
            raise ValueError('Original fit provenance or frozen weight digest failed')
        sources.append(dict(reference_run=run.name,seed=run.seed,memory=run.factors['memory'],
            weights=str(weights),weights_sha256=report['final_sha256'],result=str(result_path),
            result_sha256=file_sha256(result_path)))
    protocol=dict(**study.provenance(),analysis_schema='intrmotiv/posthoc-known-static-context/v1',
        original_fit_protocol_sha256=digest(original),sources=sources,
        known_bypass_indices=indices,known_source_values=current.tolist(),
        additional_optimizer_steps=0,additional_production_training_runs=0,
        horizons=original['horizons'],source_stride=original['source_stride'],workers=4,
        evaluator_sha256=file_sha256(Path(__file__).with_name('ca3_action_prediction.py')),
        adapter_sha256=file_sha256(__file__),
        motivation='Observed offline recursive error grows despite lower one-step active-DG error; test whether predicting static map identity contributes.',
        status='post-hoc diagnostic; original preregistered curves and primary contrast retained unchanged',
        information='Only source-observed map identity is held; changing depth and DG remain model predictions; no future observation or physical pose is supplied.')
    return protocol,original,receipts,data,metadata


def reevaluate(run,source,protocol,original,data,metadata,destination):
    torch.set_num_threads(1)
    core=PredictorCore(configuration(run,metadata),metadata['bypass_size'])
    core.load_state_dict(torch.load(source['weights'],map_location='cpu',weights_only=True),strict=True)
    core.eval()
    before={key:value.clone() for key,value in core.state_dict().items()}
    predictor=KnownStaticBypass(core.action_memory_prediction,protocol['known_bypass_indices'])
    result=copy.deepcopy(json.loads(Path(source['result']).read_text()))
    mapping={'trained_model':'trained_model_known_static_instruction',
             'candidate_action_relabel_control':'candidate_action_relabel_known_static_instruction'}
    for index in range(data['head'].shape[1]):
        head=torch.from_numpy(data['head'][:,index]);done=data['dones'][:,index]
        episode=np.r_[0,np.cumsum(done[:-1])]
        report=evaluate_stream(core.action_memory,predictor,head[:,:core.action_memory.n_dg],
            head[:,core.action_memory.n_dg:],torch.from_numpy(data['actions'][:,index]),
            np.ones(len(done),bool),done,episode,original['train_episodes'],original['test_episodes'],
            original['horizons'],original['source_stride'])
        old_rows={(row['horizon'],row['model'],row['stratum']):row for row in result['streams'][index]['metrics']}
        for row in report['metrics']:
            if row['model'] in mapping and row['horizon']==1:
                old=old_rows[row['horizon'],row['model'],row['stratum']]
                for metric in ('mse','active_mse','zero_mse','active_event_mse'):
                    if (row[metric] is None)!=(old[metric] is None) or (row[metric] is not None
                            and not np.isclose(row[metric],old[metric],rtol=1e-5,atol=1e-6)):
                        raise RuntimeError('Static-context diagnostic changed a first-step DG forecast')
        extra=[dict(row,model=mapping[row['model']]) for row in report['metrics'] if row['model'] in mapping]
        result['streams'][index]['metrics'].extend(extra)
    if any(not torch.equal(value,core.state_dict()[key]) for key,value in before.items()):
        raise RuntimeError('Read-only reevaluation changed fitted model state')
    result.update(posthoc_protocol_sha256=digest(protocol),original_result_sha256=source['result_sha256'],
                  additional_optimizer_steps=0,known_static_bypass_indices=protocol['known_bypass_indices'])
    destination.mkdir(exist_ok=False)
    (destination/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--fit-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--cell',type=int,help=argparse.SUPPRESS)
    args=parser.parse_args()
    from hpc_runs.intrmotiv_study import load_study
    from .submit_place_field_sweep import workspace_path
    study=load_study(args.study)
    output=workspace_path(args.output_dir,'Post-hoc frozen context diagnostic')
    protocol,original,receipts,data,metadata=prepare(study,args.fit_dir)
    path=output/'posthoc_protocol.json'
    if not args.run and args.cell is None:
        output.mkdir(parents=True,exist_ok=False)
        path.write_text(json.dumps(protocol,indent=2)+'\n')
        print(json.dumps(dict(protocol_sha256=digest(protocol),models=len(protocol['sources']),
            known_source_values=protocol['known_source_values'],additional_optimizer_steps=0),indent=2))
        return
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Reevaluation requires a compute allocation')
    if protocol!=json.loads(path.read_text()):raise ValueError('Post-hoc protocol changed since review')
    runs=selected_runs(study)
    if args.cell is not None:
        reevaluate(runs[args.cell],protocol['sources'][args.cell],protocol,original,data,metadata,
                   output/'reports'/runs[args.cell].name)
        return
    with (output/'execution_started.json').open('x') as stream:
        json.dump(dict(protocol_sha256=digest(protocol),job_id=os.environ['SLURM_JOB_ID']),stream)
    reports=output/'reports';reports.mkdir(exist_ok=False)
    # These are original fit receipts, not claims of twenty additional fits.
    shutil.copyfile(args.fit_dir/'protocol.json',reports/'protocol.json')
    shutil.copyfile(args.fit_dir/'fit_receipts.json',reports/'fit_receipts.json')
    from .matched_process_evaluation import execute_plan
    plan=[dict(index=index,output=str(reports/run.name),log=str(output/'logs'/(run.name+'.log')),
        command=[sys.executable,'-m',__spec__.name,'--study',str(args.study),'--fit-dir',str(args.fit_dir),
                 '--output-dir',str(output),'--cell',str(index)]) for index,run in enumerate(runs)]
    (output/'process_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    execute_plan(plan,output,4)
    import subprocess
    subprocess.run([sys.executable,'-m','hpc_runs.ca3_action_composition_analysis','--study',str(args.study),
                    '--fit-dir',str(reports),'--output-dir',str(output/'analysis')],check=True)
    # Every old model/metric row must remain numerically identical to the first
    # completed analysis. This diagnostic can add curves, not replace results.
    old=json.loads((args.fit_dir.parent/'analysis/summary.json').read_text())
    new=json.loads((output/'analysis/summary.json').read_text())
    retained=[row for row in new if 'known_static_instruction' not in row['prediction_model']]
    if old!=retained:raise RuntimeError('Post-hoc diagnostic altered an original result')
    (output/'certificate.json').write_text(json.dumps(dict(passed=True,models=len(runs),
        original_primary_results_unchanged=True,additional_optimizer_steps=0,
        protocol_sha256=digest(protocol)),indent=2)+'\n')


if __name__=='__main__':main()
