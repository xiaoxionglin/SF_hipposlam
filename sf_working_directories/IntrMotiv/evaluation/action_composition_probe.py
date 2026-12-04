"""Fixed-data composition diagnostic, separately accounted from DMLab training.

Fresh predictor/memory pairs reuse the production transition and replay loss.
The parent derives the primary two conditions and all seeds from the immutable
StudySpec. Each fit gets a separate process/RNG and the same pose-free dataset.
Whole episodes are withheld; no test observation contributes an optimizer step.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from ..dmlab.ca3_action_memory import (
    ActionMemoryPrediction, FiniteActionMemory, action_memory_prediction_loss, advance_scalar_ca3,
)
from .ca3_action_prediction import evaluate_stream, file_sha256, valid_starts


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def load_encoded(path):
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != {'head', 'actions', 'dones', 'metadata'}:
            raise ValueError('Offline input must contain sensory features and timing only')
        data = {key: archive[key] for key in ('head', 'actions', 'dones')}
        metadata = json.loads(str(archive['metadata']))
    head, actions, done = (data[key] for key in ('head', 'actions', 'dones'))
    if metadata['schema'] != 'intrmotiv/encoded-sensory-panel/v1':
        raise ValueError('Unknown encoded-panel schema')
    if not metadata['policy_and_graph_frozen'] or not metadata['pose_perturbation_leaves_policy_features_exact']:
        raise ValueError('Input encoder must be frozen and exclude pose')
    if (head.ndim != 3 or actions.shape != head.shape[:2] or done.shape != actions.shape
            or actions.dtype.kind not in 'iu' or done.dtype != bool or not np.isfinite(head).all()):
        raise ValueError('Invalid sensory panel shape, dtype or finite-value contract')
    if hashlib.sha256(head.tobytes()).hexdigest() != metadata['encoded_sensory_sha256']:
        raise ValueError('Encoded feature digest mismatch')
    if head.shape[2] != metadata['config']['Hippo_n_feature'] + metadata['bypass_size']:
        raise ValueError('Sensory dimension mismatch')
    return data, metadata


class PredictorCore(nn.Module):
    """Minimal adapter to the canonical production replay objective."""
    def __init__(self, cfg, bypass_size):
        super().__init__()
        self.cfg = cfg
        self.action_memory = FiniteActionMemory(cfg)
        self.action_memory_prediction = ActionMemoryPrediction(self.action_memory, bypass_size, 0)
        self.core_output_size = self.action_memory.n_dg * self.action_memory.expanded

    @staticmethod
    def action_state(state):
        return state


def configuration(run, metadata):
    values = dict(metadata['config'])
    args = dict(token[2:].split('=', 1) for token in run.args if token.startswith('--') and '=' in token)
    for key, value in values.items():
        if key in args:
            requested = args[key].lower() == 'true' if isinstance(value, bool) else type(value)(args[key])
            if requested != value:
                raise ValueError(f'Study and fixed encoder configuration differ at {key}')
    for key in ('ca3_action_memory', 'ca3_action_memory_rank', 'ca3_action_memory_tag_dim'):
        values[key] = args[key] if key == 'ca3_action_memory' else int(args[key])
    if int(args['ca3_action_memory_hidden_size']) != 0:
        raise ValueError('Primary offline contrast requires linear predictive readouts')
    return SimpleNamespace(**values)


def selected_runs(study):
    runs = [run for run in study.expand_runs() if run.factors['memory'] in {'PAR_LINEAR', 'TAG_R2'}]
    if len(runs) != 2 * len(study.seeds) or len({run.name for run in runs}) != len(runs):
        raise ValueError('Require exactly two primary conditions with every declared seed')
    return runs


def make_protocol(study, panel_path, data, metadata):
    train, test = list(range(8)), None
    stream_details = []
    for stream in range(data['head'].shape[1]):
        done = data['dones'][:, stream]
        episode = np.r_[0, np.cumsum(done[:-1])]
        remaining = sorted(set(episode.tolist()) - set(train))
        if not remaining or not set(train).issubset(episode):
            raise ValueError('Need eight complete training episodes and separate test episodes')
        if any(not done[np.flatnonzero(episode == value)[-1]] for value in train):
            raise ValueError('Training episodes must be complete')
        if test is None:
            test = remaining
        elif test != remaining:
            raise ValueError('Every stream must share the same episode partition')
        valid = np.ones(len(done), bool)
        action = data['actions'][:, stream]
        n_actions = FiniteActionMemory(configuration(selected_runs(study)[0], metadata)).action_count
        if np.any((action < 0) | (action >= n_actions)):
            raise ValueError('Actions must be executed environmental IDs')
        training = valid_starts(valid, done, episode, 1, train)
        support = np.bincount(action[training], minlength=n_actions)
        dg = data['head'][:, stream, :metadata['config']['Hippo_n_feature']]
        dg_support = (dg[np.isin(episode, train)] > 0).sum(0)
        if not np.all(support > 0) or not np.all(dg_support > 0):
            raise ValueError('Every action and DG identity requires fit-training support')
        compositions = {}
        for horizon in (1, 2, 4, 8, 16, 32, 64):
            seen = {tuple(action[t:t+horizon]) for t in valid_starts(valid, done, episode, horizon, train)}
            heldout = valid_starts(valid, done, episode, horizon, test)[::8]
            absent = [int(t) for t in heldout if tuple(action[t:t+horizon]) not in seen]
            compositions[str(horizon)] = dict(training_distinct_words=len(seen), test_windows=len(heldout),
                genuinely_unseen_test_windows=len(absent), source_indices_sha256=digest(absent))
        stream_details.append(dict(training_action_support=support.tolist(), training_dg_support=dg_support.tolist(),
                                   composition_support=compositions))
    runs = selected_runs(study)
    for run in runs:
        configuration(run, metadata)
    return dict(analysis_schema='intrmotiv/fixed-data-action-composition/v1', **study.provenance(),
        role='offline predictor diagnostic; zero additional production DMLab runs',
        encoded_panel=str(panel_path), encoded_panel_sha256=file_sha256(panel_path), input_metadata=metadata,
        train_episodes=train, test_episodes=test, epochs=100, recurrence=metadata['config']['recurrence'],
        horizons=[1, 2, 4, 8, 16, 32, 64], source_stride=8, workers=4,
        fits=[dict(fit_id='fixed_data/'+run.name, reference_run=run.name, seed=run.seed,
                   memory=run.factors['memory']) for run in runs], streams=stream_details,
        code_sha256=file_sha256(__file__), replay_loss_sha256=file_sha256(Path(__file__).parents[1]/'dmlab/ca3_action_memory.py'),
        evaluation_sha256=file_sha256(Path(__file__).with_name('ca3_action_prediction.py')),
        scope='Fresh memory and predictor only; chronological full-episode training, TBPTT boundaries; no PPO or worker optimization. One fixed sensory dataset and DG. Seeds replicate fitting, not environments.',
        primary='TAG_R2 minus PAR_LINEAR: active DG MSE on unseen eight-action compositions',
        exposure='Training word sets include all within-episode windows, conservatively including TBPTT chunk boundaries omitted by the one-step loss.')


def pack_training(data, cfg, train_episodes):
    """Only selected episodes enter optimizer tensors; right-padding is invalid."""
    episodes = []
    for stream in range(data['head'].shape[1]):
        done = data['dones'][:, stream]
        episode = np.r_[0, np.cumsum(done[:-1])]
        for value in train_episodes:
            indices = np.flatnonzero(episode == value)
            if not len(indices) or np.any(np.diff(indices) != 1) or not done[indices[-1]]:
                raise ValueError('Training requires contiguous complete episodes')
            episodes.append((data['head'][indices, stream], data['actions'][indices, stream], done[indices]))
    memory = FiniteActionMemory(cfg)
    recurrence = int(cfg.recurrence)
    length = max(len(row[0]) for row in episodes)
    length = ((length + recurrence - 1) // recurrence) * recurrence
    batch = len(episodes)
    heads = torch.zeros(batch, length, data['head'].shape[2]+1)
    heads[..., -1] = memory.action_count
    actions = torch.zeros(batch, length, dtype=torch.long)
    valid = torch.zeros(batch, length, dtype=torch.bool)
    done = torch.ones(batch, length, dtype=torch.bool)
    for index, (head, action, boundary) in enumerate(episodes):
        count = len(head)
        heads[index, :count, :-1] = torch.from_numpy(head)
        heads[index, 1:count, -1] = torch.from_numpy(action[:-1])
        actions[index, :count] = torch.from_numpy(action)
        valid[index, :count] = True
        done[index, :count] = torch.from_numpy(boundary)
    scalar = torch.zeros(batch, memory.n_dg, memory.expanded)
    scalars = []
    for step in range(length):
        scalar = advance_scalar_ca3(scalar, heads[:, step, :memory.n_dg], memory.repeat)
        scalars.append(scalar.clone())
    return heads, actions, valid, done, torch.stack(scalars, dim=1)


def fit_predictor(core, data, protocol):
    """Same causal replay objective; detached numerical TBPTT boundaries."""
    heads, actions, valid, done, scalar = pack_training(data, core.cfg, protocol['train_episodes'])
    memory = core.action_memory
    optimizer = torch.optim.Adam(core.parameters(), lr=core.cfg.learning_rate,
        eps=core.cfg.adam_eps, betas=(core.cfg.adam_beta1, core.cfg.adam_beta2))
    recurrence = int(core.cfg.recurrence)
    logs = []
    optimizer_steps = 0
    for epoch in range(protocol['epochs']):
        carried = torch.zeros(len(heads), memory.state_size)
        losses, targets, maximum_replay_error = [], 0, 0.0
        for offset in range(0, heads.shape[1], recurrence):
            sl = slice(offset, offset+recurrence)
            stored = []
            with torch.no_grad():
                for step in range(offset, offset+recurrence):
                    if step:
                        continuity = valid[:, step-1] & ~done[:, step-1]
                        carried = torch.where(continuity[:, None], carried, torch.zeros_like(carried))
                    stored.append(carried.clone())
                    carried = memory.advance(carried, heads[:, step, :memory.n_dg], heads[:, step, -1].long())
            optimizer.zero_grad(set_to_none=True)
            loss, stats = action_memory_prediction_loss(core, scalar[:, sl].flatten(0, 1).flatten(1),
                heads[:, sl].flatten(0, 1), torch.stack(stored, dim=1).flatten(0, 1),
                actions[:, sl].flatten(), valid[:, sl].flatten(), done[:, sl].flatten(), recurrence)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite training loss at epoch {epoch}, chunk {offset}')
            if int(stats['valid_targets']):
                loss.backward()
                if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all() for parameter in core.parameters()):
                    raise FloatingPointError('Nonfinite gradient; fit retained as failed, not silently retried')
                optimizer.step()
                optimizer_steps += 1
                losses.append(float(loss.detach()))
                targets += int(stats['valid_targets'])
                maximum_replay_error = max(maximum_replay_error, float(stats['replay_max_error']))
        if not losses:
            raise ValueError('No valid within-chunk training targets')
        logs.append(dict(epoch=epoch+1, mean_chunk_loss=float(np.mean(losses)), targets=targets,
                         maximum_replay_error=maximum_replay_error))
    return dict(optimizer_steps=optimizer_steps, epochs=logs)


def run_fit(study, protocol, data, metadata, fit, destination):
    torch.set_num_threads(1)
    torch.manual_seed(fit['seed'])
    run = next(run for run in selected_runs(study) if run.name == fit['reference_run'])
    cfg = configuration(run, metadata)
    core = PredictorCore(cfg, metadata['bypass_size'])
    initial = {key: value.detach().clone() for key, value in core.state_dict().items()}
    destination.mkdir(exist_ok=False)
    torch.save(initial, destination/'initial.pth')
    started = time.monotonic()
    training = fit_predictor(core, data, protocol)
    elapsed = time.monotonic() - started
    torch.save(core.state_dict(), destination/'final.pth')
    final = {key: value.detach().clone() for key, value in core.state_dict().items()}
    reports = []
    for stream in range(data['head'].shape[1]):
        head = torch.from_numpy(data['head'][:, stream])
        done = data['dones'][:, stream]
        episode = np.r_[0, np.cumsum(done[:-1])]
        reports.append(evaluate_stream(core.action_memory, core.action_memory_prediction,
            head[:, :cfg.Hippo_n_feature], head[:, cfg.Hippo_n_feature:],
            torch.from_numpy(data['actions'][:, stream]), np.ones(len(done), bool), done, episode,
            protocol['train_episodes'], protocol['test_episodes'], protocol['horizons'], protocol['source_stride']))
    if any(not torch.equal(value, core.state_dict()[key]) for key, value in final.items()):
        raise RuntimeError('Evaluation changed the fitted memory or predictor')
    result = dict(protocol_sha256=digest(protocol), **fit, training=training, streams=reports,
        fit_seconds=elapsed, trainable_parameters=sum(p.numel() for p in core.parameters()),
        state_floats=core.action_memory.state_size,
        predictor_changed=any(not torch.equal(value, core.state_dict()[key]) for key, value in initial.items() if key.startswith('action_memory_prediction.')),
        transport_changed=any(not torch.equal(value, core.state_dict()[key]) for key, value in initial.items() if key.startswith('action_memory.transport.')),
        final_sha256=file_sha256(destination/'final.pth'), evaluation_frozen=True,
        composition_interpretation='absent_from_calibration_action_words here means absent from all fit-training episode words; unlike production-panel calibration')
    (destination/'result.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--encoded-panel', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--run', action='store_true', help='Execute an already reviewed immutable offline protocol')
    parser.add_argument('--cell', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    from hpc_runs.intrmotiv_study import load_study
    from .submit_place_field_sweep import workspace_path
    study = load_study(args.study)
    data, metadata = load_encoded(args.encoded_panel)
    output = workspace_path(args.output_dir, 'Offline diagnostic fits')
    protocol = make_protocol(study, args.encoded_panel, data, metadata)
    protocol_path = output/'protocol.json'
    if not args.run and args.cell is None:
        output.mkdir(parents=True, exist_ok=False)
        protocol_path.write_text(json.dumps(protocol, indent=2, allow_nan=False)+'\n')
        print(json.dumps(dict(protocol_sha256=digest(protocol), fits=len(protocol['fits']), production_training_runs=0), indent=2))
        return
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Fits and native evaluations require a compute allocation')
    if protocol != json.loads(protocol_path.read_text()):
        raise ValueError('Data, code or protocol changed since print-only review')
    if args.cell is not None:
        fit = protocol['fits'][args.cell]
        run_fit(study, protocol, data, metadata, fit, output/fit['reference_run'])
        return
    with (output/'execution_started.json').open('x') as stream:
        json.dump(dict(protocol_sha256=digest(protocol), slurm_job_id=os.environ['SLURM_JOB_ID']), stream)
    def execute(index):
        fit = protocol['fits'][index]
        command = [sys.executable, '-m', __spec__.name, '--study', str(args.study),
                   '--encoded-panel', str(args.encoded_panel), '--output-dir', str(output), '--cell', str(index)]
        with (output/(fit['reference_run']+'.log')).open('x') as log:
            completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        return dict(**fit, returncode=completed.returncode)
    with ThreadPoolExecutor(max_workers=protocol['workers']) as pool:
        receipts = list(pool.map(execute, range(len(protocol['fits']))))
    (output/'fit_receipts.json').write_text(json.dumps(receipts, indent=2)+'\n')
    if any(row['returncode'] for row in receipts):
        raise RuntimeError('Offline diagnostic has failed fits; preserve complete denominators and audit before any retry')


if __name__ == '__main__':
    main()
