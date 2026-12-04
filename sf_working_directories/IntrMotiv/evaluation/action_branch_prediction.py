"""Score sensory forecasts against executed, exactly replayed command branches.

This observer plugs into the canonical matched-command evaluator. The model
receives only the initial factual memory/senses and the executed action word.
It never assimilates the recorded future observations. Policy choices along
the word are factual closed-loop choices, not model-planned commands.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .ca3_action_prediction import sensory_metrics


class ActionBranchPrediction:
    def __init__(self, actor, output, horizons=(1, 2, 4, 8, 16, 32, 64)):
        from .submit_place_field_sweep import workspace_path

        self.actor = actor
        self.output = workspace_path(output, "Executed sensory branches")
        self.output.mkdir(parents=True, exist_ok=False)
        self.horizons = tuple(sorted(set(int(h) for h in horizons)))
        if not self.horizons or self.horizons[0] < 1:
            raise ValueError("Require positive sensory horizons")
        self.rows = []
        self.branches = 0

    @torch.no_grad()
    def __call__(self, branch):
        core = self.actor.core
        n, bypass_size = core.Hippo_n_feature, core.bypass_size
        identity = {key: branch[key] for key in ("source", "repeat", "prefix_seed", "command")}
        identity.update(branch_index=self.branches, terminal_censored=branch["terminal_censored"])
        self.branches += 1
        count = min(len(branch["actions"]), max(self.horizons))
        if count == 0:
            self.rows.append({**identity, "status": "no_valid_outcome", "valid_decisions": 0})
            self._flush()
            return
        head = branch["head"][:, :n + bypass_size]
        targets = torch.cat(branch["sensory"][:count])[:, :n + bypass_size]
        actions = torch.tensor([branch["actions"][:count]], device=head.device)
        predictions = {"persistence": head.expand(count, -1), "zero": torch.zeros_like(targets)}
        predictor = getattr(core, "action_memory_prediction", None)
        memory = getattr(core, "action_memory", None)
        if predictor is not None:
            scalar = branch["core_output"][:, :n * memory.expanded].reshape(1, n, memory.expanded)
            state = core.action_state(branch["state"])
            bypass = head[:, n:]
            for name, word in (("trained_model", actions),
                               ("wrong_action_control", (actions + 1) % memory.action_count)):
                dg, extra, _, _ = predictor.imagine(memory, scalar, state, bypass, word)
                predictions[name] = torch.cat((dg[0], extra[0]), -1)
        arrays = {"actions": actions[0].cpu().numpy(), "target_sensory": targets.cpu().numpy(),
                  "initial_head": head.cpu().numpy(), "initial_state": branch["state"].cpu().numpy(),
                  "initial_core_output": branch["core_output"].cpu().numpy(),
                  "prefix_actions": np.asarray(branch["prefix"], dtype=np.int64),
                  "positions": np.asarray(branch["positions"][:count]),
                  **{name: value.cpu().numpy() for name, value in predictions.items()}}
        artifact = f"branch_{identity['branch_index']:05d}.npz"
        np.savez_compressed(self.output / artifact, **arrays)
        for horizon in self.horizons:
            if horizon > count:
                self.rows.append({**identity, "horizon": horizon, "status": "unobserved_horizon",
                                  "valid_decisions": count, "artifact": artifact})
                continue
            target = targets[horizon - 1:horizon].cpu().numpy()
            for name, values in predictions.items():
                pred = values[horizon - 1:horizon].cpu().numpy()
                self.rows.append({**identity, "horizon": horizon, "model": name, "status": "scored",
                                  "artifact": artifact, **sensory_metrics(pred[:, :n], target[:, :n]),
                                  "bypass_mse": sensory_metrics(pred[:, n:], target[:, n:])["mse"]})
        self._flush()

    def _flush(self):
        report = {"schema": "intrmotiv/executed-branch-prediction/v1", "branches": self.branches,
                  "scope": "executed alternative commands at exact starts; predictions conditioned on factual action words",
                  "wrong_action_control": "cyclic relabeling scored against the original executed outcome, not a factual alternate label",
                  "horizons": self.horizons, "metrics": self.rows}
        temporary = self.output / "summary.tmp"
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temporary.replace(self.output / "summary.json")
