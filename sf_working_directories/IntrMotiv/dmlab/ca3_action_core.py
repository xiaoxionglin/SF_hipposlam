"""Opt-in action memory beside the established scalar CA3/manager core."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn.utils.rnn import PackedSequence, pack_padded_sequence, pad_packed_sequence

from .ca3_action_memory import ActionMemoryPrediction, FiniteActionMemory
from .custom_core import SimpleSequenceWithBypassCore


class ActionMemoryCore(SimpleSequenceWithBypassCore):
    """Keep canonical state/graph offsets and the original target-ID interface.

    Extra recurrent state is inserted immediately before the existing behavior
    descriptor. The decoder receives detached pooled tags or action history
    immediately before its original condition suffix. Scalar CA3 remains the
    authoritative source for goals, rewards, graph evidence and telemetry.
    """

    def __init__(self, cfg, input_size):
        # The final head element is the factual action producing this image.
        # It is transport metadata, outside the original sensory bypass.
        super().__init__(cfg, input_size - 1)
        self.canonical_state_size = self.total_state_size
        self.canonical_target_start = self.target_condition_start
        # Auxiliary construction must not perturb the initial worker RNG stream.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(getattr(cfg, "seed", None) or 0) + 7103)
            self.action_memory = FiniteActionMemory(cfg)
            self.action_memory_prediction = ActionMemoryPrediction(
                self.action_memory, self.bypass_size,
                int(getattr(cfg, "ca3_action_memory_hidden_size", 64)),
            )
        self.total_state_size += self.action_memory.state_size
        for name in ("policy_base_output_size", "total_output_size", "target_condition_start",
                     "motion_condition_start", "geometry_condition_start", "mode_condition_start"):
            setattr(self, name, getattr(self, name) + self.action_memory.feature_size)

    @property
    def action_state_start(self):
        return self.canonical_state_size - self.behavior_goal_state_size

    def action_state(self, state: Tensor) -> Tensor:
        start = self.action_state_start
        return state[..., start:start + self.action_memory.state_size]

    def _canonical_state(self, state):
        start = self.action_state_start
        return torch.cat((state[..., :start], state[..., start + self.action_memory.state_size:]), dim=-1)

    def _split_state(self, rnn_states):
        if rnn_states.size(-1) != self.canonical_state_size:
            rnn_states = self._canonical_state(rnn_states)
        return super()._split_state(rnn_states)

    def _assemble_state(self, canonical, memory):
        start = self.action_state_start
        return torch.cat((canonical[..., :start], memory, canonical[..., start:]), dim=-1)

    def _worker_output(self, canonical, memory):
        # PPO trains the worker against factual memory features. Only the
        # explicit sensory auxiliary trains the learned transport parameters.
        features = self.action_memory.features(memory).detach()
        start = self.canonical_target_start
        return torch.cat((canonical[..., :start], features, canonical[..., start:]), dim=-1)

    def forward(self, head_output, rnn_states, *, replay_conditions=None, replay_padded=False):
        memory = self.action_state(rnn_states)
        canonical_state = self._canonical_state(rnn_states)
        if isinstance(head_output, PackedSequence):
            head, lengths = pad_packed_sequence(head_output)
            canonical_head = PackedSequence(
                head_output.data[:, :-1], head_output.batch_sizes,
                head_output.sorted_indices, head_output.unsorted_indices,
            )
            output, final = super().forward(
                canonical_head, canonical_state, replay_conditions=replay_conditions, replay_padded=replay_padded
            )
            padded = output if replay_padded else pad_packed_sequence(output)[0]
            outputs = []
            for step in range(head.size(0)):
                active = lengths.to(head.device).gt(step)
                with torch.no_grad():
                    updated = self.action_memory.advance(memory, head[step, :, :self.Hippo_n_feature],
                                                         head[step, :, -1].long())
                memory = torch.where(active[:, None], updated, memory)
                outputs.append(self._worker_output(padded[step], memory))
            outputs = torch.stack(outputs)
            output = outputs if replay_padded else pack_padded_sequence(outputs, lengths, enforce_sorted=False)
            return output, self._assemble_state(final, memory)
        output, final = super().forward(head_output[:, :-1], canonical_state)
        with torch.no_grad():
            memory = self.action_memory.advance(memory, head_output[:, :self.Hippo_n_feature],
                                               head_output[:, -1].long())
        return self._worker_output(output, memory), self._assemble_state(final, memory)
