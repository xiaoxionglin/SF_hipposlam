"""Finite action memory and causal sensory prediction for the scalar CA3 core.

The canonical scalar register remains separate. Tags have a full age axis, so
overlapping writes and expiry use exactly the same finite support as CA3.
Actions select learned coordinate maps only, with no kinematic supervision.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .ca3_state_readout import _stratified_smooth_l1


def discrete_action_count(cfg) -> int:
    if getattr(cfg, "dmlab_reduced_action_set", False):
        return 5
    if getattr(cfg, "dmlab_extended_action_set", False):
        return 15
    return 8 if getattr(cfg, "dmlab_navigation_action_set", False) else 9


def action_memory_size(cfg) -> int:
    mode = getattr(cfg, "ca3_action_memory", "off")
    expanded = int(cfg.Hippo_R) + int(cfg.Hippo_L) - 1
    if mode == "parallel":
        return expanded * discrete_action_count(cfg)
    if mode in ("per_action", "shared"):
        return int(cfg.Hippo_n_feature) * expanded * int(getattr(cfg, "ca3_action_memory_tag_dim", 4))
    return 0


def advance_scalar_ca3(state: Tensor, dg: Tensor, repeat: int) -> Tensor:
    """Non-mutating shift/injection, including expiry at the oldest age."""
    shifted = F.pad(state[..., :-1], (1, 0))
    injected = F.pad(dg.unsqueeze(-1).expand(-1, -1, repeat), (0, state.size(-1) - repeat))
    return shifted + injected


class LowRankActionTransport(nn.Module):
    """Column maps I+B_a A_a, or the commuting shared-rank-one control.

    The sentinel at index ``action_count`` is identity. Its semantics are a
    reset observation, never a sixth/fictitious environmental action.
    """

    def __init__(self, tag_dim: int, rank: int, action_count: int, mode: str):
        super().__init__()
        if not 1 <= rank <= tag_dim or mode not in ("per_action", "shared"):
            raise ValueError("Require per_action/shared transport and 1 <= rank <= tag_dim")
        self.tag_dim, self.action_count, self.mode = tag_dim, action_count, mode
        shape_a = (rank, tag_dim) if mode == "shared" else (action_count, rank, tag_dim)
        shape_b = (tag_dim, rank) if mode == "shared" else (action_count, tag_dim, rank)
        self.factor_a = nn.Parameter(torch.randn(shape_a) * 0.2)
        self.factor_b = nn.Parameter(torch.randn(shape_b) * 0.05)
        self.action_embedding = nn.Parameter(torch.randn(action_count, rank)) if mode == "shared" else None

    def matrices(self) -> Tensor:
        if self.mode == "shared":
            delta = torch.einsum("kr,ar,rj->akj", self.factor_b, self.action_embedding, self.factor_a)
        else:
            delta = self.factor_b @ self.factor_a
        identity = torch.eye(self.tag_dim, device=delta.device, dtype=delta.dtype)
        return torch.cat((identity.unsqueeze(0) + delta, identity.unsqueeze(0)), dim=0)

    def forward(self, tags: Tensor, actions: Tensor) -> Tensor:
        matrices = self.matrices()[actions.long()]
        return torch.einsum("b...j,bkj->b...k", tags, matrices)


class FiniteActionMemory(nn.Module):
    """Actual previous-action history or learned landmark-relative tags."""

    def __init__(self, cfg):
        super().__init__()
        self.mode = cfg.ca3_action_memory
        self.n_dg = int(cfg.Hippo_n_feature)
        self.repeat = int(cfg.Hippo_R)
        self.expanded = self.repeat + int(cfg.Hippo_L) - 1
        self.action_count = discrete_action_count(cfg)
        self.tag_dim = int(getattr(cfg, "ca3_action_memory_tag_dim", 4))
        self.state_size = action_memory_size(cfg)
        self.feature_size = self.n_dg * self.tag_dim if self.mode in ("per_action", "shared") else self.state_size
        self.transport = None
        if self.mode in ("per_action", "shared"):
            self.transport = LowRankActionTransport(
                self.tag_dim, int(cfg.ca3_action_memory_rank), self.action_count, self.mode
            )
        initial = torch.zeros(self.tag_dim)
        initial[0] = 1.0
        self.register_buffer("initial_tag", initial)

    def action_onehot(self, actions: Tensor, reference: Tensor) -> Tensor:
        actions = actions.long()
        if bool(((actions < 0) | (actions > self.action_count)).any()):
            raise ValueError("Action must be a factual ID or the reset sentinel action_count")
        encoded = F.one_hot(actions.clamp_max(self.action_count - 1), self.action_count).to(reference)
        return encoded * actions.ne(self.action_count).unsqueeze(-1)

    def transport_and_shift(self, state: Tensor, actions: Tensor) -> Tensor:
        """Advance a candidate action before seeing/injecting its outcome."""
        encoded = self.action_onehot(actions, state)
        if self.mode == "scalar":
            return state
        if self.mode == "parallel":
            history = state.reshape(-1, self.expanded, self.action_count)
            return torch.cat((history[:, 1:], encoded[:, None]), dim=1).flatten(1)
        tags = state.reshape(-1, self.n_dg, self.expanded, self.tag_dim)
        shifted = torch.cat((torch.zeros_like(tags[:, :, :1]), tags[:, :, :-1]), dim=2)
        return self.transport(shifted, actions).flatten(1)

    def inject(self, shifted_state: Tensor, dg: Tensor) -> Tensor:
        if self.transport is None:
            return shifted_state
        tags = shifted_state.reshape(-1, self.n_dg, self.expanded, self.tag_dim)
        injection = dg[:, :, None, None] * self.initial_tag
        injection = injection.expand(-1, -1, self.repeat, -1)
        injection = F.pad(injection, (0, 0, 0, self.expanded - self.repeat))
        return (tags + injection).flatten(1)

    def advance(self, state: Tensor, dg: Tensor, previous_action: Tensor) -> Tensor:
        reset = previous_action.long().eq(self.action_count)
        state = torch.where(reset[:, None], torch.zeros_like(state), state)
        return self.inject(self.transport_and_shift(state, previous_action), dg)

    def features(self, state: Tensor) -> Tensor:
        if self.transport is None:
            return state
        tags = state.reshape(-1, self.n_dg, self.expanded, self.tag_dim)
        return (tags.sum(dim=2) / float(self.repeat)).flatten(1)


class ActionMemoryPrediction(nn.Module):
    """Affine or one-hidden-layer DG/bypass readout with one-step supervision.

    All variants receive current bypass and candidate-action one-hot. Memory is
    advanced by that candidate before the head reads it. The target observation
    enters neither the shift nor the head. Outputs stay unconstrained for the
    affine-readout comparison. Imagined DG is rectified only when assimilated.
    """

    def __init__(self, memory: FiniteActionMemory, bypass_size: int, hidden_size: int):
        super().__init__()
        self.n_dg, self.bypass_size = memory.n_dg, bypass_size
        size = memory.n_dg * memory.expanded + memory.feature_size + bypass_size + memory.action_count
        target_size = memory.n_dg + bypass_size
        self.network = (
            nn.Sequential(nn.Linear(size, hidden_size), nn.ReLU(), nn.Linear(hidden_size, target_size))
            if hidden_size else nn.Linear(size, target_size)
        )
        for module in self.network.modules():
            module._intrmotiv_preserve_initialization = True

    def forward(self, memory: FiniteActionMemory, scalar: Tensor, state: Tensor, bypass: Tensor, actions: Tensor):
        shifted_scalar = advance_scalar_ca3(scalar, torch.zeros_like(scalar[..., 0]), memory.repeat)
        shifted_memory = memory.transport_and_shift(state, actions)
        features = torch.cat(
            (shifted_scalar.flatten(1), memory.features(shifted_memory), bypass, memory.action_onehot(actions, bypass)),
            dim=-1,
        )
        prediction = self.network(features)
        return prediction[:, :self.n_dg], prediction[:, self.n_dg:], shifted_scalar, shifted_memory

    def imagine(self, memory: FiniteActionMemory, scalar: Tensor, state: Tensor, bypass: Tensor, actions: Tensor):
        """Recursive open-loop sensory/worker-state predictions [B,T,...]."""
        dg_predictions, bypass_predictions, scalar_states, memory_states = [], [], [], []
        for step in range(actions.size(1)):
            dg, bypass, scalar, state = self(memory, scalar, state, bypass, actions[:, step])
            dg_predictions.append(dg)
            bypass_predictions.append(bypass)
            injected = F.pad(dg.clamp_min(0)[:, :, None].expand(-1, -1, memory.repeat),
                             (0, memory.expanded - memory.repeat))
            scalar = scalar + injected
            state = memory.inject(state, dg.clamp_min(0))
            scalar_states.append(scalar)
            memory_states.append(state)
        return tuple(torch.stack(values, dim=1) for values in
                     (dg_predictions, bypass_predictions, scalar_states, memory_states))


def action_memory_prediction_loss(core, core_outputs, head_outputs, rnn_states, actions, valids, dones, recurrence):
    """Differentiable factual replay with detached observations and TBPTT state.

    Stored initial states are numerical boundary conditions. Interior memory
    states are recomputed under current maps, so gradients reach every causal
    transition within the learner sequence. A done/invalid gap ends that graph.
    The label for action a_t is observation t+1, never observation t.
    """
    memory, predictor = core.action_memory, core.action_memory_prediction
    batch = core_outputs.size(0) // recurrence
    scalar = core_outputs[:, :core.core_output_size].detach().reshape(
        batch, recurrence, memory.n_dg, memory.expanded
    )
    head = head_outputs.detach().reshape(batch, recurrence, -1)
    stored = core.action_state(rnn_states.detach()).reshape(batch, recurrence, memory.state_size)
    action_ids = actions.reshape(batch, recurrence, -1)[..., 0].long()
    previous_action = head[..., -1].long()
    valid = valids.reshape(batch, recurrence).bool()
    done = dones.reshape(batch, recurrence).bool()
    state = stored[:, 0]
    states = []
    for step in range(recurrence):
        if step:
            continuity = valid[:, step - 1] & ~done[:, step - 1]
            # Match Sample Factory's packed-sequence reset, including invalid
            # policy-lag rows. Only the rollout's first state is carried in.
            state = torch.where(continuity[:, None], state, torch.zeros_like(state))
        state = memory.advance(state, scalar[:, step, :, 0], previous_action[:, step])
        states.append(state)
    states = torch.stack(states, dim=1)
    pair_valid = valid[:, :-1] & valid[:, 1:] & ~done[:, :-1]
    source, time = torch.where(pair_valid)
    zero = sum(parameter.sum() for parameter in predictor.parameters()) * 0.0
    names = ("dg_loss", "active_loss", "zero_loss", "bypass_loss", "valid_targets", "active_fraction",
             "zero_baseline", "persistence_baseline", "frequency_baseline", "state_shuffle_delta",
             "action_shuffle_delta", "action_shuffle_changed_fraction", "action_support_min", "replay_max_error")
    stats = {name: zero.detach() for name in names}
    if not source.numel():
        return zero, stats
    current_scalar = scalar[source, time]
    current_state = states[source, time]
    bypass = head[source, time, memory.n_dg:memory.n_dg + predictor.bypass_size]
    candidate = action_ids[source, time]
    if not torch.equal(previous_action[source, time + 1], candidate):
        raise RuntimeError("Causal prediction requires next observation's previous action to equal action[t]")
    target = scalar[source, time + 1, :, 0]
    target_bypass = head[source, time + 1, memory.n_dg:memory.n_dg + predictor.bypass_size]
    predicted_dg, predicted_bypass, _, _ = predictor(memory, current_scalar, current_state, bypass, candidate)
    active_coeff = float(getattr(core.cfg, "ca3_state_readout_active_coeff", 1.0))
    zero_coeff = float(getattr(core.cfg, "ca3_state_readout_zero_coeff", 0.1))
    dg_loss, active_loss, zero_loss = _stratified_smooth_l1(predicted_dg, target, active_coeff, zero_coeff)
    bypass_loss = F.smooth_l1_loss(predicted_bypass, target_bypass) if predictor.bypass_size else zero
    loss = dg_loss + float(getattr(core.cfg, "ca3_action_memory_bypass_coeff", 1.0)) * bypass_loss
    with torch.no_grad():
        def dg_error(prediction):
            return _stratified_smooth_l1(prediction, target, active_coeff, zero_coeff)[0]

        permutation = torch.arange(source.numel(), device=source.device).roll(max(1, source.numel() // 2))
        state_shuffled = predictor(memory, current_scalar[permutation], current_state[permutation],
                                   bypass[permutation], candidate)[0]
        # Rotating temporal rows can reproduce a periodic action schedule.
        # Sort by ID first so the same marginal support is genuinely reassigned.
        action_order = torch.argsort(candidate)
        action_permutation = torch.empty_like(action_order)
        action_permutation[action_order] = action_order.roll(max(1, source.numel() // 2))
        shuffled_actions = candidate[action_permutation]
        action_shuffled = predictor(memory, current_scalar, current_state, bypass, shuffled_actions)[0]
        # Numerical replay parity is checked against the next behavior-state
        # boundary. PPO actor lag can cause a nonzero difference after updates.
        expected = stored[source, time + 1]
        replay_error = (current_state.detach() - expected).abs().max() if memory.state_size else zero
        stats.update(
            dg_loss=dg_loss.detach(), active_loss=active_loss.detach(), zero_loss=zero_loss.detach(),
            bypass_loss=bypass_loss.detach(), valid_targets=loss.new_tensor(float(source.numel())),
            active_fraction=target.gt(0).float().mean(), zero_baseline=dg_error(torch.zeros_like(target)),
            persistence_baseline=dg_error(current_scalar[..., 0]),
            frequency_baseline=dg_error(target.mean(0, keepdim=True).expand_as(target)),
            state_shuffle_delta=dg_error(state_shuffled) - dg_loss.detach(),
            action_shuffle_delta=dg_error(action_shuffled) - dg_loss.detach(),
            action_shuffle_changed_fraction=shuffled_actions.ne(candidate).float().mean(),
            action_support_min=torch.bincount(candidate, minlength=memory.action_count).min().float(),
            replay_max_error=replay_error,
        )
    return loss, stats
