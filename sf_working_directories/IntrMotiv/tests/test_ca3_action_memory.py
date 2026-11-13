from types import SimpleNamespace

import pytest
import torch
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from sample_factory.algo.learning.rnn_utils import build_core_out_from_seq, build_rnn_inputs
from sf_working_directories.IntrMotiv.dmlab.ca3_action_core import ActionMemoryCore
from sf_working_directories.IntrMotiv.dmlab.ca3_action_memory import (
    ActionMemoryPrediction, FiniteActionMemory, LowRankActionTransport,
    action_memory_prediction_loss, advance_scalar_ca3,
)
from sf_working_directories.IntrMotiv.dmlab.custom_core import SimpleSequenceWithBypassCore


def config(mode="per_action", rank=2, hidden=0, hrl=False):
    return SimpleNamespace(
        ca3_action_memory=mode, ca3_action_memory_rank=rank, ca3_action_memory_tag_dim=4,
        ca3_action_memory_hidden_size=hidden, ca3_action_memory_bypass_coeff=1.0,
        Hippo_R=2, Hippo_L=3, Hippo_n_feature=3, dmlab_reduced_action_set=True,
        hrl_controllable_graph=hrl, hrl_graph_memory="policy_buffer", hrl_target_timing="immediate",
        hrl_manager_mode="visit_direct", dg_context_feedback="none", dg_orthogonal_recruitment=False,
        seed=12,
    )


@pytest.mark.parametrize("mode,rank", [("per_action", 1), ("per_action", 2), ("shared", 1)])
def test_full_age_recurrence_matches_independent_overlapping_event_contributions(mode, rank):
    torch.manual_seed(5)
    memory = FiniteActionMemory(config(mode, rank)).double()
    state = torch.zeros(2, memory.state_size, dtype=torch.double)
    scalar = torch.zeros(2, 3, memory.expanded, dtype=torch.double)
    events = []
    matrices = memory.transport.matrices().detach()
    for time in range(15):
        dg = torch.rand(2, 3, dtype=torch.double) * (time < 9)
        dg[:, 2] = 0  # Landmark rows must never mix.
        action = torch.tensor([time % 5, (time + 1) % 5])
        previous = state
        original = state.clone()
        state = memory.advance(state, dg, action)
        assert torch.equal(previous, original)
        scalar = advance_scalar_ca3(scalar, dg, memory.repeat)
        events = [(age + 1, torch.einsum("bfj,bkj->bfk", tag, matrices[action])) for age, tag in events]
        events.append((0, dg[:, :, None] * memory.initial_tag))
        reference = torch.zeros(2, 3, memory.expanded, 4, dtype=torch.double)
        for age, tag in events:
            for slot in range(age, min(age + memory.repeat, memory.expanded)):
                reference[:, :, slot] += tag
        torch.testing.assert_close(state.reshape_as(reference), reference, rtol=1e-12, atol=1e-12)
        assert state.reshape_as(reference)[:, 2].eq(0).all()
    assert state.eq(0).all()  # All actual writes have fully expired.
    assert scalar.eq(0).all()


def test_parallel_history_expiry_and_reset_sentinel():
    memory = FiniteActionMemory(config("parallel"))
    state = torch.zeros(1, memory.state_size)
    dg = torch.ones(1, 3)
    for action in [0, 1, 2, 3, 4]:
        original = state.clone()
        state = memory.advance(state, dg, torch.tensor([action]))
        assert original.data_ptr() != state.data_ptr()
    assert state.reshape(1, 4, 5).argmax(-1).tolist() == [[1, 2, 3, 4]]
    state = memory.advance(state, dg, torch.tensor([5]))
    assert state.eq(0).all()
    with pytest.raises(ValueError, match="reset sentinel"):
        memory.advance(state, dg, torch.tensor([-1]))


def test_shared_rank_one_commutes_and_per_action_rank_one_can_encode_order():
    torch.manual_seed(8)
    shared = LowRankActionTransport(4, 1, 5, "shared").double().matrices()
    torch.testing.assert_close(shared[0] @ shared[1], shared[1] @ shared[0], rtol=1e-12, atol=1e-12)
    separate = LowRankActionTransport(4, 1, 5, "per_action").matrices()
    assert not torch.allclose(separate[0] @ separate[1], separate[1] @ separate[0])
    assert torch.equal(separate[-1], torch.eye(4))


@pytest.mark.parametrize("mode", ["scalar", "parallel", "per_action", "shared"])
def test_actor_packed_replay_scalar_and_goal_descriptor_parity(mode):
    torch.manual_seed(12)
    cfg = config(mode, 1, hrl=True)
    base = SimpleSequenceWithBypassCore(cfg, 5)
    core = ActionMemoryCore(cfg, 6)
    head = torch.rand(7, 3, 6)
    head[..., -1] = torch.arange(7).remainder(5)[:, None]
    head[0, :, -1] = 5
    lengths = torch.tensor([4, 7, 2])
    state = torch.zeros(3, core.total_state_size)
    base_state = torch.zeros(3, base.total_state_size)
    expected_outputs, final_states = [], []
    for step in range(7):
        output, state = core(head[step], state)
        base_output, base_state = base(head[step, :, :-1], base_state)
        assert torch.equal(output[:, :base.target_condition_start], base_output[:, :base.target_condition_start])
        assert torch.equal(output[:, core.target_condition_start:], base_output[:, base.target_condition_start:])
        assert torch.equal(state[:, -1], base_state[:, -1])
        expected_outputs.append(output)
        final_states.append(state)
    packed = pack_padded_sequence(head, lengths, enforce_sorted=False)
    output, final = core(packed, torch.zeros(3, core.total_state_size))
    unpacked, _ = pad_packed_sequence(output)
    expected = torch.stack(expected_outputs)
    for index, length in enumerate(lengths):
        torch.testing.assert_close(unpacked[:length, index], expected[:length, index])
        torch.testing.assert_close(final[index], final_states[length - 1][index])
    assert output.data.size(-1) == core.get_out_size()
    assert final.size(-1) == core.total_state_size


def factual_rollout(core, recurrence=9, batch=2):
    torch.manual_seed(71)
    head = torch.rand(batch, recurrence, 6)
    actions = torch.arange(batch * recurrence).reshape(batch, recurrence).remainder(5)
    head[:, 0, -1] = 5
    head[:, 1:, -1] = actions[:, :-1]
    state = torch.zeros(batch, core.total_state_size)
    states, outputs = [], []
    for step in range(recurrence):
        states.append(state)
        output, state = core(head[:, step], state)
        outputs.append(output)
    return head.flatten(0, 1), torch.stack(outputs, 1).flatten(0, 1), torch.stack(states, 1).flatten(0, 1), actions.flatten()


@pytest.mark.parametrize("mode,rank,hidden", [("scalar", 1, 0), ("parallel", 1, 0), ("parallel", 1, 8),
                                           ("per_action", 1, 0), ("per_action", 2, 0),
                                           ("per_action", 2, 8), ("shared", 1, 0)])
def test_prediction_replays_actual_transitions_and_trains_maps_only_through_auxiliary(mode, rank, hidden):
    core = ActionMemoryCore(config(mode, rank, hidden), 6)
    head, outputs, states, actions = factual_rollout(core)
    head.requires_grad_()
    outputs.requires_grad_()
    states.requires_grad_()
    loss, stats = action_memory_prediction_loss(
        core, outputs, head, states, actions, torch.ones(18, dtype=torch.bool), torch.zeros(18), 9,
    )
    assert stats["valid_targets"] == 16
    assert stats["replay_max_error"] == 0
    assert stats["action_shuffle_changed_fraction"] > 0.5
    loss.backward()
    assert head.grad is None and outputs.grad is None and states.grad is None
    for name, parameter in core.action_memory_prediction.named_parameters():
        assert parameter.grad is not None and parameter.grad.abs().sum() > 0, name
    for name, parameter in core.action_memory.named_parameters():
        assert parameter.grad is not None and parameter.grad.abs().sum() > 0, name


def test_episode_and_invalid_masks_match_sample_factory_packing():
    core = ActionMemoryCore(config(), 6)
    head, _, states, actions = factual_rollout(core)
    done = torch.zeros(18)
    done[3] = 1
    valid = torch.ones(18, dtype=torch.bool)
    valid[12] = False
    head[4, -1] = 5
    packed, initial, inverse = build_rnn_inputs(head, (done.bool() | ~valid).float(), states, 9, 1)
    outputs, _ = core(packed, initial)
    outputs = build_core_out_from_seq(outputs, inverse)
    loss, stats = action_memory_prediction_loss(core, outputs, head, states, actions, valid, done, 9)
    assert stats["valid_targets"] == 13
    assert torch.isfinite(loss)
    loss.backward()
    assert core.action_memory.transport.factor_a.grad.abs().sum() > 0


def test_candidate_prediction_precedes_injection_and_recursion_predicts_bypass():
    memory = FiniteActionMemory(config())
    predictor = ActionMemoryPrediction(memory, 2, 0)
    scalar = torch.rand(2, 3, 4)
    state = torch.rand(2, memory.state_size)
    bypass = torch.rand(2, 2)
    originals = [item.clone() for item in (scalar, state, bypass)]
    actions = torch.tensor([[0, 1, 2], [3, 4, 0]])
    dg, next_bypass, shifted_scalar, shifted_state = predictor(memory, scalar, state, bypass, actions[:, 0])
    assert shifted_scalar[..., 0].eq(0).all()
    assert shifted_state.reshape(2, 3, 4, 4)[:, :, 0].eq(0).all()
    imagined = predictor.imagine(memory, scalar, state, bypass, actions)
    torch.testing.assert_close(imagined[0][:, 0], dg)
    torch.testing.assert_close(imagined[1][:, 0], next_bypass)
    torch.testing.assert_close(imagined[2][:, 0, :, 0], dg.clamp_min(0))
    assert imagined[1].shape == (2, 3, 2)
    for original, value in zip(originals, (scalar, state, bypass)):
        assert torch.equal(original, value)


def test_unequal_packed_exogenous_commands_are_preserved():
    core = ActionMemoryCore(config(hrl=True), 6)
    head = torch.rand(5, 2, 6)
    head[..., -1] = 0
    lengths = [3, 5]
    commands = torch.zeros(5, 2, 3)
    commands[:, :, 1] = 1
    packed = pack_padded_sequence(head, lengths, enforce_sorted=False)
    output, state = core(packed, torch.zeros(2, core.total_state_size), replay_conditions=commands)
    padded, _ = pad_packed_sequence(output)
    assert torch.equal(padded[:3, 0, -3:], commands[:3, 0])
    assert torch.equal(padded[:, 1, -3:], commands[:, 1])
    assert state[:, -1].eq(2).all()


@pytest.mark.parametrize("mode", ["scalar", "parallel", "per_action", "shared"])
def test_real_parser_allocates_exact_state_and_preserves_reset_descriptor(tmp_path, mode):
    from sf_working_directories.IntrMotiv.dmlab.train_hipposlam import parse_dmlab_args

    cfg = parse_dmlab_args([
        "--env=openfield_map2_fixed_loc3_fixedlength_noreward", "--experiment=action_memory_test",
        f"--train_dir={tmp_path}", "--device=cpu", "--core_name=BypassSS", "--Hippo_n_feature=3",
        "--Hippo_R=2", "--Hippo_L=3", "--depth_sensor=True", "--rnn_size=0",
        "--dmlab_reduced_action_set=True", f"--ca3_action_memory={mode}",
        "--hrl_controllable_graph=True", "--hrl_graph_memory=policy_buffer", "--hrl_target_timing=immediate",
        "--hrl_goal_conditioning=target_id_film", "--ca3_action_memory_rank=1",
    ])
    core = ActionMemoryCore(cfg, 3 + 13 + 1)
    assert cfg.rnn_size == core.total_state_size
    assert cfg.rnn_persistent_state_size == 1


def test_real_actor_freezes_dg_and_bn_routes_prediction_gradients_and_scalar_policy_parity(tmp_path, monkeypatch):
    from contextlib import nullcontext

    import gymnasium as gym
    import numpy as np

    from sample_factory.algo.utils.model_context import global_model_factory, reset_global_model_context
    from sample_factory.algo.utils.tensor_dict import TensorDict
    from sample_factory.utils.attr_dict import AttrDict
    from sf_working_directories.IntrMotiv.dmlab import custom_encoder
    from sf_working_directories.IntrMotiv.dmlab.custom_actor_critic import make_hipposlam_actor_critic
    from sf_working_directories.IntrMotiv.dmlab.custom_core import make_hipposlam_core
    from sf_working_directories.IntrMotiv.dmlab.custom_decoder import make_hipposlam_decoder
    from sf_working_directories.IntrMotiv.dmlab.custom_learner import DistanceLearnerReward
    from sf_working_directories.IntrMotiv.dmlab.train_hipposlam import parse_dmlab_args

    # Keep the genuine architecture/initialization request, use local weights
    # in this unit test. Remote qualification loads the actual pretrained trunk.
    resnet18 = custom_encoder.models.resnet18
    requested = []

    def local_weights(*, weights=None):
        requested.append(weights)
        return resnet18(weights=None)

    monkeypatch.setattr(custom_encoder.models, "resnet18", local_weights)
    reset_global_model_context()
    factory = global_model_factory()
    factory.register_encoder_factory(custom_encoder.make_hipposlam_encoder)
    factory.register_model_core_factory(make_hipposlam_core)
    factory.register_decoder_factory(make_hipposlam_decoder)
    actors = []
    for mode in ("off", "scalar", "per_action"):
        cfg = parse_dmlab_args([
            "--env=openfield_map2_fixed_loc3_fixedlength_noreward", "--experiment=action_actor_test",
            f"--train_dir={tmp_path}", "--device=cpu", "--core_name=BypassSS", "--Hippo_n_feature=3",
            "--Hippo_R=2", "--Hippo_L=3", "--depth_sensor=True", "--rnn_size=0",
            "--dmlab_reduced_action_set=True", f"--ca3_action_memory={mode}",
            "--hrl_controllable_graph=True", "--hrl_graph_memory=policy_buffer", "--hrl_target_timing=immediate",
            "--hrl_goal_conditioning=target_id_film", "--ca3_action_memory_rank=2",
            "--ca3_action_memory_hidden_size=0", "--DG_name=batchnorm_relu", "--DG_BN_intercept=0.0",
            "--encoder_conv_architecture=layer2_resnet18", "--with_number_instruction=True",
            "--transfer_freeze_dg=True", "--transfer_calibrate_frozen_dg=False", "--encoder_grad_coeff=0.0",
            "--extra_encoder_losses=False", "--normalize_input=False", "--seed=8",
            "--online_spatial_telemetry=False",
        ])
        space = gym.spaces.Dict({
            "obs": gym.spaces.Box(0, 255, (4, cfg.res_h, cfg.res_w), dtype=np.uint8),
            "INSTR": gym.spaces.Box(0, 255, (1,), dtype=np.int32),
            "prev_action": gym.spaces.Box(0, 5, (1,), dtype=np.int32),
        })
        torch.manual_seed(8)
        actor = make_hipposlam_actor_critic(cfg, space, gym.spaces.Discrete(5))
        freeze = SimpleNamespace(cfg=cfg, actor_critic=actor)
        DistanceLearnerReward._apply_transfer_freeze(freeze)
        actor.train()
        actors.append(actor)
    assert requested == [custom_encoder.models.ResNet18_Weights.IMAGENET1K_V1] * 3
    for module in ("decoder", "action_parameterization", "critic_linear"):
        for key, value in getattr(actors[0], module).state_dict().items():
            assert torch.equal(value, getattr(actors[1], module).state_dict()[key]), (module, key)

    actor = actors[2]
    core = actor.core
    projection = actor.encoder.DG_projection
    with torch.no_grad():
        projection.batchnorm1d.running_mean.fill_(-10.0)  # Non-silent artificial fixed identities.
    frozen = {key: value.clone() for key, value in actor.encoder.state_dict().items()}
    assert not actor.encoder.basic_encoder.features.training
    assert not any(parameter.requires_grad for parameter in projection.parameters())
    recurrence = 6
    observations = TensorDict({
        "obs": torch.rand(recurrence * 2, 4, actor.cfg.res_h, actor.cfg.res_w),
        "INSTR": torch.ones(recurrence * 2, 1, dtype=torch.int64),
        "prev_action": torch.tensor([5, 0, 1, 2, 3, 4] * 2)[:, None],
    })
    with projection.running_stats_update(True):
        head = actor.forward_head(observations)
    with torch.no_grad():
        visual = actor.encoder.projection_input(observations)
        alone = projection(visual[:1])
        mixed = projection(torch.cat((visual[:1], visual[1:] * 3.0), dim=0))[:1]
        torch.testing.assert_close(alone, mixed, rtol=1e-5, atol=1e-5)
    assert head.size(-1) == 3 + 13 + 1
    states, outputs = [], []
    state = torch.zeros(2, core.total_state_size)
    sequence = head.reshape(2, recurrence, -1)
    for step in range(recurrence):
        states.append(state)
        output, state = actor.forward_core(sequence[:, step], state)
        outputs.append(output)
    output = torch.stack(outputs, 1).flatten(0, 1)
    state_history = torch.stack(states, 1).flatten(0, 1)
    actor.forward_tail(output, values_only=True, sample_actions=False)["values"].sum().backward()
    assert all(parameter.grad is None for parameter in core.action_memory.parameters())
    assert actor.decoder.state_layer[0].weight.grad.abs().sum() > 0
    actor.zero_grad(set_to_none=True)
    zero = output.sum() * 0.0
    learner = SimpleNamespace(
        cfg=actor.cfg, actor_critic=actor, timing=SimpleNamespace(add_time=lambda name: nullcontext()),
        _encoder_loss=lambda *args: zero, _l1_loss=lambda *args: zero,
        _population_usage_loss=lambda *args: (zero,) * 4,
        _anti_collapse_losses=lambda *args: (zero, zero, zero, zero, [zero] * 6),
    )
    mb = AttrDict(
        rnn_states=state_history, actions=torch.tensor([0, 1, 2, 3, 4, 0] * 2),
        dones=torch.zeros(12), rewards=torch.zeros(12), encoder_credit_activation_mask=torch.ones(12, 3, dtype=torch.bool),
        rewards_encoder=torch.zeros(12, 3), encoder_dominant_activation_mask=torch.ones(12, 3, dtype=torch.bool),
    )
    statistics = {}
    fresh = AttrDict(core_outputs=output, head_outputs=head, minibatch_size=12)
    loss = DistanceLearnerReward._calculate_fresh_encoder_loss(
        learner, fresh, mb, torch.ones(12, dtype=torch.bool), 0, recurrence, statistics,
    )
    before = core.action_memory.transport.factor_a.detach().clone()
    optimizer = torch.optim.Adam(actor.parameters(), lr=0.001)
    loss.backward()
    assert core.action_memory.transport.factor_a.grad.abs().sum() > 0
    optimizer.step()
    assert not torch.equal(before, core.action_memory.transport.factor_a)
    for key, value in frozen.items():
        assert torch.equal(value, actor.encoder.state_dict()[key]), key
    assert statistics["ca3_action_memory_valid_targets"] == 10
