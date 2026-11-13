import sys
from multiprocessing.context import BaseContext
from pathlib import Path
from typing import Optional

from tensorboardX import SummaryWriter

from sample_factory.algo.runners.runner import AlgoObserver, Runner
from sample_factory.algo.utils.misc import TRAIN_STATS, ExperimentStatus
from sample_factory.algo.utils.model_context import global_learner_factory, global_model_factory
from sample_factory.algo.utils.multiprocessing_utils import get_mp_ctx
from sample_factory.cfg.arguments import parse_full_cfg, parse_sf_args
from sample_factory.envs.env_utils import register_env
from sample_factory.train import make_runner
from sample_factory.utils.typing import Config, Env, PolicyID
from sample_factory.utils.utils import experiment_dir
from sf_working_directories.IntrMotiv.dmlab.custom_actor_critic import make_hipposlam_actor_critic

# from sf_working_directories.sf_examples.dmlab.dmlab_model import make_dmlab_encoder
from sf_working_directories.IntrMotiv.dmlab.custom_core import make_hipposlam_core
from sf_working_directories.IntrMotiv.dmlab.custom_decoder import make_hipposlam_decoder
from sf_working_directories.IntrMotiv.dmlab.custom_encoder import make_hipposlam_encoder
from sf_working_directories.IntrMotiv.dmlab.custom_learner import make_hipposlam_learner
from sf_working_directories.IntrMotiv.dmlab.custom_params import add_hipposlam_env_args, hipposlam_override_defaults
from sf_working_directories.IntrMotiv.dmlab.dmlab_env import (
    DMLAB_ENVS,
    dmlab_extra_episodic_stats_processing,
    dmlab_extra_summaries,
    list_all_levels_for_experiment,
    make_dmlab_env,
)
from sf_working_directories.IntrMotiv.dmlab.dmlab_level_cache import DmlabLevelCaches, make_dmlab_caches
from sf_working_directories.IntrMotiv.dmlab.dmlab_params import add_dmlab_env_args, dmlab_override_defaults
from sf_working_directories.IntrMotiv.dmlab.hrl_controllable_graph import (
    hrl_option_state_size,
    hrl_persistent_state_size,
    hrl_state_size,
)
from sf_working_directories.IntrMotiv.dmlab.reward_summaries import write_intrmotiv_summaries
from sf_working_directories.IntrMotiv.dmlab.topological_frontier import (
    ACTION_FEATURE_SIZE,
    GEOMETRY_POLICY_SIZE,
    topological_state_size,
)


class DmlabEnvWithCache:
    def __init__(self, level_caches: Optional[DmlabLevelCaches] = None):
        self.caches = level_caches

    def make_env(self, env_name, cfg, env_config, render_mode) -> Env:
        return make_dmlab_env(env_name, cfg, env_config, render_mode, self.caches)


def register_dmlab_envs(level_caches: Optional[DmlabLevelCaches] = None):
    env_factory = DmlabEnvWithCache(level_caches)
    for env in DMLAB_ENVS:
        register_env(env.name, env_factory.make_env)


def register_dmlab_components(level_caches: Optional[DmlabLevelCaches] = None):
    register_dmlab_envs(level_caches)
    global_model_factory().register_encoder_factory(make_hipposlam_encoder)
    global_model_factory().register_model_core_factory(make_hipposlam_core)
    global_model_factory().register_decoder_factory(make_hipposlam_decoder)

    global_model_factory().register_actor_critic_factory(make_hipposlam_actor_critic)

    global_learner_factory().register_learner_factory(make_hipposlam_learner)


class DmlabExtraSummariesObserver(AlgoObserver):
    def extra_summaries(self, runner: Runner, policy_id: PolicyID, writer: SummaryWriter, env_steps: int) -> None:
        dmlab_extra_summaries(runner, policy_id, writer, env_steps)


def register_msg_handlers(cfg: Config, runner: Runner):
    # Handle IntrMotiv stats first so it can route them outside train/ before
    # Sample Factory's generic handler writes the remaining framework metrics.
    runner.policy_msg_handlers.setdefault(TRAIN_STATS, []).insert(0, write_intrmotiv_summaries)
    if cfg.env == "dmlab_30":
        # extra functions to calculate human-normalized score etc.
        runner.register_episodic_stats_handler(dmlab_extra_episodic_stats_processing)
        runner.register_observer(DmlabExtraSummariesObserver())


def initialize_level_cache(cfg: Config, mp_ctx: BaseContext) -> Optional[DmlabLevelCaches]:
    if not cfg.dmlab_use_level_cache:
        return None

    env_name = cfg.env
    num_policies = cfg.num_policies if hasattr(cfg, "num_policies") else 1
    all_levels = list_all_levels_for_experiment(env_name)
    level_cache_dir = cfg.dmlab_level_cache_path
    caches = make_dmlab_caches(experiment_dir(cfg), all_levels, num_policies, level_cache_dir, mp_ctx)
    return caches


def configure_layer2_lstm_baseline(cfg):
    """Select a matched sparse/dense DG projection before model sizing.

    Both arms keep the fixed visual trunk, map cue, depth bypass, and projection
    width. The sole representation difference is the DG output activation.
    """
    mode = getattr(cfg, "layer2_lstm_baseline", "off")
    if mode == "off":
        return
    if mode not in ("sparse", "dense"):
        raise ValueError(f"Unknown layer2_lstm_baseline={mode}")

    # These legacy defaults belong to IntrMotiv's auxiliary learner and DG
    # telemetry. Disable them for a fresh baseline, but reject explicit use.
    for name in ("distance_learning", "online_spatial_telemetry"):
        if name in cfg.cli_args and bool(getattr(cfg, name)):
            raise ValueError(f"layer2_lstm_baseline requires {name}=False")
        setattr(cfg, name, False)

    required = {
        "distance_learning": False,
        "rec_distances": False,
        "use_internal": False,
        "use_external": True,
        "double_value": False,
        "online_spatial_telemetry": False,
        "hrl_controllable_graph": False,
        "fixed_task_conditioning": False,
        "dg_orthogonal_recruitment": False,
        "hrl_action_path_integration": False,
        "hrl_motion_policy_input": False,
        "hrl_behavior_mode_condition": False,
        "controller_her": False,
        "transfer_freeze_dg": False,
        "transfer_freeze_worker": False,
        "iterative_update": False,
        "actor_critic_share_weights": True,
    }
    for name, expected in required.items():
        if bool(getattr(cfg, name, expected)) != expected:
            raise ValueError(f"layer2_lstm_baseline requires {name}={expected}")
    inactive = {
        "intrinsic_goal_mode": "none",
        "dg_ca3_reentry_inhibition": "none",
        "dg_context_feedback": "none",
        "dg_goal_input": "none",
        "decoder_reward_gate": "none",
        "dg_transition_prediction": "none",
        "ca3_state_readout_mode": "off",
        "ca3_graph_anchor_mode": "off",
        "hrl_goal_conditioning": "legacy",
        "hrl_exploration_policy": "shared",
        "hrl_manager_mode": "visit_direct",
        "hrl_landmark_geometry": "none",
        "controller_learning": "ppo",
        "transfer_scope": "none",
    }
    for name, expected in inactive.items():
        if getattr(cfg, name, expected) != expected:
            raise ValueError(f"layer2_lstm_baseline requires {name}={expected}")
    if getattr(cfg, "advantage_reward_source", None) not in (None, "external"):
        raise ValueError("layer2_lstm_baseline requires advantage_reward_source=external")
    if getattr(cfg, "DG_name", None) not in (None, "batchnorm_relu"):
        raise ValueError("layer2_lstm_baseline requires DG_name=batchnorm_relu")
    for name in ("DG_lr", "DG_temperature", "DG_batch_q", "DG_softmax"):
        if getattr(cfg, name, None):
            raise ValueError(f"layer2_lstm_baseline requires {name} to be unset")
    if getattr(cfg, "dg_batchnorm_semantics", "legacy_batch") != "legacy_batch":
        raise ValueError("layer2_lstm_baseline requires dg_batchnorm_semantics=legacy_batch with DefaultLearner")
    if mode == "sparse" and float(getattr(cfg, "DG_BN_intercept", 2.0)) <= 0:
        raise ValueError("sparse layer2_lstm_baseline requires a positive DG_BN_intercept")

    # Architecture-specific settings may be inherited from a CA3 study. The
    # baseline switch owns these values; all task and rollout settings remain.
    cfg.encoder_conv_architecture = "layer2_resnet18"
    cfg.encoder_name = None
    cfg.DG_name = "batchnorm_relu"
    cfg.core_name = "LstmDGBypass"
    cfg.use_rnn = True
    cfg.rnn_type = "lstm"
    cfg.ppo_dg_gradient = "joint"
    cfg.extra_encoder_losses = False
    cfg.advantage_reward_source = "external"
    requested_size = int(getattr(cfg, "rnn_size", 256))
    if requested_size == 0:
        requested_size = 256
    if requested_size < 1:
        raise ValueError("layer2_lstm_baseline requires positive rnn_size (or 0 for 256)")
    cfg.rnn_size = requested_size
    cfg.cli_args["rnn_size"] = requested_size
    for name in (
        "encoder_conv_architecture",
        "encoder_name",
        "DG_name",
        "core_name",
        "use_rnn",
        "rnn_type",
        "ppo_dg_gradient",
        "extra_encoder_losses",
        "advantage_reward_source",
        "distance_learning",
        "online_spatial_telemetry",
    ):
        if name in cfg.cli_args:
            cfg.cli_args[name] = getattr(cfg, name)


def maybe_overwrite_rnn_size(cfg):
    if getattr(cfg, "extra_decoder_loss", False):
        raise ValueError(
            "extra_decoder_loss is disabled: its historical objective had the wrong sign and must be repaired "
            "and validated before use"
        )
    if getattr(cfg, "with_pbt", False) and getattr(cfg, "pbt_target_objective", "") == "distance_metric":
        raise ValueError(
            "distance_metric is an internal temporal statistic, not a valid PBT objective; "
            "use intrmotiv_pbt_objective or an external exploration metric"
        )

    cfg.extra_policy_output_shapes = (
        (("dg_activity", [int(cfg.Hippo_n_feature)]),) if getattr(cfg, "online_spatial_telemetry", False) else ()
    )
    cfg.wandb_step_metric_namespaces = ("intrmotiv",)
    cfg.head_l1_size = int(cfg.Hippo_n_feature)

    # Sample Factory's LSTM size is a trainable hidden width, whereas the
    # BypassSS value below is a serialized CA3 state layout. Never conflate them.
    if getattr(cfg, "layer2_lstm_baseline", "off") != "off":
        cfg.rnn_persistent_state_size = 0
        return

    readout_mode = getattr(cfg, "ca3_state_readout_mode", "off")
    action_memory = getattr(cfg, "ca3_action_memory", "off")
    if action_memory != "off":
        required = {
            "core_name": "BypassSS", "controller_learning": "ppo", "dg_context_feedback": "none",
            "dg_goal_input": "none", "intrinsic_goal_mode": "none", "dg_ca3_reentry_inhibition": "none",
            "ca3_state_readout_mode": "off", "ppo_dg_gradient": "stop",
        }
        for name, expected in required.items():
            if getattr(cfg, name, expected) != expected:
                raise ValueError(f"ca3_action_memory requires {name}={expected} for its canonical replay layout")
        if getattr(cfg, "dg_orthogonal_recruitment", False):
            raise ValueError("Action tags require fixed landmark identities during qualification")
        if int(cfg.recurrence) < 2:
            raise ValueError("Action sensory prediction requires recurrence >= 2")
        if not 1 <= int(cfg.ca3_action_memory_rank) <= int(cfg.ca3_action_memory_tag_dim):
            raise ValueError("Action transport requires 1 <= rank <= tag_dim")
        if int(cfg.ca3_action_memory_hidden_size) < 0:
            raise ValueError("Prediction hidden size must be nonnegative, with zero selecting an affine head")
        if float(cfg.ca3_action_memory_loss_coeff) < 0 or float(cfg.ca3_action_memory_bypass_coeff) < 0:
            raise ValueError("Action-memory objective coefficients must be nonnegative")
    goal_mode = getattr(cfg, "ca3_worker_goal_mode", "target_id")
    anchor_mode = getattr(cfg, "ca3_graph_anchor_mode", "off")
    if readout_mode != "off":
        if getattr(cfg, "core_name", "BypassSS") != "BypassSS":
            raise ValueError("CA3 predictive readout requires core_name=BypassSS")
        if int(cfg.ca3_state_readout_dim) <= 0 or int(cfg.ca3_state_readout_horizon) <= 0:
            raise ValueError("CA3 readout dimension and horizon must be positive")
        if int(cfg.ca3_state_readout_horizon) >= int(cfg.recurrence):
            raise ValueError("CA3 prediction horizon must be smaller than recurrence")
        if not 0.0 < float(cfg.ca3_state_readout_lr_scale) <= 1.0:
            raise ValueError("CA3 readout LR scale must be in (0, 1]")
        if float(cfg.ca3_state_readout_var_coeff) < 0 or float(cfg.ca3_state_readout_cov_coeff) < 0:
            raise ValueError("CA3 readout variance/covariance coefficients must be nonnegative")
    if goal_mode != "target_id" and readout_mode != "worker":
        raise ValueError("Continuous CA3 goals require ca3_state_readout_mode=worker")
    if goal_mode != "target_id" and getattr(cfg, "controller_replay_state", "reconstruct") != "stored":
        raise ValueError("Continuous-goal HER requires stored canonical CA3 endpoints")
    if anchor_mode != "off":
        if readout_mode == "off":
            raise ValueError("Contextual anchors require the predictive CA3 readout")
        if not (
            getattr(cfg, "hrl_controllable_graph", False)
            and getattr(cfg, "hrl_graph_memory", "episode") == "policy_buffer"
            and getattr(cfg, "hrl_target_timing", "delayed") == "immediate"
        ):
            raise ValueError("Contextual anchors require immediate policy-buffer HRL")
        if getattr(cfg, "controller_learning", "ppo") != "ddqn":
            raise ValueError("Contextual anchor maintenance currently requires the stored-DDQN learner")
        if int(cfg.ca3_context_calibration_min_pairs) > int(cfg.ca3_context_calibration_capacity):
            raise ValueError("Calibration min pairs cannot exceed its bounded capacity")
        if not 0.0 <= float(cfg.ca3_context_calibration_quantile) <= 1.0:
            raise ValueError("Calibration quantile must be in [0, 1]")
        if not 0.0 < float(cfg.ca3_graph_anchor_ema_alpha) <= 1.0:
            raise ValueError("EMA anchor alpha must be in (0, 1]")
        if int(cfg.ca3_graph_anchor_ema_min_confirmations) < 1:
            raise ValueError("EMA anchors require at least one confirmation")
        if float(cfg.ca3_graph_anchor_ema_margin) < 0:
            raise ValueError("EMA anchor margin must be nonnegative")
    if getattr(cfg, "ca3_graph_contextual_hits", False) and anchor_mode == "off":
        raise ValueError("Contextual graph hits require contextual anchors")

    manager_mode = getattr(cfg, "hrl_manager_mode", "visit_direct")
    topological = manager_mode != "visit_direct"
    graph_recruitment = bool(getattr(cfg, "dg_orthogonal_recruitment", False)) and (
        getattr(cfg, "dg_orthogonal_recruitment_mode", "legacy") == "graph"
    )
    if graph_recruitment:
        if getattr(cfg, "DG_name", None) != "batchnorm_relu":
            raise ValueError("Graph-stabilized DG recruitment requires DG_name=batchnorm_relu")
        if getattr(cfg, "core_name", "BypassSS") != "BypassSS":
            raise ValueError("Graph-stabilized DG recruitment currently requires core_name=BypassSS")
        if not 0.0 < float(getattr(cfg, "dg_recruitment_connectivity_threshold", 0.25)) < 1.0:
            raise ValueError("dg_recruitment_connectivity_threshold must be in (0, 1)")
        if int(getattr(cfg, "dg_recruitment_redundancy_max_steps", 4)) <= 0:
            raise ValueError("dg_recruitment_redundancy_max_steps must be positive")
        if float(getattr(cfg, "dg_recruitment_passive_half_life_events", 5000.0)) <= 0:
            raise ValueError("dg_recruitment_passive_half_life_events must be positive")
        victim_rule = getattr(cfg, "dg_recruitment_victim_rule", "incident")
        if victim_rule in ("directional", "predictive") and not (
            getattr(cfg, "hrl_controllable_graph", False)
            and getattr(cfg, "hrl_graph_memory", "episode") == "policy_buffer"
        ):
            raise ValueError(f"{victim_rule} recruitment requires policy-buffer controllability")
        if float(getattr(cfg, "dg_recruitment_attempt_threshold", 0.5)) <= 0:
            raise ValueError("dg_recruitment_attempt_threshold must be positive")
        if float(getattr(cfg, "dg_recruitment_pred_min_context_attempts", 2.0)) <= 0:
            raise ValueError("dg_recruitment_pred_min_context_attempts must be positive")
        if float(getattr(cfg, "dg_recruitment_pred_half_life_options", 5000.0)) <= 0:
            raise ValueError("dg_recruitment_pred_half_life_options must be positive")
    normalization_semantics = getattr(cfg, "dg_batchnorm_semantics", "legacy_batch")
    if normalization_semantics != "legacy_batch" and getattr(cfg, "DG_name", None) != "batchnorm_relu":
        raise ValueError(f"{normalization_semantics} DG normalization requires DG_name=batchnorm_relu")
    context_feedback = getattr(cfg, "dg_context_feedback", "none")
    context_history = getattr(cfg, "dg_context_history", "ca3")
    context_gradient = getattr(cfg, "dg_context_gradient", "direct")
    if context_feedback != "none":
        if getattr(cfg, "DG_name", None) != "batchnorm_relu" or getattr(cfg, "core_name", None) != "BypassSS":
            raise ValueError("Contextual DG feedback requires batchnorm_relu with BypassSS")
        if context_gradient == "bptt" and bool(getattr(cfg, "iterative_update", False)):
            raise ValueError("Contextual DG BPTT requires simultaneous updates")
    if context_history == "ca3_action" and context_feedback == "none":
        raise ValueError("CA3+ACTION context is meaningful only when DG feedback is enabled")
    transition_prediction = getattr(cfg, "dg_transition_prediction", "none")
    if transition_prediction != "none":
        if not (
            getattr(cfg, "hrl_controllable_graph", False)
            and getattr(cfg, "hrl_graph_memory", "episode") == "policy_buffer"
            and getattr(cfg, "hrl_control_outcome", "target_hit") == "first_distinct"
        ):
            raise ValueError("DG transition prediction requires policy-buffer FIRST control")
        if float(getattr(cfg, "dg_transition_prediction_coeff", 0.1)) <= 0:
            raise ValueError("dg_transition_prediction_coeff must be positive")
    if bool(getattr(cfg, "dg_recruitment_reset_goal_adapter", False)):
        if not graph_recruitment:
            raise ValueError("goal-adapter reset requires graph recruitment")
        if getattr(cfg, "hrl_goal_conditioning", "legacy") != "target_id_film":
            raise ValueError("goal-adapter reset requires hrl_goal_conditioning=target_id_film")
        if not (
            getattr(cfg, "hrl_controllable_graph", False)
            and getattr(cfg, "hrl_graph_memory", "episode") == "policy_buffer"
        ):
            raise ValueError("goal-adapter reset requires policy-buffer controllability")
    forced_preflight_row = int(getattr(cfg, "dg_recruitment_forced_preflight_row", -1))
    if forced_preflight_row >= 0:
        if not bool(getattr(cfg, "dg_orthogonal_recruitment", False)):
            raise ValueError("forced recruitment preflight requires orthogonal recruitment")
        if forced_preflight_row >= int(getattr(cfg, "Hippo_n_feature", 0)):
            raise ValueError("forced recruitment preflight row is outside the DG")
        if int(getattr(cfg, "dg_recruitment_forced_preflight_after_updates", 4)) < 1:
            raise ValueError("forced recruitment preflight must wait for at least one learner update")
        if int(getattr(cfg, "dg_orthogonal_recruitment_max_per_rollout", 1)) != 1:
            raise ValueError("forced recruitment preflight requires max one replacement per rollout")
        if getattr(cfg, "dg_recruitment_endpoint_gate", "silent") != "open":
            raise ValueError("forced recruitment preflight requires the open endpoint gate")
        if int(getattr(cfg, "train_for_env_steps", 0)) > 1_000_000:
            raise ValueError("forced recruitment preflight is restricted to runs of at most 1M steps")
    if getattr(cfg, "encoder_reward_recipient", "arrival") == "source":
        if not bool(getattr(cfg, "encoder_reward_require_local_predecessor", False)):
            raise ValueError("source encoder credit requires local predecessor matching")
        if getattr(cfg, "encoder_reward_method", None) != "encourage":
            raise ValueError("source encoder credit is defined only for encoder_reward_method=encourage")
    if topological and (
        not getattr(cfg, "hrl_controllable_graph", False)
        or getattr(cfg, "hrl_graph_memory", "episode") != "policy_buffer"
        or getattr(cfg, "core_name", "BypassSS") != "BypassSS"
    ):
        raise ValueError("Topological frontier management requires BypassSS policy-buffer HRL")
    if getattr(cfg, "hrl_action_path_integration", False) and not topological:
        raise ValueError("Action path integration requires a topological frontier manager")
    if getattr(cfg, "hrl_action_path_integration", False) and not getattr(cfg, "dmlab_reduced_action_set", False):
        raise ValueError("Action path integration requires the five-action DMLab reduced action set")
    if getattr(cfg, "hrl_motion_policy_input", False) and not getattr(cfg, "hrl_action_path_integration", False):
        raise ValueError("Motion policy input requires action path integration")
    if getattr(cfg, "hrl_landmark_geometry", "none") != "none" and not topological:
        raise ValueError("Landmark geometry requires a topological frontier manager")
    if getattr(cfg, "hrl_edge_exploration", False) and manager_mode not in ("control_graph", "frontier_waypoint"):
        raise ValueError("Edge exploration requires a waypoint or control_graph manager")
    goal_conditioning = getattr(cfg, "hrl_goal_conditioning", "legacy")
    intrinsic_goal = getattr(cfg, "intrinsic_goal_mode", "none") != "none"
    memory_inhibition = getattr(cfg, "dg_ca3_reentry_inhibition", "none") != "none"
    if intrinsic_goal or memory_inhibition or getattr(cfg, "decoder_reward_gate", "none") != "none":
        if getattr(cfg, "core_name", "BypassSS") != "BypassSS" or getattr(cfg, "hrl_controllable_graph", False):
            raise ValueError("Finite-memory study mechanisms require graph-free BypassSS")
        if graph_recruitment:
            raise ValueError("Finite-memory mechanisms require no landmark recruitment")
        if context_feedback != "none" and not intrinsic_goal:
            raise ValueError("Flat finite-memory mechanisms require no learned feedback")
    if intrinsic_goal:
        if (
            goal_conditioning not in ("target_id_additive", "target_id_film")
            or int(getattr(cfg, "intrinsic_goal_horizon", 64)) < 1
        ):
            raise ValueError("Intrinsic goals require additive/FiLM target identity and a positive horizon")
        if getattr(cfg, "decoder_reward_gate", "none") != "none":
            raise ValueError("Goal cells use their own arrival reward")
    fixed_task_conditioning = bool(getattr(cfg, "fixed_task_conditioning", False))
    transfer_path = getattr(cfg, "transfer_model_path", None)
    transfer_scope = getattr(cfg, "transfer_scope", "none")
    if bool(transfer_path) != (transfer_scope != "none"):
        raise ValueError("transfer_model_path and a non-none transfer_scope must be supplied together")
    if transfer_scope == "task_general" and (
        not bool(getattr(cfg, "dmlab_navigation_action_set", False))
        or bool(getattr(cfg, "dmlab_reduced_action_set", False))
        or bool(getattr(cfg, "dmlab_extended_action_set", False))
    ):
        raise ValueError("task_general transfer requires the ordered navigation-eight action interface")
    # A fresh frozen DG is a representation control. Its random projection
    # stays fixed; optional one-batch moment calibration precedes frozen use.
    if getattr(cfg, "transfer_calibrate_frozen_dg", False) and not (
        transfer_scope == "none" and getattr(cfg, "transfer_freeze_dg", False)
    ):
        raise ValueError("Frozen DG calibration requires a fresh frozen DG")
    if getattr(cfg, "transfer_freeze_worker", False) and transfer_scope != "policy":
        raise ValueError("transfer_freeze_worker requires transferred policy weights")
    if getattr(cfg, "transfer_graph", False) and (
        transfer_scope != "policy" or not getattr(cfg, "hrl_controllable_graph", False)
    ):
        raise ValueError("transfer_graph requires policy transfer and an HRL graph")
    if getattr(cfg, "fixed_task_goal_mixture", False) and not fixed_task_conditioning:
        raise ValueError("fixed_task_goal_mixture requires fixed_task_conditioning")
    if getattr(cfg, "env", "") == "openfield_map2_cued_reward5":
        if int(getattr(cfg, "reward_instruction_count", 0)) != 5 or not cfg.with_number_instruction:
            raise ValueError("The five-site reward level requires five number-instruction channels")
    if getattr(cfg, "hrl_direct_target_selection", "frontier") == "reward_value":
        if (
            not getattr(cfg, "hrl_controllable_graph", False)
            or getattr(cfg, "hrl_graph_memory", "episode") != "policy_buffer"
            or manager_mode != "frontier_waypoint"
            or not getattr(cfg, "hrl_edge_exploration", False)
            or getattr(cfg, "advantage_reward_source", None) != "external"
            or getattr(cfg, "with_vtrace", False)
        ):
            raise ValueError("Reward goal selection requires external-return waypoint PPO with a policy graph")
    if fixed_task_conditioning and (getattr(cfg, "hrl_controllable_graph", False) or intrinsic_goal):
        raise ValueError("Fixed task conditioning requires graph-free, non-intrinsic training")
    if fixed_task_conditioning and goal_conditioning != "target_id_film":
        raise ValueError("Fixed task conditioning requires hrl_goal_conditioning=target_id_film")
    if goal_conditioning in ("target_trace", "target_id_film"):
        if not getattr(cfg, "hrl_controllable_graph", False) and not intrinsic_goal and not fixed_task_conditioning:
            raise ValueError("Custom goal conditioning requires controllable-graph HRL")
        if getattr(cfg, "hrl_target_timing", "delayed") != "immediate":
            raise ValueError("Custom goal conditioning requires immediate behavior targets")
    if getattr(cfg, "hrl_exploration_policy", "shared") == "separate":
        if not topological or not getattr(cfg, "hrl_behavior_mode_condition", False):
            raise ValueError("A separate exploration policy requires a replayed topological manager mode")
    if getattr(cfg, "hrl_behavior_mode_condition", False) and not topological:
        raise ValueError("Manager-mode conditioning requires a topological manager")
    if getattr(cfg, "hrl_empirical_her", False):
        if not (
            getattr(cfg, "hrl_controllable_graph", False)
            and getattr(cfg, "hrl_graph_memory", "episode") == "policy_buffer"
            and manager_mode == "visit_direct"
        ):
            raise ValueError("Empirical PPO-HER requires direct policy-buffer HRL")
        if int(getattr(cfg, "hrl_empirical_her_horizon", 0)) <= 0:
            raise ValueError("hrl_empirical_her_horizon must be positive")
    if (
        getattr(cfg, "hrl_controllable_graph", False)
        and getattr(cfg, "hrl_graph_memory", "episode") == "policy_buffer"
        and getattr(cfg, "core_name", "BypassSS") != "BypassSS"
    ):
        raise ValueError("hrl_graph_memory=policy_buffer is currently implemented for core_name=BypassSS only")
    if getattr(cfg, "cli_args.rnn_size", 0) == 0:
        R = getattr(cfg, "Hippo_R", 8)
        L = getattr(cfg, "Hippo_L", 48)
        hippo_n_feature = getattr(cfg, "Hippo_n_feature", 64)
        rnn_size = hippo_n_feature * (R + L - 1) + 13
        if action_memory != "off":
            from .ca3_action_memory import action_memory_size

            rnn_size += action_memory_size(cfg)
        if intrinsic_goal:
            from .ca3_memory import GOAL_STATE_SIZE

            rnn_size += GOAL_STATE_SIZE
            if (
                getattr(cfg, "intrinsic_goal_reference_checkpoint", None)
                or getattr(cfg, "dg_ca3_reentry_inhibition", "none") != "none"
            ):
                rnn_size += int(cfg.Hippo_n_feature)
        if context_feedback != "none" and context_history == "ca3_action":
            action_count = (
                5
                if getattr(cfg, "dmlab_reduced_action_set", False)
                else (15 if getattr(cfg, "dmlab_extended_action_set", False) else 9)
            )
            # Current previous-action observation is retained in the bypass;
            # the separate shift register stores the ordered causal R-history.
            rnn_size += action_count + R * action_count
        if getattr(cfg, "hrl_action_path_integration", False):
            rnn_size += ACTION_FEATURE_SIZE
        if getattr(cfg, "hrl_controllable_graph", False):
            if getattr(cfg, "hrl_graph_memory", "episode") == "policy_buffer":
                rnn_size += hrl_option_state_size(hippo_n_feature)
            else:
                rnn_size += hrl_state_size(hippo_n_feature)
        if topological:
            rnn_size += topological_state_size(hippo_n_feature)
        if graph_recruitment:
            # Last exclusive DG id, decisions since activity, representation generation.
            rnn_size += 3
        if (
            getattr(cfg, "hrl_controllable_graph", False)
            and getattr(cfg, "hrl_graph_memory", "episode") == "policy_buffer"
            and getattr(cfg, "hrl_target_timing", "delayed") == "immediate"
        ):
            # Replay-only behavior descriptor. With manager-mode
            # conditioning this stores target id, four geometry values, and
            # mode id; otherwise it stores only target id.
            rnn_size += 1 + GEOMETRY_POLICY_SIZE + 1 if getattr(cfg, "hrl_behavior_mode_condition", False) else 1
        if getattr(cfg, "dg_goal_input", "none") == "write":
            if (
                cfg.core_name != "BypassSS"
                or not (getattr(cfg, "hrl_controllable_graph", False) or fixed_task_conditioning)
                or getattr(cfg, "hrl_target_timing", "delayed") != "immediate"
                or getattr(cfg, "hrl_graph_memory", "episode") != "policy_buffer"
                or getattr(cfg, "dg_context_feedback", "none") != "none"
                or getattr(cfg, "ppo_dg_gradient", "stop") not in ("stop", "joint")
            ):
                raise ValueError(
                    "DG goal writes require immediate policy-buffer BypassSS, no context feedback, and task conditioning"
                )
            rnn_size += hippo_n_feature * (R + L - 1)
        cfg.cli_args["rnn_size"] = rnn_size
        cfg.rnn_size = rnn_size

    if (
        getattr(cfg, "hrl_controllable_graph", False)
        and getattr(cfg, "hrl_graph_memory", "episode") == "episode"
        and getattr(cfg, "hrl_persistent_fast_weights", False)
    ):
        cfg.rnn_persistent_state_size = hrl_persistent_state_size(getattr(cfg, "Hippo_n_feature", 64))
    elif (
        getattr(cfg, "hrl_controllable_graph", False)
        and getattr(cfg, "hrl_graph_memory", "episode") == "policy_buffer"
        and getattr(cfg, "hrl_target_timing", "delayed") == "immediate"
    ):
        cfg.rnn_persistent_state_size = (
            1 + GEOMETRY_POLICY_SIZE + 1 if getattr(cfg, "hrl_behavior_mode_condition", False) else 1
        )
    else:
        cfg.rnn_persistent_state_size = 0
    if intrinsic_goal:
        cfg.rnn_persistent_state_size = 1
    if getattr(cfg, "controller_learning", "ppo") != "ppo":
        from .controller_transport import validate_controller_config

        validate_controller_config(cfg)
        n = int(cfg.Hippo_n_feature)
        context_size = hrl_option_state_size(n) + topological_state_size(n) + 1
        cfg.extra_policy_output_shapes += (
            ("controller_fresh_version", [1]),
            ("controller_context", [context_size]),
            ("controller_condition", [n]),
            ("controller_anchor_generation", [1]),
            ("controller_input_state", [int(cfg.rnn_size)]),
            ("controller_memory_stats", [3]),
        )
        if getattr(cfg, "controller_replay_state", "reconstruct") == "stored":
            cfg.extra_policy_output_shapes += (("controller_worker_state", [int(cfg.rnn_size) - context_size]),)
        if cfg.controller_cache_visual:
            if cfg.encoder_conv_architecture != "layer2_resnet18":
                raise ValueError("Exact visual cache dimensions require layer2_resnet18")
            # Layer2 has 128 channels; the original stem/layer2/pool use
            # four padded stride-two reductions. Actual encoder width is
            # also checked when using the cached features.
            visual_size = 128 * ((int(cfg.res_h) + 15) // 16) * ((int(cfg.res_w) + 15) // 16)
            cfg.extra_policy_output_shapes += (("controller_visual", [visual_size]),)


def parse_dmlab_args(argv=None, evaluation=False):
    parser, cfg = parse_sf_args(argv, evaluation=evaluation)
    add_hipposlam_env_args(parser)
    add_dmlab_env_args(parser)
    hipposlam_override_defaults(parser)
    cfg = parse_full_cfg(parser, argv)
    # Keep a cache beside run artifacts rather than writing into the source
    # checkout (which is on the small home filesystem on NEMO2).
    if "dmlab_level_cache_path" not in cfg.cli_args:
        cfg.dmlab_level_cache_path = str(Path(cfg.train_dir).expanduser().resolve() / "runtime" / "dmlab_cache")
    # A deliberately requested time schedule keeps its historical meaning.
    if "checkpoint_frame_targets" not in cfg.cli_args and cfg.save_milestones_sec > 0:
        cfg.checkpoint_frame_targets = ""
    configure_layer2_lstm_baseline(cfg)
    maybe_overwrite_rnn_size(cfg)
    return cfg


def main():
    """Script entry point."""
    cfg = parse_dmlab_args()

    # explicitly create the runner instead of simply calling run_rl()
    # this allows us to register additional message handlers
    cfg, runner = make_runner(cfg)
    register_msg_handlers(cfg, runner)

    level_caches = initialize_level_cache(cfg, get_mp_ctx(cfg.serial_mode))
    register_dmlab_components(level_caches)

    status = runner.init()
    if status == ExperimentStatus.SUCCESS:
        status = runner.run()

    return status


if __name__ == "__main__":
    sys.exit(main())
