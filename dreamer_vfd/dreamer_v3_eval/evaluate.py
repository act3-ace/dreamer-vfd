from __future__ import annotations

import os
from typing import Any, Dict
from pathlib import Path
import gymnasium as gym
from lightning import Fabric
import pandas as pd

from sheeprl.utils.env import make_env
from dreamer_vfd.dreamer_v3_eval.utils import test, tree_search_test
import dreamer_vfd.algo.action_strategies as action_strategies


def evaluate(
    fabric: Fabric, cfg: Dict[str, Any], state: Dict[str, Any], tree_search: bool = False, run_baseline: bool = True
):
    # dynamic imports for algorithm used in experiment
    algorithm_name = cfg.algo.name
    if algorithm_name == "dreamer_vfd":
        from dreamer_vfd.algo.agent import PlayerDV3, build_models
    elif algorithm_name == "dreamer_v3":
        from sheeprl.algos.dreamer_v3.agent import PlayerDV3, build_models

        if tree_search:
            raise NotImplementedError(
                "Tree search eval for Dreamer V3 has not been implemented. A new PlayerDV3 class must be implemented that accounts for the action strategy."
            )

    log_dir = Path(cfg.get("output_folder", cfg.get("experiment_path", None))) / "evaluation"

    env = make_env(
        cfg,
        cfg.env_seed,
        0,
        log_dir.as_posix(),
        os.path.join(f"seed_{cfg.seed}", f"ckpt_{cfg.ckpt_num}"),
        vector_env_idx=0,
    )()
    observation_space = env.observation_space
    action_space = env.action_space

    if not isinstance(observation_space, gym.spaces.Dict):
        raise RuntimeError(f"Unexpected observation type, should be of type Dict, got: {observation_space}")
    if cfg.cnn_keys.encoder == [] and cfg.mlp_keys.encoder == []:
        raise RuntimeError(
            "You should specify at least one CNN keys or MLP keys from the cli: "
            "`cnn_keys.encoder=[rgb]` or `mlp_keys.encoder=[state]`"
        )
    fabric.print("Encoder CNN keys:", cfg.cnn_keys.encoder)
    fabric.print("Encoder MLP keys:", cfg.mlp_keys.encoder)

    is_continuous = isinstance(action_space, gym.spaces.Box)
    is_multidiscrete = isinstance(action_space, gym.spaces.MultiDiscrete)
    actions_dim = (
        action_space.shape if is_continuous else (action_space.nvec.tolist() if is_multidiscrete else [action_space.n])
    )
    # Create the actor and critic models
    world_model, actor, critic, target_critic = build_models(
        fabric,
        actions_dim,
        is_continuous,
        cfg,
        observation_space,
        state["world_model"],
        state["actor"],
        state["critic"],
        state["target_critic"],
    )

    if algorithm_name == "dreamer_vfd":
        # get action strategy config from eval config
        as_config = cfg.get("action_strategy", cfg.algo.player.action_strategy)

        cls = getattr(action_strategies, as_config.class_name)
        action_strategy_config = as_config.get("config", {})
        action_strategy = cls(**action_strategy_config, world_model=world_model, critic=critic)

        player = PlayerDV3(
            world_model.encoder.module,
            world_model.rssm,
            actor.module,
            actions_dim,
            cfg.algo.player.expl_amount,
            cfg.env.num_envs,
            cfg.algo.world_model.stochastic_size,
            cfg.algo.world_model.recurrent_model.recurrent_state_size,
            action_strategy,
            fabric.device,
            discrete_size=cfg.algo.world_model.discrete_size,
        )
    elif algorithm_name == "dreamer_v3":
        player = PlayerDV3(
            world_model.encoder.module,
            world_model.rssm,
            actor.module,
            actions_dim,
            cfg.algo.player.expl_amount,
            cfg.env.num_envs,
            cfg.algo.world_model.stochastic_size,
            cfg.algo.world_model.recurrent_model.recurrent_state_size,
            fabric.device,
            discrete_size=cfg.algo.world_model.discrete_size,
        )
    else:
        raise ValueError("cfg.algo.name, {algorithm_name}, not recognized. Please use `dreamer_v3` or `dreamer_vfd`")

    models = {
        "player": player,
        "world_model": world_model,
        "critic": critic,
        "target_critic": target_critic,
        "reward_model": world_model.reward_model,
        "actor": actor,
    }

    if tree_search:
        if run_baseline:
            # create a baseline player
            baseline_player = PlayerDV3(
                world_model.encoder.module,
                world_model.rssm,
                actor.module,
                actions_dim,
                cfg.algo.player.expl_amount,
                cfg.env.num_envs,
                cfg.algo.world_model.stochastic_size,
                cfg.algo.world_model.recurrent_model.recurrent_state_size,
                action_strategies.DefaultGreedyActionStrategy(),
                fabric.device,
                discrete_size=cfg.algo.world_model.discrete_size,
            )
            # test baseline first_action
            baseline_df = test(models, baseline_player, fabric, cfg, log_dir, sample_actions=False)
        else:
            baseline_df = pd.DataFrame()

        ep_df, step_df = tree_search_test(models, player, fabric, cfg, log_dir)
        return baseline_df, ep_df, step_df
    else:
        episode_metrics, step_metrics = test(models, player, fabric, cfg, log_dir, sample_actions=False)
        return episode_metrics, step_metrics
