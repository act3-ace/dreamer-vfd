"""
Module to run evaluation for Dreamer V3/VFD.
"""
import os
import sys
import time
from typing import TYPE_CHECKING, Any, Dict, List
import pandas as pd
import gymnasium as gym
import numpy as np
import torch
from lightning import Fabric
from sheeprl.utils.env import make_env
import dreamer_vfd.algo.action_strategies as action_strategies
from sheeprl.utils.env import make_env

# pylint: disable=W0406,W0611
from dreamer_vfd.dreamer_v3_eval.metrics import (
    EpisodeMetric,
    ComponentRewards,
    FourRoomsSuccessReward,
    PredictionAccuracy,
    VisualizePlan,
    ScalarReward,
    Losses,
    LunarLanderSuccessReward,
    VisualizeTrajectory,
    InspectedPoints,
    InspectionSuccess,
    DeltaV,
    CorlDoneStatus,
    GymInspectedPoints,
    InspectionGymSuccess,
    InspectionGymDoneStatus,
    DV3ComponentRewards,
    DV3Losses,
    DV3PredictionAccuracy
)
from dreamer_vfd.dreamer_v3_eval.step_metrics import (
    StepMetric,
    RewardValueMetric,
    ImaginationAccuracy,
    ImaginedTrajectoryAccuracy,
    ObservationAccuracy,
    PlanAccuracy
)

import dreamer_vfd

if TYPE_CHECKING:
    from sheeprl.algos.dreamer_v3.agent import PlayerDV3


def draw_progress_bar(percent: float, avg_rew: float, bar_len: int = 20):
    """Prints a progress bar to console. Shows some percentage of a process.
    Re

    Args:
        percent (_type_): Percentage of process done.
        avg_rew (_type_): Avg reward to display with percentage done.
        bar_len (int, optional): _description_. Defaults to 20.
    """
    sys.stdout.write("\r")
    progress = ""
    for i in range(bar_len):
        if i < int(bar_len * percent):
            progress += "="
        else:
            progress += " "
    # sys.stdout.write("[ %s ] %.2f%%" % (progress, percent * 100))
    sys.stdout.write(f"[{progress}] - {percent*100:.2f}% - Avg Rew {avg_rew:.4f}")
    sys.stdout.flush()


def add_episode_metrics(episode_data: dict, episode_metrics: List[EpisodeMetric]):
    """
    add_episode_metrics Adds metrics that are average over an episode to an dictionary.

    Args:
        episode_data (dict): dictionary that will turned into a dataframe
        episode_metrics (List[EpisodeMetric]): metrics that contain the data to add
    """
    for metric in episode_metrics:
        value = metric.get_results()
        if isinstance(value, dict):
            for k, v in value.items():
                name = metric.name + "." + k
                if name in episode_data:
                    episode_data[name].append(v)
                else:
                    episode_data[name] = [v]
        else:
            if metric.name in episode_data:
                episode_data[metric.name].append(value)
            else:
                episode_data[metric.name] = [value]
        metric.reset()


def add_step_metrics(step_data: dict, step_metrics: List[StepMetric]):
    """
    add_step_metrics adds the step data to the step_data dictionary that will
    eventually be turned into a dataframe. Also resets the metric.

    Args:
        step_data (dict): dict to add data to
        step_metric (List[StepMetric]): list of step metrics to add to data dict
    """
    for metric in step_metrics:
        value = metric.get_results()
        if value is None:
            continue
        if isinstance(value, dict):
            for k, v in value.items():
                name = f"{metric.name}.{k}"
                if name in step_data:
                    step_data[name].extend(v)
                else:
                    step_data[name] = v
        else:
            if metric.name in step_data:
                step_data[metric.name].extend(value)
            else:
                step_data[metric.name] = value
        metric.reset()


@torch.no_grad()
def test(
    models: dict,
    player: "PlayerDV3",
    fabric: Fabric,
    cfg: Dict[str, Any],
    log_dir: str,
    sample_actions: bool = False,
) -> pd.DataFrame:
    """Test the model on the environment with the frozen model.

    Args:
        player (PlayerDV3): the agent which contains all the models needed to play.
        fabric (Fabric): the fabric instance.
        cfg (DictConfig): the hyper-parameters.
        log_dir (str): the logging directory.
        test_name (str): the name of the test.
            Default to "".
        sample_actions (bool): whether or not to sample the actions.
            Default to False.
    """

    # instantiate metrics
    metrics = []
    for metric_config in cfg.episode_metrics:
        assert (
            "class" in metric_config and "name" in metric_config
        ), f"Missing 'class' or 'name' in metric_config: {metric_config}"
        metric = getattr(sys.modules[__name__], metric_config["class"])(
            cfg, metric_config["name"], **metric_config.get("kwargs", {})
        )
        metrics.append(metric)

    # instantiate step step metrics
    step_metrics = []
    for metric_config in cfg.get("step_metrics", {}):
        assert (
            "class" in metric_config and "name" in metric_config
        ), f"Missing 'class' or 'name' in metric_config: {metric_config}"
        metric = getattr(sys.modules[__name__], metric_config["class"])(
            cfg, metric_config["name"], **metric_config.get("kwargs", {})
        )
        step_metrics.append(metric)

    # init vars from config
    log_level = cfg.get("log_level", 1)
    ckpt_num = cfg.ckpt_num
    num_eps = cfg.get("num_episodes", 100)
    seed = cfg.seed
    env_seed = cfg.env_seed
    # print initial info
    if log_level > 0:
        print(f"Evaluation model seed {seed} checkpoint {ckpt_num} for {num_eps} episodes with env seed {env_seed}.")

    # set up data collection
    eval_data = {
        "Timestamp": [cfg.timestamp] * num_eps,
        "Experiment": [cfg.exp_name] * num_eps,
        "Environment": [cfg.env.id] * num_eps,
        "Seed": [cfg.seed] * num_eps,
        "Total Eval Episodes": [num_eps] * num_eps,
        "Checkpoint": [ckpt_num] * num_eps,
        "Last Checkpoint": [cfg.last_ckpt] * num_eps,
        "Checkpoint Path": [cfg.checkpoint_path] * num_eps,
        "Eval Episode Index": [],
        "Episode Steps": [],
    }
    step_data = {"Episode Index": [], "Episode Step": [], "Action Times": []}

    # create the env
    env: gym.Env = make_env(cfg, env_seed, 0, log_dir, f"videos/seed_{seed}/ckpt_{cfg.ckpt_num}/test")()
    # do initial reset with the env seed
    next_obs = env.reset(seed=env_seed)[0]
    # do some one time var init
    device = fabric.device
    player.num_envs = 1
    episode_rewards = np.zeros((num_eps,), dtype=np.float32)
    # run agent over num_eps
    for i in range(num_eps):
        # store episode index
        eval_data["Eval Episode Index"].append(i)

        # variable resets
        steps = 0
        done = False
        cumulative_rew = 0
        next_obs = env.reset()[0]
        for k in next_obs.keys():
            next_obs[k] = torch.from_numpy(next_obs[k]).view(1, *next_obs[k].shape).float()
        player.init_states()
        action_times = []
        # step through episode until done
        while not done:
            # Act greedly through the environment
            preprocessed_obs = {}
            for k, v in next_obs.items():
                if k in cfg.cnn_keys.encoder:
                    preprocessed_obs[k] = v[None, ...].to(device) / 255
                elif k in cfg.mlp_keys.encoder:
                    preprocessed_obs[k] = v[None, ...].to(device)
            start = time.time()
            if isinstance(player, dreamer_vfd.algo.agent.PlayerDV3):
                real_actions = actions = player.get_action(
                    preprocessed_obs, sample_actions, {k: v for k, v in preprocessed_obs.items() if k.startswith("mask")}, is_continuous=player.actor.is_continuous, task=cfg['env']['component_reward_config']
                )
            else:
                real_actions = actions = player.get_greedy_action(
                    preprocessed_obs, sample_actions, {k: v for k, v in preprocessed_obs.items() if k.startswith("mask")}
                )
            action_times.append(time.time() - start)
            if isinstance(actions, tuple):
                actions = torch.cat(actions, -1).cpu().numpy()

                if player.actor.is_continuous:
                    real_actions = torch.cat(real_actions, -1).cpu().numpy()
                else:
                    real_actions = np.array([real_act.cpu().argmax(dim=-1).numpy() for real_act in real_actions])
            elif isinstance(actions, list):
                # handle MPPI lists
                actions = actions[0].cpu().numpy()
                real_actions = real_actions[0].cpu().numpy()
            else:
                actions = actions.cpu().numpy()

                if player.actor.is_continuous:
                    real_actions = real_actions.cpu().numpy()
                else:
                    real_actions = np.array([real_act.cpu().argmax(dim=-1).numpy() for real_act in real_actions])

            # Single environment step
            next_obs, reward, done, truncated, info = env.step(real_actions.reshape(env.action_space.shape))
            for k in next_obs.keys():
                next_obs[k] = torch.from_numpy(next_obs[k]).view(1, *next_obs[k].shape).float()
            done = done or truncated or cfg.dry_run
            cumulative_rew += reward
            steps += 1

            # process metrics each step
            for metric in metrics + step_metrics:
                metric.process(
                    fabric,
                    models,
                    player,
                    env,
                    preprocessed_obs,
                    actions,
                    reward,
                    done,
                    info,
                    next_obs=next_obs
                )

        # record episode steps metric
        eval_data["Episode Steps"].append(steps)
        # logging and print info
        episode_rewards[i] = cumulative_rew
        if log_level == 1:
            draw_progress_bar((i + 1) / num_eps, np.mean(episode_rewards[0 : i + 1]))
        elif log_level == 2:
            fabric.print(f"Test Ep {i}, {((i + 1) / num_eps) * 100:.0f}% - Reward: {cumulative_rew}")

        # store metrics
        add_episode_metrics(eval_data, metrics)
        # store and reset step metrics
        add_step_metrics(step_data, step_metrics)
        # add ep and ep step indices
        step_data["Episode Index"].extend([i] * steps)
        step_data["Episode Step"].extend(list(range(1, steps + 1)))
        step_data["Action Times"].extend(action_times)

    # add data to step_data
    step_data_length = len(step_data["Episode Index"])
    step_data.update(
        {
            "Timestamp": [cfg.timestamp] * step_data_length,
            "Experiment": [cfg.exp_name] * step_data_length,
            "Environment": [cfg.env.id] * step_data_length,
            "Seed": [cfg.seed] * step_data_length,
            "Checkpoint": [cfg.ckpt_num] * step_data_length,
            "Checkpoint Path": [cfg.checkpoint_path] * step_data_length,
            "Last Checkpoint": [cfg.last_ckpt] * step_data_length,
        }
    )

    # create checkpoint dataframe
    checkpoint_dataframe = pd.DataFrame(eval_data)
    step_dataframe = pd.DataFrame(step_data)

    # if using draw_progress_bar, manually go to the next line for nice formatting
    if log_level == 1:
        print()
    # permanently close the environment
    env.close()
    return checkpoint_dataframe, step_dataframe


@torch.no_grad()
def tree_search_test(
    models: dict, player: "PlayerDV3", fabric: Fabric, cfg: Dict[str, Any], log_dir: str
) -> pd.DataFrame:
    """Test the model on the environment with the frozen model.

    Args:
        player (PlayerDV3): the agent which contains all the models needed to play.
        fabric (Fabric): the fabric instance.
        cfg (DictConfig): the hyper-parameters.
        log_dir (str): the logging directory.
        test_name (str): the name of the test.
            Default to "".
        sample_actions (bool): whether or not to sample the actions.
            Default to False.
    """

    # instantiate episode metrics
    episode_metrics = []
    for metric_config in cfg.get("episode_metrics", {}):
        assert (
            "class" in metric_config and "name" in metric_config
        ), f"Missing 'class' or 'name' in metric_config: {metric_config}"
        metric = getattr(sys.modules[__name__], metric_config["class"])(
            cfg, metric_config["name"], **metric_config.get("kwargs", {})
        )
        episode_metrics.append(metric)

    # instantiate step step metrics
    step_metrics = []
    for metric_config in cfg.get("step_metrics", {}):
        assert (
            "class" in metric_config and "name" in metric_config
        ), f"Missing 'class' or 'name' in metric_config: {metric_config}"
        metric = getattr(sys.modules[__name__], metric_config["class"])(
            cfg, metric_config["name"], **metric_config.get("kwargs", {})
        )
        step_metrics.append(metric)

    # init vars from config
    log_level = cfg.get("log_level", 1)
    ckpt_num = cfg.ckpt_num
    num_eps = cfg.get("num_episodes", 100)
    seed = cfg.seed
    env_seed = cfg.env_seed
    # print initial info
    if log_level > 0:
        print(f"Evaluation model seed {seed} checkpoint {ckpt_num} for {num_eps} episodes with env seed {env_seed}.")

    # set up data collection
    episode_data = {
        "Timestamp": [cfg.timestamp] * num_eps,
        "Experiment": [cfg.exp_name] * num_eps,
        "Environment": [cfg.env.id] * num_eps,
        "Seed": [cfg.seed] * num_eps,
        "Total Eval Episodes": [num_eps] * num_eps,
        "Checkpoint": [ckpt_num] * num_eps,
        "Last Checkpoint": [cfg.last_ckpt] * num_eps,
        "Checkpoint Path": [cfg.checkpoint_path] * num_eps,
        "Planning Horizon": [cfg.planning_horizon] * num_eps,
        "Child Nodes": [cfg.max_child_nodes] * num_eps,
        "Checkpoint Selection": [cfg.selection] * num_eps,
        "Value Bootstrap": [cfg.value_bootstrap] * num_eps,
        "Task": [cfg.task_str] * num_eps,
        "Eval Episode Index": [],
        "Episode Steps": [],
    }
    step_data = {"Episode Index": [], "Episode Step": [], "Action Times": []}

    # create the env
    env: gym.Env = make_env(
        cfg,
        env_seed,
        0,
        os.path.join(
            cfg.output_folder,
            f"evaluation_ckpt_{cfg.ckpt_num}_seed_{cfg.seed}_ph_{cfg.planning_horizon}_nodes_{cfg.max_child_nodes}",
        ),
    )()
    # do initial reset with the env seed
    next_obs = env.reset(seed=env_seed)[0]
    # do some one time var init
    device = fabric.device
    player.num_envs = 1
    episode_rewards = np.zeros((num_eps,), dtype=np.float32)
    # run agent over num_eps
    for i in range(num_eps):
        # store episode index
        episode_data["Eval Episode Index"].append(i)

        # variable resets
        steps = 0
        done = False
        cumulative_rew = 0
        next_obs = env.reset()[0]
        for k in next_obs.keys():
            next_obs[k] = torch.from_numpy(next_obs[k]).view(1, *next_obs[k].shape).float()
        player.init_states()
        action_times = []
        # step through episode until done
        while not done:
            # Act greedly through the environment
            preprocessed_obs = {}
            for k, v in next_obs.items():
                if k in cfg.cnn_keys.encoder:
                    preprocessed_obs[k] = v[None, ...].to(device) / 255
                elif k in cfg.mlp_keys.encoder:
                    preprocessed_obs[k] = v[None, ...].to(device)
            start = time.time()
            real_actions = actions = player.get_action(
                preprocessed_obs,
                False,
                {k: v for k, v in preprocessed_obs.items() if k.startswith("mask")},
                is_continuous=player.actor.is_continuous,
                planning_horizon=cfg.planning_horizon,
                max_children=cfg.max_child_nodes,
                reward_model=models["reward_model"],
                task=cfg.task if cfg.task != "none" else None,
                value_bootstrap=cfg.value_bootstrap,
                continue_model=models["world_model"].continue_model,
                critic=models["critic"],
                is_first=steps == 0,
            )
            action_times.append(time.time() - start)
            actions = torch.cat(actions, -1).cpu().numpy()
            if player.actor.is_continuous:
                real_actions = torch.cat(real_actions, -1).cpu().numpy()
            else:
                real_actions = np.array([real_act.cpu().argmax(dim=-1).numpy() for real_act in real_actions])

            # Single environment step
            next_obs, reward, done, truncated, info = env.step(real_actions.reshape(env.action_space.shape))
            for k in next_obs.keys():
                next_obs[k] = torch.from_numpy(next_obs[k]).view(1, *next_obs[k].shape).float()
            done = done or truncated or cfg.dry_run
            cumulative_rew += reward
            steps += 1

            # process metrics each step
            for metric in episode_metrics + step_metrics:
                metric.process(
                    fabric, models, player, env, preprocessed_obs, actions, reward, done, info, next_obs=next_obs
                )

        # record episode steps metric
        episode_data["Episode Steps"].append(steps)
        # logging and print info
        episode_rewards[i] = cumulative_rew
        if log_level == 1:
            draw_progress_bar((i + 1) / num_eps, np.mean(episode_rewards[0 : i + 1]))
        elif log_level == 2:
            fabric.print(f"Test Ep {i}, {((i + 1) / num_eps) * 100:.0f}% - Reward: {cumulative_rew}")

        # store and reset episode metrics
        add_episode_metrics(episode_data, episode_metrics)
        # store and reset step metrics
        add_step_metrics(step_data, step_metrics)
        # add ep and ep step indices
        step_data["Episode Index"].extend([i] * steps)
        step_data["Episode Step"].extend(list(range(1, steps + 1)))
        step_data["Action Times"].extend(action_times)

    # add data to step_data
    step_data_length = len(step_data["Episode Index"])
    step_data.update(
        {
            "Timestamp": [cfg.timestamp] * step_data_length,
            "Experiment": [cfg.exp_name] * step_data_length,
            "Environment": [cfg.env.id] * step_data_length,
            "Seed": [cfg.seed] * step_data_length,
            "Checkpoint": [cfg.ckpt_num] * step_data_length,
            "Checkpoint Path": [cfg.checkpoint_path] * step_data_length,
            "Last Checkpoint": [cfg.last_ckpt] * step_data_length,
            "Planning Horizon": [cfg.planning_horizon] * step_data_length,
            "Child Nodes": [cfg.max_child_nodes] * step_data_length,
            "Checkpoint Selection": [cfg.selection] * step_data_length,
            "Value Bootstrap": [cfg.value_bootstrap] * step_data_length,
            "Task": [cfg.task_str] * step_data_length,
        }
    )

    # create checkpoint dataframe
    episode_dataframe = pd.DataFrame(episode_data)
    step_dataframe = pd.DataFrame(step_data)

    # if using draw_progress_bar, manually go to the next line for nice formatting
    if log_level == 1:
        print()
    # permanently close the environment
    env.close()
    return episode_dataframe, step_dataframe
