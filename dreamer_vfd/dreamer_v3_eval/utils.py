"""
Module to run evaluation for Dreamer V3/VFD.
"""
import sys
from typing import TYPE_CHECKING, Any, Dict
import pandas as pd
import gymnasium as gym
import numpy as np
import torch
from lightning import Fabric
from sheeprl.utils.env import make_env

# pylint: disable=W0406,W0611
from dreamer_vfd.dreamer_v3_eval.metrics import (
    ScalarReward,
    Losses,
    LunarLanderSuccessReward,
    ComponentRewards,
    FourRoomsSuccessReward,
    PredictionAccuracy,
    VisualizeImagination,
)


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


def add_metric_to_data_dict(data_dict: dict, column: str, value):
    if column in data_dict:
        data_dict[column].append(value)
    else:
        data_dict[column] = [value]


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
    for metric_config in cfg.metrics:
        assert (
            "class" in metric_config and "name" in metric_config
        ), f"Missing 'class' or 'name' in metric_config: {metric_config}"
        metric = getattr(sys.modules[__name__], metric_config["class"])(
            cfg, metric_config["name"], **metric_config.get("kwargs", {})
        )
        metrics.append(metric)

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
        "Experiment": [cfg.exp_name] * num_eps,
        "Seed": [cfg.seed] * num_eps,
        "Total Eval Episodes": [num_eps] * num_eps,
        "Checkpoint": [ckpt_num] * num_eps,
        "Last Checkpoint": [cfg.last_ckpt] * num_eps,
        "Checkpoint Path": [cfg.checkpoint_path] * num_eps,
        "Eval Episode Index": [],
        "Episode Steps": [],
    }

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
        # step through episode until done
        while not done:
            # Act greedly through the environment
            preprocessed_obs = {}
            for k, v in next_obs.items():
                if k in cfg.cnn_keys.encoder:
                    preprocessed_obs[k] = v[None, ...].to(device) / 255
                elif k in cfg.mlp_keys.encoder:
                    preprocessed_obs[k] = v[None, ...].to(device)
            real_actions = player.get_action(
                preprocessed_obs,
                sample_actions,
                {k: v for k, v in preprocessed_obs.items() if k.startswith("mask")},
            )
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
            for metric in metrics:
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
        for metric in metrics:
            value = metric.get_results()
            if isinstance(value, dict):
                for k, v in value.items():
                    name = metric.name + "." + k
                    add_metric_to_data_dict(eval_data, name, v)
            else:
                add_metric_to_data_dict(eval_data, metric.name, value)
            metric.reset()

    # create checkpoint dataframe
    checkpoint_dataframe = pd.DataFrame(eval_data)

    # if using draw_progress_bar, manually go to the next line for nice formatting
    if log_level == 1:
        print()
    # permanently close the environment
    env.close()
    return checkpoint_dataframe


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

    # instantiate metrics
    metrics = []
    for metric_config in cfg.metrics:
        assert (
            "class" in metric_config and "name" in metric_config
        ), f"Missing 'class' or 'name' in metric_config: {metric_config}"
        metric = getattr(sys.modules[__name__], metric_config["class"])(
            cfg, metric_config["name"], **metric_config.get("kwargs", {})
        )
        metrics.append(metric)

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
        "Experiment": [cfg.exp_name] * num_eps,
        "Seed": [cfg.seed] * num_eps,
        "Total Eval Episodes": [num_eps] * num_eps,
        "Checkpoint": [ckpt_num] * num_eps,
        "Last Checkpoint": [cfg.last_ckpt] * num_eps,
        "Checkpoint Path": [cfg.checkpoint_path] * num_eps,
        "Eval Episode Index": [],
        "Episode Steps": [],
    }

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
        # step through episode until done
        while not done:
            # Act greedly through the environment
            preprocessed_obs = {}
            for k, v in next_obs.items():
                if k in cfg.cnn_keys.encoder:
                    preprocessed_obs[k] = v[None, ...].to(device) / 255
                elif k in cfg.mlp_keys.encoder:
                    preprocessed_obs[k] = v[None, ...].to(device)
            real_actions = player.get_action(
                preprocessed_obs,
                sample_actions,
                {k: v for k, v in preprocessed_obs.items() if k.startswith("mask")},
            )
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
            for metric in metrics:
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
        for metric in metrics:
            value = metric.get_results()
            if isinstance(value, dict):
                for k, v in value.items():
                    name = metric.name + "." + k
                    add_metric_to_data_dict(eval_data, name, v)
            else:
                add_metric_to_data_dict(eval_data, metric.name, value)
            metric.reset()

    # create checkpoint dataframe
    checkpoint_dataframe = pd.DataFrame(eval_data)

    # if using draw_progress_bar, manually go to the next line for nice formatting
    if log_level == 1:
        print()
    # permanently close the environment
    env.close()
    return checkpoint_dataframe
