# ---------------------------------------------------------------------------
# Air Force Research Laboratory (AFRL) Autonomous Capabilities Team (ACT3)
# Reinforcement Learning (RL) Core.
#
# This is a US Government Work not subject to copyright protection in the US.
#
# The use, dissemination or disclosure of data in this file is subject to
# limitation or restriction. See accompanying README and LICENSE for details.
# ---------------------------------------------------------------------------
"""
Extra callbacks that can be for evaluating during training to
generate episode artifacts.
"""

import typing
from abc import abstractmethod
import numpy as np
from gymnasium import Env
import gymnasium
import copy
from corl.environment.multi_agent_env import ACT3MultiAgentEnv

from corl.libraries.env_space_util import SingleLayerDict, convert_gymnasium_space, convert_sample
from gymnasium import spaces
from ray.rllib.utils.spaces import space_utils
from corl.train_rl import build_experiment, parse_corl_args
import flatten_dict
from corl.experiments.base_experiment import BaseExperiment, ExperimentFileParse, ExperimentParse
from corl.parsers.yaml_loader import load_file
from corl.train_rl import merge_cfg_and_args


# ---------------------------------------------------------------------------
# Air Force Research Laboratory (AFRL) Autonomous Capabilities Team (ACT3)
# Reinforcement Learning (RL) Core.
#
# This is a US Government Work not subject to copyright protection in the US.
#
# The use, dissemination or disclosure of data in this file is subject to
# limitation or restriction. See accompanying README and LICENSE for details.
# ---------------------------------------------------------------------------
import typing

from corl.experiments.base_experiment import BaseExperiment, BaseExperimentValidator, ExperimentFileParse
from pydantic import ImportString
# from stable_baselines3 import A2C


def convert_continuous_nested_spaces_to_box(spaces, lows, highs, dims, keys, path):
    """
    recursive function to parse nested gymnasium spaces. compiles a list of keys for future
    access to actions / obs.
    """
    if isinstance(spaces, gymnasium.spaces.Box):
        # Append current Box's bounds to lows and highs
        new_lows = np.append(lows, spaces.low)
        new_highs = np.append(highs, spaces.high)
        for i in range(0, spaces.shape[0]):  # Assuming spaces are flat
            dims += 1
            keys = keys + [path + [i]]
        return new_lows, new_highs, dims, keys
    elif isinstance(spaces, gymnasium.spaces.Dict):
        # Recursively handle Dict
        for key, space in spaces.spaces.items():
            lows, highs, dims, keys = convert_continuous_nested_spaces_to_box(space, lows, highs, dims, keys, path + [key])
        return lows, highs, dims, keys
    elif isinstance(spaces, gymnasium.spaces.Tuple):
        # Recursively handle Tuple
        for index, space in enumerate(spaces.spaces):
            lows, highs, dims, keys = convert_continuous_nested_spaces_to_box(space, lows, highs, dims, keys, path + [index])
        return lows, highs, dims, keys
    else:
        # Unsupported space type
        raise ValueError("Unsupported space type encountered: {}".format(type(spaces)))

def access_obs(keys, key_index, obs):
    if key_index < len(keys) - 1:
        key = keys[key_index]
        key_index += 1
        sub_obs = obs[key]
        return access_obs(keys, key_index, sub_obs)
    else:
        return obs[keys[key_index]]

def assign_actions(keys, key_index, action_dict, action, action_index):
    if key_index < len(keys) - 1:
        key = keys[key_index]
        key_index += 1
        sub_action_dict = action_dict[key]
        assign_actions(keys, key_index, sub_action_dict, action, action_index)
    else:
        action_dict[keys[key_index]] = action[action_index]

def construct_action_dict_from_action_space(spaces):
    if isinstance(spaces, gymnasium.spaces.Box):
        # Replace gymnasium.spaces.Box with an empty numpy array of the same shape
        return np.empty(spaces.shape, dtype=spaces.dtype)
    elif isinstance(spaces, gymnasium.spaces.Dict):
        # Recursively convert each item in the dictionary
        return {key: construct_action_dict_from_action_space(space) for key, space in spaces.spaces.items()}
    elif isinstance(spaces, gymnasium.spaces.Tuple):
        # Recursively convert each item in the tuple
        return tuple(construct_action_dict_from_action_space(space) for space in spaces.spaces)
    else:
        # Unsupported space type
        raise ValueError("Unsupported space type encountered: {}".format(type(spaces)))


class SheeprlExperimentValidator(BaseExperimentValidator):
    """ """
    env_config: dict[str, typing.Any]
    gym: ImportString
    # policy: str = "MlpPolicy"
    # steps: int = 10_000


class SheeprlExperiment(BaseExperiment):
    """
    The Stable Baseline Experiment is an experiment for running the corl envs with stable baselines.
    """

    def __init__(self, **kwargs) -> None:
        self.config: SheeprlExperimentValidator
        super().__init__(**kwargs)

    @staticmethod
    def get_validator() -> type[SheeprlExperimentValidator]:
        return SheeprlExperimentValidator

    def run_experiment(self, args: ExperimentFileParse) -> None:
        pass
        # # Create environment
        # self.config.env_config["agents"], self.config.env_config["agent_platforms"] = self.create_agents(
        #     args.platform_config,
        #     args.agent_config,
        # )

        # environment = self.config.gym(self.config.env_config)

        # # SB3 is single agent and the corl agent policies are not used
        # model = A2C(self.config.policy, environment, verbose=1)

        # # Train the agent
        # model.learn(total_timesteps=self.config.steps)

class CorlGymEnv(Env):
    """gymnaisum Env that wraps the ACT3MultiAgentEnv so it can be used with other training frameworks"""

    def __init__(self, config: dict[str, typing.Any], is_mo: bool = False) -> None:
        self.corl_ma_env = ACT3MultiAgentEnv(config)

        # Convert the spaces to gymnasium spaces
        self.action_space = self._convert_action_space()
        self.observation_space = self._convert_obs_space()

        self._episode_length = 0
        self.is_mo = is_mo

    def step(self, action):
        if self._episode_length == 0:
            action = self.action_space.sample()

        corl_actions = self._convert_action(action)

        trainable_observations, trainable_rewards, trainable_dones, dones, trainable_info = self.corl_ma_env.step(corl_actions)
        reward = next(iter(trainable_rewards.values()))

        if self.is_mo:
            # parse decomposed reward info
            trainable_info = self.corl_ma_env.reward_info['blue0_ctrl'] #TODO: remove hardcode
            reward = np.array([elem for elem in trainable_info.values()])
            trainable_info['original_reward'] = next(iter(trainable_rewards.values()))

        return (
            self._convert_obs(trainable_observations),
            reward,
            any(trainable_dones.values()),
            any(dones.values()),
            trainable_info,
        )

    def reset(self, *, seed=None, options=None):
        # Get the trainable items from the base environment
        self._episode_length = 0
        training_obs, info = self.corl_ma_env.reset(seed=seed, options=options)
        return self._convert_obs(training_obs), info

    @abstractmethod
    def _convert_action_space(self):
        """
        Override with desired action space conversion
        """

        raise NotImplementedError

    def _convert_action(self, action):
        """
        Override with desired action conversion
        """
        raise NotImplementedError

    def _convert_obs_space(self):
        """
        Override with desired observation space conversion
        """
        raise NotImplementedError

    def _convert_obs(self, obs):
        """
        Override with desired observation conversion
        """
        raise NotImplementedError

class CorlInspectionGym(CorlGymEnv):
    """gymnaisum Env that wraps the ACT3MultiAgentEnv so it can be used with other training frameworks"""

    def __init__(self, config: str, is_mo: bool = False) -> None:
        # parse experiment config
        args = parse_corl_args(["--cfg", config])
        # cfg = load_file(config_filename=args.cfg)
        # cfg = merge_cfg_and_args(cfg, args)
        # experiment_file_validated = ExperimentFileParse(**cfg)
        # config = load_file(config_filename=str(experiment_file_validated.config))
        # experiment_parse = ExperimentParse(**config)

        experiment_class, experiment_file_validated = build_experiment(args)
        experiment_class.config.env_config["agents"], experiment_class.config.env_config["agent_platforms"] = experiment_class.create_agents(
            experiment_file_validated.platform_config, experiment_file_validated.agent_config
        )
        super().__init__(experiment_class.config.env_config, is_mo=is_mo)

    def _convert_action_space(self):
        """
        Override with desired action space conversion
        """
        # self._single_layer_action = convert_gymnasium_space(self.corl_ma_env.action_space, SingleLayerDict)
        # flat_spaces = space_utils.flatten_space(self._single_layer_action)

        # discrete_dim = []
        # for space in flat_spaces:
        #     if not isinstance(space, spaces.Discrete):
        #         raise ValueError(f"unexpected space type space {type(space)}")
        #     discrete_dim.append(space.n)

        # return spaces.MultiDiscrete(discrete_dim)

        # # convert nested space to Box #TODO: genericise w recursive helper function
        # # flat_spaces = flatten_dict.flatten(self.corl_ma_env.action_space)
        # x_thrust = self.corl_ma_env.action_space['blue0_ctrl']['RTAModule'][0]['x_thrust']
        # y_thrust = self.corl_ma_env.action_space['blue0_ctrl']['RTAModule'][1]['y_thrust']
        # z_thrust = self.corl_ma_env.action_space['blue0_ctrl']['RTAModule'][2]['z_thrust']
        # low = np.append(np.append(x_thrust.low, y_thrust.low), z_thrust.low)
        # high = np.append(np.append(x_thrust.high, y_thrust.high), z_thrust.high)

        # self.action_space = gymnasium.spaces.Box(low=low, high=high, shape=(3,))
        # return self.action_space

        # use generic func
        spaces = self.corl_ma_env.action_space
        self.empty_action_dict = construct_action_dict_from_action_space(spaces)
        lows = np.array([])
        highs = np.array([])
        dims = 0
        keys = []
        path = []
        lows, highs, dims, keys = convert_continuous_nested_spaces_to_box(spaces, lows, highs, dims, keys, path)
        self.action_keys = keys
        action_space = gymnasium.spaces.Box(low=lows, high=highs, shape=(dims,))
        return action_space

    def _convert_action(self, action):
        """
        Override with desired action conversion
        """
        # new_sample = self._single_layer_action.sample()
        # for i, key in enumerate(self._single_layer_action):
        #     new_sample[key] = action[i]

        # return convert_sample(new_sample, self._single_layer_action, self.corl_ma_env.action_space)

        # convert sheeprl action into corl action_dict
        # action_dict = {
        #     'blue0_ctrl': {
        #         'RTAModule': (
        #             {'x_thrust': np.array([action[0]])},
        #             {'y_thrust': np.array([action[1]])},
        #             {'z_thrust': np.array([action[2]])},
        #         )
        #     }
        # }

        # return action_dict

        # generic action_dict construction
        action_dict = copy.deepcopy(self.empty_action_dict)
        action_index = 0
        for keys in self.action_keys:
            assign_actions(keys, 0, action_dict, action, action_index)
            action_index += 1
        return action_dict

    def _convert_obs_space(self):
        """
        Override with desired observation space conversion
        """
        # observation space
        # self.observation_space = self.env.observation_space['blue0_ctrl']
        # self.observation_space = gymnasium.spaces.Dict(flatten_dict.flatten(self.corl_ma_env.observation_space))
        # return self.observation_space
        # return convert_gymnasium_space(input_space=self.corl_ma_env.observation_space, output_type=spaces.Box)

        # # TODO: genericize
        # position = self.corl_ma_env.observation_space['blue0_ctrl']['Obs_Sensor_Position']['direct_observation']
        # velocity = self.corl_ma_env.observation_space['blue0_ctrl']['Obs_Sensor_Velocity']['direct_observation']
        # inspected_points = self.corl_ma_env.observation_space['blue0_ctrl']['Obs_Sensor_InspectedPoints']['direct_observation']
        # uninspected_points = self.corl_ma_env.observation_space['blue0_ctrl']['Obs_Sensor_UninspectedPoints']['direct_observation']
        # sun_angle = self.corl_ma_env.observation_space['blue0_ctrl']['Obs_Sensor_SunAngle']['direct_observation']

        # low = np.append(np.append(np.append(np.append(position.low, velocity.low), inspected_points.low), uninspected_points.low), sun_angle.low)
        # high = np.append(np.append(np.append(np.append(position.high, velocity.high), inspected_points.high), uninspected_points.high), sun_angle.high)

        # self.observation_space = gymnasium.spaces.Box(low=low, high=high, shape=(11,))
        # return self.observation_space

        # use generic func
        spaces = self.corl_ma_env.observation_space
        lows = np.array([])
        highs = np.array([])
        dims = 0
        keys = []
        path = []
        lows, highs, dims, keys = convert_continuous_nested_spaces_to_box(spaces, lows, highs, dims, keys, path)
        self.obs_keys = keys
        obs_space = gymnasium.spaces.Box(low=lows, high=highs, shape=(dims,))
        return obs_space

    def _convert_obs(self, obs):
        """
        Override with desired observation conversion
        """
        # return convert_sample(obs, self.corl_ma_env.observation_space, self.observation_space)
        # convert corl obs to sheeprl obs
        # TODO: genericize
        # position = obs['blue0_ctrl']['Obs_Sensor_Position']['direct_observation']
        # velocity = obs['blue0_ctrl']['Obs_Sensor_Velocity']['direct_observation']
        # inspected_points = obs['blue0_ctrl']['Obs_Sensor_InspectedPoints']['direct_observation']
        # uninspected_points = obs['blue0_ctrl']['Obs_Sensor_UninspectedPoints']['direct_observation']
        # sun_angle = obs['blue0_ctrl']['Obs_Sensor_SunAngle']['direct_observation']

        # sheeprl_obs = np.append(np.append(np.append(np.append(position, velocity), inspected_points), uninspected_points), sun_angle)
        # return sheeprl_obs

        # generic obs conversion
        sheeprl_obs = np.array([])
        for keys in self.obs_keys:
            value = access_obs(keys, 0, obs)
            if isinstance(value, np.ndarray):
                sheeprl_obs = np.append(sheeprl_obs, value)
            else:
                sheeprl_obs = np.append(sheeprl_obs, np.array([value]))
        return sheeprl_obs





# from __future__ import annotations

# from typing import Any, Dict, SupportsFloat, Tuple

# import mo_gymnasium as mo_gym
# import gymnasium as gym

# from dreamer_vfd.utils.imports import _IS_MO_GYM_AVAILABLE

# if not _IS_MO_GYM_AVAILABLE:
#     raise ModuleNotFoundError(_IS_MO_GYM_AVAILABLE)

# # try:
# #     from safe_autonomy_simulation.gym_envs.inspection_env import InspectionEnv
# # except:
# #     print("safe-autonomy-simulation not installed")

# from corl.environment.multi_agent_env import ACT3MultiAgentEnv
# from corl.test_utils import full_training
# from corl.train_rl import build_experiment, parse_corl_args
# from corl.episode_parameter_providers.remote import RemoteEpisodeParameterProvider
# from corl.libraries.factory import Factory
# from corl.environment.base_multi_agent_env import BaseCorlMultiAgentEnv
# import gc
# import gymnasium
# import flatten_dict
# import ray
# # from corl.experiments.base_experiment import BaseExperiment, BaseExperimentValidator, ExperimentFileParse


# class CoRLGym(gymnasium.Env):

#     def __init__(self, cfg: str):
#         # Parse configs
#         experiment_config = cfg
#         ppo_rllib_config = {
#             "rollout_fragment_length": 10,
#             "train_batch_size": 10,
#             "sgd_minibatch_size": 10,
#             "num_workers": 1,
#             "num_cpus_per_worker": 1,
#             "num_envs_per_worker": 1,
#             "num_cpus_for_driver": 1,
#             "num_gpus_per_worker": 0,
#             "num_gpus": 0,
#             "num_sgd_iter": 30,
#             "seed": 1,
#         }  # TODO: stop criteria? ckpt freq?


#         tmp_path = "/opt/project/dreamer_vfd/logs/default_corl_training"
#         args = parse_corl_args(["--cfg", experiment_config])
#         experiment_class, experiment_file_validated = build_experiment(args)

#         # TODO: remove?
#         self.update_rllib_experiment_for_test(experiment_class, experiment_file_validated, ppo_rllib_config, tmp_path)
#         # experiment_class.config.tune_config["stop"]["training_iteration"] = 2
#         # experiment_class.config.tune_config["keep_checkpoints_num"] = 1
#         # experiment_class.run_experiment(experiment_file_validated)


#         # set up from RllibExperiment.run_experiment()
#         rllib_config = experiment_class._select_rllib_config(args.compute_platform)

#         # experiment_class.initialize_ray(args.compute_platform, args.debug)

#         experiment_class.config.env_config["agents"], experiment_class.config.env_config["agent_platforms"] = experiment_class.create_agents(
#             experiment_file_validated.platform_config, experiment_file_validated.agent_config
#         )

#         if experiment_file_validated.output:
#             experiment_class.config.env_config["output_path"] = str(experiment_file_validated.output)
#             # experiment_class.config.tune_config["storage_path"] = str(experiment_file_validated.output)

#         if experiment_file_validated.name:
#             experiment_class.config.env_config["TrialName"] = experiment_file_validated.name

#         experiment_class._add_trial_creator()

#         if not experiment_class.config.ray_config["local_mode"]:
#             experiment_class.config.env_config["episode_parameter_provider"] = RemoteEpisodeParameterProvider.wrap_epp_factory(
#                 Factory(**experiment_class.config.env_config["episode_parameter_provider"]),
#                 actor_name=BaseCorlMultiAgentEnv.episode_parameter_provider_name,
#             )

#             for agent_name, agent_configs in experiment_class.config.env_config["agents"].items():
#                 agent_configs.class_config.config["episode_parameter_provider"] = RemoteEpisodeParameterProvider.wrap_epp_factory(
#                     Factory(**agent_configs.class_config.config["episode_parameter_provider"]), agent_name
#                 )
#         # tmp_env: ACT3MultiAgentEnv = experiment_class.create_environment()
#         tmp_env = ACT3MultiAgentEnv(experiment_class.config.env_config)
#         experiment_class.config.env_config["epp_registry"] = tmp_env.config.epp_registry
#         policies, train_policies, available_policies = experiment_class.create_policies(tmp_env)

#         experiment_class._update_rllib_config(rllib_config, train_policies, policies, experiment_file_validated, available_policies)
#         # experiment_class._update_tune_config()

#         experiment_class._enable_episode_parameter_provider_checkpointing()

#         search_class = None
#         if experiment_class.config.hparam_search_class is not None:
#             if experiment_class.config.hparam_search_config is not None:
#                 search_class = experiment_class.config.hparam_search_class(**experiment_class.config.hparam_search_config)
#             else:
#                 search_class = experiment_class.config.hparam_search_class()
#             search_class.add_algorithm_hparams(rllib_config, experiment_class.config.tune_config)

#         experiment_class.on_configuration_end(experiment_file_validated, rllib_config)

#         # if experiment_class.config.configuration_only:
#         #     return
#         # this environment may have initialized something on worker process, so just be to sure it is not going to collide
#         # with anything
#         del tmp_env
#         gc.collect()

#         # self.env = experiment_class.create_environment()
#         self.env = ACT3MultiAgentEnv(experiment_class.config.env_config)

#         # super().__init__(env)

#         # self.observation_space.seed(seed)
#         # self.action_space.seed(seed)

#         # Set up obs and action space
#         # action space
#         # self.action_space = self.env.action_space['blue0_ctrl'] # TODO: flatten obs space instead of remove top level
#         self.action_space = gymnasium.spaces.Dict(flatten_dict.flatten(self.env.action_space))
#         # observation space
#         # self.observation_space = self.env.observation_space['blue0_ctrl']
#         self.observation_space = gymnasium.spaces.Dict(flatten_dict.flatten(self.env.observation_space))
#         # reward range
#         # self.reward_range
#         # spec
#         # metadata
#         # np random
#         self.np_random = self.env.rng

#         # shut down ray cluster
#         ray.shutdown()
#         # self.action_space = gymnasium.spaces.Box(1,1,[1])
#         # self.observation_space = gymnasium.spaces.Box(1,1,[1])


#     def step(self, action: Any) -> tuple[Any, SupportsFloat, bool, bool, dict[str, Any]]:
#         # convert action to action_dict?
#         return self.env.step(action)

#     def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[Any, dict[str, Any]]:
#         return self.env.reset(seed)

#     def render(self):
#         ...

#     def close(self):
#         ...

#     def update_rllib_experiment_for_test(self, experiment_class, experiment_file_validated, test_rllib_config, tmp_path):
#         experiment_class.config.rllib_configs["local"].update(test_rllib_config)
#         if "model" in experiment_class.config.rllib_configs["local"]:
#             experiment_class.config.rllib_configs["local"]["model"].reset()

#         experiment_class.config.ray_config["ignore_reinit_error"] = True
#         if "_temp_dir" in experiment_class.config.ray_config:
#             del experiment_class.config.ray_config["_temp_dir"]
#         experiment_class.config.env_config["output_path"] = str(tmp_path + "/training")
#         experiment_class.config.tune_config["stop"]["training_iteration"] = 1
#         experiment_class.config.tune_config["storage_path"] = str(tmp_path + "/training")
#         experiment_class.config.tune_config["checkpoint_freq"] = 1
#         experiment_class.config.tune_config["max_failures"] = 1
#         experiment_file_validated.compute_platform = "local"
