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
This module defines the nessecary classes for running CoRL environments in Sheeprl.
This includes an abstract CoRLGymEnv, CorlInspectionGym, and SheeprlExperiment classes.
They encapsulate CoRL, parse CoRL experiment configs to set up CoRL experiments
inside a gymnasium wrapper and handle action and observation space conversions, so that
CoRL experiments can be run with Value Function Decomposition in sheeprl.
"""

import typing
from abc import abstractmethod
import numpy as np
from gymnasium import Env
import gymnasium
import copy
from corl.environment.multi_agent_env import ACT3MultiAgentEnv
from pydantic import ImportString
from corl.experiments.base_experiment import BaseExperiment, BaseExperimentValidator, ExperimentFileParse
from corl.train_rl import parse_corl_args, build_experiment


def convert_continuous_nested_spaces_to_box(
    spaces: gymnasium.spaces.Box | gymnasium.spaces.Dict | gymnasium.spaces.Tuple,
    lows: np.ndarray,
    highs: np.ndarray,
    dims: int,
    keys: typing.List[typing.List[str|int]],
    path: typing.List[typing.List[str|int]]
) -> (np.ndarray, np.ndarray, int, typing.List[typing.List]):
    """
    Recursive function to parse nested gymnasium spaces. compiles a list of keys for future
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

def access_obs(
    keys: typing.List[typing.List[str|int]],
    key_index: int,
    obs: gymnasium.spaces.Box | gymnasium.spaces.Dict | gymnasium.spaces.Tuple
) -> float | np.float32:
    """
    Recursive function responsible for accessing values from a CoRL observation using stored
    observation keys.
    """
    if key_index < len(keys) - 1:
        key = keys[key_index]
        key_index += 1
        sub_obs = obs[key]
        return access_obs(keys, key_index, sub_obs)
    else:
        return obs[keys[key_index]]

def assign_actions(
    keys: typing.List[typing.List[str|int]],
    key_index: int,
    action_dict: typing.Dict | typing.OrderedDict,
    action: np.ndarray,
    action_index: int
):
    """
    Recursive function responsible for assigning sheeprl action values into an action_dict
    using stored action_keys and empty_action_dict structure.
    """
    if key_index < len(keys) - 1:
        key = keys[key_index]
        key_index += 1
        sub_action_dict = action_dict[key]
        assign_actions(keys, key_index, sub_action_dict, action, action_index)
    else:
        action_dict[keys[key_index]] = action[action_index]

def construct_action_dict_from_action_space(spaces: gymnasium.spaces.Box | gymnasium.spaces.Dict | gymnasium.spaces.Tuple) -> dict:
    """
    Recursive function responsible for using a nested action space to construct an empty action_dict.
    This function assumes the action space is continuous and makes use of gymnasium.spaces.Box objects.
    """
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


class SheeprlExperiment(BaseExperiment):
    """
    The SheeprlExperiment is an experiment for running the corl envs with Sheeprl.
    """

    def __init__(self, **kwargs) -> None:
        self.config: SheeprlExperimentValidator
        super().__init__(**kwargs)

    @staticmethod
    def get_validator() -> type[SheeprlExperimentValidator]:
        return SheeprlExperimentValidator

    def run_experiment(self, args: ExperimentFileParse) -> None:
        # the experiment class is used to parse the CoRL configs, while sheeprl initializes the
        # CorlInspectionGym and runs training
        pass

class CorlGymEnv(Env):
    """gymnaisum Env that wraps the ACT3MultiAgentEnv so it can be used with other training frameworks"""

    def __init__(self, config: dict[str, typing.Any]) -> None:#, is_mo: bool = False) -> None:
        self.corl_ma_env = ACT3MultiAgentEnv(config)

        # Convert the spaces to gymnasium spaces
        self.action_space = self._convert_action_space()
        self.observation_space = self._convert_obs_space()

        self._episode_length = 0
        # self.is_mo = is_mo

    # def step(self, action):
    #     if self._episode_length == 0:
    #         action = self.action_space.sample()

    #     corl_actions = self._convert_action(action)

    #     trainable_observations, trainable_rewards, trainable_dones, dones, trainable_info = self.corl_ma_env.step(corl_actions)
    #     reward = next(iter(trainable_rewards.values()))

    #     if self.is_mo:
    #         # parse decomposed reward info
    #         if len(self.corl_ma_env.reward_info.keys()) != 1:
    #             # assuming 1 agent for now
    #             raise ValueError("environment's reward_info is either empty or contains more than one agent")
    #         trainable_info = next(iter(self.corl_ma_env.reward_info.values()))
    #         reward = np.array([elem for elem in trainable_info.values()])
    #         trainable_info['original_reward'] = next(iter(trainable_rewards.values()))

    #     return (
    #         self._convert_obs(trainable_observations),
    #         reward,
    #         any(trainable_dones.values()),
    #         any(dones.values()),
    #         trainable_info,
    #     )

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
        # parse CoRL experiment config
        args = parse_corl_args(["--cfg", config])
        experiment_class, experiment_file_validated = build_experiment(args)
        experiment_class.config.env_config["agents"], experiment_class.config.env_config["agent_platforms"] = experiment_class.create_agents(
            experiment_file_validated.platform_config, experiment_file_validated.agent_config
        )
        self.is_mo = is_mo
        super().__init__(experiment_class.config.env_config)

    def step(self, action):
        if self._episode_length == 0:
            action = self.action_space.sample()

        corl_actions = self._convert_action(action)

        trainable_observations, trainable_rewards, trainable_dones, dones, trainable_info = self.corl_ma_env.step(corl_actions)
        reward = next(iter(trainable_rewards.values()))

        if self.is_mo:
            # parse decomposed reward info
            if len(self.corl_ma_env.reward_info.keys()) != 1:
                # assuming 1 agent for now
                raise ValueError("environment's reward_info is either empty or contains more than one agent")
            trainable_info = next(iter(self.corl_ma_env.reward_info.values()))
            reward = np.array([elem for elem in trainable_info.values()])
            trainable_info['original_reward'] = next(iter(trainable_rewards.values()))

        return (
            self._convert_obs(trainable_observations),
            reward,
            any(trainable_dones.values()),
            any(dones.values()),
            trainable_info,
        )

    def _convert_action_space(self):
        """
        Override with desired action space conversion
        """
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
        sheeprl_obs = np.array([])
        for keys in self.obs_keys:
            value = access_obs(keys, 0, obs)
            if isinstance(value, np.ndarray):
                sheeprl_obs = np.append(sheeprl_obs, value)
            else:
                sheeprl_obs = np.append(sheeprl_obs, np.array([value]))
        return sheeprl_obs
