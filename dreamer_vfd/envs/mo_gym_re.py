from __future__ import annotations

from typing import Any, Dict, SupportsFloat, Tuple

import mo_gymnasium as mo_gym
import gymnasium as gym
import numpy as np

from dreamer_vfd.utils.imports import _IS_MO_GYM_AVAILABLE

if not _IS_MO_GYM_AVAILABLE:
    raise ModuleNotFoundError(_IS_MO_GYM_AVAILABLE)

# try:
#     from safe_autonomy_simulation.gym_envs.inspection_env import InspectionEnv
# except:
#     print("safe-autonomy-simulation not installed")
# try:
#     # from safe_autonomy_sims.gym.inspection.inspection_v0 import InspectionEnv
#     from dreamer_vfd.envs.mo_sas_gyms import MOInspectionEnv
# except:
#     print("safe-autonomy-sims not installed")


class MOGymWrapper(gym.Wrapper):
    """Wrapper for a mo-gymansium environment. Instead of return reward as a numpy array, we
    return the scalar reward and add the component rewards to the info dict individually.

    The names for the componenet rewards are specified in the component_reward_config key in
    the environment configuration.

    The component reward config should include the name of the reward as the dict key. In the
    dict, there should be an 'index' key to specify which index in the mo gym array the reward
    name corresponds to. Optionally, there is a 'scale' key to multiply the component reward by.
    This is used in a case like lunar lander where the step function adds component rewards that
    are not scaled the same individually as in the scalar reward.

    See sheeprl.configs.env.mo_lundar_lander.yaml as an example.
    """

    def __init__(
        self, id: str, reward_config: Dict[str, Any], seed: int | None = None, **kwargs
    ) -> None:

        env = mo_gym.make(env_name=id, **kwargs)

        super().__init__(env)

        self.observation_space.seed(seed)
        self.action_space.seed(seed)

        self.reward_config = reward_config

    def step(
        self, action: Any
    ) -> Tuple[Any, SupportsFloat, bool, bool, Dict[str, Any]]:
        # call step on mo gym env
        obs, reward, terminated, truncated, info = self.env.step(action)

        # scale component rewards based on config and add to info
        # some envs scale some rewards to zero if the episode is done (like lunar lander)
        # this is on the person running the env to figure out and add the necessary scale
        # and scale_if_done keys
        # scale_key = "scale_if_done" if terminated else "scale"
        scale_key = 'scale'
        scaled_reward = 0.0
        for k, v in self.reward_config.items():
            scaled_comp_reward = reward[v["index"]] * v.get(scale_key, 1.0)
            info[k] = scaled_comp_reward
            scaled_reward += scaled_comp_reward

        # # set reward to actual reward
        # reward = info.get("original_reward", sum(reward))
        # REWARD SCALING EXPERIMENT
        # Get and return scaled reward

        return obs, scaled_reward, terminated, truncated, info


class ScalarMOGymWrapper(gym.Wrapper):
    """Wrapper for a mo-gymansium environment. Instead of return reward as a numpy array, we
    return the scalar reward and add the component rewards to the info dict individually.

    The names for the componenet rewards are specified in the component_reward_config key in
    the environment configuration.

    The component reward config should include the name of the reward as the dict key. In the
    dict, there should be an 'index' key to specify which index in the mo gym array the reward
    name corresponds to. Optionally, there is a 'scale' key to multiply the component reward by.
    This is used in a case like lunar lander where the step function adds component rewards that
    are not scaled the same individually as in the scalar reward.

    See sheeprl.configs.env.mo_lundar_lander.yaml as an example.
    """

    def __init__(self, id: str, reward_config: Dict[str, Any], seed: int | None = None, **kwargs) -> None:

        env = mo_gym.make(env_name=id, **kwargs)
        # env = mo_gym.LinearReward(env)
        scales = [0] * len(reward_config)
        for key, r in reward_config.items():
            scales[r['index']] = r['scale']
        weight = np.array(scales)
        env = mo_gym.LinearReward(env, weight=weight)

        super().__init__(env)

        self.observation_space.seed(seed)
        self.action_space.seed(seed)


class ScalarInspectionGymWrapper(gym.Wrapper):
    """Wrapper for an Inspection gymnasium environment. Instead of return reward as a numpy array, we
    return the scalar reward and add the component rewards to the info dict individually.

    The names for the componenet rewards are specified in the component_reward_config key in
    the environment configuration.

    The component reward config should include the name of the reward as the dict key. In the
    dict, there should be an 'index' key to specify which index in the mo gym array the reward
    name corresponds to. Optionally, there is a 'scale' key to multiply the component reward by.
    This is used in a case like lunar lander where the step function adds component rewards that
    are not scaled the same individually as in the scalar reward.

    See sheeprl.configs.env.mo_lundar_lander.yaml as an example.
    """

    def __init__(self, id: str, seed: int | None = None, **kwargs) -> None:

        env = mo_gym.make(env_name=id, **kwargs)

        super().__init__(env)

        self.observation_space.seed(seed)
        self.action_space.seed(seed)
