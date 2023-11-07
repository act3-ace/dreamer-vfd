from typing import Any, Callable, Dict, Optional, Union

import torch
from torch import Tensor
from tensordict import TensorDict
import numpy as np


def add_component_rewards_metrics(
        cfg: Dict[str, Any]
) -> None:
    """Adds component rewards to the aggregator to be tracked

    Args:
        cfg (Dict[str, Any]): run configuration
    """
    for reward_name in cfg.env.component_reward_config:
        cfg.metric.aggregator.metrics[f'Rewards/{reward_name}_rew_avg'] = {
            '_target_': 'torchmetrics.MeanMetric',
            'sync_on_compute': False
        }
        cfg.metric.aggregator.metrics[f'Loss/{reward_name}_reward_loss'] = {
            '_target_': 'torchmetrics.MeanMetric',
            'sync_on_compute': False
        }

def add_component_rewards_to_step_data(
        step_data: TensorDict,
        infos: Dict[str, Any],
        env_cfg: Dict[str, Any]
) -> None:
    component_reward_cfg = env_cfg.component_reward_config
    num_envs = env_cfg.num_envs
    for k in component_reward_cfg:
        step_data[k] = torch.from_numpy(infos[k]).view(num_envs, -1).float()

def transfer_component_rewards(
        dict_to: Union[TensorDict, Dict],
        dict_from: Union[TensorDict, Dict],
        env_cfg: Dict[str, Any],
        transformation_fn: Optional[Callable]
) -> None:
    component_reward_cfg = env_cfg.component_reward_config
    num_envs = env_cfg.num_envs
    for k in component_reward_cfg:
        dict_to[k] = transformation_fn(dict_from[k])

def reconcile_final_infos(
        infos_dict: Dict[str, Any],
        env_cfg: Dict[str, Any]
) -> Dict[str, Any]:
    """Forms a dict of all env's last component rewards.
    
    The gymnasium async_vector_env will move the info dict of an env's last step to the
    'final_info' key in the info dict. This means when an episode ends, we need to get the
    component rewards from the final_info key. This is complicated when running multiple
    environments since an episode that did not end on this step will still hold the component
    rewards at the top level of the info dict. This method reconciles that.

    Args:
        infos_dict (Dict[str, Any]): info dict for multiple environments.
        env_cfg (Dict[str, Any]): environment configuration that hold component_reward_config

    Returns:
        Dict[str, Any]: contains component rewards for all env's last step, done or not.
    """
    # do nothing if no episodes ended
    if 'final_info' not in infos_dict:
        return infos_dict

    new_info = dict()
    for k in env_cfg.component_reward_config:
        new_info[k] = np.zeros((env_cfg.num_envs, 1), dtype=np.float32)

    for i, info in enumerate(infos_dict['final_info']):
        if not info:
            for k in env_cfg.component_reward_config:
                new_info[k][i] = infos_dict[k][i]
        else:
            for k in env_cfg.component_reward_config:
                new_info[k][i] = info[k]

    return new_info

def sum_and_scale_reward_loss(
        reward_loss_scale: Union[str, float],
        reward_loss_dict: Dict[str, Tensor],
) -> Tensor:
    """Sums all values in the reward loss dictionary and scales the values according to
    reward_loss_scale.

    Currently supported scales are any float value, "none", and "num_rewards". The "none"
    value will do nothing. The "num_rewards" value will divide the sum of all the reward
    losses by the number of reward predictions in reward_loss_dict. That will either be the
    number of component rewards or the number of component rewards + 1 if also predicting the
    original reward. 

    Args:
        reward_loss_scale (Union[str, float]): scale to use
        reward_loss_dict (Dict[str, Tensor]): dictionary of individual reward losses. Can contain
        only component rewards or component rewards and the original reward.

    Raises:
        NotImplementedError: If a scale provided is not a float, "none", or "num_rewards".

    Returns:
        Tensor: the scaled reward loss sum
    """
    reward_loss_sum = sum(reward_loss_dict.values())
    if isinstance(reward_loss_scale, float):
        return reward_loss_sum * reward_loss_scale
    if 'none' == reward_loss_scale:
        return reward_loss_sum
    if 'num_rewards' == reward_loss_scale:
        # TODO use torch.div()?? or multiply by 1 / len(reward_loss_dict)??
        return reward_loss_sum / len(reward_loss_dict)
    raise NotImplementedError(f'Reward loss scale "{reward_loss_scale}" is not implemented.')
