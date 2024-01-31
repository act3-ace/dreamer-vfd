"""
This module defines the based ActionStrategy class as well as several subclasses.
ActionStrategies are responsible for the Player's selection of an action given the current observations.
This enables the implementation of imagination-based action selection (including tree search variations)
for training and evaluation, using DreamerV3's world model.

Author: John McCarroll
"""
from __future__ import annotations
import abc
from typing import Any, Dict, List, Callable, Optional, Sequence, Tuple, Union, no_type_check
import torch
from torch import Tensor, device, nn
import dreamer_vfd.algo.agent as agent
import numpy as np
from sheeprl.utils.distribution import (
    OneHotCategoricalStraightThroughValidateArgs,
    OneHotCategoricalValidateArgs,
    TruncatedNormal,
)
from torch.distributions import Distribution, Independent, Normal, TanhTransform, TransformedDistribution
from multiprocessing import Pool
from sheeprl.utils.distribution import (
    MSEDistribution,
    OneHotCategoricalValidateArgs,
    SymlogDistribution,
    TwoHotEncodingDistribution,
)
from lightning.fabric.wrappers import _FabricModule
import math
from operator import add
import copy


class BaseActionStrategy(abc.ABC):

    def __init__(self, **kwargs):
        pass

    @abc.abstractmethod
    def get_action(
        self,
        player: agent.PlayerDV3,
        obs: Dict[str, Tensor],
        is_training: bool = True,
        mask: Optional[Dict[str, np.ndarray]] = None,
        **kwargs
    ):
        raise NotImplementedError()


class DefaultGreedyActionStrategy(BaseActionStrategy):
    """
    DefaultGreedyActionStrategy implements the original sheeprl greedy action strategy.
    """

    def get_action(
        self,
        player: agent.PlayerDV3,
        obs: Dict[str, Tensor],
        is_training: bool = True,
        mask: Optional[Dict[str, np.ndarray]] = None,
        **kwargs
    ):
        """
        Return the greedy action.

        Args:
            obs (Dict[str, Tensor]): the current observations.
            is_training (bool): whether it is training.
                Default to True.

        Returns:
            The actions the agent has to perform.
        """
        embedded_obs = player.encoder(obs)
        player.recurrent_state = player.rssm.recurrent_model(
            torch.cat((player.stochastic_state, player.actions), -1), player.recurrent_state
        )
        _, player.stochastic_state = player.rssm._representation(player.recurrent_state, embedded_obs)
        player.stochastic_state = player.stochastic_state.view(
            *player.stochastic_state.shape[:-2], player.stochastic_size * player.discrete_size
        )
        actions, _ = player.actor(torch.cat((player.stochastic_state, player.recurrent_state), -1), is_training, mask)
        player.actions = torch.cat(actions, -1)
        return actions


class DefaultExplorationActionStrategy(BaseActionStrategy):
    """
    DefaultExplorationActionStrategy implements the original sheeprl exploration action strategy.
    """

    def __init__(self, **kwargs):
        self.greedy_strategy = DefaultGreedyActionStrategy()

    def get_action(
        self,
        player: agent.PlayerDV3,
        obs: Dict[str, Tensor],
        is_training: bool = True,
        mask: Optional[Dict[str, np.ndarray]] = None,
        **kwargs
    ):
        """
        Return the actions with a certain amount of noise for exploration.

        Args:
            obs (Dict[str, Tensor]): the current observations.
            is_continuous (bool): whether or not the actions are continuous.

        Returns:
            The actions the agent has to perform.
        """
        assert 'is_continuous' in kwargs, "Required kwarg `is_continuous` not provided"
        actions = self.greedy_strategy.get_action(player, obs, mask=mask)
        if kwargs['is_continuous']:
            player.actions = torch.cat(actions, -1)
            if player.expl_amount > 0.0:
                player.actions = torch.clip(Normal(player.actions, player.expl_amount).sample(), -1, 1)
            expl_actions = [player.actions]
        else:
            expl_actions = []
            for act in actions:
                sample = (
                    OneHotCategoricalValidateArgs(logits=torch.zeros_like(act), validate_args=False)
                    .sample()
                    .to(player.device)
                )
                expl_actions.append(
                    torch.where(torch.rand(act.shape[:1], device=player.device) < player.expl_amount, sample, act)
                )
            player.actions = torch.cat(expl_actions, -1)
        return tuple(expl_actions)


class GreedyImaginationActionStrategy(BaseActionStrategy):
    """
    GreedyImaginationActionStrategy is responsible for leveraging PlayerDV3's world model to imagine several
    trajectories and selecting the action that lead to the highest predicted reward (at the end of the imagination
    horizon).
    """

    def __init__(self, recurrent_state_size: int, stochastic_size: int, discrete_size: int, world_model: _FabricModule, critic: _FabricModule):
        self.imagination_horizon = 16
        self.noise_level = 0.5 #? I think we can get this from config...?
        self.num_trajectories = 10 # TODO: thread these*
        self.world_model = world_model
        self.critic = critic
        self.exploration_strategy = DefaultExplorationActionStrategy()
        self.recurrent_state_size = recurrent_state_size
        self.stochastic_size = stochastic_size
        self.discrete_size = discrete_size
        self.visualization_data = None

    def get_visualization_data(self):
        return self.visualization_data

    def get_action(
        self,
        player: agent.PlayerDV3,
        obs: Dict[str, Tensor],
        is_training: bool = True,
        mask: Optional[Dict[str, np.ndarray]] = None,
        **kwargs
    ):
        """
        Run the specified number of imagined trajectories, then select the first action of
        the best performing trajectory and its visualization data.

        Args:
            obs (Dict[str, Tensor]): the current observations.
            is_training (bool): whether it is training.
                Default to True.

        Returns:
            The actions the agent has to perform.
        """
        # TODO: concatenate actions and latent_states -> run imagination in parallel
        assert 'is_continuous' in kwargs, "Required kwarg `is_continuous` not provided"
        num_envs = obs['obs'].shape[1]
        best_actions = [None] * num_envs
        best_predicted_rewards = [-math.inf] * num_envs
        best_visualization_data = [{}] * num_envs

        # Repeat elements in the second dimension to create channels for multiple imagined trajectories
        obs['obs'] = torch.repeat_interleave(obs['obs'], self.num_trajectories, dim=1)

        with torch.no_grad():   # TODO: Do we want gradients of any of these trajectories?
            sequence_length = 1
            stoch_state_size = self.stochastic_size * self.discrete_size

            # Save and duplicate dimensions of Player's actions, recurrent_state, and stochastic_state
            imagination_player = copy.deepcopy(player)
            imagination_player.actions = torch.repeat_interleave(imagination_player.actions, self.num_trajectories, dim=1)
            imagination_player.recurrent_state = torch.repeat_interleave(imagination_player.recurrent_state, self.num_trajectories, dim=1)
            imagination_player.stochastic_state = torch.repeat_interleave(imagination_player.stochastic_state, self.num_trajectories, dim=1)

            first_actions = self.exploration_strategy.get_action(imagination_player, obs, is_training, mask, is_continuous=kwargs['is_continuous'])[0]
            embedded_obs = player.encoder(obs)
            is_first = torch.Tensor([0.0]).to(player.device) # TODO: fix: defaulting to 'not' first step

            # Get posterior from RSSM
            recurrent_state = imagination_player.recurrent_state
            total_trajectories = recurrent_state.shape[1]
            posterior = torch.zeros(1, total_trajectories, self.stochastic_size, self.discrete_size, device=imagination_player.device)
            recurrent_state, posterior, _, posterior_logits, prior_logits = self.world_model.rssm.dynamic(
                posterior, recurrent_state, first_actions, embedded_obs, is_first
            )

            # Set up for imagined trajectory
            imagined_prior = posterior.detach().reshape(1, -1, stoch_state_size)
            recurrent_state = recurrent_state.detach().reshape(1, -1, self.recurrent_state_size)
            imagined_latent_state = torch.cat((imagined_prior, recurrent_state), -1)
            imagined_trajectories = torch.empty(
                self.imagination_horizon + 1,
                sequence_length * total_trajectories,
                stoch_state_size + self.recurrent_state_size,
                device=imagination_player.device,
            )
            imagined_trajectories[0] = imagined_latent_state
            imagined_actions = torch.empty(
                self.imagination_horizon + 1,
                sequence_length * total_trajectories,
                first_actions.shape[-1],                # size of action space
                device=imagination_player.device,
            )
            # actions = torch.cat(imagination_player.actor(imagined_latent_state.detach())[0], dim=-1) # TODO: action should explore
            #############
            # TODO: debug
            imagined_obs = {"obs": imagined_latent_state.detach()}
            actions = self.exploration_strategy.get_action(imagination_player, imagined_obs, is_training, mask, is_continuous=kwargs['is_continuous'])[0]
            actions = torch.cat(actions, dim=-1)
            #############
            imagined_actions[0] = actions

            # Imagine trajectory in the latent space
            for i in range(1, self.imagination_horizon + 1):
                imagined_prior, recurrent_state = imagination_player.rssm.imagination(imagined_prior, recurrent_state, actions)
                imagined_prior = imagined_prior.view(1, -1, stoch_state_size)
                imagined_latent_state = torch.cat((imagined_prior, recurrent_state), -1)
                imagined_trajectories[i] = imagined_latent_state
                # actions = torch.cat(imagination_player.actor(imagined_latent_state.detach())[0], dim=-1) #TODO: exploration action strat
                #############
                # TODO: debug
                imagined_obs = {"obs": imagined_latent_state.detach()}
                actions = self.exploration_strategy.get_action(imagination_player, imagined_obs)
                actions = torch.cat(actions[0], dim=-1)
                #############
                imagined_actions[i] = actions

            # Predict values and rewards
            predicted_values = self.critic(imagined_trajectories)
            predicted_rewards = self.world_model.reward_model(imagined_trajectories)

            if isinstance(predicted_values, dict) and isinstance(predicted_rewards, dict):
                # handle DVF
                predicted_values_sample = {
                    k: TwoHotEncodingDistribution(v, dims=1).mean for k, v in predicted_values.items()
                }
                # decomposed reward dict distributions
                predicted_rewards_sample = {
                    k: TwoHotEncodingDistribution(v, dims=1).mean for k, v in predicted_rewards.items()
                }

                # Collect predicted rewards, action, and visualization data
                # TODO: take final state's rewards instead of sum?
                sum_predicted_rewards = [0.0] * total_trajectories
                for component, tensor in predicted_rewards_sample.items():
                    step_rewards = [tensor[:, trajectory_index:trajectory_index+1, :].sum().item() for trajectory_index in range(0, total_trajectories)]
                    sum_predicted_rewards = list(map(add, sum_predicted_rewards, step_rewards))

                for tensor in predicted_values_sample.values():
                    tensor.to("cpu")

                for tensor in predicted_rewards_sample.values():
                    tensor.to("cpu")
            else:
                # handle scalar value function
                predicted_values_sample = TwoHotEncodingDistribution(predicted_values, dims=1).mean
                predicted_rewards_sample = TwoHotEncodingDistribution(predicted_rewards, dims=1).mean
                # Collect predicted rewards, action, and visualization data
                sum_predicted_rewards = [predicted_rewards_sample[:, trajectory_index:trajectory_index+1, :].sum().item() for trajectory_index in range(0, total_trajectories)]
                predicted_values_sample.to('cpu')
                predicted_rewards_sample.to('cpu')

            # Pass imagined latent trajetory to observation model to decode into obs
            imagined_obs = self.world_model.observation_model(imagined_trajectories)['obs']

            imagination_data = {
                "imagined_obs": imagined_obs.to('cpu'),
                "imagined_actions": imagined_actions.to('cpu'),
                "imagined_values": predicted_values_sample,
                "imagined_rewards": predicted_rewards_sample,
            }

        # parse best trajectories for each environment
        for env_index in range(0, num_envs):
            env_start_index = env_index * self.num_trajectories
            env_end_index = (env_index * self.num_trajectories) + self.num_trajectories - 1
            best_trajectory_index = env_start_index + sum_predicted_rewards[env_start_index:env_end_index].index(max(sum_predicted_rewards[env_start_index:env_end_index]))
            best_actions[env_index] = first_actions[:, best_trajectory_index:best_trajectory_index+1, :]
            # TODO: debug
            best_predicted_rewards[env_index] = predicted_rewards[best_trajectory_index]
            best_visualization_data[env_index] = {key: tensor[:, best_trajectory_index:best_trajectory_index+1, :] if not isinstance(tensor, dict) else {component: subtensor[:, best_trajectory_index:best_trajectory_index+1, :] for component, subtensor in tensor.items()} for key, tensor in imagination_data.items()}

        # Store visualization data from the best performing imagined trajectories
        self.visualization_data = best_visualization_data

        if is_training:
            best_actions = tuple(best_actions)
        return best_actions
