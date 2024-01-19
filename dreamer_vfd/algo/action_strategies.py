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

class BaseActionStrategy(abc.ABC):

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

    def __init__(self):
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
        actions, _ = self.greedy_strategy.get_action(player, obs, mask=mask)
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

    def __init__(self, recurrent_state_size: int, stochastic_size: int, discrete_size: int):
        self.imagination_horizon = 16
        self.noise_level = 0.5 #? I think we can get this from config...?
        self.num_trajectories = 10 # TODO: thread these*

        self.recurrent_state_size = recurrent_state_size
        self.stochastic_size = stochastic_size
        self.discrete_size = discrete_size
        self.visualization_data = None

    def get_visualization_data(self):
        return self.visualization_data

    def imagine_trajectory(self, player, obs):
        """
        imagine_trajectory is responsible for using the player's world model to imagine
        a forward trajectory and return the predicted rewards and visualization data
        """
        batch_size = 1
        sequence_length = 1
        stoch_state_size = self.stochastic_size * self.discrete_size
        recurrent_state = torch.zeros(1, batch_size, self.recurrent_state_size, device=player.device)
        posterior = torch.zeros(1, batch_size, self.stochastic_size, self.discrete_size, device=player.device)
        recurrent_states = torch.empty(sequence_length, batch_size, self.recurrent_state_size, device=player.device)
        priors_logits = torch.empty(sequence_length, batch_size, stoch_state_size, device=player.device)
        posteriors = torch.empty(sequence_length, batch_size, self.stochastic_size, self.discrete_size, device=player.device)
        posteriors_logits = torch.empty(sequence_length, batch_size, stoch_state_size, device=player.device)

        # Embed observations from the environment
        embedded_obs = player.world_model.encoder(obs)
        # # Embed observations # TODO: recurrent_state + stochastic_state setting
        # embedded_obs = player.encoder(obs)
        # player.recurrent_state = player.rssm.recurrent_model(
        #     torch.cat((player.stochastic_state, player.actions), -1), player.recurrent_state
        # )
        # _, player.stochastic_state = player.rssm._representation(player.recurrent_state, embedded_obs)
        # player.stochastic_state = player.stochastic_state.view(
        #     *player.stochastic_state.shape[:-2], player.stochastic_size * player.discrete_size
        # )

        # TODO: exploration action
        first_action = torch.cat(player.actor(embedded_obs.detach()), dim=-1) # exploration action strat
        is_first = []   # TODO

        recurrent_state, posterior, _, posterior_logits, prior_logits = player.world_model.rssm.dynamic(
            posterior, recurrent_state, first_action, embedded_obs, is_first
        )
        # recurrent_states[i] = recurrent_state
        # priors_logits[i] = prior_logits
        # posteriors[i] = posterior
        # posteriors_logits[i] = posterior_logits
        # latent_states = torch.cat((posteriors.view(*posteriors.shape[:-2], -1), recurrent_states), -1)

        # Behaviour Learning
        imagined_prior = posteriors.detach().reshape(1, -1, stoch_state_size)
        recurrent_state = recurrent_states.detach().reshape(1, -1, self.recurrent_state_size)
        imagined_latent_state = torch.cat((imagined_prior, recurrent_state), -1)
        imagined_trajectories = torch.empty(
            self.imagination_horizon + 1,
            1,  # sequence length * batch size...
            stoch_state_size + self.recurrent_state_size,
            device=player.device,
        )
        imagined_trajectories[0] = imagined_latent_state
        imagined_actions = torch.empty(
            self.imagination_horizon + 1,
            1,  # sequence length * batch size...
            2,  # action space length TODO: get from actor output? or other source
            device=player.device,
        )
        action = torch.cat(player.actor(imagined_latent_state.detach())[0], dim=-1)
        imagined_actions[0] = action

        # Imagine trajectory in the latent space
        for i in range(1, self.imagination_horizon + 1):
            imagined_prior, recurrent_state = player.world_model.rssm.imagination(imagined_prior, recurrent_state, action)
            imagined_prior = imagined_prior.view(1, -1, stoch_state_size)
            imagined_latent_state = torch.cat((imagined_prior, recurrent_state), -1)
            imagined_trajectories[i] = imagined_latent_state
            action = torch.cat(player.actor(imagined_latent_state.detach())[0], dim=-1) # exploration action strat
            imagined_actions[i] = action

        # Predict values, rewards and continues
        decomposed_predicted_values_dict = player.critic(imagined_trajectories)
        decomposed_predicted_values = {
            k: TwoHotEncodingDistribution(v, dims=1).mean for k, v in decomposed_predicted_values_dict.items()
        }
        decomposed_predicted_rewards_dict = player.world_model.reward_model(imagined_trajectories)
        # decomposed reward dict distributions
        decomposed_predicted_rewards = {
            k: TwoHotEncodingDistribution(v, dims=1).mean for k, v in decomposed_predicted_rewards_dict.items()
        }

        # Collect predicted rewards, action, and visualization data
        # TODO: sum rewards over trajectory or take final state's rewards?
        predicted_reward = 0 # DEBUG

        for tensor in decomposed_predicted_values.values():
            tensor.to("cpu")

        for tensor in decomposed_predicted_rewards.values():
            tensor.to("cpu")

        # Pass imagined latent trajetory to observation model to decode into obs
        imagined_obs = player.world_model.observation_model(imagined_trajectories)['obs']

        imagination_data = {
            "imagined_obs": imagined_obs.to('cpu'),
            "imagined_actions": imagined_actions.to('cpu'),
            "imagined_values": decomposed_predicted_values,
            "imagined_rewards": decomposed_predicted_rewards,
        }
        # TODO: extend to non VFD dreamer

        return first_action, predicted_reward, imagination_data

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
        # Run multiple trajectories
        # TODO: multiprocess
        #       need 'spawn' method: https://stackoverflow.com/questions/58333563/multiprocessing-using-cuda
        #       need multiple GPU devices
        #       not sure resources currently used for training -> would multiprocessing on this conflict with training GPUs?
        # with Pool(self.num_trajectories) as pool:
        #     # Start multiple processes, each imagining a single trajectory
        #     results = pool.map(self.imagine_trajectory, [(player,obs)] * self.num_trajectories)
        action = None
        best_predicted_reward = 0.0
        best_visualization_data = {}
        for _ in range(0, self.num_trajectories):
            first_action, predicted_reward, imagined_data = self.imagine_trajectory(player, obs)
            if predicted_reward > best_predicted_reward:
                action = first_action
                best_predicted_reward = predicted_reward
                best_visualization_data = imagined_data

        # Select the action and data from the best performing imagined trajectory

        # Store visualization data
        self.visualization_data = best_visualization_data

        # actions, _ = player.actor(torch.cat((player.stochastic_state, player.recurrent_state), -1), is_training, mask)
        # player.actions = torch.cat(actions, -1)
        return action
