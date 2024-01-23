"""
This module defines the based ActionStrategy class as well as several subclasses.
ActionStrategies are responsible for the Player's selection of an action given the current observations.
This enables the implementation of imagination-based action selection (including tree search variations)
for training and evaluation, using DreamerV3's world model.

Author: John McCarroll
"""
from __future__ import annotations
import abc
import math
from operator import add
from typing import Dict, Optional

import numpy as np
import torch
from torch import Tensor
from torch.distributions import Normal

from sheeprl.utils.distribution import (
    OneHotCategoricalValidateArgs,
    TwoHotEncodingDistribution,
)
from lightning.fabric.wrappers import _FabricModule

import dreamer_vfd.algo.agent as agent


class BaseActionStrategy(abc.ABC):
    """
    BaseActionStrategy base class for choosing an action with the player
    """

    def __init__(self, **kwargs):
        pass

    @abc.abstractmethod
    def get_action(
        self,
        player: agent.PlayerDV3,
        obs: Dict[str, Tensor],
        is_training: bool = True,
        mask: Optional[Dict[str, np.ndarray]] = None,
        **kwargs,
    ):
        """
        get_action returns the action according to the given strategy

        Args:
            player (agent.PlayerDV3): Dreamer Player
            obs (Dict[str, Tensor]): observation of the environment
            is_training (bool, optional): whether we inference is for training or evaluation.
                Defaults to True.
            mask (Optional[Dict[str, np.ndarray]], optional): _description_. Defaults to None.
        """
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
        **kwargs,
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
            torch.cat((player.stochastic_state, player.actions), -1),
            player.recurrent_state,
        )
        _, player.stochastic_state = player.rssm._representation(
            player.recurrent_state, embedded_obs
        )
        player.stochastic_state = player.stochastic_state.view(
            *player.stochastic_state.shape[:-2],
            player.stochastic_size * player.discrete_size,
        )
        actions, _ = player.actor(
            torch.cat((player.stochastic_state, player.recurrent_state), -1),
            is_training,
            mask,
        )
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
        **kwargs,
    ):
        """
        Return the actions with a certain amount of noise for exploration.

        Args:
            obs (Dict[str, Tensor]): the current observations.
            is_continuous (bool): whether or not the actions are continuous.

        Returns:
            The actions the agent has to perform.
        """
        assert "is_continuous" in kwargs, "Required kwarg `is_continuous` not provided"
        actions = self.greedy_strategy.get_action(player, obs, mask=mask)
        if kwargs["is_continuous"]:
            player.actions = torch.cat(actions, -1)
            if player.expl_amount > 0.0:
                player.actions = torch.clip(
                    Normal(player.actions, player.expl_amount).sample(), -1, 1
                )
            expl_actions = [player.actions]
        else:
            expl_actions = []
            for act in actions:
                sample = (
                    OneHotCategoricalValidateArgs(
                        logits=torch.zeros_like(act), validate_args=False
                    )
                    .sample()
                    .to(player.device)
                )
                expl_actions.append(
                    torch.where(
                        torch.rand(act.shape[:1], device=player.device)
                        < player.expl_amount,
                        sample,
                        act,
                    )
                )
            player.actions = torch.cat(expl_actions, -1)
        return tuple(expl_actions)


class GreedyImaginationActionStrategy(BaseActionStrategy):
    """
    GreedyImaginationActionStrategy is responsible for leveraging PlayerDV3's world model to imagine several
    trajectories and selecting the action that lead to the highest predicted reward (at the end of the imagination
    horizon).
    """

    def __init__(
        self,
        recurrent_state_size: int,
        stochastic_size: int,
        discrete_size: int,
        world_model: _FabricModule,
        critic: _FabricModule,
    ):
        self.imagination_horizon = 16
        self.noise_level = 0.5  # ? I think we can get this from config...?
        self.num_trajectories = 10  # TODO: thread these*
        self.world_model = world_model
        self.critic = critic
        self.exploration_strategy = DefaultExplorationActionStrategy()
        self.recurrent_state_size = recurrent_state_size
        self.stochastic_size = stochastic_size
        self.discrete_size = discrete_size
        self.visualization_data = None

    def get_visualization_data(self):
        """
        get_visualization_data Gets the data for visualizations.
        """
        return self.visualization_data

    def imagine_trajectory(self, player, obs, is_training, mask, is_continuous):
        """
        imagine_trajectory is responsible for using the player's world model to imagine
        a forward trajectory and return the predicted rewards and visualization data
        """
        with torch.no_grad():  # TODO: do we want gradients of any of these trajectories?
            sequence_length = 1
            stoch_state_size = self.stochastic_size * self.discrete_size

            first_action = self.exploration_strategy.get_action(
                player, obs, is_training, mask, is_continuous=is_continuous
            )[0]
            embedded_obs = player.encoder(obs)
            is_first = torch.Tensor([0.0]).to(
                player.device
            )  # TODO: fix: defaulting to 'not' first step

            # Get posterior from RSSM
            recurrent_state = player.recurrent_state
            num_envs = recurrent_state.shape[1]  # handle weird 2 obs from reset issue
            posterior = torch.zeros(
                1,
                num_envs,
                self.stochastic_size,
                self.discrete_size,
                device=player.device,
            )
            recurrent_state, posterior, _, _, _ = self.world_model.rssm.dynamic(
                posterior, recurrent_state, first_action, embedded_obs, is_first
            )

            # Set up for imagined trajectory
            imagined_prior = posterior.detach().reshape(1, -1, stoch_state_size)
            recurrent_state = recurrent_state.detach().reshape(
                1, -1, self.recurrent_state_size
            )
            imagined_latent_state = torch.cat((imagined_prior, recurrent_state), -1)
            imagined_trajectories = torch.empty(
                self.imagination_horizon + 1,
                sequence_length * num_envs,
                stoch_state_size + self.recurrent_state_size,
                device=player.device,
            )
            imagined_trajectories[0] = imagined_latent_state
            imagined_actions = torch.empty(
                self.imagination_horizon + 1,
                sequence_length * num_envs,
                2,  # action space length TODO: get from actor output? or other source
                device=player.device,
            )
            action = torch.cat(
                player.actor(imagined_latent_state.detach())[0], dim=-1
            )  # TODO: action should explore
            imagined_actions[0] = action

            # Imagine trajectory in the latent space
            for i in range(1, self.imagination_horizon + 1):
                imagined_prior, recurrent_state = player.rssm.imagination(
                    imagined_prior, recurrent_state, action
                )
                imagined_prior = imagined_prior.view(1, -1, stoch_state_size)
                imagined_latent_state = torch.cat((imagined_prior, recurrent_state), -1)
                imagined_trajectories[i] = imagined_latent_state
                action = torch.cat(
                    player.actor(imagined_latent_state.detach())[0], dim=-1
                )  # TODO: exploration action strat
                imagined_actions[i] = action

            # Predict values, rewards and continues
            decomposed_predicted_values_dict = self.critic(imagined_trajectories)
            decomposed_predicted_values = {
                k: TwoHotEncodingDistribution(v, dims=1).mean
                for k, v in decomposed_predicted_values_dict.items()
            }
            decomposed_predicted_rewards_dict = self.world_model.reward_model(
                imagined_trajectories
            )
            # decomposed reward dict distributions
            decomposed_predicted_rewards = {
                k: TwoHotEncodingDistribution(v, dims=1).mean
                for k, v in decomposed_predicted_rewards_dict.items()
            }

            # Collect predicted rewards, action, and visualization data
            # TODO: take final state's rewards instead of sum?
            predicted_rewards = [0.0] * num_envs
            for _, tensor in decomposed_predicted_rewards.items():
                step_rewards = [
                    tensor[:, env_index : env_index + 1, :].sum().item()
                    for env_index in range(0, num_envs)
                ]
                predicted_rewards = list(map(add, predicted_rewards, step_rewards))

            for tensor in decomposed_predicted_values.values():
                tensor.to("cpu")

            for tensor in decomposed_predicted_rewards.values():
                tensor.to("cpu")

            # Pass imagined latent trajetory to observation model to decode into obs
            imagined_obs = self.world_model.observation_model(imagined_trajectories)[
                "obs"
            ]

            imagination_data = {
                "imagined_obs": imagined_obs.to("cpu"),
                "imagined_actions": imagined_actions.to("cpu"),
                "imagined_values": decomposed_predicted_values,
                "imagined_rewards": decomposed_predicted_rewards,
            }
            # TODO: extend to non VFD dreamer

            return first_action, predicted_rewards, imagination_data

    def get_action(
        self,
        player: agent.PlayerDV3,
        obs: Dict[str, Tensor],
        is_training: bool = True,
        mask: Optional[Dict[str, np.ndarray]] = None,
        **kwargs,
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

        # TODO: concatenate actions and latent_states -> run imagination in parallel
        assert "is_continuous" in kwargs, "Required kwarg `is_continuous` not provided"
        num_envs = obs["obs"].shape[1]
        actions = [None] * num_envs
        best_predicted_rewards = [-math.inf] * num_envs
        best_visualization_data = [{}] * num_envs
        for _ in range(0, self.num_trajectories):
            first_action, predicted_rewards, imagined_data = self.imagine_trajectory(
                player, obs, is_training, mask, kwargs["is_continuous"]
            )
            for env_index in range(0, num_envs):
                if predicted_rewards[env_index] > best_predicted_rewards[env_index]:
                    actions[env_index] = first_action[:, env_index : env_index + 1, :]
                    best_predicted_rewards[env_index] = predicted_rewards[env_index]
                    best_visualization_data[env_index] = {
                        key: tensor[:, env_index : env_index + 1, :]
                        if not isinstance(tensor, dict)
                        else {
                            component: subtensor[:, env_index : env_index + 1, :]
                            for component, subtensor in tensor.items()
                        }
                        for key, tensor in imagined_data.items()
                    }

        # Select the action and data from the best performing imagined trajectory

        # Store visualization data
        self.visualization_data = best_visualization_data

        if is_training:
            actions = tuple(actions)
        return actions
