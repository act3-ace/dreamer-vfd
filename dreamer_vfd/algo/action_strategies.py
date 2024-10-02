"""
This module defines the based ActionStrategy class as well as several subclasses.
ActionStrategies are responsible for the Player's selection of an action given the current observations.
This enables the implementation of imagination-based action selection (including tree search variations)
for training and evaluation, using DreamerV3's world model.

Author: John McCarroll and Joseph Saurine
"""
from __future__ import annotations
import abc
import copy
import math  # pylint: disable=W0611
from operator import add
from typing import Dict, Optional, List, Tuple, Sequence

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F
from torch.distributions import Normal, Independent, TransformedDistribution, TanhTransform, Distribution, Bernoulli

from sheeprl.utils.distribution import (
    OneHotCategoricalValidateArgs,
    TwoHotEncodingDistribution,
    TruncatedNormal
)
from sheeprl.algos.dreamer_v2.utils import compute_stochastic_state
from lightning.fabric.wrappers import _FabricModule

import dreamer_vfd.algo.agent as agent
from dreamer_vfd.utils.distribution import OneHotCategoricalStraightThroughValidateArgsTreeSearch, FastMultivariateNormal


class BaseActionStrategy(abc.ABC):
    """
    BaseActionStrategy base class for choosing an action with the player
    """

    def __init__(self, **kwargs):
        pass

    def init_states(
        self,
        player: agent.PlayerDV3,
        reset_envs: Optional[Sequence[int]] = None,
    ):
        """
        Reset states for envs that have ended. Default behavior is to pass.
        """
        return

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
        get_action returns the action according to the given strategy.
        It is responsible for calculating and setting the new player.actions, player.stochastic_state,
        and player.recurrent_state variables. It also must return player.actions.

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
        _, player.stochastic_state = player.rssm._representation(player.recurrent_state, embedded_obs)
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
                    torch.where(
                        torch.rand(act.shape[:1], device=player.device) < player.expl_amount,
                        sample,
                        act,
                    )
                )
            player.actions = torch.cat(expl_actions, -1)
        return tuple(expl_actions)


class NaiveStochasticPlanning(BaseActionStrategy):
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
        self.num_trajectories = 10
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

    def _get_top_k_actions(
        self,
        k: int,
        player: agent.PlayerDV3,
        recurrent_states: Tensor,
        stochastic_states: Tensor,
    ) -> List[Tensor]:
        """
        get_top_k_actions gets the top k actions for the given observation.

        Args:
            k (int): number of top actions to get
            player (agent.PlayerDV3): agent's player class
            obs (Dict[str, Tensor]): environment observation

        Returns:
            Tuple[Tensor]: top k actions
        """
        #### get the actions ####
        # combine the rec state and latent rep to get the latent state
        states = torch.cat((stochastic_states, recurrent_states), -1)  # 1, 1, 1280
        out: Tensor = player.actor.model(states)  # 1, 1, 256
        pre_dists: List[Tensor] = [head(out) for head in player.actor.mlp_heads]  # list of 1, 1, 4 tensors
        if player.actor.is_continuous:
            actions = []
            means, stds = torch.chunk(pre_dists[0], 2, -1)
            for mean, std in zip(means, stds):
                mean = mean[None, ...]
                std = std[None, ...]
                if player.actor.distribution == "tanh_normal":
                    mean = 5 * torch.tanh(mean / 5)
                    std = F.softplus(std + player.actor.init_std) + player.actor.min_std  # pylint: disable=E1102
                    actions_dist = Normal(mean, std)
                    actions_dist = Independent(
                        TransformedDistribution(
                            actions_dist,
                            TanhTransform(),
                            validate_args=player.distribution_cfg.validate_args,
                        ),
                        1,
                        validate_args=player.actor.distribution_cfg.validate_args,
                    )
                elif player.actor.distribution == "normal":
                    actions_dist = Normal(
                        mean,
                        std,
                        validate_args=player.actor.distribution_cfg.validate_args,
                    )
                    actions_dist = Independent(
                        actions_dist,
                        1,
                        validate_args=player.actor.distribution_cfg.validate_args,
                    )
                elif player.actor.distribution == "trunc_normal":
                    std = 2 * torch.sigmoid((std + player.actor.init_std) / 2) + player.actor.min_std
                    dist = TruncatedNormal(
                        torch.tanh(mean),
                        std,
                        -1,
                        1,
                        validate_args=player.actor.distribution_cfg.validate_args,
                    )
                    actions_dist = Independent(
                        dist,
                        1,
                        validate_args=player.actor.distribution_cfg.validate_args,
                    )
                # do greedy sampling
                samples = actions_dist.sample((100,))
                log_prob = actions_dist.log_prob(samples)
                # actions.append(samples[log_prob.topk(k, dim=0).indices].view(k, 1, -1))
                ### TODO: debug
                topk_values, topk_indices = log_prob.topk(k, dim=0)  # Perform topk along the samples dimension

                selected_samples = torch.zeros(
                    k, 1, samples.shape[2], samples.shape[3]
                )  # Pre-allocate tensor with the target shape [k, batch_size, num_environments, action_space]

                for env_index in range(log_prob.size(2)):  # Iterate over each environment
                    # Extract indices for the current environment
                    env_indices = topk_indices[:, :, env_index].squeeze()  # Remove batch dimension, not needed here
                    selected_samples[:, :, env_index, :] = samples[env_indices, :, env_index, :]

                # Sort samples by environment
                sorted_samples = (
                    selected_samples.permute(2, 0, 1, 3).reshape(1, -1, selected_samples.shape[3]).to(player.device)
                )

                actions.append(sorted_samples)
                ###
            actions = torch.cat(actions, 0) if len(actions) > 1 else actions[0]
        else:
            actions: List[List[Tensor]] = []
            for sub_pre_dist in pre_dists:
                actions_dist: List[Distribution] = []
                sub_actions: List[Tensor] = []
                for logits in sub_pre_dist:
                    # sample the action distribution
                    # action_dist = OneHotCategoricalStraightThroughValidateArgsTreeSearch(
                    #         logits=player.actor._uniform_mix(logits[None, ...]),
                    #         validate_args=player.actor.distribution_cfg.validate_args,
                    #     )
                    # samples = actions_dist.sample((100,))
                    actions_dist.append(
                        OneHotCategoricalStraightThroughValidateArgsTreeSearch(
                            logits=player.actor._uniform_mix(logits[None, ...]),
                            validate_args=player.actor.distribution_cfg.validate_args,
                        )
                    )
                    # # do greedy sampling
                    # sub_actions.append(actions_dist[-1].mode_top_k(k))
                    # exploratory sampling of action dist
                    sub_actions.append(actions_dist[-1].sample(k))
                actions.append(torch.cat(sub_actions, 0))
            actions = torch.cat(actions, -1) if len(actions) > 1 else actions[0]
        return actions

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
        assert "is_continuous" in kwargs, "Required kwarg `is_continuous` not provided"
        obs_key = "obs"
        if "obs" not in obs and "rgb" in obs:
            obs_key = "rgb"
        num_envs = obs[obs_key].shape[1]
        best_actions = torch.zeros(player.actions.shape, device=player.device)
        best_predicted_rewards = [-math.inf] * num_envs
        best_visualization_data = [{}] * num_envs

        # Repeat elements in the second dimension to create channels for multiple imagined trajectories
        # obs['obs'] = torch.repeat_interleave(obs['obs'], self.num_trajectories, dim=1)

        sequence_length = 1
        stoch_state_size = self.stochastic_size * self.discrete_size

        # embed the observation
        embedded_obs = player.encoder(obs)  # 1, 1, 256
        # set the recurrent state
        player.recurrent_state = player.rssm.recurrent_model(
            torch.cat((player.stochastic_state, player.actions), -1),
            player.recurrent_state,
        )  # 1, 1, 256
        # set the stochastic state and change shape
        # pylint: disable=W0212
        _, player.stochastic_state = player.rssm._representation(player.recurrent_state, embedded_obs)
        player.stochastic_state = player.stochastic_state.view(
            *player.stochastic_state.shape[:-2],
            player.stochastic_size * player.discrete_size,
        )  # 1, 1, 1024

        with torch.no_grad():  # TODO: Do we want gradients of any of these trajectories?

            # first_actions = self.exploration_strategy.get_action(imagination_player, obs, is_training, mask, is_continuous=kwargs['is_continuous'])[0]
            # TODO: move out of no_grad?
            first_actions = self._get_top_k_actions(
                self.num_trajectories,
                player,
                player.recurrent_state,
                player.stochastic_state,
            )
            # embedded_obs = player.encoder(obs)
            is_first = torch.Tensor([0.0]).to(player.device)  # TODO: fix: defaulting to 'not' first step

            # Save and duplicate dimensions of Player's actions, recurrent_state, and stochastic_state
            imagination_player = copy.deepcopy(player)
            # imagination_player.actions = torch.repeat_interleave(imagination_player.actions, self.num_trajectories, dim=1)
            imagination_player.actions = first_actions
            imagination_player.recurrent_state = torch.repeat_interleave(
                player.recurrent_state, self.num_trajectories, dim=1
            )
            imagination_player.stochastic_state = torch.repeat_interleave(
                player.stochastic_state, self.num_trajectories, dim=1
            )

            # Imagine next recurrent and stochastic states from RSSM
            # recurrent_state = imagination_player.recurrent_state
            total_trajectories = imagination_player.recurrent_state.shape[1]
            # posterior = torch.zeros(1, total_trajectories, self.stochastic_size, self.discrete_size, device=imagination_player.device)
            # recurrent_state, posterior, _, posterior_logits, prior_logits = self.world_model.rssm.dynamic(
            #     posterior, recurrent_state, first_actions, embedded_obs, is_first
            # )

            # Set up for imagined trajectory
            # TODO: abandoning posterior for stochastic state -> posterior is for training only
            # imagined_prior = posterior.detach().reshape(1, -1, stoch_state_size)
            # recurrent_state = recurrent_state.detach().reshape(1, -1, self.recurrent_state_size)
            # imagined_latent_state = torch.cat((imagined_prior, recurrent_state), -1)
            imagined_latent_state = torch.cat(
                (
                    imagination_player.stochastic_state,
                    imagination_player.recurrent_state,
                ),
                -1,
            )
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
                first_actions.shape[-1],  # size of action space
                device=imagination_player.device,
            )
            # actions = torch.cat(imagination_player.actor(imagined_latent_state.detach())[0], dim=-1) # TODO: action should explore
            #############
            # TODO: debug
            # imagined_obs = {"obs": imagined_latent_state.detach()}
            actions = self._get_top_k_actions(
                1,
                imagination_player,
                imagination_player.recurrent_state,
                imagination_player.stochastic_state,
            )
            # actions = torch.cat(actions, dim=-1)

            imagined_actions[0] = actions
            imagined_recurrent_state = imagination_player.recurrent_state
            imgined_stochastic_state = imagination_player.stochastic_state

            #############
            # Imagine trajectory in the latent space
            for i in range(1, self.imagination_horizon + 1):
                # imagined_prior, recurrent_state = imagination_player.rssm.imagination(imagined_prior, recurrent_state, actions)
                # imagined_prior = imagined_prior.view(1, -1, stoch_state_size)
                # imagined_latent_state = torch.cat((imagined_prior, recurrent_state), -1)
                # imagined_trajectories[i] = imagined_latent_state
                # actions = torch.cat(imagination_player.actor(imagined_latent_state.detach())[0], dim=-1) #TODO: exploration action strat
                #############
                # TODO: debug
                imagined_recurrent_state = player.rssm.recurrent_model(
                    torch.cat((imgined_stochastic_state, actions), -1),
                    imagined_recurrent_state,
                )  # 1, 1, 256
                # pylint: disable=W0212
                _, imagined_stochastic_state = player.rssm._transition(imagined_recurrent_state)
                imagined_stochastic_state = imagined_stochastic_state.view(
                    *imagined_stochastic_state.shape[:-2],
                    player.stochastic_size * player.discrete_size,
                )  # 1, 1, 1024

                # imagined_obs = {"obs": imagined_latent_state.detach()}
                actions = self._get_top_k_actions(
                    1,
                    imagination_player,
                    imagined_recurrent_state,
                    imagined_stochastic_state,
                )
                # actions = torch.cat(actions[0], dim=-1)
                #############
                imagined_actions[i] = actions
                imagined_trajectories[i] = torch.cat((imagined_stochastic_state, imagined_recurrent_state), -1)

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
                    step_rewards = [
                        tensor[:, trajectory_index : trajectory_index + 1, :].sum().item()
                        for trajectory_index in range(0, total_trajectories)
                    ]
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
                sum_predicted_rewards = [
                    predicted_rewards_sample[:, trajectory_index : trajectory_index + 1, :].sum().item()
                    for trajectory_index in range(0, total_trajectories)
                ]
                predicted_values_sample.to("cpu")
                predicted_rewards_sample.to("cpu")

            # Pass imagined latent trajetory to observation model to decode into obs
            imagined_obs = self.world_model.observation_model(imagined_trajectories)[obs_key]

            imagination_data = {
                "imagined_obs": imagined_obs.to("cpu"),
                "imagined_actions": imagined_actions.to("cpu"),
                "imagined_values": predicted_values_sample,
                "imagined_rewards": predicted_rewards_sample,
            }

        # parse best trajectories for each environment
        for env_index in range(0, num_envs):
            env_start_index = env_index * self.num_trajectories
            env_end_index = (env_index * self.num_trajectories) + self.num_trajectories - 1
            best_trajectory_index = env_start_index + sum_predicted_rewards[env_start_index:env_end_index].index(
                max(sum_predicted_rewards[env_start_index:env_end_index])
            )
            best_actions[0][env_index] = first_actions[:, best_trajectory_index : best_trajectory_index + 1, :]
            # TODO: debug scalar logic
            best_visualization_data[env_index] = {
                key: tensor[:, best_trajectory_index : best_trajectory_index + 1, :]
                if not isinstance(tensor, dict)
                else {
                    component: subtensor[:, best_trajectory_index : best_trajectory_index + 1, :]
                    for component, subtensor in tensor.items()
                }
                for key, tensor in imagination_data.items()
            }

        # Store visualization data from the best performing imagined trajectories
        self.visualization_data = best_visualization_data

        player.actions = best_actions
        if is_training:
            best_actions = tuple(best_actions)
        return best_actions


class NaiveDeterministicPlanning(BaseActionStrategy):
    """
    NaiveDeterministicPlanning implements the original sheeprl greedy action strategy, but saves a naive plan for visualization.
    """

    def __init__(
        self,
        world_model: _FabricModule,
        critic: _FabricModule,
        plan_horizon: int = 16,
        visualize: bool = False,
    ):
        self.world_model = world_model
        self.critic = critic
        self.plan_horizon = plan_horizon
        self.visualization_data = None
        self.visualize = visualize

    def get_visualization_data(self):
        """
        get_visualization_data Gets the data for visualizations.
        """
        return self.visualization_data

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
        _, player.stochastic_state = player.rssm._representation(player.recurrent_state, embedded_obs)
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

        # Naive plan
        # Store visualization data from a single imagined trajectory using actions returned from actor
        # compute predicted states + rewards
        obs_key = "obs"
        if "obs" not in obs and "rgb" in obs:
            obs_key = "rgb"
        num_envs = obs[obs_key].shape[1]
        stoch_state_size = player.stochastic_size * player.discrete_size
        imagined_trajectory = torch.empty(
            self.plan_horizon + 1,
            num_envs,
            stoch_state_size + player.recurrent_state_size,
            device=player.device,
        )
        imagined_actions = torch.empty(
                self.plan_horizon,
                num_envs,
                player.actions.shape[-1],  # size of action space
                device=player.device,
            )

        with torch.no_grad():
            # compute imagined rollout to collect actor means (+ std devs)
            stoch_state_size = player.stochastic_size * player.discrete_size

            viz_imagined_prior = player.stochastic_state.detach()
            viz_recurrent_state = player.recurrent_state.detach()

            imagined_trajectory[0] = torch.cat((viz_imagined_prior, viz_recurrent_state), -1)

            # Imagine trajectory in the latent space
            for i in range(0, self.plan_horizon):
                # Compute Actor's output
                imagined_latent_state = torch.cat((viz_imagined_prior, viz_recurrent_state), -1).detach()
                if i > 0:
                    imagined_action, _ = player.actor(imagined_latent_state, is_training=False, mask=mask)
                    imagined_action = imagined_action[0]
                else:
                    imagined_action = player.actions

                viz_imagined_prior, viz_recurrent_state = self.world_model.rssm.imagination(viz_imagined_prior, viz_recurrent_state, imagined_action)#[:,i].unsqueeze(dim=0))
                viz_imagined_prior = viz_imagined_prior.view(1, -1, stoch_state_size)
                # save predictions
                imagined_trajectory[i+1] = imagined_latent_state
                # actions = torch.cat(player.actor(imagined_latent_state.detach())[0], dim=-1)
                imagined_actions[i] = imagined_action

        reconstructed_obs = self.world_model.observation_model(imagined_trajectory)[obs_key]
        predicted_values_dict = self.critic(imagined_trajectory)
        predicted_rewards_dict = self.world_model.reward_model(imagined_trajectory)

        # if isinstance(predicted_values, dict) and isinstance(predicted_rewards, dict):
        #     # handle DVF
        predicted_values_means = {
            k: TwoHotEncodingDistribution(v.to("cpu"), dims=1).mean for k, v in predicted_values_dict.items()
        }
        # decomposed reward dict distributions
        predicted_rewards_means = {
            k: TwoHotEncodingDistribution(v.to("cpu"), dims=1).mean for k, v in predicted_rewards_dict.items()
        }
        self.visualization_data = {
            "imagined_obs": reconstructed_obs.to("cpu"),
            "imagined_actions": imagined_actions.permute(1, 0, 2).to("cpu"),
            "imagined_values": predicted_values_means,
            "imagined_rewards": predicted_rewards_means,
        }

        return actions

class CEM(BaseActionStrategy):
    """
    Cross Entropy Method iteratively samples the results of action sequences and uses the best performing
    sequences to fit multivariate Gaussian distributions for the optimal action sequence.
    """

    def __init__(
        self,
        world_model: _FabricModule,
        critic: _FabricModule,
        component_reward_config: dict,
        plan_horizon: int = 16,
        num_trajectories: int = 1000,
        num_iterations: int = 10,
        k: int = 100,
        use_tanh: bool = False,
        visualize: bool = False,
        bootstrap: bool = False,
    ):
        self.plan_horizon = plan_horizon
        self.num_trajectories = num_trajectories
        self.num_iterations = num_iterations
        self.k = k
        self.use_tanh = use_tanh
        self.world_model = world_model
        self.critic = critic
        self.component_reward_config = component_reward_config
        self.visualization_data = None
        self.visualize = visualize
        self.bootstrap = bootstrap

    def get_visualization_data(self):
        """
        get_visualization_data Gets the data for visualizations.
        """
        return self.visualization_data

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
        assert "is_continuous" in kwargs, "Required kwarg `is_continuous` not provided"
        obs_key = "obs"
        if "obs" not in obs and "rgb" in obs:
            obs_key = "rgb"
        num_envs = obs[obs_key].shape[1]
        action_dims = player.actions.shape[-1]
        action_space_upper_bound = 1.0
        action_space_lower_bound = -1.0

        # Initialize to mean 0, unit variance, along planning horizon
        means = torch.zeros(num_envs, self.plan_horizon , action_dims).to(player.device)
        covariance_matricies = torch.eye(action_dims).reshape(1, 1, action_dims, action_dims).repeat(num_envs, self.plan_horizon, 1, 1).to(player.device)

        # Compute current RSSN state
        embedded_obs = player.encoder(obs)
        player.recurrent_state = player.rssm.recurrent_model(
            torch.cat((player.stochastic_state, player.actions), -1),
            player.recurrent_state,
        )  # 1, 1, 256
        stoch_logits = player.rssm.representation_model(torch.cat((player.recurrent_state, embedded_obs), -1))
        stoch_logits = player.rssm._uniform_mix(stoch_logits)
        # TODO: test sampling during evaluation (currently off)
        player.stochastic_state = compute_stochastic_state(
            stoch_logits, discrete=player.rssm.discrete, sample=is_training, validate_args=player.rssm.distribution_cfg.validate_args
        )
        player.stochastic_state = player.stochastic_state.view(
            *player.stochastic_state.shape[:-2],
            player.stochastic_size * player.discrete_size,
        )

        for _ in range(self.num_iterations):
            # Fit multivariate Gaussians and sample candidate action sequences
            candidate_action_sequences = torch.zeros(self.plan_horizon, self.num_trajectories * num_envs, action_dims, device=player.device)

            for plan_depth in range(self.plan_horizon):
                for env_index in range(num_envs):
                    # belief = torch.distributions.MultivariateNormal(means[env_index][plan_depth], covariance_matricies[env_index][plan_depth], validate_args=False)
                    belief = FastMultivariateNormal(means[env_index][plan_depth], covariance_matricies[env_index][plan_depth], validate_args=False)
                    start_index = env_index * self.num_trajectories
                    end_index = (env_index+1) * self.num_trajectories
                    candidate_action_sequences[plan_depth][start_index:end_index] = belief.sample((self.num_trajectories,))

            # Sample J action sequences #TODO: add action repeat for longer planning horizon
            if self.use_tanh:
                bounded_candidate_action_sequences = torch.tanh(candidate_action_sequences)
            else:
                bounded_candidate_action_sequences = torch.clamp(candidate_action_sequences, min=action_space_lower_bound, max=action_space_upper_bound)

            # Evaluate sequences with model
            with torch.no_grad():
                # Compute sample rollouts
                stoch_state_size = player.stochastic_size * player.discrete_size

                imagined_prior = torch.repeat_interleave(player.stochastic_state.detach(), self.num_trajectories, dim=1)
                recurrent_state = torch.repeat_interleave(player.recurrent_state.detach(), self.num_trajectories, dim=1)
                imagined_trajectories = torch.empty(
                    self.plan_horizon,
                    self.num_trajectories * num_envs,
                    stoch_state_size + player.recurrent_state_size,
                    device=player.device,
                )

                # Imagine trajectories in the latent space
                for i in range(0, self.plan_horizon):
                    actions = bounded_candidate_action_sequences[i:i+1]
                    imagined_prior, recurrent_state = self.world_model.rssm.imagination(imagined_prior, recurrent_state, actions)
                    imagined_prior = imagined_prior.view(1, -1, stoch_state_size)
                    imagined_latent_state = torch.cat((imagined_prior, recurrent_state), -1)
                    imagined_trajectories[i] = imagined_latent_state

                # Predict values, rewards and continues
                decomposed_predicted_rewards_dict = self.world_model.reward_model(imagined_trajectories)
                # decomposed reward dict distributions
                decomposed_predicted_rewards = {
                    k: TwoHotEncodingDistribution(v, dims=1).mean for k, v in decomposed_predicted_rewards_dict.items()
                }

                # sum rewards and add final values
                # TODO: uncertainty bounds in planning (incentive in training, restriction in eval)
                # TODO: add uncertainty of plan in visualization
                if self.bootstrap:
                    # sum reward up to last state
                    sum_decomposed_predicted_rewards = {k: torch.sum(reward_component[0:self.plan_horizon-1], dim=0) for k, reward_component in decomposed_predicted_rewards.items()}
                    # bootstrap reward predictions with values of final states in trajectories
                    decomposed_predicted_values_dict = self.critic(imagined_trajectories)
                    decomposed_predicted_values = {
                        k: TwoHotEncodingDistribution(v, dims=1).mean for k, v in decomposed_predicted_values_dict.items()
                    }
                    # get values of last state
                    select_decomposed_predicted_values = {k: reward_component[self.plan_horizon-1] for k, reward_component in decomposed_predicted_values.items()}

                    predicted_values = {k: reward + select_decomposed_predicted_values[k] for k,reward in sum_decomposed_predicted_rewards.items()}
                else:
                    # sum predicted rewards
                    predicted_values = {k: torch.sum(reward_component[0:self.plan_horizon], dim=0) for k, reward_component in decomposed_predicted_rewards.items()}

                sum_tensor = torch.zeros_like(next(iter(predicted_values.values())), device=player.device)
                for k,values in predicted_values.items():
                    if k == "original_rewards":
                        continue
                    # scale rewards and values based on component reward config
                    sum_tensor += values * self.component_reward_config[k].get('scale', 1)

                # select top K candidate action sequences on predicted return (for each env)
                for env_index in range(num_envs):
                    start_index = env_index * self.num_trajectories
                    end_index = (env_index+1) * self.num_trajectories
                    values, indices = torch.topk(sum_tensor[start_index:end_index].squeeze(), self.k)
                    top_action_sequences = torch.index_select(candidate_action_sequences, 1, indices)
                    # refit gaussians (belief) based on top k sequences mean + stds
                    means[env_index] = torch.mean(top_action_sequences, dim=1)
                    # Calculate covariance matrices using torch.cov (which does not support batch processing)
                    # for i in range(self.plan_horizon):
                    #     covariance_matricies[env_index][i] = torch.cov(torch.transpose(top_action_sequences[i], 0 ,1)).to(player.device)
                    # Calculate covariance matrices manually using torch functions which support batch processing
                    centered_data = top_action_sequences - means[env_index].view(self.plan_horizon, -1, action_dims)
                    covariance_matricies[env_index] = torch.matmul(centered_data.transpose(1, 2), centered_data) / (self.k - 1)

        # Bound actions
        if self.use_tanh:
            actions = torch.tanh(means)
        else:
            actions = torch.clamp(means, min=action_space_lower_bound, max=action_space_upper_bound)

        # take mean of first action belief and return it as the selected action*
        curr_actions = actions[:,0].unsqueeze(dim=0)   # adding dimensions for batch

        if self.visualize:
            # # Store visualization data from the best performing imagined trajectories
            # compute predicted states + rewards
            imagined_trajectory = torch.empty(
                self.plan_horizon + 1,
                num_envs,
                stoch_state_size + player.recurrent_state_size,
                device=player.device,
            )

            with torch.no_grad():
                # compute imagined rollout to collect actor means (+ std devs)
                stoch_state_size = player.stochastic_size * player.discrete_size

                viz_imagined_prior = player.stochastic_state.detach()
                viz_recurrent_state = player.recurrent_state.detach()

                imagined_trajectory[0] = torch.cat((viz_imagined_prior, viz_recurrent_state), -1)

                # Imagine trajectory in the latent space
                for i in range(0, self.plan_horizon):
                    # Compute Actor's output
                    imagined_latent_state = torch.cat((viz_imagined_prior, viz_recurrent_state), -1)
                    viz_imagined_prior, viz_recurrent_state = self.world_model.rssm.imagination(viz_imagined_prior, viz_recurrent_state, actions[:,i].unsqueeze(dim=0))
                    viz_imagined_prior = viz_imagined_prior.view(1, -1, stoch_state_size)
                    # save predictions
                    imagined_trajectory[i+1] = imagined_latent_state

            reconstructed_obs = self.world_model.observation_model(imagined_trajectory)[obs_key]
            predicted_values_dict = self.critic(imagined_trajectory)
            predicted_rewards_dict = self.world_model.reward_model(imagined_trajectory)

            # if isinstance(predicted_values, dict) and isinstance(predicted_rewards, dict):
            #     # handle DVF
            predicted_values_means = {
                k: TwoHotEncodingDistribution(v.to("cpu"), dims=1).mean for k, v in predicted_values_dict.items()
            }
            # decomposed reward dict distributions
            predicted_rewards_means = {
                k: TwoHotEncodingDistribution(v.to("cpu"), dims=1).mean for k, v in predicted_rewards_dict.items()
            }
            self.visualization_data = {
                "imagined_obs": reconstructed_obs.to("cpu"),
                "imagined_actions": actions.to("cpu"),
                "imagined_values": predicted_values_means,
                "imagined_rewards": predicted_rewards_means,
            }

        player.actions = curr_actions
        if is_training:
            curr_actions = (curr_actions,)
        return curr_actions


class ConservativeCEM(BaseActionStrategy):
    """
    CEM Planning that conserves multivariate Gaussian beliefs from prior planning cycle.
    - reset at end of episodes
    - maintain mean + covs as attribute
    - shift after action extracted
    """

    def __init__(
        self,
        world_model: _FabricModule,
        critic: _FabricModule,
        component_reward_config: dict,
        plan_horizon: int = 16,
        num_trajectories: int = 1000,
        num_iterations: int = 10,
        k: int = 100,
        use_tanh: bool = False,
        visualize: bool = False,
        bootstrap: bool = False
    ):
        self.plan_horizon = plan_horizon
        self.num_trajectories = num_trajectories
        self.num_iterations = num_iterations
        self.k = k
        self.use_tanh = use_tanh
        self.world_model = world_model
        self.critic = critic
        self.component_reward_config = component_reward_config
        self.visualization_data = None
        self.visualize = visualize
        self.bootstrap = bootstrap
        self.means = None
        self.covariance_matrices = None

    def get_visualization_data(self):
        """
        get_visualization_data Gets the data for visualizations.
        """
        return self.visualization_data

    def init_states(
        self,
        player: agent.PlayerDV3,
        reset_envs: Optional[Sequence[int]] = None,
    ):
        if self.means is None and self.covariance_matrices is None:
            return

        if reset_envs is None or len(reset_envs) == 0:
            self.means = None
            self.covariance_matrices = None
        else:
            # discard stored plan for env being reset
            # TODO: debug for num_envs > 2
            action_dims = player.actions.shape[-1]
            self.means[reset_envs,:] = torch.zeros_like(self.means[reset_envs])
            self.covariance_matrices[reset_envs,:] = torch.eye(action_dims).reshape(1, 1, action_dims, action_dims).repeat(len(reset_envs), self.plan_horizon, 1, 1).to(player.device)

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
        assert "is_continuous" in kwargs, "Required kwarg `is_continuous` not provided"
        obs_key = "obs"
        if "obs" not in obs and "rgb" in obs:
            obs_key = "rgb"
        num_envs = obs[obs_key].shape[1]
        action_dims = player.actions.shape[-1]
        action_space_upper_bound = 1.0
        action_space_lower_bound = -1.0

        if self.means is None and self.covariance_matrices is None:
            # Initialize to mean 0, unit variance, along planning horizon
            self.means = torch.zeros(num_envs, self.plan_horizon , action_dims).to(player.device)
            self.covariance_matrices = torch.eye(action_dims).reshape(1, 1, action_dims, action_dims).repeat(num_envs, self.plan_horizon, 1, 1).to(player.device)

        # Compute current RSSN state
        embedded_obs = player.encoder(obs)
        player.recurrent_state = player.rssm.recurrent_model(
            torch.cat((player.stochastic_state, player.actions), -1),
            player.recurrent_state,
        )  # 1, 1, 256
        stoch_logits = player.rssm.representation_model(torch.cat((player.recurrent_state, embedded_obs), -1))
        stoch_logits = player.rssm._uniform_mix(stoch_logits)
        # TODO: test sampling during evaluation (currently off)
        player.stochastic_state = compute_stochastic_state(
            stoch_logits, discrete=player.rssm.discrete, sample=is_training, validate_args=player.rssm.distribution_cfg.validate_args
        )
        player.stochastic_state = player.stochastic_state.view(
            *player.stochastic_state.shape[:-2],
            player.stochastic_size * player.discrete_size,
        )

        for _ in range(self.num_iterations):
            # Fit multivariate Gaussians and sample candidate action sequences
            candidate_action_sequences = torch.zeros(self.plan_horizon, self.num_trajectories * num_envs, action_dims, device=player.device)

            for plan_depth in range(self.plan_horizon):
                for env_index in range(num_envs):
                    # belief = torch.distributions.MultivariateNormal(self.means[env_index][plan_depth], self.covariance_matrices[env_index][plan_depth], validate_args=False)
                    belief = FastMultivariateNormal(self.means[env_index][plan_depth], self.covariance_matrices[env_index][plan_depth], validate_args=False)
                    start_index = env_index * self.num_trajectories
                    end_index = (env_index+1) * self.num_trajectories
                    candidate_action_sequences[plan_depth][start_index:end_index] = belief.sample((self.num_trajectories,))

            # Sample J action sequences #TODO: add action repeat for longer planning horizon
            if self.use_tanh:
                bounded_candidate_action_sequences = torch.tanh(candidate_action_sequences)
            else:
                bounded_candidate_action_sequences = torch.clamp(candidate_action_sequences, min=action_space_lower_bound, max=action_space_upper_bound)

            # Evaluate sequences with model
            with torch.no_grad():
                # Compute sample rollouts
                stoch_state_size = player.stochastic_size * player.discrete_size

                imagined_prior = torch.repeat_interleave(player.stochastic_state.detach(), self.num_trajectories, dim=1)
                recurrent_state = torch.repeat_interleave(player.recurrent_state.detach(), self.num_trajectories, dim=1)
                imagined_trajectories = torch.empty(
                    self.plan_horizon,
                    self.num_trajectories * num_envs,
                    stoch_state_size + player.recurrent_state_size,
                    device=player.device,
                )

                # Imagine trajectories in the latent space
                for i in range(0, self.plan_horizon):
                    actions = bounded_candidate_action_sequences[i:i+1]
                    imagined_prior, recurrent_state = self.world_model.rssm.imagination(imagined_prior, recurrent_state, actions)
                    imagined_prior = imagined_prior.view(1, -1, stoch_state_size)
                    imagined_latent_state = torch.cat((imagined_prior, recurrent_state), -1)
                    imagined_trajectories[i] = imagined_latent_state

                # Predict values, rewards and continues
                decomposed_predicted_rewards_dict = self.world_model.reward_model(imagined_trajectories)
                # decomposed reward dict distributions
                decomposed_predicted_rewards = {
                    k: TwoHotEncodingDistribution(v, dims=1).mean for k, v in decomposed_predicted_rewards_dict.items()
                }

                # sum rewards and add final values
                # TODO: uncertainty bounds in planning (incentive in training, restriction in eval)
                # TODO: add uncertainty of plan in visualization
                if self.bootstrap:
                    # sum reward up to last state
                    sum_decomposed_predicted_rewards = {k: torch.sum(reward_component[0:self.plan_horizon-1], dim=0) for k, reward_component in decomposed_predicted_rewards.items()}
                    # bootstrap reward predictions with values of final states in trajectories
                    decomposed_predicted_values_dict = self.critic(imagined_trajectories)
                    decomposed_predicted_values = {
                        k: TwoHotEncodingDistribution(v, dims=1).mean for k, v in decomposed_predicted_values_dict.items()
                    }
                    # get values of last state
                    select_decomposed_predicted_values = {k: reward_component[self.plan_horizon-1] for k, reward_component in decomposed_predicted_values.items()}

                    predicted_values = {k: reward + select_decomposed_predicted_values[k] for k,reward in sum_decomposed_predicted_rewards.items()}
                else:
                    # sum predicted rewards
                    predicted_values = {k: torch.sum(reward_component[0:self.plan_horizon], dim=0) for k, reward_component in decomposed_predicted_rewards.items()}

                sum_tensor = torch.zeros_like(next(iter(predicted_values.values())), device=player.device)
                for k,values in predicted_values.items():
                    if k == "original_rewards":
                        continue
                    # scale rewards and values based on component reward config
                    sum_tensor += values * self.component_reward_config[k].get('scale', 1)

                # select top K candidate action sequences on predicted return (for each env)
                for env_index in range(num_envs):
                    start_index = env_index * self.num_trajectories
                    end_index = (env_index+1) * self.num_trajectories
                    values, indices = torch.topk(sum_tensor[start_index:end_index].squeeze(), self.k)
                    top_action_sequences = torch.index_select(candidate_action_sequences, 1, indices)
                    # refit gaussians (belief) based on top k sequences mean + stds
                    # self.means[env_index] = torch.mean(top_action_sequences, dim=1)
                    # for i in range(self.plan_horizon):
                    #     self.covariance_matrices[env_index][i] = torch.cov(torch.transpose(top_action_sequences[i], 0 ,1)).to(player.device)
                    # Calculate covariance matrices manually using torch functions which support batch processing
                    centered_data = top_action_sequences - self.means[env_index].view(self.plan_horizon, -1, action_dims)
                    self.covariance_matrices[env_index] = torch.matmul(centered_data.transpose(1, 2), centered_data) / (self.k - 1)

        # Bound actions
        if self.use_tanh:
            actions = torch.tanh(self.means)
        else:
            actions = torch.clamp(self.means, min=action_space_lower_bound, max=action_space_upper_bound)

        # take mean of first action belief and return it as the selected action*
        curr_actions = actions[:,0].unsqueeze(dim=0)   # adding dimensions for batch

        if self.visualize:
            # # Store visualization data from the best performing imagined trajectories
            # compute predicted states + rewards
            imagined_trajectory = torch.empty(
                self.plan_horizon + 1,
                num_envs,
                stoch_state_size + player.recurrent_state_size,
                device=player.device,
            )

            with torch.no_grad():
                # compute imagined rollout to collect actor means (+ std devs)
                stoch_state_size = player.stochastic_size * player.discrete_size

                viz_imagined_prior = player.stochastic_state.detach()
                viz_recurrent_state = player.recurrent_state.detach()

                imagined_trajectory[0] = torch.cat((viz_imagined_prior, viz_recurrent_state), -1)

                # Imagine trajectory in the latent space
                for i in range(0, self.plan_horizon):
                    # Compute Actor's output
                    imagined_latent_state = torch.cat((viz_imagined_prior, viz_recurrent_state), -1)
                    viz_imagined_prior, viz_recurrent_state = self.world_model.rssm.imagination(viz_imagined_prior, viz_recurrent_state, actions[:,i].unsqueeze(dim=0))
                    viz_imagined_prior = viz_imagined_prior.view(1, -1, stoch_state_size)
                    # save predictions
                    imagined_trajectory[i+1] = imagined_latent_state

            reconstructed_obs = self.world_model.observation_model(imagined_trajectory)[obs_key]
            predicted_values_dict = self.critic(imagined_trajectory)
            predicted_rewards_dict = self.world_model.reward_model(imagined_trajectory)

            # if isinstance(predicted_values, dict) and isinstance(predicted_rewards, dict):
            #     # handle DVF
            predicted_values_means = {
                k: TwoHotEncodingDistribution(v.to("cpu"), dims=1).mean for k, v in predicted_values_dict.items()
            }
            # decomposed reward dict distributions
            predicted_rewards_means = {
                k: TwoHotEncodingDistribution(v.to("cpu"), dims=1).mean for k, v in predicted_rewards_dict.items()
            }
            self.visualization_data = {
                "imagined_obs": reconstructed_obs.to("cpu"),
                "imagined_actions": actions.to("cpu"),
                "imagined_values": predicted_values_means,
                "imagined_rewards": predicted_rewards_means,
            }

        # Shift Gaussian beliefs for next planning cycle
        # Remove current action beliefs and reinitialize final action in plan depth
        self.means = torch.concat((self.means[:,1:],torch.zeros_like(self.means[:,0:1,:])), dim=1)
        self.covariance_matrices = torch.concat((self.covariance_matrices[:,1:],torch.eye(self.covariance_matrices.shape[-1]).reshape(1, 1, action_dims, action_dims).repeat(self.covariance_matrices.shape[0], 1, 1, 1).to(player.device)), dim=1)

        player.actions = curr_actions
        if is_training:
            curr_actions = (curr_actions,)
        return curr_actions


class ActorCEM(BaseActionStrategy):
    """
    Cross Entropy Method iteratively samples the results of action sequences and uses the best performing
    sequences to fit multivariate Gaussian distributions for the optimal action sequence.
    Uses actor network to initialize means of action sequence before CEM planning.
    """

    def __init__(
        self,
        world_model: _FabricModule,
        critic: _FabricModule,
        component_reward_config: dict,
        plan_horizon: int = 16,
        num_trajectories: int = 1000,
        num_iterations: int = 10,
        k: int = 100,
        use_tanh: bool = False,
        visualize: bool = False,
        bootstrap: bool = False
    ):
        self.plan_horizon = plan_horizon
        self.num_trajectories = num_trajectories
        self.num_iterations = num_iterations
        self.k = k
        self.use_tanh = use_tanh
        self.world_model = world_model
        self.critic = critic
        self.component_reward_config = component_reward_config
        self.visualization_data = None
        self.visualize = visualize
        self.bootstrap = bootstrap

    def get_visualization_data(self):
        """
        get_visualization_data Gets the data for visualizations.
        """
        return self.visualization_data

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
        assert "is_continuous" in kwargs, "Required kwarg `is_continuous` not provided"
        obs_key = "obs"
        if "obs" not in obs and "rgb" in obs:
            obs_key = "rgb"
        num_envs = obs[obs_key].shape[1]
        action_dims = player.actions.shape[-1]
        action_space_upper_bound = 1.0
        action_space_lower_bound = -1.0

        # Compute current RSSN state
        embedded_obs = player.encoder(obs)
        player.recurrent_state = player.rssm.recurrent_model(
            torch.cat((player.stochastic_state, player.actions), -1),
            player.recurrent_state,
        )  # 1, 1, 256
        stoch_logits = player.rssm.representation_model(torch.cat((player.recurrent_state, embedded_obs), -1))
        stoch_logits = player.rssm._uniform_mix(stoch_logits)
        # TODO: test sampling during evaluation (currently off)
        player.stochastic_state = compute_stochastic_state(
            stoch_logits, discrete=player.rssm.discrete, sample=is_training, validate_args=player.rssm.distribution_cfg.validate_args
        )
        player.stochastic_state = player.stochastic_state.view(
            *player.stochastic_state.shape[:-2],
            player.stochastic_size * player.discrete_size,
        )

        means = torch.zeros(num_envs, self.plan_horizon , action_dims).to(player.device)
        covariance_matricies = torch.eye(action_dims).reshape(1, 1, action_dims, action_dims).repeat(num_envs, self.plan_horizon, 1, 1).to(player.device)

        with torch.no_grad():
            # compute imagined rollout to collect actor means (+ std devs)
            stoch_state_size = player.stochastic_size * player.discrete_size

            imagined_prior = player.stochastic_state.detach()
            recurrent_state = player.recurrent_state.detach()

            # Imagine trajectory in the latent space
            for i in range(0, self.plan_horizon):
                # Compute Actor's output
                imagined_latent_state = torch.cat((imagined_prior, recurrent_state), -1)
                out: Tensor = player.actor.model(imagined_latent_state)
                pre_dist: List[Tensor] = [head(out) for head in player.actor.mlp_heads]
                mean, std = torch.chunk(pre_dist[0], 2, -1)

                # Initialize action distributions along trajectory
                means[:,i] = mean.squeeze()
                # if self.use_actor_dist:
                #     covariance_matricies[i] = torch.diag(std.squeeze()).to(player.device)

                imagined_prior, recurrent_state = self.world_model.rssm.imagination(imagined_prior, recurrent_state, mean)
                imagined_prior = imagined_prior.view(1, -1, stoch_state_size)

        # CEM
        for _ in range(self.num_iterations):
            # Fit multivariate Gaussians and sample candidate action sequences
            candidate_action_sequences = torch.zeros(self.plan_horizon, self.num_trajectories * num_envs, action_dims, device=player.device)

            for plan_depth in range(self.plan_horizon):
                for env_index in range(num_envs):
                    # belief = torch.distributions.MultivariateNormal(means[env_index][plan_depth], covariance_matricies[env_index][plan_depth], validate_args=False)
                    belief = FastMultivariateNormal(self.means[env_index][plan_depth], self.covariance_matricies[env_index][plan_depth], validate_args=False)
                    start_index = env_index * self.num_trajectories
                    end_index = (env_index+1) * self.num_trajectories
                    candidate_action_sequences[plan_depth][start_index:end_index] = belief.sample((self.num_trajectories,))

            # Sample J action sequences #TODO: add action repeat for longer planning horizon
            if self.use_tanh:
                bounded_candidate_action_sequences = torch.tanh(candidate_action_sequences)
            else:
                bounded_candidate_action_sequences = torch.clamp(candidate_action_sequences, min=action_space_lower_bound, max=action_space_upper_bound)

            # Evaluate sequences with model
            with torch.no_grad():
                # Compute sample rollouts
                stoch_state_size = player.stochastic_size * player.discrete_size

                imagined_prior = torch.repeat_interleave(player.stochastic_state.detach(), self.num_trajectories, dim=1)
                recurrent_state = torch.repeat_interleave(player.recurrent_state.detach(), self.num_trajectories, dim=1)
                imagined_trajectories = torch.empty(
                    self.plan_horizon,
                    self.num_trajectories * num_envs,
                    stoch_state_size + player.recurrent_state_size,
                    device=player.device,
                )

                # Imagine trajectories in the latent space
                for i in range(0, self.plan_horizon):
                    actions = bounded_candidate_action_sequences[i:i+1]
                    imagined_prior, recurrent_state = self.world_model.rssm.imagination(imagined_prior, recurrent_state, actions)
                    imagined_prior = imagined_prior.view(1, -1, stoch_state_size)
                    imagined_latent_state = torch.cat((imagined_prior, recurrent_state), -1)
                    imagined_trajectories[i] = imagined_latent_state

                # Predict values, rewards and continues
                decomposed_predicted_rewards_dict = self.world_model.reward_model(imagined_trajectories)
                # decomposed reward dict distributions
                decomposed_predicted_rewards = {
                    k: TwoHotEncodingDistribution(v, dims=1).mean for k, v in decomposed_predicted_rewards_dict.items()
                }

                # sum rewards and add final values
                # TODO: uncertainty bounds in planning (incentive in training, restriction in eval)
                # TODO: add uncertainty of plan in visualization
                if self.bootstrap:
                    # sum reward up to last state
                    sum_decomposed_predicted_rewards = {k: torch.sum(reward_component[0:self.plan_horizon-1], dim=0) for k, reward_component in decomposed_predicted_rewards.items()}
                    # bootstrap reward predictions with values of final states in trajectories
                    decomposed_predicted_values_dict = self.critic(imagined_trajectories)
                    decomposed_predicted_values = {
                        k: TwoHotEncodingDistribution(v, dims=1).mean for k, v in decomposed_predicted_values_dict.items()
                    }
                    # get values of last state
                    select_decomposed_predicted_values = {k: reward_component[self.plan_horizon-1] for k, reward_component in decomposed_predicted_values.items()}

                    predicted_values = {k: reward + select_decomposed_predicted_values[k] for k,reward in sum_decomposed_predicted_rewards.items()}
                else:
                    # sum predicted rewards
                    predicted_values = {k: torch.sum(reward_component[0:self.plan_horizon], dim=0) for k, reward_component in decomposed_predicted_rewards.items()}

                sum_tensor = torch.zeros_like(next(iter(predicted_values.values())), device=player.device)
                for k,values in predicted_values.items():
                    if k == "original_rewards":
                        continue
                    # scale rewards and values based on component reward config
                    sum_tensor += values * self.component_reward_config[k].get('scale', 1)

                # select top K candidate action sequences on predicted return (for each env)
                for env_index in range(num_envs):
                    start_index = env_index * self.num_trajectories
                    end_index = (env_index+1) * self.num_trajectories
                    values, indices = torch.topk(sum_tensor[start_index:end_index].squeeze(), self.k)
                    top_action_sequences = torch.index_select(candidate_action_sequences, 1, indices)
                    # refit gaussians (belief) based on top k sequences mean + stds
                    # means[env_index] = torch.mean(top_action_sequences, dim=1)
                    # for i in range(self.plan_horizon):
                    #     covariance_matricies[env_index][i] = torch.cov(torch.transpose(top_action_sequences[i], 0 ,1)).to(player.device)
                    # Calculate covariance matrices manually using torch functions which support batch processing
                    centered_data = top_action_sequences - means[env_index].view(self.plan_horizon, -1, action_dims)
                    covariance_matricies[env_index] = torch.matmul(centered_data.transpose(1, 2), centered_data) / (self.k - 1)

        # Bound actions
        if self.use_tanh:
            actions = torch.tanh(means)
        else:
            actions = torch.clamp(means, min=action_space_lower_bound, max=action_space_upper_bound)

        # take mean of first action belief and return it as the selected action*
        curr_actions = actions[:,0].unsqueeze(dim=0)   # adding dimensions for batch

        if self.visualize:
            # # Store visualization data from the best performing imagined trajectories
            # compute predicted states + rewards
            imagined_trajectory = torch.empty(
                self.plan_horizon + 1,
                num_envs,
                stoch_state_size + player.recurrent_state_size,
                device=player.device,
            )

            with torch.no_grad():
                # compute imagined rollout to collect actor means (+ std devs)
                stoch_state_size = player.stochastic_size * player.discrete_size

                viz_imagined_prior = player.stochastic_state.detach()
                viz_recurrent_state = player.recurrent_state.detach()

                imagined_trajectory[0] = torch.cat((viz_imagined_prior, viz_recurrent_state), -1)

                # Imagine trajectory in the latent space
                for i in range(0, self.plan_horizon):
                    # Compute Actor's output
                    imagined_latent_state = torch.cat((viz_imagined_prior, viz_recurrent_state), -1)
                    viz_imagined_prior, viz_recurrent_state = self.world_model.rssm.imagination(viz_imagined_prior, viz_recurrent_state, actions[:,i].unsqueeze(dim=0))
                    viz_imagined_prior = viz_imagined_prior.view(1, -1, stoch_state_size)
                    # save predictions
                    imagined_trajectory[i+1] = imagined_latent_state

            reconstructed_obs = self.world_model.observation_model(imagined_trajectory)[obs_key]
            predicted_values_dict = self.critic(imagined_trajectory)
            predicted_rewards_dict = self.world_model.reward_model(imagined_trajectory)

            # if isinstance(predicted_values, dict) and isinstance(predicted_rewards, dict):
            #     # handle DVF
            predicted_values_means = {
                k: TwoHotEncodingDistribution(v.to("cpu"), dims=1).mean for k, v in predicted_values_dict.items()
            }
            # decomposed reward dict distributions
            predicted_rewards_means = {
                k: TwoHotEncodingDistribution(v.to("cpu"), dims=1).mean for k, v in predicted_rewards_dict.items()
            }
            self.visualization_data = {
                "imagined_obs": reconstructed_obs.to("cpu"),
                "imagined_actions": actions.to("cpu"),
                "imagined_values": predicted_values_means,
                "imagined_rewards": predicted_rewards_means,
            }

        player.actions = curr_actions
        if is_training:
            curr_actions = (curr_actions,)
        return curr_actions


class TreeSearchActionStrategy(BaseActionStrategy):
    """
    GreedyImaginationActionStrategy is responsible for leveraging PlayerDV3's world model to imagine several
    trajectories and selecting the action that lead to the highest predicted reward (at the end of the imagination
    horizon).
    """

    def __init__(
        self,
        recurrent_state_size: int,  # pylint: disable=W0613
        stochastic_size: int,  # pylint: disable=W0613
        discrete_size: int,  # pylint: disable=W0613
        world_model: _FabricModule,  # pylint: disable=W0613
        critic: _FabricModule,  # pylint: disable=W0613
    ):
        self.tree = None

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
        assert "reward_model" in kwargs, "Required kwarg `reward_model` not provided"
        assert "continue_model" in kwargs, "Required kwarg `continue_model` not provided"
        assert "critic" in kwargs, "Required kwarg `critic` not provided"
        planning_horizon = kwargs.get("planning_horizon", 8)
        max_children = kwargs.get("max_children", 2)
        task = kwargs.get("task", None)
        value_bootstrap = kwargs.get("value_bootstrap", False)
        # we need to start with the previous latent state and actions
        prev_recurrent_state = player.recurrent_state
        prev_stochastic_state = player.stochastic_state
        prev_actions = player.actions  # shape [1, 1, 2], type tensor
        # create the tree object
        self.tree = ImaginedVectorTree(
            # self.tree = ImaginedTree(
            planning_horizon,
            max_children,
            player,
            kwargs["reward_model"],
            kwargs["critic"],
            kwargs["continue_model"],
            obs,
            prev_recurrent_state,
            prev_stochastic_state,
            prev_actions,
            task,
            value_bootstrap,
            is_first=kwargs.get("is_first", False),
        )
        while self.tree.height < planning_horizon:
            self.tree.step()

        best_action = self.tree.best_action()
        player.actions = best_action
        # player.recurrent_state = self.tree.root.recurrent_state
        # player.stochastic_state = self.tree.root.stochastic_state
        player.recurrent_state = self.tree.recurrent_states[0]
        player.stochastic_state = self.tree.stochastic_states[0]

        return [best_action]


class ImaginedNode:
    """
     A single node in an imagined trajectory from a dreamer agent.

    Contains reward and state information.
    """

    def __init__(
        self,
        parent_node: ImaginedNode,
        recurrent_state: Tensor,
        stochastic_state: Tensor,
        action: Tensor,
        reward_components: Dict[str, float],
        continue_pred: bool,
        value_bootstrap: bool = False,
    ):
        self.parent_node = parent_node
        self.recurrent_state = recurrent_state
        self.stochastic_state = stochastic_state
        self._action = action
        self._reward_components: Dict[str, float] = reward_components
        self._child_nodes: List[ImaginedNode] = []
        self.value_bootstrap = value_bootstrap
        self._continue = continue_pred
        self._best_child_index = None

    @property
    def is_leaf(self) -> bool:
        """
        Returns:
            bool: if this node is a leaf node
        """
        return len(self.children) == 0

    @property
    def is_root(self) -> bool:
        """
        Returns:
            bool: Whether this node is the root node
        """
        return self.parent_node is None

    @property
    def action(self) -> Tensor:
        """
        Returns:
            Tensor: action taken to get to this node
        """
        return self._action

    @property
    def children(self) -> List[ImaginedNode]:
        """
        children all child nodes of this node

        Returns:
            List[ImaginedNode]: child nodes
        """
        return self._child_nodes

    @property
    def best_child(self) -> ImaginedNode:
        """Returns the best child calculated by any total reward method or best action"""
        if self.is_leaf or self._best_child_index is None:
            return None
        return self.children[self._best_child_index]

    @property
    def scalar_reward(self) -> float:
        """
        scalar_reward gets the sum of all rewards for this node only

        Returns:
            float: scalar reward for this node
        """
        if self.is_root:
            return 0.0
        return sum([rew for k, rew in self._reward_components.items() if k != "original_rewards"])

    @property
    def reward_components(self) -> Dict[str, float]:
        """
        reward_components get the component rewards and possibly the original reward for this node

        Returns:
            Dict[str, float]: rewards
        """
        if self.is_root:
            return {}
        return self._reward_components

    def total_scalar_reward(self, critic) -> float:
        """The total scalar reward of this node and all child node rewards.
        Uses the maximum child's value."""
        if self.is_leaf:
            if self.value_bootstrap:
                latent_state = torch.cat((self.stochastic_state, self.recurrent_state), -1)
                value_logits = critic(latent_state)
                decomposed_values = {
                    k: TwoHotEncodingDistribution(v, dims=1).mean.item() for k, v in value_logits.items()
                }
                scalar_value = sum([v for k, v in decomposed_values.items() if k != "original_rewards"])
                return self.scalar_reward + scalar_value
            return self.scalar_reward
        child_rewards = [child.total_scalar_reward(critic) for child in self.children]
        self._best_child_index = child_rewards.index(max(child_rewards))
        return self.scalar_reward + child_rewards[self._best_child_index]

    def total_reward_components(self, critic) -> Dict[str, float]:
        """Returns the reward components for this node and the best tree path."""
        if self.is_leaf:
            if self.value_bootstrap:
                latent_state = torch.cat((self.stochastic_state, self.recurrent_state), -1)
                value_logits = critic(latent_state)
                decomposed_values = {
                    k: TwoHotEncodingDistribution(v, dims=1).mean.item() for k, v in value_logits.items()
                }
                return {k: v + decomposed_values[k] for k, v in self.reward_components}
            return self.reward_components
        child_components = [child.total_reward_components(critic) for child in self.children]
        child_sums = [
            sum([v for k, v in rew_components.items() if k != "original_rewards"])
            for rew_components in child_components
        ]
        self._best_child_index = child_sums.index(max(child_sums))
        if self.is_root:
            return child_components[self._best_child_index]
        else:
            return {k: v + child_components[self._best_child_index][k] for k, v in self.reward_components.items()}

    def add_children(self, rec_state, stoch_state, action, reward_components, continues):
        """
        add_children adds a child nodes to this node

        Each node is an item on the first axis.

        Args:
            rec_state (_type_): recurrent states for the nodes
            stoch_state (_type_): stochastic states for the nodes
            action (_type_): action taken to get to the node
            reward_components (_type_): step rewards predicted at the node
        """
        for rs, ss, act, rew_comp, cont in zip(rec_state, stoch_state, action, reward_components, continues):
            self._child_nodes.append(
                ImaginedNode(
                    self,
                    rs[None, ...],
                    ss[None, ...],
                    act[None, ...],
                    rew_comp,
                    bool(cont),
                    self.value_bootstrap,
                )
            )

    def weighted_components(self, task: Dict[str, float]) -> Dict[str, float]:
        """
        weighted_components returns the weighted predicted reward components for this step.

        Args:
            task (Dict[str, float]): task to weight components by

        Returns:
            Dict[str, float]: weighted step components
        """
        if self.is_root:
            return {}
        if task is None:
            return {k_rew: v_rew for k_rew, v_rew in self.reward_components.items() if k_rew != "original_rewards"}
        else:
            return {
                k_rew: v_rew * task[k_rew]
                for k_rew, v_rew in self.reward_components.items()
                if k_rew != "original_rewards"
            }

    def total_weighted_components(self, critic, task: Dict[str, float]) -> Dict[str, float]:
        """
        total_weighted_components returns the weight components of this node and the best child
        nodes according to the weighted sum.

        Args:
            task (Dict[str, float]): task to weight components by

        Returns:
            Dict[str, float]: weight reward components
        """
        weighted_components = self.weighted_components(task)
        if self.is_leaf:
            if self.value_bootstrap:
                latent_state = torch.cat((self.stochastic_state, self.recurrent_state), -1)
                value_logits = critic(latent_state)
                decomposed_values = {
                    k: TwoHotEncodingDistribution(v, dims=1).mean.item() for k, v in value_logits.items()
                }
                return {k: v + (decomposed_values[k] * task[k]) for k, v in weighted_components}
            return weighted_components
        child_weighted_components = [child.total_weighted_components(critic, task) for child in self.children]
        child_weighted_sums = [
            sum([v for k, v in rew_components.items() if k != "original_rewards"])
            for rew_components in child_weighted_components
        ]
        self._best_child_index = child_weighted_sums.index(max(child_weighted_sums))
        if self.is_root:
            return child_weighted_components[self._best_child_index]
        else:
            return {k: v + child_weighted_components[self._best_child_index][k] for k, v in weighted_components.items()}

    def weighted_scalar_reward(self, task: Dict[str, float]) -> float:
        """
        weighted_scalar_reward calculates the weighted scalar reward according to task

        Args:
            task (Dict[str, float]): task to weight rewards by

        Returns:
            float: weight scalar reward
        """
        if self.is_root:
            return 0.0
        if task is None:
            return sum([v_rew for k_rew, v_rew in self.reward_components.items() if k_rew != "original_rewards"])
        else:
            return sum(
                [v_rew * task[k_rew] for k_rew, v_rew in self.reward_components.items() if k_rew != "original_rewards"]
            )

    def total_weighted_scalar_reward(self, critic, task: Dict[str, float]) -> float:
        """
        total_weighted_scalar_reward the scalar weighted reward of this node and all
        child nodes with the best potential reward

        Args:
            task (Dict[str, float]): task weighting

        Returns:
            float: total scalar reward
        """
        if self.is_leaf:
            if self.value_bootstrap:
                latent_state = torch.cat((self.stochastic_state, self.recurrent_state), -1)
                value_logits = critic(latent_state)
                decomposed_values = {
                    k: TwoHotEncodingDistribution(v, dims=1).mean.item() for k, v in value_logits.items()
                }
                return self.weighted_scalar_reward(task) + sum(
                    [v * task[k] for k, v in decomposed_values.items() if k != "original_rewards"]
                )
            return self.weighted_scalar_reward(task)
        child_weighted_rewards = [child.total_weighted_scalar_reward(critic, task) for child in self.children]
        self._best_child_index = child_weighted_rewards.index(max(child_weighted_rewards))
        if self.is_root:
            return child_weighted_rewards[self._best_child_index]
        return self.weighted_scalar_reward(task) + child_weighted_rewards[self._best_child_index]

    def best_action(self, critic, task: Dict[str, float] = None) -> Tensor:
        """
        best_action Looks for the node with the best scalar weighted reward according
        to task and returns the action for that node.

        Args:
            task (Dict[str, float], optional): task to use. Defaults to None.

        Returns:
            Tensor: best action possible at this node
        """
        rewards = (
            [child.total_scalar_reward(critic) for child in self.children]
            if task is None
            else [child.total_weighted_scalar_reward(critic, task) for child in self.children]
        )
        self._best_child_index = rewards.index(max(rewards))
        return self.children[self._best_child_index].action


class ImaginedTree:
    """
    An imagined tree of trajectories for a dreamer agent. The root node is the latent state
    posterior (from the actual environment interaction).
    """

    def __init__(
        self,
        planning_horizon: int,
        max_children: int,
        player: agent.PlayerDV3,
        reward_model,
        critic,
        continue_model,
        obs: Dict[str, Tensor],
        prev_rec_state: Tensor,
        prev_stoch_state: Tensor,
        prev_action: Tensor,
        task: Dict[str, float] = None,
        value_bootstrap: bool = False,
        is_first: bool = False,
    ):
        self._rec_state = prev_rec_state
        self._stoch_state = prev_stoch_state
        self._action = prev_action
        self._obs = obs
        self.player = player
        self.task = task
        self.horizon = planning_horizon
        self.max_children = max_children
        self._height = 0
        self._nodes = []
        self.reward_model = reward_model
        self.critic = critic
        self.continue_model = continue_model
        self.value_bootstrap = value_bootstrap
        self.is_first = is_first

        # calculate the actual rec state and latent rep from the env obs and env action
        root_recurrent_state, root_stochastic_state = self._latent_state_from_obs(
            player, obs, self._rec_state, self._stoch_state, self._action
        )
        self.root = ImaginedNode(
            None, root_recurrent_state, root_stochastic_state, None, None, True, self.value_bootstrap
        )
        self._nodes.append([self.root])

    @property
    def prev_recurrent_state(self) -> Tensor:
        """Original recurrent state from the environment."""
        return self._rec_state

    @property
    def prev_stochastic_state(self) -> Tensor:
        """Original stochastic state from the environment, the posterior."""
        return self._stoch_state

    @property
    def prev_action(self) -> Tensor:
        """Action previously taken in the environment to get to the root node."""
        return self._action

    @property
    def original_obs(self) -> Dict[str, Tensor]:
        """Original observation of the environment"""
        return self._obs

    @property
    def height(self) -> int:
        """Current tree height"""
        return self._height

    def step(self):
        """
        step Add one level to the planning tree.
        """
        assert len(self._nodes) > 0, "Cannot call step when there are no nodes."
        curr_nodes = self._nodes[-1]
        num_nodes = len(curr_nodes)
        rec_states = torch.stack([node.recurrent_state for node in curr_nodes]).squeeze(1)
        stoch_states = torch.stack([node.stochastic_state for node in curr_nodes]).squeeze(1)
        actions = self._get_top_k_actions(self.max_children, self.player, rec_states, stoch_states)
        # get the new latent states after taking top k actions, to get k recurrent states
        new_rec_states, new_stoch_states = self._latent_state_from_prior(self.player, rec_states, stoch_states, actions)
        # get the predicted rewards for the child nodes
        predicted_rewards = self._reward_predictions(self.reward_model, new_rec_states, new_stoch_states)
        continues = self._continue_predictions(self.continue_model, new_rec_states, new_stoch_states)
        # change shapes and chunk for each node
        num_children = int(continues.shape[1] / num_nodes)
        predicted_rewards = {k: torch.flatten(v).cpu().numpy() for k, v in predicted_rewards.items()}
        predicted_rewards = [dict(zip(predicted_rewards, i)) for i in zip(*predicted_rewards.values())]
        predicted_rewards = [
            predicted_rewards[i : i + num_children] for i in range(0, len(predicted_rewards), num_children)
        ]
        new_rec_states = new_rec_states.view(-1, 1, new_rec_states.shape[-1]).chunk(num_nodes)
        new_stoch_states = new_stoch_states.view(-1, 1, new_stoch_states.shape[-1]).chunk(num_nodes)
        continues = np.split(torch.flatten(continues).cpu().numpy(), num_nodes)
        actions = actions.view(-1, 1, actions.shape[-1]).chunk(num_nodes)
        # add child nodes to current nodes
        new_nodes = []
        for curr_node, new_rec_state, new_stoch_state, action, pred_rewards, conts in zip(
            curr_nodes, new_rec_states, new_stoch_states, actions, predicted_rewards, continues
        ):
            # create nodes for each current node
            curr_node.add_children(new_rec_state, new_stoch_state, action, pred_rewards, conts)
            new_nodes.extend(curr_node.children)
        self._height += 1
        self._nodes.append(new_nodes)

    def _latent_state_from_obs(
        self,
        player: agent.PlayerDV3,
        obs: Dict[str, Tensor],
        prev_recurrent_state: Tensor,
        prev_stochastic_state: Tensor,
        prev_actions: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        """
        latent_state_from_obs Calculates the new recurrent state and new latent representation
        from the previous latent state and previous actions and the environment observation.

        Args:
            player (agent.PlayerDV3): agent's player class
            obs (Dict[str, Tensor]): environment observation
            prev_recurrent_states (Tensor): last recurrent state
            prev_stochastic_states (Tensor): last stochastic state
            prev_actions (Tensor): last action taken

        Returns:
            Tuple[Tensor, Tensor]: new recurrent state and new stochastic (posterior) latent representation
        """
        # embed the observation
        embedded_obs = player.encoder(obs)
        # handle if is_first
        prev_actions = (1 - self.is_first) * prev_actions
        prev_recurrent_state = (1 - self.is_first) * prev_recurrent_state + self.is_first * torch.tanh(
            torch.zeros_like(prev_recurrent_state)
        )
        prev_stochastic_state = (1 - self.is_first) * prev_stochastic_state + self.is_first * player.rssm._transition(
            prev_recurrent_state, sample_state=False
        )[1].view_as(prev_stochastic_state)
        # set the recurrent state
        new_recurrent_state = player.rssm.recurrent_model(
            torch.cat((prev_stochastic_state, prev_actions), -1),
            prev_recurrent_state,
        )
        # set the stochastic state and change shape
        # pylint: disable=W0212
        stoch_logits, new_stochastic_state = player.rssm._representation(new_recurrent_state, embedded_obs)
        new_stochastic_state = compute_stochastic_state(
            stoch_logits,
            discrete=player.rssm.discrete,
            sample=False,
            validate_args=player.rssm.distribution_cfg.validate_args,
        )
        new_stochastic_state = new_stochastic_state.view(
            *new_stochastic_state.shape[:-2],
            player.stochastic_size * player.discrete_size,
        )
        return new_recurrent_state, new_stochastic_state

    def _latent_state_from_prior(
        self, player: agent.PlayerDV3, recurrent_states: Tensor, stochastic_states: Tensor, actions: Tensor
    ) -> Tuple[Tensor, Tensor]:
        """
        latent_state_from_prior calculates the new latent state using the dynamic model since we no longer
        have an environment observation in imagination.

        Args:
            player (agent.PlayerDV3): agent's player
            recurrent_states (Tensor): previous recurrent states
            stochastic_states (Tensor): previous stochastic states
            actions (Tensor): top k actions from the previous step

        Returns:
            Tuple[List[Tensor], List[Tensor]]: recurrent states, stochastic states
        """
        stoch_state_size = player.stochastic_size * player.discrete_size
        recurrent_state_size = player.recurrent_state_size
        recurrent_states = recurrent_states.reshape(1, -1, recurrent_state_size)
        stochastic_states = stochastic_states.reshape(1, -1, stoch_state_size)
        new_recurrent_states = player.rssm.recurrent_model(
            torch.cat(
                (
                    stochastic_states.repeat_interleave(int(actions.shape[1] / stochastic_states.shape[1]), dim=1),
                    actions,
                ),
                -1,
            ),
            recurrent_states.repeat_interleave(int(actions.shape[1] / recurrent_states.shape[1]), dim=1),
        )
        # pylint: disable=W0212
        _, new_stochastic_states = player.rssm._transition(new_recurrent_states, sample_state=False)
        new_stochastic_states = new_stochastic_states.view(1, -1, stoch_state_size)

        return new_recurrent_states, new_stochastic_states

    def _continue_predictions(self, continue_model, recurrent_states: Tensor, stochastic_states: Tensor) -> Tensor:
        latent_states = torch.cat((stochastic_states, recurrent_states), -1)
        cont_dist = Independent(Bernoulli(logits=continue_model(latent_states)), 1)
        # TODO do we want .mode here instead?
        return cont_dist.sample()

    def _reward_predictions(
        self,
        reward_model,
        recurrent_states: List[Tensor],
        stochastic_states: List[Tensor],
    ) -> List[Dict[str, List[float]]]:
        """
        reward_predictions predict step rewards from the reward model

        Args:
            reward_model (_type_): reward model
            recurrent_states (List[Tensor]): recurrent imagination states
            stochastic_states (List[Tensor]): imagined stochastic states

        Returns:
            Tensor: predicted component step rewards
        """
        latent_states = torch.cat((stochastic_states, recurrent_states), -1)
        decomposed_logits = reward_model(latent_states)
        decomposed_rewards = {k: TwoHotEncodingDistribution(v, dims=1).mean for k, v in decomposed_logits.items()}
        return decomposed_rewards

    def _get_top_k_actions(
        self, k: int, player: agent.PlayerDV3, recurrent_states: Tensor, stochastic_states: Tensor
    ) -> List[Tensor]:
        """
        get_top_k_actions gets the top k actions for the given observation.

        Args:
            k (int): number of top actions to get
            player (agent.PlayerDV3): agent's player class
            obs (Dict[str, Tensor]): environment observation

        Returns:
            Tuple[Tensor]: top k actions
        """
        state = torch.cat(
            (
                stochastic_states.view(1, -1, stochastic_states.shape[-1]),
                recurrent_states.view(1, -1, recurrent_states.shape[-1]),
            ),
            -1,
        )
        out: Tensor = player.actor.model(state)
        pre_dist: List[Tensor] = [head(out) for head in player.actor.mlp_heads]
        if player.actor.is_continuous:
            mean, std = torch.chunk(pre_dist[0], 2, -1)
            # mean = mean.view(-1, 1, mean.shape[-1])
            # std = std.view(-1, 1, std.shape[-1])
            if player.actor.distribution == "tanh_normal":
                mean = 5 * torch.tanh(mean / 5)
                std = F.softplus(std + player.actor.init_std) + player.actor.min_std
                actions_dist = Normal(mean, std)
                actions_dist = Independent(
                    TransformedDistribution(
                        actions_dist, TanhTransform(), validate_args=player.actor.distribution_cfg.validate_args
                    ),
                    1,
                    validate_args=player.actor.distribution_cfg.validate_args,
                )
            elif player.actor.distribution == "normal":
                actions_dist = Normal(mean, std, validate_args=player.actor.distribution_cfg.validate_args)
                actions_dist = Independent(actions_dist, 1, validate_args=player.actor.distribution_cfg.validate_args)
            elif player.actor.distribution == "trunc_normal":
                std = 2 * torch.sigmoid((std + player.actor.init_std) / 2) + player.actor.min_std
                dist = TruncatedNormal(
                    torch.tanh(mean), std, -1, 1, validate_args=player.actor.distribution_cfg.validate_args
                )
                actions_dist = Independent(dist, 1, validate_args=player.actor.distribution_cfg.validate_args)
            # do greedy sampling
            samples = actions_dist.sample((100,))  # 100, 1, 2, 2
            log_prob = actions_dist.log_prob(samples)  # 100, 1, 2
            actions = samples[log_prob.topk(k, dim=0).indices].view(1, -1, samples.shape[-1])
            actions = torch.index_select(
                actions, 1, self._get_cont_action_indices(k, samples.shape[-2], actions.device)
            )
            # wrap in list to keep it consistent with algo code, although we won't ever have > 1 element
            actions = [actions]
        else:
            actions: List[Tensor] = []
            if len(pre_dist) > 1:
                raise NotImplementedError("Multi discrete is not implemented for tree search yet.")
            for logits in pre_dist:
                # pylint: disable=W0212
                actions_dist = OneHotCategoricalStraightThroughValidateArgsTreeSearch(
                    logits=player.actor._uniform_mix(logits), validate_args=player.actor.distribution_cfg.validate_args
                )
                actions.append(actions_dist.mode_top_k(k).view(1, -1, logits.shape[-1]))
        return actions[0]

    def _get_cont_action_indices(self, k, num_nodes, device) -> torch.Tensor:
        indices = torch.zeros(k * num_nodes, device=device, dtype=torch.int32)
        for i in range(num_nodes):
            start = i * (num_nodes * k) + i
            for j in range(k):
                indices[(i * k) + j] = start + (j * num_nodes)
        return indices

    def best_action(self, task: Dict[str, float] = None) -> Tensor:
        """
        best_action gets the best action by the sum of component rewards, weighted by
        task.

        Args:
            task (List[float]): task to find the best reward for.

        Returns:
            Tensor: best action possible at this node
        """
        if task is None:
            return self.root.best_action(self.critic, self.task)
        return self.root.best_action(self.critic, task)

    def best_trajectory(self, task: Dict[str, float] = None) -> Tuple[List[Tensor], Dict[str, List[float]]]:
        """
        best_trajectory Finds the best trajectory of the tree and returns the actions
        as a list.

        Args:
            task (Dict[str, float], optional): task weighting. Defaults to None.

        Returns:
            Tuple[List[Tensor], Dict[str, List[float]]]: actions of the trajectory in order, and rewards
            for each step
        """
        task = self.task if task is None else task
        if self.root.best_child is None:
            # calling this automatically finds best children for all nodes
            _ = self.root.best_action(self.critic, task)
        actions = []
        rewards = {}
        curr_node = self.root
        while not curr_node.is_leaf:
            actions.append(curr_node.best_child.action)
            for k, v in curr_node.best_child.reward_components.items():
                if k in rewards:
                    rewards[k].append(v)
                else:
                    rewards[k] = [v]
            curr_node = curr_node.best_child
        return actions, rewards


class ImaginedVectorNode:
    """
     A single node in an imagined trajectory from a dreamer agent.

    Contains reward and state information.
    """

    def __init__(
        self,
        parent_node: ImaginedVectorNode,
        height: int,
        indx: int,
    ):
        self.parent_node = parent_node
        self.height = height
        self._indx = indx
        self._child_nodes: List[ImaginedVectorNode] = []
        self._best_child_index = None

    @property
    def is_leaf(self) -> bool:
        """
        Returns:
            bool: if this node is a leaf node
        """
        return len(self.children) == 0

    @property
    def is_root(self) -> bool:
        """
        Returns:
            bool: Whether this node is the root node
        """
        return self.parent_node is None

    @property
    def optimal_action(self) -> bool:
        """
        optimal_action If the action chosen would have been chosen anyway.
        """
        return self._best_child_index == 0

    @property
    def children(self) -> List[ImaginedVectorNode]:
        """
        children all child nodes of this node

        Returns:
            List[ImaginedNode]: child nodes
        """
        return self._child_nodes

    @property
    def best_child(self) -> ImaginedVectorNode:
        """Returns the best child calculated by any total reward method or best action"""
        if self.is_leaf or self._best_child_index is None:
            return None
        return self.children[self._best_child_index]

    def get_action(self, actions: List[Dict[str, Tensor]]) -> Tensor:
        return actions[self.height][0][self._indx].view(1, 1, -1)

    def scalar_reward(self, rewards: List[Dict[str, Tensor]]) -> float:
        """
        scalar_reward gets the sum of all rewards for this node only

        Returns:
            float: scalar reward for this node
        """
        if self.is_root:
            return 0.0
        return sum([rew[0][self._indx] for k, rew in rewards[self.height].items() if k != "original_rewards"])

    def reward_components(self, rewards: List[Dict[str, Tensor]]) -> Dict[str, float]:
        """
        reward_components get the component rewards and possibly the original reward for this node

        Returns:
            Dict[str, float]: rewards
        """
        if self.is_root:
            return {}
        return {k: rew[0][self._indx] for k, rew in rewards[self.height].items()}

    def total_scalar_reward(
        self, rewards: List[Dict[str, Tensor]], values: List[Dict[str, Tensor]], value_bootstrap: bool = True
    ) -> float:
        """The total scalar reward of this node and all child node rewards.
        Uses the maximum child's value."""
        if self.is_leaf:
            if value_bootstrap:
                scalar_value = sum(
                    [v[0][self._indx] for k, v in values[self.height].items() if k != "original_rewards"]
                )
                return self.scalar_reward(rewards) + scalar_value
            return self.scalar_reward(rewards)
        child_rewards = [child.total_scalar_reward(rewards, values, value_bootstrap) for child in self.children]
        self._best_child_index = child_rewards.index(max(child_rewards))
        return self.scalar_reward(rewards) + child_rewards[self._best_child_index]

    def total_reward_components(
        self, rewards: List[Dict[str, Tensor]], values: List[Dict[str, Tensor]], value_bootstrap: bool = True
    ) -> Dict[str, float]:
        """Returns the reward components for this node and the best tree path."""
        if self.is_leaf:
            if value_bootstrap:
                return {k: v + values[self.height][k][0][self._indx] for k, v in self.reward_components(rewards)}
            return self.reward_components(rewards)
        child_components = [child.total_reward_components(rewards, values, value_bootstrap) for child in self.children]
        child_sums = [
            sum([v for k, v in rew_components.items() if k != "original_rewards"])
            for rew_components in child_components
        ]
        self._best_child_index = child_sums.index(max(child_sums))
        if self.is_root:
            return child_components[self._best_child_index]
        else:
            return {
                k: v + child_components[self._best_child_index][k] for k, v in self.reward_components(rewards).items()
            }

    def add_children(
        self,
        height,
        indices,
    ):
        """
        add_children adds a child nodes to this node

        Each node is an item on the first axis.

        Args:
            rec_state (_type_): recurrent states for the nodes
            stoch_state (_type_): stochastic states for the nodes
            action (_type_): action taken to get to the node
            reward_components (_type_): step rewards predicted at the node
        """
        for index in indices:
            self._child_nodes.append(
                ImaginedVectorNode(
                    self,
                    height,
                    index,
                )
            )

    def weighted_components(self, rewards: List[Dict[str, Tensor]], task: Dict[str, float]) -> Dict[str, float]:
        """
        weighted_components returns the weighted predicted reward components for this step.

        Args:
            task (Dict[str, float]): task to weight components by

        Returns:
            Dict[str, float]: weighted step components
        """
        if self.is_root:
            return {}
        if task is None:
            return {
                k_rew: v_rew for k_rew, v_rew in self.reward_components(rewards).items() if k_rew != "original_rewards"
            }
        else:
            return {
                k_rew: v_rew * task[k_rew]
                for k_rew, v_rew in self.reward_components(rewards).items()
                if k_rew != "original_rewards"
            }

    def total_weighted_components(
        self,
        rewards: List[Dict[str, Tensor]],
        values: List[Dict[str, Tensor]],
        task: Dict[str, float],
        value_bootstrap: bool = True,
    ) -> Dict[str, float]:
        """
        total_weighted_components returns the weight components of this node and the best child
        nodes according to the weighted sum.

        Args:
            task (Dict[str, float]): task to weight components by

        Returns:
            Dict[str, float]: weight reward components
        """
        weighted_components = self.weighted_components(rewards, task)
        if self.is_leaf:
            if value_bootstrap:
                return {k: v + (values[self.height][k][0][self._indx] * task[k]) for k, v in weighted_components}
            return weighted_components
        child_weighted_components = [
            child.total_weighted_components(rewards, values, task, value_bootstrap) for child in self.children
        ]
        child_weighted_sums = [
            sum([v for k, v in rew_components.items() if k != "original_rewards"])
            for rew_components in child_weighted_components
        ]
        self._best_child_index = child_weighted_sums.index(max(child_weighted_sums))
        if self.is_root:
            return child_weighted_components[self._best_child_index]
        else:
            return {k: v + child_weighted_components[self._best_child_index][k] for k, v in weighted_components.items()}

    def weighted_scalar_reward(self, rewards: List[Dict[str, Tensor]], task: Dict[str, float]) -> float:
        """
        weighted_scalar_reward calculates the weighted scalar reward according to task

        Args:
            task (Dict[str, float]): task to weight rewards by

        Returns:
            float: weight scalar reward
        """
        if self.is_root:
            return 0.0
        if task is None:
            return sum(
                [v_rew for k_rew, v_rew in self.reward_components(rewards).items() if k_rew != "original_rewards"]
            )
        else:
            return sum(
                [
                    v_rew * task[k_rew]
                    for k_rew, v_rew in self.reward_components(rewards).items()
                    if k_rew != "original_rewards"
                ]
            )

    def total_weighted_scalar_reward(
        self,
        rewards: List[Dict[str, Tensor]],
        values: List[Dict[str, Tensor]],
        task: Dict[str, float],
        value_bootstrap: bool = True,
    ) -> float:
        """
        total_weighted_scalar_reward the scalar weighted reward of this node and all
        child nodes with the best potential reward

        Args:
            task (Dict[str, float]): task weighting

        Returns:
            float: total scalar reward
        """
        if self.is_leaf:
            if value_bootstrap:
                return self.weighted_scalar_reward(rewards, task) + sum(
                    [v[0][self._indx] * task[k] for k, v in values[self.height].items() if k != "original_rewards"]
                )
            return self.weighted_scalar_reward(rewards, task)
        child_weighted_rewards = [
            child.total_weighted_scalar_reward(rewards, values, task, value_bootstrap) for child in self.children
        ]
        self._best_child_index = child_weighted_rewards.index(max(child_weighted_rewards))
        if self.is_root:
            return child_weighted_rewards[self._best_child_index]
        return self.weighted_scalar_reward(rewards, task) + child_weighted_rewards[self._best_child_index]

    def best_action(
        self,
        rewards: List[Dict[str, Tensor]],
        values: List[Dict[str, Tensor]],
        actions: List[Dict[str, Tensor]],
        value_bootstrap: bool = True,
        task: Dict[str, float] = None,
    ) -> Tensor:
        """
        best_action Looks for the node with the best scalar weighted reward according
        to task and returns the action for that node.

        Args:
            task (Dict[str, float], optional): task to use. Defaults to None.

        Returns:
            Tensor: best action possible at this node
        """
        rewards = (
            [child.total_scalar_reward(rewards, values, value_bootstrap) for child in self.children]
            if task is None
            else [child.total_weighted_scalar_reward(rewards, values, task, value_bootstrap) for child in self.children]
        )
        self._best_child_index = rewards.index(max(rewards))
        return self.children[self._best_child_index].get_action(actions)


class ImaginedVectorTree:
    """
    An imagined tree of trajectories for a dreamer agent. The root node is the latent state
    posterior (from the actual environment interaction).
    """

    def __init__(
        self,
        planning_horizon: int,
        max_children: int,
        player: agent.PlayerDV3,
        reward_model,
        critic,
        continue_model,
        obs: Dict[str, Tensor],
        prev_rec_state: Tensor,
        prev_stoch_state: Tensor,
        prev_action: Tensor,
        task: Dict[str, float] = None,
        value_bootstrap: bool = False,
        is_first: bool = False,
    ):
        self._prev_rec_state = prev_rec_state
        self._prev_stoch_state = prev_stoch_state
        self._prev_action = prev_action
        self._obs = obs
        self.player = player
        self.task = task
        self.horizon = planning_horizon
        self.max_children = max_children
        self._height = 0
        self._nodes = []
        self.reward_model = reward_model
        self.critic = critic
        self.continue_model = continue_model
        self.value_bootstrap = value_bootstrap
        self.is_first = is_first
        self.stochastic_states = []
        self.recurrent_states = []
        self.rewards = [[]]
        self.values = [[]]
        self.actions = [[]]
        self.continues = [[]]

        # calculate the actual rec state and latent rep from the env obs and env action
        root_recurrent_state, root_stochastic_state = self._latent_state_from_obs(
            player, obs, self._prev_rec_state, self._prev_stoch_state, self._prev_action
        )
        self.stochastic_states.append(root_stochastic_state)
        self.recurrent_states.append(root_recurrent_state)
        self.root = ImaginedVectorNode(None, 0, 0)
        self._nodes.append([self.root])

    @property
    def prev_recurrent_state(self) -> Tensor:
        """Original recurrent state from the environment."""
        return self._prev_rec_state

    @property
    def prev_stochastic_state(self) -> Tensor:
        """Original stochastic state from the environment, the posterior."""
        return self._prev_stoch_state

    @property
    def prev_action(self) -> Tensor:
        """Action previously taken in the environment to get to the root node."""
        return self._prev_action

    @property
    def original_obs(self) -> Dict[str, Tensor]:
        """Original observation of the environment"""
        return self._obs

    @property
    def height(self) -> int:
        """Current tree height"""
        return self._height

    def step(self):
        """
        step Add one level to the planning tree.
        """
        assert len(self._nodes) > 0, "Cannot call step when there are no nodes."
        curr_nodes = self._nodes[-1]
        num_nodes = len(curr_nodes)
        rec_states = self.recurrent_states[self._height]
        stoch_states = self.stochastic_states[self._height]
        self._height += 1
        actions = self._get_top_k_actions(self.max_children, self.player, rec_states, stoch_states)
        self.actions.append(actions)
        # get the new latent states after taking top k actions, to get k recurrent states
        new_rec_states, new_stoch_states = self._latent_state_from_prior(self.player, rec_states, stoch_states, actions)
        self.recurrent_states.append(new_rec_states)
        self.stochastic_states.append(new_stoch_states)
        # get the predicted rewards for the child nodes
        predicted_rewards = self._reward_predictions(self.reward_model, new_rec_states, new_stoch_states)
        predicted_rewards = {k: v.cpu().numpy() for k, v in predicted_rewards.items()}
        self.rewards.append(predicted_rewards)
        continues = self._continue_predictions(self.continue_model, new_rec_states, new_stoch_states)
        self.continues.append(continues)
        if self._height == self.horizon and self.value_bootstrap:
            predicted_values = self._value_predictions(self.critic, new_rec_states, new_stoch_states)
            predicted_values = {k: v.cpu().numpy() for k, v in predicted_values.items()}
        else:
            predicted_values = []
        self.values.append(predicted_values)
        # change shapes and chunk for each node
        node_indices = np.array_split(range(continues.shape[1]), num_nodes)
        new_nodes = []
        for curr_node, indices in zip(curr_nodes, node_indices):
            curr_node.add_children(self._height, indices)
            new_nodes.extend(curr_node.children)
        self._nodes.append(new_nodes)

    def _latent_state_from_obs(
        self,
        player: agent.PlayerDV3,
        obs: Dict[str, Tensor],
        prev_recurrent_state: Tensor,
        prev_stochastic_state: Tensor,
        prev_actions: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        """
        latent_state_from_obs Calculates the new recurrent state and new latent representation
        from the previous latent state and previous actions and the environment observation.

        Args:
            player (agent.PlayerDV3): agent's player class
            obs (Dict[str, Tensor]): environment observation
            prev_recurrent_states (Tensor): last recurrent state
            prev_stochastic_states (Tensor): last stochastic state
            prev_actions (Tensor): last action taken

        Returns:
            Tuple[Tensor, Tensor]: new recurrent state and new stochastic (posterior) latent representation
        """
        # embed the observation
        embedded_obs = player.encoder(obs)
        # handle if is_first
        prev_actions = (1 - self.is_first) * prev_actions
        prev_recurrent_state = (1 - self.is_first) * prev_recurrent_state + self.is_first * torch.tanh(
            torch.zeros_like(prev_recurrent_state)
        )
        prev_stochastic_state = (1 - self.is_first) * prev_stochastic_state + self.is_first * player.rssm._transition(
            prev_recurrent_state, sample_state=False
        )[1].view_as(prev_stochastic_state)
        # set the recurrent state
        new_recurrent_state = player.rssm.recurrent_model(
            torch.cat((prev_stochastic_state, prev_actions), -1),
            prev_recurrent_state,
        )
        # set the stochastic state and change shape
        # pylint: disable=W0212
        stoch_logits, new_stochastic_state = player.rssm._representation(new_recurrent_state, embedded_obs)
        new_stochastic_state = compute_stochastic_state(
            stoch_logits,
            discrete=player.rssm.discrete,
            sample=False,
            validate_args=player.rssm.distribution_cfg.validate_args,
        )
        new_stochastic_state = new_stochastic_state.view(
            *new_stochastic_state.shape[:-2],
            player.stochastic_size * player.discrete_size,
        )
        return new_recurrent_state, new_stochastic_state

    def _latent_state_from_prior(
        self, player: agent.PlayerDV3, recurrent_states: Tensor, stochastic_states: Tensor, actions: Tensor
    ) -> Tuple[Tensor, Tensor]:
        """
        latent_state_from_prior calculates the new latent state using the dynamic model since we no longer
        have an environment observation in imagination.

        Args:
            player (agent.PlayerDV3): agent's player
            recurrent_states (Tensor): previous recurrent states
            stochastic_states (Tensor): previous stochastic states
            actions (Tensor): top k actions from the previous step

        Returns:
            Tuple[List[Tensor], List[Tensor]]: recurrent states, stochastic states
        """
        stoch_state_size = player.stochastic_size * player.discrete_size
        recurrent_state_size = player.recurrent_state_size
        recurrent_states = recurrent_states.reshape(1, -1, recurrent_state_size)
        stochastic_states = stochastic_states.reshape(1, -1, stoch_state_size)
        new_recurrent_states = player.rssm.recurrent_model(
            torch.cat(
                (
                    stochastic_states.repeat_interleave(int(actions.shape[1] / stochastic_states.shape[1]), dim=1),
                    actions,
                ),
                -1,
            ),
            recurrent_states.repeat_interleave(int(actions.shape[1] / recurrent_states.shape[1]), dim=1),
        )
        # pylint: disable=W0212
        _, new_stochastic_states = player.rssm._transition(new_recurrent_states, sample_state=False)
        new_stochastic_states = new_stochastic_states.view(1, -1, stoch_state_size)

        return new_recurrent_states, new_stochastic_states

    def _continue_predictions(self, continue_model, recurrent_states: Tensor, stochastic_states: Tensor) -> Tensor:
        latent_states = torch.cat((stochastic_states, recurrent_states), -1)
        cont_dist = Independent(Bernoulli(logits=continue_model(latent_states)), 1)
        # TODO do we want .mode here instead?
        return cont_dist.sample()

    def _reward_predictions(
        self,
        reward_model,
        recurrent_states: List[Tensor],
        stochastic_states: List[Tensor],
    ) -> List[Dict[str, List[float]]]:
        """
        reward_predictions predict step rewards from the reward model

        Args:
            reward_model (_type_): reward model
            recurrent_states (List[Tensor]): recurrent imagination states
            stochastic_states (List[Tensor]): imagined stochastic states

        Returns:
            Tensor: predicted component step rewards
        """
        latent_states = torch.cat((stochastic_states, recurrent_states), -1)
        decomposed_logits = reward_model(latent_states)
        decomposed_rewards = {k: TwoHotEncodingDistribution(v, dims=1).mean for k, v in decomposed_logits.items()}
        return decomposed_rewards

    def _value_predictions(
        self,
        critic,
        recurrent_states: List[Tensor],
        stochastic_states: List[Tensor],
    ) -> List[Dict[str, List[float]]]:
        """
        values_predictions predict step rewards from the reward model

        Args:
            critic (_type_): critic model
            recurrent_states (List[Tensor]): recurrent imagination states
            stochastic_states (List[Tensor]): imagined stochastic states

        Returns:
            Tensor: predicted component step rewards
        """
        latent_states = torch.cat((stochastic_states, recurrent_states), -1)
        decomposed_logits = critic(latent_states)
        decomposed_values = {k: TwoHotEncodingDistribution(v, dims=1).mean for k, v in decomposed_logits.items()}
        return decomposed_values

    def _get_top_k_actions(
        self, k: int, player: agent.PlayerDV3, recurrent_states: Tensor, stochastic_states: Tensor
    ) -> List[Tensor]:
        """
        get_top_k_actions gets the top k actions for the given observation.

        Args:
            k (int): number of top actions to get
            player (agent.PlayerDV3): agent's player class
            obs (Dict[str, Tensor]): environment observation

        Returns:
            Tuple[Tensor]: top k actions
        """
        state = torch.cat(
            (
                stochastic_states.view(1, -1, stochastic_states.shape[-1]),
                recurrent_states.view(1, -1, recurrent_states.shape[-1]),
            ),
            -1,
        )
        out: Tensor = player.actor.model(state)
        pre_dist: List[Tensor] = [head(out) for head in player.actor.mlp_heads]
        if player.actor.is_continuous:
            mean, std = torch.chunk(pre_dist[0], 2, -1)
            # mean = mean.view(-1, 1, mean.shape[-1])
            # std = std.view(-1, 1, std.shape[-1])
            if player.actor.distribution == "tanh_normal":
                mean = 5 * torch.tanh(mean / 5)
                std = F.softplus(std + player.actor.init_std) + player.actor.min_std
                actions_dist = Normal(mean, std)
                actions_dist = Independent(
                    TransformedDistribution(
                        actions_dist, TanhTransform(), validate_args=player.actor.distribution_cfg.validate_args
                    ),
                    1,
                    validate_args=player.actor.distribution_cfg.validate_args,
                )
            elif player.actor.distribution == "normal":
                actions_dist = Normal(mean, std, validate_args=player.actor.distribution_cfg.validate_args)
                actions_dist = Independent(actions_dist, 1, validate_args=player.actor.distribution_cfg.validate_args)
            elif player.actor.distribution == "trunc_normal":
                std = 2 * torch.sigmoid((std + player.actor.init_std) / 2) + player.actor.min_std
                dist = TruncatedNormal(
                    torch.tanh(mean), std, -1, 1, validate_args=player.actor.distribution_cfg.validate_args
                )
                actions_dist = Independent(dist, 1, validate_args=player.actor.distribution_cfg.validate_args)
            # do greedy sampling
            samples = actions_dist.sample((100,))  # 100, 1, 2, 2
            log_prob = actions_dist.log_prob(samples)  # 100, 1, 2
            actions = samples[log_prob.topk(k, dim=0).indices].view(1, -1, samples.shape[-1])
            actions = torch.index_select(
                actions, 1, self._get_cont_action_indices(k, samples.shape[-2], actions.device)
            )
            # wrap in list to keep it consistent with algo code, although we won't ever have > 1 element
            actions = [actions]
        else:
            actions: List[Tensor] = []
            if len(pre_dist) > 1:
                raise NotImplementedError("Multi discrete is not implemented for tree search yet.")
            for logits in pre_dist:
                # pylint: disable=W0212
                actions_dist = OneHotCategoricalStraightThroughValidateArgsTreeSearch(
                    logits=player.actor._uniform_mix(logits), validate_args=player.actor.distribution_cfg.validate_args
                )
                actions.append(actions_dist.mode_top_k(k).view(1, -1, logits.shape[-1]))
        return actions[0]

    def _get_cont_action_indices(self, k, num_nodes, device) -> torch.Tensor:
        indices = torch.zeros(k * num_nodes, device=device, dtype=torch.int32)
        for i in range(num_nodes):
            start = i * (num_nodes * k) + i
            for j in range(k):
                indices[(i * k) + j] = start + (j * num_nodes)
        return indices

    def best_action(self, task: Dict[str, float] = None) -> Tensor:
        """
        best_action gets the best action by the sum of component rewards, weighted by
        task.

        Args:
            task (List[float]): task to find the best reward for.

        Returns:
            Tensor: best action possible at this node
        """
        if task is None:
            return self.root.best_action(self.rewards, self.values, self.actions, self.value_bootstrap, self.task)
        return self.root.best_action(self.rewards, self.values, self.actions, self.value_bootstrap, task)

    def best_trajectory(self, task: Dict[str, float] = None) -> Tuple[List[Tensor], Dict[str, List[float]]]:
        """
        best_trajectory Finds the best trajectory of the tree and returns the actions
        as a list.

        Args:
            task (Dict[str, float], optional): task weighting. Defaults to None.

        Returns:
            Tuple[List[Tensor], Dict[str, List[float]]]: actions of the trajectory in order, and rewards
            for each step
        """
        task = self.task if task is None else task
        if self.root.best_child is None:
            # calling this automatically finds best children for all nodes
            _ = self.root.best_action(self.critic, task)
        actions = []
        rewards = {}
        curr_node = self.root
        while not curr_node.is_leaf:
            actions.append(curr_node.best_child.action)
            for k, v in curr_node.best_child.reward_components.items():
                if k in rewards:
                    rewards[k].append(v)
                else:
                    rewards[k] = [v]
            curr_node = curr_node.best_child
        return actions, rewards


class MPPI(BaseActionStrategy):
    """MPPI MPC model-predictive path integral implementation for choosing best action
    """
    def __init__(
        self,
        world_model: _FabricModule,  # pylint: disable=W0613
        critic: _FabricModule,  # pylint: disable=W0613
        num_pi_trajs: int = 24,
        num_trajs: int = 512,
        num_iters: int = 6,
        horizon: int = 3,
        min_std: float = 0.05,
        max_std: float = 2,
        num_elites: int = 64,
        temperature: float = 0.5,
        discount: float = 0.97,
        visualize: bool = False
    ):
        self.world_model = world_model
        self.critic = critic
        self.prev_mean = None
        self.num_pi_trajs = num_pi_trajs
        self.num_trajs = num_trajs
        self.num_iters = num_iters
        self.horizon = horizon
        self.min_std = min_std
        self.max_std = max_std
        self.num_elites = num_elites
        self.temperature = temperature
        self.discount = discount
        self.visualize = visualize
        self.visualization_data = None

    def get_visualization_data(self):
        """
        get_visualization_data Gets the data for visualizations.
        """
        return self.visualization_data

    def _get_actions(
        self, player: agent.PlayerDV3, recurrent_states: Tensor, stochastic_states: Tensor
    ) -> List[Tensor]:
        """
        get_k_actions gets the top k actions for the given observation.

        Args:
            k (int): number of top actions to get
            player (agent.PlayerDV3): agent's player class
            obs (Dict[str, Tensor]): environment observation

        Returns:
            Tuple[Tensor]: top k actions
        """
        state = torch.cat(
            (
                stochastic_states.view(1, -1, stochastic_states.shape[-1]),
                recurrent_states.view(1, -1, recurrent_states.shape[-1]),
            ),
            -1,
        )
        out: Tensor = player.actor.model(state)
        pre_dist: List[Tensor] = [head(out) for head in player.actor.mlp_heads]
        if player.actor.is_continuous:
            mean, std = torch.chunk(pre_dist[0], 2, -1)
            # mean = mean.view(-1, 1, mean.shape[-1])
            # std = std.view(-1, 1, std.shape[-1])
            if player.actor.distribution == "tanh_normal":
                mean = 5 * torch.tanh(mean / 5)
                std = F.softplus(std + player.actor.init_std) + player.actor.min_std
                actions_dist = Normal(mean, std)
                actions_dist = Independent(
                    TransformedDistribution(
                        actions_dist, TanhTransform(), validate_args=player.actor.distribution_cfg.validate_args
                    ),
                    1,
                    validate_args=player.actor.distribution_cfg.validate_args,
                )
            elif player.actor.distribution == "normal":
                actions_dist = Normal(mean, std, validate_args=player.actor.distribution_cfg.validate_args)
                actions_dist = Independent(actions_dist, 1, validate_args=player.actor.distribution_cfg.validate_args)
            elif player.actor.distribution == "trunc_normal":
                std = 2 * torch.sigmoid((std + player.actor.init_std) / 2) + player.actor.min_std
                dist = TruncatedNormal(
                    torch.tanh(mean), std, -1, 1, validate_args=player.actor.distribution_cfg.validate_args
                )
                actions_dist = Independent(dist, 1, validate_args=player.actor.distribution_cfg.validate_args)
            # do greedy sampling
            samples = actions_dist.sample((1,))  # 100, 1, 2, 2
            actions = samples.view(1, -1, samples.shape[-1])
        else:
            raise NotImplementedError("Cannot use MPPI with discrete action spaces.")
        return actions

    def _latent_state_from_prior(
        self, player: agent.PlayerDV3, recurrent_states: Tensor, stochastic_states: Tensor, actions: Tensor
    ) -> Tuple[Tensor, Tensor]:
        """
        latent_state_from_prior calculates the new latent state using the dynamic model since we no longer
        have an environment observation in imagination.

        Args:
            player (agent.PlayerDV3): agent's player
            recurrent_states (Tensor): previous recurrent states
            stochastic_states (Tensor): previous stochastic states
            actions (Tensor): top k actions from the previous step

        Returns:
            Tuple[List[Tensor], List[Tensor]]: recurrent states, stochastic states
        """
        stoch_state_size = player.stochastic_size * player.discrete_size
        recurrent_state_size = player.recurrent_state_size
        recurrent_states = recurrent_states.reshape(1, -1, recurrent_state_size)
        stochastic_states = stochastic_states.reshape(1, -1, stoch_state_size)
        new_recurrent_states = player.rssm.recurrent_model(
            torch.cat(
                (
                    stochastic_states.repeat_interleave(int(actions.shape[1] / stochastic_states.shape[1]), dim=1),
                    actions,
                ),
                -1,
            ),
            recurrent_states.repeat_interleave(int(actions.shape[1] / recurrent_states.shape[1]), dim=1),
        )
        # pylint: disable=W0212
        _, new_stochastic_states = player.rssm._transition(new_recurrent_states, sample_state=False)
        new_stochastic_states = new_stochastic_states.view(1, -1, stoch_state_size)

        return new_recurrent_states, new_stochastic_states

    def _reward_predictions(
        self,
        reward_model,
        recurrent_states: List[Tensor],
        stochastic_states: List[Tensor],
    ) -> List[Dict[str, List[float]]]:
        """
        reward_predictions predict step rewards from the reward model

        Args:
            reward_model (_type_): reward model
            recurrent_states (List[Tensor]): recurrent imagination states
            stochastic_states (List[Tensor]): imagined stochastic states

        Returns:
            Tensor: predicted component step rewards
        """
        latent_states = torch.cat((stochastic_states, recurrent_states), -1)
        decomposed_logits = reward_model(latent_states)
        decomposed_rewards = {k: TwoHotEncodingDistribution(v, dims=1).mean for k, v in decomposed_logits.items()}
        return decomposed_rewards

    def _value_predictions(
        self,
        critic,
        recurrent_states: List[Tensor],
        stochastic_states: List[Tensor],
    ) -> List[Dict[str, List[float]]]:
        """
        values_predictions predict step rewards from the reward model

        Args:
            critic (_type_): critic model
            recurrent_states (List[Tensor]): recurrent imagination states
            stochastic_states (List[Tensor]): imagined stochastic states

        Returns:
            Tensor: predicted component step rewards
        """
        latent_states = torch.cat((stochastic_states, recurrent_states), -1)
        decomposed_logits = critic(latent_states)
        decomposed_values = {k: TwoHotEncodingDistribution(v, dims=1).mean for k, v in decomposed_logits.items()}
        return decomposed_values

    def _estimate_value(
            self,
            player,
            reward_model,
            critic,
            recurrent_states: List[Tensor],
            stochastic_states: List[Tensor],
            action_seq,
            task=None
        ):
        # add step rewards up to horizon
        rewards = dict()
        discount = self.discount
        for t in range(self.horizon):
            rews = self._reward_predictions(reward_model, recurrent_states, stochastic_states)
            for rew_key, rew in rews.items():
                rews[rew_key] = rew * discount
            discount *= discount
            recurrent_states, stochastic_states = self._latent_state_from_prior(player, recurrent_states, stochastic_states, action_seq[t].unsqueeze(0))
            if t == 0:
                rewards = rews
                if "original_rewards" in rewards:
                    del rewards["original_rewards"]
            else:
                for rew_key in rewards:
                    rewards[rew_key] += rews[rew_key]
        # add value bootstrap
        values = self._value_predictions(critic, recurrent_states, stochastic_states)
        for val_key in values:
            if val_key == "original_rewards":
                continue
            rewards[val_key] += values[val_key] * discount
        # scale by task
        if task:
            for rew_key, rew in rewards.items():
                rewards[rew_key] = task[rew_key] * rew
        # sum and return rewards
        sums = torch.zeros_like(list(rewards.values())[0])
        for rew in rewards.values():
            sums += rew
        return sums.squeeze()

    def get_action(
        self,
        player: agent.PlayerDV3,
        obs: Dict[str, Tensor],
        is_training: bool = False,
        mask: Optional[Dict[str, np.ndarray]] = None,
        **kwargs,
    ):
        """
        Conduct one pass of MPPI.

        Args:
            obs (Dict[str, Tensor]): the current observations.
            is_training (bool): whether it is training.
                Default to True.

        Returns:
            The actions the agent has to perform.
        """
        # general vars
        obs_key = "obs"
        if "obs" not in obs and "rgb" in obs:
            obs_key = "rgb"
        num_envs = obs[obs_key].shape[1]
        task = kwargs.get("task", None)
        is_first = True if torch.max(player.recurrent_state) == 0 else False

        # update latent state of player
        embedded_obs = player.encoder(obs)
        player.recurrent_state = player.rssm.recurrent_model(
            torch.cat((player.stochastic_state, player.actions), -1),
            player.recurrent_state,
        )  # 1, 1, 256
        stoch_logits = player.rssm.representation_model(torch.cat((player.recurrent_state, embedded_obs), -1))
        stoch_logits = player.rssm._uniform_mix(stoch_logits)
        player.stochastic_state = compute_stochastic_state(
            stoch_logits, discrete=player.rssm.discrete, sample=is_training, validate_args=player.rssm.distribution_cfg.validate_args
        )
        player.stochastic_state = player.stochastic_state.view(
            *player.stochastic_state.shape[:-2],
            player.stochastic_size * player.discrete_size,
        )

        # bias some MPPI trajectories with learned policy
        if self.num_pi_trajs > 0:
            pi_actions = torch.empty(self.horizon, self.num_pi_trajs, np.prod(player.actions_dim), device=player.device)
            new_rec_states = torch.repeat_interleave(player.recurrent_state, self.num_pi_trajs, dim=1)
            new_stoch_states = torch.repeat_interleave(player.stochastic_state, self.num_pi_trajs, dim=1)
            for t in range(self.horizon - 1):
                pi_actions[t] = self._get_actions(player, new_rec_states, new_stoch_states)[0]
                new_rec_states, new_stoch_states = self._latent_state_from_prior(
                    player, new_rec_states, new_stoch_states, pi_actions[t].unsqueeze(0)
                )
            pi_actions[-1] = self._get_actions(player, new_rec_states, new_stoch_states)[0]

        # init mean, std and latent states for MPPI iters
        new_rec_states = torch.repeat_interleave(player.recurrent_state, self.num_trajs, dim=1)
        new_stoch_states = torch.repeat_interleave(player.stochastic_state, self.num_trajs, dim=1)
        mean = torch.zeros(self.horizon, np.prod(player.actions_dim), device=player.device)
        std = self.max_std * torch.ones(self.horizon, np.prod(player.actions_dim), device=player.device)
        if not is_first:
            mean[:-1] = self.prev_mean[1:]
        actions = torch.empty(self.horizon, self.num_trajs, np.prod(player.actions_dim), device=player.device)
        if self.num_pi_trajs > 0:
            actions[:, :self.num_pi_trajs] = pi_actions

        # iter MPPI
        for _ in range(self.num_iters):
            # form actions
            actions[:, self.num_pi_trajs:] = (
                mean.unsqueeze(1) + std.unsqueeze(1) * torch.randn(
                    self.horizon, self.num_trajs-self.num_pi_trajs, np.prod(player.actions_dim), device=player.device
                )
            ).clamp(-1, 1)
            # evaluate actions
            values = self._estimate_value(player, self.world_model.reward_model, self.critic, new_rec_states, new_stoch_states, actions, task)
            elite_idxs = torch.topk(values, self.num_elites).indices
            elite_values, elite_actions = values[elite_idxs], actions[:, elite_idxs]
            # update mean and std
            max_value = elite_values.max(0)[0]
            score = torch.exp(self.temperature*(elite_values - max_value))
            score /= score.sum(0)
            mean = torch.sum(score.unsqueeze(0).unsqueeze(-1) * elite_actions, dim=1) / (score.sum(0) + 1e-9)
            std = torch.sqrt(torch.sum(score.unsqueeze(0).unsqueeze(-1) * (elite_actions - mean.unsqueeze(1)) ** 2, dim=1) / (score.sum(0) + 1e-9)).clamp_(self.min_std, self.max_std)

        # select action
        score = score.cpu().numpy()
        # selected_action_dim = np.random.choice(np.arange(score.shape[0]), p=score)
        actions = elite_actions[:, np.random.choice(np.arange(score.shape[0]), p=score)]
        self.prev_mean = mean

        if self.visualize:
            # # Store visualization data from the best performing imagined trajectories
            # compute predicted states + rewards
            stoch_state_size = player.stochastic_size * player.discrete_size
            imagined_trajectory = torch.empty(
                self.horizon + 1,
                num_envs,
                stoch_state_size + player.recurrent_state_size,
                device=player.device,
            )

            with torch.no_grad():
                # compute imagined rollout to collect actor means (+ std devs)
                stoch_state_size = player.stochastic_size * player.discrete_size

                viz_imagined_prior = player.stochastic_state.detach()
                viz_recurrent_state = player.recurrent_state.detach()

                imagined_trajectory[0] = torch.cat((viz_imagined_prior, viz_recurrent_state), -1)

                # Imagine trajectory in the latent space
                for i in range(0, self.horizon):
                    # Compute Actor's output
                    imagined_latent_state = torch.cat((viz_imagined_prior, viz_recurrent_state), -1)
                    viz_imagined_prior, viz_recurrent_state = self.world_model.rssm.imagination(viz_imagined_prior, viz_recurrent_state, actions[:,i].unsqueeze(dim=0))
                    viz_imagined_prior = viz_imagined_prior.view(1, -1, stoch_state_size)
                    # save predictions
                    imagined_trajectory[i+1] = imagined_latent_state

            reconstructed_obs = self.world_model.observation_model(imagined_trajectory)[obs_key]
            predicted_values_dict = self.critic(imagined_trajectory)
            predicted_rewards_dict = self.world_model.reward_model(imagined_trajectory)

            # if isinstance(predicted_values, dict) and isinstance(predicted_rewards, dict):
            #     # handle DVF
            predicted_values_means = {
                k: TwoHotEncodingDistribution(v.to("cpu"), dims=1).mean for k, v in predicted_values_dict.items()
            }
            # decomposed reward dict distributions
            predicted_rewards_means = {
                k: TwoHotEncodingDistribution(v.to("cpu"), dims=1).mean for k, v in predicted_rewards_dict.items()
            }
            self.visualization_data = {
                "imagined_obs": reconstructed_obs.to("cpu"),
                "imagined_actions": actions.to("cpu"),
                "imagined_values": predicted_values_means,
                "imagined_rewards": predicted_rewards_means,
            }

        # player.actions = curr_actions
        # if is_training:
        #     curr_actions = (curr_actions,)
        # return curr_actions

        a, std = actions[0], std[0]
        if is_training:
            a += std * torch.randn(np.prod(player.actions_dim), device=std.device)
        return [a.clamp_(-1, 1)]


class FastMPPI(BaseActionStrategy):
    """MPPI MPC model-predictive path integral implementation for choosing best action
    """
    def __init__(
        self,
        world_model: _FabricModule,  # pylint: disable=W0613
        critic: _FabricModule,  # pylint: disable=W0613
        num_pi_trajs: int = 24,
        num_trajs: int = 512,
        num_iters: int = 6,
        horizon: int = 3,
        min_std: float = 0.05,
        max_std: float = 2,
        num_elites: int = 64,
        temperature: float = 0.5,
        discount: float = 0.97,
        visualize: bool = False,
        use_tanh: bool = False
    ):
        self.world_model = world_model
        self.critic = critic
        self.prev_mean = None
        self.num_pi_trajs = num_pi_trajs
        self.num_trajs = num_trajs
        self.num_iters = num_iters
        self.horizon = horizon
        self.min_std = min_std
        self.max_std = max_std
        self.num_elites = num_elites
        self.temperature = temperature
        self.discount = discount
        self.visualize = visualize
        self.visualization_data = None
        self.use_tanh = use_tanh

    def get_visualization_data(self):
        """
        get_visualization_data Gets the data for visualizations.
        """
        return self.visualization_data

    def _get_actions(
        self, player: agent.PlayerDV3, recurrent_states: Tensor, stochastic_states: Tensor
    ) -> List[Tensor]:
        """
        get_k_actions gets the top k actions for the given observation.

        Args:
            k (int): number of top actions to get
            player (agent.PlayerDV3): agent's player class
            obs (Dict[str, Tensor]): environment observation

        Returns:
            Tuple[Tensor]: top k actions
        """
        state = torch.cat(
            (
                stochastic_states.view(1, -1, stochastic_states.shape[-1]),
                recurrent_states.view(1, -1, recurrent_states.shape[-1]),
            ),
            -1,
        )
        out: Tensor = player.actor.model(state)
        pre_dist: List[Tensor] = [head(out) for head in player.actor.mlp_heads]
        if player.actor.is_continuous:
            mean, std = torch.chunk(pre_dist[0], 2, -1)
            # mean = mean.view(-1, 1, mean.shape[-1])
            # std = std.view(-1, 1, std.shape[-1])
            if player.actor.distribution == "tanh_normal":
                mean = 5 * torch.tanh(mean / 5)
                std = F.softplus(std + player.actor.init_std) + player.actor.min_std
                actions_dist = Normal(mean, std)
                actions_dist = Independent(
                    TransformedDistribution(
                        actions_dist, TanhTransform(), validate_args=player.actor.distribution_cfg.validate_args
                    ),
                    1,
                    validate_args=player.actor.distribution_cfg.validate_args,
                )
            elif player.actor.distribution == "normal":
                actions_dist = Normal(mean, std, validate_args=player.actor.distribution_cfg.validate_args)
                actions_dist = Independent(actions_dist, 1, validate_args=player.actor.distribution_cfg.validate_args)
            elif player.actor.distribution == "trunc_normal":
                std = 2 * torch.sigmoid((std + player.actor.init_std) / 2) + player.actor.min_std
                dist = TruncatedNormal(
                    torch.tanh(mean), std, -1, 1, validate_args=player.actor.distribution_cfg.validate_args
                )
                actions_dist = Independent(dist, 1, validate_args=player.actor.distribution_cfg.validate_args)
            # do greedy sampling
            samples = actions_dist.sample((1,))  # 100, 1, 2, 2
            actions = samples.view(1, -1, samples.shape[-1])
        else:
            raise NotImplementedError("Cannot use MPPI with discrete action spaces.")
        return actions

    def _latent_state_from_prior(
        self, player: agent.PlayerDV3, recurrent_states: Tensor, stochastic_states: Tensor, actions: Tensor
    ) -> Tuple[Tensor, Tensor]:
        """
        latent_state_from_prior calculates the new latent state using the dynamic model since we no longer
        have an environment observation in imagination.

        Args:
            player (agent.PlayerDV3): agent's player
            recurrent_states (Tensor): previous recurrent states
            stochastic_states (Tensor): previous stochastic states
            actions (Tensor): top k actions from the previous step

        Returns:
            Tuple[List[Tensor], List[Tensor]]: recurrent states, stochastic states
        """
        stoch_state_size = player.stochastic_size * player.discrete_size
        recurrent_state_size = player.recurrent_state_size
        recurrent_states = recurrent_states.reshape(1, -1, recurrent_state_size)
        stochastic_states = stochastic_states.reshape(1, -1, stoch_state_size)
        new_recurrent_states = player.rssm.recurrent_model(
            torch.cat(
                (
                    stochastic_states.repeat_interleave(int(actions.shape[1] / stochastic_states.shape[1]), dim=1),
                    actions,
                ),
                -1,
            ),
            recurrent_states.repeat_interleave(int(actions.shape[1] / recurrent_states.shape[1]), dim=1),
        )
        # pylint: disable=W0212
        _, new_stochastic_states = player.rssm._transition(new_recurrent_states, sample_state=False)
        new_stochastic_states = new_stochastic_states.view(1, -1, stoch_state_size)

        return new_recurrent_states, new_stochastic_states

    def _reward_predictions(
        self,
        reward_model,
        recurrent_states: List[Tensor],
        stochastic_states: List[Tensor],
    ) -> List[Dict[str, List[float]]]:
        """
        reward_predictions predict step rewards from the reward model

        Args:
            reward_model (_type_): reward model
            recurrent_states (List[Tensor]): recurrent imagination states
            stochastic_states (List[Tensor]): imagined stochastic states

        Returns:
            Tensor: predicted component step rewards
        """
        latent_states = torch.cat((stochastic_states, recurrent_states), -1)
        decomposed_logits = reward_model(latent_states)
        decomposed_rewards = {k: TwoHotEncodingDistribution(v, dims=1).mean for k, v in decomposed_logits.items()}
        return decomposed_rewards

    def _value_predictions(
        self,
        critic,
        recurrent_states: List[Tensor],
        stochastic_states: List[Tensor],
    ) -> List[Dict[str, List[float]]]:
        """
        values_predictions predict step rewards from the reward model

        Args:
            critic (_type_): critic model
            recurrent_states (List[Tensor]): recurrent imagination states
            stochastic_states (List[Tensor]): imagined stochastic states

        Returns:
            Tensor: predicted component step rewards
        """
        latent_states = torch.cat((stochastic_states, recurrent_states), -1)
        decomposed_logits = critic(latent_states)
        decomposed_values = {k: TwoHotEncodingDistribution(v, dims=1).mean for k, v in decomposed_logits.items()}
        return decomposed_values

    def _estimate_value(
            self,
            player,
            reward_model,
            critic,
            recurrent_states: List[Tensor],
            stochastic_states: List[Tensor],
            action_seq,
            task=None
        ):
        # add step rewards up to horizon
        rewards = dict()
        discount = self.discount
        for t in range(self.horizon):
            rews = self._reward_predictions(reward_model, recurrent_states, stochastic_states)
            for rew_key, rew in rews.items():
                rews[rew_key] = rew * discount
            discount *= discount
            recurrent_states, stochastic_states = self._latent_state_from_prior(player, recurrent_states, stochastic_states, action_seq[t].unsqueeze(0))
            if t == 0:
                rewards = rews
                if "original_rewards" in rewards:
                    del rewards["original_rewards"]
            else:
                for rew_key in rewards:
                    rewards[rew_key] += rews[rew_key]
        # add value bootstrap
        values = self._value_predictions(critic, recurrent_states, stochastic_states)
        for val_key in values:
            if val_key == "original_rewards":
                continue
            rewards[val_key] += values[val_key] * discount
        # scale by task
        if task:
            for rew_key, rew in rewards.items():
                rewards[rew_key] = task[rew_key] * rew
        # sum and return rewards
        sums = torch.zeros_like(list(rewards.values())[0])
        for rew in rewards.values():
            sums += rew
        return sums.squeeze()

    def get_action(
        self,
        player: agent.PlayerDV3,
        obs: Dict[str, Tensor],
        is_training: bool = False,
        mask: Optional[Dict[str, np.ndarray]] = None,
        **kwargs,
    ):
        """
        Conduct one pass of MPPI.

        Args:
            obs (Dict[str, Tensor]): the current observations.
            is_training (bool): whether it is training.
                Default to True.

        Returns:
            The actions the agent has to perform.
        """
        # general vars
        obs_key = "obs"
        if "obs" not in obs and "rgb" in obs:
            obs_key = "rgb"
        num_envs = obs[obs_key].shape[1]
        task = kwargs.get("task", None)
        is_first = True if torch.max(player.recurrent_state) == 0 else False

        # update latent state of player
        embedded_obs = player.encoder(obs)
        player.recurrent_state = player.rssm.recurrent_model(
            torch.cat((player.stochastic_state, player.actions), -1),
            player.recurrent_state,
        )  # 1, 1, 256
        stoch_logits = player.rssm.representation_model(torch.cat((player.recurrent_state, embedded_obs), -1))
        stoch_logits = player.rssm._uniform_mix(stoch_logits)
        player.stochastic_state = compute_stochastic_state(
            stoch_logits, discrete=player.rssm.discrete, sample=is_training, validate_args=player.rssm.distribution_cfg.validate_args
        )
        player.stochastic_state = player.stochastic_state.view(
            *player.stochastic_state.shape[:-2],
            player.stochastic_size * player.discrete_size,
        )

        # bias some MPPI trajectories with learned policy
        if self.num_pi_trajs > 0:
            pi_actions = torch.empty(self.horizon, self.num_pi_trajs * num_envs, np.prod(player.actions_dim), device=player.device)
            new_rec_states = torch.repeat_interleave(player.recurrent_state, self.num_pi_trajs, dim=1)
            new_stoch_states = torch.repeat_interleave(player.stochastic_state, self.num_pi_trajs, dim=1)
            for t in range(self.horizon - 1):
                pi_actions[t] = self._get_actions(player, new_rec_states, new_stoch_states)[0]
                new_rec_states, new_stoch_states = self._latent_state_from_prior(
                    player, new_rec_states, new_stoch_states, pi_actions[t].unsqueeze(0)
                )
            pi_actions[-1] = self._get_actions(player, new_rec_states, new_stoch_states)[0]

        # init mean, std and latent states for MPPI iters
        new_rec_states = torch.repeat_interleave(player.recurrent_state, self.num_trajs, dim=1)
        new_stoch_states = torch.repeat_interleave(player.stochastic_state, self.num_trajs, dim=1)
        mean = torch.zeros(self.horizon, num_envs, np.prod(player.actions_dim), device=player.device)
        std = self.max_std * torch.ones(self.horizon, num_envs, np.prod(player.actions_dim), device=player.device)
        if not is_first:
            mean[:-1] = self.prev_mean[1:]
        actions = torch.empty(self.horizon, self.num_trajs * num_envs, np.prod(player.actions_dim), device=player.device)

        if self.num_pi_trajs > 0:
            for i in range(num_envs):
                action_start_index = i*self.num_trajs
                pi_action_start_index = i*self.num_pi_trajs
                actions[:, action_start_index:action_start_index+self.num_pi_trajs] = pi_actions[:,pi_action_start_index:pi_action_start_index+self.num_pi_trajs]

        # iter MPPI
        for _ in range(self.num_iters):
            # # bias some MPPI trajectories with learned policy
            # if self.num_pi_trajs > 0:
            #     pi_actions = torch.empty(self.horizon, self.num_pi_trajs * num_envs, np.prod(player.actions_dim), device=player.device)
            #     pi_rec_states = torch.repeat_interleave(player.recurrent_state, self.num_pi_trajs, dim=1)
            #     pi_stoch_states = torch.repeat_interleave(player.stochastic_state, self.num_pi_trajs, dim=1)
            #     for t in range(self.horizon - 1):
            #         pi_actions[t] = self._get_actions(player, pi_rec_states, pi_stoch_states)[0]
            #         pi_rec_states, pi_stoch_states = self._latent_state_from_prior(
            #             player, pi_rec_states, pi_stoch_states, pi_actions[t].unsqueeze(0)
            #         )
            #     pi_actions[-1] = self._get_actions(player, pi_rec_states, pi_stoch_states)[0]
            # if self.num_pi_trajs > 0:
            #     for i in range(num_envs):
            #         action_start_index = i*self.num_trajs
            #         pi_action_start_index = i*self.num_pi_trajs
            #         actions[:, action_start_index:action_start_index+self.num_pi_trajs] = pi_actions[:,pi_action_start_index:pi_action_start_index+self.num_pi_trajs]

            # Sample actions from Gaussians
            if self.use_tanh:
                end_index = self.num_trajs + i*self.num_trajs
                start_index = self.num_pi_trajs + i*self.num_trajs
                actions[:, start_index:end_index] = (
                    mean[:,i:i+1,:] + std[:,i:i+1,:] * torch.randn(
                        self.horizon, self.num_trajs-self.num_pi_trajs, np.prod(player.actions_dim), device=player.device
                    )
                ).tanh()
            else:
                for i in range(num_envs):
                    end_index = self.num_trajs + i*self.num_trajs
                    start_index = self.num_pi_trajs + i*self.num_trajs
                    actions[:, start_index:end_index] = (
                        mean[:,i:i+1,:] + std[:,i:i+1,:] * torch.randn(
                            self.horizon, self.num_trajs-self.num_pi_trajs, np.prod(player.actions_dim), device=player.device
                        )
                    ).clamp(-1, 1)
            # evaluate actions
            values = self._estimate_value(player, self.world_model.reward_model, self.critic, new_rec_states, new_stoch_states, actions, task)
            score = torch.zeros((num_envs,self.num_elites), device=player.device)
            for i in range(num_envs):
                end_index = self.num_trajs + i*self.num_trajs
                start_index = i*self.num_trajs
                elite_idxs = torch.topk(values[start_index:end_index], self.num_elites).indices
                elite_values, elite_actions = values[elite_idxs], actions[:, elite_idxs]
                # update mean and std
                max_value = elite_values.max(0)[0]
                score[i] = torch.exp(self.temperature*(elite_values - max_value))
                score[i] /= score[i].sum(0)
                mean[:, i] = torch.sum(score[i].unsqueeze(0).unsqueeze(-1) * elite_actions, dim=1) / (score[i].sum(0) + 1e-9)
                std[:, i] = torch.sqrt(torch.sum(score[i].unsqueeze(0).unsqueeze(-1) * (elite_actions - mean[:,i:i+1]) ** 2, dim=1) / (score[i].sum(0) + 1e-9)).clamp_(self.min_std, self.max_std)

        # select actions
        actions = torch.zeros((num_envs, self.horizon, player.actions_dim[0]), device=player.device)
        for i in range(num_envs):
            score_i = score[i].cpu().numpy()
            # selected_action_dim = np.random.choice(np.arange(score.shape[0]), p=score)
            actions[i] = elite_actions[:, np.random.choice(np.arange(score_i.shape[0]), p=score_i)]
        self.prev_mean = mean

        if self.visualize:
            # # Store visualization data from the best performing imagined trajectories
            # compute predicted states + rewards
            stoch_state_size = player.stochastic_size * player.discrete_size
            imagined_trajectory = torch.empty(
                self.horizon + 1,
                num_envs,
                stoch_state_size + player.recurrent_state_size,
                device=player.device,
            )

            with torch.no_grad():
                # compute imagined rollout to collect actor means (+ std devs)
                stoch_state_size = player.stochastic_size * player.discrete_size

                viz_imagined_prior = player.stochastic_state.detach()
                viz_recurrent_state = player.recurrent_state.detach()

                imagined_trajectory[0] = torch.cat((viz_imagined_prior, viz_recurrent_state), -1)

                # Imagine trajectory in the latent space
                for i in range(0, self.horizon):
                    # Compute Actor's output
                    imagined_latent_state = torch.cat((viz_imagined_prior, viz_recurrent_state), -1)
                    viz_imagined_prior, viz_recurrent_state = self.world_model.rssm.imagination(viz_imagined_prior, viz_recurrent_state, actions[:,i].unsqueeze(dim=0))
                    viz_imagined_prior = viz_imagined_prior.view(1, -1, stoch_state_size)
                    # save predictions
                    imagined_trajectory[i+1] = imagined_latent_state

            reconstructed_obs = self.world_model.observation_model(imagined_trajectory)[obs_key]
            predicted_values_dict = self.critic(imagined_trajectory)
            predicted_rewards_dict = self.world_model.reward_model(imagined_trajectory)

            # if isinstance(predicted_values, dict) and isinstance(predicted_rewards, dict):
            #     # handle DVF
            predicted_values_means = {
                k: TwoHotEncodingDistribution(v.to("cpu"), dims=1).mean for k, v in predicted_values_dict.items()
            }
            # decomposed reward dict distributions
            predicted_rewards_means = {
                k: TwoHotEncodingDistribution(v.to("cpu"), dims=1).mean for k, v in predicted_rewards_dict.items()
            }
            self.visualization_data = {
                "imagined_obs": reconstructed_obs.to("cpu"),
                "imagined_actions": actions.to("cpu").unsqueeze(dim=0),
                "imagined_values": predicted_values_means,
                "imagined_rewards": predicted_rewards_means,
            }

        # player.actions = curr_actions
        # if is_training:
        #     curr_actions = (curr_actions,)
        # return curr_actions

        std = std.permute(1,0,2)
        a, std = actions[:,0], std[:,0]
        if is_training:
            a += std * torch.randn(np.prod(player.actions_dim), device=std.device)
        return [a.clamp_(-1, 1)]


class PiResampleMPPI(BaseActionStrategy):
    """MPPI MPC model-predictive path integral implementation for choosing best action
    """
    def __init__(
        self,
        world_model: _FabricModule,  # pylint: disable=W0613
        critic: _FabricModule,  # pylint: disable=W0613
        num_pi_trajs: int = 24,
        num_trajs: int = 512,
        num_iters: int = 6,
        horizon: int = 3,
        min_std: float = 0.05,
        max_std: float = 2,
        num_elites: int = 64,
        temperature: float = 0.5,
        discount: float = 0.97,
        visualize: bool = False,
        use_tanh: bool = False
    ):
        self.world_model = world_model
        self.critic = critic
        self.prev_mean = None
        self.num_pi_trajs = num_pi_trajs
        self.num_trajs = num_trajs
        self.num_iters = num_iters
        self.horizon = horizon
        self.min_std = min_std
        self.max_std = max_std
        self.num_elites = num_elites
        self.temperature = temperature
        self.discount = discount
        self.visualize = visualize
        self.visualization_data = None
        self.use_tanh = use_tanh

    def get_visualization_data(self):
        """
        get_visualization_data Gets the data for visualizations.
        """
        return self.visualization_data

    def _get_actions(
        self, player: agent.PlayerDV3, recurrent_states: Tensor, stochastic_states: Tensor
    ) -> List[Tensor]:
        """
        get_k_actions gets the top k actions for the given observation.

        Args:
            k (int): number of top actions to get
            player (agent.PlayerDV3): agent's player class
            obs (Dict[str, Tensor]): environment observation

        Returns:
            Tuple[Tensor]: top k actions
        """
        state = torch.cat(
            (
                stochastic_states.view(1, -1, stochastic_states.shape[-1]),
                recurrent_states.view(1, -1, recurrent_states.shape[-1]),
            ),
            -1,
        )
        out: Tensor = player.actor.model(state)
        pre_dist: List[Tensor] = [head(out) for head in player.actor.mlp_heads]
        if player.actor.is_continuous:
            mean, std = torch.chunk(pre_dist[0], 2, -1)
            # mean = mean.view(-1, 1, mean.shape[-1])
            # std = std.view(-1, 1, std.shape[-1])
            if player.actor.distribution == "tanh_normal":
                mean = 5 * torch.tanh(mean / 5)
                std = F.softplus(std + player.actor.init_std) + player.actor.min_std
                actions_dist = Normal(mean, std)
                actions_dist = Independent(
                    TransformedDistribution(
                        actions_dist, TanhTransform(), validate_args=player.actor.distribution_cfg.validate_args
                    ),
                    1,
                    validate_args=player.actor.distribution_cfg.validate_args,
                )
            elif player.actor.distribution == "normal":
                actions_dist = Normal(mean, std, validate_args=player.actor.distribution_cfg.validate_args)
                actions_dist = Independent(actions_dist, 1, validate_args=player.actor.distribution_cfg.validate_args)
            elif player.actor.distribution == "trunc_normal":
                std = 2 * torch.sigmoid((std + player.actor.init_std) / 2) + player.actor.min_std
                dist = TruncatedNormal(
                    torch.tanh(mean), std, -1, 1, validate_args=player.actor.distribution_cfg.validate_args
                )
                actions_dist = Independent(dist, 1, validate_args=player.actor.distribution_cfg.validate_args)
            # do greedy sampling
            samples = actions_dist.sample((1,))  # 100, 1, 2, 2
            actions = samples.view(1, -1, samples.shape[-1])
        else:
            raise NotImplementedError("Cannot use MPPI with discrete action spaces.")
        return actions

    def _latent_state_from_prior(
        self, player: agent.PlayerDV3, recurrent_states: Tensor, stochastic_states: Tensor, actions: Tensor
    ) -> Tuple[Tensor, Tensor]:
        """
        latent_state_from_prior calculates the new latent state using the dynamic model since we no longer
        have an environment observation in imagination.

        Args:
            player (agent.PlayerDV3): agent's player
            recurrent_states (Tensor): previous recurrent states
            stochastic_states (Tensor): previous stochastic states
            actions (Tensor): top k actions from the previous step

        Returns:
            Tuple[List[Tensor], List[Tensor]]: recurrent states, stochastic states
        """
        stoch_state_size = player.stochastic_size * player.discrete_size
        recurrent_state_size = player.recurrent_state_size
        recurrent_states = recurrent_states.reshape(1, -1, recurrent_state_size)
        stochastic_states = stochastic_states.reshape(1, -1, stoch_state_size)
        new_recurrent_states = player.rssm.recurrent_model(
            torch.cat(
                (
                    stochastic_states.repeat_interleave(int(actions.shape[1] / stochastic_states.shape[1]), dim=1),
                    actions,
                ),
                -1,
            ),
            recurrent_states.repeat_interleave(int(actions.shape[1] / recurrent_states.shape[1]), dim=1),
        )
        # pylint: disable=W0212
        _, new_stochastic_states = player.rssm._transition(new_recurrent_states, sample_state=False)
        new_stochastic_states = new_stochastic_states.view(1, -1, stoch_state_size)

        return new_recurrent_states, new_stochastic_states

    def _reward_predictions(
        self,
        reward_model,
        recurrent_states: List[Tensor],
        stochastic_states: List[Tensor],
    ) -> List[Dict[str, List[float]]]:
        """
        reward_predictions predict step rewards from the reward model

        Args:
            reward_model (_type_): reward model
            recurrent_states (List[Tensor]): recurrent imagination states
            stochastic_states (List[Tensor]): imagined stochastic states

        Returns:
            Tensor: predicted component step rewards
        """
        latent_states = torch.cat((stochastic_states, recurrent_states), -1)
        decomposed_logits = reward_model(latent_states)
        decomposed_rewards = {k: TwoHotEncodingDistribution(v, dims=1).mean for k, v in decomposed_logits.items()}
        return decomposed_rewards

    def _value_predictions(
        self,
        critic,
        recurrent_states: List[Tensor],
        stochastic_states: List[Tensor],
    ) -> List[Dict[str, List[float]]]:
        """
        values_predictions predict step rewards from the reward model

        Args:
            critic (_type_): critic model
            recurrent_states (List[Tensor]): recurrent imagination states
            stochastic_states (List[Tensor]): imagined stochastic states

        Returns:
            Tensor: predicted component step rewards
        """
        latent_states = torch.cat((stochastic_states, recurrent_states), -1)
        decomposed_logits = critic(latent_states)
        decomposed_values = {k: TwoHotEncodingDistribution(v, dims=1).mean for k, v in decomposed_logits.items()}
        return decomposed_values

    def _estimate_value(
            self,
            player,
            reward_model,
            critic,
            recurrent_states: List[Tensor],
            stochastic_states: List[Tensor],
            action_seq,
            task=None
        ):
        # add step rewards up to horizon
        rewards = dict()
        discount = self.discount
        for t in range(self.horizon):
            rews = self._reward_predictions(reward_model, recurrent_states, stochastic_states)
            for rew_key, rew in rews.items():
                rews[rew_key] = rew * discount
            discount *= discount
            recurrent_states, stochastic_states = self._latent_state_from_prior(player, recurrent_states, stochastic_states, action_seq[t].unsqueeze(0))
            if t == 0:
                rewards = rews
                if "original_rewards" in rewards:
                    del rewards["original_rewards"]
            else:
                for rew_key in rewards:
                    rewards[rew_key] += rews[rew_key]
        # add value bootstrap
        values = self._value_predictions(critic, recurrent_states, stochastic_states)
        for val_key in values:
            if val_key == "original_rewards":
                continue
            rewards[val_key] += values[val_key] * discount
        # scale by task
        if task:
            for rew_key, rew in rewards.items():
                rewards[rew_key] = task[rew_key] * rew
        # sum and return rewards
        sums = torch.zeros_like(list(rewards.values())[0])
        for rew in rewards.values():
            sums += rew
        return sums.squeeze()

    def get_action(
        self,
        player: agent.PlayerDV3,
        obs: Dict[str, Tensor],
        is_training: bool = False,
        mask: Optional[Dict[str, np.ndarray]] = None,
        **kwargs,
    ):
        """
        Conduct one pass of MPPI.

        Args:
            obs (Dict[str, Tensor]): the current observations.
            is_training (bool): whether it is training.
                Default to True.

        Returns:
            The actions the agent has to perform.
        """
        # general vars
        obs_key = "obs"
        if "obs" not in obs and "rgb" in obs:
            obs_key = "rgb"
        num_envs = obs[obs_key].shape[1]
        task = kwargs.get("task", None)
        is_first = True if torch.max(player.recurrent_state) == 0 else False

        # update latent state of player
        embedded_obs = player.encoder(obs)
        player.recurrent_state = player.rssm.recurrent_model(
            torch.cat((player.stochastic_state, player.actions), -1),
            player.recurrent_state,
        )  # 1, 1, 256
        stoch_logits = player.rssm.representation_model(torch.cat((player.recurrent_state, embedded_obs), -1))
        stoch_logits = player.rssm._uniform_mix(stoch_logits)
        player.stochastic_state = compute_stochastic_state(
            stoch_logits, discrete=player.rssm.discrete, sample=is_training, validate_args=player.rssm.distribution_cfg.validate_args
        )
        player.stochastic_state = player.stochastic_state.view(
            *player.stochastic_state.shape[:-2],
            player.stochastic_size * player.discrete_size,
        )

        # # bias some MPPI trajectories with learned policy
        # if self.num_pi_trajs > 0:
        #     pi_actions = torch.empty(self.horizon, self.num_pi_trajs * num_envs, np.prod(player.actions_dim), device=player.device)
        #     new_rec_states = torch.repeat_interleave(player.recurrent_state, self.num_pi_trajs, dim=1)
        #     new_stoch_states = torch.repeat_interleave(player.stochastic_state, self.num_pi_trajs, dim=1)
        #     for t in range(self.horizon - 1):
        #         pi_actions[t] = self._get_actions(player, new_rec_states, new_stoch_states)[0]
        #         new_rec_states, new_stoch_states = self._latent_state_from_prior(
        #             player, new_rec_states, new_stoch_states, pi_actions[t].unsqueeze(0)
        #         )
        #     pi_actions[-1] = self._get_actions(player, new_rec_states, new_stoch_states)[0]

        # init mean, std and latent states for MPPI iters
        new_rec_states = torch.repeat_interleave(player.recurrent_state, self.num_trajs, dim=1)
        new_stoch_states = torch.repeat_interleave(player.stochastic_state, self.num_trajs, dim=1)
        mean = torch.zeros(self.horizon, num_envs, np.prod(player.actions_dim), device=player.device)
        std = self.max_std * torch.ones(self.horizon, num_envs, np.prod(player.actions_dim), device=player.device)
        if not is_first:
            mean[:-1] = self.prev_mean[1:]
        actions = torch.empty(self.horizon, self.num_trajs * num_envs, np.prod(player.actions_dim), device=player.device)

        # if self.num_pi_trajs > 0:
        #     for i in range(num_envs):
        #         action_start_index = i*self.num_trajs
        #         pi_action_start_index = i*self.num_pi_trajs
        #         actions[:, action_start_index:action_start_index+self.num_pi_trajs] = pi_actions[:,pi_action_start_index:pi_action_start_index+self.num_pi_trajs]

        # iter MPPI
        for _ in range(self.num_iters):
            # bias some MPPI trajectories with learned policy
            if self.num_pi_trajs > 0:
                pi_actions = torch.empty(self.horizon, self.num_pi_trajs * num_envs, np.prod(player.actions_dim), device=player.device)
                pi_rec_states = torch.repeat_interleave(player.recurrent_state, self.num_pi_trajs, dim=1)
                pi_stoch_states = torch.repeat_interleave(player.stochastic_state, self.num_pi_trajs, dim=1)
                for t in range(self.horizon - 1):
                    pi_actions[t] = self._get_actions(player, pi_rec_states, pi_stoch_states)[0]
                    pi_rec_states, pi_stoch_states = self._latent_state_from_prior(
                        player, pi_rec_states, pi_stoch_states, pi_actions[t].unsqueeze(0)
                    )
                pi_actions[-1] = self._get_actions(player, pi_rec_states, pi_stoch_states)[0]
            if self.num_pi_trajs > 0:
                for i in range(num_envs):
                    action_start_index = i*self.num_trajs
                    pi_action_start_index = i*self.num_pi_trajs
                    actions[:, action_start_index:action_start_index+self.num_pi_trajs] = pi_actions[:,pi_action_start_index:pi_action_start_index+self.num_pi_trajs]

            # Sample actions from Gaussians
            if self.use_tanh:
                end_index = self.num_trajs + i*self.num_trajs
                start_index = self.num_pi_trajs + i*self.num_trajs
                actions[:, start_index:end_index] = (
                    mean[:,i:i+1,:] + std[:,i:i+1,:] * torch.randn(
                        self.horizon, self.num_trajs-self.num_pi_trajs, np.prod(player.actions_dim), device=player.device
                    )
                ).tanh()
            else:
                for i in range(num_envs):
                    end_index = self.num_trajs + i*self.num_trajs
                    start_index = self.num_pi_trajs + i*self.num_trajs
                    actions[:, start_index:end_index] = (
                        mean[:,i:i+1,:] + std[:,i:i+1,:] * torch.randn(
                            self.horizon, self.num_trajs-self.num_pi_trajs, np.prod(player.actions_dim), device=player.device
                        )
                    ).clamp(-1, 1)
            # evaluate actions
            values = self._estimate_value(player, self.world_model.reward_model, self.critic, new_rec_states, new_stoch_states, actions, task)
            score = torch.zeros((num_envs,self.num_elites), device=player.device)
            for i in range(num_envs):
                end_index = self.num_trajs + i*self.num_trajs
                start_index = i*self.num_trajs
                elite_idxs = torch.topk(values[start_index:end_index], self.num_elites).indices
                elite_values, elite_actions = values[elite_idxs], actions[:, elite_idxs]
                # update mean and std
                max_value = elite_values.max(0)[0]
                score[i] = torch.exp(self.temperature*(elite_values - max_value))
                score[i] /= score[i].sum(0)
                mean[:, i] = torch.sum(score[i].unsqueeze(0).unsqueeze(-1) * elite_actions, dim=1) / (score[i].sum(0) + 1e-9)
                std[:, i] = torch.sqrt(torch.sum(score[i].unsqueeze(0).unsqueeze(-1) * (elite_actions - mean[:,i:i+1]) ** 2, dim=1) / (score[i].sum(0) + 1e-9)).clamp_(self.min_std, self.max_std)

        # select actions
        actions = torch.zeros((num_envs, self.horizon, player.actions_dim[0]), device=player.device)
        for i in range(num_envs):
            score_i = score[i].cpu().numpy()
            # selected_action_dim = np.random.choice(np.arange(score.shape[0]), p=score)
            actions[i] = elite_actions[:, np.random.choice(np.arange(score_i.shape[0]), p=score_i)]
        self.prev_mean = mean

        if self.visualize:
            # # Store visualization data from the best performing imagined trajectories
            # compute predicted states + rewards
            stoch_state_size = player.stochastic_size * player.discrete_size
            imagined_trajectory = torch.empty(
                self.horizon + 1,
                num_envs,
                stoch_state_size + player.recurrent_state_size,
                device=player.device,
            )

            with torch.no_grad():
                # compute imagined rollout to collect actor means (+ std devs)
                stoch_state_size = player.stochastic_size * player.discrete_size

                viz_imagined_prior = player.stochastic_state.detach()
                viz_recurrent_state = player.recurrent_state.detach()

                imagined_trajectory[0] = torch.cat((viz_imagined_prior, viz_recurrent_state), -1)

                # Imagine trajectory in the latent space
                for i in range(0, self.horizon):
                    # Compute Actor's output
                    imagined_latent_state = torch.cat((viz_imagined_prior, viz_recurrent_state), -1)
                    viz_imagined_prior, viz_recurrent_state = self.world_model.rssm.imagination(viz_imagined_prior, viz_recurrent_state, actions[:,i].unsqueeze(dim=0))
                    viz_imagined_prior = viz_imagined_prior.view(1, -1, stoch_state_size)
                    # save predictions
                    imagined_trajectory[i+1] = imagined_latent_state

            reconstructed_obs = self.world_model.observation_model(imagined_trajectory)[obs_key]
            predicted_values_dict = self.critic(imagined_trajectory)
            predicted_rewards_dict = self.world_model.reward_model(imagined_trajectory)

            # if isinstance(predicted_values, dict) and isinstance(predicted_rewards, dict):
            #     # handle DVF
            predicted_values_means = {
                k: TwoHotEncodingDistribution(v.to("cpu"), dims=1).mean for k, v in predicted_values_dict.items()
            }
            # decomposed reward dict distributions
            predicted_rewards_means = {
                k: TwoHotEncodingDistribution(v.to("cpu"), dims=1).mean for k, v in predicted_rewards_dict.items()
            }
            self.visualization_data = {
                "imagined_obs": reconstructed_obs.to("cpu"),
                "imagined_actions": actions.to("cpu").unsqueeze(dim=0),
                "imagined_values": predicted_values_means,
                "imagined_rewards": predicted_rewards_means,
            }

        # player.actions = curr_actions
        # if is_training:
        #     curr_actions = (curr_actions,)
        # return curr_actions

        std = std.permute(1,0,2)
        a, std = actions[:,0], std[:,0]
        if is_training:
            a += std * torch.randn(np.prod(player.actions_dim), device=std.device)
        return [a.clamp_(-1, 1)]
