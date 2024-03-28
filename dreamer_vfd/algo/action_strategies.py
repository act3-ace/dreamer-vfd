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

from torch.distributions import (
    Normal,
    Independent,
    TransformedDistribution,
    TanhTransform,
    Distribution,
    Bernoulli,
)
from multiprocessing import Pool
from sheeprl.utils.distribution import (
    MSEDistribution,
    OneHotCategoricalValidateArgs,
    OneHotCategoricalStraightThroughValidateArgs,
    SymlogDistribution,
    TwoHotEncodingDistribution,
    TruncatedNormal,
)
from lightning.fabric.wrappers import _FabricModule
import math
from operator import add
import copy
import torch.nn.functional as F
from dreamer_vfd.utils.distribution import (
    OneHotCategoricalStraightThroughValidateArgsTreeSearch,
)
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
        pre_dists: List[Tensor] = [
            head(out) for head in player.actor.mlp_heads
        ]  # list of 1, 1, 4 tensors
        if player.actor.is_continuous:
            actions = []
            means, stds = torch.chunk(pre_dists[0], 2, -1)
            for mean, std in zip(means, stds):
                mean = mean[None, ...]
                std = std[None, ...]
                if player.actor.distribution == "tanh_normal":
                    mean = 5 * torch.tanh(mean / 5)
                    std = (
                        F.softplus(std + player.actor.init_std) + player.actor.min_std
                    )  # pylint: disable=E1102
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
                    std = (
                        2 * torch.sigmoid((std + player.actor.init_std) / 2)
                        + player.actor.min_std
                    )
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
                topk_values, topk_indices = log_prob.topk(
                    k, dim=0
                )  # Perform topk along the samples dimension

                selected_samples = torch.zeros(
                    k, 1, samples.shape[2], samples.shape[3]
                )  # Pre-allocate tensor with the target shape [k, batch_size, num_environments, action_space]

                for env_index in range(
                    log_prob.size(2)
                ):  # Iterate over each environment
                    # Extract indices for the current environment
                    env_indices = topk_indices[
                        :, :, env_index
                    ].squeeze()  # Remove batch dimension, not needed here
                    selected_samples[:, :, env_index, :] = samples[
                        env_indices, :, env_index, :
                    ]

                # Sort samples by environment
                sorted_samples = (
                    selected_samples.permute(2, 0, 1, 3)
                    .reshape(1, -1, selected_samples.shape[3])
                    .to(player.device)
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
        obs_key = 'obs'
        if 'obs' not in obs and 'rgb' in obs:
            obs_key = 'rgb'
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
        _, player.stochastic_state = player.rssm._representation(
            player.recurrent_state, embedded_obs
        )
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
            is_first = torch.Tensor([0.0]).to(
                player.device
            )  # TODO: fix: defaulting to 'not' first step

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
                _, imagined_stochastic_state = player.rssm._transition(
                    imagined_recurrent_state
                )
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
                imagined_trajectories[i] = torch.cat(
                    (imagined_stochastic_state, imagined_recurrent_state), -1
                )

            # Predict values and rewards
            predicted_values = self.critic(imagined_trajectories)
            predicted_rewards = self.world_model.reward_model(imagined_trajectories)

            if isinstance(predicted_values, dict) and isinstance(
                predicted_rewards, dict
            ):
                # handle DVF
                predicted_values_sample = {
                    k: TwoHotEncodingDistribution(v, dims=1).mean
                    for k, v in predicted_values.items()
                }
                # decomposed reward dict distributions
                predicted_rewards_sample = {
                    k: TwoHotEncodingDistribution(v, dims=1).mean
                    for k, v in predicted_rewards.items()
                }

                # Collect predicted rewards, action, and visualization data
                # TODO: take final state's rewards instead of sum?
                sum_predicted_rewards = [0.0] * total_trajectories
                for component, tensor in predicted_rewards_sample.items():
                    step_rewards = [
                        tensor[:, trajectory_index : trajectory_index + 1, :]
                        .sum()
                        .item()
                        for trajectory_index in range(0, total_trajectories)
                    ]
                    sum_predicted_rewards = list(
                        map(add, sum_predicted_rewards, step_rewards)
                    )

                for tensor in predicted_values_sample.values():
                    tensor.to("cpu")

                for tensor in predicted_rewards_sample.values():
                    tensor.to("cpu")
            else:
                # handle scalar value function
                predicted_values_sample = TwoHotEncodingDistribution(
                    predicted_values, dims=1
                ).mean
                predicted_rewards_sample = TwoHotEncodingDistribution(
                    predicted_rewards, dims=1
                ).mean
                # Collect predicted rewards, action, and visualization data
                sum_predicted_rewards = [
                    predicted_rewards_sample[
                        :, trajectory_index : trajectory_index + 1, :
                    ]
                    .sum()
                    .item()
                    for trajectory_index in range(0, total_trajectories)
                ]
                predicted_values_sample.to("cpu")
                predicted_rewards_sample.to("cpu")

            # Pass imagined latent trajetory to observation model to decode into obs
            imagined_obs = self.world_model.observation_model(imagined_trajectories)[
                obs_key
            ]

            imagination_data = {
                "imagined_obs": imagined_obs.to("cpu"),
                "imagined_actions": imagined_actions.to("cpu"),
                "imagined_values": predicted_values_sample,
                "imagined_rewards": predicted_rewards_sample,
            }

        # parse best trajectories for each environment
        for env_index in range(0, num_envs):
            env_start_index = env_index * self.num_trajectories
            env_end_index = (
                (env_index * self.num_trajectories) + self.num_trajectories - 1
            )
            best_trajectory_index = env_start_index + sum_predicted_rewards[
                env_start_index:env_end_index
            ].index(max(sum_predicted_rewards[env_start_index:env_end_index]))
            best_actions[0][env_index] = first_actions[
                :, best_trajectory_index : best_trajectory_index + 1, :
            ]
            # TODO: debug scalar logic
            best_visualization_data[env_index] = {
                key: tensor[:, best_trajectory_index : best_trajectory_index + 1, :]
                if not isinstance(tensor, dict)
                else {
                    component: subtensor[
                        :, best_trajectory_index : best_trajectory_index + 1, :
                    ]
                    for component, subtensor in tensor.items()
                }
                for key, tensor in imagination_data.items()
            }

        # Store visualization data from the best performing imagined trajectories
        self.visualization_data = best_visualization_data

        player.actions = best_actions
        if is_training:
            best_actions = tuple(best_actions)
            # player.actions = best_actions # TODO: should player.actions be in tuple form?
        return best_actions
