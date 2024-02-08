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
from typing import Dict, Optional, List, Tuple

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F
from torch.distributions import Normal, Independent, TransformedDistribution, TanhTransform, Distribution, Bernoulli

from sheeprl.utils.distribution import (
    OneHotCategoricalValidateArgs,
    TwoHotEncodingDistribution,
    TruncatedNormal,
)
from sheeprl.algos.dreamer_v2.utils import compute_stochastic_state
from lightning.fabric.wrappers import _FabricModule

import dreamer_vfd.algo.agent as agent
from dreamer_vfd.utils.distribution import OneHotCategoricalStraightThroughValidateArgsTreeSearch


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
        is_training: bool = False,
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
        # pylint: disable=W0212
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
        self.tree = None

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
            is_first = torch.Tensor([0.0]).to(player.device)  # TODO: fix: defaulting to 'not' first step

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
            recurrent_state = recurrent_state.detach().reshape(1, -1, self.recurrent_state_size)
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
            action = torch.cat(player.actor(imagined_latent_state.detach())[0], dim=-1)  # TODO: action should explore
            imagined_actions[0] = action

            # Imagine trajectory in the latent space
            for i in range(1, self.imagination_horizon + 1):
                imagined_prior, recurrent_state = player.rssm.imagination(imagined_prior, recurrent_state, action)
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
                k: TwoHotEncodingDistribution(v, dims=1).mean for k, v in decomposed_predicted_values_dict.items()
            }
            decomposed_predicted_rewards_dict = self.world_model.reward_model(imagined_trajectories)
            # decomposed reward dict distributions
            decomposed_predicted_rewards = {
                k: TwoHotEncodingDistribution(v, dims=1).mean for k, v in decomposed_predicted_rewards_dict.items()
            }

            # Collect predicted rewards, action, and visualization data
            # TODO: take final state's rewards instead of sum?
            predicted_rewards = [0.0] * num_envs
            for _, tensor in decomposed_predicted_rewards.items():
                step_rewards = [
                    tensor[:, env_index : env_index + 1, :].sum().item() for env_index in range(0, num_envs)
                ]
                predicted_rewards = list(map(add, predicted_rewards, step_rewards))

            for tensor in decomposed_predicted_values.values():
                tensor.to("cpu")

            for tensor in decomposed_predicted_rewards.values():
                tensor.to("cpu")

            # Pass imagined latent trajetory to observation model to decode into obs
            imagined_obs = self.world_model.observation_model(imagined_trajectories)["obs"]

            imagination_data = {
                "imagined_obs": imagined_obs.to("cpu"),
                "imagined_actions": imagined_actions.to("cpu"),
                "imagined_values": decomposed_predicted_values,
                "imagined_rewards": decomposed_predicted_rewards,
            }
            # TODO: extend to non VFD dreamer

            return first_action, predicted_rewards, imagination_data

    def get_action_2(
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
        # TODO: concatenate actions and latent_states -> run imagination in parallel
        assert "is_continuous" in kwargs, "Required kwarg `is_continuous` not provided"
        planning_horizon = kwargs.get("planning_horizon", 16)
        max_children = kwargs.get("max_children", 4)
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
        self.tree = ImaginedTree(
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
        player.recurrent_state = self.tree.root.recurrent_state
        player.stochastic_state = self.tree.root.stochastic_state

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
                values = critic(latent_state)
                scalar_value = sum([v for k, v in values.items() if k != "original_rewards"])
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
                values = critic(latent_state)
                return {k: v + values[k] for k, v in self.reward_components}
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
        for i, (rs, ss, act, cont) in enumerate(zip(rec_state, stoch_state, action, continues)):
            self._child_nodes.append(
                ImaginedNode(
                    self,
                    rs[None, ...],
                    ss[None, ...],
                    act[None, ...],
                    {k: v[i] for k, v in reward_components.items()},
                    bool(cont.item()),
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
                values = critic(latent_state)
                return {k: v + (values[k] * task[k]) for k, v in weighted_components}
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
                values = critic(latent_state)
                return self.weighted_scalar_reward(task) + sum(
                    [v * task[k] for k, v in values.items() if k != "original_rewards"]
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
        rec_states = torch.stack([node.recurrent_state for node in curr_nodes]).squeeze(1)
        stoch_states = torch.stack([node.stochastic_state for node in curr_nodes]).squeeze(1)
        actions = self._get_top_k_actions(self.max_children, self.player, rec_states, stoch_states)
        actions = actions.chunk(len(curr_nodes))
        # get the new latent states after taking top k actions, to get k recurrent states
        new_rec_states, new_stoch_states = self._latent_state_from_prior(self.player, rec_states, stoch_states, actions)
        # get the predicted rewards for the child nodes
        predicted_rewards = self._reward_predictions(self.reward_model, new_rec_states, new_stoch_states)
        continues = self._continue_predictions(self.continue_model, new_rec_states, new_stoch_states)
        new_nodes = []
        for curr_node, new_rec_state, new_stoch_state, action, pred_rewards, conts in zip(
            curr_nodes, new_rec_states, new_stoch_states, actions, predicted_rewards, continues
        ):
            # create nodes for reach current node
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
        latent_state_from_prior calcualtes the new latent state using the dynamic model since we no longer
        have an environment observation in imagination.

        Args:
            player (agent.PlayerDV3): agent's player
            recurrent_states (Tensor): previous recurrent states
            stochastic_states (Tensor): previous stochastic states
            actions (Tensor): top k actions from the previous step

        Returns:
            Tuple[List[Tensor], List[Tensor]]: recurrent states, stochastic states
        """
        new_recurrent_states = []
        new_stochastic_states = []
        # I guess we can't batch this?? Bc of GRULayerNorm one
        for rec_state, stoch_state, action in zip(recurrent_states, stochastic_states, actions):
            rec_state = rec_state[None, ...]
            stoch_state = stoch_state[None, ...]
            sub_rec_states = []
            sub_stoch_states = []
            for act in action:
                # set the recurrent state
                new_recurrent_state = player.rssm.recurrent_model(
                    torch.cat((stoch_state, act[None, ...]), -1),
                    rec_state,
                )
                # pylint: disable=W0212
                # _, new_stochastic_state = player.rssm._transition(new_recurrent_state)
                # new_stochastic_state = new_stochastic_state.view(
                #     *new_stochastic_state.shape[:-2],
                #     player.stochastic_size * player.discrete_size,
                # )
                stoch_logits, _ = player.rssm._transition(rec_state)
                new_stoch_state = compute_stochastic_state(
                    stoch_logits,
                    discrete=player.rssm.discrete,
                    sample=False,
                    validate_args=player.rssm.distribution_cfg.validate_args,
                )
                new_stoch_state = new_stoch_state.view(*new_stoch_state.shape[:-2], -1)
                sub_rec_states.append(new_recurrent_state)
                sub_stoch_states.append(new_stoch_state)
            new_recurrent_states.append(sub_rec_states)
            new_stochastic_states.append(sub_stoch_states)
        return [torch.stack(nrs).squeeze(1) for nrs in new_recurrent_states], [
            torch.stack(nss).squeeze(1) for nss in new_stochastic_states
        ]

    def _continue_predictions(self, continue_model, recurrent_states: Tensor, stochastic_states: Tensor) -> Tensor:
        stoch_states = torch.cat(stochastic_states, 0)
        rec_states = torch.cat(recurrent_states, 0)
        latent_states = torch.cat((stoch_states, rec_states), -1)
        cont_dist = Independent(Bernoulli(logits=continue_model(latent_states)), 1)
        continues = cont_dist.sample()
        return torch.chunk(continues, len(recurrent_states))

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
        # stoch_states = torch.cat(stochastic_states, 0)
        # rec_states = torch.cat(recurrent_states, 0)
        # latent_states = torch.cat((stoch_states, rec_states), -1)
        # decomposed_logits = reward_model(latent_states)
        rewards = []
        for stoch_states, rec_states in zip(stochastic_states, recurrent_states):
            latent_states = torch.cat((stoch_states, rec_states), -1)
            decomposed_logits = reward_model(latent_states)
            rewards.append(
                {
                    k: [TwoHotEncodingDistribution(v_logits, dims=1).mean.item() for v_logits in v]
                    for k, v in decomposed_logits.items()
                }
            )
        return rewards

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
                            actions_dist, TanhTransform(), validate_args=player.distribution_cfg.validate_args
                        ),
                        1,
                        validate_args=player.actor.distribution_cfg.validate_args,
                    )
                elif player.actor.distribution == "normal":
                    actions_dist = Normal(mean, std, validate_args=player.actor.distribution_cfg.validate_args)
                    actions_dist = Independent(
                        actions_dist, 1, validate_args=player.actor.distribution_cfg.validate_args
                    )
                elif player.actor.distribution == "trunc_normal":
                    std = 2 * torch.sigmoid((std + player.actor.init_std) / 2) + player.actor.min_std
                    dist = TruncatedNormal(
                        torch.tanh(mean), std, -1, 1, validate_args=player.actor.distribution_cfg.validate_args
                    )
                    actions_dist = Independent(dist, 1, validate_args=player.actor.distribution_cfg.validate_args)
                # do greedy sampling
                samples = actions_dist.sample((100,))
                log_prob = actions_dist.log_prob(samples)
                actions.append(samples[log_prob.topk(k, dim=0).indices].view(k, 1, -1))
            actions = torch.cat(actions, 0) if len(actions) > 1 else actions[0]
        else:
            actions: List[List[Tensor]] = []
            for sub_pre_dist in pre_dists:
                actions_dist: List[Distribution] = []
                sub_actions: List[Tensor] = []
                for logits in sub_pre_dist:
                    actions_dist.append(
                        OneHotCategoricalStraightThroughValidateArgsTreeSearch(
                            logits=player.actor._uniform_mix(logits[None, ...]),
                            validate_args=player.actor.distribution_cfg.validate_args,
                        )
                    )
                    # do greedy sampling
                    sub_actions.append(actions_dist[-1].mode_top_k(k))
                actions.append(torch.cat(sub_actions, 0))
            actions = torch.cat(actions, -1) if len(actions) > 1 else actions[0]
        return actions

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

    def best_trajectory(self, task: Dict[str, float] = None) -> List[Tensor]:
        """
        best_trajectory Finds the best trajectory of the tree and returns the actions
        as a list.

        Args:
            task (Dict[str, float], optional): task weighting. Defaults to None.

        Returns:
            List[Tensor]: actions of the trajectory in order
        """
        task = self.task if task is None else task
        if self.root.best_child is None:
            # calling this automatically finds best children for all nodes
            _ = self.root.best_action(self.critic, task)
        actions = []
        curr_node = self.root
        while not curr_node.is_leaf:
            actions.append(curr_node.best_child.action)
            curr_node = curr_node.best_child
        return actions
