import abc
import copy
import os
import warnings
from functools import partial
from typing import Any, Dict, Sequence
import gymnasium as gym
import hydra
import numpy as np
import torch
import torch.nn.functional as F
from lightning.fabric import Fabric
from lightning.fabric.wrappers import _FabricModule
from tensordict import TensorDict
from tensordict.tensordict import TensorDictBase
from torch import Tensor
from torch.distributions import Bernoulli, Distribution, Independent
from torch.optim import Optimizer
from torch.utils.data import BatchSampler
from torchmetrics import SumMetric
from sheeprl.algos.dreamer_v3.agent import PlayerDV3, WorldModel, build_models
from sheeprl.algos.dreamer_v3.loss import reconstruction_loss
from sheeprl.algos.dreamer_v3.utils import Moments, compute_lambda_values, test
from sheeprl.data.buffers import AsyncReplayBuffer
from sheeprl.envs.wrappers import RestartOnException
from sheeprl.utils.distribution import (
    MSEDistribution,
    OneHotCategoricalValidateArgs,
    SymlogDistribution,
    TwoHotEncodingDistribution,
)
from sheeprl.utils.env import make_env
from sheeprl.utils.logger import create_tensorboard_logger, get_log_dir
from sheeprl.utils.metric import MetricAggregator
from sheeprl.utils.registry import register_algorithm
from sheeprl.utils.timer import timer
from sheeprl.utils.utils import polynomial_decay

from tensordict import TensorDict
from dreamer_vfd.algo.loss import reconstruction_loss
from torch.distributions.utils import logits_to_probs
from dreamer_vfd.algo.utils import Moments
from sheeprl.algos.dreamer_v3.loss import reconstruction_loss as v3_reconstruction_loss


class Metric(abc.ABC):
    """
    Class to define basic template for Metrtic class.

    Args:
        name (str): The name of the metric for storage
    """

    def __init__(self, name, **kwargs):
        self.name = name

    @abc.abstractmethod
    def process(self, fabric, cfg, models, player, env, obs, actions, reward, done, info, **kwargs):
        """
        Method responsible for the collection and processing of evaluation episode data.

        Args:
            player (_type_): _description_
            env (_type_): _description_
            obs (_type_): _description_
            actions (_type_): _description_
            done (function): _description_
        """

    @abc.abstractmethod
    def get_results(self):
        """
        Method responsible for returning the desired metric data.

        Returns:
            data (float | str | dict): the calculated metric for the evaluation episode.
        """


class ScalarReward(Metric):
    """
    Class responsible for the calculation of cumulative scalar reward of an evaluation episode.

    Args:
        name (str): The name of the metric for storage
    """
    def __init__(self, name, **kwargs):
        super().__init__(name, **kwargs)
        self.reward = 0.0

    def process(self, fabric, cfg, models, player, env, obs, actions, reward, done, info, **kwargs):
        """
        Method responsible for the collection and processing of evaluation episode data.

        Args:
            player (_type_): _description_
            env (_type_): _description_
            obs (_type_): _description_
            actions (_type_): _description_
            done (function): _description_
        """
        if isinstance(reward, dict):
            if 'original_reward' in reward:
                self.reward += reward['original_reward']
            else:
                self.reward += sum(reward.values()) # TODO: degub for VFD
        else:
            self.reward += reward

    def get_results(self):
        return self.reward


class LunarLanderSuccessReward(Metric):
    """
    Class responsible for the calculation of a successful landing in the Lunar Lander environment.

    Args:
        name (str): The name of the metric for storage
    """
    def __init__(self, name, **kwargs):
        super().__init__(name, **kwargs)
        self.is_success = False

    def process(self, fabric, cfg, models, player, env, obs, actions, reward, done, info, **kwargs):
        """
        Method responsible for the collection and processing of evaluation episode data.

        Args:
            player (_type_): _description_
            env (_type_): _description_
            obs (_type_): _description_
            actions (_type_): _description_
            done (function): _description_
        """
        if done:
            if isinstance(reward, dict):
                if 'original_reward' in reward:
                    reward = reward['original_reward']
                else:
                    reward = sum(reward.values()) # TODO: degub for VFD

            self.is_success = reward == 100

    def get_results(self):
        return self.is_success

class Losses(Metric):
    """
    Class responsible for calculation of reward model loss for an evaluation episode.

    Args:
        name (str): The name of the metric for storage
    """
    def __init__(self, name, **kwargs):
        super().__init__(name, **kwargs)

        self.losses_dict = {}
        self.data = {
            "obs": None,
            "actions": None,
            "rewards": None,
            "dones" : None,
            "is_first": None
        }
        self.reward_components = kwargs["reward_components"] if "reward_components" in kwargs else []
        for reward_component in self.reward_components:
            self.data[reward_component] = None

    def process(self, fabric, cfg, models, player, env, obs, actions, reward, done, info, **kwargs):
        """
        Method responsible for the collection and processing of evaluation episode data.

        Args:
            player (_type_): _description_
            env (_type_): _description_
            obs (_type_): _description_
            actions (_type_): _description_
            done (function): _description_
        """
        # collect trajectory
        # shape: [1, sequence_length, batch_size, value]
        obs = obs['obs'].unsqueeze(0)
        device = obs.device
        actions = torch.Tensor([actions]).to(device)  # TODO: convert to ndarray for performance
        rewards = torch.Tensor([[[[reward]]]]).to(device)
        is_first = torch.Tensor([[[[0.0]]]]).to(device)
        dones = torch.Tensor([[[[done]]]]).to(device)

        if self.data['obs'] is None:
            # first step, assign tensors
            is_first = torch.Tensor([[[[1.0]]]]).to(device)
            self.data['obs'] = obs
            self.data['actions'] = actions
            self.data['rewards'] = rewards
            self.data['is_first'] = is_first
            self.data['dones'] = dones

            for reward_component in self.reward_components:
                assert reward_component in info, f"{reward_component} is not in info dict returned from env.step()"
                reward_value = info[reward_component]
                self.data[reward_component] = torch.Tensor([[[[reward_value]]]]).to(device)
        else:
            # concatenate tensors to build trajectory
            trajectory_dim = 1  # the 'sequence length' dimension
            self.data['obs'] = torch.cat((self.data['obs'], obs), dim=trajectory_dim)
            self.data['actions'] = torch.cat((self.data['actions'], actions), dim=trajectory_dim)
            self.data['rewards'] = torch.cat((self.data['rewards'], rewards), dim=trajectory_dim)
            self.data['is_first'] = torch.cat((self.data['is_first'], is_first), dim=trajectory_dim)
            self.data['dones'] = torch.cat((self.data['dones'], dones), dim=trajectory_dim)

            for reward_component in self.reward_components:
                assert reward_component in info, f"{reward_component} is not in info dict returned from env.step()"
                reward_value = info[reward_component]
                self.data[reward_component] = torch.cat((self.data[reward_component], torch.Tensor([[[[reward_value]]]]).to(device)), dim=trajectory_dim)

        # calculate losses for the episode
        if done:
            action_space = env.action_space
            # observation_space = envs.single_observation_space
            is_continuous = isinstance(action_space, gym.spaces.Box)
            is_multidiscrete = isinstance(action_space, gym.spaces.MultiDiscrete)
            actions_dim = (
                action_space.shape if is_continuous else (action_space.nvec.tolist() if is_multidiscrete else [action_space.n])
            )
            self._post_process(cfg, fabric, models, is_continuous, actions_dim)

    def get_results(self):
        return self.losses_dict

    def _post_process(self, cfg, fabric, models, is_continuous, actions_dim):
        """
        Use the collected evaluation episode trajectory to calculate the loss.

        _extended_summary_
        """
        # TODO: BETTER WAY TO AVOID DUPLICATE CODE?
        data = TensorDict(self.data, batch_size=self.data['obs'].shape[0:3]).view(self.data['obs'].shape[1], self.data['obs'].shape[2])
        world_model = models["world_model"]
        actor = models["actor"]
        critic = models["critic"]
        target_critic = models["target_critic"]
        moments = Moments(fabric, max_=1.0)

        batch_size = self.data['obs'].shape[2]
        sequence_length = self.data['obs'].shape[1]

        validate_args = cfg.distribution.validate_args
        recurrent_state_size = cfg.algo.world_model.recurrent_model.recurrent_state_size
        stochastic_size = cfg.algo.world_model.stochastic_size
        discrete_size = cfg.algo.world_model.discrete_size
        device = fabric.device
        batch_obs = {k: data[k] / 255.0 for k in cfg.cnn_keys.encoder}
        batch_obs.update({k: data[k] for k in cfg.mlp_keys.encoder})
        data["is_first"][0, :] = torch.tensor([1.0], device=fabric.device).expand_as(data["is_first"][0, :])    # this line changes 0s to 1s

        # Given how the environment interaction works, we remove the last actions
        # and add the first one as the zero action
        batch_actions = torch.cat((torch.zeros_like(data["actions"][:1]), data["actions"][:-1]), dim=0)

        # Dynamic Learning
        stoch_state_size = stochastic_size * discrete_size
        recurrent_state = torch.zeros(1, batch_size, recurrent_state_size, device=device)
        posterior = torch.zeros(1, batch_size, stochastic_size, discrete_size, device=device)
        recurrent_states = torch.empty(sequence_length, batch_size, recurrent_state_size, device=device)
        priors_logits = torch.empty(sequence_length, batch_size, stoch_state_size, device=device)
        posteriors = torch.empty(sequence_length, batch_size, stochastic_size, discrete_size, device=device)
        posteriors_logits = torch.empty(sequence_length, batch_size, stoch_state_size, device=device)

        # Embed observations from the environment
        embedded_obs = world_model.encoder(batch_obs)

        for i in range(0, sequence_length):
            recurrent_state, posterior, _, posterior_logits, prior_logits = world_model.rssm.dynamic(
                posterior, recurrent_state, batch_actions[i : i + 1], embedded_obs[i : i + 1], data["is_first"][i : i + 1]
            )
            recurrent_states[i] = recurrent_state
            priors_logits[i] = prior_logits
            posteriors[i] = posterior
            posteriors_logits[i] = posterior_logits
        latent_states = torch.cat((posteriors.view(*posteriors.shape[:-2], -1), recurrent_states), -1)

        # Compute predictions for the observations
        reconstructed_obs: Dict[str, torch.Tensor] = world_model.observation_model(latent_states)

        # Compute the distribution over the reconstructed observations
        po = {
            k: MSEDistribution(reconstructed_obs[k], dims=len(reconstructed_obs[k].shape[2:])) for k in cfg.cnn_keys.decoder
        }
        po.update(
            {
                k: SymlogDistribution(reconstructed_obs[k], dims=len(reconstructed_obs[k].shape[2:]))
                for k in cfg.mlp_keys.decoder
            }
        )

        # losses computed differently with decomposed vs scalar rewards
        if cfg.algo.name == "dreamer_vfd":
            # Compute the distribution over the component rewards
            decomposed_logits = world_model.reward_model(latent_states)
            decomposed_pr = {
                k: TwoHotEncodingDistribution(v, dims=1) for k, v in decomposed_logits.items()
            }

            # Compute the distribution over the terminal steps, if required
            pc = Independent(
                Bernoulli(logits=world_model.continue_model(latent_states), validate_args=validate_args),
                1,
                validate_args=validate_args,
            )
            continue_targets = 1 - data["dones"]

            # Reshape posterior and prior logits to shape [B, T, 32, 32]
            priors_logits = priors_logits.view(*priors_logits.shape[:-1], stochastic_size, discrete_size)
            posteriors_logits = posteriors_logits.view(*posteriors_logits.shape[:-1], stochastic_size, discrete_size)

            # gather and combine component rewards and original reward
            reward_dict = {
                "original_rewards": data["rewards"]
            }
            reward_dict.update({
                k: data[k] for k in cfg.env.component_reward_config
            })

            # World model optimization step. Eq. 4 in the paper

            rec_loss, kl, state_loss, reward_loss_dict, observation_loss, continue_loss = reconstruction_loss(
                po,
                batch_obs,
                decomposed_pr,
                reward_dict,
                cfg.algo.world_model.reward_model.reward_loss_scale,
                priors_logits,
                posteriors_logits,
                cfg.algo.world_model.kl_dynamic,
                cfg.algo.world_model.kl_representation,
                cfg.algo.world_model.kl_free_nats,
                cfg.algo.world_model.kl_regularizer,
                pc,
                continue_targets,
                cfg.algo.world_model.continue_scale_factor,
                validate_args=validate_args,
            )

            # Behaviour Learning
            imagined_prior = posteriors.detach().reshape(1, -1, stoch_state_size)
            recurrent_state = recurrent_states.detach().reshape(1, -1, recurrent_state_size)
            imagined_latent_state = torch.cat((imagined_prior, recurrent_state), -1)
            imagined_trajectories = torch.empty(
                cfg.algo.horizon + 1,
                batch_size * sequence_length,
                stoch_state_size + recurrent_state_size,
                device=device,
            )
            imagined_trajectories[0] = imagined_latent_state
            imagined_actions = torch.empty(
                cfg.algo.horizon + 1,
                batch_size * sequence_length,
                data["actions"].shape[-1],
                device=device,
            )
            actions = torch.cat(actor(imagined_latent_state.detach())[0], dim=-1)
            imagined_actions[0] = actions

            # The imagination goes like this, with H=3:
            # Actions:           a'0      a'1      a'2     a'4
            #                    ^ \      ^ \      ^ \     ^
            #                   /   \    /   \    /   \   /
            #                  /     \  /     \  /     \ /
            # States:        z0 ---> z'1 ---> z'2 ---> z'3
            # Rewards:       r'0     r'1      r'2      r'3
            # Values:        v'0     v'1      v'2      v'3
            # Lambda-values:         l'1      l'2      l'3
            # Continues:     c0      c'1      c'2      c'3
            # where z0 comes from the posterior, while z'i is the imagined states (prior)

            # Imagine trajectories in the latent space
            for i in range(1, cfg.algo.horizon + 1):
                imagined_prior, recurrent_state = world_model.rssm.imagination(imagined_prior, recurrent_state, actions)
                imagined_prior = imagined_prior.view(1, -1, stoch_state_size)
                imagined_latent_state = torch.cat((imagined_prior, recurrent_state), -1)
                imagined_trajectories[i] = imagined_latent_state
                actions = torch.cat(actor(imagined_latent_state.detach())[0], dim=-1)
                imagined_actions[i] = actions

            # Predict values, rewards and continues
            decomposed_predicted_values_dict = critic(imagined_trajectories)
            decomposed_predicted_values = {
                k: TwoHotEncodingDistribution(v, dims=1).mean for k, v in decomposed_predicted_values_dict.items()
            }
            decomposed_predicted_rewards_dict = world_model.reward_model(imagined_trajectories)
            # decomposed reward dict distributions
            decomposed_predicted_rewards = {
                k: TwoHotEncodingDistribution(v, dims=1).mean for k, v in decomposed_predicted_rewards_dict.items()
            }

            # taking the mode later on will result in nans if any logit value is 0 (> -eps or < eps).
            # Issue when the logit being zero forces the probability to 0.5 (based on bernoulli.probs which calles the
            # logits_to_probs method in torch.distributions.utils.py on the logits), which is then changed to nan in the
            # mode function of torch.distributions.bernoulli.py. This ended up in actor parameters being nan.
            cont_bernoulli = Bernoulli(logits=world_model.continue_model(imagined_trajectories), validate_args=validate_args)
            # get the eps value for the specific logits dtype
            cont_eps = torch.finfo(cont_bernoulli.logits.dtype).eps
            # change any value between -eps to eps in logits to eps
            cont_bernoulli.logits = torch.where(
                (cont_bernoulli.logits < -cont_eps) | (cont_bernoulli.logits > cont_eps),
                cont_bernoulli.logits,
                cont_eps
            )
            # recalc and set probs since it is a lazy property
            cont_bernoulli.probs = logits_to_probs(cont_bernoulli.logits, is_binary=True)
            continues = Independent(
                cont_bernoulli,
                1,
                validate_args=validate_args,
            ).mode
            true_done = (1 - data["dones"]).flatten().reshape(1, -1, 1)
            continues = torch.cat((true_done, continues[1:]))

            # Estimate decomposed lambda-values
            decomposed_lambda_values_dict = {
                k: compute_lambda_values(
                    decomposed_predicted_rewards[k][1:],
                    predicted_value[1:],
                    continues[1:] * cfg.algo.gamma,
                    lmbda=cfg.algo.lmbda,
                ) for k, predicted_value in decomposed_predicted_values.items()
            }

            # Compute the discounts to multiply the lambda values to
            with torch.no_grad():
                discount = torch.cumprod(continues * cfg.algo.gamma, dim=0) / cfg.algo.gamma

            # Actor optimization step. Eq. 11 from the paper
            # Given the following diagram, with H=3
            # Actions:          [a'0]    [a'1]    [a'2]    a'3
            #                    ^ \      ^ \      ^ \     ^
            #                   /   \    /   \    /   \   /
            #                  /     \  /     \  /     \ /
            # States:       [z0] -> [z'1] -> [z'2] ->  z'3
            # Values:       [v'0]   [v'1]    [v'2]     v'3
            # Lambda-values:        [l'1]    [l'2]    [l'3]
            # Entropies:    [e'0]   [e'1]    [e'2]

            policies: Sequence[Distribution] = actor(imagined_trajectories.detach())[1]
            decomposed_baselines_dict = { k:v[:-1] for k,v in decomposed_predicted_values.items() }

            advantage = None
            for reward_component, lambda_values in decomposed_lambda_values_dict.items():
                offset, invscale = moments(lambda_values)
                normed_lambda_values = (lambda_values - offset) / invscale
                normed_baseline = (decomposed_baselines_dict[reward_component] - offset) / invscale
                if advantage is None:
                    advantage = normed_lambda_values - normed_baseline
                else:
                    advantage += normed_lambda_values - normed_baseline

            if is_continuous:
                objective = advantage
            else:
                objective = (
                    torch.stack(
                        [
                            p.log_prob(imgnd_act.detach()).unsqueeze(-1)[:-1]
                            for p, imgnd_act in zip(policies, torch.split(imagined_actions, actions_dim, dim=-1))
                        ],
                        dim=-1,
                    ).sum(dim=-1)
                    * advantage.detach()
                )
            try:
                entropy = cfg.algo.actor.ent_coef * torch.stack([p.entropy() for p in policies], -1).sum(dim=-1)
            except NotImplementedError:
                entropy = torch.zeros_like(objective)
            policy_loss = -torch.mean(discount[:-1].detach() * (objective + entropy.unsqueeze(dim=-1)[:-1]))

            # Predict the values
            decomposed_qv = critic(imagined_trajectories.detach()[:-1])
            decomposed_predicted_target_values = target_critic(imagined_trajectories.detach()[:-1])
            decomposed_qv_dist_dict = {
                k: TwoHotEncodingDistribution(v, dims=1) for k, v in decomposed_qv.items()
            }
            decomposed_predicted_target_values_dict = {
                k: TwoHotEncodingDistribution(v, dims=1).mean for k, v in decomposed_predicted_target_values.items()
            }

            # Critic optimization. Eq. 10 in the paper
            value_loss_dict = {k: -decomposed_qv_dist_dict[k].log_prob(lambda_values.detach()) for k, lambda_values in decomposed_lambda_values_dict.items() }
            value_loss_dict = {k: value_loss - decomposed_qv_dist_dict[k].log_prob(decomposed_predicted_target_values_dict[k].detach()) for k, value_loss in value_loss_dict.items() }

            value_loss = None
            for reward_component, component_value_loss in value_loss_dict.items():
                if value_loss is None:
                    value_loss = component_value_loss * discount[:-1].squeeze(-1)
                else:
                    value_loss += component_value_loss * discount[:-1].squeeze(-1)
            value_loss = torch.mean(value_loss)

            for reward_component, component_value_loss in value_loss_dict.items():
                # Discount and retreive component values from tensors
                component_value_loss = component_value_loss * discount[:-1].squeeze(-1)
                component_value_loss = torch.mean(component_value_loss)
                value_loss_dict[reward_component] = component_value_loss.item()

            for reward_component, component_reward_loss in reward_loss_dict.items():
                reward_loss_dict[reward_component] = component_reward_loss.item()

            self.losses_dict = {
                "value_loss": value_loss.item(),
                "policy_loss": policy_loss.item(),
                "rec_loss": rec_loss.item(),
                "kl": kl.item(),
                "state_loss": state_loss.item(),
                "reward_loss_dict": reward_loss_dict,
                "value_loss_dict": value_loss_dict,
                "observation_loss": observation_loss.item(),
                "continue_loss": continue_loss.item()
            }

        elif cfg.algo.name == "dreamer_v3":
            # Compute the distribution over the rewards
            pr = TwoHotEncodingDistribution(world_model.reward_model(latent_states), dims=1)

            # Compute the distribution over the terminal steps, if required
            pc = Independent(
                Bernoulli(logits=world_model.continue_model(latent_states), validate_args=validate_args),
                1,
                validate_args=validate_args,
            )
            continue_targets = 1 - data["dones"]

            # Reshape posterior and prior logits to shape [B, T, 32, 32]
            priors_logits = priors_logits.view(*priors_logits.shape[:-1], stochastic_size, discrete_size)
            posteriors_logits = posteriors_logits.view(*posteriors_logits.shape[:-1], stochastic_size, discrete_size)

            # World model optimization step. Eq. 4 in the paper
            rec_loss, kl, state_loss, reward_loss, observation_loss, continue_loss = v3_reconstruction_loss(
                po,
                batch_obs,
                pr,
                data["rewards"],
                priors_logits,
                posteriors_logits,
                cfg.algo.world_model.kl_dynamic,
                cfg.algo.world_model.kl_representation,
                cfg.algo.world_model.kl_free_nats,
                cfg.algo.world_model.kl_regularizer,
                pc,
                continue_targets,
                cfg.algo.world_model.continue_scale_factor,
                validate_args=validate_args,
            )

            # Behaviour Learning
            imagined_prior = posteriors.detach().reshape(1, -1, stoch_state_size)
            recurrent_state = recurrent_states.detach().reshape(1, -1, recurrent_state_size)
            imagined_latent_state = torch.cat((imagined_prior, recurrent_state), -1)
            imagined_trajectories = torch.empty(
                cfg.algo.horizon + 1,
                batch_size * sequence_length,
                stoch_state_size + recurrent_state_size,
                device=device,
            )
            imagined_trajectories[0] = imagined_latent_state
            imagined_actions = torch.empty(
                cfg.algo.horizon + 1,
                batch_size * sequence_length,
                data["actions"].shape[-1],
                device=device,
            )
            actions = torch.cat(actor(imagined_latent_state.detach())[0], dim=-1)
            imagined_actions[0] = actions

            # The imagination goes like this, with H=3:
            # Actions:           a'0      a'1      a'2     a'4
            #                    ^ \      ^ \      ^ \     ^
            #                   /   \    /   \    /   \   /
            #                  /     \  /     \  /     \ /
            # States:        z0 ---> z'1 ---> z'2 ---> z'3
            # Rewards:       r'0     r'1      r'2      r'3
            # Values:        v'0     v'1      v'2      v'3
            # Lambda-values:         l'1      l'2      l'3
            # Continues:     c0      c'1      c'2      c'3
            # where z0 comes from the posterior, while z'i is the imagined states (prior)

            # Imagine trajectories in the latent space
            for i in range(1, cfg.algo.horizon + 1):
                imagined_prior, recurrent_state = world_model.rssm.imagination(imagined_prior, recurrent_state, actions)
                imagined_prior = imagined_prior.view(1, -1, stoch_state_size)
                imagined_latent_state = torch.cat((imagined_prior, recurrent_state), -1)
                imagined_trajectories[i] = imagined_latent_state
                actions = torch.cat(actor(imagined_latent_state.detach())[0], dim=-1)
                imagined_actions[i] = actions

            # Predict values, rewards and continues
            predicted_values = TwoHotEncodingDistribution(critic(imagined_trajectories), dims=1).mean
            predicted_rewards = TwoHotEncodingDistribution(world_model.reward_model(imagined_trajectories), dims=1).mean
            continues = Independent(
                Bernoulli(logits=world_model.continue_model(imagined_trajectories), validate_args=validate_args),
                1,
                validate_args=validate_args,
            ).mode
            true_done = (1 - data["dones"]).flatten().reshape(1, -1, 1)
            continues = torch.cat((true_done, continues[1:]))

            # Estimate lambda-values
            lambda_values = compute_lambda_values(
                predicted_rewards[1:],
                predicted_values[1:],
                continues[1:] * cfg.algo.gamma,
                lmbda=cfg.algo.lmbda,
            )

            # Compute the discounts to multiply the lambda values to
            with torch.no_grad():
                discount = torch.cumprod(continues * cfg.algo.gamma, dim=0) / cfg.algo.gamma

            # Actor optimization step. Eq. 11 from the paper
            # Given the following diagram, with H=3
            # Actions:          [a'0]    [a'1]    [a'2]    a'3
            #                    ^ \      ^ \      ^ \     ^
            #                   /   \    /   \    /   \   /
            #                  /     \  /     \  /     \ /
            # States:       [z0] -> [z'1] -> [z'2] ->  z'3
            # Values:       [v'0]   [v'1]    [v'2]     v'3
            # Lambda-values:        [l'1]    [l'2]    [l'3]
            # Entropies:    [e'0]   [e'1]    [e'2]
            policies: Sequence[Distribution] = actor(imagined_trajectories.detach())[1]

            baseline = predicted_values[:-1]
            offset, invscale = moments(lambda_values)
            normed_lambda_values = (lambda_values - offset) / invscale
            normed_baseline = (baseline - offset) / invscale
            advantage = normed_lambda_values - normed_baseline
            if is_continuous:
                objective = advantage
            else:
                objective = (
                    torch.stack(
                        [
                            p.log_prob(imgnd_act.detach()).unsqueeze(-1)[:-1]
                            for p, imgnd_act in zip(policies, torch.split(imagined_actions, actions_dim, dim=-1))
                        ],
                        dim=-1,
                    ).sum(dim=-1)
                    * advantage.detach()
                )
            try:
                entropy = cfg.algo.actor.ent_coef * torch.stack([p.entropy() for p in policies], -1).sum(dim=-1)
            except NotImplementedError:
                entropy = torch.zeros_like(objective)
            policy_loss = -torch.mean(discount[:-1].detach() * (objective + entropy.unsqueeze(dim=-1)[:-1]))

            # Predict the values
            qv = TwoHotEncodingDistribution(critic(imagined_trajectories.detach()[:-1]), dims=1)
            predicted_target_values = TwoHotEncodingDistribution(
                target_critic(imagined_trajectories.detach()[:-1]), dims=1
            ).mean

            # Critic optimization. Eq. 10 in the paper
            value_loss = -qv.log_prob(lambda_values.detach())
            value_loss = value_loss - qv.log_prob(predicted_target_values.detach())
            value_loss = torch.mean(value_loss * discount[:-1].squeeze(-1))

            self.losses_dict = {
                "value_loss": value_loss.item(),
                "policy_loss": policy_loss.item(),
                "rec_loss": rec_loss.item(),
                "kl": kl.item(),
                "state_loss": state_loss.item(),
                "reward_loss": reward_loss.item(),
                "observation_loss": observation_loss.item(),
                "continue_loss": continue_loss.item()
            }


class VisualizeImagination(Metric):
    """
    Class responsible for visualizing DreamerV3 projected trajectories of an evaluation episode.

    Args:
        name (str): The name of the metric for storage
    """
    def __init__(self, name, **kwargs):
        super().__init__(name, **kwargs)

        self.imagined_trajectories = []
        # self.data = {
        #     "obs": None,
        #     "actions": None,
        #     "rewards": None,
        #     "dones" : None,
        #     "is_first": None
        # }
        # self.reward_components = kwargs["reward_components"] if "reward_components" in kwargs else []
        # for reward_component in self.reward_components:
        #     self.data[reward_component] = None

    def process(self, fabric, cfg, models, player, env, obs, actions, reward, done, info, **kwargs):
        self.imagined_trajectories.append(player.action_strategy.get_visualization_data())

    # def process(self, fabric, cfg, models, player, env, obs, actions, reward, done, info, **kwargs):
    #     """
    #     Method responsible for the collection and processing of evaluation episode data.

    #     Args:
    #         player (_type_): _description_
    #         env (_type_): _description_
    #         obs (_type_): _description_
    #         actions (_type_): _description_
    #         done (function): _description_
    #     """
    #     # collect trajectory
    #     # shape: [1, sequence_length, batch_size, value]
    #     obs = obs['obs'].unsqueeze(0)
    #     device = obs.device
    #     actions = torch.Tensor([actions]).to(device)  # TODO: convert to ndarray for performance
    #     rewards = torch.Tensor([[[[reward]]]]).to(device)
    #     is_first = torch.Tensor([[[[0.0]]]]).to(device)
    #     dones = torch.Tensor([[[[done]]]]).to(device)

    #     if self.data['obs'] is None:
    #         # first step, assign tensors
    #         is_first = torch.Tensor([[[[1.0]]]]).to(device)
    #         self.data['obs'] = obs
    #         self.data['actions'] = actions
    #         self.data['rewards'] = rewards
    #         self.data['is_first'] = is_first
    #         self.data['dones'] = dones

    #         for reward_component in self.reward_components:
    #             assert reward_component in info, f"{reward_component} is not in info dict returned from env.step()"
    #             reward_value = info[reward_component]
    #             self.data[reward_component] = torch.Tensor([[[[reward_value]]]]).to(device)
    #     else:
    #         # concatenate tensors to build trajectory
    #         trajectory_dim = 1  # the 'sequence length' dimension
    #         self.data['obs'] = torch.cat((self.data['obs'], obs), dim=trajectory_dim)
    #         self.data['actions'] = torch.cat((self.data['actions'], actions), dim=trajectory_dim)
    #         self.data['rewards'] = torch.cat((self.data['rewards'], rewards), dim=trajectory_dim)
    #         self.data['is_first'] = torch.cat((self.data['is_first'], is_first), dim=trajectory_dim)
    #         self.data['dones'] = torch.cat((self.data['dones'], dones), dim=trajectory_dim)

    #         for reward_component in self.reward_components:
    #             assert reward_component in info, f"{reward_component} is not in info dict returned from env.step()"
    #             reward_value = info[reward_component]
    #             self.data[reward_component] = torch.cat((self.data[reward_component], torch.Tensor([[[[reward_value]]]]).to(device)), dim=trajectory_dim)

    #     # visualize evaluation episode
    #     if done:
    #         action_space = env.action_space
    #         # observation_space = envs.single_observation_space
    #         is_continuous = isinstance(action_space, gym.spaces.Box)
    #         is_multidiscrete = isinstance(action_space, gym.spaces.MultiDiscrete)
    #         actions_dim = (
    #             action_space.shape if is_continuous else (action_space.nvec.tolist() if is_multidiscrete else [action_space.n])
    #         )
    #         self._post_process(cfg, fabric, models, is_continuous, actions_dim)

    def get_results(self):
        return self.imagined_trajectories

    # def _post_process(self, cfg, fabric, models, is_continuous, actions_dim):
    #     """
    #     Use the collected evaluation episode trajectory to calculate the loss.

    #     _extended_summary_
    #     """
    #     # TODO: BETTER WAY TO AVOID DUPLICATE CODE?
    #     data = TensorDict(self.data, batch_size=self.data['obs'].shape[0:3]).view(self.data['obs'].shape[1], self.data['obs'].shape[2])
    #     world_model = models["world_model"]
    #     actor = models["actor"]
    #     critic = models["critic"]
    #     target_critic = models["target_critic"]
    #     moments = Moments(fabric, max_=1.0)

    #     batch_size = self.data['obs'].shape[2]
    #     sequence_length = self.data['obs'].shape[1]

    #     validate_args = cfg.distribution.validate_args
    #     recurrent_state_size = cfg.algo.world_model.recurrent_model.recurrent_state_size
    #     stochastic_size = cfg.algo.world_model.stochastic_size
    #     discrete_size = cfg.algo.world_model.discrete_size
    #     device = fabric.device
    #     batch_obs = {k: data[k] / 255.0 for k in cfg.cnn_keys.encoder}
    #     batch_obs.update({k: data[k] for k in cfg.mlp_keys.encoder})
    #     data["is_first"][0, :] = torch.tensor([1.0], device=fabric.device).expand_as(data["is_first"][0, :])    # this line changes 0s to 1s

    #     # Given how the environment interaction works, we remove the last actions
    #     # and add the first one as the zero action
    #     batch_actions = torch.cat((torch.zeros_like(data["actions"][:1]), data["actions"][:-1]), dim=0)

    #     # Dynamic Learning
    #     stoch_state_size = stochastic_size * discrete_size
    #     recurrent_state = torch.zeros(1, batch_size, recurrent_state_size, device=device)
    #     posterior = torch.zeros(1, batch_size, stochastic_size, discrete_size, device=device)
    #     recurrent_states = torch.empty(sequence_length, batch_size, recurrent_state_size, device=device)
    #     priors_logits = torch.empty(sequence_length, batch_size, stoch_state_size, device=device)
    #     posteriors = torch.empty(sequence_length, batch_size, stochastic_size, discrete_size, device=device)
    #     posteriors_logits = torch.empty(sequence_length, batch_size, stoch_state_size, device=device)

    #     # Embed observations from the environment
    #     embedded_obs = world_model.encoder(batch_obs)

    #     for i in range(0, sequence_length):
    #         recurrent_state, posterior, _, posterior_logits, prior_logits = world_model.rssm.dynamic(
    #             posterior, recurrent_state, batch_actions[i : i + 1], embedded_obs[i : i + 1], data["is_first"][i : i + 1]
    #         )
    #         recurrent_states[i] = recurrent_state
    #         priors_logits[i] = prior_logits
    #         posteriors[i] = posterior
    #         posteriors_logits[i] = posterior_logits
    #     latent_states = torch.cat((posteriors.view(*posteriors.shape[:-2], -1), recurrent_states), -1)

    #     # Compute predictions for the observations
    #     reconstructed_obs: Dict[str, torch.Tensor] = world_model.observation_model(latent_states)

    #     # Compute the distribution over the reconstructed observations
    #     po = {
    #         k: MSEDistribution(reconstructed_obs[k], dims=len(reconstructed_obs[k].shape[2:])) for k in cfg.cnn_keys.decoder
    #     }
    #     po.update(
    #         {
    #             k: SymlogDistribution(reconstructed_obs[k], dims=len(reconstructed_obs[k].shape[2:]))
    #             for k in cfg.mlp_keys.decoder
    #         }
    #     )

    #     # losses computed differently with decomposed vs scalar rewards
    #     if cfg.algo.name == "dreamer_vfd":
    #     #     # Compute the distribution over the component rewards
    #     #     decomposed_logits = world_model.reward_model(latent_states)
    #     #     decomposed_pr = {
    #     #         k: TwoHotEncodingDistribution(v, dims=1) for k, v in decomposed_logits.items()
    #     #     }

    #     #     # Compute the distribution over the terminal steps, if required
    #     #     pc = Independent(
    #     #         Bernoulli(logits=world_model.continue_model(latent_states), validate_args=validate_args),
    #     #         1,
    #     #         validate_args=validate_args,
    #     #     )
    #     #     continue_targets = 1 - data["dones"]

    #     #     # Reshape posterior and prior logits to shape [B, T, 32, 32]
    #     #     priors_logits = priors_logits.view(*priors_logits.shape[:-1], stochastic_size, discrete_size)
    #     #     posteriors_logits = posteriors_logits.view(*posteriors_logits.shape[:-1], stochastic_size, discrete_size)

    #     #     # gather and combine component rewards and original reward
    #     #     reward_dict = {
    #     #         "original_rewards": data["rewards"]
    #     #     }
    #     #     reward_dict.update({
    #     #         k: data[k] for k in cfg.env.component_reward_config
    #     #     })

    #     #     # World model optimization step. Eq. 4 in the paper

    #     #     rec_loss, kl, state_loss, reward_loss_dict, observation_loss, continue_loss = reconstruction_loss(
    #     #         po,
    #     #         batch_obs,
    #     #         decomposed_pr,
    #     #         reward_dict,
    #     #         cfg.algo.world_model.reward_model.reward_loss_scale,
    #     #         priors_logits,
    #     #         posteriors_logits,
    #     #         cfg.algo.world_model.kl_dynamic,
    #     #         cfg.algo.world_model.kl_representation,
    #     #         cfg.algo.world_model.kl_free_nats,
    #     #         cfg.algo.world_model.kl_regularizer,
    #     #         pc,
    #     #         continue_targets,
    #     #         cfg.algo.world_model.continue_scale_factor,
    #     #         validate_args=validate_args,
    #     #     )

    #         # Behaviour Learning
    #         imagined_prior = posteriors.detach().reshape(1, -1, stoch_state_size)
    #         recurrent_state = recurrent_states.detach().reshape(1, -1, recurrent_state_size)
    #         imagined_latent_state = torch.cat((imagined_prior, recurrent_state), -1)
    #         imagined_trajectories = torch.empty(
    #             cfg.algo.horizon + 1,
    #             batch_size * sequence_length,
    #             stoch_state_size + recurrent_state_size,
    #             device=device,
    #         )
    #         imagined_trajectories[0] = imagined_latent_state
    #         imagined_actions = torch.empty(
    #             cfg.algo.horizon + 1,
    #             batch_size * sequence_length,
    #             data["actions"].shape[-1],
    #             device=device,
    #         )
    #         actions = torch.cat(actor(imagined_latent_state.detach())[0], dim=-1)
    #         imagined_actions[0] = actions

    #         # The imagination goes like this, with H=3:
    #         # Actions:           a'0      a'1      a'2     a'4
    #         #                    ^ \      ^ \      ^ \     ^
    #         #                   /   \    /   \    /   \   /
    #         #                  /     \  /     \  /     \ /
    #         # States:        z0 ---> z'1 ---> z'2 ---> z'3
    #         # Rewards:       r'0     r'1      r'2      r'3
    #         # Values:        v'0     v'1      v'2      v'3
    #         # Lambda-values:         l'1      l'2      l'3
    #         # Continues:     c0      c'1      c'2      c'3
    #         # where z0 comes from the posterior, while z'i is the imagined states (prior)

    #         # Imagine trajectories in the latent space FOR EACH STEP OF EPISODE
    #         for i in range(1, cfg.algo.horizon + 1):
    #             imagined_prior, recurrent_state = world_model.rssm.imagination(imagined_prior, recurrent_state, actions)
    #             imagined_prior = imagined_prior.view(1, -1, stoch_state_size)
    #             imagined_latent_state = torch.cat((imagined_prior, recurrent_state), -1)
    #             imagined_trajectories[i] = imagined_latent_state
    #             actions = torch.cat(actor(imagined_latent_state.detach())[0], dim=-1)
    #             imagined_actions[i] = actions


    #         # Predict values, rewards and continues
    #         decomposed_predicted_values_dict = critic(imagined_trajectories)
    #         decomposed_predicted_values = {
    #             k: TwoHotEncodingDistribution(v, dims=1).mean for k, v in decomposed_predicted_values_dict.items()
    #         }
    #         decomposed_predicted_rewards_dict = world_model.reward_model(imagined_trajectories)
    #         # decomposed reward dict distributions
    #         decomposed_predicted_rewards = {
    #             k: TwoHotEncodingDistribution(v, dims=1).mean for k, v in decomposed_predicted_rewards_dict.items()
    #         }

    #         # # taking the mode later on will result in nans if any logit value is 0 (> -eps or < eps).
    #         # # Issue when the logit being zero forces the probability to 0.5 (based on bernoulli.probs which calles the
    #         # # logits_to_probs method in torch.distributions.utils.py on the logits), which is then changed to nan in the
    #         # # mode function of torch.distributions.bernoulli.py. This ended up in actor parameters being nan.
    #         # cont_bernoulli = Bernoulli(logits=world_model.continue_model(imagined_trajectories), validate_args=validate_args)
    #         # # get the eps value for the specific logits dtype
    #         # cont_eps = torch.finfo(cont_bernoulli.logits.dtype).eps
    #         # # change any value between -eps to eps in logits to eps
    #         # cont_bernoulli.logits = torch.where(
    #         #     (cont_bernoulli.logits < -cont_eps) | (cont_bernoulli.logits > cont_eps),
    #         #     cont_bernoulli.logits,
    #         #     cont_eps
    #         # )
    #         # # recalc and set probs since it is a lazy property
    #         # cont_bernoulli.probs = logits_to_probs(cont_bernoulli.logits, is_binary=True)
    #         # continues = Independent(
    #         #     cont_bernoulli,
    #         #     1,
    #         #     validate_args=validate_args,
    #         # ).mode
    #         # true_done = (1 - data["dones"]).flatten().reshape(1, -1, 1)
    #         # continues = torch.cat((true_done, continues[1:]))

    #     #     # Estimate decomposed lambda-values
    #     #     decomposed_lambda_values_dict = {
    #     #         k: compute_lambda_values(
    #     #             decomposed_predicted_rewards[k][1:],
    #     #             predicted_value[1:],
    #     #             continues[1:] * cfg.algo.gamma,
    #     #             lmbda=cfg.algo.lmbda,
    #     #         ) for k, predicted_value in decomposed_predicted_values.items()
    #     #     }

    #     #     # Compute the discounts to multiply the lambda values to
    #     #     with torch.no_grad():
    #     #         discount = torch.cumprod(continues * cfg.algo.gamma, dim=0) / cfg.algo.gamma

    #     #     # Actor optimization step. Eq. 11 from the paper
    #     #     # Given the following diagram, with H=3
    #     #     # Actions:          [a'0]    [a'1]    [a'2]    a'3
    #     #     #                    ^ \      ^ \      ^ \     ^
    #     #     #                   /   \    /   \    /   \   /
    #     #     #                  /     \  /     \  /     \ /
    #     #     # States:       [z0] -> [z'1] -> [z'2] ->  z'3
    #     #     # Values:       [v'0]   [v'1]    [v'2]     v'3
    #     #     # Lambda-values:        [l'1]    [l'2]    [l'3]
    #     #     # Entropies:    [e'0]   [e'1]    [e'2]

    #     #     policies: Sequence[Distribution] = actor(imagined_trajectories.detach())[1]
    #     #     decomposed_baselines_dict = { k:v[:-1] for k,v in decomposed_predicted_values.items() }

    #     #     advantage = None
    #     #     for reward_component, lambda_values in decomposed_lambda_values_dict.items():
    #     #         offset, invscale = moments(lambda_values)
    #     #         normed_lambda_values = (lambda_values - offset) / invscale
    #     #         normed_baseline = (decomposed_baselines_dict[reward_component] - offset) / invscale
    #     #         if advantage is None:
    #     #             advantage = normed_lambda_values - normed_baseline
    #     #         else:
    #     #             advantage += normed_lambda_values - normed_baseline

    #     #     if is_continuous:
    #     #         objective = advantage
    #     #     else:
    #     #         objective = (
    #     #             torch.stack(
    #     #                 [
    #     #                     p.log_prob(imgnd_act.detach()).unsqueeze(-1)[:-1]
    #     #                     for p, imgnd_act in zip(policies, torch.split(imagined_actions, actions_dim, dim=-1))
    #     #                 ],
    #     #                 dim=-1,
    #     #             ).sum(dim=-1)
    #     #             * advantage.detach()
    #     #         )
    #     #     try:
    #     #         entropy = cfg.algo.actor.ent_coef * torch.stack([p.entropy() for p in policies], -1).sum(dim=-1)
    #     #     except NotImplementedError:
    #     #         entropy = torch.zeros_like(objective)
    #     #     policy_loss = -torch.mean(discount[:-1].detach() * (objective + entropy.unsqueeze(dim=-1)[:-1]))

    #         # # Predict the values
    #         # decomposed_qv = critic(imagined_trajectories.detach()[:-1])
    #         # decomposed_predicted_target_values = target_critic(imagined_trajectories.detach()[:-1])
    #         # decomposed_qv_dist_dict = {
    #         #     k: TwoHotEncodingDistribution(v, dims=1) for k, v in decomposed_qv.items()
    #         # }
    #         # decomposed_predicted_target_values_dict = {
    #         #     k: TwoHotEncodingDistribution(v, dims=1).mean for k, v in decomposed_predicted_target_values.items()
    #         # }

    #         # # Critic optimization. Eq. 10 in the paper
    #         # value_loss_dict = {k: -decomposed_qv_dist_dict[k].log_prob(lambda_values.detach()) for k, lambda_values in decomposed_lambda_values_dict.items() }
    #         # value_loss_dict = {k: value_loss - decomposed_qv_dist_dict[k].log_prob(decomposed_predicted_target_values_dict[k].detach()) for k, value_loss in value_loss_dict.items() }

    #         # value_loss = None
    #         # for reward_component, component_value_loss in value_loss_dict.items():
    #         #     if value_loss is None:
    #         #         value_loss = component_value_loss * discount[:-1].squeeze(-1)
    #         #     else:
    #         #         value_loss += component_value_loss * discount[:-1].squeeze(-1)
    #         # value_loss = torch.mean(value_loss)

    #         # for reward_component, component_value_loss in value_loss_dict.items():
    #         #     # Discount and retreive component values from tensors
    #         #     component_value_loss = component_value_loss * discount[:-1].squeeze(-1)
    #         #     component_value_loss = torch.mean(component_value_loss)
    #         #     value_loss_dict[reward_component] = component_value_loss.item()

    #         # for reward_component, component_reward_loss in reward_loss_dict.items():
    #         #     reward_loss_dict[reward_component] = component_reward_loss.item()

    #         # self.imagined_trajectories = {
    #         #     "imagined_obs": imagined_trajectories,
    #         #     "imagined_actions": imagined_actions,
    #         #     "imagined_values": decomposed_predicted_values,
    #         #     "imagined_rewards": decomposed_predicted_rewards,
    #         # }

    #         for tensor in decomposed_predicted_values.values():
    #             tensor.to("cpu")

    #         for tensor in decomposed_predicted_rewards.values():
    #             tensor.to("cpu")

    #         # pass imagined latent trajetory to observation model to decode into obs
    #         imagined_obs = world_model.observation_model(imagined_trajectories)['obs']

    #         self.imagined_trajectories = {
    #             # "imagined_trajectories": imagined_trajectories.to('cpu'),
    #             # "reconstructed_obs": reconstructed_obs['obs'].to('cpu'),
    #             "imagined_obs": imagined_obs.to('cpu'),
    #             "imagined_actions": imagined_actions.to('cpu'),
    #             "imagined_values": decomposed_predicted_values,
    #             "imagined_rewards": decomposed_predicted_rewards,
    #         }

    #     elif cfg.algo.name == "dreamer_v3":
    #         # # Compute the distribution over the rewards
    #         # pr = TwoHotEncodingDistribution(world_model.reward_model(latent_states), dims=1)

    #         # # Compute the distribution over the terminal steps, if required
    #         # pc = Independent(
    #         #     Bernoulli(logits=world_model.continue_model(latent_states), validate_args=validate_args),
    #         #     1,
    #         #     validate_args=validate_args,
    #         # )
    #         # continue_targets = 1 - data["dones"]

    #         # # Reshape posterior and prior logits to shape [B, T, 32, 32]
    #         # priors_logits = priors_logits.view(*priors_logits.shape[:-1], stochastic_size, discrete_size)
    #         # posteriors_logits = posteriors_logits.view(*posteriors_logits.shape[:-1], stochastic_size, discrete_size)

    #         # # World model optimization step. Eq. 4 in the paper
    #         # rec_loss, kl, state_loss, reward_loss, observation_loss, continue_loss = v3_reconstruction_loss(
    #         #     po,
    #         #     batch_obs,
    #         #     pr,
    #         #     data["rewards"],
    #         #     priors_logits,
    #         #     posteriors_logits,
    #         #     cfg.algo.world_model.kl_dynamic,
    #         #     cfg.algo.world_model.kl_representation,
    #         #     cfg.algo.world_model.kl_free_nats,
    #         #     cfg.algo.world_model.kl_regularizer,
    #         #     pc,
    #         #     continue_targets,
    #         #     cfg.algo.world_model.continue_scale_factor,
    #         #     validate_args=validate_args,
    #         # )

    #         # Behaviour Learning
    #         imagined_prior = posteriors.detach().reshape(1, -1, stoch_state_size)
    #         recurrent_state = recurrent_states.detach().reshape(1, -1, recurrent_state_size)
    #         imagined_latent_state = torch.cat((imagined_prior, recurrent_state), -1)
    #         imagined_trajectories = torch.empty(
    #             cfg.algo.horizon + 1,
    #             batch_size * sequence_length,
    #             stoch_state_size + recurrent_state_size,
    #             device=device,
    #         )
    #         imagined_trajectories[0] = imagined_latent_state
    #         imagined_actions = torch.empty(
    #             cfg.algo.horizon + 1,
    #             batch_size * sequence_length,
    #             data["actions"].shape[-1],
    #             device=device,
    #         )
    #         actions = torch.cat(actor(imagined_latent_state.detach())[0], dim=-1)
    #         imagined_actions[0] = actions

    #         # The imagination goes like this, with H=3:
    #         # Actions:           a'0      a'1      a'2     a'4
    #         #                    ^ \      ^ \      ^ \     ^
    #         #                   /   \    /   \    /   \   /
    #         #                  /     \  /     \  /     \ /
    #         # States:        z0 ---> z'1 ---> z'2 ---> z'3
    #         # Rewards:       r'0     r'1      r'2      r'3
    #         # Values:        v'0     v'1      v'2      v'3
    #         # Lambda-values:         l'1      l'2      l'3
    #         # Continues:     c0      c'1      c'2      c'3
    #         # where z0 comes from the posterior, while z'i is the imagined states (prior)

    #         # Imagine trajectories in the latent space
    #         for i in range(1, cfg.algo.horizon + 1):
    #             imagined_prior, recurrent_state = world_model.rssm.imagination(imagined_prior, recurrent_state, actions)
    #             imagined_prior = imagined_prior.view(1, -1, stoch_state_size)
    #             imagined_latent_state = torch.cat((imagined_prior, recurrent_state), -1)
    #             imagined_trajectories[i] = imagined_latent_state
    #             actions = torch.cat(actor(imagined_latent_state.detach())[0], dim=-1)
    #             imagined_actions[i] = actions

    #         # Predict values, rewards and continues
    #         predicted_values = TwoHotEncodingDistribution(critic(imagined_trajectories), dims=1).mean
    #         predicted_rewards = TwoHotEncodingDistribution(world_model.reward_model(imagined_trajectories), dims=1).mean
    #         continues = Independent(
    #             Bernoulli(logits=world_model.continue_model(imagined_trajectories), validate_args=validate_args),
    #             1,
    #             validate_args=validate_args,
    #         ).mode
    #         true_done = (1 - data["dones"]).flatten().reshape(1, -1, 1)
    #         continues = torch.cat((true_done, continues[1:]))

    #         # # Estimate lambda-values
    #         # lambda_values = compute_lambda_values(
    #         #     predicted_rewards[1:],
    #         #     predicted_values[1:],
    #         #     continues[1:] * cfg.algo.gamma,
    #         #     lmbda=cfg.algo.lmbda,
    #         # )

    #         # # Compute the discounts to multiply the lambda values to
    #         # with torch.no_grad():
    #         #     discount = torch.cumprod(continues * cfg.algo.gamma, dim=0) / cfg.algo.gamma

    #         # # Actor optimization step. Eq. 11 from the paper
    #         # # Given the following diagram, with H=3
    #         # # Actions:          [a'0]    [a'1]    [a'2]    a'3
    #         # #                    ^ \      ^ \      ^ \     ^
    #         # #                   /   \    /   \    /   \   /
    #         # #                  /     \  /     \  /     \ /
    #         # # States:       [z0] -> [z'1] -> [z'2] ->  z'3
    #         # # Values:       [v'0]   [v'1]    [v'2]     v'3
    #         # # Lambda-values:        [l'1]    [l'2]    [l'3]
    #         # # Entropies:    [e'0]   [e'1]    [e'2]
    #         # policies: Sequence[Distribution] = actor(imagined_trajectories.detach())[1]

    #         # baseline = predicted_values[:-1]
    #         # offset, invscale = moments(lambda_values)
    #         # normed_lambda_values = (lambda_values - offset) / invscale
    #         # normed_baseline = (baseline - offset) / invscale
    #         # advantage = normed_lambda_values - normed_baseline
    #         # if is_continuous:
    #         #     objective = advantage
    #         # else:
    #         #     objective = (
    #         #         torch.stack(
    #         #             [
    #         #                 p.log_prob(imgnd_act.detach()).unsqueeze(-1)[:-1]
    #         #                 for p, imgnd_act in zip(policies, torch.split(imagined_actions, actions_dim, dim=-1))
    #         #             ],
    #         #             dim=-1,
    #         #         ).sum(dim=-1)
    #         #         * advantage.detach()
    #         #     )
    #         # try:
    #         #     entropy = cfg.algo.actor.ent_coef * torch.stack([p.entropy() for p in policies], -1).sum(dim=-1)
    #         # except NotImplementedError:
    #         #     entropy = torch.zeros_like(objective)
    #         # policy_loss = -torch.mean(discount[:-1].detach() * (objective + entropy.unsqueeze(dim=-1)[:-1]))

    #         # # Predict the values
    #         # qv = TwoHotEncodingDistribution(critic(imagined_trajectories.detach()[:-1]), dims=1)
    #         # predicted_target_values = TwoHotEncodingDistribution(
    #         #     target_critic(imagined_trajectories.detach()[:-1]), dims=1
    #         # ).mean

    #         # # Critic optimization. Eq. 10 in the paper
    #         # value_loss = -qv.log_prob(lambda_values.detach())
    #         # value_loss = value_loss - qv.log_prob(predicted_target_values.detach())
    #         # value_loss = torch.mean(value_loss * discount[:-1].squeeze(-1))

    #         # self.imagined_trajectories = {
    #         #     "imagined_obs": imagined_trajectories.cpu(),
    #         #     "imagined_actions": imagined_actions.cpu(),
    #         #     "imagined_values": predicted_values.cpu(),
    #         #     "imagined_rewards": predicted_rewards.cpu(),
    #         # }

    #         # pass imagined latent trajetory to observation model to decode into obs
    #         imagined_obs = world_model.observation_model(imagined_trajectories)['obs']

    #         self.imagined_trajectories = {
    #             "imagined_obs": imagined_obs.to('cpu'),
    #             "imagined_actions": imagined_actions.to('cpu'),
    #             "imagined_values": predicted_values.to('cpu'),
    #             "imagined_rewards": predicted_rewards.to('cpu'),
    #         }
