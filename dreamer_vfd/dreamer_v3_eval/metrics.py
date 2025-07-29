import abc
from typing import Dict, Sequence, List
import gymnasium as gym
import numpy as np
import torch
import re
from torch.distributions.utils import logits_to_probs
from torch.distributions import Bernoulli, Distribution, Independent
from tensordict import TensorDict
from sheeprl.algos.dreamer_v3.utils import Moments, compute_lambda_values
from sheeprl.utils.distribution import (
    MSEDistribution,
    SymlogDistribution,
    TwoHotEncodingDistribution,
)
from sheeprl.algos.dreamer_v3.loss import reconstruction_loss as v3_reconstruction_loss
from dreamer_vfd.algo.loss import reconstruction_loss


class EpisodeMetric(abc.ABC):
    """
    Class to define basic template for Metrtic class.

    Args:
        name (str): The name of the metric for storage
    """

    def __init__(self, cfg, name, **kwargs):
        self.name = name

    @abc.abstractmethod
    def process(self, fabric, models, player, env, obs, actions, reward, done, info, **kwargs):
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

    @abc.abstractmethod
    def reset(self):
        """
        Method responsible for reinitializing any relevant values after an episode.
        """


class ScalarReward(EpisodeMetric):
    """
    Class responsible for the calculation of cumulative scalar reward of an evaluation episode.

    Args:
        name (str): The name of the metric for storage
    """

    def __init__(self, cfg, name, **kwargs):
        super().__init__(cfg, name, **kwargs)
        self.reward = 0.0

    def process(self, fabric, models, player, env, obs, actions, reward, done, info, **kwargs):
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
            if "original_reward" in reward:
                self.reward += reward["original_reward"]
            else:
                self.reward += sum(reward.values())  # TODO: degub for VFD
        else:
            self.reward += reward

    def get_results(self):
        return self.reward

    def reset(self):
        self.reward = 0.0


class LunarLanderSuccessReward(EpisodeMetric):
    """
    Class responsible for the calculation of a successful landing in the Lunar Lander environment.

    Args:
        name (str): The name of the metric for storage
    """

    def __init__(self, cfg, name, **kwargs):
        super().__init__(cfg, name, **kwargs)
        self.is_success = False

    def process(self, fabric, models, player, env, obs, actions, reward, done, info, **kwargs):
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
                if "original_reward" in reward:
                    reward = reward["original_reward"]
                else:
                    reward = sum(reward.values())  # TODO: degub for VFD

            self.is_success = reward == 100

    def get_results(self):
        return self.is_success

    def reset(self):
        self.is_success = False


class ComponentRewards(EpisodeMetric):
    """
    Class that provides a dictionary of the component rewards for an episode.

    Args:
        cfg (dict): run configuration
        name (str): The name of the metric for storage
    """

    def __init__(self, cfg, name, **kwargs):
        super().__init__(cfg, name, **kwargs)

        assert "component_reward_config" in cfg.env, 'No "component_reward_config" in env config.'

        self.reward_names = list(cfg.env["component_reward_config"])
        self.component_rewards = {k: 0.0 for k in self.reward_names}

    def process(self, fabric, models, player, env, obs, actions, reward, done, info, **kwargs):
        for rew in self.component_rewards:
            self.component_rewards[rew] += info[rew]

    def get_results(self):
        return self.component_rewards

    def reset(self):
        self.component_rewards = {k: 0.0 for k in self.reward_names}


class PredictionAccuracy(EpisodeMetric):
    """
    Class that provides the average accuracy for reward and value predictions for a Dreamer V3 or
    Dreamer VFD agent.

    Args:
        cfg (dict): run configuration
        name (str): The name of the metric for storage
    """

    def __init__(self, cfg, name, **kwargs):
        super().__init__(cfg, name, **kwargs)

        self.cfg = cfg

        self.is_vfd = "component_reward_config" in cfg.env

        self.reward_names = list(self.cfg.env["component_reward_config"]) if self.is_vfd else []

        # to store real rewards
        self.rewards = {k: [] for k in self.reward_names}
        # to store predicted rewards
        self.predicted_rewards = {k: [] for k in self.reward_names}
        # to store predicted values
        self.predicted_values = {k: [] for k in self.reward_names}

        if not self.is_vfd:
            self.rewards.update({"original_rewards": []})
            self.predicted_rewards.update({"original_rewards": []})
            self.predicted_values.update({"original_rewards": []})

        # init vars used for reward prediction calculations
        self.posterior = torch.zeros(1, 1, cfg.algo.world_model.stochastic_size, cfg.algo.world_model.discrete_size)
        self.recurrent_state = torch.zeros(1, 1, cfg.algo.world_model.recurrent_model.recurrent_state_size)
        self.is_first = True
        self.len = 0

    def process(self, fabric, models, player, env, obs, actions, reward, done, info, **kwargs):
        """Predict the component rewards from the reward model"""
        # increment len
        self.len += 1
        ### Add the real rewards from the env
        for rew in self.rewards:
            # get components from info, if 'original_reward' not in info, use the reward arg
            # assumes all components WILL BE in info and only 'original_reward' may not
            self.rewards[rew].append(info.get(rew, reward))

        ### Calculate the reward prediction distributions
        # get the embedded obs, from the encoder
        embedded_obs = models["world_model"].encoder(obs)
        device = embedded_obs.device

        # calculate the new recurrent_state and posterior
        if self.cfg.action_strategy['class_name'] in ("UpdatedMPPI", "MPPI", "FastMPPI") or re.search('mppi', self.cfg.action_strategy['class_name'], re.IGNORECASE):
            actions = torch.tensor(actions).unsqueeze(0)
        self.recurrent_state, self.posterior, _, _, _ = models["world_model"].rssm.dynamic(
            self.posterior.to(device),
            self.recurrent_state.to(device),
            torch.Tensor(actions).to(device),
            embedded_obs,
            self.is_first,
        )
        self.is_first = False
        # calculate reward/value logits (dict if vfd, tensor if V3)
        reward_logits = models["world_model"].reward_model(
            torch.cat((self.posterior.view(*self.posterior.shape[:-2], -1), self.recurrent_state), -1)
        )
        value_logits = models["critic"](
            torch.cat((self.posterior.view(*self.posterior.shape[:-2], -1), self.recurrent_state), -1)
        )
        # calc reward/value dists and predictions
        if self.is_vfd:
            decomposed_reward_dists = {k: TwoHotEncodingDistribution(v, dims=1) for k, v in reward_logits.items()}
            decomposed_value_dists = {k: TwoHotEncodingDistribution(v, dims=1) for k, v in value_logits.items()}
            ### Get the "accuracy" from the real rewards and distributions
            for rew_key, rew_dist in decomposed_reward_dists.items():
                self.predicted_rewards[rew_key].append(rew_dist.mean.item())
            ### Get the "accuracy" from the real values and distributions
            for rew_key, val_dist in decomposed_value_dists.items():
                self.predicted_values[rew_key].append(val_dist.mean.item())
        else:
            reward_dist = TwoHotEncodingDistribution(reward_logits, dims=1)
            self.predicted_rewards["original_rewards"].append(reward_dist.mean.item())
            value_dist = TwoHotEncodingDistribution(value_logits, dims=1)
            self.predicted_values["original_rewards"].append(value_dist.mean.item())

    def get_results(self):
        # init return dict
        acc_avg = {}
        # get the differences b/w the rewards and predicted rewards
        for rew_key in self.predicted_rewards:
            difference = np.abs(np.array(self.rewards[rew_key]) - np.array(self.predicted_rewards[rew_key]))
            acc_avg[f"{rew_key}_avg"] = np.mean(np.abs(self.rewards[rew_key]))
            acc_avg[f"{rew_key}_diff_avg"] = np.mean(difference)
            acc_avg[f"{rew_key}_diff_std"] = np.std(difference)

        # calculate the actual values
        values = self._calculate_values()
        # get the differences b/w the values and predicted values
        for rew_key in self.predicted_values:
            difference = np.abs(np.array(values[rew_key]) - np.array(self.predicted_values[rew_key]))
            acc_avg[f"{rew_key}_value_avg"] = np.mean(np.abs(values[rew_key]))
            acc_avg[f"{rew_key}_value_diff_avg"] = np.mean(difference)
            acc_avg[f"{rew_key}_value_diff_std"] = np.std(difference)

        return acc_avg

    def reset(self):
        self.posterior = torch.zeros(
            1, 1, self.cfg.algo.world_model.stochastic_size, self.cfg.algo.world_model.discrete_size
        )
        self.recurrent_state = torch.zeros(1, 1, self.cfg.algo.world_model.recurrent_model.recurrent_state_size)
        self.is_first = True
        self.rewards = {k: [] for k in self.reward_names}
        self.predicted_rewards = {k: [] for k in self.reward_names}
        self.predicted_values = {k: [] for k in self.reward_names}
        if not self.is_vfd:
            self.rewards.update({"original_rewards": []})
            self.predicted_rewards.update({"original_rewards": []})
            self.predicted_values.update({"original_rewards": []})
        self.len = 0

    def _calculate_values(self) -> Dict[str, List]:
        """Calculates the values for each step of the episode.[]

        Returns:
            Dict[Tensor]: dictionary of real values for an episode calculated from self.rewards
        """

        values = {k: [] for k in self.predicted_values}

        # do calculations
        for i in range(self.len):
            discount = torch.cumprod(torch.ones((self.len - i,)) * self.cfg.algo.gamma, dim=0) / self.cfg.algo.gamma
            for rew_key, rewards in self.rewards.items():
                if rew_key not in values:
                    continue
                # # calc undiscounted returns
                # undisc_returns = torch.flip(torch.cumsum(reversed(rewards[i:]), dim=0), dims=(0,))
                # # calc discounted returns
                # returns = discount * undisc_returns

                # sum the discounted rewards to get value for this time step
                values[rew_key].append(torch.sum(discount * torch.Tensor(rewards[i:])).item())

        # last value is zero since episode is over
        for val_key in values:
            values[val_key][-1] = 0

        return values

class FourRoomsSuccessReward(EpisodeMetric):
    """
    Class responsible for the calculation of a successful landing in the Four Room environment.

    Args:
        name (str): The name of the metric for storage
    """

    def __init__(self, cfg, name, **kwargs):
        super().__init__(cfg, name, **kwargs)
        self.is_success = False

    def process(self, fabric, models, player, env, obs, actions, reward, done, info, **kwargs):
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
                if "original_reward" in reward:
                    reward = reward["original_reward"]
                else:
                    reward = sum(reward.values())  # TODO: degub for VFD

            self.is_success = reward == 3

    def get_results(self):
        return self.is_success

    def reset(self):
        self.is_success = False


class Losses(EpisodeMetric):
    """
    Class responsible for calculation of reward model loss for an evaluation episode.

    Args:
        name (str): The name of the metric for storage
    """

    def __init__(self, cfg, name, **kwargs):
        super().__init__(cfg, name, **kwargs)

        if len(cfg.cnn_keys.encoder) > 0:
            self.obs_key = cfg.cnn_keys.encoder[0]
        else:
            self.obs_key = 'obs'

        self.losses_dict = {}
        self.data = {
            self.obs_key: None,
            "actions": None,
            "rewards": None,
            "dones" : None,
            "is_first": None
        }
        self.reward_components = list(cfg.env["component_reward_config"]) if "component_reward_config" in cfg.env else []
        for reward_component in self.reward_components:
            self.data[reward_component] = None
        self.cfg = cfg

    def reset(self):
        self.losses_dict = {}
        self.data = {
            self.obs_key: None,
            "actions": None,
            "rewards": None,
            "dones" : None,
            "is_first": None
        }
        for reward_component in self.reward_components:
            self.data[reward_component] = None

    def process(self, fabric, models, player, env, obs, actions, reward, done, info, **kwargs):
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
        obs = obs[self.obs_key].unsqueeze(0)
        device = obs.device
        # actions = torch.Tensor(actions).unsqueeze(0).unsqueeze(0).to(device)
        actions = torch.Tensor(actions).unsqueeze(0).to(device)
        rewards = torch.Tensor([reward]).unsqueeze(0).unsqueeze(0).unsqueeze(0).to(device)
        is_first = torch.Tensor([0.0]).unsqueeze(0).unsqueeze(0).unsqueeze(0).to(device)
        dones = torch.Tensor([done]).unsqueeze(0).unsqueeze(0).unsqueeze(0).to(device)

        if self.data[self.obs_key] is None:
            # first step, assign tensors
            is_first = torch.Tensor([1.0]).unsqueeze(0).unsqueeze(0).unsqueeze(0).to(device)
            self.data[self.obs_key] = obs
            self.data['actions'] = actions
            self.data['rewards'] = rewards
            self.data['is_first'] = is_first
            self.data['dones'] = dones

            for reward_component in self.reward_components:
                assert reward_component in info, f"{reward_component} is not in info dict returned from env.step()"
                reward_value = info[reward_component]
                self.data[reward_component] = torch.Tensor([reward_value]).unsqueeze(0).unsqueeze(0).unsqueeze(0).to(device)
        else:
            # concatenate tensors to build trajectory
            trajectory_dim = 1  # the 'sequence length' dimension
            self.data[self.obs_key] = torch.cat((self.data[self.obs_key], obs), dim=trajectory_dim)
            self.data['actions'] = torch.cat((self.data['actions'], actions), dim=trajectory_dim)
            self.data['rewards'] = torch.cat((self.data['rewards'], rewards), dim=trajectory_dim)
            self.data['is_first'] = torch.cat((self.data['is_first'], is_first), dim=trajectory_dim)
            self.data['dones'] = torch.cat((self.data['dones'], dones), dim=trajectory_dim)

            for reward_component in self.reward_components:
                assert reward_component in info, f"{reward_component} is not in info dict returned from env.step()"
                reward_value = info[reward_component]
                self.data[reward_component] = torch.cat((self.data[reward_component], torch.Tensor([reward_value]).unsqueeze(0).unsqueeze(0).unsqueeze(0).to(device)), dim=trajectory_dim)

        # calculate losses for the episode
        if done:
            action_space = env.action_space
            # observation_space = envs.single_observation_space
            is_continuous = isinstance(action_space, gym.spaces.Box)
            is_multidiscrete = isinstance(action_space, gym.spaces.MultiDiscrete)
            actions_dim = (
                action_space.shape
                if is_continuous
                else (action_space.nvec.tolist() if is_multidiscrete else [action_space.n])
            )
            self._post_process(self.cfg, fabric, models, is_continuous, actions_dim)

    def get_results(self):
        return self.losses_dict

    def _post_process(self, cfg, fabric, models, is_continuous, actions_dim):
        """
        Use the collected evaluation episode trajectory to calculate the loss.

        _extended_summary_
        """
        # TODO: BETTER WAY TO AVOID DUPLICATE CODE?
        if cfg.action_strategy['class_name'] in ("UpdatedMPPI", "MPPI", "FastMPPI") or re.search('mppi', cfg.action_strategy['class_name'], re.IGNORECASE):
            self.data['actions'] = self.data['actions'].view((self.data['actions'].shape[0], self.data['actions'].shape[1], 1, self.data['actions'].shape[2]))
        data = TensorDict(self.data, batch_size=self.data[self.obs_key].shape[0:3]).view(self.data[self.obs_key].shape[1], self.data[self.obs_key].shape[2])
        world_model = models["world_model"]
        actor = models["actor"]
        critic = models["critic"]
        target_critic = models["target_critic"]
        moments = Moments(fabric, max_=1.0)

        batch_size = self.data[self.obs_key].shape[2]
        sequence_length = self.data[self.obs_key].shape[1]

        validate_args = cfg.distribution.validate_args
        recurrent_state_size = cfg.algo.world_model.recurrent_model.recurrent_state_size
        stochastic_size = cfg.algo.world_model.stochastic_size
        discrete_size = cfg.algo.world_model.discrete_size
        device = fabric.device
        batch_obs = {k: data[k] / 255.0 for k in cfg.cnn_keys.encoder}
        batch_obs.update({k: data[k] for k in cfg.mlp_keys.encoder})
        data["is_first"][0, :] = torch.tensor([1.0], device=fabric.device).expand_as(
            data["is_first"][0, :]
        )  # this line changes 0s to 1s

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
                posterior,
                recurrent_state,
                batch_actions[i : i + 1],
                embedded_obs[i : i + 1],
                data["is_first"][i : i + 1],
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
            k: MSEDistribution(reconstructed_obs[k], dims=len(reconstructed_obs[k].shape[2:]))
            for k in cfg.cnn_keys.decoder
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
            decomposed_pr = {k: TwoHotEncodingDistribution(v, dims=1) for k, v in decomposed_logits.items()}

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
            reward_dict = {"original_rewards": data["rewards"]}
            reward_dict.update({k: data[k] for k in cfg.env.component_reward_config})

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
            cont_bernoulli = Bernoulli(
                logits=world_model.continue_model(imagined_trajectories), validate_args=validate_args
            )
            # get the eps value for the specific logits dtype
            cont_eps = torch.finfo(cont_bernoulli.logits.dtype).eps
            # change any value between -eps to eps in logits to eps
            cont_bernoulli.logits = torch.where(
                (cont_bernoulli.logits < -cont_eps) | (cont_bernoulli.logits > cont_eps),
                cont_bernoulli.logits,
                cont_eps,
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
                )
                for k, predicted_value in decomposed_predicted_values.items()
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
            decomposed_baselines_dict = {k: v[:-1] for k, v in decomposed_predicted_values.items()}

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
            decomposed_qv_dist_dict = {k: TwoHotEncodingDistribution(v, dims=1) for k, v in decomposed_qv.items()}
            decomposed_predicted_target_values_dict = {
                k: TwoHotEncodingDistribution(v, dims=1).mean for k, v in decomposed_predicted_target_values.items()
            }

            # Critic optimization. Eq. 10 in the paper
            value_loss_dict = {
                k: -decomposed_qv_dist_dict[k].log_prob(lambda_values.detach())
                for k, lambda_values in decomposed_lambda_values_dict.items()
            }
            value_loss_dict = {
                k: value_loss - decomposed_qv_dist_dict[k].log_prob(decomposed_predicted_target_values_dict[k].detach())
                for k, value_loss in value_loss_dict.items()
            }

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
                "continue_loss": continue_loss.item(),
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
                "continue_loss": continue_loss.item(),
            }


class VisualizePlan(EpisodeMetric):
    """
    Class responsible for visualizing DreamerV3 projected trajectories of an evaluation episode.

    Args:
        name (str): The name of the metric for storage
    """
    def __init__(self, cfg, name, **kwargs):
        super().__init__(cfg, name, **kwargs)
        self.imagined_trajectories = []

    def process(self, fabric, models, player, env, obs, actions, reward, done, info, **kwargs):
        self.imagined_trajectories.append(player.action_strategy.get_visualization_data())

    def get_results(self):
        return self.imagined_trajectories

    def reset(self):
        self.imagined_trajectories = []


class VisualizeTrajectory(EpisodeMetric):
    """
    Class responsible for storing the state of each timestep in an evaluation episode, for later comparison to imagined trajectories.

    Args:
        name (str): The name of the metric for storage
    """
    def __init__(self, cfg, name, **kwargs):
        super().__init__(cfg, name, **kwargs)
        self.trajectory = []
        self.reward_components = list(cfg.env["component_reward_config"]) if "component_reward_config" in cfg.env else []
        if cfg.env.id == "mo-lunar-lander-continuous-v2":
            self.reward_components.append("original_reward")

    def process(self, fabric, models, player, env, obs, actions, reward, done, info, **kwargs):
        # self.imagined_trajectories.append(player.action_strategy.get_visualization_data())
        """Get the observations, actions, rewards, and values at the current timestep"""
        # TODO: fix current hack to get critic model from action_strategy (cannot rely on action strat to have critic)
        values = player.action_strategy.critic(torch.cat((player.stochastic_state, player.recurrent_state), -1))
        values = {
            k: TwoHotEncodingDistribution(v.to('cpu'), dims=1).mean for k, v in values.items()
        }
        rewards = {key:info[key] for key in self.reward_components}
        rewards = {k:torch.Tensor([value]).unsqueeze(0).unsqueeze(0) for k,value in rewards.items()}
        obs_key = 'obs'
        if 'obs' not in obs and 'rgb' in obs:
            obs_key = 'rgb'
        step_data = {
            "obs": obs[obs_key].to('cpu'),
            "actions": torch.from_numpy(actions).unsqueeze(0),
            "rewards": rewards,
            "values": values,
        }
        self.trajectory.append(step_data)

    def get_results(self):
        return self.trajectory

    def reset(self):
        self.trajectory = []


# inspection metrics
class InspectedPoints(EpisodeMetric):
    """
    Class responsible for the calculation of cumulative scalar reward of an evaluation episode.

    Args:
        name (str): The name of the metric for storage
    """

    def __init__(self, cfg, name, **kwargs):
        super().__init__(cfg, name, **kwargs)
        self.points = 0

    def process(self, fabric, models, player, env, obs, actions, reward, done, info, **kwargs):
        """
        Method responsible for the collection and processing of evaluation episode data.

        Args:
            player (_type_): _description_
            env (_type_): _description_
            obs (_type_): _description_
            actions (_type_): _description_
            done (function): _description_
        """
        unwrapped_env = env.env.env.env.corl_ma_env
        inspected_points = unwrapped_env.state.inspection_points_map['chief'].points_inspected_dict
        curr_points = sum(isinstance(value, str) for value in inspected_points.values())
        self.points = curr_points

    def get_results(self):
        return self.points

    def reset(self):
        self.points = 0


class InspectionSuccess(EpisodeMetric):
    """
    Class responsible for the calculation of a successful landing in the inspection translation environment.

    Args:
        name (str): The name of the metric for storage
    """

    def __init__(self, cfg, name, **kwargs):
        super().__init__(cfg, name, **kwargs)
        self.is_success = False

    def process(self, fabric, models, player, env, obs, actions, reward, done, info, **kwargs):
        """
        Method responsible for the collection and processing of evaluation episode data.

        Args:
            player (_type_): _description_
            env (_type_): _description_
            obs (_type_): _description_
            actions (_type_): _description_
            done (function): _description_
        """
        unwrapped_env = env.env.env.env.corl_ma_env
        inspected_points = unwrapped_env.state.inspection_points_map['chief'].points_inspected_dict
        all_points_inspected = all(isinstance(value, str) for value in inspected_points.values())
        self.is_success = all_points_inspected

    def get_results(self):
        return self.is_success

    def reset(self):
        self.is_success = False


class DeltaV(EpisodeMetric):
    """
    Class responsible for the calculation of deltaV used by deputy in inspection envs.

    Args:
        name (str): The name of the metric for storage
    """

    def __init__(self, cfg, name, **kwargs):
        super().__init__(cfg, name, **kwargs)
        self.arr = 0.0

    def process(self, fabric, models, player, env, obs, actions, reward, done, info, **kwargs):
        """
        Method responsible for the collection and processing of evaluation episode data.

        Args:
            player (_type_): _description_
            env (_type_): _description_
            obs (_type_): _description_
            actions (_type_): _description_
            done (function): _description_
        """
        # get actions
        # calculate deltaV for each
        # add to arr total
        step_arr = np.sum(np.abs(actions)) / 12 * 10  # TODO: HARDCODED
        self.arr += step_arr

    def get_results(self):
        return self.arr

    def reset(self):
        self.arr = 0.0


class CorlDoneStatus(EpisodeMetric):
    """
    Class responsible for the calculation of deltaV used by deputy in inspection envs.

    Args:
        name (str): The name of the metric for storage
    """

    def __init__(self, cfg, name, **kwargs):
        super().__init__(cfg, name, **kwargs)
        self.done_status = None

    def process(self, fabric, models, player, env, obs, actions, reward, done, info, **kwargs):
        """
        Method responsible for the collection and processing of evaluation episode data.

        Args:
            player (_type_): _description_
            env (_type_): _description_
            obs (_type_): _description_
            actions (_type_): _description_
            done (function): _description_
        """
        # grab done function outputs

        done_info = env.unwrapped.corl_ma_env._done_info
        for done_func, status in done_info['blue0'].items():
            if status:
                self.done_status = done_func

    def get_results(self):
        return self.done_status

    def reset(self):
        self.done_status = None


class GymInspectedPoints(EpisodeMetric):
    """
    Class responsible for the calculation of cumulative scalar reward of an evaluation episode.

    Args:
        name (str): The name of the metric for storage
    """

    def __init__(self, cfg, name, **kwargs):
        super().__init__(cfg, name, **kwargs)
        self.points = 0

    def process(self, fabric, models, player, env, obs, actions, reward, done, info, **kwargs):
        """
        Method responsible for the collection and processing of evaluation episode data.

        Args:
            player (_type_): _description_
            env (_type_): _description_
            obs (_type_): _description_
            actions (_type_): _description_
            done (function): _description_
        """
        # self.points = env.unwrapped.last_num_points_inspected
        self.points = env.unwrapped.chief.inspection_points.get_num_points_inspected()

    def get_results(self):
        return self.points

    def reset(self):
        self.points = 0


class InspectionGymSuccess(EpisodeMetric):
    """
    Class responsible for the calculation of a successful landing in the inspection translation environment.

    Args:
        name (str): The name of the metric for storage
    """

    def __init__(self, cfg, name, **kwargs):
        super().__init__(cfg, name, **kwargs)
        self.is_success = False

    def process(self, fabric, models, player, env, obs, actions, reward, done, info, **kwargs):
        """
        Method responsible for the collection and processing of evaluation episode data.

        Args:
            player (_type_): _description_
            env (_type_): _description_
            obs (_type_): _description_
            actions (_type_): _description_
            done (function): _description_
        """
        info_dict = env.unwrapped._get_info()
        self.done_status = info_dict['status']
        self.is_success = True if self.done_status == "Success" else False

    def get_results(self):
        return self.is_success

    def reset(self):
        self.is_success = False


class InspectionGymDoneStatus(EpisodeMetric):
    """
    Class responsible for the calculation of deltaV used by deputy in inspection envs.

    Args:
        name (str): The name of the metric for storage
    """

    def __init__(self, cfg, name, **kwargs):
        super().__init__(cfg, name, **kwargs)
        self.done_status = None

    def process(self, fabric, models, player, env, obs, actions, reward, done, info, **kwargs):
        """
        Method responsible for the collection and processing of evaluation episode data.

        Args:
            player (_type_): _description_
            env (_type_): _description_
            obs (_type_): _description_
            actions (_type_): _description_
            done (function): _description_
        """
        # grab done function outputs

        info_dict = env.unwrapped._get_info()
        self.done_status = info_dict['status']

    def get_results(self):
        return self.done_status

    def reset(self):
        self.done_status = None


# DV3 metrics

class DV3ComponentRewards(EpisodeMetric):
    """
    Class that provides a dictionary of the component rewards for an episode.

    Args:
        cfg (dict): run configuration
        name (str): The name of the metric for storage
    """

    def __init__(self, cfg, name, **kwargs):
        super().__init__(cfg, name, **kwargs)

        assert "component_reward_config" in cfg.env, 'No "component_reward_config" in env config.'

        self.reward_names = list(cfg.env["component_reward_config"])
        # self.component_rewards = {k: 0.0 for k in self.reward_names}
        # self.component_rewards = {k[:-7]: 0.0 for k in self.reward_names}
        self.component_rewards = None

    def process(self, fabric, models, player, env, obs, actions, reward, done, info, **kwargs):
        info_reward_components = info['reward_components']
        if self.component_rewards is None:
            self.component_rewards = {k: 0.0 for k in info_reward_components.keys()}
        for rew in self.component_rewards:
            self.component_rewards[rew] += info_reward_components[rew]

    def get_results(self):
        return self.component_rewards

    def reset(self):
        # self.component_rewards = {k: 0.0 for k in self.reward_names}
        self.component_rewards = None


class DV3PredictionAccuracy(EpisodeMetric):
    """
    Class that provides the average accuracy for reward and value predictions for a Dreamer V3 or
    Dreamer VFD agent.

    Args:
        cfg (dict): run configuration
        name (str): The name of the metric for storage
    """

    def __init__(self, cfg, name, **kwargs):
        super().__init__(cfg, name, **kwargs)

        self.cfg = cfg

        self.is_vfd = "component_reward_config" in cfg.env
        # just for DV3
        self.is_vfd = False

        self.reward_names = list(self.cfg.env["component_reward_config"]) if self.is_vfd else []

        # to store real rewards
        self.rewards = {k: [] for k in self.reward_names}
        # to store predicted rewards
        self.predicted_rewards = {k: [] for k in self.reward_names}
        # to store predicted values
        self.predicted_values = {k: [] for k in self.reward_names}

        if not self.is_vfd:
            self.rewards.update({"original_rewards": []})
            self.predicted_rewards.update({"original_rewards": []})
            self.predicted_values.update({"original_rewards": []})

        # init vars used for reward prediction calculations
        self.posterior = torch.zeros(1, 1, cfg.algo.world_model.stochastic_size, cfg.algo.world_model.discrete_size)
        self.recurrent_state = torch.zeros(1, 1, cfg.algo.world_model.recurrent_model.recurrent_state_size)
        self.is_first = True
        self.len = 0

    def process(self, fabric, models, player, env, obs, actions, reward, done, info, **kwargs):
        """Predict the component rewards from the reward model"""
        # increment len
        self.len += 1
        ### Add the real rewards from the env
        for rew in self.rewards:
            # get components from info, if 'original_reward' not in info, use the reward arg
            # assumes all components WILL BE in info and only 'original_reward' may not
            self.rewards[rew].append(info.get(rew, reward))

        ### Calculate the reward prediction distributions
        # get the embedded obs, from the encoder
        embedded_obs = models["world_model"].encoder(obs)
        device = embedded_obs.device

        # calculate the new recurrent_state and posterior
        if not self.cfg.action_strategy is None:
            if self.cfg.action_strategy['class_name'] in ("UpdatedMPPI", "MPPI", "FastMPPI") or re.search('mppi', self.cfg.action_strategy['class_name'], re.IGNORECASE):
                actions = torch.tensor(actions).unsqueeze(0)
        self.recurrent_state, self.posterior, _, _, _ = models["world_model"].rssm.dynamic(
            self.posterior.to(device),
            self.recurrent_state.to(device),
            torch.Tensor(actions).to(device),
            embedded_obs,
            self.is_first,
        )
        self.is_first = False
        # calculate reward/value logits (dict if vfd, tensor if V3)
        reward_logits = models["world_model"].reward_model(
            torch.cat((self.posterior.view(*self.posterior.shape[:-2], -1), self.recurrent_state), -1)
        )
        value_logits = models["critic"](
            torch.cat((self.posterior.view(*self.posterior.shape[:-2], -1), self.recurrent_state), -1)
        )
        # calc reward/value dists and predictions
        if self.is_vfd:
            decomposed_reward_dists = {k: TwoHotEncodingDistribution(v, dims=1) for k, v in reward_logits.items()}
            decomposed_value_dists = {k: TwoHotEncodingDistribution(v, dims=1) for k, v in value_logits.items()}
            ### Get the "accuracy" from the real rewards and distributions
            for rew_key, rew_dist in decomposed_reward_dists.items():
                self.predicted_rewards[rew_key].append(rew_dist.mean.item())
            ### Get the "accuracy" from the real values and distributions
            for rew_key, val_dist in decomposed_value_dists.items():
                self.predicted_values[rew_key].append(val_dist.mean.item())
        else:
            reward_dist = TwoHotEncodingDistribution(reward_logits, dims=1)
            self.predicted_rewards["original_rewards"].append(reward_dist.mean.item())
            value_dist = TwoHotEncodingDistribution(value_logits, dims=1)
            self.predicted_values["original_rewards"].append(value_dist.mean.item())

    def get_results(self):
        # init return dict
        acc_avg = {}
        # get the differences b/w the rewards and predicted rewards
        for rew_key in self.predicted_rewards:
            difference = np.abs(np.array(self.rewards[rew_key]) - np.array(self.predicted_rewards[rew_key]))
            acc_avg[f"{rew_key}_avg"] = np.mean(np.abs(self.rewards[rew_key]))
            acc_avg[f"{rew_key}_diff_avg"] = np.mean(difference)
            acc_avg[f"{rew_key}_diff_std"] = np.std(difference)

        # calculate the actual values
        values = self._calculate_values()
        # get the differences b/w the values and predicted values
        for rew_key in self.predicted_values:
            difference = np.abs(np.array(values[rew_key]) - np.array(self.predicted_values[rew_key]))
            acc_avg[f"{rew_key}_value_avg"] = np.mean(np.abs(values[rew_key]))
            acc_avg[f"{rew_key}_value_diff_avg"] = np.mean(difference)
            acc_avg[f"{rew_key}_value_diff_std"] = np.std(difference)

        return acc_avg

    def reset(self):
        self.posterior = torch.zeros(
            1, 1, self.cfg.algo.world_model.stochastic_size, self.cfg.algo.world_model.discrete_size
        )
        self.recurrent_state = torch.zeros(1, 1, self.cfg.algo.world_model.recurrent_model.recurrent_state_size)
        self.is_first = True
        self.rewards = {k: [] for k in self.reward_names}
        self.predicted_rewards = {k: [] for k in self.reward_names}
        self.predicted_values = {k: [] for k in self.reward_names}
        if not self.is_vfd:
            self.rewards.update({"original_rewards": []})
            self.predicted_rewards.update({"original_rewards": []})
            self.predicted_values.update({"original_rewards": []})
        self.len = 0

    def _calculate_values(self) -> Dict[str, List]:
        """Calculates the values for each step of the episode.[]

        Returns:
            Dict[Tensor]: dictionary of real values for an episode calculated from self.rewards
        """

        values = {k: [] for k in self.predicted_values}

        # do calculations
        for i in range(self.len):
            discount = torch.cumprod(torch.ones((self.len - i,)) * self.cfg.algo.gamma, dim=0) / self.cfg.algo.gamma
            for rew_key, rewards in self.rewards.items():
                if rew_key not in values:
                    continue
                # # calc undiscounted returns
                # undisc_returns = torch.flip(torch.cumsum(reversed(rewards[i:]), dim=0), dims=(0,))
                # # calc discounted returns
                # returns = discount * undisc_returns

                # sum the discounted rewards to get value for this time step
                values[rew_key].append(torch.sum(discount * torch.Tensor(rewards[i:])).item())

        # last value is zero since episode is over
        for val_key in values:
            values[val_key][-1] = 0

        return values

class DV3Losses(EpisodeMetric):
    """
    Class responsible for calculation of reward model loss for an evaluation episode.

    Args:
        name (str): The name of the metric for storage
    """

    def __init__(self, cfg, name, **kwargs):
        super().__init__(cfg, name, **kwargs)

        if len(cfg.cnn_keys.encoder) > 0:
            self.obs_key = cfg.cnn_keys.encoder[0]
        else:
            self.obs_key = 'obs'

        self.losses_dict = {}
        self.data = {
            self.obs_key: None,
            "actions": None,
            "rewards": None,
            "dones" : None,
            "is_first": None
        }
        self.reward_components = list(cfg.env["component_reward_config"]) if "component_reward_config" in cfg.env else []
        # for reward_component in self.reward_components:
        #     self.data[reward_component] = None
        self.cfg = cfg

    def reset(self):
        self.losses_dict = {}
        self.data = {
            self.obs_key: None,
            "actions": None,
            "rewards": None,
            "dones" : None,
            "is_first": None
        }
        # for reward_component in self.reward_components:
        #     self.data[reward_component] = None

    def process(self, fabric, models, player, env, obs, actions, reward, done, info, **kwargs):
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
        obs = obs[self.obs_key].unsqueeze(0)
        device = obs.device
        # actions = torch.Tensor(actions).unsqueeze(0).unsqueeze(0).to(device)
        actions = torch.Tensor(actions).unsqueeze(0).to(device)
        rewards = torch.Tensor([reward]).unsqueeze(0).unsqueeze(0).unsqueeze(0).to(device)
        is_first = torch.Tensor([0.0]).unsqueeze(0).unsqueeze(0).unsqueeze(0).to(device)
        dones = torch.Tensor([done]).unsqueeze(0).unsqueeze(0).unsqueeze(0).to(device)

        info_reward_comps = info['reward_components']
        self.reward_components = list(info['reward_components'].keys())

        if self.data[self.obs_key] is None:
            # first step, assign tensors
            is_first = torch.Tensor([1.0]).unsqueeze(0).unsqueeze(0).unsqueeze(0).to(device)
            self.data[self.obs_key] = obs
            self.data['actions'] = actions
            self.data['rewards'] = rewards
            self.data['is_first'] = is_first
            self.data['dones'] = dones

            for reward_component in self.reward_components:
                assert reward_component in info_reward_comps, f"{reward_component} is not in info dict returned from env.step()"
                reward_value = info_reward_comps[reward_component]
                self.data[reward_component] = torch.Tensor([reward_value]).unsqueeze(0).unsqueeze(0).unsqueeze(0).to(device)
        else:
            # concatenate tensors to build trajectory
            trajectory_dim = 1  # the 'sequence length' dimension
            self.data[self.obs_key] = torch.cat((self.data[self.obs_key], obs), dim=trajectory_dim)
            self.data['actions'] = torch.cat((self.data['actions'], actions), dim=trajectory_dim)
            self.data['rewards'] = torch.cat((self.data['rewards'], rewards), dim=trajectory_dim)
            self.data['is_first'] = torch.cat((self.data['is_first'], is_first), dim=trajectory_dim)
            self.data['dones'] = torch.cat((self.data['dones'], dones), dim=trajectory_dim)

            for reward_component in self.reward_components:
                assert reward_component in info_reward_comps, f"{reward_component} is not in info dict returned from env.step()"
                reward_value = info_reward_comps[reward_component]
                self.data[reward_component] = torch.cat((self.data[reward_component], torch.Tensor([reward_value]).unsqueeze(0).unsqueeze(0).unsqueeze(0).to(device)), dim=trajectory_dim)

        # calculate losses for the episode
        if done:
            action_space = env.action_space
            # observation_space = envs.single_observation_space
            is_continuous = isinstance(action_space, gym.spaces.Box)
            is_multidiscrete = isinstance(action_space, gym.spaces.MultiDiscrete)
            actions_dim = (
                action_space.shape
                if is_continuous
                else (action_space.nvec.tolist() if is_multidiscrete else [action_space.n])
            )
            self._post_process(self.cfg, fabric, models, is_continuous, actions_dim)

    def get_results(self):
        return self.losses_dict

    def _post_process(self, cfg, fabric, models, is_continuous, actions_dim):
        """
        Use the collected evaluation episode trajectory to calculate the loss.

        _extended_summary_
        """
        # TODO: BETTER WAY TO AVOID DUPLICATE CODE?
        if cfg.action_strategy['class_name'] in ("UpdatedMPPI", "MPPI", "FastMPPI") or re.search('mppi', cfg.action_strategy['class_name'], re.IGNORECASE):
            self.data['actions'] = self.data['actions'].view((self.data['actions'].shape[0], self.data['actions'].shape[1], 1, self.data['actions'].shape[2]))
        data = TensorDict(self.data, batch_size=self.data[self.obs_key].shape[0:3]).view(self.data[self.obs_key].shape[1], self.data[self.obs_key].shape[2])
        world_model = models["world_model"]
        actor = models["actor"]
        critic = models["critic"]
        target_critic = models["target_critic"]
        moments = Moments(fabric, max_=1.0)

        batch_size = self.data[self.obs_key].shape[2]
        sequence_length = self.data[self.obs_key].shape[1]

        validate_args = cfg.distribution.validate_args
        recurrent_state_size = cfg.algo.world_model.recurrent_model.recurrent_state_size
        stochastic_size = cfg.algo.world_model.stochastic_size
        discrete_size = cfg.algo.world_model.discrete_size
        device = fabric.device
        batch_obs = {k: data[k] / 255.0 for k in cfg.cnn_keys.encoder}
        batch_obs.update({k: data[k] for k in cfg.mlp_keys.encoder})
        data["is_first"][0, :] = torch.tensor([1.0], device=fabric.device).expand_as(
            data["is_first"][0, :]
        )  # this line changes 0s to 1s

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
                posterior,
                recurrent_state,
                batch_actions[i : i + 1],
                embedded_obs[i : i + 1],
                data["is_first"][i : i + 1],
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
            k: MSEDistribution(reconstructed_obs[k], dims=len(reconstructed_obs[k].shape[2:]))
            for k in cfg.cnn_keys.decoder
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
            decomposed_pr = {k: TwoHotEncodingDistribution(v, dims=1) for k, v in decomposed_logits.items()}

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
            reward_dict = {"original_rewards": data["rewards"]}
            reward_dict.update({k: data[k] for k in cfg.env.component_reward_config})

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
            cont_bernoulli = Bernoulli(
                logits=world_model.continue_model(imagined_trajectories), validate_args=validate_args
            )
            # get the eps value for the specific logits dtype
            cont_eps = torch.finfo(cont_bernoulli.logits.dtype).eps
            # change any value between -eps to eps in logits to eps
            cont_bernoulli.logits = torch.where(
                (cont_bernoulli.logits < -cont_eps) | (cont_bernoulli.logits > cont_eps),
                cont_bernoulli.logits,
                cont_eps,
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
                )
                for k, predicted_value in decomposed_predicted_values.items()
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
            decomposed_baselines_dict = {k: v[:-1] for k, v in decomposed_predicted_values.items()}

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
            decomposed_qv_dist_dict = {k: TwoHotEncodingDistribution(v, dims=1) for k, v in decomposed_qv.items()}
            decomposed_predicted_target_values_dict = {
                k: TwoHotEncodingDistribution(v, dims=1).mean for k, v in decomposed_predicted_target_values.items()
            }

            # Critic optimization. Eq. 10 in the paper
            value_loss_dict = {
                k: -decomposed_qv_dist_dict[k].log_prob(lambda_values.detach())
                for k, lambda_values in decomposed_lambda_values_dict.items()
            }
            value_loss_dict = {
                k: value_loss - decomposed_qv_dist_dict[k].log_prob(decomposed_predicted_target_values_dict[k].detach())
                for k, value_loss in value_loss_dict.items()
            }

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
                "continue_loss": continue_loss.item(),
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
                "continue_loss": continue_loss.item(),
            }
