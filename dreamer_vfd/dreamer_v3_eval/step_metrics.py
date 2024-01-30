"""Module for all tree search eval metrics"""
import abc
from typing import List, Union, Dict

import torch
from sheeprl.utils.distribution import TwoHotEncodingDistribution

from dreamer_vfd.dreamer_v3_eval.metrics import EpisodeMetric


class StepMetric(EpisodeMetric):
    """
    Class to define basic template for StepMetric class. This differs from
    the normal metric in that it reports data for every step.
    """

    @abc.abstractmethod
    def get_results(
        self,
    ) -> Union[List[Union[float, str]], Dict[str, List[Union[float, str]]]]:
        """
        get_results Method responsible for returning the desired metric data. Granularity
        is per step, rather than per episode.

        Returns:
            Union[List[Union[float, str]], Dict[str, List[Union[float, str]]]]: episode's
            step data. Each index of list is a step.
        """


class RewardValueMetric(StepMetric):
    """Metric to keep track of each actual reward and predicted
    reward at each step in an episode.
    """

    def __init__(self, cfg, name, **kwargs):
        super().__init__(cfg, name, **kwargs)

        self.cfg = cfg

        self.is_vfd = "component_reward_config" in cfg.env

        self.reward_names = list(self.cfg.env["component_reward_config"]) if self.is_vfd else []

        # to store real rewards
        self.rewards = {k: [] for k in self.reward_names}
        self.rewards.update({"original_rewards": []})
        # to store predicted rewards
        self.predicted_rewards = {k: [] for k in self.reward_names}
        self.predicted_rewards.update({"original_rewards": []})
        # to store predicted values
        self.predicted_values = {k: [] for k in self.reward_names}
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
        results_dict = {}
        # get the differences b/w the rewards and predicted rewards
        for rew_key in self.predicted_rewards:
            results_dict[f"{rew_key}_actual"] = self.rewards[rew_key]
            results_dict[f"{rew_key}_predicted"] = self.predicted_rewards[rew_key]

        # calculate the actual values
        values = self._calculate_values()
        # get the differences b/w the values and predicted values
        for rew_key in self.predicted_values:
            results_dict[f"{rew_key}_value_actual"] = values[rew_key]
            results_dict[f"{rew_key}_value_predicted"] = self.predicted_values[rew_key]

        return results_dict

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

    def reset(self):
        self.posterior = torch.zeros(
            1, 1, self.cfg.algo.world_model.stochastic_size, self.cfg.algo.world_model.discrete_size
        )
        self.recurrent_state = torch.zeros(1, 1, self.cfg.algo.world_model.recurrent_model.recurrent_state_size)
        self.is_first = True
        self.rewards = {k: [] for k in self.reward_names}
        self.rewards.update({"original_rewards": []})
        self.predicted_rewards = {k: [] for k in self.reward_names}
        self.predicted_rewards.update({"original_rewards": []})
        self.predicted_values = {k: [] for k in self.reward_names}
        self.predicted_values.update({"original_rewards": []})
        self.len = 0
