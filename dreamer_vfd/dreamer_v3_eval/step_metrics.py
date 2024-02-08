"""Module for all tree search eval metrics"""
import abc
from random import randint
from typing import List, Union, Dict

import torch
from torch.distributions import Independent, Bernoulli
from sheeprl.utils.distribution import TwoHotEncodingDistribution
from sheeprl.algos.dreamer_v2.utils import compute_stochastic_state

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
        self.posterior = torch.zeros(1, 1, cfg.algo.world_model.stochastic_size * cfg.algo.world_model.discrete_size)
        self.recurrent_state = torch.zeros(1, 1, cfg.algo.world_model.recurrent_model.recurrent_state_size)
        self.len = 0

    def process(self, fabric, models, player, env, obs, actions, reward, done, info, **kwargs):
        """Predict the component rewards from the reward model"""
        ### Add the real rewards from the env
        for rew in self.rewards:
            # get components from info, if 'original_reward' not in info, use the reward arg
            # assumes all components WILL BE in info and only 'original_reward' may not
            self.rewards[rew].append(info.get(rew, reward))

        ### Calculate the reward prediction distributions
        # get the embedded obs, from the encoder
        embedded_obs = models["world_model"].encoder(obs)
        device = embedded_obs.device
        self.recurrent_state = self.recurrent_state.to(embedded_obs)
        self.posterior = self.posterior.to(embedded_obs)

        # calculate the new recurrent_state and posterior
        is_first = self.len == 0
        # self.recurrent_state, self.posterior, _, _, _ = models["world_model"].rssm.dynamic(
        #     self.posterior.to(device),
        #     self.recurrent_state.to(device),
        #     torch.Tensor(actions).to(device),
        #     embedded_obs,
        #     is_first,
        # )
        # handle if is_first
        actions = (1 - is_first) * actions
        self.recurrent_state = (1 - is_first) * self.recurrent_state + is_first * torch.tanh(
            torch.zeros_like(self.recurrent_state)
        )
        # pylint: disable=W0212
        self.posterior = (1 - is_first) * self.posterior + is_first * player.rssm._transition(
            self.recurrent_state, sample_state=False
        )[1].view_as(self.posterior)
        self.recurrent_state = player.rssm.recurrent_model(
            torch.cat((self.posterior, torch.from_numpy(actions).to(device)), -1),
            self.recurrent_state,
        )
        # set the stochastic state and change shape
        stoch_logits, _ = player.rssm._representation(self.recurrent_state, embedded_obs)
        self.posterior = compute_stochastic_state(
            stoch_logits,
            discrete=player.rssm.discrete,
            sample=False,
            validate_args=player.rssm.distribution_cfg.validate_args,
        )
        self.posterior = self.posterior.view(*self.posterior.shape[:-2], -1)

        # calculate reward/value logits (dict if vfd, tensor if V3)
        reward_logits = models["world_model"].reward_model(torch.cat((self.posterior, self.recurrent_state), -1))
        value_logits = models["critic"](torch.cat((self.posterior, self.recurrent_state), -1))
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

        # increment len
        self.len += 1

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
            1, 1, self.cfg.algo.world_model.stochastic_size * self.cfg.algo.world_model.discrete_size
        )
        self.recurrent_state = torch.zeros(1, 1, self.cfg.algo.world_model.recurrent_model.recurrent_state_size)
        self.rewards = {k: [] for k in self.reward_names}
        self.rewards.update({"original_rewards": []})
        self.predicted_rewards = {k: [] for k in self.reward_names}
        self.predicted_rewards.update({"original_rewards": []})
        self.predicted_values = {k: [] for k in self.reward_names}
        self.predicted_values.update({"original_rewards": []})
        self.len = 0


class ImaginationAccuracy(StepMetric):
    """Metric to keep track of each actual reward and predicted
    reward at each step in an episode.
    """

    def __init__(self, cfg, name, **kwargs):
        super().__init__(cfg, name, **kwargs)

        self.cfg = cfg
        self.task = cfg.task if cfg.task != "none" else None

        self.is_vfd = "component_reward_config" in cfg.env

        self.horizon = kwargs.get("horizon", 32)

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
        self.stochastic_states = []
        self.recurrent_states = []
        self.actions = []
        self.is_first = True
        self.len = 0
        self.imagined_indices = []
        self.continues = []
        # models
        self.world_model = None
        self.critic = None
        self.player = None

    def process(self, fabric, models, player, env, obs, actions, reward, done, info, **kwargs):
        """Predict the component rewards from the reward model"""
        # increment len
        self.len += 1
        ### Add the real rewards from the env
        for rew in self.rewards:
            # get components from info, if 'original_reward' not in info, use the reward arg
            # assumes all components WILL BE in info and only 'original_reward' may not
            self.rewards[rew].append(info.get(rew, reward))

        ### Add the actual actions, recurrent state and stochastic state taken in the environment
        # only add them after the first step. The observation and reward we are getting is one
        # step AHEAD of the action and latent state. This means we should calculate the latent
        # state for the last step here, but it is unnecessary since the earliest sample we will
        # get from here is self.horizon before the last step
        if self.len > 1:
            self.actions.append(actions)
            self.recurrent_states.append(player.recurrent_state)
            self.stochastic_states.append(player.stochastic_state)

        ### Add reward model and critic if either is none
        if self.world_model is None:
            self.world_model = models["world_model"]
        if self.critic is None:
            self.critic = models["critic"]
        if self.player is None:
            self.player = player

    def get_results(self):
        # randomly sample a random step between 1 to (last step - horizon)
        # use latent state and ground truth actions to roll out an imagined trajectory
        # also predict at each step
        # bootstrap last reward with value if task is none

        ### get step to sample at
        end_range = self.len - self.horizon
        start_step = randint(0, end_range if end_range > 0 else 1)
        self.imagined_indices = list(range(start_step, start_step + self.horizon))

        # init vars
        rec_state = self.recurrent_states[start_step]
        stoch_state = self.stochastic_states[start_step]
        latent_state = torch.cat((stoch_state, rec_state), -1)

        ### imagination rollout
        for i in self.imagined_indices:
            # calculate continue
            cont_dist = Independent(Bernoulli(logits=self.world_model.continue_model(latent_state)), 1)
            self.continues.append(bool(cont_dist.sample()))

            # calculate predicted reward
            reward_logits = self.world_model.reward_model(latent_state)
            if self.is_vfd:
                decomposed_reward_dists = {k: TwoHotEncodingDistribution(v, dims=1) for k, v in reward_logits.items()}
                ### Get the "accuracy" from the real rewards and distributions
                for rew_key, rew_dist in decomposed_reward_dists.items():
                    self.predicted_rewards[rew_key].append(rew_dist.mean.item())
            else:
                reward_dist = TwoHotEncodingDistribution(reward_logits, dims=1)
                self.predicted_rewards["original_rewards"].append(reward_dist.mean.item())

            # check if we predict the episode is done by the continue
            if not self.continues[-1]:
                break

            ### TODO bootstrap with value if no task and it is the last step

            ### calc next latent state
            # extract action
            action = self.actions[i]
            rec_state = self.player.rssm.recurrent_model(
                torch.cat((stoch_state, torch.from_numpy(action).to(stoch_state)), -1),
                rec_state,
            )
            # pylint: disable=W0212
            stoch_logits, sampled_stoch_state = self.player.rssm._transition(rec_state)
            sampled_stoch_state = sampled_stoch_state.view(
                *sampled_stoch_state.shape[:-2],
                self.player.stochastic_size * self.player.discrete_size,
            )
            stoch_state = compute_stochastic_state(
                stoch_logits,
                discrete=self.player.rssm.discrete,
                sample=False,
                validate_args=self.player.rssm.distribution_cfg.validate_args,
            )
            stoch_state = stoch_state.view(*stoch_state.shape[:-2], -1)
            latent_state = torch.cat((stoch_state, rec_state), -1)

        # return the predicted rewards at the imagined steps and the imagined step indices
        # the data intitially goes into a dictionary, so the length must be the same as the number of
        # steps in an episode so put None for the steps where we did not imagine any data
        imagined_dict = dict()
        arr = [None] * self.len
        arr[self.imagined_indices[0] : self.imagined_indices[-1]] = self.continues
        for rew_key in self.predicted_rewards:
            arr = [None] * self.len
            arr[self.imagined_indices[0] : self.imagined_indices[-1]] = self.predicted_rewards[rew_key]
            imagined_dict[f"{rew_key}_imagined_reward"] = arr
        # df = pd.DataFrame(imagined_dict)
        # df = df[df["col1", "col2", ...].notnull()] to filter out nan values for graphing
        return imagined_dict

    def reset(self):
        self.stochastic_states = []
        self.recurrent_states = []
        self.actions = []
        self.rewards = {k: [] for k in self.reward_names}
        self.rewards.update({"original_rewards": []})
        self.predicted_rewards = {k: [] for k in self.reward_names}
        self.predicted_rewards.update({"original_rewards": []})
        self.predicted_values = {k: [] for k in self.reward_names}
        self.predicted_values.update({"original_rewards": []})
        self.len = 0
        self.imagined_indices = []
        self.continues = []
