"""Module for all tree search eval metrics"""
import abc
import copy
from random import randint
from typing import List, Union, Dict

import torch
from torch.distributions import Independent, Bernoulli
import numpy as np
from sheeprl.utils.utils import symexp
from sheeprl.utils.distribution import TwoHotEncodingDistribution
from sheeprl.algos.dreamer_v2.utils import compute_stochastic_state

from dreamer_vfd.dreamer_v3_eval.metrics import EpisodeMetric
from dreamer_vfd.algo.action_strategies import ImaginedTree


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
        self.actions = None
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

        # handle if is_first
        is_first = self.len == 0
        if is_first:
            self.actions = actions
        prev_actions = (1 - is_first) * self.actions
        self.recurrent_state = (1 - is_first) * self.recurrent_state + is_first * torch.tanh(
            torch.zeros_like(self.recurrent_state)
        )
        # pylint: disable=W0212
        self.posterior = (1 - is_first) * self.posterior + is_first * player.rssm._transition(
            self.recurrent_state, sample_state=False
        )[1].view_as(self.posterior)
        ### calculate the new recurrent_state and posterior
        self.recurrent_state = player.rssm.recurrent_model(
            torch.cat((self.posterior, torch.from_numpy(prev_actions).to(device)), -1),
            self.recurrent_state,
        )
        # set self.actions to this current step's action
        self.actions = actions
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

        if done:
            # preprocess the final observation
            next_obs = kwargs.get("next_obs", None)
            preprocessed_obs = {}
            for k, v in next_obs.items():
                if k in self.cfg.cnn_keys.encoder:
                    preprocessed_obs[k] = v[None, ...].to(device) / 255
                elif k in self.cfg.mlp_keys.encoder:
                    preprocessed_obs[k] = v[None, ...].to(device)
            # get the embedded obs, from the encoder
            embedded_obs = models["world_model"].encoder(preprocessed_obs)
            device = embedded_obs.device
            self.recurrent_state = self.recurrent_state.to(embedded_obs)
            self.posterior = self.posterior.to(embedded_obs)
            ### calculate the new recurrent_state and posterior
            self.recurrent_state = player.rssm.recurrent_model(
                torch.cat((self.posterior, torch.from_numpy(self.actions).to(device)), -1),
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
                ### Get the "accuracy" from the real rewards and distributions
                for rew_key, rew_dist in decomposed_reward_dists.items():
                    self.predicted_rewards[rew_key].append(rew_dist.mean.item())
                    self.predicted_rewards[rew_key] = self.predicted_rewards[rew_key][1:]
                ### Get the "accuracy" from the real values and distributions
                for rew_key in self.predicted_values:
                    self.predicted_values[rew_key].append(0.0)
                    self.predicted_values[rew_key] = self.predicted_values[rew_key][1:]
            else:
                reward_dist = TwoHotEncodingDistribution(reward_logits, dims=1)
                self.predicted_rewards["original_rewards"].append(reward_dist.mean.item())
                self.predicted_rewards["original_rewards"] = self.predicted_rewards["original_rewards"][1:]
                self.predicted_values["original_rewards"].append(0.0)
                self.predicted_values["original_rewards"] = self.predicted_values["original_rewards"][1:]

    def get_results(self):
        # init return dict
        results_dict = {}
        # get the differences b/w the rewards and predicted rewards
        for rew_key in self.predicted_rewards:
            if len(self.rewards[rew_key]) > 0:
                results_dict[f"{rew_key}_actual"] = self.rewards[rew_key]
            if len(self.predicted_rewards[rew_key]) > 0:
                results_dict[f"{rew_key}_predicted"] = self.predicted_rewards[rew_key]

        # calculate the actual values
        values = self._calculate_values()
        # get the differences b/w the values and predicted values
        for rew_key in self.predicted_values:
            if len(values[rew_key]) > 0:
                results_dict[f"{rew_key}_value_actual"] = values[rew_key]
            if len(self.predicted_rewards[rew_key]) > 0:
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
        # only add them after the first step. The reward we are getting is one
        # step AHEAD of the action and latent state. This means we should calculate the latent
        # state for the last step here, but it is unnecessary since the earliest sample we will
        # get from here is self.horizon before the last step
        # we will have a1 h1 z1, a2 h2 z2, ..., a1-n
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
        end_range = self.len - 1 - self.horizon
        start_step = randint(0, end_range if end_range >= 0 else 0)
        if end_range >= 0:
            self.imagined_indices = list(range(start_step, start_step + self.horizon))
        else:
            self.imagined_indices = list(range(start_step, self.len))

        # init vars
        rec_state = self.recurrent_states[start_step]
        stoch_state = self.stochastic_states[start_step]
        latent_state = torch.cat((stoch_state, rec_state), -1)
        latent_states = []

        ### imagination rollout (first index is posterior, not prior)
        for imag_indx in self.imagined_indices:
            latent_states.append(latent_state)
            # calculate continue
            cont_dist = Independent(Bernoulli(logits=self.world_model.continue_model(latent_state)), 1)
            self.continues.append(bool(cont_dist.mode))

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
                steps_left = self.imagined_indices[-1] - imag_indx
                if steps_left > 0:
                    for _ in range(steps_left):
                        self.continues.append(False)
                        for pred_rew_key in self.predicted_rewards:
                            self.predicted_rewards[pred_rew_key].append(0)
                break

            ### TODO bootstrap with value if no task and it is the last step

            ### calc next latent state
            # extract action
            action = self.actions[imag_indx]
            rec_state = self.player.rssm.recurrent_model(
                torch.cat((stoch_state, torch.from_numpy(action).to(stoch_state)), -1),
                rec_state,
            )
            # pylint: disable=W0212
            _, stoch_state = self.player.rssm._transition(rec_state, sample_state=False)
            stoch_state = stoch_state.view(
                *stoch_state.shape[:-2],
                self.player.stochastic_size * self.player.discrete_size,
            )
            latent_state = torch.cat((stoch_state, rec_state), -1)

        # calculate decoded observations
        latent_states = torch.cat(latent_states, dim=1)

        # decode into observations
        decoded_obs = self.world_model.observation_model(latent_states)
        decoded_obs = {k: list(symexp(v).squeeze().cpu().numpy()) for k, v in decoded_obs.items()}
        for k in decoded_obs:
            while len(decoded_obs[k]) < len(self.imagined_indices):
                decoded_obs[k].append(decoded_obs[k][-1])

        # return the predicted rewards at the imagined steps and the imagined step indices
        # the data initially goes into a dictionary, so the length must be the same as the number of
        # steps in an episode so put None for the steps where we did not imagine any data
        imagined_dict = dict()
        arr = [None] * self.len
        arr[self.imagined_indices[0] : self.imagined_indices[-1] + 1] = self.continues
        for rew_key in self.predicted_rewards:
            arr = [None] * self.len
            arr[self.imagined_indices[0] : self.imagined_indices[-1] + 1] = self.predicted_rewards[rew_key]
            imagined_dict[f"{rew_key}_imagined_reward"] = arr
        for obs_key in decoded_obs:
            arr = [None] * self.len
            arr[self.imagined_indices[0] : self.imagined_indices[-1] + 1] = decoded_obs[obs_key]
            imagined_dict[f"{obs_key}_imagined_obs"] = arr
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


class ImaginedTrajectoryAccuracy(StepMetric):
    """Metric to keep track of each actual reward and predicted
    reward at each step in an episode.
    """

    def __init__(self, cfg, name, **kwargs):
        super().__init__(cfg, name, **kwargs)

        self.cfg = cfg
        self.task = cfg.task if cfg.task != "none" else None

        self.is_vfd = "component_reward_config" in cfg.env

        self.reward_names = list(self.cfg.env["component_reward_config"]) if self.is_vfd else []

        # to store real rewards
        self.rewards = {k: [] for k in self.reward_names}
        self.rewards.update({"original_rewards": []})

        # init vars used for reward prediction calculations
        self.trees = []
        self.envs = []
        self.env_states = []
        self.len = 0
        self.continuous = None

    def process(self, fabric, models, player, env, obs, actions, reward, done, info, **kwargs):
        """Predict the component rewards from the reward model"""
        # increment len
        self.len += 1
        ### Add the real rewards from the env
        for rew in self.rewards:
            # get components from info, if 'original_reward' not in info, use the reward arg
            # assumes all components WILL BE in info and only 'original_reward' may not
            self.rewards[rew].append(info.get(rew, reward))
        # add the player's tree to see how it got the action
        self.trees.append(player.action_strategy.tree)
        # add a deep copy of the env at this step to possibly rollout later
        self.envs.append(copy.deepcopy(env))
        self.env_states.append(copy.deepcopy(env.unwrapped.__dict__))
        # set if action space is cont or not
        if self.continuous is None:
            self.continuous = player.actor.is_continuous

    def get_results(self):
        ### get tree and env at the time step to sample at
        rand_step = randint(0, self.len - 1)
        tree: ImaginedTree = self.trees[rand_step]
        # the first action in the imagined actions should be the actual action taken in
        # the env saved at that step
        imagined_actions, imagined_rewards = tree.best_trajectory()
        traj_len = len(imagined_actions)
        env = self.envs[rand_step]
        env.unwrapped.__dict__ = self.env_states[rand_step]
        real_rewards = {k: [v[rand_step]] for k, v in self.rewards.items()}

        # step through env with the best imagined trajectory from the tree
        # skip first index since env already took that step
        # for imag_act in imagined_actions[1:]:
        for imag_act in imagined_actions:
            # change action shape
            if self.continuous:
                imag_act = torch.cat(imag_act, -1).cpu().numpy()
            else:
                imag_act = np.array([act.cpu().argmax(dim=-1).numpy() for act in imag_act])
            # real environment step
            _, reward, done, _, info = env.step(imag_act.reshape(env.action_space.shape))
            for k in real_rewards:
                real_rewards[k].append(info.get(k, reward))
            if done:
                break

        # return the predicted rewards at the imagined steps and the imagined step indices
        # the data intitially goes into a dictionary, so the length must be the same as the number of
        # steps in an episode so put None for the steps where we did not imagine any data
        imagined_dict = dict()
        arr = [None] * self.len

        for rew_key in imagined_rewards:
            arr = [None] * self.len
            arr[rand_step : rand_step + traj_len] = imagined_rewards[rew_key]
            imagined_dict[f"{rew_key}_tree_reward"] = arr
            arr = [None] * self.len
            arr[rand_step : rand_step + traj_len] = real_rewards[rew_key]
            imagined_dict[f"{rew_key}_real_tree_reward"] = arr
        # df = pd.DataFrame(imagined_dict)
        # df = df[df["col1", "col2", ...].notnull()] to filter out nan values for graphing
        return imagined_dict

    def reset(self):
        self.trees = []
        self.envs = []
        self.env_states = []
        self.rewards = {k: [] for k in self.reward_names}
        self.rewards.update({"original_rewards": []})
        self.len = 0


class ObservationAccuracy(StepMetric):
    """Metric to keep track of each actual reward and predicted
    reward at each step in an episode.
    """

    def __init__(self, cfg, name, **kwargs):
        super().__init__(cfg, name, **kwargs)

        self.cfg = cfg
        self.task = cfg.task if cfg.task != "none" else None

        # init vars used for reward prediction calculations
        self.stochastic_states = []
        self.recurrent_states = []
        self.observations = {}
        self.len = 0
        # models
        self.world_model = None

    def process(self, fabric, models, player, env, obs, actions, reward, done, info, **kwargs):
        """Predict the component rewards from the reward model"""
        # increment len
        self.len += 1

        ### Add the actual actions, recurrent state and stochastic state taken in the environment
        next_obs = kwargs.get("next_obs", None)
        for k in next_obs:
            if k not in self.observations:
                self.observations[k] = [next_obs[k]]
            else:
                self.observations[k].append(next_obs[k])
        if self.len > 1:
            self.recurrent_states.append(player.recurrent_state)
            self.stochastic_states.append(player.stochastic_state)

        ### Add reward model and critic if either is none
        if self.world_model is None:
            self.world_model = models["world_model"]

        if done:
            # preprocess the final observation
            preprocessed_obs = {}
            for k, v in next_obs.items():
                if k in self.cfg.cnn_keys.encoder:
                    preprocessed_obs[k] = v[None, ...].to(models["world_model"].encoder.device) / 255
                elif k in self.cfg.mlp_keys.encoder:
                    preprocessed_obs[k] = v[None, ...].to(models["world_model"].encoder.device)
            # get the embedded obs, from the encoder
            embedded_obs = models["world_model"].encoder(preprocessed_obs)
            device = embedded_obs.device
            recurrent_state = player.recurrent_state.to(embedded_obs)
            posterior = player.stochastic_state.to(embedded_obs)
            ### calculate the new recurrent_state and posterior
            recurrent_state = player.rssm.recurrent_model(
                torch.cat((posterior, torch.from_numpy(actions).to(device)), -1),
                recurrent_state,
            )
            # set the stochastic state and change shape
            stoch_logits, _ = player.rssm._representation(recurrent_state, embedded_obs)  # pylint: disable=W0212
            posterior = compute_stochastic_state(
                stoch_logits,
                discrete=player.rssm.discrete,
                sample=False,
                validate_args=player.rssm.distribution_cfg.validate_args,
            )
            self.recurrent_states.append(recurrent_state)
            self.stochastic_states.append(posterior.view(1, 1, -1))

    def get_results(self):
        # init vars
        rec_states = torch.cat(self.recurrent_states, dim=1)
        stoch_states = torch.cat(self.stochastic_states, dim=1)
        latent_states = torch.cat((stoch_states, rec_states), -1)

        # decode into observations
        decoded_obs = self.world_model.observation_model(latent_states)
        decoded_obs = {k: symexp(v).squeeze().cpu().numpy() for k, v in decoded_obs.items()}

        self.observations = {k: torch.cat(v, dim=0).cpu().numpy() for k, v in self.observations.items()}

        # return the predicted rewards at the imagined steps and the imagined step indices
        # the data initially goes into a dictionary, so the length must be the same as the number of
        # steps in an episode so put None for the steps where we did not imagine any data
        imagined_dict = dict()
        for k in self.observations:
            imagined_dict[f"real_obs_{k}"] = list(self.observations[k])
            imagined_dict[f"decoded_obs_{k}"] = list(decoded_obs[k])
        return imagined_dict

    def reset(self):
        self.stochastic_states = []
        self.recurrent_states = []
        self.observations = {}
        self.len = 0


class PlanAccuracy(StepMetric):
    """Metric to keep track actual and planned trajectories. Compare plan accuracy at each step.
    """

    def __init__(self, cfg, name, **kwargs):
        super().__init__(cfg, name, **kwargs)
        # Set up variables to store actual and planned trajectories
        self.cfg = cfg
        self.horizon = kwargs.get("horizon", 12)
        self.reward_components = list(cfg.env.component_reward_config.keys())
        self.horizon = kwargs.get("horizon", 12)
        self.step = 0
        self.trajectory = {self.step: {}}
        self.plans = {self.step: {}}

    # Calculate error between model output and target vector
    def euclidean_distance(self, output, target):
        return np.sqrt(np.sum((output - target) ** 2))

    def process(self, fabric, models, player, env, obs, actions, reward, done, info, **kwargs):
        """Predict the component rewards from the reward model"""

        obs_key = 'obs'
        if obs_key not in obs:
            obs_key = 'rgb'

        assert 'next_obs' in kwargs

        reward = {component:info[component] for component in self.reward_components}

        # Collect actual trajectory data
        self.trajectory[self.step] = {
            "actions": actions,                     # action computed based on 'obs'
            "obs": kwargs['next_obs'][obs_key],     # next_obs is input to agent/actor for next timestep (result of current action)
            "rewards": reward,                      # reward is result of stepping env with current 'action'
            "values": None                          # value to be calculate (sum of current reward + discounted future rewards)
        }

        # Collect plan trajectory data
        self.plans[self.step] = player.action_strategy.get_visualization_data()

        # increment steps
        self.step += 1

    def compute_values(self):
        """Calculates the values for each step of the episode.[]

        Returns:
            Dict[Tensor]: dictionary of real values for an episode calculated from self.rewards
        """
        for i in range(self.step):
            discount = torch.cumprod(torch.ones((self.step - i,)) * self.cfg.algo.gamma, dim=0) / self.cfg.algo.gamma
            self.trajectory[i]["values"] = {}
            for rew_key in self.trajectory[i]["rewards"].keys():
                # sum the discounted rewards to get value for this time step
                remaining_rewards = [self.trajectory[t]['rewards'][rew_key] for t in range(i,self.step)]
                self.trajectory[i]['values'][rew_key] = torch.sum(discount * torch.Tensor(remaining_rewards)).item()

        # last value is zero since episode is over
        for val_key in self.trajectory[self.step-1]["values"].keys():
            self.trajectory[self.step-1]["values"][val_key] = 0.0

    def get_results(self):
        # Compute actual state values based on trajectory rewards
        self.compute_values()
        # Initialize error dicts
        cumulative_plan_errors = {}
        final_plan_errors = {}
        self.plan_depth = min(self.horizon, self.plans[0]['imagined_actions'].shape[-2])

        # Compare plans to actual trajectories at each step in episode
        for timestep, plan in self.plans.items():
            for plan_timestep in range(self.plan_depth):
                # compare actions
                if timestep+plan_timestep >= len(self.trajectory):
                    # plan depth past episode end
                    break
                final_plan_step = plan_timestep+1 == self.plan_depth or timestep+plan_timestep+1 >= len(self.trajectory)
                img_actions = plan['imagined_actions'].squeeze()[plan_timestep].cpu().numpy()
                actions = self.trajectory[timestep+plan_timestep]['actions'][0]
                actions_dist = self.euclidean_distance(img_actions, actions)
                if final_plan_step:
                    # calculate error at final timestep in plan
                    if 'actions_dist' in final_plan_errors:
                        final_plan_errors['actions_dist'] = final_plan_errors['actions_dist'] + actions_dist
                    else:
                        final_plan_errors['actions_dist'] = actions_dist
                if 'actions_dist' in cumulative_plan_errors:
                    cumulative_plan_errors['actions_dist'] = cumulative_plan_errors['actions_dist'] + actions_dist
                else:
                    cumulative_plan_errors['actions_dist'] = actions_dist

                # compare obs
                img_obs = plan['imagined_obs'].squeeze()[plan_timestep+1].cpu().numpy()
                obs = self.trajectory[timestep+plan_timestep]['obs'].cpu().numpy()
                obs_dist = self.euclidean_distance(img_obs, obs)
                if final_plan_step:
                    # calculate error at final timestep in plan
                    if 'obs_dist' in final_plan_errors:
                        final_plan_errors['obs_dist'] = final_plan_errors['obs_dist'] + obs_dist
                    else:
                        final_plan_errors['obs_dist'] = obs_dist
                if 'obs_dist' in cumulative_plan_errors:
                    cumulative_plan_errors['obs_dist'] = cumulative_plan_errors['obs_dist'] + obs_dist
                else:
                    cumulative_plan_errors['obs_dist'] = obs_dist

                # compare rewards
                img_rewards_dict = plan['imagined_rewards']
                rewards_dict = self.trajectory[timestep+plan_timestep]['rewards']
                for component, reward in img_rewards_dict.items():
                    img_rewards = reward[plan_timestep].squeeze().cpu().numpy()
                    rewards = np.array([rewards_dict[component]], dtype=img_rewards.dtype)
                    reward_dist = self.euclidean_distance(img_rewards, rewards)
                    error_string = f"{component}_dist"
                    if final_plan_step:
                        # calculate error at final timestep in plan
                        if error_string in final_plan_errors:
                            final_plan_errors[error_string] = final_plan_errors[error_string] + reward_dist
                        else:
                            final_plan_errors[error_string] = reward_dist
                    if error_string in cumulative_plan_errors:
                        cumulative_plan_errors[error_string] = cumulative_plan_errors[error_string] + reward_dist
                    else:
                        cumulative_plan_errors[error_string] = reward_dist

                # compare values
                img_values_dict = plan['imagined_values']
                values_dict = self.trajectory[timestep+plan_timestep]['values']
                for component, reward in img_values_dict.items():
                    img_values = reward[plan_timestep].squeeze().cpu().numpy()
                    values = np.array([values_dict[component]], dtype=img_values.dtype)
                    value_dist = self.euclidean_distance(img_values, values)
                    error_string = f"{component}_value_dist"
                    if final_plan_step:
                        # calculate error at final timestep in plan
                        if error_string in final_plan_errors:
                            final_plan_errors[error_string] = final_plan_errors[error_string] + value_dist
                        else:
                            final_plan_errors[error_string] = value_dist
                    if error_string in cumulative_plan_errors:
                        cumulative_plan_errors[error_string] = cumulative_plan_errors[error_string] + value_dist
                    else:
                        cumulative_plan_errors[error_string] = value_dist

        # normalize error by episode length
        for key, error in cumulative_plan_errors.items():
            cumulative_plan_errors[key] = error / ((self.step-1)*self.plan_depth)
        for key, error in final_plan_errors.items():
            final_plan_errors[key] = error / (self.step-1)

        return cumulative_plan_errors, final_plan_errors

    def reset(self):
        # Set up variables to store actual and planned trajectories
        self.step = 0
        self.trajectory = {self.step: {}}
        self.plans = {self.step: {}}
