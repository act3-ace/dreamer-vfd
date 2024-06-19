from typing import Dict, Optional, Tuple, Union

import torch
from torch import Tensor
from torch.distributions import Distribution, Independent
from torch.distributions.kl import kl_divergence

from sheeprl.utils.distribution import OneHotCategoricalStraightThroughValidateArgs

from dreamer_vfd.algo.component_reward_utils import sum_and_scale_reward_loss


def reconstruction_loss(
    po: Dict[str, Distribution],
    observations: Tensor,
    decomposed_pr: Dict[str, Distribution],
    reward_dict: Dict[str, Tensor],
    reward_loss_scale: Union[str, float],
    priors_logits: Tensor,
    posteriors_logits: Tensor,
    kl_dynamic: float = 0.5,
    kl_representation: float = 0.1,
    kl_free_nats: float = 1.0,
    kl_regularizer: float = 1.0,
    pc: Optional[Distribution] = None,
    continue_targets: Optional[Tensor] = None,
    continue_scale_factor: float = 1.0,
    validate_args: bool = False,
) -> Tuple[Tensor, Tensor, Tensor, Dict[str, Tensor], Tensor, Tensor]:
    """
    Compute the reconstruction loss as described in Eq. 5 in
    [https://arxiv.org/abs/2301.04104](https://arxiv.org/abs/2301.04104).

    Args:
        po (Dict[str, Distribution]): the distribution returned by the observation_model (decoder).
        observations (Tensor): the observations provided by the environment.
        decomposed_pr (Distribution): the reward distribution returned by the reward_model for each component
            reward and the original reward.
        reward_dict (Tensor): the rewards obtained by the agent during the "Environment interaction" phase.
        reward_loss_scale(Union[str, float]): scaling method to use for reward loss from reward_model configuration
        priors_logits (Tensor): the logits of the prior.
        posteriors_logits (Tensor): the logits of the posterior.
        kl_dynamic (float): the kl-balancing dynamic loss regularizer.
            Defaults to 0.5.
        kl_balancing_alpha (float): the kl-balancing representation loss regularizer.
            Defaults to 0.1.
        kl_free_nats (float): lower bound of the KL divergence.
            Default to 1.0.
        kl_regularizer (float): scale factor of the KL divergence.
            Default to 1.0.
        pc (Bernoulli, optional): the predicted Bernoulli distribution of the terminal steps.
            0s for the entries that are relative to a terminal step, 1s otherwise.
            Default to None.
        continue_targets (Tensor, optional): the targets for the discount predictor. Those are normally computed
            as `(1 - data["dones"]) * args.gamma`.
            Default to None.
        continue_scale_factor (float): the scale factor for the continue loss.
            Default to 10.
        validate_args (bool): Whether or not to validate distributions arguments.
            Default to False.

    Returns:
        observation_loss (Tensor): the value of the observation loss.
        KL divergence (Tensor): the KL divergence between the posterior and the prior.
        reward_loss (Dict[str, Tensor]): the value of the reward loss for each component reward
            and original reward.
        state_loss (Tensor): the value of the state loss.
        continue_loss (Tensor): the value of the continue loss (0 if it is not computed).
        reconstruction_loss (Tensor): the value of the overall reconstruction loss.
    """
    device = reward_dict["original_rewards"].device
    observation_loss = -sum([po[k].log_prob(observations[k]) for k in po.keys()])
    # calc the decomposed reward loss
    reward_loss_dict = dict()
    for reward_key in decomposed_pr:
        reward_loss_dict[reward_key] = -decomposed_pr[reward_key].log_prob(reward_dict[reward_key])
    # KL balancing
    kl_free_nats = torch.tensor([kl_free_nats], device=device)
    dyn_loss = kl = kl_divergence(
        Independent(
            OneHotCategoricalStraightThroughValidateArgs(
                logits=posteriors_logits.detach(), validate_args=validate_args
            ),
            1,
            validate_args=validate_args,
        ),
        Independent(
            OneHotCategoricalStraightThroughValidateArgs(logits=priors_logits, validate_args=validate_args),
            1,
            validate_args=validate_args,
        ),
    )
    dyn_loss = kl_dynamic * torch.maximum(dyn_loss, kl_free_nats)
    repr_loss = kl_divergence(
        Independent(
            OneHotCategoricalStraightThroughValidateArgs(logits=posteriors_logits, validate_args=validate_args),
            1,
            validate_args=validate_args,
        ),
        Independent(
            OneHotCategoricalStraightThroughValidateArgs(logits=priors_logits.detach(), validate_args=validate_args),
            1,
            validate_args=validate_args,
        ),
    )
    repr_loss = kl_representation * torch.maximum(repr_loss, kl_free_nats)
    kl_loss = dyn_loss + repr_loss
    continue_loss = torch.tensor(0.0, device=device)
    if pc is not None and continue_targets is not None:
        continue_loss = continue_scale_factor * -pc.log_prob(continue_targets)
    # sum and scale all the reward losses
    scaled_reward_loss = sum_and_scale_reward_loss(reward_loss_scale, reward_loss_dict)
    reconstruction_loss = (kl_regularizer * kl_loss + observation_loss + scaled_reward_loss + continue_loss).mean()
    # Multistep Loss function for improved planning
    # need latent states from imagination
    # need to use model to compute rewards, values, reconstruction, for each latent state
    # compute loss with iterative lag over batch data (new tensors?)
    # might want new function*
    # will need to fit into train loop

    return (
        reconstruction_loss,
        kl.mean(),
        kl_loss.mean(),
        {
            k: v.mean() for k, v in reward_loss_dict.items()
        },
        observation_loss.mean(),
        continue_loss.mean(),
    )
