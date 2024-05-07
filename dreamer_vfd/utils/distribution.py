"""Dreamer VFD custom distributions"""
import torch
from sheeprl.utils.distribution import OneHotCategoricalStraightThroughValidateArgs
from torch.distributions import Bernoulli

class BernoulliSafeMode(Bernoulli):
    def __init__(self, probs=None, logits=None, validate_args=None):
        super().__init__(probs, logits, validate_args)

    @property
    def mode(self):
        mode = (self.probs > 0.5).to(self.probs)
        return mode


# pylint: disable=W0223
class OneHotCategoricalStraightThroughValidateArgsTreeSearch(OneHotCategoricalStraightThroughValidateArgs):
    """
    OneHotCategoricalStraightThroughValidateArgsTreeSearch contains a mode_top_k function that returns the top
    k actions of the distribution.
    """

    def mode_top_k(self, k: int) -> torch.Tensor:
        """
        mode_top_k returns the top k one hot actions according to probs.

        Args:
            k (int): number of actions to return

        Returns:
            torch.Tensor: the top k one hot actions
        """
        probs = self._categorical.probs
        modes = probs.topk(k, dim=-1).indices.view(k, 1, -1)
        return (
            torch.nn.functional.one_hot(modes, num_classes=probs.shape[-1]).to(probs).squeeze(1)
        )  # pylint: disable=E1102

    def sample(self, n: int) -> torch.Tensor:
        """
        sample the action distribution and return a tensor of one_hot encodings

        Args:
            n (int): number of samples

        Returns:
            torch.Tensor: one hot encoded actions
        """
        samples = self._categorical.sample([n])
        sorted_samples = (
                    samples.permute(2, 0, 1) # Sort sampled action by environment
                    .reshape(1, -1) # Reshape tensor to bundle actions along dim 1
                    .unsqueeze(0) # Add 'batch' dimension
                )
        output = torch.nn.functional.one_hot(sorted_samples, num_classes=self._categorical.probs.shape[-1]).squeeze(1)
        return output
