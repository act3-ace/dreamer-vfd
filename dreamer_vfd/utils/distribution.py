"""Dreamer VFD custom distributions"""
import torch
from sheeprl.utils.distribution import OneHotCategoricalStraightThroughValidateArgs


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
