"""Dreamer VFD custom distributions"""
import torch
from sheeprl.utils.distribution import OneHotCategoricalStraightThroughValidateArgs
from torch.distributions import Bernoulli, MultivariateNormal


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


class FastMultivariateNormal(torch.distributions.MultivariateNormal):
    """
    This class uses a faster method to compute cholskey decomposition of covariance matrices
    """

    def __init__(
        self,
        loc,
        covariance_matrix=None,
        precision_matrix=None,
        scale_tril=None,
        validate_args=None,
    ):
        if loc.dim() < 1:
            raise ValueError("loc must be at least one-dimensional.")
        if (covariance_matrix is not None) + (scale_tril is not None) + (
            precision_matrix is not None
        ) != 1:
            raise ValueError(
                "Exactly one of covariance_matrix or precision_matrix or scale_tril may be specified."
            )

        if scale_tril is not None:
            if scale_tril.dim() < 2:
                raise ValueError(
                    "scale_tril matrix must be at least two-dimensional, "
                    "with optional leading batch dimensions"
                )
            batch_shape = torch.broadcast_shapes(scale_tril.shape[:-2], loc.shape[:-1])
            self.scale_tril = scale_tril.expand(batch_shape + (-1, -1))
        elif covariance_matrix is not None:
            if covariance_matrix.dim() < 2:
                raise ValueError(
                    "covariance_matrix must be at least two-dimensional, "
                    "with optional leading batch dimensions"
                )
            batch_shape = torch.broadcast_shapes(
                covariance_matrix.shape[:-2], loc.shape[:-1]
            )
            self.covariance_matrix = covariance_matrix.expand(batch_shape + (-1, -1))
        else:
            if precision_matrix.dim() < 2:
                raise ValueError(
                    "precision_matrix must be at least two-dimensional, "
                    "with optional leading batch dimensions"
                )
            batch_shape = torch.broadcast_shapes(
                precision_matrix.shape[:-2], loc.shape[:-1]
            )
            self.precision_matrix = precision_matrix.expand(batch_shape + (-1, -1))
        self.loc = loc.expand(batch_shape + (-1,))

        event_shape = self.loc.shape[-1:]
        super(torch.distributions.MultivariateNormal, self).__init__(batch_shape, event_shape, validate_args=validate_args)

        if scale_tril is not None:
            self._unbroadcasted_scale_tril = scale_tril
        elif covariance_matrix is not None:
            self._unbroadcasted_scale_tril, _ = torch.linalg.cholesky_ex(covariance_matrix)
        else:  # precision_matrix is not None
            self._unbroadcasted_scale_tril = _precision_to_scale_tril(precision_matrix)
