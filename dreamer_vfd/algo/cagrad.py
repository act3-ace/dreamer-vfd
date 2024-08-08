"""Module which implements the Conflict Averse Gradients algorithm. See: https://arxiv.org/abs/2110.14048.

Adopted from the implementation here: https://github.com/Cranial-XIX/CAGrad.
"""

import contextlib
import time
import typing

import numpy as np
import torch


def merge_dicts(dict1, dict2):
    for key, val in dict1.items():
        if type(val) == dict:
            if key in dict2 and type(dict2[key] == dict):
                merge_dicts(dict1[key], dict2[key])
        else:
            if key in dict2:
                dict1[key] = dict2[key]

    for key, val in dict2.items():
        if not key in dict1:
            dict1[key] = val

    return dict1


def _loop_tasks(param_grads: list[list[torch.Tensor]]) -> torch.Tensor:
    """Loop over a list of parameter groups for each task and return the stacked gradient vectors.

    Parameters
    ----------
    param_grads : A list of parameter groups

    Returns
    -------
    ~torch.Tensor : The stacked tensor of gradients with shape [1, n_parameters]
    """
    return torch.stack(list(map(_loop_params, param_grads)), dim=0)


def _loop_params(param_grad: list[torch.Tensor]) -> torch.Tensor:
    """Loop over a list of parameters and convert the gradients to a vector.

    Parameters
    ----------
    param_grad : The list of parameters

    Returns
    -------
    ~torch.Tensor : A vector containing the gradients with shape [n_parameters]

    Raises
    ------
    ValueError: If the parameter is None
    """
    if param_grad is None:
        msg = "Parameter gradient is None"
        raise ValueError(msg)
    return torch.nn.utils.parameters_to_vector(param_grad)


def cagrad(n_tasks: int, grad_info: dict, device: str) -> dict[str, typing.Any]:
    """The CAGrad algorithm for avoiding conflicting gradients.

    Parameters
    ----------
    n_tasks : int
        The number of tasks
    grad_info : dict
        A dictionary of gradient info for each task and parameters
    device : str
        The device on which to create tensors

    Returns
    -------
    dict[str, typing.Any] : A dictionary of optimization stats
    """
    task_grads = grad_info["task_grads"]
    task_params = grad_info["task_params"]

    # generate list of gradient vectors corresponding to each optimizer (in the case of being passed losses
    # from more than one optimizer) and each task
    # grads_list = list(torch.chunk(_loop_optimizers(task_grads), len(task_grads)))
    grads_list = [torch.stack(torch.chunk(x, n_tasks), dim=0) for x in _loop_tasks(task_grads)]
    # grads_list = list(torch.chunk(_loop_tasks(task_grads), len(task_grads)))

    opt_iters = []
    opt_time = []
    update_mag = []
    for grads, params in zip(grads_list, task_params, strict=True):
        cag = CAGrad(grads.contiguous(), n_tasks, device=device)
        t1 = time.time()
        cag.optimize()
        t2 = time.time()
        update_mag.append((cag.d - cag._grads).norm().item())  # noqa: SLF001
        cag.apply_update(params)
        opt_iters.append(cag.n_opt_iters)
        opt_time.append(t2 - t1)
    return {
        "opt_correction_magnitude": update_mag,
        "opt_iters": opt_iters,
        "opt_time": opt_time,
    }


class CAGrad(torch.nn.Module):
    """A module for implementing the Conflict Averse Gradient Descent algorithm."""

    default_config: typing.ClassVar[dict] = {
        "lr": 10,
        "betas": (0.9, 0.999),
        "eps": 1e-8,
        "weight_decay": 1e-2,
        "amsgrad": True,
        "maximize": False,
        "foreach": False,
    }
    # w optimizer
    w_opt: torch.optim.Optimizer
    # dual variable w
    _w: torch.Tensor
    # value of dual function
    f: torch.Tensor
    # no. of optimization iterations performed
    n_opt_iters: int
    # weighted gradient norm
    gw_norm: torch.Tensor
    # lambda
    lambda_: torch.Tensor
    # updated gradient direction
    d: torch.Tensor

    # Initial w
    w_best: torch.Tensor
    # Initial objective fn value
    obj_best: float
    # objective function value change
    f_delta: float
    # optimizer epsilon (convergence condition)
    opt_eps: float

    def __init__(
        self,
        grads: torch.Tensor,
        n_tasks: int,
        c: float = 0.5,
        config: dict | None = None,
        eps: float = 1e-8,
        initializer: typing.Callable | None = None,
        fast: bool = True,
        n_fast_subset: int = 10,
        device: str = "cpu",
    ) -> None:
        super().__init__()
        # === general attributes ===
        self.config = merge_dicts(self.default_config, config or {})
        self.device = torch.device(device)
        self.initializer = initializer

        # === algorithm attributes ===
        if grads.shape[0] != n_tasks:
            msg = f"Number of gradients ({grads.shape[0]}) does not match the number of tasks ({n_tasks})"
            raise AttributeError(msg)
        if fast and n_tasks > n_fast_subset:
            self._fast = True
            self._n_subset = n_fast_subset
            self._grads = grads.take_along_dim(dim=0, indices=torch.randint(0, n_tasks, size=(self._n_subset, 1)))
        else:
            self._fast = False
            self._n_subset = n_tasks
            self._grads = grads
        self.n_tasks = n_tasks
        self.c = c
        self.eps = eps  # numerical stability epsilon > 0

        # === Default values ===
        # log of dual variable w
        self.register_parameter("log_w", None)

        # Perform algorithm variable setup
        self.setup_variables()

    def setup_variables(self):
        """Sets up the algorithm variables."""
        # define mean gradient: g_naught
        gg = self._grads.mm(self._grads.transpose(0, 1))
        self.scale = (torch.diag(gg) + self.eps).sqrt().mean()
        self.g_0 = (self._grads / self.scale).mean(dim=0, keepdim=True)
        self.g_i = self._grads / self.scale
        self.phi = self.g_0.norm() * self.c
        # initialize gradient weights and mean weighted gradient
        self.new_w()
        self.f = self.forward(self.log_w)  # call forward once to set inital f

    def new_w(self) -> torch.nn.Parameter:
        """Generates a new dual variable w, its parameter log_w for the algorithm."""
        log_w = torch.zeros((self._n_subset, 1), device=self.device)
        if self.initializer is not None:
            log_w_dist = self.initializer(log_w)
            log_w = log_w_dist.sample()
        log_w = torch.nn.Parameter(log_w)
        self.log_w = log_w
        self.w_opt = torch.optim.Adam(
            [log_w],
            **self.config,
        )
        return log_w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """The forward pass of the dual optimization problem.

        Returns
        -------
        ~torch.Tensor : The value of the dual function
        """
        self._w = torch.softmax(x, 0)
        g_w = (self.w * (self.g_i)).mean(dim=0, keepdim=True)
        obj = (g_w * self.g_0).sum(dim=-1) + self.phi * g_w.norm()

        if not self._fast:
            return obj

        g_w_fast = (self.n_tasks * self.g_0 - self.g_i.sum(dim=0, keepdim=True)) / (self.n_tasks - self._n_subset)
        obj_fast = (g_w_fast * self.g_0).sum(dim=-1) + self.phi * g_w_fast.norm()

        return torch.min(obj, obj_fast)

    @property
    def w(self) -> torch.Tensor:
        """Class parameter for the private dual variable _w.

        Returns
        -------
        ~torch.Tensor : The dual variable w
        """
        return self._w

    def optimize(self, eps: float = 1e-8, max_iter: int = int(2e1)):
        """Optimize the dual problem.

        Parameters
        ----------
        eps : float, optional
            An epsilon of convergence. Optimization will terminate early if the change in magnitude of the dual
            function is less than this value. Defaults to 1e-8.
        max_iter : int, optional
            Maximum number of iterations to optimize the dual function if the epsilon stopping condition is
            not met. Defaults to 20.
        """
        self.obj_best = self.f.item()
        self.w_best = self.log_w.clone()
        self.f_delta = np.inf
        self.opt_eps = eps

        # Use list comprehension for ~5% speed increase vs for/while loops
        with contextlib.suppress(StopIteration):
            list(map(self._optimize_helper, range(max_iter)))
        self.log_w = torch.nn.Parameter(self.w_best.clone())
        self._w = torch.softmax(self.log_w, 0)
        self.g_w = (self.w * (self.g_i)).mean(dim=0, keepdim=True)
        self.lambda_ = self.g_w.norm() / self.phi
        self.d = ((self.g_0 + self.g_w / self.lambda_).sum(dim=0) * self.scale).to(self.device)

    def _optimize_helper(self, x: int):
        """Helper function which conducts a single step of optimization.

        Parameters
        ----------
        x : int
            The number of optimization iterations so far

        Raises
        ------
        StopIteration
            If the convergence stopping condition is met
        """
        if self.f_delta <= self.opt_eps:
            raise StopIteration
        f_last = self.f.item()
        self.w_opt.zero_grad(set_to_none=True)
        self.f.backward()
        self.w_opt.step()
        self.f = self.forward(self.log_w)
        f_curr = self.f.item()
        self.f_delta = abs((f_curr - f_last) / f_last)
        if f_curr < self.obj_best:
            self.obj_best = f_curr
            self.w_best = self.log_w.clone()
        self.n_opt_iters = x + 1

    def apply_update(self, parameters: list[torch.Tensor]):
        """Apply the update direction found by CAGrad to the parameters.

        This is functionally the same as :func:`torch.nn.utils.vector_to_parameters` however param.grad is None
        at this point, so calling :func:`torch.nn.utils.vector_to_parameters(self.d, map(lambda x: x.grad, parameters))`
        to update the grad direction raises errors

        Parameters
        ----------
        parameters : list[~torch.Tensor]
            The list of model parameters to update
        """
        param_device = None
        pointer = 0
        for param in parameters:
            # Ensure the parameters are located in the same device
            param_device = torch.nn.utils.convert_parameters._check_param_device(param, param_device)  # noqa: SLF001

            # The length of the parameter
            num_param = param.numel()
            # Slice the vector, reshape it, and replace the old **grad** data of the parameter
            param.grad = self.d[pointer : pointer + num_param].view_as(param).data

            # Increment the pointer
            pointer += num_param

        if pointer != len(self.d):
            msg = f"Mismatch between number of gradient updates to apply ({len(self.d)}) and number of parameters ({pointer})"
            raise RuntimeError(msg)
