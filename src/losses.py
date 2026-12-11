
import torch
import torch.nn as nn


def compute_kinematics(
    model: nn.Module,
    t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute displacement, velocity, and acceleration from a PINN.

    The model predicts displacement as a differentiable function of time.
    Velocity and acceleration are obtained through successive automatic
    differentiation with respect to the input time tensor.

    Parameters
    ----------
    model : nn.Module
        Neural network mapping time samples to displacement predictions.
        The expected output shape is (N, 2), corresponding to the two
        structural degrees of freedom.
    t : torch.Tensor
        Time samples with shape (N, 1). Must have
        ``requires_grad=True`` to enable differentiation.

    Returns
    -------
    u : torch.Tensor
        Predicted displacement, with shape (N, 2).
    v : torch.Tensor
        Predicted velocity, with shape (N, 2).
    a : torch.Tensor
        Predicted acceleration, with shape (N, 2).

    Notes
    -----
    ``create_graph=True`` preserves the computational graph of each
    derivative. This is necessary because the resulting derivatives
    participate in the PINN loss and must remain differentiable with
    respect to the model parameters during backpropagation.
    """
    u = model(t)
    u1, u2 = u[:, 0:1], u[:, 1:2]
    ones = torch.ones_like(u1)

    # Differentiate displacement with respect to time to obtain velocity.
    v1 = torch.autograd.grad(u1, t, grad_outputs=ones, create_graph=True)[0]
    v2 = torch.autograd.grad(u2, t, grad_outputs=ones, create_graph=True)[0]

    # Differentiate velocity with respect to time to obtain acceleration.
    a1 = torch.autograd.grad(v1, t, grad_outputs=ones, create_graph=True)[0]
    a2 = torch.autograd.grad(v2, t, grad_outputs=ones, create_graph=True)[0]

    v = torch.cat([v1, v2], dim=1)
    a = torch.cat([a1, a2], dim=1)
    return u, v, a


def physics_residual_loss(
    u: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    M: torch.Tensor,
    C: torch.Tensor,
    K: torch.Tensor,
    a_ref: float,
) -> torch.Tensor:
    """Evaluate the normalised structural dynamics residual loss.

    The residual represents the equation of motion for an unforced
    structural system:

        M a(t) + C v(t) + K u(t) = 0

    The residual is evaluated independently at each time sample and
    normalised by a characteristic force scale before computing its
    mean squared error.

    Parameters
    ----------
    u : torch.Tensor
        Predicted displacement, with shape (N, 2).
    v : torch.Tensor
        Predicted velocity, with shape (N, 2).
    a : torch.Tensor
        Predicted acceleration, with shape (N, 2).
    M : torch.Tensor
        Mass matrix, with shape (2, 2).
    C : torch.Tensor
        Damping matrix, with shape (2, 2).
    K : torch.Tensor
        Stiffness matrix, with shape (2, 2).
    a_ref : float
        Reference acceleration used to define the residual scale.

    Returns
    -------
    torch.Tensor
        Scalar mean squared physics residual.

    Notes
    -----
    The row-vector formulation uses right multiplication by the
    transposed system matrices. For example, ``a @ M.T`` is equivalent
    to the transpose of ``M @ a.T``.

    The normalisation scale is based on the first diagonal mass term
    and the reference acceleration. This provides a characteristic
    force scale for the residual.
    """
    # Right multiplication by transposed matrices implements the
    # equivalent column-vector equation of motion for each sample.
    res = a @ M.T + v @ C.T + u @ K.T

    # Normalise the force residual using a characteristic force scale.
    scale = float(M[0, 0].item()) * a_ref
    res_norm = res / scale
    return torch.mean(res_norm ** 2)


def data_loss_fn(
    a_pred: torch.Tensor,
    a_target: torch.Tensor,
    obs_mask: torch.Tensor,
    a_ref: float,
    loss_type: str = "mse",
    huber_delta: float = 0.25,
) -> torch.Tensor:
    """Compute the acceleration data-fitting loss at observed samples.

    Only entries selected by ``obs_mask`` contribute to the loss.
    Prediction errors are normalised by the reference acceleration
    before the selected loss function is applied.

    Parameters
    ----------
    a_pred : torch.Tensor
        Predicted acceleration, with shape (N, 2).
    a_target : torch.Tensor
        Reference acceleration measurements, with shape (N, 2).
    obs_mask : torch.Tensor
        Boolean mask identifying observed acceleration entries.
        Must be compatible with the shapes of ``a_pred`` and
        ``a_target``.
    a_ref : float
        Reference acceleration used to make the residual dimensionless.
    loss_type : str, default="mse"
        Loss function to apply. Supported values are ``"mse"`` and
        ``"huber"``.
    huber_delta : float, default=0.25
        Transition threshold for the Huber loss, expressed in the
        normalised residual scale.

    Returns
    -------
    torch.Tensor
        Scalar data-fitting loss.

    Raises
    ------
    ValueError
        If ``loss_type`` is not a supported loss function.

    Notes
    -----
    The Huber implementation uses a factor-of-two scaling relative
    to the conventional Huber loss. Its piecewise definition is:

        H(r) = r²                         if |r| <= delta
             = 2 delta |r| - delta²       otherwise

    This scaling makes the quadratic region equal to the squared
    error used by the MSE option.
    """
    # Restrict the data-fitting objective to available measurements.
    # Normalisation makes the residual dimensionless and sets its scale.
    diff = (a_pred[obs_mask] - a_target[obs_mask]) / a_ref

    if loss_type == "mse":
        return torch.mean(diff ** 2)

    elif loss_type == "huber":
        # Separate the quadratic and linear regions of the Huber penalty.
        abs_r = torch.abs(diff)
        quad = torch.minimum(
            abs_r,
            torch.tensor(huber_delta, device=diff.device, dtype=diff.dtype),
        )
        lin = abs_r - quad

        # The factor of two matches the MSE scaling in the quadratic region.
        return torch.mean(quad ** 2 + 2.0 * huber_delta * lin)

    else:
        raise ValueError(f"Unknown loss_type: {loss_type}")


class ReLoBRaLo:
    """Adaptively balance multiple loss terms using ReLoBRaLo.

    ReLoBRaLo (Relative Loss Balancing with Random Lookback) adjusts
    the weights of multiple objectives according to their relative
    loss progress. It combines two balancing references:

    - The initial loss values, providing a long-term reference.
    - The previous loss values, providing a short-term reference.

    A random lookback decision determines whether the previous adaptive
    weights or the short-term balancing estimate is used in the update.

    Parameters
    ----------
    alpha : float, default=0.999
        Exponential smoothing coefficient controlling the contribution
        of the previous adaptive weights.
    temperature : float, default=1.0
        Softmax temperature controlling the sensitivity of the
        balancing weights to relative loss changes.
    rho_prob : float, default=0.9999
        Probability of retaining the previous adaptive weights in the
        random lookback step.
    eps : float, default=1e-12
        Small constant used to improve numerical stability.
    seed : int, default=42
        Seed for the CPU random number generator used by the
        random lookback mechanism.

    Attributes
    ----------
    lambdas : list[float]
        Current adaptive weights for the data and physics losses.
        Both weights are initialised to 1.0.
    l0 : list[float] or None
        Initial loss values used as the long-term balancing reference.
    l_prev : list[float] or None
        Previous loss values used as the short-term balancing reference.
    """

    def __init__(
        self,
        alpha: float = 0.999,
        temperature: float = 1.0,
        rho_prob: float = 0.9999,
        eps: float = 1e-12,
        seed: int = 42,
    ):
        self.alpha = float(alpha)
        self.T = float(temperature)
        self.rho_prob = float(rho_prob)
        self.eps = float(eps)

        # Use a dedicated generator so lookback sampling is independent
        # of the random-number streams used by model training.
        self.rng = torch.Generator(device="cpu")
        self.rng.manual_seed(seed)

        # Initialise both objective weights equally.
        self.lambdas = [1.0, 1.0]

        # Loss references are established during the first update.
        self.l0: list[float] | None = None
        self.l_prev: list[float] | None = None

    def _softmax_balance(
        self,
        l_curr: list[float],
        l_ref: list[float],
    ) -> list[float]:
        """Calculate normalised weights from relative loss changes.

        The current loss values are compared against a reference set.
        A softmax transformation converts these relative loss ratios
        into positive balancing weights whose sum is approximately
        equal to the number of objectives.

        Parameters
        ----------
        l_curr : list[float]
            Current loss values.
        l_ref : list[float]
            Reference loss values, such as the initial or previous
            loss values.

        Returns
        -------
        list[float]
            Softmax-based balancing weights, scaled by the number
            of objectives.
        """
        m = len(l_curr)

        # Larger relative loss ratios receive larger softmax weights.
        logits = [
            l_curr[i] / (self.T * l_ref[i] + self.eps)
            for i in range(m)
        ]

        # Subtract the maximum logit to improve numerical stability.
        max_logit = max(logits)
        exps = [
            torch.exp(torch.tensor(z - max_logit)).item()
            for z in logits
        ]
        denom = sum(exps) + self.eps

        # Scale the weights so that their sum is approximately m.
        return [m * e / denom for e in exps]

    @torch.no_grad()
    def update(
        self,
        loss_data: torch.Tensor,
        loss_phys: torch.Tensor,
    ) -> tuple[float, float]:
        """Update the adaptive weights for the data and physics losses.

        The update combines balancing estimates based on the previous
        losses and the initial losses. A Bernoulli random variable
        controls the random lookback mechanism.

        Parameters
        ----------
        loss_data : torch.Tensor
            Current scalar data-fitting loss.
        loss_phys : torch.Tensor
            Current scalar physics residual loss.

        Returns
        -------
        tuple[float, float]
            Updated weights in the order
            ``(lambda_data, lambda_phys)``.

        Notes
        -----
        The first call establishes the initial and previous loss
        references. No adaptive reweighting is performed until a
        subsequent call.

        The ``rho`` variable selects between retaining the previous
        adaptive weights and using the previous-loss balancing
        estimate. The resulting value is then combined with the
        initial-loss balancing estimate through exponential smoothing.
        """
        # Convert detached scalar losses to Python floats because
        # weight adaptation does not participate in gradient computation.
        l_curr = [
            float(loss_data.detach().item()),
            float(loss_phys.detach().item()),
        ]

        # Initialise both loss references on the first update.
        if self.l0 is None:
            self.l0 = list(l_curr)
            self.l_prev = list(l_curr)
            return self.lambdas[0], self.lambdas[1]

        # Estimate balancing weights relative to previous and initial losses.
        bal_prev = self._softmax_balance(l_curr, self.l_prev)
        bal_0 = self._softmax_balance(l_curr, self.l0)

        # Randomly determine whether to retain the previous adaptive weights.
        rho = (
            1.0
            if torch.rand(1, generator=self.rng).item() < self.rho_prob
            else 0.0
        )

        new_lambdas = []
        for i in range(2):
            # Random lookback: retain the previous weight or use the
            # balancing estimate based on the previous loss values.
            l_hist = rho * self.lambdas[i] + (1.0 - rho) * bal_prev[i]

            # Smooth the lookback result towards the initial-loss estimate.
            lam_i = self.alpha * l_hist + (1.0 - self.alpha) * bal_0[i]
            new_lambdas.append(lam_i)

        self.lambdas = new_lambdas

        # Advance the short-term reference for the next update.
        self.l_prev = list(l_curr)

        return self.lambdas[0], self.lambdas[1]
