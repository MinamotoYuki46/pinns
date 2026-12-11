
import numpy as np
from scipy.linalg import expm


def run_rts_smoother(
    t: np.ndarray,
    a_obs: np.ndarray,
    obs_mask: np.ndarray,
    M: np.ndarray,
    C: np.ndarray,
    K: np.ndarray,
    a_ref: float,
    q_var: float = 1e-10,
    r_rel: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Reconstruct structural displacements and velocities using an
    acceleration-driven Rauch-Tung-Striebel (RTS) smoother.

    Methodology
    -----------
    The structural dynamics are represented by a linear state-space model:

        M * u_ddot + C * u_dot + K * u = 0

    where the state vector consists of structural displacements and
    velocities:

        x = [u, v]^T

    The continuous-time state-space representation is:

        dx/dt = Ac * x

    Acceleration measurements are incorporated through a linear
    observation model:

        a = H_full * x + noise

    A Kalman filter performs forward state estimation using the available
    acceleration measurements. Missing observations are handled by
    skipping the measurement update at the corresponding time steps.

    A backward RTS smoothing pass then incorporates future observations
    to refine the estimated states over the entire observation interval.

    Noise Model
    -----------
    The process noise covariance is approximated by:

        Q = q_var * I

    The measurement noise variance is scaled using the reference
    acceleration magnitude:

        r_var = (r_rel * max(a_ref, 1e-6))^2

    This formulation allows the measurement noise level to be expressed
    relative to the characteristic acceleration scale.

    Numerical Considerations
    ------------------------
    - The continuous-time state transition matrix is discretised using
      the matrix exponential.
    - The Kalman covariance update uses the Joseph form to improve
      numerical symmetry and positive-semidefinite preservation.
    - Linear systems are solved using np.linalg.solve rather than
      explicitly computing matrix inverses for Kalman gain calculations.
    - The initial state covariance is deliberately broad to represent
      uncertainty in the initial structural state.

    Parameters
    ----------
    t : np.ndarray
        Time coordinates of the observation sequence, assumed to be
        uniformly sampled.
    a_obs : np.ndarray
        Acceleration observations for the structural degrees of freedom.
        Missing entries are identified through obs_mask.
    obs_mask : np.ndarray
        Boolean observation-availability mask. True indicates that the
        corresponding acceleration measurement is available.
    M : np.ndarray
        Structural mass matrix.
    C : np.ndarray
        Structural viscous damping matrix.
    K : np.ndarray
        Structural stiffness matrix.
    a_ref : float
        Reference acceleration scale used to determine the measurement
        noise variance.
    q_var : float, optional
        Scalar process noise covariance parameter. Defaults to 1e-10.
    r_rel : float, optional
        Relative measurement noise standard deviation with respect to
        the reference acceleration scale. Defaults to 0.15.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        A tuple containing:
        - u_pred: Estimated structural displacements, shape (n_samples, 2).
        - v_pred: Estimated structural velocities, shape (n_samples, 2).

    Notes
    -----
    The smoother assumes a known linear structural model and does not
    explicitly estimate acceleration as an independent state variable.
    The acceleration observations are used to infer displacement and
    velocity through the structural equations of motion.
    """

    n_samples = len(t)
    dt = float(t[1] - t[0])
    M_inv = np.linalg.inv(M)

    # Construct the continuous-time state transition matrix.
    # The state vector is defined as x = [u1, u2, v1, v2]^T.
    # Its first two components represent displacement, while the
    # remaining components represent velocity.
    Ac = np.zeros((4, 4), dtype=np.float64)
    Ac[:2, 2:] = np.eye(2)
    Ac[2:, :2] = -M_inv @ K
    Ac[2:, 2:] = -M_inv @ C

    # Discretise the continuous-time dynamics using the exact
    # matrix exponential for the assumed linear, time-invariant system.
    F = expm(Ac * dt)

    # Construct the full acceleration observation matrix.
    # From the equations of motion:
    #
    #   a = -M^(-1) K u - M^(-1) C v
    #
    # Therefore, acceleration can be expressed as a linear
    # function of the displacement and velocity state variables.
    H_full = np.zeros((2, 4), dtype=np.float64)
    H_full[:, :2] = -M_inv @ K
    H_full[:, 2:] = -M_inv @ C

    # Define process and measurement noise covariance matrices.
    # The process noise is modelled as isotropic state-space noise.
    Q = np.eye(4, dtype=np.float64) * q_var

    # Scale the measurement noise variance relative to the reference
    # acceleration magnitude, with a small lower bound to prevent
    # numerical degeneration when the reference scale approaches zero.
    r_var = (r_rel * max(a_ref, 1e-6)) ** 2

    # Allocate storage for the filtered and predicted state estimates
    # and their corresponding error covariance matrices.
    x_filt = np.zeros((n_samples, 4), dtype=np.float64)
    P_filt = np.zeros((n_samples, 4, 4), dtype=np.float64)
    x_pred = np.zeros((n_samples, 4), dtype=np.float64)
    P_pred = np.zeros((n_samples, 4, 4), dtype=np.float64)

    # Initialise the state covariance with relatively large uncertainty.
    # The displacement and velocity estimates initially have zero mean,
    # but their actual initial values are treated as uncertain.
    P0 = np.diag([1.0, 1.0, 10.0, 10.0])

    # ------------------------------------------------------------
    # Forward pass: Kalman filtering
    # ------------------------------------------------------------
    for k in range(n_samples):
        if k == 0:
            # Initialise the predicted state at the beginning of the
            # observation interval.
            xp = np.zeros(4, dtype=np.float64)
            Pp = P0.copy()
        else:
            # Propagate the previous filtered state through the
            # discrete-time structural dynamics.
            xp = F @ x_filt[k - 1]
            Pp = F @ P_filt[k - 1] @ F.T + Q

        x_pred[k] = xp
        P_pred[k] = Pp

        # Select the available acceleration measurements at the current
        # time step. This supports partial or completely missing
        # observations without introducing artificial measurement values.
        active = obs_mask[k]
        if np.any(active):
            Hk = H_full[active]
            zk = a_obs[k, active]
            Rk = np.eye(Hk.shape[0], dtype=np.float64) * r_var

            # Compute the innovation covariance and Kalman gain.
            # The linear system is solved directly to avoid explicitly
            # inverting the innovation covariance matrix.
            S = Hk @ Pp @ Hk.T + Rk
            K_gain = np.linalg.solve(S, Hk @ Pp).T

            # Calculate the measurement innovation: the difference
            # between the observed acceleration and its predicted value.
            innov = zk - Hk @ xp

            # Update the state estimate using the Kalman gain.
            xf = xp + K_gain @ innov

            # Apply the Joseph-form covariance update.
            # This formulation is preferred over the simplified
            # covariance update because it improves numerical
            # symmetry and positive-semidefinite preservation.
            IKH = np.eye(4) - K_gain @ Hk
            Pf = IKH @ Pp @ IKH.T + K_gain @ Rk @ K_gain.T
        else:
            # Skip the measurement update when no acceleration
            # observations are available at the current time step.
            # The state estimate therefore relies entirely on
            # the model-based prediction.
            xf = xp
            Pf = Pp

        x_filt[k] = xf
        P_filt[k] = Pf

    # ------------------------------------------------------------
    # Backward pass: Rauch-Tung-Striebel smoothing
    # ------------------------------------------------------------
    # Initialise the smoothed state with the final filtered estimate.
    # The backward recursion then incorporates future information
    # into earlier state estimates.
    x_smooth = np.zeros_like(x_filt)
    x_smooth[-1] = x_filt[-1]

    for k in range(n_samples - 2, -1, -1):
        # Compute the RTS smoothing gain from the filtered covariance
        # at the current time step and the predicted covariance
        # at the next time step.
        Gk = np.linalg.solve(P_pred[k + 1], F @ P_filt[k]).T

        # Refine the current state estimate using the difference
        # between the next smoothed state and its forward prediction.
        x_smooth[k] = x_filt[k] + Gk @ (
            x_smooth[k + 1] - x_pred[k + 1]
        )

    # Separate the smoothed state vector into displacement and velocity.
    u_pred = x_smooth[:, :2]
    v_pred = x_smooth[:, 2:]

    return u_pred, v_pred
