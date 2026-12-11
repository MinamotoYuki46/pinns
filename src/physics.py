import numpy as np
from scipy.linalg import eigh
from scipy.integrate import solve_ivp

def build_matrices(
        m1: float, m2: float,
        k1: float, k2: float,
        c1: float, c2: float
):
    M = np.array([[m1, 0.0], [0.0, m2]], dtype=np.float64)
    K = np.array([[k1 + k2, -k2], [-k2, k2]], dtype=np.float64)
    C = np.array([[c1 + c2, -c2], [-c2, c2]], dtype=np.float64)
    return M, C, K

def natural_frequencies(M: np.ndarray, K: np.ndarray) -> np.ndarray:
    eigvals = eigh(K, M, eigvals_only=True)
    omega = np.sqrt(np.maximum(eigvals, 0.0))
    return omega / (2.0 * np.pi)


def simulate_free_vibration(
        cfg: dict,
        k_scale: float = 1.0,
) -> dict:
    p = cfg["physics"]
    M, C, K = build_matrices(
        p["m1"], p["m2"],
        p["k1"] * k_scale, p["k2"] * k_scale,
        p["c1"], p["c2"],
    )

    M_inv = np.linalg.inv(M)

    n_samples = int(round(p["duration"] * p["fs"]))
    t_eval = np.arange(n_samples, dtype=np.float64) / p["fs"]
    y0 = np.array([*p["u0"], *p["v0"]], dtype=np.float64)

    n_samples = int(round(p["duration"] * p["fs"]))
    t_eval = np.arange(n_samples, dtype=np.float64) / p["fs"]
    y0 = np.array([*p["u0"], *p["v0"]], dtype=np.float64)

    def rhs(_t, y):
        u = y[:2]
        v = y[2:]
        a = -M_inv @ (C @ v + K @ u)
        return np.concatenate([v, a])

    sol = solve_ivp(
        rhs,
        t_span=(0.0, t_eval[-1]),
        y0=y0,
        t_eval=t_eval,
        method="RK45",
        rtol=1e-9,
        atol=1e-12,
    )

    if not sol.success:
        raise RuntimeError(f"ODE solver failed: {sol.message}")

    u = sol.y[:2].T  # (N, 2)
    v = sol.y[2:].T  # (N, 2)
    a = (-M_inv @ (C @ v.T + K @ u.T)).T  # (N, 2)

    return {
        "t": t_eval,
        "u": u,
        "v": v,
        "a_clean": a,
        "M": M,
        "C": C,
        "K": K,
    }
