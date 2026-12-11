import numpy as np


def compute_nrmse(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-12) -> float:
    rmse = np.sqrt(np.mean((y_pred - y_true) ** 2))
    denom = np.sqrt(np.mean(y_true ** 2)) + eps
    return float(rmse / denom)


def evaluate_reconstruction(
    u_true: np.ndarray,
    v_true: np.ndarray,
    u_pred: np.ndarray,
    v_pred: np.ndarray,
) -> dict:
    nrmse_u1 = compute_nrmse(u_true[:, 0], u_pred[:, 0])
    nrmse_u2 = compute_nrmse(u_true[:, 1], u_pred[:, 1])
    nrmse_v1 = compute_nrmse(v_true[:, 0], v_pred[:, 0])
    nrmse_v2 = compute_nrmse(v_true[:, 1], v_pred[:, 1])

    return {
        "nrmse_u1": nrmse_u1,
        "nrmse_u2": nrmse_u2,
        "nrmse_v1": nrmse_v1,
        "nrmse_v2": nrmse_v2,
        "nrmse_u_avg": 0.5 * (nrmse_u1 + nrmse_u2),
        "nrmse_v_avg": 0.5 * (nrmse_v1 + nrmse_v2),
    }
