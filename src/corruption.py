import numpy as np

def corrupt_acceleration(
    a_clean: np.ndarray,
    sensors: list[int],
    snr_db: float | None,
    missing_rate: float,
    seed: int,
    angle_deg: float = 0.0,
    add_spike: bool = False,
    add_block_drop: bool = False,
) -> dict:
    rng = np.random.default_rng(seed)
    n_samples, n_dof = a_clean.shape

    # 1. Sensor-Equipped Floor Mask
    sensor_mask = np.zeros((n_samples, n_dof), dtype=bool)
    sensor_mask[:, sensors] = True

    a = a_clean.copy()

    # 2. Horizontal Orientation Error
    if angle_deg != 0.0:
        a = a * np.cos(np.deg2rad(angle_deg))

    # 3. Noise Gaussian per Channel based on SNR
    if snr_db is not None:
        for ch in sensors:
            sig_power = np.mean(a[:, ch] ** 2)
            noise_std = np.sqrt(sig_power / (10.0 ** (snr_db / 10.0)))
            a[:, ch] += rng.normal(0.0, noise_std, size=n_samples)

    # 4. Spike: 5% sample, amplitudo 5 x RMS signal
    if add_spike:
        n_spikes = max(1, int(round(0.05 * n_samples)))
        for ch in sensors:
            rms = np.sqrt(np.mean(a[:, ch] ** 2))
            spike_idx = rng.choice(n_samples, size=n_spikes, replace=False)
            signs = rng.choice([-1.0, 1.0], size=n_spikes)
            a[spike_idx, ch] += signs * 5.0 * rms

    # 5. Random and/or Contiguous Block Missing Data (10% of Duration)
    obs_mask = sensor_mask.copy()
    for ch in sensors:
        if missing_rate > 0.0:
            n_drop = int(round(missing_rate * n_samples))
            drop_idx = rng.choice(n_samples, size=n_drop, replace=False)
            obs_mask[drop_idx, ch] = False

        if add_block_drop:
            block_len = max(1, int(round(0.10 * n_samples)))
            start = int(rng.integers(0, n_samples - block_len + 1))
            obs_mask[start : start + block_len, ch] = False

    a_obs = np.where(obs_mask, a, np.nan)

    # Reference Scale Based on the Median Absolute Value of Observed Samples
    valid_vals = np.abs(a_obs[obs_mask])
    a_ref = float(np.median(valid_vals)) if valid_vals.size > 0 else 1.0

    return {
        "a_obs": a_obs,
        "obs_mask": obs_mask,
        "a_ref": a_ref,
    }
