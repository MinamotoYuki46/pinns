import time
from pathlib import Path
import numpy as np
import torch

from src.model import FourierPINN
from src.losses import compute_kinematics, physics_residual_loss, data_loss_fn, ReLoBRaLo
from src.metrics import evaluate_reconstruction


VARIANT_SPECS = {
    "A": {"adaptive": False, "loss_type": "mse"},
    "B": {"adaptive": True,  "loss_type": "mse"},
    "C": {"adaptive": False, "loss_type": "huber"},
    "D": {"adaptive": True,  "loss_type": "huber"},
}


def train_single_run(
    record_path: str | Path,
    variant: str,
    run_seed: int,
    pinn_cfg: dict,
    device_str: str = "cuda",
    history_out_path: str | Path | None = None,
    log_every: int = 200,
) -> dict:
    if variant not in VARIANT_SPECS:
        raise ValueError(f"Varian tidak dikenal: {variant}")

    spec = VARIANT_SPECS[variant]
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")

    torch.manual_seed(run_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(run_seed)

    rec = np.load(record_path)
    t_np = rec["t"].astype(np.float32)
    u_true = rec["u_true"]
    v_true = rec["v_true"]
    a_obs_np = np.nan_to_num(rec["a_obs"], nan=0.0).astype(np.float32)
    obs_mask_np = rec["obs_mask"].astype(bool)
    a_ref = float(rec["a_ref"])
    f_nat = rec["f_nat"].tolist()
    duration = float(t_np[-1] + (t_np[1] - t_np[0]))

    M = torch.tensor(rec["M_design"], dtype=torch.float32, device=device)
    C = torch.tensor(rec["C_design"], dtype=torch.float32, device=device)
    K = torch.tensor(rec["K_design"], dtype=torch.float32, device=device)

    t_data = torch.tensor(t_np[:, None], dtype=torch.float32, device=device, requires_grad=True)
    a_obs = torch.tensor(a_obs_np, dtype=torch.float32, device=device)
    obs_mask = torch.tensor(obs_mask_np, dtype=torch.bool, device=device)

    # Titik kolokasi deterministik per run_seed pada [0, t_end]
    rng_col = np.random.default_rng(run_seed + 10000)
    t_col_np = rng_col.uniform(0.0, float(t_np[-1]), size=(int(pinn_cfg["n_collocation"]), 1)).astype(np.float32)
    t_col = torch.tensor(t_col_np, dtype=torch.float32, device=device, requires_grad=True)

    model = FourierPINN(
        f_nat=f_nat,
        duration=duration,
        a_ref=a_ref,
        hidden_layers=int(pinn_cfg["hidden_layers"]),
        hidden_units=int(pinn_cfg["hidden_units"]),
    ).to(device)

    lr = float(pinn_cfg["lr"])
    decay_rate = float(pinn_cfg["lr_decay_rate"])
    decay_steps = float(pinn_cfg["lr_decay_steps"])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(
        optimizer, gamma=decay_rate ** (1.0 / decay_steps)
    )

    balancer = None
    if spec["adaptive"]:
        balancer = ReLoBRaLo(
            alpha=float(pinn_cfg["relobralo_alpha"]),
            temperature=float(pinn_cfg["relobralo_T"]),
            rho_prob=float(pinn_cfg["relobralo_rho"]),
            seed=run_seed,
        )

    lam_data = float(pinn_cfg["lambda_data_fixed"])
    lam_phys = float(pinn_cfg["lambda_phys_fixed"])
    huber_delta = float(pinn_cfg["huber_delta"])
    epochs = int(pinn_cfg["epochs"])

    hist_epochs = []
    hist_ldata = []
    hist_lphys = []
    hist_wdata = []
    hist_wphys = []

    t_start = time.perf_counter()
    model.train()

    for ep in range(epochs):
        optimizer.zero_grad(set_to_none=True)

        # 1. Loss data pada titik bersensor
        _, _, a_pred_data = compute_kinematics(model, t_data)
        l_data = data_loss_fn(
            a_pred=a_pred_data,
            a_target=a_obs,
            obs_mask=obs_mask,
            a_ref=a_ref,
            loss_type=spec["loss_type"],
            huber_delta=huber_delta,
        )

        # 2. Loss fisika pada titik kolokasi
        u_col, v_col, a_col = compute_kinematics(model, t_col)
        l_phys = physics_residual_loss(u_col, v_col, a_col, M, C, K, a_ref)

        # 3. Pembaruan bobot adaptif (jika ReLoBRaLo)
        if balancer is not None:
            lam_data, lam_phys = balancer.update(l_data, l_phys)

        loss_total = lam_data * l_data + lam_phys * l_phys
        loss_total.backward()
        optimizer.step()
        scheduler.step()

        if ep % log_every == 0 or ep == epochs - 1:
            hist_epochs.append(ep)
            hist_ldata.append(float(l_data.item()))
            hist_lphys.append(float(l_phys.item()))
            hist_wdata.append(float(lam_data))
            hist_wphys.append(float(lam_phys))

    elapsed = time.perf_counter() - t_start

    # Evaluasi akhir pada grid waktu t_data
    model.eval()
    t_eval = torch.tensor(t_np[:, None], dtype=torch.float32, device=device, requires_grad=True)
    u_pred_t, v_pred_t, _ = compute_kinematics(model, t_eval)
    u_pred = u_pred_t.detach().cpu().numpy()
    v_pred = v_pred_t.detach().cpu().numpy()

    metrics = evaluate_reconstruction(u_true, v_true, u_pred, v_pred)

    if history_out_path is not None:
        Path(history_out_path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            history_out_path,
            epochs=np.array(hist_epochs, dtype=np.int32),
            loss_data=np.array(hist_ldata, dtype=np.float32),
            loss_phys=np.array(hist_lphys, dtype=np.float32),
            lambda_data=np.array(hist_wdata, dtype=np.float32),
            lambda_phys=np.array(hist_wphys, dtype=np.float32),
            u_pred=u_pred.astype(np.float32),
            v_pred=v_pred.astype(np.float32),
        )

    return {
        **metrics,
        "final_loss_data": hist_ldata[-1],
        "final_loss_phys": hist_lphys[-1],
        "final_lambda_data": hist_wdata[-1],
        "final_lambda_phys": hist_wphys[-1],
        "elapsed_sec": elapsed,
    }
