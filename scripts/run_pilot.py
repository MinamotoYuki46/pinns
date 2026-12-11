import argparse
import copy
import sys
from pathlib import Path
import yaml
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.trainer import train_single_run


def run_sanity(cfg: dict, rec_dir: Path, device: str):
    print("=== [1] SANITY CHECK: Data Bersih 2 Sensor (Varian A) ===")
    p_cfg = copy.deepcopy(cfg["pinn"])
    p_cfg["epochs"] = 10000
    res = train_single_run(
        record_path=rec_dir / f"pilot_clean_dual_lt12_s{cfg['seeds']['pilot']}.npz",
        variant="A",
        run_seed=cfg["seeds"]["pilot"],
        pinn_cfg=p_cfg,
        device_str=device,
    )
    print(f"Selesai dalam {res['elapsed_sec']:.1f}s")
    print(f"NRMSE u1={res['nrmse_u1']:.5f}, u2={res['nrmse_u2']:.5f}, v1={res['nrmse_v1']:.5f}, v2={res['nrmse_v2']:.5f}")
    if res["nrmse_u_avg"] > 0.02:
        print("PERINGATAN: NRMSE masih > 2%, periksa konvergensi sebelum lanjut!")
    else:
        print("OK: Sanity check lolos (< 2%).")


def run_benchmark(cfg: dict, rec_dir: Path, device: str):
    print("\n=== [2] BENCHMARK KECEPATAN (1.000 Epoch) ===")
    rec_path = rec_dir / f"pilot_base_lt1_s{cfg['seeds']['pilot']}.npz"
    for units in [64, 128]:
        p_cfg = copy.deepcopy(cfg["pinn"])
        p_cfg["hidden_units"] = units
        p_cfg["epochs"] = 1000
        res = train_single_run(
            record_path=rec_path,
            variant="B",
            run_seed=cfg["seeds"]["pilot"],
            pinn_cfg=p_cfg,
            device_str=device,
        )
        est_10k = res["elapsed_sec"] * 10 / 60.0
        est_20k = res["elapsed_sec"] * 20 / 60.0
        print(f"MLP 4x{units}: {res['elapsed_sec']:.2f}s / 1k epoch | Est. 1 run: {est_10k:.2f}m (10k) / {est_20k:.2f}m (20k)")


def run_grid(cfg: dict, rec_dir: Path, out_dir: Path, device: str):
    print("\n=== [3] PILOT GRID UNTUK PENGUNCIAN HYPERPARAMETER ===")
    pilot_seed = cfg["seeds"]["pilot"]
    rec_base = rec_dir / f"pilot_base_lt1_s{pilot_seed}.npz"
    rec_spike = rec_dir / f"pilot_spike_lt1_s{pilot_seed}.npz"

    experiments = []

    # A. Cek ukuran jaringan & jumlah epoch pada kondisi dasar (Varian A & B)
    for units in [64, 128]:
        for epochs in [10000, 20000]:
            for var in ["A", "B"]:
                experiments.append((
                    f"arch_4x{units}_ep{epochs}", "base", rec_base, var,
                    {"hidden_units": units, "epochs": epochs}
                ))

    # B. Cek bobot tetap (Varian A pada kondisi dasar)
    for w_d, w_p in [(1.0, 1.0), (0.1, 10.0)]:
        experiments.append((
            f"fixed_w_{w_d}_{w_p}", "base", rec_base, "A",
            {"lambda_data_fixed": w_d, "lambda_phys_fixed": w_p}
        ))

    # C. Cek suhu ReLoBRaLo T (Varian B pada dasar & spike)
    for T_val in [0.1, 1.0]:
        for cond_name, rpath in [("base", rec_base), ("spike", rec_spike)]:
            experiments.append((
                f"relobralo_T{T_val}", cond_name, rpath, "B",
                {"relobralo_T": T_val}
            ))

    # D. Cek Huber delta (Varian C & D pada dasar & spike)
    for delta in [0.1, 0.25, 0.5]:
        for var in ["C", "D"]:
            for cond_name, rpath in [("base", rec_base), ("spike", rec_spike)]:
                experiments.append((
                    f"huber_d{delta}", cond_name, rpath, var,
                    {"huber_delta": delta}
                ))

    rows = []
    hist_dir = out_dir / "pilot_histories"
    for idx, (tag, cond_name, rpath, var, overrides) in enumerate(experiments, 1):
        p_cfg = copy.deepcopy(cfg["pinn"])
        p_cfg.update(overrides)
        run_tag = f"{idx:02d}_{tag}_{cond_name}_v{var}"
        res = train_single_run(
            record_path=rpath,
            variant=var,
            run_seed=pilot_seed,
            pinn_cfg=p_cfg,
            device_str=device,
            history_out_path=hist_dir / f"{run_tag}.npz",
        )
        rows.append({
            "run_tag": run_tag,
            "experiment": tag,
            "condition": cond_name,
            "variant": var,
            "nrmse_u_avg": round(res["nrmse_u_avg"], 4),
            "nrmse_v_avg": round(res["nrmse_v_avg"], 4),
            "nrmse_u1": round(res["nrmse_u1"], 4),
            "nrmse_u2": round(res["nrmse_u2"], 4),
            "final_w_data": round(res["final_lambda_data"], 3),
            "final_w_phys": round(res["final_lambda_phys"], 3),
            "elapsed_sec": round(res["elapsed_sec"], 1),
        })
        print(f"[{idx}/{len(experiments)}] {run_tag} -> u_avg={res['nrmse_u_avg']:.4f}, v_avg={res['nrmse_v_avg']:.4f} ({res['elapsed_sec']:.1f}s)")

    df = pd.DataFrame(rows)
    out_csv = out_dir / "results_pilot.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nHasil pilot tersimpan di: {out_csv}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["sanity", "bench", "grid", "all"], default="all")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    with open(ROOT / "configs" / "locked_config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    rec_dir = ROOT / "data" / "records"
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.stage in ("sanity", "all"):
        run_sanity(cfg, rec_dir, args.device)
    if args.stage in ("bench", "all"):
        run_benchmark(cfg, rec_dir, args.device)
    if args.stage in ("grid", "all"):
        run_grid(cfg, rec_dir, out_dir, args.device)


if __name__ == "__main__":
    main()
