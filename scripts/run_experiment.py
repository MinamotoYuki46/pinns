import argparse
import os
import sys
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import yaml
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.trainer import train_single_run


VARIANTS = ["A", "B", "C", "D"]


def _worker_task(task: dict) -> dict:
    # Bagi worker ke GPU yang tersedia (misal cuda:0 dan cuda:1 pada T4 x2)
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if n_gpus > 0:
        device_str = f"cuda:{task['worker_slot'] % n_gpus}"
    else:
        device_str = "cpu"

    metrics = train_single_run(
        record_path=task["record_path"],
        variant=task["variant"],
        run_seed=task["run_seed"],
        pinn_cfg=task["pinn_cfg"],
        device_str=device_str,
        history_out_path=task["history_path"],
        log_every=200,
    )

    return {
        "run_id": task["run_id"],
        "record_id": task["record_id"],
        "split": task["split"],
        "group": task["group"],
        "condition": task["condition"],
        "sensor": task["sensor"],
        "seed": task["seed"],
        "variant": task["variant"],
        **metrics,
    }


def build_task_list(
    manifest: pd.DataFrame,
    cfg: dict,
    batch: str,
    completed_ids: set[str],
    rec_dir: Path,
    hist_dir: Path,
) -> list[dict]:
    exp_df = manifest[manifest["split"] == "experiment"].copy()

    if batch == "1":
        exp_df = exp_df[exp_df["group"].isin(["utama", "ideal"])]
    elif batch == "2":
        exp_df = exp_df[exp_df["group"] == "stres"]
    elif batch != "all":
        raise ValueError(f"Batch tidak dikenal: {batch}")

    tasks = []
    variant_offset = {"A": 1, "B": 2, "C": 3, "D": 4}

    for _, row in exp_df.iterrows():
        rec_id = row["record_id"]
        base_seed = int(row["seed"])

        for var in VARIANTS:
            run_id = f"{rec_id}_v{var}"
            if run_id in completed_ids:
                continue

            # Seed inisialisasi model deterministik per (rekaman, varian)
            run_seed = base_seed * 10 + variant_offset[var]
            tasks.append({
                "run_id": run_id,
                "record_id": rec_id,
                "split": row["split"],
                "group": row["group"],
                "condition": row["condition"],
                "sensor": row["sensor_label"],
                "seed": base_seed,
                "variant": var,
                "run_seed": run_seed,
                "record_path": str(rec_dir / f"{rec_id}.npz"),
                "history_path": str(hist_dir / f"{run_id}.npz"),
                "pinn_cfg": cfg["pinn"],
            })

    return tasks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", choices=["1", "2", "all"], default="all")
    parser.add_argument("--workers", type=int, default=4, help="Jumlah proses paralel (4 disarankan untuk T4 x2)")
    args = parser.parse_args()

    with open(ROOT / "configs" / "locked_config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    data_dir = ROOT / "data"
    rec_dir = data_dir / "records"
    res_dir = ROOT / "results"
    hist_dir = res_dir / "histories"
    res_dir.mkdir(parents=True, exist_ok=True)
    hist_dir.mkdir(parents=True, exist_ok=True)

    out_csv = res_dir / "results_pinn.csv"
    completed_ids: set[str] = set()
    if out_csv.exists():
        prev_df = pd.read_csv(out_csv)
        completed_ids = set(prev_df["run_id"].astype(str).tolist())
        print(f"Resume aktif: ditemukan {len(completed_ids)} run yang sudah selesai di {out_csv}")

    manifest = pd.read_csv(data_dir / "manifest.csv")
    tasks = build_task_list(manifest, cfg, args.batch, completed_ids, rec_dir, hist_dir)

    if not tasks:
        print("Semua run pada batch ini sudah selesai.")
        return

    for idx, t in enumerate(tasks):
        t["worker_slot"] = idx % max(1, args.workers)

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    print(f"Memulai batch='{args.batch}': {len(tasks)} run tersisa | workers={args.workers} | GPUs={n_gpus}")

    ctx = mp.get_context("spawn")
    done_count = 0

    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as executor:
        futures = {executor.submit(_worker_task, t): t["run_id"] for t in tasks}

        for fut in as_completed(futures):
            run_id = futures[fut]
            try:
                res_row = fut.result()
                row_df = pd.DataFrame([res_row])
                write_header = not out_csv.exists()
                row_df.to_csv(out_csv, mode="a", header=write_header, index=False)

                done_count += 1
                print(
                    f"[{done_count}/{len(tasks)}] {run_id} | "
                    f"u_avg={res_row['nrmse_u_avg']:.4f}, v_avg={res_row['nrmse_v_avg']:.4f} "
                    f"({res_row['elapsed_sec']:.1f}s)"
                )
            except Exception as exc:
                print(f"[ERROR] {run_id} gagal: {exc}")

    print(f"\nSelesai! Total hasil tersimpan di: {out_csv}")


if __name__ == "__main__":
    main()
