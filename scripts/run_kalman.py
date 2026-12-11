import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.kalman import run_rts_smoother
from src.metrics import evaluate_reconstruction


def main():
    data_dir = ROOT / "data"
    rec_dir = data_dir / "records"
    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(data_dir / "manifest.csv")
    rows = []

    for _, row in manifest.iterrows():
        rec_id = row["record_id"]
        rec = np.load(rec_dir / f"{rec_id}.npz")

        t0 = time.perf_counter()
        u_pred, v_pred = run_rts_smoother(
            t=rec["t"],
            a_obs=rec["a_obs"],
            obs_mask=rec["obs_mask"],
            M=rec["M_design"],
            C=rec["C_design"],
            K=rec["K_design"],
            a_ref=float(rec["a_ref"]),
        )
        elapsed = time.perf_counter() - t0

        metrics = evaluate_reconstruction(
            u_true=rec["u_true"],
            v_true=rec["v_true"],
            u_pred=u_pred,
            v_pred=v_pred,
        )

        rows.append({
            "run_id": f"{rec_id}_vRTS",
            "record_id": rec_id,
            "split": row["split"],
            "group": row["group"],
            "condition": row["condition"],
            "sensor": row["sensor_label"],
            "seed": int(row["seed"]),
            "variant": "RTS",
            **metrics,
            "elapsed_sec": elapsed,
        })

    df = pd.DataFrame(rows)
    out_csv = res_dir / "results_kalman.csv"
    df.to_csv(out_csv, index=False)

    exp_df = df[df["split"] == "experiment"]
    summary = (
        exp_df.groupby(["group", "condition"])[["nrmse_u_avg", "nrmse_v_avg"]]
        .mean()
        .round(4)
    )
    print(f"Selesai menjalankan RTS Smoother pada {len(df)} rekaman -> {out_csv}\n")
    print("Ringkasan rata-rata NRMSE RTS Smoother (experiment):")
    print(summary.to_string())


if __name__ == "__main__":
    main()
