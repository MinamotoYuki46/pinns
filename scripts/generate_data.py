
import sys
from pathlib import Path
import yaml
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.physics import build_matrices, natural_frequencies, simulate_free_vibration
from src.corruption import corrupt_acceleration


def build_condition_list() -> list[dict]:
    """
    Construct the experimental condition matrix.

    Experimental groups
    -------------------
    1. Main group (8 conditions):
       Evaluates reconstruction performance under different missing-data
       rates, signal-to-noise ratios, and single-floor sensor placements.

    2. Stress-test group (10 conditions):
       Evaluates robustness against sensor misalignment, impulsive noise,
       contiguous data loss, reduced structural stiffness, and their
       combined effects.

    3. Ideal-reference group (1 condition):
       Provides a dual-sensor reference condition for comparison with
       single-sensor configurations.

    Returns
    -------
    list[dict]
        Experimental conditions, each containing sensor configuration,
        data-corruption parameters, and structural modification settings.
    """
    conditions = []

    # 1. Main experimental group (8 conditions)
    for miss in [0.75, 0.90]:
        for snr in [20.0, 10.0]:
            for floor_idx, floor_name in [(0, "lt1"), (1, "lt2")]:
                conditions.append({
                    "group": "utama",
                    "condition": f"miss{int(miss*100)}_snr{int(snr)}",
                    "sensor_label": floor_name,
                    "sensors": [floor_idx],
                    "missing_rate": miss,
                    "snr_db": snr,
                    "angle_deg": 0.0,
                    "add_spike": False,
                    "add_block_drop": False,
                    "k_scale": 1.0,
                })

    # 2. Stress-test group (10 conditions)
    # All stress tests use the baseline configuration:
    # 75% missing data and 20 dB SNR.
    stress_specs = [
        ("salah_arah", dict(angle_deg=20.0)),
        ("spike", dict(add_spike=True)),
        ("blok_hilang", dict(add_block_drop=True)),
        ("k_turun10", dict(k_scale=0.90)),
        ("gabungan", dict(angle_deg=20.0, add_spike=True, add_block_drop=True, k_scale=0.90)),
    ]
    for cond_name, overrides in stress_specs:
        for floor_idx, floor_name in [(0, "lt1"), (1, "lt2")]:
            item = {
                "group": "stres",
                "condition": cond_name,
                "sensor_label": floor_name,
                "sensors": [floor_idx],
                "missing_rate": 0.75,
                "snr_db": 20.0,
                "angle_deg": 0.0,
                "add_spike": False,
                "add_block_drop": False,
                "k_scale": 1.0,
            }
            item.update(overrides)
            conditions.append(item)

    # 3. Ideal-reference group (1 condition)
    # Uses both floor sensors with 75% missing data and 20 dB SNR.
    conditions.append({
        "group": "ideal",
        "condition": "dual_miss75_snr20",
        "sensor_label": "lt12",
        "sensors": [0, 1],
        "missing_rate": 0.75,
        "snr_db": 20.0,
        "angle_deg": 0.0,
        "add_spike": False,
        "add_block_drop": False,
        "k_scale": 1.0,
    })

    return conditions


def main():
    """Generate clean and corrupted acceleration records for all experiments."""
    with open(ROOT / "configs" / "locked_config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    out_dir = ROOT / "data"
    rec_dir = out_dir / "records"
    rec_dir.mkdir(parents=True, exist_ok=True)

    p = cfg["physics"]
    M_des, C_des, K_des = build_matrices(p["m1"], p["m2"], p["k1"], p["k2"], p["c1"], p["c2"])
    f_nat = natural_frequencies(M_des, K_des)

    # Cache clean simulations for the nominal and reduced-stiffness cases.
    # Reusing these simulations avoids redundant numerical integration
    # across experimental conditions with identical structural parameters.
    sim_cache = {
        1.0: simulate_free_vibration(cfg, k_scale=1.0),
        0.9: simulate_free_vibration(cfg, k_scale=0.9),
    }

    rows = []

    # --- Pilot dataset (dedicated pilot seed) ---
    pilot_seed = cfg["seeds"]["pilot"]
    pilot_specs = [
        ("pilot", "clean_dual", "lt12", [0, 1], 0.0, None, False, False),
        ("pilot", "base_lt1", "lt1", [0], 0.75, 20.0, False, False),
        ("pilot", "spike_lt1", "lt1", [0], 0.75, 20.0, True, False),
    ]
    for grp, cname, slabel, sens, miss, snr, spk, blk in pilot_specs:
        sim = sim_cache[1.0]
        corr = corrupt_acceleration(
            sim["a_clean"], sens, snr, miss, seed=pilot_seed, add_spike=spk, add_block_drop=blk
        )
        rec_id = f"{grp}_{cname}_{slabel}_s{pilot_seed}"
        np.savez_compressed(
            rec_dir / f"{rec_id}.npz",
            t=sim["t"],
            u_true=sim["u"],
            v_true=sim["v"],
            a_clean=sim["a_clean"],
            a_obs=corr["a_obs"],
            obs_mask=corr["obs_mask"],
            a_ref=np.array(corr["a_ref"]),
            M_design=M_des,
            C_design=C_des,
            K_design=K_des,
            f_nat=f_nat,
        )
        rows.append({
            "record_id": rec_id,
            "split": "pilot",
            "group": grp,
            "condition": cname,
            "sensor_label": slabel,
            "seed": pilot_seed,
            "a_ref": corr["a_ref"],
            "n_obs": int(corr["obs_mask"].sum()),
        })

    # --- Main experimental dataset (19 conditions x 3 seeds = 57 records) ---
    conditions = build_condition_list()
    for c_idx, cond in enumerate(conditions):
        for seed in cfg["seeds"]["experiment"]:
            sim = sim_cache[cond["k_scale"]]

            # Derive a deterministic, condition-specific seed to ensure
            # independent corruption patterns across experimental conditions.
            stream_seed = seed * 100 + c_idx
            corr = corrupt_acceleration(
                sim["a_clean"],
                sensors=cond["sensors"],
                snr_db=cond["snr_db"],
                missing_rate=cond["missing_rate"],
                seed=stream_seed,
                angle_deg=cond["angle_deg"],
                add_spike=cond["add_spike"],
                add_block_drop=cond["add_block_drop"],
            )
            rec_id = f"{cond['group']}_{cond['condition']}_{cond['sensor_label']}_s{seed}"
            np.savez_compressed(
                rec_dir / f"{rec_id}.npz",
                t=sim["t"],
                u_true=sim["u"],
                v_true=sim["v"],
                a_clean=sim["a_clean"],
                a_obs=corr["a_obs"],
                obs_mask=corr["obs_mask"],
                a_ref=np.array(corr["a_ref"]),
                M_design=M_des,
                C_design=C_des,
                K_design=K_des,
                f_nat=f_nat,
            )
            rows.append({
                "record_id": rec_id,
                "split": "experiment",
                "group": cond["group"],
                "condition": cond["condition"],
                "sensor_label": cond["sensor_label"],
                "seed": seed,
                "a_ref": corr["a_ref"],
                "n_obs": int(corr["obs_mask"].sum()),
            })

    manifest = pd.DataFrame(rows)
    manifest.to_csv(out_dir / "manifest.csv", index=False)
    print(f"Design natural frequencies: {f_nat[0]:.4f} Hz, {f_nat[1]:.4f} Hz")
    print(f"Total records generated: {len(manifest)} (pilot={(manifest['split']=='pilot').sum()}, experiment={(manifest['split']=='experiment').sum()})")


if __name__ == "__main__":
    main()
