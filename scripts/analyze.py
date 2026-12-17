#!/usr/bin/env python3
"""
Rekap tabel statistik (CSV) dan plot diagnostik untuk eksperimen
rekonstruksi respons dinamis 2-DOF (PINN Varian A-D vs Kalman Filter / RTS).

Penggunaan standar (dari root repositori):
    python scripts/analyze.py

Opsi kustomisasi path:
    python scripts/analyze.py --results-dir results --output-dir results/analysis
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats


# =============================================================================
# Konstanta Tampilan & Urutan
# =============================================================================
GROUP_ORDER = {"ideal": 0, "utama": 1, "stres": 2}
METHOD_ORDER = ["A", "B", "C", "D", "Kalman"]
METHOD_LABELS = {
    "A": "PINN-A (Fixed MSE)",
    "B": "PINN-B (ReLoBRaLo MSE)",
    "C": "PINN-C (Fixed Huber)",
    "D": "PINN-D (ReLoBRaLo Huber)",
    "Kalman": "Kalman Filter (RTS)",
}
METHOD_COLORS = {
    "A": "#4C72B0",
    "B": "#55A868",
    "C": "#DD8452",
    "D": "#8172B3",
    "Kalman": "#C44E52",
}


# =============================================================================
# 1. Pemuatan & Validasi Data
# =============================================================================
def load_and_validate(
    pinn_paths: list[Path],
    kalman_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Muat results_pinn.csv (bisa >1 file untuk penggabungan batch) dan results_kalman.csv."""
    pinn_dfs = []
    for p in pinn_paths:
        if not p.exists():
            raise FileNotFoundError(f"File PINN tidak ditemukan: {p}")
        pinn_dfs.append(pd.read_csv(p))

    df_pinn = (
        pd.concat(pinn_dfs, ignore_index=True)
        .drop_duplicates(subset=["run_id"], keep="last")
        .reset_index(drop=True)
    )

    if not kalman_path.exists():
        raise FileNotFoundError(f"File Kalman tidak ditemukan: {kalman_path}")
    df_kf = pd.read_csv(kalman_path)
    df_kf_exp = df_kf[df_kf["split"] == "experiment"].copy().reset_index(drop=True)

    # Normalisasi nama metode agar seragam
    df_kf_exp["method"] = "Kalman"
    df_pinn["method"] = df_pinn["variant"].astype(str)

    # Validasi dasar
    n_pinn_null = int(df_pinn.isnull().sum().sum())
    n_kf_null = int(df_kf_exp.isnull().sum().sum())
    print(f"[INFO] PINN runs valid      : {len(df_pinn)} baris (null={n_pinn_null})")
    print(f"[INFO] Kalman exp valid     : {len(df_kf_exp)} baris (null={n_kf_null})")

    if n_pinn_null > 0 or n_kf_null > 0:
        print("[WARN] Ditemukan nilai kosong pada data eksperimen!")

    return df_pinn, df_kf_exp


# =============================================================================
# 2. Generasi Tabel Rekap CSV
# =============================================================================
def build_paired_tables(
    df_pinn: pd.DataFrame,
    df_kf_exp: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Buat tabel berpasangan (wide format per record_id) untuk u_avg dan v_avg."""
    idx_cols = ["group", "condition", "sensor", "seed", "record_id"]
    piv_u = df_pinn.pivot(index=idx_cols, columns="variant", values="nrmse_u_avg").reset_index()
    piv_v = df_pinn.pivot(index=idx_cols, columns="variant", values="nrmse_v_avg").reset_index()

    merged_u = piv_u.merge(
        df_kf_exp[["record_id", "nrmse_u_avg"]], on="record_id", how="inner"
    ).rename(columns={"nrmse_u_avg": "Kalman"})

    merged_v = piv_v.merge(
        df_kf_exp[["record_id", "nrmse_v_avg"]], on="record_id", how="inner"
    ).rename(columns={"nrmse_v_avg": "Kalman"})

    return merged_u, merged_v


def summarize_by_group(df_pinn: pd.DataFrame, df_kf_exp: pd.DataFrame) -> pd.DataFrame:
    """Ringkasan mean, std, median, dan IQR per kelompok (ideal, utama, stres)."""
    rows = []
    for grp in ["ideal", "utama", "stres"]:
        sub_p = df_pinn[df_pinn["group"] == grp]
        for var in ["A", "B", "C", "D"]:
            v_sub = sub_p[sub_p["variant"] == var]
            rows.append(_group_stat_row(grp, f"PINN-{var}", v_sub))
        sub_k = df_kf_exp[df_kf_exp["group"] == grp]
        rows.append(_group_stat_row(grp, "Kalman", sub_k))
    return pd.DataFrame(rows)


def _group_stat_row(grp: str, method: str, sub: pd.DataFrame) -> dict:
    return {
        "group": grp,
        "method": method,
        "n": len(sub),
        "u_mean": sub["nrmse_u_avg"].mean(),
        "u_std": sub["nrmse_u_avg"].std(ddof=1),
        "u_median": sub["nrmse_u_avg"].median(),
        "u_iqr": sub["nrmse_u_avg"].quantile(0.75) - sub["nrmse_u_avg"].quantile(0.25),
        "v_mean": sub["nrmse_v_avg"].mean(),
        "v_std": sub["nrmse_v_avg"].std(ddof=1),
        "v_median": sub["nrmse_v_avg"].median(),
        "v_iqr": sub["nrmse_v_avg"].quantile(0.75) - sub["nrmse_v_avg"].quantile(0.25),
        "elapsed_mean_sec": sub["elapsed_sec"].mean(),
    }


def summarize_by_scenario(
    merged_u: pd.DataFrame,
    merged_v: pd.DataFrame,
) -> pd.DataFrame:
    """Ringkasan 19 skenario (mean & std lintas 3 seed)."""
    rows = []
    for (grp, cond, sens), g_u in merged_u.groupby(["group", "condition", "sensor"], sort=False):
        g_v = merged_v[
            (merged_v["group"] == grp)
            & (merged_v["condition"] == cond)
            & (merged_v["sensor"] == sens)
        ]
        row = {"group": grp, "condition": cond, "sensor": sens, "n_seeds": len(g_u)}
        for m in METHOD_ORDER:
            row[f"{m}_u_mean"] = g_u[m].mean()
            row[f"{m}_u_std"] = g_u[m].std(ddof=1)
            row[f"{m}_v_mean"] = g_v[m].mean()
            row[f"{m}_v_std"] = g_v[m].std(ddof=1)

        best_pinn = min(["A", "B", "C", "D"], key=lambda x: row[f"{x}_u_mean"])
        row["best_PINN_u"] = f"PINN-{best_pinn}"
        row["best_overall_u"] = (
            "Kalman" if row["Kalman_u_mean"] < row[f"{best_pinn}_u_mean"] else f"PINN-{best_pinn}"
        )
        rows.append(row)

    df_scen = pd.DataFrame(rows)
    df_scen["grp_rank"] = df_scen["group"].map(GROUP_ORDER)
    df_scen = (
        df_scen.sort_values(["grp_rank", "condition", "sensor"])
        .drop(columns=["grp_rank"])
        .reset_index(drop=True)
    )
    return df_scen


def run_wilcoxon_tests(merged_u: pd.DataFrame) -> pd.DataFrame:
    """Uji Wilcoxon Signed-Rank berpasangan lintas ALL, UTAMA, dan STRES."""
    pairs = [
        ("A", "B"),
        ("A", "C"),
        ("A", "D"),
        ("B", "C"),
        ("B", "D"),
        ("C", "D"),
        ("A", "Kalman"),
        ("B", "Kalman"),
        ("C", "Kalman"),
        ("D", "Kalman"),
    ]
    subsets = [
        ("ALL", merged_u),
        ("UTAMA", merged_u[merged_u["group"] == "utama"]),
        ("STRES", merged_u[merged_u["group"] == "stres"]),
    ]

    rows = []
    for subset_name, sub_df in subsets:
        for m1, m2 in pairs:
            stat, pval = stats.wilcoxon(sub_df[m1], sub_df[m2])
            mean1 = sub_df[m1].mean()
            mean2 = sub_df[m2].mean()
            diff_pct = ((mean2 - mean1) / mean1) * 100.0
            sig = "***" if pval < 0.001 else ("**" if pval < 0.01 else ("*" if pval < 0.05 else "ns"))
            rows.append(
                {
                    "subset": subset_name,
                    "n": len(sub_df),
                    "method_1": m1,
                    "method_2": m2,
                    "mean_1": mean1,
                    "mean_2": mean2,
                    "diff_pct_m2_vs_m1": diff_pct,
                    "wilcoxon_W": stat,
                    "p_value": pval,
                    "significance": sig,
                }
            )
    return pd.DataFrame(rows)


def summarize_utama_factors(df_pinn: pd.DataFrame, df_kf_exp: pd.DataFrame) -> pd.DataFrame:
    """Disagregasi faktor kelompok Utama (berdasarkan lokasi sensor & tingkat degradasi)."""
    combined = pd.concat(
        [
            df_pinn[["group", "condition", "sensor", "method", "nrmse_u_avg", "nrmse_v_avg"]],
            df_kf_exp[["group", "condition", "sensor", "method", "nrmse_u_avg", "nrmse_v_avg"]],
        ],
        ignore_index=True,
    )
    utama = combined[combined["group"] == "utama"]

    by_sensor = (
        utama.groupby(["method", "sensor"])[["nrmse_u_avg", "nrmse_v_avg"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    by_sensor.columns = ["method", "factor_value", "u_mean", "u_std", "v_mean", "v_std"]
    by_sensor.insert(0, "factor_type", "sensor")

    by_cond = (
        utama.groupby(["method", "condition"])[["nrmse_u_avg", "nrmse_v_avg"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    by_cond.columns = ["method", "factor_value", "u_mean", "u_std", "v_mean", "v_std"]
    by_cond.insert(0, "factor_type", "condition")

    return pd.concat([by_sensor, by_cond], ignore_index=True)


def summarize_relobralo_weights(df_pinn: pd.DataFrame) -> pd.DataFrame:
    """Statistik bobot adaptif akhir ReLoBRaLo (Varian B dan D)."""
    sub = df_pinn[df_pinn["variant"].isin(["B", "D"])]
    agg = (
        sub.groupby(["group", "variant"])[["final_lambda_data", "final_lambda_phys"]]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )
    agg.columns = [
        "group",
        "variant",
        "lambda_data_mean",
        "lambda_data_std",
        "lambda_data_min",
        "lambda_data_max",
        "lambda_phys_mean",
        "lambda_phys_std",
        "lambda_phys_min",
        "lambda_phys_max",
    ]
    return agg


# =============================================================================
# 3. Generasi Plot Diagnostik
# =============================================================================
def plot_scenario_comparison(df_scen: pd.DataFrame, out_path: Path) -> None:
    """Plot 1: Bar chart perbandingan 19 skenario (Ideal+Utama dan Stres)."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 10), dpi=200)
    w = 0.16

    panels = [
        (
            axes[0],
            df_scen[df_scen["group"].isin(["ideal", "utama"])].copy(),
            "Group 1: Ideal & Utama Scenarios — Displacement NRMSE (Mean ± SD, 3 Seeds)",
        ),
        (
            axes[1],
            df_scen[df_scen["group"] == "stres"].copy(),
            "Group 2: Stres Scenarios — Displacement NRMSE (Mean ± SD, 3 Seeds)",
        ),
    ]

    for ax, sub, title in panels:
        sub["label"] = sub["condition"] + "\n(" + sub["sensor"] + ")"
        x = np.arange(len(sub))
        for i, m in enumerate(METHOD_ORDER):
            ax.bar(
                x + (i - 2) * w,
                sub[f"{m}_u_mean"].values,
                width=w,
                yerr=sub[f"{m}_u_std"].values,
                capsize=2,
                label=METHOD_LABELS[m],
                color=METHOD_COLORS[m],
                alpha=0.9,
                error_kw={"elinewidth": 0.8},
            )
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_ylabel("Displacement NRMSE ($u_{\\mathrm{avg}}$)")
        ax.set_xticks(x)
        ax.set_xticklabels(sub["label"], fontsize=8.5)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(ncol=5, loc="upper left", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_group_boxplots(df_pinn: pd.DataFrame, df_kf_exp: pd.DataFrame, out_path: Path) -> None:
    """Plot 2: Distribusi NRMSE perpindahan per kelompok (Boxplot + titik individu)."""
    combined = pd.concat(
        [
            df_pinn[["group", "method", "nrmse_u_avg"]],
            df_kf_exp[["group", "method", "nrmse_u_avg"]],
        ],
        ignore_index=True,
    )

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=200)
    titles = {
        "ideal": "Ideal (n=3)",
        "utama": "Utama (n=24)",
        "stres": "Stres (n=30)",
    }

    rng = np.random.default_rng(42)
    for ax, grp in zip(axes, ["ideal", "utama", "stres"]):
        sub = combined[combined["group"] == grp]
        data = [sub[sub["method"] == m]["nrmse_u_avg"].values for m in METHOD_ORDER]
        bp = ax.boxplot(
            data,
            positions=np.arange(len(METHOD_ORDER)),
            widths=0.55,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "black", "linewidth": 1.5},
        )
        for patch, m in zip(bp["boxes"], METHOD_ORDER):
            patch.set_facecolor(METHOD_COLORS[m])
            patch.set_alpha(0.65)

        for idx, (vals, m) in enumerate(zip(data, METHOD_ORDER)):
            jitter = rng.uniform(-0.12, 0.12, size=len(vals))
            ax.scatter(
                np.full_like(vals, idx, dtype=float) + jitter,
                vals,
                color=METHOD_COLORS[m],
                edgecolor="white",
                linewidth=0.4,
                s=22,
                alpha=0.9,
                zorder=3,
            )

        ax.set_title(titles[grp], fontsize=11, fontweight="bold")
        ax.set_xticks(np.arange(len(METHOD_ORDER)))
        ax.set_xticklabels(["PINN-A", "PINN-B", "PINN-C", "PINN-D", "Kalman"], rotation=20, fontsize=9)
        ax.set_ylabel("Displacement NRMSE ($u_{\\mathrm{avg}}$)")
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.suptitle("Distribusi NRMSE Perpindahan Lintas Kelompok Eksperimen", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_scenario_heatmap(df_scen: pd.DataFrame, out_path: Path) -> None:
    """Plot 3: Heatmap NRMSE rata-rata 19 skenario x 5 metode."""
    mat = df_scen[[f"{m}_u_mean" for m in METHOD_ORDER]].values
    row_labels = [
        f"[{r['group'].upper()[:3]}] {r['condition']} ({r['sensor']})"
        for _, r in df_scen.iterrows()
    ]
    col_labels = ["PINN-A", "PINN-B", "PINN-C", "PINN-D", "Kalman"]

    fig, ax = plt.subplots(figsize=(9, 10.5), dpi=200)
    im = ax.imshow(mat, aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=0.35)

    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels, fontsize=10, fontweight="bold")
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=8.5)

    for i in range(mat.shape[0]):
        best_j = int(np.argmin(mat[i]))
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_color = "white" if val > 0.22 else "black"
            weight = "bold" if j == best_j else "normal"
            ax.text(j, i, f"{val:.4f}", ha="center", va="center", color=txt_color, fontsize=8.5, fontweight=weight)

    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
    cbar.set_label("Displacement NRMSE (capped color scale at 0.35)")
    ax.set_title("Heatmap NRMSE Perpindahan (19 Skenario × 5 Metode)\n(Tebal = terbaik per skenario)", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_training_diagnostics(histories_dir: Path, out_path: Path) -> bool:
    """Plot 4: Kurva loss & trajektori bobot ReLoBRaLo dari file histories/*.npz."""
    if not histories_dir.exists():
        return False

    # Pilih 3 skenario representatif (seed 42) yang tersedia di histories/
    candidates = [
        ("utama_miss90_snr10_lt1_s42", "Utama: miss90_snr10 (lt1, s42)"),
        ("stres_spike_lt2_s42", "Stres: spike (lt2, s42)"),
        ("stres_gabungan_lt2_s42", "Stres: gabungan (lt2, s42)"),
    ]

    available = []
    for prefix, title in candidates:
        files = {v: histories_dir / f"{prefix}_v{v}.npz" for v in ["A", "B", "C", "D"]}
        if all(f.exists() for f in files.values()):
            available.append((prefix, title, files))

    if not available:
        print("[INFO] Tidak ditemukan set lengkap histories/*.npz untuk skenario representatif; plot 4 dilewati.")
        return False

    n_rows = len(available)
    fig, axes = plt.subplots(n_rows, 3, figsize=(15, 3.8 * n_rows), dpi=200)
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, (_, title, files) in enumerate(available):
        ax_ld, ax_lp, ax_w = axes[row_idx]
        for v in ["A", "B", "C", "D"]:
            d = np.load(files[v])
            ep = d["epochs"]
            ax_ld.semilogy(ep, d["loss_data"], label=f"PINN-{v}", color=METHOD_COLORS[v], linewidth=1.4)
            ax_lp.semilogy(ep, d["loss_phys"], label=f"PINN-{v}", color=METHOD_COLORS[v], linewidth=1.4)
            if v in ["B", "D"]:
                ax_w.plot(ep, d["lambda_data"], label=f"{v}: $\\lambda_d$", color=METHOD_COLORS[v], linestyle="-", linewidth=1.4)
                ax_w.plot(ep, d["lambda_phys"], label=f"{v}: $\\lambda_p$", color=METHOD_COLORS[v], linestyle="--", linewidth=1.2)

        ax_ld.set_title(f"{title}\nData Loss (log)", fontsize=9.5, fontweight="bold")
        ax_lp.set_title("Physics Residual Loss (log)", fontsize=9.5, fontweight="bold")
        ax_w.set_title("ReLoBRaLo Weights ($\\lambda_{\\mathrm{data}}, \\lambda_{\\mathrm{phys}}$)", fontsize=9.5, fontweight="bold")

        for ax in (ax_ld, ax_lp, ax_w):
            ax.set_xlabel("Epoch")
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.legend(fontsize=7.5, ncol=2)

    plt.suptitle("Diagnostik Pelatihan PINN: Konvergensi Loss & Adaptasi Bobot ReLoBRaLo", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
    return True


def plot_pilot_summary(pilot_path: Path, out_path: Path) -> bool:
    """Plot 5: Ringkasan 26 konfigurasi studi pilot (base vs spike)."""
    if not pilot_path.exists():
        return False

    df_pilot = pd.read_csv(pilot_path)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), dpi=200)

    for ax, cond, title in [
        (axes[0], "base", "Pilot Condition: Base (75% Missing, 20 dB SNR)"),
        (axes[1], "spike", "Pilot Condition: Spike (5% Spikes, 5× RMS)"),
    ]:
        sub = df_pilot[df_pilot["condition"] == cond]
        ax.barh(sub["run_tag"], sub["nrmse_u_avg"], color="#4C72B0", label="u_avg")
        ax.barh(sub["run_tag"], sub["nrmse_v_avg"], color="#DD8452", alpha=0.55, label="v_avg")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("NRMSE")
        ax.invert_yaxis()
        ax.legend()
        ax.grid(axis="x", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
    return True


# =============================================================================
# 4. Main Entry Point
# =============================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rekap tabel statistik (CSV) dan plot diagnostik eksperimen PINN 2-DOF vs Kalman."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Direktori hasil eksperimen (default: results)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/analysis"),
        help="Direktori keluaran tabel & grafik (default: results/analysis)",
    )
    parser.add_argument(
        "--pinn-csv",
        type=Path,
        nargs="+",
        default=None,
        help="Path opsional ke satu atau lebih results_pinn.csv untuk digabungkan.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir: Path = args.results_dir
    out_dir: Path = args.output_dir
    tables_dir = out_dir / "tables"
    figs_dir = out_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    pinn_paths = args.pinn_csv if args.pinn_csv else [results_dir / "results_pinn.csv"]
    kalman_path = results_dir / "results_kalman.csv"
    pilot_path = results_dir / "results_pilot.csv"
    histories_dir = results_dir / "histories"

    # 1. Muat & validasi
    df_pinn, df_kf_exp = load_and_validate(pinn_paths, kalman_path)
    merged_u, merged_v = build_paired_tables(df_pinn, df_kf_exp)

    # 2. Simpan seluruh tabel CSV
    df_grp = summarize_by_group(df_pinn, df_kf_exp)
    df_scen = summarize_by_scenario(merged_u, merged_v)
    df_wilc = run_wilcoxon_tests(merged_u)
    df_utama_fac = summarize_utama_factors(df_pinn, df_kf_exp)
    df_relo = summarize_relobralo_weights(df_pinn)
    df_all = pd.concat([df_pinn, df_kf_exp], ignore_index=True)

    df_grp.to_csv(tables_dir / "summary_by_group.csv", index=False)
    df_scen.to_csv(tables_dir / "summary_by_scenario.csv", index=False)
    df_wilc.to_csv(tables_dir / "wilcoxon_tests.csv", index=False)
    df_utama_fac.to_csv(tables_dir / "summary_utama_factors.csv", index=False)
    df_relo.to_csv(tables_dir / "summary_relobralo_weights.csv", index=False)
    df_all.to_csv(tables_dir / "merged_all_runs.csv", index=False)

    print(f"\n[OK] 6 tabel CSV tersimpan di: {tables_dir}")

    # 3. Simpan seluruh plot diagnostik
    plot_scenario_comparison(df_scen, figs_dir / "01_comparison_all_scenarios.png")
    plot_group_boxplots(df_pinn, df_kf_exp, figs_dir / "02_boxplot_by_group.png")
    plot_scenario_heatmap(df_scen, figs_dir / "03_heatmap_scenarios.png")
    has_diag = plot_training_diagnostics(histories_dir, figs_dir / "04_training_diagnostics.png")
    has_pilot = plot_pilot_summary(pilot_path, figs_dir / "05_pilot_summary.png")

    print(f"[OK] Plot diagnostik tersimpan di: {figs_dir}")
    print(f"     - 01_comparison_all_scenarios.png")
    print(f"     - 02_boxplot_by_group.png")
    print(f"     - 03_heatmap_scenarios.png")
    if has_diag:
        print(f"     - 04_training_diagnostics.png")
    if has_pilot:
        print(f"     - 05_pilot_summary.png")

    # 4. Ringkasan cepat ke stdout
    print("\n=== RINGKASAN PER KELOMPOK (u_mean ± u_std) ===")
    for _, r in df_grp.iterrows():
        print(
            f"{r['group']:5s} | {r['method']:8s} | n={int(r['n']):2d} | "
            f"u={r['u_mean']:.4f} ± {r['u_std']:.4f} (med={r['u_median']:.4f}) | "
            f"v={r['v_mean']:.4f} ± {r['v_std']:.4f}"
        )


if __name__ == "__main__":
    main()
