"""Generate Figure 7: Two-Qubit CZ & CNOT Depth-6 HEOM Verification and GPU Amortization."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "_SHARED_Q1_STUDIO_V2"))
from q1_figure_kit import OI, apply_style, style_axes, ortho_callout, export_figure

DIR = Path(__file__).resolve().parent
ROOT = DIR.parents[1]
EXP2Q = ROOT / "experiments" / "results" / "two_qubit_gpu"
OV_PDF = ROOT / "overleaf_package" / "fig7.pdf"

def build_data():
    s = pd.read_csv(EXP2Q / "two_qubit_summary.csv").assign(table="summary")
    w = pd.read_csv(EXP2Q / "two_qubit_wallclock_amortization.csv").assign(table="wallclock")
    pd.concat([s, w], ignore_index=True).to_csv(DIR / "plot_data.csv", index=False)
    return s, w

def main():
    apply_style(preset="springer_snjnl", base_font=10.2, title_font=10.8, tick_font=9.5, legend_font=9.0)
    summ, wall = build_data()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.95), constrained_layout=True)

    # Panel (a): CZ and CNOT depth-6 correlated HEOM fidelity
    gates = ["CZ", "CNOT"]
    methods = [
        ("CPTP-ME-2Q-robust", "CPTP-ME-2Q-robust (3 seeds)", OI["blue"]),
        ("HEOM-GRAPE-2Q-robust", "HEOM-GRAPE-2Q-robust", OI["purple"]),
        ("Closed-system-2Q", "Closed-system-2Q", OI["slate"]),
        ("GRU-2Q-robust", "GRU-2Q-robust (3 seeds)", OI["orange"]),
    ]
    xg = np.arange(len(gates))
    width = 0.19
    offsets = np.linspace(-1.5 * width, 1.5 * width, len(methods))

    for off, (mkey, mlab, col) in zip(offsets, methods):
        vals, sds, worsts = [], [], []
        for g in gates:
            row = summ[(summ["gate"] == g) & (summ["method"] == mkey)].iloc[0]
            vals.append(float(row["mean_F"]))
            sds.append(float(row["mean_F_sd"]) if not pd.isna(row["mean_F_sd"]) else 0.0)
            worsts.append(float(row["worst_F"]))
        bars = ax1.bar(xg + off, vals, width=width, yerr=sds, capsize=2.5, color=col, alpha=0.88,
                       edgecolor="white", lw=0.7, label=mlab, zorder=3)
        ax1.scatter(xg + off, worsts, color=OI["black"], marker="v", s=26, zorder=5)

    ax1.scatter([], [], color=OI["black"], marker="v", s=26, label="Worst bath $F$")
    ax1.set_xticks(xg)
    ax1.set_xticklabels([r"$\mathrm{CZ}$ Gate", r"$\mathrm{CNOT}$ Gate"])
    ax1.set_ylim(0.70, 0.995)
    ax1.set_ylabel(r"Depth-6 correlated HEOM fidelity $F$")
    ax1.set_title("(a) 2-Qubit Entangling Gates (20 Baths)", loc="left")
    style_axes(ax1, grid="major")
    ax1.legend(loc="upper left", ncol=2, fontsize=8.8, columnspacing=0.6, handletextpad=0.3)

    ortho_callout(
        ax1,
        r"$\mathrm{CZ}$: CPTP $0.8584 > 0.8525$" + "\n" + r"$\mathrm{CNOT}$: GRAPE $0.8633 > 0.8558$",
        xy=(1.0 + offsets[1], 0.8633),
        xytext=(0.76, 0.908),
        color=OI["purple"],
        mode="hv",
        fontsize=9.0,
    )

    # Panel (b): Cumulative GPU wall-clock amortization (K=1 CZ, K=2 CZ+CNOT)
    k_vals = wall["K"].values
    ax2.plot(k_vals, wall["grape_cum_s"].values, "s-", color=OI["purple"], lw=1.9, ms=6.0,
             label="HEOM-GRAPE-2Q (direct CUDA)", zorder=4)
    ax2.plot(k_vals, wall["cptp_cum_s"].values, "o-", color=OI["blue"], lw=2.0, ms=6.0,
             label="CPTP-ME-2Q (1-seed prep + opt)", zorder=4)
    ax2.plot(k_vals, wall["gru_cum_s"].values, "^--", color=OI["orange"], lw=1.5, ms=5.5,
             label=r"GRU-2Q ($3.33\%$ $\widehat{F}>1$ on CZ)", zorder=3)

    ortho_callout(
        ax2,
        r"$K=1$: $344.1\,$s vs. $433.8\,$s ($1.26{\times}$)",
        xy=(1.0, float(wall.loc[0, "cptp_cum_s"])),
        xytext=(1.46, 240.0),
        color=OI["blue"],
        mode="hv",
        fontsize=9.0,
    )
    ortho_callout(
        ax2,
        r"$K=2$: $423.9\,$s vs. $866.3\,$s ($2.04{\times}$)",
        xy=(2.0, float(wall.loc[1, "cptp_cum_s"])),
        xytext=(1.55, 620.0),
        color=OI["blue"],
        mode="vh",
        fontsize=9.0,
    )

    ax2.set_xticks([1, 2])
    ax2.set_xticklabels([r"$K=1$ ($\mathrm{CZ}$)", r"$K=2$ ($\mathrm{CZ}+\mathrm{CNOT}$)"])
    ax2.set_xlim(0.80, 2.22)
    ax2.set_ylim(80.0, 960.0)
    ax2.set_ylabel("Cumulative GPU wall-clock time (s)")
    ax2.set_title("(b) 2-Qubit CUDA Wall-Clock Amortization", loc="left")
    style_axes(ax2, grid="major")
    ax2.legend(loc="upper left", fontsize=9.0)

    export_figure(fig, DIR, "fig7", overleaf_pdf=OV_PDF,
                  source_csvs=[DIR / "plot_data.csv"], preset="springer_snjnl", dpi=600,
                  notes="Two-qubit CZ and CNOT depth-6 HEOM verification and CUDA wall-clock amortization")

if __name__ == "__main__":
    main()
