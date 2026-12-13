"""Generate Figure 7: Two-Qubit CZ & CNOT Depth-6 HEOM Verification and GPU Amortization."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "_SHARED_Q1_STUDIO_V2"))
from q1_figure_kit import OI, add_clean_lateral_callout, apply_style, style_axes, place_panel_top_legend, export_figure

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
    apply_style(preset="springer_snjnl", base_font=10.6, title_font=11.0, tick_font=10.2, legend_font=9.3)
    summ, wall = build_data()
    # Sized close to Springer sn-jnl 5.19 in width so printed scale ~0.91 -> PrMed >= 8.5 pt
    fig = plt.figure(figsize=(5.70, 4.85), constrained_layout=True)
    ax1, ax2 = fig.subplots(1, 2)

    # Panel (a): CZ and CNOT depth-6 correlated HEOM fidelity
    gates = ["CZ", "CNOT"]
    methods = [
        ("CPTP-ME-2Q-robust", "CPTP-ME-2Q", OI["blue"]),
        ("HEOM-GRAPE-2Q-robust", "HEOM-GRAPE-2Q", OI["purple"]),
        ("Closed-system-2Q", "Closed-sys. 2Q", OI["slate"]),
        ("GRU-2Q-robust", "GRU-2Q", OI["orange"]),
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
        ax1.bar(xg + off, vals, width=width, yerr=sds, capsize=2.5, color=col, alpha=0.88,
                edgecolor="white", lw=0.7, label=mlab, zorder=3)
        ax1.scatter(xg + off, worsts, color=OI["black"], marker="v", s=24, zorder=5)

    ax1.scatter([], [], color=OI["black"], marker="v", s=24, label="Worst bath $F$")
    ax1.set_xticks(xg)
    ax1.set_xticklabels([r"$\mathrm{CZ}$ Gate", r"$\mathrm{CNOT}$ Gate"])
    ax1.set_ylim(0.70, 0.995)
    ax1.set_ylabel(r"Depth-6 correlated HEOM $F$")
    style_axes(ax1, grid="major")

    add_clean_lateral_callout(
        ax1,
        xy=(1.0 + offsets[1], 0.865),
        xytext=(0.50, 0.946),
        text=r"$\mathrm{CZ}$: CPTP $0.8584 > 0.8525$" + "\n" + r"$\mathrm{CNOT}$: GRAPE $0.8633 > 0.8558$",
        color="#8C2D64", side="left", ha="center", va="center", shrinkB=6.5, fontsize=9.2, bold=False,
    )

    # Panel (b): Cumulative GPU wall-clock amortization (K=1 CZ, K=2 CZ+CNOT)
    k_vals = wall["K"].values
    ax2.plot(k_vals, wall["grape_cum_s"].values, "s-", color=OI["purple"], lw=1.9, ms=5.8,
             label="HEOM-GRAPE-2Q (CUDA)", zorder=4)
    ax2.plot(k_vals, wall["cptp_cum_s"].values, "o-", color=OI["blue"], lw=2.0, ms=5.8,
             label="CPTP-ME-2Q (1-seed+opt)", zorder=4)
    ax2.plot(k_vals, wall["gru_cum_s"].values, "^--", color=OI["orange"], lw=1.5, ms=5.4,
             label=r"GRU-2Q ($3.33\%$ $\widehat{F}>1$ CZ)", zorder=3)

    add_clean_lateral_callout(
        ax2,
        xy=(1.0, float(wall.loc[0, "cptp_cum_s"])),
        xytext=(1.60, 248.0),
        text=r"$K=1$: $344.1\,$s vs. $433.8\,$s" + "\n" + r"($1.26{\times}$ speedup)",
        color=OI["blue"], side="right", ha="center", va="center", shrinkB=6.5, fontsize=9.1, bold=False,
    )
    # Placed strictly in open whitespace below purple line and above blue line (zero touch!)
    add_clean_lateral_callout(
        ax2,
        xy=(2.0, float(wall.loc[1, "cptp_cum_s"])),
        xytext=(2.30, 508.0),
        text=r"$K=2$: $423.9$ vs. $866.3\,$s" + "\n" + r"($2.04{\times}$ speedup)",
        color=OI["blue"], side="left", ha="right", va="center", shrinkB=6.5, fontsize=9.1, bold=False,
    )

    ax2.set_xticks([1, 2])
    ax2.set_xticklabels([r"$K=1$ ($\mathrm{CZ}$)", r"$K=2$ ($\mathrm{CZ}+\mathrm{CNOT}$)"])
    ax2.set_xlim(0.78, 2.36)
    ax2.set_ylim(80.0, 960.0)
    ax2.set_ylabel("Cumulative GPU time (s)")
    style_axes(ax2, grid="major")

    # Both legends 3 rows tall so (a) and (b) titles align horizontally at the EXACT same baseline!
    place_panel_top_legend(ax1, ncol=2, fontsize=9.0, pad=6.0, columnspacing=0.55, handlelength=1.4, handletextpad=0.35, title_above=True)
    place_panel_top_legend(ax2, ncol=1, fontsize=9.0, pad=6.0, title_above=True)
    ax1.set_title("(a) 2-Qubit Entangling Gates", loc="left", pad=62)
    ax2.set_title("(b) 2-Qubit CUDA Amortization", loc="left", pad=62)

    export_figure(fig, DIR, "fig7", overleaf_pdf=OV_PDF,
                  source_csvs=[DIR / "plot_data.csv"], preset="springer_snjnl", dpi=600,
                  notes="V5 Typography-upgraded two-qubit CZ/CNOT HEOM verification & CUDA amortization (PrMed >= 8.4 pt; aligned titles; zero callout-curve touch).")
    print("Generated V5 08_J28 fig7 cleanly.")


if __name__ == "__main__":
    main()
