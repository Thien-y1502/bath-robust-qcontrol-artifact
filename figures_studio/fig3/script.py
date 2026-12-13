"""Generate Figure 3: Multi-Target Gate Fidelity and Hallucination Rate Across 12 Gates."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "_SHARED_Q1_STUDIO_V2"))
from q1_figure_kit import OI, apply_style, style_axes, place_panel_top_legend, export_figure

DIR = Path(__file__).resolve().parent
ROOT = DIR.parents[1]
DATA = DIR / "plot_data.csv"
OV_PDF = ROOT / "overleaf_package" / "fig3.pdf"

GATE_ORDER = ["X", "Y", "H", "SX", "SY", "S", "T", "Rx_pi3", "Rx_2pi3", "Ry_pi3", "Ry_2pi3", "U_tilt"]
GATE_LABELS = [
    r"$X$", r"$Y$", r"$H$", r"$\sqrt{X}$", r"$\sqrt{Y}$", r"$S$",
    r"$T$", r"$R_x(\pi/3)$", r"$R_x(2\pi/3)$",
    r"$R_y(\pi/3)$", r"$R_y(2\pi/3)$", r"$R_{xy}$"
]

def main():
    apply_style(preset="springer_snjnl", base_font=9.8, title_font=10.3, tick_font=9.0, legend_font=8.6)
    df = pd.read_csv(DATA)
    piv = df.pivot(index="gate", columns="method", values="mean_F").loc[GATE_ORDER]
    piv_sd = df.pivot(index="gate", columns="method", values="mean_F_sd").loc[GATE_ORDER]
    piv_np = df.pivot(index="gate", columns="method", values="frac_nonphys").loc[GATE_ORDER] * 100.0
    piv_gap = df.pivot(index="gate", columns="method", values="mean_abs_gap").loc[GATE_ORDER]

    x = np.arange(len(GATE_ORDER))
    fig = plt.figure(figsize=(6.75, 6.65))
    gs = GridSpec(2, 1, figure=fig, hspace=0.84)
    axL = fig.add_subplot(gs[0, 0])
    axR = fig.add_subplot(gs[1, 0])
    fig.subplots_adjust(left=0.11, right=0.89, top=0.87, bottom=0.11)

    styles = [
        ("CPTP-ME-robust", OI["blue"], "o", "-", 2.0, 5.5, "CPTP-ME-robust (3 seeds)"),
        ("CPTP-ME-nominal", OI["sky"], "s", "--", 1.4, 4.6, "CPTP-ME-nominal"),
        ("GRU-robust", OI["orange"], "^", "-", 1.6, 5.0, "GRU-robust (3 seeds)"),
        ("Markov-robust", OI["green"], "D", "-.", 1.4, 4.5, "Markov-robust"),
        ("Closed-system", OI["slate"], "x", ":", 1.35, 4.8, "Closed-system"),
    ]
    for meth, col, mk, ls, lw, ms, lbl in styles:
        y = piv[meth].values
        axL.plot(x, y, color=col, marker=mk, ls=ls, lw=lw, ms=ms, label=lbl, zorder=3)
        if meth == "CPTP-ME-robust":
            assert piv_sd[meth].notna().all(), f"Missing SD values for {meth}"
            sd = piv_sd[meth].to_numpy()
            axL.fill_between(x, y - sd, y + sd, color=col, alpha=0.14, zorder=1)

    g_mask = piv["HEOM-GRAPE-robust"].notna().values
    axL.scatter(x[g_mask], piv["HEOM-GRAPE-robust"].values[g_mask], s=85, marker="*",
                color=OI["purple"], edgecolor=OI["black"], lw=0.6, zorder=5, label=r"HEOM-GRAPE ($X,Y,H,T$)")

    axL.set_xticks(x)
    axL.set_xticklabels(GATE_LABELS, rotation=26, ha="right")
    axL.set_ylim(0.745, 0.945)
    axL.set_ylabel(r"Depth-6 HEOM mean $F$")
    style_axes(axL, grid="major")
    place_panel_top_legend(axL, ncol=3, fontsize=8.5, pad=6.0, title_above=True)
    axL.set_title("(a) Multi-Target Synthesis (Depth-6 HEOM)", loc="left", pad=46)

    w = 0.36
    axR.bar(x - w / 2, piv_np["GRU-robust"].values, width=w, color=OI["orange"], alpha=0.86, edgecolor="white",
            label=r"GRU: % $\widehat{F}>1$ (left)", zorder=3)
    axR.bar(x + w / 2, piv_np["CPTP-ME-robust"].values, width=w, color=OI["blue"], edgecolor="white",
            label=r"CPTP-ME: 0% $\widehat{F}>1$ (left)", zorder=3)

    axR2 = axR.twinx()
    axR2.plot(x, piv_gap["GRU-robust"].values, color="#8C3100", marker="^", ls="--", lw=1.45, ms=4.8,
              label=r"GRU mean $|G|$ (right)", zorder=4)
    axR2.plot(x, piv_gap["CPTP-ME-robust"].values, color=OI["blue"], marker="o", ls="-", lw=1.6, ms=4.8,
              label=r"CPTP-ME mean $|G|$ (right)", zorder=4)

    axR.set_xticks(x)
    axR.set_xticklabels(GATE_LABELS, rotation=26, ha="right")
    axR.set_ylim(0, 62)
    axR2.set_ylim(0, 0.145)
    axR.set_ylabel(r"Nonphysical $\widehat{F}>1$ (%)", color=OI["orange"])
    axR2.set_ylabel(r"Mean $|G| = |\widehat{F}-F|$", color=OI["blue"])
    axR.grid(True, axis="y", ls=":", lw=0.65, alpha=0.45)
    axR.spines["top"].set_visible(False)
    axR2.spines["top"].set_visible(False)

    h1, l1 = axR.get_legend_handles_labels()
    h2, l2 = axR2.get_legend_handles_labels()
    place_panel_top_legend(axR, handles=h1 + h2, labels=l1 + l2, ncol=2, fontsize=8.5, pad=6.0, title_above=True)
    axR.set_title("(b) Hallucination Rate & Gap (12 Gates)", loc="left", pad=48)

    export_figure(fig, DIR, "fig3", overleaf_pdf=OV_PDF, source_csvs=[DATA],
                  preset="springer_snjnl", dpi=600, notes="Multi-target fidelity and hallucination across 12 gates")

if __name__ == "__main__":
    main()
