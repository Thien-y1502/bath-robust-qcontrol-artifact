"""Generate Figure 2: Paired X-Gate Fidelity and Surrogate-vs-HEOM Hallucination Gap."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "_SHARED_Q1_STUDIO_V2"))
from q1_figure_kit import OI, add_clean_lateral_callout, apply_style, style_axes, place_panel_top_legend, export_figure

DIR = Path(__file__).resolve().parent
ROOT = DIR.parents[1]
DATA = DIR / "plot_data.csv"
OV_PDF = ROOT / "overleaf_package" / "fig2.pdf"

def main():
    apply_style(preset="springer_snjnl", base_font=9.8, title_font=10.3, tick_font=9.1, legend_font=8.6)
    df = pd.read_csv(DATA)
    bath_mean = df.groupby(["method", "theta_idx"]).F.mean().unstack(0)

    fig = plt.figure(figsize=(6.75, 6.75))
    gs = GridSpec(2, 2, figure=fig, hspace=0.68, wspace=0.34, height_ratios=[1.0, 1.05])
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[1, :])
    fig.subplots_adjust(left=0.11, right=0.98, top=0.88, bottom=0.09)

    # Panel (a)
    x = bath_mean["CPTP-ME-robust"].values
    y = bath_mean["GRAPE-HEOM-robust"].values
    lims = [0.855, 0.965]
    ax0.plot(lims, lims, ls="--", color=OI["slate"], lw=1.1, label=r"Parity ($y=x$)", zorder=1)
    ax0.scatter(x, y, s=36, color=OI["blue"], edgecolor="white", lw=0.6, zorder=3, label="25 bath points")
    ax0.set_xlim(lims)
    ax0.set_ylim(lims)
    ax0.set_xlabel(r"CPTP-ME-robust $F$")
    ax0.set_ylabel(r"HEOM-GRAPE-robust $F$")
    ax0.text(0.05, 0.94, "CPTP-ME: 0.9217\nGRAPE: 0.9223\nDiff: $-0.00053$",
             transform=ax0.transAxes, va="top", ha="left", fontsize=8.6,
             bbox=dict(boxstyle="round,pad=0.25", facecolor=OI["slate_bg"], edgecolor="#CBD5E1", lw=0.75))
    style_axes(ax0, grid="major")
    place_panel_top_legend(ax0, ncol=2, fontsize=8.5, pad=6.0, title_above=True)
    ax0.set_title("(a) Surrogate vs. HEOM-GRAPE", loc="left", pad=26)

    # Panel (b)
    lims_b = [0.785, 0.965]
    ax1.plot(lims_b, lims_b, ls="--", color=OI["slate"], lw=1.1, zorder=1)
    ax1.scatter(x, bath_mean["GRU-robust"].values, s=36, marker="^", color=OI["orange"], edgecolor="white", lw=0.5, zorder=3, label="GRU (0.8799)")
    ax1.scatter(x, bath_mean["CMA-10x-budget"].values, s=34, marker="D", color=OI["purple"], edgecolor="white", lw=0.5, zorder=3, label="CMA-10x (0.8802)")
    ax1.set_xlim(lims_b)
    ax1.set_ylim(lims_b)
    ax1.set_xlabel(r"CPTP-ME-robust $F$")
    ax1.set_ylabel(r"Comparator $F$")
    ax1.text(0.05, 0.94, "Infidelity cut:\n$-34.8\\%$ vs. GRU\n$-34.7\\%$ vs. CMA-10x",
             transform=ax1.transAxes, va="top", ha="left", fontsize=8.6,
             bbox=dict(boxstyle="round,pad=0.25", facecolor=OI["gold_bg"], edgecolor=OI["gold"], lw=0.75))
    style_axes(ax1, grid="major")
    place_panel_top_legend(ax1, ncol=2, fontsize=8.5, pad=6.0, title_above=True)
    ax1.set_title("(b) Paired Gains vs. Baselines", loc="left", pad=26)

    # Panel (c)
    ax2.axhspan(1.0, 1.06, color=OI["orange_bg"], alpha=0.85, zorder=0, label=r"Nonphysical ($\widehat{F}>1$)")
    ax2.axhline(1.0, color=OI["orange"], ls="--", lw=1.2, zorder=1)
    ax2.plot([0.675, 0.98], [0.675, 0.98], ls=":", color=OI["slate"], lw=1.1, zorder=1, label=r"Exact ($\widehat{F}=F$)")

    for meth, col, mk, lbl in [
        ("CPTP-ME-robust", OI["blue"], "o", r"CPTP-ME ($|G|=0.011$)"),
        ("GRU-robust", OI["orange"], "^", r"GRU ($20/75 > 1$)"),
        ("Markov-robust", OI["green"], "s", r"Markov ($|G|=0.041$)"),
    ]:
        sub = df[df["method"] == meth]
        ax2.scatter(sub["F"].values, sub["F_hat"].values, s=28, marker=mk, color=col, edgecolor="white", lw=0.45, alpha=0.90, zorder=3, label=lbl)

    gru_max_row = df[df["method"] == "GRU-robust"].sort_values("F_hat").iloc[-1]
    add_clean_lateral_callout(
        ax2,
        xy=(float(gru_max_row["F"]), float(gru_max_row["F_hat"])),
        xytext=(0.865, float(gru_max_row["F_hat"])),
        text=r"GRU max $\widehat{F}=1.032$",
        color=OI["orange"],
        side="left",
        shrinkB=6.0,
        fontsize=8.8,
        bold=False,
    )
    ax2.set_xlim(0.755, 0.972)
    ax2.set_ylim(0.675, 1.060)
    ax2.set_xlabel(r"Depth-6 HEOM fidelity $F$")
    ax2.set_ylabel(r"Surrogate score $\widehat{F}$")
    style_axes(ax2, grid="major")
    place_panel_top_legend(ax2, ncol=3, fontsize=8.5, pad=6.0, title_above=True)
    ax2.set_title("(c) Surrogate Hallucination Gap", loc="left", pad=46)

    export_figure(fig, DIR, "fig2", overleaf_pdf=OV_PDF, source_csvs=[DATA],
                  preset="springer_snjnl", dpi=600, notes="Paired X-gate fidelity and hallucination gap")

if __name__ == "__main__":
    main()
