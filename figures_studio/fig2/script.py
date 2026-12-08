"""Generate Figure 2: Paired X-Gate Fidelity and Surrogate-vs-HEOM Hallucination Gap."""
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
DATA = DIR / "plot_data.csv"
OV_PDF = ROOT / "overleaf_package" / "fig2.pdf"

def main():
    apply_style(preset="springer_snjnl", base_font=10.2, title_font=10.8, tick_font=9.5, legend_font=9.0)
    df = pd.read_csv(DATA)
    bath_mean = df.groupby(["method", "theta_idx"]).F.mean().unstack(0)

    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.55), constrained_layout=True)

    # Panel (a)
    ax = axes[0]
    x = bath_mean["CPTP-ME-robust"].values
    y = bath_mean["GRAPE-HEOM-robust"].values
    lims = [0.855, 0.965]
    ax.plot(lims, lims, ls="--", color=OI["slate"], lw=1.1, label=r"Parity ($y=x$)", zorder=1)
    ax.scatter(x, y, s=36, color=OI["blue"], edgecolor="white", lw=0.6, zorder=3, label="25 bath points")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel(r"CPTP-ME-robust HEOM fidelity $F$")
    ax.set_ylabel(r"HEOM-GRAPE-robust fidelity $F$")
    ax.set_title("(a) Surrogate vs. HEOM-GRAPE", loc="left")
    ax.text(0.05, 0.94, "CPTP-ME: 0.9217\nGRAPE: 0.9223\nDiff: $-0.00053$",
            transform=ax.transAxes, va="top", ha="left", fontsize=9.0,
            bbox=dict(boxstyle="round,pad=0.25", facecolor=OI["slate_bg"], edgecolor="#CBD5E1", lw=0.75))
    ax.legend(loc="lower right", fontsize=9.0)
    style_axes(ax, grid="major")

    # Panel (b)
    ax = axes[1]
    lims_b = [0.785, 0.965]
    ax.plot(lims_b, lims_b, ls="--", color=OI["slate"], lw=1.1, label=r"Parity ($y=x$)", zorder=1)
    ax.scatter(x, bath_mean["GRU-robust"].values, s=36, marker="^", color=OI["orange"], edgecolor="white", lw=0.5, zorder=3, label="GRU (0.8799)")
    ax.scatter(x, bath_mean["CMA-10x-budget"].values, s=34, marker="D", color=OI["purple"], edgecolor="white", lw=0.5, zorder=3, label="CMA-10x (0.8802)")
    ax.set_xlim(lims_b)
    ax.set_ylim(lims_b)
    ax.set_xlabel(r"CPTP-ME-robust HEOM fidelity $F$")
    ax.set_ylabel(r"Comparator HEOM fidelity $F$")
    ax.set_title("(b) Paired Gains vs. Baselines", loc="left")
    ax.text(0.05, 0.94, "Infidelity cut:\n$-34.8\\%$ vs. GRU\n$-34.7\\%$ vs. CMA-10x",
            transform=ax.transAxes, va="top", ha="left", fontsize=9.0,
            bbox=dict(boxstyle="round,pad=0.25", facecolor=OI["gold_bg"], edgecolor=OI["gold"], lw=0.75))
    ax.legend(loc="lower right", fontsize=9.0)
    style_axes(ax, grid="major")

    # Panel (c)
    ax = axes[2]
    ax.axhspan(1.0, 1.055, color=OI["orange_bg"], alpha=0.85, zorder=0, label=r"Nonphysical ($\widehat{F}>1$)")
    ax.axhline(1.0, color=OI["orange"], ls="--", lw=1.2, zorder=1)
    ax.plot([0.675, 0.98], [0.675, 0.98], ls=":", color=OI["slate"], lw=1.1, zorder=1, label=r"Exact ($\widehat{F}=F$)")

    for meth, col, mk, lbl in [
        ("CPTP-ME-robust", OI["blue"], "o", r"CPTP-ME ($|G|=0.011$)"),
        ("GRU-robust", OI["orange"], "^", r"GRU ($20/75 > 1$)"),
        ("Markov-robust", OI["green"], "s", r"Markov ($|G|=0.041$)"),
    ]:
        sub = df[df["method"] == meth]
        ax.scatter(sub["F"].values, sub["F_hat"].values, s=28, marker=mk, color=col, edgecolor="white", lw=0.45, alpha=0.90, zorder=3, label=lbl)

    ortho_callout(
        ax,
        r"GRU max $\widehat{F}=1.032$",
        xy=(0.935, 1.028),
        xytext=(0.822, 1.025),
        color=OI["orange"],
        mode="hv",
        fontsize=9.0,
    )
    ax.set_xlim(0.755, 0.972)
    ax.set_ylim(0.675, 1.055)
    ax.set_xlabel(r"Depth-6 HEOM fidelity $F$")
    ax.set_ylabel(r"Surrogate score $\widehat{F}$")
    ax.set_title("(c) Surrogate Hallucination Gap", loc="left")
    ax.legend(loc="lower right", fontsize=9.0, handletextpad=0.3)
    style_axes(ax, grid="major")

    export_figure(fig, DIR, "fig2", overleaf_pdf=OV_PDF, source_csvs=[DATA],
                  preset="springer_snjnl", dpi=600, notes="Paired X-gate fidelity and hallucination gap")

if __name__ == "__main__":
    main()
