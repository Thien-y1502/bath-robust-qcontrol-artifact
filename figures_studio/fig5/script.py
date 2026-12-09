"""Generate Figure 5: Bath-Parameter (lambda, gamma) Robustness & Improvement Map."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "_SHARED_Q1_STUDIO_V2"))
from q1_figure_kit import OI, apply_style, style_axes, ortho_callout, place_top_legend, export_figure

DIR = Path(__file__).resolve().parent
ROOT = DIR.parents[1]
DATA = DIR / "plot_data.csv"
OV_PDF = ROOT / "overleaf_package" / "fig5.pdf"

def main():
    apply_style(preset="springer_snjnl", base_font=10.2, title_font=10.6, tick_font=9.4, legend_font=9.0)
    df = pd.read_csv(DATA)
    df_x = df[df["gate"] == "X"].copy()
    df_t = df[df["gate"] == "T"].copy()
    grid_lam, grid_gam = np.meshgrid(np.linspace(0.01, 0.05, 4), np.linspace(1.0, 4.0, 4))

    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.75), sharey=True, constrained_layout=True)

    panels = [
        (axes[0], df_x, "CPTP-ME-robust", "viridis", (0.86, 0.965),
         r"(a) $X$-Gate $F(\lambda,\gamma)$", r"HEOM fidelity $F$"),
        (axes[1], df_x, "gain_vs_nominal", "cividis", (0.001, 0.010),
         r"(b) $X$ Robust Gain", r"$\Delta F = F_{\mathrm{rob}}-F_{\mathrm{nom}}$"),
        (axes[2], df_t, "gain_vs_gru", "plasma", (0.01, 0.105),
         r"(c) $T$ Gain vs. GRU", r"$\Delta F = F_{\mathrm{CPTP}}-F_{\mathrm{GRU}}$"),
    ]

    for idx_ax, (ax, sub, col_name, cmap, (vmin, vmax), title, cbar_lbl) in enumerate(panels):
        ax.scatter(grid_lam.ravel(), grid_gam.ravel(), marker="+", s=38, color="#8C96A0", lw=0.9, zorder=1, label=r"$\Theta_{16}$ grid")
        sc = ax.scatter(sub["lam"].values, sub["gam"].values, c=sub[col_name].values, cmap=cmap, vmin=vmin, vmax=vmax,
                        s=82, edgecolor=OI["slate"], lw=0.65, zorder=3, label="25 held-out")
        if col_name == "CPTP-ME-robust":
            idx_min = sub[col_name].idxmin()
            ax.scatter([sub.loc[idx_min, "lam"]], [sub.loc[idx_min, "gam"]], s=140, facecolors="none", edgecolor=OI["orange"], lw=1.6, zorder=4)
            ortho_callout(
                ax,
                f"Min: {sub.loc[idx_min, col_name]:.3f}",
                xy=(sub.loc[idx_min, "lam"], sub.loc[idx_min, "gam"]),
                xytext=(0.036, 4.08),
                color=OI["orange"],
                mode="hv",
                fontsize=9.0,
            )
        else:
            idx_max = sub[col_name].idxmax()
            ax.scatter([sub.loc[idx_max, "lam"]], [sub.loc[idx_max, "gam"]], s=140, facecolors="none", edgecolor=OI["blue"], lw=1.6, zorder=4)
            ortho_callout(
                ax,
                f"Max: $+{sub.loc[idx_max, col_name]:.3f}$",
                xy=(sub.loc[idx_max, "lam"], sub.loc[idx_max, "gam"]),
                xytext=(0.019, 1.00),
                color=OI["blue"],
                mode="hv",
                fontsize=9.0,
            )

        cb = fig.colorbar(sc, ax=ax, fraction=0.055, pad=0.03)
        cb.ax.tick_params(labelsize=9.0)
        cb.set_label(cbar_lbl, fontsize=9.5)
        ax.set_xlim(0.007, 0.053)
        ax.set_ylim(0.72, 4.38)
        ax.set_xlabel(r"Coupling $\lambda$")
        if idx_ax == 0:
            ax.set_ylabel(r"Cutoff frequency $\gamma$")
        ax.set_title(title, loc="left")
        style_axes(ax, grid="major")

    place_top_legend(fig, ncol=2, y=0.88, top_margin=0.84, fontsize=9.0)

    export_figure(fig, DIR, "fig5", overleaf_pdf=OV_PDF, source_csvs=[DATA],
                  preset="springer_snjnl", dpi=600, notes="Bath-parameter robustness landscape")

if __name__ == "__main__":
    main()
