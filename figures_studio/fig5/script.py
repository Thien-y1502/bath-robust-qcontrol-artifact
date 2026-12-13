"""Generate Figure 5: Bath-Parameter (lambda, gamma) Robustness & Improvement Map."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "_SHARED_Q1_STUDIO_V2"))
from q1_figure_kit import OI, add_clean_lateral_callout, apply_style, style_axes, place_top_legend, export_figure

DIR = Path(__file__).resolve().parent
ROOT = DIR.parents[1]
DATA = DIR / "plot_data.csv"
OV_PDF = ROOT / "overleaf_package" / "fig5.pdf"


def main():
    apply_style(preset="springer_snjnl", base_font=10.4, title_font=11.0, tick_font=9.8, legend_font=9.4)
    if not DATA.exists():
        raise FileNotFoundError(f"Missing required plot data CSV: {DATA}")
    df = pd.read_csv(DATA)
    req_cols = ["gate", "lam", "gam", "CPTP-ME-robust", "gain_vs_nominal", "gain_vs_gru"]
    for col in req_cols:
        if col not in df.columns or df[col].isna().any():
            raise ValueError(f"Missing or NaN column '{col}' in {DATA}")
    df_x = df[df["gate"] == "X"].copy()
    df_t = df[df["gate"] == "T"].copy()
    if df_x.empty or df_t.empty:
        raise ValueError(f"Empty gate slice in {DATA}: len(X)={len(df_x)}, len(T)={len(df_t)}")
    grid_lam, grid_gam = np.meshgrid(np.linspace(0.01, 0.05, 4), np.linspace(1.0, 4.0, 4))

    # Sized close to Springer sn-jnl 5.19 in width so printed scale ~0.92 -> PrMed >= 8.7 pt
    fig = plt.figure(figsize=(5.65, 5.45))
    gs = GridSpec(2, 2, figure=fig, hspace=0.46, wspace=0.62)
    axes_list = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0])]
    fig.subplots_adjust(left=0.115, right=0.90, top=0.86, bottom=0.095)

    panels = [
        (axes_list[0], df_x, "CPTP-ME-robust", "viridis", (0.86, 0.965),
         r"(a) $X$-Gate $F(\lambda,\gamma)$", r"HEOM $F$"),
        (axes_list[1], df_x, "gain_vs_nominal", "cividis", (0.001, 0.010),
         r"(b) $X$ Robust Gain", r"$F_{\mathrm{rob}}-F_{\mathrm{nom}}$"),
        (axes_list[2], df_t, "gain_vs_gru", "plasma", (0.01, 0.105),
         r"(c) $T$ Gain vs. GRU", r"$F_{\mathrm{CPTP}}-F_{\mathrm{GRU}}$"),
    ]

    for idx_ax, (ax, sub, col_name, cmap, (vmin, vmax), title, cbar_lbl) in enumerate(panels):
        ax.scatter(grid_lam.ravel(), grid_gam.ravel(), marker="+", s=38, color="#8C96A0", lw=0.9, zorder=1)
        sc = ax.scatter(sub["lam"].values, sub["gam"].values, c=sub[col_name].values, cmap=cmap, vmin=vmin, vmax=vmax,
                        s=68, edgecolor=OI["slate"], lw=0.65, zorder=3)
        if col_name == "CPTP-ME-robust":
            idx_min = sub[col_name].idxmin()
            ax.scatter([sub.loc[idx_min, "lam"]], [sub.loc[idx_min, "gam"]], s=125, facecolors="none", edgecolor=OI["orange"], lw=1.6, zorder=4)
            add_clean_lateral_callout(
                ax,
                xy=(float(sub.loc[idx_min, "lam"]), float(sub.loc[idx_min, "gam"])),
                xytext=(0.031, 4.62),
                text=f"Min: {sub.loc[idx_min, col_name]:.3f}",
                color=OI["orange"], side="left", ha="right", va="center", shrinkB=8.0, fontsize=9.4, bold=False,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=OI["orange"], lw=0.80, alpha=0.96),
            )
            ax.set_ylim(0.25, 5.02)
        else:
            idx_max = sub[col_name].idxmax()
            ax.scatter([sub.loc[idx_max, "lam"]], [sub.loc[idx_max, "gam"]], s=125, facecolors="none", edgecolor=OI["blue"], lw=1.6, zorder=4)
            add_clean_lateral_callout(
                ax,
                xy=(float(sub.loc[idx_max, "lam"]), float(sub.loc[idx_max, "gam"])),
                xytext=(0.0340, 0.44),
                text=f"Max: $+{sub.loc[idx_max, col_name]:.3f}$",
                color=OI["blue"], side="left", ha="right", va="center", shrinkB=8.5, fontsize=9.4, bold=False,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=OI["blue"], lw=0.80, alpha=0.96),
                arrowprops=dict(
                    arrowstyle="-|>",
                    color=OI["blue"],
                    lw=1.20,
                    shrinkA=2.0,
                    shrinkB=8.5,
                    relpos=(1.0, 0.5),
                    connectionstyle="arc3,rad=0.32",
                ),
            )
            ax.set_ylim(0.05, 4.75)

        cb = fig.colorbar(sc, ax=ax, fraction=0.068, pad=0.05)
        cb.ax.tick_params(labelsize=9.4)
        cb.set_label(cbar_lbl, fontsize=9.8)
        ax.set_xlim(0.007, 0.053)
        ax.set_yticks([1.0, 2.0, 3.0, 4.0])
        ax.set_xlabel(r"Coupling $\lambda$")
        ax.set_ylabel(r"Cutoff frequency $\gamma$")
        ax.set_title(title, loc="left", pad=6)
        style_axes(ax, grid="major")

    # Use bottom-right quadrant cleanly for summary note
    ax_note = fig.add_subplot(gs[1, 1])
    ax_note.axis("off")
    ax_note.text(
        0.5, 0.52,
        "25 held-out Drude-Lorentz\n"
        r"baths in $[0.01, 0.05] \times [1, 4]$" + "\n\n"
        r"Crosses ($+$): 16-pt $\Theta_{16}$" + "\n"
        r"Worst-4 $\mathrm{CVaR}_{0.25}$ opt.",
        ha="center", va="center", fontsize=9.6, color=OI["slate"],
        bbox=dict(boxstyle="round,pad=0.45", fc=OI["slate_bg"], ec="#CBD5E1", lw=0.85),
    )

    leg_handles = [
        Line2D([0], [0], marker="+", linestyle="None", color="#8C96A0", markersize=7.0, label=r"$\Theta_{16}$ training grid"),
        Line2D([0], [0], marker="o", linestyle="None", color=OI["slate"], markerfacecolor="#94A3B8", markersize=7.0, label="25 held-out baths (colormapped)"),
    ]
    place_top_legend(fig, handles=leg_handles, labels=[h.get_label() for h in leg_handles],
                     ncol=2, y=0.92, top_margin=0.85, fontsize=9.4)

    export_figure(fig, DIR, "fig5", overleaf_pdf=OV_PDF, source_csvs=[DATA],
                  preset="springer_snjnl", dpi=600, notes="V4 Typography-upgraded bath-parameter robustness landscape (PrMed >= 8.5 pt).")
    print("Generated V4 08_J28 fig5 cleanly.")


if __name__ == "__main__":
    main()
