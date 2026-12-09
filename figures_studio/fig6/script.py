"""Generate Figure 6: Optimized Piecewise-Constant Control Waveforms Across Target Gates."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "_SHARED_Q1_STUDIO_V2"))
from q1_figure_kit import OI, apply_style, style_axes, place_top_legend, export_figure

DIR = Path(__file__).resolve().parent
ROOT = DIR.parents[1]
DATA = DIR / "plot_data.csv"
OV_PDF = ROOT / "overleaf_package" / "fig6.pdf"

def plot_step(ax, sub, col_name, color, ls, lw, label):
    t = np.concatenate([sub["t_start"].values, [sub["t_end"].values[-1]]])
    y = np.concatenate([sub[col_name].values, [sub[col_name].values[-1]]])
    ax.step(t, y, where="post", color=color, ls=ls, lw=lw, label=label, zorder=3)

def main():
    apply_style(preset="springer_snjnl", base_font=10.2, title_font=10.6, tick_font=9.4, legend_font=9.0)
    df = pd.read_csv(DATA)
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 4.85), sharex=True, sharey=True, constrained_layout=True)

    specs = [
        (axes[0, 0], "X", r"(a) Pauli $X$ gate: $u_x(t)$ vs. $u_y(t)$", ["CPTP-ME-robust", "HEOM-GRAPE-robust", "Closed-system"]),
        (axes[0, 1], "H", r"(b) Composite Hadamard $H$ gate", ["CPTP-ME-robust", "HEOM-GRAPE-robust", "Closed-system"]),
        (axes[1, 0], "T", r"(c) Non-Clifford $T$ gate ($\pi/8$ $z$-rot.)", ["CPTP-ME-robust", "HEOM-GRAPE-robust", "GRU-robust"]),
        (axes[1, 1], "U_tilt", r"(d) Oblique $R_{xy}(2\pi/3)$: CPTP-ME vs. GRU", ["CPTP-ME-robust", "GRU-robust", "Closed-system"]),
    ]

    style_map = {
        "CPTP-ME-robust": (OI["blue"], "-", 1.9, r"CPTP-ME ($u_x$)"),
        "HEOM-GRAPE-robust": (OI["purple"], "--", 1.7, r"HEOM-GRAPE ($u_x$)"),
        "GRU-robust": (OI["orange"], "-.", 1.6, r"GRU ($u_x$)"),
        "Closed-system": (OI["slate"], ":", 1.35, r"Closed ($u_x$)"),
    }

    for ax, gate, title, methods in specs:
        ax.axhline(0.0, color="#B0B7BF", lw=0.75, zorder=1)
        ax.axhline(2.0, color="#CBD5E1", lw=0.7, ls="--", zorder=1)
        ax.axhline(-2.0, color="#CBD5E1", lw=0.7, ls="--", zorder=1)
        for meth in methods:
            sub = df[(df["gate"] == gate) & (df["method"] == meth)].sort_values("seg")
            col, ls, lw, lbl = style_map[meth]
            plot_step(ax, sub, "ux", col, ls, lw, lbl)
            if meth == "CPTP-ME-robust":
                plot_step(ax, sub, "uy", OI["green"], "-", 1.35, r"CPTP-ME ($u_y$)")
            elif meth == "GRU-robust":
                plot_step(ax, sub, "uy", OI["gold"], ":", 1.35, r"GRU ($u_y$)")
        ax.set_xlim(0.0, 4.0)
        ax.set_ylim(-2.22, 2.22)
        ax.set_title(title, loc="left")
        style_axes(ax, grid="major")

    handles_by_label = {}
    for ax in axes.ravel():
        h, l = ax.get_legend_handles_labels()
        for hi, li in zip(h, l):
            handles_by_label.setdefault(li, hi)
    place_top_legend(
        fig, list(handles_by_label.values()), list(handles_by_label.keys()),
        ncol=6, y=0.88, top_margin=0.84, fontsize=9.0, columnspacing=0.8, handletextpad=0.35,
    )

    axes[1, 0].set_xlabel(r"Time $t$ ($8$ segments, $\delta=0.5$)")
    axes[1, 1].set_xlabel(r"Time $t$ ($8$ segments, $\delta=0.5$)")
    axes[0, 0].set_ylabel(r"Control amplitude $u_a(t)$")
    axes[1, 0].set_ylabel(r"Control amplitude $u_a(t)$")

    export_figure(fig, DIR, "fig6", overleaf_pdf=OV_PDF, source_csvs=[DATA],
                  preset="springer_snjnl", dpi=600, notes="Optimized piecewise-constant control waveforms")

if __name__ == "__main__":
    main()
