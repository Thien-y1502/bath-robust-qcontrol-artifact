"""Generate Figure 4: Measured CPU Wall-Clock Amortization Curve."""
import json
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
PREP_JSON = ROOT / "experiments" / "results" / "prep_timing.json"
PER_GATE_CSV = ROOT / "experiments" / "results" / "per_gate_wallclock.csv"
OV_PDF = ROOT / "overleaf_package" / "fig4.pdf"

GATE_LABELS = [
    r"$X$", r"$Y$", r"$H$", r"$\sqrt{X}$", r"$\sqrt{Y}$", r"$S$",
    r"$T$", r"$R_x(\pi/3)$", r"$R_x(2\pi/3)$",
    r"$R_y(\pi/3)$", r"$R_y(2\pi/3)$", r"$R_{xy}$"
]

def main():
    apply_style(preset="springer_snjnl", base_font=9.8, title_font=10.3, tick_font=9.0, legend_font=8.5)
    df = pd.read_csv(DATA)
    prep = json.loads(PREP_JSON.read_text(encoding="utf-8"))
    per_gate = pd.read_csv(PER_GATE_CSV)

    K = df["K"].values
    t_train_1s = prep["surrogate_train"]["CPTP-ME"]["train_s"]
    cptp_3seed_cum = df["cptp_cum_s"].values + 2.0 * t_train_1s

    fig = plt.figure(figsize=(6.75, 6.80))
    gs = GridSpec(2, 1, figure=fig, hspace=0.82)
    axL = fig.add_subplot(gs[0, 0])
    axR = fig.add_subplot(gs[1, 0])
    fig.subplots_adjust(left=0.11, right=0.89, top=0.87, bottom=0.11)

    # Panel (a)
    axL.plot(K, df["grape_cum_s"].values / 60.0, color=OI["orange"], lw=1.9, ls="-", label="HEOM-GRAPE (direct)", zorder=2)
    dm = df["grape_is_direct_measurement"].values
    axL.scatter(K[dm], df["grape_cum_s"].values[dm] / 60.0, color=OI["orange"], s=46, marker="o", edgecolor="white", lw=0.7, zorder=4, label=r"HEOM-GRAPE timed ($X,Y,H,T$)")
    axL.scatter(K[~dm], df["grape_cum_s"].values[~dm] / 60.0, color="white", edgecolor=OI["orange"], s=36, marker="s", lw=1.1, zorder=4, label="HEOM-GRAPE projection")

    axL.plot(K, df["cptp_cum_s"].values / 60.0, color=OI["blue"], marker="o", ms=4.8, lw=2.0, label="CPTP-ME (1-seed prep)", zorder=4)
    axL.plot(K, cptp_3seed_cum / 60.0, color=OI["sky"], marker="^", ms=4.5, lw=1.6, ls="--", label="CPTP-ME (3-seed prep)", zorder=3)
    axL.plot(K, df["gru_cum_s"].values / 60.0, color=OI["gold"], marker="D", ms=3.8, lw=1.3, ls="-.", label="GRU (unphysical)", zorder=3)

    add_clean_lateral_callout(
        axL,
        xy=(2.0, cptp_3seed_cum[1] / 60.0),
        xytext=(3.6, 135.0),
        text="3-seed crossover at $K=2$\n(26.2 vs. 43.5 min)",
        color=OI["blue"],
        side="right",
        ha="center",
        va="bottom",
        shrinkB=6.0,
        fontsize=8.6,
        bold=False,
    )
    add_clean_lateral_callout(
        axL,
        xy=(12.0, cptp_3seed_cum[-1] / 60.0),
        xytext=(11.8, 86.0),
        text="$K=12$: 48.4 vs. 239.3 min\n($4.94\\times$; $3.94\\times$ w/ 3 seeds)",
        color=OI["blue"],
        side="left",
        ha="right",
        va="bottom",
        shrinkB=6.5,
        fontsize=8.6,
        bold=False,
    )

    axL.set_xticks(K)
    axL.set_xticklabels([f"{k}" for k in K])
    axL.set_xlim(0.5, 12.6)
    axL.set_ylim(0, 265)
    axL.set_xlabel(r"Target-gate catalog size $K$ ($X$ to $R_{xy}$)")
    axL.set_ylabel("Cumulative CPU time (min)")
    style_axes(axL, grid="major")
    place_panel_top_legend(axL, ncol=3, fontsize=8.5, pad=6.0, title_above=True)
    axL.set_title(r"(a) Cumulative CPU Runtime vs. $K$", loc="left", pad=46)

    # Panel (b)
    x_idx = np.arange(len(K))
    w = 0.40
    axR.bar(x_idx, per_gate["cptp_opt_mean_s"].values, width=w, color=OI["blue"], alpha=0.88, edgecolor="white",
            label="CPTP-ME opt (204.4 s)", zorder=3)
    g_vals = per_gate["grape_total_s"].values
    g_mask = ~np.isnan(g_vals)
    axR.bar(x_idx[g_mask] + w, g_vals[g_mask], width=w, color=OI["orange"], alpha=0.88, edgecolor="white",
            label="HEOM-GRAPE (1,196.3 s)", zorder=3)

    axR2 = axR.twinx()
    sp1 = df["speedup_vs_grape"].values
    sp3 = df["grape_cum_s"].values / cptp_3seed_cum
    axR2.plot(x_idx, sp1, color=OI["green"], marker="o", ms=4.5, lw=1.8, label="Speedup (1-seed, right)", zorder=5)
    axR2.plot(x_idx, sp3, color=OI["green"], marker="s", ms=4.0, lw=1.4, ls="--", label="Speedup (3-seed, right)", zorder=5)
    axR2.axhline(1.0, color=OI["slate"], ls=":", lw=1.05)
    axR2.text(11.35, 1.15, r"$1\times$ break-even", ha="right", va="bottom", fontsize=8.5, color=OI["slate"])

    axR.set_xticks(x_idx + 0.12)
    axR.set_xticklabels(GATE_LABELS, rotation=26, ha="right")
    axR.set_ylabel("Single-gate synthesis (s)", color=OI["slate"])
    axR2.set_ylabel("Cumulative speedup factor", color=OI["green"])
    axR.set_ylim(0, 1620)
    axR2.set_ylim(0, 6.4)
    axR.grid(True, axis="y", ls=":", lw=0.65, alpha=0.45)
    axR.spines["top"].set_visible(False)
    axR2.spines["top"].set_visible(False)

    h1, l1 = axR.get_legend_handles_labels()
    h2, l2 = axR2.get_legend_handles_labels()
    place_panel_top_legend(axR, handles=h1 + h2, labels=l1 + l2, ncol=2, fontsize=8.5, pad=6.0, title_above=True)
    axR.set_title("(b) Per-Gate Cost & Speedup", loc="left", pad=46)

    export_figure(fig, DIR, "fig4", overleaf_pdf=OV_PDF, source_csvs=[DATA],
                  preset="springer_snjnl", dpi=600, notes="Measured fixed-CPU wall-clock amortization")

if __name__ == "__main__":
    main()
