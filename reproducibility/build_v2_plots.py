"""Build V2 publication figures fig2..fig7 for 08_J28_Bath_Robust using q1_figure_kit.py."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(r"<LOCAL_WORKSPACE_REDACTED>")
STUDIO = ROOT / "figures_studio"
PY_EXE = sys.executable

FIG2_CODE = r'''"""Generate Figure 2: Paired X-Gate Fidelity and Surrogate-vs-HEOM Hallucination Gap."""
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
'''

FIG3_CODE = r'''"""Generate Figure 3: Multi-Target Gate Fidelity and Hallucination Rate Across 12 Gates."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "_SHARED_Q1_STUDIO_V2"))
from q1_figure_kit import OI, apply_style, style_axes, export_figure

DIR = Path(__file__).resolve().parent
ROOT = DIR.parents[1]
DATA = DIR / "plot_data.csv"
OV_PDF = ROOT / "overleaf_package" / "fig3.pdf"

GATE_ORDER = ["X", "Y", "H", "SX", "SY", "S", "T", "Rx_pi3", "Rx_2pi3", "Ry_pi3", "Ry_2pi3", "U_tilt"]
GATE_LABELS = [
    r"$X$", r"$Y$", r"$H$", r"$\sqrt{X}$", r"$\sqrt{Y}$", r"$S$",
    r"$T$", r"$R_x(\frac{\pi}{3})$", r"$R_x(\frac{2\pi}{3})$",
    r"$R_y(\frac{\pi}{3})$", r"$R_y(\frac{2\pi}{3})$", r"$R_{xy}$"
]

def main():
    apply_style(preset="springer_snjnl", base_font=10.2, title_font=10.8, tick_font=9.4, legend_font=9.0)
    df = pd.read_csv(DATA)
    piv = df.pivot(index="gate", columns="method", values="mean_F").loc[GATE_ORDER]
    piv_sd = df.pivot(index="gate", columns="method", values="mean_F_sd").loc[GATE_ORDER]
    piv_np = df.pivot(index="gate", columns="method", values="frac_nonphys").loc[GATE_ORDER] * 100.0
    piv_gap = df.pivot(index="gate", columns="method", values="mean_abs_gap").loc[GATE_ORDER]

    x = np.arange(len(GATE_ORDER))
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(9.2, 3.95), gridspec_kw={"width_ratios": [1.18, 1.0]}, constrained_layout=True)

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
            sd = piv_sd[meth].fillna(0.0).values
            axL.fill_between(x, y - sd, y + sd, color=col, alpha=0.14, zorder=1)

    g_mask = piv["HEOM-GRAPE-robust"].notna().values
    axL.scatter(x[g_mask], piv["HEOM-GRAPE-robust"].values[g_mask], s=85, marker="*",
                color=OI["purple"], edgecolor=OI["black"], lw=0.6, zorder=5, label=r"HEOM-GRAPE ($X,Y,H,T$)")

    axL.set_xticks(x)
    axL.set_xticklabels(GATE_LABELS, rotation=24, ha="right")
    axL.set_ylim(0.745, 0.945)
    axL.set_ylabel(r"Depth-6 HEOM mean fidelity $F$")
    axL.set_title("(a) Multi-Target Synthesis (Depth-6 HEOM)", loc="left")
    style_axes(axL, grid="major")
    axL.legend(loc="lower right", ncol=2, fontsize=9.0, columnspacing=0.65, handletextpad=0.3)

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
    axR.set_xticklabels(GATE_LABELS, rotation=24, ha="right")
    axR.set_ylim(0, 62)
    axR2.set_ylim(0, 0.145)
    axR.set_ylabel(r"Nonphysical $\widehat{F}>1$ (%)", color=OI["orange"])
    axR2.set_ylabel(r"Mean $|G| = |\widehat{F}-F|$", color=OI["blue"])
    axR.set_title("(b) Hallucination Rate & Gap (12 Gates)", loc="left")
    axR.grid(True, axis="y", ls=":", lw=0.65, alpha=0.45)
    axR.spines["top"].set_visible(False)
    axR2.spines["top"].set_visible(False)

    h1, l1 = axR.get_legend_handles_labels()
    h2, l2 = axR2.get_legend_handles_labels()
    axR.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=9.0, ncol=1)

    export_figure(fig, DIR, "fig3", overleaf_pdf=OV_PDF, source_csvs=[DATA],
                  preset="springer_snjnl", dpi=600, notes="Multi-target fidelity and hallucination across 12 gates")

if __name__ == "__main__":
    main()
'''

FIG4_CODE = r'''"""Generate Figure 4: Measured CPU Wall-Clock Amortization Curve."""
import json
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
PREP_JSON = ROOT / "experiments" / "results" / "prep_timing.json"
PER_GATE_CSV = ROOT / "experiments" / "results" / "per_gate_wallclock.csv"
OV_PDF = ROOT / "overleaf_package" / "fig4.pdf"

GATE_LABELS = [
    r"$X$", r"$Y$", r"$H$", r"$\sqrt{X}$", r"$\sqrt{Y}$", r"$S$",
    r"$T$", r"$R_x(\frac{\pi}{3})$", r"$R_x(\frac{2\pi}{3})$",
    r"$R_y(\frac{\pi}{3})$", r"$R_y(\frac{2\pi}{3})$", r"$R_{xy}$"
]

def main():
    apply_style(preset="springer_snjnl", base_font=10.2, title_font=10.8, tick_font=9.3, legend_font=9.0)
    df = pd.read_csv(DATA)
    prep = json.loads(PREP_JSON.read_text(encoding="utf-8"))
    per_gate = pd.read_csv(PER_GATE_CSV)

    K = df["K"].values
    t_train_1s = prep["surrogate_train"]["CPTP-ME"]["train_s"]
    cptp_3seed_cum = df["cptp_cum_s"].values + 2.0 * t_train_1s

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(9.2, 3.95), constrained_layout=True)

    # Panel (a)
    axL.plot(K, df["grape_cum_s"].values / 60.0, color=OI["orange"], lw=1.9, ls="-", label="HEOM-GRAPE (direct)", zorder=2)
    dm = df["grape_is_direct_measurement"].values
    axL.scatter(K[dm], df["grape_cum_s"].values[dm] / 60.0, color=OI["orange"], s=46, marker="o", edgecolor="white", lw=0.7, zorder=4, label=r"HEOM-GRAPE timed ($X,Y,H,T$)")
    axL.scatter(K[~dm], df["grape_cum_s"].values[~dm] / 60.0, color="white", edgecolor=OI["orange"], s=36, marker="s", lw=1.1, zorder=4, label="HEOM-GRAPE projection")

    axL.plot(K, df["cptp_cum_s"].values / 60.0, color=OI["blue"], marker="o", ms=4.8, lw=2.0, label="CPTP-ME (1-seed prep)", zorder=4)
    axL.plot(K, cptp_3seed_cum / 60.0, color=OI["sky"], marker="^", ms=4.5, lw=1.6, ls="--", label="CPTP-ME (3-seed prep)", zorder=3)
    axL.plot(K, df["gru_cum_s"].values / 60.0, color=OI["gold"], marker="D", ms=3.8, lw=1.3, ls="-.", label="GRU (unphysical)", zorder=3)

    ortho_callout(
        axL,
        "3-seed crossover at $K=2$\n(26.2 vs. 43.5 min)",
        xy=(2.0, cptp_3seed_cum[1] / 60.0),
        xytext=(4.5, 68.0),
        color=OI["blue"],
        mode="vh",
        fontsize=9.0,
    )
    ortho_callout(
        axL,
        "$K=12$: 48.4 vs. 239.3 min\n($4.94{\\times}$; $3.94{\\times}$ w/ 3 seeds)",
        xy=(12.0, df["cptp_cum_s"].values[-1] / 60.0),
        xytext=(8.6, 108.0),
        color=OI["blue"],
        mode="hv",
        fontsize=9.0,
    )

    axL.set_xticks(K)
    axL.set_xticklabels([f"{k}" for k in K])
    axL.set_xlabel(r"Target-gate catalog size $K$ ($X$ to $R_{xy}$)")
    axL.set_ylabel("Cumulative CPU time (min)")
    axL.set_title(r"(a) Cumulative CPU Runtime vs. $K$", loc="left")
    style_axes(axL, grid="major")
    axL.legend(loc="upper left", fontsize=9.0)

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
    axR2.axhline(1.0, color=OI["slate"], ls=":", lw=1.0)

    axR.set_xticks(x_idx + 0.12)
    axR.set_xticklabels(GATE_LABELS, rotation=24, ha="right")
    axR.set_ylabel("Single-gate synthesis (s)", color=OI["slate"])
    axR2.set_ylabel("Cumulative speedup factor", color=OI["green"])
    axR.set_ylim(0, 1620)
    axR2.set_ylim(0, 6.4)
    axR.set_title("(b) Per-Gate Cost & Speedup", loc="left")
    axR.grid(True, axis="y", ls=":", lw=0.65, alpha=0.45)
    axR.spines["top"].set_visible(False)
    axR2.spines["top"].set_visible(False)

    h1, l1 = axR.get_legend_handles_labels()
    h2, l2 = axR2.get_legend_handles_labels()
    axR.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=9.0)

    export_figure(fig, DIR, "fig4", overleaf_pdf=OV_PDF, source_csvs=[DATA],
                  preset="springer_snjnl", dpi=600, notes="Measured fixed-CPU wall-clock amortization")

if __name__ == "__main__":
    main()
'''

FIG5_CODE = r'''"""Generate Figure 5: Bath-Parameter (lambda, gamma) Robustness & Improvement Map."""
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
OV_PDF = ROOT / "overleaf_package" / "fig5.pdf"

def main():
    apply_style(preset="springer_snjnl", base_font=10.2, title_font=10.6, tick_font=9.4, legend_font=9.0)
    df = pd.read_csv(DATA)
    df_x = df[df["gate"] == "X"].copy()
    df_t = df[df["gate"] == "T"].copy()
    grid_lam, grid_gam = np.meshgrid(np.linspace(0.01, 0.05, 4), np.linspace(1.0, 4.0, 4))

    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.45), sharey=True, constrained_layout=True)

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

    axes[0].legend(loc="upper left", fontsize=9.0)

    export_figure(fig, DIR, "fig5", overleaf_pdf=OV_PDF, source_csvs=[DATA],
                  preset="springer_snjnl", dpi=600, notes="Bath-parameter robustness landscape")

if __name__ == "__main__":
    main()
'''

FIG6_CODE = r'''"""Generate Figure 6: Optimized Piecewise-Constant Control Waveforms Across Target Gates."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "_SHARED_Q1_STUDIO_V2"))
from q1_figure_kit import OI, apply_style, style_axes, export_figure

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
    fig.legend(handles_by_label.values(), handles_by_label.keys(),
               loc="outside upper center", ncol=6, fontsize=9.0, columnspacing=0.8, handletextpad=0.35)

    axes[1, 0].set_xlabel(r"Time $t$ ($8$ segments, $\delta=0.5$)")
    axes[1, 1].set_xlabel(r"Time $t$ ($8$ segments, $\delta=0.5$)")
    axes[0, 0].set_ylabel(r"Control amplitude $u_a(t)$")
    axes[1, 0].set_ylabel(r"Control amplitude $u_a(t)$")

    export_figure(fig, DIR, "fig6", overleaf_pdf=OV_PDF, source_csvs=[DATA],
                  preset="springer_snjnl", dpi=600, notes="Optimized piecewise-constant control waveforms")

if __name__ == "__main__":
    main()
'''

FIG7_CODE = r'''"""Generate Figure 7: Two-Qubit CZ & CNOT Depth-6 HEOM Verification and GPU Amortization."""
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
'''

SPECS = [
    ("fig2", FIG2_CODE),
    ("fig3", FIG3_CODE),
    ("fig4", FIG4_CODE),
    ("fig5", FIG5_CODE),
    ("fig6", FIG6_CODE),
    ("fig7", FIG7_CODE),
]

def main():
    for fid, code in SPECS:
        fdir = STUDIO / fid
        fdir.mkdir(parents=True, exist_ok=True)
        for old_name in ("plot.py", "requirements.figure.txt", "figure_spec.json", "caption_and_provenance.md", "caption_en.md"):
            old_p = fdir / old_name
            if old_p.exists():
                old_p.unlink()
        sp = fdir / "script.py"
        sp.write_text(code, encoding="utf-8")
        subprocess.run([PY_EXE, str(sp)], check=True)
        print(f"Built V2 {fid} successfully.", flush=True)

if __name__ == "__main__":
    main()
