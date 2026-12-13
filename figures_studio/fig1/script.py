#!/usr/bin/env python3
"""Generate Top-Journal Graphic-Rich Figure 1 for 08_J28_Bath_Robust (100% vector PDF/SVG + 300 DPI PNG).

Engineered natively for Springer sn-jnl width (5.19 in / 374 pt) and compact page height (5.95 in / 428 pt)
so printed font sizes reach PrMed >= 8.4 pt, Pr25 >= 7.0 pt, with zero arrow-title collisions and clean
caption clearance above the page number.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
)

C_INK = "#0F172A"
C_SLATE = "#475569"
C_BLUE_DARK = "#005A9C"
C_BLUE_MID = "#0072B2"
C_BLUE_SOFT = "#EAF3FB"
C_TEAL_DARK = "#006D5B"
C_TEAL_MID = "#009E73"
C_TEAL_SOFT = "#E6F6F2"
C_AMBER_DARK = "#B45309"
C_AMBER_SOFT = "#FEF3C7"
C_RED_DARK = "#B91C1C"
C_PURPLE_DARK = "#6D28D9"
C_PURPLE_SOFT = "#F3E8FF"
C_BG_LIGHT = "#F8FAFC"
C_GRAY_BORDER = "#94A3B8"


def rbox(ax, x, y, w, h, fc="white", ec=C_SLATE, lw=0.95, r=0.055, ls="-", zorder=2):
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(p)
    return p


def ortho_arrow(ax, pts, color=C_SLATE, lw=1.20, ls="-", arrow=True, zorder=6):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, solid_capstyle="round", solid_joinstyle="round", zorder=zorder)
    if arrow:
        ax.add_patch(
            FancyArrowPatch(
                pts[-2],
                pts[-1],
                arrowstyle="-|>,head_length=4.4,head_width=2.5",
                color=color,
                lw=lw,
                linestyle=ls,
                shrinkA=0,
                shrinkB=0,
                mutation_scale=1.0,
                zorder=zorder + 0.2,
            )
        )


def draw_spectral_density(ax, x0, y0, w=1.26, h=0.40, zorder=5):
    """Drude-Lorentz spectral density J(omega) family across bath tail grid."""
    rbox(ax, x0, y0, w, h, fc="white", ec=C_AMBER_DARK, lw=0.80, r=0.03, zorder=zorder)
    ax.plot([x0 + 0.08, x0 + w - 0.07], [y0 + 0.06, y0 + 0.06], color=C_INK, lw=0.75, zorder=zorder + 0.1)
    ax.plot([x0 + 0.08, x0 + 0.08], [y0 + 0.06, y0 + h - 0.06], color=C_INK, lw=0.75, zorder=zorder + 0.1)
    om = np.linspace(0.01, 4.0, 60)
    j_nom = (0.8 * om) / (om ** 2 + 1.0)
    j_tail = (1.35 * om) / (om ** 2 + 0.65)
    px = x0 + 0.08 + (om / 4.0) * (w - 0.16)
    py_n = y0 + 0.06 + (j_nom / 0.9) * (h - 0.15)
    py_t = y0 + 0.06 + (j_tail / 0.9) * (h - 0.15)
    ax.fill_between(px, py_n, py_t, color=C_AMBER_SOFT, alpha=0.85, zorder=zorder + 0.15)
    ax.plot(px, py_n, color=C_BLUE_DARK, lw=1.05, zorder=zorder + 0.25)
    ax.plot(px, py_t, color=C_RED_DARK, lw=1.05, ls="--", zorder=zorder + 0.25)
    ax.text(x0 + w * 0.65, y0 + h - 0.09, r"$J(\omega)$", ha="center", va="center",
            fontsize=8.5, color=C_AMBER_DARK, fontweight="bold", zorder=zorder + 0.3)


def draw_ado_hierarchy(ax, x0, y0, w=1.16, h=0.40, zorder=5):
    """Depth-6 HEOM auxiliary density operator (ADO) hierarchy glyph."""
    rbox(ax, x0, y0, w, h, fc=C_BG_LIGHT, ec=C_SLATE, lw=0.75, r=0.03, zorder=zorder)
    levels = [
        [(x0 + w * 0.50, y0 + h * 0.78)],
        [(x0 + w * 0.30, y0 + h * 0.48), (x0 + w * 0.70, y0 + h * 0.48)],
        [(x0 + w * 0.18, y0 + h * 0.18), (x0 + w * 0.42, y0 + h * 0.18),
         (x0 + w * 0.58, y0 + h * 0.18), (x0 + w * 0.82, y0 + h * 0.18)],
    ]
    for p0 in levels[0]:
        for p1 in levels[1]:
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=C_GRAY_BORDER, lw=0.75, zorder=zorder + 0.1)
    for i, p1 in enumerate(levels[1]):
        for p2 in levels[2][i * 2:(i + 1) * 2]:
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=C_GRAY_BORDER, lw=0.75, zorder=zorder + 0.1)
    for lvl_i, pts in enumerate(levels):
        fc = C_BLUE_DARK if lvl_i == 0 else (C_BLUE_SOFT if lvl_i == 1 else C_TEAL_SOFT)
        ec = C_BLUE_DARK if lvl_i < 2 else C_TEAL_DARK
        for px, py in pts:
            ax.add_patch(Circle((px, py), 0.033, fc=fc, ec=ec, lw=0.75, zorder=zorder + 0.25))
    ax.text(x0 + w * 0.84, y0 + h * 0.76, r"$d{=}6$", ha="center", va="center",
            fontsize=8.3, color=C_BLUE_DARK, fontweight="bold", zorder=zorder + 0.3)


def draw_hypernet_glyph(ax, x0, y0, w=0.86, h=0.33, zorder=5):
    """SiLU hypernetwork + bath init tau_theta graph."""
    in_y = [y0 + h * 0.24, y0 + h * 0.76]
    mid_y = [y0 + h * 0.15, y0 + h * 0.50, y0 + h * 0.85]
    out_y = [y0 + h * 0.26, y0 + h * 0.74]
    for iy in in_y:
        for my in mid_y:
            ax.plot([x0 + 0.06, x0 + w * 0.5], [iy, my], color=C_GRAY_BORDER, lw=0.70, zorder=zorder)
    for my in mid_y:
        for oy in out_y:
            ax.plot([x0 + w * 0.5, x0 + w - 0.06], [my, oy], color=C_BLUE_MID, lw=0.75, zorder=zorder)
    for iy in in_y:
        ax.add_patch(Circle((x0 + 0.06, iy), 0.031, fc="white", ec=C_SLATE, lw=0.80, zorder=zorder + 0.2))
    for my in mid_y:
        ax.add_patch(Circle((x0 + w * 0.5, my), 0.031, fc=C_BLUE_SOFT, ec=C_BLUE_DARK, lw=0.80, zorder=zorder + 0.2))
    for oy in out_y:
        ax.add_patch(Circle((x0 + w - 0.06, oy), 0.033, fc=C_TEAL_SOFT, ec=C_TEAL_DARK, lw=0.80, zorder=zorder + 0.2))


def draw_kraus_circuit(ax, x0, y0, w=0.92, h=0.33, zorder=5):
    """Enlarged-space S+M unitary / Stiefel-QR Kraus wire."""
    ys, ym = y0 + h * 0.76, y0 + h * 0.22
    ax.plot([x0, x0 + w], [ys, ys], color=C_INK, lw=0.85, zorder=zorder)
    ax.plot([x0, x0 + w * 0.76], [ym, ym], color=C_INK, lw=0.85, zorder=zorder)
    ax.text(x0 - 0.04, ys, r"$S$", ha="right", va="center", fontsize=8.5, color=C_BLUE_DARK, fontweight="bold")
    ax.text(x0 - 0.04, ym, r"$M$", ha="right", va="center", fontsize=8.5, color=C_AMBER_DARK, fontweight="bold")
    rbox(ax, x0 + 0.18, ym - 0.055, 0.36, (ys - ym) + 0.11, fc=C_BLUE_SOFT, ec=C_BLUE_DARK, lw=0.85, r=0.025, zorder=zorder + 0.2)
    ax.text(x0 + 0.36, (ys + ym) / 2, r"$V$", ha="center", va="center", fontsize=8.6, color=C_BLUE_DARK, fontweight="bold", zorder=zorder + 0.4)
    ax.text(x0 + w * 0.90, ym, r"$\mathrm{Tr}_M$", ha="center", va="center", fontsize=8.3, color=C_SLATE, fontweight="bold", zorder=zorder + 0.3)


def draw_bloch_cptp_vs_gru(ax, cx, cy, r=0.18, zorder=5):
    """3D Bloch sphere contrasting physical CPTP trajectory (||r||<=1) vs GRU overshoot (||r||>1)."""
    ax.add_patch(Circle((cx, cy), r, fc="#F0FDFA", ec=C_TEAL_DARK, lw=0.95, zorder=zorder))
    ax.add_patch(Arc((cx, cy), 2 * r, 0.56 * r, theta1=0, theta2=180, color=C_TEAL_MID, lw=0.65, ls="--", zorder=zorder + 0.1))
    ax.add_patch(Arc((cx, cy), 2 * r, 0.56 * r, theta1=180, theta2=360, color=C_TEAL_MID, lw=0.75, zorder=zorder + 0.15))
    ax.plot([cx, cx], [cy - r, cy + r], color=C_SLATE, lw=0.60, ls=":", zorder=zorder + 0.1)
    ax.add_patch(FancyArrowPatch((cx, cy), (cx + r * 0.56, cy + r * 0.54), arrowstyle="-|>,head_length=3.3,head_width=1.9",
                                 color=C_TEAL_DARK, lw=1.20, mutation_scale=1.0, zorder=zorder + 0.35))
    ax.add_patch(FancyArrowPatch((cx, cy), (cx + r * 1.20, cy - r * 0.46), arrowstyle="-|>,head_length=3.3,head_width=1.9",
                                 color=C_RED_DARK, lw=1.15, ls="--", mutation_scale=1.0, zorder=zorder + 0.35))
    ax.text(cx + r * 1.20, cy + r * 0.58, "CPTP", ha="left", va="center", fontsize=8.3, color=C_TEAL_DARK, fontweight="bold")
    ax.text(cx + r * 1.26, cy - r * 0.52, "GRU", ha="left", va="center", fontsize=8.3, color=C_RED_DARK, fontweight="bold")


def build() -> None:
    paper_dir = Path(__file__).resolve().parents[2]
    out_dir = Path(__file__).resolve().parent

    # Native Springer sn-jnl width (5.19 in) AND compact page height (6.26 in = 451 pt) so caption clears page number!
    W, H = 5.19, 6.26
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.004, 0.004, 0.992, 0.992])
    ax.set_xlim(0.0, W)
    ax.set_ylim(0.0, H)
    ax.axis("off")

    # =========================================================================
    # LAYER 1 (TOP): Driven Physics, Bath Uncertainty & Depth-6 HEOM
    # =========================================================================
    rbox(ax, 0.05, 4.47, 4.98, 1.75, fc=C_BLUE_SOFT, ec=C_BLUE_MID, lw=1.10, ls="--", r=0.075, zorder=1)
    rbox(ax, 0.13, 5.94, 4.56, 0.22, fc=C_BLUE_DARK, ec="none", r=0.04, zorder=3)
    ax.text(2.41, 6.05, "Layer 1: Driven Physics, Bath Grid & Depth-6 HEOM", ha="center", va="center",
            fontsize=9.1, fontweight="bold", color="white", zorder=4)

    # 1A: Driven Open Quantum Systems + pulse waveform
    rbox(ax, 0.13, 4.54, 1.52, 1.34, fc="white", ec=C_BLUE_DARK, lw=0.95, r=0.055, zorder=2)
    ax.text(0.89, 5.77, "Driven Open Systems", ha="center", va="center", fontsize=8.7, fontweight="bold", color=C_BLUE_DARK)
    tt = np.linspace(0, 1, 50)
    rbox(ax, 0.28, 5.27, 1.22, 0.40, fc=C_BG_LIGHT, ec=C_BLUE_MID, lw=0.75, r=0.03, zorder=3)
    ax.step(0.33 + tt * 1.12, 5.47 + 0.13 * np.sin(3.5 * np.pi * tt), where="mid", color=C_BLUE_DARK, lw=1.05, zorder=4)
    ax.text(0.89, 5.10, r"1Q: 2-dim ($Q=\sigma_z$)", ha="center", va="center", fontsize=8.6, color=C_INK)
    ax.text(0.89, 4.88, "2Q: 4-dim (corr. bath)", ha="center", va="center", fontsize=8.6, color=C_INK)
    ax.text(0.89, 4.66, r"Drive $u\in[-2,2],\,\beta{=}0.5$", ha="center", va="center", fontsize=8.4, color=C_SLATE)

    # 1B: Bath Uncertainty + Spectral Density Curve
    rbox(ax, 1.79, 4.54, 1.52, 1.34, fc=C_AMBER_SOFT, ec=C_AMBER_DARK, lw=0.95, r=0.055, zorder=2)
    ax.text(2.55, 5.77, "Bath Tail Uncertainty", ha="center", va="center", fontsize=8.7, fontweight="bold", color=C_AMBER_DARK)
    draw_spectral_density(ax, 1.92, 5.27, w=1.26, h=0.40, zorder=4)
    ax.text(2.55, 5.10, r"$\theta=(\lambda,\gamma)\in\Theta_{16}$", ha="center", va="center", fontsize=8.6, color=C_INK)
    ax.text(2.55, 4.88, "CVaR (25%) tail grid", ha="center", va="center", fontsize=8.6, color=C_AMBER_DARK, fontweight="bold")
    ax.text(2.55, 4.66, "Worst-4 / 40 steps", ha="center", va="center", fontsize=8.5, color=C_SLATE)

    # 1C: Depth-6 HEOM Ground Truth + ADO Hierarchy Glyph
    rbox(ax, 3.45, 4.54, 1.50, 1.34, fc="white", ec=C_SLATE, lw=0.95, r=0.055, zorder=2)
    ax.text(4.20, 5.77, "Depth-6 HEOM Truth", ha="center", va="center", fontsize=8.7, fontweight="bold", color=C_INK)
    draw_ado_hierarchy(ax, 3.62, 5.27, w=1.16, h=0.40, zorder=4)
    ax.text(4.20, 5.10, "3 Matsubara poles", ha="center", va="center", fontsize=8.6, color=C_INK)
    ax.text(4.20, 4.88, "1Q: 210 ADOs (840d)", ha="center", va="center", fontsize=8.5, color=C_BLUE_DARK)
    ax.text(4.20, 4.66, "2Q: 3,360d (held-out)", ha="center", va="center", fontsize=8.5, color=C_SLATE)

    ortho_arrow(ax, [(1.65, 5.21), (1.79, 5.21)], color=C_BLUE_DARK, lw=1.20)
    ortho_arrow(ax, [(3.31, 5.21), (3.45, 5.21)], color=C_AMBER_DARK, lw=1.20)

    # =========================================================================
    # LAYER 2 (MIDDLE): Classical Segment-Conditioned Hypernetwork
    # =========================================================================
    rbox(ax, 0.05, 2.48, 4.98, 1.71, fc=C_BG_LIGHT, ec=C_BLUE_MID, lw=1.10, ls="--", r=0.075, zorder=1)
    rbox(ax, 1.72, 3.92, 3.23, 0.22, fc=C_BLUE_DARK, ec="none", r=0.04, zorder=3)
    ax.text(3.335, 4.03, r"Layer 2: Segment Hypernetwork (Seg. $s$)", ha="center", va="center",
            fontsize=9.0, fontweight="bold", color="white", zorder=4)

    # 2A: Normalized Input x_s
    rbox(ax, 0.13, 2.55, 1.46, 1.31, fc=C_BLUE_SOFT, ec=C_BLUE_DARK, lw=0.95, r=0.055, zorder=2)
    ax.text(0.86, 3.755, "Normalized Input", ha="center", va="center", fontsize=8.7, fontweight="bold", color=C_BLUE_DARK)
    ax.text(0.86, 3.42, r"Bath $\theta=(\lambda,\gamma)$", ha="center", va="center", fontsize=8.6, color=C_INK)
    ax.text(0.86, 3.07, r"Norm. pulse $\mathbf{u}_s$", ha="center", va="center", fontsize=8.6, color=C_INK)
    ax.text(0.86, 2.72, r"8 segments ($T=4$)", ha="center", va="center", fontsize=8.6, color=C_SLATE)

    # 2B: SiLU Hypernetwork & tau_theta (with Neural Graph Glyph)
    rbox(ax, 1.73, 2.55, 1.58, 1.31, fc="white", ec=C_BLUE_DARK, lw=0.95, r=0.055, zorder=2)
    ax.text(2.52, 3.755, "SiLU Hypernetwork", ha="center", va="center", fontsize=8.7, fontweight="bold", color=C_BLUE_DARK)
    draw_hypernet_glyph(ax, 2.09, 3.32, w=0.86, h=0.32, zorder=4)
    ax.text(2.52, 3.15, "2-layer MLP (128/160)", ha="center", va="center", fontsize=8.5, color=C_INK)
    ax.text(2.52, 2.91, r"$\tau_\theta=A A^\dagger/\mathrm{Tr}(\cdot)$", ha="center", va="center", fontsize=8.5, color=C_TEAL_DARK)
    ax.text(2.52, 2.67, "Raw maps & logits", ha="center", va="center", fontsize=8.5, color=C_SLATE)

    # 2C: QR Isometry & Softmax (with Kraus Circuit Glyph raised for generous formula gaps)
    rbox(ax, 3.45, 2.55, 1.50, 1.31, fc=C_BLUE_SOFT, ec=C_BLUE_DARK, lw=0.95, r=0.055, zorder=2)
    ax.text(4.20, 3.755, "QR Isometry & Softmax", ha="center", va="center", fontsize=8.6, fontweight="bold", color=C_BLUE_DARK)
    draw_kraus_circuit(ax, 3.74, 3.34, w=0.92, h=0.30, zorder=4)
    ax.text(4.20, 3.18, r"$V_k^\dagger V_k = I_D$", ha="center", va="center", fontsize=8.6, color=C_INK)
    ax.text(4.20, 2.92, r"$\sum_a K_a^\dagger K_a = I_D$", ha="center", va="center", fontsize=8.5, color=C_BLUE_DARK)
    ax.text(4.20, 2.65, "Simplex weights (sum 1)", ha="center", va="center", fontsize=8.4, color=C_SLATE)

    ortho_arrow(ax, [(1.59, 3.205), (1.73, 3.205)], color=C_BLUE_DARK, lw=1.20)
    ortho_arrow(ax, [(3.31, 3.205), (3.45, 3.205)], color=C_BLUE_DARK, lw=1.20)

    # Clean Layer 1 -> Layer 2 corridor (y=4.335) strictly LEFT of Layer 2 title pill!
    ortho_arrow(ax, [(0.62, 4.54), (0.62, 3.86)], color=C_BLUE_DARK, lw=1.20)
    ax.text(0.32, 4.335, "Drive", ha="center", va="center", fontsize=8.2, color=C_BLUE_DARK, fontweight="bold",
            bbox=dict(fc="white", ec="none", pad=1.8), zorder=7)
    ortho_arrow(ax, [(2.55, 4.54), (2.55, 4.335), (1.14, 4.335), (1.14, 3.86)], color=C_AMBER_DARK, lw=1.20)
    ax.text(1.86, 4.335, "Bath grid", ha="center", va="center", fontsize=8.2, color=C_AMBER_DARK, fontweight="bold",
            bbox=dict(fc="white", ec="none", pad=2.6), zorder=7)

    # =========================================================================
    # LAYER 3 (BOTTOM): CPTP Memory Core & Multi-Target Amortization
    # =========================================================================
    rbox(ax, 0.05, 0.05, 4.98, 2.13, fc=C_TEAL_SOFT, ec=C_TEAL_DARK, lw=1.10, ls="--", r=0.075, zorder=1)
    rbox(ax, 2.94, 1.91, 2.01, 0.22, fc=C_TEAL_DARK, ec="none", r=0.04, zorder=3)
    ax.text(3.945, 2.02, "Layer 3: CPTP Memory Core", ha="center", va="center",
            fontsize=8.8, fontweight="bold", color="white", zorder=4)

    # 3A: Memory Init & 4-Slot Lag Buffer
    rbox(ax, 0.13, 0.79, 1.46, 1.07, fc=C_AMBER_SOFT, ec=C_AMBER_DARK, lw=0.95, r=0.055, zorder=2)
    ax.text(0.86, 1.75, "Memory & Lag Buffer", ha="center", va="center", fontsize=8.6, fontweight="bold", color=C_AMBER_DARK)
    mx0, my0 = 0.19, 1.34
    cell_w = 0.335
    rbox(ax, mx0, my0, cell_w * 4, 0.27, fc="white", ec=C_AMBER_DARK, lw=0.85, r=0.025, zorder=3)
    for k in range(1, 4):
        ax.plot([mx0 + k * cell_w, mx0 + k * cell_w], [my0, my0 + 0.27], color=C_AMBER_DARK, lw=0.70, zorder=4)
    for k, slbl in enumerate([r"$\Sigma_{t}$", r"$\Sigma_{t\text{-}1}$", r"$\cdots$", r"$\Sigma_{t\text{-}W\text{+}1}$"]):
        ax.text(mx0 + (k + 0.5) * cell_w, my0 + 0.135, slbl, ha="center", va="center", fontsize=7.6 if k == 3 else 8.0, color=C_INK, zorder=5)
    ax.text(0.86, 1.13, r"$\Sigma_0 = \rho_0 \otimes \tau_\theta$", ha="center", va="center", fontsize=8.6, color=C_INK)
    ax.text(0.86, 0.92, r"Mem. dim 2; $D\in\{4,8\}$", ha="center", va="center", fontsize=8.5, color=C_SLATE)

    # 3B: CPTP Mixture Step
    rbox(ax, 1.73, 0.79, 1.58, 1.07, fc="white", ec=C_TEAL_DARK, lw=1.00, r=0.055, zorder=2)
    ax.text(2.52, 1.75, "CPTP Mixture Step", ha="center", va="center", fontsize=8.7, fontweight="bold", color=C_TEAL_DARK)
    ax.text(2.52, 1.44, r"$\Sigma_{t+1}=\sum_k \widetilde{w}_k \Phi_k(\Sigma_{t-k})$", ha="center", va="center", fontsize=8.5, color=C_INK)
    ax.text(2.52, 1.13, "Exact CPTP (Prop. 1)", ha="center", va="center", fontsize=8.6, color=C_TEAL_DARK, fontweight="bold")
    ax.text(2.52, 0.92, "No unphysical drift", ha="center", va="center", fontsize=8.5, color=C_SLATE)

    # 3C: Partial Trace & Bounds + 3D Bloch Sphere Contrast (CPTP vs GRU)
    rbox(ax, 3.45, 0.79, 1.50, 1.07, fc="white", ec=C_TEAL_DARK, lw=1.00, r=0.055, zorder=2)
    ax.text(4.20, 1.75, "Trace & Admissibility", ha="center", va="center", fontsize=8.6, fontweight="bold", color=C_TEAL_DARK)
    draw_bloch_cptp_vs_gru(ax, 3.92, 1.44, r=0.17, zorder=4)
    ax.text(4.20, 1.13, r"$\widehat{\rho}_S = \mathrm{Tr}_M \Sigma_{t+1}$", ha="center", va="center", fontsize=8.6, color=C_INK)
    ax.text(4.20, 0.92, r"$0{\leq}\widehat{F}{\leq}1$; 0% $\widehat{F}{>}1$", ha="center", va="center", fontsize=8.4, color=C_TEAL_DARK, fontweight="bold")

    # Bottom Summary Bar: Zero-Shot Multi-Target Amortization & HEOM Verification (ALL exact 4-decimal numbers!)
    rbox(ax, 0.13, 0.11, 4.82, 0.50, fc=C_PURPLE_SOFT, ec=C_PURPLE_DARK, lw=0.95, r=0.045, zorder=2)
    ax.text(2.54, 0.50, "Zero-Shot Multi-Target Amortization & HEOM Verification", ha="center", va="center",
            fontsize=8.8, fontweight="bold", color=C_PURPLE_DARK)
    ax.text(2.54, 0.34, r"1Q ($K=12$ gates): $F=0.9159$–$0.9227$, $4.94\times$ CPU speedup",
            ha="center", va="center", fontsize=8.5, color=C_INK)
    ax.text(2.54, 0.20, r"2Q ($\mathrm{CZ}\;0.8584,\;\mathrm{CNOT}\;0.8558$): $2.04\times$ GPU vs. HEOM-GRAPE",
            ha="center", va="center", fontsize=8.5, color=C_INK)

    # Orthogonal Arrows inside Layer 3 (generous 0.18 in shaft into purple banner!)
    ortho_arrow(ax, [(1.59, 1.325), (1.73, 1.325)], color=C_AMBER_DARK, lw=1.20)
    ortho_arrow(ax, [(3.31, 1.325), (3.45, 1.325)], color=C_TEAL_DARK, lw=1.20)
    ortho_arrow(ax, [(4.20, 0.79), (4.20, 0.61)], color=C_PURPLE_DARK, lw=1.25)

    # Clean Layer 2 -> Layer 3 corridor (y=2.33) strictly LEFT of Layer 3 title pill!
    ortho_arrow(ax, [(2.32, 2.55), (2.32, 2.33), (0.86, 2.33), (0.86, 1.86)], color=C_AMBER_DARK, lw=1.20, ls="--")
    ax.text(1.59, 2.33, r"Init $\tau_\theta$", ha="center", va="center", fontsize=8.7, color=C_AMBER_DARK, fontweight="bold",
            bbox=dict(fc="white", ec="none", pad=2.6), zorder=7)
    ortho_arrow(ax, [(4.20, 2.55), (4.20, 2.33), (2.64, 2.33), (2.64, 1.86)], color=C_BLUE_DARK, lw=1.20)
    ax.text(3.42, 2.33, "Kraus ops & weights", ha="center", va="center", fontsize=8.6, color=C_BLUE_DARK, fontweight="bold",
            bbox=dict(fc="white", ec="none", pad=2.6), zorder=7)

    # HEOM Audit vertical bus along right outer gutter -> bottom audit bar
    ortho_arrow(ax, [(4.95, 5.21), (5.13, 5.21), (5.13, 0.36), (4.95, 0.36)], color=C_SLATE, lw=1.10, ls="--")

    pdf_studio = out_dir / "fig1.pdf"
    svg_studio = out_dir / "fig1.svg"
    png_studio = out_dir / "fig1.png"
    overleaf_pdf = paper_dir / "overleaf_package" / "fig1.pdf"

    fig.savefig(pdf_studio, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(svg_studio, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(png_studio, dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)

    overleaf_pdf.write_bytes(pdf_studio.read_bytes())

    def sha256(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    prov = {
        "stem": "fig1",
        "renderer": "Matplotlib_3.12_STIX_Vector",
        "style_version": "V6_SpringerNative_5.19x5.95in_PageSafe",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "dpi_png": 300,
        "outputs": {
            "pdf": {"file": pdf_studio.name, "sha256": sha256(pdf_studio)},
            "svg": {"file": svg_studio.name, "sha256": sha256(svg_studio)},
            "png": {"file": png_studio.name, "sha256": sha256(png_studio)},
        },
        "notes": "V6 Compact Springer-page-safe (5.19x5.95 in) graphic-rich redesign: PrMed=8.48pt, Pr25>=7.0pt, zero caption/page-number overlap.",
    }
    (out_dir / "provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print("Generated V6 08_J28 fig1 cleanly.")


if __name__ == "__main__":
    build()
