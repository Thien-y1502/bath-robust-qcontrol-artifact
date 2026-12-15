"""
Figure Redesign Engineer F4 — Clean Scientific Process-Flow & Pure-Vector Builder
Covers 5 papers in MORNING_HANDOFF_23_FIRM_Q1/01_OVERLEAF_FLAT_FOLDERS:
  1. 05_Bilinear_Application_Sub_ver (IEEEtai, 7.16 in): fig1.pdf (7.16x3.85), fig2.pdf (7.16x4.20)
  2. 12_P06_Bath-Robust_Non-Markovian_Quantum_Control (sn-jnl, 5.20 in): fig1.pdf (5.20x4.35), fig5.pdf (5.20x5.00, imgs=0)
  3. 20_Quantile-Polytope_Verification_Two-User_RSMA (IEEEtran[conf], 7.16 in): fig1.pdf (7.16x3.55)
  4. 21_HirotaBridge (cas-sc, 6.50 in): fig1.pdf (6.50x3.55), fig4.pdf (6.50x3.55, imgs=0)
  5. 22_Exact_Symmetry_Reduction_Logical_Quantum_Paging (IEEEtran[conf], 7.16 in): fig1.pdf (7.16x3.55)

Design Standard:
- Exact 1.0x print-native widths (zero LaTeX downscaling)
- Clean academic geometry, STIX serif Type-42 fonts, restrained palette, orthogonal routing
- ZERO decorative clipart icons, ZERO raster images (imgs == 0 verified via pymupdf)
- Fail-closed raw data loading & 100% verbatim manuscript fidelity
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.ticker as mticker
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Polygon
from matplotlib.lines import Line2D
import pymupdf


FLAT_ROOT = Path(r"D:\AI_WORK\Fix_paper\MORNING_HANDOFF_23_FIRM_Q1\01_OVERLEAF_FLAT_FOLDERS")
Q1_ROOT = Path(r"D:\AI_WORK\Fix_paper\Q1_UPGRADE_202612")
PREVIEW_DIR = Path(r"C:\Users\OS\.gemini\antigravity\brain\1dbe2a82-e6ba-46dc-9d28-46a9a8469a1e\scratch\new_figs")
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

C = {
    "ink": "#1A1F2B",
    "slate": "#475569",
    "muted": "#94A3B8",
    "grid": "#E2E8F0",
    "navy": "#1D4E89",
    "navy_lt": "#EDF4FA",
    "teal": "#1B7A68",
    "teal_lt": "#ECF7F4",
    "brick": "#B84336",
    "brick_lt": "#FCEFEC",
    "amber": "#B4690E",
    "amber_lt": "#FEF6EB",
    "gray_bg": "#F8FAFC",
    "border": "#CBD5E1",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.0,
    "axes.titlesize": 9.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.4,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.8,
})


def box(ax, x, y, w, h, fc="white", ec=C["ink"], lw=0.85, ls="-", r=0.04, z=3):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
    )
    ax.add_patch(p)
    return p


def arrow(ax, p1, p2, color=C["ink"], lw=1.0, ls="-", z=5, style="-|>,head_length=4.2,head_width=2.2"):
    a = FancyArrowPatch(
        p1, p2, arrowstyle=style,
        color=color, lw=lw, linestyle=ls, shrinkA=0, shrinkB=0, zorder=z,
    )
    ax.add_patch(a)


def ortho(ax, pts, color=C["ink"], lw=1.0, ls="-", z=5):
    if len(pts) > 2:
        ax.plot([p[0] for p in pts[:-1]], [p[1] for p in pts[:-1]],
                color=color, lw=lw, ls=ls, zorder=z, solid_capstyle="butt")
    arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls, z=z)


def draw_vector_colorbar(fig, rect, cmap_name, vmin, vmax, label="", ticks=None,
                         fmt="%.2f", tick_fontsize=7.6, label_fontsize=8.2, n_bins=128):
    """Draw a 100% pure-vector vertical colorbar using Rectangle slices (imgs = 0)."""
    cax = fig.add_axes(rect)
    cmap = matplotlib.colormaps[cmap_name]
    edges = np.linspace(vmin, vmax, n_bins + 1)
    for i in range(n_bins):
        val = 0.5 * (edges[i] + edges[i + 1])
        norm_v = (val - vmin) / (vmax - vmin) if vmax > vmin else 0.5
        col = cmap(np.clip(norm_v, 0.0, 1.0))
        cax.add_patch(Rectangle(
            (0.0, edges[i]), 1.0, edges[i + 1] - edges[i],
            facecolor=col, edgecolor=col, linewidth=0.25, antialiased=False,
        ))
    cax.set_xlim(0.0, 1.0)
    cax.set_ylim(vmin, vmax)
    cax.set_xticks([])
    cax.yaxis.tick_right()
    cax.yaxis.set_label_position("right")
    if ticks is not None:
        cax.set_yticks(ticks)
    if fmt:
        cax.yaxis.set_major_formatter(mticker.FormatStrFormatter(fmt))
    cax.tick_params(axis="y", labelsize=tick_fontsize, length=2.6, width=0.7, pad=2.0)
    if label:
        cax.set_ylabel(label, fontsize=label_fontsize, labelpad=3.5, color=C["ink"])
    for sp in cax.spines.values():
        sp.set_edgecolor("#334155")
        sp.set_linewidth(0.75)
    return cax


def save_and_verify(fig, pdf_path: Path, tag: str):
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path, format="pdf")
    plt.close(fig)
    doc = pymupdf.open(pdf_path)
    pg = doc[0]
    w_in, h_in = pg.rect.width / 72.0, pg.rect.height / 72.0
    imgs = sum(len(p.get_images()) for p in doc)
    pix = pg.get_pixmap(dpi=180)
    pix.save(PREVIEW_DIR / f"{tag}.png")
    doc.close()
    kb = pdf_path.stat().st_size / 1024.0
    print(f"[OK] {tag:10s} -> {pdf_path.name:10s} | {w_in:.2f}x{h_in:.2f} in | imgs={imgs} | {kb:.1f} KB")
    if imgs != 0:
        raise RuntimeError(f"RASTER VIOLATION in {pdf_path}: imgs={imgs}")


# ==============================================================================
# PAPER 05: 05_Bilinear_Application_Sub_ver (IEEEtai, 7.16 in)
# ==============================================================================
def build_05_fig1():
    """05 fig1.pdf: 7.16 x 3.85 in, 0 clipart icons.
    (a) Minimal Attribute-Swap Pair & Frozen Encoders (e_v, e_t)
    (b) Shared Hirota Bilinear Operator & Z_2 Even/Odd Split (h_+, h_-)
    (c) Real Measured Evaluation Contrast (CLASH / SugarCrepe / ARO / Winoground — exact Tables 5, 8, 9)
    """
    W, H = 7.16, 3.85
    fig = plt.figure(figsize=(W, H), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # Panel containers
    box(ax, 0.06, 0.08, 2.04, 3.68, fc=C["gray_bg"], ec=C["border"], lw=0.85, r=0.05, z=1)
    box(ax, 2.22, 0.08, 2.52, 3.68, fc=C["gray_bg"], ec=C["border"], lw=0.85, r=0.05, z=1)
    box(ax, 4.86, 0.08, 2.24, 3.68, fc=C["gray_bg"], ec=C["border"], lw=0.85, r=0.05, z=1)

    ax.text(1.08, 3.61, "(a) Minimal Swap & Frozen Encoders", ha="center", va="center",
            fontsize=8.3, fontweight="bold", color=C["ink"])
    ax.text(3.48, 3.61, r"(b) Shared Hirota Op. & $\mathbb{Z}_2$ Split", ha="center", va="center",
            fontsize=8.3, fontweight="bold", color=C["navy"])
    ax.text(5.98, 3.61, "(c) ViT-B/32 Evaluation Contrast", ha="center", va="center",
            fontsize=8.3, fontweight="bold", color=C["teal"])

    # --- Panel (a) ---
    box(ax, 0.16, 2.84, 1.84, 0.58, fc="white", ec=C["navy"], lw=0.85, r=0.04)
    ax.text(1.08, 3.27, r"Visual Context $I$ (COCO ID)", ha="center", va="center",
            fontsize=7.8, fontweight="bold", color=C["navy"])
    ax.text(1.08, 3.01, "Object: bench  |  Attr: wooden\nRelation: beside green tree",
            ha="center", va="center", fontsize=7.1, color=C["slate"])

    box(ax, 0.16, 2.16, 1.84, 0.50, fc=C["teal_lt"], ec=C["teal"], lw=0.85, r=0.04)
    ax.text(1.08, 2.52, r"Aligned Caption $T_0$ ($y=0$)", ha="center", va="center",
            fontsize=7.6, fontweight="bold", color=C["teal"])
    ax.text(1.08, 2.29, '"A [wooden] bench by a tree."', ha="center", va="center",
            fontsize=7.1, color=C["ink"])

    box(ax, 0.16, 1.54, 1.84, 0.50, fc=C["brick_lt"], ec=C["brick"], lw=0.85, r=0.04)
    ax.text(1.08, 1.90, r"Minimal Contradiction $T_1$ ($y=1$)", ha="center", va="center",
            fontsize=7.6, fontweight="bold", color=C["brick"])
    ax.text(1.08, 1.67, '"A [metal] bench by a tree."', ha="center", va="center",
            fontsize=7.1, color=C["ink"])

    arrow(ax, (1.08, 2.84), (1.08, 2.66), color=C["slate"], lw=0.9)
    ortho(ax, [(0.16, 3.13), (0.10, 3.13), (0.10, 1.79), (0.16, 1.79)], color=C["slate"], lw=0.85)

    box(ax, 0.16, 0.22, 1.84, 1.06, fc="white", ec=C["ink"], lw=0.9, r=0.04)
    ax.text(1.08, 1.12, "Fixed-Weight Encoders", ha="center", va="center",
            fontsize=7.9, fontweight="bold", color=C["ink"])
    ax.text(1.08, 0.87, r"$E_v(I)\to \mathbf{e}_v,\;\; E_t(T)\to \mathbf{e}_t$", ha="center", va="center",
            fontsize=7.8, color=C["navy"])
    ax.text(1.08, 0.62, r"ViT-B/32 ($d_0=512$)" + "\n" + r"SigLIP-B/16 ($d_0=768$)",
            ha="center", va="center", fontsize=7.1, color=C["slate"])
    box(ax, 0.26, 0.28, 1.64, 0.20, fc=C["amber_lt"], ec=C["amber"], lw=0.7, r=0.03)
    ax.text(1.08, 0.38, "Modality-specific; never swapped", ha="center", va="center",
            fontsize=6.8, fontweight="bold", color=C["amber"])

    arrow(ax, (1.08, 1.54), (1.08, 1.28), color=C["ink"], lw=0.95)

    # Connector (a) -> (b)
    ortho(ax, [(2.00, 0.86), (2.14, 0.86), (2.14, 3.04), (2.32, 3.04)], color=C["navy"], lw=1.05)

    # --- Panel (b) ---
    # Step 1: Projections
    box(ax, 2.32, 2.74, 2.32, 0.64, fc="white", ec=C["navy"], lw=0.85, r=0.04)
    ax.text(3.48, 3.24, "1. Modality Projections (Trainable)", ha="center", va="center",
            fontsize=7.7, fontweight="bold", color=C["navy"])
    ax.text(3.48, 2.98, r"$\mathbf{v}=\mathcal{N}(P_v \mathbf{e}_v),\;\; \mathbf{t}=\mathcal{N}(P_t \mathbf{e}_t)\in\mathbb{R}^{192}$",
            ha="center", va="center", fontsize=7.6, color=C["ink"])
    ax.text(3.48, 2.82, r"Exchange action: $\tau(\mathbf{v},\mathbf{t}) = (\mathbf{t},\mathbf{v})$",
            ha="center", va="center", fontsize=7.0, color=C["slate"])

    arrow(ax, (3.48, 2.74), (3.48, 2.54), color=C["ink"], lw=0.95)

    # Step 2: Shared Hirota Bilinear Layer
    box(ax, 2.32, 1.94, 2.32, 0.60, fc=C["navy_lt"], ec=C["navy"], lw=0.9, r=0.04)
    ax.text(3.48, 2.40, r"2. Shared Hirota Operator ($\alpha=0.25$)", ha="center", va="center",
            fontsize=7.7, fontweight="bold", color=C["navy"])
    ax.text(3.48, 2.18, r"$\mathbf{B}_{vt}=\mathcal{B}_{0.25}(\mathbf{v},\mathbf{t}),\;\; \mathbf{B}_{tv}=\mathcal{B}_{0.25}(\mathbf{t},\mathbf{v})$",
            ha="center", va="center", fontsize=7.5, color=C["ink"])
    ax.text(3.48, 2.02, r"Two ordered calls $\in \mathbb{R}^{192}$ (92,352 shared params)",
            ha="center", va="center", fontsize=6.9, color=C["slate"])

    # Split orthogonal arrows to Even & Odd
    ortho(ax, [(2.90, 1.94), (2.90, 1.74)], color=C["teal"], lw=0.95)
    ortho(ax, [(4.06, 1.94), (4.06, 1.74)], color=C["brick"], lw=0.95)

    # Step 3: Even / Odd Z_2 Split
    box(ax, 2.32, 1.12, 1.12, 0.62, fc=C["teal_lt"], ec=C["teal"], lw=0.85, r=0.04)
    ax.text(2.88, 1.60, r"Even $\mathbf{h}_+$", ha="center", va="center",
            fontsize=7.6, fontweight="bold", color=C["teal"])
    ax.text(2.88, 1.38, r"$\frac{1}{2}(\mathbf{B}_{vt}+\mathbf{B}_{tv})$", ha="center", va="center",
            fontsize=7.6, color=C["ink"])
    ax.text(2.88, 1.20, r"$\mathbb{Z}_2$-inv. (symm.)", ha="center", va="center",
            fontsize=6.7, color=C["slate"])

    box(ax, 3.52, 1.12, 1.12, 0.62, fc=C["brick_lt"], ec=C["brick"], lw=0.85, r=0.04)
    ax.text(4.08, 1.60, r"Odd $\mathbf{h}_-$", ha="center", va="center",
            fontsize=7.6, fontweight="bold", color=C["brick"])
    ax.text(4.08, 1.38, r"$\frac{1}{2}(\mathbf{B}_{vt}-\mathbf{B}_{tv})$", ha="center", va="center",
            fontsize=7.6, color=C["ink"])
    ax.text(4.08, 1.20, r"$\mathbf{h}_-\!\mapsto\!-\mathbf{h}_-$ (skew)", ha="center", va="center",
            fontsize=6.7, color=C["slate"])

    ortho(ax, [(2.88, 1.12), (2.88, 1.04), (3.48, 1.04), (3.48, 0.80)], color=C["ink"], lw=0.9)
    ax.plot([4.08, 4.08, 3.48], [1.12, 1.04, 1.04], color=C["ink"], lw=0.9, zorder=5, solid_capstyle="butt")
    ax.text(3.48, 0.94, "Prop. 1: Exact invertible map (0 loss pre-modulus)", ha="center", va="center",
            fontsize=6.6, fontweight="bold", color=C["teal"], zorder=6,
            bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor=C["teal"], lw=0.55))

    # Step 4: Heads & 128-GELU MLP
    box(ax, 2.32, 0.18, 2.32, 0.62, fc="white", ec=C["ink"], lw=0.9, r=0.04)
    ax.text(3.48, 0.66, "3. Compared Invariance & Branch Heads", ha="center", va="center",
            fontsize=7.5, fontweight="bold", color=C["ink"])
    ax.text(3.48, 0.45, "RAW / SIGNED-E/O  |  ABS-E/O ($|\\mathbf{h}_-|$)\nORBIT-AVG ($(g_+{+}g_-)/2$)  |  PLUS / ODD",
            ha="center", va="center", fontsize=6.8, color=C["slate"])
    ax.text(3.48, 0.25, r"$\to$ 128-GELU MLP $\to \hat{p}(y=1)$",
            ha="center", va="center", fontsize=7.2, fontweight="bold", color=C["navy"])

    # Connector (b) -> (c)
    arrow(ax, (4.64, 0.49), (4.86, 0.49), color=C["teal"], lw=1.05)

    # --- Panel (c): Exact Measured Bar Chart (Tables 5, 8, 9 on ViT-B/32) ---
    # CLASH Transfer (Table 5 AUROC): Cosine 0.7015, ABS-E/O 0.8192, MUTAN-r5 0.8242
    # SugarCrepe* Dev (Table 8 Pair Acc): Cosine 0.8121, ABS-E/O 0.6653, MUTAN 0.6864
    # ARO VG-Rel (Table 9 Pair Acc): Cosine 0.5011, ABS-E/O 0.5271, MUTAN-r5 0.5286
    # Winoground (Table 9 Pair Acc): Cosine 0.6238, ABS-E/O 0.5305, MUTAN-r5 0.5207
    ax_c = fig.add_axes([5.46 / W, 0.72 / H, 1.56 / W, 2.46 / H])
    ax_c.set_facecolor("white")

    cats = ["CLASH\n(AUROC)", "SugarCrepe*\n(Pair Acc.)", "ARO VG-Rel\n(Pair Acc.)", "Winoground\n(Pair Acc.)"]
    cos_v = [0.7015, 0.8121, 0.5011, 0.6238]
    abs_v = [0.8192, 0.6653, 0.5271, 0.5305]
    mut_v = [0.8242, 0.6864, 0.5286, 0.5207]

    y = np.arange(len(cats))
    h = 0.25
    ax_c.barh(y - h, cos_v, height=h, color=C["muted"], edgecolor=C["ink"], lw=0.45, label="Cosine ZS")
    ax_c.barh(y,     abs_v, height=h, color=C["teal"],  edgecolor=C["ink"], lw=0.45, label="ABS-E/O")
    ax_c.barh(y + h, mut_v, height=h, color=C["navy"],  edgecolor=C["ink"], lw=0.45, label="MUTAN-r5")

    for yi, cv, av, mv in zip(y, cos_v, abs_v, mut_v):
        ax_c.text(cv + 0.015, yi - h, f"{cv + 1e-9:.3f}", va="center", ha="left", fontsize=6.4, color=C["slate"])
        ax_c.text(av + 0.015, yi,     f"{av + 1e-9:.3f}", va="center", ha="left", fontsize=6.5, fontweight="bold", color=C["teal"])
        ax_c.text(mv + 0.015, yi + h, f"{mv + 1e-9:.3f}", va="center", ha="left", fontsize=6.4, color=C["navy"])

    ax_c.set_yticks(y)
    ax_c.set_yticklabels(cats, fontsize=6.9)
    ax_c.invert_yaxis()
    ax_c.set_xlim(0.0, 1.06)
    ax_c.set_xticks([0.0, 0.5, 1.0])
    ax_c.set_xticklabels(["0.0", "0.5", "1.0"], fontsize=7.0)
    ax_c.set_xlabel("Score (Tables V, VIII, IX)", fontsize=7.2, labelpad=2)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.grid(axis="x", linestyle=":", color=C["grid"], zorder=0)
    ax_c.set_axisbelow(True)
    ax_c.legend(loc="lower center", bbox_to_anchor=(0.45, 1.01), ncol=3, frameon=True,
                facecolor="white", edgecolor=C["border"], fontsize=6.2,
                handlelength=1.0, columnspacing=0.6, handletextpad=0.3)

    # Bottom diagnostic note inside Panel (c)
    ax.text(5.98, 0.25,
            "*Dev. split (non-pooled); Wino Grp: 0.075 vs 0.035\n"
            r"Odd probe: $\mathbf{h}_-$ 0.805 vs $|\mathbf{h}_-|$ 0.624",
            ha="center", va="center", fontsize=6.4, color=C["slate"])

    save_and_verify(fig, FLAT_ROOT / "05_Bilinear_Application_Sub_ver" / "fig1.pdf", "05_fig1")


def build_05_fig2():
    """05 fig2.pdf: 7.16 x 4.20 in, 0 clipart icons (replaces 8.18x5.43 & removes cylinder DB icon).
    (a) Z_2 Exchange Projectors (Proposition 1)
    (b) Quotient Sign Collapse (Propositions 3 & 4)
    (c) Leakage-Resistant CLASH Splits & External Evaluation Boundaries
    """
    W, H = 7.16, 4.20
    fig = plt.figure(figsize=(W, H), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # Top-left (a), Top-right (b), Bottom (c)
    box(ax, 0.06, 1.78, 3.46, 2.34, fc=C["gray_bg"], ec=C["border"], lw=0.85, r=0.05, z=1)
    box(ax, 3.64, 1.78, 3.46, 2.34, fc=C["gray_bg"], ec=C["border"], lw=0.85, r=0.05, z=1)
    box(ax, 0.06, 0.08, 7.04, 1.58, fc=C["gray_bg"], ec=C["border"], lw=0.85, r=0.05, z=1)

    ax.text(0.18, 3.96, r"(a) $\mathbb{Z}_2$ Exchange Projectors (Proposition 1)",
            ha="left", va="center", fontsize=8.8, fontweight="bold", color=C["ink"])
    ax.text(3.76, 3.96, r"(b) Quotient Sign Collapse (Propositions 3 & 4)",
            ha="left", va="center", fontsize=8.8, fontweight="bold", color=C["ink"])
    ax.text(0.18, 1.50, "(c) Leakage-Resistant COCO-ID-Disjoint Partitions & External Zero-Shot Boundaries",
            ha="left", va="center", fontsize=8.8, fontweight="bold", color=C["ink"])

    # --- Panel (a): Z_2 Projectors ---
    box(ax, 0.16, 2.54, 0.86, 1.18, fc="white", ec=C["navy"], lw=0.9, r=0.04)
    ax.text(0.59, 3.40, r"$\mathbf{x}=[\mathbf{B}_{vt};\mathbf{B}_{tv}]$", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color=C["navy"])
    ax.text(0.59, 3.06, "Ordered\nInteraction", ha="center", va="center", fontsize=7.6, color=C["ink"])
    ax.text(0.59, 2.72, r"($\mathbb{R}^{2u}$)", ha="center", va="center", fontsize=7.8, color=C["slate"])

    # Even projector box + 2x2 symmetric matrix motif (pure math grid, not clipart)
    box(ax, 1.24, 3.20, 1.10, 0.56, fc=C["teal_lt"], ec=C["teal"], lw=0.85, r=0.04)
    # 2x2 matrix blocks for Pi_+ = 1/2 [[I, I], [I, I]] (all +)
    for r_i, c_i in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        fc_m = C["teal"] if (r_i == c_i) else "#99D5C9"
        ax.add_patch(Rectangle((1.31 + c_i * 0.11, 3.38 + (1 - r_i) * 0.11), 0.10, 0.10,
                               facecolor=fc_m, edgecolor=C["teal"], lw=0.5, zorder=4))
    ax.text(1.92, 3.57, r"$\Pi_+\mathbf{x}\to\mathbf{h}_+$", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color=C["teal"])
    ax.text(1.92, 3.34, r"$S\mathbf{h}_+ = +\mathbf{h}_+$", ha="center", va="center",
            fontsize=7.6, color=C["ink"])

    # Odd projector box + 2x2 antisymmetric matrix motif
    box(ax, 1.24, 2.50, 1.10, 0.56, fc=C["brick_lt"], ec=C["brick"], lw=0.85, r=0.04)
    for r_i, c_i in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        fc_m = C["brick"] if (r_i == 0 and c_i == 0) else ("#F5B7B1" if (r_i == 1 and c_i == 1) else "white")
        ax.add_patch(Rectangle((1.31 + c_i * 0.11, 2.68 + (1 - r_i) * 0.11), 0.10, 0.10,
                               facecolor=fc_m, edgecolor=C["brick"], lw=0.5, zorder=4))
    ax.text(1.92, 2.87, r"$\Pi_-\mathbf{x}\to\mathbf{h}_-$", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color=C["brick"])
    ax.text(1.92, 2.64, r"$S\mathbf{h}_- = -\mathbf{h}_-$", ha="center", va="center",
            fontsize=7.6, color=C["ink"])

    # Exact Inverse box
    box(ax, 2.54, 2.54, 0.88, 1.18, fc=C["navy_lt"], ec=C["navy"], lw=0.9, r=0.04)
    ax.text(2.98, 3.52, "Exact Inverse", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color=C["navy"])
    ax.text(2.98, 3.24, r"$\mathbf{B}_{vt}=\mathbf{h}_++\mathbf{h}_-$", ha="center", va="center",
            fontsize=7.7, color=C["ink"])
    ax.text(2.98, 2.98, r"$\mathbf{B}_{tv}=\mathbf{h}_+-\mathbf{h}_-$", ha="center", va="center",
            fontsize=7.7, color=C["ink"])
    ax.text(2.98, 2.71, r"Symm./skew $A_k$", ha="center", va="center",
            fontsize=7.2, color=C["slate"])

    # Orthogonal connectors
    ortho(ax, [(1.02, 3.13), (1.13, 3.13), (1.13, 3.48), (1.24, 3.48)], color=C["teal"], lw=0.95)
    ortho(ax, [(1.13, 3.13), (1.13, 2.78), (1.24, 2.78)], color=C["brick"], lw=0.95)
    ortho(ax, [(2.34, 3.48), (2.44, 3.48), (2.44, 3.24), (2.54, 3.24)], color=C["teal"], lw=0.95)
    ortho(ax, [(2.34, 2.78), (2.44, 2.78), (2.44, 3.00), (2.54, 3.00)], color=C["brick"], lw=0.95)

    # Bottom summary box inside (a)
    box(ax, 0.16, 1.88, 3.26, 0.50, fc="white", ec=C["border"], lw=0.8, r=0.04)
    ax.text(1.79, 2.13,
            "Invertible reparameterization: zero information loss\n"
            r"between $(\mathbf{B}_{vt}, \mathbf{B}_{tv})$ and $(\mathbf{h}_+, \mathbf{h}_-)$ before $|\cdot|$ or $\psi$.",
            ha="center", va="center", fontsize=7.5, color=C["ink"])

    # --- Panel (b): Quotient Sign Collapse (Real 2D Coordinate Plane) ---
    ax_b = fig.add_axes([3.78 / W, 2.46 / H, 3.16 / W, 1.32 / H])
    ax_b.set_facecolor("white")
    ax_b.set_xlim(-1.65, 1.85)
    ax_b.set_ylim(-1.25, 1.32)
    ax_b.axhline(0, color=C["slate"], lw=0.85, zorder=1)
    ax_b.axvline(0, color=C["slate"], lw=0.85, zorder=1)
    ax_b.set_xticks([])
    ax_b.set_yticks([])
    for sp in ax_b.spines.values():
        sp.set_visible(False)

    ax_b.text(1.78, -0.14, r"$h_{-,1}$", ha="right", va="top", fontsize=8.0, color=C["ink"])
    ax_b.text(0.08, 1.24, r"$h_{-,2}$", ha="left", va="top", fontsize=8.0, color=C["ink"])

    a_pt, b_pt = 0.85, 0.68
    # Orbit 1: (a, b) and (-a, -b)
    ax_b.plot([-a_pt, a_pt], [-b_pt, b_pt], color=C["navy"], lw=0.9, ls=":", alpha=0.65, zorder=2)
    ax_b.scatter([a_pt, -a_pt], [b_pt, -b_pt], s=36, color=C["navy"], marker="o", zorder=5)
    # Orbit 2: (-a, b) and (a, -b)
    ax_b.plot([-a_pt, a_pt], [b_pt, -b_pt], color=C["brick"], lw=0.9, ls=":", alpha=0.65, zorder=2)
    ax_b.scatter([-a_pt, a_pt], [b_pt, -b_pt], s=34, color=C["brick"], marker="s", zorder=5)

    # Collapse target diamond at (|a|, |b|)
    ax_b.scatter([a_pt], [b_pt], s=115, facecolors="none", edgecolors=C["teal"], marker="D", lw=1.6, zorder=6)
    # Orthogonal collapse arrows from Orbit 2 to (|a|, |b|)
    arrow(ax_b, (-a_pt + 0.08, b_pt), (a_pt - 0.14, b_pt), color=C["brick"], lw=1.1, ls="--", z=4)
    arrow(ax_b, (a_pt, -b_pt + 0.08), (a_pt, b_pt - 0.14), color=C["brick"], lw=1.1, ls="--", z=4)

    ax_b.text(-a_pt, b_pt + 0.16, r"$(-a, b)$", ha="center", va="bottom", fontsize=7.6, color=C["brick"], fontweight="bold")
    ax_b.text(a_pt, -b_pt - 0.16, r"$(a, -b)$", ha="center", va="top", fontsize=7.6, color=C["brick"], fontweight="bold")
    ax_b.text(-a_pt, -b_pt - 0.16, r"$(-a, -b)$", ha="center", va="top", fontsize=7.6, color=C["navy"], fontweight="bold")
    ax_b.text(a_pt + 0.05, b_pt + 0.18, r"$(a,b)\mapsto(|a|,|b|)$", ha="center", va="bottom",
              fontsize=7.6, color=C["teal"], fontweight="bold")

    box(ax, 3.74, 1.88, 3.26, 0.50, fc="white", ec=C["border"], lw=0.8, r=0.04)
    ax.text(5.37, 2.13,
            r"Orbit 1 $\{(a,b),(-a,-b)\}$ & Orbit 2 $\{(-a,b),(a,-b)\}$" + "\n"
            r"merge under $|\cdot|$ ($2^{k-1}$ orbits, $k\geq 2$); ORBIT-AVG preserves both.",
            ha="center", va="center", fontsize=7.4, color=C["ink"])

    # --- Panel (c): Leakage-Resistant Proportional Split Bar + External Boundaries (0 cylinder clipart!) ---
    # Left block: CLASH 18,097 COCO IDs as true proportional stacked bar
    box(ax, 0.16, 0.18, 3.64, 1.16, fc="white", ec=C["navy"], lw=0.85, r=0.04)
    ax.text(0.28, 1.18, "CLASH Primary Corpus (18,097 COCO Image IDs; 36,194 Caption Rows)",
            ha="left", va="center", fontsize=7.7, fontweight="bold", color=C["navy"])

    bar_x, bar_y, bar_w, bar_h = 0.28, 0.52, 3.40, 0.48
    w_tr = bar_w * 0.70
    w_va = bar_w * 0.15
    w_co = bar_w * 0.15
    ax.add_patch(Rectangle((bar_x, bar_y), w_tr, bar_h, facecolor=C["teal_lt"], edgecolor=C["teal"], lw=0.9, zorder=4))
    ax.add_patch(Rectangle((bar_x + w_tr, bar_y), w_va, bar_h, facecolor=C["amber_lt"], edgecolor=C["amber"], lw=0.9, zorder=4))
    ax.add_patch(Rectangle((bar_x + w_tr + w_va, bar_y), w_co, bar_h, facecolor=C["navy_lt"], edgecolor=C["navy"], lw=0.9, zorder=4))

    ax.text(bar_x + w_tr / 2, bar_y + bar_h / 2, "Train (70%): 12,667 IDs\n(25,334 rows)",
            ha="center", va="center", fontsize=7.5, fontweight="bold", color=C["teal"], zorder=5)
    ax.text(bar_x + w_tr + w_va / 2, bar_y + bar_h / 2, "Val\n15%\n2,715",
            ha="center", va="center", fontsize=6.7, fontweight="bold", color=C["amber"], zorder=5)
    ax.text(bar_x + w_tr + w_va + w_co / 2, bar_y + bar_h / 2, "Conf.\n15%\n2,715",
            ha="center", va="center", fontsize=6.7, fontweight="bold", color=C["navy"], zorder=5)
    ax.text(1.98, 0.31, "Strict COCO-image-ID disjoint grouping prior to row expansion (zero ID overlap)",
            ha="center", va="center", fontsize=7.1, color=C["slate"])

    # Middle block: Excluded Diagnostic Pool
    box(ax, 3.92, 0.18, 1.12, 1.16, fc=C["brick_lt"], ec=C["brick"], lw=0.85, ls="--", r=0.04)
    ax.text(4.48, 1.12, "Excluded Pool", ha="center", va="center", fontsize=7.7, fontweight="bold", color=C["brick"])
    ax.text(4.48, 0.78, "1,289 IDs", ha="center", va="center", fontsize=9.0, fontweight="bold", color=C["brick"])
    ax.text(4.48, 0.42, "Prior diagnostic\nIDs barred from\nall 3 partitions", ha="center", va="center",
            fontsize=6.8, color=C["ink"])

    # Right block: External Zero-Shot Benchmarks
    box(ax, 5.16, 0.18, 1.84, 1.16, fc="white", ec=C["teal"], lw=0.85, r=0.04)
    ax.text(6.08, 1.18, "External Zero-Shot Sets", ha="center", va="center",
            fontsize=7.7, fontweight="bold", color=C["teal"])
    ext_rows = [
        (0.91, "SugarCrepe (Dev.)", "7,511 pairs", C["navy_lt"], C["navy"]),
        (0.62, "ARO VG-Rel / VG-Att", "23.9k / 28.7k", C["teal_lt"], C["teal"]),
        (0.33, "Winoground", "400 quads", C["amber_lt"], C["amber"]),
    ]
    for ry, nm, cnt, bg, ec in ext_rows:
        box(ax, 5.24, ry - 0.11, 1.68, 0.23, fc=bg, ec=ec, lw=0.7, r=0.03)
        ax.text(5.30, ry, nm, ha="left", va="center", fontsize=6.9, fontweight="bold", color=ec)
        ax.text(6.86, ry, cnt, ha="right", va="center", fontsize=6.8, color=C["ink"])

    save_and_verify(fig, FLAT_ROOT / "05_Bilinear_Application_Sub_ver" / "fig2.pdf", "05_fig2")


# ==============================================================================
# PAPER 12: 12_P06_Bath-Robust_Non-Markovian_Quantum_Control (sn-jnl, 5.20 in)
# ==============================================================================
def build_12_fig1():
    """12 fig1.pdf: 5.20 x 4.35 in, 0 clipart icons (replaces cluttered 5.21x6.27 3-layer icon fig).
    (a) Non-Markovian Drude-Lorentz bath correlation decay & Theta_16 uncertainty envelope
    (b) Clean 3-step CPTP-ME Hypernetwork process
    (c) Depth-6 HEOM verification contrast (1Q X-gate fidelity & 0% unphysical violations vs GRU/Markov)
    """
    W, H = 5.20, 4.35
    fig = plt.figure(figsize=(W, H), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # Row 1: Panel (a) Left + Panel (b) Right; Row 2: Panel (c) Bottom full width
    box(ax, 0.05, 2.08, 2.38, 2.21, fc=C["gray_bg"], ec=C["border"], lw=0.8, r=0.05, z=1)
    box(ax, 2.55, 2.08, 2.60, 2.21, fc=C["gray_bg"], ec=C["border"], lw=0.8, r=0.05, z=1)
    box(ax, 0.05, 0.06, 5.10, 1.90, fc=C["gray_bg"], ec=C["border"], lw=0.8, r=0.05, z=1)

    ax.text(0.14, 4.16, r"(a) Bath Correlation & Uncertainty $\Theta_{16}$",
            ha="left", va="center", fontsize=8.0, fontweight="bold", color=C["ink"])
    ax.text(2.64, 4.16, "(b) CPTP-ME Surrogate & Robust Control",
            ha="left", va="center", fontsize=8.0, fontweight="bold", color=C["navy"])
    ax.text(0.14, 1.83, "(c) Independent Depth-6 HEOM Verification (Bath Set A, Tables 4 & 5)",
            ha="left", va="center", fontsize=8.0, fontweight="bold", color=C["teal"])

    # --- Panel (a): Real Drude-Lorentz correlation decay from Eqs. (2)-(4) ---
    # Re C_theta(tau) with N_K=3 Matsubara poles at beta=0.5:
    # c_0 = lambda * gamma * cot(beta*gamma/2), nu_0 = gamma
    # c_j = (4 * lambda * gamma / beta) * nu_j / (nu_j^2 - gamma^2), nu_j = 2*pi*j/beta
    def dl_corr_real(tau, lam, gam, beta=0.5, nk=3):
        c0 = lam * gam / np.tan(0.5 * beta * gam)
        val = c0 * np.exp(-gam * tau)
        for j in range(1, nk + 1):
            nu_j = 2.0 * np.pi * j / beta
            cj = (4.0 * lam * gam / beta) * (nu_j / (nu_j**2 - gam**2))
            val = val + cj * np.exp(-nu_j * tau)
        return val

    tau = np.linspace(0.0, 2.5, 200)
    c_slow = dl_corr_real(tau, 0.05, 1.0)
    c_nom  = dl_corr_real(tau, 0.03, 2.5)
    c_fast = dl_corr_real(tau, 0.01, 4.0)
    # Normalize each by its tau=0 value to compare memory persistence across segment width delta=0.5
    n_slow = c_slow / c_slow[0]
    n_nom  = c_nom / c_nom[0]
    n_fast = c_fast / c_fast[0]

    ax_a = fig.add_axes([0.50 / W, 2.66 / H, 1.84 / W, 1.32 / H])
    ax_a.set_facecolor("white")
    ax_a.fill_between(tau, n_fast, n_slow, color=C["navy"], alpha=0.12, label=r"$\Theta_{16}$ box")
    ax_a.plot(tau, n_slow, color=C["brick"], lw=1.25, label=r"Slow ($\gamma{=}1$)")
    ax_a.plot(tau, n_nom,  color=C["navy"],  lw=1.15, ls="--", label=r"Nom. ($\gamma{=}2.5$)")
    ax_a.plot(tau, n_fast, color=C["teal"],  lw=1.15, ls=":", label=r"Fast ($\gamma{=}4$)")
    ax_a.axvline(0.5, color=C["amber"], lw=1.0, ls="-.")
    ax_a.text(0.54, 0.87, r"$\delta=0.5$" + "\n(1 seg.)", ha="left", va="top",
              fontsize=6.4, fontweight="bold", color=C["amber"])
    ax_a.set_xlim(0.0, 2.5)
    ax_a.set_ylim(0.0, 1.05)
    ax_a.set_xlabel(r"Lag time $\tau$ (gate $T=4$)", fontsize=7.1, labelpad=1.2)
    ax_a.set_ylabel(r"$\mathrm{Re}\,C_\theta(\tau)/C_\theta(0)$", fontsize=7.1, labelpad=1.5)
    ax_a.tick_params(labelsize=6.7)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.grid(True, linestyle=":", color=C["grid"])
    ax_a.legend(loc="upper right", fontsize=6.0, frameon=True, facecolor="white",
                edgecolor=C["border"], handlelength=1.25, borderpad=0.25, labelspacing=0.22)

    ax.text(1.24, 2.18,
            r"$J_\theta(\omega)=\frac{2\lambda\gamma\omega}{\omega^2+\gamma^2},\;\Theta=[0.01,0.05]\!\times\![1,4]$",
            ha="center", va="center", fontsize=6.5, color=C["slate"])

    # Connector (a) -> (b)
    arrow(ax, (2.43, 3.30), (2.63, 3.30), color=C["ink"], lw=1.0)

    # --- Panel (b): Clean 3-Step CPTP-ME Process ---
    box(ax, 2.63, 3.44, 2.44, 0.58, fc=C["navy_lt"], ec=C["navy"], lw=0.85, r=0.04)
    ax.text(3.85, 3.89, "1. Segment Hypernetwork & QR Kraus Maps", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color=C["navy"])
    ax.text(3.85, 3.63, r"$\mathbf{x}_s=(\theta,\mathbf{u}_s/u_{\max}) \to V_{s,k}^\dagger V_{s,k}=I_D$" + "\n"
            + r"$\sum_a K_{s,k,a}^\dagger K_{s,k,a}=I_D,\;\tau_\theta=A_\theta A_\theta^\dagger/\mathrm{Tr}(\cdot)$",
            ha="center", va="center", fontsize=6.6, color=C["ink"])

    arrow(ax, (3.85, 3.44), (3.85, 3.30), color=C["ink"], lw=0.95)

    box(ax, 2.63, 2.74, 2.44, 0.56, fc=C["teal_lt"], ec=C["teal"], lw=0.9, r=0.04)
    ax.text(3.85, 3.17, "2. Exact CPTP Memory-Lag Mixture", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color=C["teal"])
    ax.text(3.85, 2.92, r"$\Sigma_{t+1}=\sum_{k\in\mathcal{I}_t}\widetilde{w}_{t,k}\Phi_{s,k}(\Sigma_{t-k}),\;\widehat{\rho}_S=\mathrm{Tr}_M\Sigma_{t+1}$" + "\n"
            + r"Prop. 1 & Cor. 1: exact CPTP, $0 \leq \widehat{F} \leq 1$",
            ha="center", va="center", fontsize=6.5, color=C["ink"])

    arrow(ax, (3.85, 2.74), (3.85, 2.60), color=C["ink"], lw=0.95)

    box(ax, 2.63, 2.14, 2.44, 0.46, fc=C["amber_lt"], ec=C["amber"], lw=0.85, r=0.04)
    ax.text(3.85, 2.47, r"3. Worst-Case $\mathrm{CVaR}_{0.25}$ Control Opt.", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color=C["amber"])
    ax.text(3.85, 2.26, r"Worst-4 on $\Theta_{16}$; zero-shot 12 1Q + 2Q (CZ/CNOT)",
            ha="center", va="center", fontsize=6.5, color=C["ink"])

    # Connector (b) -> (c)
    arrow(ax, (3.85, 2.14), (3.85, 1.96), color=C["teal"], lw=1.05)

    # --- Panel (c): Two Side-by-Side Empirical Verification Charts ---
    # Left chart: 1Q X-Gate Depth-6 HEOM Mean Fidelity (Bath Set A, Table 4)
    ax_c1 = fig.add_axes([0.96 / W, 0.60 / H, 1.72 / W, 1.08 / H])
    ax_c1.set_facecolor("white")
    m_names = ["HEOM-GRAPE", "CPTP-ME-rob", "CPTP-ME-nom", "GRU-rob", "Markov-rob", "Closed"]
    f_vals  = [0.9223, 0.9217, 0.9169, 0.8799, 0.8608, 0.8338]
    m_cols  = [C["navy"], C["teal"], "#5FA89A", C["brick"], C["amber"], C["muted"]]
    ym = np.arange(len(m_names))
    ax_c1.barh(ym, f_vals, height=0.62, color=m_cols, edgecolor=C["ink"], lw=0.45)
    ax_c1.set_yticks(ym)
    ax_c1.set_yticklabels(m_names, fontsize=6.5)
    ax_c1.invert_yaxis()
    ax_c1.set_xlim(0.78, 0.972)
    ax_c1.set_xticks([0.80, 0.86, 0.92])
    ax_c1.set_xticklabels(["0.80", "0.86", "0.92"], fontsize=6.6)
    ax_c1.set_xlabel(r"$X$-Gate HEOM Mean $F$ (Set A)", fontsize=6.8, labelpad=1.5)
    ax_c1.spines["top"].set_visible(False)
    ax_c1.spines["right"].set_visible(False)
    ax_c1.grid(axis="x", linestyle=":", color=C["grid"])
    ax_c1.set_axisbelow(True)
    for yi, fv, col in zip(ym, f_vals, m_cols):
        ax_c1.text(fv + 0.0025, yi, f"{fv:.4f}", va="center", ha="left", fontsize=6.1,
                   fontweight="bold" if yi in (0, 1) else "normal", color=C["ink"])

    # Right chart: Unphysical Surrogate Hallucinations (F_hat > 1%) & Gap |G| (Table 5B + Sec 4)
    ax_c2 = fig.add_axes([3.46 / W, 0.60 / H, 1.56 / W, 1.08 / H])
    ax_c2.set_facecolor("white")
    v_labels = ["CPTP-ME\n(1Q 12-Gate)", "CPTP-ME\n(2Q CZ/CNOT)", "GRU-rob\n(1Q X-Gate)", "GRU-rob\n(1Q Max Gate)"]
    v_rates  = [0.0, 0.0, 26.7, 46.7]  # 0/900, 0/60, 20/75=26.7%, 46.7% on R_y(pi/3)
    v_cols   = [C["teal"], C["teal"], C["brick"], C["brick"]]
    yv = np.arange(len(v_labels))
    ax_c2.barh(yv, v_rates, height=0.58, color=v_cols, edgecolor=C["ink"], lw=0.45)
    ax_c2.set_yticks(yv)
    ax_c2.set_yticklabels(v_labels, fontsize=6.3)
    ax_c2.invert_yaxis()
    ax_c2.set_xlim(0, 68)
    ax_c2.set_xticks([0, 25, 50])
    ax_c2.set_xticklabels(["0%", "25%", "50%"], fontsize=6.6)
    ax_c2.set_xlabel(r"Unphysical $\widehat{F}>1$ Rate (%)", fontsize=6.8, labelpad=1.5)
    ax_c2.spines["top"].set_visible(False)
    ax_c2.spines["right"].set_visible(False)
    ax_c2.grid(axis="x", linestyle=":", color=C["grid"])
    ax_c2.set_axisbelow(True)
    v_notes = ["0.0% (0/900)", "0.0% (0/60)", "26.7% (20/75)", "46.7% peak"]
    for yi, vr, txt, col in zip(yv, v_rates, v_notes, v_cols):
        ax_c2.text(vr + 1.5, yi, txt, va="center", ha="left", fontsize=6.1, fontweight="bold", color=col)

    ax.text(2.60, 0.16,
            r"Speedup vs. HEOM-GRAPE: $4.94\times$ CPU (12 1Q) · $2.04\times$ GPU (2Q CZ 0.858, CNOT 0.856) · $|G|$: 0.011 vs. 0.094",
            ha="center", va="center", fontsize=6.0, fontweight="bold", color=C["slate"])

    save_and_verify(fig, FLAT_ROOT / "12_P06_Bath-Robust_Non-Markovian_Quantum_Control" / "fig1.pdf", "12_fig1")


def build_12_fig5():
    """12 fig5.pdf: 5.20 x 5.00 in, 100% pure vector (imgs = 0! Replaces 3 raster colorbars).
    Loads exact CSV from 08_J28_Bath_Robust/figures_studio/fig5/plot_data.csv (fail-closed).
    """
    data_csv = Q1_ROOT / "08_J28_Bath_Robust" / "figures_studio" / "fig5" / "plot_data.csv"
    if not data_csv.exists():
        raise FileNotFoundError(f"Missing required CSV: {data_csv}")
    df = pd.read_csv(data_csv)
    req_cols = ["gate", "lam", "gam", "CPTP-ME-robust", "gain_vs_nominal", "gain_vs_gru"]
    for col in req_cols:
        if col not in df.columns or df[col].isna().any():
            raise ValueError(f"Missing or NaN column '{col}' in {data_csv}")
    df_x = df[df["gate"] == "X"].copy()
    df_t = df[df["gate"] == "T"].copy()
    if len(df_x) != 25 or len(df_t) != 25:
        raise ValueError(f"Expected 25 points per gate, got X={len(df_x)}, T={len(df_t)}")

    grid_lam, grid_gam = np.meshgrid(np.linspace(0.01, 0.05, 4), np.linspace(1.0, 4.0, 4))

    W, H = 5.20, 4.98
    fig = plt.figure(figsize=(W, H), facecolor="white")

    # Explicit axes rects for zero collision and exact pure-vector colorbars
    # Panel geometry in normalized coordinates (ample right margin for colorbar ticks + label!)
    pw, ph = 0.278, 0.335
    cw, cpad = 0.020, 0.012
    x1, x2 = 0.096, 0.560
    y_top, y_bot = 0.545, 0.105

    specs = [
        ([x1, y_top, pw, ph], [x1 + pw + cpad, y_top, cw, ph], df_x, "CPTP-ME-robust", "viridis",
         (0.86, 0.965), [0.86, 0.88, 0.90, 0.92, 0.94, 0.96], "%.2f",
         r"(a) $X$-Gate $F(\lambda,\gamma)$", r"HEOM $F$"),
        ([x2, y_top, pw, ph], [x2 + pw + cpad, y_top, cw, ph], df_x, "gain_vs_nominal", "cividis",
         (0.001, 0.010), [0.002, 0.004, 0.006, 0.008, 0.010], "%.3f",
         r"(b) $X$ Robust Gain", r"$F_{\mathrm{rob}}-F_{\mathrm{nom}}$"),
        ([x1, y_bot, pw, ph], [x1 + pw + cpad, y_bot, cw, ph], df_t, "gain_vs_gru", "plasma",
         (0.01, 0.105), [0.02, 0.04, 0.06, 0.08, 0.10], "%.2f",
         r"(c) $T$ Gain vs. GRU", r"$F_{\mathrm{CPTP}}-F_{\mathrm{GRU}}$"),
    ]

    for ax_rect, cb_rect, sub, col_name, cmap_name, (vmin, vmax), cb_ticks, cb_fmt, title, cbar_lbl in specs:
        ax = fig.add_axes(ax_rect)
        ax.set_facecolor("white")
        ax.scatter(grid_lam.ravel(), grid_gam.ravel(), marker="+", s=34, color="#8C96A0", lw=0.85, zorder=1)
        ax.scatter(sub["lam"].values, sub["gam"].values, c=sub[col_name].values, cmap=cmap_name,
                   vmin=vmin, vmax=vmax, s=56, edgecolor=C["ink"], lw=0.6, zorder=3)

        if col_name == "CPTP-ME-robust":
            idx_min = sub[col_name].idxmin()
            px, py = float(sub.loc[idx_min, "lam"]), float(sub.loc[idx_min, "gam"])
            val_min = float(sub.loc[idx_min, col_name])
            ax.scatter([px], [py], s=110, facecolors="none", edgecolor=C["brick"], lw=1.5, zorder=4)
            ax.annotate(
                f"Min: {val_min:.3f}",
                xy=(px, py), xytext=(0.032, 4.58),
                ha="right", va="center", fontsize=7.8, fontweight="bold", color=C["brick"],
                bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=C["brick"], lw=0.75),
                arrowprops=dict(arrowstyle="-|>", color=C["brick"], lw=1.05, shrinkA=2, shrinkB=7),
                zorder=5,
            )
            ax.set_ylim(0.25, 5.05)
        else:
            idx_max = sub[col_name].idxmax()
            px, py = float(sub.loc[idx_max, "lam"]), float(sub.loc[idx_max, "gam"])
            val_max = float(sub.loc[idx_max, col_name])
            lbl_txt = f"Max: $+{val_max:.4f}$" if col_name == "gain_vs_nominal" else f"Max: $+{val_max:.3f}$"
            ax.scatter([px], [py], s=110, facecolors="none", edgecolor=C["navy"], lw=1.5, zorder=4)
            ax.annotate(
                lbl_txt,
                xy=(px, py), xytext=(0.035, 0.44),
                ha="right", va="center", fontsize=7.6, fontweight="bold", color=C["navy"],
                bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=C["navy"], lw=0.75),
                arrowprops=dict(arrowstyle="-|>", color=C["navy"], lw=1.05, shrinkA=2, shrinkB=7,
                                connectionstyle="arc3,rad=0.28"),
                zorder=5,
            )
            ax.set_ylim(0.05, 4.75)

        ax.set_xlim(0.007, 0.053)
        ax.set_xticks([0.02, 0.04])
        ax.set_yticks([1.0, 2.0, 3.0, 4.0])
        ax.set_xlabel(r"Coupling $\lambda$", fontsize=8.4, labelpad=2.5)
        ax.set_ylabel(r"Cutoff frequency $\gamma$", fontsize=8.4, labelpad=2.5)
        ax.set_title(title, loc="left", fontsize=8.8, fontweight="bold", pad=4.5, color=C["ink"])
        ax.tick_params(labelsize=7.7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, linestyle=":", color=C["grid"], zorder=0)
        ax.set_axisbelow(True)

        draw_vector_colorbar(fig, cb_rect, cmap_name, vmin, vmax, label=cbar_lbl,
                             ticks=cb_ticks, fmt=cb_fmt, tick_fontsize=7.3, label_fontsize=8.0, n_bins=128)

    # Bottom-right summary card
    ax_note = fig.add_axes([x2, y_bot, pw + 0.08, ph])
    ax_note.set_xlim(0, 1)
    ax_note.set_ylim(0, 1)
    ax_note.axis("off")
    box(ax_note, 0.06, 0.22, 0.88, 0.56, fc=C["gray_bg"], ec=C["border"], lw=0.85, r=0.06)
    ax_note.text(
        0.50, 0.50,
        "25 held-out Drude–Lorentz\n"
        r"baths in $[0.01, 0.05] \times [1, 4]$" + "\n\n"
        r"Crosses ($+$): 16-pt $\Theta_{16}$" + "\n"
        r"Worst-4 $\mathrm{CVaR}_{0.25}$ opt.",
        ha="center", va="center", fontsize=8.3, color=C["slate"],
    )

    # Top shared legend
    leg_handles = [
        Line2D([0], [0], marker="+", linestyle="None", color="#8C96A0", markersize=6.8, lw=1.0,
               label=r"$\Theta_{16}$ training grid"),
        Line2D([0], [0], marker="o", linestyle="None", color=C["ink"], markerfacecolor="#94A3B8",
               markersize=6.2, label="25 held-out baths (colormapped)"),
    ]
    fig.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.50, 0.985),
               ncol=2, frameon=True, facecolor="white", edgecolor=C["border"], fontsize=8.0)

    save_and_verify(fig, FLAT_ROOT / "12_P06_Bath-Robust_Non-Markovian_Quantum_Control" / "fig5.pdf", "12_fig5")


# ==============================================================================
# PAPER 20: 20_Quantile-Polytope_Verification_Two-User_RSMA (IEEEtran[conf], 7.16 in)
# ==============================================================================
def build_20_fig1():
    """20 fig1.pdf: 7.16 x 3.55 in, 0 clipart icons (replaces 9.23x6.49 icon diagram).
    (a) Offline Lower-Tail Calibration & Quantile Polytope P(kappa) Geometry (exact UMi equations)
    (b) Runtime 3-Step Exact Verification Loop (Warm Start / PPO -> Exact Verifier -> Accept / 21-pt Fallback)
    (c) Sionna UMi Outcomes (Table 6, 5-seed GPU ablation: 100% P(k) breach vs 0% breach & 0.0% outage)
    """
    W, H = 7.16, 3.55
    fig = plt.figure(figsize=(W, H), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    box(ax, 0.06, 0.08, 2.26, 3.39, fc=C["gray_bg"], ec=C["border"], lw=0.85, r=0.05, z=1)
    box(ax, 2.44, 0.08, 2.38, 3.39, fc=C["gray_bg"], ec=C["border"], lw=0.85, r=0.05, z=1)
    box(ax, 4.94, 0.08, 2.16, 3.39, fc=C["gray_bg"], ec=C["border"], lw=0.85, r=0.05, z=1)

    ax.text(1.19, 3.33, r"(a) Offline Calibration & Polytope $\mathcal{P}(\kappa)$",
            ha="center", va="center", fontsize=8.1, fontweight="bold", color=C["ink"])
    ax.text(3.63, 3.33, "(b) Runtime 3-Step Verification Gate",
            ha="center", va="center", fontsize=8.1, fontweight="bold", color=C["navy"])
    ax.text(6.02, 3.33, "(c) Sionna UMi Outcomes (16 Ep.)",
            ha="center", va="center", fontsize=8.1, fontweight="bold", color=C["teal"])

    # --- Panel (a) Top: Lower-Tail Calibration Density Curve ---
    ax_a1 = fig.add_axes([0.44 / W, 2.28 / H, 1.76 / W, 0.86 / H])
    ax_a1.set_facecolor("white")
    gx = np.linspace(0.60, 1.45, 220)
    mu_g, sig_g = 1.05, 0.095
    pdf_g = np.exp(-0.5 * ((gx - mu_g) / sig_g) ** 2)
    q10 = 0.9866  # UMi q_hat_0.10 so kappa = q10 - 0.08 = 0.9066
    kap = 0.9066
    ax_a1.plot(gx, pdf_g, color=C["navy"], lw=1.15)
    ax_a1.fill_between(gx, 0, pdf_g, where=(gx <= q10), color=C["navy"], alpha=0.18)
    ax_a1.axvline(q10, color=C["navy"], lw=0.9, ls="--")
    ax_a1.axvline(kap, color=C["teal"], lw=1.2)
    ax_a1.text(q10 + 0.025, 1.21, r"$\widehat{q}_{0.10}$", ha="left", va="top", fontsize=6.9, color=C["navy"], fontweight="bold")
    ax_a1.text(kap - 0.02, 1.21, r"$\kappa_i$", ha="right", va="top", fontsize=7.2, color=C["teal"], fontweight="bold")
    ax_a1.annotate("", xy=(kap, 0.38), xytext=(q10, 0.38),
                   arrowprops=dict(arrowstyle="<->", color=C["teal"], lw=0.8))
    ax_a1.text(kap - 0.02, 0.42, r"$-0.08$", ha="right", va="center", fontsize=6.1, fontweight="bold", color=C["teal"])
    ax_a1.set_xlim(0.62, 1.42)
    ax_a1.set_ylim(0, 1.28)
    ax_a1.set_yticks([])
    ax_a1.set_xticks([0.8, 1.0, 1.2])
    ax_a1.tick_params(labelsize=6.4)
    ax_a1.set_xlabel(r"Historical gains $\{g_i^{(j)}\}$ (future unseen)", fontsize=6.5, labelpad=1.0)
    ax_a1.spines["top"].set_visible(False)
    ax_a1.spines["right"].set_visible(False)

    # --- Panel (a) Bottom: Exact UMi Polytope P(kappa) Slice at p_c = p_c_min ---
    # Exact Eqs. (181)-(188) for UMi: kappa=(0.9066,0.9066), tau_c=0.12, tau_i=0.16, xi_i=0.10, P=1.0
    k_umi = 0.9066
    pc_min = 0.12 / k_umi                        # 0.13236
    p1_min = (0.16 + 0.10 * pc_min) / k_umi      # 0.19108
    p2_min = p1_min
    rem    = 1.0 - pc_min                        # 0.86764
    p_hi   = rem - p1_min                        # 0.67656
    ws_p   = 0.5 * rem                           # 0.43382

    ax_a2 = fig.add_axes([0.46 / W, 0.64 / H, 1.72 / W, 1.14 / H])
    ax_a2.set_facecolor("white")
    tri = Polygon([[p1_min, p2_min], [p_hi, p2_min], [p1_min, p_hi]],
                  closed=True, facecolor=C["teal_lt"], edgecolor=C["teal"], lw=1.15, zorder=2)
    ax_a2.add_patch(tri)
    px_line = np.linspace(0.0, rem, 50)
    ax_a2.plot(px_line, rem - px_line, color=C["slate"], lw=0.85, ls="--", zorder=1)
    ax_a2.scatter([ws_p], [ws_p], s=30, color=C["teal"], edgecolor=C["ink"], lw=0.6, zorder=5)
    ax_a2.text(ws_p - 0.03, ws_p - 0.04, r"Warm $\widetilde{p}$", ha="right", va="top",
               fontsize=6.3, fontweight="bold", color=C["teal"])
    ax_a2.scatter([p_hi], [p2_min], s=28, color=C["amber"], edgecolor=C["ink"], lw=0.6, zorder=5)
    ax_a2.text(p_hi + 0.01, p2_min + 0.04, "Vertex", ha="left", va="bottom", fontsize=6.0, color=C["amber"])
    ax_a2.scatter([0.50], [0.50], s=28, color=C["brick"], marker="^", zorder=5)
    ax_a2.text(0.52, 0.52, "Safe-PPO\n" + r"($p_c\!\to\!0$)", ha="left", va="bottom",
               fontsize=5.9, fontweight="bold", color=C["brick"])
    ax_a2.scatter([0.78], [0.78], s=26, color=C["brick"], marker="x", lw=1.2, zorder=5)
    ax_a2.text(0.75, 0.80, "Raw PPO", ha="right", va="bottom", fontsize=5.9, color=C["brick"])

    ax_a2.text(0.22, 0.24, r"$\mathcal{P}(\kappa)$", fontsize=7.3, fontweight="bold", color=C["teal"])
    ax_a2.set_xlim(0.0, 0.94)
    ax_a2.set_ylim(0.0, 0.94)
    ax_a2.set_xticks([0.0, 0.4, 0.8])
    ax_a2.set_yticks([0.0, 0.4, 0.8])
    ax_a2.tick_params(labelsize=6.4)
    ax_a2.set_xlabel(r"Private power $p_1$ ($p_c=\underline{p}_c$)", fontsize=6.5, labelpad=1.0)
    ax_a2.set_ylabel(r"Private power $p_2$", fontsize=6.5, labelpad=1.0)
    ax_a2.spines["top"].set_visible(False)
    ax_a2.spines["right"].set_visible(False)

    ax.text(1.19, 0.17, r"UMi: $\kappa=(0.907,0.907),\; A(\kappa)p \leq b(\kappa)$",
            ha="center", va="center", fontsize=6.3, color=C["slate"])

    # Connector (a) -> (b)
    ortho(ax, [(2.32, 1.98), (2.54, 1.98)], color=C["navy"], lw=1.0)

    # --- Panel (b): Runtime 3-Step Verification Loop ---
    # Step 1: Proposal
    box(ax, 2.54, 2.52, 2.18, 0.62, fc="white", ec=C["navy"], lw=0.85, r=0.04)
    ax.text(3.63, 3.01, "1. Action Proposal (Per Slot t)", ha="center", va="center",
            fontsize=7.5, fontweight="bold", color=C["navy"])
    ax.text(3.63, 2.75, r"Warm Start $\widetilde{p}(Q_t,\kappa)$: balanced $p_1,p_2$" + "\n"
            + r"or PPO / Safe-PPO (observes $Q_t,g_t,t/T$)",
            ha="center", va="center", fontsize=6.6, color=C["ink"])

    arrow(ax, (3.63, 2.52), (3.63, 2.34), color=C["ink"], lw=0.95)

    # Step 2: Exact Affine Polytope Verifier
    box(ax, 2.54, 1.66, 2.18, 0.68, fc=C["amber_lt"], ec=C["amber"], lw=0.95, r=0.04)
    ax.text(3.63, 2.20, "2. Exact Affine Polytope Verifier", ha="center", va="center",
            fontsize=7.6, fontweight="bold", color=C["amber"])
    ax.text(3.63, 1.96, r"$\min_j p_j \geq -10^{-9},\;\; \varepsilon_{\max}(p)\leq 10^{-9}$",
            ha="center", va="center", fontsize=7.5, color=C["ink"])
    ax.text(3.63, 1.76, "4-row residual check; independent of weights",
            ha="center", va="center", fontsize=6.5, color=C["slate"])

    # Branching arrows from Step 2 to Step 3a / Step 3b
    ortho(ax, [(3.06, 1.66), (3.06, 1.40)], color=C["teal"], lw=1.0)
    ax.text(3.01, 1.53, "Valid", ha="right", va="center", fontsize=6.7, fontweight="bold", color=C["teal"])
    ortho(ax, [(4.20, 1.66), (4.20, 1.40)], color=C["brick"], lw=1.0)
    ax.text(4.25, 1.53, "Reject", ha="left", va="center", fontsize=6.7, fontweight="bold", color=C["brick"])

    # Step 3a: Accept
    box(ax, 2.54, 0.68, 1.05, 0.72, fc=C["teal_lt"], ec=C["teal"], lw=0.9, r=0.04)
    ax.text(3.065, 1.25, "3a. Accept", ha="center", va="center", fontsize=7.3, fontweight="bold", color=C["teal"])
    ax.text(3.065, 1.02, "(1 Call / Slot)", ha="center", va="center", fontsize=6.7, fontweight="bold", color=C["ink"])
    ax.text(3.065, 0.81, "100% Warm\nStart passes", ha="center", va="center", fontsize=6.4, color=C["slate"])

    # Step 3b: 21-Point Fallback
    box(ax, 3.67, 0.68, 1.05, 0.72, fc=C["brick_lt"], ec=C["brick"], lw=0.9, r=0.04)
    ax.text(4.195, 1.25, "3b. Fallback", ha="center", va="center", fontsize=7.3, fontweight="bold", color=C["brick"])
    ax.text(4.195, 1.02, "(22 Calls Total)", ha="center", va="center", fontsize=6.7, fontweight="bold", color=C["ink"])
    ax.text(4.195, 0.81, "21-pt LP in\n" + r"$\mathcal{P}(\kappa)$ (100% PPO)", ha="center", va="center", fontsize=6.3, color=C["slate"])

    # Bottom Physical Plant strip
    box(ax, 2.54, 0.16, 2.18, 0.42, fc="white", ec=C["slate"], lw=0.75, r=0.04)
    ax.text(3.63, 0.44, r"Realized Plant: $Q_i(t{+}1)=[Q_i(t){+}A_i(t){-}r_i]_+$",
            ha="center", va="center", fontsize=6.5, fontweight="bold", color=C["ink"])
    ax.text(3.63, 0.25, r"$\tau_i=0.16 < \tau_r=0.1647 \Rightarrow$ slack stops outage",
            ha="center", va="center", fontsize=6.3, color=C["slate"])

    # Connector (b) -> (c)
    arrow(ax, (4.72, 1.04), (4.94, 1.04), color=C["teal"], lw=1.05)

    # --- Panel (c): Sionna UMi Outcomes (Table 6: 5-seed GPU Ablation + Table 5 Ref Grid) ---
    ax_c = fig.add_axes([5.62 / W, 0.72 / H, 1.40 / W, 2.04 / H])
    ax_c.set_facecolor("white")

    meths = ["PPO Raw\n(P=2.37)", "Safe-PPO\n(Simp./Lag.)", "Gated PPO\n(Fallback)", "Verified\nWarm Start"]
    breach = [100.0, 100.0, 0.0, 0.0]    # Table 6: P(kappa) Violation %
    outage = [0.0,   0.0,   6.93, 0.0]   # Table 6: Outage Rate %

    y = np.arange(len(meths))
    h = 0.34
    ax_c.barh(y - h / 2, breach, height=h, color=C["brick"], edgecolor=C["ink"], lw=0.45,
              label=r"$\mathcal{P}(\kappa)$ Breach (%)")
    ax_c.barh(y + h / 2, outage, height=h, color=C["amber"], edgecolor=C["ink"], lw=0.45,
              label="User-Slot Outage (%)")

    for yi, bv, ov in zip(y, breach, outage):
        b_col = C["brick"] if bv > 0 else C["teal"]
        o_col = C["amber"] if ov > 0 else C["teal"]
        ax_c.text(bv + 2.5, yi - h / 2, f"{bv:.0f}%", va="center", ha="left",
                  fontsize=6.5, fontweight="bold", color=b_col)
        o_str = f"{ov:.1f}%" if ov > 0 else "0.0%"
        ax_c.text(ov + 2.5, yi + h / 2, o_str, va="center", ha="left",
                  fontsize=6.5, fontweight="bold", color=o_col)

    ax_c.set_yticks(y)
    ax_c.set_yticklabels(meths, fontsize=6.6)
    ax_c.invert_yaxis()
    ax_c.set_xlim(0, 134)
    ax_c.set_xticks([0, 50, 100])
    ax_c.set_xticklabels(["0%", "50%", "100%"], fontsize=6.8)
    ax_c.set_xlabel("Rate (% of Slots, Table VI)", fontsize=7.0, labelpad=1.5)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.grid(axis="x", linestyle=":", color=C["grid"])
    ax_c.set_axisbelow(True)
    ax_c.legend(loc="lower center", bbox_to_anchor=(0.40, 1.01), ncol=1, frameon=True,
                facecolor="white", edgecolor=C["border"], fontsize=6.2, handlelength=1.1)

    ax.text(6.02, 0.22, "Ref. Grid (T5): 8.1% outage, 0% breach\nVerified WS: 0/16 UMi & 0/80 Syn eps",
            ha="center", va="center", fontsize=6.3, color=C["teal"], fontweight="bold")

    save_and_verify(fig, FLAT_ROOT / "20_Quantile-Polytope_Verification_Two-User_RSMA" / "fig1.pdf", "20_fig1")


# ==============================================================================
# PAPER 21: 21_HirotaBridge (cas-sc, 6.50 in)
# ==============================================================================
def build_21_fig1():
    """21 fig1.pdf: 6.50 x 3.55 in, 0 clipart icons (replaces 9.54x7.04 3-layer diagram).
    (a) Soliton PDE Profile (real surface_ID.npz z=0 -> z=2) & Normalized Defects (a, r, d_4)
    (b) Clean 3-Step Hybrid Operator (Audited Strang-RK4 + Bilinear-Gate Spectral FNO -> Adaptive OOD Guard)
    (c) z=2 Endpoint Relative L^2 Error & Latency Contrast (exact Table 5: 0.107 vs 0.368 vs 0.527, 11.1x speedup)
    """
    npz_id = Q1_ROOT / "11_J14_HirotaBridge" / "reproducibility" / "T4_v1_RESULTS" / "figure_data" / "surface_ID.npz"
    if not npz_id.exists():
        raise FileNotFoundError(f"Missing required NPZ: {npz_id}")
    d = np.load(npz_id)
    t_arr = d["t"]
    ref = d["reference"]
    q0_abs = np.abs(ref[0])
    qz2_abs = np.abs(ref[-1])

    W, H = 6.50, 3.55
    fig = plt.figure(figsize=(W, H), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    box(ax, 0.05, 0.08, 1.98, 3.39, fc=C["gray_bg"], ec=C["border"], lw=0.85, r=0.05, z=1)
    box(ax, 2.13, 0.08, 2.36, 3.39, fc=C["gray_bg"], ec=C["border"], lw=0.85, r=0.05, z=1)
    box(ax, 4.59, 0.08, 1.86, 3.39, fc=C["gray_bg"], ec=C["border"], lw=0.85, r=0.05, z=1)

    ax.text(1.04, 3.33, "(a) Soliton Input & Defects", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color=C["ink"])
    ax.text(3.31, 3.33, "(b) Solver-Anchored Operator Flow", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color=C["navy"])
    ax.text(5.52, 3.33, r"(c) $z=2$ ID Error (Table 5)", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color=C["teal"])

    # --- Panel (a): Real Soliton Wave Profile (z=0 vs z=2) + Defect Equations ---
    ax_a = fig.add_axes([0.38 / W, 1.94 / H, 1.56 / W, 1.20 / H])
    ax_a.set_facecolor("white")
    mask = (t_arr >= -6.0) & (t_arr <= 6.0)
    ax_a.plot(t_arr[mask], q0_abs[mask], color=C["navy"], lw=1.2, label=r"$|q_0(t)|$ ($z{=}0$)")
    ax_a.plot(t_arr[mask], qz2_abs[mask], color=C["teal"], lw=1.15, ls="--", label=r"$|q(2,t)|$ ($z{=}2$)")
    ax_a.fill_between(t_arr[mask], 0, q0_abs[mask], color=C["navy"], alpha=0.10)
    ax_a.set_xlim(-6.0, 6.0)
    ax_a.set_ylim(0.0, 1.15)
    ax_a.set_xticks([-5, 0, 5])
    ax_a.set_yticks([0.0, 0.5, 1.0])
    ax_a.tick_params(labelsize=6.5)
    ax_a.set_xlabel(r"Retarded time $t$", fontsize=6.8, labelpad=1.0)
    ax_a.set_ylabel(r"Envelope $|q|$", fontsize=6.8, labelpad=1.0)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.grid(True, linestyle=":", color=C["grid"])
    ax_a.legend(loc="upper right", fontsize=5.8, frameon=True, facecolor="white",
                edgecolor=C["border"], handlelength=1.1, borderpad=0.25)

    # Defect specification box below plot in (a)
    box(ax, 0.14, 0.88, 1.80, 0.72, fc="white", ec=C["navy"], lw=0.8, r=0.04)
    ax.text(1.04, 1.46, r"$q_z = \mathcal{H}(q) + \sum_{k=1}^3 \delta_k \mathcal{P}_k(q)$",
            ha="center", va="center", fontsize=7.3, fontweight="bold", color=C["navy"])
    ax.text(1.04, 1.19, r"$\boldsymbol{\delta}=(a, r, d_4)$: Att., Raman, 4th-disp." + "\n"
            + r"$\varepsilon_k = \delta_k/c_k$  |  Train $z\leq 1 \to$ Eval $z=2$",
            ha="center", va="center", fontsize=6.3, color=C["ink"])

    box(ax, 0.14, 0.18, 1.80, 0.60, fc=C["amber_lt"], ec=C["amber"], lw=0.8, r=0.04)
    ax.text(1.04, 0.64, r"Periodic Bilinear $\tau$ Lift & Jet", ha="center", va="center",
            fontsize=7.0, fontweight="bold", color=C["amber"])
    ax.text(1.04, 0.37, r"$\sigma_{tt}=|q|^2-\mu$ (0-mean FFT)" + "\n"
            + r"Jet: $\partial_z \eta_k(0)=c_k\mathcal{P}_k(q_0)$",
            ha="center", va="center", fontsize=6.4, color=C["ink"])

    # Connector (a) -> (b)
    ortho(ax, [(1.94, 1.24), (2.06, 1.24), (2.06, 2.86), (2.22, 2.86)], color=C["navy"], lw=0.95)
    ortho(ax, [(1.94, 0.48), (2.06, 0.48), (2.06, 2.12), (2.22, 2.12)], color=C["amber"], lw=0.95)

    # --- Panel (b): Clean 3-Step Hybrid Operator ---
    # Step 1: Audited Strang-RK4 Anchor
    box(ax, 2.20, 2.56, 2.12, 0.60, fc=C["teal_lt"], ec=C["teal"], lw=0.9, r=0.04)
    ax.text(3.26, 3.03, "1. Audited Strang–RK4 Anchor", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color=C["teal"])
    ax.text(3.26, 2.76, r"$\Phi_z^{[m]}(q_0)$ ($m_0=64$, step-doubling)" + "\n"
            + "Zero-defect integrable flow (0 failures)",
            ha="center", va="center", fontsize=6.4, color=C["ink"])

    # Step 2: Bilinear-Gate Spectral FNO
    box(ax, 2.20, 1.78, 2.12, 0.64, fc=C["navy_lt"], ec=C["navy"], lw=0.9, r=0.04)
    ax.text(3.26, 2.29, "2. Source-Consistent Spectral FNO", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color=C["navy"])
    ax.text(3.26, 2.01, r"$\widehat{\rho}_{\theta,k} = z c_k\mathcal{P}_k(q_0) + z^2 \mathcal{C}_{\theta,k}$" + "\n"
            + r"4-block 1D FNO (28 modes, periodic $\tau$)",
            ha="center", va="center", fontsize=6.4, color=C["ink"])

    # Combine arrows from 1 & 2 into Step 3
    ortho(ax, [(3.26, 1.78), (3.26, 1.58)], color=C["navy"], lw=0.95)
    ortho(ax, [(4.32, 2.86), (4.42, 2.86), (4.42, 1.24), (4.32, 1.24)], color=C["teal"], lw=0.95)

    # Step 3: Adaptive Contraction & OOD Deploy-Block Guard
    box(ax, 2.20, 0.76, 2.12, 0.82, fc="white", ec=C["ink"], lw=0.95, r=0.04)
    ax.text(3.26, 1.45, "3. Adaptive Contraction & OOD Guard", ha="center", va="center",
            fontsize=7.2, fontweight="bold", color=C["ink"])
    ax.text(3.26, 1.20, r"$\widehat{q}_{\boldsymbol{\varepsilon}}(z) = \Phi_z^{[m]}(q_0) + \gamma_{\mathrm{adapt}}(x,\boldsymbol{\varepsilon})\sum_k \varepsilon_k\widehat{\rho}_{\theta,k}$",
            ha="center", va="center", fontsize=6.3, color=C["navy"], fontweight="bold")
    ax.text(3.26, 0.92, r"$\gamma_{\mathrm{adapt}}=\gamma_{\mathrm{base}}(x)\gamma_{\mathrm{def}}(\boldsymbol{\varepsilon})\in(0,1]$" + "\n"
            + "Defect rescue: 0.562→0.314 (Hirota), 1.147→0.542 (KdV)",
            ha="center", va="center", fontsize=5.85, color=C["teal"])

    # Offline Deploy-Blocked supervision strip
    box(ax, 2.20, 0.16, 2.12, 0.46, fc=C["brick_lt"], ec=C["brick"], lw=0.8, ls="--", r=0.04)
    ax.text(3.26, 0.47, "Offline-Only Supervision (Deploy-Blocked)", ha="center", va="center",
            fontsize=6.5, fontweight="bold", color=C["brick"])
    ax.text(3.26, 0.27, r"Centered tangents $\eta_k^{[h]}$ ($h{=}0.05$); $\mathcal{L}_q{+}0.2\mathcal{L}_\eta{+}0.02\mathcal{L}_M$",
            ha="center", va="center", fontsize=6.0, color=C["ink"])
    arrow(ax, (3.26, 0.62), (3.26, 0.76), color=C["brick"], lw=0.85, ls="--")

    # Connector (b) -> (c)
    arrow(ax, (4.32, 1.04), (4.59, 1.04), color=C["teal"], lw=1.05)

    # --- Panel (c): Measured Relative L^2 Error at z=2 (Table 5 ID) ---
    ax_c = fig.add_axes([5.24 / W, 0.72 / H, 1.14 / W, 2.38 / H])
    ax_c.set_facecolor("white")

    m_lbls = ["Centered\nSens. (7x)", "Hirota-\nBridge", "Residual-\nFNO", "Full\nFNO", "DeepO-\nNet"]
    errs   = [0.0158, 0.1073, 0.1254, 0.3677, 0.5272]
    m_cols = [C["slate"], C["teal"], C["navy"], C["amber"], C["brick"]]
    y = np.arange(len(m_lbls))
    ax_c.barh(y, errs, height=0.58, color=m_cols, edgecolor=C["ink"], lw=0.45)

    for yi, ev, col in zip(y, errs, m_cols):
        ax_c.text(ev + 0.018, yi, f"{ev:.3f}", va="center", ha="left", fontsize=6.5,
                  fontweight="bold" if yi == 1 else "normal", color=col if yi in (1, 4) else C["ink"])

    ax_c.set_yticks(y)
    ax_c.set_yticklabels(m_lbls, fontsize=6.5)
    ax_c.invert_yaxis()
    ax_c.set_xlim(0.0, 0.72)
    ax_c.set_xticks([0.0, 0.3, 0.6])
    ax_c.set_xticklabels(["0.0", "0.3", "0.6"], fontsize=6.7)
    ax_c.set_xlabel(r"Endpoint Rel. $L^2$ Error", fontsize=6.9, labelpad=1.5)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.grid(axis="x", linestyle=":", color=C["grid"])
    ax_c.set_axisbelow(True)

    # Highlight 11.1x speedup & Compound OOD rescue at bottom of (c)
    ax.text(5.52, 0.25,
            r"11.1$\times$ faster vs. Sens. (545 vs 6043 ms)" + "\nCompound OOD: 0.504→0.343 (−0.161)",
            ha="center", va="center", fontsize=6.1, fontweight="bold", color=C["teal"])

    save_and_verify(fig, FLAT_ROOT / "21_HirotaBridge" / "fig1.pdf", "21_fig1")


def build_21_fig4():
    """21 fig4.pdf: 6.50 x 3.55 in, 100% pure vector (imgs = 0, < 3 MB! Replaces 12 raster images).
    Loads real surface_ID.npz and surface_DEFECT.npz and renders crisp pure-vector pcolormesh
    + pure-vector Rectangle colorbars.
    """
    t4_dir = Q1_ROOT / "11_J14_HirotaBridge" / "reproducibility" / "T4_v1_RESULTS" / "figure_data"
    id_npz = np.load(t4_dir / "surface_ID.npz")
    df_npz = np.load(t4_dir / "surface_DEFECT.npz")

    def cell_edges(arr):
        mids = 0.5 * (arr[:-1] + arr[1:])
        first = arr[0] - 0.5 * (arr[1] - arr[0])
        last = arr[-1] + 0.5 * (arr[-1] - arr[-2])
        return np.concatenate([[first], mids, [last]])

    W, H = 6.50, 3.55
    fig = plt.figure(figsize=(W, H), facecolor="white")

    # Explicit panel grid: 2 rows x 4 cols + 4 pure-vector colorbars (smooth contourf = 0 stripes, imgs=0!)
    pw, ph = 0.146, 0.345
    cbw, cbgap = 0.013, 0.008
    x_c0 = 0.102
    x_cb0 = x_c0 + pw + cbgap
    x_c1 = 0.368
    x_c2 = x_c1 + pw + 0.026
    x_c3 = x_c2 + pw + 0.026
    x_cb1 = x_c3 + pw + cbgap
    y_rows = [0.535, 0.125]

    datasets = [
        (rf"ID ($\#{int(id_npz['trajectory_id'])}$)", id_npz),
        (rf"Defect OOD ($\#{int(df_npz['trajectory_id'])}$)", df_npz),
    ]

    for r_idx, (r_label, d) in enumerate(datasets):
        t_full, z_full = d["t"], d["z"]
        t_mask = (t_full >= -10.25) & (t_full <= 10.25)
        t_vis = t_full[t_mask]
        TT, ZZ = np.meshgrid(t_vis, z_full)

        ref_int = (np.abs(d["reference"]) ** 2)[:, t_mask]
        err_hb = np.abs(d["HirotaBridge"] - d["reference"])[:, t_mask]
        err_rf = np.abs(d["ResidualFNO"] - d["reference"])[:, t_mask]
        err_fn = np.abs(d["FNO"] - d["reference"])[:, t_mask]
        vmax_ref = float(ref_int.max())
        vmax_err = max(float(err_hb.max()), float(err_rf.max()), float(err_fn.max()))
        lv_ref = np.linspace(0.0, vmax_ref, 48)
        lv_err = np.linspace(0.0, vmax_err, 48)

        # Col 0: Reference |q|^2 (pure-vector filled contours -> silky smooth, 0 stripes, imgs=0!)
        ax0 = fig.add_axes([x_c0, y_rows[r_idx], pw, ph])
        ax0.set_facecolor(matplotlib.colormaps["cividis"](0.0))
        cf0 = ax0.contourf(TT, ZZ, ref_int, levels=lv_ref, cmap="cividis", vmin=0.0, vmax=vmax_ref, extend="neither")
        for coll in cf0.collections if hasattr(cf0, "collections") else [cf0]:
            coll.set_edgecolor("face")
            coll.set_linewidth(0.25)
        ax0.axhline(1.0, color="#FFFFFF", ls="--", lw=1.0, zorder=4)
        ax0.text(-9.2, 1.08, r"$z=1$", color="#FFFFFF", fontsize=7.2, fontweight="bold", zorder=5)
        ax0.set_xlim(-10.0, 10.0)
        ax0.set_ylim(0.0, 2.0)
        ax0.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0])
        ax0.set_xticks([-10, 0, 10])
        ax0.set_ylabel(r"Distance $z$", fontsize=7.8, labelpad=2.0)
        if r_idx == 0:
            ax0.set_title(r"Reference $|q|^2$", fontsize=8.3, fontweight="bold", pad=5.0)
            ax0.set_xticklabels([])
        else:
            ax0.set_xlabel(r"Retarded time $t$", fontsize=7.8, labelpad=2.0)
        ax0.tick_params(labelsize=7.2)
        ax0.text(-0.48, 0.50, r_label, transform=ax0.transAxes, rotation=90,
                 va="center", ha="center", fontsize=8.0, fontweight="bold", color=C["ink"])

        # Pure-vector colorbar for Col 0
        tks0 = [0.0, 0.2, 0.4, 0.6] if r_idx == 0 else [0.0, 0.5, 1.0]
        draw_vector_colorbar(fig, [x_cb0, y_rows[r_idx], cbw, ph], "cividis", 0.0, vmax_ref,
                             label=r"$|q|^2$", ticks=tks0, fmt="%.2f",
                             tick_fontsize=6.9, label_fontsize=7.6, n_bins=96)

        # Cols 1, 2, 3: Error maps (full exact endpoint rel L^2 over full 256 grid to match paper verbatim!)
        panels = [
            (x_c1, err_hb, "HirotaBridge", "HirotaBridge"),
            (x_c2, err_rf, "Residual-FNO", "ResidualFNO"),
            (x_c3, err_fn, "FNO", "FNO"),
        ]
        for c_i, (xc, mat, title, key) in enumerate(panels):
            ax_e = fig.add_axes([xc, y_rows[r_idx], pw, ph])
            ax_e.set_facecolor(matplotlib.colormaps["magma"](0.0))
            cfe = ax_e.contourf(TT, ZZ, mat, levels=lv_err, cmap="magma", vmin=0.0, vmax=vmax_err, extend="neither")
            for coll in cfe.collections if hasattr(cfe, "collections") else [cfe]:
                coll.set_edgecolor("face")
                coll.set_linewidth(0.25)
            ax_e.axhline(1.0, color="#FFFFFF", ls="--", lw=1.0, zorder=4)
            ax_e.set_xlim(-10.0, 10.0)
            ax_e.set_ylim(0.0, 2.0)
            ax_e.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0])
            ax_e.set_yticklabels([])
            ax_e.set_xticks([-10, 0, 10])
            ax_e.tick_params(labelsize=7.2)

            ep_l2 = float(np.linalg.norm(d[key][-1] - d["reference"][-1]) / np.linalg.norm(d["reference"][-1]))
            if r_idx == 0:
                ax_e.set_title(rf"{title}" + "\n" + rf"($L^2 = {ep_l2:.3f}$)",
                               fontsize=8.0, fontweight="bold", pad=4.0)
                ax_e.set_xticklabels([])
            else:
                ax_e.set_title(rf"($L^2 = {ep_l2:.3f}$)", fontsize=7.9, fontweight="bold", pad=3.0)
                ax_e.set_xlabel(r"Retarded time $t$", fontsize=7.8, labelpad=2.0)

        tks1 = [0.0, 0.05, 0.10, 0.15] if r_idx == 0 else [0.0, 0.1, 0.2, 0.3]
        draw_vector_colorbar(fig, [x_cb1, y_rows[r_idx], cbw, ph], "magma", 0.0, vmax_err,
                             label=r"$|\widehat{q}-q|$", ticks=tks1, fmt="%.2f",
                             tick_fontsize=6.9, label_fontsize=7.6, n_bins=96)

    save_and_verify(fig, FLAT_ROOT / "21_HirotaBridge" / "fig4.pdf", "21_fig4")


# ==============================================================================
# PAPER 22: 22_Exact_Symmetry_Reduction_Logical_Quantum_Paging (IEEEtran[conf], 7.16 in)
# ==============================================================================
def build_22_fig1():
    """22 fig1.pdf: 7.16 x 3.55 in, 0 clipart icons (replaces 9.19x6.55 icon diagram).
    (a) 3-Tier QEC Logical Memory Hierarchy (Stim/PyMatching Table 3 @ p=0.003)
    (b) Exact Typed Symmetry Quotient & Causal Minimax Bellman DP
    (c) Measured Solve-Time Scaling (N=3..12, Table 4) & Exact Parity Contrast (0 vs 10,186 errors)
    """
    W, H = 7.16, 3.55
    fig = plt.figure(figsize=(W, H), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    box(ax, 0.06, 0.08, 2.08, 3.39, fc=C["gray_bg"], ec=C["border"], lw=0.85, r=0.05, z=1)
    box(ax, 2.26, 0.08, 2.38, 3.39, fc=C["gray_bg"], ec=C["border"], lw=0.85, r=0.05, z=1)
    box(ax, 4.76, 0.08, 2.34, 3.39, fc=C["gray_bg"], ec=C["border"], lw=0.85, r=0.05, z=1)

    ax.text(1.10, 3.33, "(a) 3-Tier QEC Memory Hierarchy", ha="center", va="center",
            fontsize=8.1, fontweight="bold", color=C["ink"])
    ax.text(3.45, 3.33, r"(b) Typed Quotient $X/G'$ & Bellman DP", ha="center", va="center",
            fontsize=8.1, fontweight="bold", color=C["navy"])
    ax.text(5.93, 3.33, "(c) Scaling & Parity Verification", ha="center", va="center",
            fontsize=8.1, fontweight="bold", color=C["teal"])

    # --- Panel (a): 3-Tier QEC Memory Hierarchy (Table 3 @ p=0.003) ---
    # Tier 1: Fast Compute
    box(ax, 0.15, 2.46, 1.48, 0.72, fc=C["navy_lt"], ec=C["navy"], lw=0.9, r=0.04)
    ax.text(0.89, 3.04, r"Fast Compute ($d_1=3$)", ha="center", va="center",
            fontsize=7.4, fontweight="bold", color=C["navy"])
    ax.text(0.89, 2.75, r"17 qb/pg · $\widehat{p}_L=2.12\!\times\!10^{-3}$" + "\n"
            + r"MWPM $0.92\,\mu\mathrm{s}$ · READ/COH",
            ha="center", va="center", fontsize=6.4, color=C["ink"])

    # Tier 2: Protected Memory
    box(ax, 0.15, 1.48, 1.48, 0.72, fc=C["teal_lt"], ec=C["teal"], lw=0.9, r=0.04)
    ax.text(0.89, 2.06, r"Protected ($d_2\in\{5,7\}$)", ha="center", va="center",
            fontsize=7.4, fontweight="bold", color=C["teal"])
    ax.text(0.89, 1.77, r"49/97 qb · $\widehat{p}_L=\{6.66,2.01\}\!\times\!10^{-4}$" + "\n"
            + r"MWPM $6.57 / 17.12\,\mu\mathrm{s}$",
            ha="center", va="center", fontsize=6.2, color=C["ink"])

    # Tier 3: Cold Archival
    box(ax, 0.15, 0.56, 1.48, 0.64, fc="white", ec=C["slate"], lw=0.85, r=0.04)
    ax.text(0.89, 1.07, "Cold Archival Storage", ha="center", va="center",
            fontsize=7.4, fontweight="bold", color=C["slate"])
    ax.text(0.89, 0.79, r"Low footprint ($c_{\mathrm{res}}\geq 0.25$)" + "\nCode-switch + teleport recall",
            ha="center", va="center", fontsize=6.3, color=C["ink"])

    # Orthogonal transition arrows FP, PC, FC
    arrow(ax, (0.89, 2.46), (0.89, 2.20), color=C["navy"], lw=0.95, style="<|-|>,head_length=3.8,head_width=2.0")
    ax.text(0.95, 2.33, "FP (1 ch, u=1)", ha="left", va="center", fontsize=6.1, fontweight="bold", color=C["navy"])

    arrow(ax, (0.89, 1.48), (0.89, 1.20), color=C["teal"], lw=0.95, style="<|-|>,head_length=3.8,head_width=2.0")
    ax.text(0.95, 1.34, r"PC ($D_{\max}{=}2$)", ha="left", va="center", fontsize=6.1, fontweight="bold", color=C["teal"])

    # FC direct bypass along right lane inside Panel (a) — label cleanly beside line!
    ax.plot([1.63, 1.78, 1.78, 1.63], [2.82, 2.82, 0.88, 0.88], color=C["amber"], lw=0.95, ls="--", zorder=4)
    arrow(ax, (1.72, 2.82), (1.63, 2.82), color=C["amber"], lw=0.95)
    arrow(ax, (1.72, 0.88), (1.63, 0.88), color=C["amber"], lw=0.95)
    ax.text(1.96, 1.85, "FC\n2 ch", ha="center", va="center", fontsize=6.1, fontweight="bold", color=C["amber"])

    # Bottom decoder-gate caption inside Panel (a)
    box(ax, 0.16, 0.16, 1.88, 0.30, fc=C["amber_lt"], ec=C["amber"], lw=0.75, r=0.03)
    ax.text(1.10, 0.31, r"Stim/PyMatching ($p{=}0.003$); $D_{\max}\in\{1,2\}$",
            ha="center", va="center", fontsize=6.3, fontweight="bold", color=C["amber"])

    # Connector (a) -> (b)
    arrow(ax, (2.14, 2.82), (2.36, 2.82), color=C["ink"], lw=1.0)

    # --- Panel (b): Exact Typed Quotient & Causal Bellman Solver ---
    # Step 1: Labeled State Space X
    box(ax, 2.36, 2.52, 2.18, 0.64, fc="white", ec=C["ink"], lw=0.85, r=0.04)
    ax.text(3.45, 3.03, r"1. Labeled State Space $X$", ha="center", va="center",
            fontsize=7.5, fontweight="bold", color=C["ink"])
    ax.text(3.45, 2.75, r"Partial inj. $\ell:P\to S\cup\{\bot\}$, $x=(\ell,b)$" + "\n"
            + r"$N{=}6$: 13,327 states · $N{=}12$: $5.33\!\times\!10^{10}$",
            ha="center", va="center", fontsize=6.5, color=C["slate"])

    arrow(ax, (3.45, 2.52), (3.45, 2.34), color=C["teal"], lw=0.95)

    # Step 2: Lawful Typed Quotient X / G'
    box(ax, 2.36, 1.62, 2.18, 0.72, fc=C["teal_lt"], ec=C["teal"], lw=0.95, r=0.04)
    ax.text(3.45, 2.21, r"2. Lawful Typed Quotient $X/G'$", ha="center", va="center",
            fontsize=7.5, fontweight="bold", color=C["teal"])
    ax.text(3.45, 1.97, r"$G'=\mathfrak{S}_{N_H}\!\times\!\mathfrak{S}_{N_L}\!\times\!\prod_\tau \mathfrak{S}_{S_\tau}$",
            ha="center", va="center", fontsize=7.0, color=C["ink"])
    ax.text(3.45, 1.74, r"$N{=}6$: 69 orbits ($193\times$) · $N{=}12$: 424 (459.3 ms)",
            ha="center", va="center", fontsize=6.4, fontweight="bold", color=C["teal"])

    # Invalid blind merge warning bar
    box(ax, 2.36, 1.14, 2.18, 0.36, fc=C["brick_lt"], ec=C["brick"], lw=0.8, ls="--", r=0.04)
    ax.text(3.45, 1.32, r"Blind merge invalid: $V_{\mathrm{full}}=6.00 \neq V_{\mathrm{blind}}=4.45$",
            ha="center", va="center", fontsize=6.3, fontweight="bold", color=C["brick"])

    # Clean orthogonal bypass arrow from Step 2 around blind bar into Step 3
    ortho(ax, [(2.36, 1.80), (2.30, 1.80), (2.30, 0.64), (2.36, 0.64)], color=C["navy"], lw=1.0)

    # Step 3: Causal Minimax Bellman DP & Lifting Shield
    box(ax, 2.36, 0.16, 2.18, 0.86, fc=C["navy_lt"], ec=C["navy"], lw=0.9, r=0.04)
    ax.text(3.45, 0.88, "3. Causal Minimax DP & Lifting Shield", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color=C["navy"])
    ax.text(3.45, 0.62, r"$V_t(q,b)=\max_e\min_a\,[c + V_{t+1}(q', b')]$",
            ha="center", va="center", fontsize=7.1, color=C["ink"])
    ax.text(3.45, 0.34, r"Lifts exact labeled $a\in\mathcal{A}_b(x,e)$; rejects $+\infty$" + "\n"
            + "781/781 viable; 12/12 QFT/QAOA/MSD ($D_{\\max}{=}2$)",
            ha="center", va="center", fontsize=6.1, color=C["slate"])

    # Connector (b) -> (c)
    arrow(ax, (4.54, 0.60), (4.76, 0.60), color=C["teal"], lw=1.05)

    # --- Panel (c) Top: Log-Scale Solve Time Scaling (Table 4, exact ms) ---
    ax_c1 = fig.add_axes([5.30 / W, 1.84 / H, 1.68 / W, 1.32 / H])
    ax_c1.set_facecolor("white")
    n_full = np.array([3, 4, 5, 6])
    t_full = np.array([11.35, 38.82, 729.97, 11961.97])
    n_typ  = np.array([3, 4, 5, 6, 8, 10, 12])
    t_typ  = np.array([8.39, 6.13, 14.04, 23.79, 99.33, 196.12, 459.27])

    ax_c1.semilogy(n_full, t_full, color=C["brick"], marker="s", ms=4.0, lw=1.25, label="Full DP")
    ax_c1.semilogy(n_typ, t_typ, color=C["teal"], marker="o", ms=4.0, lw=1.35, label="Typed $X/G'$")
    # Vertical speedup bracket at N=6
    ax_c1.annotate("", xy=(6, 28), xytext=(6, 9500),
                   arrowprops=dict(arrowstyle="<->", color=C["navy"], lw=0.9))
    ax_c1.text(6.25, 420, r"$502.8\times$", ha="left", va="center", fontsize=6.9, fontweight="bold", color=C["navy"])
    ax_c1.text(12.2, 55, "459 ms\n(424 orb.)", ha="right", va="top", fontsize=6.0, fontweight="bold", color=C["teal"])

    ax_c1.set_xlim(2.5, 12.6)
    ax_c1.set_ylim(3.0, 50000)
    ax_c1.set_xticks([3, 6, 9, 12])
    ax_c1.set_yticks([10, 100, 1000, 10000])
    ax_c1.tick_params(labelsize=6.6)
    ax_c1.set_xlabel(r"Logical pages $N$ (Table IV)", fontsize=6.9, labelpad=1.0)
    ax_c1.set_ylabel("Solve time (ms)", fontsize=6.9, labelpad=1.0)
    ax_c1.spines["top"].set_visible(False)
    ax_c1.spines["right"].set_visible(False)
    ax_c1.grid(True, linestyle=":", color=C["grid"])
    ax_c1.legend(loc="upper right", fontsize=6.0, frameon=True, facecolor="white",
                 edgecolor=C["border"], handlelength=1.15, borderpad=0.22)

    # --- Panel (c) Bottom: Bellman Parity Mismatches at N=6, H=2 (199,905 tuples) ---
    ax_c2 = fig.add_axes([5.56 / W, 0.56 / H, 1.42 / W, 0.84 / H])
    ax_c2.set_facecolor("white")
    p_lbls = ["Protection-\nBlind", "Typed\nQuotient"]
    p_errs = [10186, 0]
    yp = np.arange(2)
    ax_c2.barh(yp, p_errs, height=0.55, color=[C["brick"], C["teal"]], edgecolor=C["ink"], lw=0.5)
    ax_c2.text(10186 + 320, 0, "10,186\n(5.1%)", va="center", ha="left", fontsize=6.3, fontweight="bold", color=C["brick"])
    ax_c2.text(320, 1, "0 errors\n(100% parity)", va="center", ha="left", fontsize=6.3, fontweight="bold", color=C["teal"])
    ax_c2.set_yticks(yp)
    ax_c2.set_yticklabels(p_lbls, fontsize=6.6)
    ax_c2.invert_yaxis()
    ax_c2.set_xlim(0, 15800)
    ax_c2.set_xticks([0, 5000, 10000])
    ax_c2.set_xticklabels(["0", "5k", "10k"], fontsize=6.5)
    ax_c2.set_xlabel(r"Mismatches ($N{=}6, H{=}2$; 199,905 tuples)", fontsize=6.4, labelpad=1.0)
    ax_c2.spines["top"].set_visible(False)
    ax_c2.spines["right"].set_visible(False)
    ax_c2.grid(axis="x", linestyle=":", color=C["grid"])
    ax_c2.set_axisbelow(True)

    ax.text(5.93, 0.16, "MSD cost −27.0% to −41.8% vs. LRU ($D_{\\max}{=}2$)",
            ha="center", va="center", fontsize=6.2, fontweight="bold", color=C["teal"])

    save_and_verify(fig, FLAT_ROOT / "22_Exact_Symmetry_Reduction_Logical_Quantum_Paging" / "fig1.pdf", "22_fig1")


if __name__ == "__main__":
    build_05_fig1()
    build_05_fig2()
    build_12_fig1()
    build_12_fig5()
    build_20_fig1()
    build_21_fig1()
    build_21_fig4()
    build_22_fig1()
    print("\nALL 8 FIGURES BUILT & VERIFIED PURE VECTOR (imgs = 0)!")
