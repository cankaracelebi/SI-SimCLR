#!/usr/bin/env python3
"""Full-width 4-panel pipeline schematic with real crops, RankMe curve, E3 atlas and E1 transfer.
Writes results/representation_quality/fig_pipeline.{pdf,png}."""
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, Polygon, Circle, FancyArrowPatch
import sys

# figures4papers design-theory.md rcParams
plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "mathtext.fontset": "dejavusans",
    "axes.spines.right": False,
    "axes.spines.top": False,
    "legend.frameon": False,
})

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ml-project" / "figures"))
from plot_pipeline_variants import rankme_curve, modularity_curve  # noqa: E402
from plot_pipeline_main import (atlas_ot, ranked_crop, dominant_condition, crop_image, shared_scale,  # noqa: E402
                                COND_COLOR, MONTAGE, ATLAS_BATCH)
GOLD, GOLD_D = "#FFD700", "#B8860B"
OUT_DIR = REPO / "results" / "representation_quality"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# figures4papers semantic palette (design-theory.md + ImmunoStruct / RNAGenScape)
BLUE_MAIN = "#0F4D92"
BLUE_SEC = "#3775BA"
BLUE_PASTEL = "#CFE2F3"
BLUE_SOFT = "#E4EFFA"

GREEN_PASTEL = "#D9EAD3"
GREEN_MID = "#AADCA9"
GREEN_DARK = "#2E6B3E"

RED_PASTEL = "#F6CFCB"
RED_MID = "#E9A6A1"
RED_STRONG = "#B64342"

AMBER_PASTEL = "#FCE8B2"
AMBER_DARK = "#8C5A00"

PURPLE_PASTEL = "#E2D5EE"
PURPLE_DARK = "#4A236B"

GRAY_FILL = "#E5E7EB"
GRAY_DARK = "#4D4D4D"
INK = "#1A1A1A"
WHITE = "#FFFFFF"


def load_fov_and_pair(fov_key="E1_P1_26_F4", tile_px=72, pad=3):
    """Return stitched 4x4 GFAP/DAPI FOV and two real adjacent crop tiles."""
    df = pd.read_csv(REPO / "data/crop16_EF_2405.csv")
    img_dir = REPO / "data/processed_crops/images"
    sub = df[df["experiment"] == "E1"].copy()
    sub["fov_key"] = (
        sub["plate"].astype(str) + "_" + sub["well"].astype(str) + "_F" + sub["fov"].astype(str)
    )
    rows = sub[sub["fov_key"] == fov_key].sort_values("crop")

    grid_size = 4 * tile_px + 3 * pad
    canvas = np.full((grid_size, grid_size, 3), 255, dtype=np.uint8)
    tiles = {}

    for _, r in rows.iterrows():
        c = int(r["crop"]) - 1
        rr, cc = divmod(c, 4)
        fpath = img_dir / f"{r['file_name']}.tif"
        im = Image.open(fpath).resize((tile_px, tile_px), Image.Resampling.BILINEAR)
        arr = np.asarray(im, dtype=np.float32)
        p99 = np.percentile(arr, 99.3) if arr.max() > 0 else 255.0
        scale = 242.0 / max(p99, 60.0)
        arr = np.clip(arr * scale, 0, 255).astype(np.uint8)
        y0 = rr * (tile_px + pad)
        x0 = cc * (tile_px + pad)
        canvas[y0:y0 + tile_px, x0:x0 + tile_px] = arr
        tiles[(rr, cc)] = arr

    # Adjacent pair: (row=1, col=1) and (row=1, col=2)
    return canvas, tiles[(1, 1)], tiles[(1, 2)]


def draw_block_arrow(ax, x0, y0, x1, y1, fc=BLUE_PASTEL, ec=INK, lw=0.95,
                     shaft_w=0.10, head_w=0.22, head_len=0.16, z=4):
    """Draw an ImmunoStruct-style thick outlined block arrow."""
    dx, dy = x1 - x0, y1 - y0
    L = np.hypot(dx, dy)
    if L < 1e-6:
        return
    ux, uy = dx / L, dy / L
    px, py = -uy, ux
    hl = min(head_len, L * 0.48)
    sl = L - hl
    hw = head_w / 2.0
    sw = shaft_w / 2.0

    pts = [
        (x0 + px * sw, y0 + py * sw),
        (x0 + ux * sl + px * sw, y0 + uy * sl + py * sw),
        (x0 + ux * sl + px * hw, y0 + uy * sl + py * hw),
        (x1, y1),
        (x0 + ux * sl - px * hw, y0 + uy * sl - py * hw),
        (x0 + ux * sl - px * sw, y0 + uy * sl - py * sw),
        (x0 - px * sw, y0 - py * sw),
    ]
    poly = Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=lw,
                   joinstyle="miter", zorder=z)
    ax.add_patch(poly)


def draw_trapezoid(ax, x, y_center, w, h_left, h_right, fc, ec=INK, lw=1.05, label=None, fs=9.5, z=4):
    """Draw a neural encoder/projector trapezoid (ImmunoStruct/RNAGenScape style)."""
    pts = [
        (x, y_center - h_left / 2.0),
        (x + w, y_center - h_right / 2.0),
        (x + w, y_center + h_right / 2.0),
        (x, y_center + h_left / 2.0),
    ]
    ax.add_patch(Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z))
    if label:
        ax.text(x + w / 2.0, y_center, label, color=INK, fontsize=fs,
                fontweight="bold", ha="center", va="center", zorder=z + 1)


def draw_vector_bar(ax, x, y_center, w, h, fc, ec=INK, lw=0.95, segments=5, z=4):
    """Draw a tall vertical embedding vector bar with subtle internal cells."""
    y0 = y_center - h / 2.0
    ax.add_patch(mpatches.Rectangle((x, y0), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z))
    if segments > 1:
        for i in range(1, segments):
            yi = y0 + i * h / segments
            ax.plot([x, x + w], [yi, yi], color=ec, lw=0.4, alpha=0.45, zorder=z + 1)


def draw_mlp_icon(ax, x0, y_center, w, h, layer_sizes=(4, 5, 3, 1), node_r=0.052,
                  fc=PURPLE_PASTEL, ec=INK, z=4):
    """Draw an ImmunoStruct-style crisp feed-forward MLP node-and-edge graphic."""
    xs = np.linspace(x0, x0 + w, len(layer_sizes))
    coords = []
    for li, n in enumerate(layer_sizes):
        if n == 1:
            ys = [y_center]
        else:
            span = h * (0.95 if n >= 4 else 0.65)
            ys = np.linspace(y_center - span / 2.0, y_center + span / 2.0, n)
        coords.append([(xs[li], y) for y in ys])

    for li in range(len(coords) - 1):
        for (ax1, ay1) in coords[li]:
            for (ax2, ay2) in coords[li + 1]:
                ax.plot([ax1, ax2], [ay1, ay2], color="#555555", lw=0.55, alpha=0.75, zorder=z)

    for layer in coords:
        for (nx, ny) in layer:
            ax.add_patch(Circle((nx, ny), radius=node_r, facecolor=fc, edgecolor=ec, lw=0.85, zorder=z + 1))


def draw_bottom_brace(ax, x0, x1, y, depth=0.07, lw=0.85, color=INK):
    """Draw a clean horizontal bracket/brace below a module."""
    xm = (x0 + x1) / 2.0
    ax.plot([x0, x0, x1, x1], [y + depth * 0.65, y, y, y + depth * 0.65],
            color=color, lw=lw, solid_capstyle="round", zorder=5)
    ax.plot([xm, xm], [y, y - depth * 0.65], color=color, lw=lw, solid_capstyle="round", zorder=5)


def make_pipeline():
    # Pure white canvas; aspect ~ 2.0:1 -> clean full-width figure* on 2-column A4
    W, H = 11.4, 5.75
    fig = plt.figure(figsize=(W, H), dpi=300, facecolor=WHITE)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=WHITE)
    ax.set_xlim(0.0, W)
    ax.set_ylim(0.0, H)
    ax.axis("off")

    # Subtle light divider separating top (training) from bottom (selection + evaluation)
    ax.plot([0.25, W - 0.25], [2.66, 2.66], color="#E2E8F0", lw=0.9, ls="--", zorder=1)

    # PANEL a (Top, full width): Spatially Informed Contrastive Learning
    ax.text(0.14, 5.58, "a", fontsize=15, fontweight="bold", color=INK, ha="left", va="top")
    ax.text(0.42, 5.55, "SI-SimCLR training",
            fontsize=10.5, fontweight="bold", color=INK, ha="left", va="top")

    # 1. Real 4x4 GFAP/DAPI FOV
    fov, crop_a, crop_b = load_fov_and_pair()
    fx0, fy0, fsz = 0.30, 3.44, 1.48
    ax.imshow(fov, extent=[fx0, fx0 + fsz, fy0, fy0 + fsz], aspect="auto", interpolation="bilinear", zorder=3)
    ax.add_patch(mpatches.Rectangle((fx0, fy0), fsz, fsz, fc="none", ec=INK, lw=0.9, zorder=4))

    cell = fsz / 4.0
    # Crop (row=1 from top => y index 2 from bottom), cols 1 and 2
    ax.add_patch(mpatches.Rectangle((fx0 + 1 * cell, fy0 + 2 * cell), cell, cell,
                                    fc="none", ec="#FACC15", lw=1.7, zorder=5))
    ax.add_patch(mpatches.Rectangle((fx0 + 2 * cell, fy0 + 2 * cell), cell, cell,
                                    fc="none", ec="#38BDF8", lw=1.7, zorder=5))

    ax.text(fx0 + fsz / 2.0, fy0 - 0.09, "4×4 FOV (GFAP / DAPI)",
            fontsize=8.0, fontweight="bold", color=INK, ha="center", va="top")
    ax.text(fx0 + fsz / 2.0, fy0 - 0.27, "19,326 crops · 4 batches",
            fontsize=7.0, color=GRAY_DARK, ha="center", va="top", linespacing=1.28)

    # 2. Extracted positive pair thumbnails (anchor x_i top, neighbor x_j+ bottom)
    cx0, csz = 2.22, 0.62
    cy_top = 4.30
    cy_bot = 3.40

    # Soft projection cones from FOV highlighted tiles to zoomed crops
    ax.add_patch(Polygon([
        (fx0 + 2 * cell, fy0 + 3 * cell), (cx0, cy_top + csz),
        (cx0, cy_top), (fx0 + 2 * cell, fy0 + 2 * cell)
    ], closed=True, facecolor="#FEF08A", edgecolor="none", alpha=0.28, zorder=2))
    ax.add_patch(Polygon([
        (fx0 + 3 * cell, fy0 + 3 * cell), (cx0, cy_bot + csz),
        (cx0, cy_bot), (fx0 + 3 * cell, fy0 + 2 * cell)
    ], closed=True, facecolor="#BAE6FD", edgecolor="none", alpha=0.30, zorder=2))

    ax.imshow(crop_a, extent=[cx0, cx0 + csz, cy_top, cy_top + csz], aspect="auto", zorder=4)
    ax.add_patch(mpatches.Rectangle((cx0, cy_top), csz, csz, fc="none", ec="#D97706", lw=1.5, zorder=5))
    ax.text(cx0 + csz / 2.0, cy_top + csz + 0.06, r"Anchor $x_i$", fontsize=8.0, fontweight="bold",
            color=INK, ha="center", va="bottom")

    ax.imshow(crop_b, extent=[cx0, cx0 + csz, cy_bot, cy_bot + csz], aspect="auto", zorder=4)
    ax.add_patch(mpatches.Rectangle((cx0, cy_bot), csz, csz, fc="none", ec=BLUE_SEC, lw=1.5, zorder=5))
    ax.text(cx0 + csz / 2.0, cy_bot - 0.05, r"Positive $x_j^+$", fontsize=8.0, fontweight="bold",
            color=INK, ha="center", va="top")

    # Compact pairing/negatives pill cleanly below Positive label
    pair_box = FancyBboxPatch((2.0, 2.81), 2.12, 0.25, boxstyle="round,pad=0.02,rounding_size=0.07",
                              fc="#F8FAFC", ec="#94A3B8", lw=0.75, zorder=3)
    ax.add_patch(pair_box)
    ax.text(3.06, 2.935, "variants: same-well · NNCLR · same-plate neg.",
            fontsize=6.55, color=INK, ha="center", va="center", linespacing=1.28, zorder=4)

    # 3. Augmentation badges + arrows to Siamese Encoders
    y_top_c = cy_top + csz / 2.0
    y_bot_c = cy_bot + csz / 2.0
    draw_block_arrow(ax, cx0 + csz + 0.06, y_top_c, 3.24, y_top_c, fc=AMBER_PASTEL, shaft_w=0.07, head_w=0.16, head_len=0.12)
    draw_block_arrow(ax, cx0 + csz + 0.06, y_bot_c, 3.24, y_bot_c, fc=BLUE_PASTEL, shaft_w=0.07, head_w=0.16, head_len=0.12)

    for yc, lbl in [(y_top_c, r"$t_1 \sim \mathcal{T}$"), (y_bot_c, r"$t_2 \sim \mathcal{T}$")]:
        b = FancyBboxPatch((3.28, yc - 0.16), 0.56, 0.32, boxstyle="round,pad=0.0,rounding_size=0.06",
                           fc=WHITE, ec=INK, lw=0.9, zorder=4)
        ax.add_patch(b)
        ax.text(3.56, yc, lbl, fontsize=7.6, color=INK, ha="center", va="center", zorder=5)

    draw_block_arrow(ax, 3.88, y_top_c, 4.24, y_top_c, fc=GREEN_PASTEL, shaft_w=0.07, head_w=0.16, head_len=0.12)
    draw_block_arrow(ax, 3.88, y_bot_c, 4.24, y_bot_c, fc=GREEN_PASTEL, shaft_w=0.07, head_w=0.16, head_len=0.12)

    # 4. Twin Siamese Encoders (trapezoids) + Shared Weights
    enc_x, enc_w = 4.28, 0.92
    draw_trapezoid(ax, enc_x, y_top_c, enc_w, 0.62, 0.36, fc=GREEN_PASTEL, label=r"$\mathcal{E}_\theta$", fs=11.0)
    draw_trapezoid(ax, enc_x, y_bot_c, enc_w, 0.62, 0.36, fc=GREEN_PASTEL, label=r"$\mathcal{E}_\theta$", fs=11.0)

    # Shared Weights dashed arrows between encoders
    mid_y = (y_top_c + y_bot_c) / 2.0
    ax.text(enc_x + enc_w / 2.0, mid_y, "Shared\nweights", fontsize=6.9, fontweight="bold",
            color=GREEN_DARK, ha="center", va="center", linespacing=1.05, zorder=5)
    for dx in (-0.16, 0.16):
        ax.annotate("", xy=(enc_x + enc_w / 2.0 + dx, y_top_c - 0.27),
                    xytext=(enc_x + enc_w / 2.0 + dx, mid_y + 0.14),
                    arrowprops=dict(arrowstyle="->", ls="--", color=GREEN_DARK, lw=0.8), zorder=5)
        ax.annotate("", xy=(enc_x + enc_w / 2.0 + dx, y_bot_c + 0.27),
                    xytext=(enc_x + enc_w / 2.0 + dx, mid_y - 0.14),
                    arrowprops=dict(arrowstyle="->", ls="--", color=GREEN_DARK, lw=0.8), zorder=5)

    ax.text(enc_x + enc_w / 2.0, 5.15, "", fontsize=8.2, fontweight="bold",
            color=GREEN_DARK, ha="center", va="bottom")
    ax.text(enc_x + enc_w / 2.0, 4.96, "ResNet-18 · ConvNeXt · ViT-S/8",
            fontsize=6.6, color=GRAY_DARK, ha="center", va="bottom", linespacing=1.18)

    # 5. Vertical 512-d embedding vectors (kept)
    draw_block_arrow(ax, enc_x + enc_w + 0.05, y_top_c, 5.54, y_top_c, fc=BLUE_PASTEL, shaft_w=0.06, head_w=0.14, head_len=0.10)
    draw_block_arrow(ax, enc_x + enc_w + 0.05, y_bot_c, 5.54, y_bot_c, fc=BLUE_PASTEL, shaft_w=0.06, head_w=0.14, head_len=0.10)

    hx, hw, hh = 5.58, 0.16, 0.54
    draw_vector_bar(ax, hx, y_top_c, hw, hh, fc=BLUE_PASTEL, segments=6)
    draw_vector_bar(ax, hx, y_bot_c, hw, hh, fc=BLUE_PASTEL, segments=6)
    ax.text(hx + hw / 2.0, y_top_c + hh / 2.0 + 0.05, r"$h_i$", fontsize=8.5, fontweight="bold", color=BLUE_MAIN, ha="center", va="bottom")
    ax.text(hx + hw / 2.0, y_bot_c - hh / 2.0 - 0.05, r"$h_j$", fontsize=8.5, fontweight="bold", color=BLUE_MAIN, ha="center", va="top")

    # 6. Projector trapezoids (discarded)
    draw_block_arrow(ax, hx + hw + 0.05, y_top_c, 6.08, y_top_c, fc=GRAY_FILL, shaft_w=0.06, head_w=0.14, head_len=0.10)
    draw_block_arrow(ax, hx + hw + 0.05, y_bot_c, 6.08, y_bot_c, fc=GRAY_FILL, shaft_w=0.06, head_w=0.14, head_len=0.10)

    px, pw = 6.12, 0.56
    draw_trapezoid(ax, px, y_top_c, pw, 0.44, 0.24, fc=GRAY_FILL, label=r"$g_\phi$", fs=9.5)
    draw_trapezoid(ax, px, y_bot_c, pw, 0.44, 0.24, fc=GRAY_FILL, label=r"$g_\phi$", fs=9.5)

    # Bottom braces matching ImmunoStruct_contrastive.png
    draw_bottom_brace(ax, enc_x, hx + hw, 3.06, depth=0.07)
    ax.text((enc_x + hx + hw) / 2.0, 2.95, "kept", fontsize=6.9,
            fontweight="bold", color=BLUE_MAIN, ha="center", va="top", linespacing=1.18)

    draw_bottom_brace(ax, px, px + pw + 0.48, 3.06, depth=0.07)
    ax.text(px + (pw + 0.48) / 2.0, 2.95, "discarded", fontsize=6.9,
            color=GRAY_DARK, ha="center", va="top", linespacing=1.18)

    # 7. Projected vectors z_i, z_j -> NT-Xent similarity matrix
    zx, zw, zh = 6.96, 0.14, 0.36
    ax.plot([px + pw, zx], [y_top_c, y_top_c], color=INK, lw=1.0, zorder=4)
    ax.plot([px + pw, zx], [y_bot_c, y_bot_c], color=INK, lw=1.0, zorder=4)
    draw_vector_bar(ax, zx, y_top_c, zw, zh, fc=RED_MID, segments=4)
    draw_vector_bar(ax, zx, y_bot_c, zw, zh, fc=RED_MID, segments=4)

    # Lines converging into similarity matrix
    mx0, my0, msz = 7.48, 3.63, 1.06
    ax.plot([zx + zw, mx0 - 0.16, mx0 - 0.16, mx0 - 0.03], [y_top_c, y_top_c, my0 + msz * 0.72, my0 + msz * 0.72],
            color=INK, lw=0.95, zorder=4)
    ax.plot([zx + zw, mx0 - 0.16, mx0 - 0.16, mx0 - 0.03], [y_bot_c, y_bot_c, my0 + msz * 0.28, my0 + msz * 0.28],
            color=INK, lw=0.95, zorder=4)

    # Crisp 6x6 NT-Xent cosine similarity matrix (ImmunoStruct_contrastive style)
    rng = np.random.default_rng(7)
    sim = rng.uniform(0.08, 0.28, size=(6, 6))
    sim = 0.5 * (sim + sim.T)
    np.fill_diagonal(sim, 0.94)
    for k in (0, 2, 4):
        sim[k, k + 1] = 0.78
        sim[k + 1, k] = 0.78
    ax.imshow(sim, extent=[mx0, mx0 + msz, my0, my0 + msz], cmap="Reds", vmin=0.0, vmax=1.0,
              interpolation="nearest", aspect="auto", zorder=3)
    ax.add_patch(mpatches.Rectangle((mx0, my0), msz, msz, fc="none", ec=INK, lw=0.95, zorder=5))
    # Highlight one positive off-diagonal pair cell
    cs = msz / 6.0
    ax.add_patch(mpatches.Rectangle((mx0 + 1 * cs, my0 + 5 * cs), cs, cs, fc="none", ec="#FACC15", lw=1.35, zorder=6))
    ax.text(mx0 + msz / 2.0, my0 + msz + 0.07, r"$\mathcal{L}_{\mathrm{NT\text{-}Xent}}(\tau)$",
            fontsize=9.2, fontweight="bold", color=RED_STRONG, ha="center", va="bottom")
    ax.text(mx0 + msz / 2.0, my0 - 0.08, "",
            fontsize=6.8, color=GRAY_DARK, ha="center", va="top", linespacing=1.2)

    # Clean dashed red backprop loop routed high above Backbone & h_i (zero overlap!)
    bp_y = 5.44
    bp_x_end = enc_x + enc_w / 2.0
    bp_x_start = mx0 + msz / 2.0
    ax.plot([bp_x_start, bp_x_start], [my0 + msz + 0.30, bp_y], ls="--", color=RED_STRONG, lw=1.05, zorder=5)
    ax.plot([bp_x_start, bp_x_end], [bp_y, bp_y], ls="--", color=RED_STRONG, lw=1.05, zorder=5)
    ax.annotate("", xy=(bp_x_end, 5.30), xytext=(bp_x_end, bp_y),
                arrowprops=dict(arrowstyle="-|>,head_length=0.40,head_width=0.22",
                                ls="--", color=RED_STRONG, lw=1.05), zorder=5)
    ax.text((bp_x_end + bp_x_start) / 2.0, bp_y + 0.04, "backprop",
            fontsize=7.4, style="italic", color=RED_STRONG, ha="center", va="bottom")

    # 8. Right output: Embedding Bank Z_tau (+ 6 baselines) -> flows down to b, c, d
    draw_block_arrow(ax, mx0 + msz + 0.14, my0 + msz / 2.0, 9.16, my0 + msz / 2.0,
                     fc=BLUE_PASTEL, shaft_w=0.11, head_w=0.24, head_len=0.18)

    # Draw stacked embedding matrix cards (3 layers)
    ex0, ey0, ew, eh = 9.28, 3.64, 1.82, 1.06
    for off, fc_off in [(0.10, "#E2E8F0"), (0.05, "#EDF2F7")]:
        ax.add_patch(FancyBboxPatch((ex0 + off, ey0 + off), ew, eh,
                                    boxstyle="round,pad=0.0,rounding_size=0.07",
                                    fc=fc_off, ec="#94A3B8", lw=0.7, zorder=2))
    ax.add_patch(FancyBboxPatch((ex0, ey0), ew, eh,
                                boxstyle="round,pad=0.0,rounding_size=0.07",
                                fc=BLUE_SOFT, ec=BLUE_MAIN, lw=1.15, zorder=4))
    ax.text(ex0 + ew / 2.0, ey0 + eh - 0.11, r"Embeddings $Z_\tau \in \mathbb{R}^{N \times d}$",
            fontsize=8.1, fontweight="bold", color=BLUE_MAIN, ha="center", va="top", zorder=5)
    # Mini embedding matrix visual inside card
    mat = rng.normal(0, 1, size=(5, 10))
    ax.imshow(mat, extent=[ex0 + 0.16, ex0 + ew - 0.16, ey0 + 0.34, ey0 + 0.72],
              cmap="RdBu_r", vmin=-2.2, vmax=2.2, aspect="auto", interpolation="nearest", zorder=5)
    ax.add_patch(mpatches.Rectangle((ex0 + 0.16, ey0 + 0.34), ew - 0.32, 0.38,
                                    fc="none", ec=INK, lw=0.65, zorder=6))
    ax.text(ex0 + ew / 2.0, ey0 + 0.25, "+ 7 baselines",
            fontsize=6.4, color=GRAY_DARK, ha="center", va="top", linespacing=1.22, zorder=5)

    # Clean downward routing arrow from Embeddings to bottom evaluations b, c, d
    draw_block_arrow(ax, ex0 + ew / 2.0, ey0 - 0.05, ex0 + ew / 2.0, 2.75,
                     fc=BLUE_PASTEL, shaft_w=0.10, head_w=0.22, head_len=0.14)
    ax.text(ex0 + ew / 2.0 + 0.16, 3.15, "", fontsize=7.0,
            fontweight="bold", color=BLUE_MAIN, ha="left", va="center", linespacing=1.15)

    # PANEL b (Bottom-left): Label-Free Selection & Confounding Audit
    ax.text(0.14, 2.52, "b", fontsize=15, fontweight="bold", color=INK, ha="left", va="top")
    ax.text(0.42, 2.49, "Label-free selection", fontsize=9.8, fontweight="bold", color=INK, ha="left", va="top")

    # Label-free tau selection: RankMe vs tau (R18 mean, range over batches shaded; ConvNeXt on twin axis)
    t, rm, lo, hi = rankme_curve()
    cn = pd.read_csv(REPO / "results/temperature_rankme/convnext_pico/temperature_rankme_aggregate.csv").sort_values("tau")
    ax_rm = fig.add_axes([0.58 / W, 1.42 / H, 1.48 / W, 0.66 / H], zorder=5)
    ax_rm.set_facecolor(WHITE)
    ax_rm2 = ax_rm.twinx()
    ax_rm.fill_between(t, lo, hi, color=RED_STRONG, alpha=0.12, lw=0)
    l1 = ax_rm.plot(t, rm, color=RED_STRONG, lw=1.5, marker="o", ms=2.6, label="R18")
    l2 = ax_rm2.plot(cn["tau"], cn["mean_rankme"], color=BLUE_MAIN, lw=1.5, marker="s", ms=2.4, label="ConvNeXt")
    ax_rm.axvline(0.1, color=GOLD_D, ls="--", lw=0.9)
    ax_rm.plot([0.1], [rm[np.isclose(t, 0.1)][0]], marker="*", ms=10, color=GOLD, mec=GOLD_D, mew=0.7, zorder=6)
    ax_rm.text(0.13, rm[np.isclose(t, 0.1)][0], r"$\tau^*$", fontsize=7.5, color=GOLD_D, fontweight="bold",
               va="bottom", ha="left")
    ax_rm.set_xscale("log")
    ax_rm.set_xticks([0.001, 0.01, 0.1, 1.0])
    ax_rm.set_xticklabels([r"$10^{-3}$", r"$10^{-2}$", "0.1", "1"], fontsize=6.6)
    ax_rm.minorticks_off()
    ax_rm.set_yticks([])
    ax_rm2.set_yticks([])
    ax_rm.set_xlabel(r"Temperature $\tau$", fontsize=7.2, color=INK, labelpad=1)
    ax_rm.set_ylabel("RankMe", fontsize=7.2, color=INK, labelpad=3)
    for sp in ["top", "right"]:
        ax_rm.spines[sp].set_visible(False)
    for sp in ["top", "left", "bottom", "right"]:
        ax_rm2.spines[sp].set_visible(False)
    ax_rm.tick_params(axis="x", length=3, width=1.0, pad=1.5)
    ax_rm.legend(l1 + l2, ["R18", "CNx"], loc="lower left", frameon=False, fontsize=6.5,
                 handlelength=1.2, handletextpad=0.35, borderpad=0.1)

    # Label-free K selection: modularity Q vs K (E1, Spectral-A, k=15)
    K, Q = modularity_curve()
    ax_q = fig.add_axes([0.58 / W, 0.5 / H, 1.48 / W, 0.56 / H], zorder=5)
    ax_q.set_facecolor(WHITE)
    ax_q.plot(K, Q, color=BLUE_MAIN, lw=1.5, marker="o", ms=2.4)
    ax_q.axvline(11, color=GOLD_D, ls="--", lw=0.9)
    ax_q.plot([11], [Q[list(K).index(11)]], marker="*", ms=10, color=GOLD, mec=GOLD_D, mew=0.7, zorder=6)
    ax_q.text(11.6, Q[list(K).index(11)] - 0.07, r"$K^*$", fontsize=7.5, color=GOLD_D, fontweight="bold", va="top")
    ax_q.set_xticks([2, 10, 20])
    ax_q.set_yticks([])
    ax_q.tick_params(axis="x", labelsize=6.6, length=3, width=1.0, pad=1.5)
    ax_q.set_xlabel(r"Clusters $K$ (E1)", fontsize=7.2, color=INK, labelpad=1)
    ax_q.set_ylabel("Modularity $Q$", fontsize=7.2, color=INK, labelpad=3)
    for sp in ["top", "right"]:
        ax_q.spines[sp].set_visible(False)

    # Right half of Panel b: Well-ARI hierarchy + real E2-vs-E4 plate shift bars
    # Top: Well-ARI L1 -> L2 visual
    ax.text(2.94, 2.13, "Conditional well ARI", fontsize=7.2, fontweight="bold",
            color=INK, ha="center", va="bottom")
    # L1 box (mixed donor wells)
    b_l1 = FancyBboxPatch((2.24, 1.72), 1.40, 0.34, boxstyle="round,pad=0.0,rounding_size=0.06",
                          fc=RED_PASTEL, ec=INK, lw=0.85, zorder=4)
    ax.add_patch(b_l1)
    ax.text(2.94, 1.89, "batch × condition", fontsize=6.5, color=INK,
            ha="center", va="center", linespacing=1.18, zorder=5)

    ax.annotate("", xy=(2.94, 1.56), xytext=(2.94, 1.71),
                arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.22", color=INK, lw=0.95), zorder=5)

    # L2 box (fixed cell line -> replicate wells)
    b_l2 = FancyBboxPatch((2.24, 1.21), 1.40, 0.34, boxstyle="round,pad=0.0,rounding_size=0.06",
                          fc=GREEN_PASTEL, ec=INK, lw=0.85, zorder=4)
    ax.add_patch(b_l2)
    ax.text(2.94, 1.38, "+ cell line fixed", fontsize=6.5, fontweight="bold",
            color=GREEN_DARK, ha="center", va="center", linespacing=1.18, zorder=5)

    # Bottom right of Panel b: Real mini bar chart of E2 vs E4 plate GFAP entropy shift!
    ax_ps = fig.add_axes([2.36 / W, 0.48 / H, 1.24 / W, 0.52 / H], zorder=5)
    ax_ps.set_facecolor(WHITE)
    bars = ax_ps.bar([0, 1], [-0.019, 0.276], width=0.52,
                     color=[BLUE_PASTEL, RED_STRONG], edgecolor=INK, linewidth=0.9)
    ax_ps.axhline(0, color=INK, lw=0.8)
    ax_ps.set_xticks([0, 1])
    ax_ps.set_xticklabels(["E2 (2 pl.)", "E4 (2 pl.)"], fontsize=6.3)
    ax_ps.set_yticks([])
    ax_ps.set_ylim(-0.08, 0.42)
    ax_ps.set_title("Plate GFAP entropy Δ", fontsize=6.5, fontweight="bold", color=INK, pad=2)
    ax_ps.text(0, 0.02, "−0.02", fontsize=6.0, ha="center", va="bottom", color=GRAY_DARK)
    ax_ps.text(1, 0.295, "+0.28", fontsize=6.3, fontweight="bold", ha="center", va="bottom", color=RED_STRONG)
    for sp in ["top", "right", "left"]:
        ax_ps.spines[sp].set_visible(False)
    ax_ps.spines["bottom"].set_linewidth(0.8)
    ax_ps.tick_params(axis="x", length=0, pad=2)

    # PANEL c (Bottom-center): Hierarchical Generalization Splits
    ax.text(3.86, 2.52, "c", fontsize=15, fontweight="bold", color=INK, ha="left", va="top")
    ax.text(4.14, 2.49, "Generalization splits", fontsize=9.8, fontweight="bold", color=INK, ha="left", va="top")

    # 4-row visual train/test block matrix (disjoint splits escalating in difficulty)
    split_specs = [
        ("Wells",     [0, 0, 0, 1, 0, 0, 1, 0]),
        ("Cell lines",  [0, 0, 0, 0, 1, 1, 0, 0]),
        ("Patients", [0, 0, 0, 0, 0, 1, 1, 1]),
        ("Batches",   [0, 0, 0, 0, 0, 0, 1, 1]),
    ]
    gx0, gy_top = 4.92, 1.94
    bw, bh, bgap, rgap = 0.135, 0.22, 0.025, 0.36
    for ri, (label, pattern) in enumerate(split_specs):
        yr = gy_top - ri * rgap
        ax.text(gx0 - 0.08, yr + bh / 2.0, label, fontsize=6.8, fontweight="bold",
                color=INK, ha="right", va="center", linespacing=1.12)
        for ci, is_test in enumerate(pattern):
            xc = gx0 + ci * (bw + bgap)
            # Small visual group separator for batches/patients
            extra = 0.04 if (ri >= 2 and ci >= 5) or (ri == 3 and ci >= 6) else 0.0
            fc_c = RED_STRONG if is_test else BLUE_PASTEL
            ax.add_patch(FancyBboxPatch((xc + extra, yr), bw, bh,
                                        boxstyle="round,pad=0.0,rounding_size=0.025",
                                        fc=fc_c, ec=INK, lw=0.65, zorder=4))

    # Mini legend below split matrix
    ax.add_patch(mpatches.Rectangle((gx0, 0.56), 0.13, 0.11, fc=BLUE_PASTEL, ec=INK, lw=0.65))
    ax.text(gx0 + 0.17, 0.615, "Train", fontsize=6.6, color=INK, va="center")
    ax.add_patch(mpatches.Rectangle((gx0 + 0.62, 0.56), 0.13, 0.11, fc=RED_STRONG, ec=INK, lw=0.65))
    ax.text(gx0 + 0.79, 0.615, "Held-out test", fontsize=6.6, color=INK, va="center")
    ax.text(gx0 + 0.62, 0.37, "",
            fontsize=6.5, style="italic", color=GRAY_DARK, ha="center", va="top")

    # Block arrow -> MLP / LogReg probe icon -> Output metrics
    arr_cx = gx0 + 8 * (bw + bgap) + 0.10
    draw_block_arrow(ax, arr_cx, 1.48, arr_cx + 0.28, 1.48,
                     fc=PURPLE_PASTEL, shaft_w=0.08, head_w=0.18, head_len=0.12)

    mlp_x = arr_cx + 0.38
    draw_mlp_icon(ax, mlp_x, 1.50, 0.72, 0.96, layer_sizes=(4, 5, 3, 1), node_r=0.042, fc=PURPLE_PASTEL)
    ax.text(mlp_x + 0.36, 2.08, "Log. reg. / MLP", fontsize=7.5, fontweight="bold",
            color=PURPLE_DARK, ha="center", va="bottom")
    ax.text(mlp_x + 0.36, 0.92, "ROC-AUC", fontsize=7.0, fontweight="bold",
            color=INK, ha="center", va="top", linespacing=1.18)
    ax.text(mlp_x + 0.36, 0.54, "ALS · TIC", fontsize=6.4,
            color=GRAY_DARK, ha="center", va="top", linespacing=1.22)

    # PANEL d (Bottom-right): Blind Morphological Atlas & Transfer
    ax.text(7.62, 2.52, "d", fontsize=15, fontweight="bold", color=INK, ha="left", va="top")
    ax.text(7.90, 2.49, "Morphological atlas", fontsize=9.8, fontweight="bold", color=INK, ha="left", va="top")

    # 1. Real atlas: E3 UMAP, Spectral-A substates coloured by dominant condition, 12 strongest partial-OT moves
    Y, lab, P, files, cond, dist = atlas_ot()
    Kn = P.shape[0]
    node_col = [COND_COLOR[d] for d in dominant_condition()]
    ax_um = fig.add_axes([7.66 / W, 0.5 / H, 1.42 / W, 1.6 / H], zorder=4)
    ax_um.set_facecolor(WHITE)
    o = np.random.default_rng(0).permutation(len(Y))
    ax_um.scatter(Y[o, 0], Y[o, 1], s=0.8, c=np.array(node_col)[lab[o] - 1], alpha=0.35, linewidths=0, rasterized=True)
    cen = np.array([np.median(Y[lab == k], axis=0) for k in range(1, Kn + 1)])
    size = np.array([(lab == k).sum() for k in range(1, Kn + 1)])
    Poff = P.copy()
    np.fill_diagonal(Poff, 0)
    thr = np.sort(Poff.ravel())[::-1][11]
    for i, j in zip(*np.where(Poff >= thr)):
        ax_um.add_patch(FancyArrowPatch(cen[i], cen[j], arrowstyle="-|>", mutation_scale=7, lw=0.3 + 8 * Poff[i, j],
                                        color="#333333", alpha=0.75, connectionstyle="arc3,rad=0.25",
                                        shrinkA=6, shrinkB=6, zorder=4))
    ax_um.scatter(cen[:, 0], cen[:, 1], s=22 + size / 6, c=node_col, edgecolors="white", linewidths=0.8, zorder=5)
    for k, _, _, _ in MONTAGE:
        ax_um.annotate(f"S{k}", cen[k - 1], xytext=(6, 3), textcoords="offset points", fontsize=6.8,
                       fontweight="bold", color=INK, zorder=7,
                       bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85))
    ax_um.set_xticks([])
    ax_um.set_yticks([])
    for sp in ["top", "right", "bottom", "left"]:
        ax_um.spines[sp].set_visible(False)
    ax.text(8.37, 2.13, f"Substates + OT graph ({ATLAS_BATCH})", fontsize=7.3, fontweight="bold",
            color=INK, ha="center", va="bottom")
    ax.text(8.37, 0.45, r"$K$ by max $Q$ (no labels)",
            fontsize=6.5, color=GRAY_DARK, ha="center", va="top", linespacing=1.2)

    # 2. Substate crops (genotype x treatment), from the E3 montage of the per-batch atlas (atlas_batch_E3_montage.png)
    mx0, my0, sz, g = 9.3, 0.92, 0.42, 0.06
    ax.text(mx0 + sz + g / 2, 2.13, "Substate crops", fontsize=7.3, fontweight="bold", color=INK, ha="center",
            va="bottom")
    for c_i, trt in enumerate(["untreated", "TIC high"]):
        ax.text(mx0 + c_i * (sz + g) + sz / 2, my0 + 2 * sz + g + 0.03, trt, fontsize=6.5, ha="center", va="bottom")
    for r_i, geno in enumerate(["CTRL", "VCP"]):
        ax.text(mx0 - 0.04, my0 + (1 - r_i) * (sz + g) + sz / 2, geno, fontsize=6.5, ha="right", va="center",
                rotation=90)
    imgs = shared_scale([crop_image(ranked_crop(k, r, lab, files, dist)) for k, r, _, _ in MONTAGE])
    for (k, r, geno, trt), img in zip(MONTAGE, imgs):
        r_i, c_i = ["CTRL", "VCP"].index(geno), ["untreated", "TIC high"].index(trt)
        x0, y0 = mx0 + c_i * (sz + g), my0 + (1 - r_i) * (sz + g)
        ax.imshow(img, extent=[x0, x0 + sz, y0, y0 + sz], zorder=4)
        ax.add_patch(mpatches.Rectangle((x0, y0), sz, sz, fc="none", ec=node_col[k - 1], lw=1.6, zorder=5))
        ax.text(x0 + 0.03, y0 + 0.03, f"S{k}", fontsize=6.0, color="white", fontweight="bold", zorder=6)
    ax.text(mx0 + sz + g / 2, 0.45, "", fontsize=6.5, color=GRAY_DARK,
            ha="center", va="top", linespacing=1.2)

    # 3. Frozen E1 atlas transferred to the other batches (per-batch z; real Mantel p and zero-shot ALS AUC)
    gen = pd.read_csv(REPO / "results/atlas_per_batch/si_simclr_spectral_a/transfer/atlas_transfer_summary.csv")
    gen = gen[gen["norm"] == "per_batch_z"].set_index("batch")
    draw_block_arrow(ax, 10.22, 1.38, 10.36, 1.38, fc=BLUE_PASTEL, shaft_w=0.07, head_w=0.16, head_len=0.11)
    tx0, tw = 10.39, 0.99
    ax.text(tx0 + tw / 2.0, 2.13, "E1 transfer", fontsize=7.3, fontweight="bold", color=BLUE_MAIN, ha="center",
            va="bottom")
    for b_lbl, yb, fc_b in [("E2", 1.66, BLUE_SOFT), ("E3", 1.22, BLUE_PASTEL), ("E4", 0.78, "#B9D5EE")]:
        r_ = gen.loc[b_lbl]
        p_txt = f"{r_['ot_mantel_p']:.4f}" if r_["ot_mantel_p"] < 0.001 else f"{r_['ot_mantel_p']:.3f}"
        ax.add_patch(FancyBboxPatch((tx0, yb), tw, 0.36, boxstyle="round,pad=0.0,rounding_size=0.05",
                                    fc=fc_b, ec=INK, lw=0.85, zorder=4))
        ax.text(tx0 + tw / 2.0, yb + 0.25, f"E1 → {b_lbl}", fontsize=7.0, fontweight="bold", color=INK,
                ha="center", va="center", zorder=5)
        ax.text(tx0 + tw / 2.0, yb + 0.1, f"p = {p_txt} · AUC {r_['zeroshot_ALS_AUC']:.2f}", fontsize=6.2,
                color=INK, ha="center", va="center", zorder=5)
    ax.text(tx0 + tw / 2.0, 0.45, "Mantel p · zero-shot AUC", fontsize=6.5, color=GRAY_DARK,
            ha="center", va="top", linespacing=1.2)

    # Export clean vector PDF + 300-DPI PNG (figures4papers export policy)
    pdf_out = OUT_DIR / "fig_pipeline.pdf"
    png_out = OUT_DIR / "fig_pipeline.png"
    fig.savefig(pdf_out, bbox_inches="tight", pad_inches=0.04, dpi=300, facecolor=WHITE)
    fig.savefig(png_out, bbox_inches="tight", pad_inches=0.04, dpi=300, facecolor=WHITE)
    plt.close(fig)
    print(f"Saved {pdf_out} and {png_out}")


if __name__ == "__main__":
    make_pipeline()
