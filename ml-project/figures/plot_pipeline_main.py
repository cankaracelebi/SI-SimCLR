#!/usr/bin/env python3
"""Report Fig. 1: compact pipeline overview (a training, b label-free selection, c splits, d E3 atlas + OT graph).
Usage: python ml-project/figures/plot_pipeline_main.py [--out path/without/extension]"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon
import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))
from plot_pipeline_variants import Canvas, PAL, W, rankme_curve, modularity_curve, style  # noqa: E402

# palette of make_pipeline_figure.py (figures4papers semantic colours)
BLUE_MAIN, BLUE_SEC, BLUE_PASTEL, BLUE_SOFT = "#0F4D92", "#3775BA", "#CFE2F3", "#E4EFFA"
GREEN_PASTEL, GREEN_DARK = "#D9EAD3", "#2E6B3E"
RED_MID, RED_STRONG = "#E9A6A1", "#B64342"
AMBER_PASTEL, PURPLE_PASTEL, GRAY_FILL, GRAY_DARK, INK = "#FCE8B2", "#E2D5EE", "#E5E7EB", "#4D4D4D", "#1A1A1A"
FS, FS_S, FS_XS, FS_T = 7.2, 6.6, 6.0, 8.0

OT_DIR = REPO / "results" / "atlas_per_batch" / "si_simclr_spectral_a"
ATLAS_BATCH = "E3"
# montage = crops of atlas_batch_E3_montage.png (per-batch atlas, report III-E): (substate, rank by distance to its centroid,
# genotype, treatment); dominant condition in E3: S4 99%, S1 96%, S2 75%, S9 91%
MONTAGE = [(4, 1, "CTRL", "untreated"), (1, 3, "CTRL", "TIC high"),
           (2, 1, "VCP", "untreated"), (9, 3, "VCP", "TIC high")]
COND_COLOR = {"CTRL_untreated": "#7FA7D6", "CTRL_A1 low": BLUE_SEC, "CTRL_A1 high": BLUE_MAIN,
              "VCP_untreated": "#E9A6A1", "VCP_A1 low": "#D9827E", "VCP_A1 high": RED_STRONG}


# helpers (from make_pipeline_figure.py)
def block_arrow(ax, x0, y0, x1, y1, fc=BLUE_PASTEL, ec=INK, lw=0.6, shaft_w=0.045, head_w=0.1, head_len=0.07, z=4):
    dx, dy = x1 - x0, y1 - y0
    L = np.hypot(dx, dy)
    ux, uy = dx / L, dy / L
    px, py = -uy, ux
    hl = min(head_len, L * 0.48)
    sl, hw, sw = L - hl, head_w / 2, shaft_w / 2
    pts = [(x0 + px * sw, y0 + py * sw), (x0 + ux * sl + px * sw, y0 + uy * sl + py * sw),
           (x0 + ux * sl + px * hw, y0 + uy * sl + py * hw), (x1, y1),
           (x0 + ux * sl - px * hw, y0 + uy * sl - py * hw), (x0 + ux * sl - px * sw, y0 + uy * sl - py * sw),
           (x0 - px * sw, y0 - py * sw)]
    ax.add_patch(Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=lw, joinstyle="miter", zorder=z))


def trapezoid(ax, x, yc, w, h_l, h_r, fc, label=None, fs=FS, lw=0.7, z=4):
    ax.add_patch(Polygon([(x, yc - h_l / 2), (x + w, yc - h_r / 2), (x + w, yc + h_r / 2), (x, yc + h_l / 2)],
                         closed=True, facecolor=fc, edgecolor=INK, linewidth=lw, zorder=z))
    if label:
        ax.text(x + w / 2, yc, label, fontsize=fs, ha="center", va="center", color=INK, zorder=z + 1)


def vector_bar(ax, x, yc, w, h, fc, segments=5, z=4):
    y0 = yc - h / 2
    ax.add_patch(mpatches.Rectangle((x, y0), w, h, facecolor=fc, edgecolor=INK, linewidth=0.6, zorder=z))
    for i in range(1, segments):
        ax.plot([x, x + w], [y0 + i * h / segments] * 2, color=INK, lw=0.3, alpha=0.45, zorder=z + 1)


def brace(ax, x0, x1, y, depth=0.035, color=INK):
    xm = (x0 + x1) / 2
    ax.plot([x0, x0, x1, x1], [y + depth, y, y, y + depth], color=color, lw=0.6, zorder=5)
    ax.plot([xm, xm], [y, y - depth * 0.8], color=color, lw=0.6, zorder=5)


def mlp_icon(ax, x0, yc, w, h, layers=(4, 5, 3, 1), r=0.028, fc=PURPLE_PASTEL):
    xs = np.linspace(x0, x0 + w, len(layers))
    pts = [[(xs[i], y) for y in ([yc] if n == 1 else np.linspace(yc - h / 2 * (0.95 if n >= 4 else 0.65),
                                                                  yc + h / 2 * (0.95 if n >= 4 else 0.65), n))]
           for i, n in enumerate(layers)]
    for a, b in zip(pts[:-1], pts[1:]):
        for (x1, y1) in a:
            for (x2, y2) in b:
                ax.plot([x1, x2], [y1, y2], color="#555555", lw=0.35, alpha=0.7, zorder=4)
    for layer in pts:
        for (x, y) in layer:
            ax.add_patch(Circle((x, y), r, facecolor=fc, edgecolor=INK, lw=0.5, zorder=5))


# data
def fov_and_pair(fov_key="E1_P1_26_F4"):
    """Same FOV and adjacent pair as make_pipeline_figure.py, at full crop resolution."""
    df = pd.read_csv(REPO / "data" / "crop16_EF_2405.csv")
    sub = df[df["experiment"] == "E1"].copy()
    sub["fov_key"] = sub["plate"].astype(str) + "_" + sub["well"].astype(str) + "_F" + sub["fov"].astype(str)
    rows = sub[sub["fov_key"] == fov_key].sort_values("crop")
    tiles = {}
    for _, r in rows.iterrows():
        arr = np.asarray(Image.open(REPO / "data" / "processed_crops" / "images" / f"{r['file_name']}.tif"), np.float32)
        arr = np.clip(arr * 242.0 / max(np.percentile(arr, 99.3), 60.0), 0, 255).astype(np.uint8)
        tiles[divmod(int(r["crop"]) - 1, 4)] = arr
    s, pad = tiles[(0, 0)].shape[0], 8
    canvas = np.full((4 * s + 3 * pad, 4 * s + 3 * pad, 3), 255, np.uint8)
    for (i, j), t in tiles.items():
        canvas[i * (s + pad):i * (s + pad) + s, j * (s + pad):j * (s + pad) + s] = t
    return canvas, tiles[(1, 1)], tiles[(1, 2)]


def atlas_ot(batch=ATLAS_BATCH):
    """UMAP layout of one batch, Spectral-A substates (1..K) matching the saved OT run, and per-crop file, condition and
    distance to its substate centroid (embedding space), used to pick the montage examples."""
    cache = HERE / "cache" / f"atlas_{batch}_ot.npz"
    if not cache.exists():
        from umap import UMAP
        from sklearn.cluster import KMeans
        sys.path.insert(0, str(REPO / "ml-project" / "analysis"))
        from analyze_3_3_ot import normalized_laplacian_eigvecs
        from utils.embeddings_registry import load_annotations, load_embedding
        ann = load_annotations()
        X_all = load_embedding(ann, "si_simclr", scale=True)
        mask = (ann["experiment"] == batch).values
        X, df = X_all[mask], ann.loc[mask].reset_index(drop=True)
        P = pd.read_csv(OT_DIR / batch / "transition_matrix.csv", index_col=0).values
        K = P.shape[0]
        red = UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=0)
        Y = red.fit_transform(X)
        A = red.graph_.tocsr().astype(np.float64)
        A.setdiag(0.0)
        A.eliminate_zeros()
        _, vecs = normalized_laplacian_eigvecs(A, k_max=max(16, K + 2))
        U = vecs[:, :K] / np.maximum(np.linalg.norm(vecs[:, :K], axis=1, keepdims=True), 1e-12)
        lab = KMeans(n_clusters=K, n_init=20, random_state=0).fit_predict(U) + 1
        ref = pd.read_csv(OT_DIR / f"atlas_batch_{batch}_substate_composition.csv").sort_values("substate")["n_cells"].values
        assert np.array_equal(np.bincount(lab)[1:], ref), "substates do not match the saved OT run"
        col = "img_code" if "img_code" in df.columns else "file_name"
        dist = np.zeros(len(lab))
        for k in range(1, K + 1):
            idx = np.where(lab == k)[0]
            dist[idx] = np.sqrt(((X[idx] - X[idx].mean(0)) ** 2).sum(1))
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, Y=Y, labels=lab, P=P, files=np.array(df[col].astype(str).tolist(), dtype="U"),
                 cond=np.array(df["mut_cond"].astype(str).tolist(), dtype="U"), dist=dist)
    d = np.load(cache)
    return d["Y"], d["labels"], d["P"], d["files"], d["cond"], d["dist"]


def ranked_crop(k, rank, lab, files, dist):
    """Crop of substate k at a given rank of distance to its centroid (1 = closest), as in the slides' montage."""
    idx = np.where(lab == k)[0]
    return files[idx[np.argsort(dist[idx])][rank - 1]]


def dominant_condition(batch=ATLAS_BATCH):
    comp = pd.read_csv(OT_DIR / f"atlas_batch_{batch}_substate_composition.csv").sort_values("substate")
    return comp["top_mut_cond"].str.split(" \\(").str[0].tolist()


def crop_image(name):
    name = Path(name).name
    p = REPO / "data" / "processed_crops" / "images" / (name if name.endswith(".tif") else name + ".tif")
    return np.asarray(Image.open(p), np.float32)


def shared_scale(arrays, q=99.3):
    """One display gain for all montage crops (keeps relative GFAP/DAPI intensity between substates)."""
    f = 242.0 / max(np.percentile(np.concatenate([a.ravel() for a in arrays]), q), 60.0)
    return [np.clip(a * f, 0, 255).astype(np.uint8) for a in arrays]


# figure
def title(c, x, y, letter, text, badge=None):
    c.ax.text(x, y, letter, fontsize=FS_T + 1, fontweight="bold", color=INK, ha="left", va="top")
    t = c.ax.text(x + 0.15, y - 0.01, text, fontsize=FS_T, fontweight="bold", color=INK, ha="left", va="top")
    if badge:
        c.fig.canvas.draw()
        bb = t.get_window_extent().transformed(c.ax.transData.inverted())
        c.badge(bb.x1 + 0.08, (bb.y0 + bb.y1) / 2, badge[0], badge[1], ha="left")


def make(out):
    style()
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    c = Canvas(H=3.0)
    ax = c.ax
    y_div = 1.47
    ax.plot([0.05, W - 0.05], [y_div, y_div], color="#E2E8F0", lw=0.7, ls="--", zorder=1)

    # a: SI-SimCLR pre-training
    title(c, 0.02, 2.98, "a", "SI-SimCLR pre-training")
    fov, crop_a, crop_b = fov_and_pair()
    fx, fy, fs_ = 0.08, 1.71, 0.88
    ax.imshow(fov, extent=[fx, fx + fs_, fy, fy + fs_], interpolation="lanczos", zorder=3)
    cell = fs_ / 4
    ax.add_patch(mpatches.Rectangle((fx + cell, fy + 2 * cell), cell, cell, fc="none", ec="#FACC15", lw=1.2, zorder=5))
    ax.add_patch(mpatches.Rectangle((fx + 2 * cell, fy + 2 * cell), cell, cell, fc="none", ec="#38BDF8", lw=1.2, zorder=5))
    cx, cs = 1.22, 0.36
    yt, yb = 2.41, 1.91                                   # centres of the two branches
    for (x_t, col, y_c, img, lab, va, dy) in [(fx + 2 * cell, "#FEF08A", yt, crop_a, r"anchor $x_i$", "bottom", 0.03),
                                             (fx + 3 * cell, "#BAE6FD", yb, crop_b, r"positive $x_j^{+}$", "top", -0.03)]:
        ax.add_patch(Polygon([(x_t, fy + 3 * cell), (cx, y_c + cs / 2), (cx, y_c - cs / 2), (x_t, fy + 2 * cell)],
                             closed=True, facecolor=col, edgecolor="none", alpha=0.35, zorder=2))
        ax.imshow(img, extent=[cx, cx + cs, y_c - cs / 2, y_c + cs / 2], zorder=4)
        ax.add_patch(mpatches.Rectangle((cx, y_c - cs / 2), cs, cs, fc="none",
                                        ec="#D97706" if va == "bottom" else BLUE_SEC, lw=1.0, zorder=5))
        ax.text(cx + cs / 2, y_c + (cs / 2 if va == "bottom" else -cs / 2) + dy, lab, fontsize=FS_S,
                ha="center", va=va, color=INK)
    for y_c, fc, lab in [(yt, AMBER_PASTEL, r"$t_1\!\sim\!\mathcal{T}$"), (yb, BLUE_PASTEL, r"$t_2\!\sim\!\mathcal{T}$")]:
        block_arrow(ax, cx + cs + 0.04, y_c, 1.8, y_c, fc=fc)
        ax.add_patch(FancyBboxPatch((1.82, y_c - 0.09), 0.34, 0.18, boxstyle="round,pad=0,rounding_size=0.04",
                                    fc="white", ec=INK, lw=0.6, zorder=4))
        ax.text(1.99, y_c, lab, fontsize=FS_XS, ha="center", va="center", zorder=5)
        block_arrow(ax, 2.18, y_c, 2.34, y_c, fc=GREEN_PASTEL)
        trapezoid(ax, 2.36, y_c, 0.52, 0.36, 0.2, GREEN_PASTEL, r"$\mathcal{E}_\theta$", fs=FS + 1)
        block_arrow(ax, 2.9, y_c, 3.02, y_c, fc=BLUE_PASTEL)
        vector_bar(ax, 3.04, y_c, 0.07, 0.26, BLUE_PASTEL, segments=6)
        block_arrow(ax, 3.13, y_c, 3.25, y_c, fc=GRAY_FILL)
        trapezoid(ax, 3.27, y_c, 0.3, 0.24, 0.14, GRAY_FILL, r"$g_\phi$", fs=FS_S)
        ax.plot([3.57, 3.67], [y_c, y_c], color=INK, lw=0.7, zorder=4)
        vector_bar(ax, 3.67, y_c, 0.06, 0.2, RED_MID, segments=4)
    ax.text(3.075, yt + 0.16, r"$h_i$", fontsize=FS_S, color=BLUE_MAIN, ha="center", va="bottom")
    ax.text(3.075, yb - 0.16, r"$h_j$", fontsize=FS_S, color=BLUE_MAIN, ha="center", va="top")
    ax.text(2.62, (yt + yb) / 2, "shared", fontsize=FS_XS, color=GREEN_DARK, ha="center", va="center", fontweight="bold")
    brace(ax, 2.36, 2.9, 1.64)
    ax.text(2.63, 1.6, "kept", fontsize=FS_XS, color=BLUE_MAIN, ha="center", va="top", fontweight="bold")
    brace(ax, 3.27, 3.73, 1.64)
    ax.text(3.5, 1.6, "discarded", fontsize=FS_XS, color=GRAY_DARK, ha="center", va="top")

    mx, my, ms = 3.95, 1.91, 0.48                          # NT-Xent similarity matrix
    for y_c, y_in in [(yt, my + ms * 0.72), (yb, my + ms * 0.28)]:
        ax.plot([3.73, 3.83, 3.83, mx - 0.01], [y_c, y_c, y_in, y_in], color=INK, lw=0.6, zorder=4)
    rng = np.random.default_rng(7)
    sim = rng.uniform(0.08, 0.28, size=(6, 6))
    sim = (sim + sim.T) / 2
    np.fill_diagonal(sim, 0.94)
    for k in (0, 2, 4):
        sim[k, k + 1] = sim[k + 1, k] = 0.78
    ax.imshow(sim, extent=[mx, mx + ms, my, my + ms], cmap="Reds", vmin=0, vmax=1, interpolation="nearest", zorder=3)
    ax.add_patch(mpatches.Rectangle((mx, my), ms, ms, fc="none", ec=INK, lw=0.6, zorder=5))
    ax.add_patch(mpatches.Rectangle((mx + ms / 6, my + 5 * ms / 6), ms / 6, ms / 6, fc="none", ec="#FACC15", lw=1.0, zorder=6))
    ax.text(mx + ms / 2, my + ms + 0.04, r"$\mathcal{L}_{\mathrm{NT\text{-}Xent}}(\tau)$", fontsize=FS,
            color=RED_STRONG, ha="center", va="bottom")
    bp_y = 2.85
    ax.plot([mx + ms / 2, mx + ms / 2], [my + ms + 0.19, bp_y], ls="--", color=RED_STRONG, lw=0.7, zorder=5)
    ax.plot([mx + ms / 2, 2.62], [bp_y, bp_y], ls="--", color=RED_STRONG, lw=0.7, zorder=5)
    ax.annotate("", xy=(2.62, yt + 0.19), xytext=(2.62, bp_y),
                arrowprops=dict(arrowstyle="-|>,head_length=0.3,head_width=0.15", ls="--", color=RED_STRONG, lw=0.7))
    ax.text((mx + ms / 2 + 2.62) / 2, bp_y + 0.025, "backprop", fontsize=FS_XS, style="italic", color=RED_STRONG,
            ha="center", va="bottom")

    block_arrow(ax, mx + ms + 0.08, my + ms / 2, 4.8, my + ms / 2, fc=BLUE_PASTEL, shaft_w=0.07, head_w=0.15, head_len=0.1)
    ex, ey, ew, eh = 4.88, 1.77, 0.98, 0.78               # embedding bank
    for off, fc in [(0.05, "#E2E8F0"), (0.025, "#EDF2F7")]:
        ax.add_patch(FancyBboxPatch((ex + off, ey + off), ew, eh, boxstyle="round,pad=0,rounding_size=0.04",
                                    fc=fc, ec="#94A3B8", lw=0.5, zorder=2))
    ax.add_patch(FancyBboxPatch((ex, ey), ew, eh, boxstyle="round,pad=0,rounding_size=0.04", fc=BLUE_SOFT,
                                ec=BLUE_MAIN, lw=0.8, zorder=4))
    ax.text(ex + ew / 2, ey + eh - 0.06, r"embeddings $Z$", fontsize=FS_S, fontweight="bold", color=BLUE_MAIN,
            ha="center", va="top", zorder=5)
    ax.imshow(rng.normal(0, 1, size=(5, 10)), extent=[ex + 0.1, ex + ew - 0.1, ey + 0.12, ey + eh - 0.24],
              cmap="RdBu_r", vmin=-2.2, vmax=2.2, interpolation="nearest", zorder=5)
    for i, s in enumerate(["ResNet-18", "ConvNeXt-Pico", "ViT-S/8"]):
        ax.text(5.98, 2.45 - i * 0.14, s, fontsize=FS_XS, color=BLUE_MAIN, fontweight="bold", ha="left", va="center")
    ax.text(5.98, 1.93, "+ 7 baselines", fontsize=FS_XS, color=GRAY_DARK, ha="left", va="center")

    # b: label-free selection
    title(c, 0.02, 1.42, "b", r"Choosing $\tau$ and $K$", ("no labels", "free"))
    t, r, lo, hi = rankme_curve()
    c.mini_curve(0.34, 0.3, 0.72, 0.8, t, r, 0.1, r"temperature $\tau$", "RankMe", logx=True, band=(lo, hi),
                 xticks=[1e-3, 1e-1, 3], xticklabels=["0.001", "0.1", "3"], yticks=[100, 200], sel_label=r"$\tau^*$")
    K, Q = modularity_curve()
    c.mini_curve(1.43, 0.3, 0.72, 0.8, K, Q, 11, r"clusters $K$", r"modularity $Q$", xticks=[2, 10, 20],
                 yticks=[0.5, 0.7], sel_label=r"$K^*$")
    ax.plot([2.3, 2.3], [0.08, 1.4], color="#E2E8F0", lw=0.7, zorder=1)

    # c: generalization
    title(c, 2.36, 1.42, "c", "Held-out evaluation", ("uses labels", "eval"))
    c.split_ladder(2.88, 3.73, 1.1, dy=0.2, fs=FS_XS, label_x=2.83)
    for lab, col, x in [("train", PAL["blue_l"], 2.88), ("held out", PAL["red"], 3.3)]:
        ax.add_patch(mpatches.Rectangle((x, 0.2), 0.045, 0.045, fc=col, ec="none"))
        ax.text(x + 0.07, 0.222, lab, fontsize=FS_XS, ha="left", va="center")
    block_arrow(ax, 3.8, 0.82, 3.96, 0.82, fc=BLUE_PASTEL)
    mlp_icon(ax, 4.02, 0.82, 0.4, 0.56)
    ax.text(4.22, 1.2, "MLP / log. reg.", fontsize=FS_XS, ha="center", va="bottom", color=INK)
    ax.text(4.22, 0.44, "ALS · TIC", fontsize=FS_XS, ha="center", va="top", color=GRAY_DARK)
    ax.text(4.22, 0.3, "ROC-AUC", fontsize=FS_XS, ha="center", va="top", color=INK, fontweight="bold")
    ax.plot([4.58, 4.58], [0.08, 1.4], color="#E2E8F0", lw=0.7, zorder=1)

    # d: morphological atlas
    title(c, 4.64, 1.42, "d", "Morphological atlas", (r"$K$: no labels", "free"))
    Y, lab, P, files, cond, dist = atlas_ot()
    Kn = P.shape[0]
    node_col = [COND_COLOR[d] for d in dominant_condition()]
    a = c.inset(4.66, 0.06, 1.12, 1.18)
    o = np.random.default_rng(0).permutation(len(Y))
    a.scatter(Y[o, 0], Y[o, 1], s=0.3, c=np.array(node_col)[lab[o] - 1], alpha=0.35, linewidths=0, rasterized=True)
    cen = np.array([np.median(Y[lab == k], axis=0) for k in range(1, Kn + 1)])
    size = np.array([(lab == k).sum() for k in range(1, Kn + 1)])
    Poff = P.copy()
    np.fill_diagonal(Poff, 0)
    thr = np.sort(Poff.ravel())[::-1][11]
    for i, j in zip(*np.where(Poff >= thr)):
        a.add_patch(FancyArrowPatch(cen[i], cen[j], arrowstyle="-|>", mutation_scale=5, lw=0.2 + 6 * Poff[i, j],
                                    color="#333333", alpha=0.75, connectionstyle="arc3,rad=0.25",
                                    shrinkA=4, shrinkB=4, zorder=4))
    a.scatter(cen[:, 0], cen[:, 1], s=10 + size / 12, c=node_col, edgecolors="white", linewidths=0.6, zorder=5)
    for k, _, _, _ in MONTAGE:
        a.annotate(f"S{k}", cen[k - 1], xytext=(5, 2), textcoords="offset points", fontsize=FS_XS,
                   fontweight="bold", color=INK, zorder=7,
                   bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85))
    # montage: genotype x treatment, crops from the E3 montage of the per-batch atlas
    mx0, my0, sz, g = 5.95, 0.12, 0.33, 0.04
    for c_i, trt in enumerate(["untreated", "TIC high"]):
        ax.text(mx0 + c_i * (sz + g) + sz / 2, my0 + 2 * sz + g + 0.04, trt, fontsize=FS_XS, ha="center", va="bottom")
    for r_i, geno in enumerate(["CTRL", "VCP"]):
        ax.text(mx0 - 0.04, my0 + (1 - r_i) * (sz + g) + sz / 2, geno, fontsize=FS_XS, ha="right", va="center",
                rotation=90)
    imgs = shared_scale([crop_image(ranked_crop(k, r, lab, files, dist)) for k, r, _, _ in MONTAGE])
    for (k, r, geno, trt), img in zip(MONTAGE, imgs):
        r_i, c_i = ["CTRL", "VCP"].index(geno), ["untreated", "TIC high"].index(trt)
        x0, y0 = mx0 + c_i * (sz + g), my0 + (1 - r_i) * (sz + g)
        ax.imshow(img, extent=[x0, x0 + sz, y0, y0 + sz], zorder=4)
        ax.add_patch(mpatches.Rectangle((x0, y0), sz, sz, fc="none", ec=node_col[k - 1], lw=1.4, zorder=5))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".pdf", ".png"):
        c.fig.savefig(out.with_suffix(ext), dpi=300)
    print("saved", out.with_suffix(".pdf"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "fig_pipeline_main"))
    make(ap.parse_args().out)
