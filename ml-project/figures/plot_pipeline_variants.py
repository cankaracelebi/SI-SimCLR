#!/usr/bin/env python3
"""Three layout variants of the pipeline figure; its helpers are reused by plot_pipeline_main.py.
Usage: python ml-project/figures/plot_pipeline_variants.py --variant a|b|c --out DIR"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle, ConnectionPatch
import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

PAL = {
    "blue": "#0F4D92", "blue2": "#3775BA", "blue_l": "#C9DBEF", "blue_ll": "#EEF3F9", "blue_e": "#D3E0EF",
    "teal": "#42949E", "green": "#8BCF8B",
    "red": "#B64342", "red_l": "#F6CFCB", "red_ll": "#FBEFEE", "red_e": "#EFD3D0",
    "gold": "#FFD700", "gold_d": "#B8860B", "gold_l": "#FFE680", "gold_ll": "#FFF9E6", "gold_e": "#F0E2B2",
    "grey": "#767676", "grey_l": "#CFCECE", "grey_ll": "#F5F6F8", "grey_e": "#E2E4E8", "dark": "#272727",
}
CLUSTER = ["#0F4D92", "#8BCF8B", "#B64342", "#42949E", "#9A4D8E", "#3775BA",
           "#E9A6A1", "#C9A400", "#767676", "#EA84DD", "#4D4D4D"]
BLUES = LinearSegmentedColormap.from_list("blues", ["#FFFFFF", PAL["blue_l"], PAL["blue2"], PAL["blue"]])

FOV = dict(experiment="E1", plate="P1", row=6, col=3, fov=8)  # VCP untreated, all 16 crops present
ANCHOR, POSITIVE = 6, 7                                        # crop ids in the 4x4 grid (1..16)
W = 6.69                                                        # full text width (A4, 2 cm margins)
FS, FS_S, FS_XS, FS_T = 7.2, 6.6, 6.0, 8.0


# style and data
def style():
    plt.rcParams.update({
        "font.family": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": FS, "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans",
        "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold",
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2, "ytick.major.size": 2,
        "xtick.labelsize": FS_XS, "ytick.labelsize": FS_XS, "pdf.fonttype": 42, "svg.fonttype": "none",
    })


def crops():
    ann = pd.read_csv(REPO / "data" / "annotations_processed_crops.csv")
    for k, v in FOV.items():
        ann = ann[ann[k] == v]
    assert len(ann) == 16, f"FOV {FOV}: {len(ann)} crops"
    return {int(r["crop"]): np.array(Image.open(REPO / "data" / "processed_crops" / "images" / r["img_code"]))
            for _, r in ann.iterrows()}


def mosaic(tiles):
    s = tiles[1].shape[0]
    m = np.zeros((4 * s, 4 * s, 3), np.uint8)
    for c, t in tiles.items():
        i, j = divmod(c - 1, 4)
        m[i * s:(i + 1) * s, j * s:(j + 1) * s] = t
    return m, s


def rankme_curve():
    d = pd.read_csv(REPO / "results" / "representation_quality" / "temperature_rankme_aggregate.csv").sort_values("tau")
    return d["tau"].values, d["mean_rankme"].values, d["min_batch_rankme"].values, d["max_batch_rankme"].values


def modularity_curve():
    d = pd.read_csv(REPO / "results" / "atlas_construction" / "atlas_e1_clustering_metrics.csv")
    d = d[(d["k_umap"] == 15) & (d["method"] == "Spectral-A")]
    q = d.groupby("param_K")["modularity_A_own"].max().sort_index()
    return q.index.values, q.values


def atlas(cache=HERE / "cache" / "pipeline_atlas_E1.npz"):
    if not cache.exists():  # same computation as plot_pipeline.py / run_atlas.py
        sys.path.insert(0, str(REPO / "ml-project" / "analysis"))
        from run_atlas import load_e1_embeddings_blind, laplacian_eigenvectors, spectral_from_eigvecs, MIN_DIST, UMAP_SEED
        from umap import UMAP
        X, _ = load_e1_embeddings_blind()
        red = UMAP(n_neighbors=15, min_dist=MIN_DIST, n_components=2, random_state=UMAP_SEED)
        Y = red.fit_transform(X)
        A = red.graph_.tocsr().astype(np.float64)
        A.setdiag(0.0)
        A.eliminate_zeros()
        lab = spectral_from_eigvecs(laplacian_eigenvectors(A)[1], K=11)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, Y=Y, labels=lab)
    d = np.load(cache)
    return d["Y"], d["labels"]


# drawing primitives
class Canvas:
    def __init__(self, H):
        self.H = H
        self.fig = plt.figure(figsize=(W, H))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(0, H)
        self.ax.set_axis_off()

    def inset(self, x, y, w, h, off=True):
        a = self.fig.add_axes([x / W, y / self.H, w / W, h / self.H])
        if off:
            a.set_axis_off()
        return a

    def panel(self, x, y, w, h, letter, title, tone="blue", fs=FS_T):
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                         fc=PAL[f"{tone}_ll"], ec=PAL[f"{tone}_e"], lw=0.7, zorder=0))
        t = self.ax.text(x + 0.08, y + h - 0.075, letter, fontsize=fs, fontweight="bold", color=PAL["blue"],
                         va="top", ha="left")
        self.ax.text(x + 0.08 + 0.12, y + h - 0.075, title, fontsize=fs, fontweight="bold", color=PAL["dark"],
                     va="top", ha="left")
        return t

    def text(self, x, y, s, fs=FS, color=None, **kw):
        kw.setdefault("ha", "center")
        kw.setdefault("va", "center")
        return self.ax.text(x, y, s, fontsize=fs, color=color or PAL["dark"], **kw)

    def arrow(self, p0, p1, color=None, lw=0.9, ms=6, style="-|>", ls="-", rad=0.0, z=3):
        self.ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, lw=lw, ls=ls,
                                          color=color or PAL["dark"], shrinkA=0, shrinkB=0,
                                          connectionstyle=f"arc3,rad={rad}", zorder=z))

    def block_arrow(self, x0, x1, y, h=0.11, color=None):
        """Wide, light stage-to-stage arrow."""
        self.ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle=f"simple,head_width={h * 72 * 0.9:.0f},"
                                          f"head_length={h * 72 * 0.55:.0f},tail_width={h * 72 * 0.38:.0f}",
                                          mutation_scale=1, lw=0, color=color or PAL["grey_l"], zorder=1))

    def badge(self, x, y, s, kind, ha="center", fs=FS_XS):
        fc, ec = {"free": (PAL["gold_l"], PAL["gold_d"]), "eval": (PAL["red_l"], PAL["red"])}[kind]
        self.ax.text(x, y, s, fontsize=fs, ha=ha, va="center", color=PAL["dark"], zorder=6,
                     bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.06", fc=fc, ec=ec, lw=0.6))

    def trapezoid(self, x, yc, w, h_in, h_out, label, fc=None, ec=None, fs=FS, tc="white"):
        self.ax.add_patch(Polygon([[x, yc - h_in / 2], [x, yc + h_in / 2], [x + w, yc + h_out / 2],
                                   [x + w, yc - h_out / 2]], closed=True, fc=fc or PAL["blue2"],
                                  ec=ec or PAL["blue"], lw=0.7, zorder=3))
        self.text(x + w / 2, yc, label, fs=fs, color=tc, zorder=4)

    def vector(self, x, yc, n=4, c=0.06, color=PAL["blue2"], seed=0):
        rng = np.random.default_rng(seed)
        for k in range(n):
            self.ax.add_patch(Rectangle((x, yc - n * c / 2 + k * c), c, c, fc=color, alpha=0.35 + 0.6 * rng.random(),
                                        ec="white", lw=0.5, zorder=3))

    def thumb(self, img, x, y, s, color, label=None, label_side="top", fs=FS_S):
        a = self.inset(x, y, s, s, off=False)
        a.imshow(img, interpolation="lanczos")
        a.set_xticks([])
        a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(True)
            sp.set_color(color)
            sp.set_linewidth(1.4)
        if label:
            if label_side == "top":
                self.text(x + s / 2, y + s + 0.065, label, fs=fs)
            elif label_side == "left":
                self.text(x - 0.05, y + s / 2, label, fs=fs, ha="right")
        return a

    def fov(self, tiles, x, y, s, show_neighbours=True, labels=True):
        m, cs = mosaic(tiles)
        a = self.inset(x, y, s, s)
        a.imshow(m, interpolation="lanczos")
        for k in range(1, 4):
            a.axhline(k * cs - 0.5, color="white", lw=0.5, alpha=0.9)
            a.axvline(k * cs - 0.5, color="white", lw=0.5, alpha=0.9)
        ai, aj = divmod(ANCHOR - 1, 4)
        pi, pj = divmod(POSITIVE - 1, 4)
        if show_neighbours:
            for i in range(4):
                for j in range(4):
                    if max(abs(i - ai), abs(j - aj)) == 1 and (i, j) != (pi, pj):
                        a.add_patch(Rectangle((j * cs + 4, i * cs + 4), cs - 8, cs - 8, fill=False,
                                              ec=PAL["teal"], lw=0.6, ls=(0, (2, 1.5))))
        a.add_patch(Rectangle((aj * cs + 3, ai * cs + 3), cs - 6, cs - 6, fill=False, ec="#5FA8FF", lw=1.5))
        a.add_patch(Rectangle((pj * cs + 3, pi * cs + 3), cs - 6, cs - 6, fill=False, ec="#5FD3C6", lw=1.5))
        if labels:
            box = dict(boxstyle="round,pad=0.12", fc="black", ec="none", alpha=0.7)
            a.text(0.03, 0.03, "GFAP", transform=a.transAxes, color="#7CFC7C", fontsize=FS_XS, fontweight="bold", bbox=box)
            a.text(0.97, 0.03, "DAPI", transform=a.transAxes, color="#8FBFFF", fontsize=FS_XS, fontweight="bold",
                   ha="right", bbox=box)
        return a, m, cs

    def simmatrix(self, x, y, s, n=5, seed=3, labels=True):
        rng = np.random.default_rng(seed)
        M = 0.08 + 0.22 * rng.random((n, n))
        np.fill_diagonal(M, 0.92)
        a = self.inset(x, y, s, s)
        a.pcolormesh(M[::-1], cmap=BLUES, vmin=0, vmax=1, edgecolors="white", linewidth=0.6)
        a.set_aspect("equal")
        if labels:
            self.text(x - 0.05, y + s / 2, r"$z_i$", fs=FS_S, ha="right")
            self.text(x + s / 2, y + s + 0.06, r"$z_j^{+}$", fs=FS_S)
        return a

    def zmatrix(self, x, y, w, h, seed=5):
        rng = np.random.default_rng(seed)
        Z = rng.normal(size=(9, 7))
        Z = (Z + np.roll(Z, 1, axis=0)) / 2
        a = self.inset(x, y, w, h)
        a.pcolormesh(Z, cmap=LinearSegmentedColormap.from_list("bwr", [PAL["red"], "#FFFFFF", PAL["blue"]]),
                     vmin=-1.6, vmax=1.6, edgecolors="white", linewidth=0.5)
        return a

    def split_ladder(self, x0, x1, y_top, dy=0.19, label_x=None, numbers=None, fs=FS_S, legend_y=None):
        """16 wells = 2 batches x 2 patients x 2 clones x 2 wells; held-out set grows with each level."""
        gw, gc, gp, gb = 0.006, 0.02, 0.034, 0.06
        cell = (x1 - x0 - 8 * gw - 4 * (gc - gw) - 2 * (gp - gc) - (gb - gp) - 7 * gw) / 16
        xs, x = [], x0
        for b in range(2):
            for p in range(2):
                for c in range(2):
                    for w in range(2):
                        xs.append(x)
                        x += cell + gw
                    x += gc - gw
                x += gp - gc
            x += gb - gp
        x_end = xs[-1] + cell
        rows = [("wells", [0]), ("cell lines", [0, 1]), ("patients", [0, 1, 2, 3]), ("batches", list(range(8)))]
        for r, (name, held) in enumerate(rows):
            y = y_top - r * dy
            for k, xx in enumerate(xs):
                test = k in held
                self.ax.add_patch(Rectangle((xx, y), cell, cell, fc=PAL["red"] if test else PAL["blue_l"],
                                            ec="none", zorder=3))
            self.text(label_x if label_x is not None else x0 - 0.06, y + cell / 2, name, fs=fs, ha="right")
            if numbers:
                self.text(x_end + 0.05, y + cell / 2, numbers[r], fs=fs, ha="left", color=PAL["blue"],
                          fontweight="bold")
        if legend_y is not None:
            lx = x0
            for lab, col in [("train", PAL["blue_l"]), ("held out", PAL["red"])]:
                self.ax.add_patch(Rectangle((lx, legend_y), cell, cell, fc=col, ec="none"))
                t = self.text(lx + cell + 0.03, legend_y + cell / 2, lab, fs=FS_XS, ha="left")
                lx += 0.45
        return x_end, cell

    def mini_curve(self, x, y, w, h, xs, ys, sel, xlabel, ylabel, logx=False, band=None, yticks=None,
                   xticks=None, xticklabels=None, sel_label=None):
        a = self.inset(x, y, w, h, off=False)
        a.patch.set_alpha(0)
        if band is not None:
            a.fill_between(xs, band[0], band[1], color=PAL["blue2"], alpha=0.15, lw=0)
        a.plot(xs, ys, color=PAL["blue"], lw=1.0, marker="o", ms=1.8, zorder=3)
        ysel = ys[np.argmin(np.abs(np.asarray(xs, float) - sel))]
        a.axvline(sel, color=PAL["gold_d"], lw=0.6, ls=(0, (2, 1.5)), zorder=2)
        a.plot([sel], [ysel], marker="*", ms=7.5, color=PAL["gold"], mec=PAL["gold_d"], mew=0.6, zorder=5)
        if logx:
            a.set_xscale("log")
        if xticks is not None:
            a.set_xticks(xticks)
            a.set_xticklabels(xticklabels or [str(t) for t in xticks])
            a.minorticks_off()
        if yticks is not None:
            a.set_yticks(yticks)
        y0, y1 = np.nanmin(ys if band is None else band[0]), np.nanmax(ys if band is None else band[1])
        a.set_ylim(y0 - 0.05 * (y1 - y0), y1 + 0.3 * (y1 - y0))
        a.set_xlabel(xlabel, fontsize=FS_S, labelpad=1)
        a.set_ylabel(ylabel, fontsize=FS_S, labelpad=1.5)
        a.tick_params(pad=1)
        if sel_label:
            a.annotate(sel_label, (sel, ysel), xytext=(5, 2), textcoords="offset points", fontsize=FS_S,
                       color=PAL["gold_d"], fontweight="bold", va="bottom")
        return a

    def umap(self, x, y, w, h, s=0.35):
        Y, lab = atlas()
        a = self.inset(x, y, w, h)
        o = np.random.default_rng(0).permutation(len(Y))
        a.scatter(Y[o, 0], Y[o, 1], s=s, c=np.array(CLUSTER)[lab[o]], linewidths=0, rasterized=True)
        return a

    def save(self, out):
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        for ext in (".pdf", ".png"):
            self.fig.savefig(out.with_suffix(ext), dpi=300)
        plt.close(self.fig)


def legend_row(c, y, x=None):
    """Colour key shared by all variants."""
    x = W / 2 if x is None else x
    c.badge(x - 0.08, y, "selected without labels", "free", ha="right")
    c.badge(x + 0.08, y, "labels used only for evaluation", "eval", ha="left")


# variant A: one row, five stages
def rankme_inset(c, x, y, w, h):
    t, r, lo, hi = rankme_curve()
    return c.mini_curve(x, y, w, h, t, r, 0.1, r"temperature $\tau$", "RankMe", logx=True, band=(lo, hi),
                        xticks=[1e-3, 1e-1, 3], xticklabels=["0.001", "0.1", "3"], yticks=[100, 200],
                        sel_label=r"$\tau^*$")


def modularity_inset(c, x, y, w, h):
    K, Q = modularity_curve()
    return c.mini_curve(x, y, w, h, K, Q, 11, r"clusters $K$", r"modularity $Q$", xticks=[2, 10, 20],
                        yticks=[0.5, 0.7], sel_label=r"$K^*$")


def variant_a(out):
    tiles = crops()
    c = Canvas(H=2.22)
    top, bot = 2.2, 0.26
    h = top - bot
    ws = [1.0, 1.62, 1.22, 1.4, 1.0]
    gap = (W - sum(ws)) / 4
    xs = list(np.cumsum([0] + [w + gap for w in ws[:-1]]))
    c.panel(xs[0], bot, ws[0], h, "a", "Data")
    c.panel(xs[1], bot, ws[1], h, "b", "SI-SimCLR pre-training")
    c.panel(xs[2], bot, ws[2], h, "c", "Label-free selection", tone="gold")
    c.panel(xs[3], bot, ws[3], h, "d", "Generalization", tone="red")
    c.panel(xs[4], bot, ws[4], h, "e", "Atlas", tone="gold")
    for k in range(4):
        c.block_arrow(xs[k] + ws[k] - 0.03, xs[k + 1] + 0.07, 1.2, h=0.09)

    # a: data
    x0 = xs[0]
    c.fov(tiles, x0 + 0.08, 0.84, 0.86)
    c.text(x0 + 0.51, 0.66, "anchor + adjacent crops", fs=FS_XS)
    c.text(x0 + 0.51, 0.51, "19,326 crops", fs=FS_XS, color=PAL["grey"])
    c.text(x0 + 0.51, 0.39, "4 batches · 128 wells", fs=FS_XS, color=PAL["grey"])

    # b: training
    x0 = xs[1]
    ym_hi, ym_lo, s = 1.45, 0.83, 0.36
    c.thumb(tiles[ANCHOR], x0 + 0.08, ym_hi - s / 2, s, "#5FA8FF", r"$x_i$", "top")
    c.thumb(tiles[POSITIVE], x0 + 0.08, ym_lo - s / 2, s, "#5FD3C6", r"$x_j^{+}$", "top")
    for yc in (ym_hi, ym_lo):
        c.arrow((x0 + 0.47, yc), (x0 + 0.56, yc))
        c.trapezoid(x0 + 0.58, yc, 0.32, 0.34, 0.2, r"$f_\theta$")
        c.arrow((x0 + 0.92, yc), (x0 + 1.0, yc))
        c.vector(x0 + 1.02, yc, n=4, c=0.055, seed=int(yc * 10))
    c.text(x0 + 0.74, (ym_hi + ym_lo) / 2, "shared", fs=FS_XS, color=PAL["grey"])
    c.arrow((x0 + 1.1, ym_hi), (x0 + 1.2, 1.2), rad=-0.25)
    c.arrow((x0 + 1.1, ym_lo), (x0 + 1.2, 1.06), rad=0.25)
    c.simmatrix(x0 + 1.22, 0.92, 0.38, labels=False)
    c.text(x0 + 1.41, 0.8, r"NT-Xent ($\tau$)", fs=FS_XS)
    c.text(x0 + ws[1] / 2, 0.42, "ResNet-18 · ConvNeXt-Pico · ViT-S/8", fs=FS_XS, color=PAL["grey"])

    # c: label-free selection
    x0 = xs[2]
    rankme_inset(c, x0 + 0.33, 1.27, 0.8, 0.56)
    modularity_inset(c, x0 + 0.33, 0.5, 0.8, 0.46)

    # d: generalization ladder
    x0 = xs[3]
    c.text(x0 + 0.08, 1.88, "held-out unit", fs=FS_XS, color=PAL["grey"], ha="left")
    c.split_ladder(x0 + 0.47, x0 + ws[3] - 0.08, 1.6, dy=0.22, fs=FS_XS, label_x=x0 + 0.42, legend_y=0.58)
    c.text(x0 + ws[3] / 2, 0.4, "ROC-AUC per well", fs=FS_XS, color=PAL["grey"])

    # e: atlas
    x0 = xs[4]
    c.umap(x0 + 0.05, 0.72, 0.93, 1.05)
    c.text(x0 + ws[4] / 2, 0.55, r"spectral, $K^*$ = 11", fs=FS_XS)
    c.text(x0 + ws[4] / 2, 0.4, "rebuilt per batch", fs=FS_XS, color=PAL["grey"])

    legend_row(c, 0.1)
    c.save(out)


# variant B: hub and spoke
def variant_b(out):
    tiles = crops()
    c = Canvas(H=3.12)
    r1y, r1h = 1.72, 1.38
    c.panel(0.0, r1y, W, r1h, "a", "Self-supervised pre-training (SI-SimCLR)")
    fa, m, cs = c.fov(tiles, 0.12, r1y + 0.1, 0.98)
    s = 0.38
    yi, yj = r1y + 0.66, r1y + 0.1
    xa = c.thumb(tiles[ANCHOR], 1.45, yi, s, "#5FA8FF", r"anchor $x_i$", "top")
    xp = c.thumb(tiles[POSITIVE], 1.45, yj, s, "#5FD3C6", r"adjacent $x_j^{+}$", "top")
    ai, aj = divmod(ANCHOR - 1, 4)
    pi, pj = divmod(POSITIVE - 1, 4)
    for (i, j), tgt, col in [((ai, aj), xa, "#5FA8FF"), ((pi, pj), xp, "#5FD3C6")]:
        c.fig.add_artist(ConnectionPatch(xyA=((j + 1) * cs, (i + 0.5) * cs), coordsA=fa.transData, xyB=(0, 0.5),
                                         coordsB=tgt.transAxes, color=col, lw=0.8, ls=(0, (2, 1.5))))
    for yc in (yi + s / 2, yj + s / 2):
        c.arrow((1.88, yc), (2.06, yc))
        c.text(1.97, yc + 0.08, "aug.", fs=FS_XS, color=PAL["grey"])
        c.trapezoid(2.08, yc, 0.5, 0.36, 0.22, r"encoder $f_\theta$", fs=FS_S)
        c.arrow((2.6, yc), (2.69, yc))
        c.vector(2.71, yc, n=4, c=0.055, seed=int(yc * 7))
        c.text(2.74, yc - 0.16, r"$h$", fs=FS_XS)
        c.arrow((2.79, yc), (2.88, yc))
        c.trapezoid(2.9, yc, 0.24, 0.22, 0.14, r"$g_\phi$", fc=PAL["grey_l"], ec=PAL["grey"], fs=FS_S, tc=PAL["dark"])
        c.arrow((3.16, yc), (3.25, yc))
        c.vector(3.27, yc, n=3, c=0.055, color=PAL["red"], seed=int(yc * 5))
        c.text(3.3, yc - 0.13, r"$z$", fs=FS_XS)
    c.text(2.33, (yi + yj + s) / 2, "shared weights", fs=FS_XS, color=PAL["grey"])
    c.arrow((3.36, yi + s / 2), (3.52, r1y + 0.72), rad=-0.25)
    c.arrow((3.36, yj + s / 2), (3.52, r1y + 0.42), rad=0.25)
    c.simmatrix(3.62, r1y + 0.36, 0.56)
    c.text(3.9, r1y + 0.22, r"NT-Xent: pull $x_i$, $x_j^+$ together,", fs=FS_XS)
    c.text(3.9, r1y + 0.1, "push other crops apart", fs=FS_XS)
    c.block_arrow(4.4, 4.94, r1y + 0.55, h=0.1)
    c.zmatrix(5.02, r1y + 0.2, 0.5, 0.62)
    c.text(5.27, r1y + 0.95, r"embeddings $Z$", fs=FS_S)
    c.text(6.1, r1y + 0.86, "ResNet-18", fs=FS_XS, color=PAL["blue"], fontweight="bold")
    c.text(6.1, r1y + 0.73, "ConvNeXt-Pico", fs=FS_XS, color=PAL["blue"], fontweight="bold")
    c.text(6.1, r1y + 0.6, "ViT-S/8", fs=FS_XS, color=PAL["blue"], fontweight="bold")
    c.text(6.1, r1y + 0.42, "vs. 7 baseline", fs=FS_XS, color=PAL["grey"])
    c.text(6.1, r1y + 0.3, "encoders", fs=FS_XS, color=PAL["grey"])

    # row 2: three analyses fed by Z, connected by an orthogonal bus
    r2y, r2h = 0.28, 1.32
    ws = [2.13, 2.13, 2.13]
    gap = (W - sum(ws)) / 2
    xs = [0.0, ws[0] + gap, ws[0] + ws[1] + 2 * gap]
    c.panel(xs[0], r2y, ws[0], r2h, "b", "Label-free model selection", tone="gold")
    c.panel(xs[1], r2y, ws[1], r2h, "c", "Held-out generalization", tone="red")
    c.panel(xs[2], r2y, ws[2], r2h, "d", "Morphological atlas", tone="gold")
    ybus, zx = r2y + r2h + 0.06, 5.27
    centers = [x + w / 2 for x, w in zip(xs, ws)]
    c.ax.plot([zx, zx], [r1y + 0.2, ybus], color=PAL["grey"], lw=0.8, zorder=2)
    c.ax.plot([centers[0], centers[-1]], [ybus, ybus], color=PAL["grey"], lw=0.8, zorder=2)
    for cx in centers:
        c.arrow((cx, ybus), (cx, r2y + r2h + 0.005), color=PAL["grey"], lw=0.8, ms=5)
    x0 = xs[0]
    rankme_inset(c, x0 + 0.32, r2y + 0.3, 0.72, 0.7)
    modularity_inset(c, x0 + 1.33, r2y + 0.3, 0.72, 0.7)
    x0 = xs[1]
    c.text(x0 + 0.1, r2y + 1.05, "held-out unit", fs=FS_XS, color=PAL["grey"], ha="left")
    c.split_ladder(x0 + 0.62, x0 + ws[1] - 0.12, r2y + 0.84, dy=0.18, fs=FS_XS, label_x=x0 + 0.56)
    c.ax.add_patch(Rectangle((x0 + 0.62, r2y + 0.13), 0.05, 0.05, fc=PAL["blue_l"], ec="none"))
    c.text(x0 + 0.7, r2y + 0.155, "train", fs=FS_XS, ha="left")
    c.ax.add_patch(Rectangle((x0 + 1.05, r2y + 0.13), 0.05, 0.05, fc=PAL["red"], ec="none"))
    c.text(x0 + 1.13, r2y + 0.155, "held out (AUC)", fs=FS_XS, ha="left")
    x0 = xs[2]
    c.umap(x0 + 0.06, r2y + 0.06, 0.98, 1.05)
    for i, ln in enumerate(["spectral clustering", "of the UMAP graph", r"$K$ by modularity", "rebuilt per batch",
                            r"E1 atlas $\rightarrow$ E2–E4"]):
        c.text(x0 + 1.1, r2y + 0.98 - i * 0.16 - (0.04 if i >= 2 else 0), ln, fs=FS_XS, ha="left")
    legend_row(c, 0.1)
    c.save(out)


# variant C: question-driven teaser
def variant_c(out):
    tiles = crops()
    c = Canvas(H=2.35)
    bot, top = 0.26, 2.32
    h = top - bot
    wl, wq = 1.32, [1.6, 1.85, 1.6]
    c.panel(0.0, bot, wl, h, "a", "SI-SimCLR")
    c.fov(tiles, 0.13, 1.12, 0.8, labels=False)
    c.text(0.53, 1.02, "adjacent crops = positives", fs=FS_XS)
    c.arrow((0.53, 0.94), (0.53, 0.84))
    c.trapezoid(0.2, 0.68, 0.48, 0.28, 0.17, r"$f_\theta$")
    c.arrow((0.7, 0.68), (0.82, 0.68))
    c.zmatrix(0.85, 0.47, 0.38, 0.42)
    c.text(1.04, 0.39, r"$Z$", fs=FS_S)
    gap = (W - wl - sum(wq)) / 3
    xs = [wl + gap, wl + 2 * gap + wq[0], wl + 3 * gap + wq[0] + wq[1]]
    heads = [("b", "Q1", "Can selection avoid labels?", "gold"),
             ("c", "Q2", "Does it hold on unseen", "red"),
             ("d", "Q3", "Does the atlas replicate", "gold")]
    sub = ["", "patients and batches?", "in every batch?"]
    for x, w, (letter, q, l1, tone), l2 in zip(xs, wq, heads, sub):
        c.panel(x, bot, w, h, letter, q, tone=tone)
        c.text(x + 0.08, top - 0.27, l1, fs=FS_S, ha="left", va="top")
        if l2:
            c.text(x + 0.08, top - 0.39, l2, fs=FS_S, ha="left", va="top")
    c.block_arrow(wl - 0.03, xs[0] + 0.06, 1.3, h=0.08)
    rankme_inset(c, xs[0] + 0.34, 0.86, 1.12, 0.66)
    c.text(xs[0] + wq[0] / 2, 0.42, r"$\tau^*$ = 0.1, the original choice", fs=FS_XS)
    x0, w = xs[1], wq[1]
    c.text(x0 + w - 0.08, 1.8, "ALS AUC", fs=FS_XS, color=PAL["blue"], ha="right")
    c.split_ladder(x0 + 0.5, x0 + w - 0.36, 1.55, dy=0.22, fs=FS_XS, label_x=x0 + 0.45,
                   numbers=["0.90", "0.77", "0.76", "0.68"])
    c.text(x0 + w / 2, 0.42, "well-level splits are optimistic", fs=FS_XS)
    x0, w = xs[2], wq[2]
    c.umap(x0 + 0.06, 0.62, 0.95, 1.08)
    for i, (b, k) in enumerate([("E1", 11), ("E2", 7), ("E3", 10), ("E4", 14)]):
        c.text(x0 + 1.07, 1.48 - i * 0.17, rf"{b}: $K$ = {k}", fs=FS_XS, ha="left")
    c.text(x0 + w / 2, 0.42, r"E1 atlas transfers (Mantel $p\leq$ 0.038)", fs=FS_XS)
    legend_row(c, 0.1)
    c.save(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["a", "b", "c"], required=True)
    ap.add_argument("--out", default=str(HERE))
    args = ap.parse_args()
    style()
    {"a": variant_a, "b": variant_b, "c": variant_c}[args.variant](Path(args.out) / f"fig_pipeline_{args.variant}")
    print("saved", Path(args.out) / f"fig_pipeline_{args.variant}.pdf")
