#!/usr/bin/env python3
"""Earlier one-row pipeline figure (data -> SI-SimCLR -> evaluation -> atlas).
Usage: python ml-project/figures/plot_pipeline.py [--out path/without/extension]"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]

# figures4papers palette
PALETTE = {
    "blue_main": "#0F4D92", "blue_secondary": "#3775BA", "blue_light": "#C9DBEF",
    "green_3": "#8BCF8B", "red_1": "#F6CFCB", "red_strong": "#B64342",
    "neutral": "#CFCECE", "grey": "#767676", "dark": "#272727",
    "highlight": "#FFD700", "highlight_edge": "#B8860B", "teal": "#42949E", "violet": "#9A4D8E",
}
CLUSTER_COLORS = ["#0F4D92", "#8BCF8B", "#B64342", "#42949E", "#9A4D8E", "#3775BA",
                  "#E9A6A1", "#C9A400", "#767676", "#EA84DD", "#4D4D4D"]

FOV = dict(experiment="E1", plate="P1", row=6, col=3, fov=8)  # VCP untreated, 16 crops
ANCHOR_CROP = 6                                               # row 2, col 2 of the 4x4 grid
VARIANTS = "same-plate negatives · NNCLR"                      # pairing variants shown in panel b

W, Y0, YT = 6.7, 0.28, 2.31  # inches: full text width of the report (A4, 2 cm margins); drawn y-range
H = YT - Y0
FS, FS_TITLE, FS_SMALL = 7.0, 8.5, 6.5


def apply_style():
    plt.rcParams.update({
        "font.family": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": FS,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Liberation Sans",
        "mathtext.it": "Liberation Sans:italic",
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })


def fov_mosaic():
    ann = pd.read_csv(REPO_ROOT / "data" / "annotations_processed_crops.csv")
    sel = ann
    for k, v in FOV.items():
        sel = sel[sel[k] == v]
    assert len(sel) == 16, f"FOV {FOV} has {len(sel)} crops, expected 16"
    tiles = {}
    for _, r in sel.iterrows():
        tiles[int(r["crop"])] = np.array(Image.open(REPO_ROOT / "data" / "processed_crops" / "images" / r["img_code"]))
    s = tiles[1].shape[0]
    m = np.zeros((4 * s, 4 * s, 3), np.uint8)
    for c, t in tiles.items():
        i, j = divmod(c - 1, 4)
        m[i * s:(i + 1) * s, j * s:(j + 1) * s] = t
    return m


def atlas_e1(cache=HERE / "cache" / "pipeline_atlas_E1.npz"):
    if cache.exists():
        d = np.load(cache)
        return d["Y"], d["labels"]
    sys.path.insert(0, str(REPO_ROOT / "ml-project" / "analysis"))
    from run_atlas import load_e1_embeddings_blind, laplacian_eigenvectors, spectral_from_eigvecs, MIN_DIST, UMAP_SEED
    from umap import UMAP
    X, _ = load_e1_embeddings_blind()
    reducer = UMAP(n_neighbors=15, min_dist=MIN_DIST, n_components=2, random_state=UMAP_SEED)
    Y = reducer.fit_transform(X)
    A = reducer.graph_.tocsr().astype(np.float64)
    A.setdiag(0.0)
    A.eliminate_zeros()
    _, vecs = laplacian_eigenvectors(A)
    labels = spectral_from_eigvecs(vecs, K=11)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, Y=Y, labels=labels)
    return Y, labels


def tag(ax, x, y, text, kind):
    """Rounded label: kind='free' (selected without labels) or 'labels' (evaluation only)."""
    fc, ec = (PALETTE["highlight"], PALETTE["highlight_edge"]) if kind == "free" else (PALETTE["red_1"], PALETTE["red_strong"])
    ax.text(x, y, text, ha="center", va="center", fontsize=FS_SMALL, color=PALETTE["dark"],
            bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.08", fc=fc, ec=ec, lw=0.7,
                      alpha=0.9 if kind == "labels" else 0.55))


def title(ax, x, y, letter, text):
    ax.text(x, y, letter, ha="left", va="baseline", fontsize=FS_TITLE, fontweight="bold", color=PALETTE["blue_main"])
    ax.text(x + 0.14, y, text, ha="left", va="baseline", fontsize=FS_TITLE, fontweight="bold", color=PALETTE["dark"])


def arrow(ax, x0, x1, y, color=PALETTE["grey"], lw=1.2, ms=8):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=ms, lw=lw, color=color))


def lines(ax, x, y, rows, dy=0.125, ha="center"):
    for i, r in enumerate(rows):
        ax.text(x, y - i * dy, r, ha=ha, va="top", fontsize=FS, color=PALETTE["dark"])


def add_image_axes(fig, x, y, w, h):
    a = fig.add_axes([x / W, (y - Y0) / H, w / W, h / H])
    a.set_axis_off()
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "fig_pipeline"))
    args = ap.parse_args()
    apply_style()

    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(Y0, YT)
    ax.set_axis_off()
    y_title, y_mid = 2.17, 1.42

    # a: data
    title(ax, 0.04, y_title, "a", "Data")
    m = fov_mosaic()
    ia = add_image_axes(fig, 0.12, 0.92, 1.0, 1.0)
    ia.imshow(m, interpolation="lanczos")
    s = m.shape[0] / 4
    for k in range(1, 4):
        ia.axhline(k * s - 0.5, color="white", lw=0.6)
        ia.axvline(k * s - 0.5, color="white", lw=0.6)
    box = dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.75)
    ia.text(0.03, 0.03, "GFAP", transform=ia.transAxes, color="#7CFC7C", fontsize=FS_SMALL, fontweight="bold", bbox=box)
    ia.text(0.97, 0.03, "DAPI", transform=ia.transAxes, color="#8FBFFF", fontsize=FS_SMALL, fontweight="bold",
            ha="right", bbox=box)
    lines(ax, 0.62, 0.8, ["FOV → 4×4 crops", "19,326 crops · 128 wells", "4 batches · 6 plates",
                          "CTRL / VCP × 3 treatments"])

    arrow(ax, 1.2, 1.42, y_mid)

    # b: SI-SimCLR pre-training
    title(ax, 1.48, y_title, "b", "SI-SimCLR pre-training")
    g0x, g0y, cs = 1.52, 1.12, 0.15  # 4x4 grid schematic
    ar, ac = divmod(ANCHOR_CROP - 1, 4)
    for c in range(16):
        i, j = divmod(c, 4)
        is_anchor = (i, j) == (ar, ac)
        is_pos = max(abs(i - ar), abs(j - ac)) == 1
        fc = PALETTE["blue_main"] if is_anchor else (PALETTE["blue_light"] if is_pos else "white")
        ax.add_patch(Rectangle((g0x + j * cs, g0y + (3 - i) * cs), cs, cs, fc=fc, ec=PALETTE["grey"], lw=0.5))
    ax.text(g0x + 2 * cs, g0y - 0.06, "anchor + 8 adjacent\npositives", ha="center", va="top",
            fontsize=FS_SMALL, color=PALETTE["dark"], linespacing=1.1)

    arrow(ax, 2.15, 2.28, y_mid, color=PALETTE["dark"], lw=0.9, ms=6)
    ex, ew = 2.3, 0.34  # encoder trapezoid (shared weights for both views)
    ax.add_patch(Polygon([[ex, y_mid - 0.25], [ex, y_mid + 0.25], [ex + ew, y_mid + 0.14], [ex + ew, y_mid - 0.14]],
                         closed=True, fc=PALETTE["blue_secondary"], ec=PALETTE["blue_main"], lw=0.8))
    ax.text(ex + ew / 2, y_mid, r"$f_\theta$", ha="center", va="center", fontsize=FS_TITLE, color="white")
    arrow(ax, ex + ew + 0.02, ex + ew + 0.15, y_mid, color=PALETTE["dark"], lw=0.9, ms=6)
    ax.text(ex + ew + 0.36, y_mid + 0.05, "NT-Xent", ha="center", va="center", fontsize=FS, color=PALETTE["dark"])
    ax.text(ex + ew + 0.36, y_mid - 0.1, r"$\tau = 0.1$", ha="center", va="center", fontsize=FS_SMALL,
            color=PALETTE["dark"])
    lines(ax, 2.33, 0.8, ["ResNet-18 · ConvNeXt-Pico · ViT-S/8", VARIANTS])
    tag(ax, 2.33, 0.42, r"$\tau$ chosen by RankMe", "free")

    arrow(ax, 3.24, 3.44, y_mid)

    # c: evaluation
    title(ax, 3.48, y_title, "c", "Evaluation")
    units = ["wells", "clones", "patients", "batches"]
    bx, bw, gap = 3.5, 0.29, 0.07
    for k, u in enumerate(units):
        h = 0.2 + 0.16 * k
        x = bx + k * (bw + gap)
        ax.add_patch(Rectangle((x, 1.12), bw, h, fc=PALETTE["blue_main"], alpha=0.3 + 0.23 * k, ec="none"))
        ax.text(x + bw / 2, 1.07, u, ha="center", va="top", fontsize=FS_SMALL, color=PALETTE["dark"])
    x_end = bx + 4 * bw + 3 * gap
    ax.text(bx, 1.93, "held-out unit", ha="left", va="center", fontsize=FS_SMALL, color=PALETTE["grey"])
    ax.add_patch(FancyArrowPatch((x_end - 0.45, 1.93), (x_end, 1.93), arrowstyle="-|>",
                                 mutation_scale=6, lw=0.8, color=PALETTE["grey"]))
    ax.text(x_end - 0.45, 1.98, "stricter", ha="left", va="bottom", fontsize=FS_SMALL, color=PALETTE["grey"])
    lines(ax, 4.16, 0.8, ["ROC-AUC (ALS, TIC) · well ARI", "vs. 7 baseline encoders"])
    tag(ax, 4.16, 0.42, "labels: evaluation only", "labels")

    arrow(ax, 4.92, 5.12, y_mid)

    # d: morphological atlas
    title(ax, 5.16, y_title, "d", "Morphological atlas")
    Y, lab = atlas_e1()
    idd = add_image_axes(fig, 5.36, 0.9, 1.05, 1.05)
    rng = np.random.default_rng(0)
    order = rng.permutation(len(Y))
    idd.scatter(Y[order, 0], Y[order, 1], s=0.5, c=np.array(CLUSTER_COLORS)[lab[order]], linewidths=0, rasterized=True)
    lines(ax, 5.9, 0.8, ["UMAP graph → spectral", "per batch · E1 transfer"])
    tag(ax, 5.9, 0.42, "K chosen by modularity", "free")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".pdf", ".png"):
        fig.savefig(out.with_suffix(ext), dpi=300)
    print(f"saved {out}.pdf / .png")


if __name__ == "__main__":
    main()
