#!/usr/bin/env python3
"""E1 clustering-method figures of the report appendix, redrawn from the saved CSVs of run_atlas.py / run_atlas_convnext.py
and sized for a 7 in wide column: four-method curves (fig_clustering_methods{,_convnext}), Laplacian eigenspectra
(fig_eigenspectra{,_convnext}) and UMAP neighbourhood-size panels (fig_clustering_scale_{own,own_bsnn,fixed_bsnn}).
Usage: python ml-project/figures/plot_clustering_appendix.py [--out-dir DIR]"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "results"
MODELS = [("", RES / "atlas_construction", "", (6.44, 3.05)),  # ResNet-18: included at 0.92\textwidth
          ("_convnext", RES / "atlas_construction_convnext", "cn_", (7.0, 3.3))]
K_UMAP = [15, 50, 100, 150, 200, 300, 600]
LAB_K = 12
METHODS = {"UMAP-KMeans": ("UMAP–K-means", "#1f77b4"), "UMAP-SNN": ("UMAP–SNN", "#ff7f0e"),
           "Spectral-A": ("Spectral-A", "#2ca02c"), "UMAP-Spectral-B": ("UMAP–Spectral-B", "#d62728")}
OWN = [("sil_euc_own", "Silhouette, 2-D UMAP (own $k$)"), ("sil_affB_own", "Affinity silhouette (own $k$)"),
       ("modularity_A_own", "Modularity $Q$ on $A$ (own $k$)")]
REF = [("sil_euc_ref15", "Silhouette, 2-D UMAP ($k$ = 15)"), ("sil_affB_ref15", "Affinity silhouette ($k$ = 15)"),
       ("modularity_A_ref15", "Modularity $Q$ on $A$ ($k$ = 15)")]
SCALE_FIGS = [("fig_clustering_scale", REF, ["UMAP-KMeans", "Spectral-A"], None),  # included at 0.92\textwidth
              ("fig_clustering_scale_own", OWN, ["UMAP-KMeans", "Spectral-A"], "a"),
              ("fig_clustering_scale_own_bsnn", OWN, ["UMAP-Spectral-B", "UMAP-SNN"], "b"),
              ("fig_clustering_scale_fixed_bsnn", REF, ["UMAP-Spectral-B", "UMAP-SNN"], "c")]

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
                     "mathtext.bf": "Liberation Sans:bold", "mathtext.cal": "Liberation Sans",
                     "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "pdf.fonttype": 42})


def style(ax):
    ax.grid(True, alpha=0.25, lw=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save(fig, out_dir, name):
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("saved", out_dir / f"{name}.pdf")


def lab_line(ax):
    ax.axvline(LAB_K, color="gray", ls=":", lw=1.0)


def plot_methods(df, out_dir, name, figsize):
    d15 = df[(df["k_umap"] == 15) & (df["K"] <= 20)]
    panels = [("sil_euc_own", "Silhouette, 2-D UMAP", "Silhouette"),
              ("sil_affB_own", "Affinity silhouette, $\\Delta^B = 1 - B$", "Affinity silhouette"),
              ("modularity_A_own", "Weighted modularity $Q$ on $A$", "Modularity $Q$"),
              ("sil_orig512", "Silhouette, 512-d embedding", "Silhouette (512-d)")]
    fig, axes = plt.subplots(2, 2, figsize=figsize, sharex=True)
    for ax, (col, title, ylabel) in zip(axes.flat, panels):
        for m, (lbl, c) in METHODS.items():
            sub = d15[d15["method"] == m].sort_values("K")
            if m == "UMAP-SNN":
                ax.scatter(sub["K"], sub[col], color=c, s=11, edgecolor="black", lw=0.3, zorder=4, label=lbl)
                agg = sub.groupby("K")[col].mean()
                ax.plot(agg.index, agg.values, color=c, lw=0.9, ls="--", alpha=0.8)
            else:
                ax.plot(sub["K"], sub[col], marker="o", ms=2.8, lw=1.3, color=c, label=lbl)
        lab_line(ax)
        ax.set_title(title, fontweight="bold", pad=3)
        ax.set_ylabel(ylabel)
        ax.set_xlim(1.5, 20.5)
        ax.set_xticks(range(2, 21, 2))
        style(ax)
    for ax in axes[1]:
        ax.set_xlabel("Number of clusters $K$")
    h, l = axes[0, 0].get_legend_handles_labels()
    h.append(Line2D([0], [0], color="gray", ls=":", lw=1.0))
    l.append(f"lab $K$ = {LAB_K}")
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.0), columnspacing=1.5)
    fig.subplots_adjust(left=0.085, right=0.99, top=1 - 0.4 / figsize[1], bottom=0.38 / figsize[1], hspace=0.36, wspace=0.22)
    save(fig, out_dir, name)


def plot_eigenspectra(eig, out_dir, name, width):
    cols = plt.cm.viridis(np.linspace(0.05, 0.92, len(K_UMAP)))
    fig, axes = plt.subplots(1, 2, figsize=(width, 2.2))
    for ax, mat, title in zip(axes, ["A", "B"], ["Input graph $A$", "Output affinity $B$"]):
        for c, k in zip(cols, K_UMAP):
            sub = eig[(eig["matrix"] == mat) & (eig["k_umap"] == k)].sort_values("eig_idx")
            ax.plot(sub["eig_idx"], sub["eigval_L"], marker="o", ms=2.2, lw=1.1, color=c, label=f"$k$ = {k}")
        ax.set_title(title, fontweight="bold", pad=3)
        ax.set_xlabel("Eigenvalue index $i$ (1 = trivial)")
        ax.set_ylabel("$\\lambda_i(L)$")
        style(ax)
    axes[1].legend(frameon=False, ncol=2, loc="lower right", handlelength=1.6, columnspacing=1.0)
    fig.subplots_adjust(left=0.5 / width, right=0.99, top=0.9, bottom=0.18, wspace=0.22)
    save(fig, out_dir, name)


def plot_scale(df, out_dir, name, cols, methods, letter, legend, width=7.0):
    cmap = plt.cm.viridis(np.linspace(0.05, 0.92, len(K_UMAP)))
    h_in = 2.62 if legend else 2.42
    fig, axes = plt.subplots(2, 3, figsize=(width, h_in), sharex=True)
    for r, m in enumerate(methods):
        sub_m = df[(df["method"] == m) & (df["K"] <= 20)]
        for c, (mcol, title) in enumerate(cols):
            ax = axes[r, c]
            for col_k, k in zip(cmap, K_UMAP):
                sub = sub_m[sub_m["k_umap"] == k]
                if sub.empty:
                    continue
                agg = sub.groupby("K")[mcol].mean().sort_index()
                ax.plot(agg.index, agg.values, marker="o", ms=2.6 if k == 15 else 1.8, lw=1.6 if k == 15 else 0.9,
                        color=col_k, label=f"$k$ = {k}", zorder=3 if k == 15 else 2)
            lab_line(ax)
            ax.set_xlim(1.5, 20.5)
            ax.set_xticks(range(2, 21, 2))
            if r == 0:
                ax.set_title(title, fontweight="bold", pad=3)
            if c == 0:
                ax.set_ylabel(METHODS[m][0], fontweight="bold")
            if r == 1:
                ax.set_xlabel("Number of clusters $K$", labelpad=1)
            style(ax)
    top_in = 0.42 if legend else 0.22
    fig.subplots_adjust(left=0.6 / width, right=0.99, top=1 - top_in / h_in, bottom=0.36 / h_in, hspace=0.22, wspace=0.25)
    if letter:
        fig.text(0.005, 1 - (top_in - 0.02) / h_in, letter, fontsize=8, fontweight="bold", ha="left", va="bottom")
    if legend:
        h, l = axes[0, 0].get_legend_handles_labels()
        h.append(Line2D([0], [0], color="gray", ls=":", lw=1.0))
        l.append(f"lab $K$ = {LAB_K}")
        fig.legend(h, l, loc="upper center", ncol=8, frameon=False, bbox_to_anchor=(0.5, 1.0), columnspacing=1.3)
    save(fig, out_dir, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(RES / "atlas_construction" / "appendix_figures"))
    out_dir = Path(ap.parse_args().out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for suffix, d, prefix, size in MODELS:
        df = pd.read_csv(d / f"{prefix}atlas_e1_clustering_metrics.csv")
        plot_methods(df, out_dir, f"fig_clustering_methods{suffix}", size)
        plot_eigenspectra(pd.read_csv(d / f"{prefix}atlas_e1_eigenspectra.csv"), out_dir, f"fig_eigenspectra{suffix}",
                          7.0 if suffix else 5.6)  # ResNet-18: included at 0.8\textwidth
    df = pd.read_csv(MODELS[0][1] / "atlas_e1_clustering_metrics.csv")
    for i, (name, cols, methods, letter) in enumerate(SCALE_FIGS):
        plot_scale(df, out_dir, name, cols, methods, letter, legend=i <= 1, width=7.0 if letter else 6.44)


if __name__ == "__main__":
    main()
