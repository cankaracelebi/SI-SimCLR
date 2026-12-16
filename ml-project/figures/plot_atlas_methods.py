#!/usr/bin/env python3
"""E1 atlases from the four clustering methods (UMAP k=15) for the lab ResNet-18 and ConvNeXt-Pico, coloured by substate.
Usage: python ml-project/figures/plot_atlas_methods.py [--out path/without/extension]"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import adjusted_rand_score

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "results"
MODELS = [  # (row label, partitions file, K chosen by modularity, SNN run with K closest to it)
    ("ResNet-18 (lab)", RES / "atlas_construction" / "atlas_e1_k15_partitions_and_umap.npz", 11, "k15_UMAP_SNN_ksnn75_tsnn0p7"),
    ("ConvNeXt-Pico", RES / "atlas_construction_convnext" / "cn_atlas_e1_k15_partitions_and_umap.npz", 10, "k15_UMAP_SNN_ksnn175_tsnn0p9"),
]
METHODS = [("UMAP–K-means", "UMAP_KMeans"), ("UMAP–SNN (lab)", None), ("Spectral-A (ours)", "Spectral_A"), ("UMAP–Spectral-B", "Spectral_B")]

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 7, "pdf.fonttype": 42})


def main(out):
    fig, axes = plt.subplots(len(MODELS), len(METHODS), figsize=(7.0, 3.55))
    cmap = plt.get_cmap("tab20")
    for r, (row, path, k_ref, snn_key) in enumerate(MODELS):
        d = np.load(path)
        y = d["Y_15"]
        ref = d[f"k15_Spectral_A_K{k_ref}"]
        for c, (title, key) in enumerate(METHODS):
            lab = d[snn_key] if key is None else d[f"k15_{key}_K{k_ref}"]
            ax = axes[r, c]
            ax.scatter(y[:, 0], y[:, 1], c=[cmap(int(v) % 20) for v in lab], s=0.6, linewidths=0, rasterized=True)
            k = len(np.unique(lab[lab >= 0]))
            note = f"K = {k}" if key == "Spectral_A" else f"K = {k},  ARI = {adjusted_rand_score(ref, lab):.2f}"
            ax.text(0.02, 0.02, note, transform=ax.transAxes, fontsize=6.5, va="bottom",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_linewidth(0.5); s.set_color("#888888")
            if r == 0:
                ax.set_title(title, fontsize=7.5, fontweight="bold" if key == "Spectral_A" else "normal")
            if c == 0:
                ax.set_ylabel(row, fontsize=7.5)
    fig.tight_layout(pad=0.3, w_pad=0.4, h_pad=0.4)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".pdf", ".png"):
        fig.savefig(out.with_suffix(ext), dpi=300)
    print("saved", out.with_suffix(".pdf"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RES / "atlas_construction" / "atlas_e1_methods_umaps"))
    main(ap.parse_args().out)
