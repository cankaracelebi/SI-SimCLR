#!/usr/bin/env python3
"""
Dedicated Fig 2B Batch ARI visualization comparing SI-SimCLR ConvNeXt-Pico (scratch)
and SI-SimCLR ViT-S/8 (scratch) against all paper + added baselines.

Outputs:
  - results/si_simclr_backbones/eval/batch_ari_comparison.png
  - results/si_simclr_backbones/eval/batch_ari_comparison.pdf
"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils.mypalette import pairing_strategy_palette

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

OUT_DIR = REPO_ROOT / "results" / "si_simclr_backbones" / "eval"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    df_grid = pd.read_csv(OUT_DIR / "fig2b_batch_ari.csv")

    conv_best = float(df_grid.loc[df_grid["model"] == "SI-SimCLR (ConvNeXt)", "ari"].max())
    vits_best = float(df_grid.loc[df_grid["model"] == "SI-SimCLR (ViT-S/8)", "ari"].max())

    # Exact paper order from fig2bc_ari_plot.ipynb + new scratch backbones at right
    order = [
        "Hand-\ncrafted",
        "uniDINO",
        "CellPaint\nSSL",
        "Pretrained\nViT-S",
        "Pretrained\nResNet18",
        "Pretrained\nResNet50",
        "SimCLR",
        "SI-SimCLR\nResNet18",
        "SI-SimCLR\nConvNeXt",
        "SI-SimCLR\nViT-S/8",
    ]
    ari_vals = {
        "Hand-\ncrafted": 0.080,
        "uniDINO": 0.106,
        "CellPaint\nSSL": 0.038,
        "Pretrained\nViT-S": 0.204,
        "Pretrained\nResNet18": 0.145,
        "Pretrained\nResNet50": 0.164,
        "SimCLR": 0.120,
        "SI-SimCLR\nResNet18": 0.379,
        "SI-SimCLR\nConvNeXt": conv_best,
        "SI-SimCLR\nViT-S/8": vits_best,
    }
    palette = {
        "Hand-\ncrafted": pairing_strategy_palette["Hand-crafted"],
        "uniDINO": pairing_strategy_palette["uniDINO"],
        "CellPaint\nSSL": pairing_strategy_palette["CellPaint SSL"],
        "Pretrained\nViT-S": "#f0b6d4",
        "Pretrained\nResNet18": pairing_strategy_palette["Pretrained\nResNet18"],
        "Pretrained\nResNet50": "#a8467f",
        "SimCLR": pairing_strategy_palette["Standard SimCLR"],
        "SI-SimCLR\nResNet18": pairing_strategy_palette["SI SimCLR"],
        "SI-SimCLR\nConvNeXt": "#1f77b4",
        "SI-SimCLR\nViT-S/8": "#ff7f0e",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8), gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.24})

    # ===== Panel A: Fig 2B Batch ARI Barplot (Paper Style) =====
    x = np.arange(len(order))
    vals = [ari_vals[m] for m in order]
    cols = [palette[m] for m in order]
    bars = ax1.bar(x, vals, color=cols, edgecolor="black", linewidth=0.8, width=0.68, zorder=3)

    ax1.axhline(0.379, color=palette["SI-SimCLR\nResNet18"], ls="--", lw=1.3, alpha=0.85, zorder=2,
                label="Original SI-SimCLR (ResNet18) = 0.379")

    for i, (m, v) in enumerate(zip(order, vals)):
        is_conv = "ConvNeXt" in m
        ax1.text(i, v + 0.008, f"{v:.3f}", ha="center", va="bottom",
                 fontsize=9.2, fontweight="bold" if is_conv else "normal",
                 color="#1f77b4" if is_conv else "#222222")

    ax1.set_xticks(x)
    ax1.set_xticklabels(order, fontsize=9.2, rotation=28, ha="right")
    for lbl in ax1.get_xticklabels():
        if "ConvNeXt" in lbl.get_text():
            lbl.set_color("#1f77b4")
            lbl.set_fontweight("bold")
        elif "ViT-S/8" in lbl.get_text():
            lbl.set_color("#d96b00")
            lbl.set_fontweight("bold")

    ax1.set_ylim(0, 0.44)
    ax1.set_ylabel("Batch ARI (lower = less batch effect)", fontsize=11)
    ax1.set_title("A. Fig 2B: Batch ARI Across Models (Max over 14 UMAP Settings, K=4)",
                  fontsize=11.5, fontweight="bold", loc="left", pad=12)
    ax1.grid(axis="y", alpha=0.3, zorder=0)
    ax1.legend(frameon=False, loc="upper left", fontsize=9.5)

    # ===== Panel B: UMAP Hyperparameter Sensitivity (All 14 Settings) =====
    nns = [15, 50, 100, 150, 200, 300, 600]
    x_nn = np.arange(len(nns))

    styles = [
        ("SI-SimCLR (ConvNeXt)", 0.001, "#1f77b4", "-", "o", "ConvNeXt (min_dist=0.001)"),
        ("SI-SimCLR (ConvNeXt)", 0.1,   "#1f77b4", "--", "s", "ConvNeXt (min_dist=0.1)"),
        ("SI-SimCLR (ViT-S/8)",  0.001, "#ff7f0e", "-", "^", "ViT-S/8 (min_dist=0.001)"),
        ("SI-SimCLR (ViT-S/8)",  0.1,   "#ff7f0e", "--", "D", "ViT-S/8 (min_dist=0.1)"),
    ]
    for model, md, col, ls, mk, lbl in styles:
        sub = df_grid[(df_grid["model"] == model) & (np.isclose(df_grid["min_dist"], md))].set_index("n_neighbors")
        ys = [float(sub.loc[nn, "ari"]) for nn in nns]
        ax2.plot(x_nn, ys, color=col, ls=ls, marker=mk, lw=2.0, markersize=6.5, alpha=0.9, label=lbl)

    ax2.axhline(0.379, color=palette["SI-SimCLR\nResNet18"], ls=":", lw=1.6,
                label="SI-SimCLR ResNet18 max (0.379)")

    conv_mean = float(df_grid.loc[df_grid["model"] == "SI-SimCLR (ConvNeXt)", "ari"].mean())
    vits_mean = float(df_grid.loc[df_grid["model"] == "SI-SimCLR (ViT-S/8)", "ari"].mean())
    ax2.text(
        0.03, 0.03,
        f"Mean across 14 UMAP settings:\n  ConvNeXt: {conv_mean:.3f} (range {df_grid.loc[df_grid['model']=='SI-SimCLR (ConvNeXt)', 'ari'].min():.3f}–{conv_best:.3f})\n  ViT-S/8:  {vits_mean:.3f} (range {df_grid.loc[df_grid['model']=='SI-SimCLR (ViT-S/8)', 'ari'].min():.3f}–{vits_best:.3f})",
        transform=ax2.transAxes, fontsize=8.7, va="bottom",
        bbox=dict(boxstyle="round,pad=0.35", fc="#f8f9fa", ec="#cccccc"),
    )

    ax2.set_xticks(x_nn)
    ax2.set_xticklabels([str(nn) for nn in nns], fontsize=9.8)
    ax2.set_xlabel("UMAP n_neighbors", fontsize=11)
    ax2.set_ylabel("Batch ARI (lower = less batch effect)", fontsize=11)
    ax2.set_ylim(0.15, 0.47)
    ax2.set_yticks([0.15, 0.20, 0.25, 0.30, 0.35, 0.40])
    ax2.set_title("B. Batch ARI Across All 14 UMAP Settings (New Backbones)",
                  fontsize=11.5, fontweight="bold", loc="left", pad=12)
    ax2.grid(True, alpha=0.3)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.95, fontsize=8.3, loc="upper center", ncol=2)

    fig.subplots_adjust(wspace=0.22)
    for ext in ("png", "pdf"):
        out = OUT_DIR / f"batch_ari_comparison.{ext}"
        fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT_DIR / 'batch_ari_comparison.png'} and .pdf")
    print(f"ConvNeXt: best={conv_best:.4f}, mean={conv_mean:.4f}")
    print(f"ViT-S/8:  best={vits_best:.4f}, mean={vits_mean:.4f}")


if __name__ == "__main__":
    main()
