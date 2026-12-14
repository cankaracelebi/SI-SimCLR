#!/usr/bin/env python3
"""
Master script to regenerate ALL Section 3.1 & Section 3.2 figs

Usage (from repo root):
  # Regenerate all images only (default):
  python experiments/representation_quality/regenerate_figures.py

  # Regenerate only Section 3.1 or only Section 3.2 figures:
  python experiments/representation_quality/regenerate_figures.py --only 3.1
  python experiments/representation_quality/regenerate_figures.py --only 3.2

  # Optionally also recompile the Beamer PDF after regenerating images:
  python experiments/representation_quality/regenerate_figures.py --compile-pdf
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["pdf.fonttype"] = 42

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
RES_RQ = REPO_ROOT / "results" / "representation_quality"
K_UMAP_LIST = [15, 50, 100, 150, 200, 300, 600]


def regenerate_3_1():
    print("\n=== Regenerating Section 3.1 figures (from saved CSVs) ===", flush=True)
    for script_name in ("make_case_plots.py", "replot_convnext_3_1.py"):
        script = SCRIPT_DIR / script_name
        if script.is_file():
            print(f"  -> Running {script_name}...", flush=True)
            subprocess.check_call([sys.executable, str(script)], cwd=str(REPO_ROOT))


def _plot_atlas_set(atlas_dir: Path, prefix: str, label: str):
    metrics_csv = atlas_dir / f"{prefix}3_2_e1_clustering_metrics.csv"
    eig_csv = atlas_dir / f"{prefix}3_2_e1_eigenspectra.csv"
    if not metrics_csv.is_file() or not eig_csv.is_file():
        print(f"  Skipping {label}: CSVs not found in {atlas_dir}", flush=True)
        return

    df = pd.read_csv(metrics_csv)
    eig_df = pd.read_csv(eig_csv)
    cmap_k = plt.cm.viridis(np.linspace(0.05, 0.92, len(K_UMAP_LIST)))
    method_colors = {
        "UMAP-KMeans": "#1f77b4",
        "UMAP-SNN": "#ff7f0e",
        "Spectral-A": "#2ca02c",
        "UMAP-Spectral-B": "#d62728",
    }

    # 1. k=15 four-method wide comparison (zoomed K <= 20)
    d15 = df[(df["k_umap"] == 15) & (df["K"] <= 20)].copy()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 6.2), sharex=True)
    panels = [
        ("sil_euc_own", "Euclidean Silhouette (2D UMAP, k = 15)", "Silhouette"),
        ("sil_affB_own", "Affinity Silhouette (Δ^B = 1 − B, k = 15)", "Affinity Sil."),
        ("modularity_A_own", "Weighted Modularity Q(C; A_15)", "Modularity Q"),
        ("sil_orig512", "Sensitivity: Original 512-d Silhouette", "512-d Sil."),
    ]
    for ax, (col, title, ylabel) in zip(axes.flatten(), panels):
        for m, color in method_colors.items():
            sub = d15[d15["method"] == m]
            if sub.empty:
                continue
            if m == "UMAP-SNN":
                ax.scatter(sub["K"], sub[col], color=color, s=36, alpha=0.85, edgecolor="black", lw=0.45, label=m, zorder=4)
                agg = sub.groupby("K")[col].mean().sort_index()
                ax.plot(agg.index, agg.values, color=color, lw=1.3, ls="--", alpha=0.75)
            else:
                sub = sub.sort_values("K")
                ax.plot(sub["K"], sub[col], marker="o", ms=4.5, lw=2.0, color=color, label=m)
        ax.axvline(12, color="gray", ls=":", lw=1.2, label="Published K = 12" if col == "sil_euc_own" else None)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_xlim(1.5, 20.5)
        ax.set_xticks(range(2, 21, 2))
        ax.grid(True, alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[1, 0].set_xlabel("Number of clusters K (zoomed to K ≤ 20)", fontsize=9.5)
    axes[1, 1].set_xlabel("Number of clusters K", fontsize=9.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=5, frameon=False, fontsize=9.5)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    for ext in ("pdf", "png"):
        fig.savefig(atlas_dir / f"{prefix}3_2_k15_four_methods_wide.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 2. Laplacian eigenspectra (Input A & Output B)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for ax, mat in zip(axes, ["A", "B"]):
        for col_c, k_u in zip(cmap_k, K_UMAP_LIST):
            sub = eig_df[(eig_df["matrix"] == mat) & (eig_df["k_umap"] == k_u)].sort_values("eig_idx")
            ax.plot(sub["eig_idx"], sub["eigval_L"], marker="o", ms=3.5, lw=1.6, color=col_c, label=f"k={k_u}")
        ax.set_title(f"Normalized Laplacian Eigenspectrum ({'Input A' if mat == 'A' else 'Output B'})")
        ax.set_xlabel("Eigenvalue index (1 = trivial)")
        ax.set_ylabel("λ_i(L)")
        ax.grid(True, alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[1].legend(frameon=False, ncol=2, fontsize=8.5)
    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(atlas_dir / f"{prefix}3_2_eigenspectra.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 3. Cross-scale wide plots: (KMeans & Spectral-A) AND (Spectral-B & SNN) on both own-scale & ref15
    col_sets = [
        (
            "own_scale",
            [
                ("sil_euc_own", "Euclidean Sil. (own scale k)"),
                ("sil_affB_own", "Affinity Sil. Δ^B (own scale k)"),
                ("modularity_A_own", "Modularity Q(C; A_k) (own scale)"),
            ],
        ),
        (
            "fixed_ref15",
            [
                ("sil_euc_ref15", "Euclidean Sil. (fixed ref k = 15)"),
                ("sil_affB_ref15", "Affinity Sil. Δ^B (fixed ref k = 15)"),
                ("modularity_A_ref15", "Modularity Q(C; A_15) (fixed ref)"),
            ],
        ),
    ]
    method_pairs = [
        ("", ["UMAP-KMeans", "Spectral-A"]),
        ("_b_snn", ["UMAP-Spectral-B", "UMAP-SNN"]),
    ]

    for scale_tag, cols in col_sets:
        for pair_tag, methods in method_pairs:
            fig, axes = plt.subplots(2, 3, figsize=(15.0, 6.2), sharex=True)
            for r_i, m in enumerate(methods):
                sub_m = df[(df["method"] == m) & (df["K"] <= 20)]
                for c_i, (mcol, mtitle) in enumerate(cols):
                    ax = axes[r_i, c_i]
                    for col_c, k_u in zip(cmap_k, K_UMAP_LIST):
                        sub_k = sub_m[sub_m["k_umap"] == k_u]
                        if sub_k.empty:
                            continue
                        lw = 2.4 if k_u == 15 else 1.4
                        ms = 4.2 if k_u == 15 else 3.0
                        if m == "UMAP-SNN":
                            agg = sub_k.groupby("K")[mcol].mean().sort_index()
                            ax.plot(agg.index, agg.values, marker="o", ms=ms, lw=lw, color=col_c, alpha=0.88, label=f"k={k_u}")
                        else:
                            sub_k = sub_k.sort_values("K")
                            ax.plot(sub_k["K"], sub_k[mcol], marker="o", ms=ms, lw=lw, color=col_c, label=f"k={k_u}")
                    ax.axvline(12, color="gray", ls=":", lw=1.1)
                    ax.set_xlim(1.5, 20.5)
                    ax.set_xticks(range(2, 21, 2))
                    if r_i == 0:
                        ax.set_title(mtitle, fontsize=11, fontweight="bold")
                    if c_i == 0:
                        ax.set_ylabel(f"{m}\nScore", fontsize=10, fontweight="bold")
                    if r_i == 1:
                        ax.set_xlabel("Number of clusters K", fontsize=10)
                    ax.grid(True, alpha=0.25)
                    ax.spines["top"].set_visible(False)
                    ax.spines["right"].set_visible(False)
            handles, labels = axes[0, 0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=7, frameon=False, fontsize=10)
            plt.tight_layout(rect=[0, 0, 1, 0.96])
            stem = f"{prefix}3_2_multiscale_{scale_tag}{pair_tag}_wide"
            for ext in ("pdf", "png"):
                fig.savefig(atlas_dir / f"{stem}.{ext}", dpi=200, bbox_inches="tight")
            plt.close(fig)

    print(f"  -> Regenerated all 6 wide Section 3.2 figures for {label} in {atlas_dir}", flush=True)


def regenerate_3_2():
    print("\n=== Regenerating Section 3.2 figures (from saved CSVs) ===", flush=True)
    _plot_atlas_set(REPO_ROOT / "results" / "atlas_construction", "", "SI-SimCLR (ResNet-18)")
    _plot_atlas_set(REPO_ROOT / "results" / "atlas_construction_convnext", "cn_", "SI-SimCLR (ConvNeXt-Pico)")


def compile_pdf():
    print("\n=== Compiling Beamer PDF ===", flush=True)
    for _ in range(2):
        subprocess.check_call(
            ["pdflatex", "-interaction=nonstopmode", "representation_quality_beamer.tex"],
            cwd=str(RES_RQ),
            stdout=subprocess.DEVNULL,
        )
    print(f"  -> Compiled {RES_RQ / 'representation_quality_beamer.pdf'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Master figure regeneration script (images only by default)")
    parser.add_argument("--only", choices=["all", "3.1", "3.2"], default="all")
    parser.add_argument("--compile-pdf", action="store_true", help="Also run pdflatex after regenerating figures")
    args = parser.parse_args()

    if args.only in ("all", "3.1"):
        regenerate_3_1()
    if args.only in ("all", "3.2"):
        regenerate_3_2()
    if args.compile_pdf:
        compile_pdf()
    print("\n=== FIGURE REGENERATION COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
