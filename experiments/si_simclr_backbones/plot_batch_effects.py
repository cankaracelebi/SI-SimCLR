#!/usr/bin/env python3
"""
Comprehensive Batch Effect Visualization comparing SI-SimCLR ConvNeXt-Pico (scratch)
against original SI-SimCLR (ResNet18), SI-SimCLR ViT-S/8, and all baselines.

Generates:
  - results/si_simclr_backbones/eval/batch_effect_overview.png / .pdf
  - results/si_simclr_backbones/eval/batch_mixing_knn.csv
"""
import os
import sys
import pickle
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from utils.mypalette import day_palette

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

OUT_DIR = REPO_ROOT / "results" / "si_simclr_backbones" / "eval"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_annotations():
    ann = pd.read_csv(REPO_ROOT / "data" / "crop16_EF_2405.csv")
    ann["file_name"] = ann["img_code"].apply(lambda x: os.path.basename(str(x)).split(".")[0])
    ann = ann[~((ann["fov"] == 5) & (ann["well"] == 52) & (ann["experiment"] == "E1"))]
    ann = ann[ann["mutation"] != "SOD1"].reset_index(drop=True)
    return ann


def load_csv_emb(ann, csv_name, emb_only=True, var_thresh=None):
    df = pd.read_csv(REPO_ROOT / "embeddings" / csv_name, low_memory=False)
    for col in ("img_code", "path"):
        if col in df.columns and "file_name" not in df.columns:
            df["file_name"] = df[col].apply(lambda x: os.path.basename(str(x)).split(".")[0])
    df = df.drop_duplicates("file_name")
    df = pd.merge(ann[["file_name"]], df, on="file_name", how="inner")
    assert df["file_name"].tolist() == ann["file_name"].tolist(), f"Mismatch in {csv_name}"
    if emb_only:
        feat = df[[c for c in df.columns if c.startswith("emb")]]
    else:
        feat = df.drop([c for c in ["img_code", "path", "file_name"] if c in df.columns], axis=1)
    if var_thresh is not None:
        feat = feat.loc[:, feat.var() > var_thresh]
    return StandardScaler().fit_transform(feat.values.astype(np.float32))


def compute_knn_batch_mixing(X, batches, k=30):
    """
    For each cell, find k nearest neighbors (cosine distance, excluding self)
    and compute:
      - 4x4 row-normalized matrix M[b_i, b_j] = fraction of b_i's kNNs in batch b_j
      - per-batch same-batch fraction (diagonal of M)
      - overall mean normalized batch entropy (0 = pure single-batch, 1 = perfect uniform mixing)
    """
    batch_names = sorted(np.unique(batches))
    b_to_idx = {b: i for i, b in enumerate(batch_names)}
    b_idx = np.array([b_to_idx[b] for b in batches])
    n_b = len(batch_names)

    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine", n_jobs=-1)
    nn.fit(X)
    _, indices = nn.kneighbors(X)
    nbr_batches = b_idx[indices[:, 1:]]  # (N, k), exclude self

    mat = np.zeros((n_b, n_b), dtype=np.float64)
    entropies = np.zeros(len(X), dtype=np.float64)
    for i in range(n_b):
        mask = (b_idx == i)
        sub = nbr_batches[mask]
        for j in range(n_b):
            mat[i, j] = np.mean(sub == j)

    # Per-cell normalized Shannon entropy over batch labels among kNN
    counts = np.stack([(nbr_batches == j).sum(axis=1) for j in range(n_b)], axis=1) / float(k)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_p = np.where(counts > 0, np.log(counts), 0.0)
    entropies = -np.sum(counts * log_p, axis=1) / np.log(n_b)
    return batch_names, mat, float(np.mean(entropies))


def main():
    ann = load_annotations()
    batches = ann["experiment"].values
    batch_names = sorted(np.unique(batches))
    batch_priors = {b: float(np.mean(batches == b)) for b in batch_names}

    # --- 1. Reference Fig 2B Batch ARI (from FIG2BC_ARI.md + best_fig2b.yaml) ---
    batch_ari = {
        "CellPaint SSL": 0.038,
        "hand-crafted": 0.080,
        "uniDINO": 0.106,
        "Standard SimCLR": 0.120,
        "Pretrained ResNet18": 0.145,
        "Pretrained ResNet50": 0.164,
        "Pretrained ViT-S": 0.204,
        "SI-SimCLR ConvNeXt": 0.34552,
        "SI-SimCLR ViT-S/8": 0.36248,
        "SI-SimCLR ResNet18": 0.379,
    }

    # --- 2. Load LOBO MLP AUC means ---
    mlp_df = pd.read_csv(REPO_ROOT / "results" / "analysis" / "batch_classification" / "mlp_with_backbones" / "auc_lobo.csv")
    mlp_df["exp_code"] = mlp_df["exp_code"].str.replace("\n", " ")
    name_map = {
        "SI SimCLR": "SI-SimCLR ResNet18",
        "SI-SimCLR ConvNeXt": "SI-SimCLR ConvNeXt",
        "SI-SimCLR ViT-S": "SI-SimCLR ViT-S/8",
    }
    mlp_df["model"] = mlp_df["exp_code"].replace(name_map)
    lobo_mlp_mean = mlp_df.groupby("model")["auc"].mean().to_dict()

    # --- 3. Load or Compute High-Dimensional 30-NN Batch Mixing ---
    knn_csv = OUT_DIR / "batch_mixing_knn.csv"
    knn_models = [
        ("Standard SimCLR", "Standard_SimCLR.csv"),
        ("Pretrained ResNet18", "pretrained_resnet_embeddings.csv"),
        ("SI-SimCLR ResNet18", "SI_SimCLR.csv"),
        ("SI-SimCLR ConvNeXt", "SI_SimCLR_convnext_pico_scratch.csv"),
        ("SI-SimCLR ViT-S/8", "SI_SimCLR_vits_p8_scratch.csv"),
    ]
    knn_mats = {}
    if knn_csv.is_file():
        knn_df = pd.read_csv(knn_csv)
        for label, _ in knn_models:
            row = knn_df[knn_df["model"] == label].iloc[0]
            knn_mats[label] = np.array([[row[f"{b1}_to_{b2}"] for b2 in batch_names] for b1 in batch_names])
    else:
        knn_rows = []
        for label, fname in knn_models:
            print(f"Computing 30-NN batch mixing for {label}...", flush=True)
            X = load_csv_emb(ann, fname)
            bnames, mat, mean_ent = compute_knn_batch_mixing(X, batches, k=30)
            knn_mats[label] = mat
            row = {"model": label, "mean_norm_entropy": mean_ent, "mean_same_batch": float(np.mean(np.diag(mat)))}
            for i, b in enumerate(bnames):
                row[f"same_{b}"] = float(mat[i, i])
                for j, b2 in enumerate(bnames):
                    row[f"{b}_to_{b2}"] = float(mat[i, j])
            knn_rows.append(row)
        knn_df = pd.DataFrame(knn_rows)
        knn_df.to_csv(knn_csv, index=False)
    print("\n=== High-Dimensional 30-NN Batch Mixing Summary ===")
    print(knn_df[["model", "same_E1", "same_E2", "same_E3", "same_E4", "mean_same_batch", "mean_norm_entropy"]].round(4).to_string(index=False))

    # --- 4. Build Publication-Quality Multi-Panel Figure ---
    palette = {
        "hand-crafted": "#A9BCD6",
        "Pretrained ResNet18": "#D4D4D4",
        "Pretrained ResNet50": "#8e3a80",
        "Pretrained ViT-S": "#b5482f",
        "Standard SimCLR": "#5C76A8",
        "uniDINO": "#7CC88C",
        "CellPaint SSL": "#2F9A47",
        "SI-SimCLR ResNet18": "#B39C3D",
        "SI-SimCLR ConvNeXt": "#1f77b4",
        "SI-SimCLR ViT-S/8": "#ff7f0e",
    }

    fig = plt.figure(figsize=(16, 11.5))
    outer = gridspec.GridSpec(2, 2, height_ratios=[1.0, 1.05], width_ratios=[1.05, 1.0], wspace=0.25, hspace=0.35)

    # ===== Panel A: Fig 2B Batch ARI (Horizontal Barplot, sorted) =====
    ax_a = fig.add_subplot(outer[0, 0])
    order_a = sorted(batch_ari.keys(), key=lambda m: batch_ari[m])
    vals_a = [batch_ari[m] for m in order_a]
    cols_a = [palette[m] for m in order_a]
    bars = ax_a.barh(range(len(order_a)), vals_a, color=cols_a, edgecolor="black", lw=0.7, height=0.72)
    ax_a.set_yticks(range(len(order_a)))
    ax_a.set_yticklabels(order_a, fontsize=10)
    for i, (m, v) in enumerate(zip(order_a, vals_a)):
        weight = "bold" if "ConvNeXt" in m else "normal"
        ax_a.text(v + 0.007, i, f"{v:.3f}", va="center", fontsize=9.5, fontweight=weight)
        if "ConvNeXt" in m:
            ax_a.get_yticklabels()[i].set_fontweight("bold")
            ax_a.get_yticklabels()[i].set_color("#1f77b4")
    ax_a.set_xlim(0, 0.44)
    ax_a.set_xlabel("Fig 2B Batch ARI (lower = less batch clustering)", fontsize=10.5)
    ax_a.set_title("A. Global Batch Effect (UMAP + K-means Batch ARI)", fontsize=12, fontweight="bold", loc="left", pad=10)
    ax_a.grid(axis="x", alpha=0.3)

    # ===== Panel B: Trade-off Scatter (Batch ARI vs LOBO MLP AUC) =====
    ax_b = fig.add_subplot(outer[0, 1])
    common_models = [m for m in batch_ari if m in lobo_mlp_mean]
    for m in common_models:
        x = batch_ari[m]
        y = lobo_mlp_mean[m]
        sz = 170 if "ConvNeXt" in m else (130 if "SI-SimCLR" in m else 85)
        marker = "*" if "ConvNeXt" in m else "o"
        if marker == "*":
            sz = 280
        ax_b.scatter(x, y, s=sz, color=palette[m], edgecolor="black", linewidth=0.9, marker=marker, zorder=5)

    # Hand-tuned label offsets to avoid overlaps
    offsets = {
        "CellPaint SSL": (-12, -16),
        "hand-crafted": (8, -9),
        "uniDINO": (9, 2),
        "Standard SimCLR": (9, -2),
        "Pretrained ResNet18": (9, -8),
        "Pretrained ResNet50": (9, 4),
        "SI-SimCLR ConvNeXt": (-130, 8),
        "SI-SimCLR ResNet18": (-125, -18),
        "SI-SimCLR ViT-S/8": (-95, -24),
    }
    for m in common_models:
        x, y = batch_ari[m], lobo_mlp_mean[m]
        dx, dy = offsets.get(m, (6, 6))
        weight = "bold" if "ConvNeXt" in m else "normal"
        color = "#1f77b4" if "ConvNeXt" in m else "#222222"
        ax_b.annotate(
            m, (x, y), xytext=(dx, dy), textcoords="offset points",
            fontsize=9.2, fontweight=weight, color=color,
            arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6) if abs(dx) > 20 else None,
        )

    # Annotate Pareto improvement arrow from ResNet18 -> ConvNeXt
    ax_b.annotate(
        "",
        xy=(batch_ari["SI-SimCLR ConvNeXt"], lobo_mlp_mean["SI-SimCLR ConvNeXt"]),
        xytext=(batch_ari["SI-SimCLR ResNet18"], lobo_mlp_mean["SI-SimCLR ResNet18"]),
        arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.8, ls="--", shrinkA=9, shrinkB=10),
    )
    ax_b.text(
        0.02, 0.96, "← Better: lower batch ARI & higher cross-batch AUC",
        transform=ax_b.transAxes, fontsize=9, color="#444444", va="top",
        bbox=dict(boxstyle="round,pad=0.3", fc="#f7f7f7", ec="#cccccc"),
    )
    ax_b.set_xlim(0.0, 0.42)
    ax_b.set_ylim(0.53, 0.81)
    ax_b.set_xlabel("Fig 2B Batch ARI (lower = less batch effect)", fontsize=10.5)
    ax_b.set_ylabel("Cross-Batch LOBO Mean AUC (MLP, higher = better)", fontsize=10.5)
    ax_b.set_title("B. Batch Effect vs. Cross-Batch Biological Transfer", fontsize=12, fontweight="bold", loc="left", pad=10)
    ax_b.grid(True, alpha=0.3)

    # ===== Panel C: High-Dim 30-NN Same-Batch Fraction per Batch =====
    ax_c = fig.add_subplot(outer[1, 0])
    plot_models_c = [
        "Standard SimCLR",
        "Pretrained ResNet18",
        "SI-SimCLR ResNet18",
        "SI-SimCLR ConvNeXt",
        "SI-SimCLR ViT-S/8",
    ]
    x_pos = np.arange(len(batch_names))
    width = 0.155
    for idx, m in enumerate(plot_models_c):
        row = knn_df[knn_df["model"] == m].iloc[0]
        vals = [row[f"same_{b}"] for b in batch_names]
        offset = (idx - (len(plot_models_c) - 1) / 2.0) * width
        ax_c.bar(
            x_pos + offset, vals, width=width, label=m,
            color=palette[m], edgecolor="black", lw=0.6,
        )
    # Random mixing baseline per batch
    for i, b in enumerate(batch_names):
        ax_c.hlines(
            batch_priors[b], i - 0.42, i + 0.42,
            colors="black", linestyles="--", lw=1.3,
            label="Random mixing (batch prior)" if i == 0 else None,
        )
    ax_c.set_xticks(x_pos)
    ax_c.set_xticklabels([f"{b}\n(n={int((batches==b).sum())})" for b in batch_names], fontsize=10)
    ax_c.set_ylim(0, 1.24)
    ax_c.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_c.set_ylabel("Same-Batch 30-NN Fraction (lower = better mixing)", fontsize=10.5)
    ax_c.set_title("C. High-Dim Batch Isolation (30-NN in Latent Space, No UMAP)", fontsize=12, fontweight="bold", loc="left", pad=10)
    ax_c.grid(axis="y", alpha=0.3)
    ax_c.legend(frameon=True, fontsize=8.3, loc="upper center", ncol=3, facecolor="white", framealpha=0.95)

    # ===== Panel D: Side-by-Side 4x4 Cross-Batch kNN Mixing Heatmaps =====
    sub_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1, 1], wspace=0.18)
    for k_i, m_key in enumerate(["SI-SimCLR ResNet18", "SI-SimCLR ConvNeXt"]):
        ax_h = fig.add_subplot(sub_gs[0, k_i])
        mat = knn_mats[m_key]
        im = ax_h.imshow(mat, cmap="Blues", vmin=0.0, vmax=1.0, aspect="equal")
        ax_h.set_xticks(range(4))
        ax_h.set_yticks(range(4))
        ax_h.set_xticklabels(batch_names, fontsize=10)
        ax_h.set_yticklabels(batch_names if k_i == 0 else [""] * 4, fontsize=10)
        ax_h.set_xlabel("Neighbor Batch", fontsize=10)
        if k_i == 0:
            ax_h.set_ylabel("Query Cell Batch", fontsize=10)
        ent = knn_df.loc[knn_df["model"] == m_key, "mean_norm_entropy"].values[0]
        short = "SI-SimCLR ResNet18" if "ResNet18" in m_key else "SI-SimCLR ConvNeXt"
        ax_h.set_title(f"{short}\n(norm. entropy = {ent:.3f})", fontsize=10.5,
                       fontweight="bold" if "ConvNeXt" in m_key else "normal",
                       color="#1f77b4" if "ConvNeXt" in m_key else "#222222", pad=8)
        for r in range(4):
            for c in range(4):
                val = mat[r, c]
                txt_col = "white" if val > 0.52 else "#111111"
                ax_h.text(c, r, f"{val:.2f}", ha="center", va="center", fontsize=9.5,
                          fontweight="bold" if r == c else "normal", color=txt_col)
        ax_h.spines["top"].set_visible(True)
        ax_h.spines["right"].set_visible(True)

    # Panel D super-title above the two heatmaps
    fig.text(
        0.535, 0.455, "D. Cross-Batch 30-NN Mixing Matrices (Off-Diagonal = Cross-Batch Neighbors)",
        fontsize=12, fontweight="bold", ha="left",
    )

    fig.suptitle(
        "Batch Effect Analysis: SI-SimCLR ConvNeXt-Pico (Scratch) vs. Paper Baselines",
        fontsize=14.5, fontweight="bold", y=0.98,
    )
    for ext in ("png", "pdf"):
        out_path = OUT_DIR / f"batch_effect_overview.{ext}"
        fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {OUT_DIR / 'batch_effect_overview.png'} and .pdf")


if __name__ == "__main__":
    main()
