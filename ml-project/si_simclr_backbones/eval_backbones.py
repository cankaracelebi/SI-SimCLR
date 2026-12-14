#!/usr/bin/env python3
"""
Fast downstream evaluation suite for newly trained SI-SimCLR backbones
(ConvNeXt-Pico & ViT-S/8 from scratch) compared against original SI-SimCLR (ResNet18):

1. Well-balanced RankMe effective rank (N*=1000/batch x 5 seeds, raw & centered)
2. Fig 2A side-by-side UMAP (Batch / Inflammation / ALS disease)
3. Fig 2B (Batch ARI, all 19,326 cells, 14 UMAP settings)
4. Fig 2C (ALS:TIC ARI per batch E1..E4, 14 UMAP settings)

Outputs under results/si_simclr_backbones/eval/:
  - rankme_summary.csv
  - fig2a_backbones_umap.png / .pdf
  - fig2b_batch_ari.csv / best_fig2b.yaml
  - fig2c_mutcond_ari.csv / best_fig2c.yaml
  - fig2bc_ari_comparison.png / .pdf
"""
import itertools
import os
import sys
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from joblib import Parallel, delayed
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from umap import UMAP

from utils.mypalette import mutation_palette, condition_palette, day_palette

warnings.filterwarnings("ignore")
plt.rcParams["pdf.fonttype"] = 42

OUT_DIR = REPO_ROOT / "results" / "si_simclr_backbones" / "eval"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_annotations():
    ann = pd.read_csv(REPO_ROOT / "data" / "crop16_EF_2405.csv")
    ann["file_name"] = ann["img_code"].apply(lambda x: os.path.basename(str(x)).split(".")[0])
    ann["mut_cond"] = ann["mutation"].astype(str) + "_" + ann["condition"].astype(str)
    ann = ann[~((ann["fov"] == 5) & (ann["well"] == 52) & (ann["experiment"] == "E1"))]
    ann = ann[ann["mutation"] != "SOD1"].reset_index(drop=True)
    return ann


def load_embedding_csv(ann, csv_name):
    df = pd.read_csv(REPO_ROOT / "embeddings" / csv_name, low_memory=False)
    for col in ("img_code", "path"):
        if col in df.columns and "file_name" not in df.columns:
            df["file_name"] = df[col].apply(lambda x: os.path.basename(str(x)).split(".")[0])
    df = df.drop_duplicates("file_name")
    df = pd.merge(ann[["file_name"]], df, on="file_name", how="inner")
    assert df["file_name"].tolist() == ann["file_name"].tolist()
    raw = df[[c for c in df.columns if c.startswith("emb")]].values.astype(np.float64)
    assert not np.isnan(raw).any()
    scaled = StandardScaler().fit_transform(raw)
    return raw, scaled


def compute_rankme(Z, center=False):
    if center:
        Z = Z - Z.mean(axis=0, keepdims=True)
    s = np.linalg.svd(Z, compute_uv=False)
    total = s.sum()
    if total <= 0:
        return 1.0
    q = s / total
    q = q[q > 0]
    return float(np.exp(-np.sum(q * np.log(q))))


def sample_well_balanced(ann, n_per_batch=1000, seeds=(0, 1, 2, 3, 4)):
    """Precompute identical well-balanced indices per (batch, seed)."""
    idx_map = {}
    for batch in sorted(ann["experiment"].unique()):
        sub = ann[ann["experiment"] == batch]
        wells = list(sub.groupby(["plate", "well"]).groups.items())
        n_w = len(wells)
        base, rem = divmod(n_per_batch, n_w)
        for seed in seeds:
            rng = np.random.RandomState(seed)
            chosen = []
            order = rng.permutation(n_w)
            for rank, w_idx in enumerate(order):
                _, w_rows = wells[w_idx]
                k = base + (1 if rank < rem else 0)
                chosen.extend(rng.choice(w_rows.values, size=k, replace=False))
            idx_map[(batch, seed)] = np.asarray(chosen)
    return idx_map


def run_rankme(ann, raw_embs):
    print("\n=== 1. Well-Balanced RankMe Effective Rank (N*=1000/batch x 5 seeds) ===", flush=True)
    idx_map = sample_well_balanced(ann, n_per_batch=1000, seeds=(0, 1, 2, 3, 4))
    rows = []
    for name, Z_raw in raw_embs.items():
        for batch in sorted(ann["experiment"].unique()):
            r_raw = [compute_rankme(Z_raw[idx_map[(batch, s)]], center=False) for s in range(5)]
            r_ctr = [compute_rankme(Z_raw[idx_map[(batch, s)]], center=True) for s in range(5)]
            rows.append({
                "model": name,
                "dim": Z_raw.shape[1],
                "batch": batch,
                "rankme_raw_mean": np.mean(r_raw),
                "rankme_raw_std": np.std(r_raw),
                "rankme_centered_mean": np.mean(r_ctr),
                "rankme_centered_std": np.std(r_ctr),
            })
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "rankme_summary.csv", index=False)
    agg = df.groupby(["model", "dim"])[["rankme_raw_mean", "rankme_centered_mean"]].mean().round(2)
    print(agg.to_string(), flush=True)
    return df


def run_fig2a_umap(ann, scaled_embs):
    print("\n=== 2. Fig 2A Side-by-Side UMAP ===", flush=True)
    methods = [
        ("Standard SimCLR",      "SimCLR\nResNet18",       "#000000", "white"),
        ("SI-SimCLR (ResNet18)", "SI-SimCLR\nResNet18",    "#B39C3D", "white"),
        ("SI-SimCLR (ConvNeXt)", "SI-SimCLR\nConvNeXt",    "#1f77b4", "white"),
        ("SI-SimCLR (ViT-S/8)",  "SI-SimCLR\nViT-S/8",     "#ff7f0e", "white"),
    ]
    umaps = {}
    for key, _, _, _ in methods:
        umaps[key] = UMAP(n_components=2, random_state=0, n_neighbors=15).fit_transform(scaled_embs[key])
        print(f"  UMAP done: {key}", flush=True)

    rows_spec = [
        ("experiment", "Batch",        "Batch",   {"E1": "E1", "E2": "E2", "E3": "E3", "E4": "E4"}),
        ("condition",  "Inflammation", "TIC",     {"untreated": "Basal", "A1 low": "Low", "A1 high": "High"}),
        ("mutation",   "ALS disease",  "Disease", {"CTRL": "CTRL", "VCP": "ALS"}),
    ]
    palettes = {"mutation": mutation_palette, "condition": condition_palette, "experiment": day_palette}

    n_cols, n_rows = len(methods), len(rows_spec)
    fig = plt.figure(figsize=(2.8 * n_cols, 2.6 * n_rows + 1.5))
    gs = fig.add_gridspec(n_rows, n_cols, left=0.07, right=0.99, top=0.84, bottom=0.18, wspace=0.06, hspace=0.06)

    for j, (key, header, hcol, tcol) in enumerate(methods):
        xy = umaps[key]
        for i, (col, rtitle, _, _) in enumerate(rows_spec):
            ax = fig.add_subplot(gs[i, j])
            ax.scatter(
                xy[:, 0], xy[:, 1],
                c=ann[col].map(palettes[col]).fillna("#808080"),
                s=1.5, alpha=0.4, linewidths=0, rasterized=True,
            )
            ax.axis("off")
            if i == 0:
                ax.text(0.5, 1.06, header, transform=ax.transAxes, ha="center", va="bottom",
                        fontsize=11, color=tcol, bbox=dict(boxstyle="round,pad=0.35", fc=hcol, ec="none"))
            if j == 0:
                ax.text(-0.06, 0.5, rtitle, transform=ax.transAxes, ha="right", va="center", rotation=90, fontsize=12)

    legend_x = np.linspace(0.22, 0.82, n_rows)
    for lx, (col, _, ltitle, names) in zip(legend_x, rows_spec):
        handles = [
            Line2D([0], [0], marker="s", linestyle="", markersize=8,
                   markerfacecolor=palettes[col].get(v, "#808080"), markeredgewidth=0, label=lbl)
            for v, lbl in names.items()
        ]
        leg = fig.legend(handles=handles, title=ltitle, loc="upper center", bbox_to_anchor=(lx, 0.14),
                         ncol=len(handles), frameon=True, fontsize=9.5, title_fontsize=10.5,
                         handletextpad=0.3, columnspacing=0.8)
        leg.get_frame().set_edgecolor("#BBBBBB")

    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"fig2a_backbones_umap.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {OUT_DIR / 'fig2a_backbones_umap.png'}", flush=True)


def _umap_kmeans_ari(features, labels, k, nn, md):
    u_emb = UMAP(n_neighbors=nn, min_dist=md, n_components=2, random_state=42).fit_transform(features)
    clusters = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(u_emb)
    return float(adjusted_rand_score(labels, clusters))


def run_fig2bc_ari(ann, scaled_embs):
    print("\n=== 3. Fig 2B (Batch ARI) & Fig 2C (ALS:TIC ARI) — Exact 14-setting UMAP grid ===", flush=True)
    n_neighbors_list = [15, 50, 100, 150, 200, 300, 600]
    min_dist_list = [0.001, 0.1]
    grid = list(itertools.product(n_neighbors_list, min_dist_list))
    eval_models = ["SI-SimCLR (ConvNeXt)", "SI-SimCLR (ViT-S/8)"]

    # --- Fig 2B: Batch effect (all 19,326 cells, K=4) ---
    labels_2b = ann["experiment"].values
    tasks_2b = sorted(((m, nn, md) for m in eval_models for nn, md in grid), key=lambda t: -t[1])
    print(f"  Running {len(tasks_2b)} Fig 2B UMAP fits...", flush=True)
    aris_2b = Parallel(n_jobs=-1, verbose=5)(
        delayed(_umap_kmeans_ari)(scaled_embs[m], labels_2b, 4, nn, md) for m, nn, md in tasks_2b
    )
    rows_2b = [{"model": m, "n_neighbors": nn, "min_dist": md, "ari": a} for (m, nn, md), a in zip(tasks_2b, aris_2b)]
    df_2b = pd.DataFrame(rows_2b)
    df_2b.to_csv(OUT_DIR / "fig2b_batch_ari.csv", index=False)
    best_2b = df_2b.loc[df_2b.groupby("model")["ari"].idxmax()].set_index("model").to_dict(orient="index")
    with open(OUT_DIR / "best_fig2b.yaml", "w") as f:
        yaml.safe_dump(best_2b, f)
    print("  Fig 2B Best Batch ARI (lower is better):", {k: round(v["ari"], 4) for k, v in best_2b.items()}, flush=True)

    # --- Fig 2C: ALS:TIC per batch ---
    batches = sorted(ann["experiment"].unique())
    slices = {}
    for m in eval_models:
        for b in batches:
            mask = (ann["experiment"] == b).values
            lbl = ann.loc[mask, "mut_cond"].values
            slices[(m, b)] = (scaled_embs[m][mask], lbl, len(np.unique(lbl)))

    tasks_2c = sorted(((key, nn, md) for key in slices for nn, md in grid), key=lambda t: -t[1] * slices[t[0]][0].shape[0])
    print(f"  Running {len(tasks_2c)} Fig 2C UMAP fits...", flush=True)
    aris_2c = Parallel(n_jobs=-1, verbose=5)(
        delayed(_umap_kmeans_ari)(*slices[key], nn, md) for key, nn, md in tasks_2c
    )
    rows_2c = [
        {"model": m, "batch": b, "n_neighbors": nn, "min_dist": md, "k_used": slices[(m, b)][2], "ari": a}
        for ((m, b), nn, md), a in zip(tasks_2c, aris_2c)
    ]
    df_2c = pd.DataFrame(rows_2c)
    df_2c.to_csv(OUT_DIR / "fig2c_mutcond_ari.csv", index=False)
    best_2c = df_2c.loc[df_2c.groupby(["model", "batch"])["ari"].idxmax()]
    piv_2c = best_2c.pivot(index="model", columns="batch", values="ari")
    piv_2c["Mean"] = piv_2c.mean(axis=1)
    print("\n  Fig 2C Best ALS:TIC ARI (higher is better):", flush=True)
    print(piv_2c.round(4).to_string(), flush=True)

    # --- Summary comparison barplot vs FIG2BC_ARI.md baselines ---
    ref_2b = {
        "Hand-crafted": 0.080, "uniDINO": 0.106, "CellPaint SSL": 0.038,
        "Pretrained ResNet18": 0.145, "Pretrained ResNet50": 0.164, "Pretrained ViT-S": 0.204,
        "Standard SimCLR": 0.120, "SI-SimCLR (ResNet18)": 0.379,
        "SI-SimCLR (ConvNeXt)": best_2b["SI-SimCLR (ConvNeXt)"]["ari"],
        "SI-SimCLR (ViT-S/8)": best_2b["SI-SimCLR (ViT-S/8)"]["ari"],
    }
    ref_2c = {
        "Hand-crafted": [0.032, 0.087, 0.058, 0.033],
        "uniDINO": [0.050, 0.089, 0.048, 0.038],
        "CellPaint SSL": [0.046, 0.018, 0.009, 0.006],
        "Pretrained ResNet18": [0.112, 0.125, 0.111, 0.064],
        "Pretrained ResNet50": [0.112, 0.112, 0.148, 0.063],
        "Pretrained ViT-S": [0.140, 0.128, 0.250, 0.066],
        "Standard SimCLR": [0.074, 0.083, 0.165, 0.046],
        "SI-SimCLR (ResNet18)": [0.194, 0.224, 0.678, 0.113],
        "SI-SimCLR (ConvNeXt)": [float(piv_2c.loc["SI-SimCLR (ConvNeXt)", b]) for b in ["E1", "E2", "E3", "E4"]],
        "SI-SimCLR (ViT-S/8)": [float(piv_2c.loc["SI-SimCLR (ViT-S/8)", b]) for b in ["E1", "E2", "E3", "E4"]],
    }

    names = list(ref_2b.keys())
    colors = ["#A9BCD6", "#7CC88C", "#2F9A47", "#D4D4D4", "#8e3a80", "#b5482f", "#5C76A8", "#B39C3D", "#1f77b4", "#ff7f0e"]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    # Fig 2B barplot
    axes[0].bar(range(len(names)), [ref_2b[n] for n in names], color=colors, edgecolor="black", lw=0.6)
    axes[0].set_xticks(range(len(names)))
    axes[0].set_xticklabels(names, rotation=40, ha="right", fontsize=9)
    axes[0].set_ylabel("Batch ARI (lower = less batch effect)")
    axes[0].set_title("Fig 2B: Batch Effect ARI")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    axes[0].grid(axis="y", alpha=0.3)

    # Fig 2C mean bar + per-batch dots
    means_2c = [np.mean(ref_2c[n]) for n in names]
    axes[1].bar(range(len(names)), means_2c, color=colors, alpha=0.7, edgecolor="black", lw=0.6)
    batch_colors = [day_palette[b] for b in ["E1", "E2", "E3", "E4"]]
    for idx, n in enumerate(names):
        for b_i, val in enumerate(ref_2c[n]):
            axes[1].scatter(idx + (b_i - 1.5) * 0.1, val, color=batch_colors[b_i], edgecolor="black", s=35, zorder=5)
    axes[1].set_xticks(range(len(names)))
    axes[1].set_xticklabels(names, rotation=40, ha="right", fontsize=9)
    axes[1].set_ylabel("ALS:TIC ARI (higher = better biological clustering)")
    axes[1].set_title("Fig 2C: Biological Condition ARI (mean bar + E1–E4 dots)")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    axes[1].grid(axis="y", alpha=0.3)
    handles = [Line2D([0], [0], marker="o", linestyle="", markerfacecolor=day_palette[b], markeredgecolor="black", label=b)
               for b in ["E1", "E2", "E3", "E4"]]
    axes[1].legend(handles=handles, title="Batch", frameon=False, loc="upper left")

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"fig2bc_ari_comparison.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {OUT_DIR / 'fig2bc_ari_comparison.png'}", flush=True)


def main():
    ann = load_annotations()
    raw_embs, scaled_embs = {}, {}
    for label, csv_name in [
        ("Standard SimCLR", "Standard_SimCLR.csv"),
        ("SI-SimCLR (ResNet18)", "SI_SimCLR.csv"),
        ("SI-SimCLR (ConvNeXt)", "SI_SimCLR_convnext_pico_scratch.csv"),
        ("SI-SimCLR (ViT-S/8)", "SI_SimCLR_vits_p8_scratch.csv"),
    ]:
        r, s = load_embedding_csv(ann, csv_name)
        raw_embs[label] = r
        scaled_embs[label] = s
        print(f"Loaded {label}: {r.shape}", flush=True)

    if not (OUT_DIR / "rankme_summary.csv").is_file():
        run_rankme(ann, raw_embs)
    else:
        print("Skipping RankMe (already saved)", flush=True)
    if not (OUT_DIR / "fig2a_backbones_umap.png").is_file():
        run_fig2a_umap(ann, scaled_embs)
    else:
        print("Skipping Fig 2A UMAP (already saved)", flush=True)
    run_fig2bc_ari(ann, scaled_embs)
    print("\n=== ALL BACKBONE ANALYSES COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
