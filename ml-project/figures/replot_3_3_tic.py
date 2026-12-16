#!/usr/bin/env python3
"""Redraw the per-batch atlas figures (report III-E) whose labels show the treatment, with "A1" displayed as "TIC".

* atlas_batch_{b}_umap.png / atlas_batch_{b}_enrichment_heatmap.png: plotting code of notebooks/replication_ot.ipynb
  (cells 4-5). Their inputs (2-D UMAP, Spectral-A substates) were never saved, so the frozen protocol of
  cells 1-3 is re-run (UMAP nn=15, md=0.1, seed 0; K by max modularity) and cached in figures/cache/.
  Labels are checked against the saved atlas_batch_summary.csv and atlas_batch_{b}_substate_composition.csv.
* atlas_batch_{b}_montage.png: notebook cell 6 (no treatment text; redrawn only to allow a higher dpi).
* advanced_ot/ot_alignment_fgw_couplings.{pdf,png}: plotting code of analysis/run_advanced_ot_3_3.py (figure B),
  redrawn from the saved Gamma_FGW_E1_to_*.csv and ot_alignment_cross_batch.csv.
* atlas_batch_{umap,enrichment_heatmap}_all_batches.{pdf,png}: the four batches in one full-width figure.
"""
import argparse
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from scipy import sparse
from scipy.sparse.linalg import eigsh
from scipy.spatial.distance import cdist
from scipy.stats import chi2_contingency, norm
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from umap import UMAP

from utils.embeddings_registry import load_annotations, load_embedding
from utils.mypalette import palette_mutcond, cell_line_palette
from tic_labels import relabel_figure_tic

plt.rcParams["pdf.fonttype"] = 42

# Frozen protocol settings (notebooks/replication_ot.ipynb, cell 1)
EMBEDDING_KEY = "si_simclr"
FROZEN_METHOD = "Spectral-A"
FROZEN_K_UMAP = 15
FROZEN_MIN_DIST = 0.1
SEED = 0
BATCH_ORDER = ["E1", "E4", "E2", "E3"]
K_SEARCH_RANGE = list(range(4, 15))

OUT_DIR = REPO_ROOT / "results" / "atlas_per_batch" / f"{EMBEDDING_KEY}_{FROZEN_METHOD.lower().replace('-', '_')}"
ADV_DIR = OUT_DIR / "advanced_ot"
CACHE = Path(__file__).resolve().parent / "cache" / f"atlas_batch_{EMBEDDING_KEY}_spectral_a.npz"


# ---------------------------------------------------------------- clustering (notebook cells 2-3)
def weighted_modularity(A_csr, labels):
    deg = np.asarray(A_csr.sum(axis=1)).ravel()
    two_m = float(deg.sum())
    if two_m <= 0:
        return 0.0
    q = 0.0
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        q += A_csr[idx][:, idx].sum() - (deg[idx].sum() ** 2) / two_m
    return float(q / two_m)


def normalized_laplacian_eigvecs(S, k_max):
    deg = np.asarray(S.sum(axis=1)).ravel()
    inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    D = sparse.diags(inv_sqrt)
    M = (D @ S @ D).tocsr()
    vals, vecs = eigsh(M, k=k_max, which="LA")
    order = np.argsort(vals)[::-1]
    return 1.0 - vals[order], vecs[:, order]


def cluster_batch_frozen(X):
    """Spectral-A branch of cluster_batch_frozen (K=None: blind max-modularity selection)."""
    reducer = UMAP(n_neighbors=FROZEN_K_UMAP, min_dist=FROZEN_MIN_DIST, n_components=2, random_state=SEED)
    Y = reducer.fit_transform(X)
    A = reducer.graph_.tocsr().astype(np.float64)
    A.setdiag(0.0)
    A.eliminate_zeros()
    _, eigvecs = normalized_laplacian_eigvecs(A, k_max=max(K_SEARCH_RANGE) + 2)

    def fit_for_k(k_val):
        U = eigvecs[:, :k_val].copy()
        norms = np.linalg.norm(U, axis=1, keepdims=True)
        U = np.divide(U, norms, out=np.zeros_like(U), where=norms > 1e-12)
        return KMeans(n_clusters=k_val, n_init=20, random_state=SEED).fit_predict(U)

    scan_rows = []
    for k_val in K_SEARCH_RANGE:
        lbl = fit_for_k(k_val)
        scan_rows.append({"K": k_val, "modularity_A": weighted_modularity(A, lbl), "sil_2d": float(silhouette_score(Y, lbl))})
    scan = pd.DataFrame(scan_rows)
    K = int(scan.loc[scan["modularity_A"].idxmax(), "K"])
    return Y, fit_for_k(K) + 1, K


def compute_enrichment_residuals(labels, true_series, alpha=0.05):
    tab = pd.crosstab(pd.Series(labels, name="substate"), true_series.reset_index(drop=True))
    chi2, pval, _, exp = chi2_contingency(tab.values, correction=False)
    obs = tab.values
    n = obs.sum()
    rs = obs.sum(axis=1, keepdims=True)
    cs = obs.sum(axis=0, keepdims=True)
    denom = np.sqrt(np.maximum(exp * (1.0 - rs / n) * (1.0 - cs / n), 1e-12))
    resid = pd.DataFrame((obs - exp) / denom, index=tab.index, columns=tab.columns)
    z_crit = float(norm.ppf(1.0 - alpha / (2.0 * resid.size)))
    return tab, resid, z_crit, pval


def load_batches(recompute=False):
    """Return {batch: (Y, df_b with 'substate', K)}; recomputes the frozen clustering if not cached."""
    ann = load_annotations()
    masks = {b: (ann["experiment"] == b).values for b in BATCH_ORDER}
    if CACHE.is_file() and not recompute:
        z = np.load(CACHE)
        out = {}
        for b in BATCH_ORDER:
            df_b = ann.loc[masks[b]].reset_index(drop=True)
            df_b["substate"] = z[f"labels_{b}"]
            out[b] = (z[f"Y_{b}"], df_b, int(z[f"K_{b}"]))
        return out
    X_all = load_embedding(ann, EMBEDDING_KEY, scale=True)
    out, arrays = {}, {}
    for b in BATCH_ORDER:  # same order as the notebook (ARPACK start vectors depend on call order)
        Y, labels, K = cluster_batch_frozen(X_all[masks[b]])
        df_b = ann.loc[masks[b]].reset_index(drop=True)
        df_b["substate"] = labels
        out[b] = (Y, df_b, K)
        arrays.update({f"Y_{b}": Y, f"labels_{b}": labels, f"K_{b}": K})
        print(f"{b}: N={len(df_b)} K={K}", flush=True)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, **arrays)
    return out


def check_against_saved(batches):
    """Reconstructed substates must reproduce the saved per-batch atlas tables."""
    summ = pd.read_csv(OUT_DIR / "atlas_batch_summary.csv").set_index("batch")
    for b, (_, df_b, K) in batches.items():
        comp = pd.read_csv(OUT_DIR / f"atlas_batch_{b}_substate_composition.csv").sort_values("substate")
        counts = df_b["substate"].value_counts().sort_index().values
        top_mc = df_b.groupby("substate")["mut_cond"].agg(lambda s: s.value_counts().index[0]).values
        ari = round(adjusted_rand_score(df_b["mut_cond"], df_b["substate"]), 3)
        ok = (K == summ.loc[b, "K_selected"] and np.array_equal(counts, comp["n_cells"].values)
              and np.array_equal(top_mc, comp["top_mut_cond"].str.split(" \\(").str[0].values)
              and ari == summ.loc[b, "ARI_mut_cond"])
        print(f"{b}: K={K} ARI_mut_cond={ari} matches saved tables: {ok}")
        assert ok, f"{b}: reconstructed substates differ from the saved per-batch atlas tables"


# ---------------------------------------------------------------- per-batch figures (notebook cells 4-5)
def plot_umap(b, Y, df_b, K, dpi):
    cl_pal = sns.color_palette("tab20", K) if K > 10 else sns.color_palette("tab10", K)

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    sns.scatterplot(x=Y[:, 0], y=Y[:, 1], hue=df_b["substate"], palette=cl_pal, s=8, alpha=0.55, lw=0, ax=axes[0])
    axes[0].set_title(f"{b} — {FROZEN_METHOD} Substates (K={K})")

    sns.scatterplot(x=Y[:, 0], y=Y[:, 1], hue=df_b["mut_cond"], palette=palette_mutcond, s=8, alpha=0.55, lw=0, ax=axes[1])
    axes[1].set_title(f"{b} — Biological Condition (mut_cond)")

    line_names = sorted(df_b["cell_line"].unique())
    fallback_cols = sns.color_palette("husl", len(line_names))
    line_pal = {ln: cell_line_palette.get(ln, fallback_cols[i]) for i, ln in enumerate(line_names)}
    sns.scatterplot(x=Y[:, 0], y=Y[:, 1], hue=df_b["cell_line"], palette=line_pal, s=8, alpha=0.55, lw=0, ax=axes[2])
    axes[2].set_title(f"{b} — Cell Line (Donor)")

    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7.5, markerscale=1.6, frameon=False)
    plt.tight_layout()
    relabel_figure_tic(fig)  # display "A1" as "TIC"
    fig.savefig(OUT_DIR / f"atlas_batch_{b}_umap.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_enrichment(b, df_b, dpi, exts=("png",)):
    tab_mc, resid_mc, z_crit, pval = compute_enrichment_residuals(df_b["substate"].values, df_b["mut_cond"])
    fig, ax = plt.subplots(figsize=(8.5, max(3.5, 0.42 * len(resid_mc))))
    sns.heatmap(resid_mc, cmap="RdBu_r", center=0, annot=True, fmt=".1f", linewidths=0.4, ax=ax)
    ax.set_title(f"{b} — Adjusted Pearson Residuals (Bonferroni |z| > {z_crit:.2f})")
    plt.tight_layout()
    relabel_figure_tic(fig)  # display "A1" as "TIC"
    for ext in exts:
        fig.savefig(OUT_DIR / f"atlas_batch_{b}_enrichment_heatmap.{ext}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_crop_montage(batch_name, X_b, df_b, dpi=160, n_examples=8):
    """Notebook cell 6: top-N crops closest to each substate centroid in the high-D embedding (no treatment labels)."""
    image_root = REPO_ROOT / "data" / "processed_crops" / "images"
    substates = sorted(df_b["substate"].unique())
    fig, axes = plt.subplots(len(substates), n_examples, figsize=(1.6 * n_examples, 1.6 * len(substates)))
    if len(substates) == 1:
        axes = np.expand_dims(axes, 0)
    for r, c_id in enumerate(substates):
        idx = np.where(df_b["substate"].values == c_id)[0]
        centroid = X_b[idx].mean(axis=0, keepdims=True)
        dists = cdist(X_b[idx], centroid).ravel()
        chosen = idx[np.argsort(dists)[:n_examples]]
        for c_i, row_idx in enumerate(chosen):
            ax = axes[r, c_i]
            img_path = image_root / os.path.basename(str(df_b.at[row_idx, "img_code"]))
            if img_path.is_file():
                ax.imshow(Image.open(img_path))
            ax.axis("off")
            if c_i == 0:
                ax.set_title(f"S{c_id} (n={len(idx)})", fontsize=9, loc="left")
    plt.suptitle(f"{batch_name} — Representative Crops per Substate ({EMBEDDING_KEY})", y=1.01)
    plt.tight_layout()
    relabel_figure_tic(fig)  # display "A1" as "TIC"
    fig.savefig(OUT_DIR / f"atlas_batch_{batch_name}_montage.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- FGW couplings (run_advanced_ot_3_3.py, figure B)
def plot_fgw_couplings(batches):
    df_e1 = batches["E1"][1]
    K1 = df_e1["substate"].nunique()
    l2_df = pd.read_csv(ADV_DIR / "ot_alignment_cross_batch.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))
    ct1 = pd.crosstab(df_e1["substate"], df_e1["mut_cond"]).reindex(index=np.arange(1, K1 + 1))
    e1_lbls = [f"S{i+1} ({ct1.iloc[i].idxmax().replace('untreated','UT').replace('A1 high','A1H').replace('A1 low','A1L')})" for i in range(K1)]

    for ax, tgt_b in zip(axes, ["E4", "E2", "E3"]):
        df_t = batches[tgt_b][1]
        K2 = df_t["substate"].nunique()
        ct2 = pd.crosstab(df_t["substate"], df_t["mut_cond"]).reindex(index=np.arange(1, K2 + 1))
        t_lbls = [f"S{j+1} ({ct2.iloc[j].idxmax().replace('untreated','UT').replace('A1 high','A1H').replace('A1 low','A1L')})" for j in range(K2)]
        G_fgw = pd.read_csv(ADV_DIR / f"Gamma_FGW_E1_to_{tgt_b}.csv", index_col=0).values
        G_plot = G_fgw * K1  # row-normalized (each E1 substate sums to 1)
        sns.heatmap(
            G_plot, cmap="magma_r", vmin=0.0, vmax=1.0, annot=True, fmt=".2f",
            annot_kws={"size": 6.8}, linewidths=0.4, cbar=(tgt_b == "E3"),
            cbar_kws={"label": "Row-norm. FGW coupling"} if tgt_b == "E3" else None, ax=ax,
        )
        ax.set_xticklabels(t_lbls, rotation=45, ha="right", fontsize=7.0)
        ax.set_yticklabels(e1_lbls if tgt_b == "E4" else [f"S{i+1}" for i in range(K1)], rotation=0, fontsize=7.2)
        sub_r = l2_df[(l2_df["target_batch"] == tgt_b) & (l2_df["method"] == "Fused GW (alpha=0.5)")].iloc[0]
        ax.set_title(
            f"E1 → {tgt_b} Fused GW (Label-Free)\nGenotype match: {sub_r['dom_geno_acc']:.0%} (soft {sub_r['soft_geno_acc']:.0%} vs {sub_r['chance_soft_geno']:.0%} chance)",
            fontsize=9.2, fontweight="bold",
        )
        ax.set_xlabel(f"{tgt_b} Substates", fontsize=8.5)
        ax.set_ylabel("E1 Substates" if tgt_b == "E4" else "", fontsize=8.5)
    plt.tight_layout()
    relabel_figure_tic(fig)  # display "A1" as "TIC"
    for ext in ("pdf", "png"):
        fig.savefig(ADV_DIR / f"ot_alignment_fgw_couplings.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- combined full-width (7 in) appendix figures
def _axes_in(fig, x, y, w, h):
    """Add axes at (x, y, w, h) given in inches from the top-left corner."""
    W, H = fig.get_size_inches()
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])


def plot_umap_all(batches, out_stem):
    """Per-batch atlas UMAPs of the four batches (rows) x substates / condition / cell line (columns), same colours as the per-batch figures."""
    P, title_h, row_gap, top, bottom = 1.66, 0.2, 0.1, 0.05, 0.32
    x_cols = [0.05, 0.05 + P + 0.7, 0.05 + 2 * P + 0.7 + 0.14]
    H = top + len(BATCH_ORDER) * (title_h + P + row_gap) + bottom
    with plt.rc_context({"font.size": 6.5, "axes.titlesize": 7, "legend.fontsize": 6, "axes.linewidth": 0.6}):
        fig = plt.figure(figsize=(7.0, H))
        cond_order = []
        for r, b in enumerate(BATCH_ORDER):
            Y, df_b, K = batches[b]
            y0 = top + r * (title_h + P + row_gap) + title_h
            cl_pal = sns.color_palette("tab20", K) if K > 10 else sns.color_palette("tab10", K)
            line_names = sorted(df_b["cell_line"].unique())
            fallback_cols = sns.color_palette("husl", len(line_names))
            line_pal = {ln: cell_line_palette.get(ln, fallback_cols[i]) for i, ln in enumerate(line_names)}
            panels = [
                (df_b["substate"].values, {k: cl_pal[k - 1] for k in range(1, K + 1)}, f"{b}: {FROZEN_METHOD} substates (K={K})"),
                (df_b["mut_cond"].values, palette_mutcond, f"{b}: condition"),
                (df_b["cell_line"].values, line_pal, f"{b}: cell line (donor)"),
            ]
            for c, (vals, pal, title) in enumerate(panels):
                ax = _axes_in(fig, x_cols[c], y0, P, P)
                ax.scatter(Y[:, 0], Y[:, 1], c=[pal[v] for v in vals], s=1.2, alpha=0.55, lw=0, rasterized=True)
                ax.set_xticks([]); ax.set_yticks([])
                ax.set_title(title, pad=3)
                levels = list(pd.unique(vals))  # seaborn legend order: numeric sorted, else order of appearance
                if c == 0:
                    levels = sorted(levels)
                if c == 1:
                    cond_order += [l for l in levels if l not in cond_order]
                    continue
                handles = [plt.Line2D([0], [0], marker="o", ls="", ms=3.2, mfc=pal[l], mec="none", alpha=0.8, label=str(l)) for l in levels]
                ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False,
                          ncol=2 if len(levels) > 10 else 1, handletextpad=0.1, columnspacing=0.6, labelspacing=0.35, borderaxespad=0.2)
        handles = [plt.Line2D([0], [0], marker="o", ls="", ms=3.6, mfc=palette_mutcond[l], mec="none", label=l) for l in cond_order]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=len(handles), frameon=False,
                   handletextpad=0.2, columnspacing=1.2, title="Condition (genotype_treatment)", title_fontsize=6.5)
        relabel_figure_tic(fig)  # display "A1" as "TIC"
        fig.savefig(out_stem.with_suffix(".pdf"), dpi=300)
        fig.savefig(out_stem.with_suffix(".png"), dpi=300)
        plt.close(fig)


def plot_enrichment_all(batches, out_stem):
    """Per-batch atlas enrichment heatmaps of the four batches in a 2 x 2 grid with equal cell size (one colour scale per batch, as in the per-batch figures)."""
    cell_w, cell_h = 0.4, 0.165
    tick_h, title_h, left, cbar_gap, cbar_w = 0.9, 0.22, 0.42, 0.08, 0.08
    col_x = [left, left + 6 * cell_w + 0.75 + left]
    resid = {}
    for b in BATCH_ORDER:
        df_b = batches[b][1]
        _, r, z_crit, _ = compute_enrichment_residuals(df_b["substate"].values, df_b["mut_cond"])
        resid[b] = (r, z_crit)
    grid = [BATCH_ORDER[:2], BATCH_ORDER[2:]]
    row_h = [max(len(resid[b][0]) for b in row) * cell_h for row in grid]
    H = sum(title_h + h + tick_h for h in row_h) + 0.05
    with plt.rc_context({"font.size": 6.5, "axes.titlesize": 7}):
        fig = plt.figure(figsize=(7.0, H))
        y = 0.0
        for row, rh in zip(grid, row_h):
            for c, b in enumerate(row):
                r, z_crit = resid[b]
                w, h = r.shape[1] * cell_w, r.shape[0] * cell_h
                ax = _axes_in(fig, col_x[c], y + title_h, w, h)
                cax = _axes_in(fig, col_x[c] + w + cbar_gap, y + title_h, cbar_w, h)
                sns.heatmap(r, cmap="RdBu_r", center=0, annot=True, fmt=".1f", linewidths=0.4,
                            annot_kws={"size": 6.0}, ax=ax, cbar_ax=cax)
                cax.tick_params(labelsize=6, length=2, width=0.5)
                ax.tick_params(length=2, width=0.5, labelsize=6.5)
                ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
                ax.set_xlabel("")
                ax.set_ylabel("Substate")
                ax.set_title(f"{b}: adjusted Pearson residuals (Bonferroni |z| > {z_crit:.2f})", loc="left", pad=4)
            y += title_h + rh + tick_h
        relabel_figure_tic(fig)  # display "A1" as "TIC"
        fig.savefig(out_stem.with_suffix(".pdf"))
        fig.savefig(out_stem.with_suffix(".png"), dpi=300)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--recompute", action="store_true", help="re-run the frozen clustering even if cached")
    ap.add_argument("--dpi", type=int, default=180, help="PNG dpi of the per-batch atlas figures (notebook: 180)")
    ap.add_argument("--only", nargs="*", default=["umap", "enrichment", "montage", "fgw", "combined"])
    ap.add_argument("--montage-dpi", type=int, default=160, help="PNG dpi of the crop montage (notebook: 160)")
    ap.add_argument("--montage-batches", nargs="*", default=["E1"])
    args = ap.parse_args()

    batches = load_batches(recompute=args.recompute)
    check_against_saved(batches)
    for b in BATCH_ORDER:
        Y, df_b, K = batches[b]
        if "umap" in args.only:
            plot_umap(b, Y, df_b, K, args.dpi)
        if "enrichment" in args.only:
            plot_enrichment(b, df_b, args.dpi, exts=("png", "pdf"))
    if "montage" in args.only:
        ann = load_annotations()
        X_all = load_embedding(ann, EMBEDDING_KEY, scale=True)
        for b in args.montage_batches:
            plot_crop_montage(b, X_all[(ann["experiment"] == b).values], batches[b][1], dpi=args.montage_dpi)
    if "fgw" in args.only:
        plot_fgw_couplings(batches)
    if "combined" in args.only:
        plot_umap_all(batches, OUT_DIR / "atlas_batch_umap_all_batches")
        plot_enrichment_all(batches, OUT_DIR / "atlas_batch_enrichment_heatmap_all_batches")
    print(f"Saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
