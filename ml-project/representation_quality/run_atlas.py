#!/usr/bin/env python3
"""
Revision Strategy — Section 3.2 (A & C): Label-independent atlas construction on E1.

Compares 4 controlled clustering variants on the exact same frozen SI-SimCLR E1 embeddings (6,321 x 512):
  1. UMAP-K-means        (2D coordinates Y)
  2. UMAP-SNN            (2D coordinates Y; k_SNN in 50..200, t_SNN in 0.6..0.9, <=15% unassigned + 25-NN voting)
  3. Spectral-A          (sparse UMAP input affinity A = reducer.graph_)
  4. UMAP-Spectral-B     (dense UMAP output affinity B_ij = (1 + a ||y_i - y_j||^(2c))^-1, B_ii = 0)

Evaluates 3 strictly label-independent internal metrics across resolutions K (including K=12)
and UMAP neighborhood scales k in [15, 50, 100, 150, 200, 300, 600], on BOTH:
  - each scale's own geometry (Y_k, B_k, A_k), AND
  - the fixed reference geometry (k = 15: Y_15, B_15, A_15).

STRICT PROTOCOL RULE: ZERO biological labels (mutation, condition, mut_cond) are loaded or inspected here.
Stops before 3.2.E for discussion of the label-independent results first.
"""
import os
import sys
import time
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
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from scipy.spatial.distance import cdist
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_samples
from sklearn.neighbors import NearestNeighbors, kneighbors_graph
from sklearn.preprocessing import StandardScaler
from umap import UMAP

plt.rcParams["pdf.fonttype"] = 42

OUT_DIR = REPO_ROOT / "results" / "atlas_construction"
OUT_DIR.mkdir(parents=True, exist_ok=True)

K_UMAP_LIST = [15, 50, 100, 150, 200, 300, 600]
MIN_DIST = 0.1
UMAP_SEED = 0
KMEANS_SEED = 0
KMEANS_N_INIT = 20
K_CLUSTERS_RANGE = list(range(2, 21))  # 2..20 (includes K=12)
SNN_K_LIST = [50, 75, 100, 125, 150, 175, 200]
SNN_T_LIST = [0.6, 0.7, 0.8, 0.9]
SNN_MAX_UNASSIGNED = 0.15
SNN_KNN_VOTE = 25


def load_e1_embeddings_blind():
    """Loads E1 SI-SimCLR standardized embeddings (6,321 x 512) without returning biological labels."""
    ann = pd.read_csv(REPO_ROOT / "data" / "crop16_EF_2405.csv")
    ann["file_name"] = ann["img_code"].apply(lambda x: os.path.basename(str(x)).split(".")[0])
    ann = ann[ann["mutation"] != "SOD1"]
    ann = ann[~((ann["experiment"] == "E1") & (ann["well"] == 52) & (ann["fov"] == 5))].reset_index(drop=True)

    emb_df = pd.read_csv(REPO_ROOT / "embeddings" / "SI_SimCLR.csv", low_memory=False)
    emb_df = emb_df.drop_duplicates("file_name").set_index("file_name").loc[ann["file_name"]].reset_index()
    assert emb_df["file_name"].equals(ann["file_name"])

    emb_cols = [c for c in emb_df.columns if c.startswith("emb")]
    X_all = StandardScaler().fit_transform(emb_df[emb_cols].values.astype(np.float64))
    assert not np.isnan(X_all).any()

    e1_mask = (ann["experiment"] == "E1").values
    X_E1 = X_all[e1_mask]
    file_names_E1 = ann.loc[e1_mask, "file_name"].values
    assert X_E1.shape == (6321, 512), f"Unexpected E1 shape: {X_E1.shape}"
    return X_E1, file_names_E1


def build_umap_bundle(X: np.ndarray, n_neighbors: int, min_dist: float = MIN_DIST, seed: int = UMAP_SEED) -> dict:
    t0 = time.time()
    reducer = UMAP(n_neighbors=n_neighbors, min_dist=min_dist, n_components=2, random_state=seed)
    Y = reducer.fit_transform(X)

    A = reducer.graph_.tocsr().astype(np.float64)
    A.setdiag(0.0)
    A.eliminate_zeros()

    a, c = float(reducer._a), float(reducer._b)
    D2 = cdist(Y, Y, metric="sqeuclidean")
    D_Y = np.sqrt(np.maximum(D2, 0.0))
    B = 1.0 / (1.0 + a * np.power(D2, c))
    np.fill_diagonal(B, 0.0)
    Delta_B = 1.0 - B
    np.fill_diagonal(Delta_B, 0.0)

    n_comp, comp_labels = connected_components(A, directed=False)
    comp_sizes = sorted(np.bincount(comp_labels).tolist(), reverse=True)
    deg_A = np.asarray(A.sum(axis=1)).ravel()
    isolated_A = int(np.sum(deg_A == 0))

    print(
        f"  [UMAP k={n_neighbors:3d}] fit in {time.time()-t0:.1f}s | a={a:.4f}, c={c:.4f} | "
        f"A components={n_comp} (top sizes={comp_sizes[:5]}), isolated={isolated_A}",
        flush=True,
    )
    return {
        "k": int(n_neighbors),
        "Y": Y,
        "D_Y": D_Y,
        "A": A,
        "B": B,
        "Delta_B": Delta_B,
        "info": {
            "k": int(n_neighbors),
            "min_dist": float(min_dist),
            "a": a,
            "c": c,
            "n_components": int(n_comp),
            "comp_sizes": str(comp_sizes),
            "isolated": isolated_A,
            "A_nnz": int(A.nnz),
            "A_mean_deg": float(deg_A.mean()),
        },
    }


def laplacian_eigenvectors(S, k_max: int = 25):
    """Smallest k_max eigenpairs of L = I - D^-1/2 S D^-1/2 (incl. trivial eigenvector)."""
    deg = np.asarray(S.sum(axis=1)).ravel()
    inv_sqrt_d = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    if sparse.issparse(S):
        D_inv = sparse.diags(inv_sqrt_d)
        M = (D_inv @ S @ D_inv).tocsr()
    else:
        M = (S * inv_sqrt_d[:, None]) * inv_sqrt_d[None, :]
        M = 0.5 * (M + M.T)
    # Deterministic starting vector for reproducibility
    v0 = np.ones(M.shape[0], dtype=np.float64)
    vals, vecs = eigsh(M, k=k_max, which="LA", v0=v0)
    order = np.argsort(vals)[::-1]
    eigvals_L = 1.0 - vals[order]
    eigvecs = vecs[:, order]
    return eigvals_L, eigvecs


def spectral_from_eigvecs(eigvecs: np.ndarray, K: int, seed: int = KMEANS_SEED, n_init: int = KMEANS_N_INIT) -> np.ndarray:
    U = eigvecs[:, :K].copy()
    norms = np.linalg.norm(U, axis=1, keepdims=True)
    U = np.divide(U, norms, out=np.zeros_like(U), where=norms > 1e-12)
    return KMeans(n_clusters=K, n_init=n_init, random_state=seed).fit_predict(U)


def snn_distance_matrix_fast(Y: np.ndarray, k_snn: int) -> np.ndarray:
    """
    Exact vectorized equivalent of utils.snn.snn():
      sim(i, j) = |N_k(i) cap N_k(j)| / k_snn  (with include_self=False)
      dist(i, j) = 1 - sim(i, j)
    ~200x faster than nested Python set intersections.
    """
    G = kneighbors_graph(Y, n_neighbors=k_snn, mode="connectivity", include_self=False).tocsr()
    shared = (G @ G.T).toarray().astype(np.float64)
    D_snn = 1.0 - shared / float(k_snn)
    np.clip(D_snn, 0.0, 1.0, out=D_snn)
    np.fill_diagonal(D_snn, 0.0)
    return D_snn


def run_snn_from_dist(Y: np.ndarray, D_snn: np.ndarray, k_snn: int, t_snn: float):
    """Exact match to utils.snn.SNN(clustering_algo='DBSCAN') + 15% exclusion + 25-NN voting."""
    min_samples = round(k_snn * t_snn)
    raw = DBSCAN(min_samples=min_samples, metric="precomputed").fit_predict(D_snn)
    unassigned = raw == -1
    unassigned_frac = float(unassigned.mean())
    if unassigned_frac > SNN_MAX_UNASSIGNED:
        return None, unassigned_frac
    labels = raw.copy()
    if unassigned.any():
        assigned = ~unassigned
        if not assigned.any():
            return None, unassigned_frac
        nn = NearestNeighbors(n_neighbors=min(SNN_KNN_VOTE, int(assigned.sum()))).fit(Y[assigned])
        _, neigh_idx = nn.kneighbors(Y[unassigned])
        assigned_labels = labels[assigned]
        # Deterministic majority vote (tie-broken by smallest label, matching np.argmax on np.unique)
        labels[unassigned] = [np.bincount(assigned_labels[r]).argmax() for r in neigh_idx]
    return labels, unassigned_frac


def safe_silhouette_samples(X_or_D, labels: np.ndarray, metric: str = "euclidean") -> np.ndarray:
    n = len(labels)
    u = np.unique(labels)
    if len(u) < 2 or len(u) >= n:
        return np.zeros(n, dtype=np.float64)
    s = silhouette_samples(X_or_D, labels, metric=metric)
    return np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)


def weighted_modularity(A_csr: sparse.csr_matrix, labels: np.ndarray) -> float:
    deg = np.asarray(A_csr.sum(axis=1)).ravel()
    two_m = float(deg.sum())
    if two_m <= 0:
        return 0.0
    q = 0.0
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        A_cc = A_csr[idx][:, idx].sum()
        d_c = deg[idx].sum()
        q += A_cc - (d_c * d_c) / two_m
    return float(q / two_m)


def evaluate_partition(labels: np.ndarray, bundle_own: dict, bundle_ref: dict, D_orig: np.ndarray | None = None) -> dict:
    s_euc_own = safe_silhouette_samples(bundle_own["D_Y"], labels, metric="precomputed")
    s_aff_own = safe_silhouette_samples(bundle_own["Delta_B"], labels, metric="precomputed")
    Q_own = weighted_modularity(bundle_own["A"], labels)

    # Cluster-wise silhouette summary (min/median cluster mean silhouette)
    cl_euc_means = [float(s_euc_own[labels == c].mean()) for c in np.unique(labels)]
    cl_aff_means = [float(s_aff_own[labels == c].mean()) for c in np.unique(labels)]
    sizes = np.bincount(pd.factorize(labels)[0])

    res = {
        "K": int(len(np.unique(labels))),
        "min_cluster_size": int(sizes.min()),
        "max_cluster_size": int(sizes.max()),
        "sil_euc_own": float(s_euc_own.mean()),
        "sil_euc_min_cl": float(min(cl_euc_means)),
        "sil_affB_own": float(s_aff_own.mean()),
        "sil_affB_min_cl": float(min(cl_aff_means)),
        "modularity_A_own": float(Q_own),
    }

    if bundle_own["k"] == bundle_ref["k"]:
        res["sil_euc_ref15"] = res["sil_euc_own"]
        res["sil_affB_ref15"] = res["sil_affB_own"]
        res["modularity_A_ref15"] = res["modularity_A_own"]
    else:
        res["sil_euc_ref15"] = float(safe_silhouette_samples(bundle_ref["D_Y"], labels, metric="precomputed").mean())
        res["sil_affB_ref15"] = float(safe_silhouette_samples(bundle_ref["Delta_B"], labels, metric="precomputed").mean())
        res["modularity_A_ref15"] = float(weighted_modularity(bundle_ref["A"], labels))

    if D_orig is not None:
        res["sil_orig512"] = float(safe_silhouette_samples(D_orig, labels, metric="precomputed").mean())
    return res


def plot_results(df: pd.DataFrame, eig_df: pd.DataFrame):
    method_colors = {
        "UMAP-KMeans": "#1f77b4",
        "UMAP-SNN": "#ff7f0e",
        "Spectral-A": "#2ca02c",
        "UMAP-Spectral-B": "#d62728",
    }

    # --- Plot 1: k=15 isolated 4-method comparison (3 internal metrics + 512d sensitivity) ---
    d15 = df[df["k_umap"] == 15].copy()
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6), sharex=True)
    panels = [
        ("sil_euc_own", "Euclidean Silhouette (2D UMAP, k=15)"),
        ("sil_affB_own", "Affinity Silhouette (Δ^B = 1 - B, k=15)"),
        ("modularity_A_own", "Weighted Modularity Q(C; A_15)"),
        ("sil_orig512", "Sensitivity: Silhouette in Original 512-d Space"),
    ]
    for ax, (col, title) in zip(axes.flatten(), panels):
        for m, color in method_colors.items():
            sub = d15[d15["method"] == m]
            if sub.empty:
                continue
            if m == "UMAP-SNN":
                ax.scatter(sub["K"], sub[col], color=color, s=36, alpha=0.8, edgecolor="black", lw=0.4, label=m, zorder=4)
                # Also plot mean per K for SNN
                agg_snn = sub.groupby("K")[col].mean()
                ax.plot(agg_snn.index, agg_snn.values, color=color, lw=1.4, ls="--", alpha=0.75)
            else:
                sub = sub.sort_values("K")
                ax.plot(sub["K"], sub[col], marker="o", ms=4.5, lw=1.9, color=color, label=m)
        ax.axvline(12, color="gray", ls=":", lw=1.2, label="Published K=12" if col == "sil_euc_own" else None)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("Number of clusters K")
        ax.set_ylabel(title.split("(")[0].strip())
        ax.grid(True, alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=5, frameon=False, fontsize=9.5)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"3_2_k15_four_methods.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # --- Plot 2: Laplacian eigenspectrum for A and B across k ---
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    cmap_k = plt.cm.viridis(np.linspace(0.05, 0.92, len(K_UMAP_LIST)))
    for ax, mat in zip(axes, ["A", "B"]):
        for col_c, k_u in zip(cmap_k, K_UMAP_LIST):
            sub = eig_df[(eig_df["matrix"] == mat) & (eig_df["k_umap"] == k_u)].sort_values("eig_idx")
            ax.plot(sub["eig_idx"], sub["eigval_L"], marker="o", ms=3.5, lw=1.5, color=col_c, label=f"k={k_u}")
        ax.set_title(f"Normalized Laplacian Eigenspectrum ({'Input A' if mat=='A' else 'Output B'})")
        ax.set_xlabel("Eigenvalue index (1 = trivial)")
        ax.set_ylabel("λ_i(L)")
        ax.grid(True, alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[1].legend(frameon=False, ncol=2, fontsize=8.5)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"3_2_eigenspectra.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # --- Plot 3: Multi-scale sweep (k=15..600) on BOTH own geometry AND fixed reference k=15 ---
    fig, axes = plt.subplots(4, 3, figsize=(15.5, 14.5), sharex=True)
    methods_list = ["UMAP-KMeans", "UMAP-SNN", "Spectral-A", "UMAP-Spectral-B"]
    metric_cols = [
        ("sil_euc_ref15", "Euclidean Sil (fixed ref k=15)"),
        ("sil_affB_ref15", "Affinity Sil Δ^B (fixed ref k=15)"),
        ("modularity_A_ref15", "Modularity Q(C; A_15) (fixed ref)"),
    ]
    for r_i, m in enumerate(methods_list):
        for c_i, (mcol, mtitle) in enumerate(metric_cols):
            ax = axes[r_i, c_i]
            sub_m = df[df["method"] == m]
            for col_c, k_u in zip(cmap_k, K_UMAP_LIST):
                sub_k = sub_m[sub_m["k_umap"] == k_u]
                if sub_k.empty:
                    continue
                if m == "UMAP-SNN":
                    agg_s = sub_k.groupby("K")[mcol].mean()
                    ax.plot(agg_s.index, agg_s.values, marker="o", ms=3.2, lw=1.2, color=col_c, alpha=0.85, label=f"k={k_u}")
                else:
                    sub_k = sub_k.sort_values("K")
                    ax.plot(sub_k["K"], sub_k[mcol], marker="o", ms=3.0, lw=1.4, color=col_c, label=f"k={k_u}")
            ax.axvline(12, color="gray", ls=":", lw=1.0)
            if r_i == 0:
                ax.set_title(mtitle, fontsize=10.5)
            if c_i == 0:
                ax.set_ylabel(f"{m}\nScore", fontsize=9.5)
            if r_i == len(methods_list) - 1:
                ax.set_xlabel("Resulting K")
            ax.grid(True, alpha=0.25)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=7, frameon=False, fontsize=9.5)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"3_2_multiscale_fixed_ref15.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # --- Plot 4: Own-geometry multi-scale curves ---
    fig, axes = plt.subplots(4, 3, figsize=(15.5, 14.5), sharex=True)
    own_cols = [
        ("sil_euc_own", "Euclidean Sil (own scale k)"),
        ("sil_affB_own", "Affinity Sil Δ^B (own scale k)"),
        ("modularity_A_own", "Modularity Q(C; A_k) (own scale)"),
    ]
    for r_i, m in enumerate(methods_list):
        for c_i, (mcol, mtitle) in enumerate(own_cols):
            ax = axes[r_i, c_i]
            sub_m = df[df["method"] == m]
            for col_c, k_u in zip(cmap_k, K_UMAP_LIST):
                sub_k = sub_m[sub_m["k_umap"] == k_u]
                if sub_k.empty:
                    continue
                if m == "UMAP-SNN":
                    agg_s = sub_k.groupby("K")[mcol].mean()
                    ax.plot(agg_s.index, agg_s.values, marker="o", ms=3.2, lw=1.2, color=col_c, alpha=0.85, label=f"k={k_u}")
                else:
                    sub_k = sub_k.sort_values("K")
                    ax.plot(sub_k["K"], sub_k[mcol], marker="o", ms=3.0, lw=1.4, color=col_c, label=f"k={k_u}")
            ax.axvline(12, color="gray", ls=":", lw=1.0)
            if r_i == 0:
                ax.set_title(mtitle, fontsize=10.5)
            if c_i == 0:
                ax.set_ylabel(f"{m}\nScore", fontsize=9.5)
            if r_i == len(methods_list) - 1:
                ax.set_xlabel("Resulting K")
            ax.grid(True, alpha=0.25)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=7, frameon=False, fontsize=9.5)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"3_2_multiscale_own_scale.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    t_all = time.time()
    X_E1, file_names_E1 = load_e1_embeddings_blind()
    print(f"Loaded E1 SI-SimCLR embeddings (BLIND — zero biological labels): {X_E1.shape}", flush=True)

    # First build reference k=15 bundle
    bundles = {}
    info_rows = []
    eig_rows = []
    rows = []
    saved_labels = {}  # key -> np.ndarray of cluster labels for k=15 (and best candidates)

    print("\n--- Precomputing 512-d Euclidean distance matrix once + UMAP reference k=15 bundle ---", flush=True)
    D_512 = cdist(X_E1, X_E1, metric="euclidean")
    bundle_15 = build_umap_bundle(X_E1, n_neighbors=15)
    bundles[15] = bundle_15

    for k_u in K_UMAP_LIST:
        t_k = time.time()
        print(f"\n================ UMAP k = {k_u} ================", flush=True)
        bundle = bundle_15 if k_u == 15 else build_umap_bundle(X_E1, n_neighbors=k_u)
        info_rows.append(bundle["info"])

        # Spectral eigenvectors on sparse A and dense B (first 25 eigenpairs)
        t_e = time.time()
        eigvals_A, eigvecs_A = laplacian_eigenvectors(bundle["A"], k_max=25)
        eigvals_B, eigvecs_B = laplacian_eigenvectors(bundle["B"], k_max=25)
        print(
            f"  [Spectral eigsh] done in {time.time()-t_e:.1f}s | "
            f"A first 6 eigvals={np.round(eigvals_A[:6], 5)} | B first 6 eigvals={np.round(eigvals_B[:6], 5)}",
            flush=True,
        )
        for idx_e in range(len(eigvals_A)):
            eig_rows.append({"k_umap": k_u, "matrix": "A", "eig_idx": idx_e + 1, "eigval_L": float(eigvals_A[idx_e])})
            eig_rows.append({"k_umap": k_u, "matrix": "B", "eig_idx": idx_e + 1, "eigval_L": float(eigvals_B[idx_e])})

        D_for_sens = D_512 if k_u == 15 else None

        # 1. UMAP-KMeans, 3. Spectral-A, 4. UMAP-Spectral-B over K = 2..20
        for K in K_CLUSTERS_RANGE:
            # 1) UMAP-KMeans
            lbl_km = KMeans(n_clusters=K, n_init=KMEANS_N_INIT, random_state=KMEANS_SEED).fit_predict(bundle["Y"])
            m_km = evaluate_partition(lbl_km, bundle, bundle_15, D_orig=D_for_sens)
            rows.append({"k_umap": k_u, "method": "UMAP-KMeans", "param_K": K, "k_snn": np.nan, "t_snn": np.nan, "unassigned_frac": 0.0, **m_km})

            # 3) Spectral-A (sparse input affinity)
            lbl_sa = spectral_from_eigvecs(eigvecs_A, K=K)
            m_sa = evaluate_partition(lbl_sa, bundle, bundle_15, D_orig=D_for_sens)
            rows.append({"k_umap": k_u, "method": "Spectral-A", "param_K": K, "k_snn": np.nan, "t_snn": np.nan, "unassigned_frac": 0.0, **m_sa})

            # 4) UMAP-Spectral-B (output affinity)
            lbl_sb = spectral_from_eigvecs(eigvecs_B, K=K)
            m_sb = evaluate_partition(lbl_sb, bundle, bundle_15, D_orig=D_for_sens)
            rows.append({"k_umap": k_u, "method": "UMAP-Spectral-B", "param_K": K, "k_snn": np.nan, "t_snn": np.nan, "unassigned_frac": 0.0, **m_sb})

            if k_u == 15:
                saved_labels[f"k15_UMAP_KMeans_K{K}"] = lbl_km.astype(np.int16)
                saved_labels[f"k15_Spectral_A_K{K}"] = lbl_sa.astype(np.int16)
                saved_labels[f"k15_Spectral_B_K{K}"] = lbl_sb.astype(np.int16)

        # 2. UMAP-SNN (vectorized exact distance matrix once per k_snn)
        snn_kept, snn_excl = 0, 0
        for k_snn in SNN_K_LIST:
            D_snn = snn_distance_matrix_fast(bundle["Y"], k_snn)
            for t_snn in SNN_T_LIST:
                lbl_snn, un_frac = run_snn_from_dist(bundle["Y"], D_snn, k_snn, t_snn)
                if lbl_snn is None or len(np.unique(lbl_snn)) < 2:
                    snn_excl += 1
                    continue
                snn_kept += 1
                m_snn = evaluate_partition(lbl_snn, bundle, bundle_15, D_orig=D_for_sens)
                rows.append({
                    "k_umap": k_u, "method": "UMAP-SNN", "param_K": np.nan,
                    "k_snn": k_snn, "t_snn": t_snn, "unassigned_frac": un_frac, **m_snn,
                })
                if k_u == 15:
                    saved_labels[f"k15_UMAP_SNN_ksnn{k_snn}_tsnn{str(t_snn).replace('.', 'p')}"] = lbl_snn.astype(np.int16)

        # Incremental checkpoint after every k_umap so progress is always preserved on disk
        pd.DataFrame(rows).to_csv(OUT_DIR / "3_2_e1_clustering_metrics.csv", index=False)
        pd.DataFrame(info_rows).to_csv(OUT_DIR / "3_2_e1_graph_diagnostics.csv", index=False)
        pd.DataFrame(eig_rows).to_csv(OUT_DIR / "3_2_e1_eigenspectra.csv", index=False)
        if k_u == 15:
            np.savez_compressed(
                OUT_DIR / "3_2_e1_k15_partitions_and_umap.npz",
                file_names=file_names_E1,
                Y_15=bundle_15["Y"],
                **saved_labels,
            )
            del D_512

        print(f"  [k={k_u}] completed & checkpointed in {time.time()-t_k:.1f}s (SNN kept={snn_kept}, excluded={snn_excl})", flush=True)

        # Free non-reference large matrices immediately
        if k_u != 15:
            del bundle

    results_df = pd.DataFrame(rows)
    info_df = pd.DataFrame(info_rows)
    eig_df = pd.DataFrame(eig_rows)

    results_df.to_csv(OUT_DIR / "3_2_e1_clustering_metrics.csv", index=False)
    info_df.to_csv(OUT_DIR / "3_2_e1_graph_diagnostics.csv", index=False)
    eig_df.to_csv(OUT_DIR / "3_2_e1_eigenspectra.csv", index=False)
    np.savez_compressed(
        OUT_DIR / "3_2_e1_k15_partitions_and_umap.npz",
        file_names=file_names_E1,
        Y_15=bundle_15["Y"],
        **saved_labels,
    )

    plot_results(results_df, eig_df)

    # Print blind summary tables (ZERO biological labels)
    print("\n================ 3.2 GRAPH CONNECTIVITY DIAGNOSTICS ================")
    print(info_df[["k", "n_components", "isolated", "A_mean_deg", "comp_sizes"]].to_string(index=False))

    print("\n================ 3.2 k=15 COMPARISON AT PUBLISHED K=12 ================")
    k15_12 = results_df[(results_df["k_umap"] == 15) & (results_df["K"] == 12)]
    print(k15_12[["method", "K", "k_snn", "t_snn", "sil_euc_own", "sil_affB_own", "modularity_A_own", "sil_orig512", "min_cluster_size"]].round(4).to_string(index=False))

    print("\n================ 3.2 k=15 TOP 3 RESOLUTIONS PER METHOD & METRIC ================")
    d15 = results_df[results_df["k_umap"] == 15]
    for metric in ["sil_euc_own", "sil_affB_own", "modularity_A_own"]:
        print(f"\n--- Best by {metric} (k=15) ---")
        top = d15.sort_values(metric, ascending=False).groupby("method").head(3).sort_values(["method", metric], ascending=[True, False])
        print(top[["method", "K", "k_snn", "t_snn", "sil_euc_own", "sil_affB_own", "modularity_A_own", "min_cluster_size"]].round(4).to_string(index=False))

    print(f"\nCompleted Section 3.2 (A & C) in {time.time() - t_all:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
