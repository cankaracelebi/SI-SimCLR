#!/usr/bin/env python3
"""
Level 1 & Level 2 Advanced Optimal Transport evaluation for Section 3.3 (E1 -> E4, E2, E3).

Level 1 (Within-batch OT comparison — completely label-free):
  - Baseline: Euclidean exact Partial-OT (already saved)
  - Cosine + Entropic Partial-OT (L2-normalized embeddings, smooth Sinkhorn partial OT)
  - Cosine + Unbalanced Sinkhorn OT (L2-normalized embeddings, KL marginal relaxation)

Level 2 (Direct Cross-Batch Label-Free Landscape Alignment: E1 -> E4, E2, E3):
  - Feature OT: cell-cloud Sinkhorn Wasserstein distance between E1 substates and target batch substates
  - Pure Gromov-Wasserstein (GW): aligns intra-batch OT graph structure ONLY (immune to batch shifts)
  - Fused Gromov-Wasserstein (FGW, alpha=0.5): aligns both cell morphology AND OT graph structure jointly
  - Evaluated post-hoc against permutation/random-chance baselines on genotype & condition agreement!
"""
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
import ot
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import sparse
from scipy.sparse.linalg import eigsh
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr, spearmanr
from sklearn.cluster import KMeans
from umap import UMAP

from utils.embeddings_registry import load_annotations, load_embedding

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

BASE_DIR = REPO_ROOT / "results" / "section_3_3" / "si_simclr_spectral_a"
ADV_DIR = BASE_DIR / "advanced_ot"
ADV_DIR.mkdir(parents=True, exist_ok=True)

BATCH_ORDER = ["E1", "E4", "E2", "E3"]
COND_ORDER_6 = [
    "CTRL_untreated", "CTRL_A1 low", "CTRL_A1 high",
    "VCP_untreated", "VCP_A1 low", "VCP_A1 high",
]
COND_ORDER_4 = [
    "CTRL_untreated", "CTRL_A1 high",
    "VCP_untreated", "VCP_A1 high",
]


def normalized_laplacian_eigvecs(A_csr, k_max: int):
    deg = np.asarray(A_csr.sum(axis=1)).ravel()
    inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    D = sparse.diags(inv_sqrt)
    M = (D @ A_csr @ D).tocsr()
    vals, vecs = eigsh(M, k=k_max, which="LA")
    order = np.argsort(vals)[::-1]
    return 1.0 - vals[order], vecs[:, order]


def reconstruct_spectral_a_labels(X_b: np.ndarray, K: int, k_umap: int = 15, min_dist: float = 0.1, seed: int = 0):
    reducer = UMAP(n_neighbors=k_umap, min_dist=min_dist, n_components=2, random_state=seed)
    reducer.fit(X_b)
    A = reducer.graph_.tocsr().astype(np.float64)
    A.setdiag(0.0)
    A.eliminate_zeros()
    _, eigvecs = normalized_laplacian_eigvecs(A, k_max=max(16, K + 2))
    U = eigvecs[:, :K].copy()
    U = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
    return KMeans(n_clusters=K, n_init=20, random_state=seed).fit_predict(U) + 1


def l2_normalize(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(norms, 1e-12)


def compute_level1_ot(X_b: np.ndarray, labels: np.ndarray, mode: str, max_per_cluster: int = 200, seed: int = 0):
    """
    Modes:
      - 'cosine_entropic_partial': L2-norm cosine cost + entropic_partial_wasserstein
      - 'cosine_unbalanced':       L2-norm cosine cost + sinkhorn_unbalanced (soft outlier rejection)
    Uses balanced per-cluster subsampling (up to max_per_cluster cells/substate) for fast Sinkhorn convergence.
    Returns: T_mass (K, K), T_dist (K, K), P_trans (K, K)
    """
    rng = np.random.RandomState(seed)
    u_cl = np.sort(np.unique(labels))
    keep_idx = []
    for c_id in u_cl:
        idx = np.where(labels == c_id)[0]
        if len(idx) > max_per_cluster:
            idx = rng.choice(idx, size=max_per_cluster, replace=False)
        keep_idx.append(idx)
    keep_idx = np.concatenate(keep_idx)
    X_sub = X_b[keep_idx]
    lbl_sub = labels[keep_idx]

    u_cl, c_cl = np.unique(lbl_sub, return_counts=True)
    n_cl = len(u_cl)
    X_l2 = l2_normalize(X_sub)
    D = np.clip(1.0 - X_l2 @ X_l2.T, 0.0, 2.0).astype(np.float64)

    masses = np.zeros(len(X_sub), dtype=np.float64)
    for c_id, cnt in zip(u_cl, c_cl):
        masses[lbl_sub == c_id] = 1.0 / cnt

    T_mass = np.zeros((n_cl, n_cl), dtype=np.float64)
    T_dist = np.zeros((n_cl, n_cl), dtype=np.float64)

    for i, c_id in enumerate(u_cl):
        src = np.where(lbl_sub == c_id)[0]
        tgt = np.where(lbl_sub != c_id)[0]
        D_sub = np.ascontiguousarray(D[np.ix_(src, tgt)], dtype=np.float64)
        a_m = np.ascontiguousarray(masses[src], dtype=np.float64)
        b_m = np.ascontiguousarray(masses[tgt], dtype=np.float64)
        med = max(float(np.median(D_sub)), 1e-6)
        D_norm = D_sub / med

        if mode == "cosine_entropic_partial":
            m_val = min(float(a_m.sum()), float(b_m.sum())) * (1.0 - 1e-6)
            plan = ot.partial.entropic_partial_wasserstein(
                a_m, b_m, D_norm, reg=0.08, m=m_val, numItermax=300, stopThr=1e-5
            )
            plan = np.asarray(plan, dtype=np.float64)
            plan = plan / max(plan.sum(), 1e-12)
        elif mode == "cosine_unbalanced":
            b_norm = b_m / b_m.sum()
            plan = ot.unbalanced.sinkhorn_unbalanced(
                a_m, b_norm, D_norm, reg=0.08, reg_m=(0.35, 0.50), numItermax=300, stopThr=1e-5
            )
            plan = np.asarray(plan, dtype=np.float64)
            plan = plan / max(plan.sum(), 1e-12)
        else:
            raise ValueError(mode)

        for j, tgt_id in enumerate(u_cl):
            if i == j:
                continue
            sub_j = np.where(lbl_sub[tgt] == tgt_id)[0]
            if len(sub_j) == 0:
                continue
            T_mass[i, j] = plan[:, sub_j].sum()
            T_dist[i, j] = (plan[:, sub_j] * D_sub[:, sub_j]).sum()

    costs = T_dist.sum(axis=1)
    lo, hi = np.percentile(costs, 10), np.percentile(costs, 90)
    clipped = np.clip(costs, lo, hi)
    denom = max(float(costs.max() - costs.min()), 1e-12)
    alphas = (costs.max() - clipped) / denom
    P_trans = alphas[:, None] * T_mass
    np.fill_diagonal(P_trans, 1.0 - alphas)
    return T_mass, T_dist, P_trans


def eval_level1_method(method_name: str, P_dict: dict, batch_dfs: dict):
    geno_rows = []
    cond_flows_4 = {}
    bc_by_treat = {"untreated": [], "A1 low": [], "A1 high": []}

    for b in BATCH_ORDER:
        P_full = P_dict[b]
        df_b = batch_dfs[b]
        K = P_full.shape[0]
        P_off = P_full.copy()
        np.fill_diagonal(P_off, 0.0)

        # Dominant label per substate
        ct_mc = pd.crosstab(df_b["substate"], df_b["mut_cond"]).reindex(index=np.arange(1, K + 1), fill_value=0)
        dom_mc = ct_mc.idxmax(axis=1).values
        dom_g = np.array([s.split("_")[0] for s in dom_mc])
        dom_t = np.array([s.split("_")[1] for s in dom_mc])

        total_p = max(float(P_off.sum()), 1e-12)
        same_dom = sum(P_off[i, j] for i in range(K) for j in range(K) if i != j and dom_g[i] == dom_g[j]) / total_p
        n_ctrl = int((dom_g == "CTRL").sum())
        n_vcp = int((dom_g == "VCP").sum())
        chance_dom = (n_ctrl * (n_ctrl - 1) + n_vcp * (n_vcp - 1)) / (K * (K - 1))

        # Soft genotype cohesion & 4x4 condition flow
        pi = ct_mc.sum(axis=1).values.astype(np.float64)
        pi = pi / pi.sum()
        W_g = pd.crosstab(df_b["substate"], df_b["mutation"]).reindex(index=np.arange(1, K + 1), columns=["CTRL", "VCP"], fill_value=0)
        Wg = W_g.div(W_g.sum(axis=1), axis=0).values
        Fg = (Wg * pi[:, None]).T @ P_off @ Wg
        same_soft = float(np.trace(Fg) / max(Fg.sum(), 1e-12))
        g_frac = df_b["mutation"].value_counts(normalize=True)
        chance_soft = float(g_frac.get("CTRL", 0.0) ** 2 + g_frac.get("VCP", 0.0) ** 2)

        present = [c for c in COND_ORDER_6 if c in df_b["mut_cond"].unique()]
        ct6 = ct_mc.reindex(columns=present, fill_value=0)
        W6 = ct6.div(ct6.sum(axis=1), axis=0).values
        F_raw = pd.DataFrame((W6 * pi[:, None]).T @ P_off @ W6, index=present, columns=present)
        F4 = F_raw.loc[COND_ORDER_4, COND_ORDER_4]
        F4 = F4.div(np.maximum(F4.sum(axis=1), 1e-12), axis=0)
        cond_flows_4[b] = F4

        # Betweenness centrality
        G = nx.DiGraph()
        for i in range(K):
            for j in range(K):
                if i != j and P_off[i, j] > 1e-12:
                    G.add_edge(i, j, weight=1.0 / P_off[i, j])
        bc = nx.betweenness_centrality(G, weight="weight", normalized=True)
        for i in range(K):
            if dom_t[i] in bc_by_treat:
                bc_by_treat[dom_t[i]].append(bc.get(i, 0.0))

        geno_rows.append({
            "method": method_name, "batch": b, "K": K,
            "same_geno_dom": same_dom, "chance_dom": chance_dom,
            "same_geno_soft": same_soft, "chance_soft": chance_soft,
            "dom_lift": same_dom - chance_dom, "soft_lift": same_soft - chance_soft,
        })

    # Cross-batch flow correlation with E1
    corrs = {}
    for b in ["E4", "E2", "E3"]:
        v1 = cond_flows_4["E1"].values.ravel()
        v2 = cond_flows_4[b].values.ravel()
        corrs[f"r_E1_{b}"] = float(pearsonr(v1, v2)[0])
        corrs[f"rho_E1_{b}"] = float(spearmanr(v1, v2)[0])

    summary = {
        "method": method_name,
        "mean_dom_geno": float(np.mean([r["same_geno_dom"] for r in geno_rows])),
        "mean_dom_lift": float(np.mean([r["dom_lift"] for r in geno_rows])),
        "mean_soft_geno": float(np.mean([r["same_geno_soft"] for r in geno_rows])),
        "mean_soft_lift": float(np.mean([r["soft_lift"] for r in geno_rows])),
        "r_E1_E4": corrs["r_E1_E4"],
        "r_E1_E3": corrs["r_E1_E3"],
        "r_E1_E2": corrs["r_E1_E2"],
        "mean_r_vs_E1": float(np.mean([corrs["r_E1_E4"], corrs["r_E1_E3"], corrs["r_E1_E2"]])),
        "mean_rho_vs_E1": float(np.mean([corrs["rho_E1_E4"], corrs["rho_E1_E3"], corrs["rho_E1_E2"]])),
        "bc_A1_high": float(np.mean(bc_by_treat["A1 high"])),
        "bc_untreated": float(np.mean(bc_by_treat["untreated"])),
    }
    return pd.DataFrame(geno_rows), summary, cond_flows_4


def build_internal_graph_distance(P_full: np.ndarray) -> np.ndarray:
    """Symmetric shortest-path distance matrix on the OT graph (for Gromov-Wasserstein)."""
    K = P_full.shape[0]
    P_off = P_full.copy()
    np.fill_diagonal(P_off, 0.0)
    # Symmetrized affinity = 0.5 * (P_ij + P_ji), edge length = -log(sym_p + eps) or 1 / (sym_p + eps)
    S = 0.5 * (P_off + P_off.T)
    G = nx.Graph()
    pos_vals = S[S > 1e-12]
    floor = float(np.percentile(pos_vals, 5)) if len(pos_vals) > 0 else 1e-6
    for i in range(K):
        for j in range(i + 1, K):
            w = max(S[i, j], floor * 0.1)
            G.add_edge(i, j, weight=float(-np.log(min(w, 0.999999))))
    dist = np.zeros((K, K), dtype=np.float64)
    lengths = dict(nx.all_pairs_dijkstra_path_length(G, weight="weight"))
    for i in range(K):
        for j in range(K):
            dist[i, j] = lengths[i][j]
    med = max(float(np.median(dist[dist > 0])), 1e-6)
    return dist / med


def compute_cross_batch_substate_sinkhorn(X1: np.ndarray, lbl1: np.ndarray, X2: np.ndarray, lbl2: np.ndarray, max_pts: int = 180, seed: int = 0):
    """
    Compute (K1 x K2) pairwise cell-cloud Sinkhorn Wasserstein distance between
    substates of batch 1 and batch 2 in L2-normalized cosine embedding space.
    """
    rng = np.random.RandomState(seed)
    X1_n = l2_normalize(X1)
    X2_n = l2_normalize(X2)
    u1 = np.sort(np.unique(lbl1))
    u2 = np.sort(np.unique(lbl2))

    # Subsample clouds for fast Sinkhorn
    clouds1 = []
    for c in u1:
        idx = np.where(lbl1 == c)[0]
        if len(idx) > max_pts:
            idx = rng.choice(idx, size=max_pts, replace=False)
        clouds1.append(X1_n[idx])
    clouds2 = []
    for c in u2:
        idx = np.where(lbl2 == c)[0]
        if len(idx) > max_pts:
            idx = rng.choice(idx, size=max_pts, replace=False)
        clouds2.append(X2_n[idx])

    M = np.zeros((len(u1), len(u2)), dtype=np.float64)
    for i, A in enumerate(clouds1):
        a = np.full(len(A), 1.0 / len(A), dtype=np.float64)
        for j, B in enumerate(clouds2):
            b = np.full(len(B), 1.0 / len(B), dtype=np.float64)
            C = np.clip(1.0 - A @ B.T, 0.0, 2.0).astype(np.float64)
            # Sinkhorn divergence proxy (reg=0.05 on cosine [0,2])
            M[i, j] = float(ot.sinkhorn2(a, b, C, reg=0.05, numItermax=500, stopThr=1e-6))
    return M


def eval_coupling_biology(Gamma: np.ndarray, df1: pd.DataFrame, df2: pd.DataFrame):
    """Evaluate a label-free coupling Gamma (K1 x K2, sum=1) against post-hoc biological labels."""
    Gamma = np.asarray(Gamma, dtype=np.float64)
    Gamma = Gamma / max(Gamma.sum(), 1e-12)
    K1, K2 = Gamma.shape

    # Genotype profiles (K x 2)
    W1_g = pd.crosstab(df1["substate"], df1["mutation"]).reindex(index=np.arange(1, K1 + 1), columns=["CTRL", "VCP"], fill_value=0)
    W1_g = W1_g.div(W1_g.sum(axis=1), axis=0).values
    W2_g = pd.crosstab(df2["substate"], df2["mutation"]).reindex(index=np.arange(1, K2 + 1), columns=["CTRL", "VCP"], fill_value=0)
    W2_g = W2_g.div(W2_g.sum(axis=1), axis=0).values

    # Soft genotype agreement
    geno_sim = W1_g @ W2_g.T  # (K1, K2) prob two matched cells have same genotype
    soft_geno_acc = float(np.sum(Gamma * geno_sim))

    # Dominant genotype match rate (row-wise argmax)
    dom1_g = W1_g.argmax(axis=1)
    dom2_g = W2_g.argmax(axis=1)
    top_j = Gamma.argmax(axis=1)
    dom_geno_acc = float(np.mean(dom1_g == dom2_g[top_j]))

    # 4-condition profile cosine similarity (shared biological conditions)
    W1_c = pd.crosstab(df1["substate"], df1["mut_cond"]).reindex(index=np.arange(1, K1 + 1), columns=COND_ORDER_4, fill_value=0).values.astype(np.float64)
    W2_c = pd.crosstab(df2["substate"], df2["mut_cond"]).reindex(index=np.arange(1, K2 + 1), columns=COND_ORDER_4, fill_value=0).values.astype(np.float64)
    # Normalize each row to L2=1 (or fallback to uniform if zero)
    W1_c = W1_c / np.maximum(np.linalg.norm(W1_c, axis=1, keepdims=True), 1e-12)
    W2_c = W2_c / np.maximum(np.linalg.norm(W2_c, axis=1, keepdims=True), 1e-12)
    cond_cos_mat = W1_c @ W2_c.T
    soft_cond_cos = float(np.sum(Gamma * cond_cos_mat))
    top_cond_cos = float(np.mean([cond_cos_mat[i, top_j[i]] for i in range(K1)]))

    # Chance baseline (independent product p1 @ p2.T)
    p1 = Gamma.sum(axis=1, keepdims=True)
    p2 = Gamma.sum(axis=0, keepdims=True)
    Gamma_null = p1 @ p2
    chance_soft_geno = float(np.sum(Gamma_null * geno_sim))
    chance_cond_cos = float(np.sum(Gamma_null * cond_cos_mat))

    return {
        "soft_geno_acc": soft_geno_acc,
        "chance_soft_geno": chance_soft_geno,
        "dom_geno_acc": dom_geno_acc,
        "soft_cond_cos": soft_cond_cos,
        "chance_cond_cos": chance_cond_cos,
        "top_cond_cos": top_cond_cos,
    }


def main():
    t0 = time.time()
    ann = load_annotations()
    X_all = load_embedding(ann, "si_simclr", scale=True)

    batch_X = {}
    batch_dfs = {}
    P_euc = {}
    P_cos_ent = {}
    P_cos_unb = {}

    for b in BATCH_ORDER:
        P_df = pd.read_csv(BASE_DIR / b / "transition_matrix.csv", index_col=0)
        comp_df = pd.read_csv(BASE_DIR / f"3_3_A_{b}_substate_composition.csv")
        K = P_df.shape[0]
        mask = (ann["experiment"] == b).values
        X_b = X_all[mask]
        df_b = ann.loc[mask].reset_index(drop=True)
        labels = reconstruct_spectral_a_labels(X_b, K=K)
        assert np.array_equal(
            pd.Series(labels).value_counts().sort_index().values,
            comp_df.sort_values("substate")["n_cells"].values,
        )
        df_b["substate"] = labels
        batch_X[b] = X_b
        batch_dfs[b] = df_b
        P_euc[b] = P_df.values.astype(np.float64)

    print("\n================ LEVEL 1: COMPUTING COSINE ENTROPIC & UNBALANCED PARTIAL OT ================", flush=True)
    for mode, store in [("cosine_entropic_partial", P_cos_ent), ("cosine_unbalanced", P_cos_unb)]:
        t_m = time.time()
        for b in BATCH_ORDER:
            Tm, Td, Pt = compute_level1_ot(batch_X[b], batch_dfs[b]["substate"].values, mode=mode)
            store[b] = Pt
            pd.DataFrame(Pt, index=np.arange(1, len(Pt) + 1), columns=np.arange(1, len(Pt) + 1)).to_csv(
                ADV_DIR / f"P_{mode}_{b}.csv"
            )
        print(f"  Finished {mode} across all 4 batches in {time.time() - t_m:.1f}s", flush=True)

    l1_summaries = []
    l1_geno_frames = []
    for m_name, p_dict in [
        ("Euclidean Partial-OT (Paper)", P_euc),
        ("Cosine Entropic Partial-OT", P_cos_ent),
        ("Cosine Unbalanced Sinkhorn", P_cos_unb),
    ]:
        gdf, summ, _ = eval_level1_method(m_name, p_dict, batch_dfs)
        l1_geno_frames.append(gdf)
        l1_summaries.append(summ)

    l1_sum_df = pd.DataFrame(l1_summaries)
    l1_geno_df = pd.concat(l1_geno_frames, ignore_index=True)
    l1_sum_df.to_csv(ADV_DIR / "level1_ot_method_comparison.csv", index=False)
    l1_geno_df.to_csv(ADV_DIR / "level1_ot_per_batch_cohesion.csv", index=False)
    print("\n--- Level 1 Method Comparison ---")
    print(l1_sum_df.round(3).to_string(index=False))

    print("\n================ LEVEL 2: CROSS-BATCH LABEL-FREE ALIGNMENT (E1 -> E4, E2, E3) ================", flush=True)
    # Use Cosine Entropic Partial-OT internal graph distances for GW/FGW
    C_graphs = {b: build_internal_graph_distance(P_cos_ent[b]) for b in BATCH_ORDER}
    df_e1 = batch_dfs["E1"]
    X_e1 = batch_X["E1"]
    lbl_e1 = df_e1["substate"].values
    K1 = len(np.unique(lbl_e1))
    p1 = np.full(K1, 1.0 / K1, dtype=np.float64)

    l2_rows = []
    fgw_couplings = {}
    feat_couplings = {}
    gw_couplings = {}

    for tgt_b in ["E4", "E2", "E3"]:
        t_b = time.time()
        df_t = batch_dfs[tgt_b]
        X_t = batch_X[tgt_b]
        lbl_t = df_t["substate"].values
        K2 = len(np.unique(lbl_t))
        p2 = np.full(K2, 1.0 / K2, dtype=np.float64)

        # 1. Cell-cloud Sinkhorn feature cost M_feat (K1 x K2)
        M_feat = compute_cross_batch_substate_sinkhorn(X_e1, lbl_e1, X_t, lbl_t, max_pts=180, seed=0)
        M_feat_norm = M_feat / max(float(np.median(M_feat)), 1e-6)
        pd.DataFrame(M_feat, index=np.arange(1, K1 + 1), columns=np.arange(1, K2 + 1)).to_csv(
            ADV_DIR / f"M_feat_E1_to_{tgt_b}.csv"
        )

        # (a) Feature-Only Sinkhorn OT
        G_feat = ot.sinkhorn(p1, p2, M_feat_norm, reg=0.04, numItermax=1000)
        feat_couplings[tgt_b] = G_feat

        # (b) Pure Gromov-Wasserstein (structure-only, zero cross-batch features)
        G_gw, log_gw = ot.gromov.gromov_wasserstein(
            C_graphs["E1"], C_graphs[tgt_b], p1, p2, loss_fun="square_loss", log=True
        )
        gw_couplings[tgt_b] = G_gw

        # (c) Fused Gromov-Wasserstein (alpha=0.5: balances morphology + graph topology)
        G_fgw, log_fgw = ot.gromov.fused_gromov_wasserstein(
            M_feat_norm, C_graphs["E1"], C_graphs[tgt_b], p1, p2, loss_fun="square_loss", alpha=0.5, log=True
        )
        fgw_couplings[tgt_b] = G_fgw
        pd.DataFrame(G_fgw, index=np.arange(1, K1 + 1), columns=np.arange(1, K2 + 1)).to_csv(
            ADV_DIR / f"Gamma_FGW_E1_to_{tgt_b}.csv"
        )

        for align_name, G_mat in [
            ("Feature Sinkhorn OT", G_feat),
            ("Pure Gromov-Wasserstein", G_gw),
            ("Fused GW (alpha=0.5)", G_fgw),
        ]:
            ev = eval_coupling_biology(G_mat, df_e1, df_t)
            l2_rows.append({"target_batch": tgt_b, "method": align_name, **ev})

        # Print top FGW matched counterparts for each E1 substate
        ct1 = pd.crosstab(df_e1["substate"], df_e1["mut_cond"]).reindex(index=np.arange(1, K1 + 1))
        ct2 = pd.crosstab(df_t["substate"], df_t["mut_cond"]).reindex(index=np.arange(1, K2 + 1))
        print(f"\n--- E1 -> {tgt_b} FGW Label-Free Counterparts ({time.time() - t_b:.1f}s) ---")
        for i in range(K1):
            j_best = int(np.argmax(G_fgw[i]))
            c1_top = f"{ct1.iloc[i].idxmax()} ({ct1.iloc[i].max()/ct1.iloc[i].sum():.0%})"
            c2_top = f"{ct2.iloc[j_best].idxmax()} ({ct2.iloc[j_best].max()/ct2.iloc[j_best].sum():.0%})"
            match_g = "OK" if c1_top.split("_")[0] == c2_top.split("_")[0] else "diff"
            print(f"  E1 S{i+1:2d} [{c1_top:22s}]  -->  {tgt_b} S{j_best+1:2d} [{c2_top:22s}]  (mass={G_fgw[i,j_best]*K1:.2f}, geno={match_g})")

    l2_df = pd.DataFrame(l2_rows)
    l2_df.to_csv(ADV_DIR / "level2_cross_batch_alignment.csv", index=False)
    print("\n================ LEVEL 2: CROSS-BATCH ALIGNMENT SUMMARY ================")
    print(l2_df.round(3).to_string(index=False))

    # ==================== FIGURE A: Level 1 Comparison ====================
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1))
    m_order = ["Euclidean Partial-OT (Paper)", "Cosine Entropic Partial-OT", "Cosine Unbalanced Sinkhorn"]
    m_short = ["Euclidean\nPartial-OT\n(Paper)", "Cosine\nEntropic\nPartial-OT", "Cosine\nUnbalanced\nSinkhorn"]
    cols_m = ["#5e81ac", "#0096c7", "#2a9d8f"]

    x = np.arange(len(BATCH_ORDER))
    w = 0.25
    for idx_m, (m, col) in enumerate(zip(m_order, cols_m)):
        sub = l1_geno_df[l1_geno_df["method"] == m].set_index("batch").loc[BATCH_ORDER]
        axes[0].bar(x + (idx_m - 1) * w, sub["same_geno_dom"], width=w, color=col, edgecolor="black", lw=0.5, label=m)
    # Chance markers
    ch = l1_geno_df[l1_geno_df["method"] == m_order[0]].set_index("batch").loc[BATCH_ORDER]["chance_dom"]
    axes[0].scatter(x, ch, color="black", marker="_", s=380, lw=2.2, zorder=5, label="Chance baseline")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(BATCH_ORDER, fontsize=9.5)
    axes[0].set_ylim(0, 0.95)
    axes[0].set_ylabel("Same-Genotype OT Flow Share", fontsize=9.5)
    axes[0].set_title("Level 1: Genotype Cohesion by OT Method", fontsize=10.2, fontweight="bold")
    axes[0].legend(frameon=False, fontsize=7.6, loc="upper right")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Right: Cross-batch flow correlation with E1
    xm = np.arange(len(m_order))
    wm = 0.25
    for idx_b, (col_r, lbl_b, c_b) in enumerate([("r_E1_E4", "E1 vs E4", "#d62728"), ("r_E1_E3", "E1 vs E3", "#2ca02c"), ("r_E1_E2", "E1 vs E2", "#ff7f0e")]):
        vals = [l1_sum_df.set_index("method").loc[m, col_r] for m in m_order]
        axes[1].bar(xm + (idx_b - 1) * wm, vals, width=wm, color=c_b, alpha=0.85, edgecolor="black", lw=0.5, label=lbl_b)
    axes[1].axhline(0, color="gray", lw=0.8)
    axes[1].set_xticks(xm)
    axes[1].set_xticklabels(m_short, fontsize=8.5)
    axes[1].set_ylim(-0.1, 0.85)
    axes[1].set_ylabel("Pearson r (4×4 Condition Flow vs E1)", fontsize=9.5)
    axes[1].set_title("Level 1: Cross-Batch Flow Agreement with E1", fontsize=10.2, fontweight="bold")
    axes[1].legend(frameon=False, fontsize=8.5, loc="upper left")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(ADV_DIR / f"level1_ot_comparison.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ==================== FIGURE B: Level 2 FGW Couplings & Biological Agreement ====================
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))
    ct1 = pd.crosstab(df_e1["substate"], df_e1["mut_cond"]).reindex(index=np.arange(1, K1 + 1))
    e1_lbls = [f"S{i+1} ({ct1.iloc[i].idxmax().replace('untreated','UT').replace('A1 high','A1H').replace('A1 low','A1L')})" for i in range(K1)]

    for ax, tgt_b in zip(axes, ["E4", "E2", "E3"]):
        df_t = batch_dfs[tgt_b]
        K2 = df_t["substate"].nunique()
        ct2 = pd.crosstab(df_t["substate"], df_t["mut_cond"]).reindex(index=np.arange(1, K2 + 1))
        t_lbls = [f"S{j+1} ({ct2.iloc[j].idxmax().replace('untreated','UT').replace('A1 high','A1H').replace('A1 low','A1L')})" for j in range(K2)]
        G_plot = fgw_couplings[tgt_b] * K1  # row-normalized (each E1 substate sums to 1)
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
    for ext in ("pdf", "png"):
        fig.savefig(ADV_DIR / f"level2_fgw_couplings.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ==================== FIGURE C: Level 2 Method Bar Comparison ====================
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1))
    l2_methods = ["Feature Sinkhorn OT", "Pure Gromov-Wasserstein", "Fused GW (alpha=0.5)"]
    l2_cols = ["#4c72b0", "#dd8452", "#c44e52"]
    xb = np.arange(3)
    wb = 0.25

    for idx_m, (m, col) in enumerate(zip(l2_methods, l2_cols)):
        sub = l2_df[l2_df["method"] == m].set_index("target_batch").loc[["E4", "E2", "E3"]]
        axes[0].bar(xb + (idx_m - 1) * wb, sub["dom_geno_acc"], width=wb, color=col, edgecolor="black", lw=0.5, label=m)
        axes[1].bar(xb + (idx_m - 1) * wb, sub["soft_cond_cos"], width=wb, color=col, edgecolor="black", lw=0.5, label=m)

    ch_g = l2_df[l2_df["method"] == l2_methods[0]].set_index("target_batch").loc[["E4", "E2", "E3"]]["chance_soft_geno"]
    ch_c = l2_df[l2_df["method"] == l2_methods[0]].set_index("target_batch").loc[["E4", "E2", "E3"]]["chance_cond_cos"]
    axes[0].scatter(xb, ch_g, color="black", marker="_", s=400, lw=2.2, zorder=5, label="Chance baseline")
    axes[1].scatter(xb, ch_c, color="black", marker="_", s=400, lw=2.2, zorder=5, label="Chance baseline")

    for ax, ylabel, title, ylim in [
        (axes[0], "Top-1 Genotype Match Rate (CTRL/VCP)", "Label-Free Counterpart Genotype Match", (0, 1.08)),
        (axes[1], "Soft Condition-Profile Cosine Sim.", "Label-Free 4-Condition Profile Alignment", (0, 1.05)),
    ]:
        ax.set_xticks(xb)
        ax.set_xticklabels(["E1 → E4", "E1 → E2", "E1 → E3"], fontsize=9.5)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel, fontsize=9.3)
        ax.set_title(title, fontsize=10.2, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].legend(frameon=False, fontsize=7.8, loc="upper right")
    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(ADV_DIR / f"level2_alignment_comparison.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)

    print(f"\nAll Level 1 & Level 2 OT experiments completed in {time.time() - t0:.1f}s -> {ADV_DIR}", flush=True)


if __name__ == "__main__":
    main()
