#!/usr/bin/env python3
"""
Direct Atlas & OT-Graph Generalization Test (Zero Biological Labels Used During Transfer):

  1. Freeze E1's blind Spectral-A substates (S1..S11) as the reference morphological atlas.
  2. Apply label-free per-batch Z-scoring (mean=0, std=1 per batch independently) + L2 normalization
     to remove linear microscope/staining shift without touching any labels.
  3. Project every cell in unseen batches (E4, E2, E3) onto E1's 11 substates via cosine k-NN (k=15)
     in E1's embedding space.
  4. Evaluate post-hoc generalization across unseen batches:
       (a) Biological enrichment conservation: correlation between E1's (11 x 4) enrichment profile
           and each projected unseen batch's (11 x 4) enrichment profile (plus permutation p-value).
       (b) Substate-level biological predictability: predict cell genotype (CTRL vs VCP) & A1-high
           purely from the E1 substate probabilities (zero supervised training on E4/E2/E3!).
       (c) Direct 11x11 OT-graph generalization: compute Cosine Entropic Partial-OT on the projected
           E4/E2/E3 cells (exact same S1..S11 node set!) and correlate off-diagonal edge weights
           against E1's 11x11 OT graph (with Mantel permutation p-value).
  5. Also test whether label-free per-batch Z-scoring improves Level-2 FGW counterpart matching.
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import sparse
from scipy.sparse.linalg import eigsh
from scipy.stats import pearsonr, spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from umap import UMAP

from utils.embeddings_registry import load_annotations, load_embedding

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

BASE_DIR = REPO_ROOT / "results" / "section_3_3" / "si_simclr_spectral_a"
GEN_DIR = BASE_DIR / "generalization"
GEN_DIR.mkdir(parents=True, exist_ok=True)

BATCH_ORDER = ["E1", "E4", "E2", "E3"]
COND_ORDER_4 = ["CTRL_untreated", "CTRL_A1 high", "VCP_untreated", "VCP_A1 high"]


def l2_norm(X: np.ndarray) -> np.ndarray:
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def reconstruct_spectral_a_labels(X_b: np.ndarray, K: int, k_umap: int = 15, min_dist: float = 0.1, seed: int = 0):
    reducer = UMAP(n_neighbors=k_umap, min_dist=min_dist, n_components=2, random_state=seed)
    reducer.fit(X_b)
    A = reducer.graph_.tocsr().astype(np.float64)
    A.setdiag(0.0)
    A.eliminate_zeros()
    deg = np.asarray(A.sum(axis=1)).ravel()
    inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    M = (sparse.diags(inv_sqrt) @ A @ sparse.diags(inv_sqrt)).tocsr()
    vals, vecs = eigsh(M, k=max(16, K + 2), which="LA")
    order = np.argsort(vals)[::-1]
    U = vecs[:, order][:, :K].copy()
    U = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
    return KMeans(n_clusters=K, n_init=20, random_state=seed).fit_predict(U) + 1


def compute_cosine_entropic_ot_fixed_states(X_b: np.ndarray, labels: np.ndarray, states: np.ndarray, max_per_cluster: int = 180, seed: int = 0):
    rng = np.random.RandomState(seed)
    K = len(states)
    keep_idx = []
    present_states = []
    for s in states:
        idx = np.where(labels == s)[0]
        if len(idx) >= 5:
            present_states.append(s)
            if len(idx) > max_per_cluster:
                idx = rng.choice(idx, size=max_per_cluster, replace=False)
            keep_idx.append(idx)
    keep_idx = np.concatenate(keep_idx)
    X_sub = l2_norm(X_b[keep_idx])
    lbl_sub = labels[keep_idx]
    D = np.clip(1.0 - X_sub @ X_sub.T, 0.0, 2.0).astype(np.float64)

    u_cl, c_cl = np.unique(lbl_sub, return_counts=True)
    masses = np.zeros(len(X_sub), dtype=np.float64)
    for c_id, cnt in zip(u_cl, c_cl):
        masses[lbl_sub == c_id] = 1.0 / cnt

    T_mass = np.zeros((K, K), dtype=np.float64)
    T_dist = np.zeros((K, K), dtype=np.float64)
    state_to_idx = {s: i for i, s in enumerate(states)}

    for c_id in present_states:
        i = state_to_idx[c_id]
        src = np.where(lbl_sub == c_id)[0]
        tgt = np.where(lbl_sub != c_id)[0]
        D_sub = np.ascontiguousarray(D[np.ix_(src, tgt)], dtype=np.float64)
        a_m = np.ascontiguousarray(masses[src], dtype=np.float64)
        b_m = np.ascontiguousarray(masses[tgt], dtype=np.float64)
        med = max(float(np.median(D_sub)), 1e-6)
        m_val = min(float(a_m.sum()), float(b_m.sum())) * (1.0 - 1e-6)
        plan = ot.partial.entropic_partial_wasserstein(
            a_m, b_m, D_sub / med, reg=0.08, m=m_val, numItermax=300, stopThr=1e-5
        )
        plan = np.asarray(plan, dtype=np.float64)
        plan = plan / max(plan.sum(), 1e-12)
        for tgt_id in present_states:
            if tgt_id == c_id:
                continue
            j = state_to_idx[tgt_id]
            sub_j = np.where(lbl_sub[tgt] == tgt_id)[0]
            if len(sub_j) == 0:
                continue
            T_mass[i, j] = plan[:, sub_j].sum()
            T_dist[i, j] = (plan[:, sub_j] * D_sub[:, sub_j]).sum()

    costs = T_dist.sum(axis=1)
    nz = costs > 0
    alphas = np.zeros(K)
    if nz.sum() >= 2:
        lo, hi = np.percentile(costs[nz], 10), np.percentile(costs[nz], 90)
        clipped = np.clip(costs[nz], lo, hi)
        denom = max(float(costs[nz].max() - costs[nz].min()), 1e-12)
        alphas[nz] = (costs[nz].max() - clipped) / denom
    P = alphas[:, None] * T_mass
    np.fill_diagonal(P, 1.0 - alphas)
    return P, set(present_states)


def mantel_test(M1: np.ndarray, M2: np.ndarray, valid_idx: list, n_perm: int = 2000, seed: int = 0):
    rng = np.random.RandomState(seed)
    A = M1[np.ix_(valid_idx, valid_idx)].copy()
    B = M2[np.ix_(valid_idx, valid_idx)].copy()
    n = len(valid_idx)
    off = ~np.eye(n, dtype=bool)
    r_obs = float(pearsonr(A[off], B[off])[0])
    rho_obs = float(spearmanr(A[off], B[off])[0])
    ge = 0
    for _ in range(n_perm):
        perm = rng.permutation(n)
        Bp = B[np.ix_(perm, perm)]
        if pearsonr(A[off], Bp[off])[0] >= r_obs:
            ge += 1
    p_val = (ge + 1) / (n_perm + 1)
    return r_obs, rho_obs, p_val


def main():
    t0 = time.time()
    ann = load_annotations()
    X_raw = load_embedding(ann, "si_simclr", scale=False)
    X_global = StandardScaler().fit_transform(X_raw)

    # Reconstruct frozen E1 atlas (S1..S11)
    m_e1 = (ann["experiment"] == "E1").values
    df_e1 = ann.loc[m_e1].reset_index(drop=True)
    comp_e1 = pd.read_csv(BASE_DIR / "3_3_A_E1_substate_composition.csv")
    K1 = len(comp_e1)
    lbl_e1 = reconstruct_spectral_a_labels(X_global[m_e1], K=K1)
    assert np.array_equal(
        pd.Series(lbl_e1).value_counts().sort_index().values,
        comp_e1.sort_values("substate")["n_cells"].values,
    )
    df_e1["e1_substate"] = lbl_e1
    states = np.arange(1, K1 + 1)

    # E1 condition profile per substate (11 x 4) and genotype probability P(VCP | S_i)
    ct_e1_4 = pd.crosstab(df_e1["e1_substate"], df_e1["mut_cond"]).reindex(index=states, columns=COND_ORDER_4, fill_value=0)
    # Column-normalized (where each condition lives across the 11 substates) & row-normalized (composition of each substate)
    prof_e1_row = ct_e1_4.div(np.maximum(ct_e1_4.sum(axis=1), 1), axis=0)
    p_vcp_given_s = (
        pd.crosstab(df_e1["e1_substate"], df_e1["mutation"]).reindex(index=states, columns=["CTRL", "VCP"], fill_value=0)
    )
    p_vcp_given_s = (p_vcp_given_s["VCP"] / p_vcp_given_s.sum(axis=1)).values  # (11,)

    # For TIC-high among CTRL in E1: P(A1 high | S_i, CTRL & UT/A1H)
    e1_ctrl_tic = df_e1[(df_e1["als_label"] == "control") & (df_e1["condition"].isin(["untreated", "A1 high"]))]
    ct_tic = pd.crosstab(e1_ctrl_tic["e1_substate"], e1_ctrl_tic["condition"]).reindex(index=states, columns=["untreated", "A1 high"], fill_value=0)
    p_tich_given_s = ((ct_tic["A1 high"] + 0.5) / (ct_tic.sum(axis=1) + 1.0)).values

    # Compare BOTH global standardization AND label-free per-batch Z-scoring
    rows = []
    proj_ot_graphs = {}
    proj_profiles = {}

    for norm_mode in ["global_z", "per_batch_z"]:
        if norm_mode == "global_z":
            X_use = {b: l2_norm(X_global[(ann["experiment"] == b).values]) for b in BATCH_ORDER}
        else:
            X_use = {b: l2_norm(StandardScaler().fit_transform(X_raw[(ann["experiment"] == b).values])) for b in BATCH_ORDER}

        # Fit cosine 15-NN index strictly on E1
        nn = NearestNeighbors(n_neighbors=15, metric="cosine").fit(X_use["E1"])

        # Reference E1 11x11 Cosine Entropic OT graph
        P_e1, _ = compute_cosine_entropic_ot_fixed_states(X_use["E1"], lbl_e1, states)
        if norm_mode == "per_batch_z":
            proj_ot_graphs["E1"] = P_e1
            proj_profiles["E1"] = prof_e1_row

        for b in ["E4", "E2", "E3"]:
            mb = (ann["experiment"] == b).values
            df_b = ann.loc[mb].reset_index(drop=True)
            dists, nbrs = nn.kneighbors(X_use[b])
            nbr_states = lbl_e1[nbrs]  # (N_b, 15)
            # Soft assignment probabilities across the 11 E1 substates
            probs = np.zeros((len(df_b), K1), dtype=np.float64)
            for s_idx, s in enumerate(states):
                probs[:, s_idx] = (nbr_states == s).mean(axis=1)
            pred_state = states[probs.argmax(axis=1)]
            df_b["proj_state"] = pred_state

            # 1. Zero-shot biological transfer AUC purely from E1's 11 unsupervised substate IDs!
            # ALS (VCP vs CTRL among untreated)
            m_als = (df_b["condition"] == "untreated").values
            y_als = (df_b.loc[m_als, "als_label"] == "als").astype(int).values
            score_als = probs[m_als] @ p_vcp_given_s
            auc_als = float(roc_auc_score(y_als, score_als))

            # TIC high (A1 high vs untreated among CTRL)
            m_tic = ((df_b["als_label"] == "control") & (df_b["condition"].isin(["untreated", "A1 high"]))).values
            y_tic = (df_b.loc[m_tic, "condition"] == "A1 high").astype(int).values
            score_tic = probs[m_tic] @ p_tich_given_s
            auc_tic = float(roc_auc_score(y_tic, score_tic))

            # 2. Substate biological composition conservation across the 11 E1 states
            ct_b_4 = pd.crosstab(df_b["proj_state"], df_b["mut_cond"]).reindex(index=states, columns=COND_ORDER_4, fill_value=0)
            populated = (ct_b_4.sum(axis=1) >= 15).values
            prof_b_row = ct_b_4.div(np.maximum(ct_b_4.sum(axis=1), 1), axis=0)
            r_prof, p_prof = pearsonr(prof_e1_row.values[populated].ravel(), prof_b_row.values[populated].ravel())
            rho_prof, _ = spearmanr(prof_e1_row.values[populated].ravel(), prof_b_row.values[populated].ravel())

            # 3. Direct 11x11 OT transition graph generalization (Mantel test on shared populated states!)
            P_b, pres_b = compute_cosine_entropic_ot_fixed_states(X_use[b], pred_state, states)
            valid_idx = [i for i, s in enumerate(states) if s in pres_b and populated[i]]
            r_ot, rho_ot, p_ot = mantel_test(P_e1, P_b, valid_idx, n_perm=2000, seed=0)

            if norm_mode == "per_batch_z":
                proj_ot_graphs[b] = P_b
                proj_profiles[b] = prof_b_row

            rows.append({
                "norm": norm_mode,
                "batch": b,
                "populated_states": int(populated.sum()),
                "zeroshot_ALS_AUC": round(auc_als, 3),
                "zeroshot_TICh_AUC": round(auc_tic, 3),
                "enrichment_r": round(r_prof, 3),
                "enrichment_p": f"{p_prof:.2e}",
                "ot_graph_11x11_r": round(r_ot, 3),
                "ot_graph_11x11_rho": round(rho_ot, 3),
                "ot_mantel_p": round(p_ot, 4),
            })

    res_df = pd.DataFrame(rows)
    res_df.to_csv(GEN_DIR / "atlas_generalization_summary.csv", index=False)
    print("\n================ DIRECT E1 ATLAS GENERALIZATION TO UNSEEN BATCHES ================")
    print(res_df.to_string(index=False))

    # ==================== FIGURE: 11x11 OT Transition Matrix Conservation + Generalization Bars ====================
    fig = plt.figure(figsize=(15.5, 7.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1.0], hspace=0.42, wspace=0.28)

    # Top row: 11x11 off-diagonal OT transition matrices on the EXACT SAME E1 substate basis (S1..S11)
    for col_i, b in enumerate(BATCH_ORDER):
        ax = fig.add_subplot(gs[0, col_i])
        P_plot = proj_ot_graphs[b].copy()
        np.fill_diagonal(P_plot, 0.0)
        vmax = max(float(np.percentile(P_plot[P_plot > 0], 98)), 0.12) if (P_plot > 0).any() else 0.2
        sns.heatmap(
            P_plot, cmap="viridis", vmin=0.0, vmax=vmax,
            xticklabels=[f"S{s}" for s in states], yticklabels=[f"S{s}" for s in states] if col_i == 0 else False,
            cbar=(col_i == 3), cbar_kws={"label": "OT transition prob."} if col_i == 3 else None,
            ax=ax,
        )
        ax.tick_params(axis="both", labelsize=7.2)
        if b == "E1":
            ax.set_title("E1 Reference Atlas\n(Frozen S1–S11 OT Graph)", fontsize=9.8, fontweight="bold")
            ax.set_ylabel("Source E1 Substate", fontsize=8.8)
        else:
            r_row = res_df[(res_df["norm"] == "per_batch_z") & (res_df["batch"] == b)].iloc[0]
            ax.set_title(
                f"{b} Projected onto E1 Atlas\n(OT r = {r_row['ot_graph_11x11_r']:.2f}, Mantel p = {r_row['ot_mantel_p']:.4f})",
                fontsize=9.4, fontweight="bold",
            )
        ax.set_xlabel("Target E1 Substate", fontsize=8.3)

    # Bottom-left (2 cols): Zero-shot biological transfer AUC using ONLY the 11 E1 substate IDs
    ax_bl = fig.add_subplot(gs[1, :2])
    sub_z = res_df[res_df["norm"] == "per_batch_z"].set_index("batch").loc[["E4", "E2", "E3"]]
    sub_g = res_df[res_df["norm"] == "global_z"].set_index("batch").loc[["E4", "E2", "E3"]]
    xb = np.arange(3)
    w = 0.20
    ax_bl.bar(xb - 1.5 * w, sub_g["zeroshot_ALS_AUC"], width=w, color="#9ecae1", edgecolor="black", lw=0.5, label="ALS AUC (global Z)")
    ax_bl.bar(xb - 0.5 * w, sub_z["zeroshot_ALS_AUC"], width=w, color="#1f4e79", edgecolor="black", lw=0.5, label="ALS AUC (per-batch Z)")
    ax_bl.bar(xb + 0.5 * w, sub_g["zeroshot_TICh_AUC"], width=w, color="#fcae91", edgecolor="black", lw=0.5, label="TIC-H AUC (global Z)")
    ax_bl.bar(xb + 1.5 * w, sub_z["zeroshot_TICh_AUC"], width=w, color="#cb181d", edgecolor="black", lw=0.5, label="TIC-H AUC (per-batch Z)")
    ax_bl.axhline(0.5, color="gray", ls="--", lw=1.0)
    for xi, b in enumerate(["E4", "E2", "E3"]):
        ax_bl.text(xi - 0.5 * w, sub_z.loc[b, "zeroshot_ALS_AUC"] + 0.015, f"{sub_z.loc[b, 'zeroshot_ALS_AUC']:.2f}", ha="center", fontsize=8.0, fontweight="bold", color="#1f4e79")
        ax_bl.text(xi + 1.5 * w, sub_z.loc[b, "zeroshot_TICh_AUC"] + 0.015, f"{sub_z.loc[b, 'zeroshot_TICh_AUC']:.2f}", ha="center", fontsize=8.0, fontweight="bold", color="#cb181d")
    ax_bl.set_xticks(xb)
    ax_bl.set_xticklabels(["E1 → E4", "E1 → E2", "E1 → E3"], fontsize=9.5)
    ax_bl.set_ylim(0.35, 1.05)
    ax_bl.set_ylabel("Zero-Shot ROC-AUC\n(from 11 E1 Substate IDs only)", fontsize=9.0)
    ax_bl.set_title("Biological Generalization via Frozen E1 Substates", fontsize=10.2, fontweight="bold")
    ax_bl.legend(frameon=False, fontsize=7.8, ncol=2, loc="lower right")
    ax_bl.grid(axis="y", alpha=0.25)
    ax_bl.spines["top"].set_visible(False)
    ax_bl.spines["right"].set_visible(False)

    # Bottom-right (2 cols): Enrichment Profile Correlation & 11x11 OT Graph Correlation
    ax_br = fig.add_subplot(gs[1, 2:])
    w2 = 0.28
    ax_br.bar(xb - w2 / 2, sub_z["enrichment_r"], width=w2, color="#2ca02c", edgecolor="black", lw=0.5, label="Substate Enrichment Corr. (11×4)")
    ax_br.bar(xb + w2 / 2, sub_z["ot_graph_11x11_r"], width=w2, color="#756bb1", edgecolor="black", lw=0.5, label="11×11 OT Graph Corr. (Mantel)")
    for xi, b in enumerate(["E4", "E2", "E3"]):
        ax_br.text(xi - w2 / 2, sub_z.loc[b, "enrichment_r"] + 0.02, f"r={sub_z.loc[b, 'enrichment_r']:.2f}", ha="center", fontsize=8.2, fontweight="bold", color="#1b7837")
        ax_br.text(xi + w2 / 2, sub_z.loc[b, "ot_graph_11x11_r"] + 0.02, f"r={sub_z.loc[b, 'ot_graph_11x11_r']:.2f}\n(p={sub_z.loc[b, 'ot_mantel_p']:.3f})", ha="center", fontsize=7.6, fontweight="bold", color="#54278f")
    ax_br.axhline(0.0, color="gray", lw=0.8)
    ax_br.set_xticks(xb)
    ax_br.set_xticklabels(["E1 → E4", "E1 → E2", "E1 → E3"], fontsize=9.5)
    ax_br.set_ylim(0.0, 1.05)
    ax_br.set_ylabel("Pearson Correlation with E1", fontsize=9.2)
    ax_br.set_title("Atlas Composition & 11×11 OT Graph Conservation (Per-Batch Z)", fontsize=10.0, fontweight="bold")
    ax_br.legend(frameon=False, fontsize=8.0, loc="upper right")
    ax_br.grid(axis="y", alpha=0.25)
    ax_br.spines["top"].set_visible(False)
    ax_br.spines["right"].set_visible(False)

    for ext in ("pdf", "png"):
        fig.savefig(GEN_DIR / f"3_3_atlas_generalization.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {GEN_DIR / '3_3_atlas_generalization'}.{{pdf,png}} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
