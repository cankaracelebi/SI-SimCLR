#!/usr/bin/env python3
"""Blind per-batch Spectral-A atlas and frozen-E1 transfer for the ConvNeXt pairing variants and the lab R18.
Writes results/pairing_variants/atlas/."""
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "ml-project" / "analysis"))

import numpy as np
import pandas as pd
import ot
from joblib import Parallel, delayed
from scipy import sparse
from scipy.sparse.linalg import eigsh
from scipy.stats import chi2_contingency, pearsonr, spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from umap.umap_ import fuzzy_simplicial_set

from run_repquali import load_annotations, load_aligned_embedding
from run_patient_disjoint_cv import PATIENT_MAP
from test_3_3_generalization import l2_norm, compute_cosine_entropic_ot_fixed_states, mantel_test

OUT_DIR = REPO_ROOT / "results" / "pairing_variants" / "atlas"
OUT_DIR.mkdir(parents=True, exist_ok=True)
EMB_DIR = REPO_ROOT / "embeddings"

BATCH_ORDER = ["E1", "E4", "E2", "E3"]
COND_ORDER_4 = ["CTRL_untreated", "CTRL_A1 high", "VCP_untreated", "VCP_A1 high"]

MODELS = [
    ("SI-SimCLR R18 (lab)",      "SI_SimCLR.csv"),
    ("CNx Adjacent (baseline)",  "SI_SimCLR_tau_sweep_convnext_pico_tau0p1_s42.csv"),
    ("CNx + same-plate neg.",    "SI_SimCLR_convnext_pico_same_plate_tau0p1_s42.csv"),
    ("CNx + cross-plate NNCLR",  "SI_SimCLR_convnext_pico_nnclr_cross_plate_tau0p1_s42.csv"),
    ("CNx + cross-donor NNCLR",  "SI_SimCLR_convnext_pico_nnclr_cross_donor_tau0p1_s42.csv"),
    ("CNx + same-well pos.",     "SI_SimCLR_convnext_pico_same_well_tau0p1_s42.csv"),
]


def weighted_modularity(A: sparse.csr_matrix, labels: np.ndarray) -> float:
    """Newman weighted modularity Q on symmetric sparse affinity matrix A."""
    deg = np.asarray(A.sum(axis=1)).ravel()
    two_m = float(deg.sum())
    if two_m <= 0:
        return 0.0
    Q = 0.0
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        e_in = float(A[idx][:, idx].sum())
        d_c = float(deg[idx].sum())
        Q += e_in / two_m - (d_c / two_m) ** 2
    return float(Q)


def blind_spectral_a_batch(X_b: np.ndarray, k_umap: int = 15, k_range=range(2, 21), seed: int = 0):
    """Build 512-d fuzzy graph A (k=15), sweep Spectral-A K in [2..20], pick max Q blindly."""
    A, _, _ = fuzzy_simplicial_set(X_b, n_neighbors=k_umap, random_state=seed, metric="euclidean")
    A = 0.5 * (A + A.T)
    A = A.tocsr().astype(np.float64)
    A.setdiag(0.0)
    A.eliminate_zeros()

    deg = np.asarray(A.sum(axis=1)).ravel()
    inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    M = (sparse.diags(inv_sqrt) @ A @ sparse.diags(inv_sqrt)).tocsr()
    k_max = max(k_range)
    vals, vecs = eigsh(M, k=k_max + 2, which="LA")
    order = np.argsort(vals)[::-1]
    vecs = vecs[:, order]

    best_Q = -1e9
    best_K = 2
    best_lbl = None
    for K in k_range:
        U = vecs[:, :K].copy()
        U = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
        lbl = KMeans(n_clusters=K, n_init=15, random_state=seed).fit_predict(U) + 1
        Q = weighted_modularity(A, lbl)
        if Q > best_Q:
            best_Q = Q
            best_K = K
            best_lbl = lbl
    return best_K, best_Q, best_lbl


def bh_fdr(pvals):
    """Pure-NumPy Benjamini-Hochberg FDR adjustment."""
    p = np.asarray(pvals, dtype=np.float64)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out


def compute_enrichment_rate(df_b: pd.DataFrame, labels: np.ndarray) -> float:
    """Fraction of substates significantly enriched (chi2 vs rest, BH FDR < 0.05)."""
    pvals = []
    states = np.unique(labels)
    for s in states:
        in_s = (labels == s)
        ct = pd.crosstab(in_s, df_b["mut_cond"].values)
        if ct.shape[0] < 2 or ct.shape[1] < 2:
            pvals.append(1.0)
        else:
            _, p, _, _ = chi2_contingency(ct)
            pvals.append(float(p))
    qvals = bh_fdr(pvals)
    return float((qvals < 0.05).mean())


def same_genotype_ot_lift(P: np.ndarray, df_b: pd.DataFrame, labels: np.ndarray, states: np.ndarray):
    """Dominant-genotype same-genotype OT flow share and lift over chance."""
    dom_geno = {}
    for s in states:
        sub = df_b[labels == s]
        dom_geno[s] = sub["mutation"].value_counts().index[0] if len(sub) else "CTRL"
    geno_arr = np.array([dom_geno[s] for s in states])
    K = len(states)
    off = ~np.eye(K, dtype=bool)
    same_mask = (geno_arr[:, None] == geno_arr[None, :]) & off
    total_off = float(P[off].sum())
    if total_off <= 0:
        return np.nan, np.nan
    same_share = float(P[same_mask].sum() / total_off)
    chance = float(same_mask.sum() / off.sum())
    return same_share, same_share - chance


def eval_one_model(name: str, fname: str, ann: pd.DataFrame):
    t0 = time.time()
    X_raw = load_aligned_embedding(ann, EMB_DIR / fname, prefix="emb", min_var=0.0)
    X_global = StandardScaler().fit_transform(X_raw)

    batch_rows = []
    e1_lbl = None
    e1_K = None

    # 1. Per-batch blind Spectral-A
    for b in BATCH_ORDER:
        mb = (ann["experiment"] == b).values
        df_b = ann.loc[mb].reset_index(drop=True)
        X_b = X_global[mb]
        K_b, Q_b, lbl_b = blind_spectral_a_batch(X_b, k_umap=15, k_range=range(2, 21), seed=0)
        states_b = np.arange(1, K_b + 1)

        if b == "E1":
            e1_lbl = lbl_b
            e1_K = K_b

        cond_ari = float(adjusted_rand_score(df_b["mut_cond"].values, lbl_b))
        clone_ari = float(adjusted_rand_score(df_b["cell_line"].values, lbl_b))
        pat_ari = float(adjusted_rand_score(df_b["patient_id"].values, lbl_b))
        top_shares = [
            float(df_b.loc[lbl_b == s, "cell_line"].value_counts(normalize=True).iloc[0])
            for s in states_b
        ]
        enr_rate = compute_enrichment_rate(df_b, lbl_b)

        # Partial-OT same-genotype lift on this batch's blind atlas
        P_b, _ = compute_cosine_entropic_ot_fixed_states(l2_norm(X_b), lbl_b, states_b, seed=0)
        sg_share, sg_lift = same_genotype_ot_lift(P_b, df_b, lbl_b, states_b)

        batch_rows.append({
            "method": name, "batch": b, "K_b": int(K_b), "Q_max": round(Q_b, 4),
            "cond_ari": round(cond_ari, 4), "clone_ari": round(clone_ari, 4),
            "patient_ari": round(pat_ari, 4),
            "mean_top_line_share": round(float(np.mean(top_shares)), 4),
            "n_gt70pct": int(sum(x > 0.70 for x in top_shares)),
            "frac_gt70pct": round(float(np.mean([x > 0.70 for x in top_shares])), 4),
            "frac_enriched": round(enr_rate, 4),
            "ot_same_geno_share": round(sg_share, 4),
            "ot_same_geno_lift": round(sg_lift, 4),
        })

    # 2. Frozen E1 Atlas Transfer to E2, E3, E4 (global_z & per_batch_z)
    m_e1 = (ann["experiment"] == "E1").values
    df_e1 = ann.loc[m_e1].reset_index(drop=True)
    df_e1["e1_substate"] = e1_lbl
    states = np.arange(1, e1_K + 1)

    ct_e1_4 = pd.crosstab(df_e1["e1_substate"], df_e1["mut_cond"]).reindex(index=states, columns=COND_ORDER_4, fill_value=0)
    prof_e1_row = ct_e1_4.div(np.maximum(ct_e1_4.sum(axis=1), 1), axis=0)
    ct_vcp = pd.crosstab(df_e1["e1_substate"], df_e1["mutation"]).reindex(index=states, columns=["CTRL", "VCP"], fill_value=0)
    p_vcp_given_s = (ct_vcp["VCP"] / np.maximum(ct_vcp.sum(axis=1), 1)).values

    e1_ctrl_tic = df_e1[(df_e1["als_label"] == "control") & (df_e1["condition"].isin(["untreated", "A1 high"]))]
    ct_tic = pd.crosstab(e1_ctrl_tic["e1_substate"], e1_ctrl_tic["condition"]).reindex(index=states, columns=["untreated", "A1 high"], fill_value=0)
    p_tich_given_s = ((ct_tic["A1 high"] + 0.5) / (ct_tic.sum(axis=1) + 1.0)).values

    transfer_rows = []
    for norm_mode in ("global_z", "per_batch_z"):
        if norm_mode == "global_z":
            X_use = {b: l2_norm(X_global[(ann["experiment"] == b).values]) for b in BATCH_ORDER}
        else:
            X_use = {b: l2_norm(StandardScaler().fit_transform(X_raw[(ann["experiment"] == b).values])) for b in BATCH_ORDER}

        nn = NearestNeighbors(n_neighbors=15, metric="cosine").fit(X_use["E1"])
        P_e1, _ = compute_cosine_entropic_ot_fixed_states(X_use["E1"], e1_lbl, states, seed=0)

        for b in ("E4", "E2", "E3"):
            mb = (ann["experiment"] == b).values
            df_b = ann.loc[mb].reset_index(drop=True)
            _, nbrs = nn.kneighbors(X_use[b])
            nbr_states = e1_lbl[nbrs]
            probs = np.zeros((len(df_b), e1_K), dtype=np.float64)
            for s_idx, s in enumerate(states):
                probs[:, s_idx] = (nbr_states == s).mean(axis=1)
            pred_state = states[probs.argmax(axis=1)]
            df_b["proj_state"] = pred_state

            m_als = (df_b["condition"] == "untreated").values
            y_als = (df_b.loc[m_als, "als_label"] == "als").astype(int).values
            auc_als = float(roc_auc_score(y_als, probs[m_als] @ p_vcp_given_s))

            m_tic = ((df_b["als_label"] == "control") & (df_b["condition"].isin(["untreated", "A1 high"]))).values
            y_tic = (df_b.loc[m_tic, "condition"] == "A1 high").astype(int).values
            auc_tic = float(roc_auc_score(y_tic, probs[m_tic] @ p_tich_given_s))

            ct_b_4 = pd.crosstab(df_b["proj_state"], df_b["mut_cond"]).reindex(index=states, columns=COND_ORDER_4, fill_value=0)
            populated = (ct_b_4.sum(axis=1) >= 15).values
            prof_b_row = ct_b_4.div(np.maximum(ct_b_4.sum(axis=1), 1), axis=0)
            if populated.sum() >= 2:
                r_prof, _ = pearsonr(prof_e1_row.values[populated].ravel(), prof_b_row.values[populated].ravel())
            else:
                r_prof = np.nan

            P_b, pres_b = compute_cosine_entropic_ot_fixed_states(X_use[b], pred_state, states, seed=0)
            valid_idx = [i for i, s in enumerate(states) if s in pres_b and populated[i]]
            if len(valid_idx) >= 3:
                r_ot, rho_ot, p_ot = mantel_test(P_e1, P_b, valid_idx, n_perm=2000, seed=0)
            else:
                r_ot, rho_ot, p_ot = np.nan, np.nan, np.nan

            transfer_rows.append({
                "method": name, "norm": norm_mode, "batch": b, "K_E1": int(e1_K),
                "populated_states": int(populated.sum()),
                "frac_populated": round(float(populated.mean()), 3),
                "zeroshot_ALS_AUC": round(auc_als, 3),
                "zeroshot_TICh_AUC": round(auc_tic, 3),
                "enrichment_r": round(float(r_prof), 3) if not np.isnan(r_prof) else np.nan,
                "ot_graph_r": round(float(r_ot), 3) if not np.isnan(r_ot) else np.nan,
                "ot_mantel_p": round(float(p_ot), 4) if not np.isnan(p_ot) else np.nan,
            })

    print(f"  [Atlas] {name:26s} done in {time.time()-t0:.1f}s (E1 K={e1_K})", flush=True)
    return batch_rows, transfer_rows


def main():
    t0 = time.time()
    ann = load_annotations()
    ann["patient_id"] = ann["cell_line"].map(PATIENT_MAP)
    print(f"=== Running Blind Atlas & Frozen E1 Transfer for {len(MODELS)} models (6 parallel workers) ===", flush=True)

    results = Parallel(n_jobs=min(6, len(MODELS)))(
        delayed(eval_one_model)(name, fname, ann) for name, fname in MODELS
    )
    b_rows = [r for br, _ in results for r in br]
    t_rows = [r for _, tr in results for r in tr]

    bdf = pd.DataFrame(b_rows)
    tdf = pd.DataFrame(t_rows)
    bdf.to_csv(OUT_DIR / "atlas_per_batch_blind.csv", index=False)
    tdf.to_csv(OUT_DIR / "atlas_e1_transfer.csv", index=False)

    # Compact per-model summary table
    sum_rows = []
    for name, _ in MODELS:
        bs = bdf[bdf["method"] == name]
        tg = tdf[(tdf["method"] == name) & (tdf["norm"] == "global_z")]
        tp = tdf[(tdf["method"] == name) & (tdf["norm"] == "per_batch_z")]
        sum_rows.append({
            "method": name,
            "K_E1": int(bs[bs["batch"] == "E1"]["K_b"].iloc[0]),
            "mean_cond_ari": round(bs["cond_ari"].mean(), 3),
            "mean_clone_ari": round(bs["clone_ari"].mean(), 3),
            "mean_pat_ari": round(bs["patient_ari"].mean(), 3),
            "mean_top_line": round(bs["mean_top_line_share"].mean(), 3),
            "mean_frac_gt70": round(bs["frac_gt70pct"].mean(), 3),
            "mean_ot_lift": round(bs["ot_same_geno_lift"].mean(), 3),
            "gz_pop_frac": round(tg["frac_populated"].mean(), 3),
            "gz_ALS_AUC": round(tg["zeroshot_ALS_AUC"].mean(), 3),
            "gz_TICh_AUC": round(tg["zeroshot_TICh_AUC"].mean(), 3),
            "gz_OT_r": round(tg["ot_graph_r"].mean(), 3),
            "gz_sig_mantel": int((tg["ot_mantel_p"] < 0.05).sum()),
            "pbz_pop_frac": round(tp["frac_populated"].mean(), 3),
            "pbz_ALS_AUC": round(tp["zeroshot_ALS_AUC"].mean(), 3),
            "pbz_TICh_AUC": round(tp["zeroshot_TICh_AUC"].mean(), 3),
            "pbz_OT_r": round(tp["ot_graph_r"].mean(), 3),
            "pbz_sig_mantel": int((tp["ot_mantel_p"] < 0.05).sum()),
        })
    sdf = pd.DataFrame(sum_rows)
    sdf.to_csv(OUT_DIR / "atlas_model_summary.csv", index=False)

    print(f"\n=== ALL ATLAS EVALS DONE in {time.time()-t0:.1f}s ===", flush=True)
    print(sdf.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
