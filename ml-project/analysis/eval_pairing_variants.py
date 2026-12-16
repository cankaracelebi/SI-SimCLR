#!/usr/bin/env python3
"""Benchmark of the ConvNeXt pairing/negative variants and ViT-S/8 (RankMe, kNN mixing, disjoint CV, LOBO, ARIs).
Writes results/pairing_variants/pairing_variants_*.csv."""
import os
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
import torch
from joblib import Parallel, delayed
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.metrics import adjusted_rand_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from umap import UMAP
from umap.umap_ import fuzzy_simplicial_set

from run_repquali import load_annotations, load_aligned_embedding, _eval_well_ari_for_method
from run_patient_disjoint_cv import PATIENT_MAP, eval_splits_for_method
from eval_r18_pretrained_vs_scratch import eval_well_disjoint, compute_knn_batch_mixing
from utils.supervised_classification import PyTorchLogisticRegression, train_torch_model

OUT_DIR = REPO_ROOT / "results" / "pairing_variants"
OUT_DIR.mkdir(parents=True, exist_ok=True)
EMB_DIR = REPO_ROOT / "embeddings"

MODELS = [
    ("CNx Adjacent (baseline)",  "SI_SimCLR_tau_sweep_convnext_pico_tau0p1_s42.csv"),
    ("CNx + same-plate neg.",    "SI_SimCLR_convnext_pico_same_plate_tau0p1_s42.csv"),
    ("CNx + cross-plate NNCLR",  "SI_SimCLR_convnext_pico_nnclr_cross_plate_tau0p1_s42.csv"),
    ("CNx + cross-donor NNCLR",  "SI_SimCLR_convnext_pico_nnclr_cross_donor_tau0p1_s42.csv"),
    ("CNx + same-well pos.",     "SI_SimCLR_convnext_pico_same_well_tau0p1_s42.csv"),
    ("SI-SimCLR (ViT-S/8)",      "SI_SimCLR_vits_p8_scratch.csv"),
]


def compute_rankme(Z: np.ndarray, center: bool = False) -> float:
    if center:
        Z = Z - Z.mean(axis=0, keepdims=True)
    s = np.linalg.svd(Z, compute_uv=False)
    tot = s.sum()
    if tot <= 0:
        return 1.0
    q = s / tot
    q = q[q > 0]
    return float(np.exp(-np.sum(q * np.log(q))))


def sample_well_balanced(ann: pd.DataFrame, n_per_batch: int = 1000, seeds=(0, 1, 2, 3, 4)):
    idx_map = {}
    for batch in sorted(ann["experiment"].unique()):
        sub = ann[ann["experiment"] == batch]
        wells = list(sub.groupby(["plate", "well"]).groups.items())
        n_w = len(wells)
        base, rem = divmod(n_per_batch, n_w)
        for seed in seeds:
            rng = np.random.RandomState(seed)
            chosen = []
            for rank, w_idx in enumerate(rng.permutation(n_w)):
                _, w_rows = wells[w_idx]
                k = base + (1 if rank < rem else 0)
                chosen.extend(rng.choice(w_rows.values, size=k, replace=False))
            idx_map[(batch, seed)] = np.asarray(chosen)
    return idx_map


def compute_within_cond_donor_knn(X_raw: np.ndarray, ann: pd.DataFrame, k: int = 15) -> float:
    X_s = StandardScaler().fit_transform(X_raw)
    norms = np.linalg.norm(X_s, axis=1, keepdims=True)
    X_n = np.divide(X_s, norms, out=np.zeros_like(X_s), where=norms > 1e-12)
    vals = []
    for (b, mc), grp in ann.groupby(["experiment", "mut_cond"]):
        if grp["cell_line"].nunique() < 2 or len(grp) <= k + 1:
            continue
        idx = grp.index.values
        lines = grp["cell_line"].values
        nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean", n_jobs=4).fit(X_n[idx])
        _, nbrs = nn.kneighbors(X_n[idx])
        vals.append(float((lines[nbrs[:, 1:]] == lines[:, None]).mean()))
    return float(np.mean(vals))


def eval_e1_spectral_a_donor_audit(X_scaled: np.ndarray, ann: pd.DataFrame, K: int = 11):
    e1_mask = (ann["experiment"] == "E1").values
    df_e1 = ann[e1_mask].reset_index(drop=True)
    X_e1 = X_scaled[e1_mask]
    A, _, _ = fuzzy_simplicial_set(X_e1, n_neighbors=15, random_state=42, metric="euclidean")
    A = 0.5 * (A + A.T)
    labels = SpectralClustering(
        n_clusters=K, affinity="precomputed", assign_labels="kmeans", random_state=42, n_init=10
    ).fit_predict(A)

    clone_ari = float(adjusted_rand_score(df_e1["cell_line"].values, labels))
    patient_ari = float(adjusted_rand_score(df_e1["patient_id"].values, labels))
    cond_ari = float(adjusted_rand_score(df_e1["mut_cond"].values, labels))
    top_shares = []
    for c in range(K):
        sub = df_e1[labels == c]
        if len(sub) == 0:
            continue
        top_shares.append(float(sub["cell_line"].value_counts(normalize=True).iloc[0]))
    return {
        "e1_specA_cond_ari": cond_ari,
        "e1_specA_clone_ari": clone_ari,
        "e1_specA_patient_ari": patient_ari,
        "e1_specA_mean_top_line": float(np.mean(top_shares)),
        "e1_specA_n_gt70pct": int(sum(s > 0.70 for s in top_shares)),
        "e1_specA_n_gt50pct": int(sum(s > 0.50 for s in top_shares)),
    }


def eval_lobo(method_name: str, X_scaled: np.ndarray, ann: pd.DataFrame, device: str):
    lobo_tasks = {
        "ALS": {"label_col": "als_label", "pos_label": "als",
                "filter": lambda df: df[df["condition"] == "untreated"]},
        "TIC high": {"label_col": "condition", "pos_label": "A1 high",
                     "filter": lambda df: df[(df["als_label"] == "control") & df["condition"].isin(["untreated", "A1 high"])]},
        "TIC low": {"label_col": "condition", "pos_label": "A1 low",
                    "filter": lambda df: df[(df["als_label"] == "control") & df["condition"].isin(["untreated", "A1 low"])]},
    }
    rows = []
    for task_name, info in lobo_tasks.items():
        lcol, plbl = info["label_col"], info["pos_label"]
        tdf = info["filter"](ann)
        valid_batches = [b for b in sorted(tdf["experiment"].unique()) if tdf[tdf["experiment"] == b][lcol].nunique() == 2]
        if len(valid_batches) < 2:
            continue
        n_per_class = min(int(tdf[tdf["experiment"] == b][lcol].value_counts().min()) for b in valid_batches)

        for test_batch in valid_batches:
            lr_aucs, mlp_aucs = [], []
            for ds_seed in (0, 1, 2):
                rng = np.random.RandomState(ds_seed)
                tr_idx, te_idx = [], []
                for b in valid_batches:
                    bsub = tdf[tdf["experiment"] == b]
                    chosen = []
                    for cls in sorted(bsub[lcol].unique()):
                        c_idx = bsub[bsub[lcol] == cls].index.values
                        chosen.extend(rng.choice(c_idx, n_per_class, replace=False))
                    if b == test_batch:
                        te_idx.extend(chosen)
                    else:
                        tr_idx.extend(chosen)
                X_tr, y_tr = X_scaled[tr_idx], ann.loc[tr_idx, lcol].values
                X_te, y_te = X_scaled[te_idx], ann.loc[te_idx, lcol].values
                y_te_bin = (y_te == plbl).astype(int)

                for m_seed in (0, 1, 2):
                    clf = PyTorchLogisticRegression(input_dim=X_tr.shape[1], lr=1.0)
                    clf.fit(X_tr, y_tr, max_iter=100, seed=m_seed)
                    probs = clf.predict_proba(X_te)
                    pos_i = list(clf.classes_).index(plbl)
                    lr_aucs.append(float(roc_auc_score(y_te_bin, probs[:, pos_i])))

                    ul = np.unique(y_tr)
                    l2i = {str(l): i for i, l in enumerate(ul)}
                    y_tr_int = np.array([l2i[str(x)] for x in y_tr])
                    _, m_probs = train_torch_model(
                        X_tr, y_tr_int, X_te, device,
                        hidden_sizes=(128,), lr=1e-3, max_epochs=100, seed=m_seed
                    )
                    m_pos = list(ul).index(plbl)
                    mlp_aucs.append(float(roc_auc_score(y_te_bin, m_probs[:, m_pos])))

            rows.append({
                "method": method_name, "task": task_name, "test_batch": test_batch,
                "lobo_logreg_auc": float(np.mean(lr_aucs)),
                "lobo_mlp_auc": float(np.mean(mlp_aucs)),
            })
    return rows


def run_umap_metrics_worker(name: str, X_scaled: np.ndarray, ann: pd.DataFrame):
    """Run all fixed-UMAP (k=15) ARI metrics for one model (parallel worker)."""
    t0 = time.time()
    batches = ann["experiment"].values

    # 1. Fixed-UMAP (k=15) Batch ARI (3 seeds)
    b_aris = []
    for s in range(3):
        Y = UMAP(n_neighbors=15, min_dist=0.1, random_state=s).fit_transform(X_scaled)
        pred = KMeans(n_clusters=4, n_init=10, random_state=s).fit_predict(Y)
        b_aris.append(float(adjusted_rand_score(batches, pred)))
    batch_ari = float(np.mean(b_aris))

    # 2. Fixed-UMAP (k=15) Cond ARI + Cond Well ARI (L1, L2 E1-E3, L2 E4) (3 seeds)
    _, cr, lr, _, f2c = _eval_well_ari_for_method(name, X_scaled, ann, seeds=range(3), nn=15, md=0.1)
    cond_ari = float(pd.DataFrame(f2c)["fixed_ari_mean"].mean())
    cr_df = pd.DataFrame(cr)
    lr_df = pd.DataFrame(lr)
    well_l1 = float(cr_df["ari_mean"].mean())
    rep_e13 = float(lr_df[lr_df["batch"].isin(["E1", "E2", "E3"])]["ari_mean"].mean())
    rep_e4 = float(lr_df[lr_df["batch"] == "E4"]["ari_mean"].mean())

    # 3. E4 within-plate replicate-well ARI (3 seeds)
    e4_mask = (ann["experiment"] == "E4").values
    df_e4 = ann[e4_mask].reset_index(drop=True)
    X_e4 = X_scaled[e4_mask]
    e4_in = []
    for s in range(3):
        Y4 = UMAP(n_neighbors=15, min_dist=0.1, random_state=s).fit_transform(X_e4)
        for _, grp in df_e4.groupby(["plate", "cell_line", "mut_cond"]):
            n_w = grp["well_uid"].nunique()
            if n_w < 2 or len(grp) < 10:
                continue
            idx = grp.index.values
            pred = KMeans(n_clusters=n_w, n_init=10, random_state=s).fit_predict(Y4[idx])
            e4_in.append(float(adjusted_rand_score(grp["well_uid"].values, pred)))
    rep_e4_inplate = float(np.mean(e4_in)) if e4_in else np.nan

    print(
        f"  [UMAP worker] {name}: done in {time.time()-t0:.1f}s | CondARI={cond_ari:.3f} | "
        f"BatchARI={batch_ari:.3f} | RepE13={rep_e13:.3f} | RepE4={rep_e4:.3f} -> inplate={rep_e4_inplate:.3f}",
        flush=True
    )
    return {
        "method": name,
        "cond_ari_k15": cond_ari,
        "batch_ari_k15": batch_ari,
        "well_ari_L1": well_l1,
        "rep_well_ari_E1_E3": rep_e13,
        "rep_well_ari_E4": rep_e4,
        "rep_well_ari_E4_within_plate": rep_e4_inplate,
    }


def load_model_embedding(ann, source):
    """source: a file in embeddings/ or a key of configs/embeddings_registry.yml"""
    if (EMB_DIR / source).is_file():
        return load_aligned_embedding(ann, EMB_DIR / source, prefix="emb", min_var=0.0)
    from utils.embeddings_registry import load_embedding
    return load_embedding(ann, source, scale=False)


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== Pairing-Variants Evaluation (device={device}) ===", flush=True)

    ann = load_annotations()
    ann["patient_id"] = ann["cell_line"].map(PATIENT_MAP)
    batches = ann["experiment"].values
    idx_map = sample_well_balanced(ann, n_per_batch=1000, seeds=(0, 1, 2, 3, 4))

    scaled_cache = {}
    stage1_rows = []
    all_lobo_rows = []
    all_split_rows = []

    print("\n--- STAGE 1: RankMe, kNN Mixing, CV Splits, LOBO (GPU), E1 Spectral-A ---", flush=True)
    for name, fname in MODELS:
        tm = time.time()
        X_raw = load_model_embedding(ann, fname)
        X_scaled = StandardScaler().fit_transform(X_raw)
        scaled_cache[name] = X_scaled

        rm_raw = np.mean([compute_rankme(X_raw[idx_map[(b, s)]], False) for b in ("E1", "E2", "E3", "E4") for s in range(5)])
        rm_ctr = np.mean([compute_rankme(X_raw[idx_map[(b, s)]], True) for b in ("E1", "E2", "E3", "E4") for s in range(5)])
        knn_batch = compute_knn_batch_mixing(X_raw, batches, k=30)
        knn_donor = compute_within_cond_donor_knn(X_raw, ann, k=15)

        w_rows = eval_well_disjoint(name, X_raw, ann)
        p_rows = eval_splits_for_method(name, X_raw, ann)
        all_split_rows.extend(w_rows + p_rows)
        sdf = pd.DataFrame(w_rows + p_rows)

        def mean_auc(regime, task, blist):
            sub = sdf[(sdf["regime"] == regime) & (sdf["task"] == task) & (sdf["batch"].isin(blist))]
            return float(sub.groupby("batch")["well_weighted_auc"].mean().mean()) if len(sub) else np.nan

        l_rows = eval_lobo(name, X_scaled, ann, device)
        all_lobo_rows.extend(l_rows)
        ldf = pd.DataFrame(l_rows)

        def lobo_stat(task, col):
            sub = ldf[ldf["task"] == task][col]
            return float(sub.mean()), float(sub.std(ddof=1))

        als_mlp_m, als_mlp_s = lobo_stat("ALS", "lobo_mlp_auc")
        als_lr_m, _ = lobo_stat("ALS", "lobo_logreg_auc")
        tich_mlp_m, _ = lobo_stat("TIC high", "lobo_mlp_auc")
        tich_lr_m, _ = lobo_stat("TIC high", "lobo_logreg_auc")

        spec_audit = eval_e1_spectral_a_donor_audit(X_scaled, ann, K=11)

        row = {
            "method": name,
            "rankme_raw": rm_raw,
            "rankme_ctr": rm_ctr,
            "knn30_same_batch": knn_batch,
            "knn15_same_donor_in_cond": knn_donor,
            "well_als_all": mean_auc("well_disjoint", "ALS", ["E1", "E2", "E3", "E4"]),
            "well_all_tasks": float(sdf[sdf["regime"] == "well_disjoint"].groupby(["task", "batch"])["well_weighted_auc"].mean().mean()),
            "clone_als_E3": mean_auc("cell_line_disjoint", "ALS", ["E3"]),
            "pat_als_E1": mean_auc("patient_disjoint", "ALS", ["E1"]),
            "pat_als_E4": mean_auc("patient_disjoint", "ALS", ["E4"]),
            "pat_als_E1E4": mean_auc("patient_disjoint", "ALS", ["E1", "E4"]),
            "donor_tich_E1E3E4": mean_auc("patient_disjoint", "TIC high", ["E1", "E3", "E4"]),
            "lobo_als_mlp_mean": als_mlp_m,
            "lobo_als_mlp_sd": als_mlp_s,
            "lobo_als_lr_mean": als_lr_m,
            "lobo_tich_mlp_mean": tich_mlp_m,
            "lobo_tich_lr_mean": tich_lr_m,
            **spec_audit,
        }
        stage1_rows.append(row)
        print(
            f"  [{time.time()-tm:4.1f}s] {name:26s} | RM={rm_raw:5.1f} | 30NN_B={knn_batch:.3f} | 15NN_D={knn_donor:.3f} | "
            f"WellAll={row['well_all_tasks']:.3f} | PatE1={row['pat_als_E1']:.3f} | PatE4={row['pat_als_E4']:.3f} | "
            f"E1E4={row['pat_als_E1E4']:.3f} | TICH_D={row['donor_tich_E1E3E4']:.3f} | "
            f"LOBO_MLP={als_mlp_m:.3f}+-{als_mlp_s:.3f} | SpecA_CloneARI={spec_audit['e1_specA_clone_ari']:.3f} "
            f"(>70%: {spec_audit['e1_specA_n_gt70pct']}/11)",
            flush=True
        )

    s1_df = pd.DataFrame(stage1_rows)
    s1_df.to_csv(OUT_DIR / "pairing_variants_stage1_summary.csv", index=False)
    pd.DataFrame(all_lobo_rows).to_csv(OUT_DIR / "pairing_variants_lobo_per_batch.csv", index=False)
    pd.DataFrame(all_split_rows).to_csv(OUT_DIR / "pairing_variants_splits_all.csv", index=False)

    print(f"\n--- STAGE 2: Parallel Fixed-UMAP (k=15) ARI Metrics across {len(MODELS)} CPU workers ---", flush=True)
    umap_rows = Parallel(n_jobs=min(6, len(MODELS)))(
        delayed(run_umap_metrics_worker)(name, scaled_cache[name], ann)
        for name, _ in MODELS
    )
    u_df = pd.DataFrame(umap_rows)
    full_df = pd.merge(s1_df, u_df, on="method", how="left")
    full_df.to_csv(OUT_DIR / "pairing_variants_summary.csv", index=False)

    print(f"\n=== ALL DONE in {time.time()-t0:.1f}s ===", flush=True)
    print(full_df.round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Table II/IV metrics for a list of embeddings.")
    ap.add_argument("--models", nargs="+", metavar="NAME=SOURCE",
                    help="SOURCE: a file in embeddings/ or a registry key (default: ConvNeXt, pairing variants, ViT-S/8)")
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    args = ap.parse_args()
    if args.models:
        MODELS = [tuple(m.split("=", 1)) for m in args.models]
    OUT_DIR = Path(args.out_dir)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    main()
