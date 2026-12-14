#!/usr/bin/env python3
"""
Run Section 3.1 (RankMe check, 3.1.B Conditional Well ARI + Fixed-UMAP Fig 2C,
3.1.C Within-Batch Well-Disjoint CV, 3.1.D Joint summary) for Frozen ImageNet
Pretrained ResNet50, verify Frozen ResNet18 matches the existing Pretrained ResNet18
baseline, and merge Pretrained ResNet50 cleanly into all Section 3.1 CSVs.
"""
import pickle
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "experiments" / "representation_quality"))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from umap import UMAP

from utils.embeddings_registry import load_annotations, load_embedding
from utils.supervised_classification import PyTorchLogisticRegression
from run_repquali import TASKS, compute_rankme


def _eval_slice_worker(X_sub, well_vals, seeds=range(5), nn=15, md=0.1, min_crops=20):
    warnings.filterwarnings("ignore")
    s_series = pd.Series(well_vals)
    well_groups = [idx.values for idx in s_series.groupby(s_series).groups.values()]
    n_wells = len(well_groups)
    if n_wells < 2:
        return None
    min_w = min(len(g) for g in well_groups)
    if min_w < min_crops:
        return None
    aris = []
    for seed in seeds:
        rng = np.random.RandomState(seed)
        sample_ids = np.concatenate([rng.choice(g, size=min_w, replace=False) for g in well_groups])
        Y = UMAP(
            n_neighbors=min(nn, len(sample_ids) - 1),
            min_dist=md,
            n_components=2,
            random_state=seed,
        ).fit_transform(X_sub[sample_ids])
        pred = KMeans(n_clusters=n_wells, n_init=10, random_state=seed).fit_predict(Y)
        aris.append(adjusted_rand_score(well_vals[sample_ids], pred))
    return {
        "ari_mean": float(np.mean(aris)),
        "ari_std": float(np.std(aris)),
        "n_wells": int(n_wells),
        "crops_per_well": int(min_w),
    }


def _eval_fig2c_batch_worker(batch, X_b, y_b, seeds=range(5), nn=15, md=0.1):
    warnings.filterwarnings("ignore")
    K = len(np.unique(y_b))
    aris = []
    for seed in seeds:
        Y = UMAP(n_neighbors=nn, min_dist=md, n_components=2, random_state=seed).fit_transform(X_b)
        pred = KMeans(n_clusters=K, n_init=10, random_state=seed).fit_predict(Y)
        aris.append(adjusted_rand_score(y_b, pred))
    return {
        "batch": batch, "K": int(K),
        "fixed_ari_mean": float(np.mean(aris)), "fixed_ari_std": float(np.std(aris)),
    }


def eval_3_1_b_parallel(method: str, X: np.ndarray, ann: pd.DataFrame, seeds=range(5), nn=15, md=0.1, n_jobs: int = 8):
    # Level 1: batch x mut_cond
    l1_jobs = [
        (batch, mc, X[pos], ann.iloc[pos]["well_uid"].values)
        for (batch, mc), pos in ann.groupby(["experiment", "mut_cond"]).groups.items()
    ]
    l1_out = Parallel(n_jobs=n_jobs)(
        delayed(_eval_slice_worker)(X_sub, wv, seeds=seeds, nn=nn, md=md)
        for _, _, X_sub, wv in l1_jobs
    )
    cond_rows = [
        {"method": method, "batch": b, "mut_cond": mc, **res}
        for (b, mc, _, _), res in zip(l1_jobs, l1_out) if res is not None
    ]

    # Level 2: batch x cell_line x mut_cond
    l2_jobs = [
        (batch, line, mc, X[pos], ann.iloc[pos]["well_uid"].values)
        for (batch, line, mc), pos in ann.groupby(["experiment", "cell_line", "mut_cond"]).groups.items()
    ]
    l2_out = Parallel(n_jobs=n_jobs)(
        delayed(_eval_slice_worker)(X_sub, wv, seeds=seeds, nn=nn, md=md)
        for _, _, _, X_sub, wv in l2_jobs
    )
    line_rows = [
        {"method": method, "batch": b, "cell_line": line, "mut_cond": mc, **res}
        for (b, line, mc, _, _), res in zip(l2_jobs, l2_out) if res is not None
    ]

    # Fixed-UMAP Fig 2C (4 batches in parallel)
    batches = sorted(ann["experiment"].unique())
    f2c_out = Parallel(n_jobs=min(4, n_jobs))(
        delayed(_eval_fig2c_batch_worker)(
            b, X[(ann["experiment"] == b).values], ann.loc[ann["experiment"] == b, "mut_cond"].values,
            seeds=seeds, nn=nn, md=md,
        )
        for b in batches
    )
    fig2c_rows = [{"method": method, **r} for r in f2c_out]
    return cond_rows, line_rows, fig2c_rows

RES_DIR = REPO_ROOT / "results" / "representation_quality"
OUT_CN = RES_DIR / "convnext_pico"
METHOD_NAME = "Pretrained ResNet50"


def eval_rankme_balanced(Z: np.ndarray, ann: pd.DataFrame, n_per_batch: int = 1000, seeds=range(5)):
    batches = sorted(ann["experiment"].unique())
    out = {}
    for b in batches:
        sub = ann[ann["experiment"] == b]
        wells = list(sub.groupby("well_uid").groups.items())
        n_w = len(wells)
        base, rem = divmod(n_per_batch, n_w)
        vals = []
        for seed in seeds:
            rng = np.random.RandomState(seed)
            chosen = []
            for rank, w_idx in enumerate(rng.permutation(n_w)):
                _, w_rows = wells[w_idx]
                k = base + (1 if rank < rem else 0)
                chosen.extend(rng.choice(w_rows.values, size=k, replace=False))
            vals.append(compute_rankme(Z[np.asarray(chosen)], center=False))
        out[b] = float(np.mean(vals))
    out["Mean"] = float(np.mean([out[b] for b in batches]))
    return out


def run_3_1_c_for_method(method: str, ann: pd.DataFrame, X_raw: np.ndarray):
    MAX_FOLDS = 5
    batches = sorted(ann["experiment"].unique())
    fold_rows, oof_rows = [], []
    for task_name, info in TASKS.items():
        label_col, pos_label = info["label_col"], info["pos_label"]
        task_df = info["filter"](ann)
        for batch in batches:
            sub = task_df[task_df["experiment"] == batch]
            pos_idx = sub.index.values
            sub_reset = sub.reset_index(drop=True)
            X_task = X_raw[pos_idx]
            y_str = sub_reset[label_col].values
            y_bin = (y_str == pos_label).astype(int)
            wells = sub_reset["well_uid"].values
            w_pos = sub_reset.loc[y_bin == 1, "well_uid"].nunique()
            w_neg = sub_reset.loc[y_bin == 0, "well_uid"].nunique()
            if min(w_pos, w_neg) < 2:
                continue
            n_splits = min(int(w_pos), int(w_neg), MAX_FOLDS)
            sgkf = StratifiedGroupKFold(n_splits=n_splits)
            oof_probs = np.full(len(y_bin), np.nan, dtype=np.float64)
            for fold_id, (tr, te) in enumerate(sgkf.split(X_task, y_bin, groups=wells)):
                assert set(wells[tr]).isdisjoint(set(wells[te]))
                if len(np.unique(y_bin[tr])) < 2 or len(np.unique(y_bin[te])) < 2:
                    continue
                scaler = StandardScaler()
                X_tr = scaler.fit_transform(X_task[tr])
                X_te = scaler.transform(X_task[te])
                clf = PyTorchLogisticRegression(input_dim=X_tr.shape[1], lr=1.0)
                clf.fit(X_tr, y_str[tr], max_iter=100, seed=0)
                probs = clf.predict_proba(X_te)
                pos_col = list(clf.classes_).index(pos_label)
                pos_prob = probs[:, pos_col]
                oof_probs[te] = pos_prob
                crop_auc = float(roc_auc_score(y_bin[te], pos_prob))
                te_wells = wells[te]
                w_counts = pd.Series(te_wells).map(pd.Series(te_wells).value_counts()).values
                well_weighted_auc = float(roc_auc_score(y_bin[te], pos_prob, sample_weight=1.0 / w_counts))
                w_fold_df = pd.DataFrame({"well": te_wells, "y": y_bin[te], "p": pos_prob}).groupby("well").mean()
                well_avg_fold_auc = (
                    float(roc_auc_score(w_fold_df["y"], w_fold_df["p"]))
                    if w_fold_df["y"].nunique() == 2
                    else np.nan
                )
                fold_rows.append({
                    "method": method, "task": task_name, "batch": batch,
                    "model_seed": 0, "fold": fold_id, "n_splits": n_splits,
                    "n_wells_pos": int(w_pos), "n_wells_neg": int(w_neg),
                    "crop_auc": crop_auc, "well_weighted_auc": well_weighted_auc,
                    "well_avg_fold_auc": well_avg_fold_auc,
                })
            valid = ~np.isnan(oof_probs)
            w_oof_df = pd.DataFrame({"well": wells[valid], "y": y_bin[valid], "p": oof_probs[valid]}).groupby("well").mean()
            oof_well_auc = (
                float(roc_auc_score(w_oof_df["y"], w_oof_df["p"]))
                if w_oof_df["y"].nunique() == 2
                else np.nan
            )
            oof_rows.append({
                "method": method, "task": task_name, "batch": batch,
                "model_seed": 0, "n_wells_total": len(w_oof_df),
                "oof_well_avg_auc": oof_well_auc,
            })
    return pd.DataFrame(fold_rows), pd.DataFrame(oof_rows)


def upsert_method(csv_path: Path, new_df: pd.DataFrame, method: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df[df["method"] != method].copy()
    merged = pd.concat([df, new_df], ignore_index=True)
    merged.to_csv(csv_path, index=False)
    return merged


def main():
    t0 = time.time()
    ann = load_annotations()

    # 1. Verify frozen ResNet18 pickle == existing Pretrained ResNet18 CSV
    X_r18_csv = load_embedding(ann, "resnet18_pretrained", scale=False)
    with open(REPO_ROOT / "embeddings" / "resnet18_imagenet" / "latent_embeddings_train.pickle", "rb") as f:
        X_r18_pkl = np.asarray(pickle.load(f), dtype=np.float64)
    max_diff = float(np.abs(X_r18_csv - X_r18_pkl).max())
    print(f"Frozen ResNet18 pickle vs Pretrained ResNet18 CSV: shape={X_r18_pkl.shape}, max_diff={max_diff:.2e}", flush=True)

    # 2. Load frozen ResNet50 via master registry
    X_r50_raw = load_embedding(ann, "resnet50_pretrained", scale=False)
    X_r50_scaled = StandardScaler().fit_transform(X_r50_raw)
    print(f"Loaded {METHOD_NAME}: {X_r50_raw.shape}", flush=True)

    # 3. Balanced RankMe check (effective rank comparison)
    rm18 = eval_rankme_balanced(X_r18_csv, ann)
    rm50 = eval_rankme_balanced(X_r50_raw, ann)
    print("RankMe (N*=1000/batch) ResNet18:", {k: round(v, 1) for k, v in rm18.items()}, flush=True)
    print("RankMe (N*=1000/batch) ResNet50:", {k: round(v, 1) for k, v in rm50.items()}, flush=True)

    # 4. Section 3.1.B: Conditional Well ARI (Level 1 & Level 2) + Fixed-UMAP Fig 2C
    t_b = time.time()
    cr, lr, f2c = eval_3_1_b_parallel(METHOD_NAME, X_r50_scaled, ann, seeds=range(5), nn=15, md=0.1, n_jobs=8)
    print(f"Finished {METHOD_NAME} 3.1.B in {time.time() - t_b:.1f}s", flush=True)

    # E4 across-plate vs within-plate check
    e4_mask = (ann["experiment"] == "E4").values
    df_e4 = ann[e4_mask].reset_index(drop=True)
    X_e4 = X_r50_scaled[e4_mask]

    def e4_ari(cols):
        scores = []
        for _, pos in df_e4.groupby(cols).groups.items():
            sub = df_e4.iloc[pos].reset_index(drop=True)
            if sub["well_uid"].nunique() < 2:
                continue
            wg = [idx.values for idx in sub.groupby("well_uid").groups.values()]
            mw = min(len(g) for g in wg)
            if mw < 20:
                continue
            rng = np.random.RandomState(0)
            ids = np.concatenate([rng.choice(g, size=mw, replace=False) for g in wg])
            Y = UMAP(n_neighbors=15, min_dist=0.1, random_state=0).fit_transform(X_e4[pos][ids])
            pred = KMeans(n_clusters=len(wg), n_init=10, random_state=0).fit_predict(Y)
            scores.append(adjusted_rand_score(sub["well_uid"].iloc[ids].values, pred))
        return float(np.mean(scores))

    print(
        f"{METHOD_NAME} E4 replicate-well ARI: across plates={e4_ari(['cell_line', 'mut_cond']):.3f} "
        f"-> within plate={e4_ari(['plate', 'cell_line', 'mut_cond']):.3f}",
        flush=True,
    )

    # 5. Section 3.1.C: Within-Batch Well-Disjoint CV
    t_c = time.time()
    r50_folds, r50_oof = run_3_1_c_for_method(METHOD_NAME, ann, X_r50_raw)
    print(f"Finished {METHOD_NAME} 3.1.C in {time.time() - t_c:.1f}s", flush=True)

    # 6. Merge idempotently into BOTH main 3.1 CSVs and ConvNeXt merged CSVs
    cr_df = pd.DataFrame(cr)
    lr_df = pd.DataFrame(lr)
    f2c_df = pd.DataFrame(f2c)
    f2c_df["orig_max_ari"] = np.nan
    f2c_df["orig_nn"] = np.nan
    f2c_df["orig_md"] = np.nan

    cond_main = upsert_method(RES_DIR / "3_1_B_well_ari_cond_mut_cond.csv", cr_df, METHOD_NAME)
    line_main = upsert_method(RES_DIR / "3_1_B_well_ari_cond_cell_line.csv", lr_df, METHOD_NAME)
    f2c_main = upsert_method(RES_DIR / "3_1_B_fig2c_fixed_vs_max_ari.csv", f2c_df, METHOD_NAME)
    folds_main = upsert_method(RES_DIR / "3_1_C_well_disjoint_cv_folds.csv", r50_folds, METHOD_NAME)
    oof_main = upsert_method(RES_DIR / "3_1_C_well_disjoint_cv_oof_wells.csv", r50_oof, METHOD_NAME)

    joint_main = pd.DataFrame({
        "well_ari_cond": cond_main.groupby("method")["ari_mean"].mean(),
        "well_ari_line": line_main.groupby("method")["ari_mean"].mean(),
        "bio_well_weighted_auc": folds_main.groupby("method")["well_weighted_auc"].mean(),
        "bio_oof_well_auc": oof_main.groupby("method")["oof_well_avg_auc"].mean(),
    })
    joint_main.to_csv(RES_DIR / "3_1_D_joint_summary.csv")

    if OUT_CN.is_dir():
        cond_cn = upsert_method(OUT_CN / "3_1_B_well_ari_cond_mut_cond_with_convnext.csv", cr_df, METHOD_NAME)
        line_cn = upsert_method(OUT_CN / "3_1_B_well_ari_cond_cell_line_with_convnext.csv", lr_df, METHOD_NAME)
        upsert_method(OUT_CN / "3_1_B_fig2c_fixed_vs_max_with_convnext.csv", f2c_df, METHOD_NAME)
        folds_cn = upsert_method(OUT_CN / "3_1_C_folds_with_convnext.csv", r50_folds, METHOD_NAME)
        oof_cn = upsert_method(OUT_CN / "3_1_C_oof_with_convnext.csv", r50_oof, METHOD_NAME)
        joint_cn = pd.DataFrame({
            "well_ari_cond": cond_cn.groupby("method")["ari_mean"].mean(),
            "well_ari_line_e13": line_cn[line_cn["batch"].isin(["E1", "E2", "E3"])].groupby("method")["ari_mean"].mean(),
            "bio_ww": folds_cn.groupby("method")["well_weighted_auc"].mean(),
            "bio_oof": oof_cn.groupby("method")["oof_well_avg_auc"].mean(),
        })
        joint_cn.to_csv(OUT_CN / "3_1_D_joint_with_convnext.csv")

    # 7. Print summary tables
    print("\n================ Pretrained ResNet50 Summary ================")
    print("3.1.B Level 1 (cond mut_cond):", cr_df.groupby("batch")["ari_mean"].mean().round(3).to_dict(),
          "Mean:", round(cr_df["ari_mean"].mean(), 3))
    print("3.1.B Level 2 (cond cell_line x mut_cond):", lr_df.groupby("batch")["ari_mean"].mean().round(3).to_dict(),
          "E1-E3 Mean:", round(lr_df[lr_df["batch"].isin(["E1", "E2", "E3"])]["ari_mean"].mean(), 3),
          "All Mean:", round(lr_df["ari_mean"].mean(), 3))
    print("3.1.B Fixed-UMAP Fig 2C:", f2c_df.set_index("batch")["fixed_ari_mean"].round(3).to_dict(),
          "Mean:", round(f2c_df["fixed_ari_mean"].mean(), 3))
    print("\n3.1.C Equal-Well-Weighted AUC (method x task):")
    p_ww = folds_cn.pivot_table(index="method", columns="task", values="well_weighted_auc", aggfunc="mean")
    p_ww["Mean"] = p_ww.mean(axis=1)
    print(p_ww.round(3).to_string())
    print("\n3.1.D Joint Summary (all methods):")
    print(joint_cn.round(3).to_string())
    print(f"\nDone in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
