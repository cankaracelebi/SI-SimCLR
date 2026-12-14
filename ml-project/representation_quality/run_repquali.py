#!/usr/bin/env python3
"""


Runs:
  3.1.A  Unsupervised temperature selection via RankMe on the 13-point SI-SimCLR sweep
  3.1.B  Conditional well-associated clustering (Level 1: batch x mut_cond;
         Level 2: batch x cell_line x mut_cond) + Fixed-UMAP Fig. 2C vs original max-ARI
  3.1.C  Within-batch biological generalisation across unseen wells (StratifiedGroupKFold
         by well_uid, StandardScaler fit strictly on training wells, PyTorchLogisticRegression)

Saves all tables (CSV) and summary plots (PNG + PDF) to results/representation_quality/.
"""
import os
import pickle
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
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from joblib import Parallel, delayed
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
import torch
from umap import UMAP

from utils.supervised_classification import PyTorchLogisticRegression

plt.rcParams["pdf.fonttype"] = 42

OUT_DIR = REPO_ROOT / "results" / "representation_quality"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EMB_DIR = REPO_ROOT / "embeddings"

# (filename, feature_prefix, min_variance)
BASELINE_SPECS = {
    "SI-SimCLR":           ("SI_SimCLR.csv",                    "emb", 0.0),
    "Standard SimCLR":     ("Standard_SimCLR.csv",              "emb", 0.0),
    "Pretrained ResNet18": ("pretrained_resnet_embeddings.csv", "emb", 0.0),
    "uniDINO":             ("uniDINO.csv",                      "emb", 1e-5),
    "CellPaint-SSL":       ("CellPaint-SSL.csv",                "emb", 1e-5),
    "Handcrafted":         ("handcrafted.csv",                  None,  0.0),
}

METHOD_ORDER = [
    "Handcrafted",
    "Pretrained ResNet18",
    "Standard SimCLR",
    "uniDINO",
    "CellPaint-SSL",
    "SI-SimCLR",
]

YAML_NAME_MAP = {
    "Augmented\nSimCLR": "SI-SimCLR",
    "Standard\nSimCLR": "Standard SimCLR",
    "Pretrained\nResNet18": "Pretrained ResNet18",
    "uniDINO": "uniDINO",
    "CellPaint SSL": "CellPaint-SSL",
    "hand-crafted": "Handcrafted",
}

TASKS = {
    "ALS": {
        "label_col": "als_label",
        "pos_label": "als",
        "filter": lambda df: df[df["condition"] == "untreated"],
    },
    "TIC high": {
        "label_col": "condition",
        "pos_label": "A1 high",
        "filter": lambda df: df[(df["als_label"] == "control") & df["condition"].isin(["untreated", "A1 high"])],
    },
    "TIC low": {
        "label_col": "condition",
        "pos_label": "A1 low",
        "filter": lambda df: df[(df["als_label"] == "control") & df["condition"].isin(["untreated", "A1 low"])],
    },
}


def load_annotations() -> pd.DataFrame:
    ann = pd.read_csv(REPO_ROOT / "data" / "crop16_EF_2405.csv")
    ann["file_name"] = ann["img_code"].apply(lambda x: os.path.basename(str(x)).split(".")[0])
    ann["mut_cond"] = ann["mutation"].astype(str) + "_" + ann["condition"].astype(str)
    ann = ann[ann["mutation"] != "SOD1"]
    ann = ann[~((ann["experiment"] == "E1") & (ann["well"] == 52) & (ann["fov"] == 5))].reset_index(drop=True)
    ann["well_uid"] = ann["experiment"].astype(str) + "_" + ann["plate"].astype(str) + "_" + ann["well"].astype(str)
    assert ann.groupby("well_uid")["cell_line"].nunique().max() == 1
    assert ann.groupby("well_uid")["mut_cond"].nunique().max() == 1
    return ann


def load_aligned_embedding(ann: pd.DataFrame, csv_path: Path, prefix="emb", min_var=0.0) -> np.ndarray:
    df = pd.read_csv(csv_path, low_memory=False)
    name_col = next(c for c in ("file_name", "img_code", "path", "simple_code") if c in df.columns)
    df["file_name"] = df[name_col].apply(lambda x: os.path.basename(str(x)).split(".")[0])
    df = df.drop_duplicates("file_name").set_index("file_name").loc[ann["file_name"]].reset_index()
    assert df["file_name"].equals(ann["file_name"]), f"Alignment mismatch in {csv_path}"
    if prefix is not None:
        cols = [c for c in df.columns if c.startswith(prefix)]
    else:
        drop = {"file_name", "img_code", "path", "Unnamed: 0"}
        cols = [c for c in df.columns if c not in drop and pd.api.types.is_numeric_dtype(df[c])]
    X = df[cols].values.astype(np.float64)
    X = X[:, X.var(axis=0) > min_var]
    assert not np.isnan(X).any(), f"NaNs in {csv_path}"
    return X


def compute_rankme(Z: np.ndarray, center: bool = False) -> float:
    Z = np.asarray(Z, dtype=np.float64)
    if center:
        Z = Z - Z.mean(axis=0, keepdims=True)
    s = np.linalg.svd(Z, compute_uv=False)
    total = float(s.sum())
    if total <= 0.0:
        return 1.0
    q = s / total
    q = q[q > 0.0]
    return float(np.exp(-np.sum(q * np.log(q))))


def run_section_3_1_a(ann: pd.DataFrame, Z_ref: np.ndarray):
    print("\n================ SECTION 3.1.A: RankMe Temperature Selection ================", flush=True)
    sweep_dir = EMB_DIR / "si_simclr_temperature_sweep"
    runs = pd.read_csv(sweep_dir / "run_temperature.txt", sep="\t").sort_values("temperature")
    uni_fn = pd.read_csv(EMB_DIR / "uniDINO.csv", usecols=["path"])["path"].apply(
        lambda x: os.path.basename(str(x)).split(".")[0]
    )
    row_idx = pd.Series(np.arange(len(uni_fn)), index=uni_fn).loc[ann["file_name"]].values

    tau_embs = {}
    for _, r in runs.iterrows():
        with open(sweep_dir / str(r["run_id"]) / "latent_embeddings_train.pickle", "rb") as f:
            Z_full = pickle.load(f)
        tau_embs[float(r["temperature"])] = np.asarray(Z_full[row_idx], dtype=np.float64)

    assert np.abs(tau_embs[0.1] - Z_ref).max() < 1e-5, "Alignment mismatch on tau=0.1!"

    N_PER_BATCH = 1000
    SEEDS = range(5)
    batches = sorted(ann["experiment"].unique())
    idx_map = {}
    for b in batches:
        sub = ann[ann["experiment"] == b]
        wells = list(sub.groupby("well_uid").groups.items())
        n_w = len(wells)
        base, rem = divmod(N_PER_BATCH, n_w)
        assert base + (1 if rem > 0 else 0) <= min(len(rows) for _, rows in wells)
        for seed in SEEDS:
            rng = np.random.RandomState(seed)
            chosen = []
            for rank, w_idx in enumerate(rng.permutation(n_w)):
                _, w_rows = wells[w_idx]
                k = base + (1 if rank < rem else 0)
                chosen.extend(rng.choice(w_rows.values, size=k, replace=False))
            idx_map[(b, seed)] = np.asarray(chosen)

    rows = []
    for tau, Z in sorted(tau_embs.items()):
        for b in batches:
            vals = [compute_rankme(Z[idx_map[(b, s)]], center=False) for s in SEEDS]
            rows.append({"tau": tau, "batch": b, "rankme_mean": float(np.mean(vals)), "rankme_std": float(np.std(vals))})

    per_batch_df = pd.DataFrame(rows)
    agg_df = (
        per_batch_df.groupby("tau")
        .agg(
            mean_rankme=("rankme_mean", "mean"),
            std_across_batches=("rankme_mean", "std"),
            min_batch_rankme=("rankme_mean", "min"),
            max_batch_rankme=("rankme_mean", "max"),
        )
        .reset_index()
        .sort_values("tau")
    )
    max_r = agg_df["mean_rankme"].max()
    tied = agg_df[agg_df["mean_rankme"] >= max_r * 0.99].sort_values(
        by=["min_batch_rankme", "tau"], ascending=[False, True]
    )
    winner = tied.iloc[0]

    per_batch_df.to_csv(OUT_DIR / "3_1_A_rankme_per_batch.csv", index=False)
    agg_df.to_csv(OUT_DIR / "3_1_A_rankme_aggregate.csv", index=False)
    print(f"Selected tau* = {winner['tau']} (mean RankMe = {winner['mean_rankme']:.2f}, tied={len(tied)})", flush=True)

    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for b in batches:
        sub = per_batch_df[per_batch_df["batch"] == b].sort_values("tau")
        ax.plot(sub["tau"], sub["rankme_mean"], marker="o", alpha=0.7, lw=1.6, label=b)
        ax.fill_between(sub["tau"], sub["rankme_mean"] - sub["rankme_std"], sub["rankme_mean"] + sub["rankme_std"], alpha=0.12)
    ax.plot(agg_df["tau"], agg_df["mean_rankme"], color="black", marker="s", lw=2.4, ms=6, label="Mean (E1–E4)")
    ax.axvline(winner["tau"], color="#1f77b4", ls="--", lw=1.6, label=f"RankMe selected (τ*={winner['tau']:g})")
    ax.axvline(0.1, color="#d62728", ls=":", lw=1.8, label="Paper label-selected (τ=0.1)")
    ax.set_xscale("log")
    ax.set_xticks(agg_df["tau"])
    ax.set_xticklabels([f"{t:g}" for t in agg_df["tau"]], rotation=45, ha="right")
    ax.set_xlabel("Contrastive Temperature τ (log scale)")
    ax.set_ylabel("Effective Rank R(Z_τ) [RankMe]")
    ax.set_title(f"3.1.A Unsupervised Temperature Selection via RankMe (N*={N_PER_BATCH}/batch)")
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, ncol=2, fontsize=9)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"3_1_A_rankme_vs_tau.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def _eval_well_ari_for_method(method: str, X: np.ndarray, ann: pd.DataFrame, seeds=range(5), nn=15, md=0.1, min_crops=20):
    warnings.filterwarnings("ignore")

    def eval_slice(X_sub, df_sub):
        n_wells = df_sub["well_uid"].nunique()
        if n_wells < 2:
            return None
        well_groups = [idx.values for idx in df_sub.groupby("well_uid").groups.values()]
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
            aris.append(adjusted_rand_score(df_sub["well_uid"].iloc[sample_ids].values, pred))
        return {
            "ari_mean": float(np.mean(aris)),
            "ari_std": float(np.std(aris)),
            "n_wells": int(n_wells),
            "crops_per_well": int(min_w),
        }

    # Level 1: batch x mut_cond
    cond_rows = []
    for (batch, mc), pos in ann.groupby(["experiment", "mut_cond"]).groups.items():
        res = eval_slice(X[pos], ann.iloc[pos].reset_index(drop=True))
        if res is not None:
            cond_rows.append({"method": method, "batch": batch, "mut_cond": mc, **res})

    # Level 2: batch x cell_line x mut_cond
    line_rows = []
    skipped = 0
    for (batch, line, mc), pos in ann.groupby(["experiment", "cell_line", "mut_cond"]).groups.items():
        res = eval_slice(X[pos], ann.iloc[pos].reset_index(drop=True))
        if res is None:
            skipped += 1
        else:
            line_rows.append({"method": method, "batch": batch, "cell_line": line, "mut_cond": mc, **res})

    # Companion check: Fixed-UMAP Fig 2C (mut_cond per batch)
    fig2c_rows = []
    for batch in sorted(ann["experiment"].unique()):
        mask = (ann["experiment"] == batch).values
        X_b = X[mask]
        y_b = ann.loc[mask, "mut_cond"].values
        K = len(np.unique(y_b))
        aris = []
        for seed in seeds:
            Y = UMAP(n_neighbors=nn, min_dist=md, n_components=2, random_state=seed).fit_transform(X_b)
            pred = KMeans(n_clusters=K, n_init=10, random_state=seed).fit_predict(Y)
            aris.append(adjusted_rand_score(y_b, pred))
        fig2c_rows.append({
            "method": method, "batch": batch, "K": int(K),
            "fixed_ari_mean": float(np.mean(aris)), "fixed_ari_std": float(np.std(aris)),
        })

    return method, cond_rows, line_rows, skipped, fig2c_rows


def run_section_3_1_b(ann: pd.DataFrame, embs_scaled: dict):
    print("\n================ SECTION 3.1.B: Conditional Well ARI & Fixed-UMAP Fig 2C ================", flush=True)
    t0 = time.time()

    # Export replication tables
    t_cond = ann.groupby(["experiment", "mut_cond"])["well_uid"].nunique().unstack(fill_value=0)
    t_line = ann.groupby(["experiment", "cell_line", "mut_cond"])["well_uid"].nunique().unstack(fill_value=0)
    t_cond.to_csv(OUT_DIR / "3_1_B_replication_wells_by_cond.csv")
    t_line.to_csv(OUT_DIR / "3_1_B_replication_wells_by_line.csv")

    results = Parallel(n_jobs=min(6, len(embs_scaled)))(
        delayed(_eval_well_ari_for_method)(m, embs_scaled[m], ann, seeds=range(5), nn=15, md=0.1)
        for m in METHOD_ORDER
    )

    cond_rows, line_rows, fig2c_rows = [], [], []
    skipped_total = 0
    for method, cr, lr, sk, f2c in results:
        cond_rows.extend(cr)
        line_rows.extend(lr)
        fig2c_rows.extend(f2c)
        skipped_total = sk  # identical per method

    cond_df = pd.DataFrame(cond_rows)
    line_df = pd.DataFrame(line_rows)
    fig2c_df = pd.DataFrame(fig2c_rows)

    # Merge Fixed-UMAP Fig 2C with original max-ARI YAML
    with open(REPO_ROOT / "results" / "reference" / "best_umap_kmeans_ari.yaml") as f:
        raw_yaml = yaml.safe_load(f)
    orig_rows = [
        {"method": YAML_NAME_MAP[m], "batch": b, "orig_max_ari": float(d["ari"]), "orig_nn": int(d["n_neighbors"]), "orig_md": float(d["min_dist"])}
        for m, bdict in raw_yaml.items() if m in YAML_NAME_MAP
        for b, d in bdict.items()
    ]
    fig2c_compare_df = pd.merge(fig2c_df, pd.DataFrame(orig_rows), on=["method", "batch"], how="left")

    cond_df.to_csv(OUT_DIR / "3_1_B_well_ari_cond_mut_cond.csv", index=False)
    line_df.to_csv(OUT_DIR / "3_1_B_well_ari_cond_cell_line.csv", index=False)
    fig2c_compare_df.to_csv(OUT_DIR / "3_1_B_fig2c_fixed_vs_max_ari.csv", index=False)

    print(f"Finished 3.1.B in {time.time() - t0:.1f}s (Level 1: {len(cond_df)} rows, Level 2: {len(line_df)} rows, skipped/method={skipped_total})")
    print("\n--- Level 1: Conditional Well ARI within (batch, mut_cond) ---")
    p1 = cond_df.pivot_table(index="method", columns="batch", values="ari_mean", aggfunc="mean").loc[METHOD_ORDER]
    p1["Mean"] = p1.mean(axis=1)
    print(p1.round(3).to_string())

    print("\n--- Level 2: Conditional Well ARI within (batch, cell_line, mut_cond) ---")
    p2 = line_df.pivot_table(index="method", columns="batch", values="ari_mean", aggfunc="mean").loc[METHOD_ORDER]
    p2["Mean"] = p2.mean(axis=1)
    print(p2.round(3).to_string())

    print("\n--- Fixed-UMAP Fig 2C vs Original Max-ARI (mean across E1–E4) ---")
    p3 = fig2c_compare_df.groupby("method")[["fixed_ari_mean", "orig_max_ari"]].mean().loc[METHOD_ORDER]
    print(p3.round(3).to_string())

    # Plot 3.1.B summary figure (3 panels)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))

    sns.boxplot(data=cond_df, x="method", y="ari_mean", order=METHOD_ORDER, ax=axes[0], color="#d9e6f2", showfliers=False)
    sns.stripplot(data=cond_df, x="method", y="ari_mean", hue="batch", order=METHOD_ORDER, ax=axes[0], dodge=True, size=4.5, alpha=0.8)
    axes[0].set_title("Well ARI | (batch, condition)")
    axes[0].set_ylabel("Conditional Well ARI (fixed UMAP nn=15)")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].legend(frameon=False, title="Batch", fontsize=8)

    sns.boxplot(data=line_df, x="method", y="ari_mean", order=METHOD_ORDER, ax=axes[1], color="#e8f2d9", showfliers=False)
    sns.stripplot(data=line_df, x="method", y="ari_mean", hue="batch", order=METHOD_ORDER, ax=axes[1], dodge=True, size=4.0, alpha=0.75)
    axes[1].set_title("Well ARI | (batch, cell line, condition)")
    axes[1].set_ylabel("Replicate-Well ARI (fixed UMAP nn=15)")
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].legend_.remove()

    plot_2c = fig2c_compare_df.melt(
        id_vars=["method", "batch"], value_vars=["fixed_ari_mean", "orig_max_ari"],
        var_name="protocol", value_name="ari"
    )
    plot_2c["protocol"] = plot_2c["protocol"].map({"fixed_ari_mean": "Fixed UMAP (nn=15)", "orig_max_ari": "Original Max-ARI"})
    sns.barplot(data=plot_2c, x="method", y="ari", hue="protocol", order=METHOD_ORDER, ax=axes[2], errorbar="sd", capsize=0.1)
    axes[2].set_title("Fig. 2C Condition ARI: Fixed vs Max-ARI")
    axes[2].set_ylabel("Condition ARI (mean ± SD across E1–E4)")
    axes[2].set_xlabel("")
    axes[2].tick_params(axis="x", rotation=30)
    axes[2].legend(frameon=False, title="", fontsize=8.5)

    for ax in axes:
        ax.grid(axis="y", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"3_1_B_conditional_well_ari.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return cond_df, line_df, fig2c_compare_df


def run_section_3_1_c(ann: pd.DataFrame, embs_raw: dict):
    print("\n================ SECTION 3.1.C: Within-Batch Well-Disjoint CV ================", flush=True)
    t0 = time.time()
    MAX_FOLDS = 5
    MODEL_SEEDS = (0,)
    batches = sorted(ann["experiment"].unique())

    unsupported = []
    for task_name, info in TASKS.items():
        label_col, pos_label = info["label_col"], info["pos_label"]
        task_df = info["filter"](ann)
        for batch in batches:
            sub = task_df[task_df["experiment"] == batch]
            y_bin = (sub[label_col].values == pos_label).astype(int)
            w_pos = sub.loc[y_bin == 1, "well_uid"].nunique()
            w_neg = sub.loc[y_bin == 0, "well_uid"].nunique()
            if min(w_pos, w_neg) < 2:
                unsupported.append({"batch": batch, "task": task_name, "n_wells_pos": int(w_pos), "n_wells_neg": int(w_neg)})
    unsupported_df = pd.DataFrame(unsupported)
    unsupported_df.to_csv(OUT_DIR / "3_1_C_unsupported_contrasts.csv", index=False)

    fold_rows, oof_rows = [], []
    for method in METHOD_ORDER:
        X_raw_all = embs_raw[method]
        print(f"  Running well-disjoint LogReg CV for {method}...", flush=True)
        for task_name, info in TASKS.items():
            label_col, pos_label = info["label_col"], info["pos_label"]
            task_df = info["filter"](ann)

            for batch in batches:
                sub = task_df[task_df["experiment"] == batch]
                pos_idx_global = sub.index.values
                sub_reset = sub.reset_index(drop=True)
                X_task = X_raw_all[pos_idx_global]
                y_str = sub_reset[label_col].values
                y_bin = (y_str == pos_label).astype(int)
                wells = sub_reset["well_uid"].values

                w_pos = sub_reset.loc[y_bin == 1, "well_uid"].nunique()
                w_neg = sub_reset.loc[y_bin == 0, "well_uid"].nunique()
                if min(w_pos, w_neg) < 2:
                    continue

                n_splits = min(int(w_pos), int(w_neg), MAX_FOLDS)
                sgkf = StratifiedGroupKFold(n_splits=n_splits)

                for m_seed in MODEL_SEEDS:
                    oof_probs = np.full(len(y_bin), np.nan, dtype=np.float64)
                    for fold_id, (tr, te) in enumerate(sgkf.split(X_task, y_bin, groups=wells)):
                        assert set(wells[tr]).isdisjoint(set(wells[te])), "Well leakage!"
                        if len(np.unique(y_bin[tr])) < 2 or len(np.unique(y_bin[te])) < 2:
                            continue

                        scaler = StandardScaler()
                        X_tr = scaler.fit_transform(X_task[tr])
                        X_te = scaler.transform(X_task[te])

                        clf = PyTorchLogisticRegression(input_dim=X_tr.shape[1], lr=1.0)
                        clf.fit(X_tr, y_str[tr], max_iter=100, seed=m_seed)
                        probs = clf.predict_proba(X_te)
                        pos_col = list(clf.classes_).index(pos_label)
                        pos_prob = probs[:, pos_col]

                        oof_probs[te] = pos_prob
                        crop_auc = float(roc_auc_score(y_bin[te], pos_prob))
                        te_wells = wells[te]
                        w_counts = pd.Series(te_wells).map(pd.Series(te_wells).value_counts()).values
                        well_weighted_auc = float(roc_auc_score(y_bin[te], pos_prob, sample_weight=1.0 / w_counts))
                        w_fold_df = pd.DataFrame({"well": te_wells, "y": y_bin[te], "p": pos_prob}).groupby("well").mean()
                        well_avg_fold_auc = float(roc_auc_score(w_fold_df["y"], w_fold_df["p"])) if w_fold_df["y"].nunique() == 2 else np.nan

                        fold_rows.append({
                            "method": method, "task": task_name, "batch": batch,
                            "model_seed": m_seed, "fold": fold_id, "n_splits": n_splits,
                            "n_wells_pos": int(w_pos), "n_wells_neg": int(w_neg),
                            "crop_auc": crop_auc,
                            "well_weighted_auc": well_weighted_auc,
                            "well_avg_fold_auc": well_avg_fold_auc,
                        })

                    valid = ~np.isnan(oof_probs)
                    w_oof_df = pd.DataFrame({"well": wells[valid], "y": y_bin[valid], "p": oof_probs[valid]}).groupby("well").mean()
                    oof_well_auc = float(roc_auc_score(w_oof_df["y"], w_oof_df["p"])) if w_oof_df["y"].nunique() == 2 else np.nan
                    oof_rows.append({
                        "method": method, "task": task_name, "batch": batch,
                        "model_seed": m_seed, "n_wells_total": len(w_oof_df),
                        "oof_well_avg_auc": oof_well_auc,
                    })

    folds_df = pd.DataFrame(fold_rows)
    oof_df = pd.DataFrame(oof_rows)
    folds_df.to_csv(OUT_DIR / "3_1_C_well_disjoint_cv_folds.csv", index=False)
    oof_df.to_csv(OUT_DIR / "3_1_C_well_disjoint_cv_oof_wells.csv", index=False)

    print(f"Finished 3.1.C in {time.time() - t0:.1f}s")
    print("\n--- Unsupported Contrasts ---")
    print(unsupported_df.to_string(index=False))

    print("\n--- 3.1.C Mean Fold-Wise Equal-Well-Weighted AUC (method x task) ---")
    p_ww = folds_df.pivot_table(index="method", columns="task", values="well_weighted_auc", aggfunc="mean").loc[METHOD_ORDER]
    p_ww["Mean"] = p_ww.mean(axis=1)
    print(p_ww.round(3).to_string())

    print("\n--- 3.1.C Out-of-Fold Well-Averaged Score AUC (method x task) ---")
    p_oof = oof_df.pivot_table(index="method", columns="task", values="oof_well_avg_auc", aggfunc="mean").loc[METHOD_ORDER]
    p_oof["Mean"] = p_oof.mean(axis=1)
    print(p_oof.round(3).to_string())

    print("\n--- 3.1.C Detailed Equal-Well-Weighted AUC (method x task x batch) ---")
    p_det = folds_df.pivot_table(index="method", columns=["task", "batch"], values="well_weighted_auc", aggfunc="mean").loc[METHOD_ORDER]
    print(p_det.round(3).to_string())

    # Plot 3.1.C summary (3 panels: ALS, TIC high, TIC low)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), sharey=True)
    for ax, task_name in zip(axes, ["ALS", "TIC high", "TIC low"]):
        sub = folds_df[folds_df["task"] == task_name]
        sns.boxplot(data=sub, x="method", y="well_weighted_auc", order=METHOD_ORDER, ax=ax, color="#e6eef8", showfliers=False)
        sns.stripplot(data=sub, x="method", y="well_weighted_auc", hue="batch", order=METHOD_ORDER, ax=ax, dodge=True, size=4.2, alpha=0.8)
        ax.axhline(0.5, color="gray", ls="--", lw=1.0, alpha=0.7)
        ax.set_title(f"{task_name} (Well-Disjoint CV)")
        ax.set_xlabel("")
        ax.set_ylabel("Equal-Well-Weighted ROC-AUC" if task_name == "ALS" else "")
        ax.set_ylim(0.35, 1.03)
        ax.tick_params(axis="x", rotation=30)
        ax.grid(axis="y", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if task_name != "TIC low":
            ax.legend_.remove()
        else:
            ax.legend(frameon=False, title="Batch", fontsize=8.5, loc="lower right")
    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"3_1_C_well_disjoint_auc.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return folds_df, oof_df


def plot_section_3_1_d_joint(cond_df, line_df, folds_df, oof_df):
    """Joint diagnostic scatter: Conditional Well ARI vs Held-Out-Well Biological AUC."""
    well_cond = cond_df.groupby("method")["ari_mean"].mean()
    well_line = line_df.groupby("method")["ari_mean"].mean()
    bio_ww = folds_df.groupby("method")["well_weighted_auc"].mean()
    bio_oof = oof_df.groupby("method")["oof_well_avg_auc"].mean()

    joint = pd.DataFrame({
        "well_ari_cond": well_cond,
        "well_ari_line": well_line,
        "bio_well_weighted_auc": bio_ww,
        "bio_oof_well_auc": bio_oof,
    }).loc[METHOD_ORDER]
    joint.to_csv(OUT_DIR / "3_1_D_joint_summary.csv")
    print("\n================ SECTION 3.1.D: Joint Summary ================")
    print(joint.round(3).to_string())

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    colors = sns.color_palette("tab10", len(METHOD_ORDER))
    for ax, (xcol, xlabel) in zip(
        axes,
        [("well_ari_cond", "Conditional Well ARI | (batch, condition)"),
         ("well_ari_line", "Replicate-Well ARI | (batch, cell line, condition)")],
    ):
        for c, m in zip(colors, METHOD_ORDER):
            x, y = joint.loc[m, xcol], joint.loc[m, "bio_well_weighted_auc"]
            ax.scatter(x, y, s=110, color=c, edgecolor="black", linewidth=0.8, zorder=3)
            ax.annotate(m, (x, y), xytext=(6, 4), textcoords="offset points", fontsize=9)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Held-Out-Well Biological AUC (equal-well-weighted)")
        ax.set_ylim(0.55, 1.0)
        ax.grid(True, alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_title("3.1.D: Biology Generalisation vs Condition-Conditional Well ARI")
    axes[1].set_title("3.1.D: Biology Generalisation vs Pure Replicate-Well ARI")
    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"3_1_D_joint_diagnostic.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    t_start = time.time()
    ann = load_annotations()
    print(f"Loaded annotations: N={len(ann)}, batches={ann['experiment'].value_counts().sort_index().to_dict()}", flush=True)

    embs_raw, embs_scaled = {}, {}
    for name in METHOD_ORDER:
        fname, prefix, min_var = BASELINE_SPECS[name]
        X = load_aligned_embedding(ann, EMB_DIR / fname, prefix=prefix, min_var=min_var)
        embs_raw[name] = X
        embs_scaled[name] = StandardScaler().fit_transform(X)
        print(f"  Loaded {name:22s}: {X.shape}", flush=True)

    run_section_3_1_a(ann, embs_raw["SI-SimCLR"])
    cond_df, line_df, _ = run_section_3_1_b(ann, embs_scaled)
    folds_df, oof_df = run_section_3_1_c(ann, embs_raw)
    plot_section_3_1_d_joint(cond_df, line_df, folds_df, oof_df)
    print(f"\nAll Section 3.1 analyses completed in {time.time() - t_start:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
