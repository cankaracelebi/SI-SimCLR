#!/usr/bin/env python3
"""Conditional well ARI (report III-B), well-disjoint CV (III-C), well ARI vs AUC for SI-SimCLR ConvNeXt-Pico,
merged with the baseline CSVs.
Writes results/representation_quality/convnext_pico/ and beamer_figs_convnext/."""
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from umap import UMAP

from utils.supervised_classification import PyTorchLogisticRegression
from run_repquali import load_annotations, load_aligned_embedding, TASKS, _eval_well_ari_for_method

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

RES_DIR = REPO_ROOT / "results" / "representation_quality"
FIG_DIR = RES_DIR / "beamer_figs_convnext"
FIG_DIR.mkdir(parents=True, exist_ok=True)
OUT_CN = RES_DIR / "convnext_pico"
OUT_CN.mkdir(parents=True, exist_ok=True)

CN_NAME = "SI-SimCLR (ConvNeXt)"
CN_CSV = REPO_ROOT / "embeddings" / "SI_SimCLR_tau_sweep_convnext_pico_tau0p1_s42.csv"

METHOD_ORDER = [
    "Handcrafted",
    "Pretrained ResNet18",
    "Standard SimCLR",
    "uniDINO",
    "CellPaint-SSL",
    "SI-SimCLR",
    CN_NAME,
]
METHOD_SHORT = {
    "Handcrafted": "Handcrafted",
    "Pretrained ResNet18": "ResNet18\n(ImgNet)",
    "Standard SimCLR": "Standard\nSimCLR",
    "uniDINO": "uniDINO",
    "CellPaint-SSL": "CellPaint\nSSL",
    "SI-SimCLR": "SI-SimCLR\n(ResNet18)",
    CN_NAME: "SI-SimCLR\n(ConvNeXt)",
}
BATCH_COLORS = {"E1": "#1f77b4", "E2": "#ff7f0e", "E3": "#2ca02c", "E4": "#d62728"}
METHOD_COLORS = {
    "Handcrafted": "#8c8c8c",
    "Pretrained ResNet18": "#5e81ac",
    "Standard SimCLR": "#a3be8c",
    "uniDINO": "#b48ead",
    "CellPaint-SSL": "#ebcb8b",
    "SI-SimCLR": "#d62728",
    CN_NAME: "#0ea5e9",
}


def save_fig(fig, name: str):
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{name}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG_DIR / name}.{{pdf,png}}", flush=True)


def run_convnext_well_disjoint_cv(ann: pd.DataFrame, X_raw: np.ndarray):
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
                well_avg_fold_auc = float(roc_auc_score(w_fold_df["y"], w_fold_df["p"])) if w_fold_df["y"].nunique() == 2 else np.nan
                fold_rows.append({
                    "method": CN_NAME, "task": task_name, "batch": batch,
                    "model_seed": 0, "fold": fold_id, "n_splits": n_splits,
                    "n_wells_pos": int(w_pos), "n_wells_neg": int(w_neg),
                    "crop_auc": crop_auc, "well_weighted_auc": well_weighted_auc,
                    "well_avg_fold_auc": well_avg_fold_auc,
                })
            valid = ~np.isnan(oof_probs)
            w_oof_df = pd.DataFrame({"well": wells[valid], "y": y_bin[valid], "p": oof_probs[valid]}).groupby("well").mean()
            oof_well_auc = float(roc_auc_score(w_oof_df["y"], w_oof_df["p"])) if w_oof_df["y"].nunique() == 2 else np.nan
            oof_rows.append({
                "method": CN_NAME, "task": task_name, "batch": batch,
                "model_seed": 0, "n_wells_total": len(w_oof_df),
                "oof_well_avg_auc": oof_well_auc,
            })
    return pd.DataFrame(fold_rows), pd.DataFrame(oof_rows)


def main():
    t0 = time.time()
    ann = load_annotations()
    X_raw = load_aligned_embedding(ann, CN_CSV, prefix="emb", min_var=0.0)
    X_scaled = StandardScaler().fit_transform(X_raw)
    print(f"Loaded ConvNeXt-Pico (tau=0.1): {X_raw.shape}", flush=True)

    # 1. Run conditional well ARI for ConvNeXt-Pico
    t_b = time.time()
    _, cr, lr, sk, f2c = _eval_well_ari_for_method(CN_NAME, X_scaled, ann, seeds=range(5), nn=15, md=0.1)
    print(f"Finished ConvNeXt conditional well ARI in {time.time()-t_b:.1f}s", flush=True)

    # Check within-plate E4 ARI for ConvNeXt-Pico
    e4_mask = (ann["experiment"] == "E4").values
    df_e4 = ann[e4_mask].reset_index(drop=True)
    X_e4 = X_scaled[e4_mask]
    def e4_ari(cols):
        scores = []
        for _, pos in df_e4.groupby(cols).groups.items():
            sub = df_e4.iloc[pos].reset_index(drop=True)
            if sub["well_uid"].nunique() < 2: continue
            wg = [idx.values for idx in sub.groupby("well_uid").groups.values()]
            mw = min(len(g) for g in wg)
            if mw < 20: continue
            rng = np.random.RandomState(0)
            ids = np.concatenate([rng.choice(g, size=mw, replace=False) for g in wg])
            Y = UMAP(n_neighbors=15, min_dist=0.1, random_state=0).fit_transform(X_e4[pos][ids])
            pred = KMeans(n_clusters=len(wg), n_init=10, random_state=0).fit_predict(Y)
            scores.append(adjusted_rand_score(sub["well_uid"].iloc[ids].values, pred))
        return float(np.mean(scores))
    e4_across = e4_ari(["cell_line", "mut_cond"])
    e4_within = e4_ari(["plate", "cell_line", "mut_cond"])
    print(f"ConvNeXt E4 replicate-well ARI: across plates={e4_across:.3f} -> within plate={e4_within:.3f}", flush=True)

    # Merge with existing 6 baselines
    cond_df = pd.concat([pd.read_csv(RES_DIR / "well_ari_level1.csv"), pd.DataFrame(cr)], ignore_index=True)
    line_df = pd.concat([pd.read_csv(RES_DIR / "well_ari_level2.csv"), pd.DataFrame(lr)], ignore_index=True)
    f2c_cn = pd.DataFrame(f2c)
    f2c_cn["orig_max_ari"] = np.nan; f2c_cn["orig_nn"] = np.nan; f2c_cn["orig_md"] = np.nan
    fig2c_df = pd.concat([pd.read_csv(RES_DIR / "cond_ari_fixed_vs_tuned_umap.csv"), f2c_cn], ignore_index=True)

    cond_df.to_csv(OUT_CN / "well_ari_level1_with_convnext.csv", index=False)
    line_df.to_csv(OUT_CN / "well_ari_level2_with_convnext.csv", index=False)
    fig2c_df.to_csv(OUT_CN / "cond_ari_fixed_vs_tuned_umap_with_convnext.csv", index=False)

    # 2. Run well-disjoint CV for ConvNeXt-Pico
    t_c = time.time()
    cn_folds, cn_oof = run_convnext_well_disjoint_cv(ann, X_raw)
    print(f"Finished ConvNeXt well-disjoint CV in {time.time()-t_c:.1f}s", flush=True)

    folds_df = pd.concat([pd.read_csv(RES_DIR / "splits_well_disjoint_folds.csv"), cn_folds], ignore_index=True)
    oof_df = pd.concat([pd.read_csv(RES_DIR / "splits_well_disjoint_oof_wells.csv"), cn_oof], ignore_index=True)
    folds_df.to_csv(OUT_CN / "splits_well_disjoint_folds_with_convnext.csv", index=False)
    oof_df.to_csv(OUT_CN / "splits_well_disjoint_oof_wells_with_convnext.csv", index=False)

    # Print summary tables
    print("\n=== ConvNeXt well ARI Level 1 (cond on mut_cond) ===")
    print(cond_df[cond_df["method"] == CN_NAME].groupby("batch")["ari_mean"].mean().round(3).to_dict(),
          "Mean:", round(cond_df[cond_df["method"] == CN_NAME]["ari_mean"].mean(), 3))
    print("=== ConvNeXt well ARI Level 2 (cond on cell_line x mut_cond) ===")
    print(line_df[line_df["method"] == CN_NAME].groupby("batch")["ari_mean"].mean().round(3).to_dict(),
          "Mean:", round(line_df[line_df["method"] == CN_NAME]["ari_mean"].mean(), 3))
    print("=== ConvNeXt Fixed-UMAP Fig 2C ===")
    print(f2c_cn.set_index("batch")["fixed_ari_mean"].round(3).to_dict(),
          "Mean:", round(f2c_cn["fixed_ari_mean"].mean(), 3))
    print("\n=== ConvNeXt well-disjoint CV Fold-Wise Summary ===")
    cn_tab = cn_folds.groupby(["task", "batch"]).agg(
        folds=("fold", "count"), w_pos=("n_wells_pos", "first"), w_neg=("n_wells_neg", "first"),
        ww_mean=("well_weighted_auc", "mean"), ww_sd=("well_weighted_auc", "std"),
    )
    cn_tab["oof_well"] = cn_oof.set_index(["task", "batch"])["oof_well_avg_auc"]
    print(cn_tab.round(3).to_string())
    print("Task means (WW):", cn_folds.groupby("task")["well_weighted_auc"].mean().round(3).to_dict())
    print("Overall mean (WW / OOF-well):", round(cn_folds["well_weighted_auc"].mean(), 3), "/", round(cn_oof["oof_well_avg_auc"].mean(), 3))

    # GENERATE ALL CONVNEXT REPRESENTATION-QUALITY FIGURES

    # Fig 1: RankMe for ConvNeXt-Pico (all 13 taus)
    pb = pd.read_csv(REPO_ROOT / "results" / "temperature_rankme" / "convnext_pico" / "temperature_rankme_per_batch.csv")
    agg = pd.read_csv(REPO_ROOT / "results" / "temperature_rankme" / "convnext_pico" / "temperature_rankme_aggregate.csv")
    fig, ax = plt.subplots(figsize=(7.6, 4.1))
    for b in ["E1", "E2", "E3", "E4"]:
        sub = pb[pb["batch"] == b].sort_values("tau")
        ax.plot(sub["tau"], sub["rankme_mean"], marker="o", ms=4.5, lw=1.6, alpha=0.8, color=BATCH_COLORS[b], label=b)
        ax.fill_between(sub["tau"], sub["rankme_mean"] - sub["rankme_std"], sub["rankme_mean"] + sub["rankme_std"],
                        color=BATCH_COLORS[b], alpha=0.10)
    ax.plot(agg["tau"], agg["mean_rankme"], color="black", marker="s", lw=2.4, ms=5.5, label="Mean (E1–E4)")
    ax.axvline(0.1, color="#0ea5e9", ls="--", lw=1.7, label="Selected τ* = 0.1 (= ResNet18 τ*)")
    ax.set_xscale("log")
    ax.set_xticks(agg["tau"])
    ax.set_xticklabels([f"{t:g}" for t in agg["tau"]], rotation=40, ha="right", fontsize=8.5)
    ax.set_xlabel("Contrastive temperature τ (log scale)", fontsize=10)
    ax.set_ylabel("Effective rank R(Z_τ) [RankMe]", fontsize=10)
    ax.grid(True, alpha=0.25)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, ncol=3, fontsize=8.5, loc="lower left")
    plt.tight_layout()
    save_fig(fig, "cn_fig1_rankme")

    # Fig 2: Conditional Well ARI (Level 1 & Level 2) with all 7 methods
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0), sharey=True)
    for ax, df_use, title in [
        (axes[0], cond_df, "Level 1: Well ARI | (batch, condition)\n(includes multiple cell lines per condition)"),
        (axes[1], line_df, "Level 2: Well ARI | (batch, cell line, condition)\n(pure replicate wells of same donor & condition)"),
    ]:
        piv = df_use.pivot_table(index="batch", columns="method", values="ari_mean", aggfunc="mean").loc[["E1", "E2", "E3", "E4"], METHOD_ORDER]
        x = np.arange(4)
        w = 0.115
        for i, m in enumerate(METHOD_ORDER):
            off = (i - (len(METHOD_ORDER) - 1) / 2) * w
            ax.bar(x + off, piv[m].values, width=w, color=METHOD_COLORS[m], edgecolor="black", lw=0.4,
                   label=m if ax is axes[0] else None)
        ax.set_xticks(x); ax.set_xticklabels(["E1", "E2", "E3", "E4"], fontsize=10)
        ax.set_title(title, fontsize=9.8)
        ax.set_ylim(0, max(0.66, piv.values.max() + 0.08))
        ax.grid(axis="y", alpha=0.25)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Conditional Well ARI (fixed UMAP, nn=15)", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=4, frameon=False, fontsize=8.3)
    plt.tight_layout()
    save_fig(fig, "cn_fig2_well_ari_by_batch")

    # Fig 3: 3-case study UMAPs using ConvNeXt-Pico embeddings (E1 same plate, E2 2 plates, E4 2 plates)
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.65))
    cases = [
        ("E1", "Case 1: E1 CTRL1 untreated", "2 wells, same plate", ["#1f77b4", "#ff7f0e"], ["o", "o"]),
        ("E2", "Case 2: E2 CTRL1 untreated", "2 wells P1 vs 2 wells P2", ["#d62728", "#ff7f0e", "#1f77b4", "#2ca02c"], ["^", "v", "o", "s"]),
        ("E4", "Case 3: E4 CTRL1 untreated", "1 well P1 vs 2 wells P2", ["#d62728", "#1f77b4", "#2ca02c"], ["^", "o", "s"]),
    ]
    case_aris = {}
    for ax, (b, t1, t2, pal, mk) in zip(axes, cases):
        m = ((ann["experiment"] == b) & (ann["cell_line"] == "CTRL1") & (ann["condition"] == "untreated")).values
        dfb = ann[m].reset_index(drop=True)
        Yb = UMAP(n_neighbors=15, min_dist=0.1, random_state=0).fit_transform(X_scaled[m])
        pred = KMeans(n_clusters=dfb["well_uid"].nunique(), n_init=10, random_state=0).fit_predict(Yb)
        ari_b = adjusted_rand_score(dfb["well_uid"], pred)
        case_aris[b] = ari_b
        for wi, (w, grp) in enumerate(dfb.groupby("well_uid")):
            idx = grp.index.values
            ax.scatter(Yb[idx, 0], Yb[idx, 1], s=14, alpha=0.75, marker=mk[wi % len(mk)],
                       label=w.replace(f"{b}_", ""), color=pal[wi % len(pal)])
        ax.set_title(f"{t1}\n({t2} · ARI={ari_b:.3f})", fontsize=9.2)
        ax.legend(frameon=False, fontsize=7.4, markerscale=1.15, ncol=2 if b == "E2" else 1)
        ax.set_xticks([]); ax.set_yticks([])
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    print("ConvNeXt case study ARIs:", {k: round(v, 3) for k, v in case_aris.items()}, flush=True)
    plt.tight_layout()
    save_fig(fig, "cn_fig3_case_study")

    # Fig 4: Fixed-UMAP Fig 2C (7 methods)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.85), gridspec_kw={"width_ratios": [1.2, 1.0]})
    agg2c = fig2c_df.groupby("method")[["fixed_ari_mean", "orig_max_ari"]].mean().loc[METHOD_ORDER]
    x = np.arange(len(METHOD_ORDER))
    w = 0.38
    axes[0].bar(x - w/2, agg2c["fixed_ari_mean"], width=w, color="#1f77b4", edgecolor="black", lw=0.5, label="Fixed UMAP (nn=15, md=0.1)")
    axes[0].bar(x + w/2, agg2c["orig_max_ari"].fillna(0), width=w, color="#aec7e8", edgecolor="black", lw=0.5, label="Original Max-ARI (paper baselines)")
    axes[0].set_xticks(x); axes[0].set_xticklabels([METHOD_SHORT[m] for m in METHOD_ORDER], fontsize=7.6)
    axes[0].set_ylabel("Mean Condition ARI (E1–E4)", fontsize=9.5)
    axes[0].set_title("Aggregate across batches", fontsize=10)
    axes[0].legend(frameon=False, fontsize=8.0)
    axes[0].grid(axis="y", alpha=0.25)

    piv2c = fig2c_df.pivot(index="batch", columns="method", values="fixed_ari_mean").loc[["E1", "E2", "E3", "E4"], METHOD_ORDER]
    xb = np.arange(4); wb = 0.115
    for i, m in enumerate(METHOD_ORDER):
        off = (i - (len(METHOD_ORDER) - 1) / 2) * wb
        axes[1].bar(xb + off, piv2c[m].values, width=wb, color=METHOD_COLORS[m], edgecolor="black", lw=0.4, label=m)
    axes[1].set_xticks(xb); axes[1].set_xticklabels(["E1 (K=6)", "E2 (K=4)", "E3 (K=4)", "E4 (K=6)"], fontsize=9)
    axes[1].set_ylabel("Fixed-UMAP Condition ARI", fontsize=9.5)
    axes[1].set_title("Per-batch (Fixed UMAP, nn=15)", fontsize=10)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(frameon=False, fontsize=7.0, ncol=2, loc="upper left")
    for ax in axes:
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    plt.tight_layout()
    save_fig(fig, "cn_fig4_fig2c_fixed_vs_max")

    # Fig 5a: Fold-wise boxplots (3 panels, 7 methods)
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
        ax.set_xticklabels([METHOD_SHORT[m].replace("\n", " ") for m in METHOD_ORDER], rotation=32, ha="right", fontsize=8.5)
        ax.grid(axis="y", alpha=0.3)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        if task_name != "TIC low":
            ax.legend_.remove()
        else:
            ax.legend(frameon=False, title="Batch", fontsize=8.5, loc="lower right")
    plt.tight_layout()
    save_fig(fig, "cn_fig5a_folds_boxplot")

    # Fig 5b: Per-batch heatmap + task summary bars (7 methods)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), gridspec_kw={"width_ratios": [1.35, 1.0]})
    cols = [("ALS", "E1"), ("ALS", "E2"), ("ALS", "E3"), ("ALS", "E4"),
            ("TIC high", "E1"), ("TIC high", "E2"), ("TIC high", "E3"), ("TIC high", "E4"),
            ("TIC low", "E1"), ("TIC low", "E4")]
    piv = folds_df.pivot_table(index="method", columns=["task", "batch"], values="well_weighted_auc", aggfunc="mean").loc[METHOD_ORDER, cols]
    col_labels = [f"{t.replace('TIC high', 'TIC-H').replace('TIC low', 'TIC-L')}\n{b}" for t, b in cols]
    sns.heatmap(piv, annot=True, fmt=".2f", cmap="RdYlBu_r", vmin=0.40, vmax=1.00, center=0.70,
                cbar_kws={"label": "Equal-well-weighted AUC"}, ax=axes[0], linewidths=0.5, annot_kws={"size": 7.8})
    axes[0].set_xticklabels(col_labels, fontsize=7.8, rotation=0)
    axes[0].set_yticklabels(METHOD_ORDER, fontsize=8.2, rotation=0)
    axes[0].set_xlabel(""); axes[0].set_ylabel("")
    axes[0].set_title("Per-batch unseen-well AUC (E2/E3 TIC-L unsupported)", fontsize=9.6)

    task_ww = folds_df.pivot_table(index="method", columns="task", values="well_weighted_auc", aggfunc="mean").loc[METHOD_ORDER, ["ALS", "TIC high", "TIC low"]]
    xt = np.arange(3); wt = 0.115
    for i, m in enumerate(METHOD_ORDER):
        off = (i - (len(METHOD_ORDER) - 1) / 2) * wt
        axes[1].bar(xt + off, task_ww.loc[m].values, width=wt, color=METHOD_COLORS[m], edgecolor="black", lw=0.4, label=m)
    axes[1].axhline(0.5, color="gray", ls="--", lw=1.0)
    axes[1].set_xticks(xt); axes[1].set_xticklabels(["ALS\n(VCP vs CTRL)", "TIC high\n(A1 high)", "TIC low\n(A1 low)"], fontsize=8.8)
    axes[1].set_ylim(0.35, 1.12)
    axes[1].set_ylabel("Mean Equal-Well-Weighted AUC", fontsize=9.5)
    axes[1].set_title("Mean across supported batches", fontsize=9.6)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].spines["top"].set_visible(False); axes[1].spines["right"].set_visible(False)
    axes[1].legend(frameon=False, fontsize=7.1, ncol=2, loc="upper right", bbox_to_anchor=(1.02, 1.02))
    plt.tight_layout()
    save_fig(fig, "cn_fig5b_well_disjoint_cv")

    # Fig 6: well ARI vs unseen-well AUC diagnostic (7 methods)
    joint = pd.DataFrame({
        "well_ari_cond": cond_df.groupby("method")["ari_mean"].mean(),
        "well_ari_line_e13": line_df[line_df["batch"].isin(["E1", "E2", "E3"])].groupby("method")["ari_mean"].mean(),
        "bio_ww": folds_df.groupby("method")["well_weighted_auc"].mean(),
        "bio_oof": oof_df.groupby("method")["oof_well_avg_auc"].mean(),
    }).loc[METHOD_ORDER]
    joint.to_csv(OUT_CN / "wellari_vs_auc_summary_with_convnext.csv")

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.1), sharey=True)
    for ax, xcol, xlabel, title in [
        (axes[0], "well_ari_cond", "Conditional Well ARI | (batch, condition)", "Condition-conditioned well ARI"),
        (axes[1], "well_ari_line_e13", "Replicate-Well ARI | (batch, cell line, cond) [E1–E3]", "Pure replicate-well ARI (E1–E3)"),
    ]:
        for m in METHOD_ORDER:
            x, y = float(joint.loc[m, xcol]), float(joint.loc[m, "bio_ww"])
            ax.scatter(x, y, s=115, color=METHOD_COLORS[m], edgecolor="black", lw=0.9, zorder=3)
            dx = -82 if (x > 0.25 or (ax is axes[1] and x > 0.024)) else 7
            dy = 10 if (m == "Standard SimCLR" and ax is axes[1]) else (-8 if (m == "uniDINO" and ax is axes[1]) else 4)
            ax.annotate(m, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.0,
                        fontweight="bold" if "SI-SimCLR" in m else "normal")
        ax.set_xlabel(xlabel, fontsize=9.5)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0.61, max(0.81, joint["bio_ww"].max() + 0.04))
        ax.grid(True, alpha=0.25)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Unseen-Well Biological AUC (mean)", fontsize=9.8)
    plt.tight_layout()
    save_fig(fig, "cn_fig6_wellari_vs_auc")

    print(f"\nConvNeXt-Pico representation quality complete in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
