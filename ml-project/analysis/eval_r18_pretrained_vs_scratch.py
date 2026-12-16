#!/usr/bin/env python3
"""ResNet-18 SI-SimCLR from scratch vs ImageNet-finetuned (12 runs): RankMe, kNN batch mixing, disjoint CV.
Writes CSVs + r18_scratch_vs_in1k_comparison.{pdf,png} to results/r18_pretrained_vs_scratch/."""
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
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from run_repquali import load_annotations, load_aligned_embedding, TASKS
from run_patient_disjoint_cv import PATIENT_MAP, eval_splits_for_method, fit_and_score

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

OUT_DIR = REPO_ROOT / "results" / "r18_pretrained_vs_scratch"
OUT_DIR.mkdir(parents=True, exist_ok=True)
EMB_DIR = REPO_ROOT / "embeddings"

MODELS = [
    ("R18 Scratch",       "s0", "SI_SimCLR_si_r18_scratch_ep200.csv"),
    ("R18 Scratch",       "s1", "SI_SimCLR_si_r18_scratch_s1_ep200.csv"),
    ("R18 Scratch",       "s2", "SI_SimCLR_si_r18_scratch_s2_ep200.csv"),
    ("R18 Scratch",       "s3", "SI_SimCLR_si_r18_scratch_s3_ep200.csv"),
    ("R18 Scratch",       "s4", "SI_SimCLR_si_r18_scratch_s4_ep200.csv"),
    ("R18 IN1K Finetune", "s0", "SI_SimCLR_si_r18_tv_in1k_ep200.csv"),
    ("R18 IN1K Finetune", "s1", "SI_SimCLR_si_r18_tv_in1k_s1_ep200.csv"),
    ("R18 IN1K Finetune", "s2", "SI_SimCLR_si_r18_tv_in1k_s2_ep200.csv"),
    ("R18 IN1K Finetune", "s3", "SI_SimCLR_si_r18_tv_in1k_s3_ep200.csv"),
    ("R18 IN1K Finetune", "s4", "SI_SimCLR_si_r18_tv_in1k_s4_ep200.csv"),
    ("R18 IN1K LP-FT10",  "s0", "SI_SimCLR_si_r18_tv_in1k_lpft10_ep200.csv"),
    ("R18 IN1K LR=1e-4",  "s0", "SI_SimCLR_si_r18_tv_in1k_lr1e-4_ep200.csv"),
]


def eval_well_disjoint(method_name: str, X_raw: np.ndarray, ann: pd.DataFrame):
    rows = []
    for task_name, info in TASKS.items():
        t_df = info["filter"](ann)
        for batch in sorted(ann["experiment"].unique()):
            sub = t_df[t_df["experiment"] == batch]
            if sub.empty:
                continue
            pos_idx = sub.index.values
            sub_r = sub.reset_index(drop=True)
            X_b = X_raw[pos_idx]
            y_str = sub_r[info["label_col"]].values
            y_bin = (y_str == info["pos_label"]).astype(int)
            wells = sub_r["well_uid"].values
            lines = sub_r["cell_line"].values
            w_pos = sub_r.loc[y_bin == 1, "well_uid"].nunique()
            w_neg = sub_r.loc[y_bin == 0, "well_uid"].nunique()
            if min(w_pos, w_neg) < 2:
                continue
            n_splits = min(int(w_pos), int(w_neg), 5)
            sgkf = StratifiedGroupKFold(n_splits=n_splits)
            for fold_id, (tr, te) in enumerate(sgkf.split(X_b, y_bin, groups=wells)):
                if len(np.unique(y_bin[tr])) < 2 or len(np.unique(y_bin[te])) < 2:
                    continue
                c_auc, ww_auc, lw_auc, wa_auc, _ = fit_and_score(
                    X_b[tr], y_str[tr], X_b[te], y_bin[te], wells[te], lines[te], info["pos_label"]
                )
                rows.append({
                    "regime": "well_disjoint", "method": method_name, "task": task_name, "batch": batch,
                    "split_id": fold_id, "crop_auc": c_auc, "well_weighted_auc": ww_auc,
                    "line_weighted_auc": lw_auc, "well_avg_auc": wa_auc,
                })
    return rows


def compute_knn_batch_mixing(X_raw: np.ndarray, batches: np.ndarray, k: int = 30) -> float:
    X_s = StandardScaler().fit_transform(X_raw)
    # Cosine similarity via L2-normalized standardized features
    norms = np.linalg.norm(X_s, axis=1, keepdims=True)
    X_n = np.divide(X_s, norms, out=np.zeros_like(X_s), where=norms > 1e-12)
    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean", n_jobs=4).fit(X_n)
    _, idx = nn.kneighbors(X_n)
    nbr_batches = batches[idx[:, 1:]]
    return float((nbr_batches == batches[:, None]).mean())


def main():
    t0 = time.time()
    ann = load_annotations()
    ann["patient_id"] = ann["cell_line"].map(PATIENT_MAP)
    batches = ann["experiment"].values

    per_run_rows = []
    all_split_rows = []

    for family, seed_tag, fname in MODELS:
        t_m = time.time()
        run_id = f"{family} [{seed_tag}]"
        X_raw = load_aligned_embedding(ann, EMB_DIR / fname, prefix="emb", min_var=0.0)

        # 1. RankMe (raw embeddings, 5 sampling seeds per batch)
        rm_batches = []
        for b in ["E1", "E2", "E3", "E4"]:
            sub_b = ann[ann["experiment"] == b]
            rm_vals = []
            for s in range(5):
                rng = np.random.RandomState(s)
                wells = sorted(sub_b["well_uid"].unique())
                per_w = max(1, 1000 // len(wells))
                picked = []
                for w in wells:
                    w_idx = sub_b[sub_b["well_uid"] == w].index.values
                    picked.append(rng.choice(w_idx, size=min(per_w, len(w_idx)), replace=False))
                Z = X_raw[np.concatenate(picked)]
                sv = np.linalg.svd(Z, compute_uv=False)
                p = sv / (sv.sum() + 1e-12)
                p = p[p > 0]
                rm_vals.append(float(np.exp(-(p * np.log(p)).sum())))
            rm_batches.append(float(np.mean(rm_vals)))
        rankme_mean = float(np.mean(rm_batches))

        # 2. kNN same-batch fraction
        same_batch_30nn = compute_knn_batch_mixing(X_raw, batches, k=30)

        # 3. Well-disjoint, Cell-line-disjoint, Patient-disjoint CV
        w_rows = eval_well_disjoint(run_id, X_raw, ann)
        lp_rows = eval_splits_for_method(run_id, X_raw, ann)
        for r in w_rows + lp_rows:
            r["family"] = family
            r["seed"] = seed_tag
        all_split_rows.extend(w_rows + lp_rows)

        df_r = pd.DataFrame(w_rows + lp_rows)

        def _m(reg, task, blist):
            s = df_r[(df_r["regime"] == reg) & (df_r["task"] == task) & (df_r["batch"].isin(blist))]
            return float(s.groupby("batch")["well_weighted_auc"].mean().mean()) if not s.empty else np.nan

        row = {
            "family": family, "seed": seed_tag, "file": fname,
            "rankme_mean": rankme_mean,
            "same_batch_30nn": same_batch_30nn,
            "als_well_all": _m("well_disjoint", "ALS", ["E1", "E2", "E3", "E4"]),
            "als_well_e14": _m("well_disjoint", "ALS", ["E1", "E4"]),
            "als_clone_e1": _m("cell_line_disjoint", "ALS", ["E1"]),
            "als_clone_e3": _m("cell_line_disjoint", "ALS", ["E3"]),
            "als_clone_e4": _m("cell_line_disjoint", "ALS", ["E4"]),
            "als_pat_e1":   _m("patient_disjoint", "ALS", ["E1"]),
            "als_pat_e4":   _m("patient_disjoint", "ALS", ["E4"]),
            "als_pat_e14":  _m("patient_disjoint", "ALS", ["E1", "E4"]),
            "tich_well_all": _m("well_disjoint", "TIC high", ["E1", "E2", "E3", "E4"]),
            "tich_donor_e134": _m("patient_disjoint", "TIC high", ["E1", "E3", "E4"]),
            "tich_donor_e3": _m("patient_disjoint", "TIC high", ["E3"]),
            "ticl_donor_e14": _m("patient_disjoint", "TIC low", ["E1", "E4"]),
        }
        per_run_rows.append(row)
        print(
            f"[{run_id:24s}] {time.time()-t_m:4.1f}s | RankMe={rankme_mean:6.1f} | 30NN-batch={same_batch_30nn:.3f} | "
            f"ALS Pat E1={row['als_pat_e1']:.3f} E4={row['als_pat_e4']:.3f} (E1+E4={row['als_pat_e14']:.3f}) | "
            f"TIC-H Donor={row['tich_donor_e134']:.3f}",
            flush=True,
        )

    runs_df = pd.DataFrame(per_run_rows)
    splits_df = pd.DataFrame(all_split_rows)
    runs_df.to_csv(OUT_DIR / "r18_12runs_summary.csv", index=False)
    splits_df.to_csv(OUT_DIR / "r18_12runs_all_splits.csv", index=False)

    # Family-level mean +/- SD table
    metric_cols = [
        "rankme_mean", "same_batch_30nn", "als_well_all",
        "als_pat_e1", "als_clone_e3", "als_pat_e4", "als_pat_e14",
        "tich_well_all", "tich_donor_e134", "ticl_donor_e14",
    ]
    fam_order = ["R18 Scratch", "R18 IN1K Finetune", "R18 IN1K LP-FT10", "R18 IN1K LR=1e-4"]
    agg_rows = []
    for fam in fam_order:
        sub = runs_df[runs_df["family"] == fam]
        rec = {"family": fam, "n_seeds": len(sub)}
        for c in metric_cols:
            rec[f"{c}_mean"] = float(sub[c].mean())
            rec[f"{c}_sd"] = float(sub[c].std(ddof=1)) if len(sub) > 1 else np.nan
        agg_rows.append(rec)
    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(OUT_DIR / "r18_family_mean_sd.csv", index=False)

    print("\n================ 5-SEED SUMMARY (MEAN +/- SD) ================")
    for _, r in agg_df.iterrows():
        n = int(r["n_seeds"])
        def fmt(col):
            m, sd = r[f"{col}_mean"], r[f"{col}_sd"]
            return f"{m:.3f} +/- {sd:.3f}" if n > 1 else f"{m:.3f} (1 run)"
        print(
            f"{r['family']:18s} (n={n}) | RankMe={r['rankme_mean_mean']:5.1f} | Batch30NN={fmt('same_batch_30nn')} | "
            f"ALS Well={fmt('als_well_all')} | ALS Pat E1={fmt('als_pat_e1')} | ALS Clone E3={fmt('als_clone_e3')} | "
            f"ALS Pat E4={fmt('als_pat_e4')} | ALS Pat E1+E4={fmt('als_pat_e14')} | TIC-H Donor={fmt('tich_donor_e134')}"
        )

    # Plot comparison figure (mean +/- SD with individual seed dots)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1))
    fam_colors = {
        "R18 Scratch": "#d62728",
        "R18 IN1K Finetune": "#1f77b4",
        "R18 IN1K LP-FT10": "#2ca02c",
        "R18 IN1K LR=1e-4": "#9467bd",
    }
    panels = [
        ("ALS Generalization (Well vs. Patient)", ["als_well_all", "als_pat_e1", "als_pat_e4", "als_pat_e14"],
         ["Well\n(E1-E4)", "Patient\nE1", "Patient\nE4", "Patient\n(E1+E4)"]),
        ("TIC Generalization (Well vs. Donor)", ["tich_well_all", "tich_donor_e134", "tich_donor_e3", "ticl_donor_e14"],
         ["TIC-H\nWell", "TIC-H\nDonor", "TIC-H\nE3 Donor", "TIC-L\nDonor"]),
        ("Representation Diagnostics", ["same_batch_30nn"], ["30-NN Same-Batch\n(lower = better)"]),
    ]

    for ax, (title, cols, xlabels) in zip(axes[:2], panels[:2]):
        x = np.arange(len(cols))
        w = 0.19
        for i, fam in enumerate(fam_order):
            sub = runs_df[runs_df["family"] == fam]
            means = [sub[c].mean() for c in cols]
            sds = [sub[c].std(ddof=1) if len(sub) > 1 else 0.0 for c in cols]
            off = (i - 1.5) * w
            ax.bar(x + off, means, width=w, yerr=sds, capsize=2.5, color=fam_colors[fam],
                   edgecolor="black", lw=0.45, alpha=0.88, label=fam if ax is axes[0] else None)
            for xi, c in enumerate(cols):
                ax.scatter(np.full(len(sub), xi + off), sub[c].values, color="black", s=12, zorder=5, alpha=0.7)
        ax.axhline(0.5, color="gray", ls="--", lw=0.9)
        ax.set_xticks(x); ax.set_xticklabels(xlabels, fontsize=8.5)
        ax.set_ylim(0.35, 1.05)
        ax.set_ylabel("Equal-Well-Weighted ROC-AUC" if ax is axes[0] else "")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # Panel 3: RankMe vs Same-Batch 30NN scatter (shows all 12 seeds clearly)
    ax3 = axes[2]
    for fam in fam_order:
        sub = runs_df[runs_df["family"] == fam]
        ax3.scatter(sub["same_batch_30nn"], sub["rankme_mean"], s=70, color=fam_colors[fam],
                    edgecolor="black", lw=0.7, label=fam, alpha=0.9)
    ax3.set_xlabel("30-NN Same-Batch Fraction (lower = less batch effect)", fontsize=8.8)
    ax3.set_ylabel("RankMe Effective Rank (mean E1-E4)", fontsize=8.8)
    ax3.set_title("RankMe vs. Batch Mixing (12 Runs)", fontsize=10, fontweight="bold")
    ax3.grid(True, alpha=0.25)
    ax3.spines["top"].set_visible(False); ax3.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=4, frameon=False, fontsize=9.0)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"r18_scratch_vs_in1k_comparison.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved plots & CSVs to {OUT_DIR} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
