#!/usr/bin/env python3
"""Representation-quality figures (report III-A to III-C) from saved CSVs (fits small UMAPs for the case plots).
Writes results/representation_quality/beamer_figs/ and splits_well_disjoint_auc.{pdf,png}."""
import os
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score
from sklearn.cluster import KMeans
from umap import UMAP

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

REPO_ROOT = Path(__file__).resolve().parents[2]
RES_DIR = REPO_ROOT / "results" / "representation_quality"
FIG_DIR = RES_DIR / "beamer_figs"
FIG_DIR.mkdir(parents=True, exist_ok=True)

METHOD_ORDER = [
    "Handcrafted",
    "Pretrained ResNet18",
    "Pretrained ResNet50",
    "Standard SimCLR",
    "uniDINO",
    "CellPaint-SSL",
    "SI-SimCLR",
]
METHOD_SHORT = {
    "Handcrafted": "Handcrafted",
    "Pretrained ResNet18": "ResNet18\n(ImgNet)",
    "Pretrained ResNet50": "ResNet50\n(ImgNet)",
    "Standard SimCLR": "Standard\nSimCLR",
    "uniDINO": "uniDINO",
    "CellPaint-SSL": "CellPaint\nSSL",
    "SI-SimCLR": "SI-SimCLR",
}
BATCH_COLORS = {"E1": "#1f77b4", "E2": "#ff7f0e", "E3": "#2ca02c", "E4": "#d62728"}
METHOD_COLORS = {
    "Handcrafted": "#8c8c8c",
    "Pretrained ResNet18": "#5e81ac",
    "Pretrained ResNet50": "#8e3a80",
    "Standard SimCLR": "#a3be8c",
    "uniDINO": "#b48ead",
    "CellPaint-SSL": "#ebcb8b",
    "SI-SimCLR": "#d62728",
}


def save_fig(fig, name: str):
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{name}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG_DIR / name}.{{pdf,png}}")


def fig1_rankme():
    pb = pd.read_csv(RES_DIR / "temperature_rankme_per_batch.csv")
    agg = pd.read_csv(RES_DIR / "temperature_rankme_aggregate.csv")
    fig, ax = plt.subplots(figsize=(7.6, 4.1))
    for b in ["E1", "E2", "E3", "E4"]:
        sub = pb[pb["batch"] == b].sort_values("tau")
        ax.plot(sub["tau"], sub["rankme_mean"], marker="o", ms=4.5, lw=1.6, alpha=0.8, color=BATCH_COLORS[b], label=b)
        ax.fill_between(sub["tau"], sub["rankme_mean"] - sub["rankme_std"], sub["rankme_mean"] + sub["rankme_std"],
                        color=BATCH_COLORS[b], alpha=0.10)
    ax.plot(agg["tau"], agg["mean_rankme"], color="black", marker="s", lw=2.4, ms=5.5, label="Mean (E1–E4)")
    ax.axvline(0.1, color="#d62728", ls="--", lw=1.6, label="Selected τ* = 0.1 (= lab τ)")
    ax.set_xscale("log")
    ax.set_xticks(agg["tau"])
    ax.set_xticklabels([f"{t:g}" for t in agg["tau"]], rotation=40, ha="right", fontsize=8.5)
    ax.set_xlabel("Contrastive temperature τ (log scale)", fontsize=10)
    ax.set_ylabel("Effective rank R(Z_τ) [RankMe]", fontsize=10)
    ax.grid(True, alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, ncol=3, fontsize=8.5, loc="lower left")
    plt.tight_layout()
    save_fig(fig, "fig1_rankme")


def fig2_well_ari_by_batch():
    cond_df = pd.read_csv(RES_DIR / "well_ari_level1.csv")
    line_df = pd.read_csv(RES_DIR / "well_ari_level2.csv")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
    for ax, df, title in [
        (axes[0], cond_df, "Level 1: Well ARI | (batch, condition)\n(includes multiple cell lines per condition)"),
        (axes[1], line_df, "Level 2: Well ARI | (batch, cell line, condition)\n(pure replicate wells of same donor & condition)"),
    ]:
        piv = df.pivot_table(index="batch", columns="method", values="ari_mean", aggfunc="mean").loc[["E1", "E2", "E3", "E4"], METHOD_ORDER]
        x = np.arange(4)
        w = 0.115
        for i, m in enumerate(METHOD_ORDER):
            offset = (i - (len(METHOD_ORDER) - 1) / 2) * w
            ax.bar(x + offset, piv[m].values, width=w, color=METHOD_COLORS[m], edgecolor="black", lw=0.4,
                   label=m if ax is axes[0] else None)
        ax.set_xticks(x)
        ax.set_xticklabels(["E1", "E2", "E3", "E4"], fontsize=10)
        ax.set_title(title, fontsize=9.8)
        ax.set_ylim(0, 0.65)
        ax.grid(axis="y", alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Conditional Well ARI (fixed UMAP, nn=15)", fontsize=10)
    axes[0].annotate("E1–E3: drops to\n0.01–0.04 in Level 2", xy=(0.3, 0.36), xytext=(0.45, 0.50),
                     arrowprops=dict(arrowstyle="->", color="#444", lw=1.0), fontsize=8.5, color="#333")
    axes[1].annotate("All encoders spike in E4\n(E4_P1 vs E4_P2 plate shift)", xy=(3.0, 0.57), xytext=(1.2, 0.52),
                     arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.1), fontsize=8.5, color="#b2182b")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=4, frameon=False, fontsize=8.4)
    plt.tight_layout()
    save_fig(fig, "fig2_well_ari_by_batch")


def fig3_case_study_e1_vs_e4_plate():
    """Three visual case studies: E1 same plate (mixed) vs E2 two plates (mixed!) vs E4 two plates (split!)."""
    ann = pd.read_csv(REPO_ROOT / "data" / "crop16_EF_2405.csv")
    ann["file_name"] = ann["img_code"].apply(lambda x: os.path.basename(str(x)).split(".")[0])
    ann["mut_cond"] = ann["mutation"].astype(str) + "_" + ann["condition"].astype(str)
    ann = ann[ann["mutation"] != "SOD1"]
    ann = ann[~((ann["experiment"] == "E1") & (ann["well"] == 52) & (ann["fov"] == 5))].reset_index(drop=True)
    ann["well_uid"] = ann["experiment"].astype(str) + "_" + ann["plate"].astype(str) + "_" + ann["well"].astype(str)

    si = pd.read_csv(REPO_ROOT / "embeddings" / "SI_SimCLR.csv").drop_duplicates("file_name").set_index("file_name").loc[ann["file_name"]].reset_index()
    X = StandardScaler().fit_transform(si[[c for c in si.columns if c.startswith("emb")]].values)

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.65))

    # Case 1: E1 CTRL1_untreated (2 replicate wells on E1_P1)
    m_e1 = ((ann["experiment"] == "E1") & (ann["cell_line"] == "CTRL1") & (ann["condition"] == "untreated")).values
    df_e1 = ann[m_e1].reset_index(drop=True)
    Y_e1 = UMAP(n_neighbors=15, min_dist=0.1, random_state=0).fit_transform(X[m_e1])
    pred_e1 = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(Y_e1)
    ari_e1 = adjusted_rand_score(df_e1["well_uid"], pred_e1)
    for w_i, (w, grp) in enumerate(df_e1.groupby("well_uid")):
        idx = grp.index.values
        axes[0].scatter(Y_e1[idx, 0], Y_e1[idx, 1], s=14, alpha=0.75, label=w.replace("E1_", ""), color=["#1f77b4", "#ff7f0e"][w_i])
    axes[0].set_title(f"Case 1: E1 CTRL1 untreated\n(2 wells, same plate · ARI={ari_e1:.3f})", fontsize=9.2)
    axes[0].legend(frameon=False, fontsize=7.6, markerscale=1.2)
    axes[0].set_xticks([]); axes[0].set_yticks([])

    # Case 2: E2 CTRL1_untreated (4 replicate wells: 2 on E2_P1 vs 2 on E2_P2)
    m_e2 = ((ann["experiment"] == "E2") & (ann["cell_line"] == "CTRL1") & (ann["condition"] == "untreated")).values
    df_e2 = ann[m_e2].reset_index(drop=True)
    Y_e2 = UMAP(n_neighbors=15, min_dist=0.1, random_state=0).fit_transform(X[m_e2])
    pred_e2 = KMeans(n_clusters=df_e2["well_uid"].nunique(), n_init=10, random_state=0).fit_predict(Y_e2)
    ari_e2 = adjusted_rand_score(df_e2["well_uid"], pred_e2)
    pal_e2 = ["#d62728", "#ff7f0e", "#1f77b4", "#2ca02c"]
    markers_e2 = ["^", "v", "o", "s"]
    for w_i, (w, grp) in enumerate(df_e2.groupby("well_uid")):
        idx = grp.index.values
        axes[1].scatter(Y_e2[idx, 0], Y_e2[idx, 1], s=14, alpha=0.72, marker=markers_e2[w_i % 4],
                        label=w.replace("E2_", ""), color=pal_e2[w_i % 4])
    axes[1].set_title(f"Case 2: E2 CTRL1 untreated\n(2 wells P1 vs 2 wells P2 · ARI={ari_e2:.3f})", fontsize=9.2)
    axes[1].legend(frameon=False, fontsize=7.4, markerscale=1.15, ncol=2)
    axes[1].set_xticks([]); axes[1].set_yticks([])

    # Case 3: E4 CTRL1_untreated (3 replicate wells: 1 on E4_P1, 2 on E4_P2)
    m_e4 = ((ann["experiment"] == "E4") & (ann["cell_line"] == "CTRL1") & (ann["condition"] == "untreated")).values
    df_e4 = ann[m_e4].reset_index(drop=True)
    Y_e4 = UMAP(n_neighbors=15, min_dist=0.1, random_state=0).fit_transform(X[m_e4])
    pred_e4 = KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(Y_e4)
    ari_e4 = adjusted_rand_score(df_e4["well_uid"], pred_e4)
    pal_e4 = ["#d62728", "#1f77b4", "#2ca02c"]
    markers_e4 = ["^", "o", "s"]
    for w_i, (w, grp) in enumerate(df_e4.groupby("well_uid")):
        idx = grp.index.values
        axes[2].scatter(Y_e4[idx, 0], Y_e4[idx, 1], s=16, alpha=0.75, marker=markers_e4[w_i],
                        label=w.replace("E4_", ""), color=pal_e4[w_i])
    axes[2].set_title(f"Case 3: E4 CTRL1 untreated\n(1 well P1 vs 2 wells P2 · ARI={ari_e4:.3f})", fontsize=9.2)
    axes[2].legend(frameon=False, fontsize=7.6, markerscale=1.2)
    axes[2].set_xticks([]); axes[2].set_yticks([])

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    save_fig(fig, "fig3_case_study_e1_vs_e4_plate")


def fig3b_e2_vs_e4_gfap_dapi():
    """Compare GFAP (green) and DAPI (blue) intensity entropy distributions across E2_P1/P2 vs E4_P1/P2."""
    ann = pd.read_csv(REPO_ROOT / "data" / "crop16_EF_2405.csv")
    ann["file_name"] = ann["img_code"].apply(lambda x: os.path.basename(str(x)).split(".")[0])
    ann = ann[ann["mutation"] != "SOD1"]
    ann = ann[~((ann["experiment"] == "E1") & (ann["well"] == 52) & (ann["fov"] == 5))].reset_index(drop=True)

    sub = ann[ann["experiment"].isin(["E2", "E4"])].copy()
    sub["plate_short"] = sub["plate"].str.replace("E2_", "", regex=False).str.replace("E4_", "", regex=False)

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9))

    # Left: GFAP (green channel)
    sns.violinplot(
        data=sub, x="experiment", y="G_entropy_intensity", hue="plate_short",
        order=["E2", "E4"], hue_order=["P1", "P2"], split=True, inner="quart",
        palette={"P1": "#a1d99b", "P2": "#238b45"}, ax=axes[0], linewidth=1.0,
    )
    axes[0].set_title("GFAP (Green · Cytoskeleton) Intensity Entropy", fontsize=10.2)
    axes[0].set_xlabel("")
    axes[0].set_ylabel("GFAP intensity entropy", fontsize=9.5)
    axes[0].legend(frameon=False, title="Plate", fontsize=8.5, title_fontsize=8.5, loc="lower right")
    # Annotate means
    e2_p1_g = sub[sub["plate"] == "E2_P1"]["G_entropy_intensity"].mean()
    e2_p2_g = sub[sub["plate"] == "E2_P2"]["G_entropy_intensity"].mean()
    e4_p1_g = sub[sub["plate"] == "E4_P1"]["G_entropy_intensity"].mean()
    e4_p2_g = sub[sub["plate"] == "E4_P2"]["G_entropy_intensity"].mean()
    axes[0].text(0, 8.05, f"Δ = {e2_p2_g - e2_p1_g:+.2f}\n(matched · ARI=0.044)", ha="center", fontsize=8.3, color="#2b5c2b")
    axes[0].text(1, 8.05, f"Δ = {e4_p2_g - e4_p1_g:+.2f}\n(shifted · ARI=0.571)", ha="center", fontsize=8.3, color="#b2182b", fontweight="bold")
    axes[0].set_ylim(3.2, 8.65)

    # Right: DAPI (blue channel)
    sns.violinplot(
        data=sub, x="experiment", y="B_entropy_intensity", hue="plate_short",
        order=["E2", "E4"], hue_order=["P1", "P2"], split=True, inner="quart",
        palette={"P1": "#9ecae1", "P2": "#2171b5"}, ax=axes[1], linewidth=1.0,
    )
    axes[1].set_title("DAPI (Blue · Nuclei) Intensity Entropy", fontsize=10.2)
    axes[1].set_xlabel("")
    axes[1].set_ylabel("DAPI intensity entropy", fontsize=9.5)
    axes[1].legend(frameon=False, title="Plate", fontsize=8.5, title_fontsize=8.5, loc="lower right")
    e2_p1_b = sub[sub["plate"] == "E2_P1"]["B_entropy_intensity"].mean()
    e2_p2_b = sub[sub["plate"] == "E2_P2"]["B_entropy_intensity"].mean()
    e4_p1_b = sub[sub["plate"] == "E4_P1"]["B_entropy_intensity"].mean()
    e4_p2_b = sub[sub["plate"] == "E4_P2"]["B_entropy_intensity"].mean()
    axes[1].text(0, 6.02, f"Δ = {e2_p2_b - e2_p1_b:+.2f}\n(matched)", ha="center", fontsize=8.3, color="#1f4e78")
    axes[1].text(1, 6.02, f"Δ = {e4_p2_b - e4_p1_b:+.2f}\n(opposite shift)", ha="center", fontsize=8.3, color="#b2182b", fontweight="bold")
    axes[1].set_ylim(2.4, 6.55)

    for ax in axes:
        ax.grid(axis="y", alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    save_fig(fig, "fig3b_e2_vs_e4_gfap_dapi")


def fig4_fig2c_fixed_vs_max():
    df = pd.read_csv(RES_DIR / "cond_ari_fixed_vs_tuned_umap.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left: aggregate comparison (only plot orig_max_ari where available)
    agg = df.groupby("method")[["fixed_ari_mean", "orig_max_ari"]].mean().loc[METHOD_ORDER]
    x = np.arange(len(METHOD_ORDER))
    w = 0.36
    valid_orig = ~agg["orig_max_ari"].isna().values
    x_fixed = np.array([xi - w/2 if valid_orig[i] else xi for i, xi in enumerate(x)])
    axes[0].bar(x_fixed, agg["fixed_ari_mean"], width=w, color="#1f77b4", edgecolor="black", lw=0.5, label="Fixed UMAP (nn=15, md=0.1)")
    axes[0].bar(x[valid_orig] + w/2, agg["orig_max_ari"].values[valid_orig], width=w, color="#aec7e8", edgecolor="black", lw=0.5, label="Original max ARI (lab, best of 14 UMAPs)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([METHOD_SHORT[m] for m in METHOD_ORDER], fontsize=7.6)
    axes[0].set_ylabel("Mean Condition ARI (E1–E4)", fontsize=9.5)
    axes[0].set_title("Aggregate across batches", fontsize=10)
    axes[0].legend(frameon=False, fontsize=8.0)
    axes[0].grid(axis="y", alpha=0.25)

    # Right: per-batch breakdown for Fixed UMAP
    piv = df.pivot(index="batch", columns="method", values="fixed_ari_mean").loc[["E1", "E2", "E3", "E4"], METHOD_ORDER]
    xb = np.arange(4)
    wb = 0.115
    for i, m in enumerate(METHOD_ORDER):
        off = (i - (len(METHOD_ORDER) - 1) / 2) * wb
        axes[1].bar(xb + off, piv[m].values, width=wb, color=METHOD_COLORS[m], edgecolor="black", lw=0.4, label=m)
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(["E1 (K=6)", "E2 (K=4)", "E3 (K=4)", "E4 (K=6)"], fontsize=9)
    axes[1].set_ylabel("Fixed-UMAP Condition ARI", fontsize=9.5)
    axes[1].set_title("Per-batch (Fixed UMAP, nn=15)", fontsize=10)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(frameon=False, fontsize=7.1, ncol=2, loc="upper left")

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    save_fig(fig, "fig4_fig2c_fixed_vs_max")


def fig5_well_disjoint_cv():
    folds = pd.read_csv(RES_DIR / "splits_well_disjoint_folds.csv")
    oof = pd.read_csv(RES_DIR / "splits_well_disjoint_oof_wells.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left: Case-by-case heatmap of equal-well-weighted AUC (method x task x batch)
    cols = [("ALS", "E1"), ("ALS", "E2"), ("ALS", "E3"), ("ALS", "E4"),
            ("TIC high", "E1"), ("TIC high", "E2"), ("TIC high", "E3"), ("TIC high", "E4"),
            ("TIC low", "E1"), ("TIC low", "E4")]
    piv = folds.pivot_table(index="method", columns=["task", "batch"], values="well_weighted_auc", aggfunc="mean").loc[METHOD_ORDER, cols]
    col_labels = [f"{t.replace('TIC high', 'TIC-H').replace('TIC low', 'TIC-L')}\n{b}" for t, b in cols]
    sns.heatmap(piv, annot=True, fmt=".2f", cmap="RdYlBu_r", vmin=0.40, vmax=1.00, center=0.70,
                cbar_kws={"label": "Equal-well-weighted AUC"}, ax=axes[0], linewidths=0.5, annot_kws={"size": 8})
    axes[0].set_xticklabels(col_labels, fontsize=8, rotation=0)
    axes[0].set_yticklabels(METHOD_ORDER, fontsize=8.5, rotation=0)
    axes[0].set_xlabel("")
    axes[0].set_ylabel("")
    axes[0].set_title("Per-batch unseen-well AUC (E2/E3 TIC-L unsupported)", fontsize=9.8)

    # Also regenerate splits_well_disjoint_auc.{pdf,png} (fold-wise boxplots embedded in slides)
    fig_bp, axes_bp = plt.subplots(1, 3, figsize=(16.5, 4.9), sharey=True)
    for ax, task_name in zip(axes_bp, ["ALS", "TIC high", "TIC low"]):
        sub = folds[folds["task"] == task_name]
        sns.boxplot(data=sub, x="method", y="well_weighted_auc", order=METHOD_ORDER, ax=ax, color="#e6eef8", showfliers=False)
        sns.stripplot(data=sub, x="method", y="well_weighted_auc", hue="batch", hue_order=["E1", "E2", "E3", "E4"],
                      palette=BATCH_COLORS, order=METHOD_ORDER, ax=ax, dodge=True, size=4.3, alpha=0.85)
        ax.axhline(0.5, color="gray", ls="--", lw=1.0, alpha=0.7)
        ax.set_title(f"{task_name} (Well-Disjoint CV)", fontsize=11)
        ax.set_xlabel("")
        ax.set_ylabel("Equal-Well-Weighted ROC-AUC" if task_name == "ALS" else "", fontsize=10)
        ax.set_ylim(0.35, 1.03)
        ax.set_xticklabels([METHOD_SHORT[m].replace("\n", " ") for m in METHOD_ORDER], rotation=30, ha="right", fontsize=8.6)
        ax.grid(axis="y", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if ax.get_legend() is not None:
            ax.get_legend().remove()
    h_bp, l_bp = axes_bp[0].get_legend_handles_labels()
    fig_bp.legend(h_bp, [f"Batch {b}" for b in l_bp], loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=4, frameon=False, fontsize=10)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    for ext in ("pdf", "png"):
        fig_bp.savefig(RES_DIR / f"splits_well_disjoint_auc.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig_bp)
    print(f"Saved {RES_DIR / 'splits_well_disjoint_auc'}.{{pdf,png}}")

    # Right: Task summary bars
    task_ww = folds.pivot_table(index="method", columns="task", values="well_weighted_auc", aggfunc="mean").loc[METHOD_ORDER, ["ALS", "TIC high", "TIC low"]]
    xt = np.arange(3)
    wt = 0.115
    for i, m in enumerate(METHOD_ORDER):
        off = (i - (len(METHOD_ORDER) - 1) / 2) * wt
        axes[1].bar(xt + off, task_ww.loc[m].values, width=wt, color=METHOD_COLORS[m], edgecolor="black", lw=0.4, label=m)
    axes[1].axhline(0.5, color="gray", ls="--", lw=1.0)
    axes[1].set_xticks(xt)
    axes[1].set_xticklabels(["ALS\n(VCP vs CTRL)", "TIC high\n(A1 high)", "TIC low\n(A1 low)"], fontsize=8.8)
    axes[1].set_ylim(0.35, 1.12)
    axes[1].set_ylabel("Mean Equal-Well-Weighted AUC", fontsize=9.5)
    axes[1].set_title("Mean across supported batches", fontsize=9.8)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    axes[1].legend(frameon=False, fontsize=7.1, ncol=2, loc="upper right", bbox_to_anchor=(1.02, 1.02))

    plt.tight_layout()
    save_fig(fig, "fig5_well_disjoint_cv")


def fig6_wellari_vs_auc():
    joint = pd.read_csv(RES_DIR / "wellari_vs_auc_summary.csv", index_col=0).loc[METHOD_ORDER]
    line_df = pd.read_csv(RES_DIR / "well_ari_level2.csv")
    e13_line = line_df[line_df["batch"].isin(["E1", "E2", "E3"])].groupby("method")["ari_mean"].mean().loc[METHOD_ORDER]

    offsets_left = {
        "Handcrafted": (8, 5),
        "Pretrained ResNet18": (8, -2),
        "Pretrained ResNet50": (8, 5),
        "Standard SimCLR": (8, -5),
        "uniDINO": (8, -4),
        "CellPaint-SSL": (8, 5),
        "SI-SimCLR": (-68, 4),
    }
    offsets_right = {
        "Handcrafted": (8, 4),
        "Pretrained ResNet18": (8, -2),
        "Pretrained ResNet50": (8, 6),
        "Standard SimCLR": (-8, 12),
        "uniDINO": (8, -6),
        "CellPaint-SSL": (10, -2),
        "SI-SimCLR": (-68, 4),
    }

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), sharey=True)
    for ax, xvals, offsets, xlabel, title in [
        (axes[0], joint["well_ari_cond"], offsets_left, "Conditional Well ARI | (batch, condition)", "Condition-conditioned well ARI"),
        (axes[1], e13_line, offsets_right, "Replicate-Well ARI | (batch, cell line, cond) [E1–E3]", "Pure replicate-well ARI (E1–E3)"),
    ]:
        for m in METHOD_ORDER:
            x, y = float(xvals[m]), float(joint.loc[m, "bio_well_weighted_auc"])
            ax.scatter(x, y, s=115, color=METHOD_COLORS[m], edgecolor="black", lw=0.9, zorder=3)
            dx, dy = offsets[m]
            ax.annotate(m, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.5,
                        fontweight="bold" if m == "SI-SimCLR" else "normal")
        ax.set_xlabel(xlabel, fontsize=9.5)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0.61, 0.79)
        ax.grid(True, alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_xlim(0.01, 0.40)
    axes[1].set_xlim(0.002, 0.035)
    axes[0].set_ylabel("Unseen-Well Biological AUC (mean)", fontsize=9.8)
    plt.tight_layout()
    save_fig(fig, "fig6_wellari_vs_auc")


if __name__ == "__main__":
    fig1_rankme()
    fig2_well_ari_by_batch()
    fig3_case_study_e1_vs_e4_plate()
    fig3b_e2_vs_e4_gfap_dapi()
    fig4_fig2c_fixed_vs_max()
    fig5_well_disjoint_cv()
    fig6_wellari_vs_auc()
    print("All 7 Beamer figures generated successfully.")
