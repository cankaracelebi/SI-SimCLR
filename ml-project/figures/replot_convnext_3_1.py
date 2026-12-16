#!/usr/bin/env python3
"""Representation-quality ConvNeXt comparison figures (report III-B, III-C; 8 methods) from saved CSVs.
Writes results/representation_quality/beamer_figs_convnext/."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

REPO_ROOT = Path(__file__).resolve().parents[2]
RES_DIR = REPO_ROOT / "results" / "representation_quality"
OUT_CN = RES_DIR / "convnext_pico"
FIG_DIR = RES_DIR / "beamer_figs_convnext"
FIG_DIR.mkdir(parents=True, exist_ok=True)

CN_NAME = "SI-SimCLR (ConvNeXt)"
METHOD_ORDER = [
    "Handcrafted",
    "Pretrained ResNet18",
    "Pretrained ResNet50",
    "Standard SimCLR",
    "uniDINO",
    "CellPaint-SSL",
    "SI-SimCLR",
    CN_NAME,
]
METHOD_SHORT = {
    "Handcrafted": "Handcrafted",
    "Pretrained ResNet18": "ResNet18\n(ImgNet)",
    "Pretrained ResNet50": "ResNet50\n(ImgNet)",
    "Standard SimCLR": "Standard\nSimCLR",
    "uniDINO": "uniDINO",
    "CellPaint-SSL": "CellPaint\nSSL",
    "SI-SimCLR": "SI-SimCLR\n(ResNet18)",
    CN_NAME: "SI-SimCLR\n(ConvNeXt)",
}
METHOD_DISPLAY = {
    "Handcrafted": "Handcrafted",
    "Pretrained ResNet18": "Pretrained ResNet18",
    "Pretrained ResNet50": "Pretrained ResNet50",
    "Standard SimCLR": "Standard SimCLR",
    "uniDINO": "uniDINO",
    "CellPaint-SSL": "CellPaint-SSL",
    "SI-SimCLR": "SI-SimCLR (ResNet18)",
    CN_NAME: "SI-SimCLR (ConvNeXt)",
}
METHOD_COLORS = {
    "Handcrafted": "#8c8c8c",
    "Pretrained ResNet18": "#5e81ac",
    "Pretrained ResNet50": "#8e3a80",
    "Standard SimCLR": "#a3be8c",
    "uniDINO": "#b48ead",
    "CellPaint-SSL": "#ebcb8b",
    "SI-SimCLR": "#d62728",
    CN_NAME: "#0ea5e9",
}
BATCH_PAL = {"E1": "#1f77b4", "E2": "#ff7f0e", "E3": "#2ca02c", "E4": "#d62728"}


def save_fig(fig, name: str):
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{name}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG_DIR / name}.{{pdf,png}}")


def main():
    cond_df = pd.read_csv(OUT_CN / "well_ari_level1_with_convnext.csv")
    line_df = pd.read_csv(OUT_CN / "well_ari_level2_with_convnext.csv")
    fig2c_df = pd.read_csv(OUT_CN / "cond_ari_fixed_vs_tuned_umap_with_convnext.csv")
    folds_df = pd.read_csv(OUT_CN / "splits_well_disjoint_folds_with_convnext.csv")
    joint = pd.read_csv(OUT_CN / "wellari_vs_auc_summary_with_convnext.csv", index_col=0).loc[METHOD_ORDER]

    # 1. cn_fig2_well_ari_by_batch (8 methods)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.05), sharey=True)
    for ax, df_use, title in [
        (axes[0], cond_df, "Level 1: Well ARI | (batch, condition)\n(includes multiple cell lines per condition)"),
        (axes[1], line_df, "Level 2: Well ARI | (batch, cell line, condition)\n(pure replicate wells of same donor & condition)"),
    ]:
        piv = df_use.pivot_table(index="batch", columns="method", values="ari_mean", aggfunc="mean").loc[["E1", "E2", "E3", "E4"], METHOD_ORDER]
        x = np.arange(4)
        w = 0.10
        for i, m in enumerate(METHOD_ORDER):
            off = (i - (len(METHOD_ORDER) - 1) / 2) * w
            ax.bar(x + off, piv[m].values, width=w, color=METHOD_COLORS[m], edgecolor="black", lw=0.4,
                   label=METHOD_DISPLAY[m] if ax is axes[0] else None)
        ax.set_xticks(x)
        ax.set_xticklabels(["E1", "E2", "E3", "E4"], fontsize=10)
        ax.set_title(title, fontsize=9.8)
        ax.set_ylim(0, max(0.66, piv.values.max() + 0.08))
        ax.grid(axis="y", alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Conditional Well ARI (fixed UMAP, nn=15)", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=4, frameon=False, fontsize=8.1)
    plt.tight_layout()
    save_fig(fig, "cn_fig2_well_ari_by_batch")

    # 2. cn_fig4_fig2c_fixed_vs_max (8 methods)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0), gridspec_kw={"width_ratios": [1.22, 1.0]})
    agg2c = fig2c_df.groupby("method")[["fixed_ari_mean", "orig_max_ari"]].mean().loc[METHOD_ORDER]
    x = np.arange(len(METHOD_ORDER))
    w = 0.36
    valid_orig = ~agg2c["orig_max_ari"].isna().values
    x_fixed = np.array([xi - w / 2 if valid_orig[i] else xi for i, xi in enumerate(x)])
    axes[0].bar(x_fixed, agg2c["fixed_ari_mean"], width=w, color="#1f77b4", edgecolor="black", lw=0.5,
                label="Fixed UMAP (nn=15, md=0.1)")
    axes[0].bar(x[valid_orig] + w / 2, agg2c["orig_max_ari"].values[valid_orig], width=w, color="#aec7e8",
                edgecolor="black", lw=0.5, label="Original Max-ARI (paper baselines)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([METHOD_SHORT[m] for m in METHOD_ORDER], fontsize=7.2)
    axes[0].set_ylabel("Mean Condition ARI (E1–E4)", fontsize=9.5)
    axes[0].set_title("Aggregate across batches", fontsize=10)
    axes[0].set_ylim(0, 0.35)
    axes[0].legend(frameon=False, fontsize=7.9, loc="upper left")
    axes[0].grid(axis="y", alpha=0.25)

    piv2c = fig2c_df.pivot(index="batch", columns="method", values="fixed_ari_mean").loc[["E1", "E2", "E3", "E4"], METHOD_ORDER]
    xb = np.arange(4)
    wb = 0.10
    for i, m in enumerate(METHOD_ORDER):
        off = (i - (len(METHOD_ORDER) - 1) / 2) * wb
        axes[1].bar(xb + off, piv2c[m].values, width=wb, color=METHOD_COLORS[m], edgecolor="black", lw=0.4,
                    label=METHOD_DISPLAY[m])
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(["E1 (K=6)", "E2 (K=4)", "E3 (K=4)", "E4 (K=6)"], fontsize=9)
    axes[1].set_ylabel("Fixed-UMAP Condition ARI", fontsize=9.5)
    axes[1].set_title("Per-batch (Fixed UMAP, nn=15)", fontsize=10)
    axes[1].set_ylim(0, 0.72)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(frameon=False, fontsize=6.8, ncol=2, loc="upper left")
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    plt.tight_layout()
    save_fig(fig, "cn_fig4_fig2c_fixed_vs_max")

    # 3. cn_fig5a_folds_boxplot (8 methods)
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.95), sharey=True)
    for ax, task_name in zip(axes, ["ALS", "TIC high", "TIC low"]):
        sub = folds_df[folds_df["task"] == task_name]
        sns.boxplot(data=sub, x="method", y="well_weighted_auc", order=METHOD_ORDER, ax=ax,
                    color="#e6eef8", showfliers=False)
        sns.stripplot(data=sub, x="method", y="well_weighted_auc", hue="batch",
                      hue_order=["E1", "E2", "E3", "E4"], palette=BATCH_PAL,
                      order=METHOD_ORDER, ax=ax, dodge=True, size=4.2, alpha=0.85)
        ax.axhline(0.5, color="gray", ls="--", lw=1.0, alpha=0.7)
        ax.set_title(f"{task_name} (Well-Disjoint CV)", fontsize=11)
        ax.set_xlabel("")
        ax.set_ylabel("Equal-Well-Weighted ROC-AUC" if task_name == "ALS" else "", fontsize=10)
        ax.set_ylim(0.35, 1.03)
        ax.set_xticklabels([METHOD_SHORT[m].replace("\n", " ") for m in METHOD_ORDER], rotation=32, ha="right", fontsize=8.4)
        ax.grid(axis="y", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if ax.get_legend() is not None:
            ax.get_legend().remove()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, [f"Batch {b}" for b in labels], loc="upper center", bbox_to_anchor=(0.5, 1.02),
               ncol=4, frameon=False, fontsize=10)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    save_fig(fig, "cn_fig5a_folds_boxplot")

    # 4. cn_fig5b_well_disjoint_cv (8 methods)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.35), gridspec_kw={"width_ratios": [1.35, 1.0]})
    cols = [("ALS", "E1"), ("ALS", "E2"), ("ALS", "E3"), ("ALS", "E4"),
            ("TIC high", "E1"), ("TIC high", "E2"), ("TIC high", "E3"), ("TIC high", "E4"),
            ("TIC low", "E1"), ("TIC low", "E4")]
    piv = folds_df.pivot_table(index="method", columns=["task", "batch"], values="well_weighted_auc", aggfunc="mean").loc[METHOD_ORDER, cols]
    col_labels = [f"{t.replace('TIC high', 'TIC-H').replace('TIC low', 'TIC-L')}\n{b}" for t, b in cols]
    sns.heatmap(piv, annot=True, fmt=".2f", cmap="RdYlBu_r", vmin=0.40, vmax=1.00, center=0.70,
                cbar_kws={"label": "Equal-well-weighted AUC"}, ax=axes[0], linewidths=0.5, annot_kws={"size": 7.6})
    axes[0].set_xticklabels(col_labels, fontsize=7.6, rotation=0)
    axes[0].set_yticklabels([METHOD_DISPLAY[m] for m in METHOD_ORDER], fontsize=8.0, rotation=0)
    axes[0].set_xlabel("")
    axes[0].set_ylabel("")
    axes[0].set_title("Per-batch unseen-well AUC (E2/E3 TIC-L unsupported)", fontsize=9.6)

    task_ww = folds_df.pivot_table(index="method", columns="task", values="well_weighted_auc", aggfunc="mean").loc[METHOD_ORDER, ["ALS", "TIC high", "TIC low"]]
    xt = np.arange(3)
    wt = 0.10
    for i, m in enumerate(METHOD_ORDER):
        off = (i - (len(METHOD_ORDER) - 1) / 2) * wt
        axes[1].bar(xt + off, task_ww.loc[m].values, width=wt, color=METHOD_COLORS[m], edgecolor="black", lw=0.4, label=METHOD_DISPLAY[m])
    axes[1].axhline(0.5, color="gray", ls="--", lw=1.0)
    axes[1].set_xticks(xt)
    axes[1].set_xticklabels(["ALS\n(VCP vs CTRL)", "TIC high\n(A1 high)", "TIC low\n(A1 low)"], fontsize=8.8)
    axes[1].set_ylim(0.35, 1.15)
    axes[1].set_ylabel("Mean Equal-Well-Weighted AUC", fontsize=9.5)
    axes[1].set_title("Mean across supported batches", fontsize=9.6)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    axes[1].legend(frameon=False, fontsize=6.7, ncol=2, loc="upper right", bbox_to_anchor=(1.02, 1.02))
    plt.tight_layout()
    save_fig(fig, "cn_fig5b_well_disjoint_cv")

    # 5. cn_fig6_wellari_vs_auc (8 methods, zero label overlap)
    fig, axes = plt.subplots(1, 2, figsize=(10.9, 4.2), sharey=True)
    offsets_left = {
        "Handcrafted": (8, 5),
        "Pretrained ResNet18": (8, -3),
        "Pretrained ResNet50": (8, 5),
        "Standard SimCLR": (8, -3),
        "uniDINO": (8, -4),
        "CellPaint-SSL": (-4, 17),
        "SI-SimCLR": (-8, 8),
        CN_NAME: (-8, -14),
    }
    ha_left = {m: ("right" if "SI-SimCLR" in m else "left") for m in METHOD_ORDER}

    offsets_right = {
        "Handcrafted": (9, -2),
        "Pretrained ResNet18": (9, -3),
        "Pretrained ResNet50": (9, 6),
        "Standard SimCLR": (-2, 23),
        "CellPaint-SSL": (9, -7),
        "uniDINO": (9, -4),
        "SI-SimCLR": (-9, 6),
        CN_NAME: (-9, 6),
    }
    ha_right = {m: ("right" if "SI-SimCLR" in m else "left") for m in METHOD_ORDER}

    for ax, xcol, xlabel, title, offs, has in [
        (axes[0], "well_ari_cond", "Conditional Well ARI | (batch, condition)", "Condition-conditioned well ARI", offsets_left, ha_left),
        (axes[1], "well_ari_line_e13", "Replicate-Well ARI | (batch, cell line, cond) [E1–E3]", "Pure replicate-well ARI (E1–E3)", offsets_right, ha_right),
    ]:
        for m in METHOD_ORDER:
            x, y = float(joint.loc[m, xcol]), float(joint.loc[m, "bio_ww"])
            ax.scatter(x, y, s=115, color=METHOD_COLORS[m], edgecolor="black", lw=0.9, zorder=3)
            dx, dy = offs[m]
            ax.annotate(METHOD_DISPLAY[m], (x, y), xytext=(dx, dy), textcoords="offset points",
                        ha=has[m], va="center", fontsize=8.0,
                        fontweight="bold" if "SI-SimCLR" in m else "normal")
        ax.set_xlabel(xlabel, fontsize=9.5)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0.615, 0.805)
        ax.grid(True, alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_xlim(0.015, 0.445)
    axes[1].set_xlim(0.000, 0.074)
    axes[0].set_ylabel("Unseen-Well Biological AUC (mean)", fontsize=9.8)
    plt.tight_layout()
    save_fig(fig, "cn_fig6_wellari_vs_auc")


if __name__ == "__main__":
    main()
