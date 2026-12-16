#!/usr/bin/env python3
"""Report figures (fig_rankme, fig_splits, fig_joint, fig_batch_transfer, fig_clustering, fig_atlas_transfer,
fig_r18_in1k) from saved result CSVs. Writes PDFs to $REPORT_IMG (default results/report_figures/)."""
import os
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "pdf.fonttype": 42,
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 7.0,
})

REPO = Path(__file__).resolve().parents[2]
REPORT_IMG = Path(os.environ.get("REPORT_IMG", REPO / "results" / "report_figures"))


def save(fig, name):
    out = REPORT_IMG / f"{name}.pdf"
    fig.savefig(out, bbox_inches="tight", dpi=240)
    plt.close(fig)
    print(f"Saved {out}")


def same_script_summary():
    """Table II/IV numbers: every encoder through eval_pairing_variants.py."""
    parts = ["results/representation_quality/baselines_same_script/pairing_variants_summary.csv",
             "results/r18_pretrained_vs_scratch/benchmark_cols_lab/pairing_variants_summary.csv",
             "results/pairing_variants/pairing_variants_summary.csv"]
    return pd.concat([pd.read_csv(REPO / f) for f in parts]).set_index("method")


SAME_NAME = {"Handcrafted": "Handcrafted", "hand-crafted": "Handcrafted",
             "Pretrained ResNet18": "ImageNet ResNet-18", "Pretrained ResNet50": "ImageNet ResNet-50",
             "Standard SimCLR": "Standard SimCLR", "uniDINO": "uniDINO",
             "CellPaint-SSL": "CellPaint-SSL", "CellPaint SSL": "CellPaint-SSL",
             "SI-SimCLR": "R18 lab", "SI SimCLR": "R18 lab",
             "SI-SimCLR (ConvNeXt)": "CNx Adjacent (baseline)", "SI-SimCLR (ViT-S/8)": "SI-SimCLR (ViT-S/8)"}


def make_fig_rankme():
    r18 = pd.read_csv(REPO / "results/representation_quality/temperature_rankme_aggregate.csv").sort_values("tau")
    cn = pd.read_csv(REPO / "results/temperature_rankme/convnext_pico/temperature_rankme_aggregate.csv").sort_values("tau")

    fig, ax1 = plt.subplots(figsize=(3.55, 2.15))
    ax2 = ax1.twinx()

    l1 = ax1.plot(r18["tau"], r18["mean_rankme"], marker="o", ms=3.5, lw=1.6, color="#d62728", label="ResNet-18 (left)")
    l2 = ax2.plot(cn["tau"], cn["mean_rankme"], marker="s", ms=3.5, lw=1.6, color="#0ea5e9", label="ConvNeXt-Pico (right)")
    lv = ax1.axvline(0.1, color="#333333", ls="--", lw=1.1, label=r"Peak $\tau^* = 0.1$")

    ax1.set_xscale("log")
    ax1.set_xticks([0.001, 0.01, 0.1, 1.0, 3.0])
    ax1.set_xticklabels(["0.001", "0.01", "0.1", "1", "3"])
    ax1.set_xlabel(r"Contrastive temperature $\tau$ (log scale)")
    ax1.set_ylabel("RankMe (ResNet-18)", color="#d62728")
    ax2.set_ylabel("RankMe (ConvNeXt)", color="#0ea5e9")
    ax1.tick_params(axis="y", colors="#d62728")
    ax2.tick_params(axis="y", colors="#0ea5e9")
    ax1.grid(True, alpha=0.22)
    ax1.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)

    lines = l1 + l2 + [lv]
    ax1.legend(lines, [l.get_label() for l in lines], frameon=False, loc="lower left", fontsize=6.8)
    plt.tight_layout(pad=0.3)
    save(fig, "fig_rankme")


def make_fig_ladder():
    well_df = pd.read_csv(REPO / "results/patient_disjoint_cv/well_disjoint_folds_all.csv")
    pd_df = pd.read_csv(REPO / "results/patient_disjoint_cv/cell_line_and_patient_disjoint_splits.csv")
    S = same_script_summary()

    models = [
        ("Handcrafted", "Handcr.", "#8c8c8c"),
        ("Pretrained ResNet18", "IN1K R18", "#5e81ac"),
        ("Pretrained ResNet50", "IN1K R50", "#8e3a80"),
        ("Standard SimCLR", "Std SimCLR", "#a3be8c"),
        ("uniDINO", "uniDINO", "#b48ead"),
        ("CellPaint-SSL", "CellPaint", "#ebcb8b"),
        ("SI-SimCLR", "SI R18", "#d62728"),
        ("SI-SimCLR (ConvNeXt)", "SI ConvNeXt", "#0ea5e9"),
        ("SI-SimCLR (ViT-S/8)", "SI ViT-S/8", "#ff7f0e"),
    ]

    regimes = ["Wells\n(E1,E4)", "Cell lines\n(E1,E4)", "Patients\n(E1)", "Patients\n(E1,E4)", "Batches\n(LOBO)"]
    x = np.arange(len(regimes))
    w = 0.092

    fig, ax = plt.subplots(figsize=(3.45, 2.25))  # one report column
    for i, (m, lbl, col) in enumerate(models):
        v_well = well_df[(well_df["task"] == "ALS") & (well_df["batch"].isin(["E1", "E4"])) & (well_df["method"] == m)].groupby("batch")["well_weighted_auc"].mean().mean()
        v_cl = pd_df[(pd_df["regime"] == "cell_line_disjoint") & (pd_df["task"] == "ALS") & (pd_df["batch"].isin(["E1", "E4"])) & (pd_df["method"] == m)].groupby("batch")["well_weighted_auc"].mean().mean()
        v_pe1 = pd_df[(pd_df["regime"] == "patient_disjoint") & (pd_df["task"] == "ALS") & (pd_df["batch"] == "E1") & (pd_df["method"] == m)]["well_weighted_auc"].mean()
        v_pe14 = pd_df[(pd_df["regime"] == "patient_disjoint") & (pd_df["task"] == "ALS") & (pd_df["batch"].isin(["E1", "E4"])) & (pd_df["method"] == m)].groupby("batch")["well_weighted_auc"].mean().mean()
        v_lobo = float(S.loc[SAME_NAME[m], "lobo_als_mlp_mean"])
        vals = [v_well, v_cl, v_pe1, v_pe14, v_lobo]
        off = (i - (len(models) - 1) / 2) * w
        ax.bar(x + off, vals, width=w, color=col, edgecolor="black", lw=0.35, label=lbl)

    ax.axhline(0.5, color="gray", ls="--", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(regimes, fontsize=6.8)
    ax.set_ylim(0.42, 1.04)
    ax.set_ylabel("ALS ROC-AUC")
    ax.grid(axis="y", alpha=0.22)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, ncol=3, fontsize=6.2, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              columnspacing=0.8, handlelength=1.0, handletextpad=0.4)
    plt.tight_layout(pad=0.25)
    save(fig, "fig_splits")


def make_fig_joint():
    S = same_script_summary()
    keys = ["Handcrafted", "Pretrained ResNet18", "Pretrained ResNet50", "Standard SimCLR", "uniDINO",
            "CellPaint-SSL", "SI-SimCLR", "SI-SimCLR (ConvNeXt)"]
    j = pd.DataFrame({"well_ari_line_e13": [S.loc[SAME_NAME[k], "rep_well_ari_E1_E3"] for k in keys],
                      "bio_ww": [S.loc[SAME_NAME[k], "well_all_tasks"] for k in keys]}, index=keys)
    colors = {
        "Handcrafted": "#8c8c8c",
        "Pretrained ResNet18": "#5e81ac",
        "Pretrained ResNet50": "#8e3a80",
        "Standard SimCLR": "#a3be8c",
        "uniDINO": "#b48ead",
        "CellPaint-SSL": "#ebcb8b",
        "SI-SimCLR": "#d62728",
        "SI-SimCLR (ConvNeXt)": "#0ea5e9",
    }
    labels = {
        "Handcrafted": "Handcr.",
        "Pretrained ResNet18": "IN1K R18",
        "Pretrained ResNet50": "IN1K R50",
        "Standard SimCLR": "Std SimCLR",
        "uniDINO": "uniDINO",
        "CellPaint-SSL": "CellPaint",
        "SI-SimCLR": "SI-SimCLR (R18)",
        "SI-SimCLR (ConvNeXt)": "SI-SimCLR (CNX)",
    }
    offs = {
        "Handcrafted": (6, -2),
        "Pretrained ResNet18": (6, 0),
        "Pretrained ResNet50": (6, 3),
        "Standard SimCLR": (-2, 14),
        "uniDINO": (7, -6),
        "CellPaint-SSL": (7, -2),
        "SI-SimCLR": (-6, 5),
        "SI-SimCLR (ConvNeXt)": (-6, 5),
    }

    fig, ax = plt.subplots(figsize=(3.45, 2.1))  # one report column
    for m, col in colors.items():
        if m not in j.index:
            continue
        x, y = float(j.loc[m, "well_ari_line_e13"]), float(j.loc[m, "bio_ww"])
        ax.scatter(x, y, s=55, color=col, edgecolor="black", lw=0.7, zorder=3)
        dx, dy = offs[m]
        ha = "right" if "SI-SimCLR" in m else "left"
        ax.annotate(labels[m], (x, y), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, va="center", fontsize=6.6, fontweight="bold" if "SI-SimCLR" in m else "normal")
    ax.set_xlabel("Replicate-well ARI (E1–E3, lower = better)")
    ax.set_ylabel("Unseen-well bio. AUC (mean)")
    ax.set_xlim(0.0, 0.074)
    ax.set_ylim(0.625, 0.785)
    ax.grid(True, alpha=0.22)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    plt.tight_layout(pad=0.25)
    save(fig, "fig_joint")


def make_fig_batch_transfer():
    S = same_script_summary()
    keys = ["CellPaint SSL", "hand-crafted", "uniDINO", "Standard SimCLR", "Pretrained ResNet18",
            "Pretrained ResNet50", "SI SimCLR"]
    als = pd.DataFrame({"mean": [S.loc[SAME_NAME[k], "lobo_als_mlp_mean"] for k in keys],
                        "std": [S.loc[SAME_NAME[k], "lobo_als_mlp_sd"] for k in keys]}, index=keys)
    pv = pd.read_csv(REPO / "results/pairing_variants/seeds_mean.csv").set_index("method")
    vit = pd.read_csv(REPO / "results/pairing_variants/seeds_vit/pairing_variants_summary.csv")
    pv.loc["SI-SimCLR (ViT-S/8)"] = vit.mean(numeric_only=True)

    # Baselines + paper R18 (label offsets; batch ARI values are replaced below)
    baselines = [
        ("CellPaint SSL", "CellPaint", 0.038, "#ebcb8b", (-2, 16), "left"),
        ("hand-crafted", "Handcr.", 0.080, "#8c8c8c", (-2, -22), "center"),
        ("uniDINO", "uniDINO", 0.106, "#b48ead", (2, 19), "center"),
        ("Standard SimCLR", "Std SimCLR", 0.120, "#a3be8c", (6, -19), "left"),
        ("Pretrained ResNet18", "IN1K R18", 0.145, "#5e81ac", (7, -6), "left"),
        ("Pretrained ResNet50", "IN1K R50", 0.164, "#8e3a80", (8, 12), "left"),
        ("SI SimCLR", "SI R18", 0.379, "#d62728", (-8, -14), "right"),
    ]
    # same protocol for every row: fixed UMAP k=15 batch ARI (batch_ari_fixed_umap.py)
    fixed = pd.read_csv(REPO / "results/representation_quality/batch_ari_fixed_k15.csv").set_index("model")["mean"]
    reg_key = {"CellPaint SSL": "cellpaint_ssl", "hand-crafted": "handcrafted", "uniDINO": "unidino",
               "Standard SimCLR": "standard_simclr", "Pretrained ResNet18": "resnet18_pretrained",
               "Pretrained ResNet50": "resnet50_pretrained", "SI SimCLR": "si_simclr"}
    baselines = [(k, lbl, float(fixed[reg_key[k]]), col, off, ha) for k, lbl, _, col, off, ha in baselines]
    # ConvNeXt, its 4 pairing variants and ViT-S/8: means of 3 training seeds (fixed UMAP k=15 Batch ARI)
    new_models = [
        ("CNx Adjacent (baseline)", "CNx Base", "#0ea5e9", "o", (0, 20), "center"),
        ("CNx + same-plate neg.", "+same-plate", "#0f766e", "D", (0, 19), "center"),
        ("CNx + cross-plate NNCLR", "+x-plate", "#6366f1", "s", (-10, -14), "right"),
        ("CNx + cross-donor NNCLR", "+x-donor", "#8b5cf6", "^", (8, 5), "left"),
        ("CNx + same-well pos.", "+same-well", "#be185d", "v", (-8, 13), "right"),
        ("SI-SimCLR (ViT-S/8)", "ViT-S/8", "#ff7f0e", "o", (9, -13), "left"),
    ]

    fig, ax = plt.subplots(figsize=(3.55, 2.02))
    for key, lbl, bari, col, (dx, dy), ha in baselines:
        m = float(als.loc[key, "mean"])
        s = float(als.loc[key, "std"])
        ax.errorbar(bari, m, yerr=s, fmt="o", ms=4.4, color=col, ecolor=col, elinewidth=0.75,
                    capsize=1.6, markeredgecolor="black", markeredgewidth=0.5, alpha=0.85, zorder=3)
        ax.annotate(
            lbl, (bari, m), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
            fontsize=5.8, fontweight="bold" if lbl.startswith("SI ") else "normal",
            bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.75),
            arrowprops=dict(arrowstyle="-", color="#777777", lw=0.45, shrinkA=0, shrinkB=3) if abs(dy) > 12 else None,
        )
    for key, lbl, col, mk, (dx, dy), ha in new_models:
        bari = float(pv.loc[key, "batch_ari_k15"])
        m = float(pv.loc[key, "lobo_als_mlp_mean"])
        s = float(pv.loc[key, "lobo_als_mlp_sd"])
        ax.errorbar(bari, m, yerr=s, fmt=mk, ms=4.7, color=col, ecolor=col, elinewidth=0.8,
                    capsize=1.6, markeredgecolor="black", markeredgewidth=0.55, zorder=4)
        ax.annotate(
            lbl, (bari, m), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
            fontsize=5.9, fontweight="bold", color=col if lbl.startswith("+") else "black",
            bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.80),
            arrowprops=dict(arrowstyle="-", color="#666666", lw=0.45, shrinkA=0, shrinkB=3) if abs(dy) > 10 else None,
        )
    # Dashed arrow highlighting same-plate negative shift from CNx Base
    ax.annotate(
        "", xy=(float(pv.loc["CNx + same-plate neg.", "batch_ari_k15"]) + 0.012,
                float(pv.loc["CNx + same-plate neg.", "lobo_als_mlp_mean"]) + 0.01),
        xytext=(float(pv.loc["CNx Adjacent (baseline)", "batch_ari_k15"]) - 0.012,
                float(pv.loc["CNx Adjacent (baseline)", "lobo_als_mlp_mean"]) - 0.005),
        arrowprops=dict(arrowstyle="->", ls="--", color="#0f766e", lw=0.9, alpha=0.75), zorder=2
    )
    ax.axhline(0.5, color="gray", ls="--", lw=0.75)
    ax.set_xlabel("Batch ARI (K=4, lower = less batch effect)")
    ax.set_ylabel("LOBO ALS AUC (mean ± SD)")
    ax.set_xlim(0.0, 0.45)
    ax.set_ylim(0.32, 1.03)
    ax.grid(True, alpha=0.22)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    plt.tight_layout(pad=0.22)
    save(fig, "fig_batch_transfer")


def make_fig_clustering():
    df = pd.read_csv(REPO / "results/atlas_construction/atlas_e1_clustering_metrics.csv")
    d15 = df[(df["k_umap"] == 15) & (df["K"] <= 20)].copy()
    colors = {
        "UMAP-KMeans": "#1f77b4",
        "UMAP-SNN": "#ff7f0e",
        "Spectral-A": "#2ca02c",
        "UMAP-Spectral-B": "#d62728",
    }

    fig, axes = plt.subplots(2, 1, figsize=(3.55, 1.98), sharex=True, gridspec_kw={"hspace": 0.16})
    for ax, (col, ylab) in zip(axes, [
        ("modularity_A_own", r"Modularity $Q$"),
        ("sil_orig512", "512-d Sil."),
    ]):
        for m, c in colors.items():
            sub = d15[d15["method"] == m]
            if m == "UMAP-SNN":
                ax.scatter(sub["K"], sub[col], s=12, color=c, alpha=0.8, edgecolor="black", lw=0.25, label=m, zorder=4)
            else:
                sub = sub.sort_values("K")
                ax.plot(sub["K"], sub[col], marker="o", ms=2.5, lw=1.3, color=c, label=m)
        ax.axvline(12, color="gray", ls=":", lw=1.0)
        ax.set_ylabel(ylab, fontsize=7.4)
        ax.grid(True, alpha=0.22)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    axes[1].set_xlabel("Number of clusters K (E1, k = 15)")
    axes[1].set_xticks(range(2, 21, 2))
    axes[0].legend(frameon=False, ncol=2, fontsize=6.4, loc="lower right")
    plt.tight_layout(pad=0.25)
    save(fig, "fig_clustering")


def make_fig_atlas_transfer():
    g = pd.read_csv(REPO / "results/atlas_per_batch/si_simclr_spectral_a/transfer/atlas_transfer_summary.csv")
    pz = g[g["norm"] == "per_batch_z"].set_index("batch").loc[["E4", "E2", "E3"]]

    fig, axes = plt.subplots(1, 2, figsize=(3.55, 1.75))
    x = np.arange(3)
    w = 0.34
    axes[0].bar(x - w/2, pz["zeroshot_ALS_AUC"], width=w, color="#1f4e79", edgecolor="black", lw=0.4, label="ALS")
    axes[0].bar(x + w/2, pz["zeroshot_TICh_AUC"], width=w, color="#d62728", edgecolor="black", lw=0.4, label="TIC-H")
    axes[0].axhline(0.5, color="gray", ls="--", lw=0.8)
    axes[0].set_xticks(x); axes[0].set_xticklabels(["E1→E4", "E1→E2", "E1→E3"], fontsize=6.8)
    axes[0].set_ylim(0.40, 0.96)
    axes[0].set_ylabel("Zero-shot AUC")
    axes[0].set_title("Substate transfer", fontsize=7.8, fontweight="bold")
    axes[0].legend(frameon=False, fontsize=6.4, loc="upper left")
    axes[0].grid(axis="y", alpha=0.22)

    axes[1].bar(x, pz["ot_graph_11x11_r"], width=0.52, color="#6a51a3", edgecolor="black", lw=0.4)
    for i, (r, p) in enumerate(zip(pz["ot_graph_11x11_r"], pz["ot_mantel_p"])):
        axes[1].text(i, r + 0.03, f"p={p:.3f}" if p >= 0.001 else "p<.001", ha="center", va="bottom", fontsize=6.0)
    axes[1].set_xticks(x); axes[1].set_xticklabels(["E1→E4", "E1→E2", "E1→E3"], fontsize=6.8)
    axes[1].set_ylim(0.0, 0.78)
    axes[1].set_ylabel("OT graph Mantel r")
    axes[1].set_title("Graph conservation", fontsize=7.8, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.22)

    for ax in axes:
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    plt.tight_layout(pad=0.25)
    save(fig, "fig_atlas_transfer")


def main():
    REPORT_IMG.mkdir(parents=True, exist_ok=True)
    make_fig_rankme()
    make_fig_ladder()
    make_fig_joint()
    make_fig_batch_transfer()
    make_fig_clustering()
    make_fig_atlas_transfer()
    shutil.copy2(
        REPO / "results/r18_pretrained_vs_scratch/r18_scratch_vs_in1k_comparison.pdf",
        REPORT_IMG / "fig_r18_in1k.pdf",
    )
    print(f"Copied fig_r18_in1k.pdf -> {REPORT_IMG}")


if __name__ == "__main__":
    main()
