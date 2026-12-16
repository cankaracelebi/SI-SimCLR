#!/usr/bin/env python3
"""Slide figures for the pairing variants from the results/pairing_variants/ CSVs.
Writes results/pairing_variants/figs/."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 1.1,
    "legend.frameon": False,
    "font.size": 9.0,
})

REPO = Path(__file__).resolve().parents[2]
PV_DIR = REPO / "results" / "pairing_variants"
FIG_DIR = PV_DIR / "figs"
FIG_DIR.mkdir(parents=True, exist_ok=True)

PV = pd.read_csv(PV_DIR / "pairing_variants_summary.csv").set_index("method")
AT = pd.read_csv(PV_DIR / "atlas" / "atlas_model_summary.csv").set_index("method")

CNX_ORDER = [
    ("CNx Adjacent (baseline)", "Adjacent",            "#0F4D92"),
    ("CNx + same-plate neg.",   "Same-plate\nneg.",    "#0F766E"),
    ("CNx + cross-plate NNCLR", "Cross-plate\nNNCLR",  "#3775BA"),
    ("CNx + cross-donor NNCLR", "Cross-donor\nNNCLR",  "#6D28D9"),
    ("CNx + same-well pos.",    "Same-well\npos.",     "#B64342"),
]

ATLAS_ORDER = [
    ("SI-SimCLR R18 (lab)",     "R18\n(paper)",        "#767676"),
    *CNX_ORDER,
]


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{name}.{ext}", bbox_inches="tight", dpi=260, facecolor="white")
    plt.close(fig)
    print(f"Saved {FIG_DIR / name}.{{pdf,png}}")


def make_fig1():
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.50), gridspec_kw={"wspace": 0.24})
    x = np.arange(len(CNX_ORDER))
    labels = [lbl for _, lbl, _ in CNX_ORDER]
    colors = [col for _, _, col in CNX_ORDER]
    keys = [k for k, _, _ in CNX_ORDER]

    # Left: Batch ARI (fixed UMAP k=15) & 30-NN Same-Batch
    ax = axes[0]
    w = 0.36
    b_ari = [PV.loc[k, "batch_ari_k15"] for k in keys]
    knn_b = [PV.loc[k, "knn30_same_batch"] for k in keys]
    b1 = ax.bar(x - w/2, b_ari, width=w, color=colors, edgecolor="#1A1A1A", lw=0.9, label="Batch ARI (fixed UMAP k=15)")
    b2 = ax.bar(x + w/2, knn_b, width=w, color=colors, edgecolor="#1A1A1A", lw=0.9, alpha=0.40, hatch="//", label="30-NN Same-Batch Fraction")
    for bar, v in zip(b1, b_ari):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    for bar, v in zip(b2, knn_b):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.4, color="#333333")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylim(0, 1.03)
    ax.set_ylabel("Batch clustering (lower = less batch effect)")
    ax.set_title("Batch Effect & Mixing", fontsize=10.0, fontweight="bold", pad=6)
    ax.legend(loc="upper left", fontsize=7.4)
    ax.grid(axis="y", alpha=0.22)

    # Right: E1 Spectral-A (K=11) Clone ARI & Single-Clone (>70%) Substates
    ax = axes[1]
    c_ari = [PV.loc[k, "e1_specA_clone_ari"] for k in keys]
    gt70 = [PV.loc[k, "e1_specA_n_gt70pct"] / 11.0 for k in keys]
    n70 = [int(PV.loc[k, "e1_specA_n_gt70pct"]) for k in keys]
    b1 = ax.bar(x - w/2, c_ari, width=w, color=colors, edgecolor="#1A1A1A", lw=0.9, label="E1 Spec-A Clone ARI (K=11)")
    b2 = ax.bar(x + w/2, gt70, width=w, color=colors, edgecolor="#1A1A1A", lw=0.9, alpha=0.40, hatch="..", label="Frac. substates >70% 1 clone")
    for bar, v in zip(b1, c_ari):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.018, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    for bar, v, n in zip(b2, gt70, n70):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.018, f"{n}/11", ha="center", va="bottom", fontsize=7.5, color="#333333")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Clone dominance (lower = more donor-mixed)")
    ax.set_title("E1 Substate Clone Dominance (K=11)", fontsize=10.0, fontweight="bold", pad=6)
    ax.legend(loc="upper left", fontsize=7.6)
    ax.grid(axis="y", alpha=0.22)

    plt.tight_layout(pad=0.6)
    save(fig, "fig1_mixing_and_clone")


def make_fig2():
    metrics = [
        ("pat_als_E1",        "ALS Pat.\n(E1)"),
        ("clone_als_E3",      "ALS Clone\n(E3)"),
        ("pat_als_E4",        "ALS Pat.\n(E4)"),
        ("donor_tich_E1E3E4", "TIC-H Donor\n(E1,E3,E4)"),
        ("lobo_als_mlp_mean", "LOBO ALS\n(MLP, E1–E4)"),
    ]
    fig, ax = plt.subplots(figsize=(10.2, 3.65))
    x = np.arange(len(metrics))
    n_m = len(CNX_ORDER)
    w = 0.155

    for i, (key, lbl, col) in enumerate(CNX_ORDER):
        vals = [float(PV.loc[key, col_k]) for col_k, _ in metrics]
        offs = x + (i - (n_m - 1) / 2.0) * w
        bars = ax.bar(offs, vals, width=w * 0.92, color=col, edgecolor="#1A1A1A", lw=0.75, label=lbl.replace("\n", " "))
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, v + 0.012, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=6.7, rotation=0)

    ax.axhline(0.5, color="#666666", ls="--", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([m_lbl for _, m_lbl in metrics], fontsize=8.8, fontweight="bold")
    ax.set_ylim(0.35, 1.07)
    ax.set_ylabel("ROC-AUC (higher = better)")
    ax.set_title("Supervised Generalization Across Disjoint Splits (ConvNeXt-Pico, tau=0.1)", fontsize=10.2, fontweight="bold", pad=8)
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=8.1)
    ax.grid(axis="y", alpha=0.22)
    plt.tight_layout(pad=0.5)
    save(fig, "fig2_generalization")


def make_fig3():
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.50), gridspec_kw={"wspace": 0.23})
    x = np.arange(len(ATLAS_ORDER))
    labels = [lbl for _, lbl, _ in ATLAS_ORDER]
    colors = [col for _, _, col in ATLAS_ORDER]
    keys = [k for k, _, _ in ATLAS_ORDER]

    # Left: Mean % substates >70% 1-clone (lower better) & Mean Top-Line Share
    ax = axes[0]
    w = 0.37
    gt70 = [AT.loc[k, "mean_frac_gt70"] * 100.0 for k in keys]
    topl = [AT.loc[k, "mean_top_line"] * 100.0 for k in keys]
    b1 = ax.bar(x - w/2, gt70, width=w, color=colors, edgecolor="#1A1A1A", lw=0.85, label="% Substates >70% 1 clone")
    b2 = ax.bar(x + w/2, topl, width=w, color=colors, edgecolor="#1A1A1A", lw=0.85, alpha=0.40, hatch="//", label="Mean top-line share (%)")
    for bar, v in zip(b1, gt70):
        ax.text(bar.get_x() + bar.get_width()/2, v + 1.4, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    for bar, v in zip(b2, topl):
        ax.text(bar.get_x() + bar.get_width()/2, v + 1.4, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.0, color="#333333")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.2)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Percentage across E1–E4 (lower = more mixed)")
    ax.set_title("Blind Atlas Clone Dominance (E1–E4 Mean)", fontsize=9.8, fontweight="bold", pad=6)
    ax.legend(loc="upper left", fontsize=7.4)
    ax.grid(axis="y", alpha=0.22)

    # Right: Condition ARI & OT Same-Genotype Lift
    ax = axes[1]
    cond = [AT.loc[k, "mean_cond_ari"] for k in keys]
    lift = [AT.loc[k, "mean_ot_lift"] for k in keys]
    b1 = ax.bar(x - w/2, cond, width=w, color=colors, edgecolor="#1A1A1A", lw=0.85, label="Blind Atlas Cond. ARI")
    b2 = ax.bar(x + w/2, lift, width=w, color=colors, edgecolor="#1A1A1A", lw=0.85, alpha=0.42, hatch="..", label="OT Same-Genotype Lift")
    for bar, v in zip(b1, cond):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.008, f"{v:.2f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    for bar, v in zip(b2, lift):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.008, f"+{v:.2f}", ha="center", va="bottom", fontsize=7.1, color="#333333")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.2)
    ax.set_ylim(0, 0.37)
    ax.set_ylabel("Score (higher = stronger biology)")
    ax.set_title("Biological Structure & OT Genotype Lift (E1–E4)", fontsize=9.8, fontweight="bold", pad=6)
    ax.legend(loc="upper left", fontsize=7.4)
    ax.grid(axis="y", alpha=0.22)

    plt.tight_layout(pad=0.6)
    save(fig, "fig3_atlas_quality")


def make_fig4():
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.35), gridspec_kw={"wspace": 0.23})
    x = np.arange(len(ATLAS_ORDER))
    labels = [lbl for _, lbl, _ in ATLAS_ORDER]
    colors = [col for _, _, col in ATLAS_ORDER]
    keys = [k for k, _, _ in ATLAS_ORDER]

    # Left: Frozen E1 -> E2-E4 populated state fraction under global_z
    ax = axes[0]
    pop_gz = [AT.loc[k, "gz_pop_frac"] * 100.0 for k in keys]
    bars = ax.bar(x, pop_gz, width=0.58, color=colors, edgecolor="#1A1A1A", lw=0.9)
    for bar, v in zip(bars, pop_gz):
        ax.text(bar.get_x() + bar.get_width()/2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.axhline(100.0, color="#666666", ls=":", lw=0.9)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.2)
    ax.set_ylim(0, 114)
    ax.set_ylabel("E1 states populated in E2–E4 (%)")
    ax.set_title("Frozen E1 Occupancy Under Global z-Score", fontsize=9.8, fontweight="bold", pad=6)
    ax.grid(axis="y", alpha=0.22)

    # Right: Frozen E1 -> E2-E4 OT Graph Mantel r (global_z vs per_batch_z)
    ax = axes[1]
    w = 0.37
    r_gz = [AT.loc[k, "gz_OT_r"] for k in keys]
    s_gz = [int(AT.loc[k, "gz_sig_mantel"]) for k in keys]
    r_pb = [AT.loc[k, "pbz_OT_r"] for k in keys]
    s_pb = [int(AT.loc[k, "pbz_sig_mantel"]) for k in keys]
    b1 = ax.bar(x - w/2, r_gz, width=w, color=colors, edgecolor="#1A1A1A", lw=0.85, alpha=0.42, hatch="//", label="Global z-score (sig/3)")
    b2 = ax.bar(x + w/2, r_pb, width=w, color=colors, edgecolor="#1A1A1A", lw=0.85, label="Per-batch z-score (sig/3)")
    for bar, v, sg in zip(b1, r_gz, s_gz):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.018, f"{v:.2f}\n({sg}/3)", ha="center", va="bottom", fontsize=6.6, color="#333333")
    for bar, v, sg in zip(b2, r_pb, s_pb):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.018, f"{v:.2f}\n({sg}/3)", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.2)
    ax.set_ylim(0, 0.90)
    ax.set_ylabel("Mean OT graph Mantel r (E2–E4)")
    ax.set_title("Frozen E1 OT Graph Conservation (E2–E4)", fontsize=9.8, fontweight="bold", pad=6)
    ax.legend(loc="upper right", fontsize=7.4)
    ax.grid(axis="y", alpha=0.22)

    plt.tight_layout(pad=0.6)
    save(fig, "fig4_atlas_transfer")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
