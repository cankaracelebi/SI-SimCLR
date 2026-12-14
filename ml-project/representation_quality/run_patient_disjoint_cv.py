#!/usr/bin/env python3
"""
Cell-Line-Disjoint & Strictly Patient-Disjoint Cross-Validation (Extension of 3.1.C)

Evaluates all 7 encoders (5 baselines + SI-SimCLR ResNet-18 + SI-SimCLR ConvNeXt-Pico tau*=0.1)
across 3 progressively stricter generalization regimes within each supported batch:
  1. Well-disjoint CV         (existing 3.1.C baseline: unseen wells, same clone allowed)
  2. Cell-line-disjoint CV    (unseen cell_line/clone; sibling clone of same patient allowed)
     - ALS:      exhaustive Leave-One-Pair-Out (1 CTRL line, 1 VCP line) in E1 (12), E3 (6), E4 (12)
     - TIC high: 3-fold Leave-One-Line-Out in E1 (3), E3 (3), E4 (3)
     - TIC low:  3-fold Leave-One-Line-Out in E1 (3), E4 (3)
  3. Patient-disjoint CV      (strictly unseen patient: {CBI, CBID, CBIE}->Patient_CBI, {GLIA, GLIB}->Patient_GLI)
     - ALS:      exhaustive Leave-One-Patient-Pair-Out (1 CTRL donor, 1 VCP patient) in E1 (6), E4 (6)
                 (E2 unsupported: 1 CTRL donor; E3 unsupported: 1 VCP patient [CBI + CBID])
     - TIC high / TIC low: identical to cell-line-disjoint (CTRL1/2/4/5 are distinct donors)

Strict leakage hygiene: StandardScaler fit strictly on training groups inside every split;
PyTorchLogisticRegression(lr=1.0, max_iter=100, seed=0) matching Section 3.1.C exactly.
"""
import os
import sys
import time
import warnings
from itertools import product
from pathlib import Path

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "ml-project" / "representation_quality"))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from utils.supervised_classification import PyTorchLogisticRegression
from utils.embeddings_registry import load_embedding
from run_repquali import load_annotations, load_aligned_embedding, BASELINE_SPECS, TASKS

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

OUT_DIR = REPO_ROOT / "results" / "patient_disjoint_cv"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR = OUT_DIR / "figs"
FIG_DIR.mkdir(parents=True, exist_ok=True)

CN_NAME = "SI-SimCLR (ConvNeXt)"
CN_CSV = REPO_ROOT / "embeddings" / "SI_SimCLR_tau_sweep_convnext_pico_tau0p1_s42.csv"

PATIENT_MAP = {
    "CTRL1": "CTRL1",
    "CTRL2": "CTRL2",
    "CTRL4": "CTRL4",
    "CTRL5": "CTRL5",
    "CBI":   "Patient_CBI",
    "CBID":  "Patient_CBI",
    "CBIE":  "Patient_CBI",
    "GLIA":  "Patient_GLI",
    "GLIB":  "Patient_GLI",
}

METHOD_ORDER = [
    "Handcrafted",
    "Pretrained ResNet18",
    "Pretrained ResNet50",
    "Standard SimCLR",
    "uniDINO",
    "CellPaint-SSL",
    "SI-SimCLR",
    CN_NAME,
    "SI-SimCLR (ViT-S/8)",
]
METHOD_DISPLAY = {
    "Handcrafted": "Handcrafted",
    "Pretrained ResNet18": "Pretrained ResNet18",
    "Pretrained ResNet50": "Pretrained ResNet50",
    "Standard SimCLR": "Standard SimCLR",
    "uniDINO": "uniDINO",
    "CellPaint-SSL": "CellPaint-SSL",
    "SI-SimCLR": "SI-SimCLR (ResNet18)",
    CN_NAME: "SI-SimCLR (ConvNeXt)",
    "SI-SimCLR (ViT-S/8)": "SI-SimCLR (ViT-S/8)",
}
METHOD_SHORT = {
    "Handcrafted": "Handcrafted",
    "Pretrained ResNet18": "ResNet18\n(ImgNet)",
    "Pretrained ResNet50": "ResNet50\n(ImgNet)",
    "Standard SimCLR": "Standard\nSimCLR",
    "uniDINO": "uniDINO",
    "CellPaint-SSL": "CellPaint\nSSL",
    "SI-SimCLR": "SI-SimCLR\n(ResNet18)",
    CN_NAME: "SI-SimCLR\n(ConvNeXt)",
    "SI-SimCLR (ViT-S/8)": "SI-SimCLR\n(ViT-S/8)",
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
    "SI-SimCLR (ViT-S/8)": "#ff7f0e",
}


def save_fig(fig, name: str):
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{name}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG_DIR / name}.{{pdf,png}}", flush=True)


def fit_and_score(X_tr, y_str_tr, X_te, y_bin_te, te_wells, te_lines, pos_label):
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    clf = PyTorchLogisticRegression(input_dim=X_tr_s.shape[1], lr=1.0)
    clf.fit(X_tr_s, y_str_tr, max_iter=100, seed=0)
    probs = clf.predict_proba(X_te_s)
    pos_col = list(clf.classes_).index(pos_label)
    pos_prob = probs[:, pos_col]

    crop_auc = float(roc_auc_score(y_bin_te, pos_prob))
    w_counts = pd.Series(te_wells).map(pd.Series(te_wells).value_counts()).values
    well_weighted_auc = float(roc_auc_score(y_bin_te, pos_prob, sample_weight=1.0 / w_counts))
    l_counts = pd.Series(te_lines).map(pd.Series(te_lines).value_counts()).values
    line_weighted_auc = float(roc_auc_score(y_bin_te, pos_prob, sample_weight=1.0 / l_counts))

    w_df = pd.DataFrame({"well": te_wells, "y": y_bin_te, "p": pos_prob}).groupby("well").mean()
    well_avg_auc = float(roc_auc_score(w_df["y"], w_df["p"])) if w_df["y"].nunique() == 2 else np.nan
    return crop_auc, well_weighted_auc, line_weighted_auc, well_avg_auc, pos_prob


def eval_splits_for_method(method_name: str, X_raw: np.ndarray, ann: pd.DataFrame):
    rows = []
    batches = sorted(ann["experiment"].unique())

    # 1. ALS: Cell-line-disjoint (LOPO) AND Patient-disjoint (LOPO)
    als_info = TASKS["ALS"]
    als_df = als_info["filter"](ann)
    for regime, grp_col in [("cell_line_disjoint", "cell_line"), ("patient_disjoint", "patient_id")]:
        for batch in batches:
            sub = als_df[als_df["experiment"] == batch]
            pos_idx = sub.index.values
            sub_r = sub.reset_index(drop=True)
            X_b = X_raw[pos_idx]
            y_str = sub_r[als_info["label_col"]].values
            y_bin = (y_str == als_info["pos_label"]).astype(int)
            grp = sub_r[grp_col].values
            wells = sub_r["well_uid"].values
            lines = sub_r["cell_line"].values

            pos_groups = sorted(sub_r.loc[y_bin == 1, grp_col].unique())
            neg_groups = sorted(sub_r.loc[y_bin == 0, grp_col].unique())
            if len(pos_groups) < 2 or len(neg_groups) < 2:
                continue

            for split_i, (g_neg, g_pos) in enumerate(product(neg_groups, pos_groups)):
                te_mask = (grp == g_neg) | (grp == g_pos)
                tr_mask = ~te_mask
                assert set(grp[tr_mask]).isdisjoint(set(grp[te_mask]))
                assert set(wells[tr_mask]).isdisjoint(set(wells[te_mask]))
                if grp_col == "patient_id":
                    assert set(lines[tr_mask]).isdisjoint(set(lines[te_mask]))

                c_auc, ww_auc, lw_auc, wa_auc, _ = fit_and_score(
                    X_b[tr_mask], y_str[tr_mask], X_b[te_mask], y_bin[te_mask],
                    wells[te_mask], lines[te_mask], als_info["pos_label"],
                )
                rows.append({
                    "regime": regime, "method": method_name, "task": "ALS", "batch": batch,
                    "split_id": split_i, "held_out": f"{g_neg} vs {g_pos}",
                    "held_out_neg": g_neg, "held_out_pos": g_pos,
                    "n_train_groups_neg": len(neg_groups) - 1,
                    "n_train_groups_pos": len(pos_groups) - 1,
                    "n_test_crops": int(te_mask.sum()),
                    "crop_auc": c_auc, "well_weighted_auc": ww_auc,
                    "line_weighted_auc": lw_auc, "well_avg_auc": wa_auc,
                })

    # 2. TIC high & TIC low: Leave-One-Line-Out (CTRL lines are distinct donors, so line == patient)
    for task_name in ["TIC high", "TIC low"]:
        t_info = TASKS[task_name]
        t_df = t_info["filter"](ann)
        for batch in batches:
            sub = t_df[t_df["experiment"] == batch]
            if sub.empty:
                continue
            pos_idx = sub.index.values
            sub_r = sub.reset_index(drop=True)
            X_b = X_raw[pos_idx]
            y_str = sub_r[t_info["label_col"]].values
            y_bin = (y_str == t_info["pos_label"]).astype(int)
            lines = sub_r["cell_line"].values
            wells = sub_r["well_uid"].values

            # Valid held-out lines must have both pos & neg in test AND train
            valid_lines = sorted([
                cl for cl in np.unique(lines)
                if len(np.unique(y_bin[lines == cl])) == 2 and len(np.unique(y_bin[lines != cl])) == 2
            ])
            if len(valid_lines) < 2:
                continue

            for split_i, cl_out in enumerate(valid_lines):
                te_mask = (lines == cl_out)
                tr_mask = ~te_mask
                assert set(lines[tr_mask]).isdisjoint(set(lines[te_mask]))
                assert set(wells[tr_mask]).isdisjoint(set(wells[te_mask]))

                c_auc, ww_auc, lw_auc, wa_auc, _ = fit_and_score(
                    X_b[tr_mask], y_str[tr_mask], X_b[te_mask], y_bin[te_mask],
                    wells[te_mask], lines[te_mask], t_info["pos_label"],
                )
                for regime in ("cell_line_disjoint", "patient_disjoint"):
                    rows.append({
                        "regime": regime, "method": method_name, "task": task_name, "batch": batch,
                        "split_id": split_i, "held_out": cl_out,
                        "held_out_neg": cl_out, "held_out_pos": cl_out,
                        "n_train_groups_neg": len(valid_lines) - 1,
                        "n_train_groups_pos": len(valid_lines) - 1,
                        "n_test_crops": int(te_mask.sum()),
                        "crop_auc": c_auc, "well_weighted_auc": ww_auc,
                        "line_weighted_auc": lw_auc, "well_avg_auc": wa_auc,
                    })
    return rows


def make_figures(res_df: pd.DataFrame, well_df: pd.DataFrame):
    # --- Fig 1: ALS Progression (Well-Disjoint -> Cell-Line-Disjoint -> Patient-Disjoint) ---
    # Compare on E1 & E4 (the two batches where ALL 3 regimes are supported) + E3 shown for well & line!
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.15), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left panel: Grouped bars across the 3 regimes (mean over E1 & E4 where all 3 are defined)
    w_e14 = well_df[(well_df["task"] == "ALS") & (well_df["batch"].isin(["E1", "E4"]))].groupby(["method", "batch"])["well_weighted_auc"].mean().groupby("method").mean()
    l_e14 = res_df[(res_df["regime"] == "cell_line_disjoint") & (res_df["task"] == "ALS") & (res_df["batch"].isin(["E1", "E4"]))].groupby(["method", "batch"])["well_weighted_auc"].mean().groupby("method").mean()
    p_e14 = res_df[(res_df["regime"] == "patient_disjoint") & (res_df["task"] == "ALS") & (res_df["batch"].isin(["E1", "E4"]))].groupby(["method", "batch"])["well_weighted_auc"].mean().groupby("method").mean()

    prog = pd.DataFrame({
        "Well-disjoint\n(same clone ok)": w_e14,
        "Cell-line-disjoint\n(sibling clone ok)": l_e14,
        "Patient-disjoint\n(strictly unseen donor)": p_e14,
    }).loc[METHOD_ORDER]

    x = np.arange(3)
    w = 0.092
    for i, m in enumerate(METHOD_ORDER):
        off = (i - (len(METHOD_ORDER) - 1) / 2) * w
        axes[0].bar(x + off, prog.loc[m].values, width=w, color=METHOD_COLORS[m], edgecolor="black", lw=0.45,
                    label=METHOD_DISPLAY[m])
    axes[0].axhline(0.5, color="gray", ls="--", lw=1.0)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(prog.columns, fontsize=8.8)
    axes[0].set_ylim(0.35, 1.08)
    axes[0].set_ylabel("Mean Equal-Well-Weighted ROC-AUC", fontsize=9.5)
    axes[0].set_title("ALS (E1 & E4 mean): Generalization Ladder", fontsize=10.2, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].spines["top"].set_visible(False); axes[0].spines["right"].set_visible(False)

    # Right panel: Per-batch breakdown for ALS across all supported regimes
    col_specs = [
        ("Well\nE1", well_df[(well_df["task"] == "ALS") & (well_df["batch"] == "E1")]),
        ("Clone\nE1", res_df[(res_df["regime"] == "cell_line_disjoint") & (res_df["task"] == "ALS") & (res_df["batch"] == "E1")]),
        ("Patient\nE1", res_df[(res_df["regime"] == "patient_disjoint") & (res_df["task"] == "ALS") & (res_df["batch"] == "E1")]),
        ("Well\nE3", well_df[(well_df["task"] == "ALS") & (well_df["batch"] == "E3")]),
        ("Clone\nE3", res_df[(res_df["regime"] == "cell_line_disjoint") & (res_df["task"] == "ALS") & (res_df["batch"] == "E3")]),
        ("Well\nE4", well_df[(well_df["task"] == "ALS") & (well_df["batch"] == "E4")]),
        ("Clone\nE4", res_df[(res_df["regime"] == "cell_line_disjoint") & (res_df["task"] == "ALS") & (res_df["batch"] == "E4")]),
        ("Patient\nE4", res_df[(res_df["regime"] == "patient_disjoint") & (res_df["task"] == "ALS") & (res_df["batch"] == "E4")]),
    ]
    hm = pd.DataFrame({lbl: df_s.groupby("method")["well_weighted_auc"].mean() for lbl, df_s in col_specs}).loc[METHOD_ORDER]
    hm.index = [METHOD_DISPLAY[m] for m in METHOD_ORDER]
    sns.heatmap(hm, annot=True, fmt=".2f", cmap="RdYlBu_r", vmin=0.40, vmax=1.00, center=0.70,
                cbar_kws={"label": "Equal-well-weighted AUC"}, ax=axes[1], linewidths=0.5, annot_kws={"size": 7.8})
    axes[1].set_title("ALS per-batch AUC (E2: 1 CTRL; E3: 1 VCP patient)", fontsize=9.8, fontweight="bold")
    axes[1].set_xlabel(""); axes[1].set_ylabel("")
    axes[1].tick_params(axis="x", labelsize=7.8, rotation=0)
    axes[1].tick_params(axis="y", labelsize=8.0, rotation=0)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=4, frameon=False, fontsize=8.3)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    save_fig(fig, "fig1_als_generalization_ladder")

    # --- Fig 2: Strictly Patient-Disjoint ALS Pair-by-Pair Heatmap (E1 & E4) ---
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.15), sharey=True)
    for ax, batch in zip(axes, ["E1", "E4"]):
        sub = res_df[(res_df["regime"] == "patient_disjoint") & (res_df["task"] == "ALS") & (res_df["batch"] == batch)]
        piv = sub.pivot(index="method", columns="held_out", values="well_weighted_auc").loc[METHOD_ORDER]
        piv.index = [METHOD_DISPLAY[m] for m in METHOD_ORDER]
        piv.columns = [c.replace("Patient_", "").replace(" vs ", "\nvs ") for c in piv.columns]
        sns.heatmap(piv, annot=True, fmt=".2f", cmap="RdYlBu_r", vmin=0.35, vmax=1.00, center=0.65,
                    cbar=(batch == "E4"), cbar_kws={"label": "Equal-well-weighted AUC"},
                    ax=ax, linewidths=0.5, annot_kws={"size": 8.0})
        ax.set_title(f"Batch {batch}: Held-Out Patient Pair (6 LOPO splits)", fontsize=10.0, fontweight="bold")
        ax.set_xlabel("Held-out (CTRL donor vs. VCP patient)", fontsize=9.0)
        ax.set_ylabel("")
        ax.tick_params(axis="x", labelsize=8.0, rotation=0)
        ax.tick_params(axis="y", labelsize=8.2, rotation=0)
    plt.tight_layout()
    save_fig(fig, "fig2_als_patient_pairs_heatmap")

    # --- Fig 3: Cell-Line-Disjoint ALS Pair Distribution (E1, E3, E4) — Clone vs Patient ---
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.25), sharey=True)
    for ax, (regime, title) in zip(axes, [
        ("cell_line_disjoint", "Cell-Line-Disjoint ALS (sibling clone in train allowed)"),
        ("patient_disjoint", "Patient-Disjoint ALS (both sibling clones held out)"),
    ]):
        sub = res_df[(res_df["regime"] == regime) & (res_df["task"] == "ALS")].copy()
        batch_pal = {"E1": "#1f77b4", "E3": "#2ca02c", "E4": "#d62728"}
        hue_ord = ["E1", "E3", "E4"] if regime == "cell_line_disjoint" else ["E1", "E4"]
        sns.boxplot(data=sub, x="method", y="well_weighted_auc", order=METHOD_ORDER, ax=ax,
                    color="#e6eef8", showfliers=False)
        sns.stripplot(data=sub, x="method", y="well_weighted_auc", hue="batch",
                      hue_order=hue_ord, palette=batch_pal, order=METHOD_ORDER,
                      ax=ax, dodge=True, size=4.6, alpha=0.85)
        ax.axhline(0.5, color="gray", ls="--", lw=1.0)
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("Equal-Well-Weighted ROC-AUC" if regime == "cell_line_disjoint" else "", fontsize=9.5)
        ax.set_ylim(0.20, 1.04)
        ax.set_xticks(range(len(METHOD_ORDER)))
        ax.set_xticklabels([METHOD_SHORT[m] for m in METHOD_ORDER], fontsize=7.0)
        ax.grid(axis="y", alpha=0.25)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        if ax.get_legend() is not None:
            ax.get_legend().remove()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, [f"Batch {b}" for b in labels], loc="upper center", bbox_to_anchor=(0.5, 1.03),
               ncol=3, frameon=False, fontsize=9.2)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    save_fig(fig, "fig3_als_split_distributions")

    # --- Fig 4: Cross-Donor TIC High & TIC Low (Well-Disjoint vs Donor-Disjoint LOLO) ---
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.1), gridspec_kw={"width_ratios": [1.25, 1.0]})
    tic_cols = [
        ("TIC-H\nE1", well_df, "TIC high", "E1", "well"),
        ("TIC-H\nE1 (LOLO)", res_df, "TIC high", "E1", "patient_disjoint"),
        ("TIC-H\nE3", well_df, "TIC high", "E3", "well"),
        ("TIC-H\nE3 (LOLO)", res_df, "TIC high", "E3", "patient_disjoint"),
        ("TIC-H\nE4", well_df, "TIC high", "E4", "well"),
        ("TIC-H\nE4 (LOLO)", res_df, "TIC high", "E4", "patient_disjoint"),
        ("TIC-L\nE1 (LOLO)", res_df, "TIC low", "E1", "patient_disjoint"),
        ("TIC-L\nE4 (LOLO)", res_df, "TIC low", "E4", "patient_disjoint"),
    ]
    hm_tic = {}
    for lbl, src, task, b, reg in tic_cols:
        if reg == "well":
            s = src[(src["task"] == task) & (src["batch"] == b)]
        else:
            s = src[(src["regime"] == reg) & (src["task"] == task) & (src["batch"] == b)]
        hm_tic[lbl] = s.groupby("method")["well_weighted_auc"].mean()
    hm_tic_df = pd.DataFrame(hm_tic).loc[METHOD_ORDER]
    hm_tic_df.index = [METHOD_DISPLAY[m] for m in METHOD_ORDER]
    sns.heatmap(hm_tic_df, annot=True, fmt=".2f", cmap="RdYlBu_r", vmin=0.40, vmax=1.00, center=0.70,
                cbar_kws={"label": "Equal-well-weighted AUC"}, ax=axes[0], linewidths=0.5, annot_kws={"size": 7.6})
    axes[0].set_title("TIC: Well-Disjoint vs. Cross-Donor (3-fold LOLO)", fontsize=9.8, fontweight="bold")
    axes[0].set_xlabel(""); axes[0].set_ylabel("")
    axes[0].tick_params(axis="x", labelsize=7.2, rotation=22)
    axes[0].tick_params(axis="y", labelsize=8.0, rotation=0)

    # Right panel: Mean TIC-H (E1, E3, E4) Well vs Donor-disjoint bars
    tich_w = well_df[(well_df["task"] == "TIC high") & (well_df["batch"].isin(["E1", "E3", "E4"]))].groupby(["method", "batch"])["well_weighted_auc"].mean().groupby("method").mean()
    tich_d = res_df[(res_df["regime"] == "patient_disjoint") & (res_df["task"] == "TIC high") & (res_df["batch"].isin(["E1", "E3", "E4"]))].groupby(["method", "batch"])["well_weighted_auc"].mean().groupby("method").mean()
    ticl_w = well_df[(well_df["task"] == "TIC low") & (well_df["batch"].isin(["E1", "E4"]))].groupby(["method", "batch"])["well_weighted_auc"].mean().groupby("method").mean()
    ticl_d = res_df[(res_df["regime"] == "patient_disjoint") & (res_df["task"] == "TIC low") & (res_df["batch"].isin(["E1", "E4"]))].groupby(["method", "batch"])["well_weighted_auc"].mean().groupby("method").mean()

    bar_tic = pd.DataFrame({
        "TIC high\nWell-disjoint": tich_w,
        "TIC high\nDonor-disjoint": tich_d,
        "TIC low\nWell-disjoint": ticl_w,
        "TIC low\nDonor-disjoint": ticl_d,
    }).loc[METHOD_ORDER]
    xt = np.arange(4); wt = 0.092
    for i, m in enumerate(METHOD_ORDER):
        off = (i - (len(METHOD_ORDER) - 1) / 2) * wt
        axes[1].bar(xt + off, bar_tic.loc[m].values, width=wt, color=METHOD_COLORS[m], edgecolor="black", lw=0.45,
                    label=METHOD_DISPLAY[m])
    axes[1].axhline(0.5, color="gray", ls="--", lw=1.0)
    axes[1].set_xticks(xt); axes[1].set_xticklabels(bar_tic.columns, fontsize=8.0)
    axes[1].set_ylim(0.35, 1.03)
    axes[1].set_ylabel("Mean Equal-Well-Weighted AUC", fontsize=9.2)
    axes[1].set_title("TIC Summary (E1, E3, E4 / E1, E4)", fontsize=9.8, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].spines["top"].set_visible(False); axes[1].spines["right"].set_visible(False)
    axes[1].legend(frameon=False, fontsize=6.9, ncol=2, loc="upper right")
    plt.tight_layout()
    save_fig(fig, "fig4_tic_cross_donor")


def main():
    t0 = time.time()
    ann = load_annotations()
    ann["patient_id"] = ann["cell_line"].map(PATIENT_MAP)
    assert not ann["patient_id"].isna().any(), f"Unmapped cell lines: {ann[ann['patient_id'].isna()]['cell_line'].unique()}"

    # Load cached splits if available, only compute missing methods
    splits_csv = OUT_DIR / "cell_line_and_patient_disjoint_splits.csv"
    if splits_csv.is_file():
        cached_df = pd.read_csv(splits_csv)
        done_methods = set(cached_df["method"].unique())
        all_rows = cached_df.to_dict("records")
        print(f"Loaded cached splits for {len(done_methods)} methods: {sorted(done_methods)}", flush=True)
    else:
        done_methods = set()
        all_rows = []

    emb_dir = REPO_ROOT / "embeddings"
    for m in METHOD_ORDER:
        if m in done_methods:
            continue
        tm = time.time()
        if m == CN_NAME:
            X_raw = load_aligned_embedding(ann, CN_CSV, prefix="emb", min_var=0.0)
        elif m == "Pretrained ResNet50":
            X_raw = load_embedding(ann, "resnet50_pretrained", scale=False)
        elif m == "SI-SimCLR (ViT-S/8)":
            X_raw = load_embedding(ann, "vits_p8", scale=False)
        else:
            fname, pref, min_v = BASELINE_SPECS[m]
            X_raw = load_aligned_embedding(ann, emb_dir / fname, prefix=pref, min_var=min_v)
        m_rows = eval_splits_for_method(m, X_raw, ann)
        all_rows.extend(m_rows)
        print(f"Finished {m:22s} ({len(m_rows)} splits) in {time.time()-tm:.1f}s", flush=True)

    res_df = pd.DataFrame(all_rows)
    res_df.to_csv(splits_csv, index=False)

    # Load existing 3.1.C well-disjoint folds, and compute for any missing methods (e.g. ViT-S/8)
    well_csv = OUT_DIR / "well_disjoint_folds_all.csv"
    if well_csv.is_file():
        well_df = pd.read_csv(well_csv)
    else:
        well_df = pd.read_csv(REPO_ROOT / "results" / "representation_quality" / "convnext_pico" / "3_1_C_folds_with_convnext.csv")

    missing_well = [m for m in METHOD_ORDER if m not in set(well_df["method"].unique())]
    if missing_well:
        new_well_rows = []
        for m in missing_well:
            tm = time.time()
            if m == "SI-SimCLR (ViT-S/8)":
                X_raw = load_embedding(ann, "vits_p8", scale=False)
            elif m == "Pretrained ResNet50":
                X_raw = load_embedding(ann, "resnet50_pretrained", scale=False)
            elif m == CN_NAME:
                X_raw = load_aligned_embedding(ann, CN_CSV, prefix="emb", min_var=0.0)
            else:
                fname, pref, min_v = BASELINE_SPECS[m]
                X_raw = load_aligned_embedding(ann, emb_dir / fname, prefix=pref, min_var=min_v)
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
                        assert set(wells[tr]).isdisjoint(set(wells[te]))
                        if len(np.unique(y_bin[tr])) < 2 or len(np.unique(y_bin[te])) < 2:
                            continue
                        c_auc, ww_auc, _, wa_auc, _ = fit_and_score(
                            X_b[tr], y_str[tr], X_b[te], y_bin[te], wells[te], lines[te], info["pos_label"]
                        )
                        new_well_rows.append({
                            "method": m, "task": task_name, "batch": batch,
                            "model_seed": 0, "fold": fold_id, "n_splits": n_splits,
                            "n_wells_pos": int(w_pos), "n_wells_neg": int(w_neg),
                            "crop_auc": c_auc, "well_weighted_auc": ww_auc,
                            "well_avg_fold_auc": wa_auc,
                        })
            print(f"Computed well-disjoint folds for {m} in {time.time()-tm:.1f}s", flush=True)
        well_df = pd.concat([well_df, pd.DataFrame(new_well_rows)], ignore_index=True)
        well_df.to_csv(well_csv, index=False)

    # Save summary table
    summary_rows = []
    for task in ["ALS", "TIC high", "TIC low"]:
        for batch in ["E1", "E3", "E4"]:
            for m in METHOD_ORDER:
                w_sub = well_df[(well_df["task"] == task) & (well_df["batch"] == batch) & (well_df["method"] == m)]
                l_sub = res_df[(res_df["regime"] == "cell_line_disjoint") & (res_df["task"] == task) & (res_df["batch"] == batch) & (res_df["method"] == m)]
                p_sub = res_df[(res_df["regime"] == "patient_disjoint") & (res_df["task"] == task) & (res_df["batch"] == batch) & (res_df["method"] == m)]
                if w_sub.empty and l_sub.empty and p_sub.empty:
                    continue
                summary_rows.append({
                    "task": task, "batch": batch, "method": m,
                    "well_ww_mean": w_sub["well_weighted_auc"].mean() if not w_sub.empty else np.nan,
                    "line_ww_mean": l_sub["well_weighted_auc"].mean() if not l_sub.empty else np.nan,
                    "line_ww_sd":   l_sub["well_weighted_auc"].std() if not l_sub.empty else np.nan,
                    "patient_ww_mean": p_sub["well_weighted_auc"].mean() if not p_sub.empty else np.nan,
                    "patient_ww_sd":   p_sub["well_weighted_auc"].std() if not p_sub.empty else np.nan,
                    "patient_lw_mean": p_sub["line_weighted_auc"].mean() if not p_sub.empty else np.nan,
                })
    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(OUT_DIR / "summary_well_vs_clone_vs_patient.csv", index=False)

    # Print clear console tables
    print("\n================ ALS: WELL vs. CELL-LINE (CLONE) vs. PATIENT-DISJOINT ================")
    for batch in ["E1", "E3", "E4"]:
        sub = sum_df[(sum_df["task"] == "ALS") & (sum_df["batch"] == batch)].set_index("method").loc[METHOD_ORDER]
        print(f"\n--- ALS Batch {batch} ---")
        print(sub[["well_ww_mean", "line_ww_mean", "line_ww_sd", "patient_ww_mean", "patient_ww_sd"]].round(3).to_string())

    print("\n================ ALS MEAN ACROSS E1 & E4 (ALL 3 REGIMES SUPPORTED) ================")
    als_e14 = sum_df[(sum_df["task"] == "ALS") & (sum_df["batch"].isin(["E1", "E4"]))].groupby("method")[
        ["well_ww_mean", "line_ww_mean", "patient_ww_mean", "patient_lw_mean"]
    ].mean().loc[METHOD_ORDER]
    print(als_e14.round(3).to_string())

    print("\n================ PATIENT-DISJOINT ALS PAIR BREAKDOWN ================")
    for m in ["SI-SimCLR", CN_NAME, "SI-SimCLR (ViT-S/8)", "Pretrained ResNet50", "Pretrained ResNet18", "Handcrafted"]:
        sub = res_df[(res_df["regime"] == "patient_disjoint") & (res_df["task"] == "ALS") & (res_df["method"] == m)]
        print(f"\n--- {m} ---")
        print(sub.pivot(index="batch", columns="held_out", values="well_weighted_auc").round(3).to_string())

    print("\n================ TIC HIGH & TIC LOW: WELL vs. DONOR-DISJOINT (3-FOLD LOLO) ================")
    for task in ["TIC high", "TIC low"]:
        sub = sum_df[sum_df["task"] == task].pivot_table(index="method", columns="batch", values=["well_ww_mean", "patient_ww_mean"]).loc[METHOD_ORDER]
        print(f"\n--- {task} ---")
        print(sub.round(3).to_string())

    make_figures(res_df, well_df)
    print(f"\nDone in {time.time()-t0:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
