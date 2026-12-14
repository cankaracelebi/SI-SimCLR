#!/usr/bin/env python3
"""
One-command figure generator for Fig 2B (Batch ARI), Fig 2C (ALS:TIC ARI),
and (optionally) the supplementary backbone batch-effect & training figures.

Script equivalent of experiments/resnet50/fig2bc_ari_plot.ipynb, runnable
headlessly without Jupyter.

Usage (from repo root):
    python experiments/resnet50/generate_figs.py
    python experiments/resnet50/generate_figs.py --only ari
    python experiments/resnet50/generate_figs.py --annotations annotations_processed_crops
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = next(
    c for c in [SCRIPT_DIR, *SCRIPT_DIR.parents]
    if (c / "utils").is_dir() and (c / "configs").is_dir()
)
sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import yaml

from utils.config import load_env_paths
from utils.mypalette import day_palette, pairing_strategy_palette

plt.rcParams["pdf.fonttype"] = 42

ORDER = [
    "Hand-\ncrafted",
    "uniDINO",
    "CellPaint\nSSL",
    "Pretrained\nViT-S",
    "Pretrained\nResNet18",
    "Pretrained\nResNet50",
    "SimCLR",
    "SI\nSimCLR",
    "SI-SimCLR\nConvNeXt",
    "SI-SimCLR\nViT-S/8",
]

NEW_MODELS = {
    "Pretrained\nViT-S",
    "Pretrained\nResNet50",
    "SI-SimCLR\nConvNeXt",
    "SI-SimCLR\nViT-S/8",
}

MODEL_PALETTE = {
    "Hand-\ncrafted": pairing_strategy_palette["Hand-crafted"],
    "Pretrained\nResNet18": pairing_strategy_palette["Pretrained\nResNet18"],
    "Pretrained\nResNet50": "#a8467f",
    "Pretrained\nViT-S": "#f0b6d4",
    "SimCLR": pairing_strategy_palette["Standard SimCLR"],
    "uniDINO": pairing_strategy_palette["uniDINO"],
    "CellPaint\nSSL": pairing_strategy_palette["CellPaint SSL"],
    "SI\nSimCLR": pairing_strategy_palette["SI SimCLR"],
    "SI-SimCLR\nConvNeXt": "#1f77b4",
    "SI-SimCLR\nViT-S/8": "#ff7f0e",
}

NAME_NORMALIZE = {
    "hand-crafted": "Hand-\ncrafted",
    "CellPaint SSL": "CellPaint\nSSL",
    "Standard\nSimCLR": "SimCLR",
    "Augmented\nSimCLR": "SI\nSimCLR",
}


def load_ari(analysis_root: str, results_subdir: str, annotations: str) -> pd.DataFrame | None:
    yaml_path = Path(analysis_root) / results_subdir / annotations / "best_umap_kmeans_ari.yaml"
    if not yaml_path.is_file():
        print(f"[Skip] Missing {yaml_path}")
        return None
    with open(yaml_path, "r") as f:
        data = yaml.safe_load(f) or {}

    rows = []
    for model_name, experiments in data.items():
        for exp_id, metrics in experiments.items():
            row = {"Model": model_name, "Batch": exp_id}
            row.update(metrics)
            rows.append(row)

    df = pd.DataFrame(rows)
    df["Model"] = df["Model"].replace(NAME_NORMALIZE)
    return df


def highlight_new_models(ax):
    for label in ax.get_xticklabels():
        if label.get_text() in NEW_MODELS:
            label.set_color("red")


def plot_fig2b_batch_ari(df_batch: pd.DataFrame, fig_dir: Path):
    present = [m for m in ORDER if m in set(df_batch["Model"])]
    extra = [m for m in df_batch["Model"].unique() if m not in present]
    order = present + extra
    colors = [MODEL_PALETTE.get(m, "#888888") for m in order]

    piv = df_batch.pivot(index="Model", columns="Batch", values="ari").loc[order]
    print("\n=== Fig 2B: Batch ARI (lower = less batch effect) ===")
    print(piv.round(3).to_string())

    fig, ax = plt.subplots(1, 1, figsize=(max(8.5, 1.05 * len(order)), 6))
    sns.barplot(x="Model", y="ari", hue="Model", data=df_batch, ax=ax, order=order, hue_order=order, palette=colors, legend=False, edgecolor="black", linewidth=0.6)
    for i, m in enumerate(order):
        val = float(piv.loc[m, "all"])
        ax.text(i, val + 0.006, f"{val:.3f}", ha="center", va="bottom", fontsize=9)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.set_xlabel("")
    ax.set_ylabel("ARI")
    ax.set_ylim(0, float(piv["all"].max()) * 1.15)
    highlight_new_models(ax)
    ax.set_title("Batch ARI (Fig 2B)")

    for ext, dpi in (("pdf", 300), ("png", 200)):
        out = fig_dir / f"batch_ARI.{ext}"
        fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {fig_dir / 'batch_ARI.pdf'} and .png")


def plot_fig2c_als_tic_ari(df_als: pd.DataFrame, fig_dir: Path):
    present = [m for m in ORDER if m in set(df_als["Model"])]
    extra = [m for m in df_als["Model"].unique() if m not in present]
    order = present + extra
    colors = [MODEL_PALETTE.get(m, "#888888") for m in order]

    piv = df_als.pivot(index="Model", columns="Batch", values="ari").loc[order]
    piv["Mean"] = piv.mean(axis=1)
    print("\n=== Fig 2C: ALS:TIC ARI per batch (higher = better biological clustering) ===")
    print(piv.round(3).to_string())

    fig, ax = plt.subplots(1, 1, figsize=(max(8.5, 1.05 * len(order)), 6))
    sns.boxplot(x="Model", y="ari", hue="Model", data=df_als, ax=ax, order=order, hue_order=order, palette=colors, legend=False, showfliers=False)
    sns.stripplot(
        x="Model", y="ari", data=df_als, ax=ax, palette=day_palette, dodge=False,
        marker="o", alpha=1, hue="Batch", edgecolor="black", linewidth=0.5, size=8, order=order,
    )
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.set_xlabel("")
    ax.set_ylabel("ARI")
    highlight_new_models(ax)
    ax.legend(title="Batch", bbox_to_anchor=(1.01, 1), loc="upper left", frameon=False)
    ax.set_title("ALS:TIC ARI (Fig 2C)")

    for ext, dpi in (("pdf", 300), ("png", 200)):
        out = fig_dir / f"ALS_TIC_ARI.{ext}"
        fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {fig_dir / 'ALS_TIC_ARI.pdf'} and .png")


def run_aux_script(rel_path: str):
    script = REPO_ROOT / rel_path
    if not script.is_file():
        print(f"[Skip] Missing helper script: {script}")
        return
    print(f"\n--- Running {rel_path} ---")
    subprocess.run([sys.executable, str(script)], cwd=str(REPO_ROOT), check=True)


def main():
    parser = argparse.ArgumentParser(description="Generate Fig 2B/2C ARI and supplementary backbone figures")
    parser.add_argument("--annotations", type=str, default="annotations_processed_crops",
                        help="Annotation subfolder name under results/analysis/ARI_UMAP*/")
    parser.add_argument("--only", nargs="+", choices=["ari", "batch_overview", "training"], default=["ari", "batch_overview", "training"],
                        help="Which figure groups to generate (default: all)")
    args = parser.parse_args()

    env_yml = REPO_ROOT / "configs" / "env.yml"
    if env_yml.is_file():
        env_paths = load_env_paths(str(env_yml))
        analysis_root = env_paths["analysis_results_root_dir"]
    else:
        analysis_root = str(REPO_ROOT / "results" / "analysis")

    fig_dir = Path(analysis_root) / "ARI_figures" / args.annotations
    fig_dir.mkdir(parents=True, exist_ok=True)

    if "ari" in args.only:
        df_batch = load_ari(analysis_root, "ARI_UMAP_batch", args.annotations)
        if df_batch is not None:
            plot_fig2b_batch_ari(df_batch, fig_dir)

        df_als = load_ari(analysis_root, "ARI_UMAP", args.annotations)
        if df_als is not None:
            plot_fig2c_als_tic_ari(df_als, fig_dir)

    if "batch_overview" in args.only:
        if (REPO_ROOT / "results" / "si_simclr_backbones" / "eval" / "fig2b_batch_ari.csv").is_file():
            run_aux_script("experiments/si_simclr_backbones/plot_batch_ari.py")
            run_aux_script("experiments/si_simclr_backbones/plot_batch_effects.py")

    if "training" in args.only:
        run_aux_script("experiments/si_simclr_backbones/plot_training.py")

    print("\n=== ALL REQUESTED FIGURES GENERATED ===")


if __name__ == "__main__":
    main()
