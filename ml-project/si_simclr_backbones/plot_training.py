#!/usr/bin/env python3
"""
Plot SI-SimCLR training curves (loss + LR schedule) for all runs under
results/si_simclr_backbones/.

Run from repo root:
    python experiments/si_simclr_backbones/plot_training.py
"""
from pathlib import Path
import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["pdf.fonttype"] = 42

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = REPO_ROOT / "results" / "si_simclr_backbones"


def plot_single_run(run_dir: Path):
    csv_path = run_dir / "losses_train.csv"
    if not csv_path.is_file():
        return None
    df = pd.read_csv(csv_path)
    if df.empty:
        return None

    cfg = {}
    cfg_path = run_dir / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text())

    epochs = df["epoch"] + 1
    backbone = cfg.get("backbone", run_dir.name)
    total_ep = cfg.get("epochs", int(epochs.max()))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Left: Contrastive Loss
    ax = axes[0]
    ax.plot(epochs, df["loss"], color="#1f77b4", lw=2, label="Train NT-Xent loss")
    if len(df) >= 5:
        smooth = df["loss"].rolling(window=5, min_periods=1).mean()
        ax.plot(epochs, smooth, color="#d62728", lw=1.5, ls="--", alpha=0.85, label="5-epoch MA")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("SimCLR NT-Xent Loss")
    ax.set_title(f"{run_dir.name} ({backbone}) — Loss [{len(df)}/{total_ep} ep]")
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False)

    # Right: Learning Rate Schedule
    ax = axes[1]
    ax.plot(epochs, df["lr"], color="#2ca02c", lw=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning Rate")
    ax.set_title("Learning Rate Schedule (Warmup + Cosine)")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(run_dir / f"training_curves.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return df


def plot_all():
    if not RUNS_DIR.is_dir():
        print(f"No runs directory found at {RUNS_DIR}")
        return

    loaded = {}
    for sub in sorted(RUNS_DIR.iterdir()):
        if not sub.is_dir() or sub.name.startswith("_"):
            continue
        df = plot_single_run(sub)
        if df is not None:
            loaded[sub.name] = df
            print(
                f"Plotted {sub.name}: {len(df)} epochs | "
                f"start={df['loss'].iloc[0]:.4f} -> latest={df['loss'].iloc[-1]:.4f} "
                f"(min={df['loss'].min():.4f})"
            )

    if not loaded:
        print("No losses_train.csv files found yet.")
        return

    # Combined loss comparison plot
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, df in loaded.items():
        ax.plot(df["epoch"] + 1, df["loss"], lw=2, label=f"{name} (min={df['loss'].min():.3f})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("SimCLR NT-Xent Loss")
    ax.set_title("SI-SimCLR Training Loss Comparison")
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(RUNS_DIR / f"loss_comparison.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved combined comparison to {RUNS_DIR / 'loss_comparison.png'}")


if __name__ == "__main__":
    plot_all()
