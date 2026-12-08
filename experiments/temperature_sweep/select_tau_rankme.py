#!/usr/bin/env python3
"""
Section A: Unsupervised Contrastive Temperature Selection via RankMe (Effective Rank).

Implements Garrido et al. (ICML 2023) effective rank on actual downstream encoder
embeddings Z_tau (before the projection head), with:
  - Identical preprocessing (raw encoder embeddings by default; NO StandardScaler)
  - Well-balanced sampling with fixed equal sample size N* per batch across all tau
  - Per-batch (E1..E4) and aggregate mean effective rank reporting
  - Pre-specified tie-breaking rule locked BEFORE any biological evaluation

Usage (from repo root):
  # Auto-discover embeddings/SI_SimCLR_tau_sweep_<backbone>_tau*.csv:
  python experiments/temperature_rankme/select_tau_rankme.py

  # Or pass explicit tau=csv pairs:
  python experiments/temperature_rankme/select_tau_rankme.py \
    --inputs 0.05=embeddings/SI_SimCLR_tau_sweep_resnet18_cifar_tau0p05_s42.csv \
             0.1=embeddings/SI_SimCLR_tau_sweep_resnet18_cifar_tau0p1_s42.csv \
             0.2=embeddings/SI_SimCLR_tau_sweep_resnet18_cifar_tau0p2_s42.csv \
             0.5=embeddings/SI_SimCLR_tau_sweep_resnet18_cifar_tau0p5_s42.csv \
             1.0=embeddings/SI_SimCLR_tau_sweep_resnet18_cifar_tau1p0_s42.csv
"""
import argparse
import glob
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["pdf.fonttype"] = 42

REPO_ROOT = Path(__file__).resolve().parents[2]


def compute_rankme(Z: np.ndarray, center: bool = False, eps: float = 0.0) -> float:
    """
    Effective rank R(Z) = exp(-sum_j q_j log q_j), q_j = sigma_j / sum_l sigma_l,
    using 0 log 0 = 0 (or optional fixed eps safeguard).
    """
    Z = np.asarray(Z, dtype=np.float64)
    if center:
        Z = Z - Z.mean(axis=0, keepdims=True)
    s = np.linalg.svd(Z, compute_uv=False)
    total = float(s.sum())
    if total <= 0.0:
        return 1.0
    q = s / total
    if eps > 0.0:
        q = q + eps
        q = q / q.sum()
    else:
        q = q[q > 0.0]
    return float(np.exp(-np.sum(q * np.log(q))))


def build_well_balanced_indices(ann: pd.DataFrame, n_per_batch: int = 1000, seeds=(0, 1, 2, 3, 4)):
    """
    Sample exactly n_per_batch cells per batch with balanced counts across (plate, well).
    Uses ONLY technical plate/well metadata (zero biological labels).
    """
    idx_map = {}
    for batch in sorted(ann["experiment"].unique()):
        sub = ann[ann["experiment"] == batch]
        wells = list(sub.groupby(["plate", "well"]).groups.items())
        n_w = len(wells)
        min_well = min(len(rows) for _, rows in wells)
        base, rem = divmod(n_per_batch, n_w)
        assert base + (1 if rem > 0 else 0) <= min_well, (
            f"Batch {batch}: requested {base+1}/well exceeds smallest well ({min_well})"
        )
        for seed in seeds:
            rng = np.random.RandomState(seed)
            chosen = []
            for rank, w_idx in enumerate(rng.permutation(n_w)):
                _, w_rows = wells[w_idx]
                k = base + (1 if rank < rem else 0)
                chosen.extend(rng.choice(w_rows.values, size=k, replace=False))
            idx_map[(batch, seed)] = np.asarray(chosen)
    return idx_map


def load_annotations(ann_path: Path) -> pd.DataFrame:
    ann = pd.read_csv(ann_path)
    rename_map = {"well_row": "row", "well_col": "col", "well_id": "well", "img_id": "img_code"}
    ann = ann.rename(columns={k: v for k, v in rename_map.items() if k in ann.columns and v not in ann.columns})
    ann["file_name"] = ann["img_code"].apply(lambda x: os.path.basename(str(x)).split(".")[0])
    ann = ann[~((ann["fov"] == 5) & (ann["well"] == 52) & (ann["experiment"] == "E1"))]
    ann = ann[ann["mutation"] != "SOD1"].reset_index(drop=True)
    return ann


def load_aligned_raw_embeddings(ann: pd.DataFrame, csv_path: Path) -> np.ndarray:
    df = pd.read_csv(csv_path, low_memory=False)
    for col in ("img_code", "path"):
        if col in df.columns and "file_name" not in df.columns:
            df["file_name"] = df[col].apply(lambda x: os.path.basename(str(x)).split(".")[0])
    df = df.drop_duplicates("file_name")
    df = pd.merge(ann[["file_name"]], df, on="file_name", how="inner")
    assert df["file_name"].tolist() == ann["file_name"].tolist(), f"Alignment mismatch in {csv_path}"
    Z = df[[c for c in df.columns if c.startswith("emb")]].values.astype(np.float64)
    assert not np.isnan(Z).any(), f"NaNs found in {csv_path}"
    return Z


def discover_tau_files(pattern: str):
    """Auto-parse tau values from filenames like SI_SimCLR_tau_sweep_resnet18_cifar_tau0p1_s42.csv."""
    found = []
    for path_str in sorted(glob.glob(pattern)):
        m = re.search(r"tau([0-9]+p[0-9]+|[0-9]+)", os.path.basename(path_str))
        if m:
            tau = float(m.group(1).replace("p", "."))
            s_m = re.search(r"_s([0-9]+)", os.path.basename(path_str))
            train_seed = int(s_m.group(1)) if s_m else 0
            found.append((tau, train_seed, Path(path_str)))
    return found


def select_temperature(agg_df: pd.DataFrame, tie_rel_tol: float = 0.01):
    """
    Pre-specified selection + tie-breaking rule:
      1. Find max mean RankMe across batches (and training seeds if multiple).
      2. Candidates within tie_rel_tol (default 1%) of the maximum are tied.
      3. Break ties by highest worst-batch RankMe (min_batch_rankme), then smallest tau.
    """
    max_r = agg_df["mean_rankme"].max()
    tied = agg_df[agg_df["mean_rankme"] >= max_r * (1.0 - tie_rel_tol)].copy()
    tied = tied.sort_values(by=["min_batch_rankme", "tau"], ascending=[False, True])
    return tied.iloc[0], len(tied) > 1


def main():
    parser = argparse.ArgumentParser(description="Unsupervised RankMe temperature selection")
    parser.add_argument("--annotations", type=str, default=str(REPO_ROOT / "data" / "annotations_processed_crops.csv"))
    parser.add_argument("--pattern", type=str, default=str(REPO_ROOT / "embeddings" / "SI_SimCLR_tau_sweep_*.csv"))
    parser.add_argument("--inputs", nargs="+", default=None, help="Explicit tau=path/to/emb.csv entries")
    parser.add_argument("--n-per-batch", type=int, default=1000)
    parser.add_argument("--n-sample-seeds", type=int, default=5)
    parser.add_argument("--center", action="store_true", help="Mean-center Z before SVD (default: raw encoder embeddings)")
    parser.add_argument("--tie-rel-tol", type=float, default=0.01, help="Pre-specified relative tie tolerance (default: 1%)")
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "results" / "temperature_rankme"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    entries = []
    if args.inputs:
        for item in args.inputs:
            tau_str, path_str = item.split("=", 1)
            entries.append((float(tau_str), 0, Path(path_str)))
    else:
        entries = discover_tau_files(args.pattern)

    if not entries:
        raise FileNotFoundError(f"No temperature-sweep embedding CSVs found matching: {args.pattern}")

    ann = load_annotations(Path(args.annotations))
    sample_seeds = tuple(range(args.n_sample_seeds))
    idx_map = build_well_balanced_indices(ann, n_per_batch=args.n_per_batch, seeds=sample_seeds)
    batches = sorted(ann["experiment"].unique())

    per_batch_rows = []
    for tau, train_seed, csv_path in sorted(entries):
        Z = load_aligned_raw_embeddings(ann, csv_path)
        for batch in batches:
            vals = [compute_rankme(Z[idx_map[(batch, s)]], center=args.center) for s in sample_seeds]
            per_batch_rows.append({
                "tau": tau,
                "train_seed": train_seed,
                "batch": batch,
                "n_samples": args.n_per_batch,
                "dim": Z.shape[1],
                "rankme_mean": float(np.mean(vals)),
                "rankme_std": float(np.std(vals)),
                "file": csv_path.name,
            })

    per_batch_df = pd.DataFrame(per_batch_rows)
    per_batch_df.to_csv(out_dir / "rankme_per_batch.csv", index=False)

    # Aggregate across batches (and training seeds if available)
    agg_df = (
        per_batch_df.groupby("tau")
        .agg(
            mean_rankme=("rankme_mean", "mean"),
            std_across_batches=("rankme_mean", "std"),
            min_batch_rankme=("rankme_mean", "min"),
            max_batch_rankme=("rankme_mean", "max"),
            n_runs=("train_seed", "nunique"),
        )
        .reset_index()
        .sort_values("tau")
    )
    agg_df.to_csv(out_dir / "rankme_aggregate.csv", index=False)

    winner, was_tie = select_temperature(agg_df, tie_rel_tol=args.tie_rel_tol)

    print("\n=== Per-Batch Well-Balanced RankMe (N*={}, center={}) ===".format(args.n_per_batch, args.center))
    print(per_batch_df.pivot_table(index="tau", columns="batch", values="rankme_mean").round(2).to_string())
    print("\n=== Aggregate RankMe Across Batches ===")
    print(agg_df.round(2).to_string(index=False))
    print(f"\nSelected tau* = {winner['tau']} (mean RankMe = {winner['mean_rankme']:.2f}, tie_rule_triggered={was_tie})")
    print("Retrospective label-selected comparator from paper: tau = 0.1")

    # Plot RankMe vs tau (per-batch + aggregate mean)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for batch in batches:
        sub = per_batch_df[per_batch_df["batch"] == batch].groupby("tau")["rankme_mean"].mean()
        ax.plot(sub.index, sub.values, marker="o", alpha=0.65, lw=1.5, label=batch)
    ax.plot(agg_df["tau"], agg_df["mean_rankme"], color="black", marker="s", lw=2.5, markersize=7, label="Mean (E1–E4)")
    ax.axvline(winner["tau"], color="#1f77b4", ls="--", lw=1.5, label=f"RankMe selected (τ*={winner['tau']})")
    ax.axvline(0.1, color="#d62728", ls=":", lw=1.5, label="Paper label-selected (τ=0.1)")
    ax.set_xscale("log")
    ax.set_xticks(agg_df["tau"])
    ax.set_xticklabels([str(t) for t in agg_df["tau"]])
    ax.set_xlabel("Contrastive Temperature τ (log scale)")
    ax.set_ylabel("Effective Rank R(Z_τ) [RankMe]")
    ax.set_title(f"Unsupervised Temperature Selection via RankMe (N*={args.n_per_batch}/batch)")
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"rankme_vs_tau.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved tables and figure to {out_dir}")


if __name__ == "__main__":
    main()
