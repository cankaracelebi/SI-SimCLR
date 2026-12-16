#!/usr/bin/env python3
"""Batch ARI of every encoder with one fixed UMAP (k=15, min_dist=0.1) + K-means (K=4), mean over seeds 0-2.
Writes results/representation_quality/batch_ari_fixed_k15.csv."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from umap import UMAP

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from utils.embeddings_registry import load_annotations, load_embedding  # noqa: E402

REGISTRY_KEYS = ["handcrafted", "resnet18_pretrained", "resnet50_pretrained", "standard_simclr", "unidino",
                 "cellpaint_ssl", "si_simclr"]
CHECK_FILE = REPO / "embeddings" / "SI_SimCLR_tau_sweep_convnext_pico_tau0p1_s42.csv"  # pairing-run baseline
SEEDS = (0, 1, 2)


def batch_ari(X, batches, seed):
    Y = UMAP(n_neighbors=15, min_dist=0.1, random_state=seed).fit_transform(X)
    pred = KMeans(n_clusters=4, n_init=10, random_state=seed).fit_predict(Y)
    return float(adjusted_rand_score(batches, pred))


def load_check(ann):
    df = pd.read_csv(CHECK_FILE)
    df["file_name"] = df["file_name"].astype(str).str.split(".").str[0]
    df = df.drop_duplicates("file_name").set_index("file_name").loc[ann["file_name"]].reset_index()
    return StandardScaler().fit_transform(df[[c for c in df.columns if c.startswith("emb")]].values.astype(np.float64))


def main():
    ann = load_annotations()
    batches = ann["experiment"].values
    models = {k: load_embedding(ann, k, scale=True) for k in REGISTRY_KEYS}
    models["convnext_adjacent_check"] = load_check(ann)
    jobs = [(name, s) for name in models for s in SEEDS]
    aris = Parallel(n_jobs=4)(delayed(batch_ari)(models[n], batches, s) for n, s in jobs)
    df = pd.DataFrame([{"model": n, "seed": s, "batch_ari": a} for (n, s), a in zip(jobs, aris)])
    out = df.groupby("model")["batch_ari"].agg(["mean", "std"]).reset_index()
    path = REPO / "results" / "representation_quality" / "batch_ari_fixed_k15.csv"
    out.to_csv(path, index=False)
    print(out.round(3).to_string(index=False))
    print("saved", path)


if __name__ == "__main__":
    main()
