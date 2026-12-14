"""
Shared loader for configs/embeddings_registry.yml.

Usage:
    from utils.embeddings_registry import load_annotations, load_registry, load_embedding
    ann = load_annotations()
    X_raw = load_embedding(ann, "si_simclr", scale=False)
    X_scaled = load_embedding(ann, "convnext_pico", scale=True)
"""
import os
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REGISTRY = REPO_ROOT / "configs" / "embeddings_registry.yml"


def load_registry(registry_path: Path = DEFAULT_REGISTRY, only_enabled: bool = True) -> dict:
    with open(registry_path, "r") as f:
        cfg = yaml.safe_load(f)
    entries = cfg.get("embeddings", [])
    if only_enabled:
        entries = [e for e in entries if e.get("enabled", True)]
    return {"annotations": cfg.get("annotations", {}), "embeddings": entries}


def get_entry(key: str, registry_path: Path = DEFAULT_REGISTRY) -> dict:
    reg = load_registry(registry_path, only_enabled=False)
    for e in reg["embeddings"]:
        if e["key"] == key or e["display_name"] == key:
            return e
    valid = [e["key"] for e in reg["embeddings"]]
    raise KeyError(f"Embedding '{key}' not found in {registry_path}. Available keys: {valid}")


def load_annotations(registry_path: Path = DEFAULT_REGISTRY) -> pd.DataFrame:
    reg = load_registry(registry_path, only_enabled=False)
    ann_cfg = reg["annotations"]
    ann_path = REPO_ROOT / ann_cfg.get("path", "data/crop16_EF_2405.csv")
    df = pd.read_csv(ann_path)
    rename_map = {"well_row": "row", "well_col": "col", "well_id": "well", "img_id": "img_code"}
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns and v not in df.columns})
    df["file_name"] = df["img_code"].apply(lambda x: os.path.basename(str(x)).split(".")[0])
    df["mut_cond"] = df["mutation"].astype(str) + "_" + df["condition"].astype(str)

    for mut in ann_cfg.get("exclude_mutations", ["SOD1"]):
        df = df[df["mutation"] != mut]
    if ann_cfg.get("exclude_e1_bad_fov", True):
        df = df[~((df["experiment"] == "E1") & (df["well"] == 52) & (df["fov"] == 5))]

    df = df.reset_index(drop=True)
    df["well_uid"] = df["experiment"].astype(str) + "_" + df["plate"].astype(str) + "_" + df["well"].astype(str)
    return df


def load_embedding(
    ann: pd.DataFrame,
    key: str,
    scale: bool = False,
    registry_path: Path = DEFAULT_REGISTRY,
) -> np.ndarray:
    entry = get_entry(key, registry_path)
    path = REPO_ROOT / entry["path"]
    if not path.is_file():
        raise FileNotFoundError(f"Embedding file for '{key}' not found at {path}")

    if path.suffix in (".pickle", ".pkl"):
        with open(path, "rb") as f:
            X = np.asarray(pickle.load(f), dtype=np.float64)
        assert X.shape[0] == len(ann), f"Pickle row count {X.shape[0]} != annotations {len(ann)} for {key}"
    else:
        df = pd.read_csv(path, low_memory=False)
        name_col = next(c for c in ("file_name", "img_code", "path", "simple_code") if c in df.columns)
        df["file_name"] = df[name_col].apply(lambda x: os.path.basename(str(x)).split(".")[0])
        df = df.drop_duplicates("file_name").set_index("file_name").loc[ann["file_name"]].reset_index()
        assert df["file_name"].equals(ann["file_name"]), f"Row alignment mismatch for {key}"

        prefix = entry.get("feature_prefix", "emb")
        if prefix is not None:
            cols = [c for c in df.columns if c.startswith(prefix)]
        else:
            drop = {"file_name", "img_code", "path", "Unnamed: 0"}
            cols = [c for c in df.columns if c not in drop and pd.api.types.is_numeric_dtype(df[c])]
        X = df[cols].values.astype(np.float64)

    min_var = float(entry.get("min_variance", 0.0) or 0.0)
    X = X[:, X.var(axis=0) > min_var]
    assert not np.isnan(X).any(), f"NaNs found in embedding '{key}'"
    if scale:
        X = StandardScaler().fit_transform(X)
    return X


def load_all_enabled(
    ann: pd.DataFrame,
    scale: bool = False,
    roles=None,
    registry_path: Path = DEFAULT_REGISTRY,
) -> dict:
    """Returns {display_name: np.ndarray} for all enabled entries (optionally filtered by role)."""
    reg = load_registry(registry_path, only_enabled=True)
    out = {}
    for entry in reg["embeddings"]:
        if roles is not None and entry.get("role") not in roles:
            continue
        out[entry["display_name"]] = load_embedding(ann, entry["key"], scale=scale, registry_path=registry_path)
    return out


def get_palette(registry_path: Path = DEFAULT_REGISTRY) -> dict:
    reg = load_registry(registry_path, only_enabled=False)
    return {e["display_name"]: e.get("color", "#888888") for e in reg["embeddings"]}
