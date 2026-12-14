#!/usr/bin/env python3
"""
Quantitative analysis of Section 3.3 Partial-OT accessibility graphs across batches (E1, E4, E2, E3).

Computes:
  1. The 4 paper node metrics (2_graph_metrics.py):
       - Net flow (out_flow - in_flow) & self-retention (1 - alpha)
       - Outgoing & incoming generalized entropy (H_out, H_in)
       - Shortest-path betweenness centrality (edge cost = 1 / P_ij)
  2. Condition-to-Condition OT transition flow matrices (mut_cond x mut_cond)
  3. Same-genotype vs cross-genotype transition mass share vs degree-matched/uniform null
  4. Cross-batch correlation of shared 4-condition flow matrices

Saves CSVs and publication-ready PDF/PNG figures into results/section_3_3/si_simclr_spectral_a/.
"""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import sparse
from scipy.sparse.linalg import eigsh
from scipy.stats import spearmanr, pearsonr
from sklearn.cluster import KMeans
from umap import UMAP

from utils.embeddings_registry import load_annotations, load_embedding
from utils.mypalette import palette_mutcond

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

OUT_DIR = REPO_ROOT / "results" / "section_3_3" / "si_simclr_spectral_a"
BATCH_ORDER = ["E1", "E4", "E2", "E3"]
COND_ORDER_6 = [
    "CTRL_untreated", "CTRL_A1 low", "CTRL_A1 high",
    "VCP_untreated", "VCP_A1 low", "VCP_A1 high",
]
COND_ORDER_4 = [
    "CTRL_untreated", "CTRL_A1 high",
    "VCP_untreated", "VCP_A1 high",
]
COND_SHORT = {
    "CTRL_untreated": "CTRL\nUT",
    "CTRL_A1 low": "CTRL\nA1-L",
    "CTRL_A1 high": "CTRL\nA1-H",
    "VCP_untreated": "VCP\nUT",
    "VCP_A1 low": "VCP\nA1-L",
    "VCP_A1 high": "VCP\nA1-H",
}


def normalized_laplacian_eigvecs(A_csr, k_max: int):
    deg = np.asarray(A_csr.sum(axis=1)).ravel()
    inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    D = sparse.diags(inv_sqrt)
    M = (D @ A_csr @ D).tocsr()
    vals, vecs = eigsh(M, k=k_max, which="LA")
    order = np.argsort(vals)[::-1]
    return 1.0 - vals[order], vecs[:, order]


def reconstruct_spectral_a_labels(X_b: np.ndarray, K: int, k_umap: int = 15, min_dist: float = 0.1, seed: int = 0):
    reducer = UMAP(n_neighbors=k_umap, min_dist=min_dist, n_components=2, random_state=seed)
    reducer.fit(X_b)
    A = reducer.graph_.tocsr().astype(np.float64)
    A.setdiag(0.0)
    A.eliminate_zeros()
    _, eigvecs = normalized_laplacian_eigvecs(A, k_max=max(16, K + 2))
    U = eigvecs[:, :K].copy()
    U = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
    return KMeans(n_clusters=K, n_init=20, random_state=seed).fit_predict(U) + 1


def generalized_entropy(P: np.ndarray) -> np.ndarray:
    K = P.shape[0]
    eps = 1e-15
    u = 1.0 / (K - 1)
    H = np.zeros(K)
    for i in range(K):
        w = np.delete(P[i, :], i)  # exclude self-loop
        w = np.clip(w, eps, None)
        H[i] = -np.sum(w * np.log(w / u) - w + u)
    return H


def compute_paper_graph_metrics(P_full: np.ndarray) -> pd.DataFrame:
    K = P_full.shape[0]
    self_ret = np.diag(P_full).copy()
    P = P_full.copy()
    np.fill_diagonal(P, 0.0)

    out_flow = P.sum(axis=1)
    in_flow = P.sum(axis=0)
    net_flow = out_flow - in_flow

    H_out = generalized_entropy(P)
    H_in = generalized_entropy(P.T)

    G = nx.DiGraph()
    for i in range(K):
        for j in range(K):
            if i != j and P[i, j] > 0:
                G.add_edge(i, j, weight=1.0 / P[i, j])
    bc_dict = nx.betweenness_centrality(G, weight="weight", normalized=True)
    betweenness = np.array([bc_dict.get(i, 0.0) for i in range(K)])

    return pd.DataFrame({
        "substate": np.arange(1, K + 1),
        "self_retention": self_ret,
        "out_flow": out_flow,
        "in_flow": in_flow,
        "net_flow": net_flow,
        "gen_entropy_out": H_out,
        "gen_entropy_in": H_in,
        "betweenness": betweenness,
    })


def main():
    ann = load_annotations()
    X_all = load_embedding(ann, "si_simclr", scale=True)

    all_node_rows = []
    geno_rows = []
    cond_flows = {}
    cond_flows_4 = {}

    for b in BATCH_ORDER:
        P_df = pd.read_csv(OUT_DIR / b / "transition_matrix.csv", index_col=0)
        T_df = pd.read_csv(OUT_DIR / b / "transported_masses.csv", index_col=0)
        comp_df = pd.read_csv(OUT_DIR / f"3_3_A_{b}_substate_composition.csv")
        K = P_df.shape[0]

        # Reconstruct labels and verify exact match with saved composition table
        mask = (ann["experiment"] == b).values
        df_b = ann.loc[mask].reset_index(drop=True)
        labels = reconstruct_spectral_a_labels(X_all[mask], K=K)
        counts_rec = pd.Series(labels).value_counts().sort_index().values
        counts_ref = comp_df.sort_values("substate")["n_cells"].values
        assert np.array_equal(counts_rec, counts_ref), (
            f"Label reconstruction mismatch in {b}: {counts_rec} vs {counts_ref}"
        )
        df_b["substate"] = labels

        # Paper graph metrics
        gm = compute_paper_graph_metrics(P_df.values.astype(np.float64))
        gm = gm.merge(comp_df, on="substate", how="left")
        gm["batch"] = b
        gm["dom_mut_cond"] = gm["top_mut_cond"].str.split(" \\(").str[0]
        gm["dom_genotype"] = gm["dom_mut_cond"].str.split("_").str[0]
        gm["dom_treatment"] = gm["dom_mut_cond"].str.split("_").str[1]
        all_node_rows.append(gm)

        # Exact substate x mut_cond composition W (rows sum to 1)
        present_conds = [c for c in COND_ORDER_6 if c in df_b["mut_cond"].unique()]
        ct = pd.crosstab(df_b["substate"], df_b["mut_cond"]).reindex(index=np.arange(1, K + 1), columns=present_conds, fill_value=0)
        W = ct.div(ct.sum(axis=1), axis=0).values  # (K, C)

        # Off-diagonal transition probability matrix P_off
        P_off = P_df.values.astype(np.float64).copy()
        np.fill_diagonal(P_off, 0.0)

        # Soft condition-to-condition flow: weighted by substate size (or uniform per substate)
        # Here we weight source substate i by its cell count fraction pi_i so it reflects true population flow
        pi = ct.sum(axis=1).values.astype(np.float64)
        pi = pi / pi.sum()
        # F[c1, c2] = sum_{i != j} (pi_i * W_{i, c1}) * P_off_{i, j} * W_{j, c2}
        F_raw = (W * pi[:, None]).T @ P_off @ W
        F_row = F_raw / np.maximum(F_raw.sum(axis=1, keepdims=True), 1e-12)
        F_df = pd.DataFrame(F_row, index=present_conds, columns=present_conds)
        F_df.to_csv(OUT_DIR / b / "condition_flow_matrix.csv")
        cond_flows[b] = F_df

        # Shared 4-condition submatrix (renormalized over the 4 shared conditions for cross-batch comparison)
        F4_raw = pd.DataFrame(F_raw, index=present_conds, columns=present_conds).loc[COND_ORDER_4, COND_ORDER_4]
        F4_row = F4_raw.div(F4_raw.sum(axis=1), axis=0)
        cond_flows_4[b] = F4_row

        # Genotype homophily on off-diagonal OT mass (using dominant genotype per substate AND soft genotype)
        dom_g = gm.sort_values("substate")["dom_genotype"].values
        total_p = P_off.sum()
        same_dom = sum(P_off[i, j] for i in range(K) for j in range(K) if i != j and dom_g[i] == dom_g[j]) / total_p
        # Chance baseline: fraction of ordered distinct pairs (i != j) with same dominant genotype
        n_ctrl = int((dom_g == "CTRL").sum())
        n_vcp = int((dom_g == "VCP").sum())
        chance_dom = (n_ctrl * (n_ctrl - 1) + n_vcp * (n_vcp - 1)) / (K * (K - 1))

        # Soft genotype homophily (CTRL vs VCP)
        W_geno = pd.crosstab(df_b["substate"], df_b["mutation"]).reindex(index=np.arange(1, K + 1), columns=["CTRL", "VCP"], fill_value=0)
        Wg = W_geno.div(W_geno.sum(axis=1), axis=0).values
        Fg = (Wg * pi[:, None]).T @ P_off @ Wg
        same_soft = float(np.trace(Fg) / Fg.sum())
        g_frac = df_b["mutation"].value_counts(normalize=True)
        chance_soft = float(g_frac.get("CTRL", 0.0) ** 2 + g_frac.get("VCP", 0.0) ** 2)

        # Edge sparsity of transported_masses (matching paper's 1_partial_OT_embeddings.py)
        T_vals = T_df.values.copy()
        np.fill_diagonal(T_vals, 0.0)
        sparsity = float((T_vals == 0).sum() - K) / (K * (K - 1))

        geno_rows.append({
            "batch": b, "K": K,
            "n_ctrl_substates": n_ctrl, "n_vcp_substates": n_vcp,
            "same_geno_dom_share": round(same_dom, 3),
            "chance_dom_share": round(chance_dom, 3),
            "same_geno_soft_share": round(same_soft, 3),
            "chance_soft_share": round(chance_soft, 3),
            "ot_sparsity": round(sparsity, 3),
        })

    nodes_df = pd.concat(all_node_rows, ignore_index=True)
    nodes_df.to_csv(OUT_DIR / "3_3_B_node_metrics_all_batches.csv", index=False)
    geno_df = pd.DataFrame(geno_rows)
    geno_df.to_csv(OUT_DIR / "3_3_B_genotype_flow_summary.csv", index=False)

    # Print comprehensive numeric summary
    print("\n================ 3.3.B GENOTYPE HOMOPHILY & OT SPARSITY ================")
    print(geno_df.to_string(index=False))

    print("\n================ 3.3.B TOP BRIDGES (BETWEENNESS) & HUBS (IN-FLOW / NET-FLOW) PER BATCH ================")
    for b in BATCH_ORDER:
        sub = nodes_df[nodes_df["batch"] == b].copy()
        top_bc = sub.sort_values("betweenness", ascending=False).head(3)
        top_sink = sub.sort_values("net_flow", ascending=True).head(3)
        print(f"\n--- {b} (K={len(sub)}) ---")
        print("  Top Bridges (Betweenness):")
        for _, r in top_bc.iterrows():
            print(f"    S{int(r['substate']):2d} ({r['top_mut_cond']:22s}) | BC={r['betweenness']:.3f}, NetFlow={r['net_flow']:+.3f}, H_out={r['gen_entropy_out']:.3f}, self={r['self_retention']:.2f}")
        print("  Top Hubs / Attractors (Most negative Net Flow):")
        for _, r in top_sink.iterrows():
            print(f"    S{int(r['substate']):2d} ({r['top_mut_cond']:22s}) | NetFlow={r['net_flow']:+.3f}, InFlow={r['in_flow']:.3f}, BC={r['betweenness']:.3f}, self={r['self_retention']:.2f}")

    print("\n================ 3.3.B CROSS-BATCH CORRELATION OF 4x4 CONDITION FLOW MATRICES ================")
    corr_rows = []
    for i, b1 in enumerate(BATCH_ORDER):
        for b2 in BATCH_ORDER[i + 1:]:
            v1 = cond_flows_4[b1].values.ravel()
            v2 = cond_flows_4[b2].values.ravel()
            r_p, p_p = pearsonr(v1, v2)
            r_s, p_s = spearmanr(v1, v2)
            corr_rows.append({"pair": f"{b1} vs {b2}", "pearson_r": round(r_p, 3), "spearman_rho": round(r_s, 3)})
    corr_df = pd.DataFrame(corr_rows)
    corr_df.to_csv(OUT_DIR / "3_3_B_cross_batch_flow_corr.csv", index=False)
    print(corr_df.to_string(index=False))
    plot_all_ot_figures(nodes_df, geno_df, cond_flows)


def plot_all_ot_figures(nodes_df: pd.DataFrame, geno_df: pd.DataFrame, cond_flows: dict):
    # ==================== FIGURE 1: Net Flow vs Betweenness per Batch ====================
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))
    for ax, b in zip(axes.flatten(), BATCH_ORDER):
        sub = nodes_df[nodes_df["batch"] == b].sort_values(["net_flow", "betweenness"]).reset_index(drop=True)
        ax.axvline(0.0, color="gray", ls="--", lw=1.0, alpha=0.7)
        x_span = max(float(sub["net_flow"].max() - sub["net_flow"].min()), 0.1)
        y_span = max(float(sub["betweenness"].max() - sub["betweenness"].min()), 0.1)
        placed = []
        for _, r in sub.iterrows():
            col = palette_mutcond.get(r["dom_mut_cond"], "#888888")
            size = 90 + 380 * max(0.0, r["in_flow"] / max(sub["in_flow"].max(), 1e-6))
            ax.scatter(r["net_flow"], r["betweenness"], s=size, color=col, edgecolor="black", lw=0.9, zorder=3)
            # Repel overlapping labels deterministically
            nx_val, ny_val = float(r["net_flow"]), float(r["betweenness"])
            close_cnt = sum(
                1 for px, py in placed
                if abs(nx_val - px) / x_span < 0.085 and abs(ny_val - py) / y_span < 0.085
            )
            offsets = [(6, 5), (-18, 9), (6, -12), (-18, -12)]
            dx, dy = offsets[close_cnt % len(offsets)]
            placed.append((nx_val, ny_val))
            ax.annotate(
                f"S{int(r['substate'])}",
                (nx_val, ny_val),
                xytext=(dx, dy), textcoords="offset points", fontsize=8.4, fontweight="bold",
            )
        ax.set_title(f"{b} (K={len(sub)}): Node Roles in Partial-OT Graph", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Net Flow (out − in)   [← Hubs/Sinks | Sources →]", fontsize=9)
        ax.set_ylabel("Betweenness Centrality (Bridges ↑)", fontsize=9)
        ax.margins(x=0.10, y=0.12)
        ax.grid(True, alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=palette_mutcond[c],
                   markeredgecolor="black", markersize=8.5, label=c)
        for c in COND_ORDER_6
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=6, frameon=False, fontsize=8.8)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"3_3_B_ot_node_metrics_all_batches.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT_DIR / '3_3_B_ot_node_metrics_all_batches'}.{{pdf,png}}")

    # ==================== FIGURE 2: 1x4 Condition-to-Condition Flow Heatmaps ====================
    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.1))
    for ax, b in zip(axes, BATCH_ORDER):
        F = cond_flows[b]
        short_lbls = [COND_SHORT[c] for c in F.columns]
        sns.heatmap(
            F, annot=True, fmt=".2f", cmap="YlGnBu", vmin=0.0, vmax=0.60,
            cbar=(b == "E3"), cbar_kws={"label": "Row-norm. OT flow"} if b == "E3" else None,
            linewidths=0.5, ax=ax, annot_kws={"size": 7.8},
        )
        ax.set_xticklabels(short_lbls, fontsize=7.5, rotation=0)
        ax.set_yticklabels(short_lbls, fontsize=7.5, rotation=0)
        ax.set_title(f"{b} (K={len(nodes_df[nodes_df['batch'] == b])})", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Target condition", fontsize=8.5)
        ax.set_ylabel("Source condition" if b == "E1" else "", fontsize=8.5)
    fig.suptitle("Condition-to-Condition Off-Diagonal Partial-OT Transition Flow (Row-Normalized)", fontsize=11.5, fontweight="bold", y=1.03)
    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"3_3_B_condition_flow_heatmaps.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT_DIR / '3_3_B_condition_flow_heatmaps'}.{{pdf,png}}")

    # ==================== FIGURE 3: Genotype Homophily + Role Summary ====================
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.25), gridspec_kw={"width_ratios": [1.05, 1.15]})

    x = np.arange(len(BATCH_ORDER))
    w = 0.26
    axes[0].bar(x - w, geno_df["same_geno_dom_share"], width=w, color="#1f4e79", edgecolor="black", lw=0.5, label="Observed (dominant label)")
    axes[0].bar(x, geno_df["same_geno_soft_share"], width=w, color="#4da6c9", edgecolor="black", lw=0.5, label="Observed (soft population)")
    axes[0].bar(x + w, geno_df["chance_soft_share"], width=w, color="#d9d9d9", edgecolor="black", lw=0.5, hatch="//", label="Chance baseline")
    for xi, (vd, vs) in enumerate(zip(geno_df["same_geno_dom_share"], geno_df["same_geno_soft_share"])):
        axes[0].text(xi - w, vd + 0.015, f"{vd:.0%}", ha="center", fontsize=8.0, fontweight="bold", color="#1f4e79")
        axes[0].text(xi, vs + 0.015, f"{vs:.0%}", ha="center", fontsize=7.8, color="#1f4e79")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{b}\n(K={k})" for b, k in zip(geno_df["batch"], geno_df["K"])], fontsize=9.2)
    axes[0].set_ylim(0, 0.96)
    axes[0].set_ylabel("Same-Genotype OT Flow Share\n(CTRL→CTRL + VCP→VCP)", fontsize=9.2)
    axes[0].set_title("Genotype Cohesion in Partial-OT Graphs", fontsize=10.2, fontweight="bold")
    axes[0].legend(frameon=False, fontsize=7.8, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.99))
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    treat_order = ["untreated", "A1 low", "A1 high"]
    treat_labels = ["Untreated", "A1 low", "A1 high"]
    by_t = nodes_df.groupby("dom_treatment").agg(
        bc_mean=("betweenness", "mean"),
        bc_sem=("betweenness", lambda s: s.std() / np.sqrt(len(s))),
        in_mean=("in_flow", "mean"),
        in_sem=("in_flow", lambda s: s.std() / np.sqrt(len(s))),
        n=("substate", "count"),
    ).reindex(treat_order)

    xt = np.arange(len(treat_order))
    wt = 0.34
    axes[1].bar(xt - wt / 2, by_t["bc_mean"], yerr=by_t["bc_sem"], capsize=3, width=wt,
                color="#d62728", alpha=0.85, edgecolor="black", lw=0.5, label="Betweenness Centrality (bridge role)")
    ax2 = axes[1].twinx()
    ax2.bar(xt + wt / 2, by_t["in_mean"], yerr=by_t["in_sem"], capsize=3, width=wt,
            color="#2ca02c", alpha=0.75, edgecolor="black", lw=0.5, label="Total In-Flow (hub / attractor role)")
    axes[1].set_xticks(xt)
    axes[1].set_xticklabels([f"{lbl}\n(n={int(by_t.loc[t, 'n'])} substates)" for lbl, t in zip(treat_labels, treat_order)], fontsize=9.0)
    axes[1].set_ylim(0, 0.24)
    ax2.set_ylim(0, 0.86)
    axes[1].set_ylabel("Mean Betweenness Centrality", fontsize=9.2, color="#b2182b")
    ax2.set_ylabel("Mean Incoming OT Flow", fontsize=9.2, color="#1b7837")
    axes[1].set_title("Graph Roles by Inflammatory State (Pooled E1–E4)", fontsize=10.2, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    h1, l1 = axes[1].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    axes[1].legend(h1 + h2, l1 + l2, frameon=False, fontsize=8.0, loc="upper left")

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"3_3_B_genotype_homophily_and_roles.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT_DIR / '3_3_B_genotype_homophily_and_roles'}.{{pdf,png}}")


if __name__ == "__main__":
    if "--replot-only" in sys.argv:
        nodes_df = pd.read_csv(OUT_DIR / "3_3_B_node_metrics_all_batches.csv")
        geno_df = pd.read_csv(OUT_DIR / "3_3_B_genotype_flow_summary.csv")
        cond_flows = {b: pd.read_csv(OUT_DIR / b / "condition_flow_matrix.csv", index_col=0) for b in BATCH_ORDER}
        plot_all_ot_figures(nodes_df, geno_df, cond_flows)
    else:
        main()
