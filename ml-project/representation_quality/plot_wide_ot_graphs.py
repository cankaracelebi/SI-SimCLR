#!/usr/bin/env python3
"""
Generate large, crisp 1x2 widescreen Partial-OT transformation atlas figures
(E1 & E4, and E2 & E3) for both Euclidean Partial-OT and Cosine Entropic Partial-OT.
Guarantees every node is clearly visible (draws a light dashed top-1 outgoing edge
if a node has no edge above the q65 threshold) and avoids em dashes in titles.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from utils.mypalette import palette_mutcond

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

BASE = REPO_ROOT / "results" / "section_3_3" / "si_simclr_spectral_a"
ADV = BASE / "advanced_ot"
CONDS = ["CTRL_untreated", "CTRL_A1 low", "CTRL_A1 high", "VCP_untreated", "VCP_A1 low", "VCP_A1 high"]


def draw_single_ot_panel(ax, P_df: pd.DataFrame, comp_df: pd.DataFrame, title: str, q_thr: float = 0.65):
    P_no = P_df.values.astype(np.float64).copy()
    np.fill_diagonal(P_no, 0.0)
    pos_vals = P_no[P_no > 0]
    thr = float(np.quantile(pos_vals, q_thr)) if len(pos_vals) > 0 else 0.0

    nodes = [int(c) for c in P_df.index]
    G_layout = nx.DiGraph()
    for c in nodes:
        G_layout.add_node(c)

    strong_edges = []
    weak_fallback_edges = []

    for i, u in enumerate(nodes):
        has_strong = False
        for j, v in enumerate(nodes):
            if i != j and P_no[i, j] >= thr:
                w = float(P_no[i, j])
                strong_edges.append((u, v, w))
                G_layout.add_edge(u, v, weight=w)
                has_strong = True
        if not has_strong and P_no[i].max() > 0:
            j_best = int(np.argmax(P_no[i]))
            v_best = nodes[j_best]
            w_best = float(P_no[i, j_best])
            weak_fallback_edges.append((u, v_best, w_best))
            G_layout.add_edge(u, v_best, weight=max(w_best, thr * 0.35))

    pos = nx.spring_layout(G_layout, seed=42, k=1.55 / np.sqrt(len(nodes)), weight="weight")

    dom_cols = []
    for c in nodes:
        mc = str(comp_df.loc[c, "top_mut_cond"]).split(" (")[0]
        dom_cols.append(palette_mutcond.get(mc, "#888888"))

    nx.draw_networkx_nodes(
        G_layout, pos, nodelist=nodes, node_color=dom_cols,
        node_size=920, edgecolors="black", linewidths=1.2, ax=ax,
    )
    nx.draw_networkx_labels(
        G_layout, pos, labels={c: f"S{c}" for c in nodes},
        font_size=10.5, font_weight="bold", ax=ax,
    )

    all_w = [w for _, _, w in strong_edges]
    w_max = max(all_w) if all_w else 1.0

    if strong_edges:
        nx.draw_networkx_edges(
            G_layout, pos,
            edgelist=[(u, v) for u, v, _ in strong_edges],
            width=[1.1 + 4.2 * (w / w_max) for _, _, w in strong_edges],
            alpha=0.76, edge_color="#2f2f2f", arrows=True, arrowsize=17,
            node_size=920, connectionstyle="arc3,rad=0.14", ax=ax,
        )
    if weak_fallback_edges:
        nx.draw_networkx_edges(
            G_layout, pos,
            edgelist=[(u, v) for u, v, _ in weak_fallback_edges],
            width=1.3, style="dashed", alpha=0.55, edge_color="#777777",
            arrows=True, arrowsize=14, node_size=920,
            connectionstyle="arc3,rad=0.14", ax=ax,
        )

    ax.set_title(title, fontsize=12.0, fontweight="bold", pad=8)
    ax.margins(0.14)
    ax.axis("off")


def plot_pair(mode: str, pair: tuple, out_stem: Path):
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 6.2))
    label_mode = "Euclidean Partial-OT" if mode == "euclidean" else "Cosine Entropic Partial-OT"
    for ax, b in zip(axes, pair):
        if mode == "euclidean":
            P_df = pd.read_csv(BASE / b / "transition_matrix.csv", index_col=0)
        else:
            P_df = pd.read_csv(ADV / f"P_cosine_entropic_partial_{b}.csv", index_col=0)
        comp_df = pd.read_csv(BASE / f"3_3_A_{b}_substate_composition.csv").set_index("substate")
        draw_single_ot_panel(ax, P_df, comp_df, f"{b} ({label_mode}, K={len(P_df)})")

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=palette_mutcond[c],
                   markeredgecolor="black", markersize=9.5, label=c)
        for c in CONDS
    ]
    if mode == "cosine":
        handles.append(
            plt.Line2D([0], [0], color="#777777", ls="--", lw=1.4, label="weak top-1 link (< q65)")
        )
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=9.2, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    for ext in ("pdf", "png"):
        fig.savefig(out_stem.with_suffix(f".{ext}"), dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_stem}.{{pdf,png}}")


def main():
    plot_pair("euclidean", ("E1", "E4"), BASE / "3_3_B_ot_wide_E1_E4")
    plot_pair("euclidean", ("E2", "E3"), BASE / "3_3_B_ot_wide_E2_E3")
    plot_pair("cosine", ("E1", "E4"), ADV / "3_3_B_cosine_ot_wide_E1_E4")
    plot_pair("cosine", ("E2", "E3"), ADV / "3_3_B_cosine_ot_wide_E2_E3")


if __name__ == "__main__":
    main()
