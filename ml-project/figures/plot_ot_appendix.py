#!/usr/bin/env python3
"""Appendix figures of the per-batch partial-OT graphs (report appendix, morphological atlas), redrawn from saved CSVs
with the treatment shown as TIC: node roles (fig_ot_roles), condition-to-condition flow (fig_ot_flow), cosine entropic
partial-OT graphs (fig_ot_cosine_graphs) and OT method comparison (fig_ot_methods). Sized for a 7 in wide column.
Usage: python ml-project/figures/plot_ot_appendix.py [--out-dir DIR]"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
from scipy.stats import pearsonr

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from utils.mypalette import palette_mutcond

BASE = REPO / "results" / "atlas_per_batch" / "si_simclr_spectral_a"
ADV = BASE / "advanced_ot"
BATCHES = ["E1", "E4", "E2", "E3"]
CONDS = ["CTRL_untreated", "CTRL_A1 low", "CTRL_A1 high", "VCP_untreated", "VCP_A1 low", "VCP_A1 high"]
CONDS4 = ["CTRL_untreated", "CTRL_A1 high", "VCP_untreated", "VCP_A1 high"]
TREAT = {"untreated": "untreated", "A1 low": "TIC-low", "A1 high": "TIC-high"}
SHORT = {"untreated": "UT", "A1 low": "TIC-L", "A1 high": "TIC-H"}
METHODS = [("Euclidean Partial-OT (lab)", "Euclidean partial OT (lab)", "#257de0"),
           ("Cosine Entropic Partial-OT", "Cosine entropic partial OT", "#f47230"),
           ("Cosine Unbalanced Sinkhorn", "Cosine unbalanced Sinkhorn", "#00b894")]

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
                     "mathtext.bf": "Liberation Sans:bold", "mathtext.cal": "Liberation Sans",
                     "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "pdf.fonttype": 42})


def cond_label(c, sep=" "):
    g, t = c.split("_", 1)
    return f"{g}{sep}{TREAT[t]}"


def short_label(c):
    g, t = c.split("_", 1)
    return f"{g}\n{SHORT[t]}"


def style(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, alpha=0.25, lw=0.5)
        ax.set_axisbelow(True)


def cond_handles(ms=6):
    return [Line2D([0], [0], marker="o", color="w", markerfacecolor=palette_mutcond[c], markeredgecolor="black",
                   markeredgewidth=0.5, markersize=ms, label=cond_label(c)) for c in CONDS]


def panel_letter(ax, s, x=-0.02, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8, fontweight="bold", ha="right", va="bottom")


def save(fig, out_dir, name):
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("saved", out_dir / f"{name}.pdf")


def place_labels(ax, xs, ys, texts, sizes):
    fig = ax.figure
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    px = ax.transData.transform(np.c_[xs, ys])
    rad = np.sqrt(np.asarray(sizes)) / 2 * fig.dpi / 72
    marks = [Bbox.from_extents(x - r, y - r, x + r, y + r) for (x, y), r in zip(px, rad)]
    frame = ax.get_window_extent(ren)
    dirs = [(1, 1), (-1, 1), (1, -1), (-1, -1), (1, 0), (-1, 0), (0, 1), (0, -1)]
    placed, choice = {}, {}
    for _ in range(3):
        for i in np.argsort(-np.asarray(sizes)):
            placed.pop(i, None)
            r_pt = np.sqrt(sizes[i]) / 2
            best = None
            for scale in (1.0, 1.9):
                for dx, dy in dirs:
                    d = (r_pt * (0.72 if dx and dy else 1.0) + 1.2) * scale
                    t = ax.annotate(texts[i], (xs[i], ys[i]), xytext=(dx * d, dy * d), textcoords="offset points",
                                    fontsize=7, ha={1: "left", -1: "right", 0: "center"}[dx],
                                    va={1: "bottom", -1: "top", 0: "center"}[dy])
                    bb = t.get_window_extent(ren).expanded(1.12, 1.15)
                    t.remove()
                    cost = sum(overlap(bb, o) for o in placed.values()) * 5
                    cost += sum(overlap(bb, m) for j, m in enumerate(marks) if j != i) * 3
                    cost += (bb.width * bb.height - overlap(bb, frame)) * 4 + (scale - 1) * 40
                    anchor = np.clip(px[i], [bb.x0, bb.y0], [bb.x1, bb.y1])
                    dist = np.linalg.norm(px - anchor, axis=1)
                    cost += 150 * float((np.delete(dist, i) < dist[i]).sum())
                    if best is None or cost < best[0]:
                        best = (cost, dx * d, dy * d, dx, dy, bb, scale > 1)
            placed[i], choice[i] = best[5], best[1:5] + (best[6], r_pt)
    for i, (ox, oy, dx, dy, far, r_pt) in choice.items():
        arrow = dict(arrowstyle="-", lw=0.4, color="#666666", shrinkA=0.5, shrinkB=r_pt) if far else None
        ax.annotate(texts[i], (xs[i], ys[i]), xytext=(ox, oy), textcoords="offset points", fontsize=7,
                    ha={1: "left", -1: "right", 0: "center"}[dx], va={1: "bottom", -1: "top", 0: "center"}[dy],
                    arrowprops=arrow)


def overlap(a, b):
    w = min(a.x1, b.x1) - max(a.x0, b.x0)
    h = min(a.y1, b.y1) - max(a.y0, b.y0)
    return max(w, 0) * max(h, 0)


def plot_roles(out_dir):
    geno = pd.read_csv(BASE / "atlas_ot_genotype_flow_summary.csv").set_index("batch").loc[BATCHES]
    nodes = pd.read_csv(BASE / "atlas_ot_node_metrics_all_batches.csv")

    fig = plt.figure(figsize=(7.0, 5.3))
    gs = GridSpec(2, 1, figure=fig, height_ratios=[1.0, 2.0], hspace=0.3)
    top = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[0], width_ratios=[1.35, 1, 1], wspace=0.42)

    ax = fig.add_subplot(top[0])
    x = np.arange(len(BATCHES))
    w = 0.36
    for off, obs, ch, col, lbl in [(-w / 2, "same_geno_dom_share", "chance_dom_share", "#257de0", "dominant genotype"),
                                   (w / 2, "same_geno_soft_share", "chance_soft_share", "#9dc8f7", "crop genotypes")]:
        ax.bar(x + off, geno[obs], width=w * 0.92, color=col, label=lbl)
        ax.hlines(geno[ch], x + off - w * 0.46, x + off + w * 0.46, color="black", lw=1.4, zorder=4)
    for xi, v in zip(x, geno["same_geno_dom_share"]):
        ax.text(xi - w / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    ax.plot([], [], color="black", lw=1.4, label="chance")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}\n(K={int(geno.loc[b, 'K'])})" for b in BATCHES])
    ax.set_ylim(0, 1.0)
    ax.set_yticks(np.arange(0, 0.81, 0.2))
    ax.set_ylabel("Same-genotype flow share")
    ax.legend(frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), handlelength=1.2, columnspacing=0.8)
    style(ax)
    panel_letter(ax, "a", x=-0.2, y=1.04)

    order = ["untreated", "A1 low", "A1 high"]
    rng = np.random.RandomState(0)
    for i, (col, ylabel) in enumerate([("betweenness", "Betweenness"), ("in_flow", "Incoming OT flow")]):
        ax = fig.add_subplot(top[1 + i])
        for xi, t in enumerate(order):
            sub = nodes[nodes["dom_treatment"] == t]
            m, se = sub[col].mean(), sub[col].std() / np.sqrt(len(sub))
            ax.bar(xi, m, width=0.62, color="#dddddd", edgecolor="#888888", lw=0.5, zorder=1)
            ax.errorbar(xi, m, yerr=se, color="black", lw=0.8, capsize=2.5, zorder=4)
            jit = rng.uniform(-0.2, 0.2, len(sub))
            ax.scatter(xi + jit, sub[col], s=11, c=[palette_mutcond[c] for c in sub["dom_mut_cond"]],
                       edgecolor="black", lw=0.3, zorder=3)
        ax.set_xticks(range(3))
        ax.set_xticklabels([f"{TREAT[t]}\n(n={int((nodes['dom_treatment'] == t).sum())})" for t in order])
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, None)
        style(ax)
        if i == 0:
            panel_letter(ax, "b", x=-0.3, y=1.04)

    grid = GridSpecFromSubplotSpec(2, 2, subplot_spec=gs[1], hspace=0.38, wspace=0.2)
    axes = []
    for k, b in enumerate(BATCHES):
        ax = fig.add_subplot(grid[k // 2, k % 2])
        sub = nodes[nodes["batch"] == b].reset_index(drop=True)
        ax.axvline(0, color="gray", ls="--", lw=0.6, alpha=0.7)
        ax.scatter(sub["net_flow"], sub["betweenness"], s=sub["n_cells"] / 5.5,
                   c=[palette_mutcond[c] for c in sub["dom_mut_cond"]], edgecolor="black", lw=0.5, zorder=3)
        ax.set_title(f"{b} (K = {len(sub)})", fontweight="bold", pad=3)
        ax.margins(x=0.13, y=0.2)
        if k >= 2:
            ax.set_xlabel("Net flow (out $-$ in)")
        if k % 2 == 0:
            ax.set_ylabel("Betweenness")
        style(ax, grid_axis="both")
        if k == 0:
            panel_letter(ax, "c", x=-0.1)
        axes.append((ax, sub))

    size_h = [Line2D([0], [0], marker="o", color="w", markerfacecolor="#bbbbbb", markeredgecolor="black",
                     markeredgewidth=0.5, markersize=np.sqrt(n / 5.5), label=f"{n} crops") for n in (250, 500, 1000)]
    axes[2][0].legend(handles=size_h, loc="upper left", frameon=False, handletextpad=0.3, labelspacing=0.9,
                      borderpad=0.6)
    fig.legend(handles=cond_handles(), loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 0.0),
               handletextpad=0.2, columnspacing=1.2)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.965, bottom=0.105)
    for ax, sub in axes:
        place_labels(ax, sub["net_flow"].values, sub["betweenness"].values,
                     [f"S{int(v)}" for v in sub["substate"]], (sub["n_cells"] / 5.5).values)
    save(fig, out_dir, "fig_ot_roles")


def plot_flow(out_dir):
    flows = {b: pd.read_csv(BASE / b / "condition_flow_matrix.csv", index_col=0) for b in BATCHES}
    saved_r = pd.read_csv(BASE / "atlas_ot_cross_batch_flow_corr.csv").set_index("pair")["pearson_r"]
    f4 = {b: flows[b].loc[CONDS4, CONDS4].pipe(lambda d: d.div(d.sum(axis=1), axis=0)) for b in BATCHES}
    r = {b: pearsonr(f4["E1"].values.ravel(), f4[b].values.ravel())[0] for b in BATCHES[1:]}
    for b in BATCHES[1:]:
        assert abs(r[b] - saved_r[f"E1 vs {b}"]) < 1e-3, (b, r[b])
    K = pd.read_csv(BASE / "atlas_batch_summary.csv").set_index("batch")["K_selected"]

    c, W, H = 0.215, 7.0, 2.47
    x0 = {"E1": 0.80, "E4": 0.80 + 6 * c + 0.08, "E2": 0.80 + 12 * c + 0.08 + 0.70, "E3": 0.80 + 16 * c + 0.16 + 0.70}
    top = H - 0.34
    fig = plt.figure(figsize=(W, H))
    for k, b in enumerate(BATCHES):
        F = flows[b]
        n = F.shape[0]
        ax = fig.add_axes([x0[b] / W, (top - n * c) / H, n * c / W, n * c / H])
        im = ax.imshow(F.values, cmap="Blues", vmin=0, vmax=0.6, aspect="auto")
        for i in range(n):
            for j in range(n):
                v = F.values[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > 0.38 else "black")
        lbls = [cond_label(c_, sep=" ").replace("untreated", "UT").replace("TIC-low", "TIC-L").replace("TIC-high", "TIC-H")
                for c_ in F.columns]
        ax.set_xticks(range(n))
        ax.set_xticklabels(lbls, rotation=90)
        ax.set_yticks(range(n))
        ax.set_yticklabels(lbls if b in ("E1", "E2") else [])
        ax.tick_params(length=0, pad=1.5)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f"{b} (K = {K[b]})", fontweight="bold", pad=11)
        ax.text(0.5, 1.02, "reference" if b == "E1" else f"$r$ = {r[b]:.2f}", transform=ax.transAxes, ha="center",
                va="bottom")
        if k == 0:
            ax.set_ylabel("Source condition", labelpad=2)
    fig.text((x0["E1"] + 6 * c) / W, 0.01, "Target condition", ha="center", va="bottom")
    fig.text((x0["E2"] + 4 * c) / W, 0.01, "Target condition", ha="center", va="bottom")
    cax = fig.add_axes([(x0["E3"] + 4 * c + 0.12) / W, (top - 6 * c) / H, 0.09 / W, 6 * c / H])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Share of OT flow", labelpad=2)
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(width=0.5, length=2)
    save(fig, out_dir, "fig_ot_flow")


def draw_graph(ax, P_df, comp, title, q_thr=0.65):
    P = P_df.values.astype(np.float64).copy()
    np.fill_diagonal(P, 0.0)
    pos_vals = P[P > 0]
    thr = float(np.quantile(pos_vals, q_thr)) if len(pos_vals) else 0.0
    nodes = [int(c) for c in P_df.index]
    G = nx.DiGraph()
    G.add_nodes_from(nodes)
    strong, weak = [], []
    for i, u in enumerate(nodes):
        has = False
        for j, v in enumerate(nodes):
            if i != j and P[i, j] >= thr:
                strong.append((u, v, float(P[i, j])))
                G.add_edge(u, v, weight=float(P[i, j]))
                has = True
        if not has and P[i].max() > 0:
            j = int(np.argmax(P[i]))
            weak.append((u, nodes[j], float(P[i, j])))
            G.add_edge(u, nodes[j], weight=max(float(P[i, j]), thr * 0.35))
    pos = nx.spring_layout(G, seed=42, k=1.55 / np.sqrt(len(nodes)), weight="weight")
    cols = [palette_mutcond.get(str(comp.loc[c, "top_mut_cond"]).split(" (")[0], "#888888") for c in nodes]
    ns = 230
    nx.draw_networkx_nodes(G, pos, nodelist=nodes, node_color=cols, node_size=ns, edgecolors="black", linewidths=0.7, ax=ax)
    for c, col in zip(nodes, cols):
        lum = np.dot(np.asarray(matplotlib.colors.to_rgb(col)) ** 2.2, [0.2126, 0.7152, 0.0722])
        nx.draw_networkx_labels(G, pos, labels={c: f"S{c}"}, font_size=7, font_weight="bold", font_family="sans-serif",
                                font_color="white" if lum < 0.18 else "black", ax=ax)
    w_max = max([w for *_, w in strong], default=1.0)
    if strong:
        nx.draw_networkx_edges(G, pos, edgelist=[(u, v) for u, v, _ in strong],
                               width=[0.4 + 1.9 * w / w_max for *_, w in strong], alpha=0.76, edge_color="#2f2f2f",
                               arrows=True, arrowsize=6, node_size=ns, connectionstyle="arc3,rad=0.14", ax=ax)
    if weak:
        nx.draw_networkx_edges(G, pos, edgelist=[(u, v) for u, v, _ in weak], width=0.6, style="dashed", alpha=0.6,
                               edge_color="#777777", arrows=True, arrowsize=5, node_size=ns,
                               connectionstyle="arc3,rad=0.14", ax=ax)
    ax.set_title(title, fontweight="bold", pad=2)
    ax.margins(0.08)
    ax.axis("off")


def plot_cosine_graphs(out_dir):
    fig, axes = plt.subplots(2, 2, figsize=(6.95, 5.5))
    for ax, b in zip(axes.flat, BATCHES):
        P_df = pd.read_csv(ADV / f"P_cosine_entropic_partial_{b}.csv", index_col=0)
        comp = pd.read_csv(BASE / f"atlas_batch_{b}_substate_composition.csv").set_index("substate")
        draw_graph(ax, P_df, comp, f"{b} (K = {len(P_df)})")
    handles = cond_handles() + [Line2D([0], [0], color="#777777", ls="--", lw=0.8, label="weak top-1 link")]
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False, bbox_to_anchor=(0.5, -0.01),
               handletextpad=0.2, columnspacing=0.9)
    fig.subplots_adjust(left=0.0, right=1.0, top=0.97, bottom=0.05, hspace=0.12, wspace=0.04)
    save(fig, out_dir, "fig_ot_cosine_graphs")


def plot_methods(out_dir):
    lab = {"Euclidean Partial-OT (Paper)": "Euclidean Partial-OT (lab)"}
    coh = pd.read_csv(ADV / "atlas_ot_method_cohesion_per_batch.csv").replace({"method": lab})
    summ = pd.read_csv(ADV / "atlas_ot_method_comparison.csv").replace({"method": lab}).set_index("method")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.2), gridspec_kw={"width_ratios": [1, 1], "wspace": 0.22})
    w = 0.26
    x = np.arange(len(BATCHES))
    ax = axes[0]
    for i, (key, lbl, col) in enumerate(METHODS):
        sub = coh[coh["method"] == key].set_index("batch").loc[BATCHES]
        ax.bar(x + (i - 1) * w, sub["same_geno_dom"], width=w * 0.92, color=col, label=lbl)
    ch = coh[coh["method"] == METHODS[0][0]].set_index("batch").loc[BATCHES, "chance_dom"]
    ax.hlines(ch, x - 1.5 * w, x + 1.5 * w, color="black", lw=1.4, zorder=4, label="chance")
    ax.set_xticks(x)
    ax.set_xticklabels(BATCHES)
    ax.set_ylim(0, 0.8)
    ax.set_ylabel("Same-genotype flow share")
    style(ax)
    panel_letter(ax, "a", x=-0.12)

    ax = axes[1]
    groups = [("r_E1_E4", "E1 vs E4"), ("r_E1_E2", "E1 vs E2"), ("r_E1_E3", "E1 vs E3"), ("mean_r_vs_E1", "mean")]
    xg = np.arange(len(groups))
    for i, (key, lbl, col) in enumerate(METHODS):
        vals = [summ.loc[key, g] for g, _ in groups]
        ax.bar(xg + (i - 1) * w, vals, width=w * 0.92, color=col, label=lbl)
    ax.axhline(0, color="gray", lw=0.6)
    ax.axvline(2.5, color="#bbbbbb", lw=0.6, ls=":")
    ax.set_xticks(xg)
    ax.set_xticklabels([g for _, g in groups])
    ax.set_ylim(-0.05, 0.8)
    ax.set_ylabel("Flow correlation with E1 ($r$)")
    style(ax)
    panel_letter(ax, "b", x=-0.12)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=1.4,
               columnspacing=1.2)
    fig.subplots_adjust(left=0.075, right=0.995, top=0.86, bottom=0.11)
    save(fig, out_dir, "fig_ot_methods")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(BASE / "appendix_figures"))
    out_dir = Path(ap.parse_args().out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_roles(out_dir)
    plot_flow(out_dir)
    plot_cosine_graphs(out_dir)
    plot_methods(out_dir)


if __name__ == "__main__":
    main()
