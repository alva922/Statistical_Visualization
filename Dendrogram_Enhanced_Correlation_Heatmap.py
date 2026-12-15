"""
Dendrogram-Enhanced Correlation Heatmap  |  daily returns of 10 assets (yfinance)

Heatmap   : correlation matrix, rows/columns re-ordered by hierarchical clustering
Dendrogram: top and left, cut at N_CLUSTERS (branches coloured by cluster)
Strip     : cluster membership next to the heatmap
Distance  : d = sqrt(0.5 * (1 - rho))  ->  average linkage

pip install yfinance pandas numpy scipy matplotlib
"""

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, to_rgb
from matplotlib.gridspec import GridSpec
from scipy.cluster import hierarchy as sch
from scipy.spatial.distance import squareform, pdist

TICKERS = ["SPY", "QQQ", "IWM", "TLT", "GLD", "MSFT", "XOM", "JPM", "AAPL", "KO"]
PERIOD = "3y"
N_CLUSTERS = 4
LINKAGE_METHOD = "average"      # "average", "complete" or "single"
ANNOTATE = True

PALETTE = ["#58a6ff", "#f0883e", "#3fb950", "#d2a8ff", "#ff7b72", "#e3b341"]
BG, FG = "#0e1117", "#c9d1d9"


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_returns(tickers=TICKERS, period=PERIOD) -> pd.DataFrame:
    px = yf.download(tickers, period=period, auto_adjust=True, progress=False)["Close"]
    px = px.dropna(axis=1, how="all")
    missing = sorted(set(tickers) - set(px.columns))
    if missing:
        print("no data for:", missing)
    return px.pct_change().dropna(how="any")          # daily returns


# ----------------------------------------------------------------------------
# Clustering
# ----------------------------------------------------------------------------
def cluster_correlation(rets: pd.DataFrame):
    corr = rets.corr()
    dist = np.sqrt(0.5 * (1 - corr.clip(-1, 1).to_numpy()))
    dist = (dist + dist.T) / 2
    np.fill_diagonal(dist, 0.0)
    cond = squareform(dist, checks=False)
    Z = sch.linkage(cond, method=LINKAGE_METHOD)
    coph = sch.cophenet(Z, cond)[0]                    # how faithfully the tree preserves distances
    return corr, Z, coph


# ----------------------------------------------------------------------------
# Plot
# ----------------------------------------------------------------------------
def plot_clustered_heatmap(rets: pd.DataFrame):
    corr, Z, coph = cluster_correlation(rets)
    n = len(corr)
    k = min(N_CLUSTERS, n)

    # cut height between the (k-1)th and kth last merge -> exactly k clusters
    h = Z[:, 2]
    cut = (h[-k] + h[-(k - 1)]) / 2 if k > 1 else h[-1] * 1.01

    sch.set_link_color_palette(PALETTE)
    fig = plt.figure(figsize=(11.5, 10), facecolor=BG)
    gs = GridSpec(2, 5, figure=fig, width_ratios=[1.5, 0.14, 6, 0.55, 0.22],
                  height_ratios=[1.5, 6], wspace=0.02, hspace=0.02)
    ax_top, ax_left = fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[1, 0])
    ax_strip, ax_heat = fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[1, 2])
    ax_cb = fig.add_subplot(gs[1, 4])

    dkw = dict(color_threshold=cut, above_threshold_color="#8b949e", no_labels=True)
    D = sch.dendrogram(Z, ax=ax_top, orientation="top", **dkw)
    sch.dendrogram(Z, ax=ax_left, orientation="left", **dkw)
    sch.set_link_color_palette(None)
    ax_left.invert_yaxis()                              # leaf 0 at the top, matching the heatmap rows

    order = D["leaves"]
    names = [corr.index[i] for i in order]
    C = corr.loc[names, names].to_numpy()

    # heatmap
    im = ax_heat.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto",
                        extent=(0, 10 * n, 10 * n, 0))
    centres = np.arange(n) * 10 + 5
    ax_heat.set_xticks(centres)
    ax_heat.set_xticklabels(names, rotation=45, ha="right", color=FG, fontsize=10)
    ax_heat.set_yticks(centres)
    ax_heat.set_yticklabels(names, color=FG, fontsize=10)
    ax_heat.yaxis.tick_right()
    ax_heat.tick_params(length=0)
    ax_heat.set_xticks(np.arange(0, 10 * n + 1, 10), minor=True)
    ax_heat.set_yticks(np.arange(0, 10 * n + 1, 10), minor=True)
    ax_heat.grid(which="minor", color=BG, lw=1.2)
    ax_heat.tick_params(which="minor", length=0)
    for s in ax_heat.spines.values():
        s.set_visible(False)

    if ANNOTATE:
        cm = plt.get_cmap("RdBu_r")
        for i in range(n):
            for j in range(n):
                r, g, b, _ = cm((C[i, j] + 1) / 2)
                lum = 0.299 * r + 0.587 * g + 0.114 * b
                ax_heat.text(centres[j], centres[i], f"{C[i, j]:.2f}", ha="center", va="center",
                             fontsize=8.5, color="black" if lum > 0.55 else "white")

    # cluster strip (clusters numbered by order of appearance along the leaves)
    raw = sch.fcluster(Z, k, criterion="maxclust")
    lab = pd.Series(raw, index=corr.index)[names]
    sizes = lab.value_counts()
    colour_of, nxt = {}, 0
    for c in dict.fromkeys(lab):                       # order of appearance along the leaves
        if sizes[c] > 1:                               # scipy only colours branches of multi-member clusters
            colour_of[c] = PALETTE[nxt % len(PALETTE)]
            nxt += 1
        else:
            colour_of[c] = "#8b949e"
    remap = {c: i for i, c in enumerate(dict.fromkeys(lab))}
    strip = np.array([remap[c] for c in lab])[:, None]
    ax_strip.imshow(strip, cmap=ListedColormap([colour_of[c] for c in remap]), aspect="auto",
                    vmin=0, vmax=max(len(remap) - 1, 1))

    # tidy dendrogram axes
    for ax in (ax_top, ax_left, ax_strip):
        ax.set_facecolor(BG)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    ax_top.set_xlim(0, 10 * n)
    ax_left.set_ylim(10 * n, 0)
    ax_top.axhline(cut, color="#6e7681", ls="--", lw=0.8)
    ax_left.axvline(cut, color="#6e7681", ls="--", lw=0.8)

    cb = fig.colorbar(im, cax=ax_cb)
    cb.set_label("correlation", color=FG, fontsize=9)
    cb.ax.tick_params(colors=FG, labelsize=8)
    cb.outline.set_visible(False)

    fig.suptitle(f"Dendrogram-Enhanced Correlation Heatmap  |  {n} assets, {k} clusters "
                 f"({LINKAGE_METHOD} linkage, cophenetic corr. = {coph:.2f})",
                 color="white", fontsize=14, fontweight="bold", y=0.96)

    clusters = {i + 1: [t for t in names if remap[lab[t]] == i] for i in range(len(remap))}
    return fig, corr, clusters, names


if __name__ == "__main__":
    rets = load_returns()
    fig, corr, clusters, order = plot_clustered_heatmap(rets)

    print("Leaf order :", order)
    for c, members in clusters.items():
        print(f"Cluster {c}  : {', '.join(members)}")
    fig.savefig("correlation_heatmap_dendrogram.png", dpi=180, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.show()
