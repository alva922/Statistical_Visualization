# ============================================================
# HIERARCHICAL HEATMAP OF FINANCIAL ASSETS
# Pearson Correlation + Ward Hierarchical Clustering
# Color-Coded Dendrogram Branches and Cluster Shading
# ============================================================

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf
import seaborn as sns
import matplotlib.pyplot as plt

from scipy.cluster.hierarchy import (
    linkage,
    dendrogram,
    fcluster
)

from scipy.spatial.distance import squareform
from matplotlib.colors import to_hex
from matplotlib.patches import Rectangle

# ============================================================
# 1. CONFIGURATION
# ============================================================

TICKERS = [
    "SPY", "QQQ", "IWM", "DIA", "TLT", "GLD",
    "AAPL", "MSFT", "NVDA", "ORCL", "CRM",
    "JPM", "GS", "BAC", "WFC",
    "XOM", "CVX", "COP",
    "JNJ", "LLY", "UNH", "MRK",
    "WMT", "COST", "MCD",
    "CAT", "GE", "HON",
    "GOOGL", "META", "NFLX", "DIS"
]

START_DATE = "2018-01-01"
END_DATE = None

N_CLUSTERS = 7

CORRELATION_METHOD = "pearson"
LINKAGE_METHOD = "ward"

FIGSIZE = (19, 17)

# ============================================================
# 2. DOWNLOAD PRICE DATA
# ============================================================

print("Downloading financial data...")

data = yf.download(
    TICKERS,
    start=START_DATE,
    end=END_DATE,
    auto_adjust=True,
    progress=False,
    threads=True
)

if data.empty:
    raise ValueError("No price data downloaded.")

# Extract adjusted closing prices
if isinstance(data.columns, pd.MultiIndex):

    if "Close" in data.columns.get_level_values(0):
        prices = data.xs("Close", axis=1, level=0)

    elif "Close" in data.columns.get_level_values(1):
        prices = data.xs("Close", axis=1, level=1)

    else:
        raise ValueError("Could not locate Close prices.")

else:
    prices = data[["Close"]]

prices = prices.dropna(axis=1, how="all")

# Keep assets with sufficient observations
prices = prices.dropna(axis=0, how="all")

valid_tickers = [
    ticker for ticker in prices.columns
    if prices[ticker].notna().sum() > 100
]

prices = prices[valid_tickers]

# Forward-fill small gaps, then remove remaining missing values
prices = prices.ffill().dropna()

print(f"\nPrice matrix: {prices.shape}")
print(f"Assets included: {len(prices.columns)}")

# ============================================================
# 3. CALCULATE DAILY RETURNS
# ============================================================

returns = prices.pct_change().dropna()

# Remove assets with zero variance
returns = returns.loc[:, returns.std() > 0]

print("Returns matrix:", returns.shape)

# ============================================================
# 4. CORRELATION MATRIX
# ============================================================

corr = returns.corr(method=CORRELATION_METHOD)

# Keep the matrix symmetric and numerically stable
corr = corr.clip(-1, 1)
corr = (corr + corr.T) / 2

np.fill_diagonal(corr.values, 1)

# ============================================================
# 5. CONVERT CORRELATION TO DISTANCE
# ============================================================

# Chord distance derived from Pearson correlation:
# d(i,j) = sqrt(2 * (1 - correlation(i,j)))

distance_matrix = np.sqrt(
    np.maximum(0, 2 * (1 - corr.values))
)

np.fill_diagonal(distance_matrix, 0)

condensed_distance = squareform(
    distance_matrix,
    checks=False
)

# ============================================================
# 6. HIERARCHICAL CLUSTERING
# ============================================================

Z = linkage(
    condensed_distance,
    method=LINKAGE_METHOD,
    optimal_ordering=True
)

# Assign assets to a fixed number of clusters
cluster_labels = fcluster(
    Z,
    t=N_CLUSTERS,
    criterion="maxclust"
)

cluster_df = pd.DataFrame({
    "Ticker": corr.index,
    "Cluster": cluster_labels
})

print("\nCluster assignments:")
print(
    cluster_df.sort_values(
        ["Cluster", "Ticker"]
    ).to_string(index=False)
)

# ============================================================
# 7. DEFINE DISTINCT CLUSTER COLORS
# ============================================================

cluster_ids = sorted(np.unique(cluster_labels))

# Diverse palette
palette = sns.color_palette(
    "husl",
    n_colors=len(cluster_ids)
)

# Convert RGB tuples into valid Matplotlib HEX strings
cluster_colors = {
    cluster_id: to_hex(palette[i])
    for i, cluster_id in enumerate(cluster_ids)
}

# ============================================================
# 8. MAP EACH DENDROGRAM NODE TO ITS CLUSTER
# ============================================================

n = len(corr)

# Original leaf index -> cluster ID
leaf_clusters = {
    i: int(cluster_labels[i])
    for i in range(n)
}

# Internal node ID -> left and right children
children = {
    n + i: (
        int(row[0]),
        int(row[1])
    )
    for i, row in enumerate(Z)
}

node_clusters = {}

def assign_node_clusters(node_id):

    # Leaf node
    if node_id < n:

        cluster_id = leaf_clusters[node_id]

        node_clusters[node_id] = cluster_id

        return {cluster_id}

    # Internal node
    left_node, right_node = children[node_id]

    left_clusters = assign_node_clusters(left_node)
    right_clusters = assign_node_clusters(right_node)

    combined_clusters = left_clusters | right_clusters

    # A branch gets a cluster color only when all
    # descendant leaves belong to the same cluster.
    if len(combined_clusters) == 1:

        node_clusters[node_id] = next(
            iter(combined_clusters)
        )

    else:

        node_clusters[node_id] = None

    return combined_clusters


# Start from the root node
root_node = 2 * n - 2

assign_node_clusters(root_node)

# ============================================================
# 9. DENDROGRAM BRANCH COLOR FUNCTION
# ============================================================

def branch_color(node_id):

    cluster_id = node_clusters.get(node_id)

    # Mixed-cluster branches are neutral gray
    if cluster_id is None:
        return "#555555"

    # Return HEX string, not an RGB tuple
    return cluster_colors[cluster_id]

# ============================================================
# 10. CREATE CLUSTERED HEATMAP
# ============================================================

sns.set_theme(
    style="white",
    context="notebook"
)

g = sns.clustermap(
    corr,

    row_linkage=Z,
    col_linkage=Z,

    cmap="RdYlBu_r",
    vmin=-1,
    vmax=1,
    center=0,

    linewidths=0.35,
    linecolor="#eeeeee",

    figsize=FIGSIZE,

    dendrogram_ratio=(0.17, 0.17),
    colors_ratio=0.025,

    cbar_pos=(0.02, 0.80, 0.015, 0.15),

    tree_kws={
        "linewidths": 2.5
    },

    xticklabels=True,
    yticklabels=True
)

# ============================================================
# 11. GET CLUSTER ORDER FROM THE DENDROGRAM
# ============================================================

# The heatmap leaf order
ordered_indices = g.dendrogram_row.reordered_ind

ordered_tickers = corr.index[ordered_indices]

ordered_clusters = cluster_labels[ordered_indices]

# ============================================================
# 12. RECOLOR THE ACTUAL DENDROGRAM BRANCHES
# ============================================================

# Remove original dendrograms
g.ax_col_dendrogram.clear()
g.ax_row_dendrogram.clear()

# Draw top dendrogram with cluster-colored branches
dendrogram(
    Z,
    ax=g.ax_col_dendrogram,

    orientation="top",

    no_labels=True,

    link_color_func=branch_color,

    above_threshold_color="#555555"
)

# Draw left dendrogram with the same branch colors
dendrogram(
    Z,
    ax=g.ax_row_dendrogram,

    orientation="left",

    no_labels=True,

    link_color_func=branch_color,

    above_threshold_color="#555555"
)

# Improve branch visibility
for ax in [
    g.ax_col_dendrogram,
    g.ax_row_dendrogram
]:

    for line in ax.collections:
        line.set_linewidth(2.5)

    ax.set_xticks([])
    ax.set_yticks([])

    for spine in ax.spines.values():
        spine.set_visible(False)

# ============================================================
# 13. SHADE CLUSTER BLOCKS IN THE HEATMAP
# ============================================================

ax = g.ax_heatmap

# Find contiguous cluster boundaries in leaf order
boundaries = [0]

for i in range(1, n):

    if ordered_clusters[i] != ordered_clusters[i - 1]:
        boundaries.append(i)

boundaries.append(n)

# Add matching translucent cluster shading
for i in range(len(boundaries) - 1):

    start = boundaries[i]
    end = boundaries[i + 1]

    cluster_id = ordered_clusters[start]

    color = cluster_colors[int(cluster_id)]

    width = end - start

    # Matching diagonal block
    rect = Rectangle(
        (start, start),
        width,
        width,

        facecolor=color,
        edgecolor=color,

        alpha=0.13,
        linewidth=2.2,

        zorder=3
    )

    ax.add_patch(rect)

# ============================================================
# 14. TICK LABEL FORMATTING
# ============================================================

ax.set_xticklabels(
    ordered_tickers,
    rotation=90,
    fontsize=10,
    fontweight="bold"
)

ax.set_yticklabels(
    ordered_tickers,
    rotation=0,
    fontsize=14,
    fontweight="bold"
)

ax.set_xlabel("")
ax.set_ylabel("")

# Improve tick contrast
ax.tick_params(
    axis="both",
    length=0,
    pad=5
)

# ============================================================
# 15. COLOR TICK LABELS BY CLUSTER
# ============================================================

for tick, cluster_id in zip(
    ax.get_xticklabels(),
    ordered_clusters
):

    tick.set_color(
        cluster_colors[int(cluster_id)]
    )

    tick.set_fontweight("bold")


for tick, cluster_id in zip(
    ax.get_yticklabels(),
    ordered_clusters
):

    tick.set_color(
        cluster_colors[int(cluster_id)]
    )

    tick.set_fontweight("bold")

# ============================================================
# 16. COLORBAR
# ============================================================

g.cax.set_title(
    "Pearson\nCorrelation",
    fontsize=14,
    fontweight="bold",
    pad=10
)

g.cax.tick_params(labelsize=9)

# ============================================================
# 17. TITLE
# ============================================================

g.fig.suptitle(
    "Hierarchical Clustering of Financial Assets\n"
    "Pearson Correlation | Ward Linkage | "
    f"{N_CLUSTERS} Clusters",
    fontsize=19,
    fontweight="bold",
    y=1.02
)

# ============================================================
# 18. CLUSTER LEGEND
# ============================================================

legend_handles = []

for cluster_id in cluster_ids:

    members = cluster_df.loc[
        cluster_df["Cluster"] == cluster_id,
        "Ticker"
    ].tolist()

    legend_handles.append(
        plt.Line2D(
            [0],
            [0],

            color=cluster_colors[cluster_id],

            linewidth=4,

            label=(
                f"Cluster {cluster_id} "
                f"({len(members)} assets)"
            )
        )
    )

g.fig.legend(
    handles=legend_handles,

    loc="lower center",

    bbox_to_anchor=(0.5, -0.035),

    ncol=min(4, len(cluster_ids)),

    frameon=False,

    fontsize=12
)

# ============================================================
# 19. FINAL LAYOUT
# ============================================================

g.fig.subplots_adjust(
    top=0.92,
    bottom=0.12
)

plt.show()

# ============================================================
# 20. EXPORT CLUSTER ASSIGNMENTS
# ============================================================

cluster_df.sort_values(
    ["Cluster", "Ticker"]
).to_csv(
    "financial_asset_clusters.csv",
    index=False
)

print("\nCluster analysis completed.")
print("Saved: financial_asset_clusters.csv")

Downloading financial data...

Price matrix: (2248, 32)
Assets included: 32
Returns matrix: (2247, 32)

Cluster assignments:
Ticker  Cluster
   GLD        1
   TLT        1
  COST        2
   WMT        2
   MCD        3
   UNH        3
   JNJ        4
   LLY        4
   MRK        4
   COP        5
   CVX        5
   XOM        5
   BAC        6
   CAT        6
   DIS        6
    GE        6
    GS        6
   HON        6
   JPM        6
   WFC        6
  AAPL        7
   CRM        7
   DIA        7
 GOOGL        7
   IWM        7
  META        7
  MSFT        7
  NFLX        7
  NVDA        7
  ORCL        7
   QQQ        7
   SPY        7
