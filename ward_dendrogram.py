#Seven-cluster composition Ward-Corrleation vertical Dendrogram

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

from scipy.cluster.hierarchy import (
    linkage,
    dendrogram,
    fcluster,
    to_tree
)
from scipy.spatial.distance import squareform
from matplotlib.patches import Rectangle
from matplotlib import colors as mcolors


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

TICKERS = [
    "SPY", "QQQ", "IWM", "TLT", "GLD", "^VIX", "BTC-USD",
    "AAPL", "MSFT", "NFLX",
    "XOM", "CVX",
    "GS", "JPM",
    "GE", "WM",
    "MO", "WMT", "PG", "JNJ"
]

START_DATE = "2014-01-01"
END_DATE = None

N_CLUSTERS = 7

# Seven distinct cluster colors
CLUSTER_COLORS = [
    "#66BFAE",  # teal
    "#E69A79",  # coral
    "#8298BC",  # blue
    "#CE91AD",  # pink
    "#91BD62",  # green
    "#E5CE55",  # yellow
    "#C9B58D"   # beige
]


# --------------------------------------------------
# 2. DOWNLOAD PRICE DATA
# --------------------------------------------------

data = yf.download(
    TICKERS,
    start=START_DATE,
    end=END_DATE,
    auto_adjust=True,
    progress=False,
    threads=True
)

if isinstance(data.columns, pd.MultiIndex):
    prices = data["Close"].copy()
else:
    prices = data[["Close"]].copy()
    prices.columns = TICKERS[:1]

prices = prices.dropna(axis=1, how="all")
prices = prices.dropna(how="any")

# Log returns
returns = np.log(prices / prices.shift(1)).dropna()

print("Price matrix:", prices.shape)
print("Return matrix:", returns.shape)


# --------------------------------------------------
# 3. CORRELATION MATRIX
# --------------------------------------------------

corr_matrix = returns.corr()

# Numerical protection
corr_matrix = corr_matrix.clip(-1, 1)

# Convert correlation into Euclidean chord distance
# d(i,j) = sqrt(2 * (1 - correlation))
distance_matrix = np.sqrt(
    2 * (1 - corr_matrix)
)

np.fill_diagonal(distance_matrix.values, 0)

# Condensed distance matrix for SciPy
condensed_distance = squareform(
    distance_matrix.values,
    checks=True
)


# --------------------------------------------------
# 4. WARD HIERARCHICAL CLUSTERING
# --------------------------------------------------

Z = linkage(
    condensed_distance,
    method="ward",
    optimal_ordering=True
)

# Assign seven flat clusters
cluster_labels = fcluster(
    Z,
    t=N_CLUSTERS,
    criterion="maxclust"
)

cluster_series = pd.Series(
    cluster_labels,
    index=corr_matrix.index,
    name="Cluster"
)

print("\nCluster membership:")
print(cluster_series.sort_values())


# --------------------------------------------------
# 5. ORDER CLUSTER COLORS BY DENDROGRAM LEAVES
# --------------------------------------------------

leaf_order = dendrogram(
    Z,
    no_plot=True,
    labels=corr_matrix.columns.tolist()
)["leaves"]

ordered_tickers = [
    corr_matrix.columns[i] for i in leaf_order
]

# Re-map cluster IDs according to their first appearance
ordered_cluster_ids = [
    cluster_series.loc[ticker] for ticker in ordered_tickers
]

cluster_order = list(dict.fromkeys(ordered_cluster_ids))

cluster_color_map = {
    cluster_id: CLUSTER_COLORS[i]
    for i, cluster_id in enumerate(cluster_order)
}

# Map each original ticker to its display color
ticker_cluster_color = {
    ticker: cluster_color_map[cluster_series.loc[ticker]]
    for ticker in corr_matrix.index
}


# --------------------------------------------------
# 6. ASSIGN COLORS TO DENDROGRAM BRANCHES
# --------------------------------------------------

# SciPy internal node IDs:
# Leaves: 0 ... n-1
# Internal nodes: n ... 2n-2

root, nodes = to_tree(Z, rd=True)

node_cluster = {}

# Assign cluster IDs to leaf nodes
for i, ticker in enumerate(corr_matrix.index):
    node_cluster[i] = cluster_series.loc[ticker]


def assign_node_clusters(node):
    """
    An internal branch receives a cluster color only when
    all its descendant leaves belong to the same cluster.
    Otherwise, it is colored dark gray.
    """

    if node.is_leaf():
        return node_cluster[node.id]

    left_cluster = assign_node_clusters(node.get_left())
    right_cluster = assign_node_clusters(node.get_right())

    if left_cluster == right_cluster:
        node_cluster[node.id] = left_cluster
    else:
        node_cluster[node.id] = None

    return node_cluster[node.id]


assign_node_clusters(root)


def branch_color_func(node_id):
    cluster_id = node_cluster.get(node_id)

    if cluster_id is None:
        return "#222222"

    return cluster_color_map[cluster_id]


# --------------------------------------------------
# 7. PLOT DENDROGRAM
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(17, 10))

dendro = dendrogram(
    Z,
    labels=corr_matrix.columns.tolist(),
    leaf_rotation=90,
    leaf_font_size=10,
    color_threshold=0,
    above_threshold_color="#222222",
    link_color_func=branch_color_func,
    ax=ax
)

# Actual leaf order returned by SciPy
leaf_order = dendro["leaves"]

ordered_tickers = [
    corr_matrix.columns[i] for i in leaf_order
]

ordered_cluster_ids = [
    cluster_series.loc[ticker] for ticker in ordered_tickers
]


# --------------------------------------------------
# 8. SHADED CLUSTER BACKGROUNDS
# --------------------------------------------------

# Dendrogram leaf x-coordinates are 5, 15, 25, ...
leaf_positions = np.arange(
    5,
    10 * len(ordered_tickers) + 5,
    10
)

# Find contiguous cluster groups in leaf order
groups = []
start = 0

for i in range(1, len(ordered_tickers) + 1):

    if (
        i == len(ordered_tickers)
        or ordered_cluster_ids[i] != ordered_cluster_ids[start]
    ):
        groups.append(
            (start, i - 1, ordered_cluster_ids[start])
        )
        start = i

# Draw translucent rectangles behind each cluster
y_max = Z[:, 2].max()

for first, last, cluster_id in groups:

    x_start = leaf_positions[first] - 5
    x_end = leaf_positions[last] + 5

    cluster_color = cluster_color_map[cluster_id]

    rect = Rectangle(
        (x_start, -0.68 * y_max),
        x_end - x_start,
        0.68 * y_max + 0.03 * y_max,
        facecolor=cluster_color,
        edgecolor="none",
        alpha=0.20,
        zorder=0,
        clip_on=False
    )

    ax.add_patch(rect)


# --------------------------------------------------
# 9. TICKER LABELS
# --------------------------------------------------

ax.set_xticks(leaf_positions)
ax.set_xticklabels([])

# Draw ticker labels manually so their colors match clusters
for x, ticker, cluster_id in zip(
    leaf_positions,
    ordered_tickers,
    ordered_cluster_ids
):
    ax.text(
        x,
        -0.025 * y_max,
        ticker,
        rotation=90,
        ha="center",
        va="top",
        fontsize=14,
        fontweight="bold",
        color=cluster_color_map[cluster_id],
        clip_on=False
    )


# --------------------------------------------------
# 10. FINAL FORMATTING
# --------------------------------------------------

ax.set_title(
    "Ward – Correlation",
    fontsize=15,
    pad=18
)

ax.set_ylabel(
    "Distance / Dissimilarity",
    fontsize=11
)

ax.set_ylim(
    -0.70 * y_max,
    y_max * 1.08
)

ax.set_yticks(
    np.linspace(0, y_max, 4)
)

ax.grid(
    axis="y",
    linestyle="--",
    alpha=0.20
)

ax.set_axisbelow(True)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["bottom"].set_visible(False)

plt.subplots_adjust(
    left=0.08,
    right=0.98,
    top=0.92,
    bottom=0.34
)

plt.show()


# --------------------------------------------------
# 11. CLUSTER SUMMARY
# --------------------------------------------------

summary = (
    cluster_series
    .groupby(cluster_series)
    .apply(lambda x: list(x.index))
)

print("\nSeven-cluster composition:")

for cluster_id, members in summary.items():
    print(
        f"Cluster {cluster_id}: "
        f"{', '.join(members)}"
    )


Price matrix: (3077, 20)
Return matrix: (3076, 20)

Cluster membership:
Ticker
GLD        1
TLT        1
^VIX       2
IWM        3
MSFT       3
QQQ        3
NFLX       3
AAPL       3
SPY        3
BTC-USD    4
GE         5
JPM        5
GS         5
CVX        6
XOM        6
JNJ        7
PG         7
MO         7
WMT        7
WM         7

Seven-cluster composition:
Cluster 1: GLD, TLT
Cluster 2: ^VIX
Cluster 3: AAPL, IWM, MSFT, NFLX, QQQ, SPY
Cluster 4: BTC-USD
Cluster 5: GE, GS, JPM
Cluster 6: CVX, XOM
Cluster 7: JNJ, MO, PG, WM, WMT
Name: Cluster, dtype: int32
