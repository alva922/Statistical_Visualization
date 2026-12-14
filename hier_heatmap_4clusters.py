# ============================================================
# HIERARCHICAL HEATMAP OF FINANCIAL ASSETS
# Pearson Correlation + Ward Hierarchical Clustering
# Four Cluster Rectangles + External Cluster Annotations
# ============================================================

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf
import seaborn as sns
import matplotlib.pyplot as plt

from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from matplotlib.patches import Rectangle, Patch

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------

TICKERS = [
    "LUV", "SEE", "APA", "JPM", "ZION",
    "JCI", "DE", "PCAR", "BA", "TXT",
    "BMY", "HPQ", "MMC", "BAX", "MSFT",
    "TMO", "CPB", "MO", "PSA", "CNP",
    "NI", "TGT", "CMCSA", "T", "VZ"
]

PERIOD = "5y"
N_CLUSTERS = 4

CLUSTER_COLORS = {
    1: "#4477AA",
    2: "#EE7733",
    3: "#228833",
    4: "#CC6677"
}

# ------------------------------------------------------------
# 2. DOWNLOAD PRICE DATA
# ------------------------------------------------------------

print("Downloading financial data...")

data = yf.download(
    TICKERS,
    period=PERIOD,
    interval="1d",
    auto_adjust=True,
    group_by="column",
    progress=False,
    threads=True
)

if data.empty:
    raise ValueError("Yahoo Finance returned no price data.")

if isinstance(data.columns, pd.MultiIndex):

    if "Close" in data.columns.get_level_values(0):
        prices = data.xs("Close", axis=1, level=0)

    elif "Close" in data.columns.get_level_values(1):
        prices = data.xs("Close", axis=1, level=1)

    else:
        raise ValueError("Could not find Close prices.")

else:
    if "Close" not in data.columns:
        raise ValueError("Could not find Close prices.")

    prices = data[["Close"]]

    if len(TICKERS) == 1:
        prices.columns = TICKERS

prices = prices.loc[:, ~prices.columns.duplicated()]

prices = prices.dropna(
    axis=1,
    thresh=int(len(prices) * 0.90)
)

prices = prices.dropna(how="all")

if prices.shape[1] < 3:
    raise ValueError("Insufficient valid assets.")

print(f"Downloaded {prices.shape[1]} assets.")

# ------------------------------------------------------------
# 3. CALCULATE DAILY RETURNS
# ------------------------------------------------------------

returns = prices.pct_change(fill_method=None)

returns = returns.replace(
    [np.inf, -np.inf],
    np.nan
)

returns = returns.dropna(how="any")

returns = returns.loc[:, returns.std() > 0]

if returns.shape[1] < 3:
    raise ValueError("Not enough valid return series.")

print("Return matrix:", returns.shape)

# ------------------------------------------------------------
# 4. PEARSON CORRELATION
# ------------------------------------------------------------

corr = returns.corr(method="pearson")

# ------------------------------------------------------------
# 5. EUCLIDEAN CHORD DISTANCE
# ------------------------------------------------------------

distance_matrix = np.sqrt(
    np.maximum(0, 2 * (1 - corr.values))
)

np.fill_diagonal(distance_matrix, 0)

condensed_distance = squareform(
    distance_matrix,
    checks=False
)

# ------------------------------------------------------------
# 6. WARD HIERARCHICAL CLUSTERING
# ------------------------------------------------------------

Z = linkage(
    condensed_distance,
    method="ward",
    optimal_ordering=True
)

cluster_labels = fcluster(
    Z,
    t=N_CLUSTERS,
    criterion="maxclust"
)

cluster_df = pd.DataFrame({
    "Ticker": corr.index,
    "Cluster": cluster_labels
})

print("\nCluster membership:")

print(
    cluster_df.sort_values(
        ["Cluster", "Ticker"]
    ).to_string(index=False)
)

cluster_lookup = cluster_df.set_index("Ticker")["Cluster"]

# ------------------------------------------------------------
# 7. CLUSTER COLOR ANNOTATIONS
# ------------------------------------------------------------

row_colors = pd.Series(
    cluster_lookup.loc[corr.index].map(CLUSTER_COLORS),
    index=corr.index
)

# ------------------------------------------------------------
# 8. CREATE HIERARCHICAL HEATMAP
# ------------------------------------------------------------

sns.set_theme(style="white", font_scale=1.0)

g = sns.clustermap(
    corr,

    row_linkage=Z,
    col_linkage=Z,

    cmap="RdYlBu",
    center=0,
    vmin=-1,
    vmax=1,

    row_colors=row_colors,
    col_colors=row_colors,

    dendrogram_ratio=(0.19, 0.19),
    colors_ratio=0.035,

    linewidths=0.25,
    linecolor="white",

    figsize=(17, 14),

    cbar_kws={
        "label": "Pearson Correlation",
        "ticks": np.linspace(-1, 1, 9)
    },

    cbar_pos=(0.965, 0.27, 0.018, 0.45),

    xticklabels=True,
    yticklabels=True
)

# ------------------------------------------------------------
# 9. FORMAT HEATMAP LABELS
# ------------------------------------------------------------

g.ax_heatmap.set_xticklabels(
    g.ax_heatmap.get_xticklabels(),
    rotation=90,
    fontsize=10,
    fontweight="bold"
)

g.ax_heatmap.set_yticklabels(
    g.ax_heatmap.get_yticklabels(),
    rotation=0,
    fontsize=10,
    fontweight="bold"
)

g.ax_heatmap.set_xlabel("")
g.ax_heatmap.set_ylabel("")

# ------------------------------------------------------------
# 10. IDENTIFY CLUSTERS IN REORDERED HEATMAP
# ------------------------------------------------------------

ordered_indices = g.dendrogram_row.reordered_ind

ordered_tickers = corr.index[ordered_indices]

ordered_clusters = cluster_lookup.loc[
    ordered_tickers
].values

blocks = []

start = 0

for i in range(1, len(ordered_clusters) + 1):

    if (
        i == len(ordered_clusters)
        or ordered_clusters[i] != ordered_clusters[start]
    ):

        blocks.append({
            "start": start,
            "size": i - start,
            "cluster": ordered_clusters[start]
        })

        start = i

# ------------------------------------------------------------
# 11. FOUR COLORED RECTANGLES INSIDE HEATMAP
# ------------------------------------------------------------

for block in blocks:

    start = block["start"]
    size = block["size"]
    cluster_id = block["cluster"]

    color = CLUSTER_COLORS[cluster_id]

    rectangle = Rectangle(
        (start - 0.5, start - 0.5),
        size,
        size,
        facecolor="none",
        edgecolor=color,
        linewidth=3.0,
        zorder=20,
        clip_on=False
    )

    g.ax_heatmap.add_patch(rectangle)

# ------------------------------------------------------------
# 12. EXTERNAL CLUSTER ANNOTATION STRIPS
# ------------------------------------------------------------

row_strip = g.ax_row_colors
col_strip = g.ax_col_colors

for ax in [row_strip, col_strip]:

    ax.set_xticks([])
    ax.set_yticks([])

    for spine in ax.spines.values():
        spine.set_visible(False)

# Row strip
for block in blocks:

    start = block["start"]
    size = block["size"]
    cluster_id = block["cluster"]

    color = CLUSTER_COLORS[cluster_id]

    row_strip.add_patch(
        Rectangle(
            (0, start),
            1,
            size,
            transform=row_strip.transData,
            facecolor=color,
            alpha=0.40,
            edgecolor=color,
            linewidth=1.5,
            clip_on=False
        )
    )

    row_strip.text(
        0.5,
        start + size / 2,
        f"C{cluster_id}",
        transform=row_strip.transData,
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold",
        color="black"
    )

# Column strip
for block in blocks:

    start = block["start"]
    size = block["size"]
    cluster_id = block["cluster"]

    color = CLUSTER_COLORS[cluster_id]

    col_strip.add_patch(
        Rectangle(
            (start, 0),
            size,
            1,
            transform=col_strip.transData,
            facecolor=color,
            alpha=0.40,
            edgecolor=color,
            linewidth=1.5,
            clip_on=False
        )
    )

    col_strip.text(
        start + size / 2,
        0.5,
        f"C{cluster_id}",
        transform=col_strip.transData,
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold",
        color="black"
    )

# ------------------------------------------------------------
# 13. SHADED DENDROGRAM CLUSTER REGIONS
# ------------------------------------------------------------

leaf_positions = np.arange(len(ordered_tickers)) * 10 + 5

for block in blocks:

    start = block["start"]
    size = block["size"]
    cluster_id = block["cluster"]

    color = CLUSTER_COLORS[cluster_id]

    left = leaf_positions[start] - 5
    right = leaf_positions[start + size - 1] + 5

    g.ax_col_dendrogram.axvspan(
        left,
        right,
        color=color,
        alpha=0.13,
        zorder=0
    )

    g.ax_row_dendrogram.axhspan(
        left,
        right,
        color=color,
        alpha=0.13,
        zorder=0
    )

for ax in [
    g.ax_row_dendrogram,
    g.ax_col_dendrogram
]:

    for collection in ax.collections:
        collection.set_linewidth(1.7)
        collection.set_zorder(2)

# ------------------------------------------------------------
# 14. COLORBAR FORMATTING
# ------------------------------------------------------------

g.cax.set_ylabel(
    "Pearson Correlation",
    fontsize=11,
    fontweight="bold",
    labelpad=12
)

g.cax.tick_params(labelsize=9)

# ------------------------------------------------------------
# 15. MAIN TITLE AND SUBTITLE
# ------------------------------------------------------------

# Main title
g.fig.suptitle(
    "ASSET CORRELATION CLUSTERS",
    fontsize=21,
    fontweight="bold",
    y=1.045
)

# Subtitle directly underneath main title
g.fig.text(
    0.5,
    1.005,
    "Hierarchical Heatmap of Financial Assets",
    ha="center",
    va="center",
    fontsize=14,
    fontweight="semibold",
    color="dimgray"
)

# Methodology and dataset information
g.fig.text(
    0.5,
    0.978,
    f"Pearson Correlation | Ward Linkage | "
    f"{len(ordered_tickers)} Assets | {PERIOD} History",
    ha="center",
    va="center",
    fontsize=12,
    color="dimgray"
)

# ------------------------------------------------------------
# 16. CLUSTER LEGEND
# ------------------------------------------------------------

legend_handles = [
    Patch(
        facecolor=CLUSTER_COLORS[i],
        edgecolor=CLUSTER_COLORS[i],
        alpha=0.65,
        label=f"Cluster {i}"
    )
    for i in sorted(CLUSTER_COLORS)
]

g.fig.legend(
    handles=legend_handles,
    loc="lower center",
    bbox_to_anchor=(0.52, -0.015),
    ncol=4,
    frameon=False,
    fontsize=10,
    title="Hierarchical Clusters",
    title_fontsize=10
)

# ------------------------------------------------------------
# 17. FINAL LAYOUT
# ------------------------------------------------------------

g.fig.subplots_adjust(
    right=0.93,
    top=0.91,
    bottom=0.08
)

plt.show()

# ------------------------------------------------------------
# 18. EXPORT DATA
# ------------------------------------------------------------

corr.to_csv("financial_asset_correlation.csv")

cluster_df.to_csv(
    "financial_asset_clusters.csv",
    index=False
)

print("\nHeatmap successfully generated.")
print("Correlation matrix exported.")
print("Cluster assignments exported.")


Downloading financial data...

$SEE: possibly delisted; no price data found  (period=5y)

$MMC: No data found, symbol may be delisted

Downloaded 23 assets.
Return matrix: (1254, 23)

Cluster membership:
Ticker  Cluster
   CPB        1
    MO        1
     T        1
    VZ        1
   CNP        2
    NI        2
   PSA        2
   APA        3
   BAX        3
   BMY        3
 CMCSA        3
   HPQ        3
  MSFT        3
   TGT        3
   TMO        3
    BA        4
    DE        4
   JCI        4
   JPM        4
   LUV        4
  PCAR        4
   TXT        4
  ZION        4

Heatmap successfully generated.
Correlation matrix and cluster assignments exported.

