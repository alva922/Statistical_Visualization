# ============================================================
# HIERARCHICAL HEATMAP OF FINANCIAL ASSETS
# Pearson correlation + Ward hierarchical clustering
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
from matplotlib.patches import Rectangle
from matplotlib.colors import TwoSlopeNorm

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

# Robustly extract Close prices
if isinstance(data.columns, pd.MultiIndex):

    if "Close" in data.columns.get_level_values(0):
        prices = data.xs("Close", axis=1, level=0)

    elif "Close" in data.columns.get_level_values(1):
        prices = data.xs("Close", axis=1, level=1)

    else:
        raise ValueError("Could not find Close prices in downloaded data.")

else:
    if "Close" not in data.columns:
        raise ValueError("Could not find Close prices.")

    prices = data[["Close"]]

    if len(TICKERS) == 1:
        prices.columns = TICKERS

# Ensure unique ticker columns
prices = prices.loc[:, ~prices.columns.duplicated()]

# Remove assets with insufficient data
prices = prices.dropna(axis=1, thresh=int(len(prices) * 0.90))

# Remove entirely missing rows
prices = prices.dropna(how="all")

if prices.shape[1] < 3:
    raise ValueError(
        f"Only {prices.shape[1]} assets have sufficient data. "
        "At least three are required."
    )

print(f"Downloaded {prices.shape[1]} assets.")

# ------------------------------------------------------------
# 3. CALCULATE DAILY RETURNS
# ------------------------------------------------------------

returns = prices.pct_change(fill_method=None)

returns = returns.replace(
    [np.inf, -np.inf],
    np.nan
)

# Use common observations for all assets
returns = returns.dropna(how="any")

# Remove assets with zero variance
returns = returns.loc[:, returns.std() > 0]

if returns.shape[1] < 3:
    raise ValueError("Not enough valid return series for clustering.")

print("Return matrix:", returns.shape)

# ------------------------------------------------------------
# 4. PEARSON CORRELATION MATRIX
# ------------------------------------------------------------

corr = returns.corr(method="pearson")

# ------------------------------------------------------------
# 5. CONVERT CORRELATIONS TO EUCLIDEAN DISTANCES
# ------------------------------------------------------------
# Chord distance:
#
# d(i,j) = sqrt(2 * (1 - correlation(i,j)))
#
# For standardized return vectors, this is a Euclidean distance.
# Ward linkage can therefore be applied to this distance matrix.

distance_matrix = np.sqrt(
    np.maximum(0, 2 * (1 - corr.values))
)

np.fill_diagonal(distance_matrix, 0)

condensed_distance = squareform(
    distance_matrix,
    checks=False
)

# ------------------------------------------------------------
# 6. HIERARCHICAL CLUSTERING
# ------------------------------------------------------------

Z = linkage(
    condensed_distance,
    method="ward",
    optimal_ordering=True
)

# Assign cluster membership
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

# ------------------------------------------------------------
# 7. CREATE THE HIERARCHICAL HEATMAP
# ------------------------------------------------------------

sns.set_theme(style="white", font_scale=1.0)

fig = plt.figure(figsize=(16, 13))

g = sns.clustermap(
    corr,

    # Precomputed linkage for both dimensions
    row_linkage=Z,
    col_linkage=Z,

    # Correlation heatmap
    cmap="RdYlBu",
    center=0,
    vmin=-1,
    vmax=1,

    # Dendrogram layout
    dendrogram_ratio=(0.19, 0.19),
    colors_ratio=0.02,

    # Heatmap cell borders
    linewidths=0.25,
    linecolor="white",

    # Figure dimensions
    figsize=(16, 13),

    # Colorbar
    cbar_kws={
        "label": "Pearson Correlation",
        "ticks": np.linspace(-1, 1, 9)
    },

    cbar_pos=(0.94, 0.25, 0.025, 0.45),

    xticklabels=True,
    yticklabels=True
)

# ------------------------------------------------------------
# 8. FORMAT TICKER LABELS
# ------------------------------------------------------------

g.ax_heatmap.set_xticklabels(
    g.ax_heatmap.get_xticklabels(),
    rotation=90,
    fontsize=11,
    fontweight="bold"
)

g.ax_heatmap.set_yticklabels(
    g.ax_heatmap.get_yticklabels(),
    rotation=0,
    fontsize=11,
    fontweight="bold"
)

g.ax_heatmap.set_xlabel("")
g.ax_heatmap.set_ylabel("")

g.ax_heatmap.set_title(
    "Hierarchical Heatmap of Financial Assets",
    fontsize=17,
    fontweight="bold",
    pad=20
)

# ------------------------------------------------------------
# 9. IDENTIFY CLUSTER BLOCKS IN HEATMAP ORDER
# ------------------------------------------------------------

# The heatmap uses the reordered row dendrogram indices
ordered_indices = g.dendrogram_row.reordered_ind

ordered_tickers = corr.index[ordered_indices]

# Reorder cluster labels to match the heatmap
cluster_lookup = cluster_df.set_index("Ticker")["Cluster"]

ordered_clusters = cluster_lookup.loc[
    ordered_tickers
].values

# Find contiguous blocks
blocks = []
start = 0

for i in range(1, len(ordered_clusters) + 1):

    if (
        i == len(ordered_clusters)
        or ordered_clusters[i] != ordered_clusters[start]
    ):

        blocks.append(
            (start, i - start, ordered_clusters[start])
        )

        start = i

# ------------------------------------------------------------
# 10. DRAW MAGENTA CLUSTER BOUNDARIES
# ------------------------------------------------------------

for start, size, cluster_id in blocks:

    rectangle = Rectangle(
        (start - 0.5, start - 0.5),
        size,
        size,
        fill=False,
        edgecolor="#E000D8",
        linewidth=3.5,
        zorder=20,
        clip_on=False
    )

    g.ax_heatmap.add_patch(rectangle)

# ------------------------------------------------------------
# 11. STYLE DENDROGRAMS
# ------------------------------------------------------------

for ax in [g.ax_row_dendrogram, g.ax_col_dendrogram]:

    for collection in ax.collections:
        collection.set_linewidth(1.8)

# ------------------------------------------------------------
# 12. FINAL LAYOUT
# ------------------------------------------------------------

g.fig.suptitle(
    "ASSET CORRELATION CLUSTERS",
    fontsize=20,
    fontweight="bold",
    y=1.02
)

g.fig.text(
    0.5,
    0.985,
    f"Pearson Correlation | Ward Linkage | "
    f"{len(ordered_tickers)} Assets | {PERIOD} History",
    ha="center",
    fontsize=11,
    color="dimgray"
)

plt.show()

# ------------------------------------------------------------
# 13. EXPORT DATA
# ------------------------------------------------------------

corr.to_csv("financial_asset_correlation.csv")

cluster_df.to_csv(
    "financial_asset_clusters.csv",
    index=False
)

print("\nHeatmap successfully generated.")
print("Correlation matrix and cluster assignments exported.")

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

