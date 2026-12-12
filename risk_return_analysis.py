# ============================================================
# MULTIDIMENSIONAL FINANCIAL VISUALIZATION
# VOLATILITY vs CAGR BUBBLE PLOT
# Assets included in visualization: 72 | SECTOR COLORS | MARKET CAP BUBBLE SIZES
# ============================================================

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------

START_DATE = "2021-01-01"
END_DATE = None

TRADING_DAYS = 252
RISK_FREE_RATE = 0.02

FIGURE_SIZE = (19, 12)
BUBBLE_SCALE = 2.2
MIN_BUBBLE_SIZE = 70
MAX_BUBBLE_SIZE = 1500


# ------------------------------------------------------------
# 2. ASSET UNIVERSE — 80 ASSETS
# ------------------------------------------------------------

ASSET_UNIVERSE = {

    "Technology": [
        "AAPL", "MSFT", "NVDA", "ORCL", "CRM",
        "AVGO", "AMD", "CSCO", "IBM", "QCOM"
    ],

    "Financials": [
        "JPM", "GS", "BAC", "MS", "WFC",
        "BLK", "C", "PNC", "USB", "SCHW"
    ],

    "Energy": [
        "XOM", "CVX", "COP", "SLB",
        "EOG", "MPC", "PSX", "OXY"
    ],

    "Healthcare": [
        "JNJ", "LLY", "UNH", "MRK", "ABBV",
        "PFE", "ABT", "TMO", "ISRG", "AMGN"
    ],

    "Consumer": [
        "WMT", "PG", "KO", "COST", "MCD",
        "HD", "NKE", "LOW", "TGT", "PM"
    ],

    "Industrials": [
        "CAT", "GE", "HON", "UPS", "DE",
        "RTX", "LMT", "UNP", "ETN", "WM"
    ],

    "REITs": [
        "PLD", "AMT", "EQIX", "O",
        "SPG", "PSA", "WELL", "CCI"
    ],

    "Communication": [
        "GOOGL", "META", "NFLX", "DIS", "T", "VZ"
    ],

    "ETFs": [
        "SPY", "QQQ", "IWM", "DIA",
        "TLT", "GLD", "XLE", "XLK"
    ]
}

TICKERS = [
    ticker
    for tickers in ASSET_UNIVERSE.values()
    for ticker in tickers
]

SECTOR_MAP = {
    ticker: sector
    for sector, tickers in ASSET_UNIVERSE.items()
    for ticker in tickers
}

assert len(TICKERS) == 80
assert len(set(TICKERS)) == 80


# ------------------------------------------------------------
# 3. DOWNLOAD ADJUSTED PRICE DATA
# ------------------------------------------------------------

raw = yf.download(
    TICKERS,
    start=START_DATE,
    end=END_DATE,
    auto_adjust=True,
    progress=False,
    threads=True
)

if isinstance(raw.columns, pd.MultiIndex):
    prices = raw["Close"].copy()
else:
    prices = raw[["Close"]].copy()
    prices.columns = TICKERS[:1]

prices = prices.dropna(axis=1, how="all")

# Daily logarithmic returns
returns = np.log(prices / prices.shift(1))

returns = returns.replace(
    [np.inf, -np.inf],
    np.nan
)

print("Price matrix:", prices.shape)
print("Return matrix:", returns.shape)


# ------------------------------------------------------------
# 4. CALCULATE CAGR AND ANNUALIZED VOLATILITY
# ------------------------------------------------------------

results = []

for ticker in prices.columns:

    price_series = prices[ticker].dropna()
    return_series = returns[ticker].dropna()

    if len(price_series) < 100:
        continue

    if len(return_series) < 100:
        continue

    # CAGR based on first and last available adjusted prices
    years = (
        (price_series.index[-1] - price_series.index[0]).days
        / 365.25
    )

    if years <= 0 or price_series.iloc[0] <= 0:
        continue

    cagr = (
        (price_series.iloc[-1] / price_series.iloc[0])
        ** (1 / years)
        - 1
    ) * 100

    # Annualized volatility
    volatility = (
        return_series.std() * np.sqrt(TRADING_DAYS) * 100
    )

    # Sharpe ratio
    annualized_return = return_series.mean() * TRADING_DAYS

    annualized_volatility = (
        return_series.std() * np.sqrt(TRADING_DAYS)
    )

    sharpe = (
        (annualized_return - RISK_FREE_RATE)
        / annualized_volatility
        if annualized_volatility > 0
        else np.nan
    )

    results.append({
        "Ticker": ticker,
        "Sector": SECTOR_MAP[ticker],
        "CAGR": cagr,
        "Volatility": volatility,
        "Sharpe": sharpe,
        "Observations": len(return_series)
    })

metrics = pd.DataFrame(results)


# ------------------------------------------------------------
# 5. RETRIEVE MARKET CAPITALIZATION
# ------------------------------------------------------------

market_caps = {}

for ticker in metrics["Ticker"]:

    try:
        info = yf.Ticker(ticker).fast_info
        market_caps[ticker] = info["market_cap"]

    except Exception:
        market_caps[ticker] = np.nan

metrics["Market_Cap"] = metrics["Ticker"].map(market_caps)

metrics["Market_Cap_Bn"] = (
    metrics["Market_Cap"] / 1e9
)

metrics = metrics.dropna(
    subset=[
        "CAGR",
        "Volatility",
        "Market_Cap_Bn"
    ]
).copy()

metrics = metrics[
    metrics["Market_Cap_Bn"] > 0
].copy()

print("\nAssets included in visualization:", len(metrics))


# ------------------------------------------------------------
# 6. VARIABLE BUBBLE SIZES
# ------------------------------------------------------------

# Logarithmic scaling prevents mega-cap stocks from
# overwhelming smaller companies.

log_market_cap = np.log1p(
    metrics["Market_Cap_Bn"]
)

normalized_sizes = (
    (log_market_cap - log_market_cap.min())
    / (log_market_cap.max() - log_market_cap.min())
    if log_market_cap.max() > log_market_cap.min()
    else pd.Series(0.5, index=metrics.index)
)

metrics["Bubble_Size"] = (
    MIN_BUBBLE_SIZE
    + normalized_sizes
    * (MAX_BUBBLE_SIZE - MIN_BUBBLE_SIZE)
)


# ------------------------------------------------------------
# 7. SECTOR COLOR PALETTE
# ------------------------------------------------------------

sector_colors = {
    "Technology": "#377EB8",
    "Financials": "#E41A1C",
    "Energy": "#FF7F00",
    "Healthcare": "#4DAF4A",
    "Consumer": "#984EA3",
    "Industrials": "#A65628",
    "REITs": "#F781BF",
    "Communication": "#17BECF",
    "ETFs": "#7F7F7F"
}


# ------------------------------------------------------------
# 8. CREATE MULTIDIMENSIONAL BUBBLE PLOT
# ------------------------------------------------------------

fig, ax = plt.subplots(
    figsize=FIGURE_SIZE,
    dpi=150
)

# Reference lines
ax.axhline(
    0,
    color="black",
    linewidth=1.2,
    linestyle="--",
    alpha=0.65,
    zorder=1
)

ax.axvline(
    metrics["Volatility"].median(),
    color="gray",
    linewidth=1.2,
    linestyle=":",
    alpha=0.8,
    zorder=1
)

ax.axhline(
    metrics["CAGR"].median(),
    color="gray",
    linewidth=1.2,
    linestyle=":",
    alpha=0.8,
    zorder=1
)

# Plot each sector separately
for sector, group in metrics.groupby("Sector"):

    ax.scatter(
        group["Volatility"],
        group["CAGR"],

        s=group["Bubble_Size"],

        c=sector_colors[sector],

        alpha=0.78,

        edgecolors="white",
        linewidths=1.5,

        label=sector,

        zorder=3
    )


# ------------------------------------------------------------
# 9. TICKER LABELS
# ------------------------------------------------------------

for _, row in metrics.iterrows():

    ax.annotate(
        row["Ticker"],

        xy=(
            row["Volatility"],
            row["CAGR"]
        ),

        xytext=(0, 0),

        textcoords="offset points",

        fontsize=8.5,
        fontweight="bold",

        color="black",

        ha="center",
        va="center",

        zorder=5
    )


# ------------------------------------------------------------
# 10. QUADRANT LABELS
# ------------------------------------------------------------

x_min, x_max = ax.get_xlim()
y_min, y_max = ax.get_ylim()

x_mid = metrics["Volatility"].median()
y_mid = metrics["CAGR"].median()

ax.text(
    0.02, 0.97,
    "LOWER VOLATILITY\nHIGHER CAGR",
    transform=ax.transAxes,
    fontsize=10,
    fontweight="bold",
    color="#238B45",
    va="top",
    alpha=0.85
)

ax.text(
    0.98, 0.97,
    "HIGHER VOLATILITY\nHIGHER CAGR",
    transform=ax.transAxes,
    fontsize=10,
    fontweight="bold",
    color="#2166AC",
    ha="right",
    va="top",
    alpha=0.85
)

ax.text(
    0.02, 0.03,
    "LOWER VOLATILITY\nLOWER CAGR",
    transform=ax.transAxes,
    fontsize=10,
    fontweight="bold",
    color="#777777",
    va="bottom",
    alpha=0.85
)

ax.text(
    0.98, 0.03,
    "HIGHER VOLATILITY\nLOWER CAGR",
    transform=ax.transAxes,
    fontsize=10,
    fontweight="bold",
    color="#D73027",
    ha="right",
    va="bottom",
    alpha=0.85
)


# ------------------------------------------------------------
# 11. MARKET CAP SIZE LEGEND
# ------------------------------------------------------------

cap_values = [
    10, 100, 500, 1000, 3000
]

cap_min = metrics["Market_Cap_Bn"].min()
cap_max = metrics["Market_Cap_Bn"].max()

legend_caps = [
    value for value in cap_values
    if cap_min <= value <= cap_max
]

if not legend_caps:
    legend_caps = [
        cap_min,
        (cap_min + cap_max) / 2,
        cap_max
    ]

def bubble_size(value):

    normalized = (
        np.log1p(value) - np.log1p(cap_min)
    ) / (
        np.log1p(cap_max) - np.log1p(cap_min)
    ) if cap_max > cap_min else 0.5

    return (
        MIN_BUBBLE_SIZE
        + normalized
        * (MAX_BUBBLE_SIZE - MIN_BUBBLE_SIZE)
    )

size_handles = []

for value in legend_caps:

    size_handles.append(
        ax.scatter(
            [],
            [],
            s=bubble_size(value),
            color="gray",
            alpha=0.55,
            edgecolors="white",
            label=f"${value:,.0f}B"
        )
    )


# ------------------------------------------------------------
# 12. LEGENDS
# ------------------------------------------------------------

sector_handles = [
    Line2D(
        [0], [0],
        marker="o",
        color="none",
        markerfacecolor=color,
        markeredgecolor="white",
        markersize=10,
        label=sector
    )
    for sector, color in sector_colors.items()
]

sector_legend = ax.legend(
    handles=sector_handles,
    title="Sector",
    loc="upper left",
    bbox_to_anchor=(1.01, 1.00),
    frameon=True,
    fontsize=9,
    title_fontsize=11
)

ax.add_artist(sector_legend)

ax.legend(
    handles=size_handles,
    title="Market Capitalization",
    loc="upper left",
    bbox_to_anchor=(1.01, 0.48),
    frameon=True,
    fontsize=12,
    title_fontsize=11,
    scatterpoints=1,
    labelspacing=1.5
)


# ------------------------------------------------------------
# 13. FORMATTING
# ------------------------------------------------------------

ax.set_title(
    "Multidimensional Financial Risk–Return Analysis",
    fontsize=21,
    fontweight="bold",
    pad=22
)

ax.text(
    0.5,
    1.015,
    "80 Financial Assets | Bubble Size = Market Cap | Color = Sector",
    transform=ax.transAxes,
    ha="center",
    fontsize=14,
    color="dimgray"
)

ax.set_xlabel(
    "Annualized Volatility (%)",
    fontsize=13,
    fontweight="bold",
    labelpad=12
)

ax.set_ylabel(
    "Compound Annual Growth Rate — CAGR (%)",
    fontsize=13,
    fontweight="bold",
    labelpad=12
)

ax.grid(
    True,
    linestyle="--",
    linewidth=0.6,
    alpha=0.25
)

ax.tick_params(
    axis="both",
    labelsize=10
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()

plt.savefig(
    "volatility_cagr_bubble_plot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ------------------------------------------------------------
# 14. EXPORT METRICS
# ------------------------------------------------------------

metrics.sort_values(
    "CAGR",
    ascending=False
).to_csv(
    "volatility_cagr_80_assets.csv",
    index=False
)

print("\nTOP 10 CAGR")
print(
    metrics[
        ["Ticker", "Sector", "CAGR", "Volatility", "Market_Cap_Bn"]
    ]
    .sort_values("CAGR", ascending=False)
    .head(10)
    .round(2)
    .to_string(index=False)
)

print("\nTOP 10 LOWEST VOLATILITY")
print(
    metrics[
        ["Ticker", "Sector", "CAGR", "Volatility", "Market_Cap_Bn"]
    ]
    .sort_values("Volatility")
    .head(10)
    .round(2)
    .to_string(index=False)
)

Price matrix: (1492, 80)
Return matrix: (1492, 80)

Assets included in visualization: 72
TOP 10 CAGR
Ticker      Sector  CAGR  Volatility  Market_Cap_Bn
   MPC      Energy 47.88       33.73          97.59
  NVDA  Technology 46.60       51.96        3040.15
   LLY  Healthcare 44.36       32.45        1226.73
  AVGO  Technology 43.58       43.27        1551.72
    GE Industrials 37.61       31.53         348.53
   XOM      Energy 30.61       27.16         656.75
  WELL       REITs 29.88       24.02         183.81
   AMD  Technology 28.84       57.08         686.29
   PSX      Energy 28.33       33.36          95.91
   COP      Energy 27.52       33.20         160.51

TOP 10 LOWEST VOLATILITY
Ticker        Sector  CAGR  Volatility  Market_Cap_Bn
    KO      Consumer 13.59       16.47         405.67
   JNJ    Healthcare 12.03       17.64         627.63
   MCD      Consumer  7.60       17.82         199.05
    PG      Consumer  6.75       17.92         403.60
     O         REITs  5.46       18.70          55.96
    WM   Industrials 15.27       18.80          96.36
    VZ Communication  2.69       21.88         198.38
   WMT      Consumer 18.54       21.96         984.27
  COST      Consumer 20.88       22.27         474.60
   HON   Industrials  3.96       22.52          72.93

