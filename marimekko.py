#The Marimekko chart

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

SECTORS = {
    "Technology": ["AAPL", "MSFT", "NVDA", "ORCL", "CRM"],
    "Financials": ["JPM", "GS", "BAC", "MS", "WFC"],
    "Energy": ["XOM", "CVX", "COP", "SLB"],
    "Healthcare": ["JNJ", "LLY", "UNH", "MRK", "ABBV"],
    "Consumer": ["WMT", "PG", "KO", "COST", "MCD"],
    "Industrials": ["GE", "CAT", "HON", "UPS", "WM"]
}

START_DATE = "2020-01-01"
END_DATE = None

# --------------------------------------------------
# 2. DOWNLOAD MARKET DATA
# --------------------------------------------------

tickers = [
    ticker
    for sector_tickers in SECTORS.values()
    for ticker in sector_tickers
]

data = yf.download(
    tickers,
    start=START_DATE,
    end=END_DATE,
    auto_adjust=True,
    progress=False,
    threads=True
)

prices = data["Close"].copy()
prices = prices.dropna(axis=1, how="all")

# --------------------------------------------------
# 3. CALCULATE ANNUALIZED RETURNS
# --------------------------------------------------

returns = prices.pct_change().dropna()

annualized_returns = (
    (1 + returns.mean()) ** 252 - 1
) * 100

# --------------------------------------------------
# 4. MARKET CAPITALIZATION
# --------------------------------------------------

market_caps = {}

for ticker in tickers:
    try:
        info = yf.Ticker(ticker).fast_info
        market_caps[ticker] = info["market_cap"]
    except Exception:
        market_caps[ticker] = np.nan

market_cap = pd.Series(market_caps).dropna()

# --------------------------------------------------
# 5. BUILD MARIMEKKO DATA
# --------------------------------------------------

records = []

for sector, sector_tickers in SECTORS.items():

    valid = [
        t for t in sector_tickers
        if t in market_cap.index
        and t in annualized_returns.index
    ]

    for ticker in valid:
        records.append({
            "Sector": sector,
            "Ticker": ticker,
            "Market_Cap": market_cap[ticker],
            "Return": annualized_returns[ticker]
        })

metrics = pd.DataFrame(records)

# Sector market capitalization
sector_caps = (
    metrics.groupby("Sector")["Market_Cap"]
    .sum()
)

# Sector widths as percentage of total market cap
sector_widths = sector_caps / sector_caps.sum()

# --------------------------------------------------
# 6. DIVERSE CONTINUOUS COLORMAP
# --------------------------------------------------

cmap = plt.cm.turbo

norm = plt.Normalize(
    vmin=0,#vmin=metrics["Return"].min(),
    vmax=70 #vmax=metrics["Return"].max()
)

# --------------------------------------------------
# 7. PLOT MARIMEKKO
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(18, 10))

x_position = 0

for sector in SECTORS:

    sector_data = metrics[
        metrics["Sector"] == sector
    ].copy()

    if sector_data.empty:
        continue

    width = sector_widths[sector]

    # Relative market cap within each sector
    sector_data["Relative_Weight"] = (
        sector_data["Market_Cap"]
        / sector_data["Market_Cap"].sum()
    )

    y_position = 0

    for _, row in sector_data.iterrows():

        height = row["Relative_Weight"]
        color = cmap(norm(row["Return"]))

        rect = plt.Rectangle(
            (x_position, y_position),
            width,
            height,
            facecolor=color,
            edgecolor="white",
            linewidth=2
        )

        ax.add_patch(rect)

        # Ticker label
        ax.text(
            x_position + width / 2,
            y_position + height / 2,
            row["Ticker"],
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
            color="white",
            path_effects=[
                path_effects.Stroke(
                    linewidth=2,
                    foreground="black"
                ),
                path_effects.Normal()
            ]
        )

        y_position += height

    # Sector label
    ax.text(
        x_position + width / 2,
        -0.055,
        sector,
        ha="center",
        va="top",
        fontsize=16,
        fontweight="bold"
    )

    # Sector boundary
    ax.axvline(
        x_position,
        color="black",
        linewidth=1.2
    )

    x_position += width

# --------------------------------------------------
# 8. COLORBAR
# --------------------------------------------------

sm = plt.cm.ScalarMappable(
    cmap=cmap,
    norm=norm
)

sm.set_array([])

cbar = fig.colorbar(
    sm,
    ax=ax,
    fraction=0.025,
    pad=0.02
)

cbar.set_label(
    "Annualized Return (%)",
    fontsize=12,
    fontweight="bold"
)

# --------------------------------------------------
# 9. FORMATTING
# --------------------------------------------------

ax.set_xlim(0, 1)
ax.set_ylim(-0.09, 1)

ax.set_title(
    "Marimekko Chart — Equity Market Structure",
    fontsize=17,
    fontweight="bold",
    pad=20
)

ax.set_xlabel(
    "Sector Share of Total Market Capitalization",
    fontsize=12
)

ax.set_ylabel(
    "Relative Market Capitalization Within Sector",
    fontsize=12
)

ax.set_xticks([])
ax.set_yticks([])

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_visible(False)

plt.tight_layout()
plt.show()

# --------------------------------------------------
# 10. SECTOR SUMMARY
# --------------------------------------------------

print("\nSector Market Capitalization Weights:")

print(
    (sector_widths * 100)
    .round(2)
    .sort_values(ascending=False)
)

Sector Market Capitalization Weights:
Sector
Technology     55.40
Healthcare     14.23
Consumer       11.58
Financials      8.65
Energy          6.12
Industrials     4.03
Name: Market_Cap, dtype: float64
