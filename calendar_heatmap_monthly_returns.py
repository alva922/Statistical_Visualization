# ============================================================
# SPY MONTHLY RETURNS CALENDAR HEATMAP
# YEAR x MONTH
# DATA SOURCE: YAHOO FINANCE
# ============================================================

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import seaborn as sns

from matplotlib.colors import TwoSlopeNorm


# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------

TICKER = "SPY"

START_DATE = "2000-01-01"
END_DATE = None

FIGURE_SIZE = (16, 11)


# ------------------------------------------------------------
# 2. DOWNLOAD ADJUSTED PRICE DATA
# ------------------------------------------------------------

data = yf.download(
    TICKER,
    start=START_DATE,
    end=END_DATE,
    auto_adjust=True,
    progress=False
)

if isinstance(data.columns, pd.MultiIndex):
    prices = data["Close"].iloc[:, 0]
else:
    prices = data["Close"]

prices = prices.dropna()

print("Ticker:", TICKER)
print("Start:", prices.index.min().date())
print("End:", prices.index.max().date())


# ------------------------------------------------------------
# 3. CALCULATE MONTHLY RETURNS
# ------------------------------------------------------------

# Use month-end prices, including the final available
# trading day of each calendar month.

monthly_prices = prices.resample("ME").last()

monthly_returns = monthly_prices.pct_change() * 100

monthly_returns = monthly_returns.dropna()

monthly_returns.name = "Monthly_Return"


# ------------------------------------------------------------
# 4. CREATE YEAR x MONTH MATRIX
# ------------------------------------------------------------

monthly_returns_df = monthly_returns.to_frame()

monthly_returns_df["Year"] = (
    monthly_returns_df.index.year
)

monthly_returns_df["Month"] = (
    monthly_returns_df.index.month
)

heatmap_data = monthly_returns_df.pivot(
    index="Year",
    columns="Month",
    values="Monthly_Return"
)

# Ensure all 12 months are represented
heatmap_data = heatmap_data.reindex(
    columns=range(1, 13)
)

heatmap_data.columns = [
    "Jan", "Feb", "Mar", "Apr",
    "May", "Jun", "Jul", "Aug",
    "Sep", "Oct", "Nov", "Dec"
]


# ------------------------------------------------------------
# 5. COLOR NORMALIZATION
# ------------------------------------------------------------

# Symmetric color scale centered at zero
max_abs = np.nanmax(
    np.abs(heatmap_data.values)
)

norm = TwoSlopeNorm(
    vmin=-max_abs,
    vcenter=0,
    vmax=max_abs
)


# ------------------------------------------------------------
# 6. CREATE CALENDAR HEATMAP
# ------------------------------------------------------------

fig, ax = plt.subplots(
    figsize=FIGURE_SIZE,
    dpi=150
)

sns.heatmap(
    heatmap_data,

    ax=ax,

    cmap="RdYlGn",

    norm=norm,

    annot=True,
    fmt=".1f",

    annot_kws={
        "fontsize": 8,
        "fontweight": "bold"
    },

    linewidths=1.2,
    linecolor="white",

    mask=heatmap_data.isna(),

    cbar_kws={
        "label": "Monthly Return (%)",
        "shrink": 0.8,
        "pad": 0.025
    }
)


# ------------------------------------------------------------
# 7. FORMATTING
# ------------------------------------------------------------

ax.set_title(
    f"{TICKER} — Monthly Returns Calendar Heatmap",
    fontsize=20,
    fontweight="bold",
    pad=22
)

ax.set_xlabel(
    "Calendar Month",
    fontsize=13,
    fontweight="bold",
    labelpad=12
)

ax.set_ylabel(
    "Calendar Year",
    fontsize=13,
    fontweight="bold",
    labelpad=12
)

ax.tick_params(
    axis="x",
    labelsize=11,
    rotation=0
)

ax.tick_params(
    axis="y",
    labelsize=10,
    rotation=0
)

ax.collections[0].colorbar.ax.tick_params(
    labelsize=10
)

ax.collections[0].colorbar.set_label(
    "Monthly Return (%)",
    fontsize=12,
    fontweight="bold"
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()

plt.savefig(
    f"{TICKER}_monthly_returns_calendar.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ------------------------------------------------------------
# 8. MONTHLY SEASONALITY SUMMARY
# ------------------------------------------------------------

seasonality = pd.DataFrame({
    "Mean Return": heatmap_data.mean(),
    "Median Return": heatmap_data.median(),
    "Positive Months (%)": (
        heatmap_data.gt(0).mean() * 100
    ),
    "Best Return": heatmap_data.max(),
    "Worst Return": heatmap_data.min()
})

print("\nMONTHLY SEASONALITY")
print(seasonality.round(2))


# ------------------------------------------------------------
# 9. ANNUAL PERFORMANCE SUMMARY
# ------------------------------------------------------------

annual_returns = (
    (1 + monthly_returns / 100)
    .groupby(monthly_returns.index.year)
    .prod()
    .sub(1)
    * 100
)

print("\nANNUAL RETURNS")
print(annual_returns.round(2))


# ------------------------------------------------------------
# 10. EXPORT DATA
# ------------------------------------------------------------

heatmap_data.to_csv(
    f"{TICKER}_monthly_returns_matrix.csv"
)

seasonality.to_csv(
    f"{TICKER}_monthly_seasonality.csv"
)

print("\nMonthly calendar heatmap completed.")

Ticker: SPY
Start: 2000-01-03
End: 2026-12-10

MONTHLY SEASONALITY
     Mean Return  Median Return  Positive Months (%)  Best Return  \
Jan         0.33           1.49                51.85         8.01   
Feb        -0.27          -0.08                48.15         5.62   
Mar         0.94           1.16                66.67         9.69   
Apr         2.00           1.26                70.37        12.70   
May         1.04           1.51                70.37         6.28   
Jun        -0.00           0.35                59.26         6.96   
Jul         1.60           1.80                70.37         9.21   
Aug         0.44           1.28                66.67         6.98   
Sep        -1.16           0.01                51.85         8.96   
Oct         1.29           1.36                59.26        10.91   
Nov         2.23           2.75                74.07        10.88   
Dec         0.49           0.98                62.96         6.69   

     Worst Return  
Jan         -8.21  
Feb        -10.74  
Mar        -12.49  
Apr         -8.78  
May         -7.95  
Jun         -8.36  
Jul         -7.88  
Aug         -6.10  
Sep        -10.49  
Oct        -16.52  
Nov         -7.47  
Dec         -8.80  

ANNUAL RETURNS
Date
2000    -5.01
2001   -11.76
2002   -21.58
2003    28.18
2004    10.70
2005     4.83
2006    15.85
2007     5.15
2008   -36.80
2009    26.35
2010    15.06
2011     1.89
2012    15.99
2013    32.31
2014    13.46
2015     1.23
2016    12.00
2017    21.71
2018    -4.57
2019    31.22
2020    18.33
2021    28.73
2022   -18.18
2023    26.18
2024    24.89
2025    17.72
2026     4.41
Name: Monthly_Return, dtype: float64

Monthly calendar heatmap completed.
