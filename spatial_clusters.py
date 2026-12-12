# ============================================================
# SPATIAL CLUSTER MAP — 80 FINANCIAL ASSETS
# Geographic clustering of US-listed companies and ETFs
# ============================================================

import numpy as np
import pandas as pd
import yfinance as yf
import plotly.express as px

from sklearn.cluster import DBSCAN


# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------

START_DATE = "2021-01-01"
END_DATE = None

EARTH_RADIUS_KM = 6371.0

EPS_KM = 150
MIN_SAMPLES = 2

MAX_BUBBLE_SIZE = 40


# ------------------------------------------------------------
# 2. FINANCIAL UNIVERSE — 80 ASSETS
# ------------------------------------------------------------

companies = [

    # --------------------------------------------------------
    # TECHNOLOGY — 10
    # --------------------------------------------------------

    ("AAPL", "Apple", "Technology", "Cupertino", "CA", 37.3230, -122.0322),
    ("MSFT", "Microsoft", "Technology", "Redmond", "WA", 47.6740, -122.1215),
    ("NVDA", "NVIDIA", "Technology", "Santa Clara", "CA", 37.3541, -121.9552),
    ("ORCL", "Oracle", "Technology", "Austin", "TX", 30.2672, -97.7431),
    ("CRM", "Salesforce", "Technology", "San Francisco", "CA", 37.7749, -122.4194),
    ("AVGO", "Broadcom", "Technology", "Palo Alto", "CA", 37.4419, -122.1430),
    ("AMD", "AMD", "Technology", "Santa Clara", "CA", 37.3541, -121.9552),
    ("CSCO", "Cisco", "Technology", "San Jose", "CA", 37.3382, -121.8863),
    ("IBM", "IBM", "Technology", "Armonk", "NY", 41.1265, -73.7140),
    ("QCOM", "Qualcomm", "Technology", "San Diego", "CA", 32.7157, -117.1611),

    # --------------------------------------------------------
    # FINANCIALS — 10
    # --------------------------------------------------------

    ("JPM", "JPMorgan Chase", "Financials", "New York", "NY", 40.7128, -74.0060),
    ("GS", "Goldman Sachs", "Financials", "New York", "NY", 40.7128, -74.0060),
    ("BAC", "Bank of America", "Financials", "Charlotte", "NC", 35.2271, -80.8431),
    ("MS", "Morgan Stanley", "Financials", "New York", "NY", 40.7128, -74.0060),
    ("WFC", "Wells Fargo", "Financials", "San Francisco", "CA", 37.7749, -122.4194),
    ("BLK", "BlackRock", "Financials", "New York", "NY", 40.7128, -74.0060),
    ("C", "Citigroup", "Financials", "New York", "NY", 40.7128, -74.0060),
    ("PNC", "PNC Financial", "Financials", "Pittsburgh", "PA", 40.4406, -79.9959),
    ("USB", "US Bancorp", "Financials", "Minneapolis", "MN", 44.9778, -93.2650),
    ("SCHW", "Charles Schwab", "Financials", "Westlake", "TX", 32.9936, -97.1836),

    # --------------------------------------------------------
    # ENERGY — 8
    # --------------------------------------------------------

    ("XOM", "Exxon Mobil", "Energy", "Spring", "TX", 30.0799, -95.4172),
    ("CVX", "Chevron", "Energy", "Houston", "TX", 29.7604, -95.3698),
    ("COP", "ConocoPhillips", "Energy", "Houston", "TX", 29.7604, -95.3698),
    ("SLB", "SLB", "Energy", "Houston", "TX", 29.7604, -95.3698),
    ("EOG", "EOG Resources", "Energy", "Houston", "TX", 29.7604, -95.3698),
    ("MPC", "Marathon Petroleum", "Energy", "Findlay", "OH", 41.0442, -83.6499),
    ("PSX", "Phillips 66", "Energy", "Houston", "TX", 29.7604, -95.3698),
    ("OXY", "Occidental Petroleum", "Energy", "Houston", "TX", 29.7604, -95.3698),

    # --------------------------------------------------------
    # HEALTHCARE — 10
    # --------------------------------------------------------

    ("JNJ", "Johnson & Johnson", "Healthcare", "New Brunswick", "NJ", 40.4862, -74.4518),
    ("LLY", "Eli Lilly", "Healthcare", "Indianapolis", "IN", 39.7684, -86.1581),
    ("UNH", "UnitedHealth", "Healthcare", "Minnetonka", "MN", 44.9212, -93.4687),
    ("MRK", "Merck", "Healthcare", "Rahway", "NJ", 40.6082, -74.2776),
    ("ABBV", "AbbVie", "Healthcare", "North Chicago", "IL", 42.3256, -87.8412),
    ("PFE", "Pfizer", "Healthcare", "New York", "NY", 40.7128, -74.0060),
    ("ABT", "Abbott Laboratories", "Healthcare", "Abbott Park", "IL", 42.2917, -87.8573),
    ("TMO", "Thermo Fisher", "Healthcare", "Waltham", "MA", 42.3765, -71.2356),
    ("ISRG", "Intuitive Surgical", "Healthcare", "Sunnyvale", "CA", 37.3688, -122.0363),
    ("AMGN", "Amgen", "Healthcare", "Thousand Oaks", "CA", 34.1706, -118.8376),

    # --------------------------------------------------------
    # CONSUMER — 10
    # --------------------------------------------------------

    ("WMT", "Walmart", "Consumer", "Bentonville", "AR", 36.3729, -94.2088),
    ("PG", "Procter & Gamble", "Consumer", "Cincinnati", "OH", 39.1031, -84.5120),
    ("KO", "Coca-Cola", "Consumer", "Atlanta", "GA", 33.7490, -84.3880),
    ("COST", "Costco", "Consumer", "Issaquah", "WA", 47.5301, -122.0326),
    ("MCD", "McDonald's", "Consumer", "Chicago", "IL", 41.8781, -87.6298),
    ("HD", "Home Depot", "Consumer", "Atlanta", "GA", 33.7490, -84.3880),
    ("NKE", "Nike", "Consumer", "Beaverton", "OR", 45.4871, -122.8037),
    ("LOW", "Lowe's", "Consumer", "Mooresville", "NC", 35.5849, -80.8101),
    ("TGT", "Target", "Consumer", "Minneapolis", "MN", 44.9778, -93.2650),
    ("PM", "Philip Morris", "Consumer", "Stamford", "CT", 41.0534, -73.5387),

    # --------------------------------------------------------
    # INDUSTRIALS — 10
    # --------------------------------------------------------

    ("CAT", "Caterpillar", "Industrials", "Irving", "TX", 32.8140, -96.9489),
    ("GE", "GE Aerospace", "Industrials", "Evendale", "OH", 39.2567, -84.4172),
    ("HON", "Honeywell", "Industrials", "Charlotte", "NC", 35.2271, -80.8431),
    ("UPS", "UPS", "Industrials", "Atlanta", "GA", 33.7490, -84.3880),
    ("DE", "Deere & Company", "Industrials", "Moline", "IL", 41.5067, -90.5151),
    ("RTX", "RTX", "Industrials", "Arlington", "VA", 38.8816, -77.0910),
    ("LMT", "Lockheed Martin", "Industrials", "Bethesda", "MD", 38.9847, -77.0947),
    ("UNP", "Union Pacific", "Industrials", "Omaha", "NE", 41.2565, -95.9345),
    ("ETN", "Eaton", "Industrials", "Dublin", "IE", 53.3498, -6.2603),
    ("WM", "Waste Management", "Industrials", "Houston", "TX", 29.7604, -95.3698),

    # --------------------------------------------------------
    # REITS — 8
    # --------------------------------------------------------

    ("PLD", "Prologis", "REITs", "San Francisco", "CA", 37.7749, -122.4194),
    ("AMT", "American Tower", "REITs", "Boston", "MA", 42.3601, -71.0589),
    ("EQIX", "Equinix", "REITs", "Redwood City", "CA", 37.4852, -122.2364),
    ("O", "Realty Income", "REITs", "San Diego", "CA", 32.7157, -117.1611),
    ("SPG", "Simon Property", "REITs", "Indianapolis", "IN", 39.7684, -86.1581),
    ("PSA", "Public Storage", "REITs", "Glendale", "CA", 34.1425, -118.2551),
    ("WELL", "Welltower", "REITs", "Toledo", "OH", 41.6528, -83.5379),
    ("CCI", "Crown Castle", "REITs", "Houston", "TX", 29.7604, -95.3698),

    # --------------------------------------------------------
    # COMMUNICATION — 6
    # --------------------------------------------------------

    ("GOOGL", "Alphabet", "Communication", "Mountain View", "CA", 37.3861, -122.0839),
    ("META", "Meta Platforms", "Communication", "Menlo Park", "CA", 37.4530, -122.1817),
    ("NFLX", "Netflix", "Communication", "Los Gatos", "CA", 37.2358, -121.9624),
    ("DIS", "Walt Disney", "Communication", "Burbank", "CA", 34.1808, -118.3090),
    ("T", "AT&T", "Communication", "Dallas", "TX", 32.7767, -96.7970),
    ("VZ", "Verizon", "Communication", "New York", "NY", 40.7128, -74.0060),

    # --------------------------------------------------------
    # ETFs — 8
    # Locations represent sponsor headquarters
    # --------------------------------------------------------

    ("SPY", "SPDR S&P 500 ETF", "ETFs", "Boston", "MA", 42.3601, -71.0589),
    ("QQQ", "Invesco QQQ ETF", "ETFs", "Atlanta", "GA", 33.7490, -84.3880),
    ("IWM", "iShares Russell 2000 ETF", "ETFs", "New York", "NY", 40.7128, -74.0060),
    ("DIA", "SPDR Dow Jones ETF", "ETFs", "Boston", "MA", 42.3601, -71.0589),
    ("TLT", "iShares 20+ Year Treasury ETF", "ETFs", "New York", "NY", 40.7128, -74.0060),
    ("GLD", "SPDR Gold Shares", "ETFs", "Boston", "MA", 42.3601, -71.0589),
    ("XLE", "Energy Select Sector SPDR", "ETFs", "Boston", "MA", 42.3601, -71.0589),
    ("XLK", "Technology Select Sector SPDR", "ETFs", "Boston", "MA", 42.3601, -71.0589)
]

df = pd.DataFrame(
    companies,
    columns=[
        "Ticker", "Company", "Sector",
        "City", "State", "Lat", "Lon"
    ]
)

TICKERS = df["Ticker"].tolist()

assert len(TICKERS) == 80, "Expected exactly 80 assets"
assert df["Ticker"].is_unique, "Duplicate tickers detected"

print("Number of assets:", len(TICKERS))
print("\nAsset distribution:")
print(df.groupby("Sector")["Ticker"].count())


# ------------------------------------------------------------
# 3. DOWNLOAD HISTORICAL PRICE DATA
# ------------------------------------------------------------

prices_raw = yf.download(
    TICKERS,
    start=START_DATE,
    end=END_DATE,
    auto_adjust=True,
    progress=False,
    threads=True
)

if isinstance(prices_raw.columns, pd.MultiIndex):
    prices = prices_raw["Close"].copy()
else:
    prices = prices_raw[["Close"]].copy()
    prices.columns = TICKERS[:1]

prices = prices.dropna(axis=1, how="all")

returns = prices.pct_change(fill_method=None).dropna(how="all")

# Annualized arithmetic return
annualized_returns = returns.mean() * 252 * 100

# Valid daily observations
observations = returns.count()

print("\nPrice matrix:", prices.shape)
print("Return matrix:", returns.shape)


# ------------------------------------------------------------
# 4. RETRIEVE MARKET CAPITALIZATION
# ------------------------------------------------------------

market_caps = {}

for ticker in TICKERS:

    try:
        info = yf.Ticker(ticker).fast_info
        market_caps[ticker] = info["market_cap"]

    except Exception as error:
        print(f"Market cap unavailable for {ticker}: {error}")
        market_caps[ticker] = np.nan

df["Market_Cap"] = df["Ticker"].map(market_caps)

df["Annualized_Return"] = df["Ticker"].map(
    annualized_returns
)

df["Observations"] = df["Ticker"].map(observations)

# Convert market capitalization to billions
df["Market_Cap_Bn"] = df["Market_Cap"] / 1e9

# Retain assets with valid financial data
df = df.dropna(
    subset=["Market_Cap_Bn", "Annualized_Return"]
).copy()

df = df[df["Market_Cap_Bn"] > 0].copy()

print("\nAssets with available financial data:", len(df))


# ------------------------------------------------------------
# 5. DBSCAN GEOGRAPHIC CLUSTERING
# ------------------------------------------------------------

coordinates = np.radians(
    df[["Lat", "Lon"]].values
)

dbscan = DBSCAN(
    eps=EPS_KM / EARTH_RADIUS_KM,
    min_samples=MIN_SAMPLES,
    metric="haversine",
    algorithm="ball_tree"
)

df["Cluster"] = dbscan.fit_predict(coordinates)

# Name clusters by their DBSCAN identifier
df["Cluster_Label"] = df["Cluster"].apply(
    lambda x: (
        f"Cluster {x + 1}"
        if x >= 0
        else "Isolated Locations"
    )
)

n_clusters = len(set(df["Cluster"]) - {-1})
n_noise = int((df["Cluster"] == -1).sum())

print("\nNumber of geographic clusters:", n_clusters)
print("Number of isolated locations:", n_noise)


# ------------------------------------------------------------
# 6. VARIABLE BUBBLE SIZE — MARKET CAPITALIZATION
# ------------------------------------------------------------

# Square-root transformation makes large and small companies
# visually distinguishable without overwhelming the map.

df["Bubble_Size"] = np.sqrt(
    df["Market_Cap_Bn"]
)

# ------------------------------------------------------------
# 7. DIVERSE CLUSTER COLOR PALETTE
# ------------------------------------------------------------

cluster_names = sorted(
    df["Cluster_Label"].unique(),
    key=lambda x: (
        x == "Isolated Locations",
        x
    )
)

palette = (
    px.colors.qualitative.Alphabet
    + px.colors.qualitative.Dark24
    + px.colors.qualitative.Light24
)

color_map = {
    cluster: palette[i % len(palette)]
    for i, cluster in enumerate(cluster_names)
}

color_map["Isolated Locations"] = "#777777"


# ------------------------------------------------------------
# 8. INTERACTIVE SPATIAL CLUSTER MAP
# ------------------------------------------------------------

fig = px.scatter_geo(
    df,

    lat="Lat",
    lon="Lon",

    color="Cluster_Label",
    color_discrete_map=color_map,

    size="Bubble_Size",
    size_max=MAX_BUBBLE_SIZE,

    hover_name="Company",

    hover_data={
        "Ticker": True,
        "Sector": True,
        "City": True,
        "State": True,
        "Cluster_Label": True,
        "Market_Cap_Bn": ":.2f",
        "Annualized_Return": ":.2f",
        "Observations": True,
        "Bubble_Size": False,
        "Lat": False,
        "Lon": False,
        "Cluster": False
    },

    projection="albers usa",

    title="Spatial Clustering of 80 Financial Assets"
)


# ------------------------------------------------------------
# 9. MAP FORMATTING
# ------------------------------------------------------------

fig.update_geos(
    scope="usa",

    showland=True,
    landcolor="#F1F3F5",

    showocean=True,
    oceancolor="#E7EFF7",

    showlakes=True,
    lakecolor="#E7EFF7",

    showcountries=True,
    countrycolor="white",

    showsubunits=True,
    subunitcolor="white",

    showcoastlines=True,
    coastlinecolor="#A0A0A0",

    showframe=False
)

fig.update_traces(
    marker=dict(
        opacity=0.85,
        line=dict(
            color="white",
            width=1.5
        )
    )
)

fig.update_layout(
    template="plotly_white",

    title=dict(
        text=(
            "Spatial Clustering of 80 Financial Assets"
            "<br><sup>DBSCAN | "
            f"{EPS_KM} km geographic radius | "
            f"{n_clusters} geographic clusters</sup>"
        ),
        x=0.5,
        font=dict(size=21)
    ),

    legend_title="Geographic Clusters",

    height=850,

    margin=dict(
        l=20,
        r=20,
        t=100,
        b=30
    ),

    font=dict(
        family="Arial",
        size=12
    )
)

fig.show()


# ------------------------------------------------------------
# 10. GEOGRAPHIC CLUSTER SUMMARY
# ------------------------------------------------------------

summary = (
    df.groupby("Cluster_Label")
    .agg(
        Number_of_Assets=("Ticker", "count"),

        Total_Market_Cap_Bn=(
            "Market_Cap_Bn", "sum"
        ),

        Mean_Market_Cap_Bn=(
            "Market_Cap_Bn", "mean"
        ),

        Mean_Annualized_Return=(
            "Annualized_Return", "mean"
        ),

        Assets=(
            "Ticker",
            lambda x: ", ".join(x)
        )
    )
    .sort_values(
        "Total_Market_Cap_Bn",
        ascending=False
    )
)

print("\nGEOGRAPHIC CLUSTER SUMMARY")
print("=" * 85)
print(summary.round(2).to_string())


# ------------------------------------------------------------
# 11. SECTOR DISTRIBUTION BY CLUSTER
# ------------------------------------------------------------

sector_distribution = pd.crosstab(
    df["Cluster_Label"],
    df["Sector"]
)

print("\nSECTOR DISTRIBUTION")
print("=" * 85)
print(sector_distribution.to_string())


# ------------------------------------------------------------
# 12. EXPORT RESULTS
# ------------------------------------------------------------

df.to_csv(
    "spatial_clusters_80_assets.csv",
    index=False
)

summary.to_csv(
    "spatial_cluster_summary_80_assets.csv"
)

sector_distribution.to_csv(
    "spatial_cluster_sector_distribution.csv"
)

print("\nAll results exported successfully.")

GEOGRAPHIC CLUSTER SUMMARY
=====================================================================================
                    Number_of_Assets  Total_Market_Cap_Bn  Mean_Market_Cap_Bn  Mean_Annualized_Return                                                                     Assets
Cluster_Label                                                                                                                                                                   
Cluster 1                         13             16689.21             1283.79                   23.43  AAPL, NVDA, CRM, AVGO, AMD, CSCO, WFC, ISRG, PLD, EQIX, GOOGL, META, NFLX
Cluster 2                          2              3776.90             1888.45                   19.09                                                                 MSFT, COST
Cluster 3                         11              3527.88              320.72                   16.37                            IBM, JPM, GS, MS, BLK, C, JNJ, MRK, PFE, PM, VZ
Isolated Locations                 7              1888.83              269.83                   12.67                                          ORCL, PNC, WMT, NKE, DE, UNP, ETN
Cluster 8                          9              1658.11              184.23                   23.13                                 XOM, CVX, COP, SLB, EOG, PSX, OXY, WM, CCI
Cluster 10                         2              1300.75              650.38                   33.89                                                                   LLY, SPG
Cluster 11                         3               892.58              297.53                   12.08                                                             ABBV, ABT, MCD
Cluster 15                         3               842.98              280.99                    8.67                                                                KO, HD, UPS
Cluster 14                         2               752.53              376.27                   22.58                                                                     PG, GE
Cluster 7                          3               554.71              184.90                   16.83                                                               SCHW, CAT, T
Cluster 13                         3               544.71              181.57                   10.69                                                             AMGN, PSA, DIS
Cluster 5                          3               516.13              172.04                   10.31                                                              BAC, LOW, HON
Cluster 6                          3               472.60              157.53                    8.55                                                              USB, UNH, TGT
Cluster 16                         2               419.76              209.88                   19.57                                                                   RTX, LMT
Cluster 12                         2               338.39              169.19                    7.03                                                                   TMO, AMT
Cluster 9                          2               281.57              140.79                   37.02                                                                  MPC, WELL
Cluster 4                          2               221.05              110.52                    9.38                                                                    QCOM, O

SECTOR DISTRIBUTION
=====================================================================================
Sector              Communication  Consumer  Energy  Financials  Healthcare  Industrials  REITs  Technology
Cluster_Label                                                                                              
Cluster 1                       3         0       0           1           1            0      2           6
Cluster 10                      0         0       0           0           1            0      1           0
Cluster 11                      0         1       0           0           2            0      0           0
Cluster 12                      0         0       0           0           1            0      1           0
Cluster 13                      1         0       0           0           1            0      1           0
Cluster 14                      0         1       0           0           0            1      0           0
Cluster 15                      0         2       0           0           0            1      0           0
Cluster 16                      0         0       0           0           0            2      0           0
Cluster 2                       0         1       0           0           0            0      0           1
Cluster 3                       1         1       0           5           3            0      0           1
Cluster 4                       0         0       0           0           0            0      1           1
Cluster 5                       0         1       0           1           0            1      0           0
Cluster 6                       0         1       0           1           1            0      0           0
Cluster 7                       1         0       0           1           0            1      0           0
Cluster 8                       0         0       7           0           0            1      1           0
Cluster 9                       0         0       1           0           0            0      1           0
Isolated Locations              0         2       0           1           0            3      0           1

All results exported successfully.


