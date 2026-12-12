# ============================================================
# FINANCIAL CAPITAL FLOW DIAGRAM
# SANKEY VISUALIZATION — 80 FINANCIAL ASSETS
# ============================================================

import plotly.graph_objects as go
import pandas as pd
import numpy as np


# ------------------------------------------------------------
# 1. PORTFOLIO UNIVERSE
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


# ------------------------------------------------------------
# 2. ASSET CLASS MAPPING
# ------------------------------------------------------------

SECTOR_TO_CLASS = {

    "Technology": "Equities",
    "Financials": "Equities",
    "Energy": "Equities",
    "Healthcare": "Equities",
    "Consumer": "Equities",
    "Industrials": "Equities",
    "REITs": "Real Estate",
    "Communication": "Equities",
    "ETFs": "Exchange-Traded Funds"
}


# ------------------------------------------------------------
# 3. INDIVIDUAL SECURITY CAPITAL ALLOCATION
# ------------------------------------------------------------

# Illustrative allocation weights.
# Replace these with actual portfolio weights or holdings.

rng = np.random.default_rng(42)

asset_rows = []

for sector, tickers in ASSET_UNIVERSE.items():

    for ticker in tickers:

        asset_rows.append({
            "Ticker": ticker,
            "Sector": sector,
            "Asset_Class": SECTOR_TO_CLASS[sector],
            "Allocation": rng.uniform(0.25, 1.5)
        })

assets = pd.DataFrame(asset_rows)

# Normalize to 100% of portfolio
assets["Allocation"] = (
    assets["Allocation"]
    / assets["Allocation"].sum()
    * 100
)

print("Number of assets:", len(assets))
print("\nPortfolio allocation:")
print(assets.head())


# ------------------------------------------------------------
# 4. CREATE HIERARCHICAL FLOW DATA
# ------------------------------------------------------------

# Level 1: Portfolio
# Level 2: Asset classes
# Level 3: Sectors
# Level 4: Individual securities

portfolio_name = "Investment Portfolio"

links = []

for _, row in assets.iterrows():

    allocation = row["Allocation"]

    # Portfolio -> Asset class
    links.append({
        "Source": portfolio_name,
        "Target": row["Asset_Class"],
        "Value": allocation
    })

    # Asset class -> Sector
    links.append({
        "Source": row["Asset_Class"],
        "Target": row["Sector"],
        "Value": allocation
    })

    # Sector -> Individual security
    links.append({
        "Source": row["Sector"],
        "Target": row["Ticker"],
        "Value": allocation
    })

links_df = pd.DataFrame(links)

# Aggregate repeated flows
links_df = (
    links_df
    .groupby(["Source", "Target"], as_index=False)
    ["Value"]
    .sum()
)


# ------------------------------------------------------------
# 5. BUILD NODE LIST
# ------------------------------------------------------------

nodes = list(dict.fromkeys(
    links_df["Source"].tolist()
    + links_df["Target"].tolist()
))

node_indices = {
    node: i
    for i, node in enumerate(nodes)
}


# ------------------------------------------------------------
# 6. NODE COLORS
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

class_colors = {
    "Equities": "#1F4E79",
    "Real Estate": "#9B59B6",
    "Exchange-Traded Funds": "#34495E"
}

node_colors = []

for node in nodes:

    if node == portfolio_name:
        node_colors.append("#17202A")

    elif node in class_colors:
        node_colors.append(class_colors[node])

    elif node in sector_colors:
        node_colors.append(sector_colors[node])

    else:
        sector = assets.loc[
            assets["Ticker"] == node,
            "Sector"
        ].iloc[0]

        node_colors.append(sector_colors[sector])


# ------------------------------------------------------------
# 7. FLOW COLORS
# ------------------------------------------------------------

link_colors = []

for _, row in links_df.iterrows():

    target = row["Target"]

    if target in sector_colors:
        color = sector_colors[target]

    elif target in assets["Ticker"].values:
        sector = assets.loc[
            assets["Ticker"] == target,
            "Sector"
        ].iloc[0]

        color = sector_colors[sector]

    else:
        color = "#7F8C8D"

    link_colors.append(color.replace("#", "rgba(")
                       if False else color)


# ------------------------------------------------------------
# 8. COMPACT SANKEY DIAGRAM
# ------------------------------------------------------------

fig = go.Figure(
    data=[
        go.Sankey(

            arrangement="snap",

            node=dict(
                pad=7,              # Smaller vertical spacing
                thickness=10,       # Narrower flow nodes

                line=dict(
                    color="white",
                    width=0.5
                ),

                label=nodes,
                color=node_colors,

                hovertemplate="%{label}<extra></extra>"
            ),

            link=dict(
                source=[
                    node_indices[s]
                    for s in links_df["Source"]
                ],

                target=[
                    node_indices[t]
                    for t in links_df["Target"]
                ],

                value=links_df["Value"],
                color=link_colors,

                hovertemplate=(
                    "%{source.label} → %{target.label}"
                    "<br>Allocation: %{value:.2f}%"
                    "<extra></extra>"
                )
            )
        )
    ]
)


# ------------------------------------------------------------
# 9. COMPACT LAYOUT
# ------------------------------------------------------------

fig.update_layout(

    title=dict(
        text="Financial Capital Allocation Flow",
        x=0.5,
        font=dict(size=17)
    ),

    font=dict(
        size=8,
        family="Arial"
    ),

    autosize=True,

    height=750,

    margin=dict(
        l=8,
        r=8,
        t=55,
        b=8
    ),

    paper_bgcolor="white",
    plot_bgcolor="white"
)

fig.show(
    config={
        "responsive": True,
        "displayModeBar": True
    }
)


# ------------------------------------------------------------
# 10. EXPORT
# ------------------------------------------------------------

assets.to_csv(
    "financial_portfolio_allocation.csv",
    index=False
)

links_df.to_csv(
    "financial_capital_flows.csv",
    index=False
)

print("\nTotal portfolio allocation:",
      round(assets["Allocation"].sum(), 2), "%")

Number of assets: 80

Portfolio allocation:
  Ticker      Sector Asset_Class  Allocation
0   AAPL  Technology    Equities    1.723088
1   MSFT  Technology    Equities    1.130281
2   NVDA  Technology    Equities    1.872833
3   ORCL  Technology    Equities    1.587591
4    CRM  Technology    Equities    0.520448
