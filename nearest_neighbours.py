from scipy.spatial.distance import cdist
import numpy as np
import pandas as pd

# Asset-class colour palette
palette = {
    "US Mega/Large Cap": "#228833",
    "US Index/Sector ETF": "#7A8797",
    "International Equity": "#66AADD",
    "Fixed Income": "#4477AA",
    "Commodities": "#DDAA33",
    "Real Assets": "#AA7744",
    "Crypto": "#9467BD",
    "FX": "#39734D",
    "Volatility": "#D62728"
}

# Calculate distances
D = cdist(coords[["x", "y"]], coords[["x", "y"]])
np.fill_diagonal(D, np.inf)

# Build table
rows = []

for i, ticker in enumerate(coords.index):
    nearest = np.argsort(D[i])[:3]

    rows.append({
        "Asset": ticker,
        "Asset Class": coords.loc[ticker, "cls"],
        "Nearest 1": coords.index[nearest[0]],
        "Distance 1": D[i, nearest[0]],
        "Nearest 2": coords.index[nearest[1]],
        "Distance 2": D[i, nearest[1]],
        "Nearest 3": coords.index[nearest[2]],
        "Distance 3": D[i, nearest[2]]
    })

nearest_df = pd.DataFrame(rows)

# Colour formatting
def style_asset_class(value):
    color = palette.get(value, "#30363d")
    return f"background-color: {color}; color: white; font-weight: bold"

def style_ticker(value):
    return (
        "background-color: #263445; "
        "color: #E6EDF3; font-weight: bold; text-align: center"
    )

def style_distance(value):
    return (
        "background-color: #17212D; "
        "color: #66D9EF; text-align: center"
    )

styled = (
    nearest_df.style
    .map(style_asset_class, subset=["Asset Class"])
    .map(style_ticker, subset=["Asset"])
    .map(style_ticker, subset=["Nearest 1", "Nearest 2", "Nearest 3"])
    .map(style_distance, subset=["Distance 1", "Distance 2", "Distance 3"])
    .format({
        "Distance 1": "{:.4f}",
        "Distance 2": "{:.4f}",
        "Distance 3": "{:.4f}"
    })
    .set_caption("THREE NEAREST NEIGHBOURS — MDS EMBEDDING")
    .set_table_styles([
        {
            "selector": "caption",
            "props": [
                ("caption-side", "top"),
                ("color", "white"),
                ("font-size", "18px"),
                ("font-weight", "bold"),
                ("padding", "12px")
            ]
        },
        {
            "selector": "th",
            "props": [
                ("background-color", "#0E1117"),
                ("color", "white"),
                ("padding", "10px"),
                ("text-align", "center"),
                ("border", "1px solid #30363D")
            ]
        },
        {
            "selector": "td",
            "props": [
                ("padding", "8px"),
                ("border", "1px solid #30363D")
            ]
        }
    ])
    .hide(axis="index")
)

display(styled)

# Export to HTML
styled.to_html("voronoi_nearest_neighbours.html")
