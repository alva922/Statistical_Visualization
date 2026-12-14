"""
Circular Dendrogram  |  hierarchical clustering of the treemap universe (self-contained)

Data    : EODHD APIs (your HIERARCHY, get_prices, get_market_cap, build_table, unchanged except
          for an lru_cache on get_prices so prices are downloaded only once)
Cluster : daily-return correlation -> d = sqrt(0.5 * (1 - rho)) -> average linkage
Layout  : root in the centre, securities on the outer rim (radial tree)
Leaf    : dot colour = return over WINDOW_DAYS, outer band = asset class
Branch  : asset-class colour if the whole subtree is one class, grey if mixed

pip install requests pandas numpy scipy matplotlib
"""

import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt
from datetime import date, timedelta
from functools import lru_cache
from matplotlib.cm import ScalarMappable
from matplotlib.colors import TwoSlopeNorm, to_hex
from matplotlib.lines import Line2D
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import squareform

API_KEY = "YOUR API KEY"          # <-- insert your key
BASE = "https://eodhd.com/api"

HORIZON_YEARS = 5                       # data pulled (same horizon as before)
WINDOW_DAYS = 365                       # window used to colour the leaves (e.g. 30, 90, 365)

LINKAGE_METHOD = "average"              # "average" or "complete" suit correlation distance
MIN_OBS = 60                            # minimum overlapping days for a pairwise correlation

# EODHD symbols use the TICKER.EXCHANGE format (US stocks/ETFs = .US, crypto = .CC)
HIERARCHY = {
    "Equities": {
        "Tech":        ["AAPL.US", "MSFT.US", "NVDA.US", "GOOGL.US"],
        "Financials":  ["JPM.US", "GS.US", "BAC.US", "V.US"],
        "Energy":      ["XOM.US", "CVX.US", "COP.US"],
        "Healthcare":  ["JNJ.US", "PFE.US", "UNH.US", "LLY.US"],
        "Staples":     ["PG.US", "KO.US", "WMT.US"],
    },
    "Crypto":      {"Digital Assets": ["BTC-USD.CC", "ETH-USD.CC"]},
    "Commodities": {"Precious Metals": ["GLD.US"]},
    "Fixed Income": {"Treasuries": ["TLT.US"]},
}

session = requests.Session()


# ----------------------------------------------------------------------------
# EODHD helpers
# ----------------------------------------------------------------------------
@lru_cache(maxsize=None)
def get_prices(symbol: str) -> pd.Series:
    """Daily adjusted close for the full horizon (cached per symbol)."""
    start = (date.today() - timedelta(days=365 * HORIZON_YEARS)).isoformat()
    r = session.get(
        f"{BASE}/eod/{symbol}",
        params={"api_token": API_KEY, "fmt": "json", "from": start, "period": "d"},
        timeout=30,
    )
    r.raise_for_status()
    df = pd.DataFrame(r.json())
    if df.empty:
        return pd.Series(dtype=float, name=symbol)
    s = df.set_index(pd.to_datetime(df["date"]))["adjusted_close"].astype(float)
    s.name = symbol
    return s


def get_market_cap(symbol: str):
    """Market cap from the fundamentals endpoint (None if not available)."""
    try:
        r = session.get(
            f"{BASE}/fundamentals/{symbol}",
            params={"api_token": API_KEY, "fmt": "json",
                    "filter": "Highlights::MarketCapitalization"},
            timeout=30,
        )
        r.raise_for_status()
        v = r.json()
        return float(v) if v not in (None, "", "NA") else None
    except Exception:
        return None


# ----------------------------------------------------------------------------
# Build the tidy table (one row per security)
# ----------------------------------------------------------------------------
def build_table() -> pd.DataFrame:
    rows = []
    for asset_class, sectors in HIERARCHY.items():
        for sector, symbols in sectors.items():
            for sym in symbols:
                px_s = get_prices(sym).dropna()
                if len(px_s) < 2:
                    print(f"skip {sym}: no price data")
                    continue
                window = px_s[px_s.index >= px_s.index[-1] - pd.Timedelta(days=WINDOW_DAYS)]
                ret = window.iloc[-1] / window.iloc[0] - 1
                rows.append(dict(
                    asset_class=asset_class, sector=sector,
                    ticker=sym.split(".")[0], symbol=sym,
                    ret=ret, cap=get_market_cap(sym),
                ))
    df = pd.DataFrame(rows)
    df["cap"] = pd.to_numeric(df["cap"], errors="coerce")
    fallback = df["cap"].median(skipna=True)
    if not np.isfinite(fallback):
        fallback = 1.0
    df["size"] = df["cap"].fillna(fallback).astype(float)   # ETFs / crypto get a median-sized tile
    df["ret_pct"] = (df["ret"] * 100).astype(float)
    return df


# ----------------------------------------------------------------------------
# Prices matrix + clustering
# ----------------------------------------------------------------------------
def build_prices(table: pd.DataFrame) -> pd.DataFrame:
    """Aligned price matrix for the securities in the table (uses the cached prices)."""
    series = {s: get_prices(s).dropna() for s in table["symbol"]}
    series = {s: p for s, p in series.items() if len(p) > MIN_OBS}
    prices = pd.concat(series, axis=1).sort_index()

    # crypto trades on weekends -> align everything to the equity calendar
    equity_days = pd.concat([p for s, p in series.items() if not s.endswith(".CC")], axis=1).index
    return prices.reindex(equity_days).ffill()


def cluster(prices: pd.DataFrame):
    rets = prices.pct_change().iloc[1:]
    corr = rets.corr(min_periods=MIN_OBS).fillna(0.0).to_numpy().copy()
    np.fill_diagonal(corr, 1.0)
    dist = np.sqrt(0.5 * (1.0 - np.clip(corr, -1, 1)))
    dist = (dist + dist.T) / 2
    np.fill_diagonal(dist, 0.0)
    return linkage(squareform(dist, checks=False), method=LINKAGE_METHOD)


# ----------------------------------------------------------------------------
# Plot
# ----------------------------------------------------------------------------
def plot_circular_dendrogram(table: pd.DataFrame, prices: pd.DataFrame):
    info = table.set_index("symbol")
    symbols = list(prices.columns)
    n = len(symbols)

    classes = list(HIERARCHY.keys())
    palette = dict(zip(classes, plt.get_cmap("tab10").colors))
    class_of = [info.loc[s, "asset_class"] for s in symbols]

    Z = cluster(prices)

    # leaf membership of every cluster id -> branch colour
    members = {i: [i] for i in range(n)}
    for i, (a, b, _, _) in enumerate(Z):
        members[n + i] = members[int(a)] + members[int(b)]

    def link_color(k):
        cls = {class_of[m] for m in members[k]}
        return to_hex(palette[cls.pop()]) if len(cls) == 1 else "#8b949e"

    R = dendrogram(Z, no_plot=True, link_color_func=link_color)

    order = R["leaves"]
    ymax = max(max(d) for d in R["dcoord"])
    R0 = 0.04
    to_theta = lambda x: 2 * np.pi * ((x - 5) / 10) / n
    to_r = lambda y: R0 + (1 - R0) * (1 - y / ymax)

    ret = info["ret"]                                   # window return (decimal) from build_table
    lim = float(np.nanpercentile(np.abs(ret), 95)) or 0.1
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
    cmap = plt.get_cmap("RdYlGn")

    fig = plt.figure(figsize=(13, 13), facecolor="#0e1117")
    ax = fig.add_subplot(111, projection="polar", facecolor="#0e1117")

    # branches
    for xs, ys, col in zip(R["icoord"], R["dcoord"], R["color_list"]):
        th = [to_theta(x) for x in xs]
        rr = [to_r(y) for y in ys]
        arc = np.linspace(th[1], th[2], 60)
        ax.plot([th[0], *arc, th[3]], [rr[0], *([rr[1]] * 60), rr[3]],
                color=col, lw=1.6, solid_capstyle="round")

    # leaves: dot, class band, label
    for i, idx in enumerate(order):
        sym = symbols[idx]
        th = to_theta(5 + 10 * i)
        ax.scatter(th, 1.0, s=140, color=cmap(norm(ret[sym])), edgecolor="#0e1117", zorder=5)
        ax.bar(th, 0.06, bottom=1.04, width=2 * np.pi / n * 0.92,
               color=palette[class_of[idx]], alpha=0.9, linewidth=0)

        deg = np.degrees(th) % 360
        flip = 90 < deg < 270
        ax.text(th, 1.13, f"{info.loc[sym, 'ticker']}\n{ret[sym]*100:+.0f}%",
                rotation=deg + 180 if flip else deg, rotation_mode="anchor",
                ha="right" if flip else "left", va="center",
                fontsize=8.5, color="#e6edf3")

    ax.set_ylim(0, 1.40)
    ax.set_axis_off()

    handles = [Line2D([0], [0], color=palette[c], lw=6, label=c) for c in classes]
    handles.append(Line2D([0], [0], color="#8b949e", lw=2, label="mixed cluster"))
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.05, -0.02),
              frameon=False, labelcolor="#c9d1d9", fontsize=9)

    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax,
                      orientation="horizontal", fraction=0.025, pad=0.02, shrink=0.4)
    cb.set_label(f"{WINDOW_DAYS}d return", color="#c9d1d9", fontsize=9)
    cb.ax.tick_params(colors="#c9d1d9", labelsize=8)
    cb.ax.xaxis.set_major_formatter(lambda v, _: f"{v*100:.0f}%")
    cb.outline.set_visible(False)

    fig.suptitle("Circular Dendrogram  |  hierarchical clustering on return correlation",
                 color="white", fontsize=16, fontweight="bold", y=0.95)
    return fig


if __name__ == "__main__":
    table = build_table()
    prices = build_prices(table)
    table = table[table["symbol"].isin(prices.columns)]      # drop anything without enough history
    fig = plot_circular_dendrogram(table, prices)
    fig.savefig("circular_dendrogram.png", dpi=180, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.show()
