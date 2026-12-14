"""
Standard Treemap  |  Asset Class -> Sector -> Security
Data: EODHD APIs 5y horizon 

Tile size  = market capitalisation (falls back to the median cap when unavailable,
             e.g. ETFs / crypto, so they still get a visible tile)
Tile colour = total return over WINDOW_DAYS (diverging, centred at 0)

pip install requests pandas numpy plotly
"""

import numpy as np
import pandas as pd
import requests
import plotly.graph_objects as go
from datetime import date, timedelta

API_KEY = "YOUR API KEY"          # <-- insert your key
BASE = "https://eodhd.com/api"

HORIZON_YEARS = 5                       # data pulled (same horizon as before)
WINDOW_DAYS = 365                       # window used to colour the tiles (e.g. 30, 90, 365)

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
def get_prices(symbol: str) -> pd.Series:
    """Daily adjusted close for the full horizon."""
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
# Plot (explicit node tree -> no pandas groupby inside plotly.express)
# ----------------------------------------------------------------------------
def build_nodes(df: pd.DataFrame) -> pd.DataFrame:
    """One row per tile: root, asset classes, sectors, securities."""
    root = "Portfolio"

    def wmean(g):
        return float(np.average(g["ret_pct"], weights=g["size"]))

    nodes = [dict(id=root, label=root, parent="", value=float(df["size"].sum()),
                  ret=wmean(df), hover=f"{root}<br>Return: {wmean(df):.2f}%")]

    for ac, g_ac in df.groupby("asset_class", sort=False):
        ac_id = f"{root}/{ac}"
        nodes.append(dict(id=ac_id, label=ac, parent=root, value=float(g_ac["size"].sum()),
                          ret=wmean(g_ac), hover=f"{ac}<br>Return: {wmean(g_ac):.2f}%"))
        for sec, g_s in g_ac.groupby("sector", sort=False):
            s_id = f"{ac_id}/{sec}"
            nodes.append(dict(id=s_id, label=sec, parent=ac_id, value=float(g_s["size"].sum()),
                              ret=wmean(g_s), hover=f"{sec}<br>Return: {wmean(g_s):.2f}%"))
            for _, r in g_s.iterrows():
                cap = "n/a" if pd.isna(r["cap"]) else f"{r['cap']:,.0f}"
                nodes.append(dict(
                    id=f"{s_id}/{r['ticker']}", label=r["ticker"], parent=s_id,
                    value=float(r["size"]), ret=float(r["ret_pct"]),
                    hover=f"{r['symbol']}<br>Return: {r['ret_pct']:.2f}%<br>Mkt cap: {cap}"))
    return pd.DataFrame(nodes)


def plot_treemap(df: pd.DataFrame):
    nodes = build_nodes(df)
    lim = float(np.nanpercentile(np.abs(df["ret_pct"]), 95)) or 10

    fig = go.Figure(go.Treemap(
        ids=nodes["id"], labels=nodes["label"], parents=nodes["parent"],
        values=nodes["value"], branchvalues="total",
        text=[f"{v:.1f}%" for v in nodes["ret"]],
        texttemplate="<b>%{label}</b><br>%{text}",
        hovertext=nodes["hover"], hoverinfo="text",
        marker=dict(
            colors=nodes["ret"], colorscale="RdYlGn", cmin=-lim, cmax=lim, cmid=0,
            colorbar=dict(title="Return %", ticksuffix="%"),
            line=dict(width=1.5, color="#0e1117"),
        ),
        root_color="#0e1117",
    ))
    fig.update_layout(
        title=f"Portfolio Treemap  |  Asset Class > Sector > Security  "
              f"(colour = {WINDOW_DAYS}d return, size = market cap)",
        template="plotly_dark", paper_bgcolor="#0e1117",
        margin=dict(t=60, l=10, r=10, b=10), height=800,
    )
    return fig


if __name__ == "__main__":
    table = build_table()
    print(table[["asset_class", "sector", "symbol", "ret_pct", "cap"]].round(2))
    fig = plot_treemap(table)
    fig.write_html("treemap.html")
    fig.show()

asset_class           sector      symbol  ret_pct           cap
0       Equities             Tech     AAPL.US    22.90  4.961723e+12
1       Equities             Tech     MSFT.US    -6.96  3.279408e+12
2       Equities             Tech     NVDA.US   -31.40  3.032139e+12
3       Equities             Tech    GOOGL.US   -14.83  3.343722e+12
4       Equities       Financials      JPM.US    -0.35  8.051277e+11
5       Equities       Financials       GS.US    -9.25  2.280479e+11
6       Equities       Financials      BAC.US   -14.28  3.127175e+11
7       Equities       Financials        V.US    33.21  8.025995e+11
8       Equities           Energy      XOM.US    38.26  6.567956e+11
9       Equities           Energy      CVX.US    43.81  4.099194e+11
10      Equities           Energy      COP.US    43.69  1.598517e+11
11      Equities       Healthcare      JNJ.US    27.16  6.191362e+11
12      Equities       Healthcare      PFE.US    16.09  1.617049e+11
13      Equities       Healthcare      UNH.US     8.15  3.100417e+11
14      Equities       Healthcare      LLY.US    38.71  1.220303e+12
15      Equities          Staples       PG.US    27.86  4.026685e+11
16      Equities          Staples       KO.US    38.97  4.094551e+11
17      Equities          Staples      WMT.US    10.81  9.867998e+11
18        Crypto   Digital Assets  BTC-USD.CC   -49.68           NaN
19        Crypto   Digital Assets  ETH-USD.CC   -55.30           NaN
20   Commodities  Precious Metals      GLD.US   -13.09           NaN
21  Fixed Income       Treasuries      TLT.US    -3.27           NaN
