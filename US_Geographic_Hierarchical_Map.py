"""
US Geographic Hierarchical Map  |  financial information across nested geographic regions
Hierarchy : Nation -> Census Region (4) -> Census Division (9) -> State (50 + DC) -> Company

Data      : ~130 large US-listed companies, assigned to their HQ state (hard-coded below, verify/edit),
            with 1y price return and market cap from yfinance.
Metric    : market-cap-weighted 1y return of the companies headquartered inside each geographic unit.
Left      : choropleth map; the buttons re-colour every state by the value of its State / Division /
            Region / Nation, so you can zoom the "level of aggregation" up and down.
Right     : treemap of the same hierarchy (tile size = market cap, colour = 1y return);
            click a region to zoom in, click a state to reveal its companies.

pip install yfinance pandas numpy plotly
"""

import numpy as np
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from concurrent.futures import ThreadPoolExecutor

PERIOD = "1y"

# ----------------------------------------------------------------------------
# Geographic hierarchy (US Census Bureau regions and divisions)
# ----------------------------------------------------------------------------
DIVISIONS = {   # division: (region, [states])
    "New England":        ("Northeast", ["CT", "ME", "MA", "NH", "RI", "VT"]),
    "Middle Atlantic":    ("Northeast", ["NJ", "NY", "PA"]),
    "East North Central": ("Midwest",   ["IL", "IN", "MI", "OH", "WI"]),
    "West North Central": ("Midwest",   ["IA", "KS", "MN", "MO", "NE", "ND", "SD"]),
    "South Atlantic":     ("South",     ["DE", "DC", "FL", "GA", "MD", "NC", "SC", "VA", "WV"]),
    "East South Central": ("South",     ["AL", "KY", "MS", "TN"]),
    "West South Central": ("South",     ["AR", "LA", "OK", "TX"]),
    "Mountain":           ("West",      ["AZ", "CO", "ID", "MT", "NV", "NM", "UT", "WY"]),
    "Pacific":            ("West",      ["AK", "CA", "HI", "OR", "WA"]),
}
STATE_DIV = {s: d for d, (_, sts) in DIVISIONS.items() for s in sts}
STATE_REG = {s: DIVISIONS[d][0] for s, d in STATE_DIV.items()}
NATION = "United States"

# ----------------------------------------------------------------------------
# Company -> HQ state (approximate; edit freely)
# ----------------------------------------------------------------------------
HQ_STATE = {
    # Technology / communication
    "AAPL": "CA", "MSFT": "WA", "NVDA": "CA", "GOOGL": "CA", "META": "CA", "AMZN": "WA", "TSLA": "TX",
    "INTC": "CA", "AMD": "CA", "CSCO": "CA", "ADBE": "CA", "CRM": "CA", "QCOM": "CA", "AVGO": "CA",
    "TXN": "TX", "IBM": "NY", "NFLX": "CA", "PYPL": "CA", "UBER": "CA", "MU": "ID", "INTU": "CA",
    "NOW": "CA", "AMAT": "CA", "PANW": "CA", "DELL": "TX", "HPQ": "CA", "WDAY": "CA", "T": "TX",
    "VZ": "NY", "TMUS": "WA", "CMCSA": "PA", "CHTR": "CT", "DIS": "CA", "MSI": "IL",
    # Financials
    "JPM": "NY", "BAC": "NC", "WFC": "CA", "C": "NY", "GS": "NY", "MS": "NY", "BLK": "NY", "AXP": "NY",
    "V": "CA", "MA": "NY", "SCHW": "TX", "USB": "MN", "PNC": "PA", "TFC": "NC", "COF": "VA",
    "BRK-B": "NE", "MET": "NY", "PRU": "NJ", "AIG": "NY", "TRV": "NY", "ALL": "IL", "PGR": "OH",
    "SPGI": "NY", "CME": "IL", "ICE": "GA", 
    # Health care
    "JNJ": "NJ", "PFE": "NY", "MRK": "NJ", "ABBV": "IL", "LLY": "IN", "UNH": "MN", "CVS": "RI",
    "CI": "CT", "ELV": "IN", "HUM": "KY", "TMO": "MA", "ABT": "IL", "DHR": "DC", "AMGN": "CA",
    "GILD": "CA", "BMY": "NJ", "ISRG": "CA", "VRTX": "MA", "REGN": "NY", "BDX": "NJ", "SYK": "MI",
    "BSX": "MA", "HCA": "TN", "CAH": "OH", "MCK": "TX",
    # Consumer
    "WMT": "AR", "COST": "WA", "HD": "GA", "LOW": "NC", "TGT": "MN", "NKE": "OR", "SBUX": "WA",
    "MCD": "IL", "KO": "GA", "PEP": "NY", "PG": "OH", "CL": "NY", "KMB": "TX", "MDLZ": "IL",
    "GIS": "MN", "KHC": "IL", "MO": "VA", "F": "MI", "GM": "MI", "MAR": "MD", "BKNG": "CT",
    "ABNB": "CA", "DG": "TN", "DLTR": "VA", "YUM": "KY", "EL": "NY", "HSY": "PA", "STZ": "NY",
    "KR": "OH", "LVS": "NV", "MGM": "NV",
    # Industrials / energy / materials / utilities / real estate
    "BA": "VA", "CAT": "TX", "GE": "MA", "HON": "NC", "UPS": "GA", "FDX": "TN", "LMT": "MD",
    "RTX": "VA", "DE": "IL", "MMM": "MN", "UNP": "NE", "CSX": "FL", "NSC": "VA", "DAL": "GA",
    "UAL": "IL", "LUV": "TX", "WM": "TX", "EMR": "MO", "ITW": "IL", "XOM": "TX", "COP": "TX",
    "EOG": "TX", "SLB": "TX", "OXY": "TX", "PSX": "TX", "MPC": "OH", "VLO": "TX", "KMI": "TX",
    "WMB": "OK", "OKE": "OK", "NEE": "FL", "DUK": "NC", "SO": "GA", "D": "VA", "AEP": "OH",
    "EXC": "IL", "PCG": "CA", "EIX": "CA", "APD": "PA", "SHW": "OH", "ECL": "MN", "DOW": "MI",
    "NUE": "NC", "FCX": "AZ", "NEM": "CO", "AMT": "MA", "PLD": "CA", "EQIX": "CA", "SPG": "IN",
    "O": "CA", "PSA": "CA", "WELL": "OH", "DLR": "TX",
}


# ----------------------------------------------------------------------------
# Data (yfinance)
# ----------------------------------------------------------------------------
def _market_cap(ticker: str):
    try:
        fi = yf.Ticker(ticker).fast_info
        cap = fi["market_cap"]
        return float(cap) if cap else np.nan
    except Exception:
        return np.nan


def load_companies() -> pd.DataFrame:
    tickers = list(HQ_STATE)
    px = yf.download(tickers, period=PERIOD, auto_adjust=True, progress=False)["Close"]
    px = px.dropna(axis=1, how="all")
    ret = px.apply(lambda s: s.dropna().iloc[-1] / s.dropna().iloc[0] - 1)

    with ThreadPoolExecutor(max_workers=8) as ex:
        caps = dict(zip(tickers, ex.map(_market_cap, tickers)))

    df = pd.DataFrame({"ticker": ret.index, "ret": ret.values})
    df["state"] = df["ticker"].map(HQ_STATE)
    df["cap"] = df["ticker"].map(caps)
    n_missing = df["cap"].isna().sum()
    if n_missing:
        print(f"market cap unavailable for {n_missing} tickers -> using the median cap")
        df["cap"] = df["cap"].fillna(df["cap"].median())
    missing = sorted(set(tickers) - set(df["ticker"]))
    if missing:
        print("no price data for:", missing)
    return df


# ----------------------------------------------------------------------------
# Aggregation up the hierarchy
# ----------------------------------------------------------------------------
def add_levels(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["division"] = df["state"].map(STATE_DIV)
    df["region"] = df["state"].map(STATE_REG)
    df["nation"] = NATION
    return df


def rollup(df: pd.DataFrame, level: str) -> pd.DataFrame:
    """Cap-weighted return, total cap, count and top companies for each unit of one level."""
    total = df["cap"].sum()
    rows = {}
    for g, d in df.groupby(level):
        rows[g] = dict(
            cap=d["cap"].sum(), share=100 * d["cap"].sum() / total, n=len(d),
            ret=100 * np.average(d["ret"], weights=d["cap"]),
            top=", ".join(d.nlargest(3, "cap")["ticker"]),
        )
    return pd.DataFrame(rows).T


# ----------------------------------------------------------------------------
# Figure
# ----------------------------------------------------------------------------
LEVELS = [("State", "state"), ("Division", "division"), ("Region", "region"), ("Nation", "nation")]
ALL_STATES = sorted(STATE_DIV)


def group_of(state: str, level: str) -> str:
    return {"state": state, "division": STATE_DIV[state],
            "region": STATE_REG[state], "nation": NATION}[level]


def build_treemap(df: pd.DataFrame, lim: float):
    rows = [dict(id=NATION, label=NATION, parent="", cap=df["cap"].sum(),
                 ret=100 * np.average(df["ret"], weights=df["cap"]), hover=NATION)]

    def add(id_, label, parent, d, hover):
        rows.append(dict(id=id_, label=label, parent=parent, cap=d["cap"].sum(),
                         ret=100 * np.average(d["ret"], weights=d["cap"]), hover=hover))

    for reg, d_r in df.groupby("region"):
        rid = f"{NATION}/{reg}"
        add(rid, reg, NATION, d_r, reg)
        for div, d_d in d_r.groupby("division"):
            did = f"{rid}/{div}"
            add(did, div, rid, d_d, div)
            for st, d_s in d_d.groupby("state"):
                sid = f"{did}/{st}"
                add(sid, st, did, d_s, st)
                for _, r in d_s.iterrows():
                    rows.append(dict(id=f"{sid}/{r['ticker']}", label=r["ticker"], parent=sid,
                                     cap=float(r["cap"]), ret=100 * r["ret"],
                                     hover=f"{r['ticker']} ({st})"))
    t = pd.DataFrame(rows)
    t["text"] = [f"{v:+.1f}%" for v in t["ret"]]
    t["hover"] = [f"<b>{h}</b><br>Mkt cap: ${c / 1e9:,.0f}B<br>1y return: {r:+.1f}%"
                  for h, c, r in zip(t["hover"], t["cap"], t["ret"])]
    return go.Treemap(
        ids=t["id"], labels=t["label"], parents=t["parent"], values=t["cap"], branchvalues="total",
        text=t["text"], texttemplate="<b>%{label}</b><br>%{text}", hovertext=t["hover"], hoverinfo="text",
        maxdepth=4,                                    # nation > region > division > state; click for companies
        marker=dict(colors=t["ret"], colorscale="RdYlGn", cmin=-lim, cmax=lim, cmid=0,
                    line=dict(width=1.2, color="#0e1117")),
        root_color="#0e1117", domain=dict(x=[0.60, 1.0], y=[0.0, 0.92]))


def build_figure(df: pd.DataFrame) -> go.Figure:
    df = add_levels(df)

    state_ret = rollup(df, "state")["ret"]
    lim = float(np.nanpercentile(np.abs(state_ret), 90)) or 30.0

    fig = make_subplots(rows=1, cols=2, column_widths=[0.6, 0.4],
                        specs=[[{"type": "geo"}, {"type": "domain"}]])

    # one choropleth trace per aggregation level (toggled by the buttons)
    for k, (name, col) in enumerate(LEVELS):
        R = rollup(df, col)
        z, hover = [], []
        for s in ALL_STATES:
            g = group_of(s, col)
            if g in R.index:
                r = R.loc[g]
                z.append(r["ret"])
                hover.append(f"<b>{s}</b>  ({name}: {g})<br>1y return (cap-wtd): {r['ret']:+.1f}%"
                             f"<br>Mkt cap: ${r['cap'] / 1e12:.2f}T ({r['share']:.1f}% of universe)"
                             f"<br>Companies: {int(r['n'])}<br>Top: {r['top']}")
            else:
                z.append(np.nan)
                hover.append(f"<b>{s}</b><br>no companies in this universe")
        fig.add_trace(go.Choropleth(
            locations=ALL_STATES, z=z, locationmode="USA-states", text=hover, hoverinfo="text",
            colorscale="RdYlGn", zmin=-lim, zmax=lim, zmid=0, visible=(k == 0),
            marker=dict(line=dict(color="#0e1117", width=0.8)),
            colorbar=dict(title=dict(text="1y return %", font=dict(color="#c9d1d9")),
                          tickfont=dict(color="#c9d1d9"), ticksuffix="%", len=0.6, x=0.0, xanchor="right",
                          thickness=14)), row=1, col=1)

    fig.add_trace(build_treemap(df, lim))              # always visible

    n_lvl = len(LEVELS)
    buttons = [dict(label=name, method="update",
                    args=[{"visible": [i == k for i in range(n_lvl)] + [True]},
                          {"title.text": f"US Geographic Hierarchy  |  map aggregated at the <b>{name}</b> level"}])
               for k, (name, _) in enumerate(LEVELS)]

    fig.update_geos(scope="usa", bgcolor="#0e1117", landcolor="#2b3138", showlakes=False,
                    showframe=False, subunitcolor="#0e1117")
    fig.update_layout(
    title=dict(
        text="US Geographic Hierarchy  |  map aggregated at the <b>State</b> level",
        font=dict(size=20, color="white"),
        x=0.5,
        y=0.98,
        xanchor="center",
        yanchor="top"
    ),
    paper_bgcolor="#0e1117",
    plot_bgcolor="#0e1117",
    font=dict(color="#c9d1d9"),
    margin=dict(t=150, l=70, r=10, b=10),
    height=800,

    updatemenus=[
    dict(
        type="buttons",
        direction="right",
        x=0.5,
        y=1.1,
        xanchor="center",
        yanchor="top",
        bgcolor="#00BCD4",       # Cyan button background
        bordercolor="#00BCD4",
        font=dict(
            color="#000000",     # Black button text
            size=12
        ),
        active=0,
        buttons=buttons
    )
],

    annotations=[
        dict(
            text="Aggregation level:",
            x=0.0, y=0.815,
            xref="paper", yref="paper",
            showarrow=False,
            xanchor="right",
            font=dict(color="#c9d1d9", size=12)
        ),
        dict(
            text="Treemap: size = market cap, colour = 1y return (click to drill down)",
            x=0.80, y=0.95,
            xref="paper", yref="paper",
            showarrow=False,
            font=dict(color="#c9d1d9", size=12)
        )
    ]
)
    return fig


if __name__ == "__main__":
    companies = load_companies()
    full = add_levels(companies)
    for name, col in LEVELS[1:3]:
        print(f"\n{name} roll-up (cap-weighted 1y return, %):")
        print(rollup(full, col)[["ret", "share", "n", "top"]].astype({"ret": float, "share": float})
              .round(1).sort_values("ret", ascending=False).to_string())

    fig = build_figure(companies)
    fig.write_html("us_geo_hierarchy.html", include_plotlyjs="cdn")
    fig.show()

Division roll-up (cap-weighted 1y return, %):
                      ret  share   n                top
Mountain            147.2    2.1   5       MU, NEM, FCX
East North Central   26.0    8.8  27      LLY, ABBV, PG
East South Central   20.8    0.6   5      HCA, FDX, HUM
West North Central   14.7    4.3   9    BRK-B, UNH, UNP
West South Central   12.9   10.3  22     TSLA, WMT, XOM
South Atlantic       12.8    6.7  24        KO, HD, BAC
Middle Atlantic      10.6   10.7  28       JPM, JNJ, MA
New England           6.9    2.4   9      GE, TMO, VRTX
Pacific               4.2   54.1  39  AAPL, MSFT, GOOGL

Region roll-up (cap-weighted 1y return, %):
            ret  share   n                top
Midwest    22.3   13.1  36   LLY, BRK-B, ABBV
South      13.2   17.6  51     TSLA, WMT, XOM
Northeast   9.9   13.1  37       JPM, JNJ, MA
West        9.7   56.2  44  AAPL, MSFT, GOOGL
