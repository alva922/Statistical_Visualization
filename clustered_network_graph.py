"""
Clustered Network Graph  |  communities of highly connected securities (yfinance)

Nodes      : diverse multi-asset universe (equities, sectors, bonds, commodities, crypto, FX, vol)
Edges      : return correlation >= CORR_THRESHOLD (+ minimum spanning tree so the graph stays connected)
Communities: Louvain modularity optimisation on the correlation-weighted graph
Visual     : node colour = community, node shape = asset class, node size = weighted degree,
             edge width = correlation, shaded circle = community footprint

pip install yfinance pandas numpy networkx matplotlib
"""

import numpy as np
import pandas as pd
import yfinance as yf
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.lines import Line2D
from collections import Counter

# ----------------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------------
PERIOD = "3y"
CORR_THRESHOLD = 0.55        # keep edges with correlation >= this
LOUVAIN_RESOLUTION = 1.0     # >1 -> more, smaller communities;  <1 -> fewer, larger
KEEP_MST = True              # add the minimum spanning tree so no node is isolated
SEED = 42

UNIVERSE = {
    "US Equity":     ["SPY", "QQQ", "IWM", "AAPL", "MSFT", "NVDA", "JPM", "XOM"],
    "US Sectors":    ["XLK", "XLF", "XLE", "XLV", "XLU", "XLP", "XLRE"],
    "Intl Equity":   ["EFA", "EEM", "VGK", "EWJ", "FXI", "INDA", "EWZ"],
    "Fixed Income":  ["TLT", "IEF", "SHY", "LQD", "HYG", "TIP", "EMB"],
    "Commodities":   ["GLD", "SLV", "USO", "UNG", "DBA", "CPER"],
    "Crypto":        ["BTC-USD", "ETH-USD", "SOL-USD"],
    "FX":            ["EURUSD=X", "JPY=X", "DX-Y.NYB"],
    "Volatility":    ["^VIX"],
}
MARKERS = dict(zip(UNIVERSE.keys(), ["o", "s", "^", "D", "v", "p", "h", "*"]))


def short(t: str) -> str:
    return t.replace("-USD", "").replace("=X", "").replace("^", "").replace("DX-Y.NYB", "DXY")


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_returns() -> pd.DataFrame:
    tickers = [t for ts in UNIVERSE.values() for t in ts]
    px = yf.download(tickers, period=PERIOD, auto_adjust=True, progress=False)["Close"]
    px = px.dropna(axis=1, how="all")                           # drop tickers that failed to download
    if "SPY" not in px.columns:
        raise RuntimeError(f"SPY failed to download; got columns: {list(px.columns)}")
    px = px[px["SPY"].notna()].ffill()                          # align 24/7 assets to the equity calendar FIRST
    px = px.dropna(axis=1, thresh=int(0.8 * len(px)))           # then drop tickers with too little history
    missing = sorted(set(tickers) - set(px.columns))
    if missing:
        print("dropped (no/short data):", missing)
    return np.log(px).diff().dropna(how="all")


# ----------------------------------------------------------------------------
# Graph + communities
# ----------------------------------------------------------------------------
def build_graph(corr: pd.DataFrame) -> nx.Graph:
    G = nx.Graph()
    G.add_nodes_from(corr.columns)
    cols = list(corr.columns)

    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            rho = corr.loc[a, b]
            if np.isfinite(rho) and rho >= CORR_THRESHOLD:
                G.add_edge(a, b, weight=float(rho), mst=False)

    if KEEP_MST:
        D = nx.Graph()
        for i, a in enumerate(cols):
            for b in cols[i + 1:]:
                rho = corr.loc[a, b]
                if np.isfinite(rho):
                    D.add_edge(a, b, dist=float(np.sqrt(2 * (1 - rho))), rho=float(rho))
        for a, b, d in nx.minimum_spanning_tree(D, weight="dist").edges(data=True):
            if not G.has_edge(a, b):
                G.add_edge(a, b, weight=max(d["rho"], 0.05), mst=True)   # Louvain needs weights > 0
    return G


def detect_communities(G: nx.Graph):
    comms = nx.community.louvain_communities(
        G, weight="weight", resolution=LOUVAIN_RESOLUTION, seed=SEED)
    comms = sorted(comms, key=len, reverse=True)
    membership = {n: i for i, c in enumerate(comms) for n in c}
    modularity = nx.community.modularity(G, comms, weight="weight")
    return comms, membership, modularity


def class_of(ticker: str) -> str:
    return next(k for k, v in UNIVERSE.items() if ticker in v)


def community_layout(G, membership, n_comm):
    """Spring layout seeded with one anchor per community so clusters separate visually."""
    rng = np.random.default_rng(SEED)
    anchors = {i: 2.2 * np.array([np.cos(2 * np.pi * i / n_comm), np.sin(2 * np.pi * i / n_comm)])
               for i in range(n_comm)}
    init = {n: anchors[membership[n]] + rng.normal(scale=0.25, size=2) for n in G}

    H = G.copy()
    for a, b, d in H.edges(data=True):               # pull intra-community edges tighter
        d["lw"] = d["weight"] * (3.0 if membership[a] == membership[b] else 0.25)
    return nx.spring_layout(H, pos=init, weight="lw", k=0.5, iterations=300, seed=SEED)


# ----------------------------------------------------------------------------
# Plot
# ----------------------------------------------------------------------------
def plot_network(G, comms, membership, modularity):
    n_comm = len(comms)
    pos = community_layout(G, membership, n_comm)
    colors = plt.get_cmap("tab10" if n_comm <= 10 else "tab20").colors
    ccol = {i: colors[i % len(colors)] for i in range(n_comm)}

    fig, ax = plt.subplots(figsize=(15, 12), facecolor="#0e1117")
    ax.set_facecolor("#0e1117")

    # community footprints
    for i, c in enumerate(comms):
        pts = np.array([pos[n] for n in c])
        centre = pts.mean(axis=0)
        radius = np.max(np.linalg.norm(pts - centre, axis=1)) + 0.18
        ax.add_patch(Circle(centre, radius, color=ccol[i], alpha=0.08, lw=0))
        ax.add_patch(Circle(centre, radius, fill=False, ec=ccol[i], alpha=0.35, lw=1, ls="--"))

    # edges
    for a, b, d in G.edges(data=True):
        same = membership[a] == membership[b]
        nx.draw_networkx_edges(
            G, pos, edgelist=[(a, b)], ax=ax,
            width=0.4 + 4.0 * d["weight"] ** 2,
            edge_color=[ccol[membership[a]]] if same else ["#8b949e"],
            alpha=0.65 if same else 0.25,
            style="dashed" if d["mst"] else "solid")

    # nodes: shape by asset class, colour by community
    wdeg = dict(G.degree(weight="weight"))
    for cls, marker in MARKERS.items():
        nodes = [n for n in G if class_of(n) == cls]
        if not nodes:
            continue
        nx.draw_networkx_nodes(
            G, pos, nodelist=nodes, ax=ax, node_shape=marker,
            node_color=[ccol[membership[n]] for n in nodes],
            node_size=[250 + 160 * wdeg[n] for n in nodes],
            edgecolors="#0e1117", linewidths=1.5)

    nx.draw_networkx_labels(G, pos, labels={n: short(n) for n in G}, ax=ax,
                            font_size=8, font_color="white", font_weight="bold")

    # legends
    comm_handles = []
    for i, c in enumerate(comms):
        top = ", ".join(f"{k}" for k, _ in Counter(class_of(n) for n in c).most_common(2))
        comm_handles.append(Line2D([0], [0], marker="o", ls="", color=ccol[i], markersize=10,
                                   label=f"C{i + 1} ({len(c)}): {top}"))
    shape_handles = [Line2D([0], [0], marker=m, ls="", color="#c9d1d9", markersize=8, label=k)
                     for k, m in MARKERS.items() if any(class_of(n) == k for n in G)]
    leg1 = ax.legend(handles=comm_handles, title="Communities", loc="upper left",
                     frameon=False, labelcolor="#c9d1d9", fontsize=8, title_fontsize=9)
    leg1.get_title().set_color("white")
    ax.add_artist(leg1)
    leg2 = ax.legend(handles=shape_handles, title="Asset class", loc="lower left",
                     frameon=False, labelcolor="#c9d1d9", fontsize=8, title_fontsize=9)
    leg2.get_title().set_color("white")

    ax.set_title(f"Clustered Network Graph  |  {n_comm} communities, modularity Q = {modularity:.2f}  "
                 f"(edges: correlation >= {CORR_THRESHOLD}, dashed = MST backbone)",
                 color="white", fontsize=13, fontweight="bold")
    ax.set_aspect("equal")
    ax.axis("off")
    return fig


if __name__ == "__main__":
    rets = load_returns()
    corr = rets.corr(min_periods=100)

    G = build_graph(corr)
    comms, membership, Q = detect_communities(G)

    print(f"{G.number_of_nodes()} nodes, {G.number_of_edges()} edges, "
          f"{len(comms)} communities, modularity {Q:.3f}")
    for i, c in enumerate(comms, 1):
        print(f"C{i}: {', '.join(sorted(short(n) for n in c))}")

    fig = plot_network(G, comms, membership, Q)
    fig.savefig("network_communities.png", dpi=180, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.show()

42 nodes, 99 edges, 6 communities, modularity 0.439
C1: AAPL, DBA, EEM, EFA, EWJ, EWZ, FXI, HYG, INDA, IWM, JPM, MSFT, NVDA, QQQ, SPY, VGK, XLF, XLK
C2: EMB, EURUSD, IEF, LQD, SHY, TIP, TLT
C3: DXY, UNG, USO, VIX, XLE, XOM
C4: CPER, GLD, JPY, SLV
C5: XLP, XLRE, XLU, XLV
C6: BTC, ETH, SOL
