"""
Ownership Hierarchy Graph  |  parents -> subsidiaries -> stakes
(curated ownership edges + yfinance market data for the listed entities)

yfinance does NOT expose corporate structure, so the ownership edges below are a curated,
APPROXIMATE example dataset. Verify percentages against filings (10-K / 20-F / annual reports)
or replace EDGES with your own (see load_edges_csv for a CSV loader).

Layout : left-to-right tree, ultimate owners on the left (multi-parent companies are supported)
Nodes  : square = ultimate owner, circle = company / subsidiary
         colour = 1y return if the entity is listed (yfinance), grey if unlisted
         size   = number of entities beneath it (size of the "empire")
Edges  : width/colour = stake type (wholly owned / majority / minority), label = % stake

pip install yfinance pandas numpy networkx matplotlib
"""

import numpy as np
import pandas as pd
import yfinance as yf
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

EDGES_CSV = None            # e.g. "ownership.csv" with columns: parent,child,pct,approx
X_SPACING = 3.4

# ----------------------------------------------------------------------------
# Ownership data: (parent, child, stake %, approximate?)   pct=None -> "majority, undisclosed"
# ----------------------------------------------------------------------------
EDGES = [
    # Alphabet
    ("Alphabet", "Google", 100, False),
    ("Alphabet", "Waymo", None, True),
    ("Alphabet", "DeepMind", 100, False),
    ("Google", "YouTube", 100, False),
    ("Google", "Google Cloud", 100, False),
    # Microsoft
    ("Microsoft", "LinkedIn", 100, False),
    ("Microsoft", "GitHub", 100, False),
    ("Microsoft", "Activision Blizzard", 100, False),
    ("Microsoft", "OpenAI", 27, True),
    # Meta
    ("Meta Platforms", "Instagram", 100, False),
    ("Meta Platforms", "WhatsApp", 100, False),
    ("Meta Platforms", "Reality Labs", 100, False),
    # Amazon
    ("Amazon", "AWS", 100, False),
    ("Amazon", "Whole Foods", 100, False),
    ("Amazon", "MGM", 100, False),
    ("Amazon", "Twitch", 100, False),
    # Disney (+ Hearst as co-owner of ESPN)
    ("Walt Disney", "ESPN", 80, False),
    ("Hearst", "ESPN", 20, False),
    ("Walt Disney", "ABC", 100, False),
    ("Walt Disney", "Pixar", 100, False),
    ("Walt Disney", "Marvel", 100, False),
    ("Walt Disney", "Lucasfilm", 100, False),
    ("Walt Disney", "Hulu", 100, True),
    # Comcast
    ("Comcast", "NBCUniversal", 100, False),
    ("Comcast", "Sky", 100, False),
    # Berkshire Hathaway
    ("Berkshire Hathaway", "BNSF", 100, False),
    ("Berkshire Hathaway", "GEICO", 100, False),
    ("Berkshire Hathaway", "Berkshire Hathaway Energy", 92, True),
    ("Berkshire Hathaway Energy", "PacifiCorp", 100, False),
    ("Berkshire Hathaway Energy", "MidAmerican Energy", 100, False),
    # Alibaba
    ("Alibaba", "Ant Group", 33, True),
    ("Alibaba", "Alibaba Cloud", 100, False),
    ("Alibaba", "Taobao & Tmall", 100, False),
    # Tata
    ("Tata Sons", "TCS", 72, True),
    ("Tata Sons", "Tata Steel", 33, True),
    # Volkswagen / Porsche chain
    ("Porsche & Piech families", "Porsche SE", 100, True),
    ("Porsche SE", "Volkswagen AG", 32, True),
    ("Volkswagen AG", "Audi", 100, True),
    ("Volkswagen AG", "Porsche AG", 75, True),
    ("Volkswagen AG", "Skoda Auto", 100, False),
    ("Volkswagen AG", "Traton", 90, True),
    ("Traton", "Scania", 100, False),
    ("Traton", "MAN Truck & Bus", 100, False),
    # Nestle / L'Oreal (two parents)
    ("Bettencourt Meyers family", "L'Oreal", 35, True),
    ("Nestle", "L'Oreal", 20, True),
    ("Nestle", "Nespresso", 100, False),
]

# display name -> yfinance ticker (only for listed entities)
TICKERS = {
    "Alphabet": "GOOGL", "Microsoft": "MSFT", "Meta Platforms": "META", "Amazon": "AMZN",
    "Walt Disney": "DIS", "Comcast": "CMCSA", "Berkshire Hathaway": "BRK-B", "Alibaba": "BABA",
    "TCS": "TCS.NS", "Tata Steel": "TATASTEEL.NS", "Porsche SE": "PAH3.DE",
    "Volkswagen AG": "VOW3.DE", "Porsche AG": "P911.DE", "Traton": "8TRA.DE",
    "Nestle": "NESN.SW", "L'Oreal": "OR.PA",
}


def load_edges_csv(path):
    df = pd.read_csv(path)
    return [(r.parent, r.child, None if pd.isna(r.pct) else float(r.pct), bool(r.approx))
            for r in df.itertuples()]


# ----------------------------------------------------------------------------
# Market data (yfinance)
# ----------------------------------------------------------------------------
def load_returns(tickers):
    px = yf.download(list(tickers), period="1y", auto_adjust=True, progress=False)["Close"]
    if isinstance(px, pd.Series):
        px = px.to_frame(list(tickers)[0])
    px = px.dropna(axis=1, how="all")
    ret = px.apply(lambda s: s.dropna().iloc[-1] / s.dropna().iloc[0] - 1)
    missing = sorted(set(tickers) - set(ret.index))
    if missing:
        print("no price data for:", missing)
    return ret


# ----------------------------------------------------------------------------
# Graph
# ----------------------------------------------------------------------------
def build_graph(edges, returns_by_ticker):
    G = nx.DiGraph()
    for parent, child, pct, approx in edges:
        G.add_edge(parent, child, pct=pct, approx=approx)
    for n in G:
        tk = TICKERS.get(n)
        G.nodes[n]["ticker"] = tk
        G.nodes[n]["ret"] = float(returns_by_ticker[tk]) if tk in returns_by_ticker.index else np.nan
        G.nodes[n]["empire"] = len(nx.descendants(G, n))
        G.nodes[n]["root"] = G.in_degree(n) == 0
    return G


def effective_stakes(G):
    """Ultimate (multiplied-through) ownership of every entity that sits 2+ levels below a root."""
    rows = []
    for root in [n for n in G if G.in_degree(n) == 0]:
        for n in nx.descendants(G, root):
            total, hops = 0.0, 0
            for path in nx.all_simple_paths(G, root, n):
                p = 1.0
                for a, b in zip(path, path[1:]):
                    pct = G[a][b]["pct"]
                    if pct is None:
                        p = np.nan
                        break
                    p *= pct / 100
                if np.isfinite(p):
                    total += p
                    hops = max(hops, len(path) - 1)
            if hops >= 2:
                rows.append((root, n, round(total * 100, 1), hops))
    return pd.DataFrame(rows, columns=["ultimate_owner", "entity", "effective_%", "levels"]) \
             .sort_values(["ultimate_owner", "levels"]).reset_index(drop=True)


def tree_layout(G):
    """Left-to-right layered tree: x = depth (longest path from a root), y = leaf order."""
    depth = {n: i for i, layer in enumerate(nx.topological_generations(G)) for n in layer}
    size = {n: len(nx.descendants(G, n)) for n in G}
    roots = sorted([n for n in G if G.in_degree(n) == 0], key=lambda r: -size[r])

    ypos, counter = {}, [0.0]

    def place(n):
        if n in ypos:
            return
        kids = sorted(G.successors(n), key=lambda c: -size[c])
        if not kids:
            ypos[n] = counter[0]
            counter[0] += 1
            return
        for k in kids:
            place(k)
        ypos[n] = float(np.mean([ypos[k] for k in kids]))

    for r in roots:
        place(r)
        counter[0] += 1.0          # gap between ownership groups

    # keep a minimum vertical gap between nodes that share a layer (e.g. co-owners of one company)
    for d in set(depth.values()):
        layer = sorted([n for n in G if depth[n] == d], key=lambda n: ypos[n])
        for prev, cur in zip(layer, layer[1:]):
            if ypos[cur] - ypos[prev] < 1.0:
                ypos[cur] = ypos[prev] + 1.0
    return {n: (depth[n] * X_SPACING, -ypos[n]) for n in G}, max(ypos.values()) + 2


# ----------------------------------------------------------------------------
# Plot
# ----------------------------------------------------------------------------
def plot_ownership(G):
    pos, n_rows = tree_layout(G)
    fig, ax = plt.subplots(figsize=(19, max(9, 0.36 * n_rows)), facecolor="#0e1117")
    ax.set_facecolor("#0e1117")

    nodes = list(G.nodes)
    node_size = {n: 260 + 70 * G.nodes[n]["empire"] for n in nodes}
    sizes = [node_size[n] for n in nodes]

    # edges by stake type
    kinds = {
        "wholly owned (100%)": dict(color="#58a6ff", style="solid"),
        "majority (50-99%)":   dict(color="#3fb950", style="solid"),
        "minority (<50%)":     dict(color="#f0883e", style="dashed"),
    }
    buckets = {k: [] for k in kinds}
    labels = {}
    for a, b, d in G.edges(data=True):
        pct = d["pct"]
        if pct is None:
            k, lab = "majority (50-99%)", "maj."
        elif pct >= 99.5:
            k, lab = "wholly owned (100%)", None
        elif pct > 50:
            k, lab = "majority (50-99%)", f"{'~' if d['approx'] else ''}{pct:.0f}%"
        else:
            k, lab = "minority (<50%)", f"{'~' if d['approx'] else ''}{pct:.0f}%"
        buckets[k].append((a, b))
        if lab:
            labels[(a, b)] = lab

    for k, edgelist in buckets.items():
        if not edgelist:
            continue
        widths = [1.2 + (3.0 if G[a][b]["pct"] is None else G[a][b]["pct"] / 30) for a, b in edgelist]
        nx.draw_networkx_edges(
            G, pos, ax=ax, edgelist=edgelist, nodelist=nodes, node_size=sizes,
            edge_color=kinds[k]["color"], style=kinds[k]["style"], width=widths,
            arrows=True, arrowstyle="-|>", arrowsize=11, alpha=0.8)
    nx.draw_networkx_edge_labels(
        G, pos, ax=ax, edge_labels=labels, font_size=7, font_color="#e6edf3", label_pos=0.45,
        bbox=dict(fc="#0e1117", ec="none", alpha=0.85, pad=0.6))

    # nodes: colour = 1y return (listed) / grey (unlisted); square = ultimate owner
    rets = np.array([G.nodes[n]["ret"] for n in nodes])
    lim = float(np.nanpercentile(np.abs(rets), 95)) if np.isfinite(rets).any() else 0.3
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
    cmap = plt.get_cmap("RdYlGn")

    for is_root, shape in [(True, "s"), (False, "o")]:
        sel = [n for n in nodes if G.nodes[n]["root"] == is_root]
        if not sel:
            continue
        colors = [cmap(norm(G.nodes[n]["ret"])) if np.isfinite(G.nodes[n]["ret"]) else "#484f58"
                  for n in sel]
        edge_c = ["#ffffff" if G.nodes[n]["ticker"] else "#0e1117" for n in sel]
        nx.draw_networkx_nodes(G, pos, nodelist=sel, ax=ax, node_shape=shape,
                               node_color=colors, node_size=[node_size[n] for n in sel],
                               edgecolors=edge_c, linewidths=1.6)

    for n, (x, y) in pos.items():
        tk = G.nodes[n]["ticker"]
        txt = f"{n}  [{tk}]" if tk else n
        is_root, is_leaf = G.nodes[n]["root"], G.out_degree(n) == 0
        if is_root:                                   # ultimate owners: label to the left
            kw = dict(x=x - 0.22, y=y, ha="right", va="center")
        elif is_leaf:                                 # leaves: label to the right
            kw = dict(x=x + 0.16, y=y, ha="left", va="center")
        else:                                         # intermediate parents: label above the node
            kw = dict(x=x, y=y + 0.32, ha="center", va="bottom")
        ax.text(s=txt, fontsize=8.5, fontweight="bold" if is_root else "normal",
                color="#e6edf3", bbox=dict(fc="#0e1117", ec="none", alpha=0.7, pad=1.2),
                zorder=6, **kw)

    # legends
    handles = [Line2D([0], [0], color=v["color"], lw=3, ls=v["style"], label=k) for k, v in kinds.items()]
    handles += [
        Line2D([0], [0], marker="s", ls="", color="#c9d1d9", markersize=9, label="ultimate owner"),
        Line2D([0], [0], marker="o", ls="", color="#c9d1d9", mec="white", markersize=9, label="listed (ticker, 1y return)"),
        Line2D([0], [0], marker="o", ls="", color="#484f58", markersize=9, label="unlisted / private"),
    ]
    ax.legend(handles=handles, loc="lower right", frameon=False, labelcolor="#c9d1d9", fontsize=8.5)

    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax, orientation="horizontal",
                      fraction=0.02, pad=0.01, shrink=0.3, anchor=(0.1, 1.0))
    cb.set_label("1y return (listed entities)", color="#c9d1d9", fontsize=9)
    cb.ax.tick_params(colors="#c9d1d9", labelsize=8)
    cb.ax.xaxis.set_major_formatter(lambda v, _: f"{v*100:.0f}%")
    cb.outline.set_visible(False)

    ax.set_title("Ownership Hierarchy Graph  |  parents > subsidiaries  "
                 "(stakes approximate, '~' = estimated; verify against filings)",
                 color="white", fontsize=14, fontweight="bold")
    ax.set_xlim(-4.6, max(x for x, _ in pos.values()) + 4.2)
    ax.axis("off")
    return fig


if __name__ == "__main__":
    edges = load_edges_csv(EDGES_CSV) if EDGES_CSV else EDGES
    ret = load_returns(sorted(set(TICKERS.values())))
    G = build_graph(edges, ret)

    print(f"{G.number_of_nodes()} entities, {G.number_of_edges()} ownership links, "
          f"{sum(1 for n in G if G.in_degree(n) == 0)} ultimate owners")
    print(effective_stakes(G).to_string(index=False))

    fig = plot_ownership(G)
    fig.savefig("ownership_hierarchy.png", dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.show()

57 entities, 46 ownership links, 13 ultimate owners
          ultimate_owner             entity  effective_%  levels
                Alphabet       Google Cloud        100.0       2
                Alphabet            YouTube        100.0       2
      Berkshire Hathaway         PacifiCorp         92.0       2
      Berkshire Hathaway MidAmerican Energy         92.0       2
Porsche & Piech families      Volkswagen AG         32.0       2
Porsche & Piech families         Skoda Auto         32.0       3
Porsche & Piech families               Audi         32.0       3
Porsche & Piech families             Traton         28.8       3
Porsche & Piech families         Porsche AG         24.0       3
Porsche & Piech families             Scania         28.8       4
Porsche & Piech families    MAN Truck & Bus         28.8       4
