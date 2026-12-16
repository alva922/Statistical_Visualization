"""
Voronoi Diagram  |  proximity regions for a large, diversified asset universe (yfinance)

Space   : assets are embedded in 2D so that distance = dissimilarity
            EMBEDDING = "mds"        classical MDS on correlation distance d = sqrt(0.5 * (1 - rho))
                        "pca"        loadings on the first two principal components of the correlation matrix
                        "riskreturn" annualised volatility (x) vs annualised return (y), z-scored
Cells   : every asset owns the region of the plane closer to it than to any other asset,
          coloured by asset class
Labels  : repelled from each other (no overlaps) and tied to their asset with a thin leader line

pip install yfinance pandas numpy scipy matplotlib
"""

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from scipy.spatial import Voronoi

# ----------------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------------
PERIOD = "3y"
EMBEDDING = "mds"            # "mds", "pca" or "riskreturn"
MARGIN = 0.15                # padding around the point cloud that bounds the outer cells
MIN_OBS = 100
SEED = 7

UNIVERSE = {
    "US Mega/Large Cap": ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "NFLX", "V", "MA",
                          "JPM", "BAC", "XOM", "CVX", "JNJ", "PFE", "UNH", "PG", "KO", "PEP", "WMT",
                          "HD", "DIS", "CAT", "BA", "GE", "LMT", "MCD", "NKE", "T", "VZ"],
    "US Index/Sector ETF": ["SPY", "QQQ", "IWM", "DIA", "XLK", "XLF", "XLE", "XLV", "XLU", "XLP",
                            "XLI", "XLB", "XLRE", "XLY", "XLC"],
    "International Equity": ["EFA", "EEM", "VGK", "EWJ", "FXI", "INDA", "EWZ", "EWG", "EWU", "EWY",
                            "EWT", "EWA"],
    "Fixed Income": ["TLT", "IEF", "SHY", "LQD", "HYG", "TIP", "EMB", "AGG", "MUB", "BND"],
    "Commodities": ["GLD", "SLV", "USO", "UNG", "DBA", "CPER", "PDBC"],
    "Real Assets": ["VNQ", "IYR", "REM"],
    "Crypto": ["BTC-USD", "ETH-USD", "SOL-USD"],
    "FX": ["EURUSD=X", "JPY=X", "GBPUSD=X", "DX-Y.NYB"],
    "Volatility": ["^VIX"],
}


def short(t: str) -> str:
    return t.replace("-USD", "").replace("=X", "").replace("^", "").replace("DX-Y.NYB", "DXY")


def class_of(t: str) -> str:
    return next(k for k, v in UNIVERSE.items() if t in v)


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_prices() -> pd.DataFrame:
    tickers = [t for ts in UNIVERSE.values() for t in ts]
    px = yf.download(tickers, period=PERIOD, auto_adjust=True, progress=False)["Close"]
    px = px.dropna(axis=1, how="all")                      # tickers that failed to download
    if "SPY" not in px.columns:
        raise RuntimeError(f"SPY failed to download; got {len(px.columns)} columns")
    px = px[px["SPY"].notna()].ffill()                     # align 24/7 assets to the equity calendar FIRST
    px = px.dropna(axis=1, thresh=int(0.8 * len(px)))      # then drop tickers with too little history
    missing = sorted(set(tickers) - set(px.columns))
    if missing:
        print("dropped (no/short data):", missing)
    return px


# ----------------------------------------------------------------------------
# 2D embedding
# ----------------------------------------------------------------------------
def embed(prices: pd.DataFrame, method: str = EMBEDDING) -> pd.DataFrame:
    rets = np.log(prices).diff().dropna(how="all")
    corr = rets.corr(min_periods=MIN_OBS).fillna(0.0)
    C = corr.to_numpy().copy()
    np.fill_diagonal(C, 1.0)
    n = len(C)

    if method == "riskreturn":
        vol = rets.std() * np.sqrt(252)
        ret = rets.mean() * 252
        xy = np.c_[(vol - vol.mean()) / vol.std(), (ret - ret.mean()) / ret.std()]
        info = "x = volatility, y = return (z-scored)"
    elif method == "pca":
        w, V = np.linalg.eigh(C)
        idx = np.argsort(w)[::-1][:2]
        xy = V[:, idx] * np.sqrt(w[idx])
        info = f"PC1+PC2 explain {w[idx].sum() / w.sum():.0%} of variance"
    else:                                                  # classical MDS on correlation distance
        D2 = 0.5 * (1 - np.clip(C, -1, 1))                 # = d^2
        J = np.eye(n) - np.ones((n, n)) / n
        B = -0.5 * J @ D2 @ J
        w, V = np.linalg.eigh(B)
        idx = np.argsort(w)[::-1][:2]
        xy = V[:, idx] * np.sqrt(np.maximum(w[idx], 0))
        info = f"MDS: 2 axes capture {np.maximum(w[idx], 0).sum() / np.maximum(w, 0).sum():.0%} of the structure"

    rng = np.random.default_rng(SEED)
    xy = xy + rng.normal(scale=1e-6, size=xy.shape)        # break exact ties so Voronoi stays well-defined

    df = pd.DataFrame(xy, index=prices.columns, columns=["x", "y"])
    df["vol"] = (rets.std() * np.sqrt(252)).values
    df["ret_1y"] = (prices.iloc[-1] / prices.iloc[-min(252, len(prices))] - 1).values
    df["cls"] = [class_of(t) for t in df.index]
    df.attrs["info"] = info
    return df


# ----------------------------------------------------------------------------
# Bounded Voronoi (mirror trick: reflect all points over the 4 box sides, so every
# original cell is a finite polygon whose outer edges lie exactly on the box)
# ----------------------------------------------------------------------------
def bounded_voronoi(points: np.ndarray, bbox):
    xmin, xmax, ymin, ymax = bbox
    L, R, B, T = points.copy(), points.copy(), points.copy(), points.copy()
    L[:, 0] = 2 * xmin - points[:, 0]
    R[:, 0] = 2 * xmax - points[:, 0]
    B[:, 1] = 2 * ymin - points[:, 1]
    T[:, 1] = 2 * ymax - points[:, 1]
    vor = Voronoi(np.vstack([points, L, R, B, T]))

    cells = []
    for i, p in enumerate(points):
        verts = vor.vertices[vor.regions[vor.point_region[i]]]
        ang = np.arctan2(verts[:, 1] - p[1], verts[:, 0] - p[0])
        cells.append(verts[np.argsort(ang)])
    return cells


# ----------------------------------------------------------------------------
# Label placement: simple repulsion in screen space (no extra dependencies)
# ----------------------------------------------------------------------------
def place_labels(ax, anchors_data, texts, fontsize, iters=1500):
    """Return label centres (data coords) that do not overlap, staying close to their anchors."""
    fig = ax.figure
    fig.canvas.draw()
    A = ax.transData.transform(anchors_data)                      # anchor points in pixels
    px_per_pt = fig.dpi / 72
    w = np.array([0.62 * fontsize * len(t) + 8 for t in texts]) * px_per_pt   # label box width (px)
    h = np.full(len(texts), 1.9 * fontsize * px_per_pt)                       # label box height (px)

    n = len(A)
    rng = np.random.default_rng(SEED)
    # start labels pushed OUTWARD from the local crowd, further out where the crowd is denser
    d2 = np.linalg.norm(A[:, None] - A[None], axis=2)
    knn = np.argsort(d2, axis=1)[:, 1:9]
    dirv = A - A[knn].mean(axis=1)
    nrm = np.linalg.norm(dirv, axis=1, keepdims=True)
    dirv = np.where(nrm > 1e-6, dirv / np.maximum(nrm, 1e-6), rng.normal(size=(n, 2)))
    dirv /= np.linalg.norm(dirv, axis=1, keepdims=True)
    crowd = 1 / (1 + d2[np.arange(n)[:, None], knn].mean(axis=1) / (3 * h))
    P = A + dirv * (h[:, None] * (1.2 + 7 * crowd[:, None]))
    box = ax.get_window_extent()
    lo = np.array([box.x0, box.y0]) + np.c_[w, h] / 2
    hi = np.array([box.x1, box.y1]) - np.c_[w, h] / 2
    P += rng.normal(scale=1.0, size=P.shape)                      # break symmetry

    for it in range(iters):
        step = 0.9 * (1 - it / iters) + 0.1
        F = 0.004 * (A - P)                                       # very weak spring towards the anchor
        dx = P[:, None, 0] - P[None, :, 0]
        dy = P[:, None, 1] - P[None, :, 1]
        ox = (w[:, None] + w[None, :]) / 2 - np.abs(dx)           # overlap along x / y
        oy = (h[:, None] + h[None, :]) / 2 - np.abs(dy)
        hit = (ox > 0) & (oy > 0)
        np.fill_diagonal(hit, False)
        for i, j in zip(*np.where(hit)):
            if j < i:
                continue
            if ox[i, j] < oy[i, j]:                               # push apart along the smaller overlap
                sgn = np.sign(dx[i, j]) or rng.choice([-1, 1])
                F[i, 0] += sgn * (ox[i, j] / 2 + 1)
                F[j, 0] -= sgn * (ox[i, j] / 2 + 1)
            else:
                sgn = np.sign(dy[i, j]) or rng.choice([-1, 1])
                F[i, 1] += sgn * (oy[i, j] / 2 + 1)
                F[j, 1] -= sgn * (oy[i, j] / 2 + 1)
        # keep labels away from other assets' dots
        for i in range(len(P)):
            d = P[i] - A
            inside = (np.abs(d[:, 0]) < w[i] / 2 + 3) & (np.abs(d[:, 1]) < h[i] / 2 + 3)
            inside[i] = False
            if inside.any():
                F[i] += (np.sign(d[inside]) * 2.0).sum(axis=0)
        P = np.clip(P + step * F, lo, hi)
    return ax.transData.inverted().transform(P)


# ----------------------------------------------------------------------------
# Plot
# ----------------------------------------------------------------------------
def plot_voronoi(df: pd.DataFrame, fontsize=9):
    pts = df[["x", "y"]].to_numpy()
    span = pts.max(axis=0) - pts.min(axis=0)
    lo, hi = pts.min(axis=0) - MARGIN * span, pts.max(axis=0) + MARGIN * span
    bbox = (lo[0], hi[0], lo[1], hi[1])
    cells = bounded_voronoi(pts, bbox)

    classes = list(UNIVERSE.keys())
    pal = dict(zip(classes, plt.get_cmap("tab10").colors))

    fig = plt.figure(figsize=(24, 16), facecolor="#0e1117", dpi=100)
    ax = fig.add_axes([0.01, 0.01, 0.98, 0.93], facecolor="#0e1117")

    for cell, (t, r) in zip(cells, df.iterrows()):
        ax.add_patch(Polygon(cell, closed=True, fc=pal[r["cls"]], ec="#0e1117", lw=1.6, alpha=0.55))
    ax.scatter(df["x"], df["y"], s=26, color=[pal[c] for c in df["cls"]],
               ec="white", lw=0.9, zorder=4)

    ax.set_xlim(bbox[0], bbox[1])
    ax.set_ylim(bbox[2], bbox[3])
    ax.set_aspect("equal")
    ax.axis("off")
    ax.apply_aspect()

    texts = [short(t) for t in df.index]
    centres = place_labels(ax, pts, texts, fontsize)
    for t, txt, c, (x, y) in zip(df.index, texts, centres, pts):
        col = pal[df.loc[t, "cls"]]
        ax.annotate(txt, xy=(x, y), xytext=tuple(c), textcoords="data", ha="center", va="center",
                    fontsize=fontsize, fontweight="bold", color="white", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.22", fc="#0e1117", ec=col, lw=1.1, alpha=0.9),
                    arrowprops=dict(arrowstyle="-", color="white", lw=0.6, alpha=0.75,
                                    shrinkA=0, shrinkB=2))

    leg = ax.legend(handles=[Line2D([0], [0], marker="s", ls="", color=pal[c], markersize=13, label=c)
                             for c in classes if (df["cls"] == c).any()],
                    loc="upper left", frameon=True, facecolor="#0e1117", edgecolor="#30363d",
                    labelcolor="#e6edf3", fontsize=12, title="Asset class", title_fontsize=13)
    leg.get_title().set_color("white")

    fig.suptitle(f"Voronoi Regions of {len(df)} Assets  |  {EMBEDDING.upper()} embedding  -  {df.attrs['info']}",
                 color="white", fontsize=18, fontweight="bold", y=0.985)
    return fig


if __name__ == "__main__":
    prices = load_prices()
    coords = embed(prices)
    fig = plot_voronoi(coords)
    fig.savefig("voronoi_assets.png", dpi=200, facecolor=fig.get_facecolor())
    plt.show()
