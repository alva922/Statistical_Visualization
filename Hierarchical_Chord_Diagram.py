"""
Hierarchical Chord Diagram  |  hierarchical edge bundling on a diverse multi-asset universe (yfinance)

Hierarchy : Root -> Asset class -> Security  (assets ordered around the circle by class)
Chords    : return correlations, routed THROUGH the hierarchy (leaf -> class -> root -> class -> leaf)
            and smoothed with B-splines (Holten's hierarchical edge bundling), so chords between
            the same two classes travel together as visible bundles.
Chord     : colour = correlation (orange = positive, blue = negative), width/opacity = |rho|
Rings     : inner ring = 1y return per security, outer ring = asset class

pip install yfinance pandas numpy scipy matplotlib
"""

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, Normalize
from matplotlib.patches import Wedge
from scipy.interpolate import BSpline

# ----------------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------------
PERIOD = "3y"
POS_THRESHOLD = 0.60        # draw positive chords with rho >= this
NEG_THRESHOLD = -0.30       # draw negative chords with rho <= this
MAX_CHORDS = 260            # keep only the strongest chords (by |rho|)
BETA = 0.85                 # bundling strength: 0 = straight lines, 1 = fully bundled
FOCUS = None                # e.g. "BTC-USD" -> highlight only chords touching that asset
MIN_OBS = 100

UNIVERSE = {
    "US Equity":    ["SPY", "QQQ", "IWM", "AAPL", "MSFT", "NVDA", "JPM", "XOM"],
    "US Sectors":   ["XLK", "XLF", "XLE", "XLV", "XLU", "XLP", "XLRE"],
    "Intl Equity":  ["EFA", "EEM", "VGK", "EWJ", "FXI", "INDA", "EWZ"],
    "Fixed Income": ["TLT", "IEF", "SHY", "LQD", "HYG", "TIP", "EMB"],
    "Commodities":  ["GLD", "SLV", "USO", "UNG", "DBA", "CPER"],
    "Crypto":       ["BTC-USD", "ETH-USD", "SOL-USD"],
    "FX":           ["EURUSD=X", "JPY=X", "DX-Y.NYB"],
    "Volatility":   ["^VIX"],
}


def short(t: str) -> str:
    return t.replace("-USD", "").replace("=X", "").replace("^", "").replace("DX-Y.NYB", "DXY")


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_prices() -> pd.DataFrame:
    tickers = [t for ts in UNIVERSE.values() for t in ts]
    px = yf.download(tickers, period=PERIOD, auto_adjust=True, progress=False)["Close"]
    px = px.dropna(axis=1, how="all")                      # tickers that failed to download
    if "SPY" not in px.columns:
        raise RuntimeError(f"SPY failed to download; got: {list(px.columns)}")
    px = px[px["SPY"].notna()].ffill()                     # align 24/7 assets to the equity calendar FIRST
    px = px.dropna(axis=1, thresh=int(0.8 * len(px)))      # then drop tickers with too little history
    missing = sorted(set(tickers) - set(px.columns))
    if missing:
        print("dropped (no/short data):", missing)
    return px


def class_of(ticker: str) -> str:
    return next(k for k, v in UNIVERSE.items() if ticker in v)


# ----------------------------------------------------------------------------
# Hierarchy layout + edge bundling
# ----------------------------------------------------------------------------
def hierarchy_layout(tickers, gap_deg=5.0):
    """Angles for each leaf (grouped by class) + class nodes at their mean angle."""
    classes = [c for c in UNIVERSE if any(class_of(t) == c for t in tickers)]
    members = {c: [t for t in tickers if class_of(t) == c] for c in classes}
    step = (360 - gap_deg * len(classes)) / len(tickers)

    leaf_deg, class_span, a = {}, {}, 0.0
    for c in classes:
        start = a
        for t in members[c]:
            leaf_deg[t] = a + step / 2
            a += step
        class_span[c] = (start, a)
        a += gap_deg
    return classes, members, leaf_deg, class_span, step


def pol(deg, r):
    th = np.deg2rad(deg)
    return np.array([r * np.cos(th), r * np.sin(th)])


def bundle_path(ctrl: np.ndarray, beta: float, n=70) -> np.ndarray:
    """Holten straightening + clamped uniform B-spline through the control polygon."""
    m = len(ctrl)
    line = ctrl[0] + np.linspace(0, 1, m)[:, None] * (ctrl[-1] - ctrl[0])
    ctrl = beta * ctrl + (1 - beta) * line
    k = min(3, m - 1)
    knots = np.r_[[0] * (k + 1), np.arange(1, m - k), [m - k] * (k + 1)]
    u = np.linspace(0, m - k, n)
    return BSpline(knots, ctrl, k)(u)


# ----------------------------------------------------------------------------
# Plot
# ----------------------------------------------------------------------------
def plot_chord(prices: pd.DataFrame):
    tickers = list(prices.columns)
    rets = np.log(prices).diff().dropna(how="all")
    corr = rets.corr(min_periods=MIN_OBS)
    ret_1y = prices.iloc[-1] / prices.iloc[-min(252, len(prices))] - 1

    classes, members, leaf_deg, class_span, step = hierarchy_layout(tickers)
    # re-order tickers so the matrix order matches the circle
    tickers = [t for c in classes for t in members[c]]

    pal = dict(zip(classes, plt.get_cmap("tab10").colors))
    R_LEAF, R_CLASS = 0.93, 0.50
    class_node = {c: pol(np.mean(class_span[c]), R_CLASS) for c in classes}
    root = np.zeros(2)

    # candidate chords
    cand = []
    for i, a in enumerate(tickers):
        for b in tickers[i + 1:]:
            rho = corr.loc[a, b]
            if np.isfinite(rho) and (rho >= POS_THRESHOLD or rho <= NEG_THRESHOLD):
                cand.append((a, b, float(rho)))
    cand = sorted(cand, key=lambda x: abs(x[2]), reverse=True)[:MAX_CHORDS]
    cand = sorted(cand, key=lambda x: abs(x[2]))            # strongest drawn last (on top)

    cmap = LinearSegmentedColormap.from_list(
        "chord", ["#2f81f7", "#58a6ff", "#2b3138", "#f0883e", "#ffd33d"])
    cnorm = Normalize(-1, 1)

    segs, cols, widths = [], [], []
    for a, b, rho in cand:
        ca, cb = class_of(a), class_of(b)
        pa, pb = pol(leaf_deg[a], R_LEAF), pol(leaf_deg[b], R_LEAF)
        ctrl = np.array([pa, class_node[ca], pb]) if ca == cb \
            else np.array([pa, class_node[ca], root, class_node[cb], pb])
        segs.append(bundle_path(ctrl, BETA))

        w = abs(rho)
        faded = FOCUS is not None and FOCUS not in (a, b)
        alpha = (0.05 if faded else 0.25 + 0.6 * w ** 2)
        r, g, bl, _ = cmap(cnorm(rho))
        cols.append((r, g, bl, alpha))
        widths.append(0.5 + 3.2 * w ** 2)

    fig = plt.figure(figsize=(14, 14), facecolor="#0e1117")
    ax = fig.add_axes([0.05, 0.08, 0.9, 0.85], facecolor="#0e1117")
    ax.add_collection(LineCollection(segs, colors=cols, linewidths=widths, capstyle="round"))

    # rings
    rnorm = TwoSlopeNorm(vmin=-0.5, vcenter=0, vmax=0.5)
    rcmap = plt.get_cmap("RdYlGn")
    for c in classes:
        s0, s1 = class_span[c]
        ax.add_patch(Wedge((0, 0), 1.31, s0, s1, width=0.05, fc=pal[c], ec="#0e1117", lw=1))
        mid = np.mean(class_span[c])
        xy = pol(mid, 1.40)
        rot = mid - 90 if np.sin(np.deg2rad(mid)) >= 0 else mid + 90
        ax.text(*xy, c, rotation=rot, ha="center", va="center", fontsize=11,
                fontweight="bold", color=pal[c])
        for t in members[c]:
            d = leaf_deg[t]
            ax.add_patch(Wedge((0, 0), 1.04, d - step / 2, d + step / 2, width=0.05,
                               fc=rcmap(rnorm(np.clip(ret_1y[t], -0.5, 0.5))), ec="#0e1117", lw=0.8))
            x, y = pol(d, 1.07)
            right = np.cos(np.deg2rad(d)) >= 0
            hl = FOCUS == t
            ax.text(x, y, short(t), rotation=d if right else d + 180, rotation_mode="anchor",
                    ha="left" if right else "right", va="center", fontsize=8.5,
                    color="#ffd33d" if hl else "#e6edf3", fontweight="bold" if hl else "normal")

    # class-level hierarchy nodes (the bundling "skeleton")
    for c in classes:
        ax.plot(*class_node[c], "o", ms=5, color=pal[c], mec="#0e1117", zorder=5)
    ax.plot(0, 0, "o", ms=6, color="#c9d1d9", mec="#0e1117", zorder=5)

    ax.set_xlim(-1.62, 1.62)
    ax.set_ylim(-1.62, 1.62)
    ax.set_aspect("equal")
    ax.axis("off")

    # colourbars
    cax1 = fig.add_axes([0.20, 0.055, 0.25, 0.012])
    cb1 = fig.colorbar(ScalarMappable(cnorm, cmap), cax=cax1, orientation="horizontal")
    cb1.set_label("chord: correlation", color="#c9d1d9", fontsize=9)
    cax2 = fig.add_axes([0.55, 0.055, 0.25, 0.012])
    cb2 = fig.colorbar(ScalarMappable(rnorm, rcmap), cax=cax2, orientation="horizontal")
    cb2.set_label("inner ring: 1y return", color="#c9d1d9", fontsize=9)
    cb2.ax.xaxis.set_major_formatter(lambda v, _: f"{v*100:.0f}%")
    for cb in (cb1, cb2):
        cb.ax.tick_params(colors="#c9d1d9", labelsize=8)
        cb.outline.set_visible(False)

    title = "Hierarchical Chord Diagram  |  correlation chords bundled through Root > Asset class > Security"
    if FOCUS:
        title += f"  |  focus: {short(FOCUS)}"
    fig.suptitle(title, color="white", fontsize=15, fontweight="bold", y=0.96)
    return fig, corr, classes, members


def class_correlation_table(corr, classes, members):
    """Average pairwise correlation between asset classes (the hierarchy's aggregated view)."""
    M = pd.DataFrame(index=classes, columns=classes, dtype=float)
    for a in classes:
        for b in classes:
            block = corr.loc[members[a], members[b]].to_numpy()
            if a == b:
                block = block[~np.eye(len(members[a]), dtype=bool)] if len(members[a]) > 1 else np.array([np.nan])
            M.loc[a, b] = np.nanmean(block) if np.isfinite(block).any() else np.nan
    return M.round(2)


if __name__ == "__main__":
    prices = load_prices()
    fig, corr, classes, members = plot_chord(prices)
    print("\nAverage correlation between asset classes:")
    print(class_correlation_table(corr, classes, members).to_string())
    fig.savefig("hierarchical_chord.png", dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.show()

Average correlation between asset classes:
              US Equity  US Sectors  Intl Equity  Fixed Income  Commodities  Crypto    FX  Volatility
US Equity          0.40        0.32         0.38          0.15         0.13    0.28  0.00       -0.56
US Sectors         0.32        0.34         0.32          0.25         0.10    0.17 -0.03       -0.41
Intl Equity        0.38        0.32         0.54          0.29         0.19    0.27 -0.08       -0.52
Fixed Income       0.15        0.25         0.29          0.72         0.06    0.09 -0.11       -0.20
Commodities        0.13        0.10         0.19          0.06         0.17    0.11 -0.04       -0.14
Crypto             0.28        0.17         0.27          0.09         0.11    0.79 -0.01       -0.39
FX                 0.00       -0.03        -0.08         -0.11        -0.04   -0.01 -0.23        0.00
Volatility        -0.56       -0.41        -0.52         -0.20        -0.14   -0.39  0.00         NaN
