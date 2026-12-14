"""
Multiscale Temporal Heatmap
---------------------------
Rows   : hierarchical asset grouping (Sector -> Ticker, plus an equal-weight sector row)
Columns: the same assets viewed at several time scales side by side
         (daily, weekly, monthly, quarterly), each with its own colour scale.

pip install yfinance pandas numpy matplotlib
"""

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.gridspec import GridSpec

# ----------------------------------------------------------------------------
# 1. Asset hierarchy: sector -> tickers
# ----------------------------------------------------------------------------
HIERARCHY = {
    "Tech":        ["AAPL", "MSFT", "NVDA", "GOOGL"],
    "Financials":  ["JPM", "GS", "BAC", "V"],
    "Energy":      ["XOM", "CVX", "COP"],
    "Healthcare":  ["JNJ", "PFE", "UNH", "LLY"],
    "Staples":     ["PG", "KO", "WMT"],
    "Crypto/Macro": ["BTC-USD", "GLD", "TLT"],
}

# (label, pandas resample rule or None for raw daily, number of periods, date format)
SCALES = [
    ("Daily (last 20d)",     None,   20, "%d %b"),
    ("Weekly (last 12w)",    "W-FRI", 12, "%d %b"),
    ("Monthly (last 12m)",   "M",    12, "%b %y"),
    ("Quarterly (last 8q)",  "Q",     8, "Q%q %y"),
]


def resample_rule(rule: str) -> str:
    """pandas >= 2.2 renamed 'M'/'Q' to 'ME'/'QE'."""
    new = {"M": "ME", "Q": "QE"}
    try:
        pd.tseries.frequencies.to_offset(new.get(rule, rule))
        return new.get(rule, rule)
    except ValueError:
        return rule


# ----------------------------------------------------------------------------
# 2. Data
# ----------------------------------------------------------------------------
def load_prices(tickers, period="5y"):
    px = yf.download(tickers, period=period, auto_adjust=True, progress=False)["Close"]
    # crypto trades on weekends -> align to the equity calendar
    return px.dropna(how="all").ffill()


def returns_at_scale(prices: pd.DataFrame, rule, n):
    p = prices if rule is None else prices.resample(resample_rule(rule)).last()
    return p.pct_change().dropna(how="all").tail(n)


# ----------------------------------------------------------------------------
# 3. Build the hierarchical matrix (sector mean row + member rows)
# ----------------------------------------------------------------------------
def build_matrix(rets: pd.DataFrame):
    rows, labels, is_sector = [], [], []
    for sector, tickers in HIERARCHY.items():
        members = [t for t in tickers if t in rets.columns]
        if not members:
            continue
        block = rets[members]
        rows.append(block.mean(axis=1).values)          # equal-weight sector return
        labels.append(sector.upper())
        is_sector.append(True)
        for t in members:
            rows.append(block[t].values)
            labels.append(f"   {t}")
            is_sector.append(False)
    return np.array(rows), labels, np.array(is_sector)


# ----------------------------------------------------------------------------
# 4. Plot
# ----------------------------------------------------------------------------
def plot_multiscale_heatmap(prices: pd.DataFrame, annotate=True):
    mats = []
    for label, rule, n, fmt in SCALES:
        r = returns_at_scale(prices, rule, n)
        M, labels, is_sector = build_matrix(r)
        mats.append((label, r.index, M, fmt))

    widths = [m[2].shape[1] for m in mats]
    fig = plt.figure(figsize=(20, 11), facecolor="#0e1117")
    gs = GridSpec(1, len(mats), width_ratios=widths, wspace=0.06)
    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad("#1a1d24")

    for i, (label, idx, M, fmt) in enumerate(mats):
        ax = fig.add_subplot(gs[0, i], facecolor="#0e1117")

        # each scale gets its own robust colour range (a 1-day move != a 1-quarter move)
        vmax = np.nanpercentile(np.abs(M), 95) or 0.01
        norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
        im = ax.imshow(np.ma.masked_invalid(M) * 1.0, aspect="auto", cmap=cmap, norm=norm)

        # x labels
        if "%q" in fmt:
            xt = [f"Q{d.quarter} {d.strftime('%y')}" for d in idx]
        else:
            xt = [d.strftime(fmt) for d in idx]
        ax.set_xticks(range(len(idx)))
        ax.set_xticklabels(xt, rotation=60, ha="right", fontsize=8, color="#c9d1d9")
        ax.set_title(label, color="white", fontsize=12, fontweight="bold", pad=10)

        # y labels only on the first panel
        if i == 0:
            ax.set_yticks(range(len(labels)))
            ax.set_yticklabels(labels, fontsize=9, color="#c9d1d9")
            for tick, sec in zip(ax.get_yticklabels(), is_sector):
                if sec:
                    tick.set_fontweight("bold")
                    tick.set_color("white")
        else:
            ax.set_yticks([])

        # separators between sector groups
        for r_i in np.where(is_sector)[0]:
            ax.axhline(r_i - 0.5, color="#0e1117", lw=3)
            ax.axhline(r_i + 0.5, color="#0e1117", lw=1.5)
        ax.set_xticks(np.arange(-0.5, len(idx), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(labels), 1), minor=True)
        ax.grid(which="minor", color="#0e1117", lw=0.6)
        ax.tick_params(which="minor", length=0)
        for s in ax.spines.values():
            s.set_visible(False)

        # cell annotations (only when the panel is small enough to read)
        if annotate and M.shape[1] <= 12:
            for (y, x), v in np.ndenumerate(M):
                if np.isfinite(v):
                    ax.text(x, y, f"{v*100:.1f}", ha="center", va="center",
                            fontsize=6.5, color="black",
                            fontweight="bold" if is_sector[y] else "normal")

        cb = fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.14, fraction=0.025)
        cb.ax.tick_params(labelsize=7, colors="#c9d1d9")
        cb.ax.xaxis.set_major_formatter(lambda v, _: f"{v*100:.0f}%")
        cb.outline.set_visible(False)

    fig.suptitle("Multiscale Temporal Heatmap  |  returns by sector hierarchy x time scale",
                 color="white", fontsize=16, fontweight="bold", y=0.98)
    return fig


if __name__ == "__main__":
    all_tickers = [t for ts in HIERARCHY.values() for t in ts]
    prices = load_prices(all_tickers)
    fig = plot_multiscale_heatmap(prices)
    fig.savefig("multiscale_heatmap.png", dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.show()
