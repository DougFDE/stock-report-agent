"""
Chart generation for the email report.
All charts return base64-encoded PNG strings for inline embedding.

Palette validated for CVD separation and contrast on the light surface
(dataviz validator): series #C15F3C/#2F6FA8, polarity #22855A/#B3402E.
"""

import base64
import io
from datetime import date, timedelta
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import yfinance as yf

matplotlib.use("Agg")  # Non-interactive backend — no display needed

# ── Color palette (warm light) ────────────────────────────────────────────────
C_BG        = "#FDFBF7"   # chart surface — matches email card background
C_INK       = "#29261F"   # primary text
C_SECONDARY = "#57534A"   # value labels
C_MUTED     = "#8A857A"   # axis labels
C_GRID      = "#E8E1D4"   # hairline gridlines
C_BASELINE  = "#C9C2B2"   # axis / zero lines
C_SERIES_1  = "#C15F3C"   # terracotta — portfolio / primary series
C_SERIES_2  = "#2F6FA8"   # steel blue — benchmark / secondary series
C_GAIN      = "#22855A"
C_LOSS      = "#B3402E"


def _fig_to_bytes(fig: plt.Figure) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor=C_BG, dpi=120)
    buf.seek(0)
    data = buf.read()
    plt.close(fig)
    return data


def _fig_to_b64(fig: plt.Figure) -> str:
    return base64.b64encode(_fig_to_bytes(fig)).decode("utf-8")


def _apply_style(ax: plt.Axes, title: str = "") -> None:
    ax.set_facecolor(C_BG)
    ax.tick_params(colors=C_MUTED, labelsize=8, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(C_BASELINE)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.title.set_color(C_INK)
    ax.title.set_fontsize(10)
    ax.title.set_fontweight("bold")
    if title:
        ax.set_title(title, loc="left", pad=10)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_color(C_MUTED)


def portfolio_vs_spy(holdings: list[dict[str, Any]], total_value: float) -> str:
    """
    Line chart: portfolio total value vs SPY (normalized to same start) over 30 days.
    Uses per-holding price history weighted by current portfolio weights.
    """
    end = date.today()
    start = end - timedelta(days=35)

    tickers = [h["ticker"] for h in holdings if h["asset_type"] == "EQUITY"]
    spy_ticker = "SPY"

    all_tickers = tickers + [spy_ticker]
    try:
        raw = yf.download(all_tickers, start=start.isoformat(), end=end.isoformat(),
                          auto_adjust=True, progress=False)
        if isinstance(raw.columns, pd.MultiIndex):
            closes = raw["Close"]
        else:
            closes = raw[["Close"]] if "Close" in raw.columns else raw
    except Exception:
        closes = pd.DataFrame()

    fig, ax = plt.subplots(figsize=(7, 3), facecolor=C_BG)

    plotted = False

    if not closes.empty:
        weights = {h["ticker"]: h["portfolio_weight_pct"] / 100.0 for h in holdings}
        port_series = None

        for ticker in tickers:
            if ticker not in closes.columns:
                continue
            col = closes[ticker].dropna()
            if col.empty:
                continue
            normalized = col / col.iloc[0]
            w = weights.get(ticker, 0)
            if port_series is None:
                port_series = normalized * w
            else:
                port_series = port_series.add(normalized * w, fill_value=0)

        if port_series is not None and not port_series.empty:
            port_norm = port_series / port_series.iloc[0] * 100
            ax.plot(port_norm.index, port_norm.values, color=C_SERIES_1, linewidth=2,
                    label="Portfolio", zorder=3)
            plotted = True

        if spy_ticker in closes.columns:
            spy = closes[spy_ticker].dropna()
            if not spy.empty:
                spy_norm = spy / spy.iloc[0] * 100
                ax.plot(spy_norm.index, spy_norm.values, color=C_SERIES_2, linewidth=1.6,
                        label="SPY", linestyle=(0, (4, 2)), zorder=2)
                plotted = True

    if not plotted:
        ax.text(0.5, 0.5, "Chart data unavailable", transform=ax.transAxes,
                ha="center", va="center", color=C_MUTED)

    _apply_style(ax, "Portfolio vs SPY — 30 days, indexed to 100")
    ax.axhline(100, color=C_BASELINE, linewidth=0.8, linestyle=":", zorder=1)
    ax.grid(axis="y", color=C_GRID, linewidth=0.6, zorder=0)
    # Legend in the top row, right-aligned so it shares the row with the
    # left-aligned title without overlapping it
    ax.legend(frameon=False, labelcolor=C_SECONDARY, fontsize=8, ncol=2,
              loc="lower right", bbox_to_anchor=(1.0, 1.0))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %d"))
    ax.xaxis.set_major_locator(matplotlib.dates.WeekdayLocator(byweekday=0))
    plt.xticks(rotation=0)
    fig.tight_layout()
    return _fig_to_b64(fig)


def top_movers_bar(holdings: list[dict[str, Any]], n: int = 8) -> str:
    """Horizontal bar chart of day % change for top holdings by weight."""
    candidates = [h for h in holdings if h.get("portfolio_weight_pct", 0) >= 0.1]
    candidates = sorted(candidates, key=lambda h: h["portfolio_weight_pct"], reverse=True)[:n]
    candidates = sorted(candidates, key=lambda h: h.get("day_change_pct", 0))

    tickers = [h["ticker"][:12] for h in candidates]
    changes = [h.get("day_change_pct", 0) for h in candidates]
    colors  = [C_GAIN if c >= 0 else C_LOSS for c in changes]

    fig, ax = plt.subplots(figsize=(6, max(2.5, len(tickers) * 0.4)), facecolor=C_BG)
    bars = ax.barh(tickers, changes, color=colors, height=0.55,
                   edgecolor=C_BG, linewidth=1, zorder=3)
    ax.axvline(0, color=C_BASELINE, linewidth=1, zorder=2)

    # Pad both x-limits so end-of-bar labels never run past the plot edge
    lo = min(changes + [0])
    hi = max(changes + [0])
    span = max(hi - lo, 0.5)
    ax.set_xlim(lo - span * 0.22, hi + span * 0.22)

    # Value labels stay in ink, not series color
    for bar, val in zip(bars, changes):
        x = bar.get_width()
        ax.text(x + (span * 0.02 if x >= 0 else -span * 0.02),
                bar.get_y() + bar.get_height() / 2,
                f"{val:+.2f}%", va="center", ha="left" if x >= 0 else "right",
                color=C_SECONDARY, fontsize=7.5)

    _apply_style(ax, "Day change by position")
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f%%"))
    ax.grid(axis="x", color=C_GRID, linewidth=0.6, zorder=0)
    fig.tight_layout()
    return _fig_to_b64(fig)


def sector_allocation_pie(holdings: list[dict[str, Any]]) -> str:
    """Horizontal bar chart of portfolio allocation by sector (name kept for callers)."""
    sector_map = {
        "SOFI": "Fintech", "AMD": "Semiconductors", "NVDA": "Semiconductors",
        "RKLB": "Aerospace", "GOOG": "Big Tech", "AAPL": "Big Tech",
        "AMZN": "Big Tech", "CRM": "Enterprise SW", "DRTS": "Biotech",
        "RZLV": "AI/Speculative", "NFE": "Energy", "BTC": "Crypto",
    }
    buckets: dict[str, float] = {}
    for h in holdings:
        ticker = h["ticker"].upper()
        asset_type = h.get("asset_type", "EQUITY")
        if asset_type == "CRYPTO":
            sector = "Crypto"
        elif "C000" in ticker or asset_type == "OPTION":
            sector = "Options"
        else:
            sector = sector_map.get(ticker, "Other")
        buckets[sector] = buckets.get(sector, 0) + h.get("portfolio_weight_pct", 0)

    sorted_items = sorted(buckets.items(), key=lambda x: x[1], reverse=True)
    labels, sizes = [], []
    other = 0.0
    for label, size in sorted_items:
        if size >= 1.0:
            labels.append(label)
            sizes.append(size)
        else:
            other += size
    if other > 0:
        labels.append("Other")
        sizes.append(other)

    # Reverse so the largest sector renders at the top
    labels = labels[::-1]
    sizes = sizes[::-1]

    fig, ax = plt.subplots(figsize=(6, max(2.2, len(labels) * 0.38)), facecolor=C_BG)
    bars = ax.barh(labels, sizes, color=C_SERIES_1, height=0.55,
                   edgecolor=C_BG, linewidth=1, zorder=3)

    for bar, val in zip(bars, sizes):
        ax.text(bar.get_width() + 0.4, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", ha="left",
                color=C_SECONDARY, fontsize=7.5)

    _apply_style(ax, "Portfolio allocation by sector")
    ax.set_xlim(0, max(sizes) * 1.18 if sizes else 1)
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    ax.grid(axis="x", color=C_GRID, linewidth=0.6, zorder=0)
    fig.tight_layout()
    return _fig_to_b64(fig)


def recommendation_accuracy(eval_results: list[dict[str, Any]]) -> str:
    """Monthly direction-accuracy bars, single axis. Alpha lives in the stat tiles."""
    if not eval_results:
        fig, ax = plt.subplots(figsize=(6, 2.5), facecolor=C_BG)
        ax.text(0.5, 0.5, "No closed recommendations yet", transform=ax.transAxes,
                ha="center", va="center", color=C_MUTED, fontsize=9)
        _apply_style(ax, "Recommendation accuracy")
        fig.tight_layout()
        return _fig_to_b64(fig)

    df = pd.DataFrame(eval_results)
    df["evaluated_at"] = pd.to_datetime(df["evaluated_at"])
    df["month"] = df["evaluated_at"].dt.to_period("M").astype(str)

    monthly = df.groupby("month").agg(
        accuracy=("direction_correct", "mean"),
        count=("id", "count"),
    ).reset_index()

    fig, ax = plt.subplots(figsize=(6, 2.8), facecolor=C_BG)

    x = range(len(monthly))
    bars = ax.bar(x, monthly["accuracy"] * 100, color=C_SERIES_2, width=0.55,
                  edgecolor=C_BG, linewidth=1, zorder=3)

    # Direct labels: accuracy on the bar, call count under the month
    for xi, bar, acc, cnt in zip(x, bars, monthly["accuracy"], monthly["count"]):
        ax.text(xi, bar.get_height() + 3, f"{acc * 100:.0f}%",
                ha="center", va="bottom", color=C_SECONDARY, fontsize=8)

    ax.set_xticks(list(x))
    ax.set_xticklabels(
        [f"{m}\n({c} calls)" for m, c in zip(monthly["month"], monthly["count"])],
        fontsize=7,
    )
    ax.set_ylim(0, 118)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    ax.axhline(50, color=C_BASELINE, linewidth=0.8, linestyle=":", zorder=1)
    ax.text(len(monthly) - 0.42, 52, "coin flip", color=C_MUTED, fontsize=7, ha="right")

    _apply_style(ax, "Direction accuracy by month")
    ax.grid(axis="y", color=C_GRID, linewidth=0.6, zorder=0)
    fig.tight_layout()
    return _fig_to_b64(fig)
