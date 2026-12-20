"""
Market and macro data via yfinance and FRED.
Covers: price history, momentum, sector ETFs, VIX, macro indicators.
"""

import os
from datetime import date, timedelta
from typing import Any

import pandas as pd
import yfinance as yf


# ── Sector ETFs used for sector classification ───────────────────────────────

SECTOR_ETFS = {
    "Technology":           "XLK",
    "Financials":           "XLF",
    "Healthcare":           "XLV",
    "Consumer Discretionary": "XLY",
    "Consumer Staples":     "XLP",
    "Energy":               "XLE",
    "Industrials":          "XLI",
    "Materials":            "XLB",
    "Real Estate":          "XLRE",
    "Utilities":            "XLU",
    "Communication":        "XLC",
}


def get_price_history(ticker: str, days: int = 365) -> dict[str, Any]:
    """
    Historical price data for momentum calculation.
    Returns: { ticker, momentum_1m_pct, momentum_3m_pct, momentum_12m_pct,
               current_price, price_history (list of {date, close}) }
    """
    end = date.today()
    start = end - timedelta(days=days + 10)  # Buffer for weekends

    df = yf.download(ticker, start=start.isoformat(), end=end.isoformat(),
                     auto_adjust=True, progress=False)
    if df.empty:
        return {"ticker": ticker, "error": "no price data"}

    # yfinance 1.2+ returns MultiIndex columns — flatten to single ticker
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    closes = df["Close"].dropna()
    current = float(closes.iloc[-1])

    def momentum(days_back: int) -> float | None:
        idx = min(days_back, len(closes) - 1)
        if idx <= 0:
            return None
        past = float(closes.iloc[-idx])
        return round((current - past) / past * 100, 2) if past else None

    history = [
        {"date": str(d.date()), "close": round(float(p), 2)}
        for d, p in zip(closes.index[-90:], closes.iloc[-90:])  # Last 90 days for charting
    ]

    def momentum_skip_recent(days_back: int, skip_days: int = 21) -> float | None:
        """
        12-1 momentum: return from days_back ago to skip_days ago.
        Skips the most recent month to avoid short-term reversal contamination.
        Academically validated window from Jegadeesh & Titman (2023).
        """
        if len(closes) < days_back:
            return None
        past = float(closes.iloc[-days_back])
        recent = float(closes.iloc[-skip_days])
        return round((recent - past) / past * 100, 2) if past else None

    return {
        "ticker": ticker,
        "current_price": round(current, 2),
        "momentum_1m_pct": momentum(21),
        "momentum_3m_pct": momentum(63),
        "momentum_12m_pct": momentum(252),
        "momentum_12m_minus_1m": momentum_skip_recent(252, 21),  # academically correct window
        "price_history": history,
    }


def get_sector_etf_performance() -> dict[str, Any]:
    """
    Week and month performance for all sector ETFs.
    Shows which sectors are hot/cold right now.
    """
    tickers = list(SECTOR_ETFS.values()) + ["SPY", "QQQ", "^VIX"]
    end = date.today()
    start = end - timedelta(days=35)

    raw = yf.download(
        tickers, start=start.isoformat(), end=end.isoformat(),
        auto_adjust=True, progress=False
    )
    # yfinance 1.2+ returns MultiIndex — extract Close level
    if isinstance(raw.columns, pd.MultiIndex):
        df = raw["Close"].dropna(how="all")
    else:
        df = raw["Close"].dropna(how="all") if "Close" in raw.columns else raw.dropna(how="all")

    results = {}
    for ticker in tickers:
        if ticker not in df.columns:
            continue
        col = df[ticker].dropna()
        if len(col) < 5:
            continue
        current = float(col.iloc[-1])
        week_ago = float(col.iloc[-5]) if len(col) >= 5 else current
        month_ago = float(col.iloc[-21]) if len(col) >= 21 else current

        results[ticker] = {
            "price": round(current, 2),
            "week_pct": round((current - week_ago) / week_ago * 100, 2),
            "month_pct": round((current - month_ago) / month_ago * 100, 2),
        }

    sector_summary = {
        sector: results.get(etf, {})
        for sector, etf in SECTOR_ETFS.items()
    }

    return {
        "sectors": sector_summary,
        "spy": results.get("SPY", {}),
        "qqq": results.get("QQQ", {}),
        "vix": results.get("^VIX", {}),
    }


def get_macro_indicators() -> dict[str, Any]:
    """
    Macro data from FRED API.
    Returns recent values for key indicators.
    """
    fred_key = os.getenv("FRED_API_KEY")
    if not fred_key:
        return {"error": "FRED_API_KEY not set — skipping macro data"}

    try:
        from fredapi import Fred
        fred = Fred(api_key=fred_key)

        def latest(series_id: str) -> float | None:
            try:
                s = fred.get_series(series_id)
                return round(float(s.dropna().iloc[-1]), 3)
            except Exception:
                return None

        return {
            "fed_funds_rate": latest("FEDFUNDS"),
            "cpi_yoy": latest("CPIAUCSL"),         # CPI — need to compute YoY separately
            "unemployment_rate": latest("UNRATE"),
            "10yr_treasury": latest("GS10"),
            "2yr_treasury": latest("GS2"),
            "gdp_growth": latest("A191RL1Q225SBEA"),  # Real GDP growth rate
        }
    except Exception as e:
        return {"error": f"FRED fetch failed: {e}"}


def get_short_interest(ticker: str) -> dict[str, Any]:
    """
    Short interest data via yfinance.
    High short interest + rising = bearish signal.
    Change in short ratio is more predictive than the level alone.
    Returns: { short_ratio, short_pct_float }
    """
    # Skip non-equity tickers
    if ticker in ("BTC", "ETH", "SOL") or len(ticker) > 10:
        return {}
    try:
        info = yf.Ticker(ticker).fast_info
        # fast_info doesn't have short data — fall back to info (slower but has it)
        full_info = yf.Ticker(ticker).info
        return {
            "short_ratio":     full_info.get("shortRatio"),        # days to cover
            "short_pct_float": full_info.get("shortPercentOfFloat"),  # % of float shorted
        }
    except Exception:
        return {}


def get_iv_skew(ticker: str) -> dict[str, Any]:
    """
    Options market IV skew: ATM put IV minus ATM call IV at nearest 30-day expiry.

    Research basis: Xing et al. — steeper put skew predicts ~10.9% annual underperformance
    on a risk-adjusted basis (options traders express bearish views through puts first).

    Positive skew = puts more expensive than calls = bearish informed flow.
    Negative skew = calls more expensive = bullish informed flow.

    Returns: { iv_skew, atm_put_iv, atm_call_iv, expiry_days } or {} on failure.
    """
    # Only equity tickers with active options markets
    if ticker in ("BTC", "ETH", "SOL") or len(ticker) > 10:
        return {}
    try:
        t = yf.Ticker(ticker)
        expirations = t.options
        if not expirations:
            return {}

        # Find expiry closest to 30 days out
        today = date.today()
        target = today + timedelta(days=30)
        closest_exp = min(
            expirations,
            key=lambda e: abs((date.fromisoformat(e) - target).days)
        )
        expiry_days = (date.fromisoformat(closest_exp) - today).days

        chain = t.option_chain(closest_exp)
        calls = chain.calls[["strike", "impliedVolatility"]].dropna()
        puts  = chain.puts[["strike",  "impliedVolatility"]].dropna()

        if calls.empty or puts.empty:
            return {}

        # Current price via fast_info (much faster than .info)
        current_price = t.fast_info.get("lastPrice") or t.fast_info.get("last_price")
        if not current_price:
            return {}

        # ATM = strike closest to current price
        atm_call_iv = float(
            calls.iloc[(calls["strike"] - current_price).abs().argsort().iloc[0]]["impliedVolatility"]
        )
        atm_put_iv = float(
            puts.iloc[(puts["strike"] - current_price).abs().argsort().iloc[0]]["impliedVolatility"]
        )

        return {
            "iv_skew":      round(atm_put_iv - atm_call_iv, 4),  # + = bearish, - = bullish
            "atm_put_iv":   round(atm_put_iv, 4),
            "atm_call_iv":  round(atm_call_iv, 4),
            "expiry_days":  expiry_days,
        }
    except Exception:
        return {}


def get_market_regime(market: dict[str, Any] | None = None) -> dict[str, Any]:
    """
    Classify the current market regime based on SPY 20-day return and VIX level.

    Regimes:
      high_vol  — VIX >= 25 (fear/uncertainty dominates, overrides direction)
      bull      — SPY 20d return > +3% and VIX < 25
      bear      — SPY 20d return < -3% and VIX < 25
      sideways  — everything else (low vol, choppy, no clear trend)

    Args:
        market: optional pre-fetched market dict from get_sector_etf_performance().
                If None, fetches SPY + VIX fresh (adds one yfinance call).

    Returns: { regime, spy_20d_pct, vix, label }
    """
    spy_20d = None
    vix_level = None

    if market:
        spy_20d = market.get("spy", {}).get("month_pct")   # ~21 trading days
        vix_level = market.get("vix", {}).get("price")

    if spy_20d is None or vix_level is None:
        try:
            end = date.today()
            start = end - timedelta(days=35)
            raw = yf.download(["SPY", "^VIX"], start=start.isoformat(), end=end.isoformat(),
                              auto_adjust=True, progress=False)
            if isinstance(raw.columns, pd.MultiIndex):
                df = raw["Close"].dropna(how="all")
            else:
                df = raw
            if "SPY" in df.columns:
                spy = df["SPY"].dropna()
                if len(spy) >= 21:
                    spy_20d = round((float(spy.iloc[-1]) - float(spy.iloc[-21])) / float(spy.iloc[-21]) * 100, 2)
            if "^VIX" in df.columns:
                vix = df["^VIX"].dropna()
                if not vix.empty:
                    vix_level = round(float(vix.iloc[-1]), 2)
        except Exception:
            pass

    spy_20d = spy_20d or 0.0
    vix_level = vix_level or 15.0

    if vix_level >= 25:
        regime = "high_vol"
        label = f"High Volatility (VIX {vix_level:.0f})"
    elif spy_20d > 3.0:
        regime = "bull"
        label = f"Bull (SPY +{spy_20d:.1f}% / 20d)"
    elif spy_20d < -3.0:
        regime = "bear"
        label = f"Bear (SPY {spy_20d:.1f}% / 20d)"
    else:
        regime = "sideways"
        label = f"Sideways (SPY {spy_20d:+.1f}% / 20d)"

    return {
        "regime": regime,
        "label": label,
        "spy_20d_pct": spy_20d,
        "vix": vix_level,
    }


def get_spy_return(start_date: str, end_date: str) -> float | None:
    """
    SPY return between two dates — used by EvalAgent for benchmarking.
    start_date / end_date: 'YYYY-MM-DD'
    Returns percentage return or None on failure.
    """
    try:
        raw = yf.download("SPY", start=start_date, end=end_date,
                          auto_adjust=True, progress=False)
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        df = raw["Close"].dropna()
        if len(df) < 2:
            return None
        entry = float(df.iloc[0])
        exit_ = float(df.iloc[-1])
        return round((exit_ - entry) / entry * 100, 4)
    except Exception:
        return None
