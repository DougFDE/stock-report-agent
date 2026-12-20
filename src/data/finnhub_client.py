"""
Finnhub data fetcher.
Covers: real-time quotes, company news, fundamentals, earnings calendar, analyst consensus.
Free tier: 60 requests/minute — we batch carefully to stay within limits.
"""

import os
import time
from datetime import date, timedelta
from typing import Any

import finnhub


def _client() -> finnhub.Client:
    key = os.getenv("FINNHUB_API_KEY")
    if not key:
        raise RuntimeError("FINNHUB_API_KEY is not set in .env")
    return finnhub.Client(api_key=key)


def get_quote(ticker: str) -> dict[str, Any]:
    """
    Current price data.
    Returns: { ticker, price, change_pct, high, low, prev_close }
    """
    data = _client().quote(ticker)
    return {
        "ticker": ticker,
        "price": data.get("c", 0),
        "change_pct": data.get("dp", 0),
        "high": data.get("h", 0),
        "low": data.get("l", 0),
        "prev_close": data.get("pc", 0),
    }


def get_company_news(ticker: str, days_back: int = 2) -> list[dict[str, Any]]:
    """
    Recent news for a single ticker.
    Returns list of { headline, summary, source, url, datetime }
    """
    today = date.today()
    from_date = (today - timedelta(days=days_back)).isoformat()
    to_date = today.isoformat()

    raw = _client().company_news(ticker, _from=from_date, to=to_date)
    results = []
    for item in raw[:10]:  # Cap at 10 per ticker
        results.append({
            "headline": item.get("headline", ""),
            "summary": item.get("summary", ""),
            "source": item.get("source", ""),
            "url": item.get("url", ""),
            "datetime": item.get("datetime", 0),
        })
    return results


def get_basic_financials(ticker: str) -> dict[str, Any]:
    """
    Key fundamental metrics: P/E, EPS, 52-week range, revenue growth.
    """
    data = _client().company_basic_financials(ticker, "all")
    metric = data.get("metric", {})
    series = data.get("series", {}).get("annual", {})

    # EPS trend — last 4 quarters for revision detection
    eps_annual = series.get("eps", [])
    eps_trend = [round(e["v"], 2) for e in eps_annual[:4]] if eps_annual else []

    return {
        "ticker": ticker,
        "pe_ratio": metric.get("peNormalizedAnnual"),
        "ps_ratio": metric.get("psAnnual"),
        "pb_ratio": metric.get("pbAnnual"),
        "revenue_growth_1y": metric.get("revenueGrowthTTMYoy"),
        "gross_margin": metric.get("grossMarginTTM"),
        "operating_margin": metric.get("operatingMarginTTM"),
        "roe": metric.get("roeTTM"),
        "week52_high": metric.get("52WeekHigh"),
        "week52_low": metric.get("52WeekLow"),
        "week52_high_date": metric.get("52WeekHighDate"),
        "beta": metric.get("beta"),
        "eps_trend_annual": eps_trend,  # Most recent first
    }


def get_analyst_consensus(ticker: str) -> dict[str, Any]:
    """
    Analyst recommendation consensus + revision direction (free tier).

    Revision direction compares this month's bullish count (strong_buy + buy)
    vs. last month's — research shows revision momentum is more predictive
    than the consensus level alone.
    """
    rec = _client().recommendation_trends(ticker)
    latest_rec = rec[0] if rec else {}
    prev_rec    = rec[1] if len(rec) > 1 else {}

    def bullish_count(r: dict) -> int:
        return (r.get("strongBuy") or 0) + (r.get("buy") or 0)

    latest_bullish = bullish_count(latest_rec)
    prev_bullish   = bullish_count(prev_rec)

    if prev_rec and latest_bullish > prev_bullish:
        revision_direction = "up"
    elif prev_rec and latest_bullish < prev_bullish:
        revision_direction = "down"
    elif prev_rec:
        revision_direction = "flat"
    else:
        revision_direction = None  # no prior month to compare

    return {
        "ticker":               ticker,
        "target_high":          None,
        "target_low":           None,
        "target_mean":          None,
        "strong_buy":           latest_rec.get("strongBuy", 0),
        "buy":                  latest_rec.get("buy", 0),
        "hold":                 latest_rec.get("hold", 0),
        "sell":                 latest_rec.get("sell", 0),
        "strong_sell":          latest_rec.get("strongSell", 0),
        "revision_direction":   revision_direction,   # up | down | flat | None
        "prev_bullish_count":   prev_bullish,
        "curr_bullish_count":   latest_bullish,
    }


def get_earnings_calendar(tickers: list[str]) -> list[dict[str, Any]]:
    """
    Upcoming earnings dates for a list of tickers.
    Looks 30 days forward.
    """
    today = date.today()
    to_date = (today + timedelta(days=30)).isoformat()
    from_date = today.isoformat()

    raw = _client().earnings_calendar(_from=from_date, to=to_date, symbol="", international=False)
    earnings = raw.get("earningsCalendar", [])

    ticker_set = {t.upper() for t in tickers}
    upcoming = []
    for e in earnings:
        if e.get("symbol", "").upper() in ticker_set:
            upcoming.append({
                "ticker": e["symbol"].upper(),
                "date": e.get("date", ""),
                "eps_estimate": e.get("epsEstimate"),
                "revenue_estimate": e.get("revenueEstimate"),
            })
    return upcoming


def get_eps_surprises(ticker: str) -> list[dict[str, Any]]:
    """
    Last 4 quarters of EPS surprises — positive surprises signal upward revisions.
    """
    raw = _client().company_earnings(ticker, limit=4)
    results = []
    for e in raw:
        actual = e.get("actual")
        estimate = e.get("estimate")
        surprise_pct = None
        if actual is not None and estimate and estimate != 0:
            surprise_pct = round((actual - estimate) / abs(estimate) * 100, 1)
        results.append({
            "period": e.get("period", ""),
            "actual": actual,
            "estimate": estimate,
            "surprise_pct": surprise_pct,
        })
    return results


def fetch_all_for_ticker(ticker: str, days_back: int = 2) -> dict[str, Any]:
    """
    Convenience: fetch everything for one ticker in sequence.
    Each sub-call fails independently — partial data is better than no data.
    """
    result: dict[str, Any] = {"ticker": ticker}

    def _try(key: str, fn, *args, **kwargs) -> None:
        try:
            result[key] = fn(*args, **kwargs)
        except Exception as e:
            result[key] = {"_error": str(e)}
        time.sleep(0.5)  # Conservative sleep to avoid rate limits

    _try("quote", get_quote, ticker)
    _try("news", get_company_news, ticker, days_back=days_back)
    _try("fundamentals", get_basic_financials, ticker)
    _try("analyst", get_analyst_consensus, ticker)
    _try("eps_surprises", get_eps_surprises, ticker)

    return result
