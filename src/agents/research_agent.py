"""
ResearchAgent — fetches and prioritizes all data for the AnalystAgent.

Flow:
  1. Fetch portfolio from Public.com
  2. Fetch Finnhub data for every holding (quote, news, fundamentals, earnings, EPS surprises)
  3. Fetch sector ETF performance + macro indicators
  4. Use Claude to prioritize holdings by urgency and flag what needs attention
  5. Fetch sector watchlist data and score candidates for entry opportunities
  6. Return a structured research package ready for AnalystAgent

The LLM step is deliberately lightweight — its only job is prioritization,
not analysis. Analysis is the AnalystAgent's job.
"""

import json
import os
import time
from datetime import date, timedelta
from typing import Any

import anthropic
import pandas as pd
import yfinance as yf

from src.data import finnhub_client, market_data, public_com
from src.data.market_data import get_iv_skew, get_short_interest
from src.db.schema import get_connection, init_db


MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")


def _llm_prioritize(
    holdings: list[dict[str, Any]],
    ticker_data: dict[str, Any],
    upcoming_earnings: list[dict[str, Any]],
    market: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Ask Claude to rank holdings by urgency and explain why each warrants attention.
    Returns list of { ticker, urgency_rank, urgency_flags } sorted high → low urgency.
    """
    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

    earnings_map = {e["ticker"]: e for e in upcoming_earnings}

    # Compact one-line summary per ticker — keeps prompt small enough to avoid truncation
    summary_lines = []
    for h in holdings:
        t = h["ticker"]
        td = ticker_data.get(t, {})
        quote = td.get("quote", {})
        momentum = td.get("momentum", {})
        news = td.get("news", [])
        earnings_info = earnings_map.get(t, {})

        weight = h['portfolio_weight_pct'] or 0
        day_chg = quote.get('change_pct') or 0
        parts = [
            f"{t}",
            f"w={weight:.0f}%",
            f"day={day_chg:+.1f}%",
            f"1m={momentum.get('momentum_1m_pct', 'N/A')}%",
            f"news={len(news)}",
        ]
        if earnings_info:
            parts.append(f"EARNINGS={earnings_info['date']}")
        summary_lines.append(" ".join(parts))

    vix = market.get("vix", {}).get("price", "N/A")
    spy_week = market.get("spy", {}).get("week_pct", "N/A")

    prompt = (
        f"Rank these {len(holdings)} stock holdings by urgency for today's report. "
        f"Market: SPY week={spy_week}%, VIX={vix}.\n\n"
        + "\n".join(summary_lines)
        + "\n\nConsider: upcoming earnings (highest urgency), large day moves, big 1m losses, high weight concentration."
        "\n\nReturn ONLY a JSON array, no markdown:\n"
        '[{"ticker":"X","urgency_rank":1,"urgency_flags":["reason"]}]'
    )

    resp = client.messages.create(
        model=MODEL,
        max_tokens=1200,
        system="Output only a valid JSON array. No markdown, no explanation, no text before or after the array.",
        messages=[{"role": "user", "content": prompt}],
    )
    raw = resp.content[0].text.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

    # Handle cases where LLM returns explanation text after the JSON array
    # Find the closing bracket of the first complete JSON array
    bracket_depth = 0
    end_idx = 0
    for i, ch in enumerate(raw):
        if ch == "[":
            bracket_depth += 1
        elif ch == "]":
            bracket_depth -= 1
            if bracket_depth == 0:
                end_idx = i + 1
                break
    if end_idx:
        raw = raw[:end_idx]

    ranked: list[dict[str, Any]] = json.loads(raw)
    return ranked


def _score_ticker(momentum: dict, fundamentals: dict, short_interest: dict, news: list) -> float:
    """Signal-strength score 0-10. Higher = stronger case for analyst evaluation."""
    score = 0.0
    m1  = momentum.get("momentum_1m_pct")
    m3  = momentum.get("momentum_3m_pct")
    m12 = momentum.get("momentum_12m_pct")
    cur = momentum.get("current_price") or 0
    low = fundamentals.get("week52_low") or 0
    high = fundamentals.get("week52_high") or 0

    # Momentum signals
    if m1 is not None:
        if m1 > 10:
            score += 2.5
        elif m1 > 5:
            score += 1.5
        elif m1 > 0:
            score += 0.5
    if m3 is not None and m3 > 10:
        score += 1.5
    if m12 is not None and m12 > 20:
        score += 1.0

    # Mean reversion: big recent drop + near 52w low
    if m1 is not None and m1 < -15 and low and cur and cur / low < 1.25:
        score += 2.5

    # 52-week proximity
    if low and high and cur:
        rng = high - low
        if rng > 0:
            pct_from_low = (cur - low) / rng
            if pct_from_low < 0.20:
                score += 2.0   # near 52w low — potential contrarian entry
            elif pct_from_low > 0.85:
                score += 1.0   # near 52w high — momentum continuation

    # Short squeeze potential
    sr = short_interest.get("short_ratio") or 0
    if sr > 8:
        score += 1.5
    elif sr > 5:
        score += 0.5

    # Analyst revision momentum
    # (passed through via td["analyst"] — checked in run_discovery, not here)

    # News catalyst present
    if len(news) > 3:
        score += 1.0
    elif len(news) > 0:
        score += 0.5

    return round(score, 2)


def _fetch_watchlist_data() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """
    Read the active watchlist from DB, fetch market data, score candidates,
    and return the top 8 with full Finnhub data.

    Returns:
        watchlist_data:   { ticker: td_dict } for top candidates (Finnhub + momentum)
        watchlist_ranked: list of { ticker, sector, score } sorted high -> low
    """
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT ticker, sector FROM watchlist_tickers WHERE active = 1"
        ).fetchall()

    if not rows:
        return {}, []

    all_tickers = [r["ticker"] for r in rows]
    sector_map  = {r["ticker"]: r["sector"] for r in rows}

    # ── Bulk yfinance price download (one call for all watchlist tickers) ──
    print(f"  Fetching price history for {len(all_tickers)} watchlist tickers...")
    end   = date.today()
    start = end - timedelta(days=400)

    try:
        raw = yf.download(
            all_tickers, start=start.isoformat(), end=end.isoformat(),
            auto_adjust=True, progress=False,
        )
        if isinstance(raw.columns, pd.MultiIndex):
            close_df = raw["Close"].dropna(how="all")
        elif "Close" in raw.columns:
            # Single-ticker fallback
            close_df = raw[["Close"]].rename(columns={"Close": all_tickers[0]})
        else:
            close_df = pd.DataFrame()
    except Exception as e:
        print(f"  Warning: watchlist price fetch failed: {e}")
        close_df = pd.DataFrame()

    # Compute momentum + 52w stats from price history
    price_stats: dict[str, dict] = {}
    for ticker in all_tickers:
        col_name = ticker
        if col_name not in close_df.columns:
            continue
        col = close_df[col_name].dropna()
        if len(col) < 5:
            continue
        cur = float(col.iloc[-1])

        def pct(n: int) -> float | None:
            idx = min(n, len(col) - 1)
            if idx <= 0:
                return None
            p = float(col.iloc[-idx])
            return round((cur - p) / p * 100, 2) if p else None

        window = col.iloc[-252:]
        price_stats[ticker] = {
            "current_price":      round(cur, 2),
            "week52_high":        round(float(window.max()), 2) if len(window) >= 30 else None,
            "week52_low":         round(float(window.min()), 2) if len(window) >= 30 else None,
            "momentum_1m_pct":    pct(21),
            "momentum_3m_pct":    pct(63),
            "momentum_12m_pct":   pct(252),
        }

    # ── Pre-score all tickers (no Finnhub yet) and pick top 8 ──────────────
    pre_scored = []
    for ticker, ps in price_stats.items():
        pre_score = _score_ticker(
            momentum={
                "momentum_1m_pct":  ps["momentum_1m_pct"],
                "momentum_3m_pct":  ps["momentum_3m_pct"],
                "momentum_12m_pct": ps["momentum_12m_pct"],
                "current_price":    ps["current_price"],
            },
            fundamentals={
                "week52_high": ps["week52_high"],
                "week52_low":  ps["week52_low"],
            },
            short_interest={},
            news=[],
        )
        pre_scored.append((ticker, pre_score))

    pre_scored.sort(key=lambda x: x[1], reverse=True)
    top_tickers = [t for t, _ in pre_scored[:8]]

    # ── Full Finnhub fetch for top 8 only ──────────────────────────────────
    print(f"  Fetching Finnhub data for top {len(top_tickers)} watchlist candidates...")
    watchlist_data: dict[str, Any] = {}
    for ticker in top_tickers:
        ps = price_stats.get(ticker, {})
        print(f"    {ticker} ({sector_map.get(ticker, '?')})...")
        try:
            td = finnhub_client.fetch_all_for_ticker(ticker)
        except Exception as e:
            print(f"    Warning: Finnhub failed for {ticker}: {e}")
            td = {"ticker": ticker}
        time.sleep(0.3)

        # Inject price history momentum (more accurate than Finnhub fundamentals alone)
        td["momentum"] = {
            "current_price":      ps.get("current_price"),
            "momentum_1m_pct":    ps.get("momentum_1m_pct"),
            "momentum_3m_pct":    ps.get("momentum_3m_pct"),
            "momentum_12m_pct":   ps.get("momentum_12m_pct"),
        }
        # Override 52w from our price history (more accurate than Finnhub)
        if isinstance(td.get("fundamentals"), dict):
            td["fundamentals"]["week52_high"] = ps.get("week52_high") or td["fundamentals"].get("week52_high")
            td["fundamentals"]["week52_low"]  = ps.get("week52_low")  or td["fundamentals"].get("week52_low")
        else:
            td["fundamentals"] = {"week52_high": ps.get("week52_high"), "week52_low": ps.get("week52_low")}

        # Short interest (best-effort)
        try:
            td["short_interest"] = get_short_interest(ticker)
        except Exception:
            td["short_interest"] = {}
        time.sleep(0.2)

        td["sector"] = sector_map.get(ticker, "unknown")
        watchlist_data[ticker] = td

    # ── Final score with full data ─────────────────────────────────────────
    watchlist_ranked: list[dict[str, Any]] = []
    for ticker, td in watchlist_data.items():
        score = _score_ticker(
            momentum=td.get("momentum", {}),
            fundamentals=td.get("fundamentals", {}),
            short_interest=td.get("short_interest", {}),
            news=td.get("news", []),
        )
        td["watchlist_score"] = score
        watchlist_ranked.append({
            "ticker": ticker,
            "sector": sector_map.get(ticker, "unknown"),
            "score":  score,
        })

    watchlist_ranked.sort(key=lambda x: x["score"], reverse=True)
    return watchlist_data, watchlist_ranked


def run() -> dict[str, Any]:
    """
    Main entry point. Returns the full research package.
    """
    init_db()

    print("Fetching portfolio from Public.com...")
    portfolio = public_com.get_portfolio()
    holdings = portfolio["holdings"]
    tickers = [h["ticker"] for h in holdings]

    if not tickers:
        return {"error": "No holdings found in portfolio", "portfolio": portfolio}

    print(f"Found {len(tickers)} holdings: {', '.join(tickers)}")

    # Fetch per-ticker data
    ticker_data: dict[str, Any] = {}
    for ticker in tickers:
        print(f"  Fetching Finnhub data for {ticker}...")
        try:
            ticker_data[ticker] = finnhub_client.fetch_all_for_ticker(ticker)
        except Exception as e:
            print(f"  Warning: Finnhub fetch failed for {ticker}: {e}")
            ticker_data[ticker] = {"ticker": ticker, "error": str(e)}
        time.sleep(0.3)

    # Fetch price history + momentum for each ticker
    print("Fetching price history and momentum...")
    for ticker in tickers:
        try:
            momentum = market_data.get_price_history(ticker)
            ticker_data[ticker]["momentum"] = momentum
        except Exception as e:
            print(f"  Warning: momentum fetch failed for {ticker}: {e}")
        time.sleep(0.1)

    # Fetch short interest + IV skew (equity tickers only, best-effort)
    print("Fetching short interest and IV skew...")
    for ticker in tickers:
        holding = next((h for h in holdings if h["ticker"] == ticker), {})
        if holding.get("asset_type") not in ("EQUITY", None):
            continue
        try:
            ticker_data[ticker]["short_interest"] = get_short_interest(ticker)
        except Exception:
            ticker_data[ticker]["short_interest"] = {}
        try:
            ticker_data[ticker]["iv_skew"] = get_iv_skew(ticker)
        except Exception:
            ticker_data[ticker]["iv_skew"] = {}
        time.sleep(0.2)

    # Earnings calendar (all tickers at once)
    print("Fetching earnings calendar...")
    try:
        upcoming_earnings = finnhub_client.get_earnings_calendar(tickers)
    except Exception as e:
        print(f"  Warning: earnings calendar failed: {e}")
        upcoming_earnings = []

    # Market-wide data
    print("Fetching sector ETF performance and macro...")
    try:
        market = market_data.get_sector_etf_performance()
    except Exception as e:
        print(f"  Warning: sector data failed: {e}")
        market = {}

    try:
        macro = market_data.get_macro_indicators()
    except Exception as e:
        print(f"  Warning: macro data failed: {e}")
        macro = {}

    # LLM prioritization
    print("Running LLM prioritization...")
    try:
        priority = _llm_prioritize(holdings, ticker_data, upcoming_earnings, market)
    except Exception as e:
        print(f"  Warning: LLM prioritization failed: {e}. Using portfolio-weight order.")
        priority = [
            {"ticker": h["ticker"], "urgency_rank": i + 1, "urgency_flags": ["default order"]}
            for i, h in enumerate(holdings)
        ]

    # ── Sector watchlist discovery ─────────────────────────────────────────
    print("Fetching watchlist candidates...")
    try:
        watchlist_data, watchlist_ranked = _fetch_watchlist_data()
    except Exception as e:
        print(f"  Warning: watchlist fetch failed: {e}")
        watchlist_data, watchlist_ranked = {}, []

    return {
        "portfolio":        portfolio,
        "ticker_data":      ticker_data,
        "upcoming_earnings": upcoming_earnings,
        "market":           market,
        "macro":            macro,
        "priority":         priority,
        "watchlist_data":   watchlist_data,
        "watchlist_ranked": watchlist_ranked,
    }
