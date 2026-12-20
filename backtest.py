#!/usr/bin/env python3
"""
Backtest: two-agent system for historical prediction validation.

PREDICTOR AGENT: For each date in the past 30 days, generates predictions
  using only data available as of that date (no future leakage).

CHECKER AGENT: Compares each prediction against actual outcomes.
  Scores direction accuracy, % return, and alpha vs SPY.

Usage:
    python backtest.py                   # weekly snapshots (5 dates, ~$2-4, ~12 min)
    python backtest.py --daily           # all trading days (~22 dates, more expensive)
    python backtest.py --holdings-only   # skip sector watchlist
    python backtest.py --check-only      # re-check stored predictions, no new LLM calls
    python backtest.py --clear           # reset predictions table and exit
    python backtest.py --json            # dump JSON results to stdout
"""

import argparse
import json
import sys
import time
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yfinance as yf
from dotenv import load_dotenv

load_dotenv()
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).parent))

from src.db.schema import get_connection, init_db
from src.data import finnhub_client
from src.agents.analyst_agent import _build_ticker_context, _build_prompt, _call_llm


# ── Sector watchlist ──────────────────────────────────────────────────────────

SECTOR_WATCHLIST: dict[str, list[str]] = {
    "minerals":    ["MP", "VALE", "FCX", "ALB", "LTHM", "NEM"],
    "ai":          ["PLTR", "AI", "SOUN", "BBAI"],
    "data_center": ["EQIX", "DLR", "VRT", "SMCI", "IREN"],
    "quantum":     ["IONQ", "RGTI", "QUBT", "QBTS"],
    "robotics":    ["ISRG", "PATH", "TER", "FANUY"],
}

WATCHLIST_SECTOR_MAP: dict[str, str] = {
    t: sector
    for sector, tickers in SECTOR_WATCHLIST.items()
    for t in tickers
}

ALL_WATCHLIST_TICKERS: list[str] = [
    t for tickers in SECTOR_WATCHLIST.values() for t in tickers
]


# ── Schema ────────────────────────────────────────────────────────────────────

def _init_backtest_schema() -> None:
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS backtest_predictions (
                id                     INTEGER PRIMARY KEY AUTOINCREMENT,
                as_of_date             TEXT NOT NULL,
                ticker                 TEXT NOT NULL,
                sector                 TEXT,
                is_holding             INTEGER NOT NULL DEFAULT 0,
                action                 TEXT NOT NULL,
                conviction             TEXT NOT NULL,
                bull_case              TEXT,
                bear_case              TEXT,
                synthesis              TEXT,
                predicted_horizon_days INTEGER NOT NULL,
                entry_price            REAL NOT NULL,
                exit_price             REAL,
                actual_return_pct      REAL,
                spy_return_pct         REAL,
                alpha_pct              REAL,
                direction_correct      INTEGER,
                created_at             TEXT NOT NULL
            )
        """)


# ── Date generation ───────────────────────────────────────────────────────────

def _get_backtest_dates(daily: bool = False, days_back: int = 30) -> list[date]:
    """Weekly (Monday) or daily trading dates over the past days_back days."""
    end = date.today() - timedelta(days=1)
    start = end - timedelta(days=days_back)
    result: list[date] = []
    cur = start
    while cur <= end:
        if cur.weekday() < 5:
            if daily or cur.weekday() == 0:
                result.append(cur)
        cur += timedelta(days=1)
    if end.weekday() < 5 and end not in result:
        result.append(end)
    return sorted(set(result))


# ── Price data cache ──────────────────────────────────────────────────────────

_PRICE_CACHE: dict[str, pd.Series] = {}


def _load_all_prices(tickers: list[str]) -> None:
    """Bulk yfinance download for all tickers. Populates _PRICE_CACHE."""
    yf_map: dict[str, str] = {}
    for t in tickers:
        yf_t = {"BTC": "BTC-USD", "ETH": "ETH-USD", "SOL": "SOL-USD"}.get(t, t)
        if t not in _PRICE_CACHE:
            yf_map[yf_t] = t

    if not yf_map:
        return

    end = date.today()
    start = end - timedelta(days=400)
    yf_list = list(yf_map)

    preview = ", ".join(yf_list[:6]) + ("..." if len(yf_list) > 6 else "")
    print(f"  Downloading {len(yf_list)} tickers: {preview}")

    raw = yf.download(
        yf_list, start=start.isoformat(), end=end.isoformat(),
        auto_adjust=True, progress=False,
    )
    if raw.empty:
        return

    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"]
    else:
        # Single-ticker fallback
        col = "Close" if "Close" in raw.columns else raw.columns[0]
        close = raw[[col]].rename(columns={col: yf_list[0]})

    for yf_t, orig_t in yf_map.items():
        if yf_t in close.columns:
            _PRICE_CACHE[orig_t] = close[yf_t].dropna()


def _price_as_of(ticker: str, as_of: date) -> float | None:
    """Latest closing price on or before as_of."""
    if ticker not in _PRICE_CACHE:
        return None
    s = _PRICE_CACHE[ticker]
    filtered = s[s.index <= pd.Timestamp(as_of)]
    return round(float(filtered.iloc[-1]), 2) if not filtered.empty else None


def _price_after(ticker: str, from_date: date, horizon_days: int) -> float | None:
    """Price at or after from_date + horizon_days. Falls back to latest if horizon not yet reached."""
    if ticker not in _PRICE_CACHE:
        return None
    s = _PRICE_CACHE[ticker]
    target = from_date + timedelta(days=horizon_days)
    filtered = s[s.index >= pd.Timestamp(target)]
    if not filtered.empty:
        return round(float(filtered.iloc[0]), 2)
    return round(float(s.iloc[-1]), 2) if not s.empty else None


def _momentum(ticker: str, as_of: date) -> dict[str, Any]:
    if ticker not in _PRICE_CACHE:
        return {}
    s = _PRICE_CACHE[ticker]
    hist = s[s.index <= pd.Timestamp(as_of)]
    if len(hist) < 5:
        return {}
    cur = float(hist.iloc[-1])

    def pct(n: int) -> float | None:
        i = min(n, len(hist) - 1)
        if i <= 0:
            return None
        p = float(hist.iloc[-i])
        return round((cur - p) / p * 100, 2) if p else None

    def skip_mom(n: int, sk: int = 21) -> float | None:
        if len(hist) < n:
            return None
        past = float(hist.iloc[-n])
        recent = float(hist.iloc[-sk]) if len(hist) >= sk else cur
        return round((recent - past) / past * 100, 2) if past else None

    return {
        "momentum_1m_pct":       pct(21),
        "momentum_3m_pct":       pct(63),
        "momentum_12m_pct":      pct(252),
        "momentum_12m_minus_1m": skip_mom(252, 21),
    }


def _market_as_of(as_of: date) -> dict[str, Any]:
    spy_price = _price_as_of("SPY", as_of)
    spy_week = spy_month = None
    if "SPY" in _PRICE_CACHE and spy_price:
        h = _PRICE_CACHE["SPY"]
        h = h[h.index <= pd.Timestamp(as_of)]
        if len(h) >= 5:
            spy_week = round((spy_price - float(h.iloc[-5])) / float(h.iloc[-5]) * 100, 2)
        if len(h) >= 21:
            spy_month = round((spy_price - float(h.iloc[-21])) / float(h.iloc[-21]) * 100, 2)
    return {
        "spy": {"price": spy_price, "week_pct": spy_week, "month_pct": spy_month},
        "vix": {"price": _price_as_of("^VIX", as_of)},
        "sectors": {},
    }


# ── News cache ────────────────────────────────────────────────────────────────

_NEWS_CACHE: dict[str, list[dict]] = {}


def _load_news(tickers: list[str], from_date: str, to_date: str) -> None:
    for t in tickers:
        if t in _NEWS_CACHE:
            continue
        try:
            raw = finnhub_client._client().company_news(t, _from=from_date, to=to_date)
            _NEWS_CACHE[t] = [
                {
                    "headline": x.get("headline", ""),
                    "source":   x.get("source", ""),
                    "datetime": x.get("datetime", 0),
                }
                for x in (raw or [])
            ]
        except Exception:
            _NEWS_CACHE[t] = []
        time.sleep(0.3)


def _news_as_of(ticker: str, as_of: date) -> list[dict]:
    cutoff = int(datetime(as_of.year, as_of.month, as_of.day, 23, 59, 59).timestamp())
    return [n for n in _NEWS_CACHE.get(ticker, []) if n.get("datetime", 0) <= cutoff][:10]


# ── Fundamentals / analyst caches ─────────────────────────────────────────────

_FUND: dict[str, dict] = {}
_ANALYST: dict[str, dict] = {}
_EPS: dict[str, list] = {}


def _load_fundamentals(tickers: list[str]) -> None:
    for t in tickers:
        if t not in _FUND:
            try:
                _FUND[t] = finnhub_client.get_basic_financials(t)
            except Exception:
                _FUND[t] = {}
            time.sleep(0.3)
        if t not in _ANALYST:
            try:
                _ANALYST[t] = finnhub_client.get_analyst_consensus(t)
            except Exception:
                _ANALYST[t] = {}
            time.sleep(0.3)
        if t not in _EPS:
            try:
                _EPS[t] = finnhub_client.get_eps_surprises(t)
            except Exception:
                _EPS[t] = []
            time.sleep(0.3)


# ── Earnings calendar ─────────────────────────────────────────────────────────

_EARNINGS: list[dict] = []


def _load_earnings(tickers: list[str], from_date: str, to_date: str) -> None:
    global _EARNINGS
    if _EARNINGS:
        return
    try:
        raw = finnhub_client._client().earnings_calendar(
            _from=from_date, to=to_date, symbol="", international=False
        )
        ticker_set = {t.upper() for t in tickers}
        _EARNINGS = [
            {
                "ticker":       e["symbol"].upper(),
                "date":         e.get("date", ""),
                "eps_estimate": e.get("epsEstimate"),
            }
            for e in raw.get("earningsCalendar", [])
            if e.get("symbol", "").upper() in ticker_set
        ]
    except Exception:
        _EARNINGS = []


def _upcoming_earnings(as_of: date) -> list[dict]:
    window = as_of + timedelta(days=30)
    return [
        e for e in _EARNINGS
        if e["date"] and as_of < date.fromisoformat(e["date"]) <= window
    ]


# ── Historical research package ───────────────────────────────────────────────

def _build_package(
    tickers: list[str],
    as_of: date,
    holding_info: dict[str, dict],
) -> dict[str, Any]:
    holdings = []
    ticker_data = {}

    for t in tickers:
        price = _price_as_of(t, as_of)
        if not price:
            continue

        info = holding_info.get(t, {})
        shares = float(info.get("shares", 0))
        avg_cost = float(info.get("avg_cost") or price)
        mkt_val = shares * price
        pnl = (price - avg_cost) * shares
        pnl_pct = (price - avg_cost) / avg_cost * 100 if avg_cost else 0.0
        prev = _price_as_of(t, as_of - timedelta(days=1))
        day_chg = round((price - prev) / prev * 100, 2) if prev else 0.0

        holdings.append({
            "ticker":              t,
            "name":                t,
            "asset_type":          info.get("asset_type", "EQUITY"),
            "shares":              shares,
            "current_price":       price,
            "avg_cost":            avg_cost,
            "market_value":        mkt_val,
            "unrealized_pnl":      pnl,
            "unrealized_pnl_pct":  round(pnl_pct, 2),
            "day_change_pct":      day_chg,
            "portfolio_weight_pct": 0.0,
        })

        ticker_data[t] = {
            "quote":         {"price": price, "change_pct": day_chg},
            "fundamentals":  _FUND.get(t, {}),
            "analyst":       _ANALYST.get(t, {}),
            "news":          _news_as_of(t, as_of),
            "eps_surprises": _EPS.get(t, []),
            "momentum":      _momentum(t, as_of),
            "short_interest": {},
            "iv_skew":       {},
        }

    total = sum(h["market_value"] for h in holdings)
    for h in holdings:
        h["portfolio_weight_pct"] = round(h["market_value"] / total * 100, 2) if total else 0.0

    priority = [
        {"ticker": h["ticker"], "urgency_rank": i + 1, "urgency_flags": []}
        for i, h in enumerate(sorted(holdings, key=lambda x: -x["market_value"]))
    ]

    return {
        "portfolio":         {"holdings": holdings, "total_value": total or 1.0, "buying_power": 0.0},
        "ticker_data":       ticker_data,
        "upcoming_earnings": _upcoming_earnings(as_of),
        "market":            _market_as_of(as_of),
        "macro":             {},
        "priority":          priority,
    }


# ── Predictor agent ───────────────────────────────────────────────────────────

def _predict(
    ticker: str,
    as_of: date,
    package: dict[str, Any],
    is_holding: bool,
    sector: str | None,
) -> dict[str, Any] | None:
    holdings_map = {h["ticker"]: h for h in package["portfolio"]["holdings"]}
    holding = holdings_map.get(ticker, {})
    td = package["ticker_data"].get(ticker, {})

    if not holding or not holding.get("current_price"):
        return None

    try:
        context = _build_ticker_context(
            ticker=ticker,
            holding=holding,
            td=td,
            upcoming_earnings=package.get("upcoming_earnings", []),
            market=package.get("market", {}),
            macro=package.get("macro", {}),
            urgency_flags=[],
        )
        rec = _call_llm(_build_prompt(context, package["portfolio"]["total_value"], []))

        if rec.get("action") not in {"buy", "trim", "hold", "watch"}:
            rec["action"] = "hold"
        if rec.get("conviction") not in {"high", "medium", "low"}:
            rec["conviction"] = "medium"

        return {
            "as_of_date":             as_of.isoformat(),
            "ticker":                 ticker,
            "sector":                 sector,
            "is_holding":             is_holding,
            "action":                 rec["action"],
            "conviction":             rec["conviction"],
            "bull_case":              rec.get("bull_case", ""),
            "bear_case":              rec.get("bear_case", ""),
            "synthesis":              rec.get("synthesis", ""),
            "predicted_horizon_days": int(rec.get("predicted_horizon_days", 14)),
            "entry_price":            holding["current_price"],
        }
    except Exception as e:
        print(f"FAILED ({e})")
        return None


def _save_prediction(p: dict[str, Any]) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        conn.execute(
            """INSERT INTO backtest_predictions
               (as_of_date, ticker, sector, is_holding, action, conviction,
                bull_case, bear_case, synthesis, predicted_horizon_days, entry_price, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                p["as_of_date"], p["ticker"], p.get("sector"),
                1 if p["is_holding"] else 0,
                p["action"], p["conviction"],
                p.get("bull_case", ""), p.get("bear_case", ""),
                p.get("synthesis", ""), p["predicted_horizon_days"],
                p["entry_price"], now,
            ),
        )


# ── Checker agent ─────────────────────────────────────────────────────────────

def _run_checker() -> list[dict[str, Any]]:
    with get_connection() as conn:
        preds = [
            dict(r) for r in conn.execute(
                "SELECT * FROM backtest_predictions WHERE exit_price IS NULL"
            ).fetchall()
        ]

    if not preds:
        print("No unchecked predictions.")
        return []

    print(f"Checking {len(preds)} predictions against actual prices...")
    results = []

    for p in preds:
        t = p["ticker"]
        as_of = date.fromisoformat(p["as_of_date"])
        horizon = p["predicted_horizon_days"]
        entry = p["entry_price"]
        action = p["action"]

        exit_p = _price_after(t, as_of, horizon) or _price_as_of(t, date.today())
        if not exit_p:
            continue

        spy_e = _price_as_of("SPY", as_of)
        spy_x = _price_after("SPY", as_of, horizon) or _price_as_of("SPY", date.today())
        spy_ret = round((spy_x - spy_e) / spy_e * 100, 4) if spy_e and spy_x else None
        rec_ret = round((exit_p - entry) / entry * 100, 4) if entry else 0.0
        alpha = round(rec_ret - spy_ret, 4) if spy_ret is not None else None

        correct = (
            exit_p > entry       if action == "buy"  else
            exit_p < entry       if action == "trim" else
            exit_p >= entry * 0.95 if action == "hold" else
            True
        )

        with get_connection() as conn:
            conn.execute(
                "UPDATE backtest_predictions "
                "SET exit_price=?, actual_return_pct=?, spy_return_pct=?, alpha_pct=?, direction_correct=? "
                "WHERE id=?",
                (exit_p, rec_ret, spy_ret, alpha, 1 if correct else 0, p["id"]),
            )

        r = {
            **p,
            "exit_price":        exit_p,
            "actual_return_pct": rec_ret,
            "spy_return_pct":    spy_ret,
            "alpha_pct":         alpha,
            "direction_correct": correct,
        }
        results.append(r)

        a_str = f"{alpha:+.2f}%" if alpha is not None else "N/A"
        mark = "✓" if correct else "✗"
        print(
            f"  {t:<7} ({as_of}) {action:<5} "
            f"${entry:.2f}->${exit_p:.2f} = {rec_ret:+.2f}%  a:{a_str}  {mark}"
        )

    return results


# ── Report ────────────────────────────────────────────────────────────────────

def _r(v: float | None) -> str:
    return f"{v:+.2f}%" if v is not None else "  N/A  "


def _print_report(results: list[dict[str, Any]]) -> None:
    evaluated = [r for r in results if r.get("direction_correct") is not None]
    if not evaluated:
        print("No evaluated predictions to report.")
        return

    print("\n" + "=" * 72)
    print("  BACKTEST REPORT  |  Past 30 Days")
    print("=" * 72)

    # ── Holdings ──────────────────────────────────────────────────────────────
    hold_r = [r for r in evaluated if r.get("is_holding")]
    if hold_r:
        print("\nYOUR HOLDINGS\n")
        by_t: dict[str, list] = {}
        for r in hold_r:
            by_t.setdefault(r["ticker"], []).append(r)

        print(f"  {'TICKER':<8} {'#':>3}  {'HIT':>5}  {'AVG RET':>8}  {'AVG a':>8}  DOMINANT CALL")
        print("  " + "-" * 56)
        for t, recs in sorted(by_t.items()):
            n = len(recs)
            hit = sum(1 for r in recs if r["direction_correct"])
            avg_ret = sum(r["actual_return_pct"] for r in recs) / n
            alphas = [r["alpha_pct"] for r in recs if r.get("alpha_pct") is not None]
            avg_a = sum(alphas) / len(alphas) if alphas else None
            dom = Counter(r["action"] for r in recs).most_common(1)[0][0].upper()
            conv = Counter(r["conviction"] for r in recs).most_common(1)[0][0]
            print(
                f"  {t:<8} {n:>3}  {hit}/{n:<3}  {_r(avg_ret):>8}  {_r(avg_a):>8}  {dom} ({conv})"
            )

    # ── Sector watchlist ──────────────────────────────────────────────────────
    watch_r = [r for r in evaluated if not r.get("is_holding")]
    if watch_r:
        print("\n\nSECTOR WATCHLIST\n")
        by_s: dict[str, list] = {}
        for r in watch_r:
            by_s.setdefault(r.get("sector") or "?", []).append(r)

        sector_perf: list[tuple[str, float]] = []
        print(f"  {'SECTOR':<14}  {'N':>4}  {'AVG RET':>8}  {'HIT':>6}  SIGNAL")
        print("  " + "-" * 48)
        for sec, recs in sorted(by_s.items()):
            n = len(recs)
            hit = sum(1 for r in recs if r["direction_correct"])
            avg_ret = sum(r["actual_return_pct"] for r in recs) / n
            sig = Counter(r["action"] for r in recs).most_common(1)[0][0].upper()
            print(f"  {sec:<14}  {n:>4}  {_r(avg_ret):>8}  {hit}/{n:<4}  {sig}")
            sector_perf.append((sec, avg_ret))

        if sector_perf:
            ranked = sorted(sector_perf, key=lambda x: -x[1])
            print("\nHOT SECTOR RANKING (actual return over backtest window):\n")
            for i, (sec, ret) in enumerate(ranked, 1):
                bar_n = min(30, max(0, int(abs(ret) * 1.5)))
                bar = ("+" if ret >= 0 else "-") * bar_n
                print(f"  {i}. {sec:<14} {ret:+.2f}%  {bar}")

        # Per-ticker breakdown in sector
        print("\nSECTOR TICKER DETAIL:\n")
        print(f"  {'TICKER':<8} {'SECTOR':<14} {'AVG RET':>8}  {'HIT':>5}  SIGNAL")
        print("  " + "-" * 52)
        by_ticker_w: dict[str, list] = {}
        for r in watch_r:
            by_ticker_w.setdefault(r["ticker"], []).append(r)
        for t, recs in sorted(by_ticker_w.items(), key=lambda x: -sum(r["actual_return_pct"] for r in x[1]) / len(x[1])):
            n = len(recs)
            hit = sum(1 for r in recs if r["direction_correct"])
            avg_ret = sum(r["actual_return_pct"] for r in recs) / n
            sig = Counter(r["action"] for r in recs).most_common(1)[0][0].upper()
            sec = recs[0].get("sector") or "?"
            print(f"  {t:<8} {sec:<14} {_r(avg_ret):>8}  {hit}/{n:<3}  {sig}")

    # ── Overall accuracy ──────────────────────────────────────────────────────
    total = len(evaluated)
    correct = sum(1 for r in evaluated if r["direction_correct"])
    print(f"\n\nAGENT ACCURACY: {correct}/{total} ({round(correct / total * 100)}%)\n")

    by_action: dict[str, list] = {}
    for r in evaluated:
        by_action.setdefault(r["action"], []).append(r)

    for action, recs in sorted(by_action.items()):
        n = len(recs)
        hit = sum(1 for r in recs if r["direction_correct"])
        avg_ret = sum(r["actual_return_pct"] for r in recs) / n
        print(f"  {action.upper():<5}  {hit}/{n} correct ({round(hit / n * 100)}%)  avg return {_r(avg_ret)}")

    buys = sorted(
        [r for r in evaluated if r["action"] == "buy"],
        key=lambda r: -(r.get("actual_return_pct") or 0),
    )
    if buys:
        print("\nTOP BUY CALLS:")
        for r in buys[:5]:
            mark = "✓" if r["direction_correct"] else "✗"
            print(
                f"  {r['ticker']:<7} {r['as_of_date']}  {_r(r['actual_return_pct'])}  "
                f"a:{_r(r.get('alpha_pct'))}  {mark}"
            )

    worst = sorted(evaluated, key=lambda r: r.get("actual_return_pct") or 0)
    if worst:
        print("\nWORST CALLS:")
        for r in worst[:5]:
            mark = "✓" if r["direction_correct"] else "✗"
            print(
                f"  {r['ticker']:<7} {r['as_of_date']}  {r['action']:<5}  "
                f"{_r(r['actual_return_pct'])}  a:{_r(r.get('alpha_pct'))}  {mark}"
            )

    print("\n" + "=" * 72)


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Stock agent backtest")
    parser.add_argument("--days",          type=int, default=30, help="Backtest window in days (default: 30)")
    parser.add_argument("--daily",         action="store_true", help="All trading days, not just Mondays")
    parser.add_argument("--check-only",    action="store_true", help="Only run checker, no LLM calls")
    parser.add_argument("--holdings-only", action="store_true", help="Skip sector watchlist")
    parser.add_argument("--clear",         action="store_true", help="Delete all backtest predictions and exit")
    parser.add_argument("--json",          action="store_true", help="Output JSON")
    args = parser.parse_args()

    init_db()
    _init_backtest_schema()

    if args.clear:
        with get_connection() as conn:
            conn.execute("DELETE FROM backtest_predictions")
        print("Cleared all backtest predictions.")
        return

    # ── Portfolio ─────────────────────────────────────────────────────────────
    from src.data.public_com import get_portfolio
    holdings_tickers: list[str] = []
    holding_info: dict[str, dict] = {}
    try:
        print("Fetching portfolio from Public.com...")
        port = get_portfolio()
        for h in port["holdings"]:
            t = h["ticker"]
            holdings_tickers.append(t)
            holding_info[t] = {
                "shares":     h.get("shares", 0),
                "avg_cost":   h.get("avg_cost", 0),
                "asset_type": h.get("asset_type", "EQUITY"),
            }
        print(f"  Holdings ({len(holdings_tickers)}): {', '.join(holdings_tickers)}")
    except Exception as e:
        print(f"  Warning: portfolio fetch failed ({e}). Watchlist only.")

    watchlist_tickers = [] if args.holdings_only else ALL_WATCHLIST_TICKERS
    data_tickers = list(dict.fromkeys(holdings_tickers + watchlist_tickers))
    all_tickers = data_tickers + ["SPY", "^VIX"]

    backtest_dates = _get_backtest_dates(daily=args.daily, days_back=args.days)
    window_start = backtest_dates[0] if backtest_dates else date.today() - timedelta(days=args.days)

    print(f"Window: {window_start} to {date.today() - timedelta(days=1)}")
    print(f"Snapshots ({len(backtest_dates)}): {', '.join(str(d) for d in backtest_dates)}")
    print(f"Tickers: {len(data_tickers)} total ({len(holdings_tickers)} holdings + {len(watchlist_tickers)} watchlist)")

    if not args.check_only:
        # ── Pre-fetch all data ────────────────────────────────────────────────
        print("\n--- DATA PRE-FETCH ---")
        _load_all_prices(all_tickers)
        print("Fetching news (30-day window)...")
        _load_news(data_tickers, window_start.isoformat(), date.today().isoformat())
        print("Fetching fundamentals + analyst data...")
        _load_fundamentals(data_tickers)
        print("Fetching earnings calendar...")
        _load_earnings(
            data_tickers,
            window_start.isoformat(),
            (date.today() + timedelta(days=30)).isoformat(),
        )

        # Load existing predictions to skip duplicates
        with get_connection() as conn:
            existing: set[tuple[str, str]] = {
                (r["ticker"], r["as_of_date"])
                for r in conn.execute(
                    "SELECT ticker, as_of_date FROM backtest_predictions"
                ).fetchall()
            }

        total_new = 0
        print(f"\n--- PREDICTOR AGENT ({len(backtest_dates)} dates × {len(data_tickers)} tickers) ---")

        for snap in backtest_dates:
            print(f"\n[{snap}]")
            watchlist_ho = {
                t: {
                    "shares":     0.0,
                    "avg_cost":   _price_as_of(t, snap) or 0.0,
                    "asset_type": "EQUITY",
                }
                for t in watchlist_tickers
            }
            combined = {**watchlist_ho, **holding_info}
            date_tickers = [t for t in data_tickers if _price_as_of(t, snap) is not None]
            if not date_tickers:
                continue

            pkg = _build_package(date_tickers, snap, combined)

            for t in date_tickers:
                if (t, snap.isoformat()) in existing:
                    continue
                is_h = t in holdings_tickers
                sec = WATCHLIST_SECTOR_MAP.get(t)
                label = "holding" if is_h else (sec or "watchlist")
                print(f"  {t:<7} [{label}] ...", end=" ", flush=True)

                pred = _predict(t, snap, pkg, is_h, sec)
                if pred:
                    _save_prediction(pred)
                    existing.add((t, snap.isoformat()))
                    total_new += 1
                    print(f"{pred['action'].upper()} ({pred['conviction']}) {pred['predicted_horizon_days']}d")
                else:
                    print("skip")

                time.sleep(0.05)

        print(f"\nGenerated {total_new} new predictions.")

    # ── Load prices for checker (needed even in check-only mode) ─────────────
    with get_connection() as conn:
        db_tickers = [
            r[0] for r in conn.execute(
                "SELECT DISTINCT ticker FROM backtest_predictions WHERE exit_price IS NULL"
            ).fetchall()
        ]
    if db_tickers:
        _load_all_prices(list(dict.fromkeys(db_tickers + ["SPY", "^VIX"])))

    # ── Checker agent ─────────────────────────────────────────────────────────
    print("\n--- CHECKER AGENT ---")
    results = _run_checker()

    # If nothing was newly checked, load already-checked results for the report
    if not results:
        with get_connection() as conn:
            results = [
                dict(r) for r in conn.execute(
                    "SELECT * FROM backtest_predictions WHERE exit_price IS NOT NULL"
                ).fetchall()
            ]

    if args.json:
        print(json.dumps(results, indent=2, default=str))
    else:
        _print_report(results)


if __name__ == "__main__":
    main()


def _prepare_predict_item(
    ticker: str,
    as_of: date,
    package: dict[str, Any],
    is_holding: bool,
    sector: str | None,
) -> dict[str, Any] | None:
    """Build the prompt + metadata for one prediction without calling the API.
    Mirror of _predict up to the LLM call; used by the Batch API path."""
    holdings_map = {h["ticker"]: h for h in package["portfolio"]["holdings"]}
    holding = holdings_map.get(ticker, {})
    td = package["ticker_data"].get(ticker, {})
    if not holding or not holding.get("current_price"):
        return None
    context = _build_ticker_context(
        ticker=ticker, holding=holding, td=td,
        upcoming_earnings=package.get("upcoming_earnings", []),
        market=package.get("market", {}), macro=package.get("macro", {}),
        urgency_flags=[],
    )
    return {
        "ticker": ticker,
        "as_of": as_of.isoformat(),
        "prompt": _build_prompt(context, package["portfolio"]["total_value"], []),
        "is_holding": is_holding,
        "sector": sector,
        "entry_price": holding["current_price"],
    }


def _run_prediction_batch(items: list[dict[str, Any]]) -> int:
    """Submit all prediction prompts as one Message Batch (50% of standard
    price, async) and save the parsed results."""
    import json as _json
    import os as _os
    import time as _time

    import anthropic
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    from src.agents.analyst_agent import MODEL as _MODEL, SYSTEM_PROMPT as _SYS

    if not items:
        return 0

    client = anthropic.Anthropic(api_key=_os.getenv("ANTHROPIC_API_KEY"))
    meta: dict[str, dict[str, Any]] = {}
    requests = []
    for it in items:
        cid = f"{it['ticker']}|{it['as_of']}"
        meta[cid] = it
        requests.append(Request(
            custom_id=cid,
            params=MessageCreateParamsNonStreaming(
                model=_MODEL,
                max_tokens=6000,
                system=[{"type": "text", "text": _SYS,
                         "cache_control": {"type": "ephemeral"}}],
                thinking={"type": "adaptive"},
                messages=[{"role": "user", "content": it["prompt"]}],
            ),
        ))

    batch = client.messages.batches.create(requests=requests)
    print(f"  Batch {batch.id}: {len(requests)} prediction(s) submitted at 50% pricing. Polling...")
    while True:
        b = client.messages.batches.retrieve(batch.id)
        if b.processing_status == "ended":
            break
        _time.sleep(30)

    saved = 0
    for result in client.messages.batches.results(batch.id):
        it = meta.get(result.custom_id)
        if it is None or result.result.type != "succeeded":
            continue
        msg = result.result.message
        raw = next((blk.text for blk in msg.content if blk.type == "text"), "").strip()
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        try:
            rec = _json.loads(raw)
        except Exception:
            continue
        if rec.get("action") not in {"buy", "trim", "hold", "watch"}:
            rec["action"] = "hold"
        if rec.get("conviction") not in {"high", "medium", "low"}:
            rec["conviction"] = "medium"
        _save_prediction({
            "as_of_date": it["as_of"],
            "ticker": it["ticker"],
            "sector": it.get("sector"),
            "is_holding": it["is_holding"],
            "action": rec["action"],
            "conviction": rec["conviction"],
            "bull_case": rec.get("bull_case", ""),
            "bear_case": rec.get("bear_case", ""),
            "synthesis": rec.get("synthesis", ""),
            "predicted_horizon_days": int(rec.get("predicted_horizon_days", 14)),
            "entry_price": it["entry_price"],
        })
        saved += 1
    print(f"  Batch complete: {saved}/{len(requests)} predictions saved.")
    return saved
