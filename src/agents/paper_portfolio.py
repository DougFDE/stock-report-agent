"""
PaperPortfolio — applies the system's own recommendations to a virtual book
with explicit position-sizing rules, and tracks a daily equity curve vs SPY.

This is the number that answers "is the system profitable": call-level alpha
ignores sizing; a portfolio with sizing rules does not.

Sizing rules (encoding what the eval history has shown so far):
  - buy  -> open at 5% of NAV (add 2.5% if already held), max 15% weight
  - bull-regime buys are halved (bull-regime calls have negative avg alpha)
  - conviction is ignored for sizing (high-conviction calls have the worst
    realized alpha to date)
  - trim -> sell 33% of the held position
  - options tickers are never traded (execution latency lesson)
"""

import json
from datetime import date, datetime, timezone
from typing import Any

import yfinance as yf

from src.db.schema import get_connection

STARTING_CASH = 100_000.0
TARGET_WEIGHT = 0.05
ADD_WEIGHT = 0.025
MAX_WEIGHT = 0.15
BULL_FACTOR = 0.5
TRIM_FRACTION = 0.33


def _init_tables() -> None:
    with get_connection() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS paper_trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                recommendation_id INTEGER UNIQUE,
                ticker TEXT NOT NULL,
                side TEXT NOT NULL,
                shares REAL NOT NULL,
                price REAL NOT NULL,
                reason TEXT,
                traded_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS paper_positions (
                ticker TEXT PRIMARY KEY,
                shares REAL NOT NULL,
                avg_cost REAL NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS paper_nav (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT UNIQUE NOT NULL,
                nav REAL NOT NULL,
                cash REAL NOT NULL,
                spy_price REAL NOT NULL,
                created_at TEXT NOT NULL
            );
        """)


def _yf_symbol(ticker: str) -> str:
    return {"BTC": "BTC-USD", "ETH": "ETH-USD", "SOL": "SOL-USD"}.get(ticker, ticker)


def _tradeable(ticker: str) -> bool:
    # Excludes option symbols (long tickers with embedded digits)
    return len(ticker) <= 8 and not any(c.isdigit() for c in ticker)


def _cash(conn) -> float:
    row = conn.execute(
        "SELECT COALESCE(SUM(CASE WHEN side='sell' THEN shares*price "
        "ELSE -shares*price END), 0) FROM paper_trades"
    ).fetchone()
    return STARTING_CASH + row[0]


def _positions(conn) -> dict[str, dict[str, float]]:
    return {
        r["ticker"]: {"shares": r["shares"], "avg_cost": r["avg_cost"]}
        for r in conn.execute("SELECT * FROM paper_positions WHERE shares > 1e-9")
    }


def _latest_nav(conn) -> float:
    row = conn.execute(
        "SELECT nav FROM paper_nav ORDER BY date DESC LIMIT 1"
    ).fetchone()
    return row[0] if row else STARTING_CASH


def apply_new_recommendations() -> int:
    """Apply open buy/trim recs that the paper book hasn't traded yet.
    Idempotent via the UNIQUE recommendation_id on paper_trades."""
    _init_tables()
    now = datetime.now(timezone.utc).isoformat()
    traded = 0

    with get_connection() as conn:
        recs = conn.execute(
            """SELECT id, ticker, action, regime, entry_price
               FROM recommendations
               WHERE closed_at IS NULL AND action IN ('buy', 'trim')
                 AND entry_price > 0
                 AND id NOT IN (SELECT recommendation_id FROM paper_trades
                                WHERE recommendation_id IS NOT NULL)
               ORDER BY issued_at"""
        ).fetchall()

        for rec in recs:
            ticker = rec["ticker"]
            if not _tradeable(ticker):
                continue
            price = rec["entry_price"]
            positions = _positions(conn)
            cash = _cash(conn)
            nav = _latest_nav(conn)

            if rec["action"] == "buy":
                held = ticker in positions
                weight = ADD_WEIGHT if held else TARGET_WEIGHT
                if rec["regime"] == "bull":
                    weight *= BULL_FACTOR
                current_value = positions[ticker]["shares"] * price if held else 0.0
                if current_value / nav >= MAX_WEIGHT:
                    continue
                dollars = min(weight * nav, cash)
                if dollars < 100:
                    continue
                shares = dollars / price
                if held:
                    p = positions[ticker]
                    new_shares = p["shares"] + shares
                    new_cost = (p["shares"] * p["avg_cost"] + dollars) / new_shares
                    conn.execute(
                        "UPDATE paper_positions SET shares=?, avg_cost=?, updated_at=? WHERE ticker=?",
                        (new_shares, new_cost, now, ticker),
                    )
                else:
                    conn.execute(
                        "INSERT INTO paper_positions (ticker, shares, avg_cost, updated_at) VALUES (?, ?, ?, ?)",
                        (ticker, shares, price, now),
                    )
                conn.execute(
                    "INSERT INTO paper_trades (recommendation_id, ticker, side, shares, price, reason, traded_at) "
                    "VALUES (?, ?, 'buy', ?, ?, ?, ?)",
                    (rec["id"], ticker, shares, price, f"buy rec ({rec['regime']} regime)", now),
                )
                traded += 1

            elif rec["action"] == "trim" and ticker in positions:
                shares = positions[ticker]["shares"] * TRIM_FRACTION
                conn.execute(
                    "UPDATE paper_positions SET shares = shares - ?, updated_at=? WHERE ticker=?",
                    (shares, now, ticker),
                )
                conn.execute(
                    "DELETE FROM paper_positions WHERE ticker=? AND shares <= 1e-9", (ticker,)
                )
                conn.execute(
                    "INSERT INTO paper_trades (recommendation_id, ticker, side, shares, price, reason, traded_at) "
                    "VALUES (?, ?, 'sell', ?, ?, 'trim rec', ?)",
                    (rec["id"], ticker, shares, price, now),
                )
                traded += 1

    if traded:
        print(f"  Paper portfolio: executed {traded} trade(s).")
    return traded


def mark_to_market() -> None:
    """Fetch closes for held names + SPY and record today's NAV."""
    _init_tables()
    now = datetime.now(timezone.utc).isoformat()
    today = date.today().isoformat()

    with get_connection() as conn:
        positions = _positions(conn)
        cash = _cash(conn)

    symbols = [_yf_symbol(t) for t in positions] + ["SPY"]
    prices: dict[str, float] = {}
    try:
        raw = yf.download(symbols, period="5d", auto_adjust=True, progress=False)
        closes = raw["Close"] if hasattr(raw.columns, "levels") else raw[["Close"]]
        for sym in symbols:
            col = closes[sym].dropna() if sym in closes.columns else None
            if col is not None and not col.empty:
                prices[sym] = float(col.iloc[-1])
    except Exception as e:
        print(f"  Paper portfolio: price fetch failed ({e}); skipping NAV mark.")
        return

    if "SPY" not in prices:
        print("  Paper portfolio: no SPY price; skipping NAV mark.")
        return

    nav = cash
    for ticker, p in positions.items():
        px = prices.get(_yf_symbol(ticker), p["avg_cost"])  # stale fallback
        nav += p["shares"] * px

    with get_connection() as conn:
        conn.execute(
            "INSERT INTO paper_nav (date, nav, cash, spy_price, created_at) "
            "VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(date) DO UPDATE SET nav=excluded.nav, cash=excluded.cash, "
            "spy_price=excluded.spy_price",
            (today, round(nav, 2), round(cash, 2), round(prices["SPY"], 2), now),
        )
    print(f"  Paper portfolio: NAV ${nav:,.0f} (cash ${cash:,.0f}, {len(positions)} positions).")


def get_summary() -> dict[str, Any] | None:
    """Latest NAV vs inception, benchmarked against SPY. None until seeded."""
    _init_tables()
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM paper_nav ORDER BY date").fetchall()
        n_pos = conn.execute(
            "SELECT COUNT(*) FROM paper_positions WHERE shares > 1e-9"
        ).fetchone()[0]
    if not rows:
        return None
    first, last = rows[0], rows[-1]
    total_return = (last["nav"] / STARTING_CASH - 1) * 100
    spy_return = (last["spy_price"] / first["spy_price"] - 1) * 100
    return {
        "nav": last["nav"],
        "cash": last["cash"],
        "positions": n_pos,
        "total_return_pct": round(total_return, 2),
        "spy_return_pct": round(spy_return, 2),
        "excess_pct": round(total_return - spy_return, 2),
        "since": first["date"],
        "as_of": last["date"],
    }
