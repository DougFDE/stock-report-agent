"""
Tool-runner analyst (v2) — same task and prompt as the baseline analyst, but
runs an agentic tool loop: before committing to a call it can pull price
history, check the system's own track record on the ticker, and get a live
quote. Runs in shadow mode alongside the baseline; both variants' calls are
logged to ab_predictions and scored forward by ab_score.py.
"""

import json
import os
from datetime import datetime, timezone
from typing import Any

import anthropic
from anthropic import beta_tool
import yfinance as yf

from src.db.schema import get_connection
from src.agents.analyst_agent import MODEL, SYSTEM_PROMPT


def _yf_symbol(ticker: str) -> str:
    return {"BTC": "BTC-USD", "ETH": "ETH-USD", "SOL": "SOL-USD"}.get(ticker, ticker)


@beta_tool
def get_price_history(ticker: str, days: int = 90) -> str:
    """Get recent daily closing prices for a stock, sampled weekly, plus the
    period high/low. Call this to check trend shape, drawdowns, or support
    levels before deciding.

    Args:
        ticker: Stock symbol, e.g. AMD.
        days: Calendar days of history to fetch (30-365).
    """
    days = max(30, min(int(days), 365))
    hist = yf.Ticker(_yf_symbol(ticker)).history(period=f"{days}d")
    if hist.empty:
        return f"No price data available for {ticker}."
    closes = hist["Close"]
    weekly = closes.resample("W").last().dropna()
    pts = ", ".join(f"{d.date()}: {p:.2f}" for d, p in weekly.items())
    return (f"{ticker} weekly closes over last {days}d: {pts}. "
            f"Period high {closes.max():.2f}, low {closes.min():.2f}, "
            f"latest {closes.iloc[-1]:.2f}.")


@beta_tool
def get_track_record(ticker: str) -> str:
    """Get this system's own past closed recommendations for a ticker and the
    realized alpha vs SPY of each. Call this before repeating a call you may
    have gotten wrong before, or to check whether a setup has worked here.

    Args:
        ticker: Stock symbol, e.g. AMD.
    """
    with get_connection() as conn:
        rows = conn.execute(
            """SELECT r.action, r.conviction, r.regime, r.issued_at,
                      e.alpha_pct, e.rec_return_pct
               FROM eval_results e JOIN recommendations r ON r.id = e.recommendation_id
               WHERE r.ticker = ? ORDER BY r.issued_at DESC LIMIT 8""",
            (ticker.upper(),),
        ).fetchall()
    if not rows:
        return f"No closed calls on {ticker} yet."
    lines = [
        f"{r['issued_at'][:10]}: {r['action'].upper()} ({r['conviction']}, {r['regime']} regime) "
        f"-> alpha {r['alpha_pct']:+.1f}%" if r["alpha_pct"] is not None else
        f"{r['issued_at'][:10]}: {r['action'].upper()} -> no benchmark"
        for r in rows
    ]
    return f"Past closed calls on {ticker}:\n" + "\n".join(lines)


@beta_tool
def get_quote(ticker: str) -> str:
    """Get the latest price and 52-week range for a ticker.

    Args:
        ticker: Stock symbol, e.g. AMD.
    """
    t = yf.Ticker(_yf_symbol(ticker))
    hist = t.history(period="1y")
    if hist.empty:
        return f"No data for {ticker}."
    closes = hist["Close"]
    return (f"{ticker}: latest {closes.iloc[-1]:.2f}, "
            f"52w high {closes.max():.2f}, 52w low {closes.min():.2f}.")


def analyze(prompt: str) -> dict[str, Any]:
    """Run the tool loop on the same prompt the baseline analyst received."""
    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
    runner = client.beta.messages.tool_runner(
        model=MODEL,
        max_tokens=6000,
        system=[{
            "type": "text",
            "text": SYSTEM_PROMPT,
            "cache_control": {"type": "ephemeral"},
        }],
        thinking={"type": "adaptive"},
        tools=[get_price_history, get_track_record, get_quote],
        messages=[{
            "role": "user",
            "content": prompt + (
                "\n\nBefore deciding, you MAY call tools to verify trend shape, "
                "check this system's own track record on the ticker, or confirm "
                "the current price. Use at most 4 tool calls. Then output ONLY "
                "the JSON object."
            ),
        }],
    )
    final = runner.until_done()
    raw = next((b.text for b in final.content if b.type == "text"), "").strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    return json.loads(raw)


# -- A/B prediction log --------------------------------------------------------

def _init_ab() -> None:
    with get_connection() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS ab_predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                variant TEXT NOT NULL,             -- baseline | tool_runner
                ticker TEXT NOT NULL,
                action TEXT NOT NULL,
                conviction TEXT,
                predicted_horizon_days INTEGER NOT NULL,
                entry_price REAL NOT NULL,
                regime TEXT,
                synthesis TEXT,
                issued_at TEXT NOT NULL,
                exit_price REAL,
                alpha_pct REAL,
                direction_correct INTEGER,
                scored_at TEXT
            );
        """)


def record(variant: str, ticker: str, rec: dict, entry_price: float, regime: str) -> None:
    _init_ab()
    with get_connection() as conn:
        conn.execute(
            """INSERT INTO ab_predictions
               (variant, ticker, action, conviction, predicted_horizon_days,
                entry_price, regime, synthesis, issued_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                variant, ticker, rec.get("action", "hold"), rec.get("conviction"),
                int(rec.get("predicted_horizon_days", 14)), entry_price, regime,
                (rec.get("synthesis") or "")[:500],
                datetime.now(timezone.utc).isoformat(),
            ),
        )
