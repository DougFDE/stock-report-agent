"""
Score due A/B predictions (baseline vs tool_runner analyst) against SPY and
print the running comparison. Run any time:  py ab_score.py
"""

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yfinance as yf

sys.path.insert(0, str(Path(__file__).parent))
from src.db.schema import get_connection  # noqa: E402
from src.agents.analyst_v2 import _init_ab  # noqa: E402


def _yf_symbol(t: str) -> str:
    return {"BTC": "BTC-USD", "ETH": "ETH-USD", "SOL": "SOL-USD"}.get(t, t)


def _window_return(symbol: str, start: str, end: str) -> float | None:
    df = yf.download(symbol, start=start, end=end, auto_adjust=True, progress=False)
    closes = df["Close"].dropna()
    if len(closes) < 2:
        return None
    return float((closes.iloc[-1].item() if hasattr(closes.iloc[-1], "item") else closes.iloc[-1])
                 / (closes.iloc[0].item() if hasattr(closes.iloc[0], "item") else closes.iloc[0]) - 1) * 100


def score_due() -> int:
    _init_ab()
    now = datetime.now(timezone.utc)
    with get_connection() as conn:
        rows = [dict(r) for r in conn.execute(
            "SELECT * FROM ab_predictions WHERE scored_at IS NULL").fetchall()]

    scored = 0
    for p in rows:
        issued = datetime.fromisoformat(p["issued_at"])
        if now < issued + timedelta(days=p["predicted_horizon_days"]):
            continue
        start = issued.date().isoformat()
        end = now.date().isoformat()
        stock_ret = _window_return(_yf_symbol(p["ticker"]), start, end)
        spy_ret = _window_return("SPY", start, end)
        if stock_ret is None or spy_ret is None:
            continue
        alpha = round(stock_ret - spy_ret, 3)
        action = p["action"]
        if action == "buy":
            correct = alpha > 0
        elif action == "trim":
            correct = alpha < 0
        elif action == "hold":
            correct = alpha >= -5.0
        else:
            correct = alpha < 5.0
        with get_connection() as conn:
            conn.execute(
                "UPDATE ab_predictions SET exit_price=?, alpha_pct=?, "
                "direction_correct=?, scored_at=? WHERE id=?",
                (round(p["entry_price"] * (1 + stock_ret / 100), 4), alpha,
                 1 if correct else 0, now.isoformat(), p["id"]),
            )
        scored += 1
    return scored


def report() -> None:
    with get_connection() as conn:
        rows = [dict(r) for r in conn.execute(
            "SELECT variant, COUNT(*) n, AVG(alpha_pct) avg_alpha, "
            "AVG(direction_correct)*100 acc "
            "FROM ab_predictions WHERE scored_at IS NOT NULL GROUP BY variant").fetchall()]
        pending = conn.execute(
            "SELECT COUNT(*) FROM ab_predictions WHERE scored_at IS NULL").fetchone()[0]
        # Paired disagreements: same ticker+day, different action
        dis = conn.execute(
            """SELECT COUNT(*) FROM ab_predictions a
               JOIN ab_predictions b
                 ON a.ticker=b.ticker AND substr(a.issued_at,1,10)=substr(b.issued_at,1,10)
                AND a.variant='baseline' AND b.variant='tool_runner'
                AND a.action != b.action""").fetchone()[0]

    print(f"A/B status: {pending} predictions awaiting horizon; "
          f"{dis} paired disagreement(s) so far.")
    if not rows:
        print("Nothing scored yet.")
        return
    print(f"{'variant':14} {'n':>4} {'avg alpha':>10} {'accuracy':>9}")
    for r in rows:
        print(f"{r['variant']:14} {r['n']:>4} {r['avg_alpha']:>9.2f}% {r['acc']:>8.0f}%")
    print("\nJudge only on paired samples at n >= 30; before that this is noise.")


if __name__ == "__main__":
    n = score_due()
    print(f"Scored {n} newly-due prediction(s).\n")
    report()
