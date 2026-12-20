"""
EvalAgent — the self-improvement loop.

Runs at market close (4:30pm ET daily). For every open recommendation whose
predicted horizon has been reached, it:
  1. Fetches the current price
  2. Calculates return vs SPY over the same period (alpha generated)
  3. Scores the call on direction, conviction calibration, and timing
  4. Writes an LLM-generated post-mortem to eval_results
  5. Writes a rolling "lessons learned" summary to eval_lessons
     — this is injected into AnalystAgent context on the next run

Manual close: call close_recommendation(rec_id, reason="manual") from CLI.
"""

import json
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any

import anthropic
import yfinance as yf

from src.db.schema import get_connection, init_db


MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")

# Post-mortems and belief synthesis steer every future analyst call, so they
# run on the strongest available model. A handful of calls per week.
DEEP_MODEL = os.getenv("ANTHROPIC_DEEP_MODEL", "claude-opus-4-8")


# ── Price fetching ────────────────────────────────────────────────────────────

def _get_current_price(ticker: str) -> float | None:
    """Fetch latest close price via yfinance."""
    try:
        # Handle crypto tickers
        yf_ticker = ticker
        if ticker == "BTC":
            yf_ticker = "BTC-USD"
        elif ticker == "ETH":
            yf_ticker = "ETH-USD"

        t = yf.Ticker(yf_ticker)
        hist = t.history(period="2d")
        if hist.empty:
            return None
        return float(hist["Close"].iloc[-1])
    except Exception:
        return None


def _get_spy_return(start_date: str, end_date: str) -> float | None:
    """SPY return between two ISO dates. Returns percentage or None."""
    try:
        df = yf.download("SPY", start=start_date, end=end_date,
                         auto_adjust=True, progress=False)
        if isinstance(df.columns, __import__("pandas").MultiIndex):
            df.columns = df.columns.get_level_values(0)
        closes = df["Close"].dropna()
        if len(closes) < 2:
            return None
        return round((float(closes.iloc[-1]) - float(closes.iloc[0])) / float(closes.iloc[0]) * 100, 4)
    except Exception:
        return None


# ── Intra-horizon price stats ─────────────────────────────────────────────────

def _get_intra_horizon_stats(ticker: str, start_date: str, end_date: str) -> dict[str, Any]:
    """
    Download daily closes for ticker + SPY over the recommendation horizon.
    Returns: max_alpha, min_alpha (peak/trough alpha vs SPY day-by-day),
             days_positive_alpha, vix_at_close, spy_day_pct.
    All values are None on failure.
    """
    import pandas as pd

    yf_ticker = ticker
    if ticker == "BTC":
        yf_ticker = "BTC-USD"
    elif ticker == "ETH":
        yf_ticker = "ETH-USD"

    result: dict[str, Any] = {
        "max_alpha_during": None,
        "min_alpha_during": None,
        "days_positive_alpha": None,
        "vix_at_close": None,
        "spy_day_pct": None,
    }

    try:
        raw = yf.download(
            [yf_ticker, "SPY", "^VIX"],
            start=start_date, end=end_date,
            auto_adjust=True, progress=False,
        )
        if raw.empty:
            return result

        if isinstance(raw.columns, pd.MultiIndex):
            df = raw["Close"]
        else:
            df = raw

        # VIX at close (last row)
        if "^VIX" in df.columns:
            vix_series = df["^VIX"].dropna()
            if not vix_series.empty:
                result["vix_at_close"] = round(float(vix_series.iloc[-1]), 2)

        # SPY return on close day
        if "SPY" in df.columns:
            spy = df["SPY"].dropna()
            if len(spy) >= 2:
                result["spy_day_pct"] = round(
                    (float(spy.iloc[-1]) - float(spy.iloc[-2])) / float(spy.iloc[-2]) * 100, 3
                )

        # Daily alpha series
        if yf_ticker in df.columns and "SPY" in df.columns:
            stock = df[yf_ticker].dropna()
            spy = df["SPY"].dropna()
            # Align on common dates
            aligned = pd.DataFrame({"stock": stock, "spy": spy}).dropna()
            if len(aligned) >= 2:
                stock_ret = aligned["stock"].pct_change().dropna() * 100
                spy_ret   = aligned["spy"].pct_change().dropna() * 100
                # Cumulative alpha: stock cumulative return - SPY cumulative return
                stock_cum = (1 + stock_ret / 100).cumprod() - 1
                spy_cum   = (1 + spy_ret / 100).cumprod() - 1
                alpha_series = (stock_cum - spy_cum) * 100
                result["max_alpha_during"]     = round(float(alpha_series.max()), 3)
                result["min_alpha_during"]      = round(float(alpha_series.min()), 3)
                result["days_positive_alpha"]   = int((stock_ret > spy_ret).sum())
    except Exception:
        pass

    return result


# ── Scoring ───────────────────────────────────────────────────────────────────

def _score_recommendation(
    action: str,
    conviction: str,
    entry_price: float,
    exit_price: float,
    spy_return: float | None,
) -> dict[str, Any]:
    """
    Score a closed recommendation.

    direction_correct:
      buy  → correct if exit_price > entry_price
      trim → correct if exit_price < entry_price (price fell, trim was right)
      hold → correct if exit_price >= entry_price * 0.95 (within 5% of entry)
      watch→ neutral (no directional call) → always True

    alpha_pct: rec_return - spy_return (excess return vs benchmark)
    """
    rec_return = round((exit_price - entry_price) / entry_price * 100, 4) if entry_price else 0.0
    alpha = round(rec_return - spy_return, 4) if spy_return is not None else None

    # Alpha-based scoring: a call is "correct" relative to SPY, not to entry
    # price. The old price-based rubric marked a trim wrong whenever price rose,
    # which punished locking in gains ahead of underperformance.
    if alpha is not None:
        if action == "buy":
            direction_correct = alpha > 0
        elif action == "trim":
            direction_correct = alpha < 0        # stock lagged SPY after the trim
        elif action == "hold":
            direction_correct = alpha >= -5.0    # roughly tracked the market
        else:  # watch: right not to buy unless it clearly ran away without us
            direction_correct = alpha < 5.0
    else:
        # Benchmark unavailable — fall back to the price-based rubric
        if action == "buy":
            direction_correct = exit_price > entry_price
        elif action == "trim":
            direction_correct = exit_price < entry_price
        elif action == "hold":
            direction_correct = exit_price >= entry_price * 0.95
        else:
            direction_correct = True

    return {
        "rec_return_pct": rec_return,
        "spy_return_pct": spy_return,
        "alpha_pct": alpha,
        "direction_correct": direction_correct,
    }


# ── LLM post-mortem ───────────────────────────────────────────────────────────

def _generate_postmortem(
    ticker: str,
    action: str,
    conviction: str,
    entry_price: float,
    exit_price: float,
    rec_return_pct: float,
    spy_return_pct: float | None,
    alpha_pct: float | None,
    direction_correct: bool,
    horizon_days_pred: int,
    horizon_days_actual: int,
    bull_case: str,
    bear_case: str,
    synthesis: str,
    expiry_reason: str,
    regime: str = "unknown",
) -> str:
    """
    Ask Claude to write a FinCon-style post-mortem with a semantic belief update.

    Output has three labeled sections:
      POST_MORTEM: honest 3-5 sentence outcome assessment
      LESSON:      one actionable sentence tied to a specific signal type
      BELIEF:      a generalizable prose principle that will transfer to future calls
                   in similar conditions (regime, sector, signal type)
    """
    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

    alpha_str = f"{alpha_pct:+.2f}% vs SPY" if alpha_pct is not None else "SPY data unavailable"
    outcome_str = "OUTPERFORMED SPY" if (alpha_pct or 0) > 0 else "UNDERPERFORMED SPY"

    prompt = f"""You are reviewing a completed stock recommendation to extract lessons for future analysis.
The primary measure of success is alpha generated vs SPY — not just direction.

RECOMMENDATION CLOSED:
  Ticker: {ticker}
  Action: {action}
  Conviction: {conviction}
  Market regime at issue time: {regime}
  Entry price: ${entry_price:.2f}
  Exit price: ${exit_price:.2f}
  Return: {rec_return_pct:+.2f}%
  Alpha vs SPY: {alpha_str} → {outcome_str}
  Predicted horizon: {horizon_days_pred} days
  Actual horizon: {horizon_days_actual} days

ORIGINAL REASONING:
  Bull case: {bull_case}
  Bear case: {bear_case}
  Synthesis: {synthesis}
  Expiry reason: {expiry_reason}

Produce three labeled sections:

POST_MORTEM: <3-5 sentences. State the alpha outcome (not just direction). Identify which part of the original reasoning proved correct or incorrect. Be honest — do not rationalize underperformance as bad luck.>

LESSON: <1-2 sentences. A specific, actionable rule starting with the signal condition. Example: "When a fintech stock shows NIM compression alongside positive revenue growth, prioritize the margin signal over revenue.">

BELIEF: <2-3 sentences. A generalizable principle that transfers beyond this specific ticker — phrased as a pattern across regime, sector, or signal type. This belief should update or reinforce how the analyst reasons about similar situations in the future. Example: "In high-volatility regimes, buy recommendations on momentum stocks with >15% drawdown from highs tend to generate negative alpha even when fundamentals are improving, because macro risk appetite suppresses price recovery timelines.">"""

    resp = client.messages.create(
        model=DEEP_MODEL,
        max_tokens=4000,
        thinking={"type": "adaptive"},
        system="You are a rigorous financial analyst reviewing your own past recommendations. Prioritize alpha vs SPY over directional accuracy. Be specific and honest.",
        messages=[{"role": "user", "content": prompt}],
    )
    return next(b.text for b in resp.content if b.type == "text").strip()


# ── Lessons summary ───────────────────────────────────────────────────────────

def _generate_lessons_summary(all_evals: list[dict[str, Any]]) -> str:
    """
    Synthesize ALL closed eval results into a structured belief system.

    Uses all available history (not just recent 10) grouped by regime so the
    analyst gets regime-aware principles rather than recency-biased ones.
    Injected into AnalystAgent context on the next run.
    """
    if not all_evals:
        return ""

    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

    # Group by regime for regime-aware synthesis
    by_regime: dict[str, list[dict]] = {}
    for e in all_evals:
        r = e.get("regime", "unknown")
        by_regime.setdefault(r, []).append(e)

    regime_blocks = []
    for regime, evals in by_regime.items():
        avg_alpha = sum(e["alpha_pct"] for e in evals if e.get("alpha_pct") is not None)
        count = len(evals)
        beliefs = [e.get("belief", "") for e in evals if e.get("belief")]
        regime_blocks.append(
            f"Regime: {regime} ({count} calls, avg alpha: {avg_alpha/count:+.2f}% if count else 'N/A')\n"
            + "\n".join(f"  - {b[:200]}" for b in beliefs[-5:])  # Last 5 beliefs per regime
        )

    # Also include recent high-magnitude outcomes (best and worst alpha)
    sorted_by_alpha = sorted(
        [e for e in all_evals if e.get("alpha_pct") is not None],
        key=lambda e: e["alpha_pct"]
    )
    notable = sorted_by_alpha[:3] + sorted_by_alpha[-3:]  # 3 worst + 3 best
    notable_lines = []
    for e in notable:
        notable_lines.append(
            f"  {e['ticker']} {e['action'].upper()} ({e['conviction']}, {e.get('regime','?')} regime): "
            f"alpha {e['alpha_pct']:+.2f}%. Belief: {(e.get('belief') or e.get('lesson',''))[:150]}"
        )

    prompt = f"""You are a senior analyst synthesizing the full performance history of an AI stock recommendation system.
Your goal: produce 5-7 numbered belief statements the analyst should carry forward into ALL future recommendations.

These beliefs must be:
- Regime-aware (note when a belief applies only in bull/bear/sideways/high_vol conditions)
- Signal-type specific (momentum, earnings, macro, concentration, sentiment)
- Calibrated to alpha vs SPY, not just directional accuracy
- Honest about where the system has systematically underperformed

Performance history by regime:
{chr(10).join(regime_blocks) if regime_blocks else "No regime data yet."}

Most notable outcomes (best and worst alpha):
{chr(10).join(notable_lines) if notable_lines else "No notable outcomes yet."}

Total closed recommendations: {len(all_evals)}

Output only the numbered belief statements (1-2 sentences each). No headers, no preamble."""

    resp = client.messages.create(
        model=DEEP_MODEL,
        max_tokens=4000,
        thinking={"type": "adaptive"},
        system="You are a rigorous financial analyst distilling durable beliefs from a full performance history. Prioritize alpha vs SPY over directional accuracy.",
        messages=[{"role": "user", "content": prompt}],
    )
    return next(b.text for b in resp.content if b.type == "text").strip()


# ── Database operations ───────────────────────────────────────────────────────

def get_open_recommendations() -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM recommendations WHERE closed_at IS NULL ORDER BY issued_at"
        ).fetchall()
    return [dict(r) for r in rows]


def get_due_recommendations() -> list[dict]:
    """Open recommendations whose predicted horizon has been reached."""
    now = datetime.now(timezone.utc)
    open_recs = get_open_recommendations()
    due = []
    for rec in open_recs:
        issued = datetime.fromisoformat(rec["issued_at"])
        horizon_days = rec["predicted_horizon_days"]
        due_at = issued + timedelta(days=horizon_days)
        if now >= due_at:
            due.append(rec)
    return due


def close_recommendation(rec_id: int, exit_price: float, reason: str = "horizon_reached") -> None:
    now = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        conn.execute(
            "UPDATE recommendations SET closed_at=?, close_reason=?, exit_price=? WHERE id=?",
            (now, reason, exit_price, rec_id),
        )


def _write_eval_result(
    rec: dict,
    scores: dict,
    lesson_text: str,
    belief_text: str,
    horizon_actual: int,
    close_ctx: dict | None = None,
) -> None:
    now = datetime.now(timezone.utc).isoformat()
    regime = rec.get("regime", "unknown")
    ctx = close_ctx or {}
    with get_connection() as conn:
      try:
        conn.execute(
            """INSERT INTO eval_results
               (recommendation_id, ticker, action, entry_price, exit_price,
                rec_return_pct, spy_return_pct, alpha_pct, direction_correct,
                horizon_days_actual, horizon_days_pred, conviction,
                lesson, belief, regime, sector,
                vix_at_close, spy_day_pct,
                max_alpha_during, min_alpha_during, days_positive_alpha,
                evaluated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                rec["id"],
                rec["ticker"],
                rec["action"],
                rec["entry_price"],
                rec["exit_price"],
                scores["rec_return_pct"],
                scores["spy_return_pct"],
                scores["alpha_pct"],
                1 if scores["direction_correct"] else 0,
                horizon_actual,
                rec["predicted_horizon_days"],
                rec["conviction"],
                lesson_text,
                belief_text,
                regime,
                rec.get("sector"),
                ctx.get("vix_at_close"),
                ctx.get("spy_day_pct"),
                ctx.get("max_alpha_during"),
                ctx.get("min_alpha_during"),
                ctx.get("days_positive_alpha"),
                now,
            ),
        )
      except sqlite3.IntegrityError:
        # Unique index: one eval row per recommendation. Already graded — skip.
        print(f"    Skipping duplicate eval write for rec #{rec['id']} ({rec['ticker']}).")


def _write_lessons_entry(lesson_text: str) -> None:
    now = datetime.now(timezone.utc)
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO eval_lessons (period_end, lesson_text, created_at) VALUES (?, ?, ?)",
            (now.date().isoformat(), lesson_text, now.isoformat()),
        )


def get_latest_lessons(n: int = 5) -> list[str]:
    """Fetch the most recent lesson summaries for AnalystAgent context injection."""
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT lesson_text FROM eval_lessons ORDER BY created_at DESC LIMIT ?", (n,)
        ).fetchall()
    return [r["lesson_text"] for r in rows]


# ── Main run ──────────────────────────────────────────────────────────────────

def run(force_all: bool = False) -> dict[str, Any]:
    """
    Main entry point. Evaluates all due (or all open) recommendations.

    Args:
        force_all: if True, evaluate all open recs regardless of horizon
                   (useful for testing before any horizons have passed)

    Returns summary dict with counts and results.
    """
    init_db()

    recs_to_eval = get_open_recommendations() if force_all else get_due_recommendations()

    if not recs_to_eval:
        return {
            "evaluated": 0,
            "message": "No recommendations due for evaluation yet.",
            "results": [],
        }

    print(f"Evaluating {len(recs_to_eval)} recommendation(s)...")
    results = []

    for rec in recs_to_eval:
        ticker = rec["ticker"]
        print(f"  Evaluating {ticker} (rec #{rec['id']}, action: {rec['action']})...")

        exit_price = _get_current_price(ticker)
        if exit_price is None:
            print(f"  Warning: could not fetch current price for {ticker}, skipping.")
            continue

        issued_dt = datetime.fromisoformat(rec["issued_at"])
        now = datetime.now(timezone.utc)
        horizon_actual = (now - issued_dt).days

        start_date = issued_dt.date().isoformat()
        end_date = now.date().isoformat()
        spy_return = _get_spy_return(start_date, end_date)

        scores = _score_recommendation(
            action=rec["action"],
            conviction=rec["conviction"],
            entry_price=rec["entry_price"],
            exit_price=exit_price,
            spy_return=spy_return,
        )

        print(f"    Fetching intra-horizon stats...")
        close_ctx = _get_intra_horizon_stats(ticker, start_date, end_date)

        alpha_str = f"{scores['alpha_pct']:+.2f}%" if scores["alpha_pct"] is not None else "N/A"
        max_a = f"{close_ctx['max_alpha_during']:+.2f}%" if close_ctx.get("max_alpha_during") is not None else "N/A"
        min_a = f"{close_ctx['min_alpha_during']:+.2f}%" if close_ctx.get("min_alpha_during") is not None else "N/A"
        print(f"    Return: {scores['rec_return_pct']:+.2f}%  Alpha: {alpha_str}  "
              f"Peak: {max_a}  Trough: {min_a}  "
              f"Direction: {'CORRECT' if scores['direction_correct'] else 'WRONG'}")

        print(f"    Generating post-mortem...")
        postmortem_text = _generate_postmortem(
            ticker=ticker,
            action=rec["action"],
            conviction=rec["conviction"],
            entry_price=rec["entry_price"],
            exit_price=exit_price,
            rec_return_pct=scores["rec_return_pct"],
            spy_return_pct=scores["spy_return_pct"],
            alpha_pct=scores["alpha_pct"],
            direction_correct=scores["direction_correct"],
            horizon_days_pred=rec["predicted_horizon_days"],
            horizon_days_actual=horizon_actual,
            bull_case=rec["bull_case"],
            bear_case=rec["bear_case"],
            synthesis=rec["synthesis"],
            expiry_reason=rec["expiry_reason"],
            regime=rec.get("regime", "unknown"),
        )

        # Extract LESSON and BELIEF sections
        lesson_line = ""
        belief_line = ""
        for line in postmortem_text.splitlines():
            if line.startswith("LESSON:"):
                lesson_line = line.replace("LESSON:", "").strip()
            elif line.startswith("BELIEF:"):
                belief_line = line.replace("BELIEF:", "").strip()
        if not lesson_line:
            lesson_line = postmortem_text[:200]

        close_recommendation(rec["id"], exit_price)
        rec["exit_price"] = exit_price
        _write_eval_result(rec, scores, lesson_line, belief_line, horizon_actual, close_ctx)

        results.append({
            "ticker": ticker,
            "action": rec["action"],
            "conviction": rec["conviction"],
            "entry_price": rec["entry_price"],
            "exit_price": exit_price,
            "rec_return_pct": scores["rec_return_pct"],
            "alpha_pct": scores["alpha_pct"],
            "direction_correct": scores["direction_correct"],
            "horizon_actual": horizon_actual,
            "postmortem": postmortem_text,
        })

    # After evaluating, regenerate the belief system from ALL historical evals
    if results:
        print("\nGenerating belief system from full history...")
        with get_connection() as conn:
            all_evals = [
                dict(r) for r in conn.execute(
                    "SELECT * FROM eval_results ORDER BY evaluated_at ASC"
                ).fetchall()
            ]

        lessons_summary = _generate_lessons_summary(all_evals)
        if lessons_summary:
            _write_lessons_entry(lessons_summary)
            print(f"Belief system written ({len(all_evals)} evals used).")

    return {
        "evaluated": len(results),
        "results": results,
    }
