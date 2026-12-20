#!/usr/bin/env python3
"""
Continuous improvement orchestrator for the stock report agent.

Pipeline (runs in order):
  1.  Fetch current portfolio from Public.com
  2.  Pre-fetch price / news / fundamental data for all tickers
  3.  PREDICTOR AGENT — generate predictions for each snapshot date (skips existing)
  4.  CHECKER AGENT   — score all predictions against actual prices
  5.  ARCHIVIST       — re-score existing beliefs against new backtest evidence
  6.  META-CRITIC     — identify systematic errors, propose improvements
  7.  VALIDATOR       — cross-check proposals against belief registry; approve/modify/reject
  8.  ARCHIVIST       — write approved improvements as new beliefs (start at conf 0.5)
  9.  LESSONS         — inject approved lessons into AnalystAgent's eval_lessons table
  10. REPORT          — print full backtest + improvement report

The loop closes because eval_lessons is already read by AnalystAgent on every live run.
Each improvement round compounds: early beliefs become ground truth later rounds build on.

Usage:
    python improve.py                  # 30-day window, weekly snapshots
    python improve.py --days 60        # 60-day window
    python improve.py --daily          # daily snapshots (more data, more cost)
    python improve.py --meta-only      # skip predictions, run meta-review on existing data
    python improve.py --view-beliefs   # print belief registry and exit
    python improve.py --view-history   # print improvement round history and exit
"""

import argparse
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
load_dotenv()
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).parent))

from src.db.schema import get_connection, init_db
from src.agents import archivist
from src.agents import meta_critic as mc
from src.agents import improvement_validator as iv
from src.agents.analyst_agent import SYSTEM_PROMPT as ANALYST_SYSTEM_PROMPT
from src.agents.eval_agent import get_latest_lessons

# Import backtest machinery (functions, not main())
from backtest import (
    _init_backtest_schema,
    _get_backtest_dates,
    _load_all_prices,
    _load_news,
    _load_fundamentals,
    _load_earnings,
    _build_package,
    _predict,
    _save_prediction,
    _run_checker,
    _print_report,
    _price_as_of,
    ALL_WATCHLIST_TICKERS,
    WATCHLIST_SECTOR_MAP,
)


# ── Schema ────────────────────────────────────────────────────────────────────

def _init_improvement_schema() -> None:
    """belief_registry and improvement_rounds tables — created by schema.py migration."""
    init_db()  # runs the schema migration that creates these tables


# ── Portfolio ─────────────────────────────────────────────────────────────────

def _fetch_portfolio() -> tuple[list[str], dict[str, dict]]:
    from src.data.public_com import get_portfolio
    try:
        print("Fetching portfolio from Public.com...")
        port = get_portfolio()
        tickers, info = [], {}
        for h in port["holdings"]:
            t = h["ticker"]
            tickers.append(t)
            info[t] = {
                "shares":     h.get("shares", 0),
                "avg_cost":   h.get("avg_cost", 0),
                "asset_type": h.get("asset_type", "EQUITY"),
            }
        print(f"  Holdings ({len(tickers)}): {', '.join(tickers)}")
        return tickers, info
    except Exception as e:
        print(f"  Warning: portfolio fetch failed ({e}). Watchlist only.")
        return [], {}


# ── Real eval_results ─────────────────────────────────────────────────────────

def _load_real_eval_results() -> list[dict[str, Any]]:
    """
    Pull real closed recommendations from eval_results, normalized to the same
    field names as backtest_predictions so MetaCritic/Validator can consume both.
    """
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT
                er.ticker,
                er.action,
                er.conviction,
                er.direction_correct,
                er.alpha_pct,
                er.rec_return_pct        AS actual_return_pct,
                er.horizon_days_pred     AS predicted_horizon_days,
                er.sector,
                r.issued_at,
                r.bull_case,
                r.bear_case,
                r.synthesis,
                r.portfolio_weight_pct
            FROM eval_results er
            JOIN recommendations r ON r.id = er.recommendation_id
        """).fetchall()

    results = []
    for row in rows:
        d = dict(row)
        issued = d.pop("issued_at", "") or ""
        d["as_of_date"] = issued[:10]
        d["is_holding"] = bool(d.pop("portfolio_weight_pct", None))
        d["source"] = "real"
        results.append(d)
    return results


# ── Predictor phase ───────────────────────────────────────────────────────────

def _run_predictions(
    holdings_tickers: list[str],
    holding_info: dict[str, dict],
    watchlist_tickers: list[str],
    backtest_dates: list[date],
) -> int:
    """Generate predictions for all (ticker, date) pairs not already in DB."""
    data_tickers = list(dict.fromkeys(holdings_tickers + watchlist_tickers))

    with get_connection() as conn:
        existing: set[tuple[str, str]] = {
            (r["ticker"], r["as_of_date"])
            for r in conn.execute("SELECT ticker, as_of_date FROM backtest_predictions").fetchall()
        }

    # Collect every missing (ticker, date) prompt, then submit as ONE Message
    # Batch at 50% pricing instead of sequential per-call requests.
    from backtest import _prepare_predict_item, _run_prediction_batch

    pending: list[dict] = []
    for snap in backtest_dates:
        date_tickers = [t for t in data_tickers if _price_as_of(t, snap) is not None]
        if not date_tickers:
            continue

        print(f"\n  [{snap}]")
        watchlist_ho = {
            t: {"shares": 0.0, "avg_cost": _price_as_of(t, snap) or 0.0, "asset_type": "EQUITY"}
            for t in watchlist_tickers
        }
        combined = {**watchlist_ho, **holding_info}
        pkg = _build_package(date_tickers, snap, combined)

        for t in date_tickers:
            if (t, snap.isoformat()) in existing:
                continue
            is_h = t in holdings_tickers
            sec  = WATCHLIST_SECTOR_MAP.get(t)
            item = _prepare_predict_item(t, snap, pkg, is_h, sec)
            if item:
                pending.append(item)
                existing.add((t, snap.isoformat()))
                print(f"    {t:<7} [{'holding' if is_h else (sec or 'watchlist')}] queued")

    return _run_prediction_batch(pending)


# ── Lesson injection ──────────────────────────────────────────────────────────

def _write_lessons(validated: dict[str, Any], round_num: int) -> int:
    """Write approved/modified improvements into eval_lessons for AnalystAgent to pick up."""
    approved = [
        v for v in validated.get("validated", [])
        if v.get("verdict") in ("approved", "modified") and v.get("final_lesson")
    ]
    if not approved:
        return 0

    now = datetime.now(timezone.utc)
    lesson_text = (
        f"IMPROVEMENT ROUND {round_num} ({now.date()}) — Validated systematic improvements:\n"
        + "\n".join(f"{i+1}. {v['final_lesson']}" for i, v in enumerate(approved))
    )
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO eval_lessons (period_end, lesson_text, created_at) VALUES (?, ?, ?)",
            (now.date().isoformat(), lesson_text, now.isoformat()),
        )
    return len(approved)


# ── Round persistence ─────────────────────────────────────────────────────────

def _save_round(
    backtest_days: int,
    snapshot_count: int,
    total_preds: int,
    summary: dict[str, Any],
    meta_out: dict[str, Any],
    validated_out: dict[str, Any],
    beliefs_created: int,
    lessons_applied: int,
) -> int:
    now = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        cur = conn.execute(
            """INSERT INTO improvement_rounds
               (run_date, backtest_days, snapshot_count, total_preds,
                accuracy_pct, avg_alpha_pct, meta_analysis, validated_json,
                beliefs_created, lessons_applied, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                date.today().isoformat(), backtest_days, snapshot_count, total_preds,
                summary.get("overall_accuracy_pct"), summary.get("avg_alpha_pct"),
                json.dumps(meta_out), json.dumps(validated_out),
                beliefs_created, lessons_applied, now,
            ),
        )
        return cur.lastrowid


def _update_round(round_id: int, beliefs_created: int, lessons_applied: int) -> None:
    with get_connection() as conn:
        conn.execute(
            "UPDATE improvement_rounds SET beliefs_created=?, lessons_applied=? WHERE id=?",
            (beliefs_created, lessons_applied, round_id),
        )


# ── Reports ───────────────────────────────────────────────────────────────────

def _print_improvement_report(
    meta_out: dict[str, Any],
    validated_out: dict[str, Any],
    beliefs_created: int,
    lessons_applied: int,
    round_id: int,
) -> None:
    print("\n" + "=" * 72)
    print(f"  IMPROVEMENT REPORT  |  Round #{round_id}")
    print("=" * 72)

    print(f"\nMETA-CRITIC ASSESSMENT:\n  {meta_out.get('overall_assessment', '').replace(chr(10), chr(10) + '  ')}")

    patterns = meta_out.get("key_patterns", [])
    if patterns:
        print("\nKEY PATTERNS IDENTIFIED:")
        for p in patterns:
            print(f"  • {p}")

    validated = validated_out.get("validated", [])
    approved  = [v for v in validated if v.get("verdict") == "approved"]
    modified  = [v for v in validated if v.get("verdict") == "modified"]
    rejected  = [v for v in validated if v.get("verdict") == "rejected"]

    total = len(validated)
    print(f"\nVALIDATOR RESULTS: {len(approved)} approved  {len(modified)} modified  {len(rejected)} rejected  (of {total} proposed)\n")

    for v in approved + modified:
        tag = "✓ APPROVED" if v["verdict"] == "approved" else "~ MODIFIED"
        print(f"  [{tag}] {v['id']}")
        if v.get("risk_of_overfitting"):
            print(f"    Overfit risk : {v['risk_of_overfitting']}")
        print(f"    Reasoning    : {v.get('reasoning', '')}")
        if v.get("final_lesson"):
            lesson = v["final_lesson"]
            preview = lesson[:120] + ("..." if len(lesson) > 120 else "")
            print(f"    Lesson       : {preview}")
        print()

    if rejected:
        print("  REJECTED IMPROVEMENTS:")
        for v in rejected:
            reason = v.get("reasoning", "")[:100]
            conflict = v.get("conflicts_with_belief")
            captured = v.get("already_captured_by")
            note = f" [conflicts: {conflict}]" if conflict else (f" [captured by: {captured}]" if captured else "")
            print(f"    ✗ {v['id']}{note}: {reason}")

    if validated_out.get("validator_notes"):
        print(f"\nVALIDATOR NOTES: {validated_out['validator_notes']}")

    print(f"\nOUTCOME:")
    print(f"  New beliefs added to registry : {beliefs_created}")
    print(f"  Lessons injected to AnalystAgent : {lessons_applied}")
    print(f"  AnalystAgent picks these up automatically on next live analysis run.")
    print("\n" + "=" * 72)


def _print_belief_registry() -> None:
    all_b = archivist.get_all_beliefs()
    active  = [b for b in all_b if b["status"] == "active"]
    refuted = [b for b in all_b if b["status"] == "refuted"]

    print("\n" + "=" * 72)
    print("  BELIEF REGISTRY")
    print("=" * 72)

    if not active:
        print("\nNo active beliefs yet. Run: python improve.py --days 60")
    else:
        print(f"\nACTIVE BELIEFS ({len(active)}):\n")
        for b in active:
            bar_n = min(20, int(b["confidence"] * 20))
            bar   = "█" * bar_n + "░" * (20 - bar_n)
            conf  = b["confidence"]
            conf_label = "ESTABLISHED" if conf >= 0.70 else ("BUILDING" if conf >= 0.50 else "TENTATIVE")
            print(f"  [{b['belief_id']}] {bar} {conf:.2f}  {conf_label}")
            print(f"    Tested {b['times_tested']}x: {b['times_confirmed']}✓ / {b['times_refuted']}✗  [{b['category']}]")
            print(f"    {b['statement']}")
            print()

    if refuted:
        print(f"REFUTED BELIEFS ({len(refuted)}) — tried, evidence contradicted:\n")
        for b in refuted:
            print(f"  [{b['belief_id']}] final conf={b['confidence']:.2f}: {b['statement'][:100]}")

    print("\n" + "=" * 72)


def _print_history() -> None:
    with get_connection() as conn:
        rounds = [
            dict(r) for r in conn.execute(
                "SELECT * FROM improvement_rounds ORDER BY id DESC LIMIT 10"
            ).fetchall()
        ]

    print("\n" + "=" * 72)
    print("  IMPROVEMENT ROUND HISTORY (last 10)")
    print("=" * 72)

    if not rounds:
        print("\nNo improvement rounds yet.")
    else:
        print(f"\n  {'#':>3}  {'DATE':<12} {'DAYS':>5} {'PREDS':>6} {'ACC%':>6} {'ALPHA':>7} {'BELIEFS':>8} {'LESSONS':>8}")
        print("  " + "-" * 62)
        for r in rounds:
            print(
                f"  {r['id']:>3}  {r['run_date']:<12} {r['backtest_days']:>5} "
                f"{r['total_preds'] or 0:>6} {r['accuracy_pct'] or 0:>6.1f} "
                f"{r['avg_alpha_pct'] or 0:>+7.2f} {r['beliefs_created'] or 0:>8} "
                f"{r['lessons_applied'] or 0:>8}"
            )

    print("\n" + "=" * 72)


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Stock agent continuous improvement pipeline")
    parser.add_argument("--days",         type=int, default=30, help="Backtest window in days (default: 30)")
    parser.add_argument("--daily",        action="store_true",  help="Daily snapshots instead of weekly Mondays")
    parser.add_argument("--meta-only",    action="store_true",  help="Skip predictions; run meta-review on existing data")
    parser.add_argument("--view-beliefs", action="store_true",  help="Print belief registry and exit")
    parser.add_argument("--view-history", action="store_true",  help="Print improvement round history and exit")
    args = parser.parse_args()

    init_db()
    _init_backtest_schema()
    _init_improvement_schema()

    if args.view_beliefs:
        _print_belief_registry()
        return

    if args.view_history:
        _print_history()
        return

    # ── Setup ─────────────────────────────────────────────────────────────────
    holdings_tickers, holding_info = _fetch_portfolio()
    watchlist_tickers = ALL_WATCHLIST_TICKERS
    data_tickers      = list(dict.fromkeys(holdings_tickers + watchlist_tickers))
    all_tickers       = data_tickers + ["SPY", "^VIX"]

    backtest_dates = _get_backtest_dates(daily=args.daily, days_back=args.days)
    window_start   = backtest_dates[0] if backtest_dates else date.today() - timedelta(days=args.days)

    print(f"\nWindow  : {window_start} to {date.today() - timedelta(days=1)} ({args.days} days)")
    print(f"Snapshots ({len(backtest_dates)}): {', '.join(str(d) for d in backtest_dates)}")
    print(f"Tickers : {len(data_tickers)} ({len(holdings_tickers)} holdings + {len(watchlist_tickers)} watchlist)")

    # ── DATA PRE-FETCH ─────────────────────────────────────────────────────────
    if not args.meta_only:
        print("\n--- DATA PRE-FETCH ---")
        _load_all_prices(all_tickers)

        # Only equity-type tickers for Finnhub (skip SPY, ^VIX)
        finnhub_tickers = [t for t in data_tickers if not t.startswith("^")]
        print("Fetching news...")
        _load_news(finnhub_tickers, window_start.isoformat(), date.today().isoformat())
        print("Fetching fundamentals + analyst data...")
        _load_fundamentals(finnhub_tickers)
        print("Fetching earnings calendar...")
        _load_earnings(
            finnhub_tickers,
            window_start.isoformat(),
            (date.today() + timedelta(days=30)).isoformat(),
        )

        # ── PREDICTOR AGENT ────────────────────────────────────────────────────
        print(f"\n--- PREDICTOR AGENT ({len(backtest_dates)} dates × {len(data_tickers)} tickers) ---")
        new_preds = _run_predictions(holdings_tickers, holding_info, watchlist_tickers, backtest_dates)
        print(f"\n  {new_preds} new predictions generated.")

    # Load price cache for checker (always needed, even in --meta-only)
    with get_connection() as conn:
        db_tickers = [
            r[0] for r in conn.execute(
                "SELECT DISTINCT ticker FROM backtest_predictions WHERE exit_price IS NULL"
            ).fetchall()
        ]
    if db_tickers:
        _load_all_prices(list(dict.fromkeys(db_tickers + ["SPY", "^VIX"])))

    # ── CHECKER AGENT ──────────────────────────────────────────────────────────
    print("\n--- CHECKER AGENT ---")
    _run_checker()

    # Load ALL evaluated results for meta-review: backtest simulations + real closed recs
    with get_connection() as conn:
        backtest_results = [
            {**dict(r), "source": "backtest"}
            for r in conn.execute(
                "SELECT * FROM backtest_predictions WHERE exit_price IS NOT NULL"
            ).fetchall()
        ]

    real_results = _load_real_eval_results()
    all_results = backtest_results + real_results

    backtest_evaluated = sum(1 for r in backtest_results if r.get("direction_correct") is not None)
    real_evaluated = len(real_results)
    evaluated_count = backtest_evaluated + real_evaluated
    print(f"\n  Backtest predictions evaluated : {backtest_evaluated}")
    print(f"  Real closed recommendations    : {real_evaluated}")
    print(f"  Total for meta-review          : {evaluated_count}")

    _print_report(all_results)

    if evaluated_count < 10:
        print("\nNot enough evaluated predictions for meta-review (need >= 10). Run again after more horizons expire.")
        return

    # ── ARCHIVIST: score existing beliefs ──────────────────────────────────────
    print("\n--- ARCHIVIST: Scoring belief registry ---")
    existing_beliefs = archivist.get_active_beliefs()
    print(f"  {len(existing_beliefs)} active beliefs in registry.")
    if existing_beliefs:
        summary = mc._build_summary(all_results)
        archivist.score_beliefs(all_results, summary)
    else:
        print("  Registry empty — skipping scoring (first round).")

    # ── META-CRITIC AGENT ──────────────────────────────────────────────────────
    print("\n--- META-CRITIC AGENT ---")
    print("  Analyzing patterns in all evaluated predictions...")
    existing_beliefs_refreshed = archivist.get_active_beliefs()
    existing_lessons = get_latest_lessons(n=10)

    meta_out = mc.run(
        results=all_results,
        existing_beliefs=existing_beliefs_refreshed,
        existing_lessons=existing_lessons,
        current_system_prompt=ANALYST_SYSTEM_PROMPT,
    )
    n_suggestions = len(meta_out.get("improvements", []))
    print(f"  {n_suggestions} improvement suggestions generated.")

    # ── VALIDATOR AGENT ────────────────────────────────────────────────────────
    print("\n--- VALIDATOR AGENT ---")
    print("  Cross-checking suggestions against belief registry...")
    summary = mc._build_summary(all_results)

    validated_out = iv.run(
        improvements=meta_out,
        results=all_results,
        belief_registry=archivist.get_all_beliefs(),  # includes refuted — Validator needs full history
        performance_summary=summary,
    )
    n_approved = sum(
        1 for v in validated_out.get("validated", [])
        if v.get("verdict") in ("approved", "modified")
    )
    print(f"  {n_approved}/{n_suggestions} suggestions approved or modified.")

    # ── ARCHIVIST: write new beliefs ───────────────────────────────────────────
    print("\n--- ARCHIVIST: Writing new beliefs ---")
    round_id = _save_round(
        backtest_days=args.days,
        snapshot_count=len(backtest_dates),
        total_preds=evaluated_count,
        summary=summary,
        meta_out=meta_out,
        validated_out=validated_out,
        beliefs_created=0,
        lessons_applied=0,
    )

    beliefs_created = archivist.write_beliefs(
        validated=validated_out,
        round_id=round_id,
        improvement_metadata=meta_out.get("improvements", []),
    )

    # ── LESSON INJECTION ───────────────────────────────────────────────────────
    lessons_applied = _write_lessons(validated_out, round_id)

    _update_round(round_id, beliefs_created, lessons_applied)

    # ── FINAL REPORT ───────────────────────────────────────────────────────────
    _print_improvement_report(meta_out, validated_out, beliefs_created, lessons_applied, round_id)


if __name__ == "__main__":
    main()
