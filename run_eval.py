"""
Phase 3 CLI runner for the EvalAgent.

Usage:
    python run_eval.py                  # evaluate all due recommendations
    python run_eval.py --force          # evaluate all open recs (ignore horizon)
    python run_eval.py --close 7        # manually close recommendation #7
    python run_eval.py --status         # show all open recommendations + days remaining
    python run_eval.py --lessons        # print the current lessons context
"""

import argparse
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, str(Path(__file__).parent))

from src.agents import eval_agent
from src.db.schema import get_connection, init_db


def cmd_status() -> None:
    init_db()
    now = datetime.now(timezone.utc)
    recs = eval_agent.get_open_recommendations()

    if not recs:
        print("No open recommendations.")
        return

    print(f"\n{'='*70}")
    print(f"  OPEN RECOMMENDATIONS ({len(recs)})")
    print(f"{'='*70}")
    print(f"  {'ID':>4}  {'TICKER':<8} {'ACTION':<6} {'CONV':<8} {'ENTRY':>8} {'ISSUED':<12} {'DUE IN':>8}")
    print(f"  {'-'*65}")

    for rec in recs:
        issued = datetime.fromisoformat(rec["issued_at"])
        due_at = issued + timedelta(days=rec["predicted_horizon_days"])
        days_left = (due_at - now).days
        due_str = f"{days_left}d" if days_left > 0 else "NOW"
        issued_str = issued.strftime("%Y-%m-%d")
        print(
            f"  {rec['id']:>4}  {rec['ticker']:<8} {rec['action'].upper():<6} "
            f"{rec['conviction']:<8} ${rec['entry_price']:>7.2f} "
            f"{issued_str:<12} {due_str:>8}"
        )

    print(f"\n  To close manually: python run_eval.py --close <ID>")
    print(f"  To force eval now: python run_eval.py --force\n")


def cmd_close(rec_id: int) -> None:
    init_db()
    with get_connection() as conn:
        rec = conn.execute(
            "SELECT * FROM recommendations WHERE id=? AND closed_at IS NULL", (rec_id,)
        ).fetchone()

    if not rec:
        print(f"Recommendation #{rec_id} not found or already closed.")
        return

    rec = dict(rec)
    print(f"Closing #{rec_id}: {rec['ticker']} {rec['action'].upper()} ({rec['conviction']})")

    exit_price = eval_agent._get_current_price(rec["ticker"])
    if exit_price is None:
        try:
            exit_price = float(input(f"Could not fetch price for {rec['ticker']}. Enter manually: $"))
        except (ValueError, EOFError):
            print("Aborted.")
            return

    issued_dt = datetime.fromisoformat(rec["issued_at"])
    now = datetime.now(timezone.utc)
    horizon_actual = (now - issued_dt).days
    spy_return = eval_agent._get_spy_return(
        issued_dt.date().isoformat(), now.date().isoformat()
    )
    scores = eval_agent._score_recommendation(
        action=rec["action"],
        conviction=rec["conviction"],
        entry_price=rec["entry_price"],
        exit_price=exit_price,
        spy_return=spy_return,
    )

    print(f"\nResults:")
    print(f"  Entry: ${rec['entry_price']:.2f}  Exit: ${exit_price:.2f}")
    print(f"  Return: {scores['rec_return_pct']:+.2f}%")
    print(f"  Alpha vs SPY: {scores['alpha_pct']:+.2f}%" if scores['alpha_pct'] is not None else "  Alpha: N/A")
    print(f"  Direction: {'Correct' if scores['direction_correct'] else 'Wrong'}")

    print("\nGenerating post-mortem...")
    postmortem = eval_agent._generate_postmortem(
        ticker=rec["ticker"],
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
    )
    print(f"\n{postmortem}")

    lesson_line = next(
        (l.replace("LESSON:", "").strip() for l in postmortem.splitlines() if l.startswith("LESSON:")),
        postmortem[:200],
    )

    eval_agent.close_recommendation(rec_id, exit_price, reason="manual")
    rec["exit_price"] = exit_price  # populate before writing eval result
    eval_agent._write_eval_result(rec, scores, lesson_line, horizon_actual)
    print(f"\nRecommendation #{rec_id} closed and scored.")

    # Regenerate lessons summary with updated eval results
    with get_connection() as conn:
        recent_evals = [
            dict(r) for r in conn.execute(
                "SELECT * FROM eval_results ORDER BY evaluated_at DESC LIMIT 10"
            ).fetchall()
        ]
    if recent_evals:
        print("Updating lessons summary...")
        lessons = eval_agent._generate_lessons_summary(recent_evals)
        if lessons:
            eval_agent._write_lessons_entry(lessons)


def cmd_lessons() -> None:
    init_db()
    lessons = eval_agent.get_latest_lessons(n=5)
    if not lessons:
        print("No lessons yet — run evaluations first.")
        return
    print(f"\n{'='*65}")
    print("  CURRENT LESSONS CONTEXT (injected into AnalystAgent)")
    print(f"{'='*65}\n")
    for i, lesson in enumerate(lessons, 1):
        print(f"Lesson set {i}:")
        print(lesson)
        print()


def cmd_run(force: bool) -> None:
    result = eval_agent.run(force_all=force)

    if result["evaluated"] == 0:
        print(result["message"])
        print("\nTip: Use --force to evaluate all open recs regardless of horizon,")
        print("     or --status to see when recs are due.")
        return

    print(f"\n{'='*65}")
    print(f"  EVAL RESULTS ({result['evaluated']} recommendations scored)")
    print(f"{'='*65}")

    for r in result["results"]:
        direction = "CORRECT" if r["direction_correct"] else "WRONG"
        alpha_str = f"{r['alpha_pct']:+.2f}% alpha" if r["alpha_pct"] is not None else "no benchmark"
        print(f"\n{r['ticker']} {r['action'].upper()} — {direction}")
        print(f"  Return: {r['rec_return_pct']:+.2f}%  |  {alpha_str}  |  {r['horizon_actual']}d actual")
        print(f"\n{r['postmortem']}")
        print()

    lessons = eval_agent.get_latest_lessons(n=1)
    if lessons:
        print(f"\n{'='*65}")
        print("  NEW LESSONS SUMMARY")
        print(f"{'='*65}\n")
        print(lessons[0])


def main() -> None:
    parser = argparse.ArgumentParser(description="EvalAgent CLI")
    parser.add_argument("--force", action="store_true", help="Evaluate all open recs now")
    parser.add_argument("--close", type=int, metavar="ID", help="Manually close a recommendation")
    parser.add_argument("--status", action="store_true", help="Show open recommendations")
    parser.add_argument("--lessons", action="store_true", help="Show current lessons context")
    args = parser.parse_args()

    if args.status:
        cmd_status()
    elif args.close:
        cmd_close(args.close)
    elif args.lessons:
        cmd_lessons()
    else:
        cmd_run(force=args.force)


if __name__ == "__main__":
    main()
