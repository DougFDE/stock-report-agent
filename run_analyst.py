"""
Phase 2 CLI runner.
Runs ResearchAgent then AnalystAgent and prints full recommendations.

Usage:
    python run_analyst.py              # analyze top 10 by urgency
    python run_analyst.py --top 3      # analyze top 3 only (faster/cheaper)
    python run_analyst.py --ticker SOFI  # single ticker
"""

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, str(Path(__file__).parent))

from src.agents import analyst_agent, eval_agent, research_agent


ACTION_EMOJI = {"buy": "[BUY]", "trim": "[TRIM]", "hold": "[HOLD]", "watch": "[WATCH]"}
CONVICTION_LABEL = {"high": "HIGH CONVICTION", "medium": "medium conviction", "low": "low conviction"}


def print_recommendation(rec: dict, idx: int) -> None:
    ticker = rec["ticker"]
    action = rec["action"].upper()
    conviction = rec["conviction"]
    holding = rec.get("_holding", {})

    print(f"\n{'─'*65}")
    print(
        f"  {idx}. {ticker}  |  {action}  |  {CONVICTION_LABEL.get(conviction, conviction)}"
    )
    print(
        f"     Weight: {holding.get('portfolio_weight_pct', '?')}%  "
        f"Price: ${holding.get('current_price', '?')}  "
        f"P&L: {holding.get('unrealized_pnl_pct', '?'):+.1f}%"
        if holding else ""
    )
    print(f"{'─'*65}")

    if rec.get("_error"):
        print(f"  ERROR: {rec['_error']}")
        return

    print(f"\n  BULL CASE")
    print(f"  {rec.get('bull_case', '')}")

    print(f"\n  BEAR CASE")
    print(f"  {rec.get('bear_case', '')}")

    print(f"\n  SYNTHESIS")
    print(f"  {rec.get('synthesis', '')}")

    if rec.get("position_note"):
        print(f"\n  POSITION NOTE: {rec['position_note']}")

    signals = rec.get("key_signals", [])
    if signals:
        print(f"\n  KEY SIGNALS:")
        for s in signals:
            print(f"    • {s}")

    horizon = rec.get("predicted_horizon_days", "?")
    expiry = rec.get("expiry_reason", "")
    print(f"\n  HORIZON: {horizon} days — {expiry}")
    db_id = rec.get("_db_id")
    if db_id:
        print(f"  DB ID: #{db_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stock Report Agent — Phase 2 analyst")
    parser.add_argument("--top", type=int, default=10, help="Analyze top N holdings by urgency")
    parser.add_argument("--ticker", type=str, help="Analyze a single ticker only")
    args = parser.parse_args()

    print("=" * 65)
    print("  STOCK REPORT AGENT — ANALYST")
    print("=" * 65)

    print("\nStep 1: Running ResearchAgent...")
    package = research_agent.run()
    if package.get("error"):
        print(f"Error: {package['error']}")
        sys.exit(1)

    portfolio = package["portfolio"]
    print(f"  Portfolio: ${portfolio['total_value']:,.2f} across {len(portfolio['holdings'])} holdings")

    # Filter to single ticker if requested
    if args.ticker:
        ticker = args.ticker.upper()
        package["priority"] = [
            p for p in package["priority"] if p["ticker"] == ticker
        ]
        if not package["priority"]:
            print(f"Ticker {ticker} not found in portfolio.")
            sys.exit(1)
        print(f"  Filtered to: {ticker}")

    top_n = 1 if args.ticker else args.top

    lessons = eval_agent.get_latest_lessons(n=3)
    if lessons:
        print(f"  Loaded {len(lessons)} lesson set(s) from EvalAgent.")

    print(f"\nStep 2: Running AnalystAgent (top {top_n} by urgency)...")

    recommendations = analyst_agent.run(package, existing_lessons=lessons, max_tickers=top_n)

    print(f"\n{'='*65}")
    print(f"  RECOMMENDATIONS ({len(recommendations)} positions analyzed)")
    print(f"{'='*65}")

    for i, rec in enumerate(recommendations, 1):
        print_recommendation(rec, i)

    # Summary table
    print(f"\n\n{'='*65}")
    print("  SUMMARY")
    print(f"{'='*65}")
    print(f"  {'TICKER':<8} {'ACTION':<6} {'CONVICTION':<10} {'HORIZON':>8}")
    print(f"  {'-'*45}")
    for rec in recommendations:
        if not rec.get("_error"):
            print(
                f"  {rec['ticker']:<8} {rec['action'].upper():<6} "
                f"{rec['conviction']:<10} {rec.get('predicted_horizon_days', '?'):>6}d"
            )
    print()


if __name__ == "__main__":
    main()
