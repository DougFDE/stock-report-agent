"""
Phase 1 CLI runner.
Fetches your full portfolio research package and prints it to the terminal.

Usage:
    python run_research.py
    python run_research.py --json     # dump full raw JSON to stdout
"""

import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from src.agents.research_agent import run


def _pct(val: float | None, decimals: int = 2) -> str:
    if val is None:
        return "N/A"
    sign = "+" if val >= 0 else ""
    return f"{sign}{val:.{decimals}f}%"


def print_report(package: dict) -> None:
    portfolio = package.get("portfolio", {})
    ticker_data = package.get("ticker_data", {})
    priority = package.get("priority", [])
    upcoming_earnings = package.get("upcoming_earnings", [])
    market = package.get("market", {})
    macro = package.get("macro", {})

    print("\n" + "=" * 65)
    print("  STOCK REPORT AGENT — RESEARCH PACKAGE")
    print("=" * 65)

    # Portfolio summary
    total = portfolio.get("total_value", 0)
    buying_power = portfolio.get("buying_power", 0)
    print(f"\nPORTFOLIO VALUE:  ${total:,.2f}")
    print(f"BUYING POWER:     ${buying_power:,.2f}")

    # Holdings table
    print(f"\n{'TICKER':<8} {'WEIGHT':>7} {'PRICE':>8} {'DAY':>7} {'1M':>7} {'12M':>8} {'P/E':>6}")
    print("-" * 60)
    holdings_by_ticker = {h["ticker"]: h for h in portfolio.get("holdings", [])}

    for item in priority:
        t = item["ticker"]
        h = holdings_by_ticker.get(t, {})
        td = ticker_data.get(t, {})
        quote = td.get("quote", {})
        fundamentals = td.get("fundamentals", {})
        momentum = td.get("momentum", {})

        weight = h.get("portfolio_weight_pct", 0)
        price = quote.get("price", h.get("current_price", 0))
        day_chg = quote.get("change_pct")
        m1 = momentum.get("momentum_1m_pct")
        m12 = momentum.get("momentum_12m_pct")
        pe = fundamentals.get("pe_ratio")
        pe_str = f"{pe:.1f}" if pe else "N/A"

        flags = item.get("urgency_flags", [])
        flag_str = f"  !! {', '.join(flags)}" if flags else ""

        print(
            f"{t:<8} {weight:>6.1f}% {price:>8.2f} "
            f"{_pct(day_chg):>7} {_pct(m1):>7} {_pct(m12):>8} {pe_str:>6}"
            f"{flag_str}"
        )

    # Upcoming earnings
    if upcoming_earnings:
        print("\nUPCOMING EARNINGS:")
        for e in upcoming_earnings:
            est = f"EPS est: {e['eps_estimate']}" if e.get("eps_estimate") else ""
            print(f"  {e['ticker']:<6} {e['date']}  {est}")

    # Market snapshot
    spy = market.get("spy", {})
    vix = market.get("vix", {})
    print(f"\nMARKET:  SPY {_pct(spy.get('week_pct'))} (week)  "
          f"VIX {vix.get('price', 'N/A')}")

    # Top sector movers
    sectors = market.get("sectors", {})
    if sectors:
        sorted_sectors = sorted(
            [(s, d) for s, d in sectors.items() if d.get("week_pct") is not None],
            key=lambda x: abs(x[1]["week_pct"]),
            reverse=True,
        )
        print("\nTOP SECTOR MOVES (week):")
        for sector, data in sorted_sectors[:5]:
            print(f"  {sector:<25} {_pct(data.get('week_pct'))}")

    # Macro
    if macro and not macro.get("error"):
        print("\nMACRO:")
        print(f"  Fed Funds Rate:  {macro.get('fed_funds_rate', 'N/A')}%")
        print(f"  10yr Treasury:   {macro.get('10yr_treasury', 'N/A')}%")
        print(f"  Unemployment:    {macro.get('unemployment_rate', 'N/A')}%")

    # News highlights (top 3 items across all holdings)
    print("\nRECENT NEWS HIGHLIGHTS:")
    all_news = []
    for t in [item["ticker"] for item in priority[:5]]:  # Top 5 by urgency
        for n in ticker_data.get(t, {}).get("news", [])[:2]:
            all_news.append((t, n))
    for ticker, n in all_news[:6]:
        headline = n.get("headline", "")[:80]
        print(f"  [{ticker}] {headline}")

    print("\n" + "=" * 65)
    print("Research package complete. Phase 2: AnalystAgent next.")
    print("=" * 65 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stock Report Agent — Phase 1 runner")
    parser.add_argument("--json", action="store_true", help="Dump raw JSON output")
    args = parser.parse_args()

    print("Running ResearchAgent...")
    package = run()

    if package.get("error"):
        print(f"Error: {package['error']}")
        sys.exit(1)

    if args.json:
        print(json.dumps(package, indent=2, default=str))
    else:
        print_report(package)


if __name__ == "__main__":
    main()
