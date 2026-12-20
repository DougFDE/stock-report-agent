"""
Phase 4 CLI runner — generates the full report and opens it in your browser.

Usage:
    python run_report.py                  # daily brief, save to disk
    python run_report.py --weekly         # weekly deep dive
    python run_report.py --send           # send via email (requires SendGrid)
    python run_report.py --weekly --send  # send weekly report
    python run_report.py --open           # open in browser after generating
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, str(Path(__file__).parent))

from src.agents import analyst_agent, eval_agent, report_agent, research_agent


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate stock report")
    parser.add_argument("--weekly", action="store_true", help="Generate weekly deep dive")
    parser.add_argument("--send", action="store_true", help="Send via email (requires SendGrid)")
    parser.add_argument("--open", action="store_true", help="Open report in browser")
    parser.add_argument("--top", type=int, default=10, help="Max tickers to analyze")
    args = parser.parse_args()

    print("=" * 65)
    print("  STOCK REPORT AGENT — FULL REPORT")
    print("=" * 65)

    print("\n[1/4] Running ResearchAgent...")
    package = research_agent.run()
    if package.get("error"):
        print(f"Error: {package['error']}")
        sys.exit(1)
    portfolio = package["portfolio"]
    print(f"  Portfolio: ${portfolio['total_value']:,.2f} across {len(portfolio['holdings'])} holdings")

    lessons = eval_agent.get_latest_lessons(n=3)
    if lessons:
        print(f"  Loaded {len(lessons)} lesson set(s) from EvalAgent.")

    print(f"\n[2/4] Running AnalystAgent (top {args.top})...")
    recommendations = analyst_agent.run(package, existing_lessons=lessons, max_tickers=args.top)
    print(f"  Generated {len(recommendations)} recommendations.")

    print(f"\n[3/4] Assembling report (is_weekly={args.weekly})...")
    html = report_agent.run(
        research_package=package,
        recommendations=recommendations,
        is_weekly=args.weekly,
        send_email=args.send,
    )

    print(f"\n[4/4] Done.")

    if args.open:
        # Find the saved report file and open it
        reports_dir = Path(__file__).parent / "reports"
        files = sorted(reports_dir.glob("report_*.html"), key=lambda f: f.stat().st_mtime)
        if files:
            path = str(files[-1].resolve())
            print(f"  Opening: {path}")
            if sys.platform == "win32":
                os.startfile(path)
            else:
                subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", path])


if __name__ == "__main__":
    main()
