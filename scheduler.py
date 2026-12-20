"""
APScheduler — keeps the agent running on schedule.

Schedule:
  Weekdays 7:00 AM ET  — daily brief
  Sunday   8:00 PM ET  — weekly deep dive
  Weekdays 4:30 PM ET  — EvalAgent (check for due recommendations)

Usage:
    python scheduler.py           # run the scheduler (keep terminal open)
    python scheduler.py --now     # trigger a report immediately and exit
"""

import argparse
import logging
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, str(Path(__file__).parent))

# Windows consoles default to cp1252, which cannot encode unicode symbols in
# agent print output. Force UTF-8 so scheduled runs never crash on a print.
for _stream in (sys.stdout, sys.stderr):
    if _stream is not None and hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
log = logging.getLogger(__name__)


def _alert_failure(job_name: str, exc: Exception) -> None:
    """Email a failure alert with the traceback so job failures are never silent."""
    import smtplib
    from email.mime.text import MIMEText

    gmail = os.getenv("GMAIL_ADDRESS")
    pw = os.getenv("GMAIL_APP_PASSWORD")
    to = os.getenv("REPORT_TO_EMAIL", gmail)
    if not gmail or not pw:
        log.error("Failure alert NOT sent: Gmail is not configured.")
        return

    body = (
        f"Stock Report Agent job '{job_name}' failed at {datetime.now().isoformat()}.\n\n"
        f"Error: {exc}\n\n"
        f"{traceback.format_exc()}\n"
        f"Log file: logs\\scheduler.log in the project directory."
    )
    msg = MIMEText(body)
    msg["Subject"] = f"[ALERT] Stock Agent job failed: {job_name}"
    msg["From"] = f"Stock Report Agent <{gmail}>"
    msg["To"] = to
    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(gmail, pw.replace(" ", ""))
            server.sendmail(gmail, to, msg.as_string())
        log.info(f"Failure alert emailed for '{job_name}'.")
    except Exception as mail_exc:
        log.error(f"Failure alert email also failed: {mail_exc}")


def _update_paper_portfolio() -> None:
    """Paper book is best-effort: a failed price fetch must not kill the email."""
    from src.agents import paper_portfolio
    try:
        paper_portfolio.apply_new_recommendations()
        paper_portfolio.mark_to_market()
    except Exception as e:
        log.error(f"Paper portfolio update failed (non-fatal): {e}")


def run_daily_brief() -> bool:
    log.info("Scheduler: running daily brief...")
    from src.agents import analyst_agent, eval_agent, report_agent, research_agent
    try:
        package = research_agent.run()
        if not package["portfolio"]["holdings"]:
            raise RuntimeError(
                "Portfolio fetch returned zero holdings (Public.com auth or API "
                "failure?) — aborting instead of sending an empty report."
            )
        lessons = eval_agent.get_latest_lessons(n=3)
        recs = analyst_agent.run(package, existing_lessons=lessons, max_tickers=10)
        opportunities = analyst_agent.run_discovery(package, existing_lessons=lessons)
        _update_paper_portfolio()
        report_agent.run(package, recs, opportunities=opportunities, is_weekly=False, send_email=True)
        log.info("Daily brief sent.")
        return True
    except Exception as e:
        log.error(f"Daily brief failed: {e}")
        _alert_failure("Daily Brief", e)
        return False


def run_weekly_deep_dive() -> bool:
    log.info("Scheduler: running weekly deep dive...")
    from src.agents import analyst_agent, eval_agent, report_agent, research_agent, sector_scout
    try:
        package = research_agent.run()
        if not package["portfolio"]["holdings"]:
            raise RuntimeError(
                "Portfolio fetch returned zero holdings (Public.com auth or API "
                "failure?) — aborting instead of sending an empty report."
            )
        # Refresh the watchlist before discovery runs
        portfolio_tickers = [h["ticker"] for h in package["portfolio"]["holdings"]]
        sector_scout.run(
            market=package["market"],
            macro=package["macro"],
            portfolio_tickers=portfolio_tickers,
        )
        lessons = eval_agent.get_latest_lessons(n=3)
        recs = analyst_agent.run(package, existing_lessons=lessons, max_tickers=14)
        opportunities = analyst_agent.run_discovery(package, existing_lessons=lessons)
        _update_paper_portfolio()
        report_agent.run(package, recs, opportunities=opportunities, is_weekly=True, send_email=True)
        log.info("Weekly deep dive sent.")
        return True
    except Exception as e:
        log.error(f"Weekly deep dive failed: {e}")
        _alert_failure("Weekly Deep Dive", e)
        return False


def run_eval() -> bool:
    log.info("Scheduler: running EvalAgent...")
    from src.agents import eval_agent
    try:
        result = eval_agent.run(force_all=False)
        log.info(f"EvalAgent: evaluated {result['evaluated']} recommendation(s).")
        return True
    except Exception as e:
        log.error(f"EvalAgent failed: {e}")
        _alert_failure("EvalAgent", e)
        return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--now", action="store_true", help="Trigger daily brief immediately")
    parser.add_argument("--now-weekly", action="store_true", help="Trigger weekly report immediately")
    parser.add_argument("--now-eval", action="store_true", help="Trigger EvalAgent immediately")
    args = parser.parse_args()

    if args.now:
        sys.exit(0 if run_daily_brief() else 1)
    if args.now_weekly:
        sys.exit(0 if run_weekly_deep_dive() else 1)
    if args.now_eval:
        sys.exit(0 if run_eval() else 1)

    from apscheduler.schedulers.blocking import BlockingScheduler
    from apscheduler.triggers.cron import CronTrigger

    scheduler = BlockingScheduler(timezone="America/New_York")

    # Daily brief — Mon-Fri at 7:00 AM ET
    # coalesce + generous misfire grace: if the laptop was asleep at trigger
    # time, run the job once on wake instead of silently skipping it.
    scheduler.add_job(
        run_daily_brief,
        CronTrigger(day_of_week="mon-fri", hour=7, minute=0, timezone="America/New_York"),
        id="daily_brief",
        name="Daily Brief",
        coalesce=True,
        misfire_grace_time=10 * 3600,
    )

    # Weekly deep dive — Sunday at 8:00 PM ET
    scheduler.add_job(
        run_weekly_deep_dive,
        CronTrigger(day_of_week="sun", hour=20, minute=0, timezone="America/New_York"),
        id="weekly_deep_dive",
        name="Weekly Deep Dive",
        coalesce=True,
        misfire_grace_time=24 * 3600,
    )

    # EvalAgent — Mon-Fri at 4:30 PM ET (market close)
    scheduler.add_job(
        run_eval,
        CronTrigger(day_of_week="mon-fri", hour=16, minute=30, timezone="America/New_York"),
        id="eval_agent",
        name="EvalAgent",
        coalesce=True,
        misfire_grace_time=10 * 3600,
    )

    log.info("Scheduler started. Jobs:")
    log.info("  Daily brief:     Mon-Fri 7:00 AM ET")
    log.info("  Weekly deep dive: Sunday 8:00 PM ET")
    log.info("  EvalAgent:       Mon-Fri 4:30 PM ET")
    log.info("Press Ctrl+C to stop.")

    try:
        scheduler.start()
    except KeyboardInterrupt:
        log.info("Scheduler stopped.")


if __name__ == "__main__":
    main()
