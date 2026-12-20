"""
ReportAgent — assembles and sends the email report.

Daily brief (every day at 7am):
  - Portfolio snapshot + charts
  - Active recommendations
  - Top news
  - Market context
  - Agent performance stats

Weekly deep dive (Sundays, added as extra sections):
  - Full position analysis (all recs)
  - Macro narrative
  - Sector allocation chart
  - EvalAgent lessons
"""

import base64
import json
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import smtplib
from email.mime.image import MIMEImage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

import anthropic
from jinja2 import Environment, FileSystemLoader

from src.agents import eval_agent, paper_portfolio
from src.db.schema import get_connection, init_db
from src.report import charts


MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")
TEMPLATE_DIR = Path(__file__).parent.parent / "report" / "templates"


# ── LLM helpers ───────────────────────────────────────────────────────────────

def _write_macro_narrative(macro: dict, market: dict) -> str:
    """Ask Claude to write a 3-4 sentence macro outlook paragraph."""
    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
    spy = market.get("spy", {})
    vix = market.get("vix", {})

    top_sectors = sorted(
        [(s, d) for s, d in market.get("sectors", {}).items() if d.get("week_pct") is not None],
        key=lambda x: abs(x[1]["week_pct"]),
        reverse=True,
    )[:4]
    sector_str = ", ".join(f"{s}: {d['week_pct']:+.1f}% (wk)" for s, d in top_sectors)

    prompt = f"""Write a 3-4 sentence macro outlook for a weekly stock report. Be specific and direct — no filler.

Data:
  Fed funds rate: {macro.get('fed_funds_rate', 'N/A')}%
  10yr Treasury: {macro.get('10yr_treasury', 'N/A')}%
  Unemployment: {macro.get('unemployment_rate', 'N/A')}%
  SPY week: {spy.get('week_pct', 'N/A')}%, month: {spy.get('month_pct', 'N/A')}%
  VIX: {vix.get('price', 'N/A')}
  Top sector moves (week): {sector_str}

Focus on: rate environment, market risk appetite, and which sectors are in favor or out of favor."""

    resp = client.messages.create(
        model=MODEL,
        max_tokens=250,
        system="You are a concise financial analyst writing a macro outlook. Plain prose, no bullet points, no headers.",
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.content[0].text.strip()


# ── Data assembly ─────────────────────────────────────────────────────────────

def _get_active_recommendations(horizon_buffer_days: int = 3) -> list[dict]:
    """Fetch open portfolio holding recommendations (portfolio_weight_pct IS NOT NULL)."""
    now = datetime.now(timezone.utc)
    with get_connection() as conn:
        open_recs = [
            dict(r) for r in conn.execute(
                "SELECT * FROM recommendations "
                "WHERE closed_at IS NULL AND portfolio_weight_pct IS NOT NULL"
            ).fetchall()
        ]
    result = []
    for rec in open_recs:
        issued = datetime.fromisoformat(rec["issued_at"])
        due_at = issued + timedelta(days=rec["predicted_horizon_days"])
        horizon_remaining = max(0, (due_at - now).days)
        signals = json.loads(rec.get("key_signals") or "[]")
        result.append({
            **rec,
            "key_signals": signals,
            "horizon_remaining": horizon_remaining,
        })
    conviction_order = {"high": 0, "medium": 1, "low": 2}
    result.sort(key=lambda r: (conviction_order.get(r["conviction"], 3), r["horizon_remaining"]))
    return result[:8]


def _get_entry_opportunities() -> list[dict]:
    """Fetch open discovery picks (portfolio_weight_pct IS NULL, action buy or watch)."""
    now = datetime.now(timezone.utc)
    with get_connection() as conn:
        open_recs = [
            dict(r) for r in conn.execute(
                "SELECT * FROM recommendations "
                "WHERE closed_at IS NULL AND portfolio_weight_pct IS NULL "
                "ORDER BY issued_at DESC LIMIT 20"
            ).fetchall()
        ]
    result = []
    for rec in open_recs:
        issued = datetime.fromisoformat(rec["issued_at"])
        due_at = issued + timedelta(days=rec["predicted_horizon_days"])
        horizon_remaining = max(0, (due_at - now).days)
        if horizon_remaining == 0:
            continue  # expired
        signals = json.loads(rec.get("key_signals") or "[]")
        result.append({
            **rec,
            "key_signals": signals,
            "horizon_remaining": horizon_remaining,
        })
    # Sort: buy > watch, then high > medium > low conviction
    action_order = {"buy": 0, "watch": 1}
    conviction_order = {"high": 0, "medium": 1, "low": 2}
    result.sort(key=lambda r: (
        action_order.get(r["action"], 2),
        conviction_order.get(r["conviction"], 3),
    ))
    return result[:6]  # Top 6 in the email


def _get_top_news(ticker_data: dict, priority: list[dict], n: int = 6) -> list[dict]:
    """Pull top news items from the research package, prioritized by urgency rank."""
    seen = set()
    items = []
    for item in priority[:8]:
        ticker = item["ticker"]
        news = ticker_data.get(ticker, {}).get("news", [])
        for n_item in news[:2]:
            headline = n_item.get("headline", "")
            if headline and headline not in seen:
                seen.add(headline)
                items.append({
                    "ticker": ticker,
                    "headline": headline[:120],
                    "source": n_item.get("source", ""),
                })
            if len(items) >= n:
                break
        if len(items) >= n:
            break
    return items


def _get_market_context(market: dict, macro: dict) -> list[dict]:
    """Build the market context tiles."""
    spy = market.get("spy", {})
    vix = market.get("vix", {})
    return [
        {"label": "SPY (week)", "value": f"{spy.get('price', 'N/A')}", "change": spy.get("week_pct")},
        {"label": "VIX", "value": f"{vix.get('price', 'N/A')}", "change": None},
        {"label": "FED FUNDS", "value": f"{macro.get('fed_funds_rate', 'N/A')}%", "change": None},
        {"label": "10yr YIELD", "value": f"{macro.get('10yr_treasury', 'N/A')}%", "change": None},
    ]


def _get_eval_summary() -> dict | None:
    """Compute agent performance stats from eval_results table."""
    with get_connection() as conn:
        rows = [dict(r) for r in conn.execute("SELECT * FROM eval_results").fetchall()]
    if not rows:
        return None

    total = len(rows)
    correct = sum(1 for r in rows if r["direction_correct"])
    accuracy = round(correct / total * 100) if total else 0

    alphas = [r["alpha_pct"] for r in rows if r.get("alpha_pct") is not None]
    avg_alpha = round(sum(alphas) / len(alphas), 2) if alphas else 0.0

    high_rows = [r for r in rows if r["conviction"] == "high"]
    high_correct = sum(1 for r in high_rows if r["direction_correct"])
    high_accuracy = round(high_correct / len(high_rows) * 100) if high_rows else 0

    accuracy_chart = charts.recommendation_accuracy(rows)

    return {
        "total": total,
        "accuracy_pct": accuracy,
        "avg_alpha": avg_alpha,
        "high_conv_total": len(high_rows),
        "high_conv_accuracy_pct": high_accuracy,
        "accuracy_chart": accuracy_chart,
    }


def _portfolio_day_change(holdings: list[dict]) -> float:
    """Weighted average day change across holdings."""
    total_weight = sum(h["portfolio_weight_pct"] for h in holdings)
    if not total_weight:
        return 0.0
    return sum(h.get("day_change_pct", 0) * h["portfolio_weight_pct"] for h in holdings) / total_weight


# ── Email sending ─────────────────────────────────────────────────────────────

def _send_email(subject: str, html_body: str, image_parts: dict[str, bytes]) -> bool:
    """
    Send via Gmail SMTP using CID image attachments (not base64 inline).
    image_parts: { cid_name: png_bytes } — referenced as cid:cid_name in the HTML.
    """
    gmail_address = os.getenv("GMAIL_ADDRESS")
    app_password = os.getenv("GMAIL_APP_PASSWORD")
    to_email = os.environ["REPORT_TO_EMAIL"]

    if not gmail_address or not app_password:
        print("  Gmail not configured — saving HTML to disk instead.")
        _save_html_to_disk(html_body, subject)
        return False

    try:
        # multipart/related wraps HTML + inline images
        msg_root = MIMEMultipart("related")
        msg_root["Subject"] = subject
        msg_root["From"] = f"Stock Report Agent <{gmail_address}>"
        msg_root["To"] = to_email

        msg_root.attach(MIMEText(html_body, "html", "utf-8"))

        for cid, png_bytes in image_parts.items():
            img = MIMEImage(png_bytes, "png")
            img.add_header("Content-ID", f"<{cid}>")
            img.add_header("Content-Disposition", "inline", filename=f"{cid}.png")
            msg_root.attach(img)

        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(gmail_address, app_password.replace(" ", ""))
            server.sendmail(gmail_address, to_email, msg_root.as_string())

        print(f"  Email sent to {to_email}")
        return True
    except Exception as e:
        print(f"  Email send failed: {e}")
        _save_html_to_disk(html_body, subject)
        return False


def _save_html_to_disk(html: str, subject: str) -> None:
    """Fallback: save report as HTML file for browser viewing."""
    out_dir = Path(__file__).parent.parent.parent / "reports"
    out_dir.mkdir(exist_ok=True)
    filename = f"report_{date.today().isoformat()}.html"
    path = out_dir / filename
    path.write_text(html, encoding="utf-8")
    print(f"  Report saved to: {path}")


# ── Main entry point ──────────────────────────────────────────────────────────

def run(
    research_package: dict[str, Any],
    recommendations: list[dict[str, Any]],
    opportunities: list[dict[str, Any]] | None = None,
    is_weekly: bool = False,
    send_email: bool = True,
) -> str:
    """
    Assemble and send the report.

    Args:
        research_package: from ResearchAgent.run()
        recommendations:  from AnalystAgent.run()
        is_weekly:        True on Sundays — adds deep dive sections
        send_email:       False = save to disk only (testing)

    Returns the rendered HTML string.
    """
    init_db()

    portfolio = research_package["portfolio"]
    ticker_data = research_package.get("ticker_data", {})
    market = research_package.get("market", {})
    macro = research_package.get("macro", {})
    priority = research_package.get("priority", [])

    holdings = portfolio["holdings"]
    day_change = _portfolio_day_change(holdings)

    # ── Charts — generate bytes (for CID email) and b64 (for disk HTML) ────
    print("  Generating charts...")
    chart_bytes: dict[str, bytes] = {}
    chart_b64:   dict[str, str]   = {}

    def _gen_chart(name: str, b64: str) -> None:
        chart_b64[name] = b64
        chart_bytes[name] = base64.b64decode(b64)

    _gen_chart("portfolio_vs_spy", charts.portfolio_vs_spy(holdings, portfolio["total_value"]))
    _gen_chart("top_movers",       charts.top_movers_bar(holdings))

    # ── Report data assembly ───────────────────────────────────────────────
    active_recs = _get_active_recommendations()
    entry_opps  = opportunities if opportunities is not None else _get_entry_opportunities()
    news_items = _get_top_news(ticker_data, priority)
    market_context = _get_market_context(market, macro)
    eval_summary = _get_eval_summary()
    try:
        paper = paper_portfolio.get_summary()
    except Exception:
        paper = None

    if eval_summary and eval_summary.get("accuracy_chart"):
        # pop the b64 so the template flag reflects a chart that is actually
        # attached AND referenced — an attached-but-unreferenced CID image
        # shows up in Gmail as a bare attachment
        _gen_chart("accuracy", eval_summary.pop("accuracy_chart"))
        eval_summary["has_chart"] = True

    # ── Weekly extras ──────────────────────────────────────────────────────
    weekly_data = {}
    if is_weekly:
        print("  Generating weekly sections...")
        weekly_data["full_analysis"] = recommendations[:10]
        weekly_data["macro_narrative"] = _write_macro_narrative(macro, market)
        sector_b64 = charts.sector_allocation_pie(holdings)
        _gen_chart("sector", sector_b64)
        weekly_data["has_sector_chart"] = True
        lessons = eval_agent.get_latest_lessons(n=1)
        # Lessons are stored as markdown; strip bold markers for the HTML email
        weekly_data["lessons"] = lessons[0].replace("**", "") if lessons else ""

    # ── Render template ────────────────────────────────────────────────────
    env = Environment(loader=FileSystemLoader(str(TEMPLATE_DIR)))
    template = env.get_template("report.html")

    today = date.today()
    is_weekend = today.weekday() >= 5
    market_status = "Markets Closed" if is_weekend else "Pre-Market" if datetime.now().hour < 9 else "Market Hours"

    report_date_str = today.strftime("%A, %B %d, %Y")
    subject = (
        f"Weekly Deep Dive — {today.strftime('%b %d')}"
        if is_weekly
        else f"Daily Brief — {today.strftime('%b %d')}"
    )

    portfolio_ctx = {
        "total_value": portfolio["total_value"],
        "buying_power": portfolio["buying_power"],
        "day_change_pct": day_change,
        "holdings": holdings,
    }

    def _render(use_cid: bool) -> str:
        if use_cid:
            src = {name: f"cid:{name}" for name in chart_bytes}
        else:
            src = {name: f"data:image/png;base64,{b64}" for name, b64 in chart_b64.items()}
        return template.render(
            subject=subject,
            report_title=subject,
            report_date=report_date_str,
            market_status=market_status,
            portfolio=portfolio_ctx,
            chart_src=src,
            recommendations=active_recs,
            entry_opportunities=entry_opps,
            news_items=news_items,
            market_context=market_context,
            eval_summary=eval_summary,
            paper=paper,
            is_weekly=is_weekly,
            weekly=weekly_data,
        )

    # ── Send ───────────────────────────────────────────────────────────────
    if send_email:
        html = _render(use_cid=True)
        _send_email(subject, html, chart_bytes)
    else:
        html = _render(use_cid=False)
        _save_html_to_disk(html, subject)

    return html
