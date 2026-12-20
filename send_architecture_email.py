#!/usr/bin/env python3
"""Send a full architecture + roadmap overview of the Stock Report Agent system."""

import os
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from src.db.schema import get_connection, init_db
init_db()

# ── Pull live stats ───────────────────────────────────────────────────────────
with get_connection() as conn:
    total_recs   = conn.execute("SELECT COUNT(*) FROM recommendations").fetchone()[0]
    open_recs    = conn.execute("SELECT COUNT(*) FROM recommendations WHERE closed_at IS NULL").fetchone()[0]
    discovery_ct = conn.execute("SELECT COUNT(*) FROM recommendations WHERE portfolio_weight_pct IS NULL AND closed_at IS NULL").fetchone()[0]
    eval_rows    = conn.execute("SELECT COUNT(*) FROM eval_results").fetchone()[0]
    beliefs      = conn.execute("SELECT COUNT(*) FROM belief_registry WHERE status='active'").fetchone()[0]
    rounds       = conn.execute("SELECT COUNT(*) FROM improvement_rounds").fetchone()[0]
    watchlist_ct = conn.execute("SELECT COUNT(*) FROM watchlist_tickers WHERE active=1").fetchone()[0]
    sector_ct    = conn.execute("SELECT COUNT(DISTINCT sector) FROM watchlist_tickers WHERE active=1").fetchone()[0]
    lessons_ct   = conn.execute("SELECT COUNT(*) FROM eval_lessons").fetchone()[0]

    bt_total   = conn.execute("SELECT COUNT(*) FROM backtest_predictions WHERE direction_correct IS NOT NULL").fetchone()[0]
    bt_correct = conn.execute("SELECT COUNT(*) FROM backtest_predictions WHERE direction_correct=1").fetchone()[0]
    bt_alphas  = [r[0] for r in conn.execute("SELECT alpha_pct FROM backtest_predictions WHERE alpha_pct IS NOT NULL").fetchall()]
    bt_sectors = conn.execute(
        "SELECT sector, COUNT(*), ROUND(AVG(alpha_pct),1), ROUND(AVG(CASE WHEN direction_correct=1 THEN 1.0 ELSE 0.0 END)*100,0) "
        "FROM backtest_predictions WHERE alpha_pct IS NOT NULL AND sector IS NOT NULL "
        "GROUP BY sector ORDER BY AVG(alpha_pct) DESC"
    ).fetchall()
    bt_by_conv = conn.execute(
        "SELECT conviction, COUNT(*), ROUND(AVG(CASE WHEN direction_correct=1 THEN 1.0 ELSE 0.0 END)*100,0), ROUND(AVG(alpha_pct),1) "
        "FROM backtest_predictions WHERE direction_correct IS NOT NULL GROUP BY conviction"
    ).fetchall()
    belief_rows = conn.execute(
        "SELECT belief_id, statement, confidence, category FROM belief_registry WHERE status='active' ORDER BY confidence DESC LIMIT 5"
    ).fetchall()
    wl_rows = conn.execute(
        "SELECT ticker, sector FROM watchlist_tickers WHERE active=1 ORDER BY sector, ticker"
    ).fetchall()

bt_avg_alpha = round(sum(bt_alphas) / len(bt_alphas), 1) if bt_alphas else 0
bt_beat_spy  = round(sum(1 for a in bt_alphas if a > 0) / len(bt_alphas) * 100, 1) if bt_alphas else 0
bt_accuracy  = round(bt_correct / bt_total * 100, 1) if bt_total else 0

# Watchlist by sector
wl_by_sector: dict[str, list[str]] = {}
for r in wl_rows:
    wl_by_sector.setdefault(r[1], []).append(r[0])

# Sector stats rows HTML
def sector_row(label, n, alpha, acc, color):
    arrow = "+" if alpha >= 0 else ""
    return f"""
    <tr style="border-bottom:1px solid #1a1d27;">
      <td style="padding:9px 0;font-size:12px;font-weight:600;color:#e8eaf0;">{label}</td>
      <td style="padding:9px 0;font-size:12px;color:#8b8fa8;text-align:center;">{n}</td>
      <td style="padding:9px 0;font-size:13px;font-weight:700;color:{color};text-align:right;">{arrow}{alpha}%</td>
      <td style="padding:9px 0;font-size:12px;color:#c8cadb;text-align:right;">{int(acc)}%</td>
    </tr>"""

sector_rows_html = ""
for row in bt_sectors:
    sector, n, alpha, acc = row[0], row[1], row[2], row[3]
    color = "#00d4aa" if (alpha or 0) >= 0 else "#ff5c5c"
    sector_rows_html += sector_row(sector.title(), n, alpha or 0, acc or 0, color)

# Conviction table rows
conv_rows_html = ""
for row in bt_by_conv:
    conv, n, acc, alpha = row[0], row[1], row[2], row[3]
    alpha_color = "#00d4aa" if (alpha or 0) >= 0 else "#ff5c5c"
    badge_style = {
        "high":   "background:#0d3320;color:#00d4aa",
        "medium": "background:#1a2035;color:#4c9eff",
        "low":    "background:#2d2510;color:#ffd166",
    }.get(conv, "background:#1a2035;color:#8b8fa8")
    conv_rows_html += f"""
    <tr style="border-bottom:1px solid #1a1d27;">
      <td style="padding:9px 0;"><span style="font-size:10px;font-weight:700;padding:2px 8px;border-radius:4px;{badge_style}">{conv.upper()}</span></td>
      <td style="padding:9px 0;font-size:12px;color:#8b8fa8;text-align:center;">{n}</td>
      <td style="padding:9px 0;font-size:12px;color:#c8cadb;text-align:center;">{int(acc or 0)}%</td>
      <td style="padding:9px 0;font-size:13px;font-weight:700;color:{("#00d4aa" if (alpha or 0) >= 0 else "#ff5c5c")};text-align:right;">{("+" if (alpha or 0) >= 0 else "")}{alpha}%</td>
    </tr>"""

# Belief cards
belief_cards_html = ""
for row in belief_rows:
    bid, statement, conf, cat = row[0], row[1], row[2], row[3]
    conf_pct = int(round(conf * 100))
    conf_color = "#00d4aa" if conf >= 0.65 else "#ffd166" if conf >= 0.45 else "#ff5c5c"
    belief_cards_html += f"""
    <tr><td style="padding:0 0 10px 0;">
      <table width="100%" cellpadding="0" cellspacing="0" style="background:#13151f;border:1px solid #1e2235;border-left:3px solid {conf_color};border-radius:0 6px 6px 0;">
        <tr><td style="padding:10px 14px;">
          <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
            <span style="font-size:10px;color:{conf_color};font-weight:700;letter-spacing:1px;">{bid}</span>
            <span style="font-size:10px;color:#8b8fa8;float:right;">conf {conf_pct}% &nbsp;·&nbsp; {cat}</span>
          </div>
          <div style="font-size:11px;color:#c8cadb;line-height:1.6;">{statement[:180]}{'...' if len(statement) > 180 else ''}</div>
        </td></tr>
      </table>
    </td></tr>"""

# Watchlist sector chips
watchlist_chips = ""
sector_colors = {
    "quantum":    "#7c5cbf",
    "ai":         "#4c9eff",
    "data_center":"#00d4aa",
    "minerals":   "#ffd166",
    "robotics":   "#ff7f50",
}
for sector, tickers in sorted(wl_by_sector.items()):
    color = sector_colors.get(sector, "#8b8fa8")
    chips = " ".join(
        f'<span style="font-size:10px;background:#1a1d27;color:#c8cadb;border-radius:4px;padding:2px 8px;margin:2px 3px 2px 0;display:inline-block;">{t}</span>'
        for t in tickers
    )
    watchlist_chips += f"""
    <tr><td style="padding:0 0 10px 0;">
      <div style="font-size:10px;color:{color};font-weight:700;letter-spacing:1.5px;text-transform:uppercase;margin-bottom:6px;">{sector.replace('_',' ').title()}</div>
      <div>{chips}</div>
    </td></tr>"""

# ── HTML ──────────────────────────────────────────────────────────────────────

def agent_card(name, schedule, role, detail, accent):
    return f"""
    <table width="100%" cellpadding="0" cellspacing="0" style="background:#13151f;border:1px solid #1e2235;border-top:3px solid {accent};border-radius:0 0 8px 8px;margin-bottom:12px;">
      <tr><td style="padding:16px 18px;">
        <div style="margin-bottom:4px;">
          <span style="font-size:14px;font-weight:700;color:#e8eaf0;">{name}</span>
          <span style="font-size:9px;background:#1a1d27;color:#8b8fa8;border-radius:3px;padding:2px 7px;margin-left:8px;">{schedule}</span>
        </div>
        <div style="font-size:12px;color:#4c9eff;font-weight:600;margin-bottom:6px;">{role}</div>
        <div style="font-size:12px;color:#9fa3b8;line-height:1.7;">{detail}</div>
      </td></tr>
    </table>"""

def pipeline_step(num, title, detail, accent, is_last=False):
    connector = "" if is_last else f'<tr><td style="padding:0 0 0 19px;"><div style="width:2px;height:16px;background:{accent};opacity:0.4;"></div></td></tr>'
    return f"""
    <tr><td style="padding:0 0 4px 0;">
      <table width="100%" cellpadding="0" cellspacing="0">
        <tr>
          <td style="width:40px;vertical-align:top;padding-top:2px;">
            <div style="width:32px;height:32px;border-radius:50%;background:{accent};display:flex;align-items:center;justify-content:center;font-size:13px;font-weight:700;color:#0a0c12;text-align:center;line-height:32px;">{num}</div>
          </td>
          <td style="vertical-align:top;padding-left:10px;">
            <div style="font-size:13px;font-weight:600;color:#e8eaf0;margin-bottom:3px;">{title}</div>
            <div style="font-size:11px;color:#8b8fa8;line-height:1.6;">{detail}</div>
          </td>
        </tr>
      </table>
    </td></tr>
    {connector}"""

def roadmap_card(phase, title, items, accent, status):
    status_style = {
        "done":    "background:#0d3320;color:#00d4aa",
        "next":    "background:#1a2035;color:#4c9eff",
        "future":  "background:#2d2510;color:#ffd166",
    }.get(status, "")
    items_html = "".join(
        f'<li style="margin-bottom:5px;color:#9fa3b8;">{item}</li>'
        for item in items
    )
    return f"""
    <table width="100%" cellpadding="0" cellspacing="0" style="background:#13151f;border:1px solid #1e2235;border-top:3px solid {accent};border-radius:0 0 8px 8px;margin-bottom:12px;">
      <tr><td style="padding:16px 18px;">
        <div style="margin-bottom:8px;">
          <span style="font-size:13px;font-weight:700;color:#e8eaf0;">{phase}: {title}</span>
          <span style="font-size:9px;{status_style};border-radius:3px;padding:2px 8px;margin-left:8px;font-weight:700;">{status.upper()}</span>
        </div>
        <ul style="margin:0;padding-left:18px;font-size:12px;line-height:1.8;">
          {items_html}
        </ul>
      </td></tr>
    </table>"""

html = f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>Stock Report Agent — System Overview</title>
</head>
<body style="margin:0;padding:0;background-color:#0a0c12;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;">
<table width="100%" cellpadding="0" cellspacing="0" style="background:#0a0c12;padding:24px 0;">
<tr><td align="center">
<table width="660" cellpadding="0" cellspacing="0" style="max-width:660px;width:100%;">

  <!-- HEADER -->
  <tr><td style="background:linear-gradient(135deg,#1a1d27 0%,#0f1117 100%);border-radius:12px 12px 0 0;padding:36px 36px 28px;border-bottom:2px solid #4c9eff;">
    <div style="font-size:11px;letter-spacing:2px;text-transform:uppercase;color:#4c9eff;margin-bottom:10px;font-weight:600;">SYSTEM ARCHITECTURE</div>
    <div style="font-size:26px;font-weight:800;color:#e8eaf0;line-height:1.2;margin-bottom:10px;">Stock Report Agent</div>
    <div style="font-size:14px;color:#9fa3b8;line-height:1.7;max-width:520px;">
      A multi-agent AI system that monitors your portfolio daily, discovers new entry opportunities, and rewrites its own reasoning based on what actually worked — all running autonomously on a schedule.
    </div>
    <table style="margin-top:24px;" cellpadding="0" cellspacing="0">
      <tr>
        <td style="padding-right:20px;text-align:center;">
          <div style="font-size:28px;font-weight:800;color:#4c9eff;">{total_recs}</div>
          <div style="font-size:10px;color:#8b8fa8;letter-spacing:1px;text-transform:uppercase;">Recommendations</div>
        </td>
        <td style="padding-right:20px;text-align:center;">
          <div style="font-size:28px;font-weight:800;color:#00d4aa;">{bt_total}</div>
          <div style="font-size:10px;color:#8b8fa8;letter-spacing:1px;text-transform:uppercase;">Backtested</div>
        </td>
        <td style="padding-right:20px;text-align:center;">
          <div style="font-size:28px;font-weight:800;color:#ffd166;">{watchlist_ct}</div>
          <div style="font-size:10px;color:#8b8fa8;letter-spacing:1px;text-transform:uppercase;">Watchlist Tickers</div>
        </td>
        <td style="text-align:center;">
          <div style="font-size:28px;font-weight:800;color:#7c5cbf;">{beliefs}</div>
          <div style="font-size:10px;color:#8b8fa8;letter-spacing:1px;text-transform:uppercase;">Active Beliefs</div>
        </td>
      </tr>
    </table>
  </td></tr>

  <!-- WHAT IS THIS -->
  <tr><td style="background:#0f1117;padding:28px 36px;border-left:1px solid #1a1d27;border-right:1px solid #1a1d27;">
    <div style="font-size:11px;letter-spacing:1.5px;text-transform:uppercase;color:#4c9eff;font-weight:600;margin-bottom:14px;">What We Built</div>
    <div style="font-size:13px;color:#c8cadb;line-height:1.9;">
      Most stock tracking tools give you a dashboard. This system gives you a team of AI analysts that run on a schedule, argue with each other, score their own track record, and update their reasoning when they get things wrong.
    </div>
    <div style="font-size:13px;color:#c8cadb;line-height:1.9;margin-top:10px;">
      There are <strong style="color:#e8eaf0;">11 specialized agents</strong> across two main pipelines: a <strong style="color:#4c9eff;">daily operations loop</strong> that runs every morning and generates actionable recommendations, and a <strong style="color:#7c5cbf;">self-improvement loop</strong> that runs on a longer cycle, backtests historical predictions, finds systematic errors, and injects corrected reasoning back into the analyst.
    </div>
  </td></tr>

  <!-- AGENT ROSTER -->
  <tr><td style="background:#0f1117;padding:0 36px 24px;border-left:1px solid #1a1d27;border-right:1px solid #1a1d27;">
    <div style="border-top:1px solid #1e2235;padding-top:24px;margin-bottom:18px;">
      <div style="font-size:11px;letter-spacing:1.5px;text-transform:uppercase;color:#4c9eff;font-weight:600;margin-bottom:4px;">The Agent Team</div>
      <div style="font-size:11px;color:#8b8fa8;">11 agents, each with a single responsibility</div>
    </div>

    <div style="font-size:10px;letter-spacing:1.5px;text-transform:uppercase;color:#00d4aa;font-weight:600;margin-bottom:10px;">DAILY OPERATIONS PIPELINE</div>

    {agent_card("ResearchAgent", "Every run", "Data fetcher — the eyes of the system",
      "Pulls live portfolio data from Public.com, fetches Finnhub fundamentals + quotes + news + EPS surprises for every holding, grabs sector ETF performance, VIX, macro data from FRED, and bulk-downloads price history for 23 watchlist tickers. Scores all watchlist candidates by signal strength and picks the top 8 for full evaluation. Returns one unified research package.",
      "#4c9eff")}

    {agent_card("AnalystAgent", "Every run", "The expert brain — generates actionable recommendations",
      "For each holding and each top watchlist candidate, runs a three-phase structured reasoning chain: bull case, bear case, synthesis. Applies 7 academic strategy frameworks (Jegadeesh & Titman momentum, De Bondt & Thaler mean reversion, George & Hwang 52-week high, Ball & Brown PEAD, Dechow et al. short interest, analyst revision momentum, Novy-Marx quality factor) with VIX-conditional strategy weights. Writes recommendations to SQLite. Learns from EvalAgent lessons.",
      "#00d4aa")}

    {agent_card("SectorScoutAgent", "Weekly (Sun 8pm)", "Curates the entry opportunity watchlist",
      "Every Sunday, reviews sector ETF performance and macro conditions, runs one LLM call to decide which 4–6 sectors have the best entry setup, and updates the watchlist_tickers table in the DB. The daily agent reads from this table — it never uses a hardcoded list. Over time, the scout rotates sectors in and out as macro conditions change (e.g., rotating from minerals to semiconductors when rate expectations shift).",
      "#ffd166")}

    {agent_card("ReportAgent", "Every run", "Assembles and sends the email",
      "Pulls active holding recommendations, open discovery picks, top news, market context, and agent performance stats. Generates 2–4 matplotlib charts (portfolio vs SPY, top movers, sector allocation, accuracy trends). Renders a Jinja2 HTML template and sends via Gmail SMTP. Two modes: daily brief (concise, holdings + entry opportunities) and weekly deep dive (adds full bull/bear analysis, macro narrative, EvalAgent lessons).",
      "#7c5cbf")}

    {agent_card("EvalAgent", "Weekdays 4:30pm ET", "Closes predictions and scores accuracy",
      "At market close, checks every open recommendation whose predicted horizon has been reached. Fetches the current exit price, computes actual return, compares to SPY over the same period to calculate alpha. Scores direction accuracy and conviction calibration. Writes a post-mortem summary per recommendation and rolls up a 'lessons learned' text that gets injected into AnalystAgent's context on the next run.",
      "#ff7f50")}

    <div style="font-size:10px;letter-spacing:1.5px;text-transform:uppercase;color:#7c5cbf;font-weight:600;margin:20px 0 10px;">SELF-IMPROVEMENT PIPELINE</div>

    {agent_card("BacktestPredictor", "On demand / cron", "Generates historical 'what would the agent have predicted' simulations",
      "Replays the past 60 days of market data with strict no-lookahead rules: each prediction only sees data available as of that exact date. Covers both portfolio holdings and all 23 watchlist tickers across weekly snapshots. Has generated {bt_total} predictions so far. Uses the same AnalystAgent prompts, so improvements to the live agent automatically improve backtest quality too.",
      "#ff5c5c")}

    {agent_card("CheckerAgent", "Runs after BacktestPredictor", "Verifies prediction accuracy against actual prices",
      "For each backtest prediction, fetches the actual price at the predicted horizon date and computes direction accuracy, % return, and alpha vs SPY. Writes scored results back to backtest_predictions. This is the ground truth the MetaCritic reads — no self-reporting, the market is the judge.",
      "#ff7f50")}

    {agent_card("MetaCriticAgent", "improve.py trigger", "Finds systematic errors across all evaluated predictions",
      "Reads all scored predictions (backtest + real eval results), builds aggregated stats by sector, conviction level, action type, and ticker. Samples worst-alpha and best-alpha predictions with their full bull/bear reasoning. Runs a deep audit LLM call to identify 5–8 specific improvement suggestions — each with evidence, expected impact, and verbatim rule text ready to inject into the system prompt.",
      "#4c9eff")}

    {agent_card("ImprovementValidatorAgent", "improve.py trigger", "Prevents bad suggestions from entering the belief registry",
      "Reviews each MetaCritic suggestion against the existing belief registry and backtest evidence. Rejects proposals with fewer than 15 supporting data points, anything that contradicts a high-confidence belief, and suggestions that duplicate what's already captured. Adds a validation verdict and confidence estimate to each proposal before it reaches the Archivist.",
      "#00d4aa")}

    {agent_card("ArchivistAgent", "improve.py trigger", "Maintains the long-term belief registry",
      "Converts validated improvements into structured beliefs with confidence scores. Tracks how many times each belief gets confirmed (+0.06 confidence) or refuted (-0.12) across future improvement rounds. Auto-retires beliefs that fall below 0.15 confidence. The belief registry is what makes the system accumulate knowledge over time rather than starting fresh each cycle.",
      "#ffd166")}

    {agent_card("LessonInjector", "improve.py trigger", "Bridges the improvement loop back to the live agent",
      "Synthesizes the latest validated improvements into plain-language 'lessons learned' that get written to eval_lessons. The AnalystAgent reads the most recent lessons at the start of every run — no code changes needed to apply a new belief, it flows through the lesson text automatically.",
      "#7c5cbf")}
  </td></tr>

  <!-- DAILY PIPELINE FLOW -->
  <tr><td style="background:#0f1117;padding:0 36px 28px;border-left:1px solid #1a1d27;border-right:1px solid #1a1d27;">
    <div style="border-top:1px solid #1e2235;padding-top:24px;margin-bottom:18px;">
      <div style="font-size:11px;letter-spacing:1.5px;text-transform:uppercase;color:#4c9eff;font-weight:600;margin-bottom:4px;">Daily Pipeline — What Happens at 7am</div>
      <div style="font-size:11px;color:#8b8fa8;">Mon–Fri, fully automated</div>
    </div>
    <table width="100%" cellpadding="0" cellspacing="0">
      {pipeline_step("1","ResearchAgent fetches everything","Portfolio from Public.com + Finnhub data for all 13 holdings + sector ETF performance + macro indicators + bulk yfinance price download for 23 watchlist tickers.","#4c9eff")}
      {pipeline_step("2","Watchlist candidates scored","All 23 watchlist tickers scored by signal strength (momentum, 52w proximity, short interest). Top 8 selected for full Finnhub fetch — saves ~75% of API calls.","#4c9eff")}
      {pipeline_step("3","LLM prioritization","Lightweight Claude call ranks portfolio holdings by urgency (upcoming earnings, big moves, concentration risk). Skips tickers with fresh open recommendations.","#4c9eff")}
      {pipeline_step("4","AnalystAgent analyzes holdings","For each urgent holding: builds full context block with 15+ data fields, runs bull/bear/synthesis reasoning chain, writes recommendation to SQLite with full context snapshot.","#00d4aa")}
      {pipeline_step("5","Discovery analysis — entry opportunities","For top 6 watchlist candidates: runs analyst with entry-framing prompt ('should we BUY now or WATCH?'). Writes discovery picks to recommendations table (flagged separately from holdings).","#00d4aa")}
      {pipeline_step("6","ReportAgent assembles and sends","Generates charts, renders HTML template with portfolio snapshot + holding recs + entry opportunities + news + market context + agent performance stats. Sends via Gmail.","#7c5cbf",is_last=True)}
    </table>
  </td></tr>

  <!-- SELF-LEARNING LOOP -->
  <tr><td style="background:#0f1117;padding:0 36px 28px;border-left:1px solid #1a1d27;border-right:1px solid #1a1d27;">
    <div style="border-top:1px solid #1e2235;padding-top:24px;margin-bottom:18px;">
      <div style="font-size:11px;letter-spacing:1.5px;text-transform:uppercase;color:#7c5cbf;font-weight:600;margin-bottom:4px;">The Self-Improvement Loop</div>
      <div style="font-size:11px;color:#8b8fa8;">How the agent gets smarter over time</div>
    </div>
    <table width="100%" cellpadding="0" cellspacing="0">
      {pipeline_step("1","EvalAgent closes predictions daily","Every day at 4:30pm, checks which recommendations have reached their predicted horizon. Fetches exit price, computes return and alpha vs SPY, writes post-mortem.","#ff7f50")}
      {pipeline_step("2","Lessons injected immediately","EvalAgent summarizes key patterns into plain-language lessons. AnalystAgent reads these at the start of every run — the live agent improves continuously without waiting for a full improvement cycle.","#ff7f50")}
      {pipeline_step("3","improve.py runs on a trigger","When enough real predictions have closed (target: 15+), a cron job triggers the full improvement pipeline. Also runs manually after backtest sessions.","#ff5c5c")}
      {pipeline_step("4","MetaCritic analyzes patterns","Reads all {bt_total} backtest predictions + real eval results. Identifies systematic biases: over-bullish sectors, miscalibrated conviction levels, signals that underperform. Generates 5–8 specific, evidence-backed improvement proposals.","#ff5c5c")}
      {pipeline_step("5","Validator filters proposals","Rejects any suggestion with fewer than 15 data points, anything contradicting high-confidence beliefs, and anything already captured. Prevents garbage from entering the belief registry.","#4c9eff")}
      {pipeline_step("6","Archivist writes beliefs","Validated proposals become BELIEF_NNN entries with confidence 0.50. Each future improvement round tests these beliefs and adjusts confidence up or down based on new evidence.","#ffd166")}
      {pipeline_step("7","Loop closes back to AnalystAgent","Beliefs get synthesized into lessons. AnalystAgent reads lessons. The same backtest infrastructure that found the error now measures whether the fix worked.","#7c5cbf",is_last=True)}
    </table>
    <div style="background:#13151f;border:1px solid #2a2035;border-left:3px solid #7c5cbf;border-radius:0 6px 6px 0;padding:14px 16px;margin-top:16px;">
      <div style="font-size:11px;color:#7c5cbf;font-weight:600;letter-spacing:1px;margin-bottom:6px;">WHY THIS MATTERS</div>
      <div style="font-size:12px;color:#c8cadb;line-height:1.7;">Standard AI tools use the same prompts forever. This system has a memory: it knows that high-conviction calls have historically underperformed medium-conviction ones ({int([r[3] for r in bt_by_conv if r[0]=="high"][0] or 0) if bt_by_conv else 0}% vs {int([r[3] for r in bt_by_conv if r[0]=="medium"][0] or 0) if bt_by_conv else 0}% avg alpha in the backtest), and it will adjust accordingly. Every improvement round makes the belief registry richer, and the analyst harder to fool.</div>
    </div>
  </td></tr>

  <!-- BACKTEST RESULTS -->
  <tr><td style="background:#0f1117;padding:0 36px 28px;border-left:1px solid #1a1d27;border-right:1px solid #1a1d27;">
    <div style="border-top:1px solid #1e2235;padding-top:24px;margin-bottom:18px;">
      <div style="font-size:11px;letter-spacing:1.5px;text-transform:uppercase;color:#00d4aa;font-weight:600;margin-bottom:4px;">Backtest Results — 60-Day Historical Simulation</div>
      <div style="font-size:11px;color:#8b8fa8;">{bt_total} predictions scored across portfolio holdings + 5 sector watchlists</div>
    </div>

    <!-- Stat cards -->
    <table width="100%" cellpadding="0" cellspacing="0" style="margin-bottom:20px;">
      <tr>
        <td width="25%" style="padding:0 6px 0 0;text-align:center;">
          <div style="background:#13151f;border:1px solid #1e2235;border-radius:8px;padding:14px 8px;">
            <div style="font-size:10px;color:#8b8fa8;margin-bottom:5px;letter-spacing:1px;">DIRECTION ACCURACY</div>
            <div style="font-size:24px;font-weight:800;color:#e8eaf0;">{bt_accuracy}%</div>
            <div style="font-size:10px;color:#8b8fa8;margin-top:3px;">{bt_total} predictions</div>
          </div>
        </td>
        <td width="25%" style="padding:0 6px;text-align:center;">
          <div style="background:#13151f;border:1px solid #1e2235;border-radius:8px;padding:14px 8px;">
            <div style="font-size:10px;color:#8b8fa8;margin-bottom:5px;letter-spacing:1px;">AVG ALPHA VS SPY</div>
            <div style="font-size:24px;font-weight:800;color:{'#00d4aa' if bt_avg_alpha >= 0 else '#ff5c5c'};">{'+' if bt_avg_alpha >= 0 else ''}{bt_avg_alpha}%</div>
            <div style="font-size:10px;color:#8b8fa8;margin-top:3px;">per prediction</div>
          </div>
        </td>
        <td width="25%" style="padding:0 6px;text-align:center;">
          <div style="background:#13151f;border:1px solid #1e2235;border-radius:8px;padding:14px 8px;">
            <div style="font-size:10px;color:#8b8fa8;margin-bottom:5px;letter-spacing:1px;">BEAT SPY RATE</div>
            <div style="font-size:24px;font-weight:800;color:{'#00d4aa' if bt_beat_spy >= 50 else '#ff5c5c'};">{bt_beat_spy}%</div>
            <div style="font-size:10px;color:#8b8fa8;margin-top:3px;">of predictions</div>
          </div>
        </td>
        <td width="25%" style="padding:0 0 0 6px;text-align:center;">
          <div style="background:#13151f;border:1px solid #1e2235;border-radius:8px;padding:14px 8px;">
            <div style="font-size:10px;color:#8b8fa8;margin-bottom:5px;letter-spacing:1px;">IMPROVEMENT ROUNDS</div>
            <div style="font-size:24px;font-weight:800;color:#7c5cbf;">{rounds}</div>
            <div style="font-size:10px;color:#8b8fa8;margin-top:3px;">{beliefs} beliefs written</div>
          </div>
        </td>
      </tr>
    </table>

    <!-- Sector performance table -->
    <div style="font-size:10px;letter-spacing:1.5px;text-transform:uppercase;color:#8b8fa8;font-weight:600;margin-bottom:10px;">Alpha by Sector</div>
    <table width="100%" cellpadding="0" cellspacing="0" style="background:#13151f;border:1px solid #1e2235;border-radius:8px;overflow:hidden;margin-bottom:18px;">
      <tr style="background:#1a1d27;border-bottom:1px solid #2a2d3a;">
        <td style="padding:8px 14px;font-size:10px;color:#8b8fa8;letter-spacing:1px;">SECTOR</td>
        <td style="padding:8px 14px;font-size:10px;color:#8b8fa8;letter-spacing:1px;text-align:center;">PREDS</td>
        <td style="padding:8px 14px;font-size:10px;color:#8b8fa8;letter-spacing:1px;text-align:right;">AVG ALPHA</td>
        <td style="padding:8px 14px;font-size:10px;color:#8b8fa8;letter-spacing:1px;text-align:right;">ACCURACY</td>
      </tr>
      <tr><td colspan="4" style="padding:0 14px;">{sector_rows_html}</td></tr>
    </table>

    <!-- Conviction table -->
    <div style="font-size:10px;letter-spacing:1.5px;text-transform:uppercase;color:#8b8fa8;font-weight:600;margin-bottom:10px;">Performance by Conviction Level — Key Insight</div>
    <table width="100%" cellpadding="0" cellspacing="0" style="background:#13151f;border:1px solid #1e2235;border-radius:8px;overflow:hidden;margin-bottom:10px;">
      <tr style="background:#1a1d27;border-bottom:1px solid #2a2d3a;">
        <td style="padding:8px 14px;font-size:10px;color:#8b8fa8;letter-spacing:1px;">CONVICTION</td>
        <td style="padding:8px 14px;font-size:10px;color:#8b8fa8;letter-spacing:1px;text-align:center;">N</td>
        <td style="padding:8px 14px;font-size:10px;color:#8b8fa8;letter-spacing:1px;text-align:center;">ACCURACY</td>
        <td style="padding:8px 14px;font-size:10px;color:#8b8fa8;letter-spacing:1px;text-align:right;">AVG ALPHA</td>
      </tr>
      <tr><td colspan="4" style="padding:0 14px;">{conv_rows_html}</td></tr>
    </table>
    <div style="font-size:11px;color:#8b8fa8;font-style:italic;line-height:1.6;padding:0 2px;">
      The backtest revealed that HIGH conviction calls actually underperformed MEDIUM conviction calls on alpha. This is the kind of systematic miscalibration the MetaCritic was designed to catch. BELIEF_001–005 all trace back to patterns found in this data.
    </div>
  </td></tr>

  <!-- ACTIVE BELIEF REGISTRY -->
  <tr><td style="background:#0f1117;padding:0 36px 28px;border-left:1px solid #1a1d27;border-right:1px solid #1a1d27;">
    <div style="border-top:1px solid #1e2235;padding-top:24px;margin-bottom:18px;">
      <div style="font-size:11px;letter-spacing:1.5px;text-transform:uppercase;color:#7c5cbf;font-weight:600;margin-bottom:4px;">Active Belief Registry</div>
      <div style="font-size:11px;color:#8b8fa8;">{beliefs} active beliefs · {rounds} improvement round · confidence updates with each new cycle</div>
    </div>
    <table width="100%" cellpadding="0" cellspacing="0">
      {belief_cards_html}
    </table>
  </td></tr>

  <!-- WATCHLIST -->
  <tr><td style="background:#0f1117;padding:0 36px 28px;border-left:1px solid #1a1d27;border-right:1px solid #1a1d27;">
    <div style="border-top:1px solid #1e2235;padding-top:24px;margin-bottom:18px;">
      <div style="font-size:11px;letter-spacing:1.5px;text-transform:uppercase;color:#ffd166;font-weight:600;margin-bottom:4px;">Current Sector Watchlist</div>
      <div style="font-size:11px;color:#8b8fa8;">{watchlist_ct} tickers across {sector_ct} sectors — SectorScout refreshes this weekly based on ETF momentum</div>
    </div>
    <table width="100%" cellpadding="0" cellspacing="0">
      {watchlist_chips}
    </table>
  </td></tr>

  <!-- ROADMAP -->
  <tr><td style="background:#0f1117;padding:0 36px 28px;border-left:1px solid #1a1d27;border-right:1px solid #1a1d27;">
    <div style="border-top:1px solid #1e2235;padding-top:24px;margin-bottom:18px;">
      <div style="font-size:11px;letter-spacing:1.5px;text-transform:uppercase;color:#4c9eff;font-weight:600;margin-bottom:4px;">Roadmap</div>
      <div style="font-size:11px;color:#8b8fa8;">What's done, what's next, and what's on the horizon</div>
    </div>

    {roadmap_card("Phase 1", "Core Infrastructure", [
      "Portfolio ingestion from Public.com via MCP",
      "Finnhub data pipeline (quotes, news, fundamentals, earnings, EPS surprises)",
      "AnalystAgent with 7 academic strategy frameworks + regime-conditional weights",
      "EvalAgent: closes predictions, computes alpha vs SPY, injects lessons",
      "Daily brief + weekly deep dive emails with charts",
      "60-day backtest engine with no-lookahead guarantees",
      "MetaCritic + Validator + Archivist self-improvement loop",
      "Belief registry with confidence scoring across improvement rounds",
    ], "#00d4aa", "done")}

    {roadmap_card("Phase 2", "Discovery + Self-Curation (just shipped)", [
      "SectorScout: weekly LLM call refreshes watchlist_tickers DB table based on sector ETF momentum",
      "ResearchAgent: reads from DB, bulk-scores 23 tickers, fetches Finnhub for top 8 only",
      "run_discovery(): entry opportunity analysis with 'potential entry' framing",
      "Entry Opportunities section in daily email with buy/watch signals per candidate",
      "Eval tracking for discovery picks — same accuracy loop as portfolio holdings",
    ], "#4c9eff", "done")}

    {roadmap_card("Phase 3", "Signal Expansion", [
      "SEC filing scanner: 8-K/10-Q summaries via EDGAR API — catch insider language before price moves",
      "Options flow: unusual volume / large block sweeps as directional signal (via Unusual Whales or Tradier)",
      "Earnings call transcript analysis: tone shift detection, guidance language patterns",
      "Short interest change tracking: week-over-week delta more predictive than the level",
      "Remove LTHM (delisted) from watchlist seed, replace with LAC or SQM",
    ], "#ffd166", "next")}

    {roadmap_card("Phase 4", "Multi-Portfolio + Risk Management", [
      "Position sizing recommendations: Kelly criterion with conviction-weighted fractions",
      "Portfolio-level risk: concentration limits, sector correlation, beta-adjusted VaR",
      "Trim triggers: automated alerts when a position hits +40% unrealized or reverses hard",
      "Multi-account support: separate analysis contexts per brokerage",
      "Tax-loss harvesting awareness: flag positions near wash-sale windows",
    ], "#7c5cbf", "future")}

    {roadmap_card("Phase 5", "Autonomous Improvement at Scale", [
      "A/B testing framework: run two system prompts in parallel, let the backtest pick the winner",
      "Regime-specific belief registries: separate confidence scores for bull/bear/high-vol conditions",
      "Paper trading integration: shadow portfolio runs in parallel to validate discovery picks before real money",
      "Multi-agent debate: two AnalystAgents take opposite sides, ReportAgent judges",
    ], "#ff5c5c", "future")}
  </td></tr>

  <!-- FOOTER -->
  <tr><td style="background:#0d0f18;border-radius:0 0 12px 12px;padding:22px 36px;border:1px solid #1a1d27;border-top:1px solid #2a2d3a;">
    <div style="font-size:11px;color:#4a4d60;text-align:center;line-height:1.8;">
      Stock Report Agent &nbsp;·&nbsp; Built with Claude Sonnet 4.6 &nbsp;·&nbsp; Powered by Finnhub, yfinance, FRED, Public.com<br>
      Analysis only — not financial advice &nbsp;·&nbsp; No trades placed automatically
    </div>
  </td></tr>

</table>
</td></tr>
</table>
</body>
</html>"""

# ── Send ──────────────────────────────────────────────────────────────────────

gmail_address = os.getenv("GMAIL_ADDRESS")
app_password  = os.getenv("GMAIL_APP_PASSWORD")
to_email      = os.environ["REPORT_TO_EMAIL"]

if not gmail_address or not app_password:
    out = Path("reports") / "architecture_overview.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"Gmail not configured — saved to {out}")
else:
    msg = MIMEMultipart("alternative")
    msg["Subject"] = "Stock Report Agent — Full System Architecture & Roadmap"
    msg["From"]    = f"Stock Report Agent <{gmail_address}>"
    msg["To"]      = to_email
    msg.attach(MIMEText(html, "html", "utf-8"))

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(gmail_address, app_password.replace(" ", ""))
        server.sendmail(gmail_address, to_email, msg.as_string())

    print(f"Sent to {to_email}")
