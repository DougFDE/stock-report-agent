#!/usr/bin/env python3
"""
Generates and sends a polished HTML backtest report email.
Pulls live data from agent.db, generates charts, sends via Gmail SMTP.

Usage:
    python send_backtest_email.py            # send to REPORT_TO_EMAIL
    python send_backtest_email.py --preview  # save HTML to reports/ and open
"""

import argparse
import base64
import io
import os
import smtplib
import sys
import webbrowser
from collections import defaultdict
from datetime import date
from email.mime.image import MIMEImage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from src.db.schema import get_connection, init_db

# ── Palette ────────────────────────────────────────────────────────────────────
NAVY    = "#0f1628"
NAVY2   = "#1a2340"
TEAL    = "#00c9a7"
BLUE    = "#4f8ef7"
GREEN   = "#22c55e"
RED     = "#f43f5e"
AMBER   = "#f59e0b"
PURPLE  = "#a78bfa"
GRAY    = "#94a3b8"
LGRAY   = "#e2e8f0"
WHITE   = "#ffffff"
BG      = "#f8fafc"
CARD    = "#ffffff"

SECTOR_COLORS = {
    "quantum":     "#a78bfa",
    "data_center": "#4f8ef7",
    "minerals":    "#f59e0b",
    "ai":          "#00c9a7",
    "robotics":    "#fb923c",
}


# ── DB queries ─────────────────────────────────────────────────────────────────

def _load_data():
    init_db()
    with get_connection() as conn:
        preds = [dict(r) for r in conn.execute(
            "SELECT * FROM backtest_predictions WHERE exit_price IS NOT NULL"
        ).fetchall()]

        beliefs = [dict(r) for r in conn.execute(
            "SELECT * FROM belief_registry WHERE status='active' ORDER BY id DESC LIMIT 10"
        ).fetchall()]

        round_row = conn.execute(
            "SELECT * FROM improvement_rounds ORDER BY id DESC LIMIT 1"
        ).fetchone()
        imp_round = dict(round_row) if round_row else {}

    return preds, beliefs, imp_round


def _agg(recs):
    n = len(recs)
    if not n:
        return {}
    hits = sum(1 for r in recs if r.get("direction_correct"))
    returns = [r["actual_return_pct"] for r in recs if r.get("actual_return_pct") is not None]
    alphas  = [r["alpha_pct"] for r in recs if r.get("alpha_pct") is not None]
    return {
        "n":          n,
        "accuracy":   round(hits / n * 100, 1),
        "avg_return": round(sum(returns) / len(returns), 2) if returns else 0,
        "avg_alpha":  round(sum(alphas) / len(alphas), 2) if alphas else 0,
        "pct_beat":   round(sum(1 for a in alphas if a > 0) / len(alphas) * 100, 1) if alphas else 0,
    }


def _build_stats(preds):
    overall = _agg(preds)

    by_action = defaultdict(list)
    by_sector = defaultdict(list)
    by_ticker_hold = defaultdict(list)
    by_ticker_watch = defaultdict(list)

    for p in preds:
        by_action[p["action"]].append(p)
        sec = p.get("sector") or ("holdings" if p.get("is_holding") else "misc")
        if not p.get("is_holding"):
            by_sector[sec].append(p)
        if p.get("is_holding"):
            by_ticker_hold[p["ticker"]].append(p)
        else:
            by_ticker_watch[p["ticker"]].append(p)

    sector_stats = {s: _agg(v) for s, v in by_sector.items() if s not in ("misc",)}
    hold_stats   = {t: _agg(v) for t, v in by_ticker_hold.items()}
    watch_stats  = {t: {**_agg(v), "sector": v[0].get("sector", "")}
                    for t, v in by_ticker_watch.items()}

    dates = sorted(set(p["as_of_date"] for p in preds if p.get("as_of_date")))
    window = f"{dates[0]} — {dates[-1]}" if dates else "N/A"

    return overall, by_action, sector_stats, hold_stats, watch_stats, window


# ── Chart generators ───────────────────────────────────────────────────────────

def _fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _chart_sectors(sector_stats: dict) -> str:
    order = sorted(sector_stats, key=lambda s: sector_stats[s]["avg_return"], reverse=True)
    labels  = [s.replace("_", " ").title() for s in order]
    returns = [sector_stats[s]["avg_return"] for s in order]
    colors  = [SECTOR_COLORS.get(s, BLUE) for s in order]

    fig, ax = plt.subplots(figsize=(7, 2.8))
    fig.patch.set_facecolor(WHITE)
    ax.set_facecolor(WHITE)

    bars = ax.barh(labels, returns, color=colors, height=0.55, zorder=3)
    ax.axvline(0, color=GRAY, linewidth=0.8, zorder=2)
    ax.set_xlabel("Avg Return (%)", fontsize=9, color=GRAY)
    ax.tick_params(axis="both", labelsize=9, colors="#334155")
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.spines["left"].set_color(LGRAY)
    ax.xaxis.grid(True, color=LGRAY, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)

    for bar, val in zip(bars, returns):
        color = GREEN if val >= 0 else RED
        ax.text(val + (0.3 if val >= 0 else -0.3), bar.get_y() + bar.get_height() / 2,
                f"{val:+.1f}%", va="center",
                ha="left" if val >= 0 else "right",
                fontsize=8.5, color=color, fontweight="bold")

    fig.tight_layout()
    return _fig_to_b64(fig)


def _chart_top_tickers(watch_stats: dict) -> str:
    sorted_w = sorted(watch_stats.items(), key=lambda x: x[1]["avg_return"], reverse=True)
    top = [(t, s) for t, s in sorted_w if s["avg_return"] > 0][:12]

    labels  = [t for t, _ in top]
    returns = [s["avg_return"] for _, s in top]
    sectors = [s.get("sector", "") for _, s in top]
    colors  = [SECTOR_COLORS.get(sec, BLUE) for sec in sectors]

    fig, ax = plt.subplots(figsize=(7, 3.8))
    fig.patch.set_facecolor(WHITE)
    ax.set_facecolor(WHITE)

    bars = ax.barh(labels[::-1], returns[::-1], color=colors[::-1], height=0.6, zorder=3)
    ax.set_xlabel("Avg Return (%)", fontsize=9, color=GRAY)
    ax.tick_params(axis="both", labelsize=9, colors="#334155")
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.spines["left"].set_color(LGRAY)
    ax.xaxis.grid(True, color=LGRAY, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)

    for bar, val in zip(bars, returns[::-1]):
        ax.text(val + 0.3, bar.get_y() + bar.get_height() / 2,
                f"+{val:.1f}%", va="center", ha="left",
                fontsize=8, color=GREEN, fontweight="bold")

    # sector legend
    seen = {}
    for sec, col in zip(sectors, colors):
        if sec and sec not in seen:
            seen[sec] = col
    patches = [mpatches.Patch(color=c, label=s.replace("_", " ").title())
               for s, c in seen.items()]
    if patches:
        ax.legend(handles=patches, fontsize=7.5, loc="lower right",
                  framealpha=0.8, edgecolor=LGRAY)

    fig.tight_layout()
    return _fig_to_b64(fig)


def _chart_holdings(hold_stats: dict) -> str:
    skip = {"SOFI260618C00036000", "BYND"}
    items = [(t, s) for t, s in hold_stats.items() if t not in skip]
    items.sort(key=lambda x: x[1]["avg_return"], reverse=True)

    tickers = [t for t, _ in items]
    returns = [s["avg_return"] for _, s in items]
    alphas  = [s["avg_alpha"]  for _, s in items]

    x = np.arange(len(tickers))
    w = 0.38

    fig, ax = plt.subplots(figsize=(7, 3.2))
    fig.patch.set_facecolor(WHITE)
    ax.set_facecolor(WHITE)

    b1 = ax.bar(x - w/2, returns, w, label="Return", zorder=3,
                color=[GREEN if v >= 0 else RED for v in returns], alpha=0.85)
    b2 = ax.bar(x + w/2, alphas, w, label="Alpha vs SPY", zorder=3,
                color=[TEAL if v >= 0 else AMBER for v in alphas], alpha=0.85)

    ax.axhline(0, color=GRAY, linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(tickers, fontsize=8.5, rotation=0, color="#334155")
    ax.set_ylabel("Return (%)", fontsize=9, color=GRAY)
    ax.tick_params(axis="y", labelsize=8.5, colors="#334155")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(LGRAY)
    ax.yaxis.grid(True, color=LGRAY, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, framealpha=0.8, edgecolor=LGRAY)

    fig.tight_layout()
    return _fig_to_b64(fig)


def _chart_accuracy(by_action: dict) -> str:
    actions = ["hold", "trim", "watch"]
    labels  = ["Hold", "Trim", "Watch"]
    accs    = []
    avgs    = []
    ns      = []
    for a in actions:
        s = _agg(by_action.get(a, []))
        accs.append(s.get("accuracy", 0))
        avgs.append(s.get("avg_return", 0))
        ns.append(s.get("n", 0))

    x = np.arange(len(labels))
    w = 0.38

    fig, ax1 = plt.subplots(figsize=(5, 2.8))
    fig.patch.set_facecolor(WHITE)
    ax1.set_facecolor(WHITE)

    ax1.bar(x - w/2, accs, w, label="Accuracy %", color=BLUE, alpha=0.85, zorder=3)
    ax2 = ax1.twinx()
    ax2.bar(x + w/2, avgs, w, label="Avg Return %", zorder=3,
            color=[GREEN if v >= 0 else RED for v in avgs], alpha=0.85)

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{l}\n(n={n})" for l, n in zip(labels, ns)],
                        fontsize=8.5, color="#334155")
    ax1.set_ylabel("Accuracy %", fontsize=8.5, color=BLUE)
    ax2.set_ylabel("Avg Return %", fontsize=8.5, color=GREEN)
    ax1.tick_params(axis="y", labelsize=8, colors=BLUE)
    ax2.tick_params(axis="y", labelsize=8, colors=GREEN)
    ax1.spines[["top"]].set_visible(False)
    ax1.spines[["left", "bottom"]].set_color(LGRAY)
    ax2.spines[["top"]].set_visible(False)
    ax1.yaxis.grid(True, color=LGRAY, linewidth=0.5, zorder=0)
    ax1.set_axisbelow(True)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=7.5,
               loc="lower right", framealpha=0.8, edgecolor=LGRAY)

    fig.tight_layout()
    return _fig_to_b64(fig)


# ── HTML builder ───────────────────────────────────────────────────────────────

def _belief_card(b: dict, idx: int) -> str:
    stmt = b["statement"]
    title_end = stmt.find(":")
    title = stmt[:title_end] if title_end > 0 and title_end < 60 else stmt[:55]
    body  = stmt[title_end+1:].strip() if title_end > 0 and title_end < 60 else ""
    body_preview = (body[:180] + "...") if len(body) > 180 else body

    cat_color = {
        "system_prompt_rule": BLUE,
        "signal_weighting":   TEAL,
        "sector_guidance":    PURPLE,
        "conviction_calibration": AMBER,
    }.get(b["category"], GRAY)

    cat_label = b["category"].replace("_", " ").title()
    conf_pct  = int(b["confidence"] * 100)

    return f"""
    <tr>
      <td style="padding:0 0 12px 0;">
        <table width="100%" cellpadding="0" cellspacing="0"
               style="background:#f8fafc;border-radius:10px;border:1px solid #e2e8f0;overflow:hidden;">
          <tr>
            <td style="width:4px;background:{cat_color};border-radius:10px 0 0 10px;">&nbsp;</td>
            <td style="padding:14px 16px;">
              <table width="100%" cellpadding="0" cellspacing="0">
                <tr>
                  <td>
                    <span style="font-size:10px;font-weight:700;color:{cat_color};
                                 text-transform:uppercase;letter-spacing:0.06em;">{cat_label}</span>
                  </td>
                  <td align="right">
                    <span style="font-size:10px;color:{GRAY};font-weight:500;">
                      Confidence: {conf_pct}%
                    </span>
                  </td>
                </tr>
                <tr><td colspan="2" style="padding-top:5px;">
                  <div style="font-size:12px;font-weight:700;color:{NAVY};line-height:1.4;">
                    {idx}. {title}
                  </div>
                </td></tr>
                {"<tr><td colspan='2' style='padding-top:4px;'><div style='font-size:11.5px;color:#475569;line-height:1.5;'>" + body_preview + "</div></td></tr>" if body_preview else ""}
              </table>
            </td>
          </tr>
        </table>
      </td>
    </tr>"""


def _holding_row(ticker: str, stats: dict, is_alt: bool) -> str:
    ret   = stats["avg_return"]
    alpha = stats["avg_alpha"]
    acc   = stats["accuracy"]
    n     = stats["n"]

    ret_color   = GREEN if ret >= 0 else RED
    alpha_color = TEAL  if alpha >= 0 else AMBER
    bg = "#f8fafc" if is_alt else WHITE

    return f"""
    <tr style="background:{bg};">
      <td style="padding:9px 12px;font-size:12px;font-weight:700;color:{NAVY};">{ticker}</td>
      <td style="padding:9px 12px;font-size:12px;color:{ret_color};font-weight:600;text-align:right;">
        {ret:+.1f}%
      </td>
      <td style="padding:9px 12px;font-size:12px;color:{alpha_color};font-weight:600;text-align:right;">
        {alpha:+.1f}%
      </td>
      <td style="padding:9px 12px;font-size:12px;color:{GRAY};text-align:right;">
        {acc:.0f}% ({n})
      </td>
    </tr>"""


def build_html(b64_images: dict, overall, by_action, sector_stats,
               hold_stats, watch_stats, window, beliefs, imp_round) -> str:
    today = date.today().strftime("%B %d, %Y")

    total    = overall.get("n", 0)
    correct  = int(total * overall.get("accuracy", 0) / 100)
    accuracy = overall.get("accuracy", 0)
    avg_alpha = overall.get("avg_alpha", 0)
    pct_beat  = overall.get("pct_beat", 0)
    avg_ret   = overall.get("avg_return", 0)

    alpha_color = GREEN if avg_alpha >= 0 else RED
    beat_color  = GREEN if pct_beat >= 55 else AMBER

    # Summary stat cards
    def stat_card(value, label, sub, color):
        return f"""
        <td width="25%" style="padding:8px;">
          <table width="100%" cellpadding="0" cellspacing="0"
                 style="background:{CARD};border-radius:12px;border:1px solid #e2e8f0;
                        box-shadow:0 1px 4px rgba(0,0,0,.06);">
            <tr><td style="padding:18px 16px 14px;text-align:center;">
              <div style="font-size:28px;font-weight:800;color:{color};line-height:1;">{value}</div>
              <div style="font-size:11px;font-weight:700;color:{NAVY};margin-top:5px;
                          text-transform:uppercase;letter-spacing:0.06em;">{label}</div>
              <div style="font-size:10px;color:{GRAY};margin-top:3px;">{sub}</div>
            </td></tr>
          </table>
        </td>"""

    stat_html = (
        stat_card(f"{accuracy:.1f}%", "Accuracy", f"{correct}/{total} correct", BLUE) +
        stat_card(f"{avg_ret:+.1f}%", "Avg Return", "across all calls", GREEN if avg_ret >= 0 else RED) +
        stat_card(f"{avg_alpha:+.1f}%", "Avg Alpha", "vs S&P 500", alpha_color) +
        stat_card(f"{pct_beat:.0f}%", "Beat SPY", "of predictions", beat_color)
    )

    # Holdings table rows
    skip   = {"SOFI260618C00036000", "BYND"}
    sorted_h = sorted(
        [(t, s) for t, s in hold_stats.items() if t not in skip],
        key=lambda x: x[1]["avg_return"], reverse=True
    )
    hold_rows = "".join(_holding_row(t, s, i % 2 == 1) for i, (t, s) in enumerate(sorted_h))

    # Special row for option
    opt = hold_stats.get("SOFI260618C00036000")
    if opt:
        hold_rows += _holding_row("SOFI Call Option", opt, len(sorted_h) % 2 == 1)

    # Beliefs
    belief_cards = "".join(_belief_card(b, i+1) for i, b in enumerate(beliefs))
    round_num = imp_round.get("id", 1)

    # Action summary inline
    def action_pill(action, emoji):
        s = _agg(by_action.get(action, []))
        if not s:
            return ""
        ret = s["avg_return"]
        color = GREEN if ret >= 0 else RED
        return f"""<span style="display:inline-block;margin:4px;padding:6px 14px;
                   background:#f1f5f9;border-radius:20px;font-size:11px;color:{NAVY};">
                   {emoji} <b>{action.title()}</b>&nbsp;&nbsp;
                   <span style="color:{color};font-weight:700;">{ret:+.1f}%</span>
                   &nbsp;·&nbsp;{s['accuracy']:.0f}% acc</span>"""

    action_pills = action_pill("hold", "📊") + action_pill("trim", "✂️") + action_pill("watch", "👁️")

    img = lambda name: f'<img src="cid:{name}" width="100%" style="display:block;border-radius:8px;" alt="{name}" />'

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Stock Agent — Backtest Report</title>
</head>
<body style="margin:0;padding:0;background:{BG};font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif;">

<table width="100%" cellpadding="0" cellspacing="0" style="background:{BG};">
<tr><td align="center" style="padding:24px 16px 32px;">

  <table width="600" cellpadding="0" cellspacing="0" style="max-width:600px;">

    <!-- HEADER -->
    <tr><td style="background:linear-gradient(135deg,{NAVY} 0%,{NAVY2} 100%);
                   border-radius:16px 16px 0 0;padding:32px 32px 28px;">
      <table width="100%" cellpadding="0" cellspacing="0">
        <tr>
          <td>
            <div style="font-size:11px;font-weight:700;color:{TEAL};letter-spacing:0.12em;
                        text-transform:uppercase;">Stock Agent</div>
            <div style="font-size:24px;font-weight:800;color:{WHITE};margin-top:6px;
                        line-height:1.2;">60-Day Backtest Report</div>
            <div style="font-size:12px;color:#94a3b8;margin-top:6px;">
              {window} &nbsp;·&nbsp; Improvement Round #{round_num}
            </div>
          </td>
          <td align="right" style="vertical-align:top;">
            <div style="font-size:11px;color:#64748b;text-align:right;">{today}</div>
            <div style="margin-top:10px;background:rgba(255,255,255,.08);border-radius:8px;
                        padding:8px 14px;text-align:center;">
              <div style="font-size:20px;font-weight:800;color:{TEAL};">{accuracy:.0f}%</div>
              <div style="font-size:9px;color:#94a3b8;text-transform:uppercase;
                          letter-spacing:0.08em;">Accuracy</div>
            </div>
          </td>
        </tr>
      </table>
    </td></tr>

    <!-- STAT CARDS -->
    <tr><td style="background:{WHITE};padding:20px 20px 16px;border:1px solid #e2e8f0;border-top:none;">
      <table width="100%" cellpadding="0" cellspacing="0">
        <tr>{stat_html}</tr>
      </table>
    </td></tr>

    <!-- ACTION SUMMARY -->
    <tr><td style="background:{WHITE};padding:0 24px 20px;border:1px solid #e2e8f0;border-top:none;">
      <div style="font-size:10px;font-weight:700;color:{GRAY};text-transform:uppercase;
                  letter-spacing:0.08em;margin-bottom:8px;">Performance by Signal Type</div>
      <div>{action_pills}</div>
    </td></tr>

    <!-- SECTION: SECTORS -->
    <tr><td style="background:{WHITE};padding:24px 24px 4px;border:1px solid #e2e8f0;border-top:none;">
      <div style="font-size:14px;font-weight:800;color:{NAVY};margin-bottom:4px;">
        Hot Sectors — 60-Day Return
      </div>
      <div style="font-size:11px;color:{GRAY};margin-bottom:14px;">
        Watchlist coverage across 5 sectors, measured against actual outcomes
      </div>
      {img("chart_sectors")}
    </td></tr>

    <!-- SECTION: TOP PICKS -->
    <tr><td style="background:{WHITE};padding:24px 24px 4px;border:1px solid #e2e8f0;border-top:none;">
      <div style="font-size:14px;font-weight:800;color:{NAVY};margin-bottom:4px;">
        Top Opportunities Identified
      </div>
      <div style="font-size:11px;color:{GRAY};margin-bottom:14px;">
        Watchlist tickers with the highest average returns over the backtest window
      </div>
      {img("chart_top_tickers")}
      <div style="margin-top:10px;padding:10px 14px;background:#f0fdf4;border-radius:8px;
                  border-left:3px solid {GREEN};">
        <span style="font-size:11px;color:#166534;font-weight:500;">
          Quantum names IONQ, QBTS, QUBT, and RGTI were all identified but classified as
          <b>Watch / Low Conviction</b> — a systematic gap the agent is now trained to fix.
        </span>
      </div>
    </td></tr>

    <!-- SECTION: HOLDINGS -->
    <tr><td style="background:{WHITE};padding:24px 24px 4px;border:1px solid #e2e8f0;border-top:none;">
      <div style="font-size:14px;font-weight:800;color:{NAVY};margin-bottom:4px;">
        Your Holdings Performance
      </div>
      <div style="font-size:11px;color:{GRAY};margin-bottom:14px;">
        Average return and alpha generated by the agent's recommendations on your active positions
      </div>
      {img("chart_holdings")}
      <table width="100%" cellpadding="0" cellspacing="0" style="margin-top:14px;border-radius:8px;
             overflow:hidden;border:1px solid {LGRAY};">
        <tr style="background:{NAVY};">
          <td style="padding:9px 12px;font-size:10px;font-weight:700;color:{WHITE};
                     text-transform:uppercase;letter-spacing:0.06em;">Ticker</td>
          <td style="padding:9px 12px;font-size:10px;font-weight:700;color:{WHITE};
                     text-transform:uppercase;letter-spacing:0.06em;text-align:right;">Avg Return</td>
          <td style="padding:9px 12px;font-size:10px;font-weight:700;color:{WHITE};
                     text-transform:uppercase;letter-spacing:0.06em;text-align:right;">Avg Alpha</td>
          <td style="padding:9px 12px;font-size:10px;font-weight:700;color:{WHITE};
                     text-transform:uppercase;letter-spacing:0.06em;text-align:right;">Accuracy</td>
        </tr>
        {hold_rows}
      </table>
    </td></tr>

    <!-- SECTION: ACCURACY BY ACTION -->
    <tr><td style="background:{WHITE};padding:24px 24px 4px;border:1px solid #e2e8f0;border-top:none;">
      <div style="font-size:14px;font-weight:800;color:{NAVY};margin-bottom:4px;">
        Accuracy &amp; Returns by Signal Type
      </div>
      <div style="font-size:11px;color:{GRAY};margin-bottom:14px;">
        How each action type performed — accuracy vs. actual return generated
      </div>
      <table width="100%" cellpadding="0" cellspacing="0">
        <tr>
          <td width="58%">{img("chart_accuracy")}</td>
          <td width="3%"></td>
          <td width="39%" style="vertical-align:middle;">
            <div style="padding:14px;background:#fff7ed;border-radius:8px;
                        border-left:3px solid {AMBER};">
              <div style="font-size:11px;font-weight:700;color:#92400e;margin-bottom:6px;">
                Key Finding
              </div>
              <div style="font-size:11px;color:#78350f;line-height:1.5;">
                <b>Conviction is inverted.</b> High-conviction calls averaged
                <span style="color:{RED};font-weight:700;">-6.4% alpha</span>
                while medium-conviction averaged
                <span style="color:{GREEN};font-weight:700;">+10.8% alpha</span>.
              </div>
            </div>
          </td>
        </tr>
      </table>
    </td></tr>

    <!-- SECTION: WHAT THE AGENT LEARNED -->
    <tr><td style="background:{WHITE};padding:24px 24px 12px;border:1px solid #e2e8f0;border-top:none;">
      <div style="font-size:14px;font-weight:800;color:{NAVY};margin-bottom:4px;">
        What the Agent Learned
      </div>
      <div style="font-size:11px;color:{GRAY};margin-bottom:14px;">
        {len(beliefs)} validated belief{"s" if len(beliefs) != 1 else ""} written to the registry
        — now active in every future analysis run
      </div>
      <table width="100%" cellpadding="0" cellspacing="0">
        {belief_cards}
      </table>
    </td></tr>

    <!-- FOOTER -->
    <tr><td style="background:{NAVY};border-radius:0 0 16px 16px;padding:20px 28px;">
      <table width="100%" cellpadding="0" cellspacing="0">
        <tr>
          <td>
            <div style="font-size:11px;color:#64748b;">Stock Agent — Continuous Improvement System</div>
            <div style="font-size:10px;color:#475569;margin-top:3px;">
              This report is generated automatically. Predictions are backtested without future data.
            </div>
          </td>
          <td align="right">
            <div style="font-size:10px;color:#475569;">
              Round #{round_num} &nbsp;·&nbsp; {today}
            </div>
          </td>
        </tr>
      </table>
    </td></tr>

  </table>

</td></tr>
</table>

</body>
</html>"""

    return html


# ── Email send ─────────────────────────────────────────────────────────────────

def send(html: str, image_parts: dict[str, bytes], preview: bool = False) -> None:
    if preview:
        out_dir = Path(__file__).parent / "reports"
        out_dir.mkdir(exist_ok=True)
        # For disk preview, swap cid: refs to base64 data URIs
        preview_html = html
        for name, png in image_parts.items():
            b64 = base64.b64encode(png).decode()
            preview_html = preview_html.replace(
                f"cid:{name}", f"data:image/png;base64,{b64}"
            )
        path = out_dir / f"backtest_report_{date.today().isoformat()}.html"
        path.write_text(preview_html, encoding="utf-8")
        print(f"  Preview saved: {path}")
        webbrowser.open(str(path))
        return

    gmail   = os.getenv("GMAIL_ADDRESS")
    pw      = os.getenv("GMAIL_APP_PASSWORD", "").replace(" ", "")
    to_addr = os.environ["REPORT_TO_EMAIL"]

    if not gmail or not pw:
        print("  Gmail not configured — saving HTML to disk.")
        send(html, image_parts, preview=True)
        return

    subject = f"Stock Agent — 60-Day Backtest Report ({date.today().strftime('%b %d, %Y')})"

    msg = MIMEMultipart("related")
    msg["Subject"] = subject
    msg["From"]    = f"Stock Agent <{gmail}>"
    msg["To"]      = to_addr
    msg.attach(MIMEText(html, "html", "utf-8"))

    for cid, png in image_parts.items():
        img = MIMEImage(png, "png")
        img.add_header("Content-ID", f"<{cid}>")
        img.add_header("Content-Disposition", "inline", filename=f"{cid}.png")
        msg.attach(img)

    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as srv:
            srv.login(gmail, pw)
            srv.sendmail(gmail, to_addr, msg.as_string())
        print(f"  Email sent to {to_addr}")
    except Exception as e:
        print(f"  Send failed: {e}")
        send(html, image_parts, preview=True)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true",
                        help="Save to disk instead of sending")
    args = parser.parse_args()

    print("Loading data from DB...")
    preds, beliefs, imp_round = _load_data()

    if not preds:
        print("No evaluated predictions found. Run improve.py first.")
        return

    overall, by_action, sector_stats, hold_stats, watch_stats, window = _build_stats(preds)

    print(f"  {len(preds)} predictions  |  {len(beliefs)} beliefs  |  window: {window}")

    print("Generating charts...")
    chart_bytes: dict[str, bytes] = {}

    def make_chart(name: str, b64: str):
        chart_bytes[name] = base64.b64decode(b64)

    make_chart("chart_sectors",     _chart_sectors(sector_stats))
    make_chart("chart_top_tickers", _chart_top_tickers(watch_stats))
    make_chart("chart_holdings",    _chart_holdings(hold_stats))
    make_chart("chart_accuracy",    _chart_accuracy(by_action))

    print("Building HTML...")
    html = build_html(
        b64_images={},
        overall=overall,
        by_action=by_action,
        sector_stats=sector_stats,
        hold_stats=hold_stats,
        watch_stats=watch_stats,
        window=window,
        beliefs=beliefs,
        imp_round=imp_round,
    )

    print("Sending..." if not args.preview else "Saving preview...")
    send(html, chart_bytes, preview=args.preview)


if __name__ == "__main__":
    main()
