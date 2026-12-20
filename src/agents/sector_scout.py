"""
SectorScoutAgent — curates the watchlist_tickers table weekly.

Reviews sector ETF performance and macro conditions to:
  - Identify which sectors have the strongest entry opportunity
  - Suggest specific tickers to add per hot sector
  - Deactivate tickers from sectors that have gone cold
  - Seed the table on first run with default tickers

Called once per weekly deep dive. Reads/writes watchlist_tickers in SQLite.
The daily brief then reads from that table without touching this agent.
"""

import json
import os
from datetime import datetime, timezone
from typing import Any

import anthropic

from src.db.schema import get_connection, init_db

MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")

# Default tickers — only used to seed an empty table on first run
_SEED_WATCHLIST: dict[str, list[str]] = {
    "minerals":    ["MP", "VALE", "FCX", "ALB", "LTHM", "NEM"],
    "ai":          ["PLTR", "AI", "SOUN", "BBAI"],
    "data_center": ["EQIX", "DLR", "VRT", "SMCI", "IREN"],
    "quantum":     ["IONQ", "RGTI", "QUBT", "QBTS"],
    "robotics":    ["ISRG", "PATH", "TER", "FANUY"],
}

SYSTEM_PROMPT = """You are a sector analyst maintaining a focused watchlist for an AI stock agent.
Your job: given current sector ETF performance and macro conditions, decide which sectors
have the best entry opportunity and which specific tickers to watch in each.

Rules:
- Return ONLY valid JSON. No markdown, no explanation outside the JSON.
- Keep the total watchlist to 20-30 tickers across 4-6 sectors.
- Prefer tickers with: momentum + catalyst, near 52-week low with sector tailwind, or squeeze setup.
- Use only liquid US-listed equities (NYSE / NASDAQ). No OTC pink sheets.
- Sector names: use consistent slugs — quantum, ai, data_center, minerals, robotics, biotech, energy, fintech, semiconductors, consumer_tech."""


def _seed_if_empty() -> bool:
    """Insert default tickers if the table is empty. Returns True if seeded."""
    with get_connection() as conn:
        count = conn.execute("SELECT COUNT(*) FROM watchlist_tickers").fetchone()[0]
        if count > 0:
            return False
        now = datetime.now(timezone.utc).isoformat()
        for sector, tickers in _SEED_WATCHLIST.items():
            for ticker in tickers:
                conn.execute(
                    """INSERT OR IGNORE INTO watchlist_tickers
                       (ticker, sector, why_added, added_by, active, added_at)
                       VALUES (?, ?, ?, 'seed', 1, ?)""",
                    (ticker, sector, f"Default seed — {sector}", now),
                )
    return True


def get_active_tickers() -> list[dict[str, str]]:
    """Return active watchlist rows as [{ticker, sector}]."""
    with get_connection() as conn:
        return [
            dict(r)
            for r in conn.execute(
                "SELECT ticker, sector, why_added FROM watchlist_tickers WHERE active = 1 ORDER BY sector, ticker"
            ).fetchall()
        ]


def run(
    market: dict[str, Any],
    macro: dict[str, Any],
    portfolio_tickers: list[str] | None = None,
) -> dict[str, Any]:
    """
    Refresh the watchlist based on current sector conditions.

    Args:
        market: from research_agent / market_data.get_sector_etf_performance()
        macro:  from market_data.get_macro_indicators()
        portfolio_tickers: held tickers to exclude from the watchlist

    Returns:
        { sectors_updated, tickers_added, tickers_deactivated, reasoning }
    """
    init_db()
    seeded = _seed_if_empty()
    if seeded:
        print("  SectorScout: seeded watchlist with default tickers.")
        return {
            "reasoning": "First run — seeded with default tickers.",
            "tickers_added": sum(len(v) for v in _SEED_WATCHLIST.values()),
            "tickers_deactivated": 0,
            "sectors_updated": len(_SEED_WATCHLIST),
        }

    held = {t.upper() for t in (portfolio_tickers or [])}

    # Build current watchlist summary grouped by sector
    current = get_active_tickers()
    by_sector: dict[str, list[str]] = {}
    for row in current:
        by_sector.setdefault(row["sector"], []).append(row["ticker"])

    current_summary = "\n".join(
        f"  {sector}: {', '.join(tickers)}"
        for sector, tickers in sorted(by_sector.items())
    )

    # Sector ETF performance
    sector_perf = market.get("sectors", {})
    spy = market.get("spy", {})
    vix = market.get("vix", {})

    sector_lines = []
    for sector_name, data in sorted(
        sector_perf.items(),
        key=lambda x: x[1].get("week_pct") or 0,
        reverse=True,
    ):
        w = data.get("week_pct")
        m = data.get("month_pct")
        if w is not None:
            sector_lines.append(f"  {sector_name}: week={w:+.1f}%, month={m:+.1f}%")

    prompt = f"""Update the sector watchlist for an AI stock agent.

MARKET CONDITIONS:
  SPY week: {spy.get('week_pct', 'N/A')}%,  month: {spy.get('month_pct', 'N/A')}%
  VIX: {vix.get('price', 'N/A')}
  Fed funds rate: {macro.get('fed_funds_rate', 'N/A')}%
  10yr Treasury: {macro.get('10yr_treasury', 'N/A')}%

SECTOR ETF PERFORMANCE (week / month):
{chr(10).join(sector_lines) or '  (sector data unavailable)'}

CURRENT WATCHLIST:
{current_summary or '  (empty)'}

PORTFOLIO TICKERS TO EXCLUDE (already held, do not add): {', '.join(sorted(held)) or 'none'}

Decide:
1. Which 4-6 sectors have the best entry opportunity NOW given the above conditions?
2. For each sector: exactly 4-5 tickers to watch (keep strong ones, replace stale ones).
3. Which current tickers to deactivate (wrong sector theme, no near-term catalyst)?

Return this exact JSON:
{{
  "reasoning": "<2-3 sentences: which sectors are compelling and why, referencing the data>",
  "sectors_to_watch": [
    {{
      "sector": "<slug>",
      "tickers": ["T1", "T2", "T3", "T4"],
      "why": "<one sentence: what makes this sector compelling right now>"
    }}
  ],
  "tickers_to_deactivate": ["T1", "T2"],
  "deactivate_reason": "<one sentence>"
}}

Constraints:
- Total tickers across all sectors: 20-30
- Do not include: {', '.join(sorted(held)) or 'none'}
- Real, liquid equities only — no pink sheets"""

    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
    resp = client.messages.create(
        model=MODEL,
        max_tokens=1500,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = resp.content[0].text.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

    update = json.loads(raw)
    now = datetime.now(timezone.utc).isoformat()
    tickers_added = 0
    tickers_deactivated = 0

    with get_connection() as conn:
        # Deactivate explicitly dropped tickers
        for ticker in update.get("tickers_to_deactivate", []):
            conn.execute(
                "UPDATE watchlist_tickers SET active = 0, last_refreshed = ? WHERE ticker = ?",
                (now, ticker.upper()),
            )
            tickers_deactivated += 1

        # For each active sector, deactivate tickers not in the new list
        new_tickers_by_sector: dict[str, set[str]] = {}
        for entry in update.get("sectors_to_watch", []):
            sector = entry["sector"]
            new_tickers_by_sector[sector] = {t.upper() for t in entry.get("tickers", [])}

        for sector, new_set in new_tickers_by_sector.items():
            old_rows = conn.execute(
                "SELECT ticker FROM watchlist_tickers WHERE sector = ? AND active = 1",
                (sector,),
            ).fetchall()
            for row in old_rows:
                if row["ticker"] not in new_set and row["ticker"] not in held:
                    conn.execute(
                        "UPDATE watchlist_tickers SET active = 0, last_refreshed = ? WHERE ticker = ?",
                        (now, row["ticker"]),
                    )
                    tickers_deactivated += 1

        # Upsert new tickers
        for entry in update.get("sectors_to_watch", []):
            sector = entry["sector"]
            why = entry.get("why", "")
            for ticker in entry.get("tickers", []):
                ticker = ticker.upper()
                if ticker in held:
                    continue
                existing = conn.execute(
                    "SELECT id FROM watchlist_tickers WHERE ticker = ?", (ticker,)
                ).fetchone()
                if existing:
                    conn.execute(
                        """UPDATE watchlist_tickers
                           SET sector = ?, why_added = ?, active = 1,
                               last_refreshed = ?, added_by = 'scout'
                           WHERE ticker = ?""",
                        (sector, why, now, ticker),
                    )
                else:
                    conn.execute(
                        """INSERT INTO watchlist_tickers
                           (ticker, sector, why_added, added_by, active, added_at, last_refreshed)
                           VALUES (?, ?, ?, 'scout', 1, ?, ?)""",
                        (ticker, sector, why, now, now),
                    )
                    tickers_added += 1

    result = {
        "reasoning":           update.get("reasoning", ""),
        "tickers_added":       tickers_added,
        "tickers_deactivated": tickers_deactivated,
        "sectors_updated":     len(update.get("sectors_to_watch", [])),
    }
    print(
        f"  SectorScout: +{tickers_added} added, "
        f"-{tickers_deactivated} deactivated, "
        f"{result['sectors_updated']} sectors active."
    )
    return result
