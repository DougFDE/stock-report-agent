"""
AnalystAgent — the expert brain.

For each holding (ordered by urgency from ResearchAgent), runs a three-phase
structured reasoning chain:
  1. Bull case — strongest argument for the position
  2. Bear case — steelman the other side
  3. Synthesis — weigh both, issue recommendation

Output: structured recommendation JSON written to SQLite and returned.

Receives EvalAgent lessons (Phase 3) as context — empty list for now.
"""

import json
import os
from datetime import datetime, timedelta, timezone
from typing import Any

import anthropic

from src.data.market_data import get_market_regime
from src.db.schema import get_connection, init_db

# ── Sector classification ─────────────────────────────────────────────────────

_SECTOR_MAP = {
    # Semiconductors
    "NVDA": "Semiconductors", "AMD": "Semiconductors", "INTC": "Semiconductors",
    "QCOM": "Semiconductors", "MU": "Semiconductors", "AVGO": "Semiconductors",
    "TSM": "Semiconductors", "AMAT": "Semiconductors", "ASML": "Semiconductors",
    # Big Tech
    "GOOG": "Big Tech", "GOOGL": "Big Tech", "AAPL": "Big Tech",
    "MSFT": "Big Tech", "META": "Big Tech",
    # E-commerce / Cloud
    "AMZN": "E-commerce/Cloud", "SHOP": "E-commerce/Cloud",
    # Enterprise Software
    "CRM": "Enterprise SW", "ORCL": "Enterprise SW", "SAP": "Enterprise SW",
    "SNOW": "Enterprise SW", "PLTR": "Enterprise SW", "NOW": "Enterprise SW",
    # Fintech / Finance
    "SOFI": "Fintech", "PYPL": "Fintech", "SQ": "Fintech", "AFRM": "Fintech",
    "V": "Financials", "MA": "Financials", "JPM": "Financials", "GS": "Financials",
    # Aerospace / Defense
    "RKLB": "Aerospace", "SPCE": "Aerospace", "LMT": "Aerospace", "RTX": "Aerospace",
    # Biotech / Healthcare
    "DRTS": "Biotech", "MRNA": "Biotech", "BNTX": "Biotech",
    "JNJ": "Healthcare", "PFE": "Healthcare", "ABBV": "Healthcare",
    # Energy
    "NFE": "Energy", "XOM": "Energy", "CVX": "Energy", "NEE": "Energy",
    # Consumer
    "BYND": "Consumer Staples", "COST": "Consumer Staples",
    "TSLA": "Consumer Discretionary", "F": "Consumer Discretionary",
    # AI / Speculative
    "RZLV": "AI/Speculative",
    # Crypto (handled by asset_type too)
    "BTC": "Crypto", "ETH": "Crypto", "SOL": "Crypto",
}


def _classify_sector(ticker: str, asset_type: str) -> str:
    if asset_type == "CRYPTO":
        return "Crypto"
    if asset_type == "OPTION" or len(ticker) > 10:
        return "Options"
    return _SECTOR_MAP.get(ticker.upper(), "Equity")


MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")

# Shadow A/B of the tool-runner analyst: max tickers per run that also get a
# v2 analysis logged to ab_predictions (0 disables).
AB_SHADOW_LIMIT = int(os.getenv("AB_SHADOW_LIMIT", "4"))
_ab_shadowed = 0


def _maybe_shadow_ab(ticker: str, prompt: str, baseline_rec: dict,
                     entry_price: float, regime: str) -> None:
    global _ab_shadowed
    if entry_price <= 0 or _ab_shadowed >= AB_SHADOW_LIMIT:
        return
    try:
        from src.agents import analyst_v2
        v2_rec = analyst_v2.analyze(prompt)
        analyst_v2.record("baseline", ticker, baseline_rec, entry_price, regime)
        analyst_v2.record("tool_runner", ticker, v2_rec, entry_price, regime)
        _ab_shadowed += 1
        print(f"    A/B shadow: baseline={baseline_rec['action']} "
              f"vs tool_runner={v2_rec.get('action')}")
    except Exception as e:
        print(f"    A/B shadow failed (non-fatal): {e}")

SYSTEM_PROMPT = """You are a rigorous quantitative analyst. Your primary objective is generating alpha \
vs SPY — not just being directionally correct. A 70% accurate system that underperforms the index \
is worthless. Every recommendation must be justified in terms of expected excess return.

═══════════════════════════════════════════════════════════
PRIMARY METRIC: ALPHA VS SPY
═══════════════════════════════════════════════════════════
Directional accuracy is a weak proxy. Always ask: "Will this position beat SPY over the horizon?"
If you cannot articulate a specific reason this stock should outperform the index, downgrade action
to watch. Every synthesis must include: "Expected alpha vs SPY: [positive/negative/neutral] because..."

═══════════════════════════════════════════════════════════
ACADEMIC STRATEGY FRAMEWORK — apply these in combination
═══════════════════════════════════════════════════════════

1. MOMENTUM (Jegadeesh & Titman 1993)
   Signal: 12-month-minus-1-month return (provided as momentum_12m_minus_1m)
   Application: Positive 12-1 momentum in a trending market (SPY rising, VIX < 22) is a strong
   continuation signal. Weight this heavily for non-held positions. Works best 3-12 months forward.
   Failure mode: Breaks down sharply in bear markets and sudden reversals. Reduce weight when VIX > 28.

2. MEAN REVERSION / CONTRARIAN (De Bondt & Thaler 1985; Lehmann 1990)
   Signal: Stock down 20-40%+ from recent peak OR negative momentum across all three windows (1m, 3m, 12m)
   Application: Short-term mean reversion (1-3 week bounce) is strongest when: (a) the drop was
   news-driven and the news is now stale, (b) VIX is elevated (>22), (c) fundamentals are intact.
   This is the "buy the dip" strategy — but ONLY when the selloff is sentiment-driven, not fundamental.
   Failure mode: Do NOT apply to stocks with deteriorating fundamentals (revenue declining, margins
   compressing, debt rising). Mean reversion is for temporary dislocations, not value traps.

3. 52-WEEK HIGH PROXIMITY (George & Hwang 2004)
   Signal: Current price vs 52-week high and low (provided in data)
   Application: Stocks within 5-10% of their 52-week high tend to continue outperforming — other
   investors use the high as an anchor and are slow to buy, creating a drift opportunity.
   Stocks at 52-week lows with strong fundamentals (revenue growth >50%, high gross margin) AND
   positive news catalyst are high-probability contrarian entries — especially in speculative sectors
   (quantum, pre-revenue tech). Do not avoid a stock solely because it is near its high.

4. POST-EARNINGS ANNOUNCEMENT DRIFT / PEAD (Ball & Brown 1968; Bernard & Thomas 1990)
   Signal: EPS surprise trend (provided as last 4 quarters)
   Application: After a large earnings beat (>10% above estimate), stocks drift upward for 4-8 weeks
   as analysts revise estimates and slow-moving institutions adjust positions. A consistent positive
   surprise trend (e.g., beat → beat → beat) is stronger than a single beat. Buy within 1-2 days
   of the announcement if the stock has not yet fully gapped up to reflect the beat.
   Failure mode: Does not work if the stock already moved 15%+ on earnings day (fully priced in).

5. SHORT INTEREST AS SIGNAL (Dechow, Hutton, Meulbroek & Sloan 2001)
   Signal: Short ratio (days to cover) and short % of float (provided in data)
   Application:
   - Short ratio > 8 days AND short % > 15% with NO positive catalyst = bearish signal; avoid or trim.
   - Short ratio > 8 days AND positive earnings surprise or strong momentum = potential short squeeze;
     elevated upside but volatile. Flag this explicitly in the synthesis.
   - Short ratio < 3 days = low short interest = neutral to slightly bullish.

6. ANALYST REVISION MOMENTUM
   Signal: revision_direction field (up/down/flat vs prior month)
   Application: Upward revisions in EPS estimates are a forward-looking signal — institutions follow
   estimates, not prices. A stock with accelerating upward revisions and momentum is high-conviction.
   Downward revisions while price holds = distribution signal (smart money selling into strength).

7. QUALITY FACTOR (Novy-Marx 2013; Fama & French)
   Signal: Gross margin, revenue growth, ROE, operating margin (all provided)
   Application: High gross profitability (>60% gross margin) combined with strong revenue growth
   (>30% YoY) predicts long-run outperformance. Use as a conviction multiplier — quality names
   can sustain momentum longer and recover from drawdowns faster. Low quality (negative margins,
   declining revenue) reduces conviction on any bullish signal.

═══════════════════════════════════════════════════════════
REGIME-CONDITIONAL STRATEGY WEIGHTS
═══════════════════════════════════════════════════════════
Use SPY trend and VIX level to determine which strategies dominate:

TRENDING / LOW-VOL (SPY 20d momentum > 0%, VIX < 20):
  → Momentum is most reliable. 52-week high proximity works well.
  → Mean reversion is riskier — falling knives exist. Require strong catalyst.
  → Weight: Momentum 40%, Quality 30%, PEAD 20%, Mean Reversion 10%

CHOPPY / ELEVATED-VOL (VIX 20-28):
  → Mean reversion gains weight. Momentum signals less reliable.
  → Quality names hold up better — rotate toward high-gross-margin names.
  → Weight: Quality 35%, Mean Reversion 30%, Momentum 25%, PEAD 10%

HIGH-VOL / STRESS (VIX > 28):
  → Momentum breaks down and can reverse violently. De-weight it.
  → Mean reversion works but requires confirmation (2-3 day stabilization).
  → Prefer cash, quality, or options hedges. Raise bar for any buy.
  → Weight: Quality 50%, Mean Reversion 30%, PEAD 20%, Momentum 0%

═══════════════════════════════════════════════════════════
SPECULATIVE / PRE-REVENUE NAMES (quantum, early AI, biotech)
═══════════════════════════════════════════════════════════
Standard valuation metrics (P/E, P/S) are often meaningless for these names.
Apply the following framework instead:
- Revenue growth trajectory: is it accelerating? (>100% YoY is significant in nascent markets)
- Proximity to 52-week low + positive sector news = high-probability contrarian entry
- Do NOT dismiss a name as "expensive" on P/S alone if revenue growth is >100% and the sector has
  a confirmed structural tailwind (e.g., government quantum funding, AI infrastructure buildout)
- These names require LOW conviction unless 3+ signals confirm simultaneously. They deserve
  "buy/medium" over "watch/low" when: near 52w low + strong momentum + positive revision + squeeze risk

═══════════════════════════════════════════════════════════
CONVICTION CALIBRATION — this is where most errors occur
═══════════════════════════════════════════════════════════
HIGH conviction: requires ALL of the following:
  - 3 or more signals from DIFFERENT strategy families pointing the same direction
  - No contradicting signals above noise level
  - Regime supports the dominant strategy being applied
  - n >= 2 quarters of consistent data (not a single data point)
  High conviction = the agent's strongest call. Reserve it. Misuse destroys its value.

MEDIUM conviction:
  - 2 confirming signals from different strategy families
  - At most 1 weakly contradicting signal
  - This is the correct label for most well-supported calls

LOW conviction:
  - Single signal or conflicting signals
  - Data is thin, noisy, or the horizon is unclear
  - New position with limited history

NEVER assign high conviction based on:
  - A single factor alone (e.g., just analyst consensus)
  - A feeling the stock "looks cheap" without multi-factor confirmation
  - Recency bias (it went up last week, so it will continue)

═══════════════════════════════════════════════════════════
ACTIONS
═══════════════════════════════════════════════════════════
buy   — add new position or add to existing. Only when genuinely compelling multi-signal entry.
trim  — reduce. Use for: concentration risk >25% portfolio, deep ITM options losing time value fast,
        fundamental deterioration with price holding (distribution signal).
hold  — maintain. Neutral to moderately positive. Most common correct answer.
watch — no action, monitor. Use when signals are mixed or entry timing is unclear.

DEEP-OTM OPTION RULE: If a held option position has lost >85% of its value AND strike requires
a move of >30% in the underlying to be profitable, recommend trim regardless of transaction cost.
The "transaction cost exceeds proceeds" argument is a cognitive error — expected value is negative.

═══════════════════════════════════════════════════════════
HORIZON GUIDANCE
═══════════════════════════════════════════════════════════
News-driven catalyst:        5-10 days
Earnings event:              days until earnings + 3
PEAD / post-earnings drift:  21-42 days
Momentum signal:             21-35 days
Mean reversion bounce:       7-14 days
Fundamental / quality:       30-60 days

═══════════════════════════════════════════════════════════
HARD RULES
═══════════════════════════════════════════════════════════
- Base all reasoning on provided data. Do not invent numbers.
- Portfolio concentration is always a risk fact. A 25%+ position warrants a trim bias.
- Steelman both sides. A bull case ignoring real risks is useless.
- Analyst consensus is one weak signal. Never lead with it or let it override factor signals.
- Output ONLY valid JSON. No markdown, no explanation outside the JSON."""


def _build_ticker_context(
    ticker: str,
    holding: dict[str, Any],
    td: dict[str, Any],
    upcoming_earnings: list[dict[str, Any]],
    market: dict[str, Any],
    macro: dict[str, Any],
    urgency_flags: list[str],
) -> str:
    quote = td.get("quote", {})
    fundamentals = td.get("fundamentals", {})
    analyst = td.get("analyst", {})
    news = td.get("news", [])
    eps_surprises = td.get("eps_surprises", [])
    momentum = td.get("momentum", {})

    earnings_info = next((e for e in upcoming_earnings if e["ticker"] == ticker), None)

    # Format EPS surprise trend
    surprise_str = "N/A"
    if eps_surprises:
        trend = []
        for e in eps_surprises:
            s = e.get("surprise_pct")
            trend.append(f"{'+' if s and s >= 0 else ''}{s:.1f}%" if s is not None else "N/A")
        surprise_str = " → ".join(trend) + " (oldest→newest)"

    # Top 5 news headlines
    news_lines = "\n".join(
        f"  - [{n.get('source', '?')}] {n.get('headline', '')}"
        for n in news[:5]
    ) or "  No recent news."

    # Sector context
    spy = market.get("spy", {})
    vix = market.get("vix", {})

    # Analyst consensus summary
    total_analysts = (
        (analyst.get("strong_buy") or 0) +
        (analyst.get("buy") or 0) +
        (analyst.get("hold") or 0) +
        (analyst.get("sell") or 0) +
        (analyst.get("strong_sell") or 0)
    )
    analyst_str = (
        f"  Strong Buy: {analyst.get('strong_buy', 0)}, Buy: {analyst.get('buy', 0)}, "
        f"Hold: {analyst.get('hold', 0)}, Sell: {analyst.get('sell', 0)+analyst.get('strong_sell', 0)} "
        f"(of {total_analysts} analysts). "
        f"Mean target: ${analyst.get('target_mean', 'N/A')}, "
        f"range ${analyst.get('target_low', 'N/A')}–${analyst.get('target_high', 'N/A')}"
    ) if total_analysts else "  No analyst data."

    return f"""=== {ticker} — {holding.get('name', ticker)} ===
URGENCY FLAGS: {', '.join(urgency_flags) if urgency_flags else 'none'}

POSITION:
  Shares: {holding.get('shares', 0):.4f}
  Current price: ${holding.get('current_price', 0):.2f}
  Market value: ${holding.get('market_value', 0):,.2f}
  Portfolio weight: {holding.get('portfolio_weight_pct', 0):.1f}%
  Avg cost: ${holding.get('avg_cost', 0):.2f}
  Unrealized P&L: ${holding.get('unrealized_pnl', 0):+,.2f} ({holding.get('unrealized_pnl_pct', 0):+.1f}%)
  Day change: {holding.get('day_change_pct', quote.get('change_pct', 0)):+.2f}%

PRICE & MOMENTUM:
  52-week high: ${fundamentals.get('week52_high', 'N/A')}
  52-week low: ${fundamentals.get('week52_low', 'N/A')}
  1-month momentum: {momentum.get('momentum_1m_pct', 'N/A')}%
  3-month momentum: {momentum.get('momentum_3m_pct', 'N/A')}%
  12-month momentum: {momentum.get('momentum_12m_pct', 'N/A')}%
  12m-minus-1m momentum (academically validated): {momentum.get('momentum_12m_minus_1m', 'N/A')}%
  Beta: {fundamentals.get('beta', 'N/A')}

FUNDAMENTALS:
  P/E (normalized): {fundamentals.get('pe_ratio', 'N/A')}
  P/S: {fundamentals.get('ps_ratio', 'N/A')}
  P/B: {fundamentals.get('pb_ratio', 'N/A')}
  Revenue growth (TTM YoY): {fundamentals.get('revenue_growth_1y', 'N/A')}
  Gross margin: {fundamentals.get('gross_margin', 'N/A')}
  Operating margin: {fundamentals.get('operating_margin', 'N/A')}
  ROE: {fundamentals.get('roe', 'N/A')}
  EPS surprise trend (last 4 qtrs): {surprise_str}

UPCOMING EARNINGS: {'YES — ' + earnings_info['date'] + (f', EPS est: {earnings_info["eps_estimate"]}' if earnings_info.get('eps_estimate') else '') if earnings_info else 'None in next 30 days'}

ANALYST CONSENSUS (use as weak signal only):
{analyst_str}
  Revision direction (this month vs last): {analyst.get('revision_direction', 'N/A')} ({analyst.get('curr_bullish_count', 'N/A')} bullish now vs {analyst.get('prev_bullish_count', 'N/A')} prior month)

SHORT INTEREST:
  Short ratio (days to cover): {td.get('short_interest', {}).get('short_ratio', 'N/A')}
  Short % of float: {td.get('short_interest', {}).get('short_pct_float', 'N/A')}

OPTIONS MARKET SIGNAL (IV skew — informed money):
  ATM put IV minus call IV: {td.get('iv_skew', {}).get('iv_skew', 'N/A')} (positive = puts expensive = bearish informed flow; negative = calls expensive = bullish)
  ATM call IV: {td.get('iv_skew', {}).get('atm_call_iv', 'N/A')} | ATM put IV: {td.get('iv_skew', {}).get('atm_put_iv', 'N/A')}

MARKET CONTEXT:
  SPY week: {spy.get('week_pct', 'N/A')}%, month: {spy.get('month_pct', 'N/A')}%
  VIX: {vix.get('price', 'N/A')}
  Fed funds rate: {macro.get('fed_funds_rate', 'N/A')}%
  10yr treasury: {macro.get('10yr_treasury', 'N/A')}%

RECENT NEWS:
{news_lines}"""


def _build_prompt(
    ticker_context: str,
    portfolio_total: float,
    existing_lessons: list[str],
) -> str:
    lessons_section = ""
    if existing_lessons:
        lessons_section = "\nPAST PERFORMANCE LESSONS (from EvalAgent):\n" + "\n".join(
            f"  - {l}" for l in existing_lessons[-5:]  # Last 5 lessons
        ) + "\n"

    return f"""Analyze the following stock position and produce a recommendation.

{ticker_context}

PORTFOLIO TOTAL VALUE: ${portfolio_total:,.2f}
{lessons_section}
Produce your analysis in this exact JSON format:

{{
  "ticker": "<ticker>",
  "action": "<buy|trim|hold|watch>",
  "conviction": "<high|medium|low>",
  "bull_case": "<2-4 sentences: strongest honest argument for this position>",
  "bear_case": "<2-4 sentences: strongest honest argument against this position>",
  "synthesis": "<2-3 sentences: weigh bull vs bear, explain your recommendation>",
  "position_note": "<1 sentence: anything specific about this position size or concentration>",
  "key_signals": ["<signal 1>", "<signal 2>", "<signal 3>"],
  "predicted_horizon_days": <integer>,
  "expiry_reason": "<why this recommendation expires in that timeframe>"
}}"""


def _call_llm(prompt: str) -> dict[str, Any]:
    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
    response = client.messages.create(
        model=MODEL,
        # Adaptive thinking spends tokens inside max_tokens; headroom prevents
        # a truncated JSON body after a long reasoning pass.
        max_tokens=6000,
        system=[{
            "type": "text",
            "text": SYSTEM_PROMPT,
            # Identical across every per-ticker call in a run; cached prefix
            # reads bill at ~10% of input price.
            "cache_control": {"type": "ephemeral"},
        }],
        thinking={"type": "adaptive"},
        messages=[{"role": "user", "content": prompt}],
    )
    raw = next(b.text for b in response.content if b.type == "text").strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    return json.loads(raw)


def _write_recommendation(
    rec: dict[str, Any],
    entry_price: float,
    regime: str = "unknown",
    context: dict[str, Any] | None = None,
) -> int:
    """Write a recommendation + full context snapshot to SQLite. Returns the new row ID."""
    import sqlite3
    now = datetime.now(timezone.utc).isoformat()
    ctx = context or {}
    with get_connection() as conn:
      try:
        cursor = conn.execute(
            """INSERT INTO recommendations
               (ticker, action, conviction, bull_case, bear_case, synthesis,
                position_note, key_signals, predicted_horizon_days, expiry_reason,
                entry_price, issued_at, regime,
                spy_20d_pct, vix_at_issue, sector, asset_type,
                pe_at_issue, momentum_1m, momentum_3m, momentum_12m,
                momentum_12m_minus_1m,
                revenue_growth, gross_margin, analyst_buy_pct,
                analyst_revision, short_ratio, short_pct_float, iv_skew,
                unrealized_pnl_pct, portfolio_weight_pct)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                       ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                rec["ticker"],
                rec["action"],
                rec["conviction"],
                rec["bull_case"],
                rec["bear_case"],
                rec["synthesis"],
                rec.get("position_note", ""),
                json.dumps(rec.get("key_signals", [])),
                int(rec["predicted_horizon_days"]),
                rec["expiry_reason"],
                entry_price,
                now,
                regime,
                ctx.get("spy_20d_pct"),
                ctx.get("vix_at_issue"),
                ctx.get("sector"),
                ctx.get("asset_type"),
                ctx.get("pe_at_issue"),
                ctx.get("momentum_1m"),
                ctx.get("momentum_3m"),
                ctx.get("momentum_12m"),
                ctx.get("momentum_12m_minus_1m"),
                ctx.get("revenue_growth"),
                ctx.get("gross_margin"),
                ctx.get("analyst_buy_pct"),
                ctx.get("analyst_revision"),
                ctx.get("short_ratio"),
                ctx.get("short_pct_float"),
                ctx.get("iv_skew"),
                ctx.get("unrealized_pnl_pct"),
                ctx.get("portfolio_weight_pct"),
            ),
        )
        return cursor.lastrowid
      except sqlite3.IntegrityError:
        # Unique index: one open rec per ticker per class. An open (likely
        # expired-but-ungraded) rec already exists — skip instead of duplicating.
        print(f"  Skipping {rec['ticker']}: an open recommendation already exists (awaiting eval).")
        return -1


def _build_watchlist_context(
    ticker: str,
    sector: str,
    td: dict[str, Any],
    market: dict[str, Any],
    macro: dict[str, Any],
) -> str:
    """Context block for a non-held watchlist ticker — entry evaluation framing."""
    quote        = td.get("quote", {})
    fundamentals = td.get("fundamentals", {})
    analyst      = td.get("analyst", {})
    news         = td.get("news", [])
    eps_surprises = td.get("eps_surprises", [])
    momentum     = td.get("momentum", {})

    surprise_str = "N/A"
    if eps_surprises:
        trend = []
        for e in eps_surprises:
            s = e.get("surprise_pct")
            trend.append(f"{'+' if s and s >= 0 else ''}{s:.1f}%" if s is not None else "N/A")
        surprise_str = " -> ".join(trend) + " (oldest->newest)"

    news_lines = "\n".join(
        f"  - [{n.get('source', '?')}] {n.get('headline', '')}"
        for n in news[:5]
    ) or "  No recent news."

    spy  = market.get("spy", {})
    vix  = market.get("vix", {})

    total_analysts = sum(
        (analyst.get(k) or 0)
        for k in ("strong_buy", "buy", "hold", "sell", "strong_sell")
    )
    analyst_str = (
        f"  Strong Buy: {analyst.get('strong_buy', 0)}, Buy: {analyst.get('buy', 0)}, "
        f"Hold: {analyst.get('hold', 0)}, Sell: {analyst.get('sell', 0) + analyst.get('strong_sell', 0)} "
        f"(of {total_analysts}). "
        f"Revision: {analyst.get('revision_direction', 'N/A')}"
    ) if total_analysts else "  No analyst data."

    cur_price = momentum.get("current_price") or quote.get("price") or 0
    high_52w  = fundamentals.get("week52_high", "N/A")
    low_52w   = fundamentals.get("week52_low",  "N/A")

    pct_from_high = pct_from_low = "N/A"
    if cur_price and isinstance(high_52w, (int, float)) and high_52w:
        pct_from_high = f"{(cur_price - high_52w) / high_52w * 100:+.1f}%"
    if cur_price and isinstance(low_52w, (int, float)) and low_52w:
        pct_from_low  = f"{(cur_price - low_52w)  / low_52w  * 100:+.1f}%"

    return f"""=== {ticker} — WATCHLIST CANDIDATE ===
SECTOR: {sector}
NOT currently held — evaluate as a potential new position.

PRICE & MOMENTUM:
  Current price: ${cur_price:.2f}
  52-week high: ${high_52w}  ({pct_from_high} from high)
  52-week low:  ${low_52w}   ({pct_from_low} from low)
  1-month momentum: {momentum.get('momentum_1m_pct', 'N/A')}%
  3-month momentum: {momentum.get('momentum_3m_pct', 'N/A')}%
  12-month momentum: {momentum.get('momentum_12m_pct', 'N/A')}%
  Beta: {fundamentals.get('beta', 'N/A')}

FUNDAMENTALS:
  P/E: {fundamentals.get('pe_ratio', 'N/A')}
  P/S: {fundamentals.get('ps_ratio', 'N/A')}
  Revenue growth (TTM YoY): {fundamentals.get('revenue_growth_1y', 'N/A')}
  Gross margin: {fundamentals.get('gross_margin', 'N/A')}
  Operating margin: {fundamentals.get('operating_margin', 'N/A')}
  EPS surprise trend (last 4 qtrs): {surprise_str}

ANALYST CONSENSUS:
{analyst_str}

SHORT INTEREST:
  Short ratio (days to cover): {td.get('short_interest', {}).get('short_ratio', 'N/A')}
  Short % of float: {td.get('short_interest', {}).get('short_pct_float', 'N/A')}

MARKET CONTEXT:
  SPY week: {spy.get('week_pct', 'N/A')}%, month: {spy.get('month_pct', 'N/A')}%
  VIX: {vix.get('price', 'N/A')}
  Fed funds rate: {macro.get('fed_funds_rate', 'N/A')}%
  10yr treasury: {macro.get('10yr_treasury', 'N/A')}%

RECENT NEWS:
{news_lines}"""


def _build_discovery_prompt(ticker_context: str, existing_lessons: list[str]) -> str:
    lessons_section = ""
    if existing_lessons:
        lessons_section = "\nPAST PERFORMANCE LESSONS (from EvalAgent):\n" + "\n".join(
            f"  - {l}" for l in existing_lessons[-5:]
        ) + "\n"

    return f"""Evaluate the following as a potential new stock entry — this is NOT a current holding.

{ticker_context}
{lessons_section}
Frame your analysis around the question: "Should we BUY this now, or WATCH for a better entry?"
Use 'buy' only if 2+ signals from different strategy families align.
Use 'watch' if the setup is forming but entry timing is unclear.
Use 'hold' or 'trim' only for currently held positions — use 'watch' here if signals are mixed.

Produce your analysis in this exact JSON format:
{{
  "ticker": "<ticker>",
  "action": "<buy|watch>",
  "conviction": "<high|medium|low>",
  "bull_case": "<2-3 sentences: strongest argument for buying now>",
  "bear_case": "<2-3 sentences: key risks to this entry>",
  "synthesis": "<2-3 sentences: weigh signals, state expected alpha vs SPY and why>",
  "position_note": "<1 sentence: suggested position size or entry approach>",
  "key_signals": ["<signal 1>", "<signal 2>", "<signal 3>"],
  "predicted_horizon_days": <integer>,
  "expiry_reason": "<why this setup expires in that timeframe>"
}}"""


def run_discovery(
    research_package: dict[str, Any],
    existing_lessons: list[str] | None = None,
    max_candidates: int = 6,
) -> list[dict[str, Any]]:
    """
    Evaluate top watchlist candidates as potential new entries.

    Reads watchlist_data and watchlist_ranked from the research package,
    runs the analyst on the top max_candidates, and writes results to the
    recommendations table (portfolio_weight_pct = NULL signals discovery pick).

    Returns list of opportunity dicts.
    """
    init_db()
    lessons = existing_lessons or []

    watchlist_data   = research_package.get("watchlist_data", {})
    watchlist_ranked = research_package.get("watchlist_ranked", [])
    market           = research_package.get("market", {})
    macro            = research_package.get("macro", {})

    if not watchlist_ranked:
        print("  Discovery: no watchlist candidates found.")
        return []

    # Skip tickers that already have a fresh open discovery rec
    REANALYSIS_BUFFER_DAYS = 5
    now = datetime.now(timezone.utc)
    with get_connection() as conn:
        open_discovery = [
            dict(r) for r in conn.execute(
                "SELECT ticker, issued_at, predicted_horizon_days FROM recommendations "
                "WHERE closed_at IS NULL AND portfolio_weight_pct IS NULL"
            ).fetchall()
        ]
    fresh_discovery: set[str] = set()
    for r in open_discovery:
        issued = datetime.fromisoformat(r["issued_at"])
        due_at = issued + timedelta(days=r["predicted_horizon_days"])
        if (due_at - now).days > REANALYSIS_BUFFER_DAYS:
            fresh_discovery.add(r["ticker"])

    regime_info    = get_market_regime(market)
    current_regime = regime_info["regime"]
    opportunities  = []

    candidates_to_run = [
        c for c in watchlist_ranked[:max_candidates]
        if c["ticker"] not in fresh_discovery
    ]

    if fresh_discovery:
        skipped = [c["ticker"] for c in watchlist_ranked[:max_candidates] if c["ticker"] in fresh_discovery]
        if skipped:
            print(f"  Discovery: skipping {', '.join(skipped)} — fresh open recs exist.")

    for candidate in candidates_to_run:
        ticker = candidate["ticker"]
        sector = candidate["sector"]
        td     = watchlist_data.get(ticker, {})

        print(f"  Discovery: analyzing {ticker} ({sector}, score={candidate['score']:.1f})...")
        try:
            context = _build_watchlist_context(ticker, sector, td, market, macro)
            prompt  = _build_discovery_prompt(context, lessons)
            rec     = _call_llm(prompt)

            required = {"ticker", "action", "conviction", "bull_case", "bear_case",
                        "synthesis", "predicted_horizon_days", "expiry_reason"}
            if not required.issubset(rec.keys()):
                raise ValueError(f"Missing fields: {required - rec.keys()}")
            if rec["action"] not in {"buy", "watch", "hold", "trim"}:
                rec["action"] = "watch"
            if rec["conviction"] not in {"high", "medium", "low"}:
                rec["conviction"] = "low"

            entry_price = td.get("momentum", {}).get("current_price") or (
                td.get("quote", {}).get("price") or 0
            )
            fundamentals  = td.get("fundamentals", {})
            momentum_data = td.get("momentum", {})
            analyst_data  = td.get("analyst", {}) if isinstance(td.get("analyst"), dict) else {}
            short_data    = td.get("short_interest", {}) if isinstance(td.get("short_interest"), dict) else {}

            context_snapshot = {
                "spy_20d_pct":           regime_info.get("spy_20d_pct"),
                "vix_at_issue":          regime_info.get("vix"),
                "sector":                sector,
                "asset_type":            "EQUITY",
                "pe_at_issue":           fundamentals.get("pe_ratio"),
                "momentum_1m":           momentum_data.get("momentum_1m_pct"),
                "momentum_3m":           momentum_data.get("momentum_3m_pct"),
                "momentum_12m":          momentum_data.get("momentum_12m_pct"),
                "momentum_12m_minus_1m": momentum_data.get("momentum_12m_minus_1m"),
                "revenue_growth":        fundamentals.get("revenue_growth_1y"),
                "gross_margin":          fundamentals.get("gross_margin"),
                "analyst_buy_pct":       None,
                "analyst_revision":      analyst_data.get("revision_direction"),
                "short_ratio":           short_data.get("short_ratio"),
                "short_pct_float":       short_data.get("short_pct_float"),
                "iv_skew":               None,
                "unrealized_pnl_pct":    None,
                "portfolio_weight_pct":  None,   # NULL = discovery pick, not a holding
            }

            rec_id = _write_recommendation(rec, entry_price, regime=current_regime, context=context_snapshot)
            rec["_db_id"]        = rec_id
            rec["_sector"]       = sector
            rec["_score"]        = candidate["score"]
            rec["_entry_price"]  = entry_price
            rec["_regime"]       = current_regime
            opportunities.append(rec)

        except Exception as e:
            print(f"  Warning: discovery failed for {ticker}: {e}")

    return opportunities


def run(
    research_package: dict[str, Any],
    existing_lessons: list[str] | None = None,
    max_tickers: int = 10,
) -> list[dict[str, Any]]:
    """
    Run the AnalystAgent over the research package.

    Args:
        research_package: output from ResearchAgent.run()
        existing_lessons: text lessons from EvalAgent (Phase 3)
        max_tickers: cap analysis to top N by urgency (avoids runaway API cost)

    Returns:
        List of recommendation dicts (also written to SQLite).
    """
    init_db()
    lessons = existing_lessons or []

    portfolio = research_package["portfolio"]
    ticker_data = research_package.get("ticker_data", {})
    upcoming_earnings = research_package.get("upcoming_earnings", [])
    market = research_package.get("market", {})
    macro = research_package.get("macro", {})
    priority = research_package.get("priority", [])

    holdings_map = {h["ticker"]: h for h in portfolio["holdings"]}
    total_value = portfolio["total_value"]

    # Build a map of tickers that already have a fresh open recommendation.
    # "Fresh" = more than REANALYSIS_BUFFER_DAYS left on the predicted horizon.
    # We skip those to avoid accumulating duplicate open recs on every daily run.
    REANALYSIS_BUFFER_DAYS = 5
    now = datetime.now(timezone.utc)
    with get_connection() as conn:
        open_recs = [
            dict(r) for r in conn.execute(
                "SELECT ticker, issued_at, predicted_horizon_days FROM recommendations WHERE closed_at IS NULL"
            ).fetchall()
        ]
    fresh_tickers: set[str] = set()
    for r in open_recs:
        issued = datetime.fromisoformat(r["issued_at"])
        due_at = issued + timedelta(days=r["predicted_horizon_days"])
        days_remaining = (due_at - now).days
        if days_remaining > REANALYSIS_BUFFER_DAYS:
            fresh_tickers.add(r["ticker"])

    if fresh_tickers:
        print(f"  Skipping {len(fresh_tickers)} ticker(s) with fresh open recs: {', '.join(sorted(fresh_tickers))}")

    # Detect current market regime — tagged on every recommendation for eval tracking
    regime_info = get_market_regime(market)
    current_regime = regime_info["regime"]
    print(f"  Market regime: {regime_info['label']}")

    recommendations = []

    for item in priority[:max_tickers]:
        ticker = item["ticker"]
        urgency_flags = item.get("urgency_flags", [])
        holding = holdings_map.get(ticker, {})
        td = ticker_data.get(ticker, {})

        if ticker in fresh_tickers:
            print(f"  Skipping {ticker} — open recommendation still fresh (>{REANALYSIS_BUFFER_DAYS}d remaining).")
            continue

        print(f"  Analyzing {ticker} (urgency rank {item['urgency_rank']})...")

        try:
            context = _build_ticker_context(
                ticker=ticker,
                holding=holding,
                td=td,
                upcoming_earnings=upcoming_earnings,
                market=market,
                macro=macro,
                urgency_flags=urgency_flags,
            )
            prompt = _build_prompt(context, total_value, lessons)
            rec = _call_llm(prompt)

            # Validate required fields
            required = {"ticker", "action", "conviction", "bull_case", "bear_case",
                        "synthesis", "predicted_horizon_days", "expiry_reason"}
            if not required.issubset(rec.keys()):
                raise ValueError(f"Missing fields in LLM output: {required - rec.keys()}")
            if rec["action"] not in {"buy", "trim", "hold", "watch"}:
                rec["action"] = "hold"
            if rec["conviction"] not in {"high", "medium", "low"}:
                rec["conviction"] = "medium"

            entry_price = holding.get("current_price", 0)

            _maybe_shadow_ab(ticker, prompt, rec, entry_price, current_regime)

            # Build context snapshot from already-fetched research data (zero extra API calls)
            fundamentals = td.get("fundamentals", {})
            momentum_data = td.get("momentum", {}) if isinstance(td.get("momentum"), dict) else {}
            analyst_data = td.get("analyst", {}) if isinstance(td.get("analyst"), dict) else {}
            asset_type = holding.get("asset_type", "EQUITY")

            total_analysts = sum(
                (analyst_data.get(k) or 0)
                for k in ("strong_buy", "buy", "hold", "sell", "strong_sell")
            )
            bullish = (analyst_data.get("strong_buy") or 0) + (analyst_data.get("buy") or 0)
            analyst_buy_pct = round(bullish / total_analysts * 100, 1) if total_analysts else None

            short_data  = td.get("short_interest", {}) if isinstance(td.get("short_interest"), dict) else {}
            iv_data     = td.get("iv_skew", {}) if isinstance(td.get("iv_skew"), dict) else {}
            analyst_rev = analyst_data.get("revision_direction") if isinstance(analyst_data, dict) else None

            context_snapshot = {
                "spy_20d_pct":          regime_info.get("spy_20d_pct"),
                "vix_at_issue":         regime_info.get("vix"),
                "sector":               _classify_sector(ticker, asset_type),
                "asset_type":           asset_type,
                "pe_at_issue":          fundamentals.get("pe_ratio"),
                "momentum_1m":          momentum_data.get("momentum_1m_pct"),
                "momentum_3m":          momentum_data.get("momentum_3m_pct"),
                "momentum_12m":         momentum_data.get("momentum_12m_pct"),
                "momentum_12m_minus_1m": momentum_data.get("momentum_12m_minus_1m"),
                "revenue_growth":       fundamentals.get("revenue_growth_1y"),
                "gross_margin":         fundamentals.get("gross_margin"),
                "analyst_buy_pct":      analyst_buy_pct,
                "analyst_revision":     analyst_rev,
                "short_ratio":          short_data.get("short_ratio"),
                "short_pct_float":      short_data.get("short_pct_float"),
                "iv_skew":              iv_data.get("iv_skew"),
                "unrealized_pnl_pct":   holding.get("unrealized_pnl_pct"),
                "portfolio_weight_pct": holding.get("portfolio_weight_pct"),
            }

            rec_id = _write_recommendation(rec, entry_price, regime=current_regime, context=context_snapshot)
            rec["_db_id"] = rec_id
            rec["_regime"] = current_regime
            rec["_context"] = context_snapshot
            rec["_entry_price"] = entry_price
            rec["_holding"] = holding

            recommendations.append(rec)

        except Exception as e:
            print(f"  Warning: AnalystAgent failed for {ticker}: {e}")
            recommendations.append({
                "ticker": ticker,
                "action": "hold",
                "conviction": "low",
                "bull_case": "Analysis unavailable.",
                "bear_case": "Analysis unavailable.",
                "synthesis": f"Error during analysis: {e}",
                "predicted_horizon_days": 1,
                "expiry_reason": "Error fallback",
                "_error": str(e),
            })

    return recommendations
