"""
MetaCriticAgent — analyzes backtest performance and generates improvement suggestions.

Receives the full set of evaluated backtest predictions and produces structured,
evidence-backed suggestions for improving the AnalystAgent's reasoning.

Focuses on:
  - Alpha vs SPY as the primary success metric (not just directional accuracy)
  - Systematic biases across signal types, sectors, and conviction levels
  - Horizon accuracy: does the predicted timeframe match when moves occurred?
  - Bull/bear case quality: which stated risks actually materialized?
  - Regime-specific performance patterns
"""

import json
import os
import random
from collections import Counter, defaultdict
from typing import Any

import anthropic

MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")

SYSTEM_PROMPT = """You are a senior quantitative analyst auditing an AI stock prediction system.

Primary metric: alpha vs SPY. Directional accuracy alone is insufficient — the agent must
beat the index to justify active management. A 65% accurate system that underperforms SPY
is useless.

Your job:
1. Identify systematic biases (over-bullish on growth names, poor trim discipline, etc.)
2. Find which signals the agent over- or under-weights relative to outcomes
3. Check conviction calibration: high conviction should outperform low conviction
4. Identify regime dependencies the agent is blind to
5. Look for patterns in the bull/bear cases that turned out to be wrong

Output ONLY valid JSON. No markdown, no explanation outside JSON."""


def _build_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate statistics from all evaluated predictions."""
    evaluated = [r for r in results if r.get("direction_correct") is not None]
    if not evaluated:
        return {}

    total = len(evaluated)
    correct = sum(1 for r in evaluated if r["direction_correct"])
    all_alphas = [r["alpha_pct"] for r in evaluated if r.get("alpha_pct") is not None]

    def stats(recs: list[dict]) -> dict[str, Any]:
        n = len(recs)
        hit = sum(1 for r in recs if r["direction_correct"])
        avg_ret = sum(r["actual_return_pct"] for r in recs) / n
        alphas = [r["alpha_pct"] for r in recs if r.get("alpha_pct") is not None]
        return {
            "count":           n,
            "accuracy_pct":    round(hit / n * 100, 1),
            "avg_return_pct":  round(avg_ret, 2),
            "avg_alpha_pct":   round(sum(alphas) / len(alphas), 2) if alphas else None,
            "pct_beat_spy":    round(sum(1 for a in alphas if a > 0) / len(alphas) * 100, 1) if alphas else None,
        }

    by_action:     defaultdict[str, list] = defaultdict(list)
    by_conviction: defaultdict[str, list] = defaultdict(list)
    by_sector:     defaultdict[str, list] = defaultdict(list)
    by_ticker:     defaultdict[str, list] = defaultdict(list)

    for r in evaluated:
        by_action[r["action"]].append(r)
        by_conviction[r["conviction"]].append(r)
        sec = r.get("sector") or ("portfolio" if r.get("is_holding") else "misc")
        by_sector[sec].append(r)
        by_ticker[r["ticker"]].append(r)

    ticker_perf = {
        t: {**stats(recs), "dominant_action": Counter(r["action"] for r in recs).most_common(1)[0][0]}
        for t, recs in by_ticker.items()
    }
    ranked = sorted(ticker_perf.items(), key=lambda x: (x[1].get("avg_alpha_pct") or -999))

    dates = sorted(set(r["as_of_date"] for r in evaluated))
    return {
        "window":               f"{dates[0]} to {dates[-1]}" if dates else "unknown",
        "total_evaluated":      total,
        "overall_accuracy_pct": round(correct / total * 100, 1),
        "avg_return_pct":       round(sum(r["actual_return_pct"] for r in evaluated) / total, 2),
        "avg_alpha_pct":        round(sum(all_alphas) / len(all_alphas), 2) if all_alphas else None,
        "pct_beat_spy":         round(sum(1 for a in all_alphas if a > 0) / len(all_alphas) * 100, 1) if all_alphas else None,
        "by_action":            {k: stats(v) for k, v in sorted(by_action.items())},
        "by_conviction":        {k: stats(v) for k, v in sorted(by_conviction.items())},
        "by_sector":            {k: stats(v) for k, v in sorted(by_sector.items())},
        "worst_tickers":        [{"ticker": t, **s} for t, s in ranked[:5]],
        "best_tickers":         [{"ticker": t, **s} for t, s in ranked[-5:][::-1]],
    }


def _sample_predictions(results: list[dict[str, Any]], n: int = 36) -> list[dict[str, Any]]:
    """
    Balanced sample: worst alpha, best alpha, and a random cross-section.
    Includes reasoning (bull/bear/synthesis) so MetaCritic can spot logic failures.
    """
    evaluated = [r for r in results if r.get("direction_correct") is not None and r.get("alpha_pct") is not None]
    sorted_alpha = sorted(evaluated, key=lambda r: r["alpha_pct"])

    worst = sorted_alpha[:10]
    best  = sorted_alpha[-10:]
    rest  = [r for r in evaluated if r not in worst and r not in best]
    mid   = random.sample(rest, min(16, len(rest))) if rest else []
    sample = worst + best + mid

    return [
        {
            "ticker":            r["ticker"],
            "sector":            r.get("sector"),
            "is_holding":        bool(r.get("is_holding")),
            "date":              r["as_of_date"],
            "action":            r["action"],
            "conviction":        r["conviction"],
            "horizon_days":      r["predicted_horizon_days"],
            "bull_case":         (r.get("bull_case") or "")[:220],
            "bear_case":         (r.get("bear_case") or "")[:220],
            "synthesis":         (r.get("synthesis") or "")[:150],
            "actual_return_pct": round(r["actual_return_pct"], 2),
            "alpha_pct":         round(r["alpha_pct"], 2),
            "correct":           bool(r["direction_correct"]),
        }
        for r in sample[:n]
    ]


def run(
    results: list[dict[str, Any]],
    existing_beliefs: list[dict[str, Any]] | None = None,
    existing_lessons: list[str] | None = None,
    current_system_prompt: str = "",
) -> dict[str, Any]:
    """
    Analyze backtest results and return structured improvement suggestions.

    Returns:
        {
          "overall_assessment": str,
          "key_patterns": [str],
          "improvements": [
            {
              "id": str,
              "priority": "high|medium|low",
              "category": str,
              "title": str,
              "current_behavior": str,
              "suggested_change": str,   # verbatim text to inject into agent
              "evidence": str,
              "expected_impact": str,
            }
          ]
        }
    """
    summary = _build_summary(results)
    sample  = _sample_predictions(results)

    belief_lines = ""
    if existing_beliefs:
        active = [b for b in existing_beliefs if b.get("status") == "active"][:15]
        belief_lines = "\n".join(
            f"  [{b['belief_id']}] conf={b['confidence']:.2f} "
            f"({b['times_confirmed']}✓/{b['times_refuted']}✗): {b['statement'][:140]}"
            for b in active
        )

    lesson_lines = "\n".join(f"  - {l[:180]}" for l in (existing_lessons or [])[-5:])

    prompt = f"""Audit this AI stock prediction system's 60-day backtest performance.
Identify systematic errors and generate specific, actionable improvements.

PERFORMANCE SUMMARY:
{json.dumps(summary, indent=2)}

SAMPLE PREDICTIONS (worst/best/random — with full reasoning and outcomes):
{json.dumps(sample, indent=2)}

ACTIVE BELIEF REGISTRY (already known — do not duplicate):
{belief_lines or "  Empty — this is the first improvement round."}

RECENTLY APPLIED LESSONS (do not repeat):
{lesson_lines or "  None."}

CURRENT ANALYST AGENT SYSTEM PROMPT (excerpt — what the agent currently follows):
{current_system_prompt[:1800]}

Produce your analysis as this exact JSON:
{{
  "overall_assessment": "<3-4 sentences: what the agent does right and wrong — be specific with numbers>",
  "key_patterns": [
    "<pattern 1 — with specific numbers from the data>",
    "<pattern 2>",
    "<pattern 3>"
  ],
  "improvements": [
    {{
      "id": "IMP_001",
      "priority": "high | medium | low",
      "category": "system_prompt_rule | signal_weighting | sector_guidance | conviction_calibration | horizon_adjustment | regime_awareness",
      "title": "<5-8 word title>",
      "current_behavior": "<what the agent does now, concisely>",
      "suggested_change": "<the exact rule or guideline text — written so it can be injected verbatim into the agent's system prompt>",
      "evidence": "<specific numbers from the backtest: sample sizes, percentages, alpha figures>",
      "expected_impact": "<which metric improves and by how much>"
    }}
  ]
}}

Requirements:
- Generate 5-8 improvements, ordered high → low priority
- Each must cite specific numbers (n >= 10 data points to claim a pattern)
- Each must be generalizable beyond individual tickers
- suggested_change must be written as a direct instruction the agent can follow
- Do NOT duplicate anything already in the belief registry or applied lessons
- Focus on alpha vs SPY, not just directional accuracy"""

    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
    resp = client.messages.create(
        model=MODEL,
        max_tokens=8000,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = resp.content[0].text.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    return json.loads(raw)
