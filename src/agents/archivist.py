"""
ArchivistAgent — maintains the belief registry across improvement rounds.

Two responsibilities:

  SCORE MODE (before MetaCritic):
    After each new backtest, re-test all existing active beliefs against the new
    performance data. Beliefs that hold up gain confidence; beliefs the data
    contradicts lose confidence. Beliefs that fall below 0.15 are marked refuted.

  WRITE MODE (after Validator approval):
    Converts approved/modified improvements into formal beliefs in the registry.
    New beliefs start at confidence 0.5 — they need empirical testing to prove out.

The Validator reads the registry before making decisions, so the Archivist must
keep it clean, accurate, and current.
"""

import json
import os
from datetime import datetime, timezone
from typing import Any

import anthropic

from src.db.schema import get_connection

MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")


# ── Registry reads ────────────────────────────────────────────────────────────

def get_active_beliefs() -> list[dict[str, Any]]:
    """All non-refuted beliefs, sorted by confidence descending."""
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM belief_registry WHERE status != 'refuted' ORDER BY confidence DESC"
        ).fetchall()
    return [dict(r) for r in rows]


def get_all_beliefs() -> list[dict[str, Any]]:
    """All beliefs including refuted, for full context."""
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM belief_registry ORDER BY confidence DESC"
        ).fetchall()
    return [dict(r) for r in rows]


def get_belief_summary_text() -> str:
    """Formatted one-liner per belief for use in prompts."""
    beliefs = get_all_beliefs()
    if not beliefs:
        return "Belief registry is empty — this is the first improvement round."
    lines = []
    for b in beliefs[:25]:
        bar_n = min(15, int(b["confidence"] * 15))
        bar   = "█" * bar_n + "░" * (15 - bar_n)
        lines.append(
            f"[{b['belief_id']}] {bar} {b['confidence']:.2f} "
            f"({b['times_confirmed']}✓/{b['times_refuted']}✗) [{b['status']}]: "
            f"{b['statement'][:100]}"
        )
    return "\n".join(lines)


# ── Belief scoring ─────────────────────────────────────────────────────────────

def _score_beliefs_llm(
    beliefs: list[dict[str, Any]],
    summary: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Use LLM to score existing beliefs against the latest backtest summary.
    Returns list of {belief_id, result, evidence} dicts.
    result: "confirmed" | "refuted" | "neutral"
    """
    if not beliefs or not summary:
        return []

    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

    belief_lines = "\n".join(
        f"  [{b['belief_id']}] (conf={b['confidence']:.2f}): {b['statement']}"
        for b in beliefs[:20]
    )

    prompt = f"""You are checking whether established beliefs about stock prediction are confirmed or refuted by new backtest data.

NEW BACKTEST PERFORMANCE DATA:
{json.dumps(summary, indent=2)}

BELIEFS TO SCORE:
{belief_lines}

For each belief, determine whether the new backtest data:
- "confirmed": the data is consistent with this belief holding true
- "refuted": the data clearly contradicts this belief
- "neutral": insufficient data in this backtest to meaningfully test this belief

Return JSON:
{{
  "scores": [
    {{
      "belief_id": "BELIEF_001",
      "result": "confirmed | refuted | neutral",
      "evidence": "<1 sentence citing specific numbers from the backtest summary>"
    }}
  ]
}}

Be conservative: only mark "confirmed" or "refuted" if the evidence is clear.
When in doubt, use "neutral"."""

    resp = client.messages.create(
        model=MODEL,
        max_tokens=1500,
        system="Output only valid JSON. No markdown.",
        messages=[{"role": "user", "content": prompt}],
    )
    raw = resp.content[0].text.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    data = json.loads(raw)
    return data.get("scores", [])


def score_beliefs(results: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    """
    Score all active beliefs against new backtest data. Updates confidence in DB.
    Marks beliefs as refuted if confidence drops below 0.15.
    """
    beliefs = get_active_beliefs()
    if not beliefs:
        return

    print(f"  Scoring {len(beliefs)} beliefs against new backtest data...")
    scores = _score_beliefs_llm(beliefs, summary)

    now = datetime.now(timezone.utc).isoformat()
    confirmed_n = refuted_n = neutral_n = 0

    with get_connection() as conn:
        for score in scores:
            bid    = score.get("belief_id")
            result = score.get("result")
            if not bid or result not in ("confirmed", "refuted", "neutral"):
                continue

            if result == "confirmed":
                conn.execute(
                    """UPDATE belief_registry SET
                       times_tested    = times_tested + 1,
                       times_confirmed = times_confirmed + 1,
                       confidence      = MIN(0.97, confidence + 0.06),
                       last_updated    = ?
                       WHERE belief_id = ?""",
                    (now, bid),
                )
                confirmed_n += 1
            elif result == "refuted":
                conn.execute(
                    """UPDATE belief_registry SET
                       times_tested  = times_tested + 1,
                       times_refuted = times_refuted + 1,
                       confidence    = MAX(0.03, confidence - 0.12),
                       last_updated  = ?
                       WHERE belief_id = ?""",
                    (now, bid),
                )
                # Auto-refute if confidence collapses
                conn.execute(
                    "UPDATE belief_registry SET status = 'refuted' WHERE belief_id = ? AND confidence < 0.15",
                    (bid,),
                )
                refuted_n += 1
            elif result == "neutral":
                conn.execute(
                    "UPDATE belief_registry SET times_tested = times_tested + 1, last_updated = ? WHERE belief_id = ?",
                    (now, bid),
                )
                neutral_n += 1

    print(f"  Scoring complete: {confirmed_n} confirmed, {refuted_n} refuted, {neutral_n} neutral.")


# ── Belief writing ────────────────────────────────────────────────────────────

def write_beliefs(
    validated: dict[str, Any],
    round_id: int,
    improvement_metadata: list[dict[str, Any]] | None = None,
) -> int:
    """
    Write approved/modified improvements as new beliefs in the registry.
    Returns count of beliefs written.
    """
    meta_by_id = {m["id"]: m for m in (improvement_metadata or [])}

    approved = [
        v for v in validated.get("validated", [])
        if v.get("verdict") in ("approved", "modified") and v.get("final_lesson")
    ]
    if not approved:
        print("  No improvements passed validation — no new beliefs written.")
        return 0

    # Determine next belief ID
    with get_connection() as conn:
        row = conn.execute(
            "SELECT MAX(CAST(SUBSTR(belief_id, 8) AS INTEGER)) FROM belief_registry"
        ).fetchone()
        next_num = (row[0] or 0) + 1

    now = datetime.now(timezone.utc).isoformat()
    written = 0

    with get_connection() as conn:
        for v in approved:
            belief_id = f"BELIEF_{next_num:03d}"
            next_num += 1

            # Infer category from original MetaCritic improvement if available
            orig = meta_by_id.get(v["id"], {})
            category = orig.get("category", "general")

            conn.execute(
                """INSERT INTO belief_registry
                   (belief_id, statement, category, confidence, times_tested,
                    times_confirmed, times_refuted, status, source_round_id,
                    first_observed, last_updated)
                   VALUES (?, ?, ?, 0.5, 0, 0, 0, 'active', ?, ?, ?)""",
                (belief_id, v["final_lesson"], category, round_id, now, now),
            )
            written += 1
            print(f"  Wrote {belief_id} [{category}]: {v['final_lesson'][:90]}...")

    return written
