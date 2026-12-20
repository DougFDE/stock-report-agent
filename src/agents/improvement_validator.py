"""
ImprovementValidatorAgent — cross-checks MetaCritic suggestions against the belief registry.

Acts as a rigorous second opinion:
  - Checks each suggestion against established high-confidence beliefs
  - Flags overfitting risk (too few data points, too short a window)
  - Rejects suggestions that contradict well-tested beliefs
  - Identifies suggestions already captured by existing beliefs
  - Approves, modifies, or rejects with explicit reasoning

The Validator sees the full belief registry (including refuted beliefs) so it can
catch suggestions that have already been tried and failed.
"""

import json
import os
from typing import Any

import anthropic

MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")

SYSTEM_PROMPT = """You are a rigorous validator reviewing proposed changes to an AI stock prediction system.

Your standard: be genuinely skeptical. The cost of a bad improvement (training the agent on
wrong beliefs) is higher than the cost of passing on a good improvement (it can be found again).

Reject if:
  - Fewer than 15 data points support the claimed pattern
  - The suggestion contradicts a high-confidence (>0.70) established belief
  - The suggestion is already captured by an existing belief
  - The evidence is cherry-picked from a single ticker or short time period
  - The suggested rule is too vague to change agent behavior

Approve if:
  - Strong statistical evidence (n >= 15, consistent across sectors/dates)
  - Consistent with known market microstructure research
  - Specific enough to be actionable (agent can follow the rule)
  - Not already captured elsewhere

Modify if: the core insight is valid but the phrasing needs sharpening or scoping.

Output ONLY valid JSON. No markdown, no explanation outside JSON."""


def run(
    improvements: dict[str, Any],
    results: list[dict[str, Any]],
    belief_registry: list[dict[str, Any]],
    performance_summary: dict[str, Any],
) -> dict[str, Any]:
    """
    Validate each improvement suggestion against the belief registry and backtest evidence.

    Returns:
        {
          "validated": [
            {
              "id": str,
              "verdict": "approved | modified | rejected",
              "reasoning": str,
              "risk_of_overfitting": "low | medium | high",
              "conflicts_with_belief": str | None,
              "already_captured_by": str | None,
              "final_lesson": str | None   # verbatim text to inject if approved/modified
            }
          ],
          "validator_notes": str
        }
    """
    active_beliefs  = [b for b in belief_registry if b.get("status") == "active"]
    refuted_beliefs = [b for b in belief_registry if b.get("status") == "refuted"]
    high_conf       = [b for b in active_beliefs if b.get("confidence", 0) >= 0.70]

    def fmt_beliefs(beliefs: list[dict], limit: int = 20) -> str:
        return "\n".join(
            f"  [{b['belief_id']}] conf={b['confidence']:.2f} "
            f"({b['times_confirmed']}✓/{b['times_refuted']}✗) [{b['status']}]: {b['statement'][:140]}"
            for b in beliefs[:limit]
        ) or "  None."

    prompt = f"""Validate proposed improvements to an AI stock prediction system.

BACKTEST CONTEXT:
  Window: {performance_summary.get('window', 'unknown')}
  Total predictions evaluated: {performance_summary.get('total_evaluated', 0)}
  Overall accuracy: {performance_summary.get('overall_accuracy_pct', 'N/A')}%
  Avg alpha vs SPY: {performance_summary.get('avg_alpha_pct', 'N/A')}%
  % predictions beat SPY: {performance_summary.get('pct_beat_spy', 'N/A')}%

HIGH-CONFIDENCE ESTABLISHED BELIEFS (conf >= 0.70 — do not contradict these):
{fmt_beliefs(high_conf)}

FULL ACTIVE BELIEF REGISTRY:
{fmt_beliefs(active_beliefs)}

REFUTED BELIEFS (previously tried, evidence contradicted — reject any suggestion that repeats these):
{fmt_beliefs(refuted_beliefs)}

META-CRITIC'S PROPOSED IMPROVEMENTS:
{json.dumps(improvements.get('improvements', []), indent=2)}

META-CRITIC'S OVERALL ASSESSMENT:
{improvements.get('overall_assessment', '')}

For each improvement, evaluate these questions:
1. How many data points support the claimed pattern? Is n >= 15?
2. Does it contradict any high-confidence established belief?
3. Is it already captured (even partially) by an existing belief? If so, which one?
4. Has it been tried before and refuted?
5. Is the suggested_change text specific enough for an agent to follow literally?
6. Is there overfitting risk (single ticker, single date range, unusual market period)?

Return JSON:
{{
  "validated": [
    {{
      "id": "IMP_001",
      "verdict": "approved | modified | rejected",
      "reasoning": "<2-3 sentences: the key reason for this verdict — cite specific numbers>",
      "risk_of_overfitting": "low | medium | high",
      "conflicts_with_belief": "<belief_id if this contradicts an established belief, else null>",
      "already_captured_by": "<belief_id if already covered, else null>",
      "final_lesson": "<the exact text to inject into the agent — sharp, specific, actionable. Null if rejected.>"
    }}
  ],
  "validator_notes": "<1-2 sentences on the overall quality and coherence of this improvement round>"
}}

Validation standards:
- Reject aggressively — a bad improvement is worse than no improvement
- When modifying: sharpen the language but keep the core insight
- final_lesson must be written as a direct agent instruction, not meta-commentary
- Ensure no two final_lessons say the same thing in different words"""

    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
    resp = client.messages.create(
        model=MODEL,
        max_tokens=6000,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = resp.content[0].text.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    return json.loads(raw)
