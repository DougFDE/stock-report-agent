# Stock Report Agent

A multi-agent system that analyzes a real brokerage portfolio every trading day, makes buy / trim / hold / watch calls with Claude, and then grades its own calls against SPY once each prediction window closes. What it learns from those grades goes back into the next day's prompt.

I built it to answer one question: can an LLM analyst get measurably better from its own track record, or does it just sound more confident? Everything here is set up so that question has a number attached.

It has run unattended on GitHub Actions since July 2026: a morning brief on weekdays, an eval pass at market close, a weekly deep dive and a monthly improvement round.

## How it works

```mermaid
flowchart LR
    P[Public.com MCP<br/>read-only] --> R[ResearchAgent]
    F[Finnhub, yfinance, FRED] --> R
    R --> A[AnalystAgent]
    A --> DB[(SQLite)]
    DB --> E[EvalAgent<br/>grades vs SPY]
    E --> B[Belief registry]
    B --> A
    A --> Rep[ReportAgent<br/>email brief]
```

**ResearchAgent** pulls positions from Public.com through its official MCP server, then per-ticker quotes, news, fundamentals, analyst revisions, EPS surprises, 12-minus-1 month momentum, short interest and options IV skew, plus macro data from FRED. One cheap Claude call ranks holdings by urgency so the expensive analysis goes where it matters.

**AnalystAgent** writes a bull case, a bear case and a call for each of the top holdings, with conviction and a predicted horizon in days. Every call is stored with a full snapshot of what the model saw at the time (regime, VIX, valuation, momentum, signals), so any outcome can be traced back to its inputs later.

**EvalAgent** runs at market close. When a call's horizon is up, it scores the return against SPY over the same window (alpha is the main metric, not direction), then has Claude write a post-mortem, a lesson and a general belief. Beliefs are grouped by market regime and fed into the next analyst run.

**ReportAgent** renders the brief with Jinja2 and matplotlib and sends it over Gmail SMTP. Charts go in as CID attachments because Gmail strips base64 images.

## The improvement loop

The daily loop learns slowly, so there is a second, offline one (`improve.py`):

1. **Backtest.** A predictor agent makes calls on past dates using only data available as of each date, and a checker agent scores them against what happened.
2. **Archivist** re-tests every existing belief against the new evidence. Beliefs that keep failing lose confidence and get retired below 0.15.
3. **Meta-critic** looks for systematic errors across signals, sectors, conviction levels and horizons, and proposes prompt changes.
4. **Validator** is the skeptic. It rejects suggestions that rest on too few data points or contradict well-tested beliefs.
5. Approved changes become new beliefs in the registry.

A few more checks keep the system honest:

- **Paper portfolio.** Call-level alpha ignores position sizing, so the calls also drive a virtual book with fixed sizing rules and a daily equity curve against SPY. That is the number that says whether the system would actually make money.
- **A/B shadow mode.** A second analyst (`analyst_v2.py`) runs an agentic tool loop: before committing to a call it can pull price history, check its own record on that ticker and get a live quote. Both versions log calls on the same tickers and `ab_score.py` scores them forward.
- **Signal attribution.** `analyze_signals.py` asks which of the stored signals actually predicted realized alpha, using Spearman rank correlations, instead of trusting the academic papers.

## What I learned so far

- Directional accuracy flatters an LLM analyst. A "hold" that stays flat counts as correct, so accuracy looks high while alpha tells a different story. That is why alpha vs SPY is the main metric everywhere.
- Trim calls were the weak spot: right well under half the time. Bull-regime buys also lagged, so the paper book halves their size instead of trusting the model's own conviction.
- The validator step is there because a meta-critic on its own will turn a couple of bad weeks into a permanent rule.

## Safety

The Public.com connection is read-only by construction. `_safe_call()` checks every MCP tool call against an allowlist and raises `TradeGuardrailError` on anything else, including `place_order` and `preflight_order`. The system has never placed an order and can't.

## Running it

Python 3.11+ and [uv](https://docs.astral.sh/uv/) (for `uvx publicdotcom-mcp-server`).

```bash
pip install -r requirements.txt
cp .env.example .env        # Anthropic, Finnhub, FRED, Gmail and Public.com keys
python run_report.py        # full run, saves the HTML report locally
python run_report.py --send # full run, emails it
python run_eval.py list     # open calls
python backtest.py          # weekly-snapshot backtest
python improve.py           # full improvement round
```

The database is created on first run. `.github/workflows/stock-agent.yml` shows the Actions setup; in this copy it only runs when triggered by hand.

`ROADMAP.md` has the research reading behind each signal and the ideas I haven't built yet.

## Stack

Claude (Anthropic Python SDK), Model Context Protocol, Finnhub, yfinance, FRED, SQLite, APScheduler, matplotlib, Jinja2, GitHub Actions.

This is a personal research project, not investment advice.
