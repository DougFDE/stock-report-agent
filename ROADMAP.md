# Stock Report Agent: Roadmap

Research foundation: see `docs/research_summary.md` (compiled from 50+ academic papers across ML asset pricing, LLM trading agents, alternative data, and evaluation methodology).

Completed items are in the git history. This file tracks what's next.

---

## Completed

- [x] 4-agent architecture (Research → Analyst → Eval → Report)
- [x] Public.com MCP portfolio integration with trade guardrail
- [x] Finnhub data (quote, news, fundamentals, analyst consensus, EPS surprises)
- [x] yfinance momentum (1m/3m/12m) + **12m-minus-1m academically correct window**
- [x] FRED macro indicators (Fed funds, 10yr, unemployment)
- [x] Market regime detection (bull/bear/sideways/high_vol via SPY + VIX)
- [x] FinCon-style belief extraction (POST_MORTEM / LESSON / BELIEF sections)
- [x] Full history lesson synthesis (all evals, grouped by regime)
- [x] Context snapshot at issue time (PE, margins, momentum, VIX, SPY, sector, weight)
- [x] Intra-horizon stats at close (max/min alpha, days positive alpha, VIX at close)
- [x] Duplicate recommendation guard (skip fresh open recs)
- [x] Regime tagging on every recommendation and eval result
- [x] **Short interest** (short ratio + % of float via yfinance)
- [x] **IV skew** (ATM put IV minus call IV: informed options flow signal)
- [x] **Analyst revision direction** (this month vs. last month bullish count)
- [x] Gmail SMTP email with CID image attachments
- [x] APScheduler (daily 7am, weekly Sunday 8pm, eval 4:30pm ET)

---

## Phase 6: Signal Depth

### Insider Buying (Form 4 filings)
**Research basis:** Lakonishok & Lee (2001), Jeng et al. (2003): ~6% annual abnormal returns from insider purchases. Asymmetry: buying is informative, selling is not (insiders sell for many reasons).
**Implementation:** `sec-edgar-downloader` Python library, free SEC EDGAR access. Filter to officer/director purchases in last 30 days. Flag for small/mid-cap holdings (SOFI, RKLB, DRTS, RZLV) where information asymmetry is largest.
**Data:** Free. **Difficulty:** Medium.

### Analyst Revision Breadth (60-day trend)
**Research basis:** Wheeler (1994), Mill Street Research: revision breadth (upward minus downward revisions / total) explains 10%+ of 3- and 6-month return variation.
**Implementation:** Store monthly recommendation_trends snapshots. Compare 2-month vs. 3-month ago bullish counts, not just last month vs. prior month. Flag tickers where breadth trend is consistently moving one direction.
**Data:** Free (Finnhub). **Difficulty:** Low-medium (requires storing historical snapshots).

### 10-K Tone Change (Loughran-McDonald Dictionary)
**Research basis:** Loughran & McDonald (2011): change in negative word % year-over-year in 10-K filings predicts underperformance. Risk factors section specifically predicts returns.
**Implementation:** `sec-edgar-downloader` + the LM financial dictionary (free download). Parse Risk Factors section. Compute % negative words. Compare to prior year 10-K. Flag if negativity increased meaningfully.
**Data:** Free. **Difficulty:** Medium.

### Earnings Call Transcript Sentiment
**Research basis:** ACL 2025: "proactive & on-topic" executive communication style generates 247 bps annualized alpha. Kim et al. (2024): GPT-4 analyzing financial statements with CoT outperforms median analyst.
**Implementation:** Scrape earnings call transcripts (Seeking Alpha, Motley Fool free tier, or motley_fool_scraper). Pass through FinBERT for bulk sentiment + GPT-4 for key passage extraction. Flag tone changes vs. prior quarter.
**Data:** Free (with scraping). **Difficulty:** Medium-high.

---

## Phase 7: Architecture Evolution

### Specialized Sub-Agents (MarketSenseAI 2.0 Pattern)
**Research basis:** MarketSenseAI 2.0 (2025): separate agents for news, fundamentals, macro, and SEC filings outperform single-agent analysis.
**Implementation:** Split AnalystAgent into:
- FundamentalsAgent (PE, margins, growth, EPS trends)
- NewsAgent (headline scoring, source weighting, topic tagging)
- MacroAgent (regime context, sector rotation, yield curve)
- SynthesisAgent (receives all three outputs, makes final call)
**Benefit:** Each agent can be independently tuned, evaluated, and improved.
**Difficulty:** High (significant refactor).

### Regime-Aware Multi-Strategy
**Research basis:** StockBench (2025): all LLM agents fail in bear regimes. Regime-switching literature shows strategies optimized for one regime fail in another.
**Implementation:** Maintain parallel evaluation tracks by regime. Weight conviction differently per regime: e.g., lower conviction threshold in high-vol regimes. Flag when current regime differs from the regime the agent was most recently trained on.
**Difficulty:** Medium.

### RAG Over SEC Filings
**Research basis:** MarketSenseAI 2.0 used RAG over SEC filings as a key differentiator. Hybrid BM25 + semantic search with entity-aware retrieval (always filter by ticker).
**Implementation:** Pinecone or Chroma for vector store. Chunk 10-K by section (Risk Factors, MD&A, Financial Statements). Use `text-embedding-3-small` for embeddings. Retrieve most relevant chunks per ticker at analysis time.
**Data:** Free (EDGAR). **Difficulty:** High.

---

## Phase 8: Evaluation Rigor

### Information Coefficient (IC) Tracking
**Research basis:** Quant industry standard. IC = Spearman rank correlation between model's implied return ranking and actual returns. Good IC = 0.03+. Excellent = 0.08+.
**Implementation:** After 50+ closed recommendations, compute IC monthly. Rank tickers by implied conviction (high buy > medium buy > hold > watch > trim) and correlate with actual 30-day returns.
**Difficulty:** Low (once enough data exists).

### Conviction Calibration Tracking
Are high-conviction calls generating more alpha than low-conviction ones? If not, the conviction signal is noise.
**Implementation:** Group closed eval_results by conviction. Compare mean alpha across groups. Report in weekly email.
**Difficulty:** Low.

### Walk-Forward Prompt Versioning
**Research basis:** Lopez de Prado: every prompt change is an implicit multiple-testing trial. Need clean before/after separation.
**Implementation:** Add a `prompt_version` column to recommendations. Any time the analyst prompt changes, increment the version. Evaluate IC and Sharpe separately per version to measure genuine improvement.
**Difficulty:** Low.

### Deflated Sharpe Ratio
**Research basis:** Bailey & Lopez de Prado (2015): corrects reported Sharpe for number of configurations tested. Prevents overfitting disguised as performance.
**Implementation:** Compute DSR once enough closed recs exist. Track number of prompt iterations as the "number of trials."
**Difficulty:** Medium (mathematical implementation).

---

## Phase 9: Data Expansion

### Broader Watchlist (Beyond Portfolio)
Currently the agent only analyzes holdings. Expanding to a 30-50 stock watchlist would:
- Grow the eval dataset faster (more recommendations, more data)
- Enable relative value analysis (is NVDA better than AMD right now?)
- Improve IC computation (needs ranking across more names)

### Google Trends Integration
**Research basis:** Da, Engelberg & Gao (2011): SVI (Search Volume Index) captures retail attention. Sudden spikes predict short-term price increases followed by reversals (contrarian signal).
**Implementation:** `pytrends` library, free Google Trends API.
**Difficulty:** Low.

### Options Flow Depth (OTM Skew Surface)
Current IV skew only measures ATM. The full skew surface (25-delta put vs. 25-delta call) is more informative. Also: unusual options activity volume spikes.
**Difficulty:** Medium.

---

## Research Papers Reference

Full annotated bibliography of the papers underlying this roadmap:

**ML Asset Pricing:**
- Gu, Kelly & Xiu (2020): https://academic.oup.com/rfs/article/33/5/2223/5758276
- Jegadeesh & Titman (2023): https://www.sciencedirect.com/science/article/abs/pii/S0927538X23002731
- Novy-Marx (2013): https://mysimon.rochester.edu/novy-marx/research/OSoV.pdf
- Harvey, Liu & Zhu (2016): https://academic.oup.com/rfs/article/29/1/5/1843824

**LLM Trading Agents:**
- MarketSenseAI 2.0 (2025): https://arxiv.org/abs/2502.00415
- Kim, Muhn & Nikolaev (2024): https://arxiv.org/abs/2407.17866
- FinCon NeurIPS (2024): https://arxiv.org/abs/2407.06567
- TradingAgents (2024): https://arxiv.org/abs/2412.20138
- When Reasoning Fails (2025): https://arxiv.org/html/2511.08608

**Alternative Data:**
- Xing et al.: IV skew: https://www.ruf.rice.edu/~yxing/option-skew-FINAL.pdf
- Da, Engelberg & Gao (2011): Google Trends: https://www3.nd.edu/~zda/google.pdf
- Loughran & McDonald (2011): 10-K text: https://onlinelibrary.wiley.com/doi/abs/10.1111/j.1540-6261.2010.01625.x

**Evaluation:**
- Bailey & Lopez de Prado: DSR: https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551
- Lopez de Prado: CPCV: https://en.wikipedia.org/wiki/Purged_cross-validation
- Harvey (2015): Evaluating strategies: https://www.stat.berkeley.edu/~aldous/157/Papers/harvey.pdf
