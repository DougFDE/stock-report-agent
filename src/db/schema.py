"""
SQLite schema setup. Run once on first launch.
Two tables:
  - recommendations: every rec the AnalystAgent issues
  - eval_results: EvalAgent's scored post-mortems on closed recs
"""

import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).parent.parent.parent / "data" / "agent.db"


def get_connection() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_connection() as conn:
        conn.executescript("""

            CREATE TABLE IF NOT EXISTS recommendations (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker          TEXT NOT NULL,
                action          TEXT NOT NULL,       -- buy | trim | hold | watch
                conviction      TEXT NOT NULL,       -- high | medium | low
                bull_case       TEXT NOT NULL,
                bear_case       TEXT NOT NULL,
                synthesis       TEXT NOT NULL,
                position_note   TEXT,
                key_signals     TEXT,                -- JSON array
                predicted_horizon_days INTEGER NOT NULL,
                expiry_reason   TEXT NOT NULL,
                entry_price     REAL NOT NULL,
                issued_at       TEXT NOT NULL,       -- ISO8601
                closed_at       TEXT,                -- NULL = still open
                close_reason    TEXT,                -- 'horizon_reached' | 'manual' | 'stop_loss'
                exit_price      REAL
            );

            CREATE TABLE IF NOT EXISTS eval_results (
                id                  INTEGER PRIMARY KEY AUTOINCREMENT,
                recommendation_id   INTEGER NOT NULL REFERENCES recommendations(id),
                ticker              TEXT NOT NULL,
                action              TEXT NOT NULL,
                entry_price         REAL NOT NULL,
                exit_price          REAL NOT NULL,
                rec_return_pct      REAL NOT NULL,   -- (exit - entry) / entry
                spy_return_pct      REAL,            -- SPY over same period (NULL if unavailable)
                alpha_pct           REAL,            -- rec_return - spy_return (NULL if no benchmark)
                direction_correct   INTEGER NOT NULL, -- 1 or 0
                horizon_days_actual INTEGER NOT NULL,
                horizon_days_pred   INTEGER NOT NULL,
                conviction          TEXT NOT NULL,
                lesson              TEXT NOT NULL,   -- LLM-generated post-mortem text
                evaluated_at        TEXT NOT NULL    -- ISO8601
            );

            CREATE TABLE IF NOT EXISTS eval_lessons (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                period_end  TEXT NOT NULL,           -- ISO8601 date this covers through
                lesson_text TEXT NOT NULL,           -- injected into AnalystAgent context
                created_at  TEXT NOT NULL
            );
        """)
        # Migrations — safe to run on existing DBs (SQLite ignores duplicate ADD COLUMN)
        migrations = [
            # Regime tagging
            "ALTER TABLE recommendations ADD COLUMN regime TEXT DEFAULT 'unknown'",
            "ALTER TABLE eval_results ADD COLUMN regime TEXT DEFAULT 'unknown'",
            # FinCon-style belief extraction
            "ALTER TABLE eval_results ADD COLUMN belief TEXT DEFAULT ''",

            # ── Context snapshot at issue time (recommendations) ──────────────
            # Market conditions when the call was made
            "ALTER TABLE recommendations ADD COLUMN spy_20d_pct REAL",        # SPY 20d momentum at issue
            "ALTER TABLE recommendations ADD COLUMN vix_at_issue REAL",       # VIX level at issue
            # Stock-level context at issue time
            "ALTER TABLE recommendations ADD COLUMN sector TEXT",              # e.g. 'Semiconductors'
            "ALTER TABLE recommendations ADD COLUMN asset_type TEXT",         # EQUITY | CRYPTO | OPTION
            "ALTER TABLE recommendations ADD COLUMN pe_at_issue REAL",        # P/E ratio at issue
            "ALTER TABLE recommendations ADD COLUMN momentum_1m REAL",        # 1-month momentum %
            "ALTER TABLE recommendations ADD COLUMN momentum_3m REAL",        # 3-month momentum %
            "ALTER TABLE recommendations ADD COLUMN momentum_12m REAL",       # 12-month momentum %
            "ALTER TABLE recommendations ADD COLUMN revenue_growth REAL",     # TTM YoY revenue growth
            "ALTER TABLE recommendations ADD COLUMN gross_margin REAL",       # gross margin %
            "ALTER TABLE recommendations ADD COLUMN analyst_buy_pct REAL",    # % analysts bullish
            "ALTER TABLE recommendations ADD COLUMN unrealized_pnl_pct REAL", # our P&L at issue time
            "ALTER TABLE recommendations ADD COLUMN portfolio_weight_pct REAL",
            # New signals (research-backed additions)
            "ALTER TABLE recommendations ADD COLUMN momentum_12m_minus_1m REAL", # academically correct 12-1 window
            "ALTER TABLE recommendations ADD COLUMN short_ratio REAL",           # days to cover (short interest)
            "ALTER TABLE recommendations ADD COLUMN short_pct_float REAL",       # % of float shorted
            "ALTER TABLE recommendations ADD COLUMN iv_skew REAL",              # ATM put IV - call IV (+ = bearish)
            "ALTER TABLE recommendations ADD COLUMN analyst_revision TEXT",      # up | down | flat # position size at issue

            # ── Context snapshot at close time (eval_results) ────────────────
            "ALTER TABLE eval_results ADD COLUMN sector TEXT",                # denormalized for querying
            "ALTER TABLE eval_results ADD COLUMN vix_at_close REAL",         # VIX when rec closed
            "ALTER TABLE eval_results ADD COLUMN spy_day_pct REAL",          # SPY return on close day
            # Intra-horizon price stats
            "ALTER TABLE eval_results ADD COLUMN max_alpha_during REAL",     # peak alpha during horizon
            "ALTER TABLE eval_results ADD COLUMN min_alpha_during REAL",     # trough alpha (max drawdown vs SPY)
            "ALTER TABLE eval_results ADD COLUMN days_positive_alpha INTEGER", # days ticker beat SPY
        ]
        for migration in migrations:
            try:
                conn.execute(migration)
            except Exception:
                pass  # Column already exists

        # ── Sector watchlist ──────────────────────────────────────────────────
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS watchlist_tickers (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker          TEXT NOT NULL,
                sector          TEXT NOT NULL,
                why_added       TEXT,
                added_by        TEXT NOT NULL DEFAULT 'seed',
                active          INTEGER NOT NULL DEFAULT 1,
                added_at        TEXT NOT NULL,
                last_refreshed  TEXT
            );
            CREATE UNIQUE INDEX IF NOT EXISTS idx_watchlist_ticker ON watchlist_tickers(ticker);
        """)

        # ── Continuous improvement tables ─────────────────────────────────────
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS belief_registry (
                id                     INTEGER PRIMARY KEY AUTOINCREMENT,
                belief_id              TEXT UNIQUE NOT NULL,
                statement              TEXT NOT NULL,
                category               TEXT NOT NULL DEFAULT 'general',
                confidence             REAL NOT NULL DEFAULT 0.5,
                times_tested           INTEGER NOT NULL DEFAULT 0,
                times_confirmed        INTEGER NOT NULL DEFAULT 0,
                times_refuted          INTEGER NOT NULL DEFAULT 0,
                supporting_evidence    TEXT,
                contradicting_evidence TEXT,
                status                 TEXT NOT NULL DEFAULT 'active',
                source_round_id        INTEGER,
                first_observed         TEXT NOT NULL,
                last_updated           TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS improvement_rounds (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                run_date         TEXT NOT NULL,
                backtest_days    INTEGER NOT NULL,
                snapshot_count   INTEGER,
                total_preds      INTEGER,
                accuracy_pct     REAL,
                avg_alpha_pct    REAL,
                meta_analysis    TEXT,
                validated_json   TEXT,
                beliefs_created  INTEGER DEFAULT 0,
                beliefs_updated  INTEGER DEFAULT 0,
                lessons_applied  INTEGER DEFAULT 0,
                created_at       TEXT NOT NULL
            );
        """)

        # ── Data-integrity indexes ────────────────────────────────────────────
        # One open recommendation per ticker per class (portfolio vs discovery),
        # and one eval row per recommendation. Guarded: creation silently skips
        # while legacy duplicate rows exist; applies once the data is clean.
        for idx_sql in (
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_one_open_rec "
            "ON recommendations(ticker, (portfolio_weight_pct IS NULL)) "
            "WHERE closed_at IS NULL",
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_one_eval_per_rec "
            "ON eval_results(recommendation_id)",
        ):
            try:
                conn.execute(idx_sql)
            except Exception:
                pass
