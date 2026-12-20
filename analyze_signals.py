"""
Signal attribution: which at-issue signals actually predicted realized alpha?

Joins recommendations (context snapshot at issue time) to eval_results
(realized alpha vs SPY) and reports Spearman rank correlations plus grouped
outcomes. Run any time:  py analyze_signals.py
"""

import sqlite3
from pathlib import Path

import pandas as pd

DB = Path(__file__).parent / "data" / "agent.db"

SIGNALS = [
    "momentum_1m", "momentum_3m", "momentum_12m", "momentum_12m_minus_1m",
    "pe_at_issue", "revenue_growth", "gross_margin", "analyst_buy_pct",
    "short_ratio", "short_pct_float", "iv_skew",
    "vix_at_issue", "spy_20d_pct", "unrealized_pnl_pct", "portfolio_weight_pct",
]


def spearman(a: pd.Series, b: pd.Series) -> float:
    # Rank-transform then Pearson: Spearman without a scipy dependency.
    return a.rank().corr(b.rank())


def main() -> None:
    conn = sqlite3.connect(DB)
    df = pd.read_sql_query(
        """SELECT r.ticker, r.action, r.conviction, r.regime, r.sector,
                  r.predicted_horizon_days, e.alpha_pct, e.direction_correct,
                  r.momentum_1m, r.momentum_3m, r.momentum_12m,
                  r.momentum_12m_minus_1m, r.pe_at_issue, r.revenue_growth,
                  r.gross_margin, r.analyst_buy_pct, r.short_ratio,
                  r.short_pct_float, r.iv_skew, r.vix_at_issue, r.spy_20d_pct,
                  r.unrealized_pnl_pct, r.portfolio_weight_pct
           FROM eval_results e
           JOIN recommendations r ON r.id = e.recommendation_id
           WHERE e.alpha_pct IS NOT NULL""",
        conn,
    )
    n = len(df)
    print(f"Closed, benchmarked calls: {n}")
    if n < 20:
        print("Too few samples for any inference. Stop here.")
        return

    print(f"Overall alpha: mean {df.alpha_pct.mean():+.2f}%  "
          f"median {df.alpha_pct.median():+.2f}%  std {df.alpha_pct.std():.2f}")

    for dim in ("action", "regime", "conviction"):
        print(f"\n-- Alpha by {dim} " + "-" * (30 - len(dim)))
        print(df.groupby(dim).alpha_pct.agg(["count", "mean", "median"]).round(2))

    print("\n-- Spearman rank correlation: signal vs realized alpha --")
    rows = []
    for sig in SIGNALS:
        s = df[[sig, "alpha_pct"]].dropna()
        if len(s) < 15:
            continue
        rows.append((sig, len(s), round(spearman(s[sig], s["alpha_pct"]), 3)))
    rows.sort(key=lambda r: abs(r[2]), reverse=True)
    print(f"{'signal':26} {'n':>4} {'rho':>7}")
    for sig, cnt, rho in rows:
        flag = "  <-- notable" if abs(rho) >= 0.30 else ""
        print(f"{sig:26} {cnt:>4} {rho:>7}{flag}")

    print("\nCaveats: n is small; rho above ~0.28 is roughly the 5% significance "
          "line at n=50 and NOTHING here survives multiple-testing correction "
          "yet. Treat as direction-finding, not proof. Re-run monthly.")


if __name__ == "__main__":
    main()
