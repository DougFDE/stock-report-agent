from dotenv import load_dotenv
load_dotenv()
from src.db.schema import get_connection, init_db
init_db()
with get_connection() as conn:
    recs        = conn.execute("SELECT COUNT(*) FROM recommendations").fetchone()[0]
    open_recs   = conn.execute("SELECT COUNT(*) FROM recommendations WHERE closed_at IS NULL").fetchone()[0]
    discovery   = conn.execute("SELECT COUNT(*) FROM recommendations WHERE portfolio_weight_pct IS NULL AND closed_at IS NULL").fetchone()[0]
    eval_rows   = conn.execute("SELECT COUNT(*) FROM eval_results").fetchone()[0]
    correct     = conn.execute("SELECT COUNT(*) FROM eval_results WHERE direction_correct=1").fetchone()[0]
    alphas      = [r[0] for r in conn.execute("SELECT alpha_pct FROM eval_results WHERE alpha_pct IS NOT NULL").fetchall()]
    beliefs     = conn.execute("SELECT COUNT(*) FROM belief_registry WHERE status='active'").fetchone()[0]
    rounds      = conn.execute("SELECT COUNT(*) FROM improvement_rounds").fetchone()[0]
    watchlist   = conn.execute("SELECT COUNT(*) FROM watchlist_tickers WHERE active=1").fetchone()[0]
    sectors_ct  = conn.execute("SELECT COUNT(DISTINCT sector) FROM watchlist_tickers WHERE active=1").fetchone()[0]
    lessons     = conn.execute("SELECT COUNT(*) FROM eval_lessons").fetchone()[0]

    # Backtest stats
    bt_total    = conn.execute("SELECT COUNT(*) FROM backtest_predictions WHERE direction_correct IS NOT NULL").fetchone()[0]
    bt_correct  = conn.execute("SELECT COUNT(*) FROM backtest_predictions WHERE direction_correct=1").fetchone()[0]
    bt_alphas   = [r[0] for r in conn.execute("SELECT alpha_pct FROM backtest_predictions WHERE alpha_pct IS NOT NULL").fetchall()]
    bt_sectors  = conn.execute("SELECT sector, COUNT(*), ROUND(AVG(alpha_pct),2), ROUND(AVG(CASE WHEN direction_correct=1 THEN 1.0 ELSE 0.0 END)*100,1) FROM backtest_predictions WHERE alpha_pct IS NOT NULL GROUP BY sector ORDER BY AVG(alpha_pct) DESC").fetchall()
    bt_by_conv  = conn.execute("SELECT conviction, COUNT(*), ROUND(AVG(CASE WHEN direction_correct=1 THEN 1.0 ELSE 0.0 END)*100,1), ROUND(AVG(alpha_pct),2) FROM backtest_predictions WHERE direction_correct IS NOT NULL GROUP BY conviction").fetchall()
    bt_by_action = conn.execute("SELECT action, COUNT(*), ROUND(AVG(CASE WHEN direction_correct=1 THEN 1.0 ELSE 0.0 END)*100,1), ROUND(AVG(alpha_pct),2) FROM backtest_predictions WHERE direction_correct IS NOT NULL GROUP BY action ORDER BY AVG(alpha_pct) DESC").fetchall()

    # Watchlist
    wl_rows     = conn.execute("SELECT ticker, sector FROM watchlist_tickers WHERE active=1 ORDER BY sector, ticker").fetchall()
    belief_rows = conn.execute("SELECT belief_id, statement, confidence, category FROM belief_registry WHERE status='active' ORDER BY confidence DESC LIMIT 5").fetchall()

bt_avg_alpha = round(sum(bt_alphas)/len(bt_alphas), 2) if bt_alphas else 0
bt_beat_spy  = round(sum(1 for a in bt_alphas if a > 0) / len(bt_alphas) * 100, 1) if bt_alphas else 0
bt_accuracy  = round(bt_correct / bt_total * 100, 1) if bt_total else 0

print("=== LIVE RECS ===")
print(f"total_recs={recs}, open={open_recs}, discovery_open={discovery}")
print(f"eval_rows={eval_rows}, lessons={lessons}")
print(f"beliefs={beliefs}, improvement_rounds={rounds}")
print(f"watchlist={watchlist}, sectors={sectors_ct}")
print()
print("=== BACKTEST (250 predictions, 60 days) ===")
print(f"bt_total={bt_total}, bt_accuracy={bt_accuracy}%, avg_alpha={bt_avg_alpha}%, beat_spy={bt_beat_spy}%")
print()
print("By sector (alpha desc):")
for r in bt_sectors:
    print(f"  {r[0]}: n={r[1]}, avg_alpha={r[2]}%, accuracy={r[3]}%")
print()
print("By conviction:")
for r in bt_by_conv:
    print(f"  {r[0]}: n={r[1]}, accuracy={r[2]}%, avg_alpha={r[3]}%")
print()
print("By action:")
for r in bt_by_action:
    print(f"  {r[0]}: n={r[1]}, accuracy={r[2]}%, avg_alpha={r[3]}%")
print()
print("Active beliefs:")
for r in belief_rows:
    print(f"  [{r[0]}] conf={r[2]} ({r[3]}): {r[1][:100]}")
print()
print("Watchlist by sector:")
by_s = {}
for r in wl_rows:
    by_s.setdefault(r[1], []).append(r[0])
for s, tickers in sorted(by_s.items()):
    print(f"  {s}: {', '.join(tickers)}")
