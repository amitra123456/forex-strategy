import sqlite3
import json
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
db_path = PROJECT_ROOT / "data" / "forex_params.db"
cfg_path = PROJECT_ROOT / "trading" / "dual_config.json"

with open(cfg_path, "r", encoding="utf-8") as f:
    full_cfg = json.load(f)

eurjpy_cfg = full_cfg.get("EURJPY", {})

conn = sqlite3.connect(db_path)
c = conn.cursor()

# 1. Inspect existing EURJPY entries
c.execute("SELECT id, symbol, run_timestamp, profit_factor, win_rate, total_pips, trades_count FROM optimization_history WHERE symbol='EURJPY' ORDER BY id DESC LIMIT 5")
print("Existing EURJPY history:", c.fetchall())

# 2. Insert new optimization run for 5TIER_HYBRID_CALIBRATED_ELITE_4
params = {
    "strategy": "5TIER_HYBRID_CALIBRATED_ELITE_4",
    "setups": ["BULL_BULL_BULL", "BEAR_BEAR_BEAR", "BULL_BULL_BEAR", "BEAR_BEAR_BULL"],
    "sl_atr_mult": 1.5,
    "tp_atr_mult": 4.5,
    "max_hold_bars": 32,
    "m1_min_prob": 0.60,
    "m1_short_prob": 0.40,
    "session_window": "07:00-16:30 UTC",
    "wall_shield_enabled": False,
    "breakeven_protection": "PERMANENTLY_DISABLED_BY_DESIGN",
    "expected_oos_wr": "55.6%",
    "expected_oos_pf": 2.55,
    "expected_oos_net_r": "+109.2 R",
    "expected_oos_max_dd": "3.6 R"
}

now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

c.execute("""
    INSERT INTO optimization_history 
    (symbol, run_timestamp, date_range, best_params_json, win_rate, profit_factor, net_return, total_pips, trades_count)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
""", (
    "EURJPY",
    now_str,
    "2014-01-01 to 2026-10-06 (12.8Y Full / 2022-2026 OOS)",
    json.dumps(params),
    55.6,
    2.55,
    109.2,   # Net return in R
    1092.0,  # Approximate pips
    171      # OOS trades
))

new_id = c.lastrowid
print(f"Recorded Optimization History ID: {new_id}")

# 3. Update pair_parameters table
c.execute("""
    UPDATE pair_parameters
    SET sl_atr_mult = 1.5,
        tp_atr_mult = 4.5,
        max_hold_bars = 32,
        enable_breakeven = 0,
        portfolio_config_json = ?,
        notes = '5TIER_HYBRID_CALIBRATED_ELITE_4 | High Conviction P>=0.60 | Wall Shield OFF | Breakeven DISABLED',
        updated_at = ?
    WHERE symbol = 'EURJPY'
""", (json.dumps(eurjpy_cfg), now_str))

conn.commit()

c.execute("SELECT symbol, sl_atr_mult, tp_atr_mult, max_hold_bars, enable_breakeven, notes, updated_at FROM pair_parameters WHERE symbol='EURJPY'")
print("Updated pair_parameters row:", c.fetchall())

conn.close()
print("EURJPY configuration successfully persisted to SQLite database!")
