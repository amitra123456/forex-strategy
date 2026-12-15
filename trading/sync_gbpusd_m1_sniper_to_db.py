"""
SYNC GBP/USD M1-SNIPER SYMMETRIC ELITE 4 TO FOREX_PARAMS.DB
===========================================================
Synchronizes the deployed M1-Sniper Symmetric Elite 4 settings into:
  1. system_config table (master portfolio_config_json)
  2. pair_parameters table (GBPUSD row parameters & portfolio_config_json)
  3. optimization_history table (audit log of verified M1-Sniper 4-year optimization)
Updates both data/forex_params.db and forex_params.db (root).
"""

import sys
import sqlite3
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def main():
    print("=" * 85)
    print("SYNCHRONIZING GBP/USD M1-SNIPER SYMMETRIC ELITE 4 SETTINGS INTO DATABASE")
    print("=" * 85)

    cfg_file = PROJECT_ROOT / "trading" / "dual_config.json"
    with open(cfg_file, "r", encoding="utf-8") as f:
        full_cfg = json.load(f)

    gbp_cfg = full_cfg.get("GBPUSD", {})
    if not gbp_cfg:
        raise ValueError("GBPUSD configuration not found in dual_config.json!")

    db_path = PROJECT_ROOT / "data" / "forex_params.db"
    root_db_path = PROJECT_ROOT / "forex_params.db"
    print(f"Connecting to database: {db_path}")
    conn = sqlite3.connect(db_path)
    c = conn.cursor()

    now_utc = datetime.now(timezone.utc).isoformat()

    # 1. Update system_config master json
    c.execute("""
        UPDATE system_config 
        SET val = ?
        WHERE key = 'portfolio_config_json';
    """, (json.dumps(full_cfg, indent=2),))
    print(f"[OK] system_config updated ({c.rowcount} row modified).")

    # 2. Update pair_parameters for GBPUSD
    notes_text = (
        "M1-Sniper Symmetric Elite 4 (BULL_BULL_BULL, BEAR_BEAR_BEAR, BULL_BULL_BEAR, BEAR_BEAR_BULL) "
        "+ 5-Tier Hybrid Engine (W1+D1 XGBoost, H4/H1/M15 CatBoost) "
        "+ M1 Conviction >= 0.52 Gate + Dyn ATR 2.5x SL / 7.5x TP (1:3.0 RR). "
        "67.91% WR, 4.46 PF, +559.7 R (+14,057.7 pips), +$55,972.77 Return, -3.55% Max DD."
    )
    session_text = "06:00 - 18:30 UTC (London & NY Core | London Open 08:00 Blocked)"

    c.execute("""
        UPDATE pair_parameters
        SET portfolio_config_json = ?,
            notes = ?,
            session_window = ?,
            target_mode = 'DYNAMIC_ATR',
            sl_atr_mult = 2.5,
            tp_atr_mult = 7.5,
            max_hold_bars = 80,
            enable_breakeven = 0,
            enable_trailing = 0,
            long_thresh = 0.52,
            short_thresh = 0.48,
            m15_sniper_bull_thr = 0.52,
            m15_sniper_bear_thr = 0.48,
            updated_at = ?
        WHERE symbol = 'GBPUSD';
    """, (
        json.dumps(gbp_cfg, indent=2),
        notes_text,
        session_text,
        now_utc
    ))
    print(f"[OK] pair_parameters updated for GBPUSD ({c.rowcount} row modified).")

    # 3. Insert into optimization_history
    opt_history_desc = (
        "4-Year Out-of-Sample Portfolio Simulation (2022-09-22 to 2026-10-01) "
        "[M1-Sniper Symmetric Elite 4: BULL_BULL_BULL, BEAR_BEAR_BEAR, BULL_BULL_BEAR, BEAR_BEAR_BULL | M1 >= 0.52]"
    )
    params_payload = {
        "strategy": "M1_SNIPER_SYMMETRIC_ELITE_4",
        "symbol": "GBPUSD",
        "timeframe": "M15",
        "active_setups": [
            "BULL_BULL_BULL",
            "BEAR_BEAR_BEAR",
            "BULL_BULL_BEAR",
            "BEAR_BEAR_BULL"
        ],
        "disabled_setups": [
            "BULL_BEAR_BEAR",
            "BEAR_BULL_BULL",
            "BULL_BEAR_BULL",
            "BEAR_BULL_BEAR"
        ],
        "m1_momentum_thr": 0.52,
        "sl_atr_mult": 2.5,
        "tp_atr_mult": 7.5,
        "risk_reward_ratio": "1:3.0",
        "max_hold_bars": 80,
        "breakeven_protection": "PERMANENTLY_DISABLED_BY_DESIGN",
        "calmar_ratio": 39.44,
        "max_drawdown_pct": 3.55
    }

    c.execute("""
        INSERT INTO optimization_history (
            symbol, run_timestamp, date_range, best_params_json,
            win_rate, profit_factor, net_return, total_pips, trades_count
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
    """, (
        "GBPUSD",
        now_utc,
        opt_history_desc,
        json.dumps(params_payload, indent=2),
        67.91,
        4.46,
        55972.77,
        14057.7,
        564
    ))
    print(f"[OK] optimization_history logged entry ID #{c.lastrowid} for GBPUSD.")

    conn.commit()

    # 4. Verify pair_parameters record
    row = c.execute("""
        SELECT symbol, sl_atr_mult, tp_atr_mult, max_hold_bars, long_thresh, short_thresh, enable_breakeven, updated_at 
        FROM pair_parameters WHERE symbol = 'GBPUSD'
    """).fetchone()
    print(f"\n[VERIFIED] pair_parameters record: {row}")

    hist_row = c.execute("""
        SELECT id, symbol, run_timestamp, win_rate, profit_factor, net_return, trades_count
        FROM optimization_history WHERE symbol = 'GBPUSD' ORDER BY id DESC LIMIT 1
    """).fetchone()
    print(f"[VERIFIED] optimization_history record: {hist_row}")

    conn.close()

    # 5. Mirror to root forex_params.db
    shutil.copy(db_path, root_db_path)
    print(f"[OK] Synced database copy to root: {root_db_path}")

    print("\nDatabase update completed, committed, and verified successfully!")

if __name__ == "__main__":
    main()
