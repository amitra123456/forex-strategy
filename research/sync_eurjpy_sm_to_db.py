"""
SYNC EUR/JPY SM TRIPLE-ENGINE PORTFOLIO TO FOREX_PARAMS.DB
==========================================================
Synchronizes the deployed EURJPY configuration into:
  1. system_config table (master portfolio_config_json)
  2. pair_parameters table (EURJPY row parameters & json)
  3. optimization_history table (audit log of verified zero-leakage SM optimization)
"""

import sqlite3
import json
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def main():
    print("=" * 80)
    print("SYNCHRONIZING EUR/JPY SM PORTFOLIO INTO DATABASE")
    print("=" * 80)

    # 1. Load active dual_config.json
    cfg_file = PROJECT_ROOT / "trading" / "dual_config.json"
    with open(cfg_file, "r", encoding="utf-8") as f:
        full_cfg = json.load(f)

    eurjpy_cfg = full_cfg.get("EURJPY", {})
    if not eurjpy_cfg:
        raise ValueError("EURJPY configuration not found in dual_config.json!")

    db_path = PROJECT_ROOT / "data" / "forex_params.db"
    print(f"Connecting to database: {db_path}")
    conn = sqlite3.connect(db_path)
    c = conn.cursor()

    now_utc = datetime.now(timezone.utc).isoformat()

    # 2. Update system_config master json
    c.execute("""
        UPDATE system_config 
        SET val = ?
        WHERE key = 'portfolio_config_json';
    """, (json.dumps(full_cfg, indent=2),))
    print(f"[OK] system_config updated ({c.rowcount} row modified).")

    # 3. Update pair_parameters for EURJPY
    notes_text = (
        "Triple-Engine Portfolio: M1/M3 Core (Magic 777701) + "
        "M15 Sniper Overlay (Magic 777750) + "
        "SM1 Swing Alpha (Magic 777702, Tokyo Direct 00, 02-03 UTC, OOS PF 3.08, Full PF 3.59, 71.2% WR)"
    )
    session_text = "Tokyo Direct Core (00:00, 02:00-03:00 UTC) + US Prime Momentum (14:00-17:00, 20:00-23:00 UTC)"

    c.execute("""
        UPDATE pair_parameters
        SET portfolio_config_json = ?,
            notes = ?,
            session_window = ?,
            target_mode = 'DYNAMIC_ATR',
            sl_atr_mult = 1.8,
            tp_atr_mult = 2.5,
            max_hold_bars = 16,
            enable_breakeven = 0,
            updated_at = ?
        WHERE symbol = 'EURJPY';
    """, (
        json.dumps(eurjpy_cfg, indent=2),
        notes_text,
        session_text,
        now_utc
    ))
    print(f"[OK] pair_parameters updated for EURJPY ({c.rowcount} row modified).")

    # 4. Insert into optimization_history
    opt_history_desc = (
        "4-Year Full History (2022-09-23 to 2026-10-01) "
        "[Zero-Leakage SM Triple-Swing Portfolio: C4 8h + C5 6h + P3 4h]"
    )
    sm1_json_str = json.dumps(eurjpy_cfg.get("SM1", {}), indent=2)

    c.execute("""
        INSERT INTO optimization_history (
            symbol, run_timestamp, date_range, best_params_json,
            win_rate, profit_factor, net_return, total_pips, trades_count
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
    """, (
        "EURJPY",
        now_utc,
        opt_history_desc,
        sm1_json_str,
        71.2,
        3.59,
        276.0,
        5210.4,
        417
    ))
    print(f"[OK] optimization_history logged entry ID #{c.lastrowid} for EURJPY.")

    conn.commit()

    # 5. Verification query
    print("\n" + "=" * 80)
    print("VERIFYING DATABASE CONTENTS")
    print("=" * 80)
    c.execute("SELECT symbol, notes, updated_at, portfolio_config_json FROM pair_parameters WHERE symbol = 'EURJPY';")
    row = c.fetchone()
    if row:
        stored_cfg = json.loads(row[3])
        print(f"Symbol:       {row[0]}")
        print(f"Notes:        {row[1]}")
        print(f"Updated At:   {row[2]}")
        print(f"Engines:      {stored_cfg.get('ENGINES')}")
        print(f"SM1 Setups:   {list(stored_cfg.get('SM1', {}).get('SETUPS', {}).keys())}")
        print(f"Portfolio PF: {stored_cfg.get('SM1', {}).get('PORTFOLIO_STATS', {}).get('FULL_4YEAR', {}).get('PF')}")

    conn.close()
    print("\n[SUCCESS] Database synchronization completed perfectly.")

if __name__ == "__main__":
    main()
