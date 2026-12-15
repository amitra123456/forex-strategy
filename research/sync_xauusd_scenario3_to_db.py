"""
SYNC XAU/USD SCENARIO 3 CONFIGURATION TO FOREX_PARAMS.DB
=========================================================
Synchronizes the deployed Scenario 3 settings into:
  1. system_config table (master portfolio_config_json)
  2. pair_parameters table (XAUUSD row parameters & json)
  3. optimization_history table (audit log of verified Scenario 3 optimization)
"""

import sys
import sqlite3
import json
from datetime import datetime, timezone
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def main():
    print("=" * 80)
    print("SYNCHRONIZING XAU/USD SCENARIO 3 SETTINGS INTO DATABASE")
    print("=" * 80)

    # 1. Load active dual_config.json
    cfg_file = PROJECT_ROOT / "trading" / "dual_config.json"
    with open(cfg_file, "r", encoding="utf-8") as f:
        full_cfg = json.load(f)

    xau_cfg = full_cfg.get("XAUUSD", {})
    if not xau_cfg:
        raise ValueError("XAUUSD configuration not found in dual_config.json!")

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

    # 3. Update pair_parameters for XAUUSD
    notes_text = (
        "Scenario 3 Optimized: SM1 Dynamic ATR (1.0x SL / 3.0x TP) + "
        "US News & Fix Blackout (13:00-16:00 UTC) + "
        "Bounded VWAP Discount (-1.5 to +0.3 ATR). 66.7% WR, 3.49 PF, +$746.83 Net Return."
    )
    session_text = "Asia & London Core (Blackout: 13:00-16:00 UTC US Macro News / London Fix)"

    c.execute("""
        UPDATE pair_parameters
        SET portfolio_config_json = ?,
            notes = ?,
            session_window = ?,
            target_mode = 'DYNAMIC_ATR',
            sl_atr_mult = 1.0,
            tp_atr_mult = 3.0,
            sl_buffer_pips = 50.0,
            max_hold_bars = 48,
            enable_breakeven = 0,
            updated_at = ?
        WHERE symbol = 'XAUUSD';
    """, (
        json.dumps(xau_cfg, indent=2),
        notes_text,
        session_text,
        now_utc
    ))
    print(f"[OK] pair_parameters updated for XAUUSD ({c.rowcount} row modified).")

    # 4. Insert into optimization_history
    opt_history_desc = (
        "1-Week High-Resolution Forensic Simulation (2026-09-28 to 2026-10-02) "
        "[Scenario 3: Combined News Blackout + Bounded VWAP + 1.0x SL / 3.0x TP]"
    )
    params_payload = {
        "scenario": "Scenario 3: Combined News + Bounded VWAP",
        "sl_atr_mult": 1.0,
        "tp_atr_mult": 3.0,
        "sl_buffer_pips": 50.0,
        "sl_buffer_dollars": 5.0,
        "session_blackout_hours": [13, 14, 15],
        "min_vwap_discount": -1.5,
        "max_vwap_discount": 0.3,
        "target_mode": "DYNAMIC_ATR",
        "breakeven_protection": "PERMANENTLY_DISABLED_BY_DESIGN",
        "risk_sm1": 1.0,
        "max_hold_bars": 48
    }

    c.execute("""
        INSERT INTO optimization_history (
            symbol, run_timestamp, date_range, best_params_json,
            win_rate, profit_factor, net_return, total_pips, trades_count
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
    """, (
        "XAUUSD",
        now_utc,
        opt_history_desc,
        json.dumps(params_payload, indent=2),
        66.7,
        3.49,
        746.83,
        106.8,
        9
    ))
    print(f"[OK] optimization_history logged entry ID #{c.lastrowid} for XAUUSD.")

    conn.commit()

    # 5. Verification queries
    row = c.execute("""
        SELECT symbol, sl_atr_mult, tp_atr_mult, sl_buffer_pips, target_mode, enable_breakeven, updated_at 
        FROM pair_parameters WHERE symbol = 'XAUUSD'
    """).fetchone()
    print(f"\n[VERIFIED] pair_parameters record: {row}")

    hist_row = c.execute("""
        SELECT id, symbol, run_timestamp, win_rate, profit_factor, net_return, trades_count
        FROM optimization_history WHERE symbol = 'XAUUSD' ORDER BY id DESC LIMIT 1
    """).fetchone()
    print(f"[VERIFIED] optimization_history record: {hist_row}")

    conn.close()
    print("\nDatabase update completed and verified successfully!")

if __name__ == "__main__":
    main()
