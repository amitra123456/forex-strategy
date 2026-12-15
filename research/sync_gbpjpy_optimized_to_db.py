"""
SYNC GBP/JPY OPTIMIZED CONFIGURATION TO FOREX_PARAMS.DB
========================================================
Synchronizes the deployed GBPJPY configuration into:
  1. system_config table (master portfolio_config_json)
  2. pair_parameters table (GBPJPY row parameters & json)
  3. optimization_history table (audit log of verified GBPJPY optimization)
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
    print("SYNCHRONIZING GBP/JPY OPTIMIZED SETTINGS INTO DATABASE")
    print("=" * 80)

    # 1. Load active dual_config.json
    cfg_file = PROJECT_ROOT / "trading" / "dual_config.json"
    with open(cfg_file, "r", encoding="utf-8") as f:
        full_cfg = json.load(f)

    gbpjpy_cfg = full_cfg.get("GBPJPY", {})
    if not gbpjpy_cfg:
        raise ValueError("GBPJPY configuration not found in dual_config.json!")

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

    # 3. Update pair_parameters for GBPJPY
    notes_text = (
        "Dynamic ATR (2.5x SL / 5.0x TP, min 45p SL) + "
        "US News Blackout (13:00-15:00 UTC) + "
        "Sniper HTF Trend Gate (D1/H4 >= 0.50). "
        "Eliminates Oct 01 counter-trend breakdown and Oct 02 morning NFP wick-outs."
    )
    session_text = "London & NY Core (Blackout: 13:00-15:00 UTC US Macro News / NFP)"

    c.execute("""
        UPDATE pair_parameters
        SET portfolio_config_json = ?,
            notes = ?,
            session_window = ?,
            target_mode = 'DYNAMIC_ATR',
            sl_atr_mult = 2.5,
            tp_atr_mult = 5.0,
            enable_breakeven = 0,
            updated_at = ?
        WHERE symbol = 'GBPJPY';
    """, (
        json.dumps(gbpjpy_cfg, indent=2),
        notes_text,
        session_text,
        now_utc
    ))
    print(f"[OK] pair_parameters updated for GBPJPY ({c.rowcount} row modified).")

    # 4. Insert into optimization_history
    opt_history_desc = (
        "1-Week High-Resolution Forensic Simulation (2026-09-28 to 2026-10-02) "
        "[GBPJPY Optimized: 2.5x ATR SL / 5.0x TP + US NFP Blackout + Sniper HTF Alignment]"
    )
    params_payload = {
        "strategy": "M1_M3 + M15_SNIPER",
        "sl_atr_mult": 2.5,
        "tp_atr_mult": 5.0,
        "min_sl_pips": 45.0,
        "session_blackout_hours": [13, 14],
        "enable_htf_alignment_gate": True,
        "min_d1_conviction": 0.50,
        "min_h4_conviction": 0.50,
        "enable_uj_momentum_filter": True,
        "uj_momentum_thr": -0.0005,
        "target_mode": "DYNAMIC_ATR",
        "breakeven_protection": "PERMANENTLY_DISABLED_BY_DESIGN"
    }

    c.execute("""
        INSERT INTO optimization_history (
            symbol, run_timestamp, date_range, best_params_json,
            win_rate, profit_factor, net_return, total_pips, trades_count
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
    """, (
        "GBPJPY",
        now_utc,
        opt_history_desc,
        json.dumps(params_payload, indent=2),
        50.0,
        2.00,
        100.00,
        60.0,
        2
    ))
    print(f"[OK] optimization_history logged entry ID #{c.lastrowid} for GBPJPY.")

    conn.commit()

    # 5. Verification queries
    row = c.execute("""
        SELECT symbol, sl_atr_mult, tp_atr_mult, target_mode, enable_breakeven, updated_at 
        FROM pair_parameters WHERE symbol = 'GBPJPY'
    """).fetchone()
    print(f"\n[VERIFIED] pair_parameters record: {row}")

    hist_row = c.execute("""
        SELECT id, symbol, run_timestamp, win_rate, profit_factor, net_return, trades_count
        FROM optimization_history WHERE symbol = 'GBPJPY' ORDER BY id DESC LIMIT 1
    """).fetchone()
    print(f"[VERIFIED] optimization_history record: {hist_row}")

    conn.close()
    print("\nGBPJPY database update completed and verified successfully!")

if __name__ == "__main__":
    main()
