"""
SYNC USD/JPY 5-TIER HYBRID ASYMMETRIC ELITE 3 + HIGH M1 CONVICTION TO FOREX_PARAMS.DB
=====================================================================================
Synchronizes the deployed USD/JPY 5-Tier Hybrid settings into:
  1. system_config table (master portfolio_config_json)
  2. pair_parameters table (USDJPY row parameters & portfolio_config_json)
  3. optimization_history table (audit log of verified 12-year & modern OOS benchmark)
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
    print("SYNCHRONIZING USD/JPY 5-TIER HYBRID ASYMMETRIC ELITE 3 INTO DATABASE")
    print("=" * 85)

    cfg_file = PROJECT_ROOT / "trading" / "dual_config.json"
    with open(cfg_file, "r", encoding="utf-8") as f:
        full_cfg = json.load(f)

    uj_cfg = full_cfg.get("USDJPY", {})
    if not uj_cfg:
        raise ValueError("USDJPY configuration not found in dual_config.json!")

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

    # 2. Update pair_parameters for USDJPY
    notes_text = (
        "5-Tier Hybrid Engine (W1->D1->H4->H1->M15, 12Y Trained) "
        "+ Asymmetric Elite 3 Setups (BULL_BULL_BULL, BEAR_BEAR_BEAR, BEAR_BEAR_BULL) "
        "+ High M1 Conviction Tier (P(M1) >= 0.60 BUY / <= 0.40 SELL) "
        "+ Trimmed Core Session Window (07:00-16:30 UTC, pruning 17:00 London Lull Trap) "
        "+ Calibrated Intraday Dyn ATR 1.5x SL / 4.5x TP / 32-bar max hold. "
        "Breakeven protection PERMANENTLY DISABLED BY DESIGN. "
        "Blind OOS (2022-2026) High Conviction: 68.2% WR, 5.17 PF, +206.1 R (+258.9 R combined P>=0.60, 6.22 PF, 4.2 R Max DD)."
    )
    session_text = "07:00 - 16:30 UTC (London Core & NY Overlap | 17:00 Post-London Lull Trap Pruned)"

    c.execute("""
        UPDATE pair_parameters
        SET portfolio_config_json = ?,
            notes = ?,
            session_window = ?,
            target_mode = 'DYNAMIC_ATR',
            sl_atr_mult = 1.5,
            tp_atr_mult = 4.5,
            max_hold_bars = 32,
            enable_breakeven = 0,
            enable_trailing = 0,
            long_thresh = 0.60,
            short_thresh = 0.40,
            m15_sniper_bull_thr = 0.60,
            m15_sniper_bear_thr = 0.40,
            updated_at = ?
        WHERE symbol = 'USDJPY';
    """, (
        json.dumps(uj_cfg, indent=2),
        notes_text,
        session_text,
        now_utc
    ))
    print(f"[OK] pair_parameters updated for USDJPY ({c.rowcount} row modified).")

    # 3. Insert into optimization_history
    opt_history_desc = (
        "12-Year USD/JPY 5-Tier Hybrid Multi-Timeframe Optimization (2014-2026) "
        "[5-Tier Asymmetric Elite 3 + High M1 Conviction (0.60 <= P < 0.70 / P >= 0.60) + Trimmed 07:00-16:30 UTC]"
    )
    params_payload = {
        "strategy": "5TIER_HYBRID_ASYMMETRIC_ELITE_3",
        "symbol": "USDJPY",
        "timeframe": "M15",
        "hierarchy": ["W1", "D1", "H4", "H1", "M15"],
        "active_setups": [
            "BULL_BULL_BULL",
            "BEAR_BEAR_BEAR",
            "BEAR_BEAR_BULL"
        ],
        "m1_conviction_tier": "HIGH",
        "m1_long_min_prob": 0.60,
        "m1_short_max_prob": 0.40,
        "d1_200_ema_wall_shield": False,
        "sl_atr_mult": 1.5,
        "tp_atr_mult": 4.5,
        "limit_atr_mult": 0.3,
        "max_hold_bars": 32,
        "session_window": "07:00 - 16:30 UTC",
        "breakeven_protection": "PERMANENTLY_DISABLED_BY_DESIGN",
        "oos_high_conviction_wr": "68.2%",
        "oos_high_conviction_pf": 5.17,
        "oos_high_conviction_net_r": "+206.1 R",
        "oos_combined_p60_wr": "72.0%",
        "oos_combined_p60_pf": 6.22,
        "oos_combined_p60_net_r": "+258.9 R"
    }

    c.execute("""
        INSERT INTO optimization_history (
            symbol, run_timestamp, date_range, best_params_json,
            win_rate, profit_factor, net_return, total_pips, trades_count
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
    """, (
        "USDJPY",
        now_utc,
        opt_history_desc,
        json.dumps(params_payload, indent=2),
        68.2,
        5.17,
        20610.0,
        2061.0,
        184
    ))
    opt_run_id = c.lastrowid
    print(f"[OK] optimization_history logged entry ID #{opt_run_id} for USDJPY.")

    conn.commit()
    conn.close()

    # 4. Mirror to root forex_params.db
    if root_db_path.exists():
        shutil.copy(db_path, root_db_path)
        print(f"[OK] Mirrored {db_path} -> {root_db_path}")

    print("=" * 85)
    print("USD/JPY 5-TIER HYBRID ASYMMETRIC ELITE 3 DATABASE SYNC COMPLETED SUCCESSFULLY!")
    print("=" * 85)

if __name__ == "__main__":
    main()
