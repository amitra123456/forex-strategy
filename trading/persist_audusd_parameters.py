"""
Persist AUD/USD Triple-Engine Production Parameters to dual_config.json and forex_params.db
========================================================================================
Antigravity Forex Research (ANT_FOREX)
"""

import json
import sqlite3
import sys
from pathlib import Path
from datetime import datetime, timezone

if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "trading" / "dual_config.json"
DB_PATH = PROJECT_ROOT / "data" / "forex_params.db"

audusd_config = {
    "SYSTEM_TYPE": "TRIPLE_ENGINE_PORTFOLIO",
    "STATUS": "PRODUCTION_DEPLOYED",
    "DEPLOYED": True,
    "ENGINES": ["M1_M3_MOMENTUM", "SM1_SWING_ALPHA", "M15_SNIPER_PULLBACK"],
    "M1_M3": {
        "ENABLED": True,
        "STRATEGY": "PEAK_COMPOSITE_M1_M3_H4_SM1",
        "M1_LONG_THRESH": 0.58,
        "M1_SHORT_THRESH": 0.42,
        "M3_GATE_THRESH": 0.40,
        "ENABLE_H4_SNIPER_OVERLAY": True,
        "H4_BULL_THRESH": 0.53,
        "H4_BEAR_THRESH": 0.47,
        "ENABLE_SM1_OVERLAY": True,
        "SM1_THRESH": 0.38,
        "EXECUTION_MODE": "SPLIT_ENTRY",
        "SL_PIPS_MKT": 20.0,
        "TP_PIPS_MKT": 60.0,
        "SL_PIPS_LMT": 10.0,
        "TP_PIPS_LMT": 70.0,
        "LIMIT_OFFSET_PIPS": 10.0,
        "LIMIT_MAX_WAIT_BARS": 16,
        "RUNAWAY_CANCEL_PIPS": 30.0,
        "MAX_HOLD_BARS": 48,
        "RISK_PCT_MKT": 0.5,
        "RISK_PCT_LMT": 0.5,
        "SESSION_START_UTC": 7,
        "SESSION_END_UTC": 18,
        "POST_EXIT_COOLDOWN_BARS": 1,
        "MAGIC": 777501,
        "PERFORMANCE_OOS_1Y": {
            "WIN_RATE": "42.7%",
            "PROFIT_FACTOR": 1.34,
            "NET_RETURN_R": "+11.69 R",
            "NET_PIPS": "+126.5 pips",
            "TRADES": 82,
            "MAX_DRAWDOWN_R": 7.44
        }
    },
    "M15_SNIPER": {
        "ENABLED": True,
        "ARCHITECTURE": "ARCHITECTURE_1_SHALLOW_PULLBACK",
        "DESCRIPTION": "Shallow Trend Pullback (D1+ H4+ H1-) with M15 EMA20 Turn Trigger",
        "ENABLE_M3_MACRO_OVERLAY": True,
        "M3_GATE_THRESH": 0.40,
        "ENABLE_SM1_PRECISION_OVERLAY": True,
        "SM1_CONVICTION_THRESH": 0.35,
        "EXECUTION_MODE": "SPLIT_ENTRY",
        "SL_PIPS_MKT": 25.0,
        "TP_PIPS_MKT": 75.0,
        "SL_PIPS_LMT": 13.0,
        "TP_PIPS_LMT": 87.0,
        "LIMIT_OFFSET_PIPS": 12.0,
        "LIMIT_MAX_WAIT_BARS": 16,
        "RUNAWAY_CANCEL_PIPS": 35.0,
        "MAX_HOLD_BARS": 80,
        "RISK_PCT_MKT": 0.5,
        "RISK_PCT_LMT": 0.5,
        "SESSION_START_UTC": 7,
        "SESSION_END_UTC": 18,
        "POST_EXIT_COOLDOWN_BARS": 1,
        "MAGIC_MKT": 777550,
        "MAGIC_LMT": 777551,
        "PERFORMANCE_OOS_1Y": {
            "WIN_RATE": "41.9%",
            "PROFIT_FACTOR": 1.26,
            "NET_RETURN_R": "+6.48 R",
            "NET_PIPS": "+54.7 pips",
            "TRADES": 62,
            "MAX_DRAWDOWN_R": 8.56
        }
    },
    "SM1": {
        "ENABLED": True,
        "STRATEGY": "TOKYO_TREND_SWEEP_REJECTION_H4_STRONG",
        "DESCRIPTION": "Causal Tokyo Asian Sweep Rejection (High/Low Wick >= 20%) + SM1 Conviction + H4 Strong Trend",
        "SM1_THRESH": 0.45,
        "M3_GATE_THRESH": 0.40,
        "H4_BULL_THRESH": 0.53,
        "H4_BEAR_THRESH": 0.47,
        "ASIAN_RANGE_MIN_PIPS": 15.0,
        "ASIAN_RANGE_MAX_PIPS": 55.0,
        "EXECUTION_MODE": "SPLIT_ENTRY",
        "SL_PIPS_MKT": 25.0,
        "TP_PIPS_MKT": 75.0,
        "SL_PIPS_LMT": 13.0,
        "TP_PIPS_LMT": 87.0,
        "LIMIT_OFFSET_PIPS": 12.0,
        "LIMIT_MAX_WAIT_BARS": 16,
        "RUNAWAY_CANCEL_PIPS": 35.0,
        "MAX_HOLD_BARS": 80,
        "RISK_PCT_MKT": 0.5,
        "RISK_PCT_LMT": 0.5,
        "SESSION_START_UTC": 7,
        "SESSION_END_UTC": 18,
        "POST_EXIT_COOLDOWN_BARS": 1,
        "MAGIC_MKT": 777502,
        "MAGIC_LMT": 777503,
        "BREAKEVEN_PROTECTION": "PERMANENTLY_DISABLED_BY_DESIGN",
        "PERFORMANCE_OOS_1Y": {
            "WIN_RATE": "57.4%",
            "PROFIT_FACTOR": 1.61,
            "NET_RETURN_R": "+9.32 R",
            "NET_PIPS": "+171.5 pips",
            "TRADES": 54,
            "MAX_DRAWDOWN_R": 4.74
        }
    },
    "BREAKEVEN_PROTECTION": "PERMANENTLY_DISABLED_BY_DESIGN"
}

def main():
    print("=" * 80)
    print("PERSISTING AUD/USD PRODUCTION PARAMETERS")
    print("=" * 80)

    # 1. Update dual_config.json
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    cfg["AUDUSD"] = audusd_config

    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=4)
    print("✅ dual_config.json updated with AUDUSD Triple-Engine configuration.")

    # 2. Update forex_params.db
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    now_ts = datetime.now(timezone.utc).isoformat()

    # Update pair_parameters
    cursor.execute("""
        UPDATE pair_parameters
        SET sl_pips = ?,
            tp_pips = ?,
            max_hold_bars = ?,
            enable_breakeven = 0,
            breakeven_trigger_pips = 0.0,
            enable_trailing = 0,
            updated_at = ?,
            notes = ?,
            portfolio_config_json = ?,
            long_thresh = ?,
            short_thresh = ?,
            use_model3 = 1,
            model3_threshold = ?,
            enable_m15_sniper_overlay = 1,
            m15_sniper_bull_thr = 0.52,
            m15_sniper_bear_thr = 0.48,
            enable_h1_sniper_overlay = 1,
            h1_sniper_bull_thr = 0.52,
            h1_sniper_bear_thr = 0.48,
            enable_china_macro_pause = 1,
            enable_asian_range_filter = 1
        WHERE symbol = 'AUDUSD'
    """, (
        25.0,
        75.0,
        80,
        now_ts,
        "Triple-Engine Portfolio: M1/M3 Core Peak (PF: 1.34, +11.7 R) + M15 Sniper Arch 1 (PF: 1.26, +6.5 R) + SM1 Tokyo Trend Sweep (PF: 1.61, +9.3 R) - CLEAN CAUSAL DEPLOYED",
        json.dumps(audusd_config),
        0.58,
        0.42,
        0.40
    ))

    # Insert into optimization_history
    opt_runs = [
        ("AUDUSD", now_ts, "1Y Holdout (2025-10-02 to 2026-10-02) [Clean Causal M1/M3]", json.dumps(audusd_config["M1_M3"]), 42.7, 1.34, 11.69, 126.5, 82),
        ("AUDUSD", now_ts, "1Y Holdout (2025-10-02 to 2026-10-02) [Clean Causal M15 Sniper Arch 1]", json.dumps(audusd_config["M15_SNIPER"]), 41.9, 1.26, 6.48, 54.7, 62),
        ("AUDUSD", now_ts, "1Y Holdout (2025-10-02 to 2026-10-02) [Clean Causal SM1 Tokyo Trend Sweep]", json.dumps(audusd_config["SM1"]), 57.4, 1.61, 9.32, 171.5, 54)
    ]

    for run in opt_runs:
        cursor.execute("""
            INSERT INTO optimization_history (symbol, run_timestamp, date_range, best_params_json, win_rate, profit_factor, net_return, total_pips, trades_count)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, run)

    conn.commit()
    conn.close()
    print("✅ forex_params.db successfully updated with AUDUSD parameters & optimization history.")

if __name__ == "__main__":
    main()
