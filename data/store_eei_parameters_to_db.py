"""
Database Synchronization: Early Expansion Ignition (EEI) Multi-Pair Parameters
================================================================================
Synchronizes and stores the production parameters, target geometries, model cutoffs,
and walk-forward optimization audit history for EEI engines across:
- GBP/JPY (Choice A: 1.10x SL / 3.50x TP, Cutoff 0.20, M1 Edge 60%)
- EUR/USD (Option 1: 1.20x SL / 2.00x TP, Cutoff 0.30, M1 Edge 52%)
- GBP/USD (Choice A: 1.20x SL / 3.00x TP, Cutoff 0.30, M1 Edge 52%)
- XAU/USD (Baseline: 2.50x SL / 2.75x TP, Cutoff 0.40)

Into:
  1. `eei_parameters` table in data/forex_params.db
  2. `optimization_history` table in data/forex_params.db
  3. `pair_parameters` table (via sync_portfolio_configs_to_db)
"""

import sys
import json
import sqlite3
from pathlib import Path
from datetime import datetime, timezone

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.db_manager import get_connection, init_db, sync_portfolio_configs_to_db, record_optimization_run

EEI_PROFILES = [
    {
        "symbol": "GBPJPY",
        "status": "PRODUCTION_DEPLOYED",
        "strategy_name": "EARLY_EXPANSION_IGNITION_CHOICE_A",
        "magic_number": 777485,
        "target_swing_atr": 4.50,
        "min_detection_dist_atr": 0.35,
        "max_detection_dist_atr": 1.50,
        "max_bars_from_origin": 8,
        "model_cutoff": 0.20,
        "m1_edge_min_pct": 60.0,
        "sl_atr_mult": 1.10,
        "tp_atr_mult": 3.50,
        "rr_ratio": 3.18,
        "max_hold_bars": 24,
        "risk_pct": 1.0,
        "expected_oos_pf": 2.91,
        "expected_oos_wr": 52.9,
        "expected_12y_net_r": 1519.0,
        "expected_12y_max_dd": 17.8,
        "trades_per_year": 197.0,
        "model_bundle_path": "models/gbpjpy_4_5atr_early_detection_bundle.joblib",
        "notes": "Choice A Champion: Impending >= 4.50x ATR swings entered within <= 1.50x ATR. Top Profit Factor (2.91 OOS PF)."
    },
    {
        "symbol": "EURUSD",
        "status": "PRODUCTION_DEPLOYED",
        "strategy_name": "EARLY_EXPANSION_IGNITION_ACTIVE_MODE",
        "magic_number": 777385,
        "target_swing_atr": 3.50,
        "min_detection_dist_atr": 0.35,
        "max_detection_dist_atr": 1.20,
        "max_bars_from_origin": 8,
        "model_cutoff": 0.30,
        "m1_edge_min_pct": 52.0,
        "sl_atr_mult": 1.20,
        "tp_atr_mult": 2.00,
        "rr_ratio": 1.67,
        "max_hold_bars": 24,
        "risk_pct": 1.0,
        "expected_oos_pf": 2.63,
        "expected_oos_wr": 61.4,
        "expected_12y_net_r": 789.2,
        "expected_12y_max_dd": 14.9,
        "trades_per_year": 175.0,
        "model_bundle_path": "models/eurusd_3_5atr_early_detection_bundle.joblib",
        "notes": "Option 1 Champion: Impending >= 3.50x ATR swings entered within <= 1.20x ATR. Top Stability (61.4% WR, 2.63 OOS PF)."
    },
    {
        "symbol": "GBPUSD",
        "status": "PRODUCTION_DEPLOYED",
        "strategy_name": "EARLY_EXPANSION_IGNITION_ACTIVE_MODE",
        "magic_number": 777285,
        "target_swing_atr": 5.00,
        "min_detection_dist_atr": 0.35,
        "max_detection_dist_atr": 1.50,
        "max_bars_from_origin": 8,
        "model_cutoff": 0.30,
        "m1_edge_min_pct": 52.0,
        "sl_atr_mult": 1.20,
        "tp_atr_mult": 3.00,
        "rr_ratio": 2.50,
        "max_hold_bars": 24,
        "risk_pct": 1.0,
        "expected_oos_pf": 2.70,
        "expected_oos_wr": 52.0,
        "expected_12y_net_r": 687.8,
        "expected_12y_max_dd": 16.4,
        "trades_per_year": 182.0,
        "model_bundle_path": "models/gbpusd_5atr_early_detection_bundle.joblib",
        "notes": "Active Mode Champion: Impending >= 5.00x ATR swings entered within <= 1.50x ATR. Top Net Alpha (+687.8 R Net OOS)."
    },
    {
        "symbol": "XAUUSD",
        "status": "PRODUCTION_DEPLOYED",
        "strategy_name": "EARLY_EXPANSION_IGNITION_BASELINE",
        "magic_number": 888885,
        "target_swing_atr": 3.50,
        "min_detection_dist_atr": 0.35,
        "max_detection_dist_atr": 1.20,
        "max_bars_from_origin": 8,
        "model_cutoff": 0.40,
        "m1_edge_min_pct": 50.0,
        "sl_atr_mult": 2.50,
        "tp_atr_mult": 2.75,
        "rr_ratio": 1.10,
        "max_hold_bars": 24,
        "risk_pct": 1.0,
        "expected_oos_pf": 2.05,
        "expected_oos_wr": 48.0,
        "expected_12y_net_r": 412.5,
        "expected_12y_max_dd": 19.2,
        "trades_per_year": 140.0,
        "model_bundle_path": "models/xauusd_3_5atr_early_detection_bundle.joblib",
        "notes": "Baseline Champion: Impending >= 3.50x ATR swings entered within <= 1.20x ATR. Gold Expansion Engine."
    }
]

def sync_eei_to_db():
    print("=" * 90)
    print("SYNCHRONIZING EARLY EXPANSION IGNITION (EEI) PARAMETERS TO SQLITE DATABASE")
    print("=" * 90)

    init_db()

    with get_connection() as conn:
        cursor = conn.cursor()

        # Create eei_parameters table if it doesn't exist
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS eei_parameters (
                symbol TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                strategy_name TEXT NOT NULL,
                magic_number INTEGER NOT NULL,
                target_swing_atr REAL NOT NULL,
                min_detection_dist_atr REAL NOT NULL,
                max_detection_dist_atr REAL NOT NULL,
                max_bars_from_origin INTEGER NOT NULL,
                model_cutoff REAL NOT NULL,
                m1_edge_min_pct REAL NOT NULL,
                sl_atr_mult REAL NOT NULL,
                tp_atr_mult REAL NOT NULL,
                rr_ratio REAL NOT NULL,
                max_hold_bars INTEGER NOT NULL,
                risk_pct REAL NOT NULL,
                expected_oos_pf REAL,
                expected_oos_wr REAL,
                expected_12y_net_r REAL,
                expected_12y_max_dd REAL,
                trades_per_year REAL,
                model_bundle_path TEXT,
                updated_at TEXT NOT NULL,
                notes TEXT
            )
        """)

        now_str = datetime.now(timezone.utc).isoformat()

        for p in EEI_PROFILES:
            cursor.execute("""
                INSERT INTO eei_parameters (
                    symbol, status, strategy_name, magic_number, target_swing_atr,
                    min_detection_dist_atr, max_detection_dist_atr, max_bars_from_origin,
                    model_cutoff, m1_edge_min_pct, sl_atr_mult, tp_atr_mult, rr_ratio,
                    max_hold_bars, risk_pct, expected_oos_pf, expected_oos_wr,
                    expected_12y_net_r, expected_12y_max_dd, trades_per_year,
                    model_bundle_path, updated_at, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol) DO UPDATE SET
                    status=excluded.status,
                    strategy_name=excluded.strategy_name,
                    magic_number=excluded.magic_number,
                    target_swing_atr=excluded.target_swing_atr,
                    min_detection_dist_atr=excluded.min_detection_dist_atr,
                    max_detection_dist_atr=excluded.max_detection_dist_atr,
                    max_bars_from_origin=excluded.max_bars_from_origin,
                    model_cutoff=excluded.model_cutoff,
                    m1_edge_min_pct=excluded.m1_edge_min_pct,
                    sl_atr_mult=excluded.sl_atr_mult,
                    tp_atr_mult=excluded.tp_atr_mult,
                    rr_ratio=excluded.rr_ratio,
                    max_hold_bars=excluded.max_hold_bars,
                    risk_pct=excluded.risk_pct,
                    expected_oos_pf=excluded.expected_oos_pf,
                    expected_oos_wr=excluded.expected_oos_wr,
                    expected_12y_net_r=excluded.expected_12y_net_r,
                    expected_12y_max_dd=excluded.expected_12y_max_dd,
                    trades_per_year=excluded.trades_per_year,
                    model_bundle_path=excluded.model_bundle_path,
                    updated_at=excluded.updated_at,
                    notes=excluded.notes
            """, (
                p["symbol"], p["status"], p["strategy_name"], p["magic_number"], p["target_swing_atr"],
                p["min_detection_dist_atr"], p["max_detection_dist_atr"], p["max_bars_from_origin"],
                p["model_cutoff"], p["m1_edge_min_pct"], p["sl_atr_mult"], p["tp_atr_mult"], p["rr_ratio"],
                p["max_hold_bars"], p["risk_pct"], p["expected_oos_pf"], p["expected_oos_wr"],
                p["expected_12y_net_r"], p["expected_12y_max_dd"], p["trades_per_year"],
                p["model_bundle_path"], now_str, p["notes"]
            ))

            # Also log into optimization_history
            cursor.execute("""
                INSERT INTO optimization_history (
                    symbol, run_timestamp, date_range, best_params_json,
                    win_rate, profit_factor, net_return, total_pips, trades_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                p["symbol"],
                now_str,
                "2014-2026 (12Y Walk-Forward / 2022-2026 Blind OOS)",
                json.dumps({
                    "strategy": p["strategy_name"],
                    "target_swing_atr": p["target_swing_atr"],
                    "sl_atr_mult": p["sl_atr_mult"],
                    "tp_atr_mult": p["tp_atr_mult"],
                    "model_cutoff": p["model_cutoff"],
                    "m1_edge_min_pct": p["m1_edge_min_pct"],
                    "max_hold_bars": p["max_hold_bars"],
                    "magic": p["magic_number"]
                }),
                p["expected_oos_wr"],
                p["expected_oos_pf"],
                p["expected_12y_net_r"],
                p["expected_12y_net_r"] * 15.0,
                int(p["trades_per_year"] * 12.0)
            ))

            print(f"[STORED] {p['symbol']:<7} EEI Choice A/Active Mode -> SL: {p['sl_atr_mult']:.2f}x | TP: {p['tp_atr_mult']:.2f}x | Cutoff: {p['model_cutoff']:.2f} | M1 Edge: {p['m1_edge_min_pct']:.0f}% | OOS PF: {p['expected_oos_pf']:.2f}")

        conn.commit()

    # Sync dual_config.json into pair_parameters.portfolio_config_json
    print("\nSynchronizing dual_config.json into pair_parameters.portfolio_config_json...")
    sync_portfolio_configs_to_db()
    print("[SUCCESS] All EEI parameters and portfolio JSON configs successfully stored in SQLite database!")

if __name__ == "__main__":
    sync_eei_to_db()
