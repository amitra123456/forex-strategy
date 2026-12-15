"""
Database update script for ANT_FOREX forex_params.db
Synchronizes all 5 EEI production engines and MTF sweet spot overlays into SQLite database.
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path("data/forex_params.db")

def update_eei_params():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    now_iso = datetime.now(timezone.utc).isoformat()

    records = [
        (
            "GBPJPY",
            "PRODUCTION_DEPLOYED",
            "EARLY_EXPANSION_IGNITION_CHOICE_A_H4_TRENDNET",
            777485,
            4.50,
            0.35,
            1.50,
            8,
            0.20,
            60.0,
            1.10,
            3.50,
            3.18,
            24,
            1.0,
            3.41,
            56.8,
            1376.9,
            12.6,
            128.2,
            "models/gbpjpy_4_5atr_early_detection_bundle.joblib",
            now_iso,
            "Layer 3: H4 Strong TrendNet (p_h4 >= 0.50 BUY / <= 0.50 SELL). 3.41 OOS PF (+0.32 lift), 56.8% WR, 12.6 R DD (slashed 42%), 128.2 trades/yr."
        ),
        (
            "EURUSD",
            "PRODUCTION_DEPLOYED",
            "EARLY_EXPANSION_IGNITION_DUAL_CONFLUENCE",
            777385,
            3.50,
            0.35,
            1.20,
            8,
            0.30,
            52.0,
            1.20,
            2.00,
            1.67,
            24,
            1.0,
            2.02,
            55.2,
            1057.1,
            13.7,
            190.5,
            "models/eurusd_3_5atr_early_detection_bundle.joblib",
            now_iso,
            "Dual Confluence: D1 + H4 Aligned (p_d1 >= 0.50 & p_h4 >= 0.50 BUY / <= 0.50 SELL). 2.02 OOS PF (+0.18 lift), 55.2% WR, 13.7 R DD (slashed 24%), 190.5 trades/yr."
        ),
        (
            "GBPUSD",
            "PRODUCTION_DEPLOYED",
            "EARLY_EXPANSION_IGNITION_DUAL_SHIELD",
            777285,
            5.00,
            0.35,
            1.50,
            8,
            0.30,
            52.0,
            1.20,
            3.00,
            2.50,
            24,
            1.0,
            2.19,
            48.6,
            185.7,
            7.0,
            22.5,
            "models/gbpusd_5atr_early_detection_bundle.joblib",
            now_iso,
            "Dual D1+H4 Anti-Adverse Shield (p_d1 >= 0.40 & p_h4 >= 0.40 BUY / <= 0.60 SELL). 2.19 OOS PF (+0.71 lift), 48.6% WR, 7.0 R DD (slashed 47%), 22.5 trades/yr."
        ),
        (
            "XAUUSD",
            "PRODUCTION_DEPLOYED",
            "EARLY_EXPANSION_IGNITION_H1_TRENDNET",
            888885,
            3.50,
            0.35,
            1.20,
            8,
            0.25,
            50.0,
            1.50,
            3.00,
            2.00,
            24,
            1.0,
            2.75,
            61.1,
            4749.8,
            20.5,
            688.4,
            "models/xauusd_3_5atr_early_detection_bundle.joblib",
            now_iso,
            "Layer 4: H1 TrendNet (p_h1 >= 0.50 BUY / <= 0.50 SELL). 2.75 OOS PF (+0.18 lift), 61.1% WR, 20.5 R DD (slashed 19%), 688.4 trades/yr."
        ),
        (
            "USDJPY",
            "PRODUCTION_DEPLOYED",
            "EARLY_EXPANSION_IGNITION_OPTION_2_H4_SHIELD",
            777185,
            3.50,
            0.35,
            1.25,
            8,
            0.35,
            60.0,
            1.40,
            3.50,
            2.50,
            24,
            1.0,
            3.67,
            61.2,
            559.5,
            6.0,
            43.9,
            "models/usdjpy_3_5atr_early_detection_bundle.joblib",
            now_iso,
            "USD/JPY Option 2 High-Yield EEI with H4 Anti-Adverse Shield (p_h4 >= 0.40 BUY / <= 0.60 SELL): 3.67 OOS PF, 61.2% WR, 6.0 R Max DD, 43.9 trades/yr."
        ),
        (
            "EURJPY",
            "PRODUCTION_DEPLOYED",
            "EARLY_EXPANSION_IGNITION_OPTION_A_H4_CONVICTION",
            777785,
            4.00,
            0.35,
            1.50,
            8,
            0.25,
            60.0,
            1.10,
            4.00,
            3.64,
            24,
            1.0,
            2.48,
            46.4,
            1520.4,
            12.7,
            104.3,
            "models/eurjpy_4_0atr_early_detection_bundle.joblib",
            now_iso,
            "EUR/JPY Option A Champion (SL 1.10x / TP 4.00x ATR) with Layer 3 H4 High Conviction Overlay (p_h4 >= 0.53 BUY / <= 0.47 SELL): 2.48 OOS PF, 46.4% WR, 12.7 R Max DD, 104.3 trades/yr."
        ),
        (
            "AUDUSD",
            "PRODUCTION_DEPLOYED",
            "EARLY_EXPANSION_IGNITION_OPTION_A_DUAL_CONFLUENCE",
            777585,
            3.50,
            0.35,
            1.50,
            8,
            0.25,
            60.0,
            1.10,
            4.50,
            4.09,
            24,
            1.0,
            3.76,
            53.7,
            559.9,
            8.0,
            94.0,
            "models/audusd_3_5atr_early_detection_bundle.joblib",
            now_iso,
            "AUD/USD Option A Champion (SL 1.10x / TP 4.50x ATR, 1:4.09 RR) with Layer 6 Dual Confluence Overlay (D1 + H4 Aligned: p_d1 >= 0.50 & p_h4 >= 0.50 BUY / <= 0.50 SELL): 3.76 Blind OOS PF, 53.7% WR, 8.0 R Max DD, 94.0 trades/yr."
        ),
        (
            "USDCAD",
            "PRODUCTION_DEPLOYED",
            "EARLY_EXPANSION_IGNITION_OPTION_A_H4_SHIELD",
            777685,
            4.00,
            0.35,
            1.50,
            8,
            0.35,
            0.0,
            1.50,
            3.50,
            2.33,
            24,
            1.0,
            2.22,
            50.0,
            534.0,
            6.1,
            13.5,
            "models/usdcad_4_0atr_early_detection_bundle.joblib",
            now_iso,
            "USD/CAD Option A Champion (SL 1.50x / TP 3.50x ATR, 1:2.33 RR) with Layer 8 H4 Anti-Adverse Shield (p_h4 >= 0.40 BUY / <= 0.60 SELL): 2.22 Blind OOS PF, 50.0% WR, 6.1 R Max DD, 13.5 trades/yr, +534.0 R 12-Year Net Alpha."
        )
    ]

    for rec in records:
        c.execute("""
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
        """, rec)

    conn.commit()
    print("✅ All 5 production pairs successfully written and committed to forex_params.db!")

    # Verify rows
    c.execute("SELECT symbol, strategy_name, sl_atr_mult, tp_atr_mult, expected_oos_pf, expected_oos_wr, trades_per_year, expected_12y_max_dd FROM eei_parameters")
    rows = c.fetchall()
    print("\nCurrent Database State (eei_parameters):")
    print(f"{'Symbol':<8} {'Strategy':<45} {'SL/TP Mult':<12} {'PF':<6} {'WR%':<6} {'Trades/Yr':<10} {'Max DD (R)':<10}")
    print("-" * 100)
    for r in rows:
        geom = f"{r[2]:.2f}/{r[3]:.2f}"
        print(f"{r[0]:<8} {r[1]:<45} {geom:<12} {r[4]:<6.2f} {r[5]:<6.1f}% {r[6]:<10.1f} {r[7]:<10.1f} R")

    conn.close()

if __name__ == "__main__":
    update_eei_params()
