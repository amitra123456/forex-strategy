"""
Comprehensive Validation of Retrained EUR/USD Ecosystem (365d Decay + Orthogonal M3 + Structural Defenses)
Benchmarks performance across:
1. Full Multi-Year History (100,603 candles, ~4.0 years: Sep 2022 to Sep 2026)
2. Last 6 Months (April 1, 2026 to September 25, 2026) with 1% Account Risk Compounding
Outputs full trade metrics, monthly breakdown, win rates, and drawdown profiles.
"""

import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timezone

from config.pairs import get_pip_multiplier
from config.sessions import MASTER_SESSION_WINDOWS
from data.db_manager import get_pair_parameters
from analysis.simulation_engine import run_forex_simulation
from research.causal_feature_pipeline import (
    extract_causal_m1_features,
    extract_causal_m3_features,
    ORTHOGONAL_M3_COLS
)

def run_validation():
    print("=" * 95)
    print("🧪 COMPREHENSIVE VALIDATION: RETRAINED EUR/USD (365d DECAY + ORTHOGONAL M3 + DEFENSES)")
    print("=" * 95)

    symbol = "EURUSD"
    pip_mult = get_pip_multiplier(symbol)

    # 1. Load Data
    df = pd.read_parquet(root_dir / "data" / "historical" / "EURUSD_M15.parquet")
    if "time" not in df.columns:
        df["time"] = df.index
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)
    n_bars = len(df)
    print(f"Loaded {n_bars:,} M15 candles from {df['time'].iloc[0].strftime('%Y-%m-%d')} to {df['time'].iloc[-1].strftime('%Y-%m-%d')}")

    # 2. Load Retrained Models
    m1_pkg = joblib.load(root_dir / "models" / "lgbm_m1_eurusd_research.joblib")
    m3_pkg = joblib.load(root_dir / "models" / "lgbm_model3_eurusd_research.joblib")
    print(f"✅ Loaded M1: {m1_pkg['architecture_version']} (features: {len(m1_pkg['feature_cols'])}, half-life: {m1_pkg.get('best_half_life')}d)")
    print(f"✅ Loaded M3: {m3_pkg['architecture_version']} (features: {len(m3_pkg['feature_cols'])}, half-life: {m3_pkg.get('best_half_life')}d)")

    # 3. Extract Features and Predict Probs
    print("\nComputing strictly causal M1 probabilities...")
    feat_m1 = extract_causal_m1_features(df, symbol)
    m1_cols = m1_pkg["feature_cols"]
    p_m1 = m1_pkg["model"].predict_proba(feat_m1[m1_cols].values)[:, 1]

    print("Computing pure orthogonal M3 probabilities (Long & Short)...")
    df_long = extract_causal_m3_features(df, symbol, p_m1, direction=1)
    df_short = extract_causal_m3_features(df, symbol, p_m1, direction=-1)
    m3_cols = m3_pkg["feature_cols"]
    p_m3_long = m3_pkg["model"].predict_proba(df_long[m3_cols].values)[:, 1]
    p_m3_short = m3_pkg["model"].predict_proba(df_short[m3_cols].values)[:, 1]

    # Session window
    sess_str = "🗽 EUR/USD Best: NY Afternoon & London Fix (11:00 AM – 4:00 PM NY)"
    sess_allowed = MASTER_SESSION_WINDOWS.get(sess_str, [(15, 20)])

    # Setup 1% Risk Compounding Simulator helper
    def evaluate_1pct_risk(trades_df, initial_balance=10000.0, risk_pct=0.01):
        if trades_df.empty:
            return initial_balance, 0.0, 0.0
        bal = initial_balance
        equity_curve = [bal]
        for _, t in trades_df.iterrows():
            sl_pips = abs(t.get("sl_pips", 14.3))
            if sl_pips <= 0.1:
                sl_pips = 14.3
            risk_amount = bal * risk_pct
            dollar_per_pip = risk_amount / sl_pips
            pnl_pips = t["pips"]
            trade_pnl = pnl_pips * dollar_per_pip
            bal += trade_pnl
            bal = max(bal, 100.0) # floor
            equity_curve.append(bal)
        equity_curve = np.array(equity_curve)
        peak = np.maximum.accumulate(equity_curve)
        dd = (peak - equity_curve) / peak * 100.0
        max_dd = np.max(dd) if len(dd) > 0 else 0.0
        ret_pct = ((bal - initial_balance) / initial_balance) * 100.0
        return bal, ret_pct, max_dd

    # 4. Simulation Across All History
    print("\n" + "=" * 60)
    print("▶ RUNNING FULL 4-YEAR BACKTEST (ALL 100,603 BARS)...")
    print("=" * 60)
    trades_all, eq_all, met_all = run_forex_simulation(
        df=df,
        symbol=symbol,
        target_mode="Dynamic ATR Multipliers",
        sl_atr_mult=2.3,
        sl_buffer_pips=1.5,
        tp_atr_mult=2.6,
        max_tp_pips_cap=24.0,
        enable_long_macro_wick_armor=True,
        enable_asian_range_filter=True,
        asian_range_max_atr=4.0,
        enable_london_fix_filter=False,
        long_slope_mode="Off",
        short_slope_mode="Off",
        max_hold_bars=16,
        session_allowed=sess_allowed,
        spread_pips=1.2,
        lot_size=0.20,
        long_thresh=0.55,
        short_thresh=0.45,
        enable_breakeven=False,
        use_model3_gate=True,
        model3_threshold=0.70,
        ml_probs_custom=p_m1,
        m3_probs_long=p_m3_long,
        m3_probs_short=p_m3_short
    )

    print(f"Total Trades: {met_all.get('trades', 0)} ({met_all.get('win_count', 0)} W / {met_all.get('loss_count', 0)} L)")
    print(f"Win Rate: {met_all.get('win_rate_pct', 0):.1f}%")
    print(f"Profit Factor: {met_all.get('profit_factor', 0):.2f}")
    print(f"Net Pips: {met_all.get('total_pips', 0):+.1f} pips")
    print(f"Max Drawdown: {met_all.get('max_dd_pct', 0):.2f}%")

    # 5. Simulation Across Last 6 Months (Apr 1, 2026 to Sep 25, 2026)
    cutoff_6m = pd.Timestamp("2026-04-01", tz="UTC")
    mask_6m = df["time"] >= cutoff_6m
    df_6m = df[mask_6m].copy().reset_index(drop=True)
    p_m1_6m = p_m1[mask_6m]
    p_m3_long_6m = p_m3_long[mask_6m]
    p_m3_short_6m = p_m3_short[mask_6m]

    print("\n" + "=" * 60)
    print("▶ RUNNING LAST 6 MONTHS BACKTEST (APRIL – SEPTEMBER 2026)...")
    print("=" * 60)
    trades_6m, eq_6m, met_6m = run_forex_simulation(
        df=df_6m,
        symbol=symbol,
        target_mode="Dynamic ATR Multipliers",
        sl_atr_mult=2.3,
        sl_buffer_pips=1.5,
        tp_atr_mult=2.6,
        max_tp_pips_cap=24.0,
        enable_long_macro_wick_armor=True,
        enable_asian_range_filter=True,
        asian_range_max_atr=4.0,
        enable_london_fix_filter=False,
        long_slope_mode="Off",
        short_slope_mode="Off",
        max_hold_bars=16,
        session_allowed=sess_allowed,
        spread_pips=1.2,
        lot_size=0.20,
        long_thresh=0.55,
        short_thresh=0.45,
        enable_breakeven=False,
        use_model3_gate=True,
        model3_threshold=0.70,
        ml_probs_custom=p_m1_6m,
        m3_probs_long=p_m3_long_6m,
        m3_probs_short=p_m3_short_6m
    )

    print(f"Total Trades (6M): {met_6m.get('trades', 0)} ({met_6m.get('win_count', 0)} W / {met_6m.get('loss_count', 0)} L)")
    print(f"Win Rate (6M): {met_6m.get('win_rate_pct', 0):.1f}%")
    print(f"Profit Factor (6M): {met_6m.get('profit_factor', 0):.2f}")
    print(f"Net Pips (6M): {met_6m.get('total_pips', 0):+.1f} pips")
    print(f"Max Drawdown (6M): {met_6m.get('max_dd_pct', 0):.2f}%")

    # 1% Account Risk Compounding for 6M
    end_bal, ret_pct_1pct, max_dd_1pct = evaluate_1pct_risk(trades_6m, initial_balance=10000.0, risk_pct=0.01)
    print(f"1% Risk Return (6M): {ret_pct_1pct:+.2f}% (Ending Balance: ${end_bal:,.2f})")
    print(f"1% Risk Max DD (6M): {max_dd_1pct:.2f}%")

    # 6. Monthly Breakdown for 2026
    if not trades_all.empty:
        trades_all["exit_time"] = pd.to_datetime(trades_all["exit_time"], utc=True)
        trades_all["year_month"] = trades_all["exit_time"].dt.to_period("M")
        
        monthly = trades_all[trades_all["exit_time"] >= pd.Timestamp("2026-01-01", tz="UTC")].groupby("year_month").agg(
            trades=("pips", "count"),
            wins=("pips", lambda x: (x > 0).sum()),
            losses=("pips", lambda x: (x <= 0).sum()),
            win_rate=("pips", lambda x: (x > 0).mean() * 100.0),
            net_pips=("pips", "sum")
        ).reset_index()

        print("\n" + "=" * 60)
        print("📅 2026 MONTH-BY-MONTH PERFORMANCE BREAKDOWN")
        print("=" * 60)
        print(monthly.to_string(index=False))

        print("\n" + "=" * 60)
        print("📅 2026 MONTH-BY-MONTH PERFORMANCE BREAKDOWN")
        print("=" * 60)
        print(monthly.to_string(index=False))

    return met_all, met_6m, ret_pct_1pct, max_dd_1pct

if __name__ == "__main__":
    run_validation()
