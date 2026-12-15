"""
End-to-End 4-Year Backtest Simulator for Optimized M1 & M3 Models (ANT_FOREX)
Benchmarks the Baseline Production Models vs. the Newly Discovered M1 & M3 Feature Sets
Across all 100,992 M15 bars (~4.0 years) with zero breakeven and realistic 2.0p spread.
"""

import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timezone

from config.pairs import get_pip_multiplier
from config.sessions import MASTER_SESSION_WINDOWS
from data.db_manager import get_pair_parameters
from analysis.simulation_engine import run_forex_simulation
from research.m1_m3_feature_lab import load_synchronized_dataset, extract_feature_universe

RESEARCH_DIR = root_dir / "research"
RESEARCH_MODELS_DIR = RESEARCH_DIR / "models"


def run_comparative_backtest(symbol: str = "GBPJPY"):
    print(f"\n{'='*95}")
    print(f"📊 4-YEAR END-TO-END BENCHMARK: BASELINE VS. OPTIMIZED M1+M3 FOR {symbol}")
    print(f"{'='*95}\n")

    # 1. Load data
    df = load_synchronized_dataset(symbol)
    params = get_pair_parameters(symbol)
    sess_str = params.get("session_window", "All Sessions (24/5 Global)")
    sess_allowed = MASTER_SESSION_WINDOWS.get(sess_str, [(0, 24)])

    # 2. Check model artifacts
    opt_m1_path = RESEARCH_MODELS_DIR / "lgbm_m1_gbpjpy_optimized.joblib"
    opt_m3_path = RESEARCH_MODELS_DIR / "lgbm_m3_gbpjpy_optimized.joblib"

    if not opt_m1_path.exists() or not opt_m3_path.exists():
        print(f"[ERROR] Optimized model artifacts not yet found in {RESEARCH_MODELS_DIR}. Ensure optimization lab finishes first.")
        return

    m1_opt_pkg = joblib.load(opt_m1_path)
    m3_opt_pkg = joblib.load(opt_m3_path)

    print(f"✅ Loaded Optimized M1: {m1_opt_pkg.get('candidate')} ({len(m1_opt_pkg['feature_cols'])} features)")
    print(f"✅ Loaded Optimized M3: {m3_opt_pkg.get('candidate')} ({len(m3_opt_pkg['feature_cols'])} features)")

    # 3. Compute probabilities for Optimized Models
    feat_df, _ = extract_feature_universe(df, symbol)
    m1_opt_model = m1_opt_pkg["model"]
    m1_opt_cols = m1_opt_pkg["feature_cols"]
    opt_m1_probs = m1_opt_model.predict_proba(feat_df[m1_opt_cols])[:, 1]

    # Model 3 probabilities
    m3_opt_model = m3_opt_pkg["model"]
    m3_opt_cols = m3_opt_pkg["feature_cols"]

    # Compute M3 inputs for both Long and Short directions
    pip_mult = get_pip_multiplier(symbol)
    close_series = df["close"]
    ema20 = close_series.ewm(span=20).mean()
    ema50 = close_series.ewm(span=50).mean()
    ema200 = close_series.ewm(span=200).mean()
    atr_series = pd.Series(df["high"] - df["low"]).rolling(14).mean().fillna(0.15) * pip_mult

    # Long features for M3
    m3_long_df = pd.DataFrame(index=df.index)
    m3_long_df["primary_prob"] = opt_m1_probs
    m3_long_df["conviction_strength"] = np.abs(opt_m1_probs - 0.50) * 2.0
    m3_long_df["trade_direction"] = 1
    m3_long_df["directional_stretch_ema20"] = ((close_series - ema20) * pip_mult / atr_series) * 1
    m3_long_df["directional_stretch_ema50"] = ((close_series - ema50) * pip_mult / atr_series) * 1
    m3_long_df["directional_stretch_ema200"] = ((close_series - ema200) * pip_mult / atr_series) * 1
    m3_long_df["prior_run_3_with_dir"] = ((close_series - close_series.shift(3)) * pip_mult / atr_series).fillna(0) * 1
    m3_long_df["prior_run_6_with_dir"] = ((close_series - close_series.shift(6)) * pip_mult / atr_series).fillna(0) * 1

    rng = df["high"] - df["low"] + 1e-5
    upper_w = (df["high"] - np.maximum(df["close"], df["open"])) / rng
    lower_w = (np.minimum(df["close"], df["open"]) - df["low"]) / rng
    m3_long_df["supportive_wick_ratio"] = lower_w
    m3_long_df["opposing_wick_ratio"] = upper_w
    m3_long_df["bar_range_vs_atr"] = (rng * pip_mult) / atr_series

    if "gbpusd_close" in df.columns and "usdjpy_close" in df.columns:
        gbp_ret_6 = df["gbpusd_close"].pct_change(6).fillna(0)
        jpy_ret_6 = df["usdjpy_close"].pct_change(6).fillna(0)
        m3_long_df["synthetic_tailwind"] = (gbp_ret_6 + jpy_ret_6) * 1
        m3_long_df["gbp_tailwind"] = gbp_ret_6 * 1
        m3_long_df["jpy_tailwind"] = jpy_ret_6 * 1
        m3_long_df["dual_cross_aligned"] = ((gbp_ret_6 > 0) & (jpy_ret_6 > 0)).astype(int)
    else:
        for c in ["synthetic_tailwind", "gbp_tailwind", "jpy_tailwind", "dual_cross_aligned"]:
            m3_long_df[c] = 0

    m3_long_df["yield_tailwind"] = df.get("us10y_diff_1d", 0.0) * 1
    m3_long_df["sentiment_tailwind"] = df.get("risk_sentiment", 0.0) * 1
    m3_long_df["vix_shock_magnitude"] = np.abs(df.get("vix_diff_1d", 0.0))

    roll_high_96 = df["high"].rolling(96).max()
    m3_long_df["room_to_barrier_atr"] = np.clip((roll_high_96 - df["close"]) * pip_mult / atr_series, 0.0, 10.0).fillna(5.0)
    m3_long_df["h1_trend_concordance"] = (df.get("h1_ema_trend", 0.0) == 1).astype(int)

    # Short features for M3
    m3_short_df = pd.DataFrame(index=df.index)
    m3_short_df["primary_prob"] = opt_m1_probs
    m3_short_df["conviction_strength"] = np.abs(opt_m1_probs - 0.50) * 2.0
    m3_short_df["trade_direction"] = -1
    m3_short_df["directional_stretch_ema20"] = ((close_series - ema20) * pip_mult / atr_series) * -1
    m3_short_df["directional_stretch_ema50"] = ((close_series - ema50) * pip_mult / atr_series) * -1
    m3_short_df["directional_stretch_ema200"] = ((close_series - ema200) * pip_mult / atr_series) * -1
    m3_short_df["prior_run_3_with_dir"] = ((close_series - close_series.shift(3)) * pip_mult / atr_series).fillna(0) * -1
    m3_short_df["prior_run_6_with_dir"] = ((close_series - close_series.shift(6)) * pip_mult / atr_series).fillna(0) * -1

    m3_short_df["supportive_wick_ratio"] = upper_w
    m3_short_df["opposing_wick_ratio"] = lower_w
    m3_short_df["bar_range_vs_atr"] = (rng * pip_mult) / atr_series

    if "gbpusd_close" in df.columns and "usdjpy_close" in df.columns:
        m3_short_df["synthetic_tailwind"] = (gbp_ret_6 + jpy_ret_6) * -1
        m3_short_df["gbp_tailwind"] = gbp_ret_6 * -1
        m3_short_df["jpy_tailwind"] = jpy_ret_6 * -1
        m3_short_df["dual_cross_aligned"] = ((gbp_ret_6 < 0) & (jpy_ret_6 < 0)).astype(int)
    else:
        for c in ["synthetic_tailwind", "gbp_tailwind", "jpy_tailwind", "dual_cross_aligned"]:
            m3_short_df[c] = 0

    m3_short_df["yield_tailwind"] = df.get("us10y_diff_1d", 0.0) * -1
    m3_short_df["sentiment_tailwind"] = df.get("risk_sentiment", 0.0) * -1
    m3_short_df["vix_shock_magnitude"] = np.abs(df.get("vix_diff_1d", 0.0))

    roll_low_96 = df["low"].rolling(96).min()
    m3_short_df["room_to_barrier_atr"] = np.clip((df["close"] - roll_low_96) * pip_mult / atr_series, 0.0, 10.0).fillna(5.0)
    m3_short_df["h1_trend_concordance"] = (df.get("h1_ema_trend", 0.0) == -1).astype(int)

    # Predict M3 probabilities
    opt_m3_probs_long = m3_opt_model.predict_proba(m3_long_df[m3_opt_cols])[:, 1]
    opt_m3_probs_short = m3_opt_model.predict_proba(m3_short_df[m3_opt_cols])[:, 1]

    # --- SIMULATION 1: BASELINE PRODUCTION SYSTEM ---
    print("\n▶ Running 4-Year Simulation: Current Production DB Models...")
    trades_base, _, metrics_base = run_forex_simulation(
        df=df, symbol=symbol, target_mode=params.get("target_mode", "Dynamic ATR Multipliers"),
        sl_atr_mult=float(params.get("sl_atr_mult", 2.0)), sl_buffer_pips=float(params.get("sl_buffer_pips", 0.0)),
        tp_atr_mult=float(params.get("tp_atr_mult", 2.1)), max_hold_bars=int(params.get("max_hold_bars", 10)),
        session_allowed=sess_allowed, lot_size=float(params.get("lot_size", 0.2)), capital=10000.0,
        long_thresh=float(params.get("long_thresh", 0.65)), short_thresh=float(params.get("short_thresh", 0.35)),
        use_model3_gate=bool(params.get("use_model3", True)), model3_threshold=float(params.get("model3_threshold", 0.70)),
        long_slope_mode=params.get("long_slope_filter", "Off"), short_slope_mode=params.get("short_slope_filter", "Off"),
        enable_rolling_alpha_exit=bool(params.get("enable_rolling_alpha_exit", True)),
        enable_rolling_grace_10m=bool(params.get("enable_rolling_grace_10m", True)),
        enable_breakeven=False
    )

    # --- SIMULATION 2: OPTIMIZED M1 + M3 FEATURE SYSTEM ---
    print("▶ Running 4-Year Simulation: Newly Discovered Optimized M1 + M3 Models...")
    trades_opt, _, metrics_opt = run_forex_simulation(
        df=df, symbol=symbol, target_mode=params.get("target_mode", "Dynamic ATR Multipliers"),
        sl_atr_mult=float(params.get("sl_atr_mult", 2.0)), sl_buffer_pips=float(params.get("sl_buffer_pips", 0.0)),
        tp_atr_mult=float(params.get("tp_atr_mult", 2.1)), max_hold_bars=int(params.get("max_hold_bars", 10)),
        session_allowed=sess_allowed, lot_size=float(params.get("lot_size", 0.2)), capital=10000.0,
        long_thresh=0.62, short_thresh=0.38,
        use_model3_gate=True, model3_threshold=0.52,
        ml_probs_custom=opt_m1_probs,
        m3_probs_long=opt_m3_probs_long,
        m3_probs_short=opt_m3_probs_short,
        long_slope_mode=params.get("long_slope_filter", "Off"), short_slope_mode=params.get("short_slope_filter", "Off"),
        enable_rolling_alpha_exit=True,
        enable_rolling_grace_10m=True,
        enable_breakeven=False
    )

    # Output head-to-head table
    print("\n" + "="*95)
    print("🏆 4-YEAR INSTITUTIONAL AUDIT: BASELINE DB VS. OPTIMIZED M1+M3 SYSTEM")
    print("="*95)
    print(f"{'Performance Metric':<28} | {'🏛️ Baseline DB Models':<28} | {'⚡ Optimized M1 + M3 Models':<28}")
    print("-" * 95)
    print(f"{'Total Evaluated Bars':<28} | {len(df):<28,} | {len(df):<28,}")
    print(f"{'Total Trades':<28} | {len(trades_base):<28} | {len(trades_opt):<28}")
    print(f"{'Win Rate (%)':<28} | {metrics_base.get('win_rate_pct', 0):>6.2f}%{' ':21} | {metrics_opt.get('win_rate_pct', 0):>6.2f}%{' ':21}")
    print(f"{'Profit Factor (PF)':<28} | {metrics_base.get('profit_factor', 0):>6.2f}{' ':22} | {metrics_opt.get('profit_factor', 0):>6.2f}{' ':22}")
    print(f"{'Cumulative Net Pips':<28} | {metrics_base.get('total_pips', 0):>9.1f}p{' ':18} | {metrics_opt.get('total_pips', 0):>9.1f}p{' ':18}")
    print(f"{'Max Drawdown (%)':<28} | {metrics_base.get('max_dd_pct', 0):>6.2f}%{' ':21} | {metrics_opt.get('max_dd_pct', 0):>6.2f}%{' ':21}")
    print("="*95 + "\n")

    # Annual breakdown for Optimized
    df_opt_trades = pd.DataFrame(trades_opt)
    if not df_opt_trades.empty:
        df_opt_trades["year"] = pd.to_datetime(df_opt_trades["entry_time"]).dt.year
        print("📅 Year-by-Year Performance of Optimized System:")
        for y, grp in df_opt_trades.groupby("year"):
            w = (grp["pips"] > 0).mean() * 100.0
            pos = grp[grp["pips"] > 0]["pips"].sum()
            neg = abs(grp[grp["pips"] < 0]["pips"].sum())
            pf = pos / neg if neg > 0 else 999.0
            print(f"  Year {y}: Trades={len(grp):<4} | Win Rate={w:>5.1f}% | PF={pf:>5.2f} | Pips={grp['pips'].sum():>8.1f}p")

    # Save comparative summary CSV
    df_cmp = pd.DataFrame([
        {
            "System": "Baseline DB Models",
            "Trades": len(trades_base),
            "Win_Rate_Pct": metrics_base.get("win_rate_pct", 0),
            "Profit_Factor": metrics_base.get("profit_factor", 0),
            "Total_Pips": metrics_base.get("total_pips", 0),
            "Max_DD_Pct": metrics_base.get("max_dd_pct", 0)
        },
        {
            "System": "Optimized M1 + M3 Models",
            "Trades": len(trades_opt),
            "Win_Rate_Pct": metrics_opt.get("win_rate_pct", 0),
            "Profit_Factor": metrics_opt.get("profit_factor", 0),
            "Total_Pips": metrics_opt.get("total_pips", 0),
            "Max_DD_Pct": metrics_opt.get("max_dd_pct", 0)
        }
    ])
    df_cmp.to_csv(RESEARCH_DIR / "m1_m3_end_to_end_backtest.csv", index=False)
    print(f"\n💾 Saved comparative audit to: {RESEARCH_DIR / 'm1_m3_end_to_end_backtest.csv'}")


if __name__ == "__main__":
    run_comparative_backtest("GBPJPY")
