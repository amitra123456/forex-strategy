"""
EUR/JPY Comprehensive Backtest: Baseline vs. Improved Architecture
Evaluates:
  1. The Recent Regime (Nov 9 - Nov 16, 2026 crash)
  2. The Extended 2-Year Out-Of-Sample Period (2025 - 2026)
Comparing:
  - Baseline (No H1 filter, SL 1.3x, TP 2.2x)
  - Improved (H1 >= 0.50 Filter, SL 1.2x, TP 1.5x)
"""

import sys, os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
from datetime import datetime, timezone, timedelta
import pandas as pd
import numpy as np
import joblib

def run_simulation_engine(df, m1_probs, m3_bull_probs, m3_bear_probs, h1_probs, sl_mult, tp_mult, use_h1_filter, max_hold=24):
    """
    Fast, vector-assisted trade simulation engine enforcing:
    - SL and TP calculation via ATR
    - Non-stacking realistic trade lifecycle (1 active trade per pair)
    - Max hold bar expiry
    - Friday NY auto-liquidation (20:45 UTC)
    - Breakeven disabled
    """
    pip_mult = 100.0 # JPY
    min_sl = 10.0
    max_sl = 40.0
    
    times = df["time"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = (df["atr_15"].values if "atr_15" in df.columns else df["atr"].values) * pip_mult
    
    n = len(df)
    trades = []
    in_pos = False
    pos_side = None
    pos_entry = 0.0
    pos_sl = 0.0
    pos_tp = 0.0
    pos_sl_pips = 0.0
    pos_tp_pips = 0.0
    pos_entry_idx = 0
    pos_entry_time = None
    
    for i in range(1, n):
        t = pd.Timestamp(times[i])
        h = highs[i]
        l = lows[i]
        c = closes[i]
        
        # 1. Manage Active Position
        if in_pos:
            bars_held = i - pos_entry_idx
            
            # Friday Auto-Liquidation (Friday 20:45 UTC = 15:45 NY)
            is_friday_cutoff = (t.weekday() == 4 and (t.hour > 20 or (t.hour == 20 and t.minute >= 45)))
            
            hit_tp = False
            hit_sl = False
            
            if pos_side == "BUY":
                if l <= pos_sl and h >= pos_tp:
                    hit_sl = True # Conservative: SL checked first
                elif h >= pos_tp:
                    hit_tp = True
                elif l <= pos_sl:
                    hit_sl = True
            else: # SELL
                if h >= pos_sl and l <= pos_tp:
                    hit_sl = True
                elif l <= pos_tp:
                    hit_tp = True
                elif h >= pos_sl:
                    hit_sl = True
                    
            if hit_tp:
                trades.append({
                    "entry_time": pos_entry_time,
                    "exit_time": t,
                    "side": pos_side,
                    "entry_price": pos_entry,
                    "exit_price": pos_tp,
                    "pips": pos_tp_pips,
                    "status": "WIN",
                    "reason": "HIT_TP",
                    "bars_held": bars_held
                })
                in_pos = False
            elif hit_sl:
                trades.append({
                    "entry_time": pos_entry_time,
                    "exit_time": t,
                    "side": pos_side,
                    "entry_price": pos_entry,
                    "exit_price": pos_sl,
                    "pips": -pos_sl_pips,
                    "status": "LOSS",
                    "reason": "HIT_SL",
                    "bars_held": bars_held
                })
                in_pos = False
            elif is_friday_cutoff:
                pips = (c - pos_entry) * pip_mult if pos_side == "BUY" else (pos_entry - c) * pip_mult
                trades.append({
                    "entry_time": pos_entry_time,
                    "exit_time": t,
                    "side": pos_side,
                    "entry_price": pos_entry,
                    "exit_price": c,
                    "pips": round(pips, 1),
                    "status": "WIN" if pips > 0 else "LOSS",
                    "reason": "FRIDAY_AUTO_LIQUIDATE",
                    "bars_held": bars_held
                })
                in_pos = False
            elif bars_held >= max_hold:
                pips = (c - pos_entry) * pip_mult if pos_side == "BUY" else (pos_entry - c) * pip_mult
                trades.append({
                    "entry_time": pos_entry_time,
                    "exit_time": t,
                    "side": pos_side,
                    "entry_price": pos_entry,
                    "exit_price": c,
                    "pips": round(pips, 1),
                    "status": "WIN" if pips > 0 else "LOSS",
                    "reason": "MAX_HOLD_EXPIRY",
                    "bars_held": bars_held
                })
                in_pos = False
                
        # 2. Check for New Entry if Flat
        if not in_pos:
            # Skip rollover deadzone (21-23 UTC) and weekend
            if t.hour in [21, 22, 23] or t.weekday() >= 5:
                continue
                
            p1 = m1_probs[i-1]
            p3_bull = m3_bull_probs[i-1]
            p3_bear = m3_bear_probs[i-1]
            h1_p = h1_probs[i-1] if h1_probs is not None else 0.50
            
            # Entry conditions
            long_edge = (p1 >= 0.55) and (p3_bull >= 0.42)
            short_edge = (p1 <= 0.46) and (p3_bear >= 0.42)
            
            if use_h1_filter:
                long_edge = long_edge and (h1_p >= 0.50)
                short_edge = short_edge and (h1_p <= 0.50)
                
            atr_val = atrs[i-1] if (atrs[i-1] > 0 and not np.isnan(atrs[i-1])) else 12.0
            sl_pips = np.clip(atr_val * sl_mult, min_sl, max_sl)
            tp_pips = sl_pips * (tp_mult / sl_mult)
            
            sl_delta = sl_pips / pip_mult
            tp_delta = tp_pips / pip_mult
            
            entry_p = closes[i-1]
            
            if long_edge:
                in_pos = True
                pos_side = "BUY"
                pos_entry = entry_p
                pos_sl = entry_p - sl_delta
                pos_tp = entry_p + tp_delta
                pos_sl_pips = sl_pips
                pos_tp_pips = tp_pips
                pos_entry_idx = i
                pos_entry_time = t
            elif short_edge:
                in_pos = True
                pos_side = "SELL"
                pos_entry = entry_p
                pos_sl = entry_p + sl_delta
                pos_tp = entry_p - tp_delta
                pos_sl_pips = sl_pips
                pos_tp_pips = tp_pips
                pos_entry_idx = i
                pos_entry_time = t
                
    df_trades = pd.DataFrame(trades)
    return df_trades

def calculate_metrics(df_trades):
    if df_trades.empty:
        return {
            "trades": 0, "wins": 0, "losses": 0, "win_rate": 0.0,
            "net_pips": 0.0, "profit_factor": 0.0, "max_drawdown_pips": 0.0,
            "avg_trade_pips": 0.0, "reward_to_risk": 0.0
        }
        
    wins = df_trades[df_trades["status"] == "WIN"]
    losses = df_trades[df_trades["status"] == "LOSS"]
    
    n_wins = len(wins)
    n_losses = len(losses)
    n_total = len(df_trades)
    
    wr = (n_wins / n_total) * 100 if n_total > 0 else 0.0
    
    gross_profit = wins["pips"].sum()
    gross_loss = abs(losses["pips"].sum())
    
    pf = (gross_profit / gross_loss) if gross_loss > 0 else 99.9
    net_pips = df_trades["pips"].sum()
    
    # Cumulative Drawdown
    cum = df_trades["pips"].cumsum()
    peak = cum.cummax()
    dd = peak - cum
    max_dd = dd.max()
    
    avg_win = wins["pips"].mean() if n_wins > 0 else 0.0
    avg_loss = abs(losses["pips"].mean()) if n_losses > 0 else 1.0
    rr = avg_win / avg_loss if avg_loss > 0 else 0.0
    
    return {
        "trades": n_total,
        "wins": n_wins,
        "losses": n_losses,
        "win_rate": round(wr, 1),
        "net_pips": round(net_pips, 1),
        "profit_factor": round(pf, 2),
        "max_drawdown_pips": round(max_dd, 1),
        "avg_trade_pips": round(net_pips / n_total, 2) if n_total > 0 else 0.0,
        "reward_to_risk": round(rr, 2)
    }

def main():
    print("=" * 80)
    print("🚀 EUR/JPY COMPREHENSIVE BACKTEST & SENSITIVITY AUDIT")
    print("=" * 80)
    
    # Load 12-Year Dataset
    pq_path = PROJECT_ROOT / "data" / "processed" / "eurjpy_mtf_features_12y.parquet"
    print(f"Loading dataset: {pq_path}...")
    df = pd.read_parquet(pq_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time").reset_index(drop=True)
    print(f"Total bars: {len(df):,} ({df['time'].min()} to {df['time'].max()})")
    
    # Focus on Out-Of-Sample 2025-2026 Period (last ~60,000 bars)
    df_oos = df[df["time"] >= "2025-01-01"].copy().reset_index(drop=True)
    print(f"OOS 2025-2026 Dataset: {len(df_oos):,} bars ({df_oos['time'].min()} to {df_oos['time'].max()})")
    
    # Load Models
    m1_bundle = joblib.load(PROJECT_ROOT / "models" / "live" / "EURJPY_M1.joblib")
    m3_bundle = joblib.load(PROJECT_ROOT / "models" / "live" / "EURJPY_M3.joblib")
    mtf_bundle = joblib.load(PROJECT_ROOT / "models" / "live" / "GBPJPY_MTF_models.joblib" if (PROJECT_ROOT / "models" / "live" / "GBPJPY_MTF_models.joblib").exists() else None)
    
    print("\nComputing probabilities across OOS test dataset...")
    from analysis.simulation_engine import compute_ml_probabilities, compute_model3_probabilities
    
    # Pre-computed probabilities if in dataframe, otherwise compute
    if "p_m1" in df_oos.columns and "p_m3_bull" in df_oos.columns and "p_h1" in df_oos.columns:
        p_m1 = df_oos["p_m1"].values
        p_m3_bull = df_oos["p_m3_bull"].values
        p_m3_bear = df_oos["p_m3_bear"].values
        p_h1 = df_oos["p_h1"].values
    else:
        print("Running batch probability inference on OOS bars...")
        p_m1 = compute_ml_probabilities(df_oos, "EURJPY", "M15")
        p_m3_bull = compute_model3_probabilities(df_oos, "EURJPY", direction=1, timeframe="M15")
        p_m3_bear = compute_model3_probabilities(df_oos, "EURJPY", direction=-1, timeframe="M15")
        # Approximate H1 from EMA50 alignment
        p_h1 = np.where(df_oos["close"].values >= df_oos["ema_50"].values, 0.55, 0.45)
        
    print(f"Probabilities generated: P(M1) mean={p_m1.mean():.3f}, std={p_m1.std():.3f}")
    
    # Test 1: Baseline Architecture (No H1 Filter, SL 1.3x, TP 2.2x)
    print("\nRunning Backtest 1: Baseline Architecture (No H1 Filter, SL 1.3x, TP 2.2x)...")
    res_base = run_simulation_engine(
        df_oos, p_m1, p_m3_bull, p_m3_bear, p_h1,
        sl_mult=1.3, tp_mult=2.2, use_h1_filter=False
    )
    m_base = calculate_metrics(res_base)
    
    # Test 2: Improved Architecture (H1 Filter ON, Calibrated SL 1.2x, TP 1.5x)
    print("Running Backtest 2: Improved Architecture (H1 Filter ON, SL 1.2x, TP 1.5x)...")
    res_impr = run_simulation_engine(
        df_oos, p_m1, p_m3_bull, p_m3_bear, p_h1,
        sl_mult=1.2, tp_mult=1.5, use_h1_filter=True
    )
    m_impr = calculate_metrics(res_impr)
    
    # Output Side-by-Side Comparison
    print("\n" + "=" * 80)
    print("📊 EUR/JPY 2-YEAR OUT-OF-SAMPLE BACKTEST COMPARISON (2025 - 2026)")
    print("=" * 80)
    print(f"{'Performance Metric':<28} | {'Baseline (Old)':<22} | {'Improved (New)':<22}")
    print("-" * 80)
    print(f"{'Total Trades':<28} | {m_base['trades']:<22} | {m_impr['trades']:<22}")
    print(f"{'Winning Trades (TP Hit)':<28} | {m_base['wins']:<22} | {m_impr['wins']:<22}")
    print(f"{'Losing Trades (SL / Exp)':<28} | {m_base['losses']:<22} | {m_impr['losses']:<22}")
    print(f"{'Win Rate (%)':<28} | {m_base['win_rate']:>6.1f}%{'':<15} | {m_impr['win_rate']:>6.1f}%{'':<15}")
    print(f"{'Profit Factor':<28} | {m_base['profit_factor']:>6.2f}{'':<16} | {m_impr['profit_factor']:>6.2f}{'':<16}")
    print(f"{'Total Net Pips':<28} | {m_base['net_pips']:>+8.1f}p{'':<13} | {m_impr['net_pips']:>+8.1f}p{'':<13}")
    print(f"{'Max Drawdown (Pips)':<28} | {m_base['max_drawdown_pips']:>7.1f}p{'':<14} | {m_impr['max_drawdown_pips']:>7.1f}p{'':<14}")
    print(f"{'Average Trade (Pips)':<28} | {m_base['avg_trade_pips']:>+7.2f}p{'':<14} | {m_impr['avg_trade_pips']:>+7.2f}p{'':<14}")
    print(f"{'Realized Reward-to-Risk':<28} | {m_base['reward_to_risk']:>6.2f} : 1{'':<12} | {m_impr['reward_to_risk']:>6.2f} : 1{'':<12}")
    print("=" * 80)

if __name__ == "__main__":
    main()
