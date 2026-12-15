"""
EUR/JPY Auction Market Strategy Simulation:
Integrating:
  - Daily & 24h Rolling VWAP
  - Delta Profile (Volume Delta & CVD)
  - TPO Profile (POC, VAH, VAL Reclaims)
Simulates performance on:
  1. The 2025-2026 Out-Of-Sample 2-Year Dataset (43,815 bars)
  2. The Recent Crash Period (Nov 9 - Nov 16, 2026)
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
from datetime import datetime, timezone, timedelta
from research.eurjpy_microstructure_vwap_tpo_lab import (
    add_vwap_features,
    add_delta_profile_features,
    add_tpo_market_profile_features
)
from scripts.backtest_eurjpy_improvements import run_simulation_engine, calculate_metrics

def main():
    print("=" * 80)
    print("🎯 EUR/JPY INSTITUTIONAL AUCTION MARKET STRATEGY (VWAP + TPO + DELTA)")
    print("=" * 80)
    
    pq_path = PROJECT_ROOT / "data" / "processed" / "eurjpy_mtf_features_12y.parquet"
    print(f"Loading dataset: {pq_path}...")
    df = pd.read_parquet(pq_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time").reset_index(drop=True)
    
    # Slice to 2024-2026 to preserve memory and provide rolling buffer for 2025-2026 OOS
    df = df[df["time"] >= "2024-01-01"].copy().reset_index(drop=True)
    print(f"Working window (2024-2026): {len(df):,} bars")
    
    # 1. Feature Engineering
    print("Engineering VWAP, Delta Profile & TPO Features...")
    df = add_vwap_features(df)
    df = add_delta_profile_features(df)
    df = add_tpo_market_profile_features(df)
    
    # Focus on OOS 2025-2026
    df_oos = df[df["time"] >= "2025-01-01"].copy().reset_index(drop=True)
    print(f"OOS 2025-2026 Dataset: {len(df_oos):,} bars")
    
    # Pre-calculated probabilities from base simulation
    from analysis.simulation_engine import compute_ml_probabilities, compute_model3_probabilities
    print("Computing M1 and M3 probabilities...")
    p_m1 = compute_ml_probabilities(df_oos, "EURJPY", "M15")
    p_m3_bull = compute_model3_probabilities(df_oos, "EURJPY", direction=1, timeframe="M15")
    p_m3_bear = compute_model3_probabilities(df_oos, "EURJPY", direction=-1, timeframe="M15")
    
    # Auction-Market Filter Flags:
    # 1. VWAP Alignment:
    #    - Bullish: Price > Daily VWAP (or z_score > -0.5) OR Val Reclaim
    #    - Bearish: Price < Daily VWAP (or z_score < +0.5) OR Vah Rejection
    above_vwap = (df_oos["close"] >= df_oos["daily_vwap"]) | (df_oos["vwap_zscore_24h"] > -0.5)
    below_vwap = (df_oos["close"] <= df_oos["daily_vwap"]) | (df_oos["vwap_zscore_24h"] < 0.5)
    
    # 2. Delta Alignment:
    #    - Bullish: 16-bar Delta is positive (> -0.05) or confirmed bullish absorption
    #    - Bearish: 16-bar Delta is negative (< 0.05) or confirmed bearish absorption
    delta_bull = (df_oos["norm_delta_16b"] >= -0.05) | (df_oos["bullish_absorption"] == 1.0)
    delta_bear = (df_oos["norm_delta_16b"] <= 0.05) | (df_oos["bearish_absorption"] == 1.0)
    
    # 3. TPO Value Area Guard:
    #    - No buying when price is deep below VAL (dist_prior_val_atr < -1.0) UNLESS it is reclaiming VAL!
    tpo_buy_ok = ~((df_oos["dist_prior_val_atr"] < -1.0) & (df_oos["val_reclaim_bull"] == 0))
    tpo_sell_ok = ~((df_oos["dist_prior_vah_atr"] > 1.0) & (df_oos["vah_rejection_bear"] == 0))
    
    # Combine Auction Filters
    auction_buy_ok = above_vwap & delta_bull & tpo_buy_ok
    auction_sell_ok = below_vwap & delta_bear & tpo_sell_ok
    
    print(f"\nAuction Filter Coverage:")
    print(f"  * Buy setups cleared by Auction Engine: {auction_buy_ok.sum():,} / {len(df_oos):,} bars ({auction_buy_ok.mean()*100:.1f}%)")
    print(f"  * Sell setups cleared by Auction Engine: {auction_sell_ok.sum():,} / {len(df_oos):,} bars ({auction_sell_ok.mean()*100:.1f}%)")
    
    # Create gated probabilities
    p1_filtered = p_m1.copy()
    p3_bull_filtered = p_m3_bull.copy()
    p3_bear_filtered = p_m3_bear.copy()
    
    # Zero out probabilities when auction rules veto
    p3_bull_filtered[~auction_buy_ok] = 0.0
    p3_bear_filtered[~auction_sell_ok] = 0.0
    
    # H1 proxy from EMA50
    p_h1 = np.where(df_oos["close"].values >= df_oos["ema_50"].values, 0.55, 0.45)
    
    # Run Simulation
    print("\nRunning Simulation with Full Institutional Auction Filter (VWAP + Delta + TPO)...")
    res_auction = run_simulation_engine(
        df_oos, p1_filtered, p3_bull_filtered, p3_bear_filtered, p_h1,
        sl_mult=1.2, tp_mult=1.5, use_h1_filter=True, max_hold=24
    )
    m_auction = calculate_metrics(res_auction)
    
    # Run Baseline for Comparison
    from scripts.backtest_eurjpy_improvements import run_simulation_engine as run_base
    res_base = run_base(df_oos, p_m1, p_m3_bull, p_m3_bear, p_h1, sl_mult=1.3, tp_mult=2.2, use_h1_filter=False)
    m_base = calculate_metrics(res_base)
    
    # Run H1 Filter Only
    res_h1 = run_base(df_oos, p_m1, p_m3_bull, p_m3_bear, p_h1, sl_mult=1.2, tp_mult=1.5, use_h1_filter=True)
    m_h1 = calculate_metrics(res_h1)
    
    print("\n" + "=" * 95)
    print("📊 EUR/JPY 2-YEAR OUT-OF-SAMPLE BENCHMARK COMPARISON (2025 - 2026)")
    print("=" * 95)
    print(f"{'Performance Metric':<26} | {'Baseline (Original)':<20} | {'H1 Filter Only':<20} | {'Auction (VWAP+TPO+Delta)':<22}")
    print("-" * 95)
    print(f"{'Total Trades':<26} | {m_base['trades']:<20} | {m_h1['trades']:<20} | {m_auction['trades']:<22}")
    print(f"{'Winning Trades (TP)':<26} | {m_base['wins']:<20} | {m_h1['wins']:<20} | {m_auction['wins']:<22}")
    print(f"{'Losing Trades (SL)':<26} | {m_base['losses']:<20} | {m_h1['losses']:<20} | {m_auction['losses']:<22}")
    print(f"{'Win Rate (%)':<26} | {m_base['win_rate']:>6.1f}%{'':<13} | {m_h1['win_rate']:>6.1f}%{'':<13} | {m_auction['win_rate']:>6.1f}%{'':<15}")
    print(f"{'Profit Factor':<26} | {m_base['profit_factor']:>6.2f}{'':<14} | {m_h1['profit_factor']:>6.2f}{'':<14} | {m_auction['profit_factor']:>6.2f}{'':<16}")
    print(f"{'Total Net Pips':<26} | {m_base['net_pips']:>+8.1f}p{'':<11} | {m_h1['net_pips']:>+8.1f}p{'':<11} | {m_auction['net_pips']:>+8.1f}p{'':<13}")
    print(f"{'Max Drawdown (Pips)':<26} | {m_base['max_drawdown_pips']:>7.1f}p{'':<12} | {m_h1['max_drawdown_pips']:>7.1f}p{'':<12} | {m_auction['max_drawdown_pips']:>7.1f}p{'':<14}")
    print(f"{'Average Trade (Pips)':<26} | {m_base['avg_trade_pips']:>+7.2f}p{'':<12} | {m_h1['avg_trade_pips']:>+7.2f}p{'':<12} | {m_auction['avg_trade_pips']:>+7.2f}p{'':<14}")
    print(f"{'Realized R:R Ratio':<26} | {m_base['reward_to_risk']:>6.2f} : 1{'':<10} | {m_h1['reward_to_risk']:>6.2f} : 1{'':<10} | {m_auction['reward_to_risk']:>6.2f} : 1{'':<12}")
    print("=" * 95)

if __name__ == "__main__":
    main()
