"""
Asymmetric Liquidity Sweep (Turtle Soup) & Walk-Forward ML Engine
Tests:
1. Pure ICT / Turtle Soup False Breakout Reversal (tight SL, large TP)
2. Machine Learning Triple-Barrier Setup Selector across all 8 pairs
"""

import sys
from pathlib import Path
from typing import Dict, List, Tuple, Any
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from research.new_100pips_system.data_harness import load_pair_data, PAIRS_8, PIP_MULTIPLIERS, REALISTIC_SPREADS
from research.new_100pips_system.metrics import compute_portfolio_metrics, print_metrics_summary


# ==============================================================================
# 1. Asymmetric Liquidity Sweep Engine (Turtle Soup)
# ==============================================================================
def generate_liquidity_sweep_signals(
    df: pd.DataFrame,
    symbol: str,
    lookback_bars: int = 24, # 6 hours on M15
    sweep_min_pips: float = 2.0,
    sweep_max_pips: float = 15.0,
    wick_ratio_min: float = 0.35,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Identifies false breakouts beyond the lookback high/low:
    - Price sweeps above 24-bar high by 2-15 pips, but closes back BELOW the level with a long upper wick. -> SELL
    - Price sweeps below 24-bar low by 2-15 pips, but closes back ABOVE the level with a long lower wick. -> BUY
    Returns (signals, sl_distances_in_pips)
    """
    n = len(df)
    sig = np.zeros(n, dtype=int)
    sl_pips = np.zeros(n, dtype=float)
    pip_mult = PIP_MULTIPLIERS[symbol]
    
    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    open_p = df["open"].values
    hours = df["hour"].values
    
    # 24-bar rolling high/low (shifted by 1 bar to avoid lookahead)
    roll_high = pd.Series(high).shift(1).rolling(lookback_bars).max().values
    roll_low = pd.Series(low).shift(1).rolling(lookback_bars).min().values
    
    for i in range(lookback_bars + 2, n):
        # Active European and US sessions: 07:00 to 19:00 UTC
        if not (7 <= hours[i] <= 19):
            continue
            
        c_range = max(high[i] - low[i], 1e-6)
        
        # Bull trap / Bearish Sweep of High
        sweep_h_pips = (high[i] - roll_high[i]) * pip_mult
        if sweep_min_pips <= sweep_h_pips <= sweep_max_pips and close[i] < roll_high[i]:
            upper_wick = (high[i] - max(open_p[i], close[i])) / c_range
            if upper_wick >= wick_ratio_min and close[i] < open_p[i]:
                sig[i] = -1 # SHORT
                # Stop loss placed just 2 pips above the sweep peak!
                sl_pips[i] = sweep_h_pips + 2.5
                
        # Bear trap / Bullish Sweep of Low
        sweep_l_pips = (roll_low[i] - low[i]) * pip_mult
        if sweep_min_pips <= sweep_l_pips <= sweep_max_pips and close[i] > roll_low[i]:
            lower_wick = (min(open_p[i], close[i]) - low[i]) / c_range
            if lower_wick >= wick_ratio_min and close[i] > open_p[i]:
                sig[i] = 1 # BUY
                # Stop loss placed just 2 pips below the sweep trough!
                sl_pips[i] = sweep_l_pips + 2.5
                
    return sig, sl_pips


def simulate_asymmetric_sweep(
    df: pd.DataFrame,
    symbol: str,
    signals: np.ndarray,
    sl_pips_arr: np.ndarray,
    rr_ratio: float = 2.5, # 1:2.5 risk to reward
    max_hold_bars: int = 16,
) -> pd.DataFrame:
    n = len(df)
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    times = df["time"].values
    pip_mult = PIP_MULTIPLIERS[symbol]
    spread = REALISTIC_SPREADS[symbol]

    trades = []
    in_pos = False
    pos_dir = 0
    pos_entry = 0.0
    pos_sl = 0.0
    pos_tp = 0.0
    pos_bar = 0

    for i in range(1, n):
        if in_pos:
            bars_held = i - pos_bar
            bar_h = highs[i]
            bar_l = lows[i]
            bar_c = closes[i]

            exit_price = None
            exit_reason = None

            if pos_dir == 1:
                if bar_l <= pos_sl:
                    exit_price = pos_sl
                    exit_reason = "SL"
                elif bar_h >= pos_tp:
                    exit_price = pos_tp
                    exit_reason = "TP"
                elif bars_held >= max_hold_bars:
                    exit_price = bar_c
                    exit_reason = "TIME"
            else:
                if bar_h >= pos_sl:
                    exit_price = pos_sl
                    exit_reason = "SL"
                elif bar_l <= pos_tp:
                    exit_price = pos_tp
                    exit_reason = "TP"
                elif bars_held >= max_hold_bars:
                    exit_price = bar_c
                    exit_reason = "TIME"

            if exit_price is not None:
                if pos_dir == 1:
                    raw_pips = (exit_price - pos_entry) * pip_mult
                else:
                    raw_pips = (pos_entry - exit_price) * pip_mult
                net_pips = raw_pips - spread
                trades.append({
                    "symbol": symbol,
                    "direction": pos_dir,
                    "entry_time": times[pos_bar],
                    "exit_time": times[i],
                    "entry_price": pos_entry,
                    "exit_price": exit_price,
                    "pips": net_pips,
                    "reason": exit_reason,
                    "bars_held": bars_held,
                })
                in_pos = False
                continue

        # Check for entry from bar i-1 signal
        if not in_pos and signals[i - 1] != 0:
            pos_dir = int(signals[i - 1])
            pos_entry = opens[i]
            pos_bar = i
            in_pos = True

            # Tight dynamic SL based on the sweep peak
            sl_dist_pips = max(sl_pips_arr[i - 1], 6.0) # minimum 6 pips SL
            tp_dist_pips = sl_dist_pips * rr_ratio
            
            sl_dist = sl_dist_pips / pip_mult
            tp_dist = tp_dist_pips / pip_mult

            if pos_dir == 1:
                pos_sl = pos_entry - sl_dist
                pos_tp = pos_entry + tp_dist
            else:
                pos_sl = pos_entry + sl_dist
                pos_tp = pos_entry - tp_dist

    return pd.DataFrame(trades)


def run_sweep_study():
    print("\n" + "=" * 80)
    print("TESTING ASYMMETRIC LIQUIDITY SWEEP (TURTLE SOUP) ACROSS 8 PAIRS")
    print("=" * 80)

    for rr in [1.5, 2.0, 2.5, 3.0]:
        all_trades = []
        pair_data = {}
        for sym in PAIRS_8:
            df = load_pair_data(sym, "M15")
            sig, sl_pips = generate_liquidity_sweep_signals(df, sym)
            t = simulate_asymmetric_sweep(df, sym, sig, sl_pips, rr_ratio=rr, max_hold_bars=16)
            if not t.empty:
                all_trades.append(t)
                pair_data[sym] = compute_portfolio_metrics(t)

        if all_trades:
            comb = pd.concat(all_trades, ignore_index=True)
            m = compute_portfolio_metrics(comb)
            print(f"Risk-Reward 1:{rr:.1f} -> Trades: {m['total_trades']:5,d} | WR: {m['win_rate']:5.2f}% | PF: {m['profit_factor']:4.2f} | Pips: {m['total_pips']:8.1f} | Daily: {m['avg_pips_per_day']:5.1f} | Max DD: {m['max_drawdown_pips']:6.1f}")
            if rr == 2.5:
                print("\nBreakdown by Pair for 1:2.5 RR:")
                for sym, pm in pair_data.items():
                    print(f"  {sym:8s}: Trades: {pm['total_trades']:4,d} | WR: {pm['win_rate']:5.2f}% | PF: {pm['profit_factor']:4.2f} | Pips: {pm['total_pips']:7.1f} | DD: {pm['max_drawdown_pips']:5.1f}")


if __name__ == "__main__":
    run_sweep_study()
