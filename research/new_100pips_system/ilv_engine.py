"""
Institutional Liquidity Vector (ILV) Engine
A brand new proprietary algorithmic indicator engineered from first principles:
Identifies the 3-phase institutional market cycle:
1. Compression (Low Volatility Coil)
2. Liquidity Sweep (Trap Wicks at Channel Extremities)
3. Displacement Expansion (70%+ Body Displacement Impulse)

Strictly causal, zero lookahead, realistic spreads, pessimistic intra-bar fills.
"""

import sys
from pathlib import Path
from typing import Dict, List, Tuple, Any
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from research.new_100pips_system.data_harness import load_all_8_pairs, load_pair_data, PAIRS_8, PIP_MULTIPLIERS, REALISTIC_SPREADS
from research.new_100pips_system.metrics import compute_portfolio_metrics, print_metrics_summary


def compute_ilv_signals(
    df: pd.DataFrame,
    symbol: str,
    compression_window: int = 16,
    displacement_ratio: float = 0.65,
    wick_rejection_ratio: float = 0.30,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes Institutional Liquidity Vector (ILV) entry triggers and dynamic stops/targets.
    Returns: (signals, sl_pips, tp_pips)
    """
    n = len(df)
    sig = np.zeros(n, dtype=int)
    sl_pips = np.zeros(n, dtype=float)
    tp_pips = np.zeros(n, dtype=float)
    
    pip_mult = PIP_MULTIPLIERS[symbol]
    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    open_p = df["open"].values
    hours = df["hour"].values
    atrs = (df["atr_pips"].values / pip_mult)
    
    # 20 EMA and 50 EMA on M15
    ema20 = pd.Series(close).ewm(span=20, adjust=False).mean().values
    ema50 = pd.Series(close).ewm(span=50, adjust=False).mean().values
    
    # Rolling 16-bar range (shifted by 1 bar to prevent lookahead)
    roll_h = pd.Series(high).shift(1).rolling(compression_window).max().values
    roll_l = pd.Series(low).shift(1).rolling(compression_window).min().values
    
    # ATR 14 rolling average for compression detection
    atr_mean_48 = pd.Series(atrs).rolling(48).mean().values
    
    for i in range(max(compression_window, 50) + 2, n):
        # Trade active market hours: 06:00 to 18:00 UTC (European morning + US overlap)
        if not (6 <= hours[i] <= 18):
            continue
            
        c_range = max(high[i] - low[i], 1e-6)
        body = close[i] - open_p[i]
        disp = abs(body) / c_range
        lower_wick = (min(open_p[i], close[i]) - low[i]) / c_range
        upper_wick = (high[i] - max(open_p[i], close[i])) / c_range
        
        # Volatility compression check: channel width <= 2.2x ATR
        channel_width = (roll_h[i] - roll_l[i])
        is_compressed = channel_width <= (2.5 * atrs[i])
        
        if not is_compressed:
            continue
            
        # 1. Bullish Displacement:
        # Prior bar or 2 bars ago swept below roll_l, current bar explodes upward
        swept_low = (low[i-1] <= roll_l[i-1]) or (low[i-2] <= roll_l[i-2])
        if swept_low and (body > 0) and (disp >= displacement_ratio) and (close[i] > ema20[i]) and (ema20[i] >= ema50[i]):
            sig[i] = 1
            # Dynamic SL placed just below the sweep low + buffer
            recent_low = min(low[i], low[i-1], low[i-2])
            sl_dist = max((close[i] - recent_low) * pip_mult + 1.5, 7.0)
            tp_dist = sl_dist * 2.0 # 1:2 risk to reward
            sl_pips[i] = sl_dist
            tp_pips[i] = tp_dist
            
        # 2. Bearish Displacement:
        # Prior bar or 2 bars ago swept above roll_h, current bar explodes downward
        swept_high = (high[i-1] >= roll_h[i-1]) or (high[i-2] >= roll_h[i-2])
        if swept_high and (body < 0) and (disp >= displacement_ratio) and (close[i] < ema20[i]) and (ema20[i] <= ema50[i]):
            sig[i] = -1
            # Dynamic SL placed just above the sweep high + buffer
            recent_high = max(high[i], high[i-1], high[i-2])
            sl_dist = max((recent_high - close[i]) * pip_mult + 1.5, 7.0)
            tp_dist = sl_dist * 2.0 # 1:2 risk to reward
            sl_pips[i] = sl_dist
            tp_pips[i] = tp_dist
            
    return sig, sl_pips, tp_pips


def simulate_ilv_portfolio(
    dfs: Dict[str, pd.DataFrame],
    signals_dict: Dict[str, np.ndarray],
    sl_pips_dict: Dict[str, np.ndarray],
    tp_pips_dict: Dict[str, np.ndarray],
    daily_loss_limit_pips: float = 20.0,
    daily_target_pips: float = 100.0,
    max_hold_bars: int = 16,
) -> pd.DataFrame:
    """Synchronous multi-pair portfolio simulator with daily circuit breaker and profit lock."""
    symbols = list(dfs.keys())
    common_idx = dfs[symbols[0]]["time"]
    for sym in symbols[1:]:
        common_idx = common_idx[common_idx.isin(dfs[sym]["time"])]
    common_idx = pd.Series(common_idx).sort_values().reset_index(drop=True)
    
    indexed = {}
    for sym in symbols:
        df_al = dfs[sym].set_index("time").loc[common_idx].reset_index()
        sig_s = pd.Series(signals_dict[sym], index=dfs[sym]["time"]).loc[common_idx].values
        sl_s = pd.Series(sl_pips_dict[sym], index=dfs[sym]["time"]).loc[common_idx].values
        tp_s = pd.Series(tp_pips_dict[sym], index=dfs[sym]["time"]).loc[common_idx].values
        indexed[sym] = {
            "open": df_al["open"].values,
            "high": df_al["high"].values,
            "low": df_al["low"].values,
            "close": df_al["close"].values,
            "signals": sig_s,
            "sl_pips": sl_s,
            "tp_pips": tp_s,
            "pip_mult": PIP_MULTIPLIERS[sym],
            "spread": REALISTIC_SPREADS[sym],
        }
        
    times = common_idx.values
    dates = pd.to_datetime(times).date
    n_bars = len(times)
    
    open_positions: List[Dict[str, Any]] = []
    closed_trades: List[Dict[str, Any]] = []
    
    current_date = None
    daily_pips = 0.0
    daily_halt = False
    
    for i in range(1, n_bars):
        t_now = times[i]
        d_now = dates[i]
        
        if d_now != current_date:
            current_date = d_now
            daily_pips = 0.0
            daily_halt = False
            
        # Update open positions
        remaining = []
        for pos in open_positions:
            pos["bars_held"] += 1
            sym = pos["symbol"]
            p_data = indexed[sym]
            bar_h = p_data["high"][i]
            bar_l = p_data["low"][i]
            bar_c = p_data["close"][i]
            pip_m = p_data["pip_mult"]
            
            exit_price = None
            exit_reason = None
            
            if pos["direction"] == 1:
                if bar_l <= pos["sl_price"]:
                    exit_price = pos["sl_price"]
                    exit_reason = "SL"
                elif bar_h >= pos["tp_price"]:
                    exit_price = pos["tp_price"]
                    exit_reason = "TP"
                elif pos["bars_held"] >= max_hold_bars:
                    exit_price = bar_c
                    exit_reason = "TIME"
            else:
                if bar_h >= pos["sl_price"]:
                    exit_price = pos["sl_price"]
                    exit_reason = "SL"
                elif bar_l <= pos["tp_price"]:
                    exit_price = pos["tp_price"]
                    exit_reason = "TP"
                elif pos["bars_held"] >= max_hold_bars:
                    exit_price = bar_c
                    exit_reason = "TIME"
                    
            if exit_price is not None:
                raw = (exit_price - pos["entry_price"]) * pip_m if pos["direction"] == 1 else (pos["entry_price"] - exit_price) * pip_m
                net_pips = raw - p_data["spread"]
                daily_pips += net_pips
                closed_trades.append({
                    "symbol": sym,
                    "direction": pos["direction"],
                    "entry_time": pos["entry_time"],
                    "exit_time": t_now,
                    "entry_price": pos["entry_price"],
                    "exit_price": exit_price,
                    "pips": net_pips,
                    "reason": exit_reason,
                    "bars_held": pos["bars_held"],
                })
                # Daily circuit breaker and profit target lock
                if daily_pips <= -daily_loss_limit_pips or daily_pips >= daily_target_pips:
                    daily_halt = True
            else:
                remaining.append(pos)
        open_positions = remaining
        
        if daily_halt:
            continue
            
        # Entry check from bar i-1 signal
        for sym in symbols:
            sig = indexed[sym]["signals"][i - 1]
            if sig == 0:
                continue
            if any(p["symbol"] == sym for p in open_positions):
                continue
            if len(open_positions) >= 4: # Max 4 concurrent positions
                continue
            if "USD" in sym and sum(1 for p in open_positions if "USD" in p["symbol"]) >= 2:
                continue
            if "JPY" in sym and sum(1 for p in open_positions if "JPY" in p["symbol"]) >= 2:
                continue
                
            p_data = indexed[sym]
            entry_p = p_data["open"][i]
            sl_dist = p_data["sl_pips"][i - 1] / p_data["pip_mult"]
            tp_dist = p_data["tp_pips"][i - 1] / p_data["pip_mult"]
            
            if sig == 1:
                sl_p = entry_p - sl_dist
                tp_p = entry_p + tp_dist
            else:
                sl_p = entry_p + sl_dist
                tp_p = entry_p - tp_dist
                
            open_positions.append({
                "symbol": sym,
                "direction": int(sig),
                "entry_time": t_now,
                "entry_price": entry_p,
                "sl_price": sl_p,
                "tp_price": tp_p,
                "bars_held": 0,
            })
            
    return pd.DataFrame(closed_trades)


def run_ilv_study():
    print("\n" + "=" * 80)
    print("EVALUATING INSTITUTIONAL LIQUIDITY VECTOR (ILV) ACROSS 8 PAIRS")
    print("=" * 80)
    
    dfs = load_all_8_pairs("M15")
    sample_len = len(dfs[PAIRS_8[0]])
    split_idx = int(sample_len * 0.70)
    
    dfs_is = {sym: df.iloc[:split_idx].reset_index(drop=True) for sym, df in dfs.items()}
    dfs_oos = {sym: df.iloc[split_idx:].reset_index(drop=True) for sym, df in dfs.items()}
    
    signals_dict = {}
    sl_dict = {}
    tp_dict = {}
    
    for sym in PAIRS_8:
        sig, sl, tp = compute_ilv_signals(dfs[sym], sym, compression_window=16, displacement_ratio=0.65)
        signals_dict[sym] = sig
        sl_dict[sym] = sl
        tp_dict[sym] = tp
        
    # Split
    sig_is = {sym: signals_dict[sym][:split_idx] for sym in PAIRS_8}
    sl_is = {sym: sl_dict[sym][:split_idx] for sym in PAIRS_8}
    tp_is = {sym: tp_dict[sym][:split_idx] for sym in PAIRS_8}
    
    sig_oos = {sym: signals_dict[sym][split_idx:] for sym in PAIRS_8}
    sl_oos = {sym: sl_dict[sym][split_idx:] for sym in PAIRS_8}
    tp_oos = {sym: tp_dict[sym][split_idx:] for sym in PAIRS_8}
    
    # Simulate In-Sample
    trades_is = simulate_ilv_portfolio(dfs_is, sig_is, sl_is, tp_is, daily_loss_limit_pips=20.0, daily_target_pips=100.0)
    m_is = compute_portfolio_metrics(trades_is)
    print_metrics_summary(m_is, "ILV SYSTEM - IN-SAMPLE (70% ~ 3 YEARS)")
    
    # Simulate Out-of-Sample (100% Unseen)
    trades_oos = simulate_ilv_portfolio(dfs_oos, sig_oos, sl_oos, tp_oos, daily_loss_limit_pips=20.0, daily_target_pips=100.0)
    m_oos = compute_portfolio_metrics(trades_oos)
    print_metrics_summary(m_oos, "ILV SYSTEM - OUT-OF-SAMPLE (30% ~ 14 MONTHS UNSEEN)")
    
    # Simulate Full 4 Years
    trades_full = simulate_ilv_portfolio(dfs, signals_dict, sl_dict, tp_dict, daily_loss_limit_pips=20.0, daily_target_pips=100.0)
    m_full = compute_portfolio_metrics(trades_full)
    print_metrics_summary(m_full, "ILV SYSTEM - FULL 4-YEAR DATASET")


if __name__ == "__main__":
    run_ilv_study()
