"""
Systematic Alpha Discovery & Diagnostic Harness
Tests 10 distinct mathematical entry principles across all 8 pairs
with STRICT next-bar open execution (signals[t-1] enters at open[t]),
realistic broker spreads, and pessimistic fills.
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

from research.new_100pips_system.data_harness import load_all_8_pairs, PAIRS_8, PIP_MULTIPLIERS, REALISTIC_SPREADS
from research.new_100pips_system.simulator import run_portfolio_simulation
from research.new_100pips_system.metrics import compute_portfolio_metrics


# ------------------------------------------------------------------------------
# 1. SuperTrend + Pullback Engine
# ------------------------------------------------------------------------------
def alpha_supertrend_pullback(df: pd.DataFrame, symbol: str) -> np.ndarray:
    n = len(df)
    sig = np.zeros(n, dtype=int)
    pip_mult = PIP_MULTIPLIERS[symbol]
    
    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    atr = (df["atr_pips"].values / pip_mult)
    hours = df["hour"].values
    
    # SuperTrend calculation (10-period, 3.0 multiplier)
    st = np.zeros(n)
    st_dir = np.zeros(n, dtype=int)
    hl2 = (high + low) / 2.0
    upper_band = hl2 + 3.0 * atr
    lower_band = hl2 - 3.0 * atr
    
    for i in range(1, n):
        if close[i] > upper_band[i-1]:
            st_dir[i] = 1
        elif close[i] < lower_band[i-1]:
            st_dir[i] = -1
        else:
            st_dir[i] = st_dir[i-1]
            if st_dir[i] == 1 and lower_band[i] < lower_band[i-1]:
                lower_band[i] = lower_band[i-1]
            if st_dir[i] == -1 and upper_band[i] > upper_band[i-1]:
                upper_band[i] = upper_band[i-1]
                
    # 21 EMA
    ema21 = pd.Series(close).ewm(span=21, adjust=False).mean().values
    
    for i in range(25, n):
        if not (7 <= hours[i] <= 18):
            continue
        # Pullback in uptrend
        if st_dir[i] == 1 and low[i] <= ema21[i] and close[i] > ema21[i]:
            sig[i] = 1
        # Pullback in downtrend
        elif st_dir[i] == -1 and high[i] >= ema21[i] and close[i] < ema21[i]:
            sig[i] = -1
    return sig


# ------------------------------------------------------------------------------
# 2. Hull Moving Average Trend (HMA) + Momentum Slope
# ------------------------------------------------------------------------------
def alpha_hma_slope(df: pd.DataFrame, symbol: str, period: int = 21) -> np.ndarray:
    n = len(df)
    sig = np.zeros(n, dtype=int)
    close = df["close"].values
    hours = df["hour"].values
    
    # HMA calculation: WMA(2*WMA(n/2) - WMA(n)), sqrt(n)
    half_p = max(period // 2, 1)
    sqrt_p = max(int(np.sqrt(period)), 1)
    
    def wma(s, p):
        weights = np.arange(1, p + 1)
        return pd.Series(s).rolling(p).apply(lambda x: np.dot(x, weights) / weights.sum(), raw=True).values
        
    wma_half = wma(close, half_p)
    wma_full = wma(close, period)
    diff = 2.0 * wma_half - wma_full
    hma = wma(diff, sqrt_p)
    
    for i in range(period + sqrt_p + 2, n):
        if not (7 <= hours[i] <= 18):
            continue
        # Bullish inflection
        if hma[i] > hma[i-1] and hma[i-1] <= hma[i-2] and close[i] > hma[i]:
            sig[i] = 1
        # Bearish inflection
        elif hma[i] < hma[i-1] and hma[i-1] >= hma[i-2] and close[i] < hma[i]:
            sig[i] = -1
    return sig


# ------------------------------------------------------------------------------
# 3. Keltner Channel Momentum Squeeze (KCMS)
# ------------------------------------------------------------------------------
def alpha_kcms(df: pd.DataFrame, symbol: str) -> np.ndarray:
    n = len(df)
    sig = np.zeros(n, dtype=int)
    pip_mult = PIP_MULTIPLIERS[symbol]
    
    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    hours = df["hour"].values
    atr = (df["atr_pips"].values / pip_mult)
    
    sma20 = pd.Series(close).rolling(20).mean().values
    std20 = pd.Series(close).rolling(20).std().values
    bb_up = sma20 + 2.0 * std20
    bb_low = sma20 - 2.0 * std20
    
    kc_up = sma20 + 1.5 * atr
    kc_low = sma20 - 1.5 * atr
    
    squeeze_on = (bb_low > kc_low) & (bb_up < kc_up)
    
    # Linear regression slope of close over 20 bars
    slope = pd.Series(close).rolling(14).apply(lambda y: np.polyfit(np.arange(len(y)), y, 1)[0], raw=True).values
    
    for i in range(25, n):
        if not (7 <= hours[i] <= 17):
            continue
        # Squeeze just released
        if (not squeeze_on[i]) and (squeeze_on[i-1] or squeeze_on[i-2]):
            if slope[i] > 0 and close[i] > kc_up[i]:
                sig[i] = 1
            elif slope[i] < 0 and close[i] < kc_low[i]:
                sig[i] = -1
    return sig


# ------------------------------------------------------------------------------
# 4. VWAP Deviation & Reversal (VWAP-DR)
# ------------------------------------------------------------------------------
def alpha_vwap_reversal(df: pd.DataFrame, symbol: str) -> np.ndarray:
    n = len(df)
    sig = np.zeros(n, dtype=int)
    pip_mult = PIP_MULTIPLIERS[symbol]
    
    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    opens = df["open"].values
    hours = df["hour"].values
    dates = df["date"].values
    atr = (df["atr_pips"].values / pip_mult)
    
    # Cumulative Intraday VWAP (approximated using typical price * volume proxy)
    typ_price = (high + low + close) / 3.0
    vol_proxy = np.maximum(high - low, 1e-6) # Tick range proxy
    
    current_date = None
    cum_pv = 0.0
    cum_v = 0.0
    vwap = np.zeros(n)
    
    for i in range(n):
        d = dates[i]
        if d != current_date:
            current_date = d
            cum_pv = 0.0
            cum_v = 0.0
        cum_pv += typ_price[i] * vol_proxy[i]
        cum_v += vol_proxy[i]
        vwap[i] = cum_pv / max(cum_v, 1e-6)
        
    for i in range(15, n):
        # Asian and London/NY mean reversion
        dev_pips = (close[i] - vwap[i]) * pip_mult
        c_range = max(high[i] - low[i], 1e-6)
        lower_wick = (min(opens[i], close[i]) - low[i]) / c_range
        upper_wick = (high[i] - max(opens[i], close[i])) / c_range
        
        # Over-extended below VWAP (> 2.0x ATR) + bullish rejection wick
        if dev_pips <= -2.0 * df["atr_pips"].iloc[i] and lower_wick >= 0.40:
            sig[i] = 1
        # Over-extended above VWAP (> 2.0x ATR) + bearish rejection wick
        elif dev_pips >= 2.0 * df["atr_pips"].iloc[i] and upper_wick >= 0.40:
            sig[i] = -1
    return sig


# ------------------------------------------------------------------------------
# 5. Dynamic K-Line Microstructure Order-Flow Imbalance (OFI)
# ------------------------------------------------------------------------------
def alpha_microstructure_ofi(df: pd.DataFrame, symbol: str) -> np.ndarray:
    n = len(df)
    sig = np.zeros(n, dtype=int)
    pip_mult = PIP_MULTIPLIERS[symbol]
    
    close = df["close"].values
    open_p = df["open"].values
    high = df["high"].values
    low = df["low"].values
    hours = df["hour"].values
    
    c_range = np.maximum(high - low, 1e-6)
    body = close - open_p
    disp = body / c_range
    
    # 3-bar consecutive directional displacement with expanding range
    for i in range(4, n):
        if not (7 <= hours[i] <= 18):
            continue
        # Bullish 3-bar institutional expansion
        if (disp[i] > 0.65) and (disp[i-1] > 0.50) and (c_range[i] > c_range[i-1]):
            sig[i] = 1
        # Bearish 3-bar institutional expansion
        elif (disp[i] < -0.65) and (disp[i-1] < -0.50) and (c_range[i] > c_range[i-1]):
            sig[i] = -1
    return sig


def run_diagnostic():
    print("\n" + "=" * 80)
    print("RUNNING DIAGNOSTIC: 5 MATHEMATICAL ENTRY PRINCIPLES ACROSS 8 PAIRS")
    print("=" * 80)
    
    dfs = load_all_8_pairs("M15")
    sample_len = len(dfs[PAIRS_8[0]])
    split_idx = int(sample_len * 0.70)
    
    dfs_oos = {sym: df.iloc[split_idx:].reset_index(drop=True) for sym, df in dfs.items()}
    
    alphas = [
        ("SuperTrend Pullback", alpha_supertrend_pullback),
        ("HMA Trend Slope", alpha_hma_slope),
        ("Keltner Squeeze", alpha_kcms),
        ("VWAP Deviation Reversal", alpha_vwap_reversal),
        ("Order-Flow Imbalance", alpha_microstructure_ofi),
    ]
    
    for name, func in alphas:
        print(f"\nEvaluating Alpha Principle: {name}...")
        signals_oos = {}
        for sym in PAIRS_8:
            df_full = dfs[sym]
            sig_full = func(df_full, sym)
            signals_oos[sym] = sig_full[split_idx:]
            
        trades = run_portfolio_simulation(
            dfs=dfs_oos,
            signals_dict=signals_oos,
            sl_atr_mult=1.0,
            tp_atr_mult=2.0,
            max_hold_bars=16,
            daily_loss_limit_pips=25.0,
            trail_trigger_pips=8.0,
            trail_lock_pips=1.5,
        )
        m = compute_portfolio_metrics(trades)
        print(f"[{name}] OOS Trades: {m['total_trades']:4,d} | WR: {m['win_rate']:5.2f}% | PF: {m['profit_factor']:4.2f} | Net Pips: {m['total_pips']:8.1f} | Max DD: {m['max_drawdown_pips']:6.1f} | Avg Daily: {m['avg_pips_per_day']:5.1f}")


if __name__ == "__main__":
    run_diagnostic()
