"""
PIPELINE STEP 2: TRIPLE-BARRIER PATH-DEPENDENT LABELING ENGINE
=============================================================
Implements Marcos López de Prado's Triple-Barrier Method for Financial ML.
Eliminates the fatal flaw of fixed-horizon targets by tracking actual price path:
  1. Upper Barrier: Profit Target (+pt_mult * ATR)
  2. Lower Barrier: Stop Loss (-sl_mult * ATR)
  3. Vertical Barrier: Time Expiry (max_holding_bars)

For each bar:
  - Considers realistic broker spread and execution at bar t+1 open
  - Checks every subsequent bar's High and Low
  - Conservative worst-case assumption: If both SL and TP are touched in the same bar,
    SL is assumed to have hit first.
  - Labels: 1 (Hit TP first), 0 (Hit SL first or timed out with sub-target return)
"""

import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "modern_2024_2026"

def compute_atr(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int = 14) -> np.ndarray:
    """Computes standard 14-period Average True Range."""
    n = len(closes)
    tr = np.zeros(n)
    tr[0] = highs[0] - lows[0]
    for i in range(1, n):
        hl = highs[i] - lows[i]
        hc = abs(highs[i] - closes[i - 1])
        lc = abs(lows[i] - closes[i - 1])
        tr[i] = max(hl, hc, lc)
    
    atr = np.zeros(n)
    atr[:period] = np.mean(tr[:period])
    alpha = 1.0 / period
    for i in range(period, n):
        atr[i] = alpha * tr[i] + (1.0 - alpha) * atr[i - 1]
    return atr

def apply_triple_barrier_long(
    opens: np.ndarray, highs: np.ndarray, lows: np.ndarray, closes: np.ndarray,
    atrs: np.ndarray, spreads: np.ndarray,
    pt_mult: float = 2.0, sl_mult: float = 1.2, max_bars: int = 16,
    point_val: float = 0.00001, min_spread_val: float = 0.00006
):
    """
    Computes path-dependent Triple-Barrier outcome for LONG positions.
    Returns:
      labels (1 for TP hit first, 0 for SL hit or timeout)
      r_returns (Realized payoff in R-multiples: e.g. +1.67R, -1.0R)
      durations (Bars held until barrier touch)
      exit_types (1: TP, -1: SL, 0: TIME)
    """
    n = len(closes)
    labels = np.zeros(n, dtype=np.int32)
    r_returns = np.zeros(n, dtype=np.float32)
    durations = np.zeros(n, dtype=np.int32)
    exit_types = np.zeros(n, dtype=np.int32) # 1=TP, -1=SL, 0=Time

    # Loop through each bar
    for i in range(n - max_bars - 1):
        atr = atrs[i]
        if atr <= 0 or np.isnan(atr):
            continue

        # Entry at next bar's open price + true spread
        spread_val = max(spreads[i + 1] * point_val, min_spread_val)
        entry_p = opens[i + 1] + spread_val
        
        tp_dist = pt_mult * atr
        sl_dist = sl_mult * atr
        
        tp_price = entry_p + tp_dist
        sl_price = entry_p - sl_dist

        hit_tp = False
        hit_sl = False
        bar_count = 0

        # Scan path from bar i+1 to vertical barrier
        for b in range(i + 1, min(i + 1 + max_bars, n)):
            bar_count += 1
            cur_h = highs[b]
            cur_l = lows[b]

            # Check worst case: if both touched in the same bar, assume SL first
            if cur_l <= sl_price and cur_h >= tp_price:
                hit_sl = True
                break
            elif cur_l <= sl_price:
                hit_sl = True
                break
            elif cur_h >= tp_price:
                hit_tp = True
                break

        durations[i] = bar_count
        if hit_tp:
            labels[i] = 1
            r_returns[i] = pt_mult / sl_mult
            exit_types[i] = 1
        elif hit_sl:
            labels[i] = 0
            r_returns[i] = -1.0
            exit_types[i] = -1
        else:
            # Time barrier expired
            exit_types[i] = 0
            final_bar = min(i + 1 + max_bars, n - 1)
            raw_ret = closes[final_bar] - entry_p
            r_returns[i] = raw_ret / sl_dist
            labels[i] = 1 if r_returns[i] >= (pt_mult / sl_mult * 0.5) else 0

    return labels, r_returns, durations, exit_types

def apply_triple_barrier_short(
    opens: np.ndarray, highs: np.ndarray, lows: np.ndarray, closes: np.ndarray,
    atrs: np.ndarray, spreads: np.ndarray,
    pt_mult: float = 2.0, sl_mult: float = 1.2, max_bars: int = 16,
    point_val: float = 0.00001, min_spread_val: float = 0.00006
):
    """
    Computes path-dependent Triple-Barrier outcome for SHORT positions.
    """
    n = len(closes)
    labels = np.zeros(n, dtype=np.int32)
    r_returns = np.zeros(n, dtype=np.float32)
    durations = np.zeros(n, dtype=np.int32)
    exit_types = np.zeros(n, dtype=np.int32)

    for i in range(n - max_bars - 1):
        atr = atrs[i]
        if atr <= 0 or np.isnan(atr):
            continue

        spread_val = max(spreads[i + 1] * point_val, min_spread_val)
        entry_p = opens[i + 1] # Short entry is at Bid
        
        tp_dist = pt_mult * atr
        sl_dist = sl_mult * atr
        
        # Cover buys at Ask price (Bid + spread)
        tp_price = entry_p - tp_dist
        sl_price = entry_p + sl_dist

        hit_tp = False
        hit_sl = False
        bar_count = 0

        for b in range(i + 1, min(i + 1 + max_bars, n)):
            bar_count += 1
            # For short covering, Ask price = Bid + spread
            cur_ask_h = highs[b] + spread_val
            cur_ask_l = lows[b] + spread_val

            if cur_ask_h >= sl_price and cur_ask_l <= tp_price:
                hit_sl = True
                break
            elif cur_ask_h >= sl_price:
                hit_sl = True
                break
            elif cur_ask_l <= tp_price:
                hit_tp = True
                break

        durations[i] = bar_count
        if hit_tp:
            labels[i] = 1
            r_returns[i] = pt_mult / sl_mult
            exit_types[i] = 1
        elif hit_sl:
            labels[i] = 0
            r_returns[i] = -1.0
            exit_types[i] = -1
        else:
            exit_types[i] = 0
            final_bar = min(i + 1 + max_bars, n - 1)
            raw_ret = entry_p - (closes[final_bar] + spread_val)
            r_returns[i] = raw_ret / sl_dist
            labels[i] = 1 if r_returns[i] >= (pt_mult / sl_mult * 0.5) else 0

    return labels, r_returns, durations, exit_types

def process_and_label_dataset(symbol: str, pt_mult: float = 2.0, sl_mult: float = 1.2, max_bars: int = 16):
    file_path = DATA_DIR / f"{symbol}_M15_2024_2026.parquet"
    if not file_path.exists():
        print(f"❌ File not found: {file_path}")
        return None

    print(f"\n[{symbol}] Processing Triple-Barrier Labels (PT: {pt_mult:.1f}x | SL: {sl_mult:.1f}x | MaxBars: {max_bars})...")
    df = pd.read_parquet(file_path)
    
    if "XAU" in symbol:
        point_val = 0.01
        min_spread_val = 0.25 # 25 cents minimum spread for Gold
    elif "JPY" in symbol:
        point_val = 0.001
        min_spread_val = 0.008 # 0.8 pips minimum spread for USDJPY
    elif "GBP" in symbol:
        point_val = 0.00001
        min_spread_val = 0.00008 # 0.8 pips minimum spread for GBPUSD
    else:
        point_val = 0.00001
        min_spread_val = 0.00006 # 0.6 pips minimum spread for EURUSD

    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    spreads = df["spread"].values if "spread" in df.columns else np.full(len(df), 1.5)

    atrs = compute_atr(highs, lows, closes, period=14)
    df["atr14"] = atrs

    # 1. Long Labels
    l_labels, l_ret, l_dur, l_types = apply_triple_barrier_long(
        opens, highs, lows, closes, atrs, spreads,
        pt_mult=pt_mult, sl_mult=sl_mult, max_bars=max_bars,
        point_val=point_val, min_spread_val=min_spread_val
    )
    df["tb_long_label"] = l_labels
    df["tb_long_r"] = l_ret
    df["tb_long_dur"] = l_dur
    df["tb_long_exit"] = l_types

    # 2. Short Labels
    s_labels, s_ret, s_dur, s_types = apply_triple_barrier_short(
        opens, highs, lows, closes, atrs, spreads,
        pt_mult=pt_mult, sl_mult=sl_mult, max_bars=max_bars,
        point_val=point_val, min_spread_val=min_spread_val
    )
    df["tb_short_label"] = s_labels
    df["tb_short_r"] = s_ret
    df["tb_short_dur"] = s_dur
    df["tb_short_exit"] = s_types

    # Audit label distributions
    valid_mask = df.index < (len(df) - max_bars - 1)
    v_df = df[valid_mask]

    long_win_rate = (v_df["tb_long_label"] == 1).mean() * 100.0
    short_win_rate = (v_df["tb_short_label"] == 1).mean() * 100.0
    
    tp_hits_l = (v_df["tb_long_exit"] == 1).sum()
    sl_hits_l = (v_df["tb_long_exit"] == -1).sum()
    timeouts_l = (v_df["tb_long_exit"] == 0).sum()

    print(f"  Total Valid Candles Audited: {len(v_df):,}")
    print(f"  LONG  Barrier Stats: Win Rate: {long_win_rate:.2f}% | TP Hits: {tp_hits_l:,} | SL Hits: {sl_hits_l:,} | Timeouts: {timeouts_l:,}")
    print(f"  SHORT Barrier Stats: Win Rate: {short_win_rate:.2f}% | (Real Path-Dependent Base Expectancy)")

    # Save enriched parquet
    out_file = DATA_DIR / f"{symbol}_M15_2024_2026_labeled.parquet"
    df.to_parquet(out_file, index=False)
    print(f"✅ Saved Triple-Barrier Labeled Dataset to {out_file.name}")
    return out_file

def main():
    print("=" * 85)
    print("🚀 INSTITUTIONAL PIPELINE STEP 2: TRIPLE-BARRIER PATH-DEPENDENT LABELING")
    print("=" * 85)
    
    symbols = ["GBPUSD", "EURUSD", "USDJPY", "XAUUSD"]
    for sym in symbols:
        # Standard conservative institutional ratios: 2.0x ATR TP vs 1.2x ATR SL (1:1.67 R:R)
        process_and_label_dataset(sym, pt_mult=2.0, sl_mult=1.2, max_bars=16)

    print("\n" + "=" * 85)
    print("✅ TRIPLE-BARRIER PATH-DEPENDENT LABELING COMPLETE FOR ALL CORE ASSETS.")
    print("=" * 85)

if __name__ == "__main__":
    main()
