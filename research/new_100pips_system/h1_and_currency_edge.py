"""
H1 Multi-Timeframe & Macro Currency Flow Edge Discovery
Investigates:
1. H1 Currency Strength Momentum Alignment across all 8 pairs
2. H1 Donchian Breakout with Macro Tailwinds
3. H1 High-Probability Session Directional Expansion
4. Liquidity Sweep Rejection (Turtle Soup)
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

from research.new_100pips_system.data_harness import load_pair_data, PAIRS_8, PIP_MULTIPLIERS, REALISTIC_SPREADS
from research.new_100pips_system.metrics import compute_portfolio_metrics, print_metrics_summary


def simulate_h1_pair(
    df: pd.DataFrame,
    symbol: str,
    signals: np.ndarray,
    sl_atr_mult: float = 1.0,
    tp_atr_mult: float = 2.0,
    max_hold_bars: int = 24, # 24 hours on H1
) -> pd.DataFrame:
    n = len(df)
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    times = df["time"].values
    atrs = df["atr_pips"].values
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

        # Enter strictly at next bar open
        if not in_pos and signals[i - 1] != 0:
            pos_dir = int(signals[i - 1])
            pos_entry = opens[i]
            pos_bar = i
            in_pos = True

            atr_val = atrs[i] / pip_mult
            sl_dist = max(atr_val * sl_atr_mult, 8.0 / pip_mult)
            tp_dist = atr_val * tp_atr_mult

            if pos_dir == 1:
                pos_sl = pos_entry - sl_dist
                pos_tp = pos_entry + tp_dist
            else:
                pos_sl = pos_entry + sl_dist
                pos_tp = pos_entry - tp_dist

    return pd.DataFrame(trades)


# ------------------------------------------------------------------------------
# H1 Alpha 1: Currency Strength Cross-Sectional Momentum
# ------------------------------------------------------------------------------
def run_h1_currency_momentum_study():
    print("\n" + "=" * 80)
    print("TESTING H1 CURRENCY STRENGTH CROSS-SECTIONAL MOMENTUM")
    print("=" * 80)

    dfs_h1 = {sym: load_pair_data(sym, "H1") for sym in PAIRS_8}
    
    # Common timestamps
    common_idx = dfs_h1[PAIRS_8[0]]["time"]
    for sym in PAIRS_8[1:]:
        common_idx = common_idx[common_idx.isin(dfs_h1[sym]["time"])]
    common_idx = pd.Series(common_idx).sort_values().reset_index(drop=True)
    
    # Align closes
    close_dict = {}
    for sym in PAIRS_8:
        df_al = dfs_h1[sym].set_index("time").loc[common_idx].reset_index()
        close_dict[sym] = df_al["close"].values
        
    n_bars = len(common_idx)
    
    # Calculate log returns over lookback
    for lookback in [8, 16, 24, 48]:
        signals_dict = {sym: np.zeros(n_bars, dtype=int) for sym in PAIRS_8}
        
        # Calculate currency returns:
        # Currencies: EUR, GBP, USD, JPY, AUD, CAD, NZD
        # Using 8 pairs: EURUSD, GBPUSD, USDJPY, AUDUSD, USDCAD, EURJPY, GBPJPY, AUDNZD
        ret_dict = {}
        for sym in PAIRS_8:
            ret_dict[sym] = pd.Series(close_dict[sym]).pct_change(lookback).fillna(0.0).values
            
        cur_strength = {}
        cur_strength["EUR"] = (ret_dict["EURUSD"] + ret_dict["EURJPY"]) / 2.0
        cur_strength["GBP"] = (ret_dict["GBPUSD"] + ret_dict["GBPJPY"]) / 2.0
        cur_strength["USD"] = (-ret_dict["EURUSD"] - ret_dict["GBPUSD"] + ret_dict["USDJPY"] - ret_dict["AUDUSD"] + ret_dict["USDCAD"]) / 5.0
        cur_strength["JPY"] = (-ret_dict["USDJPY"] - ret_dict["EURJPY"] - ret_dict["GBPJPY"]) / 3.0
        cur_strength["AUD"] = (ret_dict["AUDUSD"] + ret_dict["AUDNZD"]) / 2.0
        cur_strength["CAD"] = (-ret_dict["USDCAD"])
        cur_strength["NZD"] = (-ret_dict["AUDNZD"])
        
        # Mapping base & quote for each pair
        pair_map = {
            "EURUSD": ("EUR", "USD"),
            "GBPUSD": ("GBP", "USD"),
            "USDJPY": ("USD", "JPY"),
            "AUDUSD": ("AUD", "USD"),
            "USDCAD": ("USD", "CAD"),
            "EURJPY": ("EUR", "JPY"),
            "GBPJPY": ("GBP", "JPY"),
            "AUDNZD": ("AUD", "NZD"),
        }
        
        for i in range(lookback + 2, n_bars):
            # Rank currencies at bar i
            cur_ranks = sorted(cur_strength.keys(), key=lambda c: cur_strength[c][i], reverse=True)
            strongest_2 = cur_ranks[:2]
            weakest_2 = cur_ranks[-2:]
            
            for sym, (base, quote) in pair_map.items():
                # Strongest vs Weakest -> Long
                if (base in strongest_2) and (quote in weakest_2):
                    signals_dict[sym][i] = 1
                # Weakest vs Strongest -> Short
                elif (base in weakest_2) and (quote in strongest_2):
                    signals_dict[sym][i] = -1
                    
        # Simulate all pairs
        all_trades = []
        for sym in PAIRS_8:
            df_sym = dfs_h1[sym].set_index("time").loc[common_idx].reset_index()
            t = simulate_h1_pair(df_sym, sym, signals_dict[sym], sl_atr_mult=1.0, tp_atr_mult=2.2, max_hold_bars=24)
            if not t.empty:
                all_trades.append(t)
                
        if all_trades:
            comb = pd.concat(all_trades, ignore_index=True)
            m = compute_portfolio_metrics(comb)
            print(f"Lookback {lookback:2d}h -> Trades: {m['total_trades']:5,d} | WR: {m['win_rate']:5.2f}% | PF: {m['profit_factor']:4.2f} | Pips: {m['total_pips']:8.1f} | Daily: {m['avg_pips_per_day']:5.1f} | Max DD: {m['max_drawdown_pips']:6.1f}")


# ------------------------------------------------------------------------------
# H1 Alpha 2: Daily Session Momentum Imbalance
# ------------------------------------------------------------------------------
def run_session_imbalance_study():
    print("\n" + "=" * 80)
    print("TESTING H1 DAILY SESSION MOMENTUM IMBALANCE")
    print("=" * 80)

    dfs_h1 = {sym: load_pair_data(sym, "H1") for sym in PAIRS_8}
    
    for tp_mult in [1.5, 2.0, 2.5]:
        for sl_mult in [0.8, 1.0, 1.2]:
            all_trades = []
            for sym in PAIRS_8:
                df = dfs_h1[sym]
                n = len(df)
                sig = np.zeros(n, dtype=int)
                
                hours = df["hour"].values
                closes = df["close"].values
                opens = df["open"].values
                highs = df["high"].values
                lows = df["low"].values
                dates = df["date"].values
                
                # 20 EMA on H1
                ema20 = pd.Series(closes).ewm(span=20, adjust=False).mean().values
                
                for i in range(25, n):
                    # Enter at 08:00 UTC (after first hour of London open confirms direction)
                    if hours[i] == 8:
                        prev_range = max(highs[i-1] - lows[i-1], 1e-6)
                        disp = (closes[i-1] - opens[i-1]) / prev_range
                        if disp > 0.60 and closes[i-1] > ema20[i-1]:
                            sig[i] = 1 # BUY London continuation
                        elif disp < -0.60 and closes[i-1] < ema20[i-1]:
                            sig[i] = -1 # SELL London continuation
                            
                    # Enter at 14:00 UTC (after first hour of NY open confirms direction)
                    elif hours[i] == 14:
                        prev_range = max(highs[i-1] - lows[i-1], 1e-6)
                        disp = (closes[i-1] - opens[i-1]) / prev_range
                        if disp > 0.60 and closes[i-1] > ema20[i-1]:
                            sig[i] = 1 # BUY NY continuation
                        elif disp < -0.60 and closes[i-1] < ema20[i-1]:
                            sig[i] = -1 # SELL NY continuation
                            
                t = simulate_h1_pair(df, sym, sig, sl_atr_mult=sl_mult, tp_atr_mult=tp_mult, max_hold_bars=12)
                if not t.empty:
                    all_trades.append(t)
                    
            if all_trades:
                comb = pd.concat(all_trades, ignore_index=True)
                m = compute_portfolio_metrics(comb)
                print(f"SL {sl_mult:.1f}x, TP {tp_mult:.1f}x -> Trades: {m['total_trades']:5,d} | WR: {m['win_rate']:5.2f}% | PF: {m['profit_factor']:4.2f} | Pips: {m['total_pips']:8.1f} | Daily: {m['avg_pips_per_day']:5.1f} | Max DD: {m['max_drawdown_pips']:6.1f}")


if __name__ == "__main__":
    run_h1_currency_momentum_study()
    run_session_imbalance_study()
