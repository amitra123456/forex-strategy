"""
Currency Relative Strength Matrix (CSI) Research & Backtest Engine
===================================================================
Evaluates the quantitative impact of adding a Multi-Currency Relative Strength
Matrix filter to G10 Forex trading strategies across 12 full years (2014-2026).

Compares:
1. Baseline Momentum & Breakout Strategy (No Cross-Currency Filter)
2. CSI Concordance Filter (Base Currency > Quote Currency across 7-pair basket)
3. Strong CSI Concordance Filter (Base Currency significantly outperforming Quote)

Splits:
- In-Sample (IS): 2014-01-01 to 2022-12-31 (9.0 Years)
- Out-of-Sample (OOS): 2023-01-01 to 2026-10-05 (3.75 Years)
"""

import sys
from pathlib import Path
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Spread assumptions in pips
SPREAD_PIPS = {
    "EURUSD": 1.0,
    "GBPUSD": 1.2,
    "USDJPY": 1.1,
    "USDCAD": 1.3,
    "AUDUSD": 1.2,
    "EURJPY": 1.4,
    "GBPJPY": 1.8
}

PIP_MULT = {
    "EURUSD": 10000.0,
    "GBPUSD": 10000.0,
    "USDJPY": 100.0,
    "USDCAD": 10000.0,
    "AUDUSD": 10000.0,
    "EURJPY": 100.0,
    "GBPJPY": 100.0
}

def load_all_pairs():
    pairs = ["EURUSD", "GBPUSD", "USDJPY", "USDCAD", "AUDUSD", "EURJPY", "GBPJPY"]
    pair_dfs = {}
    for p in pairs:
        path = PROJECT_ROOT / "data" / "historical_12y" / f"{p}_M15_12Y_2014_2026.parquet"
        df = pd.read_parquet(path)
        df["time"] = pd.to_datetime(df["time"], utc=True)
        df.set_index("time", inplace=True)
        pair_dfs[p] = df

    # Find common timestamps
    common_idx = pair_dfs["EURUSD"].index
    for p in pairs[1:]:
        common_idx = common_idx.intersection(pair_dfs[p].index)

    aligned = {}
    for p in pairs:
        aligned[p] = pair_dfs[p].loc[common_idx].copy()
    return aligned, common_idx

def compute_currency_strength_matrix(aligned_closes, lookback=16):
    """
    Computes individual currency relative strength scores across the 7-pair universe.
    Lookback 16 = 4 hours on M15.
    """
    r_eurusd = aligned_closes["EURUSD"].pct_change(lookback)
    r_gbpusd = aligned_closes["GBPUSD"].pct_change(lookback)
    r_usdjpy = aligned_closes["USDJPY"].pct_change(lookback)
    r_usdcad = aligned_closes["USDCAD"].pct_change(lookback)
    r_audusd = aligned_closes["AUDUSD"].pct_change(lookback)
    r_eurjpy = aligned_closes["EURJPY"].pct_change(lookback)
    r_gbpjpy = aligned_closes["GBPJPY"].pct_change(lookback)

    csi = pd.DataFrame(index=aligned_closes.index)
    
    # 7 Currency Scores
    csi["EUR"] = (r_eurusd + r_eurjpy) / 2.0
    csi["GBP"] = (r_gbpusd + r_gbpjpy) / 2.0
    csi["JPY"] = (-r_usdjpy - r_eurjpy - r_gbpjpy) / 3.0
    csi["AUD"] = r_audusd
    csi["CAD"] = -r_usdcad
    csi["USD"] = (-r_eurusd - r_gbpusd + r_usdjpy + r_usdcad - r_audusd) / 5.0

    # Cross-pair Relative Spreads (Base - Quote)
    csi["DIFF_EURUSD"] = csi["EUR"] - csi["USD"]
    csi["DIFF_GBPUSD"] = csi["GBP"] - csi["USD"]
    csi["DIFF_USDJPY"] = csi["USD"] - csi["JPY"]
    csi["DIFF_USDCAD"] = csi["USD"] - csi["CAD"]
    csi["DIFF_AUDUSD"] = csi["AUD"] - csi["USD"]
    csi["DIFF_EURJPY"] = csi["EUR"] - csi["JPY"]
    csi["DIFF_GBPJPY"] = csi["GBP"] - csi["JPY"]

    return csi

def simulate_strategy(pair_df, symbol, csi_diff, sl_mult=1.5, tp_mult=2.5, max_hold=16):
    """
    Simulates trades with bar-by-bar realism, spread, and ATR execution.
    Tests:
    1. Baseline (Raw Signal)
    2. CSI Positive Concordance (Base > Quote)
    3. Strong CSI Concordance (> 0.5 * rolling std)
    """
    c = pair_df["close"].values
    o = pair_df["open"].values
    h = pair_df["high"].values
    l = pair_df["low"].values
    n = len(c)
    
    pip_m = PIP_MULT[symbol]
    spread_val = SPREAD_PIPS[symbol] / pip_m
    
    # Precompute indicators
    close_s = pair_df["close"]
    ema20 = close_s.ewm(span=20).mean().values
    ema50 = close_s.ewm(span=50).mean().values
    ema200 = close_s.ewm(span=200).mean().values
    
    # 14-period ATR
    tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
    tr[0] = h[0] - l[0]
    atr = pd.Series(tr).rolling(14).mean().bfill().values
    
    # Baseline Trend & Momentum Signals
    # BUY: EMA20 > EMA50 > EMA200 AND close > EMA20 AND prior close <= EMA20 (Pullback Turn)
    # SELL: EMA20 < EMA50 < EMA200 AND close < EMA20 AND prior close >= EMA20 (Pullback Turn)
    long_raw = (ema20 > ema50) & (ema50 > ema200) & (c > ema20) & (np.roll(c, 1) <= np.roll(ema20, 1))
    short_raw = (ema20 < ema50) & (ema50 < ema200) & (c < ema20) & (np.roll(c, 1) >= np.roll(ema20, 1))
    
    csi_vals = csi_diff.values
    csi_std = csi_diff.rolling(96).std().fillna(0.001).values # 24h rolling std
    
    # Filter 1: Normal Concordance (Base > Quote for BUY, Base < Quote for SELL)
    long_csi = long_raw & (csi_vals > 0)
    short_csi = short_raw & (csi_vals < 0)
    
    # Filter 2: Strong Concordance (Base - Quote > 0.5 * std)
    long_csi_strong = long_raw & (csi_vals > 0.5 * csi_std)
    short_csi_strong = short_raw & (csi_vals < -0.5 * csi_std)

    modes = {
        "Baseline": (long_raw, short_raw),
        "CSI_Concordance": (long_csi, short_csi),
        "CSI_Strong": (long_csi_strong, short_csi_strong)
    }
    
    results = {}
    timestamps = pair_df.index
    
    for mode_name, (long_mask, short_mask) in modes.items():
        trade_list = []
        i = 200 # warmup
        while i < n - max_hold - 2:
            sig = 0
            if long_mask[i]:
                sig = 1
            elif short_mask[i]:
                sig = -1
                
            if sig == 0:
                i += 1
                continue
                
            # Entry at open of next bar
            entry_idx = i + 1
            entry_time = timestamps[entry_idx]
            cur_atr = atr[i]
            if cur_atr <= 0:
                cur_atr = 0.0010
                
            sl_dist = sl_mult * cur_atr
            tp_dist = tp_mult * cur_atr
            
            if sig == 1:
                entry_price = o[entry_idx] + spread_val
                sl_price = entry_price - sl_dist
                tp_price = entry_price + tp_dist
            else:
                entry_price = o[entry_idx]
                sl_price = entry_price + sl_dist + spread_val
                tp_price = entry_price - tp_dist + spread_val
                
            pnl_r = 0.0
            pnl_pips = 0.0
            exit_reason = "TIME_EXPIRY"
            exit_idx = entry_idx + max_hold
            
            for b in range(entry_idx, min(entry_idx + max_hold, n)):
                if sig == 1:
                    if l[b] <= sl_price:
                        pnl_r = -1.0
                        pnl_pips = -sl_dist * pip_m
                        exit_reason = "STOP_LOSS"
                        exit_idx = b
                        break
                    elif h[b] >= tp_price:
                        pnl_r = tp_mult / sl_mult
                        pnl_pips = tp_dist * pip_m
                        exit_reason = "TAKE_PROFIT"
                        exit_idx = b
                        break
                else:
                    if h[b] >= sl_price:
                        pnl_r = -1.0
                        pnl_pips = -sl_dist * pip_m
                        exit_reason = "STOP_LOSS"
                        exit_idx = b
                        break
                    elif l[b] <= tp_price:
                        pnl_r = tp_mult / sl_mult
                        pnl_pips = tp_dist * pip_m
                        exit_reason = "TAKE_PROFIT"
                        exit_idx = b
                        break
            else:
                # Time exit at close of last bar
                final_close = c[exit_idx]
                if sig == 1:
                    diff = (final_close - entry_price) * pip_m
                else:
                    diff = (entry_price - final_close - spread_val) * pip_m
                pnl_pips = diff
                pnl_r = diff / (sl_dist * pip_m)
                
            trade_list.append({
                "entry_time": entry_time,
                "exit_time": timestamps[min(exit_idx, n-1)],
                "side": "BUY" if sig == 1 else "SELL",
                "entry_price": entry_price,
                "pnl_r": pnl_r,
                "pnl_pips": pnl_pips,
                "exit_reason": exit_reason,
                "is_oos": entry_time.year >= 2023
            })
            
            # Post-trade cooldown
            i = exit_idx + 1
            
        results[mode_name] = pd.DataFrame(trade_list)
        
    return results

def compute_metrics(trades_df):
    if len(trades_df) == 0:
        return {
            "trades": 0, "win_rate": 0.0, "profit_factor": 0.0,
            "total_r": 0.0, "total_pips": 0.0, "avg_r": 0.0, "max_dd_r": 0.0
        }
    wins = trades_df[trades_df["pnl_r"] > 0]
    losses = trades_df[trades_df["pnl_r"] < 0]
    
    total_trades = len(trades_df)
    win_rate = len(wins) / total_trades * 100.0
    
    gp_r = wins["pnl_r"].sum()
    gl_r = abs(losses["pnl_r"].sum())
    pf = gp_r / gl_r if gl_r > 0 else (999.0 if gp_r > 0 else 0.0)
    
    total_r = trades_df["pnl_r"].sum()
    total_pips = trades_df["pnl_pips"].sum()
    avg_r = trades_df["pnl_r"].mean()
    
    # Max Drawdown in R
    cum_r = trades_df["pnl_r"].cumsum()
    peak = cum_r.cummax()
    dd = peak - cum_r
    max_dd = dd.max() if len(dd) > 0 else 0.0
    
    return {
        "trades": total_trades,
        "win_rate": win_rate,
        "profit_factor": pf,
        "total_r": total_r,
        "total_pips": total_pips,
        "avg_r": avg_r,
        "max_dd_r": max_dd
    }
