"""
Exhaustive Currency Relative Strength Matrix (CSI) Research Engine
==================================================================
Simulates and audits 4 distinct levels of Currency Strength Concordance
across 12 full years (301,496 bars) of synchronized M15 data:

1. Baseline (Raw Multi-Timeframe Momentum / Breakout)
2. Soft Concordance (Base > Quote)
3. Moderate Concordance (Spread > +0.25 * rolling 24h std)
4. Elite Basket Ranking (Base in Top 2 strongest, Quote in Bottom 2 weakest)

Splits:
- In-Sample (IS):     2014-01-01 to 2022-12-31 (9.0 Years, 225,320 bars)
- Out-of-Sample (OOS): 2023-01-01 to 2026-10-05 (3.75 Years, 76,176 bars)
"""

import sys
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.currency_strength_matrix_backtest import (
    load_all_pairs,
    compute_metrics,
    SPREAD_PIPS,
    PIP_MULT
)

def compute_full_currency_rankings(closes, lookback=16):
    """
    Computes individual currency relative strength and relative rank (1 to 6)
    across the 6 major currencies: USD, EUR, GBP, JPY, AUD, CAD.
    """
    r_eurusd = closes["EURUSD"].pct_change(lookback)
    r_gbpusd = closes["GBPUSD"].pct_change(lookback)
    r_usdjpy = closes["USDJPY"].pct_change(lookback)
    r_usdcad = closes["USDCAD"].pct_change(lookback)
    r_audusd = closes["AUDUSD"].pct_change(lookback)
    r_eurjpy = closes["EURJPY"].pct_change(lookback)
    r_gbpjpy = closes["GBPJPY"].pct_change(lookback)

    csi = pd.DataFrame(index=closes.index)
    csi["EUR"] = (r_eurusd + r_eurjpy) / 2.0
    csi["GBP"] = (r_gbpusd + r_gbpjpy) / 2.0
    csi["JPY"] = (-r_usdjpy - r_eurjpy - r_gbpjpy) / 3.0
    csi["AUD"] = r_audusd
    csi["CAD"] = -r_usdcad
    csi["USD"] = (-r_eurusd - r_gbpusd + r_usdjpy + r_usdcad - r_audusd) / 5.0

    # Pair spreads
    csi["DIFF_EURUSD"] = csi["EUR"] - csi["USD"]
    csi["DIFF_GBPUSD"] = csi["GBP"] - csi["USD"]
    csi["DIFF_USDJPY"] = csi["USD"] - csi["JPY"]

    # Compute ranking of currencies per bar (1 = weakest, 6 = strongest)
    cur_cols = ["EUR", "GBP", "JPY", "AUD", "CAD", "USD"]
    ranks = csi[cur_cols].rank(axis=1, ascending=True) # 1 = bottom, 6 = top
    for col in cur_cols:
        csi[f"RANK_{col}"] = ranks[col]

    return csi

def simulate_csi_tiers(pair_df, symbol, base_cur, quote_cur, csi_df, sl_mult=1.5, tp_mult=2.5, max_hold=16):
    c = pair_df["close"].values
    o = pair_df["open"].values
    h = pair_df["high"].values
    l = pair_df["low"].values
    timestamps = pair_df.index
    hours = timestamps.hour
    n = len(c)

    pip_m = PIP_MULT[symbol]
    spread_val = SPREAD_PIPS[symbol] / pip_m

    close_s = pair_df["close"]
    ema20 = close_s.ewm(span=20).mean().values
    ema50 = close_s.ewm(span=50).mean().values
    ema200 = close_s.ewm(span=200).mean().values

    # ATR 14
    tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
    tr[0] = h[0] - l[0]
    atr = pd.Series(tr).rolling(14).mean().bfill().values

    # Baseline signals (MTF Trend + M15 Pullback Re-cross during London/NY 07:00-16:00 UTC)
    long_raw = (ema20 > ema50) & (ema50 > ema200) & (c > ema20) & (np.roll(c, 1) <= np.roll(ema20, 1)) & (hours >= 7) & (hours <= 16)
    short_raw = (ema20 < ema50) & (ema50 < ema200) & (c < ema20) & (np.roll(c, 1) >= np.roll(ema20, 1)) & (hours >= 7) & (hours <= 16)

    diff_col = f"DIFF_{symbol}"
    diff_vals = csi_df[diff_col].values
    diff_std = csi_df[diff_col].rolling(96).std().fillna(0.001).values

    base_rank = csi_df[f"RANK_{base_cur}"].values
    quote_rank = csi_df[f"RANK_{quote_cur}"].values

    # 1. Soft Concordance: Base > Quote
    long_soft = long_raw & (diff_vals > 0)
    short_soft = short_raw & (diff_vals < 0)

    # 2. Moderate Concordance: Base - Quote > 0.25 * std
    long_mod = long_raw & (diff_vals > 0.25 * diff_std)
    short_mod = short_raw & (diff_vals < -0.25 * diff_std)

    # 3. Elite Basket Ranking: Base in Top 2 (rank >= 5), Quote in Bottom 2 (rank <= 2)
    long_elite = long_raw & (base_rank >= 5) & (quote_rank <= 2)
    short_elite = short_raw & (base_rank <= 2) & (quote_rank >= 5)

    variants = {
        "1. Baseline (Raw)": (long_raw, short_raw),
        "2. Soft CSI (Base > Quote)": (long_soft, short_soft),
        "3. Moderate CSI (+0.25σ)": (long_mod, short_mod),
        "4. Elite Basket (Top2/Bot2)": (long_elite, short_elite)
    }

    results = {}
    for var_name, (long_mask, short_mask) in variants.items():
        trade_list = []
        i = 200
        while i < n - max_hold - 2:
            sig = 0
            if long_mask[i]:
                sig = 1
            elif short_mask[i]:
                sig = -1
            if sig == 0:
                i += 1
                continue

            entry_idx = i + 1
            entry_time = timestamps[entry_idx]
            cur_atr = atr[i] if atr[i] > 0 else 0.0010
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
                "pnl_r": pnl_r,
                "pnl_pips": pnl_pips,
                "exit_reason": exit_reason,
                "is_oos": entry_time.year >= 2023
            })
            i = exit_idx + 1

        results[var_name] = pd.DataFrame(trade_list)

    return results

def run_audit():
    print("=" * 115)
    print("🔬 EXHAUSTIVE CSI MATRIX AUDIT: IN-SAMPLE (2014-2022) VS OUT-OF-SAMPLE (2023-2026)")
    print("=" * 115)

    aligned_dfs, common_idx = load_all_pairs()
    closes = pd.DataFrame({p: aligned_dfs[p]["close"] for p in aligned_dfs})
    csi_matrix = compute_full_currency_rankings(closes, lookback=16)

    targets = [
        ("EURUSD", "EUR", "USD"),
        ("GBPUSD", "GBP", "USD"),
        ("USDJPY", "USD", "JPY")
    ]

    all_data = {}

    for sym, base, quote in targets:
        print(f"\n======================================== {sym} ({base}/{quote}) ========================================")
        res = simulate_csi_tiers(aligned_dfs[sym], sym, base, quote, csi_matrix, sl_mult=1.5, tp_mult=2.5, max_hold=16)
        
        header = f"{'CSI Concordance Filter Tier':<30} | {'Split':<6} | {'Trades':<7} | {'Win Rate':<9} | {'Profit Factor':<14} | {'Total R':<10} | {'Net Pips':<10} | {'Max DD (R)':<10}"
        print(header)
        print("-" * len(header))

        for v_name in res:
            df_t = res[v_name]
            df_is = df_t[~df_t["is_oos"]]
            df_oos = df_t[df_t["is_oos"]]

            m_is = compute_metrics(df_is)
            m_oos = compute_metrics(df_oos)
            m_full = compute_metrics(df_t)

            print(f"{v_name:<30} | {'IS':<6} | {m_is['trades']:<7} | {m_is['win_rate']:5.1f}%   | {m_is['profit_factor']:6.2f}         | {m_is['total_r']:+7.1f}R   | {m_is['total_pips']:+8.1f}p  | {m_is['max_dd_r']:5.1f}R")
            print(f"{'':<30} | {'OOS':<6} | {m_oos['trades']:<7} | {m_oos['win_rate']:5.1f}%   | {m_oos['profit_factor']:6.2f}         | {m_oos['total_r']:+7.1f}R   | {m_oos['total_pips']:+8.1f}p  | {m_oos['max_dd_r']:5.1f}R")
            print(f"{'':<30} | {'FULL':<6} | {m_full['trades']:<7} | {m_full['win_rate']:5.1f}%   | {m_full['profit_factor']:6.2f}         | {m_full['total_r']:+7.1f}R   | {m_full['total_pips']:+8.1f}p  | {m_full['max_dd_r']:5.1f}R")
            print("-" * len(header))

            if v_name not in all_data:
                all_data[v_name] = {"is": [], "oos": [], "full": []}
            all_data[v_name]["is"].append(df_is)
            all_data[v_name]["oos"].append(df_oos)
            all_data[v_name]["full"].append(df_t)

    print("\n" + "=" * 115)
    print("🏆 MULTI-PAIR PORTFOLIO COMPOSITE (EURUSD + GBPUSD + USDJPY COMBINED)")
    print("=" * 115)
    header = f"{'CSI Concordance Filter Tier':<30} | {'Split':<6} | {'Trades':<7} | {'Win Rate':<9} | {'Profit Factor':<14} | {'Total R':<10} | {'Avg Trade':<10} | {'Max DD (R)':<10}"
    print(header)
    print("-" * len(header))

    for v_name in all_data:
        p_is = pd.concat(all_data[v_name]["is"]).sort_values("entry_time")
        p_oos = pd.concat(all_data[v_name]["oos"]).sort_values("entry_time")
        p_full = pd.concat(all_data[v_name]["full"]).sort_values("entry_time")

        m_is = compute_metrics(p_is)
        m_oos = compute_metrics(p_oos)
        m_full = compute_metrics(p_full)

        print(f"{v_name:<30} | {'IS':<6} | {m_is['trades']:<7} | {m_is['win_rate']:5.1f}%   | {m_is['profit_factor']:6.2f}         | {m_is['total_r']:+7.1f}R   | {m_is['avg_r']:+5.3f}R    | {m_is['max_dd_r']:5.1f}R")
        print(f"{'':<30} | {'OOS':<6} | {m_oos['trades']:<7} | {m_oos['win_rate']:5.1f}%   | {m_oos['profit_factor']:6.2f}         | {m_oos['total_r']:+7.1f}R   | {m_oos['avg_r']:+5.3f}R    | {m_oos['max_dd_r']:5.1f}R")
        print(f"{'':<30} | {'FULL':<6} | {m_full['trades']:<7} | {m_full['win_rate']:5.1f}%   | {m_full['profit_factor']:6.2f}         | {m_full['total_r']:+7.1f}R   | {m_full['avg_r']:+5.3f}R    | {m_full['max_dd_r']:5.1f}R")
        print("-" * len(header))

if __name__ == "__main__":
    run_audit()
