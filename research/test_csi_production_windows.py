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
    compute_currency_strength_matrix,
    compute_metrics,
    SPREAD_PIPS,
    PIP_MULT
)

def simulate_breakout_and_session(pair_df, symbol, csi_diff, sl_mult=1.5, tp_mult=2.5, max_hold=16, session_only=True):
    c = pair_df["close"].values
    o = pair_df["open"].values
    h = pair_df["high"].values
    l = pair_df["low"].values
    timestamps = pair_df.index
    hours = timestamps.hour
    n = len(c)

    pip_m = PIP_MULT[symbol]
    spread_val = SPREAD_PIPS[symbol] / pip_m

    # 20-bar Donchian high/low of prior bars
    high_s = pd.Series(h)
    low_s = pd.Series(l)
    donch_hi = high_s.shift(1).rolling(20).max().values
    donch_lo = low_s.shift(1).rolling(20).min().values

    # 14-period ATR
    tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
    tr[0] = h[0] - l[0]
    atr = pd.Series(tr).rolling(14).mean().bfill().values

    # Breakout condition: current close breaks 20-bar high/low
    long_raw = (c > donch_hi)
    short_raw = (c < donch_lo)

    if session_only:
        # London & NY session: 07:00 to 16:00 UTC
        session_mask = (hours >= 7) & (hours <= 16)
        long_raw = long_raw & session_mask
        short_raw = short_raw & session_mask

    csi_vals = csi_diff.values
    csi_std = csi_diff.rolling(96).std().fillna(0.001).values

    long_csi = long_raw & (csi_vals > 0)
    short_csi = short_raw & (csi_vals < 0)

    long_csi_strong = long_raw & (csi_vals > 0.5 * csi_std)
    short_csi_strong = short_raw & (csi_vals < -0.5 * csi_std)

    modes = {
        "Baseline": (long_raw, short_raw),
        "CSI_Concordance": (long_csi, short_csi),
        "CSI_Strong": (long_csi_strong, short_csi_strong)
    }

    results = {}
    for mode_name, (long_mask, short_mask) in modes.items():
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

        results[mode_name] = pd.DataFrame(trade_list)
    return results

def main():
    print("=" * 105)
    print("🔬 CSI BREAKOUT & SESSION CONCORDANCE EXPERIMENT (LONDON/NY 07:00-16:00 UTC)")
    print("=" * 105)

    aligned_dfs, common_idx = load_all_pairs()
    closes = pd.DataFrame({p: aligned_dfs[p]["close"] for p in aligned_dfs})
    csi_matrix = compute_currency_strength_matrix(closes, lookback=16)

    target_pairs = ["EURUSD", "GBPUSD", "USDJPY"]
    
    for sym in target_pairs:
        diff_col = f"DIFF_{sym}"
        res = simulate_breakout_and_session(aligned_dfs[sym], sym, csi_matrix[diff_col], sl_mult=1.5, tp_mult=2.5, max_hold=16, session_only=True)
        
        print(f"\n==================== {sym} (SESSION BREAKOUT + CSI) ====================")
        header = f"{'Mode':<20} | {'Split':<6} | {'Trades':<7} | {'Win Rate':<9} | {'Profit Factor':<14} | {'Total R':<10} | {'Net Pips':<10} | {'Max DD (R)':<10}"
        print(header)
        print("-" * len(header))

        for mode in ["Baseline", "CSI_Concordance", "CSI_Strong"]:
            df_trades = res[mode]
            m_full = compute_metrics(df_trades)
            df_is = df_trades[~df_trades["is_oos"]]
            m_is = compute_metrics(df_is)
            df_oos = df_trades[df_trades["is_oos"]]
            m_oos = compute_metrics(df_oos)

            print(f"{mode:<20} | {'IS':<6} | {m_is['trades']:<7} | {m_is['win_rate']:5.1f}%   | {m_is['profit_factor']:6.2f}         | {m_is['total_r']:+7.1f}R   | {m_is['total_pips']:+8.1f}p  | {m_is['max_dd_r']:5.1f}R")
            print(f"{'':<20} | {'OOS':<6} | {m_oos['trades']:<7} | {m_oos['win_rate']:5.1f}%   | {m_oos['profit_factor']:6.2f}         | {m_oos['total_r']:+7.1f}R   | {m_oos['total_pips']:+8.1f}p  | {m_oos['max_dd_r']:5.1f}R")
            print(f"{'':<20} | {'FULL':<6} | {m_full['trades']:<7} | {m_full['win_rate']:5.1f}%   | {m_full['profit_factor']:6.2f}         | {m_full['total_r']:+7.1f}R   | {m_full['total_pips']:+8.1f}p  | {m_full['max_dd_r']:5.1f}R")
            print("-" * len(header))

if __name__ == "__main__":
    main()
