"""
RESEARCH: USD/JPY M15 Limit Order Entry Below Signal Candle Close
Simulates placing a Buy Limit Order 5 to 20 pips below the signal candle closing price
for Combos 1 & 2 across the 4-year dataset (2022 - 2026).

Analyzes:
  1. Fill Rate (% of orders that get filled vs missed)
  2. Win Rate (% of filled trades that win)
  3. Total Net Pips (4-Year cumulative)
  4. Profit Factor & Max Drawdown
  5. Comparison with Immediate Market Order (Offset = 0 pips)
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import json
import numpy as np
import pandas as pd
import lightgbm as lgb
import warnings
warnings.filterwarnings("ignore")

from research.usdjpy_mtf_trend_model import build_mtf_features

def run_limit_order_test():
    print("=" * 115)
    print("🎯 RESEARCH: TESTING BUY LIMIT ORDERS (5 TO 20 PIPS BELOW SIGNAL CANDLE CLOSE)")
    print("   Evaluating 4-Year Dataset (Oct 2022 - Oct 2026) across Combos 1 & 2")
    print("=" * 115)

    df = build_mtf_features()

    macro_features = [
        "us_10y", "us_2y", "us10y_diff_1d", "us2y_diff_1d", "yield_curve_2_10", "yield_curve_diff_1d",
        "vix", "vix_diff_1d", "dxy", "dxy_diff_1d", "sofr_12m", "us_surprise",
        "jpy_broad_ret_4b", "dxy_ex_jpy_ret_4b", "usd_vs_jpy_driver",
        "mins_to_tokyo_fix", "gotobi_day", "dist_to_zone", "zone_regime"
    ]
    d1_features = macro_features + [
        "dist_d1_ema50_atr", "dist_d1_ema200_atr", "d1_ema_spread_20_50", "d1_ema_spread_50_200",
        "d1_rsi14", "d1_macd_hist", "d1_ret_5d", "d1_ret_20d",
        "dist_h4_ema50_atr", "h4_macd_hist"
    ]
    h4_features = macro_features + [
        "dist_h4_ema50_atr", "dist_h4_ema200_atr", "h4_ema_spread_20_50",
        "h4_rsi14", "h4_macd_hist", "h4_ret_6b",
        "dist_d1_ema50_atr", "d1_rsi14",
        "dist_h1_ema50_atr", "h1_macd_hist"
    ]
    h1_features = macro_features + [
        "dist_h1_ema50_atr", "dist_h1_ema200_atr", "h1_ema_spread_20_50",
        "h1_rsi14", "h1_macd_hist", "h1_ret_4b",
        "dist_h4_ema50_atr", "h4_rsi14",
        "dist_ema200_atr", "rsi_14", "atr_ratio"
    ]
    m15_features = macro_features + [
        "dist_ema20_atr", "dist_ema50_atr", "dist_ema200_atr", "ema_spread_20_50",
        "rsi_14", "atr_ratio", "candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_loc",
        "ret_1", "ret_3", "ret_5", "ret_8",
        "dist_h1_ema50_atr", "h1_rsi14", "h1_macd_hist",
        "dist_h4_ema50_atr"
    ]
    df["target_m15"] = (df["close"].shift(-8) > df["close"]).astype(int)

    valid_mask = df["d1_ema200"].notna() & df["target_d1"].notna() & df["target_m15"].notna()
    full_df = df[valid_mask].copy().reset_index(drop=True)
    full_df["time"] = pd.to_datetime(full_df["time"], utc=True)

    fold_dates = [
        ("Year 1", "2022-10-01", "2023-10-01"),
        ("Year 2", "2023-10-01", "2024-10-01"),
        ("Year 3", "2024-10-01", "2025-10-01"),
        ("Year 4", "2025-10-01", "2026-10-01")
    ]

    full_df["p_d1"] = np.nan; full_df["p_h4"] = np.nan; full_df["p_h1"] = np.nan; full_df["p_m15"] = np.nan

    for fold_name, start_d, end_d in fold_dates:
        test_idx = full_df[(full_df["time"] >= start_d) & (full_df["time"] < end_d)].index
        purge_start = pd.to_datetime(start_d, utc=True) - pd.Timedelta(days=5)
        purge_end = pd.to_datetime(end_d, utc=True) + pd.Timedelta(days=5)
        train_idx = full_df[(full_df["time"] < purge_start) | (full_df["time"] > purge_end)].index
        tr_data = full_df.loc[train_idx]; te_data = full_df.loc[test_idx]

        clf_d1 = lgb.LGBMClassifier(n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1).fit(tr_data[d1_features].values, tr_data["target_d1"].values)
        clf_h4 = lgb.LGBMClassifier(n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1).fit(tr_data[h4_features].values, tr_data["target_h4"].values)
        clf_h1 = lgb.LGBMClassifier(n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1).fit(tr_data[h1_features].values, tr_data["target_h1"].values)
        clf_m15 = lgb.LGBMClassifier(n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1).fit(tr_data[m15_features].values, tr_data["target_m15"].values)

        full_df.loc[test_idx, "p_d1"] = clf_d1.predict_proba(te_data[d1_features].values)[:, 1]
        full_df.loc[test_idx, "p_h4"] = clf_h4.predict_proba(te_data[h4_features].values)[:, 1]
        full_df.loc[test_idx, "p_h1"] = clf_h1.predict_proba(te_data[h1_features].values)[:, 1]
        full_df.loc[test_idx, "p_m15"] = clf_m15.predict_proba(te_data[m15_features].values)[:, 1]

    full_df = full_df[full_df["p_d1"].notna()].reset_index(drop=True)
    full_df["d1_dir"] = np.where(full_df["p_d1"] >= 0.50, "BULL", "BEAR")
    full_df["h4_dir"] = np.where(full_df["p_d1"] >= 0.50, "BULL", "BEAR")
    full_df["h1_dir"] = np.where(full_df["p_h1"] >= 0.50, "BULL", "BEAR")
    full_df["m15_dir"] = np.where(full_df["p_m15"] >= 0.50, "BULL", "BEAR")
    full_df["state_4way"] = full_df["d1_dir"] + "_" + full_df["h4_dir"] + "_" + full_df["h1_dir"] + "_" + full_df["m15_dir"]
    full_df["prev_state"] = full_df["state_4way"].shift(1)

    N = len(full_df)
    opens = full_df["open"].values; highs = full_df["high"].values; lows = full_df["low"].values; closes = full_df["close"].values
    states = full_df["state_4way"].values; prev_states = full_df["prev_state"].values

    combos = [
        ("Combo 1", "BULL_BULL_BULL_BEAR", "BULL_BULL_BULL_BULL"),
        ("Combo 2", "BULL_BULL_BEAR_BEAR", "BULL_BULL_BEAR_BULL")
    ]

    # Find all signal bar indices
    signal_indices = []
    for combo_name, from_st, to_st in combos:
        indices = [i for i in range(N - 1) if prev_states[i] == from_st and states[i] == to_st]
        for idx in indices:
            signal_indices.append((idx, combo_name))

    signal_indices = sorted(signal_indices, key=lambda x: x[0])
    print(f"\n[Phase 2] Total Trigger Signals Identified: {len(signal_indices)}")

    def test_limit_strategy(offset_pips, max_wait_bars=16, base_sl=35.0, base_tp=120.0, max_hold=96):
        """
        offset_pips: Pips below signal close (e.g. 0, 5, 10, 15)
        max_wait_bars: Max bars to wait for limit fill before canceling order (16 bars = 4 hours)
        base_sl: Stop loss in pips from signal candle (or limit price)
        base_tp: Take profit in pips from signal candle (or limit price)
        """
        trades = []
        filled_count = 0
        missed_count = 0

        # Simulate signals sequentially
        last_exit_idx = -1

        for sig_idx, c_name in signal_indices:
            if sig_idx <= last_exit_idx:
                continue # Position already open

            signal_close = closes[sig_idx]
            limit_price = signal_close - (offset_pips / 100.0)

            # Check if/when limit fills within next max_wait_bars
            fill_idx = None
            for j in range(sig_idx + 1, min(sig_idx + 1 + max_wait_bars, N)):
                if lows[j] <= limit_price:
                    fill_idx = j
                    break
                # If price ran away by +40 pips without filling, cancel limit order
                if highs[j] >= signal_close + (40.0 / 100.0):
                    break

            if fill_idx is None:
                missed_count += 1
                continue

            filled_count += 1

            # Trade is filled at limit_price
            entry_p = limit_price
            # Fixed SL and TP relative to limit entry (or relative to signal close)
            # Standard: SL = 35p from entry, TP = 120p from entry
            sl_p = entry_p - (base_sl / 100.0)
            tp_p = entry_p + (base_tp / 100.0)

            exit_p = None
            reason = None
            exit_idx = None

            for k in range(fill_idx, min(fill_idx + max_hold, N)):
                h = highs[k]; l = lows[k]
                if l <= sl_p and h >= tp_p:
                    exit_p = sl_p; reason = "SL"; exit_idx = k; break
                elif l <= sl_p:
                    exit_p = sl_p; reason = "SL"; exit_idx = k; break
                elif h >= tp_p:
                    exit_p = tp_p; reason = "TP"; exit_idx = k; break

            if exit_p is None:
                exit_idx = min(fill_idx + max_hold - 1, N - 1)
                exit_p = closes[exit_idx]; reason = "EXPIRY"

            pnl = (exit_p - entry_p) * 100.0
            trades.append({
                "sig_idx": sig_idx,
                "fill_idx": fill_idx,
                "exit_idx": exit_idx,
                "pnl": pnl,
                "reason": reason
            })

            last_exit_idx = exit_idx

        if not trades:
            return None

        tdf = pd.DataFrame(trades)
        wins = tdf[tdf["pnl"] > 0]
        losses = tdf[tdf["pnl"] < 0]
        tot_pnl = tdf["pnl"].sum()
        wr = len(wins) / len(tdf) * 100
        gp = wins["pnl"].sum()
        gl = abs(losses["pnl"].sum())
        pf = gp / gl if gl > 0 else np.nan
        equity = tdf["pnl"].cumsum()
        max_dd = (equity - equity.cummax()).min()
        fill_rate = filled_count / (filled_count + missed_count) * 100

        return {
            "offset": offset_pips,
            "total_signals": filled_count + missed_count,
            "filled": filled_count,
            "missed": missed_count,
            "fill_rate": fill_rate,
            "win_rate": wr,
            "tot_pnl": tot_pnl,
            "profit_factor": pf,
            "max_dd": max_dd,
            "avg_pnl": tot_pnl / len(tdf)
        }

    offsets = [0, 5, 8, 10, 12, 15, 18, 20]

    print("\n" + "=" * 115)
    print("📊 4-YEAR BACKTEST: LIMIT ORDER OFFSET SWEEP (0 TO 20 PIPS BELOW SIGNAL CLOSE)")
    print("   Settings: SL = 35 pips from fill | TP = 120 pips from fill | Max Wait = 16 bars (4 hours)")
    print("=" * 115)
    print(f"{'Offset':<9} | {'Fill Rate':<10} | {'Trades':<7} | {'Missed':<7} | {'Win%':<7} | {'Net Pips':<11} | {'Profit Factor':<14} | {'Max DD':<9} | {'Avg PnL/Tr'}")
    print("-" * 105)

    results = []
    for off in offsets:
        res = test_limit_strategy(offset_pips=off, max_wait_bars=16, base_sl=35.0, base_tp=120.0)
        if res:
            results.append(res)
            off_str = "Market (0p)" if off == 0 else f"-{off} pips"
            print(f"{off_str:<9} | {res['fill_rate']:>7.1f}%  | {res['filled']:<7d} | {res['missed']:<7d} | {res['win_rate']:>5.1f}% | {res['tot_pnl']:>+9.1f}p | {res['profit_factor']:>13.2f} | {res['max_dd']:>7.1f}p | {res['avg_pnl']:>+6.1f}p")

    # Also test with a tighter SL (e.g. 25p SL from limit entry)
    print("\n" + "=" * 115)
    print("⚡ BONUS: TESTING TIGHTER SL (SL = 25 PIPS FROM LIMIT ENTRY)")
    print("   Since entry is already 10-15 pips discounted, can we use a tighter SL?")
    print("=" * 115)
    print(f"{'Offset':<9} | {'Fill Rate':<10} | {'Trades':<7} | {'Win%':<7} | {'Net Pips':<11} | {'Profit Factor':<14} | {'Max DD':<9} | {'Avg PnL/Tr'}")
    print("-" * 105)

    for off in [8, 10, 12, 15]:
        res = test_limit_strategy(offset_pips=off, max_wait_bars=16, base_sl=25.0, base_tp=120.0)
        if res:
            off_str = f"-{off} pips"
            print(f"{off_str:<9} | {res['fill_rate']:>7.1f}%  | {res['filled']:<7d} | {res['win_rate']:>5.1f}% | {res['tot_pnl']:>+9.1f}p | {res['profit_factor']:>13.2f} | {res['max_dd']:>7.1f}p | {res['avg_pnl']:>+6.1f}p")

if __name__ == "__main__":
    run_limit_order_test()
