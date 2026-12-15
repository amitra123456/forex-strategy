"""
RESEARCH PROJECT: USD/JPY M15 TP & SL Optimizer for Cases 1, 2, 3, 4
Grid-searches optimal Stop-Loss and Take-Profit across ATR-multiples and Fixed Pips
for each of the 4 Bullish MTF states:
  Case 1: BULL_BULL_BEAR_BULL (The Turnaround)
  Case 2: BULL_BULL_BEAR_BEAR (The Deep Dip)
  Case 3: BULL_BULL_BULL_BEAR (The Shallow Trend Dip)
  Case 4: BULL_BULL_BULL_BULL (Quad Bull Momentum)
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import json
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
import warnings
warnings.filterwarnings("ignore")

from research.usdjpy_mtf_trend_model import build_mtf_features

def run_tp_sl_optimization():
    print("=" * 115)
    print("🚀 RESEARCH: USD/JPY M15 TP & SL OPTIMIZATION (CASES 1, 2, 3, 4)")
    print("   Evaluating Optimal Exit Parameters Across 1-Year Holdout (Oct 1, 2025 - Oct 1, 2026)")
    print("=" * 115)

    df = build_mtf_features()

    # Macro & Technical Feature Definitions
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

    # Target M15 2-hour
    df["target_m15"] = (df["close"].shift(-8) > df["close"]).astype(int)

    # Train / Test split
    split_date = "2025-10-01"
    train_mask = (df["time"] < split_date) & df["target_d1"].notna() & df["target_m15"].notna() & df["d1_ema200"].notna()
    test_mask = (df["time"] >= split_date) & (df["time"] <= "2026-10-01") & df["target_d1"].notna() & df["target_m15"].notna()

    train_df = df[train_mask].copy().reset_index(drop=True)
    test_df = df[test_mask].copy().reset_index(drop=True)

    print(f"\n[Phase 1] Training the 4 Multi-Timeframe Classifiers...")
    clf_d1 = lgb.LGBMClassifier(n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1)
    clf_d1.fit(train_df[d1_features].values, train_df["target_d1"].values)
    p_d1 = clf_d1.predict_proba(test_df[d1_features].values)[:, 1]

    clf_h4 = lgb.LGBMClassifier(n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1)
    clf_h4.fit(train_df[h4_features].values, train_df["target_h4"].values)
    p_h4 = clf_h4.predict_proba(test_df[h4_features].values)[:, 1]

    clf_h1 = lgb.LGBMClassifier(n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1)
    clf_h1.fit(train_df[h1_features].values, train_df["target_h1"].values)
    p_h1 = clf_h1.predict_proba(test_df[h1_features].values)[:, 1]

    clf_m15 = lgb.LGBMClassifier(n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1)
    clf_m15.fit(train_df[m15_features].values, train_df["target_m15"].values)
    p_m15 = clf_m15.predict_proba(test_df[m15_features].values)[:, 1]

    test_df["d1_dir"] = np.where(p_d1 >= 0.50, "BULL", "BEAR")
    test_df["h4_dir"] = np.where(p_h4 >= 0.50, "BULL", "BEAR")
    test_df["h1_dir"] = np.where(p_h1 >= 0.50, "BULL", "BEAR")
    test_df["m15_dir"] = np.where(p_m15 >= 0.50, "BULL", "BEAR")
    test_df["state_4way"] = test_df["d1_dir"] + "_" + test_df["h4_dir"] + "_" + test_df["h1_dir"] + "_" + test_df["m15_dir"]

    # Cases of Interest:
    cases = {
        "Case 1 (BULL_BULL_BEAR_BULL - The Turnaround)": "BULL_BULL_BEAR_BULL",
        "Case 2 (BULL_BULL_BEAR_BEAR - The Deep Dip)": "BULL_BULL_BEAR_BEAR",
        "Case 3 (BULL_BULL_BULL_BEAR - The Shallow Trend Dip)": "BULL_BULL_BULL_BEAR",
        "Case 4 (BULL_BULL_BULL_BULL - Quad Bull Momentum)": "BULL_BULL_BULL_BULL",
    }

    test_df["prev_state"] = test_df["state_4way"].shift(1)

    print("\n[Phase 2] Analyzing Signal Frequencies for Each Case:")
    for case_name, st_code in cases.items():
        n_bars = (test_df["state_4way"] == st_code).sum()
        n_signals = ((test_df["state_4way"] == st_code) & (test_df["prev_state"] != st_code)).sum()
        print(f"   • {case_name:<55}: {n_bars:>4d} bars | {n_signals:>3d} entry signals (transitions)")

    # Backtesting Engine for a specific Case, SL and TP
    times = test_df["time"].values
    opens = test_df["open"].values
    highs = test_df["high"].values
    lows = test_df["low"].values
    closes = test_df["close"].values
    atrs = test_df["atr_pips"].values
    states = test_df["state_4way"].values
    prev_states = test_df["prev_state"].values
    N = len(test_df)

    def simulate_strategy(target_state, sl_mode, sl_val, tp_mode, tp_val, max_hold_bars=96):
        trades = []
        i = 0
        while i < N - 1:
            if states[i] == target_state and prev_states[i] != target_state:
                entry_idx = i + 1
                if entry_idx >= N:
                    break
                entry_price = opens[entry_idx]
                entry_atr = atrs[i]

                sl_dist_pips = sl_val * entry_atr if sl_mode == "atr" else sl_val
                tp_dist_pips = tp_val * entry_atr if tp_mode == "atr" else tp_val

                sl_price = entry_price - (sl_dist_pips / 100.0)
                tp_price = entry_price + (tp_dist_pips / 100.0)

                exit_price = None
                exit_reason = None
                exit_idx = None

                for j in range(entry_idx, min(entry_idx + max_hold_bars, N)):
                    bar_high = highs[j]
                    bar_low = lows[j]

                    hit_sl = bar_low <= sl_price
                    hit_tp = bar_high >= tp_price

                    if hit_sl and hit_tp:
                        exit_price = sl_price
                        exit_reason = "SL"
                        exit_idx = j
                        break
                    elif hit_sl:
                        exit_price = sl_price
                        exit_reason = "SL"
                        exit_idx = j
                        break
                    elif hit_tp:
                        exit_price = tp_price
                        exit_reason = "TP"
                        exit_idx = j
                        break

                if exit_price is None:
                    exit_idx = min(entry_idx + max_hold_bars - 1, N - 1)
                    exit_price = closes[exit_idx]
                    exit_reason = "EXPIRY"

                pnl_pips = (exit_price - entry_price) * 100.0
                trades.append({
                    "entry_idx": entry_idx,
                    "exit_idx": exit_idx,
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                    "pnl_pips": pnl_pips,
                    "reason": exit_reason,
                    "bars_held": exit_idx - entry_idx + 1
                })

                i = exit_idx + 1
            else:
                i += 1

        if not trades:
            return None

        tdf = pd.DataFrame(trades)
        wins = tdf[tdf["pnl_pips"] > 0]
        losses = tdf[tdf["pnl_pips"] < 0]
        n_trades = len(tdf)
        win_rate = len(wins) / n_trades * 100.0
        tot_pnl = tdf["pnl_pips"].sum()
        gross_profit = wins["pnl_pips"].sum() if len(wins) > 0 else 0.0
        gross_loss = abs(losses["pnl_pips"].sum()) if len(losses) > 0 else 1e-9
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else np.nan
        avg_trade = tot_pnl / n_trades

        equity = tdf["pnl_pips"].cumsum()
        peak = equity.cummax()
        dd = equity - peak
        max_dd = dd.min()

        return {
            "n_trades": n_trades,
            "win_rate": win_rate,
            "tot_pnl": tot_pnl,
            "profit_factor": profit_factor,
            "avg_trade": avg_trade,
            "max_dd": max_dd,
            "tp_hits": (tdf["reason"] == "TP").sum(),
            "sl_hits": (tdf["reason"] == "SL").sum(),
            "expiries": (tdf["reason"] == "EXPIRY").sum()
        }

    # Grid search parameters
    sl_atr_grid = [1.0, 1.25, 1.5, 1.75, 2.0, 2.5]
    tp_atr_grid = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0]

    sl_pip_grid = [15, 20, 25, 30, 35, 40]
    tp_pip_grid = [20, 30, 40, 50, 60, 75, 90, 100, 120]

    print("\n" + "=" * 115)
    print("🔬 RUNNING DUAL GRID OPTIMIZATION (ATR-BASED & FIXED-PIP) FOR ALL 4 CASES")
    print("=" * 115)

    optimization_results = {}

    for case_title, st_code in cases.items():
        print(f"\n{'='*90}")
        print(f"🎯 OPTIMIZING: {case_title}")
        print(f"{'='*90}")

        # 1. ATR Grid Search
        atr_records = []
        for sl_val in sl_atr_grid:
            for tp_val in tp_atr_grid:
                res = simulate_strategy(st_code, sl_mode="atr", sl_val=sl_val, tp_mode="atr", tp_val=tp_val)
                if res and res["n_trades"] >= 3:
                    res["sl_val"] = sl_val
                    res["tp_val"] = tp_val
                    res["rr_ratio"] = tp_val / sl_val
                    atr_records.append(res)

        atr_df = pd.DataFrame(atr_records)
        if not atr_df.empty:
            atr_best = atr_df.sort_values(by=["tot_pnl", "profit_factor"], ascending=False).reset_index(drop=True)
            print(f"\n--- TOP 5 ATR-BASED CONFIGURATIONS ---")
            print(f"{'Rank':<4} | {'SL (xATR)':<9} | {'TP (xATR)':<9} | {'R:R':<6} | {'Trades':<6} | {'Win%':<7} | {'Net Pips':<10} | {'Profit Factor':<13} | {'Max DD':<9} | {'Avg Pip/Tr'}")
            print("-" * 105)
            for r in range(min(5, len(atr_best))):
                row = atr_best.iloc[r]
                print(f"{r+1:<4} | {row['sl_val']:<9.2f} | {row['tp_val']:<9.2f} | 1:{row['rr_ratio']:<4.1f} | {int(row['n_trades']):<6} | {row['win_rate']:>5.1f}% | {row['tot_pnl']:>+8.1f}p | {row['profit_factor']:>12.2f} | {row['max_dd']:>7.1f}p | {row['avg_trade']:>+6.1f}p")

        # 2. Fixed Pip Grid Search
        pip_records = []
        for sl_val in sl_pip_grid:
            for tp_val in tp_pip_grid:
                res = simulate_strategy(st_code, sl_mode="pips", sl_val=sl_val, tp_mode="pips", tp_val=tp_val)
                if res and res["n_trades"] >= 3:
                    res["sl_val"] = sl_val
                    res["tp_val"] = tp_val
                    res["rr_ratio"] = tp_val / sl_val
                    pip_records.append(res)

        pip_df = pd.DataFrame(pip_records)
        if not pip_df.empty:
            pip_best = pip_df.sort_values(by=["tot_pnl", "profit_factor"], ascending=False).reset_index(drop=True)
            print(f"\n--- TOP 5 FIXED-PIP CONFIGURATIONS ---")
            print(f"{'Rank':<4} | {'SL (pips)':<9} | {'TP (pips)':<9} | {'R:R':<6} | {'Trades':<6} | {'Win%':<7} | {'Net Pips':<10} | {'Profit Factor':<13} | {'Max DD':<9} | {'Avg Pip/Tr'}")
            print("-" * 105)
            for r in range(min(5, len(pip_best))):
                row = pip_best.iloc[r]
                print(f"{r+1:<4} | {int(row['sl_val']):<9} | {int(row['tp_val']):<9} | 1:{row['rr_ratio']:<4.1f} | {int(row['n_trades']):<6} | {row['win_rate']:>5.1f}% | {row['tot_pnl']:>+8.1f}p | {row['profit_factor']:>12.2f} | {row['max_dd']:>7.1f}p | {row['avg_trade']:>+6.1f}p")

        optimization_results[st_code] = {
            "atr_best": atr_best.iloc[0].to_dict() if not atr_df.empty else None,
            "pip_best": pip_best.iloc[0].to_dict() if not pip_df.empty else None
        }

    # Summary table
    print("\n" + "=" * 115)
    print("🏆 SUMMARY: ABSOLUTE OPTIMAL TP & SL TO MAXIMIZE RETURN FOR EACH CASE")
    print("=" * 115)
    print(f"{'Case':<32} | {'Optimal SL':<15} | {'Optimal TP':<15} | {'R:R':<6} | {'Trades':<6} | {'Win%':<7} | {'Net PnL':<10} | {'Profit Factor':<13} | {'Max DD'}")
    print("-" * 115)
    for case_title, st_code in cases.items():
        best = optimization_results[st_code]["atr_best"]
        if best:
            c_short = case_title.split("(")[0].strip() + ": " + st_code
            print(f"{c_short:<32} | {best['sl_val']:.2f}x ATR ({best['sl_val']*13.5:.0f}p)  | {best['tp_val']:.2f}x ATR ({best['tp_val']*13.5:.0f}p)  | 1:{best['rr_ratio']:<4.1f} | {int(best['n_trades']):<6} | {best['win_rate']:>5.1f}% | {best['tot_pnl']:>+8.1f}p | {best['profit_factor']:>12.2f} | {best['max_dd']:>7.1f}p")

if __name__ == "__main__":
    run_tp_sl_optimization()
