"""
RESEARCH: Testing 1st Bull 15m Candle Entry Across Combinations
Analyzes performance when waiting for the 1st Bull 15m Candle:
Method 1: State transition where M15 flips from BEAR to BULL
  - Combo A: BULL_BULL_BULL_BEAR -> BULL_BULL_BULL_BULL (Shallow Trend Dip Reversal)
  - Combo B: BULL_BULL_BEAR_BEAR -> BULL_BULL_BEAR_BULL (Deep H1 Dip Reversal)
  - Combo C: BEAR_BULL_BULL_BEAR -> BEAR_BULL_BULL_BULL (H4 Trend Dip Reversal)
  - Combo D: BULL_BEAR_BULL_BEAR -> BULL_BEAR_BULL_BULL (D1 Trend Dip Reversal)

Method 2: Candlestick Confirmation across the 4 core cases:
  - Case 1 (BULL_BULL_BEAR_BULL): Enter on 1st Green Candle (Close > Open)
  - Case 2 (BULL_BULL_BEAR_BEAR): Enter on 1st Green Candle (Close > Open)
  - Case 3 (BULL_BULL_BULL_BEAR): Enter on 1st Green Candle (Close > Open)
  - Case 4 (BULL_BULL_BULL_BULL): Enter on 1st Green Candle (Close > Open)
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

def run_all4_reversal():
    print("=" * 115)
    print("🚀 RESEARCH: 1st BULL 15m CANDLE ENTRY ACROSS ALL COMBINATIONS")
    print("   Holdout Dataset: Oct 1, 2025 - Oct 1, 2026 (24,821 M15 bars)")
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

    split_date = "2025-10-01"
    train_mask = (df["time"] < split_date) & df["target_d1"].notna() & df["target_m15"].notna() & df["d1_ema200"].notna()
    test_mask = (df["time"] >= split_date) & (df["time"] <= "2026-10-01") & df["target_d1"].notna() & df["target_m15"].notna()

    train_df = df[train_mask].copy().reset_index(drop=True)
    test_df = df[test_mask].copy().reset_index(drop=True)

    print("\n[Phase 1] Training Multi-Timeframe Classifiers...")
    clf_d1 = lgb.LGBMClassifier(n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1).fit(train_df[d1_features].values, train_df["target_d1"].values)
    clf_h4 = lgb.LGBMClassifier(n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1).fit(train_df[h4_features].values, train_df["target_h4"].values)
    clf_h1 = lgb.LGBMClassifier(n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1).fit(train_df[h1_features].values, train_df["target_h1"].values)
    clf_m15 = lgb.LGBMClassifier(n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1).fit(train_df[m15_features].values, train_df["target_m15"].values)

    p_d1 = clf_d1.predict_proba(test_df[d1_features].values)[:, 1]
    p_h4 = clf_h4.predict_proba(test_df[h4_features].values)[:, 1]
    p_h1 = clf_h1.predict_proba(test_df[h1_features].values)[:, 1]
    p_m15 = clf_m15.predict_proba(test_df[m15_features].values)[:, 1]

    test_df["d1_dir"] = np.where(p_d1 >= 0.50, "BULL", "BEAR")
    test_df["h4_dir"] = np.where(p_h4 >= 0.50, "BULL", "BEAR")
    test_df["h1_dir"] = np.where(p_h1 >= 0.50, "BULL", "BEAR")
    test_df["m15_dir"] = np.where(p_m15 >= 0.50, "BULL", "BEAR")
    test_df["state_4way"] = test_df["d1_dir"] + "_" + test_df["h4_dir"] + "_" + test_df["h1_dir"] + "_" + test_df["m15_dir"]
    test_df["prev_state"] = test_df["state_4way"].shift(1)
    test_df["is_green_candle"] = test_df["close"] > test_df["open"]

    N = len(test_df)
    opens = test_df["open"].values
    highs = test_df["high"].values
    lows = test_df["low"].values
    closes = test_df["close"].values
    states = test_df["state_4way"].values
    prev_states = test_df["prev_state"].values
    is_greens = test_df["is_green_candle"].values

    def run_backtest(entry_indices, sl_pips=30.0, tp_pips=120.0, max_hold=96):
        trades = []
        i = 0
        while i < len(entry_indices):
            entry_idx = entry_indices[i]
            if entry_idx >= N - 1:
                break
            entry_p = opens[entry_idx]
            sl_p = entry_p - (sl_pips / 100.0)
            tp_p = entry_p + (tp_pips / 100.0)

            exit_p = None
            reason = None
            exit_idx = None

            for j in range(entry_idx, min(entry_idx + max_hold, N)):
                h = highs[j]
                l = lows[j]
                if l <= sl_p and h >= tp_p:
                    exit_p = sl_p; reason = "SL"; exit_idx = j; break
                elif l <= sl_p:
                    exit_p = sl_p; reason = "SL"; exit_idx = j; break
                elif h >= tp_p:
                    exit_p = tp_p; reason = "TP"; exit_idx = j; break

            if exit_p is None:
                exit_idx = min(entry_idx + max_hold - 1, N - 1)
                exit_p = closes[exit_idx]
                reason = "EXPIRY"

            pnl = (exit_p - entry_p) * 100.0
            trades.append({"entry_idx": entry_idx, "exit_idx": exit_idx, "pnl": pnl, "reason": reason})

            next_i = i + 1
            while next_i < len(entry_indices) and entry_indices[next_i] <= exit_idx:
                next_i += 1
            i = next_i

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

        return {
            "trades": len(tdf),
            "win_rate": wr,
            "net_pnl": tot_pnl,
            "profit_factor": pf,
            "max_dd": max_dd,
            "avg_pnl": tot_pnl / len(tdf)
        }

    # =========================================================================
    # PART 1: THE 4 PULLBACK REVERSAL STATES (M15 FLIPS FROM BEAR TO BULL)
    # =========================================================================
    print("\n" + "=" * 115)
    print("📈 PART 1: 1st BULL 15m CANDLE ON THE 4 PULLBACK REVERSAL COMBINATIONS")
    print("   (Price was pulling back in BEAR, and on this bar M15 flips back to BULL)")
    print("=" * 115)

    reversal_combos = {
        "Combo 1: BULL_BULL_BULL_BEAR -> BULL (Shallow Trend Dip)": ("BULL_BULL_BULL_BEAR", "BULL_BULL_BULL_BULL"),
        "Combo 2: BULL_BULL_BEAR_BEAR -> BULL (Deep H1 Dip)": ("BULL_BULL_BEAR_BEAR", "BULL_BULL_BEAR_BULL"),
        "Combo 3: BEAR_BULL_BULL_BEAR -> BULL (H4 Macro Trend Dip)": ("BEAR_BULL_BULL_BEAR", "BEAR_BULL_BULL_BULL"),
        "Combo 4: BULL_BEAR_BULL_BEAR -> BULL (D1 Macro Relief Dip)": ("BULL_BEAR_BULL_BEAR", "BULL_BEAR_BULL_BULL"),
    }

    # Test across SL = 30 and 35 (TP = 120 pips)
    for sl_val in [30, 35, 40]:
        print(f"\n--- PERFORMANCE MATRIX: SL = {sl_val} pips | TP = 120 pips ---")
        print(f"{'Reversal Combination':<58} | {'Trades':<6} | {'Win%':<7} | {'Net Pips':<10} | {'Profit Factor':<13} | {'Max DD':<9} | {'Avg PnL/Tr'}")
        print("-" * 120)

        tot_trades = 0
        tot_pnl = 0

        for c_label, (from_st, to_st) in reversal_combos.items():
            # Find indices where prev_state == from_st and state == to_st
            e_indices = [i + 1 for i in range(N - 1) if prev_states[i] == from_st and states[i] == to_st]
            res = run_backtest(e_indices, sl_pips=sl_val, tp_pips=120.0)
            if res:
                print(f"{c_label:<58} | {res['trades']:<6d} | {res['win_rate']:>5.1f}% | {res['net_pnl']:>+8.1f}p | {res['profit_factor']:>12.2f} | {res['max_dd']:>7.1f}p | {res['avg_pnl']:>+6.1f}p")
                tot_trades += res["trades"]
                tot_pnl += res["net_pnl"]
            else:
                print(f"{c_label:<58} | 0 trades")

    # =========================================================================
    # PART 2: CANDLESTICK REVERSAL (1st GREEN PRICE CANDLE) ACROSS THE 4 BULL CASES
    # =========================================================================
    print("\n" + "=" * 115)
    print("🕯️ PART 2: CANDLESTICK REVERSAL (1st GREEN 15m PRICE CANDLE: CLOSE > OPEN)")
    print("   Across the 4 Bullish Regimes:")
    print("=" * 115)

    four_cases = {
        "Case 1: BULL_BULL_BEAR_BULL (The Turnaround)": "BULL_BULL_BEAR_BULL",
        "Case 2: BULL_BULL_BEAR_BEAR (The Deep Dip)": "BULL_BULL_BEAR_BEAR",
        "Case 3: BULL_BULL_BULL_BEAR (The Shallow Trend Dip)": "BULL_BULL_BULL_BEAR",
        "Case 4: BULL_BULL_BULL_BULL (Quad Bull Momentum)": "BULL_BULL_BULL_BULL"
    }

    for sl_val in [30, 35, 40]:
        print(f"\n--- GREEN CANDLE CONFIRMATION: SL = {sl_val} pips | TP = 120 pips ---")
        print(f"{'Case Setup':<52} | {'Trades':<6} | {'Win%':<7} | {'Net Pips':<10} | {'Profit Factor':<13} | {'Max DD':<9} | {'Avg PnL/Tr'}")
        print("-" * 115)

        for c_label, st_code in four_cases.items():
            # Find 1st green candle in each episode of st_code
            e_indices = []
            in_ep = False
            green_hit = False
            for i in range(N - 1):
                if states[i] == st_code:
                    if not in_ep:
                        in_ep = True
                        green_hit = False
                    if in_ep and not green_hit and is_greens[i]:
                        e_indices.append(i + 1)
                        green_hit = True
                else:
                    in_ep = False
                    green_hit = False

            res = run_backtest(e_indices, sl_pips=sl_val, tp_pips=120.0)
            if res:
                print(f"{c_label:<52} | {res['trades']:<6d} | {res['win_rate']:>5.1f}% | {res['net_pnl']:>+8.1f}p | {res['profit_factor']:>12.2f} | {res['max_dd']:>7.1f}p | {res['avg_pnl']:>+6.1f}p")

if __name__ == "__main__":
    run_all4_reversal()
