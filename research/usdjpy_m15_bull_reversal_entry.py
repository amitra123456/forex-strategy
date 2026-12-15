"""
RESEARCH: Testing Entry Timing on BULL_BULL_BULL_BEAR Pullbacks:
Variant 1 (Immediate Dip Entry): Enter on 1st candle of BULL_BULL_BULL_BEAR
Variant 2 (M15 Model Reversal): Enter on the 1st candle when M15 flips back to BULL after being BEAR (BULL_BULL_BULL_BEAR -> BULL_BULL_BULL_BULL)
Variant 3 (Price Action Confirmation): Wait for the 1st GREEN 15m candle (Close > Open) inside or at the end of BULL_BULL_BULL_BEAR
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

def run_reversal_comparison():
    print("=" * 115)
    print("🔬 COMPARING ENTRY TIMING: Immediate Dip vs. 1st Bull 15m Confirmation Candle")
    print("   Holdout Period: Oct 1, 2025 - Oct 1, 2026 (24,821 M15 bars)")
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

    def simulate_entry_signals(entry_indices, label, sl_pips=30.0, tp_pips=120.0, max_hold=96):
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

            # Advance past this trade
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
            "label": label,
            "trades": len(tdf),
            "win_rate": wr,
            "net_pnl": tot_pnl,
            "profit_factor": pf,
            "max_dd": max_dd,
            "avg_pnl": tot_pnl / len(tdf),
            "tp_hits": (tdf["reason"] == "TP").sum(),
            "sl_hits": (tdf["reason"] == "SL").sum(),
            "expiries": (tdf["reason"] == "EXPIRY").sum()
        }

    # =========================================================================
    # BUILD ENTRY INDICES FOR EACH VARIANT
    # =========================================================================

    # Variant 1: Immediate Dip Entry (1st candle of BULL_BULL_BULL_BEAR)
    v1_entries = []
    for i in range(N - 1):
        if states[i] == "BULL_BULL_BULL_BEAR" and prev_states[i] != "BULL_BULL_BULL_BEAR":
            v1_entries.append(i + 1)

    # Variant 2: Reversal Exit from Dip (1st candle when M15 turns BULL after being in BULL_BULL_BULL_BEAR)
    # i.e., prev_state was BULL_BULL_BULL_BEAR and state becomes BULL_BULL_BULL_BULL
    v2_entries = []
    for i in range(N - 1):
        if prev_states[i] == "BULL_BULL_BULL_BEAR" and states[i] == "BULL_BULL_BULL_BULL":
            v2_entries.append(i + 1)

    # Variant 3: First GREEN candle inside BULL_BULL_BULL_BEAR
    # When in BULL_BULL_BULL_BEAR, find the very first bar where close > open
    v3_entries = []
    in_pullback = False
    green_found = False
    for i in range(N - 1):
        if states[i] == "BULL_BULL_BULL_BEAR":
            if not in_pullback:
                in_pullback = True
                green_found = False
            if in_pullback and not green_found and is_greens[i]:
                v3_entries.append(i + 1)
                green_found = True
        else:
            in_pullback = False
            green_found = False

    print("\n" + "=" * 115)
    print("📊 ENTRY TRIGGER COUNTS:")
    print(f"   • Variant 1 (Immediate Dip Candle)     : {len(v1_entries)} triggers")
    print(f"   • Variant 2 (M15 Model Flips Bull)     : {len(v2_entries)} triggers")
    print(f"   • Variant 3 (1st Green Price Candle)   : {len(v3_entries)} triggers")
    print("=" * 115)

    # Test across SL = 25, 30, 35, 40 (TP = 120 pips)
    for test_sl in [25, 30, 35, 40]:
        print(f"\n{'='*95}")
        print(f"🎯 COMPARISON RESULTS WITH SL = {test_sl} pips | TP = 120 pips")
        print(f"{'='*95}")
        print(f"{'Variant / Entry Timing':<38} | {'Trades':<6} | {'Win%':<7} | {'Net Pips':<10} | {'Profit Factor':<13} | {'Max DD':<9} | {'Avg PnL/Tr'}")
        print("-" * 105)

        for elist, lbl in [
            (v1_entries, "V1: 1st Dip Candle (B_B_B_BEAR)"),
            (v2_entries, "V2: M15 Flips Bull (B_B_B_BULL)"),
            (v3_entries, "V3: 1st Green Candle in Dip")
        ]:
            res = simulate_entry_signals(elist, lbl, sl_pips=test_sl, tp_pips=120.0)
            if res:
                print(f"{lbl:<38} | {res['trades']:<6d} | {res['win_rate']:>5.1f}% | {res['net_pnl']:>+8.1f}p | {res['profit_factor']:>12.2f} | {res['max_dd']:>7.1f}p | {res['avg_pnl']:>+6.1f}p")

if __name__ == "__main__":
    run_reversal_comparison()
