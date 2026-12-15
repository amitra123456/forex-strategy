"""
Analyze average pullback after entry across all 565 trades over the 4-year backtest
"""
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
import lightgbm as lgb
from research.usdjpy_mtf_trend_model import build_mtf_features

def run_pullback_audit():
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
        ("Year 1 (2022-2023)", "2022-10-01", "2023-10-01"),
        ("Year 2 (2023-2024)", "2023-10-01", "2024-10-01"),
        ("Year 3 (2024-2025)", "2024-10-01", "2025-10-01"),
        ("Year 4 (2025-2026)", "2025-10-01", "2026-10-01")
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
    full_df["h4_dir"] = np.where(full_df["p_h4"] >= 0.50, "BULL", "BEAR")
    full_df["h1_dir"] = np.where(full_df["p_h1"] >= 0.50, "BULL", "BEAR")
    full_df["m15_dir"] = np.where(full_df["p_m15"] >= 0.50, "BULL", "BEAR")
    full_df["state_4way"] = full_df["d1_dir"] + "_" + full_df["h4_dir"] + "_" + full_df["h1_dir"] + "_" + full_df["m15_dir"]
    full_df["prev_state"] = full_df["state_4way"].shift(1)

    N = len(full_df)
    opens = full_df["open"].values; highs = full_df["high"].values; lows = full_df["low"].values; closes = full_df["close"].values
    states = full_df["state_4way"].values; prev_states = full_df["prev_state"].values

    combos = [
        ("Combo 1 (Shallow Trend Dip)", "BULL_BULL_BULL_BEAR", "BULL_BULL_BULL_BULL"),
        ("Combo 2 (Deep H1 Dip)", "BULL_BULL_BEAR_BEAR", "BULL_BULL_BEAR_BULL")
    ]

    sl_pips = 35.0; tp_pips = 120.0; max_hold = 96
    all_trades = []

    for combo_name, from_st, to_st in combos:
        entry_indices = [i + 1 for i in range(N - 1) if prev_states[i] == from_st and states[i] == to_st]
        i = 0
        while i < len(entry_indices):
            entry_idx = entry_indices[i]
            if entry_idx >= N - 1: break
            entry_p = opens[entry_idx]
            sl_p = entry_p - (sl_pips / 100.0)
            tp_p = entry_p + (tp_pips / 100.0)
            exit_p = None; reason = None; exit_idx = None

            for j in range(entry_idx, min(entry_idx + max_hold, N)):
                h = highs[j]; l = lows[j]
                if l <= sl_p and h >= tp_p:
                    exit_p = sl_p; reason = "SL"; exit_idx = j; break
                elif l <= sl_p:
                    exit_p = sl_p; reason = "SL"; exit_idx = j; break
                elif h >= tp_p:
                    exit_p = tp_p; reason = "TP"; exit_idx = j; break

            if exit_p is None:
                exit_idx = min(entry_idx + max_hold - 1, N - 1)
                exit_p = closes[exit_idx]; reason = "EXPIRY"

            pnl = (exit_p - entry_p) * 100.0
            trade_lows = lows[entry_idx:exit_idx+1]
            pullback_pips = max(0.0, (entry_p - np.min(trade_lows)) * 100.0)
            bars_to_lowest = np.argmin(trade_lows)

            all_trades.append({
                "combo": combo_name,
                "pnl": pnl,
                "reason": reason,
                "pullback_pips": pullback_pips,
                "bars_to_lowest": bars_to_lowest,
                "duration_bars": exit_idx - entry_idx + 1
            })

            next_i = i + 1
            while next_i < len(entry_indices) and entry_indices[next_i] <= exit_idx:
                next_i += 1
            i = next_i

    tdf = pd.DataFrame(all_trades)
    wins = tdf[tdf["pnl"] > 0]
    losses = tdf[tdf["pnl"] < 0]

    print("=" * 80)
    print(f"TOTAL TRADES ANALYZED OVER 4 YEARS: {len(tdf)}")
    print("=" * 80)

    print("\n1. PULLBACK AFTER ENTRY (ALL 565 TRADES):")
    print(f"   • Mean (Average) Pullback : {tdf['pullback_pips'].mean():.2f} pips")
    print(f"   • Median (50th %-ile)     : {tdf['pullback_pips'].median():.2f} pips")
    print(f"   • 25th Percentile         : {np.percentile(tdf['pullback_pips'], 25):.2f} pips")
    print(f"   • 75th Percentile         : {np.percentile(tdf['pullback_pips'], 75):.2f} pips")
    print(f"   • Max Pullback            : {tdf['pullback_pips'].max():.2f} pips (Capped by 35p SL)")

    print("\n2. PULLBACK ON WINNING TRADES (211 WINS THAT HIT +120p TP):")
    print(f"   • Mean (Average) Pullback : {wins['pullback_pips'].mean():.2f} pips")
    print(f"   • Median (50th %-ile)     : {wins['pullback_pips'].median():.2f} pips")
    print(f"   • 25th Percentile         : {np.percentile(wins['pullback_pips'], 25):.2f} pips")
    print(f"   • 75th Percentile         : {np.percentile(wins['pullback_pips'], 75):.2f} pips")
    print(f"   • 90th Percentile         : {np.percentile(wins['pullback_pips'], 90):.2f} pips")
    print(f"   • Absolute Max Heat       : {wins['pullback_pips'].max():.2f} pips")
    print(f"   • Avg Time to Deepest Dip : {wins['bars_to_lowest'].mean():.1f} bars ({wins['bars_to_lowest'].mean()*15:.0f} minutes)")

    print("\n3. PULLBACK BY COMBO ENGINE (WINNERS ONLY):")
    for c_name, grp in wins.groupby("combo"):
        print(f"   • {c_name:<30}: Mean = {grp['pullback_pips'].mean():.2f} pips | Median = {grp['pullback_pips'].median():.2f} pips | 75% = {np.percentile(grp['pullback_pips'], 75):.2f} pips")

    print("\n4. PULLBACK ON LOSING TRADES (354 LOSSES):")
    print(f"   • Mean Pullback           : {losses['pullback_pips'].mean():.2f} pips (Full SL Hit)")
    print(f"   • Avg Time to SL Hit      : {losses['duration_bars'].mean():.1f} bars ({losses['duration_bars'].mean()*15:.0f} minutes)")

if __name__ == "__main__":
    run_pullback_audit()
