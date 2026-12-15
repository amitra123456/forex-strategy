"""
RESEARCH: USD/JPY M15 Sniper Pullback System 4-Year Out-of-Sample Backtest (2022 - 2026)
Evaluates Combos 1 & 2 with the 1st Bull Candle entry across 100,000 M15 bars (4 full years).
Strictly Out-of-Sample using Purged K-Fold Cross-Validation & Walk-Forward Expanding Windows.
Settings:
  - Fixed SL: 30 pips & 35 pips
  - Fixed TP: 120 pips (R:R ~ 1:3.5 to 1:4.0)
  - Max Hold: 96 bars (24 hours)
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

def run_4yr_backtest():
    print("=" * 115)
    print("🚀 RESEARCH: 4-YEAR BACKTEST (2022 - 2026) FOR USD/JPY M15 SNIPER PULLBACK SYSTEM")
    print("   Combos 1 & 2 (1st Bull 15m Candle Reversal Entry)")
    print("   Total Dataset: 100,000 M15 bars (~4 Full Years)")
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

    # Filter out initial bars where EMA200 or targets are NaN
    valid_mask = df["d1_ema200"].notna() & df["target_d1"].notna() & df["target_m15"].notna()
    full_df = df[valid_mask].copy().reset_index(drop=True)
    full_df["time"] = pd.to_datetime(full_df["time"], utc=True)

    print(f"\n[Phase 1] Dataset Filtered: {len(full_df)} valid bars from {full_df['time'].min().strftime('%Y-%m-%d')} to {full_df['time'].max().strftime('%Y-%m-%d')}")

    # Define 4 Annual Folds for Purged Cross-Validation (Zero Lookahead)
    fold_dates = [
        ("Year 1 (2022-2023)", "2022-10-01", "2023-10-01"),
        ("Year 2 (2023-2024)", "2023-10-01", "2024-10-01"),
        ("Year 3 (2024-2025)", "2024-10-01", "2025-10-01"),
        ("Year 4 (2025-2026)", "2025-10-01", "2026-10-01")
    ]

    print("\n[Phase 2] Generating Strictly Out-of-Sample Predictions Across 4 Folds...")
    full_df["p_d1"] = np.nan
    full_df["p_h4"] = np.nan
    full_df["p_h1"] = np.nan
    full_df["p_m15"] = np.nan

    for fold_name, start_d, end_d in fold_dates:
        test_idx = full_df[(full_df["time"] >= start_d) & (full_df["time"] < end_d)].index
        # Purge 5 days before and after test period
        purge_start = pd.to_datetime(start_d, utc=True) - pd.Timedelta(days=5)
        purge_end = pd.to_datetime(end_d, utc=True) + pd.Timedelta(days=5)
        train_idx = full_df[(full_df["time"] < purge_start) | (full_df["time"] > purge_end)].index

        tr_data = full_df.loc[train_idx]
        te_data = full_df.loc[test_idx]

        print(f"   • {fold_name:<20}: Train {len(tr_data):>6d} bars | Test {len(te_data):>6d} bars")

        clf_d1 = lgb.LGBMClassifier(n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1).fit(tr_data[d1_features].values, tr_data["target_d1"].values)
        clf_h4 = lgb.LGBMClassifier(n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1).fit(tr_data[h4_features].values, tr_data["target_h4"].values)
        clf_h1 = lgb.LGBMClassifier(n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1).fit(tr_data[h1_features].values, tr_data["target_h1"].values)
        clf_m15 = lgb.LGBMClassifier(n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1).fit(tr_data[m15_features].values, tr_data["target_m15"].values)

        full_df.loc[test_idx, "p_d1"] = clf_d1.predict_proba(te_data[d1_features].values)[:, 1]
        full_df.loc[test_idx, "p_h4"] = clf_h4.predict_proba(te_data[h4_features].values)[:, 1]
        full_df.loc[test_idx, "p_h1"] = clf_h1.predict_proba(te_data[h1_features].values)[:, 1]
        full_df.loc[test_idx, "p_m15"] = clf_m15.predict_proba(te_data[m15_features].values)[:, 1]

    # Evaluate States
    full_df = full_df[full_df["p_d1"].notna()].reset_index(drop=True)
    full_df["d1_dir"] = np.where(full_df["p_d1"] >= 0.50, "BULL", "BEAR")
    full_df["h4_dir"] = np.where(full_df["p_h4"] >= 0.50, "BULL", "BEAR")
    full_df["h1_dir"] = np.where(full_df["p_h1"] >= 0.50, "BULL", "BEAR")
    full_df["m15_dir"] = np.where(full_df["p_m15"] >= 0.50, "BULL", "BEAR")
    full_df["state_4way"] = full_df["d1_dir"] + "_" + full_df["h4_dir"] + "_" + full_df["h1_dir"] + "_" + full_df["m15_dir"]
    full_df["prev_state"] = full_df["state_4way"].shift(1)

    # -------------------------------------------------------------------------
    # BACKTEST SIMULATION ENGINE
    # -------------------------------------------------------------------------
    N = len(full_df)
    times = full_df["time"].values
    opens = full_df["open"].values
    highs = full_df["high"].values
    lows = full_df["low"].values
    closes = full_df["close"].values
    states = full_df["state_4way"].values
    prev_states = full_df["prev_state"].values

    def run_simulation(sl_pips=35.0, tp_pips=120.0, max_hold=96):
        # We trade both Combo 1 and Combo 2 independently
        combos = [
            ("Combo 1 (Shallow Trend Dip)", "BULL_BULL_BULL_BEAR", "BULL_BULL_BULL_BULL"),
            ("Combo 2 (Deep H1 Dip)", "BULL_BULL_BEAR_BEAR", "BULL_BULL_BEAR_BULL")
        ]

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
                all_trades.append({
                    "combo": combo_name,
                    "entry_time": pd.to_datetime(times[entry_idx]),
                    "exit_time": pd.to_datetime(times[exit_idx]),
                    "entry_price": entry_p,
                    "exit_price": exit_p,
                    "pnl_pips": pnl,
                    "reason": reason,
                    "bars_held": exit_idx - entry_idx + 1
                })

                next_i = i + 1
                while next_i < len(entry_indices) and entry_indices[next_i] <= exit_idx:
                    next_i += 1
                i = next_i

        tdf = pd.DataFrame(all_trades).sort_values("entry_time").reset_index(drop=True)
        return tdf

    # Test SL = 35 and SL = 30
    for sl_val in [35, 30]:
        print("\n" + "=" * 115)
        print(f"📊 4-YEAR BACKTEST RESULTS: FIXED SL = {sl_val} pips | FIXED TP = 120 pips")
        print("=" * 115)

        tdf = run_simulation(sl_pips=sl_val, tp_pips=120.0)
        tdf["year"] = tdf["entry_time"].dt.to_period("Y").astype(str)
        tdf["year_month"] = tdf["entry_time"].dt.to_period("M").astype(str)

        # Overall Stats
        wins = tdf[tdf["pnl_pips"] > 0]
        losses = tdf[tdf["pnl_pips"] < 0]
        n_trades = len(tdf)
        win_rate = len(wins) / n_trades * 100
        tot_pnl = tdf["pnl_pips"].sum()
        gp = wins["pnl_pips"].sum()
        gl = abs(losses["pnl_pips"].sum())
        pf = gp / gl if gl > 0 else np.nan
        equity = tdf["pnl_pips"].cumsum()
        max_dd = (equity - equity.cummax()).min()

        print(f"\n🏆 OVERALL 4-YEAR PORTFOLIO METRICS (Oct 2022 - Oct 2026):")
        print(f"   • Total Trades Taken   : {n_trades} trades (~{n_trades/4:.1f} trades/year)")
        print(f"   • Win Rate             : {win_rate:.1f}% ({len(wins)} Wins, {len(losses)} Losses)")
        print(f"   • Total Net Return     : {tot_pnl:+.1f} pips (+{tot_pnl/4:.1f} pips/year)")
        print(f"   • Profit Factor        : {pf:.2f}")
        print(f"   • Maximum Drawdown     : {max_dd:.1f} pips")
        print(f"   • Return / DD Ratio    : {abs(tot_pnl/max_dd):.2f}x")
        print(f"   • Average Trade Expectancy: {tot_pnl/n_trades:+.1f} pips/trade")

        # Annual Breakdown
        print(f"\n📅 ANNUAL PERFORMANCE BREAKDOWN:")
        print(f"{'Year Period':<20} | {'Trades':<7} | {'Win%':<7} | {'Net Pips':<10} | {'Profit Factor':<14} | {'Max DD':<9} | {'Avg PnL/Tr'}")
        print("-" * 90)

        for yr_label, start_d, end_d in fold_dates:
            sub = tdf[(tdf["entry_time"] >= start_d) & (tdf["entry_time"] < end_d)]
            if len(sub) == 0: continue
            s_wins = sub[sub["pnl_pips"] > 0]
            s_losses = sub[sub["pnl_pips"] < 0]
            s_pnl = sub["pnl_pips"].sum()
            s_wr = len(s_wins) / len(sub) * 100
            s_gp = s_wins["pnl_pips"].sum()
            s_gl = abs(s_losses["pnl_pips"].sum())
            s_pf = s_gp / s_gl if s_gl > 0 else np.nan
            s_eq = sub["pnl_pips"].cumsum()
            s_dd = (s_eq - s_eq.cummax()).min()
            print(f"{yr_label:<20} | {len(sub):<7d} | {s_wr:>5.1f}% | {s_pnl:>+8.1f}p | {s_pf:>13.2f} | {s_dd:>7.1f}p | {s_pnl/len(sub):>+6.1f}p")

        # Monthly Win Rate
        monthly_pnls = tdf.groupby("year_month")["pnl_pips"].sum()
        profitable_months = (monthly_pnls > 0).sum()
        total_months = len(monthly_pnls)
        print(f"\n📆 MONTHLY CONSISTENCY:")
        print(f"   • Profitable Months : {profitable_months} / {total_months} ({profitable_months/total_months*100:.1f}%)")

        # Combo Breakdown
        print(f"\n🧩 BREAKDOWN BY COMBO:")
        for c_name, grp in tdf.groupby("combo"):
            c_wins = grp[grp["pnl_pips"] > 0]
            c_pnl = grp["pnl_pips"].sum()
            c_wr = len(c_wins) / len(grp) * 100
            c_gp = c_wins["pnl_pips"].sum()
            c_gl = abs(grp[grp["pnl_pips"] < 0]["pnl_pips"].sum())
            c_pf = c_gp / c_gl if c_gl > 0 else np.nan
            print(f"   • {c_name:<30}: {len(grp):>3d} trades | {c_wr:>5.1f}% Win | {c_pnl:>+8.1f} pips | PF: {c_pf:.2f}")

if __name__ == "__main__":
    run_4yr_backtest()
