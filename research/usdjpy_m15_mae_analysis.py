"""
RESEARCH PROJECT: USD/JPY M15 Maximum Adverse Excursion (MAE) & Stop-Loss Calibration
Analyzes how many pips trades go against entry for Cases 1, 2, 3, 4:
  Case 1: BULL_BULL_BEAR_BULL (The Turnaround)
  Case 2: BULL_BULL_BEAR_BEAR (The Deep Dip)
  Case 3: BULL_BULL_BULL_BEAR (The Shallow Trend Dip)
  Case 4: BULL_BULL_BULL_BULL (Quad Bull Momentum)

Calculates:
  1. Full MAE Distribution (Min, 25%, Median, 75%, 85%, 90%, 95%, Max Adverse Pips)
  2. MAE specifically for WINNING trades (how much drawdown before reaching TP)
  3. SL Sweep from 10 to 60 pips to find the mathematically optimal SL maximizing return.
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

def run_mae_analysis():
    print("=" * 115)
    print("🔍 RESEARCH: MAXIMUM ADVERSE EXCURSION (MAE) & STOP-LOSS SWEET SPOT ANALYSIS")
    print("   Evaluating Exact Pips Gone Against Trade Across 1-Year Holdout (Oct 1, 2025 - Oct 1, 2026)")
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

    cases = {
        "Case 1 (Turnaround)": "BULL_BULL_BEAR_BULL",
        "Case 2 (Deep Dip)": "BULL_BULL_BEAR_BEAR",
        "Case 3 (Trend Dip)": "BULL_BULL_BULL_BEAR",
        "Case 4 (Quad Bull)": "BULL_BULL_BULL_BULL",
    }

    N = len(test_df)
    highs = test_df["high"].values
    lows = test_df["low"].values
    opens = test_df["open"].values
    closes = test_df["close"].values
    states = test_df["state_4way"].values
    prev_states = test_df["prev_state"].values
    atrs = test_df["atr_pips"].values

    print("\n" + "=" * 115)
    print("📊 1. MAXIMUM ADVERSE EXCURSION (MAE) DISTRIBUTION PER CASE")
    print("   How many pips did trades go AGAINST entry before trade resolution (24h / 96 bars)?")
    print("=" * 115)

    all_case_mae = {}

    for c_name, st_code in cases.items():
        trade_maes_all = []
        trade_maes_winners = []
        trade_mfes = []
        trade_pnls_24h = []

        # Find every signal entry
        for i in range(N - 97):
            if states[i] == st_code and prev_states[i] != st_code:
                entry_idx = i + 1
                entry_p = opens[entry_idx]

                # Look forward 96 bars (24 hours)
                window_lows = lows[entry_idx:entry_idx + 96]
                window_highs = highs[entry_idx:entry_idx + 96]
                exit_p = closes[entry_idx + 95]

                # MAE is max distance below entry in pips: (entry - min_low) * 100
                min_low = np.min(window_lows)
                max_high = np.max(window_highs)

                mae_pips = max(0.0, (entry_p - min_low) * 100.0)
                mfe_pips = max(0.0, (max_high - entry_p) * 100.0)
                pnl_24h = (exit_p - entry_p) * 100.0

                trade_maes_all.append(mae_pips)
                trade_mfes.append(mfe_pips)
                trade_pnls_24h.append(pnl_24h)

                # If trade reached at least +40 pips profit (winning run)
                if mfe_pips >= 40.0 and pnl_24h > 0:
                    trade_maes_winners.append(mae_pips)

        maes_all = np.array(trade_maes_all)
        maes_win = np.array(trade_maes_winners) if trade_maes_winners else np.array([0])

        all_case_mae[st_code] = {
            "all": maes_all,
            "winners": maes_win,
            "mfe": np.array(trade_mfes)
        }

        print(f"\n--- {c_name.upper()} ({st_code}) ---")
        print(f"Total Signal Entries: {len(maes_all)}")
        print(f"  • ALL TRADES Drawdown (MAE) Distribution:")
        print(f"     Min Adverse : {np.min(maes_all):.1f} pips")
        print(f"     25th %-ile  : {np.percentile(maes_all, 25):.1f} pips")
        print(f"     50th (Med)  : {np.median(maes_all):.1f} pips")
        print(f"     75th %-ile  : {np.percentile(maes_all, 75):.1f} pips")
        print(f"     85th %-ile  : {np.percentile(maes_all, 85):.1f} pips")
        print(f"     90th %-ile  : {np.percentile(maes_all, 90):.1f} pips")
        print(f"     95th %-ile  : {np.percentile(maes_all, 95):.1f} pips")
        print(f"     MAX Adverse : {np.max(maes_all):.1f} pips")

        print(f"  • WINNING TRADES Drawdown (MAE before hitting profit):")
        print(f"     Median Adverse : {np.median(maes_win):.1f} pips")
        print(f"     75th %-ile     : {np.percentile(maes_win, 75):.1f} pips")
        print(f"     85th %-ile     : {np.percentile(maes_win, 85):.1f} pips")
        print(f"     90th %-ile     : {np.percentile(maes_win, 90):.1f} pips")
        print(f"     Max Drawdown of a Winner: {np.max(maes_win):.1f} pips")

    # -------------------------------------------------------------------------
    # PART 2: FINE-GRAINED STOP LOSS SWEEP (FINDING THE EXACT OPTIMAL SL)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 115)
    print("🎯 2. STOP-LOSS SENSITIVITY SWEEP (10 TO 50 PIPS) TO MAXIMIZE RETURN")
    print("   Testing TP = 120 pips across each SL to see exact trade survival & Net Return")
    print("=" * 115)

    sl_sweep = [10, 15, 20, 25, 30, 32, 35, 38, 40, 45, 50, 60]

    for c_name, st_code in cases.items():
        print(f"\n{'='*80}")
        print(f"📈 SL SWEEP FOR: {c_name} (TP = 120 pips)")
        print(f"{'='*80}")
        print(f"{'SL (pips)':<9} | {'Trades':<7} | {'Win%':<7} | {'Net Pips':<10} | {'Profit Factor':<14} | {'Max DD':<9} | {'Survival %':<11} | {'Avg PnL/Tr'}")
        print("-" * 95)

        for sl_pips in sl_sweep:
            trades = []
            i = 0
            while i < N - 1:
                if states[i] == st_code and prev_states[i] != st_code:
                    entry_idx = i + 1
                    if entry_idx >= N: break
                    entry_p = opens[entry_idx]
                    sl_p = entry_p - (sl_pips / 100.0)
                    tp_p = entry_p + (120.0 / 100.0)

                    exit_p = None
                    reason = None
                    exit_idx = None

                    for j in range(entry_idx, min(entry_idx + 96, N)):
                        h = highs[j]
                        l = lows[j]
                        if l <= sl_p and h >= tp_p:
                            exit_p = sl_p; reason = "SL"; exit_idx = j; break
                        elif l <= sl_p:
                            exit_p = sl_p; reason = "SL"; exit_idx = j; break
                        elif h >= tp_p:
                            exit_p = tp_p; reason = "TP"; exit_idx = j; break

                    if exit_p is None:
                        exit_idx = min(entry_idx + 95, N - 1)
                        exit_p = closes[exit_idx]
                        reason = "EXPIRY"

                    pnl = (exit_p - entry_p) * 100.0
                    trades.append({"pnl": pnl, "reason": reason})
                    i = exit_idx + 1
                else:
                    i += 1

            if not trades: continue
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
            survival = (tdf["reason"] != "SL").mean() * 100

            print(f"{sl_pips:<9d} | {len(tdf):<7d} | {wr:>5.1f}% | {tot_pnl:>+8.1f}p | {pf:>13.2f} | {max_dd:>7.1f}p | {survival:>9.1f}% | {tot_pnl/len(tdf):>+6.1f}p")

if __name__ == "__main__":
    run_mae_analysis()
