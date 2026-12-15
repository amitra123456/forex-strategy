"""
RESEARCH: Comprehensive Study of M3, SM1, and SM3 (Individual & Combos)
Evaluates the impact of M3 (Macro Confluence), SM1 (Swing Reversal), and SM3 (Swing Macro)
both individually across their calibrated threshold distributions and in combinations with M1
over the 4-year out-of-sample backtest (2022 - 2026).
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import joblib
import pickle
import numpy as np
import pandas as pd
import lightgbm as lgb
import warnings
warnings.filterwarnings("ignore")

from research.usdjpy_mtf_trend_model import build_mtf_features
from research.usdjpy_dual_engine_system import SM3_FEATURES

def run_deep_overlay_study():
    print("=" * 115)
    print("🔬 COMPREHENSIVE STUDY: M3, SM1, AND SM3 OVERLAYS (INDIVIDUAL & COMBOS)")
    print("   Evaluating 4-Year Out-of-Sample Backtest (Oct 2022 - Oct 2026)")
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
    full_df["h4_dir"] = np.where(full_df["p_h4"] >= 0.50, "BULL", "BEAR")
    full_df["h1_dir"] = np.where(full_df["p_h1"] >= 0.50, "BULL", "BEAR")
    full_df["m15_dir"] = np.where(full_df["p_m15"] >= 0.50, "BULL", "BEAR")
    full_df["state_4way"] = full_df["d1_dir"] + "_" + full_df["h4_dir"] + "_" + full_df["h1_dir"] + "_" + full_df["m15_dir"]
    full_df["prev_state"] = full_df["state_4way"].shift(1)

    # -------------------------------------------------------------------------
    # LOAD ALL 4 LIVE MODELS & COMPUTE EXACT PROBABILITIES
    # -------------------------------------------------------------------------
    print("\n[Phase 2] Loading M1, M3, SM1, SM3 Models and Generating Prediction Vectors...")
    m1_dict = joblib.load("models/live/USDJPY_M1.joblib")
    m3_dict = joblib.load("models/live/USDJPY_M3.joblib")
    sm1_long = joblib.load("models/live/USDJPY_SM1_LONG.pkl")
    sm3_model = joblib.load("models/live/USDJPY_SM3.pkl")

    with open("models/live/USDJPY_SM1_config.pkl", "rb") as f:
        sm1_cfg = pickle.load(f)

    # Predictions
    full_df["p_m1"] = m1_dict["model"].predict_proba(full_df[m1_dict["feature_cols"]].values)[:, 1]
    m3_in = full_df.copy(); m3_in["trade_direction"] = 1
    full_df["p_m3"] = m3_dict["model"].predict_proba(m3_in[m3_dict["feature_cols"]].values)[:, 1]
    full_df["p_sm1"] = sm1_long.predict_proba(full_df[sm1_cfg["features"]].values)[:, 1]
    full_df["p_sm3"] = sm3_model.predict_proba(full_df[SM3_FEATURES].values)[:, 1]

    # Session Shields
    full_df["hour"] = full_df["time"].dt.hour
    full_df["minute"] = full_df["time"].dt.minute
    full_df["weekday"] = full_df["time"].dt.weekday
    full_df["shield_london_fix"] = (full_df["hour"] == 14) | (full_df["hour"] == 15) | ((full_df["hour"] == 16) & (full_df["minute"] < 45))
    full_df["shield_friday"] = (full_df["weekday"] == 4) & (full_df["hour"] >= 12)

    N = len(full_df)
    opens = full_df["open"].values; highs = full_df["high"].values; lows = full_df["low"].values; closes = full_df["close"].values
    prev_states = full_df["prev_state"].values; states = full_df["state_4way"].values

    combos = [
        ("Combo 1", "BULL_BULL_BULL_BEAR", "BULL_BULL_BULL_BULL"),
        ("Combo 2", "BULL_BULL_BEAR_BEAR", "BULL_BULL_BEAR_BULL")
    ]
    raw_signals = []
    for combo_name, from_st, to_st in combos:
        indices = [i for i in range(N - 1) if prev_states[i] == from_st and states[i] == to_st]
        for idx in indices:
            raw_signals.append((idx, combo_name))
    raw_signals = sorted(raw_signals, key=lambda x: x[0])

    def evaluate_filter_mask(mask, label, sl_pips=35.0, tp_pips=120.0, max_hold=96):
        trades = []
        last_exit_idx = -1
        for sig_idx, c_name in raw_signals:
            if sig_idx <= last_exit_idx: continue
            if not mask[sig_idx]: continue
            entry_idx = sig_idx + 1
            if entry_idx >= N: break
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
            trades.append({"pnl": pnl, "reason": reason})
            last_exit_idx = exit_idx
        if not trades: return None
        tdf = pd.DataFrame(trades)
        wins = tdf[tdf["pnl"] > 0]; losses = tdf[tdf["pnl"] < 0]
        tot_pnl = tdf["pnl"].sum(); wr = len(wins) / len(tdf) * 100
        gp = wins["pnl"].sum(); gl = abs(losses["pnl"].sum())
        pf = gp / gl if gl > 0 else np.nan
        equity = tdf["pnl"].cumsum()
        max_dd = (equity - equity.cummax()).min()
        return {
            "name": label,
            "trades": len(tdf),
            "wins": len(wins),
            "losses": len(losses),
            "win_rate": wr,
            "net_pnl": tot_pnl,
            "profit_factor": pf,
            "max_dd": max_dd,
            "avg_pnl": tot_pnl / len(tdf)
        }

    # Base Mask
    base_mask = np.ones(N, dtype=bool)

    # =========================================================================
    # PART 1: INDIVIDUAL STUDY OF M3, SM1, AND SM3
    # =========================================================================
    print("\n" + "=" * 115)
    print("📊 PART 1: INDIVIDUAL MODEL OVERLAYS (M3, SM1, SM3)")
    print("=" * 115)
    print(f"{'Overlay Gate Tested':<48} | {'Trades':<6} | {'Win%':<7} | {'Net Pips':<11} | {'Profit Factor':<14} | {'Max DD':<9} | {'Avg PnL/Tr'}")
    print("-" * 115)

    res_base = evaluate_filter_mask(base_mask, "Baseline (No Overlays)")
    print(f"{'0. Baseline (No Overlays)':<48} | {res_base['trades']:<6d} | {res_base['win_rate']:>5.1f}% | {res_base['net_pnl']:>+9.1f}p | {res_base['profit_factor']:>13.2f} | {res_base['max_dd']:>7.1f}p | {res_base['avg_pnl']:>+6.1f}p")

    # M3 Threshold Sweep
    print("\n--- Model 3 (Macro Yield/DXY Confluence Gate) ---")
    for thr in [0.70, 0.72, 0.75, 0.78, 0.80]:
        m = full_df["p_m3"].values >= thr
        res = evaluate_filter_mask(m, f"M3 Gate: P(M3) >= {thr:.2f}")
        if res:
            print(f"{f'M3 Gate (P(M3) >= {thr:.2f})':<48} | {res['trades']:<6d} | {res['win_rate']:>5.1f}% | {res['net_pnl']:>+9.1f}p | {res['profit_factor']:>13.2f} | {res['max_dd']:>7.1f}p | {res['avg_pnl']:>+6.1f}p")

    # SM1 Threshold Sweep
    print("\n--- Swing Model 1 (Price Action / Wick Rejection Gate) ---")
    for thr in [0.48, 0.50, 0.52, 0.55, 0.60]:
        m = full_df["p_sm1"].values >= thr
        res = evaluate_filter_mask(m, f"SM1 Gate: P(SM1) >= {thr:.2f}")
        if res:
            print(f"{f'SM1 Gate (P(SM1) >= {thr:.2f})':<48} | {res['trades']:<6d} | {res['win_rate']:>5.1f}% | {res['net_pnl']:>+9.1f}p | {res['profit_factor']:>13.2f} | {res['max_dd']:>7.1f}p | {res['avg_pnl']:>+6.1f}p")

    # SM3 Threshold Sweep
    print("\n--- Swing Model 3 (Macro Volatility / Regime Gate) ---")
    for thr in [0.85, 0.88, 0.90, 0.92, 0.95]:
        m = full_df["p_sm3"].values >= thr
        res = evaluate_filter_mask(m, f"SM3 Gate: P(SM3) >= {thr:.2f}")
        if res:
            print(f"{f'SM3 Gate (P(SM3) >= {thr:.2f})':<48} | {res['trades']:<6d} | {res['win_rate']:>5.1f}% | {res['net_pnl']:>+9.1f}p | {res['profit_factor']:>13.2f} | {res['max_dd']:>7.1f}p | {res['avg_pnl']:>+6.1f}p")

    # =========================================================================
    # PART 2: COMBINATION OVERLAYS (M1, M3, SM1, SM3 SYNERGY)
    # =========================================================================
    print("\n" + "=" * 115)
    print("🧩 PART 2: COMBINATION OVERLAYS (PAIRWISE & MULTI-MODEL STACKS)")
    print("=" * 115)
    print(f"{'Combination Tested':<48} | {'Trades':<6} | {'Win%':<7} | {'Net Pips':<11} | {'Profit Factor':<14} | {'Max DD':<9} | {'Avg PnL/Tr'}")
    print("-" * 115)

    combos_to_test = [
        ("Combo A: M1 >= 0.50 + M3 >= 0.72", (full_df["p_m1"].values >= 0.50) & (full_df["p_m3"].values >= 0.72)),
        ("Combo B: M1 >= 0.55 + M3 >= 0.72", (full_df["p_m1"].values >= 0.55) & (full_df["p_m3"].values >= 0.72)),
        ("Combo C: M1 >= 0.55 + SM1 >= 0.50", (full_df["p_m1"].values >= 0.55) & (full_df["p_sm1"].values >= 0.50)),
        ("Combo D: M1 >= 0.55 + SM3 >= 0.90", (full_df["p_m1"].values >= 0.55) & (full_df["p_sm3"].values >= 0.90)),
        ("Combo E: SM1 >= 0.50 + SM3 >= 0.90 (Pure Swing)", (full_df["p_sm1"].values >= 0.50) & (full_df["p_sm3"].values >= 0.90)),
        ("Combo F: M1 >= 0.50 + M3 >= 0.72 + SM1 >= 0.50", (full_df["p_m1"].values >= 0.50) & (full_df["p_m3"].values >= 0.72) & (full_df["p_sm1"].values >= 0.50)),
        ("Combo G: M1 >= 0.55 + M3 >= 0.72 + Shields", (full_df["p_m1"].values >= 0.55) & (full_df["p_m3"].values >= 0.72) & (~full_df["shield_london_fix"].values) & (~full_df["shield_friday"].values)),
        ("Combo H: M1 >= 0.55 + SM1 >= 0.50 + Shields", (full_df["p_m1"].values >= 0.55) & (full_df["p_sm1"].values >= 0.50) & (~full_df["shield_london_fix"].values) & (~full_df["shield_friday"].values)),
        ("Combo I: Quad Stack (M1+M3+SM1+SM3) + Shields", (full_df["p_m1"].values >= 0.55) & (full_df["p_m3"].values >= 0.72) & (full_df["p_sm1"].values >= 0.50) & (full_df["p_sm3"].values >= 0.90) & (~full_df["shield_london_fix"].values) & (~full_df["shield_friday"].values)),
    ]

    for lbl, msk in combos_to_test:
        res = evaluate_filter_mask(msk, lbl)
        if res:
            print(f"{lbl:<48} | {res['trades']:<6d} | {res['win_rate']:>5.1f}% | {res['net_pnl']:>+9.1f}p | {res['profit_factor']:>13.2f} | {res['max_dd']:>7.1f}p | {res['avg_pnl']:>+6.1f}p")

if __name__ == "__main__":
    run_deep_overlay_study()
