"""
Simulate Portfolio of Cases 1, 2, 3, 4 with their optimal parameters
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

def run_portfolio():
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

    # Let's test a portfolio backtest with individual positions per state
    # Case parameters:
    config = {
        "BULL_BULL_BEAR_BULL": {"sl_atr": 2.0, "tp_atr": 5.0, "sl_pip": 35, "tp_pip": 120, "name": "Case 1 (Turnaround)"},
        "BULL_BULL_BEAR_BEAR": {"sl_atr": 2.5, "tp_atr": 6.0, "sl_pip": 35, "tp_pip": 120, "name": "Case 2 (Deep Dip)"},
        "BULL_BULL_BULL_BEAR": {"sl_atr": 2.5, "tp_atr": 5.0, "sl_pip": 30, "tp_pip": 120, "name": "Case 3 (Trend Dip)"},
        "BULL_BULL_BULL_BULL": {"sl_atr": 2.5, "tp_atr": 4.0, "sl_pip": 40, "tp_pip": 120, "name": "Case 4 (Quad Bull)"}
    }

    # Simulate Fixed-Pip portfolio (Option A: Max Return)
    # Allows 1 position per case concurrently (or 1 global position)
    for mode in ["ATR_Optimal", "Fixed_Pip_Optimal"]:
        print(f"\n==================================================")
        print(f"PORTFOLIO SIMULATION: {mode} (Independent Engines)")
        print(f"==================================================")
        all_trades = []
        for st_code, prm in config.items():
            sl_val = prm["sl_atr"] if mode == "ATR_Optimal" else prm["sl_pip"]
            tp_val = prm["tp_atr"] if mode == "ATR_Optimal" else prm["tp_pip"]
            sl_m = "atr" if mode == "ATR_Optimal" else "pips"
            tp_m = "atr" if mode == "ATR_Optimal" else "pips"

            # Run sim
            N = len(test_df)
            i = 0
            while i < N - 1:
                if test_df["state_4way"].iloc[i] == st_code and test_df["prev_state"].iloc[i] != st_code:
                    entry_idx = i + 1
                    if entry_idx >= N: break
                    entry_price = test_df["open"].iloc[entry_idx]
                    entry_atr = test_df["atr_pips"].iloc[i]
                    sl_dist = sl_val * entry_atr if sl_m == "atr" else sl_val
                    tp_dist = tp_val * entry_atr if tp_m == "atr" else tp_val
                    sl_p = entry_price - sl_dist / 100.0
                    tp_p = entry_price + tp_dist / 100.0
                    exit_p = None
                    exit_idx = None
                    reason = None
                    for j in range(entry_idx, min(entry_idx + 96, N)):
                        h = test_df["high"].iloc[j]
                        l = test_df["low"].iloc[j]
                        if l <= sl_p and h >= tp_p:
                            exit_p = sl_p; reason = "SL"; exit_idx = j; break
                        elif l <= sl_p:
                            exit_p = sl_p; reason = "SL"; exit_idx = j; break
                        elif h >= tp_p:
                            exit_p = tp_p; reason = "TP"; exit_idx = j; break
                    if exit_p is None:
                        exit_idx = min(entry_idx + 95, N - 1)
                        exit_p = test_df["close"].iloc[exit_idx]
                        reason = "EXPIRY"
                    pnl = (exit_p - entry_price) * 100.0
                    all_trades.append({
                        "case": prm["name"],
                        "entry_time": test_df["time"].iloc[entry_idx],
                        "exit_time": test_df["time"].iloc[exit_idx],
                        "pnl_pips": pnl,
                        "reason": reason
                    })
                    i = exit_idx + 1
                else:
                    i += 1

        tdf = pd.DataFrame(all_trades).sort_values("entry_time").reset_index(drop=True)
        wins = tdf[tdf["pnl_pips"] > 0]
        losses = tdf[tdf["pnl_pips"] < 0]
        tot_pnl = tdf["pnl_pips"].sum()
        wr = len(wins) / len(tdf) * 100.0
        gp = wins["pnl_pips"].sum()
        gl = abs(losses["pnl_pips"].sum())
        pf = gp / gl if gl > 0 else np.nan
        equity = tdf["pnl_pips"].cumsum()
        max_dd = (equity - equity.cummax()).min()

        print(f"Total Trades : {len(tdf)}")
        print(f"Win Rate     : {wr:.1f}%")
        print(f"Total Net PnL: {tot_pnl:+.1f} pips")
        print(f"Profit Factor: {pf:.2f}")
        print(f"Max Drawdown : {max_dd:.1f} pips")
        print("\nBreakdown by Case:")
        for c_name, grp in tdf.groupby("case"):
            c_pnl = grp["pnl_pips"].sum()
            c_wr = (grp["pnl_pips"] > 0).mean() * 100
            print(f"   • {c_name:<30}: {len(grp):>3d} trades | {c_wr:>5.1f}% Win | {c_pnl:>+8.1f} pips")

if __name__ == "__main__":
    run_portfolio()
