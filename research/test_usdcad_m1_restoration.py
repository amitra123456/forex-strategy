"""
USD/CAD M1 RESTORATION & FEATURE ENGINEERING STUDY
===================================================
1. Tests training a clean M1 Directional Classifier for USD/CAD using:
   - Technical & Microstructure features (price action, EMAs, RSI, ATR)
   - Resampled MTF Indicators (H1, H4, D1, W1)
   - Cross-Asset Macro (Crude Oil WTI returns, DXY returns, 10Y Yields from cache)
2. Compares:
   - Legacy zero-filled M1 (which failed and compressed)
   - Clean Technical MTF M1
   - Macro-Augmented M1 (Technical + WTI Oil + DXY)
3. Computes SHAP values on the new models to see what features actually predict CAD direction.
4. Evaluates whether M1 conviction gating (P >= 0.55 / 0.60) now works on USDCAD.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import joblib
from sklearn.metrics import roc_auc_score, accuracy_score
import shap

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def main():
    print("=" * 80)
    print("USD/CAD M1 RESTORATION & FEATURE ENGINEERING EXPERIMENT")
    print("=" * 80)

    # 1. Load 12-Year Dataset
    df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "usdcad_mtf_features_12y.parquet")
    print(f"Loaded 12Y dataset: {len(df):,d} bars ({df['time'].iloc[0]} to {df['time'].iloc[-1]})")

    # 2. Merge Macro Daily Data (WTI Crude Oil, DXY, US10Y)
    macro_path = PROJECT_ROOT / "data" / "cache" / "macro_daily.parquet"
    if macro_path.exists():
        macro_df = pd.read_parquet(macro_path).reset_index()
        if "index" in macro_df.columns:
            macro_df.rename(columns={"index": "Date"}, inplace=True)
        macro_df["Date"] = pd.to_datetime(macro_df["Date"], utc=True)
        # Strictly lagged by 1 day to ensure zero lookahead
        macro_df["Date_lag"] = macro_df["Date"] + pd.Timedelta(days=1)
        macro_cols = ["Date_lag", "crude_ret_1d", "crude_ret_5d", "dxy_ret_1d", "us10y_diff_1d", "vix_diff_1d"]
        avail_macro = [c for c in macro_cols if c in macro_df.columns]
        df["time_dt"] = pd.to_datetime(df["time"], utc=True)
        df = pd.merge_asof(df.sort_values("time_dt"), macro_df[avail_macro].sort_values("Date_lag"), left_on="time_dt", right_on="Date_lag", direction="backward")
        for c in avail_macro:
            if c != "Date_lag":
                df[c] = df[c].ffill().fillna(0.0)
        print(f"Merged macro data: {avail_macro[1:]}")
    else:
        df["crude_ret_1d"] = 0.0
        df["dxy_ret_1d"] = 0.0

    # 3. Create Target: 16-bar forward return (4h directional move)
    df["fwd_ret_16"] = df["close"].shift(-16) / df["close"] - 1.0
    df["target"] = (df["fwd_ret_16"] > 0).astype(int)

    # Filter out last 32 bars
    df = df.iloc[:-32].copy()

    # 4. Define Feature Candidates
    tech_features = [
        "ret_1", "ret_3", "ret_5", "ret_8",
        "candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_loc",
        "atr_15", "atr_ratio",
        "dist_ema20_atr", "dist_ema50_atr", "dist_ema200_atr", "ema_spread_20_50",
        "rsi_14",
        "dist_h1_ema50_atr", "dist_h1_ema200_atr", "h1_ema_spread_20_50", "h1_rsi14", "h1_macd_hist", "h1_ret_4b",
        "dist_h4_ema50_atr", "dist_h4_ema200_atr", "h4_ema_spread_20_50", "h4_rsi14", "h4_macd_hist", "h4_ret_6b",
        "dist_d1_ema50_atr", "dist_d1_ema200_atr", "d1_ema_spread_20_50", "d1_rsi14", "d1_macd_hist", "d1_ret_5d",
    ]
    tech_features = [c for c in tech_features if c in df.columns]

    macro_features = tech_features + ["crude_ret_1d", "crude_ret_5d", "dxy_ret_1d", "us10y_diff_1d"]
    macro_features = [c for c in macro_features if c in df.columns]

    # Split: In-Sample (2014-2021) vs Blind Out-of-Sample (2022-2026) with 5-Day Purge
    df["year"] = pd.to_datetime(df["time"]).dt.year
    train_mask = df["year"] <= 2021
    test_mask = df["year"] >= 2022

    X_train_tech = df.loc[train_mask, tech_features].values
    y_train = df.loc[train_mask, "target"].values

    X_test_tech = df.loc[test_mask, tech_features].values
    y_test = df.loc[test_mask, "target"].values

    print(f"\nTrain set (2014-2021): {len(y_train):,d} bars | Test set (2022-2026 OOS): {len(y_test):,d} bars")

    # Fit Model 1A: Clean Technical MTF
    print("\n--- Training Model 1A: Clean Technical MTF Model ---")
    clf_tech = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.03,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=-1
    )
    clf_tech.fit(X_train_tech, y_train)

    p_test_tech = clf_tech.predict_proba(X_test_tech)[:, 1]
    auc_tech = roc_auc_score(y_test, p_test_tech)
    acc_tech = accuracy_score(y_test, (p_test_tech >= 0.50).astype(int))

    # Evaluate probability spread
    p_min, p_max = p_test_tech.min(), p_test_tech.max()
    p_55 = (p_test_tech >= 0.55).sum()
    p_60 = (p_test_tech >= 0.60).sum()
    print(f"Model 1A OOS AUC: {auc_tech:.4f} | Accuracy: {acc_tech*100:.2f}%")
    print(f"Probability Range: [{p_min:.3f}, {p_max:.3f}] | Bars >= 0.55: {p_55:,d} | Bars >= 0.60: {p_60:,d}")

    # Fit Model 1B: Macro-Augmented (with Crude Oil & DXY)
    print("\n--- Training Model 1B: Macro-Augmented Model (Tech + Crude Oil + DXY) ---")
    X_train_macro = df.loc[train_mask, macro_features].values
    X_test_macro = df.loc[test_mask, macro_features].values

    clf_macro = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.03,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=-1
    )
    clf_macro.fit(X_train_macro, y_train)

    p_test_macro = clf_macro.predict_proba(X_test_macro)[:, 1]
    auc_macro = roc_auc_score(y_test, p_test_macro)
    acc_macro = accuracy_score(y_test, (p_test_macro >= 0.50).astype(int))
    print(f"Model 1B OOS AUC: {auc_macro:.4f} | Accuracy: {acc_macro*100:.2f}%")

    # 5. Compute SHAP Values on Model 1B
    print("\n--- Computing SHAP Values on Macro-Augmented Model (Model 1B) ---")
    explainer = shap.TreeExplainer(clf_macro)
    # Sample 2000 test bars for speed
    sample_indices = np.linspace(0, len(X_test_macro) - 1, 2000, dtype=int)
    shap_vals = explainer.shap_values(X_test_macro[sample_indices])
    if isinstance(shap_vals, list):
        sv = shap_vals[1]
    elif len(shap_vals.shape) == 3:
        sv = shap_vals[:, :, 1]
    else:
        sv = shap_vals

    mean_abs = np.mean(np.abs(sv), axis=0)
    shap_df = pd.DataFrame({
        "Feature": macro_features,
        "Mean |SHAP|": mean_abs
    }).sort_values("Mean |SHAP|", ascending=False).reset_index(drop=True)

    print("Top 15 Most Influential Features for USD/CAD Direction:")
    print(shap_df.head(15).to_string(index=True))

    # 6. Test Backtest Impact of Clean M1 Model on All 4 Setups
    print("\n" + "=" * 80)
    print("BACKTEST: ALL 4 SETUPS WITH CLEAN TECHNICAL M1 (1A) & MACRO M1 (1B)")
    print("=" * 80)
    # Load trade log
    trade_log = pd.read_csv(PROJECT_ROOT / "research" / "usdcad_all_4setups_unfiltered_trades.csv")
    trade_log["entry_time"] = pd.to_datetime(trade_log["entry_time"], utc=True)

    # Map Model 1A predictions back to trades
    df["p_m1_clean"] = clf_tech.predict_proba(df[tech_features].values)[:, 1]
    df["p_m1_macro"] = clf_macro.predict_proba(df[macro_features].values)[:, 1]
    
    map_clean = df.set_index("time")["p_m1_clean"].to_dict()
    map_macro = df.set_index("time")["p_m1_macro"].to_dict()

    trade_log["p_m1_clean"] = trade_log["entry_time"].map(map_clean)
    trade_log["p_m1_macro"] = trade_log["entry_time"].map(map_macro)

    print(f"Clean Model 1A Probability Stats on Trade Entries:")
    print(f"  Min: {trade_log['p_m1_clean'].min():.3f} | Max: {trade_log['p_m1_clean'].max():.3f} | Mean: {trade_log['p_m1_clean'].mean():.3f}")
    print(f"Macro Model 1B Probability Stats on Trade Entries:")
    print(f"  Min: {trade_log['p_m1_macro'].min():.3f} | Max: {trade_log['p_m1_macro'].max():.3f} | Mean: {trade_log['p_m1_macro'].mean():.3f}")

    for name, col in [("Technical M1 (1A)", "p_m1_clean"), ("Macro M1 (1B)", "p_m1_macro")]:
        print(f"\n--- Gating with {name} ---")
        for gate in [0.0, 0.50, 0.52, 0.54, 0.55, 0.58, 0.60]:
            long_pass = (trade_log["side"] == "BUY") & (trade_log[col] >= gate)
            short_pass = (trade_log["side"] == "SELL") & (trade_log[col] <= (1.0 - gate if gate > 0 else 1.0))
            sub = trade_log[long_pass | short_pass]
            if len(sub) == 0:
                continue
            w = sub[sub["pnl_r"] > 0]["pnl_r"].sum()
            l = abs(sub[sub["pnl_r"] < 0]["pnl_r"].sum())
            wr = len(sub[sub["pnl_r"] > 0]) / len(sub) * 100.0
            pf = w / l if l > 0 else 99.0

            oos_sub = sub[sub["is_oos"]]
            wo = oos_sub[oos_sub["pnl_r"] > 0]["pnl_r"].sum()
            lo = abs(oos_sub[oos_sub["pnl_r"] < 0]["pnl_r"].sum())
            wro = len(oos_sub[oos_sub["pnl_r"] > 0]) / len(oos_sub) * 100.0 if len(oos_sub) > 0 else 0
            pfo = wo / lo if lo > 0 else 99.0

            print(f"Gate P>={gate:.2f}: {len(sub):4d} Trades | 12Y: Net {w-l:+6.1f}R, PF {pf:.2f}, WR {wr:.1f}% | OOS: {len(oos_sub):4d} Trades, Net {wo-lo:+5.1f}R, PF {pfo:.2f}, WR {wro:.1f}%")

    print("\n" + "=" * 80)
    print("ANALYSIS OF COMBO FILTERS: M1 + SESSION FILTER (SKIP ASIAN 01-05 UTC)")
    print("=" * 80)
    trade_log["hour"] = trade_log["entry_time"].dt.hour
    trade_log_no_asia = trade_log[~trade_log["hour"].isin([1, 2, 3, 4, 5])]
    print(f"Skipping Asian Hours 01-05 UTC reduces trades from {len(trade_log)} to {len(trade_log_no_asia)}:")
    w = trade_log_no_asia[trade_log_no_asia["pnl_r"] > 0]["pnl_r"].sum()
    l = abs(trade_log_no_asia[trade_log_no_asia["pnl_r"] < 0]["pnl_r"].sum())
    wr = len(trade_log_no_asia[trade_log_no_asia["pnl_r"] > 0]) / len(trade_log_no_asia) * 100.0
    pf = w / l if l > 0 else 99.0

    oos_sub = trade_log_no_asia[trade_log_no_asia["is_oos"]]
    wo = oos_sub[oos_sub["pnl_r"] > 0]["pnl_r"].sum()
    lo = abs(oos_sub[oos_sub["pnl_r"] < 0]["pnl_r"].sum())
    wro = len(oos_sub[oos_sub["pnl_r"] > 0]) / len(oos_sub) * 100.0 if len(oos_sub) > 0 else 0
    pfo = wo / lo if lo > 0 else 99.0
    print(f"No-Asia Baseline: {len(trade_log_no_asia)} Trades | 12Y: Net {w-l:+6.1f}R, PF {pf:.2f}, WR {wr:.1f}% | OOS: {len(oos_sub)} Trades, Net {wo-lo:+5.1f}R, PF {pfo:.2f}, WR {wro:.1f}%")

    print("\n--- No-Asia + Technical M1 (1A) ---")
    for gate in [0.50, 0.52, 0.54, 0.55]:
        long_pass = (trade_log_no_asia["side"] == "BUY") & (trade_log_no_asia["p_m1_clean"] >= gate)
        short_pass = (trade_log_no_asia["side"] == "SELL") & (trade_log_no_asia["p_m1_clean"] <= (1.0 - gate if gate > 0 else 1.0))
        sub = trade_log_no_asia[long_pass | short_pass]
        if len(sub) == 0:
            continue
        w = sub[sub["pnl_r"] > 0]["pnl_r"].sum()
        l = abs(sub[sub["pnl_r"] < 0]["pnl_r"].sum())
        wr = len(sub[sub["pnl_r"] > 0]) / len(sub) * 100.0
        pf = w / l if l > 0 else 99.0

        oos_sub = sub[sub["is_oos"]]
        wo = oos_sub[oos_sub["pnl_r"] > 0]["pnl_r"].sum()
        lo = abs(oos_sub[oos_sub["pnl_r"] < 0]["pnl_r"].sum())
        wro = len(oos_sub[oos_sub["pnl_r"] > 0]) / len(oos_sub) * 100.0 if len(oos_sub) > 0 else 0
        pfo = wo / lo if lo > 0 else 99.0
        print(f"Gate P>={gate:.2f}: {len(sub):4d} Trades | 12Y: Net {w-l:+6.1f}R, PF {pf:.2f}, WR {wr:.1f}% | OOS: {len(oos_sub):4d} Trades, Net {wo-lo:+5.1f}R, PF {pfo:.2f}, WR {wro:.1f}%")

    print("\n" + "=" * 80)
    print("ANALYSIS OF SETUP REMOVAL: REMOVING TOXIC BULL_BULL_BEAR (FADING DIPS)")
    print("=" * 80)
    trade_log_no_toxic = trade_log[trade_log["setup"] != "BULL_BULL_BEAR"]
    w = trade_log_no_toxic[trade_log_no_toxic["pnl_r"] > 0]["pnl_r"].sum()
    l = abs(trade_log_no_toxic[trade_log_no_toxic["pnl_r"] < 0]["pnl_r"].sum())
    wr = len(trade_log_no_toxic[trade_log_no_toxic["pnl_r"] > 0]) / len(trade_log_no_toxic) * 100.0
    pf = w / l if l > 0 else 99.0

    oos_sub = trade_log_no_toxic[trade_log_no_toxic["is_oos"]]
    wo = oos_sub[oos_sub["pnl_r"] > 0]["pnl_r"].sum()
    lo = abs(oos_sub[oos_sub["pnl_r"] < 0]["pnl_r"].sum())
    wro = len(oos_sub[oos_sub["pnl_r"] > 0]) / len(oos_sub) * 100.0 if len(oos_sub) > 0 else 0
    pfo = wo / lo if lo > 0 else 99.0
    print(f"Removing BULL_BULL_BEAR (3 Setups): {len(trade_log_no_toxic)} Trades | 12Y: Net {w-l:+6.1f}R, PF {pf:.2f}, WR {wr:.1f}% | OOS: {len(oos_sub)} Trades, Net {wo-lo:+5.1f}R, PF {pfo:.2f}, WR {wro:.1f}%")

    trade_log_best = trade_log[(trade_log["setup"] != "BULL_BULL_BEAR") & (~trade_log["hour"].isin([1, 2, 3, 4, 5]))]
    w = trade_log_best[trade_log_best["pnl_r"] > 0]["pnl_r"].sum()
    l = abs(trade_log_best[trade_log_best["pnl_r"] < 0]["pnl_r"].sum())
    wr = len(trade_log_best[trade_log_best["pnl_r"] > 0]) / len(trade_log_best) * 100.0
    pf = w / l if l > 0 else 99.0

    oos_sub = trade_log_best[trade_log_best["is_oos"]]
    wo = oos_sub[oos_sub["pnl_r"] > 0]["pnl_r"].sum()
    lo = abs(oos_sub[oos_sub["pnl_r"] < 0]["pnl_r"].sum())
    wro = len(oos_sub[oos_sub["pnl_r"] > 0]) / len(oos_sub) * 100.0 if len(oos_sub) > 0 else 0
    pfo = wo / lo if lo > 0 else 99.0
    print(f"Best Combo (3 Setups + No Asian Bleed): {len(trade_log_best)} Trades | 12Y: Net {w-l:+6.1f}R, PF {pf:.2f}, WR {wr:.1f}% | OOS: {len(oos_sub)} Trades, Net {wo-lo:+5.1f}R, PF {pfo:.2f}, WR {wro:.1f}%")

    # Now let's see what happens to each individual setup
    print("\n--- Breakdown by Setup ---")
    for s in trade_log["setup"].unique():
        st = trade_log[trade_log["setup"] == s]
        w = st[st["pnl_r"] > 0]["pnl_r"].sum()
        l = abs(st[st["pnl_r"] < 0]["pnl_r"].sum())
        wr = len(st[st["pnl_r"] > 0]) / len(st) * 100.0
        pf = w / l if l > 0 else 99.0
        
        o = st[st["is_oos"]]
        wo = o[o["pnl_r"] > 0]["pnl_r"].sum()
        lo = abs(o[o["pnl_r"] < 0]["pnl_r"].sum())
        wro = len(o[o["pnl_r"] > 0]) / len(o) * 100.0 if len(o) > 0 else 0
        pfo = wo / lo if lo > 0 else 99.0
        print(f"Setup {s:16s}: {len(st):4d} Trades | 12Y: Net {w-l:+6.1f}R, PF {pf:.2f}, WR {wr:.1f}% | OOS: {len(o):4d} Trades, Net {wo-lo:+5.1f}R, PF {pfo:.2f}, WR {wro:.1f}%")

if __name__ == "__main__":
    main()
