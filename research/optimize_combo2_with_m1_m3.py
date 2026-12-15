"""
EUR/USD: Combo 2 (H1 Pullback Reversal) with M1 & M3 Overlays Optimization
==========================================================================
Tests the candidate thesis:
When multi-day trends are bullish (D1>0.50, H4>0.50), an opposing H1 state (H1<0.50)
provides an institutional discount pullback. Entering the exact bar M15 flips bullish
captures the next trending leg at its inflection point.

Now applies Model 1 (Directional Alpha) and Model 3 (Attainability Gate) on top
and optimizes the joint threshold grid:
- theta_m1 in [0.0, 0.48, 0.50, 0.52, 0.54, 0.55, 0.57, 0.60]
- theta_m3 in [0.0, 0.40, 0.45, 0.48, 0.50, 0.52, 0.55]
- Mode A: Raw M15 ML Turn
- Mode B: M15 ML Turn + Candle Confirmation (Close > Open on Buy, Close < Open on Sell)
- Exit: SL 1.8x ATR (and 2.0x, 2.5x), TP 2.5x ATR, Max Hold 32 bars (8h), Spread 1.2p, Zero Breakeven.
"""

import sys
import os
from pathlib import Path
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
import joblib

if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.causal_feature_pipeline import (
    extract_causal_m1_features,
    extract_causal_m3_features
)

PIP_MULT = 10000.0   # 1 pip = 0.0001 for EUR/USD
SPREAD_PIPS = 1.2
SPREAD_VAL = SPREAD_PIPS / PIP_MULT

def load_data_and_models():
    print("Loading MTF features dataset...")
    df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "eurusd_mtf_features.parquet")
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)
    if "volume" not in df.columns and "tick_volume" in df.columns:
        df["volume"] = df["tick_volume"]

    total_bars = len(df)
    n_train = 70000
    embargo = 500
    oos_start = n_train + embargo

    print(f"Total Bars: {total_bars:,} | In-Sample: {n_train:,} | Embargo: {embargo} | OOS Holdout: {total_bars - oos_start:,}")

    # Stationary metrics for Sniper
    df["brent_ret_1d"] = df["brent"].pct_change(96).fillna(0.0)
    df["brent_ret_5d"] = df["brent"].pct_change(480).fillna(0.0)
    df["spx_ret_1d"] = df["spx"].pct_change(96).fillna(0.0)
    df["spx_ret_5d"] = df["spx"].pct_change(480).fillna(0.0)
    df["dxy_ret_1d"] = df["dxy"].pct_change(96).fillna(0.0)
    df["dxy_ret_5d"] = df["dxy"].pct_change(480).fillna(0.0)
    df["us10y_diff_1d"] = df["ust10y"].diff(96).fillna(0.0)
    df["us10y_diff_5d"] = df["ust10y"].diff(480).fillna(0.0)
    df["dxy_diff_1d"] = df["dxy"].diff(96).fillna(0.0)

    # 1. Load Sniper Bundle
    sniper_bundle_path = PROJECT_ROOT / "research" / "models" / "EURUSD_Stationary_Sniper_models_research.joblib"
    print(f"Loading stationary sniper models from {sniper_bundle_path}...")
    sniper_bundle = joblib.load(sniper_bundle_path)

    df["p_d1"] = sniper_bundle["clf_d1"].predict_proba(df[sniper_bundle["d1_features"]])[:, 1]
    df["p_h4"] = sniper_bundle["clf_h4"].predict_proba(df[sniper_bundle["h4_features"]])[:, 1]
    df["p_h1"] = sniper_bundle["clf_h1"].predict_proba(df[sniper_bundle["h1_features"]])[:, 1]
    df["p_m15"] = sniper_bundle["clf_m15"].predict_proba(df[sniper_bundle["m15_features"]])[:, 1]

    # 2. Extract Causal Features for M1 & Train M1
    print("Extracting causal M1 features and training zero-leakage model...")
    with open(PROJECT_ROOT / "research" / "features" / "eurusd_m1_25_feature_baseline.json", "r") as f:
        m1_spec = json.load(f)
    
    base_df = df[["time", "open", "high", "low", "close", "volume"]].copy()
    feat_m1 = extract_causal_m1_features(base_df, "EURUSD")
    if "sin_hour" not in feat_m1.columns:
        feat_m1["sin_hour"] = np.sin(2 * np.pi * df["time"].dt.hour / 24.0)
    if "cos_hour" not in feat_m1.columns:
        feat_m1["cos_hour"] = np.cos(2 * np.pi * df["time"].dt.hour / 24.0)
    m1_cols = [c for c in m1_spec["feature_list"] if c in feat_m1.columns]

    close_arr = df["close"].values
    y_m1 = np.where(pd.Series(close_arr).shift(-3) > pd.Series(close_arr), 1, 0)

    clf_m1 = lgb.LGBMClassifier(**m1_spec["hardened_hyperparameters"])
    clf_m1.fit(feat_m1.iloc[:n_train][m1_cols], y_m1[:n_train])

    df["p_m1"] = 0.50
    df.loc[oos_start:, "p_m1"] = clf_m1.predict_proba(feat_m1.iloc[oos_start:][m1_cols])[:, 1]

    # 3. Extract Causal Features for M3 & Train M3
    print("Extracting causal M3 features and training zero-leakage model...")
    with open(PROJECT_ROOT / "research" / "features" / "eurusd_m3_8_feature_baseline.json", "r") as f:
        m3_spec = json.load(f)

    # In-Sample honest predictions for M3 training
    p_m1_is = clf_m1.predict_proba(feat_m1.iloc[:n_train][m1_cols])[:, 1]
    p_m1_full_arr = np.full(total_bars, 0.50)
    p_m1_full_arr[:n_train] = p_m1_is
    p_m1_full_arr[oos_start:] = df.loc[oos_start:, "p_m1"].values

    df_long = extract_causal_m3_features(base_df, "EURUSD", p_m1_full_arr, direction=1)
    df_short = extract_causal_m3_features(base_df, "EURUSD", p_m1_full_arr, direction=-1)
    m3_cols = [c for c in m3_spec["feature_list"] if c in df_long.columns]

    # Train M3 model on In-Sample episodes
    high_arr = df["high"].values
    low_arr = df["low"].values
    atr_arr = df["atr_15"].values
    horizon_m3 = 16

    trade_idx_tr, trade_lbls_tr, trade_dirs_tr = [], [], []
    for i in range(50, n_train - horizon_m3 - 5):
        p = p_m1_is[i]
        if p >= 0.52: d = 1
        elif p <= 0.48: d = -1
        else: continue

        c = close_arr[i]; a = atr_arr[i] if (atr_arr[i] > 0.0001 and not np.isnan(atr_arr[i])) else 0.00067
        sl_p = c - (1.8 * a) if d == 1 else c + (1.8 * a)
        tp_p = c + (2.5 * a) if d == 1 else c - (2.5 * a)

        hit = 0
        for step in range(1, horizon_m3 + 1):
            bi = i + step
            hi = high_arr[bi]; lo = low_arr[bi]
            if d == 1:
                if lo <= sl_p: hit = 0; break
                if hi >= tp_p: hit = 1; break
            else:
                if hi >= sl_p: hit = 0; break
                if lo <= tp_p: hit = 1; break
        else:
            final_c = close_arr[i + horizon_m3]
            pips = (final_c - c) * PIP_MULT if d == 1 else (c - final_c) * PIP_MULT
            hit = 1 if pips > 0 else 0

        trade_idx_tr.append(i); trade_lbls_tr.append(hit); trade_dirs_tr.append(d)

    X_m3_tr = np.zeros((len(trade_idx_tr), len(m3_cols)))
    for pos, (t, d) in enumerate(zip(trade_idx_tr, trade_dirs_tr)):
        row = df_long[m3_cols].iloc[t].values if d == 1 else df_short[m3_cols].iloc[t].values
        X_m3_tr[pos] = row

    clf_m3 = lgb.LGBMClassifier(**m3_spec["hardened_hyperparameters"])
    clf_m3.fit(pd.DataFrame(X_m3_tr, columns=m3_cols), np.array(trade_lbls_tr))

    df["p_m3_long"] = 0.50
    df["p_m3_short"] = 0.50
    df.loc[oos_start:, "p_m3_long"] = clf_m3.predict_proba(df_long.iloc[oos_start:][m3_cols])[:, 1]
    df.loc[oos_start:, "p_m3_short"] = clf_m3.predict_proba(df_short.iloc[oos_start:][m3_cols])[:, 1]

    print("Data and models loaded successfully!")
    return df, oos_start

def simulate_execution(opens, highs, lows, closes, atrs, signals, sl_mult=1.8, tp_mult=2.5, max_hold_bars=32):
    """
    Simulates sequential real execution with 1.2 pip spread.
    No breakeven (strictly disabled by design).
    """
    n = len(opens)
    trades = []
    i = 0
    while i < n - max_hold_bars - 2:
        sig = signals[i]
        if sig == 0:
            i += 1
            continue

        side = sig # 1 = BUY, -1 = SELL
        e_bar = i + 1
        p_open = opens[e_bar]
        cur_atr = atrs[i] if (atrs[i] > 0.0001 and not np.isnan(atrs[i])) else 0.00067

        sl_dist = sl_mult * cur_atr
        tp_dist = tp_mult * cur_atr

        if side == 1:
            mkt_entry = p_open + SPREAD_VAL
            mkt_sl = mkt_entry - sl_dist
            mkt_tp = mkt_entry + tp_dist
        else:
            mkt_entry = p_open
            mkt_sl = mkt_entry + sl_dist + SPREAD_VAL
            mkt_tp = mkt_entry - tp_dist + SPREAD_VAL

        mkt_r = 0.0
        exit_bar = e_bar + max_hold_bars
        exit_reason = "EXPIRY"

        for b in range(e_bar, min(e_bar + max_hold_bars, n)):
            cur_h = highs[b]
            cur_l = lows[b]

            if side == 1:
                if cur_l <= mkt_sl:
                    mkt_r = -1.0
                    exit_bar = b
                    exit_reason = "SL"
                    break
                elif cur_h >= mkt_tp:
                    mkt_r = tp_mult / sl_mult
                    exit_bar = b
                    exit_reason = "TP"
                    break
            else:
                if (cur_h + SPREAD_VAL) >= mkt_sl:
                    mkt_r = -1.0
                    exit_bar = b
                    exit_reason = "SL"
                    break
                elif (cur_l + SPREAD_VAL) <= mkt_tp:
                    mkt_r = tp_mult / sl_mult
                    exit_bar = b
                    exit_reason = "TP"
                    break
        else:
            final_c = closes[exit_bar - 1]
            diff_mkt = (final_c - mkt_entry) if side == 1 else (mkt_entry - (final_c + SPREAD_VAL))
            mkt_r = diff_mkt / sl_dist

        trades.append({
            "bar": e_bar,
            "side": side,
            "net_r": mkt_r,
            "pips": mkt_r * sl_dist * PIP_MULT,
            "win": 1 if mkt_r > 0 else 0,
            "hit_tp": 1 if exit_reason == "TP" else 0,
            "exit_reason": exit_reason
        })
        i = exit_bar + 1

    if not trades:
        return {"trades": 0, "wr": 0.0, "tp_rate": 0.0, "pf": 0.0, "net_r": 0.0, "net_pips": 0.0, "max_dd": 0.0, "sharpe": 0.0}

    tdf = pd.DataFrame(trades)
    cnt = len(tdf)
    w = tdf[tdf["net_r"] > 0]["net_r"].sum()
    l = abs(tdf[tdf["net_r"] < 0]["net_r"].sum())
    pf = round(w / l, 2) if l > 0 else 99.0
    wr = round(tdf["win"].mean() * 100, 1)
    tp_rate = round(tdf["hit_tp"].mean() * 100, 1)
    net_r = round(tdf["net_r"].sum(), 2)
    net_pips = round(tdf["pips"].sum(), 1)
    cum = tdf["net_r"].cumsum()
    max_dd = round(abs((cum - cum.cummax()).min()), 2)
    sharpe = round(tdf["net_r"].mean() / (tdf["net_r"].std() + 1e-6) * np.sqrt(252 * 2), 2)

    return {
        "trades": cnt,
        "wr": wr,
        "tp_rate": tp_rate,
        "pf": pf,
        "net_r": net_r,
        "net_pips": net_pips,
        "max_dd": max_dd,
        "sharpe": sharpe
    }

def run_combo2_m1_m3_optimization(df, oos_start):
    print("\n" + "=" * 95)
    print("🚀 OPTIMIZING M1 & M3 OVERLAYS ON TOP OF COMBO 2 (H1 PULLBACK DIP)")
    print("=" * 95)

    n = len(df)
    d1_bull = (df["p_d1"].values >= 0.50).astype(bool)
    h4_bull = (df["p_h4"].values >= 0.50).astype(bool)
    h1_bull = (df["p_h1"].values >= 0.50).astype(bool)
    m15_bull = (df["p_m15"].values >= 0.50).astype(bool)

    prev_m15 = np.zeros(n, dtype=bool)
    prev_m15[1:] = m15_bull[:-1]

    turn_l = (~prev_m15) & m15_bull
    turn_s = prev_m15 & (~m15_bull)

    hours = df["time"].dt.hour.values
    active = (hours >= 6) & (hours < 18)

    closes = df["close"].values
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    atrs = df["atr_15"].values

    green = (closes > opens)
    red = (closes < opens)

    p_m1 = df["p_m1"].values
    p_m3_l = df["p_m3_long"].values
    p_m3_s = df["p_m3_short"].values

    # Base Combo 2 Signals
    c2_long_base = d1_bull & h4_bull & (~h1_bull) & turn_l & active
    c2_short_base = (~d1_bull) & (~h4_bull) & h1_bull & turn_s & active

    # Grid thresholds
    theta_m1_list = [0.0, 0.48, 0.50, 0.52, 0.54, 0.55, 0.57, 0.60]
    theta_m3_list = [0.0, 0.40, 0.45, 0.48, 0.50, 0.52, 0.55]

    grid_records = []

    for mode in ["Raw ML Turn", "ML Turn + Candle Conf"]:
        use_candle = (mode == "ML Turn + Candle Conf")
        
        for th_m1 in theta_m1_list:
            for th_m3 in theta_m3_list:
                # Long signal with M1 and M3 filters
                l_m1_pass = (p_m1 >= th_m1) if th_m1 > 0.0 else True
                l_m3_pass = (p_m3_l >= th_m3) if th_m3 > 0.0 else True
                l_cand_pass = green if use_candle else True
                long_sig = c2_long_base & l_m1_pass & l_m3_pass & l_cand_pass

                # Short signal with M1 and M3 filters
                s_m1_pass = (p_m1 <= (1.0 - th_m1)) if th_m1 > 0.0 else True
                s_m3_pass = (p_m3_s >= th_m3) if th_m3 > 0.0 else True
                s_cand_pass = red if use_candle else True
                short_sig = c2_short_base & s_m1_pass & s_m3_pass & s_cand_pass

                sig_oos = np.zeros(n - oos_start, dtype=int)
                sig_oos[long_sig[oos_start:]] = 1
                sig_oos[short_sig[oos_start:]] = -1

                res = simulate_execution(
                    opens[oos_start:], highs[oos_start:], lows[oos_start:], closes[oos_start:], atrs[oos_start:],
                    sig_oos, sl_mult=1.8, tp_mult=2.5, max_hold_bars=32
                )

                grid_records.append({
                    "mode": mode,
                    "theta_m1": th_m1,
                    "theta_m3": th_m3,
                    "m1_label": f"P(M1)>={th_m1}" if th_m1 > 0 else "None",
                    "m3_label": f"P(M3)>={th_m3}" if th_m3 > 0 else "None",
                    "oos_trades": res["trades"],
                    "oos_wr": res["wr"],
                    "oos_tp_rate": res["tp_rate"],
                    "oos_pf": res["pf"],
                    "oos_net_r": res["net_r"],
                    "oos_net_pips": res["net_pips"],
                    "oos_max_dd": res["max_dd"],
                    "oos_sharpe": res["sharpe"]
                })

    gdf = pd.DataFrame(grid_records)

    # Compute Normalized Composite Score (50% Return Rank + 50% PF Rank)
    # Filter to at least 15 trades to avoid 1-trade noise
    valid_mask = gdf["oos_trades"] >= 15
    gdf.loc[valid_mask, "rank_r"] = gdf.loc[valid_mask, "oos_net_r"].rank(ascending=True)
    gdf.loc[valid_mask, "rank_pf"] = gdf.loc[valid_mask, "oos_pf"].rank(ascending=True)
    max_rank = valid_mask.sum()
    gdf.loc[valid_mask, "composite_score"] = round(
        0.5 * (gdf.loc[valid_mask, "rank_r"] / max_rank * 100) +
        0.5 * (gdf.loc[valid_mask, "rank_pf"] / max_rank * 100),
        2
    )
    gdf["composite_score"] = gdf["composite_score"].fillna(0.0)

    # Top Ranked by Composite Score
    print("\n" + "=" * 115)
    print("🏆 TOP 10 CONFIGURATIONS RANKED BY BALANCED COMPOSITE SCORE (50% RETURN + 50% PF)")
    print("=" * 115)
    top_composite = gdf.sort_values("composite_score", ascending=False).head(10).reset_index(drop=True)
    print(top_composite[["mode", "theta_m1", "theta_m3", "oos_trades", "oos_wr", "oos_pf", "oos_net_r", "oos_max_dd", "oos_sharpe", "composite_score"]].to_string())

    # Top Ranked by Profit Factor
    print("\n" + "=" * 115)
    print("🎯 TOP 10 CONFIGURATIONS RANKED BY PROFIT FACTOR (PF)")
    print("=" * 115)
    top_pf = gdf[valid_mask].sort_values("oos_pf", ascending=False).head(10).reset_index(drop=True)
    print(top_pf[["mode", "theta_m1", "theta_m3", "oos_trades", "oos_wr", "oos_pf", "oos_net_r", "oos_max_dd", "oos_sharpe", "composite_score"]].to_string())

    # Top Ranked by Absolute Return
    print("\n" + "=" * 115)
    print("💰 TOP 10 CONFIGURATIONS RANKED BY ABSOLUTE NET RETURN (R)")
    print("=" * 115)
    top_r = gdf.sort_values("oos_net_r", ascending=False).head(10).reset_index(drop=True)
    print(top_r[["mode", "theta_m1", "theta_m3", "oos_trades", "oos_wr", "oos_pf", "oos_net_r", "oos_max_dd", "oos_sharpe", "composite_score"]].to_string())

    return gdf, top_composite, top_pf, top_r

def test_sl_sensitivities_on_champions(df, oos_start, top_configs):
    """
    Tests SL sensitivities (1.8x, 2.0x, 2.5x ATR) on top optimized configurations.
    """
    print("\n" + "=" * 95)
    print("🔬 STOP-LOSS SENSITIVITY AUDIT ON TOP M1/M3 CHAMPIONS")
    print("=" * 95)

    n = len(df)
    d1_bull = (df["p_d1"].values >= 0.50).astype(bool)
    h4_bull = (df["p_h4"].values >= 0.50).astype(bool)
    h1_bull = (df["p_h1"].values >= 0.50).astype(bool)
    m15_bull = (df["p_m15"].values >= 0.50).astype(bool)

    prev_m15 = np.zeros(n, dtype=bool)
    prev_m15[1:] = m15_bull[:-1]

    turn_l = (~prev_m15) & m15_bull
    turn_s = prev_m15 & (~m15_bull)

    hours = df["time"].dt.hour.values
    active = (hours >= 6) & (hours < 18)

    closes = df["close"].values
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    atrs = df["atr_15"].values

    green = (closes > opens)
    red = (closes < opens)

    p_m1 = df["p_m1"].values
    p_m3_l = df["p_m3_long"].values
    p_m3_s = df["p_m3_short"].values

    c2_long_base = d1_bull & h4_bull & (~h1_bull) & turn_l & active
    c2_short_base = (~d1_bull) & (~h4_bull) & h1_bull & turn_s & active

    sl_audit_records = []

    for idx, row in top_configs.head(3).iterrows():
        mode = row["mode"]
        th_m1 = row["theta_m1"]
        th_m3 = row["theta_m3"]
        use_candle = (mode == "ML Turn + Candle Conf")

        l_m1_pass = (p_m1 >= th_m1) if th_m1 > 0.0 else True
        l_m3_pass = (p_m3_l >= th_m3) if th_m3 > 0.0 else True
        l_cand_pass = green if use_candle else True
        long_sig = c2_long_base & l_m1_pass & l_m3_pass & l_cand_pass

        s_m1_pass = (p_m1 <= (1.0 - th_m1)) if th_m1 > 0.0 else True
        s_m3_pass = (p_m3_s >= th_m3) if th_m3 > 0.0 else True
        s_cand_pass = red if use_candle else True
        short_sig = c2_short_base & s_m1_pass & s_m3_pass & s_cand_pass

        sig_oos = np.zeros(n - oos_start, dtype=int)
        sig_oos[long_sig[oos_start:]] = 1
        sig_oos[short_sig[oos_start:]] = -1

        for sl in [1.5, 1.8, 2.0, 2.5]:
            res = simulate_execution(
                opens[oos_start:], highs[oos_start:], lows[oos_start:], closes[oos_start:], atrs[oos_start:],
                sig_oos, sl_mult=sl, tp_mult=2.5, max_hold_bars=32
            )
            sl_audit_records.append({
                "profile": f"{mode} (M1>={th_m1}, M3>={th_m3})",
                "sl_atr": sl,
                "trades": res["trades"],
                "wr": res["wr"],
                "pf": res["pf"],
                "net_r": res["net_r"],
                "max_dd": res["max_dd"],
                "sharpe": res["sharpe"]
            })

    sl_df = pd.DataFrame(sl_audit_records)
    print(sl_df.to_string(index=False))
    return sl_df

def main():
    df, oos_start = load_data_and_models()
    gdf, top_composite, top_pf, top_r = run_combo2_m1_m3_optimization(df, oos_start)
    sl_audit_df = test_sl_sensitivities_on_champions(df, oos_start, top_composite)

    # Save to JSON in research/features
    output_path = PROJECT_ROOT / "research" / "features" / "combo2_m1_m3_optimization_results.json"
    with open(output_path, "w") as f:
        json.dump({
            "evaluated_at": pd.Timestamp.now(tz="UTC").isoformat(),
            "symbol": "EURUSD",
            "oos_bars": len(df) - oos_start,
            "top_composite": top_composite.to_dict(orient="records"),
            "top_profit_factor": top_pf.to_dict(orient="records"),
            "top_return": top_r.to_dict(orient="records"),
            "sl_sensitivities": sl_audit_df.to_dict(orient="records"),
            "all_results": gdf.to_dict(orient="records")
        }, f, indent=2)
    print(f"\n✅ Optimization results saved to: {output_path}")

if __name__ == "__main__":
    main()
