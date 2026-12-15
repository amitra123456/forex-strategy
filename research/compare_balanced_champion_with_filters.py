"""
Comparative Analysis: Balanced Champion Baseline vs. Forensic Protective Filters
================================================================================
Evaluates on 100% blind Out-of-Sample Holdout (29,900 M15 candles, Sep 2025 - Oct 2026):
Sequential single-position execution with dynamic ATR stops.

Test Cases:
1. Baseline: Balanced Champion (theta_m1 = 0.57, theta_m3 = 0.50)
2. Filter 1: Baseline + 200 EMA Anti-Stretch Cap (abs(dist_ema200_atr) <= 1.80)
3. Filter 2: Baseline + Sentiment Headwind Filter (sentiment_tailwind >= -0.30)
4. Combined: Baseline + 200 EMA Cap + Sentiment Filter
5. Full Shield: Combined + London Morning Sweep Pause (skip entry between 07:00 and 09:30 UTC)
"""

import sys
import os
from pathlib import Path
from datetime import datetime, timezone
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import KFold
import warnings
warnings.filterwarnings("ignore")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.pairs import get_pip_multiplier
from data.data_loader import compute_atr
from data.db_manager import get_pair_parameters
from research.causal_feature_pipeline import (
    extract_causal_m1_features,
    extract_causal_m3_features
)

def run_filter_comparison():
    print("=" * 85)
    print("🔬 COMPARATIVE BENCHMARK: BALANCED CHAMPION vs. FORENSIC FILTERS")
    print("=" * 85)

    symbol = "EURUSD"
    pip_mult = get_pip_multiplier(symbol)

    # 1. Load Data
    data_path = PROJECT_ROOT / "data" / "historical" / "EURUSD_M15.parquet"
    df = pd.read_parquet(data_path)
    if "time" not in df.columns: df["time"] = df.index
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)
    if "volume" not in df.columns and "tick_volume" in df.columns:
        df["volume"] = df["tick_volume"]

    total_bars = len(df)
    n_train = int(total_bars * 0.70)
    embargo = 100
    oos_start_idx = n_train + embargo

    # 2. Load Model Specifications
    with open(PROJECT_ROOT / "research" / "features" / "eurusd_m1_25_feature_baseline.json", "r") as f:
        m1_spec = json.load(f)
    m1_cols = m1_spec["feature_list"]

    with open(PROJECT_ROOT / "research" / "features" / "eurusd_m3_8_feature_baseline.json", "r") as f:
        m3_spec = json.load(f)
    m3_cols = m3_spec["feature_list"]

    # 3. Extract Causal Features
    feat_m1 = extract_causal_m1_features(df, symbol)
    if "sin_hour" not in feat_m1.columns:
        feat_m1["sin_hour"] = np.sin(2 * np.pi * df["time"].dt.hour / 24.0)
    if "cos_hour" not in feat_m1.columns:
        feat_m1["cos_hour"] = np.cos(2 * np.pi * df["time"].dt.hour / 24.0)
    avail_m1_cols = [c for c in m1_cols if c in feat_m1.columns]

    close_arr = df["close"].values
    high_arr = df["high"].values
    low_arr = df["low"].values
    y_m1 = np.where(pd.Series(close_arr).shift(-3) > pd.Series(close_arr), 1, 0)

    # 4. Train M1 on IS
    clf_m1 = lgb.LGBMClassifier(**m1_spec["hardened_hyperparameters"])
    clf_m1.fit(feat_m1.iloc[:n_train][avail_m1_cols], y_m1[:n_train])
    p_m1 = np.zeros(total_bars)
    p_m1[oos_start_idx:] = clf_m1.predict_proba(feat_m1.iloc[oos_start_idx:][avail_m1_cols])[:, 1]

    # 5. Extract M3
    df_long = extract_causal_m3_features(df, symbol, p_m1, direction=1)
    df_short = extract_causal_m3_features(df, symbol, p_m1, direction=-1)
    avail_m3_cols = [c for c in m3_cols if c in df_long.columns]

    db_p = get_pair_parameters(symbol)
    sl_atr_mult = float(db_p.get("sl_atr_mult", 2.3))
    sl_buffer = float(db_p.get("sl_buffer_pips", 1.5))
    tp_atr_mult = float(db_p.get("tp_atr_mult", 2.6))
    horizon_m3 = int(db_p.get("max_hold_bars", 16))
    atr_arr = compute_atr(df, pip_mult, 14).fillna(15.0).values

    # Train M3 using OOF M1 on IS
    kf = KFold(n_splits=5, shuffle=False)
    p_m1_is_oof = np.zeros(n_train)
    for fold, (trn_idx, val_idx) in enumerate(kf.split(range(n_train))):
        purge_len = 10
        val_start = val_idx[0]; val_end = val_idx[-1]
        clean_trn = trn_idx[(trn_idx < val_start - purge_len) | (trn_idx > val_end + purge_len)]
        clf_f = lgb.LGBMClassifier(**m1_spec["hardened_hyperparameters"])
        clf_f.fit(feat_m1.iloc[clean_trn][avail_m1_cols], y_m1[clean_trn])
        p_m1_is_oof[val_idx] = clf_f.predict_proba(feat_m1.iloc[val_idx][avail_m1_cols])[:, 1]

    trade_idx_tr, trade_lbls_tr, trade_dirs_tr = [], [], []
    for i in range(50, n_train - horizon_m3 - 5):
        p = p_m1_is_oof[i]
        if p >= 0.53: d = 1
        elif p <= 0.47: d = -1
        else: continue

        c = close_arr[i]; a = atr_arr[i]
        sl_pips = (a * sl_atr_mult) + sl_buffer
        tp_pips = a * tp_atr_mult
        sl_p = c - (sl_pips / pip_mult) if d == 1 else c + (sl_pips / pip_mult)
        tp_p = c + (tp_pips / pip_mult) if d == 1 else c - (tp_pips / pip_mult)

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
            pips = (final_c - c) * pip_mult if d == 1 else (c - final_c) * pip_mult
            hit = 1 if pips > 0 else 0

        trade_idx_tr.append(i); trade_lbls_tr.append(hit); trade_dirs_tr.append(d)

    X_m3_tr = np.zeros((len(trade_idx_tr), len(avail_m3_cols)))
    for pos, (t, d) in enumerate(zip(trade_idx_tr, trade_dirs_tr)):
        row = df_long[avail_m3_cols].iloc[t].values if d == 1 else df_short[avail_m3_cols].iloc[t].values
        X_m3_tr[pos] = row

    clf_m3 = lgb.LGBMClassifier(**m3_spec["hardened_hyperparameters"])
    clf_m3.fit(pd.DataFrame(X_m3_tr, columns=avail_m3_cols), np.array(trade_lbls_tr))

    p_m3_long = clf_m3.predict_proba(df_long.iloc[oos_start_idx:][avail_m3_cols])[:, 1]
    p_m3_short = clf_m3.predict_proba(df_short.iloc[oos_start_idx:][avail_m3_cols])[:, 1]

    p_m3_long_map = {oos_start_idx + idx: prob for idx, prob in enumerate(p_m3_long)}
    p_m3_short_map = {oos_start_idx + idx: prob for idx, prob in enumerate(p_m3_short)}

    # 6. Define Simulation Function for a Given Filter Set
    def simulate_strategy(filter_config):
        th_m1 = 0.57
        th_m3 = 0.50

        in_trade = False
        trade_dir = 0
        entry_price = 0.0
        sl_price = 0.0
        tp_price = 0.0
        entry_idx = 0
        bars_held = 0

        trade_records = []

        for i in range(oos_start_idx, total_bars - 1):
            if in_trade:
                bars_held = i - entry_idx
                hi = high_arr[i]; lo = low_arr[i]; cur_c = close_arr[i]
                exit_price = None

                if trade_dir == 1:
                    if lo <= sl_price: exit_price = sl_price
                    elif hi >= tp_price: exit_price = tp_price
                    elif bars_held >= horizon_m3: exit_price = cur_c
                else:
                    if hi >= sl_price: exit_price = sl_price
                    elif lo <= tp_price: exit_price = tp_price
                    elif bars_held >= horizon_m3: exit_price = cur_c

                if exit_price is not None:
                    pips = (exit_price - entry_price) * pip_mult if trade_dir == 1 else (entry_price - exit_price) * pip_mult
                    risk_pips = (atr_arr[entry_idx] * sl_atr_mult) + sl_buffer
                    trade_r = pips / risk_pips
                    trade_records.append({
                        "entry_idx": entry_idx,
                        "exit_idx": i,
                        "pips": pips,
                        "r": trade_r,
                        "won": 1 if trade_r > 0 else 0
                    })
                    in_trade = False

            if not in_trade:
                p1 = p_m1[i]
                cand_dir = 0
                if p1 >= th_m1:
                    p3 = p_m3_long_map.get(i, 0.50)
                    if p3 >= th_m3:
                        cand_dir = 1
                elif p1 <= (1.0 - th_m1):
                    p3 = p_m3_short_map.get(i, 0.50)
                    if p3 >= th_m3:
                        cand_dir = -1

                if cand_dir != 0:
                    # Apply Filter Checks
                    allow_trade = True

                    # Filter 1: 200 EMA Symmetrical Anti-Stretch Cap
                    if filter_config.get("apply_ema200_cap", False):
                        dist_ema200 = feat_m1.loc[i, "dist_ema200_atr"]
                        if abs(dist_ema200) > 1.80:
                            allow_trade = False

                    # Filter 1B: Asymmetric Counter-Trend 200 EMA Filter (Avoid buying falling knife / selling rising rocket)
                    if allow_trade and filter_config.get("apply_asymmetric_ema200", False):
                        dist_ema200 = feat_m1.loc[i, "dist_ema200_atr"]
                        if cand_dir == 1 and dist_ema200 < -1.80:
                            allow_trade = False
                        elif cand_dir == -1 and dist_ema200 > 1.80:
                            allow_trade = False

                    # Filter 2: Sentiment Headwind Filter
                    if allow_trade and filter_config.get("apply_sentiment_filter", False):
                        sent_tail = feat_m1.loc[i, "risk_sentiment"] * cand_dir
                        if sent_tail < -0.30:
                            allow_trade = False

                    # Filter 3: London Morning Sweep Pause (07:00 to 09:30 UTC)
                    if allow_trade and filter_config.get("apply_london_pause", False):
                        t_time = df.loc[i, "time"]
                        h = t_time.hour
                        m = t_time.minute
                        # 07:00 to 09:30 UTC
                        if (h == 7) or (h == 8) or (h == 9 and m <= 30):
                            allow_trade = False

                    if allow_trade:
                        in_trade = True
                        trade_dir = cand_dir
                        entry_price = close_arr[i]
                        entry_idx = i
                        bars_held = 0
                        a = atr_arr[i]
                        sl_pips = (a * sl_atr_mult) + sl_buffer
                        tp_pips = a * tp_atr_mult
                        sl_price = entry_price - (sl_pips / pip_mult) if cand_dir == 1 else entry_price + (sl_pips / pip_mult)
                        tp_price = entry_price + (tp_pips / pip_mult) if cand_dir == 1 else entry_price - (tp_pips / pip_mult)

        # Calculate metrics
        df_tr = pd.DataFrame(trade_records)
        n_trades = len(df_tr)
        wins = df_tr[df_tr["r"] > 0]
        losses = df_tr[df_tr["r"] <= 0]

        win_rate = (len(wins) / n_trades) * 100.0
        net_r = df_tr["r"].sum()
        net_pips = df_tr["pips"].sum()

        gross_win_r = wins["r"].sum() if len(wins) > 0 else 0.0
        gross_loss_r = abs(losses["r"].sum()) if len(losses) > 0 else 1e-5
        pf = gross_win_r / gross_loss_r if gross_loss_r > 0 else 99.0

        cum_r = df_tr["r"].cumsum()
        max_dd_r = (cum_r.cummax() - cum_r).max()

        r_std = df_tr["r"].std() + 1e-6
        sharpe = (df_tr["r"].mean() / r_std) * np.sqrt(min(n_trades, 1500))

        return {
            "trades": n_trades,
            "wins": len(wins),
            "losses": len(losses),
            "win_rate": round(win_rate, 2),
            "net_r": round(net_r, 2),
            "net_pips": round(net_pips, 1),
            "profit_factor": round(pf, 2),
            "max_dd_r": round(max_dd_r, 2),
            "return_dd_ratio": round(net_r / max(max_dd_r, 1.0), 2),
            "sharpe": round(sharpe, 2)
        }

    # 7. Execute Comparative Tests
    configs = {
        "Case 0: Balanced Champion (Baseline)": {
            "apply_ema200_cap": False,
            "apply_asymmetric_ema200": False,
            "apply_sentiment_filter": False,
            "apply_london_pause": False
        },
        "Case 1A: + Symmetric 200 EMA Cap (abs <= 1.80)": {
            "apply_ema200_cap": True,
            "apply_asymmetric_ema200": False,
            "apply_sentiment_filter": False,
            "apply_london_pause": False
        },
        "Case 1B: + Asymmetric Counter-Trend 200 EMA Cap": {
            "apply_ema200_cap": False,
            "apply_asymmetric_ema200": True,
            "apply_sentiment_filter": False,
            "apply_london_pause": False
        },
        "Case 2: + Sentiment Headwind Filter (>= -0.30)": {
            "apply_ema200_cap": False,
            "apply_asymmetric_ema200": False,
            "apply_sentiment_filter": True,
            "apply_london_pause": False
        },
        "Case 3: + Combined (Symmetric EMA + Sentiment)": {
            "apply_ema200_cap": True,
            "apply_asymmetric_ema200": False,
            "apply_sentiment_filter": True,
            "apply_london_pause": False
        },
        "Case 4: + London Morning Sweep Pause Alone (07-09:30 UTC)": {
            "apply_ema200_cap": False,
            "apply_asymmetric_ema200": False,
            "apply_sentiment_filter": False,
            "apply_london_pause": True
        },
        "Case 5: + London Pause + Asymmetric Counter-Trend EMA": {
            "apply_ema200_cap": False,
            "apply_asymmetric_ema200": True,
            "apply_sentiment_filter": False,
            "apply_london_pause": True
        }
    }

    comparison_results = []
    baseline_stats = None

    for name, cfg in configs.items():
        res = simulate_strategy(cfg)
        res["strategy_name"] = name

        if baseline_stats is None:
            baseline_stats = res
            res["delta_net_r"] = "+0.00 R"
            res["delta_pf"] = "+0.00"
            res["losses_saved"] = 0
        else:
            delta_r = res["net_r"] - baseline_stats["net_r"]
            delta_pf = res["profit_factor"] - baseline_stats["profit_factor"]
            saved = baseline_stats["losses"] - res["losses"]
            res["delta_net_r"] = f"{delta_r:+.2f} R"
            res["delta_pf"] = f"{delta_pf:+.2f}"
            res["losses_saved"] = saved

        comparison_results.append(res)

    comp_df = pd.DataFrame(comparison_results)
    
    # Reorder columns
    display_cols = [
        "strategy_name", "trades", "wins", "losses", "losses_saved",
        "win_rate", "net_r", "delta_net_r", "profit_factor", "delta_pf",
        "max_dd_r", "return_dd_ratio", "sharpe"
    ]
    print("\n" + "=" * 110)
    print("🏆 COMPARATIVE RESULTS TABLE: BALANCED CHAMPION vs. FORENSIC FILTERS")
    print("=" * 110)
    print(comp_df[display_cols].to_string(index=False))

    # Save to JSON
    out_json = PROJECT_ROOT / "research" / "features" / "balanced_champion_filter_comparison.json"
    with open(out_json, "w") as f:
        json.dump({
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
            "symbol": symbol,
            "oos_bars": total_bars - oos_start_idx,
            "comparison_results": comparison_results
        }, f, indent=2)
    print(f"\n✅ Filter comparison saved to: {out_json}")

if __name__ == "__main__":
    run_filter_comparison()
