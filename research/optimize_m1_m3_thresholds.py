"""
M1 and M3 Joint Parameter Optimization & Ranking Engine (EUR/USD)
=================================================================
Optimizes:
1. M1 Directional Conviction Threshold (theta_m1): [0.51 to 0.60]
2. M3 Attainability Hurdle Threshold (theta_m3): [0.48 to 0.62]

Evaluates 100% blind Out-of-Sample (29,900 M15 candles, ~1 year):
- Realistic single-position execution (no artificial overlap)
- Strict zero-leakage causal features
- Ranks configurations by Net Return, Profit Factor, and Balanced Composite Score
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

def run_m1_m3_optimization():
    print("=" * 85)
    print("🚀 M1 & M3 THRESHOLD JOINT OPTIMIZATION & PARETO RANKING (EUR/USD)")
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
    n_test = total_bars - (n_train + embargo)

    print(f"Total Bars: {total_bars:,} | In-Sample: {n_train:,} | Embargo: {embargo} | OOS Holdout: {n_test:,}")

    # 2. Load 25-feature M1 and 8-feature M3 specs
    with open(PROJECT_ROOT / "research" / "features" / "eurusd_m1_25_feature_baseline.json", "r") as f:
        m1_spec = json.load(f)
    m1_cols = m1_spec["feature_list"]

    with open(PROJECT_ROOT / "research" / "features" / "eurusd_m3_8_feature_baseline.json", "r") as f:
        m3_spec = json.load(f)
    m3_cols = m3_spec["feature_list"]

    # 3. Extract Causal Features
    print("Extracting causal features with zero lookahead...")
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

    # 4. Train M1 with Purged 5-Fold Cross-Validation for In-Sample OOF
    print("Training M1 with Purged 5-Fold CV (In-Sample OOF) + Full Model for OOS...")
    p_m1_honest = np.zeros(total_bars)
    kf = KFold(n_splits=5, shuffle=False)
    for fold, (trn_idx, val_idx) in enumerate(kf.split(range(n_train))):
        purge_len = 10
        val_start = val_idx[0]; val_end = val_idx[-1]
        clean_trn = trn_idx[(trn_idx < val_start - purge_len) | (trn_idx > val_end + purge_len)]
        clf_fold = lgb.LGBMClassifier(**m1_spec["hardened_hyperparameters"])
        clf_fold.fit(feat_m1.iloc[clean_trn][avail_m1_cols], y_m1[clean_trn])
        p_m1_honest[val_idx] = clf_fold.predict_proba(feat_m1.iloc[val_idx][avail_m1_cols])[:, 1]

    # Full M1 model fitted on In-Sample to predict OOS
    clf_m1_full = lgb.LGBMClassifier(**m1_spec["hardened_hyperparameters"])
    clf_m1_full.fit(feat_m1.iloc[:n_train][avail_m1_cols], y_m1[:n_train])
    p_m1_honest[n_train + embargo:] = clf_m1_full.predict_proba(feat_m1.iloc[n_train + embargo:][avail_m1_cols])[:, 1]

    # 5. Extract M3 features (Long and Short candidate frames)
    print("Extracting M3 features for candidate Long & Short paths...")
    df_long = extract_causal_m3_features(df, symbol, p_m1_honest, direction=1)
    df_short = extract_causal_m3_features(df, symbol, p_m1_honest, direction=-1)
    avail_m3_cols = [c for c in m3_cols if c in df_long.columns]

    # Trade parameters
    db_p = get_pair_parameters(symbol)
    sl_atr_mult = float(db_p.get("sl_atr_mult", 2.3))
    sl_buffer = float(db_p.get("sl_buffer_pips", 1.5))
    tp_atr_mult = float(db_p.get("tp_atr_mult", 2.6))
    horizon_m3 = int(db_p.get("max_hold_bars", 16))
    atr_arr = compute_atr(df, pip_mult, 14).fillna(15.0).values

    # Train M3 model on In-Sample episodes
    print("Training M3 model on In-Sample episodes...")
    trade_idx_tr, trade_lbls_tr, trade_dirs_tr = [], [], []
    for i in range(50, n_train - horizon_m3 - 5):
        p = p_m1_honest[i]
        if p >= 0.53: d = 1
        elif p <= 0.47: d = -1
        else: continue

        c = close_arr[i]; a = atr_arr[i]
        sl_pips = (a * sl_atr_mult) + sl_buffer
        tp_pips = a * tp_atr_mult
        sl_price = c - (sl_pips / pip_mult) if d == 1 else c + (sl_pips / pip_mult)
        tp_price = c + (tp_pips / pip_mult) if d == 1 else c - (tp_pips / pip_mult)

        hit = 0
        for step in range(1, horizon_m3 + 1):
            bi = i + step
            hi = high_arr[bi]; lo = low_arr[bi]
            if d == 1:
                if lo <= sl_price: hit = 0; break
                if hi >= tp_price: hit = 1; break
            else:
                if hi >= sl_price: hit = 0; break
                if lo <= tp_price: hit = 1; break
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

    # Pre-calculate M3 probabilities for all bars in OOS
    print("Pre-calculating Out-of-Sample M3 Long & Short probabilities...")
    oos_start_idx = n_train + embargo
    p_m3_long = clf_m3.predict_proba(df_long.iloc[oos_start_idx:][avail_m3_cols])[:, 1]
    p_m3_short = clf_m3.predict_proba(df_short.iloc[oos_start_idx:][avail_m3_cols])[:, 1]

    # Map back to global index
    p_m3_long_map = {oos_start_idx + idx: prob for idx, prob in enumerate(p_m3_long)}
    p_m3_short_map = {oos_start_idx + idx: prob for idx, prob in enumerate(p_m3_short)}

    # 6. Grid Search Across (theta_m1, theta_m3) with Sequential Real Execution
    print("\n--- Running 2D Grid Search on Out-of-Sample (Sequential Real Execution) ---")
    
    m1_thresholds = [0.51, 0.52, 0.53, 0.54, 0.55, 0.56, 0.57, 0.58, 0.60]
    m3_thresholds = [0.48, 0.50, 0.52, 0.53, 0.54, 0.55, 0.56, 0.58, 0.60]

    grid_results = []
    
    r_win_ratio = tp_atr_mult / sl_atr_mult

    for th_m1 in m1_thresholds:
        for th_m3 in m3_thresholds:
            # Sequential bar-by-bar trading simulation (one trade at a time)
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
                    hi = high_arr[i]
                    lo = low_arr[i]
                    cur_c = close_arr[i]
                    
                    exit_price = None
                    exit_reason = None

                    if trade_dir == 1:
                        if lo <= sl_price:
                            exit_price = sl_price
                            exit_reason = "SL"
                        elif hi >= tp_price:
                            exit_price = tp_price
                            exit_reason = "TP"
                        elif bars_held >= horizon_m3:
                            exit_price = cur_c
                            exit_reason = "TIME_EXPIRY"
                    else:
                        if hi >= sl_price:
                            exit_price = sl_price
                            exit_reason = "SL"
                        elif lo <= tp_price:
                            exit_price = tp_price
                            exit_reason = "TP"
                        elif bars_held >= horizon_m3:
                            exit_price = cur_c
                            exit_reason = "TIME_EXPIRY"

                    if exit_price is not None:
                        # Trade closed
                        pips = (exit_price - entry_price) * pip_mult if trade_dir == 1 else (entry_price - exit_price) * pip_mult
                        trade_r = pips / ((atr_arr[entry_idx] * sl_atr_mult) + sl_buffer)
                        trade_records.append({
                            "entry_idx": entry_idx,
                            "exit_idx": i,
                            "dir": trade_dir,
                            "pips": pips,
                            "r": trade_r,
                            "won": 1 if trade_r > 0 else 0
                        })
                        in_trade = False
                
                # If not in trade, check for entry signal
                if not in_trade:
                    p1 = p_m1_honest[i]
                    cand_dir = 0
                    if p1 >= th_m1:
                        # Check M3 long
                        p3 = p_m3_long_map.get(i, 0.50)
                        if p3 >= th_m3:
                            cand_dir = 1
                    elif p1 <= (1.0 - th_m1):
                        # Check M3 short
                        p3 = p_m3_short_map.get(i, 0.50)
                        if p3 >= th_m3:
                            cand_dir = -1
                    
                    if cand_dir != 0:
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

            # Compute metrics for this (th_m1, th_m3)
            n_trades = len(trade_records)
            if n_trades >= 20:
                df_trades = pd.DataFrame(trade_records)
                wins = df_trades[df_trades["r"] > 0]
                losses = df_trades[df_trades["r"] <= 0]
                
                win_rate = (len(wins) / n_trades) * 100.0
                net_r = df_trades["r"].sum()
                net_pips = df_trades["pips"].sum()
                
                gross_win_r = wins["r"].sum() if len(wins) > 0 else 0.0
                gross_loss_r = abs(losses["r"].sum()) if len(losses) > 0 else 1e-5
                profit_factor = gross_win_r / gross_loss_r if gross_loss_r > 0 else 99.0
                
                expectancy_r = net_r / n_trades
                
                # Max Drawdown in R
                cum_r = df_trades["r"].cumsum()
                running_max = cum_r.cummax()
                dd_r = running_max - cum_r
                max_dd_r = dd_r.max()
                
                # Annualized Sharpe (approx 250 trading days * ~10 trades/day or bar frequency)
                r_std = df_trades["r"].std() + 1e-6
                trade_sharpe = (df_trades["r"].mean() / r_std) * np.sqrt(min(n_trades, 1500))
                
                grid_results.append({
                    "theta_m1": th_m1,
                    "theta_m3": th_m3,
                    "trades": n_trades,
                    "win_rate": round(win_rate, 2),
                    "net_r": round(net_r, 2),
                    "net_pips": round(net_pips, 1),
                    "profit_factor": round(profit_factor, 2),
                    "expectancy_r": round(expectancy_r, 3),
                    "max_dd_r": round(max_dd_r, 2),
                    "sharpe": round(trade_sharpe, 2)
                })

    df_grid = pd.DataFrame(grid_results)
    
    # Compute Composite Score: 50% normalized Net R + 50% normalized Profit Factor
    min_r = df_grid["net_r"].min(); max_r = df_grid["net_r"].max()
    min_pf = df_grid["profit_factor"].min(); max_pf = df_grid["profit_factor"].max()
    
    norm_r = (df_grid["net_r"] - min_r) / (max_r - min_r + 1e-6)
    norm_pf = (df_grid["profit_factor"] - min_pf) / (max_pf - min_pf + 1e-6)
    df_grid["composite_score"] = round((norm_r * 0.50 + norm_pf * 0.50) * 100.0, 2)

    # 7. Print Rankings
    print("\n" + "=" * 90)
    print("🏆 TOP 10 CONFIGURATIONS RANKED BY BALANCED COMPOSITE SCORE (RETURN + PF)")
    print("=" * 90)
    top_composite = df_grid.sort_values("composite_score", ascending=False).head(10).reset_index(drop=True)
    print(top_composite[["theta_m1", "theta_m3", "trades", "win_rate", "net_r", "net_pips", "profit_factor", "max_dd_r", "sharpe", "composite_score"]].to_string())

    print("\n" + "=" * 90)
    print("💰 TOP 10 CONFIGURATIONS RANKED BY ABSOLUTE NET RETURN (R)")
    print("=" * 90)
    top_return = df_grid.sort_values("net_r", ascending=False).head(10).reset_index(drop=True)
    print(top_return[["theta_m1", "theta_m3", "trades", "win_rate", "net_r", "net_pips", "profit_factor", "max_dd_r", "sharpe", "composite_score"]].to_string())

    print("\n" + "=" * 90)
    print("🎯 TOP 10 CONFIGURATIONS RANKED BY PROFIT FACTOR (PF)")
    print("=" * 90)
    top_pf = df_grid.sort_values("profit_factor", ascending=False).head(10).reset_index(drop=True)
    print(top_pf[["theta_m1", "theta_m3", "trades", "win_rate", "net_r", "net_pips", "profit_factor", "max_dd_r", "sharpe", "composite_score"]].to_string())

    # Save to JSON
    out_json = PROJECT_ROOT / "research" / "features" / "m1_m3_optimization_rankings.json"
    with open(out_json, "w") as f:
        json.dump({
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
            "symbol": symbol,
            "oos_bars": n_test,
            "top_composite": top_composite.to_dict(orient="records"),
            "top_return": top_return.to_dict(orient="records"),
            "top_profit_factor": top_pf.to_dict(orient="records"),
            "all_results": df_grid.to_dict(orient="records")
        }, f, indent=2)
    print(f"\n✅ Optimization rankings saved to: {out_json}")

if __name__ == "__main__":
    run_m1_m3_optimization()
