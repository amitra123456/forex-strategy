"""
Forensic Loss Autopsy: The Balanced Champion (EUR/USD)
=====================================================
Analyzes the 228 losing trades out of 602 total trades under:
- theta_m1 = 0.57
- theta_m3 = 0.50
- 100% blind Out-of-Sample Holdout (29,900 M15 candles)

Investigates:
1. Exit Mechanics (SL Hit vs. Time Expiry)
2. Directional Bias (Long vs. Short loss distribution)
3. Session & Temporal Clustering (Hourly & Day-of-Week)
4. Macro & Volatility Regime Profile (VIX, US10Y, Risk Sentiment)
5. Microstructure & Geometry Characteristics at Entry (EMA stretch, wicks, volume)
6. Trade Velocity & Survival Analysis (bars held before exit)
7. Statistical Feature Contrast (Wins vs. Losses)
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

def run_balanced_champion_autopsy():
    print("=" * 85)
    print("🔬 FORENSIC LOSS AUTOPSY: THE BALANCED CHAMPION (EUR/USD)")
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

    # 2. Load Models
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

    # Load parameters
    db_p = get_pair_parameters(symbol)
    sl_atr_mult = float(db_p.get("sl_atr_mult", 2.3))
    sl_buffer = float(db_p.get("sl_buffer_pips", 1.5))
    tp_atr_mult = float(db_p.get("tp_atr_mult", 2.6))
    horizon_m3 = int(db_p.get("max_hold_bars", 16))
    atr_arr = compute_atr(df, pip_mult, 14).fillna(15.0).values

    # Train M3 on In-Sample
    # Generate IS episodes using OOF M1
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

    # 6. Execute Balanced Champion Simulation (theta_m1 = 0.57, theta_m3 = 0.50)
    th_m1 = 0.57
    th_m3 = 0.50

    in_trade = False
    trade_dir = 0
    entry_price = 0.0
    sl_price = 0.0
    tp_price = 0.0
    entry_idx = 0
    bars_held = 0

    all_trades = []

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
                    exit_reason = "STOP_LOSS"
                elif hi >= tp_price:
                    exit_price = tp_price
                    exit_reason = "TAKE_PROFIT"
                elif bars_held >= horizon_m3:
                    exit_price = cur_c
                    exit_reason = "TIME_EXPIRY"
            else:
                if hi >= sl_price:
                    exit_price = sl_price
                    exit_reason = "STOP_LOSS"
                elif lo <= tp_price:
                    exit_price = tp_price
                    exit_reason = "TAKE_PROFIT"
                elif bars_held >= horizon_m3:
                    exit_price = cur_c
                    exit_reason = "TIME_EXPIRY"

            if exit_price is not None:
                pips = (exit_price - entry_price) * pip_mult if trade_dir == 1 else (entry_price - exit_price) * pip_mult
                risk_pips = (atr_arr[entry_idx] * sl_atr_mult) + sl_buffer
                trade_r = pips / risk_pips
                t_time = df.loc[entry_idx, "time"]
                exit_time = df.loc[i, "time"]

                all_trades.append({
                    "entry_idx": entry_idx,
                    "exit_idx": i,
                    "entry_time": str(t_time),
                    "exit_time": str(exit_time),
                    "hour_utc": t_time.hour,
                    "day_of_week": t_time.strftime("%A"),
                    "dir": "BUY" if trade_dir == 1 else "SELL",
                    "entry_price": float(entry_price),
                    "exit_price": float(exit_price),
                    "pips": round(float(pips), 2),
                    "r": round(float(trade_r), 3),
                    "exit_reason": exit_reason,
                    "bars_held": bars_held,
                    "hold_hours": round(bars_held * 15 / 60, 2),
                    "won": 1 if trade_r > 0 else 0,
                    "p_m1": round(float(p_m1[entry_idx]), 4),
                    "p_m3": round(float(p_m3_long_map[entry_idx] if trade_dir == 1 else p_m3_short_map[entry_idx]), 4),
                    "atr_pips": round(float(atr_arr[entry_idx]), 2),
                    # Features at entry
                    "asian_range_vs_atr": round(float(feat_m1.loc[entry_idx, "asian_range_vs_atr"]), 3),
                    "dist_ema50_atr": round(float(feat_m1.loc[entry_idx, "dist_ema50_atr"]), 3),
                    "dist_ema200_atr": round(float(feat_m1.loc[entry_idx, "dist_ema200_atr"]), 3),
                    "candle_body_ratio": round(float(feat_m1.loc[entry_idx, "candle_body_ratio"]), 3),
                    "vol_ratio": round(float(feat_m1.loc[entry_idx, "vol_ratio"]), 3),
                    "sentiment_tailwind": round(float(feat_m1.loc[entry_idx, "risk_sentiment"] * trade_dir), 3),
                    "yield_tailwind": round(float(feat_m1.loc[entry_idx, "us10y_diff_1d"] * (-trade_dir)), 4),
                    "vix_diff_1d": round(float(feat_m1.loc[entry_idx, "vix_diff_1d"]), 3)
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

    trades_df = pd.DataFrame(all_trades)
    print(f"Total Trades Analyzed: {len(trades_df):,}")
    wins_df = trades_df[trades_df["won"] == 1]
    loss_df = trades_df[trades_df["won"] == 0]
    print(f"Wins: {len(wins_df):,} ({len(wins_df)/len(trades_df)*100:.2f}%) | Losses: {len(loss_df):,} ({len(loss_df)/len(trades_df)*100:.2f}%)")

    # =========================================================================
    # FORENSIC BREAKDOWN OF THE 228 LOSING TRADES
    # =========================================================================
    
    # 1. Exit Reason Analysis
    exit_counts = loss_df["exit_reason"].value_counts()
    exit_summary = []
    for reason, count in exit_counts.items():
        sub = loss_df[loss_df["exit_reason"] == reason]
        exit_summary.append({
            "exit_reason": reason,
            "count": int(count),
            "pct_of_losses": round(count / len(loss_df) * 100, 2),
            "avg_r": round(float(sub["r"].mean()), 3),
            "total_r_lost": round(float(sub["r"].sum()), 2),
            "avg_bars_held": round(float(sub["bars_held"].mean()), 1)
        })
    exit_df = pd.DataFrame(exit_summary)
    print("\n--- 1. EXIT REASON BREAKDOWN ---")
    print(exit_df.to_string(index=False))

    # 2. Directional Breakdown (Long vs. Short)
    dir_summary = []
    for side in ["BUY", "SELL"]:
        sub_all = trades_df[trades_df["dir"] == side]
        sub_loss = loss_df[loss_df["dir"] == side]
        dir_summary.append({
            "direction": side,
            "total_trades": len(sub_all),
            "losses": len(sub_loss),
            "loss_rate": round(len(sub_loss) / len(sub_all) * 100, 2),
            "win_rate": round((1.0 - len(sub_loss) / len(sub_all)) * 100, 2),
            "net_r": round(float(sub_all["r"].sum()), 2),
            "total_r_lost": round(float(sub_loss["r"].sum()), 2),
            "avg_loss_r": round(float(sub_loss["r"].mean()), 3)
        })
    dir_df = pd.DataFrame(dir_summary)
    print("\n--- 2. DIRECTIONAL BREAKDOWN ---")
    print(dir_df.to_string(index=False))

    # 3. Session & Hourly Clustering
    def get_session(h):
        if 0 <= h < 7: return "Asian (00-07 UTC)"
        elif 7 <= h < 12: return "London Morning (07-12 UTC)"
        elif 12 <= h < 17: return "London/NY Overlap (12-17 UTC)"
        elif 17 <= h < 21: return "NY Afternoon (17-21 UTC)"
        else: return "Asian Pre-Open / Rollover (21-24 UTC)"

    trades_df["session"] = trades_df["hour_utc"].apply(get_session)
    loss_df["session"] = loss_df["hour_utc"].apply(get_session)

    session_summary = []
    for s in ["Asian (00-07 UTC)", "London Morning (07-12 UTC)", "London/NY Overlap (12-17 UTC)", "NY Afternoon (17-21 UTC)", "Asian Pre-Open / Rollover (21-24 UTC)"]:
        s_all = trades_df[trades_df["session"] == s]
        s_loss = loss_df[loss_df["session"] == s]
        if len(s_all) > 0:
            session_summary.append({
                "session": s,
                "total_trades": len(s_all),
                "losses": len(s_loss),
                "loss_rate": round(len(s_loss) / len(s_all) * 100, 2),
                "win_rate": round((1.0 - len(s_loss) / len(s_all)) * 100, 2),
                "net_r": round(float(s_all["r"].sum()), 2),
                "total_loss_r": round(float(s_loss["r"].sum()), 2)
            })
    session_df = pd.DataFrame(session_summary)
    print("\n--- 3. SESSION LOSS CLUSTERING ---")
    print(session_df.to_string(index=False))

    # 4. Day of the Week Clustering
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    dow_summary = []
    for d in days:
        d_all = trades_df[trades_df["day_of_week"] == d]
        d_loss = loss_df[loss_df["day_of_week"] == d]
        if len(d_all) > 0:
            dow_summary.append({
                "day_of_week": d,
                "total_trades": len(d_all),
                "losses": len(d_loss),
                "loss_rate": round(len(d_loss) / len(d_all) * 100, 2),
                "win_rate": round((1.0 - len(d_loss) / len(d_all)) * 100, 2),
                "net_r": round(float(d_all["r"].sum()), 2)
            })
    dow_df = pd.DataFrame(dow_summary)
    print("\n--- 4. DAY OF WEEK CLUSTERING ---")
    print(dow_df.to_string(index=False))

    # 5. Hold Duration (Velocity of Losses)
    sl_only = loss_df[loss_df["exit_reason"] == "STOP_LOSS"]
    rapid_stops = (sl_only["bars_held"] <= 3).sum()
    med_stops = ((sl_only["bars_held"] > 3) & (sl_only["bars_held"] <= 8)).sum()
    grind_stops = (sl_only["bars_held"] > 8).sum()
    
    print("\n--- 5. STOP-LOSS VELOCITY & HOLD DURATION ---")
    print(f"Rapid Stop-Outs (1-3 bars / <= 45 min):    {rapid_stops} ({rapid_stops/len(sl_only)*100:.1f}%) -> Flash reversals / news shocks")
    print(f"Intermediate Stops (4-8 bars / 1-2 hours): {med_stops} ({med_stops/len(sl_only)*100:.1f}%) -> Normal adverse moves")
    print(f"Slow Grind Stops (> 8 bars / 2-4 hours):   {grind_stops} ({grind_stops/len(sl_only)*100:.1f}%) -> Failed drift into stop")

    # 6. Statistical Feature Contrast: Wins vs. Losses
    feature_keys = [
        "p_m1", "p_m3", "atr_pips", "asian_range_vs_atr",
        "dist_ema50_atr", "dist_ema200_atr", "candle_body_ratio",
        "vol_ratio", "sentiment_tailwind", "vix_diff_1d"
    ]
    contrast_summary = []
    for f in feature_keys:
        w_m = float(wins_df[f].mean())
        l_m = float(loss_df[f].mean())
        diff = l_m - w_m
        contrast_summary.append({
            "feature": f,
            "win_mean": round(w_m, 3),
            "loss_mean": round(l_m, 3),
            "delta (Loss - Win)": round(diff, 3)
        })
    contrast_df = pd.DataFrame(contrast_summary)
    print("\n--- 6. STATISTICAL FEATURE CONTRAST: WINS vs. LOSSES ---")
    print(contrast_df.to_string(index=False))

    # 7. Identify Top 3 Failure Patterns / Signatures
    print("\n--- 7. FORENSIC LOSS SIGNATURES DETECTED ---")
    # Pattern A: Wide Blown-Out Asian Range
    wide_asian_losses = loss_df[loss_df["asian_range_vs_atr"] > 2.0]
    print(f"Pattern A [Blown-Out Asian Range > 2.0x ATR]: {len(wide_asian_losses)} losses ({len(wide_asian_losses)/len(loss_df)*100:.1f}% of total losses)")
    
    # Pattern B: Low Institutional Volume Drift (vol_ratio < 0.70)
    low_vol_losses = loss_df[loss_df["vol_ratio"] < 0.75]
    print(f"Pattern B [Low-Volume Exhaustion Drift (vol_ratio < 0.75)]: {len(low_vol_losses)} losses ({len(low_vol_losses)/len(loss_df)*100:.1f}% of total losses)")

    # Pattern C: Adverse Cross-Asset Sentiment Tailwind (< -0.20)
    counter_sent_losses = loss_df[loss_df["sentiment_tailwind"] < -0.20]
    print(f"Pattern C [Counter-Sentiment Headwind (sentiment_tailwind < -0.20)]: {len(counter_sent_losses)} losses ({len(counter_sent_losses)/len(loss_df)*100:.1f}% of total losses)")

    # Save to JSON
    out_json = PROJECT_ROOT / "research" / "features" / "balanced_champion_loss_autopsy.json"
    with open(out_json, "w") as f:
        json.dump({
            "analyzed_at": datetime.now(timezone.utc).isoformat(),
            "total_trades": len(trades_df),
            "wins": len(wins_df),
            "losses": len(loss_df),
            "win_rate": round(len(wins_df)/len(trades_df)*100, 2),
            "exit_mechanics": exit_summary,
            "directional_breakdown": dir_summary,
            "session_clustering": session_summary,
            "day_of_week_clustering": dow_summary,
            "feature_contrast": contrast_summary,
            "sl_velocity": {
                "rapid_stops_1_to_3_bars": int(rapid_stops),
                "med_stops_4_to_8_bars": int(med_stops),
                "grind_stops_gt_8_bars": int(grind_stops)
            },
            "top_loss_samples": loss_df.head(10).to_dict(orient="records")
        }, f, indent=2)
    print(f"\n✅ Forensic autopsy data saved to: {out_json}")

if __name__ == "__main__":
    run_balanced_champion_autopsy()
