"""
USD/CAD Volatility-Normalized Model Ecosystem Lab: M1, M3, SM1, SM3
===================================================================
Investigates and trains all 4 core sub-models with 100% Volatility-Normalized data:
1. Normalized M1: Directional Impulse Alpha (3-Feature Ultra-Minimalist)
2. Normalized M3: Attainability & Quality Confluence Gate (OOF 5-Fold Stacked)
3. Normalized SM1: Liquidity Sweep Expansion Alpha
4. Normalized SM3: Higher-Timeframe Swing Confluence Gate
Strict Zero Data Leakage:
- Train: 2014-2021 (187,021 bars)
- Blind Out-Of-Sample: 2022-2026 (116,606 bars)
- 5-Fold Out-of-Fold (OOF) cross-validation for M3 meta-stacking on train set.
- Next candle open execution with 1.2 pip spread.
"""

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, brier_score_loss, accuracy_score
from sklearn.model_selection import KFold
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PIP_MULT = 10000.0
SPREAD_PIPS = 1.2
SPREAD_VAL = SPREAD_PIPS / PIP_MULT

def run_ecosystem_lab():
    print("=" * 115)
    print("USD/CAD VOLATILITY-NORMALIZED ECOSYSTEM RESEARCH LAB: M1, M3, SM1, SM3 (2014-2026)")
    print("=" * 115)

    data_path = PROJECT_ROOT / "data" / "processed" / "usdcad_5tier_normalized_12y.parquet"
    print(f"Loading master normalized dataset: {data_path}...")
    df = pd.read_parquet(data_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    N = len(df)
    train_mask = (df["year"] <= 2021).values
    test_mask = (df["year"] >= 2022).values

    print(f"Master Dataset: {N:,d} bars | Train (2014-2021): {train_mask.sum():,d} | Blind OOS (2022-2026): {test_mask.sum():,d}")

    # =========================================================================
    # 1. TRAIN NORMALIZED MODEL 1 (M1: Directional Impulse Alpha)
    # =========================================================================
    print("\n" + "=" * 80)
    print("[PHASE 1] Training Normalized Model 1 (M1: Directional Impulse Alpha)")
    print("=" * 80)

    m1_feats = ["norm_ret_1b", "norm_ret_3b", "rsi_norm"]
    target_m1 = df["target_dir_4b"].values

    clf_m1 = lgb.LGBMClassifier(
        n_estimators=150, max_depth=3, learning_rate=0.03, num_leaves=8,
        subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=-1
    )
    clf_m1.fit(df.loc[train_mask, m1_feats].values, target_m1[train_mask])

    p_tr_m1 = clf_m1.predict_proba(df.loc[train_mask, m1_feats].values)[:, 1]
    p_te_m1 = clf_m1.predict_proba(df.loc[test_mask, m1_feats].values)[:, 1]

    auc_tr_m1 = roc_auc_score(target_m1[train_mask], p_tr_m1)
    auc_te_m1 = roc_auc_score(target_m1[test_mask], p_te_m1)
    gap_m1 = auc_tr_m1 - auc_te_m1
    brier_m1 = brier_score_loss(target_m1[test_mask], p_te_m1)

    print(f"  M1 Train AUC: {auc_tr_m1:.4f} | Blind OOS AUC: {auc_te_m1:.4f} | Gap: {gap_m1:.4f} | Brier: {brier_m1:.4f}")

    # Out-of-Fold (OOF) 5-Fold Cross Validation on Train Set for M3 Stacking
    print("  Generating 5-Fold Out-of-Fold (OOF) M1 Probabilities on Train Set (Zero Leakage)...")
    kf = KFold(n_splits=5, shuffle=False)
    oof_p_m1 = np.zeros(train_mask.sum())
    X_tr_m1 = df.loc[train_mask, m1_feats].values
    y_tr_m1 = target_m1[train_mask]

    for fold, (tr_idx, val_idx) in enumerate(kf.split(X_tr_m1)):
        fold_clf = lgb.LGBMClassifier(
            n_estimators=150, max_depth=3, learning_rate=0.03, num_leaves=8,
            subsample=0.8, colsample_bytree=0.8, random_state=42 + fold, verbosity=-1
        )
        fold_clf.fit(X_tr_m1[tr_idx], y_tr_m1[tr_idx])
        oof_p_m1[val_idx] = fold_clf.predict_proba(X_tr_m1[val_idx])[:, 1]

    # Assign OOF predictions to train, and true test predictions to test
    df["p_m1"] = 0.50
    df.loc[train_mask, "p_m1"] = oof_p_m1
    df.loc[test_mask, "p_m1"] = p_te_m1

    df["m1_conviction"] = np.abs(df["p_m1"] - 0.50)
    df["m1_direction"] = np.where(df["p_m1"] >= 0.50, 1, -1)

    # =========================================================================
    # 2. GENERATE TARGET & TRAIN NORMALIZED MODEL 3 (M3: Attainability Confluence)
    # =========================================================================
    print("\n" + "=" * 80)
    print("[PHASE 2] Training Normalized Model 3 (M3: Attainability Confluence Gate)")
    print("=" * 80)

    # Compute Target M3: Does price reach 2.5x ATR before 1.5x ATR within 16 bars in M1's direction?
    print("  Computing causal Target M3 (2.5x TP vs 1.5x SL in 16 bars)...")
    target_m3 = np.zeros(N, dtype=int)
    c_arr = df["close"].values
    h_arr = df["high"].values
    l_arr = df["low"].values
    atr_arr = df["atr_15"].values
    m1_dirs = df["m1_direction"].values

    for i in range(100, N - 17):
        cur_atr = atr_arr[i] if atr_arr[i] > 0.0005 else 0.0010
        entry = c_arr[i]
        d = m1_dirs[i]

        if d == 1:
            tp = entry + (2.5 * cur_atr)
            sl = entry - (1.5 * cur_atr)
            for k in range(1, 17):
                idx = i + k
                if l_arr[idx] <= sl:
                    break
                if h_arr[idx] >= tp:
                    target_m3[i] = 1
                    break
        else:
            tp = entry - (2.5 * cur_atr)
            sl = entry + (1.5 * cur_atr)
            for k in range(1, 17):
                idx = i + k
                if h_arr[idx] >= sl:
                    break
                if l_arr[idx] <= tp:
                    target_m3[i] = 1
                    break

    df["target_m3"] = target_m3

    m3_feats = [
        "p_m1", "m1_conviction",
        "norm_ema_spread_20_50", "atr_ratio",
        "close_loc", "bb_width_norm"
    ]

    clf_m3 = lgb.LGBMClassifier(
        n_estimators=120, max_depth=3, learning_rate=0.03, num_leaves=8,
        subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=-1
    )
    clf_m3.fit(df.loc[train_mask, m3_feats].values, target_m3[train_mask])

    p_tr_m3 = clf_m3.predict_proba(df.loc[train_mask, m3_feats].values)[:, 1]
    p_te_m3 = clf_m3.predict_proba(df.loc[test_mask, m3_feats].values)[:, 1]

    auc_tr_m3 = roc_auc_score(target_m3[train_mask], p_tr_m3)
    auc_te_m3 = roc_auc_score(target_m3[test_mask], p_te_m3)
    gap_m3 = auc_tr_m3 - auc_te_m3
    brier_m3 = brier_score_loss(target_m3[test_mask], p_te_m3)

    print(f"  M3 Train AUC: {auc_tr_m3:.4f} | Blind OOS AUC: {auc_te_m3:.4f} | Gap: {gap_m3:.4f} | Brier: {brier_m3:.4f}")
    df["p_m3"] = clf_m3.predict_proba(df[m3_feats].values)[:, 1]

    # =========================================================================
    # 3. GENERATE SWEEPS & TRAIN NORMALIZED MODEL SM1 (Swing Sweep Alpha)
    # =========================================================================
    print("\n" + "=" * 80)
    print("[PHASE 3] Training Normalized Model SM1 (SM1: Liquidity Sweep Alpha)")
    print("=" * 80)

    # Structural 32-bar liquidity sweeps
    roll_high = df["high"].shift(1).rolling(32).max().bfill()
    roll_low = df["low"].shift(1).rolling(32).min().bfill()

    rng = np.maximum(df["high"] - df["low"], 1e-5)
    df["upper_wick_ratio"] = (df["high"] - np.maximum(df["close"], df["open"])) / rng
    df["lower_wick_ratio"] = (np.minimum(df["close"], df["open"]) - df["low"]) / rng
    df["candle_body_ratio"] = np.abs(df["close"] - df["open"]) / rng

    # Sweep conditions with wick rejection
    df["is_long_sweep"] = ((df["low"] < roll_low) & (df["close"] > roll_low) & (df["lower_wick_ratio"] >= 0.25)).astype(int)
    df["is_short_sweep"] = ((df["high"] > roll_high) & (df["close"] < roll_high) & (df["upper_wick_ratio"] >= 0.25)).astype(int)

    df["sweep_depth_norm"] = 0.0
    df.loc[df["is_long_sweep"] == 1, "sweep_depth_norm"] = (roll_low - df["low"]) / (df["atr_15"] + 1e-9)
    df.loc[df["is_short_sweep"] == 1, "sweep_depth_norm"] = (df["high"] - roll_high) / (df["atr_15"] + 1e-9)

    df["rejection_wick_ratio"] = np.where(df["is_long_sweep"] == 1, df["lower_wick_ratio"], np.where(df["is_short_sweep"] == 1, df["upper_wick_ratio"], 0.0))

    # Target SM1: Does price expand 2.0x ATR before 1.5x ATR within 24 bars?
    target_sm1 = np.zeros(N, dtype=int)
    l_sw = df["is_long_sweep"].values
    s_sw = df["is_short_sweep"].values

    for i in range(100, N - 25):
        cur_atr = atr_arr[i] if atr_arr[i] > 0.0005 else 0.0010
        entry = c_arr[i]

        if l_sw[i] == 1:
            tp = entry + (2.0 * cur_atr)
            sl = entry - (1.5 * cur_atr)
            for k in range(1, 25):
                idx = i + k
                if l_arr[idx] <= sl:
                    break
                if h_arr[idx] >= tp:
                    target_sm1[i] = 1
                    break
        elif s_sw[i] == 1:
            tp = entry - (2.0 * cur_atr)
            sl = entry + (1.5 * cur_atr)
            for k in range(1, 25):
                idx = i + k
                if h_arr[idx] >= sl:
                    break
                if l_arr[idx] <= tp:
                    target_sm1[i] = 1
                    break

    df["target_sm1"] = target_sm1

    # Filter strictly to sweep bars for SM1 training
    sweep_mask = (df["is_long_sweep"] == 1) | (df["is_short_sweep"] == 1)
    sm1_train_mask = train_mask & sweep_mask
    sm1_test_mask = test_mask & sweep_mask

    print(f"  Total Sweep Bars: {sweep_mask.sum():,d} | Train: {sm1_train_mask.sum():,d} | Blind OOS: {sm1_test_mask.sum():,d}")

    sm1_feats = [
        "sweep_depth_norm", "rejection_wick_ratio", "candle_body_ratio",
        "close_loc", "norm_ret_8b", "rsi_norm"
    ]

    clf_sm1 = lgb.LGBMClassifier(
        n_estimators=100, max_depth=3, learning_rate=0.03, num_leaves=8,
        subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=-1
    )
    clf_sm1.fit(df.loc[sm1_train_mask, sm1_feats].values, target_sm1[sm1_train_mask])

    p_tr_sm1 = clf_sm1.predict_proba(df.loc[sm1_train_mask, sm1_feats].values)[:, 1]
    p_te_sm1 = clf_sm1.predict_proba(df.loc[sm1_test_mask, sm1_feats].values)[:, 1]

    auc_tr_sm1 = roc_auc_score(target_sm1[sm1_train_mask], p_tr_sm1)
    auc_te_sm1 = roc_auc_score(target_sm1[sm1_test_mask], p_te_sm1)
    gap_sm1 = auc_tr_sm1 - auc_te_sm1
    brier_sm1 = brier_score_loss(target_sm1[sm1_test_mask], p_te_sm1)

    print(f"  SM1 Train AUC: {auc_tr_sm1:.4f} | Blind OOS AUC: {auc_te_sm1:.4f} | Gap: {gap_sm1:.4f} | Brier: {brier_sm1:.4f}")
    df["p_sm1"] = 0.50
    df.loc[sweep_mask, "p_sm1"] = clf_sm1.predict_proba(df.loc[sweep_mask, sm1_feats].values)[:, 1]

    # =========================================================================
    # 4. TRAIN NORMALIZED MODEL SM3 (SM3: Swing Confluence & Horizon Gate)
    # =========================================================================
    print("\n" + "=" * 80)
    print("[PHASE 4] Training Normalized Model SM3 (SM3: Swing Confluence Gate)")
    print("=" * 80)

    sm3_feats = [
        "h4_norm_ema_spread_20_50", "d1_norm_ema_spread_20_50",
        "h1_norm_ret_4b", "h4_rsi_norm"
    ]

    clf_sm3 = lgb.LGBMClassifier(
        n_estimators=100, max_depth=3, learning_rate=0.03, num_leaves=8,
        subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=-1
    )
    clf_sm3.fit(df.loc[sm1_train_mask, sm3_feats].values, target_sm1[sm1_train_mask])

    p_tr_sm3 = clf_sm3.predict_proba(df.loc[sm1_train_mask, sm3_feats].values)[:, 1]
    p_te_sm3 = clf_sm3.predict_proba(df.loc[sm1_test_mask, sm3_feats].values)[:, 1]

    auc_tr_sm3 = roc_auc_score(target_sm1[sm1_train_mask], p_tr_sm3)
    auc_te_sm3 = roc_auc_score(target_sm1[sm1_test_mask], p_te_sm3)
    gap_sm3 = auc_tr_sm3 - auc_te_sm3
    brier_sm3 = brier_score_loss(target_sm1[sm1_test_mask], p_te_sm3)

    print(f"  SM3 Train AUC: {auc_tr_sm3:.4f} | Blind OOS AUC: {auc_te_sm3:.4f} | Gap: {gap_sm3:.4f} | Brier: {brier_sm3:.4f}")
    df["p_sm3"] = 0.50
    df.loc[sweep_mask, "p_sm3"] = clf_sm3.predict_proba(df.loc[sweep_mask, sm3_feats].values)[:, 1]

    # =========================================================================
    # 5. STATISTICAL VALIDATION TABLE (ALL 4 MODELS)
    # =========================================================================
    model_stats = [
        {"Model": "Normalized M1 (Directional)", "Role": "Directional Impulse", "Feat_Count": len(m1_feats), "Train_AUC": auc_tr_m1, "OOS_AUC": auc_te_m1, "Gap": gap_m1, "Brier": brier_m1},
        {"Model": "Normalized M3 (Attainability)", "Role": "TP/SL Reachability", "Feat_Count": len(m3_feats), "Train_AUC": auc_tr_m3, "OOS_AUC": auc_te_m3, "Gap": gap_m3, "Brier": brier_m3},
        {"Model": "Normalized SM1 (Swing Alpha)", "Role": "Liquidity Sweep Alpha", "Feat_Count": len(sm1_feats), "Train_AUC": auc_tr_sm1, "OOS_AUC": auc_te_sm1, "Gap": gap_sm1, "Brier": brier_sm1},
        {"Model": "Normalized SM3 (Swing Horizon)", "Role": "HTF Swing Confluence", "Feat_Count": len(sm3_feats), "Train_AUC": auc_tr_sm3, "OOS_AUC": auc_te_sm3, "Gap": gap_sm3, "Brier": brier_sm3},
    ]
    stat_df = pd.DataFrame(model_stats)
    print("\n" + "=" * 105)
    print("UNIFIED STATISTICAL VALIDATION MATRIX (STRICT ZERO DATA LEAKAGE)")
    print("=" * 105)
    print(stat_df.to_string(index=False))

    # =========================================================================
    # 6. SIMULATE UNIFIED DUAL-ENGINE PORTFOLIO (NY CORE ALPHA + SM1 SWING ALPHA)
    # =========================================================================
    print("\n" + "=" * 105)
    print("SIMULATING UNIFIED DUAL-ENGINE PORTFOLIO (NY CORE ALPHA + SM1 SWING SWEEP)")
    print("=" * 105)

    # Non-parametric HTF states for M1/M3 engine
    df["d1_bull_np"] = df["d1_norm_ema_spread_20_50"] > 0
    df["h4_bull_np"] = df["h4_norm_ema_spread_20_50"] > 0
    df["h1_bull_np"] = df["h1_norm_ema_spread_20_50"] > 0

    df["state_np"] = (
        np.where(df["d1_bull_np"], "BULL", "BEAR") + "_" +
        np.where(df["h4_bull_np"], "BULL", "BEAR") + "_" +
        np.where(df["h1_bull_np"], "BULL", "BEAR")
    )
    df["prev_state_np"] = df["state_np"].shift(1)

    times = df["time"].values
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr_15"].values
    hours = df["time"].dt.hour.values
    dows = df["time"].dt.dayofweek.values
    st_np = df["state_np"].values
    p_st_np = df["prev_state_np"].values
    p_m1_arr = df["p_m1"].values
    p_m3_arr = df["p_m3"].values
    p_sm1_arr = df["p_sm1"].values
    p_sm3_arr = df["p_sm3"].values
    l_sw_arr = df["is_long_sweep"].values
    s_sw_arr = df["is_short_sweep"].values

    def simulate_dual_system(enable_m1m3=True, enable_sm1=True, m3_gate=0.48, sm_composite_gate=0.50):
        trades = []
        last_exit_m1 = -1
        last_exit_sm = -1

        for i in range(100, N - 1):
            hr = hours[i]
            dow = dows[i]

            # Global shields
            if dow == 6: continue
            if dow == 4 and hr >= 15: continue

            # -------------------------------------------------------------
            # Engine 1: NY Core Alpha (M1 + M3)
            # -------------------------------------------------------------
            if enable_m1m3 and (12 <= hr <= 17) and (i > last_exit_m1):
                c_st = st_np[i]
                p_st = p_st_np[i]
                sig = None
                if p_st == "BULL_BULL_BEAR" and c_st == "BULL_BULL_BULL": sig = "BUY"
                elif p_st == "BEAR_BEAR_BULL" and c_st == "BEAR_BEAR_BEAR": sig = "SELL"
                elif p_st == "BEAR_BEAR_BEAR" and c_st == "BEAR_BEAR_BULL": sig = "SELL"

                if sig is not None:
                    raw_p = p_m1_arr[i]
                    dir_p = raw_p if sig == "BUY" else (1.0 - raw_p)
                    m3_conf = p_m3_arr[i]

                    # M3 confluence gate
                    if m3_conf >= m3_gate:
                        # Linear conviction sizing
                        size = float(np.clip(1.0 + 5.0 * (dir_p - 0.50), 0.3, 1.5))
                        e_bar = i + 1
                        cur_atr = atrs[i] if atrs[i] > 0.0005 else 0.0010
                        sl_dist = 1.5 * cur_atr
                        tp_dist = 2.5 * cur_atr
                        p_open = opens[e_bar]
                        entry_p = p_open + SPREAD_VAL if sig == "BUY" else p_open
                        sl_p = entry_p - sl_dist if sig == "BUY" else entry_p + sl_dist + SPREAD_VAL
                        tp_p = entry_p + tp_dist if sig == "BUY" else entry_p - tp_dist + SPREAD_VAL

                        exit_idx = None
                        unscaled_r = 0.0
                        for k in range(e_bar, min(e_bar + 16, N)):
                            cur_h = highs[k]; cur_l = lows[k]
                            if dows[k] == 4 and hours[k] >= 19:
                                cur_c = closes[k]
                                diff = (cur_c - entry_p) if sig == "BUY" else (entry_p - (cur_c + SPREAD_VAL))
                                unscaled_r = diff / sl_dist; exit_idx = k; break
                            if sig == "BUY":
                                if cur_l <= sl_p: unscaled_r = -1.0; exit_idx = k; break
                                elif cur_h >= tp_p: unscaled_r = 2.5 / 1.5; exit_idx = k; break
                            else:
                                if (cur_h + SPREAD_VAL) >= sl_p: unscaled_r = -1.0; exit_idx = k; break
                                elif (cur_l + SPREAD_VAL) <= tp_p: unscaled_r = 2.5 / 1.5; exit_idx = k; break
                        else:
                            exit_idx = min(e_bar + 15, N - 1)
                            cur_c = closes[exit_idx]
                            diff = (cur_c - entry_p) if sig == "BUY" else (entry_p - (cur_c + SPREAD_VAL))
                            unscaled_r = diff / sl_dist

                        entry_dt = times[e_bar]
                        is_oos = (pd.to_datetime(entry_dt, utc=True) >= pd.to_datetime("2022-01-01", utc=True))
                        trades.append({
                            "engine": "NY_CORE_ALPHA",
                            "time": entry_dt,
                            "side": sig,
                            "net_r": unscaled_r * size,
                            "is_oos": is_oos
                        })
                        last_exit_m1 = exit_idx

            # -------------------------------------------------------------
            # Engine 2: Normalized SM1 Swing Alpha (Sweep Rejection)
            # -------------------------------------------------------------
            if enable_sm1 and (11 <= hr <= 17) and (i > last_exit_sm):
                sig_sm = None
                if l_sw_arr[i] == 1: sig_sm = "BUY"
                elif s_sw_arr[i] == 1: sig_sm = "SELL"

                if sig_sm is not None:
                    p_sm1 = p_sm1_arr[i]
                    p_sm3 = p_sm3_arr[i]
                    comp_sm = 0.60 * p_sm1 + 0.40 * p_sm3

                    if comp_sm >= sm_composite_gate:
                        e_bar = i + 1
                        cur_atr = atrs[i] if atrs[i] > 0.0005 else 0.0010
                        sl_dist = 1.5 * cur_atr
                        tp_dist = 2.0 * cur_atr
                        p_open = opens[e_bar]
                        entry_p = p_open + SPREAD_VAL if sig_sm == "BUY" else p_open
                        sl_p = entry_p - sl_dist if sig_sm == "BUY" else entry_p + sl_dist + SPREAD_VAL
                        tp_p = entry_p + tp_dist if sig_sm == "BUY" else entry_p - tp_dist + SPREAD_VAL

                        exit_idx = None
                        unscaled_r = 0.0
                        for k in range(e_bar, min(e_bar + 24, N)):
                            cur_h = highs[k]; cur_l = lows[k]
                            if dows[k] == 4 and hours[k] >= 19:
                                cur_c = closes[k]
                                diff = (cur_c - entry_p) if sig_sm == "BUY" else (entry_p - (cur_c + SPREAD_VAL))
                                unscaled_r = diff / sl_dist; exit_idx = k; break
                            if sig_sm == "BUY":
                                if cur_l <= sl_p: unscaled_r = -1.0; exit_idx = k; break
                                elif cur_h >= tp_p: unscaled_r = 2.0 / 1.5; exit_idx = k; break
                            else:
                                if (cur_h + SPREAD_VAL) >= sl_p: unscaled_r = -1.0; exit_idx = k; break
                                elif (cur_l + SPREAD_VAL) <= tp_p: unscaled_r = 2.0 / 1.5; exit_idx = k; break
                        else:
                            exit_idx = min(e_bar + 23, N - 1)
                            cur_c = closes[exit_idx]
                            diff = (cur_c - entry_p) if sig_sm == "BUY" else (entry_p - (cur_c + SPREAD_VAL))
                            unscaled_r = diff / sl_dist

                        entry_dt = times[e_bar]
                        is_oos = (pd.to_datetime(entry_dt, utc=True) >= pd.to_datetime("2022-01-01", utc=True))
                        trades.append({
                            "engine": "SM1_SWING_ALPHA",
                            "time": entry_dt,
                            "side": sig_sm,
                            "net_r": unscaled_r * 1.0,
                            "is_oos": is_oos
                        })
                        last_exit_sm = exit_idx

        tdf = pd.DataFrame(trades)
        return tdf

    def summarize(tdf):
        if len(tdf) == 0:
            return {"12y_trds": 0, "12y_net": 0, "12y_pf": 0, "12y_wr": 0, "12y_dd": 0,
                    "oos_trds": 0, "oos_net": 0, "oos_pf": 0, "oos_wr": 0, "oos_dd": 0}
        w12 = tdf[tdf["net_r"] > 0]["net_r"].sum()
        l12 = abs(tdf[tdf["net_r"] <= 0]["net_r"].sum())
        wr12 = (tdf["net_r"] > 0).mean() * 100.0
        pf12 = w12 / l12 if l12 > 0 else 99.0
        c12 = tdf["net_r"].cumsum()
        dd12 = (c12.cummax() - c12).max()

        oos = tdf[tdf["is_oos"]].copy()
        wo = oos[oos["net_r"] > 0]["net_r"].sum() if len(oos) > 0 else 0
        lo = abs(oos[oos["net_r"] <= 0]["net_r"].sum()) if len(oos) > 0 else 1
        wro = (oos["net_r"] > 0).mean() * 100.0 if len(oos) > 0 else 0
        pfo = wo / lo if lo > 0 else 99.0
        co = oos["net_r"].cumsum() if len(oos) > 0 else pd.Series([0])
        ddo = (co.cummax() - co).max() if len(oos) > 0 else 0

        return {
            "12y_trds": len(tdf), "12y_net": tdf["net_r"].sum(), "12y_pf": pf12, "12y_wr": wr12, "12y_dd": dd12,
            "oos_trds": len(oos), "oos_net": oos["net_r"].sum() if len(oos) > 0 else 0, "oos_pf": pfo, "oos_wr": wro, "oos_dd": ddo
        }

    # Calibrate empirical thresholds from in-sample distributions
    m3_median = float(np.percentile(df.loc[train_mask, "p_m3"], 50))
    sm_comp_train = 0.60 * df.loc[sm1_train_mask, "p_sm1"] + 0.40 * df.loc[sm1_train_mask, "p_sm3"]
    sm_median = float(np.percentile(sm_comp_train, 50))

    print(f"\nEmpirical Model Medians on Train Set:")
    print(f"  • M3 Attainability Median: {m3_median:.4f}")
    print(f"  • SM Composite Median:    {sm_median:.4f}")

    # Run simulations
    configs = [
        ("1. NY Core Alpha (M1 Alone - Baseline)", True, False, 0.0, 0.0),
        ("2. NY Core Alpha (M1 + Normalized M3 Gate)", True, False, m3_median, 0.0),
        ("3. SM1 Swing Alpha (Normalized SM1+SM3 Sweeps)", False, True, 0.0, sm_median),
        ("4. Unified Portfolio (NY Core + SM1 Swings)", True, True, m3_median, sm_median),
    ]

    sim_res = []
    sim_dfs = {}
    print(f"\n{'Strategy Architecture':<50} | {'12Y Trds':<8} | {'12Y Net R':<10} | {'12Y PF':<6} | {'12Y WR':<6} | {'12Y DD':<7} | {'OOS Trds':<8} | {'OOS Net R':<10} | {'OOS PF':<6} | {'OOS WR'}")
    print("-" * 135)

    for label, e_m, e_s, m3_g, sm_g in configs:
        tdf = simulate_dual_system(enable_m1m3=e_m, enable_sm1=e_s, m3_gate=m3_g, sm_composite_gate=sm_g)
        m = summarize(tdf)
        sim_res.append({"name": label, **m})
        sim_dfs[label] = tdf
        print(f"{label:<50} | {m['12y_trds']:<8d} | {m['12y_net']:<+10.1f} | {m['12y_pf']:<6.2f} | {m['12y_wr']:<5.1f}% | {m['12y_dd']:<7.1f} | {m['oos_trds']:<8d} | {m['oos_net']:<+10.1f} | {m['oos_pf']:<6.2f} | {m['oos_wr']:.1f}%")

    # =========================================================================
    # 7. GENERATE VISUAL DASHBOARD
    # =========================================================================
    print("\nGenerating ecosystem dashboard charts...")
    fig, axes = plt.subplots(2, 2, figsize=(17, 12), dpi=150)
    fig.patch.set_facecolor('#0B0E14')

    for ax_row in axes:
        for ax in ax_row:
            ax.set_facecolor('#111622')
            ax.tick_params(colors='#A0AEC0', labelsize=10)
            for spine in ax.spines.values():
                spine.set_color('#2D3748')

    # Panel 1: Model Statistical Generalization Gaps (Train vs OOS AUC)
    ax1 = axes[0, 0]
    m_names = ["M1 (Impulse)", "M3 (Quality)", "SM1 (Sweep)", "SM3 (Horizon)"]
    tr_aucs = [auc_tr_m1, auc_tr_m3, auc_tr_sm1, auc_tr_sm3]
    te_aucs = [auc_te_m1, auc_te_m3, auc_te_sm1, auc_te_sm3]
    x_pos = np.arange(len(m_names))
    width = 0.35
    ax1.bar(x_pos - width/2, tr_aucs, width=width, color='#4FC3F7', label='Train AUC (2014-2021)', alpha=0.85)
    ax1.bar(x_pos + width/2, te_aucs, width=width, color='#00E676', label='Blind OOS AUC (2022-2026)', alpha=0.85)
    ax1.axhline(0.50, color='#A0AEC0', linestyle=':', label='Random Guess (0.50)')
    ax1.set_title("Normalized Models: Generalization Check (Train vs Blind OOS)", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax1.set_ylabel("ROC AUC Score", color='#A0AEC0', fontsize=10)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(m_names, color='#E2E8F0', fontsize=10)
    ax1.set_ylim(0.48, 0.62)
    ax1.grid(color='#2D3748', linestyle='--', alpha=0.5)
    ax1.legend(facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0')

    # Panel 2: Cumulative Equity Curves (12-Year: 2014-2026)
    ax2 = axes[0, 1]
    cols = {
        '1. NY Core Alpha (M1 Alone - Baseline)': '#A0AEC0',
        '2. NY Core Alpha (M1 + Normalized M3 Gate)': '#00E5FF',
        '3. SM1 Swing Alpha (Normalized SM1+SM3 Sweeps)': '#FFD700',
        '4. Unified Portfolio (NY Core + SM1 Swings)': '#00E676'
    }
    for label, col in cols.items():
        tdf = sim_dfs[label]
        if len(tdf) > 0 and "time" in tdf.columns:
            tdf_sorted = tdf.sort_values("time")
            ax2.plot(tdf_sorted["time"], tdf_sorted["net_r"].cumsum(), label=label[:36], color=col, linewidth=2.0)
    ax2.set_title("12-Year Cumulative Net Profit (2014-2026)", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax2.set_ylabel("Cumulative Alpha (R)", color='#A0AEC0', fontsize=10)
    ax2.grid(color='#2D3748', linestyle='--', alpha=0.5)
    ax2.legend(facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0', fontsize=8)

    # Panel 3: Blind Out-Of-Sample Equity Curves (2022-2026)
    ax3 = axes[1, 0]
    for label, col in cols.items():
        tdf = sim_dfs[label]
        if len(tdf) > 0 and "is_oos" in tdf.columns:
            oos = tdf[tdf["is_oos"]]
            if len(oos) > 0 and "time" in oos.columns:
                oos_sorted = oos.sort_values("time")
                ax3.plot(oos_sorted["time"], oos_sorted["net_r"].cumsum(), label=label[:36], color=col, linewidth=2.0)
    ax3.set_title("Blind Out-Of-Sample Equity Curves (2022-2026)", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax3.set_ylabel("OOS Alpha (R)", color='#A0AEC0', fontsize=10)
    ax3.grid(color='#2D3748', linestyle='--', alpha=0.5)
    ax3.legend(facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0', fontsize=8)

    # Panel 4: Profit Factor & Max DD Comparison
    ax4 = axes[1, 1]
    lbls = ["NY Core (M1)", "NY Core (M1+M3)", "SM1 Swings", "Unified"]
    oos_pfs = [m["oos_pf"] for m in sim_res]
    dds = [m["12y_dd"] for m in sim_res]
    k_len = len(lbls)

    bars = ax4.bar(np.arange(k_len) - 0.2, oos_pfs, width=0.38, color='#00E676', alpha=0.85, label='OOS Profit Factor')
    ax4_twin = ax4.twinx()
    ax4_twin.tick_params(colors='#A0AEC0', labelsize=10)
    bars_dd = ax4_twin.bar(np.arange(k_len) + 0.2, dds, width=0.38, color='#FF5252', alpha=0.85, label='12Y Max DD (R)')
    ax4.set_title("OOS Profit Factor & 12-Year Max Drawdown", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax4.set_xticks(range(k_len))
    ax4.set_xticklabels(lbls, color='#E2E8F0', fontsize=9)
    ax4.set_ylabel("Profit Factor", color='#00E676', fontsize=10)
    ax4_twin.set_ylabel("Max Drawdown (R)", color='#FF5252', fontsize=10)
    ax4.grid(color='#2D3748', linestyle='--', alpha=0.5)

    plt.tight_layout()
    chart_path = PROJECT_ROOT / "research" / "usdcad_normalized_ecosystem_study.png"
    plt.savefig(chart_path, dpi=150)
    plt.close()
    print(f"\nSaved ecosystem chart: {chart_path}")

    # Copy to brain artifact directory
    brain_chart = Path(r"C:\Users\amitr\.gemini\antigravity\brain\5b4b00c0-014c-4ad8-bb8b-8c932deddc0a\usdcad_normalized_ecosystem_study.png")
    import shutil
    shutil.copy(chart_path, brain_chart)
    print(f"Copied chart to brain artifact: {brain_chart}")

if __name__ == "__main__":
    run_ecosystem_lab()
