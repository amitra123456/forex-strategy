"""
EUR/JPY EEI MTF Bull/Bear Overlay Laboratory
============================================
Evaluates the 5-Layer MTF Bull/Bear Model on top of high-conviction
EUR/JPY EEI early ignition geometries.
Finds the empirical sweet spots for maximum Profit Factor, Win Rate, and Drawdown suppression.
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')
import os
import joblib
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
BRAIN_DIR = Path(r"C:\Users\amitr\.gemini\antigravity\brain\5b4b00c0-014c-4ad8-bb8b-8c932deddc0a")
BRAIN_DIR.mkdir(parents=True, exist_ok=True)

PIP_MULT = 100.0   # 1 pip = 0.01
SPREAD_VAL = 0.012 # 1.2 pips

def run_overlay_study():
    print("=" * 105)
    print("🎯 EUR/JPY EEI MTF BULL/BEAR OVERLAY LABORATORY")
    print("=" * 105)

    data_path = PROJECT_ROOT / "data" / "processed" / "eurjpy_mtf_features_12y.parquet"
    if not data_path.exists():
        data_path = PROJECT_ROOT / "data" / "processed" / "eurjpy_mtf_features.parquet"

    df = pd.read_parquet(data_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    N = len(df)
    c = df["close"].values
    o = df["open"].values
    h = df["high"].values
    l = df["low"].values
    v = df["volume"].values
    times = df["time"].values
    years = df["time"].dt.year.values

    train_mask = (years <= 2021)
    test_mask = (years >= 2022)

    total_years = (times[-1] - times[0]) / np.timedelta64(1, "D") / 365.25
    oos_years = (times[test_mask][-1] - times[test_mask][0]) / np.timedelta64(1, "D") / 365.25

    if "atr_15" in df.columns:
        atr = df["atr_15"].values
    else:
        tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
        tr[0] = h[0] - l[0]
        atr = pd.Series(tr).rolling(14).mean().bfill().values
    atr = np.maximum(atr, 0.04)

    # 1. Swings
    swings = []
    direction = 1
    start_idx = 0
    start_p = l[0]
    ext_idx = 0
    ext_p = h[0]

    for i in range(1, N):
        cur_atr = atr[i]
        retrace_dist = 1.5 * cur_atr
        if direction == 1:
            if h[i] > ext_p:
                ext_p = h[i]; ext_idx = i
            elif (ext_p - l[i]) >= retrace_dist:
                mag = ext_p - start_p
                start_atr = atr[start_idx]
                mag_atr = mag / start_atr
                if ext_idx > start_idx:
                    swings.append({
                        "dir": "BULL", "start_idx": start_idx, "end_idx": ext_idx,
                        "start_p": start_p, "end_p": ext_p, "mag_atr": mag_atr,
                        "is_4_0atr": mag_atr >= 4.00,
                        "is_4_5atr": mag_atr >= 4.50
                    })
                direction = -1; start_idx = ext_idx; start_p = ext_p; ext_idx = i; ext_p = l[i]
        else:
            if l[i] < ext_p:
                ext_p = l[i]; ext_idx = i
            elif (h[i] - ext_p) >= retrace_dist:
                mag = start_p - ext_p
                start_atr = atr[start_idx]
                mag_atr = mag / start_atr
                if ext_idx > start_idx:
                    swings.append({
                        "dir": "BEAR", "start_idx": start_idx, "end_idx": ext_idx,
                        "start_p": start_p, "end_p": ext_p, "mag_atr": mag_atr,
                        "is_4_0atr": mag_atr >= 4.00,
                        "is_4_5atr": mag_atr >= 4.50
                    })
                direction = 1; start_idx = ext_idx; start_p = ext_p; ext_idx = i; ext_p = h[i]

    # 2. Extract Candidates
    cand_records = []
    for s in swings:
        s_idx = s["start_idx"]; e_idx = s["end_idx"]; s_p = s["start_p"]; s_dir = s["dir"]
        is_succ_40 = int(s["is_4_0atr"])
        is_succ_45 = int(s["is_4_5atr"])

        for k in range(s_idx + 1, min(s_idx + 9, e_idx + 1)):
            cur_atr = atr[k]
            dist = (c[k] - s_p) / cur_atr if s_dir == "BULL" else (s_p - c[k]) / cur_atr
            if 0.35 <= dist <= 1.50:
                cand_records.append({
                    "bar_idx": k,
                    "time": times[k],
                    "dir": s_dir,
                    "target_4_0atr": is_succ_40,
                    "target_4_5atr": is_succ_45,
                    "year": years[k],
                    "is_train": train_mask[k],
                    "is_oos": test_mask[k]
                })
                break

    cand_df = pd.DataFrame(cand_records)

    # 3. Load Trained Model Bundle or retrain
    bundle_path = PROJECT_ROOT / "models" / "eurjpy_4_0atr_early_detection_bundle.joblib"
    if bundle_path.exists():
        bundle = joblib.load(bundle_path)
        clf = bundle["model"]
        feature_cols = bundle["feature_cols"]
        dir_sensitive_cols = bundle["dir_sensitive_cols"]
    else:
        raise FileNotFoundError("Model bundle not found. Please run eurjpy_early_ignition_lab.py first.")

    # Build features for inference
    bar_indices = cand_df["bar_idx"].values
    cand_dirs = cand_df["dir"].values
    dir_multiplier = np.where(cand_dirs == "BULL", 1.0, -1.0)

    # Compute missing indicators if needed
    for k in [1, 2, 3, 5]:
        if f"norm_ret_{k}b" not in df.columns:
            df[f"norm_ret_{k}b"] = pd.Series(c).diff(k).values / (atr * np.sqrt(k) + 1e-9)
    if "norm_accel_1b" not in df.columns:
        df["norm_accel_1b"] = pd.Series(df["norm_ret_1b"]).diff(1).fillna(0).values

    rng = np.maximum(h - l, 1e-9)
    if "norm_body" not in df.columns:
        df["norm_body"] = np.abs(c - o) / (atr + 1e-9)
    if "close_loc" not in df.columns:
        df["close_loc"] = (c - l) / rng
    if "upper_wick_ratio" not in df.columns:
        df["upper_wick_ratio"] = (h - np.maximum(o, c)) / (atr + 1e-9)
    if "lower_wick_ratio" not in df.columns:
        df["lower_wick_ratio"] = (np.minimum(o, c) - l) / (atr + 1e-9)

    needed_cols = [col for col in feature_cols if col not in ["thrust_rejection_wick", "counter_wick"]]
    for col in needed_cols:
        if col not in df.columns:
            df[col] = 0.0

    X_raw = df.loc[bar_indices, needed_cols + ["upper_wick_ratio", "lower_wick_ratio"]].fillna(0).replace([np.inf, -np.inf], 0).copy()
    X_raw.reset_index(drop=True, inplace=True)

    for col in dir_sensitive_cols:
        if col in X_raw.columns:
            X_raw[col] = X_raw[col].values * dir_multiplier

    if "rsi_norm" in X_raw.columns:
        X_raw["rsi_norm"] = X_raw["rsi_norm"].values * dir_multiplier
    if "close_loc" in X_raw.columns:
        X_raw["close_loc"] = np.where(cand_dirs == "BULL", X_raw["close_loc"].values, 1.0 - X_raw["close_loc"].values)

    thrust_wick = np.where(cand_dirs == "BULL", X_raw["lower_wick_ratio"].values, X_raw["upper_wick_ratio"].values)
    counter_wick = np.where(cand_dirs == "BULL", X_raw["upper_wick_ratio"].values, X_raw["lower_wick_ratio"].values)
    X_raw["thrust_rejection_wick"] = thrust_wick
    X_raw["counter_wick"] = counter_wick

    X_eval = X_raw[feature_cols].values
    cand_df["prob_eei"] = clf.predict_proba(X_eval)[:, 1]

    # Precompute M1 Directional Edge
    from analysis.simulation_engine import compute_ml_probabilities
    m1_probs = compute_ml_probabilities(df, "EURJPY", "M15")
    cand_m1 = []
    for idx, row in cand_df.iterrows():
        b_idx = int(row["bar_idx"])
        is_bull = (row["dir"] == "BULL")
        p1 = m1_probs[b_idx] if b_idx < len(m1_probs) else 0.50
        cand_m1.append(p1 * 100.0 if is_bull else (1.0 - p1) * 100.0)
    cand_df["m1_edge"] = cand_m1

    # Load MTF Models
    mtf_path = PROJECT_ROOT / "models" / "live" / "EURJPY_MTF_models.joblib"
    mtf_bundle = joblib.load(mtf_path)
    p_d1 = mtf_bundle["clf_d1"].predict_proba(df[mtf_bundle["d1_features"]].values)[:, 1]
    p_h4 = mtf_bundle["clf_h4"].predict_proba(df[mtf_bundle["h4_features"]].values)[:, 1]
    p_h1 = mtf_bundle["clf_h1"].predict_proba(df[mtf_bundle["h1_features"]].values)[:, 1]

    cand_df["p_d1"] = [p_d1[int(b)] for b in cand_df["bar_idx"]]
    cand_df["p_h4"] = [p_h4[int(b)] for b in cand_df["bar_idx"]]
    cand_df["p_h1"] = [p_h1[int(b)] for b in cand_df["bar_idx"]]

    # Candidate Geometries to test with MTF Overlays
    test_geometries = [
        ("Geom 1: Elite Yield (SL 1.10 / TP 3.50 ATR | Cutoff 0.25 | M1 Edge >= 60%)", 1.10, 3.50, 0.25, 60.0),
        ("Geom 2: Top Profit Factor (SL 1.10 / TP 4.00 ATR | Cutoff 0.25 | M1 Edge >= 60%)", 1.10, 4.00, 0.25, 60.0),
        ("Geom 3: Robust Velocity (SL 1.20 / TP 3.50 ATR | Cutoff 0.25 | M1 Edge >= 60%)", 1.20, 3.50, 0.25, 60.0),
        ("Geom 4: High Reliability (SL 1.30 / TP 3.50 ATR | Cutoff 0.30 | M1 Edge >= 55%)", 1.30, 3.50, 0.30, 55.0),
        ("Geom 5: Active Asymmetric (SL 1.20 / TP 3.00 ATR | Cutoff 0.30 | M1 Edge >= 52%)", 1.20, 3.00, 0.30, 52.0),
    ]

    all_overlay_results = []

    for geom_name, sl_m, tp_m, cut_m, m1_m in test_geometries:
        print(f"\n--- Testing MTF Overlays on {geom_name} ---")

        # Simulate trades for this geometry
        outcomes = []
        max_hold_bars = 24
        for _, row in cand_df.iterrows():
            b_idx = int(row["bar_idx"])
            is_bull = (row["dir"] == "BULL")
            cur_atr = atr[b_idx]

            entry_p = c[b_idx] + (SPREAD_VAL/2.0 if is_bull else -SPREAD_VAL/2.0)
            sl_dist = sl_m * cur_atr
            tp_dist = tp_m * cur_atr

            sl_p = entry_p - sl_dist if is_bull else entry_p + sl_dist
            tp_p = entry_p + tp_dist if is_bull else entry_p - tp_dist

            trade_res = 0.0
            resolved = False
            for step in range(1, max_hold_bars + 1):
                f_idx = b_idx + step
                if f_idx >= N:
                    break
                h_k = h[f_idx]
                l_k = l[f_idx]

                if is_bull:
                    if l_k <= sl_p and h_k >= tp_p:
                        trade_res = -1.0; resolved = True; break
                    elif l_k <= sl_p:
                        trade_res = -1.0; resolved = True; break
                    elif h_k >= tp_p:
                        trade_res = tp_m / sl_m; resolved = True; break
                else:
                    if h_k >= sl_p and l_k <= tp_p:
                        trade_res = -1.0; resolved = True; break
                    elif h_k >= sl_p:
                        trade_res = -1.0; resolved = True; break
                    elif l_k <= tp_p:
                        trade_res = tp_m / sl_m; resolved = True; break

            if not resolved:
                f_idx = min(b_idx + max_hold_bars, N - 1)
                exit_p = c[f_idx] - (SPREAD_VAL/2.0 if is_bull else -SPREAD_VAL/2.0)
                gain = (exit_p - entry_p) if is_bull else (entry_p - exit_p)
                trade_res = gain / (sl_dist + 1e-9)

            outcomes.append(trade_res)

        cand_df["trade_r"] = outcomes
        cand_df["is_win"] = (cand_df["trade_r"] > 0).astype(int)

        base_mask = (cand_df["prob_eei"] >= cut_m) & (cand_df["m1_edge"] >= m1_m)

        is_bull = (cand_df["dir"] == "BULL")
        is_bear = (cand_df["dir"] == "BEAR")

        d1_bull = (is_bull & (cand_df["p_d1"] >= 0.50)) | (is_bear & (cand_df["p_d1"] <= 0.50))
        h4_bull = (is_bull & (cand_df["p_h4"] >= 0.50)) | (is_bear & (cand_df["p_h4"] <= 0.50))
        h4_strong = (is_bull & (cand_df["p_h4"] >= 0.53)) | (is_bear & (cand_df["p_h4"] <= 0.47))
        h1_bull = (is_bull & (cand_df["p_h1"] >= 0.50)) | (is_bear & (cand_df["p_h1"] <= 0.50))

        # Anti-Adverse Shields
        h4_shield = ~((is_bull & (cand_df["p_h4"] < 0.40)) | (is_bear & (cand_df["p_h4"] > 0.60)))
        d1_shield = ~((is_bull & (cand_df["p_d1"] < 0.40)) | (is_bear & (cand_df["p_d1"] > 0.60)))
        dual_shield = h4_shield & d1_shield

        # Sniper Patterns
        sniper_continuation = d1_bull & h4_bull & h1_bull
        sniper_deep_pullback = d1_bull & h4_bull & (~h1_bull)
        sniper_elite_4 = sniper_continuation | sniper_deep_pullback

        overlay_defs = [
            ("Base (No MTF)", pd.Series(True, index=cand_df.index)),
            ("Layer 3: H4 Strong TrendNet (p_h4 >= 0.50)", h4_bull),
            ("Layer 3: H4 High Conviction (p_h4 >= 0.53)", h4_strong),
            ("Layer 4: H1 TrendNet (p_h1 >= 0.50)", h1_bull),
            ("Layer 2: D1 TrendNet (p_d1 >= 0.50)", d1_bull),
            ("Dual Confluence: D1 + H4 Aligned", d1_bull & h4_bull),
            ("Triple Confluence: D1 + H4 + H1 Aligned", sniper_continuation),
            ("Sniper Deep Pullback (BULL2_BEAR1)", sniper_deep_pullback),
            ("Symmetric Elite 4 (Continuation + Pullback)", sniper_elite_4),
            ("H4 Anti-Adverse Shield (Veto <0.40)", h4_shield),
            ("Dual D1+H4 Anti-Adverse Shield", dual_shield),
        ]

        base_pf = None
        for ov_name, ov_mask in overlay_defs:
            sub = cand_df[base_mask & ov_mask]
            oos_sub = sub[sub["is_oos"]]
            n_oos = len(oos_sub)
            n_tot = len(sub)

            if n_oos == 0:
                continue

            oos_tr_yr = n_oos / oos_years
            oos_wr = (oos_sub["is_win"].mean() * 100.0)
            oos_wins = oos_sub[oos_sub["trade_r"] > 0]["trade_r"].sum()
            oos_losses = abs(oos_sub[oos_sub["trade_r"] < 0]["trade_r"].sum())
            oos_pf = (oos_wins / oos_losses) if oos_losses > 0 else 99.0
            oos_net = oos_sub["trade_r"].sum()

            tot_net = sub["trade_r"].sum()
            cum = np.cumsum(sub["trade_r"].values)
            peaks = np.maximum.accumulate(cum)
            dd = peaks - cum
            max_dd_r = float(np.max(dd)) if len(dd) > 0 else 0.0

            if base_pf is None:
                base_pf = oos_pf
            lift = oos_pf - base_pf

            all_overlay_results.append({
                "Geometry": geom_name.split(":")[0],
                "SL_TP": f"{sl_m:.2f} / {tp_m:.2f}",
                "Cutoff": cut_m,
                "M1_Edge": m1_m,
                "Overlay": ov_name,
                "Trades/Yr": round(oos_tr_yr, 1),
                "OOS Win Rate": f"{oos_wr:.1f}%",
                "OOS Profit Factor": round(oos_pf, 2),
                "PF Lift": f"{lift:+.2f}",
                "OOS Net Return": f"+{oos_net:.1f} R",
                "12Y Net Return": f"+{tot_net:.1f} R",
                "12Y Max DD": f"{max_dd_r:.1f} R"
            })

    res_df = pd.DataFrame(all_overlay_results)
    csv_path = BRAIN_DIR / "eurjpy_sweet_spot_overlay_results.csv"
    res_df.to_csv(csv_path, index=False)
    print(f"\nSaved all overlay results to {csv_path}")

    # Print top performers
    print("\n" + "="*115)
    print("TOP EUR/JPY SWEET SPOT OVERLAYS ACROSS ALL TESTED GEOMETRIES (SORTED BY OOS PF)")
    print("="*115)
    top_pfs = res_df.sort_values("OOS Profit Factor", ascending=False)
    cols_display = ["Geometry", "SL_TP", "Overlay", "Trades/Yr", "OOS Win Rate", "OOS Profit Factor", "PF Lift", "OOS Net Return", "12Y Max DD"]
    print(top_pfs.head(20)[cols_display].to_string(index=False))

if __name__ == "__main__":
    run_overlay_study()
