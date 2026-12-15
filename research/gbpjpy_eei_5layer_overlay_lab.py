"""
GBP/JPY Early Expansion Ignition (EEI) 5-Layer Bull/Bear Overlay Laboratory
===========================================================================
Objective: Systematically evaluate whether overlaying the 5-Layer Bull/Bear Model
(W1, D1, H4, H1, M15) improves the production GBP/JPY EEI Choice A strategy:
  Baseline: SL 1.10x ATR / TP 3.50x ATR (R:R 3.18) | Cutoff >= 0.20 | M1 Edge >= 60.0%
  Baseline OOS Metrics: 2.91 PF | 52.9% WR | +817.6 R OOS Alpha | +1,519.0 R 12Y Net Alpha

Overlays Tested:
1. Single-Layer Directional Agreement:
   - W1 Alignment (Macro Trend: w1_ret_4w / w1_macd_hist)
   - D1 TrendNet Alignment (clf_d1 >= 0.50 / <= 0.50)
   - H4 Strong TrendNet Alignment (clf_h4 >= 0.50 / <= 0.50)
   - H1 Turn Alignment (clf_h1 >= 0.50 / <= 0.50)
   - M15 Micro Trend Alignment (clf_m15 >= 0.50 / <= 0.50)
2. Multi-Layer Confluence Gates:
   - D1 + H4 Dual Alignment
   - H4 + H1 Dual Alignment
   - D1 + H4 + H1 Triple Alignment
   - Full 4-Tier ML Alignment (D1 + H4 + H1 + M15)
   - Full 5-Layer Master Alignment (W1 + D1 + H4 + H1 + M15)
3. Anti-Counter-Trend Shields (Vetoing Severe Adverse Regimes):
   - D1 Adverse Shield (Veto BUY if p_d1 < 0.40, Veto SELL if p_d1 > 0.60)
   - H4 Adverse Shield (Veto BUY if p_h4 < 0.40, Veto SELL if p_h4 > 0.60)
   - D1 + H4 Dual Adverse Shield
   - D1 200 EMA Wall Shield (1.0x ATR Buffer)
4. Structural Regime Setups (Elite 4 MTF Patterns):
   - Pure Trend Continuation (BULL_BULL_BULL / BEAR_BEAR_BEAR)
   - Pullback Expansion (BULL_BULL_BEAR / BEAR_BEAR_BULL)
   - Symmetric Elite 4 (Continuation + Pullback)
5. Layer Score Count (>=2, >=3, >=4, 5 of 5 layers aligned)
6. Detailed metrics comparison, charts, and audit report.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.simulation_engine import compute_ml_probabilities

ARTIFACT_DIR = Path("C:/Users/amitr/.gemini/antigravity/brain/5b4b00c0-014c-4ad8-bb8b-8c932deddc0a")
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

PIP_MULT = 100.0   # 1 pip = 0.01 for GBP/JPY
SPREAD_VAL = 0.014 # 1.4 pips institutional spread

def run_5layer_overlay_lab():
    print("=" * 110)
    print("GBP/JPY EEI PRODUCTION STRATEGY: 5-LAYER BULL/BEAR OVERLAY LABORATORY")
    print("=" * 110)

    # 1. Load Data
    data_path = PROJECT_ROOT / "data" / "processed" / "gbpjpy_mtf_features_12y.parquet"
    if not data_path.exists():
        data_path = PROJECT_ROOT / "data" / "processed" / "gbpjpy_mtf_features.parquet"

    print(f"Loading historical dataset: {data_path}...")
    df = pd.read_parquet(data_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    N = len(df)
    c = df["close"].values
    o = df["open"].values
    h = df["high"].values
    l = df["low"].values
    times = df["time"].values
    years = df["time"].dt.year.values
    hours = df["time"].dt.hour.values
    dows = df["time"].dt.dayofweek.values

    train_mask = (years <= 2021)
    test_mask = (years >= 2022)

    if "atr_15" in df.columns:
        atr = df["atr_15"].values
    else:
        tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
        tr[0] = h[0] - l[0]
        atr = pd.Series(tr).rolling(14).mean().bfill().values
    atr = np.maximum(atr, 0.03)

    # 2. Load Models
    print("Loading Production Model Bundles...")
    eei_bundle_path = PROJECT_ROOT / "models" / "gbpjpy_4_5atr_early_detection_bundle.joblib"
    eei_bundle = joblib.load(eei_bundle_path)
    eei_model = eei_bundle["model"]
    feature_cols = eei_bundle["feature_cols"]
    dir_sensitive_cols = eei_bundle["dir_sensitive_cols"]

    mtf_bundle_path = PROJECT_ROOT / "models" / "live" / "GBPJPY_MTF_models.joblib"
    mtf_bundle = joblib.load(mtf_bundle_path)

    # 3. Compute 5-Layer Probabilities across all 318,054 bars
    print("Computing 5-Layer Bull/Bear probabilities across full dataset...")
    p_d1 = mtf_bundle["clf_d1"].predict_proba(df[mtf_bundle["d1_features"]].values)[:, 1]
    p_h4 = mtf_bundle["clf_h4"].predict_proba(df[mtf_bundle["h4_features"]].values)[:, 1]
    p_h1 = mtf_bundle["clf_h1"].predict_proba(df[mtf_bundle["h1_features"]].values)[:, 1]
    p_m15 = mtf_bundle["clf_m15"].predict_proba(df[mtf_bundle["m15_features"]].values)[:, 1]

    # Layer 1: W1 Trend
    w1_ret = df["w1_ret_4w"].values if "w1_ret_4w" in df.columns else np.zeros(N)
    w1_macd = df["w1_macd_hist"].values if "w1_macd_hist" in df.columns else np.zeros(N)
    w1_bull = (w1_ret > 0) | (w1_macd > 0)

    # D1 200 EMA Wall Shield
    d1_ema200 = df["d1_ema200"].values if "d1_ema200" in df.columns else c

    # 4. Extract Swings (>= 4.50x ATR) and Sample Early Candidates
    print("Extracting natural swings (1.5x ATR reversal threshold)...")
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
                        "is_4_5atr": mag_atr >= 4.50
                    })
                direction = 1; start_idx = ext_idx; start_p = ext_p; ext_idx = i; ext_p = h[i]

    print(f"Total Swings Extracted: {len(swings):,d} (>= 4.5x ATR: {sum(s['is_4_5atr'] for s in swings):,d})")

    candidate_records = []
    for s in swings:
        s_idx = s["start_idx"]; e_idx = s["end_idx"]; s_p = s["start_p"]; s_dir = s["dir"]
        is_success = int(s["is_4_5atr"])

        for k in range(s_idx + 1, min(s_idx + 9, e_idx + 1)):
            cur_atr = atr[k]
            dist_from_start = (c[k] - s_p) / cur_atr if s_dir == "BULL" else (s_p - c[k]) / cur_atr

            if 0.35 <= dist_from_start <= 1.50:
                candidate_records.append({
                    "bar_idx": k,
                    "time": times[k],
                    "dir": s_dir,
                    "dist_at_detection": dist_from_start,
                    "bars_from_start": k - s_idx,
                    "target_4_5atr": is_success,
                    "year": years[k],
                    "hour": hours[k],
                    "dow": dows[k],
                    "is_train": train_mask[k],
                    "is_oos": test_mask[k],
                    # 5-Layer Features at detection bar
                    "p_d1": p_d1[k],
                    "p_h4": p_h4[k],
                    "p_h1": p_h1[k],
                    "p_m15": p_m15[k],
                    "w1_bull": w1_bull[k],
                    "d1_ema200": d1_ema200[k]
                })
                break

    cand_df = pd.DataFrame(candidate_records)
    print(f"Total Early Candidates: {len(cand_df):,d} (Train: {cand_df['is_train'].sum():,d}, Blind OOS: {cand_df['is_oos'].sum():,d})")

    # 5. Compute EEI Model Probabilities and M1 Probabilities
    print("Evaluating EEI Directionally-Invariant Model predictions...")
    # Engineer feature matrix for candidates
    for k in [1, 2, 3, 5]:
        ret_k = pd.Series(c).diff(k).values
        df[f"norm_ret_{k}b"] = ret_k / (atr * np.sqrt(k) + 1e-9)
    df["norm_accel_1b"] = pd.Series(df["norm_ret_1b"]).diff(1).fillna(0).values

    rng = np.maximum(h - l, 1e-9)
    df["norm_body"] = np.abs(c - o) / (atr + 1e-9)
    df["close_loc"] = (c - l) / rng
    df["upper_wick_ratio"] = (h - np.maximum(o, c)) / (atr + 1e-9)
    df["lower_wick_ratio"] = (np.minimum(o, c) - l) / (atr + 1e-9)

    vol_s = pd.Series(df["volume"].values)
    df["vol_ratio_20"] = vol_s / (vol_s.rolling(20).mean() + 1e-6)
    df["vol_surge"] = (df["vol_ratio_20"] > 1.5).astype(int)

    bb_std = pd.Series(c).rolling(20).std().bfill().values
    df["bb_width_norm"] = (4.0 * bb_std) / (atr + 1e-9)
    atr_long = pd.Series(atr).rolling(96).mean().bfill().values
    df["atr_ratio"] = atr / (atr_long + 1e-9)

    ema20 = pd.Series(c).ewm(span=20, adjust=False).mean().values
    ema50 = pd.Series(c).ewm(span=50, adjust=False).mean().values
    ema200 = pd.Series(c).ewm(span=200, adjust=False).mean().values
    df["norm_dist_ema20"] = (c - ema20) / (atr + 1e-9)
    df["norm_dist_ema50"] = (c - ema50) / (atr * 1.5 + 1e-9)
    df["norm_dist_ema200"] = (c - ema200) / (atr * 2.5 + 1e-9)
    df["norm_ema_spread_20_50"] = (ema20 - ema50) / (atr + 1e-9)
    df["norm_ema_spread_50_200"] = (ema50 - ema200) / (atr * 2.0 + 1e-9)

    delta = pd.Series(c).diff()
    gain = delta.where(delta > 0, 0.0).rolling(14).mean().bfill()
    loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean().bfill()
    df["rsi_norm"] = ((100.0 - (100.0 / (1.0 + (gain / (loss + 1e-9))))) - 50.0) / 25.0

    ema12 = pd.Series(c).ewm(span=12, adjust=False).mean()
    ema26 = pd.Series(c).ewm(span=26, adjust=False).mean()
    macd_l = ema12 - ema26
    macd_h = macd_l - macd_l.ewm(span=9, adjust=False).mean()
    df["macd_norm"] = macd_h.values / (atr + 1e-9)

    df["hour"] = hours
    df["dayofweek"] = dows
    df["is_tokyo_session"] = ((hours >= 0) & (hours <= 6)).astype(int)
    df["is_london_open"] = ((hours >= 7) & (hours <= 11)).astype(int)
    df["is_ny_overlap"] = ((hours >= 12) & (hours <= 16)).astype(int)

    base_feature_cols = [
        "norm_ret_1b", "norm_ret_2b", "norm_ret_3b", "norm_ret_5b", "norm_accel_1b",
        "norm_body", "close_loc",
        "norm_dist_ema20", "norm_dist_ema50", "norm_dist_ema200",
        "norm_ema_spread_20_50", "norm_ema_spread_50_200",
        "vol_ratio_20", "vol_surge", "bb_width_norm", "atr_ratio", "rsi_norm", "macd_norm",
        "dist_h1_ema50_atr", "dist_h1_ema200_atr", "h1_ema_spread_20_50", "h1_macd_hist", "h1_ret_4b",
        "dist_h4_ema50_atr", "dist_h4_ema200_atr", "h4_ema_spread_20_50", "h4_macd_hist", "h4_ret_6b",
        "dist_d1_ema50_atr", "dist_d1_ema200_atr", "d1_ema_spread_20_50", "d1_ret_5d", "d1_ret_20d",
        "dist_w1_ema50_atr", "dist_w1_ema200_atr", "w1_ema_spread_20_50",
        "hour", "dayofweek", "is_tokyo_session", "is_london_open", "is_ny_overlap"
    ]

    bar_indices = cand_df["bar_idx"].values
    cand_dirs = cand_df["dir"].values
    dir_multiplier = np.where(cand_dirs == "BULL", 1.0, -1.0)

    X_raw = df.loc[bar_indices, base_feature_cols + ["upper_wick_ratio", "lower_wick_ratio"]].fillna(0).replace([np.inf, -np.inf], 0).copy()

    for col in dir_sensitive_cols:
        X_raw[col] = X_raw[col].values * dir_multiplier

    X_raw["rsi_norm"] = X_raw["rsi_norm"].values * dir_multiplier
    X_raw["close_loc"] = np.where(cand_dirs == "BULL", X_raw["close_loc"].values, 1.0 - X_raw["close_loc"].values)

    thrust_wick = np.where(cand_dirs == "BULL", X_raw["lower_wick_ratio"].values, X_raw["upper_wick_ratio"].values)
    counter_wick = np.where(cand_dirs == "BULL", X_raw["upper_wick_ratio"].values, X_raw["lower_wick_ratio"].values)
    X_raw["thrust_rejection_wick"] = thrust_wick
    X_raw["counter_wick"] = counter_wick

    X_eval = X_raw[feature_cols].values
    cand_df["prob_eei"] = eei_model.predict_proba(X_eval)[:, 1]

    # Precompute M1 Directional Edge
    print("Computing M1 Microstructure Edge...")
    m1_probs = compute_ml_probabilities(df, "GBPJPY", "M15")
    cand_m1 = []
    for idx, row in cand_df.iterrows():
        b_idx = int(row["bar_idx"])
        is_bull = (row["dir"] == "BULL")
        p1 = m1_probs[b_idx] if b_idx < len(m1_probs) else 0.50
        cand_m1.append(p1 * 100.0 if is_bull else (1.0 - p1) * 100.0)
    cand_df["m1_edge"] = cand_m1

    # 6. Simulate Choice A Trade Outcomes (SL 1.10x, TP 3.50x, Max Hold 24)
    print("Simulating trade outcomes for Choice A geometry (SL: 1.10x / TP: 3.50x ATR)...")
    sl_mult = 1.10
    tp_mult = 3.50
    max_hold = 24
    outcomes = []

    for idx, row in cand_df.iterrows():
        b_idx = int(row["bar_idx"])
        is_bull = (row["dir"] == "BULL")
        cur_atr = atr[b_idx]
        entry_p = c[b_idx] + (SPREAD_VAL/2.0 if is_bull else -SPREAD_VAL/2.0)
        sl_dist = sl_mult * cur_atr
        tp_dist = tp_mult * cur_atr

        if is_bull:
            sl_p = entry_p - sl_dist
            tp_p = entry_p + tp_dist
        else:
            sl_p = entry_p + sl_dist
            tp_p = entry_p - tp_dist

        trade_res = 0.0
        resolved = False
        for step in range(1, max_hold + 1):
            f_idx = b_idx + step
            if f_idx >= N:
                break
            h_k = h[f_idx]
            l_k = l[f_idx]

            if is_bull:
                hit_tp = (h_k >= tp_p)
                hit_sl = (l_k <= sl_p)
                if hit_tp and hit_sl:
                    trade_res = -1.0; resolved = True; break
                elif hit_tp:
                    trade_res = (tp_mult / sl_mult); resolved = True; break
                elif hit_sl:
                    trade_res = -1.0; resolved = True; break
            else:
                hit_tp = (l_k <= tp_p)
                hit_sl = (h_k >= sl_p)
                if hit_tp and hit_sl:
                    trade_res = -1.0; resolved = True; break
                elif hit_tp:
                    trade_res = (tp_mult / sl_mult); resolved = True; break
                elif hit_sl:
                    trade_res = -1.0; resolved = True; break

        if not resolved:
            final_c = c[min(b_idx + max_hold, N - 1)]
            pip_diff = (final_c - entry_p) if is_bull else (entry_p - final_c)
            trade_res = pip_diff / (sl_dist + 1e-9)

        outcomes.append(trade_res)

    cand_df["trade_r"] = outcomes

    # Session Filter: London & NY Overlap (06:00 - 18:00 UTC)
    cand_df["session_ok"] = (cand_df["hour"] >= 6) & (cand_df["hour"] <= 18) & ~((cand_df["dow"] == 6) | ((cand_df["dow"] == 4) & (cand_df["hour"] >= 19)))

    # Base Filter: Choice A Production Settings
    base_mask = (cand_df["prob_eei"] >= 0.20) & (cand_df["m1_edge"] >= 60.0) & cand_df["session_ok"]

    # 7. Construct 5-Layer Overlay Flags
    is_bull = (cand_df["dir"] == "BULL")
    p_d1_s = cand_df["p_d1"]
    p_h4_s = cand_df["p_h4"]
    p_h1_s = cand_df["p_h1"]
    p_m15_s = cand_df["p_m15"]
    w1_bull_s = cand_df["w1_bull"]
    d1_ema200_s = cand_df["d1_ema200"]
    entry_c = c[cand_df["bar_idx"].values]
    bar_atr = atr[cand_df["bar_idx"].values]

    # Layer 1: W1 Alignment
    cand_df["overlay_w1"] = np.where(is_bull, w1_bull_s, ~w1_bull_s)

    # Layer 2: D1 Alignment (>=0.50 / <=0.50)
    cand_df["overlay_d1"] = np.where(is_bull, p_d1_s >= 0.50, p_d1_s <= 0.50)
    cand_df["overlay_d1_strong"] = np.where(is_bull, p_d1_s >= 0.53, p_d1_s <= 0.47)

    # Layer 3: H4 Alignment (>=0.50 / <=0.50)
    cand_df["overlay_h4"] = np.where(is_bull, p_h4_s >= 0.50, p_h4_s <= 0.50)
    cand_df["overlay_h4_strong"] = np.where(is_bull, p_h4_s >= 0.53, p_h4_s <= 0.47)

    # Layer 4: H1 Alignment (>=0.50 / <=0.50)
    cand_df["overlay_h1"] = np.where(is_bull, p_h1_s >= 0.50, p_h1_s <= 0.50)
    cand_df["overlay_h1_strong"] = np.where(is_bull, p_h1_s >= 0.53, p_h1_s <= 0.47)

    # Layer 5: M15 Alignment (>=0.50 / <=0.50)
    cand_df["overlay_m15"] = np.where(is_bull, p_m15_s >= 0.50, p_m15_s <= 0.50)

    # Anti-Adverse Shields (Only veto when strongly opposing!)
    cand_df["shield_d1_adverse"] = np.where(is_bull, p_d1_s >= 0.40, p_d1_s <= 0.60)
    cand_df["shield_h4_adverse"] = np.where(is_bull, p_h4_s >= 0.40, p_h4_s <= 0.60)
    cand_df["shield_dual_adverse"] = cand_df["shield_d1_adverse"] & cand_df["shield_h4_adverse"]

    # D1 200 EMA Wall Shield (No long directly below 200 EMA wall, no short directly above)
    dist_to_200 = (entry_c - d1_ema200_s) / bar_atr
    wall_shield = np.where(is_bull, ~((dist_to_200 < 0) & (dist_to_200 >= -1.0)), ~((dist_to_200 > 0) & (dist_to_200 <= 1.0)))
    cand_df["shield_d1_200_wall"] = wall_shield

    # Multi-Tier Confluence Combinations
    cand_df["overlay_d1_h4"] = cand_df["overlay_d1"] & cand_df["overlay_h4"]
    cand_df["overlay_h4_h1"] = cand_df["overlay_h4"] & cand_df["overlay_h1"]
    cand_df["overlay_d1_h4_h1"] = cand_df["overlay_d1"] & cand_df["overlay_h4"] & cand_df["overlay_h1"]
    cand_df["overlay_4tier"] = cand_df["overlay_d1"] & cand_df["overlay_h4"] & cand_df["overlay_h1"] & cand_df["overlay_m15"]
    cand_df["overlay_5layer"] = cand_df["overlay_w1"] & cand_df["overlay_4tier"]

    # Elite 4 Structural Setups
    # BULL_BULL_BULL (Long) / BEAR_BEAR_BEAR (Short)
    cand_df["setup_continuation"] = cand_df["overlay_d1_h4_h1"]
    # Deep Pullback: D1 & H4 agree, H1 is counter-trend (BULL_BULL_BEAR for Long, BEAR_BEAR_BULL for Short)
    cand_df["setup_pullback"] = cand_df["overlay_d1"] & cand_df["overlay_h4"] & ~cand_df["overlay_h1"]
    # Elite 4 = Continuation OR Pullback
    cand_df["setup_elite4"] = cand_df["setup_continuation"] | cand_df["setup_pullback"]

    # Layer Agreement Score (0 to 5)
    layer_score = (
        cand_df["overlay_w1"].astype(int) +
        cand_df["overlay_d1"].astype(int) +
        cand_df["overlay_h4"].astype(int) +
        cand_df["overlay_h1"].astype(int) +
        cand_df["overlay_m15"].astype(int)
    )
    cand_df["layer_score"] = layer_score

    # 8. Benchmark All Overlays Against Production Baseline
    overlay_tests = [
        ("00. Production Choice A Baseline (No MTF Overlay)", base_mask),
        # Single Layers
        ("01. Layer 1 Only: W1 Trend Alignment", base_mask & cand_df["overlay_w1"]),
        ("02. Layer 2 Only: D1 TrendNet Alignment (p_d1>=0.50)", base_mask & cand_df["overlay_d1"]),
        ("03. Layer 2 Strong: D1 Strong TrendNet (p_d1>=0.53)", base_mask & cand_df["overlay_d1_strong"]),
        ("04. Layer 3 Only: H4 Strong TrendNet (p_h4>=0.50)", base_mask & cand_df["overlay_h4"]),
        ("05. Layer 3 Strong: H4 Strong TrendNet (p_h4>=0.53)", base_mask & cand_df["overlay_h4_strong"]),
        ("06. Layer 4 Only: H1 Trend Alignment (p_h1>=0.50)", base_mask & cand_df["overlay_h1"]),
        ("07. Layer 5 Only: M15 Micro Trend Alignment (p_m15>=0.50)", base_mask & cand_df["overlay_m15"]),
        # Anti-Adverse Shields
        ("08. D1 Anti-Adverse Shield (Veto if p_d1 < 0.40)", base_mask & cand_df["shield_d1_adverse"]),
        ("09. H4 Anti-Adverse Shield (Veto if p_h4 < 0.40)", base_mask & cand_df["shield_h4_adverse"]),
        ("10. Dual D1+H4 Anti-Adverse Shield", base_mask & cand_df["shield_dual_adverse"]),
        ("11. D1 200 EMA Wall Shield (1.0x ATR)", base_mask & cand_df["shield_d1_200_wall"]),
        # Multi-Layer Confluences
        ("12. Dual Confluence: D1 + H4 Aligned", base_mask & cand_df["overlay_d1_h4"]),
        ("13. Dual Confluence: H4 + H1 Aligned", base_mask & cand_df["overlay_h4_h1"]),
        ("14. Triple Confluence: D1 + H4 + H1 Aligned", base_mask & cand_df["overlay_d1_h4_h1"]),
        ("15. Quad Confluence: D1 + H4 + H1 + M15 (4-Tier)", base_mask & cand_df["overlay_4tier"]),
        ("16. Full 5-Layer Master Confluence (W1+D1+H4+H1+M15)", base_mask & cand_df["overlay_5layer"]),
        # Structural Patterns
        ("17. Trend Continuation Elite (BULL3 / BEAR3)", base_mask & cand_df["setup_continuation"]),
        ("18. Deep Pullback Expansion (BULL2_BEAR1)", base_mask & cand_df["setup_pullback"]),
        ("19. Symmetric Elite 4 (Continuation + Pullback)", base_mask & cand_df["setup_elite4"]),
        # Agreement Layer Scores
        ("20. Layer Score >= 2 of 5 Layers Aligned", base_mask & (cand_df["layer_score"] >= 2)),
        ("21. Layer Score >= 3 of 5 Layers Aligned", base_mask & (cand_df["layer_score"] >= 3)),
        ("22. Layer Score >= 4 of 5 Layers Aligned", base_mask & (cand_df["layer_score"] >= 4)),
        ("23. Layer Score == 5 of 5 Layers Aligned", base_mask & (cand_df["layer_score"] == 5)),
        # Highly Promising Combined Defensive Architecture
        ("24. Dual Adverse Shield + D1 200 EMA Wall Shield", base_mask & cand_df["shield_dual_adverse"] & cand_df["shield_d1_200_wall"]),
        ("25. Layer Score >= 3 + D1 Wall Shield", base_mask & (cand_df["layer_score"] >= 3) & cand_df["shield_d1_200_wall"])
    ]

    results_table = []
    print("\n" + "=" * 125)
    print(f"{'Overlay Configuration':<52} | {'Trades/Yr':<9} | {'OOS WR':<7} | {'OOS PF':<7} | {'OOS Net R':<9} | {'12Y Net R':<10} | {'Max DD':<7} | {'PF Delta'}")
    print("-" * 125)

    baseline_pf = None

    for name, m in overlay_tests:
        sub_te = cand_df[m & cand_df["is_oos"]]
        sub_all = cand_df[m]

        if len(sub_te) < 10:
            continue

        r_te = sub_te["trade_r"].values
        wins_te = r_te[r_te > 0]
        losses_te = r_te[r_te < 0]
        pf_oos = wins_te.sum() / (abs(losses_te.sum()) if len(losses_te) > 0 else 1e-6)
        wr_oos = (len(wins_te) / len(r_te)) * 100.0
        net_r_oos = r_te.sum()
        trades_yr = len(sub_te) / 4.75

        r_all = sub_all["trade_r"].values
        net_r_12y = r_all.sum()
        equity_curve = np.cumsum(r_all)
        peak = np.maximum.accumulate(equity_curve)
        dd = peak - equity_curve
        max_dd = dd.max() if len(dd) > 0 else 0.0

        if baseline_pf is None:
            baseline_pf = pf_oos
            pf_delta = "0.00 (Base)"
        else:
            diff = pf_oos - baseline_pf
            pf_delta = f"{diff:+.2f}"

        results_table.append({
            "name": name,
            "trades_yr": trades_yr,
            "oos_wr": wr_oos,
            "oos_pf": pf_oos,
            "oos_net_r": net_r_oos,
            "net_r_12y": net_r_12y,
            "max_dd_12y": max_dd,
            "pf_delta": pf_delta,
            "mask": m
        })

        print(f"{name:<52} | {trades_yr:<9.1f} | {wr_oos:<6.1f}% | {pf_oos:<7.2f} | {net_r_oos:<+8.1f}R | {net_r_12y:<+9.1f}R | {max_dd:<6.1f}R | {pf_delta}")

    res_df = pd.DataFrame([{k: v for k, v in r.items() if k != "mask"} for r in results_table])
    res_csv = ARTIFACT_DIR / "gbpjpy_5layer_overlay_results.csv"
    res_df.to_csv(res_csv, index=False)
    print(f"\n[SAVED] 5-Layer Overlay Results table saved to: {res_csv}")

    # 9. Generate Visual Comparison Artifact
    fig, axes = plt.subplots(2, 2, figsize=(18, 13))
    fig.patch.set_facecolor("#0b0f19")

    for ax in axes.flat:
        ax.set_facecolor("#111827")
        ax.grid(True, linestyle="--", alpha=0.3, color="#374151")
        ax.tick_params(colors="#9ca3af")
        for spine in ax.spines.values():
            spine.set_color("#374151")

    # Panel 1: Top 10 Overlay Profit Factors vs Baseline
    ax0 = axes[0, 0]
    top_pfs = res_df.sort_values("oos_pf", ascending=False).head(10)
    short_names = [n[4:38] for n in top_pfs["name"]]
    y_pos = np.arange(len(top_pfs))
    bars = ax0.barh(y_pos, top_pfs["oos_pf"], color="#10b981", alpha=0.85, edgecolor="#065f46")
    ax0.axvline(baseline_pf, color="#f59e0b", linestyle="--", linewidth=1.8, label=f"Baseline Choice A ({baseline_pf:.2f} PF)")
    ax0.set_yticks(y_pos)
    ax0.set_yticklabels(short_names, color="#f3f4f6", fontsize=9)
    ax0.invert_yaxis()
    ax0.set_title("Top 10 5-Layer Overlays by Out-of-Sample Profit Factor", color="#f9fafb", fontsize=11, fontweight="bold")
    ax0.set_xlabel("Blind OOS Profit Factor (2022-2026)", color="#d1d5db")
    ax0.legend(facecolor="#1f2937", edgecolor="#4b5563", labelcolor="#f3f4f6")
    for bar in bars:
        ax0.text(bar.get_width() + 0.03, bar.get_y() + bar.get_height()/2.0, f"{bar.get_width():.2f}", ha='left', va='center', color="#f3f4f6", fontsize=9, fontweight="bold")

    # Panel 2: Profit Factor vs Trade Frequency Trade-Off
    ax1 = axes[0, 1]
    scatter = ax1.scatter(res_df["trades_yr"], res_df["oos_pf"], c=res_df["oos_wr"], cmap="viridis", s=120, alpha=0.85, edgecolors="#ffffff")
    cbar = plt.colorbar(scatter, ax=ax1)
    cbar.set_label("OOS Win Rate (%)", color="#d1d5db")
    cbar.ax.yaxis.set_tick_params(color="#d1d5db")
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color="#d1d5db")
    ax1.axhline(baseline_pf, color="#f59e0b", linestyle="--", alpha=0.7)
    ax1.scatter([res_df.iloc[0]["trades_yr"]], [baseline_pf], color="#f59e0b", s=200, marker="*", label="Production Baseline")
    ax1.set_title("Profit Factor Lift vs. Trade Opportunity Frequency", color="#f9fafb", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Trades Per Year", color="#d1d5db")
    ax1.set_ylabel("Blind OOS Profit Factor", color="#d1d5db")
    ax1.legend(facecolor="#1f2937", edgecolor="#4b5563", labelcolor="#f3f4f6")

    # Panel 3: Equity Curve Comparison of Top Candidates
    ax2 = axes[1, 0]
    # Plot baseline
    b_trades = cand_df[base_mask].copy()
    b_trades["cum_r"] = b_trades["trade_r"].cumsum()
    ax2.plot(pd.to_datetime(b_trades["time"]), b_trades["cum_r"], label=f"Baseline Choice A (+{b_trades['cum_r'].iloc[-1]:.0f}R | PF {baseline_pf:.2f})", color="#6b7280", linewidth=1.6)

    # Plot top 2 overlays
    best_cand1 = results_table[14] # Triple Confluence or top 1
    best_cand_sorted = sorted(results_table, key=lambda x: x["oos_pf"], reverse=True)
    c1 = best_cand_sorted[0]
    c2 = best_cand_sorted[1]

    t1 = cand_df[c1["mask"]].copy()
    t1["cum_r"] = t1["trade_r"].cumsum()
    ax2.plot(pd.to_datetime(t1["time"]), t1["cum_r"], label=f"{c1['name'][:28]} (+{t1['cum_r'].iloc[-1]:.0f}R | PF {c1['oos_pf']:.2f})", color="#10b981", linewidth=2.2)

    t2 = cand_df[c2["mask"]].copy()
    t2["cum_r"] = t2["trade_r"].cumsum()
    ax2.plot(pd.to_datetime(t2["time"]), t2["cum_r"], label=f"{c2['name'][:28]} (+{t2['cum_r'].iloc[-1]:.0f}R | PF {c2['oos_pf']:.2f})", color="#3b82f6", linewidth=2.0)

    ax2.axvline(pd.to_datetime("2022-01-01"), color="#f59e0b", linestyle=":", linewidth=1.5, label="Train / Test Split")
    ax2.set_title("12-Year Cumulative Equity Curve Comparison", color="#f9fafb", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Date", color="#d1d5db")
    ax2.set_ylabel("Cumulative Net Return (R)", color="#d1d5db")
    ax2.legend(facecolor="#1f2937", edgecolor="#4b5563", labelcolor="#f3f4f6", loc="upper left")

    # Panel 4: Layer Score Step Function
    ax3 = axes[1, 1]
    score_rows = res_df[res_df["name"].str.startswith(("20.", "21.", "22.", "23."))]
    if len(score_rows) == 4:
        x_scores = ["Score >= 2", "Score >= 3", "Score >= 4", "Score == 5"]
        pfs = score_rows["oos_pf"].values
        wrs = score_rows["oos_wr"].values
        freqs = score_rows["trades_yr"].values

        ax3_twin = ax3.twinx()
        ax3.plot(x_scores, pfs, marker="o", color="#10b981", linewidth=2.5, markersize=8, label="OOS Profit Factor")
        ax3_twin.plot(x_scores, freqs, marker="s", color="#f59e0b", linewidth=2.0, linestyle=":", markersize=7, label="Trades / Year")

        ax3.set_title("EEI Performance Progression by Layer Alignment Score", color="#f9fafb", fontsize=11, fontweight="bold")
        ax3.set_xlabel("Required Confluence Score (Out of 5 Layers)", color="#d1d5db")
        ax3.set_ylabel("Blind OOS Profit Factor", color="#10b981")
        ax3_twin.set_ylabel("Trades Per Year", color="#f59e0b")
        ax3.tick_params(colors="#10b981")
        ax3_twin.tick_params(colors="#f59e0b")
        for spine in ax3_twin.spines.values():
            spine.set_color("#374151")

    plt.tight_layout()
    chart_path = ARTIFACT_DIR / "gbpjpy_eei_5layer_overlay_study.png"
    plt.savefig(chart_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"\n[SAVED] 5-Layer Overlay study visual artifact generated at: {chart_path}")

if __name__ == "__main__":
    run_5layer_overlay_lab()
