"""
XAU/USD 3.5-ATR Early Detection Laboratory (2014-2026)
======================================================
Objective: Identify swings that will expand to >= 3.50x ATR
BEFORE the move has exceeded 1.20x ATR from the swing origin!

Methodology:
1. Extract all natural swings over 12 years (299,156 M15 bars).
2. For each swing, observe the market inside the "Early Detection Zone":
   Distance from Swing Start is between 0.3x ATR and 1.2x ATR.
3. Label:
   - Target = 1: Swing expands to >= 3.50x ATR.
   - Target = 0: Swing fails to reach 3.50x ATR (reverses / stops out).
4. Feature Screening & Importance:
   - Micro-structure velocity, Volume expansion, Coiling indicators,
     Multi-Timeframe Trend alignment, Session liquidity timing.
5. Model Training:
   - LightGBM trained strictly on 2014-2021, tested on 2022-2026 Blind OOS.
6. Precision & Win Rate Analysis:
   - How accurately can we predict a 3.50x ATR move while it's still <= 1.20x ATR?
"""

from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, precision_score, recall_score
import matplotlib.pyplot as plt
import shutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPREAD_VAL = 0.25 # $0.25 = 2.5 pips fixed spread on Gold

def run_early_detection_lab():
    print("=" * 115)
    print("XAU/USD 3.5-ATR EARLY DETECTION LABORATORY (IDENTIFYING BEFORE 1.2-ATR MOVE HAS OCCURRED)")
    print("=" * 115)

    data_path = PROJECT_ROOT / "data" / "processed" / "xauusd_5tier_normalized_12y.parquet"
    df = pd.read_parquet(data_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    N = len(df)
    train_mask = (df["year"] <= 2021).values
    test_mask = (df["year"] >= 2022).values

    c = df["close"].values
    o = df["open"].values
    h = df["high"].values
    l = df["low"].values
    atr = df["atr_15"].values
    vol = df["volume"].values
    times = df["time"].values
    hours = df["time"].dt.hour.values
    dows = df["time"].dt.dayofweek.values

    # Step 1: Extract All Natural Swings (1.5x ATR Reversal Retrace)
    print("\nExtracting all natural swings across 12 years...")
    swings = []
    direction = 1
    start_idx = 0
    start_p = l[0]
    ext_idx = 0
    ext_p = h[0]

    for i in range(1, N):
        cur_atr = atr[i] if atr[i] > 0.5 else 1.5
        retrace_dist = 1.5 * cur_atr

        if direction == 1:
            if h[i] > ext_p:
                ext_p = h[i]
                ext_idx = i
            elif (ext_p - l[i]) >= retrace_dist:
                mag = ext_p - start_p
                start_atr = atr[start_idx] if atr[start_idx] > 0.5 else 1.5
                mag_atr = mag / start_atr
                if ext_idx > start_idx:
                    swings.append({
                        "dir": "BULL",
                        "start_idx": start_idx,
                        "end_idx": ext_idx,
                        "start_p": start_p,
                        "end_p": ext_p,
                        "mag_atr": mag_atr,
                        "is_3_5atr": mag_atr >= 3.50
                    })
                direction = -1
                start_idx = ext_idx
                start_p = ext_p
                ext_idx = i
                ext_p = l[i]
        else:
            if l[i] < ext_p:
                ext_p = l[i]
                ext_idx = i
            elif (h[i] - ext_p) >= retrace_dist:
                mag = start_p - ext_p
                start_atr = atr[start_idx] if atr[start_idx] > 0.5 else 1.5
                mag_atr = mag / start_atr
                if ext_idx > start_idx:
                    swings.append({
                        "dir": "BEAR",
                        "start_idx": start_idx,
                        "end_idx": ext_idx,
                        "start_p": start_p,
                        "end_p": ext_p,
                        "mag_atr": mag_atr,
                        "is_3_5atr": mag_atr >= 3.50
                    })
                direction = 1
                start_idx = ext_idx
                start_p = ext_p
                ext_idx = i
                ext_p = h[i]

    print(f"Total Swings Extracted: {len(swings):,d}")
    n_35 = sum(1 for s in swings if s["is_3_5atr"])
    print(f"Swings reaching >= 3.50x ATR: {n_35:,d} ({n_35 / len(swings) * 100:.1f}%)")

    # Step 2: Sample Bars in the "Early Detection Zone" (0.3x to 1.2x ATR from Swing Start)
    print("\nSampling candidate bars within the Early Detection Zone (0.3x to 1.2x ATR from start)...")
    
    # Feature Engineering for Early Detection
    df_vol = pd.Series(vol)
    df["vol_ratio_20"] = df_vol / (df_vol.rolling(20).mean() + 1e-6)
    df["vol_surge"] = (df["vol_ratio_20"] > 1.5).astype(int)

    # Coiling Features
    df["coiling_bb"] = df["bb_width_norm"]
    df["coiling_atr"] = df["atr_ratio"]

    # Micro Impulse Features
    df["impulse_ret_1b"] = df["norm_ret_1b"]
    df["impulse_ret_2b"] = df["norm_ret_2b"]
    df["impulse_ret_3b"] = df["norm_ret_3b"]

    candidate_records = []

    for s in swings:
        s_idx = s["start_idx"]
        e_idx = s["end_idx"]
        s_p = s["start_p"]
        s_dir = s["dir"]
        is_success = int(s["is_3_5atr"])

        # Look at bars between start_idx and min(start_idx + 8, end_idx)
        # Find the FIRST bar where price has moved >= 0.4x ATR and <= 1.20x ATR
        for k in range(s_idx + 1, min(s_idx + 8, e_idx + 1)):
            cur_atr = atr[k] if atr[k] > 0.5 else 1.5
            dist_from_start = (c[k] - s_p) / cur_atr if s_dir == "BULL" else (s_p - c[k]) / cur_atr

            # Core Constraint: Move must be <= 1.20 ATR!
            if 0.35 <= dist_from_start <= 1.20:
                candidate_records.append({
                    "bar_idx": k,
                    "time": times[k],
                    "dir": s_dir,
                    "dist_at_detection": dist_from_start,
                    "bars_from_start": k - s_idx,
                    "target_3_5atr": is_success,
                    "final_mag_atr": s["mag_atr"],
                    "year": df["year"].iloc[k],
                    "is_train": train_mask[k],
                    "is_oos": test_mask[k]
                })
                break # Only take the first identification bar per swing!

    cand_df = pd.DataFrame(candidate_records)
    print(f"Total Early Detection Decision Points Identified: {len(cand_df):,d}")
    print(f"  * Train Set (2014-2021): {cand_df['is_train'].sum():,d}")
    print(f"  * Blind OOS Set (2022-2026): {cand_df['is_oos'].sum():,d}")
    print(f"  * Average Distance from Origin at Detection: {cand_df['dist_at_detection'].mean():.2f}x ATR (Max: {cand_df['dist_at_detection'].max():.2f}x ATR)")
    print(f"  * Average Bars from Origin at Detection: {cand_df['bars_from_start'].mean():.1f} bars ({cand_df['bars_from_start'].mean()*15:.0f} mins)")
    print(f"  * Ground Truth Base Rate of Reaching 3.50x ATR: {cand_df['target_3_5atr'].mean()*100:.1f}%")

    # Step 3: Feature Pool for Discriminating 3.5-ATR Expansions
    feature_cols = [
        # 1. Micro Impulse & Velocity (How fast is the early move?)
        "norm_ret_1b", "norm_ret_2b", "norm_ret_3b", "norm_body", "close_loc",
        "norm_dist_ema20", "norm_dist_ema50", "norm_ema_spread_20_50",
        # 2. Volume & Volatility State
        "vol_ratio_20", "vol_surge", "atr_ratio", "bb_width_norm", "rsi_norm", "macd_norm",
        # 3. Higher Timeframe Alignment (Does the wave have macro wind behind it?)
        "h1_norm_ema_spread_20_50", "h1_norm_dist_ema20", "h1_norm_ret_1b", "h1_norm_ret_4b", "h1_rsi_norm", "h1_atr_ratio",
        "h4_norm_ema_spread_20_50", "h4_norm_dist_ema50", "h4_norm_ret_4b", "h4_rsi_norm", "h4_atr_ratio",
        "d1_norm_ema_spread_20_50", "d1_norm_dist_ema50", "d1_norm_dist_ema200", "d1_rsi_norm", "d1_close_loc",
        "w1_norm_ema_spread_20_50", "w1_norm_dist_ema50",
        # 4. Session & Time of Day
        "hour", "dayofweek"
    ]

    # Normalize directional alignment relative to swing direction
    # If swing is BEAR, flip signs of returns and EMA spreads so model learns invariant polarity
    bar_indices = cand_df["bar_idx"].values
    cand_dirs = cand_df["dir"].values
    dir_multiplier = np.where(cand_dirs == "BULL", 1.0, -1.0)

    X_raw = df.loc[bar_indices, feature_cols].fillna(0).replace([np.inf, -np.inf], 0).copy()

    # Direction-relative transformation: align all features with the trade direction
    dir_sensitive_cols = [
        "norm_ret_1b", "norm_ret_2b", "norm_ret_3b", "norm_body", "norm_dist_ema20", "norm_dist_ema50", "norm_ema_spread_20_50",
        "macd_norm", "h1_norm_ema_spread_20_50", "h1_norm_dist_ema20", "h1_norm_ret_1b", "h1_norm_ret_4b",
        "h4_norm_ema_spread_20_50", "h4_norm_dist_ema50", "h4_norm_ret_4b",
        "d1_norm_ema_spread_20_50", "d1_norm_dist_ema50", "d1_norm_dist_ema200", "w1_norm_ema_spread_20_50", "w1_norm_dist_ema50"
    ]

    for col in dir_sensitive_cols:
        X_raw[col] = X_raw[col].values * dir_multiplier

    # RSI relative to direction: 50 + dir*(rsi - 50)
    X_raw["rsi_norm"] = 50.0 + dir_multiplier * (X_raw["rsi_norm"].values - 50.0)
    X_raw["h1_rsi_norm"] = 50.0 + dir_multiplier * (X_raw["h1_rsi_norm"].values - 50.0)
    X_raw["h4_rsi_norm"] = 50.0 + dir_multiplier * (X_raw["h4_rsi_norm"].values - 50.0)
    X_raw["d1_rsi_norm"] = 50.0 + dir_multiplier * (X_raw["d1_rsi_norm"].values - 50.0)

    # Close location: if BEAR, 1.0 - close_loc
    X_raw["close_loc"] = np.where(cand_dirs == "BULL", X_raw["close_loc"].values, 1.0 - X_raw["close_loc"].values)

    X = X_raw.values
    y = cand_df["target_3_5atr"].values
    tr_mask = cand_df["is_train"].values
    te_mask = cand_df["is_oos"].values

    print(f"\nTraining Early Detection LightGBM Classifier...")
    clf = lgb.LGBMClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.03, num_leaves=12,
        subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=-1
    )
    clf.fit(X[tr_mask], y[tr_mask])

    p_tr = clf.predict_proba(X[tr_mask])[:, 1]
    p_te = clf.predict_proba(X[te_mask])[:, 1]
    cand_df["prob_3_5atr"] = clf.predict_proba(X)[:, 1]

    auc_tr = roc_auc_score(y[tr_mask], p_tr)
    auc_te = roc_auc_score(y[te_mask], p_te)
    print(f"Early Detection Model AUC: Train={auc_tr:.4f} | Blind OOS={auc_te:.4f} | Generalization Gap={auc_tr - auc_te:.4f}")

    # Top Features
    imp = pd.Series(clf.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print("\n" + "=" * 115)
    print("TOP 20 MOST POWERFUL FEATURES FOR IDENTIFYING 3.5-ATR MOVES (BEFORE 1.2 ATR HAS OCCURRED)")
    print("=" * 115)
    for idx, (f, v) in enumerate(imp.head(20).items(), 1):
        print(f"  {idx:2d}. {f:<30}: {v:4d} splits ({v/imp.sum()*100:4.1f}% gain weight)")

    # Step 4: Precision & Win-Rate Curve in Blind OOS (2022-2026)
    print("\n" + "=" * 115)
    print("BLIND OUT-OF-SAMPLE (2022-2026) WIN RATE & TRADE STATS AT VARYING CONFIDENCE CUTOFFS")
    print("=" * 115)
    print(f"{'ML Cutoff Threshold':<25} | {'OOS Swings':<11} | {'Swings/Year':<12} | {'Win Rate (% >= 3.5 ATR)':<24} | {'Median Move (x ATR)':<20} | {'Mean Move'}")
    print("-" * 115)

    cutoffs = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]
    oos_cand = cand_df[cand_df["is_oos"]].copy()

    curve_results = []
    for cut in cutoffs:
        sub = oos_cand[oos_cand["prob_3_5atr"] >= cut]
        n_sub = len(sub)
        if n_sub > 0:
            wr = sub["target_3_5atr"].mean() * 100.0
            med_mag = sub["final_mag_atr"].median()
            mean_mag = sub["final_mag_atr"].mean()
            sw_per_yr = n_sub / 4.5
            print(f"Prob >= {cut:<17.2f} | {n_sub:<11d} | {sw_per_yr:<12.1f} | {wr:<23.1f}% | {med_mag:<19.2f}x ATR | {mean_mag:.2f}x ATR")
            curve_results.append({
                "cutoff": cut, "swings": n_sub, "swings_per_yr": sw_per_yr,
                "win_rate": wr, "median_mag": med_mag, "mean_mag": mean_mag
            })

    # Step 5: Backtest Trading Simulation
    # Entry: at detection bar (where dist <= 1.2 ATR)
    # SL: at Swing Origin (risk = dist_at_detection + 0.3 ATR buffer)
    # TP: at Start_P + 3.50 * ATR (capturing 2.3x to 3.2x ATR profit!)
    print("\n" + "=" * 115)
    print("BACKTESTING 3.5-ATR CAPTURE ENGINE IN BLIND OOS (2022-2026)")
    print("=" * 115)
    print(f"{'Model Threshold':<18} | {'OOS Trds':<9} | {'Trds/Yr':<9} | {'OOS Net Alpha':<14} | {'Blind OOS PF':<13} | {'OOS Win Rate':<13} | {'R:R Ratio'}")
    print("-" * 115)

    for cut in [0.35, 0.40, 0.45, 0.50, 0.55, 0.60]:
        trades = []
        last_exit = -1

        for _, r in oos_cand.iterrows():
            if r["prob_3_5atr"] < cut: continue
            b_idx = int(r["bar_idx"])
            if b_idx <= last_exit: continue

            e_bar = b_idx + 1
            if e_bar >= N: continue
            cur_atr = atr[b_idx] if atr[b_idx] > 0.5 else 1.5
            sig = r["dir"]
            
            # Risk distance = distance from current price to swing origin + 0.3 ATR buffer
            risk_atr = float(r["dist_at_detection"]) + 0.30 # typically 0.8x to 1.4x ATR
            sl_dist = risk_atr * cur_atr
            
            # Target = 3.5 ATR from swing origin!
            # Since price is already at dist_at_detection, remaining target distance:
            reward_atr = 3.50 - float(r["dist_at_detection"]) # typically 2.3x to 3.0x ATR!
            tp_dist = reward_atr * cur_atr

            p_open = o[e_bar]
            entry_p = p_open + SPREAD_VAL if sig == "BUY" else p_open
            sl_p = entry_p - sl_dist if sig == "BUY" else entry_p + sl_dist + SPREAD_VAL
            tp_p = entry_p + tp_dist if sig == "BUY" else entry_p - tp_dist + SPREAD_VAL

            exit_idx = None
            unscaled_r = 0.0

            # Let it run for up to 32 bars (8 hours)
            for k in range(e_bar, min(e_bar + 32, N)):
                cur_h = h[k]; cur_l = l[k]
                if dows[k] == 4 and hours[k] >= 19:
                    diff = (c[k] - entry_p) if sig == "BUY" else (entry_p - (c[k] + SPREAD_VAL))
                    unscaled_r = diff / sl_dist; exit_idx = k; break
                if sig == "BUY":
                    if cur_l <= sl_p: unscaled_r = -1.0; exit_idx = k; break
                    elif cur_h >= tp_p: unscaled_r = reward_atr / risk_atr; exit_idx = k; break
                else:
                    if (cur_h + SPREAD_VAL) >= sl_p: unscaled_r = -1.0; exit_idx = k; break
                    elif (cur_l + SPREAD_VAL) <= tp_p: unscaled_r = reward_atr / risk_atr; exit_idx = k; break
            else:
                exit_idx = min(e_bar + 31, N - 1)
                diff = (c[exit_idx] - entry_p) if sig == "BUY" else (entry_p - (c[exit_idx] + SPREAD_VAL))
                unscaled_r = diff / sl_dist

            trades.append({"net_r": unscaled_r})
            last_exit = exit_idx

        tdf = pd.DataFrame(trades)
        if len(tdf) > 0:
            w = tdf[tdf["net_r"] > 0]["net_r"].sum()
            l_val = abs(tdf[tdf["net_r"] <= 0]["net_r"].sum())
            pf = w / l_val if l_val > 0 else 99.0
            wr = (tdf["net_r"] > 0).mean() * 100.0
            net = tdf["net_r"].sum()
            print(f"Prob >= {cut:<10.2f} | {len(tdf):<9d} | {len(tdf)/4.5:<9.1f} | {net:<+13.1f}R | {pf:<13.2f} | {wr:<12.1f}% | ~2.5 : 1")

    # Generate Visualization
    print("\nGenerating 3.5-ATR Early Detection Diagnostic Dashboard...")
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), dpi=150)
    fig.patch.set_facecolor('#0B0E14')

    for ax_row in axes:
        for ax in ax_row:
            ax.set_facecolor('#111622')
            ax.tick_params(colors='#A0AEC0', labelsize=10)
            for spine in ax.spines.values():
                spine.set_color('#2D3748')

    # Panel 1: Feature Importance (Top 12)
    ax1 = axes[0, 0]
    top_12 = imp.head(12)
    y_pos = np.arange(len(top_12))
    ax1.barh(y_pos, top_12.values[::-1], color='#FFD700', alpha=0.85)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(top_12.index[::-1], color='#E2E8F0', fontsize=9)
    ax1.set_title("Top 12 Features for Early Detection (Before 1.2 ATR)", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax1.set_xlabel("Feature Gain Splits", color='#A0AEC0', fontsize=10)
    ax1.grid(color='#2D3748', linestyle='--', alpha=0.5)

    # Panel 2: OOS Win Rate vs Model Confidence
    ax2 = axes[0, 1]
    res_df = pd.DataFrame(curve_results)
    ax2.plot(res_df["cutoff"], res_df["win_rate"], marker='o', color='#00E676', linewidth=2.5, label='Win Rate (% reaching >= 3.5 ATR)')
    ax2.set_title("OOS Win Rate vs Model Confidence Cutoff (<= 1.2 ATR Detection)", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax2.set_xlabel("Model Probability Cutoff", color='#A0AEC0', fontsize=10)
    ax2.set_ylabel("Win Rate (%)", color='#00E676', fontsize=10)
    ax2.grid(color='#2D3748', linestyle='--', alpha=0.5)
    ax2.legend(facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0', fontsize=9)

    # Panel 3: Trade Count per Year vs Model Confidence
    ax3 = axes[1, 0]
    ax3.bar(res_df["cutoff"], res_df["swings_per_yr"], width=0.03, color='#00E5FF', alpha=0.85)
    ax3.set_title("Annual Captured 3.5-ATR Swings vs Confidence Cutoff", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax3.set_xlabel("Model Probability Cutoff", color='#A0AEC0', fontsize=10)
    ax3.set_ylabel("Swings per Year", color='#A0AEC0', fontsize=10)
    ax3.grid(color='#2D3748', linestyle='--', alpha=0.5)

    # Panel 4: Distribution of Distance at Detection
    ax4 = axes[1, 1]
    ax4.hist(cand_df["dist_at_detection"], bins=30, color='#AB47BC', edgecolor='#1A202C', alpha=0.85)
    ax4.set_title("Distribution of Move Size at Exact Moment of Detection", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax4.set_xlabel("Distance from Swing Start (Multiples of ATR)", color='#A0AEC0', fontsize=10)
    ax4.set_ylabel("Candidate Count", color='#A0AEC0', fontsize=10)
    ax4.axvline(cand_df["dist_at_detection"].mean(), color='#FFD700', linestyle='--', linewidth=2, label=f"Mean: {cand_df['dist_at_detection'].mean():.2f}x ATR")
    ax4.grid(color='#2D3748', linestyle='--', alpha=0.5)
    ax4.legend(facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0', fontsize=9)

    plt.tight_layout()
    chart_path = PROJECT_ROOT / "research" / "xauusd_3_5atr_early_detection.png"
    plt.savefig(chart_path, dpi=150)
    plt.close()
    print(f"\nSaved early detection chart: {chart_path}")

    # Copy to brain artifact directory
    brain_chart = Path(r"C:\Users\amitr\.gemini\antigravity\brain\5b4b00c0-014c-4ad8-bb8b-8c932deddc0a\xauusd_3_5atr_early_detection.png")
    shutil.copy(chart_path, brain_chart)
    print(f"Copied to brain artifact: {brain_chart}")

    # Save summary dataframe
    cand_df.to_csv(PROJECT_ROOT / "research" / "xauusd_3_5atr_early_detection_candidates.csv", index=False)

if __name__ == "__main__":
    run_early_detection_lab()
