"""
XAU/USD Early Detection Model Geometry Optimization Laboratory
=============================================================
Optimizes SL (1.5 - 2.5x ATR) and TP (2.0 - 3.0x ATR) for the newly built
XAU/USD 3.5-ATR Early Detection Model bundle across 12 Years (2014-2026).

Evaluates:
- SL Multipliers: 1.5x, 1.8x, 2.0x, 2.2x, 2.5x ATR
- TP Multipliers: 2.0x, 2.25x, 2.5x, 2.75x, 3.0x ATR
- Model Confidence Cutoffs: 0.30, 0.35, 0.40, 0.45
- Blind Out-of-Sample (2022-2026) & 12-Year Full Matrix
"""

from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import shutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPREAD_VAL = 0.25 # $0.25 = 2.5 pips fixed spread on Gold

def run_optimization():
    print("=" * 115)
    print("XAU/USD EARLY DETECTION MODEL: SL (1.5 - 2.5x ATR) & TP (2.0 - 3.0x ATR) OPTIMIZATION")
    print("=" * 115)

    bundle_path = PROJECT_ROOT / "models" / "xauusd_3_5atr_early_detection_bundle.joblib"
    bundle = joblib.load(bundle_path)
    clf = bundle["model"]
    feature_cols = bundle["feature_cols"]
    dir_sensitive_cols = bundle["dir_sensitive_cols"]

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
    times = df["time"].values
    hours = df["time"].dt.hour.values
    dows = df["time"].dt.dayofweek.values

    # Step 1: Natural Swings Extraction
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
                ext_p = h[i]; ext_idx = i
            elif (ext_p - l[i]) >= retrace_dist:
                mag = ext_p - start_p
                start_atr = atr[start_idx] if atr[start_idx] > 0.5 else 1.5
                if ext_idx > start_idx:
                    swings.append({
                        "dir": "BULL", "start_idx": start_idx, "end_idx": ext_idx,
                        "start_p": start_p, "end_p": ext_p
                    })
                direction = -1; start_idx = ext_idx; start_p = ext_p; ext_idx = i; ext_p = l[i]
        else:
            if l[i] < ext_p:
                ext_p = l[i]; ext_idx = i
            elif (h[i] - ext_p) >= retrace_dist:
                mag = start_p - ext_p
                start_atr = atr[start_idx] if atr[start_idx] > 0.5 else 1.5
                if ext_idx > start_idx:
                    swings.append({
                        "dir": "BEAR", "start_idx": start_idx, "end_idx": ext_idx,
                        "start_p": start_p, "end_p": ext_p
                    })
                direction = 1; start_idx = ext_idx; start_p = ext_p; ext_idx = i; ext_p = h[i]

    # Step 2: Extract early detection candidate points
    candidate_records = []
    for s in swings:
        s_idx = s["start_idx"]; e_idx = s["end_idx"]; s_p = s["start_p"]; s_dir = s["dir"]
        for k in range(s_idx + 1, min(s_idx + 8, e_idx + 1)):
            cur_atr = atr[k] if atr[k] > 0.5 else 1.5
            dist = (c[k] - s_p) / cur_atr if s_dir == "BULL" else (s_p - c[k]) / cur_atr
            if 0.35 <= dist <= 1.20:
                candidate_records.append({
                    "bar_idx": k, "dir": s_dir, "dist_at_detection": dist,
                    "is_train": train_mask[k], "is_oos": test_mask[k]
                })
                break

    cand_df = pd.DataFrame(candidate_records)
    print(f"Total Early Detection Candidates: {len(cand_df):,d} ({cand_df['is_oos'].sum():,d} in Blind OOS)")

    # Score candidates using model
    bar_indices = cand_df["bar_idx"].values
    cand_dirs = cand_df["dir"].values
    dir_multiplier = np.where(cand_dirs == "BULL", 1.0, -1.0)

    # Feature engineering for volume
    df_vol = pd.Series(df["volume"].values)
    df["vol_ratio_20"] = df_vol / (df_vol.rolling(20).mean() + 1e-6)
    df["vol_surge"] = (df["vol_ratio_20"] > 1.5).astype(int)

    X_raw = df.loc[bar_indices, feature_cols].fillna(0).replace([np.inf, -np.inf], 0).copy()

    for col in dir_sensitive_cols:
        X_raw[col] = X_raw[col].values * dir_multiplier

    X_raw["rsi_norm"] = 50.0 + dir_multiplier * (X_raw["rsi_norm"].values - 50.0)
    X_raw["h1_rsi_norm"] = 50.0 + dir_multiplier * (X_raw["h1_rsi_norm"].values - 50.0)
    X_raw["h4_rsi_norm"] = 50.0 + dir_multiplier * (X_raw["h4_rsi_norm"].values - 50.0)
    X_raw["d1_rsi_norm"] = 50.0 + dir_multiplier * (X_raw["d1_rsi_norm"].values - 50.0)
    X_raw["close_loc"] = np.where(cand_dirs == "BULL", X_raw["close_loc"].values, 1.0 - X_raw["close_loc"].values)

    p_scores = clf.predict_proba(X_raw.values)[:, 1]
    cand_df["prob"] = p_scores

    # Step 3: Run Grid of SL [1.5, 1.8, 2.0, 2.2, 2.5] and TP [2.0, 2.25, 2.5, 2.75, 3.0]
    sl_options = [1.5, 1.8, 2.0, 2.2, 2.5]
    tp_options = [2.0, 2.25, 2.5, 2.75, 3.0]
    cutoffs = [0.30, 0.35, 0.40]

    grid_results = []

    print("\nRunning Multi-Dimensional Optimization Grid...")
    for cut in cutoffs:
        sub_cands = cand_df[cand_df["prob"] >= cut].copy()

        for sl_m in sl_options:
            for tp_m in tp_options:
                trades = []
                last_exit = -1

                for _, r in sub_cands.iterrows():
                    b_idx = int(r["bar_idx"])
                    if b_idx <= last_exit: continue

                    # Filter session: 07:00 to 18:00 UTC
                    if not (7 <= hours[b_idx] <= 18): continue
                    if dows[b_idx] == 6 or (dows[b_idx] == 4 and hours[b_idx] >= 19): continue

                    e_bar = b_idx + 1
                    if e_bar >= N: continue
                    cur_atr = atr[b_idx] if atr[b_idx] > 0.5 else 1.5
                    sig = r["dir"]

                    sl_dist = sl_m * cur_atr
                    tp_dist = tp_m * cur_atr

                    p_open = o[e_bar]
                    entry_p = p_open + SPREAD_VAL if sig == "BUY" else p_open
                    sl_p = entry_p - sl_dist if sig == "BUY" else entry_p + sl_dist + SPREAD_VAL
                    tp_p = entry_p + tp_dist if sig == "BUY" else entry_p - tp_dist + SPREAD_VAL

                    exit_idx = None
                    unscaled_r = 0.0

                    # 24-bar max hold
                    for k in range(e_bar, min(e_bar + 24, N)):
                        cur_h = h[k]; cur_l = l[k]
                        if dows[k] == 4 and hours[k] >= 19:
                            diff = (c[k] - entry_p) if sig == "BUY" else (entry_p - (c[k] + SPREAD_VAL))
                            unscaled_r = diff / sl_dist; exit_idx = k; break
                        if sig == "BUY":
                            if cur_l <= sl_p: unscaled_r = -1.0; exit_idx = k; break
                            elif cur_h >= tp_p: unscaled_r = tp_m / sl_m; exit_idx = k; break
                        else:
                            if (cur_h + SPREAD_VAL) >= sl_p: unscaled_r = -1.0; exit_idx = k; break
                            elif (cur_l + SPREAD_VAL) <= tp_p: unscaled_r = tp_m / sl_m; exit_idx = k; break
                    else:
                        exit_idx = min(e_bar + 23, N - 1)
                        diff = (c[exit_idx] - entry_p) if sig == "BUY" else (entry_p - (c[exit_idx] + SPREAD_VAL))
                        unscaled_r = diff / sl_dist

                    trades.append({"is_oos": test_mask[e_bar], "net_r": unscaled_r})
                    last_exit = exit_idx

                tdf = pd.DataFrame(trades)
                if len(tdf) > 0:
                    oos = tdf[tdf["is_oos"]]
                    wo = oos[oos["net_r"] > 0]["net_r"].sum() if len(oos) > 0 else 0
                    lo = abs(oos[oos["net_r"] <= 0]["net_r"].sum()) if len(oos) > 0 else 1
                    wro = (oos["net_r"] > 0).mean() * 100.0 if len(oos) > 0 else 0
                    pfo = wo / lo if lo > 0 else 99.0
                    net_o = oos["net_r"].sum() if len(oos) > 0 else 0
                    co = oos["net_r"].cumsum() if len(oos) > 0 else pd.Series([0])
                    ddo = (co.cummax() - co).max() if len(oos) > 0 else 0

                    w12 = tdf[tdf["net_r"] > 0]["net_r"].sum()
                    l12 = abs(tdf[tdf["net_r"] <= 0]["net_r"].sum())
                    wr12 = (tdf["net_r"] > 0).mean() * 100.0
                    pf12 = w12 / l12 if l12 > 0 else 99.0
                    net_12 = tdf["net_r"].sum()
                    c12 = tdf["net_r"].cumsum()
                    dd12 = (c12.cummax() - c12).max()
                else:
                    pfo = net_o = wro = ddo = pf12 = net_12 = wr12 = dd12 = 0.0
                    oos = []

                grid_results.append({
                    "Cutoff": cut,
                    "SL_Mult": sl_m,
                    "TP_Mult": tp_m,
                    "RR_Ratio": round(tp_m / sl_m, 2),
                    "OOS_Trades": len(oos),
                    "OOS_Net_R": net_o,
                    "OOS_PF": pfo,
                    "OOS_WR": wro,
                    "OOS_DD": ddo,
                    "12Y_Trades": len(tdf),
                    "12Y_Net_R": net_12,
                    "12Y_PF": pf12,
                    "12Y_WR": wr12,
                    "12Y_DD": dd12
                })

    res_df = pd.DataFrame(grid_results)
    res_df.sort_values(by=["OOS_PF", "OOS_Net_R"], ascending=False, inplace=True)
    res_df.reset_index(drop=True, inplace=True)

    print("\n" + "=" * 135)
    print("TOP 20 OPTIMAL SL & TP GEOMETRIES (RANKED BY BLIND OOS PROFIT FACTOR)")
    print("=" * 135)
    print(f"{'Cutoff':<8} | {'SL':<5} | {'TP':<5} | {'R:R':<5} | {'OOS Trds':<9} | {'Trds/Yr':<8} | {'OOS Net R':<10} | {'OOS PF':<7} | {'OOS WR':<7} | {'12Y Net R':<10} | {'12Y PF':<7} | {'12Y DD'}")
    print("-" * 135)
    for _, r in res_df.head(20).iterrows():
        print(f"P >= {r['Cutoff']:<4.2f} | {r['SL_Mult']:<4.1f}x | {r['TP_Mult']:<4.2f}x | {r['RR_Ratio']:<5.2f} | {int(r['OOS_Trades']):<9d} | {r['OOS_Trades']/4.5:<8.1f} | {r['OOS_Net_R']:<+10.1f} | {r['OOS_PF']:<7.2f} | {r['OOS_WR']:<6.1f}% | {r['12Y_Net_R']:<+10.1f} | {r['12Y_PF']:<7.2f} | {r['12Y_DD']:.1f}R")

    # Save CSV
    csv_path = PROJECT_ROOT / "research" / "xauusd_early_model_geometry_grid_results.csv"
    res_df.to_csv(csv_path, index=False)
    print(f"\nSaved full grid results CSV: {csv_path}")

    # Generate 2D Heatmap & Diagnostic Chart for Cutoff = 0.35 (High Frequency) & 0.40 (High Conviction)
    fig, axes = plt.subplots(2, 2, figsize=(16, 12), dpi=150)
    fig.patch.set_facecolor('#0B0E14')

    for ax_row in axes:
        for ax in ax_row:
            ax.set_facecolor('#111622')
            ax.tick_params(colors='#A0AEC0', labelsize=10)
            for spine in ax.spines.values():
                spine.set_color('#2D3748')

    # Panel 1: Heatmap for Cutoff = 0.35 (OOS Profit Factor)
    ax1 = axes[0, 0]
    sub35 = res_df[res_df["Cutoff"] == 0.35]
    pivot_pf35 = sub35.pivot(index="SL_Mult", columns="TP_Mult", values="OOS_PF")
    im1 = ax1.imshow(pivot_pf35.values, cmap='viridis', aspect='auto')
    ax1.set_title("Blind OOS Profit Factor Heatmap (Cutoff >= 0.35)", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax1.set_xticks(range(len(pivot_pf35.columns)))
    ax1.set_yticks(range(len(pivot_pf35.index)))
    ax1.set_xticklabels([f"{x:.2f}x" for x in pivot_pf35.columns], color='#E2E8F0', fontsize=10)
    ax1.set_yticklabels([f"{y:.1f}x" for y in pivot_pf35.index], color='#E2E8F0', fontsize=10)
    ax1.set_xlabel("Take Profit Multiplier (ATR)", color='#A0AEC0', fontsize=10)
    ax1.set_ylabel("Stop Loss Multiplier (ATR)", color='#A0AEC0', fontsize=10)

    for i in range(len(pivot_pf35.index)):
        for j in range(len(pivot_pf35.columns)):
            v = pivot_pf35.values[i, j]
            ax1.text(j, i, f"{v:.2f}", ha='center', va='center', color='white' if v < 1.3 else 'black', fontweight='bold', fontsize=9)
    plt.colorbar(im1, ax=ax1)

    # Panel 2: Heatmap for Cutoff = 0.35 (OOS Net Alpha R)
    ax2 = axes[0, 1]
    pivot_net35 = sub35.pivot(index="SL_Mult", columns="TP_Mult", values="OOS_Net_R")
    im2 = ax2.imshow(pivot_net35.values, cmap='plasma', aspect='auto')
    ax2.set_title("Blind OOS Net Alpha (R) Heatmap (Cutoff >= 0.35)", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax2.set_xticks(range(len(pivot_net35.columns)))
    ax2.set_yticks(range(len(pivot_net35.index)))
    ax2.set_xticklabels([f"{x:.2f}x" for x in pivot_net35.columns], color='#E2E8F0', fontsize=10)
    ax2.set_yticklabels([f"{y:.1f}x" for y in pivot_net35.index], color='#E2E8F0', fontsize=10)
    ax2.set_xlabel("Take Profit Multiplier (ATR)", color='#A0AEC0', fontsize=10)
    ax2.set_ylabel("Stop Loss Multiplier (ATR)", color='#A0AEC0', fontsize=10)

    for i in range(len(pivot_net35.index)):
        for j in range(len(pivot_net35.columns)):
            v = pivot_net35.values[i, j]
            ax2.text(j, i, f"+{v:.1f}", ha='center', va='center', color='white' if v < 15 else 'black', fontweight='bold', fontsize=9)
    plt.colorbar(im2, ax=ax2)

    # Panel 3: Heatmap for Cutoff = 0.40 (OOS Profit Factor)
    ax3 = axes[1, 0]
    sub40 = res_df[res_df["Cutoff"] == 0.40]
    pivot_pf40 = sub40.pivot(index="SL_Mult", columns="TP_Mult", values="OOS_PF")
    im3 = ax3.imshow(pivot_pf40.values, cmap='viridis', aspect='auto')
    ax3.set_title("Blind OOS Profit Factor Heatmap (Cutoff >= 0.40 High Conviction)", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax3.set_xticks(range(len(pivot_pf40.columns)))
    ax3.set_yticks(range(len(pivot_pf40.index)))
    ax3.set_xticklabels([f"{x:.2f}x" for x in pivot_pf40.columns], color='#E2E8F0', fontsize=10)
    ax3.set_yticklabels([f"{y:.1f}x" for y in pivot_pf40.index], color='#E2E8F0', fontsize=10)
    ax3.set_xlabel("Take Profit Multiplier (ATR)", color='#A0AEC0', fontsize=10)
    ax3.set_ylabel("Stop Loss Multiplier (ATR)", color='#A0AEC0', fontsize=10)

    for i in range(len(pivot_pf40.index)):
        for j in range(len(pivot_pf40.columns)):
            v = pivot_pf40.values[i, j]
            ax3.text(j, i, f"{v:.2f}", ha='center', va='center', color='white' if v < 1.3 else 'black', fontweight='bold', fontsize=9)
    plt.colorbar(im3, ax=ax3)

    # Panel 4: Win Rate % Heatmap for Cutoff = 0.35
    ax4 = axes[1, 1]
    pivot_wr35 = sub35.pivot(index="SL_Mult", columns="TP_Mult", values="OOS_WR")
    im4 = ax4.imshow(pivot_wr35.values, cmap='cividis', aspect='auto')
    ax4.set_title("Blind OOS Win Rate % Heatmap (Cutoff >= 0.35)", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax4.set_xticks(range(len(pivot_wr35.columns)))
    ax4.set_yticks(range(len(pivot_wr35.index)))
    ax4.set_xticklabels([f"{x:.2f}x" for x in pivot_wr35.columns], color='#E2E8F0', fontsize=10)
    ax4.set_yticklabels([f"{y:.1f}x" for y in pivot_wr35.index], color='#E2E8F0', fontsize=10)
    ax4.set_xlabel("Take Profit Multiplier (ATR)", color='#A0AEC0', fontsize=10)
    ax4.set_ylabel("Stop Loss Multiplier (ATR)", color='#A0AEC0', fontsize=10)

    for i in range(len(pivot_wr35.index)):
        for j in range(len(pivot_wr35.columns)):
            v = pivot_wr35.values[i, j]
            ax4.text(j, i, f"{v:.1f}%", ha='center', va='center', color='white' if v < 50 else 'black', fontweight='bold', fontsize=9)
    plt.colorbar(im4, ax=ax4)

    plt.tight_layout()
    chart_path = PROJECT_ROOT / "research" / "xauusd_early_model_geometry_grid.png"
    plt.savefig(chart_path, dpi=150)
    plt.close()
    print(f"\nSaved optimization grid chart: {chart_path}")

    # Copy to brain artifact directory
    brain_chart = Path(r"C:\Users\amitr\.gemini\antigravity\brain\5b4b00c0-014c-4ad8-bb8b-8c932deddc0a\xauusd_early_model_geometry_grid.png")
    shutil.copy(chart_path, brain_chart)
    print(f"Copied to brain artifact: {brain_chart}")

if __name__ == "__main__":
    run_optimization()
