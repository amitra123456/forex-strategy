"""
Fine-Grained M1 & M3 Threshold Sensitivity Laboratory for USD/CAD
==================================================================
Explores:
- M1 directional cutoff: 0.45 to 0.52
- M3 cutoff: 0.2131 to 0.2400
Evaluates:
- 12-Year (2014-2026) and Blind Out-of-Sample (2022-2026) Net R, PF, WR, Max DD
- Visual Heatmap of OOS Profit Factor & Trade Counts
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PIP_MULT = 10000.0
SPREAD_PIPS = 1.2
SPREAD_VAL = SPREAD_PIPS / PIP_MULT

def run_fine_grid():
    print("=" * 110)
    print("USD/CAD FINE-GRAINED M1 & M3 THRESHOLD SENSITIVITY GRID")
    print("=" * 110)

    bundle_path = PROJECT_ROOT / "models" / "live" / "USDCAD_M15_M1T3_M3T2_bundle.joblib"
    print(f"Loading champion bundle: {bundle_path}...")
    bundle = joblib.load(bundle_path)

    data_path = PROJECT_ROOT / "data" / "processed" / "usdcad_5tier_normalized_12y.parquet"
    print(f"Loading dataset: {data_path}...")
    df = pd.read_parquet(data_path)

    m1_clf = bundle['m1_model']
    m3_clf = bundle['m3_model']
    p_m1 = m1_clf.predict_proba(df[bundle['m1_features']].values)[:, 1]
    m1_conv = np.abs(p_m1 - 0.50)
    X_m3 = np.column_stack([p_m1, m1_conv, df[bundle['m3_aux_features']].values])
    p_m3 = m3_clf.predict_proba(X_m3)[:, 1]

    # Non-parametric states
    df['d1_bull_np'] = df['d1_norm_ema_spread_20_50'] > 0
    df['h4_bull_np'] = df['h4_norm_ema_spread_20_50'] > 0
    df['h1_bull_np'] = df['h1_norm_ema_spread_20_50'] > 0
    df['state_np'] = (
        np.where(df['d1_bull_np'], 'BULL', 'BEAR') + '_' +
        np.where(df['h4_bull_np'], 'BULL', 'BEAR') + '_' +
        np.where(df['h1_bull_np'], 'BULL', 'BEAR')
    )
    df['prev_state_np'] = df['state_np'].shift(1)

    N = len(df)
    times = df['time'].values
    opens = df['open'].values
    highs = df['high'].values
    lows = df['low'].values
    closes = df['close'].values
    hours = df['time'].dt.hour.values
    dows = df['time'].dt.dayofweek.values
    atr_arr = df['atr_15'].values
    st_np = df['state_np'].values
    p_st_np = df['prev_state_np'].values

    # Extract asymmetric transitions in NY Core window (12:00 - 17:00 UTC)
    valid_signals = []
    for i in range(100, N - 1):
        hr = hours[i]; dow = dows[i]
        if not (12 <= hr <= 17): continue
        if dow == 6 or (dow == 4 and hr >= 15): continue
        c_st = st_np[i]; p_st = p_st_np[i]
        sig = None
        if p_st == 'BULL_BULL_BEAR' and c_st == 'BULL_BULL_BULL': sig = 'BUY'
        elif p_st == 'BEAR_BEAR_BULL' and c_st == 'BEAR_BEAR_BEAR': sig = 'SELL'
        elif p_st == 'BEAR_BEAR_BEAR' and c_st == 'BEAR_BEAR_BULL': sig = 'SELL'
        if sig is not None: valid_signals.append((i, sig))

    print(f"Total Base Setups Available in NY Core: {len(valid_signals)}")

    # Define Grids
    m1_cutoffs = [0.45, 0.46, 0.47, 0.48, 0.49, 0.50, 0.51, 0.52]
    m3_cutoffs = [0.2131, 0.2160, 0.2200, 0.2240, 0.2280, 0.2320, 0.2360, 0.2400]

    results = []

    def simulate(m1_cut, m3_cut):
        trades = []
        last_exit = -1
        for i, sig in valid_signals:
            if i <= last_exit: continue
            raw_p = p_m1[i]
            dir_p = raw_p if sig == 'BUY' else (1.0 - raw_p)
            if dir_p < m1_cut: continue
            if p_m3[i] < m3_cut: continue

            # Conviction sizing
            size = float(np.clip(1.0 + 5.0 * (dir_p - 0.50), 0.3, 1.5))
            e_bar = i + 1
            cur_atr = atr_arr[i] if atr_arr[i] > 0.0005 else 0.0010
            sl_dist = 1.5 * cur_atr
            tp_dist = 2.5 * cur_atr
            p_open = opens[e_bar]
            entry_p = p_open + SPREAD_VAL if sig == 'BUY' else p_open
            sl_p = entry_p - sl_dist if sig == 'BUY' else entry_p + sl_dist + SPREAD_VAL
            tp_p = entry_p + tp_dist if sig == 'BUY' else entry_p - tp_dist + SPREAD_VAL

            exit_idx = None
            unscaled_r = 0.0
            for k in range(e_bar, min(e_bar + 16, N)):
                cur_h = highs[k]; cur_l = lows[k]
                if dows[k] == 4 and hours[k] >= 19:
                    cur_c = closes[k]
                    diff = (cur_c - entry_p) if sig == 'BUY' else (entry_p - (cur_c + SPREAD_VAL))
                    unscaled_r = diff / sl_dist; exit_idx = k; break
                if sig == 'BUY':
                    if cur_l <= sl_p: unscaled_r = -1.0; exit_idx = k; break
                    elif cur_h >= tp_p: unscaled_r = 2.5 / 1.5; exit_idx = k; break
                else:
                    if (cur_h + SPREAD_VAL) >= sl_p: unscaled_r = -1.0; exit_idx = k; break
                    elif (cur_l + SPREAD_VAL) <= tp_p: unscaled_r = 2.5 / 1.5; exit_idx = k; break
            else:
                exit_idx = min(e_bar + 15, N - 1)
                cur_c = closes[exit_idx]
                diff = (cur_c - entry_p) if sig == 'BUY' else (entry_p - (cur_c + SPREAD_VAL))
                unscaled_r = diff / sl_dist

            trades.append({
                'time': times[e_bar],
                'net_r': unscaled_r * size,
                'is_oos': pd.to_datetime(times[e_bar], utc=True) >= pd.to_datetime('2022-01-01', utc=True)
            })
            last_exit = exit_idx

        tdf = pd.DataFrame(trades)
        if len(tdf) == 0:
            return {
                "m1_cut": m1_cut, "m3_cut": m3_cut,
                "12y_trades": 0, "oos_trades": 0,
                "12y_net": 0.0, "oos_net": 0.0,
                "12y_pf": 0.0, "oos_pf": 0.0,
                "12y_wr": 0.0, "oos_wr": 0.0,
                "12y_dd": 0.0, "oos_dd": 0.0
            }

        w = tdf[tdf['net_r'] > 0]['net_r'].sum()
        l = abs(tdf[tdf['net_r'] <= 0]['net_r'].sum())
        pf = w / l if l > 0 else (99.0 if w > 0 else 0.0)
        wr = (tdf['net_r'] > 0).mean() * 100.0
        net = tdf['net_r'].sum()
        c = tdf['net_r'].cumsum()
        dd = (c.cummax() - c).max()

        oos = tdf[tdf['is_oos']]
        if len(oos) > 0:
            oos_w = oos[oos['net_r'] > 0]['net_r'].sum()
            oos_l = abs(oos[oos['net_r'] <= 0]['net_r'].sum())
            oos_pf = oos_w / oos_l if oos_l > 0 else (99.0 if oos_w > 0 else 0.0)
            oos_wr = (oos['net_r'] > 0).mean() * 100.0
            oos_net = oos['net_r'].sum()
            co = oos['net_r'].cumsum()
            oos_dd = (co.cummax() - co).max()
        else:
            oos_pf = oos_wr = oos_net = oos_dd = 0.0

        return {
            "m1_cut": m1_cut, "m3_cut": m3_cut,
            "12y_trades": len(tdf), "oos_trades": len(oos),
            "12y_net": net, "oos_net": oos_net,
            "12y_pf": pf, "oos_pf": oos_pf,
            "12y_wr": wr, "oos_wr": oos_wr,
            "12y_dd": dd, "oos_dd": oos_dd
        }

    for m1_c in m1_cutoffs:
        for m3_c in m3_cutoffs:
            res = simulate(m1_c, m3_c)
            results.append(res)

    res_df = pd.DataFrame(results)

    # Print summary table
    print("\n" + "=" * 125)
    print(f"{'M1 Cut':<8} | {'M3 Cut':<8} | {'12Y Trds':<9} | {'12Y Net R':<10} | {'12Y PF':<7} | {'12Y WR':<7} | {'OOS Trds':<9} | {'OOS Net R':<10} | {'OOS PF':<7} | {'OOS WR':<7} | {'OOS DD'}")
    print("-" * 125)
    for _, r in res_df.iterrows():
        print(f"{r['m1_cut']:<8.2f} | {r['m3_cut']:<8.4f} | {int(r['12y_trades']):<9d} | {r['12y_net']:<+10.1f} | {r['12y_pf']:<7.2f} | {r['12y_wr']:<6.1f}% | {int(r['oos_trades']):<9d} | {r['oos_net']:<+10.1f} | {r['oos_pf']:<7.2f} | {r['oos_wr']:<6.1f}% | {r['oos_dd']:.1f}R")

    # Generate 2D Heatmaps
    print("\nGenerating Fine-Grained Threshold Heatmap...")
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), dpi=150)
    fig.patch.set_facecolor('#0B0E14')

    for ax in axes:
        ax.set_facecolor('#111622')
        ax.tick_params(colors='#A0AEC0', labelsize=9)
        for spine in ax.spines.values():
            spine.set_color('#2D3748')

    # Matrix 1: OOS Profit Factor
    ax1 = axes[0]
    pf_mat = np.zeros((len(m1_cutoffs), len(m3_cutoffs)))
    trd_mat = np.zeros((len(m1_cutoffs), len(m3_cutoffs)))

    for i, m1_c in enumerate(m1_cutoffs):
        for j, m3_c in enumerate(m3_cutoffs):
            row = res_df[(res_df["m1_cut"] == m1_c) & (res_df["m3_cut"] == m3_c)].iloc[0]
            pf_mat[i, j] = min(row["oos_pf"], 10.0) # cap display at 10 for color contrast
            trd_mat[i, j] = row["oos_trades"]

    im1 = ax1.imshow(pf_mat, cmap='viridis', aspect='auto')
    ax1.set_title("Blind OOS Profit Factor Heatmap (Capped at 10.0)", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax1.set_xticks(range(len(m3_cutoffs)))
    ax1.set_yticks(range(len(m1_cutoffs)))
    ax1.set_xticklabels([f"{v:.4f}" for v in m3_cutoffs], color='#E2E8F0', fontsize=8, rotation=35)
    ax1.set_yticklabels([f"{v:.2f}" for v in m1_cutoffs], color='#E2E8F0', fontsize=9)
    ax1.set_xlabel("M3 Cutoff (p_m3 >= threshold)", color='#A0AEC0', fontsize=10)
    ax1.set_ylabel("M1 Cutoff (P_dir >= threshold)", color='#A0AEC0', fontsize=10)

    for i in range(len(m1_cutoffs)):
        for j in range(len(m3_cutoffs)):
            val = pf_mat[i, j]
            ax1.text(j, i, f"{val:.2f}", ha='center', va='center', color='white' if val < 4.0 else 'black', fontweight='bold', fontsize=8)

    cbar1 = plt.colorbar(im1, ax=ax1)
    cbar1.ax.tick_params(colors='#A0AEC0')

    # Matrix 2: Blind OOS Net Alpha (R) with Trade Count Annotations
    ax2 = axes[1]
    net_mat = np.zeros((len(m1_cutoffs), len(m3_cutoffs)))
    for i, m1_c in enumerate(m1_cutoffs):
        for j, m3_c in enumerate(m3_cutoffs):
            row = res_df[(res_df["m1_cut"] == m1_c) & (res_df["m3_cut"] == m3_c)].iloc[0]
            net_mat[i, j] = row["oos_net"]

    im2 = ax2.imshow(net_mat, cmap='coolwarm', aspect='auto')
    ax2.set_title("Blind OOS Net Alpha (R) [Text = Trades, Net R]", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax2.set_xticks(range(len(m3_cutoffs)))
    ax2.set_yticks(range(len(m1_cutoffs)))
    ax2.set_xticklabels([f"{v:.4f}" for v in m3_cutoffs], color='#E2E8F0', fontsize=8, rotation=35)
    ax2.set_yticklabels([f"{v:.2f}" for v in m1_cutoffs], color='#E2E8F0', fontsize=9)
    ax2.set_xlabel("M3 Cutoff (p_m3 >= threshold)", color='#A0AEC0', fontsize=10)
    ax2.set_ylabel("M1 Cutoff (P_dir >= threshold)", color='#A0AEC0', fontsize=10)

    for i in range(len(m1_cutoffs)):
        for j in range(len(m3_cutoffs)):
            net_v = net_mat[i, j]
            cnt_v = int(trd_mat[i, j])
            ax2.text(j, i, f"{cnt_v}T\n{net_v:+.1f}R", ha='center', va='center', color='white' if abs(net_v) > 6 else 'black', fontsize=7, fontweight='bold')

    cbar2 = plt.colorbar(im2, ax=ax2)
    cbar2.ax.tick_params(colors='#A0AEC0')

    plt.tight_layout()
    chart_path = PROJECT_ROOT / "research" / "usdcad_threshold_fine_grid.png"
    plt.savefig(chart_path, dpi=150)
    plt.close()
    print(f"Saved threshold heatmap: {chart_path}")

    # Copy to brain artifact directory
    brain_chart = Path(r"C:\Users\amitr\.gemini\antigravity\brain\5b4b00c0-014c-4ad8-bb8b-8c932deddc0a\usdcad_threshold_fine_grid.png")
    import shutil
    shutil.copy(chart_path, brain_chart)
    print(f"Copied heatmap to brain: {brain_chart}")

if __name__ == "__main__":
    run_fine_grid()
