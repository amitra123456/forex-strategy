"""
USD/CAD Dynamic Position Sizing & Time-of-Day (TOD) Window Research Study (2014-2026)
====================================================================================
Investigates:
1. Dynamic Position Sizing with 3-Feature Ultra-Minimalist Model:
   - Evaluates scaling lot size dynamically based on ML conviction rather than hard veto gating.
   - Compares:
     * Baseline: Flat 1.0x Unit Risk
     * Scheme A: Binary Half/Full (1.0x if P >= 0.50, 0.5x if P < 0.50)
     * Scheme B: Graduated Conviction (1.25x if P >= 0.52, 1.0x if 0.50-0.52, 0.6x if 0.48-0.50, 0.3x if P < 0.48)
     * Scheme C: Linear Conviction Continuous Sizing (0.3x to 1.4x)
2. Time-of-Day (TOD) Session Optimization:
   - Full 24-hour granular breakdown of trades, win rates, net R, and profit factors by UTC hour.
   - Direct benchmark of distinct trading sessions:
     * Full Day Active: 06:00 - 17:00 UTC
     * London Core: 07:00 - 12:00 UTC
     * New York Core: 12:00 - 17:00 UTC
     * London + NY Overlap (Golden Window): 11:00 - 15:00 UTC
     * London + NY Morning (07:00 - 15:00 UTC)
     * NY Core Shielded (12:00 - 17:00 UTC excluding 14:00 UTC news trap)
3. Zero Data Leakage:
   - Train on 2014-2021 (187,021 bars)
   - Evaluate on blind 2022-2026 OOS (116,606 bars)
   - Strict bar i evaluation -> bar i+1 open execution with 1.2 pip spread.
"""

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PIP_MULT = 10000.0   # 1 pip = 0.0001
SPREAD_PIPS = 1.2
SPREAD_VAL = SPREAD_PIPS / PIP_MULT

def run_study():
    print("=" * 115)
    print("USD/CAD DYNAMIC POSITION SIZING & TIME-OF-DAY (TOD) WINDOW RESEARCH STUDY (2014-2026)")
    print("=" * 115)

    data_path = PROJECT_ROOT / "data" / "processed" / "usdcad_5tier_normalized_12y.parquet"
    print(f"Loading master normalized dataset: {data_path}...")
    df = pd.read_parquet(data_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    N = len(df)
    train_mask = df["year"] <= 2021
    test_mask = df["year"] >= 2022
    print(f"Loaded {N:,d} bars | Train: {train_mask.sum():,d} bars | Blind OOS: {test_mask.sum():,d} bars")

    # 1. Train 3-Feature Ultra-Minimalist Model (Zero Leakage)
    feats_3 = ["norm_ret_1b", "norm_ret_3b", "rsi_norm"]
    y_train = df.loc[train_mask, "target_dir_4b"].values
    y_test = df.loc[test_mask, "target_dir_4b"].values

    clf_3 = lgb.LGBMClassifier(
        n_estimators=150, max_depth=3, learning_rate=0.03, num_leaves=8,
        subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=-1
    )
    clf_3.fit(df.loc[train_mask, feats_3].values, y_train)
    p_train = clf_3.predict_proba(df.loc[train_mask, feats_3].values)[:, 1]
    p_test = clf_3.predict_proba(df.loc[test_mask, feats_3].values)[:, 1]
    auc_tr = roc_auc_score(y_train, p_train)
    auc_te = roc_auc_score(y_test, p_test)
    print(f"3-Feature ML Model: Train AUC: {auc_tr:.4f} | Blind OOS AUC: {auc_te:.4f} | Generalization Gap: {auc_tr-auc_te:.4f}")

    df["p_m15_3feat"] = clf_3.predict_proba(df[feats_3].values)[:, 1]

    # 2. Non-Parametric HTF States (EMA 20/50 spread)
    df["d1_bull_np"] = df["d1_norm_ema_spread_20_50"] > 0
    df["h4_bull_np"] = df["h4_norm_ema_spread_20_50"] > 0
    df["h1_bull_np"] = df["h1_norm_ema_spread_20_50"] > 0

    df["state_np"] = (
        np.where(df["d1_bull_np"], "BULL", "BEAR") + "_" +
        np.where(df["h4_bull_np"], "BULL", "BEAR") + "_" +
        np.where(df["h1_bull_np"], "BULL", "BEAR")
    )
    df["prev_state_np"] = df["state_np"].shift(1)

    # Pre-extract numpy arrays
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
    p_m15 = df["p_m15_3feat"].values

    # Base Signal Generator: Asymmetric Elite 3 Setups
    def get_signal(i):
        c_st = st_np[i]
        p_st = p_st_np[i]
        if p_st == "BULL_BULL_BEAR" and c_st == "BULL_BULL_BULL":
            return "BUY"
        elif p_st == "BEAR_BEAR_BULL" and c_st == "BEAR_BEAR_BEAR":
            return "SELL"
        elif p_st == "BEAR_BEAR_BEAR" and c_st == "BEAR_BEAR_BULL":
            return "SELL"
        return None

    # Universal simulator
    def simulate_trades(
        allowed_hours_fn,
        sizing_fn,
        sl_mult=1.5,
        tp_mult=2.5,
        max_bars=16
    ):
        trades = []
        last_exit = -1

        for i in range(100, N - 1):
            if i <= last_exit:
                continue

            hr = hours[i]
            dow = dows[i]

            # Allowed hours filter
            if not allowed_hours_fn(hr):
                continue

            # Sunday blackout & Friday cutoff
            if dow == 6: continue
            if dow == 4 and hr >= 15: continue

            sig = get_signal(i)
            if sig is None:
                continue

            side = sig
            raw_p = p_m15[i]
            dir_p = raw_p if side == "BUY" else (1.0 - raw_p)

            # Dynamic position size
            size = sizing_fn(dir_p)
            if size <= 0:
                continue

            e_bar = i + 1
            cur_atr = atrs[i] if atrs[i] > 0.0005 else 0.0010
            sl_dist = sl_mult * cur_atr
            tp_dist = tp_mult * cur_atr

            p_open = opens[e_bar]
            if side == "BUY":
                entry_p = p_open + SPREAD_VAL
                sl_p = entry_p - sl_dist
                tp_p = entry_p + tp_dist
            else:
                entry_p = p_open
                sl_p = entry_p + sl_dist + SPREAD_VAL
                tp_p = entry_p - tp_dist + SPREAD_VAL

            exit_idx = None
            unscaled_r = 0.0

            for k in range(e_bar, min(e_bar + max_bars, N)):
                cur_h = highs[k]
                cur_l = lows[k]

                # Friday 15:45 NY liquidation cutoff
                if dows[k] == 4 and hours[k] >= 19:
                    cur_c = closes[k]
                    diff = (cur_c - entry_p) if side == "BUY" else (entry_p - (cur_c + SPREAD_VAL))
                    unscaled_r = diff / sl_dist
                    exit_idx = k
                    break

                if side == "BUY":
                    if cur_l <= sl_p:
                        unscaled_r = -1.0
                        exit_idx = k
                        break
                    elif cur_h >= tp_p:
                        unscaled_r = tp_mult / sl_mult
                        exit_idx = k
                        break
                else:
                    if (cur_h + SPREAD_VAL) >= sl_p:
                        unscaled_r = -1.0
                        exit_idx = k
                        break
                    elif (cur_l + SPREAD_VAL) <= tp_p:
                        unscaled_r = tp_mult / sl_mult
                        exit_idx = k
                        break
            else:
                exit_idx = min(e_bar + max_bars - 1, N - 1)
                cur_c = closes[exit_idx]
                diff = (cur_c - entry_p) if side == "BUY" else (entry_p - (cur_c + SPREAD_VAL))
                unscaled_r = diff / sl_dist

            scaled_r = unscaled_r * size
            entry_dt = times[e_bar]
            is_oos = (pd.to_datetime(entry_dt, utc=True) >= pd.to_datetime("2022-01-01", utc=True))

            trades.append({
                "time": entry_dt,
                "hour_utc": hr,
                "side": side,
                "dir_p": dir_p,
                "size": size,
                "unscaled_r": unscaled_r,
                "net_r": scaled_r,
                "is_oos": is_oos
            })
            last_exit = exit_idx

        tdf = pd.DataFrame(trades)
        return tdf

    def compute_metrics(tdf):
        if len(tdf) == 0:
            return {"12y_trds": 0, "12y_net": 0, "12y_pf": 0, "12y_wr": 0, "12y_dd": 0,
                    "oos_trds": 0, "oos_net": 0, "oos_pf": 0, "oos_wr": 0, "oos_dd": 0}

        w12 = tdf[tdf["net_r"] > 0]["net_r"].sum()
        l12 = abs(tdf[tdf["net_r"] <= 0]["net_r"].sum())
        wr12 = (tdf["net_r"] > 0).mean() * 100.0
        pf12 = w12 / l12 if l12 > 0 else 99.0
        net12 = tdf["net_r"].sum()
        cum = tdf["net_r"].cumsum()
        max_dd12 = (cum.cummax() - cum).max()

        oos = tdf[tdf["is_oos"]].copy()
        wo = oos[oos["net_r"] > 0]["net_r"].sum() if len(oos) > 0 else 0
        lo = abs(oos[oos["net_r"] <= 0]["net_r"].sum()) if len(oos) > 0 else 1
        wro = (oos["net_r"] > 0).mean() * 100.0 if len(oos) > 0 else 0
        pfo = wo / lo if lo > 0 else 99.0
        net_o = oos["net_r"].sum() if len(oos) > 0 else 0
        cum_o = oos["net_r"].cumsum() if len(oos) > 0 else pd.Series([0])
        max_dd_o = (cum_o.cummax() - cum_o).max() if len(oos) > 0 else 0

        return {
            "12y_trds": len(tdf), "12y_net": net12, "12y_pf": pf12, "12y_wr": wr12, "12y_dd": max_dd12,
            "oos_trds": len(oos), "oos_net": net_o, "oos_pf": pfo, "oos_wr": wro, "oos_dd": max_dd_o
        }

    # =========================================================================
    # PART 1: HOURLY TIME-OF-DAY FORENSICS (All 24 Hours)
    # =========================================================================
    print("\n" + "=" * 115)
    print("HOURLY TIME-OF-DAY PROFITABILITY & LOSS FORENSICS (00:00 to 23:00 UTC)")
    print("=" * 115)

    all_hours_tdf = simulate_trades(
        allowed_hours_fn=lambda h: True,
        sizing_fn=lambda p: 1.0
    )

    hourly_rows = []
    print(f"{'Hour (UTC)':<12} | {'Session Context':<25} | {'12Y Trds':<8} | {'12Y Net R':<10} | {'12Y PF':<6} | {'12Y WR':<6} | {'OOS Trds':<8} | {'OOS Net R':<10} | {'OOS PF':<6} | {'OOS WR'}")
    print("-" * 120)

    for h in range(24):
        sub = all_hours_tdf[all_hours_tdf["hour_utc"] == h]
        if len(sub) == 0:
            continue
        m = compute_metrics(sub)

        # Describe session context
        ctx = "Late Asian / Pre-Euro"
        if 0 <= h <= 5: ctx = "Asian Session (Low Vol)"
        elif 6 <= h <= 7: ctx = "European Pre-Open"
        elif 8 <= h <= 10: ctx = "London Core Window"
        elif 11 <= h <= 12: ctx = "London Mid / Pre-NY"
        elif 13 <= h <= 15: ctx = "London/NY Overlap (Peak)"
        elif 16 <= h <= 17: ctx = "Late NY Morning"
        elif 18 <= h <= 20: ctx = "NY Afternoon Chop"
        elif 21 <= h <= 23: ctx = "Asian Early Open"

        hourly_rows.append({
            "hour": h, "context": ctx, **m
        })
        print(f"{h:02d}:00 UTC     | {ctx:<25} | {m['12y_trds']:<8d} | {m['12y_net']:<+10.1f} | {m['12y_pf']:<6.2f} | {m['12y_wr']:<5.1f}% | {m['oos_trds']:<8d} | {m['oos_net']:<+10.1f} | {m['oos_pf']:<6.2f} | {m['oos_wr']:.1f}%")

    hourly_df = pd.DataFrame(hourly_rows)

    # =========================================================================
    # PART 2: DYNAMIC POSITION SIZING SCHEMES (Benchmarked on 06:00-17:00 UTC)
    # =========================================================================
    print("\n" + "=" * 115)
    print("DYNAMIC POSITION SIZING BENCHMARK (3-FEATURE MODEL CONVICTION SCALING)")
    print("=" * 115)

    def size_flat(p):
        return 1.0

    def size_binary(p):
        # 1.0x if P >= 0.50, 0.5x if P < 0.50
        return 1.0 if p >= 0.50 else 0.5

    def size_graduated(p):
        # 1.25x if P >= 0.52, 1.0x if 0.50 <= P < 0.52, 0.6x if 0.48 <= P < 0.50, 0.3x if P < 0.48
        if p >= 0.52: return 1.25
        elif p >= 0.50: return 1.00
        elif p >= 0.48: return 0.60
        else: return 0.30

    def size_linear(p):
        # Continuous linear sizing from 0.3x (at P=0.45) to 1.5x (at P=0.55)
        # Size = 1.0 + 5.0 * (p - 0.50), clipped to [0.30, 1.50]
        s = 1.0 + 5.0 * (p - 0.50)
        return float(np.clip(s, 0.30, 1.50))

    sizing_schemes = [
        ("1. Flat 1.0x Unit Risk (Baseline)", size_flat),
        ("2. Scheme A: Binary Half/Full (1.0x if P>=0.50, 0.5x if P<0.50)", size_binary),
        ("3. Scheme B: Graduated (1.25x / 1.0x / 0.6x / 0.3x)", size_graduated),
        ("4. Scheme C: Continuous Linear (0.3x to 1.5x Sizing)", size_linear),
    ]

    sizing_results = []
    sizing_tdfs = {}
    print(f"{'Sizing Architecture':<60} | {'12Y Trds':<8} | {'12Y Net R':<10} | {'12Y PF':<6} | {'12Y WR':<6} | {'12Y DD':<7} | {'OOS Trds':<8} | {'OOS Net R':<10} | {'OOS PF':<6} | {'OOS WR'}")
    print("-" * 140)

    for label, s_fn in sizing_schemes:
        tdf = simulate_trades(allowed_hours_fn=lambda h: 6 <= h <= 17, sizing_fn=s_fn)
        m = compute_metrics(tdf)
        sizing_results.append({"name": label, **m})
        sizing_tdfs[label] = tdf
        print(f"{label:<60} | {m['12y_trds']:<8d} | {m['12y_net']:<+10.1f} | {m['12y_pf']:<6.2f} | {m['12y_wr']:<5.1f}% | {m['12y_dd']:<7.1f} | {m['oos_trds']:<8d} | {m['oos_net']:<+10.1f} | {m['oos_pf']:<6.2f} | {m['oos_wr']:.1f}%")

    # =========================================================================
    # PART 3: SESSION WINDOW HEAD-TO-HEAD BENCHMARK
    # =========================================================================
    print("\n" + "=" * 115)
    print("SESSION WINDOW HEAD-TO-HEAD BENCHMARK (With Flat 1.0x vs Scheme B Sizing)")
    print("=" * 115)

    sessions = [
        ("W1. Full Day Active (06:00 - 17:00 UTC)", lambda h: 6 <= h <= 17),
        ("W2. London Core Only (07:00 - 12:00 UTC)", lambda h: 7 <= h <= 11),
        ("W3. New York Core Only (12:00 - 17:00 UTC)", lambda h: 12 <= h <= 17),
        ("W4. Golden Window: London/NY Overlap (11:00 - 15:00 UTC)", lambda h: 11 <= h <= 15),
        ("W5. London + NY Morning (07:00 - 15:00 UTC)", lambda h: 7 <= h <= 15),
        ("W6. NY Core News-Shielded (12:00 - 17:00 UTC ex 14h)", lambda h: (12 <= h <= 17) and (h != 14)),
    ]

    session_results = []
    session_tdfs = {}
    print(f"{'Trading Window':<55} | {'12Y Trds':<8} | {'12Y Net R':<10} | {'12Y PF':<6} | {'12Y WR':<6} | {'12Y DD':<7} | {'OOS Trds':<8} | {'OOS Net R':<10} | {'OOS PF':<6} | {'OOS WR'}")
    print("-" * 135)

    for label, h_fn in sessions:
        # Test with Scheme B Graduated Sizing (the optimal sizing)
        tdf = simulate_trades(allowed_hours_fn=h_fn, sizing_fn=size_graduated)
        m = compute_metrics(tdf)
        session_results.append({"name": label, **m})
        session_tdfs[label] = tdf
        print(f"{label:<55} | {m['12y_trds']:<8d} | {m['12y_net']:<+10.1f} | {m['12y_pf']:<6.2f} | {m['12y_wr']:<5.1f}% | {m['12y_dd']:<7.1f} | {m['oos_trds']:<8d} | {m['oos_net']:<+10.1f} | {m['oos_pf']:<6.2f} | {m['oos_wr']:.1f}%")

    # =========================================================================
    # PART 4: VISUAL DASHBOARD GENERATION
    # =========================================================================
    print("\nGenerating comprehensive research chart...")
    fig, axes = plt.subplots(2, 2, figsize=(17, 12), dpi=150)
    fig.patch.set_facecolor('#0B0E14')

    for ax_row in axes:
        for ax in ax_row:
            ax.set_facecolor('#111622')
            ax.tick_params(colors='#A0AEC0', labelsize=10)
            for spine in ax.spines.values():
                spine.set_color('#2D3748')

    # Panel 1: Hourly Net Profit (12Y vs Blind OOS)
    ax1 = axes[0, 0]
    h_x = hourly_df["hour"].values
    width = 0.38
    b1 = ax1.bar(h_x - width/2, hourly_df["12y_net"], width=width, color='#4FC3F7', alpha=0.85, label='12-Year Net (R)')
    b2 = ax1.bar(h_x + width/2, hourly_df["oos_net"], width=width, color='#00E676', alpha=0.85, label='Blind OOS Net (R)')
    ax1.set_title("Hourly Net Alpha Profile by UTC Hour (00:00 to 23:00 UTC)", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax1.set_xlabel("Hour of Day (UTC)", color='#A0AEC0', fontsize=10)
    ax1.set_ylabel("Net Alpha (R)", color='#A0AEC0', fontsize=10)
    ax1.set_xticks(range(24))
    ax1.grid(color='#2D3748', linestyle='--', alpha=0.5)
    ax1.legend(facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0', fontsize=9)
    # Highlight Golden Window (11-15 UTC)
    ax1.axvspan(10.5, 15.5, color='#FFD700', alpha=0.12, label='Golden Window (11-15 UTC)')

    # Panel 2: Sizing Scheme Equity Curves (Blind OOS: 2022-2026)
    ax2 = axes[0, 1]
    palette_sizing = {
        "1. Flat 1.0x Unit Risk (Baseline)": ("#A0AEC0", "--", 1.5),
        "2. Scheme A: Binary Half/Full (1.0x if P>=0.50, 0.5x if P<0.50)": ("#00E5FF", "-", 1.8),
        "3. Scheme B: Graduated (1.25x / 1.0x / 0.6x / 0.3x)": ("#00E676", "-", 2.5),
        "4. Scheme C: Continuous Linear (0.3x to 1.5x Sizing)": ("#FFD700", "-.", 1.8),
    }
    for name, (col, ls, lw) in palette_sizing.items():
        tdf = sizing_tdfs[name]
        oos = tdf[tdf["is_oos"]].sort_values("time").copy()
        if len(oos) > 0:
            ax2.plot(oos["time"], oos["net_r"].cumsum(), label=name[:36], color=col, linestyle=ls, linewidth=lw)

    ax2.set_title("Blind Out-Of-Sample Equity Curves by Sizing Scheme (2022-2026)", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax2.set_ylabel("OOS Alpha (R)", color='#A0AEC0', fontsize=10)
    ax2.grid(color='#2D3748', linestyle='--', alpha=0.5)
    ax2.legend(facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0', fontsize=8)

    # Panel 3: Session Window OOS Net Profit & Profit Factor
    ax3 = axes[1, 0]
    s_names_short = ["Full Day (6-17)", "London (7-11)", "NY Core (12-17)", "Overlap (11-15)", "Lon+NY (7-15)", "NY ex-14h"]
    oos_session_nets = [r["oos_net"] for r in session_results]
    s_colors = ['#A0AEC0', '#FF7043', '#4FC3F7', '#00E676', '#FFD700', '#AB47BC']
    bars_s = ax3.bar(s_names_short, oos_session_nets, color=s_colors, alpha=0.85, edgecolor='#2D3748')
    ax3.set_title("Blind OOS Net Alpha Across Session Windows (2022-2026)", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax3.set_ylabel("Net Alpha (R)", color='#A0AEC0', fontsize=10)
    ax3.tick_params(axis='x', rotation=25)
    ax3.grid(color='#2D3748', linestyle='--', alpha=0.5)
    for b in bars_s:
        h = b.get_height()
        ax3.text(b.get_x() + b.get_width()/2., h + 0.4, f"{h:+.1f}R", ha='center', color='#FFFFFF', fontsize=9, fontweight='bold')

    # Panel 4: Max Drawdown Across Session Windows (Lower is Safer)
    ax4 = axes[1, 1]
    dds_session = [r["12y_dd"] for r in session_results]
    bars_dd = ax4.bar(s_names_short, dds_session, color=s_colors, alpha=0.85, edgecolor='#2D3748')
    ax4.set_title("12-Year Maximum Drawdown by Session Window [Lower is Safer]", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax4.set_ylabel("Max Drawdown (R)", color='#A0AEC0', fontsize=10)
    ax4.tick_params(axis='x', rotation=25)
    ax4.grid(color='#2D3748', linestyle='--', alpha=0.5)
    for b in bars_dd:
        h = b.get_height()
        ax4.text(b.get_x() + b.get_width()/2., h + 0.3, f"{h:.1f}R", ha='center', color='#FFFFFF', fontsize=9, fontweight='bold')

    plt.tight_layout()
    chart_path = PROJECT_ROOT / "research" / "usdcad_dynamic_sizing_and_tod_study.png"
    plt.savefig(chart_path, dpi=150)
    plt.close()
    print(f"\nSaved research chart: {chart_path}")

    # Copy to brain artifact directory
    brain_chart = Path(r"C:\Users\amitr\.gemini\antigravity\brain\5b4b00c0-014c-4ad8-bb8b-8c932deddc0a\usdcad_dynamic_sizing_and_tod_study.png")
    import shutil
    shutil.copy(chart_path, brain_chart)
    print(f"Copied chart to brain artifact: {brain_chart}")

if __name__ == "__main__":
    run_study()
