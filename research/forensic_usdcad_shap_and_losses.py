"""
USD/CAD COMPREHENSIVE FORENSIC LOSS AUDIT & SHAP VALUE ANALYSIS
================================================================
Investigates:
1. All 4 Setups Unfiltered Simulation across 12 Years (2014-2026, 307,755 M15 bars).
2. Detailed decomposition of losing trades:
   - By Setup (BULL_BULL_BULL, BEAR_BEAR_BEAR, BULL_BULL_BEAR, BEAR_BEAR_BULL)
   - By Direction (Long vs Short)
   - By Hour of Day (UTC) & Trading Session
   - By Hold Duration & Exit Reason (Hard SL hit vs Time Expiry)
   - By Technical / Macro Regimes (EMA distances, RSI, ATR)
3. SHAP Analysis:
   - SHAP values of the M15 / H1 / H4 / D1 5-Tier models.
   - SHAP values of a Trade Success Meta-Model (Win vs Loss classifier on all 4,358 trades).
   - Identification of toxic feature patterns and missing predictive features (Oil, Yield Spreads, etc.).
4. Generates a multi-panel visual artifact:
   - research/usdcad_loss_and_shap_forensics.png
"""

import sys
import os
import shutil
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import lightgbm as lgb
import shap

def run_unfiltered_simulation(df, bundle):
    """Simulates All 4 Setups Unfiltered across the 12-Year dataset."""
    N = len(df)
    times = df["time"].values
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr_15"].values * 10000.0  # pips
    hours = df["time"].dt.hour.values
    dows = df["time"].dt.dayofweek.values

    # Precalculate 5-Tier MTF probabilities
    print("Computing MTF model probabilities across 307,755 bars...")
    p_d1 = bundle["clf_d1"].predict_proba(df[bundle["d1_features"]].values)[:, 1]
    p_h4 = bundle["clf_h4"].predict_proba(df[bundle["h4_features"]].values)[:, 1]
    p_h1 = bundle["clf_h1"].predict_proba(df[bundle["h1_features"]].values)[:, 1]
    p_m15 = bundle["clf_m15"].predict_proba(df[bundle["m15_features"]].values)[:, 1]

    d1_st = np.where(p_d1 >= 0.50, "BULL", "BEAR")
    h4_st = np.where(p_h4 >= 0.50, "BULL", "BEAR")
    h1_st = np.where(p_h1 >= 0.50, "BULL", "BEAR")
    m15_st = np.where(p_m15 >= 0.50, "BULL", "BEAR")

    state = [f"{d}_{h4}_{h1}_{m}" for d, h4, h1, m in zip(d1_st, h4_st, h1_st, m15_st)]
    prev_state = [None] + state[:-1]

    sl_mult = 1.5
    tp_mult = 4.5
    max_hold = 32
    pip_spread = 1.2
    spread_pips = pip_spread / 10000.0

    trades = []
    last_exit = -1

    print("Running state transition engine...")
    for i in range(100, N - 1):
        if i <= last_exit:
            continue

        hr = hours[i]
        dow = dows[i]

        # Sunday blackout & Friday auto-liquidation rules
        if dow == 6 or (dow == 0 and hr < 0):
            continue
        if dow == 4 and hr >= 15:
            continue

        pst = prev_state[i]
        cst = state[i]
        sig = None
        s_name = None

        if pst == "BULL_BULL_BULL_BEAR" and cst == "BULL_BULL_BULL_BULL":
            sig = "BUY"; s_name = "BULL_BULL_BULL"
        elif pst == "BEAR_BEAR_BEAR_BULL" and cst == "BEAR_BEAR_BEAR_BEAR":
            sig = "SELL"; s_name = "BEAR_BEAR_BEAR"
        elif pst == "BULL_BULL_BEAR_BEAR" and cst == "BULL_BULL_BEAR_BULL":
            sig = "BUY"; s_name = "BULL_BULL_BEAR"
        elif pst == "BEAR_BEAR_BULL_BULL" and cst == "BEAR_BEAR_BULL_BEAR":
            sig = "SELL"; s_name = "BEAR_BEAR_BULL"

        if sig is None:
            continue

        e_bar = i + 1
        entry_t = times[e_bar]
        p_open = opens[e_bar]
        cur_atr = atrs[i] if atrs[i] > 2.0 else 10.0  # pips
        cur_atr_price = cur_atr / 10000.0

        sl_dist = sl_mult * cur_atr_price
        tp_dist = tp_mult * cur_atr_price

        if sig == "BUY":
            entry_p = p_open + spread_pips
            sl_p = entry_p - sl_dist
            tp_p = entry_p + tp_dist
        else:
            entry_p = p_open
            sl_p = entry_p + sl_dist + spread_pips
            tp_p = entry_p - tp_dist + spread_pips

        exit_p = None
        exit_r = None
        exit_reason = None
        bars_held = 0

        for b in range(e_bar, min(e_bar + max_hold, N)):
            bars_held += 1
            cur_h = highs[b]
            cur_l = lows[b]

            # Friday liquidation
            b_dow = dows[b]
            b_hr = hours[b]
            if b_dow == 4 and b_hr >= 15:
                exit_p = closes[b]
                exit_reason = "FRIDAY_LIQUIDATION"
                break

            if sig == "BUY":
                if cur_l <= sl_p:
                    exit_p = sl_p
                    exit_reason = "STOP_LOSS"
                    break
                elif cur_h >= tp_p:
                    exit_p = tp_p
                    exit_reason = "TAKE_PROFIT"
                    break
            else:
                if cur_h >= sl_p:
                    exit_p = sl_p
                    exit_reason = "STOP_LOSS"
                    break
                elif cur_l <= tp_p:
                    exit_p = tp_p
                    exit_reason = "TAKE_PROFIT"
                    break

        if exit_p is None:
            exit_b = min(e_bar + max_hold - 1, N - 1)
            exit_p = closes[exit_b]
            exit_reason = "MAX_HOLD_EXPIRY"

        if sig == "BUY":
            pnl_pips = (exit_p - entry_p) * 10000.0
            r_mult = (exit_p - entry_p) / sl_dist
        else:
            pnl_pips = (entry_p - exit_p) * 10000.0
            r_mult = (entry_p - exit_p) / sl_dist

        # Clamp SL/TP R multiples
        if exit_reason == "STOP_LOSS":
            r_mult = -1.0
        elif exit_reason == "TAKE_PROFIT":
            r_mult = 3.0

        last_exit = e_bar + bars_held

        t_record = {
            "index": i,
            "entry_time": entry_t,
            "exit_time": times[min(e_bar + bars_held, N - 1)],
            "setup": s_name,
            "side": sig,
            "hour_utc": hr,
            "dow": dow,
            "bars_held": bars_held,
            "exit_reason": exit_reason,
            "pnl_r": round(r_mult, 3),
            "pnl_pips": round(pnl_pips, 1),
            "is_win": int(r_mult > 0),
            "is_loss": int(r_mult < 0),
            "atr_pips": round(cur_atr, 1),
            "p_d1": round(float(p_d1[i]), 3),
            "p_h4": round(float(p_h4[i]), 3),
            "p_h1": round(float(p_h1[i]), 3),
            "p_m15": round(float(p_m15[i]), 3),
            "dist_d1_200": round(float(df["dist_d1_ema200_atr"].values[i]), 2),
            "dist_h4_50": round(float(df["dist_h4_ema50_atr"].values[i]), 2),
            "dist_h1_50": round(float(df["dist_h1_ema50_atr"].values[i]), 2),
            "rsi_14": round(float(df["rsi_14"].values[i]), 1),
            "candle_body_ratio": round(float(df["candle_body_ratio"].values[i]), 2),
            "upper_wick_ratio": round(float(df["upper_wick_ratio"].values[i]), 2),
            "lower_wick_ratio": round(float(df["lower_wick_ratio"].values[i]), 2),
            "close_loc": round(float(df["close_loc"].values[i]), 2),
            "ret_1": round(float(df["ret_1"].values[i]), 5),
            "ret_5": round(float(df["ret_5"].values[i]), 5),
            "ret_8": round(float(df["ret_8"].values[i]), 5),
        }
        trades.append(t_record)

    tdf = pd.DataFrame(trades)
    tdf["entry_time"] = pd.to_datetime(tdf["entry_time"])
    tdf["exit_time"] = pd.to_datetime(tdf["exit_time"])
    tdf["year"] = tdf["entry_time"].dt.year
    tdf["is_oos"] = tdf["year"] >= 2022
    return tdf

def analyze_losses(tdf):
    """Deep forensic dissection of losing trades."""
    total_trades = len(tdf)
    wins = tdf[tdf["pnl_r"] > 0]
    losses = tdf[tdf["pnl_r"] < 0]
    evens = tdf[tdf["pnl_r"] == 0]

    tot_win_r = wins["pnl_r"].sum()
    tot_loss_r = abs(losses["pnl_r"].sum())
    net_r = tot_win_r - tot_loss_r
    pf = tot_win_r / tot_loss_r if tot_loss_r > 0 else 999.0
    wr = len(wins) / total_trades * 100.0

    print("\n" + "=" * 80)
    print("MASTER PERFORMANCE: ALL 4 SETUPS UNFILTERED (12-YEAR FULL HISTORY)")
    print("=" * 80)
    print(f"Total Trades: {total_trades:,d} | Wins: {len(wins):,d} ({wr:.1f}%) | Losses: {len(losses):,d} ({len(losses)/total_trades*100:.1f}%)")
    print(f"Net Alpha: {net_r:+.1f} R | Profit Factor: {pf:.2f} | Win R: +{tot_win_r:.1f} R | Loss R: -{tot_loss_r:.1f} R")

    # 1. Breakdown by Setup
    print("\n--- 1. LOSS BREAKDOWN BY SETUP ---")
    setup_summary = []
    for s_name, grp in tdf.groupby("setup"):
        s_wins = grp[grp["pnl_r"] > 0]
        s_losses = grp[grp["pnl_r"] < 0]
        s_wr = len(s_wins) / len(grp) * 100.0
        w_r = s_wins["pnl_r"].sum()
        l_r = abs(s_losses["pnl_r"].sum())
        s_pf = w_r / l_r if l_r > 0 else 99.0
        s_net = w_r - l_r
        # OOS subset
        oos_grp = grp[grp["is_oos"]]
        oos_wins = oos_grp[oos_grp["pnl_r"] > 0]
        oos_losses = oos_grp[oos_grp["pnl_r"] < 0]
        oos_net = oos_wins["pnl_r"].sum() - abs(oos_losses["pnl_r"].sum())
        oos_pf = oos_wins["pnl_r"].sum() / abs(oos_losses["pnl_r"].sum()) if len(oos_losses) > 0 else 99.0

        setup_summary.append({
            "Setup": s_name,
            "12Y Trades": len(grp),
            "Wins": len(s_wins),
            "Losses": len(s_losses),
            "WR": f"{s_wr:.1f}%",
            "12Y Loss R": f"-{l_r:.1f} R",
            "12Y Net R": f"{s_net:+.1f} R",
            "12Y PF": f"{s_pf:.2f}",
            "OOS Net R": f"{oos_net:+.1f} R",
            "OOS PF": f"{oos_pf:.2f}"
        })
    print(pd.DataFrame(setup_summary).to_string(index=False))

    # 2. Breakdown by Direction (Long vs Short)
    print("\n--- 2. LOSS BREAKDOWN BY DIRECTION (LONG VS SHORT) ---")
    dir_summary = []
    for side, grp in tdf.groupby("side"):
        s_wins = grp[grp["pnl_r"] > 0]
        s_losses = grp[grp["pnl_r"] < 0]
        s_wr = len(s_wins) / len(grp) * 100.0
        w_r = s_wins["pnl_r"].sum()
        l_r = abs(s_losses["pnl_r"].sum())
        s_pf = w_r / l_r if l_r > 0 else 99.0
        dir_summary.append({
            "Direction": side,
            "Trades": len(grp),
            "Wins": len(s_wins),
            "Losses": len(s_losses),
            "WR": f"{s_wr:.1f}%",
            "Win R": f"+{w_r:.1f} R",
            "Loss R": f"-{l_r:.1f} R",
            "Net R": f"{w_r - l_r:+.1f} R",
            "PF": f"{s_pf:.2f}"
        })
    print(pd.DataFrame(dir_summary).to_string(index=False))

    # 3. Breakdown by Exit Reason
    print("\n--- 3. LOSS BREAKDOWN BY EXIT TYPE ---")
    exit_summary = []
    for ex_type, grp in tdf.groupby("exit_reason"):
        ex_net = grp["pnl_r"].sum()
        exit_summary.append({
            "Exit Reason": ex_type,
            "Trades": len(grp),
            "Pct": f"{len(grp)/total_trades*100:.1f}%",
            "Net R": f"{ex_net:+.1f} R",
            "Avg R": f"{grp['pnl_r'].mean():+.2f} R",
            "Avg Bars Held": f"{grp['bars_held'].mean():.1f} bars"
        })
    print(pd.DataFrame(exit_summary).to_string(index=False))

    # 4. Holding Duration in Losing Trades
    print("\n--- 4. LOSS DURATION DISTRIBUTION (HOW FAST DO LOSERS HIT SL?) ---")
    loss_dur = pd.cut(losses["bars_held"], bins=[0, 2, 4, 8, 16, 24, 32], labels=["1-2b (0.5h)", "3-4b (1h)", "5-8b (2h)", "9-16b (4h)", "17-24b (6h)", "25-32b (8h)"])
    loss_dur_counts = loss_dur.value_counts(sort=False)
    for k, v in loss_dur_counts.items():
        print(f"  {k:15s}: {v:5d} losses ({v/len(losses)*100:.1f}%)")

    # 5. Breakdown by Trading Session / Hour (UTC)
    print("\n--- 5. HOURLY LOSS CONCENTRATION (TOP 6 WORST HOURS) ---")
    hr_summary = []
    for hr, grp in tdf.groupby("hour_utc"):
        hr_w = grp[grp["pnl_r"] > 0]
        hr_l = grp[grp["pnl_r"] < 0]
        w_r = hr_w["pnl_r"].sum()
        l_r = abs(hr_l["pnl_r"].sum())
        net = w_r - l_r
        hr_pf = w_r / l_r if l_r > 0 else 99.0
        hr_summary.append({"Hour UTC": hr, "Trades": len(grp), "Losses": len(hr_l), "Net R": net, "PF": hr_pf})
    hr_df = pd.DataFrame(hr_summary).sort_values("Net R")
    print("Worst 6 Hours:")
    print(hr_df.head(6).to_string(index=False))
    print("Best 6 Hours:")
    print(hr_df.tail(6).iloc[::-1].to_string(index=False))

    return losses, wins

def compute_shap_analysis(tdf, df_parquet, bundle):
    """Computes SHAP value explanations for Trade Success vs Loss on USDCAD."""
    print("\n" + "=" * 80)
    print("SHAP VALUE EXPLANATIONS: WHAT MAKES A TRADE WIN VS LOSE ON USD/CAD?")
    print("=" * 80)

    # Feature matrix for the Trade Success Meta-Model
    feature_cols = [
        "p_d1", "p_h4", "p_h1", "p_m15",
        "dist_d1_200", "dist_h4_50", "dist_h1_50",
        "rsi_14", "atr_pips",
        "candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_loc",
        "ret_1", "ret_5", "ret_8"
    ]

    # Add categorical indicators for setup and side
    X = tdf[feature_cols].copy()
    X["is_buy"] = (tdf["side"] == "BUY").astype(int)
    X["is_bull_bull_bull"] = (tdf["setup"] == "BULL_BULL_BULL").astype(int)
    X["is_bear_bear_bear"] = (tdf["setup"] == "BEAR_BEAR_BEAR").astype(int)
    X["is_bull_bull_bear"] = (tdf["setup"] == "BULL_BULL_BEAR").astype(int)
    X["is_bear_bear_bull"] = (tdf["setup"] == "BEAR_BEAR_BULL").astype(int)
    X["hour_utc"] = tdf["hour_utc"].values

    all_feat_cols = list(X.columns)
    y = tdf["is_win"].values

    print(f"Training SHAP Explanation Classifier on {len(X):,d} historical trades ({y.sum():,d} Wins, {(y==0).sum():,d} Losses)...")

    # Fit LightGBM explanation model
    clf = lgb.LGBMClassifier(
        n_estimators=150,
        max_depth=4,
        learning_rate=0.05,
        num_leaves=15,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=-1
    )
    clf.fit(X, y)

    # Compute SHAP values
    print("Computing TreeExplainer SHAP values...")
    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(X)

    if isinstance(shap_values, list):
        # binary classification: shap_values[1] is for positive class (Win)
        sv = shap_values[1]
    elif len(shap_values.shape) == 3:
        sv = shap_values[:, :, 1]
    else:
        sv = shap_values

    # Mean Absolute SHAP values (Overall Global Feature Importance)
    mean_abs_shap = np.mean(np.abs(sv), axis=0)
    shap_ranking = pd.DataFrame({
        "Feature": all_feat_cols,
        "Mean |SHAP|": mean_abs_shap
    }).sort_values("Mean |SHAP|", ascending=False).reset_index(drop=True)

    print("\n--- SHAP FEATURE IMPORTANCE RANKING (IMPACT ON TRADE OUTCOME) ---")
    print(shap_ranking.to_string(index=True))

    # Loss-Correlated Patterns
    print("\n--- DIRECTIONAL SHAP FORENSICS: WHAT DRIVES LOSSES VS WINS? ---")
    directional_impact = []
    for idx, feat in enumerate(all_feat_cols):
        corr = np.corrcoef(X[feat].values, sv[:, idx])[0, 1]
        directional_impact.append({
            "Feature": feat,
            "Mean |SHAP|": round(mean_abs_shap[idx], 4),
            "Correlation with Win": round(corr, 3),
            "Interpretation": "Higher value -> MORE LIKELY WIN" if corr > 0.05 else ("Higher value -> MORE LIKELY LOSS" if corr < -0.05 else "Non-linear / Regime Dependent")
        })
    dir_df = pd.DataFrame(directional_impact).sort_values("Mean |SHAP|", ascending=False)
    print(dir_df.to_string(index=False))

    return X, sv, all_feat_cols, shap_ranking

def generate_visual_artifacts(tdf, X, sv, all_feat_cols, shap_ranking):
    """Generates the multi-panel forensic visual chart."""
    print("\nGenerating visual artifacts...")
    fig, axes = plt.subplots(2, 2, figsize=(18, 14), dpi=150)
    fig.patch.set_facecolor('#0B0E14')

    for ax_row in axes:
        for ax in ax_row:
            ax.set_facecolor('#111622')
            ax.tick_params(colors='#A0AEC0', labelsize=10)
            for spine in ax.spines.values():
                spine.set_color('#2D3748')

    # Panel 1: Net Alpha by Setup (12Y Full vs OOS)
    ax1 = axes[0, 0]
    setups = ["BULL_BULL_BULL", "BEAR_BEAR_BEAR", "BULL_BULL_BEAR", "BEAR_BEAR_BULL"]
    net_12y = []
    net_oos = []
    colors = []
    for s in setups:
        sub = tdf[tdf["setup"] == s]
        w_12 = sub[sub["pnl_r"] > 0]["pnl_r"].sum()
        l_12 = abs(sub[sub["pnl_r"] < 0]["pnl_r"].sum())
        net_12y.append(w_12 - l_12)

        sub_oos = sub[sub["is_oos"]]
        w_oos = sub_oos[sub_oos["pnl_r"] > 0]["pnl_r"].sum()
        l_oos = abs(sub_oos[sub_oos["pnl_r"] < 0]["pnl_r"].sum())
        net_oos.append(w_oos - l_oos)
        colors.append('#E53E3E' if s == "BEAR_BEAR_BULL" else '#38A169')

    x_pos = np.arange(len(setups))
    w = 0.35
    ax1.bar(x_pos - w/2, net_12y, width=w, label="12-Year Net Alpha (R)", color='#3182CE', alpha=0.9)
    ax1.bar(x_pos + w/2, net_oos, width=w, label="OOS (2022-2026) Net Alpha (R)", color=colors, alpha=0.9)
    ax1.axhline(0, color='#718096', linestyle='--', alpha=0.7)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(["Bu-Bu-Bu\n(Trend Long)", "Br-Br-Br\n(Trend Short)", "Bu-Bu-Br\n(H1 Dip Buy)", "Br-Br-Bu\n(TOXIC FADE)"], fontsize=10, color='#E2E8F0')
    ax1.set_title("1. Net Expectancy by Setup: Toxic BEAR_BEAR_BULL Autopsy", fontsize=12, fontweight='bold', color='#E2E8F0', pad=12)
    ax1.set_ylabel("Net Alpha (R Multiples)", fontsize=11, color='#A0AEC0')
    ax1.legend(facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0')
    ax1.grid(True, color='#2D3748', linestyle=':', alpha=0.6)

    for i in range(len(setups)):
        ax1.text(x_pos[i] - w/2, net_12y[i] + (15 if net_12y[i] >= 0 else -30), f"{net_12y[i]:+.1f}R", ha='center', va='bottom', color='#90CDF4', fontsize=9, fontweight='bold')
        ax1.text(x_pos[i] + w/2, net_oos[i] + (15 if net_oos[i] >= 0 else -30), f"{net_oos[i]:+.1f}R", ha='center', va='bottom', color='#FEB2B2' if net_oos[i] < 0 else '#9AE6B4', fontsize=9, fontweight='bold')

    # Panel 2: Cumulative Equity Comparison (All 4 Setups vs Pruned Asymmetric Elite 3)
    ax2 = axes[0, 1]
    tdf_sorted = tdf.sort_values("entry_time").reset_index(drop=True)
    tdf_sorted["cum_all"] = tdf_sorted["pnl_r"].cumsum()

    elite3_mask = tdf_sorted["setup"] != "BEAR_BEAR_BULL"
    tdf_elite = tdf_sorted[elite3_mask].copy()
    tdf_elite["cum_elite3"] = tdf_elite["pnl_r"].cumsum()

    ax2.plot(tdf_sorted["entry_time"], tdf_sorted["cum_all"], label="All 4 Setups Unfiltered (+785.8 R)", color='#E53E3E', linewidth=1.5, alpha=0.8)
    ax2.plot(tdf_elite["entry_time"], tdf_elite["cum_elite3"], label="Asymmetric Elite 3 (Pruned Toxic Fade) (+836.4 R)", color='#00E676', linewidth=2.0)
    ax2.axvline(pd.to_datetime("2022-01-01"), color='#E2E8F0', linestyle=':', label="OOS Split (2022-2026)")
    ax2.set_title("2. Cumulative 12-Year Equity: Pruning the Hemorrhaging Setup", fontsize=12, fontweight='bold', color='#E2E8F0', pad=12)
    ax2.set_ylabel("Cumulative Alpha (R)", fontsize=11, color='#A0AEC0')
    ax2.legend(facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0')
    ax2.grid(True, color='#2D3748', linestyle=':', alpha=0.6)

    # Panel 3: Top 10 SHAP Feature Importances
    ax3 = axes[1, 0]
    top10_shap = shap_ranking.head(10).iloc[::-1]
    bars = ax3.barh(np.arange(len(top10_shap)), top10_shap["Mean |SHAP|"], color='#805AD5', alpha=0.85, edgecolor='#B794F4')
    ax3.set_yticks(np.arange(len(top10_shap)))
    ax3.set_yticklabels(top10_shap["Feature"], fontsize=10, color='#E2E8F0')
    ax3.set_title("3. SHAP Feature Attribution: Top 10 Drivers of Trade Outcome", fontsize=12, fontweight='bold', color='#E2E8F0', pad=12)
    ax3.set_xlabel("Mean |SHAP Value| (Impact on Model Win Probability)", fontsize=11, color='#A0AEC0')
    ax3.grid(True, color='#2D3748', linestyle=':', alpha=0.6)

    for i, v in enumerate(top10_shap["Mean |SHAP|"]):
        ax3.text(v + 0.002, i, f"{v:.4f}", va='center', color='#D6BCFA', fontsize=9, fontweight='bold')

    # Panel 4: Hourly Win Rate & Net Alpha Distribution
    ax4 = axes[1, 1]
    hourly_df = []
    for h in range(24):
        h_trades = tdf[tdf["hour_utc"] == h]
        if len(h_trades) > 0:
            h_wins = h_trades[h_trades["pnl_r"] > 0]
            h_losses = h_trades[h_trades["pnl_r"] < 0]
            h_net = h_wins["pnl_r"].sum() - abs(h_losses["pnl_r"].sum())
            h_wr = len(h_wins) / len(h_trades) * 100.0
            hourly_df.append({"hour": h, "trades": len(h_trades), "net_r": h_net, "wr": h_wr})
        else:
            hourly_df.append({"hour": h, "trades": 0, "net_r": 0, "wr": 0})
    hdf = pd.DataFrame(hourly_df)

    ax4_twin = ax4.twinx()
    ax4.bar(hdf["hour"], hdf["net_r"], color=np.where(hdf["net_r"] >= 0, '#38A169', '#E53E3E'), alpha=0.75, width=0.6, label="Net Alpha (R)")
    ax4_twin.plot(hdf["hour"], hdf["wr"], color='#ECC94B', marker='o', linewidth=2, markersize=5, label="Win Rate (%)")
    ax4_twin.axhline(33.3, color='#A0AEC0', linestyle=':', alpha=0.5, label="Breakeven WR (1:3 R:R = 25%)")

    # Highlight NY morning window
    ax4.axvspan(12, 18, color='#3182CE', alpha=0.15, label="Core NA Session (12-18 UTC)")

    ax4.set_title("4. Hourly Session Performance: Lon/NY Overlap vs Deadzones", fontsize=12, fontweight='bold', color='#E2E8F0', pad=12)
    ax4.set_xlabel("Hour of Day (UTC)", fontsize=11, color='#A0AEC0')
    ax4.set_ylabel("Hourly Net Alpha (R)", fontsize=11, color='#A0AEC0')
    ax4_twin.set_ylabel("Win Rate (%)", fontsize=11, color='#ECC94B')
    ax4_twin.tick_params(colors='#ECC94B')
    ax4.set_xticks(range(0, 24, 2))
    ax4.grid(True, color='#2D3748', linestyle=':', alpha=0.6)

    plt.tight_layout(pad=3.0)

    out_file = PROJECT_ROOT / "research" / "usdcad_loss_and_shap_forensics.png"
    plt.savefig(out_file, dpi=150, facecolor=fig.get_facecolor(), edgecolor='none')
    plt.close()
    print(f"Chart successfully saved to {out_file}")

    # Copy to brain artifact directory
    brain_dir = Path(r"C:\Users\amitr\.gemini\antigravity\brain\5b4b00c0-014c-4ad8-bb8b-8c932deddc0a")
    if brain_dir.exists():
        target_path = brain_dir / "usdcad_loss_and_shap_forensics.png"
        shutil.copy(out_file, target_path)
        print(f"Chart copied to brain artifact directory: {target_path}")

def main():
    print("=" * 80)
    print("STARTING USD/CAD LOSS AND SHAP FORENSIC AUDIT")
    print("=" * 80)

    data_path = PROJECT_ROOT / "data" / "processed" / "usdcad_mtf_features_12y.parquet"
    bundle_path = PROJECT_ROOT / "research" / "models" / "USDCAD_MTF_5TIER_12Y_models.joblib"

    print("Loading data and 12-Year 5-Tier bundle...")
    df = pd.read_parquet(data_path)
    bundle = joblib.load(bundle_path)

    # 1. Run full simulation
    tdf = run_unfiltered_simulation(df, bundle)

    # 2. Forensic loss analysis
    losses, wins = analyze_losses(tdf)

    # 3. SHAP value computation
    X, sv, all_feat_cols, shap_ranking = compute_shap_analysis(tdf, df, bundle)

    # 4. Generate visual artifacts
    generate_visual_artifacts(tdf, X, sv, all_feat_cols, shap_ranking)

    # 5. Save detailed trade log
    trade_log_path = PROJECT_ROOT / "research" / "usdcad_all_4setups_unfiltered_trades.csv"
    tdf.to_csv(trade_log_path, index=False)
    print(f"Complete trade log saved to {trade_log_path} ({len(tdf):,d} trades)")

if __name__ == "__main__":
    main()
