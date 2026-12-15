"""
USD/CAD 3-Feature Ultra-Minimalist vs Legacy Harmonic Head-to-Head Benchmark (2014-2026)
=======================================================================================
Investigates:
1. 3-Feature Ultra-Minimalist Model: Strictly top 3 SHAP features:
   [norm_ret_1b, norm_ret_3b, rsi_norm]
   Combined with non-parametric HTF trend alignment (zero trainable HTF weights).
2. Direct Head-to-Head Benchmark against Legacy USD/CAD Bot:
   - Legacy Harmonic Pullback Engine (D1+ H4- H1+ / D1- H4+ H1- with M15 EMA20 turn)
   - Legacy 4.0x TP / 2.0x SL with 32-bar hold and split limit entry
3. Strict Zero Data Leakage:
   - Train set: 2014-2021 (187,021 bars)
   - Blind Out-Of-Sample (OOS): 2022-2026 (116,606 bars)
   - Strict bar i evaluation -> bar i+1 open execution with 1.2 pip spread.
"""

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, brier_score_loss
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PIP_MULT = 10000.0   # 1 pip = 0.0001
SPREAD_PIPS = 1.2
SPREAD_VAL = SPREAD_PIPS / PIP_MULT

def run_benchmark():
    print("=" * 115)
    print("USD/CAD: 3-FEATURE ULTRA-MINIMALIST vs. LEGACY HARMONIC HEAD-TO-HEAD BENCHMARK (2014-2026)")
    print("=" * 115)

    data_path = PROJECT_ROOT / "data" / "processed" / "usdcad_5tier_normalized_12y.parquet"
    print(f"Loading master normalized dataset: {data_path}...")
    df = pd.read_parquet(data_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    N = len(df)
    print(f"Loaded {N:,d} bars from {df['time'].iloc[0]} to {df['time'].iloc[-1]}")

    # Strict Zero Leakage Splits
    train_mask = df["year"] <= 2021
    test_mask = df["year"] >= 2022

    print(f"Train Set (2014-2021): {train_mask.sum():,d} bars | Blind OOS Set (2022-2026): {test_mask.sum():,d} bars")

    # -------------------------------------------------------------
    # 1. Train 3-Feature Ultra-Minimalist & 4-Feature Minimalist Models
    # -------------------------------------------------------------
    feats_3 = ["norm_ret_1b", "norm_ret_3b", "rsi_norm"]
    feats_4 = ["norm_ret_1b", "norm_ret_3b", "norm_dist_ema20", "rsi_norm"]

    target_col = "target_dir_4b"
    y_train = df.loc[train_mask, target_col].values
    y_test = df.loc[test_mask, target_col].values

    print("\n--- Training Machine Learning Models (Strict 2014-2021 Train, Zero Leakage) ---")

    # 3-Feature Model
    clf_3 = lgb.LGBMClassifier(
        n_estimators=150, max_depth=3, learning_rate=0.03, num_leaves=8,
        subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=-1
    )
    clf_3.fit(df.loc[train_mask, feats_3].values, y_train)
    p_train_3 = clf_3.predict_proba(df.loc[train_mask, feats_3].values)[:, 1]
    p_test_3 = clf_3.predict_proba(df.loc[test_mask, feats_3].values)[:, 1]
    auc_tr_3 = roc_auc_score(y_train, p_train_3)
    auc_te_3 = roc_auc_score(y_test, p_test_3)
    brier_3 = brier_score_loss(y_test, p_test_3)
    df["p_m15_3feat"] = clf_3.predict_proba(df[feats_3].values)[:, 1]

    # 4-Feature Model
    clf_4 = lgb.LGBMClassifier(
        n_estimators=150, max_depth=4, learning_rate=0.03, num_leaves=15,
        subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=-1
    )
    clf_4.fit(df.loc[train_mask, feats_4].values, y_train)
    p_train_4 = clf_4.predict_proba(df.loc[train_mask, feats_4].values)[:, 1]
    p_test_4 = clf_4.predict_proba(df.loc[test_mask, feats_4].values)[:, 1]
    auc_tr_4 = roc_auc_score(y_train, p_train_4)
    auc_te_4 = roc_auc_score(y_test, p_test_4)
    brier_4 = brier_score_loss(y_test, p_test_4)
    df["p_m15_4feat"] = clf_4.predict_proba(df[feats_4].values)[:, 1]

    print(f"3-Feature Ultra-Minimalist: Train AUC: {auc_tr_3:.4f} | Blind OOS AUC: {auc_te_3:.4f} | Gap: {auc_tr_3-auc_te_3:.4f} | Brier: {brier_3:.4f}")
    print(f"4-Feature Minimalist:       Train AUC: {auc_tr_4:.4f} | Blind OOS AUC: {auc_te_4:.4f} | Gap: {auc_tr_4-auc_te_4:.4f} | Brier: {brier_4:.4f}")

    # -------------------------------------------------------------
    # 2. Build Non-Parametric HTF States & Indicators
    # -------------------------------------------------------------
    # Non-parametric trend: EMA 20 vs EMA 50 spread (Zero trainable weights, zero overfit)
    df["d1_bull_np"] = df["d1_norm_ema_spread_20_50"] > 0
    df["h4_bull_np"] = df["h4_norm_ema_spread_20_50"] > 0
    df["h1_bull_np"] = df["h1_norm_ema_spread_20_50"] > 0

    df["state_np"] = (
        np.where(df["d1_bull_np"], "BULL", "BEAR") + "_" +
        np.where(df["h4_bull_np"], "BULL", "BEAR") + "_" +
        np.where(df["h1_bull_np"], "BULL", "BEAR")
    )
    df["prev_state_np"] = df["state_np"].shift(1)

    # Legacy Bot HTF Context (from trading/usdcad_bot.py lines 543-556)
    # Price vs EMA50
    df["d1_bull_legacy"] = df["close"] > df["d1_ema50"]
    df["h4_bull_legacy"] = df["close"] > df["h4_ema50"]
    df["h1_bull_legacy"] = df["close"] > df["h1_ema50"]

    # Legacy Harmonic Pullback (D1+ H4- H1+ for BUY | D1- H4+ H1- for SELL)
    df["legacy_harmonic_buy"] = df["d1_bull_legacy"] & (~df["h4_bull_legacy"]) & df["h1_bull_legacy"]
    df["legacy_harmonic_sell"] = (~df["d1_bull_legacy"]) & df["h4_bull_legacy"] & (~df["h1_bull_legacy"])

    # Legacy Classic Trend Pullback (D1+ H4+ H1- for BUY | D1- H4- H1+ for SELL)
    df["legacy_classic_buy"] = df["d1_bull_legacy"] & df["h4_bull_legacy"] & (~df["h1_bull_legacy"])
    df["legacy_classic_sell"] = (~df["d1_bull_legacy"]) & (~df["h4_bull_legacy"]) & df["h1_bull_legacy"]

    df["legacy_sniper_buy"] = df["legacy_harmonic_buy"] | df["legacy_classic_buy"]
    df["legacy_sniper_sell"] = df["legacy_harmonic_sell"] | df["legacy_classic_sell"]

    # Legacy M15 EMA20 Turn Trigger (lines 562-563 of trading/usdcad_bot.py)
    df["prev_close"] = df["close"].shift(1)
    df["prev_ema20"] = df["ema_20"].shift(1)
    df["legacy_turn_buy"] = (df["prev_close"] <= df["prev_ema20"]) & (df["close"] > df["ema_20"])
    df["legacy_turn_sell"] = (df["prev_close"] >= df["prev_ema20"]) & (df["close"] < df["ema_20"])

    # Pre-extract numpy arrays for fast execution
    times = df["time"].values
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr_15"].values
    hours = df["time"].dt.hour.values
    dows = df["time"].dt.dayofweek.values

    # -------------------------------------------------------------
    # 3. Universal Vectorized Simulation Engine
    # -------------------------------------------------------------
    def run_simulation(
        strategy_name,
        signal_generator_fn,
        sl_mult=1.5,
        tp_mult=2.5,
        max_bars=16,
        enable_split=False,
        split_limit_offset_mult=0.5
    ):
        trades = []
        last_exit = -1

        for i in range(100, N - 1):
            if i <= last_exit:
                continue

            hr = hours[i]
            dow = dows[i]

            # Session: Active Core Hours (06:00 to 17:00 UTC)
            if not (6 <= hr <= 17):
                continue

            # Sunday blackout & Friday auto-liquidation window
            if dow == 6: continue
            if dow == 4 and hr >= 15: continue

            # Evaluate trade signal at bar i close
            sig = signal_generator_fn(i)
            if sig is None:
                continue

            side = sig  # "BUY" or "SELL"

            # Entry at bar i+1 open with spread
            e_bar = i + 1
            cur_atr = atrs[i] if atrs[i] > 0.0005 else 0.0010
            sl_dist = sl_mult * cur_atr
            tp_dist = tp_mult * cur_atr

            p_open = opens[e_bar]

            if side == "BUY":
                mkt_entry = p_open + SPREAD_VAL
                mkt_sl = mkt_entry - sl_dist
                mkt_tp = mkt_entry + tp_dist
                if enable_split:
                    lmt_entry = p_open - (split_limit_offset_mult * cur_atr) + SPREAD_VAL
                    lmt_sl = mkt_sl
                    lmt_tp = mkt_tp
            else:
                mkt_entry = p_open
                mkt_sl = mkt_entry + sl_dist + SPREAD_VAL
                mkt_tp = mkt_entry - tp_dist + SPREAD_VAL
                if enable_split:
                    lmt_entry = p_open + (split_limit_offset_mult * cur_atr)
                    lmt_sl = mkt_sl
                    lmt_tp = mkt_tp

            exit_idx = None
            mkt_pnl_r = 0.0
            lmt_filled = False
            lmt_pnl_r = 0.0

            # Step through bars from e_bar forward
            for k in range(e_bar, min(e_bar + max_bars, N)):
                cur_h = highs[k]
                cur_l = lows[k]

                # Friday 15:45 NY liquidation cutoff
                if dows[k] == 4 and hours[k] >= 19:
                    cur_c = closes[k]
                    diff = (cur_c - mkt_entry) if side == "BUY" else (mkt_entry - (cur_c + SPREAD_VAL))
                    mkt_pnl_r = diff / sl_dist
                    if enable_split and lmt_filled:
                        lmt_sl_dist = (lmt_entry - lmt_sl) if side == "BUY" else (lmt_sl - lmt_entry)
                        diff_lmt = (cur_c - lmt_entry) if side == "BUY" else (lmt_entry - (cur_c + SPREAD_VAL))
                        lmt_pnl_r = diff_lmt / (lmt_sl_dist + 1e-9)
                    exit_idx = k
                    break

                # Check Limit Order Fill
                if enable_split and not lmt_filled:
                    if side == "BUY":
                        if cur_l <= (lmt_entry - SPREAD_VAL):
                            lmt_filled = True
                    else:
                        if (cur_h + SPREAD_VAL) >= lmt_entry:
                            lmt_filled = True

                # Check SL / TP
                if side == "BUY":
                    if cur_l <= mkt_sl:
                        mkt_pnl_r = -1.0
                        if enable_split and lmt_filled: lmt_pnl_r = -1.0
                        exit_idx = k
                        break
                    elif cur_h >= mkt_tp:
                        mkt_pnl_r = tp_mult / sl_mult
                        if enable_split and lmt_filled:
                            lmt_sl_dist = lmt_entry - lmt_sl
                            lmt_pnl_r = (mkt_tp - lmt_entry) / (lmt_sl_dist + 1e-9)
                        exit_idx = k
                        break
                else:
                    if (cur_h + SPREAD_VAL) >= mkt_sl:
                        mkt_pnl_r = -1.0
                        if enable_split and lmt_filled: lmt_pnl_r = -1.0
                        exit_idx = k
                        break
                    elif (cur_l + SPREAD_VAL) <= mkt_tp:
                        mkt_pnl_r = tp_mult / sl_mult
                        if enable_split and lmt_filled:
                            lmt_sl_dist = lmt_sl - lmt_entry
                            lmt_pnl_r = (lmt_entry - mkt_tp) / (lmt_sl_dist + 1e-9)
                        exit_idx = k
                        break
            else:
                # Time Expiry
                exit_idx = min(e_bar + max_bars - 1, N - 1)
                cur_c = closes[exit_idx]
                diff = (cur_c - mkt_entry) if side == "BUY" else (mkt_entry - (cur_c + SPREAD_VAL))
                mkt_pnl_r = diff / sl_dist
                if enable_split and lmt_filled:
                    lmt_sl_dist = (lmt_entry - lmt_sl) if side == "BUY" else (lmt_sl - lmt_entry)
                    diff_lmt = (cur_c - lmt_entry) if side == "BUY" else (lmt_entry - (cur_c + SPREAD_VAL))
                    lmt_pnl_r = diff_lmt / (lmt_sl_dist + 1e-9)

            if enable_split:
                total_r = 0.5 * mkt_pnl_r + (0.5 * lmt_pnl_r if lmt_filled else 0.0)
            else:
                total_r = mkt_pnl_r

            entry_dt = times[e_bar]
            is_oos = (pd.to_datetime(entry_dt, utc=True) >= pd.to_datetime("2022-01-01", utc=True))

            trades.append({
                "time": entry_dt,
                "strategy": strategy_name,
                "side": side,
                "net_r": total_r,
                "is_oos": is_oos
            })
            last_exit = exit_idx

        tdf = pd.DataFrame(trades)
        if len(tdf) == 0:
            return None, pd.DataFrame()

        # Metrics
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

        summary = {
            "name": strategy_name,
            "12y_trds": len(tdf), "12y_net": net12, "12y_pf": pf12, "12y_wr": wr12, "12y_dd": max_dd12,
            "oos_trds": len(oos), "oos_net": net_o, "oos_pf": pfo, "oos_wr": wro, "oos_dd": max_dd_o
        }
        return summary, tdf

    # -------------------------------------------------------------
    # 4. Strategy Signal Generators
    # -------------------------------------------------------------
    # Arrays for generators
    leg_harm_buy = df["legacy_harmonic_buy"].values
    leg_harm_sell = df["legacy_harmonic_sell"].values
    leg_turn_buy = df["legacy_turn_buy"].values
    leg_turn_sell = df["legacy_turn_sell"].values

    leg_snip_buy = df["legacy_sniper_buy"].values
    leg_snip_sell = df["legacy_sniper_sell"].values

    st_np = df["state_np"].values
    p_st_np = df["prev_state_np"].values
    p_m15_3 = df["p_m15_3feat"].values
    p_m15_4 = df["p_m15_4feat"].values

    # System 1 & 2: Legacy Harmonic Only (D1+ H4- H1+ / D1- H4+ H1- with M15 EMA20 turn)
    def sig_legacy_harmonic_only(i):
        if leg_harm_buy[i] and leg_turn_buy[i]:
            return "BUY"
        if leg_harm_sell[i] and leg_turn_sell[i]:
            return "SELL"
        return None

    # System 3: Legacy Full Sniper (Harmonic + Classic Trend Pullback with M15 EMA20 turn)
    def sig_legacy_sniper(i):
        if leg_snip_buy[i] and leg_turn_buy[i]:
            return "BUY"
        if leg_snip_sell[i] and leg_turn_sell[i]:
            return "SELL"
        return None

    # System 4: Non-Parametric HTF Transition (Asymmetric Elite 3 Setups, Un-gated)
    def sig_np_transitions_ungated(i):
        c_st = st_np[i]
        p_st = p_st_np[i]
        if p_st == "BULL_BULL_BEAR" and c_st == "BULL_BULL_BULL":
            return "BUY"
        elif p_st == "BEAR_BEAR_BULL" and c_st == "BEAR_BEAR_BEAR":
            return "SELL"
        elif p_st == "BEAR_BEAR_BEAR" and c_st == "BEAR_BEAR_BULL":
            return "SELL"
        return None

    # System 5: Non-Parametric HTF Transition + 4-Feature Minimalist Model (Gate 0.51)
    def sig_np_4feat_gated(i):
        sig = sig_np_transitions_ungated(i)
        if sig is None: return None
        p = p_m15_4[i]
        if sig == "BUY" and p < 0.51: return None
        if sig == "SELL" and p > (1.0 - 0.51): return None
        return sig

    # System 6: Non-Parametric HTF Transition + 3-Feature Ultra-Minimalist Model (Gate 0.51)
    def sig_np_3feat_gated_51(i):
        sig = sig_np_transitions_ungated(i)
        if sig is None: return None
        p = p_m15_3[i]
        if sig == "BUY" and p < 0.51: return None
        if sig == "SELL" and p > (1.0 - 0.51): return None
        return sig

    # System 7: Non-Parametric HTF Transition + 3-Feature Ultra-Minimalist Model (Gate 0.50 Directional)
    def sig_np_3feat_gated_50(i):
        sig = sig_np_transitions_ungated(i)
        if sig is None: return None
        p = p_m15_3[i]
        if sig == "BUY" and p < 0.50: return None
        if sig == "SELL" and p > (1.0 - 0.50): return None
        return sig

    # -------------------------------------------------------------
    # 5. Execute All Simulations
    # -------------------------------------------------------------
    print("\n" + "=" * 115)
    print("RUNNING BENCHMARK SIMULATIONS (2014-2026)")
    print("=" * 115)

    experiments = [
        ("1. Legacy Harmonic Bot (Split Entry, 4.0x TP / 2.0x SL, 32b Hold)", sig_legacy_harmonic_only, 2.0, 4.0, 32, True),
        ("2. Legacy Harmonic Bot (Market Only, 4.0x TP / 2.0x SL, 32b Hold)", sig_legacy_harmonic_only, 2.0, 4.0, 32, False),
        ("3. Legacy Full Sniper Bot (Harmonic+Classic, 4.0x TP, 32b Hold)", sig_legacy_sniper, 2.0, 4.0, 32, True),
        ("4. Legacy Harmonic (Calibrated 2.5x TP / 1.5x SL, 16b Hold)", sig_legacy_harmonic_only, 1.5, 2.5, 16, False),
        ("5. Modern Non-Parametric HTF (Zero ML Gating Baseline)", sig_np_transitions_ungated, 1.5, 2.5, 16, False),
        ("6. Modern Non-Parametric + 4-Feat Model (P >= 0.51)", sig_np_4feat_gated, 1.5, 2.5, 16, False),
        ("7. Modern Non-Parametric + 3-Feat Ultra Model (P >= 0.51)", sig_np_3feat_gated_51, 1.5, 2.5, 16, False),
        ("8. Modern Non-Parametric + 3-Feat Ultra Model (P >= 0.50)", sig_np_3feat_gated_50, 1.5, 2.5, 16, False),
    ]

    all_summaries = []
    trade_logs = {}

    print(f"{'Strategy Architecture':<54} | {'12Y Trds':<8} | {'12Y Net R':<10} | {'12Y PF':<6} | {'12Y WR':<6} | {'12Y DD':<7} | {'OOS Trds':<8} | {'OOS Net R':<10} | {'OOS PF':<6} | {'OOS WR'}")
    print("-" * 135)

    for name, s_fn, sl_m, tp_m, mb, sp in experiments:
        summ, tdf = run_simulation(name, s_fn, sl_mult=sl_m, tp_mult=tp_m, max_bars=mb, enable_split=sp)
        all_summaries.append(summ)
        trade_logs[name] = tdf
        print(f"{name:<54} | {summ['12y_trds']:<8d} | {summ['12y_net']:<+10.1f} | {summ['12y_pf']:<6.2f} | {summ['12y_wr']:<5.1f}% | {summ['12y_dd']:<7.1f} | {summ['oos_trds']:<8d} | {summ['oos_net']:<+10.1f} | {summ['oos_pf']:<6.2f} | {summ['oos_wr']:.1f}%")

    # -------------------------------------------------------------
    # 6. Generate Comparative Charts
    # -------------------------------------------------------------
    print("\nGenerating visual comparison charts...")
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), dpi=150)
    fig.patch.set_facecolor('#0B0E14')

    for ax_row in axes:
        for ax in ax_row:
            ax.set_facecolor('#111622')
            ax.tick_params(colors='#A0AEC0', labelsize=10)
            for spine in ax.spines.values():
                spine.set_color('#2D3748')

    # Panel 1: Cumulative Equity Curves (12-Year: 2014-2026)
    ax1 = axes[0, 0]
    palette = {
        "1. Legacy Harmonic Bot (Split Entry, 4.0x TP / 2.0x SL, 32b Hold)": ("#FF5252", "--", 1.2),
        "3. Legacy Full Sniper Bot (Harmonic+Classic, 4.0x TP, 32b Hold)": ("#FF7043", ":", 1.2),
        "5. Modern Non-Parametric HTF (Zero ML Gating Baseline)": ("#4FC3F7", "-.", 1.5),
        "6. Modern Non-Parametric + 4-Feat Model (P >= 0.51)": ("#00E676", "-", 2.0),
        "7. Modern Non-Parametric + 3-Feat Ultra Model (P >= 0.51)": ("#00E5FF", "-", 2.0),
        "8. Modern Non-Parametric + 3-Feat Ultra Model (P >= 0.50)": ("#FFD700", "-", 2.0),
    }

    for name, (col, ls, lw) in palette.items():
        tdf = trade_logs[name]
        if len(tdf) > 0:
            tdf_sorted = tdf.sort_values("time").copy()
            ax1.plot(tdf_sorted["time"], tdf_sorted["net_r"].cumsum(), label=name[:35], color=col, linestyle=ls, linewidth=lw)

    ax1.set_title("12-Year Cumulative Net Profit (2014-2026)", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax1.set_ylabel("Cumulative Alpha (R)", color='#A0AEC0', fontsize=10)
    ax1.grid(color='#2D3748', linestyle='--', alpha=0.5)
    ax1.legend(facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0', fontsize=8)

    # Panel 2: Blind Out-of-Sample Cumulative Equity (2022-2026)
    ax2 = axes[0, 1]
    for name, (col, ls, lw) in palette.items():
        tdf = trade_logs[name]
        oos = tdf[tdf["is_oos"]].sort_values("time").copy()
        if len(oos) > 0:
            ax2.plot(oos["time"], oos["net_r"].cumsum(), label=name[:35], color=col, linestyle=ls, linewidth=lw)

    ax2.set_title("Blind Out-Of-Sample Net Profit (2022-2026)", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax2.set_ylabel("OOS Alpha (R)", color='#A0AEC0', fontsize=10)
    ax2.grid(color='#2D3748', linestyle='--', alpha=0.5)
    ax2.legend(facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0', fontsize=8)

    # Panel 3: OOS Profit Factor & Net R Comparison
    ax3 = axes[1, 0]
    comp_names = [
        "Legacy Harm (Split)", "Legacy Harm (Mkt)", "Legacy Sniper",
        "Mod NP (No Gate)", "Mod NP + 4-Feat", "Mod NP + 3-Feat (0.51)", "Mod NP + 3-Feat (0.50)"
    ]
    indices_to_plot = [0, 1, 2, 4, 5, 6, 7]
    oos_nets = [all_summaries[idx]["oos_net"] for idx in indices_to_plot]
    bar_colors = ['#FF5252', '#FF7043', '#E91E63', '#4FC3F7', '#00E676', '#00E5FF', '#FFD700']
    bars = ax3.bar(comp_names, oos_nets, color=bar_colors, alpha=0.85, edgecolor='#2D3748')
    ax3.set_title("Blind Out-Of-Sample Net Profit (R)", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax3.set_ylabel("Net Alpha (R)", color='#A0AEC0', fontsize=10)
    ax3.tick_params(axis='x', rotation=30)
    ax3.grid(color='#2D3748', linestyle='--', alpha=0.5)
    for b in bars:
        h = b.get_height()
        ax3.text(b.get_x() + b.get_width()/2., h + (0.5 if h>=0 else -1.5), f"{h:+.1f}R", ha='center', color='#FFFFFF', fontsize=9, fontweight='bold')

    # Panel 4: 12-Year Max Drawdown
    ax4 = axes[1, 1]
    dds = [all_summaries[idx]["12y_dd"] for idx in indices_to_plot]
    bars_dd = ax4.bar(comp_names, dds, color=bar_colors, alpha=0.85, edgecolor='#2D3748')
    ax4.set_title("12-Year Maximum Drawdown (R) [Lower is Safer]", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax4.set_ylabel("Max Drawdown (R)", color='#A0AEC0', fontsize=10)
    ax4.tick_params(axis='x', rotation=30)
    ax4.grid(color='#2D3748', linestyle='--', alpha=0.5)
    for b in bars_dd:
        h = b.get_height()
        ax4.text(b.get_x() + b.get_width()/2., h + 0.5, f"{h:.1f}R", ha='center', color='#FFFFFF', fontsize=9, fontweight='bold')

    plt.tight_layout()
    chart_path = PROJECT_ROOT / "research" / "usdcad_3feat_vs_legacy_harmonic_benchmark.png"
    plt.savefig(chart_path, dpi=150)
    plt.close()
    print(f"\nSaved benchmark chart: {chart_path}")

    # Copy to brain artifact directory
    brain_chart = Path(r"C:\Users\amitr\.gemini\antigravity\brain\5b4b00c0-014c-4ad8-bb8b-8c932deddc0a\usdcad_3feat_vs_legacy_harmonic_benchmark.png")
    import shutil
    shutil.copy(chart_path, brain_chart)
    print(f"Copied chart to brain artifact: {brain_chart}")

if __name__ == "__main__":
    run_benchmark()
