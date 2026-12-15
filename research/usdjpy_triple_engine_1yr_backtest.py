"""
RESEARCH AUDIT: Real 1-Year Backtest of USD/JPY Triple-Engine Portfolio
======================================================================
Evaluates the exact production settings across the 1-year holdout
(October 1, 2025 to October 1, 2026 / 24,821 M15 bars):
  1. System 1: M1 + M3 Momentum System (1.0% Risk)
  2. System 2: SM1 + SM3 Swing Alpha System (1.0% Risk)
  3. System 3: M15 Sniper Pullback System (Option 4 Split Entry, 2.0% Risk)
  4. Consolidated Triple-Engine Portfolio Performance
======================================================================
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import joblib
import pickle
import numpy as np
import pandas as pd
import lightgbm as lgb
import warnings
warnings.filterwarnings("ignore")

from research.usdjpy_mtf_trend_model import build_mtf_features

def run_triple_engine_1yr_backtest():
    print("=" * 115)
    print("🏆 USD/JPY TRIPLE-ENGINE REAL 1-YEAR BACKTEST AUDIT")
    print("   Holdout Period: October 1, 2025 – October 1, 2026 (24,821 M15 Bars)")
    print("=" * 115)

    # 1. Build Multi-Timeframe and Base Indicators
    print("\n[Phase 1] Building multi-timeframe feature matrix...")
    df = build_mtf_features()

    holdout_mask = (df["time"] >= "2025-10-01") & (df["time"] <= "2026-10-01")
    test_df = df[holdout_mask].copy().reset_index(drop=True)
    N = len(test_df)
    print(f"Holdout dataset ready: {N:,} M15 bars from {test_df['time'].iloc[0]} to {test_df['time'].iloc[-1]}")

    # 2. Load Production Models
    print("\n[Phase 2] Loading Live Production Models...")
    models_dir = PROJECT_ROOT / "models" / "live"
    m1_dict = joblib.load(models_dir / "USDJPY_M1.joblib")
    m3_dict = joblib.load(models_dir / "USDJPY_M3.joblib")
    sm1_long = joblib.load(models_dir / "USDJPY_SM1_LONG.pkl")
    sm1_short = joblib.load(models_dir / "USDJPY_SM1_SHORT.pkl")
    sm3_model = joblib.load(models_dir / "USDJPY_SM3.pkl")
    mtf_bundle = joblib.load(models_dir / "USDJPY_MTF_models.joblib")

    # Features
    m1_cols = m1_dict["feature_cols"]
    m3_cols = m3_dict["feature_cols"]
    sm1_cols = [
        "candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_loc", "atr_ratio",
        "sweep_high_reject", "sweep_low_reject",
        "tokyo_fix_reversal_short", "gotobi_pre_fix_long", "zone_short_setup",
        "dist_ema50_atr", "dist_ema200_atr", "round_number_dist", "dist_to_zone", "zone_regime",
        "pre_tokyo_fix_ret", "mins_to_tokyo_fix", "gotobi_day"
    ]
    sm3_cols = [
        "us_10y", "yield_curve_2_10", "us10y_diff_1d", "yield_curve_diff_1d",
        "vix", "vix_diff_1d", "sofr_12m", "us_surprise",
        "atr_ratio", "zone_regime", "mins_since_spike", "jpy_broad_ret_4b"
    ]

    # Pre-compute probabilities
    print("\n[Phase 3] Computing In-Sample / Out-of-Sample Predictions across All Models...")
    test_df["p_m1"] = m1_dict["model"].predict_proba(test_df[m1_cols].values)[:, 1]

    # M3 Long & Short
    test_df_m3_l = test_df.copy(); test_df_m3_l["trade_direction"] = 1
    test_df["p_m3_long"] = m3_dict["model"].predict_proba(test_df_m3_l[m3_cols].values)[:, 1]
    test_df_m3_s = test_df.copy(); test_df_m3_s["trade_direction"] = -1
    test_df["p_m3_short"] = m3_dict["model"].predict_proba(test_df_m3_s[m3_cols].values)[:, 1]

    # SM1 Long, Short & SM3
    test_df["p_sm1_l"] = sm1_long.predict_proba(test_df[sm1_cols].values)[:, 1]
    test_df["p_sm1_s"] = sm1_short.predict_proba(test_df[sm1_cols].values)[:, 1]
    test_df["p_sm3"] = sm3_model.predict_proba(test_df[sm3_cols].values)[:, 1]

    # MTF Classifiers
    b = mtf_bundle
    test_df["p_d1"] = b["clf_d1"].predict_proba(test_df[b["d1_features"]].values)[:, 1]
    test_df["p_h4"] = b["clf_h4"].predict_proba(test_df[b["h4_features"]].values)[:, 1]
    test_df["p_h1"] = b["clf_h1"].predict_proba(test_df[b["h1_features"]].values)[:, 1]
    test_df["p_m15"] = b["clf_m15"].predict_proba(test_df[b["m15_features"]].values)[:, 1]

    test_df["d1_dir"] = np.where(test_df["p_d1"] >= 0.50, "BULL", "BEAR")
    test_df["h4_dir"] = np.where(test_df["p_h4"] >= 0.50, "BULL", "BEAR")
    test_df["h1_dir"] = np.where(test_df["p_h1"] >= 0.50, "BULL", "BEAR")
    test_df["m15_dir"] = np.where(test_df["p_m15"] >= 0.50, "BULL", "BEAR")
    test_df["state_4way"] = test_df["d1_dir"] + "_" + test_df["h4_dir"] + "_" + test_df["h1_dir"] + "_" + test_df["m15_dir"]
    test_df["prev_state"] = test_df["state_4way"].shift(1)

    # Time & Shields
    test_df["hour"] = test_df["time"].dt.hour
    test_df["minute"] = test_df["time"].dt.minute
    test_df["weekday"] = test_df["time"].dt.weekday
    test_df["is_london_fix"] = (test_df["hour"] == 14) | (test_df["hour"] == 15) | ((test_df["hour"] == 16) & (test_df["minute"] < 45))
    test_df["is_tokyo_postfix"] = (test_df["hour"] == 1) | ((test_df["hour"] == 2) & (test_df["minute"] <= 30))
    test_df["is_friday_derisk"] = (test_df["weekday"] == 4) & (test_df["hour"] >= 12)

    # Arrays for superfast iteration
    times = test_df["time"].values
    opens = test_df["open"].values
    highs = test_df["high"].values
    lows = test_df["low"].values
    closes = test_df["close"].values
    atrs = test_df["atr"].values if "atr" in test_df else (test_df["atr_ratio"].values * 0.15)
    dist_ema200 = test_df["dist_ema200_atr"].values

    p_m1 = test_df["p_m1"].values
    p_m3_l = test_df["p_m3_long"].values
    p_m3_s = test_df["p_m3_short"].values

    p_sm1_l = test_df["p_sm1_l"].values
    p_sm1_s = test_df["p_sm1_s"].values
    p_sm3 = test_df["p_sm3"].values
    zone_regimes = test_df["zone_regime"].values

    prev_states = test_df["prev_state"].values
    states = test_df["state_4way"].values

    is_london_fix = test_df["is_london_fix"].values
    is_tokyo_postfix = test_df["is_tokyo_postfix"].values
    is_friday_derisk = test_df["is_friday_derisk"].values

    # =========================================================================
    # SIMULATION 1: M1 + M3 MOMENTUM ENGINE
    # =========================================================================
    print("\n[Phase 4] Simulating System 1: M1 + M3 Momentum Engine...")
    trades_m1m3 = []
    last_exit_m1m3 = -1
    sl_mult_m1 = 2.0
    tp_mult_m1 = 2.8
    max_hold_m1 = 16

    for i in range(N - 1):
        if i <= last_exit_m1m3:
            continue
        if is_london_fix[i] or is_friday_derisk[i]:
            continue

        sig = None
        if p_m1[i] >= 0.58 and p_m3_l[i] >= 0.50:
            if not is_tokyo_postfix[i]:
                sig = "BUY"
        elif p_m1[i] <= 0.42 and p_m3_s[i] >= 0.50:
            sig = "SELL"

        if sig is None:
            continue

        entry_idx = i + 1
        entry_p = opens[entry_idx]
        atr_val = atrs[i] if atrs[i] > 0 else 0.15
        sl_dist = (sl_mult_m1 * atr_val) + 0.015  # 2.0x ATR + 1.5p
        tp_dist = tp_mult_m1 * atr_val

        sl_p = entry_p - sl_dist if sig == "BUY" else entry_p + sl_dist
        tp_p = entry_p + tp_dist if sig == "BUY" else entry_p - tp_dist

        exit_p = None
        exit_reason = None
        exit_idx = None

        for k in range(entry_idx, min(entry_idx + max_hold_m1, N)):
            h = highs[k]; l = lows[k]; c = closes[k]
            # Check Stop Loss / Take Profit
            if sig == "BUY":
                if l <= sl_p:
                    exit_p = sl_p; exit_reason = "SL"; exit_idx = k; break
                elif h >= tp_p:
                    exit_p = tp_p; exit_reason = "TP"; exit_idx = k; break
                # Alpha Exit check (>= +0.8R and M1 < 0.50)
                float_r = (c - entry_p) / sl_dist
                if float_r >= 0.8 and p_m1[k] < 0.50:
                    exit_p = c; exit_reason = "ALPHA_EXIT"; exit_idx = k; break
            else:
                if h >= sl_p:
                    exit_p = sl_p; exit_reason = "SL"; exit_idx = k; break
                elif l <= tp_p:
                    exit_p = tp_p; exit_reason = "TP"; exit_idx = k; break
                float_r = (entry_p - c) / sl_dist
                if float_r >= 0.8 and p_m1[k] > 0.50:
                    exit_p = c; exit_reason = "ALPHA_EXIT"; exit_idx = k; break

        if exit_p is None:
            exit_idx = min(entry_idx + max_hold_m1 - 1, N - 1)
            exit_p = closes[exit_idx]; exit_reason = "EXPIRY"

        pnl_pips = (exit_p - entry_p) * 100.0 if sig == "BUY" else (entry_p - exit_p) * 100.0
        pnl_r = pnl_pips / (sl_dist * 100.0)

        trades_m1m3.append({
            "system": "M1_M3",
            "time": pd.to_datetime(times[entry_idx]),
            "exit_time": pd.to_datetime(times[exit_idx]),
            "side": sig,
            "entry": entry_p,
            "exit": exit_p,
            "sl_dist": sl_dist,
            "pnl_pips": pnl_pips,
            "pnl_r": pnl_r,
            "reason": exit_reason,
            "bars_held": exit_idx - entry_idx + 1
        })
        last_exit_m1m3 = exit_idx

    tdf_m1m3 = pd.DataFrame(trades_m1m3)

    # =========================================================================
    # SIMULATION 2: SM1 + SM3 SWING ALPHA ENGINE
    # =========================================================================
    print("[Phase 5] Simulating System 2: SM1 + SM3 Swing Alpha Engine...")
    trades_sm = []
    last_exit_sm = -1
    sl_mult_sm = 1.5
    tp_mult_sm = 2.0
    max_hold_sm = 36

    for i in range(N - 1):
        if i <= last_exit_sm:
            continue
        if is_london_fix[i] or is_friday_derisk[i]:
            continue
        if abs(dist_ema200[i]) > 13.0:
            continue

        sig = None
        if p_sm3[i] >= 0.55 and zone_regimes[i] == 0:
            if p_sm1_l[i] >= 0.70:
                sig = "BUY"
            elif p_sm1_s[i] >= 0.70:
                sig = "SELL"

        if sig is None:
            continue

        entry_idx = i + 1
        entry_p = opens[entry_idx]
        atr_val = atrs[i] if atrs[i] > 0 else 0.15
        sl_dist = (sl_mult_sm * atr_val) + 0.045  # 1.5x ATR + 4.5p
        tp_dist = tp_mult_sm * atr_val

        sl_p = entry_p - sl_dist if sig == "BUY" else entry_p + sl_dist
        tp_p = entry_p + tp_dist if sig == "BUY" else entry_p - tp_dist

        exit_p = None
        exit_reason = None
        exit_idx = None

        for k in range(entry_idx, min(entry_idx + max_hold_sm, N)):
            h = highs[k]; l = lows[k]
            if sig == "BUY":
                if l <= sl_p:
                    exit_p = sl_p; exit_reason = "SL"; exit_idx = k; break
                elif h >= tp_p:
                    exit_p = tp_p; exit_reason = "TP"; exit_idx = k; break
            else:
                if h >= sl_p:
                    exit_p = sl_p; exit_reason = "SL"; exit_idx = k; break
                elif l <= tp_p:
                    exit_p = tp_p; exit_reason = "TP"; exit_idx = k; break

        if exit_p is None:
            exit_idx = min(entry_idx + max_hold_sm - 1, N - 1)
            exit_p = closes[exit_idx]; exit_reason = "EXPIRY"

        pnl_pips = (exit_p - entry_p) * 100.0 if sig == "BUY" else (entry_p - exit_p) * 100.0
        pnl_r = pnl_pips / (sl_dist * 100.0)

        trades_sm.append({
            "system": "SM1_SM3",
            "time": pd.to_datetime(times[entry_idx]),
            "exit_time": pd.to_datetime(times[exit_idx]),
            "side": sig,
            "entry": entry_p,
            "exit": exit_p,
            "sl_dist": sl_dist,
            "pnl_pips": pnl_pips,
            "pnl_r": pnl_r,
            "reason": exit_reason,
            "bars_held": exit_idx - entry_idx + 1
        })
        last_exit_sm = exit_idx

    tdf_sm = pd.DataFrame(trades_sm)

    # =========================================================================
    # SIMULATION 3: M15 SNIPER PULLBACK ENGINE (OPTION 4 SPLIT ENTRY)
    # =========================================================================
    print("[Phase 6] Simulating System 3: M15 Sniper Pullback Engine (Option 4 Split Entry)...")
    trades_sniper = []
    last_exit_sniper = -1
    max_wait_bars = 16
    offset_pips = 5.0
    max_hold_sniper = 96

    for i in range(N - 1):
        if i <= last_exit_sniper:
            continue
        if is_london_fix[i] or is_friday_derisk[i]:
            continue
        if abs(dist_ema200[i]) > 13.0:
            continue

        c1 = (prev_states[i] == "BULL_BULL_BULL_BEAR" and states[i] == "BULL_BULL_BULL_BULL")
        c2 = (prev_states[i] == "BULL_BULL_BEAR_BEAR" and states[i] == "BULL_BULL_BEAR_BULL")

        if not (c1 or c2):
            continue

        # Overlays
        if p_m1[i] < 0.55 or p_sm1_l[i] < 0.50:
            continue

        p0 = closes[i]
        c_name = "Combo 1" if c1 else "Combo 2"

        # Tranche 1: Market Order (1% risk)
        mkt_entry = opens[i + 1]
        mkt_sl = p0 - 0.350
        mkt_tp = p0 + 1.200

        mkt_exit_p = None
        mkt_reason = None
        mkt_exit_idx = None
        for k in range(i + 1, min(i + 1 + max_hold_sniper, N)):
            h = highs[k]; l = lows[k]
            if l <= mkt_sl:
                mkt_exit_p = mkt_sl; mkt_reason = "SL"; mkt_exit_idx = k; break
            elif h >= mkt_tp:
                mkt_exit_p = mkt_tp; mkt_reason = "TP"; mkt_exit_idx = k; break
            # Rolling 5m Alpha exit (after 10m grace = 1 bar)
            if (k - (i + 1)) >= 1 and p_m1[k] < 0.50:
                mkt_exit_p = closes[k]; mkt_reason = "ALPHA_EXIT"; mkt_exit_idx = k; break

        if mkt_exit_p is None:
            mkt_exit_idx = min(i + max_hold_sniper, N - 1)
            mkt_exit_p = closes[mkt_exit_idx]; mkt_reason = "EXPIRY"

        mkt_pnl_pips = (mkt_exit_p - mkt_entry) * 100.0

        # Tranche 2: Limit Order (-5p)
        lmt_price = p0 - 0.050
        lmt_fill_idx = None
        for j in range(i + 1, min(i + 1 + max_wait_bars, N)):
            if lows[j] <= lmt_price:
                lmt_fill_idx = j
                break
            if highs[j] >= p0 + 0.400:
                break

        lmt_filled = (lmt_fill_idx is not None)
        lmt_pnl_pips = 0.0
        lmt_exit_idx = mkt_exit_idx

        if lmt_filled:
            lmt_entry = lmt_price
            lmt_sl = mkt_sl # Unified SL (30p risk)
            lmt_tp = mkt_tp # Unified TP (125p gain)
            lmt_exit_p = None
            for k in range(lmt_fill_idx, min(lmt_fill_idx + max_hold_sniper, N)):
                h = highs[k]; l = lows[k]
                if l <= lmt_sl:
                    lmt_exit_p = lmt_sl; lmt_exit_idx = k; break
                elif h >= lmt_tp:
                    lmt_exit_p = lmt_tp; lmt_exit_idx = k; break
                if (k - lmt_fill_idx) >= 1 and p_m1[k] < 0.50:
                    lmt_exit_p = closes[k]; lmt_exit_idx = k; break

            if lmt_exit_p is None:
                lmt_exit_idx = min(lmt_fill_idx + max_hold_sniper - 1, N - 1)
                lmt_exit_p = closes[lmt_exit_idx]
            lmt_pnl_pips = (lmt_exit_p - lmt_entry) * 100.0

        # Combined Split Outcome
        if lmt_filled:
            total_trade_pips = (mkt_pnl_pips + lmt_pnl_pips) / 2.0
            r_total = ((mkt_pnl_pips / 35.0) + (lmt_pnl_pips / 30.0)) / 2.0
            status_desc = "Both Filled (2% active)"
            setup_end = max(mkt_exit_idx, lmt_exit_idx)
        else:
            total_trade_pips = mkt_pnl_pips
            r_total = mkt_pnl_pips / 35.0
            status_desc = "Market Only (1% active - Limit Missed)"
            setup_end = mkt_exit_idx

        trades_sniper.append({
            "system": "M15_SNIPER",
            "time": pd.to_datetime(times[i + 1]),
            "exit_time": pd.to_datetime(times[setup_end]),
            "side": "BUY",
            "entry": mkt_entry,
            "exit": mkt_exit_p,
            "pnl_pips": total_trade_pips,
            "pnl_r": r_total,
            "lmt_filled": lmt_filled,
            "status_desc": status_desc,
            "bars_held": setup_end - (i + 1) + 1
        })
        last_exit_sniper = setup_end

    tdf_sniper = pd.DataFrame(trades_sniper)

    # =========================================================================
    # PERFORMANCE METRICS CALCULATION
    # =========================================================================
    def calculate_stats(df_tr, name, risk_pct=1.0, initial_bal=100000.0):
        if len(df_tr) == 0:
            return None
        n = len(df_tr)
        wins = df_tr[df_tr["pnl_pips"] > 0]
        losses = df_tr[df_tr["pnl_pips"] < 0]
        wr = len(wins) / n * 100.0
        tot_pips = df_tr["pnl_pips"].sum()
        tot_r = df_tr["pnl_r"].sum()

        # Compounded equity curve based on allocated risk %
        eq = initial_bal
        eq_curve = [eq]
        for _, row in df_tr.iterrows():
            r_ret = row["pnl_r"]
            dollar_change = eq * (risk_pct / 100.0) * r_ret
            eq += dollar_change
            eq_curve.append(eq)

        eq_arr = np.array(eq_curve)
        peak = np.maximum.accumulate(eq_arr)
        dd = (eq_arr - peak) / peak * 100.0
        max_dd_pct = dd.min()

        gp = df_tr[df_tr["pnl_r"] > 0]["pnl_r"].sum()
        gl = abs(df_tr[df_tr["pnl_r"] < 0]["pnl_r"].sum())
        pf = gp / gl if gl > 0 else np.nan

        tot_return_pct = (eq - initial_bal) / initial_bal * 100.0

        return {
            "name": name,
            "trades": n,
            "wins": len(wins),
            "losses": len(losses),
            "win_rate": wr,
            "tot_pips": tot_pips,
            "tot_r": tot_r,
            "profit_factor": pf,
            "final_equity": eq,
            "total_return_pct": tot_return_pct,
            "max_dd_pct": max_dd_pct
        }

    stats_m1m3 = calculate_stats(tdf_m1m3, "System 1: M1 + M3 Momentum (1% Risk)", risk_pct=1.0)
    stats_sm = calculate_stats(tdf_sm, "System 2: SM1 + SM3 Swing Alpha (1% Risk)", risk_pct=1.0)
    stats_sniper = calculate_stats(tdf_sniper, "System 3: M15 Sniper Pullback (2% Risk)", risk_pct=2.0)

    # 4. CONSOLIDATED PORTFOLIO SIMULATION
    all_trades = pd.concat([tdf_m1m3, tdf_sm, tdf_sniper]).sort_values("time").reset_index(drop=True)
    
    port_eq = 100000.0
    port_eq_curve = [port_eq]
    port_pnl_dollars = []

    for _, row in all_trades.iterrows():
        sys_type = row["system"]
        r_pct = 2.0 if sys_type == "M15_SNIPER" else 1.0
        dollar_ret = port_eq * (r_pct / 100.0) * row["pnl_r"]
        port_eq += dollar_ret
        port_eq_curve.append(port_eq)
        port_pnl_dollars.append(dollar_ret)

    all_trades["dollar_ret"] = port_pnl_dollars
    port_eq_arr = np.array(port_eq_curve)
    port_peak = np.maximum.accumulate(port_eq_arr)
    port_dd = (port_eq_arr - port_peak) / port_peak * 100.0
    port_max_dd = port_dd.min()

    wins_port = all_trades[all_trades["dollar_ret"] > 0]
    losses_port = all_trades[all_trades["dollar_ret"] < 0]
    port_wr = len(wins_port) / len(all_trades) * 100.0
    port_gp = wins_port["dollar_ret"].sum()
    port_gl = abs(losses_port["dollar_ret"].sum())
    port_pf = port_gp / port_gl if port_gl > 0 else np.nan
    port_return_pct = (port_eq - 100000.0) / 100000.0 * 100.0

    print("\n" + "=" * 115)
    print("📊 1-YEAR HOLDOUT HEAD-TO-HEAD BREAKDOWN (OCT 1, 2025 - OCT 1, 2026)")
    print("=" * 115)
    print(f"{'System / Portfolio':<42} | {'Trades':<6} | {'Win Rate':<8} | {'Net Pips':<11} | {'Net Return':<13} | {'Max DD':<8} | {'Profit Factor'}")
    print("-" * 115)

    for st in [stats_m1m3, stats_sm, stats_sniper]:
        print(f"{st['name']:<42} | {st['trades']:<6d} | {st['win_rate']:>6.1f}% | {st['tot_pips']:>+9.1f}p | {st['total_return_pct']:>+11.1f}% | {st['max_dd_pct']:>6.1f}% | {st['profit_factor']:>12.2f}")

    print("-" * 115)
    print(f"{'🔥 CONSOLIDATED TRIPLE-ENGINE PORTFOLIO':<42} | {len(all_trades):<6d} | {port_wr:>6.1f}% | {all_trades['pnl_pips'].sum():>+9.1f}p | {port_return_pct:>+11.1f}% | {port_max_dd:>6.1f}% | {port_pf:>12.2f}")
    print("=" * 115)

    # Monthly Breakdown of the Combined Portfolio
    all_trades["month"] = all_trades["time"].dt.to_period("M").astype(str)
    print("\n" + "=" * 115)
    print("📅 CONSOLIDATED MONTH-BY-MONTH PORTFOLIO PERFORMANCE (OCT 2025 - OCT 2026)")
    print("=" * 115)
    print(f"{'Month':<10} | {'Trades':<7} | {'Wins':<6} | {'Losses':<7} | {'Win%':<7} | {'Net Return ($)':<16} | {'Profit Factor':<14} | {'Monthly Visual'}")
    print("-" * 100)

    for m_str, grp in all_trades.groupby("month"):
        m_wins = grp[grp["dollar_ret"] > 0]
        m_losses = grp[grp["dollar_ret"] < 0]
        m_pnl = grp["dollar_ret"].sum()
        m_wr = len(m_wins) / len(grp) * 100.0
        m_gp = m_wins["dollar_ret"].sum()
        m_gl = abs(m_losses["dollar_ret"].sum())
        m_pf = m_gp / m_gl if m_gl > 0 else np.nan
        visual = "🟩" * int(max(0, m_pnl // 2000)) if m_pnl > 0 else "🟥" * int(abs(m_pnl) // 2000)
        print(f"{m_str:<10} | {len(grp):<7d} | {len(m_wins):<6d} | {len(m_losses):<7d} | {m_wr:>5.1f}% | ${m_pnl:>+14,.2f} | {m_pf:>13.2f} | {visual}")

if __name__ == "__main__":
    run_triple_engine_1yr_backtest()
