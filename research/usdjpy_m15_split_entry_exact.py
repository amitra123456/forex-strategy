"""
RESEARCH: Precise Split Entry Simulation (1% Market + 1% Limit -5p)
Matching the exact 1-Year Holdout (Oct 1, 2025 - Oct 1, 2026) and 4-Year Backtest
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

def run_exact_split_audit():
    print("=" * 115)
    print("⚖️  EXACT SPLIT ENTRY SIMULATION (1% MARKET + 1% LIMIT -5 PIPS)")
    print("   USD/JPY M15 Pullback Strategy | Combo H Stack")
    print("=" * 115)

    df = build_mtf_features()

    macro_features = [
        "us_10y", "us_2y", "us10y_diff_1d", "us2y_diff_1d", "yield_curve_2_10", "yield_curve_diff_1d",
        "vix", "vix_diff_1d", "dxy", "dxy_diff_1d", "sofr_12m", "us_surprise",
        "jpy_broad_ret_4b", "dxy_ex_jpy_ret_4b", "usd_vs_jpy_driver",
        "mins_to_tokyo_fix", "gotobi_day", "dist_to_zone", "zone_regime"
    ]
    d1_features = macro_features + [
        "dist_d1_ema50_atr", "dist_d1_ema200_atr", "d1_ema_spread_20_50", "d1_ema_spread_50_200",
        "d1_rsi14", "d1_macd_hist", "d1_ret_5d", "d1_ret_20d",
        "dist_h4_ema50_atr", "h4_macd_hist"
    ]
    h4_features = macro_features + [
        "dist_h4_ema50_atr", "dist_h4_ema200_atr", "h4_ema_spread_20_50",
        "h4_rsi14", "h4_macd_hist", "h4_ret_6b",
        "dist_d1_ema50_atr", "d1_rsi14",
        "dist_h1_ema50_atr", "h1_macd_hist"
    ]
    h1_features = macro_features + [
        "dist_h1_ema50_atr", "dist_h1_ema200_atr", "h1_ema_spread_20_50",
        "h1_rsi14", "h1_macd_hist", "h1_ret_4b",
        "dist_h4_ema50_atr", "h4_rsi14",
        "dist_ema200_atr", "rsi_14", "atr_ratio"
    ]
    m15_features = macro_features + [
        "dist_ema20_atr", "dist_ema50_atr", "dist_ema200_atr", "ema_spread_20_50",
        "rsi_14", "atr_ratio", "candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_loc",
        "ret_1", "ret_3", "ret_5", "ret_8",
        "dist_h1_ema50_atr", "h1_rsi14", "h1_macd_hist",
        "dist_h4_ema50_atr"
    ]
    df["target_m15"] = (df["close"].shift(-8) > df["close"]).astype(int)

    # 1-Year Holdout Setup
    split_date = "2025-10-01"
    train_mask = (df["time"] < split_date) & df["target_d1"].notna() & df["target_m15"].notna() & df["d1_ema200"].notna()
    test_mask = (df["time"] >= split_date) & (df["time"] <= "2026-10-01") & df["target_d1"].notna() & df["target_m15"].notna()

    train_df = df[train_mask].copy().reset_index(drop=True)
    test_df = df[test_mask].copy().reset_index(drop=True)

    print("\n[Phase 1] Training Multi-Timeframe Classifiers...")
    clf_d1 = lgb.LGBMClassifier(n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1).fit(train_df[d1_features].values, train_df["target_d1"].values)
    clf_h4 = lgb.LGBMClassifier(n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1).fit(train_df[h4_features].values, train_df["target_h4"].values)
    clf_h1 = lgb.LGBMClassifier(n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1).fit(train_df[h1_features].values, train_df["target_h1"].values)
    clf_m15 = lgb.LGBMClassifier(n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1).fit(train_df[m15_features].values, train_df["target_m15"].values)

    test_df["p_d1"] = clf_d1.predict_proba(test_df[d1_features].values)[:, 1]
    test_df["p_h4"] = clf_h4.predict_proba(test_df[h4_features].values)[:, 1]
    test_df["p_h1"] = clf_h1.predict_proba(test_df[h1_features].values)[:, 1]
    test_df["p_m15"] = clf_m15.predict_proba(test_df[m15_features].values)[:, 1]

    test_df["d1_dir"] = np.where(test_df["p_d1"] >= 0.50, "BULL", "BEAR")
    test_df["h4_dir"] = np.where(test_df["p_h4"] >= 0.50, "BULL", "BEAR")
    test_df["h1_dir"] = np.where(test_df["p_h1"] >= 0.50, "BULL", "BEAR")
    test_df["m15_dir"] = np.where(test_df["p_m15"] >= 0.50, "BULL", "BEAR")
    test_df["state_4way"] = test_df["d1_dir"] + "_" + test_df["h4_dir"] + "_" + test_df["h1_dir"] + "_" + test_df["m15_dir"]
    test_df["prev_state"] = test_df["state_4way"].shift(1)

    print("\n[Phase 2] Loading M1 & SM1 Models...")
    m1_dict = joblib.load("models/live/USDJPY_M1.joblib")
    sm1_long = joblib.load("models/live/USDJPY_SM1_LONG.pkl")
    with open("models/live/USDJPY_SM1_config.pkl", "rb") as f:
        sm1_cfg = pickle.load(f)

    test_df["p_m1"] = m1_dict["model"].predict_proba(test_df[m1_dict["feature_cols"]].values)[:, 1]
    test_df["p_sm1"] = sm1_long.predict_proba(test_df[sm1_cfg["features"]].values)[:, 1]

    # Session Shields
    test_df["hour"] = test_df["time"].dt.hour
    test_df["minute"] = test_df["time"].dt.minute
    test_df["weekday"] = test_df["time"].dt.weekday
    test_df["shield_london_fix"] = (test_df["hour"] == 14) | (test_df["hour"] == 15) | ((test_df["hour"] == 16) & (test_df["minute"] < 45))
    test_df["shield_friday"] = (test_df["weekday"] == 4) & (test_df["hour"] >= 12)

    test_df["pass_combo_h"] = (
        (test_df["p_m1"] >= 0.55) &
        (test_df["p_sm1"] >= 0.50) &
        (~test_df["shield_london_fix"]) &
        (~test_df["shield_friday"])
    )

    N = len(test_df)
    times = test_df["time"].values
    opens = test_df["open"].values
    highs = test_df["high"].values
    lows = test_df["low"].values
    closes = test_df["close"].values
    prev_states = test_df["prev_state"].values
    states = test_df["state_4way"].values
    pass_filter = test_df["pass_combo_h"].values

    combos = [
        ("Combo 1 (Trend Dip)", "BULL_BULL_BULL_BEAR", "BULL_BULL_BULL_BULL"),
        ("Combo 2 (Deep H1 Dip)", "BULL_BULL_BEAR_BEAR", "BULL_BULL_BEAR_BULL")
    ]

    raw_signals = []
    for combo_name, from_st, to_st in combos:
        indices = [i for i in range(N - 1) if prev_states[i] == from_st and states[i] == to_st]
        for idx in indices:
            raw_signals.append((idx, combo_name))
    raw_signals = sorted(raw_signals, key=lambda x: x[0])

    print(f"Total Qualified Signals passing Combo H Overlay: {len([s for s in raw_signals if pass_filter[s[0]]])}")

    def run_strategy(strategy_type, initial_capital=100000.0):
        """
        strategy_type:
          - 'pure_market_2pct': 100% Market Order with 2% risk (SL 35p, TP 120p)
          - 'pure_limit_2pct': 100% Limit Order with 2% risk (fill at -5p, cancel if >40p or 16 bars)
          - 'split_entry_independent': 1% Market (35p SL, 120p TP) + 1% Limit -5p (35p SL, 120p TP)
          - 'split_entry_unified': 1% Market (35p SL, 120p TP) + 1% Limit -5p (SL pegged to Market SL: 30p risk, TP pegged to Market TP: 125p gain)
        """
        equity = initial_capital
        equity_curve = [equity]
        trades = []
        last_exit_idx = -1

        offset_pips = 5.0
        max_wait_bars = 16
        sl_pips_base = 35.0
        tp_pips_base = 120.0
        max_hold = 96

        for sig_idx, c_name in raw_signals:
            if sig_idx <= last_exit_idx:
                continue
            if not pass_filter[sig_idx]:
                continue

            p0 = closes[sig_idx]
            sig_time = pd.to_datetime(times[sig_idx])

            # 1. Market Tranche Evaluation
            mkt_entry = p0
            mkt_sl = mkt_entry - (sl_pips_base / 100.0)
            mkt_tp = mkt_entry + (tp_pips_base / 100.0)

            mkt_exit_p = None
            mkt_reason = None
            mkt_exit_idx = None
            for k in range(sig_idx + 1, min(sig_idx + 1 + max_hold, N)):
                h = highs[k]; l = lows[k]
                if l <= mkt_sl and h >= mkt_tp:
                    mkt_exit_p = mkt_sl; mkt_reason = "SL"; mkt_exit_idx = k; break
                elif l <= mkt_sl:
                    mkt_exit_p = mkt_sl; mkt_reason = "SL"; mkt_exit_idx = k; break
                elif h >= mkt_tp:
                    mkt_exit_p = mkt_tp; mkt_reason = "TP"; mkt_exit_idx = k; break

            if mkt_exit_p is None:
                mkt_exit_idx = min(sig_idx + max_hold, N - 1)
                mkt_exit_p = closes[mkt_exit_idx]; mkt_reason = "EXPIRY"

            mkt_pnl_pips = (mkt_exit_p - mkt_entry) * 100.0

            # 2. Limit Tranche Evaluation
            lmt_price = p0 - (offset_pips / 100.0)
            lmt_fill_idx = None
            for j in range(sig_idx + 1, min(sig_idx + 1 + max_wait_bars, N)):
                if lows[j] <= lmt_price:
                    lmt_fill_idx = j
                    break
                if highs[j] >= p0 + (40.0 / 100.0):
                    break

            lmt_filled = (lmt_fill_idx is not None)
            lmt_exit_idx = None
            lmt_pnl_pips = 0.0

            if lmt_filled:
                lmt_entry = lmt_price
                if strategy_type == "split_entry_unified":
                    lmt_sl = mkt_sl  # unified SL at P0 - 35p (30p risk)
                    lmt_tp = mkt_tp  # unified TP at P0 + 120p (125p gain)
                    lmt_risk_pips = 30.0
                else:
                    lmt_sl = lmt_entry - (sl_pips_base / 100.0)
                    lmt_tp = lmt_entry + (tp_pips_base / 100.0)
                    lmt_risk_pips = 35.0

                lmt_exit_p = None
                lmt_reason = None
                for k in range(lmt_fill_idx, min(lmt_fill_idx + max_hold, N)):
                    h = highs[k]; l = lows[k]
                    if l <= lmt_sl and h >= lmt_tp:
                        lmt_exit_p = lmt_sl; lmt_reason = "SL"; lmt_exit_idx = k; break
                    elif l <= lmt_sl:
                        lmt_exit_p = lmt_sl; lmt_reason = "SL"; lmt_exit_idx = k; break
                    elif h >= lmt_tp:
                        lmt_exit_p = lmt_tp; lmt_reason = "TP"; lmt_exit_idx = k; break

                if lmt_exit_p is None:
                    lmt_exit_idx = min(lmt_fill_idx + max_hold - 1, N - 1)
                    lmt_exit_p = closes[lmt_exit_idx]; lmt_reason = "EXPIRY"

                lmt_pnl_pips = (lmt_exit_p - lmt_entry) * 100.0

            # Calculate Execution Outcomes
            if strategy_type == "pure_market_2pct":
                risk_dollars = equity * 0.02
                pos_units = risk_dollars / (sl_pips_base / 100.0)
                dollar_pnl = pos_units * (mkt_exit_p - mkt_entry)
                trade_pips = mkt_pnl_pips
                trade_end_idx = mkt_exit_idx
                equity += dollar_pnl
                equity_curve.append(equity)
                trades.append({
                    "time": sig_time,
                    "combo": c_name,
                    "pnl_pips": trade_pips,
                    "pnl_dollars": dollar_pnl,
                    "filled_status": "Market 2%",
                    "equity": equity
                })
                last_exit_idx = trade_end_idx

            elif strategy_type == "pure_limit_2pct":
                if lmt_filled:
                    risk_dollars = equity * 0.02
                    pos_units = risk_dollars / (sl_pips_base / 100.0)
                    dollar_pnl = pos_units * (lmt_exit_p - lmt_entry)
                    trade_pips = lmt_pnl_pips
                    trade_end_idx = lmt_exit_idx
                    equity += dollar_pnl
                    equity_curve.append(equity)
                    trades.append({
                        "time": sig_time,
                        "combo": c_name,
                        "pnl_pips": trade_pips,
                        "pnl_dollars": dollar_pnl,
                        "filled_status": "Limit 2%",
                        "equity": equity
                    })
                    last_exit_idx = trade_end_idx
                else:
                    # Not filled, position closed without trade
                    last_exit_idx = sig_idx + max_wait_bars

            elif strategy_type in ["split_entry_independent", "split_entry_unified"]:
                # Market tranche (1% risk) always fills
                risk_mkt = equity * 0.01
                pos_mkt = risk_mkt / (sl_pips_base / 100.0)
                pnl_mkt = pos_mkt * (mkt_exit_p - mkt_entry)

                if lmt_filled:
                    risk_lmt = equity * 0.01
                    pos_lmt = risk_lmt / (lmt_risk_pips / 100.0)
                    pnl_lmt = pos_lmt * (lmt_exit_p - lmt_entry)
                    dollar_pnl = pnl_mkt + pnl_lmt
                    avg_pips = (mkt_pnl_pips + lmt_pnl_pips) / 2.0
                    fill_status = "Both Filled (2% active)"
                    trade_end_idx = max(mkt_exit_idx, lmt_exit_idx)
                else:
                    dollar_pnl = pnl_mkt
                    avg_pips = mkt_pnl_pips
                    fill_status = "Market Only (1% active - Limit Missed)"
                    trade_end_idx = mkt_exit_idx

                equity += dollar_pnl
                equity_curve.append(equity)
                trades.append({
                    "time": sig_time,
                    "combo": c_name,
                    "pnl_pips": avg_pips,
                    "pnl_dollars": dollar_pnl,
                    "filled_status": fill_status,
                    "equity": equity,
                    "mkt_pips": mkt_pnl_pips,
                    "lmt_pips": lmt_pnl_pips if lmt_filled else 0.0,
                    "lmt_filled": lmt_filled
                })
                last_exit_idx = trade_end_idx

        tdf = pd.DataFrame(trades)
        eq_arr = np.array(equity_curve)
        peak = np.maximum.accumulate(eq_arr)
        dd = (eq_arr - peak) / peak * 100.0
        max_dd = dd.min()

        total_ret = (equity - initial_capital) / initial_capital * 100.0
        wins = tdf[tdf["pnl_dollars"] > 0]
        losses = tdf[tdf["pnl_dollars"] < 0]
        wr = len(wins) / len(tdf) * 100.0 if len(tdf) > 0 else 0
        gp = wins["pnl_dollars"].sum()
        gl = abs(losses["pnl_dollars"].sum())
        pf = gp / gl if gl > 0 else np.nan

        return {
            "type": strategy_type,
            "trades": len(tdf),
            "win_rate": wr,
            "total_return_pct": total_ret,
            "max_dd_pct": max_dd,
            "profit_factor": pf,
            "final_equity": equity,
            "tdf": tdf
        }

    strats = ["pure_market_2pct", "pure_limit_2pct", "split_entry_independent", "split_entry_unified"]
    labels = {
        "pure_market_2pct": "Option 1: 100% Market (2.0% Risk)",
        "pure_limit_2pct": "Option 2: 100% Limit -5p (2.0% Risk)",
        "split_entry_independent": "Option 3: Split 1% Mkt + 1% Lmt (Indep 35p SL / 120p TP)",
        "split_entry_unified": "Option 4: Split 1% Mkt + 1% Lmt (Unified P0 Targets - 30p SL on Lmt)"
    }

    print("\n" + "=" * 115)
    print("🏆 USD/JPY M15 - 1-YEAR HOLDOUT (OCT 1, 2025 - OCT 1, 2026) HEAD-TO-HEAD COMPARISON")
    print("=" * 115)
    print(f"{'Strategy Configuration':<48} | {'Trades':<6} | {'Win Rate':<8} | {'Return (%)':<11} | {'Max DD (%)':<10} | {'Profit Factor'}")
    print("-" * 115)

    results = {}
    for s in strats:
        res = run_strategy(s)
        results[s] = res
        print(f"{labels[s]:<48} | {res['trades']:<6d} | {res['win_rate']:>6.1f}% | {res['total_return_pct']:>+9.2f}% | {res['max_dd_pct']:>8.2f}% | {res['profit_factor']:>12.2f}")

    print("\n" + "=" * 115)
    print("🔍 DETAILED TRADE LOG FOR OPTION 4 (SPLIT ENTRY - UNIFIED TARGETS) - 1-YEAR HOLDOUT")
    print("=" * 115)
    tdf_opt4 = results["split_entry_unified"]["tdf"]
    for idx, r in tdf_opt4.iterrows():
        res_str = "WIN 🎯" if r["pnl_dollars"] > 0 else "LOSS 🛑"
        print(f"Trade #{idx+1} | {str(r['time'])[:16]} | {r['filled_status']:<38} | {res_str:<6} | {r['pnl_dollars']:>+10.2f} USD ({r['pnl_pips']:>+6.1f}p) | Equity: ${r['equity']:,.2f}")

    # Now run 4-Year Full History (2022 - 2026)
    print("\n" + "=" * 115)
    print("🏛️  USD/JPY M15 - 4-YEAR COMPREHENSIVE BACKTEST (OCT 2022 - OCT 2026)")
    print("=" * 115)
    print(f"{'Strategy Configuration':<48} | {'Trades':<6} | {'Win Rate':<8} | {'Return (%)':<11} | {'Max DD (%)':<10} | {'Profit Factor'}")
    print("-" * 115)

    # Re-evaluate across full test_mask = (df['time'] >= '2022-10-01')
    split_4yr = "2022-10-01"
    train_4yr_mask = (df["time"] < split_4yr) & df["target_d1"].notna() & df["target_m15"].notna() & df["d1_ema200"].notna()
    test_4yr_mask = (df["time"] >= split_4yr) & (df["time"] <= "2026-10-01") & df["target_d1"].notna() & df["target_m15"].notna()
    train_4yr = df[train_4yr_mask].copy().reset_index(drop=True)
    test_4yr = df[test_4yr_mask].copy().reset_index(drop=True)

    clf_d1_4 = lgb.LGBMClassifier(n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1).fit(train_4yr[d1_features].values, train_4yr["target_d1"].values)
    clf_h4_4 = lgb.LGBMClassifier(n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1).fit(train_4yr[h4_features].values, train_4yr["target_h4"].values)
    clf_h1_4 = lgb.LGBMClassifier(n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1).fit(train_4yr[h1_features].values, train_4yr["target_h1"].values)
    clf_m15_4 = lgb.LGBMClassifier(n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1).fit(train_4yr[m15_features].values, train_4yr["target_m15"].values)

    test_4yr["p_d1"] = clf_d1_4.predict_proba(test_4yr[d1_features].values)[:, 1]
    test_4yr["p_h4"] = clf_h4_4.predict_proba(test_4yr[h4_features].values)[:, 1]
    test_4yr["p_h1"] = clf_h1_4.predict_proba(test_4yr[h1_features].values)[:, 1]
    test_4yr["p_m15"] = clf_m15_4.predict_proba(test_4yr[m15_features].values)[:, 1]

    test_4yr["d1_dir"] = np.where(test_4yr["p_d1"] >= 0.50, "BULL", "BEAR")
    test_4yr["h4_dir"] = np.where(test_4yr["p_h4"] >= 0.50, "BULL", "BEAR")
    test_4yr["h1_dir"] = np.where(test_4yr["p_h1"] >= 0.50, "BULL", "BEAR")
    test_4yr["m15_dir"] = np.where(test_4yr["p_m15"] >= 0.50, "BULL", "BEAR")
    test_4yr["state_4way"] = test_4yr["d1_dir"] + "_" + test_4yr["h4_dir"] + "_" + test_4yr["h1_dir"] + "_" + test_4yr["m15_dir"]
    test_4yr["prev_state"] = test_4yr["state_4way"].shift(1)

    test_4yr["p_m1"] = m1_dict["model"].predict_proba(test_4yr[m1_dict["feature_cols"]].values)[:, 1]
    test_4yr["p_sm1"] = sm1_long.predict_proba(test_4yr[sm1_cfg["features"]].values)[:, 1]

    test_4yr["hour"] = test_4yr["time"].dt.hour
    test_4yr["minute"] = test_4yr["time"].dt.minute
    test_4yr["weekday"] = test_4yr["time"].dt.weekday
    test_4yr["shield_london_fix"] = (test_4yr["hour"] == 14) | (test_4yr["hour"] == 15) | ((test_4yr["hour"] == 16) & (test_4yr["minute"] < 45))
    test_4yr["shield_friday"] = (test_4yr["weekday"] == 4) & (test_4yr["hour"] >= 12)

    test_4yr["pass_combo_h"] = (
        (test_4yr["p_m1"] >= 0.55) &
        (test_4yr["p_sm1"] >= 0.50) &
        (~test_4yr["shield_london_fix"]) &
        (~test_4yr["shield_friday"])
    )

    N4 = len(test_4yr)
    times4 = test_4yr["time"].values
    opens4 = test_4yr["open"].values
    highs4 = test_4yr["high"].values
    lows4 = test_4yr["low"].values
    closes4 = test_4yr["close"].values
    prev_states4 = test_4yr["prev_state"].values
    states4 = test_4yr["state_4way"].values
    pass_filter4 = test_4yr["pass_combo_h"].values

    raw_signals4 = []
    for combo_name, from_st, to_st in combos:
        indices = [i for i in range(N4 - 1) if prev_states4[i] == from_st and states4[i] == to_st]
        for idx in indices:
            raw_signals4.append((idx, combo_name))
    raw_signals4 = sorted(raw_signals4, key=lambda x: x[0])

    def run_strategy_4yr(strategy_type, initial_capital=100000.0):
        equity = initial_capital
        equity_curve = [equity]
        trades = []
        last_exit_idx = -1
        offset_pips = 5.0
        max_wait_bars = 16
        sl_pips_base = 35.0
        tp_pips_base = 120.0
        max_hold = 96

        for sig_idx, c_name in raw_signals4:
            if sig_idx <= last_exit_idx:
                continue
            if not pass_filter4[sig_idx]:
                continue

            p0 = closes4[sig_idx]
            sig_time = pd.to_datetime(times4[sig_idx])

            # Market
            mkt_entry = p0
            mkt_sl = mkt_entry - (sl_pips_base / 100.0)
            mkt_tp = mkt_entry + (tp_pips_base / 100.0)
            mkt_exit_p = None
            mkt_exit_idx = None
            for k in range(sig_idx + 1, min(sig_idx + 1 + max_hold, N4)):
                h = highs4[k]; l = lows4[k]
                if l <= mkt_sl:
                    mkt_exit_p = mkt_sl; mkt_exit_idx = k; break
                elif h >= mkt_tp:
                    mkt_exit_p = mkt_tp; mkt_exit_idx = k; break
            if mkt_exit_p is None:
                mkt_exit_idx = min(sig_idx + max_hold, N4 - 1)
                mkt_exit_p = closes4[mkt_exit_idx]
            mkt_pnl_pips = (mkt_exit_p - mkt_entry) * 100.0

            # Limit
            lmt_price = p0 - (offset_pips / 100.0)
            lmt_fill_idx = None
            for j in range(sig_idx + 1, min(sig_idx + 1 + max_wait_bars, N4)):
                if lows4[j] <= lmt_price:
                    lmt_fill_idx = j
                    break
                if highs4[j] >= p0 + (40.0 / 100.0):
                    break

            lmt_filled = (lmt_fill_idx is not None)
            lmt_exit_idx = None
            lmt_pnl_pips = 0.0

            if lmt_filled:
                lmt_entry = lmt_price
                if strategy_type == "split_entry_unified":
                    lmt_sl = mkt_sl
                    lmt_tp = mkt_tp
                    lmt_risk_pips = 30.0
                else:
                    lmt_sl = lmt_entry - (sl_pips_base / 100.0)
                    lmt_tp = lmt_entry + (tp_pips_base / 100.0)
                    lmt_risk_pips = 35.0

                lmt_exit_p = None
                for k in range(lmt_fill_idx, min(lmt_fill_idx + max_hold, N4)):
                    h = highs4[k]; l = lows4[k]
                    if l <= lmt_sl:
                        lmt_exit_p = lmt_sl; lmt_exit_idx = k; break
                    elif h >= lmt_tp:
                        lmt_exit_p = lmt_tp; lmt_exit_idx = k; break
                if lmt_exit_p is None:
                    lmt_exit_idx = min(lmt_fill_idx + max_hold - 1, N4 - 1)
                    lmt_exit_p = closes4[lmt_exit_idx]
                lmt_pnl_pips = (lmt_exit_p - lmt_entry) * 100.0

            if strategy_type == "pure_market_2pct":
                risk_dollars = equity * 0.02
                pos_units = risk_dollars / (sl_pips_base / 100.0)
                dollar_pnl = pos_units * (mkt_exit_p - mkt_entry)
                trade_end_idx = mkt_exit_idx
                equity += dollar_pnl
                equity_curve.append(equity)
                trades.append({"pnl_dollars": dollar_pnl})
                last_exit_idx = trade_end_idx

            elif strategy_type == "pure_limit_2pct":
                if lmt_filled:
                    risk_dollars = equity * 0.02
                    pos_units = risk_dollars / (sl_pips_base / 100.0)
                    dollar_pnl = pos_units * (lmt_exit_p - lmt_entry)
                    trade_end_idx = lmt_exit_idx
                    equity += dollar_pnl
                    equity_curve.append(equity)
                    trades.append({"pnl_dollars": dollar_pnl})
                    last_exit_idx = trade_end_idx
                else:
                    last_exit_idx = sig_idx + max_wait_bars

            elif strategy_type in ["split_entry_independent", "split_entry_unified"]:
                risk_mkt = equity * 0.01
                pos_mkt = risk_mkt / (sl_pips_base / 100.0)
                pnl_mkt = pos_mkt * (mkt_exit_p - mkt_entry)

                if lmt_filled:
                    risk_lmt = equity * 0.01
                    pos_lmt = risk_lmt / (lmt_risk_pips / 100.0)
                    pnl_lmt = pos_lmt * (lmt_exit_p - lmt_entry)
                    dollar_pnl = pnl_mkt + pnl_lmt
                    trade_end_idx = max(mkt_exit_idx, lmt_exit_idx)
                else:
                    dollar_pnl = pnl_mkt
                    trade_end_idx = mkt_exit_idx

                equity += dollar_pnl
                equity_curve.append(equity)
                trades.append({"pnl_dollars": dollar_pnl})
                last_exit_idx = trade_end_idx

        tdf4 = pd.DataFrame(trades)
        eq_arr = np.array(equity_curve)
        peak = np.maximum.accumulate(eq_arr)
        dd = (eq_arr - peak) / peak * 100.0
        max_dd = dd.min()

        total_ret = (equity - initial_capital) / initial_capital * 100.0
        wins = tdf4[tdf4["pnl_dollars"] > 0]
        losses = tdf4[tdf4["pnl_dollars"] < 0]
        wr = len(wins) / len(tdf4) * 100.0 if len(tdf4) > 0 else 0
        gp = wins["pnl_dollars"].sum()
        gl = abs(losses["pnl_dollars"].sum())
        pf = gp / gl if gl > 0 else np.nan

        return {
            "type": strategy_type,
            "trades": len(tdf4),
            "win_rate": wr,
            "total_return_pct": total_ret,
            "max_dd_pct": max_dd,
            "profit_factor": pf,
            "final_equity": equity
        }

    for s in strats:
        res4 = run_strategy_4yr(s)
        print(f"{labels[s]:<48} | {res4['trades']:<6d} | {res4['win_rate']:>6.1f}% | {res4['total_return_pct']:>+9.2f}% | {res4['max_dd_pct']:>8.2f}% | {res4['profit_factor']:>12.2f}")


if __name__ == "__main__":
    run_exact_split_audit()
