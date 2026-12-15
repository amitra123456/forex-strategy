"""
RESEARCH: USD/JPY M15 Split Entry Strategy (1% Market + 1% Limit -5p)
Investigates splitting trade risk into:
  - Tranche 1: 1.0% Risk Market Order (immediate at signal close)
  - Tranche 2: 1.0% Risk Limit Order (-5 pips below signal close, valid 16 bars)
Evaluates both:
  - 1-Year Holdout (Oct 2025 - Oct 2026)
  - 4-Year Full Backtest (Oct 2022 - Oct 2026)
Compares:
  1. 100% Market Order (2% Risk)
  2. 100% Limit Order (2% Risk)
  3. Split Entry (1% Market + 1% Limit) - Independent SL/TP (35p / 120p from fills)
  4. Split Entry (1% Market + 1% Limit) - Unified SL/TP (SL at P0 - 35p, TP at P0 + 120p)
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

def run_split_entry_research():
    print("=" * 115)
    print("⚖️  RESEARCH: SPLIT ENTRY EXECUTION AUDIT (1% MARKET + 1% LIMIT -5 PIPS)")
    print("   Evaluating Risk-Adjusted Returns, Runaway Trade Capture & Drawdown")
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

    split_date = "2022-10-01"
    valid_mask = (df["time"] >= split_date) & df["target_d1"].notna() & df["target_m15"].notna() & df["d1_ema200"].notna()
    test_df = df[valid_mask].copy().reset_index(drop=True)

    train_mask = (df["time"] < split_date) & df["target_d1"].notna() & df["target_m15"].notna() & df["d1_ema200"].notna()
    train_df = df[train_mask].copy().reset_index(drop=True)

    print("\n[Phase 1] Training MTF Trend Classifiers...")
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

    print("\n[Phase 2] Loading Live Models and Session Shields...")
    m1_dict = joblib.load("models/live/USDJPY_M1.joblib")
    sm1_long = joblib.load("models/live/USDJPY_SM1_LONG.pkl")
    with open("models/live/USDJPY_SM1_config.pkl", "rb") as f:
        sm1_cfg = pickle.load(f)

    test_df["p_m1"] = m1_dict["model"].predict_proba(test_df[m1_dict["feature_cols"]].values)[:, 1]
    test_df["p_sm1"] = sm1_long.predict_proba(test_df[sm1_cfg["features"]].values)[:, 1]

    # Shields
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
        ("Combo 1", "BULL_BULL_BULL_BEAR", "BULL_BULL_BULL_BULL"),
        ("Combo 2", "BULL_BULL_BEAR_BEAR", "BULL_BULL_BEAR_BULL")
    ]

    raw_signals = []
    for combo_name, from_st, to_st in combos:
        indices = [i for i in range(N - 1) if prev_states[i] == from_st and states[i] == to_st]
        for idx in indices:
            raw_signals.append((idx, combo_name))
    raw_signals = sorted(raw_signals, key=lambda x: x[0])

    print(f"Total Filtered Combo H Signals: {len([s for s in raw_signals if pass_filter[s[0]]])}")

    # Simulation Function
    def simulate_execution(mode, initial_balance=100000.0, holdout_only=False):
        """
        Modes:
          - 'market_full': 2% risk Market Order
          - 'limit_full': 2% risk Limit Order (-5p)
          - 'split_independent': 1% Market + 1% Limit (-5p). Each has 35p SL & 120p TP from its fill.
          - 'split_unified': 1% Market + 1% Limit (-5p). Unified SL at P0 - 35p, TP at P0 + 120p.
        """
        equity = initial_balance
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

            sig_time = pd.to_datetime(times[sig_idx])
            if holdout_only and sig_time < pd.to_datetime("2025-10-01"):
                continue

            p0 = closes[sig_idx]
            max_future = min(sig_idx + 1 + max_wait_bars + max_hold, N)

            # Check if Limit order fills
            limit_p = p0 - (offset_pips / 100.0)
            limit_fill_idx = None
            for j in range(sig_idx + 1, min(sig_idx + 1 + max_wait_bars, N)):
                if lows[j] <= limit_p:
                    limit_fill_idx = j
                    break
                if highs[j] >= p0 + (40.0 / 100.0):
                    break

            # Simulate Market Tranche
            # Market fills at sig_idx + 1 (close of signal / open of next)
            mkt_fill_idx = sig_idx + 1
            if mkt_fill_idx >= N:
                continue
            mkt_entry = opens[mkt_fill_idx]
            mkt_sl = mkt_entry - (sl_pips_base / 100.0)
            mkt_tp = mkt_entry + (tp_pips_base / 100.0)
            mkt_exit_p = None
            mkt_reason = None
            mkt_exit_idx = None

            for k in range(mkt_fill_idx, min(mkt_fill_idx + max_hold, N)):
                h = highs[k]; l = lows[k]
                if l <= mkt_sl:
                    mkt_exit_p = mkt_sl; mkt_reason = "SL"; mkt_exit_idx = k; break
                elif h >= mkt_tp:
                    mkt_exit_p = mkt_tp; mkt_reason = "TP"; mkt_exit_idx = k; break
            if mkt_exit_p is None:
                mkt_exit_idx = min(mkt_fill_idx + max_hold - 1, N - 1)
                mkt_exit_p = closes[mkt_exit_idx]; mkt_reason = "EXPIRY"

            mkt_pnl_pips = (mkt_exit_p - mkt_entry) * 100.0

            # Simulate Limit Tranche (if applicable)
            lmt_pnl_pips = 0.0
            lmt_filled = False
            lmt_exit_idx = mkt_fill_idx

            if limit_fill_idx is not None:
                lmt_filled = True
                lmt_entry = limit_p

                if mode == "split_unified":
                    lmt_sl = mkt_sl  # Unified SL at P0 - 35p (only 30p risk for limit!)
                    lmt_tp = mkt_tp  # Unified TP at P0 + 120p (125p gain for limit!)
                    lmt_sl_pips = (lmt_entry - lmt_sl) * 100.0  # 30 pips
                else:
                    lmt_sl = lmt_entry - (sl_pips_base / 100.0)
                    lmt_tp = lmt_entry + (tp_pips_base / 100.0)
                    lmt_sl_pips = sl_pips_base  # 35 pips

                lmt_exit_p = None
                lmt_reason = None
                for k in range(limit_fill_idx, min(limit_fill_idx + max_hold, N)):
                    h = highs[k]; l = lows[k]
                    if l <= lmt_sl:
                        lmt_exit_p = lmt_sl; lmt_reason = "SL"; lmt_exit_idx = k; break
                    elif h >= lmt_tp:
                        lmt_exit_p = lmt_tp; lmt_reason = "TP"; lmt_exit_idx = k; break
                if lmt_exit_p is None:
                    lmt_exit_idx = min(limit_fill_idx + max_hold - 1, N - 1)
                    lmt_exit_p = closes[lmt_exit_idx]; lmt_reason = "EXPIRY"

                lmt_pnl_pips = (lmt_exit_p - lmt_entry) * 100.0

            # Calculate Dollars and Equity change based on Mode
            trade_pnl_dollars = 0.0
            trade_pnl_pips = 0.0

            if mode == "market_full":
                # 2% Risk on Market
                risk_dollars = equity * 0.02
                pos_units = risk_dollars / (sl_pips_base / 100.0)
                trade_pnl_dollars = pos_units * (mkt_exit_p - mkt_entry)
                trade_pnl_pips = mkt_pnl_pips
                trade_exit_idx = mkt_exit_idx

            elif mode == "limit_full":
                # 2% Risk on Limit (if not filled, $0 pnl)
                if lmt_filled:
                    risk_dollars = equity * 0.02
                    pos_units = risk_dollars / (sl_pips_base / 100.0)
                    trade_pnl_dollars = pos_units * (lmt_exit_p - lmt_entry)
                    trade_pnl_pips = lmt_pnl_pips
                    trade_exit_idx = lmt_exit_idx
                else:
                    trade_exit_idx = sig_idx + 1 + max_wait_bars

            elif mode == "split_independent":
                # Tranche 1: 1% risk on Market (35p SL)
                risk_mkt = equity * 0.01
                pos_mkt = risk_mkt / (sl_pips_base / 100.0)
                pnl_mkt = pos_mkt * (mkt_exit_p - mkt_entry)

                # Tranche 2: 1% risk on Limit (35p SL) if filled
                if lmt_filled:
                    risk_lmt = equity * 0.01
                    pos_lmt = risk_lmt / (sl_pips_base / 100.0)
                    pnl_lmt = pos_lmt * (lmt_exit_p - lmt_entry)
                    trade_pnl_pips = (mkt_pnl_pips + lmt_pnl_pips) / 2.0
                    trade_exit_idx = max(mkt_exit_idx, lmt_exit_idx)
                else:
                    pnl_lmt = 0.0
                    trade_pnl_pips = mkt_pnl_pips
                    trade_exit_idx = mkt_exit_idx

                trade_pnl_dollars = pnl_mkt + pnl_lmt

            elif mode == "split_unified":
                # Tranche 1: 1% risk on Market (35p SL)
                risk_mkt = equity * 0.01
                pos_mkt = risk_mkt / (sl_pips_base / 100.0)
                pnl_mkt = pos_mkt * (mkt_exit_p - mkt_entry)

                # Tranche 2: 1% risk on Limit (unified SL = 30p risk!)
                if lmt_filled:
                    risk_lmt = equity * 0.01
                    pos_lmt = risk_lmt / (0.30)  # 30 pips risk
                    pnl_lmt = pos_lmt * (lmt_exit_p - lmt_entry)
                    trade_pnl_pips = (mkt_pnl_pips + lmt_pnl_pips) / 2.0
                    trade_exit_idx = max(mkt_exit_idx, lmt_exit_idx)
                else:
                    pnl_lmt = 0.0
                    trade_pnl_pips = mkt_pnl_pips
                    trade_exit_idx = mkt_exit_idx

                trade_pnl_dollars = pnl_mkt + pnl_lmt

            if mode == "limit_full" and not lmt_filled:
                pass
            else:
                equity += trade_pnl_dollars
                equity_curve.append(equity)
                trades.append({
                    "sig_time": sig_time,
                    "mode": mode,
                    "pnl_pips": trade_pnl_pips,
                    "pnl_dollars": trade_pnl_dollars,
                    "limit_filled": lmt_filled,
                    "equity": equity
                })

            last_exit_idx = trade_exit_idx

        tdf = pd.DataFrame(trades)
        eq_arr = np.array(equity_curve)
        peak = np.maximum.accumulate(eq_arr)
        dd = (eq_arr - peak) / peak * 100.0
        max_dd_pct = dd.min()

        total_return_pct = (equity - initial_balance) / initial_balance * 100.0
        wins = tdf[tdf["pnl_dollars"] > 0]
        losses = tdf[tdf["pnl_dollars"] < 0]
        win_rate = len(wins) / len(tdf) * 100.0 if len(tdf) > 0 else 0
        gp = wins["pnl_dollars"].sum()
        gl = abs(losses["pnl_dollars"].sum())
        pf = gp / gl if gl > 0 else np.nan

        return {
            "mode": mode,
            "trades": len(tdf),
            "win_rate": win_rate,
            "total_return_pct": total_return_pct,
            "final_equity": equity,
            "profit_factor": pf,
            "max_dd_pct": max_dd_pct,
            "fill_rate": tdf["limit_filled"].mean() * 100.0 if "limit_filled" in tdf else 100.0,
            "tdf": tdf
        }

    modes = ["market_full", "limit_full", "split_independent", "split_unified"]
    mode_labels = {
        "market_full": "100% Market (2% Risk)",
        "limit_full": "100% Limit -5p (2% Risk)",
        "split_independent": "Split Entry (1% Mkt + 1% Lmt) [Indep SL/TP]",
        "split_unified": "Split Entry (1% Mkt + 1% Lmt) [Unified SL/TP]"
    }

    # 1. 1-Year Holdout Audit
    print("\n" + "=" * 115)
    print("📅 1-YEAR HOLDOUT AUDIT (OCTOBER 2025 - OCTOBER 2026)")
    print("=" * 115)
    print(f"{'Execution Mode':<45} | {'Trades':<6} | {'Win Rate':<8} | {'Total Return':<13} | {'Max DD':<8} | {'Profit Factor'}")
    print("-" * 105)

    results_1yr = {}
    for m in modes:
        res = simulate_execution(m, initial_balance=100000.0, holdout_only=True)
        results_1yr[m] = res
        print(f"{mode_labels[m]:<45} | {res['trades']:<6d} | {res['win_rate']:>6.1f}% | {res['total_return_pct']:>+11.1f}% | {res['max_dd_pct']:>6.1f}% | {res['profit_factor']:>12.2f}")

    # 2. 4-Year Full Backtest Audit
    print("\n" + "=" * 115)
    print("📅 4-YEAR COMPREHENSIVE BACKTEST (OCTOBER 2022 - OCTOBER 2026)")
    print("=" * 115)
    print(f"{'Execution Mode':<45} | {'Trades':<6} | {'Win Rate':<8} | {'Total Return':<13} | {'Max DD':<8} | {'Profit Factor'}")
    print("-" * 105)

    results_4yr = {}
    for m in modes:
        res = simulate_execution(m, initial_balance=100000.0, holdout_only=False)
        results_4yr[m] = res
        print(f"{mode_labels[m]:<45} | {res['trades']:<6d} | {res['win_rate']:>6.1f}% | {res['total_return_pct']:>+11.1f}% | {res['max_dd_pct']:>6.1f}% | {res['profit_factor']:>12.2f}")

    # 3. Trade-by-Trade Breakdown for 1-Year Holdout Split Entry
    print("\n" + "=" * 115)
    print("📝 1-YEAR HOLDOUT TRADE-BY-TRADE DETAIL: SPLIT ENTRY (1% MARKET + 1% LIMIT)")
    print("=" * 115)
    split_res = results_1yr["split_independent"]
    tdf_split = split_res["tdf"]
    for idx, row in tdf_split.iterrows():
        limit_status = "BOTH FILLED (2% Active)" if row["limit_filled"] else "MARKET ONLY (1% Active - Runaway)"
        res_str = "WIN 🎯" if row["pnl_dollars"] > 0 else "LOSS 🛑"
        print(f"Trade #{idx+1} | {str(row['sig_time'])[:16]} | {limit_status:<32} | {res_str:<6} | {row['pnl_dollars']:>+10.2f} USD | {row['pnl_pips']:>+7.1f}p | Equity: ${row['equity']:,.2f}")

if __name__ == "__main__":
    run_split_entry_research()
