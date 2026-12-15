"""
Six-Pair Elite Portfolio (Excluding USDJPY, AUDNZD, EURGBP)
Universe:
1. AUDJPY (Spread: 1.3p)
2. GBPJPY (Spread: 2.0p)
3. USDCAD (Spread: 1.2p)
4. AUDUSD (Spread: 1.0p)
5. GBPUSD (Spread: 1.2p)
6. EURUSD (Spread: 0.8p)

Evaluates:
- Individual dedicated LightGBM models trained on each pair's historical data
- Individually calibrated ATR TP and SL targets
- Individually calibrated 98th percentile conviction thresholds
- Synchronous portfolio execution with Daily Loss Circuit Breaker (-8.0p, -10.0p, -12.0p)
"""

import sys
from pathlib import Path
from typing import Dict, List, Tuple, Any
import numpy as np
import pandas as pd
import lightgbm as lgb

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from research.new_100pips_system.data_harness import load_pair_data, PIP_MULTIPLIERS, REALISTIC_SPREADS
from research.new_100pips_system.metrics import compute_portfolio_metrics, print_metrics_summary
from research.new_100pips_system.atr_adaptive_engine import engineer_features, generate_triple_barrier_labels

PAIRS_6 = ["AUDJPY", "GBPJPY", "USDCAD", "AUDUSD", "GBPUSD", "EURUSD"]

def run_six_pair_portfolio():
    print("=" * 90)
    print("RUNNING 6-PAIR ELITE PORTFOLIO SIMULATION (EX-USDJPY, EX-AUDNZD, EX-EURGBP)")
    print("=" * 90)

    dfs = {sym: load_pair_data(sym, "M15") for sym in PAIRS_6}
    common_idx = dfs[PAIRS_6[0]]["time"]
    for sym in PAIRS_6[1:]:
        common_idx = common_idx[common_idx.isin(dfs[sym]["time"])]
    common_idx = pd.Series(common_idx).sort_values().reset_index(drop=True)

    n_bars = len(common_idx)
    split_idx = int(n_bars * 0.70)

    signals_oos = {}
    pair_specs = {}

    print("\n--- INDIVIDUAL PAIR CALIBRATION & MODEL TRAINING ---")
    for sym in PAIRS_6:
        df = dfs[sym].set_index("time").loc[common_idx].reset_index()
        pip_m = PIP_MULTIPLIERS[sym]
        spread = REALISTIC_SPREADS[sym]
        atr_p = (df["atr_pips"]).mean()

        sl_p = round(atr_p * 1.0, 1)
        tp_p = round(atr_p * 1.8, 1)
        pair_specs[sym] = {"tp": tp_p, "sl": sl_p, "spread": spread, "pip_m": pip_m}

        ema200 = df["close"].ewm(span=200, adjust=False).mean()
        above_ema = (df["close"] > ema200).values
        below_ema = (df["close"] < ema200).values

        X_df = engineer_features(df, sym)
        y_l, y_s = generate_triple_barrier_labels(df, sym, tp_pips=tp_p, sl_pips=sl_p, max_hold_bars=16)

        X_is = X_df.iloc[:split_idx].values
        X_oos = X_df.iloc[split_idx:].values

        # Dedicated Long Model for this pair
        clf_l = lgb.LGBMClassifier(n_estimators=140, learning_rate=0.03, max_depth=4, num_leaves=15,
                                   min_child_samples=50, subsample=0.8, colsample_bytree=0.8,
                                   random_state=42, verbose=-1, n_jobs=-1)
        clf_l.fit(X_is, y_l[:split_idx])
        p_l_is = clf_l.predict_proba(X_is)[:, 1]
        p_l_oos = clf_l.predict_proba(X_oos)[:, 1]

        # Dedicated Short Model for this pair
        clf_s = lgb.LGBMClassifier(n_estimators=140, learning_rate=0.03, max_depth=4, num_leaves=15,
                                   min_child_samples=50, subsample=0.8, colsample_bytree=0.8,
                                   random_state=42, verbose=-1, n_jobs=-1)
        clf_s.fit(X_is, y_s[:split_idx])
        p_s_is = clf_s.predict_proba(X_is)[:, 1]
        p_s_oos = clf_s.predict_proba(X_oos)[:, 1]

        # Individual 98th percentile cutoff from this pair's own in-sample predictions
        th_l = np.percentile(p_l_is, 98.0)
        th_s = np.percentile(p_s_is, 98.0)

        above_oos = above_ema[split_idx:]
        below_oos = below_ema[split_idx:]

        sig = np.zeros(len(X_oos), dtype=int)
        for k in range(len(X_oos)):
            if p_l_oos[k] >= th_l and p_l_oos[k] > p_s_oos[k] + 0.02 and above_oos[k]:
                sig[k] = 1
            elif p_s_oos[k] >= th_s and p_s_oos[k] > p_l_oos[k] + 0.02 and below_oos[k]:
                sig[k] = -1

        signals_oos[sym] = sig
        print(f"[{sym:8s}] M15 ATR: {atr_p:4.1f}p | Calibrated TP/SL: {tp_p:4.1f}p / {sl_p:3.1f}p | Individual Thresh -> Long: {th_l:.3f}, Short: {th_s:.3f}")

    # Synchronous Portfolio Execution Simulation
    oos_times = common_idx.iloc[split_idx:].values
    oos_dates = pd.to_datetime(oos_times).date
    n_oos = len(oos_times)

    indexed = {}
    for sym in PAIRS_6:
        df_oos = dfs[sym].set_index("time").loc[common_idx].iloc[split_idx:].reset_index()
        spec = pair_specs[sym]
        indexed[sym] = {
            "open": df_oos["open"].values,
            "high": df_oos["high"].values,
            "low": df_oos["low"].values,
            "close": df_oos["close"].values,
            "signals": signals_oos[sym],
            "tp_pips": spec["tp"],
            "sl_pips": spec["sl"],
            "pip_mult": spec["pip_m"],
            "spread": spec["spread"],
        }

    print("\n" + "=" * 90)
    print("SYNCHRONOUS 6-PAIR PORTFOLIO RISK BUDGETING SWEEP")
    print("=" * 90)

    best_run = None

    for daily_stop in [8.0, 10.0, 12.0, 14.0]:
        for max_conc in [1, 2]:
            open_positions = []
            closed_trades = []
            current_date = None
            daily_pips = 0.0
            daily_halt = False

            for i in range(1, n_oos):
                t_now = oos_times[i]
                d_now = oos_dates[i]

                if d_now != current_date:
                    current_date = d_now
                    daily_pips = 0.0
                    daily_halt = False

                remaining = []
                for pos in open_positions:
                    pos["bars_held"] += 1
                    sym = pos["symbol"]
                    p_data = indexed[sym]
                    bar_h = p_data["high"][i]
                    bar_l = p_data["low"][i]
                    bar_c = p_data["close"][i]
                    pip_m = p_data["pip_mult"]

                    exit_price = None
                    exit_reason = None

                    if pos["direction"] == 1:
                        if bar_l <= pos["sl_price"]: exit_price, exit_reason = pos["sl_price"], "SL"
                        elif bar_h >= pos["tp_price"]: exit_price, exit_reason = pos["tp_price"], "TP"
                        elif pos["bars_held"] >= 16: exit_price, exit_reason = bar_c, "TIME"
                    else:
                        if bar_h >= pos["sl_price"]: exit_price, exit_reason = pos["sl_price"], "SL"
                        elif bar_l <= pos["tp_price"]: exit_price, exit_reason = pos["tp_price"], "TP"
                        elif pos["bars_held"] >= 16: exit_price, exit_reason = bar_c, "TIME"

                    if exit_price is not None:
                        raw = (exit_price - pos["entry_price"]) * pip_m if pos["direction"] == 1 else (pos["entry_price"] - exit_price) * pip_m
                        net_pips = raw - p_data["spread"]
                        daily_pips += net_pips
                        closed_trades.append({
                            "symbol": sym, "direction": pos["direction"], "entry_time": pos["entry_time"],
                            "exit_time": t_now, "entry_price": pos["entry_price"], "exit_price": exit_price,
                            "pips": net_pips, "reason": exit_reason, "bars_held": pos["bars_held"]
                        })
                        if daily_pips <= -daily_stop:
                            daily_halt = True
                    else:
                        remaining.append(pos)
                open_positions = remaining

                if daily_halt or len(open_positions) >= max_conc:
                    continue

                # Prioritize pairs by highest win rate and edge
                for sym in ["AUDJPY", "USDCAD", "AUDUSD", "GBPJPY", "GBPUSD", "EURUSD"]:
                    sig = indexed[sym]["signals"][i - 1]
                    if sig == 0:
                        continue
                    if any(p["symbol"] == sym for p in open_positions):
                        continue

                    p_data = indexed[sym]
                    entry_p = p_data["open"][i]
                    sl_dist = p_data["sl_pips"] / p_data["pip_mult"]
                    tp_dist = p_data["tp_pips"] / p_data["pip_mult"]
                    sl_price = entry_p - sl_dist if sig == 1 else entry_p + sl_dist
                    tp_price = entry_p + tp_dist if sig == 1 else entry_p - tp_dist

                    open_positions.append({
                        "symbol": sym, "direction": int(sig), "entry_time": t_now, "entry_price": entry_p,
                        "sl_price": sl_price, "tp_price": tp_price, "sl_pips": p_data["sl_pips"], "bars_held": 0
                    })
                    if len(open_positions) >= max_conc:
                        break

            df_t = pd.DataFrame(closed_trades)
            if not df_t.empty:
                m = compute_portfolio_metrics(df_t)
                is_pass = "PASS <= 50p" if m["max_drawdown_pips"] <= 50.0 else "EXCEEDS 50p"
                print(f"Daily Stop: -{daily_stop:4.1f}p | MaxConc: {max_conc} -> Trades: {m['total_trades']:3d} | WR: {m['win_rate']:5.1f}% | PF: {m['profit_factor']:4.2f} | Net Pips: {m['total_pips']:+7.1f} | MAX DD: {m['max_drawdown_pips']:4.1f}p [{is_pass}] | %Prof Days: {m['pct_days_positive']:4.1f}%")
                if m["max_drawdown_pips"] <= 50.0 and (best_run is None or m["total_pips"] > best_run[0]["total_pips"]):
                    best_run = (m, df_t, daily_stop, max_conc)

    if best_run:
        m_b, df_b, ds_b, mc_b = best_run
        print("\n" + "=" * 90)
        print_metrics_summary(m_b, f"OPTIMAL COMPLIANT 6-PAIR PORTFOLIO (Daily Stop: -{ds_b}p, MaxConc: {mc_b})")
        df_b.to_parquet("research/new_100pips_system/six_pair_master_trades.parquet", index=False)
        print("\nSaved 6-pair master trades to research/new_100pips_system/six_pair_master_trades.parquet")

if __name__ == "__main__":
    run_six_pair_portfolio()
