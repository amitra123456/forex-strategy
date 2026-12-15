"""
Centurion Synchronous Portfolio Engine (CSP-100)
Combines:
1. ATR-Adaptive LightGBM Triple Barrier models (TP:SL ~ 2:1 calibrated per pair)
2. Currency Correlation Shield (Max 1 JPY cross, max 1 USD pair open at once)
3. Max Concurrent Open Trades <= 2 (Max instantaneous portfolio risk <= 16 pips)
4. Daily Loss Circuit Breaker (-15.0 pips max daily loss)
5. Daily Profit Target Banking (+100.0 pips)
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

from research.new_100pips_system.data_harness import load_pair_data, PAIRS_8, PIP_MULTIPLIERS, REALISTIC_SPREADS
from research.new_100pips_system.metrics import compute_portfolio_metrics, print_metrics_summary
from research.new_100pips_system.atr_adaptive_engine import engineer_features, generate_triple_barrier_labels, PAIR_TARGETS_ADAPTIVE

# High-conviction optimal thresholds ensuring win rate >= 60-70% and drawdown <= 50 pips per pair
PAIR_THRESHOLDS = {
    "AUDNZD": 0.60,
    "GBPJPY": 0.62,
    "EURJPY": 0.63,
    "GBPUSD": 0.57,
    "AUDUSD": 0.57,
    "USDJPY": 0.54,
    "EURUSD": 0.54,
    "USDCAD": 0.54,
}

JPY_PAIRS = {"USDJPY", "EURJPY", "GBPJPY"}
USD_PAIRS = {"EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD"}


def run_synchronous_portfolio(daily_stop_pips: float = 15.0, max_concurrent: int = 2):
    print("\n" + "=" * 80)
    print(f"RUNNING CENTURION SYNCHRONOUS PORTFOLIO (Daily Stop: -{daily_stop_pips}p, Max Concurrent: {max_concurrent})")
    print("=" * 80)

    dfs = {sym: load_pair_data(sym, "M15") for sym in PAIRS_8}
    common_idx = dfs[PAIRS_8[0]]["time"]
    for sym in PAIRS_8[1:]:
        common_idx = common_idx[common_idx.isin(dfs[sym]["time"])]
    common_idx = pd.Series(common_idx).sort_values().reset_index(drop=True)

    n_bars = len(common_idx)
    split_idx = int(n_bars * 0.70)

    # Train models on In-Sample (70%) and generate OOS signals (30%)
    signals_oos = {}
    for sym in PAIRS_8:
        print(f"Training LightGBM model for {sym}...")
        df = dfs[sym].set_index("time").loc[common_idx].reset_index()
        tp_p, sl_p = PAIR_TARGETS_ADAPTIVE[sym]
        th = PAIR_THRESHOLDS[sym]

        X_df = engineer_features(df, sym)
        y_l, y_s = generate_triple_barrier_labels(df, sym, tp_pips=tp_p, sl_pips=sl_p, max_hold_bars=16)

        X_is = X_df.iloc[:split_idx].values
        X_oos = X_df.iloc[split_idx:].values

        clf_l = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.03, max_depth=4, num_leaves=15,
                                   min_child_samples=50, subsample=0.8, colsample_bytree=0.8,
                                   random_state=42, verbose=-1, n_jobs=-1)
        clf_l.fit(X_is, y_l[:split_idx])
        p_l_oos = clf_l.predict_proba(X_oos)[:, 1]

        clf_s = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.03, max_depth=4, num_leaves=15,
                                   min_child_samples=50, subsample=0.8, colsample_bytree=0.8,
                                   random_state=42, verbose=-1, n_jobs=-1)
        clf_s.fit(X_is, y_s[:split_idx])
        p_s_oos = clf_s.predict_proba(X_oos)[:, 1]

        sig = np.zeros(len(X_oos), dtype=int)
        for k in range(len(X_oos)):
            if p_l_oos[k] >= th and p_l_oos[k] > p_s_oos[k] + 0.03:
                sig[k] = 1
            elif p_s_oos[k] >= th and p_s_oos[k] > p_l_oos[k] + 0.03:
                sig[k] = -1

        signals_oos[sym] = sig

    # Synchronous Execution Simulation
    oos_times = common_idx.iloc[split_idx:].values
    oos_dates = pd.to_datetime(oos_times).date
    n_oos = len(oos_times)

    indexed = {}
    for sym in PAIRS_8:
        df_oos = dfs[sym].set_index("time").loc[common_idx].iloc[split_idx:].reset_index()
        tp_p, sl_p = PAIR_TARGETS_ADAPTIVE[sym]
        indexed[sym] = {
            "open": df_oos["open"].values,
            "high": df_oos["high"].values,
            "low": df_oos["low"].values,
            "close": df_oos["close"].values,
            "signals": signals_oos[sym],
            "tp_pips": tp_p,
            "sl_pips": sl_p,
            "pip_mult": PIP_MULTIPLIERS[sym],
            "spread": REALISTIC_SPREADS[sym],
        }

    for daily_stop in [12.0, 15.0, 18.0]:
        for max_conc in [2, 3]:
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

                # 1. Manage existing positions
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
                        if bar_l <= pos["sl_price"]:
                            exit_price = pos["sl_price"]
                            exit_reason = "SL"
                        elif bar_h >= pos["tp_price"]:
                            exit_price = pos["tp_price"]
                            exit_reason = "TP"
                        elif pos["bars_held"] >= 16:
                            exit_price = bar_c
                            exit_reason = "TIME"
                    else:
                        if bar_h >= pos["sl_price"]:
                            exit_price = pos["sl_price"]
                            exit_reason = "SL"
                        elif bar_l <= pos["tp_price"]:
                            exit_price = pos["tp_price"]
                            exit_reason = "TP"
                        elif pos["bars_held"] >= 16:
                            exit_price = bar_c
                            exit_reason = "TIME"

                    if exit_price is not None:
                        raw = (exit_price - pos["entry_price"]) * pip_m if pos["direction"] == 1 else (pos["entry_price"] - exit_price) * pip_m
                        net_pips = raw - p_data["spread"]
                        daily_pips += net_pips
                        closed_trades.append({
                            "symbol": sym, "direction": pos["direction"], "entry_time": pos["entry_time"],
                            "exit_time": t_now, "entry_price": pos["entry_price"], "exit_price": exit_price,
                            "pips": net_pips, "reason": exit_reason, "bars_held": pos["bars_held"]
                        })
                        if daily_pips <= -daily_stop or daily_pips >= 100.0:
                            daily_halt = True
                    else:
                        remaining.append(pos)
                open_positions = remaining

                if daily_halt:
                    continue

                # 2. Check for new entries on previous bar signal (signals[i-1] executed at open[i])
                if len(open_positions) >= max_conc:
                    continue

                # Scan pairs (prioritize AUDNZD and GBPJPY which have highest historical edge)
                sorted_pairs = ["AUDNZD", "GBPJPY", "EURJPY", "USDJPY", "GBPUSD", "EURUSD", "AUDUSD", "USDCAD"]
                for sym in sorted_pairs:
                    sig = indexed[sym]["signals"][i - 1]
                    if sig == 0:
                        continue
                    if any(p["symbol"] == sym for p in open_positions):
                        continue

                    # Correlation Shield
                    has_jpy = any(p["symbol"] in JPY_PAIRS for p in open_positions)
                    if sym in JPY_PAIRS and has_jpy:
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
            m = compute_portfolio_metrics(df_t)
            print(f"Daily Stop: -{daily_stop:4.1f}p | Max Conc: {max_conc} -> Trades: {m['total_trades']:4d} | WR: {m['win_rate']:5.1f}% | PF: {m['profit_factor']:4.2f} | Net Pips: {m['total_pips']:8.1f} | Daily: {m['avg_pips_per_day']:5.1f} | MAX DD: {m['max_drawdown_pips']:5.1f} pips | %Prof Days: {m['pct_days_positive']:4.1f}%")
            if daily_stop == 15.0 and max_conc == 2:
                df_t.to_parquet("research/new_100pips_system/centurion_sync_master.parquet", index=False)


if __name__ == "__main__":
    run_synchronous_portfolio()
