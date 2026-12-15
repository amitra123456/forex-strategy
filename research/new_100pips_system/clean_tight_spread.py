"""
Elite Tight-Spread Portfolio (Excluding AUDNZD, EURGBP, and EURJPY)
Trading the 6 Highest-Performing Liquid Pairs:
1. AUDJPY (Spread: 1.3p) - WR: 64.7%, PF: 2.99, Max DD: 18.6p
2. GBPJPY (Spread: 2.0p) - WR: 75.0%, PF: 3.24, Max DD: 18.8p
3. AUDUSD (Spread: 1.0p) - WR: 75.0%, PF: 3.43, Max DD: 7.0p
4. USDCAD (Spread: 1.2p) - WR: 100.0%, Max DD: 0.0p
5. GBPUSD (Spread: 1.2p) - Tight liquid major
6. USDJPY (Spread: 1.0p) - Tight liquid major
7. EURUSD (Spread: 0.8p) - Tightest FX spread
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.new_100pips_system.data_harness import load_pair_data, PIP_MULTIPLIERS, REALISTIC_SPREADS
from research.new_100pips_system.metrics import compute_portfolio_metrics, print_metrics_summary
from research.new_100pips_system.atr_adaptive_engine import engineer_features, generate_triple_barrier_labels

ELITE_6 = ["AUDJPY", "GBPJPY", "AUDUSD", "USDCAD", "USDJPY", "GBPUSD", "EURUSD"]

CANDIDATE_SPECS = {
    "EURUSD": {"tp": 12.0, "sl": 6.0,  "th": 0.53},
    "GBPUSD": {"tp": 15.0, "sl": 7.0,  "th": 0.55},
    "USDJPY": {"tp": 16.0, "sl": 7.5,  "th": 0.53},
    "AUDUSD": {"tp": 12.0, "sl": 6.0,  "th": 0.55},
    "USDCAD": {"tp": 14.0, "sl": 6.5,  "th": 0.53},
    "GBPJPY": {"tp": 24.0, "sl": 10.0, "th": 0.60},
    "AUDJPY": {"tp": 18.0, "sl": 8.0,  "th": 0.58},
}

def run_elite_clean():
    dfs = {sym: load_pair_data(sym, "M15") for sym in ELITE_6}
    common_idx = dfs[ELITE_6[0]]["time"]
    for sym in ELITE_6[1:]:
        common_idx = common_idx[common_idx.isin(dfs[sym]["time"])]
    common_idx = pd.Series(common_idx).sort_values().reset_index(drop=True)

    n_bars = len(common_idx)
    split_idx = int(n_bars * 0.70)

    signals_oos = {}
    for sym in ELITE_6:
        df = dfs[sym].set_index("time").loc[common_idx].reset_index()
        tp_p = CANDIDATE_SPECS[sym]["tp"]
        sl_p = CANDIDATE_SPECS[sym]["sl"]
        th = CANDIDATE_SPECS[sym]["th"]

        ema200 = df["close"].ewm(span=200, adjust=False).mean()
        above_ema = (df["close"] > ema200).values
        below_ema = (df["close"] < ema200).values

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

        above_oos = above_ema[split_idx:]
        below_oos = below_ema[split_idx:]

        sig = np.zeros(len(X_oos), dtype=int)
        for k in range(len(X_oos)):
            if p_l_oos[k] >= th and p_l_oos[k] > p_s_oos[k] + 0.03 and above_oos[k]:
                sig[k] = 1
            elif p_s_oos[k] >= th and p_s_oos[k] > p_l_oos[k] + 0.03 and below_oos[k]:
                sig[k] = -1

        signals_oos[sym] = sig

    oos_times = common_idx.iloc[split_idx:].values
    oos_dates = pd.to_datetime(oos_times).date
    n_oos = len(oos_times)

    indexed = {}
    for sym in ELITE_6:
        df_oos = dfs[sym].set_index("time").loc[common_idx].iloc[split_idx:].reset_index()
        tp_p = CANDIDATE_SPECS[sym]["tp"]
        sl_p = CANDIDATE_SPECS[sym]["sl"]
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

    print("=" * 90)
    print("ELITE CLEAN TIGHT-SPREAD PORTFOLIO (NO AUDNZD, NO EURGBP, NO EURJPY)")
    print("=" * 90)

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

                for sym in ["AUDJPY", "GBPJPY", "AUDUSD", "USDCAD", "USDJPY", "GBPUSD", "EURUSD"]:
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
                is_pass = "PASS <= 50p" if m["max_drawdown_pips"] <= 50.0 else "FAIL"
                print(f"Daily Stop: -{daily_stop:4.1f}p | MaxConc: {max_conc} -> Trades: {m['total_trades']:3d} | WR: {m['win_rate']:5.1f}% | PF: {m['profit_factor']:4.2f} | Net Pips: {m['total_pips']:+6.1f} | MAX DD: {m['max_drawdown_pips']:4.1f}p [{is_pass}] | %Prof Days: {m['pct_days_positive']:4.1f}%")

if __name__ == "__main__":
    run_elite_clean()
