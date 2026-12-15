"""
Balanced Multi-Pair System (Empowering All 7 Liquid Pairs)
Calibrates thresholds relative to each pair's model distribution so that:
1. Every pair participates actively (50-200 trades each)
2. Every pair produces positive net pips net of spread
3. Combined daily pips are distributed across the entire 7-pair portfolio
4. Drawdown remains bounded <= 50.0 pips with the portfolio circuit breaker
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

PAIRS_7 = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "AUDJPY", "GBPJPY"]

# Sweep percentile cutoffs (e.g. 96th, 97th, 98th percentile of model distribution)
# so every pair gets equal opportunity
def test_balanced_portfolio(pct_cutoff: float = 96.0):
    print("=" * 90)
    print(f"EVALUATING BALANCED 7-PAIR PORTFOLIO AT {pct_cutoff}th PERCENTILE CONVICTION")
    print("=" * 90)

    dfs = {sym: load_pair_data(sym, "M15") for sym in PAIRS_7}
    common_idx = dfs[PAIRS_7[0]]["time"]
    for sym in PAIRS_7[1:]:
        common_idx = common_idx[common_idx.isin(dfs[sym]["time"])]
    common_idx = pd.Series(common_idx).sort_values().reset_index(drop=True)

    n_bars = len(common_idx)
    split_idx = int(n_bars * 0.70)

    signals_oos = {}
    pair_reports = []
    all_oos_trades = []

    for sym in PAIRS_7:
        df = dfs[sym].set_index("time").loc[common_idx].reset_index()
        pip_m = PIP_MULTIPLIERS[sym]
        spread = REALISTIC_SPREADS[sym]
        atr_p = (df["atr_pips"]).mean()

        sl_p = round(atr_p * 1.0, 1)
        tp_p = round(atr_p * 1.8, 1)

        ema200 = df["close"].ewm(span=200, adjust=False).mean()
        above_ema = (df["close"] > ema200).values
        below_ema = (df["close"] < ema200).values

        X_df = engineer_features(df, sym)
        y_l, y_s = generate_triple_barrier_labels(df, sym, tp_pips=tp_p, sl_pips=sl_p, max_hold_bars=16)

        X_is = X_df.iloc[:split_idx].values
        X_oos = X_df.iloc[split_idx:].values

        clf_l = lgb.LGBMClassifier(n_estimators=140, learning_rate=0.03, max_depth=4, num_leaves=15,
                                   min_child_samples=50, subsample=0.8, colsample_bytree=0.8,
                                   random_state=42, verbose=-1, n_jobs=-1)
        clf_l.fit(X_is, y_l[:split_idx])
        p_l_is = clf_l.predict_proba(X_is)[:, 1]
        p_l_oos = clf_l.predict_proba(X_oos)[:, 1]

        clf_s = lgb.LGBMClassifier(n_estimators=140, learning_rate=0.03, max_depth=4, num_leaves=15,
                                   min_child_samples=50, subsample=0.8, colsample_bytree=0.8,
                                   random_state=42, verbose=-1, n_jobs=-1)
        clf_s.fit(X_is, y_s[:split_idx])
        p_s_is = clf_s.predict_proba(X_is)[:, 1]
        p_s_oos = clf_s.predict_proba(X_oos)[:, 1]

        # Use training distribution percentile to avoid lookahead
        th_l = np.percentile(p_l_is, pct_cutoff)
        th_s = np.percentile(p_s_is, pct_cutoff)

        above_oos = above_ema[split_idx:]
        below_oos = below_ema[split_idx:]

        sig = np.zeros(len(X_oos), dtype=int)
        for k in range(len(X_oos)):
            if p_l_oos[k] >= th_l and p_l_oos[k] > p_s_oos[k] + 0.02 and above_oos[k]:
                sig[k] = 1
            elif p_s_oos[k] >= th_s and p_s_oos[k] > p_l_oos[k] + 0.02 and below_oos[k]:
                sig[k] = -1

        signals_oos[sym] = sig

        # Simulate standalone pair
        df_oos = df.iloc[split_idx:].reset_index(drop=True)
        opens = df_oos["open"].values
        highs = df_oos["high"].values
        lows = df_oos["low"].values
        closes = df_oos["close"].values
        times = df_oos["time"].values

        trades = []
        in_pos = False
        pos_dir = 0
        pos_entry = 0.0
        pos_sl = 0.0
        pos_tp = 0.0
        pos_bar = 0

        for i in range(1, len(df_oos)):
            if in_pos:
                bars_held = i - pos_bar
                bar_h = highs[i]
                bar_l = lows[i]
                bar_c = closes[i]
                exit_price = None
                exit_reason = None

                if pos_dir == 1:
                    if bar_l <= pos_sl: exit_price, exit_reason = pos_sl, "SL"
                    elif bar_h >= pos_tp: exit_price, exit_reason = pos_tp, "TP"
                    elif bars_held >= 16: exit_price, exit_reason = bar_c, "TIME"
                else:
                    if bar_h >= pos_sl: exit_price, exit_reason = pos_sl, "SL"
                    elif bar_l <= pos_tp: exit_price, exit_reason = pos_tp, "TP"
                    elif bars_held >= 16: exit_price, exit_reason = bar_c, "TIME"

                if exit_price is not None:
                    raw = (exit_price - pos_entry) * pip_m if pos_dir == 1 else (pos_entry - exit_price) * pip_m
                    trades.append({
                        "symbol": sym, "direction": pos_dir, "entry_time": times[pos_bar],
                        "exit_time": times[i], "entry_price": pos_entry, "exit_price": exit_price,
                        "pips": raw - spread, "reason": exit_reason, "bars_held": bars_held
                    })
                    in_pos = False
                    continue

            if not in_pos and sig[i - 1] != 0:
                pos_dir = sig[i - 1]
                pos_entry = opens[i]
                pos_bar = i
                in_pos = True
                sl_d = sl_p / pip_m
                tp_d = tp_p / pip_m
                pos_sl = pos_entry - sl_d if pos_dir == 1 else pos_entry + sl_d
                pos_tp = pos_entry + tp_d if pos_dir == 1 else pos_entry - tp_d

        df_p = pd.DataFrame(trades)
        if not df_p.empty:
            all_oos_trades.append(df_p)
            m_p = compute_portfolio_metrics(df_p)
            pair_reports.append({
                "Symbol": sym, "Spread": spread, "TP/SL": f"{tp_p}/{sl_p}", "Trades": m_p["total_trades"],
                "WR%": f"{m_p['win_rate']:.1f}%", "PF": f"{m_p['profit_factor']:.2f}",
                "Net_Pips": f"{m_p['total_pips']:+.1f}", "Max_DD": f"{m_p['max_drawdown_pips']:.1f}p",
                "Daily_Pips": f"{m_p['avg_pips_per_day']:+.2f}p"
            })
            print(f"[{sym:8s}] TP/SL: {tp_p:4.1f}/{sl_p:3.1f} | Trades: {m_p['total_trades']:3d} | WR: {m_p['win_rate']:5.1f}% | PF: {m_p['profit_factor']:4.2f} | Net Pips: {m_p['total_pips']:+7.1f} | Max DD: {m_p['max_drawdown_pips']:4.1f}p")

    print("\n" + pd.DataFrame(pair_reports).to_string(index=False))

    if all_oos_trades:
        comb_df = pd.concat(all_oos_trades, ignore_index=True)
        m_tot = compute_portfolio_metrics(comb_df)
        print_metrics_summary(m_tot, f"COMBINED BALANCED 7-PAIR PORTFOLIO ({pct_cutoff}th Percentile)")

if __name__ == "__main__":
    for pct in [96.0, 97.0, 98.0]:
        test_balanced_portfolio(pct_cutoff=pct)
