"""
Macro-Trend Filtered Adaptive System
Tests the hypothesis:
Adding a 200-EMA Regime Filter (Long only above 200 EMA, Short only below 200 EMA)
blocks counter-trend exhaustion traps and eliminates the 84-pip EURJPY drawdown episode.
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

PAIR_THRESHOLDS = {
    "AUDNZD": 0.58,
    "GBPJPY": 0.60,
    "EURJPY": 0.60,
    "GBPUSD": 0.55,
    "AUDUSD": 0.55,
    "USDJPY": 0.54,
    "EURUSD": 0.54,
    "USDCAD": 0.54,
}


def test_trend_filtered_engine():
    print("\n" + "=" * 80)
    print("EVALUATING 200-EMA MACRO REGIME FILTER ON 100% UNSEEN OUT-OF-SAMPLE")
    print("=" * 80)

    dfs = {sym: load_pair_data(sym, "M15") for sym in PAIRS_8}
    common_idx = dfs[PAIRS_8[0]]["time"]
    for sym in PAIRS_8[1:]:
        common_idx = common_idx[common_idx.isin(dfs[sym]["time"])]
    common_idx = pd.Series(common_idx).sort_values().reset_index(drop=True)

    n_bars = len(common_idx)
    split_idx = int(n_bars * 0.70)

    all_oos_trades = []
    
    for sym in PAIRS_8:
        tp_p, sl_p = PAIR_TARGETS_ADAPTIVE[sym]
        th = PAIR_THRESHOLDS[sym]
        df = dfs[sym].set_index("time").loc[common_idx].reset_index()

        # Compute 200 EMA on close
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

        # Generate signals strictly aligned with the 200 EMA
        df_oos = df.iloc[split_idx:].reset_index(drop=True)
        above_oos = above_ema[split_idx:]
        below_oos = below_ema[split_idx:]
        
        pip_m = PIP_MULTIPLIERS[sym]
        spread = REALISTIC_SPREADS[sym]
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

            if not in_pos:
                sig_k = i - 1
                p_l = p_l_oos[sig_k]
                p_s = p_s_oos[sig_k]
                
                sig = 0
                # Long ONLY if above 200 EMA
                if p_l >= th and p_l > p_s + 0.03 and above_oos[sig_k]:
                    sig = 1
                # Short ONLY if below 200 EMA
                elif p_s >= th and p_s > p_l + 0.03 and below_oos[sig_k]:
                    sig = -1

                if sig != 0:
                    pos_dir = sig
                    pos_entry = opens[i]
                    pos_bar = i
                    in_pos = True
                    sl_dist = sl_p / pip_m
                    tp_dist = tp_p / pip_m
                    pos_sl = pos_entry - sl_dist if pos_dir == 1 else pos_entry + sl_dist
                    pos_tp = pos_entry + tp_dist if pos_dir == 1 else pos_entry - tp_dist

        df_t = pd.DataFrame(trades)
        if not df_t.empty:
            all_oos_trades.append(df_t)
            m = compute_portfolio_metrics(df_t)
            is_pass = "PASS <= 50p" if m["max_drawdown_pips"] <= 50.0 else "EXCEEDS 50p"
            print(f"[{sym:8s}] Trades: {m['total_trades']:4d} | WR: {m['win_rate']:5.1f}% | PF: {m['profit_factor']:4.2f} | Pips: {m['total_pips']:7.1f} | Max DD: {m['max_drawdown_pips']:5.1f} pips [{is_pass}]")
            
    if all_oos_trades:
        comb_df = pd.concat(all_oos_trades, ignore_index=True)
        m_tot = compute_portfolio_metrics(comb_df)
        print_metrics_summary(m_tot, "TREND-FILTERED PORTFOLIO OUT-OF-SAMPLE TOTAL")
        comb_df.to_parquet("research/new_100pips_system/trend_filtered_trades.parquet", index=False)


if __name__ == "__main__":
    test_trend_filtered_engine()
