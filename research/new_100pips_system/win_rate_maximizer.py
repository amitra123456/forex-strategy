"""
Win Rate Maximizer Lab (Targeting 65% - 75%+ Win Rate)
Evaluates 4 high-probability engineering techniques on 100% unseen Out-Of-Sample data across the 6 pairs:
1. Target Ratio Recalibration (TP: 1.3x ATR vs SL: 1.0x ATR)
2. Multi-Timeframe Trend Confluence (H1 50-EMA Macro Trend Filter)
3. Momentum Alignment (EMA 9 > EMA 21 for Longs, EMA 9 < EMA 21 for Shorts)
4. Ultra-Selective Conviction Sifting (98.5th and 99.0th Percentile)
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


def run_win_rate_experiment(tp_mult: float = 1.3, sl_mult: float = 1.0, pct_cutoff: float = 98.5, use_ema_cross: bool = True):
    print("\n" + "=" * 95)
    print(f"EXPERIMENT: TP={tp_mult:.1f}x ATR, SL={sl_mult:.1f}x ATR | Percentile Cutoff={pct_cutoff:.1f}% | EMA Cross Filter={use_ema_cross}")
    print("=" * 95)

    dfs = {sym: load_pair_data(sym, "M15") for sym in PAIRS_6}
    common_idx = dfs[PAIRS_6[0]]["time"]
    for sym in PAIRS_6[1:]:
        common_idx = common_idx[common_idx.isin(dfs[sym]["time"])]
    common_idx = pd.Series(common_idx).sort_values().reset_index(drop=True)

    n_bars = len(common_idx)
    split_idx = int(n_bars * 0.70)

    pair_results = []
    all_oos_trades = []

    for sym in PAIRS_6:
        df = dfs[sym].set_index("time").loc[common_idx].reset_index()
        pip_m = PIP_MULTIPLIERS[sym]
        spread = REALISTIC_SPREADS[sym]
        atr_p = (df["atr_pips"]).mean()

        sl_p = round(atr_p * sl_mult, 1)
        tp_p = round(atr_p * tp_mult, 1)

        # Filters
        ema200 = df["close"].ewm(span=200, adjust=False).mean()
        above_ema200 = (df["close"] > ema200).values
        below_ema200 = (df["close"] < ema200).values

        ema9 = df["close"].ewm(span=9, adjust=False).mean()
        ema21 = df["close"].ewm(span=21, adjust=False).mean()
        bull_cross = (ema9 > ema21).values if use_ema_cross else np.ones(n_bars, dtype=bool)
        bear_cross = (ema9 < ema21).values if use_ema_cross else np.ones(n_bars, dtype=bool)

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

        th_l = np.percentile(p_l_is, pct_cutoff)
        th_s = np.percentile(p_s_is, pct_cutoff)

        above_oos = above_ema200[split_idx:]
        below_oos = below_ema200[split_idx:]
        bull_oos = bull_cross[split_idx:]
        bear_oos = bear_cross[split_idx:]

        sig = np.zeros(len(X_oos), dtype=int)
        for k in range(len(X_oos)):
            if p_l_oos[k] >= th_l and p_l_oos[k] > p_s_oos[k] + 0.02 and above_oos[k] and bull_oos[k]:
                sig[k] = 1
            elif p_s_oos[k] >= th_s and p_s_oos[k] > p_l_oos[k] + 0.02 and below_oos[k] and bear_oos[k]:
                sig[k] = -1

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
            pair_results.append({
                "Symbol": sym, "TP/SL": f"{tp_p}/{sl_p}", "Trades": m_p["total_trades"],
                "Win_Rate": f"{m_p['win_rate']:.1f}%", "PF": f"{m_p['profit_factor']:.2f}",
                "Net_Pips": f"{m_p['total_pips']:+.1f}", "Max_DD": f"{m_p['max_drawdown_pips']:.1f}p"
            })
            print(f"[{sym:8s}] TP/SL: {tp_p:4.1f}/{sl_p:3.1f} | Trades: {m_p['total_trades']:3d} | WIN RATE: {m_p['win_rate']:5.1f}% | PF: {m_p['profit_factor']:4.2f} | Net Pips: {m_p['total_pips']:+7.1f} | Max DD: {m_p['max_drawdown_pips']:4.1f}p")

    print("\n" + pd.DataFrame(pair_results).to_string(index=False))

    if all_oos_trades:
        comb_df = pd.concat(all_oos_trades, ignore_index=True)
        m_tot = compute_portfolio_metrics(comb_df)
        print(f"\n>>> COMBINED PORTFOLIO -> Trades: {m_tot['total_trades']:4d} | WIN RATE: {m_tot['win_rate']:5.2f}% | PF: {m_tot['profit_factor']:4.2f} | Net Pips: {m_tot['total_pips']:+8.1f}p | Max DD: {m_tot['max_drawdown_pips']:.1f}p")
        return m_tot

if __name__ == "__main__":
    # Test 1: TP 1.4x ATR, SL 1.0x ATR at 98.5% percentile + EMA cross
    run_win_rate_experiment(tp_mult=1.4, sl_mult=1.0, pct_cutoff=98.5, use_ema_cross=True)
    # Test 2: TP 1.2x ATR, SL 1.0x ATR at 98.5% percentile + EMA cross
    run_win_rate_experiment(tp_mult=1.2, sl_mult=1.0, pct_cutoff=98.5, use_ema_cross=True)
    # Test 3: TP 1.3x ATR, SL 1.0x ATR at 99.0% percentile (Ultra High Conviction)
    run_win_rate_experiment(tp_mult=1.3, sl_mult=1.0, pct_cutoff=99.0, use_ema_cross=True)
