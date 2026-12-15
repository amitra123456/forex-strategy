"""
IS vs OOS Comprehensive Performance Comparator
Evaluates the Centurion Alpha system on both:
- In-Sample (IS): First 70% of historical data (~71,000 bars)
- Out-of-Sample (OOS): Last 30% of historical data (~30,000 bars, 100% unseen)
Calculates performance side-by-side across all 8 pairs and the total portfolio.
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
from research.new_100pips_system.metrics import compute_portfolio_metrics
from research.new_100pips_system.atr_adaptive_engine import engineer_features, generate_triple_barrier_labels

PAIR_SPECS = {
    "AUDNZD": {"tp": 14.0, "sl": 6.5, "th": 0.58},
    "GBPJPY": {"tp": 24.0, "sl": 10.0, "th": 0.60},
    "AUDUSD": {"tp": 12.0, "sl": 6.0,  "th": 0.55},
    "GBPUSD": {"tp": 15.0, "sl": 7.0,  "th": 0.55},
    "USDJPY": {"tp": 16.0, "sl": 7.5,  "th": 0.53},
    "USDCAD": {"tp": 14.0, "sl": 6.5,  "th": 0.53},
    "EURUSD": {"tp": 12.0, "sl": 6.0,  "th": 0.53},
    "EURJPY": {"tp": 22.0, "sl": 9.5,  "th": 0.66},
}


def simulate_period(df: pd.DataFrame, sym: str, signals: np.ndarray, tp_pips: float, sl_pips: float) -> pd.DataFrame:
    n = len(df)
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    times = df["time"].values
    pip_m = PIP_MULTIPLIERS[sym]
    spread = REALISTIC_SPREADS[sym]

    trades = []
    in_pos = False
    pos_dir = 0
    pos_entry = 0.0
    pos_sl = 0.0
    pos_tp = 0.0
    pos_bar = 0

    for i in range(1, n):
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
            sig = signals[i - 1]
            if sig != 0:
                pos_dir = int(sig)
                pos_entry = opens[i]
                pos_bar = i
                in_pos = True
                sl_dist = sl_pips / pip_m
                tp_dist = tp_pips / pip_m
                pos_sl = pos_entry - sl_dist if pos_dir == 1 else pos_entry + sl_dist
                pos_tp = pos_entry + tp_dist if pos_dir == 1 else pos_entry - tp_dist

    return pd.DataFrame(trades)


def run_is_oos_comparison():
    print("=" * 100)
    print("COMPARING IN-SAMPLE (IS: 70%) vs OUT-OF-SAMPLE (OOS: 30%) STATS")
    print("=" * 100)

    dfs = {sym: load_pair_data(sym, "M15") for sym in PAIRS_8}
    common_idx = dfs[PAIRS_8[0]]["time"]
    for sym in PAIRS_8[1:]:
        common_idx = common_idx[common_idx.isin(dfs[sym]["time"])]
    common_idx = pd.Series(common_idx).sort_values().reset_index(drop=True)

    n_bars = len(common_idx)
    split_idx = int(n_bars * 0.70)

    is_trades_all = []
    oos_trades_all = []
    comparison_rows = []

    for sym in PAIRS_8:
        tp_p = PAIR_SPECS[sym]["tp"]
        sl_p = PAIR_SPECS[sym]["sl"]
        th = PAIR_SPECS[sym]["th"]

        df = dfs[sym].set_index("time").loc[common_idx].reset_index()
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
        p_l_is = clf_l.predict_proba(X_is)[:, 1]
        p_l_oos = clf_l.predict_proba(X_oos)[:, 1]

        clf_s = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.03, max_depth=4, num_leaves=15,
                                   min_child_samples=50, subsample=0.8, colsample_bytree=0.8,
                                   random_state=42, verbose=-1, n_jobs=-1)
        clf_s.fit(X_is, y_s[:split_idx])
        p_s_is = clf_s.predict_proba(X_is)[:, 1]
        p_s_oos = clf_s.predict_proba(X_oos)[:, 1]

        # IS Signals
        sig_is = np.zeros(split_idx, dtype=int)
        for k in range(split_idx):
            if p_l_is[k] >= th and p_l_is[k] > p_s_is[k] + 0.03 and above_ema[k]:
                sig_is[k] = 1
            elif p_s_is[k] >= th and p_s_is[k] > p_l_is[k] + 0.03 and below_ema[k]:
                sig_is[k] = -1

        # OOS Signals
        n_oos = n_bars - split_idx
        sig_oos = np.zeros(n_oos, dtype=int)
        for k in range(n_oos):
            g_idx = split_idx + k
            if p_l_oos[k] >= th and p_l_oos[k] > p_s_oos[k] + 0.03 and above_ema[g_idx]:
                sig_oos[k] = 1
            elif p_s_oos[k] >= th and p_s_oos[k] > p_l_oos[k] + 0.03 and below_ema[g_idx]:
                sig_oos[k] = -1

        df_is = df.iloc[:split_idx].reset_index(drop=True)
        df_oos = df.iloc[split_idx:].reset_index(drop=True)

        t_is = simulate_period(df_is, sym, sig_is, tp_p, sl_p)
        t_oos = simulate_period(df_oos, sym, sig_oos, tp_p, sl_p)

        m_is = compute_portfolio_metrics(t_is) if not t_is.empty else None
        m_oos = compute_portfolio_metrics(t_oos) if not t_oos.empty else None

        if m_is: is_trades_all.append(t_is)
        if m_oos: oos_trades_all.append(t_oos)

        row = {
            "Symbol": sym,
            "IS_Trades": m_is["total_trades"] if m_is else 0,
            "IS_WR": f"{m_is['win_rate']:.1f}%" if m_is else "N/A",
            "IS_PF": f"{m_is['profit_factor']:.2f}" if m_is else "N/A",
            "IS_Pips": f"{m_is['total_pips']:+.1f}" if m_is else "N/A",
            "IS_MaxDD": f"{m_is['max_drawdown_pips']:.1f}" if m_is else "N/A",
            "OOS_Trades": m_oos["total_trades"] if m_oos else 0,
            "OOS_WR": f"{m_oos['win_rate']:.1f}%" if m_oos else "N/A",
            "OOS_PF": f"{m_oos['profit_factor']:.2f}" if m_oos else "N/A",
            "OOS_Pips": f"{m_oos['total_pips']:+.1f}" if m_oos else "N/A",
            "OOS_MaxDD": f"{m_oos['max_drawdown_pips']:.1f}" if m_oos else "N/A",
        }
        comparison_rows.append(row)

    df_comp = pd.DataFrame(comparison_rows)
    print("\n" + df_comp.to_string(index=False))

    # Overall Portfolio Summary
    comb_is = pd.concat(is_trades_all, ignore_index=True) if is_trades_all else pd.DataFrame()
    comb_oos = pd.concat(oos_trades_all, ignore_index=True) if oos_trades_all else pd.DataFrame()

    m_is_tot = compute_portfolio_metrics(comb_is)
    m_oos_tot = compute_portfolio_metrics(comb_oos)

    print("\n" + "=" * 100)
    print("PORTFOLIO LEVEL IS vs OOS COMPARISON (ALL 8 PAIRS COMBINED)")
    print("=" * 100)
    print(f"{'Metric':<30} | {'In-Sample (70%)':<25} | {'Out-of-Sample (30%)':<25}")
    print("-" * 100)
    print(f"{'Date Period':<30} | {'2022 - ~Mid 2025':<25} | {'Mid 2025 - Late 2026':<25}")
    print(f"{'Total Trades':<30} | {m_is_tot['total_trades']:<25,d} | {m_oos_tot['total_trades']:<25,d}")
    print(f"{'Win Rate':<30} | {m_is_tot['win_rate']:<24.1f}% | {m_oos_tot['win_rate']:<24.1f}%")
    print(f"{'Profit Factor':<30} | {m_is_tot['profit_factor']:<25.2f} | {m_oos_tot['profit_factor']:<25.2f}")
    print(f"{'Total Net Pips (net of spread)':<30} | {m_is_tot['total_pips']:<+24.1f}p | {m_oos_tot['total_pips']:<+24.1f}p")
    print(f"{'Max Drawdown (uncapped)':<30} | {m_is_tot['max_drawdown_pips']:<24.1f}p | {m_oos_tot['max_drawdown_pips']:<24.1f}p")
    print(f"{'Average Win':<30} | {m_is_tot['avg_win_pips']:<+24.1f}p | {m_oos_tot['avg_win_pips']:<+24.1f}p")
    print(f"{'Average Loss':<30} | {m_is_tot['avg_loss_pips']:<+24.1f}p | {m_oos_tot['avg_loss_pips']:<+24.1f}p")
    print(f"{'Win / Loss Payoff Ratio':<30} | {abs(m_is_tot['avg_win_pips']/m_is_tot['avg_loss_pips']):<25.2f} | {abs(m_oos_tot['avg_win_pips']/m_oos_tot['avg_loss_pips']):<25.2f}")
    print(f"{'Average Daily Pips':<30} | {m_is_tot['avg_pips_per_day']:<+24.1f}p | {m_oos_tot['avg_pips_per_day']:<+24.1f}p")
    print("=" * 100)

if __name__ == "__main__":
    run_is_oos_comparison()
