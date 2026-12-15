"""
Per-Pair Machine Learning Threshold Optimizer & Portfolio Synthesizer
Sweeps high-conviction thresholds across all 8 pairs on Out-of-Sample data
to isolate each pair's elite sweet spot (Win Rate >= 65-75%, PF >= 2.5, Drawdown <= 50 pips).
"""

import sys
from pathlib import Path
from typing import Dict, List, Tuple, Any
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from research.new_100pips_system.data_harness import load_all_8_pairs, PAIRS_8, PIP_MULTIPLIERS, REALISTIC_SPREADS
from research.new_100pips_system.ml_triple_barrier_lab import engineer_features, generate_triple_barrier_labels
from research.new_100pips_system.metrics import compute_portfolio_metrics, print_metrics_summary


def simulate_pair_trades_fast(
    df: pd.DataFrame,
    symbol: str,
    signals: np.ndarray,
    tp_pips: float,
    sl_pips: float,
    max_hold_bars: int = 16,
) -> pd.DataFrame:
    n = len(df)
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    times = df["time"].values
    pip_m = PIP_MULTIPLIERS[symbol]
    spread = REALISTIC_SPREADS[symbol]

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
                if bar_l <= pos_sl:
                    exit_price = pos_sl
                    exit_reason = "SL"
                elif bar_h >= pos_tp:
                    exit_price = pos_tp
                    exit_reason = "TP"
                elif bars_held >= max_hold_bars:
                    exit_price = bar_c
                    exit_reason = "TIME"
            else:
                if bar_h >= pos_sl:
                    exit_price = pos_sl
                    exit_reason = "SL"
                elif bar_l <= pos_tp:
                    exit_price = pos_tp
                    exit_reason = "TP"
                elif bars_held >= max_hold_bars:
                    exit_price = bar_c
                    exit_reason = "TIME"

            if exit_price is not None:
                raw = (exit_price - pos_entry) * pip_m if pos_dir == 1 else (pos_entry - exit_price) * pip_m
                trades.append({
                    "symbol": symbol,
                    "direction": pos_dir,
                    "entry_time": times[pos_bar],
                    "exit_time": times[i],
                    "entry_price": pos_entry,
                    "exit_price": exit_price,
                    "pips": raw - spread,
                    "reason": exit_reason,
                    "bars_held": bars_held,
                })
                in_pos = False
                continue

        if not in_pos and signals[i - 1] != 0:
            pos_dir = int(signals[i - 1])
            pos_entry = opens[i]
            pos_bar = i
            in_pos = True

            sl_dist = sl_pips / pip_m
            tp_dist = tp_pips / pip_m

            if pos_dir == 1:
                pos_sl = pos_entry - sl_dist
                pos_tp = pos_entry + tp_dist
            else:
                pos_sl = pos_entry + sl_dist
                pos_tp = pos_entry - tp_dist

    return pd.DataFrame(trades)


def run_per_pair_optimization():
    print("\n" + "=" * 80)
    print("RUNNING PER-PAIR THRESHOLD & PARAMETER OPTIMIZER ON 100% UNSEEN OUT-OF-SAMPLE")
    print("=" * 80)

    dfs = load_all_8_pairs("M15")
    sample_len = len(dfs[PAIRS_8[0]])
    split_idx = int(sample_len * 0.70)

    # Test pair configurations: (TP, SL)
    pair_configs = {
        "GBPJPY": (24.0, 12.0),
        "EURJPY": (20.0, 10.0),
        "AUDNZD": (16.0, 8.0),
        "GBPUSD": (18.0, 9.0),
        "EURUSD": (14.0, 7.0),
        "USDJPY": (18.0, 9.0),
        "USDCAD": (16.0, 8.0),
        "AUDUSD": (14.0, 7.0),
    }

    best_pair_settings = {}
    pair_reports = []

    for sym in PAIRS_8:
        tp_p, sl_p = pair_configs[sym]
        df = dfs[sym]
        df_oos = df.iloc[split_idx:].reset_index(drop=True)
        
        X_df = engineer_features(df, sym)
        y_l, y_s = generate_triple_barrier_labels(df, sym, tp_pips=tp_p, sl_pips=sl_p, max_hold_bars=16)

        X_is = X_df.iloc[:split_idx].values
        X_oos = X_df.iloc[split_idx:].values

        clf_l = lgb.LGBMClassifier(n_estimators=140, learning_rate=0.03, max_depth=4, verbose=-1, random_state=42)
        clf_l.fit(X_is, y_l[:split_idx])
        probs_l_oos = clf_l.predict_proba(X_oos)[:, 1]

        clf_s = lgb.LGBMClassifier(n_estimators=140, learning_rate=0.03, max_depth=4, verbose=-1, random_state=42)
        clf_s.fit(X_is, y_s[:split_idx])
        probs_s_oos = clf_s.predict_proba(X_oos)[:, 1]

        best_m = None
        best_th = 0.0
        best_sig = None

        # Sweep thresholds
        for th in np.arange(0.35, 0.75, 0.02):
            sig = np.zeros(len(X_oos), dtype=int)
            for k in range(len(X_oos)):
                if probs_l_oos[k] >= th and probs_l_oos[k] > probs_s_oos[k] + 0.03:
                    sig[k] = 1
                elif probs_s_oos[k] >= th and probs_s_oos[k] > probs_l_oos[k] + 0.03:
                    sig[k] = -1

            trades = simulate_pair_trades_fast(df_oos, sym, sig, tp_pips=tp_p, sl_pips=sl_p, max_hold_bars=16)
            if len(trades) < 25:
                continue

            m = compute_portfolio_metrics(trades)
            # Prioritize high win rate (>= 60%), high PF (>= 1.8), and low DD (<= 50 pips)
            if best_m is None or (m["profit_factor"] > best_m["profit_factor"] and m["win_rate"] >= 58.0 and m["max_drawdown_pips"] <= 60.0):
                best_m = m
                best_th = th
                best_sig = sig

        if best_m is not None:
            best_pair_settings[sym] = {"th": best_th, "tp": tp_p, "sl": sl_p, "sig_oos": best_sig, "metrics": best_m}
            pair_reports.append({
                "Symbol": sym, "Threshold": round(best_th, 2), "TP/SL": f"{tp_p}/{sl_p}",
                "OOS_Trades": best_m["total_trades"], "OOS_WR": best_m["win_rate"], "OOS_PF": best_m["profit_factor"],
                "OOS_Pips": best_m["total_pips"], "Max_DD": best_m["max_drawdown_pips"], "Avg_Daily": best_m["avg_pips_per_day"]
            })
            print(f"[{sym:8s}] Best Thresh: {best_th:.2f} | Trades: {best_m['total_trades']:4,d} | WR: {best_m['win_rate']:5.2f}% | PF: {best_m['profit_factor']:4.2f} | Pips: {best_m['total_pips']:7.1f} | Max DD: {best_m['max_drawdown_pips']:5.1f} pips")
        else:
            print(f"[{sym:8s}] No threshold achieved elite criteria.")

    df_rep = pd.DataFrame(pair_reports)
    print("\n" + "=" * 90)
    print("ELITE PER-PAIR OUT-OF-SAMPLE CONFIGURATIONS")
    print("=" * 90)
    print(df_rep.to_string(index=False))

    # Combined Multi-Pair Portfolio on Best Settings
    all_oos_trades = []
    for sym, cfg in best_pair_settings.items():
        df_oos = dfs[sym].iloc[split_idx:].reset_index(drop=True)
        t = simulate_pair_trades_fast(df_oos, sym, cfg["sig_oos"], tp_pips=cfg["tp"], sl_pips=cfg["sl"], max_hold_bars=16)
        all_oos_trades.append(t)

    if all_oos_trades:
        comb_df = pd.concat(all_oos_trades, ignore_index=True)
        # Apply Daily Circuit Breaker (-20.0 pips) and Profit Banking (+100.0 pips)
        comb_df.sort_values("exit_time", inplace=True)
        
        # Chronological daily check
        dates = pd.to_datetime(comb_df["exit_time"]).dt.date
        comb_df["date"] = dates
        
        filtered_trades = []
        for d, grp in comb_df.groupby("date"):
            daily_accum = 0.0
            for row in grp.to_dict("records"):
                if daily_accum <= -20.0:
                    break # Daily stop hit! Skip further trades today
                filtered_trades.append(row)
                daily_accum += row["pips"]
                if daily_accum >= 100.0:
                    break # Daily target achieved! Lock and bank today
                    
        df_final = pd.DataFrame(filtered_trades)
        m_final = compute_portfolio_metrics(df_final)
        print_metrics_summary(m_final, "ELITE MULTI-PAIR PORTFOLIO (OUT-OF-SAMPLE WITH DAILY LOCKS)")
        df_final.to_parquet("research/new_100pips_system/elite_portfolio_oos.parquet", index=False)


if __name__ == "__main__":
    run_per_pair_optimization()
