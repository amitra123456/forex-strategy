"""
Comprehensive Failure Analysis & Autopsy of Losing Trades in System E (ANT_FOREX Research)
Analyzes the ~30% losing trades across:
1. Exit Mechanisms (Stop-Loss vs. Max-Hold vs. Early Conviction Exit)
2. Directional Asymmetry (Long vs. Short loss breakdown)
3. Diurnal / Session Clustering (Hour of day, Session windows, Day of week)
4. Volatility & Macro Regimes (ATR expansion, Squeeze, High vs Low Volatility)
5. Microstructure Overextension & Rejection (Wick sizes, Body ratios, RSI-2, BB %B)
6. Cross-Asset Divergence Traps (AUD/NZD, DXY flows, Commodity momentum)
"""

import sys
import os
from pathlib import Path
from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from research.audusd_alpha_redesign.features import load_audusd_m15, build_audusd_features
from research.audusd_alpha_redesign.labeling import compute_triple_barrier_labels
from research.audusd_alpha_redesign.model_trainer import compute_sample_weights, train_lgbm_model, predict_probabilities


def simulate_precision_trading_detailed(
    df: pd.DataFrame,
    probs: np.ndarray,
    long_thresh: float = 0.70,
    short_thresh: float = 0.30,
    tp_atr_mult: float = 2.5,
    sl_atr_mult: float = 1.5,
    max_hold_bars: int = 16,
    spread_pips: float = 1.0,
    lot_size: float = 0.20,
    session_mode: str = "All",
    use_pullback_filter: bool = True,
    use_conviction_exit: bool = True,
    conviction_exit_thresh: float = 0.48
) -> pd.DataFrame:
    n = len(df)
    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    open_p = df["open"].values
    times = pd.to_datetime(df["time"], utc=True)
    hours = times.dt.hour.values
    minutes = times.dt.minute.values

    atr = df["atr_14"].values if "atr_14" in df.columns else np.full(n, 0.0010)
    pip_mult = 10000.0
    spread_price = spread_pips / pip_mult
    dollar_per_pip = 10.0 * lot_size

    rsi2 = df["rsi_2"].values if "rsi_2" in df.columns else np.full(n, 50.0)
    bb_pct_b = df["bb_pct_b"].values if "bb_pct_b" in df.columns else np.full(n, 0.5)

    # Position tracking
    in_pos = False
    pos_dir = 0
    pos_entry = 0.0
    pos_tp = 0.0
    pos_sl = 0.0
    pos_bar = 0

    trades = []

    for i in range(1, n - 1):
        c_now = close[i]
        h_now = high[i]
        l_now = low[i]
        cur_atr = max(atr[i], 0.0004)

        if in_pos:
            bars_held = i - pos_bar
            closed = False
            exit_p = 0.0
            reason = ""

            if pos_dir == 1:
                # Early conviction exit
                if use_conviction_exit and bars_held >= 2:
                    if probs[i] < conviction_exit_thresh:
                        exit_p = c_now
                        closed = True
                        reason = "Early Conviction Flip"

                if not closed:
                    if l_now <= pos_sl:
                        exit_p = pos_sl
                        closed = True
                        reason = "Stop-Loss Hit"
                    elif h_now >= pos_tp:
                        exit_p = pos_tp
                        closed = True
                        reason = "Take-Profit Hit"
                    elif bars_held >= max_hold_bars:
                        exit_p = c_now
                        closed = True
                        reason = "Max-Hold Time Expiry"

                if closed:
                    pnl_pips = (exit_p - pos_entry) * pip_mult - spread_pips
                    trades.append({
                        "entry_idx": pos_bar,
                        "exit_idx": i,
                        "entry_time": times[pos_bar],
                        "exit_time": times[i],
                        "direction": "BUY",
                        "dir_val": 1,
                        "entry_price": pos_entry,
                        "exit_price": exit_p,
                        "bars_held": bars_held,
                        "pnl_pips": pnl_pips,
                        "pnl_dollar": pnl_pips * dollar_per_pip,
                        "is_win": pnl_pips > 0,
                        "exit_reason": reason,
                        "prob_at_entry": probs[pos_bar],
                        "atr_at_entry": atr[pos_bar] * pip_mult,
                        "hour": hours[pos_bar],
                        "day_of_week": times[pos_bar].day_name(),
                        "rsi2_at_entry": rsi2[pos_bar],
                        "bb_pct_b_at_entry": bb_pct_b[pos_bar],
                        "atr_expansion_entry": df["atr_expansion"].values[pos_bar] if "atr_expansion" in df.columns else 1.0,
                        "is_squeeze_entry": df["is_squeeze"].values[pos_bar] if "is_squeeze" in df.columns else 0.0,
                        "aud_nzd_div_entry": df["aud_nzd_divergence_12"].values[pos_bar] if "aud_nzd_divergence_12" in df.columns else 0.0,
                        "aud_vs_dxy_flow_entry": df["aud_vs_dxy_flow"].values[pos_bar] if "aud_vs_dxy_flow" in df.columns else 0.0,
                        "candle_body_ratio_entry": df["candle_body_ratio"].values[pos_bar] if "candle_body_ratio" in df.columns else 0.5,
                        "candle_upper_wick_entry": df["candle_upper_wick"].values[pos_bar] if "candle_upper_wick" in df.columns else 0.2,
                        "candle_lower_wick_entry": df["candle_lower_wick"].values[pos_bar] if "candle_lower_wick" in df.columns else 0.2,
                        "dist_ema200_entry": df["dist_ema200_atr"].values[pos_bar] if "dist_ema200_atr" in df.columns else 0.0,
                        "copper_mom_entry": df["copper_ret_1d"].values[pos_bar] if "copper_ret_1d" in df.columns else 0.0,
                    })
                    in_pos = False

            elif pos_dir == -1:
                # Early conviction exit
                if use_conviction_exit and bars_held >= 2:
                    if probs[i] > (1.0 - conviction_exit_thresh):
                        exit_p = c_now
                        closed = True
                        reason = "Early Conviction Flip"

                if not closed:
                    if h_now >= pos_sl:
                        exit_p = pos_sl
                        closed = True
                        reason = "Stop-Loss Hit"
                    elif l_now <= pos_tp:
                        exit_p = pos_tp
                        closed = True
                        reason = "Take-Profit Hit"
                    elif bars_held >= max_hold_bars:
                        exit_p = c_now
                        closed = True
                        reason = "Max-Hold Time Expiry"

                if closed:
                    pnl_pips = (pos_entry - exit_p) * pip_mult - spread_pips
                    trades.append({
                        "entry_idx": pos_bar,
                        "exit_idx": i,
                        "entry_time": times[pos_bar],
                        "exit_time": times[i],
                        "direction": "SELL",
                        "dir_val": -1,
                        "entry_price": pos_entry,
                        "exit_price": exit_p,
                        "bars_held": bars_held,
                        "pnl_pips": pnl_pips,
                        "pnl_dollar": pnl_pips * dollar_per_pip,
                        "is_win": pnl_pips > 0,
                        "exit_reason": reason,
                        "prob_at_entry": probs[pos_bar],
                        "atr_at_entry": atr[pos_bar] * pip_mult,
                        "hour": hours[pos_bar],
                        "day_of_week": times[pos_bar].day_name(),
                        "rsi2_at_entry": rsi2[pos_bar],
                        "bb_pct_b_at_entry": bb_pct_b[pos_bar],
                        "atr_expansion_entry": df["atr_expansion"].values[pos_bar] if "atr_expansion" in df.columns else 1.0,
                        "is_squeeze_entry": df["is_squeeze"].values[pos_bar] if "is_squeeze" in df.columns else 0.0,
                        "aud_nzd_div_entry": df["aud_nzd_divergence_12"].values[pos_bar] if "aud_nzd_divergence_12" in df.columns else 0.0,
                        "aud_vs_dxy_flow_entry": df["aud_vs_dxy_flow"].values[pos_bar] if "aud_vs_dxy_flow" in df.columns else 0.0,
                        "candle_body_ratio_entry": df["candle_body_ratio"].values[pos_bar] if "candle_body_ratio" in df.columns else 0.5,
                        "candle_upper_wick_entry": df["candle_upper_wick"].values[pos_bar] if "candle_upper_wick" in df.columns else 0.2,
                        "candle_lower_wick_entry": df["candle_lower_wick"].values[pos_bar] if "candle_lower_wick" in df.columns else 0.2,
                        "dist_ema200_entry": df["dist_ema200_atr"].values[pos_bar] if "dist_ema200_atr" in df.columns else 0.0,
                        "copper_mom_entry": df["copper_ret_1d"].values[pos_bar] if "copper_ret_1d" in df.columns else 0.0,
                    })
                    in_pos = False

        # Entry logic
        if not in_pos and i < n - max_hold_bars:
            if (hours[i] == 21 and minutes[i] >= 45) or (hours[i] == 22 and minutes[i] <= 30):
                continue

            p = probs[i]
            if np.isnan(p):
                continue

            long_sig = p >= long_thresh
            short_sig = p <= short_thresh

            if use_pullback_filter:
                if long_sig and not (rsi2[i] < 45 or bb_pct_b[i] < 0.45):
                    long_sig = False
                if short_sig and not (rsi2[i] > 55 or bb_pct_b[i] > 0.55):
                    short_sig = False

            if long_sig and not short_sig:
                in_pos = True
                pos_dir = 1
                pos_entry = c_now + spread_price
                pos_tp = pos_entry + (tp_atr_mult * cur_atr)
                pos_sl = pos_entry - (sl_atr_mult * cur_atr)
                pos_bar = i

            elif short_sig and not long_sig:
                in_pos = True
                pos_dir = -1
                pos_entry = c_now
                pos_tp = pos_entry - (tp_atr_mult * cur_atr)
                pos_sl = pos_entry + (sl_atr_mult * cur_atr)
                pos_bar = i

    return pd.DataFrame(trades)


def run_failure_analysis():
    print("=" * 100)
    print("🔍 IN-DEPTH FAILURE ANALYSIS OF SYSTEM E (THE 30% LOSING TRADES)")
    print("=" * 100)

    # 1. Load data & generate predictions
    df_raw = load_audusd_m15()
    df_feat, all_cols = build_audusd_features(df_raw)
    n_split = int(len(df_feat) * 0.70)

    labels = compute_triple_barrier_labels(
        close=df_feat["close"].values, high=df_feat["high"].values, low=df_feat["low"].values,
        atr=df_feat["atr_14"].values, tp_mult=2.5, sl_mult=1.5, horizon=16
    )
    y_is = labels[:n_split]
    valid_is = ~np.isnan(y_is) & (np.arange(len(y_is)) >= 50)
    weights_365 = compute_sample_weights(df_feat.iloc[:n_split].loc[valid_is, "time"], 365.0)

    clf = train_lgbm_model(
        X_train=df_feat.iloc[:n_split].loc[valid_is, all_cols],
        y_train=y_is[valid_is],
        weights_train=weights_365,
        n_estimators=240, learning_rate=0.03, max_depth=5, num_leaves=24
    )

    probs_oos = predict_probabilities(clf, df_feat.iloc[n_split:][all_cols])
    df_oos = df_feat.iloc[n_split:].reset_index(drop=True)

    # 2. Simulate Out-of-Sample trades with full telemetry
    trades_df = simulate_precision_trading_detailed(
        df=df_oos, probs=probs_oos, long_thresh=0.70, short_thresh=0.30,
        tp_atr_mult=2.5, sl_atr_mult=1.5, max_hold_bars=16, spread_pips=1.0, lot_size=0.20
    )

    print(f"Total Out-of-Sample Trades Logged: {len(trades_df):,}")
    winners = trades_df[trades_df["is_win"]].copy()
    losers = trades_df[~trades_df["is_win"]].copy()
    print(f"Winning Trades: {len(winners):,} ({len(winners)/len(trades_df)*100:.1f}%)")
    print(f"Losing Trades:  {len(losers):,} ({len(losers)/len(trades_df)*100:.1f}%)")

    # -------------------------------------------------------------------------
    # 1. EXIT REASON BREAKDOWN
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("1. HOW DO LOSING TRADES EXIT? (Exit Reason Breakdown)")
    print("-" * 80)
    loss_reasons = losers["exit_reason"].value_counts()
    for reason, count in loss_reasons.items():
        pct = (count / len(losers)) * 100.0
        avg_loss = losers[losers["exit_reason"] == reason]["pnl_pips"].mean()
        tot_loss = losers[losers["exit_reason"] == reason]["pnl_pips"].sum()
        print(f"  - {reason:<26}: {count:>4d} trades ({pct:>5.1f}%) | Avg: {avg_loss:>5.1f} pips | Total: {tot_loss:>7.1f} pips")

    win_reasons = winners["exit_reason"].value_counts()
    print("\n  [Comparison: Winning Trades Exit Breakdown]")
    for reason, count in win_reasons.items():
        pct = (count / len(winners)) * 100.0
        avg_win = winners[winners["exit_reason"] == reason]["pnl_pips"].mean()
        print(f"  + {reason:<26}: {count:>4d} trades ({pct:>5.1f}%) | Avg: {avg_win:>5.1f} pips")

    # -------------------------------------------------------------------------
    # 2. DIRECTIONAL ASYMMETRY (BUY vs SELL)
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("2. DIRECTIONAL BREAKDOWN (Is Loss Bias Long or Short?)")
    print("-" * 80)
    for direction in ["BUY", "SELL"]:
        dir_trades = trades_df[trades_df["direction"] == direction]
        dir_wins = dir_trades[dir_trades["is_win"]]
        dir_loss = dir_trades[~dir_trades["is_win"]]
        wr = len(dir_wins) / len(dir_trades) * 100.0
        pf = dir_wins["pnl_pips"].sum() / abs(dir_loss["pnl_pips"].sum())
        print(f"  {direction}: {len(dir_trades):>4d} trades | WR: {wr:>5.1f}% | PF: {pf:>4.2f} | Net Pips: {dir_trades['pnl_pips'].sum():>7.1f} pips | Losers: {len(dir_loss):>3d}")

    # -------------------------------------------------------------------------
    # 3. DIURNAL & SESSION CLUSTERING (Hour of Day & Session Regimes)
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("3. HOURLY & SESSION FAILURE CLUSTERS (UTC Hours)")
    print("-" * 80)
    hourly = trades_df.groupby("hour").agg(
        trades=("pnl_pips", "count"),
        win_rate=("is_win", lambda x: (x.mean() * 100.0)),
        loss_count=("is_win", lambda x: (~x).sum()),
        net_pips=("pnl_pips", "sum")
    ).reset_index()

    worst_hours = hourly.sort_values("win_rate").head(6)
    print("  Worst Performing Hours (Lowest Win Rate):")
    for _, r in worst_hours.iterrows():
        sess_name = "Asian" if (r['hour'] >= 22 or r['hour'] < 7) else ("London" if (r['hour'] >= 7 and r['hour'] < 12) else ("NY Morning" if (r['hour'] >= 12 and r['hour'] < 17) else "NY Close"))
        print(f"    Hour {int(r['hour']):02d}:00 UTC ({sess_name:<10}): {int(r['trades']):>3d} trades | WR: {r['win_rate']:>5.1f}% | Losses: {int(r['loss_count']):>3d} | Net Pips: {r['net_pips']:>6.1f} p")

    # -------------------------------------------------------------------------
    # 4. HOLDING DURATION & BARS HELD (Fast Stop vs Slow Bleed)
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("4. BARS HELD DISTRIBUTION (Do Losers Die Fast or Slow?)")
    print("-" * 80)
    print(f"  Winning Trades Average Bars Held: {winners['bars_held'].mean():.1f} bars ({winners['bars_held'].mean()*15:.0f} mins)")
    print(f"  Losing Trades  Average Bars Held: {losers['bars_held'].mean():.1f} bars ({losers['bars_held'].mean()*15:.0f} mins)")
    print(f"  - Losses stopped out within 1-3 bars (Rapid SL hit):   {len(losers[losers['bars_held'] <= 3])} ({len(losers[losers['bars_held'] <= 3])/len(losers)*100:.1f}%)")
    print(f"  - Losses cut by early conviction decay (4-10 bars):     {len(losers[(losers['bars_held'] > 3) & (losers['bars_held'] <= 10)])} ({len(losers[(losers['bars_held'] > 3) & (losers['bars_held'] <= 10)])/len(losers)*100:.1f}%)")
    print(f"  - Losses dragged to Max-Hold expiry (16 bars):         {len(losers[losers['bars_held'] >= 16])} ({len(losers[losers['bars_held'] >= 16])/len(losers)*100:.1f}%)")

    # -------------------------------------------------------------------------
    # 5. FEATURE TELEMETRY COMPARISON: WINNERS VS LOSERS
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("5. ANATOMY OF A LOSER: TELEMETRY COMPARISON (Winners vs Losers at Entry)")
    print("-" * 80)
    features_to_compare = [
        ("ATR at Entry (pips)", "atr_at_entry"),
        ("ATR Expansion Ratio", "atr_expansion_entry"),
        ("RSI-2 at Entry", "rsi2_at_entry"),
        ("Bollinger %B at Entry", "bb_pct_b_at_entry"),
        ("Candle Body Ratio", "candle_body_ratio_entry"),
        ("Upper Wick Ratio", "candle_upper_wick_entry"),
        ("Lower Wick Ratio", "candle_lower_wick_entry"),
        ("Distance to EMA200 (ATR)", "dist_ema200_entry"),
        ("AUD/NZD Divergence (12-bar)", "aud_nzd_div_entry"),
        ("AUD vs DXY Flow", "aud_vs_dxy_flow_entry"),
        ("Copper 1-Day Momentum", "copper_mom_entry"),
    ]

    for label, col in features_to_compare:
        if col in trades_df.columns:
            w_mean = winners[col].mean()
            l_mean = losers[col].mean()
            diff = l_mean - w_mean
            print(f"  {label:<30} | Winners: {w_mean:>8.4f} | Losers: {l_mean:>8.4f} | Delta: {diff:>+8.4f}")


if __name__ == "__main__":
    run_failure_analysis()
