"""
Quantitative Research: Testing the 3 Targeted Failure Mitigation Guardrails for AUD/USD
Evaluates:
1. Baseline System E
2. + Guardrail 1: London Open Pause (06:45 – 07:15 UTC)
3. + Guardrail 2: US High-Impact Data Armor (12:15 – 13:45 UTC)
4. + Guardrail 3: Short-Side Overextension Filter (dist_ema200 < -0.8 ATR vetoed unless Copper confirms)
5. + Full Guardrail Triad (All 3 Combined)

Evaluated across In-Sample (IS: 70%) and Out-of-Sample (OOS: 30%) on 99,999 M15 bars.
"""

import sys
import os
import time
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


def simulate_with_guardrails(
    df: pd.DataFrame,
    probs: np.ndarray,
    long_thresh: float = 0.70,
    short_thresh: float = 0.30,
    tp_atr_mult: float = 2.5,
    sl_atr_mult: float = 1.5,
    max_hold_bars: int = 16,
    spread_pips: float = 1.0,
    lot_size: float = 0.20,
    capital: float = 100000.0,
    use_pullback_filter: bool = True,
    use_conviction_exit: bool = True,
    conviction_exit_thresh: float = 0.48,
    enable_london_pause: bool = False,
    enable_us_data_armor: bool = False,
    enable_short_overextension_guard: bool = False
) -> Dict[str, Any]:
    n = len(df)
    if n == 0 or len(probs) != n:
        return {"trades": 0, "win_rate": 0.0, "profit_factor": 0.0, "total_pips": 0.0, "net_profit": 0.0, "max_dd_pct": 0.0}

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
    dist_ema200 = df["dist_ema200_atr"].values if "dist_ema200_atr" in df.columns else np.zeros(n)
    copper_mom = df["copper_ret_1d"].values if "copper_ret_1d" in df.columns else np.zeros(n)

    # Position tracking
    in_pos = False
    pos_dir = 0
    pos_entry = 0.0
    pos_tp = 0.0
    pos_sl = 0.0
    pos_bar = 0

    pips_list: List[float] = []
    dollar_pnl_list: List[float] = []
    dir_list: List[int] = []

    for i in range(1, n - 1):
        c_now = close[i]
        h_now = high[i]
        l_now = low[i]
        cur_atr = max(atr[i], 0.0004)

        if in_pos:
            bars_held = i - pos_bar
            closed = False
            exit_p = 0.0

            if pos_dir == 1:
                # Early conviction exit
                if use_conviction_exit and bars_held >= 2:
                    if probs[i] < conviction_exit_thresh:
                        exit_p = c_now
                        closed = True

                if not closed:
                    if l_now <= pos_sl:
                        exit_p = pos_sl
                        closed = True
                    elif h_now >= pos_tp:
                        exit_p = pos_tp
                        closed = True
                    elif bars_held >= max_hold_bars:
                        exit_p = c_now
                        closed = True

                if closed:
                    pnl_pips = (exit_p - pos_entry) * pip_mult - spread_pips
                    pips_list.append(pnl_pips)
                    dollar_pnl_list.append(pnl_pips * dollar_per_pip)
                    dir_list.append(1)
                    in_pos = False

            elif pos_dir == -1:
                # Early conviction exit
                if use_conviction_exit and bars_held >= 2:
                    if probs[i] > (1.0 - conviction_exit_thresh):
                        exit_p = c_now
                        closed = True

                if not closed:
                    if h_now >= pos_sl:
                        exit_p = pos_sl
                        closed = True
                    elif l_now <= pos_tp:
                        exit_p = pos_tp
                        closed = True
                    elif bars_held >= max_hold_bars:
                        exit_p = c_now
                        closed = True

                if closed:
                    pnl_pips = (pos_entry - exit_p) * pip_mult - spread_pips
                    pips_list.append(pnl_pips)
                    dollar_pnl_list.append(pnl_pips * dollar_per_pip)
                    dir_list.append(-1)
                    in_pos = False

        # Entry logic
        if not in_pos and i < n - max_hold_bars:
            # Rollover protection (21:45 to 22:30 UTC)
            if (hours[i] == 21 and minutes[i] >= 45) or (hours[i] == 22 and minutes[i] <= 30):
                continue

            # Guardrail 1: London Open Pause (06:45 to 07:15 UTC)
            if enable_london_pause:
                if (hours[i] == 6 and minutes[i] >= 45) or (hours[i] == 7 and minutes[i] <= 15):
                    continue

            # Guardrail 2: US High-Impact Macro Data Armor (12:15 to 13:45 UTC)
            if enable_us_data_armor:
                t_m = hours[i] * 60 + minutes[i]
                if 735 <= t_m <= 825:  # 12:15 to 13:45 UTC
                    continue

            p = probs[i]
            if np.isnan(p):
                continue

            long_sig = p >= long_thresh
            short_sig = p <= short_thresh

            # Anti-chase filter
            if use_pullback_filter:
                if long_sig and not (rsi2[i] < 45 or bb_pct_b[i] < 0.45):
                    long_sig = False
                if short_sig and not (rsi2[i] > 55 or bb_pct_b[i] > 0.55):
                    short_sig = False

            # Guardrail 3: Short-Side Overextension Filter
            # If price is stretched > 0.8x ATR below EMA 200, veto short unless Copper momentum confirms
            if enable_short_overextension_guard and short_sig:
                if dist_ema200[i] < -0.80 and copper_mom[i] >= -0.003:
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

    trades_cnt = len(pips_list)
    if trades_cnt == 0:
        return {
            "trades": 0, "win_rate": 0.0, "profit_factor": 0.0, "total_pips": 0.0,
            "net_profit": 0.0, "max_dd_pct": 0.0, "trades_per_year": 0.0,
            "avg_win_pips": 0.0, "avg_loss_pips": 0.0, "payoff_ratio": 0.0, "sharpe": 0.0
        }

    pips_arr = np.array(pips_list, dtype=np.float64)
    dollar_arr = np.array(dollar_pnl_list, dtype=np.float64)
    dirs_arr = np.array(dir_list, dtype=np.int32)

    wins = pips_arr > 0
    losses = pips_arr <= 0
    win_cnt = int(np.sum(wins))
    loss_cnt = int(np.sum(losses))
    win_rate = (win_cnt / trades_cnt) * 100.0

    gross_profit = float(np.sum(dollar_arr[dollar_arr > 0])) if win_cnt > 0 else 0.0
    gross_loss = float(np.abs(np.sum(dollar_arr[dollar_arr < 0]))) if loss_cnt > 0 else 1e-4
    pf = gross_profit / gross_loss if gross_loss > 0 else (10.0 if gross_profit > 0 else 0.0)

    total_pips = float(np.sum(pips_arr))
    net_profit = float(np.sum(dollar_arr))

    equity = capital + np.cumsum(dollar_arr)
    peak = np.maximum.accumulate(equity)
    dd_pct = (peak - equity) / peak * 100.0
    max_dd_pct = float(np.max(dd_pct)) if len(dd_pct) > 0 else 0.0

    bars_total = max(n, 1)
    years = bars_total / 24000.0
    trades_per_year = trades_cnt / max(years, 0.1)

    avg_win = float(np.mean(pips_arr[wins])) if win_cnt > 0 else 0.0
    avg_loss = float(np.abs(np.mean(pips_arr[losses]))) if loss_cnt > 0 else 1e-4
    payoff_ratio = avg_win / avg_loss

    ret_std = float(np.std(dollar_arr))
    sharpe = float((np.mean(dollar_arr) / (ret_std + 1e-5)) * np.sqrt(trades_per_year)) if ret_std > 0 else 0.0

    # Buy / Sell breakdown
    b_mask = dirs_arr == 1
    s_mask = dirs_arr == -1
    b_cnt = int(np.sum(b_mask))
    s_cnt = int(np.sum(s_mask))
    b_wr = float((np.sum(pips_arr[b_mask] > 0) / b_cnt * 100.0)) if b_cnt > 0 else 0.0
    s_wr = float((np.sum(pips_arr[s_mask] > 0) / s_cnt * 100.0)) if s_cnt > 0 else 0.0

    return {
        "trades": int(trades_cnt),
        "trades_per_year": float(round(trades_per_year, 1)),
        "win_rate": float(round(win_rate, 2)),
        "profit_factor": float(round(pf, 2)),
        "total_pips": float(round(total_pips, 1)),
        "net_profit": float(round(net_profit, 2)),
        "max_dd_pct": float(round(max_dd_pct, 2)),
        "avg_win_pips": float(round(avg_win, 1)),
        "avg_loss_pips": float(round(avg_loss, 1)),
        "payoff_ratio": float(round(payoff_ratio, 2)),
        "sharpe": float(round(sharpe, 2)),
        "buy_trades": b_cnt,
        "buy_wr": float(round(b_wr, 1)),
        "sell_trades": s_cnt,
        "sell_wr": float(round(s_wr, 1))
    }


def main():
    print("=" * 115)
    print("🔬 TESTING THE 3 TARGETED FAILURE MITIGATION GUARDRAILS FOR AUD/USD")
    print("=" * 115)

    df_raw = load_audusd_m15()
    df_feat, all_cols = build_audusd_features(df_raw)
    n_split = int(len(df_feat) * 0.70)
    df_is = df_feat.iloc[:n_split].copy().reset_index(drop=True)
    df_oos = df_feat.iloc[n_split:].copy().reset_index(drop=True)

    # Train Champion Model
    labels = compute_triple_barrier_labels(
        close=df_feat["close"].values, high=df_feat["high"].values, low=df_feat["low"].values,
        atr=df_feat["atr_14"].values, tp_mult=2.5, sl_mult=1.5, horizon=16
    )
    y_is = labels[:n_split]
    valid_is = ~np.isnan(y_is) & (np.arange(len(y_is)) >= 50)
    weights = compute_sample_weights(df_is.loc[valid_is, "time"], 365.0)

    clf = train_lgbm_model(
        X_train=df_is.loc[valid_is, all_cols],
        y_train=y_is[valid_is],
        weights_train=weights,
        n_estimators=240, learning_rate=0.03, max_depth=5, num_leaves=24
    )

    probs_is = np.full(n_split, np.nan)
    probs_is[valid_is] = predict_probabilities(clf, df_is.loc[valid_is, all_cols])
    probs_oos = predict_probabilities(clf, df_oos[all_cols])

    # Test Matrix
    guardrail_experiments = [
        ("0. Baseline System E (No Guardrails)", False, False, False),
        ("1. + London Open Pause (06:45–07:15 UTC)", True, False, False),
        ("2. + US Data Armor (12:15–13:45 UTC)", False, True, False),
        ("3. + Short Overextension Guard (< -0.8 ATR)", False, False, True),
        ("4. + Guardrails 1 + 2 (Time-of-Day Armor)", True, True, False),
        ("5. + Guardrails 1 + 3 (London Pause + Short Guard)", True, False, True),
        ("6. + ALL 3 GUARDRAILS COMBINED (Triad)", True, True, True),
    ]

    print(f"\n{'Configuration':<45} | {'Split':<5} | {'Trades':<6} | {'WR%':<7} | {'PF':<5} | {'Net Pips':<9} | {'Payoff':<6} | {'Buy WR%':<7} | {'Sell WR%'}")
    print("-" * 115)

    for name, g1, g2, g3 in guardrail_experiments:
        # Evaluate on OOS
        r_oos = simulate_with_guardrails(
            df=df_oos, probs=probs_oos, long_thresh=0.70, short_thresh=0.30,
            tp_atr_mult=2.5, sl_atr_mult=1.5, max_hold_bars=16,
            enable_london_pause=g1, enable_us_data_armor=g2, enable_short_overextension_guard=g3
        )
        # Evaluate on IS
        r_is = simulate_with_guardrails(
            df=df_is, probs=probs_is, long_thresh=0.70, short_thresh=0.30,
            tp_atr_mult=2.5, sl_atr_mult=1.5, max_hold_bars=16,
            enable_london_pause=g1, enable_us_data_armor=g2, enable_short_overextension_guard=g3
        )

        print(f"{name:<45} | {'IS':<5} | {r_is['trades']:<6d} | {r_is['win_rate']:<6.1f}% | {r_is['profit_factor']:<5.2f} | {r_is['total_pips']:<8.1f}p | {r_is['payoff_ratio']:<6.2f} | {r_is['buy_wr']:<6.1f}% | {r_is['sell_wr']:<6.1f}%")
        print(f"{'':<45} | {'OOS':<5} | {r_oos['trades']:<6d} | {r_oos['win_rate']:<6.1f}% | {r_oos['profit_factor']:<5.2f} | {r_oos['total_pips']:<8.1f}p | {r_oos['payoff_ratio']:<6.2f} | {r_oos['buy_wr']:<6.1f}% | {r_oos['sell_wr']:<6.1f}%")
        print("-" * 115)

    # Also test with high-conviction threshold 0.72 with All 3 Guardrails
    print("\n--- ULTRA CONVICTION EXPERIMENT (Thresh 0.72 / 0.28 + ALL 3 GUARDRAILS) ---")
    r_ultra_is = simulate_with_guardrails(
        df=df_is, probs=probs_is, long_thresh=0.72, short_thresh=0.28,
        tp_atr_mult=2.5, sl_atr_mult=1.5, max_hold_bars=16,
        enable_london_pause=True, enable_us_data_armor=True, enable_short_overextension_guard=True
    )
    r_ultra_oos = simulate_with_guardrails(
        df=df_oos, probs=probs_oos, long_thresh=0.72, short_thresh=0.28,
        tp_atr_mult=2.5, sl_atr_mult=1.5, max_hold_bars=16,
        enable_london_pause=True, enable_us_data_armor=True, enable_short_overextension_guard=True
    )
    print(f"{'Ultra Conviction (0.72) + 3 Guardrails':<45} | {'IS':<5} | {r_ultra_is['trades']:<6d} | {r_ultra_is['win_rate']:<6.1f}% | {r_ultra_is['profit_factor']:<5.2f} | {r_ultra_is['total_pips']:<8.1f}p | {r_ultra_is['payoff_ratio']:<6.2f} | {r_ultra_is['buy_wr']:<6.1f}% | {r_ultra_is['sell_wr']:<6.1f}%")
    print(f"{'':<45} | {'OOS':<5} | {r_ultra_oos['trades']:<6d} | {r_ultra_oos['win_rate']:<6.1f}% | {r_ultra_oos['profit_factor']:<5.2f} | {r_ultra_oos['total_pips']:<8.1f}p | {r_ultra_oos['payoff_ratio']:<6.2f} | {r_ultra_oos['buy_wr']:<6.1f}% | {r_ultra_oos['sell_wr']:<6.1f}%")


if __name__ == "__main__":
    main()
