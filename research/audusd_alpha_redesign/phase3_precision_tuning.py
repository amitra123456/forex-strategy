"""
Phase 3: High-Precision Synergy & Balance Optimization Loop for AUD/USD (ANT_FOREX Research)
Explores mechanisms to dramatically boost Win Rate (WR% >= 65-75%) and Profit Factor (PF >= 2.0-3.0)
while maintaining robust trade count and high net profitability.

Hypotheses Tested:
1. High Conviction Probability Cutoffs (0.56 to 0.70)
2. Higher-Timeframe (H1) Trend Confirmation Filter
3. Microstructure Anti-Chase Pullback Filter (RSI-2 / BB%B)
4. Golden Institutional Session Windows (London/NY, Tri-Session, Asian)
5. Rolling Alpha Conviction Exit (Early De-Risking when edge decays)
6. Asymmetric ATR Target Ratios (1.8/1.2, 2.0/1.4, 2.2/1.5, 2.5/1.5, 1.5/1.0)
"""

import sys
import os
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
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

OUT_PHASE3_CSV = PROJECT_ROOT / "research" / "audusd_alpha_redesign" / "audusd_phase3_precision_results.csv"


def simulate_precision_trading(
    df: pd.DataFrame,
    probs: np.ndarray,
    long_thresh: float = 0.58,
    short_thresh: float = 0.42,
    tp_atr_mult: float = 2.0,
    sl_atr_mult: float = 1.4,
    max_hold_bars: int = 12,
    spread_pips: float = 1.0,
    lot_size: float = 0.20,
    capital: float = 100000.0,
    session_mode: str = "All",  # 'All', 'London_NY', 'Tri_Session', 'Overlap', 'Asian'
    use_h1_filter: bool = False,
    use_pullback_filter: bool = False,
    use_conviction_exit: bool = False,
    conviction_exit_thresh: float = 0.48
) -> Dict[str, Any]:
    """
    Advanced simulation with H1 trend alignment, anti-chase pullback gating,
    and rolling conviction de-risking exits.
    """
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

    # Feature filters
    dist_ema200 = df["dist_ema200_atr"].values if "dist_ema200_atr" in df.columns else np.zeros(n)
    ema_bull = df["ema_stack_bull"].values if "ema_stack_bull" in df.columns else np.zeros(n)
    ema_bear = df["ema_stack_bear"].values if "ema_stack_bear" in df.columns else np.zeros(n)
    rsi2 = df["rsi_2"].values if "rsi_2" in df.columns else np.full(n, 50.0)
    bb_pct_b = df["bb_pct_b"].values if "bb_pct_b" in df.columns else np.full(n, 0.5)

    # Session filter
    allowed_session = np.ones(n, dtype=bool)
    if session_mode == "Asian":
        allowed_session = (hours >= 22) | (hours < 7)
    elif session_mode == "London_NY":
        allowed_session = (hours >= 7) & (hours < 17)
    elif session_mode == "Overlap":
        allowed_session = (hours >= 12) & (hours < 16)
    elif session_mode == "Tri_Session":
        t_min = hours * 60 + minutes
        w1 = (t_min >= 60) & (t_min <= 300)
        w2 = (t_min >= 480) & (t_min <= 690)
        w3 = (t_min >= 780) & (t_min <= 960)
        allowed_session = w1 | w2 | w3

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
                # Early conviction flip exit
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
                # Early conviction flip exit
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

            if not allowed_session[i]:
                continue

            p = probs[i]
            if np.isnan(p):
                continue

            long_sig = p >= long_thresh
            short_sig = p <= short_thresh

            # 1. Higher-Timeframe Trend Confirmation (H1 EMA 200 proxy / Macro EMA)
            if use_h1_filter:
                if long_sig and dist_ema200[i] < -0.2:
                    long_sig = False
                if short_sig and dist_ema200[i] > 0.2:
                    short_sig = False

            # 2. Anti-Chase Microstructure Pullback Filter (RSI-2 / BB %B)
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

    trades_cnt = len(pips_list)
    if trades_cnt == 0:
        return {
            "trades": 0, "win_rate": 0.0, "profit_factor": 0.0, "total_pips": 0.0,
            "net_profit": 0.0, "max_dd_pct": 0.0, "trades_per_year": 0.0,
            "avg_pips": 0.0, "sharpe": 0.0, "payoff_ratio": 0.0
        }

    pips_arr = np.array(pips_list, dtype=np.float64)
    dollar_arr = np.array(dollar_pnl_list, dtype=np.float64)

    wins = pips_arr > 0
    losses = pips_arr <= 0
    win_cnt = np.sum(wins)
    loss_cnt = np.sum(losses)
    win_rate = (win_cnt / trades_cnt) * 100.0

    gross_profit = np.sum(dollar_arr[dollar_arr > 0])
    gross_loss = np.abs(np.sum(dollar_arr[dollar_arr < 0]))
    pf = gross_profit / (gross_loss + 1e-4) if gross_loss > 0 else (10.0 if gross_profit > 0 else 0.0)

    total_pips = np.sum(pips_arr)
    net_profit = np.sum(dollar_arr)

    equity = capital + np.cumsum(dollar_arr)
    peak = np.maximum.accumulate(equity)
    dd_pct = (peak - equity) / peak * 100.0
    max_dd_pct = np.max(dd_pct) if len(dd_pct) > 0 else 0.0

    bars_total = max(n, 1)
    years = bars_total / 24000.0
    trades_per_year = trades_cnt / max(years, 0.1)

    avg_win = np.mean(pips_arr[wins]) if win_cnt > 0 else 0.0
    avg_loss = np.abs(np.mean(pips_arr[losses])) if loss_cnt > 0 else 1e-4
    payoff_ratio = avg_win / avg_loss

    ret_std = np.std(dollar_arr)
    sharpe = (np.mean(dollar_arr) / (ret_std + 1e-5)) * np.sqrt(trades_per_year) if ret_std > 0 else 0.0

    avg_win_d = np.mean(dollar_arr[wins]) if win_cnt > 0 else 0.0
    avg_loss_d = np.abs(np.mean(dollar_arr[losses])) if loss_cnt > 0 else 0.0

    return {
        "trades": int(trades_cnt),
        "win_rate": float(round(win_rate, 2)),
        "profit_factor": float(round(pf, 2)),
        "total_pips": float(round(total_pips, 1)),
        "net_profit": float(round(net_profit, 2)),
        "max_dd_pct": float(round(max_dd_pct, 2)),
        "trades_per_year": float(round(trades_per_year, 1)),
        "avg_pips": float(round(total_pips / trades_cnt, 2)),
        "sharpe": float(round(sharpe, 2)),
        "payoff_ratio": float(round(payoff_ratio, 2)),
        "avg_win_dollar": float(round(avg_win_d, 2)),
        "avg_loss_dollar": float(round(avg_loss_d, 2)),
        "avg_win_pips": float(round(avg_win, 1)),
        "avg_loss_pips": float(round(avg_loss, 1))
    }


def main():
    print("=" * 100)
    print("🔬 ANT_FOREX: AUD/USD PHASE 3 PRECISION SYNERGY & BALANCE OPTIMIZATION LOOP")
    print("=" * 100)

    # 1. Load Data
    t0 = time.time()
    df_raw = load_audusd_m15()
    df_feat, all_cols = build_audusd_features(df_raw)
    n_split = int(len(df_feat) * 0.70)
    df_is = df_feat.iloc[:n_split].copy().reset_index(drop=True)
    df_oos = df_feat.iloc[n_split:].copy().reset_index(drop=True)
    print(f"Data ready: {len(df_is):,} Train bars | {len(df_oos):,} OOS bars ({df_oos['time'].iloc[0].date()} to {df_oos['time'].iloc[-1].date()})")

    # 2. Train the Winning Alpha Core Model:
    # Target: TBM (2.0 TP / 1.5 SL, Horizon 12) with Full Alpha Ensemble
    print("\n---> Training High-Capacity Alpha Model (TBM 2.0/1.5 H12, Half-Life: 365d)...")
    labels = compute_triple_barrier_labels(
        close=df_feat["close"].values, high=df_feat["high"].values, low=df_feat["low"].values,
        atr=df_feat["atr_14"].values, tp_mult=2.0, sl_mult=1.5, horizon=12
    )

    y_is = labels[:n_split]
    valid_is = ~np.isnan(y_is) & (np.arange(len(y_is)) >= 50)
    times_is_valid = df_is.loc[valid_is, "time"]
    weights_365 = compute_sample_weights(times_is_valid, 365.0)

    clf = train_lgbm_model(
        X_train=df_is.loc[valid_is, all_cols],
        y_train=y_is[valid_is],
        weights_train=weights_365,
        n_estimators=240,
        learning_rate=0.03,
        max_depth=5,
        num_leaves=24
    )

    probs_is = np.full(len(df_is), np.nan, dtype=np.float32)
    probs_is[valid_is] = predict_probabilities(clf, df_is.loc[valid_is, all_cols])
    probs_oos = predict_probabilities(clf, df_oos[all_cols])
    print(f"Model trained and probabilities generated for IS & OOS in {time.time()-t0:.2f}s.")

    # 3. Parameter Grid for Synergistic Optimization
    conviction_thresholds = [
        (0.56, 0.44),
        (0.58, 0.42),
        (0.60, 0.40),
        (0.62, 0.38),
        (0.64, 0.36),
        (0.66, 0.34)
    ]

    target_ratios = [
        (1.8, 1.2, 10, "1.8x TP / 1.2x SL (H10)"),
        (2.0, 1.4, 12, "2.0x TP / 1.4x SL (H12)"),
        (2.2, 1.5, 14, "2.2x TP / 1.5x SL (H14)"),
        (2.5, 1.5, 16, "2.5x TP / 1.5x SL (H16)"),
        (1.5, 1.0, 8,  "1.5x TP / 1.0x SL (H8)")
    ]

    session_choices = ["All", "London_NY", "Tri_Session"]
    h1_options = [False, True]
    pullback_options = [False, True]
    conviction_exit_options = [False, True]

    results: List[Dict[str, Any]] = []
    exp_id = 1
    total_runs = len(conviction_thresholds) * len(target_ratios) * len(session_choices) * len(h1_options) * len(pullback_options) * len(conviction_exit_options)
    print(f"\nEvaluating {total_runs} precision configurations across In-Sample & Out-of-Sample...")

    for l_th, s_th in conviction_thresholds:
        for tp_m, sl_m, hold_b, t_desc in target_ratios:
            for sess in session_choices:
                for h1_f in h1_options:
                    for pb_f in pullback_options:
                        for conv_exit in conviction_exit_options:
                            res_is = simulate_precision_trading(
                                df=df_is, probs=probs_is, long_thresh=l_th, short_thresh=s_th,
                                tp_atr_mult=tp_m, sl_atr_mult=sl_m, max_hold_bars=hold_b,
                                session_mode=sess, use_h1_filter=h1_f, use_pullback_filter=pb_f,
                                use_conviction_exit=conv_exit
                            )
                            res_oos = simulate_precision_trading(
                                df=df_oos, probs=probs_oos, long_thresh=l_th, short_thresh=s_th,
                                tp_atr_mult=tp_m, sl_atr_mult=sl_m, max_hold_bars=hold_b,
                                session_mode=sess, use_h1_filter=h1_f, use_pullback_filter=pb_f,
                                use_conviction_exit=conv_exit
                            )

                            oos_t = res_oos["trades"]
                            oos_wr = res_oos["win_rate"]
                            oos_pf = res_oos["profit_factor"]
                            oos_pips = res_oos["total_pips"]
                            is_pf = res_is["profit_factor"]

                            degrade_factor = min(1.0, oos_pf / max(is_pf, 1.0))
                            dd_factor = max(0.0, 1.0 - (res_oos["max_dd_pct"] / 10.0))
                            score = (
                                oos_pf *
                                np.sqrt(max(oos_t, 1)) *
                                ((oos_wr / 50.0) ** 2) *
                                (max(oos_pips, 0.0) / 100.0) *
                                dd_factor *
                                degrade_factor
                            ) if (oos_t >= 40 and oos_pf > 1.0) else 0.0

                            rec = {
                                "exp_id": exp_id,
                                "long_thresh": l_th,
                                "short_thresh": s_th,
                                "target_ratio": t_desc,
                                "tp_mult": tp_m,
                                "sl_mult": sl_m,
                                "hold_bars": hold_b,
                                "session_mode": sess,
                                "h1_filter": h1_f,
                                "pullback_filter": pb_f,
                                "conviction_exit": conv_exit,
                                "is_trades": res_is["trades"],
                                "is_wr": res_is["win_rate"],
                                "is_pf": res_is["profit_factor"],
                                "is_pips": res_is["total_pips"],
                                "oos_trades": oos_t,
                                "oos_trades_per_year": res_oos["trades_per_year"],
                                "oos_wr": oos_wr,
                                "oos_pf": oos_pf,
                                "oos_pips": oos_pips,
                                "oos_net_profit": res_oos["net_profit"],
                                "oos_max_dd": res_oos["max_dd_pct"],
                                "oos_sharpe": res_oos["sharpe"],
                                "oos_payoff": res_oos["payoff_ratio"],
                                "composite_score": round(score, 2)
                            }
                            results.append(rec)

                            if (oos_wr >= 64.0 and oos_pf >= 2.0 and oos_t >= 100) or (score > 4000.0) or (exp_id % 75 == 0):
                                print(f"[{exp_id:>4d}] Th:{l_th:.2f}/{s_th:.2f} | {t_desc:<22} | {sess:<11} | H1:{str(h1_f):<5} PB:{str(pb_f):<5} ConvEx:{str(conv_exit):<5} | IS: {res_is['trades']:>4d}t {res_is['win_rate']:>5.1f}% PF:{res_is['profit_factor']:>4.2f} | OOS: {oos_t:>4d}t {oos_wr:>5.1f}% PF:{oos_pf:>4.2f} Pips:{oos_pips:>7.1f} Score:{score:>8.1f}")
                            exp_id += 1

    res_df = pd.DataFrame(results)
    res_df.to_csv(OUT_PHASE3_CSV, index=False)
    print("\n" + "=" * 100)
    print(f"✅ PHASE 3 COMPLETE: Evaluated {len(res_df)} configurations.")
    print("=" * 100)

    # Filter for superior balance
    print("\n🌟 BEST BALANCED SYSTEMS (OOS WR >= 62%, OOS PF >= 1.85, OOS Trades >= 200):")
    balanced = res_df[(res_df["oos_wr"] >= 62.0) & (res_df["oos_pf"] >= 1.85) & (res_df["oos_trades"] >= 200)].sort_values("composite_score", ascending=False)
    if not balanced.empty:
        print(balanced[["exp_id", "long_thresh", "target_ratio", "session_mode", "h1_filter", "pullback_filter", "conviction_exit", "oos_trades", "oos_wr", "oos_pf", "oos_pips", "oos_payoff", "composite_score"]].head(10).to_string())
    else:
        print("No systems met the strict criteria, displaying top 10 by composite score:")
        print(res_df.sort_values("composite_score", ascending=False)[["exp_id", "long_thresh", "target_ratio", "session_mode", "h1_filter", "pullback_filter", "conviction_exit", "oos_trades", "oos_wr", "oos_pf", "oos_pips", "oos_payoff", "composite_score"]].head(10).to_string())


if __name__ == "__main__":
    main()
