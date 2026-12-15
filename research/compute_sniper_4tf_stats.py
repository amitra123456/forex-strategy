"""
USD/CAD Sniper System: 4 Timeframe In-Depth Statistical Audit
============================================================
Evaluates:
  1. Machine Learning Predictive Telemetry:
     - D1 (5-Day Trend: 480 bars)
     - H4 (24-Hour Tide: 96 bars)
     - H1 (6-Hour Wave: 24 bars)
     - M15 (1-Hour Turn: 4 bars)
     Across In-Sample (70% Train) vs Out-of-Sample (30% Holdout, 1.22y)
  2. Trading Performance Metrics:
     - Standalone D1 Trend trading
     - Standalone H4 Tide trading
     - Standalone H1 Wave trading
     - Standalone M15 Turn trading
     - Multi-Timeframe Alignment (H4 + H1 aligned)
     - Architecture 2 Pullback Setup (D1 Trend + H4/H1 Pullback + M15 Turn Trigger)
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss, brier_score_loss

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PIP_MULT = 10000.0   # 1 pip = 0.0001 for USD/CAD
SPREAD_PIPS = 1.2
SPREAD_VAL = SPREAD_PIPS / PIP_MULT

def fast_sim(opens, highs, lows, closes, signals, sl_pips=20.0, tp_pips=40.0, max_hold=32):
    n = len(opens)
    sl_dist = sl_pips / PIP_MULT
    tp_dist = tp_pips / PIP_MULT
    trades_pnl_r = []
    trades_pnl_pips = []
    trades_is_win = []
    trades_side = []

    i = 0
    while i < n - max_hold - 2:
        sig = signals[i]
        if sig == 0:
            i += 1
            continue

        side = sig
        e_bar = i + 1
        p_open = opens[e_bar]

        if side == 1:
            entry_p = p_open + SPREAD_VAL
            sl_p = entry_p - sl_dist
            tp_p = entry_p + tp_dist
        else:
            entry_p = p_open
            sl_p = entry_p + sl_dist + SPREAD_VAL
            tp_p = entry_p - tp_dist + SPREAD_VAL

        pnl_r = 0.0
        pnl_pips = 0.0
        exit_bar = e_bar + max_hold

        for b in range(e_bar, min(e_bar + max_hold, n)):
            cur_h = highs[b]
            cur_l = lows[b]
            if side == 1:
                if cur_l <= sl_p:
                    pnl_r = -1.0
                    pnl_pips = -sl_pips
                    exit_bar = b
                    break
                elif cur_h >= tp_p:
                    pnl_r = tp_pips / sl_pips
                    pnl_pips = tp_pips
                    exit_bar = b
                    break
            else:
                if (cur_h + SPREAD_VAL) >= sl_p:
                    pnl_r = -1.0
                    pnl_pips = -sl_pips
                    exit_bar = b
                    break
                elif (cur_l + SPREAD_VAL) <= tp_p:
                    pnl_r = tp_pips / sl_pips
                    pnl_pips = tp_pips
                    exit_bar = b
                    break
        else:
            cur_c = closes[exit_bar - 1]
            if side == 1:
                diff_price = cur_c - entry_p
            else:
                diff_price = entry_p - (cur_c + SPREAD_VAL)
            pnl_pips = diff_price * PIP_MULT
            pnl_r = pnl_pips / sl_pips

        trades_pnl_r.append(pnl_r)
        trades_pnl_pips.append(pnl_pips)
        trades_is_win.append(1 if pnl_pips > 0 else 0)
        trades_side.append(side)

        i = exit_bar + 1

    count = len(trades_pnl_r)
    if count == 0:
        return {"trades": 0, "wr": 0.0, "pf": 0.0, "net_r": 0.0, "net_pips": 0.0, "max_dd_r": 0.0, "long_wr": 0.0, "short_wr": 0.0, "long_trades": 0, "short_trades": 0}

    pnl_r_arr = np.array(trades_pnl_r)
    pnl_pips_arr = np.array(trades_pnl_pips)
    wins = np.array(trades_is_win)
    sides = np.array(trades_side)

    win_rate = (wins.sum() / count) * 100.0
    gross_win_r = pnl_r_arr[pnl_r_arr > 0].sum()
    gross_loss_r = np.abs(pnl_r_arr[pnl_r_arr < 0].sum())
    profit_factor = (gross_win_r / gross_loss_r) if gross_loss_r > 0 else 99.0
    net_r = pnl_r_arr.sum()
    net_pips = pnl_pips_arr.sum()

    cum_r = np.cumsum(pnl_r_arr)
    peak = np.maximum.accumulate(cum_r)
    dd = peak - cum_r
    max_dd_r = dd.max() if len(dd) > 0 else 0.0

    long_mask = (sides == 1)
    short_mask = (sides == -1)

    long_wr = (wins[long_mask].sum() / max(long_mask.sum(), 1)) * 100.0 if long_mask.sum() > 0 else 0.0
    short_wr = (wins[short_mask].sum() / max(short_mask.sum(), 1)) * 100.0 if short_mask.sum() > 0 else 0.0

    return {
        "trades": count,
        "wr": round(win_rate, 1),
        "pf": round(profit_factor, 2),
        "net_r": round(net_r, 2),
        "net_pips": round(net_pips, 1),
        "max_dd_r": round(max_dd_r, 2),
        "long_trades": int(long_mask.sum()),
        "long_wr": round(long_wr, 1),
        "short_trades": int(short_mask.sum()),
        "short_wr": round(short_wr, 1)
    }

def main():
    data_path = PROJECT_ROOT / "data" / "processed" / "usdcad_model_ready_features.parquet"
    df = pd.read_parquet(data_path)

    # Compute forward targets
    df["target_d1"] = (df["close"].shift(-480) > df["close"]).astype(float)
    df["target_h4"] = (df["close"].shift(-96) > df["close"]).astype(float)
    df["target_h1"] = (df["close"].shift(-24) > df["close"]).astype(float)
    df["target_m15"] = (df["close"].shift(-4) > df["close"]).astype(float)

    train_df = df[df["split_set"] == "TRAIN_70"].copy().reset_index(drop=True)
    test_df = df[df["split_set"] == "TEST_30"].copy().reset_index(drop=True)

    print("=" * 100)
    print("USD/CAD SNIPER SYSTEM: 4-TIMEFRAME STATISTICAL AUDIT")
    print(f"In-Sample Train (70%): {len(train_df):,d} bars (Sept 2022 -> July 2025)")
    print(f"Out-of-Sample Holdout (30%): {len(test_df):,d} bars (July 2025 -> Oct 2026, 1.22 Years)")
    print("=" * 100)

    # 1. Machine Learning Predictive Metrics Table
    tf_configs = [
        ("D1 (Daily TrendNet)", "p_d1", "target_d1", 480, 0.52, 0.48),
        ("H4 (4-Hour TrendNet)", "p_h4", "target_h4", 96, 0.52, 0.48),
        ("H1 (1-Hour TrendNet)", "p_h1", "target_h1", 24, 0.52, 0.48),
        ("M15 (15-Min TurnNet)", "p_m15", "target_m15", 4, 0.54, 0.46),
    ]

    ml_rows = []
    for tf_name, prob_col, target_col, fwd_bars, high_l, high_s in tf_configs:
        # In-sample
        valid_is = ~train_df[target_col].isna()
        y_is = train_df.loc[valid_is, target_col].values.astype(int)
        p_is = train_df.loc[valid_is, prob_col].values
        auc_is = roc_auc_score(y_is, p_is)
        acc_is = accuracy_score(y_is, (p_is >= 0.50).astype(int))

        # Out-of-sample
        valid_oos = ~test_df[target_col].isna()
        y_oos = test_df.loc[valid_oos, target_col].values.astype(int)
        p_oos = test_df.loc[valid_oos, prob_col].values
        auc_oos = roc_auc_score(y_oos, p_oos)
        acc_oos = accuracy_score(y_oos, (p_oos >= 0.50).astype(int))
        brier_oos = brier_score_loss(y_oos, p_oos)
        loss_oos = log_loss(y_oos, p_oos)

        # High-conviction slice
        hc_mask = (p_oos >= high_l) | (p_oos <= high_s)
        hc_acc = accuracy_score(y_oos[hc_mask], (p_oos[hc_mask] >= 0.50).astype(int)) if hc_mask.sum() > 0 else 0.0
        hc_cov = hc_mask.mean() * 100.0

        ml_rows.append({
            "Timeframe": tf_name,
            "Horizon": f"{fwd_bars*15/60:.0f} Hours" if fwd_bars < 96 else (f"{fwd_bars*15/60/24:.0f} Days" if fwd_bars >= 96 else f"{fwd_bars*15}m"),
            "IS AUC": f"{auc_is:.4f}",
            "IS Acc": f"{acc_is*100:.1f}%",
            "OOS AUC": f"{auc_oos:.4f}",
            "OOS Acc": f"{acc_oos*100:.1f}%",
            "OOS High-Conv Acc": f"{hc_acc*100:.1f}%",
            "Coverage": f"{hc_cov:.1f}%",
            "Brier Score": f"{brier_oos:.4f}"
        })

    ml_table = pd.DataFrame(ml_rows)
    print("\n--- SECTION 1: MACHINE LEARNING PREDICTIVE TELEMETRY ACROSS 4 TIMEFRAMES ---")
    print(ml_table.to_string(index=False))

    # 2. Trading Backtest Matrix across 4 Timeframes + Combinations
    print("\n--- SECTION 2: TRADING BACKTEST PERFORMANCE (30% OUT-OF-SAMPLE, 1.22 YEARS) ---")
    print("Geometry: SL 20p / TP 40p (1:2.0 Risk-to-Reward) | Institutional Spread: 1.2 pips | Cooldown: 1 bar")

    trade_configs = [
        ("D1 Standalone Trend (Long P>=0.51 / Short P<=0.49)",
         lambda d: (d["p_d1"] >= 0.51) & (~d["is_asia"]) & (~d["is_blackout"]),
         lambda d: (d["p_d1"] <= 0.49) & (~d["is_asia"]) & (~d["is_blackout"]),
         48),
        ("H4 Standalone Tide (Long P>=0.51 / Short P<=0.49)",
         lambda d: (d["p_h4"] >= 0.51) & (~d["is_asia"]) & (~d["is_blackout"]),
         lambda d: (d["p_h4"] <= 0.49) & (~d["is_asia"]) & (~d["is_blackout"]),
         32),
        ("H1 Standalone Wave (Long P>=0.51 / Short P<=0.49)",
         lambda d: (d["p_h1"] >= 0.51) & (~d["is_asia"]) & (~d["is_blackout"]),
         lambda d: (d["p_h1"] <= 0.49) & (~d["is_asia"]) & (~d["is_blackout"]),
         24),
        ("M15 Standalone Turn (Long P>=0.54 / Short P<=0.46)",
         lambda d: (d["p_m15"] >= 0.54) & (~d["is_asia"]) & (~d["is_blackout"]),
         lambda d: (d["p_m15"] <= 0.46) & (~d["is_asia"]) & (~d["is_blackout"]),
         16),
        ("SNIPER MTF ALIGN: H4 + H1 Concordant",
         lambda d: (d["p_h4"] >= 0.50) & (d["p_h1"] >= 0.50) & (d["p_m15"] >= 0.53) & (~d["is_asia"]) & (~d["is_blackout"]),
         lambda d: (d["p_h4"] <= 0.50) & (d["p_h1"] <= 0.50) & (d["p_m15"] <= 0.47) & (~d["is_asia"]) & (~d["is_blackout"]),
         24),
        ("SNIPER ARCHITECTURE 2: Deep Pullback Value Setup",
         lambda d: (d["setup_deep_pullback_long"] | d["setup_counter_daily_long"]) & (d["p_m3"] >= 0.45) & (~d["is_asia"]) & (~d["is_blackout"]),
         lambda d: (d["setup_deep_pullback_short"] | d["setup_counter_daily_short"]) & (d["p_m3"] >= 0.45) & (~d["is_asia"]) & (~d["is_blackout"]),
         32),
        ("FULL 4-TF QUADRUPLE CONFLUENCE (D1 + H4 + H1 + M15)",
         lambda d: (d["p_d1"] >= 0.50) & (d["p_h4"] >= 0.50) & (d["p_h1"] >= 0.50) & (d["p_m15"] >= 0.53) & (~d["is_asia"]) & (~d["is_blackout"]),
         lambda d: (d["p_d1"] <= 0.50) & (d["p_h4"] <= 0.50) & (d["p_h1"] <= 0.50) & (d["p_m15"] <= 0.47) & (~d["is_asia"]) & (~d["is_blackout"]),
         24),
    ]

    trade_rows = []
    opens_oos = test_df["open"].values
    highs_oos = test_df["high"].values
    lows_oos = test_df["low"].values
    closes_oos = test_df["close"].values

    opens_is = train_df["open"].values
    highs_is = train_df["high"].values
    lows_is = train_df["low"].values
    closes_is = train_df["close"].values

    for name, buy_fn, sell_fn, max_h in trade_configs:
        sig_is = np.zeros(len(train_df), dtype=int)
        sig_is[buy_fn(train_df)] = 1
        sig_is[sell_fn(train_df)] = -1

        sig_oos = np.zeros(len(test_df), dtype=int)
        sig_oos[buy_fn(test_df)] = 1
        sig_oos[sell_fn(test_df)] = -1

        r_is = fast_sim(opens_is, highs_is, lows_is, closes_is, sig_is, sl_pips=20.0, tp_pips=40.0, max_hold=max_h)
        r_oos = fast_sim(opens_oos, highs_oos, lows_oos, closes_oos, sig_oos, sl_pips=20.0, tp_pips=40.0, max_hold=max_h)

        trade_rows.append({
            "Strategy Configuration": name,
            "IS Trades": r_is["trades"],
            "IS WR": f"{r_is['wr']:.1f}%",
            "IS PF": f"{r_is['pf']:.2f}",
            "OOS Trades": r_oos["trades"],
            "OOS WR": f"{r_oos['wr']:.1f}%",
            "OOS PF": f"{r_oos['pf']:.2f}",
            "OOS Net R": f"{r_oos['net_r']:+.2f}R",
            "OOS Pips": f"{r_oos['net_pips']:+.1f}p",
            "Max DD": f"-{r_oos['max_dd_r']:.1f}R",
            "BUY WR (Tr)": f"{r_oos['long_wr']:.1f}% ({r_oos['long_trades']})",
            "SELL WR (Tr)": f"{r_oos['short_wr']:.1f}% ({r_oos['short_trades']})"
        })

    trade_table = pd.DataFrame(trade_rows)
    print(trade_table.to_string(index=False))

    # Save results to CSV for permanent reference
    trade_table.to_csv(PROJECT_ROOT / "research" / "usdcad_sniper_4tf_stats.csv", index=False)
    print(f"\n[SUCCESS] Detailed audit exported to: {PROJECT_ROOT / 'research' / 'usdcad_sniper_4tf_stats.csv'}")

if __name__ == "__main__":
    main()
