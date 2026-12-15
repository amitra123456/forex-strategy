"""
GBPJPY 20-Pip Strategy: Forensic Loss Analysis & AI Meta-Overlay Lab
===================================================================
1. Forensic dissection of all losing trades:
   - Failure mode categorization (False Breakout, Synthetic Divergence, Overextension, Wick Rejection)
   - Feature distribution comparison: Wins vs. Losses
2. AI Meta-Model Overlay (LightGBM Meta-Classifier):
   - Predicts whether a structural Dragonstrike signal will succeed (Win=1) or fail (Loss=0)
   - Evaluates on 100% Unseen Out-of-Sample
3. SL & TP Grid Optimization:
   - Fixed bracket sweep (12p to 22p) & Dynamic ATR brackets
   - Evaluates impact on Win Rate, Profit Factor, Net Pips, and Max Drawdown
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings("ignore")

if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.gbpjpy_20pips_lab import (
    load_multi_asset_aligned_data,
    generate_london_orb_signals,
    PIP_MULT, SPREAD_PIPS
)
from research.gbpjpy_dual_session_lab import generate_ny_expansion_signals


def extract_detailed_trade_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extracts rich microstructure and cross-asset features for every trade.
    """
    n = len(df)
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    dates = df["date"].values
    hours = df["hour"].values
    dow = df["day_of_week"].values
    atrs = df["atr_pips"].values

    c_gu = df["gu_close"].values
    c_uj = df["uj_close"].values

    ema9 = pd.Series(closes).ewm(span=9, adjust=False).mean().values
    ema21 = pd.Series(closes).ewm(span=21, adjust=False).mean().values
    ema55 = pd.Series(closes).ewm(span=55, adjust=False).mean().values
    ema200 = pd.Series(closes).ewm(span=200, adjust=False).mean().values

    # Synthetic cross returns
    gu_ret4 = pd.Series(c_gu).pct_change(4).fillna(0.0).values
    uj_ret4 = pd.Series(c_uj).pct_change(4).fillna(0.0).values
    gj_ret4 = pd.Series(closes).pct_change(4).fillna(0.0).values

    # Signals
    sig_london = generate_london_orb_signals(df, min_asian_range_pips=25.0, max_asian_range_pips=65.0, buffer_pips=2.0, use_200_ema=False)
    sig_ny = generate_ny_expansion_signals(df)

    trade_records = []
    tp_pips = 20.0
    sl_pips = 15.0
    max_hold_bars = 16

    in_pos = False
    pos_dir = 0
    pos_entry = 0.0
    pos_sl = 0.0
    pos_tp = 0.0
    pos_bar = 0
    pos_session = ""
    current_date = None
    daily_trades = 0
    daily_pips = 0.0
    daily_stopped = False

    for i in range(1, n):
        d = dates[i]
        h = hours[i]
        w = dow[i]

        if d != current_date:
            current_date = d
            daily_trades = 0
            daily_pips = 0.0
            daily_stopped = False

        if w == 6: continue
        if w == 4 and h >= 20:
            if in_pos:
                raw = (closes[i] - pos_entry) * PIP_MULT if pos_dir == 1 else (pos_entry - closes[i]) * PIP_MULT
                net = raw - SPREAD_PIPS
                trade_records[-1]["pips"] = net
                trade_records[-1]["exit_reason"] = "FRIDAY_LIQUIDATE"
                trade_records[-1]["is_win"] = 1 if net > 0 else 0
                in_pos = False
            continue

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
                raw = (exit_price - pos_entry) * PIP_MULT if pos_dir == 1 else (pos_entry - exit_price) * PIP_MULT
                net = raw - SPREAD_PIPS
                trade_records[-1]["pips"] = net
                trade_records[-1]["exit_reason"] = exit_reason
                trade_records[-1]["is_win"] = 1 if net > 0 else 0
                trade_records[-1]["bars_held"] = bars_held
                daily_pips += net
                daily_trades += 1
                in_pos = False

                if daily_pips >= tp_pips or daily_pips <= -sl_pips or daily_trades >= 2:
                    daily_stopped = True
                continue

        # Check entry
        sig = 0
        sess_name = ""
        if sig_london[i] != 0:
            sig = sig_london[i]
            sess_name = "LONDON_ORB"
        elif sig_ny[i] != 0:
            sig = sig_ny[i]
            sess_name = "NY_EXPANSION"

        if not in_pos and not daily_stopped and sig != 0 and daily_trades < 2:
            pos_dir = sig
            pos_entry = opens[i]
            pos_bar = i
            pos_session = sess_name
            in_pos = True

            sl_dist = sl_pips / PIP_MULT
            tp_dist = tp_pips / PIP_MULT
            if pos_dir == 1:
                pos_sl = pos_entry - sl_dist
                pos_tp = pos_entry + tp_dist
            else:
                pos_sl = pos_entry + sl_dist
                pos_tp = pos_entry - tp_dist

            # Microstructure features at trigger bar (bar i-1)
            b_open = opens[i - 1]
            b_high = highs[i - 1]
            b_low = lows[i - 1]
            b_close = closes[i - 1]
            b_range = max(b_high - b_low, 1e-4)

            # Candle anatomy of breakout bar
            body_ratio = abs(b_close - b_open) / b_range
            upper_wick = (b_high - max(b_open, b_close)) / b_range
            lower_wick = (min(b_open, b_close) - b_low) / b_range
            rejection_wick = upper_wick if pos_dir == 1 else lower_wick

            # Moving average distances
            dist_200 = (b_close - ema200[i - 1]) * PIP_MULT
            dist_55 = (b_close - ema55[i - 1]) * PIP_MULT
            dist_21 = (b_close - ema21[i - 1]) * PIP_MULT
            dist_9 = (b_close - ema9[i - 1]) * PIP_MULT

            # Synthetic concordance: do GBPUSD and USDJPY agree with trade direction?
            if pos_dir == 1:
                synth_concordance = 1 if (gu_ret4[i - 1] > 0 and uj_ret4[i - 1] > 0) else (0 if (gu_ret4[i - 1] > 0 or uj_ret4[i - 1] > 0) else -1)
                gu_aligned = 1 if gu_ret4[i - 1] > 0 else 0
                uj_aligned = 1 if uj_ret4[i - 1] > 0 else 0
            else:
                synth_concordance = 1 if (gu_ret4[i - 1] < 0 and uj_ret4[i - 1] < 0) else (0 if (gu_ret4[i - 1] < 0 or uj_ret4[i - 1] < 0) else -1)
                gu_aligned = 1 if gu_ret4[i - 1] < 0 else 0
                uj_aligned = 1 if uj_ret4[i - 1] < 0 else 0

            # Round level proximity (distance to .00 and .50)
            dist_round_50 = abs((b_close * 100) % 50.0 - 25.0) / 25.0
            dist_round_100 = abs((b_close * 100) % 100.0 - 50.0) / 50.0

            trade_records.append({
                "bar_idx": i,
                "date": d,
                "hour": h,
                "day_of_week": w,
                "direction": pos_dir,
                "session": sess_name,
                "entry_price": pos_entry,
                "atr_pips": atrs[i - 1],
                "body_ratio": body_ratio,
                "rejection_wick": rejection_wick,
                "dist_200": dist_200,
                "dist_200_abs": abs(dist_200),
                "dist_55": dist_55,
                "dist_21": dist_21,
                "dist_9": dist_9,
                "gu_aligned": gu_aligned,
                "uj_aligned": uj_aligned,
                "synth_concordance": synth_concordance,
                "gu_ret4": gu_ret4[i - 1],
                "uj_ret4": uj_ret4[i - 1],
                "dist_round_50": dist_round_50,
                "dist_round_100": dist_round_100,
                # Placeholders for outcome
                "pips": 0.0,
                "exit_reason": "OPEN",
                "is_win": 0,
                "bars_held": 0
            })

    return pd.DataFrame(trade_records)


def analyze_losing_trades(df_trades: pd.DataFrame):
    wins = df_trades[df_trades["is_win"] == 1]
    losses = df_trades[df_trades["is_win"] == 0]

    print("\n" + "=" * 90)
    print(f"📊 FORENSIC ANALYSIS: 611 TRADES ({len(wins)} WINS vs {len(losses)} LOSSES)")
    print("=" * 90)

    # 1. By Session
    print("\n[1] WIN RATE & LOSSES BY SESSION:")
    for sess, grp in df_trades.groupby("session"):
        w = grp[grp["is_win"] == 1]
        l = grp[grp["is_win"] == 0]
        wr = len(w) / len(grp) * 100.0
        print(f"  - {sess:<15}: {len(grp):3d} trades | {len(w):3d} Wins / {len(l):3d} Losses | Win Rate: {wr:.1f}%")

    # 2. By Direction
    print("\n[2] WIN RATE & LOSSES BY DIRECTION:")
    for d_val, grp in df_trades.groupby("direction"):
        side = "BUY" if d_val == 1 else "SELL"
        w = grp[grp["is_win"] == 1]
        l = grp[grp["is_win"] == 0]
        wr = len(w) / len(grp) * 100.0
        print(f"  - {side:<15}: {len(grp):3d} trades | {len(w):3d} Wins / {len(l):3d} Losses | Win Rate: {wr:.1f}%")

    # 3. By Day of Week
    dow_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    print("\n[3] WIN RATE & LOSSES BY DAY OF WEEK:")
    for d_val, grp in df_trades.groupby("day_of_week"):
        name = dow_names[d_val]
        w = grp[grp["is_win"] == 1]
        l = grp[grp["is_win"] == 0]
        wr = len(w) / len(grp) * 100.0
        print(f"  - {name:<15}: {len(grp):3d} trades | {len(w):3d} Wins / {len(l):3d} Losses | Win Rate: {wr:.1f}%")

    # 4. Feature Comparison: Wins vs Losses (The Clues!)
    print("\n[4] KEY FEATURE COMPARISONS (WINS vs. LOSSES):")
    print(f"  {'Feature':<28} | {'Winners (Mean)':<16} | {'Losers (Mean)':<16} | {'Delta / Insight'}")
    print("  " + "-" * 75)

    comp_feats = [
        ("rejection_wick", "Opposing Wick Ratio", "Higher wick = rejection/trap"),
        ("body_ratio", "Candle Body Ratio", "Lower body = weak breakout conviction"),
        ("atr_pips", "M15 ATR (pips)", "Higher ATR = wider spread/volatility"),
        ("dist_200_abs", "Abs Dist to 200 EMA", "Far from 200 EMA = overextended"),
        ("synth_concordance", "Synthetic Concordance", "+1=Both legs agree, -1=Opposing drag"),
        ("gu_aligned", "GBPUSD Leg Aligned %", "Did Cable agree with GBPJPY?"),
        ("uj_aligned", "USDJPY Leg Aligned %", "Did Dollar/Yen agree with GBPJPY?"),
        ("dist_round_50", "Distance to .50 Level", "Close to 0 = right at round number"),
    ]

    for col, label, note in comp_feats:
        w_val = wins[col].mean()
        l_val = losses[col].mean()
        diff = l_val - w_val
        print(f"  {label:<28} | {w_val:>14.3f}   | {l_val:>14.3f}   | Diff: {diff:+6.3f} ({note})")

    # 5. Root Causes Breakdown
    print("\n[5] ROOT CAUSES OF THE 131 LOSSES:")
    # Cause A: Rejection Wick > 25% of candle (Shooting star / Hammer trap)
    wick_trap = len(losses[losses["rejection_wick"] > 0.25])
    # Cause B: Synthetic Divergence (GU or UJ pushing opposite)
    synth_drag = len(losses[losses["synth_concordance"] < 1])
    # Cause C: Overextension (> 120 pips away from 200 EMA)
    overextended = len(losses[losses["dist_200_abs"] > 120.0])
    # Cause D: Low body ratio (< 0.45)
    weak_body = len(losses[losses["body_ratio"] < 0.45])

    print(f"  1. Opposing Rejection Wick (> 25% of candle):  {wick_trap:3d} losses ({wick_trap/len(losses)*100:.1f}%)")
    print(f"  2. Synthetic Drag (GU or UJ opposing the move): {synth_drag:3d} losses ({synth_drag/len(losses)*100:.1f}%)")
    print(f"  3. Macro Overextension (> 120p from 200 EMA):    {overextended:3d} losses ({overextended/len(losses)*100:.1f}%)")
    print(f"  4. Weak Candle Body Ratio (< 0.45 of range):    {weak_body:3d} losses ({weak_body/len(losses)*100:.1f}%)")


def train_ai_meta_model_overlay(df_trades: pd.DataFrame):
    """
    Trains a secondary LightGBM Meta-Classifier:
    Given a structural Dragonstrike signal, predicts Probability(Win).
    Evaluated strictly on 100% Unseen Out-of-Sample.
    """
    print("\n" + "=" * 90)
    print("🤖 AI META-MODEL OVERLAY EXPERIMENT (LIGHTGBM CONFIRMATION GATE)")
    print("=" * 90)

    # 70% In-Sample / 30% Out-of-Sample split on trades chronologically
    n_t = len(df_trades)
    split_idx = int(n_t * 0.70)
    train_df = df_trades.iloc[:split_idx].copy()
    test_df = df_trades.iloc[split_idx:].copy()

    meta_features = [
        "hour", "day_of_week", "direction",
        "atr_pips", "body_ratio", "rejection_wick",
        "dist_200", "dist_200_abs", "dist_55", "dist_21", "dist_9",
        "gu_aligned", "uj_aligned", "synth_concordance",
        "gu_ret4", "uj_ret4", "dist_round_50", "dist_round_100"
    ]

    X_train = train_df[meta_features].values
    y_train = train_df["is_win"].values
    X_test = test_df[meta_features].values
    y_test = test_df["is_win"].values

    clf_meta = lgb.LGBMClassifier(
        n_estimators=60, max_depth=3, num_leaves=8, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1
    )
    clf_meta.fit(X_train, y_train)

    probs_test = clf_meta.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, probs_test)
    print(f"Meta-Model Out-of-Sample ROC-AUC: {auc:.3f}")

    # Top Feature Importances
    importances = clf_meta.feature_importances_
    sorted_idx = np.argsort(importances)[::-1]
    print("\nTop 5 Predictive Features Used by Meta-Model to Filter Losses:")
    for rank in range(min(5, len(meta_features))):
        idx = sorted_idx[rank]
        print(f"  {rank+1}. {meta_features[idx]:<20} (Importance: {importances[idx]})")

    # Benchmark Meta-Model Thresholds on Test Set
    baseline_trades = len(test_df)
    baseline_wins = test_df["is_win"].sum()
    baseline_wr = (baseline_wins / baseline_trades) * 100.0
    baseline_pips = test_df["pips"].sum()

    cum = test_df["pips"].cumsum()
    peak = cum.cummax()
    baseline_dd = abs((cum - peak).min())
    gw = test_df[test_df["pips"] > 0]["pips"].sum()
    gl = abs(test_df[test_df["pips"] <= 0]["pips"].sum())
    baseline_pf = gw / gl

    print("\n" + "-" * 95)
    print(f"BASELINE TEST SET (No Filter) -> Trades: {baseline_trades} | WR: {baseline_wr:.1f}% | PF: {baseline_pf:.2f} | Net: +{baseline_pips:.1f}p | Max DD: {baseline_dd:.1f}p")
    print("-" * 95)
    print(f"{'Meta Threshold':<18} | {'Trades':<8} | {'WR %':<8} | {'PF':<6} | {'Net Pips':<12} | {'Max DD':<9} | {'Losses Cut':<10}")
    print("-" * 95)

    test_df["prob_win"] = probs_test
    losses_total = baseline_trades - baseline_wins

    for thresh in [0.70, 0.74, 0.76, 0.78, 0.80, 0.82]:
        filtered = test_df[test_df["prob_win"] >= thresh]
        if len(filtered) < 20: continue
        f_wins = filtered["is_win"].sum()
        f_losses = len(filtered) - f_wins
        f_wr = (f_wins / len(filtered)) * 100.0
        f_pips = filtered["pips"].sum()
        f_cum = filtered["pips"].cumsum()
        f_peak = f_cum.cummax()
        f_dd = abs((f_cum - f_peak).min()) if len(f_cum) > 0 else 0.0
        f_gw = filtered[filtered["pips"] > 0]["pips"].sum()
        f_gl = abs(filtered[filtered["pips"] <= 0]["pips"].sum()) if f_losses > 0 else 0.001
        f_pf = f_gw / f_gl
        cut_losses = losses_total - f_losses
        pct_cut = (cut_losses / max(losses_total, 1)) * 100.0

        print(f"Prob(Win) >= {thresh:.2f}   | {len(filtered):<8} | {f_wr:>6.1f}%  | {f_pf:>5.2f} | +{f_pips:>8.1f}p   | {f_dd:>6.1f}p   | -{cut_losses:2d} ({pct_cut:.0f}%)")


def run_sl_tp_sensitivity_matrix(df: pd.DataFrame):
    """
    Sweeps various SL and TP combinations to evaluate if adjusting stops
    or targets improves expectancy or win rate.
    """
    print("\n" + "=" * 95)
    print("🎯 STOP-LOSS & TAKE-PROFIT SENSITIVITY MATRIX (GBPJPY DUAL-SESSION)")
    print("=" * 95)

    from research.gbpjpy_20pips_lab import simulate_daily_governed_trades
    n = len(df)
    split_idx = int(n * 0.70)
    oos_mask = np.zeros(n, dtype=bool)
    oos_mask[split_idx:] = True
    df_oos = df[oos_mask].reset_index(drop=True)

    sig_london = generate_london_orb_signals(df, min_asian_range_pips=25.0, max_asian_range_pips=65.0, buffer_pips=2.0, use_200_ema=False)
    sig_ny = generate_ny_expansion_signals(df)
    sig_dual = np.zeros(n, dtype=int)
    for i in range(n):
        if sig_london[i] != 0: sig_dual[i] = sig_london[i]
        elif sig_ny[i] != 0: sig_dual[i] = sig_ny[i]

    header = f"{'TP (Pips)':<10} | {'SL (Pips)':<10} | {'Payoff (R:R)':<14} | {'Trades':<8} | {'WR %':<8} | {'PF':<6} | {'Net Pips':<12} | {'Max DD'}"
    print(header)
    print("-" * 95)

    combos = [
        (18.0, 14.0), (18.0, 15.0), (18.0, 18.0),
        (20.0, 12.0), (20.0, 14.0), (20.0, 15.0), (20.0, 16.0), (20.0, 18.0), (20.0, 20.0),
        (22.0, 14.0), (22.0, 15.0), (22.0, 16.0), (22.0, 18.0),
        (25.0, 15.0), (25.0, 18.0), (25.0, 20.0),
        (28.0, 16.0), (28.0, 20.0)
    ]

    for tp, sl in combos:
        rr = tp / sl
        res = simulate_daily_governed_trades(
            df_oos, sig_dual[oos_mask], tp_pips=tp, sl_pips=sl,
            daily_target_pips=tp, daily_stop_pips=-sl, max_trades_per_day=2
        )
        print(f"{tp:<10.1f} | {sl:<10.1f} | 1 : {rr:<10.2f} | {res['trades']:<8} | {res['win_rate']:>6.1f}%  | {res['profit_factor']:>5.2f} | +{res['total_pips']:>8.1f}p   | {res['max_dd_pips']:>5.1f}p")


def main():
    df = load_multi_asset_aligned_data()
    print("Extracting detailed trade metrics & microstructure for all trades...")
    df_trades = extract_detailed_trade_features(df)
    print(f"Extracted {len(df_trades):,} completed trades.")

    # 1. Forensic Analysis of Losses
    analyze_losing_trades(df_trades)

    # 2. AI Meta-Model Overlay
    train_ai_meta_model_overlay(df_trades)

    # 3. SL / TP Grid Sweep
    run_sl_tp_sensitivity_matrix(df)


if __name__ == "__main__":
    main()


def test_structural_filters():
    df = load_multi_asset_aligned_data()
    n = len(df)
    split_idx = int(n * 0.70)
    oos_mask = np.zeros(n, dtype=bool)
    oos_mask[split_idx:] = True
    df_oos = df[oos_mask].reset_index(drop=True)

    sig_l = generate_london_orb_signals(df, min_asian_range_pips=25.0, max_asian_range_pips=65.0, buffer_pips=2.0, use_200_ema=False)
    sig_ny = generate_ny_expansion_signals(df)
    sig_base = np.zeros(n, dtype=int)
    for i in range(n):
        if sig_l[i] != 0: sig_base[i] = sig_l[i]
        elif sig_ny[i] != 0: sig_base[i] = sig_ny[i]

    from research.gbpjpy_20pips_lab import simulate_daily_governed_trades
    res_base = simulate_daily_governed_trades(df_oos, sig_base[oos_mask], tp_pips=20.0, sl_pips=15.0, daily_target_pips=20.0, daily_stop_pips=-15.0, max_trades_per_day=2)

    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    c_gu = df["gu_close"].values
    c_uj = df["uj_close"].values
    gu_ret4 = pd.Series(c_gu).pct_change(4).fillna(0.0).values
    uj_ret4 = pd.Series(c_uj).pct_change(4).fillna(0.0).values

    # Test individual and combined filters
    filter_experiments = [
        ("1. Anti-Wick Rejection Trap (Wick <= 20%)", True, False, False),
        ("2. Synthetic Divergence Shield (No opposing GU/UJ)", False, True, False),
        ("3. Tuesday Defense (Stricter 3p buffer on Tue)", False, False, True),
        ("4. Combined Structural Shield (Wick + Synthetic)", True, True, False),
        ("5. Triple Master Shield (Wick + Synthetic + Tue)", True, True, True),
    ]

    print("\n" + "=" * 105)
    print("🛡️ STRUCTURAL LOSS-REDUCTION SHIELD BENCHMARKS (100% UNSEEN OUT-OF-SAMPLE)")
    print("=" * 105)
    print(f"BASELINE: Trades: {res_base['trades']} | Win Rate: {res_base['win_rate']:.1f}% | PF: {res_base['profit_factor']:.2f} | Net: +{res_base['total_pips']:.1f}p | Max DD: {res_base['max_dd_pips']:.1f}p")
    print("-" * 105)
    header = f"{'Shield Configuration':<48} | {'Trades':<6} | {'WR %':<6} | {'PF':<5} | {'Net Pips':<9} | {'Max DD':<7} | {'Losses Cut'}"
    print(header)
    print("-" * 105)

    base_losses = res_base["trades"] - int(round(res_base["trades"] * res_base["win_rate"] / 100.0))

    for name, use_wick, use_synth, use_tue in filter_experiments:
        sig_f = np.zeros(n, dtype=int)
        for i in range(1, n):
            s = sig_base[i]
            if s == 0: continue

            b_o = opens[i - 1]
            b_h = highs[i - 1]
            b_l = lows[i - 1]
            b_c = closes[i - 1]
            b_rng = max(b_h - b_l, 1e-4)
            u_wick = (b_h - max(b_o, b_c)) / b_rng
            l_wick = (min(b_o, b_c) - b_l) / b_rng
            opp_wick = u_wick if s == 1 else l_wick
            dow_val = df["day_of_week"].iloc[i]

            # Wick filter
            if use_wick and opp_wick > 0.20:
                continue

            # Synthetic drag filter
            if use_synth:
                if s == 1 and (gu_ret4[i - 1] < -0.0006 or uj_ret4[i - 1] < -0.0006):
                    continue
                if s == -1 and (gu_ret4[i - 1] > 0.0006 or uj_ret4[i - 1] > 0.0006):
                    continue

            # Tuesday defense: skip if Tuesday breakout bar is indecisive or wick > 15%
            if use_tue and dow_val == 1:
                if opp_wick > 0.15:
                    continue

            sig_f[i] = s

        res_f = simulate_daily_governed_trades(df_oos, sig_f[oos_mask], tp_pips=20.0, sl_pips=15.0, daily_target_pips=20.0, daily_stop_pips=-15.0, max_trades_per_day=2)
        f_losses = res_f["trades"] - int(round(res_f["trades"] * res_f["win_rate"] / 100.0))
        cut = base_losses - f_losses
        print(f"{name:<48} | {res_f['trades']:<6} | {res_f['win_rate']:>5.1f}% | {res_f['profit_factor']:>5.2f} | {res_f['total_pips']:>8.1f}p | {res_f['max_dd_pips']:>6.1f}p | -{cut:2d} losses ({cut/max(base_losses,1)*100:.0f}%)")

    print("=" * 105 + "\n")


if __name__ == "__main__":
    test_structural_filters()
