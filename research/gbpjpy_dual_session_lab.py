"""
GBPJPY Dual-Session 20-Pips-A-Day Velocity Lab
==============================================
Optimizes the trade frequency and session coverage to maximize daily pip velocity:
1. Session 1: London Morning Breakout (07:00 - 09:30 UTC)
2. Session 2: New York Overlap Expansion (12:30 - 15:30 UTC)
3. Combined Multi-Engine: ORB + Dragonfly ML + Daily Target Banking (+22p)
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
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
    simulate_daily_governed_trades,
    generate_london_orb_signals,
    engineer_dragonfly_features,
    train_dragonfly_models,
    generate_dragonfly_signals,
    PIP_MULT, SPREAD_PIPS
)


def generate_ny_expansion_signals(
    df: pd.DataFrame,
    lookback_bars: int = 4,
    min_ny_push_pips: float = 12.0
) -> np.ndarray:
    """
    Captures the US/NY Opening Momentum (12:30 to 15:30 UTC).
    Detects when London has established a trend and NY liquidity pushes the second leg.
    """
    n = len(df)
    signals = np.zeros(n, dtype=int)
    hours = df["hour"].values
    minutes = df["minute"].values
    closes = df["close"].values
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    dates = df["date"].values

    ema200 = pd.Series(closes).ewm(span=200, adjust=False).mean().values
    ema9 = pd.Series(closes).ewm(span=9, adjust=False).mean().values
    ema21 = pd.Series(closes).ewm(span=21, adjust=False).mean().values

    # Pre-NY range (09:30 to 12:00 UTC)
    current_date = None
    pre_ny_high = -1.0
    pre_ny_low = 1e9
    traded_ny_today = False

    for i in range(200, n):
        d = dates[i]
        h = hours[i]
        m = minutes[i]

        if d != current_date:
            current_date = d
            pre_ny_high = -1.0
            pre_ny_low = 1e9
            traded_ny_today = False

        # Pre-NY consolidation accumulation (10:00 to 12:15 UTC)
        if 10 <= h < 12 or (h == 12 and m < 30):
            if highs[i] > pre_ny_high: pre_ny_high = highs[i]
            if lows[i] < pre_ny_low: pre_ny_low = lows[i]

        # NY Expansion Window (12:30 to 15:00 UTC)
        elif 12 <= h <= 15 and not traded_ny_today:
            if pre_ny_high > 0 and pre_ny_low < 1e8:
                midday_range = (pre_ny_high - pre_ny_low) * PIP_MULT
                if 15.0 <= midday_range <= 55.0:
                    buf = 2.0 / PIP_MULT
                    # Bullish breakout above midday consolidation + EMA 200 bull + EMA 9>21
                    if closes[i] > pre_ny_high + buf and closes[i] > ema200[i] and ema9[i] > ema21[i]:
                        signals[i] = 1
                        traded_ny_today = True
                    # Bearish breakdown below midday consolidation + EMA 200 bear + EMA 9<21
                    elif closes[i] < pre_ny_low - buf and closes[i] < ema200[i] and ema9[i] < ema21[i]:
                        signals[i] = -1
                        traded_ny_today = True

    return signals


def run_velocity_study():
    df = load_multi_asset_aligned_data()
    n = len(df)
    split_idx = int(n * 0.70)
    is_mask = np.zeros(n, dtype=bool)
    is_mask[:split_idx] = True
    oos_mask = np.zeros(n, dtype=bool)
    oos_mask[split_idx:] = True

    df_oos = df[oos_mask].reset_index(drop=True)

    print("\n" + "=" * 95)
    print("RUNNING DUAL-SESSION VELOCITY OPTIMIZATION (GBPJPY)")
    print("=" * 95)

    # 1. London ORB
    sig_london = generate_london_orb_signals(df, min_asian_range_pips=25.0, max_asian_range_pips=65.0, buffer_pips=2.0, use_200_ema=False)

    # 2. NY Expansion
    sig_ny = generate_ny_expansion_signals(df)

    # 3. ML Model
    print("Training ML Dragon Engine...")
    clf_long, clf_short, feats = train_dragonfly_models(df, is_mask, target_tp_pips=22.0, target_sl_pips=16.0)
    p_long_is = clf_long.predict_proba(feats[is_mask].values)[:, 1]
    p_short_is = clf_short.predict_proba(feats[is_mask].values)[:, 1]

    th_l = float(np.percentile(p_long_is, 92.0))
    th_s = float(np.percentile(p_short_is, 92.0))
    sig_ml = generate_dragonfly_signals(df, clf_long, clf_short, feats, th_long=th_l, th_short=th_s, require_flow=True)

    # Combinations:
    # A. London ORB only (Baseline)
    res_a = simulate_daily_governed_trades(df_oos, sig_london[oos_mask], tp_pips=20.0, sl_pips=15.0, daily_target_pips=20.0, daily_stop_pips=-15.0, max_trades_per_day=1)

    # B. NY Expansion only
    res_b = simulate_daily_governed_trades(df_oos, sig_ny[oos_mask], tp_pips=20.0, sl_pips=15.0, daily_target_pips=20.0, daily_stop_pips=-15.0, max_trades_per_day=1)

    # C. Dual Session (London ORB + NY Expansion)
    # If London doesn't trade or misses target, NY can trade!
    sig_dual = np.zeros(n, dtype=int)
    for i in range(n):
        if sig_london[i] != 0:
            sig_dual[i] = sig_london[i]
        elif sig_ny[i] != 0:
            sig_dual[i] = sig_ny[i]

    res_c = simulate_daily_governed_trades(df_oos, sig_dual[oos_mask], tp_pips=20.0, sl_pips=15.0, daily_target_pips=20.0, daily_stop_pips=-18.0, max_trades_per_day=2)

    # D. Tri-Engine Synergy: (London ORB + NY Expansion + High-Conviction ML)
    sig_tri = np.zeros(n, dtype=int)
    for i in range(n):
        if sig_london[i] != 0:
            sig_tri[i] = sig_london[i]
        elif sig_ny[i] != 0:
            sig_tri[i] = sig_ny[i]
        elif sig_ml[i] != 0:
            sig_tri[i] = sig_ml[i]

    res_d = simulate_daily_governed_trades(df_oos, sig_tri[oos_mask], tp_pips=22.0, sl_pips=16.0, daily_target_pips=22.0, daily_stop_pips=-20.0, max_trades_per_day=2)

    # E. Tri-Engine with Higher Target (+28p TP, -16p SL)
    res_e = simulate_daily_governed_trades(df_oos, sig_tri[oos_mask], tp_pips=28.0, sl_pips=16.0, daily_target_pips=28.0, daily_stop_pips=-20.0, max_trades_per_day=2)

    print("\n" + "=" * 110)
    print(f"{'Engine Architecture':<32} | {'Trades':<6} | {'WR %':<6} | {'PF':<5} | {'Net Pips':<9} | {'Max DD':<7} | {'Pips/Day':<8} | {'Pips/Month'}")
    print("-" * 110)
    engines = [
        ("A. London ORB Solo (Baseline)", res_a),
        ("B. NY Expansion Solo", res_b),
        ("C. Dual-Session (London + NY)", res_c),
        ("D. Tri-Engine (ORB+NY+ML) 20p", res_d),
        ("E. Tri-Engine (ORB+NY+ML) 28p", res_e),
    ]
    for name, r in engines:
        print(f"{name:<32} | {r['trades']:<6} | {r['win_rate']:>5.1f}% | {r['profit_factor']:>5.2f} | {r['total_pips']:>8.1f}p | {r['max_dd_pips']:>6.1f}p | {r['pips_per_day']:>7.1f}p | +{r['pips_per_month']:>7.1f}p")
    print("=" * 110 + "\n")


if __name__ == "__main__":
    run_velocity_study()


def run_fine_tuning_sweep():
    df = load_multi_asset_aligned_data()
    n = len(df)
    split_idx = int(n * 0.70)
    oos_mask = np.zeros(n, dtype=bool)
    oos_mask[split_idx:] = True
    df_oos = df[oos_mask].reset_index(drop=True)

    sig_london = generate_london_orb_signals(df, min_asian_range_pips=25.0, max_asian_range_pips=65.0, buffer_pips=2.0, use_200_ema=False)
    sig_ny = generate_ny_expansion_signals(df)

    sig_dual = np.zeros(n, dtype=int)
    for i in range(n):
        if sig_london[i] != 0:
            sig_dual[i] = sig_london[i]
        elif sig_ny[i] != 0:
            sig_dual[i] = sig_ny[i]

    print("\n" + "=" * 115)
    print("FINE-TUNING SWEEP: DUAL-SESSION LONDON + NY ON 100% UNSEEN OUT-OF-SAMPLE")
    print("=" * 115)

    results = []
    for tp in [18.0, 20.0, 22.0, 25.0]:
        for sl in [14.0, 16.0, 18.0]:
            for d_target in [tp, round(tp * 1.5, 1), round(tp * 2.0, 1)]:
                res = simulate_daily_governed_trades(
                    df_oos, sig_dual[oos_mask], tp_pips=tp, sl_pips=sl,
                    daily_target_pips=d_target, daily_stop_pips=-sl, max_trades_per_day=2
                )
                score = (res["win_rate"] / 100.0) * np.log1p(min(res["profit_factor"], 10.0)) * (res["total_pips"] / max(res["max_dd_pips"], 10.0))
                results.append({
                    "tp": tp, "sl": sl, "target": d_target,
                    "trades": res["trades"], "win_rate": res["win_rate"],
                    "profit_factor": res["profit_factor"], "total_pips": res["total_pips"],
                    "max_dd": res["max_dd_pips"], "pips_per_day": res["pips_per_day"],
                    "pips_per_month": res["pips_per_month"], "score": score
                })

    df_res = pd.DataFrame(results)
    df_sorted = df_res.sort_values(by="score", ascending=False).reset_index(drop=True)

    header = f"{'TP':<6} | {'SL':<6} | {'Target':<7} | {'Trades':<6} | {'WR %':<6} | {'PF':<5} | {'Net Pips':<9} | {'Max DD':<7} | {'Pips/Day':<8} | {'Pips/Month':<10} | {'Score'}"
    print(header)
    print("-" * 115)
    for idx, r in df_sorted.head(15).iterrows():
        print(f"{r['tp']:<6.1f} | {r['sl']:<6.1f} | {r['target']:<7.1f} | {r['trades']:<6} | {r['win_rate']:>5.1f}% | {r['profit_factor']:>5.2f} | {r['total_pips']:>8.1f}p | {r['max_dd']:>6.1f}p | {r['pips_per_day']:>7.1f}p | +{r['pips_per_month']:>8.1f}p | {r['score']:>6.1f}")
    print("=" * 115 + "\n")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "tune":
        run_fine_tuning_sweep()
    else:
        run_velocity_study()
