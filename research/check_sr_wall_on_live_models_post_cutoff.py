r"""
Checks two crucial questions on STRICT 2015-2022 IN-SAMPLE (zero OOS peeking):
1. At confirmed M15 Swing S/R walls, is the true unconditional / trend-conditioned gross edge
   CONTINUATION (breakout through the swing high/low) or REVERSAL (bounce off the swing high/low)?
2. On our actual live bot signals in the strictly blind post-training window (>= 2026-10-06 to 2026-11-17),
   what happens when an M1+M3 or EEI signal fires right into an M15 S/R wall?
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import MetaTrader5 as mt5

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.mt5_feed import initialize_mt5, mt5_server_ts_to_utc_series
from analysis.simulation_engine import compute_ml_probabilities, compute_model3_probabilities
from research.stage1_m15_sr_wall_is_2015_2022 import compute_pivot_arrays, eval_sr_rules_at_bar
import json


def test_post_cutoff_live_m1_m3():
    if not initialize_mt5():
        print("MT5 init failed")
        return

    with open(PROJECT_ROOT / "trading" / "dual_config.json", "r", encoding="utf-8") as f:
        dcfg = json.load(f)

    pairs = [
        ("EURUSD", 0.0001, 0.8),
        ("GBPUSD", 0.0001, 1.0),
        ("USDJPY", 0.01,   0.8),
        ("EURJPY", 0.01,   1.2),
        ("GBPJPY", 0.01,   1.6),
        ("USDCAD", 0.0001, 1.0),
        ("AUDUSD", 0.0001, 0.9),
        ("XAUUSD", 0.10,   3.0),
    ]

    # Blind window strictly AFTER models' 2026-10-05 training cutoff (~3,000 M15 bars = ~6 weeks)
    cutoff_utc = pd.Timestamp("2026-10-06 00:00:00", tz="UTC")

    rule_trades = {r: [] for r in range(0, 7)}
    vetoed_outcomes = {r: [] for r in range(1, 7)}

    for sym, pip_sz, spr in pairs:
        mt5.symbol_select(sym, True)
        rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_M15, 0, 3500)
        if rates is None or len(rates) < 600:
            continue
        df = pd.DataFrame(rates)
        df["time"] = mt5_server_ts_to_utc_series(df["time"])
        if "tick_volume" in df.columns and "volume" not in df.columns:
            df["volume"] = df["tick_volume"]
        df = df.sort_values("time").reset_index(drop=True)

        p_m1 = compute_ml_probabilities(df, sym, "M15")
        p_m3_l = compute_model3_probabilities(df, sym, direction=1, timeframe="M15")
        p_m3_s = compute_model3_probabilities(df, sym, direction=-1, timeframe="M15")

        m1_cfg = dcfg.get(sym, {}).get("M1_M3", {})
        l_thr = float(m1_cfg.get("LONG_THRESH", 0.56))
        s_thr = float(m1_cfg.get("SHORT_THRESH", 0.44))
        g_thr = float(m1_cfg.get("M3_GATE_THRESH", 0.52))
        sl_m = float(m1_cfg.get("SL_ATR_MULT", 1.5))
        tp_m = float(m1_cfg.get("TP_ATR_MULT", 2.4))
        max_h = int(m1_cfg.get("MAX_HOLD_BARS", 16))

        opens = df["open"].to_numpy(dtype=np.float64)
        highs = df["high"].to_numpy(dtype=np.float64)
        lows = df["low"].to_numpy(dtype=np.float64)
        closes = df["close"].to_numpy(dtype=np.float64)
        prev_c = np.roll(closes, 1)
        prev_c[0] = closes[0]
        tr = np.maximum(highs - lows, np.maximum(np.abs(highs - prev_c), np.abs(lows - prev_c)))
        atr = pd.Series(tr).rolling(14).mean().to_numpy()

        day_floor = df["time"].dt.floor("D")
        daily_hl = df.groupby(day_floor).agg(pdh=("high", "max"), pdl=("low", "min")).shift(1)
        pdh_arr = day_floor.map(daily_hl["pdh"]).to_numpy(dtype=np.float64)
        pdl_arr = day_floor.map(daily_hl["pdl"]).to_numpy(dtype=np.float64)

        is_sh5, is_sl5 = compute_pivot_arrays(highs, lows, 5, 5)
        is_sh10, is_sl10 = compute_pivot_arrays(highs, lows, 10, 5)

        long_sig = (p_m1 >= l_thr) & (p_m3_l >= g_thr)
        short_sig = (p_m1 <= s_thr) & (p_m3_s >= g_thr)

        next_free = {r: 450 for r in range(0, 7)}
        n = len(df)
        for t in range(450, n - max_h - 2):
            if df["time"].iloc[t] < cutoff_utc:
                continue
            if not (long_sig[t] or short_sig[t]):
                continue
            if all(t < next_free[r] for r in range(0, 7)):
                continue
            c_atr = atr[t]
            if np.isnan(c_atr) or c_atr <= 0:
                continue
            direction = 1 if long_sig[t] else -1
            vmap = eval_sr_rules_at_bar(
                t, direction, closes[t], c_atr, highs, lows, closes,
                is_sh5, is_sl5, is_sh10, is_sl10, pdh_arr[t], pdl_arr[t]
            )
            vmap[0] = False

            entry_px = opens[t + 1]
            sl_dist = sl_m * c_atr
            tp_dist = tp_m * c_atr
            cost_r = (spr * pip_sz) / sl_dist
            gross_r = None
            exit_b = t + 1 + max_h
            if direction == 1:
                for k in range(t + 1, t + 1 + max_h):
                    if lows[k] <= entry_px - sl_dist:
                        gross_r = -1.0
                        exit_b = k + 1
                        break
                    if highs[k] >= entry_px + tp_dist:
                        gross_r = tp_m / sl_m
                        exit_b = k + 1
                        break
                if gross_r is None:
                    gross_r = (closes[t + max_h] - entry_px) / sl_dist
            else:
                for k in range(t + 1, t + 1 + max_h):
                    if highs[k] >= entry_px + sl_dist:
                        gross_r = -1.0
                        exit_b = k + 1
                        break
                    if lows[k] <= entry_px - tp_dist:
                        gross_r = tp_m / sl_m
                        exit_b = k + 1
                        break
                if gross_r is None:
                    gross_r = (entry_px - closes[t + max_h]) / sl_dist

            net_r = gross_r - cost_r
            # Track what R0 took that Rk vetoed
            if t >= next_free[0]:
                for r in range(1, 7):
                    if vmap[r]:
                        vetoed_outcomes[r].append(net_r)

            for r in range(0, 7):
                if t >= next_free[r] and not vmap[r]:
                    rule_trades[r].append(net_r)
                    next_free[r] = exit_b

    print("=== BLIND POST-CUTOFF (2026-10-06 to 2026-11-17) LIVE M1+M3 SIGNALS ACROSS ALL 8 PAIRS ===")
    print(f"{'Rule':10s} | {'Trades':>6s} | {'WR%':>6s} | {'PF':>6s} | {'AvgR(1x)':>9s} | {'TotR(1x)':>9s} | {'Vetoed N':>8s} | {'Vetoed AvgR':>11s}")
    print("-" * 85)
    for r in range(0, 7):
        arr = np.array(rule_trades[r]) if rule_trades[r] else np.array([0.0])
        wr = 100.0 * np.mean(arr > 0)
        wins = arr[arr > 0].sum()
        losses = abs(arr[arr < 0].sum())
        pf = wins / losses if losses > 0 else 0.0
        v_arr = np.array(vetoed_outcomes[r]) if r > 0 and vetoed_outcomes[r] else np.array([])
        v_str = f"{v_arr.mean():+11.4f}" if len(v_arr) > 0 else "        N/A"
        print(f"Rule R{r}   | {len(rule_trades[r]):6d} | {wr:5.1f}% | {pf:6.2f} | {arr.mean():+9.4f} | {arr.sum():+9.2f} | {len(v_arr):8d} | {v_str}")


if __name__ == "__main__":
    test_post_cutoff_live_m1_m3()
