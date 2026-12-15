r"""
Tests on STRICT 2015-2022 IN-SAMPLE across all 8 pairs:
Why did vetoing buys near M15 resistance hurt per-trade expectancy?
Compares:
  A) Momentum INTO M15 Resistance/Support (Breakout setup: <= 0.50 ATR below >=2-touch M15 SH in uptrend)
  B) Momentum AWAY from M15 Resistance/Support (Mid-range / open air)
  C) Pullback ONTO M15 Support in Uptrend / M15 Resistance in Downtrend (Buy [0, +0.50 ATR] above >=2-touch M15 SL when EMA50 > EMA200)
  D) Higher-Timeframe (5-Day / 480-bar M15) Resistance/Support Wall Veto
"""

import gc
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.stage1_m15_sr_wall_is_2015_2022 import PAIR_SPECS, compute_pivot_arrays


def run_anatomy():
    buckets = {
        "MOM_INTO_M15_WALL": [],
        "MOM_CLEAR_OF_M15_WALL": [],
        "PULLBACK_AT_M15_SUP_RES": [],
        "MOM_INTO_5DAY_EXTREME": [],
        "MOM_CLEAR_OF_5DAY_EXTREME": [],
    }

    for sym, (rel_path, pip_sz, spr) in PAIR_SPECS.items():
        tbl = pq.read_table(PROJECT_ROOT / rel_path, columns=["time", "open", "high", "low", "close"])
        df = tbl.to_pandas()
        del tbl
        df["time"] = pd.to_datetime(df["time"], utc=True)
        df = df[(df["time"] >= "2015-01-01") & (df["time"] < "2023-01-01")].sort_values("time").reset_index(drop=True)

        opens = df["open"].to_numpy(dtype=np.float64)
        highs = df["high"].to_numpy(dtype=np.float64)
        lows = df["low"].to_numpy(dtype=np.float64)
        closes = df["close"].to_numpy(dtype=np.float64)
        hours = df["time"].dt.hour.to_numpy()

        prev_c = np.roll(closes, 1)
        prev_c[0] = closes[0]
        tr = np.maximum(highs - lows, np.maximum(np.abs(highs - prev_c), np.abs(lows - prev_c)))
        atr = pd.Series(tr).rolling(14).mean().to_numpy()
        ema50 = pd.Series(closes).ewm(span=50, adjust=False).mean().to_numpy()
        ema200 = pd.Series(closes).ewm(span=200, adjust=False).mean().to_numpy()
        thrust4 = (closes - pd.Series(closes).shift(4).to_numpy()) / (atr + 1e-12)

        # 5-day (480 M15 bars) causal prior high/low
        hi_480 = pd.Series(highs).shift(1).rolling(480).max().to_numpy()
        lo_480 = pd.Series(lows).shift(1).rolling(480).min().to_numpy()

        is_sh5, is_sl5 = compute_pivot_arrays(highs, lows, 5, 5)
        spr_px = spr * pip_sz
        n = len(closes)

        def sim_trade(t, direction, c_atr):
            entry_px = opens[t + 1]
            sl_d = 1.50 * c_atr
            tp_d = 2.25 * c_atr
            cost_r = spr_px / sl_d
            gross_r = None
            if direction == 1:
                for k in range(t + 1, min(n, t + 17)):
                    if lows[k] <= entry_px - sl_d:
                        gross_r = -1.0
                        break
                    if highs[k] >= entry_px + tp_d:
                        gross_r = 1.50
                        break
                if gross_r is None:
                    gross_r = (closes[min(n - 1, t + 16)] - entry_px) / sl_d
            else:
                for k in range(t + 1, min(n, t + 17)):
                    if highs[k] >= entry_px + sl_d:
                        gross_r = -1.0
                        break
                    if lows[k] <= entry_px - tp_d:
                        gross_r = 1.50
                        break
                if gross_r is None:
                    gross_r = (entry_px - closes[min(n - 1, t + 16)]) / sl_d
            return gross_r, gross_r - cost_r

        # Sample non-overlapping every 16 bars
        last_mom = 500
        last_pb = 500
        for t in range(500, n - 18):
            if hours[t] > 20 or np.isnan(atr[t]) or atr[t] <= 0:
                continue
            c_atr = atr[t]
            up_trend = (closes[t] > ema50[t]) and (ema50[t] > ema200[t])
            dn_trend = (closes[t] < ema50[t]) and (ema50[t] < ema200[t])

            # 1. Momentum check
            if t >= last_mom and ((up_trend and 0.8 <= thrust4[t] <= 2.5) or (dn_trend and -2.5 <= thrust4[t] <= -0.8)):
                d = 1 if up_trend else -1
                sh_pts = highs[np.nonzero(is_sh5[t - 400 : t - 4])[0] + (t - 400)]
                sl_pts = lows[np.nonzero(is_sl5[t - 400 : t - 4])[0] + (t - 400)]
                all_pts = np.concatenate([sh_pts, sl_pts])
                if d == 1:
                    into_m15 = np.any((all_pts > closes[t]) & (all_pts <= closes[t] + 0.50 * c_atr))
                    into_5d = (0.0 <= (hi_480[t] - closes[t]) <= 0.50 * c_atr)
                else:
                    into_m15 = np.any((all_pts < closes[t]) & (all_pts >= closes[t] - 0.50 * c_atr))
                    into_5d = (0.0 <= (closes[t] - lo_480[t]) <= 0.50 * c_atr)

                gr, nr = sim_trade(t, d, c_atr)
                buckets["MOM_INTO_M15_WALL" if into_m15 else "MOM_CLEAR_OF_M15_WALL"].append((gr, nr))
                buckets["MOM_INTO_5DAY_EXTREME" if into_5d else "MOM_CLEAR_OF_5DAY_EXTREME"].append((gr, nr))
                last_mom = t + 16

            # 2. Trend pullback onto M15 support (in uptrend) / resistance (in downtrend)
            if t >= last_pb and ((ema50[t] > ema200[t] and thrust4[t] <= -0.4) or (ema50[t] < ema200[t] and thrust4[t] >= 0.4)):
                d = 1 if ema50[t] > ema200[t] else -1
                if d == 1:
                    sl_pts = lows[np.nonzero(is_sl5[t - 400 : t - 4])[0] + (t - 400)]
                    near_sup = np.sum((closes[t] >= sl_pts) & (closes[t] <= sl_pts + 0.50 * c_atr)) >= 2
                else:
                    sh_pts = highs[np.nonzero(is_sh5[t - 400 : t - 4])[0] + (t - 400)]
                    near_sup = np.sum((closes[t] <= sh_pts) & (closes[t] >= sh_pts - 0.50 * c_atr)) >= 2
                if near_sup:
                    gr, nr = sim_trade(t, d, c_atr)
                    buckets["PULLBACK_AT_M15_SUP_RES"].append((gr, nr))
                    last_pb = t + 16

        del df, opens, highs, lows, closes
        gc.collect()

    print("=== 2015-2022 IN-SAMPLE MICROSTRUCTURE ANATOMY OF M15 S/R ZONES (8 PAIRS) ===")
    print(f"{'Bucket':30s} | {'Trades':>7s} | {'Gross AvgR':>10s} | {'Net1x AvgR':>10s} | {'Net1x WR%':>9s}")
    print("-" * 80)
    for k, vals in buckets.items():
        g = np.array([v[0] for v in vals])
        n1 = np.array([v[1] for v in vals])
        print(f"{k:30s} | {len(g):7d} | {g.mean():+10.4f} | {n1.mean():+10.4f} | {100.0*np.mean(n1>0):8.1f}%")


if __name__ == "__main__":
    run_anatomy()
