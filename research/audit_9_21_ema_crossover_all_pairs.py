r"""
Rigorous 12-Year Audit (2015-2026) of the "9-21 EMA Crossover Strategy" Poster
Across Currency Pairs (EURUSD, GBPUSD, USDJPY, EURJPY, GBPJPY, AUDUSD, USDCAD) + XAUUSD
Across All 4 Timeframes Claimed ("M15", "H1", "H4", "D1") at Real Broker Spreads.
=======================================================================================
Tests the exact rules printed on the infographic + steel-manned trend-filtered variants:
  V1 (Poster Exact 1:2 + Close<EMA21 Exit):
     - EMA(9) crosses EMA(21) -> Enter next candle open
     - SL = Recent 10-bar Swing Low/High (+0.15 ATR buffer, bounded [0.6, 3.0] ATR)
     - TP = 2.0x SL (1:2 R:R)
     - Early Exit = Candle closes across slow EMA(21) against position
  V2 (Poster 1:3 + Opposite 9/21 Cross Exit):
     - Same entry & Swing SL, TP = 3.0x SL (1:3 R:R), or exit on opposite 9/21 EMA cross
  V3 (Pure Uncapped 9/21 Crossover Trend):
     - Same entry & Swing SL, NO fixed TP cap — hold until opposite 9/21 EMA crossover
  V4 (Steel-Man Best Case: 9/21 Cross + Higher-TF EMA200 Trend Filter + 1:3 R:R):
     - Adds Poster Tip #1 ("Always trade in the direction of the higher trend": Close > EMA200 for Buy, < EMA200 for Sell)
"""

import sys
import warnings
from pathlib import Path
import MetaTrader5 as mt5
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PAIRS = {
    "EURUSD": ("data/processed/eurusd_12y_mtf_features.parquet", 0.00010),
    "GBPUSD": ("data/processed/gbpusd_mtf_features_12y.parquet", 0.00012),
    "USDJPY": ("data/processed/usdjpy_12y_mtf_features.parquet", 0.010),
    "EURJPY": ("data/processed/eurjpy_mtf_features_12y.parquet", 0.015),
    "GBPJPY": ("data/processed/gbpjpy_mtf_features_12y.parquet", 0.020),
    "AUDUSD": ("data/processed/audusd_mtf_features_12y.parquet", 0.00010),
    "USDCAD": ("data/processed/usdcad_mtf_features_12y.parquet", 0.00012),
    "XAUUSD": ("data/processed/xauusd_mtf_features_12y.parquet", 0.45),
}


def load_m15(pq_rel: str) -> pd.DataFrame:
    df = pq.read_table(PROJECT_ROOT / pq_rel, columns=["time", "open", "high", "low", "close"]).to_pandas()
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df[(df["time"] >= pd.Timestamp("2015-01-01", tz="UTC")) & (df["time"] < pd.Timestamp("2026-11-18", tz="UTC"))]
    df = df.sort_values("time").drop_duplicates("time").reset_index(drop=True)
    df = df[df["time"].dt.weekday < 5].reset_index(drop=True)
    return df


def resample_tf(df_m15: pd.DataFrame, tf: str) -> pd.DataFrame:
    if tf == "M15":
        return df_m15
    rule = {"H1": "1h", "H4": "4h", "D1": "1D"}[tf]
    out = df_m15.set_index("time").resample(rule).agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}
    ).dropna().reset_index()
    return out


def sim_9_21_ema(df: pd.DataFrame, cost_px: float, variant: str):
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    times = df["time"].to_numpy()
    n = len(df)

    ema9 = pd.Series(c).ewm(span=9, adjust=False).mean().to_numpy()
    ema21 = pd.Series(c).ewm(span=21, adjust=False).mean().to_numpy()
    ema200 = pd.Series(c).ewm(span=200, adjust=False).mean().to_numpy()

    tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
    tr[0] = h[0] - l[0]
    atr = pd.Series(tr).rolling(14).mean().bfill().to_numpy()

    sw_lo = pd.Series(l).rolling(10).min().bfill().to_numpy()
    sw_hi = pd.Series(h).rolling(10).max().bfill().to_numpy()

    bull_x = (ema9[1:] > ema21[1:]) & (ema9[:-1] <= ema21[:-1])
    bear_x = (ema9[1:] < ema21[1:]) & (ema9[:-1] >= ema21[:-1])

    half_c = cost_px / 2.0
    rs = []
    ex_ts = []

    pos_d = 0
    ep = 0.0
    sl_p = 0.0
    tp_p = 0.0
    sl_d = 0.0

    for i in range(205, n - 1):
        # 1. Check intrabar SL / TP on bar i if in position
        if pos_d != 0:
            closed = False
            if pos_d == 1:
                if (l[i] - half_c) <= sl_p:
                    rs.append(-1.0); ex_ts.append(times[i]); pos_d = 0; closed = True
                elif tp_p > 0 and (h[i] - half_c) >= tp_p:
                    rs.append((tp_p - ep) / sl_d); ex_ts.append(times[i]); pos_d = 0; closed = True
            else:
                if (h[i] + half_c) >= sl_p:
                    rs.append(-1.0); ex_ts.append(times[i]); pos_d = 0; closed = True
                elif tp_p > 0 and (l[i] + half_c) <= tp_p:
                    rs.append((ep - tp_p) / sl_d); ex_ts.append(times[i]); pos_d = 0; closed = True

            # Check close-based EMA exit at bar i close -> exit at bar i+1 open!
            if not closed:
                opp_exit = False
                if variant == "V1":
                    # Poster Level 6: "Exit when price crosses the opposite EMA" (slow EMA 21)
                    opp_exit = (c[i] < ema21[i]) if pos_d == 1 else (c[i] > ema21[i])
                else:
                    # Opposite 9/21 crossover
                    opp_exit = bear_x[i - 1] if pos_d == 1 else bull_x[i - 1]
                if opp_exit:
                    ex_p = (o[i + 1] - half_c) if pos_d == 1 else (o[i + 1] + half_c)
                    rs.append(pos_d * (ex_p - ep) / sl_d)
                    ex_ts.append(times[i + 1])
                    pos_d = 0

        # 2. Check new crossover signal on closed bar i -> enter at bar i+1 open
        if pos_d == 0:
            sig = 1 if bull_x[i - 1] else (-1 if bear_x[i - 1] else 0)
            if sig == 0:
                continue
            if variant == "V4":
                if sig == 1 and c[i] < ema200[i]:
                    continue
                if sig == -1 and c[i] > ema200[i]:
                    continue

            cur_atr = max(atr[i], cost_px * 2.0)
            ep = (o[i + 1] + half_c) if sig == 1 else (o[i + 1] - half_c)
            if sig == 1:
                raw_sl = ep - (sw_lo[i] - 0.15 * cur_atr)
            else:
                raw_sl = (sw_hi[i] + 0.15 * cur_atr) - ep
            sl_d = float(np.clip(raw_sl, 0.6 * cur_atr, 3.0 * cur_atr))
            sl_p = ep - sig * sl_d
            if variant == "V1":
                tp_p = ep + sig * (2.0 * sl_d)
            elif variant in ("V2", "V4"):
                tp_p = ep + sig * (3.0 * sl_d)
            else:
                tp_p = -1.0  # Uncapped
            pos_d = sig

    if not rs:
        return 0, 0.0, 0.0, 0.0, 0.0, 0.0
    arr_r = np.array(rs)
    ts_pd = pd.to_datetime(ex_ts, utc=True)
    oos_mask = ts_pd >= pd.Timestamp("2023-01-01", tz="UTC")
    r_oos = arr_r[oos_mask] if oos_mask.any() else np.array([0.0])

    gp = arr_r[arr_r > 0].sum()
    gl = abs(arr_r[arr_r <= 0].sum())
    pf = gp / gl if gl > 0 else 0.0

    gp_o = r_oos[r_oos > 0].sum()
    gl_o = abs(r_oos[r_oos <= 0].sum())
    pf_o = gp_o / gl_o if gl_o > 0 else 0.0
    wr = float((arr_r > 0).mean() * 100.0)
    return len(arr_r), wr, float(arr_r.sum()), pf, float(r_oos.sum()), pf_o


def main():
    dfs = {sym: load_m15(rel) for sym, (rel, _) in PAIRS.items()}
    fx_only = [s for s in PAIRS if s != "XAUUSD"]

    print("=" * 124, flush=True)
    print("12-YEAR EMPIRICAL AUDIT OF THE '9-21 EMA CROSSOVER STRATEGY' POSTER (2015-2026, REAL BROKER SPREADS)", flush=True)
    print("=" * 124, flush=True)

    for tf in ["M15", "H1", "H4", "D1"]:
        print(f"\n--- TIMEFRAME: {tf} (Aggregate Across All 7 Currency Pairs: EURUSD, GBPUSD, USDJPY, EURJPY, GBPJPY, AUDUSD, USDCAD) ---", flush=True)
        for v_code, v_lbl in [
            ("V1", "V1: Poster Exact (1:2 R:R + Swing SL + Close<EMA21 Exit)"),
            ("V2", "V2: Poster 1:3 R:R + Swing SL + Opp 9/21 Cross Exit"),
            ("V3", "V3: Uncapped 9/21 Trend (Swing SL + Hold Until Opp Cross)"),
            ("V4", "V4: Steel-Man (9/21 + EMA200 Trend Filter + 1:3 R:R)"),
        ]:
            tot_tr, tot_r, oos_r = 0, 0.0, 0.0
            wrs, pfs, pfs_o = [], [], []
            for sym in fx_only:
                sub = resample_tf(dfs[sym], tf)
                nt, wr, nr, pf, nro, pfo = sim_9_21_ema(sub, PAIRS[sym][1], v_code)
                tot_tr += nt; tot_r += nr; oos_r += nro
                wrs.append(wr); pfs.append(pf); pfs_o.append(pfo)
            print(
                f"  {v_lbl:<58} | Trades={tot_tr:6d} | AvgWR={np.mean(wrs):4.1f}% | "
                f"Full(15-26)={tot_r:+8.1f}R (AvgPF {np.mean(pfs):.2f}) | OOS(23-26)={oos_r:+7.1f}R (AvgPF {np.mean(pfs_o):.2f})",
                flush=True,
            )

    # Show pair-by-pair breakdown on the best timeframe (H4 and H1) for V1 (Poster Exact) vs V4 (Steel-Man) + XAUUSD comparison!
    print("\n=== PAIR-BY-PAIR BREAKDOWN ON H1 & H4 (Poster Exact V1 vs Steel-Man Trend-Filtered V4, 2015-2026 & OOS 2023-2026) ===", flush=True)
    print(f"  {'Pair':<8} | {'H1 Poster V1 (15-26 / OOS)':<28} | {'H1 Filtered V4 (15-26 / OOS)':<28} | {'H4 Filtered V4 (15-26 / OOS)':<28}", flush=True)
    print("  " + "-" * 102, flush=True)
    for sym in PAIRS:
        _, _, r_h1_v1, pf_h1_v1, ro_h1_v1, _ = sim_9_21_ema(resample_tf(dfs[sym], "H1"), PAIRS[sym][1], "V1")
        _, _, r_h1_v4, pf_h1_v4, ro_h1_v4, pfo_h1_v4 = sim_9_21_ema(resample_tf(dfs[sym], "H1"), PAIRS[sym][1], "V4")
        _, _, r_h4_v4, pf_h4_v4, ro_h4_v4, pfo_h4_v4 = sim_9_21_ema(resample_tf(dfs[sym], "H4"), PAIRS[sym][1], "V4")
        print(
            f"  {sym:<8} | {r_h1_v1:+7.1f}R / {ro_h1_v1:+6.1f}R (PF {pf_h1_v1:.2f}) | "
            f"{r_h1_v4:+7.1f}R / {ro_h1_v4:+6.1f}R (PF {pfo_h1_v4:.2f}) | "
            f"{r_h4_v4:+7.1f}R / {ro_h4_v4:+6.1f}R (PF {pfo_h4_v4:.2f})",
            flush=True,
        )


if __name__ == "__main__":
    main()
