"""
XAUUSD Fresh-Slate Empirical Discovery & Microstructure Mining
Strictly causal, zero-lookahead discovery across XAUUSD M15 / H1 / D1 + Cross-Assets.
Adheres to Permanent Architectural Directives:
- Breakeven Protection is Completely Disabled by Design.
- Global Sunday Reopen Blackout (Until Monday 00:00:00 UTC).
- Mandatory Friday Auto-Liquidation (15:45 America/New_York).
"""

import numpy as np
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
HIST_DIR = PROJECT_ROOT / "data" / "historical"
HIST_12Y_DIR = PROJECT_ROOT / "data" / "historical_12y"

def load_raw_xau_and_crosses():
    # Load XAUUSD M15 (use 12Y if available, otherwise historical M15)
    p_12y = HIST_12Y_DIR / "XAUUSD_M15_12Y_2014_2026.parquet"
    p_m15 = HIST_DIR / "XAUUSD_M15.parquet"
    df = pd.read_parquet(p_12y if p_12y.exists() else p_m15)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time").drop_duplicates("time").reset_index(drop=True)

    # Filter to 2021-2026 for modern gold microstructure & regime analysis ( plus earlier if needed )
    print(f"Loaded XAUUSD M15: {len(df):,} bars ({df['time'].min()} -> {df['time'].max()})")

    # Load cross-assets (EURUSD, USDJPY, GBPUSD, AUDUSD) from 12Y or historical
    for sym in ["EURUSD", "USDJPY", "GBPUSD", "AUDUSD"]:
        c_p = HIST_12Y_DIR / f"{sym}_M15_12Y_2014_2026.parquet"
        if not c_p.exists():
            c_p = HIST_DIR / f"{sym}_M15.parquet"
        if c_p.exists():
            cdf = pd.read_parquet(c_p)[["time", "close", "high", "low"]].copy()
            cdf["time"] = pd.to_datetime(cdf["time"], utc=True)
            cdf = cdf.sort_values("time").drop_duplicates("time")
            cdf.rename(columns={
                "close": f"{sym.lower()}_c",
                "high": f"{sym.lower()}_h",
                "low": f"{sym.lower()}_l"
            }, inplace=True)
            df = pd.merge_asof(df, cdf, on="time", direction="backward")

    return df

def explore_gold_physics(df: pd.DataFrame):
    pip_mult = 10.0  # XAUUSD: $0.10 = 1 pip
    c = df["close"].values
    h = df["high"].values
    l = df["low"].values
    o = df["open"].values

    prev_c = np.roll(c, 1)
    prev_c[0] = o[0]
    tr_pips = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c))) * pip_mult
    atr14 = pd.Series(tr_pips).ewm(span=14, adjust=False).mean().values
    df["atr14_pips"] = atr14

    df["Year"] = df["time"].dt.year
    print("\n--- XAUUSD ATR (14) in Pips ($0.10) by Year ---")
    print(df.groupby("Year")[["close", "atr14_pips"]].agg({"close": "mean", "atr14_pips": ["mean", "median"]}))

    # Focus on 2022-2026 (matches XAUUSD_M15.parquet in data/historical used by UI!)
    df_rec = df[df["time"] >= "2022-06-17"].copy().reset_index(drop=True)
    print(f"\nRecent Window (2022-06-17 to {df_rec['time'].max()}): {len(df_rec):,} bars")

    # Test baseline Triple Barrier hit rates across different TP/SL ATR geometries & horizons
    # With NO breakeven, 4.0 pips spread, Sunday blackout, Friday 15:45 NY close
    c_r = df_rec["close"].values
    h_r = df_rec["high"].values
    l_r = df_rec["low"].values
    o_r = df_rec["open"].values
    atr_r = df_rec["atr14_pips"].values
    times_utc = df_rec["time"]
    times_ny = times_utc.dt.tz_convert("America/New_York")
    dow_utc = times_utc.dt.dayofweek.values
    dow_ny = times_ny.dt.dayofweek.values
    hr_ny = times_ny.dt.hour.values
    min_ny = times_ny.dt.minute.values
    hr_utc = times_utc.dt.hour.values

    spread_pips = 4.0

    print("\n--- Unconditional Base Barrier Physics (London/NY 07-17 UTC, Spread=4.0p, No BE) ---")
    for sl_m, tp_m, max_h in [
        (1.5, 1.5, 12),
        (1.8, 1.8, 12),
        (2.0, 2.0, 12),
        (2.0, 1.8, 12),
        (2.2, 2.0, 12),
        (2.5, 2.0, 12),
        (2.5, 2.2, 16),
        (1.5, 2.0, 12),
        (1.5, 2.5, 16),
    ]:
        wins_l, tot_l = 0, 0
        wins_s, tot_s = 0, 0
        # sample every 4th bar in active session
        for i in range(200, len(df_rec) - max_h - 2, 4):
            if dow_utc[i] == 6:  # Sunday blackout
                continue
            if dow_ny[i] == 4 and (hr_ny[i] > 15 or (hr_ny[i] == 15 and min_ny[i] >= 45)):
                continue
            if not (7 <= hr_utc[i] <= 16):
                continue
            cur_atr = max(atr_r[i-1], 10.0)
            sl_d = (cur_atr * sl_m) / pip_mult
            tp_d = (cur_atr * tp_m) / pip_mult
            ep = o_r[i]

            # Long test
            pnl_l = None
            for k in range(i, i + max_h):
                if dow_ny[k] == 4 and (hr_ny[k] > 15 or (hr_ny[k] == 15 and min_ny[k] >= 45)):
                    pnl_l = (c_r[k] - ep) * pip_mult - spread_pips
                    break
                if l_r[k] <= ep - sl_d:
                    pnl_l = -cur_atr * sl_m - spread_pips
                    break
                if h_r[k] >= ep + tp_d:
                    pnl_l = cur_atr * tp_m - spread_pips
                    break
            if pnl_l is None:
                pnl_l = (c_r[i + max_h] - ep) * pip_mult - spread_pips
            tot_l += 1
            if pnl_l > 0:
                wins_l += 1

            # Short test
            pnl_s = None
            for k in range(i, i + max_h):
                if dow_ny[k] == 4 and (hr_ny[k] > 15 or (hr_ny[k] == 15 and min_ny[k] >= 45)):
                    pnl_s = (ep - c_r[k]) * pip_mult - spread_pips
                    break
                if h_r[k] >= ep + sl_d:
                    pnl_s = -cur_atr * sl_m - spread_pips
                    break
                if l_r[k] <= ep - tp_d:
                    pnl_s = cur_atr * tp_m - spread_pips
                    break
            if pnl_s is None:
                pnl_s = (ep - c_r[i + max_h]) * pip_mult - spread_pips
            tot_s += 1
            if pnl_s > 0:
                wins_s += 1

        print(f"SL={sl_m:.1f}x | TP={tp_m:.1f}x | Hold={max_h:2d} -> Base Long WR: {wins_l/tot_l*100:.1f}% | Base Short WR: {wins_s/tot_s*100:.1f}%")

if __name__ == "__main__":
    df = load_raw_xau_and_crosses()
    explore_gold_physics(df)
