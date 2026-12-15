"""
Advanced Andrea Unger Forex Research:
1. Breakout + Production ML Overlay (M1 + M3 Conviction)
2. Unger Sweep & Reject (Fade the Asian Breakout Fakeout / London Trap)
3. Unger Breakout with Pullback / Retest
========================================================================
Audits whether Andrea Unger's pre-market compression concepts yield positive
edge in modern FX markets when adapted to institutional order flow dynamics.
"""

import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path("c:/Users/amitr/OneDrive/Documents/ANT_FOREX")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from analysis.simulation_engine import (
    compute_ml_probabilities,
    compute_model3_probabilities
)

DATA_DIR = PROJECT_ROOT / "data" / "historical"

PIP_MULT = {
    "EURUSD": 10000.0,
    "GBPUSD": 10000.0,
    "USDJPY": 100.0,
}

SPREAD_PIPS = {
    "EURUSD": 1.0,
    "GBPUSD": 1.2,
    "USDJPY": 1.1,
}

def load_data(symbol: str) -> pd.DataFrame:
    file_p = DATA_DIR / f"{symbol}_M15.parquet"
    if not file_p.exists():
        raise FileNotFoundError(f"Missing {file_p}")
    df = pd.read_parquet(file_p)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    if "volume" not in df.columns and "tick_volume" in df.columns:
        df["volume"] = df["tick_volume"]
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

def run_unger_advanced_study(symbol: str):
    print(f"\n=======================================================================")
    print(f"🔬 RUNNING UNGER ADVANCED EXPERIMENT ON {symbol} (2022-2026)")
    print(f"=======================================================================")
    
    df = load_data(symbol)
    pip_m = PIP_MULT[symbol]
    spread_p = SPREAD_PIPS[symbol]
    spread_val = spread_p / pip_m

    # ATR 14
    h = df["high"].values
    l = df["low"].values
    c = df["close"].values
    o = df["open"].values
    n = len(df)

    tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
    tr[0] = h[0] - l[0]
    atr = pd.Series(tr).rolling(14).mean().bfill().values

    # Precalculate ML probabilities
    print(f"Calculating Model 1 & Model 3 probabilities for {symbol}...")
    m1_probs = compute_ml_probabilities(df, symbol, timeframe="M15")
    m3_long = compute_model3_probabilities(df, symbol, direction=1, timeframe="M15")
    m3_short = compute_model3_probabilities(df, symbol, direction=-1, timeframe="M15")

    # Time & Session
    df["date"] = df["time"].dt.date
    df["hour"] = df["time"].dt.hour
    df["minute"] = df["time"].dt.minute

    # Asian Session 00:00 to 06:00 UTC
    asia_mask = (df["hour"] >= 0) & (df["hour"] < 6)
    asia_df = df[asia_mask]
    asia_highs = asia_df.groupby("date")["high"].max()
    asia_lows = asia_df.groupby("date")["low"].min()
    asia_range = (asia_highs - asia_lows) * pip_m

    # Asian range Z-score
    roll_mean = asia_range.rolling(20, min_periods=5).mean()
    roll_std = asia_range.rolling(20, min_periods=5).std().replace(0, 1e-4)
    asia_z = (asia_range - roll_mean) / roll_std

    df["asia_high"] = df["date"].map(asia_highs)
    df["asia_low"] = df["date"].map(asia_lows)
    df["asia_range_pips"] = df["date"].map(asia_range)
    df["asia_zscore"] = df["date"].map(asia_z)
    df["asia_mid"] = (df["asia_high"] + df["asia_low"]) / 2.0

    times = df["time"].values
    dates = df["date"].values
    hours = df["hour"].values
    minutes = df["minute"].values
    asia_h = df["asia_high"].values
    asia_l = df["asia_low"].values
    asia_mid = df["asia_mid"].values
    asia_z_arr = df["asia_zscore"].values

    # Simulate 3 Architectures:
    # 1. Unger Breakout + ML Gate (Trade breakout only if M1 >= 0.55 / <= 0.45 and M3 >= 0.40)
    # 2. Unger Sweep & Reject (Fade the Fakeout - London Open Trap)
    # 3. Unger Retest Entry (Wait for breakout candle, enter on limit pullback to Asian boundary)

    configs = [
        ("Unger Breakout (Pure)", "breakout_pure"),
        ("Unger Breakout + ML Gate (M1+M3)", "breakout_ml"),
        ("Unger Asian Sweep & Reject (Fade)", "fade_fakeout"),
        ("Unger Breakout + Retest", "breakout_retest"),
    ]

    # Date splits
    is_mask = pd.to_datetime(df["time"], utc=True) < pd.Timestamp("2025-01-01", tz="UTC")
    oos_mask = pd.to_datetime(df["time"], utc=True) >= pd.Timestamp("2025-01-01", tz="UTC")

    records = []

    for label, mode in configs:
        for split_label, s_mask in [("IS (2022-2024)", is_mask), ("OOS (2025-2026)", oos_mask), ("FULL (2022-2026)", np.ones(n, dtype=bool))]:
            trades = []
            in_pos = False
            pos_dir = 0
            pos_entry = 0.0
            pos_sl = 0.0
            pos_tp = 0.0
            pos_entry_bar = 0
            pos_sl_dist = 0.0
            last_traded_date = None

            for i in range(1, n):
                if not s_mask[i]:
                    continue

                curr_d = dates[i]
                curr_h = hours[i]
                h_bar = h[i]
                l_bar = l[i]
                c_bar = c[i]
                o_bar = o[i]

                # Position Management
                if in_pos:
                    bars_held = i - pos_entry_bar
                    exit_price = None

                    if pos_dir == 1:
                        if l_bar <= pos_sl:
                            exit_price = pos_sl
                        elif h_bar >= pos_tp:
                            exit_price = pos_tp
                    else:
                        if h_bar >= pos_sl:
                            exit_price = pos_sl
                        elif l_bar <= pos_tp:
                            exit_price = pos_tp

                    if exit_price is None and (bars_held >= 24 or curr_h >= 16):
                        exit_price = c_bar

                    if exit_price is not None:
                        gross_p = (exit_price - pos_entry) * pip_m if pos_dir == 1 else (pos_entry - exit_price) * pip_m
                        net_p = gross_p - spread_p - 0.5
                        r_mult = net_p / max(pos_sl_dist * pip_m, 1.0)
                        trades.append({
                            "net_pips": net_p,
                            "r_multiple": r_mult,
                            "is_win": 1 if net_p > 0 else 0
                        })
                        in_pos = False

                if not in_pos:
                    if last_traded_date == curr_d:
                        continue

                    # Window: 07:00 to 11:00 UTC
                    if not (7 <= curr_h <= 10):
                        continue

                    ah = asia_h[i]
                    al = asia_l[i]
                    amid = asia_mid[i]
                    az = asia_z_arr[i]
                    cur_atr = atr[i]

                    if np.isnan(ah) or np.isnan(al) or ah <= al:
                        continue

                    # Compression condition: Asian range below average (Z <= 0.0)
                    if az > 0.0:
                        continue

                    c_prev = c[i - 1]
                    h_prev = h[i - 1]
                    l_prev = l[i - 1]
                    o_prev = o[i - 1]

                    trigger_dir = 0 # +1 Long, -1 Short

                    if mode == "breakout_pure":
                        if c_prev > ah:
                            trigger_dir = 1
                        elif c_prev < al:
                            trigger_dir = -1

                    elif mode == "breakout_ml":
                        p1 = m1_probs[i - 1]
                        if c_prev > ah and p1 >= 0.55 and m3_long[i - 1] >= 0.40:
                            trigger_dir = 1
                        elif c_prev < al and p1 <= 0.45 and m3_short[i - 1] >= 0.40:
                            trigger_dir = -1

                    elif mode == "fade_fakeout":
                        # Asian High Swept but bar closed back below Asian High with upper rejection wick
                        bar_rng = max(h_prev - l_prev, 1e-5)
                        upper_wick = (h_prev - max(o_prev, c_prev)) / bar_rng
                        lower_wick = (min(o_prev, c_prev) - l_prev) / bar_rng

                        if h_prev > ah and c_prev < ah and upper_wick >= 0.30:
                            trigger_dir = -1 # SHORT the fakeout
                        elif l_prev < al and c_prev > al and lower_wick >= 0.30:
                            trigger_dir = 1  # BUY the fakeout

                    elif mode == "breakout_retest":
                        # Two bars ago broke out, previous bar pulled back to test boundary
                        c_prev2 = c[i - 2]
                        if c_prev2 > ah and l_prev <= (ah + 2.0/pip_m) and c_prev > ah:
                            trigger_dir = 1
                        elif c_prev2 < al and h_prev >= (al - 2.0/pip_m) and c_prev < al:
                            trigger_dir = -1

                    if trigger_dir == 0:
                        continue

                    # Enter position
                    pos_dir = trigger_dir
                    pos_entry = o_bar + (spread_val / 2.0) if pos_dir == 1 else o_bar - (spread_val / 2.0)
                    pos_entry_bar = i
                    last_traded_date = curr_d

                    if mode == "fade_fakeout":
                        # Target Asian Midpoint or Opposite Band, SL just past sweep extreme
                        if pos_dir == 1:
                            pos_sl = l_prev - (2.0 / pip_m)
                            pos_sl_dist = abs(pos_entry - pos_sl)
                            pos_tp = pos_entry + (2.0 * pos_sl_dist)
                        else:
                            pos_sl = h_prev + (2.0 / pip_m)
                            pos_sl_dist = abs(pos_sl - pos_entry)
                            pos_tp = pos_entry - (2.0 * pos_sl_dist)
                    else:
                        pos_sl_dist = 1.5 * cur_atr
                        if pos_dir == 1:
                            pos_sl = pos_entry - pos_sl_dist
                            pos_tp = pos_entry + (2.5 * cur_atr)
                        else:
                            pos_sl = pos_entry + pos_sl_dist
                            pos_tp = pos_entry - (2.5 * cur_atr)

                    in_pos = True

            # Calculate metrics
            tdf = pd.DataFrame(trades)
            if tdf.empty:
                records.append({
                    "symbol": symbol, "mode": label, "split": split_label,
                    "trades": 0, "win_rate": 0.0, "profit_factor": 0.0, "total_r": 0.0, "max_dd_r": 0.0
                })
            else:
                n_tr = len(tdf)
                wr = (tdf["is_win"].sum() / n_tr) * 100.0
                r = tdf["r_multiple"].values
                w_r = np.sum(r[r > 0])
                l_r = np.abs(np.sum(r[r < 0]))
                pf = (w_r / (l_r + 1e-6)) if l_r > 0 else 99.0
                tot_r = np.sum(r)
                cum_r = np.cumsum(r)
                peak_r = np.maximum.accumulate(cum_r)
                dd_r = np.max(peak_r - cum_r)
                records.append({
                    "symbol": symbol, "mode": label, "split": split_label,
                    "trades": n_tr, "win_rate": round(wr, 1), "profit_factor": round(pf, 2),
                    "total_r": round(tot_r, 1), "max_dd_r": round(dd_r, 1)
                })

    res_df = pd.DataFrame(records)
    return res_df

def main():
    all_res = []
    for sym in ["GBPUSD", "EURUSD", "USDJPY"]:
        res = run_unger_advanced_study(sym)
        all_res.append(res)
    
    final_df = pd.concat(all_res, ignore_index=True)
    out_csv = PROJECT_ROOT / "research" / "unger_advanced_study_results.csv"
    final_df.to_csv(out_csv, index=False)
    print(f"\nSaved Unger Advanced Study results to {out_csv}")

    print("\n" + "=" * 110)
    print("CONSOLIDATED UNGER ADVANCED STUDY (2022-2026)")
    print("=" * 110)
    for sym in ["GBPUSD", "EURUSD", "USDJPY"]:
        print(f"\n--- Asset: {sym} ---")
        sub = final_df[final_df["symbol"] == sym]
        for split in ["IS (2022-2024)", "OOS (2025-2026)", "FULL (2022-2026)"]:
            print(f"\n[{split}]")
            cols = ["mode", "trades", "win_rate", "profit_factor", "total_r", "max_dd_r"]
            print(sub[sub["split"] == split][cols].to_string(index=False))

if __name__ == "__main__":
    main()
