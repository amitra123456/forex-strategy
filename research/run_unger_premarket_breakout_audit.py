"""
Andrea Unger Pre-Market Compression Breakout Engine
===================================================
Rigorous quantitative audit of Andrea Unger's signature World Cup
Championship trading strategy across 12 full years (2014-2026) of M15 data:

1. Asian Session Measurement: 00:00 to 06:00 UTC (Tokyo session)
   - High (H_asia), Low (L_asia), Range (R_asia = H_asia - L_asia)
2. Unger Compression Filter:
   - Tier 0: Uncompressed Baseline (Control)
   - Tier 1: Soft Compression (R_asia < 20-day rolling average)
   - Tier 2: Deep Compression (R_asia < 30th percentile / Z < -0.5)
   - Tier 3: Unger Trend-Aligned (Compression + D1 EMA50 Trend Alignment)
3. Execution Window: 07:00 to 11:00 UTC (Frankfurt / London Open)
   - Buy Trigger: Close > H_asia
   - Sell Trigger: Close < L_asia
   - Single trade per day maximum
4. Exit Mechanics (Unger style):
   - SL: Dynamic ATR (1.5x) or Asian Midpoint or Opposite Band
   - TP: 2.5x ATR or Fixed 1:2.0 R:R
   - Time Exit: End of London Session (15:00 UTC / 32 bars max hold)
   - Breakeven: PERMANENTLY DISABLED BY DESIGN (GEMINI.md)
   - Friction: Dynamic spread (1.0 to 1.8 pips) + 0.5 pip slippage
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

DATA_DIR = PROJECT_ROOT / "data" / "historical_12y"

PIP_MULT = {
    "EURUSD": 10000.0,
    "GBPUSD": 10000.0,
    "USDJPY": 100.0,
    "EURJPY": 100.0,
    "GBPJPY": 100.0,
    "AUDUSD": 10000.0,
    "USDCAD": 10000.0,
}

SPREAD_PIPS = {
    "EURUSD": 1.0,
    "GBPUSD": 1.2,
    "USDJPY": 1.1,
    "EURJPY": 1.4,
    "GBPJPY": 1.8,
    "AUDUSD": 1.2,
    "USDCAD": 1.3,
}

def load_data(symbol: str) -> pd.DataFrame:
    file_p = DATA_DIR / f"{symbol}_M15_12Y_2014_2026.parquet"
    if not file_p.exists():
        raise FileNotFoundError(f"Missing {file_p}")
    df = pd.read_parquet(file_p)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

def prepare_unger_features(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    print(f"Preparing Unger Pre-Market features for {symbol} ({len(df):,} bars)...")
    df = df.copy()
    pip_m = PIP_MULT[symbol]

    # Precalculate ATR 14
    h = df["high"].values
    l = df["low"].values
    c = df["close"].values
    tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
    tr[0] = h[0] - l[0]
    df["atr14"] = pd.Series(tr).rolling(14).mean().bfill().values

    # Precalculate D1 EMA50 for Macro Trend Alignment
    # Resample to Daily
    df["date"] = df["time"].dt.date
    df["hour"] = df["time"].dt.hour
    df["minute"] = df["time"].dt.minute

    # Daily close and D1 EMA50
    daily_close = df.groupby("date")["close"].last()
    daily_ema50 = daily_close.ewm(span=50, adjust=False).mean()
    df["d1_ema50"] = df["date"].map(daily_ema50)

    # Asian Session (00:00 to 06:00 UTC)
    # Filter bars where hour is 0, 1, 2, 3, 4, 5
    asia_mask = (df["hour"] >= 0) & (df["hour"] < 6)
    asia_df = df[asia_mask]

    asia_highs = asia_df.groupby("date")["high"].max()
    asia_lows = asia_df.groupby("date")["low"].min()
    asia_range = (asia_highs - asia_lows) * pip_m

    # Rolling statistics on Asian Range (20 trading days)
    roll_mean = asia_range.rolling(20, min_periods=5).mean()
    roll_std = asia_range.rolling(20, min_periods=5).std().replace(0, 1e-4)
    asia_zscore = (asia_range - roll_mean) / roll_std

    # Rolling 30th percentile
    roll_p30 = asia_range.rolling(30, min_periods=10).apply(lambda x: np.percentile(x, 30), raw=True)

    # Map back to intraday
    df["asia_high"] = df["date"].map(asia_highs)
    df["asia_low"] = df["date"].map(asia_lows)
    df["asia_range_pips"] = df["date"].map(asia_range)
    df["asia_zscore"] = df["date"].map(asia_zscore)
    df["asia_p30"] = df["date"].map(roll_p30)
    df["asia_midpoint"] = (df["asia_high"] + df["asia_low"]) / 2.0

    return df

def simulate_unger_strategy(
    df: pd.DataFrame,
    symbol: str,
    tier: str = "deep_compression",
    sl_mode: str = "dynamic_atr", # 'dynamic_atr', 'asian_midpoint', 'opposite_bound'
    sl_atr_mult: float = 1.5,
    tp_atr_mult: float = 2.5,
    max_hold_bars: int = 24, # 6 hours (07:00 to 13:00-15:00 UTC)
    start_date: str = "2014-01-01",
    end_date: str = "2026-10-05"
):
    pip_m = PIP_MULT[symbol]
    spread_pips = SPREAD_PIPS[symbol]
    spread_val = spread_pips / pip_m
    slippage_pips = 0.5
    slippage_val = slippage_pips / pip_m

    # Filter date range
    mask = (df["time"] >= pd.Timestamp(start_date, tz="UTC")) & (df["time"] <= pd.Timestamp(end_date, tz="UTC"))
    sub_df = df[mask].reset_index(drop=True)

    times = sub_df["time"].values
    opens = sub_df["open"].values
    highs = sub_df["high"].values
    lows = sub_df["low"].values
    closes = sub_df["close"].values
    dates = sub_df["date"].values
    hours = sub_df["hour"].values
    minutes = sub_df["minute"].values
    atrs = sub_df["atr14"].values
    d1_ema50 = sub_df["d1_ema50"].values

    asia_h = sub_df["asia_high"].values
    asia_l = sub_df["asia_low"].values
    asia_mid = sub_df["asia_midpoint"].values
    asia_rng = sub_df["asia_range_pips"].values
    asia_z = sub_df["asia_zscore"].values
    asia_p30 = sub_df["asia_p30"].values

    n = len(sub_df)
    trades = []
    
    in_pos = False
    pos_dir = 0 # +1 Long, -1 Short
    pos_entry = 0.0
    pos_sl = 0.0
    pos_tp = 0.0
    pos_entry_bar = 0
    pos_sl_dist = 0.0
    
    current_trade_date = None

    for i in range(1, n):
        curr_d = dates[i]
        curr_h = hours[i]
        curr_m = minutes[i]

        # Manage open position
        if in_pos:
            bars_held = i - pos_entry_bar
            h_bar = highs[i]
            l_bar = lows[i]
            exit_price = None
            exit_reason = None

            # Stop-Loss Check
            if pos_dir == 1:
                if l_bar <= pos_sl:
                    exit_price = pos_sl - slippage_val
                    exit_reason = "SL"
                elif h_bar >= pos_tp:
                    exit_price = pos_tp
                    exit_reason = "TP"
            else:
                if h_bar >= pos_sl:
                    exit_price = pos_sl + slippage_val
                    exit_reason = "SL"
                elif l_bar <= pos_tp:
                    exit_price = pos_tp
                    exit_reason = "TP"

            # Max Hold Expiry or London Session End (15:00 UTC)
            if exit_price is None:
                if bars_held >= max_hold_bars or curr_h >= 15:
                    exit_price = closes[i]
                    exit_reason = "SESSION_CLOSE"

            if exit_price is not None:
                # Calculate Net Return in R
                if pos_dir == 1:
                    gross_pips = (exit_price - pos_entry) * pip_m
                else:
                    gross_pips = (pos_entry - exit_price) * pip_m

                net_pips = gross_pips - spread_pips - slippage_pips
                risk_pips = pos_sl_dist * pip_m
                r_multiple = net_pips / max(risk_pips, 1.0)

                trades.append({
                    "entry_time": times[pos_entry_bar],
                    "exit_time": times[i],
                    "dir": "BUY" if pos_dir == 1 else "SELL",
                    "entry_price": pos_entry,
                    "exit_price": exit_price,
                    "net_pips": net_pips,
                    "risk_pips": risk_pips,
                    "r_multiple": r_multiple,
                    "exit_reason": exit_reason,
                    "bars_held": bars_held,
                    "is_win": 1 if net_pips > 0 else 0
                })
                in_pos = False

        # If not in position, look for new entry
        if not in_pos:
            # Only 1 trade per calendar date
            if current_trade_date == curr_d:
                continue

            # Execution Window: 07:00 to 10:45 UTC (Frankfurt / London Open)
            if not (7 <= curr_h <= 10):
                continue

            # Check if Asian values exist and are valid
            h_asia = asia_h[i]
            l_asia = asia_l[i]
            if np.isnan(h_asia) or np.isnan(l_asia) or h_asia <= l_asia:
                continue

            # Compression Filters
            rng_p = asia_rng[i]
            z_score = asia_z[i]
            p30_val = asia_p30[i]
            cur_atr = atrs[i]

            compression_ok = True
            if tier == "raw_baseline":
                compression_ok = True
            elif tier == "soft_compression":
                # Asian range below 20-day mean (z <= 0)
                compression_ok = (z_score <= 0.0)
            elif tier == "deep_compression":
                # Asian range below 30th percentile OR Z < -0.5
                compression_ok = (z_score <= -0.5) or (rng_p <= p30_val)
            elif tier == "extreme_compression":
                # Range < 0.5 * Daily ATR equivalent (e.g. < 2.0x M15 ATR)
                compression_ok = (rng_p <= (1.8 * cur_atr * pip_m))
            elif tier == "trend_aligned_deep":
                # Deep compression + HTF Trend alignment
                deep_ok = (z_score <= -0.4) or (rng_p <= p30_val)
                # Long requires Close > D1 EMA50, Short requires Close < D1 EMA50
                compression_ok = deep_ok

            if not compression_ok:
                continue

            # Check for Breakout
            # Prior bar closed outside Asian extreme
            c_prev = closes[i - 1]
            o_prev = opens[i - 1]
            d1_ema = d1_ema50[i]

            long_trigger = (c_prev > h_asia)
            short_trigger = (c_prev < l_asia)

            if tier == "trend_aligned_deep":
                if long_trigger and c_prev < d1_ema:
                    long_trigger = False # Block counter-trend
                if short_trigger and c_prev > d1_ema:
                    short_trigger = False # Block counter-trend

            if not (long_trigger or short_trigger):
                continue

            # Execute Market Order at Open of current bar
            pos_dir = 1 if long_trigger else -1
            pos_entry = opens[i] + (spread_val / 2.0) if pos_dir == 1 else opens[i] - (spread_val / 2.0)
            pos_entry_bar = i
            current_trade_date = curr_d

            # Calibrate Stop-Loss
            if sl_mode == "dynamic_atr":
                pos_sl_dist = sl_atr_mult * cur_atr
                pos_sl = pos_entry - pos_sl_dist if pos_dir == 1 else pos_entry + pos_sl_dist
            elif sl_mode == "asian_midpoint":
                pos_sl = asia_mid[i]
                pos_sl_dist = abs(pos_entry - pos_sl)
            elif sl_mode == "opposite_bound":
                pos_sl = l_asia if pos_dir == 1 else h_asia
                pos_sl_dist = abs(pos_entry - pos_sl)

            # Cap minimum / maximum SL distance
            min_sl_dist = 6.0 / pip_m
            max_sl_dist = 40.0 / pip_m
            pos_sl_dist = np.clip(pos_sl_dist, min_sl_dist, max_sl_dist)
            if pos_dir == 1:
                pos_sl = pos_entry - pos_sl_dist
                pos_tp = pos_entry + (tp_atr_mult * cur_atr)
            else:
                pos_sl = pos_entry + pos_sl_dist
                pos_tp = pos_entry - (tp_atr_mult * cur_atr)

            in_pos = True

    return pd.DataFrame(trades)

def compute_metrics(trades_df: pd.DataFrame) -> dict:
    if trades_df.empty:
        return {
            "trades": 0, "win_rate": 0.0, "profit_factor": 0.0,
            "total_r": 0.0, "total_pips": 0.0, "max_dd_r": 0.0,
            "avg_trade_r": 0.0, "sharpe": 0.0
        }

    n_trades = len(trades_df)
    n_wins = trades_df["is_win"].sum()
    win_rate = (n_wins / n_trades) * 100.0

    r_vals = trades_df["r_multiple"].values
    pips = trades_df["net_pips"].values

    total_r = np.sum(r_vals)
    total_pips = np.sum(pips)

    wins_r = np.sum(r_vals[r_vals > 0])
    loss_r = np.abs(np.sum(r_vals[r_vals < 0]))
    pf = (wins_r / (loss_r + 1e-6)) if loss_r > 0 else 99.0

    cum_r = np.cumsum(r_vals)
    peak_r = np.maximum.accumulate(cum_r)
    max_dd_r = np.max(peak_r - cum_r)

    avg_r = np.mean(r_vals)
    std_r = np.std(r_vals)
    # Annualized Sharpe assuming ~250 trading days
    trades_per_year = n_trades / 12.0
    sharpe = (avg_r / (std_r + 1e-6)) * np.sqrt(trades_per_year) if std_r > 0 else 0.0

    return {
        "trades": n_trades,
        "win_rate": round(win_rate, 1),
        "profit_factor": round(pf, 2),
        "total_r": round(total_r, 1),
        "total_pips": round(total_pips, 1),
        "max_dd_r": round(max_dd_r, 1),
        "avg_trade_r": round(avg_r, 3),
        "sharpe": round(sharpe, 2)
    }

def run_multi_asset_unger_audit():
    symbols = ["GBPUSD", "EURUSD", "USDJPY", "GBPJPY", "EURJPY"]
    tiers = [
        ("1. Raw Breakout (No Filter)", "raw_baseline"),
        ("2. Soft Compression (Z <= 0)", "soft_compression"),
        ("3. Deep Compression (Bottom 30%)", "deep_compression"),
        ("4. Trend-Aligned Deep Compression", "trend_aligned_deep"),
    ]
    
    splits = [
        ("In-Sample (IS: 2014-2022)", "2014-01-01", "2022-12-31"),
        ("Out-of-Sample (OOS: 2023-2026)", "2023-01-01", "2026-10-05"),
        ("Full Horizon (12Y: 2014-2026)", "2014-01-01", "2026-10-05"),
    ]

    all_records = []

    for sym in symbols:
        raw_df = load_data(sym)
        feat_df = prepare_unger_features(raw_df, sym)

        for tier_label, tier_code in tiers:
            for split_label, t_start, t_end in splits:
                tdf = simulate_unger_strategy(
                    feat_df,
                    symbol=sym,
                    tier=tier_code,
                    sl_mode="dynamic_atr",
                    sl_atr_mult=1.5,
                    tp_atr_mult=2.5,
                    max_hold_bars=24,
                    start_date=t_start,
                    end_date=t_end
                )
                m = compute_metrics(tdf)
                all_records.append({
                    "symbol": sym,
                    "tier": tier_label,
                    "split": split_label,
                    **m
                })

    res_df = pd.DataFrame(all_records)
    out_csv = PROJECT_ROOT / "research" / "unger_premarket_breakout_12y_audit.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"\nSaved Unger 12Y audit results to {out_csv}")
    return res_df

if __name__ == "__main__":
    df_res = run_multi_asset_unger_audit()
    print("\n" + "=" * 125)
    print("ANDREA UNGER PRE-MARKET COMPRESSION BREAKOUT: 12-YEAR AUDIT")
    print("=" * 125)
    for sym in ["GBPUSD", "GBPJPY", "EURUSD", "USDJPY", "EURJPY"]:
        print(f"\nAsset: {sym}")
        sub = df_res[df_res["symbol"] == sym]
        for split in ["In-Sample (IS: 2014-2022)", "Out-of-Sample (OOS: 2023-2026)", "Full Horizon (12Y: 2014-2026)"]:
            print(f"\n--- {split} ---")
            cols = ["tier", "trades", "win_rate", "profit_factor", "total_r", "total_pips", "max_dd_r", "sharpe"]
            print(sub[sub["split"] == split][cols].to_string(index=False))
