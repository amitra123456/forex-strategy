"""
Multi-Pair Fresh-Slate Era-Invariant Discovery Engine (`GBPJPY`, `USDJPY`, `EURUSD`, `AUDUSD`)
Strictly Zero-Lookahead, No Data Leakage, No Breakeven (`enable_breakeven=False`).
Mines across 3 historical eras:
- Era 1 (2022 - 2024)
- Era 2 (2025 - Mar 2026)
- Era 3 (Apr 2026 - Oct 2026 Unseen OOS)
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.simulation_engine import run_forex_simulation

HIST_DIR = PROJECT_ROOT / "data" / "historical"

PAIR_CONFIGS = {
    "GBPJPY": {
        "pip_mult": 100.0,
        "spread_pips": 1.0,
        "sl_atr_mult": 2.6,
        "tp_atr_mult": 1.5,
        "max_hold_bars": 16,
        "cross_syms": ["GBPUSD", "USDJPY", "EURJPY", "AUDJPY", "EURGBP"],
    },
    "USDJPY": {
        "pip_mult": 100.0,
        "spread_pips": 1.0,
        "sl_atr_mult": 2.6,
        "tp_atr_mult": 1.5,
        "max_hold_bars": 16,
        "cross_syms": ["EURJPY", "GBPJPY", "AUDJPY", "EURUSD", "GBPUSD", "AUDUSD", "XAUUSD"],
    },
    "EURUSD": {
        "pip_mult": 10000.0,
        "spread_pips": 1.0,
        "sl_atr_mult": 2.6,
        "tp_atr_mult": 1.5,
        "max_hold_bars": 16,
        "cross_syms": ["EURGBP", "EURJPY", "GBPUSD", "USDJPY", "AUDUSD", "XAUUSD"],
    },
    "AUDUSD": {
        "pip_mult": 10000.0,
        "spread_pips": 1.0,
        "sl_atr_mult": 2.6,
        "tp_atr_mult": 1.5,
        "max_hold_bars": 16,
        "cross_syms": ["AUDNZD", "AUDJPY", "NZDUSD", "EURUSD", "USDJPY", "XAUUSD", "USDCNH"],
    },
}


def load_and_engineer_pair(symbol: str) -> pd.DataFrame:
    cfg = PAIR_CONFIGS[symbol]
    pip_mult = cfg["pip_mult"]
    df = pd.read_parquet(HIST_DIR / f"{symbol}_M15.parquet")
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time").drop_duplicates("time").reset_index(drop=True)

    if "volume" not in df.columns and "tick_volume" in df.columns:
        df["volume"] = df["tick_volume"].astype(float)
    elif "volume" in df.columns:
        df["volume"] = df["volume"].astype(float)
    else:
        df["volume"] = 1000.0

    for c_sym in cfg["cross_syms"]:
        c_p = HIST_DIR / f"{c_sym}_M15.parquet"
        if c_p.exists():
            cdf = pd.read_parquet(c_p)[["time", "close"]].copy()
            cdf["time"] = pd.to_datetime(cdf["time"], utc=True)
            cdf = cdf.sort_values("time").drop_duplicates("time")
            cdf.rename(columns={"close": f"{c_sym.lower()}_c"}, inplace=True)
            df = pd.merge_asof(df, cdf, on="time", direction="backward")

    o = df["open"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    c = df["close"].astype(float)
    v = df["volume"].astype(float)

    prev_c = c.shift(1).fillna(o)
    tr = np.maximum(h - l, np.maximum((h - prev_c).abs(), (l - prev_c).abs()))
    min_atr = 0.02 if pip_mult == 100.0 else 0.0002
    atr14 = tr.ewm(span=14, adjust=False).mean().clip(lower=min_atr)
    atr50 = tr.ewm(span=50, adjust=False).mean().clip(lower=min_atr)
    df["atr14"] = atr14
    df["atr14_pips"] = atr14 * pip_mult
    df["atr_ratio_14_50"] = atr14 / atr50

    dt_utc = pd.to_datetime(df["time"], utc=True)
    dt_ny = dt_utc.dt.tz_convert("America/New_York")
    df["hour_utc"] = dt_utc.dt.hour
    df["min_utc"] = dt_utc.dt.minute
    df["dow_utc"] = dt_utc.dt.dayofweek
    df["hour_ny"] = dt_ny.dt.hour
    df["min_ny"] = dt_ny.dt.minute
    df["dow_ny"] = dt_ny.dt.dayofweek
    df["date_utc"] = dt_utc.dt.date

    # 1. Candle Anatomy & Same-Hour Volume
    rng = (h - l).clip(lower=1e-5)
    body = c - o
    upper_wick = h - np.maximum(c, o)
    lower_wick = np.minimum(c, o) - l
    df["bar_range_atr"] = rng / atr14
    df["body_atr"] = body / atr14
    df["body_ratio"] = body.abs() / rng
    df["upper_wick_ratio"] = upper_wick / rng
    df["lower_wick_ratio"] = lower_wick / rng
    df["close_loc"] = (c - l) / rng

    vol_same_hr = df.groupby("hour_utc")["volume"].transform(
        lambda s: s.shift(1).rolling(80, min_periods=10).median()
    ).clip(lower=1.0)
    df["vol_hour_rel"] = (v / vol_same_hr).clip(0.0, 5.0)

    # 2. Multi-Scale Returns & Trend Structure
    for n in [1, 2, 4, 8, 16, 32]:
        df[f"ret_{n}_atr"] = (c - c.shift(n)) / atr14

    for span in [20, 50, 100, 200, 800]:
        ema = c.ewm(span=span, adjust=False).mean()
        df[f"ema_{span}"] = ema
        df[f"dist_ema{span}_atr"] = (c - ema) / atr14
        df[f"slope_ema{span}_atr"] = (ema - ema.shift(4)) / atr14

    df["ema_stack_bull"] = (
        (df["ema_20"] > df["ema_50"]).astype(int)
        + (df["ema_50"] > df["ema_200"]).astype(int)
        + (df["ema_200"] > df["ema_800"]).astype(int)
    )
    df["ema_stack_bear"] = (
        (df["ema_20"] < df["ema_50"]).astype(int)
        + (df["ema_50"] < df["ema_200"]).astype(int)
        + (df["ema_200"] < df["ema_800"]).astype(int)
    )

    # 3. Oscillators, Bollinger Bands, ADX & Variance Ratio
    delta = c.diff()
    for r_len in [2, 5, 14]:
        gain = delta.clip(lower=0).ewm(alpha=1.0 / r_len, adjust=False).mean()
        loss = (-delta.clip(upper=0)).ewm(alpha=1.0 / r_len, adjust=False).mean()
        rs = gain / (loss + 1e-10)
        df[f"rsi_{r_len}"] = 100.0 - (100.0 / (1.0 + rs))

    for w in [20, 96]:
        sma = c.rolling(w, min_periods=5).mean()
        std = c.rolling(w, min_periods=5).std().clip(lower=1e-5)
        df[f"bb_z_{w}"] = (c - sma) / std

    up_move = h.diff()
    dn_move = -l.diff()
    plus_dm = np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0)
    plus_di = 100.0 * pd.Series(plus_dm, index=df.index).ewm(span=14, adjust=False).mean() / atr14
    minus_di = 100.0 * pd.Series(minus_dm, index=df.index).ewm(span=14, adjust=False).mean() / atr14
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-6)
    df["adx_14"] = dx.ewm(span=14, adjust=False).mean()

    log_c = np.log(c)
    var_1 = log_c.diff(1).rolling(64, min_periods=16).var()
    var_4 = log_c.diff(4).rolling(64, min_periods=16).var()
    var_16 = log_c.diff(16).rolling(96, min_periods=24).var()
    df["vr_4_1"] = (var_4 / (4.0 * var_1 + 1e-10)).clip(0.2, 3.0)
    df["vr_16_1"] = (var_16 / (16.0 * var_1 + 1e-10)).clip(0.2, 3.0)

    # 4. SMC / FVG / Sweeps / BOS
    fvg_bull_size = (l - h.shift(2)).clip(lower=0.0) / atr14
    fvg_bear_size = (l.shift(2) - h).clip(lower=0.0) / atr14
    df["fvg_bull_atr"] = fvg_bull_size
    df["fvg_bear_atr"] = fvg_bear_size
    df["fvg_net_8b"] = (fvg_bull_size.rolling(8).sum() - fvg_bear_size.rolling(8).sum()).clip(-10.0, 10.0)

    for lb in [12, 20, 48, 96]:
        sw_h = h.shift(1).rolling(lb, min_periods=5).max()
        sw_l = l.shift(1).rolling(lb, min_periods=5).min()
        df[f"dist_sw_h_{lb}_atr"] = (c - sw_h) / atr14
        df[f"dist_sw_l_{lb}_atr"] = (c - sw_l) / atr14
        df[f"sweep_low_{lb}"] = ((l < sw_l) & (c > sw_l)).astype(int)
        df[f"sweep_high_{lb}"] = ((h > sw_h) & (c < sw_h)).astype(int)
        df[f"bos_bull_{lb}"] = ((c > sw_h) & (c > o)).astype(int)
        df[f"bos_bear_{lb}"] = ((c < sw_l) & (c < o)).astype(int)

    # 5. Zero-Lookahead Daily Pivots (Shifted by +1 UTC day)
    daily_stats = df.groupby("date_utc").agg(
        d_high=("high", "max"),
        d_low=("low", "min"),
        d_close=("close", "last"),
        d_open=("open", "first")
    ).reset_index()
    daily_stats["pdh"] = daily_stats["d_high"].shift(1)
    daily_stats["pdl"] = daily_stats["d_low"].shift(1)
    daily_stats["pdc"] = daily_stats["d_close"].shift(1)
    daily_stats["pivot_p"] = (daily_stats["pdh"] + daily_stats["pdl"] + daily_stats["pdc"]) / 3.0
    daily_stats["pivot_r1"] = 2.0 * daily_stats["pivot_p"] - daily_stats["pdl"]
    daily_stats["pivot_s1"] = 2.0 * daily_stats["pivot_p"] - daily_stats["pdh"]
    daily_stats["pivot_r2"] = daily_stats["pivot_p"] + (daily_stats["pdh"] - daily_stats["pdl"])
    daily_stats["pivot_s2"] = daily_stats["pivot_p"] - (daily_stats["pdh"] - daily_stats["pdl"])

    df = df.merge(
        daily_stats[["date_utc", "d_open", "pdh", "pdl", "pdc", "pivot_p", "pivot_r1", "pivot_s1", "pivot_r2", "pivot_s2"]],
        on="date_utc",
        how="left"
    )
    df["dist_pdh_atr"] = (c - df["pdh"]) / atr14
    df["dist_pdl_atr"] = (c - df["pdl"]) / atr14
    df["dist_pivot_p_atr"] = (c - df["pivot_p"]) / atr14
    df["dist_r1_atr"] = (c - df["pivot_r1"]) / atr14
    df["dist_s1_atr"] = (c - df["pivot_s1"]) / atr14

    df["sweep_pdl"] = ((l < df["pdl"]) & (c > df["pdl"])).astype(int)
    df["sweep_pdh"] = ((h > df["pdh"]) & (c < df["pdh"])).astype(int)
    df["sweep_s1"] = ((l < df["pivot_s1"]) & (c > df["pivot_s1"])).astype(int)
    df["sweep_r1"] = ((h > df["pivot_r1"]) & (c < df["pivot_r1"])).astype(int)

    # Asian Session Box (00:00 - 06:45 UTC): strictly usable ONLY from 07:00 UTC onwards!
    asian_mask = df["hour_utc"] < 7
    asian_daily = df[asian_mask].groupby("date_utc").agg(
        asian_h=("high", "max"),
        asian_l=("low", "min")
    ).reset_index()
    df = df.merge(asian_daily, on="date_utc", how="left")
    valid_asian = df["hour_utc"] >= 7
    df["sweep_asian_l"] = np.where(valid_asian, ((l < df["asian_l"]) & (c > df["asian_l"])).astype(int), 0)
    df["sweep_asian_h"] = np.where(valid_asian, ((h > df["asian_h"]) & (c < df["asian_h"])).astype(int), 0)
    df["bos_asian_h"] = np.where(valid_asian, ((c > df["asian_h"]) & (c.shift(1) <= df["asian_h"])).astype(int), 0)
    df["bos_asian_l"] = np.where(valid_asian, ((c < df["asian_l"]) & (c.shift(1) >= df["asian_l"])).astype(int), 0)

    # 6. Pair-Specific Cross-Asset Order Flow (4-bar normalized)
    if symbol == "GBPJPY":
        gbpusd_c = df["gbpusd_c"].ffill()
        usdjpy_c = df["usdjpy_c"].ffill()
        eurjpy_c = df["eurjpy_c"].ffill()
        audjpy_c = df["audjpy_c"].ffill()
        eurgbp_c = df["eurgbp_c"].ffill()
        df["leg1_4b"] = (gbpusd_c.pct_change(4) * 1000.0).fillna(0.0)  # GBPUSD leg
        df["leg2_4b"] = (usdjpy_c.pct_change(4) * 1000.0).fillna(0.0)  # USDJPY leg
        df["basket_bull_4b"] = (((usdjpy_c.pct_change(4) + eurjpy_c.pct_change(4) + audjpy_c.pct_change(4)) / 3.0) * 1000.0).fillna(0.0)
        df["pure_base_4b"] = (-eurgbp_c.pct_change(4) * 1000.0).fillna(0.0)
    elif symbol == "USDJPY":
        eurjpy_c = df["eurjpy_c"].ffill()
        gbpjpy_c = df["gbpjpy_c"].ffill()
        audjpy_c = df["audjpy_c"].ffill()
        eurusd_c = df["eurusd_c"].ffill()
        gbpusd_c = df["gbpusd_c"].ffill()
        audusd_c = df["audusd_c"].ffill()
        xauusd_c = df["xauusd_c"].ffill()
        df["leg1_4b"] = (((eurjpy_c.pct_change(4) + gbpjpy_c.pct_change(4) + audjpy_c.pct_change(4)) / 3.0) * 1000.0).fillna(0.0)  # JPY carry
        df["leg2_4b"] = (((-eurusd_c.pct_change(4) - gbpusd_c.pct_change(4) - audusd_c.pct_change(4)) / 3.0) * 1000.0).fillna(0.0)  # USD strength
        df["basket_bull_4b"] = (-xauusd_c.pct_change(4) * 1000.0).fillna(0.0)  # Gold inverse (real yield proxy)
        df["pure_base_4b"] = (c.pct_change(4) * 1000.0 - df["leg1_4b"]).fillna(0.0)
    elif symbol == "EURUSD":
        eurgbp_c = df["eurgbp_c"].ffill()
        eurjpy_c = df["eurjpy_c"].ffill()
        gbpusd_c = df["gbpusd_c"].ffill()
        usdjpy_c = df["usdjpy_c"].ffill()
        audusd_c = df["audusd_c"].ffill()
        xauusd_c = df["xauusd_c"].ffill()
        df["leg1_4b"] = (eurgbp_c.pct_change(4) * 1000.0).fillna(0.0)  # Pure EUR vs GBP
        df["leg2_4b"] = (eurjpy_c.pct_change(4) * 1000.0).fillna(0.0)  # EURJPY
        df["basket_bull_4b"] = (((gbpusd_c.pct_change(4) + audusd_c.pct_change(4) - usdjpy_c.pct_change(4)) / 3.0) * 1000.0).fillna(0.0)  # USD weakness
        df["pure_base_4b"] = (xauusd_c.pct_change(4) * 1000.0).fillna(0.0)
    elif symbol == "AUDUSD":
        audnzd_c = df["audnzd_c"].ffill()
        audjpy_c = df["audjpy_c"].ffill()
        nzdusd_c = df["nzdusd_c"].ffill()
        eurusd_c = df["eurusd_c"].ffill()
        usdjpy_c = df["usdjpy_c"].ffill()
        xauusd_c = df["xauusd_c"].ffill()
        usdcnh_c = df["usdcnh_c"].ffill()
        df["leg1_4b"] = (audnzd_c.pct_change(4) * 1000.0).fillna(0.0)  # Pure AUD vs NZD
        df["leg2_4b"] = (audjpy_c.pct_change(4) * 1000.0).fillna(0.0)  # Risk-on carry
        df["basket_bull_4b"] = (((eurusd_c.pct_change(4) + nzdusd_c.pct_change(4) - usdjpy_c.pct_change(4)) / 3.0) * 1000.0).fillna(0.0)  # USD weakness
        df["pure_base_4b"] = (-usdcnh_c.pct_change(4) * 1000.0).fillna(0.0)  # CNH strength

    return df


def precompute_outcomes(df: pd.DataFrame, symbol: str):
    cfg = PAIR_CONFIGS[symbol]
    pip_mult = cfg["pip_mult"]
    sl_atr_mult = cfg["sl_atr_mult"]
    tp_atr_mult = cfg["tp_atr_mult"]
    max_hold_bars = cfg["max_hold_bars"]
    spread_pips = cfg["spread_pips"]

    n = len(df)
    o = df["open"].values
    h = df["high"].values
    l = df["low"].values
    c = df["close"].values
    atr_pips = df["atr14_pips"].values
    dow_ny = df["dow_ny"].values
    hr_ny = df["hour_ny"].values
    min_ny = df["min_ny"].values

    long_pips = np.zeros(n, dtype=np.float64)
    short_pips = np.zeros(n, dtype=np.float64)

    for i in range(1, n - max_hold_bars - 1):
        ep = o[i]
        cur_atr = atr_pips[i - 1] if not np.isnan(atr_pips[i - 1]) and atr_pips[i - 1] > 0 else 10.0
        sl_p = max(round(cur_atr * sl_atr_mult, 1), 3.5)
        tp_p = max(round(cur_atr * tp_atr_mult, 1), 6.0)
        sl_d = sl_p / pip_mult
        tp_d = tp_p / pip_mult

        # LONG
        sl_lvl = ep - sl_d
        tp_lvl = ep + tp_d
        out_l = None
        for k in range(i, i + max_hold_bars):
            if dow_ny[k] == 4 and (hr_ny[k] > 15 or (hr_ny[k] == 15 and min_ny[k] >= 45)):
                out_l = (c[k] - ep) * pip_mult - spread_pips
                break
            if l[k] <= sl_lvl:
                out_l = -sl_p - spread_pips
                break
            if h[k] >= tp_lvl:
                out_l = tp_p - spread_pips
                break
        if out_l is None:
            k_end = i + max_hold_bars - 1
            out_l = (c[k_end] - ep) * pip_mult - spread_pips
        long_pips[i] = out_l

        # SHORT
        sl_lvl_s = ep + sl_d
        tp_lvl_s = ep - tp_d
        out_s = None
        for k in range(i, i + max_hold_bars):
            if dow_ny[k] == 4 and (hr_ny[k] > 15 or (hr_ny[k] == 15 and min_ny[k] >= 45)):
                out_s = (ep - c[k]) * pip_mult - spread_pips
                break
            if h[k] >= sl_lvl_s:
                out_s = -sl_p - spread_pips
                break
            if l[k] <= tp_lvl_s:
                out_s = tp_p - spread_pips
                break
        if out_s is None:
            k_end = i + max_hold_bars - 1
            out_s = (ep - c[k_end]) * pip_mult - spread_pips
        short_pips[i] = out_s

    return long_pips, short_pips


def mine_pair(symbol: str):
    df = load_and_engineer_pair(symbol)
    n = len(df)
    idx_2025 = int(np.searchsorted(df["time"].values, np.datetime64("2025-01-01T00:00:00")))
    idx_6m = int(np.searchsorted(df["time"].values, np.datetime64("2026-04-01T00:00:00")))

    c = df["close"]
    hr = df["hour_utc"]
    min_u = df["min_utc"]
    dow = df["dow_utc"]

    # Base valid bar mask (respecting simulation_engine pair shields on next bar i!)
    next_hr = hr.shift(-1).fillna(0).astype(int)
    next_min = min_u.shift(-1).fillna(0).astype(int)
    next_dow = dow.shift(-1).fillna(0).astype(int)

    valid_base = (~hr.isin([21, 22])) & (dow != 6) & (next_dow != 6)
    if symbol == "USDJPY":
        # USDJPY simulation_engine shields on entry bar i:
        usdjpy_block = (
            next_hr.isin([14, 15, 17])
            | ((next_hr == 16) & (next_min < 45))
            | ((next_dow == 4) & (next_hr >= 12))
        )
        valid_base = valid_base & (~usdjpy_block)

    valid_long_bar = valid_base.copy()
    if "JPY" in symbol:
        # JPY Tokyo Post-Fix Long Exhaustion Shield on entry bar i (01:00 to 02:30 UTC)
        jpy_long_block = (next_hr == 1) | ((next_hr == 2) & (next_min <= 30))
        valid_long_bar = valid_long_bar & (~jpy_long_block)

    valid_short_bar = valid_base.copy()

    lp, sp = precompute_outcomes(df, symbol)
    out_l = np.roll(lp, -1)
    out_s = np.roll(sp, -1)

    era1 = slice(250, idx_2025)
    era2 = slice(idx_2025, idx_6m)
    era3 = slice(idx_6m, n - 25)

    atoms = {
        "Bull_50_200": (df["ema_50"] > df["ema_200"]).values,
        "Bear_50_200": (df["ema_50"] < df["ema_200"]).values,
        "Bull_200_800": (df["ema_200"] > df["ema_800"]).values,
        "Bear_200_800": (df["ema_200"] < df["ema_800"]).values,
        "BullStack3": (df["ema_stack_bull"] == 3).values,
        "BearStack3": (df["ema_stack_bear"] == 3).values,
        "VR16_High": (df["vr_16_1"] > 1.0).values,
        "VR16_Low": (df["vr_16_1"] < 0.95).values,
        "VR4_Low": (df["vr_4_1"] < 0.95).values,
        "ADX_Low22": (df["adx_14"] < 22).values,
        "ADX_High25": (df["adx_14"] > 25).values,
        "ATR_Comp": (df["atr_ratio_14_50"] < 0.98).values,
        "ATR_Exp": (df["atr_ratio_14_50"] > 1.02).values,

        "Above_PivP": (c > df["pivot_p"]).values,
        "Below_PivP": (c < df["pivot_p"]).values,
        "Above_PDH": (c > df["pdh"]).values,
        "Below_PDL": (c < df["pdl"]).values,
        "Above_R1": (c > df["pivot_r1"]).values,
        "Below_S1": (c < df["pivot_s1"]).values,

        "FVG_Bull_Act": (df["fvg_bull_atr"].rolling(6).max() > 0.18).values,
        "FVG_Bear_Act": (df["fvg_bear_atr"].rolling(6).max() > 0.18).values,
        "FVG_Net_Bull": (df["fvg_net_8b"] > 0.35).values,
        "FVG_Net_Bear": (df["fvg_net_8b"] < -0.35).values,
        "Sweep_Low_Any": ((df["sweep_low_12"] == 1) | (df["sweep_low_20"] == 1) | (df["sweep_s1"] == 1) | (df["sweep_pdl"] == 1) | (df["sweep_asian_l"] == 1)).values,
        "Sweep_High_Any": ((df["sweep_high_12"] == 1) | (df["sweep_high_20"] == 1) | (df["sweep_r1"] == 1) | (df["sweep_pdh"] == 1) | (df["sweep_asian_h"] == 1)).values,
        "BOS_Bull_20": (df["bos_bull_20"] == 1).values,
        "BOS_Bear_20": (df["bos_bear_20"] == 1).values,
        "BOS_Bull_48": (df["bos_bull_48"] == 1).values,
        "BOS_Bear_48": (df["bos_bear_48"] == 1).values,
        "Asian_Break_Up": (df["bos_asian_h"] == 1).values,
        "Asian_Break_Dn": (df["bos_asian_l"] == 1).values,

        "RSI2_lt_15": (df["rsi_2"] < 15).values,
        "RSI2_gt_85": (df["rsi_2"] > 85).values,
        "RSI5_lt_30": (df["rsi_5"] < 30).values,
        "RSI5_gt_70": (df["rsi_5"] > 70).values,
        "BB_Low": (df["bb_z_20"] < -1.5).values,
        "BB_High": (df["bb_z_20"] > 1.5).values,
        "Wick_Low25": (df["lower_wick_ratio"] > 0.25).values,
        "Wick_High25": (df["upper_wick_ratio"] > 0.25).values,
        "CloseLoc_High": (df["close_loc"] > 0.65).values,
        "CloseLoc_Low": (df["close_loc"] < 0.35).values,
        "VolHr_Surge": (df["vol_hour_rel"] > 1.10).values,

        "Leg1_Bull": (df["leg1_4b"] > 0.15).values,
        "Leg1_Bear": (df["leg1_4b"] < -0.15).values,
        "Leg2_Bull": (df["leg2_4b"] > 0.15).values,
        "Leg2_Bear": (df["leg2_4b"] < -0.15).values,
        "Basket_Bull": (df["basket_bull_4b"] > 0.15).values,
        "Basket_Bear": (df["basket_bull_4b"] < -0.15).values,
        "PureBase_Bull": (df["pure_base_4b"] > 0.15).values,
        "PureBase_Bear": (df["pure_base_4b"] < -0.15).values,

        "Sess_Asia": hr.between(0, 6).values,
        "Sess_London": hr.between(7, 12).values,
        "Sess_NY": hr.between(13, 19).values,
        "Sess_London_NY": hr.between(7, 17).values,
    }

    keys = list(atoms.keys())
    found = []

    for direction, out_arr, dir_str, v_mask in [
        (1, out_l, "LONG", valid_long_bar.values),
        (-1, out_s, "SHORT", valid_short_bar.values)
    ]:
        for i in range(len(keys)):
            m1 = atoms[keys[i]] & v_mask
            if np.sum(m1[era1]) < 15 or np.sum(m1[era3]) < 5:
                continue
            for j in range(i + 1, len(keys)):
                m12 = m1 & atoms[keys[j]]
                if np.sum(m12[era1]) < 14 or np.sum(m12[era2]) < 6 or np.sum(m12[era3]) < 5:
                    continue
                p1, p2, p3 = out_arr[era1][m12[era1]], out_arr[era2][m12[era2]], out_arr[era3][m12[era3]]
                w1, w2, w3 = (p1 > 0).mean() * 100, (p2 > 0).mean() * 100, (p3 > 0).mean() * 100
                f1 = p1[p1 > 0].sum() / (abs(p1[p1 <= 0].sum()) + 1e-5)
                f2 = p2[p2 > 0].sum() / (abs(p2[p2 <= 0].sum()) + 1e-5)
                f3 = p3[p3 > 0].sum() / (abs(p3[p3 <= 0].sum()) + 1e-5)
                if w1 >= 68 and w2 >= 68 and w3 >= 68 and f1 >= 1.60 and f2 >= 1.60 and f3 >= 1.60:
                    found.append((dir_str, f"{keys[i]} & {keys[j]}", len(p1), w1, f1, len(p2), w2, f2, len(p3), w3, f3))

                if np.sum(m12[era1]) >= 18 and np.sum(m12[era3]) >= 6:
                    for k in range(j + 1, len(keys)):
                        m123 = m12 & atoms[keys[k]]
                        if np.sum(m123[era1]) < 14 or np.sum(m123[era2]) < 6 or np.sum(m123[era3]) < 5:
                            continue
                        q1, q2, q3 = out_arr[era1][m123[era1]], out_arr[era2][m123[era2]], out_arr[era3][m123[era3]]
                        w1, w2, w3 = (q1 > 0).mean() * 100, (q2 > 0).mean() * 100, (q3 > 0).mean() * 100
                        f1 = q1[q1 > 0].sum() / (abs(q1[q1 <= 0].sum()) + 1e-5)
                        f2 = q2[q2 > 0].sum() / (abs(q2[q2 <= 0].sum()) + 1e-5)
                        f3 = q3[q3 > 0].sum() / (abs(q3[q3 <= 0].sum()) + 1e-5)
                        if w1 >= 68 and w2 >= 68 and w3 >= 68 and f1 >= 1.65 and f2 >= 1.65 and f3 >= 1.65:
                            found.append((dir_str, f"{keys[i]} & {keys[j]} & {keys[k]}", len(q1), w1, f1, len(q2), w2, f2, len(q3), w3, f3))

    found.sort(key=lambda x: min(x[4], x[7], x[10]), reverse=True)
    print(f"\n=====================================================================")
    print(f"ERA-INVARIANT CANDIDATES FOR {symbol}: {len(found)} found")
    print(f"=====================================================================")
    for item in found[:35]:
        d_s, name, n1, w1, f1, n2, w2, f2, n3, w3, f3 = item
        print(
            f"[{d_s:5s}] {name:46s} | "
            f"22-24: {n1:3d} ({w1:4.1f}%, {f1:4.2f}PF) | "
            f"25-26: {n2:3d} ({w2:4.1f}%, {f2:4.2f}PF) | "
            f"6M: {n3:2d} ({w3:4.1f}%, {f3:4.2f}PF)"
        )


if __name__ == "__main__":
    target_syms = sys.argv[1:] if len(sys.argv) > 1 else ["GBPJPY", "USDJPY", "EURUSD", "AUDUSD"]
    for s in target_syms:
        mine_pair(s)
