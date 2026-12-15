"""
GBPUSD Fresh-Slate Data Audit, Feature Engineering & Era-Invariant Discovery
Strictly Zero-Lookahead, No Data Leakage, No Breakeven (`enable_breakeven=False`).
Audits:
- `data/historical/GBPUSD_M15.parquet` (100,000 bars, 2022-09-22 to 2026-10-01)
- Cross-Asset Triangular & Dollar Legs (`EURGBP_M15`, `EURUSD_M15`, `GBPJPY_M15`, `USDJPY_M15`, `AUDUSD_M15`)
- Partitions into 3 strict regimes:
  * Era 1 (2022-2024): Post-Truss Recovery & BOE Hiking Cycle (1.04 -> 1.34)
  * Era 2 (2025-Mar 2026): Broad Consolidation & Range/Trend Alternation (1.21 -> 1.37)
  * Era 3 (Apr 2026-Oct 2026): Modern High-Level Regime (1.31 -> 1.385)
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

HIST_DIR = PROJECT_ROOT / "data" / "historical"
MODELS_DIR = PROJECT_ROOT / "models"


def load_and_audit_gbpusd() -> pd.DataFrame:
    df = pd.read_parquet(HIST_DIR / "GBPUSD_M15.parquet")
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time").drop_duplicates("time").reset_index(drop=True)

    # Harmonize volume column name (GBPUSD_M15 has `tick_volume`)
    if "volume" not in df.columns and "tick_volume" in df.columns:
        df["volume"] = df["tick_volume"].astype(float)
    elif "volume" in df.columns:
        df["volume"] = df["volume"].astype(float)
    else:
        df["volume"] = 1000.0

    # Strictly causal backward merge_asof of Cross-Assets:
    # EURGBP (pure GBP vs EUR leg!), GBPJPY (GBP risk-on leg!), EURUSD, USDJPY, AUDUSD
    for sym in ["EURGBP", "GBPJPY", "EURUSD", "USDJPY", "AUDUSD"]:
        c_p = HIST_DIR / f"{sym}_M15.parquet"
        if c_p.exists():
            cdf = pd.read_parquet(c_p)[["time", "close"]].copy()
            cdf["time"] = pd.to_datetime(cdf["time"], utc=True)
            cdf = cdf.sort_values("time").drop_duplicates("time")
            cdf.rename(columns={"close": f"{sym.lower()}_c"}, inplace=True)
            df = pd.merge_asof(df, cdf, on="time", direction="backward")

    return df


def engineer_gbpusd_causal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes strictly causal features at bar t (using only closed data up to bar t).
    Zero lookahead:
    - Daily Pivots (PDH, PDL, PDC, P, R1, S1, R2, S2) are computed by UTC date and shifted by +1 full day!
    - Asian Session Box (00:00 - 06:45 UTC) is masked out before 07:00 UTC!
    - Swing highs/lows use `.shift(1).rolling(lb)` so bar t compares against prior completed N bars!
    """
    df = df.copy()
    pip_mult = 10000.0
    o = df["open"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    c = df["close"].astype(float)
    v = df["volume"].astype(float)

    prev_c = c.shift(1).fillna(o)
    tr = np.maximum(h - l, np.maximum((h - prev_c).abs(), (l - prev_c).abs()))
    atr14 = tr.ewm(span=14, adjust=False).mean().clip(lower=0.0002)
    atr50 = tr.ewm(span=50, adjust=False).mean().clip(lower=0.0002)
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

    # 1. Microstructure & Candle Anatomy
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

    # Same-hour rolling 20-day median volume (eliminates session/year volume scale drift!)
    vol_same_hr = df.groupby("hour_utc")["volume"].transform(
        lambda s: s.shift(1).rolling(80, min_periods=10).median()
    ).clip(lower=1.0)
    df["vol_hour_rel"] = (v / vol_same_hr).clip(0.0, 5.0)

    # 2. Multi-Scale Returns & Trend Structure
    for n in [1, 2, 4, 8, 16, 32, 96]:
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
        df[f"bb_width_{w}_atr"] = (4.0 * std) / atr14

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

    # 4. SMC / Fair Value Gaps (FVG) / Liquidity Sweeps / BOS
    fvg_bull_size = (l - h.shift(2)).clip(lower=0.0) / atr14
    fvg_bear_size = (l.shift(2) - h).clip(lower=0.0) / atr14
    df["fvg_bull_atr"] = fvg_bull_size
    df["fvg_bear_atr"] = fvg_bear_size
    df["fvg_bull_recent3"] = fvg_bull_size.rolling(3).max()
    df["fvg_bear_recent3"] = fvg_bear_size.rolling(3).max()
    df["fvg_net_8b"] = (fvg_bull_size.rolling(8).sum() - fvg_bear_size.rolling(8).sum()).clip(-10.0, 10.0)

    for lb in [12, 20, 48, 96]:
        sw_h = h.shift(1).rolling(lb, min_periods=5).max()
        sw_l = l.shift(1).rolling(lb, min_periods=5).min()
        df[f"dist_sw_h_{lb}_atr"] = (c - sw_h) / atr14
        df[f"dist_sw_l_{lb}_atr"] = (c - sw_l) / atr14
        df[f"range_pos_{lb}"] = (c - sw_l) / (sw_h - sw_l + 1e-5)
        df[f"sweep_low_{lb}"] = ((l < sw_l) & (c > sw_l)).astype(int)
        df[f"sweep_high_{lb}"] = ((h > sw_h) & (c < sw_h)).astype(int)
        df[f"bos_bull_{lb}"] = ((c > sw_h) & (c > o)).astype(int)
        df[f"bos_bear_{lb}"] = ((c < sw_l) & (c < o)).astype(int)

    # 5. Classical Daily Pivots & Prior Day High/Low (Strictly shifted by +1 UTC day -> Zero Lookahead!)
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

    df["dist_day_open_atr"] = (c - df["d_open"]) / atr14
    df["dist_pdh_atr"] = (c - df["pdh"]) / atr14
    df["dist_pdl_atr"] = (c - df["pdl"]) / atr14
    df["dist_pivot_p_atr"] = (c - df["pivot_p"]) / atr14
    df["dist_r1_atr"] = (c - df["pivot_r1"]) / atr14
    df["dist_s1_atr"] = (c - df["pivot_s1"]) / atr14
    df["dist_r2_atr"] = (c - df["pivot_r2"]) / atr14
    df["dist_s2_atr"] = (c - df["pivot_s2"]) / atr14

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
    df["dist_asian_h_atr"] = np.where(valid_asian, (c - df["asian_h"]) / atr14, 0.0)
    df["dist_asian_l_atr"] = np.where(valid_asian, (c - df["asian_l"]) / atr14, 0.0)
    df["asian_range_atr"] = np.where(valid_asian, (df["asian_h"] - df["asian_l"]) / atr14, 0.0)
    df["sweep_asian_l"] = np.where(valid_asian, ((l < df["asian_l"]) & (c > df["asian_l"])).astype(int), 0)
    df["sweep_asian_h"] = np.where(valid_asian, ((h > df["asian_h"]) & (c < df["asian_h"])).astype(int), 0)
    df["bos_asian_h"] = np.where(valid_asian, ((c > df["asian_h"]) & (c.shift(1) <= df["asian_h"])).astype(int), 0)
    df["bos_asian_l"] = np.where(valid_asian, ((c < df["asian_l"]) & (c.shift(1) >= df["asian_l"])).astype(int), 0)

    # 6. Cross-Asset Sterling & Dollar Order Flow (EURGBP, GBPJPY, EURUSD, USDJPY, AUDUSD)
    eurgbp_c = df["eurgbp_c"].ffill() if "eurgbp_c" in df.columns else (1.0 / c)
    gbpjpy_c = df["gbpjpy_c"].ffill() if "gbpjpy_c" in df.columns else c
    eurusd_c = df["eurusd_c"].ffill() if "eurusd_c" in df.columns else c
    usdjpy_c = df["usdjpy_c"].ffill() if "usdjpy_c" in df.columns else c
    audusd_c = df["audusd_c"].ffill() if "audusd_c" in df.columns else c

    for n in [1, 4, 16]:
        # Falling EURGBP = Pure Sterling (GBP) Strength against Euro!
        gbp_vs_eur = -eurgbp_c.pct_change(n) * 1000.0
        # Rising GBPJPY = Sterling Risk-On Strength!
        gbpjpy_ret = gbpjpy_c.pct_change(n) * 1000.0
        # Broad USD Weakness (Rising EURUSD, AUDUSD, Falling USDJPY)
        usd_weak = ((eurusd_c.pct_change(n) + audusd_c.pct_change(n) - usdjpy_c.pct_change(n)) / 3.0) * 1000.0

        df[f"gbp_pure_strength_{n}b"] = gbp_vs_eur.fillna(0.0)
        df[f"gbpjpy_mom_{n}b"] = gbpjpy_ret.fillna(0.0)
        df[f"usd_weakness_{n}b"] = usd_weak.fillna(0.0)
        # Leg Driver: Is GBPUSD moving because of pure GBP strength or USD weakness?
        df[f"gbp_leg_driver_{n}b"] = (gbp_vs_eur + usd_weak).fillna(0.0)

    return df


if __name__ == "__main__":
    df = load_and_audit_gbpusd()
    df = engineer_gbpusd_causal_features(df)
    print(f"GBPUSD Feature Matrix Ready: {len(df):,} bars | {len(df.columns)} columns.")
    print("ATR(14) Pips by Year:")
    print(df.groupby(df["time"].dt.year)[["close", "atr14_pips"]].agg({"close": "mean", "atr14_pips": ["mean", "median"]}))
