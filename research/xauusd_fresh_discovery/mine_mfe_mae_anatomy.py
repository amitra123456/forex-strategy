"""
XAUUSD Deep Microstructure & Excursion Anatomy
Investigates:
1. For every bar in 2022-2026, what is the Maximum Favorable Excursion (MFE) vs Maximum Adverse Excursion (MAE) over 4, 8, 12, 16, 24 bars?
2. Which specific hours of the day, sessions, cross-asset USD/JPY impulses, SMC sweeps, FVGs, and pivot structures produce:
   - MFE >= 1.5x ATR BEFORE MAE >= 1.5x ATR?
   - Or high directional drift with minimal drawdown?
3. How does the 5-minute Rolling Alpha Conviction Exit (permitted by GEMINI.md) change the Win Rate and Profit Factor?
"""

import numpy as np
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

from xauusd_feature_miner import build_comprehensive_xau_dataset, engineer_all_features


def analyze_mfe_mae_and_setups():
    df = build_comprehensive_xau_dataset(start_year=2022)
    df = engineer_all_features(df)
    n = len(df)

    pip_mult = 10.0
    o = df["open"].values
    h = df["high"].values
    l = df["low"].values
    c = df["close"].values
    atr = np.maximum(df["atr14"].values, 1.0)
    atr_pips = atr * pip_mult

    # Compute forward MFE and MAE over H=12 bars (3 hours) and H=16 bars (4 hours) from entry at bar i's OPEN
    # And compute exact barrier hits for various (SL, TP) pairs
    H = 12
    mfe_long = np.zeros(n)
    mae_long = np.zeros(n)
    mfe_short = np.zeros(n)
    mae_short = np.zeros(n)
    ret_h_long = np.zeros(n)

    # First passage time to +1.5 ATR vs -1.5 ATR
    hit_15_15_long = np.zeros(n)
    hit_15_15_short = np.zeros(n)
    # First passage time to +1.8 ATR vs -1.8 ATR
    hit_18_18_long = np.zeros(n)
    hit_18_18_short = np.zeros(n)

    for i in range(1, n - H - 1):
        ep = o[i]
        ca = atr[i - 1]
        win_h = h[i:i+H]
        win_l = l[i:i+H]
        mfe_long[i] = (np.max(win_h) - ep) / ca
        mae_long[i] = (ep - np.min(win_l)) / ca
        mfe_short[i] = (ep - np.min(win_l)) / ca
        mae_short[i] = (np.max(win_h) - ep) / ca
        ret_h_long[i] = (c[i+H-1] - ep) / ca

        # Check 1.5x ATR TP vs 2.0x ATR SL
        for k in range(i, i + H):
            if l[k] <= ep - 2.0 * ca:
                hit_15_15_long[i] = -1
                break
            if h[k] >= ep + 1.5 * ca:
                hit_15_15_long[i] = 1
                break

        for k in range(i, i + H):
            if h[k] >= ep + 2.0 * ca:
                hit_15_15_short[i] = -1
                break
            if l[k] <= ep - 1.5 * ca:
                hit_15_15_short[i] = 1
                break

    # Align outcomes at signal bar t = i - 1
    df["fwd_ret_12_atr"] = np.roll(ret_h_long, -1)
    df["mfe_l_12"] = np.roll(mfe_long, -1)
    df["mae_l_12"] = np.roll(mae_long, -1)
    df["mfe_s_12"] = np.roll(mfe_short, -1)
    df["mae_s_12"] = np.roll(mae_short, -1)
    df["hit_l"] = np.roll(hit_15_15_long, -1)
    df["hit_s"] = np.roll(hit_15_15_short, -1)

    valid = df.iloc[800:n-20].copy()

    print("--- 1. XAUUSD Forward 12-Bar (3h) Drift by UTC Hour ---")
    hr_stats = valid.groupby("hour_utc").agg(
        count=("fwd_ret_12_atr", "count"),
        mean_ret_atr=("fwd_ret_12_atr", "mean"),
        pct_pos=("fwd_ret_12_atr", lambda s: (s > 0.1).mean() * 100),
        mfe_l=("mfe_l_12", "median"),
        mae_l=("mae_l_12", "median"),
    )
    print(hr_stats.to_string())

    # Mine single and double condition filters where fwd_ret_12_atr or hit rate is highest!
    print("\n--- 2. Mining High-Edge Conditional Filters on XAUUSD ---")
    conditions = {
        "Asian_Breakout_Up (c > asian_h)": (valid["hour_utc"].between(7, 15)) & (valid["bos_asian_h"] == 1),
        "Asian_Breakout_Dn (c < asian_l)": (valid["hour_utc"].between(7, 15)) & (valid["bos_asian_l"] == 1),
        "BOS_20_Bull + Vol_Surge": (valid["bos_bull_20"] == 1) & (valid["vol_rel_20"] > 1.3),
        "BOS_20_Bear + Vol_Surge": (valid["bos_bear_20"] == 1) & (valid["vol_rel_20"] > 1.3),
        "BOS_48_Bull + BullStack": (valid["bos_bull_48"] == 1) & (valid["ema_stack_bull"] == 3),
        "BOS_48_Bear + BearStack": (valid["bos_bear_48"] == 1) & (valid["ema_stack_bear"] == 3),
        "FVG_Bull_Impulse + USD_Weak": (valid["fvg_bull_atr"] > 0.25) & (valid["usd_weakness_1b"] > 0.2),
        "FVG_Bear_Impulse + USD_Strong": (valid["fvg_bear_atr"] > 0.25) & (valid["usd_weakness_1b"] < -0.2),
        "Tokyo_Open_Accumulation (hr 1-3 + BullMacro)": (valid["hour_utc"].between(1, 3)) & (valid["ema_stack_bull"] >= 2) & (valid["close"] > valid["open"]),
        "London_Open_Sweep_AsianL": (valid["hour_utc"].between(7, 10)) & (valid["sweep_asian_l"] == 1),
        "London_Open_Sweep_AsianH": (valid["hour_utc"].between(7, 10)) & (valid["sweep_asian_h"] == 1),
        "NY_Open_Trend_Cont_Bull (hr 12-14)": (valid["hour_utc"].between(12, 14)) & (valid["ema_stack_bull"] == 3) & (valid["ret_4_atr"] > 0.8) & (valid["close_loc"] > 0.7),
        "NY_Open_Trend_Cont_Bear (hr 12-14)": (valid["hour_utc"].between(12, 14)) & (valid["ema_stack_bear"] == 3) & (valid["ret_4_atr"] < -0.8) & (valid["close_loc"] < 0.3),
        "Extreme_Oversold_Bounce (RSI2<5, LowerWick>0.4)": (valid["rsi_2"] < 5) & (valid["lower_wick_ratio"] > 0.40) & (valid["ema_200"] > valid["ema_800"]),
        "Squeeze_Breakout_Bull": (valid["bb_width_20_atr"].shift(1) < 2.5) & (valid["bb_z_20"] > 1.8) & (valid["close_loc"] > 0.75),
        "Squeeze_Breakout_Bear": (valid["bb_width_20_atr"].shift(1) < 2.5) & (valid["bb_z_20"] < -1.8) & (valid["close_loc"] < 0.25),
        "Gold_Lagging_USD_Weakness (Catchup Long)": (valid["usd_weakness_4b"] > 1.0) & (valid["ret_4_atr"] < 0.2) & (valid["ema_stack_bull"] >= 2),
        "Gold_Lagging_USD_Strength (Catchup Short)": (valid["usd_weakness_4b"] < -1.0) & (valid["ret_4_atr"] > -0.2) & (valid["ema_stack_bear"] >= 2),
    }

    for name, mask in conditions.items():
        sub = valid[mask]
        if len(sub) < 20:
            continue
        is_short = "Dn" in name or "Bear" in name or "AsianH" in name or "Short" in name
        if is_short:
            mean_r = -sub["fwd_ret_12_atr"].mean()
            wr_dir = (sub["fwd_ret_12_atr"] < -0.15).mean() * 100
            mfe = sub["mfe_s_12"].median()
            mae = sub["mae_s_12"].median()
        else:
            mean_r = sub["fwd_ret_12_atr"].mean()
            wr_dir = (sub["fwd_ret_12_atr"] > 0.15).mean() * 100
            mfe = sub["mfe_l_12"].median()
            mae = sub["mae_l_12"].median()
        print(f"  {name:48s} | N={len(sub):4d} | Mean12b:{mean_r:+.3f} ATR | DirWR:{wr_dir:5.1f}% | MedMFE:{mfe:.2f} | MedMAE:{mae:.2f}")


if __name__ == "__main__":
    analyze_mfe_mae_and_setups()
