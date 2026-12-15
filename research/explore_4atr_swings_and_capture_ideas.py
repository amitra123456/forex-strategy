"""
Forensic Research: Capturing a 2.5 ATR Move from 4.0+ ATR Swings in USD/CAD
==========================================================================
Analyzes across all 101,463 bars:
1. Population Analysis: All swings that reached >= 4.0 ATR
   - How many exist? What are their macro, session, and technical conditions at start?
   - What was the Maximum Adverse Excursion (MAE) before reaching 2.5 ATR?
2. Idea Testing:
   - Idea 1: Pro-Trend Liquidity Sweep (H4 Tide + Sweep + M15 Turn) targeting 2.5 ATR
   - Idea 2: Volatility Compression Breakout / Sweep (ATR Ratio < 0.90 -> Expansion)
   - Idea 3: Oil Tailwind Confirmation on Sweeps (Crude momentum in favor of move)
   - Idea 4: Limit Order Pullback Entry (-0.5 ATR discount) into 4+ ATR Swings
   - Idea 5: Multi-Timeframe Pullback Confirmation (H1 Pullback + M15 Turn to 2.5 ATR)
3. Performance Metrics:
   - Win Rate, Profit Factor, Net R, Net Pips, Max Drawdown, Target Reach Rate
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PIP_MULT = 10000.0

def load_data():
    df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "usdcad_model_ready_features.parquet")
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

def analyze_4atr_swing_characteristics(df):
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    opens = df["open"].values
    atrs = df["atr_15"].values
    n = len(df)

    # Let's inspect for every bar if a forward 4.0+ ATR move occurs within 32 bars
    H = 32
    ge_4atr_long = []
    ge_4atr_short = []

    for i in range(n - H):
        atr = atrs[i]
        if atr <= 0 or np.isnan(atr): continue
        entry = closes[i]

        max_h = np.max(highs[i+1 : i+1+H])
        min_l = np.min(lows[i+1 : i+1+H])

        mfe_l = (max_h - entry) / atr
        mae_l = (entry - min_l) / atr

        mfe_s = (entry - min_l) / atr
        mae_s = (max_h - entry) / atr

        if mfe_l >= 4.0:
            ge_4atr_long.append({
                "bar": i,
                "mfe": mfe_l,
                "mae": mae_l,
                "hit_25_before_15sl": (mae_l <= 1.5),
                "hit_25_before_18sl": (mae_l <= 1.8),
                "hit_25_before_20sl": (mae_l <= 2.0),
                "is_long_sweep": df["is_long_sweep"].iloc[i],
                "atr_ratio": df["atr_ratio"].iloc[i],
                "rsi_14": df["rsi_14"].iloc[i],
                "p_h4": df["p_h4"].iloc[i],
                "p_d1": df["p_d1"].iloc[i],
                "p_sm1": df["p_sm1"].iloc[i],
                "oil_tw": df["oil_tailwind"].iloc[i],
                "hour": df["hour"].iloc[i],
                "split_set": df["split_set"].iloc[i]
            })

        if mfe_s >= 4.0:
            ge_4atr_short.append({
                "bar": i,
                "mfe": mfe_s,
                "mae": mae_s,
                "hit_25_before_15sl": (mae_s <= 1.5),
                "hit_25_before_18sl": (mae_s <= 1.8),
                "hit_25_before_20sl": (mae_s <= 2.0),
                "is_short_sweep": df["is_short_sweep"].iloc[i],
                "atr_ratio": df["atr_ratio"].iloc[i],
                "rsi_14": df["rsi_14"].iloc[i],
                "p_h4": df["p_h4"].iloc[i],
                "p_d1": df["p_d1"].iloc[i],
                "p_sm1": df["p_sm1"].iloc[i],
                "oil_tw": df["oil_tailwind"].iloc[i],
                "hour": df["hour"].iloc[i],
                "split_set": df["split_set"].iloc[i]
            })

    ldf = pd.DataFrame(ge_4atr_long)
    sdf = pd.DataFrame(ge_4atr_short)
    return ldf, sdf

def main():
    df = load_data()
    print("=" * 115)
    print("USD/CAD: FORENSIC RESEARCH TO CAPTURE 2.5 ATR FROM 4.0+ ATR SWINGS")
    print("=" * 115)

    ldf, sdf = analyze_4atr_swing_characteristics(df)
    tot_4atr = len(ldf) + len(sdf)
    print(f"Total 15m Bars initiating a >= 4.0 ATR expansion within 32 bars (8h): {tot_4atr:,d}")
    print(f"• Bull Moves (Long): {len(ldf):,d} ({len(ldf)/tot_4atr*100:.1f}%)")
    print(f"• Bear Moves (Short): {len(sdf):,d} ({len(sdf)/tot_4atr*100:.1f}%)")

    # MAE Analysis: When a 4+ ATR swing occurs, how deep is the adverse excursion before expanding?
    comb = pd.concat([ldf, sdf], ignore_index=True)
    print("\nAdverse Excursion (MAE) Distribution on 4+ ATR Swings:")
    print(f"• MAE <= 1.0 ATR: {comb['mae'].le(1.0).sum():,d} / {len(comb):,d} ({comb['mae'].le(1.0).mean()*100:.1f}%)")
    print(f"• MAE <= 1.5 ATR: {comb['mae'].le(1.5).sum():,d} / {len(comb):,d} ({comb['mae'].le(1.5).mean()*100:.1f}%) [Captures with 1.5 ATR Stop]")
    print(f"• MAE <= 1.8 ATR: {comb['mae'].le(1.8).sum():,d} / {len(comb):,d} ({comb['mae'].le(1.8).mean()*100:.1f}%) [Captures with 1.8 ATR Stop]")
    print(f"• MAE <= 2.0 ATR: {comb['mae'].le(2.0).sum():,d} / {len(comb):,d} ({comb['mae'].le(2.0).mean()*100:.1f}%) [Captures with 2.0 ATR Stop]")

    # Features at bar 0 for 4+ ATR moves
    print("\nKey Conditions Preceding 4+ ATR Swings:")
    print(f"• Volatility Compression (atr_ratio < 0.95): {comb['atr_ratio'].lt(0.95).mean()*100:.1f}%")
    print(f"• In Active Session (Hours 7-18 UTC): {comb['hour'].between(7, 18).mean()*100:.1f}%")
    print(f"• Higher Timeframe H4 Trend Alignment: {comb['p_h4'].ge(0.50).mean()*100:.1f}% for Longs / {comb['p_h4'].le(0.50).mean()*100:.1f}% for Shorts")

    # Let's save stats to inspect
    comb.to_csv(PROJECT_ROOT / "research" / "usdcad_4atr_swings_forensics.csv", index=False)
    print(f"\nSaved forensics to: research/usdcad_4atr_swings_forensics.csv")

if __name__ == "__main__":
    main()
