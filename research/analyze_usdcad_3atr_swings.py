"""
USD/CAD: Comprehensive 3.0 ATR Swing Moves Analysis Across All Historical Data
=============================================================================
Calculates across all 101,463 bars (4.08 Years: Sept 2022 - Oct 2026):

PART 1: ZigZag / Pivot Structural Swings >= 3.0 ATR
- Total count of continuous market swings >= 3.0 ATR (with 2.0 ATR reversal confirmation)
- Breakdown: Bull Swings vs Bear Swings
- Amplitude distribution: 3.0 - 4.0 ATR, 4.0 - 5.0 ATR, 5.0 - 6.0 ATR, >= 6.0 ATR
- Duration (average bars & hours)
- Distribution per year / partition (All Data, In-Sample, Out-of-Sample)

PART 2: Forward Excursion Swings >= 3.0 ATR from Any Bar
- Horizons: 16 bars (4h), 24 bars (6h), 32 bars (8h), 48 bars (12h), 64 bars (16h)
- Count and percentage of bars leading to >= 3.0 ATR expansion

PART 3: SM Liquidity Sweep Forward Excursion Analysis
- Given a liquidity sweep event (is_long_sweep / is_short_sweep):
  * How many deliver >= 2.0 ATR, >= 2.5 ATR, >= 3.0 ATR, >= 4.0 ATR, >= 5.0 ATR?
  * What is the success rate before hitting 1.0 ATR, 1.5 ATR, 2.0 ATR adverse excursion?
  * How does SM1 ML probability filter (P(SM1) >= 0.38, >= 0.40) & H4 TrendNet affect 3 ATR attainment?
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

def analyze_zigzag_swings(df, reversal_mult=2.0, min_atr_mult=3.0):
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr_15"].values
    times = pd.to_datetime(df["time"], utc=True)
    n = len(df)

    swings = []
    current_dir = 0
    pivot_idx = 0
    pivot_price = closes[0]

    for i in range(1, n):
        atr = atrs[i]
        if np.isnan(atr) or atr <= 0:
            continue

        if current_dir == 0:
            if highs[i] - pivot_price >= reversal_mult * atr:
                current_dir = 1
                pivot_idx = i
                pivot_price = highs[i]
            elif pivot_price - lows[i] >= reversal_mult * atr:
                current_dir = -1
                pivot_idx = i
                pivot_price = lows[i]
        elif current_dir == 1:
            if highs[i] > pivot_price:
                pivot_price = highs[i]
                pivot_idx = i
            elif pivot_price - lows[i] >= reversal_mult * atr:
                start_idx = swings[-1]["end_idx"] if len(swings) > 0 else 0
                start_price = swings[-1]["end_price"] if len(swings) > 0 else lows[start_idx]
                swing_atr = atrs[pivot_idx] if atrs[pivot_idx] > 0 else 0.00078
                amp = pivot_price - start_price
                mult = amp / swing_atr

                swings.append({
                    "type": "BULL",
                    "start_idx": start_idx,
                    "start_time": times.iloc[start_idx],
                    "start_price": start_price,
                    "end_idx": pivot_idx,
                    "end_time": times.iloc[pivot_idx],
                    "end_price": pivot_price,
                    "bars": pivot_idx - start_idx,
                    "amp_pips": amp * PIP_MULT,
                    "atr_mult": mult,
                    "atr_pips": swing_atr * PIP_MULT,
                    "split_set": df["split_set"].iloc[pivot_idx] if "split_set" in df.columns else "UNKNOWN"
                })
                current_dir = -1
                pivot_idx = i
                pivot_price = lows[i]
        elif current_dir == -1:
            if lows[i] < pivot_price:
                pivot_price = lows[i]
                pivot_idx = i
            elif highs[i] - pivot_price >= reversal_mult * atr:
                start_idx = swings[-1]["end_idx"] if len(swings) > 0 else 0
                start_price = swings[-1]["end_price"] if len(swings) > 0 else highs[start_idx]
                swing_atr = atrs[pivot_idx] if atrs[pivot_idx] > 0 else 0.00078
                amp = start_price - pivot_price
                mult = amp / swing_atr

                swings.append({
                    "type": "BEAR",
                    "start_idx": start_idx,
                    "start_time": times.iloc[start_idx],
                    "start_price": start_price,
                    "end_idx": pivot_idx,
                    "end_time": times.iloc[pivot_idx],
                    "end_price": pivot_price,
                    "bars": pivot_idx - start_idx,
                    "amp_pips": amp * PIP_MULT,
                    "atr_mult": mult,
                    "atr_pips": swing_atr * PIP_MULT,
                    "split_set": df["split_set"].iloc[pivot_idx] if "split_set" in df.columns else "UNKNOWN"
                })
                current_dir = 1
                pivot_idx = i
                pivot_price = highs[i]

    sdf = pd.DataFrame(swings)
    return sdf

def analyze_sweep_3atr_expansions(df):
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr_15"].values
    n = len(df)

    l_sw = (df["is_long_sweep"] == 1).values
    s_sw = (df["is_short_sweep"] == 1).values
    p_sm1 = df["p_sm1"].values
    p_m3 = df["p_m3"].values
    p_h4 = df["p_h4"].values
    session = (~df["is_asia"]) & (~df["is_blackout"]) & (~df["is_ny_deadzone_18utc"])

    results = []

    for H in [16, 24, 32, 48]:
        long_exp = []
        short_exp = []

        for i in range(n - H):
            cur_atr = atrs[i]
            if cur_atr <= 0 or np.isnan(cur_atr):
                continue
            entry = closes[i]

            # Long sweep
            if l_sw[i] and session[i]:
                max_h = np.max(highs[i+1 : i+1+H])
                min_l = np.min(lows[i+1 : i+1+H])
                mfe_atr = (max_h - entry) / cur_atr
                mae_atr = (entry - min_l) / cur_atr
                long_exp.append({
                    "idx": i,
                    "mfe_atr": mfe_atr,
                    "mae_atr": mae_atr,
                    "reaches_2atr": mfe_atr >= 2.0,
                    "reaches_25atr": mfe_atr >= 2.5,
                    "reaches_3atr": mfe_atr >= 3.0,
                    "reaches_4atr": mfe_atr >= 4.0,
                    "survives_15sl_to_3atr": (mfe_atr >= 3.0) and (mae_atr <= 1.5),
                    "survives_20sl_to_3atr": (mfe_atr >= 3.0) and (mae_atr <= 2.0),
                    "p_sm1": p_sm1[i],
                    "p_m3": p_m3[i],
                    "p_h4": p_h4[i],
                    "split_set": df["split_set"].iloc[i]
                })

            # Short sweep
            if s_sw[i] and session[i]:
                min_l = np.min(lows[i+1 : i+1+H])
                max_h = np.max(highs[i+1 : i+1+H])
                mfe_atr = (entry - min_l) / cur_atr
                mae_atr = (max_h - entry) / cur_atr
                short_exp.append({
                    "idx": i,
                    "mfe_atr": mfe_atr,
                    "mae_atr": mae_atr,
                    "reaches_2atr": mfe_atr >= 2.0,
                    "reaches_25atr": mfe_atr >= 2.5,
                    "reaches_3atr": mfe_atr >= 3.0,
                    "reaches_4atr": mfe_atr >= 4.0,
                    "survives_15sl_to_3atr": (mfe_atr >= 3.0) and (mae_atr <= 1.5),
                    "survives_20sl_to_3atr": (mfe_atr >= 3.0) and (mae_atr <= 2.0),
                    "p_sm1": p_sm1[i],
                    "p_m3": p_m3[i],
                    "p_h4": p_h4[i],
                    "split_set": df["split_set"].iloc[i]
                })

        ldf = pd.DataFrame(long_exp)
        sdf = pd.DataFrame(short_exp)
        results.append((H, ldf, sdf))

    return results

def main():
    data_path = PROJECT_ROOT / "data" / "processed" / "usdcad_model_ready_features.parquet"
    df = pd.read_parquet(data_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    print("=" * 115)
    print("USD/CAD: 3.0 ATR SWING MOVES AUDIT ACROSS ALL HISTORICAL DATA (101,463 BARS)")
    print(f"Date Range: {df['time'].iloc[0]} to {df['time'].iloc[-1]} (4.08 Full Years)")
    mean_atr = df["atr_15"].mean() * PIP_MULT
    median_atr = df["atr_15"].median() * PIP_MULT
    print(f"Mean M15 ATR: {mean_atr:.1f} pips | Median ATR: {median_atr:.1f} pips | 3.0x ATR = ~{mean_atr * 3.0:.1f} pips")
    print("=" * 115)

    # ---------------------------------------------------------
    # PART 1: ZIGZAG STRUCTURAL SWINGS >= 3.0 ATR
    # ---------------------------------------------------------
    swings_df = analyze_zigzag_swings(df, reversal_mult=2.0)
    swings_3atr = swings_df[swings_df["atr_mult"] >= 3.0].copy()

    print("\n" + "=" * 115)
    print("PART 1: STRUCTURAL PIVOT SWINGS >= 3.0 ATR (Continuous Market Waves)")
    print("=" * 115)
    print(f"Total Structural Swings Identified (All sizes): {len(swings_df):,d}")
    print(f"Total Swings >= 3.0 ATR: {len(swings_3atr):,d} ({len(swings_3atr)/len(swings_df)*100:.1f}% of all swings)")
    print(f"• Bull Swings (Upward >= 3 ATR): {len(swings_3atr[swings_3atr['type'] == 'BULL']):,d} ({len(swings_3atr[swings_3atr['type'] == 'BULL'])/len(swings_3atr)*100:.1f}%)")
    print(f"• Bear Swings (Downward >= 3 ATR): {len(swings_3atr[swings_3atr['type'] == 'BEAR']):,d} ({len(swings_3atr[swings_3atr['type'] == 'BEAR'])/len(swings_3atr)*100:.1f}%)")

    # Partition by Data Split
    is_sw = swings_3atr[swings_3atr["split_set"] == "TRAIN_70"]
    oos_sw = swings_3atr[swings_3atr["split_set"] == "TEST_30"]

    print("\nDistribution by Partition:")
    print(f"• In-Sample Set (2.85 Years):     {len(is_sw):,d} Swings >= 3.0 ATR ({len(is_sw)/2.85:.1f} swings/year, ~{len(is_sw)/(2.85*52):.1f} per week)")
    print(f"• Out-of-Sample Set (1.22 Years): {len(oos_sw):,d} Swings >= 3.0 ATR ({len(oos_sw)/1.22:.1f} swings/year, ~{len(oos_sw)/(1.22*52):.1f} per week)")
    print(f"• All Data (4.08 Years):          {len(swings_3atr):,d} Swings >= 3.0 ATR ({len(swings_3atr)/4.08:.1f} swings/year, ~{len(swings_3atr)/(4.08*52):.1f} per week)")

    # Amplitude distribution
    bins = [3.0, 4.0, 5.0, 6.0, 8.0, 100.0]
    labels = ["3.0 - 4.0 ATR", "4.0 - 5.0 ATR", "5.0 - 6.0 ATR", "6.0 - 8.0 ATR", ">= 8.0 ATR"]
    swings_3atr["atr_bin"] = pd.cut(swings_3atr["atr_mult"], bins=bins, labels=labels, right=False)

    amp_table = swings_3atr.groupby("atr_bin", observed=False).agg(
        count=("atr_mult", "count"),
        mean_pips=("amp_pips", "mean"),
        mean_atr_mult=("atr_mult", "mean"),
        mean_bars=("bars", "mean")
    ).reset_index()
    amp_table["pct_of_3atr"] = (amp_table["count"] / len(swings_3atr) * 100).round(1)
    amp_table["mean_hours"] = (amp_table["mean_bars"] * 15 / 60).round(1)
    amp_table["mean_pips"] = amp_table["mean_pips"].round(1)
    amp_table["mean_atr_mult"] = amp_table["mean_atr_mult"].round(2)

    print("\nAmplitude Distribution of Swings >= 3.0 ATR:")
    print(amp_table[["atr_bin", "count", "pct_of_3atr", "mean_atr_mult", "mean_pips", "mean_bars", "mean_hours"]].to_string(index=False))

    # ---------------------------------------------------------
    # PART 2: FORWARD EXCURSION SWINGS FROM ANY BAR
    # ---------------------------------------------------------
    print("\n" + "=" * 115)
    print("PART 2: FORWARD EXCURSION SWINGS >= 3.0 ATR (Scanning from Every 15m Bar)")
    print("=" * 115)

    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr_15"].values
    n = len(df)

    fwd_records = []
    for H in [16, 24, 32, 48, 64]:
        bull_cnt = 0
        bear_cnt = 0
        either_cnt = 0
        valid_bars = 0

        for i in range(n - H):
            atr = atrs[i]
            if np.isnan(atr) or atr <= 0: continue
            entry = closes[i]
            valid_bars += 1

            max_h = np.max(highs[i+1 : i+1+H])
            min_l = np.min(lows[i+1 : i+1+H])

            is_bu = (max_h - entry) >= 3.0 * atr
            is_br = (entry - min_l) >= 3.0 * atr

            if is_bu: bull_cnt += 1
            if is_br: bear_cnt += 1
            if is_bu or is_br: either_cnt += 1

        fwd_records.append({
            "Horizon (Bars / Hours)": f"{H} bars ({H*15/60:.1f}h)",
            "Bull Moves >= 3 ATR": f"{bull_cnt:,d} ({bull_cnt/valid_bars*100:.1f}%)",
            "Bear Moves >= 3 ATR": f"{bear_cnt:,d} ({bear_cnt/valid_bars*100:.1f}%)",
            "Any Direction >= 3 ATR": f"{either_cnt:,d} ({either_cnt/valid_bars*100:.1f}%)",
            "Avg per Week": f"{either_cnt / (4.08 * 52):.1f}"
        })

    fwd_df = pd.DataFrame(fwd_records)
    print(fwd_df.to_string(index=False))

    # ---------------------------------------------------------
    # PART 3: LIQUIDITY SWEEP EXPANSIONS (SM SYSTEM ANALYSIS)
    # ---------------------------------------------------------
    print("\n" + "=" * 115)
    print("PART 3: SM LIQUIDITY SWEEP EXCURSIONS: HOW MANY REACH >= 3.0 ATR?")
    print("=" * 115)

    sweep_results = analyze_sweep_3atr_expansions(df)

    sw_records = []
    for H, ldf, sdf in sweep_results:
        tot_sw = len(ldf) + len(sdf)
        ge_2atr = ldf["reaches_2atr"].sum() + sdf["reaches_2atr"].sum()
        ge_25atr = ldf["reaches_25atr"].sum() + sdf["reaches_25atr"].sum()
        ge_3atr = ldf["reaches_3atr"].sum() + sdf["reaches_3atr"].sum()
        ge_4atr = ldf["reaches_4atr"].sum() + sdf["reaches_4atr"].sum()

        # With 2.0 ATR stop surviving
        surv_3atr = ldf["survives_20sl_to_3atr"].sum() + sdf["survives_20sl_to_3atr"].sum()

        # Filtered by SM1 ML model hurdle >= 0.38
        comb = pd.concat([ldf, sdf], ignore_index=True)
        sm1_sub = comb[comb["p_sm1"] >= 0.38]
        sm1_tot = len(sm1_sub)
        sm1_3atr = sm1_sub["reaches_3atr"].sum()
        sm1_surv = sm1_sub["survives_20sl_to_3atr"].sum()

        # Filtered by SM1 >= 0.38 + H4 TrendNet
        h4_sub = comb[(comb["p_sm1"] >= 0.38) & (comb["p_h4"] >= 0.50)]
        h4_tot = len(h4_sub)
        h4_3atr = h4_sub["reaches_3atr"].sum()
        h4_surv = h4_sub["survives_20sl_to_3atr"].sum()

        sw_records.append({
            "Horizon": f"{H} bars ({H*15/60:.1f}h)",
            "Total Sweeps": tot_sw,
            "Reaches >= 2.0 ATR": f"{ge_2atr} ({ge_2atr/tot_sw*100:.1f}%)",
            "Reaches >= 2.5 ATR": f"{ge_25atr} ({ge_25atr/tot_sw*100:.1f}%)",
            "Reaches >= 3.0 ATR (Raw)": f"{ge_3atr} ({ge_3atr/tot_sw*100:.1f}%)",
            "3 ATR + Survives 2.0 ATR SL": f"{surv_3atr} ({surv_3atr/tot_sw*100:.1f}%)",
            "SM1 ML >= 0.38 (3 ATR Win Rate)": f"{sm1_surv}/{sm1_tot} ({sm1_surv/sm1_tot*100:.1f}%)",
            "SM1 + H4 Tide (3 ATR Win Rate)": f"{h4_surv}/{h4_tot} ({h4_surv/h4_tot*100:.1f}%)",
        })

    sw_df = pd.DataFrame(sw_records)
    print(sw_df.to_string(index=False))

    # Export CSV summary
    swings_3atr.to_csv(PROJECT_ROOT / "research" / "usdcad_all_swings_ge_3atr.csv", index=False)
    print(f"\nSaved all {len(swings_3atr)} swings >= 3.0 ATR to: research/usdcad_all_swings_ge_3atr.csv")

if __name__ == "__main__":
    main()
