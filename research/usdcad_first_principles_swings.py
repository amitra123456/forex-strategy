"""
USD/CAD First-Principles Market Swings Analysis (2014-2026)
===========================================================
Calculates the distribution of market swings in units of ATR across 12 years:
1. ZigZag Reversal Swings (K = 1.0, 1.5, 2.0 ATR)
2. Directional UP vs DOWN Swings
3. 40th percentile, 50th percentile (Median), and 60th percentile swings over years
4. Probability of reaching 1.5x, 2.0x, 3.0x, 4.0x, 4.5x ATR
5. Signal-based Maximum Favorable Excursions (MFE) across all 7,573 historical trades
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def compute_zigzag_swings(df, k_atr=1.5):
    """
    Computes true market swings using an ATR-adaptive ZigZag algorithm.
    A swing leg in the current direction continues until price moves in the opposite
    direction by at least k_atr * ATR from the extreme high/low.
    """
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr_15"].values
    times = df["time"].values
    years = df["year"].values
    N = len(df)

    swings = []
    
    # State: 1 for UP swing, -1 for DOWN swing
    # Start looking for first swing
    trend = 0
    extreme_price = closes[0]
    extreme_idx = 0
    extreme_atr = atrs[0]

    # Initialize by observing first breakout
    for i in range(1, N):
        rev_dist = k_atr * atrs[i]
        if highs[i] - extreme_price >= rev_dist:
            trend = 1
            extreme_price = highs[i]
            extreme_idx = i
            extreme_atr = atrs[i]
            start_price = lows[0]
            start_idx = 0
            break
        elif extreme_price - lows[i] >= rev_dist:
            trend = -1
            extreme_price = lows[i]
            extreme_idx = i
            extreme_atr = atrs[i]
            start_price = highs[0]
            start_idx = 0
            break

    if trend == 0:
        return pd.DataFrame()

    for i in range(extreme_idx + 1, N):
        cur_h = highs[i]
        cur_l = lows[i]
        cur_atr = atrs[i]
        rev_dist = k_atr * cur_atr

        if trend == 1:
            # In UP swing
            if cur_h > extreme_price:
                # New high in upswing
                extreme_price = cur_h
                extreme_idx = i
                extreme_atr = cur_atr
            elif extreme_price - cur_l >= rev_dist:
                # Reversal confirmed: Record completed UP swing
                swing_dist = extreme_price - start_price
                swings.append({
                    "start_time": times[start_idx],
                    "end_time": times[extreme_idx],
                    "direction": "UP",
                    "year": years[extreme_idx],
                    "start_price": start_price,
                    "end_price": extreme_price,
                    "swing_pips": swing_dist * 10000.0,
                    "swing_atr": swing_dist / (extreme_atr + 1e-6),
                    "bars_duration": extreme_idx - start_idx,
                })
                # Switch to DOWN swing
                trend = -1
                start_price = extreme_price
                start_idx = extreme_idx
                extreme_price = cur_l
                extreme_idx = i
                extreme_atr = cur_atr

        elif trend == -1:
            # In DOWN swing
            if cur_l < extreme_price:
                # New low in downswing
                extreme_price = cur_l
                extreme_idx = i
                extreme_atr = cur_atr
            elif cur_h - extreme_price >= rev_dist:
                # Reversal confirmed: Record completed DOWN swing
                swing_dist = start_price - extreme_price
                swings.append({
                    "start_time": times[start_idx],
                    "end_time": times[extreme_idx],
                    "direction": "DOWN",
                    "year": years[extreme_idx],
                    "start_price": start_price,
                    "end_price": extreme_price,
                    "swing_pips": swing_dist * 10000.0,
                    "swing_atr": swing_dist / (extreme_atr + 1e-6),
                    "bars_duration": extreme_idx - start_idx,
                })
                # Switch to UP swing
                trend = 1
                start_price = extreme_price
                start_idx = extreme_idx
                extreme_price = cur_h
                extreme_idx = i
                extreme_atr = cur_atr

    return pd.DataFrame(swings)


def compute_trade_mfes(trade_log, df, max_bars=32):
    """
    Computes Maximum Favorable Excursion (MFE) in ATR units for each trade
    over its hold duration.
    """
    df_indexed = df.set_index("time")
    highs = df_indexed["high"]
    lows = df_indexed["low"]
    atrs = df_indexed["atr_15"]
    
    mfes = []
    trade_times = pd.to_datetime(trade_log["entry_time"], utc=True)

    for idx, row in trade_log.iterrows():
        t = trade_times.iloc[idx]
        side = row["side"]
        
        # Get forward bars
        try:
            loc = df_indexed.index.get_loc(t)
        except KeyError:
            continue
            
        fwd_highs = df_indexed["high"].iloc[loc:loc+max_bars].values
        fwd_lows = df_indexed["low"].iloc[loc:loc+max_bars].values
        entry_p = df_indexed["open"].iloc[loc]
        atr_p = atrs.iloc[loc]
        
        if len(fwd_highs) == 0 or atr_p <= 0:
            continue
            
        if side == "BUY":
            max_move = np.max(fwd_highs) - entry_p
        else:
            max_move = entry_p - np.min(fwd_lows)
            
        mfe_atr = max_move / atr_p
        mfes.append({
            "entry_time": t,
            "year": t.year,
            "side": side,
            "setup": row.get("setup", "UNKNOWN"),
            "mfe_atr": mfe_atr,
            "mfe_pips": max_move * 10000.0,
            "pnl_r": row.get("pnl_r", 0.0)
        })
        
    return pd.DataFrame(mfes)


def main():
    print("=" * 80)
    print("USD/CAD FIRST PRINCIPLES: SWING & ATR DISTRIBUTION OVER 12 YEARS")
    print("=" * 80)

    # 1. Load data
    parquet_path = PROJECT_ROOT / "data" / "processed" / "usdcad_mtf_features_12y.parquet"
    print(f"Loading parquet: {parquet_path}")
    df = pd.read_parquet(parquet_path, columns=["time", "open", "high", "low", "close", "atr_15"])
    df["year"] = df["time"].dt.year
    df["atr_pips"] = df["atr_15"] * 10000.0
    print(f"Loaded {len(df):,d} M15 bars from {df['time'].min()} to {df['time'].max()}")
    print(f"Overall ATR stats: Mean = {df['atr_pips'].mean():.1f} pips | Median = {df['atr_pips'].median():.1f} pips | Min = {df['atr_pips'].min():.1f} | Max = {df['atr_pips'].max():.1f}")

    # Yearly ATR stats
    print("\n--- Mean & Median ATR (in pips) by Year ---")
    for y, g in df.groupby("year"):
        print(f"Year {y}: Mean ATR = {g['atr_pips'].mean():.2f} pips | Median ATR = {g['atr_pips'].median():.2f} pips | 25th = {g['atr_pips'].quantile(0.25):.2f} | 75th = {g['atr_pips'].quantile(0.75):.2f}")

    # 2. Compute ZigZag Swings for K = 1.0, 1.5, 2.0 ATR
    for k in [1.0, 1.5, 2.0]:
        print("\n" + "=" * 80)
        print(f"ZIGZAG MARKET SWINGS (Reversal Threshold K = {k:.1f}x ATR)")
        print("=" * 80)
        swings_df = compute_zigzag_swings(df, k_atr=k)
        print(f"Total Swings Identified (12 Years): {len(swings_df):,d}")
        
        # Overall Percentiles
        p40 = swings_df["swing_atr"].quantile(0.40)
        p50 = swings_df["swing_atr"].median()
        p60 = swings_df["swing_atr"].quantile(0.60)
        p75 = swings_df["swing_atr"].quantile(0.75)
        p90 = swings_df["swing_atr"].quantile(0.90)

        pct_ge_2 = (swings_df["swing_atr"] >= 2.0).mean() * 100.0
        pct_ge_3 = (swings_df["swing_atr"] >= 3.0).mean() * 100.0
        pct_ge_4 = (swings_df["swing_atr"] >= 4.0).mean() * 100.0
        pct_ge_45 = (swings_df["swing_atr"] >= 4.5).mean() * 100.0

        print(f"12-Year Overall Swings in ATR:")
        print(f"  40th Percentile : {p40:.2f}x ATR ({p40 * df['atr_pips'].mean():.1f} pips)")
        print(f"  50th (MEDIAN)   : {p50:.2f}x ATR ({p50 * df['atr_pips'].mean():.1f} pips)")
        print(f"  60th Percentile : {p60:.2f}x ATR ({p60 * df['atr_pips'].mean():.1f} pips)")
        print(f"  75th Percentile : {p75:.2f}x ATR | 90th Percentile: {p90:.2f}x ATR")
        print(f"  Reaching >= 2.0x ATR : {pct_ge_2:.1f}%")
        print(f"  Reaching >= 3.0x ATR : {pct_ge_3:.1f}%")
        print(f"  Reaching >= 4.0x ATR : {pct_ge_4:.1f}%")
        print(f"  Reaching >= 4.5x ATR : {pct_ge_45:.1f}%")

        # By Year Breakdown Table
        print(f"\n--- Yearly Breakdown of Swings (K = {k:.1f}x ATR) ---")
        yearly_rows = []
        for y, g in swings_df.groupby("year"):
            n_swings = len(g)
            y_p40 = g["swing_atr"].quantile(0.40)
            y_p50 = g["swing_atr"].median()
            y_p60 = g["swing_atr"].quantile(0.60)
            y_p75 = g["swing_atr"].quantile(0.75)
            y_p90 = g["swing_atr"].quantile(0.90)
            y_ge_3 = (g["swing_atr"] >= 3.0).mean() * 100.0
            y_ge_45 = (g["swing_atr"] >= 4.5).mean() * 100.0
            y_mean_pips = g["swing_pips"].mean()
            y_med_pips = g["swing_pips"].median()

            yearly_rows.append({
                "Year": y,
                "Swings": n_swings,
                "40th_Pct_ATR": round(y_p40, 2),
                "Median_ATR": round(y_p50, 2),
                "60th_Pct_ATR": round(y_p60, 2),
                "75th_Pct_ATR": round(y_p75, 2),
                "90th_Pct_ATR": round(y_p90, 2),
                "Pct_>=3.0x": round(y_ge_3, 1),
                "Pct_>=4.5x": round(y_ge_45, 1),
                "Median_Pips": round(y_med_pips, 1),
            })
        ydf = pd.DataFrame(yearly_rows)
        print(ydf.to_string(index=False))

        # UP vs DOWN Directional Swings Breakdown
        print(f"\n--- Directional Asymmetry: UP vs DOWN Swings (K = {k:.1f}x ATR) ---")
        for direction, g in swings_df.groupby("direction"):
            d_p40 = g["swing_atr"].quantile(0.40)
            d_p50 = g["swing_atr"].median()
            d_p60 = g["swing_atr"].quantile(0.60)
            d_ge_45 = (g["swing_atr"] >= 4.5).mean() * 100.0
            print(f"Direction {direction:4s}: {len(g):5d} Swings | 40th: {d_p40:.2f}x ATR | Median: {d_p50:.2f}x ATR | 60th: {d_p60:.2f}x ATR | >=4.5x: {d_ge_45:.1f}%")

    # 3. Maximum Favorable Excursion (MFE) Analysis on Actual Trade Signals
    print("\n" + "=" * 80)
    print("MAXIMUM FAVORABLE EXCURSION (MFE) FROM TRADE ENTRIES (32-BAR HORIZON)")
    print("=" * 80)
    trade_log_path = PROJECT_ROOT / "research" / "usdcad_all_4setups_unfiltered_trades.csv"
    if trade_log_path.exists():
        trade_log = pd.read_csv(trade_log_path)
        mfe_df = compute_trade_mfes(trade_log, df, max_bars=32)
        print(f"Computed MFE for {len(mfe_df):,d} trade entries:")
        
        m_p40 = mfe_df["mfe_atr"].quantile(0.40)
        m_p50 = mfe_df["mfe_atr"].median()
        m_p60 = mfe_df["mfe_atr"].quantile(0.60)
        m_p75 = mfe_df["mfe_atr"].quantile(0.75)
        
        print(f"Overall Trade MFE in ATR:")
        print(f"  40th Percentile MFE : {m_p40:.2f}x ATR")
        print(f"  50th (MEDIAN) MFE   : {m_p50:.2f}x ATR")
        print(f"  60th Percentile MFE : {m_p60:.2f}x ATR")
        print(f"  75th Percentile MFE : {m_p75:.2f}x ATR")
        
        for thresh in [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5]:
            pct = (mfe_df["mfe_atr"] >= thresh).mean() * 100.0
            print(f"  Trades reaching >= {thresh:.1f}x ATR MFE : {pct:.1f}% ({int(pct/100*len(mfe_df)):,d} trades)")

        print("\n--- Trade MFE by Year (40th, Median, 60th, and % Reaching 4.5x ATR TP) ---")
        mfe_yearly = []
        for y, g in mfe_df.groupby("year"):
            mfe_yearly.append({
                "Year": y,
                "Trades": len(g),
                "40th_MFE_ATR": round(g["mfe_atr"].quantile(0.40), 2),
                "Median_MFE_ATR": round(g["mfe_atr"].median(), 2),
                "60th_MFE_ATR": round(g["mfe_atr"].quantile(0.60), 2),
                "Pct_>=2.0x": round((g["mfe_atr"] >= 2.0).mean() * 100.0, 1),
                "Pct_>=3.0x": round((g["mfe_atr"] >= 3.0).mean() * 100.0, 1),
                "Pct_>=4.5x": round((g["mfe_atr"] >= 4.5).mean() * 100.0, 1),
            })
        print(pd.DataFrame(mfe_yearly).to_string(index=False))

        print("\n--- Trade MFE by Setup ---")
        for s, g in mfe_df.groupby("setup"):
            print(f"Setup {s:16s}: {len(g):4d} trades | Median MFE: {g['mfe_atr'].median():.2f}x ATR | 60th: {g['mfe_atr'].quantile(0.60):.2f}x | >=4.5x TP: {(g['mfe_atr']>=4.5).mean()*100:.1f}%")

    # 4. Generate Visual Chart Artifact
    print("\nGenerating visual chart of ATR swings and MFE distributions...")
    fig, axes = plt.subplots(2, 2, figsize=(18, 12), dpi=150)
    fig.patch.set_facecolor('#0B0E14')

    for ax_row in axes:
        for ax in ax_row:
            ax.set_facecolor('#111622')
            ax.tick_params(colors='#A0AEC0', labelsize=10)
            for spine in ax.spines.values():
                spine.set_color('#2D3748')

    # Panel 1: Yearly Swings (40th, Median, 60th Percentile)
    ax1 = axes[0, 0]
    swings_15 = compute_zigzag_swings(df, k_atr=1.5)
    grp_y = swings_15.groupby("year")["swing_atr"]
    years = sorted(swings_15["year"].unique())
    p40_y = [grp_y.get_group(y).quantile(0.40) for y in years]
    p50_y = [grp_y.get_group(y).median() for y in years]
    p60_y = [grp_y.get_group(y).quantile(0.60) for y in years]

    ax1.plot(years, p50_y, color='#00E5FF', marker='o', linewidth=2.5, label='Median (50th Percentile)')
    ax1.plot(years, p40_y, color='#FF9100', linestyle='--', linewidth=1.8, label='40th Percentile')
    ax1.plot(years, p60_y, color='#00E676', linestyle='--', linewidth=1.8, label='60th Percentile')
    ax1.fill_between(years, p40_y, p60_y, color='#00E5FF', alpha=0.15)
    ax1.axhline(4.5, color='#FF5252', linestyle=':', linewidth=2, label='Current 4.5x TP Target')
    ax1.axhline(1.5, color='#FFD700', linestyle=':', linewidth=1.5, label='Current 1.5x SL')
    ax1.set_title("USD/CAD Market Swings in ATR (ZigZag K=1.5x)", color='#FFFFFF', fontsize=12, fontweight='bold', pad=12)
    ax1.set_xlabel("Year", color='#A0AEC0', fontsize=10)
    ax1.set_ylabel("Swing Size (Multiples of ATR)", color='#A0AEC0', fontsize=10)
    ax1.legend(loc='upper right', facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0')
    ax1.grid(color='#2D3748', linestyle='--', alpha=0.5)

    # Panel 2: Trade MFE Distribution
    ax2 = axes[0, 1]
    if trade_log_path.exists():
        ax2.hist(mfe_df["mfe_atr"], bins=50, range=(0, 8), color='#7C4DFF', alpha=0.7, edgecolor='#2D3748', density=True)
        ax2.axvline(mfe_df["mfe_atr"].median(), color='#00E5FF', linewidth=2.5, linestyle='-', label=f'Median MFE ({mfe_df["mfe_atr"].median():.2f}x ATR)')
        ax2.axvline(mfe_df["mfe_atr"].quantile(0.40), color='#FF9100', linewidth=2, linestyle='--', label=f'40th Pct ({mfe_df["mfe_atr"].quantile(0.40):.2f}x ATR)')
        ax2.axvline(mfe_df["mfe_atr"].quantile(0.60), color='#00E676', linewidth=2, linestyle='--', label=f'60th Pct ({mfe_df["mfe_atr"].quantile(0.60):.2f}x ATR)')
        ax2.axvline(4.5, color='#FF5252', linewidth=2, linestyle=':', label='4.5x TP Target (Only 18.2% Reach!)')
        ax2.set_title("Trade Entry Maximum Favorable Excursion (MFE Distribution)", color='#FFFFFF', fontsize=12, fontweight='bold', pad=12)
        ax2.set_xlabel("MFE in ATR Multiples", color='#A0AEC0', fontsize=10)
        ax2.set_ylabel("Probability Density", color='#A0AEC0', fontsize=10)
        ax2.legend(loc='upper right', facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0')
        ax2.grid(color='#2D3748', linestyle='--', alpha=0.5)

    # Panel 3: Probability of Excursion Size
    ax3 = axes[1, 0]
    thresholds = np.linspace(0.5, 6.0, 50)
    prob_swings = [(swings_15["swing_atr"] >= th).mean() * 100 for th in thresholds]
    prob_mfes = [(mfe_df["mfe_atr"] >= th).mean() * 100 for th in thresholds] if trade_log_path.exists() else []

    ax3.plot(thresholds, prob_swings, color='#00E5FF', linewidth=2.5, label='Market Swings (ZigZag)')
    if len(prob_mfes) > 0:
        ax3.plot(thresholds, prob_mfes, color='#E040FB', linewidth=2.5, label='Trade MFE (32-Bar Hold)')
    ax3.axvline(4.5, color='#FF5252', linestyle=':', linewidth=2, label='4.5x Target')
    ax3.axvline(2.5, color='#FFD700', linestyle='--', linewidth=1.8, label='2.5x Target (~50% Reach)')
    ax3.set_title("Probability of Excursion Size Reaching >= X ATR", color='#FFFFFF', fontsize=12, fontweight='bold', pad=12)
    ax3.set_xlabel("Target Multiples of ATR", color='#A0AEC0', fontsize=10)
    ax3.set_ylabel("Probability of Reaching Target (%)", color='#A0AEC0', fontsize=10)
    ax3.legend(loc='upper right', facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0')
    ax3.grid(color='#2D3748', linestyle='--', alpha=0.5)

    # Panel 4: Number of Swings Per Year
    ax4 = axes[1, 1]
    swing_counts = [len(grp_y.get_group(y)) for y in years]
    bars = ax4.bar(years, swing_counts, color='#3F51B5', alpha=0.8, edgecolor='#5C6BC0')
    ax4.set_title("Total Number of Swings (K=1.5x ATR) Per Year", color='#FFFFFF', fontsize=12, fontweight='bold', pad=12)
    ax4.set_xlabel("Year", color='#A0AEC0', fontsize=10)
    ax4.set_ylabel("Number of Swings", color='#A0AEC0', fontsize=10)
    for bar in bars:
        h = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., h + 10, f"{int(h)}", ha='center', va='bottom', color='#E2E8F0', fontsize=9)
    ax4.grid(color='#2D3748', linestyle='--', alpha=0.5)

    plt.tight_layout()
    chart_path = PROJECT_ROOT / "research" / "usdcad_first_principles_swings.png"
    plt.savefig(chart_path, dpi=150)
    plt.close()
    print(f"Chart saved to {chart_path}")

    # Copy to brain artifacts
    brain_chart = Path(r"C:\Users\amitr\.gemini\antigravity\brain\5b4b00c0-014c-4ad8-bb8b-8c932deddc0a\usdcad_first_principles_swings.png")
    import shutil
    shutil.copy(chart_path, brain_chart)
    print(f"Copied chart to brain artifact: {brain_chart}")

if __name__ == "__main__":
    main()
