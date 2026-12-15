"""
GBP/USD 4-ATR Natural Swing Distribution Audit (2014-2026, 12+ Years)
=====================================================================
Extracts every natural price swing in GBP/USD using standard ATR ZigZag
logic without any arbitrary bar-count restrictions.

Audits:
1. Swings with Retrace Thresholds: 1.0x ATR, 1.5x ATR, and 2.0x ATR.
2. Focus on Major Expansion Swings (>= 4.0x ATR).
3. Distribution of Swing Magnitudes (in units of ATR and pips).
4. Distribution of Swing Durations (in M15 bars, hours, and days).
5. Year-by-year stability and daily arrival rates.
6. Saves clean 4-panel diagnostic visualization and summary tables.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PIP_MULT = 10000.0  # 1 pip = 0.0001 on GBPUSD

def run_audit():
    print("=" * 115)
    print("GBP/USD NATURAL SWING DISTRIBUTION AUDIT: >= 4.0x ATR SWINGS (12+ YEARS, 2014-2026)")
    print("=" * 115)

    data_path = PROJECT_ROOT / "data" / "processed" / "gbpusd_mtf_features_12y.parquet"
    if not data_path.exists():
        data_path = PROJECT_ROOT / "data" / "historical_12y" / "GBPUSD_M15_12Y_2014_2026.parquet"

    print(f"Loading historical dataset: {data_path}...")
    df = pd.read_parquet(data_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    N = len(df)
    print(f"Total M15 Bars Loaded: {N:,d} ({df['time'].iloc[0]} to {df['time'].iloc[-1]})")

    c = df["close"].values
    h = df["high"].values
    l = df["low"].values
    times = df["time"].values

    if "atr_15" in df.columns:
        atr = df["atr_15"].values
    else:
        tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
        tr[0] = h[0] - l[0]
        atr = pd.Series(tr).rolling(14).mean().bfill().values

    # Clean ATR floor (minimum 4 pips on GBPUSD)
    min_atr = 0.0004
    atr = np.maximum(atr, min_atr)

    def extract_swings(retrace_mult):
        swings = []
        direction = 1 # 1: Bullish swing, -1: Bearish swing
        start_idx = 0
        start_p = l[0]
        ext_idx = 0
        ext_p = h[0]

        for i in range(1, N):
            cur_atr = atr[i]
            retrace_dist = retrace_mult * cur_atr

            if direction == 1:
                if h[i] > ext_p:
                    ext_p = h[i]
                    ext_idx = i
                elif (ext_p - l[i]) >= retrace_dist:
                    # Bullish swing completed
                    mag = ext_p - start_p
                    start_atr = atr[start_idx]
                    mag_atr = mag / start_atr
                    duration_bars = ext_idx - start_idx
                    if duration_bars > 0:
                        swings.append({
                            "dir": "BULL",
                            "start_idx": start_idx,
                            "start_time": times[start_idx],
                            "end_idx": ext_idx,
                            "end_time": times[ext_idx],
                            "year": pd.to_datetime(times[start_idx]).year,
                            "start_p": start_p,
                            "end_p": ext_p,
                            "mag_pips": mag * PIP_MULT,
                            "mag_atr": mag_atr,
                            "start_atr_pips": start_atr * PIP_MULT,
                            "bars": duration_bars,
                            "hours": duration_bars * 15 / 60.0,
                            "days": duration_bars * 15 / (60.0 * 24.0)
                        })
                    direction = -1
                    start_idx = ext_idx
                    start_p = ext_p
                    ext_idx = i
                    ext_p = l[i]
            else:
                if l[i] < ext_p:
                    ext_p = l[i]
                    ext_idx = i
                elif (h[i] - ext_p) >= retrace_dist:
                    # Bearish swing completed
                    mag = start_p - ext_p
                    start_atr = atr[start_idx]
                    mag_atr = mag / start_atr
                    duration_bars = ext_idx - start_idx
                    if duration_bars > 0:
                        swings.append({
                            "dir": "BEAR",
                            "start_idx": start_idx,
                            "start_time": times[start_idx],
                            "end_idx": ext_idx,
                            "end_time": times[ext_idx],
                            "year": pd.to_datetime(times[start_idx]).year,
                            "start_p": start_p,
                            "end_p": ext_p,
                            "mag_pips": mag * PIP_MULT,
                            "mag_atr": mag_atr,
                            "start_atr_pips": start_atr * PIP_MULT,
                            "bars": duration_bars,
                            "hours": duration_bars * 15 / 60.0,
                            "days": duration_bars * 15 / (60.0 * 24.0)
                        })
                    direction = 1
                    start_idx = ext_idx
                    start_p = ext_p
                    ext_idx = i
                    ext_p = h[i]

        return pd.DataFrame(swings)

    retrace_levels = [1.0, 1.5, 2.0]
    all_results = {}

    for r in retrace_levels:
        print(f"\n{'='*70}")
        print(f"ANALYSIS: Reversal Retrace Threshold = {r:.1f}x ATR")
        print(f"{'='*70}")
        sdf = extract_swings(r)
        s4 = sdf[sdf["mag_atr"] >= 4.0].copy()
        all_results[r] = (sdf, s4)

        n_tot = len(sdf)
        n_s4 = len(s4)
        print(f"Total Swings Detected: {n_tot:,d}")
        print(f"Swings >= 4.0x ATR: {n_s4:,d} ({n_s4 / n_tot * 100:.2f}% of all swings)")
        print(f"  * Bullish Swings >= 4x ATR: {(s4['dir'] == 'BULL').sum():,d} ({(s4['dir'] == 'BULL').sum() / n_s4 * 100:.1f}%)")
        print(f"  * Bearish Swings >= 4x ATR: {(s4['dir'] == 'BEAR').sum():,d} ({(s4['dir'] == 'BEAR').sum() / n_s4 * 100:.1f}%)")
        print(f"  * Annual Arrival Rate: {n_s4 / 12.7:.1f} swings / year")
        print(f"  * Daily Arrival Rate: {n_s4 / (12.7 * 250):.2f} swings / trading day")

        # Magnitude Distribution
        print(f"\n--- SWING MAGNITUDE DISTRIBUTION (>= 4x ATR) ---")
        p_mags = [4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 15.0, 20.0]
        for m_val in p_mags:
            cnt = (s4["mag_atr"] >= m_val).sum()
            print(f"  * Swings >= {m_val:4.1f}x ATR: {cnt:5,d} ({cnt / n_s4 * 100:5.1f}% of 4+ ATR swings) | {cnt / 12.7:5.1f} / year")

        print(f"\n--- SWING DURATION DISTRIBUTION (Number of M15 Bars) ---")
        p_bars = [4, 8, 12, 16, 24, 32, 48, 64, 80, 96, 128, 160, 192]
        for b_val in p_bars:
            cnt = (s4["bars"] <= b_val).sum()
            hrs = b_val * 15 / 60.0
            print(f"  * Unfolds within <= {b_val:3d} bars ({hrs:4.1f} hours): {cnt:5,d} ({cnt / n_s4 * 100:5.1f}%)")

        print(f"\n--- PERCENTILE METRICS FOR SWINGS >= 4x ATR ---")
        for p_tile in [10, 25, 50, 75, 90, 95, 99]:
            m_pct = np.percentile(s4["mag_atr"], p_tile)
            p_pct = np.percentile(s4["mag_pips"], p_tile)
            b_pct = np.percentile(s4["bars"], p_tile)
            h_pct = b_pct * 15 / 60.0
            print(f"  * {p_tile:2d}th Percentile: Mag = {m_pct:5.2f}x ATR ({p_pct:5.1f} pips) | Duration = {b_pct:4.0f} bars ({h_pct:5.1f} hours)")

        print(f"\n--- ANNUAL STABILITY (4+ ATR Swings Per Year) ---")
        yr_counts = s4["year"].value_counts().sort_index()
        for yr, count in yr_counts.items():
            print(f"  * {yr}: {count:3d} swings")

    # Plot Distribution Charts for Reversal = 1.5x ATR
    sdf_15, s4_15 = all_results[1.5]
    print("\nGenerating comprehensive GBP/USD swing distribution visualization...")
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), dpi=150)
    fig.patch.set_facecolor('#0B0E14')

    for ax_row in axes:
        for ax in ax_row:
            ax.set_facecolor('#111622')
            ax.tick_params(colors='#A0AEC0', labelsize=10)
            for spine in ax.spines.values():
                spine.set_color('#2D3748')

    # Panel 1: Histogram of Swing Magnitudes (>= 4x ATR)
    ax1 = axes[0, 0]
    mags_clipped = np.clip(s4_15["mag_atr"].values, 4.0, 25.0)
    ax1.hist(mags_clipped, bins=40, color='#00E5FF', edgecolor='#1A202C', alpha=0.85)
    ax1.set_title("Distribution of GBP/USD Swing Magnitudes (>= 4.0x ATR)", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax1.set_xlabel("Swing Magnitude (Multiples of ATR)", color='#A0AEC0', fontsize=10)
    ax1.set_ylabel("Count of Swings (12+ Years)", color='#A0AEC0', fontsize=10)
    ax1.axvline(s4_15["mag_atr"].median(), color='#FF5252', linestyle='--', linewidth=2, label=f"Median: {s4_15['mag_atr'].median():.2f}x ATR ({s4_15['mag_pips'].median():.1f}p)")
    ax1.axvline(s4_15["mag_atr"].mean(), color='#FFD700', linestyle=':', linewidth=2, label=f"Mean: {s4_15['mag_atr'].mean():.2f}x ATR ({s4_15['mag_pips'].mean():.1f}p)")
    ax1.grid(color='#2D3748', linestyle='--', alpha=0.5)
    ax1.legend(facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0', fontsize=9)

    # Panel 2: Histogram of Swing Durations (Number of M15 Bars)
    ax2 = axes[0, 1]
    bars_clipped = np.clip(s4_15["bars"].values, 1, 120)
    ax2.hist(bars_clipped, bins=40, color='#00E676', edgecolor='#1A202C', alpha=0.85)
    ax2.set_title("Distribution of GBP/USD Swing Duration (M15 Bars)", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax2.set_xlabel("Duration in M15 Bars (1 bar = 15m)", color='#A0AEC0', fontsize=10)
    ax2.set_ylabel("Count of Swings", color='#A0AEC0', fontsize=10)
    ax2.axvline(s4_15["bars"].median(), color='#FF5252', linestyle='--', linewidth=2, label=f"Median: {s4_15['bars'].median():.0f} bars ({s4_15['bars'].median()*15/60:.1f}h)")
    ax2.axvline(s4_15["bars"].mean(), color='#FFD700', linestyle=':', linewidth=2, label=f"Mean: {s4_15['bars'].mean():.0f} bars ({s4_15['bars'].mean()*15/60:.1f}h)")
    ax2.grid(color='#2D3748', linestyle='--', alpha=0.5)
    ax2.legend(facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0', fontsize=9)

    # Panel 3: Cumulative Percentage of Swings vs Duration (Bars)
    ax3 = axes[1, 0]
    sorted_bars = np.sort(s4_15["bars"].values)
    cdf = np.arange(1, len(sorted_bars) + 1) / len(sorted_bars) * 100.0
    ax3.plot(sorted_bars, cdf, color='#FFD700', linewidth=2.5)
    ax3.set_xlim(0, 120)
    ax3.set_title("Cumulative % of 4+ ATR Swings Resolved vs Bars Elapsed", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax3.set_xlabel("Elapsed M15 Bars", color='#A0AEC0', fontsize=10)
    ax3.set_ylabel("Cumulative Percentage (%)", color='#A0AEC0', fontsize=10)
    p50_b = np.percentile(s4_15["bars"], 50)
    p80_b = np.percentile(s4_15["bars"], 80)
    ax3.axhline(50, color='#00E5FF', linestyle='--', alpha=0.7, label=f"50% resolved by bar {p50_b:.0f} ({p50_b*15/60:.1f}h)")
    ax3.axhline(80, color='#FF5252', linestyle='--', alpha=0.7, label=f"80% resolved by bar {p80_b:.0f} ({p80_b*15/60:.1f}h)")
    ax3.grid(color='#2D3748', linestyle='--', alpha=0.5)
    ax3.legend(facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0', fontsize=9)

    # Panel 4: Annual Frequency of 4+ ATR Swings
    ax4 = axes[1, 1]
    yr_df = s4_15["year"].value_counts().sort_index()
    ax4.bar(yr_df.index, yr_df.values, color='#AB47BC', edgecolor='#1A202C', alpha=0.85)
    ax4.set_title("Annual Count of GBP/USD 4+ ATR Swings (2014-2026)", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax4.set_xlabel("Year", color='#A0AEC0', fontsize=10)
    ax4.set_ylabel("Number of Swings", color='#A0AEC0', fontsize=10)
    ax4.axhline(yr_df.mean(), color='#FFD700', linestyle='--', linewidth=2, label=f"Average: {yr_df.mean():.1f} swings/yr")
    ax4.grid(color='#2D3748', linestyle='--', alpha=0.5)
    ax4.legend(facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0', fontsize=9)

    plt.tight_layout()
    chart_path = PROJECT_ROOT / "research" / "gbpusd_4atr_swing_distribution.png"
    plt.savefig(chart_path, dpi=150)
    plt.close()
    print(f"\nSaved swing distribution chart: {chart_path}")

    # Copy to brain artifact directory
    brain_chart = Path(r"C:\Users\amitr\.gemini\antigravity\brain\5b4b00c0-014c-4ad8-bb8b-8c932deddc0a\gbpusd_4atr_swing_distribution.png")
    shutil.copy(chart_path, brain_chart)
    print(f"Copied to brain artifact: {brain_chart}")

    # Save summary dataframe
    s4_15.to_csv(PROJECT_ROOT / "research" / "gbpusd_swings_4atr_summary.csv", index=False)
    print(f"Saved swings summary CSV: {PROJECT_ROOT / 'research' / 'gbpusd_swings_4atr_summary.csv'}")

if __name__ == "__main__":
    run_audit()
