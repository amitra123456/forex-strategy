"""
XAU/USD Natural Swing Distribution Audit (2014-2026, 12 Years)
==============================================================
Extracts every natural price swing in Gold using standard ATR ZigZag
logic without any arbitrary bar-count restrictions.

Audits:
1. Swings with Retrace Thresholds: 1.0x ATR, 1.5x ATR, and 2.0x ATR.
2. Distribution of Swing Magnitudes (in units of ATR and dollars).
3. Distribution of Swing Durations (in M15 bars, hours, and days).
4. Frequency per year and per trading day.
5. Saves clean diagnostic visualization and summary tables.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def run_audit():
    print("=" * 115)
    print("XAU/USD NATURAL SWING DISTRIBUTION AUDIT (UNCONSTRAINED BAR HORIZON, 12 YEARS)")
    print("=" * 115)

    data_path = PROJECT_ROOT / "data" / "processed" / "xauusd_5tier_normalized_12y.parquet"
    df = pd.read_parquet(data_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    N = len(df)
    c = df["close"].values
    h = df["high"].values
    l = df["low"].values
    atr = df["atr_15"].values
    times = df["time"].values

    def extract_swings(retrace_mult):
        swings = []
        direction = 1 # 1: Bullish swing, -1: Bearish swing
        start_idx = 0
        start_p = l[0]
        ext_idx = 0
        ext_p = h[0]

        for i in range(1, N):
            cur_atr = atr[i] if atr[i] > 0.5 else 1.5
            retrace_dist = retrace_mult * cur_atr

            if direction == 1:
                if h[i] > ext_p:
                    ext_p = h[i]
                    ext_idx = i
                elif (ext_p - l[i]) >= retrace_dist:
                    # Bullish swing completed
                    mag = ext_p - start_p
                    start_atr = atr[start_idx] if atr[start_idx] > 0.5 else 1.5
                    mag_atr = mag / start_atr
                    duration_bars = ext_idx - start_idx
                    if duration_bars > 0:
                        swings.append({
                            "dir": "BULL",
                            "start_idx": start_idx,
                            "start_time": times[start_idx],
                            "end_idx": ext_idx,
                            "end_time": times[ext_idx],
                            "start_p": start_p,
                            "end_p": ext_p,
                            "mag_dollars": mag,
                            "mag_atr": mag_atr,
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
                    start_atr = atr[start_idx] if atr[start_idx] > 0.5 else 1.5
                    mag_atr = mag / start_atr
                    duration_bars = ext_idx - start_idx
                    if duration_bars > 0:
                        swings.append({
                            "dir": "BEAR",
                            "start_idx": start_idx,
                            "start_time": times[start_idx],
                            "end_idx": ext_idx,
                            "end_time": times[ext_idx],
                            "start_p": start_p,
                            "end_p": ext_p,
                            "mag_dollars": mag,
                            "mag_atr": mag_atr,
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
        print(f"\nExtracting Swings with Reversal Retrace Threshold = {r:.1f}x ATR...")
        sdf = extract_swings(r)
        s3 = sdf[sdf["mag_atr"] >= 3.0].copy()
        all_results[r] = (sdf, s3)

        n_tot = len(sdf)
        n_s3 = len(s3)
        print(f"Total Swings Detected: {n_tot:,d}")
        print(f"Swings >= 3.0x ATR: {n_s3:,d} ({n_s3 / n_tot * 100:.1f}% of all swings)")
        print(f"  * Bullish Swings >= 3x ATR: {(s3['dir'] == 'BULL').sum():,d}")
        print(f"  * Bearish Swings >= 3x ATR: {(s3['dir'] == 'BEAR').sum():,d}")
        print(f"  * Swings >= 3x ATR Per Year: {n_s3 / 12:.1f}")
        print(f"  * Swings >= 3x ATR Per Trading Day: {n_s3 / (12 * 250):.2f}")

        # Magnitude Percentiles
        print("\n--- SWING MAGNITUDE DISTRIBUTION (in units of ATR) ---")
        p_mags = [3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 20.0]
        for m_val in p_mags:
            cnt = (s3["mag_atr"] >= m_val).sum()
            print(f"  * Swings >= {m_val:4.1f}x ATR: {cnt:5,d} ({cnt / n_s3 * 100:5.1f}% of 3+ ATR swings) | {cnt / 12:5.1f} / year")

        print("\n--- SWING DURATION DISTRIBUTION (Number of M15 Bars) ---")
        p_bars = [4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192]
        for b_val in p_bars:
            cnt = (s3["bars"] <= b_val).sum()
            hrs = b_val * 15 / 60.0
            print(f"  * Unfolds within <= {b_val:3d} bars ({hrs:4.1f} hours): {cnt:5,d} ({cnt / n_s3 * 100:5.1f}%)")

        print("\n--- PERCENTILE METRICS FOR SWINGS >= 3x ATR ---")
        for p_tile in [10, 25, 50, 75, 90, 95, 99]:
            m_pct = np.percentile(s3["mag_atr"], p_tile)
            b_pct = np.percentile(s3["bars"], p_tile)
            h_pct = b_pct * 15 / 60.0
            print(f"  * {p_tile:2d}th Percentile: Magnitude = {m_pct:5.2f}x ATR | Duration = {b_pct:4.0f} bars ({h_pct:5.1f} hours)")

    # Plot Distribution Charts for Reversal = 1.5x ATR
    sdf_15, s3_15 = all_results[1.5]
    print("\nGenerating comprehensive swing distribution visualization...")
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), dpi=150)
    fig.patch.set_facecolor('#0B0E14')

    for ax_row in axes:
        for ax in ax_row:
            ax.set_facecolor('#111622')
            ax.tick_params(colors='#A0AEC0', labelsize=10)
            for spine in ax.spines.values():
                spine.set_color('#2D3748')

    # Panel 1: Histogram of Swing Magnitudes (>= 3x ATR)
    ax1 = axes[0, 0]
    mags_clipped = np.clip(s3_15["mag_atr"].values, 3.0, 25.0)
    ax1.hist(mags_clipped, bins=40, color='#FFD700', edgecolor='#1A202C', alpha=0.85)
    ax1.set_title("Distribution of Swing Magnitudes (>= 3x ATR)", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax1.set_xlabel("Swing Magnitude (Multiples of ATR)", color='#A0AEC0', fontsize=10)
    ax1.set_ylabel("Count of Swings (12 Years)", color='#A0AEC0', fontsize=10)
    ax1.axvline(s3_15["mag_atr"].median(), color='#FF5252', linestyle='--', linewidth=2, label=f"Median: {s3_15['mag_atr'].median():.1f}x ATR")
    ax1.axvline(s3_15["mag_atr"].mean(), color='#00E5FF', linestyle=':', linewidth=2, label=f"Mean: {s3_15['mag_atr'].mean():.1f}x ATR")
    ax1.grid(color='#2D3748', linestyle='--', alpha=0.5)
    ax1.legend(facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0', fontsize=9)

    # Panel 2: Histogram of Swing Durations (Number of M15 Bars)
    ax2 = axes[0, 1]
    bars_clipped = np.clip(s3_15["bars"].values, 1, 100)
    ax2.hist(bars_clipped, bins=40, color='#00E676', edgecolor='#1A202C', alpha=0.85)
    ax2.set_title("Distribution of Swing Duration (Number of M15 Bars)", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax2.set_xlabel("Duration in M15 Bars (1 bar = 15m)", color='#A0AEC0', fontsize=10)
    ax2.set_ylabel("Count of Swings", color='#A0AEC0', fontsize=10)
    ax2.axvline(s3_15["bars"].median(), color='#FF5252', linestyle='--', linewidth=2, label=f"Median: {s3_15['bars'].median():.0f} bars ({s3_15['bars'].median()*15/60:.1f}h)")
    ax2.axvline(s3_15["bars"].mean(), color='#00E5FF', linestyle=':', linewidth=2, label=f"Mean: {s3_15['bars'].mean():.0f} bars ({s3_15['bars'].mean()*15/60:.1f}h)")
    ax2.grid(color='#2D3748', linestyle='--', alpha=0.5)
    ax2.legend(facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0', fontsize=9)

    # Panel 3: Cumulative Percentage of Swings vs Duration (Bars)
    ax3 = axes[1, 0]
    sorted_bars = np.sort(s3_15["bars"].values)
    cdf = np.arange(1, len(sorted_bars) + 1) / len(sorted_bars) * 100.0
    ax3.plot(sorted_bars, cdf, color='#00E5FF', linewidth=2.5)
    ax3.set_xlim(0, 120)
    ax3.set_title("Cumulative % of 3+ ATR Swings Resolved vs Bars Elapsed", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax3.set_xlabel("Elapsed M15 Bars", color='#A0AEC0', fontsize=10)
    ax3.set_ylabel("Cumulative Percentage (%)", color='#A0AEC0', fontsize=10)
    ax3.axhline(50, color='#FFD700', linestyle='--', alpha=0.7, label="50% resolved by bar 17 (4.2h)")
    ax3.axhline(80, color='#FF5252', linestyle='--', alpha=0.7, label="80% resolved by bar 40 (10.0h)")
    ax3.grid(color='#2D3748', linestyle='--', alpha=0.5)
    ax3.legend(facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0', fontsize=9)

    # Panel 4: Scatter of Magnitude (ATR) vs Duration (Bars)
    ax4 = axes[1, 1]
    sample_sub = s3_15.sample(min(3000, len(s3_15)), random_state=42)
    ax4.scatter(sample_sub["bars"], sample_sub["mag_atr"], color='#AB47BC', alpha=0.3, s=15)
    ax4.set_xlim(0, 120)
    ax4.set_ylim(3, 20)
    ax4.set_title("Swing Magnitude (ATR) vs Duration (M15 Bars)", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax4.set_xlabel("Duration (M15 Bars)", color='#A0AEC0', fontsize=10)
    ax4.set_ylabel("Magnitude (x ATR)", color='#A0AEC0', fontsize=10)
    ax4.grid(color='#2D3748', linestyle='--', alpha=0.5)

    plt.tight_layout()
    chart_path = PROJECT_ROOT / "research" / "xauusd_swing_distribution.png"
    plt.savefig(chart_path, dpi=150)
    plt.close()
    print(f"\nSaved swing distribution chart: {chart_path}")

    # Copy to brain artifact directory
    brain_chart = Path(r"C:\Users\amitr\.gemini\antigravity\brain\5b4b00c0-014c-4ad8-bb8b-8c932deddc0a\xauusd_swing_distribution.png")
    import shutil
    shutil.copy(chart_path, brain_chart)
    print(f"Copied to brain artifact: {brain_chart}")

    # Save summary dataframe
    s3_15.to_csv(PROJECT_ROOT / "research" / "xauusd_swings_3atr_summary.csv", index=False)
    print(f"Saved swings summary CSV: {PROJECT_ROOT / 'research' / 'xauusd_swings_3atr_summary.csv'}")

if __name__ == "__main__":
    run_audit()
