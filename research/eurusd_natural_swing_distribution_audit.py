"""
EUR/USD Natural Swings Distribution Audit (12+ Years, 2014-2026)
================================================================
Audits the distribution of natural swings on EUR/USD M15 to determine:
- Total swings extracted (using 1.5x ATR retrace threshold)
- Distribution of swing expansions: >= 2.5x, >= 3.0x, >= 3.5x, >= 4.0x, >= 5.0x ATR
- Duration in M15 bars from swing origin to peak/trough
- Bullish vs Bearish directional symmetry
- P10, P25, P50, P75, P90, P95, P99 magnitude percentiles
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def audit_eurusd_swings():
    print("=" * 100)
    print("EUR/USD 12-YEAR NATURAL SWING DISTRIBUTION AUDIT (2014 - 2026)")
    print("=" * 100)

    data_path = PROJECT_ROOT / "data" / "processed" / "eurusd_12y_mtf_features.parquet"
    if not data_path.exists():
        data_path = PROJECT_ROOT / "data" / "processed" / "eurusd_5tier_normalized_12y.parquet"

    print(f"Loading EUR/USD dataset: {data_path}...")
    df = pd.read_parquet(data_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    N = len(df)
    c = df["close"].values
    h = df["high"].values
    l = df["low"].values
    times = df["time"].values
    years = df["time"].dt.year.values

    if "atr_15" in df.columns:
        atr = df["atr_15"].values
    else:
        tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
        tr[0] = h[0] - l[0]
        atr = pd.Series(tr).rolling(14).mean().bfill().values
    atr = np.maximum(atr, 0.0003) # 3 pip floor for EURUSD

    print(f"Total Bars: {N:,d} ({times[0]} to {times[-1]})")
    print(f"Average ATR(14): {np.mean(atr)*10000:.1f} pips | Median: {np.median(atr)*10000:.1f} pips")

    # Natural Swings Extraction (1.5x ATR Retrace)
    swings = []
    direction = 1
    start_idx = 0
    start_p = l[0]
    ext_idx = 0
    ext_p = h[0]

    for i in range(1, N):
        cur_atr = atr[i]
        retrace_dist = 1.5 * cur_atr

        if direction == 1:
            if h[i] > ext_p:
                ext_p = h[i]; ext_idx = i
            elif (ext_p - l[i]) >= retrace_dist:
                mag = ext_p - start_p
                start_atr = atr[start_idx]
                mag_atr = mag / start_atr
                if ext_idx > start_idx:
                    swings.append({
                        "dir": "BULL",
                        "start_idx": start_idx,
                        "end_idx": ext_idx,
                        "start_time": times[start_idx],
                        "end_time": times[ext_idx],
                        "start_p": start_p,
                        "end_p": ext_p,
                        "mag_pips": mag * 10000.0,
                        "mag_atr": mag_atr,
                        "duration_bars": ext_idx - start_idx,
                        "duration_hours": (ext_idx - start_idx) * 15 / 60.0,
                        "year": years[start_idx]
                    })
                direction = -1; start_idx = ext_idx; start_p = ext_p; ext_idx = i; ext_p = l[i]
        else:
            if l[i] < ext_p:
                ext_p = l[i]; ext_idx = i
            elif (h[i] - ext_p) >= retrace_dist:
                mag = start_p - ext_p
                start_atr = atr[start_idx]
                mag_atr = mag / start_atr
                if ext_idx > start_idx:
                    swings.append({
                        "dir": "BEAR",
                        "start_idx": start_idx,
                        "end_idx": ext_idx,
                        "start_time": times[start_idx],
                        "end_time": times[ext_idx],
                        "start_p": start_p,
                        "end_p": ext_p,
                        "mag_pips": mag * 10000.0,
                        "mag_atr": mag_atr,
                        "duration_bars": ext_idx - start_idx,
                        "duration_hours": (ext_idx - start_idx) * 15 / 60.0,
                        "year": years[start_idx]
                    })
                direction = 1; start_idx = ext_idx; start_p = ext_p; ext_idx = i; ext_p = h[i]

    sdf = pd.DataFrame(swings)
    print(f"\nTotal Natural Swings Extracted: {len(sdf):,d}")

    # Percentiles
    mag_vals = sdf["mag_atr"].values
    pcts = [10, 25, 50, 75, 80, 85, 90, 95, 99]
    print("\nSwing Magnitude Percentiles (Multiples of ATR):")
    for p in pcts:
        print(f"  P{p:02d}: {np.percentile(mag_vals, p):.2f}x ATR")

    # Threshold breakdowns
    thresholds = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0]
    print("\nExpansion Magnitude Breakdown:")
    print(f"{'Threshold':<12} | {'Count':<8} | {'Pct of Total':<12} | {'Bull Count':<10} | {'Bear Count':<10} | {'Avg Bars':<10} | {'Avg Hours':<10}")
    print("-" * 85)

    summary_rows = []
    for th in thresholds:
        sub = sdf[sdf["mag_atr"] >= th]
        cnt = len(sub)
        pct = cnt / len(sdf) * 100.0
        bull_c = len(sub[sub["dir"] == "BULL"])
        bear_c = len(sub[sub["dir"] == "BEAR"])
        avg_b = sub["duration_bars"].mean() if cnt > 0 else 0
        avg_h = sub["duration_hours"].mean() if cnt > 0 else 0
        print(f">= {th:.1f}x ATR   | {cnt:<8,d} | {pct:<10.1f} % | {bull_c:<10,d} | {bear_c:<10,d} | {avg_b:<10.1f} | {avg_h:<10.1f}h")
        summary_rows.append({
            "threshold": f">= {th:.1f}x ATR",
            "count": cnt,
            "pct": round(pct, 1),
            "bull_count": bull_c,
            "bear_count": bear_c,
            "avg_bars": round(avg_b, 1),
            "avg_hours": round(avg_h, 1)
        })

    sum_df = pd.DataFrame(summary_rows)
    sum_csv = PROJECT_ROOT / "research" / "eurusd_swings_summary.csv"
    sum_df.to_csv(sum_csv, index=False)

    # Plot Distribution Dashboard
    plt.style.use('dark_background')
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    fig.patch.set_facecolor('#0E1117')
    for row in axes:
        for ax in row:
            ax.set_facecolor('#151922')

    # Chart 1: Magnitude Histogram
    ax1 = axes[0, 0]
    bins = np.linspace(1.5, 10.0, 50)
    ax1.hist(sdf[sdf["dir"] == "BULL"]["mag_atr"], bins=bins, alpha=0.6, color='#00E676', label='Bullish Swings', edgecolor='none')
    ax1.hist(sdf[sdf["dir"] == "BEAR"]["mag_atr"], bins=bins, alpha=0.6, color='#FF5252', label='Bearish Swings', edgecolor='none')
    ax1.axvline(3.5, color='#FFD700', linestyle='--', linewidth=2, label="Target: 3.50x ATR")
    ax1.set_title("EUR/USD Natural Swing Magnitude Distribution (12 Years)", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax1.set_xlabel("Swing Magnitude (Multiples of ATR)", color='#A0AEC0', fontsize=10)
    ax1.set_ylabel("Occurrence Frequency", color='#A0AEC0', fontsize=10)
    ax1.grid(color='#2D3748', linestyle='--', alpha=0.5)
    ax1.legend(facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0', fontsize=9)

    # Chart 2: Cumulative Survival Curve (P(Swing >= X))
    ax2 = axes[0, 1]
    sorted_mags = np.sort(mag_vals)
    survival_p = 1.0 - np.arange(len(sorted_mags)) / len(sorted_mags)
    ax2.plot(sorted_mags, survival_p * 100.0, color='#00B0FF', linewidth=2.0)
    ax2.axvline(3.5, color='#FFD700', linestyle='--', linewidth=2, label=f">= 3.50x ATR: {(mag_vals >= 3.5).mean()*100:.1f}%")
    ax2.axvline(4.0, color='#E040FB', linestyle=':', linewidth=1.8, label=f">= 4.00x ATR: {(mag_vals >= 4.0).mean()*100:.1f}%")
    ax2.axvline(5.0, color='#FF5252', linestyle=':', linewidth=1.8, label=f">= 5.00x ATR: {(mag_vals >= 5.0).mean()*100:.1f}%")
    ax2.set_xlim(1.5, 8.0)
    ax2.set_title("EUR/USD Swing Expansion Survival Curve", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax2.set_xlabel("Swing Magnitude (Multiples of ATR)", color='#A0AEC0', fontsize=10)
    ax2.set_ylabel("% of Swings Reaching Threshold", color='#A0AEC0', fontsize=10)
    ax2.grid(color='#2D3748', linestyle='--', alpha=0.5)
    ax2.legend(facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0', fontsize=9)

    # Chart 3: Duration Distribution for Swings >= 3.5x ATR
    ax3 = axes[1, 0]
    sub_35 = sdf[sdf["mag_atr"] >= 3.5]
    ax3.hist(sub_35["duration_bars"], bins=40, color='#FFD700', edgecolor='#1A202C', alpha=0.85)
    ax3.axvline(sub_35["duration_bars"].median(), color='#00E676', linestyle='--', linewidth=2, label=f"Median Duration: {sub_35['duration_bars'].median():.0f} bars ({sub_35['duration_bars'].median()*15/60:.1f}h)")
    ax3.axvline(sub_35["duration_bars"].mean(), color='#FF5252', linestyle=':', linewidth=2, label=f"Mean Duration: {sub_35['duration_bars'].mean():.0f} bars ({sub_35['duration_bars'].mean()*15/60:.1f}h)")
    ax3.set_title("Swing Duration for >= 3.50x ATR Swings", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax3.set_xlabel("Duration in M15 Bars", color='#A0AEC0', fontsize=10)
    ax3.set_ylabel("Occurrence Count", color='#A0AEC0', fontsize=10)
    ax3.grid(color='#2D3748', linestyle='--', alpha=0.5)
    ax3.legend(facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0', fontsize=9)

    # Chart 4: Annual Breakdown of >= 3.5x ATR Swings
    ax4 = axes[1, 1]
    annual_counts = sub_35.groupby("year")["mag_atr"].count()
    ax4.bar(annual_counts.index, annual_counts.values, color='#00E676', edgecolor='#1A202C', alpha=0.85)
    ax4.set_title("Annual Frequency of >= 3.50x ATR Swings", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax4.set_xlabel("Year", color='#A0AEC0', fontsize=10)
    ax4.set_ylabel("Number of Swings / Year", color='#A0AEC0', fontsize=10)
    ax4.grid(color='#2D3748', linestyle='--', alpha=0.5)

    plt.tight_layout()
    chart_path = PROJECT_ROOT / "research" / "eurusd_3_5atr_swing_distribution.png"
    plt.savefig(chart_path, dpi=150)
    plt.close()
    print(f"\nSaved swing distribution chart to: {chart_path}")

    # Copy to brain artifact directory
    brain_chart = Path(r"C:\Users\amitr\.gemini\antigravity\brain\5b4b00c0-014c-4ad8-bb8b-8c932deddc0a\eurusd_3_5atr_swing_distribution.png")
    shutil.copyfile(chart_path, brain_chart)
    print(f"Copied chart to brain artifact: {brain_chart}")

if __name__ == "__main__":
    audit_eurusd_swings()
