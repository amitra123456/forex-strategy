"""
EUR/JPY Natural Swing Distribution & Early Ignition Zone Study
=============================================================
12.75-Year empirical analysis (2014-2026) of EUR/JPY M15 market data.
Analyzes natural swing amplitudes using 1.5x ATR retrace filter and evaluates
early ignition entry zones (0.35x to 1.50x ATR).
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BRAIN_DIR = Path(r"C:\Users\amitr\.gemini\antigravity\brain\5b4b00c0-014c-4ad8-bb8b-8c932deddc0a")
BRAIN_DIR.mkdir(parents=True, exist_ok=True)

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "eurjpy_mtf_features_12y.parquet"
if not DATA_PATH.exists():
    DATA_PATH = PROJECT_ROOT / "data" / "processed" / "eurjpy_mtf_features.parquet"

def run_study():
    print(f"Loading EUR/JPY 12-Year Dataset from {DATA_PATH}...")
    df = pd.read_parquet(DATA_PATH)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    N = len(df)
    c = df["close"].values
    o = df["open"].values
    h = df["high"].values
    l = df["low"].values
    times = df["time"].values

    # ATR(14)
    if "atr_15" in df.columns:
        atr = df["atr_15"].values
    else:
        tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
        tr[0] = h[0] - l[0]
        atr = pd.Series(tr).rolling(14).mean().bfill().values
    atr = np.maximum(atr, 0.04) # 4 pips floor

    total_days = (times[-1] - times[0]) / np.timedelta64(1, "D")
    total_years = total_days / 365.25

    print(f"Loaded {N:,d} bars | Span: {times[0]} to {times[-1]} ({total_years:.2f} years)")

    # 1. Natural Swing Extraction (1.5x ATR Retrace)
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
                ext_p = h[i]
                ext_idx = i
            elif (ext_p - l[i]) >= retrace_dist:
                mag_pips = (ext_p - start_p) * 100.0
                start_atr = atr[start_idx]
                mag_atr = (ext_p - start_p) / start_atr
                bars_held = ext_idx - start_idx
                if ext_idx > start_idx:
                    swings.append({
                        "dir": "BULL",
                        "start_idx": start_idx,
                        "end_idx": ext_idx,
                        "start_time": times[start_idx],
                        "end_time": times[ext_idx],
                        "start_p": start_p,
                        "end_p": ext_p,
                        "start_atr": start_atr,
                        "mag_pips": mag_pips,
                        "mag_atr": mag_atr,
                        "bars": bars_held,
                        "hours": bars_held * 15.0 / 60.0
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
                mag_pips = (start_p - ext_p) * 100.0
                start_atr = atr[start_idx]
                mag_atr = (start_p - ext_p) / start_atr
                bars_held = ext_idx - start_idx
                if ext_idx > start_idx:
                    swings.append({
                        "dir": "BEAR",
                        "start_idx": start_idx,
                        "end_idx": ext_idx,
                        "start_time": times[start_idx],
                        "end_time": times[ext_idx],
                        "start_p": start_p,
                        "end_p": ext_p,
                        "start_atr": start_atr,
                        "mag_pips": mag_pips,
                        "mag_atr": mag_atr,
                        "bars": bars_held,
                        "hours": bars_held * 15.0 / 60.0
                    })
                direction = 1
                start_idx = ext_idx
                start_p = ext_p
                ext_idx = i
                ext_p = h[i]

    sw_df = pd.DataFrame(swings)
    total_swings = len(sw_df)
    swings_per_year = total_swings / total_years

    print(f"\nExtracted {total_swings:,d} Natural Swings ({swings_per_year:.1f} swings/year)")

    # 2. Threshold Breakdown Table
    thresholds = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0]
    thresh_records = []
    for thr in thresholds:
        matching = sw_df[sw_df["mag_atr"] >= thr]
        count = len(matching)
        pct = count / total_swings * 100.0
        annual = count / total_years
        avg_bars = matching["bars"].mean() if count > 0 else 0
        avg_pips = matching["mag_pips"].mean() if count > 0 else 0
        thresh_records.append({
            "Target (ATR)": f">={thr:.1f}x",
            "Swings Count": count,
            "% of All Swings": f"{pct:.1f}%",
            "Annual Frequency": f"{annual:.1f} /yr",
            "Avg Expansion (ATR)": f"{matching['mag_atr'].mean():.2f}x" if count > 0 else "0.0x",
            "Avg Move (Pips)": f"{avg_pips:.1f}p",
            "Avg Duration": f"{avg_bars*15/60:.1f} hours"
        })
    thresh_table = pd.DataFrame(thresh_records)
    print("\n" + "="*80)
    print("EUR/JPY NATURAL SWING MAGNITUDE BREAKDOWN (12.75 YEARS)")
    print("="*80)
    print(thresh_table.to_string(index=False))

    # 3. Early Detection Zone Analysis
    # Let's inspect early detection feasibility for targets >= 3.5x, >= 4.0x, and >= 4.5x ATR
    # Can we enter within <= 1.25x or <= 1.50x ATR?
    entry_windows = [
        ("Zone 1: Tight Ignition", 0.35, 1.20, 8),
        ("Zone 2: Standard Early", 0.35, 1.25, 8),
        ("Zone 3: Extended Early", 0.35, 1.50, 8),
        ("Zone 4: Deep Expansion", 0.50, 1.75, 12),
    ]

    target_sizes = [3.5, 4.0, 4.5]
    zone_results = []

    for target_atr in target_sizes:
        target_swings = sw_df[sw_df["mag_atr"] >= target_atr]
        n_target = len(target_swings)

        for zone_name, min_d, max_d, max_b in entry_windows:
            captured = 0
            bars_to_enter = []
            adverse_at_entry = []

            for _, s in target_swings.iterrows():
                s_idx = int(s["start_idx"])
                e_idx = int(s["end_idx"])
                s_p = s["start_p"]
                s_dir = s["dir"]
                start_atr = s["start_atr"]

                entered = False
                for k in range(s_idx + 1, min(s_idx + max_b + 1, e_idx + 1)):
                    cur_atr = atr[k]
                    dist = (c[k] - s_p) / cur_atr if s_dir == "BULL" else (s_p - c[k]) / cur_atr
                    if min_d <= dist <= max_d:
                        captured += 1
                        bars_to_enter.append(k - s_idx)
                        entered = True
                        break

            cap_pct = (captured / n_target * 100.0) if n_target > 0 else 0
            zone_results.append({
                "Target Move": f">={target_atr:.1f}x ATR",
                "Target Swings": n_target,
                "Zone Name": zone_name,
                "Distance Window": f"{min_d:.2f}x - {max_d:.2f}x ATR",
                "Max Bars": max_b,
                "Captured Swings": captured,
                "Capture Rate": f"{cap_pct:.1f}%",
                "Annual Setups": f"{captured / total_years:.1f} /yr",
                "Avg Entry Bar": f"{np.mean(bars_to_enter):.1f} bars ({np.mean(bars_to_enter)*15:.0f}m)" if bars_to_enter else "N/A"
            })

    zone_table = pd.DataFrame(zone_results)
    print("\n" + "="*80)
    print("EARLY DETECTION ZONE CAPTURE RATES")
    print("="*80)
    print(zone_table.to_string(index=False))

    # 4. Generate Visual Chart Artifact
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("EUR/JPY 12.75-Year Natural Swing & Early Ignition Distribution (2014–2026)", fontsize=16, fontweight="bold")

    # Plot 1: Histogram of Swing Amplitudes
    ax1 = axes[0, 0]
    mags = sw_df["mag_atr"].clip(upper=12.0)
    ax1.hist(mags, bins=50, color="#1f77b4", edgecolor="black", alpha=0.75, density=True)
    ax1.axvline(3.5, color="orange", linestyle="--", linewidth=2, label="3.5x ATR Threshold")
    ax1.axvline(4.0, color="green", linestyle="--", linewidth=2, label="4.0x ATR Threshold")
    ax1.axvline(4.5, color="red", linestyle="--", linewidth=2, label="4.5x ATR Threshold")
    ax1.set_title("Distribution of Swing Magnitudes (ATR Multiples)", fontweight="bold")
    ax1.set_xlabel("Swing Magnitude (ATR Multiples)")
    ax1.set_ylabel("Probability Density")
    ax1.legend(loc="upper right")
    ax1.grid(True, alpha=0.3)

    # Plot 2: Cumulative Survival Function (P(Move >= X))
    ax2 = axes[0, 1]
    sorted_mags = np.sort(sw_df["mag_atr"].values)
    p_survival = 1.0 - (np.arange(len(sorted_mags)) / len(sorted_mags))
    ax2.plot(sorted_mags, p_survival * 100.0, color="#d62728", linewidth=2.5)
    ax2.axvline(3.5, color="orange", linestyle="--", alpha=0.8)
    ax2.axvline(4.0, color="green", linestyle="--", alpha=0.8)
    ax2.axvline(4.5, color="red", linestyle="--", alpha=0.8)
    ax2.set_xlim(1.5, 10.0)
    ax2.set_title("Survival Function: P(Natural Swing >= X ATR)", fontweight="bold")
    ax2.set_xlabel("Target Swing Amplitude (ATR Multiples)")
    ax2.set_ylabel("Percentage of Swings Reaching Target (%)")
    ax2.grid(True, alpha=0.3)

    # Annotate key survival probabilities
    p35 = (sw_df["mag_atr"] >= 3.5).mean() * 100.0
    p40 = (sw_df["mag_atr"] >= 4.0).mean() * 100.0
    p45 = (sw_df["mag_atr"] >= 4.5).mean() * 100.0
    ax2.text(3.6, p35 + 2, f">= 3.5x: {p35:.1f}%\n({len(sw_df[sw_df['mag_atr']>=3.5])/total_years:.0f}/yr)", fontsize=9, fontweight="bold", color="darkorange")
    ax2.text(4.1, p40 + 2, f">= 4.0x: {p40:.1f}%\n({len(sw_df[sw_df['mag_atr']>=4.0])/total_years:.0f}/yr)", fontsize=9, fontweight="bold", color="darkgreen")
    ax2.text(4.6, p45 + 2, f">= 4.5x: {p45:.1f}%\n({len(sw_df[sw_df['mag_atr']>=4.5])/total_years:.0f}/yr)", fontsize=9, fontweight="bold", color="darkred")

    # Plot 3: Swing Duration vs Amplitude
    ax3 = axes[1, 0]
    ax3.scatter(sw_df["mag_atr"].clip(upper=12.0), sw_df["hours"].clip(upper=72.0), alpha=0.25, color="#2ca02c", s=15)
    ax3.set_title("Swing Duration vs Magnitude", fontweight="bold")
    ax3.set_xlabel("Swing Magnitude (ATR Multiples)")
    ax3.set_ylabel("Duration (Hours)")
    ax3.grid(True, alpha=0.3)

    # Plot 4: Early Detection Zone Capture Rates Comparison
    ax4 = axes[1, 1]
    plot_df = pd.DataFrame(zone_results)
    zone_names_clean = ["Tight (0.35-1.20x)", "Std (0.35-1.25x)", "Ext (0.35-1.50x)", "Deep (0.50-1.75x)"]
    x = np.arange(len(zone_names_clean))
    width = 0.25

    cap_35 = [float(r["Capture Rate"].replace("%", "")) for r in zone_results if r["Target Move"] == ">=3.5x ATR"]
    cap_40 = [float(r["Capture Rate"].replace("%", "")) for r in zone_results if r["Target Move"] == ">=4.0x ATR"]
    cap_45 = [float(r["Capture Rate"].replace("%", "")) for r in zone_results if r["Target Move"] == ">=4.5x ATR"]

    ax4.bar(x - width, cap_35, width, label="Target >= 3.5x ATR", color="orange", alpha=0.85)
    ax4.bar(x, cap_40, width, label="Target >= 4.0x ATR", color="green", alpha=0.85)
    ax4.bar(x + width, cap_45, width, label="Target >= 4.5x ATR", color="red", alpha=0.85)
    ax4.set_xticks(x)
    ax4.set_xticklabels(zone_names_clean)
    ax4.set_title("Capture Rate by Detection Zone Window (%)", fontweight="bold")
    ax4.set_ylabel("Detection Capture Rate (%)")
    ax4.set_ylim(0, 105)
    ax4.legend(loc="lower right")
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    chart_path = BRAIN_DIR / "eurjpy_swing_distribution.png"
    plt.savefig(chart_path, dpi=300)
    plt.close()
    print(f"\nSaved high-resolution chart to {chart_path}")

    # Save summary tables to CSV
    csv_path = BRAIN_DIR / "eurjpy_swing_summary.csv"
    thresh_table.to_csv(csv_path, index=False)
    print(f"Saved swing summary table to {csv_path}")

    csv_zone_path = BRAIN_DIR / "eurjpy_zone_capture_summary.csv"
    zone_table.to_csv(csv_zone_path, index=False)
    print(f"Saved zone capture table to {csv_zone_path}")

if __name__ == "__main__":
    run_study()
