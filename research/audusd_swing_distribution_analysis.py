"""
AUD/USD Natural Swing Distribution & Early Ignition Zone Study
=============================================================
12.75-Year empirical analysis (2014-2026) of AUD/USD M15 market data.
Analyzes natural swing amplitudes using 1.5x ATR retrace filter and evaluates
early ignition entry zones (0.35x to 1.50x ATR).
"""

import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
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

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "audusd_mtf_features_12y.parquet"
if not DATA_PATH.exists():
    DATA_PATH = PROJECT_ROOT / "data" / "processed" / "audusd_mtf_features.parquet"

PIP_MULT = 10000.0  # 1 pip = 0.0001

def run_study():
    print(f"Loading AUD/USD 12-Year Dataset from {DATA_PATH}...")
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
    atr = np.maximum(atr, 0.0004)  # 4 pips floor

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
                mag_pips = (ext_p - start_p) * PIP_MULT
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
                mag_pips = (start_p - ext_p) * PIP_MULT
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

    df_swings = pd.DataFrame(swings)
    print(f"\nTotal Natural Swings Extracted: {len(df_swings):,d} ({len(df_swings)/total_years:.1f} swings/year)")

    # 2. Threshold Distribution Table
    thresholds = [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0]
    summary_rows = []

    for thr in thresholds:
        subset = df_swings[df_swings["mag_atr"] >= thr]
        count = len(subset)
        pct_of_all = (count / len(df_swings)) * 100.0
        per_year = count / total_years
        avg_pips = subset["mag_pips"].mean() if count > 0 else 0
        median_pips = subset["mag_pips"].median() if count > 0 else 0
        avg_bars = subset["bars"].mean() if count > 0 else 0
        avg_hours = subset["hours"].mean() if count > 0 else 0

        summary_rows.append({
            "Threshold (xATR)": f">= {thr:.1f}x",
            "Count": count,
            "% of Swings": round(pct_of_all, 1),
            "Swings / Year": round(per_year, 1),
            "Avg Pips": round(avg_pips, 1),
            "Median Pips": round(median_pips, 1),
            "Avg Bars": round(avg_bars, 1),
            "Avg Hours": round(avg_hours, 1)
        })

    df_summary = pd.DataFrame(summary_rows)
    print("\n--- AUD/USD NATURAL SWING DISTRIBUTION (12.75 YEARS) ---")
    print(df_summary.to_string(index=False))

    df_summary.to_csv(BRAIN_DIR / "audusd_swing_summary.csv", index=False)

    # 3. Early Detection Zone Analysis
    # How early can swings >= 3.5x, 4.0x, 4.5x ATR be identified?
    zones = [
        {"name": "Zone 1: Ultra-Early (0.25 - 0.75x ATR)", "min_dist": 0.25, "max_dist": 0.75, "max_b": 4},
        {"name": "Zone 2: Core Ignition (0.35 - 1.20x ATR)", "min_dist": 0.35, "max_dist": 1.20, "max_b": 6},
        {"name": "Zone 3: Extended Ignition (0.35 - 1.50x ATR)", "min_dist": 0.35, "max_dist": 1.50, "max_b": 8},
        {"name": "Zone 4: Momentum Breakout (0.50 - 2.00x ATR)", "min_dist": 0.50, "max_dist": 2.00, "max_b": 10},
    ]

    target_thrs = [3.5, 4.0, 4.5]
    zone_rows = []

    for thr in target_thrs:
        swings_thr = df_swings[df_swings["mag_atr"] >= thr]
        total_thr = len(swings_thr)
        for z in zones:
            captured = 0
            bars_to_detect = []
            dist_at_detect = []
            for _, sw in swings_thr.iterrows():
                s_idx = sw["start_idx"]
                e_idx = sw["end_idx"]
                s_p = sw["start_p"]
                s_atr = sw["start_atr"]
                is_bull = (sw["dir"] == "BULL")

                for b in range(s_idx + 1, min(e_idx + 1, s_idx + z["max_b"] + 1)):
                    cur_p = c[b]
                    dist_atr = (cur_p - s_p) / s_atr if is_bull else (s_p - cur_p) / s_atr
                    if z["min_dist"] <= dist_atr <= z["max_dist"]:
                        captured += 1
                        bars_to_detect.append(b - s_idx)
                        dist_at_detect.append(dist_atr)
                        break

            cap_pct = (captured / total_thr) * 100.0 if total_thr > 0 else 0
            avg_b = np.mean(bars_to_detect) if bars_to_detect else 0
            avg_d = np.mean(dist_at_detect) if dist_at_detect else 0

            zone_rows.append({
                "Target Swings": f">= {thr:.1f}x ATR",
                "Total Swings": total_thr,
                "Zone": z["name"].split(":")[0],
                "Captured Swings": captured,
                "Capture Rate (%)": round(cap_pct, 1),
                "Avg Bars to Entry": round(avg_b, 1),
                "Avg Distance at Entry (xATR)": round(avg_d, 2),
                "Avg Time to Entry (min)": round(avg_b * 15.0, 0)
            })

    df_zones = pd.DataFrame(zone_rows)
    print("\n--- EARLY DETECTION ZONE CAPTURE EFFICIENCY ---")
    print(df_zones.to_string(index=False))

    df_zones.to_csv(BRAIN_DIR / "audusd_zone_capture_summary.csv", index=False)

    # 4. Generate Visual Chart
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    plt.suptitle("AUD/USD Empirical Natural Swing Analysis (2014-2026 | 12.75 Years)", fontsize=16, fontweight="bold")

    # Plot 1: Swing Amplitude Histogram
    ax1 = axes[0, 0]
    mags = df_swings["mag_atr"].clip(upper=10)
    ax1.hist(mags, bins=40, color="#1f77b4", edgecolor="black", alpha=0.7)
    ax1.axvline(3.5, color="orange", linestyle="--", linewidth=2, label=">= 3.5x ATR")
    ax1.axvline(4.0, color="green", linestyle="--", linewidth=2, label=">= 4.0x ATR")
    ax1.axvline(4.5, color="red", linestyle="--", linewidth=2, label=">= 4.5x ATR")
    ax1.set_title("Natural Swing Amplitude Distribution (xATR)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Swing Magnitude (xATR)")
    ax1.set_ylabel("Frequency (Count)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Cumulative Frequency of Swings per Year
    ax2 = axes[0, 1]
    thrs_plot = np.linspace(2.0, 8.0, 30)
    freqs = [(df_swings["mag_atr"] >= t).sum() / total_years for t in thrs_plot]
    ax2.plot(thrs_plot, freqs, marker="o", color="#2ca02c", linewidth=2.5, markersize=5)
    ax2.set_title("Annual Expected Frequency vs. Swing Target (xATR)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Target Swing Size (xATR)")
    ax2.set_ylabel("Expected Swings / Year")
    ax2.grid(True, alpha=0.3)
    for t_ann, color in [(3.5, "orange"), (4.0, "green"), (4.5, "red")]:
        cnt_ann = (df_swings["mag_atr"] >= t_ann).sum() / total_years
        ax2.scatter([t_ann], [cnt_ann], color=color, s=80, zorder=5)
        ax2.annotate(f"{cnt_ann:.1f}/yr", (t_ann, cnt_ann + 25), fontweight="bold", ha="center")

    # Plot 3: Swing Duration vs. Magnitude
    ax3 = axes[1, 0]
    sample_swings = df_swings.sample(min(3000, len(df_swings)), random_state=42)
    ax3.scatter(sample_swings["mag_atr"], sample_swings["hours"], alpha=0.35, s=15, color="#9467bd")
    ax3.set_title("Swing Duration (Hours) vs. Magnitude (xATR)", fontsize=12, fontweight="bold")
    ax3.set_xlabel("Magnitude (xATR)")
    ax3.set_ylabel("Duration (Hours)")
    ax3.set_xlim(1.5, 10)
    ax3.set_ylim(0, 48)
    ax3.grid(True, alpha=0.3)

    # Plot 4: Early Zone Capture Rates
    ax4 = axes[1, 1]
    df_plot_z = df_zones[df_zones["Target Swings"] == ">= 4.0x ATR"]
    bars_chart = ax4.bar(df_plot_z["Zone"], df_plot_z["Capture Rate (%)"], color=["#aec7e8", "#1f77b4", "#2ca02c", "#ff7f0e"], edgecolor="black")
    ax4.set_title("Early Capture Rate for >= 4.0x ATR Swings", fontsize=12, fontweight="bold")
    ax4.set_ylabel("Capture Rate (%)")
    ax4.set_ylim(0, 100)
    ax4.grid(True, alpha=0.3, axis="y")
    for b in bars_chart:
        yval = b.get_height()
        ax4.text(b.get_x() + b.get_width()/2.0, yval + 1.5, f"{yval:.1f}%", ha="center", va="bottom", fontweight="bold")

    plt.tight_layout()
    chart_path = BRAIN_DIR / "audusd_swing_distribution.png"
    plt.savefig(chart_path, dpi=300)
    plt.close()
    print(f"\nSaved Distribution Chart to: {chart_path}")

if __name__ == "__main__":
    run_study()
