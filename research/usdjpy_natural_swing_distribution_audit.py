"""
USD/JPY Natural Swing Discovery & Distribution Audit (12+ Years, 2014-2026)
==========================================================================
Systematically analyzes 12.75 years of USD/JPY M15 price action to determine:
1. Natural swing frequency and magnitude distribution (1.5x ATR reversal filter).
2. Base rate of swings reaching >= 3.0x, >= 3.5x, >= 4.0x, >= 4.5x, and >= 5.0x ATR.
3. Early detection feasibility: what fraction of large swings offer clean entry
   inside 0.35x <= Distance <= 1.20x ATR (or <= 1.50x ATR) within 8 bars (2 hours).
4. Generates publication-grade distribution chart.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

ARTIFACT_DIR = Path("C:/Users/amitr/.gemini/antigravity/brain/5b4b00c0-014c-4ad8-bb8b-8c932deddc0a")
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

PIP_MULT = 100.0  # 1 pip = 0.01 for USD/JPY

def run_usdjpy_audit():
    print("=" * 90)
    print("USD/JPY 12-YEAR NATURAL SWING DISTRIBUTION & EARLY ENTRY AUDIT")
    print("=" * 90)

    data_path = PROJECT_ROOT / "data" / "processed" / "usdjpy_12y_mtf_features.parquet"
    if not data_path.exists():
        data_path = PROJECT_ROOT / "data" / "processed" / "usdjpy_mtf_features.parquet"

    print(f"Loading dataset from: {data_path}...")
    df = pd.read_parquet(data_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    N = len(df)
    c = df["close"].values
    o = df["open"].values
    h = df["high"].values
    l = df["low"].values
    times = df["time"].values
    years = df["time"].dt.year.values

    # Robust ATR(14)
    if "atr_15" in df.columns:
        atr = df["atr_15"].values
    else:
        tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
        tr[0] = h[0] - l[0]
        atr = pd.Series(tr).rolling(14).mean().bfill().values
    atr = np.maximum(atr, 0.02) # 2 pip floor on USD/JPY

    total_years = (times[-1] - times[0]) / np.timedelta64(1, "D") / 365.25
    print(f"Total dataset bars: {N:,d} ({total_years:.2f} years, {years[0]} to {years[-1]})")
    print(f"Mean M15 ATR: {atr.mean() * PIP_MULT:.1f} pips | Median ATR: {np.median(atr) * PIP_MULT:.1f} pips")

    # 1. Natural Swing Extraction (1.5x ATR Reversal Threshold)
    print("\nExtracting natural swings using 1.50x ATR reversal threshold...")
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
                bars_len = ext_idx - start_idx
                if ext_idx > start_idx:
                    swings.append({
                        "dir": "BULL", "start_idx": start_idx, "end_idx": ext_idx,
                        "start_time": times[start_idx], "end_time": times[ext_idx],
                        "start_p": start_p, "end_p": ext_p,
                        "mag_price": mag, "mag_pips": mag * PIP_MULT,
                        "mag_atr": mag_atr, "bars_len": bars_len,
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
                bars_len = ext_idx - start_idx
                if ext_idx > start_idx:
                    swings.append({
                        "dir": "BEAR", "start_idx": start_idx, "end_idx": ext_idx,
                        "start_time": times[start_idx], "end_time": times[ext_idx],
                        "start_p": start_p, "end_p": ext_p,
                        "mag_price": mag, "mag_pips": mag * PIP_MULT,
                        "mag_atr": mag_atr, "bars_len": bars_len,
                        "year": years[start_idx]
                    })
                direction = 1; start_idx = ext_idx; start_p = ext_p; ext_idx = i; ext_p = h[i]

    sw_df = pd.DataFrame(swings)
    print(f"Total swings identified: {len(sw_df):,d} ({len(sw_df) / total_years:.1f} swings/year)")
    bull_n = (sw_df['dir'] == 'BULL').sum()
    bear_n = (sw_df['dir'] == 'BEAR').sum()
    print(f"  * Bullish Swings: {bull_n:,d} ({bull_n / len(sw_df) * 100:.1f}%)")
    print(f"  * Bearish Swings: {bear_n:,d} ({bear_n / len(sw_df) * 100:.1f}%)")

    # 2. Threshold Breakdown Table
    thresholds = [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0]
    thresh_data = []

    print("\n--- SWING MAGNITUDE BREAKDOWN ACROSS 12+ YEARS ---")
    print(f"{'Threshold':<14} | {'Count':<8} | {'% of Swings':<12} | {'Per Year':<10} | {'Mean Pips':<11} | {'Mean Bars':<10} | {'Mean Hours':<10}")
    print("-" * 88)

    for thr in thresholds:
        sub = sw_df[sw_df["mag_atr"] >= thr]
        count = len(sub)
        pct = (count / len(sw_df)) * 100.0
        per_yr = count / total_years
        mean_pips = sub["mag_pips"].mean() if count > 0 else 0.0
        mean_bars = sub["bars_len"].mean() if count > 0 else 0.0
        mean_hrs = (mean_bars * 15.0) / 60.0
        thresh_data.append({
            "threshold": thr, "count": count, "pct": pct, "per_yr": per_yr,
            "mean_pips": mean_pips, "mean_bars": mean_bars, "mean_hrs": mean_hrs
        })
        print(f">={thr:3.1f}x ATR     | {count:6,d}   | {pct:10.1f}%  | {per_yr:8.1f}   | {mean_pips:8.1f}p   | {mean_bars:8.1f}b  | {mean_hrs:7.1f}h")

    # 3. Early Detection Feasibility Study
    print("\n--- EARLY DETECTION FEASIBILITY (Entering before price runs away) ---")
    for thr in [3.0, 3.5, 4.0, 4.5]:
        qual_swings = sw_df[sw_df["mag_atr"] >= thr]
        # Feasible under <= 1.2x ATR
        feas_12 = 0
        bars_12 = []
        dists_12 = []
        # Feasible under <= 1.5x ATR
        feas_15 = 0
        bars_15 = []
        dists_15 = []

        for _, s in qual_swings.iterrows():
            s_idx = int(s["start_idx"]); e_idx = int(s["end_idx"]); s_p = s["start_p"]; s_dir = s["dir"]
            # check <= 1.2x ATR
            found_12 = False
            found_15 = False
            for k in range(s_idx + 1, min(s_idx + 9, e_idx + 1)):
                cur_atr = atr[k]
                dist = (c[k] - s_p) / cur_atr if s_dir == "BULL" else (s_p - c[k]) / cur_atr
                if not found_12 and 0.35 <= dist <= 1.20:
                    found_12 = True
                    feas_12 += 1
                    bars_12.append(k - s_idx)
                    dists_12.append(dist)
                if not found_15 and 0.35 <= dist <= 1.50:
                    found_15 = True
                    feas_15 += 1
                    bars_15.append(k - s_idx)
                    dists_15.append(dist)

        print(f"\nTarget >= {thr:.1f}x ATR Swings ({len(qual_swings):,d} total, {len(qual_swings)/total_years:.1f}/yr):")
        print(f"  Entry <= 1.20x ATR (0.35-1.20x): {feas_12:,d} / {len(qual_swings):,d} ({feas_12 / len(qual_swings) * 100:.1f}%) | Mean Dist: {np.mean(dists_12):.2f}x ATR | Mean Bars: {np.mean(bars_12):.1f}")
        print(f"  Entry <= 1.50x ATR (0.35-1.50x): {feas_15:,d} / {len(qual_swings):,d} ({feas_15 / len(qual_swings) * 100:.1f}%) | Mean Dist: {np.mean(dists_15):.2f}x ATR | Mean Bars: {np.mean(bars_15):.1f}")

    # 4. Generate Visual Artifact
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.patch.set_facecolor("#0b0f19")

    for ax in axes.flat:
        ax.set_facecolor("#111827")
        ax.grid(True, linestyle="--", alpha=0.3, color="#374151")
        ax.tick_params(colors="#9ca3af")
        for spine in ax.spines.values():
            spine.set_color("#374151")

    # Top-Left: Swing Magnitude Histogram
    ax0 = axes[0, 0]
    ax0.hist(sw_df["mag_atr"].clip(upper=10), bins=50, color="#3b82f6", alpha=0.85, edgecolor="#1e3a8a")
    ax0.axvline(3.0, color="#f59e0b", linestyle="--", linewidth=1.8, label="3.0x ATR Threshold")
    ax0.axvline(3.5, color="#10b981", linestyle="--", linewidth=1.8, label="3.5x ATR Threshold")
    ax0.axvline(4.0, color="#ec4899", linestyle="--", linewidth=1.8, label="4.0x ATR Threshold")
    ax0.set_title("USD/JPY Natural Swing Magnitude Distribution (ATR Multiple)", color="#f9fafb", fontsize=12, fontweight="bold")
    ax0.set_xlabel("Swing Size in Multiples of ATR", color="#d1d5db")
    ax0.set_ylabel("Number of Swings (12+ Years)", color="#d1d5db")
    ax0.legend(facecolor="#1f2937", edgecolor="#4b5563", labelcolor="#f3f4f6")

    # Top-Right: Frequency by Threshold
    ax1 = axes[0, 1]
    td_df = pd.DataFrame(thresh_data)
    bars = ax1.bar([f">={t:.1f}x" for t in td_df["threshold"]], td_df["per_yr"], color="#10b981", edgecolor="#065f46", alpha=0.85)
    ax1.set_title("Annual Swing Frequency by Expansion Threshold", color="#f9fafb", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Impulse Expansion Threshold", color="#d1d5db")
    ax1.set_ylabel("Occurrences Per Year", color="#d1d5db")
    for bar in bars:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2.0, yval + 10, f"{yval:.0f}/yr", ha='center', va='bottom', color="#f3f4f6", fontsize=9, fontweight="bold")

    # Bottom-Left: Mean Pip Yield vs Holding Duration
    ax2 = axes[1, 0]
    ax2.plot(td_df["threshold"], td_df["mean_pips"], marker="o", color="#f59e0b", linewidth=2.5, markersize=8, label="Mean Net Pips")
    ax2.set_title("USD/JPY Potential Pip Yield Across ATR Thresholds", color="#f9fafb", fontsize=12, fontweight="bold")
    ax2.set_xlabel("ATR Threshold", color="#d1d5db")
    ax2.set_ylabel("Mean Magnitude (Pips)", color="#f59e0b")
    ax2_twin = ax2.twinx()
    ax2_twin.plot(td_df["threshold"], td_df["mean_hrs"], marker="s", color="#8b5cf6", linewidth=2.0, linestyle=":", markersize=7, label="Mean Duration (Hours)")
    ax2_twin.set_ylabel("Mean Duration (Hours)", color="#8b5cf6")
    ax2_twin.tick_params(colors="#8b5cf6")
    for spine in ax2_twin.spines.values():
        spine.set_color("#374151")

    # Bottom-Right: Directional Balance (Bull vs Bear)
    ax3 = axes[1, 1]
    bull_counts = [len(sw_df[(sw_df["mag_atr"] >= t) & (sw_df["dir"] == "BULL")]) / total_years for t in [2.5, 3.0, 3.5, 4.0, 4.5, 5.0]]
    bear_counts = [len(sw_df[(sw_df["mag_atr"] >= t) & (sw_df["dir"] == "BEAR")]) / total_years for t in [2.5, 3.0, 3.5, 4.0, 4.5, 5.0]]
    x_idx = np.arange(len(bull_counts))
    width = 0.35
    ax3.bar(x_idx - width/2, bull_counts, width, label="Bullish Swings", color="#3b82f6", alpha=0.85)
    ax3.bar(x_idx + width/2, bear_counts, width, label="Bearish Swings", color="#ef4444", alpha=0.85)
    ax3.set_xticks(x_idx)
    ax3.set_xticklabels([f">={t:.1f}x" for t in [2.5, 3.0, 3.5, 4.0, 4.5, 5.0]])
    ax3.set_title("Directional Balance: Bullish vs. Bearish Swings/Year", color="#f9fafb", fontsize=12, fontweight="bold")
    ax3.set_xlabel("ATR Expansion Threshold", color="#d1d5db")
    ax3.set_ylabel("Occurrences Per Year", color="#d1d5db")
    ax3.legend(facecolor="#1f2937", edgecolor="#4b5563", labelcolor="#f3f4f6")

    plt.tight_layout()
    chart_path = ARTIFACT_DIR / "usdjpy_swing_distribution.png"
    plt.savefig(chart_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"\n[SAVED] Visual artifact generated at: {chart_path}")

if __name__ == "__main__":
    run_usdjpy_audit()
