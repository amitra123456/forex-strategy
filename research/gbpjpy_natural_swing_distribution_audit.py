"""
GBP/JPY Natural Swing Distribution & 4.5-ATR Early Entry Audit
=============================================================
Audits 12+ years of GBP/JPY M15 market data (318,054 bars, 2014-2026).
Extracts natural swings using dynamic 1.50x ATR reversal retracements.
Focuses on swings reaching >= 4.50x ATR and evaluates early entry availability
within <= 1.50x ATR from the swing origin.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PIP_MULT = 100.0  # GBP/JPY: 1 pip = 0.01

def run_gbpjpy_swing_audit():
    print("=" * 115)
    print("GBP/JPY 12-YEAR NATURAL SWING DISTRIBUTION & 4.5-ATR EARLY ENTRY AUDIT")
    print("=" * 115)

    data_path = PROJECT_ROOT / "data" / "processed" / "gbpjpy_mtf_features_12y.parquet"
    if not data_path.exists():
        data_path = PROJECT_ROOT / "data" / "processed" / "gbpjpy_mtf_features.parquet"

    print(f"Loading 12-Year dataset: {data_path}...")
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

    if "atr_15" in df.columns:
        atr = df["atr_15"].values
    else:
        tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
        tr[0] = h[0] - l[0]
        atr = pd.Series(tr).rolling(14).mean().bfill().values
    atr = np.maximum(atr, 0.03)  # 3 pip floor for GBP/JPY

    print(f"Dataset Loaded: {N:,d} bars | Span: {times[0]} to {times[-1]}")
    print(f"Mean ATR(14): {np.mean(atr)*PIP_MULT:.1f} pips | Median ATR(14): {np.median(atr)*PIP_MULT:.1f} pips")

    # 1. Natural Swing Extraction (1.5x ATR Reversal Threshold)
    print("\n--- Extracting natural swings across 12+ years (1.5x ATR reversal) ---")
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
                bars_dur = ext_idx - start_idx
                if ext_idx > start_idx:
                    swings.append({
                        "dir": "BULL",
                        "start_idx": start_idx,
                        "end_idx": ext_idx,
                        "start_time": times[start_idx],
                        "end_time": times[ext_idx],
                        "start_p": start_p,
                        "end_p": ext_p,
                        "mag_price": mag,
                        "mag_pips": mag * PIP_MULT,
                        "start_atr": start_atr,
                        "start_atr_pips": start_atr * PIP_MULT,
                        "mag_atr": mag_atr,
                        "bars_dur": bars_dur,
                        "hours_dur": (bars_dur * 15.0) / 60.0,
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
                bars_dur = ext_idx - start_idx
                if ext_idx > start_idx:
                    swings.append({
                        "dir": "BEAR",
                        "start_idx": start_idx,
                        "end_idx": ext_idx,
                        "start_time": times[start_idx],
                        "end_time": times[ext_idx],
                        "start_p": start_p,
                        "end_p": ext_p,
                        "mag_price": mag,
                        "mag_pips": mag * PIP_MULT,
                        "start_atr": start_atr,
                        "start_atr_pips": start_atr * PIP_MULT,
                        "mag_atr": mag_atr,
                        "bars_dur": bars_dur,
                        "hours_dur": (bars_dur * 15.0) / 60.0,
                        "year": years[start_idx]
                    })
                direction = 1; start_idx = ext_idx; start_p = ext_p; ext_idx = i; ext_p = h[i]

    sdf = pd.DataFrame(swings)
    tot_swings = len(sdf)
    print(f"Total Natural Swings Extracted: {tot_swings:,d}")

    # 2. Magnitude Tier Distribution
    tiers = [
        ("< 2.0x ATR", 0.0, 2.0),
        ("2.0x - 3.0x ATR", 2.0, 3.0),
        ("3.0x - 4.0x ATR", 3.0, 4.0),
        ("4.0x - 4.5x ATR", 4.0, 4.5),
        (">= 4.5x ATR (Target)", 4.5, 999.0),
        (">= 5.0x ATR", 5.0, 999.0),
        (">= 6.0x ATR", 6.0, 999.0),
        (">= 8.0x ATR", 8.0, 999.0),
        (">= 10.0x ATR", 10.0, 999.0)
    ]

    tier_stats = []
    for label, min_m, max_m in tiers:
        sub = sdf[(sdf["mag_atr"] >= min_m) & (sdf["mag_atr"] < max_m)]
        cnt = len(sub)
        pct = (cnt / tot_swings) * 100.0
        bull_cnt = len(sub[sub["dir"] == "BULL"])
        bear_cnt = len(sub[sub["dir"] == "BEAR"])
        avg_bars = sub["bars_dur"].mean() if cnt > 0 else 0.0
        avg_hours = sub["hours_dur"].mean() if cnt > 0 else 0.0
        avg_pips = sub["mag_pips"].mean() if cnt > 0 else 0.0
        avg_atr = sub["mag_atr"].mean() if cnt > 0 else 0.0
        ann_cnt = cnt / 12.75

        tier_stats.append({
            "Tier": label,
            "Count": cnt,
            "Percent": pct,
            "Per_Year": ann_cnt,
            "Bull_Cnt": bull_cnt,
            "Bear_Cnt": bear_cnt,
            "Avg_Pips": avg_pips,
            "Avg_ATR": avg_atr,
            "Avg_Bars": avg_bars,
            "Avg_Hours": avg_hours
        })

    tdf = pd.DataFrame(tier_stats)

    print("\n" + "=" * 125)
    print("GBP/JPY NATURAL SWING MAGNITUDE DISTRIBUTION (12.75 YEARS)")
    print("=" * 125)
    print(f"{'Tier':<22} | {'Count':<8} | {'% of All':<9} | {'Annual Freq':<12} | {'Bull / Bear':<13} | {'Avg Pips':<10} | {'Avg ATR':<9} | {'Avg Bars (Dur)':<15}")
    print("-" * 125)
    for _, r in tdf.iterrows():
        print(f"{r['Tier']:<22} | {r['Count']:<8,d} | {r['Percent']:<8.1f}% | {r['Per_Year']:<12.1f} | {r['Bull_Cnt']:>5,d} / {r['Bear_Cnt']:<5,d} | {r['Avg_Pips']:<8.1f}p | {r['Avg_ATR']:<7.1f}x | {r['Avg_Bars']:<5.1f} b ({r['Avg_Hours']:<4.1f}h)")

    # 3. Analyze Target Swings: >= 4.5x ATR
    target_swings = sdf[sdf["mag_atr"] >= 4.50].copy()
    n_target = len(target_swings)
    print("\n" + "=" * 115)
    print(f"DEEP DIVE: TARGET SWINGS REACHING >= 4.50x ATR ({n_target:,d} OCCURRENCES)")
    print("=" * 115)
    print(f"  * Total Swings >= 4.5x ATR: {n_target:,d} ({n_target / tot_swings * 100:.1f}% of all natural swings)")
    print(f"  * Frequency: {n_target / 12.75:.1f} qualifying swings per year (~{n_target / (12.75 * 12):.1f} per month)")
    print(f"  * Direction Balance: {len(target_swings[target_swings['dir'] == 'BULL']):,d} Bullish ({len(target_swings[target_swings['dir'] == 'BULL']) / n_target * 100:.1f}%) vs {len(target_swings[target_swings['dir'] == 'BEAR']):,d} Bearish ({len(target_swings[target_swings['dir'] == 'BEAR']) / n_target * 100:.1f}%)")
    print(f"  * Mean Extension: {target_swings['mag_atr'].mean():.2f}x ATR ({target_swings['mag_pips'].mean():.1f} pips)")
    print(f"  * Median Extension: {target_swings['mag_atr'].median():.2f}x ATR ({target_swings['mag_pips'].median():.1f} pips)")
    print(f"  * Max Extension: {target_swings['mag_atr'].max():.2f}x ATR ({target_swings['mag_pips'].max():.1f} pips)")
    print(f"  * Mean Duration to Peak: {target_swings['bars_dur'].mean():.1f} bars ({target_swings['hours_dur'].mean():.1f} hours)")
    print(f"  * Median Duration to Peak: {target_swings['bars_dur'].median():.1f} bars ({target_swings['bars_dur'].median() * 15 / 60:.1f} hours)")

    # 4. Early Entry Feasibility: Can we enter within <= 1.50x ATR?
    print("\n--- STEP 4: Early Entry Feasibility Analysis (Entering within <= 1.50x ATR) ---")
    early_candidates = []
    missed_runaway = 0
    clean_entries = 0

    for s in swings:
        s_idx = s["start_idx"]
        e_idx = s["end_idx"]
        s_p = s["start_p"]
        s_dir = s["dir"]
        is_4_5 = s["mag_atr"] >= 4.50

        found_early = False
        for k in range(s_idx + 1, min(s_idx + 9, e_idx + 1)):
            cur_atr = atr[k]
            dist_from_start = (c[k] - s_p) / cur_atr if s_dir == "BULL" else (s_p - c[k]) / cur_atr

            # User constraint: Enter within 1.50x ATR from swing origin!
            if 0.35 <= dist_from_start <= 1.50:
                early_candidates.append({
                    "bar_idx": k,
                    "time": times[k],
                    "dir": s_dir,
                    "dist_at_detection": dist_from_start,
                    "bars_from_start": k - s_idx,
                    "target_4_5atr": int(is_4_5),
                    "mag_atr": s["mag_atr"],
                    "mag_pips": s["mag_pips"],
                    "year": years[k]
                })
                found_early = True
                if is_4_5:
                    clean_entries += 1
                break

        if is_4_5 and not found_early:
            missed_runaway += 1

    ec_df = pd.DataFrame(early_candidates)
    print(f"Total Early Entry Candidates Extracted: {len(ec_df):,d}")
    print(f"  * Feasibility on Target >= 4.5x Swings: {clean_entries:,d} / {n_target:,d} ({clean_entries / n_target * 100:.1f}% have clean candles in 0.35x - 1.50x ATR zone!)")
    print(f"  * Gap / Extreme Runaway Swings (missed entry window): {missed_runaway:,d} ({missed_runaway / n_target * 100:.1f}%)")
    print(f"  * Average Distance from Origin at Detection: {ec_df['dist_at_detection'].mean():.2f}x ATR ({ec_df['dist_at_detection'].mean() * np.mean(atr) * PIP_MULT:.1f} pips)")
    print(f"  * Average Bars from Origin at Detection: {ec_df['bars_from_start'].mean():.1f} bars ({ec_df['bars_from_start'].mean() * 15:.0f} mins)")
    print(f"  * Base Probability of Candidate Reaching >= 4.50x ATR: {ec_df['target_4_5atr'].mean() * 100:.1f}%")

    # 5. Visual Dashboard
    print("\nGenerating 4-panel GBP/JPY Swing Distribution Dashboard...")
    plt.style.use('dark_background')
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    fig.patch.set_facecolor('#0E1117')
    for row_ax in axes:
        for ax in row_ax:
            ax.set_facecolor('#151922')

    # Panel 1: Histogram of Swing Magnitudes (x ATR)
    ax1 = axes[0, 0]
    mags = np.clip(sdf["mag_atr"].values, 0, 15)
    counts, bins, patches = ax1.hist(mags, bins=60, color='#00B0FF', edgecolor='#1A202C', alpha=0.85)
    for p, b in zip(patches, bins):
        if b >= 4.50:
            p.set_facecolor('#00E676')
            p.set_alpha(0.95)
    ax1.axvline(4.50, color='#FF5252', linestyle='--', linewidth=2.0, label=f"Target Cutoff (4.50x ATR: {n_target:,d} swings)")
    ax1.set_title("GBP/JPY Natural Swing Magnitude Distribution (12.75 Years)", fontsize=13, fontweight='bold', color='#FFFFFF', pad=12)
    ax1.set_xlabel("Swing Magnitude (Multiples of ATR)", fontsize=10, color='#A0AEC0')
    ax1.set_ylabel("Occurrence Count", fontsize=10, color='#A0AEC0')
    ax1.grid(color='#2D3748', linestyle='--', alpha=0.5)
    ax1.legend(facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0', fontsize=9)

    # Panel 2: Distribution of Qualifying Swings by Magnitude Tier
    ax2 = axes[0, 1]
    plot_tdf = tdf.iloc[:5].copy()
    y_pos = np.arange(len(plot_tdf))
    colors = ['#4A5568', '#00B0FF', '#7C4DFF', '#E040FB', '#00E676']
    bars_p = ax2.barh(y_pos, plot_tdf["Count"], color=colors, edgecolor='#1A202C', alpha=0.9)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(plot_tdf["Tier"], fontsize=10, color='#E2E8F0')
    ax2.invert_yaxis()
    for idx, r in plot_tdf.reset_index().iterrows():
        ax2.text(r["Count"] + 300, idx, f"{r['Count']:,d} ({r['Percent']:.1f}%) | {r['Avg_Pips']:.0f}p", va='center', color='#FFFFFF', fontweight='bold', fontsize=9.5)
    ax2.set_title("Natural Swings by Magnitude Category", fontsize=13, fontweight='bold', color='#FFFFFF', pad=12)
    ax2.set_xlabel("Swing Count", fontsize=10, color='#A0AEC0')
    ax2.grid(color='#2D3748', linestyle='--', alpha=0.5)

    # Panel 3: Duration to Peak for >= 4.5x ATR Swings
    ax3 = axes[1, 0]
    durs = np.clip(target_swings["bars_dur"].values, 0, 120)
    ax3.hist(durs, bins=40, color='#FFD700', edgecolor='#1A202C', alpha=0.85)
    mean_dur = target_swings['bars_dur'].mean()
    med_dur = target_swings['bars_dur'].median()
    ax3.axvline(mean_dur, color='#FF5252', linestyle='--', linewidth=1.8, label=f"Mean: {mean_dur:.1f} bars ({mean_dur*15/60:.1f}h)")
    ax3.axvline(med_dur, color='#00E676', linestyle=':', linewidth=2.0, label=f"Median: {med_dur:.1f} bars ({med_dur*15/60:.1f}h)")
    ax3.set_title("Duration to Swing Peak (Swings >= 4.50x ATR)", fontsize=13, fontweight='bold', color='#FFFFFF', pad=12)
    ax3.set_xlabel("Bars from Swing Origin (M15 Bars)", fontsize=10, color='#A0AEC0')
    ax3.set_ylabel("Occurrences", fontsize=10, color='#A0AEC0')
    ax3.grid(color='#2D3748', linestyle='--', alpha=0.5)
    ax3.legend(facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0', fontsize=9)

    # Panel 4: Early Detection Distance Distribution (Candidates)
    ax4 = axes[1, 1]
    cand_target = ec_df[ec_df["target_4_5atr"] == 1]
    cand_fail = ec_df[ec_df["target_4_5atr"] == 0]
    ax4.hist(cand_target["dist_at_detection"], bins=30, alpha=0.7, color='#00E676', edgecolor='#1A202C', label=f"Success >= 4.5x ({len(cand_target):,d})", density=True)
    ax4.hist(cand_fail["dist_at_detection"], bins=30, alpha=0.4, color='#FF5252', edgecolor='#1A202C', label=f"Stalled < 4.5x ({len(cand_fail):,d})", density=True)
    ax4.set_title("Early Entry Point (Distance from Origin at Detection)", fontsize=13, fontweight='bold', color='#FFFFFF', pad=12)
    ax4.set_xlabel("Distance from Swing Origin (Multiples of ATR)", fontsize=10, color='#A0AEC0')
    ax4.set_ylabel("Probability Density", fontsize=10, color='#A0AEC0')
    ax4.grid(color='#2D3748', linestyle='--', alpha=0.5)
    ax4.legend(facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0', fontsize=9)

    plt.tight_layout()
    chart_path = PROJECT_ROOT / "research" / "gbpjpy_4_5atr_swing_distribution.png"
    plt.savefig(chart_path, dpi=150)
    plt.close()
    print(f"\nSaved distribution chart to: {chart_path}")

    # Copy to brain artifact directory
    brain_chart = Path(r"C:\Users\amitr\.gemini\antigravity\brain\5b4b00c0-014c-4ad8-bb8b-8c932deddc0a\gbpjpy_4_5atr_swing_distribution.png")
    shutil.copyfile(chart_path, brain_chart)
    print(f"Copied distribution chart to brain artifact: {brain_chart}")

    # Save summary csv
    csv_path = PROJECT_ROOT / "research" / "gbpjpy_swings_summary.csv"
    tdf.to_csv(csv_path, index=False)
    print(f"Saved swings summary to: {csv_path}")

if __name__ == "__main__":
    run_gbpjpy_swing_audit()
