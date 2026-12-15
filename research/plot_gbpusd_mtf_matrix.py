"""
GBP/USD MTF Bull-Bear-Bull-M15 Matrix Visualization
===================================================
Generates a high-resolution 4-panel diagnostic chart of the
D1-H4-H1 Multi-Timeframe State Matrix when M15 turns in favor of the trade.
"""

import sys
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PLOT = PROJECT_ROOT / "research" / "gbpusd_mtf_bull_bear_matrix.png"
ARTIFACT_DIR = Path("C:/Users/amitr/.gemini/antigravity/brain/5b4b00c0-014c-4ad8-bb8b-8c932deddc0a")

def plot_mtf_matrix():
    states = [
        "BULL_BEAR_BEAR\n(Deep D1 Dip)",
        "BULL_BULL_BEAR\n(H1 Dip / Combo 2)",
        "BEAR_BEAR_BEAR\n(Full Bear Trend)",
        "BEAR_BULL_BULL\n(Exhaustion Pullback)",
        "BULL_BEAR_BULL\n('Bull-Bear-Bull-M15')",
        "BEAR_BEAR_BULL\n(Bear Trend H1 Dip)",
        "BEAR_BULL_BEAR\n(Counter Mixed)",
        "BULL_BULL_BULL\n(Full Bull Trend)"
    ]

    # Metrics from 2026 OOS
    pfs_oos = [3.76, 3.50, 3.56, 4.90, 2.36, 3.07, 5.37, 1.79]
    wrs_oos = [62.7, 60.0, 63.6, 69.2, 48.6, 60.0, 63.6, 44.1]
    nets_oos = [6674.78, 4294.28, 2827.84, 1558.25, 2518.74, 1243.19, 1395.36, 2261.83]
    trades_oos = [75, 45, 33, 13, 37, 15, 11, 59]

    # 1-Year Total Metrics
    pfs_1y = [3.16, 2.99, 4.10, 2.42, 1.92, 2.05, 1.83, 1.46]
    wrs_1y = [58.4, 57.1, 66.7, 57.6, 44.7, 48.1, 47.6, 40.2]
    nets_1y = [6979.02, 4612.89, 5314.39, 1993.81, 2265.26, 1292.55, 845.37, 2035.88]

    fig, axes = plt.subplots(2, 2, figsize=(18, 12), dpi=150)
    plt.subplots_adjust(hspace=0.35, wspace=0.22)

    # 1. Profit Factor Comparison
    ax1 = axes[0, 0]
    y_pos = np.arange(len(states))
    b_height = 0.38
    b1 = ax1.barh(y_pos - b_height/2, pfs_1y, height=b_height, color="#3b82f6", label="1-Year Total PF", edgecolor="black", alpha=0.85)
    b2 = ax1.barh(y_pos + b_height/2, pfs_oos, height=b_height, color="#10b981", label="2026 Pure OOS PF", edgecolor="black", alpha=0.85)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(states, fontsize=9, fontweight="bold")
    ax1.axvline(2.0, color="#f59e0b", linestyle="--", lw=1.2, label="Elite Baseline (PF >= 2.0)")
    ax1.set_title("Panel 1: Profit Factor by HTF State (When M15 Turns in Favor)", fontsize=12, fontweight="bold", pad=10)
    ax1.set_xlabel("Profit Factor", fontsize=10)
    ax1.grid(True, linestyle=":", alpha=0.6, axis="x")
    ax1.legend(loc="lower right", frameon=True, fontsize=9)

    # 2. Win Rate (%) Comparison
    ax2 = axes[0, 1]
    b3 = ax2.barh(y_pos - b_height/2, wrs_1y, height=b_height, color="#6366f1", label="1-Year Total WR (%)", edgecolor="black", alpha=0.85)
    b4 = ax2.barh(y_pos + b_height/2, wrs_oos, height=b_height, color="#ec4899", label="2026 Pure OOS WR (%)", edgecolor="black", alpha=0.85)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(states, fontsize=9, fontweight="bold")
    ax2.axvline(50.0, color="#6b7280", linestyle="--", lw=1.2, label="50% Win Rate Breakeven")
    ax2.set_title("Panel 2: Win Rate (%) by HTF State (When M15 Turns in Favor)", fontsize=12, fontweight="bold", pad=10)
    ax2.set_xlabel("Win Rate (%)", fontsize=10)
    ax2.grid(True, linestyle=":", alpha=0.6, axis="x")
    ax2.legend(loc="lower right", frameon=True, fontsize=9)

    # 3. 2026 OOS Net PnL ($USD)
    ax3 = axes[1, 0]
    colors = ["#10b981", "#10b981", "#059669", "#34d399", "#3b82f6", "#60a5fa", "#818cf8", "#9ca3af"]
    b5 = ax3.barh(y_pos, nets_oos, height=0.55, color=colors, edgecolor="black", alpha=0.85)
    for i, bar in enumerate(b5):
        w = bar.get_width()
        ax3.annotate(f"+${w:,.0f} ({trades_oos[i]} tr)", xy=(w, bar.get_y() + bar.get_height() / 2),
                     xytext=(5, 0), textcoords="offset points", ha="left", va="center", fontsize=8, fontweight="bold")
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(states, fontsize=9, fontweight="bold")
    ax3.set_title("Panel 3: 2026 Pure Out-of-Sample Net Dollar Alpha ($USD)", fontsize=12, fontweight="bold", pad=10)
    ax3.set_xlabel("Net PnL ($USD)", fontsize=10)
    ax3.grid(True, linestyle=":", alpha=0.6, axis="x")

    # 4. Pullback Depth Matrix & Strategic Hierarchy
    ax4 = axes[1, 1]
    ax4.axis("off")
    table_data = [
        ["State Hierarchy", "D1", "H4", "H1", "M15 Turn", "OOS PF", "OOS WR", "OOS Net ($)"],
        ["Deep Daily Dip", "BULL", "BEAR", "BEAR", "-> BULL", "3.76", "62.7%", "+$6,674.78 [ELITE]"],
        ["Combo 2 (H1 Dip)", "BULL", "BULL", "BEAR", "-> BULL", "3.50", "60.0%", "+$4,294.28 [STRONG]"],
        ["Full Bear Alignment", "BEAR", "BEAR", "BEAR", "-> BEAR", "3.56", "63.6%", "+$2,827.84 [STRONG]"],
        ["Bull-Bear-Bull-M15", "BULL", "BEAR", "BULL", "-> BULL", "2.36", "48.6%", "+$2,518.74 [TARGET]"],
        ["Daily Bear Exhaustion", "BEAR", "BULL", "BULL", "-> BEAR", "4.90", "69.2%", "+$1,558.25 [HIGH WR]"],
        ["Bear Trend H1 Dip", "BEAR", "BEAR", "BULL", "-> BEAR", "3.07", "60.0%", "+$1,243.19 [STRONG]"],
        ["Counter Mixed Dip", "BEAR", "BULL", "BEAR", "-> BEAR", "5.37", "63.6%", "+$1,395.36"],
        ["Full Bull Trend Dip", "BULL", "BULL", "BULL", "-> BULL", "1.79", "44.1%", "+$2,261.83"]
    ]
    t = ax4.table(cellText=table_data, loc="center", cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(8.5)
    t.scale(1.15, 1.8)
    for k, cell in t.get_celld().items():
        if k[0] == 0:
            cell.set_facecolor("#1e293b")
            cell.set_text_props(color="white", fontweight="bold")
        elif k[0] in [1, 2, 4]:
            cell.set_facecolor("#f0fdf4")
            cell.set_text_props(fontweight="bold")
    ax4.set_title("Panel 4: Multi-Timeframe Pullback Hierarchy & Performance Summary", fontsize=12, fontweight="bold", pad=10)

    plt.suptitle("GBP/USD Multi-Timeframe State Transition Matrix: Entering When M15 Turns in Favor", fontsize=15, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    plt.savefig(OUTPUT_PLOT)
    plt.close()
    print(f"✅ Saved MTF matrix plot to: {OUTPUT_PLOT}")

    if ARTIFACT_DIR.exists():
        art_dest = ARTIFACT_DIR / OUTPUT_PLOT.name
        shutil.copy(OUTPUT_PLOT, art_dest)
        print(f"✅ Copied chart to artifact directory: {art_dest}")

if __name__ == "__main__":
    plot_mtf_matrix()
