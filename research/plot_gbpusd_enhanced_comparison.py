"""
GBP/USD Enhanced vs Baseline Visualization Generator
===================================================
Plots 4-panel comparison:
1. Cumulative Equity Curve (Baseline vs Enhanced) with OOS Split
2. Strategy Win Rates & Profit Factors
3. SM1 Swing Alpha Bull/Bear Overlays Impact
4. Monthly / Period Alpha Breakdown
"""

import sys
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = Path("C:/Users/amitr/.gemini/antigravity/brain/5b4b00c0-014c-4ad8-bb8b-8c932deddc0a")
OUTPUT_PLOT = PROJECT_ROOT / "research" / "gbpusd_enhanced_vs_baseline_equity.png"

def plot_comparison():
    df_base = pd.read_csv(PROJECT_ROOT / "research" / "gbpusd_1year_forensic_trades.csv")
    df_enh = pd.read_csv(PROJECT_ROOT / "research" / "gbpusd_enhanced_1year_trades.csv")

    df_base["exit_time"] = pd.to_datetime(df_base["exit_time"], utc=True)
    df_enh["exit_time"] = pd.to_datetime(df_enh["exit_time"], utc=True)

    df_base.sort_values("exit_time", inplace=True)
    df_enh.sort_values("exit_time", inplace=True)

    df_base["equity"] = 10000.0 + df_base["pnl_dollar"].cumsum()
    df_enh["equity"] = 10000.0 + df_enh["pnl_dollar"].cumsum()

    fig, axes = plt.subplots(2, 2, figsize=(18, 12), dpi=150)
    plt.subplots_adjust(hspace=0.32, wspace=0.22)

    # 1. Equity Curves
    ax1 = axes[0, 0]
    ax1.plot(df_base["exit_time"], df_base["equity"], color="#ef4444", lw=1.8, linestyle="--", label=f"Baseline Portfolio (Final: ${df_base['equity'].iloc[-1]:,.2f} | PF 2.98)")
    ax1.plot(df_enh["exit_time"], df_enh["equity"], color="#10b981", lw=2.4, label=f"Enhanced Portfolio (Final: ${df_enh['equity'].iloc[-1]:,.2f} | PF 2.95)")
    ax1.axhline(10000, color="#6b7280", linestyle=":", lw=1.2)
    ax1.axvline(pd.Timestamp("2026-01-01", tz="UTC"), color="#f59e0b", linestyle="-.", lw=1.8, label="100% Blind OOS Split (2026-01-01)")
    ax1.set_title("Panel 1: GBP/USD 1-Year Cumulative Equity ($10,000 Starting)", fontsize=12, fontweight="bold", pad=10)
    ax1.set_ylabel("Account Equity ($USD)", fontsize=10)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper left", frameon=True, fontsize=9)

    # 2. Performance Metrics by Period
    ax2 = axes[0, 1]
    categories = ["1-Year Total\nWin Rate (%)", "1-Year Total\nProfit Factor", "2026 OOS\nWin Rate (%)", "2026 OOS\nProfit Factor"]
    base_vals = [68.3, 2.98, 65.4, 2.72]
    enh_vals = [68.6, 2.95, 65.9, 2.77]
    x = np.arange(len(categories))
    w_bar = 0.35
    b1 = ax2.bar(x - w_bar/2, base_vals, width=w_bar, color="#ef4444", label="Baseline", edgecolor="black", alpha=0.85)
    b2 = ax2.bar(x + w_bar/2, enh_vals, width=w_bar, color="#10b981", label="Enhanced", edgecolor="black", alpha=0.85)
    for bar in b1:
        ax2.annotate(f"{bar.get_height():.2f}", xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold")
    for bar in b2:
        ax2.annotate(f"{bar.get_height():.2f}", xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(categories, fontsize=9)
    ax2.set_title("Panel 2: Portfolio Robustness & OOS Efficiency", fontsize=12, fontweight="bold", pad=10)
    ax2.grid(True, linestyle=":", alpha=0.6, axis="y")
    ax2.legend(loc="upper left", frameon=True, fontsize=9)

    # 3. SM1 Swing Alpha Bull/Bear Overlay Impact
    ax3 = axes[1, 0]
    sm_modes = ["Baseline\n(H1 Overlay)", "H4 Trend\nAligned", "H1 Strict\n(>=0.55)", "D1 Counter-Trend\nExhaustion Fade"]
    sm_pfs = [1.02, 0.91, 1.10, 1.99]
    sm_wrs = [33.3, 31.6, 35.0, 47.1]
    x_sm = np.arange(len(sm_modes))
    b_sm = ax3.bar(x_sm, sm_pfs, width=0.45, color=["#6b7280", "#ef4444", "#3b82f6", "#10b981"], edgecolor="black", alpha=0.85)
    ax3.axhline(1.0, color="#ef4444", linestyle="--", lw=1.2, label="Breakeven Threshold (PF = 1.0)")
    for i, bar in enumerate(b_sm):
        ax3.annotate(f"PF {bar.get_height():.2f}\n({sm_wrs[i]:.1f}% WR)", xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                     xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax3.set_xticks(x_sm)
    ax3.set_xticklabels(sm_modes, fontsize=9)
    ax3.set_title("Panel 3: SM1 Swing Alpha 2026 OOS Profit Factor by Overlay", fontsize=12, fontweight="bold", pad=10)
    ax3.set_ylabel("Out-of-Sample Profit Factor", fontsize=10)
    ax3.grid(True, linestyle=":", alpha=0.6, axis="y")
    ax3.legend(loc="upper left", frameon=True, fontsize=9)

    # 4. Net Alpha Breakdown by Strategy Engine ($USD)
    ax4 = axes[1, 1]
    strats = ["M15_SNIPER_PULLBACK", "M1_M3_MOMENTUM", "SM1_SWING_ALPHA"]
    base_net = [7095.77, 26669.21, 253.41]
    enh_net = [7095.77, 28996.92, 835.88]
    x_st = np.arange(len(strats))
    b_st1 = ax4.bar(x_st - w_bar/2, base_net, width=w_bar, color="#ef4444", label="Baseline Net PnL", edgecolor="black", alpha=0.85)
    b_st2 = ax4.bar(x_st + w_bar/2, enh_net, width=w_bar, color="#10b981", label="Enhanced Net PnL", edgecolor="black", alpha=0.85)
    for bar in b_st1:
        ax4.annotate(f"${bar.get_height():,.0f}", xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold")
    for bar in b_st2:
        ax4.annotate(f"${bar.get_height():,.0f}", xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax4.set_xticks(x_st)
    ax4.set_xticklabels(["M15 Sniper\n(Split Entry)", "M1+M3 Momentum\n(2-Tier Alpha Exit)", "SM1 Swing Alpha\n(D1 Exhaustion)"], fontsize=9)
    ax4.set_title("Panel 4: Net Dollar Alpha by Strategy Engine", fontsize=12, fontweight="bold", pad=10)
    ax4.set_ylabel("Net PnL ($USD)", fontsize=10)
    ax4.grid(True, linestyle=":", alpha=0.6, axis="y")
    ax4.legend(loc="upper left", frameon=True, fontsize=9)

    plt.suptitle("GBP/USD Enhanced Architecture Deployment vs Baseline Benchmark", fontsize=15, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    plt.savefig(OUTPUT_PLOT)
    plt.close()
    print(f"✅ Saved comparison plot to: {OUTPUT_PLOT}")

    if ARTIFACT_DIR.exists():
        art_dest = ARTIFACT_DIR / OUTPUT_PLOT.name
        shutil.copy(OUTPUT_PLOT, art_dest)
        print(f"✅ Copied chart to artifact directory: {art_dest}")

if __name__ == "__main__":
    plot_comparison()
