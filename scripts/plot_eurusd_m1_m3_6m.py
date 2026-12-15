"""
Generate publication-grade 6-month plot of EUR/USD Price vs. Model 1 and Model 3 Values.
Saves high-res PNG to artifact directory for inline display.
"""

import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch
import pandas as pd
import numpy as np
import MetaTrader5 as mt5

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.simulation_engine import compute_ml_probabilities, compute_model3_probabilities

ARTIFACT_DIR = Path(r"C:\Users\amitr\.gemini\antigravity\brain\5b4b00c0-014c-4ad8-bb8b-8c932deddc0a")
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_IMG = ARTIFACT_DIR / "eurusd_m1_m3_6month_plot.png"

def insert_gap_nans(df_in: pd.DataFrame, max_gap_hours: float = 2.0) -> pd.DataFrame:
    """Inserts a NaN row whenever time gap > max_gap_hours to cleanly break weekend lines in matplotlib."""
    gaps = df_in["time"].diff() > pd.Timedelta(hours=max_gap_hours)
    gap_indices = df_in.index[gaps].tolist()
    if not gap_indices:
        return df_in
    nan_rows = []
    for idx in gap_indices:
        row = {col: np.nan for col in df_in.columns}
        row["time"] = df_in.loc[idx - 1, "time"] + pd.Timedelta(minutes=15)
        nan_rows.append((idx, row))
    
    chunks = []
    last_idx = 0
    for idx, row in nan_rows:
        chunks.append(df_in.iloc[last_idx:idx])
        chunks.append(pd.DataFrame([row]))
        last_idx = idx
    chunks.append(df_in.iloc[last_idx:])
    return pd.concat(chunks, ignore_index=True)

def load_data():
    df = pd.read_parquet(PROJECT_ROOT / "data" / "historical" / "EURUSD_M15.parquet")
    if "volume" not in df.columns and "tick_volume" in df.columns:
        df["volume"] = df["tick_volume"]

    if mt5.initialize():
        rates = mt5.copy_rates_from_pos("EURUSD", mt5.TIMEFRAME_M15, 0, 500)
        if rates is not None and len(rates) > 0:
            df_new = pd.DataFrame(rates)
            df_new["time"] = pd.to_datetime(df_new["time"], unit="s", utc=True)
            if "volume" not in df_new.columns and "tick_volume" in df_new.columns:
                df_new["volume"] = df_new["tick_volume"]
            comb = pd.concat([df, df_new], ignore_index=True)
            comb.drop_duplicates(subset=["time"], keep="last", inplace=True)
            comb.sort_values("time", inplace=True)
            comb.reset_index(drop=True, inplace=True)
            df = comb
        mt5.shutdown()

    end_dt = df["time"].max()
    start_dt = end_dt - pd.DateOffset(months=6)

    idx_start = df[df["time"] >= start_dt].index[0]
    warmup_idx = max(0, idx_start - 3000)
    df_eval = df.iloc[warmup_idx:].copy().reset_index(drop=True)

    print("Computing causal Model 1 probabilities...")
    df_eval["p_m1"] = compute_ml_probabilities(df_eval, "EURUSD", timeframe="M15")

    print("Computing causal Model 3 probabilities...")
    df_eval["p_m3_bull"] = compute_model3_probabilities(df_eval, "EURUSD", direction=1, timeframe="M15")
    df_eval["p_m3_bear"] = compute_model3_probabilities(df_eval, "EURUSD", direction=-1, timeframe="M15")

    df_6m = df_eval[df_eval["time"] >= start_dt].copy().reset_index(drop=True)

    # Compute Moving Averages for Price
    df_6m["ema_50"] = df_6m["close"].ewm(span=50, adjust=False).mean()
    df_6m["ema_200"] = df_6m["close"].ewm(span=200, adjust=False).mean()

    # Compute Smoothed Macro Trend of P(M1) and P(M3) (24-hour = 96 bars EMA)
    df_6m["p_m1_smooth_24h"] = df_6m["p_m1"].ewm(span=96, adjust=False).mean()
    df_6m["p_m3_bull_smooth"] = df_6m["p_m3_bull"].ewm(span=96, adjust=False).mean()
    df_6m["p_m3_bear_smooth"] = df_6m["p_m3_bear"].ewm(span=96, adjust=False).mean()

    return df_6m

def plot_6month_charts(df: pd.DataFrame):
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(20, 14), dpi=180, facecolor="#0b0f19")

    # 4 Subplots: Price (6M), P(M1) (6M), P(M3) (6M), and Zoomed 2-Week Micro-Structure
    gs = fig.add_gridspec(4, 1, height_ratios=[2.5, 1.8, 1.8, 2.3], hspace=0.20)

    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    ax3 = fig.add_subplot(gs[2], sharex=ax1)
    ax4 = fig.add_subplot(gs[3])

    for ax in [ax1, ax2, ax3, ax4]:
        ax.set_facecolor("#111827")
        ax.grid(True, linestyle="--", alpha=0.22, color="#475569")
        ax.tick_params(colors="#94a3b8", labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#334155")

    # Clean gaps for 6-month continuous curves
    df_plot = insert_gap_nans(df, max_gap_hours=2.0)
    times = df_plot["time"]
    close = df_plot["close"]
    ema50 = df_plot["ema_50"]
    ema200 = df_plot["ema_200"]

    # -------------------------------------------------------------
    # PANEL 1: EUR/USD Pair Price & Institutional Trend (6 Months)
    # -------------------------------------------------------------
    ax1.plot(times, close, color="#f8fafc", linewidth=1.2, label="EUR/USD M15 Close", zorder=3)
    ax1.plot(times, ema50, color="#38bdf8", linewidth=1.1, alpha=0.85, label="50 EMA (Intraday Trend)", zorder=2)
    ax1.plot(times, ema200, color="#fbbf24", linewidth=1.3, alpha=0.9, label="200 EMA (Macro Baseline)", zorder=2)

    # Shading based on 24h P(M1) Regime
    ax1.fill_between(times, close.min()*0.999, close.max()*1.001,
                     where=(df_plot["p_m1_smooth_24h"] >= 0.52),
                     color="#10b981", alpha=0.08, transform=ax1.get_xaxis_transform(),
                     label="Bullish Momentum Regime (24h M1 >= 0.52)")
    ax1.fill_between(times, close.min()*0.999, close.max()*1.001,
                     where=(df_plot["p_m1_smooth_24h"] <= 0.48),
                     color="#ef4444", alpha=0.08, transform=ax1.get_xaxis_transform(),
                     label="Bearish Momentum Regime (24h M1 <= 0.48)")

    # Key Price Annotations
    valid_close = df["close"].dropna()
    max_idx = valid_close.idxmax()
    min_idx = valid_close.idxmin()
    ax1.annotate(f"6-Month High: {df['close'].iloc[max_idx]:.5f}\n({df['time'].iloc[max_idx].strftime('%b %d')})",
                 xy=(df["time"].iloc[max_idx], df["close"].iloc[max_idx]),
                 xytext=(df["time"].iloc[max_idx] - pd.Timedelta(days=22), df["close"].iloc[max_idx] + 0.0035),
                 arrowprops=dict(facecolor="#38bdf8", shrink=0.05, width=1, headwidth=5),
                 color="#e0f2fe", fontsize=8.5, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.3", fc="#0369a1", ec="#38bdf8", alpha=0.85))

    ax1.annotate(f"6-Month Low: {df['close'].iloc[min_idx]:.5f}\n({df['time'].iloc[min_idx].strftime('%b %d')})",
                 xy=(df["time"].iloc[min_idx], df["close"].iloc[min_idx]),
                 xytext=(df["time"].iloc[min_idx] - pd.Timedelta(days=22), df["close"].iloc[min_idx] - 0.0065),
                 arrowprops=dict(facecolor="#f87171", shrink=0.05, width=1, headwidth=5),
                 color="#fee2e2", fontsize=8.5, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.3", fc="#991b1b", ec="#f87171", alpha=0.85))

    ax1.set_title("EUR/USD 6-Month Institutional Price & Alpha Decomposition (April 2026 – October 2026)",
                  fontsize=14, fontweight="bold", color="#f8fafc", pad=12)
    ax1.set_ylabel("Exchange Rate", color="#94a3b8", fontsize=10, fontweight="bold")
    ax1.legend(loc="upper right", framealpha=0.85, facecolor="#1e293b", edgecolor="#334155", fontsize=8)
    ax1.set_ylim(valid_close.min() - 0.003, valid_close.max() + 0.007)

    # -------------------------------------------------------------
    # PANEL 2: Model 1 (P_M1) Directional Momentum Alpha
    # -------------------------------------------------------------
    p_m1 = df_plot["p_m1"]
    p_m1_smooth = df_plot["p_m1_smooth_24h"]

    ax2.plot(times, p_m1, color="#64748b", linewidth=0.35, alpha=0.35, label="Raw M15 P(M1)")
    ax2.plot(times, p_m1_smooth, color="#fbbf24", linewidth=1.5, label="24h Rolling Conviction EMA(96)", zorder=3)

    # Thresholds
    ax2.axhline(0.50, color="#94a3b8", linestyle="--", linewidth=0.8, alpha=0.6, label="Neutral Line (0.50)")
    ax2.axhline(0.55, color="#10b981", linestyle=":", linewidth=1.0, alpha=0.85, label="Bullish Conviction Trigger (>=0.55)")
    ax2.axhline(0.45, color="#ef4444", linestyle=":", linewidth=1.0, alpha=0.85, label="Bearish Conviction Trigger (<=0.45)")

    # Fills
    ax2.fill_between(times, 0.55, 1.0, where=(p_m1_smooth >= 0.55), color="#10b981", alpha=0.25)
    ax2.fill_between(times, 0.0, 0.45, where=(p_m1_smooth <= 0.45), color="#ef4444", alpha=0.25)

    ax2.set_ylabel("P(M1) Momentum", color="#94a3b8", fontsize=10, fontweight="bold")
    ax2.set_ylim(0.05, 0.95)
    ax2.legend(loc="upper right", framealpha=0.85, facecolor="#1e293b", edgecolor="#334155", fontsize=8, ncol=5)

    # -------------------------------------------------------------
    # PANEL 3: Model 3 (P_M3) Cross-Asset Macro Gate
    # -------------------------------------------------------------
    p_m3_bull_s = df_plot["p_m3_bull_smooth"]
    p_m3_bear_s = df_plot["p_m3_bear_smooth"]

    ax3.plot(times, p_m3_bull_s, color="#34d399", linewidth=1.3, label="Bullish Macro Gate P(M3|Buy)", zorder=3)
    ax3.plot(times, p_m3_bear_s, color="#f87171", linewidth=1.3, label="Bearish Macro Gate P(M3|Sell)", zorder=3)
    ax3.axhline(0.40, color="#dc2626", linestyle="-.", linewidth=1.1, alpha=0.9, label="Production Macro Gate Cutoff (0.40)")

    # Fill macro edge
    ax3.fill_between(times, p_m3_bull_s, p_m3_bear_s, where=(p_m3_bull_s > p_m3_bear_s),
                     color="#10b981", alpha=0.12, label="Macro Confluence Favors Longs")
    ax3.fill_between(times, p_m3_bull_s, p_m3_bear_s, where=(p_m3_bear_s > p_m3_bull_s),
                     color="#ef4444", alpha=0.12, label="Macro Confluence Favors Shorts")

    ax3.set_ylabel("P(M3) Macro Gate", color="#94a3b8", fontsize=10, fontweight="bold")
    ax3.set_ylim(0.35, 0.95)
    ax3.legend(loc="upper right", framealpha=0.85, facecolor="#1e293b", edgecolor="#334155", fontsize=8, ncol=5)

    # Format 6-Month X-Axis
    ax3.xaxis.set_major_locator(mdates.MonthLocator())
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.setp(ax1.get_xticklabels(), visible=False)
    plt.setp(ax2.get_xticklabels(), visible=False)

    # -------------------------------------------------------------
    # PANEL 4: Intraday Microstructure Deep Dive (Last 14 Trading Days)
    # -------------------------------------------------------------
    zoom_raw = df.tail(96 * 14).copy().reset_index(drop=True)
    zoom_plot = insert_gap_nans(zoom_raw, max_gap_hours=2.0)
    z_times = zoom_plot["time"]
    z_close = zoom_plot["close"]
    z_ema50 = zoom_plot["ema_50"]
    z_m1 = zoom_plot["p_m1"]
    z_m3_act = np.where(z_m1 >= 0.50, zoom_plot["p_m3_bull"], zoom_plot["p_m3_bear"])

    # Twin axis for Panel 4
    ax4_m1 = ax4.twinx()
    ax4_m1.set_facecolor("#111827")
    ax4.set_zorder(ax4_m1.get_zorder() + 1)
    ax4.patch.set_visible(False)

    ax4.plot(z_times, z_close, color="#f8fafc", linewidth=1.5, label="EUR/USD Price (M15)", zorder=5)
    ax4.plot(z_times, z_ema50, color="#38bdf8", linestyle="--", linewidth=1.1, alpha=0.8, label="50 EMA", zorder=4)

    # Overlay M1 & M3 on twin axis
    ax4_m1.plot(z_times, z_m1, color="#fbbf24", linewidth=1.1, alpha=0.85, label="P(M1) Momentum", zorder=2)
    ax4_m1.plot(z_times, z_m3_act, color="#a78bfa", linewidth=1.0, linestyle=":", alpha=0.75, label="Active P(M3) Gate", zorder=2)
    ax4_m1.axhline(0.50, color="#94a3b8", linestyle="--", linewidth=0.7, alpha=0.5)
    ax4_m1.axhline(0.55, color="#10b981", linestyle=":", linewidth=0.8, alpha=0.7)
    ax4_m1.axhline(0.45, color="#ef4444", linestyle=":", linewidth=0.8, alpha=0.7)

    # Plot Entry Initiations (First bar of state transition)
    bull_cond = (zoom_raw["p_m1"] >= 0.55) & (zoom_raw["p_m3_bull"] >= 0.40)
    bear_cond = (zoom_raw["p_m1"] <= 0.45) & (zoom_raw["p_m3_bear"] >= 0.40)
    bull_entries = zoom_raw[bull_cond & (~bull_cond.shift(1, fill_value=False))]
    bear_entries = zoom_raw[bear_cond & (~bear_cond.shift(1, fill_value=False))]

    ax4.scatter(bull_entries["time"], bull_entries["close"], marker="^", color="#10b981", edgecolor="#064e3b", s=45, zorder=6, label="Bullish Trigger Initiation (P(M1)>=0.55 & M3>=0.40)")
    ax4.scatter(bear_entries["time"], bear_entries["close"], marker="v", color="#ef4444", edgecolor="#7f1d1d", s=45, zorder=6, label="Bearish Trigger Initiation (P(M1)<=0.45 & M3>=0.40)")

    ax4.set_title("Intraday Precision Deep Dive: Last 14 Trading Days (Price vs. Bar-by-Bar Alpha Signals)",
                  fontsize=12, fontweight="bold", color="#f8fafc", pad=10)
    ax4.set_ylabel("EUR/USD Price", color="#f8fafc", fontsize=9, fontweight="bold")
    ax4_m1.set_ylabel("Probability P(M1) & P(M3)", color="#fbbf24", fontsize=9, fontweight="bold")
    ax4_m1.tick_params(colors="#fbbf24", labelsize=8)
    ax4_m1.set_ylim(0.0, 1.0)
    ax4_m1.grid(False)

    ax4.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax4.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))

    # Combined legend for panel 4
    handles1, labels1 = ax4.get_legend_handles_labels()
    handles2, labels2 = ax4_m1.get_legend_handles_labels()
    ax4.legend(handles1 + handles2, labels1 + labels2, loc="upper right", framealpha=0.85, facecolor="#1e293b", edgecolor="#334155", fontsize=7.5, ncol=6)

    fig.subplots_adjust(left=0.06, right=0.94, top=0.95, bottom=0.05)
    plt.savefig(OUTPUT_IMG, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Master plot successfully generated and saved to: {OUTPUT_IMG}")

if __name__ == "__main__":
    df_6m = load_data()
    plot_6month_charts(df_6m)
