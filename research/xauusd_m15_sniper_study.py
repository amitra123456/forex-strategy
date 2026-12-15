"""
XAU/USD M15 Sniper Pullback Engine: Entry Optimization & M1/M3 Overlay Study
=============================================================================
Evaluates:
  1. Entry Modes:
     - Pure Market (100% at trigger close)
     - Option 4 Split Entry: 50% Market / 50% Limit Pullback (-15p, -20p, -25p)
  2. M1 Momentum & M3 Unified Macro Overlays:
     - Baseline (No overlay)
     - M1 Directional Match (P >= 0.38, 0.45, 0.50)
     - M3 Unified Macro Gate (P >= 0.35, 0.40, 0.45)
     - Combos of M1 + M3
  3. Metrics:
     - 4-Year Full History & 1-Year Holdout (Last 365 Days)
     - Trades, Win Rate %, Profit Factor, Net R, Net Pips, Max DD (R), Expectancy
=============================================================================
"""

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def run_study():
    print("\n" + "=" * 80)
    print("XAU/USD M15 SNIPER PULLBACK ENGINE: OPTIMIZATION & OVERLAYS STUDY")
    print("=" * 80)

    parquet_path = PROJECT_ROOT / "data" / "processed" / "xauusd_unified_features.parquet"
    df = pd.read_parquet(parquet_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    print(f"Loaded dataset: {len(df):,} bars ({df['time'].iloc[0]} to {df['time'].iloc[-1]})")

    # MTF State strings
    d1_s = np.where(df["p_d1"] >= 0.50, "BULL", "BEAR")
    h4_s = np.where(df["p_h4"] >= 0.50, "BULL", "BEAR")
    h1_s = np.where(df["p_h1"] >= 0.50, "BULL", "BEAR")
    m15_s = np.where(df["p_m15"] >= 0.50, "BULL", "BEAR")
    df["mtf_state"] = [f"{d}_{h4}_{h1}_{m}" for d, h4, h1, m in zip(d1_s, h4_s, h1_s, m15_s)]
    df["prev_mtf_state"] = df["mtf_state"].shift(1)

    # Trigger Detection
    # Combo 1 Long: D1=BULL, H4=BULL, H1=BEAR, prev_M15=BEAR -> cur_M15=BULL
    c1_long = (d1_s == "BULL") & (h4_s == "BULL") & (h1_s == "BEAR") & (df["p_m15"].shift(1) < 0.50) & (df["p_m15"] >= 0.50)
    # Combo 2 Long: D1=BULL, H4=BEAR, H1=BEAR, prev_M15=BEAR -> cur_M15=BULL
    c2_long = (d1_s == "BULL") & (h4_s == "BEAR") & (h1_s == "BEAR") & (df["p_m15"].shift(1) < 0.50) & (df["p_m15"] >= 0.50)

    # Combo 1 Short: D1=BEAR, H4=BEAR, H1=BULL, prev_M15=BULL -> cur_M15=BEAR
    c1_short = (d1_s == "BEAR") & (h4_s == "BEAR") & (h1_s == "BULL") & (df["p_m15"].shift(1) >= 0.50) & (df["p_m15"] < 0.50)
    # Combo 2 Short: D1=BEAR, H4=BULL, H1=BULL, prev_M15=BULL -> cur_M15=BEAR
    c2_short = (d1_s == "BEAR") & (h4_s == "BULL") & (h1_s == "BULL") & (df["p_m15"].shift(1) >= 0.50) & (df["p_m15"] < 0.50)

    df["raw_sniper_long"] = c1_long | c2_long
    df["raw_sniper_short"] = c1_short | c2_short

    # Operational Session Window (06:00 - 18:00 UTC)
    hours = df["time"].dt.hour
    session_valid = (hours >= 6) & (hours <= 18)
    df["sniper_long"] = df["raw_sniper_long"] & session_valid
    df["sniper_short"] = df["raw_sniper_short"] & session_valid

    print(f"Raw Triggers: Long={df['sniper_long'].sum():,} | Short={df['sniper_short'].sum():,}")

    # Holdout mask: Last 365 Days
    one_year_cutoff = df["time"].iloc[-1] - pd.Timedelta(days=365)
    is_1y = (df["time"] >= one_year_cutoff).values

    closes = df["close"].values
    highs = df["high"].values
    lows = df["low"].values
    atrs = df["atr_15"].values
    n = len(df)

    p_m1_up = df["p_m1_up"].values
    p_m1_dn = df["p_m1_dn"].values
    p_m3 = df["p_m3"].values
    sig_long = df["sniper_long"].values
    sig_short = df["sniper_short"].values

    # Pre-simulate trade outcomes per trigger index
    # We test Option 4 Split Entry:
    # Tranche 1: Market Order (1.0% Risk) @ p0. Fixed SL = 50.0 pips ($5.00), TP = 150.0 pips ($15.00) (1:3 R:R)
    # Tranche 2: Limit Order (1.0% Risk) @ p0 - offset_pips. SL unified to Market SL (50 - offset), TP unified (150 + offset)
    # Max hold = 80 bars (20 hours). Limit wait = 16 bars (4 hours). Runaway cancel = 40.0 pips ($4.00)

    def simulate_sniper_trades(offset_pips=20.0, sl_pips=50.0, tp_pips=150.0,
                               m1_thr=0.0, m3_thr=0.0):
        offset_dist = offset_pips * 0.10 # $0.10 per pip on Gold
        sl_dist_mkt = sl_pips * 0.10
        tp_dist_mkt = tp_pips * 0.10
        sl_dist_lmt = sl_dist_mkt - offset_dist
        tp_dist_lmt = tp_dist_mkt + offset_dist

        trades = []
        i = 0
        while i < n - 85:
            is_l = sig_long[i]
            is_s = sig_short[i]

            if not (is_l or is_s):
                i += 1
                continue

            # Overlay Filters
            if is_l:
                if m1_thr > 0.0 and p_m1_up[i] < m1_thr:
                    i += 1
                    continue
                if m3_thr > 0.0 and p_m3[i] < m3_thr:
                    i += 1
                    continue
                side = 1
            else:
                if m1_thr > 0.0 and p_m1_dn[i] < m1_thr:
                    i += 1
                    continue
                if m3_thr > 0.0 and p_m3[i] < m3_thr:
                    i += 1
                    continue
                side = -1

            p0 = closes[i]
            t_entry = df["time"].iloc[i]
            in_1y = is_1y[i]

            # Market Order Simulation (Tranche 1)
            # Long: SL = p0 - sl_dist_mkt, TP = p0 + tp_dist_mkt
            # Short: SL = p0 + sl_dist_mkt, TP = p0 - tp_dist_mkt
            mkt_sl = p0 - sl_dist_mkt if side == 1 else p0 + sl_dist_mkt
            mkt_tp = p0 + tp_dist_mkt if side == 1 else p0 - tp_dist_mkt
            mkt_pnl_r = 0.0
            mkt_exit_bar = 80

            for b in range(1, 81):
                cur_h = highs[i + b]
                cur_l = lows[i + b]
                if side == 1:
                    if cur_h >= mkt_tp:
                        mkt_pnl_r = tp_dist_mkt / sl_dist_mkt # +3.0 R
                        mkt_exit_bar = b
                        break
                    elif cur_l <= mkt_sl:
                        mkt_pnl_r = -1.0 # -1.0 R
                        mkt_exit_bar = b
                        break
                else:
                    if cur_l <= mkt_tp:
                        mkt_pnl_r = tp_dist_mkt / sl_dist_mkt
                        mkt_exit_bar = b
                        break
                    elif cur_h >= mkt_sl:
                        mkt_pnl_r = -1.0
                        mkt_exit_bar = b
                        break
            if mkt_pnl_r == 0.0:
                p_end = closes[i + 80]
                diff = (p_end - p0) * side
                mkt_pnl_r = diff / sl_dist_mkt

            # Limit Order Simulation (Tranche 2)
            lmt_price = p0 - offset_dist if side == 1 else p0 + offset_dist
            lmt_filled = False
            lmt_fill_bar = None

            for b in range(1, 17):
                cur_h = highs[i + b]
                cur_l = lows[i + b]
                # Check Runaway cancel (+40 pips)
                runaway = (cur_h - p0 >= 4.0) if side == 1 else (p0 - cur_l >= 4.0)
                if runaway:
                    break
                # Check Fill
                filled = (cur_l <= lmt_price) if side == 1 else (cur_h >= lmt_price)
                if filled:
                    lmt_filled = True
                    lmt_fill_bar = b
                    break

            lmt_pnl_r = 0.0
            if lmt_filled:
                for b in range(lmt_fill_bar + 1, 81):
                    cur_h = highs[i + b]
                    cur_l = lows[i + b]
                    if side == 1:
                        if cur_h >= mkt_tp:
                            lmt_pnl_r = tp_dist_lmt / sl_dist_lmt
                            break
                        elif cur_l <= mkt_sl:
                            lmt_pnl_r = -1.0
                            break
                    else:
                        if cur_l <= mkt_tp:
                            lmt_pnl_r = tp_dist_lmt / sl_dist_lmt
                            break
                        elif cur_h >= mkt_sl:
                            lmt_pnl_r = -1.0
                            break
                if lmt_pnl_r == 0.0:
                    p_end = closes[i + 80]
                    diff = (p_end - lmt_price) * side
                    lmt_pnl_r = diff / sl_dist_lmt

            # Combined Setup (50% Market 1.0% + 50% Limit 1.0%)
            setup_pnl_r = mkt_pnl_r + (lmt_pnl_r if lmt_filled else 0.0)
            setup_pips = (mkt_pnl_r * sl_pips) + (lmt_pnl_r * sl_dist_lmt * 10.0 if lmt_filled else 0.0)

            trades.append({
                "time": t_entry,
                "side": "BUY" if side == 1 else "SELL",
                "in_1y": in_1y,
                "mkt_r": mkt_pnl_r,
                "lmt_filled": lmt_filled,
                "lmt_r": lmt_pnl_r,
                "total_r": setup_pnl_r,
                "pips": setup_pips,
                "win": setup_pnl_r > 0
            })

            # Advance by at least 16 bars to avoid spamming
            i += 16

        return pd.DataFrame(trades)

    # Benchmark Configurations
    configs = [
        {"name": "1. Baseline (Market Only 1.0%, No Overlay)", "offset": 0.0, "m1_thr": 0.0, "m3_thr": 0.0, "mkt_only": True},
        {"name": "2. Option 4 Split (-20p Offset, No Overlay)", "offset": 20.0, "m1_thr": 0.0, "m3_thr": 0.0, "mkt_only": False},
        {"name": "3. Option 4 + M1 Match (P >= 0.38)", "offset": 20.0, "m1_thr": 0.38, "m3_thr": 0.0, "mkt_only": False},
        {"name": "4. Option 4 + M1 Match (P >= 0.45)", "offset": 20.0, "m1_thr": 0.45, "m3_thr": 0.0, "mkt_only": False},
        {"name": "5. Option 4 + M1 Match (P >= 0.50)", "offset": 20.0, "m1_thr": 0.50, "m3_thr": 0.0, "mkt_only": False},
        {"name": "6. Option 4 + M3 Macro Gate (P >= 0.35)", "offset": 20.0, "m1_thr": 0.0, "m3_thr": 0.35, "mkt_only": False},
        {"name": "7. Option 4 + M3 Macro Gate (P >= 0.40)", "offset": 20.0, "m1_thr": 0.0, "m3_thr": 0.40, "mkt_only": False},
        {"name": "8. Option 4 + M3 Macro Gate (P >= 0.45)", "offset": 20.0, "m1_thr": 0.0, "m3_thr": 0.45, "mkt_only": False},
        {"name": "9. Combo H1 (M1 >= 0.38 + M3 >= 0.35)", "offset": 20.0, "m1_thr": 0.38, "m3_thr": 0.35, "mkt_only": False},
        {"name": "10. Combo H2 (M1 >= 0.45 + M3 >= 0.40)", "offset": 20.0, "m1_thr": 0.45, "m3_thr": 0.40, "mkt_only": False},
        {"name": "11. 🏆 Combo H3 (M1 >= 0.50 + M3 >= 0.40)", "offset": 20.0, "m1_thr": 0.50, "m3_thr": 0.40, "mkt_only": False},
        {"name": "12. Combo H4 (M1 >= 0.50 + M3 >= 0.45)", "offset": 20.0, "m1_thr": 0.50, "m3_thr": 0.45, "mkt_only": False},
    ]

    results = []
    print("\nRunning Backtest across all configurations...")

    for cfg in configs:
        tdf = simulate_sniper_trades(
            offset_pips=cfg["offset"],
            m1_thr=cfg["m1_thr"],
            m3_thr=cfg["m3_thr"]
        )

        if cfg.get("mkt_only", False):
            # Market only
            r_series = tdf["mkt_r"]
            pips_series = tdf["mkt_r"] * 50.0
            win_series = tdf["mkt_r"] > 0
        else:
            r_series = tdf["total_r"]
            pips_series = tdf["pips"]
            win_series = tdf["win"]

        n_trades = len(tdf)
        if n_trades == 0:
            continue

        wr = (win_series.sum() / n_trades) * 100
        gross_win = r_series[r_series > 0].sum()
        gross_loss = abs(r_series[r_series < 0].sum())
        pf = gross_win / gross_loss if gross_loss > 0 else 99.0
        net_r = r_series.sum()
        net_pips = pips_series.sum()

        cum_r = r_series.cumsum()
        peak = np.maximum.accumulate(cum_r)
        dd = peak - cum_r
        max_dd = dd.max() if len(dd) > 0 else 0.0
        exp_trade = net_r / n_trades

        # 1-Year Holdout
        tdf_1y = tdf[tdf["in_1y"]].copy()
        if cfg.get("mkt_only", False):
            r_1y = tdf_1y["mkt_r"]
            win_1y = tdf_1y["mkt_r"] > 0
        else:
            r_1y = tdf_1y["total_r"]
            win_1y = tdf_1y["win"]

        n_1y = len(tdf_1y)
        wr_1y = (win_1y.sum() / n_1y * 100) if n_1y > 0 else 0.0
        gw_1y = r_1y[r_1y > 0].sum()
        gl_1y = abs(r_1y[r_1y < 0].sum())
        pf_1y = gw_1y / gl_1y if gl_1y > 0 else 99.0
        net_r_1y = r_1y.sum()

        fill_rate = (tdf["lmt_filled"].sum() / n_trades * 100) if not cfg.get("mkt_only", False) else 0.0

        results.append({
            "Configuration": cfg["name"],
            "Trades": n_trades,
            "Win Rate %": round(wr, 1),
            "Profit Factor": round(pf, 2),
            "Net Return (R)": round(net_r, 1),
            "Net Pips": round(net_pips, 1),
            "Max DD (R)": round(max_dd, 1),
            "Exp / Trade (R)": round(exp_trade, 3),
            "Limit Fill %": round(fill_rate, 1),
            "1Y Trades": n_1y,
            "1Y WR %": round(wr_1y, 1),
            "1Y PF": round(pf_1y, 2),
            "1Y Net R": round(net_r_1y, 1)
        })

    res_df = pd.DataFrame(results)
    out_csv = PROJECT_ROOT / "research" / "xauusd_m15_sniper_study_results.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"\nSaved study results to {out_csv}")
    print("\n" + res_df.to_string(index=False))

if __name__ == "__main__":
    t0 = time.time()
    run_study()
    print(f"\n[DONE] Completed in {time.time() - t0:.1f}s.")
