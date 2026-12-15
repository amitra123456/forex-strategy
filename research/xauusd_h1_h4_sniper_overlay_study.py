"""
XAU/USD: Sniper H1 and H4 Overlays on M1/M3 & SM1/M3 Engines — Directional Backtest
=====================================================================================
Target Pair: XAUUSD (Gold)
Dataset: 100,554 M15 Bars (June 2022 – September 2026, 4+ Full Years)
Holdout: Last 365 Days (October 2025 – October 2026)
Overlays Tested:
  - H1 Sniper Alone (P >= 0.50, P >= 0.52, P >= 0.55)
  - H4 Sniper Alone (P >= 0.50, P >= 0.52, P >= 0.55)
  - Group Dual Alignment (Both >= 0.50, Both >= 0.52, Both >= 0.55)
  - Group Staggered (H4 >= 0.52 + H1 >= 0.50, H1 >= 0.52 + H4 >= 0.50)
On Engines:
  1. Engine 1: M1/M3 Momentum Trades (P(M1) >= 0.38 & P(M3) >= 0.45)
  2. Engine 2: SM1 Swing Alpha Trades (P(SM1) >= 0.33 & P(M3) >= 0.15 + VWAP Discount)
=====================================================================================
"""

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

def run_study():
    print("\n" + "=" * 80)
    print("XAU/USD: H1 & H4 SNIPER OVERLAYS ON M1/M3 & SM1/M3 ENGINES")
    print("=" * 80)

    parquet_path = PROJECT_ROOT / "data" / "processed" / "xauusd_unified_features.parquet"
    df = pd.read_parquet(parquet_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    print(f"Loaded dataset: {len(df):,} bars ({df['time'].iloc[0]} to {df['time'].iloc[-1]})")

    # Holdout mask: Last 365 Days
    one_year_cutoff = df["time"].iloc[-1] - pd.Timedelta(days=365)
    is_1y = (df["time"] >= one_year_cutoff).values

    closes = df["close"].values
    highs = df["high"].values
    lows = df["low"].values
    atrs = df["atr_15"].values
    n = len(df)

    p_h1 = df["p_h1"].values
    p_h4 = df["p_h4"].values
    p_m1_up = df["p_m1_up"].values
    p_m1_dn = df["p_m1_dn"].values
    p_sm1_up = df["p_sm1_up"].values
    p_sm1_dn = df["p_sm1_dn"].values
    p_m3 = df["p_m3"].values

    blocked_l = df["blocked_long"].values
    blocked_s = df["blocked_short"].values
    discount_l = df["discount_long"].values
    discount_s = df["discount_short"].values

    # Base Signals:
    # 1. M1/M3 Momentum
    m1_long_sig = (p_m1_up >= 0.38) & (p_m3 >= 0.45) & (~blocked_l)
    m1_short_sig = (p_m1_dn >= 0.38) & (p_m3 >= 0.45) & (~blocked_s)

    # 2. SM1 Swing Alpha
    sm1_long_sig = (p_sm1_up >= 0.33) & (p_m3 >= 0.15) & discount_l & (~blocked_l)
    sm1_short_sig = (p_sm1_dn >= 0.33) & (p_m3 >= 0.15) & discount_s & (~blocked_s)

    print(f"Raw Base Signals:")
    print(f"  • M1/M3 Momentum -> Longs: {m1_long_sig.sum():,} | Shorts: {m1_short_sig.sum():,}")
    print(f"  • SM1 Swing Alpha -> Longs: {sm1_long_sig.sum():,} | Shorts: {sm1_short_sig.sum():,}")

    # Simulation Function
    # In xauusd_bot.py:
    # sl_dist = (atr * 1.2) + sl_buffer_dist (sl_buffer_dist = 50p * 0.10 = $5.00)
    # tp_dist = atr * 2.5
    # Max hold = 32 bars (8 hours) for momentum / swing
    def backtest_engine(long_mask, short_mask, overlay_fn, max_hold=32):
        trades = []
        i = 0
        while i < n - max_hold - 5:
            is_l = long_mask[i]
            is_s = short_mask[i]

            if not (is_l or is_s):
                i += 1
                continue

            # Overlay Gate Check
            if is_l:
                if not overlay_fn(p_h1[i], p_h4[i], 1):
                    i += 1
                    continue
                side = 1
            else:
                if not overlay_fn(p_h1[i], p_h4[i], -1):
                    i += 1
                    continue
                side = -1

            p0 = closes[i]
            atr = atrs[i]
            sl_dist = (atr * 1.2) + 5.0 # $5.00 buffer
            tp_dist = atr * 2.5
            sl_price = p0 - sl_dist if side == 1 else p0 + sl_dist
            tp_price = p0 + tp_dist if side == 1 else p0 - tp_dist

            pnl_r = 0.0
            exit_bar = max_hold
            for b in range(1, max_hold + 1):
                cur_h = highs[i + b]
                cur_l = lows[i + b]
                if side == 1:
                    if cur_h >= tp_price:
                        pnl_r = tp_dist / sl_dist # ~+2.08 R
                        exit_bar = b
                        break
                    elif cur_l <= sl_price:
                        pnl_r = -1.0
                        exit_bar = b
                        break
                else:
                    if cur_l <= tp_price:
                        pnl_r = tp_dist / sl_dist
                        exit_bar = b
                        break
                    elif cur_h >= sl_price:
                        pnl_r = -1.0
                        exit_bar = b
                        break

            if pnl_r == 0.0:
                p_end = closes[i + max_hold]
                pnl_r = ((p_end - p0) * side) / sl_dist

            pips = pnl_r * (sl_dist * 10.0) # $0.10 per pip
            trades.append({
                "time": df["time"].iloc[i],
                "side": "BUY" if side == 1 else "SELL",
                "in_1y": is_1y[i],
                "pnl_r": pnl_r,
                "pips": pips,
                "win": pnl_r > 0
            })

            # Advance by at least 8 bars (2h cooldown) to prevent excessive clustering
            i += 8

        tdf = pd.DataFrame(trades)
        return tdf

    # 12 Overlay Configurations
    overlay_configs = [
        {"name": "1. Baseline (No HTF Overlay)", "fn": lambda h1, h4, d: True},
        {"name": "2. H1 Sniper Only (Match P >= 0.50)", "fn": lambda h1, h4, d: (h1 >= 0.50 if d == 1 else h1 <= 0.50)},
        {"name": "3. H1 Sniper (Conservative P >= 0.52 / <= 0.48)", "fn": lambda h1, h4, d: (h1 >= 0.52 if d == 1 else h1 <= 0.48)},
        {"name": "4. H1 Sniper (Strict P >= 0.55 / <= 0.45)", "fn": lambda h1, h4, d: (h1 >= 0.55 if d == 1 else h1 <= 0.45)},
        {"name": "5. H4 Sniper Only (Match P >= 0.50)", "fn": lambda h1, h4, d: (h4 >= 0.50 if d == 1 else h4 <= 0.50)},
        {"name": "6. H4 Sniper (Conservative P >= 0.52 / <= 0.48)", "fn": lambda h1, h4, d: (h4 >= 0.52 if d == 1 else h4 <= 0.48)},
        {"name": "7. H4 Sniper (Strict P >= 0.55 / <= 0.45)", "fn": lambda h1, h4, d: (h4 >= 0.55 if d == 1 else h4 <= 0.45)},
        {"name": "8. Group: Dual Match (Both >= 0.50)", "fn": lambda h1, h4, d: (h1 >= 0.50 and h4 >= 0.50) if d == 1 else (h1 <= 0.50 and h4 <= 0.50)},
        {"name": "9. Group: Dual Conservative (Both >= 0.52 / <= 0.48)", "fn": lambda h1, h4, d: (h1 >= 0.52 and h4 >= 0.52) if d == 1 else (h1 <= 0.48 and h4 <= 0.48)},
        {"name": "10. Group: Staggered (H4 >= 0.52 + H1 >= 0.50)", "fn": lambda h1, h4, d: (h4 >= 0.52 and h1 >= 0.50) if d == 1 else (h4 <= 0.48 and h1 <= 0.50)},
        {"name": "11. Group: Staggered (H1 >= 0.52 + H4 >= 0.50)", "fn": lambda h1, h4, d: (h1 >= 0.52 and h4 >= 0.50) if d == 1 else (h1 <= 0.48 and h4 <= 0.50)},
        {"name": "12. Group: Dual Strict (Both >= 0.55 / <= 0.45)", "fn": lambda h1, h4, d: (h1 >= 0.55 and h4 >= 0.55) if d == 1 else (h1 <= 0.45 and h4 <= 0.45)},
    ]

    def evaluate_overlays(engine_name, long_sig, short_sig):
        print(f"\n=======================================================")
        print(f"AUDITING {engine_name} UNDER 12 OVERLAY CONFIGURATIONS")
        print(f"=======================================================")

        res_list = []
        dir_list = []

        for oc in overlay_configs:
            tdf = backtest_engine(long_sig, short_sig, oc["fn"])
            n_t = len(tdf)
            if n_t == 0:
                continue

            r = tdf["pnl_r"]
            pips = tdf["pips"]
            wins = tdf["win"]

            wr = (wins.sum() / n_t) * 100
            gw = r[r > 0].sum()
            gl = abs(r[r < 0].sum())
            pf = gw / gl if gl > 0 else 99.0
            net_r = r.sum()
            net_pips = pips.sum()

            cum_r = r.cumsum()
            dd = np.maximum.accumulate(cum_r) - cum_r
            max_dd = dd.max() if len(dd) > 0 else 0.0
            exp_t = net_r / n_t

            # 1-Year Holdout
            tdf_1y = tdf[tdf["in_1y"]]
            n_1y = len(tdf_1y)
            r_1y = tdf_1y["pnl_r"]
            wr_1y = (tdf_1y["win"].sum() / n_1y * 100) if n_1y > 0 else 0.0
            gw_1y = r_1y[r_1y > 0].sum()
            gl_1y = abs(r_1y[r_1y < 0].sum())
            pf_1y = gw_1y / gl_1y if gl_1y > 0 else 99.0
            net_r_1y = r_1y.sum()

            res_list.append({
                "Strategy Configuration": oc["name"],
                "Trades": n_t,
                "Win Rate %": round(wr, 1),
                "Profit Factor": round(pf, 2),
                "Net Return (R)": round(net_r, 1),
                "Net Pips": round(net_pips, 1),
                "Max DD (R)": round(max_dd, 1),
                "Exp / Trade": round(exp_t, 3),
                "1Y Trades": n_1y,
                "1Y WR %": round(wr_1y, 1),
                "1Y PF": round(pf_1y, 2),
                "1Y Net R": round(net_r_1y, 1)
            })

            # Directional Breakdown
            longs = tdf[tdf["side"] == "BUY"]
            shorts = tdf[tdf["side"] == "SELL"]

            n_l, n_s = len(longs), len(shorts)
            wr_l = (longs["win"].sum() / n_l * 100) if n_l > 0 else 0.0
            wr_s = (shorts["win"].sum() / n_s * 100) if n_s > 0 else 0.0

            pf_l = (longs["pnl_r"][longs["pnl_r"] > 0].sum() / abs(longs["pnl_r"][longs["pnl_r"] < 0].sum())) if abs(longs["pnl_r"][longs["pnl_r"] < 0].sum()) > 0 else 99.0
            pf_s = (shorts["pnl_r"][shorts["pnl_r"] > 0].sum() / abs(shorts["pnl_r"][shorts["pnl_r"] < 0].sum())) if abs(shorts["pnl_r"][shorts["pnl_r"] < 0].sum()) > 0 else 99.0

            dir_list.append({
                "Configuration": oc["name"],
                "Long Trades": n_l,
                "Long WR %": round(wr_l, 1),
                "Long PF": round(pf_l, 2),
                "Long Net R": round(longs["pnl_r"].sum(), 1),
                "Short Trades": n_s,
                "Short WR %": round(wr_s, 1),
                "Short PF": round(pf_s, 2),
                "Short Net R": round(shorts["pnl_r"].sum(), 1)
            })

        rdf = pd.DataFrame(res_list)
        ddf = pd.DataFrame(dir_list)
        return rdf, ddf

    # 1. Audit Engine 1: M1/M3 Momentum
    m1_rdf, m1_ddf = evaluate_overlays("ENGINE 1: M1/M3 MOMENTUM", m1_long_sig, m1_short_sig)
    m1_csv = PROJECT_ROOT / "research" / "xauusd_m1m3_sniper_overlay_results.csv"
    m1_rdf.to_csv(m1_csv, index=False)
    m1_dir_csv = PROJECT_ROOT / "research" / "xauusd_m1m3_directional_results.csv"
    m1_ddf.to_csv(m1_dir_csv, index=False)
    print(f"\nSaved M1/M3 overlay results to {m1_csv}")
    print("\n" + m1_rdf.to_string(index=False))

    # 2. Audit Engine 2: SM1 Swing Alpha
    sm1_rdf, sm1_ddf = evaluate_overlays("ENGINE 2: SM1/M3 SWING ALPHA", sm1_long_sig, sm1_short_sig)
    sm1_csv = PROJECT_ROOT / "research" / "xauusd_sm1m3_sniper_overlay_results.csv"
    sm1_rdf.to_csv(sm1_csv, index=False)
    sm1_dir_csv = PROJECT_ROOT / "research" / "xauusd_sm1m3_directional_results.csv"
    sm1_ddf.to_csv(sm1_dir_csv, index=False)
    print(f"\nSaved SM1/M3 overlay results to {sm1_csv}")
    print("\n" + sm1_rdf.to_string(index=False))

if __name__ == "__main__":
    t0 = time.time()
    run_study()
    print(f"\n[DONE] Completed in {time.time() - t0:.1f}s.")
