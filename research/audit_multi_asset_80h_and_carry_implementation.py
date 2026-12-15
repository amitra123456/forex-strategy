r"""
Empirical Audit of the Multi-Asset 80h Breakout + 20d/60d Trend + Live MT5 Swap/Carry Portfolio
(2015-2026: 2015-2022 IS & 2023-2026 Holdout at 1x, 2x, 3x Real Broker Cost + Actual MT5 Swap Points)
=====================================================================================================
Compares side-by-side:
  1. Old 8-Pair FX+Gold T12 (included mean-reverting EURUSD, GBPUSD, AUDUSD, USDCAD)
  2. Pruned JPY + Metals Only (XAUUSD, XAUEUR, USDJPY, EURJPY, GBPJPY, AUDJPY — drops non-JPY G10 FX)
  3. Full Multi-Asset Basket (Metals [XAUUSD, XAUEUR] + JPY [USDJPY, EURJPY, GBPJPY, AUDJPY]
     + US Equities [IVV, XLK] + US Bonds [TLT] + Energy/Commodities [USO, DBC]) WITH Live MT5 Swap/Carry Gate
     and realistic 1:1 cash-margin cap (max 20% equity notional per ETF position so MT5 margin never binds!).

Note on ETF H1 bar clock:
  - 24/5 FX & Metals print ~24 H1 bars/day -> 80h = 3.3d channel, 480h = 20d trend, 1440h = 60d trend, atr20 = ~1d ATR.
  - Cash US ETFs print 7 H1 bars/day (09:30-16:00 NY) -> calendar-equivalent lookbacks are:
    24 H1 bars (~3.4 trading days) channel, 140 H1 bars (20 trading days) & 420 H1 bars (60 trading days) trend,
    and atr14 (2 trading days = 14 RTH H1 bars) stop/trail, filled at next RTH bar open (including 09:30 NY overnight gaps!).
"""

import sys
import warnings
from pathlib import Path
from zoneinfo import ZoneInfo
import MetaTrader5 as mt5
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.mt5_feed import initialize_mt5, mt5_server_ts_to_utc_series

NY_TZ = ZoneInfo("America/New_York")

# Asset definitions with conservative 1x round-turn spread/slippage in price units & asset group for correlation cap
MULTI_ASSETS = {
    # Precious Metals (group: METAL, max 2)
    "XAUUSD": {"cls": "24H", "grp": "METAL", "ccy": ("XAU", "USD"), "cost_px": 0.45,   "csize": 100.0,    "quote_usd": True,  "margin_rate": 0.01},
    "XAUEUR": {"cls": "24H", "grp": "METAL", "ccy": ("XAU", "EUR"), "cost_px": 0.50,   "csize": 100.0,    "quote_usd": False, "margin_rate": 0.01},
    # JPY Monetary-Divergence Pairs (group: JPY, max 2)
    "USDJPY": {"cls": "24H", "grp": "JPY",   "ccy": ("USD", "JPY"), "cost_px": 0.010,  "csize": 100000.0, "quote_usd": False, "margin_rate": 0.05},
    "EURJPY": {"cls": "24H", "grp": "JPY",   "ccy": ("EUR", "JPY"), "cost_px": 0.015,  "csize": 100000.0, "quote_usd": False, "margin_rate": 0.05},
    "GBPJPY": {"cls": "24H", "grp": "JPY",   "ccy": ("GBP", "JPY"), "cost_px": 0.020,  "csize": 100000.0, "quote_usd": False, "margin_rate": 0.05},
    "AUDJPY": {"cls": "24H", "grp": "JPY",   "ccy": ("AUD", "JPY"), "cost_px": 0.018,  "csize": 100000.0, "quote_usd": False, "margin_rate": 0.05},
    # US Equities (group: EQUITY, max 2; 1:1 cash margin capped at 18% equity notional per position)
    "IVV":    {"cls": "ETF", "grp": "EQUITY","ccy": ("EQ_SP", "USD"),"cost_px": 0.08,  "csize": 1.0,      "quote_usd": True,  "margin_rate": 1.00},
    "XLK":    {"cls": "ETF", "grp": "EQUITY","ccy": ("EQ_TK", "USD"),"cost_px": 0.04,  "csize": 1.0,      "quote_usd": True,  "margin_rate": 1.00},
    # US Long Treasury Bonds (group: RATES, max 1)
    "TLT":    {"cls": "ETF", "grp": "RATES", "ccy": ("BOND", "USD"), "cost_px": 0.03,  "csize": 1.0,      "quote_usd": True,  "margin_rate": 1.00},
    # Energy & Broad Commodities (group: COMMOD, max 2)
    "USO":    {"cls": "ETF", "grp": "COMMOD","ccy": ("OIL", "USD"),  "cost_px": 0.05,  "csize": 1.0,      "quote_usd": True,  "margin_rate": 1.00},
    "DBC":    {"cls": "ETF", "grp": "COMMOD","ccy": ("CMDT", "USD"), "cost_px": 0.03,  "csize": 1.0,      "quote_usd": True,  "margin_rate": 1.00},
}


def load_mt5_multi_asset_panel():
    if not initialize_mt5():
        raise RuntimeError("MT5 init failed")

    panel = {}
    swap_pts = {}
    point_sz = {}
    for sym, meta in MULTI_ASSETS.items():
        mt5.symbol_select(sym, True)
        info = mt5.symbol_info(sym)
        swap_pts[sym] = (float(info.swap_long), float(info.swap_short), int(info.swap_mode))
        point_sz[sym] = float(info.point)

        rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_H1, 0, 90000)
        df = pd.DataFrame(rates)[["time", "open", "high", "low", "close"]]
        df["time"] = mt5_server_ts_to_utc_series(df["time"])
        df = df.dropna(subset=["time"])
        df = df[(df["time"] >= pd.Timestamp("2014-01-01", tz="UTC")) & (df["time"] < pd.Timestamp("2026-11-17", tz="UTC"))]
        df = df.sort_values("time").drop_duplicates("time").reset_index(drop=True)

        ny_t = df["time"].dt.tz_convert(NY_TZ)
        utc_wd = df["time"].dt.weekday
        df = df[~((utc_wd == 6) | (utc_wd == 5) | ((ny_t.dt.weekday == 4) & (ny_t.dt.hour > 15)))].copy().reset_index(drop=True)

        ny_t = df["time"].dt.tz_convert(NY_TZ)
        df["is_friday_exit_bar"] = (ny_t.dt.weekday == 4) & (ny_t.dt.hour == 15)
        df["utc_hour"] = df["time"].dt.hour
        df["utc_weekday"] = df["time"].dt.weekday

        c, h, l = df["close"], df["high"], df["low"]
        prev_c = c.shift(1)
        tr = np.maximum(h - l, np.maximum((h - prev_c).abs(), (l - prev_c).abs()))

        if meta["cls"] == "24H":
            ch_n, atr_n, m20_n, m60_n = 80, 20, 480, 1440
        else:
            # 7 RTH H1 bars per US trading day -> exact calendar-equivalent lookbacks
            ch_n, atr_n, m20_n, m60_n = 24, 14, 140, 420

        df["atr"] = tr.rolling(atr_n, min_periods=atr_n).mean()
        r_vol = np.log(c / prev_c).rolling(atr_n * 5, min_periods=atr_n * 2).std()
        df["mom_20d_z"] = np.log(c / c.shift(m20_n)) / (r_vol * np.sqrt(float(m20_n)) + 1e-9)
        df["mom_60d_z"] = np.log(c / c.shift(m60_n)) / (r_vol * np.sqrt(float(m60_n)) + 1e-9)
        df["donch_hi"] = h.shift(1).rolling(ch_n, min_periods=ch_n).max()
        df["donch_lo"] = l.shift(1).rolling(ch_n, min_periods=ch_n).min()
        panel[sym] = df
    return panel, swap_pts, point_sz


def sim_multi_asset(panel, syms, swap_pts, point_sz, use_carry_gate=True, cost_mult=1.0, max_open=5):
    all_times = sorted(set().union(*[set(panel[s]["time"]) for s in syms]))
    timeline = [ts for ts in all_times if ts >= pd.Timestamp("2014-09-01", tz="UTC")]
    t_idx = pd.Index(timeline, name="time")

    arr = {}
    for s in syms:
        sub = panel[s].set_index("time").reindex(t_idx)
        arr[s] = {
            "present": (~sub["close"].isna()).values,
            "open": sub["open"].values.astype(np.float64),
            "high": sub["high"].values.astype(np.float64),
            "low": sub["low"].values.astype(np.float64),
            "close": sub["close"].values.astype(np.float64),
            "close_ffill": sub["close"].ffill().bfill().values.astype(np.float64),
            "is_fri": sub["is_friday_exit_bar"].fillna(False).values.astype(bool),
            "wd": sub["utc_weekday"].fillna(-1).values.astype(np.int32),
            "hr": sub["utc_hour"].fillna(-1).values.astype(np.int32),
            "atr": sub["atr"].values.astype(np.float64),
            "m20": sub["mom_20d_z"].values.astype(np.float64),
            "m60": sub["mom_60d_z"].values.astype(np.float64),
            "hi": sub["donch_hi"].values.astype(np.float64),
            "lo": sub["donch_lo"].values.astype(np.float64),
        }

    open_pos = {}
    pending = []
    trades = []
    equity = 1.0
    daily_eq = {}

    def est_swap_r_per_night(sym, direction, sl_dist):
        sw_l, sw_s, sw_mode = swap_pts[sym]
        if sw_mode != 1 or sl_dist <= 0:
            return 0.0
        pts = sw_l if direction == 1 else sw_s
        # Swap in price units = pts * point_sz[sym]; swap in R = (pts * point_sz) / sl_dist
        return (pts * point_sz[sym]) / sl_dist

    for i, ts in enumerate(timeline):
        # 1. Execute pending signals at bar i OPEN (only when that asset's market is open at bar i!)
        if pending:
            pending.sort(key=lambda x: x[0], reverse=True)
            still_waiting = []
            for item in pending:
                prio, sym, direction, sl_dist, sig_step = item
                if sym in open_pos or (i - sig_step) > 4:
                    continue
                sa = arr[sym]
                if not sa["present"][i]:
                    still_waiting.append(item)
                    continue
                if len(open_pos) >= max_open or sa["is_fri"][i] or (sa["wd"][i] >= 4 and sa["hr"][i] >= 16):
                    continue

                grp = MULTI_ASSETS[sym]["grp"]
                grp_cap = 1 if grp == "RATES" else 2
                if sum(1 for s_o in open_pos if MULTI_ASSETS[s_o]["grp"] == grp) >= grp_cap:
                    continue

                # Total margin cap check (<= 65% of equity used across all open positions; <= 18% per 1:1 ETF)
                used_mrg = sum(p["margin_frac"] for p in open_pos.values())
                half_cost = (MULTI_ASSETS[sym]["cost_px"] * cost_mult) / 2.0
                entry_p = sa["open"][i] + half_cost if direction == 1 else sa["open"][i] - half_cost
                if sl_dist <= 0 or np.isnan(sl_dist):
                    continue

                raw_notional_frac = 0.01 * entry_p / sl_dist
                if MULTI_ASSETS[sym]["cls"] == "ETF":
                    # Cap 1:1 ETF notional at 18% of equity so 2-3 ETFs + FX never bind MT5 margin!
                    notional_frac = min(raw_notional_frac, 0.18)
                    risk_frac = notional_frac * (sl_dist / entry_p)
                    mrg_frac = notional_frac * 1.00
                else:
                    notional_frac = raw_notional_frac
                    risk_frac = 0.01
                    mrg_frac = notional_frac * MULTI_ASSETS[sym]["margin_rate"]

                if used_mrg + mrg_frac > 0.65:
                    continue

                open_pos[sym] = {
                    "sym": sym, "dir": direction, "entry_time": ts, "entry_p": entry_p,
                    "sl_dist": sl_dist, "sl_p": entry_p - direction * sl_dist,
                    "best_p": entry_p, "atr_entry": sl_dist / 2.5,
                    "risk_frac": risk_frac, "notional_frac": notional_frac, "margin_frac": mrg_frac,
                    "swap_r": 0.0, "eq_entry": equity,
                }
            pending = still_waiting

        # 2. Manage open positions
        to_close = []
        for sym, pos in open_pos.items():
            sa = arr[sym]
            if not sa["present"][i]:
                continue
            half_cost = (MULTI_ASSETS[sym]["cost_px"] * cost_mult) / 2.0
            d = pos["dir"]
            h_px, l_px, c_px = sa["high"][i], sa["low"][i], sa["close"][i]

            if sa["hr"][i] == 21:
                pos["swap_r"] += est_swap_r_per_night(sym, d, pos["sl_dist"])

            exit_reason, exit_p = None, None
            if d == 1:
                if (l_px - half_cost) <= pos["sl_p"]:
                    exit_reason, exit_p = "SL", pos["sl_p"]
                else:
                    if h_px > pos["best_p"]:
                        pos["best_p"] = h_px
                    ns = pos["best_p"] - 4.0 * pos["atr_entry"]
                    if ns > pos["sl_p"]:
                        pos["sl_p"] = ns
            else:
                if (h_px + half_cost) >= pos["sl_p"]:
                    exit_reason, exit_p = "SL", pos["sl_p"]
                else:
                    if l_px < pos["best_p"]:
                        pos["best_p"] = l_px
                    ns = pos["best_p"] + 4.0 * pos["atr_entry"]
                    if ns < pos["sl_p"]:
                        pos["sl_p"] = ns

            if exit_reason is None and sa["is_fri"][i]:
                exit_p = (c_px - half_cost) if d == 1 else (c_px + half_cost)
                exit_reason = "FRI_LIQ"

            if exit_reason is not None:
                raw_r = d * (exit_p - pos["entry_p"]) / pos["sl_dist"] + pos["swap_r"]
                acct_r = raw_r * (pos["risk_frac"] / 0.01)
                equity *= (1.0 + 0.01 * acct_r)
                trades.append({
                    "sym": sym, "grp": MULTI_ASSETS[sym]["grp"], "entry_time": pos["entry_time"],
                    "exit_time": ts, "dir": d, "r": acct_r, "reason": exit_reason,
                })
                to_close.append(sym)

        for sym in to_close:
            del open_pos[sym]

        day_key = ts.floor("D")
        mtm_eq = equity
        for sym, pos in open_pos.items():
            sa = arr[sym]
            c_px = sa["close"][i] if sa["present"][i] else sa["close_ffill"][i]
            half_cost = (MULTI_ASSETS[sym]["cost_px"] * cost_mult) / 2.0
            ex_px = (c_px - half_cost) if pos["dir"] == 1 else (c_px + half_cost)
            ur_r = pos["dir"] * (ex_px - pos["entry_p"]) / pos["sl_dist"] + pos["swap_r"]
            mtm_eq += pos["eq_entry"] * pos["risk_frac"] * ur_r
        daily_eq[day_key] = mtm_eq

        if i < 500:
            continue

        # 3. Signal generation at bar i close (Mon-Thu)
        for sym in syms:
            if sym in open_pos or any(p[1] == sym for p in pending):
                continue
            sa = arr[sym]
            if not sa["present"][i]:
                continue
            wd, hr = sa["wd"][i], sa["hr"][i]
            if wd > 3:
                continue
            if MULTI_ASSETS[sym]["cls"] == "24H" and not (6 <= hr <= 16):
                continue

            m20, m60, atr_v = sa["m20"][i], sa["m60"][i], sa["atr"][i]
            hi_v, lo_v, c_s = sa["hi"][i], sa["lo"][i], sa["close"][i]
            if np.isnan(m20) or np.isnan(m60) or np.isnan(atr_v) or np.isnan(hi_v) or atr_v <= 0:
                continue

            m_tr = 0.5 * m20 + 0.5 * m60
            sig = 0
            if c_s > hi_v and m_tr > 0.30:
                sig = 1
            elif c_s < lo_v and m_tr < -0.30:
                sig = -1
            if sig == 0:
                continue

            sl_dist = 2.5 * atr_v
            sw_r = est_swap_r_per_night(sym, sig, sl_dist)
            if use_carry_gate and sw_r < -0.020 and abs(m_tr) < 1.25:
                # Block punitive negative broker swap (>2% of 1R lost per night, e.g., AUDJPY Short -12.8 pts) unless extreme momentum
                continue

            prio = abs(m_tr) + (15.0 * sw_r if use_carry_gate else 0.0)
            pending.append((prio, sym, sig, sl_dist, i))

    eq_s = pd.Series(daily_eq).sort_index()
    return eq_s, pd.DataFrame(trades)


def stats(eq_s, tdf, s_dt, e_dt):
    sub = eq_s[(eq_s.index >= pd.Timestamp(s_dt, tz="UTC")) & (eq_s.index < pd.Timestamp(e_dt, tz="UTC"))]
    tr = tdf[(tdf["exit_time"] >= pd.Timestamp(s_dt, tz="UTC")) & (tdf["exit_time"] < pd.Timestamp(e_dt, tz="UTC"))] if not tdf.empty else pd.DataFrame()
    r_d = sub.pct_change().fillna(0.0)
    eq_c = (1.0 + r_d).cumprod()
    yrs = (sub.index[-1] - sub.index[0]).days / 365.25
    cagr = (float(eq_c.iloc[-1]) ** (1.0 / yrs) - 1.0) * 100.0
    mdd = float(((eq_c.cummax() - eq_c) / eq_c.cummax() * 100.0).max())
    sr = float(r_d.mean() / (r_d.std() + 1e-12) * np.sqrt(252.0))
    nr = float(tr["r"].sum()) if len(tr) else 0.0
    return len(tr), nr, cagr, mdd, sr


def main():
    panel, swap_pts, point_sz = load_mt5_multi_asset_panel()
    jpy_metals = ["XAUUSD", "XAUEUR", "USDJPY", "EURJPY", "GBPJPY", "AUDJPY"]
    all_multi = list(MULTI_ASSETS.keys())

    configs = [
        ("1. JPY+Metals Only (No Carry Gate)",        jpy_metals, False),
        ("2. JPY+Metals + MT5 Swap/Carry Gate",       jpy_metals, True),
        ("3. Full Multi-Asset (No Carry Gate)",       all_multi,  False),
        ("4. Full Multi-Asset + MT5 Swap/Carry Gate", all_multi,  True),
    ]

    print("=" * 126)
    print("MULTI-ASSET 80h BREAKOUT + 20d/60d TREND + LIVE MT5 SWAP GATE (ACTUAL MT5 SPREAD/MARGIN/SWAP)")
    print("=" * 126)
    for lbl, syms, cgate in configs:
        for cm in (1.0, 2.0, 3.0):
            eq_s, tdf = sim_multi_asset(panel, syms, swap_pts, point_sz, use_carry_gate=cgate, cost_mult=cm)
            nt_f, nr_f, cg_f, dd_f, sr_f = stats(eq_s, tdf, "2015-01-01", "2026-11-17")
            nt_i, nr_i, cg_i, dd_i, sr_i = stats(eq_s, tdf, "2015-01-01", "2023-01-01")
            nt_o, nr_o, cg_o, dd_o, sr_o = stats(eq_s, tdf, "2023-01-01", "2026-11-17")
            if cm == 1.0 or "4." in lbl or "2." in lbl:
                print(
                    f"  {lbl:<42} | {cm:.0f}x | IS(15-22): CAGR={cg_i:+6.2f}% MDD={dd_i:5.1f}% SR={sr_i:+5.2f} | "
                    f"OOS(23-26): CAGR={cg_o:+6.2f}% MDD={dd_o:5.1f}% SR={sr_o:+5.2f} ({nt_o:3d}tr,{nr_o:+5.1f}R) | Full SR={sr_f:+5.2f}"
                )

    # Print per-asset-group contribution on Config 4 (1x cost)
    eq4, tr4 = sim_multi_asset(panel, all_multi, swap_pts, point_sz, use_carry_gate=True, cost_mult=1.0)
    print("\n--- Per-Asset-Class Net R Breakdown on Config 4 (Full Multi-Asset + MT5 Swap Gate, 1x Cost) ---")
    for grp in ["METAL", "JPY", "EQUITY", "RATES", "COMMOD"]:
        g_is = tr4[(tr4["grp"] == grp) & (tr4["exit_time"] >= "2015-01-01") & (tr4["exit_time"] < "2023-01-01")]
        g_oo = tr4[(tr4["grp"] == grp) & (tr4["exit_time"] >= "2023-01-01") & (tr4["exit_time"] < "2026-11-17")]
        print(f"  {grp:<8} | IS(15-22): {len(g_is):4d}tr NetR={g_is['r'].sum():+6.1f}R || OOS(23-26): {len(g_oo):4d}tr NetR={g_oo['r'].sum():+6.1f}R")


    print("\n--- Per-Symbol Net R Breakdown (MaxOpen=8 Unconstrained Check, 1x Cost + Live MT5 Swap) ---")
    _, tr_all = sim_multi_asset(panel, all_multi, swap_pts, point_sz, use_carry_gate=True, cost_mult=1.0, max_open=8)
    for s in all_multi:
        gi = tr_all[(tr_all["sym"] == s) & (tr_all["exit_time"] >= "2015-01-01") & (tr_all["exit_time"] < "2023-01-01")]
        go = tr_all[(tr_all["sym"] == s) & (tr_all["exit_time"] >= "2023-01-01") & (tr_all["exit_time"] < "2026-11-17")]
        print(f"  {s:<8} | SwapL={swap_pts[s][0]:+6.2f} SwapS={swap_pts[s][1]:+6.2f} | IS(15-22): {len(gi):3d}tr {gi['r'].sum():+6.1f}R || OOS(23-26): {len(go):3d}tr {go['r'].sum():+6.1f}R")


if __name__ == "__main__":
    main()
