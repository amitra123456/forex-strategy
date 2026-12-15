r"""
Empirical Head-to-Head Comparison: Trading from H1 Charts vs D1 Charts
on the Exact 10-Asset Deployed MT5 Universe (2015-2026, Actual MT5 Swaps & Margin)
===================================================================================
Isolates two separate effects cleanly:
  Effect A (Execution Granularity at Same Horizon):
    - H1 Chart (`80h` = 3.3d channel + `20d/60d` trend, entered in liquid London/NY H1 hours, H1 trailing, Fri 15:45 NY flat)
    - D1 Chart (`4d` channel + `20d/60d` trend, entered at D1 open, D1 trailing, Fri 15:45 NY flat)
  Effect B (Holding Horizon Clash with Mandatory Friday 15:45 NY Auto-Liquidation):
    - D1 `10d` & `20d` Classic Breakout WITH Friday 15:45 NY Flat
    - D1 `20d` Classic Breakout WITH Friday 15:45 NY Flat + Monday Morning Trend Re-Entry
    - [Benchmark Only - Violates Friday Rule] D1 `20d` Classic Breakout Holding Over Weekends (with weekend gap risk & actual MT5 swaps)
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

ASSETS = {
    "XAUUSD": {"cls": "24H", "grp": "METAL",  "gmax": 2, "cost_px": 0.45,  "margin_rate": 0.01},
    "XAUEUR": {"cls": "24H", "grp": "METAL",  "gmax": 2, "cost_px": 0.50,  "margin_rate": 0.01},
    "USDJPY": {"cls": "24H", "grp": "JPY",    "gmax": 2, "cost_px": 0.010, "margin_rate": 0.05},
    "EURJPY": {"cls": "24H", "grp": "JPY",    "gmax": 2, "cost_px": 0.015, "margin_rate": 0.05},
    "GBPJPY": {"cls": "24H", "grp": "JPY",    "gmax": 2, "cost_px": 0.020, "margin_rate": 0.05},
    "AUDJPY": {"cls": "24H", "grp": "JPY",    "gmax": 2, "cost_px": 0.018, "margin_rate": 0.05},
    "IVV":    {"cls": "ETF", "grp": "EQUITY", "gmax": 2, "cost_px": 0.08,  "margin_rate": 1.00},
    "XLK":    {"cls": "ETF", "grp": "EQUITY", "gmax": 2, "cost_px": 0.04,  "margin_rate": 1.00},
    "TLT":    {"cls": "ETF", "grp": "RATES",  "gmax": 1, "cost_px": 0.03,  "margin_rate": 1.00},
    "USO":    {"cls": "ETF", "grp": "COMMOD", "gmax": 1, "cost_px": 0.05,  "margin_rate": 1.00},
}


def load_h1_and_d1_panels():
    if not initialize_mt5():
        raise RuntimeError("MT5 init failed")

    h1_panel, d1_panel, swap_pts, point_sz = {}, {}, {}, {}
    for sym, meta in ASSETS.items():
        mt5.symbol_select(sym, True)
        info = mt5.symbol_info(sym)
        swap_pts[sym] = (float(info.swap_long), float(info.swap_short), int(info.swap_mode))
        point_sz[sym] = float(info.point)

        rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_H1, 0, 90000)
        df = pd.DataFrame(rates)[["time", "open", "high", "low", "close"]]
        df["time"] = mt5_server_ts_to_utc_series(df["time"])
        df = df.dropna(subset=["time"])
        df = df[(df["time"] >= pd.Timestamp("2014-01-01", tz="UTC")) & (df["time"] <= pd.Timestamp("2026-11-18 05:00:00", tz="UTC"))]
        df = df.sort_values("time").drop_duplicates("time").reset_index(drop=True)

        ny_t = df["time"].dt.tz_convert(NY_TZ)
        utc_wd = df["time"].dt.weekday
        df = df[~((utc_wd == 6) | (utc_wd == 5) | ((ny_t.dt.weekday == 4) & (ny_t.dt.hour > 15)))].copy().reset_index(drop=True)

        ny_t = df["time"].dt.tz_convert(NY_TZ)
        df["is_friday_exit_bar"] = (ny_t.dt.weekday == 4) & (ny_t.dt.hour == 15)
        df["ny_wd"] = ny_t.dt.weekday
        df["ny_hr"] = ny_t.dt.hour
        df["utc_hour"] = df["time"].dt.hour
        df["utc_weekday"] = df["time"].dt.weekday
        df["ny_date"] = (ny_t - pd.Timedelta(hours=17)).dt.date  # NY 17:00 rollover trading day

        c, h, l = df["close"], df["high"], df["low"]
        prev_c = c.shift(1)
        tr = np.maximum(h - l, np.maximum((h - prev_c).abs(), (l - prev_c).abs()))
        if meta["cls"] == "24H":
            ch_n, atr_n, m20_n, m60_n = 80, 20, 480, 1440
        else:
            ch_n, atr_n, m20_n, m60_n = 24, 14, 140, 420
        df["atr"] = tr.rolling(atr_n, min_periods=atr_n).mean()
        r_vol = np.log(c / prev_c).rolling(atr_n * 5, min_periods=atr_n * 2).std()
        df["mom_20d_z"] = np.log(c / c.shift(m20_n)) / (r_vol * np.sqrt(float(m20_n)) + 1e-9)
        df["mom_60d_z"] = np.log(c / c.shift(m60_n)) / (r_vol * np.sqrt(float(m60_n)) + 1e-9)
        df["donch_hi"] = h.shift(1).rolling(ch_n, min_periods=ch_n).max()
        df["donch_lo"] = l.shift(1).rolling(ch_n, min_periods=ch_n).min()
        h1_panel[sym] = df

        # Construct exact NY-session D1 bars from the same cleaned H1 feed (Friday closes at 15:45 NY!)
        d1 = df.groupby("ny_date", as_index=False).agg(
            time=("time", "last"),
            open_time=("time", "first"),
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
        ).sort_values("time").reset_index(drop=True)
        d1_ny = d1["time"].dt.tz_convert(NY_TZ)
        d1["ny_wd"] = d1_ny.dt.weekday
        d1["is_friday"] = d1["ny_wd"] == 4
        dc, dh, dl = d1["close"], d1["high"], d1["low"]
        dprev = dc.shift(1)
        dtr = np.maximum(dh - dl, np.maximum((dh - dprev).abs(), (dl - dprev).abs()))
        d1["atr14"] = dtr.rolling(14, min_periods=14).mean()
        dr_vol = np.log(dc / dprev).rolling(60, min_periods=20).std()
        d1["mom_20d_z"] = np.log(dc / dc.shift(20)) / (dr_vol * np.sqrt(20.0) + 1e-9)
        d1["mom_60d_z"] = np.log(dc / dc.shift(60)) / (dr_vol * np.sqrt(60.0) + 1e-9)
        for k in (4, 10, 20):
            d1[f"hi_{k}"] = dh.shift(1).rolling(k, min_periods=k).max()
            d1[f"lo_{k}"] = dl.shift(1).rolling(k, min_periods=k).min()
        d1_panel[sym] = d1

    return h1_panel, d1_panel, swap_pts, point_sz


def sim_h1_engine(h1_panel, swap_pts, point_sz, cost_mult=1.0):
    syms = list(ASSETS.keys())
    all_times = sorted(set().union(*[set(h1_panel[s]["time"]) for s in syms]))
    timeline = [ts for ts in all_times if ts >= pd.Timestamp("2014-09-01", tz="UTC")]
    t_idx = pd.Index(timeline, name="time")
    arr = {}
    for s in syms:
        sub = h1_panel[s].set_index("time").reindex(t_idx)
        arr[s] = {
            "present": (~sub["close"].isna()).values,
            "open": sub["open"].values.astype(np.float64),
            "high": sub["high"].values.astype(np.float64),
            "low": sub["low"].values.astype(np.float64),
            "close": sub["close"].values.astype(np.float64),
            "close_ffill": sub["close"].ffill().bfill().values.astype(np.float64),
            "is_fri": sub["is_friday_exit_bar"].fillna(False).values.astype(bool),
            "ny_wd": sub["ny_wd"].fillna(-1).values.astype(np.int32),
            "ny_hr": sub["ny_hr"].fillna(-1).values.astype(np.int32),
            "wd": sub["utc_weekday"].fillna(-1).values.astype(np.int32),
            "hr": sub["utc_hour"].fillna(-1).values.astype(np.int32),
            "atr": sub["atr"].values.astype(np.float64),
            "m20": sub["mom_20d_z"].values.astype(np.float64),
            "m60": sub["mom_60d_z"].values.astype(np.float64),
            "hi": sub["donch_hi"].values.astype(np.float64),
            "lo": sub["donch_lo"].values.astype(np.float64),
        }

    def sw_r_fn(sym, d, sl_d):
        sw_l, sw_s, sw_m = swap_pts[sym]
        if sw_m != 1 or sl_d <= 0:
            return 0.0
        return ((sw_l if d == 1 else sw_s) * point_sz[sym]) / sl_d

    open_pos, pending, trades = {}, [], []
    equity = 1.0
    daily_eq = {}

    for i, ts in enumerate(timeline):
        if pending:
            pending.sort(key=lambda x: x[0], reverse=True)
            rem = []
            for it in pending:
                prio, sym, d, sl_d, sig_i = it
                if sym in open_pos or (i - sig_i) > 4:
                    continue
                sa = arr[sym]
                if not sa["present"][i]:
                    rem.append(it); continue
                if len(open_pos) >= 5 or sa["is_fri"][i] or (sa["ny_wd"][i] == 4 and sa["ny_hr"][i] >= 12):
                    continue
                grp = ASSETS[sym]["grp"]
                if sum(1 for so in open_pos if ASSETS[so]["grp"] == grp) >= ASSETS[sym]["gmax"]:
                    continue
                used_mrg = sum(p["mrg"] for p in open_pos.values())
                hc = (ASSETS[sym]["cost_px"] * cost_mult) / 2.0
                ep = sa["open"][i] + hc if d == 1 else sa["open"][i] - hc
                raw_nf = 0.01 * ep / sl_d
                if ASSETS[sym]["cls"] == "ETF":
                    nf = min(raw_nf, 0.18)
                    rf = nf * (sl_d / ep)
                    mf = nf
                else:
                    rf = 0.01
                    mf = raw_nf * ASSETS[sym]["margin_rate"]
                if used_mrg + mf > 0.60:
                    continue
                open_pos[sym] = {"dir": d, "ep": ep, "sl_d": sl_d, "sl_p": ep - d * sl_d, "best": ep, "atr_e": sl_d / 2.5, "rf": rf, "mrg": mf, "sw": 0.0, "eq_e": equity}
            pending = rem

        to_c = []
        for sym, p in open_pos.items():
            sa = arr[sym]
            if not sa["present"][i]:
                continue
            hc = (ASSETS[sym]["cost_px"] * cost_mult) / 2.0
            d = p["dir"]
            if sa["hr"][i] == 21:
                p["sw"] += (3.0 if sa["wd"][i] == 2 else 1.0) * sw_r_fn(sym, d, p["sl_d"])
            ex_r, ex_p = None, None
            if d == 1:
                if (sa["low"][i] - hc) <= p["sl_p"]:
                    ex_r, ex_p = "SL", p["sl_p"]
                else:
                    if sa["high"][i] > p["best"]: p["best"] = sa["high"][i]
                    ns = p["best"] - 4.0 * p["atr_e"]
                    if ns > p["sl_p"]: p["sl_p"] = ns
            else:
                if (sa["high"][i] + hc) >= p["sl_p"]:
                    ex_r, ex_p = "SL", p["sl_p"]
                else:
                    if sa["low"][i] < p["best"]: p["best"] = sa["low"][i]
                    ns = p["best"] + 4.0 * p["atr_e"]
                    if ns < p["sl_p"]: p["sl_p"] = ns
            if ex_r is None and sa["is_fri"][i]:
                ex_p = (sa["close"][i] - hc) if d == 1 else (sa["close"][i] + hc)
                ex_r = "FRI"
            if ex_r is not None:
                ar = (d * (ex_p - p["ep"]) / p["sl_d"] + p["sw"]) * (p["rf"] / 0.01)
                equity *= (1.0 + 0.01 * ar)
                trades.append({"exit_time": ts, "r": ar})
                to_c.append(sym)
        for sym in to_c:
            del open_pos[sym]

        mtm = equity
        for sym, p in open_pos.items():
            sa = arr[sym]
            cp = sa["close"][i] if sa["present"][i] else sa["close_ffill"][i]
            hc = (ASSETS[sym]["cost_px"] * cost_mult) / 2.0
            exp = (cp - hc) if p["dir"] == 1 else (cp + hc)
            mtm += p["eq_e"] * p["rf"] * (p["dir"] * (exp - p["ep"]) / p["sl_d"] + p["sw"])
        daily_eq[ts.floor("D")] = mtm

        for sym in syms:
            if sym in open_pos or any(x[1] == sym for x in pending): continue
            sa = arr[sym]
            if not sa["present"][i]: continue
            if sa["wd"][i] >= 5 or (sa["ny_wd"][i] == 4 and sa["ny_hr"][i] >= 12): continue
            if ASSETS[sym]["cls"] == "24H" and not (6 <= sa["hr"][i] <= 16): continue
            m20, m60, av, hi, lo, cs = sa["m20"][i], sa["m60"][i], sa["atr"][i], sa["hi"][i], sa["lo"][i], sa["close"][i]
            if np.isnan(m20) or np.isnan(m60) or np.isnan(av) or np.isnan(hi) or av <= 0: continue
            mtr = 0.5 * m20 + 0.5 * m60
            sig = 1 if (cs > hi and mtr >= 0.30) else (-1 if (cs < lo and mtr <= -0.30) else 0)
            if sig == 0: continue
            sl_d = 2.5 * av
            sw = sw_r_fn(sym, sig, sl_d)
            if sw < -0.020 and abs(mtr) < 1.25: continue
            pending.append((abs(mtr) + 15.0 * sw, sym, sig, sl_d, i))

    return pd.Series(daily_eq).sort_index(), pd.DataFrame(trades)


def sim_d1_engine(d1_panel, swap_pts, point_sz, ch_days=20, sl_mult=2.0, tr_mult=3.0, friday_flat=True, monday_reenter=False, cost_mult=1.0):
    syms = list(ASSETS.keys())
    all_dates = sorted(set().union(*[set(d1_panel[s]["ny_date"]) for s in syms]))
    dates = [d for d in all_dates if pd.Timestamp(d) >= pd.Timestamp("2014-09-01")]
    d_idx = pd.Index(dates, name="ny_date")

    arr = {}
    for s in syms:
        sub = d1_panel[s].set_index("ny_date").reindex(d_idx)
        arr[s] = {
            "present": (~sub["close"].isna()).values,
            "time": sub["time"].values,
            "open": sub["open"].values.astype(np.float64),
            "high": sub["high"].values.astype(np.float64),
            "low": sub["low"].values.astype(np.float64),
            "close": sub["close"].values.astype(np.float64),
            "close_ffill": sub["close"].ffill().bfill().values.astype(np.float64),
            "is_fri": sub["is_friday"].fillna(False).values.astype(bool),
            "ny_wd": sub["ny_wd"].fillna(-1).values.astype(np.int32),
            "atr": sub["atr14"].values.astype(np.float64),
            "m20": sub["mom_20d_z"].values.astype(np.float64),
            "m60": sub["mom_60d_z"].values.astype(np.float64),
            "hi": sub[f"hi_{ch_days}"].values.astype(np.float64),
            "lo": sub[f"lo_{ch_days}"].values.astype(np.float64),
        }

    def sw_r_fn(sym, d, sl_d):
        sw_l, sw_s, sw_m = swap_pts[sym]
        if sw_m != 1 or sl_d <= 0:
            return 0.0
        return ((sw_l if d == 1 else sw_s) * point_sz[sym]) / sl_d

    open_pos, pending, fri_saved, trades = {}, [], [], []
    equity = 1.0
    daily_eq = {}

    for i, d_val in enumerate(dates):
        ts_utc = pd.Timestamp(d_val, tz="UTC") + pd.Timedelta(hours=21)
        if monday_reenter and fri_saved:
            for it in fri_saved:
                pending.append(it)
            fri_saved = []

        if pending:
            pending.sort(key=lambda x: x[0], reverse=True)
            for prio, sym, d, sl_d in pending:
                if sym in open_pos: continue
                sa = arr[sym]
                if not sa["present"][i]: continue
                if friday_flat and sa["is_fri"][i]: continue
                if len(open_pos) >= 5: continue
                grp = ASSETS[sym]["grp"]
                if sum(1 for so in open_pos if ASSETS[so]["grp"] == grp) >= ASSETS[sym]["gmax"]: continue
                used_mrg = sum(p["mrg"] for p in open_pos.values())
                hc = (ASSETS[sym]["cost_px"] * cost_mult) / 2.0
                ep = sa["open"][i] + hc if d == 1 else sa["open"][i] - hc
                raw_nf = 0.01 * ep / sl_d
                if ASSETS[sym]["cls"] == "ETF":
                    nf = min(raw_nf, 0.18)
                    rf = nf * (sl_d / ep)
                    mf = nf
                else:
                    rf = 0.01
                    mf = raw_nf * ASSETS[sym]["margin_rate"]
                if used_mrg + mf > 0.60: continue
                open_pos[sym] = {"dir": d, "ep": ep, "sl_d": sl_d, "sl_p": ep - d * sl_d, "best": ep, "atr_e": sl_d / sl_mult, "rf": rf, "mrg": mf, "sw": 0.0, "eq_e": equity}
            pending = []

        to_c = []
        for sym, p in open_pos.items():
            sa = arr[sym]
            if not sa["present"][i]: continue
            hc = (ASSETS[sym]["cost_px"] * cost_mult) / 2.0
            d = p["dir"]
            # Rollover swap: Mon/Tue/Thu = 1x, Wed = 3x, Fri (if held over weekend) = 1x
            if not (friday_flat and sa["is_fri"][i]):
                mult_sw = 3.0 if sa["ny_wd"][i] == 2 else 1.0
                p["sw"] += mult_sw * sw_r_fn(sym, d, p["sl_d"])

            ex_r, ex_p = None, None
            # Check overnight gap past SL at open first!
            if d == 1 and (sa["open"][i] - hc) <= p["sl_p"]:
                ex_r, ex_p = "GAP_SL", sa["open"][i] - hc
            elif d == -1 and (sa["open"][i] + hc) >= p["sl_p"]:
                ex_r, ex_p = "GAP_SL", sa["open"][i] + hc
            elif d == 1:
                if (sa["low"][i] - hc) <= p["sl_p"]:
                    ex_r, ex_p = "SL", p["sl_p"]
                else:
                    if sa["high"][i] > p["best"]: p["best"] = sa["high"][i]
                    ns = p["best"] - tr_mult * p["atr_e"]
                    if ns > p["sl_p"]: p["sl_p"] = ns
            else:
                if (sa["high"][i] + hc) >= p["sl_p"]:
                    ex_r, ex_p = "SL", p["sl_p"]
                else:
                    if sa["low"][i] < p["best"]: p["best"] = sa["low"][i]
                    ns = p["best"] + tr_mult * p["atr_e"]
                    if ns < p["sl_p"]: p["sl_p"] = ns

            if ex_r is None and friday_flat and sa["is_fri"][i]:
                ex_p = (sa["close"][i] - hc) if d == 1 else (sa["close"][i] + hc)
                ex_r = "FRI"
                if monday_reenter:
                    # Re-queue if position hadn't been stopped out
                    fri_saved.append((1.0, sym, d, p["sl_d"]))

            if ex_r is not None:
                ar = (d * (ex_p - p["ep"]) / p["sl_d"] + p["sw"]) * (p["rf"] / 0.01)
                equity *= (1.0 + 0.01 * ar)
                trades.append({"exit_time": ts_utc, "r": ar})
                to_c.append(sym)
        for sym in to_c:
            del open_pos[sym]

        mtm = equity
        for sym, p in open_pos.items():
            sa = arr[sym]
            cp = sa["close"][i] if sa["present"][i] else sa["close_ffill"][i]
            hc = (ASSETS[sym]["cost_px"] * cost_mult) / 2.0
            exp = (cp - hc) if p["dir"] == 1 else (cp + hc)
            mtm += p["eq_e"] * p["rf"] * (p["dir"] * (exp - p["ep"]) / p["sl_d"] + p["sw"])
        daily_eq[ts_utc.floor("D")] = mtm

        for sym in syms:
            if sym in open_pos: continue
            sa = arr[sym]
            if not sa["present"][i]: continue
            if friday_flat and sa["ny_wd"][i] >= 3:  # Thu close enters Fri morning -> immediately liquidated Fri 15:45!
                continue
            m20, m60, av, hi, lo, cs = sa["m20"][i], sa["m60"][i], sa["atr"][i], sa["hi"][i], sa["lo"][i], sa["close"][i]
            if np.isnan(m20) or np.isnan(m60) or np.isnan(av) or np.isnan(hi) or av <= 0: continue
            mtr = 0.5 * m20 + 0.5 * m60
            sig = 1 if (cs > hi and mtr >= 0.30) else (-1 if (cs < lo and mtr <= -0.30) else 0)
            if sig == 0: continue
            sl_d = sl_mult * av
            sw = sw_r_fn(sym, sig, sl_d)
            if sw < -0.020 and abs(mtr) < 1.25: continue
            pending.append((abs(mtr) + 15.0 * sw, sym, sig, sl_d))

    return pd.Series(daily_eq).sort_index(), pd.DataFrame(trades)


def met(eq_s, tdf, s_dt, e_dt, ann=True):
    sub = eq_s[(eq_s.index >= pd.Timestamp(s_dt, tz="UTC")) & (eq_s.index <= pd.Timestamp(e_dt, tz="UTC"))]
    tr = tdf[(tdf["exit_time"] >= pd.Timestamp(s_dt, tz="UTC")) & (tdf["exit_time"] <= pd.Timestamp(e_dt, tz="UTC"))] if not tdf.empty else pd.DataFrame()
    r_d = sub.pct_change().fillna(0.0)
    eq_c = (1.0 + r_d).cumprod()
    yrs = max((sub.index[-1] - sub.index[0]).days / 365.25, 0.1)
    ret = ((float(eq_c.iloc[-1]) ** (1.0 / yrs) - 1.0) if ann else (float(eq_c.iloc[-1]) - 1.0)) * 100.0
    mdd = float(((eq_c.cummax() - eq_c) / eq_c.cummax() * 100.0).max())
    sr = float(r_d.mean() / (r_d.std() + 1e-12) * np.sqrt(252.0))
    return len(tr), ret, mdd, sr


def main():
    h1_p, d1_p, sw, pt = load_h1_and_d1_panels()
    runs = [
        ("1. H1 Chart (80h / 3.3d + D1 20/60d Trend) [Fri Flat - DEPLOYED]", lambda cm: sim_h1_engine(h1_p, sw, pt, cost_mult=cm)),
        ("2. D1 Chart (4d Equiv + D1 20/60d Trend)   [Fri Flat]",            lambda cm: sim_d1_engine(d1_p, sw, pt, ch_days=4,  sl_mult=1.5, tr_mult=2.5, friday_flat=True,  monday_reenter=False, cost_mult=cm)),
        ("3. D1 Chart (10d + D1 20/60d Trend)        [Fri Flat]",            lambda cm: sim_d1_engine(d1_p, sw, pt, ch_days=10, sl_mult=2.0, tr_mult=3.0, friday_flat=True,  monday_reenter=False, cost_mult=cm)),
        ("4. D1 Chart (20d + D1 20/60d Trend)        [Fri Flat]",            lambda cm: sim_d1_engine(d1_p, sw, pt, ch_days=20, sl_mult=2.0, tr_mult=3.0, friday_flat=True,  monday_reenter=False, cost_mult=cm)),
        ("5. D1 Chart (20d + D1 20/60d) [Fri Flat + Mon Re-Enter]",          lambda cm: sim_d1_engine(d1_p, sw, pt, ch_days=20, sl_mult=2.0, tr_mult=3.0, friday_flat=True,  monday_reenter=True,  cost_mult=cm)),
        ("6. [Ref: Violates Fri Rule] D1 20d Hold Over Weekends",            lambda cm: sim_d1_engine(d1_p, sw, pt, ch_days=20, sl_mult=2.0, tr_mult=3.0, friday_flat=False, monday_reenter=False, cost_mult=cm)),
    ]

    print("=" * 130)
    print("EMPIRICAL COMPARISON: H1 CHARTS vs D1 CHARTS ON DEPLOYED 10-ASSET UNIVERSE (ACTUAL MT5 SWAPS & 1:1 ETF MARGIN)")
    print("=" * 130)
    for cm in (1.0, 2.0):
        print(f"\n--- COST TIER: {cm:.0f}x BROKER SPREAD/SLIPPAGE + LIVE MT5 SWAPS ---")
        print(f"  {'Strategy / Chart Timeframe':<62} | {'IS(15-22) CAGR/SR':<19} | {'OOS(23-26) CAGR/MDD/SR':<25} | {'Last 1Y Ret'}")
        print("  " + "-" * 124)
        for lbl, fn in runs:
            eq, tr = fn(cm)
            _, cg_i, dd_i, sr_i = met(eq, tr, "2015-01-01", "2023-01-01", ann=True)
            nt_o, cg_o, dd_o, sr_o = met(eq, tr, "2023-01-01", "2026-11-18", ann=True)
            nt_1, rt_1, dd_1, sr_1 = met(eq, tr, "2025-11-18", "2026-11-18", ann=False)
            print(
                f"  {lbl:<62} | {cg_i:+6.2f}% / {sr_i:+5.2f}   | "
                f"{cg_o:+6.2f}% / {dd_o:4.1f}% / {sr_o:+5.2f} | {rt_1:+6.2f}% ({nt_1:3d}tr)"
            )


if __name__ == "__main__":
    main()
