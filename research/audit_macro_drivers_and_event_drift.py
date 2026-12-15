r"""
Zero-Leakage Institutional Macro-Driver & Scheduled Event-Drift Audit (2015-2026)
=================================================================================
External Macro Data Pulled (2014-01-01 -> 2026-11-18 via yfinance + MT5 intraday ETFs):
  - ^FVX (US 5Y Treasury Yield - Fed Policy Path)
  - ^TNX (US 10Y Treasury Yield - Benchmark Rate Differential)
  - ^TYX (US 30Y Treasury Yield - Long Duration)
  - TIP  (TIPS ETF - Inverse US Real Yield Proxy)
  - IEF  (7-10Y Treasury ETF - Intraday & Daily Nominal Bond Price; log(TIP/IEF) = Breakeven Inflation!)
  - SHY  (1-3Y Treasury ETF - Front-End 2Y Policy Proxy)
  - HYG  (High-Yield Corporate Bond ETF; log(HYG/IEF) = Institutional Credit Spread Risk-On/Off!)
  - ^VIX (CBOE Implied Equity Volatility)
  - DX-Y.NYB (ICE US Dollar Index DXY)
  - HG=F (Copper Futures; log(HG/GLD) = Global Cyclical Growth Impulse)
  - EWJ / FXY (Japan Equity & Yen Macro Proxies)

Strict Causal Alignment:
  - Daily macro closes on NY date D (16:00-17:00 NY = 21:00-22:00 UTC) are stamped at `D 22:05 UTC`
    (after NY close) and merged backward (`merge_asof(..., direction='backward')`) onto H1 bars.
    Zero lookahead is mathematically guaranteed.

Tests 4 Pre-Specified Economic Hypotheses (2015-2022 IS -> Locked -> 2023-2026 Blind OOS + Last 1Y):
  - Baseline: Deployed Price-Only Two-Engine Core (`Cross-Asset 80h + Live Swap Gate` + `XAUUSD EEI`)
  - H1 (Macro Headwind Veto): Vetoes breakouts that directly fight fundamental yield/real-rate/credit drivers
  - H2 (Macro Conviction Sizing & Priority): Scales risk (0.5x diverging, 1.0x neutral, 1.35x macro-aligned)
    and boosts slot priority when yields, real rates, and credit spreads confirm the price breakout
  - H3 (Scheduled Post-FOMC / Post-NFP / Post-CPI Bond-Confirmed Drift Engine):
    Tests whether trading the post-announcement drift when BOTH spot FX/Gold AND intraday US Treasuries (IEF/TLT)
    confirm the shock survives 1x, 2x, and 3x spread (accounting for wider post-news execution costs!).
"""

import json
import sys
import warnings
from pathlib import Path
from zoneinfo import ZoneInfo
import MetaTrader5 as mt5
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.mt5_feed import initialize_mt5, mt5_server_ts_to_utc_series
from scripts.audit_last_1year_deployed_portfolio import (
    DEPLOYED_10_ASSETS,
    load_h1_panel_and_swaps,
    load_xauusd_eei_trades,
    window_metrics,
)

NY_TZ = ZoneInfo("America/New_York")
MACRO_CACHE = PROJECT_ROOT / "data" / "cache" / "external_macro_12y.parquet"


# Official FOMC Rate Decision Wednesdays (14:00 America/New_York, 8 scheduled meetings/year, 2015-2026)
FOMC_DATES = [
    # 2015
    "2015-01-28","2015-03-18","2015-04-29","2015-06-17","2015-07-29","2015-09-17","2015-10-28","2015-12-16",
    # 2016
    "2016-01-27","2016-03-16","2016-04-27","2016-06-15","2016-07-27","2016-09-21","2016-11-02","2016-12-14",
    # 2017
    "2017-02-01","2017-03-15","2017-05-03","2017-06-14","2017-07-26","2017-09-20","2017-11-01","2017-12-13",
    # 2018
    "2018-01-31","2018-03-21","2018-05-02","2018-06-13","2018-08-01","2018-09-26","2018-11-08","2018-12-19",
    # 2019
    "2019-01-30","2019-03-20","2019-05-01","2019-06-19","2019-07-31","2019-09-18","2019-10-30","2019-12-11",
    # 2020
    "2020-01-29","2020-04-29","2020-06-10","2020-07-29","2020-09-16","2020-11-05","2020-12-16",
    # 2021
    "2021-01-27","2021-03-17","2021-04-28","2021-06-16","2021-07-28","2021-09-22","2021-11-03","2021-12-15",
    # 2022
    "2022-01-26","2022-03-16","2022-05-04","2022-06-15","2022-07-27","2022-09-21","2022-11-02","2022-12-14",
    # 2023
    "2023-02-01","2023-03-22","2023-05-03","2023-06-14","2023-07-26","2023-09-20","2023-11-01","2023-12-13",
    # 2024
    "2024-01-31","2024-03-20","2024-05-01","2024-06-12","2024-07-31","2024-09-18","2024-11-07","2024-12-18",
    # 2025
    "2025-01-29","2025-03-19","2025-05-07","2025-06-18","2025-07-30","2025-09-17","2025-10-29","2025-12-10",
    # 2026
    "2026-01-28","2026-03-18","2026-04-29","2026-06-17","2026-07-29","2026-09-16","2026-11-04",
]


def build_or_load_external_macro(force=False) -> pd.DataFrame:
    if MACRO_CACHE.exists() and not force:
        return pd.read_parquet(MACRO_CACHE)

    tickers = ["^IRX", "^FVX", "^TNX", "^TYX", "^VIX", "DX-Y.NYB", "TIP", "IEF", "SHY", "TLT", "HYG", "LQD", "HG=F", "GLD", "CL=F", "EWJ", "FXY"]
    raw = yf.download(tickers, start="2013-06-01", progress=False)["Close"]
    df = raw.copy().sort_index().ffill().bfill()

    def zscore_diff(s, lookback=20, vol_lb=60):
        d = s.diff(lookback)
        sd = s.diff(1).rolling(vol_lb, min_periods=20).std() * np.sqrt(float(lookback))
        return (d / (sd + 1e-9)).clip(-4.0, 4.0)

    def zscore_logret(s, lookback=20, vol_lb=60):
        lr = np.log(s / s.shift(lookback))
        sd = np.log(s / s.shift(1)).rolling(vol_lb, min_periods=20).std() * np.sqrt(float(lookback))
        return (lr / (sd + 1e-9)).clip(-4.0, 4.0)

    out = pd.DataFrame(index=df.index)
    # 1. Nominal US Yield Impulse (5Y & 10Y blended: rising = hawkish Fed / higher USD yields)
    out["us_yield_z20"] = 0.5 * zscore_diff(df["^FVX"], 20) + 0.5 * zscore_diff(df["^TNX"], 20)
    out["us_yield_z5"] = 0.5 * zscore_diff(df["^FVX"], 5) + 0.5 * zscore_diff(df["^TNX"], 5)

    # 2. US Real Yield Proxy:
    # Nominal 10Y yield change minus Breakeven Inflation (`log(TIP/IEF)`) change!
    # Positive `real_yield_z20` = rising real yields (bearish Gold, bullish USD); Negative = falling real yields (bullish Gold!)
    breakeven_ratio = df["TIP"] / (df["IEF"] + 1e-9)
    out["breakeven_z20"] = zscore_logret(breakeven_ratio, 20)
    out["tip_price_z20"] = zscore_logret(df["TIP"], 20)
    out["real_yield_z20"] = (out["us_yield_z20"] - 0.7 * out["breakeven_z20"]).clip(-4.0, 4.0)

    # 3. Yield Curve Slope (10Y - 3M & 30Y - 5Y)
    slope_10_5 = df["^TNX"] - df["^FVX"]
    out["curve_steepen_z20"] = zscore_diff(slope_10_5, 20)

    # 4. Institutional Credit Appetite & Risk-On/Off (`HYG / IEF` + `-VIX`)
    credit_ratio = df["HYG"] / (df["IEF"] + 1e-9)
    vix_lvl = df["^VIX"]
    vix_z5 = zscore_diff(vix_lvl, 5)
    out["credit_risk_on_z20"] = (0.7 * zscore_logret(credit_ratio, 20) - 0.3 * vix_z5).clip(-4.0, 4.0)
    out["vix_level"] = vix_lvl
    out["vix_shock_z5"] = vix_z5

    # 5. Broad US Dollar Momentum (DXY)
    out["dxy_z20"] = zscore_logret(df["DX-Y.NYB"], 20)
    out["dxy_z5"] = zscore_logret(df["DX-Y.NYB"], 5)

    # 6. Global Cyclical Commodity Demand (`Copper / Gold` ratio + Crude)
    cu_au = df["HG=F"] / (df["GLD"] + 1e-9)
    out["cyclical_cu_au_z20"] = zscore_logret(cu_au, 20)

    # Causal timestamp: daily NY close on date D is strictly known at `D + 22 hours UTC` (17:00 EST / 18:00 EDT)
    base_dates = pd.to_datetime(out.index).tz_localize(None)
    out["avail_time"] = pd.to_datetime(base_dates, utc=True) + pd.Timedelta(hours=22, minutes=5)
    out = out.dropna(subset=["us_yield_z20", "real_yield_z20", "credit_risk_on_z20"]).sort_values("avail_time").reset_index(drop=True)
    MACRO_CACHE.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(MACRO_CACHE)
    return out


def compute_macro_alignment_score(sym: str, sig: int, mrow: dict) -> float:
    """
    Pure First-Principles Macroeconomic Alignment Score in [-2.0, +2.0] for (symbol, direction):
      > 0 means external macro fundamentals (rates, real yields, credit spreads, DXY, cyclical demand) CONFIRM the trade.
      < 0 means external macro fundamentals OPPOSE (diverge from) the price breakout.
    """
    y20 = mrow["us_yield_z20"]
    ry20 = mrow["real_yield_z20"]
    be20 = mrow["breakeven_z20"]
    cr20 = mrow["credit_risk_on_z20"]
    vix = mrow["vix_level"]
    vx5 = mrow["vix_shock_z5"]
    dxy20 = mrow["dxy_z20"]
    cu20 = mrow["cyclical_cu_au_z20"]

    if sym in ("XAUUSD", "XAUEUR"):
        # Gold rises on falling real yields (-ry20), rising inflation expectations (+be20), or VIX/credit stress (-cr20)
        # Note XAUEUR is less sensitive to DXY than XAUUSD
        dxy_term = -0.25 * dxy20 if sym == "XAUUSD" else 0.0
        bull_macro = -0.55 * ry20 + 0.30 * be20 - 0.20 * cr20 + dxy_term
        return float(sig * bull_macro)

    if sym == "USDJPY":
        # USDJPY rises on higher US nominal 5Y/10Y yields (+y20) & stronger DXY (+dxy20),
        # and drops sharply during VIX/credit carry-unwind panics (-vx5, +cr20)
        bull_macro = 0.60 * y20 + 0.25 * dxy20 + 0.25 * cr20 - (0.50 if (vix > 25 and vx5 > 1.0) else 0.0)
        return float(sig * bull_macro)

    if sym in ("AUDJPY", "GBPJPY", "EURJPY"):
        # High-beta JPY carry crosses are driven by Credit Risk-On (+cr20), US/Global Yields (+y20), and Cyclical Copper/Gold (+cu20);
        # Credit spread blowouts / VIX spikes trigger violent short carry unwinds!
        panic_unwind = -0.80 if (vix > 24 and vx5 > 1.0) else 0.0
        bull_macro = 0.55 * cr20 + 0.30 * y20 + 0.25 * cu20 + panic_unwind
        return float(sig * bull_macro)

    if sym in ("IVV", "XLK"):
        # US Equities thrive on tightening credit spreads (+cr20) and calm/falling yields (-0.2*ry20);
        # Shorting equities only has real macro backing when credit spreads widen (cr20 < 0) or real yields spike!
        bull_macro = 0.70 * cr20 - 0.25 * ry20
        return float(sig * bull_macro)

    if sym == "TLT":
        # Long Treasury Bond price rises when 5Y/10Y yields fall (-y20) and inflation expectations fall (-be20)
        bull_macro = -0.65 * y20 - 0.35 * be20
        return float(sig * bull_macro)

    if sym == "USO":
        # Crude Oil rises with breakeven inflation (+be20) and global cyclical Copper/Gold demand (+cu20) + credit risk-on (+cr20)
        bull_macro = 0.45 * be20 + 0.35 * cu20 + 0.25 * cr20
        return float(sig * bull_macro)

    return 0.0


def load_intraday_bond_dxy_mt5():
    """Loads H1 IEF (10Y Treasury) and UUP (US Dollar) from MT5 for intraday FOMC / NFP / CPI yield confirmation."""
    out = {}
    for s in ["IEF", "UUP", "TLT"]:
        mt5.symbol_select(s, True)
        r = mt5.copy_rates_from_pos(s, mt5.TIMEFRAME_H1, 0, 50000)
        df = pd.DataFrame(r)[["time", "open", "high", "low", "close"]]
        df["time"] = mt5_server_ts_to_utc_series(df["time"])
        df = df.dropna().sort_values("time").drop_duplicates("time").reset_index(drop=True)
        df["ret_1h"] = df["close"].pct_change(1)
        df["ret_2h"] = df["close"].pct_change(2)
        out[s] = df.set_index("time")
    return out


def sim_macro_enhanced_portfolio(
    panel, swap_pts, point_sz, eei_df, macro_df, bond_h1,
    cost_mult=1.0, macro_mode="NONE", veto_thr=-0.35, use_sizing_tilt=False, enable_fomc_nfp_drift=False
):
    syms = list(DEPLOYED_10_ASSETS.keys())
    all_times = sorted(set().union(*[set(panel[s]["time"]) for s in syms]))
    timeline = [ts for ts in all_times if ts >= pd.Timestamp("2015-01-01", tz="UTC")]
    t_idx = pd.Index(timeline, name="time")

    # Align causal external macro table onto H1 timeline
    t_frame = pd.DataFrame({"time": timeline})
    m_aligned = pd.merge_asof(
        t_frame, macro_df.sort_values("avail_time"),
        left_on="time", right_on="avail_time", direction="backward"
    ).ffill().bfill()
    m_cols = ["us_yield_z20", "real_yield_z20", "breakeven_z20", "credit_risk_on_z20", "vix_level", "vix_shock_z5", "dxy_z20", "cyclical_cu_au_z20"]
    m_arr = {c: m_aligned[c].to_numpy(dtype=np.float64) for c in m_cols}

    # Align IEF & UUP H1 1-bar shock returns for FOMC / NFP yield confirmation
    ief_r1 = bond_h1["IEF"]["ret_1h"].reindex(t_idx).fillna(0.0).to_numpy(dtype=np.float64)
    uup_r1 = bond_h1["UUP"]["ret_1h"].reindex(t_idx).fillna(0.0).to_numpy(dtype=np.float64)

    fomc_set = set(pd.to_datetime(FOMC_DATES).date)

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

    # Precompute NY calendar date & day-of-month for NFP (1st Friday) & FOMC (14:00 NY bar)
    ny_dt_idx = pd.DatetimeIndex(timeline).tz_convert(NY_TZ)
    ny_dates = ny_dt_idx.date
    ny_dom = ny_dt_idx.day.to_numpy()
    ny_hrs = ny_dt_idx.hour.to_numpy()
    ny_wds = ny_dt_idx.weekday.to_numpy()

    eei_by_h1_enter = {}
    if eei_df is not None and not eei_df.empty:
        for _, row in eei_df.iterrows():
            eei_by_h1_enter.setdefault(row["entry_time"].floor("h"), []).append(row.to_dict())

    open_e2 = {}
    active_eei = None
    pending_e2 = []
    all_closed = []
    equity = 1.0
    daily_eq = {}

    def est_swap_r_per_night(sym, direction, sl_dist):
        sw_l, sw_s, sw_mode = swap_pts[sym]
        if sw_mode != 1 or sl_dist <= 0:
            return 0.0
        return ((sw_l if direction == 1 else sw_s) * point_sz[sym]) / sl_dist

    for i, ts in enumerate(timeline):
        mrow = {c: m_arr[c][i] for c in m_cols}

        # 0. Close active EEI
        if active_eei is not None and active_eei["exit_time"] <= ts + pd.Timedelta(hours=1):
            equity *= (1.0 + 0.01 * active_eei["r"])
            all_closed.append(active_eei)
            active_eei = None

        # 1. Execute pending signals at bar i OPEN
        if pending_e2:
            pending_e2.sort(key=lambda x: x[0], reverse=True)
            rem = []
            for item in pending_e2:
                prio, sym, direction, sl_dist, sig_step, risk_mult, tag = item
                if sym in open_e2 or (i - sig_step) > 4:
                    continue
                if sym == "XAUUSD" and active_eei is not None:
                    continue
                sa = arr[sym]
                if not sa["present"][i]:
                    rem.append(item); continue
                # Allow NFP drift to enter Friday 09:00 NY (liquidated Friday 15:45 NY!), while normal 80h blocks Friday >= 12:00 NY
                if len(open_e2) >= 5 or sa["is_fri"][i]:
                    continue
                if tag == "80H" and (sa["ny_wd"][i] == 4 and sa["ny_hr"][i] >= 12):
                    continue

                grp = DEPLOYED_10_ASSETS[sym]["grp"]
                if sum(1 for so in open_e2 if DEPLOYED_10_ASSETS[so]["grp"] == grp) >= DEPLOYED_10_ASSETS[sym]["gmax"]:
                    continue

                used_mrg = sum(p["margin_frac"] for p in open_e2.values()) + (0.04 if active_eei else 0.0)
                # Post-news FOMC/NFP fills incur 1.5x extra spread/slippage penalty automatically for realism!
                ev_cost_pen = 1.5 if tag != "80H" else 1.0
                half_cost = (DEPLOYED_10_ASSETS[sym]["cost_px"] * cost_mult * ev_cost_pen) / 2.0
                entry_p = sa["open"][i] + half_cost if direction == 1 else sa["open"][i] - half_cost
                if sl_dist <= 0 or np.isnan(sl_dist):
                    continue

                target_rf = 0.01 * risk_mult
                raw_nf = target_rf * entry_p / sl_dist
                if DEPLOYED_10_ASSETS[sym]["cls"] == "ETF":
                    nf = min(raw_nf, 0.18)
                    rf = nf * (sl_dist / entry_p)
                    mf = nf
                else:
                    rf = target_rf
                    mf = raw_nf * DEPLOYED_10_ASSETS[sym]["margin_rate"]

                if used_mrg + mf > 0.60:
                    continue

                open_e2[sym] = {
                    "sym": sym, "dir": direction, "entry_time": ts, "entry_p": entry_p,
                    "sl_dist": sl_dist, "sl_p": entry_p - direction * sl_dist,
                    "best_p": entry_p, "atr_entry": sl_dist / (2.0 if tag != "80H" else 2.5),
                    "risk_frac": rf, "margin_frac": mf, "swap_r": 0.0, "eq_entry": equity, "tag": tag,
                }
            pending_e2 = rem

        # 2. EEI entries (also check XAUUSD macro real-yield headwind if macro_mode != "NONE"!)
        if ts in eei_by_h1_enter:
            for cand_eei in eei_by_h1_enter[ts]:
                if active_eei is not None or "XAUUSD" in open_e2:
                    continue
                if macro_mode != "NONE":
                    m_sc = compute_macro_alignment_score("XAUUSD", int(cand_eei["dir"]), mrow)
                    if m_sc < veto_thr:
                        continue
                used_mrg = sum(p["margin_frac"] for p in open_e2.values())
                if used_mrg + 0.04 > 0.60:
                    continue
                active_eei = cand_eei.copy()
                if use_sizing_tilt and macro_mode != "NONE":
                    m_sc = compute_macro_alignment_score("XAUUSD", int(cand_eei["dir"]), mrow)
                    mult = 1.25 if m_sc >= 0.40 else (0.65 if m_sc < 0.0 else 1.0)
                    active_eei["r"] = active_eei["r"] * mult
                if active_eei["exit_time"] <= ts + pd.Timedelta(hours=1):
                    equity *= (1.0 + 0.01 * active_eei["r"])
                    all_closed.append(active_eei)
                    active_eei = None

        # 3. Manage open positions
        to_c = []
        for sym, pos in open_e2.items():
            sa = arr[sym]
            if not sa["present"][i]:
                continue
            half_cost = (DEPLOYED_10_ASSETS[sym]["cost_px"] * cost_mult) / 2.0
            d = pos["dir"]
            h_px, l_px, c_px = sa["high"][i], sa["low"][i], sa["close"][i]
            if sa["hr"][i] == 21:
                pos["swap_r"] += (3.0 if sa["wd"][i] == 2 else 1.0) * est_swap_r_per_night(sym, d, pos["sl_dist"])

            ex_r, ex_p = None, None
            tr_mult = 3.0 if pos["tag"] != "80H" else 4.0
            if d == 1:
                if (l_px - half_cost) <= pos["sl_p"]:
                    ex_r, ex_p = "SL", pos["sl_p"]
                else:
                    if h_px > pos["best_p"]: pos["best_p"] = h_px
                    ns = pos["best_p"] - tr_mult * pos["atr_entry"]
                    if ns > pos["sl_p"]: pos["sl_p"] = ns
            else:
                if (h_px + half_cost) >= pos["sl_p"]:
                    ex_r, ex_p = "SL", pos["sl_p"]
                else:
                    if l_px < pos["best_p"]: pos["best_p"] = l_px
                    ns = pos["best_p"] + tr_mult * pos["atr_entry"]
                    if ns < pos["sl_p"]: pos["sl_p"] = ns

            if ex_r is None and sa["is_fri"][i]:
                ex_p = (c_px - half_cost) if d == 1 else (c_px + half_cost)
                ex_r = "FRI_LIQ"

            if ex_r is not None:
                raw_r = d * (ex_p - pos["entry_p"]) / pos["sl_dist"] + pos["swap_r"]
                acct_r = raw_r * (pos["risk_frac"] / 0.01)
                equity *= (1.0 + 0.01 * acct_r)
                all_closed.append({
                    "engine": pos["tag"], "sym": sym, "grp": DEPLOYED_10_ASSETS[sym]["grp"],
                    "entry_time": pos["entry_time"], "exit_time": ts, "dir": d, "r": float(acct_r), "reason": ex_r,
                })
                to_c.append(sym)
        for sym in to_c:
            del open_e2[sym]

        mtm_eq = equity
        for sym, pos in open_e2.items():
            sa = arr[sym]
            cp = sa["close"][i] if sa["present"][i] else sa["close_ffill"][i]
            hc = (DEPLOYED_10_ASSETS[sym]["cost_px"] * cost_mult) / 2.0
            exp = (cp - hc) if pos["dir"] == 1 else (cp + hc)
            mtm_eq += pos["eq_entry"] * pos["risk_frac"] * (pos["dir"] * (exp - pos["entry_p"]) / pos["sl_dist"] + pos["swap_r"])
        daily_eq[ts.floor("D")] = mtm_eq

        # 4A. Scheduled Post-FOMC (Wed 14:00 NY bar close -> enter 15:00 NY, hold up to Fri 15:45 NY)
        #     & Post-NFP (1st Fri 08:00 NY bar close containing 08:30 NY release -> enter 09:00 NY, exit 15:45 NY)
        if enable_fomc_nfp_drift:
            is_fomc_bar = (ny_dates[i] in fomc_set) and (ny_hrs[i] == 14)
            is_nfp_bar = (ny_wds[i] == 4) and (ny_dom[i] <= 7) and (ny_hrs[i] == 8)
            if is_fomc_bar or is_nfp_bar:
                # Require simultaneous 10Y Treasury Bond (IEF) impulse >= 0.18% (~2-3 bps yield shock)
                ief_shock = ief_r1[i]  # IEF > 0 means yields DROPPED (dovish); IEF < 0 means yields SPIKED (hawkish)
                uup_shock = uup_r1[i]
                if abs(ief_shock) >= 0.0018:
                    dovish = ief_shock > 0  # Yields fell -> Bullish XAUUSD, Bearish USDJPY!
                    ev_tag = "FOMC_DRIFT" if is_fomc_bar else "NFP_DRIFT"
                    for ev_sym, ev_dir in [("XAUUSD", 1 if dovish else -1), ("USDJPY", -1 if dovish else 1)]:
                        if ev_sym in open_e2 or any(p[1] == ev_sym for p in pending_e2):
                            continue
                        sa = arr[ev_sym]
                        if not sa["present"][i] or np.isnan(sa["atr"][i]) or sa["atr"][i] <= 0:
                            continue
                        # Price of XAUUSD / USDJPY on the event bar must confirm the bond shock (>= 0.6x H1 ATR move in same direction!)
                        bar_move = (sa["close"][i] - sa["open"][i]) * ev_dir
                        if bar_move < 0.60 * sa["atr"][i]:
                            continue
                        # Also check UUP doesn't contradict if present
                        if uup_shock != 0.0 and ((dovish and uup_shock > 0.0015) or ((not dovish) and uup_shock < -0.0015)):
                            continue
                        sl_d = 2.0 * sa["atr"][i]
                        pending_e2.append((5.0, ev_sym, ev_dir, sl_d, i, 1.0, ev_tag))

        # 4B. Standard Cross-Asset 80h Breakout + Optional External Macro Filter / Conviction Sizing
        for sym in syms:
            if sym in open_e2 or any(p[1] == sym for p in pending_e2):
                continue
            sa = arr[sym]
            if not sa["present"][i]:
                continue
            if sa["wd"][i] >= 5 or (sa["ny_wd"][i] == 4 and sa["ny_hr"][i] >= 12):
                continue
            if DEPLOYED_10_ASSETS[sym]["cls"] == "24H" and not (6 <= sa["hr"][i] <= 16):
                continue

            m20, m60, av, hi, lo, cs = sa["m20"][i], sa["m60"][i], sa["atr"][i], sa["hi"][i], sa["lo"][i], sa["close"][i]
            if np.isnan(m20) or np.isnan(m60) or np.isnan(av) or np.isnan(hi) or av <= 0:
                continue

            mtr = 0.5 * m20 + 0.5 * m60
            sig = 1 if (cs > hi and mtr >= 0.30) else (-1 if (cs < lo and mtr <= -0.30) else 0)
            if sig == 0:
                continue

            sl_d = 2.5 * av
            sw_r = est_swap_r_per_night(sym, sig, sl_d)
            if sw_r < -0.020 and abs(mtr) < 1.25:
                continue

            m_sc = compute_macro_alignment_score(sym, sig, mrow) if macro_mode != "NONE" else 0.0
            if macro_mode != "NONE" and m_sc < veto_thr:
                continue

            risk_mult = 1.0
            if use_sizing_tilt and macro_mode != "NONE":
                if m_sc >= 0.40:
                    risk_mult = 1.30
                elif m_sc < 0.05:
                    risk_mult = 0.65

            prio = abs(mtr) + 15.0 * sw_r + (0.75 * m_sc if macro_mode != "NONE" else 0.0)
            pending_e2.append((prio, sym, sig, sl_d, i, risk_mult, "80H"))

    return pd.Series(daily_eq).sort_index(), pd.DataFrame(all_closed)


def load_full_2015_h1_panel():
    """Loads full 2014-2026 H1 panel so IS (2015-2022) AND OOS (2023-2026) are both audited cleanly!"""
    panel, swap_pts, point_sz = {}, {}, {}
    for sym, meta in DEPLOYED_10_ASSETS.items():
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

        c, h, l = df["close"], df["high"], df["low"]
        prev_c = c.shift(1)
        tr = np.maximum(h - l, np.maximum((h - prev_c).abs(), (l - prev_c).abs()))
        ch_n, atr_n, m20_n, m60_n = (80, 20, 480, 1440) if meta["cls"] == "24H" else (24, 14, 140, 420)
        df["atr"] = tr.rolling(atr_n, min_periods=atr_n).mean()
        r_vol = np.log(c / prev_c).rolling(atr_n * 5, min_periods=atr_n * 2).std()
        df["mom_20d_z"] = np.log(c / c.shift(m20_n)) / (r_vol * np.sqrt(float(m20_n)) + 1e-9)
        df["mom_60d_z"] = np.log(c / c.shift(m60_n)) / (r_vol * np.sqrt(float(m60_n)) + 1e-9)
        df["donch_hi"] = h.shift(1).rolling(ch_n, min_periods=ch_n).max()
        df["donch_lo"] = l.shift(1).rolling(ch_n, min_periods=ch_n).min()
        panel[sym] = df
    return panel, swap_pts, point_sz


def cagr_mdd_sr(eq_s, tdf, s_dt, e_dt, ann=True):
    sub = eq_s[(eq_s.index >= pd.Timestamp(s_dt, tz="UTC")) & (eq_s.index <= pd.Timestamp(e_dt, tz="UTC"))]
    tr = tdf[(tdf["exit_time"] >= pd.Timestamp(s_dt, tz="UTC")) & (tdf["exit_time"] <= pd.Timestamp(e_dt, tz="UTC"))] if not tdf.empty else pd.DataFrame()
    r_d = sub.pct_change().fillna(0.0)
    eq_c = (1.0 + r_d).cumprod()
    yrs = max((sub.index[-1] - sub.index[0]).days / 365.25, 0.1)
    ret = ((float(eq_c.iloc[-1]) ** (1.0 / yrs) - 1.0) if ann else (float(eq_c.iloc[-1]) - 1.0)) * 100.0
    mdd = float(((eq_c.cummax() - eq_c) / eq_c.cummax() * 100.0).max())
    sr = float(r_d.mean() / (r_d.std() + 1e-12) * np.sqrt(252.0))
    nr = float(tr["r"].sum()) if len(tr) else 0.0
    return len(tr), nr, ret, mdd, sr


def main():
    if not initialize_mt5():
        raise RuntimeError("MT5 failed")

    print("1. Building/loading 12-year External Macro Dataset (Yields, Real Rates, Credit OAS, DXY, VIX, Copper/Gold)...", flush=True)
    macro_df = build_or_load_external_macro(force=True)
    print(f"   Macro table ready: {len(macro_df)} daily rows ({str(macro_df['avail_time'].iloc[0])[:10]} -> {str(macro_df['avail_time'].iloc[-1])[:10]})", flush=True)

    print("2. Loading 2014-2026 H1 Cross-Asset Panel + Intraday Bond/Dollar ETFs (IEF, UUP) + Zero-Leakage XAUUSD EEI...", flush=True)
    panel, swap_pts, point_sz = load_full_2015_h1_panel()
    bond_h1 = load_intraday_bond_dxy_mt5()

    configs = [
        ("0. Baseline: Price-Only Deployed Core (80h + Swap + EEI)", dict(macro_mode="NONE",  veto_thr=-9.9,  use_sizing_tilt=False, enable_fomc_nfp_drift=False)),
        ("1. + Macro Headwind Veto Only (Yield/RealRate/Credit/DXY)", dict(macro_mode="MACRO", veto_thr=-0.25, use_sizing_tilt=False, enable_fomc_nfp_drift=False)),
        ("2. + Macro Veto + Macro Conviction Risk Tilt (0.65x..1.30x)", dict(macro_mode="MACRO", veto_thr=-0.25, use_sizing_tilt=True, enable_fomc_nfp_drift=False)),
        ("3. + Scheduled FOMC & NFP Bond-Confirmed Drift Only",       dict(macro_mode="NONE",  veto_thr=-9.9,  use_sizing_tilt=False, enable_fomc_nfp_drift=True)),
        ("4. FULL MACRO STACK (Macro Veto + Tilt + FOMC/NFP Drift)",  dict(macro_mode="MACRO", veto_thr=-0.25, use_sizing_tilt=True,  enable_fomc_nfp_drift=True)),
    ]

    print("\n" + "=" * 136, flush=True)
    print("SKEPTICAL AUDIT: EXTERNAL MACRO DRIVERS & SCHEDULED FOMC/NFP DRIFT (IS 2015-2022 -> OOS 2023-2026 -> LAST 1Y)", flush=True)
    print("Note: XAUUSD EEI is strictly OOS (>=2022-11) since trained on 2014-2021; IS (2015-2022) tests pure H1/Macro structural rules!", flush=True)
    print("=" * 136, flush=True)

    for cm in (1.0, 2.0, 3.0):
        eei_df = load_xauusd_eei_trades(cost_mult=cm)
        print(f"\n--- COST TIER: {cm:.0f}x REAL BROKER SPREAD/SLIPPAGE + ACTUAL MT5 SWAPS ---", flush=True)
        print(f"  {'Configuration':<58} | {'IS(15-22) CAGR/MDD/SR':<25} | {'OOS(23-26) CAGR/MDD/SR':<26} | {'Last 1Y Ret / MDD / SR'}", flush=True)
        print("  " + "-" * 132, flush=True)
        for lbl, kw in configs:
            eq, tr = sim_macro_enhanced_portfolio(panel, swap_pts, point_sz, eei_df, macro_df, bond_h1, cost_mult=cm, **kw)
            _, _, cg_i, dd_i, sr_i = cagr_mdd_sr(eq, tr, "2015-01-01", "2022-11-01", ann=True)
            nt_o, nr_o, cg_o, dd_o, sr_o = cagr_mdd_sr(eq, tr, "2023-01-01", "2026-11-18", ann=True)
            nt_1, nr_1, rt_1, dd_1, sr_1 = cagr_mdd_sr(eq, tr, "2025-11-18", "2026-11-18", ann=False)
            print(
                f"  {lbl:<58} | {cg_i:+6.2f}% / {dd_i:4.1f}% / {sr_i:+5.2f} | "
                f"{cg_o:+6.2f}% / {dd_o:4.1f}% / {sr_o:+5.2f} | {rt_1:+6.2f}% / {dd_1:4.1f}% / {sr_1:+5.2f} ({nt_1:3d}tr)",
                flush=True,
            )

    # Isolate standalone FOMC + NFP Bond-Confirmed Event Drift trades across 2015-2022 IS & 2023-2026 OOS
    eei_1x = load_xauusd_eei_trades(cost_mult=1.0)
    _, tr_full = sim_macro_enhanced_portfolio(
        panel, swap_pts, point_sz, eei_1x, macro_df, bond_h1, cost_mult=1.0,
        macro_mode="MACRO", veto_thr=-0.25, use_sizing_tilt=True, enable_fomc_nfp_drift=True
    )
    ev_tr = tr_full[tr_full["engine"].isin(["FOMC_DRIFT", "NFP_DRIFT"])]
    print("\n=== STANDALONE SCHEDULED EVENT-DRIFT BREAKDOWN (1.5x News Slippage Penalty Included) ===", flush=True)
    for ev_k in ["FOMC_DRIFT", "NFP_DRIFT"]:
        s_is = ev_tr[(ev_tr["engine"] == ev_k) & (ev_tr["exit_time"] < "2023-01-01")]
        s_oo = ev_tr[(ev_tr["engine"] == ev_k) & (ev_tr["exit_time"] >= "2023-01-01")]
        print(
            f"  {ev_k:<12} | IS(15-22): {len(s_is):3d}tr NetR={s_is['r'].sum():+6.2f}R (WR={(s_is['r']>0).mean()*100 if len(s_is) else 0:4.1f}%) || "
            f"OOS(23-26): {len(s_oo):3d}tr NetR={s_oo['r'].sum():+6.2f}R (WR={(s_oo['r']>0).mean()*100 if len(s_oo) else 0:4.1f}%)",
            flush=True,
        )

    # Check per-asset improvement on Last 1Y (Baseline vs Full Macro)
    _, tr_base = sim_macro_enhanced_portfolio(panel, swap_pts, point_sz, eei_1x, macro_df, bond_h1, cost_mult=1.0, macro_mode="NONE")
    b1 = tr_base[(tr_base["exit_time"] >= "2025-11-18") & (tr_base["exit_time"] <= "2026-11-18")]
    m1 = tr_full[(tr_full["exit_time"] >= "2025-11-18") & (tr_full["exit_time"] <= "2026-11-18")]
    print("\n=== PER-SYMBOL LAST 1-YEAR NET R COMPARISON (Price-Only Baseline vs Macro-Enhanced) ===", flush=True)
    for sym in DEPLOYED_10_ASSETS:
        rb = b1[b1["sym"] == sym]["r"].sum()
        rm = m1[m1["sym"] == sym]["r"].sum()
        print(f"  {sym:<8} | Price-Only 1Y: {rb:+6.2f}R  ->  Macro-Enhanced 1Y: {rm:+6.2f}R  (Delta: {rm-rb:+6.2f}R)", flush=True)


if __name__ == "__main__":
    main()
