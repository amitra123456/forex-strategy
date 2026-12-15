r"""
Round 2 — Stage 2: Full Skeptical Quant Audit of Locked C9 Strategy vs Original T12 & Baselines
===============================================================================================
Locked C9 Specification (frozen from 2015-2022 IS tournament after 14 Round-2 trials / 33 cumulative session trials):
  - Entry: H1 close breaks prior 240-hour (10-trading-day / 2-week) high/low (Mon-Thu 06:00-16:00 UTC)
  - Trend Gate: Equal-weight 20d + 60d + 120d volatility-normalized return z-score > +0.30 (long) or < -0.30 (short)
  - Execution: Next H1 bar OPEN +/- half round-turn cost
  - Sizing & Stops: 1.0% equity risk; initial stop = 3.0 * H1 ATR(120) [5-day diurnal-unbiased ATR];
    continuous trailing stop = 5.0 * H1 ATR(120) from highest high / lowest low; no breakeven jump
  - Portfolio & Schedule: Max 4 concurrent positions, max 2 sharing any currency, mandatory Friday 15:45 NY cash flat,
    Sunday reopen blackout until Monday 00:00 UTC.

Evaluated on:
  1. Original 8 Design Pairs (stitched with live MT5 through 2026-11-17):
     - Full (2015-2026), IS (2015-2022), Post-Inspection Holdout (2023-2026), Sub-P1 (2023-2024), Sub-P2 (2025-2026)
  2. Virgin 8 Unseen Out-of-Universe MT5 Assets (USDCHF, NZDUSD, AUDJPY, EURGBP, CADJPY, CHFJPY, EURAUD, XAGUSD):
     - Never loaded in Round 1 or Round 2 Stage 1! Tested on Full (2015-2026), 2015-2022, and Virgin OOS (2023-2026).
"""

import gc
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import MetaTrader5 as mt5
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.mt5_feed import initialize_mt5, mt5_server_ts_to_utc_series
from research.round2_stage1_is_improvements_2015_2022 import UNIVERSE_8, POLICY_RATES, annual_carry_rate

NY_TZ = ZoneInfo("America/New_York")

TBILL_ANNUAL_RATE = {
    2014: 0.0003, 2015: 0.0005, 2016: 0.0032, 2017: 0.0093, 2018: 0.0194,
    2019: 0.0206, 2020: 0.0035, 2021: 0.0004, 2022: 0.0202, 2023: 0.0507,
    2024: 0.0503, 2025: 0.0410, 2026: 0.0365,
}

UNSEEN_UNIVERSE_8 = {
    "USDCHF": {"pip": 10000.0, "cost_1x": 1.0, "base": "USD", "quote": "CHF"},
    "NZDUSD": {"pip": 10000.0, "cost_1x": 1.2, "base": "NZD", "quote": "USD"},
    "AUDJPY": {"pip": 100.0,   "cost_1x": 1.5, "base": "AUD", "quote": "JPY"},
    "EURGBP": {"pip": 10000.0, "cost_1x": 1.0, "base": "EUR", "quote": "GBP"},
    "CADJPY": {"pip": 100.0,   "cost_1x": 1.6, "base": "CAD", "quote": "JPY"},
    "CHFJPY": {"pip": 100.0,   "cost_1x": 1.8, "base": "CHF", "quote": "JPY"},
    "EURAUD": {"pip": 10000.0, "cost_1x": 1.8, "base": "EUR", "quote": "AUD"},
    "XAGUSD": {"pip": 100.0,   "cost_1x": 3.0, "base": "XAG", "quote": "USD"},  # pip=0.01 ($0.03 = 3.0 cents cost)
}


def compute_h1_features(h1: pd.DataFrame, channels=(80, 160, 200, 240, 300, 360)) -> pd.DataFrame:
    h1 = h1.sort_values("time").drop_duplicates("time").reset_index(drop=True)
    ny_h1 = h1["time"].dt.tz_convert(NY_TZ)
    h1["is_friday_exit_bar"] = (ny_h1.dt.weekday == 4) & (ny_h1.dt.hour == 15)
    h1["utc_hour"] = h1["time"].dt.hour
    h1["utc_weekday"] = h1["time"].dt.weekday

    c, h, l = h1["close"], h1["high"], h1["low"]
    prev_c = c.shift(1)
    tr = np.maximum(h - l, np.maximum((h - prev_c).abs(), (l - prev_c).abs()))
    h1["atr20"] = tr.rolling(20, min_periods=20).mean()
    h1["atr120"] = tr.rolling(120, min_periods=120).mean()

    hourly_vol = np.log(c / prev_c).rolling(120, min_periods=60).std()
    h1["mom_20d_z"] = np.log(c / c.shift(480)) / (hourly_vol * np.sqrt(480.0) + 1e-9)
    h1["mom_60d_z"] = np.log(c / c.shift(1440)) / (hourly_vol * np.sqrt(1440.0) + 1e-9)
    h1["mom_120d_z"] = np.log(c / c.shift(2880)) / (hourly_vol * np.sqrt(2880.0) + 1e-9)
    h1["sma_200d"] = c.rolling(4800, min_periods=2400).mean()

    for n_ch in channels:
        h1[f"donch_hi_{n_ch}"] = h.shift(1).rolling(n_ch, min_periods=n_ch).max()
        h1[f"donch_lo_{n_ch}"] = l.shift(1).rolling(n_ch, min_periods=n_ch).min()
    return h1


def load_design_8_full_with_sanity():
    """Loads 2014-2026 M15 parquets + stitches live MT5 M15 through 2026-11-17, running price sanity check."""
    if not initialize_mt5():
        raise RuntimeError("MT5 connection required for live stitch & unseen asset pull.")

    print("=== CHECK 1: DATA COVERAGE & OVERLAPPING PRICE SANITY (Parquet vs Live MT5) ===")
    panel = {}
    for sym, meta in UNIVERSE_8.items():
        m15 = pq.read_table(
            PROJECT_ROOT / meta["proc"],
            columns=["time", "open", "high", "low", "close"],
        ).to_pandas()
        m15["time"] = pd.to_datetime(m15["time"], utc=True)
        max_pq = m15["time"].max()

        # Pull recent 15,000 M15 bars (~6 months) from live MT5 for overlap sanity + stitch to 2026-11-17
        mt5.symbol_select(sym, True)
        rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_M15, 0, 15000)
        df_mt5 = pd.DataFrame(rates)[["time", "open", "high", "low", "close"]]
        df_mt5["time"] = mt5_server_ts_to_utc_series(df_mt5["time"])

        ov = m15.merge(df_mt5, on="time", suffixes=("_pq", "_mt5"))
        med_diff_pips = float((ov["close_pq"] - ov["close_mt5"]).abs().median() * meta["pip"]) if len(ov) > 0 else np.nan
        p99_diff_pips = float((ov["close_pq"] - ov["close_mt5"]).abs().quantile(0.99) * meta["pip"]) if len(ov) > 0 else np.nan

        new_bars = df_mt5[df_mt5["time"] > max_pq]
        # Cut strictly before today's incomplete UTC day so Friday/daily reconciliation is clean
        m15_all = pd.concat([m15, new_bars], ignore_index=True)
        m15_all = m15_all[m15_all["time"] < pd.Timestamp("2026-11-17 00:00:00", tz="UTC")]
        m15_all = m15_all.sort_values("time").drop_duplicates("time").reset_index(drop=True)

        ny_times = m15_all["time"].dt.tz_convert(NY_TZ)
        ny_wd, ny_hr, ny_mn = ny_times.dt.weekday, ny_times.dt.hour, ny_times.dt.minute
        utc_wd = m15_all["time"].dt.weekday
        is_sun_utc = (utc_wd == 6)
        is_sat_utc = (utc_wd == 5)
        is_after_fri_liq = (ny_wd == 4) & ((ny_hr > 15) | ((ny_hr == 15) & (ny_mn >= 45)))
        is_fri_liq_bar = (ny_wd == 4) & (ny_hr == 15) & (ny_mn == 30)

        m15_all["fri_liq_price"] = np.where(is_fri_liq_bar, m15_all["close"], np.nan)
        valid_m15 = m15_all[~(is_sun_utc | is_sat_utc | is_after_fri_liq)].copy()
        valid_m15["h1_open_time"] = valid_m15["time"].dt.floor("1h")

        h1 = valid_m15.groupby("h1_open_time", as_index=False).agg(
            open=("open", "first"), high=("high", "max"), low=("low", "min"),
            close=("close", "last"), fri_close=("fri_liq_price", "last"),
        ).rename(columns={"h1_open_time": "time"})

        h1 = compute_h1_features(h1)
        gaps_gt_72h = int((h1["time"].diff() > pd.Timedelta(hours=72)).sum())
        print(
            f"  [Design8] {sym:<6} | {str(h1['time'].min())[:10]} -> {str(h1['time'].max())[:10]} | "
            f"H1 Bars={len(h1):6d} | Overlap={len(ov):5d}b (med diff={med_diff_pips:.2f}p, p99={p99_diff_pips:.2f}p) | >72h gaps={gaps_gt_72h}"
        )
        panel[sym] = h1
        del m15, m15_all, valid_m15
        gc.collect()
    return panel


def load_unseen_8_from_mt5():
    """Pulls 2014-2026 H1 history directly from MT5 for 8 unseen out-of-universe symbols."""
    print("\n=== CHECK 2: UNSEEN OUT-OF-UNIVERSE 8 ASSETS COVERAGE (Live MT5 H1 Pull) ===")
    panel = {}
    for sym, meta in UNSEEN_UNIVERSE_8.items():
        mt5.symbol_select(sym, True)
        rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_H1, 0, 90000)
        df = pd.DataFrame(rates)[["time", "open", "high", "low", "close"]]
        df["time"] = mt5_server_ts_to_utc_series(df["time"])
        df = df.dropna(subset=["time"])
        df = df[(df["time"] >= pd.Timestamp("2014-01-01", tz="UTC")) & (df["time"] < pd.Timestamp("2026-11-17", tz="UTC"))]
        df = df.sort_values("time").drop_duplicates("time").reset_index(drop=True)

        ny_t = df["time"].dt.tz_convert(NY_TZ)
        utc_wd = df["time"].dt.weekday
        is_sun_utc = (utc_wd == 6)
        is_sat_utc = (utc_wd == 5)
        is_after_fri = (ny_t.dt.weekday == 4) & (ny_t.dt.hour > 15)
        df = df[~(is_sun_utc | is_sat_utc | is_after_fri)].copy()
        df["fri_close"] = np.where((ny_t.loc[df.index].dt.weekday == 4) & (ny_t.loc[df.index].dt.hour == 15), df["close"], np.nan)

        h1 = compute_h1_features(df)
        gaps_gt_72h = int((h1["time"].diff() > pd.Timedelta(hours=72)).sum())
        print(f"  [Unseen8] {sym:<6} | {str(h1['time'].min())[:10]} -> {str(h1['time'].max())[:10]} | H1 Bars={len(h1):6d} | >72h gaps={gaps_gt_72h}")
        panel[sym] = h1
    return panel


def panel_to_arrays(panel: dict, syms: list):
    all_times = sorted(set().union(*[set(panel[s]["time"]) for s in syms]))
    timeline = [ts for ts in all_times if ts >= pd.Timestamp("2014-07-01", tz="UTC")]
    t_idx = pd.Index(timeline, name="time")
    arr = {}
    for sym in syms:
        sub = panel[sym].set_index("time").reindex(t_idx)
        d = {
            "present": (~sub["close"].isna()).values,
            "open": sub["open"].values.astype(np.float64),
            "high": sub["high"].values.astype(np.float64),
            "low": sub["low"].values.astype(np.float64),
            "close": sub["close"].values.astype(np.float64),
            "close_ffill": sub["close"].ffill().bfill().values.astype(np.float64),
            "fri_close": sub["fri_close"].values.astype(np.float64),
            "is_fri": sub["is_friday_exit_bar"].fillna(False).values.astype(bool),
            "wd": sub["utc_weekday"].fillna(-1).values.astype(np.int32),
            "hr": sub["utc_hour"].fillna(-1).values.astype(np.int32),
            "atr20": sub["atr20"].values.astype(np.float64),
            "atr120": sub["atr120"].values.astype(np.float64),
            "mom_20d_z": sub["mom_20d_z"].values.astype(np.float64),
            "mom_60d_z": sub["mom_60d_z"].values.astype(np.float64),
            "mom_120d_z": sub["mom_120d_z"].values.astype(np.float64),
            "sma_200d": sub["sma_200d"].values.astype(np.float64),
        }
        for n_ch in (80, 160, 200, 240, 300, 360):
            d[f"donch_hi_{n_ch}"] = sub[f"donch_hi_{n_ch}"].values.astype(np.float64)
            d[f"donch_lo_{n_ch}"] = sub[f"donch_lo_{n_ch}"].values.astype(np.float64)
        arr[sym] = d
    return arr, timeline


def run_engine(
    arr, timeline, universe, syms=None,
    mode="DONCH", chan_n=240, sl_mult=3.0, trail_mult=5.0, tp_r=0.0,
    use_atr120=True, trend_mode="3H",  # "3H" (20+60+120), "2H" (20+60), "NONE"
    max_open=4, max_per_ccy=2, enforce_friday_flat=True,
    real_carry_swap=True, cost_mult=1.0, time_shift_bars=0, random_seed=None,
):
    if syms is None:
        syms = list(universe.keys())
    n_steps = len(timeline)
    rng = np.random.default_rng(random_seed) if random_seed is not None else None

    open_positions = {}
    pending_signals = []
    closed_trades = []
    equity = 1.0
    daily_eq = {}

    hi_k = f"donch_hi_{chan_n}"
    lo_k = f"donch_lo_{chan_n}"

    for i in range(n_steps):
        ts = timeline[i]
        yr = ts.year

        # 1. Execute pending signals at bar i OPEN
        if pending_signals:
            pending_signals.sort(key=lambda x: x[0], reverse=True)
            for prio, sym, direction, sl_dist in pending_signals:
                if sym in open_positions or len(open_positions) >= max_open:
                    continue
                sa = arr[sym]
                if not sa["present"][i]:
                    continue
                if enforce_friday_flat and (sa["is_fri"][i] or (sa["wd"][i] >= 4 and sa["hr"][i] >= 16)):
                    continue
                b_c, q_c = universe[sym]["base"], universe[sym]["quote"]
                ccy_load = sum(
                    1 for s_o in open_positions
                    if b_c in (universe[s_o]["base"], universe[s_o]["quote"])
                    or q_c in (universe[s_o]["base"], universe[s_o]["quote"])
                )
                if ccy_load >= max_per_ccy:
                    continue

                half_cost = (universe[sym]["cost_1x"] * cost_mult / universe[sym]["pip"]) / 2.0
                entry_p = sa["open"][i] + half_cost if direction == 1 else sa["open"][i] - half_cost
                if sl_dist <= 0 or np.isnan(sl_dist):
                    continue
                notional_mult = 0.01 * entry_p / sl_dist
                atr_ref = sa["atr120"][i] if use_atr120 else sa["atr20"][i]
                if np.isnan(atr_ref) or atr_ref <= 0:
                    atr_ref = sl_dist / sl_mult

                open_positions[sym] = {
                    "sym": sym, "dir": direction, "entry_time": ts, "entry_p": entry_p,
                    "sl_dist": sl_dist, "sl_p": entry_p - direction * sl_dist,
                    "tp_p": entry_p + direction * (sl_dist * tp_r) if tp_r > 0 else np.nan,
                    "best_p": entry_p, "atr_entry": atr_ref, "notional_mult": notional_mult,
                    "swap_r_acc": 0.0, "equity_at_entry": equity,
                }
            pending_signals.clear()

        # 2. Exits & stops
        to_close = []
        for sym, pos in open_positions.items():
            sa = arr[sym]
            if not sa["present"][i]:
                continue
            half_cost = (universe[sym]["cost_1x"] * cost_mult / universe[sym]["pip"]) / 2.0
            d = pos["dir"]
            h_px, l_px, c_px = sa["high"][i], sa["low"][i], sa["close"][i]

            if sa["hr"][i] == 21:
                if real_carry_swap:
                    ann_c = annual_carry_rate(universe[sym]["base"], universe[sym]["quote"], yr, d)
                    pos["swap_r_acc"] += (pos["notional_mult"] * (ann_c / 252.0)) / 0.01
                else:
                    pos["swap_r_acc"] -= 0.015

            exit_reason, exit_p = None, None
            if d == 1:
                if (l_px - half_cost) <= pos["sl_p"]:
                    exit_reason, exit_p = "SL", pos["sl_p"]
                elif not np.isnan(pos["tp_p"]) and (h_px - half_cost) >= pos["tp_p"]:
                    exit_reason, exit_p = "TP", pos["tp_p"]
                else:
                    if h_px > pos["best_p"]:
                        pos["best_p"] = h_px
                    if trail_mult > 0:
                        ns = pos["best_p"] - trail_mult * pos["atr_entry"]
                        if ns > pos["sl_p"]:
                            pos["sl_p"] = ns
            else:
                if (h_px + half_cost) >= pos["sl_p"]:
                    exit_reason, exit_p = "SL", pos["sl_p"]
                elif not np.isnan(pos["tp_p"]) and (l_px + half_cost) <= pos["tp_p"]:
                    exit_reason, exit_p = "TP", pos["tp_p"]
                else:
                    if l_px < pos["best_p"]:
                        pos["best_p"] = l_px
                    if trail_mult > 0:
                        ns = pos["best_p"] + trail_mult * pos["atr_entry"]
                        if ns < pos["sl_p"]:
                            pos["sl_p"] = ns

            if exit_reason is None and enforce_friday_flat and sa["is_fri"][i]:
                fc = sa["fri_close"][i]
                liq_mid = fc if not np.isnan(fc) else c_px
                exit_p = liq_mid - half_cost if d == 1 else liq_mid + half_cost
                exit_reason = "FRI_LIQ"

            if exit_reason is not None:
                raw_r = d * (exit_p - pos["entry_p"]) / pos["sl_dist"]
                net_r = raw_r + pos["swap_r_acc"]
                equity *= (1.0 + 0.01 * net_r)
                closed_trades.append({
                    "sym": sym, "entry_time": pos["entry_time"], "exit_time": ts,
                    "dir": d, "r": net_r, "reason": exit_reason, "notional_mult": pos["notional_mult"],
                })
                to_close.append(sym)

        for sym in to_close:
            del open_positions[sym]

        # 3. Daily MTM (forward-filled close if symbol on daily break)
        day_key = ts.floor("D")
        mtm_eq = equity
        gross_lev = 0.0
        for sym, pos in open_positions.items():
            sa = arr[sym]
            gross_lev += pos["notional_mult"]
            c_px = sa["close"][i] if sa["present"][i] else sa["close_ffill"][i]
            half_cost = (universe[sym]["cost_1x"] * cost_mult / universe[sym]["pip"]) / 2.0
            ex_px = (c_px - half_cost) if pos["dir"] == 1 else (c_px + half_cost)
            mtm_eq += pos["equity_at_entry"] * 0.01 * (pos["dir"] * (ex_px - pos["entry_p"]) / pos["sl_dist"] + pos["swap_r_acc"])
        daily_eq[day_key] = (mtm_eq, gross_lev, len(open_positions))

        if i < 365:
            continue

        sig_idx = i - time_shift_bars if time_shift_bars > 0 else i

        for sym in syms:
            if sym in open_positions:
                continue
            sa = arr[sym]
            if not sa["present"][i] or not sa["present"][sig_idx]:
                continue
            wd, hr = sa["wd"][i], sa["hr"][i]
            atr = sa["atr120"][i] if use_atr120 else sa["atr20"][i]
            if np.isnan(atr) or atr <= 0:
                continue

            sig, prio = 0, 0.0
            sl_dist = sl_mult * atr

            if mode == "SMA200_WEEKLY":
                s200 = sa["sma_200d"][sig_idx]
                c_s = sa["close"][sig_idx]
                if wd == 0 and hr == 0 and not np.isnan(s200):
                    sig = 1 if c_s > s200 else -1
                    prio = abs(c_s - s200) / (atr + 1e-12)
                    sl_dist = 3.0 * atr

            elif mode == "TSMOM_WEEKLY":
                m20, m60 = sa["mom_20d_z"][sig_idx], sa["mom_60d_z"][sig_idx]
                if wd == 0 and hr == 0 and not np.isnan(m20) and not np.isnan(m60):
                    mc = 0.5 * m20 + 0.5 * m60
                    if abs(mc) > 0.25:
                        sig = 1 if mc > 0 else -1
                        prio = abs(mc)
                        sl_dist = 3.0 * atr

            elif mode == "DONCH":
                if (not enforce_friday_flat or wd <= 3) and (6 <= hr <= 16):
                    c_s = sa["close"][sig_idx]
                    hi_s = sa[hi_k][sig_idx]
                    lo_s = sa[lo_k][sig_idx]
                    if np.isnan(hi_s) or np.isnan(lo_s):
                        continue
                    if trend_mode == "3H":
                        m20, m60, m120 = sa["mom_20d_z"][sig_idx], sa["mom_60d_z"][sig_idx], sa["mom_120d_z"][sig_idx]
                        if np.isnan(m20) or np.isnan(m60) or np.isnan(m120):
                            continue
                        m_tr = (m20 + m60 + m120) / 3.0
                        if c_s > hi_s and m_tr > 0.30:
                            sig, prio = 1, m_tr
                        elif c_s < lo_s and m_tr < -0.30:
                            sig, prio = -1, abs(m_tr)
                    elif trend_mode == "2H":
                        m20, m60 = sa["mom_20d_z"][sig_idx], sa["mom_60d_z"][sig_idx]
                        if np.isnan(m20) or np.isnan(m60):
                            continue
                        m_tr = 0.5 * m20 + 0.5 * m60
                        if c_s > hi_s and m_tr > 0.30:
                            sig, prio = 1, m_tr
                        elif c_s < lo_s and m_tr < -0.30:
                            sig, prio = -1, abs(m_tr)
                    else:
                        if c_s > hi_s:
                            sig, prio = 1, 1.0
                        elif c_s < lo_s:
                            sig, prio = -1, 1.0

            if sig != 0:
                if rng is not None:
                    sig = 1 if rng.random() < 0.5 else -1
                pending_signals.append((prio, sym, sig, sl_dist))

    eq_df = pd.DataFrame.from_dict(daily_eq, orient="index", columns=["eq_excess", "gross_lev", "n_open"]).sort_index()
    df_tr = pd.DataFrame(closed_trades)
    return eq_df, df_tr, equity


def build_ew_total_return_bnh(arr, timeline, universe, syms=None):
    """Equal-weight daily spot + policy-rate carry excess return series across all symbols in universe."""
    if syms is None:
        syms = list(universe.keys())
    t_idx = pd.Index(timeline, name="time")
    close_mat = pd.DataFrame({s: arr[s]["close_ffill"] for s in syms}, index=t_idx)
    daily_close = close_mat.resample("D").last().dropna(how="all").ffill()
    spot_ret = daily_close.pct_change().dropna(how="all").fillna(0.0)

    carry_daily = pd.DataFrame(0.0, index=spot_ret.index, columns=syms)
    for dt in spot_ret.index:
        yr = dt.year
        for s in syms:
            # Unlevered Buy & Hold of pair (+1 base, -1 quote, zero retail markup on index benchmark)
            rb = POLICY_RATES.get(universe[s]["base"], {}).get(yr, 0.0)
            rq = POLICY_RATES.get(universe[s]["quote"], {}).get(yr, 0.0)
            carry_daily.loc[dt, s] = (rb - rq) / 365.25

    tot_pair_ret = spot_ret + carry_daily
    return tot_pair_ret.mean(axis=1)


def hac_ols_alpha_beta(y: np.ndarray, x: np.ndarray, max_lag: int = 5):
    """OLS with Newey-West HAC standard errors for daily alpha t-statistic."""
    n = len(y)
    X = np.column_stack([np.ones(n), x])
    beta_hat = np.linalg.lstsq(X, y, rcond=None)[0]
    u = y - X @ beta_hat
    XtX_inv = np.linalg.inv(X.T @ X)
    # Newey-West meat matrix
    S = (X * (u ** 2)[:, None]).T @ X
    for lag in range(1, max_lag + 1):
        w = 1.0 - lag / (max_lag + 1.0)
        Gamma = (X[lag:] * u[lag:, None]).T @ (X[:-lag] * u[:-lag, None])
        S += w * (Gamma + Gamma.T)
    V = XtX_inv @ S @ XtX_inv
    se_a = np.sqrt(max(V[0, 0], 1e-18))
    return float(beta_hat[0] * 252.0 * 100.0), float(beta_hat[0] / se_a), float(beta_hat[1])


def eval_metrics(eq_df, df_tr, bnh_ret, start_s, end_s):
    t0, t1 = pd.Timestamp(start_s, tz="UTC"), pd.Timestamp(end_s, tz="UTC")
    sub_eq = eq_df[(eq_df.index >= t0) & (eq_df.index < t1)].copy()
    sub_tr = df_tr[(df_tr["exit_time"] >= t0) & (df_tr["exit_time"] < t1)].copy() if not df_tr.empty else pd.DataFrame()

    ex_ret = sub_eq["eq_excess"].pct_change().fillna(0.0)
    tbill_d = pd.Series([TBILL_ANNUAL_RATE.get(ts.year, 0.03) / 252.0 for ts in sub_eq.index], index=sub_eq.index)
    tot_ret = ex_ret + 0.90 * tbill_d

    eq_ex = (1.0 + ex_ret).cumprod()
    eq_tot = (1.0 + tot_ret).cumprod()
    yrs = max((sub_eq.index[-1] - sub_eq.index[0]).days / 365.25, 0.25)
    mos = yrs * 12.0

    cagr_ex = (float(eq_ex.iloc[-1]) ** (1.0 / yrs) - 1.0) * 100.0
    cagr_tot = (float(eq_tot.iloc[-1]) ** (1.0 / yrs) - 1.0) * 100.0
    max_dd = float(((eq_ex.cummax() - eq_ex) / eq_ex.cummax() * 100.0).max())
    ann_vol = float(ex_ret.std() * np.sqrt(252.0) * 100.0)
    sharpe = float(ex_ret.mean() / (ex_ret.std() + 1e-12) * np.sqrt(252.0))

    al = pd.concat([ex_ret.rename("y"), bnh_ret.rename("x")], axis=1).dropna()
    if len(al) > 30 and al["x"].std() > 0:
        alpha_pct, alpha_t, beta_v = hac_ols_alpha_beta(al["y"].values, al["x"].values)
    else:
        alpha_pct, alpha_t, beta_v = 0.0, 0.0, 0.0

    n_tr = len(sub_tr)
    net_r = float(sub_tr["r"].sum()) if n_tr > 0 else 0.0
    wr = float((sub_tr["r"] > 0).mean() * 100.0) if n_tr > 0 else 0.0
    gp = float(sub_tr[sub_tr["r"] > 0]["r"].sum()) if n_tr > 0 else 0.0
    gl = float(abs(sub_tr[sub_tr["r"] <= 0]["r"].sum())) if n_tr > 0 else 0.0
    pf = gp / gl if gl > 0 else 0.0
    turn_yr = (float(sub_tr["notional_mult"].sum()) * 2.0 / yrs) if n_tr > 0 else 0.0
    avg_lev = float(sub_eq["gross_lev"].mean())

    mo_r = eq_ex.resample("ME").last().pct_change().dropna() * 100.0
    sum_r = float(ex_ret.sum())
    top10 = (float(ex_ret.nlargest(10).sum()) / sum_r * 100.0) if sum_r > 0 else np.nan

    return {
        "tr": n_tr, "wr": wr, "pf": pf, "net_r": net_r, "r_mo": net_r / mos,
        "cagr_ex": cagr_ex, "cagr_tot": cagr_tot, "vol": ann_vol, "mdd": max_dd,
        "sr": sharpe, "beta": beta_v, "alpha": alpha_pct, "t_a": alpha_t,
        "turn": turn_yr, "lev": avg_lev,
        "pos_mo": float((mo_r > 0).mean() * 100.0) if len(mo_r) else 0.0,
        "ge5_mo": float((mo_r >= 5.0).mean() * 100.0) if len(mo_r) else 0.0,
        "med_mo": float(mo_r.median()) if len(mo_r) else 0.0,
        "worst_mo": float(mo_r.min()) if len(mo_r) else 0.0,
        "top10": top10,
    }


def make_lev_bnh_df(bnh_ret: pd.Series, lev: float) -> pd.DataFrame:
    # Levered spot+carry excess return (charging 0.25%/yr institutional financing spread on leverage > 1x)
    fin_drag = max(0.0, lev - 1.0) * (0.0025 / 365.25)
    r_lev = bnh_ret * lev - fin_drag
    return pd.DataFrame({"eq_excess": (1.0 + r_lev).cumprod(), "gross_lev": lev, "n_open": 8})


def main():
    panel_d8 = load_design_8_full_with_sanity()
    arr_d8, tl_d8 = panel_to_arrays(panel_d8, list(UNIVERSE_8.keys()))
    bnh_d8 = build_ew_total_return_bnh(arr_d8, tl_d8, UNIVERSE_8)

    # Run Locked C9, C9(FlatSwap), Original T12, SMA200, TSMOM on Design 8
    eq_c9, tr_c9, fin_eq_c9 = run_engine(arr_d8, tl_d8, UNIVERSE_8, mode="DONCH", chan_n=240, sl_mult=3.0, trail_mult=5.0, use_atr120=True, trend_mode="3H", real_carry_swap=True)
    eq_c9f, tr_c9f, _ = run_engine(arr_d8, tl_d8, UNIVERSE_8, mode="DONCH", chan_n=240, sl_mult=3.0, trail_mult=5.0, use_atr120=True, trend_mode="3H", real_carry_swap=False)
    eq_t12, tr_t12, _ = run_engine(arr_d8, tl_d8, UNIVERSE_8, mode="DONCH", chan_n=80, sl_mult=2.5, trail_mult=4.0, use_atr120=False, trend_mode="2H", real_carry_swap=True)
    eq_sma, tr_sma, _ = run_engine(arr_d8, tl_d8, UNIVERSE_8, mode="SMA200_WEEKLY", max_open=8, max_per_ccy=4, real_carry_swap=True)
    eq_tsm, tr_tsm, _ = run_engine(arr_d8, tl_d8, UNIVERSE_8, mode="TSMOM_WEEKLY", max_open=6, max_per_ccy=3, real_carry_swap=True)

    # Bookkeeping reconciliation check when flat (on Friday dates)
    flat_rows = eq_c9[eq_c9["n_open"] == 0]
    last_flat_eq = float(flat_rows["eq_excess"].iloc[-1])
    # Recompute realized equity up to last_flat_eq date
    lf_dt = flat_rows.index[-1] + pd.Timedelta(days=1)
    realized_check = float(np.prod(1.0 + 0.01 * tr_c9[tr_c9["exit_time"] < lf_dt]["r"].values))
    recon_diff = abs(last_flat_eq - realized_check)
    print(f"\n=== CHECK 3: BOOKKEEPING RECONCILIATION ===")
    print(f"  Last flat date ({str(flat_rows.index[-1])[:10]}): Daily MTM Equity = {last_flat_eq:.8f} vs Compounded Trade Equity = {realized_check:.8f} | Diff = {recon_diff:.2e}")
    assert recon_diff < 1e-9, f"Bookkeeping mismatch: {recon_diff}"

    avg_lev_c9 = float(eq_c9["gross_lev"].mean())
    eq_bnh_1x = make_lev_bnh_df(bnh_d8, 1.0)
    eq_bnh_lm = make_lev_bnh_df(bnh_d8, avg_lev_c9)

    periods = [
        ("FULL (2015-2026)", "2015-01-01", "2026-11-17"),
        ("IS DEV (2015-2022)", "2015-01-01", "2023-01-01"),
        ("HOLDOUT (2023-2026)*", "2023-01-01", "2026-11-17"),
        ("HOLD P1 (2023-2024)", "2023-01-01", "2025-01-01"),
        ("HOLD P2 (2025-2026)", "2025-01-01", "2026-11-17"),
    ]
    systems = [
        ("Locked C9 (240h+20/60/120d+atr120)", eq_c9, tr_c9),
        ("Locked C9 (Flat -0.015R/night)",     eq_c9f, tr_c9f),
        ("Ref T12 (80h+20/60d+atr20)",         eq_t12, tr_t12),
        ("1.0x Unlev EW Buy&Hold (w/ carry)",  eq_bnh_1x, pd.DataFrame()),
        (f"{avg_lev_c9:.2f}x Lev-Matched EW Buy&Hold", eq_bnh_lm, pd.DataFrame()),
        ("200-Day SMA Weekly Rule",            eq_sma, tr_sma),
        ("20d/60d Vol-Target Weekly TSMOM",    eq_tsm, tr_tsm),
    ]

    print("\n" + "=" * 142)
    print("MAIN RESULTS TABLE — ORIGINAL 8 PAIRS (*2023-2026 = Post-Inspection Holdout; Seen Once in Round 1)")
    print("=" * 142)
    print(f"{'PERIOD':<21} | {'SYSTEM':<35} | {'TR':>4} | {'CAGR_EX':>7} | {'CAGR_TOT':>8} | {'VOL':>5} | {'MAXDD':>6} | {'SHARPE':>6} | {'BETA':>5} | {'ALPHA%':>7} | {'HAC t':>6} | {'R/MO':>5}")
    print("-" * 142)
    for p_lbl, s_d, e_d in periods:
        for m_lbl, eq_d, tr_d in systems:
            m = eval_metrics(eq_d, tr_d, bnh_d8, s_d, e_d)
            print(
                f"{p_lbl:<21} | {m_lbl:<35} | {m['tr']:4d} | {m['cagr_ex']:+6.2f}% | {m['cagr_tot']:+7.2f}% | "
                f"{m['vol']:4.1f}% | {m['mdd']:5.2f}% | {m['sr']:6.2f} | {m['beta']:5.2f} | {m['alpha']:+6.2f}% | {m['t_a']:+6.2f} | {m['r_mo']:+5.2f}"
            )
        print("-" * 142)

    # === VIRGIN OUT-OF-UNIVERSE 8 ASSETS TEST ===
    panel_u8 = load_unseen_8_from_mt5()
    arr_u8, tl_u8 = panel_to_arrays(panel_u8, list(UNSEEN_UNIVERSE_8.keys()))
    bnh_u8 = build_ew_total_return_bnh(arr_u8, tl_u8, UNSEEN_UNIVERSE_8)

    u_c9, utr_c9, _ = run_engine(arr_u8, tl_u8, UNSEEN_UNIVERSE_8, mode="DONCH", chan_n=240, sl_mult=3.0, trail_mult=5.0, use_atr120=True, trend_mode="3H")
    u_t12, utr_t12, _ = run_engine(arr_u8, tl_u8, UNSEEN_UNIVERSE_8, mode="DONCH", chan_n=80, sl_mult=2.5, trail_mult=4.0, use_atr120=False, trend_mode="2H")
    u_sma, utr_sma, _ = run_engine(arr_u8, tl_u8, UNSEEN_UNIVERSE_8, mode="SMA200_WEEKLY", max_open=8, max_per_ccy=4)
    u_lev = float(u_c9["gross_lev"].mean())
    u_bnh_1x = make_lev_bnh_df(bnh_u8, 1.0)
    u_bnh_lm = make_lev_bnh_df(bnh_u8, u_lev)

    u_systems = [
        ("Locked C9 (240h+20/60/120d+atr120)", u_c9, utr_c9),
        ("Ref T12 (80h+20/60d+atr20)",         u_t12, utr_t12),
        ("1.0x Unlev EW Buy&Hold (Unseen 8)",  u_bnh_1x, pd.DataFrame()),
        (f"{u_lev:.2f}x Lev-Matched EW Buy&Hold", u_bnh_lm, pd.DataFrame()),
        ("200-Day SMA Weekly Rule",            u_sma, utr_sma),
    ]
    print("\n" + "=" * 142)
    print("VIRGIN OUT-OF-UNIVERSE TEST — 8 UNSEEN MT5 ASSETS (USDCHF, NZDUSD, AUDJPY, EURGBP, CADJPY, CHFJPY, EURAUD, XAGUSD)")
    print("=" * 142)
    for p_lbl, s_d, e_d in [("UNSEEN FULL (15-26)", "2015-01-01", "2026-11-17"), ("UNSEEN 2015-2022", "2015-01-01", "2023-01-01"), ("VIRGIN OOS (23-26)", "2023-01-01", "2026-11-17")]:
        for m_lbl, eq_d, tr_d in u_systems:
            m = eval_metrics(eq_d, tr_d, bnh_u8, s_d, e_d)
            print(
                f"{p_lbl:<21} | {m_lbl:<35} | {m['tr']:4d} | {m['cagr_ex']:+6.2f}% | {m['cagr_tot']:+7.2f}% | "
                f"{m['vol']:4.1f}% | {m['mdd']:5.2f}% | {m['sr']:6.2f} | {m['beta']:5.2f} | {m['alpha']:+6.2f}% | {m['t_a']:+6.2f} | {m['r_mo']:+5.2f}"
            )
        print("-" * 142)

    # === COST STRESS (1x, 2x, 3x) ON 2023-2026 (BOTH DESIGN 8 AND UNSEEN 8) ===
    print("\n=== CHECK 4: COST STRESS & TURNOVER (2023-2026) ===")
    for cm in (1.0, 2.0, 3.0):
        ec, tc, _ = run_engine(arr_d8, tl_d8, UNIVERSE_8, mode="DONCH", chan_n=240, sl_mult=3.0, trail_mult=5.0, use_atr120=True, trend_mode="3H", cost_mult=cm)
        mc = eval_metrics(ec, tc, bnh_d8, "2023-01-01", "2026-11-17")
        eu, tu, _ = run_engine(arr_u8, tl_u8, UNSEEN_UNIVERSE_8, mode="DONCH", chan_n=240, sl_mult=3.0, trail_mult=5.0, use_atr120=True, trend_mode="3H", cost_mult=cm)
        mu = eval_metrics(eu, tu, bnh_u8, "2023-01-01", "2026-11-17")
        print(
            f"  {cm:.0f}x Cost | Design8: Tr={mc['tr']:3d}, Turn={mc['turn']:5.1f}x/yr, Lev={mc['lev']:4.2f}x, NetR={mc['net_r']:+5.1f}, CAGR_Ex={mc['cagr_ex']:+6.2f}%, MDD={mc['mdd']:5.2f}%, SR={mc['sr']:+5.2f}"
            f" || Unseen8: Tr={mu['tr']:3d}, NetR={mu['net_r']:+5.1f}, CAGR_Ex={mu['cagr_ex']:+6.2f}%, SR={mu['sr']:+5.2f}"
        )

    # === ABLATION STUDY (2023-2026 DESIGN 8 + UNSEEN 8) ===
    print("\n=== CHECK 5: COMPONENT ABLATION (2023-2026) ===")
    abl_specs = [
        ("Locked C9 (240h + 20/60/120d + 3x/5x atr120)",          dict(chan_n=240, sl_mult=3.0, trail_mult=5.0, tp_r=0.0, use_atr120=True,  trend_mode="3H", enforce_friday_flat=True, no_gold=False)),
        ("- Drop 120d Trend (revert to 20d+60d only = C5b)",      dict(chan_n=240, sl_mult=3.0, trail_mult=5.0, tp_r=0.0, use_atr120=True,  trend_mode="2H", enforce_friday_flat=True, no_gold=False)),
        ("- Drop 5d atr120 (revert to 20h atr20 stops)",          dict(chan_n=240, sl_mult=3.0, trail_mult=5.0, tp_r=0.0, use_atr120=False, trend_mode="3H", enforce_friday_flat=True, no_gold=False)),
        ("- Drop 240h Channel (revert to 80h channel + 2.5x/4x)", dict(chan_n=80,  sl_mult=2.5, trail_mult=4.0, tp_r=0.0, use_atr120=True,  trend_mode="3H", enforce_friday_flat=True, no_gold=False)),
        ("- Remove All Trend Filters (Pure 240h Donchian)",       dict(chan_n=240, sl_mult=3.0, trail_mult=5.0, tp_r=0.0, use_atr120=True,  trend_mode="NONE",enforce_friday_flat=True,no_gold=False)),
        ("- Replace 5x Trail with Fixed 2.0R Take-Profit",        dict(chan_n=240, sl_mult=3.0, trail_mult=0.0, tp_r=2.0, use_atr120=True,  trend_mode="3H", enforce_friday_flat=True, no_gold=False)),
        ("- Disable Friday 15:45 NY Auto-Liquidation",            dict(chan_n=240, sl_mult=3.0, trail_mult=5.0, tp_r=0.0, use_atr120=True,  trend_mode="3H", enforce_friday_flat=False,no_gold=False)),
        ("- Exclude Precious Metals (FX Pairs Only)",             dict(chan_n=240, sl_mult=3.0, trail_mult=5.0, tp_r=0.0, use_atr120=True,  trend_mode="3H", enforce_friday_flat=True, no_gold=True)),
        ("Ref Original T12 (80h + 20/60d + 2.5x/4x atr20)",       dict(chan_n=80,  sl_mult=2.5, trail_mult=4.0, tp_r=0.0, use_atr120=False, trend_mode="2H", enforce_friday_flat=True, no_gold=False)),
    ]
    for albl, kw in abl_specs:
        kw = dict(kw)
        ng = kw.pop("no_gold")
        s_d8 = [s for s in UNIVERSE_8 if s != "XAUUSD"] if ng else list(UNIVERSE_8.keys())
        s_u8 = [s for s in UNSEEN_UNIVERSE_8 if s != "XAGUSD"] if ng else list(UNSEEN_UNIVERSE_8.keys())
        ea, ta, _ = run_engine(arr_d8, tl_d8, UNIVERSE_8, syms=s_d8, mode="DONCH", **kw)
        ma = eval_metrics(ea, ta, bnh_d8, "2023-01-01", "2026-11-17")
        eu, tu, _ = run_engine(arr_u8, tl_u8, UNSEEN_UNIVERSE_8, syms=s_u8, mode="DONCH", **kw)
        mu = eval_metrics(eu, tu, bnh_u8, "2023-01-01", "2026-11-17")
        print(
            f"  {albl:<54} | D8: Tr={ma['tr']:3d} NetR={ma['net_r']:+5.1f} CAGR={ma['cagr_ex']:+6.2f}% MDD={ma['mdd']:5.1f}% SR={ma['sr']:+5.2f}"
            f" || U8: CAGR={mu['cagr_ex']:+6.2f}% SR={mu['sr']:+5.2f}"
        )

    # === PLACEBO TESTS (2023-2026) ===
    print("\n=== CHECK 6: PLACEBO TESTS (2023-2026) ===")
    esh, tsh, _ = run_engine(arr_d8, tl_d8, UNIVERSE_8, mode="DONCH", chan_n=240, sl_mult=3.0, trail_mult=5.0, use_atr120=True, trend_mode="3H", time_shift_bars=250)
    msh = eval_metrics(esh, tsh, bnh_d8, "2023-01-01", "2026-11-17")
    print(f"  Time-Shifted Signals (+250h) Design8: Tr={msh['tr']:3d} | NetR={msh['net_r']:+6.1f} | CAGR_Ex={msh['cagr_ex']:+6.2f}% | Sharpe={msh['sr']:+5.2f}")

    mc_sr_d8, mc_r_d8, mc_sr_u8 = [], [], []
    for sd in range(50):
        er, trr, _ = run_engine(arr_d8, tl_d8, UNIVERSE_8, mode="DONCH", chan_n=240, sl_mult=3.0, trail_mult=5.0, use_atr120=True, trend_mode="3H", random_seed=2000 + sd)
        mr = eval_metrics(er, trr, bnh_d8, "2023-01-01", "2026-11-17")
        mc_sr_d8.append(mr["sr"]); mc_r_d8.append(mr["net_r"])
        eru, trru, _ = run_engine(arr_u8, tl_u8, UNSEEN_UNIVERSE_8, mode="DONCH", chan_n=240, sl_mult=3.0, trail_mult=5.0, use_atr120=True, trend_mode="3H", random_seed=3000 + sd)
        mru = eval_metrics(eru, trru, bnh_u8, "2023-01-01", "2026-11-17")
        mc_sr_u8.append(mru["sr"])
    c9_d8_23 = eval_metrics(eq_c9, tr_c9, bnh_d8, "2023-01-01", "2026-11-17")
    c9_u8_23 = eval_metrics(u_c9, utr_c9, bnh_u8, "2023-01-01", "2026-11-17")
    p_d8 = float(np.mean(np.array(mc_sr_d8) >= c9_d8_23["sr"]))
    p_u8 = float(np.mean(np.array(mc_sr_u8) >= c9_u8_23["sr"]))
    print(f"  Random Direction (50 seeds) Design8 : Mean NetR={np.mean(mc_r_d8):+5.1f} (5-95%: [{np.percentile(mc_r_d8,5):+5.1f}, {np.percentile(mc_r_d8,95):+5.1f}]) | Mean SR={np.mean(mc_sr_d8):+5.2f} | p(SR >= actual)={p_d8:.3f}")
    print(f"  Random Direction (50 seeds) Unseen8 : Mean SR={np.mean(mc_sr_u8):+5.2f} (5-95%: [{np.percentile(mc_sr_u8,5):+5.2f}, {np.percentile(mc_sr_u8,95):+5.2f}]) | p(SR >= actual)={p_u8:.3f}")

    # === PARAMETER NEIGHBORHOOD GRID (2023-2026 DESIGN 8 & UNSEEN 8) ===
    print("\n=== CHECK 7: PARAMETER NEIGHBORHOOD ROBUSTNESS (2023-2026) ===")
    for ch in (160, 200, 240, 300, 360):
        cells = []
        for slm, trm in [(2.5, 4.5), (3.0, 5.0), (3.5, 5.5)]:
            eg, tg, _ = run_engine(arr_d8, tl_d8, UNIVERSE_8, mode="DONCH", chan_n=ch, sl_mult=slm, trail_mult=trm, use_atr120=True, trend_mode="3H")
            mg = eval_metrics(eg, tg, bnh_d8, "2023-01-01", "2026-11-17")
            egu, tgu, _ = run_engine(arr_u8, tl_u8, UNSEEN_UNIVERSE_8, mode="DONCH", chan_n=ch, sl_mult=slm, trail_mult=trm, use_atr120=True, trend_mode="3H")
            mgu = eval_metrics(egu, tgu, bnh_u8, "2023-01-01", "2026-11-17")
            cells.append(f"SL{slm:.1f}/Tr{trm:.1f}: D8={mg['cagr_ex']:+5.1f}%(SR {mg['sr']:+4.2f}) U8={mgu['cagr_ex']:+5.1f}%(SR {mgu['sr']:+4.2f})")
        print(f"  Ch={ch:3d}h -> " + " | ".join(cells))

    # === CONCENTRATION, MONTHLY RELIABILITY & YEAR-BY-YEAR ===
    print("\n=== CHECK 8: CONCENTRATION, MONTHLY DISTRIBUTION & YEAR-BY-YEAR ===")
    mf_d8 = eval_metrics(eq_c9, tr_c9, bnh_d8, "2015-01-01", "2026-11-17")
    print(f"  Design8 Full (15-26): PosMos={mf_d8['pos_mo']:.1f}% | Mos>=+5%={mf_d8['ge5_mo']:.1f}% | MedMo={mf_d8['med_mo']:+.2f}% | WorstMo={mf_d8['worst_mo']:+.2f}% | Best10Days={mf_d8['top10']:.1f}%")
    print(f"  Design8 Hold (23-26): PosMos={c9_d8_23['pos_mo']:.1f}% | Mos>=+5%={c9_d8_23['ge5_mo']:.1f}% | MedMo={c9_d8_23['med_mo']:+.2f}% | WorstMo={c9_d8_23['worst_mo']:+.2f}% | Best10Days={c9_d8_23['top10']:.1f}%")
    print(f"  Unseen8 Hold (23-26): PosMos={c9_u8_23['pos_mo']:.1f}% | Mos>=+5%={c9_u8_23['ge5_mo']:.1f}% | MedMo={c9_u8_23['med_mo']:+.2f}% | WorstMo={c9_u8_23['worst_mo']:+.2f}% | Best10Days={c9_u8_23['top10']:.1f}%")

    print("\n  Year-by-Year Excess Return & Net R (Locked C9 vs Ref T12 on Design8, plus C9 on Unseen8):")
    yr_r_d8 = {}
    for yr in range(2015, 2027):
        s_y, e_y = f"{yr}-01-01", f"{yr+1}-01-01"
        sub_c9 = eq_c9[(eq_c9.index >= s_y) & (eq_c9.index < e_y)]["eq_excess"]
        tr_y_c9 = tr_c9[(tr_c9["exit_time"] >= s_y) & (tr_c9["exit_time"] < e_y)]
        sub_t12 = eq_t12[(eq_t12.index >= s_y) & (eq_t12.index < e_y)]["eq_excess"]
        sub_u8 = u_c9[(u_c9.index >= s_y) & (u_c9.index < e_y)]["eq_excess"]
        tr_y_u8 = utr_c9[(utr_c9["exit_time"] >= s_y) & (utr_c9["exit_time"] < e_y)]
        rc9 = (float(sub_c9.iloc[-1] / sub_c9.iloc[0]) - 1.0) * 100.0
        rt12 = (float(sub_t12.iloc[-1] / sub_t12.iloc[0]) - 1.0) * 100.0
        ru8 = (float(sub_u8.iloc[-1] / sub_u8.iloc[0]) - 1.0) * 100.0
        yr_r_d8[yr] = float(tr_y_c9["r"].sum())
        tag = "[HOLD]" if yr >= 2023 else "[IS  ]"
        print(f"    {yr} {tag}: C9_D8={rc9:+6.2f}% ({yr_r_d8[yr]:+5.1f}R, {len(tr_y_c9):3d}tr) | T12_D8={rt12:+6.2f}% | C9_Unseen8={ru8:+6.2f}% ({float(tr_y_u8['r'].sum()):+5.1f}R, {len(tr_y_u8):3d}tr)")

    best_y = max(yr_r_d8, key=yr_r_d8.get)
    print(f"  Best Single Year (Design8 C9): {best_y} ({yr_r_d8[best_y]:+.1f}R = {yr_r_d8[best_y]/sum(yr_r_d8.values())*100:.1f}% of 12y Net R)")

    print("\n  Per-Symbol 2023-2026 Breakdown (All 16 Assets: 8 Design + 8 Virgin Unseen):")
    for tag, tr_df, syms_l in [("Design8", tr_c9, list(UNIVERSE_8.keys())), ("Unseen8", utr_c9, list(UNSEEN_UNIVERSE_8.keys()))]:
        sub = tr_df[tr_df["exit_time"] >= pd.Timestamp("2023-01-01", tz="UTC")]
        parts = []
        for s in syms_l:
            g = sub[sub["sym"] == s]
            parts.append(f"{s}:{g['r'].sum():+5.1f}R({len(g)}tr)")
        print(f"    [{tag}] " + " | ".join(parts))


if __name__ == "__main__":
    main()
