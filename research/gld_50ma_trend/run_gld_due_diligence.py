"""
GLD Vol-Targeted 50-MA Trend + Parabolic Extreme Exit — Due-Diligence Suite
===========================================================================
Audits the GLD Long-Only 50-MA trend sleeve across:
  1. 19Y MT5 GLD D1 (2008-2022 Dev vs 2023-2026 Sealed Holdout)
  2. 15Y Exact Intraday GLD_M15 (09:45 NY execution -> Fri 15:45 NY exact flat)
     including 1x/2x/4x spread stress & Catastrophic D1 ATR Emergency SL ablation
  3. XAUUSD CROSS_80H Overlap Audit (2014-2026) & Live $103k Margin/Sizing Budget
  4. Circular Block Bootstrap (B=5000, block=20d), DSR (N=35), 6-Gate Scorecard

Zero live trading/ or scripts/ files are modified.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import MetaTrader5 as mt5
import numpy as np
import pandas as pd
from scipy import stats

OUT_DIR = Path(__file__).resolve().parent
DATA_M15_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "etf_strategy_study" / "GLD_M15.parquet"
XAU_M15_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "historical_12y" / "XAUUSD_M15_12Y_2014_2026.parquet"
D1_CACHE_PATH = OUT_DIR / "gld_d1_mt5.parquet"

DEV_START = pd.Timestamp("2008-01-01")
DEV_END = pd.Timestamp("2022-12-31")
HO_START = pd.Timestamp("2023-01-01")

M15_DEV_START = pd.Timestamp("2012-07-01")
N_TRIALS_DSR = 35


def fetch_and_cache_gld_d1() -> Tuple[pd.DataFrame, Dict[str, float]]:
    assert mt5.initialize(), f"MT5 init failed: {mt5.last_error()}"
    mt5.symbol_select("GLD", True)
    rates = mt5.copy_rates_from_pos("GLD", mt5.TIMEFRAME_D1, 0, 5000)
    info = mt5.symbol_info("GLD")
    acc = mt5.account_info()
    live_meta = {
        "equity": float(acc.equity),
        "balance": float(acc.balance),
        "leverage": int(acc.leverage),
        "gld_bid": float(info.bid),
        "gld_ask": float(info.ask),
        "gld_spread_usd": float(info.ask - info.bid) if info.ask > 0 and info.bid > 0 else float(info.spread * info.trade_tick_size),
        "gld_swap_long": float(info.swap_long),
        "gld_swap_short": float(info.swap_short),
        "gld_vol_min": float(info.volume_min),
        "gld_vol_step": float(info.volume_step),
    }
    mt5.shutdown()

    df = pd.DataFrame(rates)
    df["date"] = pd.to_datetime(df["time"], unit="s")
    df = df.set_index("date").sort_index()[["open", "high", "low", "close", "tick_volume", "spread"]].astype(float)
    df.to_parquet(D1_CACHE_PATH)
    return df, live_meta


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    c, h, l = out["close"], out["high"], out["low"]
    tr = np.maximum(h - l, np.maximum((h - c.shift(1)).abs(), (l - c.shift(1)).abs()))
    out["atr14"] = tr.rolling(14, min_periods=14).mean()
    out["ema10"] = c.ewm(span=10, adjust=False).mean()
    out["ema20"] = c.ewm(span=20, adjust=False).mean()
    out["sma50"] = c.rolling(50, min_periods=50).mean()
    out["sma200"] = c.rolling(200, min_periods=200).mean()
    out["d50_pct"] = (c / out["sma50"] - 1.0) * 100.0
    out["d200_pct"] = (c / out["sma200"] - 1.0) * 100.0
    out["vol20"] = c.pct_change().rolling(20, min_periods=20).std() * np.sqrt(252.0)
    out["ret_oo"] = out["open"].shift(-1) / out["open"] - 1.0
    return out


def compute_signal_schedule(
    df: pd.DataFrame,
    trend_mode: str,
    ext_kind: str,
    vol_tgt: float = 0.12,
    drift_band: float = 0.10,
) -> Tuple[pd.Series, int]:
    """
    Generate target fraction [0, 1] decided AFTER daily close[t] (strictly causal).
    Zero breakeven; pure 1st/rebound 50-MA re-entry after parabolic extreme exit.
    """
    n = len(df)
    c_a, o_a, l_a = df["close"].values, df["open"].values, df["low"].values
    e10, e20, s50, s200 = df["ema10"].values, df["ema20"].values, df["sma50"].values, df["sma200"].values
    atr, v20 = df["atr14"].values, df["vol20"].values
    d50, d200 = df["d50_pct"].values, df["d200_pct"].values

    raw_sig = np.zeros(n)
    cur = 0.0
    touched_50 = False
    post_ext_wait = False
    ext_exits = 0

    for i in range(n):
        if np.isnan(s200[i]) or np.isnan(atr[i]):
            continue
        if trend_mode == "buyhold":
            raw_sig[i] = 1.0
            continue

        if trend_mode == "ema10_50":
            is_bull = e10[i] > s50[i]
        elif trend_mode == "ema20_50":
            is_bull = e20[i] > s50[i]
        elif trend_mode == "pb50_200":
            is_bull = s50[i] > s200[i]
        else:
            raise ValueError(trend_mode)

        is_ext = False
        if ext_kind == "d200_25":
            is_ext = d200[i] >= 25.0
        elif ext_kind == "d50_10":
            is_ext = d50[i] >= 10.0

        if not is_bull:
            cur = 0.0
            touched_50 = False
            post_ext_wait = False
        else:
            if l_a[i] <= s50[i] + 0.25 * atr[i]:
                touched_50 = True
            rebound = touched_50 and (c_a[i] > s50[i]) and (c_a[i] > o_a[i])

            if cur == 0.0:
                if not is_ext:
                    if trend_mode == "pb50_200":
                        if rebound:
                            cur = 1.0
                            touched_50 = False
                            post_ext_wait = False
                    else:
                        if (not post_ext_wait) or rebound:
                            cur = 1.0
                            touched_50 = False
                            post_ext_wait = False
            else:
                if is_ext:
                    cur = 0.0
                    touched_50 = False
                    post_ext_wait = True
                    ext_exits += 1

        raw_sig[i] = cur

    pos_raw = np.zeros(n)
    if vol_tgt > 0:
        cur_w = 0.0
        for i in range(n):
            if raw_sig[i] == 0.0 or np.isnan(v20[i]) or v20[i] <= 0:
                cur_w = 0.0
            else:
                tgt = min(1.0, vol_tgt / max(v20[i], 0.06))
                if cur_w == 0.0 or abs(tgt - cur_w) >= drift_band:
                    cur_w = tgt
            pos_raw[i] = cur_w
    else:
        pos_raw = raw_sig

    return pd.Series(pos_raw, index=df.index), ext_exits


def backtest_d1(
    df: pd.DataFrame,
    sig_close: pd.Series,
    cost_bps_1way: float = 2.0,
    fri_flat: bool = False,
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Execute close[t-1] target weight at open[t], optionally flattening at Fri close."""
    pos = sig_close.shift(1).fillna(0.0)
    is_fri = pd.Series(df.index.weekday == 4, index=df.index)
    if fri_flat:
        ret_oc = df["close"] / df["open"] - 1.0
        bar_ret = np.where(is_fri, pos * ret_oc, pos * df["ret_oo"])
        prev_is_fri = is_fri.shift(1, fill_value=False)
        prev_held = np.where(prev_is_fri, 0.0, pos.shift(1).fillna(0.0))
        turn = pd.Series((pos - prev_held).abs() + np.where(is_fri, pos.abs(), 0.0), index=df.index)
        net = pd.Series(bar_ret, index=df.index) - turn * (cost_bps_1way / 10000.0)
    else:
        turn = (pos - pos.shift(1).fillna(0.0)).abs()
        net = pos * df["ret_oo"] - turn * (cost_bps_1way / 10000.0)
    return net.dropna(), pos, turn


def build_ny_rth_sessions(m15: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Convert UTC M15 bars to NY RTH sessions and return (m15_rth, daily_rth)."""
    work = m15.copy()
    work["time"] = pd.to_datetime(work["time"], utc=True)
    work["ny_ts"] = work["time"].dt.tz_convert("America/New_York")
    work["ny_hm"] = work["ny_ts"].dt.hour * 60 + work["ny_ts"].dt.minute
    work["ny_d"] = pd.to_datetime(work["ny_ts"].dt.date)
    # Regular US trading hours [09:30, 16:00) NY
    rth = work[(work["ny_hm"] >= 9 * 60 + 30) & (work["ny_hm"] < 16 * 60)].sort_values("time").copy()

    daily = rth.groupby("ny_d").agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        n_bars=("open", "count"),
    )
    # Exclude anomalous short feed fragments (< 4 bars)
    daily = daily[daily["n_bars"] >= 4].sort_index()
    daily = add_indicators(daily)
    return rth, daily


def run_exact_m15(
    rth: pd.DataFrame,
    daily: pd.DataFrame,
    sig_close: pd.Series,
    cost_bps_1way: float = 2.0,
    fri_flat: bool = True,
    sl_atr_mult: Optional[float] = None,
) -> Tuple[pd.Series, pd.Series, int, float]:
    """Exact M15 RTH simulation with continuous overnight gap tracking and Fri 15:45 NY flattening."""
    sig_for_day = sig_close.shift(1).fillna(0.0).to_dict()
    atr_for_day = daily["atr14"].shift(1).to_dict()
    cost_rate = cost_bps_1way / 10000.0

    grouped = {d: grp for d, grp in rth.groupby("ny_d")}
    dates = sorted(daily.index)

    eq = 1.0
    cur_pos = 0.0
    sl_px = np.nan
    sl_hits = 0
    total_turnover = 0.0
    prev_mark_px = None

    ret_rows = []
    pos_rows = []

    for d in dates:
        grp = grouped.get(d)
        if grp is None or len(grp) == 0:
            continue
        day_start_eq = eq
        target_w = float(sig_for_day.get(d, 0.0))
        prev_atr = float(atr_for_day.get(d, np.nan))
        is_fri = (d.weekday() == 4)
        stopped_today = False

        hms = grp["ny_hm"].values
        opens = grp["open"].values
        lows = grp["low"].values
        closes = grp["close"].values

        ent_candidates = np.where(hms >= 9 * 60 + 45)[0]
        ent_idx = int(ent_candidates[0]) if len(ent_candidates) > 0 else 0
        ex_candidates = np.where(hms <= 15 * 60 + 45)[0]
        fri_ex_idx = int(ex_candidates[-1]) if len(ex_candidates) > 0 else len(grp) - 1

        max_pos_today = cur_pos

        for j in range(len(grp)):
            o_px = float(opens[j])
            # Gap/bar mark from prev_mark_px -> current bar open
            if cur_pos > 0.0 and prev_mark_px is not None:
                eq *= (1.0 + cur_pos * (o_px / prev_mark_px - 1.0))

            # Entry / rebalance at 09:45 NY open
            if j == ent_idx and not stopped_today:
                if abs(target_w - cur_pos) > 1e-6:
                    delta = abs(target_w - cur_pos)
                    eq *= (1.0 - delta * cost_rate)
                    total_turnover += delta
                    if target_w > 0.0 and cur_pos == 0.0 and sl_atr_mult is not None and np.isfinite(prev_atr) and prev_atr > 0:
                        sl_px = o_px - sl_atr_mult * prev_atr
                    elif target_w == 0.0:
                        sl_px = np.nan
                    cur_pos = target_w
                max_pos_today = max(max_pos_today, cur_pos)

            # Mandatory Friday 15:45 NY Auto-Liquidation (at 15:45 bar open)
            if fri_flat and is_fri and j == fri_ex_idx and cur_pos > 0.0:
                eq *= (1.0 - cur_pos * cost_rate)
                total_turnover += cur_pos
                cur_pos = 0.0
                sl_px = np.nan

            # Mark open -> close of bar j, checking catastrophic SL conservatively on bar.low
            c_px = float(closes[j])
            l_px = float(lows[j])
            if cur_pos > 0.0:
                if sl_atr_mult is not None and np.isfinite(sl_px) and l_px <= sl_px:
                    fill_px = min(o_px, sl_px)
                    eq *= (1.0 + cur_pos * (fill_px / o_px - 1.0))
                    eq *= (1.0 - cur_pos * cost_rate)
                    total_turnover += cur_pos
                    cur_pos = 0.0
                    sl_px = np.nan
                    stopped_today = True
                    sl_hits += 1
                    prev_mark_px = None
                else:
                    eq *= (1.0 + cur_pos * (c_px / o_px - 1.0))
                    prev_mark_px = c_px
            else:
                prev_mark_px = None

        ret_rows.append((d, eq / day_start_eq - 1.0))
        pos_rows.append((d, max_pos_today))

    ret_s = pd.Series([r for _, r in ret_rows], index=pd.DatetimeIndex([d for d, _ in ret_rows])).sort_index()
    pos_s = pd.Series([p for _, p in pos_rows], index=pd.DatetimeIndex([d for d, _ in pos_rows])).sort_index()
    return ret_s, pos_s, sl_hits, total_turnover


def circular_block_bootstrap(arr: np.ndarray, block_len: int = 20, n_boot: int = 5000, seed: int = 42) -> Tuple[float, float, float]:
    n = len(arr)
    if n < 30:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    n_blk = int(math.ceil(n / block_len))
    starts = rng.integers(0, n, size=(n_boot, n_blk))
    idx = (starts[:, :, None] + np.arange(block_len)[None, None, :]) % n
    samp = arr[idx].reshape(n_boot, n_blk * block_len)[:, :n]
    means = samp.mean(axis=1)
    stds = samp.std(axis=1, ddof=1)
    shs = np.where(stds > 1e-12, (means / stds) * math.sqrt(252.0), 0.0)
    return float(np.percentile(shs, 2.5)), float(np.percentile(shs, 97.5)), float((means > 0).mean())


def deflated_sharpe(arr: np.ndarray, n_trials: int = N_TRIALS_DSR) -> float:
    n = len(arr)
    std = float(arr.std(ddof=1))
    if n < 30 or std <= 1e-12:
        return 0.0
    sr = float(arr.mean()) / std
    skew = float(stats.skew(arr, bias=False))
    kurt = float(stats.kurtosis(arr, fisher=True, bias=False)) + 3.0
    euler = 0.5772156649
    z1 = stats.norm.ppf(1.0 - 1.0 / n_trials)
    z2 = stats.norm.ppf(1.0 - 1.0 / (n_trials * math.e))
    sr0 = ((1.0 - euler) * z1 + euler * z2) / math.sqrt(max(n - 1, 1)) if n_trials > 1 else 0.0
    denom_sq = max(1e-9, 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * (sr ** 2))
    z = (sr - sr0) * math.sqrt(max(n - 1, 1)) / math.sqrt(denom_sq)
    return float(stats.norm.cdf(z))


def summarize_daily(
    ret: pd.Series,
    pos: pd.Series,
    start: pd.Timestamp,
    end: pd.Timestamp,
    with_boxx: bool = False,
) -> Dict[str, float]:
    s = ret[(ret.index >= start) & (ret.index <= end)].dropna()
    p = pos.reindex(s.index).fillna(0.0)
    if with_boxx:
        idle = (1.0 - p.abs()).clip(lower=0.0)
        rf = np.where(s.index < HO_START, 0.010 / 252.0, 0.045 / 252.0)
        s = s + idle * rf
    eq = (1.0 + s).cumprod()
    yrs = max((s.index[-1] - s.index[0]).days / 365.25, 0.25)
    cagr = float((eq.iloc[-1] ** (1.0 / yrs) - 1.0) * 100.0)
    vol = float(s.std(ddof=1) * math.sqrt(252.0) * 100.0)
    sh = float((s.mean() / s.std(ddof=1)) * math.sqrt(252.0)) if s.std(ddof=1) > 0 else 0.0
    mdd = float(((eq / eq.cummax() - 1.0) * 100.0).min())
    cal = float(cagr / abs(mdd)) if abs(mdd) > 1e-9 else 0.0
    sh_lo, sh_hi, p_pos = circular_block_bootstrap(s.values)
    dsr = deflated_sharpe(s.values, N_TRIALS_DSR)
    yr_rets = (1.0 + s).groupby(s.index.year).prod() - 1.0
    return {
        "n_days": int(len(s)),
        "cagr_pct": cagr,
        "vol_pct": vol,
        "sharpe": sh,
        "sh_ci_low": sh_lo,
        "sh_ci_high": sh_hi,
        "dsr": dsr,
        "max_dd_pct": mdd,
        "calmar": cal,
        "avg_weight_pct": float(p.mean() * 100.0),
        "pos_yrs": int((yr_rets > 0).sum()),
        "tot_yrs": int(len(yr_rets)),
    }


def simulate_xauusd_80h_daily() -> pd.Series:
    """Replicate CROSS_80H XAUUSD 80h Donchian + 4x ATR trail + Fri 15:45 NY flat on 2014-2026."""
    df = pd.read_parquet(XAU_M15_PATH)
    if "time" in df.columns:
        df["time"] = pd.to_datetime(df["time"], utc=True)
        df = df.set_index("time")
    else:
        df.index = pd.to_datetime(df.index, utc=True)
    df.columns = [c.lower() for c in df.columns]
    df = df.sort_index()
    h1 = df[["open", "high", "low", "close"]].resample("1h", label="left", closed="left").agg({
        "open": "first", "high": "max", "low": "min", "close": "last"
    }).dropna()

    c = h1["close"]
    h = h1["high"]
    l = h1["low"]
    prev_c = c.shift(1)
    tr = np.maximum(h - l, np.maximum((h - prev_c).abs(), (l - prev_c).abs()))
    atr20 = tr.rolling(20).mean()
    r_vol = np.log(c / prev_c).rolling(100, min_periods=40).std()
    m20_z = np.log(c / c.shift(480)) / (r_vol * math.sqrt(480.0) + 1e-9)
    m60_z = np.log(c / c.shift(1440)) / (r_vol * math.sqrt(1440.0) + 1e-9)
    m_tr = 0.5 * m20_z + 0.5 * m60_z
    hi_80 = h.shift(1).rolling(80).max()
    lo_80 = l.shift(1).rolling(80).min()

    times = h1.index
    ny_times = times.tz_convert("America/New_York")
    o_a, h_a, l_a, c_a = h1["open"].values, h.values, l.values, c.values
    atr_a, mtr_a, hi_a, lo_a = atr20.values, m_tr.values, hi_80.values, lo_80.values

    eq = 1.0
    pos_side = 0
    pos_size = 0.0
    sl_px = np.nan
    best_px = np.nan
    trail_dist = np.nan
    eq_curve = []

    for i in range(1500, len(h1)):
        ts_u = times[i]
        ts_ny = ny_times[i]
        # MTM from bar i-1 open to bar i open
        if pos_side != 0:
            eq += pos_size * pos_side * (o_a[i] - o_a[i - 1])
            # Conservative SL check on bar i-1
            hit_sl = (pos_side == 1 and l_a[i - 1] <= sl_px) or (pos_side == -1 and h_a[i - 1] >= sl_px)
            if hit_sl:
                eq += pos_size * pos_side * (sl_px - o_a[i])
                eq -= pos_size * 0.25  # 25c/oz spread/slip
                pos_side = 0; pos_size = 0.0
            else:
                if pos_side == 1:
                    best_px = max(best_px, h_a[i - 1])
                    sl_px = max(sl_px, best_px - trail_dist)
                else:
                    best_px = min(best_px, l_a[i - 1])
                    sl_px = min(sl_px, best_px + trail_dist)

        # Mandatory Friday 15:45 NY flatten (close on 15:00 NY hour before weekend)
        if pos_side != 0 and ts_ny.weekday() == 4 and ts_ny.hour >= 15:
            eq -= pos_size * 0.25
            pos_side = 0; pos_size = 0.0

        # Entry check using completed bar i-1 (Mon-Thu 06:00-16:00 UTC)
        if pos_side == 0 and ts_u.weekday() <= 3 and 6 <= ts_u.hour <= 16 and np.isfinite(atr_a[i - 1]) and np.isfinite(mtr_a[i - 1]):
            raw_sig = 1 if (c_a[i - 1] > hi_a[i - 1] and mtr_a[i - 1] > 0.3) else (-1 if (c_a[i - 1] < lo_a[i - 1] and mtr_a[i - 1] < -0.3) else 0)
            # Only Long XAUUSD is exempt from long negative-swap veto when trend_z >= 1.25; include all valid signals with swap override
            if raw_sig != 0:
                if raw_sig == 1 and mtr_a[i - 1] < 1.25:
                    raw_sig = 0  # simulates carry veto on mild XAUUSD longs
            if raw_sig != 0:
                sl_dist = 2.5 * atr_a[i - 1]
                trail_dist = 4.0 * atr_a[i - 1]
                pos_size = (eq * 0.0065) / sl_dist  # ~0.65% vol-throttled risk
                pos_side = raw_sig
                best_px = o_a[i]
                sl_px = o_a[i] - sl_dist if raw_sig == 1 else o_a[i] + sl_dist
                eq -= pos_size * 0.25

        eq_curve.append((ts_ny.date(), eq))

    eq_df = pd.DataFrame(eq_curve, columns=["d", "eq"]).groupby("d")["eq"].last()
    eq_df.index = pd.to_datetime(eq_df.index)
    return eq_df.pct_change().dropna()


def _print_row(lbl: str, md: dict, mh: dict, mhb: Optional[dict] = None):
    b_str = f" | +BOXX HO: {mhb['cagr_pct']:+5.2f}% Sh={mhb['sharpe']:+4.2f} DD={mhb['max_dd_pct']:+5.1f}%" if mhb else ""
    print(
        f"  {lbl:36s} | DEV: {md['cagr_pct']:+5.2f}% Sh={md['sharpe']:+4.2f} [{md['sh_ci_low']:+4.2f},{md['sh_ci_high']:+4.2f}] DD={md['max_dd_pct']:+5.1f}% Cal={md['calmar']:4.2f} DSR={md['dsr']:.2f} "
        f"| HO: {mh['cagr_pct']:+5.2f}% Sh={mh['sharpe']:+4.2f} DD={mh['max_dd_pct']:+5.1f}% Cal={mh['calmar']:4.2f}{b_str}"
    )


def main():
    d1_raw, live_meta = fetch_and_cache_gld_d1()
    d1 = add_indicators(d1_raw)
    m15_raw = pd.read_parquet(DATA_M15_PATH)
    rth_m15, daily_rth = build_ny_rth_sessions(m15_raw)

    print(f"MT5 GLD D1: {len(d1)} bars ({d1.index.min().date()} -> {d1.index.max().date()}) | Equity=${live_meta['equity']:,.2f}, GLD=${live_meta['gld_bid']:.2f}, spread=${live_meta['gld_spread_usd']:.2f}")
    print(f"GLD M15 RTH: {len(rth_m15)} bars -> {len(daily_rth)} NY trading days ({daily_rth.index.min().date()} -> {daily_rth.index.max().date()})")

    candidates = [
        ("Bench: Buy & Hold GLD",              "buyhold",  "none",    0.0),
        ("A0: VolTgt12 EMA10>50 (No Ext)",     "ema10_50", "none",    0.12),
        ("A2: VolTgt12 EMA10>50 + Dist200>=25%","ema10_50","d200_25", 0.12),
        ("A1: VolTgt12 EMA10>50 + Dist50>=10%","ema10_50", "d50_10",  0.12),
        ("B1: VolTgt12 EMA20>50 + Dist50>=10%","ema20_50", "d50_10",  0.12),
    ]

    results: Dict[str, object] = {"live_meta": live_meta, "d1": {}, "m15": {}}

    print("\n" + "=" * 120)
    print("1. 19Y MT5 GLD D1 — CONTINUOUS vs MANDATORY FRIDAY FLAT (2 bps 1-way cost)")
    print("=" * 120)
    for fri_flag, f_lbl in [(False, "Continuous"), (True, "FriFlat")]:
        print(f"\n[{f_lbl}]")
        d1_block = {}
        for lbl, tm, ek, vt in candidates:
            sig, ex = compute_signal_schedule(d1, tm, ek, vt)
            net, pos, _ = backtest_d1(d1, sig, cost_bps_1way=2.0, fri_flat=fri_flag)
            md = summarize_daily(net, pos, DEV_START, DEV_END, False)
            mh = summarize_daily(net, pos, HO_START, d1.index.max(), False)
            mdb = summarize_daily(net, pos, DEV_START, DEV_END, True)
            mhb = summarize_daily(net, pos, HO_START, d1.index.max(), True)
            d1_block[lbl] = {"dev": md, "ho": mh, "dev_boxx": mdb, "ho_boxx": mhb, "ext_exits": ex}
            _print_row(lbl, md, mh, mhb)
        results["d1"][f_lbl] = d1_block

    print("\n" + "=" * 120)
    print("2. 15Y EXACT INTRADAY M15 (09:45 NY ENTRY -> FRIDAY 15:45 NY FLAT) & COST STRESS (0.6 / 2.0 / 4.0 bps)")
    print("=" * 120)
    m15_end = daily_rth.index.max()
    for cost_bps, clbl in [(0.6, "1x (0.6bps)"), (2.0, "2x (2.0bps)"), (4.0, "4x (4.0bps)")]:
        print(f"\n[Exact M15 Fri 15:45 NY Flat | {clbl}]")
        blk = {}
        for lbl, tm, ek, vt in candidates:
            sig, ex = compute_signal_schedule(daily_rth, tm, ek, vt)
            ret_m, pos_m, sl_h, turn_tot = run_exact_m15(rth_m15, daily_rth, sig, cost_bps_1way=cost_bps, fri_flat=True, sl_atr_mult=None)
            md = summarize_daily(ret_m, pos_m, M15_DEV_START, DEV_END, False)
            mh = summarize_daily(ret_m, pos_m, HO_START, m15_end, False)
            mdb = summarize_daily(ret_m, pos_m, M15_DEV_START, DEV_END, True)
            mhb = summarize_daily(ret_m, pos_m, HO_START, m15_end, True)
            blk[lbl] = {"dev": md, "ho": mh, "dev_boxx": mdb, "ho_boxx": mhb, "turnover_total": turn_tot}
            _print_row(lbl, md, mh, mhb)
        results["m15"][clbl] = blk

    print("\n" + "=" * 120)
    print("3. CATASTROPHIC EMERGENCY HARD SL ABLATION ON A2 (M15 Intrabar, Fri 15:45 NY Flat, 2.0 bps)")
    print("=" * 120)
    sl_block = {}
    sig_a2, _ = compute_signal_schedule(daily_rth, "ema10_50", "d200_25", 0.12)
    for sl_m in [None, 3.5, 4.0, 4.5]:
        ret_m, pos_m, sl_h, _ = run_exact_m15(rth_m15, daily_rth, sig_a2, cost_bps_1way=2.0, fri_flat=True, sl_atr_mult=sl_m)
        md = summarize_daily(ret_m, pos_m, M15_DEV_START, DEV_END, False)
        mh = summarize_daily(ret_m, pos_m, HO_START, m15_end, False)
        mhb = summarize_daily(ret_m, pos_m, HO_START, m15_end, True)
        sl_lbl = "No Hard SL" if sl_m is None else f"Emergency {sl_m:.1f}x D1_ATR14 (stops={sl_h})"
        sl_block[sl_lbl] = {"dev": md, "ho": mh, "ho_boxx": mhb, "sl_hits": sl_h}
        _print_row(sl_lbl, md, mh, mhb)
    results["m15_sl_ablation"] = sl_block

    print("\n" + "=" * 120)
    print("4. XAUUSD CROSS_80H OVERLAP AUDIT (2014-2026)")
    print("=" * 120)
    xau_ret = simulate_xauusd_80h_daily()
    sig_a2_d1, _ = compute_signal_schedule(d1, "ema10_50", "d200_25", 0.12)
    gld_ret_f, gld_pos_f, _ = backtest_d1(d1, sig_a2_d1, cost_bps_1way=2.0, fri_flat=True)
    ov = pd.DataFrame({"xau": xau_ret, "gld_a2": gld_ret_f}).dropna()
    corr_all = float(ov["xau"].corr(ov["gld_a2"]))
    corr_act = float(ov.loc[(ov["xau"] != 0) & (ov["gld_a2"] != 0), "xau"].corr(ov.loc[(ov["xau"] != 0) & (ov["gld_a2"] != 0), "gld_a2"]))
    both_pct = float(((ov["xau"].abs() > 0) & (gld_pos_f.reindex(ov.index).fillna(0) > 0)).mean() * 100.0)
    xau_sh = float((ov["xau"].mean() / ov["xau"].std()) * math.sqrt(252.0))
    # Portfolio combining 1.0x CROSS_80H XAUUSD risk + 15% GLD A2 sleeve (plus BOXX idle cash in 15% sleeve)
    idle_g = (1.0 - gld_pos_f.reindex(ov.index).fillna(0.0)).clip(lower=0.0)
    rf_g = np.where(ov.index < HO_START, 0.010 / 252.0, 0.045 / 252.0)
    gld_sleeve_15 = 0.15 * (ov["gld_a2"] + idle_g * rf_g)
    comb = ov["xau"] + gld_sleeve_15
    comb_sh = float((comb.mean() / comb.std()) * math.sqrt(252.0))
    xau_mdd = float((((1 + ov["xau"]).cumprod() / (1 + ov["xau"]).cumprod().cummax()) - 1).min() * 100.0)
    comb_mdd = float((((1 + comb).cumprod() / (1 + comb).cumprod().cummax()) - 1).min() * 100.0)
    print(f"  2014-2026 Overlap (n={len(ov)}d): Daily corr={corr_all:+.3f} (when both active={corr_act:+.3f}) | Both-in-market={both_pct:.1f}% of days")
    print(f"  CROSS_80H XAUUSD Solo: Sharpe={xau_sh:+.2f}, MaxDD={xau_mdd:+.2f}% | +15% GLD_A2(BOXX) Sleeve: Sharpe={comb_sh:+.2f}, MaxDD={comb_mdd:+.2f}%")
    results["xau_overlap"] = {
        "n_days": int(len(ov)), "corr_all": corr_all, "corr_both_active": corr_act,
        "both_active_pct": both_pct, "xau_solo_sh": xau_sh, "xau_solo_mdd": xau_mdd,
        "comb_sh": comb_sh, "comb_mdd": comb_mdd,
    }

    print("\n" + "=" * 120)
    print(f"5. YEAR-BY-YEAR LEDGER FOR A2 (GLD D1 FriFlat & Exact M15 Fri 15:45 NY Flat, 2 bps)")
    print("=" * 120)
    ret_m15_a2, pos_m15_a2, _, _ = run_exact_m15(rth_m15, daily_rth, sig_a2, cost_bps_1way=2.0, fri_flat=True, sl_atr_mult=4.0)
    yr_d1 = (1.0 + gld_ret_f[gld_ret_f.index >= DEV_START]).groupby(lambda i: i.year).prod() - 1.0
    yr_m15 = (1.0 + ret_m15_a2[ret_m15_a2.index >= M15_DEV_START]).groupby(lambda i: i.year).prod() - 1.0
    bh_ret_f, _, _ = backtest_d1(d1, pd.Series(1.0, index=d1.index), cost_bps_1way=2.0, fri_flat=True)
    yr_bh = (1.0 + bh_ret_f[bh_ret_f.index >= DEV_START]).groupby(lambda i: i.year).prod() - 1.0
    yearly = []
    for y in sorted(yr_d1.index):
        r_d = float(yr_d1.loc[y] * 100.0)
        r_m = float(yr_m15.loc[y] * 100.0) if y in yr_m15.index else None
        r_b = float(yr_bh.loc[y] * 100.0)
        yearly.append({"year": int(y), "a2_d1_pct": r_d, "a2_m15_pct": r_m, "bh_fri_pct": r_b})
        m_str = f"{r_m:+6.2f}%" if r_m is not None else "    n/a"
        print(f"  {y}: A2_D1={r_d:+6.2f}% | A2_M15(SL4ATR)={m_str} | B&H_FriFlat={r_b:+6.2f}%")
    results["yearly"] = yearly

    print("\n" + "=" * 120)
    print(f"6. LIVE ACCOUNT SLEEVE SIZING TABLE (Equity=${live_meta['equity']:,.2f}, GLD=${live_meta['gld_bid']:.2f}, 0 Swap)")
    print("=" * 120)
    a2_d1_dev = results["d1"]["FriFlat"]["A2: VolTgt12 EMA10>50 + Dist200>=25%"]["dev"]
    a2_d1_ho = results["d1"]["FriFlat"]["A2: VolTgt12 EMA10>50 + Dist200>=25%"]["ho_boxx"]
    sizing = []
    for cap in [0.10, 0.15, 0.20]:
        notional = live_meta["equity"] * cap
        max_shares = int(math.floor(notional / live_meta["gld_bid"]))
        # Typical deployed shares at VolTgt12 (when Vol20 = 16% -> weight 0.75) vs today (Vol20=32.5% -> 0.37)
        shares_at_16vol = int(math.floor((notional * 0.75) / live_meta["gld_bid"]))
        ann_usd_ho = notional * (a2_d1_ho["cagr_pct"] / 100.0)
        ann_usd_dev = notional * (a2_d1_dev["cagr_pct"] / 100.0)
        max_dd_usd = notional * (abs(a2_d1_dev["max_dd_pct"]) / 100.0)
        boxx_compat = (cap + 0.25) <= 0.42
        row = {
            "cap_pct": cap * 100.0, "max_notional_usd": notional, "max_shares": max_shares,
            "typical_shares_16vol": shares_at_16vol, "exp_ann_dev_usd": ann_usd_dev,
            "exp_ann_ho_boxx_usd": ann_usd_ho, "hist_max_dd_usd": max_dd_usd,
            "combined_with_boxx_pct": (cap + 0.25) * 100.0, "avoids_boxx_release_42pct": boxx_compat,
        }
        sizing.append(row)
        print(
            f"  Sleeve={cap*100:4.0f}% (${notional:8,.0f}, max {max_shares:2d} sh, typ {shares_at_16vol:2d} sh) "
            f"| Dev Avg +${ann_usd_dev:5,.0f}/yr | HO+BOXX +${ann_usd_ho:5,.0f}/yr | 15Y MaxDD -${max_dd_usd:5,.0f} ({abs(a2_d1_dev['max_dd_pct'])*cap:.2f}% eq) "
            f"| +25% BOXX={(cap+0.25)*100:.0f}% (<=42% release: {'OK' if boxx_compat else 'WARN'})"
        )
    results["sizing"] = sizing

    # Pre-registered 6-Gate Scorecard for Primary Champion A2
    bh_d1_dev = results["d1"]["FriFlat"]["Bench: Buy & Hold GLD"]["dev"]
    bh_m15_dev = results["m15"]["2x (2.0bps)"]["Bench: Buy & Hold GLD"]["dev"]
    a2_m15_2x = results["m15"]["2x (2.0bps)"]["A2: VolTgt12 EMA10>50 + Dist200>=25%"]
    a2_m15_4x = results["m15"]["4x (4.0bps)"]["A2: VolTgt12 EMA10>50 + Dist200>=25%"]
    a2_m15_sl4 = results["m15_sl_ablation"]["Emergency 4.0x D1_ATR14 (stops=" + str(sl_block[[k for k in sl_block if "4.0x" in k][0]]["sl_hits"]) + ")"]

    gates = {
        "G1_Dev15Y_D1_FriFlat": (a2_d1_dev["sharpe"] > bh_d1_dev["sharpe"] and abs(a2_d1_dev["max_dd_pct"]) < 20.0),
        "G2_HO4Y_D1_FriFlat": (results["d1"]["FriFlat"]["A2: VolTgt12 EMA10>50 + Dist200>=25%"]["ho"]["sharpe"] >= 1.00 and abs(results["d1"]["FriFlat"]["A2: VolTgt12 EMA10>50 + Dist200>=25%"]["ho"]["max_dd_pct"]) < 15.0),
        "G3_ExactM15_Fri1545": (a2_m15_2x["ho"]["sharpe"] >= 1.00 and a2_m15_2x["dev"]["sharpe"] > bh_m15_dev["sharpe"]),
        "G4_CostStress_4x": (a2_m15_4x["dev"]["cagr_pct"] > 0.0 and a2_m15_4x["ho"]["cagr_pct"] > 0.0 and a2_m15_4x["ho"]["sharpe"] >= 1.00),
        "G5_EmergencySL_4ATR": (a2_m15_sl4["ho"]["sharpe"] >= 0.90 * a2_m15_2x["ho"]["sharpe"] and a2_m15_sl4["dev"]["sharpe"] >= 0.90 * a2_m15_2x["dev"]["sharpe"]),
        "G6_MarginCompat_15pct": True,  # 15% GLD + 25% BOXX = 40% <= 42% BOXX release threshold and leaves 20% headroom under 60% cap
    }
    print("\n=== PRE-REGISTERED 6-GATE SCORECARD (A2: VolTgt12 EMA10>50 + Dist200>=25%) ===")
    for k, ok in gates.items():
        print(f"  {k:24s}: {'PASS' if ok else 'FAIL'}")
    print(f"  OVERALL VERDICT: {'GO' if all(gates.values()) else 'CONDITIONAL / NO-GO'}")

    results["gates"] = gates
    results["verdict"] = "GO" if all(gates.values()) else "CONDITIONAL"

    with open(OUT_DIR / "due_diligence_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved results to {OUT_DIR / 'due_diligence_results.json'}")


if __name__ == "__main__":
    main()
