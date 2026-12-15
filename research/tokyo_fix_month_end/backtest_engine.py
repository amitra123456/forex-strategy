"""
Causal Intraday Event Backtest Engine & Statistical Validation Suite
====================================================================
Simulates fixed-window short events (Month-End Tokyo Post-Fix & Day-25 sleeve)
under strict causal ATR calculation (zero lookahead), conservative Bid/Ask stop-loss
precedence, zero breakeven (per GEMINI.md), and full statistical diagnostics.
"""

from __future__ import annotations

import math
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

DATA_DIR_12Y = Path(__file__).resolve().parent.parent.parent / "data" / "historical_12y"


def load_m15_utc(symbol: str) -> pd.DataFrame:
    """Load 12Y UTC M15 parquet with lowercase OHLCV columns sorted ascending."""
    path = DATA_DIR_12Y / f"{symbol}_M15_12Y_2014_2026.parquet"
    df = pd.read_parquet(path)
    if "time" in df.columns:
        df["time"] = pd.to_datetime(df["time"], utc=True)
        df = df.set_index("time")
    else:
        df.index = pd.to_datetime(df.index, utc=True)
    df.columns = [c.lower() for c in df.columns]
    return df.sort_index()


def _true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_c = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_c).abs()
    tr3 = (low - prev_c).abs()
    return np.maximum(tr1, np.maximum(tr2, tr3))


def build_causal_atr_tables(
    df_bars: pd.DataFrame,
    pip_size: float = 0.01,
    atr_period: int = 14,
) -> Tuple[pd.Series, pd.Series]:
    """
    Build strictly causal H1 ATR(14) and D1 ATR(14) series (in pips) from M15 or M5 bars.
      - h1_atr14: indexed by UTC H1 bar open timestamp `ts`; value at `ts` is SMA(TR, 14)
        computed strictly from COMPLETED H1 bars ending at or before `ts` (via `.shift(1)`).
      - d1_atr14: indexed by UTC date `d`; value at `d` is SMA(TR, 14) computed strictly
        from COMPLETED D1 bars ending at or before `d - 1` (via `.shift(1)`).
    """
    ohlc = {"open": "first", "high": "max", "low": "min", "close": "last"}

    h1 = df_bars[["open", "high", "low", "close"]].resample("1h", label="left", closed="left").agg(ohlc).dropna()
    h1_tr = _true_range(h1["high"], h1["low"], h1["close"])
    h1_atr = (h1_tr.rolling(atr_period, min_periods=atr_period).mean().shift(1)) / pip_size

    d1 = df_bars[["open", "high", "low", "close"]].resample("1D", label="left", closed="left").agg(ohlc).dropna()
    # Drop Sunday partial open bars (< 2h of trading) if any so D1 TR reflects full weekday sessions
    d1 = d1[d1.index.weekday < 5]
    d1_tr = _true_range(d1["high"], d1["low"], d1["close"])
    d1_atr = (d1_tr.rolling(atr_period, min_periods=atr_period).mean().shift(1)) / pip_size
    d1_atr.index = d1_atr.index.date

    return h1_atr, d1_atr


def _resolve_sl_pips(
    sl_mode: str,
    sl_mult: float,
    h1_atr_pips: float,
    d1_atr_pips: float,
    sl_floor_pips: float,
    sl_cap_pips: float,
) -> Optional[float]:
    if sl_mode == "none":
        return None
    if sl_mode == "fixed":
        raw = sl_mult
    elif sl_mode == "h1_atr":
        if np.isnan(h1_atr_pips) or h1_atr_pips <= 0:
            return None
        raw = sl_mult * h1_atr_pips
    elif sl_mode == "d1_atr":
        if np.isnan(d1_atr_pips) or d1_atr_pips <= 0:
            return None
        raw = sl_mult * d1_atr_pips
    else:
        raise ValueError(f"Unknown sl_mode: {sl_mode!r}")
    return float(max(sl_floor_pips, min(sl_cap_pips, raw)))


def simulate_events(
    df_bars: pd.DataFrame,
    event_dates: Iterable[date],
    entry_hm: Tuple[int, int] = (1, 0),
    exit_hm: Tuple[int, int] = (2, 30),
    sl_mode: str = "none",
    sl_mult: float = 0.0,
    sl_floor_pips: float = 12.0,
    sl_cap_pips: float = 60.0,
    spread_pips: float = 0.0,
    spread_series_pips: Optional[pd.Series] = None,
    pip_size: float = 0.01,
    boj_decision_dates: Optional[set] = None,
    boj_day1_dates: Optional[set] = None,
    skip_boj_decision: bool = False,
    r_norm_fallback_pips: Optional[float] = None,
) -> pd.DataFrame:
    """
    Simulate Short trades on specified calendar dates over [entry_hm, exit_hm) UTC.

    Bid/Ask Execution Semantics:
      - Bars contain Bid OHLC (MT5 FX standard).
      - Short entry fills at Bid = entry_bar.open.
      - Exit fills at Ask = exit_bar.open + spread.
      - Stop-loss on Short triggers when Ask High >= Bid_entry + sl_dist, i.e.,
        bar.high + spread_pips * pip_size >= Bid_entry + sl_pips * pip_size.
        When triggered, trade exits at exact -sl_pips net (inclusive of exit spread).
      - Zero breakeven protection is ever applied (GEMINI.md).
    """
    boj_dec = boj_decision_dates or set()
    boj_d1 = boj_day1_dates or set()

    target_set = sorted(set(event_dates))
    if skip_boj_decision:
        target_set = [d for d in target_set if d not in boj_dec]
    target_lookup = set(target_set)

    h1_atr, d1_atr = build_causal_atr_tables(df_bars, pip_size=pip_size, atr_period=14)
    # Index H1 ATR by (date, hour) corresponding to the bar containing entry_hm.
    # For entry_hm=(0, 55), entry timestamp is 00:55 UTC, so only completed bars < 00:55
    # (up to 23:00-00:00 UTC) are completed; h1_atr at hour=0 contains SMA through 23:00-00:00.
    # For entry_hm=(1, 0), entry timestamp is 01:00 UTC, so h1_atr at hour=1 contains SMA through 00:00-01:00.
    h1_lookup: Dict[Tuple[date, int], float] = {
        (ts.date(), ts.hour): float(val)
        for ts, val in h1_atr.items()
        if pd.notna(val)
    }
    d1_lookup: Dict[date, float] = {
        d: float(val) for d, val in d1_atr.items() if pd.notna(val)
    }

    eh, em = entry_hm
    xh, xm = exit_hm
    e_min = eh * 60 + em
    x_min = xh * 60 + xm

    d_series = pd.Series(df_bars.index.date, index=df_bars.index)
    sub_all = df_bars[d_series.isin(target_lookup)]
    grouped = {d: grp for d, grp in sub_all.groupby(sub_all.index.date)}

    rows: List[Dict[str, object]] = []
    for d in target_set:
        grp = grouped.get(d)
        if grp is None or len(grp) == 0:
            continue
        mins = grp.index.hour * 60 + grp.index.minute
        ent_rows = grp[mins == e_min]
        ex_rows = grp[mins == x_min]
        if len(ent_rows) == 0 or len(ex_rows) == 0:
            continue

        entry_ts = ent_rows.index[0]
        entry_price = float(ent_rows["open"].iloc[0])
        exit_open = float(ex_rows["open"].iloc[0])

        # Determine effective spread (either fixed stress value or bar-recorded actual)
        if spread_series_pips is not None:
            ex_ts = ex_rows.index[0]
            eff_spread = float(spread_series_pips.get(ex_ts, spread_pips)) + float(spread_pips)
        else:
            eff_spread = float(spread_pips)

        h1_val = h1_lookup.get((d, eh), np.nan)
        d1_val = d1_lookup.get(d, np.nan)
        sl_pips = _resolve_sl_pips(
            sl_mode=sl_mode,
            sl_mult=sl_mult,
            h1_atr_pips=h1_val,
            d1_atr_pips=d1_val,
            sl_floor_pips=sl_floor_pips,
            sl_cap_pips=sl_cap_pips,
        )
        if sl_mode != "none" and sl_pips is None:
            # Skip earliest warm-up month(s) before 14 bars exist
            continue

        hold_bars = grp[(mins >= e_min) & (mins < x_min)]
        if len(hold_bars) == 0:
            continue

        # MAE (Bid high above Bid entry) and MFE (Bid entry minus Bid low)
        mae_bid_pips = float((hold_bars["high"].max() - entry_price) / pip_size)
        mfe_bid_pips = float((entry_price - hold_bars["low"].min()) / pip_size)
        gross_pips = float((entry_price - exit_open) / pip_size)

        stopped_out = False
        if sl_pips is not None:
            ask_high_pips = (hold_bars["high"].max() - entry_price) / pip_size + eff_spread
            if ask_high_pips >= sl_pips:
                stopped_out = True
                net_pips = -float(sl_pips)
            else:
                net_pips = gross_pips - eff_spread
        else:
            net_pips = gross_pips - eff_spread

        rows.append({
            "date": pd.Timestamp(d),
            "entry_utc": entry_ts,
            "exit_utc": ex_rows.index[0],
            "weekday": entry_ts.strftime("%a"),
            "entry_price": entry_price,
            "exit_price": exit_open,
            "spread_pips": eff_spread,
            "h1_atr14_pips": h1_val,
            "d1_atr14_pips": d1_val,
            "sl_pips": sl_pips if sl_pips is not None else np.nan,
            "gross_pips": gross_pips,
            "net_pips": net_pips,
            "stopped_out": stopped_out,
            "mae_pips": mae_bid_pips,
            "mfe_pips": mfe_bid_pips,
            "is_boj_decision": d in boj_dec,
            "is_boj_day1": d in boj_d1,
        })

    out = pd.DataFrame(rows)
    if len(out) == 0:
        return out
    out = out.set_index("date").sort_index()
    denom = out["sl_pips"].copy()
    if denom.isna().all():
        fallback = r_norm_fallback_pips if r_norm_fallback_pips is not None else float(out["h1_atr14_pips"].median() * 3.0)
        denom = fallback if (fallback and not np.isnan(fallback) and fallback > 0) else 25.0
    out["r_mult"] = out["net_pips"] / denom
    return out


def circular_block_bootstrap(
    r_values: np.ndarray,
    ann_factor: float = 12.0,
    block_len: int = 3,
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, float]:
    """Circular block bootstrap CIs for Sharpe and Mean R."""
    arr = np.asarray(r_values, dtype=float)
    n = len(arr)
    if n < 6:
        return {
            "sh_ci_low": np.nan, "sh_ci_high": np.nan,
            "mean_ci_low": np.nan, "mean_ci_high": np.nan,
            "p_boot_gt0": np.nan,
        }
    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(n / block_len))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    offsets = np.arange(block_len)
    idx = (starts[:, :, None] + offsets[None, None, :]) % n
    samples = arr[idx].reshape(n_boot, n_blocks * block_len)[:, :n]

    means = samples.mean(axis=1)
    stds = samples.std(axis=1, ddof=1)
    sharpes = np.where(stds > 1e-12, (means / stds) * math.sqrt(ann_factor), 0.0)
    return {
        "sh_ci_low": float(np.percentile(sharpes, 2.5)),
        "sh_ci_high": float(np.percentile(sharpes, 97.5)),
        "mean_ci_low": float(np.percentile(means, 2.5)),
        "mean_ci_high": float(np.percentile(means, 97.5)),
        "p_boot_gt0": float((means > 0).mean()),
    }


def deflated_sharpe_ratio(
    r_values: np.ndarray,
    ann_factor: float = 12.0,
    n_trials: int = 1,
) -> float:
    """
    Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR):
    Probabilistic Sharpe Ratio adjusted for non-normality and multiple testing.
    """
    arr = np.asarray(r_values, dtype=float)
    n = len(arr)
    if n < 10:
        return np.nan
    std = float(arr.std(ddof=1))
    if std <= 1e-12:
        return 0.0
    sr_per_trade = float(arr.mean()) / std
    skew = float(stats.skew(arr, bias=False))
    kurt_excess = float(stats.kurtosis(arr, fisher=True, bias=False))
    kurt = kurt_excess + 3.0

    # Benchmark per-trade SR under N independent trials
    if n_trials <= 1:
        sr0 = 0.0
    else:
        euler_gamma = 0.5772156649
        z1 = stats.norm.ppf(1.0 - 1.0 / n_trials)
        z2 = stats.norm.ppf(1.0 - 1.0 / (n_trials * math.e))
        # Expected maximum standardized SR under null across n_trials:
        sr0 = ((1.0 - euler_gamma) * z1 + euler_gamma * z2) / math.sqrt(max(n - 1, 1))

    denom_sq = 1.0 - skew * sr_per_trade + ((kurt - 1.0) / 4.0) * (sr_per_trade ** 2)
    if denom_sq <= 1e-9:
        denom_sq = 1e-9
    z = (sr_per_trade - sr0) * math.sqrt(max(n - 1, 1)) / math.sqrt(denom_sq)
    return float(stats.norm.cdf(z))


def compute_metrics(
    r_series: pd.Series,
    net_pips_series: Optional[pd.Series] = None,
    n_trials: int = 1,
    risk_pct: float = 0.005,
) -> Dict[str, float]:
    """Compute comprehensive performance, risk, and statistical validity metrics."""
    s = r_series.dropna().astype(float)
    n = len(s)
    if n == 0:
        return {"n": 0}
    span_years = max((s.index.max() - s.index.min()).days / 365.25, 0.25) if n > 1 else 1.0
    tpy = n / span_years
    arr = s.values
    mean_r = float(arr.mean())
    med_r = float(np.median(arr))
    std_r = float(arr.std(ddof=1)) if n > 1 else 0.0
    wr = float((arr > 0).mean() * 100.0)
    gp = float(arr[arr > 0].sum())
    gl = float(-arr[arr < 0].sum())
    pf = float(gp / gl) if gl > 1e-12 else float("inf")
    sharpe = float((mean_r / std_r) * math.sqrt(tpy)) if std_r > 1e-12 else 0.0
    downside = arr[arr < 0]
    down_std = float(np.sqrt(np.mean(downside ** 2))) if len(downside) > 0 else 0.0
    sortino = float((mean_r / down_std) * math.sqrt(tpy)) if down_std > 1e-12 else float("inf")

    tot_r = float(arr.sum())
    cum_r = np.cumsum(arr)
    peak_r = np.maximum.accumulate(np.insert(cum_r, 0, 0.0))[1:]
    max_dd_r = float((cum_r - peak_r).min())

    # Compounded equity metrics at risk_pct
    eq = np.cumprod(1.0 + arr * risk_pct)
    eq_peak = np.maximum.accumulate(np.insert(eq, 0, 1.0))[1:]
    max_dd_pct = float(((eq / eq_peak) - 1.0).min() * 100.0)
    final_eq = float(eq[-1])
    cagr_pct = float((final_eq ** (1.0 / span_years) - 1.0) * 100.0) if final_eq > 0 else -100.0
    calmar = float(cagr_pct / abs(max_dd_pct)) if abs(max_dd_pct) > 1e-9 else float("inf")

    if n >= 3 and std_r > 1e-12:
        t_stat, p_tt = stats.ttest_1samp(arr, 0.0)
        try:
            _, p_wil = stats.wilcoxon(arr, zero_method="wilcox", alternative="two-sided")
        except Exception:
            p_wil = np.nan
    else:
        t_stat, p_tt, p_wil = np.nan, np.nan, np.nan

    boot = circular_block_bootstrap(arr, ann_factor=tpy, block_len=3, n_boot=5000, seed=42)
    dsr = deflated_sharpe_ratio(arr, ann_factor=tpy, n_trials=n_trials)

    # Ex-best-2-trades sensitivity
    if n > 4:
        ex2 = np.sort(arr)[:-2]
        ex2_mean = float(ex2.mean())
        ex2_gp = float(ex2[ex2 > 0].sum())
        ex2_gl = float(-ex2[ex2 < 0].sum())
        ex2_pf = float(ex2_gp / ex2_gl) if ex2_gl > 1e-12 else float("inf")
    else:
        ex2_mean, ex2_pf = np.nan, np.nan

    # Year positivity
    yr_sums = s.groupby(s.index.year).sum()
    pos_yrs = int((yr_sums > 0).sum())
    tot_yrs = int(len(yr_sums))
    worst_yr_r = float(yr_sums.min()) if tot_yrs > 0 else np.nan

    out = {
        "n": int(n),
        "tpy": float(tpy),
        "mean_r": mean_r,
        "med_r": med_r,
        "win_rate": wr,
        "pf": pf,
        "sharpe": sharpe,
        "sortino": sortino,
        "total_r": tot_r,
        "max_dd_r": max_dd_r,
        "max_dd_pct": max_dd_pct,
        "cagr_pct": cagr_pct,
        "calmar": calmar,
        "t_stat": float(t_stat),
        "p_ttest": float(p_tt),
        "p_wilcoxon": float(p_wil),
        "dsr": dsr,
        "sh_ci_low": boot["sh_ci_low"],
        "sh_ci_high": boot["sh_ci_high"],
        "ex2_mean_r": ex2_mean,
        "ex2_pf": ex2_pf,
        "pos_yrs": pos_yrs,
        "tot_yrs": tot_yrs,
        "worst_yr_r": worst_yr_r,
    }
    if net_pips_series is not None:
        npips = net_pips_series.dropna().astype(float)
        out["mean_pips"] = float(npips.mean())
        out["med_pips"] = float(npips.median())
        out["total_pips"] = float(npips.sum())
    return out
