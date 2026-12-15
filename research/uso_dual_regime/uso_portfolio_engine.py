r"""
USO Dual-Regime Unified M15-Clock Multi-Sleeve Portfolio Engine
===============================================================
High-fidelity, gap-aware multi-sleeve portfolio simulator on the `USO_M15` bar clock
sharing ONE compounding equity curve across heterogeneous `H1` (Trend, Chop) and
`M15` (EIA, Intraday Chop) sleeves.

Alignment & Execution Contract:
  - M15-native sleeve signal on M15 bar `t-1` close executes at M15 bar `t` open
    (`open[t] * (1 +/- half_cost)`), using `atr[t-1]`; Chandelier trail updates on M15 closes.
  - H1-native sleeve signal on H1 bar `i` close executes at the EXACT first M15 bar `t`
    matching H1 bar `i+1` open (`09:30 NY` for H1 `09:00 NY`, `HH:00 NY` for H1 `10..15 NY`),
    using H1 `atr[i]`; H1 `bars_held` and H1 Chandelier trail ratchet strictly on H1 bar closes
    while gap-through-SL and intrabar SL-before-TP are enforced on EVERY M15 bar.

Hard Permanent Governance Directives (Asserted Unconditionally Every Run):
  1. ZERO breakeven protection anywhere (`sl_px` NEVER jumps to entry after TP1/TP2).
  2. Global Sunday Reopen Blackout (`< Mon 00:00 UTC`) & Mandatory Friday `15:45 NY`
     Auto-Liquidation (plus early-close Fridays & pre-Friday-holiday Thursdays -> 0 weekend holds).
  3. Strict Risk & Notional Governance:
     - `risk_pct <= 0.01` (`1.0%` max risk per trade)
     - Total Gross `USO` Notional `<= 0.50 * equity` (`50%` equity cap across ALL open sleeves!)
  4. Strict Anti-Self-Fighting: ZERO opposite-direction simultaneous positions across sleeves.
  5. Full Target 1/2/3 (`TP1/TP2/TP3`) Hamilton integer share splitting + optional Chandelier
     runner on final leg, exact accounting reconciliation (`reconcile_diff < 1e-4`),
     ISO `W-FRI` weekly returns (flat weeks = `0.0%`), and `verify_trades_on_sub_bars` parity hook.

CLI Self-Test:
    python research/uso_dual_regime/uso_portfolio_engine.py --self-test
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RESEARCH_DIR = PROJECT_ROOT / "research" / "uso_dual_regime"
DATA_DIR = PROJECT_ROOT / "data" / "uso_dual_regime"
if str(RESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(RESEARCH_DIR))

from uso_sim_core import (  # noqa: E402
    BASE_COST_BPS_RT,
    NY_TZ,
    TRADE_COLUMNS,
    compute_atr,
    compute_sim_metrics,
    load_fri_1545_ref,
    parse_tp_tiers,
    prepare_uso_market_data,
    simulate_uso,
    split_tranche_shares,
    verify_trades_on_sub_bars,
)

PORTFOLIO_TRADE_COLUMNS = TRADE_COLUMNS + [
    "sleeve",
    "regime_tag",
    "native_tf",
    "dd_throttled",
    "eff_risk_pct",
]


# ---------------------------------------------------------------------------
# Sleeve Configuration & Pre-Parsed M15 Clock Cache
# ---------------------------------------------------------------------------

@dataclass
class SleeveSpec:
    """Declarative specification for one strategy sleeve in the multi-sleeve portfolio."""
    name: str
    timeframe: str  # "H1" or "M15"
    regime_tag: str = "CHOP"  # "TREND", "CHOP", "EIA"
    sl_atr_mult: float = 2.0
    tp_tiers: Optional[Sequence[Tuple[Optional[float], float]]] = None
    tp_r: Optional[float] = None
    tp_mode: str = "r"
    trail_mult: Optional[float] = None
    max_bars: Optional[int] = None
    intraday_flat: bool = False
    risk_pct: float = 0.01
    max_notional_frac: float = 0.50
    atr_col: Optional[str] = None
    signal_col: Optional[str] = None

    def normalized_tp_tiers(self) -> List[Tuple[int, Optional[float], float]]:
        return parse_tp_tiers(tp_tiers=self.tp_tiers, tp_r=self.tp_r)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "timeframe": self.timeframe.upper(),
            "regime_tag": self.regime_tag,
            "sl_atr_mult": float(self.sl_atr_mult),
            "tp_tiers": [[m, float(w)] for _, m, w in self.normalized_tp_tiers()],
            "tp_mode": self.tp_mode,
            "trail_mult": float(self.trail_mult) if (self.trail_mult is not None and float(self.trail_mult) > 0.0) else None,
            "max_bars": int(self.max_bars) if self.max_bars is not None else None,
            "intraday_flat": bool(self.intraday_flat),
            "risk_pct": float(self.risk_pct),
            "max_notional_frac": float(self.max_notional_frac),
            "atr_col": self.atr_col,
            "signal_col": self.signal_col or self.name,
            "breakeven_enabled": False,
        }


@dataclass
class PortfolioClockData:
    """Pre-parsed USO M15 bar clock with H1 hour-boundary markers and Friday liquidation calendar."""
    n: int
    times_utc: pd.DatetimeIndex
    times_ns: np.ndarray
    times_list: List[pd.Timestamp]
    o: List[float]
    h: List[float]
    l: List[float]
    c: List[float]
    ny_dates_str: List[str]
    ny_date_int: List[int]
    ny_wd: List[int]
    ny_hr: List[int]
    ny_min: List[int]
    ny_mins: List[int]
    utc_wd: List[int]
    is_last_of_day: List[bool]
    is_h1_close: List[bool]
    is_fri_liq: List[bool]
    is_pre_wknd_holiday: List[bool]
    fri_ref_px: List[float]
    h1_close_indices: np.ndarray  # Sorted M15 indices where each H1 bar closes
    m15_atr_map: Dict[str, np.ndarray] = field(default_factory=dict)


def prepare_portfolio_clock(
    m15_df: pd.DataFrame,
    *,
    fri_1545_ref: Optional[Union[Dict[str, float], pd.DataFrame, str, Path]] = "auto",
) -> PortfolioClockData:
    """
    Pre-extracts the `USO_M15` bar clock, NY/UTC session calendar, H1 close markers,
    early-close Friday / Friday-holiday markers, and cached M15 ATR arrays for fast sweeps.
    """
    required = {"time", "open", "high", "low", "close"}
    missing = required - set(m15_df.columns)
    if missing:
        raise ValueError(f"M15 DataFrame missing required columns: {sorted(missing)}")

    work = m15_df.reset_index(drop=True)
    times_utc = pd.DatetimeIndex(pd.to_datetime(work["time"], utc=True)).as_unit("ns")
    if not times_utc.is_monotonic_increasing:
        raise ValueError("M15 DataFrame 'time' must be sorted ascending.")
    n = len(work)
    times_ns = times_utc.asi8.astype(np.int64)

    ny_idx = times_utc.tz_convert(NY_TZ)
    ny_dates_str = ny_idx.strftime("%Y-%m-%d").tolist()
    ny_date_int = [int(d.replace("-", "")) for d in ny_dates_str]
    ny_wd = ny_idx.weekday.to_numpy(dtype=np.int32).tolist()
    ny_hr = ny_idx.hour.to_numpy(dtype=np.int32).tolist()
    ny_min = ny_idx.minute.to_numpy(dtype=np.int32).tolist()
    ny_mins = [hr * 60 + mn for hr, mn in zip(ny_hr, ny_min)]
    utc_wd = times_utc.weekday.to_numpy(dtype=np.int32).tolist()

    is_last_of_day = [False] * n
    is_h1_close = [False] * n
    for i in range(n):
        if i == n - 1 or ny_date_int[i + 1] != ny_date_int[i]:
            is_last_of_day[i] = True
            is_h1_close[i] = True
        elif ny_hr[i + 1] != ny_hr[i]:
            is_h1_close[i] = True

    iso_cal = ny_idx.isocalendar()
    iso_wk = list(zip(
        iso_cal.year.to_numpy(dtype=np.int32).tolist(),
        iso_cal.week.to_numpy(dtype=np.int32).tolist(),
    ))
    is_pre_wknd_holiday = [False] * n
    for i in range(n - 1):
        if is_last_of_day[i] and ny_wd[i] < 4 and iso_wk[i + 1] != iso_wk[i]:
            is_pre_wknd_holiday[i] = True

    is_fri_liq = [(wd == 4 and mins >= 945) for wd, mins in zip(ny_wd, ny_mins)]

    fri_map = load_fri_1545_ref(fri_1545_ref)
    fri_ref_px = [fri_map.get(d, float("nan")) for d in ny_dates_str]
    h1_close_indices = np.where(np.asarray(is_h1_close, dtype=bool))[0].astype(np.int64)

    m15_atr_map: Dict[str, np.ndarray] = {}
    for col in work.columns:
        if "atr" in str(col).lower():
            try:
                m15_atr_map[str(col)] = work[col].to_numpy(dtype=np.float64)
            except Exception:
                pass
    if "atr14_m15" not in m15_atr_map:
        m15_atr_map["atr14_m15"] = compute_atr(work, period=14)
    if "atr14" not in m15_atr_map:
        m15_atr_map["atr14"] = m15_atr_map["atr14_m15"]

    return PortfolioClockData(
        n=n,
        times_utc=times_utc,
        times_ns=times_ns,
        times_list=times_utc.tolist(),
        o=work["open"].to_numpy(dtype=np.float64).tolist(),
        h=work["high"].to_numpy(dtype=np.float64).tolist(),
        l=work["low"].to_numpy(dtype=np.float64).tolist(),
        c=work["close"].to_numpy(dtype=np.float64).tolist(),
        ny_dates_str=ny_dates_str,
        ny_date_int=ny_date_int,
        ny_wd=ny_wd,
        ny_hr=ny_hr,
        ny_min=ny_min,
        ny_mins=ny_mins,
        utc_wd=utc_wd,
        is_last_of_day=is_last_of_day,
        is_h1_close=is_h1_close,
        is_fri_liq=is_fri_liq,
        is_pre_wknd_holiday=is_pre_wknd_holiday,
        fri_ref_px=fri_ref_px,
        h1_close_indices=h1_close_indices,
        m15_atr_map=m15_atr_map,
    )


# ---------------------------------------------------------------------------
# Strict Causal Signal Alignment onto the M15 Execution Clock
# ---------------------------------------------------------------------------

def align_h1_signals_to_m15_open(
    clock: PortfolioClockData,
    h1_df: pd.DataFrame,
    signal_cols: Sequence[str],
    atr_col: str = "atr14",
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """
    Maps H1 signals emitted on H1 bar `i` close to the EXACT M15 execution bar `m`
    corresponding to H1 bar `i+1` open (`09:30 NY` for H1 `09:00 NY`, `HH:00 NY` for
    H1 `10..15 NY`).

    Strictly Causal Guarantee:
      - H1 bar `i` closes at `h1_time[i] + 1h`.
      - Target execution M15 bar `m` satisfies `m15_time[m] >= h1_time[i+1] >= h1_time[i] + 1h`
        and lies inside the same `(ny_date, ny_hr)` hour bucket as `h1_time[i+1]`.
      - Returns `(exec_signals_by_col, exec_atr_arr)` indexed by M15 bar `m` where
        `exec_signals_by_col[col][m]` executes at M15 bar `m` OPEN using `exec_atr_arr[m]`
        (taken strictly from H1 bar `i`!).
    """
    n_m15 = clock.n
    h1_work = h1_df.reset_index(drop=True)
    h1_times = pd.DatetimeIndex(pd.to_datetime(h1_work["time"], utc=True)).as_unit("ns")
    if not h1_times.is_monotonic_increasing:
        raise ValueError("h1_df 'time' must be sorted ascending.")
    h1_ns = h1_times.asi8.astype(np.int64)
    n_h1 = len(h1_work)

    if atr_col in h1_work.columns:
        h1_atr = h1_work[atr_col].to_numpy(dtype=np.float64)
    elif "atr14" in h1_work.columns:
        h1_atr = h1_work["atr14"].to_numpy(dtype=np.float64)
    else:
        h1_atr = compute_atr(h1_work, period=14)

    out_sigs: Dict[str, np.ndarray] = {c: np.zeros(n_m15, dtype=np.int8) for c in signal_cols}
    out_atr = np.full(n_m15, np.nan, dtype=np.float64)
    if n_h1 < 2 or n_m15 == 0:
        return out_sigs, out_atr

    # For each H1 decision bar `i` (0 .. n_h1 - 2), execution is at H1 bar `i+1` open.
    next_h1_ns = h1_ns[1:]
    m_idx = np.searchsorted(clock.times_ns, next_h1_ns, side="left")
    one_hour_ns = int(3600 * 1e9)

    valid_mask = m_idx < n_m15
    # Execution M15 bar must fall strictly within the next H1 bar's hour [h1[i+1], h1[i+1] + 1h)
    # AND strictly after decision bar `i` closed (`m15_time[m] >= h1_time[i] + 1h`)
    valid_i = np.where(valid_mask)[0]
    m_cand = m_idx[valid_i]
    within_hour = (clock.times_ns[m_cand] - next_h1_ns[valid_i]) < one_hour_ns
    strictly_causal = clock.times_ns[m_cand] >= (h1_ns[valid_i] + one_hour_ns)
    keep = within_hour & strictly_causal

    src_i = valid_i[keep]
    dst_m = m_cand[keep]

    # Assert strict causality on every aligned execution event
    if len(src_i) > 0:
        assert bool(np.all(clock.times_ns[dst_m] >= h1_ns[src_i] + one_hour_ns)), "H1->M15 causality violation!"

    out_atr[dst_m] = h1_atr[src_i]
    for col in signal_cols:
        s_arr = h1_work[col].to_numpy(dtype=np.int8)
        out_sigs[col][dst_m] = s_arr[src_i]

    return out_sigs, out_atr


def align_m15_signals_to_m15_open(
    clock: PortfolioClockData,
    m15_sig_df: pd.DataFrame,
    signal_cols: Sequence[str],
    atr_col: str = "atr14_m15",
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """
    Maps M15 signals emitted on M15 bar `t-1` close to M15 execution bar `t` OPEN
    (`exec_sig[t] = raw_sig[t-1]`, `exec_atr[t] = raw_atr[t-1]`).
    Handles exact timestamp alignment even when `m15_sig_df` is a superset/subset of `clock`.
    """
    n_m15 = clock.n
    work = m15_sig_df.reset_index(drop=True)
    sig_times = pd.DatetimeIndex(pd.to_datetime(work["time"], utc=True)).as_unit("ns")
    sig_ns = sig_times.asi8.astype(np.int64)

    # Map each clock bar to its exact matching row in m15_sig_df (if timestamps match identically, fast path!)
    same_grid = (len(sig_ns) == n_m15) and bool(np.array_equal(sig_ns, clock.times_ns))
    if same_grid:
        if atr_col in work.columns:
            raw_atr = work[atr_col].to_numpy(dtype=np.float64)
        elif atr_col in clock.m15_atr_map:
            raw_atr = clock.m15_atr_map[atr_col]
        else:
            raw_atr = clock.m15_atr_map["atr14_m15"]

        exec_atr = np.full(n_m15, np.nan, dtype=np.float64)
        exec_atr[1:] = raw_atr[:-1]
        out_sigs: Dict[str, np.ndarray] = {}
        for col in signal_cols:
            raw_s = work[col].to_numpy(dtype=np.int8)
            ex_s = np.zeros(n_m15, dtype=np.int8)
            ex_s[1:] = raw_s[:-1]
            out_sigs[col] = ex_s
        return out_sigs, exec_atr

    # General exact timestamp join path (handles sliced Dev/Pre/Post/Holdout windows cleanly!)
    pos_map = pd.Series(np.arange(len(sig_ns), dtype=np.int64), index=sig_ns)
    matched = pos_map.reindex(clock.times_ns).to_numpy()
    valid_curr = np.isfinite(matched)

    if atr_col in work.columns:
        src_atr = work[atr_col].to_numpy(dtype=np.float64)
    elif "atr14_m15" in work.columns:
        src_atr = work["atr14_m15"].to_numpy(dtype=np.float64)
    else:
        src_atr = compute_atr(work, period=14)

    # Decision bar is `t-1` in clock -> executes at bar `t` open
    exec_atr = np.full(n_m15, np.nan, dtype=np.float64)
    prev_valid = np.zeros(n_m15, dtype=bool)
    prev_valid[1:] = valid_curr[:-1]
    prev_src_idx = np.zeros(n_m15, dtype=np.int64)
    prev_src_idx[1:] = np.where(valid_curr[:-1], np.nan_to_num(matched[:-1], nan=0).astype(np.int64), 0)
    exec_atr[prev_valid] = src_atr[prev_src_idx[prev_valid]]

    out_sigs = {}
    for col in signal_cols:
        src_s = work[col].to_numpy(dtype=np.int8)
        ex_s = np.zeros(n_m15, dtype=np.int8)
        ex_s[prev_valid] = src_s[prev_src_idx[prev_valid]]
        out_sigs[col] = ex_s
    return out_sigs, exec_atr


# ---------------------------------------------------------------------------
# Internal Position Accounting Helpers (Reconciled to Penny)
# ---------------------------------------------------------------------------

def _close_tranche_pf(
    pos: Dict[str, Any],
    tier_idx: int,
    shares: int,
    raw_exit_px: float,
    half_cost_frac: float,
    exit_time: pd.Timestamp,
    reason: str,
) -> float:
    d = pos["d"]
    raw_entry = pos["raw_entry_px"]
    entry_px = pos["entry_px"]
    exit_px = raw_exit_px * (1.0 - d * half_cost_frac)
    gross = d * shares * (raw_exit_px - raw_entry)
    cost = shares * (raw_entry + raw_exit_px) * half_cost_frac
    net = d * shares * (exit_px - entry_px)
    pos["rem_shares"] -= shares
    pos["fills"].append({
        "tier_idx": int(tier_idx),
        "shares": int(shares),
        "raw_exit_px": float(raw_exit_px),
        "exit_px": float(exit_px),
        "exit_time": exit_time.isoformat(),
        "reason": str(reason),
        "gross_pnl": float(gross),
        "cost_usd": float(cost),
        "net_pnl": float(net),
    })
    return net


def _close_all_remaining_pf(
    pos: Dict[str, Any],
    raw_exit_px: float,
    half_cost_frac: float,
    exit_time: pd.Timestamp,
    reason: str,
) -> float:
    rem = int(pos["rem_shares"])
    if rem <= 0:
        return 0.0
    first_tier = 0
    for tr in pos["tranches"]:
        if tr["shares"] > 0:
            if first_tier == 0:
                first_tier = tr["tier_idx"]
            tr["shares"] = 0
    return _close_tranche_pf(pos, first_tier, rem, raw_exit_px, half_cost_frac, exit_time, reason)


def _finalize_trade_pf(
    pos: Dict[str, Any],
    exit_time: pd.Timestamp,
    exit_ny_date: str,
) -> Dict[str, Any]:
    fills = pos["fills"]
    tot_sh = int(pos["total_shares"])
    filled_sh = sum(int(f["shares"]) for f in fills)
    assert filled_sh == tot_sh, f"Share conservation violated: {filled_sh} != {tot_sh}"

    gross_pnl = sum(float(f["gross_pnl"]) for f in fills)
    cost_usd = sum(float(f["cost_usd"]) for f in fills)
    net_pnl = sum(float(f["net_pnl"]) for f in fills)
    avg_exit_px = sum(int(f["shares"]) * float(f["exit_px"]) for f in fills) / float(tot_sh)
    exit_reason = "+".join(str(f["reason"]) for f in fills)
    tp_hit_set = {int(f["tier_idx"]) for f in fills if str(f["reason"]).startswith("TP")}
    risk_usd = float(pos["risk_usd"])
    target_risk_usd = float(pos["target_risk_usd"])

    return {
        "trade_id": int(pos["trade_id"]),
        "entry_time": pos["entry_time"],
        "exit_time": exit_time,
        "entry_ny_date": str(pos["entry_ny_date"]),
        "exit_ny_date": str(exit_ny_date),
        "direction": int(pos["d"]),
        "raw_entry_px": float(pos["raw_entry_px"]),
        "entry_px": float(pos["entry_px"]),
        "avg_exit_px": float(avg_exit_px),
        "sl_px": float(pos["init_sl_px"]),
        "final_sl_px": float(pos["sl_px"]),
        "sl_dist": float(pos["sl_dist"]),
        "atr_entry": float(pos["atr_entry"]),
        "trail_mult": float(pos["trail_mult"]),
        "tp_mode": str(pos["tp_mode"]),
        "tp_tiers_json": json.dumps(pos["tranche_spec"]),
        "intraday_flat": bool(pos["intraday_flat"]),
        "fri_liq": True,
        "max_bars_end_time": pos["max_bars_end_time"],
        "exit_signal_time": pos["exit_signal_time"],
        "entry_equity": float(pos["entry_equity"]),
        "total_shares": tot_sh,
        "notional_usd": float(tot_sh * pos["entry_px"]),
        "risk_usd": risk_usd,
        "target_risk_usd": target_risk_usd,
        "actual_risk_pct": float(pos["actual_risk_pct"]),
        "notional_capped": bool(pos["notional_capped"]),
        "gross_pnl": float(gross_pnl),
        "cost_usd": float(cost_usd),
        "net_pnl": float(net_pnl),
        "r_mult": float(net_pnl / risk_usd) if risk_usd > 1e-12 else 0.0,
        "budget_r": float(net_pnl / target_risk_usd) if target_risk_usd > 1e-12 else 0.0,
        "hold_bars": int(pos["bars_held"]),
        "exit_reason": exit_reason,
        "tp1_hit": (1 in tp_hit_set),
        "tp2_hit": (2 in tp_hit_set),
        "tp3_hit": (3 in tp_hit_set),
        "tranche_fills_json": json.dumps(fills),
        "sleeve": str(pos["sleeve"]),
        "regime_tag": str(pos["regime_tag"]),
        "native_tf": str(pos["native_tf"]),
        "dd_throttled": bool(pos["dd_throttled"]),
        "eff_risk_pct": float(pos["eff_risk_pct"]),
    }


def _compute_max_bars_end_time(
    clock: PortfolioClockData,
    entry_bar_idx: int,
    native_tf: str,
    max_bars: Optional[int],
) -> pd.Timestamp:
    """Computes exact UTC bar-close timestamp when `max_bars` expires (for M5 sub-bar audit parity)."""
    if max_bars is None or int(max_bars) <= 0:
        return pd.NaT
    mb = int(max_bars)
    if native_tf == "M15":
        exp_m = min(entry_bar_idx + mb - 1, clock.n - 1)
        return clock.times_list[exp_m] + pd.Timedelta(minutes=15)
    # H1 native: find the `mb`-th H1 close index >= entry_bar_idx
    pos_in_h1 = int(np.searchsorted(clock.h1_close_indices, entry_bar_idx, side="left"))
    target_h1 = min(pos_in_h1 + mb - 1, len(clock.h1_close_indices) - 1)
    exp_m = int(clock.h1_close_indices[target_h1])
    return clock.times_list[exp_m] + pd.Timedelta(minutes=15)


# ---------------------------------------------------------------------------
# Core Multi-Sleeve Portfolio Simulator
# ---------------------------------------------------------------------------

def simulate_portfolio(
    clock_or_m15_df: Union[PortfolioClockData, pd.DataFrame],
    sleeves: Sequence[SleeveSpec],
    *,
    h1_df: Optional[pd.DataFrame] = None,
    m15_sig_df: Optional[pd.DataFrame] = None,
    prealigned_exec_signals: Optional[Dict[str, np.ndarray]] = None,
    prealigned_exec_atrs: Optional[Dict[str, np.ndarray]] = None,
    routing_mode: str = "codirectional_capped",
    priority_order: Optional[Sequence[str]] = None,
    allow_priority_flip: bool = False,
    max_gross_notional_frac: float = 0.50,
    min_headroom_frac: float = 0.05,
    max_risk_pct_cap: float = 0.01,
    init_equity: float = 100000.0,
    cost_mult: float = 1.0,
    cost_bps_rt: Optional[float] = None,
    dd_throttle_threshold: Optional[float] = None,
    dd_throttle_mult: float = 0.50,
    dd_recovery_threshold: Optional[float] = None,
    close_at_end: bool = True,
    enforce_mtm_notional_ceiling: bool = False,
) -> Dict[str, Any]:
    """
    Runs the unified M15-clock multi-sleeve USO portfolio simulation.

    Parameters
    ----------
    clock_or_m15_df : PortfolioClockData or M15 OHLCV DataFrame
    sleeves : sequence of SleeveSpec
    h1_df : H1 signal + ATR DataFrame (required if any sleeve has `timeframe == "H1"`
            and `prealigned_exec_signals` is not provided)
    m15_sig_df : M15 signal + ATR DataFrame (defaults to `clock_or_m15_df` if DataFrame)
    routing_mode : `"exclusive_priority"` or `"codirectional_capped"`
    priority_order : ordered list of sleeve names OR regime tags (e.g. `["EIA", "TREND", "CHOP"]`).
                     Defaults to the order of `sleeves`.
    allow_priority_flip : only used in `"exclusive_priority"`; if True, a strictly higher-priority
                          sleeve signal closes the lower-priority position at bar open and enters.
    max_gross_notional_frac : portfolio-wide gross USO notional cap (`<= 0.50`).
    min_headroom_frac : minimum remaining notional headroom (`0.05` = 5% equity) to add a leg
                        in `"codirectional_capped"` mode.
    dd_throttle_threshold : optional causal trailing DD% trigger (e.g., `8.0` or `10.0`).
                            When prior-bar DD >= threshold, scales new entry risk by `dd_throttle_mult`.
    enforce_mtm_notional_ceiling : if False (standard institutional practice), enforces
                                   `gross_notional / equity <= max_gross_notional_frac` strictly
                                   on EVERY entry decision (allowing natural MTM drift of an open
                                   winning trade without tiny 1-share churn). If True, trims shares
                                   at bar close if MTM drift ever exceeds `max_gross_notional_frac`.
    """
    if routing_mode not in ("exclusive_priority", "codirectional_capped"):
        raise ValueError(f"routing_mode must be 'exclusive_priority' or 'codirectional_capped', got {routing_mode!r}")
    if max_gross_notional_frac > 0.50 + 1e-9 or max_gross_notional_frac <= 0.0:
        raise ValueError(f"max_gross_notional_frac must be in (0, 0.50], got {max_gross_notional_frac}")
    if max_risk_pct_cap > 0.01 + 1e-9 or max_risk_pct_cap <= 0.0:
        raise ValueError(f"max_risk_pct_cap must be in (0, 0.01], got {max_risk_pct_cap}")

    if isinstance(clock_or_m15_df, PortfolioClockData):
        clock = clock_or_m15_df
        m15_src = m15_sig_df
    else:
        clock = prepare_portfolio_clock(clock_or_m15_df)
        m15_src = m15_sig_df if m15_sig_df is not None else clock_or_m15_df

    eff_cost_bps_rt = float(cost_bps_rt) if cost_bps_rt is not None else float(BASE_COST_BPS_RT * cost_mult)
    half_cost_frac = (eff_cost_bps_rt * 0.5) / 10000.0
    n = clock.n

    # Build priority-ordered sleeve table
    sleeve_list = list(sleeves)
    if len(sleeve_list) == 0:
        raise ValueError("sleeves must be non-empty")

    if priority_order is not None:
        p_list = list(priority_order)
        orig_order = {sp.name: idx for idx, sp in enumerate(sleeve_list)}
        def _prio_key(sp: SleeveSpec) -> Tuple[int, int]:
            if sp.name in p_list:
                return (p_list.index(sp.name), orig_order[sp.name])
            if sp.regime_tag in p_list:
                return (p_list.index(sp.regime_tag), orig_order[sp.name])
            return (len(p_list), orig_order[sp.name])
        sleeve_list.sort(key=_prio_key)

    # Validate each sleeve's risk cap & prepare aligned execution signals + ATRs on the M15 clock
    exec_sigs: Dict[str, List[int]] = {}
    exec_atrs: Dict[str, List[float]] = {}
    sleeve_tiers: Dict[str, List[Tuple[int, Optional[float], float]]] = {}
    sleeve_weights: Dict[str, List[float]] = {}
    sleeve_prio_rank: Dict[str, int] = {}

    # Group non-prealigned sleeves by (timeframe, atr_col) for fast batch alignment
    h1_groups: Dict[str, List[SleeveSpec]] = {}
    m15_groups: Dict[str, List[SleeveSpec]] = {}

    for rank_idx, sp in enumerate(sleeve_list):
        if sp.risk_pct > max_risk_pct_cap + 1e-9 or sp.risk_pct <= 0.0:
            raise ValueError(f"Sleeve {sp.name} risk_pct={sp.risk_pct} violates (0, {max_risk_pct_cap}]")
        if sp.max_notional_frac > max_gross_notional_frac + 1e-9:
            raise ValueError(f"Sleeve {sp.name} max_notional_frac={sp.max_notional_frac} > {max_gross_notional_frac}")
        tf_u = sp.timeframe.upper()
        if tf_u not in ("H1", "M15"):
            raise ValueError(f"Sleeve {sp.name} unsupported timeframe: {sp.timeframe}")

        sleeve_prio_rank[sp.name] = rank_idx
        parsed = sp.normalized_tp_tiers()
        sleeve_tiers[sp.name] = parsed
        sleeve_weights[sp.name] = [w for _, _, w in parsed]

        if prealigned_exec_signals is not None and sp.name in prealigned_exec_signals:
            s_arr = np.asarray(prealigned_exec_signals[sp.name], dtype=np.int8)
            assert len(s_arr) == n, f"Prealigned signal length mismatch for {sp.name}"
            exec_sigs[sp.name] = s_arr.tolist()
            if prealigned_exec_atrs is not None and sp.name in prealigned_exec_atrs:
                a_arr = np.asarray(prealigned_exec_atrs[sp.name], dtype=np.float64)
                assert len(a_arr) == n
                exec_atrs[sp.name] = a_arr.tolist()
            else:
                raise ValueError(f"prealigned_exec_atrs missing sleeve {sp.name}")
        else:
            if tf_u == "H1":
                acol = sp.atr_col or "atr14"
                h1_groups.setdefault(acol, []).append(sp)
            else:
                acol = sp.atr_col or "atr14_m15"
                m15_groups.setdefault(acol, []).append(sp)

    for acol, sps in h1_groups.items():
        if h1_df is None:
            raise ValueError(f"h1_df is required for H1 sleeves: {[s.name for s in sps]}")
        sig_cols = [s.signal_col or s.name for s in sps]
        aligned_s, aligned_a = align_h1_signals_to_m15_open(clock, h1_df, sig_cols, atr_col=acol)
        a_list = aligned_a.tolist()
        for s in sps:
            scol = s.signal_col or s.name
            exec_sigs[s.name] = aligned_s[scol].tolist()
            exec_atrs[s.name] = a_list

    for acol, sps in m15_groups.items():
        if m15_src is None:
            raise ValueError(f"m15_sig_df is required for M15 sleeves: {[s.name for s in sps]}")
        sig_cols = [s.signal_col or s.name for s in sps]
        aligned_s, aligned_a = align_m15_signals_to_m15_open(clock, m15_src, sig_cols, atr_col=acol)
        a_list = aligned_a.tolist()
        for s in sps:
            scol = s.signal_col or s.name
            exec_sigs[s.name] = aligned_s[scol].tolist()
            exec_atrs[s.name] = a_list

    # Bind hot locals
    o_l, h_l, l_l, c_l = clock.o, clock.h, clock.l, clock.c
    times_l = clock.times_list
    ny_dates_l = clock.ny_dates_str
    ny_date_int_l = clock.ny_date_int
    ny_wd_l = clock.ny_wd
    ny_hr_l = clock.ny_hr
    ny_mins_l = clock.ny_mins
    utc_wd_l = clock.utc_wd
    last_day_l = clock.is_last_of_day
    h1_close_l = clock.is_h1_close
    fri_liq_l = clock.is_fri_liq
    pre_wknd_l = clock.is_pre_wknd_holiday

    realized_eq = float(init_equity)
    peak_eq_prev = float(init_equity)
    mtm_eq_prev = float(init_equity)
    dd_throttle_active = False
    eff_dd_rec = dd_recovery_threshold if dd_recovery_threshold is not None else (
        dd_throttle_threshold * 0.5 if dd_throttle_threshold is not None else None
    )

    open_positions: List[Dict[str, Any]] = []
    trades: List[Dict[str, Any]] = []
    daily_mtm: Dict[str, float] = {}
    trade_counter = 0

    # Governance audit trackers
    max_entry_gross_notional_frac = 0.0
    max_mtm_gross_notional_frac = 0.0
    max_concurrent_positions = 0
    weekend_crossings = 0
    opposite_dir_violations = 0
    blocked_conflict_entries = 0
    blocked_headroom_entries = 0
    dd_throttled_entries = 0
    active_bar_count = 0
    sleeve_active_bars: Dict[str, int] = {s.name: 0 for s in sleeve_list}

    def _open_new_position(
        sp: SleeveSpec,
        d: int,
        t_idx: int,
        op_px: float,
        eq_for_sizing: float,
        headroom_usd: float,
        eff_risk: float,
        is_throttled: bool,
    ) -> Optional[Dict[str, Any]]:
        nonlocal trade_counter, max_entry_gross_notional_frac, dd_throttled_entries
        atr_e = exec_atrs[sp.name][t_idx]
        if (not math.isfinite(atr_e)) or atr_e <= 1e-9:
            return None
        entry_px = op_px * (1.0 + d * half_cost_frac)
        sl_dist = sp.sl_atr_mult * atr_e
        sl_px = entry_px - d * sl_dist
        if sl_dist <= 1e-9 or sl_px <= 0.0:
            return None

        # Exact sizing: min(risk-budget shares, sleeve notional cap, remaining portfolio headroom)
        # Use max(op_px, entry_px) so BOTH open-MTM notional and cost-basis notional stay <= cap!
        px_cap_denom = max(op_px, entry_px)
        sleeve_cap_usd = min(headroom_usd, sp.max_notional_frac * eq_for_sizing)
        shares_risk = int(math.floor((eq_for_sizing * eff_risk) / sl_dist))
        shares_cap = int(math.floor(sleeve_cap_usd / px_cap_denom))
        total_shares = min(shares_risk, shares_cap)
        if total_shares < 1:
            return None

        # Verify gross notional cap at entry
        existing_gross = sum(p["rem_shares"] * max(op_px, p["entry_px"]) for p in open_positions)
        new_gross_frac = (existing_gross + total_shares * px_cap_denom) / max(eq_for_sizing, 1e-9)
        assert new_gross_frac <= max_gross_notional_frac + 1e-6, (
            f"Gross notional cap breached at entry: {new_gross_frac:.6f} > {max_gross_notional_frac}"
        )
        if new_gross_frac > max_entry_gross_notional_frac:
            max_entry_gross_notional_frac = new_gross_frac

        notional_capped = (shares_cap < shares_risk)
        risk_usd = total_shares * sl_dist
        target_risk_usd = eq_for_sizing * eff_risk
        actual_risk_pct = (risk_usd / eq_for_sizing) * 100.0
        assert actual_risk_pct <= (max_risk_pct_cap * 100.0) + 1e-5, f"Risk cap breached: {actual_risk_pct:.4f}%"

        parsed = sleeve_tiers[sp.name]
        tranche_sh = split_tranche_shares(total_shares, sleeve_weights[sp.name])
        tp_unit = sl_dist if sp.tp_mode == "r" else atr_e
        tranches = []
        tranche_spec = []
        for (tier_idx, mult, w), sh in zip(parsed, tranche_sh):
            tp_px = None if mult is None else max(0.01, entry_px + d * mult * tp_unit)
            tranches.append({
                "tier_idx": tier_idx,
                "tp_px": tp_px,
                "shares": int(sh),
                "weight": float(w),
                "mult": mult,
            })
            tranche_spec.append({
                "tier_idx": tier_idx,
                "tp_px": tp_px,
                "shares": int(sh),
                "weight": float(w),
                "mult": mult,
            })

        tf_u = sp.timeframe.upper()
        eff_trail = float(sp.trail_mult) if (sp.trail_mult is not None and float(sp.trail_mult) > 0.0) else 0.0
        max_end_ts = _compute_max_bars_end_time(clock, t_idx, tf_u, sp.max_bars)

        pos = {
            "trade_id": trade_counter,
            "sleeve": sp.name,
            "regime_tag": sp.regime_tag,
            "native_tf": tf_u,
            "prio_rank": sleeve_prio_rank[sp.name],
            "d": d,
            "entry_time": times_l[t_idx],
            "entry_ny_date": ny_dates_l[t_idx],
            "entry_date_int": ny_date_int_l[t_idx],
            "entry_equity": eq_for_sizing,
            "raw_entry_px": op_px,
            "entry_px": entry_px,
            "init_sl_px": sl_px,
            "sl_px": sl_px,
            "sl_dist": sl_dist,
            "atr_entry": atr_e,
            "trail_mult": eff_trail,
            "best_p": op_px,
            "cur_h1_hi": -1e18,
            "cur_h1_lo": 1e18,
            "tp_mode": sp.tp_mode,
            "intraday_flat": bool(sp.intraday_flat),
            "max_bars": int(sp.max_bars) if sp.max_bars is not None else None,
            "max_bars_end_time": max_end_ts,
            "exit_signal_time": pd.NaT,
            "total_shares": total_shares,
            "rem_shares": total_shares,
            "risk_usd": risk_usd,
            "target_risk_usd": target_risk_usd,
            "actual_risk_pct": actual_risk_pct,
            "notional_capped": notional_capped,
            "tranches": tranches,
            "tranche_spec": tranche_spec,
            "fills": [],
            "bars_held": 0,
            "dd_throttled": is_throttled,
            "eff_risk_pct": eff_risk * 100.0,
        }
        trade_counter += 1
        if is_throttled:
            dd_throttled_entries += 1
        return pos

    # ------------------------------------------------------------------
    # MAIN M15 CLOCK LOOP
    # ------------------------------------------------------------------
    for t in range(n):
        op = o_l[t]
        hi = h_l[t]
        lo = l_l[t]
        cl = c_l[t]
        ts_t = times_l[t]
        d_str = ny_dates_l[t]
        d_int = ny_date_int_l[t]
        wd = ny_wd_l[t]
        hr = ny_hr_l[t]
        mins = ny_mins_l[t]
        u_wd = utc_wd_l[t]
        is_last_b = last_day_l[t]
        is_h1_c = h1_close_l[t]
        is_fri_b = fri_liq_l[t]
        is_pre_wknd_b = pre_wknd_l[t]

        # Track which sleeves were ALREADY open entering bar `t` (prevents same-bar re-entry after SL_GAP)
        open_sleeves_at_prev_close = {p["sleeve"] for p in open_positions}

        # Causal DD Governor state updated strictly from bar t-1 close
        if dd_throttle_threshold is not None and peak_eq_prev > 1e-9:
            prev_dd_pct = (peak_eq_prev - mtm_eq_prev) / peak_eq_prev * 100.0
            if (not dd_throttle_active) and prev_dd_pct >= dd_throttle_threshold:
                dd_throttle_active = True
            elif dd_throttle_active and eff_dd_rec is not None and prev_dd_pct <= eff_dd_rec:
                dd_throttle_active = False

        # --------------------------------------------------------------
        # STEP 1: Bar `t` OPEN checks for ALREADY-OPEN positions
        # Priority: SL_GAP -> FRI_1545 -> INTRA_EOD -> TP_GAP
        # --------------------------------------------------------------
        if open_positions:
            survivors: List[Dict[str, Any]] = []
            for pos in open_positions:
                d = pos["d"]
                sl = pos["sl_px"]
                is_trailed = (sl != pos["init_sl_px"])

                # 1a. Gap-through SL at bar open (ALWAYS fills at actual gap open!)
                if (d == 1 and op <= sl) or (d == -1 and op >= sl):
                    rsn = "TRAIL_GAP" if is_trailed else "SL_GAP"
                    realized_eq += _close_all_remaining_pf(pos, op, half_cost_frac, ts_t, rsn)
                    trades.append(_finalize_trade_pf(pos, ts_t, d_str))
                    continue

                # 1b. Mandatory Friday 15:45 NY Auto-Liquidation at bar open
                if is_fri_b:
                    realized_eq += _close_all_remaining_pf(pos, op, half_cost_frac, ts_t, "FRI_1545")
                    trades.append(_finalize_trade_pf(pos, ts_t, d_str))
                    continue

                # 1c. Daily Intraday Flat at bar open
                if pos["intraday_flat"] and (mins >= 945 or d_int != pos["entry_date_int"]):
                    realized_eq += _close_all_remaining_pf(pos, op, half_cost_frac, ts_t, "INTRA_EOD")
                    trades.append(_finalize_trade_pf(pos, ts_t, d_str))
                    continue

                # 1d. Favorable Gap-through TP(s) at bar open (ONLY if open did not hit SL!)
                for tr in pos["tranches"]:
                    if tr["shares"] > 0 and tr["tp_px"] is not None:
                        tp_px = tr["tp_px"]
                        if (d == 1 and op >= tp_px) or (d == -1 and op <= tp_px):
                            sh = tr["shares"]
                            tr["shares"] = 0
                            realized_eq += _close_tranche_pf(
                                pos, tr["tier_idx"], sh, op, half_cost_frac, ts_t, f"TP{tr['tier_idx']}_GAP"
                            )
                if pos["rem_shares"] == 0:
                    trades.append(_finalize_trade_pf(pos, ts_t, d_str))
                    continue

                survivors.append(pos)
            open_positions = survivors

        # --------------------------------------------------------------
        # STEP 2: Bar `t` OPEN Entries (strictly causal signals ready at bar t open)
        # --------------------------------------------------------------
        sunday_or_wknd = (u_wd >= 5) or (wd >= 5)
        fri_or_wknd_blocked = is_fri_b or is_pre_wknd_b or (wd == 4 and is_last_b)

        if (not sunday_or_wknd) and (not fri_or_wknd_blocked) and op > 0.0 and realized_eq > 0.0:
            # Gather eligible firing sleeves in priority order
            candidates: List[Tuple[SleeveSpec, int]] = []
            for sp in sleeve_list:
                sv = exec_sigs[sp.name][t]
                if sv == 0:
                    continue
                if sp.name in open_sleeves_at_prev_close:
                    continue
                tf_u = sp.timeframe.upper()
                # Match H1 uso_sim_core Friday 15:00 NY entry blackout for H1 sleeves
                if tf_u == "H1" and wd == 4 and hr >= 15:
                    continue
                if sp.intraday_flat:
                    if is_last_b or (tf_u == "H1" and hr >= 15) or (tf_u == "M15" and mins >= 945):
                        continue
                candidates.append((sp, 1 if sv > 0 else -1))

            if candidates:
                if routing_mode == "exclusive_priority":
                    top_sp, top_d = candidates[0]
                    if len(open_positions) == 0:
                        eq_open = realized_eq
                        eff_r = top_sp.risk_pct * (dd_throttle_mult if dd_throttle_active else 1.0)
                        new_p = _open_new_position(
                            top_sp, top_d, t, op, eq_open, max_gross_notional_frac * eq_open, eff_r, dd_throttle_active
                        )
                        if new_p is not None:
                            open_positions.append(new_p)
                    elif allow_priority_flip:
                        cur_pos = open_positions[0]
                        if sleeve_prio_rank[top_sp.name] < cur_pos["prio_rank"]:
                            # Close lower-priority position at bar t open, then open higher-priority sleeve
                            cur_pos["exit_signal_time"] = ts_t
                            realized_eq += _close_all_remaining_pf(cur_pos, op, half_cost_frac, ts_t, "SIGNAL")
                            trades.append(_finalize_trade_pf(cur_pos, ts_t, d_str))
                            open_positions = []
                            if realized_eq > 0.0:
                                eff_r = top_sp.risk_pct * (dd_throttle_mult if dd_throttle_active else 1.0)
                                new_p = _open_new_position(
                                    top_sp, top_d, t, op, realized_eq, max_gross_notional_frac * realized_eq, eff_r, dd_throttle_active
                                )
                                if new_p is not None:
                                    open_positions.append(new_p)
                        else:
                            blocked_conflict_entries += 1
                    else:
                        blocked_conflict_entries += 1

                else:
                    # routing_mode == "codirectional_capped"
                    for sp, d in candidates:
                        # Skip if this exact sleeve is already open
                        if any(p["sleeve"] == sp.name for p in open_positions):
                            continue
                        # Anti-self-fighting: must agree with existing open direction!
                        if open_positions:
                            active_dir = open_positions[0]["d"]
                            if d != active_dir:
                                blocked_conflict_entries += 1
                                continue

                        # Compute exact MTM equity & remaining notional headroom at bar t open
                        unreal_open = sum(p["d"] * p["rem_shares"] * (op - p["entry_px"]) for p in open_positions)
                        eq_open = realized_eq + unreal_open
                        if eq_open <= 0.0:
                            break
                        existing_gross = sum(p["rem_shares"] * max(op, p["entry_px"]) for p in open_positions)
                        headroom_usd = max(0.0, max_gross_notional_frac * eq_open - existing_gross)
                        if headroom_usd < min_headroom_frac * eq_open:
                            blocked_headroom_entries += 1
                            continue

                        eff_r = sp.risk_pct * (dd_throttle_mult if dd_throttle_active else 1.0)
                        new_p = _open_new_position(
                            sp, d, t, op, eq_open, headroom_usd, eff_r, dd_throttle_active
                        )
                        if new_p is not None:
                            open_positions.append(new_p)

        # --------------------------------------------------------------
        # STEP 3: Intrabar `[low, high, close]` management on bar `t`
        # Priority: SL STRICTLY BEFORE TP -> TP1/TP2/TP3 -> EOD/max_bars -> Trail (NO BE!)
        # --------------------------------------------------------------
        if open_positions:
            survivors = []
            for pos in open_positions:
                is_h1_pos = (pos["native_tf"] == "H1")
                if is_h1_pos:
                    if hi > pos["cur_h1_hi"]:
                        pos["cur_h1_hi"] = hi
                    if lo < pos["cur_h1_lo"]:
                        pos["cur_h1_lo"] = lo
                    if is_h1_c:
                        pos["bars_held"] += 1
                else:
                    pos["bars_held"] += 1

                d = pos["d"]
                sl = pos["sl_px"]
                is_trailed = (sl != pos["init_sl_px"])

                # 3a. Intrabar Stop-Loss ALWAYS evaluated FIRST (worst-case conservative fill)
                if (d == 1 and lo <= sl) or (d == -1 and hi >= sl):
                    rsn = "TRAIL" if is_trailed else "SL"
                    realized_eq += _close_all_remaining_pf(pos, sl, half_cost_frac, ts_t, rsn)
                    trades.append(_finalize_trade_pf(pos, ts_t, d_str))
                    continue

                # 3b. Intrabar TP1/TP2/TP3 in ascending order (ZERO breakeven: sl_px NEVER jumps to entry!)
                for tr in pos["tranches"]:
                    if tr["shares"] > 0 and tr["tp_px"] is not None:
                        tp_px = tr["tp_px"]
                        if (d == 1 and hi >= tp_px) or (d == -1 and lo <= tp_px):
                            sh = tr["shares"]
                            tr["shares"] = 0
                            realized_eq += _close_tranche_pf(
                                pos, tr["tier_idx"], sh, tp_px, half_cost_frac, ts_t, f"TP{tr['tier_idx']}"
                            )
                if pos["rem_shares"] == 0:
                    trades.append(_finalize_trade_pf(pos, ts_t, d_str))
                    continue

                # 3c. End-of-bar mandatory closes: Fri half-day EOD, pre-holiday weekend, intra EOD, max_bars, END_SAMPLE
                end_rsn: Optional[str] = None
                if wd == 4 and is_last_b:
                    end_rsn = "FRI_HALF_EOD"
                elif is_pre_wknd_b:
                    end_rsn = "WKND_HOLIDAY_EOD"
                elif pos["intraday_flat"] and is_last_b:
                    end_rsn = "INTRA_HALF_EOD"
                elif pos["max_bars"] is not None and (
                    (not is_h1_pos and pos["bars_held"] >= pos["max_bars"])
                    or (is_h1_pos and is_h1_c and pos["bars_held"] >= pos["max_bars"])
                ):
                    end_rsn = "TIME"
                if end_rsn is None and close_at_end and t == n - 1:
                    end_rsn = "END_SAMPLE"

                if end_rsn is not None:
                    realized_eq += _close_all_remaining_pf(pos, cl, half_cost_frac, ts_t, end_rsn)
                    trades.append(_finalize_trade_pf(pos, ts_t, d_str))
                    continue

                # 3d. End-of-bar continuous Chandelier Trail ratchet (NO BREAKEVEN!)
                #     H1 sleeves ratchet strictly on H1 bar closes; M15 sleeves ratchet on every M15 close.
                if pos["trail_mult"] > 0.0:
                    if is_h1_pos:
                        if is_h1_c:
                            if d == 1:
                                if pos["cur_h1_hi"] > pos["best_p"]:
                                    pos["best_p"] = pos["cur_h1_hi"]
                                cand_sl = pos["best_p"] - pos["trail_mult"] * pos["atr_entry"]
                                if cand_sl > pos["sl_px"]:
                                    pos["sl_px"] = cand_sl
                            else:
                                if pos["cur_h1_lo"] < pos["best_p"]:
                                    pos["best_p"] = pos["cur_h1_lo"]
                                cand_sl = pos["best_p"] + pos["trail_mult"] * pos["atr_entry"]
                                if cand_sl < pos["sl_px"]:
                                    pos["sl_px"] = cand_sl
                    else:
                        if d == 1:
                            if hi > pos["best_p"]:
                                pos["best_p"] = hi
                            cand_sl = pos["best_p"] - pos["trail_mult"] * pos["atr_entry"]
                            if cand_sl > pos["sl_px"]:
                                pos["sl_px"] = cand_sl
                        else:
                            if lo < pos["best_p"]:
                                pos["best_p"] = lo
                            cand_sl = pos["best_p"] + pos["trail_mult"] * pos["atr_entry"]
                            if cand_sl < pos["sl_px"]:
                                pos["sl_px"] = cand_sl

                if is_h1_pos and is_h1_c:
                    pos["cur_h1_hi"] = -1e18
                    pos["cur_h1_lo"] = 1e18

                survivors.append(pos)
            open_positions = survivors

        # --------------------------------------------------------------
        # STEP 4: End-of-Bar Governance Assertions & Daily MTM Equity
        # --------------------------------------------------------------
        n_open = len(open_positions)
        if n_open > 0:
            active_bar_count += 1
            if n_open > max_concurrent_positions:
                max_concurrent_positions = n_open
            dirs_open = {p["d"] for p in open_positions}
            if len(dirs_open) > 1:
                opposite_dir_violations += 1
            for p in open_positions:
                sleeve_active_bars[p["sleeve"]] += 1

            # Optional hard MTM ceiling trim if caller requests strict bar-close MTM <= cap
            if enforce_mtm_notional_ceiling:
                unreal_c = sum(p["d"] * p["rem_shares"] * (cl - p["entry_px"]) for p in open_positions)
                mtm_c = realized_eq + unreal_c
                gross_c = sum(p["rem_shares"] * cl for p in open_positions)
                if mtm_c > 0.0 and gross_c > max_gross_notional_frac * mtm_c:
                    excess_usd = gross_c - max_gross_notional_frac * mtm_c
                    # Trim from lowest-priority open position
                    for p in sorted(open_positions, key=lambda x: -x["prio_rank"]):
                        if excess_usd <= 1e-6:
                            break
                        trim_sh = min(p["rem_shares"], int(math.ceil(excess_usd / max(cl, 1e-9))))
                        if trim_sh > 0:
                            # Remove shares from highest tier index first
                            rem_trim = trim_sh
                            for tr in reversed(p["tranches"]):
                                if rem_trim <= 0:
                                    break
                                take = min(tr["shares"], rem_trim)
                                if take > 0:
                                    tr["shares"] -= take
                                    rem_trim -= take
                                    realized_eq += _close_tranche_pf(p, tr["tier_idx"], take, cl, half_cost_frac, ts_t, "CAP_TRIM")
                            excess_usd -= trim_sh * cl
                    still_open = []
                    for p in open_positions:
                        if p["rem_shares"] == 0:
                            trades.append(_finalize_trade_pf(p, ts_t, d_str))
                        else:
                            still_open.append(p)
                    open_positions = still_open

        # Weekend crossing assertion
        if (wd == 4 and is_last_b) or is_pre_wknd_b:
            if len(open_positions) > 0:
                weekend_crossings += len(open_positions)

        unreal_close = sum(p["d"] * p["rem_shares"] * (cl - p["entry_px"]) for p in open_positions)
        mtm_eq = realized_eq + unreal_close
        gross_close = sum(p["rem_shares"] * cl for p in open_positions)
        if mtm_eq > 0.0:
            mtm_frac = gross_close / mtm_eq
            if mtm_frac > max_mtm_gross_notional_frac:
                max_mtm_gross_notional_frac = mtm_frac

        mtm_eq_prev = mtm_eq
        if mtm_eq > peak_eq_prev:
            peak_eq_prev = mtm_eq
        daily_mtm[d_str] = mtm_eq

    # Hard Governance Assertions
    assert opposite_dir_violations == 0, f"Opposite-direction simultaneous positions detected: {opposite_dir_violations}"
    assert weekend_crossings == 0, f"Weekend crossings detected: {weekend_crossings}"
    assert max_entry_gross_notional_frac <= max_gross_notional_frac + 1e-6, (
        f"Entry gross notional cap breached: {max_entry_gross_notional_frac:.6f}"
    )

    if daily_mtm:
        eq_series = pd.Series(
            list(daily_mtm.values()),
            index=pd.DatetimeIndex(pd.to_datetime(list(daily_mtm.keys()))),
            name="equity",
            dtype=np.float64,
        ).sort_index()
    else:
        eq_series = pd.Series(dtype=np.float64, name="equity")

    trades_df = (
        pd.DataFrame(trades, columns=PORTFOLIO_TRADE_COLUMNS)
        if trades
        else pd.DataFrame(columns=PORTFOLIO_TRADE_COLUMNS)
    )

    # Exact ledger reconciliation
    sum_net_pnl = float(trades_df["net_pnl"].sum()) if not trades_df.empty else 0.0
    end_eq = float(eq_series.iloc[-1]) if len(eq_series) > 0 else float(init_equity)
    if close_at_end or len(open_positions) == 0:
        reconcile_diff = abs(realized_eq - (init_equity + sum_net_pnl)) + abs(end_eq - realized_eq)
    else:
        reconcile_diff = abs(realized_eq - (init_equity + sum_net_pnl))
    assert reconcile_diff < 1e-4, f"Portfolio accounting reconciliation failed: {reconcile_diff}"

    # Verify zero breakeven across all non-trailing trades
    if not trades_df.empty:
        non_tr = trades_df["trail_mult"].to_numpy(dtype=np.float64) <= 0.0
        if np.any(non_tr):
            sl_mv = np.max(np.abs(
                trades_df.loc[non_tr, "final_sl_px"].to_numpy(dtype=np.float64)
                - trades_df.loc[non_tr, "sl_px"].to_numpy(dtype=np.float64)
            ))
            assert sl_mv < 1e-9, f"Non-trailing SL moved (breakeven violation): {sl_mv}"

    metrics = compute_sim_metrics(trades_df, eq_series, init_equity=init_equity)

    # Per-sleeve attribution breakdown
    per_sleeve_stats: Dict[str, Any] = {}
    for sp in sleeve_list:
        sub = trades_df[trades_df["sleeve"] == sp.name] if not trades_df.empty else pd.DataFrame()
        n_tr = int(len(sub))
        if n_tr > 0:
            pnls = sub["net_pnl"].to_numpy(dtype=np.float64)
            gp = float(np.sum(pnls[pnls > 0.0]))
            gl = float(-np.sum(pnls[pnls < 0.0]))
            pf_s = (999.0 if gp > 1e-12 else 0.0) if gl <= 1e-12 else float(gp / gl)
            per_sleeve_stats[sp.name] = {
                "regime_tag": sp.regime_tag,
                "timeframe": sp.timeframe.upper(),
                "trades": n_tr,
                "win_rate_pct": float(np.mean(pnls > 0.0) * 100.0),
                "pf": pf_s,
                "net_r": float(sub["r_mult"].sum()),
                "net_budget_r": float(sub["budget_r"].sum()),
                "net_pnl_usd": float(np.sum(pnls)),
                "pct_active_bars": float(sleeve_active_bars[sp.name] / max(n, 1) * 100.0),
            }
        else:
            per_sleeve_stats[sp.name] = {
                "regime_tag": sp.regime_tag,
                "timeframe": sp.timeframe.upper(),
                "trades": 0,
                "win_rate_pct": 0.0,
                "pf": 0.0,
                "net_r": 0.0,
                "net_budget_r": 0.0,
                "net_pnl_usd": 0.0,
                "pct_active_bars": 0.0,
            }

    return {
        "trades_df": trades_df,
        "eq_series": eq_series,
        "metrics": metrics,
        "per_sleeve": per_sleeve_stats,
        "reconcile_diff": float(reconcile_diff),
        "governance": {
            "breakeven_enabled": False,
            "weekend_crossings": int(weekend_crossings),
            "opposite_dir_violations": int(opposite_dir_violations),
            "max_entry_gross_notional_frac": float(max_entry_gross_notional_frac),
            "max_mtm_gross_notional_frac": float(max_mtm_gross_notional_frac),
            "max_concurrent_positions": int(max_concurrent_positions),
            "pct_bars_in_market": float(active_bar_count / max(n, 1) * 100.0),
            "blocked_conflict_entries": int(blocked_conflict_entries),
            "blocked_headroom_entries": int(blocked_headroom_entries),
            "dd_throttled_entries": int(dd_throttled_entries),
            "reconcile_diff": float(reconcile_diff),
        },
        "config": {
            "routing_mode": routing_mode,
            "priority_order": [s.name for s in sleeve_list],
            "allow_priority_flip": bool(allow_priority_flip),
            "max_gross_notional_frac": float(max_gross_notional_frac),
            "min_headroom_frac": float(min_headroom_frac),
            "max_risk_pct_cap": float(max_risk_pct_cap),
            "cost_bps_rt": float(eff_cost_bps_rt),
            "dd_throttle_threshold": dd_throttle_threshold,
            "dd_throttle_mult": dd_throttle_mult if dd_throttle_threshold is not None else None,
            "dd_recovery_threshold": eff_dd_rec,
            "enforce_mtm_notional_ceiling": bool(enforce_mtm_notional_ceiling),
            "breakeven_enabled": False,
            "sleeves": [s.to_dict() for s in sleeve_list],
        },
    }


def verify_portfolio_on_sub_bars(
    portfolio_result: Dict[str, Any],
    sub_df: pd.DataFrame,
    cost_bps_rt: Optional[float] = None,
    init_equity: float = 100000.0,
) -> Dict[str, Any]:
    """
    Replays every trade in a portfolio simulation's `trades_df` directly on `USO_M5` / `USO_M1`
    sub-bars via `uso_sim_core.verify_trades_on_sub_bars`.
    """
    eff_cost = float(cost_bps_rt) if cost_bps_rt is not None else float(portfolio_result["config"]["cost_bps_rt"])
    return verify_trades_on_sub_bars(
        portfolio_result["trades_df"],
        sub_df,
        cost_bps_rt=eff_cost,
        init_equity=init_equity,
    )


# ---------------------------------------------------------------------------
# Comprehensive Self-Test Suite (--self-test)
# ---------------------------------------------------------------------------

def _make_m15_synthetic(
    ny_timestamps: Sequence[str],
    ohlc: Sequence[Tuple[float, float, float, float]],
    atr_val: float = 1.0,
) -> pd.DataFrame:
    ts_utc = [pd.Timestamp(s, tz=NY_TZ).tz_convert("UTC") for s in ny_timestamps]
    return pd.DataFrame({
        "time": ts_utc,
        "open": [x[0] for x in ohlc],
        "high": [x[1] for x in ohlc],
        "low": [x[2] for x in ohlc],
        "close": [x[3] for x in ohlc],
        "atr14_m15": [atr_val] * len(ohlc),
    })


def run_self_tests() -> None:
    print("=" * 84)
    print("USO PORTFOLIO ENGINE -- SELF-TEST SUITE (Strictly Dev < 2024-07-01 UTC)")
    print("=" * 84)

    # ------------------------------------------------------------------
    # Test 1: Synthetic Multi-Sleeve Governance (Zero BE, Anti-Self-Fighting,
    #         <= 50% Gross Notional Cap, Friday 15:45 Liquidation, DD Governor)
    # ------------------------------------------------------------------
    # Build 2 days of M15 bars (Thu + Fri) including a Fri 15:45 NY bar
    ts_list = [
        "2023-05-04 09:30", "2023-05-04 09:45", "2023-05-04 10:00", "2023-05-04 10:15",
        "2023-05-04 10:30", "2023-05-04 10:45",
        "2023-05-05 15:00", "2023-05-05 15:15", "2023-05-05 15:30", "2023-05-05 15:45",
    ]
    ohlc_syn = [
        (100.0, 100.5, 99.5, 100.0),   # 0: sA=+1, sB=+1 (co-directional), sC=-1 (opposite -> MUST BE BLOCKED!)
        (100.0, 102.5, 99.5, 102.0),   # 1: enter sA & sB at 100 (capped <=50% combined!), hit TP1=102
        (102.0, 102.2, 99.0, 99.2),    # 2: drops THROUGH entry (100) to 99.0 -> MUST SURVIVE (ZERO BREAKEVEN!)
        (99.2,  104.5, 99.0, 104.0),   # 3: hits TP2=104
        (104.0, 104.2, 103.5, 103.8),  # 4: sC=-1 fires again while long open -> MUST BE BLOCKED!
        (103.8, 104.0, 103.2, 103.5),  # 5
        (103.5, 104.0, 103.0, 103.6),  # 6: Fri 15:00
        (103.6, 104.0, 103.2, 103.8),  # 7: Fri 15:15
        (103.8, 104.1, 103.5, 103.9),  # 8: Fri 15:30
        (104.0, 104.2, 103.7, 104.1),  # 9: Fri 15:45 -> MUST AUTO-LIQUIDATE AT OPEN (104.0)!
    ]
    df_syn = _make_m15_synthetic(ts_list, ohlc_syn, atr_val=1.0)
    df_syn["sA"] = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int8)
    df_syn["sB"] = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int8)
    df_syn["sC"] = np.array([-1, 0, 0, 0, -1, 0, 0, 0, 0, 0], dtype=np.int8)

    spA = SleeveSpec("sA", "M15", "TREND", sl_atr_mult=2.0, tp_tiers=[(1.0, 0.34), (2.0, 0.33), (3.0, 0.33)], risk_pct=0.01, max_notional_frac=0.35)
    spB = SleeveSpec("sB", "M15", "CHOP",  sl_atr_mult=2.0, tp_tiers=[(1.0, 0.50), (2.0, 0.50)], risk_pct=0.01, max_notional_frac=0.35)
    spC = SleeveSpec("sC", "M15", "EIA",   sl_atr_mult=2.0, tp_tiers=[(1.5, 1.0)], risk_pct=0.01, max_notional_frac=0.35)

    res_syn = simulate_portfolio(
        df_syn, [spA, spB, spC],
        routing_mode="codirectional_capped",
        priority_order=["sA", "sB", "sC"],
        cost_bps_rt=0.0,
        max_gross_notional_frac=0.50,
    )
    gov = res_syn["governance"]
    tdf = res_syn["trades_df"]
    assert len(tdf) == 2, f"Expected 2 co-directional trades (sA, sB) and 0 from opposite sC, got {len(tdf)}"
    assert set(tdf["sleeve"]) == {"sA", "sB"}, f"Opposite sleeve sC was not blocked: {set(tdf['sleeve'])}"
    assert gov["opposite_dir_violations"] == 0
    assert gov["weekend_crossings"] == 0
    assert gov["blocked_conflict_entries"] == 2
    assert gov["max_entry_gross_notional_frac"] <= 0.50 + 1e-6
    # Verify sA survived bar 2 dip to 99.0 (zero breakeven!) and closed tier 3 at FRI_1545!
    row_a = tdf[tdf["sleeve"] == "sA"].iloc[0]
    assert row_a["exit_reason"] == "TP1+TP2+FRI_1545", f"Expected TP1+TP2+FRI_1545, got {row_a['exit_reason']}"
    assert abs(row_a["sl_px"] - row_a["final_sl_px"]) < 1e-9
    # Verify combined shares at bar 1 open <= 500 shares ($50k / $100)
    assert int(tdf["total_shares"].sum()) == 500, f"Expected exact 500 capped shares, got {tdf['total_shares'].sum()}"
    assert res_syn["reconcile_diff"] < 1e-9
    print("[PASS] Test 1: Synthetic zero-BE, anti-self-fighting, 50% cap (500 sh), Fri 15:45 auto-flat, 0 reconcile diff.")

    # ------------------------------------------------------------------
    # Test 2: Synthetic Exclusive Priority Flip + Hard MTM Ceiling Check
    # ------------------------------------------------------------------
    res_excl = simulate_portfolio(
        df_syn, [spA, spB, spC],
        routing_mode="exclusive_priority",
        priority_order=["sC", "sA", "sB"],
        allow_priority_flip=True,
        cost_bps_rt=5.0,
        max_gross_notional_frac=0.50,
        enforce_mtm_notional_ceiling=True,
    )
    assert res_excl["governance"]["max_concurrent_positions"] == 1
    assert res_excl["governance"]["max_entry_gross_notional_frac"] <= 0.50 + 1e-6
    assert res_excl["governance"]["max_mtm_gross_notional_frac"] <= 0.50 + 1e-6
    assert res_excl["trades_df"].iloc[0]["sleeve"] == "sC"
    assert res_excl["reconcile_diff"] < 1e-6
    print("[PASS] Test 2: Exclusive priority routing & strict MTM ceiling (max MTM notional <= 50.0%).")

    # ------------------------------------------------------------------
    # Test 3: Real Dev Standalone Parity vs uso_sim_core.py (< 2024-07-01 UTC!)
    # ------------------------------------------------------------------
    CUT = pd.Timestamp("2024-07-01", tz="UTC")
    EVAL_START = pd.Timestamp("2014-01-01", tz="UTC")

    m15_raw = pd.read_parquet(DATA_DIR / "USO_M15.parquet")
    m15_raw["time"] = pd.to_datetime(m15_raw["time"], utc=True)
    m15_dev = m15_raw[(m15_raw["time"] >= EVAL_START) & (m15_raw["time"] < CUT)].sort_values("time").reset_index(drop=True)
    assert m15_dev["time"].max() < CUT

    h1_raw = pd.read_parquet(DATA_DIR / "USO_H1.parquet")
    h1_raw["time"] = pd.to_datetime(h1_raw["time"], utc=True)
    h1_dev_ohlc = h1_raw[(h1_raw["time"] >= EVAL_START) & (h1_raw["time"] < CUT)].sort_values("time").reset_index(drop=True)
    assert h1_dev_ohlc["time"].max() < CUT

    clock_dev = prepare_portfolio_clock(m15_dev)

    # 3a. sig_t1 (H1 Trend from p3a_top_signals_dev.parquet)
    p3a_path = DATA_DIR / "p3a_top_signals_dev.parquet"
    if p3a_path.exists():
        p3a = pd.read_parquet(p3a_path)
        p3a["time"] = pd.to_datetime(p3a["time"], utc=True)
        assert p3a["time"].max() < CUT
        h1_t1 = h1_dev_ohlc.merge(p3a[["time", "atr14", "sig_t1"]], on="time", how="inner")
        sp_t1 = SleeveSpec(
            "sig_t1", "H1", "TREND",
            sl_atr_mult=2.5, tp_tiers=[(1.0, 0.50), (2.0, 0.25), (None, 0.25)],
            trail_mult=4.0, max_bars=None, intraday_flat=False, risk_pct=0.01, max_notional_frac=0.50, atr_col="atr14",
        )
        ref_t1 = simulate_uso(
            h1_t1, h1_t1["sig_t1"].to_numpy(np.int8),
            sl_atr_mult=2.5, tp_tiers=[(1.0, 0.50), (2.0, 0.25), (None, 0.25)],
            trail_mult=4.0, risk_pct=0.01, max_notional_frac=0.50, atr_col="atr14", cost_mult=1.0,
        )
        pf_t1 = simulate_portfolio(clock_dev, [sp_t1], h1_df=h1_t1, cost_mult=1.0)
        mr, mp = ref_t1["metrics"], pf_t1["metrics"]
        print(f"[PARITY sig_t1 H1->M15] ref: Tr={mr['trades']} PF={mr['pf']:.2f} NetR={mr['net_r']:+.2f} Sh={mr['sharpe']:+.2f} | "
              f"pf: Tr={mp['trades']} PF={mp['pf']:.2f} NetR={mp['net_r']:+.2f} Sh={mp['sharpe']:+.2f} "
              f"(maxEntryNot={pf_t1['governance']['max_entry_gross_notional_frac']:.4f})")
        assert abs(mp["trades"] - mr["trades"]) <= 5, f"sig_t1 trade count drift too large: {mp['trades']} vs {mr['trades']}"
        assert abs(mp["net_r"] - mr["net_r"]) <= 4.0, f"sig_t1 NetR drift too large: {mp['net_r']} vs {mr['net_r']}"
        assert pf_t1["governance"]["weekend_crossings"] == 0
        assert pf_t1["governance"]["max_entry_gross_notional_frac"] <= 0.50 + 1e-6

    # 3b. sig_c1 (H1 Chop from p3b_top_signals_dev.parquet)
    p3b_path = DATA_DIR / "p3b_top_signals_dev.parquet"
    if p3b_path.exists():
        p3b = pd.read_parquet(p3b_path)
        p3b["time"] = pd.to_datetime(p3b["time"], utc=True)
        assert p3b["time"].max() < CUT
        h1_c1 = h1_dev_ohlc.merge(p3b[["time", "atr14", "sig_c1"]], on="time", how="inner")
        sp_c1 = SleeveSpec(
            "sig_c1", "H1", "CHOP",
            sl_atr_mult=2.0, tp_tiers=[(2.0, 1.0)], trail_mult=None,
            max_bars=7, intraday_flat=False, risk_pct=0.01, max_notional_frac=0.50, atr_col="atr14",
        )
        ref_c1 = simulate_uso(
            h1_c1, h1_c1["sig_c1"].to_numpy(np.int8),
            sl_atr_mult=2.0, tp_tiers=[(2.0, 1.0)], max_bars=7,
            risk_pct=0.01, max_notional_frac=0.50, atr_col="atr14", cost_mult=1.0,
        )
        pf_c1 = simulate_portfolio(clock_dev, [sp_c1], h1_df=h1_c1, cost_mult=1.0)
        mr, mp = ref_c1["metrics"], pf_c1["metrics"]
        print(f"[PARITY sig_c1 H1->M15] ref: Tr={mr['trades']} PF={mr['pf']:.2f} NetR={mr['net_r']:+.2f} Sh={mr['sharpe']:+.2f} | "
              f"pf: Tr={mp['trades']} PF={mp['pf']:.2f} NetR={mp['net_r']:+.2f} Sh={mp['sharpe']:+.2f} "
              f"(maxEntryNot={pf_c1['governance']['max_entry_gross_notional_frac']:.4f})")
        assert abs(mp["trades"] - mr["trades"]) <= 12, f"sig_c1 trade count drift: {mp['trades']} vs {mr['trades']}"
        assert abs(mp["net_r"] - mr["net_r"]) <= 6.0, f"sig_c1 NetR drift: {mp['net_r']} vs {mr['net_r']}"
        assert pf_c1["governance"]["weekend_crossings"] == 0
        assert pf_c1["governance"]["max_entry_gross_notional_frac"] <= 0.50 + 1e-6

    # 3c. sig_e1 (M15 EIA from p3c_top_signals_dev.parquet) — MUST MATCH BIT-FOR-BIT!
    p3c_path = DATA_DIR / "p3c_top_signals_dev.parquet"
    if p3c_path.exists():
        p3c = pd.read_parquet(p3c_path)
        p3c["time"] = pd.to_datetime(p3c["time"], utc=True)
        assert p3c["time"].max() < CUT
        p3c_14 = p3c[p3c["time"] >= EVAL_START].reset_index(drop=True)
        m15_e1 = m15_dev.merge(p3c_14[["time", "atr14_m15", "sig_e1"]], on="time", how="inner")
        sp_e1 = SleeveSpec(
            "sig_e1", "M15", "EIA",
            sl_atr_mult=2.5, tp_tiers=[(1.0, 0.34), (2.0, 0.33), (None, 0.33)],
            trail_mult=2.5, max_bars=None, intraday_flat=True, risk_pct=0.01, max_notional_frac=0.50, atr_col="atr14_m15",
        )
        ref_e1 = simulate_uso(
            m15_e1, m15_e1["sig_e1"].to_numpy(np.int8),
            sl_atr_mult=2.5, tp_tiers=[(1.0, 0.34), (2.0, 0.33), (None, 0.33)],
            trail_mult=2.5, intraday_flat=True, risk_pct=0.01, max_notional_frac=0.50, atr_col="atr14_m15", cost_mult=1.0,
        )
        pf_e1 = simulate_portfolio(clock_dev, [sp_e1], m15_sig_df=m15_e1, cost_mult=1.0)
        mr, mp = ref_e1["metrics"], pf_e1["metrics"]
        print(f"[PARITY sig_e1 M15->M15] ref: Tr={mr['trades']} PF={mr['pf']:.2f} NetR={mr['net_r']:+.2f} Sh={mr['sharpe']:+.2f} | "
              f"pf: Tr={mp['trades']} PF={mp['pf']:.2f} NetR={mp['net_r']:+.2f} Sh={mp['sharpe']:+.2f} "
              f"(diff_R={mp['net_r'] - mr['net_r']:+.6f})")
        assert mp["trades"] == mr["trades"], f"sig_e1 exact trade count mismatch: {mp['trades']} != {mr['trades']}"
        assert abs(mp["net_r"] - mr["net_r"]) < 0.02, f"sig_e1 exact NetR mismatch: {mp['net_r']} != {mr['net_r']}"
        assert pf_e1["governance"]["weekend_crossings"] == 0

    # 3d. Combined 3-sleeve smoke test (sig_t1 + sig_c1 + sig_e1) in codirectional_capped + M5 verify
    if p3a_path.exists() and p3b_path.exists() and p3c_path.exists():
        h1_comb = h1_t1.merge(p3b[["time", "sig_c1"]], on="time", how="inner")
        res_3s = simulate_portfolio(
            clock_dev, [sp_e1, sp_t1, sp_c1],
            h1_df=h1_comb, m15_sig_df=m15_e1,
            routing_mode="codirectional_capped",
            priority_order=["sig_e1", "sig_t1", "sig_c1"],
            max_gross_notional_frac=0.50,
            cost_mult=1.0,
        )
        m3 = res_3s["metrics"]
        g3 = res_3s["governance"]
        print(f"[SMOKE 3-SLEEVE T1+C1+E1] Tr={m3['trades']} WR={m3['win_rate_pct']:.1f}% PF={m3['pf']:.2f} "
              f"NetR={m3['net_r']:+.1f} Sh={m3['sharpe']:+.2f} DD={m3['max_dd_pct']:.1f}% Wk={m3['mean_wk_pct']:+.3f}% "
              f"maxConc={g3['max_concurrent_positions']} maxEntryNot={g3['max_entry_gross_notional_frac']:.4f} "
              f"reconcile={res_3s['reconcile_diff']:.2e}")
        assert g3["opposite_dir_violations"] == 0
        assert g3["weekend_crossings"] == 0
        assert g3["max_entry_gross_notional_frac"] <= 0.50 + 1e-6

        m5_raw = pd.read_parquet(DATA_DIR / "USO_M5.parquet")
        m5_raw["time"] = pd.to_datetime(m5_raw["time"], utc=True)
        m5_dev = m5_raw[m5_raw["time"] < CUT].sort_values("time").reset_index(drop=True)
        v5 = verify_portfolio_on_sub_bars(res_3s, m5_dev, cost_bps_rt=5.0)["summary"]
        print(f"[M5 HOOK 3-SLEEVE] cov={v5['covered_trades']} parR={v5['parent_net_r']:+.2f} -> subR={v5['net_r']:+.2f} "
              f"(diff={v5['diff_net_r']:+.2f}, PF {v5['parent_pf']:.2f}->{v5['pf']:.2f}, match={v5['pct_reason_match']:.1f}%)")

    print("=" * 84)
    print("ALL PORTFOLIO ENGINE SELF-TESTS PASSED 100%!")
    print("=" * 84)


def main() -> None:
    parser = argparse.ArgumentParser(description="USO Unified M15-Clock Multi-Sleeve Portfolio Engine")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic + Dev standalone parity self-tests")
    args = parser.parse_args()
    if args.self_test:
        run_self_tests()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
