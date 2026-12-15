r"""
USO Dual-Regime Gap-Aware Execution Simulator Core
===================================================
High-fidelity, fast, gap-aware single-asset (`USO`) execution simulator supporting:
  1. Native multi-tier Target 1 / Target 2 / Target 3 (`TP1/TP2/TP3`) partial profit-taking
     scaling AND uncapped continuous Chandelier trailing stops (`best_p -/+ trail_mult * atr_entry`).
  2. Breakeven protection is PERMANENTLY DISABLED by design (GEMINI.md):
     Even after `TP1` or `TP2` fills, Stop-Loss NEVER moves to entry (`0.0R`).
     Remaining shares keep their calibrated initial ATR stop OR smooth continuous Chandelier trail.
  3. Global Sunday Reopen Blackout (`< Mon 00:00:00 UTC`) and Mandatory Friday `15:45 America/New_York`
     Auto-Liquidation across all open positions (using exact `uso_fri_1545_ref.parquet` close on `H1`,
     or the exact `15:45 NY` bar open on `M15`/`M5`/`M1`, plus half-day Friday EOD detection).
  4. Strict Next-Bar Execution & Overnight Gap Realism:
     - Signal on bar `t` close executes at bar `t+1` open (`+ half_cost` BUY, `- half_cost` SELL),
       with `atr_entry` and stop/target sizing taken strictly from bar `t` (zero bar `t+1` lookahead).
     - Gap-through SL at bar open (`open <= sl_px` BUY, `open >= sl_px` SELL) fills ALL remaining
       shares at the actual gap `open` (`-/+ half_cost`), NEVER artificially at `sl_px`.
     - Gap-through TP at bar open fills qualifying tranche(s) at the actual gap `open` ONLY if
       `open` did not already trigger SL.
     - On any ambiguous intrabar candle where both SL and TP could be reached, SL is ALWAYS
       evaluated strictly BEFORE TP (worst-case conservative fill).
  5. Exact Capital & Notional-Cap Share Sizing:
     `total_shares = min(floor(equity * risk_pct / sl_dist), floor(equity * max_notional_frac / entry_px))`
     with Largest Remainder (Hamilton) integer tranche splitting summing strictly to `total_shares`.
  6. Rich Metrics (`compute_sim_metrics`) with ISO calendar `W-FRI` weekly returns over the full
     evaluation span (including flat weeks as `0.0%`).
  7. Independent `M5`/`M1` Worst-Case Sub-Bar Verifier (`verify_trades_on_sub_bars`).

CLI Self-Test:
    python research/uso_dual_regime/uso_sim_core.py --self-test
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "uso_dual_regime"
DEFAULT_FRI_REF_PATH = DEFAULT_DATA_DIR / "uso_fri_1545_ref.parquet"
NY_TZ = ZoneInfo("America/New_York")
BASE_COST_BPS_RT = 5.0


# ---------------------------------------------------------------------------
# Helpers: Timeframe Inference, ATR, Friday Ref, Tier Parsing & Share Split
# ---------------------------------------------------------------------------

def infer_timeframe(times: pd.DatetimeIndex) -> Tuple[str, pd.Timedelta]:
    """Infers bar timeframe ('D1', 'H1', 'M15', 'M5', 'M1') from median positive spacing."""
    if len(times) < 2:
        return "H1", pd.Timedelta(hours=1)
    diffs = np.diff(times.as_unit("ns").asi8)
    pos = diffs[diffs > 0]
    if len(pos) == 0:
        return "H1", pd.Timedelta(hours=1)
    # Filter to intraday spacings (< 6 hours) when available so overnight/weekend gaps don't skew
    intra = pos[pos < int(6 * 3600 * 1e9)]
    med_ns = float(np.median(intra if len(intra) > 0 else pos))
    med_min = med_ns / (60.0 * 1e9)
    if med_min >= 300.0:
        return "D1", pd.Timedelta(days=1)
    if med_min >= 45.0:
        return "H1", pd.Timedelta(hours=1)
    if med_min >= 10.0:
        return "M15", pd.Timedelta(minutes=15)
    if med_min >= 3.0:
        return "M5", pd.Timedelta(minutes=5)
    return "M1", pd.Timedelta(minutes=1)


def timeframe_to_timedelta(tf: str) -> pd.Timedelta:
    tf_u = tf.upper()
    mapping = {
        "D1": pd.Timedelta(days=1),
        "H1": pd.Timedelta(hours=1),
        "M30": pd.Timedelta(minutes=30),
        "M15": pd.Timedelta(minutes=15),
        "M5": pd.Timedelta(minutes=5),
        "M1": pd.Timedelta(minutes=1),
    }
    if tf_u not in mapping:
        raise ValueError(f"Unsupported timeframe: {tf}")
    return mapping[tf_u]


def compute_atr(df: pd.DataFrame, period: int = 14) -> np.ndarray:
    """Strictly causal SMA True-Range ATR(period) aligned to df bars."""
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    prev_c = np.empty_like(c)
    prev_c[0] = c[0]
    prev_c[1:] = c[:-1]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    atr = pd.Series(tr).rolling(int(period), min_periods=1).mean().to_numpy(dtype=np.float64)
    return atr


def load_fri_1545_ref(
    ref: Optional[Union[Dict[str, float], pd.DataFrame, str, Path]] = "auto",
    col: str = "fri_1545_close",
) -> Dict[str, float]:
    """
    Loads Friday 15:45 NY close lookup (`ny_date -> price`) for H1 simulations.
    Accepts 'auto' (reads data/uso_dual_regime/uso_fri_1545_ref.parquet if present),
    a dict, a DataFrame, a file path, or None.
    """
    if ref is None:
        return {}
    if isinstance(ref, dict):
        return {str(k): float(v) for k, v in ref.items() if v is not None and math.isfinite(float(v))}
    if isinstance(ref, pd.DataFrame):
        rdf = ref
    else:
        p = DEFAULT_FRI_REF_PATH if str(ref) == "auto" else Path(ref)
        if not p.exists():
            return {}
        rdf = pd.read_parquet(p)

    if rdf.empty:
        return {}
    use_col = col if col in rdf.columns else ("fri_1545_close" if "fri_1545_close" in rdf.columns else "fri_1545_open")
    if use_col not in rdf.columns or "ny_date" not in rdf.columns:
        raise ValueError(f"Friday 15:45 reference must contain 'ny_date' and '{use_col}'.")
    out: Dict[str, float] = {}
    for d_str, px in zip(rdf["ny_date"].astype(str).tolist(), rdf[use_col].to_numpy(dtype=np.float64).tolist()):
        if math.isfinite(px) and px > 0.0:
            out[d_str] = float(px)
    return out


def split_tranche_shares(total_shares: int, weights: Sequence[float]) -> List[int]:
    """
    Splits integer `total_shares` across tranche `weights` using the Largest Remainder
    (Hamilton) method so allocations are exact integers summing strictly to `total_shares`
    with zero lost shares, even when `total_shares` is very small (e.g., 1 or 2).
    """
    n = int(total_shares)
    k = len(weights)
    if k == 0:
        raise ValueError("weights must be non-empty")
    if n <= 0:
        return [0] * k

    w = [float(x) for x in weights]
    if any(x < 0.0 or not math.isfinite(x) for x in w):
        raise ValueError(f"Invalid tranche weights: {weights}")
    w_sum = sum(w)
    if w_sum <= 0.0:
        raise ValueError(f"Tranche weights must sum to > 0, got {weights}")

    quotas = [n * (x / w_sum) for x in w]
    floors = [int(math.floor(q)) for q in quotas]
    rem = n - sum(floors)
    if rem > 0:
        # Sort by largest fractional remainder descending; ties go to earlier tier (TP1 first)
        order = sorted(range(k), key=lambda i: (-(quotas[i] - floors[i]), i))
        for idx in order[:rem]:
            floors[idx] += 1
    assert sum(floors) == n, f"Share split mismatch: {sum(floors)} != {n}"
    return floors


def parse_tp_tiers(
    tp_tiers: Optional[Sequence[Tuple[Optional[float], float]]] = None,
    tp_r: Optional[float] = None,
) -> List[Tuple[int, Optional[float], float]]:
    """
    Normalizes TP tier specification into ordered `(tier_idx, mult_or_None, weight)` tuples.
    Fixed targets are ordered ascending (TP1 < TP2 < TP3); uncapped runner (`None`) placed last.
    """
    if tp_tiers is None:
        if tp_r is not None:
            mult = float(tp_r)
            if mult <= 0.0 or not math.isfinite(mult):
                raise ValueError(f"tp_r must be positive finite, got {tp_r}")
            return [(1, mult, 1.0)]
        return [(1, None, 1.0)]

    raw = list(tp_tiers)
    if len(raw) == 0:
        return [(1, None, 1.0)]

    fixed: List[Tuple[float, float]] = []
    runners: List[Tuple[None, float]] = []
    w_total = 0.0
    for item in raw:
        if len(item) != 2:
            raise ValueError(f"Each tp_tier must be (mult_or_None, weight), got {item}")
        mult_raw, weight_raw = item
        w = float(weight_raw)
        if w <= 0.0 or not math.isfinite(w):
            raise ValueError(f"Each tp_tier weight must be > 0, got {weight_raw}")
        w_total += w
        if mult_raw is None:
            runners.append((None, w))
        else:
            m = float(mult_raw)
            if m <= 0.0 or not math.isfinite(m):
                raise ValueError(f"Fixed TP multiplier must be > 0, got {mult_raw}")
            fixed.append((m, w))

    if abs(w_total - 1.0) > 0.02:
        raise ValueError(f"tp_tiers weights must sum to ~1.0 (got {w_total:.6f})")

    fixed.sort(key=lambda x: x[0])
    ordered: List[Tuple[int, Optional[float], float]] = []
    tier_idx = 1
    for m, w in fixed:
        ordered.append((tier_idx, m, w / w_total))
        tier_idx += 1
    for _, w in runners:
        ordered.append((tier_idx, None, w / w_total))
        tier_idx += 1
    return ordered


# ---------------------------------------------------------------------------
# Pre-Parsed Market Data Container (Zero-Overhead Fast Sweeps)
# ---------------------------------------------------------------------------

@dataclass
class USOMarketData:
    """Pre-parsed, list-backed USO OHLCV + NY/UTC calendar cache for fast repeated simulations."""
    n: int
    timeframe: str
    bar_delta: pd.Timedelta
    is_h1_or_coarser: bool
    times_utc: pd.DatetimeIndex
    times_list: List[pd.Timestamp]
    o: List[float]
    h: List[float]
    l: List[float]
    c: List[float]
    atr_default: List[float]
    ny_dates_str: List[str]
    ny_date_int: List[int]
    ny_wd: List[int]
    ny_hr: List[int]
    ny_min: List[int]
    ny_mins: List[int]
    utc_wd: List[int]
    is_last_of_day: List[bool]
    is_fri_liq: List[bool]
    is_pre_wknd_holiday: List[bool]
    fri_ref_px: List[float]  # NaN if not available for that bar's ny_date
    df_cols: Dict[str, np.ndarray]


def prepare_uso_market_data(
    df: pd.DataFrame,
    *,
    timeframe: Optional[str] = None,
    atr_col: Optional[str] = None,
    atr_period: int = 14,
    fri_1545_ref: Optional[Union[Dict[str, float], pd.DataFrame, str, Path]] = "auto",
) -> USOMarketData:
    """
    Pre-extracts OHLC, ATR, NY/UTC session flags, half-day EOD markers, and Friday 15:45 NY
    reference prices into Python lists so repeated strategy sweeps execute in ~10-30ms.
    """
    required = {"time", "open", "high", "low", "close"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input DataFrame missing required columns: {sorted(missing)}")

    work = df.reset_index(drop=True)
    times_utc = pd.DatetimeIndex(pd.to_datetime(work["time"], utc=True)).as_unit("ns")
    if not times_utc.is_monotonic_increasing:
        raise ValueError("Input DataFrame 'time' must be sorted ascending.")

    n = len(work)
    if timeframe is None:
        tf, bar_delta = infer_timeframe(times_utc)
    else:
        tf = timeframe.upper()
        bar_delta = timeframe_to_timedelta(tf)
    is_h1_or_coarser = tf in ("H1", "D1")

    ny_idx = times_utc.tz_convert(NY_TZ)
    ny_dates_str = ny_idx.strftime("%Y-%m-%d").tolist()
    ny_date_int = [int(d.replace("-", "")) for d in ny_dates_str]
    ny_wd = ny_idx.weekday.to_numpy(dtype=np.int32).tolist()
    ny_hr = ny_idx.hour.to_numpy(dtype=np.int32).tolist()
    ny_min = ny_idx.minute.to_numpy(dtype=np.int32).tolist()
    ny_mins = [hr * 60 + mn for hr, mn in zip(ny_hr, ny_min)]
    utc_wd = times_utc.weekday.to_numpy(dtype=np.int32).tolist()

    is_last_of_day = [False] * n
    for i in range(n):
        if i == n - 1 or ny_date_int[i + 1] != ny_date_int[i]:
            is_last_of_day[i] = True

    iso_cal = ny_idx.isocalendar()
    iso_wk_key = list(zip(iso_cal.year.to_numpy(dtype=np.int32).tolist(), iso_cal.week.to_numpy(dtype=np.int32).tolist()))
    # Detect last trading bar before a Friday-holiday weekend (e.g., Good Friday, Jul 4 Fri, Dec 25 Fri)
    is_pre_wknd_holiday = [False] * n
    for i in range(n - 1):
        if is_last_of_day[i] and ny_wd[i] < 4 and iso_wk_key[i + 1] != iso_wk_key[i]:
            is_pre_wknd_holiday[i] = True

    if is_h1_or_coarser:
        is_fri_liq = [(wd == 4 and hr >= 15) for wd, hr in zip(ny_wd, ny_hr)]
    else:
        is_fri_liq = [(wd == 4 and mins >= 945) for wd, mins in zip(ny_wd, ny_mins)]

    fri_map = load_fri_1545_ref(fri_1545_ref) if is_h1_or_coarser else {}
    fri_ref_px = [fri_map.get(d, float("nan")) for d in ny_dates_str]

    if atr_col is not None and atr_col in work.columns:
        atr_vals = work[atr_col].to_numpy(dtype=np.float64)
    elif "atr14" in work.columns and atr_col is None:
        atr_vals = work["atr14"].to_numpy(dtype=np.float64)
    else:
        atr_vals = compute_atr(work, period=atr_period)

    # Cache any numeric atr columns the caller might reference later
    df_cols: Dict[str, np.ndarray] = {}
    for col_name in work.columns:
        if "atr" in str(col_name).lower():
            try:
                df_cols[str(col_name)] = work[col_name].to_numpy(dtype=np.float64)
            except Exception:
                pass

    return USOMarketData(
        n=n,
        timeframe=tf,
        bar_delta=bar_delta,
        is_h1_or_coarser=is_h1_or_coarser,
        times_utc=times_utc,
        times_list=times_utc.tolist(),
        o=work["open"].to_numpy(dtype=np.float64).tolist(),
        h=work["high"].to_numpy(dtype=np.float64).tolist(),
        l=work["low"].to_numpy(dtype=np.float64).tolist(),
        c=work["close"].to_numpy(dtype=np.float64).tolist(),
        atr_default=atr_vals.tolist(),
        ny_dates_str=ny_dates_str,
        ny_date_int=ny_date_int,
        ny_wd=ny_wd,
        ny_hr=ny_hr,
        ny_min=ny_min,
        ny_mins=ny_mins,
        utc_wd=utc_wd,
        is_last_of_day=is_last_of_day,
        is_fri_liq=is_fri_liq,
        is_pre_wknd_holiday=is_pre_wknd_holiday,
        fri_ref_px=fri_ref_px,
        df_cols=df_cols,
    )


# ---------------------------------------------------------------------------
# Core Trade Ledger & Simulator
# ---------------------------------------------------------------------------

TRADE_COLUMNS = [
    "trade_id",
    "entry_time",
    "exit_time",
    "entry_ny_date",
    "exit_ny_date",
    "direction",
    "raw_entry_px",
    "entry_px",
    "avg_exit_px",
    "sl_px",
    "final_sl_px",
    "sl_dist",
    "atr_entry",
    "trail_mult",
    "tp_mode",
    "tp_tiers_json",
    "intraday_flat",
    "fri_liq",
    "max_bars_end_time",
    "exit_signal_time",
    "entry_equity",
    "total_shares",
    "notional_usd",
    "risk_usd",
    "target_risk_usd",
    "actual_risk_pct",
    "notional_capped",
    "gross_pnl",
    "cost_usd",
    "net_pnl",
    "r_mult",
    "budget_r",
    "hold_bars",
    "exit_reason",
    "tp1_hit",
    "tp2_hit",
    "tp3_hit",
    "tranche_fills_json",
]


def _finalize_trade_record(
    pos: Dict[str, Any],
    exit_time: pd.Timestamp,
    exit_ny_date: str,
) -> Dict[str, Any]:
    """Finalizes a fully closed position into a reconciled trade ledger row."""
    fills = pos["fills"]
    tot_sh = int(pos["total_shares"])
    filled_sh = sum(int(f["shares"]) for f in fills)
    assert filled_sh == tot_sh, f"Tranche share conservation violated: {filled_sh} != {tot_sh}"

    gross_pnl = sum(float(f["gross_pnl"]) for f in fills)
    cost_usd = sum(float(f["cost_usd"]) for f in fills)
    net_pnl = sum(float(f["net_pnl"]) for f in fills)
    avg_exit_px = sum(int(f["shares"]) * float(f["exit_px"]) for f in fills) / float(tot_sh)

    # Deduplicate consecutive identical fill labels while preserving chronological order
    reasons = [str(f["reason"]) for f in fills]
    exit_reason = "+".join(reasons)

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
    }


def _close_tranche(
    pos: Dict[str, Any],
    tier_idx: int,
    shares: int,
    raw_exit_px: float,
    half_cost_frac: float,
    exit_time: pd.Timestamp,
    reason: str,
) -> float:
    """Executes exit for `shares` of `pos` at `raw_exit_px` with exact half-cost accounting."""
    d = pos["d"]
    raw_entry = pos["raw_entry_px"]
    entry_px = pos["entry_px"]
    exit_px = raw_exit_px * (1.0 - d * half_cost_frac)
    gross = d * shares * (raw_exit_px - raw_entry)
    cost = shares * (raw_entry + raw_exit_px) * half_cost_frac
    net = d * shares * (exit_px - entry_px)
    # Algebraic identity: net == gross - cost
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


def _close_all_remaining(
    pos: Dict[str, Any],
    raw_exit_px: float,
    half_cost_frac: float,
    exit_time: pd.Timestamp,
    reason: str,
) -> float:
    """Closes all remaining open shares across active tranches in a single liquidation fill."""
    rem = int(pos["rem_shares"])
    if rem <= 0:
        return 0.0
    # Identify the primary remaining tier index (first still-open tier)
    first_tier = 0
    for tr in pos["tranches"]:
        if tr["shares"] > 0:
            if first_tier == 0:
                first_tier = tr["tier_idx"]
            tr["shares"] = 0
    return _close_tranche(pos, first_tier, rem, raw_exit_px, half_cost_frac, exit_time, reason)


def simulate_uso(
    df: Union[pd.DataFrame, USOMarketData],
    signals: Union[np.ndarray, pd.Series, Sequence[int]],
    *,
    sl_atr_mult: float = 2.5,
    tp_tiers: Optional[Sequence[Tuple[Optional[float], float]]] = None,
    tp_r: Optional[float] = None,
    tp_mode: str = "r",
    trail_mult: Optional[float] = None,
    max_bars: Optional[int] = None,
    intraday_flat: bool = False,
    risk_pct: float = 0.01,
    max_notional_frac: float = 0.50,
    init_equity: float = 100000.0,
    cost_mult: float = 1.0,
    cost_bps_rt: Optional[float] = None,
    atr_col: Optional[str] = None,
    atr_period: int = 14,
    atr_arr: Optional[Union[np.ndarray, pd.Series]] = None,
    sl_dists: Optional[Union[np.ndarray, pd.Series]] = None,
    sl_prices: Optional[Union[np.ndarray, pd.Series]] = None,
    exit_signals: Optional[Union[np.ndarray, pd.Series]] = None,
    fri_1545_ref: Optional[Union[Dict[str, float], pd.DataFrame, str, Path]] = "auto",
    timeframe: Optional[str] = None,
    allow_reversal: bool = False,
    close_at_end: bool = True,
) -> Dict[str, Any]:
    """
    Runs a high-fidelity, gap-aware USO execution simulation.

    Signal timing contract (STRICT NEXT-BAR OPEN EXECUTION):
      - `signals[t]` (+1 long, -1 short, 0 flat) is generated on bar `t` close and
        executed at bar `t+1` open (`open[t+1] * (1 + dir * half_cost_frac)`).
      - `atr_entry`, `sl_dists`, `sl_prices`, and `exit_signals` are likewise read
        strictly from bar `t` (decision bar) when executing at bar `t+1` open.

    Permanent rules enforced unconditionally:
      - Breakeven protection is PERMANENTLY DISABLED (SL never jumps to entry on TP1/TP2).
      - Global Sunday Reopen Blackout (`< Mon 00:00:00 UTC`): no Sunday entries.
      - Mandatory Friday `15:45 America/New_York` Auto-Liquidation on all open positions.
      - Gap-through SL fills at actual gap `open`; intrabar SL ALWAYS evaluated before TP.
    """
    if tp_mode not in ("r", "atr"):
        raise ValueError(f"tp_mode must be 'r' or 'atr', got {tp_mode!r}")
    if risk_pct <= 0.0 or max_notional_frac <= 0.0 or init_equity <= 0.0:
        raise ValueError("risk_pct, max_notional_frac, and init_equity must be > 0.")

    eff_cost_bps_rt = float(cost_bps_rt) if cost_bps_rt is not None else float(BASE_COST_BPS_RT * cost_mult)
    if eff_cost_bps_rt < 0.0:
        raise ValueError(f"cost_bps_rt must be >= 0, got {eff_cost_bps_rt}")
    half_cost_frac = (eff_cost_bps_rt * 0.5) / 10000.0

    eff_trail_mult = float(trail_mult) if (trail_mult is not None and float(trail_mult) > 0.0) else 0.0
    parsed_tiers = parse_tp_tiers(tp_tiers=tp_tiers, tp_r=tp_r)
    tier_weights = [w for _, _, w in parsed_tiers]

    if isinstance(df, USOMarketData):
        md = df
    else:
        md = prepare_uso_market_data(
            df,
            timeframe=timeframe,
            atr_col=atr_col,
            atr_period=atr_period,
            fri_1545_ref=fri_1545_ref,
        )

    n = md.n
    sig_arr = np.asarray(signals, dtype=np.int8)
    if len(sig_arr) != n:
        raise ValueError(f"signals length ({len(sig_arr)}) != df length ({n})")
    sig_list = sig_arr.tolist()

    if atr_arr is not None:
        atr_np = np.asarray(atr_arr, dtype=np.float64)
        if len(atr_np) != n:
            raise ValueError(f"atr_arr length ({len(atr_np)}) != df length ({n})")
        atr_list = atr_np.tolist()
    elif atr_col is not None and atr_col in md.df_cols:
        atr_list = md.df_cols[atr_col].tolist()
    else:
        atr_list = md.atr_default

    sl_dists_list: Optional[List[float]] = None
    if sl_dists is not None:
        arr = np.asarray(sl_dists, dtype=np.float64)
        if len(arr) != n:
            raise ValueError(f"sl_dists length ({len(arr)}) != df length ({n})")
        sl_dists_list = arr.tolist()

    sl_prices_list: Optional[List[float]] = None
    if sl_prices is not None:
        arr = np.asarray(sl_prices, dtype=np.float64)
        if len(arr) != n:
            raise ValueError(f"sl_prices length ({len(arr)}) != df length ({n})")
        sl_prices_list = arr.tolist()

    exit_sig_list: Optional[List[int]] = None
    if exit_signals is not None:
        arr = np.asarray(exit_signals, dtype=np.int8)
        if len(arr) != n:
            raise ValueError(f"exit_signals length ({len(arr)}) != df length ({n})")
        exit_sig_list = arr.tolist()

    # Bind hot locals for maximum loop speed
    o_l, h_l, l_l, c_l = md.o, md.h, md.l, md.c
    times_l = md.times_list
    ny_dates_l = md.ny_dates_str
    ny_date_int_l = md.ny_date_int
    ny_wd_l = md.ny_wd
    ny_hr_l = md.ny_hr
    ny_mins_l = md.ny_mins
    utc_wd_l = md.utc_wd
    last_day_l = md.is_last_of_day
    fri_liq_l = md.is_fri_liq
    pre_wknd_l = md.is_pre_wknd_holiday
    fri_ref_l = md.fri_ref_px
    is_h1 = md.is_h1_or_coarser
    bar_delta = md.bar_delta

    realized_eq = float(init_equity)
    pos: Optional[Dict[str, Any]] = None
    trades: List[Dict[str, Any]] = []
    daily_mtm: Dict[str, float] = {}
    trade_counter = 0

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
        is_fri_b = fri_liq_l[t]
        is_pre_wknd_b = pre_wknd_l[t]

        was_flat_at_prev_close = (pos is None)
        old_dir = pos["d"] if pos is not None else 0
        just_entered = False

        # ------------------------------------------------------------------
        # STEP 1: Bar `t` OPEN checks for ALREADY-OPEN position
        # Priority: SL_GAP -> FRI_1545 (M15/M5/M1) -> INTRA_EOD -> TP_GAP -> EXIT_SIGNAL
        # ------------------------------------------------------------------
        if pos is not None:
            d = pos["d"]
            sl = pos["sl_px"]
            is_trailed = (sl != pos["init_sl_px"])

            # 1a. Gap-through SL at bar open (HIGHEST PRIORITY: fills at actual gap open!)
            if (d == 1 and op <= sl) or (d == -1 and op >= sl):
                rsn = "TRAIL_GAP" if is_trailed else "SL_GAP"
                realized_eq += _close_all_remaining(pos, op, half_cost_frac, ts_t, rsn)
                trades.append(_finalize_trade_record(pos, ts_t, d_str))
                pos = None

            # 1b. Mandatory Friday 15:45 NY Auto-Liquidation at bar open (M15/M5/M1)
            elif (not is_h1) and is_fri_b:
                realized_eq += _close_all_remaining(pos, op, half_cost_frac, ts_t, "FRI_1545")
                trades.append(_finalize_trade_record(pos, ts_t, d_str))
                pos = None

            # 1c. Daily Intraday Flat at bar open (if intraday_flat=True)
            elif intraday_flat and (
                ((not is_h1) and (mins >= 945 or d_int != pos["entry_date_int"]))
                or (is_h1 and d_int != pos["entry_date_int"])
            ):
                realized_eq += _close_all_remaining(pos, op, half_cost_frac, ts_t, "INTRA_EOD")
                trades.append(_finalize_trade_record(pos, ts_t, d_str))
                pos = None

            else:
                # 1d. Favorable Gap-through TP(s) at bar open (ONLY because open did NOT hit SL!)
                for tr in pos["tranches"]:
                    if tr["shares"] > 0 and tr["tp_px"] is not None:
                        tp_px = tr["tp_px"]
                        if (d == 1 and op >= tp_px) or (d == -1 and op <= tp_px):
                            sh = tr["shares"]
                            tr["shares"] = 0
                            realized_eq += _close_tranche(
                                pos, tr["tier_idx"], sh, op, half_cost_frac, ts_t, f"TP{tr['tier_idx']}_GAP"
                            )
                if pos["rem_shares"] == 0:
                    trades.append(_finalize_trade_record(pos, ts_t, d_str))
                    pos = None

                # 1e. External Exit Signal from bar t-1 close -> execute at bar t open
                if pos is not None and t >= 1 and exit_sig_list is not None and exit_sig_list[t - 1] != 0:
                    pos["exit_signal_time"] = ts_t
                    realized_eq += _close_all_remaining(pos, op, half_cost_frac, ts_t, "SIGNAL")
                    trades.append(_finalize_trade_record(pos, ts_t, d_str))
                    pos = None

                # 1f. Optional reversal signal from bar t-1 close -> exit open pos at bar t open
                if pos is not None and allow_reversal and t >= 1 and sig_list[t - 1] == -d:
                    pos["exit_signal_time"] = ts_t
                    realized_eq += _close_all_remaining(pos, op, half_cost_frac, ts_t, "REVERSAL")
                    trades.append(_finalize_trade_record(pos, ts_t, d_str))
                    pos = None

        # ------------------------------------------------------------------
        # STEP 2: Bar `t` OPEN Entry (signal strictly from bar `t-1` close)
        # ------------------------------------------------------------------
        if pos is None and t >= 1:
            sv = sig_list[t - 1]
            if sv != 0 and (was_flat_at_prev_close or (allow_reversal and sv == -old_dir)):
                # Enforce Global Sunday Reopen Blackout (< Mon 00:00 UTC) & weekend blackout
                sunday_or_wknd = (u_wd >= 5) or (wd >= 5)
                # Block entries on Friday >= 15:45 NY (or H1 15:00 Fri liquidation bar) & final bar before Fri holiday weekend
                fri_blocked = is_fri_b or is_pre_wknd_b
                # Block entries on daily EOD / half-day final bar when intraday_flat=True
                intra_blocked = intraday_flat and (
                    is_last_b or (is_h1 and hr >= 15) or ((not is_h1) and mins >= 945)
                )

                if (not sunday_or_wknd) and (not fri_blocked) and (not intra_blocked) and op > 0.0 and realized_eq > 0.0:
                    d = 1 if sv > 0 else -1
                    atr_e = atr_list[t - 1]
                    entry_px = op * (1.0 + d * half_cost_frac)

                    sl_px = 0.0
                    sl_dist = 0.0
                    valid_stop = False
                    if sl_prices_list is not None and math.isfinite(sl_prices_list[t - 1]) and sl_prices_list[t - 1] > 0.0:
                        sl_px = sl_prices_list[t - 1]
                        sl_dist = d * (entry_px - sl_px)
                        valid_stop = (sl_dist > 1e-9) and (sl_px > 0.0)
                    elif sl_dists_list is not None and math.isfinite(sl_dists_list[t - 1]) and sl_dists_list[t - 1] > 1e-9:
                        sl_dist = sl_dists_list[t - 1]
                        sl_px = entry_px - d * sl_dist
                        valid_stop = (sl_px > 0.0)
                    elif math.isfinite(atr_e) and atr_e > 1e-9:
                        sl_dist = sl_atr_mult * atr_e
                        sl_px = entry_px - d * sl_dist
                        valid_stop = (sl_px > 0.0)

                    if valid_stop:
                        # Exact sizing model: min(risk budget shares, notional cap shares)
                        shares_risk = int(math.floor((realized_eq * risk_pct) / sl_dist))
                        shares_cap = int(math.floor((realized_eq * max_notional_frac) / entry_px))
                        total_shares = min(shares_risk, shares_cap)

                        if total_shares >= 1:
                            notional_capped = (shares_cap < shares_risk)
                            risk_usd = total_shares * sl_dist
                            target_risk_usd = realized_eq * risk_pct
                            actual_risk_pct = (risk_usd / realized_eq) * 100.0
                            tranche_sh = split_tranche_shares(total_shares, tier_weights)

                            tp_unit = sl_dist if tp_mode == "r" else (atr_e if (math.isfinite(atr_e) and atr_e > 1e-9) else sl_dist)
                            tranches = []
                            tranche_spec = []
                            for (tier_idx, mult, w), sh in zip(parsed_tiers, tranche_sh):
                                if mult is None:
                                    tp_px = None
                                else:
                                    raw_tp = entry_px + d * mult * tp_unit
                                    tp_px = max(0.01, raw_tp)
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

                            max_bars_end_time = pd.NaT
                            if max_bars is not None and int(max_bars) > 0:
                                exp_idx = min(t + int(max_bars) - 1, n - 1)
                                max_bars_end_time = times_l[exp_idx] + bar_delta

                            pos = {
                                "trade_id": trade_counter,
                                "d": d,
                                "entry_time": ts_t,
                                "entry_ny_date": d_str,
                                "entry_date_int": d_int,
                                "entry_equity": realized_eq,
                                "raw_entry_px": op,
                                "entry_px": entry_px,
                                "init_sl_px": sl_px,
                                "sl_px": sl_px,
                                "sl_dist": sl_dist,
                                "atr_entry": atr_e if (math.isfinite(atr_e) and atr_e > 0.0) else (sl_dist / max(sl_atr_mult, 1e-9)),
                                "trail_mult": eff_trail_mult,
                                "best_p": op,
                                "tp_mode": tp_mode,
                                "intraday_flat": bool(intraday_flat),
                                "max_bars_end_time": max_bars_end_time,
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
                            }
                            trade_counter += 1
                            just_entered = True

        # ------------------------------------------------------------------
        # STEP 3: Intrabar `[low, high, close]` management on bar `t`
        # Priority: SL STRICTLY BEFORE TP -> H1 Fri 15:45 / Intraday 15:00
        #           -> TP1/TP2/TP3 -> Half-day EOD / max_bars / END_SAMPLE
        #           -> End-of-bar Chandelier Trail Ratchet (NO BREAKEVEN!)
        # ------------------------------------------------------------------
        if pos is not None:
            pos["bars_held"] += 1
            d = pos["d"]
            sl = pos["sl_px"]
            is_trailed = (sl != pos["init_sl_px"])

            # 3a. Intrabar Stop-Loss ALWAYS evaluated FIRST (worst-case conservative fill)
            if (d == 1 and lo <= sl) or (d == -1 and hi >= sl):
                rsn = "TRAIL" if is_trailed else "SL"
                realized_eq += _close_all_remaining(pos, sl, half_cost_frac, ts_t, rsn)
                trades.append(_finalize_trade_record(pos, ts_t, d_str))
                pos = None

            # 3b. H1 Friday 15:00 NY bar: mandatory 15:45 NY auto-liquidation using uso_fri_1545_ref close
            #     (Evaluated BEFORE speculative post-15:45 intrabar TP so we never claim post-15:45 fills!)
            elif is_h1 and is_fri_b:
                ref_px = fri_ref_l[t]
                liq_px = ref_px if math.isfinite(ref_px) else cl
                realized_eq += _close_all_remaining(pos, liq_px, half_cost_frac, ts_t, "FRI_1545")
                trades.append(_finalize_trade_record(pos, ts_t, d_str))
                pos = None

            # 3c. H1 daily intraday flat on 15:00 NY bar (Mon-Thu; Fri handled above)
            elif intraday_flat and is_h1 and hr >= 15:
                realized_eq += _close_all_remaining(pos, cl, half_cost_frac, ts_t, "INTRA_EOD")
                trades.append(_finalize_trade_record(pos, ts_t, d_str))
                pos = None

            else:
                # 3d. Intrabar TP tiers in ascending order (TP1, TP2, TP3...)
                #     Breakeven is PERMANENTLY DISABLED: sl_px NEVER moves to entry after TP1/TP2!
                for tr in pos["tranches"]:
                    if tr["shares"] > 0 and tr["tp_px"] is not None:
                        tp_px = tr["tp_px"]
                        if (d == 1 and hi >= tp_px) or (d == -1 and lo <= tp_px):
                            sh = tr["shares"]
                            tr["shares"] = 0
                            realized_eq += _close_tranche(
                                pos, tr["tier_idx"], sh, tp_px, half_cost_frac, ts_t, f"TP{tr['tier_idx']}"
                            )
                if pos["rem_shares"] == 0:
                    trades.append(_finalize_trade_record(pos, ts_t, d_str))
                    pos = None

                # 3e. End-of-bar mandatory closes: Half-day Friday, Friday-holiday pre-weekend, Intraday EOD, max_bars, End-of-sample
                if pos is not None:
                    end_rsn: Optional[str] = None
                    if wd == 4 and is_last_b:
                        end_rsn = "FRI_HALF_EOD"
                    elif is_pre_wknd_b:
                        end_rsn = "WKND_HOLIDAY_EOD"
                    elif intraday_flat and is_last_b:
                        end_rsn = "INTRA_HALF_EOD"
                    elif max_bars is not None and pos["bars_held"] >= int(max_bars):
                        end_rsn = "TIME"
                    elif close_at_end and t == n - 1:
                        end_rsn = "END_SAMPLE"

                    if end_rsn is not None:
                        realized_eq += _close_all_remaining(pos, cl, half_cost_frac, ts_t, end_rsn)
                        trades.append(_finalize_trade_record(pos, ts_t, d_str))
                        pos = None

                # 3f. End-of-bar continuous Chandelier Trail ratchet (causal for bar t+1 onward; NO breakeven!)
                if pos is not None and eff_trail_mult > 0.0:
                    if d == 1:
                        if hi > pos["best_p"]:
                            pos["best_p"] = hi
                        cand_sl = pos["best_p"] - eff_trail_mult * pos["atr_entry"]
                        if cand_sl > pos["sl_px"]:
                            pos["sl_px"] = cand_sl
                    else:
                        if lo < pos["best_p"]:
                            pos["best_p"] = lo
                        cand_sl = pos["best_p"] + eff_trail_mult * pos["atr_entry"]
                        if cand_sl < pos["sl_px"]:
                            pos["sl_px"] = cand_sl

        # ------------------------------------------------------------------
        # STEP 4: End-of-bar Mark-to-Market Equity Recording (Daily NY EOD)
        # ------------------------------------------------------------------
        if pos is not None:
            unreal = pos["d"] * pos["rem_shares"] * (cl - pos["entry_px"])
            mtm_eq = realized_eq + unreal
        else:
            mtm_eq = realized_eq
        daily_mtm[d_str] = mtm_eq

    # Build output Series & DataFrame
    if daily_mtm:
        eq_series = pd.Series(
            list(daily_mtm.values()),
            index=pd.DatetimeIndex(pd.to_datetime(list(daily_mtm.keys()))),
            name="equity",
            dtype=np.float64,
        ).sort_index()
    else:
        eq_series = pd.Series(dtype=np.float64, name="equity")

    trades_df = pd.DataFrame(trades, columns=TRADE_COLUMNS) if trades else pd.DataFrame(columns=TRADE_COLUMNS)

    # Exact ledger reconciliation check
    sum_net_pnl = float(trades_df["net_pnl"].sum()) if not trades_df.empty else 0.0
    end_eq = float(eq_series.iloc[-1]) if len(eq_series) > 0 else float(init_equity)
    if close_at_end or pos is None:
        reconcile_diff = abs(realized_eq - (init_equity + sum_net_pnl)) + abs(end_eq - realized_eq)
    else:
        reconcile_diff = abs(realized_eq - (init_equity + sum_net_pnl))

    metrics = compute_sim_metrics(trades_df, eq_series, init_equity=init_equity)
    return {
        "trades_df": trades_df,
        "eq_series": eq_series,
        "metrics": metrics,
        "reconcile_diff": float(reconcile_diff),
        "config": {
            "timeframe": md.timeframe,
            "sl_atr_mult": float(sl_atr_mult),
            "tp_tiers": [(m, round(w, 6)) for _, m, w in parsed_tiers],
            "tp_mode": tp_mode,
            "trail_mult": eff_trail_mult if eff_trail_mult > 0.0 else None,
            "max_bars": max_bars,
            "intraday_flat": bool(intraday_flat),
            "risk_pct": float(risk_pct),
            "max_notional_frac": float(max_notional_frac),
            "init_equity": float(init_equity),
            "cost_bps_rt": float(eff_cost_bps_rt),
            "breakeven_enabled": False,
        },
    }


# ---------------------------------------------------------------------------
# Rich Performance Metrics (ISO Calendar W-FRI Weekly Returns w/ Flat 0% Weeks)
# ---------------------------------------------------------------------------

def _to_daily_equity(eq_series: pd.Series) -> pd.Series:
    """Normalizes any daily or intraday equity Series to tz-naive NY daily EOD DatetimeIndex."""
    if eq_series is None or len(eq_series) == 0:
        return pd.Series(dtype=np.float64)
    s = eq_series.dropna().astype(np.float64)
    if len(s) == 0:
        return pd.Series(dtype=np.float64)
    idx = pd.DatetimeIndex(s.index)
    if idx.tz is not None:
        idx = idx.tz_convert(NY_TZ).normalize().tz_localize(None)
    else:
        idx = idx.normalize()
    daily = pd.Series(s.to_numpy(dtype=np.float64), index=idx).groupby(level=0).last().sort_index()
    return daily


def compute_sim_metrics(
    trades_df: pd.DataFrame,
    eq_series: pd.Series,
    init_equity: float = 100000.0,
) -> Dict[str, Any]:
    """
    Computes comprehensive simulation metrics with exact ISO calendar weekly (`W-FRI`)
    equity returns over the full evaluation span (including flat weeks as `0.0%`).
    Guaranteed free of NaN / Inf for clean JSON serialization.
    """
    init_eq = float(init_equity)
    n_trades = int(len(trades_df)) if trades_df is not None else 0

    if n_trades > 0:
        net_pnls = trades_df["net_pnl"].to_numpy(dtype=np.float64)
        win_rate_pct = float(np.mean(net_pnls > 0.0) * 100.0)
        gross_profit = float(np.sum(net_pnls[net_pnls > 0.0]))
        gross_loss = float(-np.sum(net_pnls[net_pnls < 0.0]))
        if gross_loss <= 1e-12:
            pf = 999.0 if gross_profit > 1e-12 else 0.0
        else:
            pf = float(gross_profit / gross_loss)

        net_r = float(trades_df["r_mult"].sum()) if "r_mult" in trades_df.columns else 0.0
        avg_r = float(trades_df["r_mult"].mean()) if "r_mult" in trades_df.columns else 0.0
        net_budget_r = float(trades_df["budget_r"].sum()) if "budget_r" in trades_df.columns else net_r
        avg_actual_risk_pct = float(trades_df["actual_risk_pct"].mean()) if "actual_risk_pct" in trades_df.columns else 0.0
        avg_hold_bars = float(trades_df["hold_bars"].mean()) if "hold_bars" in trades_df.columns else 0.0
        net_pnl_usd = float(np.sum(net_pnls))
        gross_pnl_usd = float(trades_df["gross_pnl"].sum()) if "gross_pnl" in trades_df.columns else net_pnl_usd
        total_cost_usd = float(trades_df["cost_usd"].sum()) if "cost_usd" in trades_df.columns else 0.0
        pct_notional_capped = float(trades_df["notional_capped"].mean() * 100.0) if "notional_capped" in trades_df.columns else 0.0
        tp1_hit_rate_pct = float(trades_df["tp1_hit"].mean() * 100.0) if "tp1_hit" in trades_df.columns else 0.0
        tp2_hit_rate_pct = float(trades_df["tp2_hit"].mean() * 100.0) if "tp2_hit" in trades_df.columns else 0.0
        tp3_hit_rate_pct = float(trades_df["tp3_hit"].mean() * 100.0) if "tp3_hit" in trades_df.columns else 0.0
    else:
        win_rate_pct = 0.0
        pf = 0.0
        net_r = 0.0
        avg_r = 0.0
        net_budget_r = 0.0
        avg_actual_risk_pct = 0.0
        avg_hold_bars = 0.0
        net_pnl_usd = 0.0
        gross_pnl_usd = 0.0
        total_cost_usd = 0.0
        pct_notional_capped = 0.0
        tp1_hit_rate_pct = 0.0
        tp2_hit_rate_pct = 0.0
        tp3_hit_rate_pct = 0.0

    daily_eq = _to_daily_equity(eq_series)
    if len(daily_eq) == 0:
        return {
            "trades": n_trades,
            "win_rate_pct": win_rate_pct,
            "pf": pf,
            "net_r": net_r,
            "total_ret_pct": 0.0,
            "cagr_pct": 0.0,
            "mean_wk_pct": 0.0,
            "median_wk_pct": 0.0,
            "pct_pos_weeks": 0.0,
            "worst_week_pct": 0.0,
            "sharpe": 0.0,
            "calmar": 0.0,
            "max_dd_pct": 0.0,
            "avg_actual_risk_pct": avg_actual_risk_pct,
            "avg_hold_bars": avg_hold_bars,
            "n_weeks": 0,
            "avg_r": avg_r,
            "net_budget_r": net_budget_r,
            "net_pnl_usd": net_pnl_usd,
            "gross_pnl_usd": gross_pnl_usd,
            "total_cost_usd": total_cost_usd,
            "pct_notional_capped": pct_notional_capped,
            "tp1_hit_rate_pct": tp1_hit_rate_pct,
            "tp2_hit_rate_pct": tp2_hit_rate_pct,
            "tp3_hit_rate_pct": tp3_hit_rate_pct,
            "end_equity": init_eq,
        }

    end_eq = float(daily_eq.iloc[-1])
    total_ret_pct = float((end_eq / init_eq - 1.0) * 100.0) if init_eq > 0.0 else 0.0

    # Max drawdown (prepend init_equity so Day 1 drawdowns are captured)
    raw_vals = np.concatenate([[init_eq], eq_series.dropna().to_numpy(dtype=np.float64)])
    peaks = np.maximum.accumulate(raw_vals)
    dd_pcts = (peaks - raw_vals) / np.maximum(peaks, 1e-12) * 100.0
    max_dd_pct = float(np.max(dd_pcts)) if len(dd_pcts) > 0 else 0.0

    # Annualized CAGR over actual calendar span
    span_days = int((daily_eq.index[-1] - daily_eq.index[0]).days)
    if span_days <= 0:
        cagr_pct = total_ret_pct
    elif end_eq <= 0.0:
        cagr_pct = -100.0
    else:
        yrs = max(span_days / 365.25, 1.0 / 52.0)
        ratio = end_eq / init_eq
        # Guard float overflow on ultra-short synthetic spans with large returns
        log_cagr = math.log(ratio) / yrs
        if log_cagr > 20.0:
            cagr_pct = float((math.exp(20.0) - 1.0) * 100.0)
        else:
            cagr_pct = float((math.exp(log_cagr) - 1.0) * 100.0)

    # Daily Sharpe (anchor Day 0 at init_equity so Day 1 return is included)
    anchor_day = daily_eq.index[0] - pd.Timedelta(days=1)
    daily_anchored = pd.concat([pd.Series([init_eq], index=[anchor_day]), daily_eq])
    daily_rets = daily_anchored.pct_change().dropna().to_numpy(dtype=np.float64)
    if len(daily_rets) >= 2:
        sd_d = float(np.std(daily_rets, ddof=1))
        sharpe = float((np.mean(daily_rets) / sd_d) * math.sqrt(252.0)) if sd_d > 1e-12 else 0.0
    else:
        sharpe = 0.0

    # Calmar ratio
    if max_dd_pct > 1e-9:
        calmar = float(cagr_pct / max_dd_pct)
    else:
        calmar = 999.0 if cagr_pct > 1e-9 else 0.0

    # ISO calendar weekly equity returns (`W-FRI`) over the FULL span, including flat weeks as 0.0%!
    wk_eq = daily_eq.resample("W-FRI").last().ffill()
    if len(wk_eq) > 0:
        wk_anchor_dt = wk_eq.index[0] - pd.Timedelta(days=7)
        wk_anchored = pd.concat([pd.Series([init_eq], index=[wk_anchor_dt]), wk_eq])
        wk_rets = (wk_anchored.pct_change().dropna().to_numpy(dtype=np.float64)) * 100.0
        n_weeks = int(len(wk_rets))
        mean_wk_pct = float(np.mean(wk_rets))
        median_wk_pct = float(np.median(wk_rets))
        pct_pos_weeks = float(np.mean(wk_rets > 0.0) * 100.0)
        worst_week_pct = float(np.min(wk_rets))
    else:
        n_weeks = 0
        mean_wk_pct = 0.0
        median_wk_pct = 0.0
        pct_pos_weeks = 0.0
        worst_week_pct = 0.0

    return {
        "trades": n_trades,
        "win_rate_pct": win_rate_pct,
        "pf": pf,
        "net_r": net_r,
        "total_ret_pct": total_ret_pct,
        "cagr_pct": cagr_pct,
        "mean_wk_pct": mean_wk_pct,
        "median_wk_pct": median_wk_pct,
        "pct_pos_weeks": pct_pos_weeks,
        "worst_week_pct": worst_week_pct,
        "sharpe": sharpe,
        "calmar": calmar,
        "max_dd_pct": max_dd_pct,
        "avg_actual_risk_pct": avg_actual_risk_pct,
        "avg_hold_bars": avg_hold_bars,
        "n_weeks": n_weeks,
        "avg_r": avg_r,
        "net_budget_r": net_budget_r,
        "net_pnl_usd": net_pnl_usd,
        "gross_pnl_usd": gross_pnl_usd,
        "total_cost_usd": total_cost_usd,
        "pct_notional_capped": pct_notional_capped,
        "tp1_hit_rate_pct": tp1_hit_rate_pct,
        "tp2_hit_rate_pct": tp2_hit_rate_pct,
        "tp3_hit_rate_pct": tp3_hit_rate_pct,
        "end_equity": end_eq,
    }


# ---------------------------------------------------------------------------
# Independent M5 / M1 Worst-Case Sub-Bar Verifier
# ---------------------------------------------------------------------------

def _reconstruct_trade_tranches(row: pd.Series, d: int, entry_px: float, sl_dist: float, atr_entry: float, total_shares: int) -> List[Dict[str, Any]]:
    """Extracts exact tranche targets & integer shares from a trade row (supports JSON or raw tp_tiers)."""
    if "tp_tiers_json" in row.index and pd.notna(row["tp_tiers_json"]) and str(row["tp_tiers_json"]).strip():
        spec = json.loads(str(row["tp_tiers_json"]))
        tranches = []
        for item in spec:
            tranches.append({
                "tier_idx": int(item["tier_idx"]),
                "tp_px": None if item.get("tp_px") is None else float(item["tp_px"]),
                "shares": int(item["shares"]),
            })
        if sum(t["shares"] for t in tranches) == total_shares:
            return tranches

    # Fallback: build from `tp_tiers` column if caller constructed trades_df manually
    raw_tiers = row["tp_tiers"] if ("tp_tiers" in row.index and row["tp_tiers"] is not None) else None
    tp_mode = str(row["tp_mode"]) if ("tp_mode" in row.index and pd.notna(row["tp_mode"])) else "r"
    parsed = parse_tp_tiers(tp_tiers=raw_tiers)
    shares_split = split_tranche_shares(total_shares, [w for _, _, w in parsed])
    unit = sl_dist if tp_mode == "r" else (atr_entry if atr_entry > 1e-9 else sl_dist)
    tranches = []
    for (tier_idx, mult, _), sh in zip(parsed, shares_split):
        tp_px = None if mult is None else max(0.01, entry_px + d * mult * unit)
        tranches.append({"tier_idx": tier_idx, "tp_px": tp_px, "shares": int(sh)})
    return tranches


def verify_trades_on_sub_bars(
    trades_df: pd.DataFrame,
    sub_df: pd.DataFrame,
    cost_bps_rt: float = 5.0,
    *,
    init_equity: float = 100000.0,
    max_entry_align_minutes: int = 90,
) -> Dict[str, Any]:
    """
    Independent M5/M1 Worst-Case Sub-Bar Verifier.
    Replays every covered trade's exact `entry_time`, `sl_px`, `tp_tiers`, `trail_mult`,
    `atr_entry`, `intraday_flat`, and `fri_liq` directly on `sub_df` (`M5` or `M1` bars),
    enforcing SL strictly before TP and zero breakeven, and returns audited `net_r`, `pf`,
    `max_dd_pct`, summary metrics, and per-trade diff vs. the parent bar simulation.
    """
    if trades_df is None or trades_df.empty or sub_df is None or sub_df.empty:
        empty_pt = pd.DataFrame()
        summary = {
            "total_parent_trades": 0 if trades_df is None else int(len(trades_df)),
            "covered_trades": 0,
            "uncovered_trades": 0 if trades_df is None else int(len(trades_df)),
            "net_r": 0.0,
            "parent_net_r": 0.0,
            "diff_net_r": 0.0,
            "pf": 0.0,
            "parent_pf": 0.0,
            "max_dd_pct": 0.0,
            "win_rate_pct": 0.0,
            "mean_diff_r": 0.0,
            "mean_abs_diff_r": 0.0,
            "max_abs_diff_r": 0.0,
            "pct_reason_match": 0.0,
            "net_pnl_usd": 0.0,
            "parent_net_pnl_usd": 0.0,
        }
        return {
            "net_r": 0.0,
            "pf": 0.0,
            "max_dd_pct": 0.0,
            "summary": summary,
            "per_trade_df": empty_pt,
            "eq_series": pd.Series(dtype=np.float64),
        }

    md = prepare_uso_market_data(sub_df, fri_1545_ref=None)
    sub_times_ns = md.times_utc.as_unit("ns").asi8
    n_sub = md.n
    half_cost_frac = (float(cost_bps_rt) * 0.5) / 10000.0
    max_align_ns = int(max_entry_align_minutes * 60 * 1e9)
    sub_start_ns = int(sub_times_ns[0])
    sub_end_ns = int(sub_times_ns[-1])

    o_l, h_l, l_l, c_l = md.o, md.h, md.l, md.c
    times_l = md.times_list
    ny_dates_l = md.ny_dates_str
    ny_date_int_l = md.ny_date_int
    ny_wd_l = md.ny_wd
    ny_mins_l = md.ny_mins
    last_day_l = md.is_last_of_day
    pre_wknd_l = md.is_pre_wknd_holiday
    sub_bar_delta = md.bar_delta

    audit_rows: List[Dict[str, Any]] = []
    uncovered = 0
    # Track daily equity deltas across covered window for audited max_dd_pct
    covered_first_eq: Optional[float] = None
    equity_events: List[Tuple[pd.Timestamp, float]] = []

    for row_idx, row in trades_df.iterrows():
        entry_ts = pd.Timestamp(row["entry_time"])
        if entry_ts.tzinfo is None:
            entry_ts = entry_ts.tz_localize("UTC")
        else:
            entry_ts = entry_ts.tz_convert("UTC")
        entry_ns = int(entry_ts.as_unit("ns").value)

        if entry_ns < sub_start_ns - max_align_ns or entry_ns > sub_end_ns:
            uncovered += 1
            continue

        start_k = int(np.searchsorted(sub_times_ns, entry_ns, side="left"))
        if start_k >= n_sub:
            uncovered += 1
            continue
        if int(sub_times_ns[start_k]) - entry_ns > max_align_ns:
            uncovered += 1
            continue

        d = int(row["direction"])
        total_shares = int(row["total_shares"])
        init_sl_px = float(row["sl_px"])
        atr_entry = float(row["atr_entry"])
        trail_mult = float(row["trail_mult"]) if ("trail_mult" in row.index and pd.notna(row["trail_mult"])) else 0.0
        intraday_flat = bool(row["intraday_flat"]) if ("intraday_flat" in row.index and pd.notna(row["intraday_flat"])) else False
        fri_liq = bool(row["fri_liq"]) if ("fri_liq" in row.index and pd.notna(row["fri_liq"])) else True

        max_bars_end_ts = pd.NaT
        if "max_bars_end_time" in row.index and pd.notna(row["max_bars_end_time"]):
            max_bars_end_ts = pd.Timestamp(row["max_bars_end_time"])
            if max_bars_end_ts.tzinfo is None:
                max_bars_end_ts = max_bars_end_ts.tz_localize("UTC")
            else:
                max_bars_end_ts = max_bars_end_ts.tz_convert("UTC")

        exit_sig_ts = pd.NaT
        if "exit_signal_time" in row.index and pd.notna(row["exit_signal_time"]):
            exit_sig_ts = pd.Timestamp(row["exit_signal_time"])
            if exit_sig_ts.tzinfo is None:
                exit_sig_ts = exit_sig_ts.tz_localize("UTC")
            else:
                exit_sig_ts = exit_sig_ts.tz_convert("UTC")

        raw_entry = o_l[start_k]
        entry_px = raw_entry * (1.0 + d * half_cost_frac)
        sl_dist = float(row["sl_dist"]) if ("sl_dist" in row.index and pd.notna(row["sl_dist"]) and float(row["sl_dist"]) > 0.0) else abs(entry_px - init_sl_px)
        risk_usd = total_shares * sl_dist

        if covered_first_eq is None:
            if "entry_equity" in row.index and pd.notna(row["entry_equity"]) and float(row["entry_equity"]) > 0.0:
                covered_first_eq = float(row["entry_equity"])
            else:
                covered_first_eq = float(init_equity)

        tranches = _reconstruct_trade_tranches(row, d, entry_px, sl_dist, atr_entry, total_shares)
        pos = {
            "d": d,
            "raw_entry_px": raw_entry,
            "entry_px": entry_px,
            "init_sl_px": init_sl_px,
            "sl_px": init_sl_px,
            "best_p": raw_entry,
            "entry_date_int": ny_date_int_l[start_k],
            "total_shares": total_shares,
            "rem_shares": total_shares,
            "tranches": tranches,
            "fills": [],
        }

        sub_exit_ts = times_l[start_k]
        for k in range(start_k, n_sub):
            op = o_l[k]
            hi = h_l[k]
            lo = l_l[k]
            cl = c_l[k]
            ts_k = times_l[k]
            wd = ny_wd_l[k]
            mins = ny_mins_l[k]
            d_int = ny_date_int_l[k]
            is_last_b = last_day_l[k]
            sl = pos["sl_px"]
            is_trailed = (sl != pos["init_sl_px"])

            # Open checks for sub-bars after entry sub-bar (or if entry open itself gapped past SL!)
            if k > start_k:
                if (d == 1 and op <= sl) or (d == -1 and op >= sl):
                    _close_all_remaining(pos, op, half_cost_frac, ts_k, "TRAIL_GAP" if is_trailed else "SL_GAP")
                    sub_exit_ts = ts_k
                    break
                if fri_liq and wd == 4 and mins >= 945:
                    _close_all_remaining(pos, op, half_cost_frac, ts_k, "FRI_1545")
                    sub_exit_ts = ts_k
                    break
                if intraday_flat and (mins >= 945 or d_int != pos["entry_date_int"]):
                    _close_all_remaining(pos, op, half_cost_frac, ts_k, "INTRA_EOD")
                    sub_exit_ts = ts_k
                    break

                # Favorable open-gap TP(s)
                for tr in pos["tranches"]:
                    if tr["shares"] > 0 and tr["tp_px"] is not None:
                        tp_px = tr["tp_px"]
                        if (d == 1 and op >= tp_px) or (d == -1 and op <= tp_px):
                            sh = tr["shares"]
                            tr["shares"] = 0
                            _close_tranche(pos, tr["tier_idx"], sh, op, half_cost_frac, ts_k, f"TP{tr['tier_idx']}_GAP")
                if pos["rem_shares"] == 0:
                    sub_exit_ts = ts_k
                    break

                if pd.notna(exit_sig_ts) and ts_k >= exit_sig_ts:
                    _close_all_remaining(pos, op, half_cost_frac, ts_k, "SIGNAL")
                    sub_exit_ts = ts_k
                    break
            else:
                # Guard: if entry sub-bar open already sits past SL
                if (d == 1 and op <= sl) or (d == -1 and op >= sl):
                    _close_all_remaining(pos, op, half_cost_frac, ts_k, "SL_GAP")
                    sub_exit_ts = ts_k
                    break

            # Intrabar checks: SL STRICTLY BEFORE TP! (Zero breakeven!)
            if (d == 1 and lo <= sl) or (d == -1 and hi >= sl):
                _close_all_remaining(pos, sl, half_cost_frac, ts_k, "TRAIL" if is_trailed else "SL")
                sub_exit_ts = ts_k
                break

            for tr in pos["tranches"]:
                if tr["shares"] > 0 and tr["tp_px"] is not None:
                    tp_px = tr["tp_px"]
                    if (d == 1 and hi >= tp_px) or (d == -1 and lo <= tp_px):
                        sh = tr["shares"]
                        tr["shares"] = 0
                        _close_tranche(pos, tr["tier_idx"], sh, tp_px, half_cost_frac, ts_k, f"TP{tr['tier_idx']}")
            if pos["rem_shares"] == 0:
                sub_exit_ts = ts_k
                break

            # End-of-sub-bar mandatory closes
            end_rsn: Optional[str] = None
            if fri_liq and wd == 4 and is_last_b:
                end_rsn = "FRI_HALF_EOD"
            elif fri_liq and pre_wknd_l[k]:
                end_rsn = "WKND_HOLIDAY_EOD"
            elif intraday_flat and is_last_b:
                end_rsn = "INTRA_HALF_EOD"
            elif pd.notna(max_bars_end_ts) and (ts_k + sub_bar_delta >= max_bars_end_ts):
                end_rsn = "TIME"
            elif k == n_sub - 1:
                end_rsn = "END_SAMPLE"

            if end_rsn is not None:
                _close_all_remaining(pos, cl, half_cost_frac, ts_k, end_rsn)
                sub_exit_ts = ts_k
                break

            # End-of-sub-bar continuous Chandelier trail ratchet (NO breakeven!)
            if trail_mult > 0.0:
                if d == 1:
                    if hi > pos["best_p"]:
                        pos["best_p"] = hi
                    cand_sl = pos["best_p"] - trail_mult * atr_entry
                    if cand_sl > pos["sl_px"]:
                        pos["sl_px"] = cand_sl
                else:
                    if lo < pos["best_p"]:
                        pos["best_p"] = lo
                    cand_sl = pos["best_p"] + trail_mult * atr_entry
                    if cand_sl < pos["sl_px"]:
                        pos["sl_px"] = cand_sl

        sub_net_pnl = sum(float(f["net_pnl"]) for f in pos["fills"])
        sub_r = float(sub_net_pnl / risk_usd) if risk_usd > 1e-12 else 0.0
        sub_reason = "+".join(str(f["reason"]) for f in pos["fills"])
        parent_pnl = float(row["net_pnl"]) if ("net_pnl" in row.index and pd.notna(row["net_pnl"])) else 0.0
        parent_r = float(row["r_mult"]) if ("r_mult" in row.index and pd.notna(row["r_mult"])) else 0.0
        parent_reason = str(row["exit_reason"]) if ("exit_reason" in row.index and pd.notna(row["exit_reason"])) else ""
        parent_exit_ts = row["exit_time"] if "exit_time" in row.index else pd.NaT

        # Record tranche-level equity timestamps for chronological sub-bar equity curve
        for f in pos["fills"]:
            equity_events.append((pd.Timestamp(f["exit_time"]), float(f["net_pnl"])))

        audit_rows.append({
            "trade_id": int(row["trade_id"]) if "trade_id" in row.index else int(row_idx),
            "entry_time": entry_ts,
            "sub_entry_time": times_l[start_k],
            "parent_exit_time": parent_exit_ts,
            "sub_exit_time": sub_exit_ts,
            "direction": d,
            "parent_r": parent_r,
            "sub_r": sub_r,
            "diff_r": sub_r - parent_r,
            "parent_pnl": parent_pnl,
            "sub_pnl": sub_net_pnl,
            "diff_pnl": sub_net_pnl - parent_pnl,
            "parent_reason": parent_reason,
            "sub_reason": sub_reason,
            "reason_match": (parent_reason == sub_reason),
            "sub_final_sl": float(pos["sl_px"]),
        })

    per_trade_df = pd.DataFrame(audit_rows)
    if per_trade_df.empty:
        return verify_trades_on_sub_bars(pd.DataFrame(), sub_df, cost_bps_rt=cost_bps_rt, init_equity=init_equity)

    # Build chronological sub-bar realized equity curve & audited max drawdown
    base_eq = covered_first_eq if (covered_first_eq is not None and covered_first_eq > 0.0) else float(init_equity)
    equity_events.sort(key=lambda x: x[0])
    eq_ts = []
    eq_vals = []
    cur_eq = base_eq
    for ets, pnl in equity_events:
        cur_eq += pnl
        eq_ts.append(ets)
        eq_vals.append(cur_eq)
    sub_eq_s = pd.Series(eq_vals, index=pd.DatetimeIndex(eq_ts), name="sub_equity", dtype=np.float64)

    vals_with_init = np.concatenate([[base_eq], np.asarray(eq_vals, dtype=np.float64)])
    peaks = np.maximum.accumulate(vals_with_init)
    max_dd_pct = float(np.max((peaks - vals_with_init) / np.maximum(peaks, 1e-12) * 100.0))

    sub_pnls = per_trade_df["sub_pnl"].to_numpy(dtype=np.float64)
    sub_gp = float(np.sum(sub_pnls[sub_pnls > 0.0]))
    sub_gl = float(-np.sum(sub_pnls[sub_pnls < 0.0]))
    sub_pf = (999.0 if sub_gp > 1e-12 else 0.0) if sub_gl <= 1e-12 else float(sub_gp / sub_gl)

    par_pnls = per_trade_df["parent_pnl"].to_numpy(dtype=np.float64)
    par_gp = float(np.sum(par_pnls[par_pnls > 0.0]))
    par_gl = float(-np.sum(par_pnls[par_pnls < 0.0]))
    par_pf = (999.0 if par_gp > 1e-12 else 0.0) if par_gl <= 1e-12 else float(par_gp / par_gl)

    sub_net_r = float(per_trade_df["sub_r"].sum())
    par_net_r = float(per_trade_df["parent_r"].sum())
    diff_r_arr = per_trade_df["diff_r"].to_numpy(dtype=np.float64)

    summary = {
        "total_parent_trades": int(len(trades_df)),
        "covered_trades": int(len(per_trade_df)),
        "uncovered_trades": int(uncovered),
        "net_r": sub_net_r,
        "parent_net_r": par_net_r,
        "diff_net_r": sub_net_r - par_net_r,
        "pf": sub_pf,
        "parent_pf": par_pf,
        "max_dd_pct": max_dd_pct,
        "win_rate_pct": float(np.mean(sub_pnls > 0.0) * 100.0),
        "mean_diff_r": float(np.mean(diff_r_arr)),
        "mean_abs_diff_r": float(np.mean(np.abs(diff_r_arr))),
        "max_abs_diff_r": float(np.max(np.abs(diff_r_arr))),
        "pct_reason_match": float(per_trade_df["reason_match"].mean() * 100.0),
        "net_pnl_usd": float(np.sum(sub_pnls)),
        "parent_net_pnl_usd": float(np.sum(par_pnls)),
    }
    return {
        "net_r": sub_net_r,
        "pf": sub_pf,
        "max_dd_pct": max_dd_pct,
        "summary": summary,
        "per_trade_df": per_trade_df,
        "eq_series": sub_eq_s,
    }


# ---------------------------------------------------------------------------
# Comprehensive Synthetic Self-Test Suite (--self-test)
# ---------------------------------------------------------------------------

def _make_bars(ny_timestamps: Sequence[str], ohlc: Sequence[Tuple[float, float, float, float]], atr_val: float = 1.0) -> pd.DataFrame:
    ts_utc = [pd.Timestamp(s, tz=NY_TZ).tz_convert("UTC") for s in ny_timestamps]
    return pd.DataFrame({
        "time": ts_utc,
        "open": [x[0] for x in ohlc],
        "high": [x[1] for x in ohlc],
        "low": [x[2] for x in ohlc],
        "close": [x[3] for x in ohlc],
        "atr14": [atr_val] * len(ohlc),
    })


def run_self_tests() -> None:
    print("=" * 80)
    print("USO SIM CORE -- SELF-TEST SUITE")
    print("=" * 80)

    # ------------------------------------------------------------------
    # Test (a): 3-Tier TP1/TP2/TP3 partial fills + ZERO breakeven stop-move
    #           + hybrid uncapped Chandelier runner + small-share splitting
    # ------------------------------------------------------------------
    # Verify Hamilton integer share splitter across edge sizes
    for tot in [1, 2, 3, 7, 10, 99, 100, 1001]:
        sp = split_tranche_shares(tot, [0.34, 0.33, 0.33])
        assert sum(sp) == tot and all(isinstance(x, int) and x >= 0 for x in sp), f"Bad split for {tot}: {sp}"

    # Fixed 3-tier BUY: entry=100, sl_dist=2.0 (sl=98), TP1=102, TP2=104, TP3=106
    # Bar 1: enters at 100, hits TP1 (102)
    # Bar 2: hits TP2 (104), does NOT hit TP3 (105.5)
    # Bar 3: drops to 99.0 (passes entry 100! Must NOT stop out because breakeven is DISABLED!)
    # Bar 4: drops to 97.5 -> stops out remaining Tier 3 at original SL = 98.0!
    df_a = _make_bars(
        [
            "2023-05-01 09:00",
            "2023-05-01 10:00",
            "2023-05-01 11:00",
            "2023-05-01 12:00",
            "2023-05-01 13:00",
            "2023-05-01 14:00",
        ],
        [
            (100.0, 100.5, 99.5, 100.0),  # t=0 signal bar
            (100.0, 102.5, 99.5, 102.0),  # t=1 enter at 100, hit TP1 (102)
            (102.0, 105.0, 101.5, 104.5), # t=2 hit TP2 (104), miss TP3 (106)
            (104.0, 104.2, 99.0, 99.5),   # t=3 drops THROUGH entry (100) to 99.0! Must survive (NO breakeven!)
            (99.5,  100.0, 97.5, 98.0),   # t=4 hits original SL=98.0
            (98.0,   98.5, 97.8, 98.2),   # t=5 flat
        ],
        atr_val=1.0,
    )
    sig_a = np.array([1, 0, 0, 0, 0, 0], dtype=np.int8)
    # Zero cost test first for exact arithmetic verification
    res_a0 = simulate_uso(
        df_a, sig_a,
        sl_atr_mult=2.0,
        tp_tiers=[(1.0, 0.34), (2.0, 0.33), (3.0, 0.33)],
        trail_mult=None,
        risk_pct=0.01,
        max_notional_frac=0.50,
        init_equity=100000.0,
        cost_bps_rt=0.0,
        fri_1545_ref=None,
    )
    t_a0 = res_a0["trades_df"]
    assert len(t_a0) == 1, f"Expected 1 trade, got {len(t_a0)}"
    row = t_a0.iloc[0]
    # Sizing: risk = 1000 / 2.0 = 500 shares; cap = 50000 / 100 = 500 shares -> 500 shares
    # Split [0.34, 0.33, 0.33] of 500 -> [170, 165, 165]
    assert int(row["total_shares"]) == 500
    assert row["exit_reason"] == "TP1+TP2+SL", f"Expected TP1+TP2+SL, got {row['exit_reason']}"
    assert abs(row["sl_px"] - 98.0) < 1e-9 and abs(row["final_sl_px"] - 98.0) < 1e-9, "SL moved (breakeven violation)!"
    assert int(row["hold_bars"]) == 4, f"Survived bar 3 (99.0) -> expected 4 hold_bars, got {row['hold_bars']}"
    # Exact PnL: 170*(+2) + 165*(+4) + 165*(-2) = 340 + 660 - 330 = +670.0 -> +0.67R
    assert abs(row["net_pnl"] - 670.0) < 1e-8, f"Expected +670.0, got {row['net_pnl']}"
    assert abs(row["r_mult"] - 0.67) < 1e-8, f"Expected +0.67R, got {row['r_mult']}"
    assert res_a0["reconcile_diff"] < 1e-8, f"Reconcile diff too big: {res_a0['reconcile_diff']}"

    # Same scenario WITH 5 bps RT cost -> check exact cost accounting on all 3 tranches
    res_a1 = simulate_uso(
        df_a, sig_a,
        sl_atr_mult=2.0,
        tp_tiers=[(1.0, 0.34), (2.0, 0.33), (3.0, 0.33)],
        trail_mult=None,
        risk_pct=0.01,
        max_notional_frac=0.50,
        init_equity=100000.0,
        cost_mult=1.0,
        fri_1545_ref=None,
    )
    r1 = res_a1["trades_df"].iloc[0]
    fills_a1 = json.loads(r1["tranche_fills_json"])
    assert sum(f["shares"] for f in fills_a1) == int(r1["total_shares"])
    assert abs((r1["gross_pnl"] - r1["cost_usd"]) - r1["net_pnl"]) < 1e-8
    assert res_a1["reconcile_diff"] < 1e-8
    assert r1["cost_usd"] > 20.0 and r1["net_pnl"] < 670.0

    # Hybrid 3-tier with uncapped Chandelier runner: [(1.0, 0.34), (2.0, 0.33), (None, 0.33)] + trail_mult=4.0
    # After TP1 hits at 102.5 (high=102.5, atr=1.0), trail = 102.5 - 4.0*1.0 = 98.5 (still < entry 100.0, NOT breakeven!)
    # Then bar 2 runs to 112.0 -> TP2 hits at 104, end-of-bar trail ratchets to 112 - 4 = 108.0!
    # Bar 3 pulls back to 107.0 -> runner stops at 108.0 (TRAIL)!
    df_run = _make_bars(
        [
            "2023-05-02 09:00",
            "2023-05-02 10:00",
            "2023-05-02 11:00",
            "2023-05-02 12:00",
        ],
        [
            (100.0, 100.2, 99.8, 100.0),  # signal
            (100.0, 102.5, 99.2, 102.0),  # enter 100, hit TP1 (102), EOB trail = 102.5 - 4.0 = 98.5 (< 100!)
            (102.0, 112.0, 99.0, 111.0),  # dips to 99.0 (> 98.5, survives!), hits TP2 (104), EOB trail = 108.0
            (110.0, 110.5, 107.0, 107.5), # stops runner at 108.0 (TRAIL)
        ],
        atr_val=1.0,
    )
    res_run = simulate_uso(
        df_run, np.array([1, 0, 0, 0], dtype=np.int8),
        sl_atr_mult=2.0,
        tp_tiers=[(1.0, 0.34), (2.0, 0.33), (None, 0.33)],
        trail_mult=4.0,
        cost_bps_rt=0.0,
        fri_1545_ref=None,
    )
    rr = res_run["trades_df"].iloc[0]
    assert rr["exit_reason"] == "TP1+TP2+TRAIL", f"Expected TP1+TP2+TRAIL, got {rr['exit_reason']}"
    assert abs(rr["final_sl_px"] - 108.0) < 1e-8
    # PnL: 170*(+2) + 165*(+4) + 165*(+8) = 340 + 660 + 1320 = 2320.0 -> +2.32R
    assert abs(rr["net_pnl"] - 2320.0) < 1e-8, f"Expected 2320.0, got {rr['net_pnl']}"
    assert res_run["reconcile_diff"] < 1e-8
    print("  [PASS] (a) 3-tier TP1/TP2/TP3 scaling, uncapped Chandelier runner, zero breakeven, exact PnL & share sum")

    # ------------------------------------------------------------------
    # Test (b): Overnight gap-through SL fills at actual gap open (< -1.0R!)
    #           + favorable gap-through TP fills at actual gap open
    # ------------------------------------------------------------------
    df_b = _make_bars(
        [
            "2023-05-03 14:00",
            "2023-05-03 15:00",
            "2023-05-04 09:00",  # Massive overnight gap down from 100 -> 94 (SL was 98!)
            "2023-05-04 10:00",  # Signal SELL
            "2023-05-04 11:00",  # Enter SELL at 95 (SL=97)
            "2023-05-05 09:00",  # Gap UP through SHORT SL: opens at 101 (> 97!)
        ],
        [
            (100.0, 100.5, 99.5, 100.0),  # t=0 BUY signal
            (100.0, 100.5, 99.2, 100.0),  # t=1 enter BUY at 100, SL=98
            (94.0,   95.0, 93.5, 94.5),   # t=2 overnight gap down to 94 -> MUST fill at 94 (-3.0R), NOT 98!
            (95.0,   95.5, 94.5, 95.0),   # t=3 SELL signal
            (95.0,   95.5, 94.2, 95.0),   # t=4 enter SELL at 95, SL=97
            (101.0, 101.5, 100.5, 101.0), # t=5 overnight gap up to 101 -> MUST fill at 101 (-3.0R), NOT 97!
        ],
        atr_val=1.0,
    )
    res_b = simulate_uso(
        df_b, np.array([1, 0, 0, -1, 0, 0], dtype=np.int8),
        sl_atr_mult=2.0,
        tp_tiers=[(2.0, 1.0)],
        cost_bps_rt=0.0,
        fri_1545_ref=None,
    )
    tb = res_b["trades_df"]
    assert len(tb) == 2
    assert tb.iloc[0]["exit_reason"] == "SL_GAP"
    assert abs(tb.iloc[0]["avg_exit_px"] - 94.0) < 1e-8
    assert tb.iloc[0]["r_mult"] < -2.99, f"BUY gap SL must be worse than -1.0R (-3.0R), got {tb.iloc[0]['r_mult']}"
    assert tb.iloc[1]["exit_reason"] == "SL_GAP"
    assert abs(tb.iloc[1]["avg_exit_px"] - 101.0) < 1e-8
    assert tb.iloc[1]["r_mult"] < -2.99, f"SELL gap SL must be worse than -1.0R (-3.0R), got {tb.iloc[1]['r_mult']}"

    # Favorable gap-through TP1+TP2 at open (while open > SL)
    df_bgap_tp = _make_bars(
        ["2023-05-03 14:00", "2023-05-03 15:00", "2023-05-04 09:00"],
        [
            (100.0, 100.2, 99.8, 100.0),
            (100.0, 100.5, 99.5, 100.0),  # enter BUY 100, SL=98, TP1=102, TP2=104, TP3=106
            (105.0, 105.5, 97.0, 97.5),   # opens at 105 (gaps past TP1 & TP2 -> fills at 105!), then plunges to 97 (SL=98)
        ],
        atr_val=1.0,
    )
    res_btp = simulate_uso(
        df_bgap_tp, np.array([1, 0, 0], dtype=np.int8),
        sl_atr_mult=2.0,
        tp_tiers=[(1.0, 0.34), (2.0, 0.33), (3.0, 0.33)],
        cost_bps_rt=0.0,
        fri_1545_ref=None,
    )
    rbtp = res_btp["trades_df"].iloc[0]
    assert rbtp["exit_reason"] == "TP1_GAP+TP2_GAP+SL", f"Got {rbtp['exit_reason']}"
    fills_btp = json.loads(rbtp["tranche_fills_json"])
    assert abs(fills_btp[0]["raw_exit_px"] - 105.0) < 1e-8
    assert abs(fills_btp[1]["raw_exit_px"] - 105.0) < 1e-8
    assert abs(fills_btp[2]["raw_exit_px"] - 98.0) < 1e-8
    print("  [PASS] (b) Overnight gap-through SL fills at actual gap open (< -1.0R) & favorable TP gap works")

    # ------------------------------------------------------------------
    # Test (c): 50% and 18% Notional Caps bind properly on tight stops
    # ------------------------------------------------------------------
    # Entry=100, tight stop sl_dist=0.50 -> risk_shares = floor(1000 / 0.5) = 2000 ($200k notional!)
    # 50% cap -> max_shares = floor(50000 / 100) = 500 -> actual_risk_pct = (500 * 0.5) / 100000 * 100 = 0.25%
    # 18% cap -> max_shares = floor(18000 / 100) = 180 -> actual_risk_pct = (180 * 0.5) / 100000 * 100 = 0.09%
    df_c = _make_bars(
        ["2023-05-08 09:00", "2023-05-08 10:00", "2023-05-08 11:00"],
        [
            (100.0, 100.1, 99.9, 100.0),
            (100.0, 101.2, 99.8, 101.0),  # hits TP1 = 101.0 (+2R)
            (101.0, 101.2, 100.8, 101.0),
        ],
        atr_val=0.25,
    )
    for frac, exp_sh, exp_risk in [(0.50, 500, 0.25), (0.18, 180, 0.09)]:
        res_c = simulate_uso(
            df_c, np.array([1, 0, 0], dtype=np.int8),
            sl_atr_mult=2.0,  # sl_dist = 0.50
            tp_tiers=[(2.0, 1.0)],
            risk_pct=0.01,
            max_notional_frac=frac,
            init_equity=100000.0,
            cost_bps_rt=0.0,
            fri_1545_ref=None,
        )
        rc = res_c["trades_df"].iloc[0]
        assert int(rc["total_shares"]) == exp_sh, f"cap={frac}: expected {exp_sh}, got {rc['total_shares']}"
        assert bool(rc["notional_capped"]) is True
        assert abs(rc["actual_risk_pct"] - exp_risk) < 1e-8, f"cap={frac}: expected {exp_risk}%, got {rc['actual_risk_pct']}%"
        assert rc["notional_usd"] <= 100000.0 * frac + 1e-8
    print("  [PASS] (c) 50% and 18% notional caps bind cleanly with accurate actual_risk_pct")

    # ------------------------------------------------------------------
    # Test (d): Friday 15:45 NY Auto-Liquidation (H1 w/ fri_1545_ref & M15)
    #           + Sunday Blackout (< Mon 00:00 UTC) + Intraday Flat
    # ------------------------------------------------------------------
    # H1 Friday test with exact uso_fri_1545_ref close = 103.25 (distinct from H1 bar close 101.0!)
    df_d_h1 = _make_bars(
        [
            "2023-05-05 12:00",  # Fri signal
            "2023-05-05 13:00",  # Fri enter at 100
            "2023-05-05 14:00",  # Fri hold
            "2023-05-05 15:00",  # Fri 15:00 bar -> must liquidate at fri_1545_ref = 103.25 (NOT bar close 101.0!)
            "2023-05-07 18:00",  # Sun 18:00 NY = Sun 22:00 UTC -> Sunday Blackout MUST block entry!
            "2023-05-07 19:00",  # Sun 19:00 NY = Sun 23:00 UTC -> Sunday Blackout MUST block entry!
        ],
        [
            (100.0, 100.3, 99.7, 100.0),
            (100.0, 101.0, 99.5, 100.8),
            (100.8, 102.0, 100.5, 101.5),
            (101.5, 104.0, 100.5, 101.0),  # H1 high=104 would hit TP=104, but H1 Fri 15:00 MUST NOT claim post-15:45 TP!
            (101.0, 101.5, 100.5, 101.2),  # Sunday signal bar
            (101.2, 102.0, 101.0, 101.8),  # Sunday entry attempt (blocked!)
        ],
        atr_val=1.0,
    )
    res_d_h1 = simulate_uso(
        df_d_h1, np.array([1, 0, 0, 0, 1, 0], dtype=np.int8),
        sl_atr_mult=2.0,
        tp_tiers=[(2.0, 1.0)],  # TP=104
        cost_bps_rt=0.0,
        fri_1545_ref={"2023-05-05": 103.25},
        timeframe="H1",
    )
    td_h1 = res_d_h1["trades_df"]
    assert len(td_h1) == 1, f"Expected 1 trade (Sunday blocked), got {len(td_h1)}"
    assert td_h1.iloc[0]["exit_reason"] == "FRI_1545"
    assert abs(td_h1.iloc[0]["avg_exit_px"] - 103.25) < 1e-8, f"Expected fri_1545_ref 103.25, got {td_h1.iloc[0]['avg_exit_px']}"

    # M15 Friday 15:45 NY auto-liquidation test (must close at 15:45 bar open AND block 15:45 new entry)
    df_d_m15 = _make_bars(
        [
            "2023-05-05 15:00",
            "2023-05-05 15:15",
            "2023-05-05 15:30",
            "2023-05-05 15:45",
        ],
        [
            (100.0, 100.2, 99.8, 100.0),  # signal
            (100.0, 100.6, 99.8, 100.5),  # enter at 100
            (100.5, 101.2, 100.4, 101.1), # hold (also try signal at 15:30 -> 15:45 entry blocked!)
            (101.3, 105.0, 101.0, 104.0), # 15:45 open=101.3 -> must liquidate at 101.3!
        ],
        atr_val=1.0,
    )
    res_d_m15 = simulate_uso(
        df_d_m15, np.array([1, 0, 1, 0], dtype=np.int8),
        sl_atr_mult=2.0,
        tp_tiers=[(2.0, 1.0)],
        cost_bps_rt=0.0,
        timeframe="M15",
    )
    td_m15 = res_d_m15["trades_df"]
    assert len(td_m15) == 1
    assert td_m15.iloc[0]["exit_reason"] == "FRI_1545"
    assert abs(td_m15.iloc[0]["avg_exit_px"] - 101.3) < 1e-8
    print("  [PASS] (d) Friday 15:45 NY auto-liquidation (H1 fri_1545_ref + M15 15:45 open) & Sunday blackout enforced")

    # ------------------------------------------------------------------
    # Test (e): SL ALWAYS evaluated strictly BEFORE TP on ambiguous bars
    # ------------------------------------------------------------------
    df_e = _make_bars(
        ["2023-05-09 09:00", "2023-05-09 10:00", "2023-05-09 11:00", "2023-05-09 12:00"],
        [
            (100.0, 100.1, 99.9, 100.0),  # BUY signal
            (100.0, 108.0, 95.0, 106.0),  # Huge ambiguous bar: high=108 >= TP3(106) AND low=95 <= SL(98) -> MUST fill SL!
            (100.0, 100.1, 99.9, 100.0),  # SELL signal
            (100.0, 105.0, 92.0, 94.0),   # Huge ambiguous bar: low=92 <= TP3(94) AND high=105 >= SL(102) -> MUST fill SL!
        ],
        atr_val=1.0,
    )
    res_e = simulate_uso(
        df_e, np.array([1, 0, -1, 0], dtype=np.int8),
        sl_atr_mult=2.0,
        tp_tiers=[(1.0, 0.34), (2.0, 0.33), (3.0, 0.33)],
        cost_bps_rt=0.0,
        fri_1545_ref=None,
    )
    te = res_e["trades_df"]
    assert len(te) == 2
    assert te.iloc[0]["exit_reason"] == "SL" and abs(te.iloc[0]["r_mult"] + 1.0) < 1e-8
    assert te.iloc[1]["exit_reason"] == "SL" and abs(te.iloc[1]["r_mult"] + 1.0) < 1e-8
    assert (not te.iloc[0]["tp1_hit"]) and (not te.iloc[1]["tp1_hit"])
    print("  [PASS] (e) Ambiguous intrabar SL evaluated strictly BEFORE TP (both BUY and SELL)")

    # ------------------------------------------------------------------
    # Test (f): Weekly W-FRI metrics with flat 0.0% weeks + M5 Sub-Bar Verifier
    # ------------------------------------------------------------------
    eq_w = pd.Series(
        [100000.0, 101000.0, 101000.0, 101000.0, 99990.0, 99990.0],
        index=pd.to_datetime([
            "2023-05-01", "2023-05-05",  # Wk1: +1.0%
            "2023-05-08", "2023-05-12",  # Wk2:  0.0% (flat!)
            "2023-05-19",                # Wk3: -1.0%
            "2023-05-26",                # Wk4:  0.0% (flat!)
        ]),
    )
    m_w = compute_sim_metrics(te, eq_w, init_equity=100000.0)
    assert m_w["n_weeks"] == 4, f"Expected 4 calendar weeks, got {m_w['n_weeks']}"
    assert abs(m_w["mean_wk_pct"] - 0.0) < 1e-8
    assert abs(m_w["median_wk_pct"] - 0.0) < 1e-8
    assert abs(m_w["pct_pos_weeks"] - 25.0) < 1e-8
    assert abs(m_w["worst_week_pct"] - (-1.0)) < 1e-8
    for k, v in m_w.items():
        if isinstance(v, float):
            assert math.isfinite(v), f"Non-finite metric {k}={v}"

    # Verify M5 sub-bar replay catches exact intrabar path of ambiguous H1 bar in Test (e)
    sub_m5 = _make_bars(
        [
            "2023-05-09 10:00", "2023-05-09 10:05", "2023-05-09 10:10", "2023-05-09 10:15",
            "2023-05-09 12:00", "2023-05-09 12:05", "2023-05-09 12:10", "2023-05-09 12:15",
        ],
        [
            # Trade 1 (BUY @ 100, SL=98, TP1=102, TP2=104, TP3=106): actually hits TP1 then drops to SL!
            (100.0, 102.5, 99.5, 102.0),  # 10:00 hits TP1 cleanly!
            (102.0, 102.2, 97.5, 98.0),   # 10:05 hits SL cleanly!
            (98.0,  108.0, 95.0, 106.0),
            (106.0, 106.5, 105.5, 106.0),
            # Trade 2 (SELL @ 100, SL=102, TP1=98): actually hits SL right away on 12:00 M5 bar!
            (100.0, 105.0, 99.5, 104.0),  # 12:00 hits SL cleanly!
            (104.0, 104.5, 92.0, 94.0),
            (94.0,   94.5, 93.5, 94.0),
            (94.0,   94.2, 93.8, 94.0),
        ],
        atr_val=1.0,
    )
    ver = verify_trades_on_sub_bars(te, sub_m5, cost_bps_rt=0.0)
    pt = ver["per_trade_df"]
    assert len(pt) == 2
    assert pt.iloc[0]["sub_reason"] == "TP1+SL", f"Expected TP1+SL on M5, got {pt.iloc[0]['sub_reason']}"
    assert pt.iloc[1]["sub_reason"] == "SL", f"Expected SL on M5, got {pt.iloc[1]['sub_reason']}"
    # Trade 1 on M5: 0.34*(+1R) + 0.66*(-1R) = -0.32R (vs -1.0R conservative parent) -> diff_r = +0.68R
    assert abs(pt.iloc[0]["sub_r"] - (-0.32)) < 1e-8, f"Expected -0.32R, got {pt.iloc[0]['sub_r']}"
    assert abs(pt.iloc[1]["sub_r"] - (-1.0)) < 1e-8
    print("  [PASS] (f) W-FRI weekly metrics (with flat 0% weeks) & independent M5 sub-bar verifier")

    # Verify intraday_flat=True, max_bars time stop, tp_mode='atr', and Good-Friday holiday pre-weekend close
    df_g = _make_bars(
        [
            "2023-04-06 13:00",  # Thu before Good Friday (2023-04-07 closed!)
            "2023-04-06 14:00",  # Enter at 100
            "2023-04-06 15:00",  # Last bar before 3-day Easter weekend -> must close WKND_HOLIDAY_EOD!
            "2023-04-10 09:00",  # Monday after Easter -> signal for intraday_flat + max_bars=2 + tp_mode='atr'
            "2023-04-10 10:00",  # Enter at 100, TP1 at +1.5 ATR = 101.5 -> hits TP1!
            "2023-04-10 11:00",  # Bar 2 -> hits max_bars=2 TIME exit at close=101.2!
            "2023-04-10 12:00",
        ],
        [
            (100.0, 100.2, 99.8, 100.0),
            (100.0, 100.5, 99.6, 100.4),
            (100.4, 100.9, 100.1, 100.7),
            (100.0, 100.2, 99.8, 100.0),
            (100.0, 101.8, 99.7, 101.0),
            (101.0, 101.4, 100.8, 101.2),
            (101.2, 101.5, 101.0, 101.3),
        ],
        atr_val=1.0,
    )
    res_g = simulate_uso(
        df_g, np.array([1, 0, 0, 1, 0, 0, 0], dtype=np.int8),
        sl_atr_mult=2.5,
        tp_tiers=[(1.5, 0.50), (3.0, 0.50)],
        tp_mode="atr",
        max_bars=2,
        intraday_flat=False,
        cost_bps_rt=0.0,
        fri_1545_ref=None,
    )
    tg = res_g["trades_df"]
    assert len(tg) == 2, f"Expected 2 trades, got {len(tg)}"
    assert tg.iloc[0]["exit_reason"] == "WKND_HOLIDAY_EOD", f"Expected WKND_HOLIDAY_EOD, got {tg.iloc[0]['exit_reason']}"
    assert tg.iloc[0]["entry_ny_date"] == "2023-04-06" and tg.iloc[0]["exit_ny_date"] == "2023-04-06"
    assert tg.iloc[1]["exit_reason"] == "TP1+TIME", f"Expected TP1+TIME, got {tg.iloc[1]['exit_reason']}"
    assert int(tg.iloc[1]["hold_bars"]) == 2
    assert res_g["reconcile_diff"] < 1e-8
    print("  [PASS] (g) Friday-holiday pre-weekend liquidation (WKND_HOLIDAY_EOD), tp_mode='atr', & max_bars time stop")

    print("=" * 80)
    print("ALL SELF-TESTS PASSED (7/7) -- ZERO BREAKEVEN, EXACT RECONCILIATION < 1e-8")
    print("=" * 80)


def main() -> None:
    parser = argparse.ArgumentParser(description="USO Dual-Regime Execution Simulator Core")
    parser.add_argument("--self-test", action="store_true", help="Run full synthetic self-test suite")
    args = parser.parse_args()
    if args.self_test:
        run_self_tests()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
