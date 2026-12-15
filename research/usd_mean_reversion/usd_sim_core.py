r"""
USD Mean-Reversion High-Fidelity FX Execution & Multi-Pair Portfolio Core
=========================================================================
Iron-tight, zero-lookahead FX execution simulator & shared $100,000 multi-pair
portfolio engine for {EURUSD, GBPUSD, AUDUSD, USDCAD}.

Verified MT5 Contract Specifications (`pt = 1e-5`, `1 pip = 1e-4`, `1 lot = 100,000`):
  - EURUSD : 1x=0.7p, 2x=1.4p, 3x=2.1p | swap_long_pts=-0.7,  swap_short_pts=-1.0  (Long = Short USD)
  - GBPUSD : 1x=0.9p, 2x=1.8p, 3x=2.7p | swap_long_pts=-0.2,  swap_short_pts=-2.2  (Long = Short USD)
  - AUDUSD : 1x=0.8p, 2x=1.6p, 3x=2.4p | swap_long_pts=+6.3,  swap_short_pts=-14.8 (Long = Short USD)
  - USDCAD : 1x=0.8p, 2x=1.6p, 3x=2.4p | swap_long_pts=-0.8,  swap_short_pts=-0.4  (Long = Long USD)
  - Triple rollover (`3x`) applied on Wednesday (`utc_wd == 2`) at `21:00 UTC`.

Execution & Permanent Governance Contract (GEMINI.md):
  1. Signal on bar `t` close enters strictly at bar `t+1` open (`+/- half_cost_pips * pip_size`).
  2. Worst-case intrabar tie-break: SL ALWAYS evaluated strictly BEFORE TP if both touched in `[low, high]`.
     Gap-through SL at bar open fills at actual gap `open`, never artificially at `sl_px`.
  3. Multi-tier TP (`1R/2R/3R` or uncapped Runner), `trail_mult * atr_entry` Chandelier trail,
     `max_bars`, and `intraday_flat_utc` (e.g., `20` to flatten before `21:00 UTC` rollover -> 0 swap).
  4. ZERO Breakeven Jumps: `final_sl_px` NEVER moves to entry on TP1/TP2.
  5. Global Sunday Reopen Blackout (`< Mon 00:00:00 UTC`), Mon-Thu `21:00-22:00 UTC` rollover block,
     and Mandatory Friday `15:45 America/New_York` Auto-Liquidation using exact `fri_1545_ref` open prices
     (`0` weekend crossings asserted).
  6. Shared $100,000 multi-pair portfolio simulator enforcing Net-USD Exposure Cap
     `max_same_side_usd_legs = 2`, exact equity reconciliation (`reconcile_diff < 1e-5`),
     daily NY EOD MTM equity curve, Pre-2020 (`< 2020-05-01`) / Post-2020 split,
     and independent M5 sub-bar fill parity replayer (`verify_trades_on_sub_bars`).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "usd_mean_reversion"
DEFAULT_FRI_REF_PATH = DEFAULT_DATA_DIR / "fri_1545_ref.parquet"

NY_TZ = ZoneInfo("America/New_York")
UTC_TZ = ZoneInfo("UTC")

PT = 1e-5
PIP_SIZE = 10.0 * PT  # 1e-4
CONTRACT_SIZE = 100_000.0
PAIRS_4: Tuple[str, ...] = ("EURUSD", "GBPUSD", "AUDUSD", "USDCAD")
PRE_POST_2020_SPLIT = "2020-05-01"

PAIR_SPECS: Dict[str, Dict[str, Any]] = {
    "EURUSD": {
        "pt": PT,
        "pip_size": PIP_SIZE,
        "pip_mult": 10000.0,
        "contract_size": CONTRACT_SIZE,
        "quote_ccy": "USD",
        "usd_sign_when_long": -1,
        "cost_1x_pips": 0.7,
        "cost_2x_pips": 1.4,
        "cost_3x_pips": 2.1,
        "swap_long_pts": -0.7,
        "swap_short_pts": -1.0,
    },
    "GBPUSD": {
        "pt": PT,
        "pip_size": PIP_SIZE,
        "pip_mult": 10000.0,
        "contract_size": CONTRACT_SIZE,
        "quote_ccy": "USD",
        "usd_sign_when_long": -1,
        "cost_1x_pips": 0.9,
        "cost_2x_pips": 1.8,
        "cost_3x_pips": 2.7,
        "swap_long_pts": -0.2,
        "swap_short_pts": -2.2,
    },
    "AUDUSD": {
        "pt": PT,
        "pip_size": PIP_SIZE,
        "pip_mult": 10000.0,
        "contract_size": CONTRACT_SIZE,
        "quote_ccy": "USD",
        "usd_sign_when_long": -1,
        "cost_1x_pips": 0.8,
        "cost_2x_pips": 1.6,
        "cost_3x_pips": 2.4,
        "swap_long_pts": 6.3,
        "swap_short_pts": -14.8,
    },
    "USDCAD": {
        "pt": PT,
        "pip_size": PIP_SIZE,
        "pip_mult": 10000.0,
        "contract_size": CONTRACT_SIZE,
        "quote_ccy": "CAD",
        "usd_sign_when_long": +1,
        "cost_1x_pips": 0.8,
        "cost_2x_pips": 1.6,
        "cost_3x_pips": 2.4,
        "swap_long_pts": -0.8,
        "swap_short_pts": -0.4,
    },
}


# ---------------------------------------------------------------------------
# Helpers: Pair Specs, Timeframe, ATR, Friday Ref, Tier Parsing, Unit Split
# ---------------------------------------------------------------------------

def get_pair_spec(symbol: str) -> Dict[str, Any]:
    sym = str(symbol).upper().strip()
    if sym not in PAIR_SPECS:
        raise ValueError(f"Unsupported FX symbol {symbol!r}; expected one of {PAIRS_4}")
    return PAIR_SPECS[sym]


def usd_leg_side(symbol: str, direction: int) -> int:
    """Returns +1 if trade is Long USD, -1 if trade is Short USD."""
    spec = get_pair_spec(symbol)
    d = 1 if int(direction) > 0 else -1
    return d * int(spec["usd_sign_when_long"])


def infer_timeframe(times: pd.DatetimeIndex) -> Tuple[str, pd.Timedelta]:
    """Infers bar timeframe ('D1', 'H4', 'H1', 'M15', 'M5', 'M1') from median positive spacing."""
    if len(times) < 2:
        return "H1", pd.Timedelta(hours=1)
    diffs = np.diff(times.as_unit("ns").asi8)
    pos = diffs[diffs > 0]
    if len(pos) == 0:
        return "H1", pd.Timedelta(hours=1)
    intra = pos[pos < int(6 * 3600 * 1e9)]
    med_ns = float(np.median(intra if len(intra) > 0 else pos))
    med_min = med_ns / (60.0 * 1e9)
    if med_min >= 300.0:
        return "D1", pd.Timedelta(days=1)
    if med_min >= 180.0:
        return "H4", pd.Timedelta(hours=4)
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
        "H4": pd.Timedelta(hours=4),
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
    return pd.Series(tr).rolling(int(period), min_periods=1).mean().to_numpy(dtype=np.float64)


def load_fri_1545_ref(
    ref: Optional[Union[Dict[str, Any], pd.DataFrame, str, Path]] = "auto",
    symbol: Optional[str] = None,
) -> Dict[str, float]:
    """
    Loads Friday 15:45 NY open lookup (`ny_date -> price`) for a symbol on H1/H4.
    Supports:
      - dict `{ny_date: px}` OR nested `{symbol: {ny_date: px}}`
      - DataFrame/parquet with `(symbol, ny_date, fri_1545_open|open|px)`
      - DataFrame/parquet with `(ny_date, fri_1545_open|open|{SYM}_open|{SYM})`
      - `'auto'` -> reads `data/usd_mean_reversion/fri_1545_ref.parquet` if present
      - `None` -> empty dict
    """
    if ref is None:
        return {}
    sym_u = symbol.upper() if symbol is not None else None

    if isinstance(ref, dict):
        if sym_u and sym_u in ref and isinstance(ref[sym_u], dict):
            return {
                str(k): float(v)
                for k, v in ref[sym_u].items()
                if v is not None and math.isfinite(float(v)) and float(v) > 0.0
            }
        # Flat {ny_date: px}
        out: Dict[str, float] = {}
        for k, v in ref.items():
            if not isinstance(v, dict) and v is not None and math.isfinite(float(v)) and float(v) > 0.0:
                out[str(k)] = float(v)
        return out

    if isinstance(ref, pd.DataFrame):
        rdf = ref
    else:
        p = DEFAULT_FRI_REF_PATH if str(ref) == "auto" else Path(ref)
        if not p.exists():
            return {}
        rdf = pd.read_parquet(p)

    if rdf.empty:
        return {}

    work = rdf
    if "symbol" in work.columns and sym_u is not None:
        work = work[work["symbol"].astype(str).str.upper() == sym_u]
        if work.empty:
            return {}

    if "ny_date" not in work.columns:
        if "date" in work.columns:
            work = work.rename(columns={"date": "ny_date"})
        else:
            raise ValueError("fri_1545_ref must contain 'ny_date' column.")

    cand_cols: List[str] = []
    if sym_u is not None:
        cand_cols.extend([
            f"{sym_u}_open",
            f"{sym_u.lower()}_open",
            f"{sym_u}_1545_open",
            sym_u,
            sym_u.lower(),
        ])
    cand_cols.extend(["fri_1545_open", "open_1545", "open", "px", "price", "fri_1545_close"])
    use_col = next((c for c in cand_cols if c in work.columns), None)
    if use_col is None:
        raise ValueError(f"fri_1545_ref missing price column; available={list(work.columns)}")

    out = {}
    for d_str, px in zip(
        work["ny_date"].astype(str).tolist(),
        pd.to_numeric(work[use_col], errors="coerce").to_numpy(dtype=np.float64).tolist(),
    ):
        if math.isfinite(px) and px > 0.0:
            out[d_str] = float(px)
    return out


def split_tranche_counts(total_count: int, weights: Sequence[float]) -> List[int]:
    """
    Splits integer `total_count` (e.g., 0.01-lot steps) across tranche `weights`
    using the Largest Remainder (Hamilton) method so allocations sum strictly to `total_count`.
    """
    n = int(total_count)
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
        order = sorted(range(k), key=lambda i: (-(quotas[i] - floors[i]), i))
        for idx in order[:rem]:
            floors[idx] += 1
    assert sum(floors) == n, f"Tranche split mismatch: {sum(floors)} != {n}"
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


def _fx_cad_to_usd(amount_cad: float, conv_px: float, quote_ccy: str) -> float:
    if quote_ccy == "USD":
        return amount_cad
    return amount_cad / max(conv_px, 1e-12)


# ---------------------------------------------------------------------------
# Pre-Parsed FX Market Data Container
# ---------------------------------------------------------------------------

@dataclass
class FXMarketData:
    """Pre-parsed, list-backed FX OHLC + UTC/NY calendar cache for fast sweeps."""
    symbol: str
    spec: Dict[str, Any]
    n: int
    timeframe: str
    bar_delta: pd.Timedelta
    is_h1_or_coarser: bool
    times_utc: pd.DatetimeIndex
    times_ns: np.ndarray
    times_list: List[pd.Timestamp]
    o: List[float]
    h: List[float]
    l: List[float]
    c: List[float]
    atr_default: List[float]
    utc_date_int: List[int]
    utc_wd: List[int]
    utc_hr: List[int]
    utc_mins: List[int]
    ny_dates_str: List[str]
    ny_date_int: List[int]
    ny_wd: List[int]
    ny_hr: List[int]
    ny_mins: List[int]
    is_last_of_ny_day: List[bool]
    is_fri_liq: List[bool]
    is_pre_wknd_holiday: List[bool]
    fri_ref_px: List[float]
    df_cols: Dict[str, np.ndarray]


def prepare_fx_market_data(
    df: pd.DataFrame,
    symbol: str,
    *,
    timeframe: Optional[str] = None,
    atr_col: Optional[str] = None,
    atr_period: int = 14,
    fri_1545_ref: Optional[Union[Dict[str, Any], pd.DataFrame, str, Path]] = "auto",
) -> FXMarketData:
    """Pre-extracts OHLC, ATR, UTC/NY session & rollover calendar, and Friday 15:45 NY open refs."""
    spec = get_pair_spec(symbol)
    sym_u = str(symbol).upper().strip()

    required = {"time", "open", "high", "low", "close"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input DataFrame missing required columns: {sorted(missing)}")

    work = df.reset_index(drop=True)
    times_utc = pd.DatetimeIndex(pd.to_datetime(work["time"], utc=True)).as_unit("ns")
    if not times_utc.is_monotonic_increasing:
        raise ValueError(f"{sym_u}: Input DataFrame 'time' must be sorted ascending.")
    if times_utc.has_duplicates:
        raise ValueError(f"{sym_u}: Input DataFrame 'time' must not contain duplicates.")

    n = len(work)
    if timeframe is None:
        tf, bar_delta = infer_timeframe(times_utc)
    else:
        tf = timeframe.upper()
        bar_delta = timeframe_to_timedelta(tf)
    is_h1_or_coarser = tf in ("H1", "H4", "D1")

    utc_dates_str = times_utc.strftime("%Y-%m-%d").tolist()
    utc_date_int = [int(d.replace("-", "")) for d in utc_dates_str]
    utc_wd = times_utc.weekday.to_numpy(dtype=np.int32).tolist()
    utc_hr = times_utc.hour.to_numpy(dtype=np.int32).tolist()
    utc_min = times_utc.minute.to_numpy(dtype=np.int32).tolist()
    utc_mins = [hr * 60 + mn for hr, mn in zip(utc_hr, utc_min)]

    ny_idx = times_utc.tz_convert(NY_TZ)
    ny_dates_str = ny_idx.strftime("%Y-%m-%d").tolist()
    ny_date_int = [int(d.replace("-", "")) for d in ny_dates_str]
    ny_wd = ny_idx.weekday.to_numpy(dtype=np.int32).tolist()
    ny_hr = ny_idx.hour.to_numpy(dtype=np.int32).tolist()
    ny_min = ny_idx.minute.to_numpy(dtype=np.int32).tolist()
    ny_mins = [hr * 60 + mn for hr, mn in zip(ny_hr, ny_min)]

    is_last_of_ny_day = [False] * n
    for i in range(n):
        if i == n - 1 or ny_date_int[i + 1] != ny_date_int[i]:
            is_last_of_ny_day[i] = True

    iso_cal = ny_idx.isocalendar()
    iso_wk_key = list(zip(
        iso_cal.year.to_numpy(dtype=np.int32).tolist(),
        iso_cal.week.to_numpy(dtype=np.int32).tolist(),
    ))
    is_pre_wknd_holiday = [False] * n
    for i in range(n - 1):
        if is_last_of_ny_day[i] and ny_wd[i] < 4 and iso_wk_key[i + 1] != iso_wk_key[i]:
            is_pre_wknd_holiday[i] = True

    if is_h1_or_coarser:
        is_fri_liq = [(wd == 4 and hr >= 15) for wd, hr in zip(ny_wd, ny_hr)]
    else:
        is_fri_liq = [(wd == 4 and mins >= 945) for wd, mins in zip(ny_wd, ny_mins)]

    fri_map = load_fri_1545_ref(fri_1545_ref, symbol=sym_u) if is_h1_or_coarser else {}
    fri_ref_px = [fri_map.get(d, float("nan")) for d in ny_dates_str]

    if atr_col is not None and atr_col in work.columns:
        atr_vals = work[atr_col].to_numpy(dtype=np.float64)
    elif "atr14" in work.columns and atr_col is None:
        atr_vals = work["atr14"].to_numpy(dtype=np.float64)
    elif "atr_14" in work.columns and atr_col is None:
        atr_vals = work["atr_14"].to_numpy(dtype=np.float64)
    else:
        atr_vals = compute_atr(work, period=atr_period)

    df_cols: Dict[str, np.ndarray] = {}
    for col_name in work.columns:
        if "atr" in str(col_name).lower():
            try:
                df_cols[str(col_name)] = work[col_name].to_numpy(dtype=np.float64)
            except Exception:
                pass

    return FXMarketData(
        symbol=sym_u,
        spec=spec,
        n=n,
        timeframe=tf,
        bar_delta=bar_delta,
        is_h1_or_coarser=is_h1_or_coarser,
        times_utc=times_utc,
        times_ns=times_utc.asi8.astype(np.int64),
        times_list=times_utc.tolist(),
        o=work["open"].to_numpy(dtype=np.float64).tolist(),
        h=work["high"].to_numpy(dtype=np.float64).tolist(),
        l=work["low"].to_numpy(dtype=np.float64).tolist(),
        c=work["close"].to_numpy(dtype=np.float64).tolist(),
        atr_default=atr_vals.tolist(),
        utc_date_int=utc_date_int,
        utc_wd=utc_wd,
        utc_hr=utc_hr,
        utc_mins=utc_mins,
        ny_dates_str=ny_dates_str,
        ny_date_int=ny_date_int,
        ny_wd=ny_wd,
        ny_hr=ny_hr,
        ny_mins=ny_mins,
        is_last_of_ny_day=is_last_of_ny_day,
        is_fri_liq=is_fri_liq,
        is_pre_wknd_holiday=is_pre_wknd_holiday,
        fri_ref_px=fri_ref_px,
        df_cols=df_cols,
    )


# ---------------------------------------------------------------------------
# Trade Ledger & Rollover Swap Accounting
# ---------------------------------------------------------------------------

TRADE_COLUMNS = [
    "trade_id",
    "symbol",
    "usd_side",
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
    "intraday_flat_utc",
    "max_bars_end_time",
    "exit_signal_time",
    "entry_equity",
    "lots",
    "total_units",
    "notional_usd",
    "risk_usd",
    "target_risk_usd",
    "actual_risk_pct",
    "gross_pnl",
    "cost_usd",
    "swap_usd",
    "roll_nights",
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

ROLL_NS_DAY = int(86400 * 1_000_000_000)
ROLL_NS_21H = int(21 * 3600 * 1_000_000_000)


def _rollover_mult_on_bar(
    pos: Dict[str, Any],
    ts_ns: int,
    prev_ts_ns: int,
    utc_wd: int,
) -> int:
    """
    Computes exact rollover night multiplier crossed when entering bar at `ts_ns`
    (with previous market bar at `prev_ts_ns`).
    Rollover instant is `21:00:00 UTC` on Mon-Thu (`utc_wd in {0, 1, 2, 3}`).
    Wednesday (`utc_wd == 2`) incurs 3x swap; Mon/Tue/Thu incur 1x swap.
    Only charged if `pos['entry_time_ns'] < roll_ts_ns <= ts_ns` and not already charged.
    """
    entry_ns = int(pos["entry_time_ns"])
    last_charged = int(pos["last_roll_ts_ns"])
    total_mult = 0

    # Fast check for normal contiguous day: check today's 21:00 UTC and yesterday's 21:00 UTC
    day_start_ns = (ts_ns // ROLL_NS_DAY) * ROLL_NS_DAY
    # Check up to 2 days back in case bar skipped across 21:00 UTC
    for back in (1, 0):
        cand_day_ns = day_start_ns - back * ROLL_NS_DAY
        roll_ns = cand_day_ns + ROLL_NS_21H
        if roll_ns > ts_ns:
            continue
        if roll_ns <= entry_ns or roll_ns <= last_charged or roll_ns <= prev_ts_ns:
            continue
        # Day-of-week of cand_day_ns (1970-01-01 was Thursday = 3)
        days_since_epoch = cand_day_ns // ROLL_NS_DAY
        wd = int((days_since_epoch + 3) % 7)
        if wd in (0, 1, 2, 3):
            total_mult += 3 if wd == 2 else 1
            pos["last_roll_ts_ns"] = roll_ns
    return total_mult


def _apply_rollover_swap(
    pos: Dict[str, Any],
    ts_ns: int,
    prev_ts_ns: int,
    utc_wd: int,
    roll_px: float,
    swap_mult: float,
) -> float:
    """Applies 21:00 UTC MT5 swap to remaining open units of `pos`; returns USD swap delta."""
    if pos["rem_units"] <= 0:
        return 0.0
    mult = _rollover_mult_on_bar(pos, ts_ns, prev_ts_ns, utc_wd)
    if mult <= 0:
        return 0.0
    pos["roll_nights"] += mult
    if swap_mult == 0.0:
        return 0.0
    spec = pos["spec"]
    sw_pts = float(spec["swap_long_pts"] if pos["d"] == 1 else spec["swap_short_pts"])
    sw_cad = float(pos["rem_units"]) * (sw_pts * float(spec["pt"])) * float(mult) * float(swap_mult)
    sw_usd = _fx_cad_to_usd(sw_cad, roll_px, spec["quote_ccy"])
    pos["swap_usd"] += sw_usd
    return sw_usd


def _close_tranche(
    pos: Dict[str, Any],
    tier_idx: int,
    units: int,
    raw_exit_px: float,
    half_cost_px: float,
    exit_time: pd.Timestamp,
    reason: str,
) -> float:
    """Executes exit for `units` of `pos` at `raw_exit_px` with exact half-cost & FX conversion."""
    d = pos["d"]
    spec = pos["spec"]
    quote_ccy = spec["quote_ccy"]
    raw_entry = pos["raw_entry_px"]
    entry_px = pos["entry_px"]
    exit_px = raw_exit_px - d * half_cost_px

    gross_cad = d * float(units) * (raw_exit_px - raw_entry)
    cost_cad = 2.0 * float(units) * half_cost_px
    net_cad = d * float(units) * (exit_px - entry_px)

    gross_usd = _fx_cad_to_usd(gross_cad, raw_exit_px, quote_ccy)
    cost_usd = _fx_cad_to_usd(cost_cad, raw_exit_px, quote_ccy)
    net_usd = _fx_cad_to_usd(net_cad, raw_exit_px, quote_ccy)

    pos["rem_units"] -= int(units)
    pos["fills"].append({
        "tier_idx": int(tier_idx),
        "units": int(units),
        "raw_exit_px": float(raw_exit_px),
        "exit_px": float(exit_px),
        "exit_time": exit_time.isoformat(),
        "reason": str(reason),
        "gross_pnl": float(gross_usd),
        "cost_usd": float(cost_usd),
        "net_price_pnl": float(net_usd),
    })
    return net_usd


def _close_all_remaining(
    pos: Dict[str, Any],
    raw_exit_px: float,
    half_cost_px: float,
    exit_time: pd.Timestamp,
    reason: str,
) -> float:
    """Closes all remaining open units across active tranches in a single liquidation fill."""
    rem = int(pos["rem_units"])
    if rem <= 0:
        return 0.0
    first_tier = 0
    for tr in pos["tranches"]:
        if tr["units"] > 0:
            if first_tier == 0:
                first_tier = tr["tier_idx"]
            tr["units"] = 0
    return _close_tranche(pos, first_tier, rem, raw_exit_px, half_cost_px, exit_time, reason)


def _finalize_trade_record(
    pos: Dict[str, Any],
    exit_time: pd.Timestamp,
    exit_ny_date: str,
) -> Dict[str, Any]:
    """Finalizes a fully closed FX position into a reconciled trade ledger row."""
    fills = pos["fills"]
    tot_u = int(pos["total_units"])
    filled_u = sum(int(f["units"]) for f in fills)
    assert filled_u == tot_u, f"Unit conservation violated: {filled_u} != {tot_u}"

    gross_pnl = sum(float(f["gross_pnl"]) for f in fills)
    cost_usd = sum(float(f["cost_usd"]) for f in fills)
    net_price_pnl = sum(float(f["net_price_pnl"]) for f in fills)
    swap_usd = float(pos["swap_usd"])
    net_pnl = net_price_pnl + swap_usd
    avg_exit_px = sum(int(f["units"]) * float(f["exit_px"]) for f in fills) / float(tot_u)

    reasons = [str(f["reason"]) for f in fills]
    exit_reason = "+".join(reasons)
    tp_hit_set = {int(f["tier_idx"]) for f in fills if str(f["reason"]).startswith("TP")}

    risk_usd = float(pos["risk_usd"])
    target_risk_usd = float(pos["target_risk_usd"])

    return {
        "trade_id": int(pos["trade_id"]),
        "symbol": str(pos["symbol"]),
        "usd_side": int(pos["usd_side"]),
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
        "intraday_flat_utc": pos["intraday_flat_utc"],
        "max_bars_end_time": pos["max_bars_end_time"],
        "exit_signal_time": pos["exit_signal_time"],
        "entry_equity": float(pos["entry_equity"]),
        "lots": float(tot_u / CONTRACT_SIZE),
        "total_units": tot_u,
        "notional_usd": float(pos["notional_usd"]),
        "risk_usd": risk_usd,
        "target_risk_usd": target_risk_usd,
        "actual_risk_pct": float(pos["actual_risk_pct"]),
        "gross_pnl": float(gross_pnl),
        "cost_usd": float(cost_usd),
        "swap_usd": swap_usd,
        "roll_nights": int(pos["roll_nights"]),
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


def _compute_fx_position_units(
    spec: Dict[str, Any],
    equity: float,
    risk_pct: float,
    sl_dist: float,
    entry_px: float,
    step_units: int,
    max_notional_frac: Optional[float],
) -> Tuple[int, int, float, float]:
    """Computes risk-budget FX units rounded down to `step_units` (`0.01` lot = 1000 units)."""
    quote_ccy = spec["quote_ccy"]
    # Risk per 1 base unit in USD
    risk_per_unit_usd = sl_dist if quote_ccy == "USD" else (sl_dist / max(entry_px, 1e-12))
    target_risk_usd = equity * risk_pct
    raw_units = target_risk_usd / max(risk_per_unit_usd, 1e-12)

    if max_notional_frac is not None and max_notional_frac > 0.0:
        notional_per_unit_usd = entry_px if quote_ccy == "USD" else 1.0
        cap_units = (equity * max_notional_frac) / max(notional_per_unit_usd, 1e-12)
        raw_units = min(raw_units, cap_units)

    n_steps = int(math.floor(raw_units / float(step_units)))
    if n_steps < 1:
        return 0, 0, 0.0, target_risk_usd
    tot_units = n_steps * step_units
    risk_usd = float(tot_units) * risk_per_unit_usd
    notional_usd = float(tot_units) * (entry_px if quote_ccy == "USD" else 1.0)
    return n_steps, tot_units, risk_usd, notional_usd


# ---------------------------------------------------------------------------
# Performance Metrics + Pre/Post-2020 Split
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
    return pd.Series(s.to_numpy(dtype=np.float64), index=idx).groupby(level=0).last().sort_index()


def equity_to_daily_returns(eq_series: pd.Series, init_equity: float = 100000.0) -> pd.Series:
    """Converts daily NY EOD equity series into simple daily returns anchored at `init_equity`."""
    daily_eq = _to_daily_equity(eq_series)
    if len(daily_eq) == 0:
        return pd.Series(dtype=np.float64, name="daily_ret")
    anchor_day = daily_eq.index[0] - pd.Timedelta(days=1)
    daily_anchored = pd.concat([pd.Series([float(init_equity)], index=[anchor_day]), daily_eq])
    rets = daily_anchored.pct_change().dropna().astype(np.float64)
    rets.name = "daily_ret"
    return rets


def compute_fx_metrics(
    trades_df: pd.DataFrame,
    eq_series: pd.Series,
    init_equity: float = 100000.0,
) -> Dict[str, Any]:
    """
    Computes comprehensive FX simulation metrics with ISO calendar weekly (`W-FRI`)
    returns over the full span (including flat weeks as 0.0%). Guaranteed finite JSON values.
    """
    init_eq = float(init_equity)
    n_trades = int(len(trades_df)) if trades_df is not None else 0

    if n_trades > 0:
        net_pnls = trades_df["net_pnl"].to_numpy(dtype=np.float64)
        win_rate_pct = float(np.mean(net_pnls > 0.0) * 100.0)
        gross_profit = float(np.sum(net_pnls[net_pnls > 0.0]))
        gross_loss = float(-np.sum(net_pnls[net_pnls < 0.0]))
        pf = (999.0 if gross_profit > 1e-12 else 0.0) if gross_loss <= 1e-12 else float(gross_profit / gross_loss)

        net_r = float(trades_df["r_mult"].sum()) if "r_mult" in trades_df.columns else 0.0
        avg_r = float(trades_df["r_mult"].mean()) if "r_mult" in trades_df.columns else 0.0
        net_budget_r = float(trades_df["budget_r"].sum()) if "budget_r" in trades_df.columns else net_r
        avg_actual_risk_pct = float(trades_df["actual_risk_pct"].mean()) if "actual_risk_pct" in trades_df.columns else 0.0
        avg_hold_bars = float(trades_df["hold_bars"].mean()) if "hold_bars" in trades_df.columns else 0.0
        net_pnl_usd = float(np.sum(net_pnls))
        gross_pnl_usd = float(trades_df["gross_pnl"].sum()) if "gross_pnl" in trades_df.columns else net_pnl_usd
        total_cost_usd = float(trades_df["cost_usd"].sum()) if "cost_usd" in trades_df.columns else 0.0
        total_swap_usd = float(trades_df["swap_usd"].sum()) if "swap_usd" in trades_df.columns else 0.0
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
        total_swap_usd = 0.0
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
            "avg_r": avg_r,
            "net_budget_r": net_budget_r,
            "total_ret_pct": 0.0,
            "cagr_pct": 0.0,
            "mean_wk_pct": 0.0,
            "median_wk_pct": 0.0,
            "pct_pos_weeks": 0.0,
            "worst_week_pct": 0.0,
            "sharpe": 0.0,
            "sortino": 0.0,
            "calmar": 0.0,
            "max_dd_pct": 0.0,
            "avg_actual_risk_pct": avg_actual_risk_pct,
            "avg_hold_bars": avg_hold_bars,
            "n_weeks": 0,
            "net_pnl_usd": net_pnl_usd,
            "gross_pnl_usd": gross_pnl_usd,
            "total_cost_usd": total_cost_usd,
            "total_swap_usd": total_swap_usd,
            "tp1_hit_rate_pct": tp1_hit_rate_pct,
            "tp2_hit_rate_pct": tp2_hit_rate_pct,
            "tp3_hit_rate_pct": tp3_hit_rate_pct,
            "end_equity": init_eq,
        }

    end_eq = float(daily_eq.iloc[-1])
    total_ret_pct = float((end_eq / init_eq - 1.0) * 100.0) if init_eq > 0.0 else 0.0

    raw_vals = np.concatenate([[init_eq], daily_eq.to_numpy(dtype=np.float64)])
    peaks = np.maximum.accumulate(raw_vals)
    dd_pcts = (peaks - raw_vals) / np.maximum(peaks, 1e-12) * 100.0
    max_dd_pct = float(np.max(dd_pcts)) if len(dd_pcts) > 0 else 0.0

    span_days = int((daily_eq.index[-1] - daily_eq.index[0]).days)
    if span_days <= 0:
        cagr_pct = total_ret_pct
    elif end_eq <= 0.0:
        cagr_pct = -100.0
    else:
        yrs = max(span_days / 365.25, 1.0 / 52.0)
        log_cagr = math.log(end_eq / init_eq) / yrs
        cagr_pct = float((math.exp(min(log_cagr, 20.0)) - 1.0) * 100.0)

    daily_rets = equity_to_daily_returns(daily_eq, init_equity=init_eq).to_numpy(dtype=np.float64)
    if len(daily_rets) >= 2:
        sd_d = float(np.std(daily_rets, ddof=1))
        mean_d = float(np.mean(daily_rets))
        sharpe = float((mean_d / sd_d) * math.sqrt(252.0)) if sd_d > 1e-12 else 0.0
        down = np.minimum(daily_rets, 0.0)
        dd_dev = float(np.sqrt(np.mean(down * down)))
        sortino = float((mean_d / dd_dev) * math.sqrt(252.0)) if dd_dev > 1e-12 else (999.0 if mean_d > 1e-12 else 0.0)
    else:
        sharpe = 0.0
        sortino = 0.0

    if max_dd_pct > 1e-9:
        calmar = float(cagr_pct / max_dd_pct)
    else:
        calmar = 999.0 if cagr_pct > 1e-9 else 0.0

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
        "avg_r": avg_r,
        "net_budget_r": net_budget_r,
        "total_ret_pct": total_ret_pct,
        "cagr_pct": cagr_pct,
        "mean_wk_pct": mean_wk_pct,
        "median_wk_pct": median_wk_pct,
        "pct_pos_weeks": pct_pos_weeks,
        "worst_week_pct": worst_week_pct,
        "sharpe": sharpe,
        "sortino": sortino,
        "calmar": calmar,
        "max_dd_pct": max_dd_pct,
        "avg_actual_risk_pct": avg_actual_risk_pct,
        "avg_hold_bars": avg_hold_bars,
        "n_weeks": n_weeks,
        "net_pnl_usd": net_pnl_usd,
        "gross_pnl_usd": gross_pnl_usd,
        "total_cost_usd": total_cost_usd,
        "total_swap_usd": total_swap_usd,
        "tp1_hit_rate_pct": tp1_hit_rate_pct,
        "tp2_hit_rate_pct": tp2_hit_rate_pct,
        "tp3_hit_rate_pct": tp3_hit_rate_pct,
        "end_equity": end_eq,
    }


def split_pre_post_2020(
    trades_df: pd.DataFrame,
    eq_series: pd.Series,
    init_equity: float = 100000.0,
    split_date: str = PRE_POST_2020_SPLIT,
) -> Dict[str, Dict[str, Any]]:
    """Computes independent metrics on Pre-2020 (`< split_date`) and Post-2020 (`>= split_date`)."""
    split_utc = pd.Timestamp(split_date, tz="UTC")
    split_naive = pd.Timestamp(split_date)

    daily_eq = _to_daily_equity(eq_series)
    if len(daily_eq) == 0:
        empty = compute_fx_metrics(pd.DataFrame(columns=TRADE_COLUMNS), pd.Series(dtype=np.float64), init_equity=init_equity)
        return {"pre_2020": empty, "post_2020": empty}

    eq_pre = daily_eq[daily_eq.index < split_naive]
    eq_post = daily_eq[daily_eq.index >= split_naive]

    if trades_df is not None and not trades_df.empty:
        et = pd.to_datetime(trades_df["entry_time"], utc=True)
        tr_pre = trades_df[et < split_utc].reset_index(drop=True)
        tr_post = trades_df[et >= split_utc].reset_index(drop=True)
    else:
        tr_pre = pd.DataFrame(columns=TRADE_COLUMNS)
        tr_post = pd.DataFrame(columns=TRADE_COLUMNS)

    pre_metrics = compute_fx_metrics(tr_pre, eq_pre, init_equity=init_equity)
    post_anchor = float(eq_pre.iloc[-1]) if len(eq_pre) > 0 else float(init_equity)
    post_metrics = compute_fx_metrics(tr_post, eq_post, init_equity=post_anchor)
    return {"pre_2020": pre_metrics, "post_2020": post_metrics}


# ---------------------------------------------------------------------------
# Single-Pair FX Execution Engine (`simulate_fx_pair`)
# ---------------------------------------------------------------------------

def simulate_fx_pair(
    df: Union[pd.DataFrame, FXMarketData],
    signals: Union[np.ndarray, pd.Series, Sequence[int]],
    symbol: str,
    *,
    sl_atr_mult: float = 2.0,
    tp_tiers: Optional[Sequence[Tuple[Optional[float], float]]] = None,
    tp_r: Optional[float] = None,
    tp_mode: str = "r",
    tp_prices: Optional[Union[np.ndarray, pd.Series]] = None,
    trail_mult: Optional[float] = None,
    max_bars: Optional[int] = None,
    intraday_flat_utc: Optional[int] = None,
    risk_pct: float = 0.0075,
    max_notional_frac: Optional[float] = None,
    init_equity: float = 100000.0,
    cost_mult: float = 1.0,
    cost_pips_rt: Optional[float] = None,
    swap_mult: float = 1.0,
    lot_step: float = 0.01,
    atr_col: Optional[str] = None,
    atr_period: int = 14,
    atr_arr: Optional[Union[np.ndarray, pd.Series]] = None,
    sl_dists: Optional[Union[np.ndarray, pd.Series]] = None,
    sl_prices: Optional[Union[np.ndarray, pd.Series]] = None,
    exit_signals: Optional[Union[np.ndarray, pd.Series]] = None,
    fri_1545_ref: Optional[Union[Dict[str, Any], pd.DataFrame, str, Path]] = "auto",
    timeframe: Optional[str] = None,
    allow_reversal: bool = False,
    close_at_end: bool = True,
) -> Dict[str, Any]:
    """
    High-fidelity single-pair FX simulator with MT5 spreads, 3x Wednesday 21:00 UTC swap,
    zero breakeven, Sunday blackout, Mon-Thu 21:00-22:00 UTC rollover block, and
    mandatory Friday 15:45 NY auto-liquidation.
    """
    if tp_mode not in ("r", "atr"):
        raise ValueError(f"tp_mode must be 'r' or 'atr', got {tp_mode!r}")
    if risk_pct <= 0.0 or init_equity <= 0.0:
        raise ValueError("risk_pct and init_equity must be > 0.")
    if intraday_flat_utc is not None and not (0 <= int(intraday_flat_utc) <= 23):
        raise ValueError(f"intraday_flat_utc must be 0..23 or None, got {intraday_flat_utc}")

    spec = get_pair_spec(symbol)
    sym_u = str(symbol).upper().strip()
    pip_size = float(spec["pip_size"])
    eff_cost_pips = float(cost_pips_rt) if cost_pips_rt is not None else float(spec["cost_1x_pips"] * cost_mult)
    if eff_cost_pips < 0.0:
        raise ValueError(f"cost_pips_rt must be >= 0, got {eff_cost_pips}")
    half_cost_px = 0.5 * eff_cost_pips * pip_size

    step_units = max(1, int(round(float(lot_step) * CONTRACT_SIZE)))
    eff_trail_mult = float(trail_mult) if (trail_mult is not None and float(trail_mult) > 0.0) else 0.0
    parsed_tiers = parse_tp_tiers(tp_tiers=tp_tiers, tp_r=tp_r)
    tier_weights = [w for _, _, w in parsed_tiers]

    if isinstance(df, FXMarketData):
        if df.symbol != sym_u:
            raise ValueError(f"FXMarketData symbol {df.symbol} != {sym_u}")
        md = df
    else:
        md = prepare_fx_market_data(
            df,
            sym_u,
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

    sl_dists_list = np.asarray(sl_dists, dtype=np.float64).tolist() if sl_dists is not None else None
    if sl_dists_list is not None and len(sl_dists_list) != n:
        raise ValueError("sl_dists length mismatch")

    sl_prices_list = np.asarray(sl_prices, dtype=np.float64).tolist() if sl_prices is not None else None
    if sl_prices_list is not None and len(sl_prices_list) != n:
        raise ValueError("sl_prices length mismatch")

    tp_prices_list = np.asarray(tp_prices, dtype=np.float64).tolist() if tp_prices is not None else None
    if tp_prices_list is not None and len(tp_prices_list) != n:
        raise ValueError("tp_prices length mismatch")

    exit_sig_list = np.asarray(exit_signals, dtype=np.int8).tolist() if exit_signals is not None else None
    if exit_sig_list is not None and len(exit_sig_list) != n:
        raise ValueError("exit_signals length mismatch")

    o_l, h_l, l_l, c_l = md.o, md.h, md.l, md.c
    times_l = md.times_list
    times_ns = md.times_ns
    utc_d_int_l = md.utc_date_int
    utc_wd_l = md.utc_wd
    utc_hr_l = md.utc_hr
    utc_mins_l = md.utc_mins
    ny_dates_l = md.ny_dates_str
    ny_wd_l = md.ny_wd
    ny_hr_l = md.ny_hr
    ny_mins_l = md.ny_mins
    last_ny_l = md.is_last_of_ny_day
    fri_liq_l = md.is_fri_liq
    pre_wknd_l = md.is_pre_wknd_holiday
    fri_ref_l = md.fri_ref_px
    is_h1 = md.is_h1_or_coarser
    bar_delta = md.bar_delta
    quote_ccy = spec["quote_ccy"]

    realized_eq = float(init_equity)
    pos: Optional[Dict[str, Any]] = None
    trades: List[Dict[str, Any]] = []
    daily_mtm: Dict[str, float] = {}
    trade_counter = 0
    weekend_crossings = 0

    for t in range(n):
        op = o_l[t]
        hi = h_l[t]
        lo = l_l[t]
        cl = c_l[t]
        ts_t = times_l[t]
        ts_ns_t = int(times_ns[t])
        prev_ns_t = int(times_ns[t - 1]) if t > 0 else (ts_ns_t - 1)
        u_d_int = utc_d_int_l[t]
        u_wd = utc_wd_l[t]
        u_hr = utc_hr_l[t]
        u_mins = utc_mins_l[t]
        d_str = ny_dates_l[t]
        wd = ny_wd_l[t]
        hr = ny_hr_l[t]
        mins = ny_mins_l[t]
        is_last_b = last_ny_l[t]
        is_fri_b = fri_liq_l[t]
        is_pre_wknd_b = pre_wknd_l[t]

        was_flat_at_prev_close = (pos is None)
        old_dir = pos["d"] if pos is not None else 0

        # ------------------------------------------------------------------
        # STEP 1: Bar `t` OPEN checks for ALREADY-OPEN position
        # Priority: SL_GAP -> FRI_1545 (M15/M5/M1) -> INTRA_UTC -> TP_GAP -> SIGNAL/REVERSAL
        # ------------------------------------------------------------------
        if pos is not None:
            d = pos["d"]
            sl = pos["sl_px"]
            is_trailed = (sl != pos["init_sl_px"])

            if (d == 1 and op <= sl) or (d == -1 and op >= sl):
                rsn = "TRAIL_GAP" if is_trailed else "SL_GAP"
                realized_eq += _close_all_remaining(pos, op, half_cost_px, ts_t, rsn)
                trades.append(_finalize_trade_record(pos, ts_t, d_str))
                pos = None

            elif (not is_h1) and is_fri_b:
                realized_eq += _close_all_remaining(pos, op, half_cost_px, ts_t, "FRI_1545")
                trades.append(_finalize_trade_record(pos, ts_t, d_str))
                pos = None

            elif intraday_flat_utc is not None and (
                u_mins >= int(intraday_flat_utc) * 60 or u_d_int != pos["entry_utc_date_int"]
            ):
                realized_eq += _close_all_remaining(pos, op, half_cost_px, ts_t, "INTRA_UTC")
                trades.append(_finalize_trade_record(pos, ts_t, d_str))
                pos = None

            else:
                # Apply 21:00 UTC rollover swap if position crossed rollover instant entering bar `t`
                realized_eq += _apply_rollover_swap(pos, ts_ns_t, prev_ns_t, u_wd, op, swap_mult)

                for tr in pos["tranches"]:
                    if tr["units"] > 0 and tr["tp_px"] is not None:
                        tp_px = tr["tp_px"]
                        if (d == 1 and op >= tp_px) or (d == -1 and op <= tp_px):
                            u_sh = tr["units"]
                            tr["units"] = 0
                            realized_eq += _close_tranche(
                                pos, tr["tier_idx"], u_sh, op, half_cost_px, ts_t, f"TP{tr['tier_idx']}_GAP"
                            )
                if pos["rem_units"] == 0:
                    trades.append(_finalize_trade_record(pos, ts_t, d_str))
                    pos = None

                if pos is not None and t >= 1 and exit_sig_list is not None and exit_sig_list[t - 1] != 0:
                    pos["exit_signal_time"] = ts_t
                    realized_eq += _close_all_remaining(pos, op, half_cost_px, ts_t, "SIGNAL")
                    trades.append(_finalize_trade_record(pos, ts_t, d_str))
                    pos = None

                if pos is not None and allow_reversal and t >= 1 and sig_list[t - 1] == -d:
                    pos["exit_signal_time"] = ts_t
                    realized_eq += _close_all_remaining(pos, op, half_cost_px, ts_t, "REVERSAL")
                    trades.append(_finalize_trade_record(pos, ts_t, d_str))
                    pos = None

        # ------------------------------------------------------------------
        # STEP 2: Bar `t` OPEN Entry (signal strictly from bar `t-1` close)
        # ------------------------------------------------------------------
        if pos is None and t >= 1:
            sv = sig_list[t - 1]
            if sv != 0 and (was_flat_at_prev_close or (allow_reversal and sv == -old_dir)):
                sunday_or_wknd = (u_wd >= 5) or (wd >= 5)
                rollover_blocked = (u_wd in (0, 1, 2, 3)) and (u_hr == 21)
                fri_blocked = is_fri_b or is_pre_wknd_b or (wd == 4 and is_last_b)
                intra_blocked = (intraday_flat_utc is not None) and (
                    u_mins >= int(intraday_flat_utc) * 60
                )

                if (
                    (not sunday_or_wknd)
                    and (not rollover_blocked)
                    and (not fri_blocked)
                    and (not intra_blocked)
                    and op > 0.0
                    and realized_eq > 0.0
                ):
                    d = 1 if sv > 0 else -1
                    atr_e = atr_list[t - 1]
                    entry_px = op + d * half_cost_px

                    sl_px = 0.0
                    sl_dist = 0.0
                    valid_stop = False
                    if sl_prices_list is not None and math.isfinite(sl_prices_list[t - 1]) and sl_prices_list[t - 1] > 0.0:
                        sl_px = sl_prices_list[t - 1]
                        sl_dist = d * (entry_px - sl_px)
                        valid_stop = (sl_dist > 1e-6) and (sl_px > 0.0)
                    elif sl_dists_list is not None and math.isfinite(sl_dists_list[t - 1]) and sl_dists_list[t - 1] > 1e-6:
                        sl_dist = sl_dists_list[t - 1]
                        sl_px = entry_px - d * sl_dist
                        valid_stop = (sl_px > 0.0)
                    elif math.isfinite(atr_e) and atr_e > 1e-6:
                        sl_dist = sl_atr_mult * atr_e
                        sl_px = entry_px - d * sl_dist
                        valid_stop = (sl_px > 0.0)

                    if valid_stop:
                        n_steps, total_units, risk_usd, notional_usd = _compute_fx_position_units(
                            spec, realized_eq, risk_pct, sl_dist, entry_px, step_units, max_notional_frac
                        )
                        if n_steps >= 1:
                            target_risk_usd = realized_eq * risk_pct
                            actual_risk_pct = (risk_usd / realized_eq) * 100.0
                            tranche_steps = split_tranche_counts(n_steps, tier_weights)

                            tp_unit = sl_dist if tp_mode == "r" else (atr_e if (math.isfinite(atr_e) and atr_e > 1e-6) else sl_dist)
                            cust_tp = (
                                tp_prices_list[t - 1]
                                if (tp_prices_list is not None and math.isfinite(tp_prices_list[t - 1]) and tp_prices_list[t - 1] > 0.0)
                                else None
                            )
                            tranches = []
                            tranche_spec = []
                            for idx_t, ((tier_idx, mult, w), st_cnt) in enumerate(zip(parsed_tiers, tranche_steps)):
                                u_sh = int(st_cnt * step_units)
                                if idx_t == 0 and cust_tp is not None and d * (cust_tp - entry_px) > 1e-6:
                                    tp_px = float(cust_tp)
                                elif mult is None:
                                    tp_px = None
                                else:
                                    tp_px = max(1e-5, entry_px + d * mult * tp_unit)
                                tranches.append({
                                    "tier_idx": tier_idx,
                                    "tp_px": tp_px,
                                    "units": u_sh,
                                    "weight": float(w),
                                    "mult": mult,
                                })
                                tranche_spec.append({
                                    "tier_idx": tier_idx,
                                    "tp_px": tp_px,
                                    "units": u_sh,
                                    "weight": float(w),
                                    "mult": mult,
                                })

                            max_bars_end_time = pd.NaT
                            if max_bars is not None and int(max_bars) > 0:
                                exp_idx = min(t + int(max_bars) - 1, n - 1)
                                max_bars_end_time = times_l[exp_idx] + bar_delta

                            pos = {
                                "trade_id": trade_counter,
                                "symbol": sym_u,
                                "spec": spec,
                                "usd_side": d * int(spec["usd_sign_when_long"]),
                                "d": d,
                                "entry_time": ts_t,
                                "entry_time_ns": ts_ns_t,
                                "last_roll_ts_ns": ts_ns_t,
                                "entry_ny_date": d_str,
                                "entry_utc_date_int": u_d_int,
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
                                "intraday_flat_utc": intraday_flat_utc,
                                "max_bars_end_time": max_bars_end_time,
                                "exit_signal_time": pd.NaT,
                                "total_units": total_units,
                                "rem_units": total_units,
                                "notional_usd": notional_usd,
                                "risk_usd": risk_usd,
                                "target_risk_usd": target_risk_usd,
                                "actual_risk_pct": actual_risk_pct,
                                "swap_usd": 0.0,
                                "roll_nights": 0,
                                "tranches": tranches,
                                "tranche_spec": tranche_spec,
                                "fills": [],
                                "bars_held": 0,
                            }
                            trade_counter += 1

        # ------------------------------------------------------------------
        # STEP 3: Intrabar `[low, high, close]` management on bar `t`
        # Priority: SL STRICTLY BEFORE TP -> H1 Fri 15:45 -> TP tiers -> TIME/EOD -> Trail (NO BE!)
        # ------------------------------------------------------------------
        if pos is not None:
            pos["bars_held"] += 1
            d = pos["d"]
            sl = pos["sl_px"]
            is_trailed = (sl != pos["init_sl_px"])

            if (d == 1 and lo <= sl) or (d == -1 and hi >= sl):
                rsn = "TRAIL" if is_trailed else "SL"
                realized_eq += _close_all_remaining(pos, sl, half_cost_px, ts_t, rsn)
                trades.append(_finalize_trade_record(pos, ts_t, d_str))
                pos = None

            elif is_h1 and is_fri_b:
                ref_px = fri_ref_l[t]
                liq_px = ref_px if math.isfinite(ref_px) else cl
                realized_eq += _close_all_remaining(pos, liq_px, half_cost_px, ts_t, "FRI_1545")
                trades.append(_finalize_trade_record(pos, ts_t, d_str))
                pos = None

            else:
                # ZERO BREAKEVEN: sl_px NEVER moves to entry after TP1/TP2!
                for tr in pos["tranches"]:
                    if tr["units"] > 0 and tr["tp_px"] is not None:
                        tp_px = tr["tp_px"]
                        if (d == 1 and hi >= tp_px) or (d == -1 and lo <= tp_px):
                            u_sh = tr["units"]
                            tr["units"] = 0
                            realized_eq += _close_tranche(
                                pos, tr["tier_idx"], u_sh, tp_px, half_cost_px, ts_t, f"TP{tr['tier_idx']}"
                            )
                if pos["rem_units"] == 0:
                    trades.append(_finalize_trade_record(pos, ts_t, d_str))
                    pos = None

                if pos is not None:
                    end_rsn: Optional[str] = None
                    if wd == 4 and is_last_b:
                        end_rsn = "FRI_HALF_EOD"
                    elif is_pre_wknd_b:
                        end_rsn = "WKND_HOLIDAY_EOD"
                    elif max_bars is not None and pos["bars_held"] >= int(max_bars):
                        end_rsn = "TIME"
                    elif close_at_end and t == n - 1:
                        end_rsn = "END_SAMPLE"

                    if end_rsn is not None:
                        realized_eq += _close_all_remaining(pos, cl, half_cost_px, ts_t, end_rsn)
                        trades.append(_finalize_trade_record(pos, ts_t, d_str))
                        pos = None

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

        # Weekend crossing assertion
        if ((wd == 4 and is_last_b) or is_pre_wknd_b) and pos is not None:
            weekend_crossings += 1

        # STEP 4: Daily NY EOD MTM equity
        if pos is not None:
            unreal_cad = pos["d"] * float(pos["rem_units"]) * (cl - pos["entry_px"])
            unreal_usd = _fx_cad_to_usd(unreal_cad, cl, quote_ccy)
            mtm_eq = realized_eq + unreal_usd
        else:
            mtm_eq = realized_eq
        daily_mtm[d_str] = mtm_eq

    assert weekend_crossings == 0, f"Weekend crossings detected on {sym_u}: {weekend_crossings}"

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

    # Zero breakeven assertion for non-trailing trades
    if not trades_df.empty:
        non_tr = trades_df["trail_mult"].to_numpy(dtype=np.float64) <= 0.0
        if np.any(non_tr):
            sl_mv = np.max(np.abs(
                trades_df.loc[non_tr, "final_sl_px"].to_numpy(dtype=np.float64)
                - trades_df.loc[non_tr, "sl_px"].to_numpy(dtype=np.float64)
            ))
            assert sl_mv < 1e-9, f"Non-trailing SL moved (breakeven violation): {sl_mv}"

    sum_net_pnl = float(trades_df["net_pnl"].sum()) if not trades_df.empty else 0.0
    end_eq = float(eq_series.iloc[-1]) if len(eq_series) > 0 else float(init_equity)
    if close_at_end or pos is None:
        reconcile_diff = abs(realized_eq - (init_equity + sum_net_pnl)) + abs(end_eq - realized_eq)
    else:
        reconcile_diff = abs(realized_eq - (init_equity + sum_net_pnl))
    assert reconcile_diff < 1e-5, f"Equity reconciliation failed: {reconcile_diff}"

    metrics = compute_fx_metrics(trades_df, eq_series, init_equity=init_equity)
    splits = split_pre_post_2020(trades_df, eq_series, init_equity=init_equity)
    metrics["pre_2020"] = splits["pre_2020"]
    metrics["post_2020"] = splits["post_2020"]
    daily_rets = equity_to_daily_returns(eq_series, init_equity=init_equity)

    return {
        "trades_df": trades_df,
        "eq_series": eq_series,
        "daily_rets": daily_rets,
        "metrics": metrics,
        "reconcile_diff": float(reconcile_diff),
        "weekend_crossings": int(weekend_crossings),
        "config": {
            "symbol": sym_u,
            "timeframe": md.timeframe,
            "sl_atr_mult": float(sl_atr_mult),
            "tp_tiers": [(m, round(w, 6)) for _, m, w in parsed_tiers],
            "tp_mode": tp_mode,
            "trail_mult": eff_trail_mult if eff_trail_mult > 0.0 else None,
            "max_bars": max_bars,
            "intraday_flat_utc": intraday_flat_utc,
            "risk_pct": float(risk_pct),
            "init_equity": float(init_equity),
            "cost_pips_rt": float(eff_cost_pips),
            "swap_mult": float(swap_mult),
            "breakeven_enabled": False,
        },
    }


# ---------------------------------------------------------------------------
# Multi-Pair Shared-$100k FX Portfolio Simulator (Net-USD Exposure Cap <= 2)
# ---------------------------------------------------------------------------

@dataclass
class PairStrategyConfig:
    """Per-pair strategy execution parameters for multi-pair portfolio simulation."""
    symbol: str
    sl_atr_mult: float = 2.0
    tp_tiers: Optional[Sequence[Tuple[Optional[float], float]]] = None
    tp_r: Optional[float] = None
    tp_mode: str = "r"
    trail_mult: Optional[float] = None
    max_bars: Optional[int] = None
    intraday_flat_utc: Optional[int] = None
    risk_pct: float = 0.0075
    max_notional_frac: Optional[float] = None
    atr_col: Optional[str] = None
    allow_reversal: bool = False


def simulate_usd_portfolio(
    pair_dfs: Dict[str, Union[pd.DataFrame, FXMarketData]],
    pair_signals: Dict[str, Union[np.ndarray, pd.Series, Sequence[int]]],
    *,
    pair_configs: Optional[Dict[str, PairStrategyConfig]] = None,
    pair_sl_dists: Optional[Dict[str, Union[np.ndarray, pd.Series]]] = None,
    pair_sl_prices: Optional[Dict[str, Union[np.ndarray, pd.Series]]] = None,
    pair_tp_prices: Optional[Dict[str, Union[np.ndarray, pd.Series]]] = None,
    pair_exit_signals: Optional[Dict[str, Union[np.ndarray, pd.Series]]] = None,
    pair_atrs: Optional[Dict[str, Union[np.ndarray, pd.Series]]] = None,
    pair_scores: Optional[Dict[str, Union[np.ndarray, pd.Series]]] = None,
    sl_atr_mult: float = 2.0,
    tp_tiers: Optional[Sequence[Tuple[Optional[float], float]]] = None,
    tp_r: Optional[float] = None,
    tp_mode: str = "r",
    trail_mult: Optional[float] = None,
    max_bars: Optional[int] = None,
    intraday_flat_utc: Optional[int] = None,
    risk_pct: float = 0.0075,
    max_notional_frac: Optional[float] = None,
    max_same_side_usd_legs: int = 2,
    max_open_per_pair: int = 1,
    init_equity: float = 100000.0,
    cost_mult: float = 1.0,
    swap_mult: float = 1.0,
    lot_step: float = 0.01,
    fri_1545_ref: Optional[Union[Dict[str, Any], pd.DataFrame, str, Path]] = "auto",
    timeframe: Optional[str] = None,
    close_at_end: bool = True,
) -> Dict[str, Any]:
    """
    Shared-$100,000 multi-pair FX portfolio simulator over {EURUSD, GBPUSD, AUDUSD, USDCAD}.
    Enforces:
      - Net-USD Exposure Cap: at most `max_same_side_usd_legs` (default 2) simultaneous positions
        aligned on the same USD direction (EURUSD/GBPUSD/AUDUSD Long = Short USD; USDCAD Long = Long USD).
      - Exact equity reconciliation (`reconcile_diff < 1e-5`), daily NY EOD MTM curve,
        Pre-2020 (< 2020-05-01) / Post-2020 split, MT5 3x Wed swap, zero breakeven,
        Sunday blackout, Mon-Thu 21:00-22:00 UTC rollover block, and Friday 15:45 NY auto-flat.
    """
    symbols = [str(s).upper().strip() for s in pair_dfs.keys()]
    if not symbols:
        raise ValueError("pair_dfs must be non-empty.")

    mds: Dict[str, FXMarketData] = {}
    cfgs: Dict[str, PairStrategyConfig] = {}
    sigs: Dict[str, np.ndarray] = {}
    atrs: Dict[str, np.ndarray] = {}
    sl_dists_m: Dict[str, Optional[np.ndarray]] = {}
    sl_prices_m: Dict[str, Optional[np.ndarray]] = {}
    tp_prices_m: Dict[str, Optional[np.ndarray]] = {}
    exit_sigs_m: Dict[str, Optional[np.ndarray]] = {}
    scores_m: Dict[str, Optional[np.ndarray]] = {}
    tiers_m: Dict[str, List[Tuple[int, Optional[float], float]]] = {}

    for sym in symbols:
        raw_df = pair_dfs[sym] if sym in pair_dfs else pair_dfs[next(k for k in pair_dfs if k.upper() == sym)]
        cfg = (pair_configs[sym] if (pair_configs and sym in pair_configs) else PairStrategyConfig(
            symbol=sym,
            sl_atr_mult=sl_atr_mult,
            tp_tiers=tp_tiers,
            tp_r=tp_r,
            tp_mode=tp_mode,
            trail_mult=trail_mult,
            max_bars=max_bars,
            intraday_flat_utc=intraday_flat_utc,
            risk_pct=risk_pct,
            max_notional_frac=max_notional_frac,
        ))
        cfgs[sym] = cfg
        if isinstance(raw_df, FXMarketData):
            md = raw_df
        else:
            md = prepare_fx_market_data(
                raw_df, sym, timeframe=timeframe, atr_col=cfg.atr_col, fri_1545_ref=fri_1545_ref
            )
        mds[sym] = md
        n_s = md.n

        raw_sig = pair_signals[sym] if sym in pair_signals else pair_signals[next(k for k in pair_signals if k.upper() == sym)]
        s_arr = np.asarray(raw_sig, dtype=np.int8)
        if len(s_arr) != n_s:
            raise ValueError(f"{sym}: signals length {len(s_arr)} != df length {n_s}")
        sigs[sym] = s_arr

        if pair_atrs and sym in pair_atrs and pair_atrs[sym] is not None:
            a_arr = np.asarray(pair_atrs[sym], dtype=np.float64)
        elif cfg.atr_col and cfg.atr_col in md.df_cols:
            a_arr = md.df_cols[cfg.atr_col]
        else:
            a_arr = np.asarray(md.atr_default, dtype=np.float64)
        atrs[sym] = a_arr

        sl_dists_m[sym] = np.asarray(pair_sl_dists[sym], dtype=np.float64) if (pair_sl_dists and sym in pair_sl_dists and pair_sl_dists[sym] is not None) else None
        sl_prices_m[sym] = np.asarray(pair_sl_prices[sym], dtype=np.float64) if (pair_sl_prices and sym in pair_sl_prices and pair_sl_prices[sym] is not None) else None
        tp_prices_m[sym] = np.asarray(pair_tp_prices[sym], dtype=np.float64) if (pair_tp_prices and sym in pair_tp_prices and pair_tp_prices[sym] is not None) else None
        exit_sigs_m[sym] = np.asarray(pair_exit_signals[sym], dtype=np.int8) if (pair_exit_signals and sym in pair_exit_signals and pair_exit_signals[sym] is not None) else None
        scores_m[sym] = np.asarray(pair_scores[sym], dtype=np.float64) if (pair_scores and sym in pair_scores and pair_scores[sym] is not None) else None
        tiers_m[sym] = parse_tp_tiers(tp_tiers=cfg.tp_tiers, tp_r=cfg.tp_r)

    # Global sorted union of UTC nanosecond timestamps across all pairs
    all_ns = np.unique(np.concatenate([mds[s].times_ns for s in symbols]))
    T = len(all_ns)
    if T == 0:
        empty_tr = pd.DataFrame(columns=TRADE_COLUMNS)
        empty_eq = pd.Series(dtype=np.float64, name="equity")
        return {
            "trades_df": empty_tr,
            "eq_series": empty_eq,
            "daily_rets": pd.Series(dtype=np.float64, name="daily_ret"),
            "metrics": compute_fx_metrics(empty_tr, empty_eq, init_equity=init_equity),
            "per_pair_stats": {},
            "reconcile_diff": 0.0,
            "weekend_crossings": 0,
            "max_long_usd_legs": 0,
            "max_short_usd_legs": 0,
            "blocked_usd_cap_entries": 0,
        }

    global_times = pd.DatetimeIndex(pd.to_datetime(all_ns, unit="ns", utc=True))
    global_times_list = global_times.tolist()
    global_utc_d_int = [int(d.replace("-", "")) for d in global_times.strftime("%Y-%m-%d")]
    global_utc_wd = global_times.weekday.to_numpy(dtype=np.int32).tolist()
    global_utc_hr = global_times.hour.to_numpy(dtype=np.int32).tolist()
    global_utc_mins = [hr * 60 + mn for hr, mn in zip(global_utc_hr, global_times.minute.to_numpy(dtype=np.int32).tolist())]

    global_ny = global_times.tz_convert(NY_TZ)
    global_ny_dates_str = global_ny.strftime("%Y-%m-%d").tolist()
    global_ny_date_int = [int(d.replace("-", "")) for d in global_ny_dates_str]
    global_ny_wd = global_ny.weekday.to_numpy(dtype=np.int32).tolist()
    global_ny_hr = global_ny.hour.to_numpy(dtype=np.int32).tolist()
    global_ny_mins = [hr * 60 + mn for hr, mn in zip(global_ny_hr, global_ny.minute.to_numpy(dtype=np.int32).tolist())]

    global_is_last_ny = [False] * T
    for t in range(T):
        if t == T - 1 or global_ny_date_int[t + 1] != global_ny_date_int[t]:
            global_is_last_ny[t] = True

    iso_cal = global_ny.isocalendar()
    iso_wk_key = list(zip(
        iso_cal.year.to_numpy(dtype=np.int32).tolist(),
        iso_cal.week.to_numpy(dtype=np.int32).tolist(),
    ))
    global_is_pre_wknd_holiday = [False] * T
    for t in range(T - 1):
        if global_is_last_ny[t] and global_ny_wd[t] < 4 and iso_wk_key[t + 1] != iso_wk_key[t]:
            global_is_pre_wknd_holiday[t] = True

    is_h1_global = all(mds[s].is_h1_or_coarser for s in symbols)
    if is_h1_global:
        global_is_fri_liq = [(wd == 4 and hr >= 15) for wd, hr in zip(global_ny_wd, global_ny_hr)]
    else:
        global_is_fri_liq = [(wd == 4 and mins >= 945) for wd, mins in zip(global_ny_wd, global_ny_mins)]

    # Map global bar index t -> local pair bar index (or -1 if pair has no bar at t)
    local_idx_map: Dict[str, List[int]] = {}
    for sym in symbols:
        md = mds[sym]
        pos_in_global = np.searchsorted(all_ns, md.times_ns)
        arr = np.full(T, -1, dtype=np.int32)
        arr[pos_in_global] = np.arange(md.n, dtype=np.int32)
        local_idx_map[sym] = arr.tolist()

    step_units = max(1, int(round(float(lot_step) * CONTRACT_SIZE)))
    realized_eq = float(init_equity)
    open_positions: List[Dict[str, Any]] = []
    trades: List[Dict[str, Any]] = []
    daily_mtm: Dict[str, float] = {}
    last_close_by_sym: Dict[str, float] = {sym: float(mds[sym].c[0]) if mds[sym].n > 0 else 1.0 for sym in symbols}

    trade_counter = 0
    weekend_crossings = 0
    max_long_usd_legs = 0
    max_short_usd_legs = 0
    blocked_usd_cap_entries = 0

    for t in range(T):
        ts_t = global_times_list[t]
        ts_ns_t = int(all_ns[t])
        prev_ns_t = int(all_ns[t - 1]) if t > 0 else (ts_ns_t - 1)
        u_d_int = global_utc_d_int[t]
        u_wd = global_utc_wd[t]
        u_hr = global_utc_hr[t]
        u_mins = global_utc_mins[t]
        d_str = global_ny_dates_str[t]
        wd = global_ny_wd[t]
        hr = global_ny_hr[t]
        is_last_b = global_is_last_ny[t]
        is_fri_b = global_is_fri_liq[t]
        is_pre_wknd_b = global_is_pre_wknd_holiday[t]

        open_syms_at_prev_close = {p["symbol"] for p in open_positions}

        # ------------------------------------------------------------------
        # STEP 1: Bar `t` OPEN checks for open positions whose symbol has a bar
        # ------------------------------------------------------------------
        if open_positions:
            survivors: List[Dict[str, Any]] = []
            for pos in open_positions:
                sym = pos["symbol"]
                li = local_idx_map[sym][t]
                if li < 0:
                    survivors.append(pos)
                    continue

                md = mds[sym]
                op = md.o[li]
                d = pos["d"]
                sl = pos["sl_px"]
                half_cost_px = pos["half_cost_px"]
                is_trailed = (sl != pos["init_sl_px"])
                intra_utc = pos["intraday_flat_utc"]

                if (d == 1 and op <= sl) or (d == -1 and op >= sl):
                    rsn = "TRAIL_GAP" if is_trailed else "SL_GAP"
                    realized_eq += _close_all_remaining(pos, op, half_cost_px, ts_t, rsn)
                    trades.append(_finalize_trade_record(pos, ts_t, d_str))
                    continue

                if (not md.is_h1_or_coarser) and md.is_fri_liq[li]:
                    realized_eq += _close_all_remaining(pos, op, half_cost_px, ts_t, "FRI_1545")
                    trades.append(_finalize_trade_record(pos, ts_t, d_str))
                    continue

                if intra_utc is not None and (u_mins >= int(intra_utc) * 60 or u_d_int != pos["entry_utc_date_int"]):
                    realized_eq += _close_all_remaining(pos, op, half_cost_px, ts_t, "INTRA_UTC")
                    trades.append(_finalize_trade_record(pos, ts_t, d_str))
                    continue

                # Apply 21:00 UTC rollover swap
                realized_eq += _apply_rollover_swap(pos, ts_ns_t, prev_ns_t, u_wd, op, swap_mult)

                for tr in pos["tranches"]:
                    if tr["units"] > 0 and tr["tp_px"] is not None:
                        tp_px = tr["tp_px"]
                        if (d == 1 and op >= tp_px) or (d == -1 and op <= tp_px):
                            u_sh = tr["units"]
                            tr["units"] = 0
                            realized_eq += _close_tranche(
                                pos, tr["tier_idx"], u_sh, op, half_cost_px, ts_t, f"TP{tr['tier_idx']}_GAP"
                            )
                if pos["rem_units"] == 0:
                    trades.append(_finalize_trade_record(pos, ts_t, d_str))
                    continue

                ex_s = exit_sigs_m[sym]
                if li >= 1 and ex_s is not None and int(ex_s[li - 1]) != 0:
                    pos["exit_signal_time"] = ts_t
                    realized_eq += _close_all_remaining(pos, op, half_cost_px, ts_t, "SIGNAL")
                    trades.append(_finalize_trade_record(pos, ts_t, d_str))
                    continue

                if cfgs[sym].allow_reversal and li >= 1 and int(sigs[sym][li - 1]) == -d:
                    pos["exit_signal_time"] = ts_t
                    realized_eq += _close_all_remaining(pos, op, half_cost_px, ts_t, "REVERSAL")
                    trades.append(_finalize_trade_record(pos, ts_t, d_str))
                    continue

                survivors.append(pos)
            open_positions = survivors

        # ------------------------------------------------------------------
        # STEP 2: Bar `t` OPEN Entries with Net-USD Exposure Cap <= 2
        # ------------------------------------------------------------------
        sunday_or_wknd = (u_wd >= 5) or (wd >= 5)
        rollover_blocked = (u_wd in (0, 1, 2, 3)) and (u_hr == 21)
        fri_blocked = is_fri_b or is_pre_wknd_b or (wd == 4 and is_last_b)

        if (not sunday_or_wknd) and (not rollover_blocked) and (not fri_blocked) and realized_eq > 0.0:
            # Gather candidates from pairs having bar `t` and signal on local bar `li - 1`
            cands: List[Tuple[float, int, str, int, int]] = []
            for sym_idx, sym in enumerate(symbols):
                li = local_idx_map[sym][t]
                if li < 1:
                    continue
                sv = int(sigs[sym][li - 1])
                if sv == 0:
                    continue
                cfg = cfgs[sym]
                if cfg.intraday_flat_utc is not None and u_mins >= int(cfg.intraday_flat_utc) * 60:
                    continue
                open_cnt_sym = sum(1 for p in open_positions if p["symbol"] == sym)
                if open_cnt_sym >= max_open_per_pair or (sym in open_syms_at_prev_close and open_cnt_sym > 0):
                    continue
                sc = float(scores_m[sym][li - 1]) if (scores_m[sym] is not None and math.isfinite(float(scores_m[sym][li - 1]))) else 0.0
                cands.append((-sc, sym_idx, sym, li, 1 if sv > 0 else -1))

            cands.sort(key=lambda x: (x[0], x[1]))

            for _, _, sym, li, d in cands:
                # Re-check Net-USD Exposure Cap dynamically as entries are added
                cand_usd_side = usd_leg_side(sym, d)
                same_side_cnt = sum(1 for p in open_positions if p["usd_side"] == cand_usd_side)
                if same_side_cnt >= max_same_side_usd_legs:
                    blocked_usd_cap_entries += 1
                    continue

                md = mds[sym]
                cfg = cfgs[sym]
                spec = md.spec
                op = md.o[li]
                if op <= 0.0:
                    continue

                # Mark-to-market equity at bar `t` open for accurate shared compounding
                unreal_open = 0.0
                for p in open_positions:
                    p_sym = p["symbol"]
                    p_li = local_idx_map[p_sym][t]
                    p_px = mds[p_sym].o[p_li] if p_li >= 0 else last_close_by_sym[p_sym]
                    u_cad = p["d"] * float(p["rem_units"]) * (p_px - p["entry_px"])
                    unreal_open += _fx_cad_to_usd(u_cad, p_px, p["spec"]["quote_ccy"])
                eq_open = realized_eq + unreal_open
                if eq_open <= 0.0:
                    break

                half_cost_px = 0.5 * float(spec["cost_1x_pips"]) * float(cost_mult) * float(spec["pip_size"])
                entry_px = op + d * half_cost_px
                atr_e = float(atrs[sym][li - 1])

                sl_px = 0.0
                sl_dist = 0.0
                valid_stop = False
                sl_p_arr = sl_prices_m[sym]
                sl_d_arr = sl_dists_m[sym]
                if sl_p_arr is not None and math.isfinite(float(sl_p_arr[li - 1])) and float(sl_p_arr[li - 1]) > 0.0:
                    sl_px = float(sl_p_arr[li - 1])
                    sl_dist = d * (entry_px - sl_px)
                    valid_stop = (sl_dist > 1e-6) and (sl_px > 0.0)
                elif sl_d_arr is not None and math.isfinite(float(sl_d_arr[li - 1])) and float(sl_d_arr[li - 1]) > 1e-6:
                    sl_dist = float(sl_d_arr[li - 1])
                    sl_px = entry_px - d * sl_dist
                    valid_stop = (sl_px > 0.0)
                elif math.isfinite(atr_e) and atr_e > 1e-6:
                    sl_dist = cfg.sl_atr_mult * atr_e
                    sl_px = entry_px - d * sl_dist
                    valid_stop = (sl_px > 0.0)

                if not valid_stop:
                    continue

                n_steps, total_units, risk_usd, notional_usd = _compute_fx_position_units(
                    spec, eq_open, cfg.risk_pct, sl_dist, entry_px, step_units, cfg.max_notional_frac
                )
                if n_steps < 1:
                    continue

                parsed = tiers_m[sym]
                tranche_steps = split_tranche_counts(n_steps, [w for _, _, w in parsed])
                tp_unit = sl_dist if cfg.tp_mode == "r" else (atr_e if (math.isfinite(atr_e) and atr_e > 1e-6) else sl_dist)
                tp_p_arr = tp_prices_m[sym]
                cust_tp = (
                    float(tp_p_arr[li - 1])
                    if (tp_p_arr is not None and math.isfinite(float(tp_p_arr[li - 1])) and float(tp_p_arr[li - 1]) > 0.0)
                    else None
                )

                tranches = []
                tranche_spec = []
                for idx_t, ((tier_idx, mult, w), st_cnt) in enumerate(zip(parsed, tranche_steps)):
                    u_sh = int(st_cnt * step_units)
                    if idx_t == 0 and cust_tp is not None and d * (cust_tp - entry_px) > 1e-6:
                        tp_px = cust_tp
                    elif mult is None:
                        tp_px = None
                    else:
                        tp_px = max(1e-5, entry_px + d * mult * tp_unit)
                    tranches.append({"tier_idx": tier_idx, "tp_px": tp_px, "units": u_sh, "weight": float(w), "mult": mult})
                    tranche_spec.append({"tier_idx": tier_idx, "tp_px": tp_px, "units": u_sh, "weight": float(w), "mult": mult})

                max_bars_end_time = pd.NaT
                if cfg.max_bars is not None and int(cfg.max_bars) > 0:
                    exp_li = min(li + int(cfg.max_bars) - 1, md.n - 1)
                    max_bars_end_time = md.times_list[exp_li] + md.bar_delta

                eff_trail = float(cfg.trail_mult) if (cfg.trail_mult is not None and float(cfg.trail_mult) > 0.0) else 0.0
                open_positions.append({
                    "trade_id": trade_counter,
                    "symbol": sym,
                    "spec": spec,
                    "usd_side": cand_usd_side,
                    "d": d,
                    "half_cost_px": half_cost_px,
                    "entry_time": ts_t,
                    "entry_time_ns": ts_ns_t,
                    "last_roll_ts_ns": ts_ns_t,
                    "entry_ny_date": d_str,
                    "entry_utc_date_int": u_d_int,
                    "entry_equity": eq_open,
                    "raw_entry_px": op,
                    "entry_px": entry_px,
                    "init_sl_px": sl_px,
                    "sl_px": sl_px,
                    "sl_dist": sl_dist,
                    "atr_entry": atr_e if (math.isfinite(atr_e) and atr_e > 0.0) else (sl_dist / max(cfg.sl_atr_mult, 1e-9)),
                    "trail_mult": eff_trail,
                    "best_p": op,
                    "tp_mode": cfg.tp_mode,
                    "intraday_flat_utc": cfg.intraday_flat_utc,
                    "max_bars": cfg.max_bars,
                    "max_bars_end_time": max_bars_end_time,
                    "exit_signal_time": pd.NaT,
                    "total_units": total_units,
                    "rem_units": total_units,
                    "notional_usd": notional_usd,
                    "risk_usd": risk_usd,
                    "target_risk_usd": eq_open * cfg.risk_pct,
                    "actual_risk_pct": (risk_usd / eq_open) * 100.0,
                    "swap_usd": 0.0,
                    "roll_nights": 0,
                    "tranches": tranches,
                    "tranche_spec": tranche_spec,
                    "fills": [],
                    "bars_held": 0,
                })
                trade_counter += 1

        # ------------------------------------------------------------------
        # STEP 3: Intrabar `[low, high, close]` management on bar `t`
        # ------------------------------------------------------------------
        if open_positions:
            survivors = []
            for pos in open_positions:
                sym = pos["symbol"]
                li = local_idx_map[sym][t]
                if li < 0:
                    # Pair missing on this timestamp: only close if global Friday/end-sample forced flat
                    if (wd == 4 and is_last_b) or is_pre_wknd_b or (close_at_end and t == T - 1):
                        rsn = "FRI_HALF_EOD" if (wd == 4 and is_last_b) else ("WKND_HOLIDAY_EOD" if is_pre_wknd_b else "END_SAMPLE")
                        realized_eq += _close_all_remaining(pos, last_close_by_sym[sym], pos["half_cost_px"], ts_t, rsn)
                        trades.append(_finalize_trade_record(pos, ts_t, d_str))
                    else:
                        survivors.append(pos)
                    continue

                md = mds[sym]
                hi = md.h[li]
                lo = md.l[li]
                cl = md.c[li]
                last_close_by_sym[sym] = cl
                pos["bars_held"] += 1
                d = pos["d"]
                sl = pos["sl_px"]
                half_cost_px = pos["half_cost_px"]
                is_trailed = (sl != pos["init_sl_px"])

                if (d == 1 and lo <= sl) or (d == -1 and hi >= sl):
                    rsn = "TRAIL" if is_trailed else "SL"
                    realized_eq += _close_all_remaining(pos, sl, half_cost_px, ts_t, rsn)
                    trades.append(_finalize_trade_record(pos, ts_t, d_str))
                    continue

                if md.is_h1_or_coarser and md.is_fri_liq[li]:
                    ref_px = md.fri_ref_px[li]
                    liq_px = ref_px if math.isfinite(ref_px) else cl
                    realized_eq += _close_all_remaining(pos, liq_px, half_cost_px, ts_t, "FRI_1545")
                    trades.append(_finalize_trade_record(pos, ts_t, d_str))
                    continue

                for tr in pos["tranches"]:
                    if tr["units"] > 0 and tr["tp_px"] is not None:
                        tp_px = tr["tp_px"]
                        if (d == 1 and hi >= tp_px) or (d == -1 and lo <= tp_px):
                            u_sh = tr["units"]
                            tr["units"] = 0
                            realized_eq += _close_tranche(
                                pos, tr["tier_idx"], u_sh, tp_px, half_cost_px, ts_t, f"TP{tr['tier_idx']}"
                            )
                if pos["rem_units"] == 0:
                    trades.append(_finalize_trade_record(pos, ts_t, d_str))
                    continue

                end_rsn: Optional[str] = None
                if wd == 4 and is_last_b:
                    end_rsn = "FRI_HALF_EOD"
                elif is_pre_wknd_b:
                    end_rsn = "WKND_HOLIDAY_EOD"
                elif pos["max_bars"] is not None and pos["bars_held"] >= int(pos["max_bars"]):
                    end_rsn = "TIME"
                elif close_at_end and t == T - 1:
                    end_rsn = "END_SAMPLE"

                if end_rsn is not None:
                    realized_eq += _close_all_remaining(pos, cl, half_cost_px, ts_t, end_rsn)
                    trades.append(_finalize_trade_record(pos, ts_t, d_str))
                    continue

                if pos["trail_mult"] > 0.0:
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

                survivors.append(pos)
            open_positions = survivors

        # Update last_close_by_sym for pairs without open positions on bar t
        for sym in symbols:
            li = local_idx_map[sym][t]
            if li >= 0:
                last_close_by_sym[sym] = mds[sym].c[li]

        # ------------------------------------------------------------------
        # STEP 4: Net-USD Cap & Weekend Crossing Assertions + Daily MTM Equity
        # ------------------------------------------------------------------
        long_usd_cnt = sum(1 for p in open_positions if p["usd_side"] == 1)
        short_usd_cnt = sum(1 for p in open_positions if p["usd_side"] == -1)
        max_long_usd_legs = max(max_long_usd_legs, long_usd_cnt)
        max_short_usd_legs = max(max_short_usd_legs, short_usd_cnt)
        assert long_usd_cnt <= max_same_side_usd_legs, f"Long USD cap breached: {long_usd_cnt}"
        assert short_usd_cnt <= max_same_side_usd_legs, f"Short USD cap breached: {short_usd_cnt}"

        if ((wd == 4 and is_last_b) or is_pre_wknd_b) and len(open_positions) > 0:
            weekend_crossings += len(open_positions)

        unreal_close = 0.0
        for p in open_positions:
            p_px = last_close_by_sym[p["symbol"]]
            u_cad = p["d"] * float(p["rem_units"]) * (p_px - p["entry_px"])
            unreal_close += _fx_cad_to_usd(u_cad, p_px, p["spec"]["quote_ccy"])
        daily_mtm[d_str] = realized_eq + unreal_close

    assert weekend_crossings == 0, f"Portfolio weekend crossings detected: {weekend_crossings}"

    eq_series = pd.Series(
        list(daily_mtm.values()),
        index=pd.DatetimeIndex(pd.to_datetime(list(daily_mtm.keys()))),
        name="equity",
        dtype=np.float64,
    ).sort_index() if daily_mtm else pd.Series(dtype=np.float64, name="equity")

    trades_df = pd.DataFrame(trades, columns=TRADE_COLUMNS) if trades else pd.DataFrame(columns=TRADE_COLUMNS)

    if not trades_df.empty:
        non_tr = trades_df["trail_mult"].to_numpy(dtype=np.float64) <= 0.0
        if np.any(non_tr):
            sl_mv = np.max(np.abs(
                trades_df.loc[non_tr, "final_sl_px"].to_numpy(dtype=np.float64)
                - trades_df.loc[non_tr, "sl_px"].to_numpy(dtype=np.float64)
            ))
            assert sl_mv < 1e-9, f"Non-trailing SL moved (breakeven violation): {sl_mv}"

    sum_net_pnl = float(trades_df["net_pnl"].sum()) if not trades_df.empty else 0.0
    end_eq = float(eq_series.iloc[-1]) if len(eq_series) > 0 else float(init_equity)
    if close_at_end or len(open_positions) == 0:
        reconcile_diff = abs(realized_eq - (init_equity + sum_net_pnl)) + abs(end_eq - realized_eq)
    else:
        reconcile_diff = abs(realized_eq - (init_equity + sum_net_pnl))
    assert reconcile_diff < 1e-5, f"Portfolio reconciliation failed: {reconcile_diff}"

    metrics = compute_fx_metrics(trades_df, eq_series, init_equity=init_equity)
    splits = split_pre_post_2020(trades_df, eq_series, init_equity=init_equity)
    metrics["pre_2020"] = splits["pre_2020"]
    metrics["post_2020"] = splits["post_2020"]

    per_pair_stats: Dict[str, Any] = {}
    for sym in symbols:
        sub = trades_df[trades_df["symbol"] == sym] if not trades_df.empty else pd.DataFrame()
        n_tr = int(len(sub))
        if n_tr > 0:
            pnls = sub["net_pnl"].to_numpy(dtype=np.float64)
            gp = float(np.sum(pnls[pnls > 0.0]))
            gl = float(-np.sum(pnls[pnls < 0.0]))
            pf_s = (999.0 if gp > 1e-12 else 0.0) if gl <= 1e-12 else float(gp / gl)
            per_pair_stats[sym] = {
                "trades": n_tr,
                "win_rate_pct": float(np.mean(pnls > 0.0) * 100.0),
                "pf": pf_s,
                "net_r": float(sub["r_mult"].sum()),
                "net_pnl_usd": float(np.sum(pnls)),
                "cost_usd": float(sub["cost_usd"].sum()),
                "swap_usd": float(sub["swap_usd"].sum()),
            }
        else:
            per_pair_stats[sym] = {
                "trades": 0,
                "win_rate_pct": 0.0,
                "pf": 0.0,
                "net_r": 0.0,
                "net_pnl_usd": 0.0,
                "cost_usd": 0.0,
                "swap_usd": 0.0,
            }

    return {
        "trades_df": trades_df,
        "eq_series": eq_series,
        "daily_rets": equity_to_daily_returns(eq_series, init_equity=init_equity),
        "metrics": metrics,
        "per_pair_stats": per_pair_stats,
        "reconcile_diff": float(reconcile_diff),
        "weekend_crossings": int(weekend_crossings),
        "max_long_usd_legs": int(max_long_usd_legs),
        "max_short_usd_legs": int(max_short_usd_legs),
        "blocked_usd_cap_entries": int(blocked_usd_cap_entries),
    }


# ---------------------------------------------------------------------------
# Independent M5 Sub-Bar Fill Parity Replayer (`verify_trades_on_sub_bars`)
# ---------------------------------------------------------------------------

def _reconstruct_fx_tranches(row: pd.Series, d: int, entry_px: float, sl_dist: float, atr_entry: float, total_units: int) -> List[Dict[str, Any]]:
    if "tp_tiers_json" in row.index and pd.notna(row["tp_tiers_json"]) and str(row["tp_tiers_json"]).strip():
        spec = json.loads(str(row["tp_tiers_json"]))
        tranches = [
            {
                "tier_idx": int(item["tier_idx"]),
                "tp_px": None if item.get("tp_px") is None else float(item["tp_px"]),
                "units": int(item["units"]),
            }
            for item in spec
        ]
        if sum(t["units"] for t in tranches) == total_units:
            return tranches

    tp_mode = str(row["tp_mode"]) if ("tp_mode" in row.index and pd.notna(row["tp_mode"])) else "r"
    parsed = parse_tp_tiers(tp_tiers=None)
    unit = sl_dist if tp_mode == "r" else (atr_entry if atr_entry > 1e-6 else sl_dist)
    return [
        {
            "tier_idx": tier_idx,
            "tp_px": None if mult is None else max(1e-5, entry_px + d * mult * unit),
            "units": total_units if idx == 0 else 0,
        }
        for idx, (tier_idx, mult, _) in enumerate(parsed)
    ]


def verify_trades_on_sub_bars(
    trades_df: pd.DataFrame,
    sub_dfs: Union[pd.DataFrame, Dict[str, pd.DataFrame]],
    *,
    default_symbol: Optional[str] = None,
    cost_mult: float = 1.0,
    swap_mult: float = 1.0,
    init_equity: float = 100000.0,
    max_entry_align_minutes: int = 90,
    r_agree_tol: float = 0.25,
) -> Dict[str, Any]:
    """
    Independent M5 Worst-Case Sub-Bar Fill Parity Replayer.
    Replays every covered trade from `trades_df` on M5 sub-bars (accepts either a single
    `sub_df` DataFrame or `{symbol: sub_df}` dict), enforcing SL strictly before TP,
    zero breakeven, exact 21:00 UTC 3x Wed swap, `intraday_flat_utc`, and `FRI_1545` open fills.
    Computes `pct_trade_agreement`, `pct_reason_match`, `pct_sign_match`, and audited `net_r`/`pf`/`max_dd_pct`.
    """
    if trades_df is None or trades_df.empty:
        return {
            "net_r": 0.0,
            "pf": 0.0,
            "max_dd_pct": 0.0,
            "pct_trade_agreement": 100.0,
            "summary": {
                "total_parent_trades": 0,
                "covered_trades": 0,
                "uncovered_trades": 0,
                "net_r": 0.0,
                "parent_net_r": 0.0,
                "diff_net_r": 0.0,
                "pf": 0.0,
                "parent_pf": 0.0,
                "max_dd_pct": 0.0,
                "win_rate_pct": 0.0,
                "pct_trade_agreement": 100.0,
                "pct_reason_match": 100.0,
                "pct_sign_match": 100.0,
                "mean_abs_diff_r": 0.0,
            },
            "per_trade_df": pd.DataFrame(),
            "eq_series": pd.Series(dtype=np.float64),
        }

    md_map: Dict[str, FXMarketData] = {}
    if isinstance(sub_dfs, dict):
        for s_k, s_df in sub_dfs.items():
            if s_df is not None and not s_df.empty:
                md_map[str(s_k).upper()] = prepare_fx_market_data(s_df, str(s_k).upper(), fri_1545_ref=None)
    else:
        sym_0 = (
            str(default_symbol).upper()
            if default_symbol is not None
            else (str(trades_df["symbol"].iloc[0]).upper() if "symbol" in trades_df.columns else "EURUSD")
        )
        if sub_dfs is not None and not sub_dfs.empty:
            md_map[sym_0] = prepare_fx_market_data(sub_dfs, sym_0, fri_1545_ref=None)

    max_align_ns = int(max_entry_align_minutes * 60 * 1_000_000_000)
    audit_rows: List[Dict[str, Any]] = []
    uncovered = 0
    covered_first_eq: Optional[float] = None
    equity_events: List[Tuple[pd.Timestamp, float]] = []

    for row_idx, row in trades_df.iterrows():
        sym = str(row["symbol"]).upper() if ("symbol" in row.index and pd.notna(row["symbol"])) else (
            str(default_symbol).upper() if default_symbol is not None else next(iter(md_map.keys()), "EURUSD")
        )
        md = md_map.get(sym)
        if md is None or md.n == 0:
            uncovered += 1
            continue

        entry_ts = pd.Timestamp(row["entry_time"])
        entry_ts = entry_ts.tz_localize("UTC") if entry_ts.tzinfo is None else entry_ts.tz_convert("UTC")
        entry_ns = int(entry_ts.as_unit("ns").value)

        sub_times_ns = md.times_ns
        if entry_ns < int(sub_times_ns[0]) - max_align_ns or entry_ns > int(sub_times_ns[-1]):
            uncovered += 1
            continue
        start_k = int(np.searchsorted(sub_times_ns, entry_ns, side="left"))
        if start_k >= md.n or (int(sub_times_ns[start_k]) - entry_ns > max_align_ns):
            uncovered += 1
            continue

        spec = md.spec
        half_cost_px = 0.5 * float(spec["cost_1x_pips"]) * float(cost_mult) * float(spec["pip_size"])
        d = int(row["direction"])
        total_units = int(row["total_units"])
        init_sl_px = float(row["sl_px"])
        atr_entry = float(row["atr_entry"])
        trail_mult = float(row["trail_mult"]) if ("trail_mult" in row.index and pd.notna(row["trail_mult"])) else 0.0
        intra_utc = int(row["intraday_flat_utc"]) if ("intraday_flat_utc" in row.index and pd.notna(row["intraday_flat_utc"])) else None

        max_bars_end_ts = pd.NaT
        if "max_bars_end_time" in row.index and pd.notna(row["max_bars_end_time"]):
            max_bars_end_ts = pd.Timestamp(row["max_bars_end_time"])
            max_bars_end_ts = max_bars_end_ts.tz_localize("UTC") if max_bars_end_ts.tzinfo is None else max_bars_end_ts.tz_convert("UTC")

        exit_sig_ts = pd.NaT
        if "exit_signal_time" in row.index and pd.notna(row["exit_signal_time"]):
            exit_sig_ts = pd.Timestamp(row["exit_signal_time"])
            exit_sig_ts = exit_sig_ts.tz_localize("UTC") if exit_sig_ts.tzinfo is None else exit_sig_ts.tz_convert("UTC")

        raw_entry = md.o[start_k]
        entry_px = raw_entry + d * half_cost_px
        sl_dist = float(row["sl_dist"]) if ("sl_dist" in row.index and pd.notna(row["sl_dist"]) and float(row["sl_dist"]) > 0.0) else abs(entry_px - init_sl_px)
        risk_usd = float(row["risk_usd"]) if ("risk_usd" in row.index and pd.notna(row["risk_usd"]) and float(row["risk_usd"]) > 0.0) else (
            float(total_units) * (sl_dist if spec["quote_ccy"] == "USD" else sl_dist / max(entry_px, 1e-12))
        )

        if covered_first_eq is None:
            covered_first_eq = float(row["entry_equity"]) if ("entry_equity" in row.index and pd.notna(row["entry_equity"])) else float(init_equity)

        tranches = _reconstruct_fx_tranches(row, d, entry_px, sl_dist, atr_entry, total_units)
        pos = {
            "symbol": sym,
            "spec": spec,
            "d": d,
            "raw_entry_px": raw_entry,
            "entry_px": entry_px,
            "init_sl_px": init_sl_px,
            "sl_px": init_sl_px,
            "best_p": raw_entry,
            "entry_time_ns": int(sub_times_ns[start_k]),
            "last_roll_ts_ns": int(sub_times_ns[start_k]),
            "entry_utc_date_int": md.utc_date_int[start_k],
            "total_units": total_units,
            "rem_units": total_units,
            "swap_usd": 0.0,
            "roll_nights": 0,
            "tranches": tranches,
            "fills": [],
        }

        sub_exit_ts = md.times_list[start_k]
        for k in range(start_k, md.n):
            op, hi, lo, cl = md.o[k], md.h[k], md.l[k], md.c[k]
            ts_k = md.times_list[k]
            ts_ns_k = int(sub_times_ns[k])
            prev_ns_k = int(sub_times_ns[k - 1]) if k > 0 else (ts_ns_k - 1)
            u_wd = md.utc_wd[k]
            u_mins = md.utc_mins[k]
            u_d_int = md.utc_date_int[k]
            wd = md.ny_wd[k]
            mins = md.ny_mins[k]
            is_last_b = md.is_last_of_ny_day[k]
            sl = pos["sl_px"]
            is_trailed = (sl != pos["init_sl_px"])

            if k > start_k:
                if (d == 1 and op <= sl) or (d == -1 and op >= sl):
                    _close_all_remaining(pos, op, half_cost_px, ts_k, "TRAIL_GAP" if is_trailed else "SL_GAP")
                    sub_exit_ts = ts_k
                    break
                if wd == 4 and mins >= 945:
                    _close_all_remaining(pos, op, half_cost_px, ts_k, "FRI_1545")
                    sub_exit_ts = ts_k
                    break
                if intra_utc is not None and (u_mins >= intra_utc * 60 or u_d_int != pos["entry_utc_date_int"]):
                    _close_all_remaining(pos, op, half_cost_px, ts_k, "INTRA_UTC")
                    sub_exit_ts = ts_k
                    break

                _apply_rollover_swap(pos, ts_ns_k, prev_ns_k, u_wd, op, swap_mult)

                for tr in pos["tranches"]:
                    if tr["units"] > 0 and tr["tp_px"] is not None:
                        tp_px = tr["tp_px"]
                        if (d == 1 and op >= tp_px) or (d == -1 and op <= tp_px):
                            u_sh = tr["units"]
                            tr["units"] = 0
                            _close_tranche(pos, tr["tier_idx"], u_sh, op, half_cost_px, ts_k, f"TP{tr['tier_idx']}_GAP")
                if pos["rem_units"] == 0:
                    sub_exit_ts = ts_k
                    break

                if pd.notna(exit_sig_ts) and ts_k >= exit_sig_ts:
                    _close_all_remaining(pos, op, half_cost_px, ts_k, "SIGNAL")
                    sub_exit_ts = ts_k
                    break
            else:
                if (d == 1 and op <= sl) or (d == -1 and op >= sl):
                    _close_all_remaining(pos, op, half_cost_px, ts_k, "SL_GAP")
                    sub_exit_ts = ts_k
                    break

            # Intrabar SL STRICTLY BEFORE TP (zero breakeven)
            if (d == 1 and lo <= sl) or (d == -1 and hi >= sl):
                _close_all_remaining(pos, sl, half_cost_px, ts_k, "TRAIL" if is_trailed else "SL")
                sub_exit_ts = ts_k
                break

            for tr in pos["tranches"]:
                if tr["units"] > 0 and tr["tp_px"] is not None:
                    tp_px = tr["tp_px"]
                    if (d == 1 and hi >= tp_px) or (d == -1 and lo <= tp_px):
                        u_sh = tr["units"]
                        tr["units"] = 0
                        _close_tranche(pos, tr["tier_idx"], u_sh, tp_px, half_cost_px, ts_k, f"TP{tr['tier_idx']}")
            if pos["rem_units"] == 0:
                sub_exit_ts = ts_k
                break

            end_rsn: Optional[str] = None
            if wd == 4 and is_last_b:
                end_rsn = "FRI_HALF_EOD"
            elif md.is_pre_wknd_holiday[k]:
                end_rsn = "WKND_HOLIDAY_EOD"
            elif pd.notna(max_bars_end_ts) and (ts_k + md.bar_delta >= max_bars_end_ts):
                end_rsn = "TIME"
            elif k == md.n - 1:
                end_rsn = "END_SAMPLE"

            if end_rsn is not None:
                _close_all_remaining(pos, cl, half_cost_px, ts_k, end_rsn)
                sub_exit_ts = ts_k
                break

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

        sub_net_pnl = sum(float(f["net_price_pnl"]) for f in pos["fills"]) + float(pos["swap_usd"])
        sub_r = float(sub_net_pnl / risk_usd) if risk_usd > 1e-12 else 0.0
        sub_reason = "+".join(str(f["reason"]) for f in pos["fills"])
        parent_pnl = float(row["net_pnl"]) if ("net_pnl" in row.index and pd.notna(row["net_pnl"])) else 0.0
        parent_r = float(row["r_mult"]) if ("r_mult" in row.index and pd.notna(row["r_mult"])) else 0.0
        parent_reason = str(row["exit_reason"]) if ("exit_reason" in row.index and pd.notna(row["exit_reason"])) else ""

        for f in pos["fills"]:
            equity_events.append((pd.Timestamp(f["exit_time"]), float(f["net_price_pnl"])))
        if abs(pos["swap_usd"]) > 0.0:
            equity_events.append((sub_exit_ts, float(pos["swap_usd"])))

        r_agree = abs(sub_r - parent_r) <= r_agree_tol
        sign_agree = (sub_r > 0 and parent_r > 0) or (sub_r < 0 and parent_r < 0) or (abs(sub_r - parent_r) <= 1e-6)
        reason_match = (sub_reason == parent_reason)
        trade_agree = bool(r_agree and sign_agree)

        audit_rows.append({
            "trade_id": int(row["trade_id"]) if "trade_id" in row.index else int(row_idx),
            "symbol": sym,
            "entry_time": entry_ts,
            "sub_entry_time": md.times_list[start_k],
            "parent_exit_time": row["exit_time"] if "exit_time" in row.index else pd.NaT,
            "sub_exit_time": sub_exit_ts,
            "direction": d,
            "parent_r": parent_r,
            "sub_r": sub_r,
            "diff_r": sub_r - parent_r,
            "parent_pnl": parent_pnl,
            "sub_pnl": sub_net_pnl,
            "parent_reason": parent_reason,
            "sub_reason": sub_reason,
            "reason_match": reason_match,
            "sign_match": sign_agree,
            "trade_agree": trade_agree,
        })

    per_trade_df = pd.DataFrame(audit_rows)
    if per_trade_df.empty:
        return verify_trades_on_sub_bars(pd.DataFrame(), sub_dfs)

    base_eq = covered_first_eq if (covered_first_eq is not None and covered_first_eq > 0.0) else float(init_equity)
    equity_events.sort(key=lambda x: x[0])
    eq_ts, eq_vals = [], []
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
    pct_agree = float(per_trade_df["trade_agree"].mean() * 100.0)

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
        "pct_trade_agreement": pct_agree,
        "pct_reason_match": float(per_trade_df["reason_match"].mean() * 100.0),
        "pct_sign_match": float(per_trade_df["sign_match"].mean() * 100.0),
        "mean_abs_diff_r": float(np.mean(np.abs(per_trade_df["diff_r"].to_numpy(dtype=np.float64)))),
    }

    return {
        "net_r": sub_net_r,
        "pf": sub_pf,
        "max_dd_pct": max_dd_pct,
        "pct_trade_agreement": pct_agree,
        "summary": summary,
        "per_trade_df": per_trade_df,
        "eq_series": sub_eq_s,
    }
