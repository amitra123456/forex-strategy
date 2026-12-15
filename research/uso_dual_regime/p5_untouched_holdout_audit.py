r"""
Phase 5 / Stage 4: Sealed Untouched Holdout (`2024-07-01 .. 2026-11-25`) &
8-Point Skeptical Due Diligence Audit
=========================================================================
Unseals `2024-07-01 .. 2026-11-25` ONCE using the EXACT frozen Dev champion
specification (`data/uso_dual_regime/locked_champion_spec.json`,
`USO_DUAL_REGIME_4S_T1_C1_E1_E2_CODIR_E2_HYBRID`).

ZERO parameter edits, ZERO re-tuning, ZERO sleeve swaps, ZERO threshold changes.
Reports the exact empirical Holdout truth honestly across all 8 skeptical audits:

  1. Zero Backward Contamination Check (`end_ts=None` vs Stage 3 Dev parquets: `max|diff| == 0.0`)
  2. One-Shot Untouched Holdout (`2024-07-01 .. 2026-11-25`, fresh $100k) at `1x/2x/3x` costs
     + Live Benchmarks (`USO 80h 18%`, `50% trail4`, `50% TP123`)
     + Pre-Registered Target 1/2/3 Holdout Ablation (`E0_NoTP123`, `E1_Fixed_TP123`, Locked `E2_Hybrid`, `exclBlock`)
     + `enforce_mtm_notional_ceiling=True` check at `2x`
     + Full weekly return distribution & per-sleeve attribution
  3. High-Resolution Sub-Bar Parity Verification (`USO_M5` 100% Holdout + `USO_M1` trailing ~12M)
  4. Full Era (`Pre-2020`, `Post-2020 Dev`, `Holdout`, `Trailing 12M`, `Full 2014-2026`) &
     Year-by-Year (`2014..2026`) Stability at `1x` & `2x`
  5. Statistical Placebo / Null Tests (`200x` Circular Time-Shift + `200x` Random Sign-Flip,
     seed `20261125`, `2x` cost = 10 bps) on BOTH Untouched Holdout AND Full `2014–2026`
  6. 1-Bar Execution Delay Stress (`t+1 -> t+2`) on Untouched Holdout (`1x` & `2x`)
  7. ±15% Parameter Perturbation Sensitivity on Untouched Holdout (`1x` & `2x`)
  8. Live Desk Marginal Portfolio Impact (`2024-07-01 .. 2026-11-25`, strictly local cached data)

Outputs:
  - `data/uso_dual_regime/phase5_due_diligence_summary.json`
  - `data/uso_dual_regime/phase5_holdout_trades.parquet`
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RESEARCH_DIR = PROJECT_ROOT / "research" / "uso_dual_regime"
DATA_DIR = PROJECT_ROOT / "data" / "uso_dual_regime"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(RESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(RESEARCH_DIR))

from uso_features import build_uso_h1_features  # noqa: E402
from uso_portfolio_engine import (  # noqa: E402
    PortfolioClockData,
    SleeveSpec,
    align_h1_signals_to_m15_open,
    align_m15_signals_to_m15_open,
    prepare_portfolio_clock,
    simulate_portfolio,
    verify_portfolio_on_sub_bars,
)
from uso_sim_core import compute_sim_metrics, simulate_uso  # noqa: E402
from uso_sleeve_signals import (  # noqa: E402
    build_all_sleeve_signals,
    deterministic_mon_thu_next_bar_mask,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
EVAL_START_UTC = pd.Timestamp("2014-01-01", tz="UTC")
POST20_START_UTC = pd.Timestamp("2020-05-01", tz="UTC")
HOLDOUT_START_UTC = pd.Timestamp("2024-07-01", tz="UTC")
TRAILING_12M_START_UTC = pd.Timestamp("2025-11-25", tz="UTC")

INIT_EQUITY = 100000.0
PLACEBO_SEED = 20261125
N_PLACEBO_TRIALS = 200

LOCKED_SPEC_PATH = DATA_DIR / "locked_champion_spec.json"
OUT_SUMMARY_PATH = DATA_DIR / "phase5_due_diligence_summary.json"
OUT_TRADES_PATH = DATA_DIR / "phase5_holdout_trades.parquet"


# ---------------------------------------------------------------------------
# Helpers: JSON Sanitization, Weekly Distribution, Yearly Breakdown
# ---------------------------------------------------------------------------

def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        if not math.isfinite(v):
            return None
        return round(v, 6)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    if obj is None or isinstance(obj, (str, int)):
        return obj
    if pd.isna(obj):
        return None
    return str(obj)


def _assert_no_nan_inf(obj: Any, path: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nan_inf(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_no_nan_inf(v, f"{path}[{i}]")
    elif isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"


def _weekly_distribution(eq_series: pd.Series, init_equity: float = INIT_EQUITY) -> Dict[str, Any]:
    if eq_series is None or len(eq_series) == 0:
        return {
            "n_weeks": 0, "mean_wk_pct": 0.0, "median_wk_pct": 0.0, "std_wk_pct": 0.0,
            "pct_pos_weeks": 0.0, "best_week_pct": 0.0, "worst_week_pct": 0.0,
            "p05_week_pct": 0.0, "p95_week_pct": 0.0,
        }
    daily = eq_series.dropna().astype(np.float64).sort_index()
    wk_eq = daily.resample("W-FRI").last().ffill()
    wk_anchor = pd.concat([pd.Series([init_equity], index=[wk_eq.index[0] - pd.Timedelta(days=7)]), wk_eq])
    wk_rets = wk_anchor.pct_change().dropna().to_numpy(dtype=np.float64) * 100.0
    return {
        "n_weeks": int(len(wk_rets)),
        "mean_wk_pct": float(np.mean(wk_rets)),
        "median_wk_pct": float(np.median(wk_rets)),
        "std_wk_pct": float(np.std(wk_rets, ddof=1)) if len(wk_rets) > 1 else 0.0,
        "pct_pos_weeks": float(np.mean(wk_rets > 0.0) * 100.0),
        "best_week_pct": float(np.max(wk_rets)),
        "worst_week_pct": float(np.min(wk_rets)),
        "p05_week_pct": float(np.percentile(wk_rets, 5)),
        "p95_week_pct": float(np.percentile(wk_rets, 95)),
    }


def _pack_sim_result(res: Dict[str, Any], include_per_sleeve: bool = True) -> Dict[str, Any]:
    m = res["metrics"]
    wk = _weekly_distribution(res["eq_series"])
    out: Dict[str, Any] = {
        "trades": m["trades"],
        "win_rate_pct": m["win_rate_pct"],
        "pf": m["pf"],
        "net_r": m["net_r"],
        "avg_r": m["avg_r"],
        "total_ret_pct": m["total_ret_pct"],
        "cagr_pct": m["cagr_pct"],
        "sharpe": m["sharpe"],
        "calmar": m["calmar"],
        "max_dd_pct": m["max_dd_pct"],
        "avg_actual_risk_pct": m["avg_actual_risk_pct"],
        "avg_hold_bars": m["avg_hold_bars"],
        "net_pnl_usd": m["net_pnl_usd"],
        "end_equity": m["end_equity"],
        "tp1_hit_rate_pct": m["tp1_hit_rate_pct"],
        "tp2_hit_rate_pct": m["tp2_hit_rate_pct"],
        "tp3_hit_rate_pct": m["tp3_hit_rate_pct"],
        "weekly_dist": wk,
        "governance": res["governance"],
    }
    if include_per_sleeve:
        out["per_sleeve"] = res["per_sleeve"]
    return out


def _assert_permanent_directives(res: Dict[str, Any], max_notional: float = 0.50, max_risk: float = 1.00) -> None:
    g = res["governance"]
    assert g["breakeven_enabled"] is False, "Breakeven enabled violation!"
    assert g["weekend_crossings"] == 0, f"Weekend crossings={g['weekend_crossings']}"
    assert g["opposite_dir_violations"] == 0, f"Opposite dir violations={g['opposite_dir_violations']}"
    assert g["max_entry_gross_notional_frac"] <= max_notional + 1e-6, (
        f"Entry gross notional breach: {g['max_entry_gross_notional_frac']}"
    )
    assert res["reconcile_diff"] < 1e-4, f"Reconcile diff breach: {res['reconcile_diff']}"
    tdf = res["trades_df"]
    if not tdf.empty:
        max_r = float(tdf["actual_risk_pct"].max())
        assert max_r <= max_risk + 1e-4, f"Max trade risk breach: {max_r:.4f}%"
        # Verify zero ISO week crossings on trade ledger directly
        ent_ny = pd.to_datetime(tdf["entry_time"], utc=True).dt.tz_convert("America/New_York")
        ext_ny = pd.to_datetime(tdf["exit_time"], utc=True).dt.tz_convert("America/New_York")
        ent_wk = ent_ny.dt.isocalendar()
        ext_wk = ext_ny.dt.isocalendar()
        wk_cross = int(((ent_wk.year != ext_wk.year) | (ent_wk.week != ext_wk.week)).sum())
        assert wk_cross == 0, f"Direct ledger ISO-week weekend crossings={wk_cross}"


def _yearly_table(trades_df: pd.DataFrame, eq_series: pd.Series) -> Tuple[Dict[str, Any], int, int]:
    if trades_df.empty:
        return {}, 0, 0
    tdf = trades_df.copy()
    tdf["yr"] = pd.to_datetime(tdf["entry_ny_date"]).dt.year
    eq = eq_series.sort_index()
    yr_eq_rets: Dict[int, float] = {}
    if len(eq) > 0:
        eq_yr_end = eq.groupby(eq.index.year).last()
        prev_eq = INIT_EQUITY
        for yr, val in eq_yr_end.items():
            yr_eq_rets[int(yr)] = float((val / prev_eq - 1.0) * 100.0) if prev_eq > 0 else 0.0
            prev_eq = float(val)
    out: Dict[str, Any] = {}
    pos = 0
    for yr, grp in tdf.groupby("yr"):
        y_i = int(yr)
        net_pnl = float(grp["net_pnl"].sum())
        if net_pnl > 0.0:
            pos += 1
        out[str(y_i)] = {
            "trades": int(len(grp)),
            "win_rate_pct": float((grp["net_pnl"] > 0.0).mean() * 100.0),
            "net_r": float(grp["r_mult"].sum()),
            "net_pnl_usd": net_pnl,
            "eq_ret_pct": yr_eq_rets.get(y_i, 0.0),
        }
    return out, pos, len(out)


def _spec_from_locked_dict(d: Dict[str, Any]) -> SleeveSpec:
    tp_raw = d["tp_tiers"]
    tp_tiers = None if tp_raw is None else [(None if t[0] is None else float(t[0]), float(t[1])) for t in tp_raw]
    return SleeveSpec(
        name=str(d["name"]),
        timeframe=str(d["timeframe"]),
        regime_tag=str(d["regime_tag"]),
        sl_atr_mult=float(d["sl_atr_mult"]),
        tp_tiers=tp_tiers,
        tp_mode=str(d.get("tp_mode", "r")),
        trail_mult=None if d.get("trail_mult") is None else float(d["trail_mult"]),
        max_bars=None if d.get("max_bars") is None else int(d["max_bars"]),
        intraday_flat=bool(d.get("intraday_flat", False)),
        risk_pct=float(d["risk_pct"]),
        max_notional_frac=float(d["max_notional_frac"]),
        atr_col=d.get("atr_col"),
        signal_col=str(d.get("signal_col", d["name"])),
    )


# ---------------------------------------------------------------------------
# Fast Pre-Aligned Mapping Helpers for Placebos (200x Shift + 200x Sign-Flip)
# ---------------------------------------------------------------------------

def _build_h1_index_map(clock: PortfolioClockData, h1_slice: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns `(src_i, dst_m, atr_exec)` mapping `h1_slice` bar `i` -> M15 execution bar `dst_m`."""
    h1_times = pd.DatetimeIndex(pd.to_datetime(h1_slice["time"], utc=True)).as_unit("ns")
    h1_ns = h1_times.asi8.astype(np.int64)
    h1_atr = h1_slice["atr14"].to_numpy(dtype=np.float64)
    n_h1 = len(h1_slice)
    n_m15 = clock.n
    atr_exec = np.full(n_m15, np.nan, dtype=np.float64)
    if n_h1 < 2 or n_m15 == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64), atr_exec

    next_h1_ns = h1_ns[1:]
    m_idx = np.searchsorted(clock.times_ns, next_h1_ns, side="left")
    one_hour_ns = int(3600 * 1e9)
    valid_i = np.where(m_idx < n_m15)[0]
    m_cand = m_idx[valid_i]
    keep = ((clock.times_ns[m_cand] - next_h1_ns[valid_i]) < one_hour_ns) & (
        clock.times_ns[m_cand] >= (h1_ns[valid_i] + one_hour_ns)
    )
    src_i = valid_i[keep]
    dst_m = m_cand[keep]
    atr_exec[dst_m] = h1_atr[src_i]
    return src_i, dst_m, atr_exec


def _flip_signal_clusters(sig_arr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Randomly flips the sign (+1/-1, p=0.5) of each contiguous non-zero signal cluster,
    preserving exact entry timestamps and persistence structure.
    """
    out = np.zeros_like(sig_arr, dtype=np.int8)
    n = len(sig_arr)
    i = 0
    while i < n:
        v = sig_arr[i]
        if v == 0:
            i += 1
            continue
        j = i + 1
        while j < n and sig_arr[j] == v:
            j += 1
        coin = np.int8(1 if rng.random() < 0.5 else -1)
        out[i:j] = coin
        i = j
    return out


def run_placebo_suite(
    label: str,
    clock: PortfolioClockData,
    h1_slice: pd.DataFrame,
    m15_slice: pd.DataFrame,
    specs: Sequence[SleeveSpec],
    pf_kw: Dict[str, Any],
    actual_res_2x: Dict[str, Any],
    *,
    n_trials: int = N_PLACEBO_TRIALS,
    seed: int = PLACEBO_SEED,
) -> Dict[str, Any]:
    """
    Runs 200x Circular Time-Shift + 200x Random Sign-Flip placebo tests at 2x cost (10 bps):
      - Circular Shift: independently rolls H1 signals (`sig_t1`, `sig_c1`) by random offset >= 50 H1 bars,
        and independently rolls EIA signals (`sig_e1`, `sig_e2`) across the slice's exact EIA release-bar
        event indices (random offset >= 5 EIA events) so EIA release timing stays realistic!
      - Random Sign-Flip: flips every non-zero signal cluster / EIA event randomly (+/-1, p=0.5),
        preserving exact entry timestamps, ATR stops, and Target 1/2/3 exits!
    """
    rng = np.random.default_rng(seed)
    n_m15 = clock.n
    n_h1 = len(h1_slice)

    src_i, dst_m, h1_atr_exec = _build_h1_index_map(clock, h1_slice)
    m15_atr_raw = m15_slice["atr14_m15"].to_numpy(dtype=np.float64)
    m15_atr_exec = np.full(n_m15, np.nan, dtype=np.float64)
    m15_atr_exec[1:] = m15_atr_raw[:-1]

    exec_atrs = {
        "sig_t1": h1_atr_exec,
        "sig_c1": h1_atr_exec,
        "sig_e1": m15_atr_exec,
        "sig_e2": m15_atr_exec,
    }

    base_h1_t1 = h1_slice["sig_t1"].to_numpy(dtype=np.int8)
    base_h1_c1 = h1_slice["sig_c1"].to_numpy(dtype=np.int8)
    base_m15_e1 = m15_slice["sig_e1"].to_numpy(dtype=np.int8)
    base_m15_e2 = m15_slice["sig_e2"].to_numpy(dtype=np.int8)

    # Exact EIA release-bar indices in `m15_slice` for fair circular event-shift null
    is_eia_rel = (
        (m15_slice["is_eia_day"].to_numpy() == 1)
        & (m15_slice["mins_since_eia"].to_numpy(dtype=np.float64) >= 0.0)
        & (m15_slice["mins_since_eia"].to_numpy(dtype=np.float64) < 15.0)
    )
    eia_idx = np.where(is_eia_rel)[0]
    e1_events = base_m15_e1[eia_idx].copy()
    e2_events = base_m15_e2[eia_idx].copy()
    n_eia = len(eia_idx)

    actual_sh = float(actual_res_2x["metrics"]["sharpe"])
    actual_r = float(actual_res_2x["metrics"]["net_r"])

    # --- 1. Circular Time-Shift (200x) ---
    shift_sh = np.zeros(n_trials, dtype=np.float64)
    shift_r = np.zeros(n_trials, dtype=np.float64)
    for k in range(n_trials):
        off_t1 = int(rng.integers(50, max(51, n_h1 - 50)))
        off_c1 = int(rng.integers(50, max(51, n_h1 - 50)))
        r_t1 = np.roll(base_h1_t1, off_t1)
        r_c1 = np.roll(base_h1_c1, off_c1)

        ex_t1 = np.zeros(n_m15, dtype=np.int8)
        ex_c1 = np.zeros(n_m15, dtype=np.int8)
        ex_t1[dst_m] = r_t1[src_i]
        ex_c1[dst_m] = r_c1[src_i]

        ex_e1 = np.zeros(n_m15, dtype=np.int8)
        ex_e2 = np.zeros(n_m15, dtype=np.int8)
        if n_eia > 10:
            off_e1 = int(rng.integers(5, n_eia - 5))
            off_e2 = int(rng.integers(5, n_eia - 5))
            m_e1 = np.zeros(n_m15, dtype=np.int8)
            m_e2 = np.zeros(n_m15, dtype=np.int8)
            m_e1[eia_idx] = np.roll(e1_events, off_e1)
            m_e2[eia_idx] = np.roll(e2_events, off_e2)
            ex_e1[1:] = m_e1[:-1]
            ex_e2[1:] = m_e2[:-1]

        res = simulate_portfolio(
            clock, specs,
            prealigned_exec_signals={"sig_t1": ex_t1, "sig_c1": ex_c1, "sig_e1": ex_e1, "sig_e2": ex_e2},
            prealigned_exec_atrs=exec_atrs,
            cost_mult=2.0,
            **pf_kw,
        )
        shift_sh[k] = float(res["metrics"]["sharpe"])
        shift_r[k] = float(res["metrics"]["net_r"])

    # --- 2. Random Sign-Flip (200x) ---
    flip_sh = np.zeros(n_trials, dtype=np.float64)
    flip_r = np.zeros(n_trials, dtype=np.float64)
    for k in range(n_trials):
        f_t1 = _flip_signal_clusters(base_h1_t1, rng)
        f_c1 = _flip_signal_clusters(base_h1_c1, rng)
        f_e1 = _flip_signal_clusters(base_m15_e1, rng)
        f_e2 = _flip_signal_clusters(base_m15_e2, rng)

        ex_t1 = np.zeros(n_m15, dtype=np.int8)
        ex_c1 = np.zeros(n_m15, dtype=np.int8)
        ex_t1[dst_m] = f_t1[src_i]
        ex_c1[dst_m] = f_c1[src_i]

        ex_e1 = np.zeros(n_m15, dtype=np.int8)
        ex_e2 = np.zeros(n_m15, dtype=np.int8)
        ex_e1[1:] = f_e1[:-1]
        ex_e2[1:] = f_e2[:-1]

        res = simulate_portfolio(
            clock, specs,
            prealigned_exec_signals={"sig_t1": ex_t1, "sig_c1": ex_c1, "sig_e1": ex_e1, "sig_e2": ex_e2},
            prealigned_exec_atrs=exec_atrs,
            cost_mult=2.0,
            **pf_kw,
        )
        flip_sh[k] = float(res["metrics"]["sharpe"])
        flip_r[k] = float(res["metrics"]["net_r"])

    def _summarize_null(arr_sh: np.ndarray, arr_r: np.ndarray) -> Dict[str, Any]:
        p_sh = float((1 + int(np.sum(arr_sh >= actual_sh))) / (n_trials + 1))
        p_r = float((1 + int(np.sum(arr_r >= actual_r))) / (n_trials + 1))
        return {
            "n_trials": n_trials,
            "actual_sharpe_2x": actual_sh,
            "null_sharpe_mean": float(np.mean(arr_sh)),
            "null_sharpe_std": float(np.std(arr_sh, ddof=1)),
            "null_sharpe_p95": float(np.percentile(arr_sh, 95)),
            "p_value_sharpe_2x": p_sh,
            "actual_net_r_2x": actual_r,
            "null_net_r_mean": float(np.mean(arr_r)),
            "null_net_r_std": float(np.std(arr_r, ddof=1)),
            "null_net_r_p95": float(np.percentile(arr_r, 95)),
            "p_value_net_r_2x": p_r,
        }

    out = {
        "window": label,
        "seed": seed,
        "cost_bps_rt": 10.0,
        "n_eia_events_in_window": int(n_eia),
        "circular_time_shift": _summarize_null(shift_sh, shift_r),
        "random_sign_flip": _summarize_null(flip_sh, flip_r),
    }
    print(f"  [Placebo {label:14s}] Shift: p(Sh)={out['circular_time_shift']['p_value_sharpe_2x']:.4f} "
          f"(act={actual_sh:+.2f} vs null_p95={out['circular_time_shift']['null_sharpe_p95']:+.2f}), "
          f"p(NetR)={out['circular_time_shift']['p_value_net_r_2x']:.4f} | "
          f"SignFlip: p(Sh)={out['random_sign_flip']['p_value_sharpe_2x']:.4f} "
          f"(null_p95={out['random_sign_flip']['null_sharpe_p95']:+.2f}), "
          f"p(NetR)={out['random_sign_flip']['p_value_net_r_2x']:.4f}")
    return out


# ---------------------------------------------------------------------------
# Point 8: Live Desk Marginal Portfolio Impact (Strictly Local Cached Data)
# ---------------------------------------------------------------------------

def _load_daily_close_series(path: Path, col: str = "close") -> Optional[pd.Series]:
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    if "ny_date" in df.columns:
        idx = pd.to_datetime(df["ny_date"])
    elif "macro_date" in df.columns:
        idx = pd.to_datetime(df["macro_date"])
    elif "time" in df.columns:
        t = df["time"]
        if pd.api.types.is_numeric_dtype(t):
            idx = pd.to_datetime(t, unit="s", utc=True).dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None)
        else:
            idx = pd.to_datetime(t, utc=True).dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None)
    else:
        return None
    if col not in df.columns:
        return None
    s = pd.Series(df[col].to_numpy(dtype=np.float64), index=pd.DatetimeIndex(idx)).groupby(level=0).last().sort_index()
    return s.dropna()


def _simulate_80h_sleeve_local(
    path: Path,
    asset_class: str,
    start_utc: pd.Timestamp,
    end_utc: pd.Timestamp,
    cost_bps_rt: float = 5.0,
) -> Optional[pd.Series]:
    """
    Replicates live `trading/cross_asset_80h_breakout_bot.py` on a locally cached H1 or M15 parquet
    over `[start_utc .. end_utc]` and returns its daily equity return series (`0.8%` risk, `18%` ETF cap
    or `100%` FX cap, 2.5x ATR SL, 4.0x ATR Chandelier trail, zero breakeven, Mon-Thu entries, Fri 15:45 flat).
    """
    if not path.exists():
        return None
    raw = pd.read_parquet(path)
    if "time" not in raw.columns:
        return None
    t = raw["time"]
    if pd.api.types.is_numeric_dtype(t):
        raw["time"] = pd.to_datetime(t, unit="s", utc=True)
    else:
        raw["time"] = pd.to_datetime(t, utc=True)
    raw = raw.sort_values("time").drop_duplicates("time").reset_index(drop=True)

    # Resample M15 to H1 if needed
    med_min = float(np.median(np.diff(raw["time"].astype("int64").to_numpy()) / 60e9)) if len(raw) > 2 else 60.0
    if med_min < 40.0:
        tmp = raw.set_index("time")
        raw = (
            tmp.resample("1h", label="left", closed="left")
            .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
            .dropna()
            .reset_index()
        )
    # Keep warmup prior to start_utc (2 years) for 60d trend z-score
    warm_start = start_utc - pd.Timedelta(days=200)
    df = raw[(raw["time"] >= warm_start) & (raw["time"] <= end_utc)].reset_index(drop=True)
    if len(df) < 500:
        return None

    c = df["close"].astype(np.float64)
    h = df["high"].astype(np.float64)
    l = df["low"].astype(np.float64)
    log_c = np.log(np.maximum(c, 1e-9))
    r1 = log_c.diff(1)

    if asset_class == "ETF":
        chan, m20, m60, vol_w, atr_p, max_not = 24, 140, 420, 70, 14, 0.18
    else:
        chan, m20, m60, vol_w, atr_p, max_not = 80, 480, 1440, 240, 20, 0.50

    rv = r1.rolling(vol_w, min_periods=max(20, vol_w // 3)).std()
    tz = 0.5 * (log_c - log_c.shift(m20)) / (rv * np.sqrt(float(m20)) + 1e-9) + 0.5 * (log_c - log_c.shift(m60)) / (rv * np.sqrt(float(m60)) + 1e-9)
    hi_ch = h.shift(1).rolling(chan, min_periods=chan).max()
    lo_ch = l.shift(1).rolling(chan, min_periods=chan).min()

    ny_wd = df["time"].dt.tz_convert("America/New_York").dt.weekday.to_numpy(dtype=np.int32)
    next_wd = np.empty_like(ny_wd)
    next_wd[:-1] = ny_wd[1:]
    next_wd[-1] = 4

    sig = np.zeros(len(df), dtype=np.int8)
    sig[(c > hi_ch).to_numpy() & (tz > 0.30).to_numpy() & (next_wd < 4)] = 1
    sig[(c < lo_ch).to_numpy() & (tz < -0.30).to_numpy() & (next_wd < 4)] = -1

    # Slice strictly to Holdout
    h_mask = (df["time"] >= start_utc).to_numpy()
    if h_mask.sum() < 100:
        return None
    df_h = df.loc[h_mask].reset_index(drop=True)
    sig_h = sig[h_mask]

    res = simulate_uso(
        df_h, sig_h,
        sl_atr_mult=2.5, tp_tiers=None, trail_mult=4.0,
        risk_pct=0.008, max_notional_frac=max_not, init_equity=INIT_EQUITY,
        cost_bps_rt=cost_bps_rt, atr_period=atr_p, fri_1545_ref=None, timeframe="H1",
    )
    return res["eq_series"].pct_change().dropna()


def run_live_desk_impact(
    champ_hold_1x: Dict[str, Any],
    champ_hold_2x: Dict[str, Any],
    uso80h_hold_1x: Dict[str, Any],
    uso80h_hold_2x: Dict[str, Any],
    hold_end_utc: pd.Timestamp,
) -> Dict[str, Any]:
    """
    Point 8: Daily return correlations on Untouched Holdout (`2024-07-01 .. 2026-11-25`)
    against USO, USO 80h, XOP, XLE, SPY(VOO), XLK, TLT, GLD, DXY, VIX + marginal portfolio
    delta of replacing `USO 80h (18%)` with `USO Dual-Regime Champion (50%)` inside the
    live Cross-Asset 80h sleeve using locally cached data.
    """
    champ_r1 = champ_hold_1x["eq_series"].pct_change().dropna()
    champ_r2 = champ_hold_2x["eq_series"].pct_change().dropna()
    u80_r1 = uso80h_hold_1x["eq_series"].pct_change().dropna()
    u80_r2 = uso80h_hold_2x["eq_series"].pct_change().dropna()

    # Load local daily close series for benchmark correlations
    macro_path = DATA_DIR / "macro_daily_2013_2026.parquet"
    etf_dir = PROJECT_ROOT / "data" / "etf_strategy_study"
    bench_series: Dict[str, Optional[pd.Series]] = {
        "USO_BH": _load_daily_close_series(DATA_DIR / "USO_D1.parquet", "close"),
        "XOP_BH": _load_daily_close_series(DATA_DIR / "XOP_D1.parquet", "close"),
        "XLE_BH": _load_daily_close_series(DATA_DIR / "XLE_D1.parquet", "close"),
        "SPY_proxy_VOO": _load_daily_close_series(etf_dir / "VOO_D1.parquet", "close"),
        "XLK_BH": _load_daily_close_series(etf_dir / "XLK_D1.parquet", "close"),
        "TLT_BH": _load_daily_close_series(etf_dir / "TLT_D1.parquet", "close"),
        "GLD_BH": _load_daily_close_series(etf_dir / "GLD_D1.parquet", "close"),
        "DXY_BH": _load_daily_close_series(macro_path, "dxy"),
        "VIX_chg": _load_daily_close_series(macro_path, "vix"),
    }

    corr_table: Dict[str, Dict[str, Any]] = {}
    # Correlation vs USO 80h live benchmark
    df_u80 = pd.concat([champ_r2.rename("c2"), champ_r1.rename("c1"), u80_r2.rename("u2"), u80_r1.rename("u1")], axis=1).dropna()
    corr_table["USO_80h_live_18pct"] = {
        "n_days": int(len(df_u80)),
        "corr_champ_1x": float(df_u80["c1"].corr(df_u80["u1"])) if len(df_u80) > 10 else 0.0,
        "corr_champ_2x": float(df_u80["c2"].corr(df_u80["u2"])) if len(df_u80) > 10 else 0.0,
    }
    for bname, s in bench_series.items():
        if s is None or len(s) < 20:
            continue
        b_ret = s.pct_change().dropna() if bname != "VIX_chg" else s.diff().dropna()
        joined = pd.concat([champ_r1.rename("c1"), champ_r2.rename("c2"), b_ret.rename("b")], axis=1).dropna()
        if len(joined) > 10:
            corr_table[bname] = {
                "n_days": int(len(joined)),
                "corr_champ_1x": float(joined["c1"].corr(joined["b"])),
                "corr_champ_2x": float(joined["c2"].corr(joined["b"])),
            }

    # Reconstruct local Cross-Asset 80h non-USO sleeves from cached data (exact trading/cross_asset_config.json symbols!)
    local_80h_sources = [
        ("VOO_proxy_IVV", etf_dir / "VOO_M15.parquet", "ETF"),
        ("XLK", etf_dir / "XLK_M15.parquet", "ETF"),
        ("TLT", etf_dir / "TLT_M15.parquet", "ETF"),
        ("GLD_proxy_XAU", etf_dir / "GLD_M15.parquet", "ETF"),
        ("USDJPY", PROJECT_ROOT / "data" / "goal_audjpy_usdcad" / "USDJPY_H1.parquet", "24H"),
        ("AUDJPY", PROJECT_ROOT / "data" / "goal_audjpy_usdcad" / "AUDJPY_H1.parquet", "24H"),
        ("EURJPY", PROJECT_ROOT / "data" / "eurusd_fresh" / "EURJPY_M15.parquet", "24H"),
    ]
    sleeve_rets_1x: Dict[str, pd.Series] = {}
    sleeve_rets_2x: Dict[str, pd.Series] = {}
    available_symbols: List[str] = []
    for sym, fpath, aclass in local_80h_sources:
        r1 = _simulate_80h_sleeve_local(fpath, aclass, HOLDOUT_START_UTC, hold_end_utc, cost_bps_rt=5.0)
        r2 = _simulate_80h_sleeve_local(fpath, aclass, HOLDOUT_START_UTC, hold_end_utc, cost_bps_rt=10.0)
        if r1 is not None and len(r1) > 100 and r2 is not None:
            sleeve_rets_1x[sym] = r1
            sleeve_rets_2x[sym] = r2
            available_symbols.append(sym)

    def _portfolio_stats_from_daily_rets(daily_r: pd.Series) -> Dict[str, Any]:
        eq = INIT_EQUITY * (1.0 + daily_r.fillna(0.0)).cumprod()
        m = compute_sim_metrics(pd.DataFrame(), eq, init_equity=INIT_EQUITY)
        wk = _weekly_distribution(eq)
        return {
            "total_ret_pct": m["total_ret_pct"],
            "cagr_pct": m["cagr_pct"],
            "mean_wk_pct": wk["mean_wk_pct"],
            "sharpe": m["sharpe"],
            "calmar": m["calmar"],
            "max_dd_pct": m["max_dd_pct"],
            "pct_pos_weeks": wk["pct_pos_weeks"],
        }

    marginal_impact: Dict[str, Any] = {
        "live_config_reference": "trading/cross_asset_config.json (9 enabled assets: XAUUSD, XAUEUR, USDJPY, EURJPY, AUDJPY, IVV, XLK, TLT, USO)",
        "locally_cached_non_uso_symbols": available_symbols,
        "missing_local_symbols_noted": ["XAUEUR (no local file; XAUUSD proxied via GLD_M15 through 2026-11-19; IVV proxied via VOO_M15)"],
    }

    if available_symbols:
        for tier_lbl, s_map, u80_s, ch_s in [
            ("cost_1x_5bps", sleeve_rets_1x, u80_r1, champ_r1),
            ("cost_2x_10bps", sleeve_rets_2x, u80_r2, champ_r2),
        ]:
            # Additive portfolio return stream (each sleeve trades on shared desk equity at its configured 0.8-1.0% risk!)
            df_ex = pd.DataFrame(s_map).reindex(ch_s.index).fillna(0.0)
            ex_uso_ret = df_ex.sum(axis=1)
            with_u80_ret = ex_uso_ret + u80_s.reindex(ch_s.index).fillna(0.0)
            with_champ_ret = ex_uso_ret + ch_s.fillna(0.0)

            st_ex = _portfolio_stats_from_daily_rets(ex_uso_ret)
            st_u80 = _portfolio_stats_from_daily_rets(with_u80_ret)
            st_ch = _portfolio_stats_from_daily_rets(with_champ_ret)
            marginal_impact[tier_lbl] = {
                "corr_champ_vs_ex_uso_desk": float(ch_s.corr(ex_uso_ret)),
                "cross_asset_80h_ex_uso": st_ex,
                "cross_asset_80h_with_uso80h_18pct": st_u80,
                "cross_asset_80h_with_uso_champion_50pct": st_ch,
                "marginal_delta_champion_minus_uso80h": {
                    "delta_cagr_pct": st_ch["cagr_pct"] - st_u80["cagr_pct"],
                    "delta_mean_wk_pct": st_ch["mean_wk_pct"] - st_u80["mean_wk_pct"],
                    "delta_sharpe": st_ch["sharpe"] - st_u80["sharpe"],
                    "delta_calmar": st_ch["calmar"] - st_u80["calmar"],
                    "delta_max_dd_pct": st_ch["max_dd_pct"] - st_u80["max_dd_pct"],
                },
            }

    return {
        "holdout_daily_return_correlations": corr_table,
        "live_desk_marginal_portfolio_impact": marginal_impact,
    }


# ---------------------------------------------------------------------------
# Main Phase 5 Audit Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.time()
    print("=" * 98)
    print("PHASE 5 / STAGE 4: SEALED UNTOUCHED HOLDOUT (2024-07-01 .. 2026-11-25) & 8-POINT AUDIT")
    print("=" * 98)

    # Load frozen locked champion spec READ-ONLY & compute SHA-256 integrity hash
    locked_bytes = LOCKED_SPEC_PATH.read_bytes()
    locked_sha256 = hashlib.sha256(locked_bytes).hexdigest()
    locked_spec = json.loads(locked_bytes.decode("utf-8"))
    champion_id = locked_spec["champion_id"]
    p_cfg = locked_spec["portfolio_config"]
    champ_specs = [_spec_from_locked_dict(sd) for sd in locked_spec["sleeves"]]
    pf_kw = dict(
        routing_mode=p_cfg["routing_mode"],
        priority_order=p_cfg["priority_order"],
        allow_priority_flip=bool(p_cfg["allow_priority_flip"]),
        max_gross_notional_frac=float(p_cfg["max_gross_notional_frac"]),
        min_headroom_frac=float(p_cfg["min_headroom_frac"]),
        max_risk_pct_cap=float(p_cfg["max_risk_pct_cap"]),
        init_equity=float(p_cfg["init_equity"]),
        dd_throttle_threshold=p_cfg["dd_throttle_threshold"],
    )
    print(f"[Locked Spec] {champion_id} | sha256={locked_sha256[:16]}... | sleeves={[s.name for s in champ_specs]}")

    # =========================================================================
    # POINT 1: Unseal ONCE via build_all_sleeve_signals(end_ts=None) &
    #          Assert ZERO Backward Contamination on Dev (< 2024-07-01 UTC)
    # =========================================================================
    print("\n--- POINT 1: Zero Backward Contamination Audit (`end_ts=None` vs Stage 3 Dev) ---")
    h1_full, m15_full, catalog = build_all_sleeve_signals(data_dir=DATA_DIR, end_ts=None)
    h1_full["time"] = pd.to_datetime(h1_full["time"], utc=True)
    m15_full["time"] = pd.to_datetime(m15_full["time"], utc=True)

    dev_h1_ref = pd.read_parquet(DATA_DIR / "dev_h1_sleeve_signals.parquet")
    dev_m15_ref = pd.read_parquet(DATA_DIR / "dev_m15_sleeve_signals.parquet")
    dev_h1_ref["time"] = pd.to_datetime(dev_h1_ref["time"], utc=True)
    dev_m15_ref["time"] = pd.to_datetime(dev_m15_ref["time"], utc=True)

    h1_dev_ov = h1_full[h1_full["time"] < HOLDOUT_START_UTC].reset_index(drop=True)
    m15_dev_ov = m15_full[m15_full["time"] < HOLDOUT_START_UTC].reset_index(drop=True)
    assert len(h1_dev_ov) == len(dev_h1_ref), f"H1 Dev row count mismatch: {len(h1_dev_ov)} vs {len(dev_h1_ref)}"
    assert len(m15_dev_ov) == len(dev_m15_ref), f"M15 Dev row count mismatch: {len(m15_dev_ov)} vs {len(dev_m15_ref)}"

    h1_check_cols = [c for c in dev_h1_ref.columns if c not in ("time", "ny_date") and c in h1_dev_ov.columns]
    m15_check_cols = [c for c in dev_m15_ref.columns if c not in ("time", "ny_date") and c in m15_dev_ov.columns]

    def _max_abs_diff_frame(a: pd.DataFrame, b: pd.DataFrame, cols: Sequence[str]) -> Tuple[float, Dict[str, float]]:
        worst = 0.0
        per_col: Dict[str, float] = {}
        for col in cols:
            va = a[col].to_numpy(dtype=np.float64)
            vb = b[col].to_numpy(dtype=np.float64)
            na, nb = np.isnan(va), np.isnan(vb)
            assert bool((na == nb).all()), f"NaN mask divergence on {col}!"
            fin = ~na
            d = float(np.max(np.abs(va[fin] - vb[fin]))) if fin.any() else 0.0
            per_col[col] = d
            if d > worst:
                worst = d
        return worst, per_col

    h1_contam_max, h1_contam_cols = _max_abs_diff_frame(h1_dev_ov, dev_h1_ref, h1_check_cols)
    m15_contam_max, m15_contam_cols = _max_abs_diff_frame(m15_dev_ov, dev_m15_ref, m15_check_cols)
    assert h1_contam_max == 0.0, f"H1 backward contamination detected: {h1_contam_max}"
    assert m15_contam_max == 0.0, f"M15 backward contamination detected: {m15_contam_max}"
    print(f"  [PASS] Zero Backward Contamination: H1 ({len(h1_check_cols)} cols, {len(h1_dev_ov)} rows) max|diff|={h1_contam_max:.3e} | "
          f"M15 ({len(m15_check_cols)} cols, {len(m15_dev_ov)} rows) max|diff|={m15_contam_max:.3e}")
    print(f"  [Holdout Span] H1: {h1_full[h1_full['time']>=HOLDOUT_START_UTC]['time'].min().isoformat()} .. {h1_full['time'].max().isoformat()} "
          f"({int((h1_full['time']>=HOLDOUT_START_UTC).sum())} bars) | "
          f"M15: {m15_full[m15_full['time']>=HOLDOUT_START_UTC]['time'].min().isoformat()} .. {m15_full['time'].max().isoformat()} "
          f"({int((m15_full['time']>=HOLDOUT_START_UTC).sum())} bars)")

    # Prepare clocks for Holdout, Pre20, Post20 Dev, Trailing 12M, Full 2014..2026
    m15_14_26 = m15_full[m15_full["time"] >= EVAL_START_UTC].sort_values("time").reset_index(drop=True)
    m15_pre20 = m15_14_26[m15_14_26["time"] < POST20_START_UTC].reset_index(drop=True)
    m15_post20_dev = m15_14_26[(m15_14_26["time"] >= POST20_START_UTC) & (m15_14_26["time"] < HOLDOUT_START_UTC)].reset_index(drop=True)
    m15_hold = m15_14_26[m15_14_26["time"] >= HOLDOUT_START_UTC].reset_index(drop=True)
    m15_tr12m = m15_14_26[m15_14_26["time"] >= TRAILING_12M_START_UTC].reset_index(drop=True)

    ck_hold = prepare_portfolio_clock(m15_hold)
    ck_full = prepare_portfolio_clock(m15_14_26)
    ck_pre20 = prepare_portfolio_clock(m15_pre20)
    ck_post20_dev = prepare_portfolio_clock(m15_post20_dev)
    ck_tr12m = prepare_portfolio_clock(m15_tr12m)

    # =========================================================================
    # POINT 2: One-Shot Untouched Holdout vs Live Benchmarks & TP1/2/3 Ablation
    # =========================================================================
    print("\n--- POINT 2: One-Shot Untouched Holdout (2024-07-01 .. 2026-11-25, Fresh $100k) ---")
    champ_hold: Dict[str, Dict[str, Any]] = {}
    for tier_lbl, cm in [("1x_5bps", 1.0), ("2x_10bps", 2.0), ("3x_15bps", 3.0)]:
        r = simulate_portfolio(ck_hold, champ_specs, h1_df=h1_full, m15_sig_df=m15_full, cost_mult=cm, **pf_kw)
        _assert_permanent_directives(r)
        champ_hold[tier_lbl] = r
        m, wk = r["metrics"], _weekly_distribution(r["eq_series"])
        print(f"  [CHAMPION {tier_lbl:8s}] Tr={m['trades']:3d} WR={m['win_rate_pct']:4.1f}% PF={m['pf']:.2f} "
              f"NetR={m['net_r']:+6.2f} CAGR={m['cagr_pct']:+6.2f}% Sh={m['sharpe']:+.2f} Cal={m['calmar']:.2f} "
              f"DD={m['max_dd_pct']:4.2f}% Wk={wk['mean_wk_pct']:+.3f}% (med={wk['median_wk_pct']:+.3f}%, "
              f"pos={wk['pct_pos_weeks']:.1f}%, worst={wk['worst_week_pct']:+.2f}%)")

    # Strict MTM ceiling cross-check at 2x cost
    r_hold_mtm2x = simulate_portfolio(
        ck_hold, champ_specs, h1_df=h1_full, m15_sig_df=m15_full,
        cost_mult=2.0, enforce_mtm_notional_ceiling=True, **pf_kw,
    )
    _assert_permanent_directives(r_hold_mtm2x)
    assert r_hold_mtm2x["governance"]["max_mtm_gross_notional_frac"] <= 0.50 + 1e-5
    print(f"  [MTM-CAP 2x CHECK ] PF={r_hold_mtm2x['metrics']['pf']:.2f} NetR={r_hold_mtm2x['metrics']['net_r']:+.2f} "
          f"Sh={r_hold_mtm2x['metrics']['sharpe']:+.2f} DD={r_hold_mtm2x['metrics']['max_dd_pct']:.2f}% "
          f"maxMTM={r_hold_mtm2x['governance']['max_mtm_gross_notional_frac']:.4f}")

    # Per-sleeve Holdout attribution print
    print("  Per-sleeve Holdout attribution (1x / 2x):")
    for sk in ["sig_e1", "sig_e2", "sig_t1", "sig_c1"]:
        s1 = champ_hold["1x_5bps"]["per_sleeve"][sk]
        s2 = champ_hold["2x_10bps"]["per_sleeve"][sk]
        print(f"    {sk:8s}: Tr={s1['trades']:3d} WR1={s1['win_rate_pct']:4.1f}% PF={s1['pf']:.2f}/{s2['pf']:.2f} "
              f"NetR={s1['net_r']:+5.2f}/{s2['net_r']:+5.2f} ActBars={s1['pct_active_bars']:.1f}%")

    # Live Benchmarks on exact same Holdout slice (1x / 2x / 3x)
    bench_defs = [
        ("BENCH_USO80h_live_18pct", [SleeveSpec("sig_uso_80h", "H1", "BENCHMARK", sl_atr_mult=2.5, tp_tiers=None, trail_mult=4.0, risk_pct=0.01, max_notional_frac=0.18, atr_col="atr14", signal_col="sig_uso_80h")]),
        ("BENCH_USO80h_50pct_trail4", [SleeveSpec("sig_uso_80h", "H1", "BENCHMARK", sl_atr_mult=2.5, tp_tiers=None, trail_mult=4.0, risk_pct=0.01, max_notional_frac=0.50, atr_col="atr14", signal_col="sig_uso_80h")]),
        ("BENCH_USO80h_50pct_TP123", [SleeveSpec("sig_uso_80h", "H1", "BENCHMARK", sl_atr_mult=2.5, tp_tiers=[(1.0, 0.34), (2.0, 0.33), (3.0, 0.33)], trail_mult=4.0, risk_pct=0.01, max_notional_frac=0.50, atr_col="atr14", signal_col="sig_uso_80h")]),
    ]
    holdout_benchmarks: Dict[str, Any] = {}
    uso80h_res_1x = None
    uso80h_res_2x = None
    print("  Holdout Benchmarks (1x / 2x / 3x):")
    for bname, bsp in bench_defs:
        holdout_benchmarks[bname] = {}
        for tlbl, cm in [("1x_5bps", 1.0), ("2x_10bps", 2.0), ("3x_15bps", 3.0)]:
            rb = simulate_portfolio(ck_hold, bsp, h1_df=h1_full, routing_mode="exclusive_priority", cost_mult=cm)
            _assert_permanent_directives(rb)
            holdout_benchmarks[bname][tlbl] = _pack_sim_result(rb, include_per_sleeve=False)
            if bname == "BENCH_USO80h_live_18pct" and tlbl == "1x_5bps":
                uso80h_res_1x = rb
            if bname == "BENCH_USO80h_live_18pct" and tlbl == "2x_10bps":
                uso80h_res_2x = rb
        b1, b2, b3 = holdout_benchmarks[bname]["1x_5bps"], holdout_benchmarks[bname]["2x_10bps"], holdout_benchmarks[bname]["3x_15bps"]
        print(f"    {bname:26s}: Tr={b1['trades']:3d} PF={b1['pf']:.2f}/{b2['pf']:.2f}/{b3['pf']:.2f} "
              f"NetR={b1['net_r']:+5.2f}/{b2['net_r']:+5.2f} Sh={b1['sharpe']:+.2f}/{b2['sharpe']:+.2f} "
              f"DD2={b2['max_dd_pct']:4.1f}% Wk2={b2['weekly_dist']['mean_wk_pct']:+.3f}%")

    # Pre-registered Target 1/2/3 Holdout Ablation on the EXACT SAME 4 locked sleeves
    def _ablation_specs(mode: str) -> List[SleeveSpec]:
        out_sp: List[SleeveSpec] = []
        for s in champ_specs:
            if mode == "E0_NoTP123":
                tp = None if s.regime_tag in ("TREND", "EIA") else [(1.0, 1.0)]
                tr = 4.0 if s.regime_tag == "TREND" else None
            elif mode == "E1_Fixed_TP123_Equal":
                tp = [(1.0, 0.34), (2.0, 0.33), (3.0, 0.33)]
                tr = 4.0 if s.regime_tag == "TREND" else (2.5 if s.name == "sig_e1" else None)
            else:
                tp = s.tp_tiers
                tr = s.trail_mult
            out_sp.append(SleeveSpec(
                name=s.name, timeframe=s.timeframe, regime_tag=s.regime_tag,
                sl_atr_mult=s.sl_atr_mult, tp_tiers=tp, tp_mode=s.tp_mode,
                trail_mult=tr, max_bars=s.max_bars, intraday_flat=s.intraday_flat,
                risk_pct=s.risk_pct, max_notional_frac=s.max_notional_frac,
                atr_col=s.atr_col, signal_col=s.signal_col,
            ))
        return out_sp

    holdout_ablation: Dict[str, Any] = {}
    print("  Holdout Target 1/2/3 Ablation (4 Locked Sleeves, 1x / 2x / 3x):")
    for albl, sps, rt_ov in [
        ("E0_NoTP123", _ablation_specs("E0_NoTP123"), None),
        ("E1_Fixed_TP123_Equal", _ablation_specs("E1_Fixed_TP123_Equal"), None),
        ("E2_Hybrid_TP12_Runner_LOCKED", champ_specs, None),
        ("4S_exclBlock_diagnostic", champ_specs, "exclusive_priority"),
    ]:
        holdout_ablation[albl] = {}
        kw_use = dict(pf_kw)
        if rt_ov is not None:
            kw_use["routing_mode"] = rt_ov
            kw_use["allow_priority_flip"] = False
        for tlbl, cm in [("1x_5bps", 1.0), ("2x_10bps", 2.0), ("3x_15bps", 3.0)]:
            ra = champ_hold[tlbl] if albl == "E2_Hybrid_TP12_Runner_LOCKED" else simulate_portfolio(
                ck_hold, sps, h1_df=h1_full, m15_sig_df=m15_full, cost_mult=cm, **kw_use
            )
            _assert_permanent_directives(ra)
            holdout_ablation[albl][tlbl] = _pack_sim_result(ra, include_per_sleeve=False)
        a1, a2, a3 = holdout_ablation[albl]["1x_5bps"], holdout_ablation[albl]["2x_10bps"], holdout_ablation[albl]["3x_15bps"]
        print(f"    {albl:28s}: Tr={a1['trades']:3d} PF={a1['pf']:.2f}/{a2['pf']:.2f}/{a3['pf']:.2f} "
              f"NetR={a1['net_r']:+5.2f}/{a2['net_r']:+5.2f} Sh={a1['sharpe']:+.2f}/{a2['sharpe']:+.2f} "
              f"Cal2={a2['calmar']:.2f} DD2={a2['max_dd_pct']:4.1f}% Wk2={a2['weekly_dist']['mean_wk_pct']:+.3f}%")

    # =========================================================================
    # POINT 3: High-Resolution Sub-Bar Verification (USO_M5 100% + USO_M1 12M)
    # =========================================================================
    print("\n--- POINT 3: High-Resolution Sub-Bar Audit (USO_M5 & USO_M1) ---")
    m5_all = pd.read_parquet(DATA_DIR / "USO_M5.parquet")
    m5_all["time"] = pd.to_datetime(m5_all["time"], utc=True)
    m5_hold = m5_all[m5_all["time"] >= HOLDOUT_START_UTC].sort_values("time").reset_index(drop=True)

    m1_all = pd.read_parquet(DATA_DIR / "USO_M1.parquet")
    m1_all["time"] = pd.to_datetime(m1_all["time"], utc=True)
    m1_hold = m1_all[m1_all["time"] >= HOLDOUT_START_UTC].sort_values("time").reset_index(drop=True)

    v5_1x = verify_portfolio_on_sub_bars(champ_hold["1x_5bps"], m5_hold, cost_bps_rt=5.0)["summary"]
    v5_2x = verify_portfolio_on_sub_bars(champ_hold["2x_10bps"], m5_hold, cost_bps_rt=10.0)["summary"]
    v1_1x = verify_portfolio_on_sub_bars(champ_hold["1x_5bps"], m1_hold, cost_bps_rt=5.0)["summary"]
    v1_2x = verify_portfolio_on_sub_bars(champ_hold["2x_10bps"], m1_hold, cost_bps_rt=10.0)["summary"]

    print(f"  [M5 Holdout 1x] cov={v5_1x['covered_trades']}/{v5_1x['total_parent_trades']} "
          f"parR={v5_1x['parent_net_r']:+.2f} -> subR={v5_1x['net_r']:+.2f} (diff={v5_1x['diff_net_r']:+.2f}, "
          f"PF {v5_1x['parent_pf']:.2f}->{v5_1x['pf']:.2f}, match={v5_1x['pct_reason_match']:.1f}%)")
    print(f"  [M5 Holdout 2x] cov={v5_2x['covered_trades']}/{v5_2x['total_parent_trades']} "
          f"parR={v5_2x['parent_net_r']:+.2f} -> subR={v5_2x['net_r']:+.2f} (diff={v5_2x['diff_net_r']:+.2f}, "
          f"PF {v5_2x['parent_pf']:.2f}->{v5_2x['pf']:.2f}, match={v5_2x['pct_reason_match']:.1f}%)")
    print(f"  [M1 Trailing 1x] cov={v1_1x['covered_trades']} ({m1_hold['time'].min().date()}..{m1_hold['time'].max().date()}) "
          f"parR={v1_1x['parent_net_r']:+.2f} -> subR={v1_1x['net_r']:+.2f} (diff={v1_1x['diff_net_r']:+.2f}, "
          f"PF {v1_1x['parent_pf']:.2f}->{v1_1x['pf']:.2f}, match={v1_1x['pct_reason_match']:.1f}%)")
    print(f"  [M1 Trailing 2x] cov={v1_2x['covered_trades']} "
          f"parR={v1_2x['parent_net_r']:+.2f} -> subR={v1_2x['net_r']:+.2f} (diff={v1_2x['diff_net_r']:+.2f}, "
          f"PF {v1_2x['parent_pf']:.2f}->{v1_2x['pf']:.2f}, match={v1_2x['pct_reason_match']:.1f}%)")

    sub_bar_audits = {
        "uso_m5_holdout": {
            "span_utc": [m5_hold["time"].min().isoformat(), m5_hold["time"].max().isoformat()],
            "rows": int(len(m5_hold)),
            "cost_1x_5bps": v5_1x,
            "cost_2x_10bps": v5_2x,
        },
        "uso_m1_trailing": {
            "span_utc": [m1_hold["time"].min().isoformat(), m1_hold["time"].max().isoformat()],
            "rows": int(len(m1_hold)),
            "cost_1x_5bps": v1_1x,
            "cost_2x_10bps": v1_2x,
        },
    }

    # =========================================================================
    # POINT 4: Full Era & Calendar-Year Stability (2014-01 .. 2026-11-25)
    # =========================================================================
    print("\n--- POINT 4: Full Era & Calendar-Year Stability (2014 .. 2026) ---")
    r_full_1x = simulate_portfolio(ck_full, champ_specs, h1_df=h1_full, m15_sig_df=m15_full, cost_mult=1.0, **pf_kw)
    r_full_2x = simulate_portfolio(ck_full, champ_specs, h1_df=h1_full, m15_sig_df=m15_full, cost_mult=2.0, **pf_kw)
    _assert_permanent_directives(r_full_1x)
    _assert_permanent_directives(r_full_2x)

    r_pre_1x = simulate_portfolio(ck_pre20, champ_specs, h1_df=h1_full, m15_sig_df=m15_full, cost_mult=1.0, **pf_kw)
    r_pre_2x = simulate_portfolio(ck_pre20, champ_specs, h1_df=h1_full, m15_sig_df=m15_full, cost_mult=2.0, **pf_kw)
    r_post_dev_1x = simulate_portfolio(ck_post20_dev, champ_specs, h1_df=h1_full, m15_sig_df=m15_full, cost_mult=1.0, **pf_kw)
    r_post_dev_2x = simulate_portfolio(ck_post20_dev, champ_specs, h1_df=h1_full, m15_sig_df=m15_full, cost_mult=2.0, **pf_kw)
    r_tr12m_1x = simulate_portfolio(ck_tr12m, champ_specs, h1_df=h1_full, m15_sig_df=m15_full, cost_mult=1.0, **pf_kw)
    r_tr12m_2x = simulate_portfolio(ck_tr12m, champ_specs, h1_df=h1_full, m15_sig_df=m15_full, cost_mult=2.0, **pf_kw)

    era_table = {
        "pre_2020_dev_2014_2020_04": {"1x_5bps": _pack_sim_result(r_pre_1x, False), "2x_10bps": _pack_sim_result(r_pre_2x, False)},
        "post_2020_dev_2020_05_2024_06": {"1x_5bps": _pack_sim_result(r_post_dev_1x, False), "2x_10bps": _pack_sim_result(r_post_dev_2x, False)},
        "untouched_holdout_2024_07_2026_11": {"1x_5bps": _pack_sim_result(champ_hold["1x_5bps"], False), "2x_10bps": _pack_sim_result(champ_hold["2x_10bps"], False)},
        "trailing_12m_2025_11_2026_11": {"1x_5bps": _pack_sim_result(r_tr12m_1x, False), "2x_10bps": _pack_sim_result(r_tr12m_2x, False)},
        "full_continuous_2014_2026": {"1x_5bps": _pack_sim_result(r_full_1x, True), "2x_10bps": _pack_sim_result(r_full_2x, True)},
    }
    yr_1x, pos_1x, nyr_1x = _yearly_table(r_full_1x["trades_df"], r_full_1x["eq_series"])
    yr_2x, pos_2x, nyr_2x = _yearly_table(r_full_2x["trades_df"], r_full_2x["eq_series"])

    for elbl, ed in era_table.items():
        e1, e2 = ed["1x_5bps"], ed["2x_10bps"]
        print(f"  {elbl:34s} | Tr={e1['trades']:4d} PF={e1['pf']:.2f}/{e2['pf']:.2f} "
              f"NetR={e1['net_r']:+6.1f}/{e2['net_r']:+6.1f} Sh={e1['sharpe']:+.2f}/{e2['sharpe']:+.2f} "
              f"DD={e1['max_dd_pct']:4.1f}/{e2['max_dd_pct']:4.1f}% Wk={e1['weekly_dist']['mean_wk_pct']:+.3f}/{e2['weekly_dist']['mean_wk_pct']:+.3f}%")
    print(f"  Positive Years (2014..2026): {pos_1x}/{nyr_1x} (1x) | {pos_2x}/{nyr_2x} (2x)")
    for yr in sorted(yr_1x.keys()):
        print(f"    {yr}: Tr={yr_1x[yr]['trades']:3d} NetR={yr_1x[yr]['net_r']:+5.1f}/{yr_2x[yr]['net_r']:+5.1f} "
              f"EqRet={yr_1x[yr]['eq_ret_pct']:+6.2f}/{yr_2x[yr]['eq_ret_pct']:+6.2f}%")

    # =========================================================================
    # POINT 5: Statistical Placebo / Null Tests (200x Shift + 200x Sign-Flip @ 2x)
    # =========================================================================
    print("\n--- POINT 5: Statistical Placebo Tests (200x Circular Shift + 200x Sign-Flip, 2x Cost) ---")
    h1_hold_slice = h1_full[h1_full["time"] >= HOLDOUT_START_UTC].reset_index(drop=True)
    h1_14_26_slice = h1_full[h1_full["time"] >= EVAL_START_UTC].reset_index(drop=True)
    placebo_hold = run_placebo_suite(
        "Holdout_24_26", ck_hold, h1_hold_slice, m15_hold, champ_specs, pf_kw, champ_hold["2x_10bps"],
        n_trials=N_PLACEBO_TRIALS, seed=PLACEBO_SEED,
    )
    placebo_full = run_placebo_suite(
        "Full_2014_2026", ck_full, h1_14_26_slice, m15_14_26, champ_specs, pf_kw, r_full_2x,
        n_trials=N_PLACEBO_TRIALS, seed=PLACEBO_SEED,
    )

    # =========================================================================
    # POINT 6: 1-Bar Execution Delay Stress (t+1 -> t+2) on Untouched Holdout
    # =========================================================================
    print("\n--- POINT 6: 1-Bar Execution Delay Stress (t+1 -> t+2) on Untouched Holdout ---")
    h1_del = h1_full.copy()
    for col in ("sig_t1", "sig_c1"):
        arr = h1_del[col].to_numpy(dtype=np.int8)
        d_arr = np.zeros_like(arr)
        d_arr[1:] = arr[:-1]
        h1_del[col] = d_arr
    m15_del = m15_full.copy()
    for col in ("sig_e1", "sig_e2"):
        arr = m15_del[col].to_numpy(dtype=np.int8)
        d_arr = np.zeros_like(arr)
        d_arr[1:] = arr[:-1]
        m15_del[col] = d_arr

    r_del_1x = simulate_portfolio(ck_hold, champ_specs, h1_df=h1_del, m15_sig_df=m15_del, cost_mult=1.0, **pf_kw)
    r_del_2x = simulate_portfolio(ck_hold, champ_specs, h1_df=h1_del, m15_sig_df=m15_del, cost_mult=2.0, **pf_kw)
    _assert_permanent_directives(r_del_1x)
    _assert_permanent_directives(r_del_2x)
    delay_stress = {
        "description": "H1 sleeves delayed +1 H1 bar (t+2 open); M15 EIA sleeves delayed +1 M15 bar (11:00/11:30 NY open)",
        "1x_5bps": _pack_sim_result(r_del_1x, include_per_sleeve=True),
        "2x_10bps": _pack_sim_result(r_del_2x, include_per_sleeve=True),
    }
    print(f"  [1-Bar Delay Holdout] 1x: PF={r_del_1x['metrics']['pf']:.2f} NetR={r_del_1x['metrics']['net_r']:+.2f} "
          f"Sh={r_del_1x['metrics']['sharpe']:+.2f} DD={r_del_1x['metrics']['max_dd_pct']:.1f}% | "
          f"2x: PF={r_del_2x['metrics']['pf']:.2f} NetR={r_del_2x['metrics']['net_r']:+.2f} "
          f"Sh={r_del_2x['metrics']['sharpe']:+.2f} DD={r_del_2x['metrics']['max_dd_pct']:.1f}%")

    # =========================================================================
    # POINT 7: +/-15% Parameter Perturbation Sensitivity on Untouched Holdout
    # =========================================================================
    print("\n--- POINT 7: +/-15% Parameter Perturbation Sensitivity on Untouched Holdout ---")
    # Build causal raw H1 features once for T1 Donchian 34/46 & C1 threshold 0.6375/0.8625
    h1_feat_raw = build_uso_h1_features(data_dir=DATA_DIR, end_utc=None)
    h1_feat_ev = h1_feat_raw[h1_feat_raw["time"] >= EVAL_START_UTC].sort_values("time").reset_index(drop=True)
    assert len(h1_feat_ev) == len(h1_full) and bool((h1_feat_ev["time"].to_numpy() == h1_full["time"].to_numpy()).all())

    def _build_t1_donch(win: int) -> np.ndarray:
        c = h1_feat_ev["close"].to_numpy(dtype=np.float64)
        hi_d = h1_feat_ev["high"].shift(1).rolling(win, min_periods=win).max().to_numpy(dtype=np.float64)
        lo_d = h1_feat_ev["low"].shift(1).rolling(win, min_periods=win).min().to_numpy(dtype=np.float64)
        er20_p = h1_feat_ev["er_20"].shift(1).to_numpy(dtype=np.float64)
        ch14_p = h1_feat_ev["chop_14"].shift(1).to_numpy(dtype=np.float64)
        coiled = (er20_p < 0.28) | (ch14_p > 52.0)
        tz = h1_feat_ev["uso_80h_trend_z"].to_numpy(dtype=np.float64)
        dxy_z = np.clip(h1_feat_ev["macro_dxy_z20"].fillna(0.0).to_numpy(dtype=np.float64), -3.0, 3.0)
        ovx_c5 = np.clip(h1_feat_ev["pd_d_ovx_chg5"].fillna(0.0).to_numpy(dtype=np.float64) / 0.20, -3.0, 3.0)
        xop_z = np.clip(h1_feat_ev["uso_xop_z20"].fillna(0.0).to_numpy(dtype=np.float64), -3.0, 3.0)
        cot_pm = np.clip(h1_feat_ev["cot_pm_z52"].fillna(0.0).to_numpy(dtype=np.float64), -3.0, 3.0)
        m_core = (-dxy_z - ovx_c5 - xop_z + cot_pm) / 4.0
        mt = deterministic_mon_thu_next_bar_mask(h1_feat_ev)
        sig = np.zeros(len(h1_feat_ev), dtype=np.int8)
        sig[np.isfinite(hi_d) & (c > hi_d) & coiled & np.isfinite(tz) & (tz > 0.30) & (m_core >= -0.25) & mt] = 1
        sig[np.isfinite(lo_d) & (c < lo_d) & coiled & np.isfinite(tz) & (tz < -0.30) & (m_core <= 0.25) & mt] = -1
        return sig

    def _build_c1_thr(thr: float) -> np.ndarray:
        g_ch = ((h1_full["er_20"] < 0.25) | (h1_full["chop_14"] > 55.0)).to_numpy()
        sc = np.nan_to_num(h1_full["sig_c1_score"].to_numpy(dtype=np.float64), nan=0.0)
        return np.where(g_ch & (sc >= thr), 1, np.where(g_ch & (sc <= -thr), -1, 0)).astype(np.int8)

    # Sanity-check exact match of our perturbation builder at 0% perturbation!
    assert np.array_equal(_build_t1_donch(40), h1_full["sig_t1"].to_numpy(dtype=np.int8)), "T1 Donchian-40 replica mismatch!"
    assert np.array_equal(_build_c1_thr(0.75), h1_full["sig_c1"].to_numpy(dtype=np.int8)), "C1 thr=0.75 replica mismatch!"

    def _scale_specs(sl_scale: float = 1.0, tp_scale: float = 1.0, trail_scale: float = 1.0) -> List[SleeveSpec]:
        out_sp: List[SleeveSpec] = []
        for s in champ_specs:
            new_tp = None if s.tp_tiers is None else [
                (None if m is None else round(float(m) * tp_scale, 4), float(w))
                for m, w in s.tp_tiers
            ]
            new_tr = None if s.trail_mult is None else round(float(s.trail_mult) * trail_scale, 4)
            out_sp.append(SleeveSpec(
                name=s.name, timeframe=s.timeframe, regime_tag=s.regime_tag,
                sl_atr_mult=round(float(s.sl_atr_mult) * sl_scale, 4),
                tp_tiers=new_tp, tp_mode=s.tp_mode, trail_mult=new_tr,
                max_bars=s.max_bars, intraday_flat=s.intraday_flat,
                risk_pct=s.risk_pct, max_notional_frac=s.max_notional_frac,
                atr_col=s.atr_col, signal_col=s.signal_col,
            ))
        return out_sp

    pert_specs: List[Tuple[str, List[SleeveSpec], pd.DataFrame]] = [
        ("SL_mult_-15pct", _scale_specs(sl_scale=0.85), h1_full),
        ("SL_mult_+15pct", _scale_specs(sl_scale=1.15), h1_full),
        ("TP_levels_-15pct", _scale_specs(tp_scale=0.85), h1_full),
        ("TP_levels_+15pct", _scale_specs(tp_scale=1.15), h1_full),
        ("Trail_mult_-15pct", _scale_specs(trail_scale=0.85), h1_full),
        ("Trail_mult_+15pct", _scale_specs(trail_scale=1.15), h1_full),
    ]
    h1_c1_lo = h1_full.copy(); h1_c1_lo["sig_c1"] = _build_c1_thr(0.75 * 0.85)
    h1_c1_hi = h1_full.copy(); h1_c1_hi["sig_c1"] = _build_c1_thr(0.75 * 1.15)
    h1_t1_lo = h1_full.copy(); h1_t1_lo["sig_t1"] = _build_t1_donch(34)
    h1_t1_hi = h1_full.copy(); h1_t1_hi["sig_t1"] = _build_t1_donch(46)
    pert_specs.extend([
        ("C1_thr_-15pct_0.6375", champ_specs, h1_c1_lo),
        ("C1_thr_+15pct_0.8625", champ_specs, h1_c1_hi),
        ("T1_Donch_-15pct_34b", champ_specs, h1_t1_lo),
        ("T1_Donch_+15pct_46b", champ_specs, h1_t1_hi),
    ])

    perturbation_rows: List[Dict[str, Any]] = []
    n_prof_2x = 0
    n_pf115_2x = 0
    n_dd15_2x = 0
    for plbl, sps, h1_p in pert_specs:
        rp1 = simulate_portfolio(ck_hold, sps, h1_df=h1_p, m15_sig_df=m15_full, cost_mult=1.0, **pf_kw)
        rp2 = simulate_portfolio(ck_hold, sps, h1_df=h1_p, m15_sig_df=m15_full, cost_mult=2.0, **pf_kw)
        _assert_permanent_directives(rp1)
        _assert_permanent_directives(rp2)
        p1, p2 = _pack_sim_result(rp1, False), _pack_sim_result(rp2, False)
        if p2["pf"] > 1.0 and p2["net_r"] > 0.0:
            n_prof_2x += 1
        if p2["pf"] >= 1.15:
            n_pf115_2x += 1
        if p2["max_dd_pct"] <= 15.0:
            n_dd15_2x += 1
        perturbation_rows.append({"perturbation": plbl, "1x_5bps": p1, "2x_10bps": p2})
        print(f"  {plbl:22s} | 1x PF={p1['pf']:.2f} NetR={p1['net_r']:+5.2f} Sh={p1['sharpe']:+.2f} | "
              f"2x PF={p2['pf']:.2f} NetR={p2['net_r']:+5.2f} Sh={p2['sharpe']:+.2f} "
              f"DD2={p2['max_dd_pct']:4.1f}% Wk2={p2['weekly_dist']['mean_wk_pct']:+.3f}%")

    perturbation_summary = {
        "n_perturbations": len(perturbation_rows),
        "profitable_2x_count": n_prof_2x,
        "profitable_2x_pct": float(n_prof_2x / len(perturbation_rows) * 100.0),
        "pf_ge_1.15_2x_count": n_pf115_2x,
        "max_dd_le_15_2x_count": n_dd15_2x,
        "rows": perturbation_rows,
    }
    print(f"  Perturbation Pass Rate (2x): profitable={n_prof_2x}/{len(perturbation_rows)}, "
          f"PF>=1.15={n_pf115_2x}/{len(perturbation_rows)}, DD<=15%={n_dd15_2x}/{len(perturbation_rows)}")

    # =========================================================================
    # POINT 8: Live Desk Marginal Portfolio Impact (2024-07-01 .. 2026-11-25)
    # =========================================================================
    print("\n--- POINT 8: Live Desk Marginal Portfolio Impact (Holdout 2024-07..2026-11) ---")
    assert uso80h_res_1x is not None and uso80h_res_2x is not None
    live_desk_impact = run_live_desk_impact(
        champ_hold["1x_5bps"], champ_hold["2x_10bps"],
        uso80h_res_1x, uso80h_res_2x,
        m15_hold["time"].max(),
    )
    print("  Holdout Daily Return Correlations (Champion 2x):")
    for k, v in live_desk_impact["holdout_daily_return_correlations"].items():
        print(f"    vs {k:18s}: r_1x={v['corr_champ_1x']:+.3f}, r_2x={v['corr_champ_2x']:+.3f} (n={v['n_days']})")
    mi = live_desk_impact["live_desk_marginal_portfolio_impact"]
    if "cost_2x_10bps" in mi:
        m2_d = mi["cost_2x_10bps"]
        dlt = m2_d["marginal_delta_champion_minus_uso80h"]
        print(f"  Marginal Desk Delta (2x, replacing USO 80h 18% -> Champion 50%, syms={mi['locally_cached_non_uso_symbols']}):")
        print(f"    Ex-USO Desk : CAGR={m2_d['cross_asset_80h_ex_uso']['cagr_pct']:+.2f}% Sh={m2_d['cross_asset_80h_ex_uso']['sharpe']:+.2f} DD={m2_d['cross_asset_80h_ex_uso']['max_dd_pct']:.1f}%")
        print(f"    + USO 80h   : CAGR={m2_d['cross_asset_80h_with_uso80h_18pct']['cagr_pct']:+.2f}% Sh={m2_d['cross_asset_80h_with_uso80h_18pct']['sharpe']:+.2f} DD={m2_d['cross_asset_80h_with_uso80h_18pct']['max_dd_pct']:.1f}%")
        print(f"    + Champion  : CAGR={m2_d['cross_asset_80h_with_uso_champion_50pct']['cagr_pct']:+.2f}% Sh={m2_d['cross_asset_80h_with_uso_champion_50pct']['sharpe']:+.2f} DD={m2_d['cross_asset_80h_with_uso_champion_50pct']['max_dd_pct']:.1f}% "
              f"(dCAGR={dlt['delta_cagr_pct']:+.2f}%, dSh={dlt['delta_sharpe']:+.2f}, dDD={dlt['delta_max_dd_pct']:+.2f}%, corr_vs_desk={m2_d['corr_champ_vs_ex_uso_desk']:+.3f})")

    # =========================================================================
    # POINT 9: Honest Objective Go / Conditional / No-Go Verdict & Persistence
    # =========================================================================
    h1m = champ_hold["1x_5bps"]["metrics"]
    h2m = champ_hold["2x_10bps"]["metrics"]
    h3m = champ_hold["3x_15bps"]["metrics"]
    b2m = holdout_benchmarks["BENCH_USO80h_live_18pct"]["2x_10bps"]
    p_hold_shift_sh = placebo_hold["circular_time_shift"]["p_value_sharpe_2x"]
    p_hold_flip_sh = placebo_hold["random_sign_flip"]["p_value_sharpe_2x"]
    p_full_shift_sh = placebo_full["circular_time_shift"]["p_value_sharpe_2x"]
    p_full_flip_sh = placebo_full["random_sign_flip"]["p_value_sharpe_2x"]

    verdict_checks = {
        "zero_backward_contamination": (h1_contam_max == 0.0 and m15_contam_max == 0.0),
        "holdout_profitable_2x": (h2m["pf"] > 1.0 and h2m["net_r"] > 0.0),
        "holdout_pf_2x_ge_1.20": (h2m["pf"] >= 1.20),
        "holdout_profitable_3x": (h3m["pf"] > 1.0 and h3m["net_r"] > 0.0),
        "holdout_max_dd_2x_le_15pct": (h2m["max_dd_pct"] <= 15.0),
        "beats_live_uso80h_2x_net_r_and_sharpe": (h2m["net_r"] > b2m["net_r"] and h2m["sharpe"] > b2m["sharpe"]),
        "m5_sub_bar_parity_ge_95pct": (v5_1x["pct_reason_match"] >= 95.0),
        "m1_sub_bar_parity_ge_95pct": (v1_1x["pct_reason_match"] >= 95.0),
        "placebo_full_2x_p_lt_0.01": (p_full_shift_sh < 0.01 and p_full_flip_sh < 0.01),
        "placebo_holdout_2x_p_lt_0.05": (p_hold_shift_sh < 0.05 and p_hold_flip_sh < 0.05),
        "placebo_holdout_2x_p_lt_0.10": (p_hold_shift_sh < 0.10 and p_hold_flip_sh < 0.10),
        "perturbations_ge_70pct_profitable_2x": (n_prof_2x >= 7),
        "delay_stress_profitable_1x": (r_del_1x["metrics"]["net_r"] > 0.0),
    }

    if (
        verdict_checks["holdout_pf_2x_ge_1.20"]
        and verdict_checks["holdout_max_dd_2x_le_15pct"]
        and verdict_checks["beats_live_uso80h_2x_net_r_and_sharpe"]
        and verdict_checks["m5_sub_bar_parity_ge_95pct"]
        and verdict_checks["m1_sub_bar_parity_ge_95pct"]
        and verdict_checks["placebo_full_2x_p_lt_0.01"]
        and verdict_checks["placebo_holdout_2x_p_lt_0.10"]
        and verdict_checks["perturbations_ge_70pct_profitable_2x"]
    ):
        verdict = "GO"
    elif (
        verdict_checks["holdout_profitable_2x"]
        and verdict_checks["holdout_max_dd_2x_le_15pct"]
        and verdict_checks["m5_sub_bar_parity_ge_95pct"]
        and verdict_checks["beats_live_uso80h_2x_net_r_and_sharpe"]
    ):
        verdict = "CONDITIONAL_GO"
    else:
        verdict = "NO_GO"

    print("\n" + "=" * 98)
    print(f"HONEST PHASE 5 VERDICT: {verdict}")
    print(f"Checks: {verdict_checks}")
    print("=" * 98)

    # Save champion Holdout 1x & 2x trade ledgers to parquet
    tdf_1x = champ_hold["1x_5bps"]["trades_df"].copy()
    tdf_1x["cost_tier"] = "1x_5bps"
    tdf_2x = champ_hold["2x_10bps"]["trades_df"].copy()
    tdf_2x["cost_tier"] = "2x_10bps"
    holdout_trades = pd.concat([tdf_1x, tdf_2x], ignore_index=True)
    holdout_trades.to_parquet(OUT_TRADES_PATH, index=False)

    # Save full due diligence summary JSON (0 NaN/Inf)
    summary_payload = _sanitize_json({
        "champion_id": champion_id,
        "locked_spec_path": str(LOCKED_SPEC_PATH.relative_to(PROJECT_ROOT)),
        "locked_spec_sha256": locked_sha256,
        "holdout_window_utc": [
            m15_hold["time"].min().isoformat(),
            m15_hold["time"].max().isoformat(),
        ],
        "point1_zero_backward_contamination": {
            "h1_dev_rows_checked": int(len(h1_dev_ov)),
            "h1_cols_checked": len(h1_check_cols),
            "h1_max_abs_diff": h1_contam_max,
            "m15_dev_rows_checked": int(len(m15_dev_ov)),
            "m15_cols_checked": len(m15_check_cols),
            "m15_max_abs_diff": m15_contam_max,
            "passed": True,
        },
        "point2_untouched_holdout": {
            "champion_1x_5bps": _pack_sim_result(champ_hold["1x_5bps"], True),
            "champion_2x_10bps": _pack_sim_result(champ_hold["2x_10bps"], True),
            "champion_3x_15bps": _pack_sim_result(champ_hold["3x_15bps"], True),
            "champion_2x_strict_mtm_cap": _pack_sim_result(r_hold_mtm2x, False),
            "live_benchmarks": holdout_benchmarks,
            "tp123_holdout_ablation": holdout_ablation,
        },
        "point3_sub_bar_audits": sub_bar_audits,
        "point4_era_and_yearly_stability": {
            "eras": era_table,
            "yearly_1x": yr_1x,
            "yearly_2x": yr_2x,
            "positive_years_1x": f"{pos_1x}/{nyr_1x}",
            "positive_years_2x": f"{pos_2x}/{nyr_2x}",
        },
        "point5_placebo_null_tests": {
            "holdout_2024_07_2026_11": placebo_hold,
            "full_2014_2026": placebo_full,
        },
        "point6_1bar_delay_stress": delay_stress,
        "point7_parameter_perturbations_15pct": perturbation_summary,
        "point8_live_desk_impact": live_desk_impact,
        "point9_verdict": {
            "verdict": verdict,
            "checks": verdict_checks,
            "honest_assessment": (
                f"Untouched Holdout (2024-07-01..2026-11-25): Champion achieves 1x PF={h1m['pf']:.2f} / 2x PF={h2m['pf']:.2f} / "
                f"3x PF={h3m['pf']:.2f}, 1x NetR={h1m['net_r']:+.2f} / 2x NetR={h2m['net_r']:+.2f}, "
                f"1x Sh={h1m['sharpe']:+.2f} / 2x Sh={h2m['sharpe']:+.2f}, 2x MaxDD={h2m['max_dd_pct']:.2f}%, "
                f"2x MeanWk={_weekly_distribution(champ_hold['2x_10bps']['eq_series'])['mean_wk_pct']:+.3f}% vs live USO 80h 2x "
                f"(PF={b2m['pf']:.2f}, NetR={b2m['net_r']:+.2f}, Sh={b2m['sharpe']:+.2f}, Wk={b2m['weekly_dist']['mean_wk_pct']:+.3f}%). "
                f"Sub-bar parity: M5={v5_1x['pct_reason_match']:.1f}% ({v5_1x['parent_net_r']:+.2f}->{v5_1x['net_r']:+.2f}R), "
                f"M1={v1_1x['pct_reason_match']:.1f}% ({v1_1x['parent_net_r']:+.2f}->{v1_1x['net_r']:+.2f}R). "
                f"Placebo 2x p-values (Sharpe): Holdout Shift={p_hold_shift_sh:.4f}, Flip={p_hold_flip_sh:.4f}; "
                f"Full 2014-2026 Shift={p_full_shift_sh:.4f}, Flip={p_full_flip_sh:.4f}. "
                f"Perturbations profitable at 2x: {n_prof_2x}/{len(perturbation_rows)}."
            ),
        },
        "runtime_seconds": time.time() - t0,
    })
    _assert_no_nan_inf(summary_payload)
    OUT_SUMMARY_PATH.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    print(f"Saved Summary: {OUT_SUMMARY_PATH} ({OUT_SUMMARY_PATH.stat().st_size / 1024.0:.1f} KB)")
    print(f"Saved Trades : {OUT_TRADES_PATH} ({len(holdout_trades)} rows: {len(tdf_1x)} 1x + {len(tdf_2x)} 2x)")
    print(f"COMPLETE in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
