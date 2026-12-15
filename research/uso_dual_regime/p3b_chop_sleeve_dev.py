r"""
Phase 4B / Stage 2B: USO Regime 2 — Choppy / Range-Bound Mean-Reversion Lab (Dev Only)
======================================================================================
Systematically develops, validates, and audits Regime 2 (Choppy / Range-Bound) USO
mean-reversion strategies strictly inside the Development window (`< 2024-07-01 UTC`):

  - C1 (Orthogonal Partial-Differential Residual & Spread Reversion, H1 & M15):
      Fades extreme `orth_resid_4h_z` / `orth_resid_1d_z` / `orth_resid_5d_z` and
      cross-asset energy differentials (`uso_xop_z20`, `uga_uso_z20`, `bno_uso_z20`),
      conditioned on Phase 4A sign-stable Chop drivers (`macro_dxy_z20`,
      `macro_roll_yield_20d`, `pd_d_dxy`, `pd_d_ovx_chg5`, `ovx_minus_rv20_z20`,
      `cot_pm_z52`, `xint_crack_cot`, `macro_crack_321_z20`) and strictly gated by
      causal Chop regime (`er_20`, `chop_14`, `vr_1d_1h < 1.0`, or causal WF HMM `P_chop`).
      Evaluated with both `max_bars=7` (1-day H1 swing) and `intraday_flat=True`.

  - C2 (Intraday M15 Opening-Gap & VWAP / OR Exhaustion Fade, `intraday_flat=True`):
      Systematically tests `vwap_dist_atr`, `or_pos`, and overnight `gap_z_m15`
      overshoot fades confirmed by deceleration (`acc_1h`) and `wick_imb_norm`
      rejection inside calm Chop regimes, flat daily by `15:45 NY`.

  - C3 (Purged Walk-Forward Short-Horizon Chop ML, `4h`, `1d`, and `RTH-intraday` targets):
      Expanding & Rolling-4Y quarterly (`Q`) and monthly (`M`) refits with MANDATORY
      5-day (`>= 35` H1-bar AND `>= 5` calendar-day) purge embargo gap after training
      target completion, fold-internal median imputation & StandardScaler, and
      fold-internal causal HMM `P_chop`. Compares regularized `Ridge`, shallow
      `LightGBM` (`max_depth=3, num_leaves=7, reg_lambda=20..50, min_child_samples>=150`),
      and `Ridge+LGBM` ensemble.

  - Mandatory Target 1/2/3 (`TP1/TP2/TP3`) Exit Experimentation (ZERO Breakeven):
      Compares single fixed TPs (`1.0R`, `1.5R`, `2.0R`), pure time-exit baseline,
      4 three-tier `TP1/TP2/TP3` schedules, and 3 hybrid `TP1/TP2 + EOD/trail runner`
      schedules across all top candidates at both `1x` (5bps RT) and `2x` (10bps RT) costs.

  - Independent M5 Sub-Bar Parity Audit (`USO_M5`, `2022-04..2024-06` Dev slice):
      Replays top candidates through `verify_trades_on_sub_bars` at `1x` & `2x` costs.

Permanent Governance Rules Enforced Unconditionally:
  1. Sealed Holdout Firewall: `end_utc="2024-06-30 23:59:59+00:00"`, asserted `< 2024-07-01 UTC`.
  2. Breakeven protection is PERMANENTLY DISABLED (`breakeven_enabled == False`).
  3. Global Sunday blackout & Mandatory Friday `15:45 NY` auto-flat (`uso_sim_core.py`).
  4. Sizing: `risk_pct=0.01`, `max_notional_frac=0.50`, `init_equity=100000.0`.

Outputs:
  - `data/uso_dual_regime/p3b_chop_dev_results.json`
  - `data/uso_dual_regime/p3b_top_signals_dev.parquet`
"""

from __future__ import annotations

import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RESEARCH_DIR = PROJECT_ROOT / "research" / "uso_dual_regime"
DATA_DIR = PROJECT_ROOT / "data" / "uso_dual_regime"
if str(RESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(RESEARCH_DIR))

from uso_features import (  # noqa: E402
    build_uso_h1_features,
    build_uso_m15_features,
    fit_causal_hmm_regime,
)
from uso_sim_core import (  # noqa: E402
    USOMarketData,
    prepare_uso_market_data,
    simulate_uso,
    verify_trades_on_sub_bars,
)

# ---------------------------------------------------------------------------
# Strict Holdout Firewall & Global Constants
# ---------------------------------------------------------------------------
DEV_END_UTC_STR = "2024-06-30 23:59:59+00:00"
HOLDOUT_START_UTC = pd.Timestamp("2024-07-01", tz="UTC")
TRAIN_START_UTC = pd.Timestamp("2013-01-01", tz="UTC")
EVAL_START_UTC = pd.Timestamp("2014-01-01", tz="UTC")
POST20_START_UTC = pd.Timestamp("2020-05-01", tz="UTC")

RISK_PCT = 0.01
MAX_NOTIONAL_FRAC = 0.50
INIT_EQUITY = 100000.0
PURGE_EMBARGO_DAYS = 5
PURGE_EMBARGO_H1_BARS = 35  # 5 full NY RTH trading days (7 H1 bars/day)

OUT_JSON_PATH = DATA_DIR / "p3b_chop_dev_results.json"
OUT_PARQUET_PATH = DATA_DIR / "p3b_top_signals_dev.parquet"

# Stationary 37-feature Chop ML feature matrix (orthogonal residuals, energy spreads,
# short-horizon kinematics, sign-stable Phase 4A macro/COT/partial-diff drivers, regime)
C3_COMPACT_FEATURES: List[str] = [
    "orth_resid_4h_z",
    "orth_resid_1d_z",
    "orth_resid_5d_z",
    "uso_xop_z20",
    "uga_uso_z20",
    "bno_uso_z20",
    "uso_xle_z20",
    "sco_vol_drag_z20",
    "uco_vol_drag_z20",
    "ret_4h_z",
    "ret_1d_z",
    "ret_5d_z",
    "acc_4h",
    "acc_1d",
    "acc_5d",
    "rth_z",
    "gap_z",
    "macro_dxy_z20",
    "macro_roll_yield_20d",
    "macro_crack_321_z20",
    "macro_crack_321_z5",
    "pd_d_dxy",
    "pd_d_ovx_chg5",
    "pd_d_crack",
    "pd_d_cr",
    "ovx_minus_rv20_z20",
    "cot_pm_z52",
    "cot_swap_chg4w",
    "xint_crack_cot",
    "xint_roll_mom",
    "d_vol_5d",
    "bb_width_z20",
    "er_20",
    "chop_14",
    "vr_1d_1h",
    "adx_14",
    "donch_40_pos",
]

# Mandatory Target 1, 2, 3 (TP1/TP2/TP3) Exit Suite (ALWAYS ZERO BREAKEVEN!)
TP_EXIT_SUITE: List[Tuple[str, Optional[List[Tuple[Optional[float], float]]], Optional[float]]] = [
    ("no_tp_time_only", None, None),
    ("single_1.0R", [(1.0, 1.0)], None),
    ("single_1.5R", [(1.5, 1.0)], None),
    ("single_2.0R", [(2.0, 1.0)], None),
    ("tp3_0.5_1.0_1.5", [(0.5, 0.34), (1.0, 0.33), (1.5, 0.33)], None),
    ("tp3_0.75_1.5_2.25", [(0.75, 0.34), (1.5, 0.33), (2.25, 0.33)], None),
    ("tp3_1.0_2.0_3.0", [(1.0, 0.34), (2.0, 0.33), (3.0, 0.33)], None),
    ("tp3_0.75_1.5_2.5_50", [(0.75, 0.50), (1.5, 0.25), (2.5, 0.25)], None),
    ("hyb_0.75_1.5_EOD", [(0.75, 0.50), (1.5, 0.25), (None, 0.25)], None),
    ("hyb_0.75_1.5_tr2.0", [(0.75, 0.50), (1.5, 0.25), (None, 0.25)], 2.0),
    ("hyb_0.75_1.5_tr2.5", [(0.75, 0.50), (1.5, 0.25), (None, 0.25)], 2.5),
]


# ---------------------------------------------------------------------------
# JSON Sanitization & Helper Utilities
# ---------------------------------------------------------------------------

def _sanitize_json(obj: Any) -> Any:
    """Recursively converts numpy/pandas scalars and replaces NaN/Inf with None."""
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


def _rolling_scale_zero(s: pd.Series, window: int = 140, min_periods: int = 35, clip_val: float = 3.0) -> pd.Series:
    """Strictly causal zero-centered rolling scaling (preserves economic sign of carry/diffs)."""
    sd = s.rolling(window, min_periods=min_periods).std()
    return (s / (sd + 1e-9)).clip(-clip_val, clip_val)


def _rolling_zscore_clipped(s: pd.Series, window: int = 140, min_periods: int = 35, clip_val: float = 3.0) -> pd.Series:
    """Strictly causal rolling z-score clipped to [-clip_val, +clip_val]."""
    mu = s.rolling(window, min_periods=min_periods).mean()
    sd = s.rolling(window, min_periods=min_periods).std()
    return ((s - mu) / (sd + 1e-9)).clip(-clip_val, clip_val)


def add_derived_h1_chop_features(df_h1: pd.DataFrame) -> pd.DataFrame:
    """
    Appends strictly causal derived Chop composites to an H1 feature frame.
    Every transformation uses strictly backward rolling windows on bar `t`.
    """
    df = df_h1.copy()
    dxy = df["macro_dxy_z20"].clip(-3.0, 3.0).fillna(0.0)
    roll_s = _rolling_scale_zero(df["macro_roll_yield_20d"]).fillna(0.0)
    pd_dxy_s = _rolling_zscore_clipped(df["pd_d_dxy"]).fillna(0.0)
    pd_ovx_s = _rolling_scale_zero(df["pd_d_ovx_chg5"]).fillna(0.0)
    vrp = df["ovx_minus_rv20_z20"].clip(-3.0, 3.0).fillna(0.0)
    cot_pm = df["cot_pm_z52"].clip(-3.0, 3.0).fillna(0.0)
    xcrack = df["xint_crack_cot"].clip(-3.0, 3.0).fillna(0.0)
    crack20 = df["macro_crack_321_z20"].clip(-3.0, 3.0).fillna(0.0)

    xop = df["uso_xop_z20"].clip(-3.0, 3.0).fillna(0.0)
    uga = df["uga_uso_z20"].clip(-3.0, 3.0).fillna(0.0)
    bno = df["bno_uso_z20"].clip(-3.0, 3.0).fillna(0.0)
    or4 = df["orth_resid_4h_z"].clip(-3.0, 3.0).fillna(0.0)
    or1d = df["orth_resid_1d_z"].clip(-3.0, 3.0).fillna(0.0)
    or5d = df["orth_resid_5d_z"].clip(-3.0, 3.0).fillna(0.0)

    # Sign-stable Phase 4A Macro Chop composite (+ = bullish USO, - = bearish USO)
    df["chop_macro_score"] = (
        -0.25 * dxy
        - 0.15 * roll_s
        - 0.15 * pd_dxy_s
        - 0.20 * pd_ovx_s
        + 0.15 * vrp
        + 0.15 * cot_pm
        - 0.20 * xcrack
        + 0.20 * crack20
    )
    # Pure orthogonal + cross-asset spread reversion score (+ = USO oversold -> BUY)
    df["chop_rev_orth"] = -0.35 * or4 - 0.40 * or1d - 0.25 * or5d
    df["chop_rev_spread"] = -0.50 * xop + 0.30 * uga - 0.20 * bno
    df["chop_rev_comb"] = 0.50 * df["chop_rev_orth"] + 0.50 * df["chop_rev_spread"]

    # C1 Core composite: Cross-asset spread (`uso_xop_z20`) + 1d orthogonal residual + Phase 4A macro Chop score
    df["c1_core_score"] = -0.35 * xop - 0.25 * or1d + 0.40 * df["chop_macro_score"]
    # C1 Wide composite: adds 4h orthogonal residual & gasoline-crude spread (`uga_uso_z20`)
    df["c1_wide_score"] = -0.30 * xop - 0.20 * or1d - 0.10 * or4 + 0.10 * uga + 0.40 * df["chop_macro_score"]
    return df


def add_derived_m15_chop_features(df_m15: pd.DataFrame, df_h1: pd.DataFrame) -> pd.DataFrame:
    """
    Appends strictly causal derived M15 Chop features:
      - `gap_z_m15`: overnight gap normalized by strictly prior 20-day daily gap std (`shift(1)`)
      - Causal completed H1 Chop scores (`H1.time + 1h <= M15.time`) via backward `merge_asof`.
    """
    df = df_m15.copy()
    daily_gap = df.groupby("ny_date", sort=True)["gap_ret"].first()
    prior_gap_sd = daily_gap.rolling(20, min_periods=10).std().shift(1)
    df["gap_z_m15"] = df["gap_ret"] / (df["ny_date"].map(prior_gap_sd) + 1e-9)

    h1_cols = [c for c in ["c1_core_score", "chop_macro_score", "uso_xop_z20", "orth_resid_4h_z"] if c in df_h1.columns]
    h1_ctx = df_h1[["time"] + h1_cols].copy()
    h1_ctx["_h1_avail"] = h1_ctx["time"] + pd.Timedelta(hours=1)
    h1_ctx = (
        h1_ctx.drop(columns=["time"])
        .rename(columns={c: f"h1x_{c}" for c in h1_cols})
        .sort_values("_h1_avail")
    )
    df = pd.merge_asof(df, h1_ctx, left_on="time", right_on="_h1_avail", direction="backward")
    valid = df["_h1_avail"].notna()
    assert bool((df.loc[valid, "_h1_avail"] <= df.loc[valid, "time"]).all()), "H1->M15 derived lookahead detected!"
    df.drop(columns=["_h1_avail"], inplace=True)
    return df


def run_derived_causality_audit(h1_full: pd.DataFrame, m15_full: pd.DataFrame) -> Dict[str, Any]:
    """
    Verifies zero lookahead on derived H1 & M15 Chop features by comparing truncation at
    `2023-06-30 16:00 UTC` against the full Dev build (`2024-06-30`) on the exact boundary bar.
    """
    trunc_ts = pd.Timestamp("2023-06-30 16:00:00+00:00")
    h1_tr = add_derived_h1_chop_features(build_uso_h1_features(data_dir=DATA_DIR, end_utc=trunc_ts))
    m15_tr = add_derived_m15_chop_features(
        build_uso_m15_features(data_dir=DATA_DIR, end_utc=trunc_ts),
        h1_tr,
    )

    h1_cols = ["chop_macro_score", "chop_rev_orth", "chop_rev_spread", "chop_rev_comb", "c1_core_score", "c1_wide_score"]
    h1_t = h1_tr["time"].iloc[-1]
    row_tr = h1_tr.iloc[-1][h1_cols].to_numpy(dtype=np.float64)
    row_fu = h1_full.loc[h1_full["time"] == h1_t, h1_cols].iloc[0].to_numpy(dtype=np.float64)
    h1_max_diff = float(np.nanmax(np.abs(row_tr - row_fu)))
    assert h1_max_diff < 1e-9, f"Derived H1 causality violation: max_diff={h1_max_diff}"

    m15_cols = ["gap_z_m15", "h1x_c1_core_score", "h1x_chop_macro_score", "h1x_uso_xop_z20"]
    m15_t = m15_tr["time"].iloc[-1]
    mrow_tr = m15_tr.iloc[-1][m15_cols].to_numpy(dtype=np.float64)
    mrow_fu = m15_full.loc[m15_full["time"] == m15_t, m15_cols].iloc[0].to_numpy(dtype=np.float64)
    m15_max_diff = float(np.nanmax(np.abs(mrow_tr - mrow_fu)))
    assert m15_max_diff < 1e-9, f"Derived M15 causality violation: max_diff={m15_max_diff}"

    return {
        "truncation_utc": trunc_ts.isoformat(),
        "h1_checked_cols": h1_cols,
        "h1_max_abs_diff": h1_max_diff,
        "m15_checked_cols": m15_cols,
        "m15_max_abs_diff": m15_max_diff,
        "passed": True,
    }


# ---------------------------------------------------------------------------
# Simulation Evaluation Wrapper (Full Dev, Pre-2020, Post-2020 at 1x & 2x)
# ---------------------------------------------------------------------------

def _assert_sim_governance(res: Dict[str, Any], trail_mult: Optional[float]) -> None:
    assert res["config"]["breakeven_enabled"] is False, "Breakeven must ALWAYS be disabled!"
    assert res["reconcile_diff"] < 1e-4, f"Ledger reconcile_diff too large: {res['reconcile_diff']}"
    tdf = res["trades_df"]
    if not tdf.empty and (trail_mult is None or trail_mult <= 0.0):
        max_sl_move = float(np.max(np.abs(tdf["final_sl_px"].to_numpy() - tdf["sl_px"].to_numpy())))
        assert max_sl_move < 1e-9, f"Non-trailing stop moved (possible breakeven bug): {max_sl_move}"


def _compact_metrics(m: Dict[str, Any]) -> Dict[str, Any]:
    keys = [
        "trades", "win_rate_pct", "pf", "net_r", "avg_r", "total_ret_pct",
        "cagr_pct", "mean_wk_pct", "median_wk_pct", "pct_pos_weeks",
        "worst_week_pct", "sharpe", "calmar", "max_dd_pct",
        "avg_actual_risk_pct", "avg_hold_bars", "n_weeks",
        "tp1_hit_rate_pct", "tp2_hit_rate_pct", "tp3_hit_rate_pct",
    ]
    return {k: m[k] for k in keys if k in m}


def evaluate_candidate(
    name: str,
    family: str,
    timeframe: str,
    sig: np.ndarray,
    md_all: USOMarketData,
    md_pre: USOMarketData,
    md_post: USOMarketData,
    idx_post: np.ndarray,
    *,
    sl_atr_mult: float = 2.0,
    tp_tiers: Optional[Sequence[Tuple[Optional[float], float]]] = ((1.5, 1.0),),
    trail_mult: Optional[float] = None,
    max_bars: Optional[int] = 7,
    intraday_flat: bool = False,
    meta: Optional[Dict[str, Any]] = None,
    include_yearly: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Runs full Dev (`2014..2024-06`), Pre-2020 (`2014..2020-04`), and Post-2020
    (`2020-05..2024-06`) simulations at BOTH `1x` (5bps RT) and `2x` (10bps RT) costs.
    """
    sim_kw = dict(
        sl_atr_mult=sl_atr_mult,
        tp_tiers=tp_tiers,
        trail_mult=trail_mult,
        max_bars=max_bars,
        intraday_flat=intraday_flat,
        risk_pct=RISK_PCT,
        max_notional_frac=MAX_NOTIONAL_FRAC,
        init_equity=INIT_EQUITY,
    )
    r1 = simulate_uso(md_all, sig, cost_mult=1.0, **sim_kw)
    r2 = simulate_uso(md_all, sig, cost_mult=2.0, **sim_kw)
    rp1 = simulate_uso(md_pre, sig[~idx_post], cost_mult=1.0, **sim_kw)
    rp2 = simulate_uso(md_pre, sig[~idx_post], cost_mult=2.0, **sim_kw)
    rq1 = simulate_uso(md_post, sig[idx_post], cost_mult=1.0, **sim_kw)
    rq2 = simulate_uso(md_post, sig[idx_post], cost_mult=2.0, **sim_kw)

    for r in (r1, r2, rp1, rp2, rq1, rq2):
        _assert_sim_governance(r, trail_mult)

    rec: Dict[str, Any] = {
        "name": name,
        "family": family,
        "timeframe": timeframe,
        "config": {
            "sl_atr_mult": float(sl_atr_mult),
            "tp_tiers": [[m, float(w)] for m, w in tp_tiers] if tp_tiers is not None else None,
            "trail_mult": float(trail_mult) if trail_mult is not None else None,
            "max_bars": int(max_bars) if max_bars is not None else None,
            "intraday_flat": bool(intraday_flat),
            "risk_pct": RISK_PCT,
            "max_notional_frac": MAX_NOTIONAL_FRAC,
            "breakeven_enabled": False,
        },
        "full_1x": _compact_metrics(r1["metrics"]),
        "full_2x": _compact_metrics(r2["metrics"]),
        "pre20_1x": _compact_metrics(rp1["metrics"]),
        "pre20_2x": _compact_metrics(rp2["metrics"]),
        "post20_1x": _compact_metrics(rq1["metrics"]),
        "post20_2x": _compact_metrics(rq2["metrics"]),
        "reconcile_diff_1x": float(r1["reconcile_diff"]),
        "reconcile_diff_2x": float(r2["reconcile_diff"]),
    }
    if meta:
        rec["meta"] = meta
    if include_yearly and not r1["trades_df"].empty:
        tdf = r1["trades_df"].copy()
        tdf["yr"] = pd.to_datetime(tdf["entry_ny_date"]).dt.year
        yr_map: Dict[str, Any] = {}
        pos_yrs = 0
        for yr, grp in tdf.groupby("yr"):
            nr = float(grp["r_mult"].sum())
            if nr > 0.0:
                pos_yrs += 1
            yr_map[str(int(yr))] = {
                "trades": int(len(grp)),
                "win_rate_pct": float((grp["net_pnl"] > 0.0).mean() * 100.0),
                "net_r": nr,
            }
        rec["yearly_1x"] = yr_map
        rec["positive_years_1x"] = f"{pos_yrs}/{len(yr_map)}"
    return rec, r1


# ---------------------------------------------------------------------------
# Causal Expanding Quarterly HMM Regime Series (Strictly Purged OOS)
# ---------------------------------------------------------------------------

def build_causal_wf_hmm_h1(df_13: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    """
    Computes strictly out-of-sample quarterly expanding causal HMM `P_trend` and `P_chop`
    over `2014-01-01 .. 2024-06-30`, enforcing a >=5-day / >=35-bar purge embargo before
    every test quarter.
    """
    ny_naive = df_13["time"].dt.tz_convert("America/New_York").dt.tz_localize(None)
    q_per = ny_naive.dt.to_period("Q")
    oos_mask = df_13["time"] >= EVAL_START_UTC
    qtrs = sorted(q_per[oos_mask].unique())

    p_trend = pd.Series(np.nan, index=df_13.index, dtype=np.float64)
    p_chop = pd.Series(np.nan, index=df_13.index, dtype=np.float64)
    n = len(df_13)

    for q in qtrs:
        te_idx = np.where((q_per == q).to_numpy())[0]
        if len(te_idx) == 0:
            continue
        te_start_ts = df_13["time"].iloc[te_idx[0]]
        embargo_ts = te_start_ts - pd.Timedelta(days=PURGE_EMBARGO_DAYS)
        max_tr_idx = te_idx[0] - PURGE_EMBARGO_H1_BARS
        tr_mask = (np.arange(n) <= max_tr_idx) & (df_13["time"] <= embargo_ts).to_numpy()
        tr_idx = np.where(tr_mask)[0]
        assert len(tr_idx) >= 350, f"Insufficient HMM train rows for {q}: {len(tr_idx)}"
        assert df_13["time"].iloc[tr_idx[-1]] <= embargo_ts
        _, te_reg = fit_causal_hmm_regime(df_13.iloc[tr_idx], df_13.iloc[te_idx], n_components=2)
        p_trend.iloc[te_idx] = te_reg["P_trend"].to_numpy()
        p_chop.iloc[te_idx] = te_reg["P_chop"].to_numpy()

    return p_trend, p_chop


# ---------------------------------------------------------------------------
# C3: Purged Walk-Forward Short-Horizon Chop ML Engine
# ---------------------------------------------------------------------------

def prepare_ml_targets_h1(df_13: pd.DataFrame) -> pd.DataFrame:
    """
    Adds strict next-bar-open forward vol-normalized return targets (`y_4h`, `y_1d`,
    `y_rth`) and exact target realization timestamps (`t_end_*`) for leak-free purging.
    """
    df = df_13.copy()
    n = len(df)
    o = df["open"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    atr = df["atr14"].to_numpy(dtype=np.float64)
    times = df["time"].to_numpy()

    y_4h = np.full(n, np.nan, dtype=np.float64)
    y_1d = np.full(n, np.nan, dtype=np.float64)
    y_4h[:-4] = np.clip((c[4:] - o[1:-3]) / (atr[:-4] + 1e-9), -5.0, 5.0)
    y_1d[:-7] = np.clip((c[7:] - o[1:-6]) / (atr[:-7] + 1e-9), -6.0, 6.0)

    t_end_4h = np.roll(times, -4)
    t_end_4h[-4:] = pd.NaT
    t_end_1d = np.roll(times, -7)
    t_end_1d[-7:] = pd.NaT

    day_c = df.groupby("ny_date")["close"].transform("last").to_numpy(dtype=np.float64)
    day_last_t = df.groupby("ny_date")["time"].transform("last").to_numpy()
    next_o = np.roll(o, -1)
    next_o[-1] = np.nan
    next_dc = np.roll(day_c, -1)
    next_dc[-1] = np.nan
    next_dlt = np.roll(day_last_t, -1)
    next_dlt[-1] = pd.NaT
    y_rth = np.clip((next_dc - next_o) / (atr + 1e-9), -5.0, 5.0)
    y_rth[df["ny_hr"].to_numpy() == 14] = np.nan

    df["y_4h"] = y_4h
    df["y_1d"] = y_1d
    df["y_rth"] = y_rth
    df["t_end_4h"] = pd.to_datetime(t_end_4h, utc=True)
    df["t_end_1d"] = pd.to_datetime(t_end_1d, utc=True)
    df["t_end_rth"] = pd.to_datetime(next_dlt, utc=True)
    return df


def run_purged_wf_chop_ml(
    df_13: pd.DataFrame,
    target_col: str,
    t_end_col: str,
    feat_cols: Sequence[str],
    *,
    freq: str = "Q",
    train_years: Optional[float] = None,
    chop_train_only: bool = True,
    ridge_alpha: float = 1500.0,
    lgb_reg_lambda: float = 35.0,
    lgb_min_child: int = 150,
    ens_ridge_weight: float = 0.35,
) -> Dict[str, Any]:
    """
    Strictly leak-free Purged Walk-Forward ML engine:
      - Refits every Quarter (`Q`, 42 folds) or Month (`M`, 126 folds) across `2014..2024-06`.
      - Enforces MANDATORY 5-day purge embargo gap: EVERY training row satisfies:
          1) `idx <= test_start_idx - 35` H1 bars (>= 5 trading days)
          2) `time <= test_start_time - 5 days`
          3) `target_end_time <= test_start_time - 5 days` (zero target overlap + full 5-day embargo!)
      - Fits causal HMM (`fit_causal_hmm_regime`), median `SimpleImputer`, `StandardScaler`,
        `Ridge`, and shallow `LightGBM` (`max_depth=3, num_leaves=7, reg_lambda=20..50,
        min_child_samples>=150`) STRICTLY inside each training fold.
    """
    n = len(df_13)
    ny_naive = df_13["time"].dt.tz_convert("America/New_York").dt.tz_localize(None)
    periods = ny_naive.dt.to_period(freq)
    oos_mask = df_13["time"] >= EVAL_START_UTC
    unique_p = sorted(periods[oos_mask].unique())

    pred_ridge = np.full(n, np.nan, dtype=np.float64)
    pred_lgb = np.full(n, np.nan, dtype=np.float64)
    pred_ens = np.full(n, np.nan, dtype=np.float64)

    chop_train_flag = ((df_13["er_20"] < 0.28) | (df_13["chop_14"] > 52.0)).to_numpy()
    y_all = df_13[target_col].to_numpy(dtype=np.float64)
    t_all = df_13["time"]
    t_end_all = df_13[t_end_col]

    n_folds = 0
    min_embargo_days = float("inf")
    min_embargo_bars = 10**9
    min_target_gap_days = float("inf")

    for p in unique_p:
        te_idx = np.where((periods == p).to_numpy())[0]
        if len(te_idx) == 0:
            continue
        te_start_idx = int(te_idx[0])
        te_start_ts = t_all.iloc[te_start_idx]
        embargo_ts = te_start_ts - pd.Timedelta(days=PURGE_EMBARGO_DAYS)
        max_tr_idx = te_start_idx - PURGE_EMBARGO_H1_BARS
        if max_tr_idx < 300:
            continue

        # Purge BOTH feature timestamp AND target completion timestamp by >= 5 days!
        tr_mask = (
            (np.arange(n) <= max_tr_idx)
            & (t_all <= embargo_ts).to_numpy()
            & (t_end_all <= embargo_ts).to_numpy()
            & np.isfinite(y_all)
        )
        if train_years is not None:
            min_tr_ts = te_start_ts - pd.Timedelta(days=int(round(365.25 * train_years)))
            tr_mask &= (t_all >= min_tr_ts).to_numpy()

        tr_all_idx = np.where(tr_mask)[0]
        if len(tr_all_idx) < 350:
            continue

        # Hard leakage & embargo assertions on every single fold
        last_tr_idx = int(tr_all_idx[-1])
        last_tr_ts = t_all.iloc[last_tr_idx]
        max_tr_target_end = t_end_all.iloc[tr_all_idx].max()
        gap_bars = te_start_idx - last_tr_idx
        gap_days = float((te_start_ts - last_tr_ts).total_seconds() / 86400.0)
        tgt_gap_days = float((te_start_ts - max_tr_target_end).total_seconds() / 86400.0)

        assert gap_bars >= PURGE_EMBARGO_H1_BARS, f"Embargo bar breach: {gap_bars} < {PURGE_EMBARGO_H1_BARS}"
        assert gap_days >= float(PURGE_EMBARGO_DAYS), f"Embargo day breach: {gap_days:.2f}d"
        assert tgt_gap_days >= float(PURGE_EMBARGO_DAYS), f"Target-end embargo breach: {tgt_gap_days:.2f}d"

        min_embargo_bars = min(min_embargo_bars, gap_bars)
        min_embargo_days = min(min_embargo_days, gap_days)
        min_target_gap_days = min(min_target_gap_days, tgt_gap_days)

        # Causal HMM strictly fit on fold training rows
        tr_hmm, te_hmm = fit_causal_hmm_regime(df_13.iloc[tr_all_idx], df_13.iloc[te_idx], n_components=2)
        if chop_train_only:
            tr_use_idx = tr_all_idx[chop_train_flag[tr_all_idx]]
            if len(tr_use_idx) < 300:
                tr_use_idx = tr_all_idx
        else:
            tr_use_idx = tr_all_idx

        X_tr = np.hstack([
            df_13.iloc[tr_use_idx][list(feat_cols)].to_numpy(dtype=np.float64),
            tr_hmm["P_chop"].loc[df_13.index[tr_use_idx]].to_numpy(dtype=np.float64)[:, None],
        ])
        y_tr = y_all[tr_use_idx]
        X_te = np.hstack([
            df_13.iloc[te_idx][list(feat_cols)].to_numpy(dtype=np.float64),
            te_hmm["P_chop"].to_numpy(dtype=np.float64)[:, None],
        ])

        # Fold-internal median imputation + StandardScaler (ZERO future leakage!)
        imp = SimpleImputer(strategy="median")
        X_tr_imp = imp.fit_transform(X_tr)
        X_te_imp = imp.transform(X_te)

        scaler = StandardScaler()
        X_tr_sc = np.clip(scaler.fit_transform(X_tr_imp), -4.0, 4.0)
        X_te_sc = np.clip(scaler.transform(X_te_imp), -4.0, 4.0)

        # 1. Regularized Ridge
        ridge = Ridge(alpha=ridge_alpha)
        ridge.fit(X_tr_sc, y_tr)
        pr_te = ridge.predict(X_te_sc)
        sd_r = float(np.std(ridge.predict(X_tr_sc))) + 1e-9

        # 2. Shallow regularized LightGBM
        lgbm = lgb.LGBMRegressor(
            n_estimators=120,
            learning_rate=0.03,
            max_depth=3,
            num_leaves=7,
            reg_lambda=lgb_reg_lambda,
            reg_alpha=5.0,
            min_child_samples=lgb_min_child,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            random_state=42,
            verbosity=-1,
            n_jobs=4,
        )
        lgbm.fit(X_tr_sc, y_tr)
        pl_te = lgbm.predict(X_te_sc)
        sd_l = float(np.std(lgbm.predict(X_tr_sc))) + 1e-9

        pr_norm = pr_te / sd_r
        pl_norm = pl_te / sd_l
        pred_ridge[te_idx] = pr_norm
        pred_lgb[te_idx] = pl_norm
        pred_ens[te_idx] = ens_ridge_weight * pr_norm + (1.0 - ens_ridge_weight) * pl_norm
        n_folds += 1

    # Compute OOS Spearman IC strictly in Chop across Full Dev, Pre-2020, and Post-2020
    dev_mask = (t_all >= EVAL_START_UTC).to_numpy()
    pre_mask = dev_mask & (t_all < POST20_START_UTC).to_numpy()
    post_mask = dev_mask & (t_all >= POST20_START_UTC).to_numpy()
    chop_eval = ((df_13["er_20"] < 0.25) | (df_13["chop_14"] > 55.0)).to_numpy()

    def _ic_dict(pred_arr: np.ndarray) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for lbl, m in [("full_chop", dev_mask & chop_eval), ("pre20_chop", pre_mask & chop_eval), ("post20_chop", post_mask & chop_eval), ("full_all", dev_mask)]:
            v = m & np.isfinite(pred_arr) & np.isfinite(y_all)
            ic = float(pd.Series(pred_arr[v]).corr(pd.Series(y_all[v]), method="spearman")) if v.sum() > 50 else 0.0
            out[lbl] = ic
        out["sign_stable"] = bool(out["pre20_chop"] > 0.0 and out["post20_chop"] > 0.0)
        return out

    return {
        "pred_ridge": pred_ridge,
        "pred_lgb": pred_lgb,
        "pred_ens": pred_ens,
        "audit": {
            "target": target_col,
            "freq": freq,
            "train_window": f"rolling_{train_years}y" if train_years is not None else "expanding",
            "chop_train_only": chop_train_only,
            "n_features_incl_hmm": len(feat_cols) + 1,
            "n_folds": n_folds,
            "min_embargo_bars_observed": int(min_embargo_bars),
            "min_embargo_days_observed": float(min_embargo_days),
            "min_target_gap_days_observed": float(min_target_gap_days),
            "ridge_alpha": ridge_alpha,
            "lgb_reg_lambda": lgb_reg_lambda,
            "lgb_min_child_samples": lgb_min_child,
        },
        "ic": {
            "ridge": _ic_dict(pred_ridge),
            "lgbm": _ic_dict(pred_lgb),
            "ensemble": _ic_dict(pred_ens),
        },
    }


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.time()
    print("=" * 88)
    print("STAGE 2B: USO REGIME 2 (CHOP / RANGE-BOUND MEAN-REVERSION) DEV LAB")
    print("Firewall: STRICTLY < 2024-07-01 UTC | ZERO Breakeven | Fri 15:45 NY Auto-Flat")
    print("=" * 88)

    # 1. Load & Verify Strict Holdout Firewall across H1, M15, and M5
    h1_raw = build_uso_h1_features(data_dir=DATA_DIR, end_utc=DEV_END_UTC_STR)
    assert h1_raw["time"].max() < HOLDOUT_START_UTC, "H1 Holdout firewall breach!"
    h1_full = add_derived_h1_chop_features(h1_raw)

    m15_raw = build_uso_m15_features(data_dir=DATA_DIR, end_utc=DEV_END_UTC_STR)
    assert m15_raw["time"].max() < HOLDOUT_START_UTC, "M15 Holdout firewall breach!"
    m15_full = add_derived_m15_chop_features(m15_raw, h1_full)

    m5_dev = pd.read_parquet(DATA_DIR / "USO_M5.parquet")
    m5_dev["time"] = pd.to_datetime(m5_dev["time"], utc=True)
    m5_dev = m5_dev[m5_dev["time"] <= pd.Timestamp(DEV_END_UTC_STR)].sort_values("time").reset_index(drop=True)
    assert m5_dev["time"].max() < HOLDOUT_START_UTC, "M5 Holdout firewall breach!"

    causality_audit = run_derived_causality_audit(h1_full, m15_full)
    print(f"[Firewall & Causality] H1 max={h1_full['time'].max().isoformat()} | "
          f"M15 max={m15_full['time'].max().isoformat()} | M5 max={m5_dev['time'].max().isoformat()}")
    print(f"[Derived Causality Audit] H1 max|diff|={causality_audit['h1_max_abs_diff']:.2e}, "
          f"M15 max|diff|={causality_audit['m15_max_abs_diff']:.2e} -> PASS")

    # Slice >= 2013 for ML warmup / HMM, and >= 2014-01-01 for Dev evaluation
    h1_13 = prepare_ml_targets_h1(
        h1_full[h1_full["time"] >= TRAIN_START_UTC].copy().reset_index(drop=True)
    )
    hmm_p_trend, hmm_p_chop = build_causal_wf_hmm_h1(h1_13)
    h1_13["hmm_P_trend"] = hmm_p_trend
    h1_13["hmm_P_chop"] = hmm_p_chop

    dev_mask_h1 = (h1_13["time"] >= EVAL_START_UTC).to_numpy()
    h1_dev = h1_13.loc[dev_mask_h1].copy().reset_index(drop=True)
    idx_post_h1 = (h1_dev["time"] >= POST20_START_UTC).to_numpy()
    md_h1_all = prepare_uso_market_data(h1_dev, timeframe="H1")
    md_h1_pre = prepare_uso_market_data(h1_dev.loc[~idx_post_h1].reset_index(drop=True), timeframe="H1")
    md_h1_post = prepare_uso_market_data(h1_dev.loc[idx_post_h1].reset_index(drop=True), timeframe="H1")

    m15_dev = m15_full[m15_full["time"] >= EVAL_START_UTC].copy().reset_index(drop=True)
    idx_post_m15 = (m15_dev["time"] >= POST20_START_UTC).to_numpy()
    md_m15_all = prepare_uso_market_data(m15_dev, timeframe="M15", atr_col="atr14_m15")
    md_m15_pre = prepare_uso_market_data(m15_dev.loc[~idx_post_m15].reset_index(drop=True), timeframe="M15", atr_col="atr14_m15")
    md_m15_post = prepare_uso_market_data(m15_dev.loc[idx_post_m15].reset_index(drop=True), timeframe="M15", atr_col="atr14_m15")

    print(f"[Slices] H1 Dev={len(h1_dev)} rows ({h1_dev['time'].min().date()}..{h1_dev['time'].max().date()}) | "
          f"M15 Dev={len(m15_dev)} rows | M5 Dev={len(m5_dev)} rows")

    # =========================================================================
    # HYPOTHESIS C1: Orthogonal Residual & Cross-Asset Spread Reversion (H1 & M15)
    # =========================================================================
    print("\n--- Running C1 (Orthogonal Residual & Spread Reversion, H1 & M15) ---")
    g_h1_chop = ((h1_dev["er_20"] < 0.25) | (h1_dev["chop_14"] > 55.0)).to_numpy()
    g_h1_er30 = (h1_dev["er_20"] < 0.30).to_numpy()
    g_h1_pure = g_h1_chop & ~(((h1_dev["er_20"] > 0.35) | (h1_dev["adx_14"] > 25.0)).to_numpy())
    g_h1_vr = (h1_dev["vr_1d_1h"] < 1.0).to_numpy() & ((h1_dev["er_20"] < 0.30) | (h1_dev["chop_14"] > 52.0)).to_numpy()
    g_h1_hmm = (h1_dev["hmm_P_chop"] >= 0.55).to_numpy()

    def _h1_arr(col: str) -> np.ndarray:
        return np.nan_to_num(h1_dev[col].to_numpy(dtype=np.float64), nan=0.0)

    c1_core_sc = _h1_arr("c1_core_score")
    c1_wide_sc = _h1_arr("c1_wide_score")
    rev_comb_sc = _h1_arr("chop_rev_comb")
    macro_only_sc = _h1_arr("chop_macro_score")
    or1d_fade = -_h1_arr("orth_resid_1d_z")
    xop_fade = -_h1_arr("uso_xop_z20")

    def _thresh_sig(score: np.ndarray, gate: np.ndarray, thr: float) -> np.ndarray:
        return np.where(gate & (score >= thr), 1, np.where(gate & (score <= -thr), -1, 0)).astype(np.int8)

    c1_specs: List[Tuple[str, np.ndarray, float, Optional[int], bool, str]] = [
        ("C1_Pure_Orth1d_1.5_PureChop_7h", _thresh_sig(or1d_fade, g_h1_pure, 1.5), 2.0, 7, False, "H1"),
        ("C1_Pure_USOXOP_1.5_Chop_7h", _thresh_sig(xop_fade, g_h1_chop, 1.5), 2.0, 7, False, "H1"),
        ("C1_Pure_RevComb_0.8_Chop_7h", _thresh_sig(rev_comb_sc, g_h1_chop, 0.8), 2.0, 7, False, "H1"),
        ("C1_Pure_RevComb_0.8_VR_7h", _thresh_sig(rev_comb_sc, g_h1_vr, 0.8), 2.0, 7, False, "H1"),
        ("C1_Pure_RevComb_0.8_HMM_7h", _thresh_sig(rev_comb_sc, g_h1_hmm, 0.8), 2.0, 7, False, "H1"),
        ("C1_Pure_MacroChop_0.8_Chop_7h", _thresh_sig(macro_only_sc, g_h1_chop, 0.8), 2.0, 7, False, "H1"),
        ("C1_Core_t0.60_Chop_sl2.0_7h", _thresh_sig(c1_core_sc, g_h1_chop, 0.60), 2.0, 7, False, "H1"),
        ("C1_Core_t0.70_Chop_sl2.0_7h", _thresh_sig(c1_core_sc, g_h1_chop, 0.70), 2.0, 7, False, "H1"),
        ("C1_Core_t0.75_Chop_sl2.0_7h", _thresh_sig(c1_core_sc, g_h1_chop, 0.75), 2.0, 7, False, "H1"),
        ("C1_Core_t0.75_Chop_sl2.5_7h", _thresh_sig(c1_core_sc, g_h1_chop, 0.75), 2.5, 7, False, "H1"),
        ("C1_Core_t0.80_Chop_sl2.0_7h", _thresh_sig(c1_core_sc, g_h1_chop, 0.80), 2.0, 7, False, "H1"),
        ("C1_Core_t0.90_Chop_sl2.0_7h", _thresh_sig(c1_core_sc, g_h1_chop, 0.90), 2.0, 7, False, "H1"),
        ("C1_Core_t0.75_ER30_sl2.0_7h", _thresh_sig(c1_core_sc, g_h1_er30, 0.75), 2.0, 7, False, "H1"),
        ("C1_Core_t0.75_VR_sl2.0_7h", _thresh_sig(c1_core_sc, g_h1_vr, 0.75), 2.0, 7, False, "H1"),
        ("C1_Core_t0.75_HMM_sl2.0_7h", _thresh_sig(c1_core_sc, g_h1_hmm, 0.75), 2.0, 7, False, "H1"),
        ("C1_Wide_t0.60_Chop_sl2.5_7h", _thresh_sig(c1_wide_sc, g_h1_chop, 0.60), 2.5, 7, False, "H1"),
        ("C1_Core_t0.60_Chop_sl2.0_Intra", _thresh_sig(c1_core_sc, g_h1_chop, 0.60), 2.0, None, True, "H1"),
        ("C1_Wide_t0.80_Chop_sl2.0_Intra", _thresh_sig(c1_wide_sc, g_h1_chop, 0.80), 2.0, None, True, "H1"),
    ]

    # Also test C1 on M15 (intraday_flat=True) using causal H1+1h C1 score + M15 VWAP pullback confirmation
    m15_mins = m15_dev["mins_from_open"].to_numpy()
    m15_h1_er = np.nan_to_num(m15_dev["h1_er_20"].to_numpy(dtype=np.float64), nan=1.0)
    m15_h1_ch = np.nan_to_num(m15_dev["h1_chop_14"].to_numpy(dtype=np.float64), nan=0.0)
    m15_ovx = np.nan_to_num(m15_dev["macro_ovx_level"].to_numpy(dtype=np.float64), nan=99.0)
    m15_vwap = np.nan_to_num(m15_dev["vwap_dist_atr"].to_numpy(dtype=np.float64), nan=0.0)
    m15_c1_sc = np.nan_to_num(m15_dev["h1x_c1_core_score"].to_numpy(dtype=np.float64), nan=0.0)
    m15_is_eia_rel = (
        (m15_dev["is_eia_day"].to_numpy() == 1)
        & (np.abs(np.nan_to_num(m15_dev["mins_since_eia"].to_numpy(dtype=np.float64), nan=999.0)) <= 30.0)
    )
    g_m15_chop = ((m15_h1_er < 0.25) | (m15_h1_ch > 55.0)) & (m15_ovx < 55.0) & (~m15_is_eia_rel)

    sig_c1_m15_raw = np.where(
        g_m15_chop & (m15_mins >= 15) & (m15_mins <= 240) & (m15_c1_sc >= 0.75) & (m15_vwap <= -0.5),
        1,
        np.where(g_m15_chop & (m15_mins >= 15) & (m15_mins <= 240) & (m15_c1_sc <= -0.75) & (m15_vwap >= 0.5), -1, 0),
    ).astype(np.int8)
    c1_specs.append(("C1_M15_Core0.75_VWAPPullback_Intra", sig_c1_m15_raw, 3.0, None, True, "M15"))

    c1_leaderboard: List[Dict[str, Any]] = []
    for cname, sig, sl, mb, flat, tf in c1_specs:
        if tf == "H1":
            rec, _ = evaluate_candidate(
                cname, "C1", tf, sig, md_h1_all, md_h1_pre, md_h1_post, idx_post_h1,
                sl_atr_mult=sl, tp_tiers=[(1.5, 1.0)], max_bars=mb, intraday_flat=flat,
            )
        else:
            rec, _ = evaluate_candidate(
                cname, "C1", tf, sig, md_m15_all, md_m15_pre, md_m15_post, idx_post_m15,
                sl_atr_mult=sl, tp_tiers=[(1.5, 1.0)], max_bars=mb, intraday_flat=flat,
            )
        c1_leaderboard.append(rec)
    c1_leaderboard.sort(key=lambda r: r["full_1x"]["sharpe"], reverse=True)
    for r in c1_leaderboard[:6]:
        print(f"  [C1] {r['name']:36s} | Tr={r['full_1x']['trades']:4d} PF={r['full_1x']['pf']:.2f}/{r['full_2x']['pf']:.2f} "
              f"NetR={r['full_1x']['net_r']:+6.1f}/{r['full_2x']['net_r']:+6.1f} Sh={r['full_1x']['sharpe']:+.2f}/{r['full_2x']['sharpe']:+.2f} "
              f"Pre={r['pre20_1x']['net_r']:+5.1f} Post={r['post20_1x']['net_r']:+5.1f}/{r['post20_2x']['net_r']:+5.1f}")

    # =========================================================================
    # HYPOTHESIS C2: Intraday M15 Opening-Gap & VWAP / OR Exhaustion Fade
    # =========================================================================
    print("\n--- Running C2 (Intraday M15 Opening-Gap, VWAP & OR Exhaustion Fade) ---")
    m15_or_pos = np.nan_to_num(m15_dev["or_pos"].to_numpy(dtype=np.float64), nan=0.5)
    m15_gap_z = np.nan_to_num(m15_dev["gap_z_m15"].to_numpy(dtype=np.float64), nan=0.0)
    m15_wick = np.nan_to_num(m15_dev["wick_imb_norm"].to_numpy(dtype=np.float64), nan=0.0)
    m15_acc1h = np.nan_to_num(m15_dev["acc_1h"].to_numpy(dtype=np.float64), nan=0.0)
    g_m15_calm = ((m15_h1_er < 0.25) | (m15_h1_ch > 55.0)) & (m15_ovx < 50.0) & (~m15_is_eia_rel)

    c2_specs: List[Tuple[str, np.ndarray, float]] = [
        (
            "C2_M15_Gap2.0_Wick0.10_PostOpen_Intra",
            np.where(
                g_m15_calm & (m15_mins >= 15) & (m15_mins <= 90) & (m15_gap_z <= -2.0) & (m15_wick >= 0.10),
                1,
                np.where(g_m15_calm & (m15_mins >= 15) & (m15_mins <= 90) & (m15_gap_z >= 2.0) & (m15_wick <= -0.10), -1, 0),
            ).astype(np.int8),
            2.5,
        ),
        (
            "C2_M15_Gap2.0_Wick0.15_PostOpen_Intra",
            np.where(
                g_m15_calm & (m15_mins >= 15) & (m15_mins <= 90) & (m15_gap_z <= -2.0) & (m15_wick >= 0.15),
                1,
                np.where(g_m15_calm & (m15_mins >= 15) & (m15_mins <= 90) & (m15_gap_z >= 2.0) & (m15_wick <= -0.15), -1, 0),
            ).astype(np.int8),
            2.5,
        ),
        (
            "C2_M15_Gap2.25_Wick0.10_PostOpen_Intra",
            np.where(
                g_m15_calm & (m15_mins >= 15) & (m15_mins <= 90) & (m15_gap_z <= -2.25) & (m15_wick >= 0.10),
                1,
                np.where(g_m15_calm & (m15_mins >= 15) & (m15_mins <= 90) & (m15_gap_z >= 2.25) & (m15_wick <= -0.10), -1, 0),
            ).astype(np.int8),
            2.5,
        ),
        (
            "C2_M15_Gap1.5_Wick0.10_PostOpen_Intra",
            np.where(
                g_m15_calm & (m15_mins >= 15) & (m15_mins <= 90) & (m15_gap_z <= -1.5) & (m15_wick >= 0.10),
                1,
                np.where(g_m15_calm & (m15_mins >= 15) & (m15_mins <= 90) & (m15_gap_z >= 1.5) & (m15_wick <= -0.10), -1, 0),
            ).astype(np.int8),
            2.5,
        ),
        (
            "C2_M15_VWAP2.5_AccAndWick_Intra",
            np.where(
                g_m15_calm & (m15_mins >= 30) & (m15_mins <= 315) & (m15_vwap <= -2.5) & (m15_acc1h > 0.0) & (m15_wick >= 0.05),
                1,
                np.where(g_m15_calm & (m15_mins >= 30) & (m15_mins <= 315) & (m15_vwap >= 2.5) & (m15_acc1h < 0.0) & (m15_wick <= -0.05), -1, 0),
            ).astype(np.int8),
            2.5,
        ),
        (
            "C2_M15_VWAP2.5_Wick_WideSL4_Intra",
            np.where(
                g_m15_calm & (m15_mins >= 30) & (m15_mins <= 300) & (m15_vwap <= -2.5) & ((m15_wick >= 0.05) | (m15_acc1h > 0.0)),
                1,
                np.where(g_m15_calm & (m15_mins >= 30) & (m15_mins <= 300) & (m15_vwap >= 2.5) & ((m15_wick <= -0.05) | (m15_acc1h < 0.0)), -1, 0),
            ).astype(np.int8),
            4.0,
        ),
        (
            "C2_M15_ORPos2.5_Rej_Intra",
            np.where(
                g_m15_calm & (m15_mins >= 30) & (m15_mins <= 270) & (m15_or_pos <= -2.0) & ((m15_wick >= 0.10) | (m15_acc1h > 0.0)),
                1,
                np.where(g_m15_calm & (m15_mins >= 30) & (m15_mins <= 270) & (m15_or_pos >= 3.0) & ((m15_wick <= -0.10) | (m15_acc1h < 0.0)), -1, 0),
            ).astype(np.int8),
            2.5,
        ),
    ]

    c2_leaderboard: List[Dict[str, Any]] = []
    sig_c2_champ = c2_specs[0][1]
    for cname, sig, sl in c2_specs:
        rec, _ = evaluate_candidate(
            cname, "C2", "M15", sig, md_m15_all, md_m15_pre, md_m15_post, idx_post_m15,
            sl_atr_mult=sl, tp_tiers=[(1.5, 1.0)], max_bars=None, intraday_flat=True,
        )
        c2_leaderboard.append(rec)
    c2_leaderboard.sort(key=lambda r: r["full_1x"]["sharpe"], reverse=True)
    for r in c2_leaderboard:
        print(f"  [C2] {r['name']:38s} | Tr={r['full_1x']['trades']:4d} PF={r['full_1x']['pf']:.2f}/{r['full_2x']['pf']:.2f} "
              f"NetR={r['full_1x']['net_r']:+5.1f}/{r['full_2x']['net_r']:+5.1f} Sh={r['full_1x']['sharpe']:+.2f}/{r['full_2x']['sharpe']:+.2f} "
              f"Pre={r['pre20_1x']['net_r']:+5.1f} Post={r['post20_1x']['net_r']:+5.1f}/{r['post20_2x']['net_r']:+5.1f}")

    # =========================================================================
    # HYPOTHESIS C3: Purged Walk-Forward Short-Horizon Chop ML (4h, 1d, RTH; Q & M)
    # =========================================================================
    print("\n--- Running C3 (Purged Walk-Forward Chop ML: 4h / 1d / RTH, Q & M refits) ---")
    ml_runs_spec = [
        ("C3_Q_Exp_1d", "y_1d", "t_end_1d", "Q", None, True, 1500.0, 35.0, 150, 7, False),
        ("C3_Q_Rol4Y_1d", "y_1d", "t_end_1d", "Q", 4.0, True, 1500.0, 35.0, 150, 7, False),
        ("C3_M_Exp_1d", "y_1d", "t_end_1d", "M", None, True, 1500.0, 35.0, 150, 7, False),
        ("C3_Q_Exp_4h", "y_4h", "t_end_4h", "Q", None, True, 1500.0, 35.0, 150, 4, False),
        ("C3_Q_Exp_RTH", "y_rth", "t_end_rth", "Q", None, True, 1500.0, 35.0, 150, None, True),
        ("C3_M_Exp_RTH", "y_rth", "t_end_rth", "M", None, True, 1500.0, 35.0, 150, None, True),
    ]

    c3_ic_summary: Dict[str, Any] = {}
    c3_leaderboard: List[Dict[str, Any]] = []
    c3_preds_store: Dict[str, Dict[str, np.ndarray]] = {}

    for run_lbl, tgt, tend, freq, ty, c_only, r_alpha, l_lam, l_mc, mb, flat in ml_runs_spec:
        wf = run_purged_wf_chop_ml(
            h1_13, tgt, tend, C3_COMPACT_FEATURES,
            freq=freq, train_years=ty, chop_train_only=c_only,
            ridge_alpha=r_alpha, lgb_reg_lambda=l_lam, lgb_min_child=l_mc,
        )
        c3_ic_summary[run_lbl] = {"audit": wf["audit"], "ic": wf["ic"]}
        c3_preds_store[run_lbl] = {
            "ridge": wf["pred_ridge"][dev_mask_h1],
            "lgbm": wf["pred_lgb"][dev_mask_h1],
            "ens": wf["pred_ens"][dev_mask_h1],
        }
        print(f"  [C3 IC] {run_lbl:14s} (folds={wf['audit']['n_folds']:3d}, min_emb={wf['audit']['min_embargo_days_observed']:.1f}d/{wf['audit']['min_embargo_bars_observed']}b): "
              f"Ridge={wf['ic']['ridge']['full_chop']:+.4f} LGBM={wf['ic']['lgbm']['full_chop']:+.4f} "
              f"(post={wf['ic']['lgbm']['post20_chop']:+.4f}) Ens={wf['ic']['ensemble']['full_chop']:+.4f} "
              f"(post={wf['ic']['ensemble']['post20_chop']:+.4f})")

        # Evaluate Ridge, LightGBM, and Ridge+LGBM Ensemble across clean thresholds
        eval_grid = [
            ("Ridge", "ridge", 1.0, 2.5),
            ("LGBM", "lgbm", 1.0, 2.5),
            ("LGBM", "lgbm", 1.2, 2.0),
            ("Ens", "ens", 0.8, 2.5),
            ("Ens", "ens", 1.0, 2.5),
            ("Ens", "ens", 1.2, 2.5),
        ]
        for ml_lbl, pkey, thr, sl in eval_grid:
            p_arr = np.nan_to_num(c3_preds_store[run_lbl][pkey], nan=0.0)
            sig = _thresh_sig(p_arr, g_h1_chop, thr)
            cname = f"{run_lbl}_{ml_lbl}_t{thr:.1f}_sl{sl:.1f}"
            rec, _ = evaluate_candidate(
                cname, "C3", "H1", sig, md_h1_all, md_h1_pre, md_h1_post, idx_post_h1,
                sl_atr_mult=sl, tp_tiers=[(1.5, 1.0)], max_bars=mb, intraday_flat=flat,
                meta={"ml_run": run_lbl, "model": ml_lbl, "threshold": thr},
            )
            c3_leaderboard.append(rec)

    c3_leaderboard.sort(key=lambda r: r["full_1x"]["sharpe"], reverse=True)
    print("  Top 6 C3 Purged-WF ML strategies (base 1.5R TP):")
    for r in c3_leaderboard[:6]:
        print(f"    {r['name']:36s} | Tr={r['full_1x']['trades']:4d} PF={r['full_1x']['pf']:.2f}/{r['full_2x']['pf']:.2f} "
              f"NetR={r['full_1x']['net_r']:+6.1f}/{r['full_2x']['net_r']:+6.1f} Sh={r['full_1x']['sharpe']:+.2f}/{r['full_2x']['sharpe']:+.2f} "
              f"Pre={r['pre20_1x']['net_r']:+5.1f} Post={r['post20_1x']['net_r']:+5.1f}/{r['post20_2x']['net_r']:+5.1f}")

    # =========================================================================
    # MANDATORY TARGET 1, 2, 3 (TP1/TP2/TP3) EXIT EXPERIMENTATION (ZERO BE!)
    # =========================================================================
    print("\n--- Running Mandatory Target 1/2/3 (TP1/TP2/TP3) Exit Matrix (ZERO Breakeven) ---")
    sig_c1_75 = _thresh_sig(c1_core_sc, g_h1_chop, 0.75)
    sig_c1_60 = _thresh_sig(c1_core_sc, g_h1_chop, 0.60)
    pred_c3_q1d_lgbm = np.nan_to_num(c3_preds_store["C3_Q_Exp_1d"]["lgbm"], nan=0.0)
    pred_c3_m1d_lgbm = np.nan_to_num(c3_preds_store["C3_M_Exp_1d"]["lgbm"], nan=0.0)
    pred_c3_mrth_ens = np.nan_to_num(c3_preds_store["C3_M_Exp_RTH"]["ens"], nan=0.0)

    sig_c3_q1d_12 = _thresh_sig(pred_c3_q1d_lgbm, g_h1_chop, 1.2)
    sig_c3_q1d_10 = _thresh_sig(pred_c3_q1d_lgbm, g_h1_chop, 1.0)
    sig_c3_m1d_10 = _thresh_sig(pred_c3_m1d_lgbm, g_h1_chop, 1.0)
    sig_c3_mrth_12 = _thresh_sig(pred_c3_mrth_ens, g_h1_chop, 1.2)

    tp_targets = [
        ("C1_Core_t0.75_sl2.0_7h", "C1", "H1", sig_c1_75, 2.0, 7, False),
        ("C1_Core_t0.60_sl2.0_7h", "C1", "H1", sig_c1_60, 2.0, 7, False),
        ("C3_Q_Exp_1d_LGBM_t1.2_sl2.0", "C3", "H1", sig_c3_q1d_12, 2.0, 7, False),
        ("C3_Q_Exp_1d_LGBM_t1.0_sl2.5", "C3", "H1", sig_c3_q1d_10, 2.5, 7, False),
        ("C3_M_Exp_1d_LGBM_t1.0_sl2.0", "C3", "H1", sig_c3_m1d_10, 2.0, 7, False),
        ("C3_M_Exp_RTH_Ens_t1.2_Intra", "C3", "H1", sig_c3_mrth_12, 2.5, None, True),
        ("C2_M15_Gap2.0_Wick0.10_Intra", "C2", "M15", sig_c2_champ, 2.5, None, True),
    ]

    tp123_matrix: Dict[str, List[Dict[str, Any]]] = {}
    tp123_lift_summary: Dict[str, Any] = {}
    sim_cache_for_m5: Dict[str, Dict[str, Any]] = {}

    for base_name, fam, tf, sig, sl, mb, flat in tp_targets:
        rows: List[Dict[str, Any]] = []
        row_by_exit: Dict[str, Dict[str, Any]] = {}
        for elbl, tiers, trm in TP_EXIT_SUITE:
            full_name = f"{base_name}__{elbl}"
            if tf == "H1":
                rec, res1 = evaluate_candidate(
                    full_name, fam, tf, sig, md_h1_all, md_h1_pre, md_h1_post, idx_post_h1,
                    sl_atr_mult=sl, tp_tiers=tiers, trail_mult=trm, max_bars=mb, intraday_flat=flat,
                    include_yearly=(elbl in ("single_1.5R", "single_2.0R", "tp3_1.0_2.0_3.0", "no_tp_time_only")),
                )
            else:
                rec, res1 = evaluate_candidate(
                    full_name, fam, tf, sig, md_m15_all, md_m15_pre, md_m15_post, idx_post_m15,
                    sl_atr_mult=sl, tp_tiers=tiers, trail_mult=trm, max_bars=mb, intraday_flat=flat,
                    include_yearly=(elbl in ("single_1.5R", "tp3_1.0_2.0_3.0")),
                )
            rec["exit_label"] = elbl
            rows.append(rec)
            row_by_exit[elbl] = rec
            sim_cache_for_m5[full_name] = res1
        tp123_matrix[base_name] = rows

        # Compute transparent TP1/2/3 lift comparisons (vs single_1.0R and vs single_1.5R)
        r_10 = row_by_exit["single_1.0R"]
        r_15 = row_by_exit["single_1.5R"]
        r_20 = row_by_exit["single_2.0R"]
        r_tp3 = row_by_exit["tp3_1.0_2.0_3.0"]
        r_tp3_tight = row_by_exit["tp3_0.5_1.0_1.5"]
        r_notp = row_by_exit["no_tp_time_only"]
        best_tp_only = max(
            [x for x in rows if x["exit_label"] != "no_tp_time_only"],
            key=lambda x: (x["full_1x"]["sharpe"], x["full_2x"]["sharpe"]),
        )
        tp123_lift_summary[base_name] = {
            "best_tp_exit": best_tp_only["exit_label"],
            "best_tp_1x_net_r": best_tp_only["full_1x"]["net_r"],
            "best_tp_2x_net_r": best_tp_only["full_2x"]["net_r"],
            "best_tp_1x_sharpe": best_tp_only["full_1x"]["sharpe"],
            "best_tp_1x_dd_pct": best_tp_only["full_1x"]["max_dd_pct"],
            "no_tp_1x_net_r": r_notp["full_1x"]["net_r"],
            "no_tp_1x_sharpe": r_notp["full_1x"]["sharpe"],
            "tp3_1_2_3_vs_single_1.0R_delta_r_1x": r_tp3["full_1x"]["net_r"] - r_10["full_1x"]["net_r"],
            "tp3_1_2_3_vs_single_1.0R_delta_sharpe_1x": r_tp3["full_1x"]["sharpe"] - r_10["full_1x"]["sharpe"],
            "tp3_1_2_3_vs_single_1.5R_delta_dd_pct": r_tp3["full_1x"]["max_dd_pct"] - r_15["full_1x"]["max_dd_pct"],
            "tp3_tight_vs_single_2.0R_delta_wr_pct": r_tp3_tight["full_1x"]["win_rate_pct"] - r_20["full_1x"]["win_rate_pct"],
        }
        print(f"  [TP Matrix] {base_name:30s}: best_tp={best_tp_only['exit_label']:16s} "
              f"(1x={best_tp_only['full_1x']['net_r']:+5.1f}R Sh={best_tp_only['full_1x']['sharpe']:+.2f} DD={best_tp_only['full_1x']['max_dd_pct']:.1f}%) "
              f"| tp3(1/2/3R)={r_tp3['full_1x']['net_r']:+5.1f}R Sh={r_tp3['full_1x']['sharpe']:+.2f} DD={r_tp3['full_1x']['max_dd_pct']:.1f}% "
              f"(vs 1.0R: {r_tp3['full_1x']['net_r']-r_10['full_1x']['net_r']:+5.1f}R)")

    # =========================================================================
    # SELECT TOP 3 H1 CHOP CHAMPIONS FOR PHASE 4C BLENDER + M5 SUB-BAR AUDITS
    # =========================================================================
    # Top 3 H1 Chop sleeves (distinct alpha sources, near-zero pairwise correlation!):
    #   sig_c1: C1_Core_t0.75_sl2.0_7h__single_2.0R   (Orthogonal/Spread + Macro Chop, 1d swing)
    #   sig_c2: C3_Q_Exp_1d_LGBM_t1.2_sl2.0__single_1.5R (Purged WF Quarterly 1d Chop LGBM, 1d swing)
    #   sig_c3: C3_M_Exp_RTH_Ens_t1.2_Intra__single_2.0R (Purged WF Monthly RTH Chop Ensemble, Intraday-Flat!)
    champ_specs = [
        ("sig_c1", "C1_Core_t0.75_sl2.0_7h__single_2.0R", "H1", sig_c1_75, 2.0, [(2.0, 1.0)], None, 7, False),
        ("sig_c2", "C3_Q_Exp_1d_LGBM_t1.2_sl2.0__single_1.5R", "H1", sig_c3_q1d_12, 2.0, [(1.5, 1.0)], None, 7, False),
        ("sig_c3", "C3_M_Exp_RTH_Ens_t1.2_Intra__single_2.0R", "H1", sig_c3_mrth_12, 2.5, [(2.0, 1.0)], None, None, True),
        # Also include high-velocity C1_t0.60, balanced C3_M_Exp_1d_LGBM tp3(1/2/3R), and C2 M15 champion in M5 audits!
        ("alt_c1_vel", "C1_Core_t0.60_sl2.0_7h__single_2.0R", "H1", sig_c1_60, 2.0, [(2.0, 1.0)], None, 7, False),
        ("alt_c3_tp3", "C3_M_Exp_1d_LGBM_t1.0_sl2.0__tp3_1.0_2.0_3.0", "H1", sig_c3_m1d_10, 2.0, [(1.0, 0.34), (2.0, 0.33), (3.0, 0.33)], None, 7, False),
        ("c2_m15_champ", "C2_M15_Gap2.0_Wick0.10_Intra__single_1.5R", "M15", sig_c2_champ, 2.5, [(1.5, 1.0)], None, None, True),
    ]

    print("\n--- Running Independent USO_M5 Sub-Bar Verification (2022-04..2024-06 Dev) ---")
    m5_audits: Dict[str, Any] = {}
    champ_daily_rets: Dict[str, pd.Series] = {}
    overall_champions: List[Dict[str, Any]] = []

    for slot, full_name, tf, sig, sl, tiers, trm, mb, flat in champ_specs:
        res1 = sim_cache_for_m5[full_name]
        # Also simulate 2x to audit M5 parity at BOTH 1x (5bps) and 2x (10bps)
        md_use = md_h1_all if tf == "H1" else md_m15_all
        res2 = simulate_uso(
            md_use, sig, sl_atr_mult=sl, tp_tiers=tiers, trail_mult=trm,
            max_bars=mb, intraday_flat=flat, risk_pct=RISK_PCT,
            max_notional_frac=MAX_NOTIONAL_FRAC, init_equity=INIT_EQUITY, cost_mult=2.0,
        )
        v5_1x = verify_trades_on_sub_bars(res1["trades_df"], m5_dev, cost_bps_rt=5.0)["summary"]
        v5_2x = verify_trades_on_sub_bars(res2["trades_df"], m5_dev, cost_bps_rt=10.0)["summary"]
        m5_audits[full_name] = {"slot": slot, "timeframe": tf, "cost_1x_5bps": v5_1x, "cost_2x_10bps": v5_2x}
        champ_daily_rets[slot] = res1["eq_series"].pct_change().dropna()

        # Find full record from tp123_matrix
        base_key = full_name.split("__")[0]
        rec_match = [r for r in tp123_matrix[base_key] if r["name"] == full_name][0]
        rec_copy = dict(rec_match)
        rec_copy["slot"] = slot
        overall_champions.append(rec_copy)

        print(f"  [M5 Audit] {slot:12s} | {full_name:44s} | cov={v5_1x['covered_trades']:3d} "
              f"1x: {v5_1x['parent_net_r']:+6.2f}->{v5_1x['net_r']:+6.2f}R (diff={v5_1x['diff_net_r']:+.2f}, "
              f"PF {v5_1x['parent_pf']:.2f}->{v5_1x['pf']:.2f}, match={v5_1x['pct_reason_match']:.1f}%) | "
              f"2x: {v5_2x['parent_net_r']:+6.2f}->{v5_2x['net_r']:+6.2f}R")

    # Daily return correlation matrix across champions
    corr_mat = pd.DataFrame(champ_daily_rets).fillna(0.0).corr()
    pairwise_corr = {
        k1: {k2: float(corr_mat.loc[k1, k2]) for k2 in corr_mat.columns}
        for k1 in corr_mat.index
    }
    print("\nPairwise daily return correlations (sig_c1 / sig_c2 / sig_c3 / c2_m15_champ):")
    print(corr_mat.loc[["sig_c1", "sig_c2", "sig_c3", "c2_m15_champ"], ["sig_c1", "sig_c2", "sig_c3", "c2_m15_champ"]].round(3))

    # =========================================================================
    # SAVE TOP 3 DEV CHOP SIGNALS PARQUET (Aligned on H1 Dev 2014..2024-06)
    # =========================================================================
    top3_blender_configs = {
        "sig_c1": {
            "name": "C1_Core_t0.75_sl2.0_7h__single_2.0R",
            "family": "C1_OrthSpread_Macro_Chop",
            "timeframe": "H1",
            "signal_col": "sig_c1",
            "raw_score_col": "sig_c1_score",
            "sim_config": {
                "sl_atr_mult": 2.0,
                "tp_tiers": [[2.0, 1.0]],
                "tp_mode": "r",
                "trail_mult": None,
                "max_bars": 7,
                "intraday_flat": False,
                "risk_pct": RISK_PCT,
                "max_notional_frac": MAX_NOTIONAL_FRAC,
                "breakeven_enabled": False,
            },
            "rule_description": "Chop gate (er_20 < 0.25 | chop_14 > 55.0) & |c1_core_score| >= 0.75 where c1_core_score = -0.35*uso_xop_z20 - 0.25*orth_resid_1d_z + 0.40*chop_macro_score",
        },
        "sig_c2": {
            "name": "C3_Q_Exp_1d_LGBM_t1.2_sl2.0__single_1.5R",
            "family": "C3_PurgedWF_Chop_ML_1d",
            "timeframe": "H1",
            "signal_col": "sig_c2",
            "raw_score_col": "sig_c2_raw_pred",
            "sim_config": {
                "sl_atr_mult": 2.0,
                "tp_tiers": [[1.5, 1.0]],
                "tp_mode": "r",
                "trail_mult": None,
                "max_bars": 7,
                "intraday_flat": False,
                "risk_pct": RISK_PCT,
                "max_notional_frac": MAX_NOTIONAL_FRAC,
                "breakeven_enabled": False,
            },
            "rule_description": "Chop gate (er_20 < 0.25 | chop_14 > 55.0) & |wf_q_exp_1d_lgbm_norm| >= 1.2 (Purged Quarterly Expanding LightGBM, >=5d/35-bar embargo, fold-internal StandardScaler & causal HMM)",
        },
        "sig_c3": {
            "name": "C3_M_Exp_RTH_Ens_t1.2_Intra__single_2.0R",
            "family": "C3_PurgedWF_Chop_ML_RTH_IntradayFlat",
            "timeframe": "H1",
            "signal_col": "sig_c3",
            "raw_score_col": "sig_c3_raw_pred",
            "sim_config": {
                "sl_atr_mult": 2.5,
                "tp_tiers": [[2.0, 1.0]],
                "tp_mode": "r",
                "trail_mult": None,
                "max_bars": None,
                "intraday_flat": True,
                "risk_pct": RISK_PCT,
                "max_notional_frac": MAX_NOTIONAL_FRAC,
                "breakeven_enabled": False,
            },
            "rule_description": "Chop gate (er_20 < 0.25 | chop_14 > 55.0) & |wf_m_exp_rth_ens_norm| >= 1.2 (Purged Monthly Expanding Ridge+LGBM predicting intraday RTH return, flat daily by 15:45 NY)",
        },
    }

    c2_m15_champion_config = {
        "name": "C2_M15_Gap2.0_Wick0.10_Intra__single_1.5R",
        "family": "C2_M15_GapExhaustion_Fade",
        "timeframe": "M15",
        "sim_config": {
            "sl_atr_mult": 2.5,
            "tp_tiers": [[1.5, 1.0]],
            "tp_mode": "r",
            "trail_mult": None,
            "max_bars": None,
            "intraday_flat": True,
            "atr_col": "atr14_m15",
            "risk_pct": RISK_PCT,
            "max_notional_frac": MAX_NOTIONAL_FRAC,
            "breakeven_enabled": False,
        },
        "rule_description": "M15 Chop calm gate ((h1_er_20 < 0.25 | h1_chop_14 > 55.0) & macro_ovx_level < 50 & non-EIA-release) & mins_from_open in [15..90] & |gap_z_m15| >= 2.0 confirmed by opposing wick_imb_norm >= 0.10",
    }

    sig_df = pd.DataFrame({
        "time": h1_dev["time"],
        "ny_date": h1_dev["ny_date"].astype(str),
        "close": h1_dev["close"].astype(np.float64),
        "atr14": h1_dev["atr14"].astype(np.float64),
        "er_20": h1_dev["er_20"].astype(np.float64),
        "chop_14": h1_dev["chop_14"].astype(np.float64),
        "adx_14": h1_dev["adx_14"].astype(np.float64),
        "vr_1d_1h": h1_dev["vr_1d_1h"].astype(np.float64),
        "hmm_P_trend": h1_dev["hmm_P_trend"].astype(np.float64),
        "hmm_P_chop": h1_dev["hmm_P_chop"].astype(np.float64),
        "sig_c1": sig_c1_75.astype(np.int8),
        "sig_c2": sig_c3_q1d_12.astype(np.int8),
        "sig_c3": sig_c3_mrth_12.astype(np.int8),
        "sig_c1_score": c1_core_sc.astype(np.float64),
        "sig_c2_raw_pred": pred_c3_q1d_lgbm.astype(np.float64),
        "sig_c3_raw_pred": pred_c3_mrth_ens.astype(np.float64),
    })
    assert sig_df["time"].max() < HOLDOUT_START_UTC, "Output parquet holdout firewall breach!"
    assert len(sig_df) == len(h1_dev)

    table = pa.Table.from_pandas(sig_df, preserve_index=False)
    existing_meta = dict(table.schema.metadata or {})
    existing_meta[b"p3b_top3_configs_json"] = json.dumps(_sanitize_json(top3_blender_configs)).encode("utf-8")
    table = table.replace_schema_metadata(existing_meta)
    OUT_PARQUET_PATH.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, OUT_PARQUET_PATH)

    # =========================================================================
    # SAVE COMPREHENSIVE RESULTS JSON (ZERO NaN / Inf)
    # =========================================================================
    results_payload = _sanitize_json({
        "firewall": {
            "holdout_sealed_from_utc": HOLDOUT_START_UTC.isoformat(),
            "dev_end_utc": DEV_END_UTC_STR,
            "eval_span_start_utc": EVAL_START_UTC.isoformat(),
            "post20_start_utc": POST20_START_UTC.isoformat(),
            "verified_max_h1_time_utc": h1_dev["time"].max().isoformat(),
            "verified_max_m15_time_utc": m15_dev["time"].max().isoformat(),
            "verified_max_m5_time_utc": m5_dev["time"].max().isoformat(),
            "h1_dev_rows": int(len(h1_dev)),
            "m15_dev_rows": int(len(m15_dev)),
            "m5_dev_rows": int(len(m5_dev)),
            "breakeven_enabled": False,
            "friday_1545_ny_auto_flat": True,
            "sunday_blackout": True,
            "risk_pct": RISK_PCT,
            "max_notional_frac": MAX_NOTIONAL_FRAC,
            "derived_causality_audit": causality_audit,
        },
        "overall_champion_leaderboard": overall_champions,
        "top3_blender_configs": top3_blender_configs,
        "c2_m15_champion_config": c2_m15_champion_config,
        "pairwise_daily_ret_corr": pairwise_corr,
        "c1_orth_spread_macro_leaderboard": c1_leaderboard,
        "c2_m15_intraday_fade_leaderboard": c2_leaderboard,
        "c3_purged_wf_ml_ic_summary": c3_ic_summary,
        "c3_purged_wf_ml_leaderboard": c3_leaderboard,
        "tp123_exit_matrix": tp123_matrix,
        "tp123_lift_summary": tp123_lift_summary,
        "m5_sub_bar_audits": m5_audits,
        "runtime_seconds": time.time() - t0,
    })
    _assert_no_nan_inf(results_payload)
    OUT_JSON_PATH.write_text(json.dumps(results_payload, indent=2), encoding="utf-8")

    print("\n" + "=" * 88)
    print(f"COMPLETE in {time.time() - t0:.1f}s")
    print(f"Saved JSON   : {OUT_JSON_PATH} ({OUT_JSON_PATH.stat().st_size / 1024.0:.1f} KB)")
    print(f"Saved Parquet: {OUT_PARQUET_PATH} ({len(sig_df)} H1 rows, max={sig_df['time'].max().isoformat()})")
    print("=" * 88)


if __name__ == "__main__":
    main()
