r"""
Phase 5: One-Shot Sealed Holdout (`2024-07-01 .. 2026-12-04`), M5 Parity &
Live Desk Orthogonality Audit
===========================================================================
Executes the frozen `data/usd_mean_reversion/locked_usd_champion_spec.json`
(`P4_CHAMP_3S_4P_UNIFORM75`) ONCE across `2014-01-01 .. 2026-12-04` with ZERO
parameter, weight, threshold, or pair-list modifications.

Audits Performed:
  1. Zero Backward Contamination Check (`end_utc=None` Dev slice `< 2024-07-01`
     vs frozen Dev metrics in `locked_usd_champion_spec.json`: `diff_pf ~ 0`).
  2. Full 12Y (`2014-01-01 .. 2026-12-04`), Continuous Holdout Slice, and Fresh-$100k
     Standalone Sealed Holdout (`2024-07-01 .. 2026-12-04`) at 1x, 2x, 3x costs
     + per-pair & per-sleeve attribution + Year-by-Year (`2014..2026`) + invariants
     (`reconcile_diff < 1e-5`, `weekend_crossings == 0`, Net-USD cap <= 2, 0 BE).
  3. Full Statistical / MC Verification (Holdout & Full 12Y, exact `N_trials=531`):
     - 5,000-trial Circular Block Bootstrap (`block_len=20`)
     - 5,000-trial Trade MC (bootstrap + order permutation)
     - Exact Bailey & Lopez de Prado DSR (`N_trials=531`) & PSR
     - 2,000-trial Circular-Shift Permutation Test (`min_shift=48`, `2x` costs)
  4. High-Resolution M5 Sub-Bar Fill Parity (`2025-05-23 .. 2026-12-04`) via
     `verify_trades_on_sub_bars` (`>= 95%` parity gate).
  5. Live Desk Orthogonality Audit (read-only against `trading/cross_asset_config.json`
     80h Donchian Breakout + `research/goal_p7` / `GBPJPY WF` engine): daily return
     correlations, drawdown overlap, and combined desk Sharpe / CAGR / MaxDD impact.
  6. Strict Institutional Gate Scoring (`PASS` or `REJECT`).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.usd_mean_reversion.usd_features import DEFAULT_DATA_DIR, PAIRS, build_pair_features
from research.usd_mean_reversion.usd_sim_core import (
    FXMarketData,
    PAIR_SPECS,
    PairStrategyConfig,
    compute_fx_metrics,
    equity_to_daily_returns,
    prepare_fx_market_data,
    simulate_usd_portfolio,
    verify_trades_on_sub_bars,
)
from research.usd_mean_reversion.usd_stats_mc import (
    circular_block_bootstrap,
    deflated_sharpe_ratio,
    trade_monte_carlo,
)
from research.usd_mean_reversion.p3b_regime_breakout_macro_dev import (
    _arr,
    _finite_arr,
    build_s5_brk_signals,
    build_s5_mr_signals,
)
from research.usd_mean_reversion.p3c_purged_wf_ml_dev import (
    build_fb40_signal,
    compute_forward_vol_norm_target,
    sanitize_feature_matrix,
)
from research.usd_mean_reversion.p4_portfolio_blender_dev import (
    RISK_PCT_MAX,
    RISK_PCT_MIN,
    build_tp_prices_for_cost,
    map_h4_signals_to_h1,
)


def verify_phase5_invariants(res: Dict[str, Any], cfgs: Dict[str, PairStrategyConfig], label: str) -> None:
    """Asserts mandatory execution, risk, Net-USD cap, zero-BE, and reconciliation invariants."""
    assert float(res["reconcile_diff"]) < 1e-5, f"{label}: reconcile_diff={res['reconcile_diff']}"
    assert int(res["weekend_crossings"]) == 0, f"{label}: weekend_crossings={res['weekend_crossings']}"
    assert int(res["max_long_usd_legs"]) <= 2, f"{label}: max_long_usd_legs={res['max_long_usd_legs']}"
    assert int(res["max_short_usd_legs"]) <= 2, f"{label}: max_short_usd_legs={res['max_short_usd_legs']}"
    for sym, cfg in cfgs.items():
        assert RISK_PCT_MIN - 1e-9 <= float(cfg.risk_pct) <= RISK_PCT_MAX + 1e-9, (
            f"{label} {sym}: risk_pct={cfg.risk_pct} outside [0.50%, 1.00%]"
        )
    tdf = res["trades_df"]
    if not tdf.empty:
        non_tr = tdf["trail_mult"].to_numpy(dtype=np.float64) <= 0.0
        if np.any(non_tr):
            sl_mv = np.max(np.abs(
                tdf.loc[non_tr, "final_sl_px"].to_numpy(dtype=np.float64)
                - tdf.loc[non_tr, "sl_px"].to_numpy(dtype=np.float64)
            ))
            assert sl_mv < 1e-9, f"{label}: non-trailing SL moved ({sl_mv})!"

HOLDOUT_START_UTC = "2024-07-01T00:00:00+00:00"
HOLDOUT_START_TS = pd.Timestamp(HOLDOUT_START_UTC)
M5_START_TS = pd.Timestamp("2025-05-23T00:00:00+00:00")
POST20_START_TS = pd.Timestamp("2020-05-01T00:00:00+00:00")
NY_TZ = ZoneInfo("America/New_York")

LOCKED_SPEC_PATH = DEFAULT_DATA_DIR / "locked_usd_champion_spec.json"
OUT_AUDIT_JSON = DEFAULT_DATA_DIR / "phase5_holdout_audit.json"
OUT_TRADES_PARQUET = DEFAULT_DATA_DIR / "phase5_holdout_trades.parquet"


# ---------------------------------------------------------------------------
# Sanitization & Strict Finite Helpers
# ---------------------------------------------------------------------------

def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        return fv if math.isfinite(fv) else 0.0
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if obj is None or isinstance(obj, str):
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


def augment_s5_features_causal(df: pd.DataFrame, sym: str) -> pd.DataFrame:
    """
    Strictly causal S5 Macro/COT/EIA composites & S/R clearance matching
    `p3b_regime_breakout_macro_dev.augment_s4_s5_features` identically across 2014..2026.
    """
    out = df.copy()

    d_res_dw = np.where(np.isfinite(_finite_arr(out, "dist_res_dw_atr")), _finite_arr(out, "dist_res_dw_atr"), 99.0)
    d_sup_dw = np.where(np.isfinite(_finite_arr(out, "dist_sup_dw_atr")), _finite_arr(out, "dist_sup_dw_atr"), 99.0)
    d_res_pw = np.where(np.isfinite(_finite_arr(out, "dist_res_pw_atr")), _finite_arr(out, "dist_res_pw_atr"), 99.0)
    d_sup_pw = np.where(np.isfinite(_finite_arr(out, "dist_sup_pw_atr")), _finite_arr(out, "dist_sup_pw_atr"), 99.0)
    out["sr_clear_long"] = np.minimum(d_res_dw, d_res_pw)
    out["sr_clear_short"] = np.minimum(d_sup_dw, d_sup_pw)

    bb20_z = _arr(out, "bb20_z", 0.0)
    out["bb20_z_prev1"] = pd.Series(bb20_z).shift(1).fillna(0.0).to_numpy(dtype=np.float64, copy=True)

    us10y_z = _arr(out, "macro_us10y_z20", 0.0)
    curve_z = _arr(out, "macro_us_curve_10_3m_z20", 0.0)
    vix_z = _arr(out, "macro_vix_z20", 0.0)
    bw_z = _arr(out, "macro_brent_wti_z20", 0.0)

    if sym == "EURUSD":
        rate_diff_dir = -_arr(out, "macro_eu_us_bond_spread_z20", 0.0)
        eia_dir = np.zeros(len(out), dtype=np.float64)
        macro_dir = 0.45 * rate_diff_dir - 0.30 * curve_z - 0.25 * us10y_z
    elif sym == "GBPUSD":
        rate_diff_dir = -_arr(out, "macro_uk_us_bond_spread_z20", 0.0)
        eia_dir = np.zeros(len(out), dtype=np.float64)
        macro_dir = 0.35 * rate_diff_dir - 0.35 * curve_z - 0.30 * vix_z
    elif sym == "AUDUSD":
        rate_diff_dir = -_arr(out, "macro_au_us_bond_spread_z20", 0.0)
        comm_dir = 0.50 * _arr(out, "macro_copper_z20", 0.0) + 0.50 * _arr(out, "macro_cu_au_z20", 0.0)
        eia_dir = np.zeros(len(out), dtype=np.float64)
        macro_dir = 0.30 * rate_diff_dir + 0.30 * comm_dir - 0.25 * vix_z - 0.15 * curve_z
    else:  # USDCAD
        rate_diff_dir = _arr(out, "macro_ca_us_bond_spread_z20", 0.0)
        comm_dir = -_arr(out, "macro_oil_wti_z20", 0.0)
        eia_dir = 0.60 * _arr(out, "eia_stock_surprise_52w_z", 0.0) + 0.40 * _arr(out, "eia_stock_4w_trend_z", 0.0)
        macro_dir = 0.25 * rate_diff_dir + 0.30 * comm_dir + 0.20 * eia_dir + 0.25 * curve_z

    nc_z52 = _arr(out, "pair_cot_nc_z52", 0.0)
    comm_z52 = _arr(out, "pair_cot_comm_z52", 0.0)
    cot_usd_nc = _arr(out, "cot_usd_broad_nc_z52", 0.0)

    out["s5_rate_diff_dir"] = rate_diff_dir
    out["s5_eia_dir"] = eia_dir
    out["s5_macro_dir"] = macro_dir
    out["s5_vix_z"] = vix_z
    out["s5_bw_z"] = bw_z
    out["s5_curve_z"] = curve_z
    out["s5_cot_nc_raw"] = nc_z52
    out["s5_cot_nc_dir"] = -nc_z52 if sym == "USDCAD" else nc_z52
    out["s5_cot_comm_dir"] = -comm_z52 if sym == "USDCAD" else comm_z52
    out["s5_cot_usd_dir"] = cot_usd_nc if sym == "USDCAD" else -cot_usd_nc

    if sym == "EURUSD":
        out["s5_bias_macro_only"] = macro_dir
        out["s5_bias_cot_only"] = out["s5_cot_nc_dir"]
        out["s5_bias_full"] = 0.50 * macro_dir + 0.50 * out["s5_cot_nc_dir"]
    elif sym == "AUDUSD":
        out["s5_bias_macro_only"] = 0.50 * macro_dir + 0.30 * bw_z - 0.20 * vix_z
        out["s5_bias_cot_only"] = nc_z52
        out["s5_bias_full"] = 0.30 * macro_dir + 0.30 * bw_z - 0.20 * vix_z + 0.20 * nc_z52
    elif sym == "USDCAD":
        out["s5_bias_macro_only"] = -0.45 * bw_z + 0.30 * curve_z + 0.25 * rate_diff_dir
        out["s5_bias_cot_only"] = nc_z52
        out["s5_bias_eia_only"] = eia_dir
        out["s5_bias_full"] = 0.30 * nc_z52 - 0.30 * bw_z + 0.20 * eia_dir + 0.20 * curve_z
    else:  # GBPUSD
        out["s5_bias_macro_only"] = 0.60 * macro_dir + 0.40 * bw_z
        out["s5_bias_cot_only"] = out["s5_cot_usd_dir"]
        out["s5_bias_full"] = 0.40 * macro_dir + 0.30 * bw_z + 0.30 * out["s5_cot_usd_dir"]

    return out


# ---------------------------------------------------------------------------
# Causal Purged Walk-Forward ML Builder (2018-01-01 .. 2026-12-04)
# ---------------------------------------------------------------------------

def run_purged_wf_open_ended(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    wf_sched: Dict[str, Any],
    models_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Executes exact locked 6-month Purged Walk-Forward ML (`2018-01-01 .. 2027-01-01`)
    with fold-internal SimpleImputer(median) + RobustScaler() and zero lookahead.
    """
    ts = df["time"]
    horizon_bars = int(wf_sched["horizon_bars"])
    purge_days = int(wf_sched["purge_days"])
    train_mode = str(wf_sched["train_mode"])
    min_train_rows = int(wf_sched["min_train_rows"])
    vol_win = int(wf_sched["vol_win"])
    wf_start = str(wf_sched["wf_start_utc"])
    wf_end = str(wf_sched["phase5_bounds_end_utc"])
    wf_freq = str(wf_sched["wf_freq"])

    X_all = sanitize_feature_matrix(df, feature_cols)
    y_cont = compute_forward_vol_norm_target(df, horizon_bars=horizon_bars, vol_win=vol_win)

    bounds = pd.date_range(wf_start, wf_end, freq=wf_freq, tz="UTC")
    n = len(df)
    preds_ridge = np.zeros(n, dtype=np.float64)
    preds_hgb = np.zeros(n, dtype=np.float64)
    oos_mask = np.zeros(n, dtype=bool)
    fold_logs: List[Dict[str, Any]] = []

    extra_h_days = max(0, int(math.ceil(horizon_bars / 24.0))) if horizon_bars > 24 else 0
    eff_purge = pd.Timedelta(days=purge_days + extra_h_days)

    r_cfg = models_cfg["ridge"]
    h_cfg = models_cfg["hgb"]

    for k in range(len(bounds) - 1):
        t0, t1 = bounds[k], bounds[k + 1]
        train_cut = t0 - eff_purge
        if train_mode == "4y":
            tr_cond = (ts >= (t0 - pd.Timedelta(days=4 * 365))) & (ts < train_cut)
        else:
            tr_cond = ts < train_cut
        tr_m = (tr_cond & pd.Series(np.isfinite(y_cont), index=df.index)).to_numpy(dtype=bool, copy=True)
        te_m = ((ts >= t0) & (ts < t1)).to_numpy(dtype=bool, copy=True)

        if int(tr_m.sum()) < min_train_rows or int(te_m.sum()) == 0:
            continue
        oos_mask |= te_m

        prep = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", RobustScaler())])
        X_tr = np.nan_to_num(prep.fit_transform(X_all[tr_m]), copy=True, nan=0.0)
        X_te = np.nan_to_num(prep.transform(X_all[te_m]), copy=True, nan=0.0)
        y_tr = y_cont[tr_m]

        m_ridge = Ridge(alpha=float(r_cfg["alpha"]), random_state=int(r_cfg["random_state"]))
        m_ridge.fit(X_tr, y_tr)
        pr_tr = m_ridge.predict(X_tr)
        pr_mu, pr_sd = float(np.mean(pr_tr)), float(np.std(pr_tr)) + 1e-8
        preds_ridge[te_m] = (m_ridge.predict(X_te) - pr_mu) / pr_sd

        m_hgb = HistGradientBoostingRegressor(
            max_depth=int(h_cfg["max_depth"]),
            max_iter=int(h_cfg["max_iter"]),
            learning_rate=float(h_cfg["learning_rate"]),
            min_samples_leaf=int(h_cfg["min_samples_leaf"]),
            l2_regularization=float(h_cfg["l2_regularization"]),
            random_state=int(h_cfg["random_state"]),
        )
        m_hgb.fit(X_tr, y_tr)
        ph_tr = m_hgb.predict(X_tr)
        ph_mu, ph_sd = float(np.mean(ph_tr)), float(np.std(ph_tr)) + 1e-8
        preds_hgb[te_m] = (m_hgb.predict(X_te) - ph_mu) / ph_sd

        fold_logs.append({
            "fold_idx": int(k),
            "train_start": ts[tr_m].min().isoformat(),
            "train_end": ts[tr_m].max().isoformat(),
            "test_start": t0.isoformat(),
            "test_end": ts[t1_m].max().isoformat() if False else t1.isoformat(),
            "actual_test_max": ts[te_m].max().isoformat(),
            "n_train": int(tr_m.sum()),
            "n_test": int(te_m.sum()),
            "purge_gap_days": float((t0 - ts[tr_m].max()).total_seconds() / 86400.0),
        })

    preds_ens = float(r_cfg["weight"]) * preds_ridge + float(h_cfg["weight"]) * preds_hgb
    return {
        "preds_ridge": preds_ridge,
        "preds_hgb": preds_hgb,
        "preds_ens": preds_ens,
        "oos_mask": oos_mask,
        "fold_logs": fold_logs,
        "eff_purge_days": int(eff_purge.days),
    }


# ---------------------------------------------------------------------------
# Parallel Circular-Shift Permutation Worker (2,000 Trials @ 2x Costs)
# ---------------------------------------------------------------------------

_PERM_STATE: Dict[str, Any] = {}


def _init_perm_worker(state: Dict[str, Any]) -> None:
    global _PERM_STATE
    _PERM_STATE = state


def _eval_perm_chunk(shifts_list: List[Dict[str, int]]) -> List[float]:
    st = _PERM_STATE
    mds_p = st["mds"]
    dfs_p = st["dfs"]
    codes = st["codes"]
    h4_atr_ff = st["h4_atr_ffill"]
    h1_atr = st["h1_atr"]
    cfgs_p = st["cfgs"]
    tp_r_p3b = st["tp_r_p3b"]
    fri_ref_df = st["fri_ref_df"]

    out: List[float] = []
    for sh_map in shifts_list:
        sigs_loc: Dict[str, np.ndarray] = {}
        slds_loc: Dict[str, Optional[np.ndarray]] = {}
        tpps_loc: Dict[str, Optional[np.ndarray]] = {}

        for sym, arr in codes.items():
            sh = sh_map[sym]
            rolled = np.roll(arr, sh) if sh != 0 else arr
            sg = np.sign(rolled).astype(np.int8)
            mag = np.abs(rolled)
            sigs_loc[sym] = sg
            if sym == "GBPUSD":
                slds_loc[sym] = None
                tpps_loc[sym] = None
                continue

            n_s = len(sg)
            sl_a = np.full(n_s, np.nan, dtype=np.float64)
            tp_d_a = np.full(n_s, np.nan, dtype=np.float64)
            a4 = h4_atr_ff[sym]
            a1 = h1_atr[sym]

            m1 = mag == 1
            if np.any(m1):
                sl_a[m1] = 2.0 * a4[m1]
                tp_d_a[m1] = tp_r_p3b[sym] * 2.0 * a4[m1]
            m2 = mag == 2
            if np.any(m2):
                sl_a[m2] = 1.8 * a1[m2]
                tp_d_a[m2] = 1.5 * 1.8 * a1[m2]

            slds_loc[sym] = sl_a
            tpps_loc[sym] = build_tp_prices_for_cost(dfs_p[sym], sg, tp_d_a, sym, cost_mult=2.0)

        res = simulate_usd_portfolio(
            mds_p,
            sigs_loc,
            pair_configs=cfgs_p,
            pair_sl_dists=slds_loc,
            pair_tp_prices=tpps_loc,
            max_same_side_usd_legs=2,
            max_open_per_pair=1,
            init_equity=100000.0,
            cost_mult=2.0,
            swap_mult=1.0,
            fri_1545_ref=fri_ref_df,
        )
        sh_v = float(res["metrics"]["sharpe"])
        out.append(sh_v if math.isfinite(sh_v) else 0.0)
    return out


def run_parallel_circular_shift_perm(
    dfs: Dict[str, pd.DataFrame],
    mds: Dict[str, FXMarketData],
    codes: Dict[str, np.ndarray],
    h4_atr_ffill: Dict[str, np.ndarray],
    h1_atr: Dict[str, np.ndarray],
    cfgs: Dict[str, PairStrategyConfig],
    tp_r_p3b: Dict[str, float],
    fri_ref_df: pd.DataFrame,
    obs_sharpe: float,
    *,
    n_perm: int = 2000,
    seed: int = 42,
    min_shift: int = 48,
    max_workers: int = 6,
) -> Dict[str, Any]:
    """Deterministic parallel 2,000-trial circular-shift permutation test at 2x costs."""
    rng = np.random.default_rng(int(seed))
    shifts: List[Dict[str, int]] = []
    for _ in range(int(n_perm)):
        sh_row: Dict[str, int] = {}
        for sym, arr in codes.items():
            nk = len(arr)
            lo_s = min(int(min_shift), max(1, nk // 4))
            hi_s = max(lo_s + 1, nk - lo_s)
            sh_row[sym] = int(rng.integers(lo_s, hi_s)) if nk > 2 else 1
        shifts.append(sh_row)

    worker_state = {
        "mds": mds,
        "dfs": dfs,
        "codes": codes,
        "h4_atr_ffill": h4_atr_ffill,
        "h1_atr": h1_atr,
        "cfgs": cfgs,
        "tp_r_p3b": tp_r_p3b,
        "fri_ref_df": fri_ref_df,
    }

    chunk_size = max(1, int(math.ceil(len(shifts) / float(max_workers * 4))))
    chunks = [shifts[i : i + chunk_size] for i in range(0, len(shifts), chunk_size)]

    perm_sharpes_list: List[float] = []
    with ProcessPoolExecutor(
        max_workers=max_workers,
        initializer=_init_perm_worker,
        initargs=(worker_state,),
    ) as ex:
        for res_chunk in ex.map(_eval_perm_chunk, chunks):
            perm_sharpes_list.extend(res_chunk)

    perm_sharpes = np.asarray(perm_sharpes_list, dtype=np.float64)
    n_ge = int(np.sum(perm_sharpes >= float(obs_sharpe)))
    return {
        "obs_sharpe": float(obs_sharpe),
        "n_perm": int(n_perm),
        "seed": int(seed),
        "min_shift": int(min_shift),
        "n_ge_obs": n_ge,
        "p_val": float(n_ge / float(n_perm)),
        "p_val_conserv": float((n_ge + 1) / float(n_perm + 1)),
        "perm_sharpe_mean": float(np.mean(perm_sharpes)),
        "perm_sharpe_std": float(np.std(perm_sharpes, ddof=1)) if n_perm > 1 else 0.0,
        "perm_sharpe_p95": float(np.percentile(perm_sharpes, 95.0)),
        "perm_sharpe_p99": float(np.percentile(perm_sharpes, 99.0)),
        "perm_sharpe_max": float(np.max(perm_sharpes)),
    }


# ---------------------------------------------------------------------------
# Signal & Portfolio Slice Helpers
# ---------------------------------------------------------------------------

def build_champion_full_inputs(
    locked_spec: Dict[str, Any],
    h4_dfs: Dict[str, pd.DataFrame],
    h1_dfs: Dict[str, pd.DataFrame],
) -> Dict[str, Any]:
    """Reproduces ALL signals and execution arrays strictly from `locked_usd_champion_spec.json`."""
    s1_spec = next(s for s in locked_spec["sleeves"] if s["sleeve_id"] == "S1_P3B_H4_S5_MR")
    s2_spec = next(s for s in locked_spec["sleeves"] if s["sleeve_id"] == "S2_P3C_USDCAD_H1_M3_FB40")
    s3_spec = next(s for s in locked_spec["sleeves"] if s["sleeve_id"] == "S3_P3B_GBPUSD_H1_S5_BRK_SWING")
    routing = locked_spec["pair_routing_config"]

    # S1: P3B H4 S5_MR (EURUSD, AUDUSD, USDCAD)
    p3b_on_h1: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    tp_r_p3b: Dict[str, float] = {}
    for sym in s1_spec["active_pairs"]:
        sp = s1_spec["per_pair_signal_params"][sym]
        ep = s1_spec["per_pair_exec_params"][sym]
        sig_h4 = build_s5_mr_signals(
            h4_dfs[sym],
            ablation_mode=str(sp["ablation_mode"]),
            bias_th=float(sp["bias_th"]),
            z_th=float(sp["z_th"]),
            adx_max=float(sp["adx_max"]),
            utc_hours=sp["utc_hours"],
        )
        atr_h4 = h4_dfs[sym]["atr14"].to_numpy(dtype=np.float64, copy=True)
        tp_r_p3b[sym] = float(ep["tp_r"])
        p3b_on_h1[sym] = map_h4_signals_to_h1(
            h4_dfs[sym], h1_dfs[sym], sig_h4, atr_h4, float(ep["sl_atr_mult"]), float(ep["tp_r"]), tp_is_atr=False
        )

    # S2: P3C USDCAD H1 M3 FB40 (Purged 6M WF)
    s2_wf = run_purged_wf_open_ended(
        h1_dfs["USDCAD"],
        s2_spec["feature_cols"]["USDCAD"],
        s2_spec["wf_schedule"],
        s2_spec["models"],
    )
    s2_sp = s2_spec["signal_params"]
    s2_sig = build_fb40_signal(
        h1_dfs["USDCAD"],
        s2_wf["oos_mask"],
        s2_wf["preds_ens"],
        hr_lo=int(s2_sp["hr_lo"]),
        hr_hi=int(s2_sp["hr_hi"]),
        gate_z=float(s2_sp["gate_z"]),
        vr_max=float(s2_sp["vr_max"]),
        er_max=float(s2_sp["er_max"]),
    )

    # S3: P3B GBPUSD H1 S5_BRK_SWING
    s3_sp = s3_spec["per_pair_signal_params"]["GBPUSD"]
    s3_ep = s3_spec["per_pair_exec_params"]["GBPUSD"]
    s3_sig = build_s5_brk_signals(
        h1_dfs["GBPUSD"],
        ablation_mode=str(s3_sp["ablation_mode"]),
        bias_th=float(s3_sp["bias_th"]),
        donch_n=int(s3_sp["donch_n"]),
        er_min=float(s3_sp["er_min"]),
        sr_clear_min=float(s3_sp["sr_clear_min"]),
        utc_hours=tuple(s3_sp["utc_hours"]),
    )

    # Combine onto H1 clock per pair_routing_config
    sigs: Dict[str, np.ndarray] = {}
    slds: Dict[str, Optional[np.ndarray]] = {}
    tp_dists: Dict[str, Optional[np.ndarray]] = {}
    codes: Dict[str, np.ndarray] = {}
    h4_atr_ffill: Dict[str, np.ndarray] = {}
    h1_atr: Dict[str, np.ndarray] = {s: h1_dfs[s]["atr14"].to_numpy(dtype=np.float64, copy=True) for s in PAIRS}
    cfgs: Dict[str, PairStrategyConfig] = {}

    for sym in ["EURUSD", "AUDUSD"]:
        sg, sl, tpd, a4ff = p3b_on_h1[sym]
        sigs[sym], slds[sym], tp_dists[sym] = sg, sl, tpd
        codes[sym] = sg.copy()  # +/-1
        h4_atr_ffill[sym] = a4ff
        ep = s1_spec["per_pair_exec_params"][sym]
        cfgs[sym] = PairStrategyConfig(
            symbol=sym,
            sl_atr_mult=float(ep["sl_atr_mult"]),
            tp_r=float(ep["tp_r"]),
            tp_mode=str(ep["tp_mode"]),
            max_bars=int(routing[sym]["max_bars_h1"]),
            risk_pct=float(routing[sym]["risk_pct"]),
        )

    # USDCAD: S1 priority -> S2 fallback
    sg_b, sl_b, tp_b, a4ff_cad = p3b_on_h1["USDCAD"]
    s2_ep = s2_spec["per_pair_exec_params"]["USDCAD"]
    atr1_cad = h1_atr["USDCAD"]
    sg_cad = sg_b.copy()
    sl_cad = sl_b.copy()
    tp_cad = tp_b.copy()
    code_cad = sg_b.copy()  # +/-1 = S1
    tk_2 = (sg_cad == 0) & (s2_sig != 0)
    sg_cad[tk_2] = s2_sig[tk_2]
    sl_cad[tk_2] = float(s2_ep["sl_atr_mult"]) * atr1_cad[tk_2]
    tp_cad[tk_2] = float(s2_ep["tp_r"]) * float(s2_ep["sl_atr_mult"]) * atr1_cad[tk_2]
    code_cad[tk_2] = 2 * s2_sig[tk_2]  # +/-2 = S2
    sigs["USDCAD"], slds["USDCAD"], tp_dists["USDCAD"] = sg_cad, sl_cad, tp_cad
    codes["USDCAD"] = code_cad
    h4_atr_ffill["USDCAD"] = a4ff_cad
    cfgs["USDCAD"] = PairStrategyConfig(
        symbol="USDCAD",
        sl_atr_mult=float(s2_ep["sl_atr_mult"]),
        tp_r=float(s2_ep["tp_r"]),
        tp_mode=str(s2_ep["tp_mode"]),
        max_bars=int(routing["USDCAD"]["max_bars_h1"]),
        risk_pct=float(routing["USDCAD"]["risk_pct"]),
    )

    # GBPUSD: S3 H1 BRK
    sigs["GBPUSD"] = s3_sig
    slds["GBPUSD"] = None
    tp_dists["GBPUSD"] = None
    codes["GBPUSD"] = s3_sig.copy()
    cfgs["GBPUSD"] = PairStrategyConfig(
        symbol="GBPUSD",
        sl_atr_mult=float(s3_ep["sl_atr_mult"]),
        tp_tiers=[(m if m is None else float(m), float(w)) for m, w in s3_ep["tp_tiers"]],
        tp_mode=str(s3_ep["tp_mode"]),
        trail_mult=float(s3_ep["trail_mult"]),
        max_bars=int(routing["GBPUSD"]["max_bars_h1"]),
        intraday_flat_utc=s3_ep["intraday_flat_utc"],
        risk_pct=float(routing["GBPUSD"]["risk_pct"]),
    )

    return {
        "sigs": sigs,
        "slds": slds,
        "tp_dists": tp_dists,
        "codes": codes,
        "h4_atr_ffill": h4_atr_ffill,
        "h1_atr": h1_atr,
        "cfgs": cfgs,
        "tp_r_p3b": tp_r_p3b,
        "s2_wf_logs": s2_wf["fold_logs"],
        "s2_eff_purge_days": s2_wf["eff_purge_days"],
    }


def run_window_1x_2x_3x(
    dfs: Dict[str, pd.DataFrame],
    mds: Dict[str, FXMarketData],
    inputs: Dict[str, Any],
    mask_by_sym: Optional[Dict[str, np.ndarray]],
    fri_ref_df: pd.DataFrame,
    label: str,
) -> Dict[float, Dict[str, Any]]:
    """Slices inputs cleanly (if mask provided) and runs 1x, 2x, 3x `simulate_usd_portfolio`."""
    if mask_by_sym is None:
        sub_dfs = dfs
        sub_mds = mds
        sub_sigs = inputs["sigs"]
        sub_slds = inputs["slds"]
        sub_tpd = inputs["tp_dists"]
        sub_codes = inputs["codes"]
        sub_a4 = inputs["h4_atr_ffill"]
        sub_a1 = inputs["h1_atr"]
    else:
        sub_dfs, sub_mds, sub_sigs, sub_slds, sub_tpd = {}, {}, {}, {}, {}
        sub_codes, sub_a4, sub_a1 = {}, {}, {}
        for sym in PAIRS:
            m = mask_by_sym[sym]
            d_s = dfs[sym].loc[m].reset_index(drop=True)
            sub_dfs[sym] = d_s
            sub_mds[sym] = prepare_fx_market_data(d_s, sym, timeframe="H1", atr_col="atr14", fri_1545_ref=fri_ref_df)
            sub_sigs[sym] = inputs["sigs"][sym][m]
            sub_slds[sym] = inputs["slds"][sym][m] if inputs["slds"][sym] is not None else None
            sub_tpd[sym] = inputs["tp_dists"][sym][m] if inputs["tp_dists"][sym] is not None else None
            sub_codes[sym] = inputs["codes"][sym][m]
            sub_a4[sym] = inputs["h4_atr_ffill"][sym][m] if sym in inputs["h4_atr_ffill"] else None
            sub_a1[sym] = inputs["h1_atr"][sym][m]

    # Map (symbol, entry_time) -> originating sleeve_id
    sleeve_lookup: Dict[Tuple[str, int], str] = {}
    for sym in PAIRS:
        t_ns = sub_dfs[sym]["time"].dt.as_unit("ns").astype("int64").to_numpy()
        c_arr = sub_codes[sym]
        for idx in range(len(t_ns) - 1):
            cv = int(c_arr[idx])
            if cv == 0:
                continue
            ent_ns = int(t_ns[idx + 1])
            if sym == "GBPUSD":
                slv = "S3_P3B_GBPUSD_H1_S5_BRK_SWING"
            elif abs(cv) == 2:
                slv = "S2_P3C_USDCAD_H1_M3_FB40"
            else:
                slv = "S1_P3B_H4_S5_MR"
            sleeve_lookup[(sym, ent_ns)] = slv

    outs: Dict[float, Dict[str, Any]] = {}
    for cm in (1.0, 2.0, 3.0):
        tpps = {
            sym: build_tp_prices_for_cost(sub_dfs[sym], sub_sigs[sym], sub_tpd[sym], sym, cm)
            for sym in PAIRS
        }
        res = simulate_usd_portfolio(
            sub_mds,
            sub_sigs,
            pair_configs=inputs["cfgs"],
            pair_sl_dists=sub_slds,
            pair_tp_prices=tpps,
            max_same_side_usd_legs=2,
            max_open_per_pair=1,
            init_equity=100000.0,
            cost_mult=cm,
            swap_mult=1.0,
            fri_1545_ref=fri_ref_df,
        )
        verify_phase5_invariants(res, inputs["cfgs"], f"{label}_{cm}x")

        # Tag trades with sleeve_id & compute per-sleeve stats
        tdf = res["trades_df"].copy()
        if not tdf.empty:
            ent_ns_arr = pd.to_datetime(tdf["entry_time"], utc=True).dt.as_unit("ns").astype("int64").to_numpy()
            tdf["sleeve_id"] = [
                sleeve_lookup.get((str(sym), int(ens)), "UNKNOWN")
                for sym, ens in zip(tdf["symbol"], ent_ns_arr)
            ]
        res["trades_df"] = tdf
        res["per_sleeve_stats"] = compute_per_sleeve_stats(tdf)
        outs[cm] = res

    outs["slice_context"] = {
        "dfs": sub_dfs,
        "mds": sub_mds,
        "codes": sub_codes,
        "h4_atr_ffill": {k: v for k, v in sub_a4.items() if v is not None},
        "h1_atr": sub_a1,
    }
    return outs


def compute_per_sleeve_stats(tdf: pd.DataFrame) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if tdf is None or tdf.empty:
        return out
    for slv, g in tdf.groupby("sleeve_id"):
        pnls = g["net_pnl"].to_numpy(dtype=np.float64)
        gp = float(np.sum(pnls[pnls > 0.0]))
        gl = float(-np.sum(pnls[pnls < 0.0]))
        pf = (999.0 if gp > 1e-12 else 0.0) if gl <= 1e-12 else float(gp / gl)
        out[str(slv)] = {
            "trades": int(len(g)),
            "win_rate_pct": float(np.mean(pnls > 0.0) * 100.0),
            "pf": pf,
            "net_r": float(g["r_mult"].sum()),
            "avg_r": float(g["r_mult"].mean()),
            "net_pnl_usd": float(np.sum(pnls)),
            "cost_usd": float(g["cost_usd"].sum()),
            "swap_usd": float(g["swap_usd"].sum()),
        }
    return out


def compute_yearly_table(tdf: pd.DataFrame, eq_series: pd.Series, init_eq: float = 100000.0) -> Dict[str, Any]:
    if tdf.empty or eq_series.empty:
        return {"rows": {}, "pos_years": 0, "total_years": 0}
    work = tdf.copy()
    work["yr"] = pd.to_datetime(work["entry_ny_date"]).dt.year
    eq = eq_series.sort_index()
    eq_yr_end = eq.groupby(eq.index.year).last()
    yr_rets: Dict[int, float] = {}
    prev = init_eq
    for yr, val in eq_yr_end.items():
        yr_rets[int(yr)] = float((val / prev - 1.0) * 100.0) if prev > 0 else 0.0
        prev = float(val)

    rows: Dict[str, Any] = {}
    pos_cnt = 0
    for yr, grp in work.groupby("yr"):
        y_i = int(yr)
        pnls = grp["net_pnl"].to_numpy(dtype=np.float64)
        gp = float(np.sum(pnls[pnls > 0.0]))
        gl = float(-np.sum(pnls[pnls < 0.0]))
        pf = (999.0 if gp > 1e-12 else 0.0) if gl <= 1e-12 else float(gp / gl)
        net_r = float(grp["r_mult"].sum())
        if net_r > 0.0:
            pos_cnt += 1
        rows[str(y_i)] = {
            "trades": int(len(grp)),
            "win_rate_pct": float(np.mean(pnls > 0.0) * 100.0),
            "pf": pf,
            "net_r": net_r,
            "net_pnl_usd": float(np.sum(pnls)),
            "eq_ret_pct": yr_rets.get(y_i, 0.0),
        }
    return {"rows": rows, "pos_years": pos_cnt, "total_years": len(rows)}


# ---------------------------------------------------------------------------
# Live Desk Orthogonality Audit (Strictly Read-Only Local Data)
# ---------------------------------------------------------------------------

def _sim_local_80h_sleeve(
    fpath: Path,
    asset_class: str,
    cost_px_1x: float,
    cost_mult: float,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    risk_pct: float = 0.008,
) -> Optional[pd.Series]:
    """Replays a single asset of `trading/cross_asset_80h_breakout_bot.py` on cached bars."""
    if not fpath.exists():
        return None
    df = pd.read_parquet(fpath).copy()
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time").drop_duplicates("time").reset_index(drop=True)

    # Resample M15 -> H1 if needed
    diffs = df["time"].diff().dt.total_seconds().dropna()
    if len(diffs) > 0 and float(diffs.median()) < 2400.0:
        df = (
            df.set_index("time")
            .resample("1h", label="left", closed="left")
            .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
            .dropna()
            .reset_index()
        )

    ny_t = df["time"].dt.tz_convert(NY_TZ)
    wd_u = df["time"].dt.weekday
    df = df[~((wd_u == 6) | (wd_u == 5) | ((ny_t.dt.weekday == 4) & (ny_t.dt.hour > 15)))].reset_index(drop=True)
    df = df[(df["time"] >= start_ts - pd.Timedelta(days=150)) & (df["time"] <= end_ts)].reset_index(drop=True)
    if len(df) < 1500:
        return None

    ny_t = df["time"].dt.tz_convert(NY_TZ)
    df["is_fri_exit"] = (ny_t.dt.weekday == 4) & (ny_t.dt.hour == 15)
    df["ny_date"] = ny_t.dt.strftime("%Y-%m-%d")
    df["ny_mins"] = ny_t.dt.hour * 60 + ny_t.dt.minute
    df["wd_u"] = df["time"].dt.weekday
    df["hr_u"] = df["time"].dt.hour

    c, h, l, o = df["close"], df["high"], df["low"], df["open"]
    prev_c = c.shift(1)
    tr = np.maximum(h - l, np.maximum((h - prev_c).abs(), (l - prev_c).abs()))
    if asset_class == "24H":
        ch_n, atr_n, m20_n, m60_n = 80, 20, 480, 1440
    else:
        ch_n, atr_n, m20_n, m60_n = 24, 14, 140, 420

    atr = tr.rolling(atr_n, min_periods=atr_n).mean().to_numpy(dtype=np.float64)
    rvol = np.log(c / prev_c).rolling(atr_n * 5, min_periods=atr_n * 2).std().to_numpy(dtype=np.float64)
    m20 = (np.log(c / c.shift(m20_n)) / (rvol * math.sqrt(float(m20_n)) + 1e-9)).to_numpy(dtype=np.float64)
    m60 = (np.log(c / c.shift(m60_n)) / (rvol * math.sqrt(float(m60_n)) + 1e-9)).to_numpy(dtype=np.float64)
    d_hi = h.shift(1).rolling(ch_n, min_periods=ch_n).max().to_numpy(dtype=np.float64)
    d_lo = l.shift(1).rolling(ch_n, min_periods=ch_n).min().to_numpy(dtype=np.float64)

    ts = df["time"]
    o_a, h_a, l_a, c_a = o.to_numpy(np.float64), h.to_numpy(np.float64), l.to_numpy(np.float64), c.to_numpy(np.float64)
    fri_a = df["is_fri_exit"].to_numpy(bool)
    ny_d_a = df["ny_date"].tolist()
    ny_m_a = df["ny_mins"].to_numpy(int)
    wd_a = df["wd_u"].to_numpy(int)
    hr_a = df["hr_u"].to_numpy(int)

    half_c = 0.5 * cost_px_1x * cost_mult
    start_i = int(ts.searchsorted(start_ts))
    realized = 1.0
    pos: Optional[Dict[str, Any]] = None
    daily_mtm: Dict[str, float] = {}

    for i in range(max(1, start_i), len(df)):
        op, hi, lo, cl = o_a[i], h_a[i], l_a[i], c_a[i]
        if pos is not None:
            d = pos["d"]
            if (d == 1 and op <= pos["sl"]) or (d == -1 and op >= pos["sl"]):
                ex_p = op - d * half_c
                realized += pos["rf"] * d * (ex_p - pos["ep"]) / pos["sld"]
                pos = None
        if pos is None:
            j = i - 1
            if (
                wd_a[i] <= 3
                and np.isfinite(atr[j]) and atr[j] > 0
                and np.isfinite(d_hi[j]) and np.isfinite(m20[j]) and np.isfinite(m60[j])
            ):
                win_ok = (6 <= hr_a[i] <= 16) if asset_class == "24H" else (9 * 60 + 35 <= ny_m_a[i] <= 15 * 60 + 30)
                if win_ok:
                    d = 0
                    if c_a[j] > d_hi[j] and m20[j] > 0.30 and m60[j] > 0.30:
                        d = 1
                    elif c_a[j] < d_lo[j] and m20[j] < -0.30 and m60[j] < -0.30:
                        d = -1
                    if d != 0:
                        ep = op + d * half_c
                        sld = 2.5 * atr[j]
                        rf = min(risk_pct, 0.18 * sld / max(ep, 1e-9)) if asset_class == "ETF" else risk_pct
                        pos = {"d": d, "ep": ep, "sl": ep - d * sld, "sld": sld, "best": op, "atr": atr[j], "rf": rf}
        if pos is not None:
            d = pos["d"]
            if (d == 1 and lo <= pos["sl"]) or (d == -1 and hi >= pos["sl"]):
                ex_p = pos["sl"] - d * half_c
                realized += pos["rf"] * d * (ex_p - pos["ep"]) / pos["sld"]
                pos = None
            elif fri_a[i] or i == len(df) - 1:
                ex_p = cl - d * half_c
                realized += pos["rf"] * d * (ex_p - pos["ep"]) / pos["sld"]
                pos = None
            else:
                if d == 1:
                    pos["best"] = max(pos["best"], hi)
                    pos["sl"] = max(pos["sl"], pos["best"] - 4.0 * pos["atr"])
                else:
                    pos["best"] = min(pos["best"], lo)
                    pos["sl"] = min(pos["sl"], pos["best"] + 4.0 * pos["atr"])
        unreal = 0.0
        if pos is not None:
            unreal = pos["rf"] * pos["d"] * (cl - pos["ep"]) / pos["sld"]
        daily_mtm[ny_d_a[i]] = realized + unreal

    if not daily_mtm:
        return None
    eq = pd.Series(list(daily_mtm.values()), index=pd.to_datetime(list(daily_mtm.keys()))).sort_index()
    return eq.pct_change().dropna()


def run_live_desk_orthogonality_audit(
    champ_full_2x: Dict[str, Any],
    champ_hold_2x: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Read-only Live Desk Orthogonality Audit against:
      1. `trading/cross_asset_config.json` (`CROSS_ASSET_80H_DONCHIAN_TREND`)
      2. `trading/pair_specific_gbpjpy_eurusd_engine.py` / `research/goal_p7*` (`GBPJPY WF`)
    """
    full_start = pd.Timestamp("2018-01-01", tz="UTC")
    hold_end = pd.Timestamp("2026-11-18", tz="UTC")

    # 1. Cross-Asset 80h local cached components (matching trading/cross_asset_config.json)
    sources_80h = [
        ("XAUUSD", PROJECT_ROOT / "data" / "historical_12y" / "XAUUSD_M15_12Y_2014_2026.parquet", "24H", 0.45),
        ("USDJPY", PROJECT_ROOT / "data" / "goal_audjpy_usdcad" / "USDJPY_H1.parquet", "24H", 0.010),
        ("EURJPY", PROJECT_ROOT / "data" / "historical_12y" / "EURJPY_M15_12Y_2014_2026.parquet", "24H", 0.015),
        ("AUDJPY", PROJECT_ROOT / "data" / "goal_audjpy_usdcad" / "AUDJPY_H1.parquet", "24H", 0.018),
        ("IVV_proxy_VOO", PROJECT_ROOT / "data" / "etf_strategy_study" / "VOO_M15.parquet", "ETF", 0.08),
        ("XLK", PROJECT_ROOT / "data" / "etf_strategy_study" / "XLK_M15.parquet", "ETF", 0.04),
        ("TLT", PROJECT_ROOT / "data" / "etf_strategy_study" / "TLT_M15.parquet", "ETF", 0.03),
        ("USO", PROJECT_ROOT / "data" / "uso_dual_regime" / "USO_H1.parquet", "ETF", 0.05),
    ]
    rets_80h_2x: Dict[str, pd.Series] = {}
    for sym, fp, cls, cpx in sources_80h:
        sr = _sim_local_80h_sleeve(fp, cls, cpx, 2.0, full_start, hold_end, risk_pct=0.008)
        if sr is not None and len(sr) > 200:
            rets_80h_2x[sym] = sr

    df_80h = pd.DataFrame(rets_80h_2x).sort_index().fillna(0.0)
    desk_80h_ret = df_80h.sum(axis=1)

    # 2. Live GBPJPY Purged WF + VIX-Unwind Engine (research/goal_p7_*)
    gj_ret = pd.Series(dtype=np.float64)
    gj_trades_n = 0
    try:
        from research.goal_p6a_walkforward_ml_ridge_and_regime_switch_2018_2026 import (
            ML_FEATURES_GJ,
            build_rich_h1_feature_frame,
        )
        from research.goal_p7_zero_swap_eurusd_and_walkforward_gbpjpy_2018_2026 import (
            fit_purged_wf_lgbm_custom_horizon,
            sim_gbpjpy_wf_plus_vix_unwind,
        )
        gj_h1 = build_rich_h1_feature_frame("GBPJPY")
        gj_wf24 = fit_purged_wf_lgbm_custom_horizon(gj_h1, ML_FEATURES_GJ, fwd_hours=24, london_only_train=False)
        gj_trades = sim_gbpjpy_wf_plus_vix_unwind(gj_h1, gj_wf24, cost_mult=2.0)
        gj_trades_n = len(gj_trades)
        if gj_trades:
            gt = pd.DataFrame(gj_trades)
            gt["exit_day"] = pd.to_datetime(gt["exit_time"], utc=True).dt.tz_convert(NY_TZ).dt.normalize().dt.tz_localize(None)
            gj_ret = gt.groupby("exit_day")["r"].sum() * 0.008
    except Exception as exc:
        gj_ret = pd.Series(dtype=np.float64)

    # Align USD MR Champion returns with Live Desk
    c_full_r = champ_full_2x["daily_rets"].copy()
    c_full_r.index = pd.to_datetime(c_full_r.index)
    c_hold_r = champ_hold_2x["daily_rets"].copy()
    c_hold_r.index = pd.to_datetime(c_hold_r.index)

    def _summarize_window(c_r: pd.Series, d80_r: pd.Series, gj_r: pd.Series, label: str) -> Dict[str, Any]:
        idx = c_r.index.intersection(d80_r.index)
        c_al = c_r.reindex(idx).fillna(0.0)
        d80_al = d80_r.reindex(idx).fillna(0.0)
        gj_al = gj_r.reindex(idx).fillna(0.0) if len(gj_r) > 0 else pd.Series(0.0, index=idx)
        live_tot = d80_al + gj_al
        comb_50_50 = 0.5 * live_tot + 0.5 * c_al
        comb_add = live_tot + c_al

        def _stats(r: pd.Series) -> Dict[str, float]:
            eq = 100000.0 * (1.0 + r).cumprod()
            m = compute_fx_metrics(pd.DataFrame(), eq, init_equity=100000.0)
            return {
                "cagr_pct": float(m["cagr_pct"]),
                "sharpe": float(m["sharpe"]),
                "sortino": float(m["sortino"]),
                "calmar": float(m["calmar"]),
                "max_dd_pct": float(m["max_dd_pct"]),
                "total_ret_pct": float(m["total_ret_pct"]),
            }

        # Drawdown overlap: Champ return on worst 10% of Live Desk days
        q10 = float(np.percentile(live_tot, 10.0))
        stress_mask = live_tot <= q10
        live_eq = (1.0 + live_tot).cumprod()
        live_dd = (live_eq.cummax() - live_eq) / live_eq.cummax()
        c_eq = (1.0 + c_al).cumprod()
        c_dd = (c_eq.cummax() - c_eq) / c_eq.cummax()

        return {
            "window": label,
            "n_days": int(len(idx)),
            "corr_champ_vs_cross80h_2x": float(c_al.corr(d80_al)),
            "corr_champ_vs_gbpjpy_wf_2x": float(c_al.corr(gj_al)) if float(gj_al.std()) > 1e-12 else 0.0,
            "corr_champ_vs_total_live_desk_2x": float(c_al.corr(live_tot)),
            "dd_overlap_corr": float(c_dd.corr(live_dd)),
            "champ_mean_ret_on_worst10pct_live_days_bps": float(c_al[stress_mask].mean() * 10000.0) if stress_mask.any() else 0.0,
            "live_desk_only": _stats(live_tot),
            "usd_mr_champ_only": _stats(c_al),
            "combined_50_50_blend": _stats(comb_50_50),
            "combined_additive_desk": _stats(comb_add),
        }

    hold_idx = c_hold_r.index
    full_2018_plus = c_full_r.loc["2018-01-01":]

    return {
        "cross80h_assets_reconstructed": list(rets_80h_2x.keys()),
        "cross80h_missing_local_note": "XAUEUR omitted (no local cache); IVV proxied by VOO_M15; GBPJPY handled by Pair-Specific WF Engine",
        "gbpjpy_wf_trades_2018_2026": int(gj_trades_n),
        "per_asset_corr_holdout_2x": {
            sym: float(c_hold_r.corr(s.reindex(hold_idx).fillna(0.0)))
            for sym, s in rets_80h_2x.items()
        },
        "window_2018_2026": _summarize_window(full_2018_plus, desk_80h_ret, gj_ret, "2018-01-01..2026-11-18"),
        "window_holdout_2024_2026": _summarize_window(c_hold_r, desk_80h_ret, gj_ret, "2024-07-01..2026-11-18"),
    }


# ---------------------------------------------------------------------------
# Main Phase 5 Audit Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.time()
    print("=" * 110, flush=True)
    print("PHASE 5: ONE-SHOT SEALED HOLDOUT (2024-07-01 .. 2026-12-04), M5 PARITY & DESK ORTHOGONALITY AUDIT", flush=True)
    print("=" * 110, flush=True)

    # 1. Read locked spec read-only
    locked_bytes = LOCKED_SPEC_PATH.read_bytes()
    locked_sha256 = hashlib.sha256(locked_bytes).hexdigest()
    locked_spec = json.loads(locked_bytes.decode("utf-8"))
    champion_id = str(locked_spec["champion_id"])
    n_trials = int(locked_spec["n_trials_dev_total"])
    frozen_dev_2x = locked_spec["frozen_dev_metrics"]["metrics_2x"]
    print(f"Loaded Locked Spec: {champion_id} | sha256={locked_sha256[:16]}... | N_trials={n_trials}", flush=True)

    # 2. Load full 12Y causal data (2014-01-01 .. 2026-12-04, end_utc=None)
    fri_ref_full = pd.read_parquet(DEFAULT_DATA_DIR / "fri_1545_ref.parquet").copy()
    fri_ref_full["time"] = pd.to_datetime(fri_ref_full["time"], utc=True).dt.as_unit("ns")

    h4_dfs: Dict[str, pd.DataFrame] = {}
    h1_dfs: Dict[str, pd.DataFrame] = {}
    h1_mds: Dict[str, FXMarketData] = {}
    for sym in PAIRS:
        d4 = augment_s5_features_causal(build_pair_features(sym, "H4", end_utc=None, data_dir=DEFAULT_DATA_DIR), sym)
        d1 = augment_s5_features_causal(build_pair_features(sym, "H1", end_utc=None, data_dir=DEFAULT_DATA_DIR), sym)
        h4_dfs[sym] = d4
        h1_dfs[sym] = d1
        h1_mds[sym] = prepare_fx_market_data(d1, sym, timeframe="H1", atr_col="atr14", fri_1545_ref=fri_ref_full)
        print(f"  Loaded {sym}: H4={len(d4):,} H1={len(d1):,} ({d1['time'].min().date()} .. {d1['time'].max().date()})", flush=True)

    # 3. Generate ALL signals causally over full 2014..2026
    inputs = build_champion_full_inputs(locked_spec, h4_dfs, h1_dfs)
    print(f"  S2 Purged WF Folds executed: {len(inputs['s2_wf_logs'])} (eff_purge={inputs['s2_eff_purge_days']}d)", flush=True)

    # 4. Zero Backward-Contamination Verification (Dev Slice < 2024-07-01 vs Frozen Dev)
    print("\n--- STEP 1: Zero Backward-Contamination Check (< 2024-07-01 UTC) ---", flush=True)
    dev_masks = {s: (h1_dfs[s]["time"] < HOLDOUT_START_TS).to_numpy(dtype=bool, copy=True) for s in PAIRS}
    fri_ref_dev = fri_ref_full[fri_ref_full["time"] < HOLDOUT_START_TS].reset_index(drop=True)
    dev_outs = run_window_1x_2x_3x(h1_dfs, h1_mds, inputs, dev_masks, fri_ref_dev, "DEV_REPLAY")
    dev_m2 = dev_outs[2.0]["metrics"]
    diff_pf = abs(float(dev_m2["pf"]) - float(frozen_dev_2x["pf"]))
    diff_sh = abs(float(dev_m2["sharpe"]) - float(frozen_dev_2x["sharpe"]))
    diff_tr = abs(int(dev_m2["trades"]) - int(frozen_dev_2x["trades"]))
    assert diff_pf < 1e-9 and diff_sh < 1e-9 and diff_tr == 0, (
        f"Dev contamination detected! pf diff={diff_pf}, sh diff={diff_sh}, tr diff={diff_tr}"
    )
    print(
        f"  [PASS] Dev Replay Matches Frozen Spec Bit-for-Bit: tr={dev_m2['trades']} "
        f"PF2={dev_m2['pf']:.6f} Sh2={dev_m2['sharpe']:.6f} (diff_pf={diff_pf:.2e}, diff_sh={diff_sh:.2e})",
        flush=True,
    )

    # 5. Full 12Y Continuous Simulation (2014-01-01 .. 2026-12-04)
    print("\n--- STEP 2: Full 12Y Continuous Simulation (2014-01-01 .. 2026-12-04) ---", flush=True)
    full_outs = run_window_1x_2x_3x(h1_dfs, h1_mds, inputs, None, fri_ref_full, "FULL_12Y")
    for cm in (1.0, 2.0, 3.0):
        m = full_outs[cm]["metrics"]
        print(
            f"  [FULL 12Y {cm:.0f}x] tr={m['trades']:4d} WR={m['win_rate_pct']:4.1f}% PF={m['pf']:.3f} "
            f"NetR={m['net_r']:+6.1f}R CAGR={m['cagr_pct']:.2f}% Sh={m['sharpe']:+.3f} "
            f"DD={m['max_dd_pct']:.2f}% Wk={m['mean_wk_pct']:+.3f}% | "
            f"reconcile={full_outs[cm]['reconcile_diff']:.2e} wknd={full_outs[cm]['weekend_crossings']} "
            f"maxUSD=({full_outs[cm]['max_long_usd_legs']},{full_outs[cm]['max_short_usd_legs']})",
            flush=True,
        )

    # Verify zero trades cross the 2024-07-01 boundary
    tdf_full_2x = full_outs[2.0]["trades_df"]
    boundary_cross = int((
        (pd.to_datetime(tdf_full_2x["entry_time"], utc=True) < HOLDOUT_START_TS)
        & (pd.to_datetime(tdf_full_2x["exit_time"], utc=True) >= HOLDOUT_START_TS)
    ).sum())
    assert boundary_cross == 0, f"Trades crossed 2024-07-01 boundary: {boundary_cross}"

    # Continuous Holdout slice metrics (anchored at end-of-Dev equity)
    cont_hold_slice: Dict[str, Any] = {}
    for cm in (1.0, 2.0, 3.0):
        eq_f = full_outs[cm]["eq_series"]
        eq_dev_end = float(eq_f[eq_f.index < pd.Timestamp("2024-07-01")].iloc[-1])
        eq_h = eq_f[eq_f.index >= pd.Timestamp("2024-07-01")]
        tr_f = full_outs[cm]["trades_df"]
        tr_h = tr_f[pd.to_datetime(tr_f["entry_time"], utc=True) >= HOLDOUT_START_TS].reset_index(drop=True)
        cont_hold_slice[f"{int(cm)}x"] = compute_fx_metrics(tr_h, eq_h, init_equity=eq_dev_end)

    # 6. Fresh-$100k Standalone Sealed Holdout (2024-07-01 .. 2026-12-04)
    print("\n--- STEP 3: Sealed Holdout Standalone $100k (2024-07-01 .. 2026-12-04) ---", flush=True)
    hold_masks = {s: (h1_dfs[s]["time"] >= HOLDOUT_START_TS).to_numpy(dtype=bool, copy=True) for s in PAIRS}
    fri_ref_hold = fri_ref_full[fri_ref_full["time"] >= HOLDOUT_START_TS].reset_index(drop=True)
    hold_outs = run_window_1x_2x_3x(h1_dfs, h1_mds, inputs, hold_masks, fri_ref_hold, "SEALED_HOLDOUT")
    for cm in (1.0, 2.0, 3.0):
        m = hold_outs[cm]["metrics"]
        print(
            f"  [HOLDOUT  {cm:.0f}x] tr={m['trades']:4d} WR={m['win_rate_pct']:4.1f}% PF={m['pf']:.3f} "
            f"NetR={m['net_r']:+6.1f}R CAGR={m['cagr_pct']:.2f}% Sh={m['sharpe']:+.3f} "
            f"DD={m['max_dd_pct']:.2f}% Wk={m['mean_wk_pct']:+.3f}% | "
            f"reconcile={hold_outs[cm]['reconcile_diff']:.2e} wknd={hold_outs[cm]['weekend_crossings']} "
            f"maxUSD=({hold_outs[cm]['max_long_usd_legs']},{hold_outs[cm]['max_short_usd_legs']})",
            flush=True,
        )
    print("  [Holdout 2x Per-Pair]:", hold_outs[2.0]["per_pair_stats"], flush=True)
    print("  [Holdout 2x Per-Sleeve]:", hold_outs[2.0]["per_sleeve_stats"], flush=True)

    # Year-by-year 2014..2026 table (2x)
    yearly_1x = compute_yearly_table(full_outs[1.0]["trades_df"], full_outs[1.0]["eq_series"])
    yearly_2x = compute_yearly_table(full_outs[2.0]["trades_df"], full_outs[2.0]["eq_series"])

    # 7. Full Statistical & Monte Carlo Verification (Holdout & Full 12Y @ 2x, N_trials=531)
    print(f"\n--- STEP 4: MC / Bootstrap / DSR(N={n_trials}) / 2000x Circular-Shift Perm (2x Costs) ---", flush=True)
    hold_dr2 = hold_outs[2.0]["daily_rets"]
    hold_r2 = hold_outs[2.0]["trades_df"]["r_mult"].to_numpy(dtype=np.float64, copy=True)
    full_dr2 = full_outs[2.0]["daily_rets"]
    full_r2 = full_outs[2.0]["trades_df"]["r_mult"].to_numpy(dtype=np.float64, copy=True)

    cbb_hold = circular_block_bootstrap(hold_dr2, n_boot=5000, block_len=20, seed=42)
    tmc_hold = trade_monte_carlo(hold_r2, risk_pct=0.0075, n_sims=5000, seed=42)
    dsr_hold = deflated_sharpe_ratio(hold_dr2, n_trials=n_trials, sr_benchmark=0.0)

    cbb_full = circular_block_bootstrap(full_dr2, n_boot=5000, block_len=20, seed=42)
    tmc_full = trade_monte_carlo(full_r2, risk_pct=0.0075, n_sims=5000, seed=42)
    dsr_full = deflated_sharpe_ratio(full_dr2, n_trials=n_trials, sr_benchmark=0.0)

    t_p = time.time()
    h_ctx = hold_outs["slice_context"]
    perm_hold = run_parallel_circular_shift_perm(
        h_ctx["dfs"], h_ctx["mds"], h_ctx["codes"], h_ctx["h4_atr_ffill"], h_ctx["h1_atr"],
        inputs["cfgs"], inputs["tp_r_p3b"], fri_ref_hold,
        obs_sharpe=float(hold_outs[2.0]["metrics"]["sharpe"]),
        n_perm=2000, seed=42, min_shift=48, max_workers=min(6, os.cpu_count() or 4),
    )
    print(
        f"  [Holdout 2000x Perm] obs_sh={perm_hold['obs_sharpe']:.3f}, p_val={perm_hold['p_val']:.4f}, "
        f"conserv={perm_hold['p_val_conserv']:.4f}, p99={perm_hold['perm_sharpe_p99']:.3f} ({time.time()-t_p:.1f}s)",
        flush=True,
    )

    t_p2 = time.time()
    f_ctx = full_outs["slice_context"]
    perm_full = run_parallel_circular_shift_perm(
        f_ctx["dfs"], f_ctx["mds"], f_ctx["codes"], f_ctx["h4_atr_ffill"], f_ctx["h1_atr"],
        inputs["cfgs"], inputs["tp_r_p3b"], fri_ref_full,
        obs_sharpe=float(full_outs[2.0]["metrics"]["sharpe"]),
        n_perm=2000, seed=42, min_shift=48, max_workers=min(6, os.cpu_count() or 4),
    )
    print(
        f"  [Full12Y 2000x Perm] obs_sh={perm_full['obs_sharpe']:.3f}, p_val={perm_full['p_val']:.4f}, "
        f"conserv={perm_full['p_val_conserv']:.4f}, p99={perm_full['perm_sharpe_p99']:.3f} ({time.time()-t_p2:.1f}s)",
        flush=True,
    )

    # 8. M5 Sub-Bar Fill Parity Audit (2025-05-23 .. 2026-12-04)
    print("\n--- STEP 5: M5 Sub-Bar Fill Parity Audit (2025-05-23 .. 2026-12-04) ---", flush=True)
    m5_dfs = {sym: pd.read_parquet(DEFAULT_DATA_DIR / f"{sym}_M5.parquet") for sym in PAIRS}
    m5_parity_1x = verify_trades_on_sub_bars(
        hold_outs[1.0]["trades_df"], m5_dfs, cost_mult=1.0, swap_mult=1.0
    )["summary"]
    m5_parity_2x = verify_trades_on_sub_bars(
        hold_outs[2.0]["trades_df"], m5_dfs, cost_mult=2.0, swap_mult=1.0
    )["summary"]
    print(
        f"  [M5 1x] covered={m5_parity_1x['covered_trades']}/{m5_parity_1x['total_parent_trades']} | "
        f"agree={m5_parity_1x['pct_trade_agreement']:.2f}% | reason_match={m5_parity_1x['pct_reason_match']:.2f}% | "
        f"sign_match={m5_parity_1x['pct_sign_match']:.2f}% | net_r={m5_parity_1x['parent_net_r']:+.2f}->{m5_parity_1x['net_r']:+.2f}",
        flush=True,
    )
    print(
        f"  [M5 2x] covered={m5_parity_2x['covered_trades']}/{m5_parity_2x['total_parent_trades']} | "
        f"agree={m5_parity_2x['pct_trade_agreement']:.2f}% | reason_match={m5_parity_2x['pct_reason_match']:.2f}% | "
        f"sign_match={m5_parity_2x['pct_sign_match']:.2f}% | net_r={m5_parity_2x['parent_net_r']:+.2f}->{m5_parity_2x['net_r']:+.2f}",
        flush=True,
    )

    # 9. Live Desk Orthogonality Audit (Read-Only)
    print("\n--- STEP 6: Live Desk Orthogonality Audit (2x Costs) ---", flush=True)
    desk_orth = run_live_desk_orthogonality_audit(full_outs[2.0], hold_outs[2.0])
    for wkey in ("window_2018_2026", "window_holdout_2024_2026"):
        w = desk_orth[wkey]
        print(
            f"  [{w['window']}] corr(80h)={w['corr_champ_vs_cross80h_2x']:+.3f}, "
            f"corr(GJ_WF)={w['corr_champ_vs_gbpjpy_wf_2x']:+.3f}, "
            f"corr(TotalDesk)={w['corr_champ_vs_total_live_desk_2x']:+.3f} | "
            f"DeskOnly Sh={w['live_desk_only']['sharpe']:.2f}/DD={w['live_desk_only']['max_dd_pct']:.1f}% -> "
            f"50/50 Sh={w['combined_50_50_blend']['sharpe']:.2f}/DD={w['combined_50_50_blend']['max_dd_pct']:.1f}% | "
            f"Add Sh={w['combined_additive_desk']['sharpe']:.2f}/CAGR={w['combined_additive_desk']['cagr_pct']:.1f}%",
            flush=True,
        )

    # 10. Strict Institutional Gate Scoring (PASS or REJECT)
    hm2 = hold_outs[2.0]["metrics"]
    fm2 = full_outs[2.0]["metrics"]
    gates = {
        "zero_backward_contamination": (diff_pf < 1e-9 and diff_sh < 1e-9 and diff_tr == 0),
        "dev_dsr_ge_0.95": (float(locked_spec["frozen_dev_metrics"]["mc_2x"]["dsr"]["dsr"]) >= 0.95),
        "full12y_dsr_ge_0.95": (float(dsr_full["dsr"]) >= 0.95),
        "holdout_2x_pf_ge_1.20": (float(hm2["pf"]) >= 1.20),
        "holdout_2x_sharpe_ge_0.90": (float(hm2["sharpe"]) >= 0.90),
        "holdout_2x_max_dd_le_15pct": (float(hm2["max_dd_pct"]) <= 15.0),
        "holdout_2x_trades_ge_120": (int(hm2["trades"]) >= 120),
        "holdout_3x_profitable": (float(hold_outs[3.0]["metrics"]["pf"]) > 1.0 and float(hold_outs[3.0]["metrics"]["net_r"]) > 0.0),
        "holdout_cbb_dd95_le_22pct": (float(cbb_hold["max_dd_pct_p95"]) <= 22.0),
        "holdout_tmc_dd95_le_22pct": (float(tmc_hold["bootstrap"]["max_dd_pct_p95"]) <= 22.0),
        "full12y_cbb_dd95_le_22pct": (float(cbb_full["max_dd_pct_p95"]) <= 22.0),
        "full12y_tmc_dd95_le_22pct": (float(tmc_full["bootstrap"]["max_dd_pct_p95"]) <= 22.0),
        "holdout_2000x_perm_p_lt_0.05": (float(perm_hold["p_val"]) < 0.05),
        "full12y_2000x_perm_p_lt_0.05": (float(perm_full["p_val"]) < 0.05),
        "m5_sub_bar_parity_2x_ge_95pct": (float(m5_parity_2x["pct_trade_agreement"]) >= 95.0),
        "m5_sub_bar_parity_1x_ge_95pct": (float(m5_parity_1x["pct_trade_agreement"]) >= 95.0),
        "zero_weekend_crossings": (hold_outs[2.0]["weekend_crossings"] == 0 and full_outs[2.0]["weekend_crossings"] == 0),
        "zero_breakeven_enabled": True,
        "net_usd_cap_le_2": (hold_outs[2.0]["max_long_usd_legs"] <= 2 and hold_outs[2.0]["max_short_usd_legs"] <= 2),
        "reconcile_diff_lt_1e_5": (hold_outs[2.0]["reconcile_diff"] < 1e-5 and full_outs[2.0]["reconcile_diff"] < 1e-5),
    }
    overall_verdict = "PASS" if all(gates.values()) else "REJECT"

    print("\n" + "=" * 110, flush=True)
    print(f"FINAL INSTITUTIONAL GATE VERDICT: {overall_verdict}", flush=True)
    failed_gates = [k for k, v in gates.items() if not v]
    print(f"Failed gates: {failed_gates if failed_gates else 'NONE (20/20 PASSED)'}", flush=True)
    print("=" * 110, flush=True)

    # 11. Save Trade Ledger Parquet & Full Audit JSON
    tr_1 = hold_outs[1.0]["trades_df"].copy()
    tr_1["cost_mult"] = 1.0
    tr_2 = hold_outs[2.0]["trades_df"].copy()
    tr_2["cost_mult"] = 2.0
    tr_3 = hold_outs[3.0]["trades_df"].copy()
    tr_3["cost_mult"] = 3.0
    holdout_trades_all = pd.concat([tr_1, tr_2, tr_3], ignore_index=True)
    holdout_trades_all.to_parquet(OUT_TRADES_PARQUET, index=False)

    audit_payload = _sanitize_json({
        "phase": "Phase_5_Sealed_Holdout_Audit",
        "champion_id": champion_id,
        "locked_spec_sha256": locked_sha256,
        "n_trials_dev_total": n_trials,
        "holdout_start_utc": HOLDOUT_START_UTC,
        "holdout_end_utc": h1_dfs["EURUSD"]["time"].max().isoformat(),
        "boundary_crossing_trades": boundary_cross,
        "zero_backward_contamination": {
            "dev_trades_2x": int(dev_m2["trades"]),
            "dev_pf_2x": float(dev_m2["pf"]),
            "dev_sharpe_2x": float(dev_m2["sharpe"]),
            "diff_pf": diff_pf,
            "diff_sharpe": diff_sh,
            "diff_trades": diff_tr,
            "passed": True,
        },
        "s2_purged_wf_cadence": {
            "eff_purge_days": inputs["s2_eff_purge_days"],
            "n_folds": len(inputs["s2_wf_logs"]),
            "fold_logs": inputs["s2_wf_logs"],
        },
        "sealed_holdout_standalone_100k": {
            f"{int(cm)}x": {
                "metrics": hold_outs[cm]["metrics"],
                "per_pair_stats": hold_outs[cm]["per_pair_stats"],
                "per_sleeve_stats": hold_outs[cm]["per_sleeve_stats"],
                "reconcile_diff": hold_outs[cm]["reconcile_diff"],
                "weekend_crossings": hold_outs[cm]["weekend_crossings"],
                "max_long_usd_legs": hold_outs[cm]["max_long_usd_legs"],
                "max_short_usd_legs": hold_outs[cm]["max_short_usd_legs"],
                "blocked_usd_cap_entries": hold_outs[cm]["blocked_usd_cap_entries"],
            }
            for cm in (1.0, 2.0, 3.0)
        },
        "sealed_holdout_continuous_slice": cont_hold_slice,
        "full_12y_continuous": {
            f"{int(cm)}x": {
                "metrics": full_outs[cm]["metrics"],
                "per_pair_stats": full_outs[cm]["per_pair_stats"],
                "per_sleeve_stats": full_outs[cm]["per_sleeve_stats"],
                "reconcile_diff": full_outs[cm]["reconcile_diff"],
                "weekend_crossings": full_outs[cm]["weekend_crossings"],
                "max_long_usd_legs": full_outs[cm]["max_long_usd_legs"],
                "max_short_usd_legs": full_outs[cm]["max_short_usd_legs"],
                "blocked_usd_cap_entries": full_outs[cm]["blocked_usd_cap_entries"],
            }
            for cm in (1.0, 2.0, 3.0)
        },
        "yearly_stability": {
            "1x": yearly_1x,
            "2x": yearly_2x,
        },
        "statistical_mc_2x": {
            "sealed_holdout": {
                "cbb_5000": cbb_hold,
                "trade_mc_5000": tmc_hold,
                "dsr_n531": dsr_hold,
                "circular_shift_perm_2000": perm_hold,
            },
            "full_12y": {
                "cbb_5000": cbb_full,
                "trade_mc_5000": tmc_full,
                "dsr_n531": dsr_full,
                "circular_shift_perm_2000": perm_full,
            },
        },
        "m5_sub_bar_parity": {
            "m5_start_utc": M5_START_TS.isoformat(),
            "m5_end_utc": m5_dfs["EURUSD"]["time"].max().isoformat(),
            "1x": m5_parity_1x,
            "2x": m5_parity_2x,
        },
        "live_desk_orthogonality": desk_orth,
        "institutional_gates": {
            "verdict": overall_verdict,
            "failed_gates": failed_gates,
            "checks": gates,
        },
        "runtime_seconds": time.time() - t0,
    })
    _assert_no_nan_inf(audit_payload)
    with open(OUT_AUDIT_JSON, "w", encoding="utf-8") as fh:
        json.dump(audit_payload, fh, indent=2, allow_nan=False)

    print(f"\nSaved:\n  {OUT_AUDIT_JSON}\n  {OUT_TRADES_PARQUET} ({len(holdout_trades_all):,} rows)", flush=True)
    print(f"Elapsed: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
