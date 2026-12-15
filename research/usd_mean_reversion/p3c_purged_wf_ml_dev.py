r"""
Phase 3C: Purged 6-Month Walk-Forward ML + Regime-Gated Execution (Dev < 2024-07-01 UTC)
========================================================================================
Implements and rigorously audits Strategy Family S6 across {EURUSD, GBPUSD, AUDUSD, USDCAD}
strictly inside the Dev sample (`time < 2024-07-01T00:00:00+00:00`).

Strict Holdout Firewall:
  - Every `build_pair_features(...)` call enforces `end_utc = "2024-07-01T00:00:00+00:00"`.
  - Asserts `max(time) < 2024-07-01 UTC` on every loaded DataFrame and every exported trade.
  - Zero Holdout inspection, tuning, scaling, or thresholding.

Model Families Evaluated (6M Purged Walk-Forward `2018-01-01 .. 2024-07-01`, 5-day purge gap,
strictly fold-internal `SimpleImputer(median)` + `RobustScaler()`):
  1. Regularized Linear (`Ridge` on bounded horizon return + `LogisticRegression` on direction)
  2. Regularized Tabular GBDT (`HistGradientBoostingRegressor` / `HistGradientBoostingClassifier`)
  3. Two-Stage Regime-Gated MR vs Breakout Ensemble & Triple-Barrier Meta-Filter
     (with `PRICE_ONLY` vs `WITH_MACRO_COT`, `4y` rolling vs `expanding`, and
      zero-swap `intraday_flat_utc=20` vs multi-day `H1`/`H4` swing ablations).

Exports (owned exclusively by Phase 3C):
  - `data/usd_mean_reversion/trials_p3c.jsonl`
  - `data/usd_mean_reversion/p3c_candidates.json`
  - `data/usd_mean_reversion/p3c_daily_returns.parquet`
  - `data/usd_mean_reversion/p3c_trades.parquet`
"""

from __future__ import annotations

import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.usd_mean_reversion.usd_features import PAIRS, build_pair_features
from research.usd_mean_reversion.usd_sim_core import (
    FXMarketData,
    PairStrategyConfig,
    prepare_fx_market_data,
    simulate_fx_pair,
    simulate_usd_portfolio,
)
from research.usd_mean_reversion.usd_stats_mc import (
    circular_block_bootstrap,
    circular_shift_permutation_test,
    count_trial_records,
    deflated_sharpe_ratio,
    log_trial_record,
    trade_monte_carlo,
)

DEV_END_UTC = "2024-07-01T00:00:00+00:00"
DEV_END_TS = pd.Timestamp(DEV_END_UTC)
WF_START_UTC = "2018-01-01T00:00:00+00:00"

DATA_DIR = PROJECT_ROOT / "data" / "usd_mean_reversion"
TRIALS_JSONL = DATA_DIR / "trials_p3c.jsonl"
CANDIDATES_JSON = DATA_DIR / "p3c_candidates.json"
DAILY_RETURNS_PARQUET = DATA_DIR / "p3c_daily_returns.parquet"
TRADES_PARQUET = DATA_DIR / "p3c_trades.parquet"

# Acceptance Gates (explicitly reject anything failing ANY criterion)
MIN_2X_PF = 1.20
MIN_2X_SHARPE = 0.90
MAX_2X_DD_PCT = 15.0
MIN_DEV_TRADES = 120

# Compact, strictly causal feature sets fixed from domain structure
PRICE_FEATURES_COMPACT: List[str] = [
    "ret_4b_z",
    "ret_12b_z",
    "ret_24b_z",
    "ret_72b_z",
    "ret_120b_z",
    "vr_12h",
    "vr_24h",
    "er_20",
    "chop_14",
    "adx_14",
    "ou_z_240",
    "bb20_z",
    "kc_z",
    "d_vwap_dist_atr",
    "w_vwap_dist_atr",
    "cvd_4h_z",
    "vol_ratio_24",
    "wick_imb",
    "pair_resid_z",
    "usd_basket_24b_z",
    "atr_ratio_14_100",
]

MACRO_FEATURES_BY_PAIR: Dict[str, List[str]] = {
    "EURUSD": PRICE_FEATURES_COMPACT + [
        "macro_dxy_z20",
        "macro_eu_us_bond_spread_z20",
        "pair_cot_nc_z52",
        "pair_cot_comm_z52",
    ],
    "GBPUSD": PRICE_FEATURES_COMPACT + [
        "macro_dxy_z20",
        "macro_uk_us_bond_spread_z20",
        "pair_cot_nc_z52",
        "pair_cot_comm_z52",
    ],
    "AUDUSD": PRICE_FEATURES_COMPACT + [
        "macro_dxy_z20",
        "macro_au_us_bond_spread_z20",
        "macro_copper_z20",
        "pair_cot_nc_z52",
    ],
    "USDCAD": PRICE_FEATURES_COMPACT + [
        "macro_dxy_z20",
        "macro_oil_wti_z20",
        "eia_stock_surprise_52w_z",
        "pair_cot_nc_z52",
    ],
}


def sanitize_feature_matrix(df: pd.DataFrame, cols: Sequence[str]) -> np.ndarray:
    """CoW-safe float64 matrix with +/-inf clipped to +/-10.0 (preserving NaNs for fold-internal imputer)."""
    X = df[list(cols)].to_numpy(dtype=np.float64, copy=True)
    X = np.where(np.isposinf(X), 10.0, np.where(np.isneginf(X), -10.0, X))
    return X


def sanitize_json_obj(obj: Any) -> Any:
    """Recursively converts numpy/pandas scalars and replaces non-finite floats for strict allow_nan=False JSON."""
    if isinstance(obj, dict):
        return {str(k): sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_obj(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        if not math.isfinite(v):
            return 0.0
        return v
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    return obj


def compute_forward_vol_norm_target(df: pd.DataFrame, horizon_bars: int, vol_win: int = 140) -> np.ndarray:
    """
    Bounded forward return from bar t+1 open to bar t+H close, normalized by causal trailing log-return vol.
    Strictly used only inside training folds where `t + H` is purged before fold boundary `t_start - 5d`.
    """
    o = df["open"].to_numpy(dtype=np.float64, copy=True)
    c = df["close"].to_numpy(dtype=np.float64, copy=True)
    prev_c = pd.Series(c).shift(1).to_numpy(dtype=np.float64, copy=True)
    r1 = np.log(np.maximum(c, 1e-12) / np.maximum(prev_c, 1e-12))
    rvol = pd.Series(r1).rolling(vol_win, min_periods=max(25, vol_win // 4)).std().to_numpy(dtype=np.float64, copy=True)
    c_fwd = pd.Series(c).shift(-int(horizon_bars)).to_numpy(dtype=np.float64, copy=True)
    o_next = pd.Series(o).shift(-1).to_numpy(dtype=np.float64, copy=True)
    raw = np.log(np.maximum(c_fwd, 1e-12) / np.maximum(o_next, 1e-12)) / (rvol * math.sqrt(float(horizon_bars)) + 1e-12)
    out = np.where(np.isfinite(raw), np.clip(raw, -4.0, 4.0), np.nan)
    return out


def compute_triple_barrier_outcomes(
    df: pd.DataFrame,
    cand_dir: np.ndarray,
    *,
    sl_atr_mult: float = 1.8,
    tp_r: float = 1.5,
    max_bars: int = 24,
) -> np.ndarray:
    """
    Causal triple-barrier R-multiple label for candidate setup bars (`cand_dir != 0`).
    Evaluates bar t+1 open -> max_bars close with SL strictly before TP.
    """
    o = df["open"].to_numpy(dtype=np.float64, copy=True)
    h = df["high"].to_numpy(dtype=np.float64, copy=True)
    l = df["low"].to_numpy(dtype=np.float64, copy=True)
    c = df["close"].to_numpy(dtype=np.float64, copy=True)
    atr = df["atr14"].to_numpy(dtype=np.float64, copy=True)
    n = len(df)
    y_r = np.full(n, np.nan, dtype=np.float64)
    for i in range(n - 2):
        d = int(cand_dir[i])
        if d == 0 or not math.isfinite(atr[i]) or atr[i] <= 1e-12:
            continue
        ep = o[i + 1]
        sld = sl_atr_mult * atr[i]
        sl_p = ep - d * sld
        tp_p = ep + d * tp_r * sld
        ex_r: Optional[float] = None
        end_j = min(n - 1, i + 1 + max_bars)
        for j in range(i + 1, end_j):
            if j > i + 1 and ((d == 1 and o[j] <= sl_p) or (d == -1 and o[j] >= sl_p)):
                ex_r = d * (o[j] - ep) / sld
                break
            if (d == 1 and l[j] <= sl_p) or (d == -1 and h[j] >= sl_p):
                ex_r = -1.0
                break
            if (d == 1 and h[j] >= tp_p) or (d == -1 and l[j] <= tp_p):
                ex_r = float(tp_r)
                break
        if ex_r is None:
            ex_r = d * (c[end_j - 1] - ep) / sld
        y_r[i] = float(np.clip(ex_r, -3.0, 4.0))
    return y_r


def run_purged_wf_models(
    df: pd.DataFrame,
    feature_cols: List[str],
    *,
    horizon_bars: int = 48,
    train_mode: str = "4y",
    purge_days: int = 5,
    min_train_rows: int = 800,
    ridge_alpha: float = 1000.0,
    logreg_c: float = 0.05,
    hgb_max_depth: int = 3,
    hgb_max_iter: int = 60,
    hgb_min_leaf: int = 250,
    hgb_l2: float = 30.0,
    vol_win: int = 140,
) -> Dict[str, Any]:
    """
    Runs strict 6-month Purged Walk-Forward ML (2018-01-01 .. 2024-07-01) with
    fold-internal SimpleImputer(median) + RobustScaler() and in-sample z-score normalization.
    """
    ts = df["time"]
    assert ts.max() < DEV_END_TS, f"Holdout firewall violated: {ts.max()} >= {DEV_END_TS}"

    X_all = sanitize_feature_matrix(df, feature_cols)
    y_cont = compute_forward_vol_norm_target(df, horizon_bars=horizon_bars, vol_win=vol_win)
    y_bin = np.where(np.isfinite(y_cont), (y_cont > 0.0).astype(np.float64), np.nan)

    bounds = pd.date_range(WF_START_UTC, DEV_END_UTC, freq="6MS", tz="UTC")
    n = len(df)
    preds_ridge = np.zeros(n, dtype=np.float64)
    preds_logreg = np.zeros(n, dtype=np.float64)
    preds_hgb = np.zeros(n, dtype=np.float64)
    oos_mask = np.zeros(n, dtype=bool)
    fold_logs: List[Dict[str, Any]] = []

    # Purge gap must exceed both purge_days and horizon_bars
    extra_h_days = max(0, int(math.ceil(horizon_bars / 24.0))) if horizon_bars > 24 else 0
    eff_purge = pd.Timedelta(days=int(purge_days) + extra_h_days)

    for k in range(len(bounds) - 1):
        t0 = bounds[k]
        t1 = bounds[k + 1]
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
        yb_tr = y_bin[tr_m]

        # 1. Regularized Ridge
        m_ridge = Ridge(alpha=float(ridge_alpha), random_state=42)
        m_ridge.fit(X_tr, y_tr)
        pr_tr = m_ridge.predict(X_tr)
        pr_mu, pr_sd = float(np.mean(pr_tr)), float(np.std(pr_tr)) + 1e-8
        preds_ridge[te_m] = (m_ridge.predict(X_te) - pr_mu) / pr_sd

        # 2. Regularized Logistic Regression
        m_log = LogisticRegression(C=float(logreg_c), max_iter=300, random_state=42)
        m_log.fit(X_tr, yb_tr)
        pl_tr = m_log.predict_proba(X_tr)[:, 1] - 0.5
        pl_mu, pl_sd = float(np.mean(pl_tr)), float(np.std(pl_tr)) + 1e-8
        preds_logreg[te_m] = ((m_log.predict_proba(X_te)[:, 1] - 0.5) - pl_mu) / pl_sd

        # 3. Regularized Shallow HistGradientBoosting
        m_hgb = HistGradientBoostingRegressor(
            max_depth=int(hgb_max_depth),
            max_iter=int(hgb_max_iter),
            learning_rate=0.03,
            min_samples_leaf=int(hgb_min_leaf),
            l2_regularization=float(hgb_l2),
            random_state=42,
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
            "test_end": t1.isoformat(),
            "n_train": int(tr_m.sum()),
            "n_test": int(te_m.sum()),
            "ridge_tr_sd": pr_sd,
            "hgb_tr_sd": ph_sd,
        })

    preds_ens = 0.5 * preds_ridge + 0.5 * preds_hgb
    return {
        "preds_ridge": preds_ridge,
        "preds_logreg": preds_logreg,
        "preds_hgb": preds_hgb,
        "preds_ens": preds_ens,
        "oos_mask": oos_mask,
        "fold_logs": fold_logs,
        "purge_days_eff": int(eff_purge.days),
    }


def run_purged_wf_meta_filter(
    df: pd.DataFrame,
    cand_dir: np.ndarray,
    *,
    sl_atr_mult: float = 1.8,
    tp_r: float = 1.5,
    max_bars: int = 24,
    train_mode: str = "expanding",
    purge_days: int = 5,
    include_macro: bool = True,
) -> Dict[str, Any]:
    """
    Two-Stage Triple-Barrier Meta-Labeler (Lopez de Prado Ch. 3):
    Trains LogReg & HGBClassifier strictly on past Stage-1 setup bars (`cand_dir != 0`)
    using compact regime + signed directional stretch/macro features to predict `P(win)`.
    """
    ts = df["time"]
    y_r = compute_triple_barrier_outcomes(
        df, cand_dir, sl_atr_mult=sl_atr_mult, tp_r=tp_r, max_bars=max_bars
    )
    y_win = np.where(np.isfinite(y_r), (y_r > 0.05).astype(np.float64), np.nan)

    d = cand_dir.astype(np.float64)
    cols_unsigned = ["vr_12h", "er_20", "adx_14", "chop_14", "atr_ratio_14_100", "vol_ratio_24"]
    cols_signed = ["ret_24b_z", "ret_72b_z", "bb20_z", "d_vwap_dist_atr", "cvd_4h_z", "pair_resid_z"]
    if include_macro:
        cols_signed = cols_signed + ["macro_dxy_z20", "pair_cot_nc_z52"]

    X_u = sanitize_feature_matrix(df, cols_unsigned)
    X_s = sanitize_feature_matrix(df, cols_signed) * d[:, None]
    X_meta = np.hstack([X_u, X_s])

    bounds = pd.date_range(WF_START_UTC, DEV_END_UTC, freq="6MS", tz="UTC")
    n = len(df)
    pz_log = np.zeros(n, dtype=np.float64)
    pz_hgb = np.zeros(n, dtype=np.float64)
    oos_mask = np.zeros(n, dtype=bool)
    eff_purge = pd.Timedelta(days=int(purge_days) + 2)

    for k in range(len(bounds) - 1):
        t0 = bounds[k]
        t1 = bounds[k + 1]
        train_cut = t0 - eff_purge
        tr_cond = (ts >= (t0 - pd.Timedelta(days=4 * 365))) & (ts < train_cut) if train_mode == "4y" else (ts < train_cut)
        tr_m = (tr_cond & pd.Series((cand_dir != 0) & np.isfinite(y_win), index=df.index)).to_numpy(dtype=bool, copy=True)
        te_m = ((ts >= t0) & (ts < t1) & pd.Series(cand_dir != 0, index=df.index)).to_numpy(dtype=bool, copy=True)

        if int(tr_m.sum()) < 120 or int(te_m.sum()) == 0:
            continue
        oos_mask |= te_m

        prep = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", RobustScaler())])
        X_tr = np.nan_to_num(prep.fit_transform(X_meta[tr_m]), copy=True, nan=0.0)
        X_te = np.nan_to_num(prep.transform(X_meta[te_m]), copy=True, nan=0.0)
        yb_tr = y_win[tr_m]

        ml = LogisticRegression(C=0.05, max_iter=300, random_state=42).fit(X_tr, yb_tr)
        pl_tr = ml.predict_proba(X_tr)[:, 1]
        pz_log[te_m] = (ml.predict_proba(X_te)[:, 1] - float(np.mean(pl_tr))) / (float(np.std(pl_tr)) + 1e-8)

        mh = HistGradientBoostingClassifier(
            max_depth=2, max_iter=50, learning_rate=0.03, min_samples_leaf=40, l2_regularization=20.0, random_state=42
        ).fit(X_tr, yb_tr)
        ph_tr = mh.predict_proba(X_tr)[:, 1]
        pz_hgb[te_m] = (mh.predict_proba(X_te)[:, 1] - float(np.mean(ph_tr))) / (float(np.std(ph_tr)) + 1e-8)

    return {"pz_log": pz_log, "pz_hgb": pz_hgb, "oos_mask": oos_mask}


def check_acceptance_gates(m2: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Checks strict Dev OOS acceptance criteria at 2x costs."""
    reasons: List[str] = []
    if int(m2["trades"]) < MIN_DEV_TRADES:
        reasons.append(f"trades<{MIN_DEV_TRADES}({m2['trades']})")
    if float(m2["pf"]) < MIN_2X_PF:
        reasons.append(f"2x_pf<{MIN_2X_PF}({m2['pf']:.2f})")
    if float(m2["sharpe"]) < MIN_2X_SHARPE:
        reasons.append(f"2x_sharpe<{MIN_2X_SHARPE}({m2['sharpe']:.2f})")
    if float(m2["max_dd_pct"]) > MAX_2X_DD_PCT:
        reasons.append(f"2x_maxdd>{MAX_2X_DD_PCT}%({m2['max_dd_pct']:.1f}%)")
    if float(m2["pre_2020"]["net_r"]) <= 0.0:
        reasons.append(f"2x_pre2020<=0({m2['pre_2020']['net_r']:.1f}R)")
    if float(m2["post_2020"]["net_r"]) <= 0.0:
        reasons.append(f"2x_post2020<=0({m2['post_2020']['net_r']:.1f}R)")
    return (len(reasons) == 0), reasons


def eval_and_log_pair_candidate(
    trial_id: str,
    family: str,
    model_name: str,
    feature_set: str,
    train_mode: str,
    timeframe: str,
    symbol: str,
    md: FXMarketData,
    signals: np.ndarray,
    sim_kwargs: Dict[str, Any],
    notes: str = "",
) -> Dict[str, Any]:
    """Runs 1x/2x/3x simulations, verifies Dev firewall, evaluates gates, and logs to trials_p3c.jsonl."""
    r1 = simulate_fx_pair(md, signals, symbol, cost_mult=1.0, **sim_kwargs)
    r2 = simulate_fx_pair(md, signals, symbol, cost_mult=2.0, **sim_kwargs)
    r3 = simulate_fx_pair(md, signals, symbol, cost_mult=3.0, **sim_kwargs)

    for res in (r1, r2, r3):
        tdf = res["trades_df"]
        if not tdf.empty:
            assert pd.to_datetime(tdf["exit_time"], utc=True).max() < DEV_END_TS

    m1, m2, m3 = r1["metrics"], r2["metrics"], r3["metrics"]
    passed, reject_reasons = check_acceptance_gates(m2)
    status = "PASS" if passed else "REJECTED"

    record = sanitize_json_obj({
        "trial_id": trial_id,
        "scope": "PAIR",
        "symbol": symbol,
        "timeframe": timeframe,
        "family": family,
        "model": model_name,
        "feature_set": feature_set,
        "train_mode": train_mode,
        "intraday_flat_utc": sim_kwargs.get("intraday_flat_utc"),
        "status": status,
        "reject_reasons": reject_reasons,
        "dev_end_utc": DEV_END_UTC,
        "trades": int(m2["trades"]),
        "pf_1x": m1["pf"],
        "sharpe_1x": m1["sharpe"],
        "max_dd_pct_1x": m1["max_dd_pct"],
        "net_r_1x": m1["net_r"],
        "pf_2x": m2["pf"],
        "sharpe_2x": m2["sharpe"],
        "max_dd_pct_2x": m2["max_dd_pct"],
        "net_r_2x": m2["net_r"],
        "pre_2020_net_r_2x": m2["pre_2020"]["net_r"],
        "pre_2020_pf_2x": m2["pre_2020"]["pf"],
        "post_2020_net_r_2x": m2["post_2020"]["net_r"],
        "post_2020_pf_2x": m2["post_2020"]["pf"],
        "pf_3x": m3["pf"],
        "sharpe_3x": m3["sharpe"],
        "max_dd_pct_3x": m3["max_dd_pct"],
        "swap_usd_1x": m1["total_swap_usd"],
        "notes": notes,
    })
    log_trial_record(TRIALS_JSONL, record)
    return {"record": record, "r1": r1, "r2": r2, "r3": r3}


def eval_and_log_portfolio_candidate(
    trial_id: str,
    family: str,
    model_name: str,
    feature_set: str,
    train_mode: str,
    timeframe: str,
    mds_sub: Dict[str, FXMarketData],
    sigs_sub: Dict[str, np.ndarray],
    sim_kwargs: Dict[str, Any],
    notes: str = "",
) -> Dict[str, Any]:
    """Runs 1x/2x/3x shared-$100k portfolio simulations, checks gates, and logs to trials_p3c.jsonl."""
    r1 = simulate_usd_portfolio(mds_sub, sigs_sub, cost_mult=1.0, **sim_kwargs)
    r2 = simulate_usd_portfolio(mds_sub, sigs_sub, cost_mult=2.0, **sim_kwargs)
    r3 = simulate_usd_portfolio(mds_sub, sigs_sub, cost_mult=3.0, **sim_kwargs)

    for res in (r1, r2, r3):
        tdf = res["trades_df"]
        if not tdf.empty:
            assert pd.to_datetime(tdf["exit_time"], utc=True).max() < DEV_END_TS

    m1, m2, m3 = r1["metrics"], r2["metrics"], r3["metrics"]
    passed, reject_reasons = check_acceptance_gates(m2)
    status = "PASS" if passed else "REJECTED"

    record = sanitize_json_obj({
        "trial_id": trial_id,
        "scope": "PORTFOLIO",
        "symbol": "+".join(sorted(mds_sub.keys())),
        "timeframe": timeframe,
        "family": family,
        "model": model_name,
        "feature_set": feature_set,
        "train_mode": train_mode,
        "intraday_flat_utc": sim_kwargs.get("intraday_flat_utc"),
        "status": status,
        "reject_reasons": reject_reasons,
        "dev_end_utc": DEV_END_UTC,
        "trades": int(m2["trades"]),
        "pf_1x": m1["pf"],
        "sharpe_1x": m1["sharpe"],
        "max_dd_pct_1x": m1["max_dd_pct"],
        "net_r_1x": m1["net_r"],
        "pf_2x": m2["pf"],
        "sharpe_2x": m2["sharpe"],
        "max_dd_pct_2x": m2["max_dd_pct"],
        "net_r_2x": m2["net_r"],
        "pre_2020_net_r_2x": m2["pre_2020"]["net_r"],
        "pre_2020_pf_2x": m2["pre_2020"]["pf"],
        "post_2020_net_r_2x": m2["post_2020"]["net_r"],
        "post_2020_pf_2x": m2["post_2020"]["pf"],
        "pf_3x": m3["pf"],
        "sharpe_3x": m3["sharpe"],
        "max_dd_pct_3x": m3["max_dd_pct"],
        "swap_usd_1x": m1["total_swap_usd"],
        "per_pair_stats_2x": r2["per_pair_stats"],
        "notes": notes,
    })
    log_trial_record(TRIALS_JSONL, record)
    return {"record": record, "r1": r1, "r2": r2, "r3": r3}


def build_fb40_signal(
    df: pd.DataFrame,
    oos_mask: np.ndarray,
    ens_z: np.ndarray,
    *,
    hr_lo: int,
    hr_hi: int,
    gate_z: float,
    vr_max: float = 0.96,
    er_max: float = 0.36,
) -> np.ndarray:
    hr = df["utc_hr"].to_numpy(dtype=np.int32, copy=True)
    o = df["open"].to_numpy(dtype=np.float64, copy=True)
    h = df["high"].to_numpy(dtype=np.float64, copy=True)
    l = df["low"].to_numpy(dtype=np.float64, copy=True)
    c = df["close"].to_numpy(dtype=np.float64, copy=True)
    vr12 = df["vr_12h"].to_numpy(dtype=np.float64, copy=True)
    er20 = df["er_20"].to_numpy(dtype=np.float64, copy=True)
    d40hi = df["donch_40_hi"].to_numpy(dtype=np.float64, copy=True)
    d40lo = df["donch_40_lo"].to_numpy(dtype=np.float64, copy=True)

    chop = oos_mask & (hr >= hr_lo) & (hr <= hr_hi) & (vr12 <= vr_max) & (er20 <= er_max)
    fb_l = (l < d40lo) & (c > d40lo) & (c > o)
    fb_s = (h > d40hi) & (c < d40hi) & (c < o)

    sig = np.zeros(len(df), dtype=np.int8)
    sig[chop & fb_l & (ens_z >= gate_z)] = 1
    sig[chop & fb_s & (ens_z <= -gate_z)] = -1
    return sig


def build_brk80_signal(
    df: pd.DataFrame,
    oos_mask: np.ndarray,
    ens_z: np.ndarray,
    *,
    hr_lo: int = 6,
    hr_hi: int = 17,
    vr_min: float = 0.96,
    gate_z: float = 0.0,
) -> np.ndarray:
    hr = df["utc_hr"].to_numpy(dtype=np.int32, copy=True)
    c = df["close"].to_numpy(dtype=np.float64, copy=True)
    vr12 = df["vr_12h"].to_numpy(dtype=np.float64, copy=True)
    d80hi = df["donch_80_hi"].to_numpy(dtype=np.float64, copy=True)
    d80lo = df["donch_80_lo"].to_numpy(dtype=np.float64, copy=True)
    m20 = df["ret_120b_z"].to_numpy(dtype=np.float64, copy=True)

    trnd = oos_mask & (hr >= hr_lo) & (hr <= hr_hi) & (vr12 >= vr_min)
    sig = np.zeros(len(df), dtype=np.int8)
    sig[trnd & (c > d80hi) & (m20 >= 0.2) & (ens_z >= gate_z)] = 1
    sig[trnd & (c < d80lo) & (m20 <= -0.2) & (ens_z <= -gate_z)] = -1
    return sig


def main() -> None:
    t_start_all = time.time()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    # Reset trial log for a clean deterministic Phase 3C run
    if TRIALS_JSONL.exists():
        TRIALS_JSONL.unlink()

    print("=" * 108, flush=True)
    print(f"PHASE 3C: PURGED 6M WALK-FORWARD ML + REGIME-GATED EXECUTION (DEV < {DEV_END_UTC})", flush=True)
    print("=" * 108, flush=True)

    # 1. Load strictly causal Dev feature frames (< 2024-07-01 UTC)
    h1_dfs: Dict[str, pd.DataFrame] = {}
    h1_mds: Dict[str, FXMarketData] = {}
    h4_dfs: Dict[str, pd.DataFrame] = {}
    h4_mds: Dict[str, FXMarketData] = {}

    for sym in PAIRS:
        df1 = build_pair_features(sym, timeframe="H1", end_utc=DEV_END_UTC, data_dir=DATA_DIR)
        assert df1["time"].max() < DEV_END_TS, f"{sym} H1 firewall breach!"
        h1_dfs[sym] = df1
        h1_mds[sym] = prepare_fx_market_data(df1, sym, timeframe="H1", fri_1545_ref="auto")

        df4 = build_pair_features(sym, timeframe="H4", end_utc=DEV_END_UTC, data_dir=DATA_DIR)
        assert df4["time"].max() < DEV_END_TS, f"{sym} H4 firewall breach!"
        h4_dfs[sym] = df4
        h4_mds[sym] = prepare_fx_market_data(df4, sym, timeframe="H4", fri_1545_ref="auto")

    print(f"Loaded Dev H1/H4 frames for {PAIRS} in {time.time() - t_start_all:.1f}s", flush=True)

    # Store predictions for H1 (4y & expanding, PRICE & MACRO) and H4
    wf_h1_4y: Dict[str, Dict[str, Dict[str, Any]]] = {sym: {} for sym in PAIRS}
    wf_h1_exp: Dict[str, Dict[str, Dict[str, Any]]] = {sym: {} for sym in PAIRS}
    wf_h1_intra: Dict[str, Dict[str, Dict[str, Any]]] = {sym: {} for sym in PAIRS}
    wf_h4_exp: Dict[str, Dict[str, Dict[str, Any]]] = {sym: {} for sym in PAIRS}

    all_pair_results: List[Dict[str, Any]] = []
    exported_candidates: List[Dict[str, Any]] = []
    daily_ret_cols: Dict[str, pd.Series] = {}
    trade_frames: List[pd.DataFrame] = []

    # ------------------------------------------------------------------
    # 2. Evaluate Model Families 1 & 2 (Unconditional Ridge, LogReg, HGB)
    # ------------------------------------------------------------------
    for sym in PAIRS:
        df1 = h1_dfs[sym]
        md1 = h1_mds[sym]
        hr1 = df1["utc_hr"].to_numpy(dtype=np.int32, copy=True)

        # H1 H=48 (4y rolling & expanding)
        for fset, cols in [("PRICE_ONLY", PRICE_FEATURES_COMPACT), ("WITH_MACRO_COT", MACRO_FEATURES_BY_PAIR[sym])]:
            wf_h1_4y[sym][fset] = run_purged_wf_models(df1, cols, horizon_bars=48, train_mode="4y", purge_days=5)
            wf_h1_exp[sym][fset] = run_purged_wf_models(df1, cols, horizon_bars=48, train_mode="expanding", purge_days=5)
            wf_h1_intra[sym][fset] = run_purged_wf_models(df1, cols, horizon_bars=4, train_mode="4y", purge_days=5)

            res48 = wf_h1_4y[sym][fset]
            oos = res48["oos_mask"]
            win_h1 = oos & (hr1 >= 6) & (hr1 <= 17)
            for mkey, fam, mname in [
                ("preds_ridge", "M1_Regularized_Linear", "Ridge_H48"),
                ("preds_logreg", "M1_Regularized_Linear", "LogReg_H48"),
                ("preds_hgb", "M2_Regularized_GBDT", "HGB_H48"),
            ]:
                pz = res48[mkey]
                sig = np.zeros(len(df1), dtype=np.int8)
                sig[win_h1 & (pz >= 1.2)] = 1
                sig[win_h1 & (pz <= -1.2)] = -1
                out = eval_and_log_pair_candidate(
                    f"S6_{mname}_{fset}_{sym}", fam, mname, fset, "4y", "H1", sym, md1, sig,
                    {"sl_atr_mult": 2.0, "tp_r": 1.5, "max_bars": 24, "intraday_flat_utc": None},
                    notes="Unconditional H1 48h return WF ML |z|>=1.2",
                )
                all_pair_results.append(out["record"])

            # H1 Zero-Swap Intraday H=4 (flat at 20 UTC)
            res4 = wf_h1_intra[sym][fset]
            oos4 = res4["oos_mask"]
            win_intra = oos4 & (hr1 >= 6) & (hr1 <= 16)
            for mkey, fam, mname in [
                ("preds_ridge", "M1_Regularized_Linear", "Ridge_H4_Intra20"),
                ("preds_hgb", "M2_Regularized_GBDT", "HGB_H4_Intra20"),
            ]:
                pz = res4[mkey]
                sig = np.zeros(len(df1), dtype=np.int8)
                sig[win_intra & (pz >= 1.2)] = 1
                sig[win_intra & (pz <= -1.2)] = -1
                out = eval_and_log_pair_candidate(
                    f"S6_{mname}_{fset}_{sym}", fam, mname, fset, "4y", "H1", sym, md1, sig,
                    {"sl_atr_mult": 1.8, "tp_r": 1.5, "max_bars": 12, "intraday_flat_utc": 20},
                    notes="Zero-swap intraday H1 4h return WF ML |z|>=1.2",
                )
                all_pair_results.append(out["record"])

        # H4 H=18 (72h swing with Chandelier runner trail=3.5)
        df4 = h4_dfs[sym]
        md4 = h4_mds[sym]
        for fset, cols in [("PRICE_ONLY", PRICE_FEATURES_COMPACT), ("WITH_MACRO_COT", MACRO_FEATURES_BY_PAIR[sym])]:
            res_h4 = run_purged_wf_models(
                df4, cols, horizon_bars=18, train_mode="expanding", purge_days=5,
                min_train_rows=400, ridge_alpha=500.0, hgb_max_depth=2, hgb_min_leaf=100, vol_win=120,
            )
            wf_h4_exp[sym][fset] = res_h4
            oos4 = res_h4["oos_mask"]
            for mkey, fam, mname in [
                ("preds_ridge", "M1_Regularized_Linear", "Ridge_H4_72h"),
                ("preds_hgb", "M2_Regularized_GBDT", "HGB_H4_72h"),
            ]:
                pz = res_h4[mkey]
                sig = np.zeros(len(df4), dtype=np.int8)
                sig[oos4 & (pz >= 1.0)] = 1
                sig[oos4 & (pz <= -1.0)] = -1
                out = eval_and_log_pair_candidate(
                    f"S6_{mname}_{fset}_{sym}", fam, mname, fset, "expanding", "H4", sym, md4, sig,
                    {"sl_atr_mult": 2.5, "tp_r": None, "trail_mult": 3.5, "max_bars": 24, "intraday_flat_utc": None},
                    notes="H4 72h swing WF ML |z|>=1.0 with 3.5x ATR Chandelier trail",
                )
                all_pair_results.append(out["record"])

    # ------------------------------------------------------------------
    # 3. Model Family 3: Two-Stage Regime-Gated MR vs Breakout & Meta-Filter
    # ------------------------------------------------------------------
    # Track portfolio signal dicts for uniform & selective sleeves
    port_sigs: Dict[str, Dict[str, np.ndarray]] = {
        "FB40_PRICE_0617_g0": {},
        "FB40_MACRO_0617_g0": {},
        "FB40_MACRO_0617_g_03": {},
        "FB40_PRICE_0617_g_03": {},
        "FB40_PRICE_0019_g0": {},
        "FB40_PRICE_Intra20": {},
        "FB40_MACRO_Intra20": {},
        "FB40_PRICE_exp_0617_g0": {},
        "DualRegime_FB40_BRK80_MACRO": {},
        "Selective_3Pair_Hybrid": {},
    }

    best_single_pair_outs: Dict[str, Dict[str, Any]] = {}

    for sym in PAIRS:
        df1 = h1_dfs[sym]
        md1 = h1_mds[sym]
        oos_4y = wf_h1_4y[sym]["PRICE_ONLY"]["oos_mask"]
        oos_exp = wf_h1_exp[sym]["PRICE_ONLY"]["oos_mask"]
        ens_p_4y = wf_h1_4y[sym]["PRICE_ONLY"]["preds_ens"]
        ens_m_4y = wf_h1_4y[sym]["WITH_MACRO_COT"]["preds_ens"]
        ens_p_exp = wf_h1_exp[sym]["PRICE_ONLY"]["preds_ens"]
        ridge_p_4y = wf_h1_4y[sym]["PRICE_ONLY"]["preds_ridge"]
        hgb_p_4y = wf_h1_4y[sym]["PRICE_ONLY"]["preds_hgb"]

        # 3a. Regime-Gated FB40 MR Swing ablations (4y vs expanding, PRICE vs MACRO, g=0.0 vs -0.3, 06-17 vs 00-19)
        pair_variants = [
            ("FB40_Ens_PRICE_0617_g0", "PRICE_ONLY", "4y", ens_p_4y, oos_4y, 6, 17, 0.0, None, 24, "FB40_PRICE_0617_g0"),
            ("FB40_Ens_MACRO_0617_g0", "WITH_MACRO_COT", "4y", ens_m_4y, oos_4y, 6, 17, 0.0, None, 24, "FB40_MACRO_0617_g0"),
            ("FB40_Ens_MACRO_0617_g_03", "WITH_MACRO_COT", "4y", ens_m_4y, oos_4y, 6, 17, -0.3, None, 24, "FB40_MACRO_0617_g_03"),
            ("FB40_Ens_PRICE_0617_g_03", "PRICE_ONLY", "4y", ens_p_4y, oos_4y, 6, 17, -0.3, None, 24, "FB40_PRICE_0617_g_03"),
            ("FB40_Ens_PRICE_0019_g0", "PRICE_ONLY", "4y", ens_p_4y, oos_4y, 0, 19, 0.0, None, 24, "FB40_PRICE_0019_g0"),
            ("FB40_Ens_PRICE_exp_0617_g0", "PRICE_ONLY", "expanding", ens_p_exp, oos_exp, 6, 17, 0.0, None, 24, "FB40_PRICE_exp_0617_g0"),
            ("FB40_Ens_PRICE_Intra20", "PRICE_ONLY", "4y", ens_p_4y, oos_4y, 6, 16, 0.0, 20, 12, "FB40_PRICE_Intra20"),
            ("FB40_Ens_MACRO_Intra20", "WITH_MACRO_COT", "4y", ens_m_4y, oos_4y, 6, 16, 0.0, 20, 12, "FB40_MACRO_Intra20"),
            ("FB40_RidgeOnly_PRICE_0617_g0", "PRICE_ONLY", "4y", ridge_p_4y, oos_4y, 6, 17, 0.0, None, 24, None),
            ("FB40_HGBOnly_PRICE_0617_g0", "PRICE_ONLY", "4y", hgb_p_4y, oos_4y, 6, 17, 0.0, None, 24, None),
        ]

        for mname, fset, tmode, ez, oos_m, h_lo, h_hi, g_z, intra_u, max_b, pkey in pair_variants:
            sig = build_fb40_signal(df1, oos_m, ez, hr_lo=h_lo, hr_hi=h_hi, gate_z=g_z)
            if pkey is not None:
                port_sigs[pkey][sym] = sig
            out = eval_and_log_pair_candidate(
                f"S6_M3_{mname}_{sym}",
                "M3_RegimeGated_Ensemble",
                mname,
                fset,
                tmode,
                "H1",
                sym,
                md1,
                sig,
                {"sl_atr_mult": 1.8, "tp_r": 1.5, "max_bars": max_b, "intraday_flat_utc": intra_u},
                notes=f"Chop(vr12<=0.96,er20<=0.36) FB40 gated by {mname} hrs=[{h_lo},{h_hi}] gate={g_z}",
            )
            all_pair_results.append(out["record"])
            if sym not in best_single_pair_outs or (
                out["record"]["pf_2x"] > best_single_pair_outs[sym]["record"]["pf_2x"]
                and out["record"]["trades"] >= 120
            ):
                if out["record"]["trades"] >= 120:
                    best_single_pair_outs[sym] = out

        # Selective 3-pair hybrid (excluding GBPUSD)
        if sym == "USDCAD":
            port_sigs["Selective_3Pair_Hybrid"][sym] = port_sigs["FB40_PRICE_0019_g0"][sym]
        elif sym in ("EURUSD", "AUDUSD"):
            port_sigs["Selective_3Pair_Hybrid"][sym] = port_sigs["FB40_MACRO_0617_g_03"][sym]

        # 3b. Regime-Gated Breakout Runner (vr12 >= 0.96, Donch80 + ML alignment)
        sig_brk = build_brk80_signal(df1, oos_4y, ens_m_4y, hr_lo=6, hr_hi=17, gate_z=0.0)
        out_brk = eval_and_log_pair_candidate(
            f"S6_M3_BRK80_Ens_MACRO_{sym}",
            "M3_RegimeGated_Ensemble",
            "BRK80_Ens_MACRO",
            "WITH_MACRO_COT",
            "4y",
            "H1",
            sym,
            md1,
            sig_brk,
            {"sl_atr_mult": 2.5, "tp_r": None, "trail_mult": 4.0, "max_bars": 160, "intraday_flat_utc": None},
            notes="Trend(vr12>=0.96) Donch80 breakout gated by Ridge+HGB ensemble",
        )
        all_pair_results.append(out_brk["record"])

        # 3c. Dual-Regime Combined (Chop FB40 + Trend BRK80)
        sig_mr_only = port_sigs["FB40_MACRO_0617_g_03"][sym]
        sig_dual = np.where(sig_mr_only != 0, sig_mr_only, sig_brk).astype(np.int8)
        port_sigs["DualRegime_FB40_BRK80_MACRO"][sym] = sig_dual
        out_dual = eval_and_log_pair_candidate(
            f"S6_M3_DualRegime_FB40_BRK80_{sym}",
            "M3_RegimeGated_Ensemble",
            "DualRegime_FB40_BRK80",
            "WITH_MACRO_COT",
            "4y",
            "H1",
            sym,
            md1,
            sig_dual,
            {"sl_atr_mult": 1.8, "tp_r": 1.5, "max_bars": 24, "intraday_flat_utc": None},
            notes="Dual-regime switch: Chop FB40 + Trend BRK80 gated by WF ML",
        )
        all_pair_results.append(out_dual["record"])

        # 3d. Triple-Barrier Meta-Labeling on FB40 Chop Setups (LogReg & HGBClassifier, PRICE vs MACRO)
        cand_fb40 = build_fb40_signal(df1, np.ones(len(df1), dtype=bool), np.zeros(len(df1)), hr_lo=6, hr_hi=17, gate_z=-99.0)
        for fset, inc_m in [("PRICE_ONLY", False), ("WITH_MACRO_COT", True)]:
            meta = run_purged_wf_meta_filter(
                df1, cand_fb40, sl_atr_mult=1.8, tp_r=1.5, max_bars=24, train_mode="expanding", include_macro=inc_m
            )
            for mk, mn in [("pz_log", "MetaFilter_LogReg"), ("pz_hgb", "MetaFilter_HGB")]:
                sig_mf = np.where(meta["oos_mask"] & (meta[mk] >= 0.0), cand_fb40, 0).astype(np.int8)
                out_mf = eval_and_log_pair_candidate(
                    f"S6_M3_{mn}_{fset}_{sym}",
                    "M3_TripleBarrier_MetaFilter",
                    mn,
                    fset,
                    "expanding",
                    "H1",
                    sym,
                    md1,
                    sig_mf,
                    {"sl_atr_mult": 1.8, "tp_r": 1.5, "max_bars": 24, "intraday_flat_utc": None},
                    notes="Stage-1 Chop FB40 + Stage-2 Triple-Barrier Meta-Filter (z>=0.0)",
                )
                all_pair_results.append(out_mf["record"])

    # ------------------------------------------------------------------
    # 4. Portfolio Evaluations (Shared $100k, Net-USD Cap <= 2)
    # ------------------------------------------------------------------
    port_configs: List[Tuple[str, List[str], str, str, str, Dict[str, Any], str]] = [
        (
            "Port_4Pair_FB40_PRICE_Uniform",
            PAIRS,
            "FB40_PRICE_0617_g0",
            "PRICE_ONLY",
            "4y",
            {"sl_atr_mult": 1.8, "tp_r": 1.5, "max_bars": 24, "intraday_flat_utc": None},
            "Uniform 4-pair Chop FB40 + Ridge/HGB Ensemble (g=0.0, [06-17] UTC)",
        ),
        (
            "Port_3Pair_noGBP_FB40_PRICE_Uniform",
            ["EURUSD", "AUDUSD", "USDCAD"],
            "FB40_PRICE_0617_g0",
            "PRICE_ONLY",
            "4y",
            {"sl_atr_mult": 1.8, "tp_r": 1.5, "max_bars": 24, "intraday_flat_utc": None},
            "Uniform 3-pair (ex-GBPUSD) Chop FB40 + Ridge/HGB Ensemble (g=0.0, [06-17] UTC)",
        ),
        (
            "Port_3Pair_noGBP_FB40_MACRO_Uniform",
            ["EURUSD", "AUDUSD", "USDCAD"],
            "FB40_MACRO_0617_g_03",
            "WITH_MACRO_COT",
            "4y",
            {"sl_atr_mult": 1.8, "tp_r": 1.5, "max_bars": 24, "intraday_flat_utc": None},
            "Uniform 3-pair (ex-GBPUSD) Chop FB40 + Macro/COT Ridge/HGB Ensemble (g=-0.3, [06-17] UTC)",
        ),
        (
            "Port_4Pair_FB40_Intra20_PRICE",
            PAIRS,
            "FB40_PRICE_Intra20",
            "PRICE_ONLY",
            "4y",
            {"sl_atr_mult": 1.8, "tp_r": 1.5, "max_bars": 12, "intraday_flat_utc": 20},
            "Zero-swap intraday (flat 20:00 UTC) 4-pair Chop FB40 + Ridge/HGB Ensemble",
        ),
        (
            "Port_3Pair_Selective_Hybrid",
            ["EURUSD", "AUDUSD", "USDCAD"],
            "Selective_3Pair_Hybrid",
            "MIXED_PRICE_MACRO",
            "4y",
            {"sl_atr_mult": 1.8, "tp_r": 1.5, "max_bars": 24, "intraday_flat_utc": None},
            "Per-pair selected FB40+ML sleeve: EURUSD/AUDUSD(MACRO 06-17 g=-0.3) + USDCAD(PRICE 00-19 g=0.0)",
        ),
    ]

    port_outs: Dict[str, Dict[str, Any]] = {}
    for pid, syms_sub, pkey, fset, tmode, kw, note in port_configs:
        mds_sub = {s: h1_mds[s] for s in syms_sub}
        sigs_sub = {s: port_sigs[pkey][s] for s in syms_sub}
        out_p = eval_and_log_portfolio_candidate(
            pid, "M3_RegimeGated_Ensemble", pid, fset, tmode, "H1", mds_sub, sigs_sub, kw, notes=note
        )
        port_outs[pid] = out_p

    # Total trial count for Bailey & Lopez de Prado DSR adjustment
    total_trials = count_trial_records(TRIALS_JSONL)

    # ------------------------------------------------------------------
    # 5. Deep Statistical Audit (Bootstrap, Trade MC, DSR, Circular-Shift Perm)
    # ------------------------------------------------------------------
    # Export top individual pair sleeves + portfolio sleeves for Wave 3 portfolio-auditor
    export_specs: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []
    for sym in PAIRS:
        if sym in best_single_pair_outs:
            o_sym = best_single_pair_outs[sym]
            cid = o_sym["record"]["trial_id"]
            export_specs.append((cid, o_sym, {
                "scope": "PAIR",
                "symbols": [sym],
                "timeframe": "H1",
                "end_utc": DEV_END_UTC,
                "wf_start_utc": WF_START_UTC,
                "wf_freq": "6MS",
                "train_mode": o_sym["record"]["train_mode"],
                "purge_days": 5,
                "horizon_bars": 48,
                "feature_cols": (
                    MACRO_FEATURES_BY_PAIR[sym]
                    if o_sym["record"]["feature_set"] == "WITH_MACRO_COT"
                    else PRICE_FEATURES_COMPACT
                ),
                "imputer": "SimpleImputer(strategy='median')",
                "scaler": "RobustScaler()",
                "models": {
                    "ridge": {"alpha": 1000.0, "weight": 0.5},
                    "hgb": {"max_depth": 3, "max_iter": 60, "learning_rate": 0.03, "min_samples_leaf": 250, "l2_regularization": 30.0, "random_state": 42, "weight": 0.5},
                },
                "signal_rule": o_sym["record"]["notes"],
                "exec_config": o_sym["r2"]["config"],
            }))

    for pid, syms_sub, pkey, fset, tmode, kw, note in port_configs:
        o_p = port_outs[pid]
        export_specs.append((pid, o_p, {
            "scope": "PORTFOLIO",
            "symbols": syms_sub,
            "timeframe": "H1",
            "end_utc": DEV_END_UTC,
            "wf_start_utc": WF_START_UTC,
            "wf_freq": "6MS",
            "train_mode": tmode,
            "purge_days": 5,
            "horizon_bars": 48,
            "feature_cols": {
                s: (MACRO_FEATURES_BY_PAIR[s] if fset in ("WITH_MACRO_COT", "MIXED_PRICE_MACRO") and not (pid == "Port_3Pair_Selective_Hybrid" and s == "USDCAD") else PRICE_FEATURES_COMPACT)
                for s in syms_sub
            },
            "imputer": "SimpleImputer(strategy='median')",
            "scaler": "RobustScaler()",
            "models": {
                "ridge": {"alpha": 1000.0, "weight": 0.5},
                "hgb": {"max_depth": 3, "max_iter": 60, "learning_rate": 0.03, "min_samples_leaf": 250, "l2_regularization": 30.0, "random_state": 42, "weight": 0.5},
            },
            "signal_rule": note,
            "exec_config": kw,
        }))

    # Circular-shift permutation test (500 perms at 2x cost) on best uniform portfolio & top pair
    perm_cache: Dict[str, Dict[str, Any]] = {}
    top_pair_id = best_single_pair_outs["USDCAD"]["record"]["trial_id"]
    usdcad_sig = build_fb40_signal(
        h1_dfs["USDCAD"],
        wf_h1_4y["USDCAD"]["PRICE_ONLY"]["oos_mask"],
        wf_h1_4y["USDCAD"]["PRICE_ONLY"]["preds_ens"],
        hr_lo=0, hr_hi=19, gate_z=0.0,
    )
    perm_cache[top_pair_id] = circular_shift_permutation_test(
        h1_mds["USDCAD"],
        usdcad_sig,
        lambda m_d, sg: simulate_fx_pair(m_d, sg, "USDCAD", sl_atr_mult=1.8, tp_r=1.5, max_bars=24, cost_mult=2.0),
        n_perm=400,
        seed=42,
        min_shift=48,
    )
    perm_cache["Port_3Pair_noGBP_FB40_PRICE_Uniform"] = circular_shift_permutation_test(
        {s: h1_mds[s] for s in ["EURUSD", "AUDUSD", "USDCAD"]},
        {s: port_sigs["FB40_PRICE_0617_g0"][s] for s in ["EURUSD", "AUDUSD", "USDCAD"]},
        lambda m_ds, sgs: simulate_usd_portfolio(m_ds, sgs, sl_atr_mult=1.8, tp_r=1.5, max_bars=24, cost_mult=2.0),
        n_perm=300,
        seed=42,
        min_shift=48,
    )

    for cid, out_obj, fold_spec in export_specs:
        rec = out_obj["record"]
        r2 = out_obj["r2"]
        dr2 = r2["daily_rets"]
        tdf2 = r2["trades_df"]

        boot_2x = circular_block_bootstrap(dr2, n_boot=3000, block_len=20, seed=42) if len(dr2) >= 10 else {}
        tmc_2x = trade_monte_carlo(tdf2["r_mult"].to_numpy(dtype=np.float64, copy=True), risk_pct=0.0075, n_sims=3000, seed=42) if len(tdf2) >= 10 else {}
        dsr_2x = deflated_sharpe_ratio(dr2, n_trials=max(1, total_trials)) if len(dr2) >= 10 else {}

        daily_ret_cols[f"{cid}__1x"] = out_obj["r1"]["daily_rets"]
        daily_ret_cols[f"{cid}__2x"] = dr2
        if not tdf2.empty:
            t_exp = tdf2.copy()
            t_exp["candidate_id"] = cid
            t_exp["cost_mult"] = 2.0
            t_exp["status"] = rec["status"]
            trade_frames.append(t_exp)

        exported_candidates.append(sanitize_json_obj({
            "candidate_id": cid,
            "metrics_summary": rec,
            "bootstrap_2x": boot_2x,
            "trade_mc_2x": tmc_2x,
            "dsr_2x": dsr_2x,
            "circular_shift_perm_2x": perm_cache.get(cid),
            "reproducible_fold_spec": fold_spec,
        }))

    # Save daily returns & trade parquets
    dr_df = pd.DataFrame(daily_ret_cols).sort_index().fillna(0.0)
    dr_df.index.name = "ny_date"
    dr_df.to_parquet(DAILY_RETURNS_PARQUET)

    if trade_frames:
        all_tr_df = pd.concat(trade_frames, ignore_index=True)
        assert pd.to_datetime(all_tr_df["exit_time"], utc=True).max() < DEV_END_TS, "Exported trades breached holdout firewall!"
        all_tr_df.to_parquet(TRADES_PARQUET, index=False)
    else:
        pd.DataFrame().to_parquet(TRADES_PARQUET, index=False)

    payload = sanitize_json_obj({
        "phase": "Phase_3C_Purged_WF_ML_Dev",
        "dev_end_utc": DEV_END_UTC,
        "wf_start_utc": WF_START_UTC,
        "total_trials_logged": int(total_trials),
        "acceptance_gates": {
            "min_2x_pf": MIN_2X_PF,
            "min_2x_sharpe": MIN_2X_SHARPE,
            "max_2x_dd_pct": MAX_2X_DD_PCT,
            "min_dev_trades": MIN_DEV_TRADES,
            "require_pre_2020_gt_0": True,
            "require_post_2020_gt_0": True,
        },
        "fold_logs_sample": wf_h1_4y["EURUSD"]["PRICE_ONLY"]["fold_logs"],
        "candidates": exported_candidates,
    })
    with open(CANDIDATES_JSON, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, allow_nan=False)

    # Print clean summary table
    print(f"\nTotal logged trials in trials_p3c.jsonl: {total_trials}", flush=True)
    print("\n--- TOP PAIR & PORTFOLIO SLEEVES (DEV OOS < 2024-07-01 UTC) ---", flush=True)
    for c_item in exported_candidates:
        m = c_item["metrics_summary"]
        dsr_v = c_item["dsr_2x"].get("dsr", 0.0)
        p_sh0 = c_item["bootstrap_2x"].get("p_sharpe_le_0", 1.0)
        perm = c_item.get("circular_shift_perm_2x")
        perm_str = f" perm_p={perm['p_val']:.3f}" if perm else ""
        print(
            f"  {m['trial_id']:<38} [{m['status']:<8}] tr={m['trades']:3d} "
            f"1x={m['pf_1x']:.2f}/{m['sharpe_1x']:.2f} | "
            f"2x={m['pf_2x']:.2f}/{m['sharpe_2x']:.2f} DD={m['max_dd_pct_2x']:4.1f}% "
            f"pre={m['pre_2020_net_r_2x']:+5.1f} post={m['post_2020_net_r_2x']:+5.1f} | "
            f"3x={m['pf_3x']:.2f}/{m['sharpe_3x']:.2f} DSR={dsr_v:.3f} p0={p_sh0:.3f}{perm_str} "
            f"reasons={m['reject_reasons']}",
            flush=True,
        )
    print(f"\nCompleted Phase 3C Dev pipeline in {time.time() - t_start_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
