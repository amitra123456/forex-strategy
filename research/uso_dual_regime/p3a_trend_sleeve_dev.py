r"""
Stage 2A (Phase 4B-Trend): USO Regime 1 — Trend Following Sleeve Development & Purged-WF Validation
===================================================================================================
Develops and validates 3 distinct Trend hypothesis families strictly on Dev (`< 2024-07-01 UTC`):
  - T1: Compression-to-Expansion Breakout + Sign-Stable Macro / Partial-Derivative Gate
  - T2: Purged Walk-Forward ML Swing (`1d` & `3d` vol-norm targets, Quarterly & Monthly refits,
        MANDATORY >= 35 H1-bar / 5-day purge embargo AFTER last train label resolution,
        fold-internal causal HMM & StandardScaler, comparing Ridge, shallow LightGBM, and Ensemble)
  - T3: Overnight-Gap Continuation Swing (`09:00 NY` gap + first-30m hold + trend/macro confirmation)

Mandatory Exit Architecture Audit (ZERO Breakeven anywhere!):
  Tests 12 Target 1/2/3 (`TP1/TP2/TP3`) partial-scaling & Chandelier runner configurations across
  every top T1/T2/T3 candidate at BOTH `1x` (5 bps RT) and `2x` (10 bps RT) cost, on Full Dev
  (`2014-01-01..2024-06-30`), Pre-2020 (`2014-01-01..2020-04-30`), and Post-2020 (`2020-05-01..2024-06-30`),
  plus independent `USO_M5` sub-bar verification (`2022-04..2024-06`) via `verify_trades_on_sub_bars`.

Outputs:
  - `data/uso_dual_regime/p3a_trend_dev_results.json` (zero NaN/Inf)
  - `data/uso_dual_regime/p3a_top_signals_dev.parquet` (top 3 Dev H1 signals + causal HMM state for Phase 4C blender)
"""

from __future__ import annotations

import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.uso_dual_regime.uso_features import (
    DEFAULT_DATA_DIR,
    build_uso_h1_features,
    fit_causal_hmm_regime,
)
from research.uso_dual_regime.uso_sim_core import (
    USOMarketData,
    prepare_uso_market_data,
    simulate_uso,
    verify_trades_on_sub_bars,
)

# ---------------------------------------------------------------------------
# Strict Holdout Firewall Constants
# ---------------------------------------------------------------------------
DEV_CUTOFF_UTC = pd.Timestamp("2024-07-01", tz="UTC")
DEV_END_STR = "2024-06-30 23:59:59+00:00"
FEATURE_START_DATE = "2013-01-01"
EVAL_START_DATE = "2014-01-01"
POST20_START_DATE = "2020-05-01"
PURGE_EMBARGO_H1_BARS = 35  # Mandatory 5 trading days (35 RTH H1 bars) AFTER train label completion

OUT_JSON = DEFAULT_DATA_DIR / "p3a_trend_dev_results.json"
OUT_PARQUET = DEFAULT_DATA_DIR / "p3a_top_signals_dev.parquet"

# Compact, orthogonal stationary causal feature matrix for T2 Purged-WF ML
# (avoids p/n_eff bloat and secular non-stationary level overfitting while covering all 4 pillars:
#  kinematics, volatility/VRP, cross-asset/partial derivatives/orth residuals, macro/COT & regime)
ML_FEATURE_COLS = [
    # Kinematics & temporal calculus (6)
    "ret_1d_z", "ret_5d_z", "ret_20d_z", "ret_60d_z", "acc_1d", "gap_z",
    # Volatility & Variance Risk Premium (3)
    "yz_vol20", "d_vol_5d", "ovx_minus_rv20_z20",
    # Cross-asset stationary spreads, causal Ridge Jacobian PDs & orthogonal residual (4)
    "uso_xop_z20", "bno_uso_z20", "orth_resid_1d_z", "pd_uso_bno",
    # Macro daily & daily Ridge partial derivatives (7)
    "pd_d_ovx_chg5", "pd_d_dxy", "macro_dxy_z20", "macro_crack_321_z20",
    "macro_roll_yield_20d", "macro_vix_z5", "macro_credit_hyg_ief_z5",
    # CFTC WTI COT z-scores (2)
    "cot_pm_z52", "cot_mm_z52",
    # Causal regime indicators (5) + fold-internal HMM (P_trend, P_chop) appended inside each fold -> 29 total
    "er_20", "chop_14", "adx_14", "vr_1d_1h", "bb_width_z20",
]
# Directional feature subset whose sign flips with trade direction (used by signed Meta-Labeler)
ML_DIRECTIONAL_COLS = {
    "ret_1d_z", "ret_5d_z", "ret_20d_z", "ret_60d_z", "acc_1d", "gap_z",
    "ovx_minus_rv20_z20", "uso_xop_z20", "bno_uso_z20", "orth_resid_1d_z",
    "pd_d_ovx_chg5", "pd_d_dxy", "macro_dxy_z20", "macro_crack_321_z20",
    "macro_roll_yield_20d", "macro_vix_z5", "macro_credit_hyg_ief_z5",
    "cot_pm_z52", "cot_mm_z52",
}
ROLL_4Y_H1_BARS = 4 * 252 * 7  # 7,056 H1 bars (~4 trading years rolling window)

# Mandatory Target 1 / 2 / 3 Exit Matrix (ZERO breakeven!)
EXIT_MATRIX: list[tuple[str, dict[str, Any]]] = [
    ("trail_4x_pure",           dict(tp_tiers=None,                                              trail_mult=4.0)),
    ("tp123_1_2_3_eq",          dict(tp_tiers=[(1.0, 0.34), (2.0, 0.33), (3.0, 0.33)],           trail_mult=None)),
    ("tp123_1_2_3_eq_tr4",      dict(tp_tiers=[(1.0, 0.34), (2.0, 0.33), (3.0, 0.33)],           trail_mult=4.0)),
    ("tp123_1_2_3_front",       dict(tp_tiers=[(1.0, 0.50), (2.0, 0.25), (3.0, 0.25)],           trail_mult=None)),
    ("tp123_1_2_3_front_tr4",   dict(tp_tiers=[(1.0, 0.50), (2.0, 0.25), (3.0, 0.25)],           trail_mult=4.0)),
    ("tp123_15_3_45_eq",        dict(tp_tiers=[(1.5, 0.34), (3.0, 0.33), (4.5, 0.33)],           trail_mult=None)),
    ("tp12_runner_eq_tr3",      dict(tp_tiers=[(1.0, 0.34), (2.0, 0.33), (None, 0.33)],          trail_mult=3.0)),
    ("tp12_runner_eq_tr4",      dict(tp_tiers=[(1.0, 0.34), (2.0, 0.33), (None, 0.33)],          trail_mult=4.0)),
    ("tp12_runner_front_tr3",   dict(tp_tiers=[(1.0, 0.50), (2.0, 0.25), (None, 0.25)],          trail_mult=3.0)),
    ("tp12_runner_front_tr4",   dict(tp_tiers=[(1.0, 0.50), (2.0, 0.25), (None, 0.25)],          trail_mult=4.0)),
    ("tp123_075_15_3_eq",       dict(tp_tiers=[(0.75, 0.34), (1.5, 0.33), (3.0, 0.33)],          trail_mult=None)),
    ("tp123_075_15_3_tr4",      dict(tp_tiers=[(0.75, 0.34), (1.5, 0.33), (3.0, 0.33)],          trail_mult=4.0)),
]


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return round(v, 6) if math.isfinite(v) else 0.0
    if obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    return str(obj)


def _spearman_ic(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) < 30:
        return 0.0
    xv = pd.Series(x[m]).rank(method="average").to_numpy(dtype=np.float64, copy=True)
    yv = pd.Series(y[m]).rank(method="average").to_numpy(dtype=np.float64, copy=True)
    xv = xv - xv.mean()
    yv = yv - yv.mean()
    denom = float(np.sqrt(np.dot(xv, xv) * np.dot(yv, yv)))
    return float(np.dot(xv, yv) / denom) if denom > 1e-12 else 0.0


def _compact_metrics(m: dict[str, Any]) -> dict[str, Any]:
    keep = [
        "trades", "win_rate_pct", "pf", "net_r", "avg_r", "total_ret_pct", "cagr_pct",
        "mean_wk_pct", "median_wk_pct", "pct_pos_weeks", "worst_week_pct",
        "sharpe", "calmar", "max_dd_pct", "avg_actual_risk_pct", "avg_hold_bars",
        "n_weeks", "pct_notional_capped", "tp1_hit_rate_pct", "tp2_hit_rate_pct", "tp3_hit_rate_pct",
    ]
    return {k: m[k] for k in keep if k in m}


def _build_expanding_causal_hmm(df_2013: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes strictly out-of-sample expanding quarterly-refit causal HMM probabilities
    (`P_trend`, `P_chop`) over 2014-01-01..2024-06-30 with mandatory 35-bar purge gap!
    """
    n = len(df_2013)
    p_trend = np.full(n, np.nan, dtype=np.float64)
    p_chop = np.full(n, np.nan, dtype=np.float64)

    ny_dt = pd.to_datetime(df_2013["ny_date"])
    q_labels = ny_dt.dt.to_period("Q").astype(str).to_numpy()
    unique_qs = sorted(q for q in np.unique(q_labels) if q >= "2014Q1")

    for q in unique_qs:
        te_idx = np.where(q_labels == q)[0]
        if len(te_idx) == 0:
            continue
        tr_end = int(te_idx[0]) - PURGE_EMBARGO_H1_BARS
        if tr_end < 200:
            continue
        assert tr_end <= int(te_idx[0]) - PURGE_EMBARGO_H1_BARS
        tr_df = df_2013.iloc[:tr_end]
        te_df = df_2013.iloc[te_idx]
        _, te_reg = fit_causal_hmm_regime(tr_df, te_df, n_components=2, random_state=42)
        p_trend[te_idx] = te_reg["P_trend"].to_numpy(dtype=np.float64)
        p_chop[te_idx] = te_reg["P_chop"].to_numpy(dtype=np.float64)

    return p_trend, p_chop


class DevEvaluator:
    """Fast multi-slice evaluator (Full Dev 1x/2x, Pre-2020 1x, Post-2020 1x/2x)."""

    def __init__(self, eval_df: pd.DataFrame, fri_ref_dev: pd.DataFrame):
        assert eval_df["time"].max() < DEV_CUTOFF_UTC, "Holdout leak in DevEvaluator!"
        self.eval_df = eval_df.reset_index(drop=True)
        self.pre_mask = (self.eval_df["ny_date"] < POST20_START_DATE).to_numpy()
        self.post_mask = (self.eval_df["ny_date"] >= POST20_START_DATE).to_numpy()

        self.md_full: USOMarketData = prepare_uso_market_data(
            self.eval_df, timeframe="H1", atr_col="atr14", fri_1545_ref=fri_ref_dev
        )
        self.md_pre: USOMarketData = prepare_uso_market_data(
            self.eval_df.loc[self.pre_mask].reset_index(drop=True),
            timeframe="H1", atr_col="atr14", fri_1545_ref=fri_ref_dev,
        )
        self.md_post: USOMarketData = prepare_uso_market_data(
            self.eval_df.loc[self.post_mask].reset_index(drop=True),
            timeframe="H1", atr_col="atr14", fri_1545_ref=fri_ref_dev,
        )

    def evaluate(
        self,
        sigs: np.ndarray,
        *,
        sl_atr_mult: float = 2.5,
        tp_tiers: Any = None,
        trail_mult: float | None = 4.0,
        max_bars: int | None = None,
        risk_pct: float = 0.01,
        max_notional_frac: float = 0.50,
    ) -> dict[str, Any]:
        sig_arr = np.asarray(sigs, dtype=np.int8)
        sim_kw = dict(
            sl_atr_mult=sl_atr_mult,
            tp_tiers=tp_tiers,
            trail_mult=trail_mult,
            max_bars=max_bars,
            intraday_flat=False,
            risk_pct=risk_pct,
            max_notional_frac=max_notional_frac,
            init_equity=100000.0,
        )
        r_f1 = simulate_uso(self.md_full, sig_arr, cost_mult=1.0, **sim_kw)
        r_f2 = simulate_uso(self.md_full, sig_arr, cost_mult=2.0, **sim_kw)
        r_pre1 = simulate_uso(self.md_pre, sig_arr[self.pre_mask], cost_mult=1.0, **sim_kw)
        r_post1 = simulate_uso(self.md_post, sig_arr[self.post_mask], cost_mult=1.0, **sim_kw)
        r_post2 = simulate_uso(self.md_post, sig_arr[self.post_mask], cost_mult=2.0, **sim_kw)

        assert r_f1["reconcile_diff"] < 1e-5 and r_f2["reconcile_diff"] < 1e-5

        return {
            "full_1x": _compact_metrics(r_f1["metrics"]),
            "full_2x": _compact_metrics(r_f2["metrics"]),
            "pre20_1x": _compact_metrics(r_pre1["metrics"]),
            "post20_1x": _compact_metrics(r_post1["metrics"]),
            "post20_2x": _compact_metrics(r_post2["metrics"]),
        }

    def run_full_sim(
        self,
        sigs: np.ndarray,
        *,
        sl_atr_mult: float = 2.5,
        tp_tiers: Any = None,
        trail_mult: float | None = 4.0,
        max_bars: int | None = None,
        cost_mult: float = 1.0,
    ) -> dict[str, Any]:
        return simulate_uso(
            self.md_full,
            np.asarray(sigs, dtype=np.int8),
            sl_atr_mult=sl_atr_mult,
            tp_tiers=tp_tiers,
            trail_mult=trail_mult,
            max_bars=max_bars,
            intraday_flat=False,
            risk_pct=0.01,
            max_notional_frac=0.50,
            init_equity=100000.0,
            cost_mult=cost_mult,
        )


def _robust_rank_score(res: dict[str, Any], min_trades: int = 40) -> float:
    """
    Composite Dev selection score that rewards:
      - Positive 2x-cost Sharpe & NetR (friction resilience)
      - Both Pre-2020 AND Post-2020 positive performance (no single-era luck!)
      - Lower MaxDD (Calmar discipline)
      - Sufficient statistical sample size (penalizes thin <min_trades lucky streaks)
    """
    f1 = res["full_1x"]
    f2 = res["full_2x"]
    pre = res["pre20_1x"]
    post = res["post20_1x"]
    tr = int(f1["trades"])
    if tr < 15:
        return -999.0

    size_mult = min(1.0, math.sqrt(tr / float(min_trades)))
    # Require stability across both pre- and post-2020 eras
    era_bonus = 0.25 if (pre["net_r"] > 0.0 and post["net_r"] > 0.0) else -0.35
    if pre["pf"] >= 1.10 and post["pf"] >= 1.10:
        era_bonus += 0.20
    dd_pen = max(0.0, (f1["max_dd_pct"] - 15.0) * 0.03)
    score = (
        0.45 * f2["sharpe"]
        + 0.30 * f1["sharpe"]
        + 0.25 * min(post["sharpe"], 1.5)
        + 0.15 * min(pre["sharpe"], 1.5)
        + era_bonus
        - dd_pen
    ) * size_mult
    return float(score)


# ---------------------------------------------------------------------------
# Family T1: Compression-to-Expansion Breakout + Macro / Partial-Diff Gate
# ---------------------------------------------------------------------------

def run_t1_compression_breakout(df_eval: pd.DataFrame, ev: DevEvaluator) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """
    Tests compression-to-expansion Donchian (16/24/40/56) and Keltner breakouts gated by
    prior compression (`er_20`, `chop_14`, `bb_width_z20`, causal HMM `P_chop`) and
    pre-specified sign-stable macro / partial-derivative directional alignment.
    """
    n = len(df_eval)
    c = df_eval["close"].to_numpy(dtype=np.float64)
    h = df_eval["high"]
    l = df_eval["low"]
    atr = df_eval["atr14"].to_numpy(dtype=np.float64)
    ny_wd = df_eval["ny_wd"].to_numpy(dtype=np.int32)
    next_wd = np.empty_like(ny_wd)
    next_wd[:-1] = ny_wd[1:]
    next_wd[-1] = 4
    mon_thu = next_wd < 4

    # Strictly causal prior-bar channels
    donch_hi = {k: h.shift(1).rolling(k, min_periods=k).max().to_numpy(dtype=np.float64) for k in [16, 24, 40, 56]}
    donch_lo = {k: l.shift(1).rolling(k, min_periods=k).min().to_numpy(dtype=np.float64) for k in [16, 24, 40, 56]}
    ema20 = df_eval["close"].ewm(span=20, adjust=False).mean().to_numpy(dtype=np.float64)

    # Strictly prior-bar compression indicators (evaluated BEFORE breakout expansion bar t!)
    er20_p = df_eval["er_20"].shift(1).to_numpy(dtype=np.float64)
    chop14_p = df_eval["chop_14"].shift(1).to_numpy(dtype=np.float64)
    adx14_p = df_eval["adx_14"].shift(1).to_numpy(dtype=np.float64)
    bbw_min14 = df_eval["bb_width_z20"].shift(1).rolling(14, min_periods=7).min().to_numpy(dtype=np.float64)
    hmm_pchop_p = df_eval["hmm_P_chop"].shift(1).to_numpy(dtype=np.float64)
    tr_z = df_eval["uso_80h_trend_z"].to_numpy(dtype=np.float64)

    # Pre-specified sign-stable macro / partial-derivative alignment score (economic signs from Phase 4A, zero fit!)
    dxy_z = np.clip(df_eval["macro_dxy_z20"].fillna(0.0).to_numpy(dtype=np.float64), -3.0, 3.0)
    ovx_pd_c5 = np.clip(df_eval["pd_d_ovx_chg5"].fillna(0.0).to_numpy(dtype=np.float64) / 0.20, -3.0, 3.0)
    uso_xop_z = np.clip(df_eval["uso_xop_z20"].fillna(0.0).to_numpy(dtype=np.float64), -3.0, 3.0)
    crack_z = np.clip(df_eval["macro_crack_321_z20"].fillna(0.0).to_numpy(dtype=np.float64), -3.0, 3.0)
    cot_pm_z = np.clip(df_eval["cot_pm_z52"].fillna(0.0).to_numpy(dtype=np.float64), -3.0, 3.0)
    roll_20 = np.clip(df_eval["macro_roll_yield_20d"].fillna(0.0).to_numpy(dtype=np.float64), -3.0, 3.0)
    vrp_z = np.clip(df_eval["ovx_minus_rv20_z20"].fillna(0.0).to_numpy(dtype=np.float64), -3.0, 3.0)

    # Composite A: Core sign-stable macro + partial-diff (-DXY, -pd_d_ovx_chg5, -uso_xop_z20, +cot_pm_z52)
    macro_core = (-dxy_z - ovx_pd_c5 - uso_xop_z + cot_pm_z) / 4.0
    # Composite B: Full energy fundamentals (-DXY, -pd_d_ovx_chg5, -uso_xop_z20, +crack_z, -roll_20, +vrp_z, +cot_pm_z)
    macro_full = (-dxy_z - ovx_pd_c5 - uso_xop_z + 0.5 * crack_z - 0.5 * roll_20 + 0.5 * vrp_z + 0.5 * cot_pm_z) / 5.0

    # Compression masks
    comp_masks = {
        "none": np.ones(n, dtype=bool),
        "chop_coiled": (er20_p < 0.28) | (chop14_p > 52.0),
        "pure_chop_coil": ((er20_p < 0.25) | (chop14_p > 55.0)) & (~((er20_p > 0.35) | (adx14_p > 25.0))),
        "anti_chase": (er20_p < 0.35) & (adx14_p < 28.0),
        "bb_squeeze": np.isfinite(bbw_min14) & (bbw_min14 < -0.25),
        "hmm_chop_break": np.isfinite(hmm_pchop_p) & (hmm_pchop_p >= 0.50),
        "coil_or_bb": ((er20_p < 0.28) | (chop14_p > 52.0)) & (np.isfinite(bbw_min14) & (bbw_min14 < 0.25)),
    }

    # Structured T1 candidate specs (disciplined, interpretable, zero random grid mining)
    specs: list[tuple[str, str, int | float, str, str, float, float]] = [
        # (name, brk_type, brk_param, comp_key, macro_key, macro_thr, trendz_thr)
        ("T1_Ref_Donch24_Unfilt",           "donch", 24, "none",           "none",       -9.0,  0.30),
        ("T1_Donch24_ChopCoil_TrZ03",       "donch", 24, "chop_coiled",    "none",       -9.0,  0.30),
        ("T1_Donch24_PureChop_TrZ03",       "donch", 24, "pure_chop_coil", "none",       -9.0,  0.30),
        ("T1_Donch24_AntiChase_TrZ03",      "donch", 24, "anti_chase",     "none",       -9.0,  0.30),
        ("T1_Donch24_BBSqueeze_TrZ03",      "donch", 24, "bb_squeeze",     "none",       -9.0,  0.30),
        ("T1_Donch24_HMMChop_TrZ03",        "donch", 24, "hmm_chop_break", "none",       -9.0,  0.30),
        ("T1_Donch16_ChopCoil_TrZ03",       "donch", 16, "chop_coiled",    "none",       -9.0,  0.30),
        ("T1_Donch40_ChopCoil_TrZ03",       "donch", 40, "chop_coiled",    "none",       -9.0,  0.30),
        ("T1_Donch56_ChopCoil_TrZ03",       "donch", 56, "chop_coiled",    "none",       -9.0,  0.30),
        ("T1_Donch24_ChopCoil_NoTrZ",       "donch", 24, "chop_coiled",    "none",       -9.0, -9.00),
        ("T1_Donch40_AntiChase_NoTrZ",      "donch", 40, "anti_chase",     "none",       -9.0, -9.00),
        ("T1_Keltner15_ChopCoil_TrZ03",     "kelt", 1.5, "chop_coiled",    "none",       -9.0,  0.30),
        ("T1_Keltner20_AntiChase_TrZ03",    "kelt", 2.0, "anti_chase",     "none",       -9.0,  0.30),
        # Adding pre-specified sign-stable Macro / Partial-Diff Gates
        ("T1_Donch24_ChopCoil_MacroVeto",   "donch", 24, "chop_coiled",    "macro_core", -0.25, 0.30),
        ("T1_Donch24_ChopCoil_MacroAlign",  "donch", 24, "chop_coiled",    "macro_core",  0.00, 0.30),
        ("T1_Donch24_AntiChase_MacroAlign", "donch", 24, "anti_chase",     "macro_core",  0.00, 0.30),
        ("T1_Donch24_PureChop_MacroVeto",   "donch", 24, "pure_chop_coil", "macro_core", -0.25, 0.30),
        ("T1_Donch24_CoilBB_MacroVeto",     "donch", 24, "coil_or_bb",     "macro_core", -0.25, 0.30),
        ("T1_Donch40_ChopCoil_MacroVeto",   "donch", 40, "chop_coiled",    "macro_core", -0.25, 0.30),
        ("T1_Donch40_MacroFullAlign",       "donch", 40, "anti_chase",     "macro_full",  0.00, 0.00),
        ("T1_Donch24_MacroFullVeto",        "donch", 24, "chop_coiled",    "macro_full", -0.20, 0.30),
        ("T1_Donch24_HMMChop_MacroVeto",    "donch", 24, "hmm_chop_break", "macro_core", -0.25, 0.30),
        ("T1_Donch16_ChopCoil_MacroAlign",  "donch", 16, "chop_coiled",    "macro_core",  0.00, 0.30),
        ("T1_Keltner15_ChopCoil_MacroVeto", "kelt", 1.5, "chop_coiled",    "macro_core", -0.25, 0.30),
    ]

    macro_map = {"none": np.zeros(n), "macro_core": macro_core, "macro_full": macro_full}
    records: list[dict[str, Any]] = []
    sig_store: dict[str, np.ndarray] = {}

    for name, brk_type, brk_p, comp_k, mac_k, mac_thr, trz_thr in specs:
        if brk_type == "donch":
            hi_ch = donch_hi[int(brk_p)]
            lo_ch = donch_lo[int(brk_p)]
            raw_l = np.isfinite(hi_ch) & (c > hi_ch)
            raw_s = np.isfinite(lo_ch) & (c < lo_ch)
        else:
            km = float(brk_p)
            raw_l = np.isfinite(atr) & (c > ema20 + km * atr)
            raw_s = np.isfinite(atr) & (c < ema20 - km * atr)

        cm = comp_masks[comp_k]
        ms = macro_map[mac_k]
        if trz_thr > -5.0:
            tr_l = np.isfinite(tr_z) & (tr_z > trz_thr)
            tr_s = np.isfinite(tr_z) & (tr_z < -trz_thr)
        else:
            tr_l = np.ones(n, dtype=bool)
            tr_s = np.ones(n, dtype=bool)

        if mac_k != "none":
            ml = ms >= mac_thr
            ms_sh = ms <= -mac_thr
        else:
            ml = np.ones(n, dtype=bool)
            ms_sh = np.ones(n, dtype=bool)

        sig = np.zeros(n, dtype=np.int8)
        sig[raw_l & cm & tr_l & ml & mon_thu] = 1
        sig[raw_s & cm & tr_s & ms_sh & mon_thu] = -1

        # Evaluate on standardized default swing exit (TP1/2/3 + 4x trail AND pure 4x trail)
        res_tr4 = ev.evaluate(sig, sl_atr_mult=2.5, tp_tiers=None, trail_mult=4.0)
        res_tp = ev.evaluate(sig, sl_atr_mult=2.5, tp_tiers=[(1.0, 0.34), (2.0, 0.33), (3.0, 0.33)], trail_mult=4.0)

        sig_store[name] = sig
        records.append({
            "name": name,
            "family": "T1",
            "params": {
                "brk_type": brk_type, "brk_param": brk_p, "comp_filter": comp_k,
                "macro_gate": mac_k, "macro_thr": mac_thr, "trendz_thr": trz_thr,
            },
            "eval_trail4": res_tr4,
            "eval_tp123_tr4": res_tp,
            "rank_score_trail4": _robust_rank_score(res_tr4),
            "rank_score_tp123_tr4": _robust_rank_score(res_tp),
        })

    records.sort(key=lambda r: max(r["rank_score_trail4"], r["rank_score_tp123_tr4"]), reverse=True)
    return records, sig_store


# ---------------------------------------------------------------------------
# Family T2: Purged Walk-Forward ML Swing (1d & 3d Targets, Q & M Refits)
# ---------------------------------------------------------------------------

def _run_purged_wf_predictions(
    df_2013: pd.DataFrame,
    horizon_bars: int,
    refit_freq: str,  # "Q" or "M"
    feat_cols: list[str],
    max_train_bars: int = ROLL_4Y_H1_BARS,
) -> dict[str, Any]:
    """
    Strictly Purged Walk-Forward out-of-sample predictions across 2014-01-01..2024-06-30.
    MANDATORY PURGE EMBARGO:
      For every fold [test_start .. test_end), training rows satisfy:
        `train_idx.max() + horizon_bars <= test_start - 35`
      guaranteeing >= 5 trading days (35 H1 bars) separation AFTER the last training label resolves!
    Fold-internal preprocessing:
      - `fit_causal_hmm_regime(train_df, test_df)` fit ONLY inside the fold
      - Medians & `StandardScaler` fit ONLY on `train_df`
      - Direct models (`Ridge`, shallow `LightGBM`, `Ridge+LGBM` Ensemble) AND
        Purged-WF Meta-Labelers (`MetaRidge`, `MetaLGBM`, `MetaEns` scoring Donchian-24 breakout events)
        fit ONLY on `train_df`!
    """
    n = len(df_2013)
    log_c = pd.Series(np.log(np.maximum(df_2013["close"].to_numpy(dtype=np.float64), 1e-9)), index=df_2013.index)
    r_vol = df_2013["r1_uso"].rolling(140, min_periods=28).std()
    y_all = ((log_c.shift(-horizon_bars) - log_c) / (r_vol * math.sqrt(float(horizon_bars)) + 1e-9)).to_numpy(dtype=np.float64)

    # Broad unfiltered Donchian-24 breakout events for Purged-WF Meta-Labeler
    c_arr = df_2013["close"].to_numpy(dtype=np.float64)
    hi24 = df_2013["high"].shift(1).rolling(24, min_periods=24).max().to_numpy(dtype=np.float64)
    lo24 = df_2013["low"].shift(1).rolling(24, min_periods=24).min().to_numpy(dtype=np.float64)
    ny_wd = df_2013["ny_wd"].to_numpy(dtype=np.int32)
    nwd = np.append(ny_wd[1:], 4)
    raw_brk = np.zeros(n, dtype=np.int8)
    raw_brk[np.isfinite(hi24) & (c_arr > hi24) & (nwd < 4)] = 1
    raw_brk[np.isfinite(lo24) & (c_arr < lo24) & (nwd < 4)] = -1

    X_base = df_2013[feat_cols].to_numpy(dtype=np.float64)
    dir_idx = [i for i, col in enumerate(feat_cols) if col in ML_DIRECTIONAL_COLS]
    ny_dt = pd.to_datetime(df_2013["ny_date"])
    period_labels = ny_dt.dt.to_period(refit_freq).astype(str).to_numpy()
    min_period = "2014Q1" if refit_freq == "Q" else "2014-01"
    test_periods = sorted(p for p in np.unique(period_labels) if p >= min_period)

    pred_ridge = np.full(n, np.nan, dtype=np.float64)
    pred_lgbm = np.full(n, np.nan, dtype=np.float64)
    pred_ens = np.full(n, np.nan, dtype=np.float64)
    meta_ridge = np.full(n, np.nan, dtype=np.float64)
    meta_lgbm = np.full(n, np.nan, dtype=np.float64)
    meta_ens = np.full(n, np.nan, dtype=np.float64)

    n_folds_run = 0
    min_embargo_seen = 999999

    for p in test_periods:
        te_idx = np.where(period_labels == p)[0]
        if len(te_idx) == 0:
            continue
        te_start = int(te_idx[0])
        tr_end = te_start - PURGE_EMBARGO_H1_BARS - horizon_bars
        tr_start = max(0, tr_end - max_train_bars)
        if tr_end - tr_start < 400:
            continue

        # STRICT PURGE EMBARGO & HOLDOUT ASSERTIONS
        last_tr_idx = tr_end - 1
        actual_gap_after_label = te_start - (last_tr_idx + horizon_bars)
        assert actual_gap_after_label >= PURGE_EMBARGO_H1_BARS, (
            f"Purge embargo violated: gap={actual_gap_after_label} < {PURGE_EMBARGO_H1_BARS}"
        )
        assert df_2013["time"].iloc[te_idx[-1]] < DEV_CUTOFF_UTC, "Holdout leak in WF fold!"
        min_embargo_seen = min(min_embargo_seen, actual_gap_after_label)

        tr_slice = df_2013.iloc[tr_start:tr_end]
        te_slice = df_2013.iloc[te_idx]

        # Fold-internal causal HMM regime probabilities
        tr_reg, te_reg = fit_causal_hmm_regime(tr_slice, te_slice, n_components=2, random_state=42)
        X_tr_raw = np.column_stack([
            X_base[tr_start:tr_end],
            tr_reg["P_trend"].to_numpy(dtype=np.float64),
            tr_reg["P_chop"].to_numpy(dtype=np.float64),
        ])
        X_te_raw = np.column_stack([
            X_base[te_idx],
            te_reg["P_trend"].to_numpy(dtype=np.float64),
            te_reg["P_chop"].to_numpy(dtype=np.float64),
        ])
        y_tr_raw = y_all[tr_start:tr_end]

        valid_tr = np.isfinite(y_tr_raw) & (np.sum(np.isfinite(X_tr_raw), axis=1) >= int(0.75 * X_tr_raw.shape[1]))
        if int(valid_tr.sum()) < 300:
            continue

        X_tr_v = X_tr_raw[valid_tr]
        y_tr_v = np.clip(y_tr_raw[valid_tr], -4.0, 4.0)

        # Fold-internal median imputation & StandardScaler
        meds = np.nanmedian(X_tr_v, axis=0)
        meds = np.where(np.isfinite(meds), meds, 0.0)
        X_tr_imp = np.where(np.isfinite(X_tr_v), X_tr_v, meds)
        X_te_imp = np.where(np.isfinite(X_te_raw), X_te_raw, meds)

        scaler = StandardScaler()
        X_tr_sc = np.clip(scaler.fit_transform(X_tr_imp), -5.0, 5.0)
        X_te_sc = np.clip(scaler.transform(X_te_imp), -5.0, 5.0)

        # Direct Model 1: Regularized Ridge
        ridge = Ridge(alpha=500.0, random_state=42)
        ridge.fit(X_tr_sc, y_tr_v)
        pr_te = ridge.predict(X_te_sc)

        # Direct Model 2: Shallow Regularized LightGBM (max_depth=3, num_leaves=7, reg_lambda=40, min_child_samples=150)
        gbm = lgb.LGBMRegressor(
            n_estimators=80,
            learning_rate=0.03,
            max_depth=3,
            num_leaves=7,
            min_child_samples=150,
            reg_lambda=40.0,
            reg_alpha=5.0,
            subsample=0.80,
            subsample_freq=1,
            colsample_bytree=0.70,
            random_state=42,
            n_jobs=2,
            verbose=-1,
        )
        gbm.fit(X_tr_sc, y_tr_v)
        pl_te = gbm.predict(X_te_sc)

        # Direct Model 3: Equal-weight Ridge + LightGBM Ensemble
        pe_te = 0.50 * pr_te + 0.50 * pl_te

        pred_ridge[te_idx] = pr_te
        pred_lgbm[te_idx] = pl_te
        pred_ens[te_idx] = pe_te

        # Purged-WF Meta-Labeler on Donchian-24 breakout bars (predicts signed expected return d * y)
        brk_tr = raw_brk[tr_start:tr_end]
        mb = (brk_tr != 0) & np.isfinite(y_tr_raw) & (np.sum(np.isfinite(X_tr_raw), axis=1) >= int(0.75 * X_tr_raw.shape[1]))
        if int(mb.sum()) >= 120:
            d_tr = brk_tr[mb].astype(np.float64)[:, None]
            Xm_tr = np.where(np.isfinite(X_tr_raw[mb]), X_tr_raw[mb], meds).copy()
            Xm_tr[:, dir_idx] *= d_tr
            ym_tr = np.clip(brk_tr[mb].astype(np.float64) * y_tr_raw[mb], -4.0, 4.0)
            scm = StandardScaler()
            Xm_tr_s = np.clip(scm.fit_transform(Xm_tr), -5.0, 5.0)

            rm = Ridge(alpha=200.0, random_state=42).fit(Xm_tr_s, ym_tr)
            gm = lgb.LGBMRegressor(
                n_estimators=60,
                learning_rate=0.03,
                max_depth=2,
                num_leaves=4,
                min_child_samples=50,
                reg_lambda=35.0,
                reg_alpha=3.0,
                colsample_bytree=0.70,
                random_state=42,
                n_jobs=2,
                verbose=-1,
            ).fit(Xm_tr_s, ym_tr)

            brk_te = raw_brk[te_idx]
            te_b = brk_te != 0
            if te_b.any():
                Xm_te = np.where(np.isfinite(X_te_raw[te_b]), X_te_raw[te_b], meds).copy()
                Xm_te[:, dir_idx] *= brk_te[te_b].astype(np.float64)[:, None]
                Xm_te_s = np.clip(scm.transform(Xm_te), -5.0, 5.0)
                mr_te = rm.predict(Xm_te_s)
                ml_te = gm.predict(Xm_te_s)
                meta_ridge[te_idx[te_b]] = mr_te
                meta_lgbm[te_idx[te_b]] = ml_te
                meta_ens[te_idx[te_b]] = 0.50 * mr_te + 0.50 * ml_te

        n_folds_run += 1

    # Slice to 2014-01-01..2024-06-30 eval index
    eval_m = (df_2013["ny_date"] >= EVAL_START_DATE).to_numpy()
    pre_m = eval_m & (df_2013["ny_date"] < POST20_START_DATE).to_numpy()
    post_m = eval_m & (df_2013["ny_date"] >= POST20_START_DATE).to_numpy()

    def _ic_summary(p_arr: np.ndarray) -> dict[str, float]:
        return {
            "ic_full": _spearman_ic(p_arr[eval_m], y_all[eval_m]),
            "ic_pre20": _spearman_ic(p_arr[pre_m], y_all[pre_m]),
            "ic_post20": _spearman_ic(p_arr[post_m], y_all[post_m]),
        }

    return {
        "n_folds": n_folds_run,
        "min_embargo_bars_after_label": int(min_embargo_seen),
        "ic_ridge": _ic_summary(pred_ridge),
        "ic_lgbm": _ic_summary(pred_lgbm),
        "ic_ens": _ic_summary(pred_ens),
        "pred_ridge_eval": pred_ridge[eval_m],
        "pred_lgbm_eval": pred_lgbm[eval_m],
        "pred_ens_eval": pred_ens[eval_m],
        "meta_ridge_eval": meta_ridge[eval_m],
        "meta_lgbm_eval": meta_lgbm[eval_m],
        "meta_ens_eval": meta_ens[eval_m],
        "raw_brk_eval": raw_brk[eval_m],
    }


def run_t2_purged_wf_ml(
    df_2013: pd.DataFrame,
    df_eval: pd.DataFrame,
    ev: DevEvaluator,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    feat_cols = [c for c in ML_FEATURE_COLS if c in df_2013.columns]
    ny_wd = df_eval["ny_wd"].to_numpy(dtype=np.int32)
    next_wd = np.empty_like(ny_wd)
    next_wd[:-1] = ny_wd[1:]
    next_wd[-1] = 4
    mon_thu = next_wd < 4

    c = df_eval["close"].to_numpy(dtype=np.float64)
    donch24_hi = df_eval["donch_24_hi"].to_numpy(dtype=np.float64)
    donch24_lo = df_eval["donch_24_lo"].to_numpy(dtype=np.float64)
    tr_z = df_eval["uso_80h_trend_z"].to_numpy(dtype=np.float64)
    er20_p = df_eval["er_20"].shift(1).to_numpy(dtype=np.float64)
    chop14_p = df_eval["chop_14"].shift(1).to_numpy(dtype=np.float64)
    coiled = (er20_p < 0.30) | (chop14_p > 50.0)

    wf_configs = [
        ("1d_Q_R4Y", 7, "Q", ROLL_4Y_H1_BARS),
        ("3d_Q_R4Y", 21, "Q", ROLL_4Y_H1_BARS),
        ("1d_M_R4Y", 7, "M", ROLL_4Y_H1_BARS),
        ("3d_M_R4Y", 21, "M", ROLL_4Y_H1_BARS),
    ]
    wf_ic_table: dict[str, Any] = {}
    records: list[dict[str, Any]] = []
    sig_store: dict[str, np.ndarray] = {}
    pred_store: dict[str, np.ndarray] = {}

    for tag, h_bars, freq, max_tr in wf_configs:
        t_wf = time.time()
        wf = _run_purged_wf_predictions(
            df_2013, horizon_bars=h_bars, refit_freq=freq, feat_cols=feat_cols, max_train_bars=max_tr
        )
        wf_ic_table[tag] = {
            "horizon_bars": h_bars,
            "refit_freq": freq,
            "max_train_bars": max_tr,
            "n_features": len(feat_cols) + 2,
            "n_folds": wf["n_folds"],
            "min_embargo_bars_after_label": wf["min_embargo_bars_after_label"],
            "ic_ridge": wf["ic_ridge"],
            "ic_lgbm": wf["ic_lgbm"],
            "ic_ens": wf["ic_ens"],
        }
        print(
            f"  [T2 WF {tag}] folds={wf['n_folds']:3d} embargo>={wf['min_embargo_bars_after_label']}b ({time.time()-t_wf:.1f}s) | "
            f"OOS IC Full/Pre/Post: Ridge={wf['ic_ridge']['ic_full']:+.4f}/{wf['ic_ridge']['ic_pre20']:+.4f}/{wf['ic_ridge']['ic_post20']:+.4f} | "
            f"LGBM={wf['ic_lgbm']['ic_full']:+.4f}/{wf['ic_lgbm']['ic_pre20']:+.4f}/{wf['ic_lgbm']['ic_post20']:+.4f} | "
            f"Ens={wf['ic_ens']['ic_full']:+.4f}/{wf['ic_ens']['ic_pre20']:+.4f}/{wf['ic_ens']['ic_post20']:+.4f}",
            flush=True,
        )

        # Direct directional ML signals
        model_preds = [
            ("Ridge", wf["pred_ridge_eval"], wf["ic_ridge"]),
            ("LGBM", wf["pred_lgbm_eval"], wf["ic_lgbm"]),
            ("Ens", wf["pred_ens_eval"], wf["ic_ens"]),
        ]
        thrs = [0.06, 0.12] if h_bars == 7 else [0.10, 0.20]

        for m_lbl, pred, ic_d in model_preds:
            pred_key = f"T2_{tag}_{m_lbl}"
            pred_store[pred_key] = pred
            for thr in thrs:
                sig = np.zeros(len(df_eval), dtype=np.int8)
                sig[np.isfinite(pred) & (pred > thr) & mon_thu] = 1
                sig[np.isfinite(pred) & (pred < -thr) & mon_thu] = -1
                cname = f"T2_{tag}_{m_lbl}_thr{int(round(thr*100)):02d}"
                res_tr4 = ev.evaluate(sig, sl_atr_mult=2.5, tp_tiers=None, trail_mult=4.0)
                res_tp = ev.evaluate(sig, sl_atr_mult=2.5, tp_tiers=[(1.0, 0.34), (2.0, 0.33), (3.0, 0.33)], trail_mult=4.0)
                sig_store[cname] = sig
                records.append({
                    "name": cname, "family": "T2", "pred_key": pred_key,
                    "params": {"wf_tag": tag, "model": m_lbl, "mode": "pure_ml", "thr": thr},
                    "oos_ic": ic_d, "eval_trail4": res_tr4, "eval_tp123_tr4": res_tp,
                    "rank_score_trail4": _robust_rank_score(res_tr4),
                    "rank_score_tp123_tr4": _robust_rank_score(res_tp),
                })

            # ML-Gated Compression Donchian-24 Breakout
            sig_brk = np.zeros(len(df_eval), dtype=np.int8)
            sig_brk[np.isfinite(donch24_hi) & (c > donch24_hi) & coiled & np.isfinite(pred) & (pred > 0.0) & mon_thu] = 1
            sig_brk[np.isfinite(donch24_lo) & (c < donch24_lo) & coiled & np.isfinite(pred) & (pred < 0.0) & mon_thu] = -1
            bname = f"T2_{tag}_{m_lbl}_CoilBrk24"
            res_tr4 = ev.evaluate(sig_brk, sl_atr_mult=2.5, tp_tiers=None, trail_mult=4.0)
            res_tp = ev.evaluate(sig_brk, sl_atr_mult=2.5, tp_tiers=[(1.0, 0.34), (2.0, 0.33), (3.0, 0.33)], trail_mult=4.0)
            sig_store[bname] = sig_brk
            records.append({
                "name": bname, "family": "T2", "pred_key": pred_key,
                "params": {"wf_tag": tag, "model": m_lbl, "mode": "ml_gated_coil_donch24", "thr": 0.0},
                "oos_ic": ic_d, "eval_trail4": res_tr4, "eval_tp123_tr4": res_tp,
                "rank_score_trail4": _robust_rank_score(res_tr4),
                "rank_score_tp123_tr4": _robust_rank_score(res_tp),
            })

            # ML + Trend Alignment
            thr_m = 0.05 if h_bars == 7 else 0.10
            sig_ta = np.zeros(len(df_eval), dtype=np.int8)
            sig_ta[np.isfinite(pred) & (pred > thr_m) & (tr_z > 0.25) & mon_thu] = 1
            sig_ta[np.isfinite(pred) & (pred < -thr_m) & (tr_z < -0.25) & mon_thu] = -1
            tname = f"T2_{tag}_{m_lbl}_TrendAlign"
            res_tr4 = ev.evaluate(sig_ta, sl_atr_mult=2.5, tp_tiers=None, trail_mult=4.0)
            res_tp = ev.evaluate(sig_ta, sl_atr_mult=2.5, tp_tiers=[(1.0, 0.34), (2.0, 0.33), (3.0, 0.33)], trail_mult=4.0)
            sig_store[tname] = sig_ta
            records.append({
                "name": tname, "family": "T2", "pred_key": pred_key,
                "params": {"wf_tag": tag, "model": m_lbl, "mode": "ml_trend_align", "thr": thr_m},
                "oos_ic": ic_d, "eval_trail4": res_tr4, "eval_tp123_tr4": res_tp,
                "rank_score_trail4": _robust_rank_score(res_tr4),
                "rank_score_tp123_tr4": _robust_rank_score(res_tp),
            })

        # Purged-WF Meta-Labeler signals on Donchian-24 breakouts
        brk_ev = wf["raw_brk_eval"]
        for m_lbl, mpred in [
            ("MetaRidge", wf["meta_ridge_eval"]),
            ("MetaLGBM", wf["meta_lgbm_eval"]),
            ("MetaEns", wf["meta_ens_eval"]),
        ]:
            pred_key = f"T2_{tag}_{m_lbl}"
            pred_store[pred_key] = np.where(brk_ev != 0, brk_ev * np.nan_to_num(mpred, nan=0.0), 0.0)
            for thr in [0.00, 0.05]:
                sig_m = np.where((brk_ev != 0) & np.isfinite(mpred) & (mpred > thr), brk_ev, 0).astype(np.int8)
                mname = f"T2_{tag}_{m_lbl}_thr{int(round(thr*100)):02d}"
                res_tr4 = ev.evaluate(sig_m, sl_atr_mult=2.5, tp_tiers=None, trail_mult=4.0)
                res_tp = ev.evaluate(sig_m, sl_atr_mult=2.5, tp_tiers=[(1.0, 0.34), (2.0, 0.33), (3.0, 0.33)], trail_mult=4.0)
                sig_store[mname] = sig_m
                records.append({
                    "name": mname, "family": "T2", "pred_key": pred_key,
                    "params": {"wf_tag": tag, "model": m_lbl, "mode": "purged_wf_meta_donch24", "thr": thr},
                    "oos_ic": wf["ic_ens"], "eval_trail4": res_tr4, "eval_tp123_tr4": res_tp,
                    "rank_score_trail4": _robust_rank_score(res_tr4),
                    "rank_score_tp123_tr4": _robust_rank_score(res_tp),
                })

    records.sort(key=lambda r: max(r["rank_score_trail4"], r["rank_score_tp123_tr4"]), reverse=True)
    return records, sig_store, pred_store, wf_ic_table


# ---------------------------------------------------------------------------
# Family T3: Overnight-Gap Continuation Swing
# ---------------------------------------------------------------------------

def run_t3_gap_continuation(df_eval: pd.DataFrame, ev: DevEvaluator) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """
    Exploits Phase 4A's 50.7%->54.0% overnight variance & +32%/yr post-2020 overnight drift:
    Signals strictly on morning H1 bar close (`09:00 NY` -> executes `10:00 NY` open, or `10:00 NY` -> `11:00 NY`),
    combining `gap_z`, first-30m hold (`rth_ret`), trend alignment, and sign-stable macro/partial-diff confirmation.
    """
    n = len(df_eval)
    ny_hr = df_eval["ny_hr"].to_numpy(dtype=np.int32)
    ny_wd = df_eval["ny_wd"].to_numpy(dtype=np.int32)
    next_wd = np.empty_like(ny_wd)
    next_wd[:-1] = ny_wd[1:]
    next_wd[-1] = 4
    mon_thu = next_wd < 4

    gap_z = df_eval["gap_z"].to_numpy(dtype=np.float64)
    rth_ret = df_eval["rth_ret"].to_numpy(dtype=np.float64)
    ret_20d_z = df_eval["ret_20d_z"].to_numpy(dtype=np.float64)
    tr_z = df_eval["uso_80h_trend_z"].to_numpy(dtype=np.float64)
    donch_pos = df_eval["donch_24_pos"].to_numpy(dtype=np.float64)
    er20_p = df_eval["er_20"].shift(1).to_numpy(dtype=np.float64)
    chop14_p = df_eval["chop_14"].shift(1).to_numpy(dtype=np.float64)
    coiled = (er20_p < 0.30) | (chop14_p > 50.0)

    dxy_z = np.clip(df_eval["macro_dxy_z20"].fillna(0.0).to_numpy(dtype=np.float64), -3.0, 3.0)
    ovx_pd_c5 = np.clip(df_eval["pd_d_ovx_chg5"].fillna(0.0).to_numpy(dtype=np.float64) / 0.20, -3.0, 3.0)
    uso_xop_z = np.clip(df_eval["uso_xop_z20"].fillna(0.0).to_numpy(dtype=np.float64), -3.0, 3.0)
    cot_pm_z = np.clip(df_eval["cot_pm_z52"].fillna(0.0).to_numpy(dtype=np.float64), -3.0, 3.0)
    macro_core = (-dxy_z - ovx_pd_c5 - uso_xop_z + cot_pm_z) / 4.0

    # Peer agreement: did USO gap without crazy idiosyncratic overshoot vs BNO/UGA/XOP?
    orth_1h_z = df_eval["orth_resid_1h_z"].fillna(0.0).to_numpy(dtype=np.float64)
    peer_confirm_l = orth_1h_z < 2.0   # not a pure idiosyncratic USO spike disconnected from BNO/UGA/XOP
    peer_confirm_s = orth_1h_z > -2.0

    specs = [
        # (name, hr_bar, gap_thr, require_rth_hold, trend_mode, macro_thr, extra_mode)
        ("T3_Gap050_Hold_TrZ03",           9, 0.50, True,  "trz03",  -9.0, "none"),
        ("T3_Gap075_Hold_TrZ03",           9, 0.75, True,  "trz03",  -9.0, "none"),
        ("T3_Gap100_Hold_TrZ03",           9, 1.00, True,  "trz03",  -9.0, "none"),
        ("T3_Gap050_NoHold_TrZ03",         9, 0.50, False, "trz03",  -9.0, "none"),
        ("T3_Gap075_NoHold_TrZ03",         9, 0.75, False, "trz03",  -9.0, "none"),
        ("T3_Gap050_Hold_MacroAlign",      9, 0.50, True,  "trz00",   0.0, "none"),
        ("T3_Gap075_Hold_MacroVeto",       9, 0.75, True,  "trz03", -0.25, "none"),
        ("T3_Gap050_Hold_MacroCore025",    9, 0.50, True,  "none",   0.25, "none"),
        ("T3_Gap075_Hold_DonchExt",        9, 0.75, True,  "trz00",  -9.0, "donch_ext"),
        ("T3_Gap050_Hold_DonchExt_Macro",  9, 0.50, True,  "trz00", -0.25, "donch_ext"),
        ("T3_Gap050_Hold_Coil_TrZ00",      9, 0.50, True,  "trz00",  -9.0, "coiled"),
        ("T3_Gap075_Hold_Coil_MacroVeto",  9, 0.75, True,  "none",  -0.25, "coiled"),
        ("T3_Gap050_Hold_PeerConf_Macro",  9, 0.50, True,  "trz03",  0.00, "peer_conf"),
        ("T3_Gap075_Hr10_Hold_TrZ03",     10, 0.75, True,  "trz03",  -9.0, "none"),
        ("T3_Gap050_Hr10_Hold_MacroAlign",10, 0.50, True,  "trz00",  0.00, "none"),
        ("T3_Gap050_Ret20Align_MacroVeto", 9, 0.50, True,  "ret20", -0.25, "none"),
    ]

    records: list[dict[str, Any]] = []
    sig_store: dict[str, np.ndarray] = {}

    for name, hr_b, g_thr, req_hold, tr_mode, mac_thr, ex_mode in specs:
        hr_m = (ny_hr == hr_b) & mon_thu
        gl = np.isfinite(gap_z) & (gap_z >= g_thr)
        gs = np.isfinite(gap_z) & (gap_z <= -g_thr)

        if req_hold:
            gl = gl & np.isfinite(rth_ret) & (rth_ret > 0.0)
            gs = gs & np.isfinite(rth_ret) & (rth_ret < 0.0)

        if tr_mode == "trz03":
            gl = gl & np.isfinite(tr_z) & (tr_z > 0.30)
            gs = gs & np.isfinite(tr_z) & (tr_z < -0.30)
        elif tr_mode == "trz00":
            gl = gl & np.isfinite(tr_z) & (tr_z > 0.0)
            gs = gs & np.isfinite(tr_z) & (tr_z < 0.0)
        elif tr_mode == "ret20":
            gl = gl & np.isfinite(ret_20d_z) & (ret_20d_z > 0.25)
            gs = gs & np.isfinite(ret_20d_z) & (ret_20d_z < -0.25)

        if mac_thr > -5.0:
            gl = gl & (macro_core >= mac_thr)
            gs = gs & (macro_core <= -mac_thr)

        if ex_mode == "donch_ext":
            gl = gl & np.isfinite(donch_pos) & (donch_pos >= 0.85)
            gs = gs & np.isfinite(donch_pos) & (donch_pos <= 0.15)
        elif ex_mode == "coiled":
            gl = gl & coiled
            gs = gs & coiled
        elif ex_mode == "peer_conf":
            gl = gl & peer_confirm_l
            gs = gs & peer_confirm_s

        sig = np.zeros(n, dtype=np.int8)
        sig[hr_m & gl] = 1
        sig[hr_m & gs] = -1

        res_tr4 = ev.evaluate(sig, sl_atr_mult=2.5, tp_tiers=None, trail_mult=4.0)
        res_tp = ev.evaluate(sig, sl_atr_mult=2.5, tp_tiers=[(1.0, 0.34), (2.0, 0.33), (3.0, 0.33)], trail_mult=4.0)

        sig_store[name] = sig
        records.append({
            "name": name,
            "family": "T3",
            "params": {
                "signal_ny_hr": hr_b, "gap_z_thr": g_thr, "require_rth_hold": req_hold,
                "trend_mode": tr_mode, "macro_thr": mac_thr, "extra_mode": ex_mode,
            },
            "eval_trail4": res_tr4,
            "eval_tp123_tr4": res_tp,
            "rank_score_trail4": _robust_rank_score(res_tr4),
            "rank_score_tp123_tr4": _robust_rank_score(res_tp),
        })

    records.sort(key=lambda r: max(r["rank_score_trail4"], r["rank_score_tp123_tr4"]), reverse=True)
    return records, sig_store


# ---------------------------------------------------------------------------
# Mandatory Target 1 / 2 / 3 Exit Matrix & M5 Sub-Bar Audit
# ---------------------------------------------------------------------------

def run_exit_matrix_on_candidates(
    candidates: list[tuple[str, str, np.ndarray]],
    ev: DevEvaluator,
) -> dict[str, Any]:
    """Evaluates all 12 Target 1/2/3 & Chandelier exit schemes across top T1/T2/T3 signals."""
    matrix_out: dict[str, Any] = {}
    for fam, cname, sig in candidates:
        rows = []
        for ex_name, ex_cfg in EXIT_MATRIX:
            res = ev.evaluate(
                sig,
                sl_atr_mult=2.5,
                tp_tiers=ex_cfg["tp_tiers"],
                trail_mult=ex_cfg["trail_mult"],
            )
            rows.append({
                "exit_name": ex_name,
                "tp_tiers": ex_cfg["tp_tiers"],
                "trail_mult": ex_cfg["trail_mult"],
                "sl_atr_mult": 2.5,
                "breakeven_enabled": False,
                "rank_score": _robust_rank_score(res),
                **res,
            })
        base_tr4 = next(r for r in rows if r["exit_name"] == "trail_4x_pure")
        best_ex = max(rows, key=lambda r: r["rank_score"])
        matrix_out[cname] = {
            "family": fam,
            "candidate_name": cname,
            "best_exit_name": best_ex["exit_name"],
            "best_exit_cfg": {
                "sl_atr_mult": 2.5,
                "tp_tiers": best_ex["tp_tiers"],
                "trail_mult": best_ex["trail_mult"],
                "tp_mode": "r",
                "intraday_flat": False,
                "risk_pct": 0.01,
                "max_notional_frac": 0.50,
                "breakeven_enabled": False,
            },
            "lift_vs_trail4_1x": {
                "delta_net_r": best_ex["full_1x"]["net_r"] - base_tr4["full_1x"]["net_r"],
                "delta_pf": best_ex["full_1x"]["pf"] - base_tr4["full_1x"]["pf"],
                "delta_sharpe": best_ex["full_1x"]["sharpe"] - base_tr4["full_1x"]["sharpe"],
                "delta_max_dd_pct": best_ex["full_1x"]["max_dd_pct"] - base_tr4["full_1x"]["max_dd_pct"],
                "delta_wr_pct": best_ex["full_1x"]["win_rate_pct"] - base_tr4["full_1x"]["win_rate_pct"],
                "delta_post20_net_r": best_ex["post20_1x"]["net_r"] - base_tr4["post20_1x"]["net_r"],
            },
            "lift_vs_trail4_2x": {
                "delta_net_r": best_ex["full_2x"]["net_r"] - base_tr4["full_2x"]["net_r"],
                "delta_pf": best_ex["full_2x"]["pf"] - base_tr4["full_2x"]["pf"],
                "delta_sharpe": best_ex["full_2x"]["sharpe"] - base_tr4["full_2x"]["sharpe"],
                "delta_max_dd_pct": best_ex["full_2x"]["max_dd_pct"] - base_tr4["full_2x"]["max_dd_pct"],
            },
            "all_exits": rows,
        }
    return matrix_out


def main():
    t0 = time.time()
    print("=" * 116, flush=True)
    print("STAGE 2A: USO REGIME 1 TREND FOLLOWING SLEEVE LAB (T1 COMPRESSION BRK | T2 PURGED-WF ML | T3 GAP CONT + TP1/2/3)", flush=True)
    print("STRICT HOLDOUT FIREWALL: time < 2024-07-01 UTC | ZERO BREAKEVEN | 1% RISK | 50% MAX NOTIONAL | FRI 15:45 FLAT", flush=True)
    print("=" * 116, flush=True)

    # 1. Load causally truncated H1 features & references strictly < 2024-07-01 UTC
    h1_full_dev = build_uso_h1_features(DEFAULT_DATA_DIR, end_utc=DEV_END_STR)
    h1_full_dev = h1_full_dev[h1_full_dev["time"] < DEV_CUTOFF_UTC].copy().reset_index(drop=True)
    fri_ref_raw = pd.read_parquet(DEFAULT_DATA_DIR / "uso_fri_1545_ref.parquet")
    fri_ref_dev = fri_ref_raw[fri_ref_raw["ny_date"] <= "2024-06-30"].copy().reset_index(drop=True)
    m5_raw = pd.read_parquet(DEFAULT_DATA_DIR / "USO_M5.parquet")
    m5_raw["time"] = pd.to_datetime(m5_raw["time"], utc=True)
    m5_dev = m5_raw[m5_raw["time"] < DEV_CUTOFF_UTC].sort_values("time").reset_index(drop=True)

    # MANDATORY HOLDOUT FIREWALL ASSERTIONS
    assert len(h1_full_dev) > 0 and bool((h1_full_dev["time"] < DEV_CUTOFF_UTC).all()), "HOLDOUT FIREWALL VIOLATION: H1!"
    assert str(h1_full_dev["ny_date"].max()) <= "2024-06-30", "HOLDOUT FIREWALL VIOLATION: H1 ny_date!"
    assert str(fri_ref_dev["ny_date"].max()) <= "2024-06-30", "HOLDOUT FIREWALL VIOLATION: fri_ref!"
    assert len(m5_dev) > 0 and bool((m5_dev["time"] < DEV_CUTOFF_UTC).all()), "HOLDOUT FIREWALL VIOLATION: M5!"

    df_2013 = h1_full_dev[h1_full_dev["ny_date"] >= FEATURE_START_DATE].copy().reset_index(drop=True)
    p_tr_hmm, p_ch_hmm = _build_expanding_causal_hmm(df_2013)
    df_2013["hmm_P_trend"] = p_tr_hmm
    df_2013["hmm_P_chop"] = p_ch_hmm

    df_eval = df_2013[df_2013["ny_date"] >= EVAL_START_DATE].copy().reset_index(drop=True)
    assert df_eval["time"].max() < DEV_CUTOFF_UTC
    ev = DevEvaluator(df_eval, fri_ref_dev)

    print(
        f"Firewall PASS | Eval H1: {len(df_eval):,} bars ({df_eval['ny_date'].iloc[0]}..{df_eval['ny_date'].iloc[-1]}) "
        f"| M5 Dev Audit: {len(m5_dev):,} bars ({m5_dev['ny_date'].iloc[0]}..{m5_dev['ny_date'].iloc[-1]})",
        flush=True,
    )

    # 2. Run Family T1
    print("\n--- FAMILY T1: COMPRESSION-TO-EXPANSION BREAKOUT + MACRO / PARTIAL-DIFF GATE ---", flush=True)
    t1_recs, t1_sigs = run_t1_compression_breakout(df_eval, ev)
    for r in t1_recs[:8]:
        m1 = r["eval_tp123_tr4"]["full_1x"]
        m2 = r["eval_tp123_tr4"]["full_2x"]
        mp = r["eval_tp123_tr4"]["post20_1x"]
        mpre = r["eval_tp123_tr4"]["pre20_1x"]
        print(
            f"  {r['name']:<34} | Tr={m1['trades']:3d} PF(1x/2x)={m1['pf']:.2f}/{m2['pf']:.2f} "
            f"NetR(1x/2x)={m1['net_r']:+5.1f}/{m2['net_r']:+5.1f} Sh(1x/2x)={m1['sharpe']:+.2f}/{m2['sharpe']:+.2f} "
            f"DD={m1['max_dd_pct']:4.1f}% Pre20R={mpre['net_r']:+5.1f} Post20R={mp['net_r']:+5.1f}",
            flush=True,
        )

    # 3. Run Family T2 (Purged Walk-Forward ML)
    print("\n--- FAMILY T2: PURGED WALK-FORWARD ML SWING (5D/35B EMBARGO, Q & M REFITS) ---", flush=True)
    t2_recs, t2_sigs, t2_preds, wf_ic_table = run_t2_purged_wf_ml(df_2013, df_eval, ev)
    for r in t2_recs[:8]:
        m1 = r["eval_tp123_tr4"]["full_1x"]
        m2 = r["eval_tp123_tr4"]["full_2x"]
        mp = r["eval_tp123_tr4"]["post20_1x"]
        mpre = r["eval_tp123_tr4"]["pre20_1x"]
        print(
            f"  {r['name']:<34} | Tr={m1['trades']:3d} PF(1x/2x)={m1['pf']:.2f}/{m2['pf']:.2f} "
            f"NetR(1x/2x)={m1['net_r']:+5.1f}/{m2['net_r']:+5.1f} Sh(1x/2x)={m1['sharpe']:+.2f}/{m2['sharpe']:+.2f} "
            f"DD={m1['max_dd_pct']:4.1f}% Pre20R={mpre['net_r']:+5.1f} Post20R={mp['net_r']:+5.1f}",
            flush=True,
        )

    # 4. Run Family T3 (Overnight-Gap Continuation)
    print("\n--- FAMILY T3: OVERNIGHT-GAP CONTINUATION SWING ---", flush=True)
    t3_recs, t3_sigs = run_t3_gap_continuation(df_eval, ev)
    for r in t3_recs[:8]:
        m1 = r["eval_tp123_tr4"]["full_1x"]
        m2 = r["eval_tp123_tr4"]["full_2x"]
        mp = r["eval_tp123_tr4"]["post20_1x"]
        mpre = r["eval_tp123_tr4"]["pre20_1x"]
        print(
            f"  {r['name']:<34} | Tr={m1['trades']:3d} PF(1x/2x)={m1['pf']:.2f}/{m2['pf']:.2f} "
            f"NetR(1x/2x)={m1['net_r']:+5.1f}/{m2['net_r']:+5.1f} Sh(1x/2x)={m1['sharpe']:+.2f}/{m2['sharpe']:+.2f} "
            f"DD={m1['max_dd_pct']:4.1f}% Pre20R={mpre['net_r']:+5.1f} Post20R={mp['net_r']:+5.1f}",
            flush=True,
        )

    # 5. Select top 2 candidates per family (6 total) for full 12-scheme Target 1/2/3 Exit Matrix!
    top_t1_names = [r["name"] for r in t1_recs[:2]]
    top_t2_names = [r["name"] for r in t2_recs[:2]]
    top_t3_names = [r["name"] for r in t3_recs[:2]]
    exit_cands: list[tuple[str, str, np.ndarray]] = (
        [("T1", nm, t1_sigs[nm]) for nm in top_t1_names]
        + [("T2", nm, t2_sigs[nm]) for nm in top_t2_names]
        + [("T3", nm, t3_sigs[nm]) for nm in top_t3_names]
    )

    print("\n--- MANDATORY TARGET 1/2/3 EXIT MATRIX (ZERO BREAKEVEN, 12 EXITS x TOP 6 CANDIDATES) ---", flush=True)
    exit_matrix_res = run_exit_matrix_on_candidates(exit_cands, ev)
    for fam, cname, _ in exit_cands:
        em = exit_matrix_res[cname]
        base = next(x for x in em["all_exits"] if x["exit_name"] == "trail_4x_pure")
        best = next(x for x in em["all_exits"] if x["exit_name"] == em["best_exit_name"])
        print(
            f"  [{fam}] {cname:<32} | Trail4: PF={base['full_1x']['pf']:.2f}/{base['full_2x']['pf']:.2f} "
            f"R={base['full_1x']['net_r']:+5.1f}/{base['full_2x']['net_r']:+5.1f} Sh={base['full_1x']['sharpe']:+.2f} DD={base['full_1x']['max_dd_pct']:4.1f}% "
            f"-> Best ({best['exit_name']}): PF={best['full_1x']['pf']:.2f}/{best['full_2x']['pf']:.2f} "
            f"R={best['full_1x']['net_r']:+5.1f}/{best['full_2x']['net_r']:+5.1f} Sh={best['full_1x']['sharpe']:+.2f} "
            f"DD={best['full_1x']['max_dd_pct']:4.1f}% MeanWk={best['full_1x']['mean_wk_pct']:+.3f}% Post20R={best['post20_1x']['net_r']:+5.1f}",
            flush=True,
        )

    # Pick final best champion from each family (T1, T2, T3) after exit optimization
    best_t1_name = max(top_t1_names, key=lambda nm: max(x["rank_score"] for x in exit_matrix_res[nm]["all_exits"]))
    best_t2_name = max(top_t2_names, key=lambda nm: max(x["rank_score"] for x in exit_matrix_res[nm]["all_exits"]))
    best_t3_name = max(top_t3_names, key=lambda nm: max(x["rank_score"] for x in exit_matrix_res[nm]["all_exits"]))

    champions = [
        ("sig_t1", "T1", best_t1_name, t1_sigs[best_t1_name]),
        ("sig_t2", "T2", best_t2_name, t2_sigs[best_t2_name]),
        ("sig_t3", "T3", best_t3_name, t3_sigs[best_t3_name]),
    ]

    # 6. Independent USO_M5 Sub-Bar Audit (2022-04..2024-06 Dev slice) on ALL 3 Family Champions (covers Top 2+!)
    print("\n--- INDEPENDENT USO_M5 SUB-BAR VERIFICATION (2022-04..2024-06 DEV SLICE) ---", flush=True)
    m5_audits: dict[str, Any] = {}
    for sig_col, fam, cname, sig_arr in champions:
        cfg = exit_matrix_res[cname]["best_exit_cfg"]
        sim_h1 = ev.run_full_sim(
            sig_arr,
            sl_atr_mult=cfg["sl_atr_mult"],
            tp_tiers=cfg["tp_tiers"],
            trail_mult=cfg["trail_mult"],
            cost_mult=1.0,
        )
        ver = verify_trades_on_sub_bars(sim_h1["trades_df"], m5_dev, cost_bps_rt=5.0)
        s = ver["summary"]
        m5_audits[cname] = {
            "family": fam,
            "exit_name": exit_matrix_res[cname]["best_exit_name"],
            "summary": s,
        }
        print(
            f"  [{fam}] {cname:<32} ({exit_matrix_res[cname]['best_exit_name']:<20}) | Covered={s['covered_trades']:3d} "
            f"| H1 NetR={s['parent_net_r']:+5.2f} -> M5 NetR={s['net_r']:+5.2f} (diff={s['diff_net_r']:+.3f}R) "
            f"| H1 PF={s['parent_pf']:.2f} -> M5 PF={s['pf']:.2f} | ReasonMatch={s['pct_reason_match']:5.1f}%",
            flush=True,
        )

    # 7. Save Top 3 Dev H1 Signals Parquet for Phase 4C Blender
    best_t2_rec = next(r for r in t2_recs if r["name"] == best_t2_name)
    best_t2_raw_pred = t2_preds[best_t2_rec["pred_key"]]

    sig_df = pd.DataFrame({
        "time": df_eval["time"],
        "ny_date": df_eval["ny_date"],
        "close": df_eval["close"].astype(np.float64),
        "atr14": df_eval["atr14"].astype(np.float64),
        "er_20": df_eval["er_20"].astype(np.float64),
        "chop_14": df_eval["chop_14"].astype(np.float64),
        "adx_14": df_eval["adx_14"].astype(np.float64),
        "hmm_P_trend": df_eval["hmm_P_trend"].astype(np.float64),
        "hmm_P_chop": df_eval["hmm_P_chop"].astype(np.float64),
        "sig_t1": t1_sigs[best_t1_name].astype(np.int8),
        "sig_t2": t2_sigs[best_t2_name].astype(np.int8),
        "sig_t3": t3_sigs[best_t3_name].astype(np.int8),
        "sig_t2_raw_pred": best_t2_raw_pred.astype(np.float64),
    })
    assert bool((sig_df["time"] < DEV_CUTOFF_UTC).all()), "Holdout leak in output parquet!"
    sig_df.to_parquet(OUT_PARQUET, index=False)

    # Build top3_blender_configs for Phase 4C blender
    top3_blender_configs = {}
    for sig_col, fam, cname, _ in champions:
        em = exit_matrix_res[cname]
        best_ex = next(x for x in em["all_exits"] if x["exit_name"] == em["best_exit_name"])
        src_rec = next(r for r in (t1_recs + t2_recs + t3_recs) if r["name"] == cname)
        top3_blender_configs[sig_col] = {
            "family": fam,
            "candidate_name": cname,
            "signal_col": sig_col,
            "signal_params": src_rec["params"],
            "best_exit_name": em["best_exit_name"],
            "sim_config": em["best_exit_cfg"],
            "metrics_1x": best_ex["full_1x"],
            "metrics_2x": best_ex["full_2x"],
            "metrics_pre20_1x": best_ex["pre20_1x"],
            "metrics_post20_1x": best_ex["post20_1x"],
            "metrics_post20_2x": best_ex["post20_2x"],
            "m5_audit": m5_audits[cname]["summary"],
        }

    # Global leaderboard sorted by robust rank score across all 3 champions + exit matrix
    overall_leaderboard = sorted(
        [
            {
                "family": v["family"],
                "candidate_name": v["candidate_name"],
                "signal_col": k,
                "best_exit_name": v["best_exit_name"],
                "full_1x": v["metrics_1x"],
                "full_2x": v["metrics_2x"],
                "pre20_1x": v["metrics_pre20_1x"],
                "post20_1x": v["metrics_post20_1x"],
                "post20_2x": v["metrics_post20_2x"],
                "lift_vs_trail4_1x": exit_matrix_res[v["candidate_name"]]["lift_vs_trail4_1x"],
                "lift_vs_trail4_2x": exit_matrix_res[v["candidate_name"]]["lift_vs_trail4_2x"],
                "m5_audit": v["m5_audit"],
            }
            for k, v in top3_blender_configs.items()
        ],
        key=lambda x: x["full_2x"]["sharpe"],
        reverse=True,
    )

    payload = {
        "firewall": {
            "holdout_sealed_from_utc": DEV_CUTOFF_UTC.isoformat(),
            "eval_span": f"{df_eval['ny_date'].iloc[0]}..{df_eval['ny_date'].iloc[-1]}",
            "eval_bars": int(len(df_eval)),
            "verified_max_h1_time_utc": df_eval["time"].max().isoformat(),
            "verified_max_m5_time_utc": m5_dev["time"].max().isoformat(),
            "purge_embargo_h1_bars": PURGE_EMBARGO_H1_BARS,
            "breakeven_enabled": False,
        },
        "overall_champion_leaderboard": overall_leaderboard,
        "top3_blender_configs": top3_blender_configs,
        "t1_compression_breakout_leaderboard": t1_recs,
        "t2_purged_wf_ic_summary": wf_ic_table,
        "t2_purged_wf_ml_leaderboard": t2_recs,
        "t3_gap_continuation_leaderboard": t3_recs,
        "tp123_exit_matrix": exit_matrix_res,
        "m5_sub_bar_audits": m5_audits,
    }

    clean_payload = _sanitize_json(payload)
    json_text = json.dumps(clean_payload, indent=2, allow_nan=False)
    OUT_JSON.write_text(json_text, encoding="utf-8")

    print(
        f"\nSaved {OUT_JSON} ({len(json_text):,} bytes, allow_nan=False) & {OUT_PARQUET} ({len(sig_df):,} rows) "
        f"in {time.time() - t0:.1f}s.",
        flush=True,
    )


if __name__ == "__main__":
    main()
