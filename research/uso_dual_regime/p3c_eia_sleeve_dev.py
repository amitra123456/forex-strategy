r"""
Phase 4B (Module 3): Weekly EIA Crude Inventory Shock Engine (M15 & M5)
=======================================================================
Develops, validates, and audits the Weekly EIA Crude Inventory Shock sleeve
(`Wed 10:30 NY` regular + `Thu 11:00 NY` federal/NYSE holiday-shifted) strictly
inside the Development window (`2013-01-24 .. 2024-06-30`).

CRITICAL ARCHITECTURAL & GOVERNANCE RULES:
  1. Sealed Holdout Firewall: `2024-07-01 .. 2026-11-25` is STRICTLY SEALED.
     All inputs are loaded with `end_utc="2024-06-30 23:59:59+00:00"` and filtered
     to `time < pd.Timestamp("2024-07-01", tz="UTC")` with immediate assertions.
  2. Breakeven Protection is PERMANENTLY DISABLED (never move SL to entry).
  3. Intraday flat by `15:45 America/New_York` (`intraday_flat=True`),
     `risk_pct=0.01`, `max_notional_frac=0.50`, evaluated at BOTH `1x` (5 bps RT)
     and `2x` (10 bps RT) costs across Full Dev (`2013-2024-06`), Pre-2020 Dev
     (`2013-2020-04`), WF OOS Dev (`2017-2024-06`), and Post-2020 Dev (`2020-05-2024-06`).
  4. Purged Walk-Forward ML (E3) enforces a MANDATORY `>= 5`-day purge embargo
     between training max timestamp and test min timestamp, plus strictly
     fold-internal median imputation and StandardScaler fitting.
  5. Mandatory Target 1, 2, 3 (`TP1/TP2/TP3`) partial scaling & Chandelier trail
     experimentation (always zero breakeven) and independent `USO_M5` sub-bar
     verification (`2022-04..2024-06` Dev slice).

Outputs:
  - `data/uso_dual_regime/p3c_eia_dev_results.json`
  - `data/uso_dual_regime/p3c_top_signals_dev.parquet`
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
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.uso_dual_regime.uso_features import (
    DEFAULT_DATA_DIR,
    build_uso_h1_features,
    build_uso_m15_features,
)
from research.uso_dual_regime.uso_sim_core import (
    USOMarketData,
    prepare_uso_market_data,
    simulate_uso,
    verify_trades_on_sub_bars,
)

# ---------------------------------------------------------------------------
# Constants & Holdout Firewall
# ---------------------------------------------------------------------------
DEV_CUTOFF_UTC = pd.Timestamp("2024-07-01", tz="UTC")
DEV_END_STR = "2024-06-30 23:59:59+00:00"
PRE20_END_DATE = "2020-04-30"
POST20_START_DATE = "2020-05-01"
WF_START_DATE = "2017-01-01"

RISK_PCT = 0.01
MAX_NOTIONAL_FRAC = 0.50
INIT_EQUITY = 100000.0
DEFAULT_SL_ATR_MULT = 2.5
PURGE_EMBARGO_DAYS = 5

OUT_JSON = DEFAULT_DATA_DIR / "p3c_eia_dev_results.json"
OUT_PARQUET = DEFAULT_DATA_DIR / "p3c_top_signals_dev.parquet"

# Core parsimonious causal feature sets for E3 Purged Walk-Forward ML
E3_DIR_CORE_FEATURES = [
    "eia_15m_ret_z",
    "signed_vol_pressure",
    "bno_15m_z",
    "uga_15m_z",
    "eia_uso_minus_xop_z",
    "pre_eia_vwap_dist",
    "or_width_atr",
    "h1_ret_20d_z",
    "uso_xop_z20",
    "macro_dxy_z20",
    "ovx_minus_rv20_z20",
    "cot_pm_z52",
]

E3_CONT_CORE_FEATURES = [
    "abs_eia_z",
    "rel_vol_vs_eia52",
    "rng_vs_eia52",
    "eia_bno_agree",
    "eia_uga_agree",
    "eia_xop_agree",
    "sgn_x_ret20d",
    "sgn_x_uso_xop",
    "sgn_x_dxy",
    "or_width_atr",
    "h1_er_20",
    "ovx_minus_rv20_z20",
]

# Mandatory Target 1, 2, 3 exit battery (ALWAYS ZERO BREAKEVEN)
TP_EXIT_BATTERY: List[Tuple[str, Optional[List[Tuple[Optional[float], float]]], Optional[float]]] = [
    ("eod_1545_only", None, None),
    ("trail_2.5x", None, 2.5),
    ("trail_3.0x", None, 3.0),
    ("single_tp_1.0R", [(1.0, 1.0)], None),
    ("single_tp_1.5R", [(1.5, 1.0)], None),
    ("single_tp_2.0R", [(2.0, 1.0)], None),
    ("tp3_0.5_1.0_1.5", [(0.5, 0.34), (1.0, 0.33), (1.5, 0.33)], None),
    ("tp3_0.75_1.5_2.5", [(0.75, 0.34), (1.5, 0.33), (2.5, 0.33)], None),
    ("tp3_1.0_2.0_3.0", [(1.0, 0.34), (2.0, 0.33), (3.0, 0.33)], None),
    ("hyb_0.75_1.5_eod", [(0.75, 0.50), (1.5, 0.25), (None, 0.25)], None),
    ("hyb_0.75_1.5_tr2.5", [(0.75, 0.50), (1.5, 0.25), (None, 0.25)], 2.5),
    ("hyb_0.75_1.5_tr3.0", [(0.75, 0.50), (1.5, 0.25), (None, 0.25)], 3.0),
    ("hyb_1.0_2.0_tr2.5", [(1.0, 0.34), (2.0, 0.33), (None, 0.33)], 2.5),
]


# ---------------------------------------------------------------------------
# JSON Sanitization & Utilities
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


# ---------------------------------------------------------------------------
# Causal M15 EIA Feature Enrichment (Reusable by Phase 4C & Phase 5)
# ---------------------------------------------------------------------------
def enrich_m15_eia_features(
    data_dir: Path | str = DEFAULT_DATA_DIR,
    end_utc: str | pd.Timestamp | None = DEV_END_STR,
) -> pd.DataFrame:
    """
    Loads `USO_M15` features via `build_uso_m15_features` and causally enriches
    with completed H1 macro/COT/regime columns (`H1.time + 1h <= M15.time`) plus
    strictly causal EIA shock/cross-asset/trailing-52-event normalization features.
    """
    data_path = Path(data_dir)
    m15 = build_uso_m15_features(data_path, end_utc=end_utc)
    h1_end = (pd.Timestamp(end_utc) - pd.Timedelta(hours=1)) if end_utc is not None else None
    h1 = build_uso_h1_features(data_path, end_utc=h1_end)

    m15 = m15.sort_values("time").reset_index(drop=True)
    h1 = h1.sort_values("time").reset_index(drop=True)

    # Causally merge additional completed H1 macro, COT, cross-asset, and regime columns
    h1_extra_cols = [
        c
        for c in [
            "macro_dxy_z20",
            "macro_vix_z5",
            "macro_ovx_z20",
            "macro_ovx_z5",
            "macro_roll_yield_20d",
            "ovx_minus_rv20_z20",
            "cot_pm_z52",
            "cot_pm_chg4w",
            "cot_mm_chg4w",
            "uso_xop_z20",
            "bno_uso_z20",
            "uga_uso_z20",
            "pd_d_ovx_chg5",
            "pd_d_dxy",
            "xint_crack_cot",
            "gap_z",
        ]
        if c in h1.columns and c not in m15.columns
    ]
    if h1_extra_cols:
        h1_ctx = h1[["time"] + h1_extra_cols].copy()
        h1_ctx["_h1_avail"] = h1_ctx["time"] + pd.Timedelta(hours=1)
        h1_ctx = h1_ctx.drop(columns=["time"]).sort_values("_h1_avail")
        m15 = pd.merge_asof(m15, h1_ctx, left_on="time", right_on="_h1_avail", direction="backward")
        valid_h1 = m15["_h1_avail"].notna()
        assert bool((m15.loc[valid_h1, "_h1_avail"] <= m15.loc[valid_h1, "time"]).all()), (
            "Causal H1->M15 enrichment lookahead violation!"
        )
        m15.drop(columns=["_h1_avail"], inplace=True)

    # Strictly causal M15 bar geometry & cross-asset shock differentials
    atr14 = m15["atr14_m15"].astype(np.float64)
    bar_rng = np.maximum(m15["high"].astype(np.float64) - m15["low"].astype(np.float64), 1e-9)
    m15["n_agree"] = (
        m15["eia_bno_agree"].fillna(0.0)
        + m15["eia_uga_agree"].fillna(0.0)
        + m15["eia_xop_agree"].fillna(0.0)
    )
    m15["r_bar_atr"] = (m15["close"] - m15["open"]) / (atr14 + 1e-9)
    m15["rng_bar_atr"] = (m15["high"] - m15["low"]) / (atr14 + 1e-9)
    m15["pre_eia_atr14"] = atr14.shift(1)
    m15["pre_eia_vwap_dist"] = m15["vwap_dist_atr"].shift(1)
    m15["shock_vs_pre_atr"] = (m15["close"] - m15["open"]) / (m15["pre_eia_atr14"] + 1e-9)
    m15["rng_vs_pre_atr"] = (m15["high"] - m15["low"]) / (m15["pre_eia_atr14"] + 1e-9)
    m15["eia_body_ratio"] = (m15["close"] - m15["open"]) / bar_rng

    # 30-minute confirmation features (strictly causal at 10:45 NY / 11:15 NY bar close)
    m15["ret_30m"] = np.log(np.maximum(m15["close"], 1e-9) / np.maximum(m15["open"].shift(1), 1e-9))
    m15["prev_r1_uso"] = m15["r1_uso"].shift(1)
    m15["prev_bno_agree"] = m15["eia_bno_agree"].shift(1)
    m15["prev_uga_agree"] = m15["eia_uga_agree"].shift(1)
    m15["prev_n_agree"] = m15["n_agree"].shift(1)
    m15["prev_rng_bar_atr"] = m15["rng_bar_atr"].shift(1)

    # Trailing 20-day M15 rolling vol-normalized cross-asset shocks (strictly causal)
    for sym in ["bno", "uga", "xop"]:
        col = f"r1_{sym}_m15"
        sd = m15[col].rolling(26 * 20, min_periods=26 * 4).std()
        m15[f"{sym}_15m_z"] = m15[col] / (sd + 1e-9)
    m15["eia_uso_minus_bno_z"] = m15["eia_15m_ret_z"] - m15["bno_15m_z"]
    m15["eia_uso_minus_uga_z"] = m15["eia_15m_ret_z"] - m15["uga_15m_z"]
    m15["eia_uso_minus_xop_z"] = m15["eia_15m_ret_z"] - m15["xop_15m_z"]

    # Strictly causal trailing-52-EIA-event median normalization (shifted by 1 prior EIA event -> zero self-inclusion!)
    is_rel = (m15["is_eia_day"] == 1) & (m15["mins_since_eia"] >= 0.0) & (m15["mins_since_eia"] < 15.0)
    rel_idx = m15.index[is_rel].tolist()
    rv_rel = m15.loc[rel_idx, "rel_vol_m15"].astype(np.float64)
    rg_rel = m15.loc[rel_idx, "rng_bar_atr"].astype(np.float64)
    med_rv_52 = rv_rel.shift(1).rolling(52, min_periods=8).median()
    med_rg_52 = rg_rel.shift(1).rolling(52, min_periods=8).median()

    m15["rel_vol_vs_eia52"] = np.nan
    m15["rng_vs_eia52"] = np.nan
    m15.loc[rel_idx, "rel_vol_vs_eia52"] = (rv_rel / (med_rv_52 + 1e-9)).to_numpy()
    m15.loc[rel_idx, "rng_vs_eia52"] = (rg_rel / (med_rg_52 + 1e-9)).to_numpy()
    m15["prev_rel_vol_vs_eia52"] = m15["rel_vol_vs_eia52"].shift(1)
    m15["prev_rng_vs_eia52"] = m15["rng_vs_eia52"].shift(1)

    return m15


def verify_enrichment_causality(m15_dev: pd.DataFrame) -> Dict[str, Any]:
    """
    Truncates raw data to `2023-06-30 23:59:59 UTC` and asserts exact bit-for-bit
    causality (`max|diff| < 1e-9`) on the last June-2023 EIA release bar across
    all enriched feature columns vs the full Dev `2024-06-30` build.
    """
    trunc_end = "2023-06-30 23:59:59+00:00"
    m15_trunc = enrich_m15_eia_features(DEFAULT_DATA_DIR, end_utc=trunc_end)
    m15_trunc = m15_trunc[m15_trunc["time"] < pd.Timestamp("2023-07-01", tz="UTC")].reset_index(drop=True)

    rel_t = m15_trunc[
        (m15_trunc["is_eia_day"] == 1)
        & (m15_trunc["mins_since_eia"] >= 0.0)
        & (m15_trunc["mins_since_eia"] < 15.0)
    ]
    assert len(rel_t) > 0, "No EIA release bars in causality truncation check!"
    check_ts = rel_t["time"].iloc[-1]
    row_trunc = m15_trunc[m15_trunc["time"] == check_ts].iloc[0]
    row_full = m15_dev[m15_dev["time"] == check_ts].iloc[0]

    check_cols = [
        "eia_15m_ret_z",
        "eia_bno_agree",
        "eia_uga_agree",
        "eia_xop_agree",
        "n_agree",
        "rel_vol_vs_eia52",
        "rng_vs_eia52",
        "bno_15m_z",
        "uga_15m_z",
        "xop_15m_z",
        "eia_uso_minus_bno_z",
        "eia_uso_minus_xop_z",
        "pre_eia_vwap_dist",
        "or_width_atr",
        "h1_er_20",
        "h1_chop_14",
        "h1_ret_20d_z",
        "uso_xop_z20",
        "macro_dxy_z20",
        "ovx_minus_rv20_z20",
        "cot_pm_z52",
    ]
    max_diff = 0.0
    worst_col = ""
    for col in check_cols:
        v1 = float(row_trunc[col])
        v2 = float(row_full[col])
        if math.isfinite(v1) and math.isfinite(v2):
            d = abs(v1 - v2)
            if d > max_diff:
                max_diff = d
                worst_col = col
        else:
            assert (not math.isfinite(v1)) and (not math.isfinite(v2)), f"NaN mismatch on {col}"

    assert max_diff < 1e-9, f"Enriched EIA feature causality leak on {worst_col}: max|diff|={max_diff:.3e}"
    return {
        "check_bar_utc": check_ts.isoformat(),
        "cols_checked": len(check_cols),
        "max_abs_diff": float(max_diff),
        "worst_col": worst_col,
        "pass": True,
    }


# ---------------------------------------------------------------------------
# Simulation Evaluation Harness (Zero Breakeven, Intraday Flat 15:45 NY)
# ---------------------------------------------------------------------------
class EvalContext:
    def __init__(self, m15_dev: pd.DataFrame) -> None:
        self.m15_dev = m15_dev
        self.pre_mask = (m15_dev["ny_date"] <= PRE20_END_DATE).to_numpy()
        self.post_mask = (m15_dev["ny_date"] >= POST20_START_DATE).to_numpy()
        self.wf_mask = (m15_dev["ny_date"] >= WF_START_DATE).to_numpy()
        self.wf_pre_mask = (
            (m15_dev["ny_date"] >= WF_START_DATE) & (m15_dev["ny_date"] <= PRE20_END_DATE)
        ).to_numpy()

        self.md_full = prepare_uso_market_data(m15_dev, timeframe="M15", atr_col="atr14_m15")
        self.md_pre = prepare_uso_market_data(
            m15_dev.loc[self.pre_mask].reset_index(drop=True), timeframe="M15", atr_col="atr14_m15"
        )
        self.md_post = prepare_uso_market_data(
            m15_dev.loc[self.post_mask].reset_index(drop=True), timeframe="M15", atr_col="atr14_m15"
        )
        self.md_wf = prepare_uso_market_data(
            m15_dev.loc[self.wf_mask].reset_index(drop=True), timeframe="M15", atr_col="atr14_m15"
        )
        self.md_wf_pre = prepare_uso_market_data(
            m15_dev.loc[self.wf_pre_mask].reset_index(drop=True), timeframe="M15", atr_col="atr14_m15"
        )


def _run_one_sim(
    md: USOMarketData,
    sig: np.ndarray,
    *,
    sl_atr_mult: float = DEFAULT_SL_ATR_MULT,
    tp_tiers: Optional[Sequence[Tuple[Optional[float], float]]] = None,
    trail_mult: Optional[float] = None,
    cost_mult: float = 1.0,
) -> Dict[str, Any]:
    res = simulate_uso(
        md,
        sig,
        sl_atr_mult=sl_atr_mult,
        tp_tiers=tp_tiers,
        trail_mult=trail_mult,
        intraday_flat=True,
        risk_pct=RISK_PCT,
        max_notional_frac=MAX_NOTIONAL_FRAC,
        init_equity=INIT_EQUITY,
        cost_mult=cost_mult,
    )
    assert res["reconcile_diff"] < 1e-5, f"Ledger reconcile diff too large: {res['reconcile_diff']}"
    assert res["config"]["breakeven_enabled"] is False, "Breakeven must remain permanently disabled!"
    tdf = res["trades_df"]
    if not tdf.empty and (trail_mult is None or trail_mult <= 0.0):
        max_sl_shift = float((tdf["sl_px"] - tdf["final_sl_px"]).abs().max())
        assert max_sl_shift < 1e-9, f"Unexpected SL move without trailing stop: {max_sl_shift}"
    return res


def _compact_metrics(sim_res: Dict[str, Any]) -> Dict[str, Any]:
    m = sim_res["metrics"]
    return {
        "trades": int(m["trades"]),
        "win_rate_pct": float(m["win_rate_pct"]),
        "pf": float(m["pf"]),
        "net_r": float(m["net_r"]),
        "net_budget_r": float(m["net_budget_r"]),
        "total_ret_pct": float(m["total_ret_pct"]),
        "cagr_pct": float(m["cagr_pct"]),
        "mean_wk_pct": float(m["mean_wk_pct"]),
        "median_wk_pct": float(m["median_wk_pct"]),
        "pct_pos_weeks": float(m["pct_pos_weeks"]),
        "worst_week_pct": float(m["worst_week_pct"]),
        "sharpe": float(m["sharpe"]),
        "calmar": float(m["calmar"]),
        "max_dd_pct": float(m["max_dd_pct"]),
        "avg_actual_risk_pct": float(m["avg_actual_risk_pct"]),
        "avg_hold_bars": float(m["avg_hold_bars"]),
        "n_weeks": int(m["n_weeks"]),
        "tp1_hit_rate_pct": float(m["tp1_hit_rate_pct"]),
        "tp2_hit_rate_pct": float(m["tp2_hit_rate_pct"]),
        "tp3_hit_rate_pct": float(m["tp3_hit_rate_pct"]),
        "reconcile_diff": float(sim_res["reconcile_diff"]),
    }


def evaluate_signal_full(
    ctx: EvalContext,
    sig: np.ndarray,
    *,
    sl_atr_mult: float = DEFAULT_SL_ATR_MULT,
    tp_tiers: Optional[Sequence[Tuple[Optional[float], float]]] = None,
    trail_mult: Optional[float] = None,
    wf_oos_only: bool = False,
) -> Dict[str, Any]:
    """
    Evaluates a Dev M15 signal series at BOTH 1x (5bps RT) and 2x (10bps RT) costs
    across Full Dev (or WF OOS Dev 2017..2024-06), Pre-2020 Dev, and Post-2020 Dev.
    """
    s = np.asarray(sig, dtype=np.int8)
    kw = dict(sl_atr_mult=sl_atr_mult, tp_tiers=tp_tiers, trail_mult=trail_mult)

    if wf_oos_only:
        sim_main_1x = _run_one_sim(ctx.md_wf, s[ctx.wf_mask], cost_mult=1.0, **kw)
        sim_main_2x = _run_one_sim(ctx.md_wf, s[ctx.wf_mask], cost_mult=2.0, **kw)
        sim_pre_1x = _run_one_sim(ctx.md_wf_pre, s[ctx.wf_pre_mask], cost_mult=1.0, **kw)
        sim_pre_2x = _run_one_sim(ctx.md_wf_pre, s[ctx.wf_pre_mask], cost_mult=2.0, **kw)
        sim_full_incl_warmup_1x = _run_one_sim(ctx.md_full, s, cost_mult=1.0, **kw)
        sim_full_incl_warmup_2x = _run_one_sim(ctx.md_full, s, cost_mult=2.0, **kw)
        primary_span = "2017-01-01..2024-06-28 (Purged WF OOS)"
    else:
        sim_main_1x = _run_one_sim(ctx.md_full, s, cost_mult=1.0, **kw)
        sim_main_2x = _run_one_sim(ctx.md_full, s, cost_mult=2.0, **kw)
        sim_pre_1x = _run_one_sim(ctx.md_pre, s[ctx.pre_mask], cost_mult=1.0, **kw)
        sim_pre_2x = _run_one_sim(ctx.md_pre, s[ctx.pre_mask], cost_mult=2.0, **kw)
        sim_full_incl_warmup_1x = None
        sim_full_incl_warmup_2x = None
        primary_span = "2013-01-24..2024-06-28 (Full Dev)"

    sim_post_1x = _run_one_sim(ctx.md_post, s[ctx.post_mask], cost_mult=1.0, **kw)
    sim_post_2x = _run_one_sim(ctx.md_post, s[ctx.post_mask], cost_mult=2.0, **kw)

    tdf_1x = sim_main_1x["trades_df"]
    yearly_r: Dict[str, float] = {}
    pos_years = 0
    if not tdf_1x.empty:
        yr_grp = tdf_1x.assign(yr=tdf_1x["entry_ny_date"].str[:4]).groupby("yr")["r_mult"].sum()
        yearly_r = {str(k): float(v) for k, v in yr_grp.items()}
        pos_years = sum(1 for v in yearly_r.values() if v > 0.0)

    out: Dict[str, Any] = {
        "eval_span": primary_span,
        "sl_atr_mult": float(sl_atr_mult),
        "tp_tiers": None if tp_tiers is None else [[m, float(w)] for m, w in tp_tiers],
        "trail_mult": None if trail_mult is None else float(trail_mult),
        "breakeven_enabled": False,
        "intraday_flat": True,
        "dev_1x": _compact_metrics(sim_main_1x),
        "dev_2x": _compact_metrics(sim_main_2x),
        "pre_2020_1x": _compact_metrics(sim_pre_1x),
        "pre_2020_2x": _compact_metrics(sim_pre_2x),
        "post_2020_1x": _compact_metrics(sim_post_1x),
        "post_2020_2x": _compact_metrics(sim_post_2x),
        "yearly_r_1x": yearly_r,
        "positive_years": int(pos_years),
        "total_years": int(len(yearly_r)),
    }
    if wf_oos_only and sim_full_incl_warmup_1x is not None and sim_full_incl_warmup_2x is not None:
        out["full_dev_incl_warmup_1x"] = _compact_metrics(sim_full_incl_warmup_1x)
        out["full_dev_incl_warmup_2x"] = _compact_metrics(sim_full_incl_warmup_2x)
    return out


# ---------------------------------------------------------------------------
# Hypothesis E1: Post-EIA 15m & 30m Impulse Continuation
# ---------------------------------------------------------------------------
def build_e1_signals(m15: pd.DataFrame) -> Dict[str, np.ndarray]:
    is_rel = ((m15["is_eia_day"] == 1) & (m15["mins_since_eia"] >= 0.0) & (m15["mins_since_eia"] < 15.0)).to_numpy()
    is_30m = ((m15["is_eia_day"] == 1) & (m15["mins_since_eia"] >= 15.0) & (m15["mins_since_eia"] < 30.0)).to_numpy()

    sgn15 = np.sign(m15["r1_uso"].fillna(0.0).to_numpy()).astype(np.int8)
    sgn30 = np.sign(m15["ret_30m"].fillna(0.0).to_numpy()).astype(np.int8)
    sgn_1st = np.sign(m15["prev_r1_uso"].fillna(0.0).to_numpy()).astype(np.int8)

    abs_z = m15["eia_15m_ret_z"].abs().fillna(0.0).to_numpy()
    bno_ag = (m15["eia_bno_agree"] == 1).to_numpy()
    uga_ag = (m15["eia_uga_agree"] == 1).to_numpy()
    xop_ag = (m15["eia_xop_agree"] == 1).to_numpy()
    nag = m15["n_agree"].fillna(0.0).to_numpy()
    rv52 = m15["rel_vol_vs_eia52"].fillna(0.0).to_numpy()
    rng52 = m15["rng_vs_eia52"].fillna(0.0).to_numpy()
    prev_rv52 = m15["prev_rel_vol_vs_eia52"].fillna(0.0).to_numpy()
    prev_rng52 = m15["prev_rng_vs_eia52"].fillna(0.0).to_numpy()
    prev_bno = (m15["prev_bno_agree"].fillna(0.0).to_numpy() == 1)

    h1_er = m15["h1_er_20"].fillna(0.25).to_numpy()
    h1_chop = m15["h1_chop_14"].fillna(45.0).to_numpy()
    ovx = m15["macro_ovx_level"].fillna(35.0).to_numpy()
    dxy_z = m15["macro_dxy_z20"].fillna(0.0).to_numpy()
    cot_pm = m15["cot_pm_z52"].fillna(0.0).to_numpy()
    ret20 = m15["h1_ret_20d_z"].fillna(0.0).to_numpy()
    uso_xop_z = m15["uso_xop_z20"].fillna(0.0).to_numpy()

    pullback_holds = (sgn_1st != 0) & (sgn15 == -sgn_1st) & (sgn30 == sgn_1st)
    same_2bars = (sgn_1st != 0) & (sgn15 == sgn_1st)
    full_reversal = (sgn_1st != 0) & (sgn15 == -sgn_1st) & (sgn30 == sgn15)

    return {
        # Baseline & |eia_15m_ret_z| thresholds
        "E1_all_15m_cont": (is_rel * sgn15).astype(np.int8),
        "E1_abs_z_ge_0.75": ((is_rel & (abs_z >= 0.75)) * sgn15).astype(np.int8),
        "E1_abs_z_ge_1.0": ((is_rel & (abs_z >= 1.0)) * sgn15).astype(np.int8),
        "E1_abs_z_ge_1.5": ((is_rel & (abs_z >= 1.5)) * sgn15).astype(np.int8),
        "E1_abs_z_ge_2.0": ((is_rel & (abs_z >= 2.0)) * sgn15).astype(np.int8),
        # Cross-asset confirmation
        "E1_bno_agree": ((is_rel & bno_ag) * sgn15).astype(np.int8),
        "E1_uga_agree": ((is_rel & uga_ag) * sgn15).astype(np.int8),
        "E1_xop_agree": ((is_rel & xop_ag) * sgn15).astype(np.int8),
        "E1_all3_agree": ((is_rel & (nag == 3)) * sgn15).astype(np.int8),
        "E1_n_agree_ge_2": ((is_rel & (nag >= 2)) * sgn15).astype(np.int8),
        "E1_bno_and_uga": ((is_rel & bno_ag & uga_ag) * sgn15).astype(np.int8),
        "E1_z_ge_1.0_all3": ((is_rel & (abs_z >= 1.0) & (nag == 3)) * sgn15).astype(np.int8),
        # Macro & Regime gates on Brent-confirmed impulse
        "E1_bno_h1_er_gt_0.30": ((is_rel & bno_ag & (h1_er > 0.30)) * sgn15).astype(np.int8),
        "E1_bno_h1_chop_lt_50": ((is_rel & bno_ag & (h1_chop < 50.0)) * sgn15).astype(np.int8),
        "E1_bno_ovx_lt_50": ((is_rel & bno_ag & (ovx < 50.0)) * sgn15).astype(np.int8),
        "E1_bno_dxy_align": ((is_rel & bno_ag & ((sgn15 * dxy_z) < 0.5)) * sgn15).astype(np.int8),
        "E1_bno_cot_pm_align": ((is_rel & bno_ag & ((sgn15 * cot_pm) > -1.0)) * sgn15).astype(np.int8),
        "E1_bno_counter_ret20d": ((is_rel & bno_ag & ((sgn15 * ret20) < 0.5)) * sgn15).astype(np.int8),
        "E1_bno_uso_xop_align": ((is_rel & bno_ag & ((sgn15 * uso_xop_z) < 0.5)) * sgn15).astype(np.int8),
        # Stationary causal trailing-52-EIA surge engines
        "E1_rv52_ge_0.9_bno": ((is_rel & bno_ag & (rv52 >= 0.9)) * sgn15).astype(np.int8),
        "E1_rv52_ge_1.0_bno": ((is_rel & bno_ag & (rv52 >= 1.0)) * sgn15).astype(np.int8),
        "E1_rv52_ge_1.1_bno": ((is_rel & bno_ag & (rv52 >= 1.1)) * sgn15).astype(np.int8),
        "E1_rv52_ge_1.0_n_ge_2": ((is_rel & (nag >= 2) & (rv52 >= 1.0)) * sgn15).astype(np.int8),
        "E1_rv52_ge_1.0_bno_uga": ((is_rel & bno_ag & uga_ag & (rv52 >= 1.0)) * sgn15).astype(np.int8),
        "E1_bno_ctr20d_rng52_ge_0.9": (
            (is_rel & bno_ag & ((sgn15 * ret20) < 0.5) & (rng52 >= 0.9)) * sgn15
        ).astype(np.int8),
        # 30-minute confirmation (11:00 NY / 11:30 NY shifted Thu entry)
        "E1_30m_all_cont": (is_30m * sgn30).astype(np.int8),
        "E1_30m_same_2bars": ((is_30m & same_2bars) * sgn30).astype(np.int8),
        "E1_30m_pullback_holds": ((is_30m & pullback_holds) * sgn30).astype(np.int8),
        "E1_30m_full_reversal": ((is_30m & full_reversal) * sgn30).astype(np.int8),
        "E1_30m_prev_bno": ((is_30m & prev_bno) * sgn30).astype(np.int8),
        "E1_30m_rng52_ge_1.0": ((is_30m & (prev_rng52 >= 1.0)) * sgn30).astype(np.int8),
        "E1_30m_rv52_ge_1.0": ((is_30m & (prev_rv52 >= 1.0)) * sgn30).astype(np.int8),
    }


# ---------------------------------------------------------------------------
# Hypothesis E2: Post-EIA Overreaction & Cross-Asset Divergence (Fade vs Cont)
# ---------------------------------------------------------------------------
def build_e2_signals(m15: pd.DataFrame) -> Dict[str, np.ndarray]:
    is_rel = ((m15["is_eia_day"] == 1) & (m15["mins_since_eia"] >= 0.0) & (m15["mins_since_eia"] < 15.0)).to_numpy()
    sgn15 = np.sign(m15["r1_uso"].fillna(0.0).to_numpy()).astype(np.int8)

    r_atr = m15["r_bar_atr"].abs().fillna(0.0).to_numpy()
    pre_r_atr = m15["shock_vs_pre_atr"].abs().fillna(0.0).to_numpy()
    rng_atr = m15["rng_bar_atr"].fillna(0.0).to_numpy()
    bno_ag = (m15["eia_bno_agree"] == 1).to_numpy()
    nag = m15["n_agree"].fillna(0.0).to_numpy()
    h1_er = m15["h1_er_20"].fillna(0.25).to_numpy()
    h1_chop = m15["h1_chop_14"].fillna(45.0).to_numpy()
    is_chop = (h1_er < 0.25) | (h1_chop > 55.0)
    uso_bno_diff = m15["eia_uso_minus_bno_z"].fillna(0.0).to_numpy()
    diff_sgn = np.sign(uso_bno_diff).astype(np.int8)

    return {
        "E2_ext_body_ge_2.0_FADE": ((is_rel & (r_atr >= 2.0)) * (-sgn15)).astype(np.int8),
        "E2_ext_body_ge_2.0_CONT": ((is_rel & (r_atr >= 2.0)) * sgn15).astype(np.int8),
        "E2_ext_body_ge_2.5_FADE": ((is_rel & (r_atr >= 2.5)) * (-sgn15)).astype(np.int8),
        "E2_ext_body_ge_2.5_CONT": ((is_rel & (r_atr >= 2.5)) * sgn15).astype(np.int8),
        "E2_ext_preATR_ge_2.0_FADE": ((is_rel & (pre_r_atr >= 2.0)) * (-sgn15)).astype(np.int8),
        "E2_ext_preATR_ge_2.0_CONT": ((is_rel & (pre_r_atr >= 2.0)) * sgn15).astype(np.int8),
        "E2_ext_preATR_ge_2.5_FADE": ((is_rel & (pre_r_atr >= 2.5)) * (-sgn15)).astype(np.int8),
        "E2_ext_preATR_ge_2.5_CONT": ((is_rel & (pre_r_atr >= 2.5)) * sgn15).astype(np.int8),
        "E2_ext_rng_ge_3.0_FADE": ((is_rel & (rng_atr >= 3.0)) * (-sgn15)).astype(np.int8),
        "E2_ext_rng_ge_3.0_CONT": ((is_rel & (rng_atr >= 3.0)) * sgn15).astype(np.int8),
        "E2_bno_disagree_FADE": ((is_rel & (~bno_ag)) * (-sgn15)).astype(np.int8),
        "E2_bno_disagree_CONT": ((is_rel & (~bno_ag)) * sgn15).astype(np.int8),
        "E2_div_le1_FADE": ((is_rel & (nag <= 1)) * (-sgn15)).astype(np.int8),
        "E2_div_le1_CONT": ((is_rel & (nag <= 1)) * sgn15).astype(np.int8),
        "E2_div_and_chop_FADE": ((is_rel & (nag <= 1) & is_chop) * (-sgn15)).astype(np.int8),
        "E2_div_and_chop_CONT": ((is_rel & (nag <= 1) & is_chop) * sgn15).astype(np.int8),
        "E2_bno_CONT_plus_div_FADE": np.where(is_rel, np.where(bno_ag, sgn15, -sgn15), 0).astype(np.int8),
        "E2_uso_minus_bno_z_ge_1.0_FADE": ((is_rel & (np.abs(uso_bno_diff) >= 1.0)) * (-diff_sgn)).astype(np.int8),
        "E2_uso_minus_bno_z_ge_1.0_CONT": ((is_rel & (np.abs(uso_bno_diff) >= 1.0)) * diff_sgn).astype(np.int8),
    }


# ---------------------------------------------------------------------------
# Hypothesis E3: Purged Walk-Forward EIA Event ML (Expanding & Rolling 4Y)
# ---------------------------------------------------------------------------
def build_eia_event_table(m15: pd.DataFrame) -> pd.DataFrame:
    """
    Constructs the weekly EIA release event table (one row per release bar `mins_since_eia == 0`)
    with strictly tradable forward targets (`10:45 -> 15:45 NY` EOD and `10:45 -> +2h`)
    and strictly causal sign-aligned continuation features.
    """
    eod_open_1545: Dict[str, float] = {}
    for d, g in m15.groupby("ny_date", sort=False):
        b1545 = g[g["ny_hr"] * 60 + g["ny_min"] >= 945]
        eod_open_1545[str(d)] = float(b1545.iloc[0]["open"]) if len(b1545) > 0 else float(g.iloc[-1]["close"])

    is_rel = (m15["is_eia_day"] == 1) & (m15["mins_since_eia"] >= 0.0) & (m15["mins_since_eia"] < 15.0)
    rel_idx = m15.index[is_rel].tolist()
    n_m15 = len(m15)

    ev = m15.iloc[rel_idx].copy()
    ev["m15_idx"] = rel_idx

    next_ops: List[float] = []
    c_2h: List[float] = []
    for i in rel_idx:
        d_str = str(m15.iloc[i]["ny_date"])
        if i + 1 < n_m15 and str(m15.iloc[i + 1]["ny_date"]) == d_str:
            next_ops.append(float(m15.iloc[i + 1]["open"]))
            j = min(i + 8, n_m15 - 1)
            if str(m15.iloc[j]["ny_date"]) == d_str:
                c_2h.append(float(m15.iloc[j]["close"]))
            else:
                c_2h.append(eod_open_1545[d_str])
        else:
            next_ops.append(float("nan"))
            c_2h.append(float("nan"))

    ev["entry_op"] = next_ops
    ev["exit_px_1545"] = [eod_open_1545[str(d)] for d in ev["ny_date"]]
    ev["close_2h"] = c_2h

    atr14 = ev["atr14_m15"].astype(np.float64)
    ev["y_eod_atr"] = (ev["exit_px_1545"] - ev["entry_op"]) / (atr14 + 1e-9)
    ev["y_2h_atr"] = (ev["close_2h"] - ev["entry_op"]) / (atr14 + 1e-9)
    ev["sgn"] = np.sign(ev["r1_uso"].fillna(0.0).astype(np.float64))
    ev["y_cont_eod_atr"] = ev["sgn"] * ev["y_eod_atr"]
    ev["y_cont_2h_atr"] = ev["sgn"] * ev["y_2h_atr"]

    # Sign-aligned continuation features (all strictly causal at release bar close)
    ev["abs_eia_z"] = ev["eia_15m_ret_z"].abs()
    ev["sgn_x_ret20d"] = ev["sgn"] * ev["h1_ret_20d_z"]
    ev["sgn_x_uso_xop"] = ev["sgn"] * ev["uso_xop_z20"]
    ev["sgn_x_dxy"] = ev["sgn"] * ev["macro_dxy_z20"]

    ev = ev.dropna(subset=["y_eod_atr", "y_2h_atr"]).reset_index(drop=True)
    return ev


def run_purged_wf_eia_model(
    ev: pd.DataFrame,
    feat_cols: Sequence[str],
    target_col: str,
    *,
    mode: str = "cont",
    window_mode: str = "expanding",
    model_type: str = "logreg",
    param: float = 0.10,
    wf_start_utc: str = "2017-01-01",
    wf_end_utc: str = "2024-07-01",
    embargo_days: int = PURGE_EMBARGO_DAYS,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Quarterly Purged Walk-Forward EIA event model with MANDATORY `>= 5`-day purge embargo
    and strictly fold-internal median imputation + StandardScaler.
    """
    assert embargo_days >= 5, f"Purge embargo must be >= 5 days, got {embargo_days}"
    preds = np.full(len(ev), np.nan, dtype=np.float64)
    times = pd.to_datetime(ev["time"], utc=True)
    fold_starts = pd.date_range(wf_start_utc, wf_end_utc, freq="QS", tz="UTC")
    embargo = pd.Timedelta(days=int(embargo_days))
    roll_win = pd.Timedelta(days=4 * 365 + 1)

    n_folds = 0
    min_embargo_observed_days = float("inf")
    fold_coefs: List[np.ndarray] = []

    for k in range(len(fold_starts) - 1):
        t0, t1 = fold_starts[k], fold_starts[k + 1]
        te_mask = (times >= t0) & (times < t1)
        if not te_mask.any():
            continue
        te_first = times[te_mask].min()
        tr_lim = te_first - embargo
        if window_mode == "expanding":
            tr_mask = times <= tr_lim
        elif window_mode == "rolling":
            tr_mask = (times <= tr_lim) & (times >= te_first - roll_win)
        else:
            raise ValueError(f"Unsupported window_mode: {window_mode}")

        if mode == "cont":
            tr_mask = tr_mask & (ev["sgn"] != 0.0)

        assert tr_mask.sum() >= 60, f"Insufficient training events ({tr_mask.sum()}) in fold {t0}"
        tr_max_t = times[tr_mask].max()
        gap_days = float((te_first - tr_max_t).total_seconds() / 86400.0)
        assert gap_days >= float(embargo_days) - 1e-9, (
            f"Purge embargo violated in fold {t0}: gap={gap_days:.2f}d < {embargo_days}d"
        )
        min_embargo_observed_days = min(min_embargo_observed_days, gap_days)

        # Strictly fold-internal imputation & standardization (ZERO leakage!)
        imp = SimpleImputer(strategy="median")
        scl = StandardScaler()
        X_tr = scl.fit_transform(imp.fit_transform(ev.loc[tr_mask, list(feat_cols)].to_numpy(dtype=np.float64)))
        X_te = scl.transform(imp.transform(ev.loc[te_mask, list(feat_cols)].to_numpy(dtype=np.float64)))

        y_raw = ev.loc[tr_mask, target_col].to_numpy(dtype=np.float64)
        y_clip = np.clip(y_raw, -4.0, 4.0)
        y_bin = (y_raw > 0.0).astype(int)

        if model_type == "ridge":
            mdl = Ridge(alpha=float(param))
            mdl.fit(X_tr, y_clip)
            p = mdl.predict(X_te)
            fold_coefs.append(np.asarray(mdl.coef_, dtype=np.float64))
        elif model_type == "logreg":
            mdl = LogisticRegression(C=float(param), max_iter=500, random_state=42)
            mdl.fit(X_tr, y_bin)
            p = mdl.predict_proba(X_te)[:, 1] - 0.5
            fold_coefs.append(np.asarray(mdl.coef_[0], dtype=np.float64))
        elif model_type == "lgbm_reg":
            mdl = lgb.LGBMRegressor(
                max_depth=2,
                num_leaves=4,
                min_child_samples=45,
                reg_lambda=float(param),
                learning_rate=0.02,
                n_estimators=60,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                random_state=42,
                verbose=-1,
                n_jobs=1,
            )
            mdl.fit(X_tr, y_clip)
            p = mdl.predict(X_te)
        elif model_type == "lgbm_clf":
            mdl = lgb.LGBMClassifier(
                max_depth=2,
                num_leaves=4,
                min_child_samples=45,
                reg_lambda=float(param),
                learning_rate=0.02,
                n_estimators=60,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                random_state=42,
                verbose=-1,
                n_jobs=1,
            )
            mdl.fit(X_tr, y_bin)
            p = mdl.predict_proba(X_te)[:, 1] - 0.5
        else:
            raise ValueError(f"Unsupported model_type: {model_type}")

        preds[te_mask.to_numpy()] = p
        n_folds += 1

    coef_summary: Dict[str, Dict[str, float]] = {}
    if fold_coefs:
        cmat = np.vstack(fold_coefs)
        for j, col in enumerate(feat_cols):
            coef_summary[col] = {
                "mean": float(np.mean(cmat[:, j])),
                "std": float(np.std(cmat[:, j], ddof=1)) if len(fold_coefs) > 1 else 0.0,
                "min": float(np.min(cmat[:, j])),
                "max": float(np.max(cmat[:, j])),
                "sign_consistent_all_folds": bool(
                    (np.all(cmat[:, j] > 0.0)) or (np.all(cmat[:, j] < 0.0))
                ),
            }

    meta = {
        "n_folds": int(n_folds),
        "n_oos_events": int(np.isfinite(preds).sum()),
        "window_mode": window_mode,
        "model_type": model_type,
        "param": float(param),
        "target_col": target_col,
        "mode": mode,
        "embargo_days_required": int(embargo_days),
        "min_embargo_observed_days": float(min_embargo_observed_days),
        "fold_internal_standardization": True,
        "coef_stability": coef_summary,
    }
    return preds, meta


def preds_to_m15_signal(
    n_m15: int,
    ev: pd.DataFrame,
    preds: np.ndarray,
    *,
    mode: str = "cont",
    thr: float = 0.0,
    allow_flip: bool = False,
) -> np.ndarray:
    sig = np.zeros(n_m15, dtype=np.int8)
    m15_idxs = ev["m15_idx"].to_numpy(dtype=np.int64)
    sgns = ev["sgn"].to_numpy(dtype=np.int8)
    for i in range(len(preds)):
        p = float(preds[i])
        if not math.isfinite(p):
            continue
        mi = int(m15_idxs[i])
        if mode == "dir":
            if p > thr:
                sig[mi] = 1
            elif p < -thr:
                sig[mi] = -1
        else:
            s0 = int(sgns[i])
            if s0 == 0:
                continue
            if p > thr:
                sig[mi] = s0
            elif allow_flip and p < -thr:
                sig[mi] = -s0
    return sig


# ---------------------------------------------------------------------------
# M5 Post-2022 Dev Microstructure Timing Diagnostic (5m / 10m / 15m / 30m)
# ---------------------------------------------------------------------------
def run_m5_timing_diagnostic(m5_dev: pd.DataFrame) -> Dict[str, Any]:
    """
    Evaluates intraday entry confirmation timing (5m / 10m / 15m / 30m post-EIA)
    directly on `USO_M5` + `BNO_M5` across the available M5 Dev slice (`2022-03-31..2024-06-28`).
    """
    df = m5_dev.copy().sort_values("time").reset_index(drop=True)
    eia = pd.read_parquet(DEFAULT_DATA_DIR / "eia_calendar_2013_2026.parquet")
    eia["release_utc"] = pd.to_datetime(eia["release_utc"], utc=True)
    eia = eia[eia["release_utc"] < DEV_CUTOFF_UTC]
    eia_sub = eia[["ny_date", "release_utc"]].drop_duplicates("ny_date", keep="last")
    df = df.merge(eia_sub, on="ny_date", how="left")
    df["is_eia_day"] = df["release_utc"].notna().astype(np.int8)
    df["mins_since_eia"] = (df["time"] - df["release_utc"]).dt.total_seconds() / 60.0

    bno5 = pd.read_parquet(DEFAULT_DATA_DIR / "BNO_M5.parquet")
    bno5["time"] = pd.to_datetime(bno5["time"], utc=True)
    bno5 = bno5[bno5["time"] < DEV_CUTOFF_UTC].sort_values("time")[["time", "close"]].rename(
        columns={"close": "bno_c"}
    )
    assert bno5["time"].max() < DEV_CUTOFF_UTC, "Holdout leak in BNO_M5!"
    df = pd.merge_asof(df, bno5, on="time", direction="backward")

    tr5 = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - df["close"].shift(1)).abs(),
            (df["low"] - df["close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    # 42 M5 bars == 14 M15 bars (~3.5 hours); sl_atr_mult=4.5x M5 ATR42 ~= 2.5x M15 ATR14
    df["atr42_m5"] = tr5.rolling(42, min_periods=14).mean()
    md5 = prepare_uso_market_data(df, timeframe="M5", atr_col="atr42_m5")

    out: Dict[str, Any] = {
        "m5_dev_span": f"{df['ny_date'].iloc[0]}..{df['ny_date'].iloc[-1]}",
        "n_eia_days_m5_dev": int(df.loc[df["mins_since_eia"] == 0.0, "ny_date"].nunique()),
        "sl_atr42_m5_mult": 4.5,
        "note": "Post-2022 M5 slice only (~2.25Y Dev); reported strictly as intraday timing diagnostic.",
        "variants": {},
    }
    for off, lbl in [
        (0, "m5_5m_1035_entry"),
        (5, "m5_10m_1040_entry"),
        (10, "m5_15m_1045_entry"),
        (25, "m5_30m_1100_entry"),
    ]:
        k = off // 5 + 1
        mask = (df["is_eia_day"] == 1) & (df["mins_since_eia"] >= off - 0.1) & (df["mins_since_eia"] <= off + 0.1)
        cum_ret = (
            np.log(np.maximum(df["close"], 1e-9) / np.maximum(df["open"].shift(k - 1), 1e-9))
            if k > 1
            else np.log(np.maximum(df["close"], 1e-9) / np.maximum(df["close"].shift(1), 1e-9))
        )
        cum_bno = np.log(np.maximum(df["bno_c"], 1e-9) / np.maximum(df["bno_c"].shift(k), 1e-9))
        s_all = np.where(mask, np.sign(cum_ret.fillna(0.0)), 0).astype(np.int8)
        s_bno = np.where(
            mask & (np.sign(cum_ret.fillna(0.0)) == np.sign(cum_bno.fillna(0.0))),
            np.sign(cum_ret.fillna(0.0)),
            0,
        ).astype(np.int8)

        for tag, sg in [("all", s_all), ("bno_agree", s_bno)]:
            r1 = _run_one_sim(md5, sg, sl_atr_mult=4.5, cost_mult=1.0)
            r2 = _run_one_sim(md5, sg, sl_atr_mult=4.5, cost_mult=2.0)
            out["variants"][f"{lbl}_{tag}"] = {
                "dev_1x": _compact_metrics(r1),
                "dev_2x": _compact_metrics(r2),
            }
    return out


# ---------------------------------------------------------------------------
# Main Research & Validation Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.time()
    print("=" * 116, flush=True)
    print("PHASE 4B (MODULE 3): WEEKLY EIA CRUDE INVENTORY SHOCK ENGINE (M15 & M5) -- STRICTLY DEV <= 2024-06-30", flush=True)
    print("PERMANENT RULES: ZERO BREAKEVEN | INTRADAY FLAT 15:45 NY | RISK=1.0% | NOTIONAL<=50% | 1x & 2x COSTS", flush=True)
    print("=" * 116, flush=True)

    # 1. Load Dev M15 & M5 strictly under Sealed Holdout Firewall
    m15_dev = enrich_m15_eia_features(DEFAULT_DATA_DIR, end_utc=DEV_END_STR)
    m15_dev = m15_dev[m15_dev["time"] < DEV_CUTOFF_UTC].copy().reset_index(drop=True)

    m5_dev = pd.read_parquet(DEFAULT_DATA_DIR / "USO_M5.parquet")
    m5_dev["time"] = pd.to_datetime(m5_dev["time"], utc=True)
    m5_dev = m5_dev[m5_dev["time"] < DEV_CUTOFF_UTC].sort_values("time").reset_index(drop=True)

    # MANDATORY HOLDOUT FIREWALL ASSERTIONS (TOP OF PIPELINE)
    assert len(m15_dev) > 0 and m15_dev["time"].max() < DEV_CUTOFF_UTC, "HOLDOUT FIREWALL VIOLATION: M15!"
    assert str(m15_dev["ny_date"].max()) <= "2024-06-30", "HOLDOUT FIREWALL VIOLATION: M15 ny_date!"
    assert len(m5_dev) > 0 and m5_dev["time"].max() < DEV_CUTOFF_UTC, "HOLDOUT FIREWALL VIOLATION: M5!"
    assert str(m5_dev["ny_date"].max()) <= "2024-06-30", "HOLDOUT FIREWALL VIOLATION: M5 ny_date!"

    causality_audit = verify_enrichment_causality(m15_dev)
    ctx = EvalContext(m15_dev)
    print(
        f"Firewall PASS | M15 Dev: {len(m15_dev):,} bars ({m15_dev['ny_date'].iloc[0]}..{m15_dev['ny_date'].iloc[-1]}) "
        f"| M5 Dev: {len(m5_dev):,} bars ({m5_dev['ny_date'].iloc[0]}..{m5_dev['ny_date'].iloc[-1]}) "
        f"| Causality max|diff|={causality_audit['max_abs_diff']:.2e}",
        flush=True,
    )

    # 2. Hypothesis E1: Post-EIA 15m & 30m Impulse Continuation
    print("\n--- HYPOTHESIS E1: POST-EIA 15m & 30m IMPULSE CONTINUATION (SL=2.5x ATR14_m15, EOD 15:45 NY) ---", flush=True)
    e1_sigs = build_e1_signals(m15_dev)
    e1_results: Dict[str, Any] = {}
    for name, sg in e1_sigs.items():
        ev_res = evaluate_signal_full(ctx, sg, sl_atr_mult=DEFAULT_SL_ATR_MULT, wf_oos_only=False)
        e1_results[name] = ev_res
        d1, d2, p1, p2 = ev_res["dev_1x"], ev_res["dev_2x"], ev_res["post_2020_1x"], ev_res["post_2020_2x"]
        pr1 = ev_res["pre_2020_1x"]
        print(
            f"  {name:<28} | Tr={d1['trades']:3d} WR={d1['win_rate_pct']:4.1f}% "
            f"| 1x: PF={d1['pf']:4.2f} R={d1['net_r']:+5.1f} Sh={d1['sharpe']:+5.2f} DD={d1['max_dd_pct']:4.1f}% "
            f"| 2x: PF={d2['pf']:4.2f} R={d2['net_r']:+5.1f} "
            f"| PreR={pr1['net_r']:+5.1f} | Post(1x/2x): PF={p1['pf']:4.2f}/{p2['pf']:4.2f} R={p1['net_r']:+5.1f}/{p2['net_r']:+5.1f}",
            flush=True,
        )

    # 3. Hypothesis E2: Post-EIA Overreaction & Divergence (Fade vs Continuation)
    print("\n--- HYPOTHESIS E2: POST-EIA OVERREACTION & DIVERGENCE (FADE vs CONTINUATION, SL=2.5x, EOD) ---", flush=True)
    e2_sigs = build_e2_signals(m15_dev)
    e2_results: Dict[str, Any] = {}
    for name, sg in e2_sigs.items():
        ev_res = evaluate_signal_full(ctx, sg, sl_atr_mult=DEFAULT_SL_ATR_MULT, wf_oos_only=False)
        e2_results[name] = ev_res
        d1, d2, p1, p2 = ev_res["dev_1x"], ev_res["dev_2x"], ev_res["post_2020_1x"], ev_res["post_2020_2x"]
        pr1 = ev_res["pre_2020_1x"]
        print(
            f"  {name:<32} | Tr={d1['trades']:3d} WR={d1['win_rate_pct']:4.1f}% "
            f"| 1x: PF={d1['pf']:4.2f} R={d1['net_r']:+5.1f} Sh={d1['sharpe']:+5.2f} DD={d1['max_dd_pct']:4.1f}% "
            f"| 2x: PF={d2['pf']:4.2f} R={d2['net_r']:+5.1f} "
            f"| PreR={pr1['net_r']:+5.1f} | Post(1x/2x): PF={p1['pf']:4.2f}/{p2['pf']:4.2f} R={p1['net_r']:+5.1f}/{p2['net_r']:+5.1f}",
            flush=True,
        )

    # 4. Hypothesis E3: Purged Walk-Forward EIA Event ML (Expanding & Rolling 4Y, >=5d Embargo)
    print("\n--- HYPOTHESIS E3: PURGED WALK-FORWARD EIA EVENT ML (2017..2024-06 OOS, >=5d PURGE EMBARGO) ---", flush=True)
    ev_tbl = build_eia_event_table(m15_dev)
    e3_specs = [
        # Expanding 4Y — Directional EOD & 2h
        ("E3_dir_exp_ridge200_eod", E3_DIR_CORE_FEATURES, "y_eod_atr", "dir", "expanding", "ridge", 200.0, False),
        ("E3_dir_exp_ridge200_2h", E3_DIR_CORE_FEATURES, "y_2h_atr", "dir", "expanding", "ridge", 200.0, False),
        ("E3_dir_exp_logreg005_eod", E3_DIR_CORE_FEATURES, "y_eod_atr", "dir", "expanding", "logreg", 0.05, False),
        ("E3_dir_exp_lgbm_eod", E3_DIR_CORE_FEATURES, "y_eod_atr", "dir", "expanding", "lgbm_reg", 50.0, False),
        # Expanding 4Y — Continuation Meta-Model (EOD & 2h, Gate & Flip)
        ("E3_cont_exp_ridge200_eod_flip", E3_CONT_CORE_FEATURES, "y_cont_eod_atr", "cont", "expanding", "ridge", 200.0, True),
        ("E3_cont_exp_ridge200_eod_gate", E3_CONT_CORE_FEATURES, "y_cont_eod_atr", "cont", "expanding", "ridge", 200.0, False),
        ("E3_cont_exp_logreg002_2h_flip", E3_CONT_CORE_FEATURES, "y_cont_2h_atr", "cont", "expanding", "logreg", 0.02, True),
        ("E3_cont_exp_logreg005_2h_flip", E3_CONT_CORE_FEATURES, "y_cont_2h_atr", "cont", "expanding", "logreg", 0.05, True),
        ("E3_cont_exp_logreg010_2h_flip", E3_CONT_CORE_FEATURES, "y_cont_2h_atr", "cont", "expanding", "logreg", 0.10, True),
        ("E3_cont_exp_logreg010_2h_gate", E3_CONT_CORE_FEATURES, "y_cont_2h_atr", "cont", "expanding", "logreg", 0.10, False),
        ("E3_cont_exp_logreg025_2h_flip", E3_CONT_CORE_FEATURES, "y_cont_2h_atr", "cont", "expanding", "logreg", 0.25, True),
        ("E3_cont_exp_lgbm_2h_flip", E3_CONT_CORE_FEATURES, "y_cont_2h_atr", "cont", "expanding", "lgbm_reg", 50.0, True),
        ("E3_cont_exp_lgbm_eod_gate", E3_CONT_CORE_FEATURES, "y_cont_eod_atr", "cont", "expanding", "lgbm_reg", 50.0, False),
        # Rolling 4Y comparisons (mandatory per spec)
        ("E3_dir_rol4y_ridge200_eod", E3_DIR_CORE_FEATURES, "y_eod_atr", "dir", "rolling", "ridge", 200.0, False),
        ("E3_dir_rol4y_lgbm_eod", E3_DIR_CORE_FEATURES, "y_eod_atr", "dir", "rolling", "lgbm_reg", 50.0, False),
        ("E3_cont_rol4y_logreg010_2h_flip", E3_CONT_CORE_FEATURES, "y_cont_2h_atr", "cont", "rolling", "logreg", 0.10, True),
        ("E3_cont_rol4y_lgbm_2h_flip", E3_CONT_CORE_FEATURES, "y_cont_2h_atr", "cont", "rolling", "lgbm_reg", 50.0, True),
    ]

    e3_results: Dict[str, Any] = {}
    e3_signals: Dict[str, np.ndarray] = {}
    e3_preds_cache: Dict[str, np.ndarray] = {}

    for name, fcols, tgt, mode, win, mtype, pval, allow_flip in e3_specs:
        preds, wf_meta = run_purged_wf_eia_model(
            ev_tbl, fcols, tgt, mode=mode, window_mode=win, model_type=mtype, param=pval
        )
        sg = preds_to_m15_signal(len(m15_dev), ev_tbl, preds, mode=mode, thr=0.0, allow_flip=allow_flip)
        e3_signals[name] = sg
        e3_preds_cache[name] = preds
        ev_res = evaluate_signal_full(ctx, sg, sl_atr_mult=DEFAULT_SL_ATR_MULT, wf_oos_only=True)
        ev_res["wf_meta"] = wf_meta
        e3_results[name] = ev_res
        d1, d2, p1, p2 = ev_res["dev_1x"], ev_res["dev_2x"], ev_res["post_2020_1x"], ev_res["post_2020_2x"]
        pr1 = ev_res["pre_2020_1x"]
        print(
            f"  {name:<32} | Tr={d1['trades']:3d} WR={d1['win_rate_pct']:4.1f}% "
            f"| OOS1x: PF={d1['pf']:4.2f} R={d1['net_r']:+5.1f} Sh={d1['sharpe']:+5.2f} DD={d1['max_dd_pct']:4.1f}% "
            f"| 2x: PF={d2['pf']:4.2f} R={d2['net_r']:+5.1f} "
            f"| 17-20R={pr1['net_r']:+5.1f} | Post(1x/2x): PF={p1['pf']:4.2f}/{p2['pf']:4.2f} R={p1['net_r']:+5.1f}/{p2['net_r']:+5.1f}",
            flush=True,
        )

    # Also build causal Expanding 4Y LogReg+LGBM Continuation Ensemble (fixed prior scale, zero OOS peek)
    ens_p = 0.5 * (e3_preds_cache["E3_cont_exp_logreg010_2h_flip"] / 0.08) + 0.5 * (
        e3_preds_cache["E3_cont_exp_lgbm_2h_flip"] / 0.20
    )
    sg_ens = preds_to_m15_signal(len(m15_dev), ev_tbl, ens_p, mode="cont", thr=0.0, allow_flip=True)
    e3_signals["E3_cont_exp_ens_logreg_lgbm_flip"] = sg_ens
    ev_ens = evaluate_signal_full(ctx, sg_ens, sl_atr_mult=DEFAULT_SL_ATR_MULT, wf_oos_only=True)
    ev_ens["wf_meta"] = {
        "n_folds": e3_results["E3_cont_exp_logreg010_2h_flip"]["wf_meta"]["n_folds"],
        "n_oos_events": int(np.isfinite(ens_p).sum()),
        "window_mode": "expanding",
        "model_type": "ensemble_logreg010_lgbm50",
        "embargo_days_required": PURGE_EMBARGO_DAYS,
        "min_embargo_observed_days": e3_results["E3_cont_exp_logreg010_2h_flip"]["wf_meta"]["min_embargo_observed_days"],
        "fold_internal_standardization": True,
    }
    e3_results["E3_cont_exp_ens_logreg_lgbm_flip"] = ev_ens
    d1, d2, p1, p2 = ev_ens["dev_1x"], ev_ens["dev_2x"], ev_ens["post_2020_1x"], ev_ens["post_2020_2x"]
    print(
        f"  {'E3_cont_exp_ens_logreg_lgbm_flip':<32} | Tr={d1['trades']:3d} WR={d1['win_rate_pct']:4.1f}% "
        f"| OOS1x: PF={d1['pf']:4.2f} R={d1['net_r']:+5.1f} Sh={d1['sharpe']:+5.2f} DD={d1['max_dd_pct']:4.1f}% "
        f"| 2x: PF={d2['pf']:4.2f} R={d2['net_r']:+5.1f} "
        f"| 17-20R={ev_ens['pre_2020_1x']['net_r']:+5.1f} | Post(1x/2x): PF={p1['pf']:4.2f}/{p2['pf']:4.2f} R={p1['net_r']:+5.1f}/{p2['net_r']:+5.1f}",
        flush=True,
    )

    # 5. Mandatory Target 1, 2, 3 (TP1/TP2/TP3) Exit Experimentation (ZERO Breakeven!)
    print("\n--- MANDATORY TARGET 1, 2, 3 (TP1/TP2/TP3) EXIT MATRIX (SL=2.5x ATR14_m15, ZERO BREAKEVEN) ---", flush=True)
    tp_targets = [
        ("E1_rv52_ge_1.0_n_ge_2", e1_sigs["E1_rv52_ge_1.0_n_ge_2"], False),
        ("E1_bno_ctr20d_rng52_ge_0.9", e1_sigs["E1_bno_ctr20d_rng52_ge_0.9"], False),
        ("E1_30m_rv52_ge_1.0", e1_sigs["E1_30m_rv52_ge_1.0"], False),
        ("E1_30m_pullback_holds", e1_sigs["E1_30m_pullback_holds"], False),
        ("E3_cont_exp_logreg010_2h_flip", e3_signals["E3_cont_exp_logreg010_2h_flip"], True),
    ]
    tp_matrix_results: Dict[str, Any] = {}
    tp_lift_summary: Dict[str, Any] = {}

    for base_name, base_sig, is_wf in tp_targets:
        print(f"\n  [Exit Matrix: {base_name}]", flush=True)
        exit_map: Dict[str, Any] = {}
        for ex_name, tiers, trm in TP_EXIT_BATTERY:
            ev_ex = evaluate_signal_full(
                ctx, base_sig, sl_atr_mult=DEFAULT_SL_ATR_MULT, tp_tiers=tiers, trail_mult=trm, wf_oos_only=is_wf
            )
            exit_map[ex_name] = ev_ex
            d1, d2, p1, p2 = ev_ex["dev_1x"], ev_ex["dev_2x"], ev_ex["post_2020_1x"], ev_ex["post_2020_2x"]
            print(
                f"    {ex_name:<20} | WR={d1['win_rate_pct']:4.1f}% "
                f"| 1x: PF={d1['pf']:4.2f} R={d1['net_r']:+5.1f} Sh={d1['sharpe']:+5.2f} DD={d1['max_dd_pct']:4.1f}% "
                f"Wk={d1['mean_wk_pct']:+.3f}% | 2x: PF={d2['pf']:4.2f} R={d2['net_r']:+5.1f} "
                f"| Post1x: PF={p1['pf']:4.2f} R={p1['net_r']:+5.1f} "
                f"| TP1/2/3={d1['tp1_hit_rate_pct']:.0f}/{d1['tp2_hit_rate_pct']:.0f}/{d1['tp3_hit_rate_pct']:.0f}%",
                flush=True,
            )
        tp_matrix_results[base_name] = exit_map

        # Compute explicit TP1/TP2/TP3 lift vs Pure EOD baseline
        eod_1x = exit_map["eod_1545_only"]["dev_1x"]
        eod_2x = exit_map["eod_1545_only"]["dev_2x"]
        best_sharpe_ex = max(exit_map.items(), key=lambda kv: kv[1]["dev_1x"]["sharpe"])[0]
        best_calmar_ex = max(exit_map.items(), key=lambda kv: kv[1]["dev_1x"]["calmar"])[0]
        best_hyb_ex = max(
            [(k, v) for k, v in exit_map.items() if k.startswith(("tp3_", "hyb_"))],
            key=lambda kv: kv[1]["dev_1x"]["sharpe"],
        )[0]
        b_sh = exit_map[best_sharpe_ex]
        b_hyb = exit_map[best_hyb_ex]
        tp_lift_summary[base_name] = {
            "eod_baseline_1x": {
                "pf": eod_1x["pf"],
                "net_r": eod_1x["net_r"],
                "sharpe": eod_1x["sharpe"],
                "calmar": eod_1x["calmar"],
                "max_dd_pct": eod_1x["max_dd_pct"],
                "win_rate_pct": eod_1x["win_rate_pct"],
            },
            "best_overall_exit_by_sharpe": best_sharpe_ex,
            "best_overall_exit_by_calmar": best_calmar_ex,
            "best_tp_tier_exit": best_hyb_ex,
            "best_overall_vs_eod_delta_1x": {
                "delta_pf": b_sh["dev_1x"]["pf"] - eod_1x["pf"],
                "delta_net_r": b_sh["dev_1x"]["net_r"] - eod_1x["net_r"],
                "delta_sharpe": b_sh["dev_1x"]["sharpe"] - eod_1x["sharpe"],
                "delta_calmar": b_sh["dev_1x"]["calmar"] - eod_1x["calmar"],
                "delta_max_dd_pct": b_sh["dev_1x"]["max_dd_pct"] - eod_1x["max_dd_pct"],
                "delta_wr_pct": b_sh["dev_1x"]["win_rate_pct"] - eod_1x["win_rate_pct"],
                "delta_net_r_2x": b_sh["dev_2x"]["net_r"] - eod_2x["net_r"],
            },
            "best_tp_tier_vs_eod_delta_1x": {
                "delta_pf": b_hyb["dev_1x"]["pf"] - eod_1x["pf"],
                "delta_net_r": b_hyb["dev_1x"]["net_r"] - eod_1x["net_r"],
                "delta_sharpe": b_hyb["dev_1x"]["sharpe"] - eod_1x["sharpe"],
                "delta_calmar": b_hyb["dev_1x"]["calmar"] - eod_1x["calmar"],
                "delta_max_dd_pct": b_hyb["dev_1x"]["max_dd_pct"] - eod_1x["max_dd_pct"],
                "delta_wr_pct": b_hyb["dev_1x"]["win_rate_pct"] - eod_1x["win_rate_pct"],
                "delta_net_r_2x": b_hyb["dev_2x"]["net_r"] - eod_2x["net_r"],
            },
        }

    # 6. Select Top 2 Complementary EIA Candidates for Phase 4C Blender & Run M5 Sub-Bar Verification
    # Candidate #1 (sig_e1): E1_rv52_ge_1.0_n_ge_2 with Hybrid TP1/TP2 + 2.5x ATR Trail (Full 11.4Y Dev, Sh=0.99, DD=4.3%)
    # Candidate #2 (sig_e2): E3_cont_exp_logreg010_2h_flip with EOD 15:45 NY (Purged WF OOS 2017-2024-06, 7/8 PosYrs, Sh=0.78, corr=0.26 w/ sig_e1)
    top2_specs = [
        {
            "rank": 1,
            "signal_col": "sig_e1",
            "name": "E1_rv52_ge_1.0_n_ge_2__hyb_1.0_2.0_tr2.5",
            "family": "E1_post_eia_15m_impulse_continuation",
            "rule_summary": (
                "Signal at EIA release bar close (mins_since_eia==0, Wed 10:30 NY / shifted Thu 11:00 NY), "
                "enter next bar open (10:45 / 11:15 NY): sign(r1_uso) when >=2 of {BNO, UGA, XOP} agree "
                "AND rel_vol_m15 >= trailing-52-EIA-event median (causal shift(1)). "
                "SL=2.5x ATR14_m15, Hybrid TP1(1.0R,34%)+TP2(2.0R,33%)+Runner(33%,2.5x ATR trail), flat 15:45 NY, zero BE."
            ),
            "eval_start_date": "2013-01-24",
            "wf_oos_only": False,
            "signals": e1_sigs["E1_rv52_ge_1.0_n_ge_2"],
            "sim_config": {
                "timeframe": "M15",
                "atr_col": "atr14_m15",
                "sl_atr_mult": 2.5,
                "tp_tiers": [[1.0, 0.34], [2.0, 0.33], [None, 0.33]],
                "tp_mode": "r",
                "trail_mult": 2.5,
                "intraday_flat": True,
                "risk_pct": RISK_PCT,
                "max_notional_frac": MAX_NOTIONAL_FRAC,
                "breakeven_enabled": False,
            },
        },
        {
            "rank": 2,
            "signal_col": "sig_e2",
            "name": "E3_cont_exp_logreg010_2h_flip__eod_1545",
            "family": "E3_purged_wf_ml_continuation_fade",
            "rule_summary": (
                "Quarterly Purged Expanding-4Y Walk-Forward LogisticRegression(C=0.10, embargo>=5d, fold-internal StandardScaler) "
                "on 12 causal EIA/cross-asset/regime/VRP features predicting 2h post-EIA continuation probability at release close; "
                "follows shock if P(cont)>0.50 else fades shock. Enter 10:45/11:15 NY open, SL=2.5x ATR14_m15, flat 15:45 NY, zero BE."
            ),
            "eval_start_date": WF_START_DATE,
            "wf_oos_only": True,
            "signals": e3_signals["E3_cont_exp_logreg010_2h_flip"],
            "ml_repro_spec": {
                "model_class": "sklearn.linear_model.LogisticRegression",
                "hyperparams": {"C": 0.10, "max_iter": 500, "random_state": 42},
                "window_mode": "expanding",
                "min_train_years": 4,
                "refit_freq": "QS",
                "embargo_days": PURGE_EMBARGO_DAYS,
                "target": "y_cont_2h_atr > 0",
                "features": list(E3_CONT_CORE_FEATURES),
                "decision_rule": "sign(r1_uso) if proba > 0.50 else -sign(r1_uso)",
            },
            "sim_config": {
                "timeframe": "M15",
                "atr_col": "atr14_m15",
                "sl_atr_mult": 2.5,
                "tp_tiers": None,
                "tp_mode": "r",
                "trail_mult": None,
                "intraday_flat": True,
                "risk_pct": RISK_PCT,
                "max_notional_frac": MAX_NOTIONAL_FRAC,
                "breakeven_enabled": False,
            },
        },
    ]

    # Also verify pure-price runner-up (zero tick-volume dependency) on M5 as diagnostic #3
    runner_up_pp = {
        "name": "E1_bno_ctr20d_rng52_ge_0.9__trail_3.0x",
        "signals": e1_sigs["E1_bno_ctr20d_rng52_ge_0.9"],
        "sim_config": {
            "sl_atr_mult": 2.5,
            "tp_tiers": None,
            "trail_mult": 3.0,
        },
        "wf_oos_only": False,
    }

    print("\n--- M5 SUB-BAR VERIFICATION (2022-04..2024-06 DEV SLICE, 1x & 2x COSTS) ---", flush=True)
    m5_verifications: Dict[str, Any] = {}
    top2_payload_for_blender: List[Dict[str, Any]] = []
    eq_daily_rets: Dict[str, pd.Series] = {}

    for spec in top2_specs:
        cfg = spec["sim_config"]
        tiers_arg = None if cfg["tp_tiers"] is None else [tuple(x) for x in cfg["tp_tiers"]]
        ev_full = evaluate_signal_full(
            ctx,
            spec["signals"],
            sl_atr_mult=cfg["sl_atr_mult"],
            tp_tiers=tiers_arg,
            trail_mult=cfg["trail_mult"],
            wf_oos_only=spec["wf_oos_only"],
        )
        md_use = ctx.md_wf if spec["wf_oos_only"] else ctx.md_full
        sig_use = spec["signals"][ctx.wf_mask] if spec["wf_oos_only"] else spec["signals"]
        sim_1x = _run_one_sim(
            md_use, sig_use, sl_atr_mult=cfg["sl_atr_mult"], tp_tiers=tiers_arg, trail_mult=cfg["trail_mult"], cost_mult=1.0
        )
        sim_2x = _run_one_sim(
            md_use, sig_use, sl_atr_mult=cfg["sl_atr_mult"], tp_tiers=tiers_arg, trail_mult=cfg["trail_mult"], cost_mult=2.0
        )
        # Daily return series for pairwise correlation check
        sim_full_corr = _run_one_sim(
            ctx.md_wf,
            spec["signals"][ctx.wf_mask],
            sl_atr_mult=cfg["sl_atr_mult"],
            tp_tiers=tiers_arg,
            trail_mult=cfg["trail_mult"],
            cost_mult=1.0,
        )
        eq_daily_rets[spec["signal_col"]] = sim_full_corr["eq_series"].pct_change().fillna(0.0)

        ver_1x = verify_trades_on_sub_bars(sim_1x["trades_df"], m5_dev, cost_bps_rt=5.0)["summary"]
        ver_2x = verify_trades_on_sub_bars(sim_2x["trades_df"], m5_dev, cost_bps_rt=10.0)["summary"]
        m5_verifications[spec["name"]] = {"cost_1x_5bps": ver_1x, "cost_2x_10bps": ver_2x}
        print(
            f"  [Rank {spec['rank']}] {spec['name']}:\n"
            f"    1x M5: cov={ver_1x['covered_trades']} parR={ver_1x['parent_net_r']:+.2f} subR={ver_1x['net_r']:+.2f} "
            f"(diff={ver_1x['diff_net_r']:+.2f}R) parPF={ver_1x['parent_pf']:.2f} subPF={ver_1x['pf']:.2f} "
            f"match={ver_1x['pct_reason_match']:.1f}%\n"
            f"    2x M5: cov={ver_2x['covered_trades']} parR={ver_2x['parent_net_r']:+.2f} subR={ver_2x['net_r']:+.2f} "
            f"(diff={ver_2x['diff_net_r']:+.2f}R) parPF={ver_2x['parent_pf']:.2f} subPF={ver_2x['pf']:.2f} "
            f"match={ver_2x['pct_reason_match']:.1f}%",
            flush=True,
        )

        rec = {
            "rank": spec["rank"],
            "signal_col": spec["signal_col"],
            "name": spec["name"],
            "family": spec["family"],
            "rule_summary": spec["rule_summary"],
            "eval_start_date": spec["eval_start_date"],
            "sim_config": cfg,
            "performance": ev_full,
            "m5_sub_bar_verification": m5_verifications[spec["name"]],
        }
        if "ml_repro_spec" in spec:
            rec["ml_repro_spec"] = spec["ml_repro_spec"]
            rec["wf_meta"] = e3_results["E3_cont_exp_logreg010_2h_flip"]["wf_meta"]
        top2_payload_for_blender.append(rec)

    # Runner-up pure-price M5 verify
    sim_pp_1x = _run_one_sim(
        ctx.md_full, runner_up_pp["signals"], sl_atr_mult=2.5, tp_tiers=None, trail_mult=3.0, cost_mult=1.0
    )
    sim_pp_2x = _run_one_sim(
        ctx.md_full, runner_up_pp["signals"], sl_atr_mult=2.5, tp_tiers=None, trail_mult=3.0, cost_mult=2.0
    )
    m5_verifications[runner_up_pp["name"]] = {
        "cost_1x_5bps": verify_trades_on_sub_bars(sim_pp_1x["trades_df"], m5_dev, cost_bps_rt=5.0)["summary"],
        "cost_2x_10bps": verify_trades_on_sub_bars(sim_pp_2x["trades_df"], m5_dev, cost_bps_rt=10.0)["summary"],
    }
    vp1 = m5_verifications[runner_up_pp["name"]]["cost_1x_5bps"]
    print(
        f"  [Runner-Up Pure-Price] {runner_up_pp['name']}: "
        f"1x M5 cov={vp1['covered_trades']} parR={vp1['parent_net_r']:+.2f} subR={vp1['net_r']:+.2f} "
        f"(diff={vp1['diff_net_r']:+.2f}R) parPF={vp1['parent_pf']:.2f} subPF={vp1['pf']:.2f} match={vp1['pct_reason_match']:.1f}%",
        flush=True,
    )

    # Pairwise correlation between top 2 EIA candidates on overlapping 2017..2024-06 daily returns
    top2_corr = float(pd.DataFrame(eq_daily_rets).corr().iloc[0, 1])
    print(f"  Pairwise Daily Equity Return Corr(sig_e1, sig_e2) on 2017..2024-06 = {top2_corr:+.3f}", flush=True)

    # 7. M5 Post-2022 Intraday Timing Diagnostic
    print("\n--- M5 POST-2022 INTRADAY TIMING DIAGNOSTIC (5m / 10m / 15m / 30m) ---", flush=True)
    m5_diag = run_m5_timing_diagnostic(m5_dev)
    for k, v in m5_diag["variants"].items():
        d1, d2 = v["dev_1x"], v["dev_2x"]
        print(
            f"  {k:<32} | Tr={d1['trades']:3d} WR={d1['win_rate_pct']:4.1f}% "
            f"| 1x: PF={d1['pf']:4.2f} R={d1['net_r']:+5.1f} Sh={d1['sharpe']:+5.2f} DD={d1['max_dd_pct']:4.1f}% "
            f"| 2x: PF={d2['pf']:4.2f} R={d2['net_r']:+5.1f}",
            flush=True,
        )

    # 8. Save Top 2 Dev M15 Signal Series + Exact Config Dicts to Parquet (with PyArrow schema metadata)
    sig_df = pd.DataFrame(
        {
            "time": m15_dev["time"],
            "ny_date": m15_dev["ny_date"].astype(str),
            "open": m15_dev["open"].astype(np.float64),
            "high": m15_dev["high"].astype(np.float64),
            "low": m15_dev["low"].astype(np.float64),
            "close": m15_dev["close"].astype(np.float64),
            "atr14_m15": m15_dev["atr14_m15"].astype(np.float64),
            "is_eia_day": m15_dev["is_eia_day"].astype(np.int8),
            "is_eia_shifted": m15_dev["is_eia_shifted"].astype(np.int8),
            "mins_since_eia": m15_dev["mins_since_eia"].astype(np.float64),
            "sig_e1": top2_specs[0]["signals"].astype(np.int8),
            "sig_e2": top2_specs[1]["signals"].astype(np.int8),
        }
    )
    assert sig_df["time"].max() < DEV_CUTOFF_UTC, "Holdout leak in output parquet!"

    blender_configs_meta = _sanitize_json(
        {
            "holdout_sealed_from_utc": DEV_CUTOFF_UTC.isoformat(),
            "timeframe": "M15",
            "top2_configs": [
                {
                    "rank": r["rank"],
                    "signal_col": r["signal_col"],
                    "name": r["name"],
                    "family": r["family"],
                    "eval_start_date": r["eval_start_date"],
                    "sim_config": r["sim_config"],
                }
                for r in top2_payload_for_blender
            ],
        }
    )
    table = pa.Table.from_pandas(sig_df, preserve_index=False)
    existing_meta = table.schema.metadata or {}
    merged_meta = dict(existing_meta)
    merged_meta[b"p3c_top2_configs_json"] = json.dumps(blender_configs_meta).encode("utf-8")
    table = table.replace_schema_metadata(merged_meta)
    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, OUT_PARQUET)

    # 9. Build Consolidated Leaderboard & Save Full Results JSON (Zero NaN/Inf)
    leaderboard = []
    for k, v in e1_results.items():
        leaderboard.append({"family": "E1_rule_eod", "name": k, "eval_span": v["eval_span"], "dev_1x": v["dev_1x"], "dev_2x": v["dev_2x"], "pre_2020_1x": v["pre_2020_1x"], "post_2020_1x": v["post_2020_1x"], "post_2020_2x": v["post_2020_2x"]})
    for k, v in e2_results.items():
        leaderboard.append({"family": "E2_overreact_div_eod", "name": k, "eval_span": v["eval_span"], "dev_1x": v["dev_1x"], "dev_2x": v["dev_2x"], "pre_2020_1x": v["pre_2020_1x"], "post_2020_1x": v["post_2020_1x"], "post_2020_2x": v["post_2020_2x"]})
    for k, v in e3_results.items():
        leaderboard.append({"family": "E3_purged_wf_ml_eod", "name": k, "eval_span": v["eval_span"], "dev_1x": v["dev_1x"], "dev_2x": v["dev_2x"], "pre_2020_1x": v["pre_2020_1x"], "post_2020_1x": v["post_2020_1x"], "post_2020_2x": v["post_2020_2x"]})
    for base_name, ex_map in tp_matrix_results.items():
        for ex_name, v in ex_map.items():
            if ex_name == "eod_1545_only":
                continue
            leaderboard.append({"family": "TP_exit_tuned", "name": f"{base_name}__{ex_name}", "eval_span": v["eval_span"], "dev_1x": v["dev_1x"], "dev_2x": v["dev_2x"], "pre_2020_1x": v["pre_2020_1x"], "post_2020_1x": v["post_2020_1x"], "post_2020_2x": v["post_2020_2x"]})

    leaderboard.sort(key=lambda r: (r["dev_1x"]["sharpe"], r["dev_2x"]["net_r"]), reverse=True)

    payload = {
        "firewall": {
            "holdout_sealed_from_utc": DEV_CUTOFF_UTC.isoformat(),
            "m15_dev_span": f"{m15_dev['ny_date'].iloc[0]}..{m15_dev['ny_date'].iloc[-1]}",
            "m15_dev_bars": int(len(m15_dev)),
            "verified_max_m15_time_utc": m15_dev["time"].max().isoformat(),
            "m5_dev_span": f"{m5_dev['ny_date'].iloc[0]}..{m5_dev['ny_date'].iloc[-1]}",
            "m5_dev_bars": int(len(m5_dev)),
            "verified_max_m5_time_utc": m5_dev["time"].max().isoformat(),
            "eia_release_events_dev": int(len(ev_tbl)),
            "breakeven_enabled": False,
            "intraday_flat": True,
            "risk_pct": RISK_PCT,
            "max_notional_frac": MAX_NOTIONAL_FRAC,
        },
        "causality_audit": causality_audit,
        "hypothesis_e1_15m_and_30m_impulse": e1_results,
        "hypothesis_e2_overreaction_and_divergence": e2_results,
        "hypothesis_e3_purged_wf_ml": e3_results,
        "tp1_tp2_tp3_exit_matrix": tp_matrix_results,
        "tp1_tp2_tp3_lift_summary": tp_lift_summary,
        "top2_for_blender": top2_payload_for_blender,
        "top2_daily_ret_corr_2017_2024": top2_corr,
        "m5_sub_bar_verifications": m5_verifications,
        "m5_post2022_timing_diagnostic": m5_diag,
        "top15_leaderboard_by_dev1x_sharpe": leaderboard[:15],
        "artifacts": {
            "results_json": str(OUT_JSON.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "top_signals_parquet": str(OUT_PARQUET.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "parquet_rows": int(len(sig_df)),
            "parquet_sig_e1_nonzero": int((sig_df["sig_e1"] != 0).sum()),
            "parquet_sig_e2_nonzero": int((sig_df["sig_e2"] != 0).sum()),
        },
        "runtime_sec": round(time.time() - t0, 2),
    }

    clean_payload = _sanitize_json(payload)
    json_text = json.dumps(clean_payload, indent=2, allow_nan=False)
    OUT_JSON.write_text(json_text, encoding="utf-8")

    print("\n" + "=" * 116, flush=True)
    print("TOP 10 OVERALL EIA SLEEVE LEADERBOARD (DEV 1x & 2x + POST-2020 DEV)", flush=True)
    print("=" * 116, flush=True)
    for rank_i, row in enumerate(leaderboard[:10], 1):
        d1, d2, p1, p2 = row["dev_1x"], row["dev_2x"], row["post_2020_1x"], row["post_2020_2x"]
        print(
            f"  #{rank_i:2d} {row['name']:<46} | Tr={d1['trades']:3d} WR={d1['win_rate_pct']:4.1f}% "
            f"| 1x: PF={d1['pf']:4.2f} R={d1['net_r']:+5.1f} Sh={d1['sharpe']:+5.2f} DD={d1['max_dd_pct']:4.1f}% Wk={d1['mean_wk_pct']:+.3f}% "
            f"| 2x: PF={d2['pf']:4.2f} R={d2['net_r']:+5.1f} "
            f"| Post20(1x/2x): PF={p1['pf']:4.2f}/{p2['pf']:4.2f} R={p1['net_r']:+5.1f}/{p2['net_r']:+5.1f}",
            flush=True,
        )
    print("=" * 116, flush=True)
    print(f"Saved JSON:    {OUT_JSON} ({OUT_JSON.stat().st_size / 1024.0:.1f} KB)", flush=True)
    print(f"Saved Parquet: {OUT_PARQUET} ({len(sig_df):,} rows, sig_e1={int((sig_df['sig_e1']!=0).sum())}, sig_e2={int((sig_df['sig_e2']!=0).sum())})", flush=True)
    print(f"Completed in {time.time() - t0:.2f}s.", flush=True)


if __name__ == "__main__":
    main()
