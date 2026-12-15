r"""
Stage 3A: Unified Strictly Causal USO Dual-Regime + EIA Sleeve Signal Library
=============================================================================
Single source of truth for deterministic, leak-free sleeve signal generation used by BOTH:
  - Phase 4C Dev Blending & Champion Lock (`end_ts="2024-07-01"` UTC — strictly `< 2024-07-01`)
  - Phase 5 Sealed Holdout (`end_ts=None` — extends all Purged-WF ML folds seamlessly through `2026-11-25`)

Sleeves Exported (13 Strategy Sleeves + 1 Live Baseline Benchmark):
  - Trend (`USO_H1`, from Stage 2A #14):
      `sig_t1`      : T1_Donch40_ChopCoil_MacroVeto
      `sig_t1_d24`  : T1_Donch24_ChopCoil_MacroVeto
      `sig_t3`      : T3_Gap050_Hold_MacroAlign
      `sig_t2`      : T2_3d_Q_R4Y_MetaLGBM_thr05 (Purged Q Roll-4Y WF Meta-LGBM, >=35b embargo)
      `sig_uso_80h` : Live USO 80h Donchian-24 + 20/60d Trend benchmark reference
  - Chop (`USO_H1` + `USO_M15`, from Stage 2B #17):
      `sig_c1`         : C1_Core_t0.75_sl2.0_7h
      `sig_c1_t60`     : C1_Core_t0.60_sl2.0_7h
      `sig_c1_hmm`     : C1_Core_t0.75_HMM_sl2.0_7h (Purged Q Expanding causal HMM gate)
      `sig_c2`         : C3_Q_Exp_1d_LGBM_t1.2_sl2.0 (Purged Q Expanding 1d Chop LGBM, >=5d/35b embargo)
      `sig_c2_m1d`     : C3_M_Exp_1d_LGBM_t1.0_sl2.0 (Purged M Expanding 1d Chop LGBM, >=5d/35b embargo)
      `sig_c2_m15_gap` : C2_M15_Gap2.0_Wick0.10_Intra (M15 calm-Chop gap exhaustion fade, intraday flat)
  - EIA (`USO_M15`, from Stage 2C #15):
      `sig_e1`       : E1_rv52_ge_1.0_n_ge_2 (15m EIA impulse w/ >=2 peers & trailing-52 rel_vol surge)
      `sig_e1_price` : E1_bno_ctr20d_rng52_ge_0.9 (zero-tick-vol pure-price EIA cross-check)
      `sig_e2`       : E3_cont_exp_logreg010_2h_flip (Purged Q Expanding LogReg(C=0.10), >=5d embargo)

CLI:
  python research/uso_dual_regime/uso_sleeve_signals.py --build-dev
"""

from __future__ import annotations

import argparse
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
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    GoodFriday,
    Holiday,
    USLaborDay,
    USMartinLutherKingJr,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
    nearest_workday,
    sunday_to_monday,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.uso_dual_regime.uso_features import (  # noqa: E402
    DEFAULT_DATA_DIR,
    build_uso_h1_features,
    build_uso_m15_features,
    fit_causal_hmm_regime,
)

# ---------------------------------------------------------------------------
# Constants & Sleeve Metadata Catalog
# ---------------------------------------------------------------------------
DEFAULT_DEV_END_TS = "2024-07-01"
TRAIN_START_DATE = "2013-01-01"
EVAL_START_DATE = "2014-01-01"
EIA_WF_START_UTC = "2017-01-01"

PURGE_EMBARGO_DAYS = 5
PURGE_EMBARGO_H1_BARS = 35
ROLL_4Y_H1_BARS = 4 * 252 * 7  # 7,056 H1 bars

# T2 compact stationary feature universe (matches Stage 2A p3a_trend_sleeve_dev.py 1:1)
T2_FEATURE_COLS: List[str] = [
    "ret_1d_z", "ret_5d_z", "ret_20d_z", "ret_60d_z", "acc_1d", "gap_z",
    "yz_vol20", "d_vol_5d", "ovx_minus_rv20_z20",
    "uso_xop_z20", "bno_uso_z20", "orth_resid_1d_z", "pd_uso_bno",
    "pd_d_ovx_chg5", "pd_d_dxy", "macro_dxy_z20", "macro_crack_321_z20",
    "macro_roll_yield_20d", "macro_vix_z5", "macro_credit_hyg_ief_z5",
    "cot_pm_z52", "cot_mm_z52",
    "er_20", "chop_14", "adx_14", "vr_1d_1h", "bb_width_z20",
]
T2_DIRECTIONAL_COLS = {
    "ret_1d_z", "ret_5d_z", "ret_20d_z", "ret_60d_z", "acc_1d", "gap_z",
    "ovx_minus_rv20_z20", "uso_xop_z20", "bno_uso_z20", "orth_resid_1d_z",
    "pd_d_ovx_chg5", "pd_d_dxy", "macro_dxy_z20", "macro_crack_321_z20",
    "macro_roll_yield_20d", "macro_vix_z5", "macro_credit_hyg_ief_z5",
    "cot_pm_z52", "cot_mm_z52",
}

# C3 compact stationary 37-feature universe (matches Stage 2B p3b_chop_sleeve_dev.py 1:1)
C3_FEATURE_COLS: List[str] = [
    "orth_resid_4h_z", "orth_resid_1d_z", "orth_resid_5d_z",
    "uso_xop_z20", "uga_uso_z20", "bno_uso_z20", "uso_xle_z20",
    "sco_vol_drag_z20", "uco_vol_drag_z20",
    "ret_4h_z", "ret_1d_z", "ret_5d_z",
    "acc_4h", "acc_1d", "acc_5d", "rth_z", "gap_z",
    "macro_dxy_z20", "macro_roll_yield_20d", "macro_crack_321_z20", "macro_crack_321_z5",
    "pd_d_dxy", "pd_d_ovx_chg5", "pd_d_crack", "pd_d_cr",
    "ovx_minus_rv20_z20", "cot_pm_z52", "cot_swap_chg4w",
    "xint_crack_cot", "xint_roll_mom", "d_vol_5d", "bb_width_z20",
    "er_20", "chop_14", "vr_1d_1h", "adx_14", "donch_40_pos",
]

# E3 continuation core 12-feature universe (matches Stage 2C p3c_eia_sleeve_dev.py 1:1)
E3_CONT_CORE_FEATURES: List[str] = [
    "abs_eia_z", "rel_vol_vs_eia52", "rng_vs_eia52",
    "eia_bno_agree", "eia_uga_agree", "eia_xop_agree",
    "sgn_x_ret20d", "sgn_x_uso_xop", "sgn_x_dxy",
    "or_width_atr", "h1_er_20", "ovx_minus_rv20_z20",
]

SLEEVE_CATALOG: Dict[str, Dict[str, Any]] = {
    # --- TREND SLEEVES (H1 Swing, Fri 15:45 NY Auto-Flat, Zero BE) ---
    "sig_t1": {
        "sleeve_key": "sig_t1",
        "full_name": "T1_Donch40_ChopCoil_MacroVeto",
        "regime_tag": "TREND",
        "timeframe": "H1",
        "atr_col": "atr14",
        "sl_atr_mult": 2.5,
        "max_bars": None,
        "intraday_flat": False,
        "default_exit_name": "tp12_runner_front_tr4",
        "default_tp_tiers": [[1.0, 0.50], [2.0, 0.25], [None, 0.25]],
        "default_tp_mode": "r",
        "default_trail_mult": 4.0,
        "risk_pct": 0.01,
        "max_notional_frac": 0.50,
        "breakeven_enabled": False,
        "eval_start_date": EVAL_START_DATE,
        "is_wf_ml": False,
        "source_stage": "p3a",
        "description": "Donchian-40 breakout out of prior chop/coil (er20<0.28|chop14>52) + trend_z>0.30 + macro_core veto (>=-0.25), Mon-Thu entries.",
    },
    "sig_t1_d24": {
        "sleeve_key": "sig_t1_d24",
        "full_name": "T1_Donch24_ChopCoil_MacroVeto",
        "regime_tag": "TREND",
        "timeframe": "H1",
        "atr_col": "atr14",
        "sl_atr_mult": 2.5,
        "max_bars": None,
        "intraday_flat": False,
        "default_exit_name": "tp12_runner_front_tr4",
        "default_tp_tiers": [[1.0, 0.50], [2.0, 0.25], [None, 0.25]],
        "default_tp_mode": "r",
        "default_trail_mult": 4.0,
        "risk_pct": 0.01,
        "max_notional_frac": 0.50,
        "breakeven_enabled": False,
        "eval_start_date": EVAL_START_DATE,
        "is_wf_ml": False,
        "source_stage": "p3a",
        "description": "Donchian-24 breakout out of prior chop/coil (er20<0.28|chop14>52) + trend_z>0.30 + macro_core veto (>=-0.25), Mon-Thu entries.",
    },
    "sig_t3": {
        "sleeve_key": "sig_t3",
        "full_name": "T3_Gap050_Hold_MacroAlign",
        "regime_tag": "TREND",
        "timeframe": "H1",
        "atr_col": "atr14",
        "sl_atr_mult": 2.5,
        "max_bars": None,
        "intraday_flat": False,
        "default_exit_name": "tp12_runner_front_tr3",
        "default_tp_tiers": [[1.0, 0.50], [2.0, 0.25], [None, 0.25]],
        "default_tp_mode": "r",
        "default_trail_mult": 3.0,
        "risk_pct": 0.01,
        "max_notional_frac": 0.50,
        "breakeven_enabled": False,
        "eval_start_date": EVAL_START_DATE,
        "is_wf_ml": False,
        "source_stage": "p3a",
        "description": "09:00 NY overnight gap continuation (|gap_z|>=0.50) with first-30m hold + trend_z alignment + macro_core>=0, Mon-Thu entries.",
    },
    "sig_t2": {
        "sleeve_key": "sig_t2",
        "full_name": "T2_3d_Q_R4Y_MetaLGBM_thr05",
        "regime_tag": "TREND",
        "timeframe": "H1",
        "atr_col": "atr14",
        "sl_atr_mult": 2.5,
        "max_bars": None,
        "intraday_flat": False,
        "default_exit_name": "tp123_075_15_3_tr4",
        "default_tp_tiers": [[0.75, 0.34], [1.5, 0.33], [3.0, 0.33]],
        "default_tp_mode": "r",
        "default_trail_mult": 4.0,
        "risk_pct": 0.01,
        "max_notional_frac": 0.50,
        "breakeven_enabled": False,
        "eval_start_date": EVAL_START_DATE,
        "is_wf_ml": True,
        "source_stage": "p3a",
        "description": "Purged Quarterly Roll-4Y WF Meta-LGBM (3d target, >=35b embargo after label, fold-internal HMM+Scaler) gating Donchian-24 breakouts at thr=0.05.",
    },
    # --- CHOP SLEEVES (H1 Short-Swing & M15 Intraday-Flat, Zero BE) ---
    "sig_c1": {
        "sleeve_key": "sig_c1",
        "full_name": "C1_Core_t0.75_sl2.0_7h",
        "regime_tag": "CHOP",
        "timeframe": "H1",
        "atr_col": "atr14",
        "sl_atr_mult": 2.0,
        "max_bars": 7,
        "intraday_flat": False,
        "default_exit_name": "single_2.0R",
        "default_tp_tiers": [[2.0, 1.0]],
        "default_tp_mode": "r",
        "default_trail_mult": None,
        "risk_pct": 0.01,
        "max_notional_frac": 0.50,
        "breakeven_enabled": False,
        "eval_start_date": EVAL_START_DATE,
        "is_wf_ml": False,
        "source_stage": "p3b",
        "description": "Chop gate (er_20<0.25|chop_14>55) & |c1_core_score|>=0.75 (-0.35*uso_xop_z20 - 0.25*orth_resid_1d_z + 0.40*chop_macro_score), 7h max hold.",
    },
    "sig_c1_t60": {
        "sleeve_key": "sig_c1_t60",
        "full_name": "C1_Core_t0.60_sl2.0_7h",
        "regime_tag": "CHOP",
        "timeframe": "H1",
        "atr_col": "atr14",
        "sl_atr_mult": 2.0,
        "max_bars": 7,
        "intraday_flat": False,
        "default_exit_name": "single_2.0R",
        "default_tp_tiers": [[2.0, 1.0]],
        "default_tp_mode": "r",
        "default_trail_mult": None,
        "risk_pct": 0.01,
        "max_notional_frac": 0.50,
        "breakeven_enabled": False,
        "eval_start_date": EVAL_START_DATE,
        "is_wf_ml": False,
        "source_stage": "p3b",
        "description": "Higher-velocity Chop gate (er_20<0.25|chop_14>55) & |c1_core_score|>=0.60, 7h max hold.",
    },
    "sig_c1_hmm": {
        "sleeve_key": "sig_c1_hmm",
        "full_name": "C1_Core_t0.75_HMM_sl2.0_7h",
        "regime_tag": "CHOP",
        "timeframe": "H1",
        "atr_col": "atr14",
        "sl_atr_mult": 2.0,
        "max_bars": 7,
        "intraday_flat": False,
        "default_exit_name": "single_1.5R",
        "default_tp_tiers": [[1.5, 1.0]],
        "default_tp_mode": "r",
        "default_trail_mult": None,
        "risk_pct": 0.01,
        "max_notional_frac": 0.50,
        "breakeven_enabled": False,
        "eval_start_date": EVAL_START_DATE,
        "is_wf_ml": True,
        "source_stage": "p3b",
        "description": "Purged Quarterly Expanding causal HMM gate (P_chop>=0.55) & |c1_core_score|>=0.75, 7h max hold.",
    },
    "sig_c2": {
        "sleeve_key": "sig_c2",
        "full_name": "C3_Q_Exp_1d_LGBM_t1.2_sl2.0",
        "regime_tag": "CHOP",
        "timeframe": "H1",
        "atr_col": "atr14",
        "sl_atr_mult": 2.0,
        "max_bars": 7,
        "intraday_flat": False,
        "default_exit_name": "single_1.5R",
        "default_tp_tiers": [[1.5, 1.0]],
        "default_tp_mode": "r",
        "default_trail_mult": None,
        "risk_pct": 0.01,
        "max_notional_frac": 0.50,
        "breakeven_enabled": False,
        "eval_start_date": EVAL_START_DATE,
        "is_wf_ml": True,
        "source_stage": "p3b",
        "description": "Purged Quarterly Expanding 1d Chop LightGBM (>=5d/35b embargo, fold-internal HMM+Scaler), |pred_norm|>=1.2 in Chop, 7h max hold.",
    },
    "sig_c2_m1d": {
        "sleeve_key": "sig_c2_m1d",
        "full_name": "C3_M_Exp_1d_LGBM_t1.0_sl2.0",
        "regime_tag": "CHOP",
        "timeframe": "H1",
        "atr_col": "atr14",
        "sl_atr_mult": 2.0,
        "max_bars": 7,
        "intraday_flat": False,
        "default_exit_name": "tp3_1.0_2.0_3.0",
        "default_tp_tiers": [[1.0, 0.34], [2.0, 0.33], [3.0, 0.33]],
        "default_tp_mode": "r",
        "default_trail_mult": None,
        "risk_pct": 0.01,
        "max_notional_frac": 0.50,
        "breakeven_enabled": False,
        "eval_start_date": EVAL_START_DATE,
        "is_wf_ml": True,
        "source_stage": "p3b",
        "description": "Purged Monthly Expanding 1d Chop LightGBM (>=5d/35b embargo, fold-internal HMM+Scaler), |pred_norm|>=1.0 in Chop, 3-tier 1R/2R/3R TP.",
    },
    "sig_c2_m15_gap": {
        "sleeve_key": "sig_c2_m15_gap",
        "full_name": "C2_M15_Gap2.0_Wick0.10_Intra",
        "regime_tag": "CHOP",
        "timeframe": "M15",
        "atr_col": "atr14_m15",
        "sl_atr_mult": 2.5,
        "max_bars": None,
        "intraday_flat": True,
        "default_exit_name": "single_1.5R",
        "default_tp_tiers": [[1.5, 1.0]],
        "default_tp_mode": "r",
        "default_trail_mult": None,
        "risk_pct": 0.01,
        "max_notional_frac": 0.50,
        "breakeven_enabled": False,
        "eval_start_date": EVAL_START_DATE,
        "is_wf_ml": False,
        "source_stage": "p3b",
        "description": "M15 calm-Chop (h1_er<0.25|h1_chop>55, OVX<50, non-EIA) post-open [09:45..11:00 NY] extreme overnight gap fade (|gap_z_m15|>=2.0 + opposing wick>=0.10), flat 15:45 NY.",
    },
    # --- EIA SLEEVES (M15 Intraday-Flat 15:45 NY, Zero BE) ---
    "sig_e1": {
        "sleeve_key": "sig_e1",
        "full_name": "E1_rv52_ge_1.0_n_ge_2",
        "regime_tag": "EIA",
        "timeframe": "M15",
        "atr_col": "atr14_m15",
        "sl_atr_mult": 2.5,
        "max_bars": None,
        "intraday_flat": True,
        "default_exit_name": "hyb_1.0_2.0_tr2.5",
        "default_tp_tiers": [[1.0, 0.34], [2.0, 0.33], [None, 0.33]],
        "default_tp_mode": "r",
        "default_trail_mult": 2.5,
        "risk_pct": 0.01,
        "max_notional_frac": 0.50,
        "breakeven_enabled": False,
        "eval_start_date": "2013-01-24",
        "is_wf_ml": False,
        "source_stage": "p3c",
        "description": "EIA 15m impulse continuation (Wed 10:30 / shifted Thu 11:00 NY) when >=2 peers {BNO,UGA,XOP} agree & rel_vol >= trailing-52-EIA median, flat 15:45 NY.",
    },
    "sig_e1_price": {
        "sleeve_key": "sig_e1_price",
        "full_name": "E1_bno_ctr20d_rng52_ge_0.9",
        "regime_tag": "EIA",
        "timeframe": "M15",
        "atr_col": "atr14_m15",
        "sl_atr_mult": 2.5,
        "max_bars": None,
        "intraday_flat": True,
        "default_exit_name": "trail_3.0x",
        "default_tp_tiers": None,
        "default_tp_mode": "r",
        "default_trail_mult": 3.0,
        "risk_pct": 0.01,
        "max_notional_frac": 0.50,
        "breakeven_enabled": False,
        "eval_start_date": "2013-01-24",
        "is_wf_ml": False,
        "source_stage": "p3c",
        "description": "Pure-price zero-tick-vol EIA impulse continuation: BNO agrees, non-exhausted vs 20d trend (sgn*h1_ret_20d_z<0.5), & bar range >= 0.9x trailing-52-EIA median, flat 15:45 NY.",
    },
    "sig_e2": {
        "sleeve_key": "sig_e2",
        "full_name": "E3_cont_exp_logreg010_2h_flip",
        "regime_tag": "EIA",
        "timeframe": "M15",
        "atr_col": "atr14_m15",
        "sl_atr_mult": 2.5,
        "max_bars": None,
        "intraday_flat": True,
        "default_exit_name": "eod_1545_only",
        "default_tp_tiers": None,
        "default_tp_mode": "r",
        "default_trail_mult": None,
        "risk_pct": 0.01,
        "max_notional_frac": 0.50,
        "breakeven_enabled": False,
        "eval_start_date": EIA_WF_START_UTC,
        "is_wf_ml": True,
        "source_stage": "p3c",
        "description": "Purged Quarterly Expanding LogisticRegression(C=0.10, >=5d embargo, fold-internal Imputer+Scaler) predicting 2h post-EIA continuation & flipping when P(cont)<0.50, flat 15:45 NY.",
    },
    # --- LIVE BENCHMARK REFERENCE (USO 80h Donchian-24 + 20/60d Trend) ---
    "sig_uso_80h": {
        "sleeve_key": "sig_uso_80h",
        "full_name": "LIVE_USO_80H_DONCH24_TREND",
        "regime_tag": "BENCHMARK",
        "timeframe": "H1",
        "atr_col": "atr14",
        "sl_atr_mult": 2.5,
        "max_bars": None,
        "intraday_flat": False,
        "default_exit_name": "trail_4x_pure",
        "default_tp_tiers": None,
        "default_tp_mode": "r",
        "default_trail_mult": 4.0,
        "risk_pct": 0.01,
        "max_notional_frac": 0.18,
        "breakeven_enabled": False,
        "eval_start_date": EVAL_START_DATE,
        "is_wf_ml": False,
        "source_stage": "p2",
        "description": "Exact live USO 80h baseline (Donchian-24 prior breakout + uso_80h_trend_z > 0.30, Mon-Thu entries, SL=2.5x ATR14, 4x ATR Chandelier trail).",
    },
}


# ---------------------------------------------------------------------------
# Deterministic NYSE Calendar & Causal End-Cutoff Parsing
# ---------------------------------------------------------------------------

class _NYSEHolidayCalendar(AbstractHolidayCalendar):
    rules = [
        # NYSE Rule 7.2: Saturday New Year's Day is NOT observed on prior Friday Dec 31 (only Sunday -> Monday)
        Holiday("NewYearsDay", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, observance=nearest_workday, start_date="2022-01-01"),
        Holiday("IndependenceDay", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


_NYSE_HOLIDAYS = set(_NYSEHolidayCalendar().holidays(start="2010-01-01", end="2028-12-31").strftime("%Y-%m-%d"))


def _next_nyse_trading_weekday(ny_date_str: str) -> int:
    """Pure deterministic NYSE calendar lookup (zero dependence on future OHLCV rows)."""
    dt = pd.Timestamp(ny_date_str) + pd.Timedelta(days=1)
    while dt.weekday() >= 5 or dt.strftime("%Y-%m-%d") in _NYSE_HOLIDAYS:
        dt += pd.Timedelta(days=1)
    return int(dt.weekday())


def deterministic_mon_thu_next_bar_mask(df: pd.DataFrame) -> np.ndarray:
    """
    Purely causal, deterministic public-NYSE-calendar mask returning True iff bar `t+1`
    opens on Mon–Thu (ny_wd < 4), matching live `USO 80h` Mon–Thu entry governance
    without ever peeking at row `t+1` in the DataFrame!
    """
    ny_dates = df["ny_date"].astype(str).to_numpy()
    ny_wd = df["ny_wd"].to_numpy(dtype=np.int32)
    ny_hr = df["ny_hr"].to_numpy(dtype=np.int32)

    uniq_dates = np.unique(ny_dates)
    nxt_wd_map = {d: _next_nyse_trading_weekday(d) for d in uniq_dates}

    out = np.empty(len(df), dtype=bool)
    for i in range(len(df)):
        hr = int(ny_hr[i])
        nxt_wd = int(ny_wd[i]) if hr < 15 else nxt_wd_map[ny_dates[i]]
        out[i] = nxt_wd < 4
    return out


def parse_exclusive_end_ts(end_ts: str | pd.Timestamp | None) -> Optional[pd.Timestamp]:
    """Parses exclusive UTC upper bound `end_ts` (None => load all available history)."""
    if end_ts is None:
        return None
    ts = pd.Timestamp(end_ts)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return ts


def _end_utc_inclusive(end_ts_utc: Optional[pd.Timestamp]) -> Optional[pd.Timestamp]:
    if end_ts_utc is None:
        return None
    return end_ts_utc - pd.Timedelta(microseconds=1)


# ---------------------------------------------------------------------------
# Derived Feature Helpers (1:1 Parity with Stage 2B & Stage 2C)
# ---------------------------------------------------------------------------

def _rolling_scale_zero(s: pd.Series, window: int = 140, min_periods: int = 35, clip_val: float = 3.0) -> pd.Series:
    sd = s.rolling(window, min_periods=min_periods).std()
    return (s / (sd + 1e-9)).clip(-clip_val, clip_val)


def _rolling_zscore_clipped(s: pd.Series, window: int = 140, min_periods: int = 35, clip_val: float = 3.0) -> pd.Series:
    mu = s.rolling(window, min_periods=min_periods).mean()
    sd = s.rolling(window, min_periods=min_periods).std()
    return ((s - mu) / (sd + 1e-9)).clip(-clip_val, clip_val)


def add_derived_h1_chop_features(df_h1: pd.DataFrame) -> pd.DataFrame:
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

    df["chop_macro_score"] = (
        -0.25 * dxy - 0.15 * roll_s - 0.15 * pd_dxy_s - 0.20 * pd_ovx_s
        + 0.15 * vrp + 0.15 * cot_pm - 0.20 * xcrack + 0.20 * crack20
    )
    df["chop_rev_orth"] = -0.35 * or4 - 0.40 * or1d - 0.25 * or5d
    df["chop_rev_spread"] = -0.50 * xop + 0.30 * uga - 0.20 * bno
    df["chop_rev_comb"] = 0.50 * df["chop_rev_orth"] + 0.50 * df["chop_rev_spread"]
    df["c1_core_score"] = -0.35 * xop - 0.25 * or1d + 0.40 * df["chop_macro_score"]
    df["c1_wide_score"] = -0.30 * xop - 0.20 * or1d - 0.10 * or4 + 0.10 * uga + 0.40 * df["chop_macro_score"]
    return df


# ---------------------------------------------------------------------------
# Purged Walk-Forward ML Engines (Extends Dynamically to ANY end_ts!)
# ---------------------------------------------------------------------------

def _build_purged_wf_hmm_h1(df_13: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """
    Strictly purged quarterly expanding causal HMM (`P_trend`, `P_chop`) matching `p3b` 1:1.
    Enforces >= 5 calendar days AND >= 35 H1 bars purge gap on every quarter, extending cleanly
    through any future `end_ts` (including 2024Q3..2026Q4 in Phase 5).
    """
    ny_naive = df_13["time"].dt.tz_convert("America/New_York").dt.tz_localize(None)
    q_per = ny_naive.dt.to_period("Q")
    eval_start_utc = pd.Timestamp(EVAL_START_DATE, tz="UTC")
    qtrs = sorted(q_per[df_13["time"] >= eval_start_utc].unique())

    n = len(df_13)
    p_trend = np.full(n, np.nan, dtype=np.float64)
    p_chop = np.full(n, np.nan, dtype=np.float64)

    for q in qtrs:
        te_idx = np.where((q_per == q).to_numpy())[0]
        if len(te_idx) == 0:
            continue
        te_start_ts = df_13["time"].iloc[te_idx[0]]
        embargo_ts = te_start_ts - pd.Timedelta(days=PURGE_EMBARGO_DAYS)
        max_tr_idx = int(te_idx[0]) - PURGE_EMBARGO_H1_BARS
        tr_idx = np.where((np.arange(n) <= max_tr_idx) & (df_13["time"] <= embargo_ts).to_numpy())[0]
        if len(tr_idx) < 350:
            continue
        assert df_13["time"].iloc[tr_idx[-1]] <= embargo_ts
        _, te_reg = fit_causal_hmm_regime(df_13.iloc[tr_idx], df_13.iloc[te_idx], n_components=2, random_state=42)
        p_trend[te_idx] = te_reg["P_trend"].to_numpy(dtype=np.float64)
        p_chop[te_idx] = te_reg["P_chop"].to_numpy(dtype=np.float64)

    return p_trend, p_chop


def _run_t2_purged_wf_meta_lgbm(df_13: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact Stage 2A `T2_3d_Q_R4Y_MetaLGBM_thr05` Purged Quarterly Roll-4Y Meta-LGBM.
    Enforces >= 35 H1-bar embargo AFTER 21-bar label completion (`tr_end = te_start - 35 - 21`),
    fold-internal causal HMM + median imputer + StandardScaler, extending cleanly to any `end_ts`.
    """
    n = len(df_13)
    horizon_bars = 21
    log_c = pd.Series(np.log(np.maximum(df_13["close"].to_numpy(dtype=np.float64), 1e-9)), index=df_13.index)
    r_vol = df_13["r1_uso"].rolling(140, min_periods=28).std()
    y_all = ((log_c.shift(-horizon_bars) - log_c) / (r_vol * math.sqrt(float(horizon_bars)) + 1e-9)).to_numpy(dtype=np.float64)

    c_arr = df_13["close"].to_numpy(dtype=np.float64)
    hi24 = df_13["high"].shift(1).rolling(24, min_periods=24).max().to_numpy(dtype=np.float64)
    lo24 = df_13["low"].shift(1).rolling(24, min_periods=24).min().to_numpy(dtype=np.float64)
    mon_thu = deterministic_mon_thu_next_bar_mask(df_13)

    raw_brk = np.zeros(n, dtype=np.int8)
    raw_brk[np.isfinite(hi24) & (c_arr > hi24) & mon_thu] = 1
    raw_brk[np.isfinite(lo24) & (c_arr < lo24) & mon_thu] = -1

    feat_cols = [col for col in T2_FEATURE_COLS if col in df_13.columns]
    dir_idx = [i for i, col in enumerate(feat_cols) if col in T2_DIRECTIONAL_COLS]
    X_base = df_13[feat_cols].to_numpy(dtype=np.float64)

    ny_dt = pd.to_datetime(df_13["ny_date"])
    q_labels = ny_dt.dt.to_period("Q").astype(str).to_numpy()
    test_quarters = sorted(q for q in np.unique(q_labels) if q >= "2014Q1")

    meta_lgbm = np.full(n, np.nan, dtype=np.float64)

    for q in test_quarters:
        te_idx = np.where(q_labels == q)[0]
        if len(te_idx) == 0:
            continue
        te_start = int(te_idx[0])
        tr_end = te_start - PURGE_EMBARGO_H1_BARS - horizon_bars
        tr_start = max(0, tr_end - ROLL_4Y_H1_BARS)
        if tr_end - tr_start < 400:
            continue

        last_tr_idx = tr_end - 1
        assert te_start - (last_tr_idx + horizon_bars) >= PURGE_EMBARGO_H1_BARS

        tr_slice = df_13.iloc[tr_start:tr_end]
        te_slice = df_13.iloc[te_idx]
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

        meds = np.nanmedian(X_tr_raw[valid_tr], axis=0)
        meds = np.where(np.isfinite(meds), meds, 0.0)

        brk_tr = raw_brk[tr_start:tr_end]
        mb = (brk_tr != 0) & valid_tr
        if int(mb.sum()) < 120:
            continue

        d_tr = brk_tr[mb].astype(np.float64)[:, None]
        Xm_tr = np.where(np.isfinite(X_tr_raw[mb]), X_tr_raw[mb], meds).copy()
        Xm_tr[:, dir_idx] *= d_tr
        ym_tr = np.clip(brk_tr[mb].astype(np.float64) * y_tr_raw[mb], -4.0, 4.0)

        scm = StandardScaler()
        Xm_tr_s = np.clip(scm.fit_transform(Xm_tr), -5.0, 5.0)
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
            meta_lgbm[te_idx[te_b]] = gm.predict(Xm_te_s)

    sig_t2 = np.where((raw_brk != 0) & np.isfinite(meta_lgbm) & (meta_lgbm > 0.05), raw_brk, 0).astype(np.int8)
    raw_pred = np.where(raw_brk != 0, raw_brk * np.nan_to_num(meta_lgbm, nan=0.0), 0.0).astype(np.float64)
    return sig_t2, raw_pred


def _run_c3_purged_wf_chop_lgbm(df_13: pd.DataFrame, freq: str) -> np.ndarray:
    """
    Exact Stage 2B `C3_Q_Exp_1d` (`freq='Q'`) and `C3_M_Exp_1d` (`freq='M'`) Purged Expanding
    1d Chop LightGBM. Enforces >= 5 calendar days AND >= 35 H1 bars purge embargo AFTER `t_end_1d`
    on every fold, fold-internal causal HMM + SimpleImputer + StandardScaler, dynamically
    extending through any future `end_ts`.
    """
    n = len(df_13)
    o = df_13["open"].to_numpy(dtype=np.float64)
    c = df_13["close"].to_numpy(dtype=np.float64)
    atr = df_13["atr14"].to_numpy(dtype=np.float64)
    times_arr = df_13["time"].to_numpy()

    y_1d = np.full(n, np.nan, dtype=np.float64)
    if n > 7:
        y_1d[:-7] = np.clip((c[7:] - o[1:-6]) / (atr[:-7] + 1e-9), -6.0, 6.0)
    t_end_1d = np.roll(times_arr, -7)
    if n >= 7:
        t_end_1d[-7:] = pd.NaT
    else:
        t_end_1d[:] = pd.NaT
    t_end_s = pd.to_datetime(t_end_1d, utc=True)

    ny_naive = df_13["time"].dt.tz_convert("America/New_York").dt.tz_localize(None)
    periods = ny_naive.dt.to_period(freq)
    eval_start_utc = pd.Timestamp(EVAL_START_DATE, tz="UTC")
    unique_p = sorted(periods[df_13["time"] >= eval_start_utc].unique())

    feat_cols = [col for col in C3_FEATURE_COLS if col in df_13.columns]
    X_base = df_13[feat_cols].to_numpy(dtype=np.float64)
    chop_train_flag = ((df_13["er_20"] < 0.28) | (df_13["chop_14"] > 52.0)).to_numpy()
    t_all = df_13["time"]

    pred_lgb = np.full(n, np.nan, dtype=np.float64)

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

        tr_mask = (
            (np.arange(n) <= max_tr_idx)
            & (t_all <= embargo_ts).to_numpy()
            & np.asarray(t_end_s <= embargo_ts, dtype=bool)
            & np.isfinite(y_1d)
        )
        tr_all_idx = np.where(tr_mask)[0]
        if len(tr_all_idx) < 350:
            continue

        last_tr_idx = int(tr_all_idx[-1])
        assert te_start_idx - last_tr_idx >= PURGE_EMBARGO_H1_BARS
        assert float((te_start_ts - t_all.iloc[last_tr_idx]).total_seconds() / 86400.0) >= float(PURGE_EMBARGO_DAYS)
        assert float((te_start_ts - t_end_s[tr_all_idx].max()).total_seconds() / 86400.0) >= float(PURGE_EMBARGO_DAYS)

        tr_hmm, te_hmm = fit_causal_hmm_regime(df_13.iloc[tr_all_idx], df_13.iloc[te_idx], n_components=2, random_state=42)
        tr_use_idx = tr_all_idx[chop_train_flag[tr_all_idx]]
        if len(tr_use_idx) < 300:
            tr_use_idx = tr_all_idx

        X_tr = np.hstack([
            df_13.iloc[tr_use_idx][feat_cols].to_numpy(dtype=np.float64),
            tr_hmm["P_chop"].loc[df_13.index[tr_use_idx]].to_numpy(dtype=np.float64)[:, None],
        ])
        y_tr = y_1d[tr_use_idx]
        X_te = np.hstack([
            df_13.iloc[te_idx][feat_cols].to_numpy(dtype=np.float64),
            te_hmm["P_chop"].to_numpy(dtype=np.float64)[:, None],
        ])

        imp = SimpleImputer(strategy="median")
        X_tr_imp = imp.fit_transform(X_tr)
        X_te_imp = imp.transform(X_te)

        scaler = StandardScaler()
        X_tr_sc = np.clip(scaler.fit_transform(X_tr_imp), -4.0, 4.0)
        X_te_sc = np.clip(scaler.transform(X_te_imp), -4.0, 4.0)

        lgbm = lgb.LGBMRegressor(
            n_estimators=120,
            learning_rate=0.03,
            max_depth=3,
            num_leaves=7,
            reg_lambda=35.0,
            reg_alpha=5.0,
            min_child_samples=150,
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
        pred_lgb[te_idx] = pl_te / sd_l

    return pred_lgb


def _run_e3_purged_wf_logreg(m15: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact Stage 2C `E3_cont_exp_logreg010_2h_flip` Purged Quarterly Expanding LogisticRegression(C=0.10).
    Dynamically extends quarterly folds from `2017-01-01` through ANY `end_ts` (including 2026-11-25),
    enforcing >= 5-day purge embargo + fold-internal SimpleImputer & StandardScaler on every fold.
    """
    n_m15 = len(m15)
    eod_open_1545: Dict[str, float] = {}
    for d, g in m15.groupby("ny_date", sort=False):
        b1545 = g[g["ny_hr"] * 60 + g["ny_min"] >= 945]
        eod_open_1545[str(d)] = float(b1545.iloc[0]["open"]) if len(b1545) > 0 else float(g.iloc[-1]["close"])

    is_rel = (m15["is_eia_day"] == 1) & (m15["mins_since_eia"] >= 0.0) & (m15["mins_since_eia"] < 15.0)
    rel_idx = m15.index[is_rel].tolist()
    if not rel_idx:
        return np.zeros(n_m15, dtype=np.int8), np.full(n_m15, np.nan, dtype=np.float64)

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
    ev["y_cont_2h_atr"] = ev["sgn"] * ev["y_2h_atr"]

    ev["abs_eia_z"] = ev["eia_15m_ret_z"].abs()
    ev["sgn_x_ret20d"] = ev["sgn"] * ev["h1_ret_20d_z"]
    ev["sgn_x_uso_xop"] = ev["sgn"] * ev["uso_xop_z20"]
    ev["sgn_x_dxy"] = ev["sgn"] * ev["macro_dxy_z20"]
    ev = ev.reset_index(drop=True)

    times = pd.to_datetime(ev["time"], utc=True)
    max_t = times.max()
    # Dynamic quarterly grid covering all events from 2017-01-01 past max_t
    end_q = (max_t.tz_convert(None) + pd.offsets.QuarterBegin(1, startingMonth=1)).tz_localize("UTC")
    fold_starts = pd.date_range(pd.Timestamp(EIA_WF_START_UTC, tz="UTC"), end_q, freq="QS")
    embargo = pd.Timedelta(days=PURGE_EMBARGO_DAYS)

    preds = np.full(len(ev), np.nan, dtype=np.float64)
    for k in range(len(fold_starts) - 1):
        t0, t1 = fold_starts[k], fold_starts[k + 1]
        te_mask = (times >= t0) & (times < t1)
        if not te_mask.any():
            continue
        te_first = times[te_mask].min()
        tr_lim = te_first - embargo
        # Train ONLY on resolved past EIA events >= 5 days prior (zero lookahead even on live mid-day EIA bar!)
        tr_mask = (
            (times <= tr_lim)
            & (ev["sgn"] != 0.0)
            & ev["y_eod_atr"].notna()
            & ev["y_2h_atr"].notna()
        )
        if int(tr_mask.sum()) < 60:
            continue
        gap_days = float((te_first - times[tr_mask].max()).total_seconds() / 86400.0)
        assert gap_days >= float(PURGE_EMBARGO_DAYS) - 1e-9

        imp = SimpleImputer(strategy="median")
        scl = StandardScaler()
        X_tr = scl.fit_transform(imp.fit_transform(ev.loc[tr_mask, E3_CONT_CORE_FEATURES].to_numpy(dtype=np.float64)))
        X_te = scl.transform(imp.transform(ev.loc[te_mask, E3_CONT_CORE_FEATURES].to_numpy(dtype=np.float64)))
        y_bin = (ev.loc[tr_mask, "y_cont_2h_atr"].to_numpy(dtype=np.float64) > 0.0).astype(int)

        mdl = LogisticRegression(C=0.10, max_iter=500, random_state=42)
        mdl.fit(X_tr, y_bin)
        preds[te_mask.to_numpy()] = mdl.predict_proba(X_te)[:, 1] - 0.5

    sig = np.zeros(n_m15, dtype=np.int8)
    raw_pred = np.full(n_m15, np.nan, dtype=np.float64)
    m15_idxs = ev["m15_idx"].to_numpy(dtype=np.int64)
    sgns = ev["sgn"].to_numpy(dtype=np.int8)
    for i in range(len(preds)):
        p = float(preds[i])
        if not math.isfinite(p):
            continue
        mi = int(m15_idxs[i])
        raw_pred[mi] = p
        s0 = int(sgns[i])
        if s0 == 0:
            continue
        if p > 0.0:
            sig[mi] = s0
        elif p < 0.0:
            sig[mi] = -s0

    return sig, raw_pred


# ---------------------------------------------------------------------------
# Public Unified Builders (H1 & M15)
# ---------------------------------------------------------------------------

def build_h1_sleeve_signals(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    end_ts: str | pd.Timestamp | None = DEFAULT_DEV_END_TS,
    start_date: str = EVAL_START_DATE,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Builds strictly causal H1 sleeve signals DataFrame (`start_date .. < end_ts`) containing:
      - Trend: `sig_t1`, `sig_t1_d24`, `sig_t3`, `sig_t2` (+ `sig_t2_raw_pred`), `sig_uso_80h`
      - Chop : `sig_c1`, `sig_c1_t60`, `sig_c1_hmm`, `sig_c2`, `sig_c2_m1d`
               (+ `sig_c1_score`, `sig_c2_raw_pred`, `sig_c2_m1d_raw_pred`, `hmm_P_trend`, `hmm_P_chop`)
    Returns `(h1_signals_df, h1_enriched_full_df)` so M15 builder can reuse completed H1 context.
    """
    end_ts_utc = parse_exclusive_end_ts(end_ts)
    h1_raw = build_uso_h1_features(data_dir=data_dir, end_utc=_end_utc_inclusive(end_ts_utc))
    if end_ts_utc is not None:
        h1_raw = h1_raw[h1_raw["time"] < end_ts_utc].copy().reset_index(drop=True)
        assert bool((h1_raw["time"] < end_ts_utc).all()), "H1 firewall breach!"

    h1_full = add_derived_h1_chop_features(h1_raw)
    df_13 = h1_full[h1_full["ny_date"] >= TRAIN_START_DATE].copy().reset_index(drop=True)

    # 1. Purged Quarterly Expanding causal HMM (matches p3b 1:1)
    hmm_p_tr, hmm_p_ch = _build_purged_wf_hmm_h1(df_13)
    df_13["hmm_P_trend"] = hmm_p_tr
    df_13["hmm_P_chop"] = hmm_p_ch

    # 2. Purged Walk-Forward ML sleeves on df_13 (extends dynamically to any end_ts!)
    sig_t2_13, pred_t2_13 = _run_t2_purged_wf_meta_lgbm(df_13)
    pred_c2_q1d_13 = _run_c3_purged_wf_chop_lgbm(df_13, freq="Q")
    pred_c2_m1d_13 = _run_c3_purged_wf_chop_lgbm(df_13, freq="M")

    # Slice to evaluation span (>= start_date, e.g. 2014-01-01)
    eval_mask = (df_13["ny_date"] >= start_date).to_numpy()
    df_ev = df_13.loc[eval_mask].copy().reset_index(drop=True)
    n = len(df_ev)

    # --- TREND RULE SLEEVES (T1, T1_d24, T3, USO_80h — exact parity with p3a & p2) ---
    c = df_ev["close"].to_numpy(dtype=np.float64)
    h_s = df_ev["high"]
    l_s = df_ev["low"]
    mon_thu = deterministic_mon_thu_next_bar_mask(df_ev)

    donch40_hi = h_s.shift(1).rolling(40, min_periods=40).max().to_numpy(dtype=np.float64)
    donch40_lo = l_s.shift(1).rolling(40, min_periods=40).min().to_numpy(dtype=np.float64)
    donch24_hi_ev = h_s.shift(1).rolling(24, min_periods=24).max().to_numpy(dtype=np.float64)
    donch24_lo_ev = l_s.shift(1).rolling(24, min_periods=24).min().to_numpy(dtype=np.float64)

    er20_p = df_ev["er_20"].shift(1).to_numpy(dtype=np.float64)
    chop14_p = df_ev["chop_14"].shift(1).to_numpy(dtype=np.float64)
    chop_coiled = (er20_p < 0.28) | (chop14_p > 52.0)
    tr_z = df_ev["uso_80h_trend_z"].to_numpy(dtype=np.float64)

    dxy_z = np.clip(df_ev["macro_dxy_z20"].fillna(0.0).to_numpy(dtype=np.float64), -3.0, 3.0)
    ovx_pd_c5 = np.clip(df_ev["pd_d_ovx_chg5"].fillna(0.0).to_numpy(dtype=np.float64) / 0.20, -3.0, 3.0)
    uso_xop_z = np.clip(df_ev["uso_xop_z20"].fillna(0.0).to_numpy(dtype=np.float64), -3.0, 3.0)
    cot_pm_z = np.clip(df_ev["cot_pm_z52"].fillna(0.0).to_numpy(dtype=np.float64), -3.0, 3.0)
    macro_core = (-dxy_z - ovx_pd_c5 - uso_xop_z + cot_pm_z) / 4.0

    # sig_t1: T1_Donch40_ChopCoil_MacroVeto
    sig_t1 = np.zeros(n, dtype=np.int8)
    sig_t1[np.isfinite(donch40_hi) & (c > donch40_hi) & chop_coiled & np.isfinite(tr_z) & (tr_z > 0.30) & (macro_core >= -0.25) & mon_thu] = 1
    sig_t1[np.isfinite(donch40_lo) & (c < donch40_lo) & chop_coiled & np.isfinite(tr_z) & (tr_z < -0.30) & (macro_core <= 0.25) & mon_thu] = -1

    # sig_t1_d24: T1_Donch24_ChopCoil_MacroVeto
    sig_t1_d24 = np.zeros(n, dtype=np.int8)
    sig_t1_d24[np.isfinite(donch24_hi_ev) & (c > donch24_hi_ev) & chop_coiled & np.isfinite(tr_z) & (tr_z > 0.30) & (macro_core >= -0.25) & mon_thu] = 1
    sig_t1_d24[np.isfinite(donch24_lo_ev) & (c < donch24_lo_ev) & chop_coiled & np.isfinite(tr_z) & (tr_z < -0.30) & (macro_core <= 0.25) & mon_thu] = -1

    # sig_t3: T3_Gap050_Hold_MacroAlign
    ny_hr = df_ev["ny_hr"].to_numpy(dtype=np.int32)
    gap_z = df_ev["gap_z"].to_numpy(dtype=np.float64)
    rth_ret = df_ev["rth_ret"].to_numpy(dtype=np.float64)
    sig_t3 = np.zeros(n, dtype=np.int8)
    hr9 = (ny_hr == 9) & mon_thu
    sig_t3[hr9 & np.isfinite(gap_z) & (gap_z >= 0.50) & np.isfinite(rth_ret) & (rth_ret > 0.0) & np.isfinite(tr_z) & (tr_z > 0.0) & (macro_core >= 0.0)] = 1
    sig_t3[hr9 & np.isfinite(gap_z) & (gap_z <= -0.50) & np.isfinite(rth_ret) & (rth_ret < 0.0) & np.isfinite(tr_z) & (tr_z < 0.0) & (macro_core <= 0.0)] = -1

    # sig_uso_80h: Live USO 80h Donchian-24 + 20/60d Trend benchmark
    d24_hi_full = df_ev["donch_24_hi"].to_numpy(dtype=np.float64)
    d24_lo_full = df_ev["donch_24_lo"].to_numpy(dtype=np.float64)
    sig_uso_80h = np.zeros(n, dtype=np.int8)
    sig_uso_80h[np.isfinite(d24_hi_full) & np.isfinite(tr_z) & (c > d24_hi_full) & (tr_z > 0.30) & mon_thu] = 1
    sig_uso_80h[np.isfinite(d24_lo_full) & np.isfinite(tr_z) & (c < d24_lo_full) & (tr_z < -0.30) & mon_thu] = -1

    # --- CHOP SLEEVES (C1, C1_t60, C1_hmm, C2, C2_m1d — exact parity with p3b) ---
    g_h1_chop = ((df_ev["er_20"] < 0.25) | (df_ev["chop_14"] > 55.0)).to_numpy()
    g_h1_hmm = (df_ev["hmm_P_chop"] >= 0.55).to_numpy()
    c1_core_sc = np.nan_to_num(df_ev["c1_core_score"].to_numpy(dtype=np.float64), nan=0.0)

    def _tsig(score: np.ndarray, gate: np.ndarray, thr: float) -> np.ndarray:
        return np.where(gate & (score >= thr), 1, np.where(gate & (score <= -thr), -1, 0)).astype(np.int8)

    sig_c1 = _tsig(c1_core_sc, g_h1_chop, 0.75)
    sig_c1_t60 = _tsig(c1_core_sc, g_h1_chop, 0.60)
    sig_c1_hmm = _tsig(c1_core_sc, g_h1_hmm, 0.75)

    pred_c2_q1d = np.nan_to_num(pred_c2_q1d_13[eval_mask], nan=0.0)
    pred_c2_m1d = np.nan_to_num(pred_c2_m1d_13[eval_mask], nan=0.0)
    sig_c2 = _tsig(pred_c2_q1d, g_h1_chop, 1.2)
    sig_c2_m1d = _tsig(pred_c2_m1d, g_h1_chop, 1.0)

    out_h1 = pd.DataFrame({
        "time": df_ev["time"],
        "ny_date": df_ev["ny_date"].astype(str),
        "open": df_ev["open"].astype(np.float64),
        "high": df_ev["high"].astype(np.float64),
        "low": df_ev["low"].astype(np.float64),
        "close": df_ev["close"].astype(np.float64),
        "atr14": df_ev["atr14"].astype(np.float64),
        "er_20": df_ev["er_20"].astype(np.float64),
        "chop_14": df_ev["chop_14"].astype(np.float64),
        "adx_14": df_ev["adx_14"].astype(np.float64),
        "vr_1d_1h": df_ev["vr_1d_1h"].astype(np.float64),
        "hmm_P_trend": df_ev["hmm_P_trend"].astype(np.float64),
        "hmm_P_chop": df_ev["hmm_P_chop"].astype(np.float64),
        # Trend sleeves
        "sig_t1": sig_t1,
        "sig_t1_d24": sig_t1_d24,
        "sig_t3": sig_t3,
        "sig_t2": sig_t2_13[eval_mask].astype(np.int8),
        "sig_t2_raw_pred": pred_t2_13[eval_mask].astype(np.float64),
        "sig_uso_80h": sig_uso_80h,
        # Chop sleeves
        "sig_c1": sig_c1,
        "sig_c1_t60": sig_c1_t60,
        "sig_c1_hmm": sig_c1_hmm,
        "sig_c2": sig_c2,
        "sig_c2_m1d": sig_c2_m1d,
        "sig_c1_score": c1_core_sc.astype(np.float64),
        "sig_c2_raw_pred": pred_c2_q1d.astype(np.float64),
        "sig_c2_m1d_raw_pred": pred_c2_m1d.astype(np.float64),
    })
    if end_ts_utc is not None:
        assert bool((out_h1["time"] < end_ts_utc).all()), "H1 output firewall breach!"
    return out_h1, h1_full


def build_m15_sleeve_signals(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    end_ts: str | pd.Timestamp | None = DEFAULT_DEV_END_TS,
    h1_full_cache: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Builds strictly causal M15 sleeve signals DataFrame (`2013-01-24 .. < end_ts`) containing:
      - Chop M15: `sig_c2_m15_gap` (`C2_M15_Gap2.0_Wick0.10_Intra`, intraday flat 15:45 NY)
      - EIA M15 : `sig_e1` (`E1_rv52_ge_1.0_n_ge_2`), `sig_e1_price` (`E1_bno_ctr20d_rng52_ge_0.9`),
                  `sig_e2` (`E3_cont_exp_logreg010_2h_flip`, + `sig_e2_raw_pred`)
    """
    data_path = Path(data_dir)
    end_ts_utc = parse_exclusive_end_ts(end_ts)
    end_inc = _end_utc_inclusive(end_ts_utc)

    m15 = build_uso_m15_features(data_path, end_utc=end_inc)
    if end_ts_utc is not None:
        m15 = m15[m15["time"] < end_ts_utc].copy().reset_index(drop=True)
        assert bool((m15["time"] < end_ts_utc).all()), "M15 firewall breach!"

    # Completed H1 context (H1.time + 1h <= M15.time)
    h1_end_inc = (end_inc - pd.Timedelta(hours=1)) if end_inc is not None else None
    if h1_full_cache is not None:
        h1 = h1_full_cache[h1_full_cache["time"] <= h1_end_inc].copy() if h1_end_inc is not None else h1_full_cache.copy()
    else:
        h1 = build_uso_h1_features(data_path, end_utc=h1_end_inc)

    m15 = m15.sort_values("time").reset_index(drop=True)
    h1 = h1.sort_values("time").reset_index(drop=True)

    h1_extra_cols = [
        col for col in [
            "macro_dxy_z20", "macro_vix_z5", "macro_ovx_z20", "macro_ovx_z5",
            "macro_roll_yield_20d", "ovx_minus_rv20_z20",
            "cot_pm_z52", "cot_pm_chg4w", "cot_mm_chg4w",
            "uso_xop_z20", "bno_uso_z20", "uga_uso_z20",
            "pd_d_ovx_chg5", "pd_d_dxy", "xint_crack_cot", "gap_z",
        ]
        if col in h1.columns and col not in m15.columns
    ]
    if h1_extra_cols:
        h1_ctx = h1[["time"] + h1_extra_cols].copy()
        h1_ctx["_h1_avail"] = h1_ctx["time"] + pd.Timedelta(hours=1)
        h1_ctx = h1_ctx.drop(columns=["time"]).sort_values("_h1_avail")
        m15 = pd.merge_asof(m15, h1_ctx, left_on="time", right_on="_h1_avail", direction="backward")
        valid_h1 = m15["_h1_avail"].notna()
        assert bool((m15.loc[valid_h1, "_h1_avail"] <= m15.loc[valid_h1, "time"]).all()), "H1->M15 lookahead!"
        m15.drop(columns=["_h1_avail"], inplace=True)

    # Strictly causal M15 gap_z_m15 (matches p3b add_derived_m15_chop_features 1:1)
    daily_gap = m15.groupby("ny_date", sort=True)["gap_ret"].first()
    prior_gap_sd = daily_gap.rolling(20, min_periods=10).std().shift(1)
    m15["gap_z_m15"] = m15["gap_ret"] / (m15["ny_date"].map(prior_gap_sd) + 1e-9)

    # Strictly causal EIA bar geometry & trailing-52-EIA-event median normalization (matches p3c 1:1)
    atr14 = m15["atr14_m15"].astype(np.float64)
    m15["n_agree"] = (
        m15["eia_bno_agree"].fillna(0.0)
        + m15["eia_uga_agree"].fillna(0.0)
        + m15["eia_xop_agree"].fillna(0.0)
    )
    m15["rng_bar_atr"] = (m15["high"] - m15["low"]) / (atr14 + 1e-9)

    is_rel_s = (m15["is_eia_day"] == 1) & (m15["mins_since_eia"] >= 0.0) & (m15["mins_since_eia"] < 15.0)
    rel_idx = m15.index[is_rel_s].tolist()
    rv_rel = m15.loc[rel_idx, "rel_vol_m15"].astype(np.float64)
    rg_rel = m15.loc[rel_idx, "rng_bar_atr"].astype(np.float64)
    med_rv_52 = rv_rel.shift(1).rolling(52, min_periods=8).median()
    med_rg_52 = rg_rel.shift(1).rolling(52, min_periods=8).median()
    m15["rel_vol_vs_eia52"] = np.nan
    m15["rng_vs_eia52"] = np.nan
    m15.loc[rel_idx, "rel_vol_vs_eia52"] = (rv_rel / (med_rv_52 + 1e-9)).to_numpy()
    m15.loc[rel_idx, "rng_vs_eia52"] = (rg_rel / (med_rg_52 + 1e-9)).to_numpy()

    # --- C2 M15 Gap Exhaustion Fade (`sig_c2_m15_gap`, matches p3b 1:1) ---
    m15_mins = m15["mins_from_open"].to_numpy()
    m15_h1_er = np.nan_to_num(m15["h1_er_20"].to_numpy(dtype=np.float64), nan=1.0)
    m15_h1_ch = np.nan_to_num(m15["h1_chop_14"].to_numpy(dtype=np.float64), nan=0.0)
    m15_ovx = np.nan_to_num(m15["macro_ovx_level"].to_numpy(dtype=np.float64), nan=99.0)
    m15_gap_z = np.nan_to_num(m15["gap_z_m15"].to_numpy(dtype=np.float64), nan=0.0)
    m15_wick = np.nan_to_num(m15["wick_imb_norm"].to_numpy(dtype=np.float64), nan=0.0)
    m15_is_eia_rel = (
        (m15["is_eia_day"].to_numpy() == 1)
        & (np.abs(np.nan_to_num(m15["mins_since_eia"].to_numpy(dtype=np.float64), nan=999.0)) <= 30.0)
    )
    g_m15_calm = ((m15_h1_er < 0.25) | (m15_h1_ch > 55.0)) & (m15_ovx < 50.0) & (~m15_is_eia_rel)
    sig_c2_m15_gap = np.where(
        g_m15_calm & (m15_mins >= 15) & (m15_mins <= 90) & (m15_gap_z <= -2.0) & (m15_wick >= 0.10),
        1,
        np.where(g_m15_calm & (m15_mins >= 15) & (m15_mins <= 90) & (m15_gap_z >= 2.0) & (m15_wick <= -0.10), -1, 0),
    ).astype(np.int8)

    # --- EIA Rule Sleeves (`sig_e1`, `sig_e1_price`, matches p3c 1:1) ---
    is_rel = is_rel_s.to_numpy()
    sgn15 = np.sign(m15["r1_uso"].fillna(0.0).to_numpy()).astype(np.int8)
    bno_ag = (m15["eia_bno_agree"] == 1).to_numpy()
    nag = m15["n_agree"].fillna(0.0).to_numpy()
    rv52 = m15["rel_vol_vs_eia52"].fillna(0.0).to_numpy()
    rng52 = m15["rng_vs_eia52"].fillna(0.0).to_numpy()
    ret20 = m15["h1_ret_20d_z"].fillna(0.0).to_numpy()

    sig_e1 = ((is_rel & (nag >= 2) & (rv52 >= 1.0)) * sgn15).astype(np.int8)
    sig_e1_price = ((is_rel & bno_ag & ((sgn15 * ret20) < 0.5) & (rng52 >= 0.9)) * sgn15).astype(np.int8)

    # --- EIA Purged-WF ML Sleeve (`sig_e2`, matches p3c 1:1) ---
    sig_e2, pred_e2 = _run_e3_purged_wf_logreg(m15)

    out_m15 = pd.DataFrame({
        "time": m15["time"],
        "ny_date": m15["ny_date"].astype(str),
        "open": m15["open"].astype(np.float64),
        "high": m15["high"].astype(np.float64),
        "low": m15["low"].astype(np.float64),
        "close": m15["close"].astype(np.float64),
        "atr14_m15": m15["atr14_m15"].astype(np.float64),
        "is_eia_day": m15["is_eia_day"].astype(np.int8),
        "is_eia_shifted": m15["is_eia_shifted"].astype(np.int8),
        "mins_since_eia": m15["mins_since_eia"].astype(np.float64),
        "gap_z_m15": m15["gap_z_m15"].astype(np.float64),
        # M15 Chop & EIA sleeves
        "sig_c2_m15_gap": sig_c2_m15_gap,
        "sig_e1": sig_e1,
        "sig_e1_price": sig_e1_price,
        "sig_e2": sig_e2,
        "sig_e2_raw_pred": pred_e2.astype(np.float64),
    })
    if end_ts_utc is not None:
        assert bool((out_m15["time"] < end_ts_utc).all()), "M15 output firewall breach!"
    return out_m15


def build_all_sleeve_signals(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    end_ts: str | pd.Timestamp | None = DEFAULT_DEV_END_TS,
    h1_start_date: str = EVAL_START_DATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Dict[str, Any]]]:
    """Master entrypoint returning `(h1_signals_df, m15_signals_df, SLEEVE_CATALOG)`."""
    h1_sigs, h1_full = build_h1_sleeve_signals(data_dir=data_dir, end_ts=end_ts, start_date=h1_start_date)
    m15_sigs = build_m15_sleeve_signals(data_dir=data_dir, end_ts=end_ts, h1_full_cache=h1_full)
    return h1_sigs, m15_sigs, SLEEVE_CATALOG


# ---------------------------------------------------------------------------
# CLI --build-dev (Strict < 2024-07-01 Firewall + 100% Parity + 0.0 Causality)
# ---------------------------------------------------------------------------

def run_build_dev(data_dir: str | Path = DEFAULT_DATA_DIR) -> None:
    t0 = time.time()
    data_path = Path(data_dir)
    dev_cutoff = pd.Timestamp(DEFAULT_DEV_END_TS, tz="UTC")

    print("=" * 108, flush=True)
    print("STAGE 3A: BUILDING UNIFIED DEV SLEEVE SIGNALS LIBRARY (STRICT FIREWALL < 2024-07-01 UTC)", flush=True)
    print("=" * 108, flush=True)

    # 1. Build strictly on Dev (< 2024-07-01 UTC)
    h1_dev, m15_dev, catalog = build_all_sleeve_signals(data_dir=data_path, end_ts=DEFAULT_DEV_END_TS)

    # Assertion 1: Holdout Firewall (< 2024-07-01 UTC)
    assert len(h1_dev) > 0 and h1_dev["time"].max() < dev_cutoff, "FIREWALL VIOLATION: H1!"
    assert len(m15_dev) > 0 and m15_dev["time"].max() < dev_cutoff, "FIREWALL VIOLATION: M15!"
    print(
        f"[PASS 1/3] Holdout Firewall | H1: {len(h1_dev):,} rows (max={h1_dev['time'].max().isoformat()}) "
        f"| M15: {len(m15_dev):,} rows (max={m15_dev['time'].max().isoformat()})",
        flush=True,
    )

    # Assertion 2: 100% Exact Parity vs Stage 2 Parquets (p3a, p3b, p3c)
    p3a = pd.read_parquet(data_path / "p3a_top_signals_dev.parquet")
    p3b = pd.read_parquet(data_path / "p3b_top_signals_dev.parquet")
    p3c = pd.read_parquet(data_path / "p3c_top_signals_dev.parquet")

    parity_stats: Dict[str, Any] = {}

    def _check_parity(lbl: str, df_new: pd.DataFrame, df_ref: pd.DataFrame, cols: Sequence[str]) -> None:
        assert len(df_new) == len(df_ref), f"{lbl} length mismatch: {len(df_new)} vs {len(df_ref)}"
        assert bool((pd.to_datetime(df_new["time"], utc=True).to_numpy() == pd.to_datetime(df_ref["time"], utc=True).to_numpy()).all()), (
            f"{lbl} timestamp alignment mismatch!"
        )
        for col in cols:
            a = df_new[col].to_numpy(dtype=np.float64)
            b = df_ref[col].to_numpy(dtype=np.float64)
            nan_a, nan_b = np.isnan(a), np.isnan(b)
            assert bool((nan_a == nan_b).all()), f"{lbl}.{col} NaN pattern mismatch!"
            fin = ~nan_a
            max_d = float(np.max(np.abs(a[fin] - b[fin]))) if fin.any() else 0.0
            n_mis = int(np.sum(np.abs(a[fin] - b[fin]) >= 1e-9)) if fin.any() else 0
            parity_stats[f"{lbl}.{col}"] = {"max_abs_diff": max_d, "mismatches": n_mis, "n_nonzero": int(np.sum(a[fin] != 0.0))}
            assert max_d < 1e-9, f"PARITY FAILURE on {lbl}.{col}: max|diff|={max_d:.3e}, mismatches={n_mis}"

    _check_parity("p3a", h1_dev, p3a, ["sig_t1", "sig_t2", "sig_t3", "sig_t2_raw_pred"])
    _check_parity("p3b", h1_dev, p3b, ["sig_c1", "sig_c2", "sig_c1_score", "sig_c2_raw_pred", "hmm_P_trend", "hmm_P_chop"])
    _check_parity("p3c", m15_dev, p3c, ["sig_e1", "sig_e2"])
    max_par_diff = max(v["max_abs_diff"] for v in parity_stats.values())
    print(f"[PASS 2/3] Exact Parity vs p3a/p3b/p3c ({len(parity_stats)} cols, 0 mismatches): max|diff| = {max_par_diff:.3e}", flush=True)

    # Assertion 3: Truncation Causality Audit (end_ts="2023-06-30" vs end_ts="2024-07-01")
    trunc_end = "2023-06-30"
    h1_tr, m15_tr, _ = build_all_sleeve_signals(data_dir=data_path, end_ts=trunc_end)
    assert h1_tr["time"].max() < pd.Timestamp(trunc_end, tz="UTC")
    assert m15_tr["time"].max() < pd.Timestamp(trunc_end, tz="UTC")

    h1_check_cols = [
        "sig_t1", "sig_t1_d24", "sig_t3", "sig_t2", "sig_t2_raw_pred", "sig_uso_80h",
        "sig_c1", "sig_c1_t60", "sig_c1_hmm", "sig_c2", "sig_c2_m1d",
        "sig_c1_score", "sig_c2_raw_pred", "sig_c2_m1d_raw_pred", "hmm_P_trend", "hmm_P_chop",
    ]
    m15_check_cols = ["sig_c2_m15_gap", "sig_e1", "sig_e1_price", "sig_e2", "sig_e2_raw_pred"]

    h1_ov = h1_dev.iloc[:len(h1_tr)].reset_index(drop=True)
    assert bool((h1_ov["time"].to_numpy() == h1_tr["time"].to_numpy()).all())
    max_h1_caus = 0.0
    for col in h1_check_cols:
        a = h1_tr[col].to_numpy(dtype=np.float64)
        b = h1_ov[col].to_numpy(dtype=np.float64)
        assert bool((np.isnan(a) == np.isnan(b)).all()), f"H1 causality NaN mismatch on {col}!"
        fin = ~np.isnan(a)
        d = float(np.max(np.abs(a[fin] - b[fin]))) if fin.any() else 0.0
        max_h1_caus = max(max_h1_caus, d)
        assert d == 0.0 or d < 1e-9, f"H1 CAUSALITY FAILURE on {col}: max|diff|={d:.3e}"

    m15_ov = m15_dev.iloc[:len(m15_tr)].reset_index(drop=True)
    assert bool((m15_ov["time"].to_numpy() == m15_tr["time"].to_numpy()).all())
    max_m15_caus = 0.0
    for col in m15_check_cols:
        a = m15_tr[col].to_numpy(dtype=np.float64)
        b = m15_ov[col].to_numpy(dtype=np.float64)
        assert bool((np.isnan(a) == np.isnan(b)).all()), f"M15 causality NaN mismatch on {col}!"
        fin = ~np.isnan(a)
        d = float(np.max(np.abs(a[fin] - b[fin]))) if fin.any() else 0.0
        max_m15_caus = max(max_m15_caus, d)
        assert d == 0.0 or d < 1e-9, f"M15 CAUSALITY FAILURE on {col}: max|diff|={d:.3e}"

    print(
        f"[PASS 3/3] Truncation Causality (end_ts='2023-06-30' vs '2024-07-01'): "
        f"H1 ({len(h1_check_cols)} cols, {len(h1_tr):,} overlap rows) max|diff|={max_h1_caus:.3e} | "
        f"M15 ({len(m15_check_cols)} cols, {len(m15_tr):,} overlap rows) max|diff|={max_m15_caus:.3e}",
        flush=True,
    )

    # Save unified Dev signal parquets + sleeve_catalog.json
    h1_out = data_path / "dev_h1_sleeve_signals.parquet"
    m15_out = data_path / "dev_m15_sleeve_signals.parquet"
    cat_out = data_path / "sleeve_catalog.json"

    h1_dev.to_parquet(h1_out, index=False)
    m15_dev.to_parquet(m15_out, index=False)

    cat_payload = {
        "firewall": {
            "holdout_sealed_from_utc": dev_cutoff.isoformat(),
            "h1_dev_rows": int(len(h1_dev)),
            "h1_dev_span": f"{h1_dev['ny_date'].iloc[0]}..{h1_dev['ny_date'].iloc[-1]}",
            "h1_max_time_utc": h1_dev["time"].max().isoformat(),
            "m15_dev_rows": int(len(m15_dev)),
            "m15_dev_span": f"{m15_dev['ny_date'].iloc[0]}..{m15_dev['ny_date'].iloc[-1]}",
            "m15_max_time_utc": m15_dev["time"].max().isoformat(),
        },
        "verification": {
            "parity_vs_stage2_max_abs_diff": float(max_par_diff),
            "parity_cols": parity_stats,
            "truncation_causality_end_ts": trunc_end,
            "causality_h1_max_abs_diff": float(max_h1_caus),
            "causality_m15_max_abs_diff": float(max_m15_caus),
        },
        "signal_counts_dev": {
            **{k: int((h1_dev[k] != 0).sum()) for k in [
                "sig_t1", "sig_t1_d24", "sig_t3", "sig_t2", "sig_uso_80h",
                "sig_c1", "sig_c1_t60", "sig_c1_hmm", "sig_c2", "sig_c2_m1d",
            ]},
            **{k: int((m15_dev[k] != 0).sum()) for k in [
                "sig_c2_m15_gap", "sig_e1", "sig_e1_price", "sig_e2",
            ]},
        },
        "sleeves": catalog,
    }
    cat_text = json.dumps(cat_payload, indent=2, allow_nan=False)
    cat_out.write_text(cat_text, encoding="utf-8")

    print("\nSleeve Dev Non-Zero Signal Counts:", flush=True)
    for k, cnt in cat_payload["signal_counts_dev"].items():
        info = catalog[k]
        print(f"  {k:<16} [{info['regime_tag']:<9} | {info['timeframe']:<3} | ML={str(info['is_wf_ml']):<5}] : {cnt:5d} bars | {info['full_name']}", flush=True)
    print(f"\nSaved:\n  - {h1_out}\n  - {m15_out}\n  - {cat_out} ({len(cat_text):,} bytes)\nCompleted in {time.time() - t0:.1f}s.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified Causal USO Dual-Regime + EIA Sleeve Signal Library")
    parser.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--build-dev", action="store_true", help="Build Dev (<2024-07-01) sleeve parquets + verify parity & causality")
    args = parser.parse_args()

    if args.build_dev:
        run_build_dev(args.data_dir)
    else:
        print(f"SLEEVE_CATALOG loaded ({len(SLEEVE_CATALOG)} sleeves). Run with --build-dev to build & verify Dev signals.")


if __name__ == "__main__":
    main()
