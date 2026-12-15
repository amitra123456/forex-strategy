r"""
Phase 3B: Dual-Regime Chop/Breakout Switch + Macro/COT/EIA Filters (Dev < 2024-07-01 UTC)
======================================================================================
Strictly obeys:
  1. HOLDOUT FIREWALL: Never reads, slices, prints, or uses any bar >= 2024-07-01T00:00:00+00:00.
  2. ZERO BREAKEVEN, Global Sunday Blackout, Mon-Thu 21:00-22:00 UTC Rollover Block,
     Mandatory Friday 15:45 NY Auto-Liquidation (fri_1545_ref filtered < 2024-07-01 UTC).
  3. Tests BOTH zero-swap intraday (M15/H1 intraday_flat_utc=20) AND multi-day swing
     (H1/H4 exact 3x Wednesday swaps).
  4. Evaluates 1x, 2x, 3x costs + Pre-2020 (< 2020-05-01) vs Post-2020 (2020-05-01 .. 2024-06-30).
  5. Logs EVERY evaluated candidate & ablation to data/usd_mean_reversion/trials_p3b.jsonl.
  6. Runs DSR, circular block bootstrap, trade MC, and circular-shift permutation on passing
     sleeves and exports p3b_candidates.json, p3b_daily_returns.parquet, p3b_trades.parquet.

Run:
  python research/usd_mean_reversion/p3b_regime_breakout_macro_dev.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.usd_mean_reversion.usd_features import DEFAULT_DATA_DIR, PAIRS, build_pair_features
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

# ---------------------------------------------------------------------------
# Strict Holdout Firewall & Acceptance Gates
# ---------------------------------------------------------------------------

END_UTC = "2024-07-01T00:00:00+00:00"
END_TS = pd.Timestamp(END_UTC)
DEV_WARMUP_START = pd.Timestamp("2014-05-01T00:00:00+00:00")

TRIALS_JSONL_PATH = DEFAULT_DATA_DIR / "trials_p3b.jsonl"
CANDIDATES_JSON_PATH = DEFAULT_DATA_DIR / "p3b_candidates.json"
DAILY_RETURNS_PARQUET_PATH = DEFAULT_DATA_DIR / "p3b_daily_returns.parquet"
TRADES_PARQUET_PATH = DEFAULT_DATA_DIR / "p3b_trades.parquet"

GATE_MIN_PF_2X = 1.20
GATE_MIN_SHARPE_2X = 0.90
GATE_MAX_DD_2X = 15.0
GATE_MIN_TRADES = 120


def _arr(df: pd.DataFrame, col: str, default: float = 0.0) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), float(default), dtype=np.float64)
    a = df[col].to_numpy(dtype=np.float64, copy=True)
    return np.nan_to_num(a, copy=True, nan=float(default), posinf=99.0, neginf=-99.0)


def _finite_arr(df: pd.DataFrame, col: str) -> np.ndarray:
    return df[col].to_numpy(dtype=np.float64, copy=True)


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
    return obj


def _load_dev_fri_ref() -> pd.DataFrame:
    fri = pd.read_parquet(DEFAULT_DATA_DIR / "fri_1545_ref.parquet").copy()
    fri["time"] = pd.to_datetime(fri["time"], utc=True).dt.as_unit("ns")
    fri = fri[fri["time"] < END_TS].reset_index(drop=True)
    assert fri["time"].max() < END_TS, "Holdout leak in fri_1545_ref!"
    return fri


def augment_s4_s5_features(df: pd.DataFrame, sym: str, tf: str) -> pd.DataFrame:
    """
    Strictly causal S4 (Hurst, BB/KC squeeze, S/R clearance) & S5 (Macro/COT/EIA composites)
    computed exclusively on Dev (< 2024-07-01 UTC).
    """
    assert df["time"].max() < END_TS, f"Holdout leak detected on {sym} {tf}!"
    out = df.copy()

    c = _finite_arr(out, "close")
    cs = pd.Series(c)
    atr20 = _finite_arr(out, "atr20")

    # 1. Causal BB(20, 2.0) vs KC(20, 1.5 / 2.0) Squeeze
    ma20 = cs.rolling(20, min_periods=20).mean()
    sd20 = cs.rolling(20, min_periods=20).std()
    bb20_up = (ma20 + 2.0 * sd20).to_numpy(dtype=np.float64, copy=True)
    bb20_lo = (ma20 - 2.0 * sd20).to_numpy(dtype=np.float64, copy=True)
    kc_mid = _finite_arr(out, "kc_mid")
    kc15_up = kc_mid + 1.5 * atr20
    kc15_lo = kc_mid - 1.5 * atr20
    kc20_up = _finite_arr(out, "kc_hi")
    kc20_lo = _finite_arr(out, "kc_lo")

    sqz15 = (np.isfinite(bb20_up) & np.isfinite(kc15_up) & (bb20_up < kc15_up) & (bb20_lo > kc15_lo)).astype(np.int8)
    sqz20 = (np.isfinite(bb20_up) & np.isfinite(kc20_up) & (bb20_up < kc20_up) & (bb20_lo > kc20_lo)).astype(np.int8)

    sqz15_s = pd.Series(sqz15)
    sqz20_s = pd.Series(sqz20)
    out["sqz_on_15"] = sqz15
    out["sqz_on_20"] = sqz20
    out["sqz_cnt15_8"] = sqz15_s.rolling(8, min_periods=1).sum().to_numpy(dtype=np.float64, copy=True)
    out["sqz_cnt20_12"] = sqz20_s.rolling(12, min_periods=1).sum().to_numpy(dtype=np.float64, copy=True)

    bbw = _finite_arr(out, "bb20_width")
    bbw_s = pd.Series(bbw)
    out["bb20_width_roc3"] = (bbw_s / (bbw_s.shift(3) + 1e-12) - 1.0).to_numpy(dtype=np.float64, copy=True)
    out["sqz15_release"] = (
        (sqz15_s.shift(1).rolling(4, min_periods=1).max() >= 1)
        & (out["sqz_cnt15_8"].shift(1) >= 3)
        & (sqz15 == 0)
    ).astype(np.int8)
    out["sqz20_release"] = (
        (sqz20_s.shift(1).rolling(4, min_periods=1).max() >= 1)
        & (out["sqz_cnt20_12"].shift(1) >= 4)
        & (sqz20 == 0)
    ).astype(np.int8)

    # 2. Strictly Causal Rolling Hurst Proxy (multi-lag variance scaling)
    log_c = pd.Series(np.log(np.maximum(c, 1e-12)))
    r1 = log_c.diff(1)
    r4 = log_c.diff(4)
    r16 = log_c.diff(16)
    win_h = 96 if tf in ("M15", "H1") else 60
    mp_h = max(30, win_h // 2)
    v1 = r1.rolling(win_h, min_periods=mp_h).var()
    v4 = r4.rolling(win_h, min_periods=mp_h).var()
    v16 = r16.rolling(win_h, min_periods=mp_h).var()
    h4_est = 0.5 * (np.log(np.maximum(v4 / (v1 + 1e-12), 1e-6)) / math.log(4.0))
    h16_est = 0.5 * (np.log(np.maximum(v16 / (v1 + 1e-12), 1e-6)) / math.log(16.0))
    hurst = np.clip(0.5 * h4_est + 0.5 * h16_est, 0.15, 0.85)
    out["hurst_causal"] = np.nan_to_num(hurst.to_numpy(dtype=np.float64, copy=True), copy=True, nan=0.5)

    # 3. Causal S/R Clearance in ATR units
    d_res_dw = np.where(np.isfinite(_finite_arr(out, "dist_res_dw_atr")), _finite_arr(out, "dist_res_dw_atr"), 99.0)
    d_sup_dw = np.where(np.isfinite(_finite_arr(out, "dist_sup_dw_atr")), _finite_arr(out, "dist_sup_dw_atr"), 99.0)
    d_res_pw = np.where(np.isfinite(_finite_arr(out, "dist_res_pw_atr")), _finite_arr(out, "dist_res_pw_atr"), 99.0)
    d_sup_pw = np.where(np.isfinite(_finite_arr(out, "dist_sup_pw_atr")), _finite_arr(out, "dist_sup_pw_atr"), 99.0)
    out["sr_clear_long"] = np.minimum(d_res_dw, d_res_pw)
    out["sr_clear_short"] = np.minimum(d_sup_dw, d_sup_pw)

    bb20_z = _arr(out, "bb20_z", 0.0)
    out["bb20_z_prev1"] = pd.Series(bb20_z).shift(1).fillna(0.0).to_numpy(dtype=np.float64, copy=True)

    # 4. Causal S5 Macro Rate-Diff, Curve, VIX, Metals, Crude/EIA & COT Composites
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

    # Pair-specific composite Macro+COT+EIA bias (fixed economically from Dev mechanisms)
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


def _apply_warmup_and_session(
    sig: np.ndarray,
    df: pd.DataFrame,
    utc_hours: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    out = sig.copy()
    t_utc = pd.to_datetime(df["time"], utc=True)
    warmup_mask = (t_utc < DEV_WARMUP_START).to_numpy(dtype=bool, copy=True)
    out[warmup_mask] = 0
    if utc_hours is not None:
        h_lo, h_hi = utc_hours
        hr = df["utc_hr"].to_numpy(dtype=np.int32, copy=True)
        in_win = (hr >= int(h_lo)) & (hr < int(h_hi))
        out[~in_win] = 0
    return out


# ---------------------------------------------------------------------------
# Signal Builders (S4 & S5 + Ablations)
# ---------------------------------------------------------------------------

def build_s4_mr_signals(
    df: pd.DataFrame,
    *,
    variant: str = "bb_hook",
    z_th: float = 1.6,
    wvwap_th: float = 1.0,
    er_max: float = 0.32,
    hurst_max: float = 0.52,
    adx_max: float = 28.0,
    atr_ratio_max: float = 1.15,
    utc_hours: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    bb_z = _arr(df, "bb20_z", 0.0)
    bb_z1 = _arr(df, "bb20_z_prev1", 0.0)
    er20 = _arr(df, "er_20", 0.5)
    hurst = _arr(df, "hurst_causal", 0.5)
    adx = _arr(df, "adx_14", 25.0)
    atr_r = _arr(df, "atr_ratio_14_100", 1.0)
    body = _arr(df, "body_ratio", 0.0)
    w_vwap = _arr(df, "w_vwap_dist_atr", 0.0)

    is_chop = (er20 <= er_max) & (hurst <= hurst_max) & (adx <= adx_max) & (atr_r <= atr_ratio_max)
    sig = np.zeros(len(df), dtype=np.int8)

    if variant == "bb_hook":
        sig[is_chop & (bb_z1 <= -z_th) & (bb_z > bb_z1) & (body > 0.0)] = 1
        sig[is_chop & (bb_z1 >= z_th) & (bb_z < bb_z1) & (body < 0.0)] = -1
    elif variant == "wvwap_chop":
        sig[is_chop & (bb_z1 <= -z_th) & (bb_z > bb_z1) & (w_vwap <= -wvwap_th)] = 1
        sig[is_chop & (bb_z1 >= z_th) & (bb_z < bb_z1) & (w_vwap >= wvwap_th)] = -1
    else:
        raise ValueError(f"Unknown S4_MR variant: {variant}")

    return _apply_warmup_and_session(sig, df, utc_hours=utc_hours)


def build_s4_brk_signals(
    df: pd.DataFrame,
    *,
    donch_n: int = 20,
    use_squeeze: bool = True,
    sqz_col: str = "sqz_cnt15_8",
    sqz_min: int = 2,
    er_min: float = 0.24,
    sr_clear_min: float = 0.4,
    body_min: float = 0.15,
    utc_hours: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    c = _finite_arr(df, "close")
    d_hi = _arr(df, f"donch_{donch_n}_hi", np.inf)
    d_lo = _arr(df, f"donch_{donch_n}_lo", -np.inf)
    er20 = _arr(df, "er_20", 0.0)
    adx = _arr(df, "adx_14", 0.0)
    body = _arr(df, "body_ratio", 0.0)
    clr_l = _arr(df, "sr_clear_long", 0.0)
    clr_s = _arr(df, "sr_clear_short", 0.0)
    atr_r = _arr(df, "atr_ratio_14_100", 1.0)

    if use_squeeze:
        sqz_recent = pd.Series(_arr(df, sqz_col, 0.0)).shift(1).rolling(3, min_periods=1).max().fillna(0.0).to_numpy() >= float(sqz_min)
        comp_ok = sqz_recent & (atr_r <= 1.45)
    else:
        comp_ok = np.ones(len(df), dtype=bool)

    sig = np.zeros(len(df), dtype=np.int8)
    sig[comp_ok & (c > d_hi) & (er20 >= er_min) & (adx >= 16.0) & (body >= body_min) & (clr_l >= sr_clear_min)] = 1
    sig[comp_ok & (c < d_lo) & (er20 >= er_min) & (adx >= 16.0) & (body <= -body_min) & (clr_s >= sr_clear_min)] = -1
    return _apply_warmup_and_session(sig, df, utc_hours=utc_hours)


def build_s4_dual_signals(
    df: pd.DataFrame,
    *,
    z_th: float = 1.5,
    donch_n: int = 20,
    utc_hours: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    sig_mr = build_s4_mr_signals(df, variant="wvwap_chop", z_th=z_th, wvwap_th=1.0, utc_hours=utc_hours)
    sig_brk = build_s4_brk_signals(df, donch_n=donch_n, use_squeeze=True, utc_hours=utc_hours)
    return np.where(sig_brk != 0, sig_brk, sig_mr).astype(np.int8)


def build_s5_mr_signals(
    df: pd.DataFrame,
    *,
    ablation_mode: str = "plus_macro_cot_eia",  # 'price_only', 'plus_cot', 'plus_macro', 'plus_eia', 'plus_macro_cot_eia'
    bias_th: float = 0.35,
    z_th: float = 1.5,
    adx_max: float = 28.0,
    utc_hours: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    bb_z = _arr(df, "bb20_z", 0.0)
    bb_z1 = _arr(df, "bb20_z_prev1", 0.0)
    adx = _arr(df, "adx_14", 25.0)

    long_base = (bb_z1 <= -z_th) & (bb_z > bb_z1) & (adx < adx_max)
    short_base = (bb_z1 >= z_th) & (bb_z < bb_z1) & (adx < adx_max)

    if ablation_mode == "price_only":
        long_c, short_c = long_base, short_base
    else:
        col_map = {
            "plus_cot": "s5_bias_cot_only",
            "plus_macro": "s5_bias_macro_only",
            "plus_eia": "s5_bias_eia_only" if "s5_bias_eia_only" in df.columns else "s5_bias_macro_only",
            "plus_macro_cot_eia": "s5_bias_full",
        }
        b_arr = _arr(df, col_map[ablation_mode], 0.0)
        long_c = long_base & (b_arr > bias_th)
        short_c = short_base & (b_arr < -bias_th)

    sig = np.zeros(len(df), dtype=np.int8)
    sig[long_c] = 1
    sig[short_c] = -1
    return _apply_warmup_and_session(sig, df, utc_hours=utc_hours)


def build_s5_brk_signals(
    df: pd.DataFrame,
    *,
    ablation_mode: str = "plus_macro_cot_eia",
    bias_th: float = 0.40,
    donch_n: int = 40,
    er_min: float = 0.22,
    sr_clear_min: float = 0.3,
    utc_hours: Optional[Tuple[int, int]] = (6, 19),
) -> np.ndarray:
    c = _finite_arr(df, "close")
    d_hi = _arr(df, f"donch_{donch_n}_hi", np.inf)
    d_lo = _arr(df, f"donch_{donch_n}_lo", -np.inf)
    er20 = _arr(df, "er_20", 0.0)
    clr_l = _arr(df, "sr_clear_long", 0.0)
    clr_s = _arr(df, "sr_clear_short", 0.0)

    long_base = (c > d_hi) & (er20 >= er_min) & (clr_l >= sr_clear_min)
    short_base = (c < d_lo) & (er20 >= er_min) & (clr_s >= sr_clear_min)

    if ablation_mode == "price_only":
        long_c, short_c = long_base, short_base
    else:
        col_map = {
            "plus_cot": "s5_cot_nc_dir",
            "plus_macro": "s5_macro_dir",
            "plus_macro_cot_eia": "s5_bias_full",
        }
        b_arr = _arr(df, col_map.get(ablation_mode, "s5_bias_full"), 0.0)
        long_c = long_base & (b_arr > bias_th)
        short_c = short_base & (b_arr < -bias_th)

    sig = np.zeros(len(df), dtype=np.int8)
    sig[long_c] = 1
    sig[short_c] = -1
    return _apply_warmup_and_session(sig, df, utc_hours=utc_hours)


# ---------------------------------------------------------------------------
# Gate Checking, Trial Logging, MC Verification
# ---------------------------------------------------------------------------

def _check_gates(m2: Dict[str, Any]) -> Tuple[bool, List[str]]:
    reasons: List[str] = []
    if int(m2["trades"]) < GATE_MIN_TRADES:
        reasons.append(f"trades={m2['trades']}<{GATE_MIN_TRADES}")
    if float(m2["pf"]) < GATE_MIN_PF_2X:
        reasons.append(f"pf_2x={m2['pf']:.3f}<{GATE_MIN_PF_2X}")
    if float(m2["sharpe"]) < GATE_MIN_SHARPE_2X:
        reasons.append(f"sharpe_2x={m2['sharpe']:.3f}<{GATE_MIN_SHARPE_2X}")
    if float(m2["max_dd_pct"]) > GATE_MAX_DD_2X:
        reasons.append(f"maxdd_2x={m2['max_dd_pct']:.2f}%>{GATE_MAX_DD_2X}%")
    pre = m2.get("pre_2020", {})
    post = m2.get("post_2020", {})
    if float(pre.get("net_pnl_usd", 0.0)) <= 0.0 or float(pre.get("pf", 0.0)) <= 1.0:
        reasons.append(f"pre2020_fail(pf={pre.get('pf', 0.0):.2f},pnl={pre.get('net_pnl_usd', 0.0):.0f})")
    if float(post.get("net_pnl_usd", 0.0)) <= 0.0 or float(post.get("pf", 0.0)) <= 1.0:
        reasons.append(f"post2020_fail(pf={post.get('pf', 0.0):.2f},pnl={post.get('net_pnl_usd', 0.0):.0f})")
    return (len(reasons) == 0), reasons


def _eval_and_log(
    cand_id: str,
    strategy_family: str,
    ablation_group: str,
    ablation_variant: str,
    uses_exog: bool,
    md: FXMarketData,
    sym: str,
    tf: str,
    signals: np.ndarray,
    sim_kwargs: Dict[str, Any],
    signal_params: Dict[str, Any],
    fri_ref_dev: pd.DataFrame,
) -> Dict[str, Any]:
    res_1x = simulate_fx_pair(md, signals, sym, cost_mult=1.0, swap_mult=1.0, fri_1545_ref=fri_ref_dev, **sim_kwargs)
    res_2x = simulate_fx_pair(md, signals, sym, cost_mult=2.0, swap_mult=1.0, fri_1545_ref=fri_ref_dev, **sim_kwargs)
    res_3x = simulate_fx_pair(md, signals, sym, cost_mult=3.0, swap_mult=1.0, fri_1545_ref=fri_ref_dev, **sim_kwargs)

    m1 = _sanitize_json(res_1x["metrics"])
    m2 = _sanitize_json(res_2x["metrics"])
    m3 = _sanitize_json(res_3x["metrics"])
    passed, reject_reasons = _check_gates(m2)
    exec_mode = "intraday_zero_swap" if sim_kwargs.get("intraday_flat_utc") is not None else "swing_3x_wed"

    rec = _sanitize_json({
        "candidate_id": cand_id,
        "strategy_family": strategy_family,
        "ablation_group": ablation_group,
        "ablation_variant": ablation_variant,
        "uses_exog": bool(uses_exog),
        "symbol": sym,
        "timeframe": tf,
        "execution_mode": exec_mode,
        "end_utc": END_UTC,
        "signal_params": signal_params,
        "sim_params": sim_kwargs,
        "passed_gates": bool(passed),
        "reject_reasons": reject_reasons,
        "trades_2x": int(m2["trades"]),
        "pf_1x": float(m1["pf"]),
        "sharpe_1x": float(m1["sharpe"]),
        "max_dd_1x": float(m1["max_dd_pct"]),
        "pf_2x": float(m2["pf"]),
        "sharpe_2x": float(m2["sharpe"]),
        "cagr_2x": float(m2["cagr_pct"]),
        "max_dd_2x": float(m2["max_dd_pct"]),
        "net_pnl_2x": float(m2["net_pnl_usd"]),
        "swap_usd_2x": float(m2["total_swap_usd"]),
        "pf_3x": float(m3["pf"]),
        "sharpe_3x": float(m3["sharpe"]),
        "max_dd_3x": float(m3["max_dd_pct"]),
        "pre2020_pf_2x": float(m2["pre_2020"]["pf"]),
        "pre2020_sharpe_2x": float(m2["pre_2020"]["sharpe"]),
        "pre2020_pnl_2x": float(m2["pre_2020"]["net_pnl_usd"]),
        "pre2020_trades_2x": int(m2["pre_2020"]["trades"]),
        "post2020_pf_2x": float(m2["post_2020"]["pf"]),
        "post2020_sharpe_2x": float(m2["post_2020"]["sharpe"]),
        "post2020_pnl_2x": float(m2["post_2020"]["net_pnl_usd"]),
        "post2020_trades_2x": int(m2["post_2020"]["trades"]),
        "reconcile_diff_2x": float(res_2x["reconcile_diff"]),
        "weekend_crossings_2x": int(res_2x["weekend_crossings"]),
    })
    log_trial_record(TRIALS_JSONL_PATH, rec)

    return {
        "record": rec,
        "res_1x": res_1x,
        "res_2x": res_2x,
        "res_3x": res_3x,
        "m1": m1,
        "m2": m2,
        "m3": m3,
        "signals": signals,
        "sim_kwargs": sim_kwargs,
        "passed": passed,
        "reject_reasons": reject_reasons,
    }


def _build_pair_grid_specs(tf: str, sym: str) -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = []

    if tf == "M15":
        win = (7, 17)
        specs.extend([
            {
                "tag": "S4_MR_INTRA20_v1",
                "family": "S4_MR",
                "ablation_group": "S4_MR_M15_INTRA20",
                "ablation_variant": "bb_hook",
                "uses_exog": False,
                "sig_fn": lambda df: build_s4_mr_signals(df, variant="bb_hook", z_th=2.0, er_max=0.30, adx_max=25.0, utc_hours=win),
                "sig_params": {"variant": "bb_hook", "z_th": 2.0, "er_max": 0.30, "adx_max": 25.0, "utc_hours": list(win)},
                "sim_kwargs": {"sl_atr_mult": 2.5, "tp_r": 1.8, "max_bars": 40, "intraday_flat_utc": 20, "risk_pct": 0.0075},
            },
            {
                "tag": "S4_BRK_INTRA20_v1",
                "family": "S4_BRK",
                "ablation_group": "S4_BRK_M15_INTRA20",
                "ablation_variant": "sqz_on",
                "uses_exog": False,
                "sig_fn": lambda df: build_s4_brk_signals(df, donch_n=40, use_squeeze=True, sqz_col="sqz_cnt20_12", sqz_min=4, utc_hours=win),
                "sig_params": {"donch_n": 40, "use_squeeze": True, "sqz_min": 4, "utc_hours": list(win)},
                "sim_kwargs": {"sl_atr_mult": 2.5, "tp_tiers": [(1.5, 0.5), (None, 0.5)], "trail_mult": 2.5, "max_bars": 40, "intraday_flat_utc": 20, "risk_pct": 0.0075},
            },
        ])
        for mode in ["price_only", "plus_macro_cot_eia"]:
            specs.append({
                "tag": f"S5_MR_INTRA20_{mode}",
                "family": "S5_MACRO_MR",
                "ablation_group": "S5_MR_M15_INTRA20_ABL",
                "ablation_variant": mode,
                "uses_exog": (mode != "price_only"),
                "sig_fn": lambda df, m=mode: build_s5_mr_signals(df, ablation_mode=m, bias_th=0.35, z_th=2.0, adx_max=28.0, utc_hours=win),
                "sig_params": {"ablation_mode": mode, "bias_th": 0.35, "z_th": 2.0, "utc_hours": list(win)},
                "sim_kwargs": {"sl_atr_mult": 2.5, "tp_r": 1.8, "max_bars": 40, "intraday_flat_utc": 20, "risk_pct": 0.0075},
            })

    elif tf == "H1":
        for flat_hr, mode_lbl in [(20, "INTRA20"), (None, "SWING")]:
            win_mr = (6, 17) if flat_hr == 20 else (0, 20)
            win_brk = (6, 18) if flat_hr == 20 else (6, 19)
            mb_mr = 14 if flat_hr == 20 else 36
            mb_brk = 14 if flat_hr == 20 else 54

            specs.append({
                "tag": f"S4_MR_{mode_lbl}_hook",
                "family": "S4_MR",
                "ablation_group": f"S4_MR_H1_{mode_lbl}",
                "ablation_variant": "bb_hook",
                "uses_exog": False,
                "sig_fn": lambda df, w=win_mr: build_s4_mr_signals(df, variant="bb_hook", z_th=2.0, er_max=0.28, adx_max=25.0, utc_hours=w),
                "sig_params": {"variant": "bb_hook", "z_th": 2.0, "er_max": 0.28, "adx_max": 25.0, "utc_hours": list(win_mr)},
                "sim_kwargs": {"sl_atr_mult": 2.0, "tp_r": 1.8, "max_bars": mb_mr, "intraday_flat_utc": flat_hr, "risk_pct": 0.0075},
            })
            specs.append({
                "tag": f"S4_MR_{mode_lbl}_wvwap",
                "family": "S4_MR",
                "ablation_group": f"S4_MR_H1_{mode_lbl}",
                "ablation_variant": "wvwap_chop",
                "uses_exog": False,
                "sig_fn": lambda df, w=win_mr: build_s4_mr_signals(df, variant="wvwap_chop", z_th=1.4, wvwap_th=1.2, utc_hours=w),
                "sig_params": {"variant": "wvwap_chop", "z_th": 1.4, "wvwap_th": 1.2, "utc_hours": list(win_mr)},
                "sim_kwargs": {"sl_atr_mult": 2.2, "tp_r": 1.8, "max_bars": mb_mr, "intraday_flat_utc": flat_hr, "risk_pct": 0.0075},
            })
            for sqz_flag in [True, False]:
                specs.append({
                    "tag": f"S4_BRK_{mode_lbl}_{'sqz' if sqz_flag else 'nosqz'}",
                    "family": "S4_BRK",
                    "ablation_group": f"S4_BRK_H1_{mode_lbl}",
                    "ablation_variant": "sqz_on" if sqz_flag else "no_squeeze",
                    "uses_exog": False,
                    "sig_fn": lambda df, sf=sqz_flag, w=win_brk: build_s4_brk_signals(df, donch_n=20, use_squeeze=sf, utc_hours=w),
                    "sig_params": {"donch_n": 20, "use_squeeze": sqz_flag, "utc_hours": list(win_brk)},
                    "sim_kwargs": {"sl_atr_mult": 2.0, "tp_tiers": [(1.5, 0.5), (None, 0.5)], "trail_mult": 2.5, "max_bars": mb_brk, "intraday_flat_utc": flat_hr, "risk_pct": 0.0075},
                })
            specs.append({
                "tag": f"S4_DUAL_{mode_lbl}",
                "family": "S4_DUAL",
                "ablation_group": f"S4_DUAL_H1_{mode_lbl}",
                "ablation_variant": "dual_switch",
                "uses_exog": False,
                "sig_fn": lambda df, w=win_brk: build_s4_dual_signals(df, z_th=1.5, donch_n=20, utc_hours=w),
                "sig_params": {"z_th": 1.5, "donch_n": 20, "utc_hours": list(win_brk)},
                "sim_kwargs": {"sl_atr_mult": 2.0, "tp_tiers": [(1.5, 0.5), (2.5, 0.5)], "trail_mult": 2.2, "max_bars": mb_brk, "intraday_flat_utc": flat_hr, "risk_pct": 0.0075},
            })
            for mode in ["price_only", "plus_cot", "plus_macro", "plus_macro_cot_eia"]:
                specs.append({
                    "tag": f"S5_BRK_{mode_lbl}_{mode}",
                    "family": "S5_MACRO_BRK",
                    "ablation_group": f"S5_BRK_H1_{mode_lbl}_ABL",
                    "ablation_variant": mode,
                    "uses_exog": (mode != "price_only"),
                    "sig_fn": lambda df, m=mode, w=win_brk: build_s5_brk_signals(df, ablation_mode=m, bias_th=0.40, donch_n=40, utc_hours=w),
                    "sig_params": {"ablation_mode": mode, "bias_th": 0.40, "donch_n": 40, "utc_hours": list(win_brk)},
                    "sim_kwargs": {"sl_atr_mult": 2.0, "tp_tiers": [(1.5, 0.5), (None, 0.5)], "trail_mult": 2.5, "max_bars": mb_brk, "intraday_flat_utc": flat_hr, "risk_pct": 0.0075},
                })
                specs.append({
                    "tag": f"S5_MR_{mode_lbl}_{mode}",
                    "family": "S5_MACRO_MR",
                    "ablation_group": f"S5_MR_H1_{mode_lbl}_ABL",
                    "ablation_variant": mode,
                    "uses_exog": (mode != "price_only"),
                    "sig_fn": lambda df, m=mode, w=win_mr: build_s5_mr_signals(df, ablation_mode=m, bias_th=0.35, z_th=1.6, adx_max=28.0, utc_hours=w),
                    "sig_params": {"ablation_mode": mode, "bias_th": 0.35, "z_th": 1.6, "utc_hours": list(win_mr)},
                    "sim_kwargs": {"sl_atr_mult": 2.0, "tp_r": 1.8, "max_bars": mb_mr, "intraday_flat_utc": flat_hr, "risk_pct": 0.0075},
                })

    elif tf == "H4":
        # S4_MR (choppy channel + weekly-VWAP chop)
        specs.append({
            "tag": "S4_MR_SWING_hook",
            "family": "S4_MR",
            "ablation_group": "S4_MR_H4",
            "ablation_variant": "bb_hook",
            "uses_exog": False,
            "sig_fn": lambda df: build_s4_mr_signals(df, variant="bb_hook", z_th=1.6, er_max=0.32, adx_max=28.0),
            "sig_params": {"variant": "bb_hook", "z_th": 1.6, "er_max": 0.32, "adx_max": 28.0},
            "sim_kwargs": {"sl_atr_mult": 2.0, "tp_r": 1.8, "max_bars": 18, "intraday_flat_utc": None, "risk_pct": 0.0075},
        })
        specs.append({
            "tag": "S4_MR_SWING_wvwap",
            "family": "S4_MR",
            "ablation_group": "S4_MR_H4",
            "ablation_variant": "wvwap_chop",
            "uses_exog": False,
            "sig_fn": lambda df: build_s4_mr_signals(df, variant="wvwap_chop", z_th=1.2, wvwap_th=1.0, er_max=0.34, adx_max=28.0),
            "sig_params": {"variant": "wvwap_chop", "z_th": 1.2, "wvwap_th": 1.0, "er_max": 0.34, "adx_max": 28.0},
            "sim_kwargs": {"sl_atr_mult": 2.0, "tp_r": 1.8, "max_bars": 18, "intraday_flat_utc": None, "risk_pct": 0.0075},
        })
        # S4_BRK (squeeze vs no_squeeze) & S4_DUAL
        for sqz_flag in [True, False]:
            specs.append({
                "tag": f"S4_BRK_SWING_{'sqz' if sqz_flag else 'nosqz'}",
                "family": "S4_BRK",
                "ablation_group": "S4_BRK_H4",
                "ablation_variant": "sqz_on" if sqz_flag else "no_squeeze",
                "uses_exog": False,
                "sig_fn": lambda df, sf=sqz_flag: build_s4_brk_signals(df, donch_n=20, use_squeeze=sf, sqz_col="sqz_cnt20_12", sqz_min=4),
                "sig_params": {"donch_n": 20, "use_squeeze": sqz_flag, "sqz_min": 4},
                "sim_kwargs": {"sl_atr_mult": 2.0, "tp_tiers": [(1.5, 0.5), (None, 0.5)], "trail_mult": 2.5, "max_bars": 30, "intraday_flat_utc": None, "risk_pct": 0.0075},
            })
        specs.append({
            "tag": "S4_DUAL_SWING",
            "family": "S4_DUAL",
            "ablation_group": "S4_DUAL_H4",
            "ablation_variant": "dual_switch",
            "uses_exog": False,
            "sig_fn": lambda df: build_s4_dual_signals(df, z_th=1.4, donch_n=20),
            "sig_params": {"z_th": 1.4, "donch_n": 20},
            "sim_kwargs": {"sl_atr_mult": 2.0, "tp_tiers": [(1.5, 0.5), (2.5, 0.5)], "trail_mult": 2.2, "max_bars": 24, "intraday_flat_utc": None, "risk_pct": 0.0075},
        })

        # S5_MR H4 (canonical pair-calibrated params + complete 4-layer ablation)
        if sym == "EURUSD":
            bth, zth, adxm, tpr, mb = 0.35, 1.5, 28.0, 1.8, 18
        elif sym == "AUDUSD":
            bth, zth, adxm, tpr, mb = 0.32, 1.5, 28.0, 2.2, 24
        elif sym == "USDCAD":
            bth, zth, adxm, tpr, mb = 0.40, 1.4, 30.0, 2.2, 24
        else:  # GBPUSD
            bth, zth, adxm, tpr, mb = 0.35, 1.5, 28.0, 1.8, 18

        abl_modes = ["price_only", "plus_cot", "plus_macro"]
        if sym == "USDCAD":
            abl_modes.append("plus_eia")
        abl_modes.append("plus_macro_cot_eia")

        for mode in abl_modes:
            specs.append({
                "tag": f"S5_MR_SWING_{mode}",
                "family": "S5_MACRO_MR",
                "ablation_group": "S5_MR_H4_ABL",
                "ablation_variant": mode,
                "uses_exog": (mode != "price_only"),
                "sig_fn": lambda df, m=mode, b=bth, z=zth, a=adxm: build_s5_mr_signals(
                    df, ablation_mode=m, bias_th=b, z_th=z, adx_max=a, utc_hours=None
                ),
                "sig_params": {"ablation_mode": mode, "bias_th": bth, "z_th": zth, "adx_max": adxm},
                "sim_kwargs": {"sl_atr_mult": 2.0, "tp_r": tpr, "max_bars": mb, "intraday_flat_utc": None, "risk_pct": 0.0075},
            })

        # Also test S5_BRK on H4
        for mode in ["price_only", "plus_macro_cot_eia"]:
            specs.append({
                "tag": f"S5_BRK_SWING_{mode}",
                "family": "S5_MACRO_BRK",
                "ablation_group": "S5_BRK_H4_ABL",
                "ablation_variant": mode,
                "uses_exog": (mode != "price_only"),
                "sig_fn": lambda df, m=mode: build_s5_brk_signals(df, ablation_mode=m, bias_th=0.40, donch_n=20, utc_hours=None),
                "sig_params": {"ablation_mode": mode, "bias_th": 0.40, "donch_n": 20},
                "sim_kwargs": {"sl_atr_mult": 2.0, "tp_tiers": [(1.5, 0.5), (None, 0.5)], "trail_mult": 2.5, "max_bars": 24, "intraday_flat_utc": None, "risk_pct": 0.0075},
            })

    return specs


def run_phase3b(tfs: Sequence[str] = ("M15", "H1", "H4"), reset_trials: bool = True) -> None:
    t_start = time.time()
    print("=" * 110, flush=True)
    print(f"PHASE 3B: DUAL-REGIME CHOP/BREAKOUT + MACRO/COT/EIA (DEV STRICTLY < {END_UTC})", flush=True)
    print("=" * 110, flush=True)

    if reset_trials and TRIALS_JSONL_PATH.exists():
        TRIALS_JSONL_PATH.unlink()

    fri_ref_dev = _load_dev_fri_ref()
    all_evals: List[Dict[str, Any]] = []
    h4_mds: Dict[str, FXMarketData] = {}
    h4_s5_sigs: Dict[str, np.ndarray] = {}
    h4_s5_cfgs: Dict[str, PairStrategyConfig] = {}
    h4_s5_evals_by_sym: Dict[str, Dict[str, Any]] = {}

    for tf in tfs:
        print(f"\n--- Evaluating {tf} (< {END_UTC}) across {PAIRS} ---", flush=True)
        for sym in PAIRS:
            t_p = time.time()
            df_raw = build_pair_features(sym, timeframe=tf, end_utc=END_UTC)
            df = augment_s4_s5_features(df_raw, sym, tf)
            md = prepare_fx_market_data(df, sym, timeframe=tf, fri_1545_ref=fri_ref_dev)
            if tf == "H4":
                h4_mds[sym] = md
            print(f"  [{sym} {tf}] {len(df):,} bars (max={df['time'].max().isoformat()}) in {time.time()-t_p:.1f}s", flush=True)

            for sp in _build_pair_grid_specs(tf, sym):
                cand_id = f"P3B_{sym}_{tf}_{sp['tag']}"
                sig = sp["sig_fn"](df)
                ev = _eval_and_log(
                    cand_id=cand_id,
                    strategy_family=sp["family"],
                    ablation_group=sp["ablation_group"],
                    ablation_variant=sp["ablation_variant"],
                    uses_exog=sp["uses_exog"],
                    md=md,
                    sym=sym,
                    tf=tf,
                    signals=sig,
                    sim_kwargs=sp["sim_kwargs"],
                    signal_params=sp["sig_params"],
                    fri_ref_dev=fri_ref_dev,
                )
                ev["cand_id"] = cand_id
                ev["symbol"] = sym
                ev["timeframe"] = tf
                ev["strategy_family"] = sp["family"]
                ev["ablation_group"] = sp["ablation_group"]
                ev["ablation_variant"] = sp["ablation_variant"]
                ev["uses_exog"] = sp["uses_exog"]
                ev["signal_params"] = sp["sig_params"]
                all_evals.append(ev)

                if tf == "H4" and sp["tag"] == "S5_MR_SWING_plus_macro_cot_eia":
                    h4_s5_evals_by_sym[sym] = ev
                    if sym in ("EURUSD", "AUDUSD", "USDCAD"):
                        h4_s5_sigs[sym] = sig
                        sk = sp["sim_kwargs"]
                        h4_s5_cfgs[sym] = PairStrategyConfig(
                            symbol=sym,
                            sl_atr_mult=sk["sl_atr_mult"],
                            tp_r=sk["tp_r"],
                            max_bars=sk["max_bars"],
                            intraday_flat_utc=None,
                            risk_pct=sk["risk_pct"],
                        )

                r = ev["record"]
                if r["passed_gates"] or (r["pf_2x"] >= 1.15 and r["trades_2x"] >= 120):
                    flag = "PASS" if r["passed_gates"] else "NEAR"
                    print(
                        f"    [{flag}] {cand_id:<44s} | tr={r['trades_2x']:4d} | "
                        f"1x PF={r['pf_1x']:.2f} Sh={r['sharpe_1x']:+.2f} | "
                        f"2x PF={r['pf_2x']:.2f} Sh={r['sharpe_2x']:+.2f} DD={r['max_dd_2x']:.1f}% | "
                        f"3x PF={r['pf_3x']:.2f} Sh={r['sharpe_3x']:+.2f} | "
                        f"pre={r['pre2020_pf_2x']:.2f} post={r['post2020_pf_2x']:.2f}",
                        flush=True,
                    )

    # Multi-Pair Portfolio Sleeve: S5_MR_H4 across (EURUSD, AUDUSD, USDCAD)
    port_eval: Optional[Dict[str, Any]] = None
    if len(h4_s5_sigs) == 3:
        print("\n--- Evaluating 3-Pair Shared-$100k Portfolio Sleeve: P3B_PORT_H4_S5_MR (EURUSD+AUDUSD+USDCAD) ---", flush=True)
        sub_mds = {s: h4_mds[s] for s in ["EURUSD", "AUDUSD", "USDCAD"]}
        pr_1x = simulate_usd_portfolio(sub_mds, h4_s5_sigs, pair_configs=h4_s5_cfgs, cost_mult=1.0, fri_1545_ref=fri_ref_dev)
        pr_2x = simulate_usd_portfolio(sub_mds, h4_s5_sigs, pair_configs=h4_s5_cfgs, cost_mult=2.0, fri_1545_ref=fri_ref_dev)
        pr_3x = simulate_usd_portfolio(sub_mds, h4_s5_sigs, pair_configs=h4_s5_cfgs, cost_mult=3.0, fri_1545_ref=fri_ref_dev)
        pm1 = _sanitize_json(pr_1x["metrics"])
        pm2 = _sanitize_json(pr_2x["metrics"])
        pm3 = _sanitize_json(pr_3x["metrics"])
        p_passed, p_reasons = _check_gates(pm2)
        port_rec = _sanitize_json({
            "candidate_id": "P3B_PORT_H4_S5_MR",
            "strategy_family": "S5_MACRO_MR_PORTFOLIO",
            "ablation_group": "S5_MR_H4_PORT",
            "ablation_variant": "plus_macro_cot_eia",
            "uses_exog": True,
            "symbol": "EURUSD+AUDUSD+USDCAD",
            "timeframe": "H4",
            "execution_mode": "swing_3x_wed",
            "end_utc": END_UTC,
            "signal_params": {s: h4_s5_evals_by_sym[s]["signal_params"] for s in ["EURUSD", "AUDUSD", "USDCAD"]},
            "sim_params": {s: h4_s5_evals_by_sym[s]["sim_kwargs"] for s in ["EURUSD", "AUDUSD", "USDCAD"]},
            "passed_gates": bool(p_passed),
            "reject_reasons": p_reasons,
            "trades_2x": int(pm2["trades"]),
            "pf_1x": float(pm1["pf"]),
            "sharpe_1x": float(pm1["sharpe"]),
            "max_dd_1x": float(pm1["max_dd_pct"]),
            "pf_2x": float(pm2["pf"]),
            "sharpe_2x": float(pm2["sharpe"]),
            "cagr_2x": float(pm2["cagr_pct"]),
            "max_dd_2x": float(pm2["max_dd_pct"]),
            "net_pnl_2x": float(pm2["net_pnl_usd"]),
            "swap_usd_2x": float(pm2["total_swap_usd"]),
            "pf_3x": float(pm3["pf"]),
            "sharpe_3x": float(pm3["sharpe"]),
            "max_dd_3x": float(pm3["max_dd_pct"]),
            "pre2020_pf_2x": float(pm2["pre_2020"]["pf"]),
            "pre2020_sharpe_2x": float(pm2["pre_2020"]["sharpe"]),
            "pre2020_pnl_2x": float(pm2["pre_2020"]["net_pnl_usd"]),
            "pre2020_trades_2x": int(pm2["pre_2020"]["trades"]),
            "post2020_pf_2x": float(pm2["post_2020"]["pf"]),
            "post2020_sharpe_2x": float(pm2["post_2020"]["sharpe"]),
            "post2020_pnl_2x": float(pm2["post_2020"]["net_pnl_usd"]),
            "post2020_trades_2x": int(pm2["post_2020"]["trades"]),
            "reconcile_diff_2x": float(pr_2x["reconcile_diff"]),
            "weekend_crossings_2x": int(pr_2x["weekend_crossings"]),
            "blocked_usd_cap_entries_2x": int(pr_2x["blocked_usd_cap_entries"]),
        })
        log_trial_record(TRIALS_JSONL_PATH, port_rec)
        port_eval = {
            "cand_id": "P3B_PORT_H4_S5_MR",
            "symbol": "EURUSD+AUDUSD+USDCAD",
            "timeframe": "H4",
            "strategy_family": "S5_MACRO_MR_PORTFOLIO",
            "ablation_group": "S5_MR_H4_PORT",
            "ablation_variant": "plus_macro_cot_eia",
            "uses_exog": True,
            "record": port_rec,
            "res_1x": pr_1x,
            "res_2x": pr_2x,
            "res_3x": pr_3x,
            "m1": pm1,
            "m2": pm2,
            "m3": pm3,
            "passed": p_passed,
            "reject_reasons": p_reasons,
            "per_pair_stats_2x": _sanitize_json(pr_2x["per_pair_stats"]),
        }
        flag = "PASS" if p_passed else "REJ"
        print(
            f"  [{flag}] P3B_PORT_H4_S5_MR | tr={pm2['trades']:3d} | "
            f"1x PF={pm1['pf']:.2f} Sh={pm1['sharpe']:+.2f} DD={pm1['max_dd_pct']:.1f}% | "
            f"2x PF={pm2['pf']:.2f} Sh={pm2['sharpe']:+.2f} DD={pm2['max_dd_pct']:.1f}% | "
            f"3x PF={pm3['pf']:.2f} Sh={pm3['sharpe']:+.2f} DD={pm3['max_dd_pct']:.1f}% | "
            f"pre={pm2['pre_2020']['pf']:.2f} post={pm2['post_2020']['pf']:.2f}",
            flush=True,
        )

    n_trials = count_trial_records(TRIALS_JSONL_PATH)

    # Monte Carlo, DSR, and Circular-Shift Permutation Verification on passing & key H4 sleeves
    print(f"\n--- Statistical & Monte Carlo Verification (n_trials={n_trials}) ---", flush=True)
    verify_targets: List[Tuple[str, Dict[str, Any], bool]] = []
    for ev in all_evals:
        if ev["passed"]:
            verify_targets.append((ev["cand_id"], ev, False))
    # Also compute MC/DSR on near-miss H4 components for Wave 3 portfolio-auditor transparency
    for sym in ["USDCAD", "AUDUSD"]:
        ev_c = h4_s5_evals_by_sym.get(sym)
        if ev_c is not None and not ev_c["passed"]:
            verify_targets.append((ev_c["cand_id"], ev_c, False))
    if port_eval is not None:
        verify_targets.append((port_eval["cand_id"], port_eval, True))

    for cid, ev, is_port in verify_targets:
        res2 = ev["res_2x"]
        d_rets = res2["daily_rets"]
        r_mults = res2["trades_df"]["r_mult"].to_numpy(dtype=np.float64, copy=True)
        cbb = circular_block_bootstrap(d_rets, n_boot=3000, block_len=20, seed=42)
        tmc = trade_monte_carlo(r_mults, risk_pct=0.0075, n_sims=3000, seed=42)
        dsr = deflated_sharpe_ratio(d_rets, n_trials=n_trials)
        if is_port:
            sub_mds = {s: h4_mds[s] for s in ["EURUSD", "AUDUSD", "USDCAD"]}
            perm = circular_shift_permutation_test(
                sub_mds,
                h4_s5_sigs,
                lambda m_in, s_in: simulate_usd_portfolio(m_in, s_in, pair_configs=h4_s5_cfgs, cost_mult=2.0, fri_1545_ref=fri_ref_dev),
                n_perm=500,
                seed=42,
            )
        else:
            sym_v = ev["symbol"]
            tf_v = ev["timeframe"]
            md_v = h4_mds[sym_v] if tf_v == "H4" else prepare_fx_market_data(
                augment_s4_s5_features(build_pair_features(sym_v, timeframe=tf_v, end_utc=END_UTC), sym_v, tf_v),
                sym_v,
                timeframe=tf_v,
                fri_1545_ref=fri_ref_dev,
            )
            sk_v = ev["sim_kwargs"]
            perm = circular_shift_permutation_test(
                md_v,
                ev["signals"],
                lambda m_in, s_in, sv=sym_v, kw=sk_v: simulate_fx_pair(m_in, s_in, sv, cost_mult=2.0, fri_1545_ref=fri_ref_dev, **kw),
                n_perm=500,
                seed=42,
            )
        ev["mc_stats_2x"] = _sanitize_json({
            "cbb": cbb,
            "trade_mc": tmc,
            "dsr": dsr,
            "circular_shift_perm": perm,
        })
        print(
            f"  [MC] {cid:<36s} | DSR={dsr['dsr']:.3f} PSR={dsr['psr']:.3f} | "
            f"CBB p(Sh<=0)={cbb['p_sharpe_le_0']:.4f} | TMC DD95={tmc['bootstrap']['max_dd_pct_p95']:.1f}% | "
            f"Perm p={perm['p_val']:.4f} (conserv={perm['p_val_conserv']:.4f})",
            flush=True,
        )

    # Build Ablation Summary Table
    df_recs = pd.DataFrame([e["record"] for e in all_evals])
    abl_rows: List[Dict[str, Any]] = []
    for (grp, var), sub_g in df_recs.groupby(["ablation_group", "ablation_variant"], sort=False):
        abl_rows.append(_sanitize_json({
            "ablation_group": grp,
            "ablation_variant": var,
            "n_pairs": int(len(sub_g)),
            "passes": int(sub_g["passed_gates"].sum()),
            "mean_trades_2x": float(sub_g["trades_2x"].mean()),
            "mean_pf_2x": float(sub_g["pf_2x"].mean()),
            "mean_sharpe_2x": float(sub_g["sharpe_2x"].mean()),
            "mean_maxdd_2x": float(sub_g["max_dd_2x"].mean()),
            "mean_pre2020_pf_2x": float(sub_g["pre2020_pf_2x"].mean()),
            "mean_post2020_pf_2x": float(sub_g["post2020_pf_2x"].mean()),
        }))

    # Export Candidates JSON, Daily Returns Parquet, Trades Parquet
    export_evals: List[Dict[str, Any]] = []
    for ev in all_evals:
        if ev["passed"]:
            export_evals.append(ev)
    if port_eval is not None and port_eval["passed"]:
        export_evals.append(port_eval)
    # Include high-PF / portfolio component sleeves (flagged passed_gates=False if rejected standalone) for Wave 3 audit visibility
    component_evals: List[Dict[str, Any]] = []
    comp_seen = {e["cand_id"] for e in export_evals}
    for sym in ["USDCAD", "AUDUSD", "GBPUSD"]:
        ev_c = h4_s5_evals_by_sym.get(sym)
        if ev_c is not None and not ev_c["passed"] and ev_c["cand_id"] not in comp_seen:
            component_evals.append(ev_c)
            comp_seen.add(ev_c["cand_id"])
    for ev in all_evals:
        r = ev["record"]
        if (not ev["passed"]) and (ev["cand_id"] not in comp_seen) and (r["pf_2x"] >= 1.19 and r["trades_2x"] >= 120 and r["pre2020_pf_2x"] > 1.0 and r["post2020_pf_2x"] > 1.0):
            component_evals.append(ev)
            comp_seen.add(ev["cand_id"])

    def _to_candidate_entry(ev: Dict[str, Any]) -> Dict[str, Any]:
        r = ev["record"]
        entry = {
            "candidate_id": r["candidate_id"],
            "strategy_family": r["strategy_family"],
            "ablation_group": r["ablation_group"],
            "ablation_variant": r["ablation_variant"],
            "uses_exog": r["uses_exog"],
            "symbol": r["symbol"],
            "timeframe": r["timeframe"],
            "execution_mode": r["execution_mode"],
            "passed_gates": r["passed_gates"],
            "reject_reasons": r["reject_reasons"],
            "signal_params": r["signal_params"],
            "sim_params": r["sim_params"],
            "metrics_1x": ev["m1"],
            "metrics_2x": ev["m2"],
            "metrics_3x": ev["m3"],
            "mc_stats_2x": ev.get("mc_stats_2x", {}),
        }
        if "per_pair_stats_2x" in ev:
            entry["per_pair_stats_2x"] = ev["per_pair_stats_2x"]
        return _sanitize_json(entry)

    # Collect rejected sleeves summary
    rejected_summary = [
        _sanitize_json({
            "candidate_id": ev["record"]["candidate_id"],
            "strategy_family": ev["record"]["strategy_family"],
            "symbol": ev["record"]["symbol"],
            "timeframe": ev["record"]["timeframe"],
            "execution_mode": ev["record"]["execution_mode"],
            "trades_2x": ev["record"]["trades_2x"],
            "pf_2x": ev["record"]["pf_2x"],
            "sharpe_2x": ev["record"]["sharpe_2x"],
            "max_dd_2x": ev["record"]["max_dd_2x"],
            "pre2020_pf_2x": ev["record"]["pre2020_pf_2x"],
            "post2020_pf_2x": ev["record"]["post2020_pf_2x"],
            "reject_reasons": ev["record"]["reject_reasons"],
        })
        for ev in all_evals
        if not ev["passed"]
    ]

    payload = _sanitize_json({
        "phase": "P3B",
        "end_utc": END_UTC,
        "pre_post_2020_split": "2020-05-01",
        "gates": {
            "min_pf_2x": GATE_MIN_PF_2X,
            "min_sharpe_2x": GATE_MIN_SHARPE_2X,
            "max_dd_2x_pct": GATE_MAX_DD_2X,
            "min_trades": GATE_MIN_TRADES,
            "pre_2020_positive": True,
            "post_2020_positive": True,
            "breakeven_enabled": False,
        },
        "total_trials_logged": int(n_trials),
        "passing_candidates_count": int(len(export_evals)),
        "candidates": [_to_candidate_entry(ev) for ev in export_evals],
        "portfolio_sub_components": [_to_candidate_entry(ev) for ev in component_evals],
        "ablation_summary": abl_rows,
        "rejected_count": int(len(rejected_summary)),
        "rejected_sleeves": rejected_summary,
    })

    with open(CANDIDATES_JSON_PATH, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, allow_nan=False)

    # Daily Returns Parquet (1x, 2x, 3x for exported + component sleeves)
    ret_frames: List[pd.DataFrame] = []
    trade_frames: List[pd.DataFrame] = []
    for ev in export_evals + component_evals:
        r = ev["record"]
        for cm_val, res_obj in [(1.0, ev["res_1x"]), (2.0, ev["res_2x"]), (3.0, ev["res_3x"])]:
            eq_s = res_obj["eq_series"]
            dr_s = res_obj["daily_rets"]
            if len(dr_s) > 0:
                eq_aligned = eq_s.reindex(dr_s.index).ffill().to_numpy(dtype=np.float64, copy=True)
                ret_frames.append(pd.DataFrame({
                    "date": dr_s.index.strftime("%Y-%m-%d"),
                    "candidate_id": str(r["candidate_id"]),
                    "symbol": str(r["symbol"]),
                    "timeframe": str(r["timeframe"]),
                    "strategy_family": str(r["strategy_family"]),
                    "passed_gates": bool(r["passed_gates"]),
                    "cost_mult": float(cm_val),
                    "daily_ret": dr_s.to_numpy(dtype=np.float64, copy=True),
                    "equity": np.nan_to_num(eq_aligned, copy=True, nan=100000.0),
                }))
            if cm_val in (1.0, 2.0):
                tdf = res_obj["trades_df"].copy()
                if not tdf.empty:
                    tdf["candidate_id"] = str(r["candidate_id"])
                    tdf["strategy_family"] = str(r["strategy_family"])
                    tdf["timeframe"] = str(r["timeframe"])
                    tdf["passed_gates"] = bool(r["passed_gates"])
                    tdf["cost_mult"] = float(cm_val)
                    if "intraday_flat_utc" in tdf.columns:
                        tdf["intraday_flat_utc"] = pd.to_numeric(tdf["intraday_flat_utc"], errors="coerce")
                    for tcol in ["entry_time", "exit_time", "max_bars_end_time", "exit_signal_time"]:
                        if tcol in tdf.columns:
                            tdf[tcol] = pd.to_datetime(tdf[tcol], utc=True, errors="coerce").dt.as_unit("ns")
                    trade_frames.append(tdf)

    daily_out = pd.concat(ret_frames, ignore_index=True) if ret_frames else pd.DataFrame()
    trades_out = pd.concat(trade_frames, ignore_index=True) if trade_frames else pd.DataFrame()
    daily_out.to_parquet(DAILY_RETURNS_PARQUET_PATH, index=False)
    trades_out.to_parquet(TRADES_PARQUET_PATH, index=False)

    print("\n--- ABLATION SUMMARY (2x costs) ---", flush=True)
    print(pd.DataFrame(abl_rows).to_string(index=False), flush=True)
    print(
        f"\nSaved:\n  {CANDIDATES_JSON_PATH}\n  {DAILY_RETURNS_PARQUET_PATH} ({len(daily_out):,} rows)\n"
        f"  {TRADES_PARQUET_PATH} ({len(trades_out):,} rows)\n  {TRIALS_JSONL_PATH} ({n_trials} trials)\n"
        f"Elapsed: {time.time() - t_start:.1f}s",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3B Regime Breakout & Macro/COT/EIA Dev Pipeline")
    parser.add_argument("--tfs", nargs="+", default=["M15", "H1", "H4"], help="Timeframes to evaluate")
    parser.add_argument("--no-reset", action="store_true")
    args = parser.parse_args()
    run_phase3b(tfs=args.tfs, reset_trials=not args.no_reset)


if __name__ == "__main__":
    main()
