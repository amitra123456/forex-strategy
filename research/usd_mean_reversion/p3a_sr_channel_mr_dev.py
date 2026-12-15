r"""
Phase 3A: S/R, Channel, VWAP & Squeeze Mean-Reversion (Dev < 2024-07-01 UTC)
=============================================================================
Evaluates three domain-grounded mean-reversion strategy families across
{EURUSD, GBPUSD, AUDUSD, USDCAD} on zero-swap intraday (M15/H1 with
intraday_flat_utc=20) and multi-day swing (H1/H4 with exact 3x Wed swaps):

  - S1: Daily/Weekly S/R & Donchian/Keltner Edge Fade (chop/squeeze regime,
        high-impulse expansion filtered)
  - S2: Anchored Session VWAP / Bollinger Z-Score Mean Reversion
  - S3: Volume-Clock (tick_volume RVOL/climax) + Daily/Weekly S/R Rejection

Strict Guardrails:
  1. STRICT HOLDOUT FIREWALL: `end_utc="2024-07-01T00:00:00+00:00"` everywhere.
     Never reads M5 (which begins 2025-05-23) or any bar >= 2024-07-01 UTC.
  2. Zero breakeven, Global Sunday blackout (< Mon 00:00 UTC), Mon-Thu
     21:00-22:00 UTC rollover block, Friday 15:45 NY auto-flat (`fri_1545_ref='auto'`).
  3. Evaluates 1x, 2x, 3x costs + Pre-2020 (< 2020-05-01) vs Post-2020.
  4. Logs EVERY evaluated candidate (passes and rejects) to
     `data/usd_mean_reversion/trials_p3a.jsonl` via `log_trial_record`.
  5. Exports `p3a_candidates.json`, `p3a_daily_returns.parquet`, and
     `p3a_trades.parquet` with `entry_signal`/`exit_signal` metadata.
"""

from __future__ import annotations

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

from research.usd_mean_reversion.usd_features import PAIRS, build_pair_features
from research.usd_mean_reversion.usd_sim_core import (
    FXMarketData,
    compute_fx_metrics,
    equity_to_daily_returns,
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
DATA_DIR = PROJECT_ROOT / "data" / "usd_mean_reversion"
TRIALS_JSONL = DATA_DIR / "trials_p3a.jsonl"
CANDIDATES_JSON = DATA_DIR / "p3a_candidates.json"
DAILY_RETURNS_PARQUET = DATA_DIR / "p3a_daily_returns.parquet"
TRADES_PARQUET = DATA_DIR / "p3a_trades.parquet"

# Acceptance Gates
GATE_MIN_PF_2X = 1.20
GATE_MIN_SHARPE_2X = 0.90
GATE_MAX_DD_PCT = 15.0
GATE_MIN_TRADES = 120


# ---------------------------------------------------------------------------
# CoW-Safe Array Helpers & Finite JSON Sanitization
# ---------------------------------------------------------------------------

def _col_f64(df: pd.DataFrame, col: str, nan_val: float = 0.0) -> np.ndarray:
    raw = df[col].to_numpy(dtype=np.float64, copy=True)
    return np.nan_to_num(raw, copy=True, nan=nan_val, posinf=nan_val, neginf=nan_val)


def _col_f64_raw(df: pd.DataFrame, col: str) -> np.ndarray:
    return df[col].to_numpy(dtype=np.float64, copy=True)


def _col_i8(df: pd.DataFrame, col: str) -> np.ndarray:
    return df[col].to_numpy(dtype=np.int8, copy=True)


def _col_i32(df: pd.DataFrame, col: str) -> np.ndarray:
    return df[col].to_numpy(dtype=np.int32, copy=True)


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
        val = float(obj)
        if not math.isfinite(val):
            return 0.0
        return val
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if obj is None or isinstance(obj, str):
        return obj
    return str(obj)


def _compact_metrics(m: Dict[str, Any]) -> Dict[str, Any]:
    pre = m.get("pre_2020", {})
    post = m.get("post_2020", {})
    return {
        "trades": int(m["trades"]),
        "win_rate_pct": round(float(m["win_rate_pct"]), 3),
        "pf": round(float(m["pf"]), 4),
        "net_r": round(float(m["net_r"]), 3),
        "avg_r": round(float(m["avg_r"]), 4),
        "cagr_pct": round(float(m["cagr_pct"]), 3),
        "sharpe": round(float(m["sharpe"]), 4),
        "sortino": round(float(m["sortino"]), 4),
        "calmar": round(float(m["calmar"]), 4),
        "max_dd_pct": round(float(m["max_dd_pct"]), 3),
        "net_pnl_usd": round(float(m["net_pnl_usd"]), 2),
        "cost_usd": round(float(m["total_cost_usd"]), 2),
        "swap_usd": round(float(m["total_swap_usd"]), 2),
        "pre_2020": {
            "trades": int(pre.get("trades", 0)),
            "pf": round(float(pre.get("pf", 0.0)), 4),
            "net_r": round(float(pre.get("net_r", 0.0)), 3),
            "sharpe": round(float(pre.get("sharpe", 0.0)), 4),
            "net_pnl_usd": round(float(pre.get("net_pnl_usd", 0.0)), 2),
        },
        "post_2020": {
            "trades": int(post.get("trades", 0)),
            "pf": round(float(post.get("pf", 0.0)), 4),
            "net_r": round(float(post.get("net_r", 0.0)), 3),
            "sharpe": round(float(post.get("sharpe", 0.0)), 4),
            "net_pnl_usd": round(float(post.get("net_pnl_usd", 0.0)), 2),
        },
    }


def evaluate_gates(m2: Dict[str, Any]) -> Tuple[bool, List[str]]:
    reasons: List[str] = []
    if int(m2["trades"]) < GATE_MIN_TRADES:
        reasons.append(f"trades={m2['trades']}<{GATE_MIN_TRADES}")
    if float(m2["pf"]) < GATE_MIN_PF_2X:
        reasons.append(f"pf_2x={m2['pf']:.3f}<{GATE_MIN_PF_2X}")
    if float(m2["sharpe"]) < GATE_MIN_SHARPE_2X:
        reasons.append(f"sharpe_2x={m2['sharpe']:.3f}<{GATE_MIN_SHARPE_2X}")
    if float(m2["max_dd_pct"]) > GATE_MAX_DD_PCT:
        reasons.append(f"max_dd_2x={m2['max_dd_pct']:.2f}%>{GATE_MAX_DD_PCT}%")
    if float(m2["pre_2020"]["net_r"]) <= 0.0:
        reasons.append(f"pre_2020_net_r={m2['pre_2020']['net_r']:.2f}<=0")
    if float(m2["post_2020"]["net_r"]) <= 0.0:
        reasons.append(f"post_2020_net_r={m2['post_2020']['net_r']:.2f}<=0")
    return (len(reasons) == 0), reasons


# ---------------------------------------------------------------------------
# Signal & Exit Builders (Strictly Causal)
# ---------------------------------------------------------------------------

def build_exit_bb_band(df: pd.DataFrame, thresh: float = 0.25) -> np.ndarray:
    bb = _col_f64(df, "bb20_z", 0.0)
    return (np.abs(bb) < float(thresh)).astype(np.int8)


def sig_s1_donchian_squeeze(
    df: pd.DataFrame,
    *,
    donch_n: int = 20,
    wz_max: float = 0.5,
    adx_max: float = 26.0,
    atr_rat_max: float = 1.35,
) -> np.ndarray:
    l = _col_f64(df, "low")
    h = _col_f64(df, "high")
    c = _col_f64(df, "close")
    d_lo = _col_f64_raw(df, f"donch_{donch_n}_lo")
    d_hi = _col_f64_raw(df, f"donch_{donch_n}_hi")
    wz = _col_f64(df, "bb20_width_z", 9.0)
    adx = _col_f64(df, "adx_14", 99.0)
    arat = _col_f64(df, "atr_ratio_14_100", 9.0)

    valid = np.isfinite(d_lo) & np.isfinite(d_hi)
    filt = valid & (wz < float(wz_max)) & (adx < float(adx_max)) & (arat < float(atr_rat_max))
    long_sig = filt & (l < d_lo) & (c > d_lo)
    short_sig = filt & (h > d_hi) & (c < d_hi)
    return np.where(long_sig & ~short_sig, 1, np.where(short_sig & ~long_sig, -1, 0)).astype(np.int8)


def sig_s1_donchian_er(
    df: pd.DataFrame,
    *,
    donch_n: int = 40,
    er_max: float = 0.28,
    atr_rat_max: float = 1.35,
) -> np.ndarray:
    l = _col_f64(df, "low")
    h = _col_f64(df, "high")
    c = _col_f64(df, "close")
    d_lo = _col_f64_raw(df, f"donch_{donch_n}_lo")
    d_hi = _col_f64_raw(df, f"donch_{donch_n}_hi")
    er20 = _col_f64(df, "er_20", 1.0)
    arat = _col_f64(df, "atr_ratio_14_100", 9.0)

    valid = np.isfinite(d_lo) & np.isfinite(d_hi)
    filt = valid & (er20 < float(er_max)) & (arat < float(atr_rat_max))
    long_sig = filt & (l < d_lo) & (c > d_lo)
    short_sig = filt & (h > d_hi) & (c < d_hi)
    return np.where(long_sig & ~short_sig, 1, np.where(short_sig & ~long_sig, -1, 0)).astype(np.int8)


def sig_s1_keltner_sr_chop(
    df: pd.DataFrame,
    *,
    kc_th: float = 2.0,
    sr_dist_max: float = 0.7,
    er_max: float = 0.25,
    adx_max: float = 26.0,
    atr_rat_max: float = 1.35,
) -> np.ndarray:
    kc = _col_f64(df, "kc_z", 0.0)
    d_sup = _col_f64(df, "abs_dist_dw_sup_atr", 99.0)
    d_res = _col_f64(df, "abs_dist_dw_res_atr", 99.0)
    er20 = _col_f64(df, "er_20", 1.0)
    adx = _col_f64(df, "adx_14", 99.0)
    arat = _col_f64(df, "atr_ratio_14_100", 9.0)

    chop = (er20 < float(er_max)) & (adx < float(adx_max)) & (arat < float(atr_rat_max))
    long_sig = chop & (kc < -float(kc_th)) & (d_sup < float(sr_dist_max))
    short_sig = chop & (kc > float(kc_th)) & (d_res < float(sr_dist_max))
    return np.where(long_sig & ~short_sig, 1, np.where(short_sig & ~long_sig, -1, 0)).astype(np.int8)


def sig_s1_pw_sweep(df: pd.DataFrame, *, adx_max: float = 28.0, atr_rat_max: float = 1.35) -> np.ndarray:
    sw_lo = _col_i8(df, "sweep_pw_lo") == 1
    sw_hi = _col_i8(df, "sweep_pw_hi") == 1
    adx = _col_f64(df, "adx_14", 99.0)
    arat = _col_f64(df, "atr_ratio_14_100", 9.0)
    filt = (adx < float(adx_max)) & (arat < float(atr_rat_max))
    return np.where(filt & sw_lo & ~sw_hi, 1, np.where(filt & sw_hi & ~sw_lo, -1, 0)).astype(np.int8)


def sig_s2_bb_chop_squeeze(
    df: pd.DataFrame,
    *,
    bb_th: float = 1.8,
    chop_min: float = 50.0,
    adx_max: float = 24.0,
    wz_max: float = 0.5,
) -> np.ndarray:
    bb = _col_f64(df, "bb20_z", 0.0)
    ch = _col_f64(df, "chop_14", 0.0)
    adx = _col_f64(df, "adx_14", 99.0)
    wz = _col_f64(df, "bb20_width_z", 9.0)
    filt = (ch > float(chop_min)) & (adx < float(adx_max)) & (wz < float(wz_max))
    long_sig = filt & (bb < -float(bb_th))
    short_sig = filt & (bb > float(bb_th))
    return np.where(long_sig & ~short_sig, 1, np.where(short_sig & ~long_sig, -1, 0)).astype(np.int8)


def sig_s2_dvwap_bb_intraday(
    df: pd.DataFrame,
    *,
    dvw_th: float = 1.8,
    bb_th: float = 2.0,
    adx_max: float = 26.0,
    hr_min: int = 7,
    hr_max: int = 18,
) -> np.ndarray:
    dvw = _col_f64(df, "d_vwap_dist_atr", 0.0)
    bb = _col_f64(df, "bb20_z", 0.0)
    adx = _col_f64(df, "adx_14", 99.0)
    hr = _col_i32(df, "utc_hr")
    filt = (adx < float(adx_max)) & (hr >= int(hr_min)) & (hr <= int(hr_max))
    long_sig = filt & (dvw < -float(dvw_th)) & (bb < -float(bb_th))
    short_sig = filt & (dvw > float(dvw_th)) & (bb > float(bb_th))
    return np.where(long_sig & ~short_sig, 1, np.where(short_sig & ~long_sig, -1, 0)).astype(np.int8)


def sig_s2_wvwap_bb(
    df: pd.DataFrame,
    *,
    wvw_th: float = 2.0,
    bb_th: float = 1.8,
    adx_max: float = 26.0,
) -> np.ndarray:
    wvw = _col_f64(df, "w_vwap_dist_atr", 0.0)
    bb = _col_f64(df, "bb20_z", 0.0)
    adx = _col_f64(df, "adx_14", 99.0)
    filt = adx < float(adx_max)
    long_sig = filt & (wvw < -float(wvw_th)) & (bb < -float(bb_th))
    short_sig = filt & (wvw > float(wvw_th)) & (bb > float(bb_th))
    return np.where(long_sig & ~short_sig, 1, np.where(short_sig & ~long_sig, -1, 0)).astype(np.int8)


def sig_s3_rvol_sr_rejection(
    df: pd.DataFrame,
    *,
    rvol_min: float = 1.6,
    wick_min: float = 0.45,
    sr_dist_max: float = 0.5,
) -> np.ndarray:
    rv = _col_f64(df, "vol_ratio_24", 0.0)
    lw = _col_f64(df, "lower_wick_ratio", 0.0)
    uw = _col_f64(df, "upper_wick_ratio", 0.0)
    d_sup = _col_f64(df, "abs_dist_dw_sup_atr", 99.0)
    d_res = _col_f64(df, "abs_dist_dw_res_atr", 99.0)

    long_sig = (rv >= float(rvol_min)) & (lw >= float(wick_min)) & (d_sup < float(sr_dist_max))
    short_sig = (rv >= float(rvol_min)) & (uw >= float(wick_min)) & (d_res < float(sr_dist_max))
    return np.where(long_sig & ~short_sig, 1, np.where(short_sig & ~long_sig, -1, 0)).astype(np.int8)


# ---------------------------------------------------------------------------
# Evaluation + Logging Wrapper
# ---------------------------------------------------------------------------

def run_and_log_pair_trial(
    trial_id: str,
    strategy: str,
    timeframe: str,
    symbol: str,
    md: FXMarketData,
    sig: np.ndarray,
    *,
    entry_signal_desc: str,
    exit_signal_desc: str,
    params: Dict[str, Any],
    sl_atr_mult: float = 2.0,
    tp_r: Optional[float] = 2.5,
    tp_mode: str = "atr",
    tp_prices: Optional[np.ndarray] = None,
    exit_signals: Optional[np.ndarray] = None,
    max_bars: Optional[int] = 18,
    intraday_flat_utc: Optional[int] = None,
    eval_1x_3x: bool = True,
) -> Dict[str, Any]:
    r2 = simulate_fx_pair(
        md, sig, symbol,
        sl_atr_mult=sl_atr_mult, tp_r=tp_r, tp_mode=tp_mode,
        tp_prices=tp_prices, exit_signals=exit_signals,
        max_bars=max_bars, intraday_flat_utc=intraday_flat_utc,
        cost_mult=2.0, fri_1545_ref="auto",
    )
    m2 = _compact_metrics(r2["metrics"])
    passed, reasons = evaluate_gates(m2)

    if eval_1x_3x:
        r1 = simulate_fx_pair(
            md, sig, symbol,
            sl_atr_mult=sl_atr_mult, tp_r=tp_r, tp_mode=tp_mode,
            tp_prices=tp_prices, exit_signals=exit_signals,
            max_bars=max_bars, intraday_flat_utc=intraday_flat_utc,
            cost_mult=1.0, fri_1545_ref="auto",
        )
        r3 = simulate_fx_pair(
            md, sig, symbol,
            sl_atr_mult=sl_atr_mult, tp_r=tp_r, tp_mode=tp_mode,
            tp_prices=tp_prices, exit_signals=exit_signals,
            max_bars=max_bars, intraday_flat_utc=intraday_flat_utc,
            cost_mult=3.0, fri_1545_ref="auto",
        )
        m1 = _compact_metrics(r1["metrics"])
        m3 = _compact_metrics(r3["metrics"])
    else:
        r1 = r3 = None
        m1 = m3 = {}

    rec = _sanitize_json({
        "trial_id": trial_id,
        "phase": "3A",
        "scope": "single_pair",
        "strategy": strategy,
        "timeframe": timeframe,
        "symbol": symbol,
        "intraday_flat_utc": intraday_flat_utc,
        "entry_signal": entry_signal_desc,
        "exit_signal": exit_signal_desc,
        "params": params,
        "passed_all_gates": passed,
        "reject_reasons": reasons,
        "metrics_1x": m1,
        "metrics_2x": m2,
        "metrics_3x": m3,
    })
    log_trial_record(TRIALS_JSONL, rec)
    return {"record": rec, "sim_1x": r1, "sim_2x": r2, "sim_3x": r3}


def run_and_log_portfolio_trial(
    trial_id: str,
    strategy: str,
    timeframe: str,
    symbols: List[str],
    mds: Dict[str, FXMarketData],
    sigs: Dict[str, np.ndarray],
    *,
    entry_signal_desc: str,
    exit_signal_desc: str,
    params: Dict[str, Any],
    sl_atr_mult: float = 2.0,
    tp_r: Optional[float] = 2.5,
    tp_mode: str = "atr",
    pair_tp_prices: Optional[Dict[str, np.ndarray]] = None,
    pair_exit_signals: Optional[Dict[str, np.ndarray]] = None,
    max_bars: Optional[int] = 18,
    intraday_flat_utc: Optional[int] = None,
    eval_1x_3x: bool = True,
) -> Dict[str, Any]:
    sub_mds = {s: mds[s] for s in symbols}
    sub_sigs = {s: sigs[s] for s in symbols}
    sub_ex = {s: pair_exit_signals[s] for s in symbols} if pair_exit_signals is not None else None
    sub_tp = {s: pair_tp_prices[s] for s in symbols} if pair_tp_prices is not None else None

    r2 = simulate_usd_portfolio(
        sub_mds, sub_sigs,
        sl_atr_mult=sl_atr_mult, tp_r=tp_r, tp_mode=tp_mode,
        pair_tp_prices=sub_tp, pair_exit_signals=sub_ex,
        max_bars=max_bars, intraday_flat_utc=intraday_flat_utc,
        cost_mult=2.0, fri_1545_ref="auto",
    )
    m2 = _compact_metrics(r2["metrics"])
    passed, reasons = evaluate_gates(m2)

    if eval_1x_3x:
        r1 = simulate_usd_portfolio(
            sub_mds, sub_sigs,
            sl_atr_mult=sl_atr_mult, tp_r=tp_r, tp_mode=tp_mode,
            pair_tp_prices=sub_tp, pair_exit_signals=sub_ex,
            max_bars=max_bars, intraday_flat_utc=intraday_flat_utc,
            cost_mult=1.0, fri_1545_ref="auto",
        )
        r3 = simulate_usd_portfolio(
            sub_mds, sub_sigs,
            sl_atr_mult=sl_atr_mult, tp_r=tp_r, tp_mode=tp_mode,
            pair_tp_prices=sub_tp, pair_exit_signals=sub_ex,
            max_bars=max_bars, intraday_flat_utc=intraday_flat_utc,
            cost_mult=3.0, fri_1545_ref="auto",
        )
        m1 = _compact_metrics(r1["metrics"])
        m3 = _compact_metrics(r3["metrics"])
    else:
        r1 = r3 = None
        m1 = m3 = {}

    rec = _sanitize_json({
        "trial_id": trial_id,
        "phase": "3A",
        "scope": f"portfolio_{len(symbols)}p",
        "strategy": strategy,
        "timeframe": timeframe,
        "symbols": symbols,
        "intraday_flat_utc": intraday_flat_utc,
        "entry_signal": entry_signal_desc,
        "exit_signal": exit_signal_desc,
        "params": params,
        "passed_all_gates": passed,
        "reject_reasons": reasons,
        "per_pair_stats_2x": r2["per_pair_stats"],
        "metrics_1x": m1,
        "metrics_2x": m2,
        "metrics_3x": m3,
    })
    log_trial_record(TRIALS_JSONL, rec)
    return {"record": rec, "sim_1x": r1, "sim_2x": r2, "sim_3x": r3}


# ---------------------------------------------------------------------------
# Main Phase 3A Experiment Runner
# ---------------------------------------------------------------------------

def main() -> None:
    t_start = time.time()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    # Reset trials_p3a.jsonl for a clean deterministic run
    if TRIALS_JSONL.exists():
        TRIALS_JSONL.unlink()

    print("=" * 100, flush=True)
    print(f"PHASE 3A: S/R, CHANNEL, VWAP & SQUEEZE MR (DEV STRICTLY < {DEV_END_UTC})", flush=True)
    print("=" * 100, flush=True)

    # 1. Load causal Dev features across M15, H1, H4 and verify holdout firewall
    dfs_by_tf: Dict[str, Dict[str, pd.DataFrame]] = {}
    mds_by_tf: Dict[str, Dict[str, FXMarketData]] = {}
    ex_bb_by_tf: Dict[str, Dict[str, np.ndarray]] = {}

    for tf in ["M15", "H1", "H4"]:
        t0 = time.time()
        dfs_by_tf[tf] = {}
        mds_by_tf[tf] = {}
        ex_bb_by_tf[tf] = {}
        for sym in PAIRS:
            df = build_pair_features(sym, tf, end_utc=DEV_END_UTC, data_dir=DATA_DIR)
            assert bool((df["time"] < DEV_END_TS).all()), f"Holdout leak in {sym} {tf}!"
            dfs_by_tf[tf][sym] = df
            mds_by_tf[tf][sym] = prepare_fx_market_data(df, sym, timeframe=tf, atr_col="atr14", fri_1545_ref="auto")
            ex_bb_by_tf[tf][sym] = build_exit_bb_band(df, thresh=0.25)
        print(f"Loaded {tf} Dev features (max={max(dfs_by_tf[tf][s]['time'].max() for s in PAIRS)}) in {time.time() - t0:.1f}s", flush=True)

    all_records: List[Dict[str, Any]] = []
    exported_candidates: Dict[str, Dict[str, Any]] = {}

    # -----------------------------------------------------------------------
    # SECTION A: Zero-Swap Intraday (M15 & H1, intraday_flat_utc=20)
    # -----------------------------------------------------------------------
    print("\n--- SECTION A: Zero-Swap Intraday (M15 & H1, intraday_flat_utc=20) ---", flush=True)
    for tf, mb in [("M15", 24), ("H1", 12)]:
        dfs = dfs_by_tf[tf]
        mds = mds_by_tf[tf]
        exs = ex_bb_by_tf[tf]

        intra_specs = [
            (
                "S1_INTRA_KC_SR",
                lambda df: sig_s1_keltner_sr_chop(df, kc_th=2.0, sr_dist_max=0.7, er_max=0.25, adx_max=26.0),
                "S1: |kc_z|>2.0 & abs_dist_dw_sr<0.7 & er_20<0.25 & adx_14<26 & atr_ratio<1.35",
                f"SL=2.0*ATR14, TP=2.5*ATR14, exit_signal=(|bb20_z|<0.25), max_bars={mb}, intraday_flat_utc=20, 0BE",
                dict(sl=2.0, tp=2.5, mode="atr", mb=mb, tp_p=None, ex=exs, params={"kc_th": 2.0, "sr_dist": 0.7, "er_max": 0.25, "adx_max": 26}),
            ),
            (
                "S1_INTRA_D20_SQZ",
                lambda df: sig_s1_donchian_squeeze(df, donch_n=20, wz_max=0.5, adx_max=26.0),
                "S1: donch_20 false break & bb20_width_z<0.5 & adx_14<26 & atr_ratio<1.35",
                f"SL=2.0*ATR14, TP=2.5*ATR14, exit_signal=(|bb20_z|<0.25), max_bars={mb}, intraday_flat_utc=20, 0BE",
                dict(sl=2.0, tp=2.5, mode="atr", mb=mb, tp_p=None, ex=exs, params={"donch_n": 20, "wz_max": 0.5, "adx_max": 26}),
            ),
            (
                "S2_INTRA_DVWAP_BB",
                lambda df: sig_s2_dvwap_bb_intraday(df, dvw_th=1.8, bb_th=2.0, adx_max=26.0, hr_min=7, hr_max=18),
                "S2: |d_vwap_dist_atr|>1.8 & |bb20_z|>2.0 & adx_14<26 & utc_hr in [7..18]",
                f"SL=2.0*ATR14, tp_prices=d_vwap (fallback 2.0*ATR14), max_bars={mb}, intraday_flat_utc=20, 0BE",
                dict(sl=2.0, tp=2.0, mode="atr", mb=mb, tp_p={s: _col_f64_raw(dfs[s], "d_vwap") for s in PAIRS}, ex=None, params={"dvw_th": 1.8, "bb_th": 2.0, "adx_max": 26}),
            ),
            (
                "S2_INTRA_ASIA_BB",
                lambda df: sig_s2_dvwap_bb_intraday(df, dvw_th=1.2, bb_th=1.8, adx_max=26.0, hr_min=0, hr_max=5),
                "S2: |d_vwap_dist_atr|>1.2 & |bb20_z|>1.8 & adx_14<26 & utc_hr in [0..5]",
                f"SL=2.0*ATR14, tp_prices=d_vwap (fallback 2.0*ATR14), max_bars={mb}, intraday_flat_utc=20, 0BE",
                dict(sl=2.0, tp=2.0, mode="atr", mb=mb, tp_p={s: _col_f64_raw(dfs[s], "d_vwap") for s in PAIRS}, ex=None, params={"dvw_th": 1.2, "bb_th": 1.8, "hr": "0..5"}),
            ),
            (
                "S3_INTRA_RVOL_SR",
                lambda df: sig_s3_rvol_sr_rejection(df, rvol_min=1.6, wick_min=0.45, sr_dist_max=0.6),
                "S3: vol_ratio_24>=1.6 & wick>=0.45 & abs_dist_dw_sr<0.6",
                f"SL=2.0*ATR14, TP=2.5*ATR14, exit_signal=(|bb20_z|<0.25), max_bars={mb}, intraday_flat_utc=20, 0BE",
                dict(sl=2.0, tp=2.5, mode="atr", mb=mb, tp_p=None, ex=exs, params={"rvol_min": 1.6, "wick_min": 0.45, "sr_dist": 0.6}),
            ),
        ]

        for strat, fn, edesc, xdesc, cfg in intra_specs:
            sigs = {s: fn(dfs[s]) for s in PAIRS}
            for s in PAIRS:
                res = run_and_log_pair_trial(
                    f"{tf}_{strat}_{s}", strat, tf, s, mds[s], sigs[s],
                    entry_signal_desc=edesc, exit_signal_desc=xdesc, params=cfg["params"],
                    sl_atr_mult=cfg["sl"], tp_r=cfg["tp"], tp_mode=cfg["mode"],
                    tp_prices=cfg["tp_p"][s] if cfg["tp_p"] else None,
                    exit_signals=cfg["ex"][s] if cfg["ex"] else None,
                    max_bars=cfg["mb"], intraday_flat_utc=20, eval_1x_3x=True,
                )
                all_records.append(res["record"])
            pres = run_and_log_portfolio_trial(
                f"{tf}_{strat}_PORT4", strat, tf, list(PAIRS), mds, sigs,
                entry_signal_desc=edesc, exit_signal_desc=xdesc, params=cfg["params"],
                sl_atr_mult=cfg["sl"], tp_r=cfg["tp"], tp_mode=cfg["mode"],
                pair_tp_prices=cfg["tp_p"], pair_exit_signals=cfg["ex"],
                max_bars=cfg["mb"], intraday_flat_utc=20, eval_1x_3x=True,
            )
            all_records.append(pres["record"])
            pm2 = pres["record"]["metrics_2x"]
            print(f"  {tf} {strat:18s} PORT4: tr={pm2['trades']:4d} pf2={pm2['pf']:.2f} sh2={pm2['sharpe']:+.2f} dd={pm2['max_dd_pct']:4.1f}% pre={pm2['pre_2020']['net_r']:+5.1f} post={pm2['post_2020']['net_r']:+5.1f}", flush=True)

    # -----------------------------------------------------------------------
    # SECTION B: H1 Multi-Day Swing (exact 3x Wed swaps)
    # -----------------------------------------------------------------------
    print("\n--- SECTION B: H1 Multi-Day Swing (3x Wed swap) ---", flush=True)
    dfs_h1, mds_h1, ex_h1 = dfs_by_tf["H1"], mds_by_tf["H1"], ex_bb_by_tf["H1"]
    h1_specs = [
        (
            "S1_SWG_D80_SQZ",
            lambda df: sig_s1_donchian_squeeze(df, donch_n=80, wz_max=0.5, adx_max=26.0),
            "S1: donch_80 false break & bb20_width_z<0.5 & adx_14<26 & atr_ratio<1.35",
            "SL=2.5*ATR14, TP=3.0*ATR14, exit_signal=(|bb20_z|<0.25), max_bars=48, 0BE",
            dict(sl=2.5, tp=3.0, mb=48, tp_p=None, ex=ex_h1, params={"donch_n": 80, "wz_max": 0.5, "adx_max": 26}),
        ),
        (
            "S2_SWG_WVWAP",
            lambda df: sig_s2_wvwap_bb(df, wvw_th=2.5, bb_th=1.8, adx_max=26.0),
            "S2: |w_vwap_dist_atr|>2.5 & |bb20_z|>1.8 & adx_14<26",
            "SL=2.5*ATR14, tp_prices=w_vwap (fallback 2.5*ATR14), max_bars=48, 0BE",
            dict(sl=2.5, tp=2.5, mb=48, tp_p={s: _col_f64_raw(dfs_h1[s], "w_vwap") for s in PAIRS}, ex=None, params={"wvw_th": 2.5, "bb_th": 1.8, "adx_max": 26}),
        ),
        (
            "S3_SWG_RVOL_SR",
            lambda df: sig_s3_rvol_sr_rejection(df, rvol_min=1.6, wick_min=0.45, sr_dist_max=0.5),
            "S3: vol_ratio_24>=1.6 & wick>=0.45 & abs_dist_dw_sr<0.5",
            "SL=2.0*ATR14, TP=2.5*ATR14, exit_signal=(|bb20_z|<0.25), max_bars=24, 0BE",
            dict(sl=2.0, tp=2.5, mb=24, tp_p=None, ex=ex_h1, params={"rvol_min": 1.6, "wick_min": 0.45, "sr_dist": 0.5}),
        ),
    ]
    for strat, fn, edesc, xdesc, cfg in h1_specs:
        sigs = {s: fn(dfs_h1[s]) for s in PAIRS}
        for s in PAIRS:
            res = run_and_log_pair_trial(
                f"H1_{strat}_{s}", strat, "H1", s, mds_h1[s], sigs[s],
                entry_signal_desc=edesc, exit_signal_desc=xdesc, params=cfg["params"],
                sl_atr_mult=cfg["sl"], tp_r=cfg["tp"], tp_mode="atr",
                tp_prices=cfg["tp_p"][s] if cfg["tp_p"] else None,
                exit_signals=cfg["ex"][s] if cfg["ex"] else None,
                max_bars=cfg["mb"], intraday_flat_utc=None, eval_1x_3x=True,
            )
            all_records.append(res["record"])
        pres = run_and_log_portfolio_trial(
            f"H1_{strat}_PORT4", strat, "H1", list(PAIRS), mds_h1, sigs,
            entry_signal_desc=edesc, exit_signal_desc=xdesc, params=cfg["params"],
            sl_atr_mult=cfg["sl"], tp_r=cfg["tp"], tp_mode="atr",
            pair_tp_prices=cfg["tp_p"], pair_exit_signals=cfg["ex"],
            max_bars=cfg["mb"], intraday_flat_utc=None, eval_1x_3x=True,
        )
        all_records.append(pres["record"])
        pm2 = pres["record"]["metrics_2x"]
        print(f"  H1 {strat:18s} PORT4: tr={pm2['trades']:4d} pf2={pm2['pf']:.2f} sh2={pm2['sharpe']:+.2f} dd={pm2['max_dd_pct']:4.1f}% pre={pm2['pre_2020']['net_r']:+5.1f} post={pm2['post_2020']['net_r']:+5.1f}", flush=True)

    # -----------------------------------------------------------------------
    # SECTION C: H4 Multi-Day Swing Parsimonious Grid (S1, S2, S3)
    # -----------------------------------------------------------------------
    print("\n--- SECTION C: H4 Multi-Day Swing Grid (S1, S2, S3) ---", flush=True)
    dfs_h4, mds_h4, ex_h4 = dfs_by_tf["H4"], mds_by_tf["H4"], ex_bb_by_tf["H4"]

    # S1 H4 Grid: Donchian-20 False Breakout + Squeeze/Chop (2 x 2 x 2 = 8 configs) + Donchian-40 & PW Sweep
    for wz_max in [0.0, 0.5]:
        for adx_max in [24.0, 26.0]:
            for sl_m in [1.8, 2.0]:
                sigs = {s: sig_s1_donchian_squeeze(dfs_h4[s], donch_n=20, wz_max=wz_max, adx_max=adx_max, atr_rat_max=1.35) for s in PAIRS}
                edesc = f"S1: donch_20 false break & bb20_width_z<{wz_max} & adx_14<{adx_max} & atr_ratio<1.35"
                xdesc = f"SL={sl_m}*ATR14, TP=2.5*ATR14, exit_signal=(|bb20_z|<0.25), max_bars=18, 0BE"
                prms = {"donch_n": 20, "wz_max": wz_max, "adx_max": adx_max, "atr_rat_max": 1.35, "sl": sl_m}

                # Log individual pairs for canonical configuration (wz=0.5, adx=26, sl=2.0) and grid variants
                for s in PAIRS:
                    r_p = run_and_log_pair_trial(
                        f"H4_S1_D20_SQZ_wz{wz_max}_a{int(adx_max)}_sl{sl_m}_{s}",
                        "S1_D20_SQZ", "H4", s, mds_h4[s], sigs[s],
                        entry_signal_desc=edesc, exit_signal_desc=xdesc, params=prms,
                        sl_atr_mult=sl_m, tp_r=2.5, tp_mode="atr", exit_signals=ex_h4[s], max_bars=18,
                    )
                    all_records.append(r_p["record"])

                # 4-pair portfolio
                p4 = run_and_log_portfolio_trial(
                    f"H4_S1_D20_SQZ_wz{wz_max}_a{int(adx_max)}_sl{sl_m}_PORT4",
                    "S1_D20_SQZ", "H4", list(PAIRS), mds_h4, sigs,
                    entry_signal_desc=edesc, exit_signal_desc=xdesc, params=prms,
                    sl_atr_mult=sl_m, tp_r=2.5, tp_mode="atr", pair_exit_signals=ex_h4, max_bars=18,
                )
                all_records.append(p4["record"])

                # 3-pair qualified portfolio (EURUSD, AUDUSD, USDCAD -- excluding GBPUSD)
                p3 = run_and_log_portfolio_trial(
                    f"H4_S1_D20_SQZ_wz{wz_max}_a{int(adx_max)}_sl{sl_m}_PORT3",
                    "S1_D20_SQZ", "H4", ["EURUSD", "AUDUSD", "USDCAD"], mds_h4, sigs,
                    entry_signal_desc=edesc, exit_signal_desc=xdesc, params=prms,
                    sl_atr_mult=sl_m, tp_r=2.5, tp_mode="atr", pair_exit_signals=ex_h4, max_bars=18,
                )
                all_records.append(p3["record"])
                if wz_max == 0.5 and adx_max == 26.0 and sl_m == 2.0:
                    exported_candidates["S1_H4_3P"] = {"res": p3, "sigs": {k: sigs[k] for k in ["EURUSD", "AUDUSD", "USDCAD"]}, "edesc": edesc, "xdesc": xdesc, "params": prms}
                    m3 = p3["record"]["metrics_2x"]
                    print(f"  H4 S1_D20_SQZ_PORT3 (canon): tr={m3['trades']:4d} pf2={m3['pf']:.2f} sh2={m3['sharpe']:+.2f} dd={m3['max_dd_pct']:4.1f}% pre={m3['pre_2020']['net_r']:+5.1f} post={m3['post_2020']['net_r']:+5.1f}", flush=True)

    # S1 H4 Donchian-40 & Weekly Sweep & Keltner+SR baselines
    for name, fn, edesc, prms in [
        ("S1_D40_ER", lambda df: sig_s1_donchian_er(df, donch_n=40, er_max=0.28), "S1: donch_40 false break & er_20<0.28 & atr_ratio<1.35", {"donch_n": 40, "er_max": 0.28}),
        ("S1_PW_SWP", lambda df: sig_s1_pw_sweep(df, adx_max=28.0), "S1: sweep_pw & adx_14<28 & atr_ratio<1.35", {"adx_max": 28}),
        ("S1_KC_SR", lambda df: sig_s1_keltner_sr_chop(df, kc_th=1.8, sr_dist_max=0.7, er_max=0.25, adx_max=26.0), "S1: |kc_z|>1.8 & abs_dist_dw_sr<0.7 & er_20<0.25 & adx_14<26", {"kc_th": 1.8, "sr_dist": 0.7}),
    ]:
        sigs = {s: fn(dfs_h4[s]) for s in PAIRS}
        xdesc = "SL=2.0*ATR14, TP=2.5*ATR14, exit_signal=(|bb20_z|<0.25), max_bars=18, 0BE"
        for s in PAIRS:
            all_records.append(run_and_log_pair_trial(f"H4_{name}_{s}", name, "H4", s, mds_h4[s], sigs[s], entry_signal_desc=edesc, exit_signal_desc=xdesc, params=prms, sl_atr_mult=2.0, tp_r=2.5, tp_mode="atr", exit_signals=ex_h4[s], max_bars=18)["record"])
        all_records.append(run_and_log_portfolio_trial(f"H4_{name}_PORT4", name, "H4", list(PAIRS), mds_h4, sigs, entry_signal_desc=edesc, exit_signal_desc=xdesc, params=prms, sl_atr_mult=2.0, tp_r=2.5, tp_mode="atr", pair_exit_signals=ex_h4, max_bars=18)["record"])

    # S2 H4 Grid: BB + Chop + ADX + Squeeze (2 x 2 x 2 = 8 configs) + Weekly VWAP
    for bb_th in [1.8, 2.0]:
        for chop_min in [50.0, 52.0]:
            for adx_max in [24.0, 26.0]:
                sigs = {s: sig_s2_bb_chop_squeeze(dfs_h4[s], bb_th=bb_th, chop_min=chop_min, adx_max=adx_max, wz_max=0.5) for s in PAIRS}
                edesc = f"S2: |bb20_z|>{bb_th} & chop_14>{chop_min} & adx_14<{adx_max} & bb20_width_z<0.5"
                xdesc = "SL=2.0*ATR14, TP=2.5*ATR14, exit_signal=(|bb20_z|<0.25), max_bars=18, 0BE"
                prms = {"bb_th": bb_th, "chop_min": chop_min, "adx_max": adx_max, "wz_max": 0.5}
                for s in PAIRS:
                    all_records.append(run_and_log_pair_trial(f"H4_S2_BB_CH_b{bb_th}_c{int(chop_min)}_a{int(adx_max)}_{s}", "S2_BB_CHOP", "H4", s, mds_h4[s], sigs[s], entry_signal_desc=edesc, exit_signal_desc=xdesc, params=prms, sl_atr_mult=2.0, tp_r=2.5, tp_mode="atr", exit_signals=ex_h4[s], max_bars=18)["record"])
                all_records.append(run_and_log_portfolio_trial(f"H4_S2_BB_CH_b{bb_th}_c{int(chop_min)}_a{int(adx_max)}_PORT4", "S2_BB_CHOP", "H4", list(PAIRS), mds_h4, sigs, entry_signal_desc=edesc, exit_signal_desc=xdesc, params=prms, sl_atr_mult=2.0, tp_r=2.5, tp_mode="atr", pair_exit_signals=ex_h4, max_bars=18)["record"])
                p3_s2 = run_and_log_portfolio_trial(f"H4_S2_BB_CH_b{bb_th}_c{int(chop_min)}_a{int(adx_max)}_PORT3", "S2_BB_CHOP", "H4", ["GBPUSD", "AUDUSD", "USDCAD"], mds_h4, sigs, entry_signal_desc=edesc, exit_signal_desc=xdesc, params=prms, sl_atr_mult=2.0, tp_r=2.5, tp_mode="atr", pair_exit_signals=ex_h4, max_bars=18)
                all_records.append(p3_s2["record"])
                if bb_th == 1.8 and chop_min == 50.0 and adx_max == 24.0:
                    exported_candidates["S2_H4_3P"] = {"res": p3_s2, "sigs": {k: sigs[k] for k in ["GBPUSD", "AUDUSD", "USDCAD"]}, "edesc": edesc, "xdesc": xdesc, "params": prms}
                    m3 = p3_s2["record"]["metrics_2x"]
                    print(f"  H4 S2_BB_CHOP_PORT3 (canon): tr={m3['trades']:4d} pf2={m3['pf']:.2f} sh2={m3['sharpe']:+.2f} dd={m3['max_dd_pct']:4.1f}% pre={m3['pre_2020']['net_r']:+5.1f} post={m3['post_2020']['net_r']:+5.1f}", flush=True)

    # S2 H4 Weekly VWAP + BB
    sigs_wvw = {s: sig_s2_wvwap_bb(dfs_h4[s], wvw_th=2.0, bb_th=1.8, adx_max=26.0) for s in PAIRS}
    tp_wvw = {s: _col_f64_raw(dfs_h4[s], "w_vwap") for s in PAIRS}
    for s in PAIRS:
        all_records.append(run_and_log_pair_trial(f"H4_S2_WVWAP_{s}", "S2_WVWAP", "H4", s, mds_h4[s], sigs_wvw[s], entry_signal_desc="S2: |w_vwap_dist_atr|>2.0 & |bb20_z|>1.8 & adx_14<26", exit_signal_desc="SL=2.0*ATR14, tp_prices=w_vwap, max_bars=18, 0BE", params={"wvw_th": 2.0, "bb_th": 1.8}, sl_atr_mult=2.0, tp_r=2.0, tp_mode="atr", tp_prices=tp_wvw[s], max_bars=18)["record"])
    all_records.append(run_and_log_portfolio_trial("H4_S2_WVWAP_PORT4", "S2_WVWAP", "H4", list(PAIRS), mds_h4, sigs_wvw, entry_signal_desc="S2: |w_vwap_dist_atr|>2.0 & |bb20_z|>1.8 & adx_14<26", exit_signal_desc="SL=2.0*ATR14, tp_prices=w_vwap, max_bars=18, 0BE", params={"wvw_th": 2.0, "bb_th": 1.8}, sl_atr_mult=2.0, tp_r=2.0, tp_mode="atr", pair_tp_prices=tp_wvw, max_bars=18)["record"])

    # S3 H4 Grid: Volume-Clock RVOL + Wick + D1/W1 S/R (2 x 2 x 2 = 8 configs)
    for rv_min in [1.5, 1.7]:
        for wk_min in [0.40, 0.45]:
            for sr_max in [0.5, 0.7]:
                sigs = {s: sig_s3_rvol_sr_rejection(dfs_h4[s], rvol_min=rv_min, wick_min=wk_min, sr_dist_max=sr_max) for s in PAIRS}
                edesc = f"S3: vol_ratio_24>={rv_min} & rejection_wick>={wk_min} & abs_dist_dw_sr<{sr_max}"
                xdesc = "SL=2.0*ATR14, TP=2.5*ATR14, exit_signal=(|bb20_z|<0.25), max_bars=18, 0BE"
                prms = {"rvol_min": rv_min, "wick_min": wk_min, "sr_dist_max": sr_max}
                for s in PAIRS:
                    all_records.append(run_and_log_pair_trial(f"H4_S3_RV_rv{rv_min}_wk{wk_min}_sr{sr_max}_{s}", "S3_RVOL_SR", "H4", s, mds_h4[s], sigs[s], entry_signal_desc=edesc, exit_signal_desc=xdesc, params=prms, sl_atr_mult=2.0, tp_r=2.5, tp_mode="atr", exit_signals=ex_h4[s], max_bars=18)["record"])
                p4_s3 = run_and_log_portfolio_trial(f"H4_S3_RV_rv{rv_min}_wk{wk_min}_sr{sr_max}_PORT4", "S3_RVOL_SR", "H4", list(PAIRS), mds_h4, sigs, entry_signal_desc=edesc, exit_signal_desc=xdesc, params=prms, sl_atr_mult=2.0, tp_r=2.5, tp_mode="atr", pair_exit_signals=ex_h4, max_bars=18)
                all_records.append(p4_s3["record"])
                p3_s3 = run_and_log_portfolio_trial(f"H4_S3_RV_rv{rv_min}_wk{wk_min}_sr{sr_max}_PORT3", "S3_RVOL_SR", "H4", ["EURUSD", "GBPUSD", "USDCAD"], mds_h4, sigs, entry_signal_desc=edesc, exit_signal_desc=xdesc, params=prms, sl_atr_mult=2.0, tp_r=2.5, tp_mode="atr", pair_exit_signals=ex_h4, max_bars=18)
                all_records.append(p3_s3["record"])
                if rv_min == 1.7 and wk_min == 0.45 and sr_max == 0.5:
                    exported_candidates["S3_H4_3P"] = {"res": p3_s3, "sigs": {k: sigs[k] for k in ["EURUSD", "GBPUSD", "USDCAD"]}, "edesc": edesc, "xdesc": xdesc, "params": prms}
                    m3 = p3_s3["record"]["metrics_2x"]
                    print(f"  H4 S3_RVOL_SR_PORT3 (canon): tr={m3['trades']:4d} pf2={m3['pf']:.2f} sh2={m3['sharpe']:+.2f} dd={m3['max_dd_pct']:4.1f}% pre={m3['pre_2020']['net_r']:+5.1f} post={m3['post_2020']['net_r']:+5.1f}", flush=True)

    # -----------------------------------------------------------------------
    # SECTION D: Combined Phase 3A Multi-Sleeve Portfolio (Union & Blend)
    # -----------------------------------------------------------------------
    print("\n--- SECTION D: Combined Phase 3A Multi-Sleeve H4 Portfolio ---", flush=True)
    s1_sigs = exported_candidates["S1_H4_3P"]["sigs"]
    s2_sigs = exported_candidates["S2_H4_3P"]["sigs"]
    s3_sigs = exported_candidates["S3_H4_3P"]["sigs"]

    union_sigs: Dict[str, np.ndarray] = {}
    for s in PAIRS:
        sig = np.zeros(len(dfs_h4[s]), dtype=np.int8)
        for src in (s1_sigs.get(s), s3_sigs.get(s), s2_sigs.get(s)):
            if src is not None:
                take = (sig == 0) & (src != 0)
                sig[take] = src[take]
        union_sigs[s] = sig

    union_edesc = (
        "Union priority S1->S3->S2 across qualified pairs: "
        "S1(EUR,AUD,CAD: donch20 FB & bb20_width_z<0.5 & adx<26 & ar<1.35) | "
        "S3(EUR,GBP,CAD: vol_ratio_24>=1.7 & wick>=0.45 & abs_dist_dw_sr<0.5) | "
        "S2(GBP,AUD,CAD: |bb20_z|>1.8 & chop_14>50 & adx<24 & bb20_width_z<0.5)"
    )
    union_xdesc = "SL=2.0*ATR14, TP=2.5*ATR14, exit_signal=(|bb20_z|<0.25), max_bars=18, 0BE, Net-USD<=2"
    union_params = {
        "s1": exported_candidates["S1_H4_3P"]["params"],
        "s2": exported_candidates["S2_H4_3P"]["params"],
        "s3": exported_candidates["S3_H4_3P"]["params"],
        "priority": ["S1", "S3", "S2"],
    }
    p_union = run_and_log_portfolio_trial(
        "P3A_H4_UNION_S1_S2_S3_PORT4", "P3A_UNION_S1_S2_S3", "H4", list(PAIRS), mds_h4, union_sigs,
        entry_signal_desc=union_edesc, exit_signal_desc=union_xdesc, params=union_params,
        sl_atr_mult=2.0, tp_r=2.5, tp_mode="atr", pair_exit_signals=ex_h4, max_bars=18,
    )
    all_records.append(p_union["record"])
    exported_candidates["P3A_H4_UNION_4P"] = {"res": p_union, "sigs": union_sigs, "edesc": union_edesc, "xdesc": union_xdesc, "params": union_params}

    mu1 = p_union["record"]["metrics_1x"]
    mu2 = p_union["record"]["metrics_2x"]
    mu3 = p_union["record"]["metrics_3x"]
    print(
        f"  P3A_H4_UNION_4P:\n"
        f"    1x: tr={mu1['trades']} pf={mu1['pf']:.2f} sh={mu1['sharpe']:+.2f} dd={mu1['max_dd_pct']:.1f}% pre={mu1['pre_2020']['net_r']:+.1f}R post={mu1['post_2020']['net_r']:+.1f}R\n"
        f"    2x: tr={mu2['trades']} pf={mu2['pf']:.2f} sh={mu2['sharpe']:+.2f} dd={mu2['max_dd_pct']:.1f}% pre={mu2['pre_2020']['net_r']:+.1f}R post={mu2['post_2020']['net_r']:+.1f}R\n"
        f"    3x: tr={mu3['trades']} pf={mu3['pf']:.2f} sh={mu3['sharpe']:+.2f} dd={mu3['max_dd_pct']:.1f}% pre={mu3['pre_2020']['net_r']:+.1f}R post={mu3['post_2020']['net_r']:+.1f}R",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # SECTION E: Statistical & Monte Carlo Verification on Exported Candidates
    # -----------------------------------------------------------------------
    total_trials = count_trial_records(TRIALS_JSONL)
    print(f"\n--- SECTION E: MC / Bootstrap / DSR / Permutation (n_trials={total_trials}) ---", flush=True)

    cand_summaries: List[Dict[str, Any]] = []
    daily_frames: List[pd.DataFrame] = []
    trade_frames: List[pd.DataFrame] = []

    for cid in ["S1_H4_3P", "S2_H4_3P", "S3_H4_3P", "P3A_H4_UNION_4P"]:
        entry = exported_candidates[cid]
        res = entry["res"]
        rec = res["record"]
        sim2 = res["sim_2x"]
        sim1 = res["sim_1x"]
        sim3 = res["sim_3x"]

        dr2 = sim2["daily_rets"].to_numpy(dtype=np.float64, copy=True)
        r_mults2 = sim2["trades_df"]["r_mult"].to_numpy(dtype=np.float64, copy=True)

        bb_mc = circular_block_bootstrap(dr2, n_boot=5000, block_len=20, seed=42)
        tr_mc = trade_monte_carlo(r_mults2, risk_pct=0.0075, n_sims=5000, seed=42)
        dsr = deflated_sharpe_ratio(dr2, n_trials=total_trials, sr_benchmark=0.0)

        perm_res: Optional[Dict[str, Any]] = None
        if cid == "P3A_H4_UNION_4P":
            def _sim_perm(_dfs: Any, sh_sigs: Dict[str, np.ndarray]) -> Dict[str, Any]:
                return simulate_usd_portfolio(
                    mds_h4, sh_sigs, sl_atr_mult=2.0, tp_r=2.5, tp_mode="atr",
                    pair_exit_signals=ex_h4, max_bars=18, cost_mult=2.0, fri_1545_ref="auto",
                )
            perm_res = circular_shift_permutation_test(mds_h4, entry["sigs"], _sim_perm, n_perm=300, seed=42, min_shift=24)
            print(f"  {cid} Circular-Shift Perm (300x, 2x cost): obs_sh={perm_res['obs_sharpe']:.2f}, p_val={perm_res['p_val']:.4f}, p99_perm={perm_res['perm_sharpe_p99']:.2f}", flush=True)

        print(
            f"  {cid:16s}: pass={rec['passed_all_gates']} | "
            f"BootSh50={bb_mc['sharpe_p50']:.2f} (p<=0={bb_mc['p_sharpe_le_0']:.4f}) | "
            f"TradeMC DD95={tr_mc['bootstrap']['max_dd_pct_p95']:.1f}% | DSR={dsr['dsr']:.4f}",
            flush=True,
        )

        cand_summaries.append(_sanitize_json({
            "candidate_id": cid,
            "strategy": rec["strategy"],
            "timeframe": rec["timeframe"],
            "symbols": rec["symbols"],
            "entry_signal": entry["edesc"],
            "exit_signal": entry["xdesc"],
            "params": entry["params"],
            "sim_config": {
                "sl_atr_mult": 2.0,
                "tp_r": 2.5,
                "tp_mode": "atr",
                "exit_signal_rule": "|bb20_z| < 0.25",
                "max_bars": 18,
                "intraday_flat_utc": None,
                "risk_pct": 0.0075,
                "max_same_side_usd_legs": 2,
                "breakeven_enabled": False,
                "fri_1545_ref": "auto",
            },
            "passed_all_gates": rec["passed_all_gates"],
            "reject_reasons": rec["reject_reasons"],
            "metrics_1x": rec["metrics_1x"],
            "metrics_2x": rec["metrics_2x"],
            "metrics_3x": rec["metrics_3x"],
            "per_pair_stats_2x": rec["per_pair_stats_2x"],
            "block_bootstrap_2x": bb_mc,
            "trade_mc_2x": tr_mc,
            "deflated_sharpe_2x": dsr,
            "circular_shift_perm_2x": perm_res,
        }))

        # Collect daily returns & equity across 1x, 2x, 3x
        for cm, sim_obj in [(1.0, sim1), (2.0, sim2), (3.0, sim3)]:
            eq_s = sim_obj["eq_series"]
            dr_s = sim_obj["daily_rets"]
            aligned_eq = eq_s.reindex(dr_s.index).ffill()
            daily_frames.append(pd.DataFrame({
                "date": pd.DatetimeIndex(dr_s.index),
                "candidate_id": cid,
                "strategy": rec["strategy"],
                "cost_mult": float(cm),
                "daily_ret": dr_s.to_numpy(dtype=np.float64, copy=True),
                "equity": aligned_eq.to_numpy(dtype=np.float64, copy=True),
            }))

        # Collect trade logs (1x & 2x) with entry/exit metadata
        for cm, sim_obj in [(1.0, sim1), (2.0, sim2)]:
            tdf = sim_obj["trades_df"].copy()
            tdf["candidate_id"] = cid
            tdf["strategy"] = rec["strategy"]
            tdf["cost_mult"] = float(cm)
            tdf["entry_signal"] = entry["edesc"]
            tdf["exit_signal"] = entry["xdesc"]
            trade_frames.append(tdf)

    # Also compute equal-weight daily blend of S1_H4_3P + S2_H4_3P + S3_H4_3P at 1x, 2x, 3x
    blend_metrics = {}
    for cm_lbl, cm_val in [("1x", 1.0), ("2x", 2.0), ("3x", 3.0)]:
        cols = []
        for cid in ["S1_H4_3P", "S2_H4_3P", "S3_H4_3P"]:
            sub_sim = exported_candidates[cid]["res"][f"sim_{cm_lbl}"]
            cols.append(sub_sim["daily_rets"].rename(cid))
        df_b = pd.concat(cols, axis=1).fillna(0.0).sort_index()
        b_ret = df_b.mean(axis=1)
        b_eq = 100000.0 * (1.0 + b_ret).cumprod()
        sd = float(b_ret.std(ddof=1))
        sh = float((b_ret.mean() / sd) * math.sqrt(252.0)) if sd > 1e-12 else 0.0
        peaks = np.maximum.accumulate(np.concatenate([[100000.0], b_eq.to_numpy(dtype=np.float64, copy=True)]))
        vals = np.concatenate([[100000.0], b_eq.to_numpy(dtype=np.float64, copy=True)])
        dd = float(np.max((peaks - vals) / np.maximum(peaks, 1e-12)) * 100.0)
        split_dt = pd.Timestamp("2020-05-01")
        pre_ret = float(((1.0 + b_ret[b_ret.index < split_dt]).prod() - 1.0) * 100.0)
        post_ret = float(((1.0 + b_ret[b_ret.index >= split_dt]).prod() - 1.0) * 100.0)
        yrs = max((b_ret.index[-1] - b_ret.index[0]).days / 365.25, 1.0)
        cagr = float((math.exp(math.log(float(b_eq.iloc[-1]) / 100000.0) / yrs) - 1.0) * 100.0)
        blend_metrics[cm_lbl] = {
            "sharpe": round(sh, 4),
            "cagr_pct": round(cagr, 3),
            "max_dd_pct": round(dd, 3),
            "pre_2020_ret_pct": round(pre_ret, 2),
            "post_2020_ret_pct": round(post_ret, 2),
        }
        daily_frames.append(pd.DataFrame({
            "date": pd.DatetimeIndex(b_ret.index),
            "candidate_id": "P3A_H4_BLEND_EQ_3S",
            "strategy": "P3A_BLEND_S1_S2_S3",
            "cost_mult": float(cm_val),
            "daily_ret": b_ret.to_numpy(dtype=np.float64, copy=True),
            "equity": b_eq.to_numpy(dtype=np.float64, copy=True),
        }))

    print(f"  P3A_H4_BLEND_EQ_3S: 1x={blend_metrics['1x']} | 2x={blend_metrics['2x']} | 3x={blend_metrics['3x']}", flush=True)

    # Save structured artifacts
    out_daily = pd.concat(daily_frames, ignore_index=True)
    out_daily.to_parquet(DAILY_RETURNS_PARQUET, index=False)

    out_trades = pd.concat(trade_frames, ignore_index=True)
    out_trades.to_parquet(TRADES_PARQUET, index=False)

    # Summarize rejected single-pair & sleeve trials
    passed_trials = [r for r in all_records if r["passed_all_gates"]]
    rejected_trials = [r for r in all_records if not r["passed_all_gates"]]

    summary_payload = _sanitize_json({
        "phase": "3A",
        "description": "S/R, Channel, VWAP & Squeeze Mean-Reversion (Dev < 2024-07-01 UTC)",
        "dev_end_utc": DEV_END_UTC,
        "pre_post_split_utc": "2020-05-01",
        "acceptance_gates": {
            "min_pf_2x": GATE_MIN_PF_2X,
            "min_sharpe_2x": GATE_MIN_SHARPE_2X,
            "max_dd_pct_2x": GATE_MAX_DD_PCT,
            "min_trades": GATE_MIN_TRADES,
            "require_pre_2020_gt_0": True,
            "require_post_2020_gt_0": True,
        },
        "n_trials_logged": int(total_trials),
        "n_passed_trials": int(len(passed_trials)),
        "n_rejected_trials": int(len(rejected_trials)),
        "passed_trial_ids": [r["trial_id"] for r in passed_trials],
        "candidates": cand_summaries,
        "equal_weight_3sleeve_blend": blend_metrics,
        "artifacts": {
            "trials_jsonl": str(TRIALS_JSONL),
            "daily_returns_parquet": str(DAILY_RETURNS_PARQUET),
            "trades_parquet": str(TRADES_PARQUET),
        },
    })
    with open(CANDIDATES_JSON, "w", encoding="utf-8") as fh:
        json.dump(summary_payload, fh, indent=2, allow_nan=False)

    print(
        f"\nDONE Phase 3A in {time.time() - t_start:.1f}s | trials={total_trials} "
        f"(passed={len(passed_trials)}, rejected={len(rejected_trials)})",
        flush=True,
    )


if __name__ == "__main__":
    main()
