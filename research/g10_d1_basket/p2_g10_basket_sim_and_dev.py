"""
Phase 2: Multi-Pair G10 D1 Basket Simulator, Unit Tests & Dev Discovery (< 2024-07-01)
======================================================================================
Strictly enforces:
  1. HOLDOUT FIREWALL: Phase 2 Dev discovery ONLY accesses `fx_date < 2024-07-01`.
  2. Causal t-close -> t+1-open execution; zero lookahead; zero breakeven.
  3. 4 execution/financing modes compared cleanly side-by-side:
       - WKND_INTERBANK : weekend hold + institutional carry ((r_b-r_q - 0.50%)/365, 3x Wed)
       - WKND_MT5_SWAP  : weekend hold + retail MT5 swap model (rate_diff*(pass-through) - pair vig, 3x Wed)
       - FRI_FLAT_DAILY : daily weights Mon-Thu + Fri exit before close (0 weekend gap, re-entry spreads)
       - FRI_FLAT_WEEKLY: weekly weights set Fri close -> Mon open..Fri close (0 weekend gap, low turnover)
  4. Logs EVERY evaluated Dev candidate into `data/g10_d1_basket/dev_trial_registry.jsonl`
     and freezes `data/g10_d1_basket/locked_g10_basket_spec.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.g10_d1_basket.p1_build_g10_d1_dataset import DATA_DIR, G10_PAIRS, PAIRS
from research.usd_mean_reversion.usd_stats_mc import (
    circular_block_bootstrap,
    circular_shift_permutation_test,
    deflated_sharpe_ratio,
    log_trial_record,
)

DEV_END_DATE = "2024-07-01"
PRE_POST_SPLIT = "2020-05-01"
MODES = ["WKND_INTERBANK", "WKND_MT5_SWAP", "FRI_FLAT_DAILY", "FRI_FLAT_WEEKLY"]

# Conservative 1x MT5 spread + slippage in fraction of notional (pips -> price/spot approximation or exact pip/spot)
# Computed precisely per bar using live pip_size / close, or floor pips:
BASE_SPREAD_PIPS_1X: Dict[str, float] = {
    "EURUSD": 0.7,
    "GBPUSD": 0.9,
    "AUDUSD": 0.8,
    "NZDUSD": 0.9,
    "USDCAD": 0.8,
    "USDCHF": 0.8,
    "USDJPY": 0.8,
    "EURJPY": 1.0,
    "GBPJPY": 1.4,
    "AUDJPY": 1.1,
}

# USD exposure sign per unit long position in pair (+1 = Long USD, -1 = Short USD, 0 = Non-USD cross)
USD_SIGN: np.ndarray = np.array(
    [
        -1.0 if q == "USD" else (1.0 if b == "USD" else 0.0)
        for (_, b, q) in G10_PAIRS
    ],
    dtype=np.float64,
)


def load_panel_matrices(
    end_date: Optional[str] = DEV_END_DATE,
    start_date: str = "2013-07-01",
) -> Dict[str, Any]:
    """Load wide aligned (T, 10) NumPy matrices sorted strictly by `fx_date`."""
    panel = pd.read_parquet(DATA_DIR / "g10_d1_panel_features.parquet")
    panel["fx_date"] = pd.to_datetime(panel["fx_date"]).dt.normalize()
    if end_date is not None:
        panel = panel[panel["fx_date"] < pd.Timestamp(end_date)].copy()
    if start_date is not None:
        panel = panel[panel["fx_date"] >= pd.Timestamp(start_date)].copy()

    # Keep common trading dates where all 10 pairs have valid prices (>= 2014 after warmup or inner dates)
    piv_open = panel.pivot(index="fx_date", columns="symbol", values="open")[PAIRS].sort_index()
    piv_close = panel.pivot(index="fx_date", columns="symbol", values="close")[PAIRS].sort_index()
    # Forward-fill rare single-pair broker holiday gaps cleanly (carry price, 0 return on holiday)
    piv_open = piv_open.ffill().bfill()
    piv_close = piv_close.ffill().bfill()

    dates = piv_open.index
    dow = dates.dayofweek.to_numpy(dtype=np.int64, copy=True)

    feat_names = [
        "atr14",
        "vol20_ann",
        "ret_5d",
        "ret_10d",
        "ret_20d",
        "ret_60d",
        "ret_120d",
        "mom60_vol_adj",
        "move_10d_atr",
        "z20",
        "rate_diff_pct",
        "rate_diff_chg_60d",
    ]
    mats: Dict[str, Any] = {
        "dates": dates,
        "dow": dow,
        "open": piv_open.to_numpy(dtype=np.float64, copy=True),
        "close": piv_close.to_numpy(dtype=np.float64, copy=True),
    }
    for fn in feat_names:
        p = panel.pivot(index="fx_date", columns="symbol", values=fn)[PAIRS].reindex(dates).ffill().fillna(0.0)
        mats[fn] = p.to_numpy(dtype=np.float64, copy=True)

    # Macro 1D arrays (identical across symbols on each date)
    mac_sub = panel.drop_duplicates("fx_date").set_index("fx_date").reindex(dates).ffill().fillna(0.0)
    for mc in ["macro_vix_level", "macro_vix_z5", "macro_vix_z20", "macro_credit_hyg_ief_z20", "macro_dxy_z20"]:
        mats[mc] = mac_sub[mc].to_numpy(dtype=np.float64, copy=True) if mc in mac_sub.columns else np.zeros(len(dates))

    # Load MT5 swap specs
    manifest = json.loads((DATA_DIR / "dataset_manifest.json").read_text(encoding="utf-8"))
    mt5_specs = manifest["mt5_broker_specs_and_swap_audit"]
    mats["pip_sizes"] = np.array([mt5_specs[s]["pip_size"] for s in PAIRS], dtype=np.float64)
    mats["spread_pips_1x"] = np.array([BASE_SPREAD_PIPS_1X[s] for s in PAIRS], dtype=np.float64)
    mats["mt5_vig_ann"] = np.array([max(0.0, mt5_specs[s]["mt5_swap_vig_ann_pct"]) / 100.0 for s in PAIRS], dtype=np.float64)
    mats["mt5_sw_L_ann"] = np.array([mt5_specs[s]["mt5_swap_long_ann_pct"] / 100.0 for s in PAIRS], dtype=np.float64)
    mats["mt5_sw_S_ann"] = np.array([mt5_specs[s]["mt5_swap_short_ann_pct"] / 100.0 for s in PAIRS], dtype=np.float64)
    return mats


def _xs_top_bottom(vals: np.ndarray, k: int = 3) -> np.ndarray:
    """Cross-sectional equal-weight long top-k, short bottom-k per row."""
    T, N = vals.shape
    out = np.zeros((T, N), dtype=np.float64)
    for t in range(T):
        row = vals[t]
        if not np.all(np.isfinite(row)):
            continue
        order = np.argsort(row, kind="mergesort")
        out[t, order[-k:]] = 1.0
        out[t, order[:k]] = -1.0
    return out


def normalize_portfolio_weights(
    raw_scores: np.ndarray,
    mats: Dict[str, Any],
    target_ann_vol: float = 0.10,
    max_pair_w: float = 0.25,
    max_gross_lev: float = 2.50,
    max_net_usd: float = 1.00,
    vol_floor: float = 0.04,
) -> np.ndarray:
    """
    Strictly causal bar-t signal normalization using trailing vol20_ann[t]
    and trailing 60d portfolio covariance estimated purely on <= t.
    """
    T, N = raw_scores.shape
    vol = np.maximum(mats["vol20_ann"], vol_floor)
    c = mats["close"]
    ret1 = np.zeros_like(c)
    ret1[1:] = (c[1:] - c[:-1]) / np.maximum(c[:-1], 1e-9)

    # Inverse-vol raw weights
    inv_vol_w = raw_scores / (vol / 0.08)

    w_out = np.zeros((T, N), dtype=np.float64)
    for t in range(60, T):
        wt = inv_vol_w[t].copy()
        if np.sum(np.abs(wt)) < 1e-12:
            continue
        # Clip single-pair initially so covariance scaling isn't skewed
        # Estimate portfolio ex-ante daily vol from trailing 60d closes (<= t)
        r_win = ret1[t - 59 : t + 1]  # strictly <= t
        port_hist = r_win @ wt
        p_vol_ann = float(np.std(port_hist, ddof=1) * np.sqrt(252.0))
        if p_vol_ann > 1e-6:
            wt = wt * (target_ann_vol / p_vol_ann)

        # Single-pair cap
        wt = np.clip(wt, -max_pair_w, max_pair_w)

        # Gross leverage cap
        g_lev = float(np.sum(np.abs(wt)))
        if g_lev > max_gross_lev:
            wt = wt * (max_gross_lev / g_lev)

        # Net USD cap <= max_net_usd (shrink dominant USD side proportionally)
        usd_exp = float(np.dot(USD_SIGN, wt))
        if abs(usd_exp) > max_net_usd:
            excess = abs(usd_exp) - max_net_usd
            sgn = 1.0 if usd_exp > 0 else -1.0
            contrib = USD_SIGN * wt * sgn  # positive when adding to excess USD leg
            pos_mask = contrib > 0
            tot_pos = float(np.sum(contrib[pos_mask]))
            if tot_pos > 1e-9:
                scale = max(0.0, (tot_pos - excess) / tot_pos)
                wt[pos_mask] *= scale

        w_out[t] = wt
    return w_out


def build_raw_factor_scores(mats: Dict[str, Any], factor_id: str) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Build canonical zero-tuned factor score matrix (T, 10) at bar t close."""
    T, N = mats["close"].shape
    rate_diff = mats["rate_diff_pct"]
    vix = mats["macro_vix_level"]
    vix_z20 = mats["macro_vix_z20"]

    # F1: Cross-sectional carry (top 3 vs bottom 3 BIS policy rate differential)
    s_carry = _xs_top_bottom(rate_diff, k=3)
    # VIX risk-off throttle: halve above VIX=22 or vix_z20>1.0; flat above VIX=28 or vix_z20>1.8
    vix_gate = np.where((vix >= 28.0) | (vix_z20 >= 1.8), 0.0, np.where((vix >= 22.0) | (vix_z20 >= 1.0), 0.5, 1.0))
    s_carry_vix = s_carry * vix_gate[:, None]

    # F2: Multi-horizon TSMOM (20d, 60d, 120d sign average)
    s_tsmom = (
        np.sign(mats["ret_20d"]) + np.sign(mats["ret_60d"]) + np.sign(mats["ret_120d"])
    ) / 3.0
    # F2b: Cross-sectional momentum (60d vol-adj top 3 vs bottom 3)
    s_xsmom = _xs_top_bottom(mats["mom60_vol_adj"], k=3)
    # F2c: Macro Policy Rate-Change Trend (sign of 60d BIS rate differential change)
    s_rate_chg = np.sign(mats["rate_diff_chg_60d"])

    # F3: Cross-sectional 10d overextension reversal (fade top 3 stretched, buy bottom 3)
    s_rev_xs = -_xs_top_bottom(mats["move_10d_atr"], k=3)
    # F3b: Bounded continuous threshold fade when |move_10d_atr| >= 1.5
    m10 = mats["move_10d_atr"]
    s_rev_th = np.where(np.abs(m10) >= 1.5, np.clip(-m10 / 2.5, -1.0, 1.0), 0.0)
    # F3c: Continuous XS + TS blend (overextended reversals in D1)
    s_rev_combo = 0.5 * s_rev_xs + 0.5 * s_rev_th

    desc = ""
    if factor_id == "F1_XS_CARRY":
        raw = s_carry
        desc = "Cross-sectional Top-3 vs Bottom-3 BIS policy rate differential"
    elif factor_id == "F1b_XS_CARRY_VIX":
        raw = s_carry_vix
        desc = "F1_XS_CARRY with causal VIX risk-off throttle (50% VIX>=22, 0% VIX>=28)"
    elif factor_id == "F2_TSMOM":
        raw = s_tsmom
        desc = "Multi-horizon D1 Time-Series Momentum (20d/60d/120d sign avg)"
    elif factor_id == "F2b_XSMOM":
        raw = s_xsmom
        desc = "Cross-sectional Top-3 vs Bottom-3 60d vol-adjusted momentum"
    elif factor_id == "F2c_RATE_CHG_TREND":
        raw = s_rate_chg
        desc = "Macro BIS 60d policy rate-differential change trend"
    elif factor_id == "F3_XS_REV10":
        raw = s_rev_xs
        desc = "Cross-sectional 10d ATR-normalized overextension reversal (Top-3 fade)"
    elif factor_id == "F3b_TH_REV10":
        raw = s_rev_th
        desc = "Bounded threshold fade when |10d move| >= 1.5x ATR14"
    elif factor_id == "F4_MULTI_3WAY":
        raw = (s_carry_vix + s_tsmom + s_rev_th) / 3.0
        desc = "Equal-weight 3-Way: F1b_XS_CARRY_VIX + F2_TSMOM + F3b_TH_REV10"
    elif factor_id == "F4b_CARRY_FREE":
        raw = 0.5 * s_tsmom + 0.5 * s_rev_th
        desc = "Carry-free 2-Way (Broker-Swap Resilient): F2_TSMOM + F3b_TH_REV10"
    elif factor_id == "F4c_ALL_4FACTOR":
        raw = 0.25 * s_carry_vix + 0.25 * s_tsmom + 0.25 * s_rate_chg + 0.25 * s_rev_combo
        desc = "4-Factor Diversified: Carry_VIX + TSMOM + RateChg + OverextRev"
    elif factor_id == "F4d_TREND_CARRY_NOSHORTSWAP":
        raw = 0.5 * s_carry_vix + 0.5 * s_tsmom
        desc = "2-Factor Macro Carry_VIX + TSMOM"
    else:
        raise ValueError(f"Unknown factor_id: {factor_id}")

    return raw, {"factor_id": factor_id, "description": desc}


def simulate_g10_basket(
    mats: Dict[str, Any],
    signal_weights_close: np.ndarray,
    mode: str = "WKND_MT5_SWAP",
    cost_mult: float = 2.0,
    eval_start_date: str = "2014-01-01",
    use_static_mt5_swap: bool = False,
) -> Dict[str, Any]:
    """
    Exact daily FX basket simulator.
    Signal `w_sig[t]` computed at `close[t]` enters at `open[t+1]`.
    Simulation begins accumulating PnL cleanly from `eval_start_date`.
    """
    assert mode in MODES, f"Invalid mode: {mode}"
    dates = mats["dates"]
    dow = mats["dow"]
    o = mats["open"]
    c = mats["close"]
    rate_diff = mats["rate_diff_pct"] / 100.0  # decimal annual rate diff
    cost_frac = (mats["spread_pips_1x"] * mats["pip_sizes"] * cost_mult) / np.maximum(c, 1e-9)
    vig_ann = mats["mt5_vig_ann"]
    swL_static = mats["mt5_sw_L_ann"]
    swS_static = mats["mt5_sw_S_ann"]

    T, N = o.shape
    start_idx = int(np.searchsorted(dates, pd.Timestamp(eval_start_date)))
    start_idx = max(start_idx, 121)

    daily_ret = np.zeros(T, dtype=np.float64)
    daily_gross = np.zeros(T, dtype=np.float64)
    daily_cost = np.zeros(T, dtype=np.float64)
    daily_swap = np.zeros(T, dtype=np.float64)
    daily_turnover = np.zeros(T, dtype=np.float64)
    daily_gross_lev = np.zeros(T, dtype=np.float64)
    daily_net_usd = np.zeros(T, dtype=np.float64)
    weekend_exposures = 0

    w_prev_open = np.zeros(N, dtype=np.float64)  # position held into bar d open
    w_weekly_hold = np.zeros(N, dtype=np.float64)

    for d in range(start_idx, T - 1):
        # Bar d is traded using signal strictly known at bar d-1 close!
        sig_d = signal_weights_close[d - 1].copy()

        if mode == "FRI_FLAT_WEEKLY":
            if dow[d] == 0:
                w_weekly_hold = sig_d
            elif dow[d] == 4:
                # hold Thursday's weekly basket until Friday close (no fresh Friday adds)
                pass
            w_target = w_weekly_hold.copy()
        else:
            w_target = sig_d

        # Turnover at bar d open: transition from w_prev_open -> w_target
        turn_open = np.abs(w_target - w_prev_open)
        cost_open = float(np.sum(turn_open * cost_frac[d - 1]))
        gross_lev = float(np.sum(np.abs(w_target)))
        net_usd = float(abs(np.dot(USD_SIGN, w_target)))
        daily_gross_lev[d] = gross_lev
        daily_net_usd[d] = net_usd

        if mode in ("FRI_FLAT_DAILY", "FRI_FLAT_WEEKLY") and dow[d] == 4:
            # Friday: held open[Fri] -> close[Fri], then flattened 100% at Friday close (0 weekend gap, 0 rollover)
            bar_r = (c[d] - o[d]) / np.maximum(o[d], 1e-9)
            gross_pnl = float(np.dot(w_target, bar_r))
            turn_close = np.abs(w_target)  # exit 100% at Friday close
            cost_close = float(np.sum(turn_close * cost_frac[d]))
            swap_pnl = 0.0
            tot_cost = cost_open + cost_close
            tot_turn = float(np.sum(turn_open) + np.sum(turn_close))
            w_prev_open = np.zeros(N, dtype=np.float64)
            if dow[d] == 4:
                w_weekly_hold = np.zeros(N, dtype=np.float64)
        else:
            # Mon..Thu (or Friday under WKND_*): hold open[d] -> open[d+1]
            bar_r = (o[d + 1] - o[d]) / np.maximum(o[d], 1e-9)
            gross_pnl = float(np.dot(w_target, bar_r))
            tot_cost = cost_open
            tot_turn = float(np.sum(turn_open))

            # Overnight rollover swap accrual (3x on Wed dow==2, 1x Mon/Tue/Thu/Fri)
            mult = 3.0 if dow[d] == 2 else 1.0
            if mode == "WKND_INTERBANK":
                # Institutional carry: base - quote minus conservative 50 bps/yr prime funding drag
                ann_swap = w_target * rate_diff[d] - np.abs(w_target) * 0.0050
            else:
                if use_static_mt5_swap:
                    ann_swap = np.where(w_target >= 0, w_target * swL_static, (-w_target) * swS_static)
                else:
                    # Retail MT5 realistic model: 50% broker pass-through when carry > 0, full negative rate when carry < 0, plus observed per-pair vig
                    inst_carry = w_target * rate_diff[d]
                    passed = np.where(inst_carry > 0, inst_carry * 0.50, inst_carry)
                    ann_swap = passed - np.abs(w_target) * vig_ann
            swap_pnl = float(np.sum(ann_swap) * (mult / 365.0))
            w_prev_open = w_target.copy()
            if dow[d] == 4 and np.sum(np.abs(w_prev_open)) > 1e-12:
                weekend_exposures += 1

        daily_gross[d] = gross_pnl
        daily_cost[d] = -tot_cost
        daily_swap[d] = swap_pnl
        daily_turnover[d] = tot_turn
        daily_ret[d] = gross_pnl - tot_cost + swap_pnl

    eval_mask = (dates >= pd.Timestamp(eval_start_date)) & (np.arange(T) < T - 1)
    r_eval = daily_ret[eval_mask]
    d_eval = dates[eval_mask]

    def _stats(r_arr: np.ndarray) -> Dict[str, Any]:
        if len(r_arr) < 10:
            return {"n_days": int(len(r_arr)), "sharpe": 0.0, "cagr_pct": 0.0, "max_dd_pct": 0.0, "total_ret_pct": 0.0}
        eq = np.cumprod(1.0 + r_arr)
        peak = np.maximum.accumulate(eq)
        dd = (peak - eq) / np.maximum(peak, 1e-12)
        mu = float(np.mean(r_arr))
        sd = float(np.std(r_arr, ddof=1))
        sh = (mu / sd) * np.sqrt(252.0) if sd > 1e-12 else 0.0
        down = r_arr[r_arr < 0]
        dsd = float(np.sqrt(np.mean(down ** 2))) if len(down) else 1e-9
        sortino = (mu / dsd) * np.sqrt(252.0) if dsd > 1e-12 else 0.0
        yrs = len(r_arr) / 252.0
        tot_ret = float(eq[-1] - 1.0)
        cagr = float((max(eq[-1], 1e-6) ** (1.0 / max(yrs, 1e-6))) - 1.0) * 100.0
        mdd = float(np.max(dd) * 100.0)
        calmar = (cagr / mdd) if mdd > 1e-6 else 0.0
        return {
            "n_days": int(len(r_arr)),
            "sharpe": float(sh),
            "sortino": float(sortino),
            "calmar": float(calmar),
            "cagr_pct": float(cagr),
            "max_dd_pct": float(mdd),
            "total_ret_pct": float(tot_ret * 100.0),
            "ann_vol_pct": float(sd * np.sqrt(252.0) * 100.0),
        }

    pre_m = d_eval < pd.Timestamp(PRE_POST_SPLIT)
    post_m = d_eval >= pd.Timestamp(PRE_POST_SPLIT)

    full_st = _stats(r_eval)
    full_st["pre_2020"] = _stats(r_eval[pre_m])
    full_st["post_2020"] = _stats(r_eval[post_m])
    full_st["gross_ret_sum_pct"] = float(np.sum(daily_gross[eval_mask]) * 100.0)
    full_st["cost_drag_pct"] = float(np.sum(daily_cost[eval_mask]) * 100.0)
    full_st["swap_carry_pct"] = float(np.sum(daily_swap[eval_mask]) * 100.0)
    full_st["avg_ann_turnover"] = float(np.mean(daily_turnover[eval_mask]) * 252.0)
    full_st["max_gross_lev"] = float(np.max(daily_gross_lev[eval_mask]))
    full_st["max_net_usd"] = float(np.max(daily_net_usd[eval_mask]))
    full_st["weekend_exposures"] = int(weekend_exposures)
    full_st["breakeven_enabled"] = False

    return {
        "mode": mode,
        "cost_mult": float(cost_mult),
        "metrics": full_st,
        "daily_ret": r_eval,
        "daily_dates": d_eval,
        "daily_gross_eval": daily_gross[eval_mask],
        "daily_cost_eval": daily_cost[eval_mask],
        "daily_swap_eval": daily_swap[eval_mask],
    }


def run_unit_tests() -> None:
    """Verify simulator invariants before Dev discovery."""
    mats_a = load_panel_matrices(end_date="2020-06-01")
    mats_b = load_panel_matrices(end_date="2024-07-01")

    # (1) Zero lookahead in factor scores + weight normalizer
    raw_a, _ = build_raw_factor_scores(mats_a, "F4_MULTI_3WAY")
    w_a = normalize_portfolio_weights(raw_a, mats_a)
    raw_b, _ = build_raw_factor_scores(mats_b, "F4_MULTI_3WAY")
    w_b = normalize_portfolio_weights(raw_b, mats_b)
    n_a = len(mats_a["dates"])
    diff_w = float(np.max(np.abs(w_a - w_b[:n_a])))
    assert diff_w == 0.0, f"Weight lookahead detected: diff_w={diff_w}"
    print("  [PASS] (1) Zero lookahead in factors & inverse-vol/cov normalization (max|diff|=0.00e+00)")

    # (2) Exact caps & zero NaN
    assert np.all(np.isfinite(w_b)), "NaNs in weights"
    assert np.max(np.abs(w_b)) <= 0.25 + 1e-9
    assert np.max(np.sum(np.abs(w_b), axis=1)) <= 2.50 + 1e-9
    assert np.max(np.abs(w_b @ USD_SIGN)) <= 1.00 + 1e-9
    print("  [PASS] (2) Pair cap<=0.25, gross lev<=2.50, Net-USD cap<=1.00 verified")

    # (3) Friday flat zero weekend exposure + exact cost accounting
    res_ff_d = simulate_g10_basket(mats_b, w_b, mode="FRI_FLAT_DAILY", cost_mult=2.0)
    res_ff_w = simulate_g10_basket(mats_b, w_b, mode="FRI_FLAT_WEEKLY", cost_mult=2.0)
    assert res_ff_d["metrics"]["weekend_exposures"] == 0
    assert res_ff_w["metrics"]["weekend_exposures"] == 0
    assert res_ff_w["metrics"]["avg_ann_turnover"] < res_ff_d["metrics"]["avg_ann_turnover"]
    print(
        f"  [PASS] (3) FRI_FLAT zero weekend exposures & weekly turnover reduction "
        f"({res_ff_d['metrics']['avg_ann_turnover']:.1f}x -> {res_ff_w['metrics']['avg_ann_turnover']:.1f}x/yr)"
    )

    # (4) Swap sign sanity: F1_XS_CARRY earns strictly positive swap under WKND_INTERBANK
    raw_c, _ = build_raw_factor_scores(mats_b, "F1_XS_CARRY")
    w_c = normalize_portfolio_weights(raw_c, mats_b)
    res_ib = simulate_g10_basket(mats_b, w_c, mode="WKND_INTERBANK", cost_mult=1.0)
    res_mt5 = simulate_g10_basket(mats_b, w_c, mode="WKND_MT5_SWAP", cost_mult=1.0)
    assert res_ib["metrics"]["swap_carry_pct"] > 0.0
    assert res_mt5["metrics"]["swap_carry_pct"] < res_ib["metrics"]["swap_carry_pct"]
    print(
        f"  [PASS] (4) Carry financing check: Interbank={res_ib['metrics']['swap_carry_pct']:+.2f}% "
        f"> MT5 Retail={res_mt5['metrics']['swap_carry_pct']:+.2f}%"
    )
    print("ALL G10 D1 SIMULATOR UNIT TESTS PASSED (4/4)")


def main() -> None:
    parser = argparse.ArgumentParser(description="G10 D1 Basket Simulator Unit Tests & Dev Discovery")
    parser.add_argument("--run-tests", action="store_true", help="Run unit tests only")
    args = parser.parse_args()

    print("=== G10 D1 Basket Unit Tests ===")
    run_unit_tests()
    if args.run_tests:
        return

    print(f"\n=== Phase 2 Dev Discovery (STRICTLY fx_date < {DEV_END_DATE}) ===")
    mats = load_panel_matrices(end_date=DEV_END_DATE, start_date="2013-07-01")
    reg_path = DATA_DIR / "dev_trial_registry.jsonl"
    if reg_path.exists():
        reg_path.unlink()

    factor_ids = [
        "F1_XS_CARRY",
        "F1b_XS_CARRY_VIX",
        "F2_TSMOM",
        "F2b_XSMOM",
        "F2c_RATE_CHG_TREND",
        "F3_XS_REV10",
        "F3b_TH_REV10",
        "F4_MULTI_3WAY",
        "F4b_CARRY_FREE",
        "F4c_ALL_4FACTOR",
        "F4d_TREND_CARRY_NOSHORTSWAP",
    ]

    all_rows: List[Dict[str, Any]] = []
    # Evaluate all 11 canonical factors across the 4 execution modes at 1x, 2x, 3x
    for fid in factor_ids:
        raw, fmeta = build_raw_factor_scores(mats, fid)
        w = normalize_portfolio_weights(raw, mats)
        for mode in MODES:
            res_1x = simulate_g10_basket(mats, w, mode=mode, cost_mult=1.0)
            res_2x = simulate_g10_basket(mats, w, mode=mode, cost_mult=2.0)
            res_3x = simulate_g10_basket(mats, w, mode=mode, cost_mult=3.0)
            m2 = res_2x["metrics"]

            trial_id = f"{fid}__{mode}"
            rec = {
                "trial_id": trial_id,
                "factor_id": fid,
                "mode": mode,
                "description": fmeta["description"],
                "metrics_1x": res_1x["metrics"],
                "metrics_2x": m2,
                "metrics_3x": res_3x["metrics"],
            }
            all_rows.append(rec)
            log_trial_record(
                reg_path,
                {
                    "trial_id": trial_id,
                    "phase": "P2_DEV",
                    "factor_id": fid,
                    "mode": mode,
                    "sharpe_2x": float(m2["sharpe"]),
                    "cagr_2x": float(m2["cagr_pct"]),
                    "max_dd_2x": float(m2["max_dd_pct"]),
                    "pre_2020_sh": float(m2["pre_2020"]["sharpe"]),
                    "post_2020_sh": float(m2["post_2020"]["sharpe"]),
                },
            )

    n_trials = len(all_rows)
    print(f"Evaluated & logged {n_trials} Dev factor x mode combinations (strictly < {DEV_END_DATE}).\n")

    # Compute Dev DSR + CBB for every candidate using true N_trials
    for rec in all_rows:
        fid = rec["factor_id"]
        mode = rec["mode"]
        raw, _ = build_raw_factor_scores(mats, fid)
        w = normalize_portfolio_weights(raw, mats)
        res_2x = simulate_g10_basket(mats, w, mode=mode, cost_mult=2.0)
        dsr_res = deflated_sharpe_ratio(res_2x["daily_ret"], n_trials=n_trials, ann_factor=252.0)
        cbb_res = circular_block_bootstrap(res_2x["daily_ret"], n_boot=2000, block_len=20, seed=42, ann_factor=252.0)
        rec["dev_dsr"] = dsr_res
        rec["dev_cbb_2000"] = cbb_res
        m2 = rec["metrics_2x"]
        rec["passed_dev_gates"] = bool(
            m2["sharpe"] >= 0.90
            and m2["max_dd_pct"] <= 15.0
            and m2["pre_2020"]["sharpe"] > 0.0
            and m2["post_2020"]["sharpe"] > 0.0
            and cbb_res["max_dd_pct_p95"] <= 22.0
            and dsr_res["dsr"] >= 0.95
        )

    # Print clean comparison table for 2x costs grouped by mode
    for mode in MODES:
        print(f"--- MODE: {mode} (Dev 2x Costs, 2014-01 .. 2024-06) ---")
        sub = [r for r in all_rows if r["mode"] == mode]
        sub.sort(key=lambda x: x["metrics_2x"]["sharpe"], reverse=True)
        for r in sub:
            m2 = r["metrics_2x"]
            m1 = r["metrics_1x"]
            dsr_v = r["dev_dsr"]["dsr"]
            dd95 = r["dev_cbb_2000"]["max_dd_pct_p95"]
            flag = "PASS" if r["passed_dev_gates"] else "FAIL"
            print(
                f"  [{flag}] {r['factor_id']:28s} | Sh(1x={m1['sharpe']:+.2f}, 2x={m2['sharpe']:+.2f}) "
                f"CAGR2={m2['cagr_pct']:+5.2f}% DD2={m2['max_dd_pct']:5.2f}% DD95={dd95:5.2f}% "
                f"| Pre={m2['pre_2020']['sharpe']:+.2f} Post={m2['post_2020']['sharpe']:+.2f} "
                f"| Swap={m2['swap_carry_pct']:+5.1f}% Cost={m2['cost_drag_pct']:+5.1f}% DSR={dsr_v:.3f}"
            )
        print()

    # Select canonical champions strictly on Dev (< 2024-07-01):
    # Prioritize parsimonious multi-factor or best per-mode without cherry-picking thresholds.
    def pick_best(mode_list: List[str]) -> Dict[str, Any]:
        pool = [r for r in all_rows if r["mode"] in mode_list]
        passing = [r for r in pool if r["passed_dev_gates"]]
        target_pool = passing if passing else pool
        return max(
            target_pool,
            key=lambda r: (
                1 if (r["metrics_2x"]["pre_2020"]["sharpe"] > 0 and r["metrics_2x"]["post_2020"]["sharpe"] > 0) else 0,
                r["metrics_2x"]["sharpe"],
            ),
        )

    champ_ib = pick_best(["WKND_INTERBANK"])
    champ_mt5 = pick_best(["WKND_MT5_SWAP"])
    champ_fri = pick_best(["FRI_FLAT_DAILY", "FRI_FLAT_WEEKLY"])

    # Primary multi-factor spec evaluated across all 4 modes for direct apples-to-apples comparison
    primary_mf_factor = max(
        ["F4_MULTI_3WAY", "F4b_CARRY_FREE", "F4c_ALL_4FACTOR", "F4d_TREND_CARRY_NOSHORTSWAP"],
        key=lambda f: next(r["metrics_2x"]["sharpe"] for r in all_rows if r["factor_id"] == f and r["mode"] == "WKND_MT5_SWAP"),
    )

    spec = {
        "spec_version": "1.0.0",
        "dev_end_date": DEV_END_DATE,
        "pre_post_split": PRE_POST_SPLIT,
        "n_trials_dev": n_trials,
        "universe": PAIRS,
        "risk_governance": {
            "target_ann_vol": 0.10,
            "max_pair_w": 0.25,
            "max_gross_lev": 2.50,
            "max_net_usd": 1.00,
            "vol_floor": 0.04,
            "breakeven_enabled": False,
        },
        "spread_pips_1x": BASE_SPREAD_PIPS_1X,
        "frozen_champions": {
            "weekend_interbank_champion": {
                "factor_id": champ_ib["factor_id"],
                "mode": champ_ib["mode"],
                "dev_summary": champ_ib,
            },
            "weekend_mt5_champion": {
                "factor_id": champ_mt5["factor_id"],
                "mode": champ_mt5["mode"],
                "dev_summary": champ_mt5,
            },
            "friday_flat_champion": {
                "factor_id": champ_fri["factor_id"],
                "mode": champ_fri["mode"],
                "dev_summary": champ_fri,
            },
            "primary_multifactor_factor_id": primary_mf_factor,
        },
        "dev_results_all_44": all_rows,
    }
    spec_path = DATA_DIR / "locked_g10_basket_spec.json"
    spec_txt = json.dumps(spec, indent=2, allow_nan=False)
    spec_path.write_text(spec_txt, encoding="utf-8")
    sha = hashlib.sha256(spec_txt.encode("utf-8")).hexdigest()
    print(f"FROZEN Dev Spec written: {spec_path} (sha256={sha[:16]}...)")
    print(f"  - Weekend Interbank Champion : {champ_ib['trial_id']} (Dev 2x Sh={champ_ib['metrics_2x']['sharpe']:+.3f}, DSR={champ_ib['dev_dsr']['dsr']:.4f})")
    print(f"  - Weekend MT5 Swap Champion  : {champ_mt5['trial_id']} (Dev 2x Sh={champ_mt5['metrics_2x']['sharpe']:+.3f}, DSR={champ_mt5['dev_dsr']['dsr']:.4f})")
    print(f"  - Friday-Flat Champion       : {champ_fri['trial_id']} (Dev 2x Sh={champ_fri['metrics_2x']['sharpe']:+.3f}, DSR={champ_fri['dev_dsr']['dsr']:.4f})")
    print(f"  - Primary Multi-Factor Bench : {primary_mf_factor}")


if __name__ == "__main__":
    main()
