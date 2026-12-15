"""
Phase 3: ONE-SHOT Sealed Holdout (2024-07-01 .. 2026-12-04), Monte Carlo & Desk Orthogonality
==============================================================================================
Loads frozen `data/g10_d1_basket/locked_g10_basket_spec.json` verbatim (ZERO Holdout tuning),
replays full 2014-01-01 .. 2026-12-04, verifies bit-for-bit Dev parity (< 2024-07-01), isolates
the Sealed Holdout across all 4 execution/financing modes + live static MT5 swap check, and runs:
  - 5,000-trial Circular Block Bootstrap (block_len=20d)
  - Bailey & Lopez de Prado DSR with exact Dev N_trials=44
  - 1,000-trial Circular-Shift Signal Permutation Test (shifts raw signal rows across dates)
  - Per-pair & per-year breakdown (2014..2026)
  - Live Desk Orthogonality vs Cross-Asset 80h + GBPJPY Purged WF (read-only)
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.g10_d1_basket.p1_build_g10_d1_dataset import DATA_DIR, PAIRS
from research.g10_d1_basket.p2_g10_basket_sim_and_dev import (
    DEV_END_DATE,
    MODES,
    USD_SIGN,
    build_raw_factor_scores,
    load_panel_matrices,
    normalize_portfolio_weights,
    simulate_g10_basket,
)
from research.usd_mean_reversion.usd_stats_mc import (
    circular_block_bootstrap,
    deflated_sharpe_ratio,
)

HOLDOUT_START = "2024-07-01"


def compute_subperiod_stats(r_arr: np.ndarray) -> Dict[str, Any]:
    if len(r_arr) < 5:
        return {"n_days": int(len(r_arr)), "sharpe": 0.0, "cagr_pct": 0.0, "max_dd_pct": 0.0, "total_ret_pct": 0.0}
    eq = np.cumprod(1.0 + r_arr)
    peak = np.maximum.accumulate(eq)
    dd = (peak - eq) / np.maximum(peak, 1e-12)
    mu = float(np.mean(r_arr))
    sd = float(np.std(r_arr, ddof=1))
    sh = (mu / sd) * math.sqrt(252.0) if sd > 1e-12 else 0.0
    down = r_arr[r_arr < 0]
    dsd = float(np.sqrt(np.mean(down ** 2))) if len(down) else 1e-9
    sortino = (mu / dsd) * math.sqrt(252.0) if dsd > 1e-12 else 0.0
    yrs = len(r_arr) / 252.0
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
        "total_ret_pct": float((eq[-1] - 1.0) * 100.0),
        "ann_vol_pct": float(sd * math.sqrt(252.0) * 100.0),
    }


def run_circular_shift_perm_basket(
    mats: Dict[str, Any],
    weights_full: np.ndarray,
    mode: str,
    eval_start_date: str,
    obs_sharpe: float,
    cost_mult: float = 2.0,
    n_perm: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Fast vectorized circular-shift signal permutation test with strict shift=0 parity assert.
    Circularly shifts weight matrix along time axis inside the evaluation slice.
    """
    dates = mats["dates"]
    dow = mats["dow"]
    o = mats["open"]
    c = mats["close"]
    rate_diff = mats["rate_diff_pct"] / 100.0
    cost_frac = (mats["spread_pips_1x"] * mats["pip_sizes"] * cost_mult) / np.maximum(c, 1e-9)
    vig_ann = mats["mt5_vig_ann"]

    T = len(dates)
    start_idx = max(int(np.searchsorted(dates, pd.Timestamp(eval_start_date))), 121)
    # Bar slice evaluated: d in [start_idx, T - 1), matching simulate_g10_basket identically
    L = (T - 1) - start_idx
    dow_sl = dow[start_idx : T - 1]
    is_fri_flat = (mode in ("FRI_FLAT_DAILY", "FRI_FLAT_WEEKLY")) & (dow_sl == 4)

    bar_r = np.where(
        is_fri_flat[:, None],
        (c[start_idx : T - 1] - o[start_idx : T - 1]) / np.maximum(o[start_idx : T - 1], 1e-9),
        (o[start_idx + 1 : T] - o[start_idx : T - 1]) / np.maximum(o[start_idx : T - 1], 1e-9),
    )
    cost_open_f = cost_frac[start_idx - 1 : T - 2]
    cost_close_f = np.where(is_fri_flat[:, None], cost_frac[start_idx : T - 1], 0.0)

    mult = np.where(dow_sl == 2, 3.0, 1.0)
    rd_sl = rate_diff[start_idx : T - 1]
    if mode == "WKND_INTERBANK":
        s_L = (rd_sl - 0.0050) * (mult[:, None] / 365.0)
        s_S = (-rd_sl - 0.0050) * (mult[:, None] / 365.0)
    else:
        inst_L = rd_sl
        inst_S = -rd_sl
        s_L = (np.where(inst_L > 0, inst_L * 0.50, inst_L) - vig_ann[None, :]) * (mult[:, None] / 365.0)
        s_S = (np.where(inst_S > 0, inst_S * 0.50, inst_S) - vig_ann[None, :]) * (mult[:, None] / 365.0)
    s_L = np.where(is_fri_flat[:, None], 0.0, s_L)
    s_S = np.where(is_fri_flat[:, None], 0.0, s_S)

    w_eval_slice = weights_full[start_idx - 1 : T - 2].copy()
    is_mon = dow_sl == 0
    mon_idx = np.maximum.accumulate(np.where(is_mon, np.arange(L), 0))
    has_mon = np.zeros(L, dtype=bool)
    active_wk = False
    for d_i in range(L):
        if is_mon[d_i]:
            active_wk = True
        has_mon[d_i] = active_wk
        if is_fri_flat[d_i]:
            active_wk = False
    fri_prev_mask = np.zeros(L, dtype=bool)
    fri_prev_mask[1:] = ~is_fri_flat[:-1]

    def _eval_vec_sharpe(w_sig: np.ndarray) -> float:
        if mode == "FRI_FLAT_WEEKLY":
            w_t = np.where(has_mon[:, None], w_sig[mon_idx], 0.0)
        else:
            w_t = w_sig
        w_prev = np.zeros_like(w_t)
        w_prev[1:] = np.where(fri_prev_mask[1:, None], w_t[:-1], 0.0)

        gross = np.sum(w_t * bar_r, axis=1)
        c_open = np.sum(np.abs(w_t - w_prev) * cost_open_f, axis=1)
        c_close = np.sum(np.abs(w_t) * cost_close_f, axis=1)
        swap = np.sum(np.where(w_t >= 0.0, w_t * s_L, (-w_t) * s_S), axis=1)
        ret = gross - (c_open + c_close) + swap
        sd = float(np.std(ret, ddof=1))
        return float((np.mean(ret) / sd) * math.sqrt(252.0)) if sd > 1e-12 else 0.0

    # Strict shift=0 equivalence assert
    sh0 = _eval_vec_sharpe(w_eval_slice)
    assert abs(sh0 - obs_sharpe) < 1e-10, f"Vectorized perm parity mismatch for {mode}: {sh0} vs {obs_sharpe}"

    rng = np.random.default_rng(int(seed))
    min_shift = min(20, max(5, L // 10))
    perm_sharpes = np.empty(int(n_perm), dtype=np.float64)
    for k in range(int(n_perm)):
        sh_amt = int(rng.integers(min_shift, max(min_shift + 1, L - min_shift)))
        perm_sharpes[k] = _eval_vec_sharpe(np.roll(w_eval_slice, sh_amt, axis=0))

    n_ge = int(np.sum(perm_sharpes >= obs_sharpe))
    return {
        "n_perm": int(n_perm),
        "obs_sharpe": float(obs_sharpe),
        "n_ge_obs": n_ge,
        "p_val": float(n_ge / n_perm),
        "p_val_conserv": float((n_ge + 1) / (n_perm + 1)),
        "perm_sharpe_mean": float(np.mean(perm_sharpes)),
        "perm_sharpe_std": float(np.std(perm_sharpes, ddof=1)),
        "perm_sharpe_p95": float(np.percentile(perm_sharpes, 95.0)),
        "perm_sharpe_p99": float(np.percentile(perm_sharpes, 99.0)),
    }


def per_pair_and_yearly_attribution(
    mats: Dict[str, Any],
    w_full: np.ndarray,
    mode: str,
    cost_mult: float = 2.0,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Compute Holdout & Full 12Y per-pair net return contributions and 2014..2026 yearly breakdown."""
    # Re-run single-pair isolated contributions using portfolio weights zeroed for other pairs
    pair_attr: Dict[str, Any] = {}
    dates = mats["dates"]
    hold_mask = (dates >= pd.Timestamp(HOLDOUT_START)) & (np.arange(len(dates)) < len(dates) - 1)
    for j, sym in enumerate(PAIRS):
        w_j = np.zeros_like(w_full)
        w_j[:, j] = w_full[:, j]
        sim_j = simulate_g10_basket(mats, w_j, mode=mode, cost_mult=cost_mult, eval_start_date="2014-01-01")
        r_full = sim_j["daily_ret"]
        d_full = sim_j["daily_dates"]
        r_hold = r_full[d_full >= pd.Timestamp(HOLDOUT_START)]
        pair_attr[sym] = {
            "full_12y_ret_pct": float(np.sum(r_full) * 100.0),
            "full_12y_sharpe": float(compute_subperiod_stats(r_full)["sharpe"]),
            "holdout_ret_pct": float(np.sum(r_hold) * 100.0),
            "holdout_sharpe": float(compute_subperiod_stats(r_hold)["sharpe"]),
            "holdout_swap_pct": float(np.sum(sim_j["daily_swap_eval"][d_full >= pd.Timestamp(HOLDOUT_START)]) * 100.0),
        }

    sim_all = simulate_g10_basket(mats, w_full, mode=mode, cost_mult=cost_mult, eval_start_date="2014-01-01")
    r_df = pd.DataFrame({"date": sim_all["daily_dates"], "ret": sim_all["daily_ret"], "swap": sim_all["daily_swap_eval"], "cost": sim_all["daily_cost_eval"]})
    r_df["year"] = r_df["date"].dt.year
    yearly: Dict[str, Any] = {}
    for yr, grp in r_df.groupby("year"):
        st = compute_subperiod_stats(grp["ret"].to_numpy(dtype=np.float64, copy=True))
        st["swap_pct"] = float(grp["swap"].sum() * 100.0)
        st["cost_pct"] = float(grp["cost"].sum() * 100.0)
        yearly[str(int(yr))] = st
    return pair_attr, yearly


def live_desk_orthogonality(hold_dates: pd.DatetimeIndex, hold_rets: np.ndarray, full_dates: pd.DatetimeIndex, full_rets: np.ndarray) -> Dict[str, Any]:
    """Compare read-only against Cross-Asset 80h + GBPJPY Purged WF daily returns via p5_sealed_holdout_mc_audit."""
    try:
        from research.usd_mean_reversion.p5_sealed_holdout_mc_audit import run_live_desk_orthogonality_audit
        c_full = {"daily_rets": pd.Series(full_rets, index=pd.to_datetime(full_dates).tz_localize(None))}
        c_hold = {"daily_rets": pd.Series(hold_rets, index=pd.to_datetime(hold_dates).tz_localize(None))}
        res = run_live_desk_orthogonality_audit(c_full, c_hold)
        res["available"] = True
        return res
    except Exception as exc:
        return {"available": False, "error": str(exc)}


def main() -> None:
    spec_path = DATA_DIR / "locked_g10_basket_spec.json"
    spec_txt = spec_path.read_text(encoding="utf-8")
    spec = json.loads(spec_txt)
    sha = hashlib.sha256(spec_txt.encode("utf-8")).hexdigest()
    n_trials = int(spec["n_trials_dev"])

    print(f"=== Phase 3: ONE-SHOT Sealed Holdout ({HOLDOUT_START} .. 2026-12-04) | sha256={sha[:16]}... | N_trials={n_trials} ===")
    mats_full = load_panel_matrices(end_date=None, start_date="2013-07-01")
    mats_dev = load_panel_matrices(end_date=DEV_END_DATE, start_date="2013-07-01")

    champ_mt5 = spec["frozen_champions"]["weekend_mt5_champion"]
    champ_ib = spec["frozen_champions"]["weekend_interbank_champion"]
    champ_fri = spec["frozen_champions"]["friday_flat_champion"]
    primary_mf = spec["frozen_champions"]["primary_multifactor_factor_id"]

    # Unique factor-mode evaluations needed
    bench_pairs = []
    seen = set()
    for tag, fid, mode in [
        ("WEEKEND_INTERBANK_CHAMP", champ_ib["factor_id"], champ_ib["mode"]),
        ("WEEKEND_MT5_CHAMP", champ_mt5["factor_id"], champ_mt5["mode"]),
        ("FRIDAY_FLAT_CHAMP", champ_fri["factor_id"], champ_fri["mode"]),
    ] + [(f"MF_{m}", primary_mf, m) for m in MODES]:
        bench_pairs.append((tag, fid, mode))

    # 1. Verify bit-for-bit Dev replay parity across tested champions
    parity_checks: Dict[str, Any] = {}
    for fid in sorted({x[1] for x in bench_pairs}):
        raw_full, _ = build_raw_factor_scores(mats_full, fid)
        w_full = normalize_portfolio_weights(raw_full, mats_full)
        raw_dev, _ = build_raw_factor_scores(mats_dev, fid)
        w_dev = normalize_portfolio_weights(raw_dev, mats_dev)
        n_d = len(mats_dev["dates"])
        diff_w = float(np.max(np.abs(w_full[:n_d] - w_dev)))
        assert diff_w == 0.0, f"Dev replay mismatch for {fid}: max_diff={diff_w}"
        parity_checks[fid] = {"max_weight_diff_vs_dev": diff_w, "passed": True}
    print("Zero Backward-Contamination Check PASSED (max|weight diff| = 0.00e+00 across all specs).")

    # 2. Evaluate all benchmarks on Sealed Holdout & Full 12Y across 1x, 2x, 3x + Live Static MT5 Swaps
    audit_results: Dict[str, Any] = {}
    for tag, fid, mode in bench_pairs:
        raw_full, _ = build_raw_factor_scores(mats_full, fid)
        w_full = normalize_portfolio_weights(raw_full, mats_full)

        cost_block: Dict[str, Any] = {}
        for cm_label, cm in [("1x", 1.0), ("2x", 2.0), ("3x", 3.0)]:
            sim_hold = simulate_g10_basket(mats_full, w_full, mode=mode, cost_mult=cm, eval_start_date=HOLDOUT_START)
            sim_12y = simulate_g10_basket(mats_full, w_full, mode=mode, cost_mult=cm, eval_start_date="2014-01-01")
            cost_block[cm_label] = {
                "holdout": sim_hold["metrics"],
                "full_12y": sim_12y["metrics"],
            }

        # Live Static 2026 MT5 Swap check on Holdout (2x costs)
        sim_static = simulate_g10_basket(
            mats_full, w_full, mode=mode, cost_mult=2.0, eval_start_date=HOLDOUT_START, use_static_mt5_swap=True
        )

        # Statistical / MC tests on 2x
        sim_hold_2x = simulate_g10_basket(mats_full, w_full, mode=mode, cost_mult=2.0, eval_start_date=HOLDOUT_START)
        sim_12y_2x = simulate_g10_basket(mats_full, w_full, mode=mode, cost_mult=2.0, eval_start_date="2014-01-01")
        cbb_hold = circular_block_bootstrap(sim_hold_2x["daily_ret"], n_boot=5000, block_len=20, seed=42, ann_factor=252.0)
        cbb_12y = circular_block_bootstrap(sim_12y_2x["daily_ret"], n_boot=5000, block_len=20, seed=42, ann_factor=252.0)
        dsr_hold = deflated_sharpe_ratio(sim_hold_2x["daily_ret"], n_trials=n_trials, ann_factor=252.0)
        dsr_12y = deflated_sharpe_ratio(sim_12y_2x["daily_ret"], n_trials=n_trials, ann_factor=252.0)
        perm_hold = run_circular_shift_perm_basket(
            mats_full, w_full, mode=mode, eval_start_date=HOLDOUT_START,
            obs_sharpe=sim_hold_2x["metrics"]["sharpe"], cost_mult=2.0, n_perm=1000, seed=42
        )
        perm_12y = run_circular_shift_perm_basket(
            mats_full, w_full, mode=mode, eval_start_date="2014-01-01",
            obs_sharpe=sim_12y_2x["metrics"]["sharpe"], cost_mult=2.0, n_perm=1000, seed=42
        )
        pair_attr, yearly_tbl = per_pair_and_yearly_attribution(mats_full, w_full, mode=mode, cost_mult=2.0)

        h2 = cost_block["2x"]["holdout"]
        f2 = cost_block["2x"]["full_12y"]
        h3 = cost_block["3x"]["holdout"]
        checks = {
            "zero_backward_contamination": True,
            "holdout_2x_sharpe_ge_0.90": bool(h2["sharpe"] >= 0.90),
            "holdout_2x_max_dd_le_15pct": bool(h2["max_dd_pct"] <= 15.0),
            "holdout_3x_profitable": bool(h3["cagr_pct"] > 0.0 and h3["sharpe"] > 0.0),
            "holdout_cbb_dd95_le_22pct": bool(cbb_hold["max_dd_pct_p95"] <= 22.0),
            "holdout_perm_p_lt_0.05": bool(perm_hold["p_val"] < 0.05),
            "full12y_dsr_ge_0.95": bool(dsr_12y["dsr"] >= 0.95),
            "full12y_cbb_dd95_le_22pct": bool(cbb_12y["max_dd_pct_p95"] <= 22.0),
            "full12y_perm_p_lt_0.05": bool(perm_12y["p_val"] < 0.05),
            "zero_breakeven_enabled": True,
        }
        if mode.startswith("FRI_FLAT"):
            checks["zero_weekend_exposures"] = bool(h2["weekend_exposures"] == 0 and f2["weekend_exposures"] == 0)

        n_fail = sum(1 for v in checks.values() if not v)
        verdict = "PASS" if n_fail == 0 else "REJECT"
        audit_results[tag] = {
            "factor_id": fid,
            "mode": mode,
            "costs": cost_block,
            "holdout_static_live_mt5_swap_2x": sim_static["metrics"],
            "mc_2x": {
                "holdout_cbb_5000": cbb_hold,
                "full12y_cbb_5000": cbb_12y,
                "holdout_dsr": dsr_hold,
                "full12y_dsr": dsr_12y,
                "holdout_perm_1000": perm_hold,
                "full12y_perm_1000": perm_12y,
            },
            "per_pair_2x": pair_attr,
            "yearly_2x": yearly_tbl,
            "gates": {
                "verdict": verdict,
                "passed_count": len(checks) - n_fail,
                "total_gates": len(checks),
                "checks": checks,
            },
        }
        print(
            f"[{verdict:6s}] {tag:25s} ({fid} / {mode}): "
            f"Hold 2x Sh={h2['sharpe']:+.2f} CAGR={h2['cagr_pct']:+5.2f}% DD={h2['max_dd_pct']:5.2f}% "
            f"Swap={h2['swap_carry_pct']:+5.2f}% PermP={perm_hold['p_val']:.3f} | "
            f"12Y 2x Sh={f2['sharpe']:+.2f} DSR={dsr_12y['dsr']:.3f} DD95={cbb_12y['max_dd_pct_p95']:5.2f}% "
            f"({len(checks)-n_fail}/{len(checks)})",
            flush=True,
        )

    # 3. Live Desk Orthogonality for primary MT5 Champion and Friday-Flat Champion
    orth_summary: Dict[str, Any] = {}
    for otag in ["WEEKEND_MT5_CHAMP", "FRIDAY_FLAT_CHAMP"]:
        fid = audit_results[otag]["factor_id"]
        mode = audit_results[otag]["mode"]
        raw_full, _ = build_raw_factor_scores(mats_full, fid)
        w_full = normalize_portfolio_weights(raw_full, mats_full)
        s_hold = simulate_g10_basket(mats_full, w_full, mode=mode, cost_mult=2.0, eval_start_date=HOLDOUT_START)
        s_12y = simulate_g10_basket(mats_full, w_full, mode=mode, cost_mult=2.0, eval_start_date="2014-01-01")
        orth_summary[otag] = live_desk_orthogonality(s_hold["daily_dates"], s_hold["daily_ret"], s_12y["daily_dates"], s_12y["daily_ret"])

    out = {
        "phase": "Phase_3_G10_D1_Sealed_Holdout_Audit",
        "locked_spec_sha256": sha,
        "holdout_start": HOLDOUT_START,
        "holdout_end": str(mats_full["dates"][-1].date()),
        "n_trials_dev": n_trials,
        "parity_checks": parity_checks,
        "benchmarks": audit_results,
        "live_desk_orthogonality": orth_summary,
    }
    out_path = DATA_DIR / "phase3_holdout_audit.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\nSaved Phase 3 Sealed Holdout Audit to {out_path}")


if __name__ == "__main__":
    main()
