r"""
Phase 6b Sealed Out-of-Sample Holdout Verification (2024-07-01 .. 2026-11)
=========================================================================
One-shot sealed Holdout evaluation testing ONLY the two frozen Dev winners from `p6`:
  - `00_BASE`: Exact `Cross-Asset 80h` baseline (`24h/14ATR` ETFs, `80h/20ATR` CFDs, Zero BE, Fri 15:45 NY flat)
  - `01_DVWAP_ALIGN`: Signal kept iff `isfinite(d_vwap_dist_atr) and dir * d_vwap_dist_atr >= 0.0`
  - `10_DELTA_BAR_POS`: Signal kept iff `isfinite(delta_ratio_h1) and dir * delta_ratio_h1 >= 0.15`
  - `H1_DVWAP_PLUS_DELTA`: Signal kept iff BOTH `01_DVWAP_ALIGN` AND `10_DELTA_BAR_POS` pass

Hard Governance & Protocol Invariants:
  - ZERO parameter tuning or new variants (4 frozen specs only).
  - ZERO edits to live `trading/` or `scripts/`.
  - Causal pre-Holdout parity check: full-history causal build over `< 2024-07-01 UTC` must match
    `p6` Dev (`max|diff| < 1e-12`) and `dev_h1_sleeve_signals.parquet["sig_uso_80h"]` (`0` mismatches).
  - Permanent GEMINI.md rules: Zero breakeven, Sunday blackout (< Mon 00:00 UTC), Fri 15:45 NY auto-liq.

Run:
  python research/uso_dual_regime/p6b_cross_asset_vwap_delta_holdout.py
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.uso_dual_regime.p6_trend_vwap_tpo_delta_ablation_dev import (  # noqa: E402
    ASSET_SPECS,
    DEV_END_UTC,
    NY_TZ,
    _build_fri_1545_ref_from_m15,
    _compute_portfolio_daily_metrics,
    _load_m15_dev,
    apply_filter,
    build_asset_h1_with_auction,
)
from research.uso_dual_regime.uso_features import build_uso_h1_features  # noqa: E402
from research.uso_dual_regime.uso_sim_core import prepare_uso_market_data, simulate_uso  # noqa: E402
from research.uso_dual_regime.uso_sleeve_signals import deterministic_mon_thu_next_bar_mask  # noqa: E402

HOLDOUT_START_UTC = DEV_END_UTC
FULL_END_UTC = pd.Timestamp("2026-12-01 00:00:00+00:00")
OUT_JSON = PROJECT_ROOT / "data" / "uso_dual_regime" / "p6b_cross_asset_vwap_delta_holdout.json"

ALL_7_ASSETS: List[str] = ["XAUUSD", "USDJPY", "EURJPY", "VOO", "XLK", "TLT", "USO"]
ETF_4_ASSETS: List[str] = ["VOO", "XLK", "TLT", "USO"]
FX_EQ_4_ASSETS: List[str] = ["USDJPY", "EURJPY", "VOO", "XLK"]

FROZEN_VARIANTS: List[str] = [
    "00_BASE",
    "01_DVWAP_ALIGN",
    "10_DELTA_BAR_POS",
    "H1_DVWAP_PLUS_DELTA",
]


def _apply_holdout_variant(df: pd.DataFrame, base_sig: np.ndarray, vname: str) -> np.ndarray:
    """Applies one of the 4 frozen Dev variants strictly using frozen `p6` thresholds."""
    if vname == "00_BASE":
        return base_sig.copy()

    d = base_sig.astype(np.float64)
    dvwap = df["d_vwap_dist_atr"].to_numpy(dtype=np.float64)
    drat = df["delta_ratio_h1"].to_numpy(dtype=np.float64)

    m_dvwap = np.isfinite(dvwap) & ((d * dvwap) >= 0.0)
    m_delta = np.isfinite(drat) & ((d * drat) >= 0.15)

    if vname == "01_DVWAP_ALIGN":
        keep = m_dvwap
    elif vname == "10_DELTA_BAR_POS":
        keep = m_delta
    elif vname == "H1_DVWAP_PLUS_DELTA":
        keep = m_dvwap & m_delta
    else:
        raise ValueError(f"Unsupported Holdout variant: {vname}")

    return np.where((base_sig != 0) & keep, base_sig, 0).astype(np.int8)


def build_uso_full_h1_with_auction(end_utc: pd.Timestamp = FULL_END_UTC) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Rebuilds USO full-history causal H1 features via `build_uso_h1_features` (no ML),
    computes exact `sig_80h` matching `uso_sleeve_signals.py`, and attaches causal
    M15 Daily VWAP & Delta Flow identical to `p6_trend_vwap_tpo_delta_ablation_dev.py`.
    """
    m15 = _load_m15_dev("USO", end_utc=end_utc)
    fri_m15 = _build_fri_1545_ref_from_m15(m15)

    # Preserve exact frozen Dev Friday references where available, extend seamlessly post-Dev
    f_ref_df = pd.read_parquet(PROJECT_ROOT / "data" / "uso_dual_regime" / "uso_fri_1545_ref.parquet")
    fri_ref: Dict[str, float] = dict(fri_m15)
    for _, row in f_ref_df.iterrows():
        fri_ref[str(row["ny_date"])] = float(row["fri_1545_open"])

    # Aggregate M15 -> H1 Daily VWAP and Bar Delta identically to `p6` lines 183-305
    h_m = m15["high"].to_numpy(dtype=np.float64)
    l_m = m15["low"].to_numpy(dtype=np.float64)
    c_m = m15["close"].to_numpy(dtype=np.float64)
    v_m = m15["vol"].to_numpy(dtype=np.float64)
    tp_m = (h_m + l_m + c_m) / 3.0
    rng_m = h_m - l_m
    clv_m = np.where(rng_m > 1e-12, (2.0 * c_m - h_m - l_m) / np.maximum(rng_m, 1e-12), 0.0)
    m15["tpv"] = tp_m * v_m
    m15["bar_delta"] = clv_m * v_m

    h1_auc = (
        m15.groupby("h1_bucket", sort=False)
        .agg(
            time=("time", "first"),
            ny_date=("ny_date", "first"),
            ny_hr=("ny_hr", "first"),
            sess_date=("sess_date", "first"),
            iso_week_key=("iso_week_key", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            vol=("vol", "sum"),
            tpv=("tpv", "sum"),
            h1_delta=("bar_delta", "sum"),
        )
        .reset_index(drop=True)
        .sort_values("time")
        .reset_index(drop=True)
    )

    cum_tpv_d = h1_auc.groupby("sess_date", sort=False)["tpv"].cumsum()
    cum_v_d = h1_auc.groupby("sess_date", sort=False)["vol"].cumsum()
    h1_auc["d_vwap"] = cum_tpv_d / np.maximum(cum_v_d, 1e-9)

    c_auc = h1_auc["close"].astype(np.float64)
    h_auc = h1_auc["high"].astype(np.float64)
    l_auc = h1_auc["low"].astype(np.float64)
    prev_c_auc = c_auc.shift(1)
    tr_auc = pd.concat([h_auc - l_auc, (h_auc - prev_c_auc).abs(), (l_auc - prev_c_auc).abs()], axis=1).max(axis=1)
    atr_auc = tr_auc.rolling(14, min_periods=14).mean()
    h1_auc["d_vwap_dist_atr"] = (c_auc - h1_auc["d_vwap"]) / (atr_auc + 1e-9)
    h1_auc["delta_ratio_h1"] = h1_auc["h1_delta"].astype(np.float64) / np.maximum(h1_auc["vol"].astype(np.float64), 1e-9)
    h1_auc["ny_key"] = h1_auc["ny_date"].astype(str) + "_" + h1_auc["ny_hr"].astype(int).astype(str).str.zfill(2)

    # Full-history causal USO H1 features matching `uso_sleeve_signals.py`
    end_incl = end_utc - pd.Timedelta(microseconds=1)
    uso_h1 = build_uso_h1_features(data_dir=PROJECT_ROOT / "data" / "uso_dual_regime", end_utc=end_incl)
    uso_h1["time"] = pd.to_datetime(uso_h1["time"], utc=True)
    uso_h1 = uso_h1[(uso_h1["time"] < end_utc) & (uso_h1["ny_date"] >= "2014-01-01")].sort_values("time").reset_index(drop=True)

    # Exact `sig_uso_80h` formula from `uso_sleeve_signals.py` L984-990
    c_u = uso_h1["close"].to_numpy(dtype=np.float64)
    d24_hi = uso_h1["donch_24_hi"].to_numpy(dtype=np.float64)
    d24_lo = uso_h1["donch_24_lo"].to_numpy(dtype=np.float64)
    tz_u = uso_h1["uso_80h_trend_z"].to_numpy(dtype=np.float64)
    mon_thu = deterministic_mon_thu_next_bar_mask(uso_h1)
    sig_80h = np.zeros(len(uso_h1), dtype=np.int8)
    sig_80h[np.isfinite(d24_hi) & np.isfinite(tz_u) & (c_u > d24_hi) & (tz_u > 0.30) & mon_thu] = 1
    sig_80h[np.isfinite(d24_lo) & np.isfinite(tz_u) & (c_u < d24_lo) & (tz_u < -0.30) & mon_thu] = -1
    uso_h1["sig_80h"] = sig_80h
    uso_h1["atr_sim"] = uso_h1["atr14"].astype(np.float64)

    ny_u = uso_h1["time"].dt.tz_convert(NY_TZ)
    uso_h1["ny_key"] = ny_u.dt.strftime("%Y-%m-%d") + "_" + ny_u.dt.hour.astype(str).str.zfill(2)
    merged = uso_h1.merge(h1_auc[["ny_key", "d_vwap", "d_vwap_dist_atr", "delta_ratio_h1"]], on="ny_key", how="left")
    assert len(merged) == len(uso_h1), "USO auction merge row count mismatch!"
    assert int(merged["d_vwap"].isna().sum()) == 0, "USO H1 Daily VWAP merge produced NaNs!"
    return merged.reset_index(drop=True), fri_ref


def _assert_zero_dev_contamination(full_dfs: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """Asserts `< 2024-07-01 UTC` in full causal build matches Dev (`p6`) within `< 1e-12`."""
    dev_ref = pd.read_parquet(PROJECT_ROOT / "data" / "uso_dual_regime" / "dev_h1_sleeve_signals.parquet")
    dev_ref["time"] = pd.to_datetime(dev_ref["time"], utc=True)
    dev_ref = dev_ref[dev_ref["time"] < DEV_END_UTC].sort_values("time").reset_index(drop=True)

    max_abs_diff = 0.0
    per_sym_report: Dict[str, Dict[str, Any]] = {}

    for sym in ALL_7_ASSETS:
        df_dev, _ = build_asset_h1_with_auction(sym, end_utc=DEV_END_UTC)
        df_ov = full_dfs[sym][full_dfs[sym]["time"] < DEV_END_UTC].sort_values("time").reset_index(drop=True)

        assert len(df_ov) == len(df_dev), f"Dev overlap row mismatch on {sym}: {len(df_ov)} vs {len(df_dev)}"
        assert bool((df_ov["time"] == df_dev["time"]).all()), f"Dev timestamp mismatch on {sym}"

        sig_mis = int((df_ov["sig_80h"].to_numpy(dtype=np.int8) != df_dev["sig_80h"].to_numpy(dtype=np.int8)).sum())
        assert sig_mis == 0, f"Signal mismatch vs Dev on {sym}: {sig_mis}"

        sym_max = 0.0
        for col in ["close", "atr_sim", "d_vwap_dist_atr", "delta_ratio_h1"]:
            a = df_ov[col].to_numpy(dtype=np.float64)
            b = df_dev[col].to_numpy(dtype=np.float64)
            assert bool((np.isnan(a) == np.isnan(b)).all()), f"NaN mask mismatch on {sym}.{col}"
            fin = ~np.isnan(a)
            d = float(np.max(np.abs(a[fin] - b[fin]))) if fin.any() else 0.0
            sym_max = max(sym_max, d)
            assert d < 1e-12, f"Backward contamination on {sym}.{col}: max|diff|={d}"

        if sym == "USO":
            assert len(df_ov) == len(dev_ref) and bool((df_ov["time"] == dev_ref["time"]).all()), "USO Dev ref alignment error!"
            uso_sig_mis = int((df_ov["sig_80h"].to_numpy(dtype=np.int8) != dev_ref["sig_uso_80h"].to_numpy(dtype=np.int8)).sum())
            assert uso_sig_mis == 0, f"USO sig_80h vs dev_h1_sleeve_signals mismatch: {uso_sig_mis}"
        else:
            b_sig = df_dev["sig_80h"].to_numpy(dtype=np.int8)
            for fn in ("01_DVWAP_ALIGN", "10_DELTA_BAR_POS"):
                assert bool((_apply_holdout_variant(df_dev, b_sig, fn) == apply_filter(df_dev, b_sig, fn)).all()), f"Filter mismatch vs p6 on {sym} {fn}"

        max_abs_diff = max(max_abs_diff, sym_max)
        per_sym_report[sym] = {"dev_bars": int(len(df_ov)), "sig_mismatches": 0, "max_abs_diff": float(sym_max)}

    return {"max_abs_diff": float(max_abs_diff), "per_asset": per_sym_report}


def _assert_trade_governance(res: Dict[str, Any], sym: str, vname: str) -> int:
    """Verifies reconciliation, zero breakeven, zero Sunday open entries, and zero weekend crossings."""
    assert float(res["reconcile_diff"]) < 1e-5, f"Reconcile diff too large on {sym} {vname}: {res['reconcile_diff']}"
    tdf = res["trades_df"]
    if tdf.empty:
        return 0

    entry_t = pd.to_datetime(tdf["entry_time"], utc=True)
    exit_t = pd.to_datetime(tdf["exit_time"], utc=True)
    assert bool((entry_t >= HOLDOUT_START_UTC).all()), f"Holdout entry leak on {sym} {vname}"
    assert bool((entry_t.dt.weekday < 5).all()), f"Weekend entry on {sym} {vname}"

    ny_e = entry_t.dt.tz_convert(NY_TZ)
    ny_x = exit_t.dt.tz_convert(NY_TZ)
    iso_e = ny_e.dt.isocalendar()
    iso_x = ny_x.dt.isocalendar()
    wk_e = iso_e.year.astype(np.int64) * 100 + iso_e.week.astype(np.int64)
    wk_x = iso_x.year.astype(np.int64) * 100 + iso_x.week.astype(np.int64)
    weekend_crossings = int((wk_e != wk_x).sum())
    assert weekend_crossings == 0, f"Weekend crossings ({weekend_crossings}) on {sym} {vname}"

    has_be = bool(tdf["exit_reason"].astype(str).str.contains("BE").any())
    assert not has_be, f"Breakeven exit detected on {sym} {vname}"
    return weekend_crossings


def _run_window_sims(
    full_dfs: Dict[str, pd.DataFrame],
    fri_refs: Dict[str, Dict[str, float]],
    syms: List[str],
    start_utc: pd.Timestamp,
    end_incl_utc: pd.Timestamp,
) -> Dict[str, Dict[str, Dict[float, Dict[str, Any]]]]:
    """Simulates all 4 frozen variants at 1x and 2x costs over `[start_utc, end_incl_utc]`."""
    out: Dict[str, Dict[str, Dict[float, Dict[str, Any]]]] = {v: {} for v in FROZEN_VARIANTS}
    for sym in syms:
        sp = ASSET_SPECS[sym]
        m_not = 0.18 if sp["kind"] == "ETF" else float(sp["max_not"])
        df_w = full_dfs[sym]
        df_ho = df_w[(df_w["time"] >= start_utc) & (df_w["time"] <= end_incl_utc)].copy().reset_index(drop=True)
        md = prepare_uso_market_data(df_ho, timeframe="H1", atr_col="atr_sim", fri_1545_ref=fri_refs[sym])
        base_sig = df_ho["sig_80h"].to_numpy(dtype=np.int8)

        # Build fast timestamp -> index lookup for blocked-trade forensics
        df_ho_ref = df_ho

        for vname in FROZEN_VARIANTS:
            sig_v = _apply_holdout_variant(df_ho_ref, base_sig, vname)
            out[vname][sym] = {"_df": df_ho_ref, "_sig": sig_v}  # type: ignore[assignment]
            for mult, cbps in [(1.0, float(sp["cost_1x"])), (2.0, float(sp["cost_2x"]))]:
                res = simulate_uso(
                    md,
                    sig_v,
                    sl_atr_mult=2.5,
                    tp_tiers=None,
                    trail_mult=4.0,
                    risk_pct=0.01,
                    max_notional_frac=m_not,
                    init_equity=100000.0,
                    cost_bps_rt=cbps,
                    atr_col="atr_sim",
                )
                _assert_trade_governance(res, sym, vname)
                out[vname][sym][mult] = res
    return out


def _summarize_portfolio_slice(
    sims: Dict[str, Dict[str, Dict[float, Dict[str, Any]]]],
    syms: List[str],
    vname: str,
    cost_mult: float,
) -> Dict[str, Any]:
    """Aggregates daily returns & trade stats cleanly across a basket of symbols."""
    eqs = [sims[vname][s][cost_mult]["eq_series"] for s in syms]
    ress = [sims[vname][s][cost_mult] for s in syms]
    pm = _compute_portfolio_daily_metrics(eqs, ress)

    tdfs = [r["trades_df"] for r in ress if not r["trades_df"].empty]
    if tdfs:
        all_t = pd.concat(tdfs, ignore_index=True)
        wr = float((all_t["r_mult"] > 0).mean() * 100.0)
        avg_r = float(all_t["r_mult"].mean())
    else:
        wr = 0.0
        avg_r = 0.0

    return {
        "trades": int(pm["tr"]),
        "wr_pct": round(wr, 2),
        "pf": float(pm["pf_sum"]),
        "net_r": float(pm["net_r"]),
        "avg_r": round(avg_r, 4),
        "cagr_pct": float(pm["cagr"]),
        "sharpe": float(pm["sh"]),
        "calmar": float(pm["cal"]),
        "max_dd_pct": float(pm["dd"]),
        "wk_pct": float(pm["wk"]),
    }


def _extract_asset_summary(res: Dict[str, Any]) -> Dict[str, Any]:
    m = res["metrics"]
    tdf = res["trades_df"]
    avg_r = float(tdf["r_mult"].mean()) if len(tdf) > 0 else 0.0
    return {
        "trades": int(m["trades"]),
        "wr_pct": round(float(m["win_rate_pct"]), 2),
        "pf": round(float(m["pf"]), 2),
        "net_r": round(float(m["net_r"]), 2),
        "avg_r": round(avg_r, 4),
        "sharpe": round(float(m["sharpe"]), 2),
        "cagr_pct": round(float(m["cagr_pct"]), 2),
        "max_dd_pct": round(float(m["max_dd_pct"]), 2),
        "wk_pct": round(float(m["mean_wk_pct"]), 3),
    }


def _compute_blocked_trade_forensics(
    sims: Dict[str, Dict[str, Dict[float, Dict[str, Any]]]],
    syms: List[str],
    vname: str,
) -> Dict[str, Any]:
    """
    Audits every `00_BASE` 2x executed trade at bar `t`: matches its decision bar `t-1`
    against the filtered signal `sig_v[t-1]` and compares realized 2x P&L of blocked vs kept.
    """
    blocked_rows: List[pd.DataFrame] = []
    kept_rows: List[pd.DataFrame] = []
    per_sym: Dict[str, Dict[str, Any]] = {}

    for sym in syms:
        df_ho: pd.DataFrame = sims["00_BASE"][sym]["_df"]  # type: ignore[assignment]
        sig_v: np.ndarray = sims[vname][sym]["_sig"]  # type: ignore[assignment]
        tdf_base = sims["00_BASE"][sym][2.0]["trades_df"].copy()

        if tdf_base.empty:
            per_sym[sym] = {"base_trades": 0, "n_blocked": 0, "wr_blocked": 0.0, "avg_r_blocked": 0.0, "sum_r_blocked": 0.0}
            continue

        ts_to_idx = {pd.Timestamp(ts): i for i, ts in enumerate(pd.to_datetime(df_ho["time"], utc=True))}
        entry_ts_list = pd.to_datetime(tdf_base["entry_time"], utc=True)
        is_blocked = np.zeros(len(tdf_base), dtype=bool)
        for k, ets in enumerate(entry_ts_list):
            idx = ts_to_idx[ets]
            assert idx >= 1, f"Unexpected entry at index 0 for {sym}"
            if int(sig_v[idx - 1]) == 0:
                is_blocked[k] = True

        tdf_base["symbol"] = sym
        blk = tdf_base[is_blocked]
        kpt = tdf_base[~is_blocked]
        if not blk.empty:
            blocked_rows.append(blk)
        if not kpt.empty:
            kept_rows.append(kpt)

        per_sym[sym] = {
            "base_trades": int(len(tdf_base)),
            "n_blocked": int(len(blk)),
            "wr_blocked": round(float((blk["r_mult"] > 0).mean() * 100.0), 2) if not blk.empty else 0.0,
            "avg_r_blocked": round(float(blk["r_mult"].mean()), 4) if not blk.empty else 0.0,
            "sum_r_blocked": round(float(blk["r_mult"].sum()), 2) if not blk.empty else 0.0,
        }

    blk_all = pd.concat(blocked_rows, ignore_index=True) if blocked_rows else pd.DataFrame(columns=["r_mult", "direction"])
    kpt_all = pd.concat(kept_rows, ignore_index=True) if kept_rows else pd.DataFrame(columns=["r_mult", "direction"])

    def _blk_stats(sub: pd.DataFrame) -> Dict[str, Any]:
        if sub.empty:
            return {"n_trades": 0, "wr_pct": 0.0, "avg_r_2x": 0.0, "sum_r_2x": 0.0}
        return {
            "n_trades": int(len(sub)),
            "wr_pct": round(float((sub["r_mult"] > 0).mean() * 100.0), 2),
            "avg_r_2x": round(float(sub["r_mult"].mean()), 4),
            "sum_r_2x": round(float(sub["r_mult"].sum()), 2),
        }

    return {
        "blocked": _blk_stats(blk_all),
        "blocked_long": _blk_stats(blk_all[blk_all["direction"] == 1]) if not blk_all.empty else _blk_stats(blk_all),
        "blocked_short": _blk_stats(blk_all[blk_all["direction"] == -1]) if not blk_all.empty else _blk_stats(blk_all),
        "kept": _blk_stats(kpt_all),
        "per_asset": per_sym,
    }


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float encountered for JSON output: {val}")
        return val
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _print_portfolio_table(title: str, slice_dict: Dict[str, Dict[str, Any]]) -> None:
    print(f"\n--- {title} ---")
    hdr = (
        f"{'Variant':<21} | {'Tr':>4} | {'1xWR%':>5} | {'1xPF':>5} | {'1xNetR':>7} | {'1xSh':>5} | {'1xCAGR':>6} | "
        f"{'2xPF':>5} | {'2xNetR':>7} | {'2xAvgR':>7} | {'2xSh':>5} | {'2xDD%':>5} | {'2xWk%':>6}"
    )
    print(hdr)
    print("-" * len(hdr))
    for vname in FROZEN_VARIANTS:
        m1 = slice_dict[vname]["1x"]
        m2 = slice_dict[vname]["2x"]
        print(
            f"{vname:<21} | {m2['trades']:>4} | {m1['wr_pct']:>5.1f} | {m1['pf']:>5.2f} | {m1['net_r']:>+7.2f} | {m1['sharpe']:>+5.2f} | {m1['cagr_pct']:>+6.2f} | "
            f"{m2['pf']:>5.2f} | {m2['net_r']:>+7.2f} | {m2['avg_r']:>+7.4f} | {m2['sharpe']:>+5.2f} | {m2['max_dd_pct']:>5.2f} | {m2['wk_pct']:>+6.3f}"
        )


def main() -> None:
    t0 = time.time()
    print("=" * 124)
    print("PHASE 6b SEALED HOLDOUT VERIFICATION: CROSS-ASSET 80h — 01_DVWAP_ALIGN & 10_DELTA_BAR_POS (2024-07-01 .. 2026-11)")
    print("=" * 124)

    # 1. Build full-history causal datasets once
    full_dfs: Dict[str, pd.DataFrame] = {}
    fri_refs: Dict[str, Dict[str, float]] = {}
    full_dfs["USO"], fri_refs["USO"] = build_uso_full_h1_with_auction(end_utc=FULL_END_UTC)
    for sym in ["XAUUSD", "USDJPY", "EURJPY", "VOO", "XLK", "TLT"]:
        full_dfs[sym], fri_refs[sym] = build_asset_h1_with_auction(sym, end_utc=FULL_END_UTC)

    # 2. Assert zero backward contamination vs Dev
    contam = _assert_zero_dev_contamination(full_dfs)
    print(f"[PASS ZERO CONTAMINATION] Full vs Dev (< 2024-07-01 UTC) across all 7 assets: max|diff| = {contam['max_abs_diff']:.2e}, sig_mismatches = 0")

    # Determine exact common cutoff timestamps directly from cached parquet spans
    span_info: Dict[str, Dict[str, str]] = {}
    for sym in ALL_7_ASSETS:
        df_s = full_dfs[sym]
        df_ho_s = df_s[df_s["time"] >= HOLDOUT_START_UTC]
        span_info[sym] = {
            "full_min_utc": str(df_s["time"].min()),
            "full_max_utc": str(df_s["time"].max()),
            "holdout_min_utc": str(df_ho_s["time"].min()),
            "holdout_max_utc": str(df_ho_s["time"].max()),
            "holdout_bars": str(len(df_ho_s)),
        }

    common_7_end_utc = min(full_dfs[s]["time"].max() for s in ALL_7_ASSETS)
    etf_4_end_utc = min(full_dfs[s]["time"].max() for s in ETF_4_ASSETS)
    print(f"[WINDOWS] Common 7-Asset Cutoff: {HOLDOUT_START_UTC} .. {common_7_end_utc}")
    print(f"[WINDOWS] 4-ETF Full Cutoff   : {HOLDOUT_START_UTC} .. {etf_4_end_utc}")

    # 3. Simulate Common 7-Asset window (covers Portfolio 1, Portfolio 3, Per-Asset 7-Symbol Comparison & Forensics)
    sims_common7 = _run_window_sims(full_dfs, fri_refs, ALL_7_ASSETS, HOLDOUT_START_UTC, common_7_end_utc)

    # 4. Simulate 4-ETF full Holdout window (2024-07-01 .. 2026-11-19)
    sims_etf4 = _run_window_sims(full_dfs, fri_refs, ETF_4_ASSETS, HOLDOUT_START_UTC, etf_4_end_utc)

    # 5. Summarize all 3 requested portfolio aggregates
    portfolios: Dict[str, Dict[str, Dict[str, Any]]] = {
        "p1_all_7_common": {},
        "p2_4_etfs_full": {},
        "p3_fx_plus_equities_common": {},
    }
    for vname in FROZEN_VARIANTS:
        portfolios["p1_all_7_common"][vname] = {
            "1x": _summarize_portfolio_slice(sims_common7, ALL_7_ASSETS, vname, 1.0),
            "2x": _summarize_portfolio_slice(sims_common7, ALL_7_ASSETS, vname, 2.0),
        }
        portfolios["p2_4_etfs_full"][vname] = {
            "1x": _summarize_portfolio_slice(sims_etf4, ETF_4_ASSETS, vname, 1.0),
            "2x": _summarize_portfolio_slice(sims_etf4, ETF_4_ASSETS, vname, 2.0),
        }
        portfolios["p3_fx_plus_equities_common"][vname] = {
            "1x": _summarize_portfolio_slice(sims_common7, FX_EQ_4_ASSETS, vname, 1.0),
            "2x": _summarize_portfolio_slice(sims_common7, FX_EQ_4_ASSETS, vname, 2.0),
        }

    _print_portfolio_table(f"PORTFOLIO 1: ALL 7 ASSETS COMMON OVERLAP ({HOLDOUT_START_UTC.date()} .. {common_7_end_utc.date()})", portfolios["p1_all_7_common"])
    _print_portfolio_table(f"PORTFOLIO 2: 4 US ETFs ONLY VOO/XLK/TLT/USO ({HOLDOUT_START_UTC.date()} .. {etf_4_end_utc.date()})", portfolios["p2_4_etfs_full"])
    _print_portfolio_table(f"PORTFOLIO 3: FX + EQUITIES USDJPY/EURJPY/VOO/XLK ({HOLDOUT_START_UTC.date()} .. {common_7_end_utc.date()})", portfolios["p3_fx_plus_equities_common"])

    # 6. Per-Asset 2x Breakdown (Common Overlap + Full ETF appendix)
    per_asset_common: Dict[str, Dict[str, Any]] = {}
    improved_counts: Dict[str, Dict[str, int]] = {
        v: {"pf_improved": 0, "sharpe_improved": 0, "net_r_improved": 0, "changed_trades": 0}
        for v in FROZEN_VARIANTS if v != "00_BASE"
    }

    print(f"\n--- PER-ASSET 2x HOLDOUT BREAKDOWN (COMMON OVERLAP {HOLDOUT_START_UTC.date()} .. {common_7_end_utc.date()}) ---")
    print(f"{'Asset':<7} | {'00_BASE Tr/PF/NetR/Sh':<24} | {'01_DVWAP dPF/dNetR/dSh':<24} | {'10_DELTA dPF/dNetR/dSh':<24} | {'COMBO dPF/dNetR/dSh'}")
    print("-" * 116)
    for sym in ALL_7_ASSETS:
        per_asset_common[sym] = {}
        b = _extract_asset_summary(sims_common7["00_BASE"][sym][2.0])
        per_asset_common[sym]["00_BASE"] = b
        parts = [f"{b['trades']:>3}/{b['pf']:>4.2f}/{b['net_r']:>+6.2f}/{b['sharpe']:>+5.2f}"]
        for vname in ["01_DVWAP_ALIGN", "10_DELTA_BAR_POS", "H1_DVWAP_PLUS_DELTA"]:
            m = _extract_asset_summary(sims_common7[vname][sym][2.0])
            dpf = round(m["pf"] - b["pf"], 2)
            dnr = round(m["net_r"] - b["net_r"], 2)
            dsh = round(m["sharpe"] - b["sharpe"], 2)
            per_asset_common[sym][vname] = {**m, "d_pf": dpf, "d_net_r": dnr, "d_sharpe": dsh}
            if m["trades"] != b["trades"]:
                improved_counts[vname]["changed_trades"] += 1
            if m["pf"] > b["pf"]:
                improved_counts[vname]["pf_improved"] += 1
            if m["sharpe"] > b["sharpe"]:
                improved_counts[vname]["sharpe_improved"] += 1
            if m["net_r"] > b["net_r"]:
                improved_counts[vname]["net_r_improved"] += 1
            parts.append(f"{m['trades']:>3}:{dpf:>+5.2f}/{dnr:>+6.2f}/{dsh:>+5.2f}")
        print(f"{sym:<7} | {parts[0]:<24} | {parts[1]:<24} | {parts[2]:<24} | {parts[3]}")

    per_etf_full: Dict[str, Dict[str, Any]] = {}
    for sym in ETF_4_ASSETS:
        per_etf_full[sym] = {}
        b = _extract_asset_summary(sims_etf4["00_BASE"][sym][2.0])
        per_etf_full[sym]["00_BASE"] = b
        for vname in ["01_DVWAP_ALIGN", "10_DELTA_BAR_POS", "H1_DVWAP_PLUS_DELTA"]:
            m = _extract_asset_summary(sims_etf4[vname][sym][2.0])
            per_etf_full[sym][vname] = {
                **m,
                "d_pf": round(m["pf"] - b["pf"], 2),
                "d_net_r": round(m["net_r"] - b["net_r"], 2),
                "d_sharpe": round(m["sharpe"] - b["sharpe"], 2),
            }

    print("\n[PER-ASSET BREADTH (N/7 improved vs 00_BASE @ 2x)]")
    for vname, cnt in improved_counts.items():
        print(
            f"  {vname:<21}: PF={cnt['pf_improved']}/7 | Sharpe={cnt['sharpe_improved']}/7 | "
            f"NetR={cnt['net_r_improved']}/7 | ChangedTrades={cnt['changed_trades']}/7"
        )

    # 7. Blocked-Trade Forensics on Common 7-Asset and Full 4-ETF Holdouts
    forensics_common7 = {
        vname: _compute_blocked_trade_forensics(sims_common7, ALL_7_ASSETS, vname)
        for vname in ["01_DVWAP_ALIGN", "10_DELTA_BAR_POS", "H1_DVWAP_PLUS_DELTA"]
    }
    forensics_etf4 = {
        vname: _compute_blocked_trade_forensics(sims_etf4, ETF_4_ASSETS, vname)
        for vname in ["01_DVWAP_ALIGN", "10_DELTA_BAR_POS", "H1_DVWAP_PLUS_DELTA"]
    }

    print("\n--- BLOCKED-TRADE FORENSICS (00_BASE 2x VETOED TRADES, 7-ASSET COMMON HOLDOUT) ---")
    for vname in ["01_DVWAP_ALIGN", "10_DELTA_BAR_POS", "H1_DVWAP_PLUS_DELTA"]:
        f = forensics_common7[vname]
        b = f["blocked"]
        k = f["kept"]
        bl = f["blocked_long"]
        bs = f["blocked_short"]
        print(
            f"  {vname:<21} | Blocked={b['n_trades']:>3} (WR={b['wr_pct']:>5.1f}%, AvgR={b['avg_r_2x']:>+7.4f}, SumR={b['sum_r_2x']:>+7.2f}) "
            f"| L:{bl['n_trades']}/{bl['sum_r_2x']:>+.2f}R S:{bs['n_trades']}/{bs['sum_r_2x']:>+.2f}R "
            f"| Kept={k['n_trades']:>3} (WR={k['wr_pct']:>5.1f}%, AvgR={k['avg_r_2x']:>+7.4f}, SumR={k['sum_r_2x']:>+7.2f})"
        )

    payload = _sanitize_json(
        {
            "meta": {
                "holdout_start_utc": str(HOLDOUT_START_UTC),
                "common_7_end_utc": str(common_7_end_utc),
                "etf_4_end_utc": str(etf_4_end_utc),
                "asset_spans": span_info,
                "frozen_variants": FROZEN_VARIANTS,
                "runtime_sec": round(time.time() - t0, 2),
            },
            "causality_and_dev_parity": contam,
            "portfolios": portfolios,
            "per_asset_common_2x": per_asset_common,
            "per_etf_full_2x": per_etf_full,
            "per_asset_breadth_2x": improved_counts,
            "blocked_trade_forensics_common7": forensics_common7,
            "blocked_trade_forensics_etf4": forensics_etf4,
        }
    )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, allow_nan=False)
    print(f"\n[SAVED] {OUT_JSON} (zero NaN/Inf, elapsed {time.time() - t0:.2f}s)")


if __name__ == "__main__":
    main()
