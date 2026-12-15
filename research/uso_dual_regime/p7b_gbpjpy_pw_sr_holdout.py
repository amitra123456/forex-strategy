r"""
Phase 7b Sealed Holdout Verification: GBPJPY Purged WF + Prior-Week S/R Gate
============================================================================
One-shot sealed Holdout (`2024-07-01 .. 2026-11`) verification testing ONLY the
frozen Dev winner `02_PW_HEADROOM_15ATR` (and plateau neighbors `01_PW_HEADROOM_1ATR`,
`03_PW_PM_HEADROOM_15ATR`) vs `00_BASE` on `GBPJPY` Purged Walk-Forward (`Magic 777490`).

Hard Governance & Protocol Invariants:
  - ZERO parameter tuning or post-Holdout edits.
  - ZERO edits to live `trading/` or `scripts/`.
  - Causal pre-Holdout parity check (`< 2024-07-01 UTC`): `wf_preds` and Prior-Week/Month
    S/R distances must match Dev build within `< 1e-12`.
  - Holdout simulation starts completely flat at `$100,000` on `2024-07-01 00:00 UTC` with
    zero carryover positions, zero breakeven, Sunday blackout, and Friday 15:45 NY flat.

Run:
  python research/uso_dual_regime/p7b_gbpjpy_pw_sr_holdout.py
"""

from __future__ import annotations

import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

import lightgbm as lgb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.goal_p6a_walkforward_ml_ridge_and_regime_switch_2018_2026 import (  # noqa: E402
    ML_FEATURES_GJ,
    build_rich_h1_feature_frame,
)
from research.uso_dual_regime.p7_daily_weekly_sr_ablation_dev import (  # noqa: E402
    _forensics_stats,
    _sanitize_json,
    build_causal_daily_weekly_sr_features,
    build_sr_allow_masks,
    fit_gbpjpy_purged_wf_dev,
)

NY_TZ = ZoneInfo("America/New_York")
HOLDOUT_START_UTC = pd.Timestamp("2024-07-01 00:00:00+00:00")
OUT_JSON = PROJECT_ROOT / "data" / "uso_dual_regime" / "p7b_gbpjpy_pw_sr_holdout.json"

FROZEN_VARIANTS: List[str] = [
    "00_BASE",
    "01_PW_HEADROOM_1ATR",
    "02_PW_HEADROOM_15ATR",
    "03_PW_PM_HEADROOM_15ATR",
]


def fit_gbpjpy_purged_wf_full(gj_full: pd.DataFrame) -> np.ndarray:
    """
    Exact 6-month Purged Walk-Forward Shallow LightGBM (`2018-01-01 .. 2027-01-01`)
    using trailing 4Y `[t0 - 4y, t0 - 5d]` with mandatory 5-day purge gap.
    """
    c = gj_full["close"]
    r1 = np.log(c / c.shift(1)).fillna(0.0)
    rvol = r1.rolling(120, min_periods=40).std().bfill()
    y_all = ((np.log(c.shift(-24) / c) / (rvol * np.sqrt(24.0) + 1e-9)).clip(-4.0, 4.0)).to_numpy(dtype=np.float64, copy=True)
    X_all = np.nan_to_num(gj_full[ML_FEATURES_GJ].to_numpy(dtype=np.float64, copy=True), copy=True, nan=0.0)
    ts = gj_full["time"]
    preds_z = np.zeros(len(gj_full), dtype=np.float64)

    wf_bounds = pd.date_range("2018-01-01", "2027-01-01", freq="6MS", tz="UTC")
    for k in range(len(wf_bounds) - 1):
        t0, t1 = wf_bounds[k], wf_bounds[k + 1]
        tr_m = (ts >= (t0 - pd.Timedelta(days=365 * 4))) & (ts < (t0 - pd.Timedelta(days=5))) & (~np.isnan(y_all))
        te_m = (ts >= t0) & (ts < t1)
        if int(tr_m.sum()) < 1000 or int(te_m.sum()) == 0:
            continue
        X_tr, y_tr = X_all[tr_m], y_all[tr_m]
        mu = X_tr.mean(axis=0)
        sd = X_tr.std(axis=0) + 1e-8
        mdl = lgb.LGBMRegressor(
            n_estimators=80, learning_rate=0.03, max_depth=3, num_leaves=7,
            min_child_samples=250, subsample=0.7, colsample_bytree=0.7, reg_lambda=30.0,
            random_state=42, verbose=-1, n_jobs=4,
        )
        mdl.fit((X_tr - mu) / sd, y_tr)
        p_tr = mdl.predict((X_tr - mu) / sd)
        p_te = mdl.predict((X_all[te_m] - mu) / sd)
        preds_z[te_m] = (p_te - float(np.mean(p_tr))) / (float(np.std(p_tr)) + 1e-8)
    return preds_z


def sim_gbpjpy_holdout(
    gj_sr: pd.DataFrame,
    wf_24h_z: np.ndarray,
    cost_mult: float = 1.0,
    allow_long: Optional[np.ndarray] = None,
    allow_short: Optional[np.ndarray] = None,
    start_utc: pd.Timestamp = HOLDOUT_START_UTC,
) -> Dict[str, Any]:
    """
    Simulates GBPJPY Purged WF + VIX Unwind cleanly on Holdout starting flat at `$100,000`
    from `start_utc`, while preserving full prior history for `lo24` warm-up.
    """
    cost_px = 0.016 * cost_mult
    hc = cost_px / 2.0
    o = gj_sr["open"].to_numpy(dtype=np.float64)
    h = gj_sr["high"].to_numpy(dtype=np.float64)
    l = gj_sr["low"].to_numpy(dtype=np.float64)
    c = gj_sr["close"].to_numpy(dtype=np.float64)
    atr = gj_sr["atr20"].to_numpy(dtype=np.float64)
    hr = gj_sr["hr"].to_numpy(dtype=np.int32)
    wd = gj_sr["wd"].to_numpy(dtype=np.int32)
    fri_ex = gj_sr["is_fri_exit"].to_numpy(dtype=bool)
    vx5 = gj_sr["vix_z5"].to_numpy(dtype=np.float64)
    cr5 = gj_sr["credit_hyg_ief_z5"].to_numpy(dtype=np.float64)
    gu4 = gj_sr["gu_z4"].to_numpy(dtype=np.float64)
    uj4 = gj_sr["uj_z4"].to_numpy(dtype=np.float64)
    lo24 = pd.Series(l).shift(1).rolling(24).min().bfill().to_numpy(dtype=np.float64)
    ts = gj_sr["time"]
    ny_dates = pd.to_datetime(ts, utc=True).dt.tz_convert(NY_TZ).dt.strftime("%Y-%m-%d").tolist()

    start_i = int((ts >= start_utc).to_numpy().argmax())
    n = len(gj_sr)

    al_arr = allow_long if allow_long is not None else np.ones(n, dtype=bool)
    as_arr = allow_short if allow_short is not None else np.ones(n, dtype=bool)

    trades: List[Dict[str, Any]] = []
    pos: Optional[Dict[str, Any]] = None
    eq = 100000.0
    daily_eq: Dict[str, float] = {}

    for i in range(start_i, n - 2):
        if pos is not None:
            d = pos["dir"]
            if hr[i] == 21 and not fri_ex[i]:
                pts = +0.30 if d == 1 else -2.20
                pos["sw"] += (3.0 if wd[i] == 2 else 1.0) * (pts * 0.001) / pos["sld"]
            ex_r = None
            ex_rsn = ""
            if d == 1:
                if (l[i] - hc) <= pos["sl_p"]:
                    ex_r = -1.0 + pos["sw"]; ex_rsn = "SL"
                elif (h[i] - hc) >= pos["tp_p"]:
                    ex_r = (pos["tp_p"] - pos["ep"]) / pos["sld"] + pos["sw"]; ex_rsn = "TP"
            else:
                if (h[i] + hc) >= pos["sl_p"]:
                    ex_r = -1.0 + pos["sw"]; ex_rsn = "SL"
                elif (l[i] + hc) <= pos["tp_p"]:
                    ex_r = (pos["ep"] - pos["tp_p"]) / pos["sld"] + pos["sw"]; ex_rsn = "TP"
            if ex_r is None and (fri_ex[i] or (i - pos["ei"]) >= pos["mh"]):
                ex_p = (c[i] - hc) if d == 1 else (c[i] + hc)
                ex_r = d * (ex_p - pos["ep"]) / pos["sld"] + pos["sw"]
                ex_rsn = "FRI_1545" if fri_ex[i] else "TIME"
            if ex_r is not None:
                eq += pos["risk_usd"] * float(ex_r)
                trades.append({
                    "pair": "GBPJPY",
                    "sleeve": pos["slv"],
                    "decision_i": pos["dec_i"],
                    "entry_time": pos["et"],
                    "exit_time": ts.iloc[i],
                    "dir": d,
                    "r": float(ex_r),
                    "exit_reason": ex_rsn,
                })
                pos = None

        if pos is None and not fri_ex[i] and wd[i] <= 3 and (6 <= hr[i] <= 16) and atr[i] > 0:
            sig = 0
            sl_m = 2.2
            tp_m = 2.8
            mh = 24
            slv = ""
            if (vx5[i] > 1.0 or cr5[i] < -1.0) and c[i] < lo24[i] and gu4[i] < 0 and uj4[i] < 0:
                sig = -1; sl_m = 2.0; tp_m = 3.5; mh = 20; slv = "GJ_VIX_Credit_Unwind"
            elif wf_24h_z[i] >= 1.30:
                sig = 1; sl_m = 2.2; tp_m = 2.8; mh = 24; slv = "GJ_WF_ShallowLGBM"
            elif wf_24h_z[i] <= -1.60:
                sig = -1; sl_m = 2.2; tp_m = 2.8; mh = 20; slv = "GJ_WF_ShallowLGBM"

            if sig == 1 and not bool(al_arr[i]):
                sig = 0
            elif sig == -1 and not bool(as_arr[i]):
                sig = 0

            if sig != 0:
                ep = o[i + 1] + hc if sig == 1 else o[i + 1] - hc
                sld = sl_m * atr[i]
                pos = {
                    "dir": sig, "ep": ep, "sld": sld, "sl_p": ep - sig * sld,
                    "tp_p": ep + sig * tp_m * atr[i], "sw": 0.0, "ei": i + 1,
                    "dec_i": i, "et": ts.iloc[i + 1], "mh": mh, "slv": slv,
                    "risk_usd": eq * 0.01,
                }

        mtm = eq
        if pos is not None:
            ex_mtm = (c[i] - hc) if pos["dir"] == 1 else (c[i] + hc)
            mtm_r = pos["dir"] * (ex_mtm - pos["ep"]) / pos["sld"] + pos["sw"]
            mtm += pos["risk_usd"] * mtm_r
        daily_eq[ny_dates[i]] = mtm

    eq_ser = pd.Series(daily_eq)
    eq_ser.index = pd.to_datetime(eq_ser.index)
    eq_ser = eq_ser.sort_index()
    d_ret = eq_ser.pct_change().dropna()
    sharpe = (float(d_ret.mean()) / max(float(d_ret.std(ddof=1)), 1e-12)) * math.sqrt(252.0) if len(d_ret) > 10 else 0.0
    max_dd = float(-((eq_ser / eq_ser.cummax() - 1.0) * 100.0).min()) if len(eq_ser) > 0 else 0.0
    n_days = len(eq_ser)
    cagr = ((float(eq_ser.iloc[-1]) / 100000.0) ** (1.0 / max(n_days / 252.0, 1e-6)) - 1.0) * 100.0 if n_days > 10 else 0.0

    tdf = pd.DataFrame(trades)
    if not tdf.empty:
        et_utc = pd.to_datetime(tdf["entry_time"], utc=True)
        xt_utc = pd.to_datetime(tdf["exit_time"], utc=True)
        assert bool((et_utc >= start_utc).all()), "Holdout entry date violation!"
        assert bool((et_utc.dt.weekday < 5).all()), "Weekend entry violation!"
        ny_e = et_utc.dt.tz_convert(NY_TZ).dt.isocalendar()
        ny_x = xt_utc.dt.tz_convert(NY_TZ).dt.isocalendar()
        wk_e = ny_e.year.astype(np.int64) * 100 + ny_e.week.astype(np.int64)
        wk_x = ny_x.year.astype(np.int64) * 100 + ny_x.week.astype(np.int64)
        assert int((wk_e != wk_x).sum()) == 0, "Weekend crossing violation!"

    return {"trades_df": tdf, "sharpe": sharpe, "max_dd": max_dd, "cagr": cagr, "end_equity": float(eq_ser.iloc[-1])}


def _summarize_ho(sim_out: Dict[str, Any], base_count: int) -> Dict[str, Any]:
    tdf = sim_out["trades_df"]
    if tdf.empty:
        return {"tr": 0, "ret_pct": 0.0, "wr": 0.0, "pf": 0.0, "net_r": 0.0, "avg_r": 0.0, "cagr": 0.0, "sh": 0.0, "dd": 0.0, "gj_wf_r": 0.0, "gj_vix_r": 0.0, "yearly": {}}
    r = tdf["r"].to_numpy(dtype=np.float64)
    gp = float(r[r > 0].sum())
    gl = float(-r[r < 0].sum())
    et = pd.to_datetime(tdf["entry_time"], utc=True)
    yrs = {}
    for lbl, m in [
        ("2024H2", et.dt.year == 2024),
        ("2025", et.dt.year == 2025),
        ("2026", et.dt.year == 2026),
    ]:
        sub = tdf[m]
        yrs[lbl] = {"tr": int(len(sub)), "net_r": round(float(sub["r"].sum()), 2) if len(sub) else 0.0}
    return {
        "tr": int(len(tdf)),
        "ret_pct": round((len(tdf) / max(base_count, 1)) * 100.0, 1),
        "wr": round(float((r > 0).mean() * 100.0), 1),
        "pf": round(gp / max(gl, 1e-9), 2),
        "net_r": round(float(r.sum()), 2),
        "avg_r": round(float(r.mean()), 4),
        "cagr": round(float(sim_out["cagr"]), 2),
        "sh": round(float(sim_out["sharpe"]), 2),
        "dd": round(float(sim_out["max_dd"]), 2),
        "gj_wf_r": round(float(tdf.loc[tdf["sleeve"] == "GJ_WF_ShallowLGBM", "r"].sum()), 2),
        "gj_vix_r": round(float(tdf.loc[tdf["sleeve"] == "GJ_VIX_Credit_Unwind", "r"].sum()), 2),
        "yearly": yrs,
    }


def _forensics_ho(
    gj_sr: pd.DataFrame,
    base_tdf: pd.DataFrame,
    vname: str,
) -> Dict[str, Any]:
    if base_tdf.empty or vname == "00_BASE":
        z = _forensics_stats(np.empty(0, dtype=np.float64))
        return {"blocked": z, "blocked_long": z, "blocked_short": z, "kept": z}
    al, as_ = build_sr_allow_masks(gj_sr, vname)
    dec_i = base_tdf["decision_i"].to_numpy(dtype=np.int64)
    dirs = base_tdf["dir"].to_numpy(dtype=np.int8)
    rv = base_tdf["r"].to_numpy(dtype=np.float64)
    is_blk = np.where(dirs > 0, ~al[dec_i], ~as_[dec_i])
    return {
        "blocked": _forensics_stats(rv[is_blk]),
        "blocked_long": _forensics_stats(rv[is_blk & (dirs > 0)]),
        "blocked_short": _forensics_stats(rv[is_blk & (dirs < 0)]),
        "kept": _forensics_stats(rv[~is_blk]),
    }


def main() -> None:
    t0 = time.time()
    print("=" * 124)
    print("PHASE 7b SEALED HOLDOUT VERIFICATION: GBPJPY PURGED WF + PRIOR-WEEK S/R GATE (2024-07-01 .. 2026-11)")
    print("=" * 124)

    gj_full = build_rich_h1_feature_frame("GBPJPY")
    gj_dev = gj_full[gj_full["time"] < HOLDOUT_START_UTC].copy().reset_index(drop=True)

    wf_full = fit_gbpjpy_purged_wf_full(gj_full)
    wf_dev = fit_gbpjpy_purged_wf_dev(gj_dev)

    sr_full = build_causal_daily_weekly_sr_features(gj_full, atr_col="atr20", is_etf=False)
    sr_dev = build_causal_daily_weekly_sr_features(gj_dev, atr_col="atr20", is_etf=False)

    # Mandatory < 2024-07-01 UTC zero-contamination checks
    n_dev = len(gj_dev)
    assert bool((sr_full.iloc[:n_dev]["time"].to_numpy() == sr_dev["time"].to_numpy()).all()), "Alignment error vs Dev!"
    pred_diff = float(np.max(np.abs(wf_full[:n_dev] - wf_dev)))
    assert pred_diff < 1e-12, f"Purged WF prediction contamination: max|diff|={pred_diff}"

    sr_diff = 0.0
    for col in ["dist_sup_pw_atr", "dist_res_pw_atr", "dist_sup_pwpm_atr", "dist_res_pwpm_atr"]:
        a = sr_dev[col].to_numpy(dtype=np.float64)
        b = sr_full.iloc[:n_dev][col].to_numpy(dtype=np.float64)
        assert bool((np.isinf(a) == np.isinf(b)).all()) and bool((np.isnan(a) == np.isnan(b)).all())
        fin = np.isfinite(a)
        d = float(np.max(np.abs(a[fin] - b[fin]))) if fin.any() else 0.0
        sr_diff = max(sr_diff, d)
        assert d < 1e-12, f"S/R contamination on {col}: max|diff|={d}"

    print(f"[PASS ZERO CONTAMINATION] < 2024-07-01 UTC (`{n_dev:,}` bars): WF max|diff|={pred_diff:.2e} | PW/PM S/R max|diff|={sr_diff:.2e}")
    ho_mask = sr_full["time"] >= HOLDOUT_START_UTC
    print(f"[HOLDOUT WINDOW] {sr_full.loc[ho_mask, 'time'].min()} .. {sr_full.loc[ho_mask, 'time'].max()} ({int(ho_mask.sum()):,} H1 bars)")

    base_s1 = sim_gbpjpy_holdout(sr_full, wf_full, cost_mult=1.0)
    base_s2 = sim_gbpjpy_holdout(sr_full, wf_full, cost_mult=2.0)
    base_tdf1 = base_s1["trades_df"]
    base_tdf2 = base_s2["trades_df"]

    print(f"\n--- GBPJPY PURGED WF HOLDOUT SUMMARY (Zero BE, Fri 15:45 NY Flat, 1x=1.6p / 2x=3.2p + Live Swaps) ---")
    hdr = f"{'Variant':<25} | {'Tr':>3} {'Ret%':>5} | {'1xPF':>4} {'1xNetR':>7} {'1xSh':>5} | {'2xWR':>4} {'2xPF':>4} {'2xNetR':>7} {'2xAvgR':>7} {'2xSh':>5} {'2xDD':>5} | {'WF/VIX 2x':>11} | {'24H2/25/26 2x':>17} | {'Blk2x(n/WR/AvgR/SumR)'}"
    print(hdr)
    print("-" * len(hdr))

    results: Dict[str, Any] = {}
    for vname in FROZEN_VARIANTS:
        al, as_ = build_sr_allow_masks(sr_full, vname)
        s1 = sim_gbpjpy_holdout(sr_full, wf_full, cost_mult=1.0, allow_long=al, allow_short=as_)
        s2 = sim_gbpjpy_holdout(sr_full, wf_full, cost_mult=2.0, allow_long=al, allow_short=as_)
        m1 = _summarize_ho(s1, len(base_tdf1))
        m2 = _summarize_ho(s2, len(base_tdf2))
        f1 = _forensics_ho(sr_full, base_tdf1, vname)
        f2 = _forensics_ho(sr_full, base_tdf2, vname)
        results[vname] = {"1x": m1, "2x": m2, "forensics_1x": f1, "forensics_2x": f2}

        y = m2["yearly"]
        yr_str = f"{y['2024H2']['net_r']:+.1f}/{y['2025']['net_r']:+.1f}/{y['2026']['net_r']:+.1f}"
        b = f2["blocked"]
        print(
            f"{vname:<25} | {m2['tr']:>3} {m2['ret_pct']:>5.1f} | {m1['pf']:>4.2f} {m1['net_r']:>+7.2f} {m1['sh']:>+5.2f} | "
            f"{m2['wr']:>4.1f} {m2['pf']:>4.2f} {m2['net_r']:>+7.2f} {m2['avg_r']:>+7.4f} {m2['sh']:>+5.2f} {m2['dd']:>5.2f} | "
            f"{m2['gj_wf_r']:>+4.1f}/{m2['gj_vix_r']:>+5.1f} | {yr_str:>17} | {b['n']:>2} / {b['wr']:>4.1f}% / {b['avg_r']:>+6.3f} / {b['sum_r']:>+6.2f}R"
        )

    # Full per-trade audit of every `00_BASE` Holdout trade vetoed by `02_PW_HEADROOM_15ATR`
    al_w, as_w = build_sr_allow_masks(sr_full, "02_PW_HEADROOM_15ATR")
    blocked_list: List[Dict[str, Any]] = []
    if not base_tdf2.empty:
        # Pair 1x & 2x by entry_time/dir
        m1_map = {(str(r["entry_time"]), int(r["dir"])): float(r["r"]) for _, r in base_tdf1.iterrows()}
        print("\n--- COMPLETE LIST OF `02_PW_HEADROOM_15ATR` BLOCKED `00_BASE` HOLDOUT TRADES ---")
        print(f"{'Entry UTC':<22} | {'Sleeve':<20} | {'Dir':>5} | {'dSupPW':>6} | {'dResPW':>6} | {'1x R':>7} | {'2x R':>7} | {'Exit'}")
        print("-" * 98)
        for _, row in base_tdf2.iterrows():
            di = int(row["decision_i"])
            d = int(row["dir"])
            if (d > 0 and not bool(al_w[di])) or (d < 0 and not bool(as_w[di])):
                et_s = str(row["entry_time"])
                r1v = m1_map.get((et_s, d), float(row["r"]))
                ds = float(sr_full.loc[di, "dist_sup_pw_atr"])
                dr = float(sr_full.loc[di, "dist_res_pw_atr"])
                rec = {
                    "entry_time": et_s,
                    "sleeve": str(row["sleeve"]),
                    "dir": "LONG" if d > 0 else "SHORT",
                    "dist_sup_pw_atr": round(ds, 3) if math.isfinite(ds) else 999.0,
                    "dist_res_pw_atr": round(dr, 3) if math.isfinite(dr) else 999.0,
                    "r_1x": round(r1v, 4),
                    "r_2x": round(float(row["r"]), 4),
                    "exit_reason": str(row["exit_reason"]),
                }
                blocked_list.append(rec)
                print(
                    f"{et_s[:19]:<22} | {rec['sleeve']:<20} | {rec['dir']:>5} | {rec['dist_sup_pw_atr']:>6.2f} | {rec['dist_res_pw_atr']:>6.2f} | "
                    f"{rec['r_1x']:>+7.3f} | {rec['r_2x']:>+7.3f} | {rec['exit_reason']}"
                )

    payload = _sanitize_json(
        {
            "meta": {
                "holdout_start_utc": str(HOLDOUT_START_UTC),
                "holdout_end_utc": str(sr_full.loc[ho_mask, "time"].max()),
                "holdout_bars": int(ho_mask.sum()),
                "runtime_sec": round(time.time() - t0, 2),
            },
            "causality": {"wf_preds_max_abs_diff": pred_diff, "sr_pw_pm_max_abs_diff": sr_diff},
            "holdout_results": results,
            "winner_02_blocked_trades": blocked_list,
        }
    )
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, allow_nan=False)
    print(f"\n[SAVED] {OUT_JSON} (zero NaN/Inf, elapsed {time.time() - t0:.2f}s)")


if __name__ == "__main__":
    main()
