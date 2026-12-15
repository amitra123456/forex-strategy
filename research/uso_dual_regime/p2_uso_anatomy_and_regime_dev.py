r"""
Phase 4A: USO Dev Anatomy, Conditional Regime Analysis, Feature ICs, EIA Microstructure
          & Live USO 80h Baseline + TP1/TP2/TP3 Benchmark (STRICTLY DEV <= 2024-06-30)
=======================================================================================
CRITICAL HOLDOUT FIREWALL:
  `2024-07-01 .. 2026-11-25` is STRICTLY SEALED for Phase 5.
  This script filters ALL inputs strictly to `time < 2024-07-01 UTC` (`ny_date <= 2024-06-30`)
  and asserts the firewall before computing ANY statistics, ICs, or benchmarks.

Outputs:
  - Concise structured console report
  - Clean JSON summary (zero NaN/Inf): `data/uso_dual_regime/phase4a_dev_anatomy.json`
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.uso_dual_regime.uso_features import (
    DEFAULT_DATA_DIR,
    build_uso_h1_features,
    build_uso_m15_features,
    fit_causal_hmm_regime,
)
from research.uso_dual_regime.uso_sim_core import (
    prepare_uso_market_data,
    simulate_uso,
)

DEV_CUTOFF_UTC = pd.Timestamp("2024-07-01", tz="UTC")
DEV_END_STR = "2024-06-30 23:59:59+00:00"
DEV_START_DATE = "2013-01-01"
BENCH_START_DATE = "2014-01-01"
SPLIT_DATE_POST20 = "2020-05-01"
OUT_JSON = DEFAULT_DATA_DIR / "phase4a_dev_anatomy.json"


# ---------------------------------------------------------------------------
# JSON Sanitization Helper (Guarantees ZERO NaN / Inf in Output JSON)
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
        if not math.isfinite(v):
            return 0.0
        return round(v, 6)
    if obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    return str(obj)


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        fv = float(v)
        return fv if math.isfinite(fv) else default
    except Exception:
        return default


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    mask = np.isfinite(x) & np.isfinite(y)
    n = int(mask.sum())
    if n < 30:
        return 0.0, n
    xv = pd.Series(x[mask]).rank(method="average").to_numpy(dtype=np.float64, copy=True)
    yv = pd.Series(y[mask]).rank(method="average").to_numpy(dtype=np.float64, copy=True)
    xv = xv - xv.mean()
    yv = yv - yv.mean()
    denom = float(np.sqrt(np.dot(xv, xv) * np.dot(yv, yv)))
    if denom <= 1e-12:
        return 0.0, n
    return float(np.dot(xv, yv) / denom), n


def _pearson_corr(x: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    mask = np.isfinite(x) & np.isfinite(y)
    n = int(mask.sum())
    if n < 30:
        return 0.0, n
    xv = x[mask] - x[mask].mean()
    yv = y[mask] - y[mask].mean()
    denom = float(np.sqrt(np.dot(xv, xv) * np.dot(yv, yv)))
    if denom <= 1e-12:
        return 0.0, n
    return float(np.dot(xv, yv) / denom), n


# ---------------------------------------------------------------------------
# Section 1: Overnight Gap vs. RTH Return & Variance Split
# ---------------------------------------------------------------------------

def analyze_overnight_vs_rth(h1_dev: pd.DataFrame) -> dict[str, Any]:
    daily = (
        h1_dev.groupby("ny_date", sort=True)
        .agg(
            d_open=("open", "first"),
            d_high=("high", "max"),
            d_low=("low", "min"),
            d_close=("close", "last"),
            n_bars=("close", "size"),
        )
        .reset_index()
    )
    daily["prev_close"] = daily["d_close"].shift(1)
    daily["gap_ret"] = np.log(daily["d_open"] / daily["prev_close"])
    daily["rth_ret"] = np.log(daily["d_close"] / daily["d_open"])
    daily["cc_ret"] = np.log(daily["d_close"] / daily["prev_close"])
    daily = daily.dropna(subset=["gap_ret", "rth_ret", "cc_ret"]).reset_index(drop=True)

    def _slice_stats(sub: pd.DataFrame) -> dict[str, Any]:
        g = sub["gap_ret"].to_numpy(dtype=np.float64)
        r = sub["rth_ret"].to_numpy(dtype=np.float64)
        cc = sub["cc_ret"].to_numpy(dtype=np.float64)
        vg = float(np.var(g, ddof=1))
        vr = float(np.var(r, ddof=1))
        vtot = vg + vr + 1e-18
        corr_gr, _ = _pearson_corr(g, r)
        sp_gr, _ = _spearman_corr(g, r)

        big_gap = np.abs(g) > 0.005  # > 50 bps overnight gap
        n_big = int(big_gap.sum())
        gap_fill_pct = float(np.mean(np.sign(r[big_gap]) == -np.sign(g[big_gap])) * 100.0) if n_big > 0 else 0.0
        gap_cont_pct = float(np.mean(np.sign(r[big_gap]) == np.sign(g[big_gap])) * 100.0) if n_big > 0 else 0.0

        return {
            "n_days": int(len(sub)),
            "date_start": str(sub["ny_date"].iloc[0]),
            "date_end": str(sub["ny_date"].iloc[-1]),
            "gap_ann_ret_pct": float(np.mean(g) * 252.0 * 100.0),
            "rth_ann_ret_pct": float(np.mean(r) * 252.0 * 100.0),
            "cc_ann_ret_pct": float(np.mean(cc) * 252.0 * 100.0),
            "gap_ann_vol_pct": float(np.std(g, ddof=1) * math.sqrt(252.0) * 100.0),
            "rth_ann_vol_pct": float(np.std(r, ddof=1) * math.sqrt(252.0) * 100.0),
            "cc_ann_vol_pct": float(np.std(cc, ddof=1) * math.sqrt(252.0) * 100.0),
            "gap_var_share_pct": float(vg / vtot * 100.0),
            "rth_var_share_pct": float(vr / vtot * 100.0),
            "gap_rth_pearson": corr_gr,
            "gap_rth_spearman": sp_gr,
            "big_gap_gt50bps_n": n_big,
            "big_gap_fill_rate_pct": gap_fill_pct,
            "big_gap_cont_rate_pct": gap_cont_pct,
            "gap_gt2pct_rate_pct": float(np.mean(np.abs(g) > 0.02) * 100.0),
            "p95_abs_gap_pct": float(np.quantile(np.abs(g), 0.95) * 100.0),
            "p99_abs_gap_pct": float(np.quantile(np.abs(g), 0.99) * 100.0),
            "max_abs_gap_pct": float(np.max(np.abs(g)) * 100.0),
        }

    # Hourly RTH profile (09:00 .. 15:00 NY)
    hourly_profile = {}
    for hr, grp in h1_dev.groupby("ny_hr"):
        rng_bps = ((grp["high"] - grp["low"]) / np.maximum(grp["close"], 1e-9) * 10000.0).to_numpy(dtype=np.float64)
        ret_bps = (np.log(grp["close"] / np.maximum(grp["open"], 1e-9)) * 10000.0).to_numpy(dtype=np.float64)
        hourly_profile[f"{int(hr):02d}:00_NY"] = {
            "n_bars": int(len(grp)),
            "mean_bar_ret_bps": float(np.mean(ret_bps)),
            "std_bar_ret_bps": float(np.std(ret_bps, ddof=1)),
            "median_range_bps": float(np.median(rng_bps)),
            "mean_range_bps": float(np.mean(rng_bps)),
            "mean_tick_vol": float(grp["tick_volume"].mean()),
        }

    return {
        "full_dev_2013_2024_06": _slice_stats(daily),
        "pre_2020_05_2013_2020_04": _slice_stats(daily[daily["ny_date"] < SPLIT_DATE_POST20]),
        "post_2020_05_2020_05_2024_06": _slice_stats(daily[daily["ny_date"] >= SPLIT_DATE_POST20]),
        "hourly_rth_profile": hourly_profile,
    }


# ---------------------------------------------------------------------------
# Section 2: Conditional Autocorrelation & Variance Ratio (Trend vs. Chop)
# ---------------------------------------------------------------------------

def analyze_conditional_regimes(h1_dev: pd.DataFrame) -> dict[str, Any]:
    df = h1_dev.copy()
    log_c = np.log(np.maximum(df["close"].to_numpy(dtype=np.float64), 1e-9))
    s_lc = pd.Series(log_c, index=df.index)

    # Strictly within-Dev forward returns (last k bars of June 2024 are NaN -> zero holdout access!)
    df["fwd_1h"] = s_lc.shift(-1) - s_lc
    df["fwd_4h"] = s_lc.shift(-4) - s_lc
    df["fwd_1d"] = s_lc.shift(-7) - s_lc
    df["fwd_3d"] = s_lc.shift(-21) - s_lc
    df["fwd_5d"] = s_lc.shift(-35) - s_lc

    trend_or = (df["er_20"] > 0.35) | (df["adx_14"] > 25.0)
    chop_or = (df["er_20"] < 0.25) | (df["chop_14"] > 55.0)

    masks: dict[str, pd.Series] = {
        "all_dev": pd.Series(True, index=df.index),
        "trend_or_er35_adx25": trend_or,
        "chop_or_er25_chop55": chop_or,
        "pure_trend": trend_or & (~chop_or),
        "pure_chop": chop_or & (~trend_or),
        "er20_gt_035": df["er_20"] > 0.35,
        "er20_lt_025": df["er_20"] < 0.25,
        "adx14_gt_25": df["adx_14"] > 25.0,
        "chop14_gt_55": df["chop_14"] > 55.0,
        "trend_pre_2020_05": trend_or & (df["ny_date"] < SPLIT_DATE_POST20),
        "trend_post_2020_05": trend_or & (df["ny_date"] >= SPLIT_DATE_POST20),
        "chop_pre_2020_05": chop_or & (df["ny_date"] < SPLIT_DATE_POST20),
        "chop_post_2020_05": chop_or & (df["ny_date"] >= SPLIT_DATE_POST20),
    }

    n_total = len(df)

    def _regime_metrics(sub: pd.DataFrame) -> dict[str, Any]:
        ac_1h, _ = _spearman_corr(sub["ret_1h"].to_numpy(), sub["fwd_1h"].to_numpy())
        ac_4h, _ = _spearman_corr(sub["ret_4h"].to_numpy(), sub["fwd_4h"].to_numpy())
        ac_1d, _ = _spearman_corr(sub["ret_1d"].to_numpy(), sub["fwd_1d"].to_numpy())
        ac_5d, _ = _spearman_corr(sub["ret_5d"].to_numpy(), sub["fwd_5d"].to_numpy())
        ac_20d_to_5d, _ = _spearman_corr(sub["ret_20d"].to_numpy(), sub["fwd_5d"].to_numpy())

        ac_1h_p, _ = _pearson_corr(sub["ret_1h"].to_numpy(), sub["fwd_1h"].to_numpy())
        ac_4h_p, _ = _pearson_corr(sub["ret_4h"].to_numpy(), sub["fwd_4h"].to_numpy())
        ac_1d_p, _ = _pearson_corr(sub["ret_1d"].to_numpy(), sub["fwd_1d"].to_numpy())
        ac_5d_p, _ = _pearson_corr(sub["ret_5d"].to_numpy(), sub["fwd_5d"].to_numpy())

        v1 = _safe_float(sub["fwd_1h"].var(ddof=1))
        v7 = _safe_float(sub["fwd_1d"].var(ddof=1))
        v21 = _safe_float(sub["fwd_3d"].var(ddof=1))
        v35 = _safe_float(sub["fwd_5d"].var(ddof=1))

        fwd_vr_1d_1h = v7 / (7.0 * v1 + 1e-12) if v1 > 1e-12 else 0.0
        fwd_vr_3d_1d = v21 / (3.0 * v7 + 1e-12) if v7 > 1e-12 else 0.0
        fwd_vr_5d_1d = v35 / (5.0 * v7 + 1e-12) if v7 > 1e-12 else 0.0

        return {
            "n_bars": int(len(sub)),
            "pct_of_dev": float(len(sub) / max(n_total, 1) * 100.0),
            "spearman_ac_1h": ac_1h,
            "spearman_ac_4h": ac_4h,
            "spearman_ac_1d": ac_1d,
            "spearman_ac_5d": ac_5d,
            "spearman_mom20d_to_fwd5d": ac_20d_to_5d,
            "pearson_ac_1h": ac_1h_p,
            "pearson_ac_4h": ac_4h_p,
            "pearson_ac_1d": ac_1d_p,
            "pearson_ac_5d": ac_5d_p,
            "realized_fwd_vr_1d_1h": fwd_vr_1d_1h,
            "realized_fwd_vr_3d_1d": fwd_vr_3d_1d,
            "realized_fwd_vr_5d_1d": fwd_vr_5d_1d,
            "median_causal_vr_1d_1h": _safe_float(sub["vr_1d_1h"].median()),
            "median_causal_vr_5d_1d": _safe_float(sub["vr_5d_1d"].median()),
            "median_er_20": _safe_float(sub["er_20"].median()),
            "median_adx_14": _safe_float(sub["adx_14"].median()),
            "median_chop_14": _safe_float(sub["chop_14"].median()),
            "median_yz_vol20": _safe_float(sub["yz_vol20"].median()),
        }

    out = {k: _regime_metrics(df[m]) for k, m in masks.items()}

    # Causal HMM OOS-within-Dev validation: fit 2013..2019-12-31, score 2020-01-01..2024-06-30
    tr_hmm = df[df["ny_date"] <= "2019-12-31"].copy()
    te_hmm = df[df["ny_date"] >= "2020-01-01"].copy()
    _, te_reg = fit_causal_hmm_regime(tr_hmm, te_hmm, n_components=2, random_state=42)
    te_hmm["P_trend"] = te_reg["P_trend"].to_numpy()
    te_hmm["P_chop"] = te_reg["P_chop"].to_numpy()
    out["causal_hmm_oos_2020_2024_06_trend_ge_060"] = _regime_metrics(te_hmm[te_hmm["P_trend"] >= 0.60])
    out["causal_hmm_oos_2020_2024_06_chop_ge_060"] = _regime_metrics(te_hmm[te_hmm["P_chop"] >= 0.60])
    return out


# ---------------------------------------------------------------------------
# Section 3: Top 20 Feature ICs (Spearman Rank Corr vs 4h, 1d, 3d Fwd Vol-Norm)
# ---------------------------------------------------------------------------

def analyze_feature_ics(h1_dev: pd.DataFrame) -> dict[str, Any]:
    df = h1_dev.copy()
    log_c = pd.Series(np.log(np.maximum(df["close"].to_numpy(dtype=np.float64), 1e-9)), index=df.index)
    r_vol = df["r1_uso"].rolling(140, min_periods=28).std()

    targets = {
        "4h": ((log_c.shift(-4) - log_c) / (r_vol * math.sqrt(4.0) + 1e-9)).to_numpy(dtype=np.float64),
        "1d": ((log_c.shift(-7) - log_c) / (r_vol * math.sqrt(7.0) + 1e-9)).to_numpy(dtype=np.float64),
        "3d": ((log_c.shift(-21) - log_c) / (r_vol * math.sqrt(21.0) + 1e-9)).to_numpy(dtype=np.float64),
    }
    horizon_bars = {"4h": 4.0, "1d": 7.0, "3d": 21.0}

    exclude = {
        "time", "open", "high", "low", "close", "tick_volume", "spread", "sp_bps_clean",
        "ny_date", "ny_wd", "ny_hr", "ny_min", "is_fri_liq",
        "donch_24_hi", "donch_24_lo", "donch_40_hi", "donch_40_lo",
        "atr14",
        # Exclude non-stationary multi-year raw cross-asset log-price ratios (keep their stationary z20 scores!)
        "log_bno_uso", "log_uga_uso", "log_uso_xop", "log_uso_xle",
        "uco_vol_drag", "sco_vol_drag",
    }
    feat_cols = [
        c for c in df.columns
        if c not in exclude and pd.api.types.is_numeric_dtype(df[c])
    ]

    trend_m = ((df["er_20"] > 0.35) | (df["adx_14"] > 25.0)).to_numpy()
    chop_m = ((df["er_20"] < 0.25) | (df["chop_14"] > 55.0)).to_numpy()
    pre_m = (df["ny_date"] < SPLIT_DATE_POST20).to_numpy()
    post_m = (df["ny_date"] >= SPLIT_DATE_POST20).to_numpy()
    all_m = np.ones(len(df), dtype=bool)

    slices = {
        "all_dev": all_m,
        "trend": trend_m,
        "chop": chop_m,
        "pre_2020_05": pre_m,
        "post_2020_05": post_m,
    }

    # Pre-extract feature arrays for fast evaluation
    feat_arrays = {c: df[c].to_numpy(dtype=np.float64) for c in feat_cols}
    result: dict[str, Any] = {"n_features_evaluated": len(feat_cols), "by_horizon": {}}

    for h_lbl, y_arr in targets.items():
        hbar = horizon_bars[h_lbl]
        rows = []
        for col in feat_cols:
            x_arr = feat_arrays[col]
            rec: dict[str, Any] = {"feature": col}
            for s_name, s_mask in slices.items():
                ic, n_obs = _spearman_corr(x_arr[s_mask], y_arr[s_mask])
                n_eff = max(float(n_obs) / hbar, 1.0)
                t_eff = ic * math.sqrt(n_eff)
                rec[f"ic_{s_name}"] = ic
                rec[f"t_{s_name}"] = t_eff
                rec[f"n_{s_name}"] = n_obs
            rec["sign_stable_pre_post"] = bool(
                (rec["ic_pre_2020_05"] * rec["ic_post_2020_05"] > 0.0)
                and (abs(rec["ic_pre_2020_05"]) >= 0.01)
                and (abs(rec["ic_post_2020_05"]) >= 0.01)
            )
            rows.append(rec)

        def _top20(sort_key: str, stable_only: bool = False) -> list[dict[str, Any]]:
            pool = [r for r in rows if r["sign_stable_pre_post"]] if stable_only else rows
            s_rows = sorted(pool, key=lambda r: abs(r[sort_key]), reverse=True)[:20]
            return [
                {
                    "feature": r["feature"],
                    "ic_all": r["ic_all_dev"],
                    "ic_trend": r["ic_trend"],
                    "t_trend": r["t_trend"],
                    "ic_chop": r["ic_chop"],
                    "t_chop": r["t_chop"],
                    "ic_pre20": r["ic_pre_2020_05"],
                    "ic_post20": r["ic_post_2020_05"],
                    "sign_stable": r["sign_stable_pre_post"],
                }
                for r in s_rows
            ]

        result["by_horizon"][h_lbl] = {
            "top20_all_dev": _top20("ic_all_dev"),
            "top20_trend": _top20("ic_trend"),
            "top20_chop": _top20("ic_chop"),
            "top20_pre_2020_05": _top20("ic_pre_2020_05"),
            "top20_post_2020_05": _top20("ic_post_2020_05"),
            "top20_sign_stable_trend": _top20("ic_trend", stable_only=True),
            "top20_sign_stable_chop": _top20("ic_chop", stable_only=True),
        }

    return result


# ---------------------------------------------------------------------------
# Section 4: EIA Wednesday / Shifted-Thursday 10:30 / 11:00 NY Microstructure
# ---------------------------------------------------------------------------

def analyze_eia_microstructure(m15_dev: pd.DataFrame) -> dict[str, Any]:
    df = m15_dev.copy().reset_index(drop=True)
    df["bar_range_bps"] = (df["high"] - df["low"]) / np.maximum(df["close"], 1e-9) * 10000.0
    df["abs_ret_bps"] = np.abs(df["r1_uso"].fillna(0.0)) * 10000.0

    # 4A. Bar-by-bar range & relative volume around EIA release vs non-EIA baseline
    offsets = [-60, -45, -30, -15, 0, 15, 30, 45, 60, 75, 90, 120]

    def _bar_profile(sub_eia: pd.DataFrame) -> dict[str, Any]:
        prof = {}
        for off in offsets:
            s = sub_eia[(sub_eia["mins_since_eia"] >= off - 0.1) & (sub_eia["mins_since_eia"] <= off + 0.1)]
            prof[f"{off:+d}m"] = {
                "n": int(len(s)),
                "mean_range_bps": _safe_float(s["bar_range_bps"].mean()),
                "median_range_bps": _safe_float(s["bar_range_bps"].median()),
                "mean_abs_ret_bps": _safe_float(s["abs_ret_bps"].mean()),
                "mean_rel_vol": _safe_float(s["rel_vol_m15"].mean()),
                "mean_tick_vol": _safe_float(s["tick_volume"].mean()),
            }
        return prof

    eia_all = df[df["is_eia_day"] == 1]
    eia_wed = df[(df["is_eia_day"] == 1) & (df["is_eia_shifted"] == 0)]
    eia_thu = df[(df["is_eia_day"] == 1) & (df["is_eia_shifted"] == 1)]
    non_eia_1030 = df[(df["is_eia_day"] == 0) & (df["ny_hr"] == 10) & (df["ny_min"] == 30)]
    non_eia_1100 = df[(df["is_eia_day"] == 0) & (df["ny_hr"] == 11) & (df["ny_min"] == 0)]

    # 4B. Post-15m continuation vs. reversion hit rates (tradable next-bar open at +15m!)
    rel_idxs = df.index[(df["is_eia_day"] == 1) & (df["mins_since_eia"] >= 0.0) & (df["mins_since_eia"] < 15.0)].tolist()
    eod_close_by_date = df.groupby("ny_date")["close"].last().to_dict()
    n_m15 = len(df)
    ev_rows = []

    for idx in rel_idxs:
        if idx + 1 >= n_m15:
            continue
        row = df.iloc[idx]
        nxt = df.iloc[idx + 1]
        if nxt["ny_date"] != row["ny_date"]:
            continue
        r0 = float(row["r1_uso"]) if math.isfinite(float(row["r1_uso"])) else 0.0
        if abs(r0) < 1e-9:
            continue
        sgn = 1.0 if r0 > 0.0 else -1.0
        entry_open = float(nxt["open"])
        atr_ref = float(row["atr14_m15"]) if math.isfinite(float(row["atr14_m15"])) and float(row["atr14_m15"]) > 1e-9 else (entry_open * 0.005)

        def _fwd_same_day(bars_ahead: int) -> float:
            j = idx + bars_ahead
            if j < n_m15 and df.iloc[j]["ny_date"] == row["ny_date"]:
                return math.log(float(df.iloc[j]["close"]) / entry_open)
            return float("nan")

        ret_1h = _fwd_same_day(4)   # +15m open -> +60m close (45m hold)
        ret_2h = _fwd_same_day(8)   # +15m open -> +120m close (1h45m hold)
        eod_c = eod_close_by_date.get(str(row["ny_date"]), float("nan"))
        ret_eod = math.log(eod_c / entry_open) if (math.isfinite(eod_c) and eod_c > 0) else float("nan")
        ret_1d = math.log(float(df.iloc[idx + 26]["close"]) / entry_open) if (idx + 26 < n_m15) else float("nan")

        bno_ag = int(round(float(row["eia_bno_agree"])))
        uga_ag = int(round(float(row["eia_uga_agree"])))
        xop_ag = int(round(float(row["eia_xop_agree"])))
        n_agree = bno_ag + uga_ag + xop_ag

        h1_er = _safe_float(row.get("h1_er_20", np.nan), default=np.nan)
        h1_adx = _safe_float(row.get("h1_adx_14", np.nan), default=np.nan)
        h1_chop = _safe_float(row.get("h1_chop_14", np.nan), default=np.nan)
        is_trend = bool((math.isfinite(h1_er) and h1_er > 0.35) or (math.isfinite(h1_adx) and h1_adx > 25.0))
        is_chop = bool((math.isfinite(h1_er) and h1_er < 0.25) or (math.isfinite(h1_chop) and h1_chop > 55.0))

        ev_rows.append({
            "ny_date": str(row["ny_date"]),
            "is_shifted": int(row["is_eia_shifted"]),
            "is_post20": int(str(row["ny_date"]) >= SPLIT_DATE_POST20),
            "sgn": sgn,
            "ret_15m_bps": r0 * 10000.0,
            "ret_15m_z": _safe_float(row["eia_15m_ret_z"]),
            "abs_z": abs(_safe_float(row["eia_15m_ret_z"])),
            "bno_agree": bno_ag,
            "uga_agree": uga_ag,
            "xop_agree": xop_ag,
            "n_agree": n_agree,
            "is_trend": is_trend,
            "is_chop": is_chop,
            "signed_1h_bps": sgn * ret_1h * 10000.0 if math.isfinite(ret_1h) else float("nan"),
            "signed_2h_bps": sgn * ret_2h * 10000.0 if math.isfinite(ret_2h) else float("nan"),
            "signed_eod_bps": sgn * ret_eod * 10000.0 if math.isfinite(ret_eod) else float("nan"),
            "signed_1d_bps": sgn * ret_1d * 10000.0 if math.isfinite(ret_1d) else float("nan"),
            "signed_eod_atr": (sgn * (eod_c - entry_open) / atr_ref) if math.isfinite(eod_c) else float("nan"),
        })

    ev_df = pd.DataFrame(ev_rows)

    def _ev_stats(sub: pd.DataFrame) -> dict[str, Any]:
        if sub.empty:
            return {"n": 0}
        out_s: dict[str, Any] = {
            "n": int(len(sub)),
            "mean_abs_15m_bps": _safe_float(sub["ret_15m_bps"].abs().mean()),
            "mean_abs_z": _safe_float(sub["abs_z"].mean()),
        }
        for col, lbl in [
            ("signed_1h_bps", "1h"),
            ("signed_2h_bps", "2h"),
            ("signed_eod_bps", "eod"),
            ("signed_1d_bps", "1d"),
        ]:
            v = sub[col].dropna().to_numpy(dtype=np.float64)
            if len(v) > 0:
                cont_hr = float(np.mean(v > 0.0) * 100.0)
                out_s[f"cont_hr_{lbl}_pct"] = cont_hr
                out_s[f"rev_hr_{lbl}_pct"] = 100.0 - cont_hr
                out_s[f"mean_signed_{lbl}_bps"] = float(np.mean(v))
                out_s[f"median_signed_{lbl}_bps"] = float(np.median(v))
            else:
                out_s[f"cont_hr_{lbl}_pct"] = 0.0
                out_s[f"rev_hr_{lbl}_pct"] = 0.0
                out_s[f"mean_signed_{lbl}_bps"] = 0.0
                out_s[f"median_signed_{lbl}_bps"] = 0.0
        out_s["mean_signed_eod_atr"] = _safe_float(sub["signed_eod_atr"].dropna().mean())
        return out_s

    buckets = {
        "all_eia": ev_df,
        "wed_1030_normal": ev_df[ev_df["is_shifted"] == 0],
        "thu_1100_shifted": ev_df[ev_df["is_shifted"] == 1],
        "shock_abs_z_ge_10": ev_df[ev_df["abs_z"] >= 1.0],
        "shock_abs_z_ge_15": ev_df[ev_df["abs_z"] >= 1.5],
        "mild_abs_z_lt_10": ev_df[ev_df["abs_z"] < 1.0],
        "positive_surprise": ev_df[ev_df["sgn"] > 0],
        "negative_surprise": ev_df[ev_df["sgn"] < 0],
        "bno_agree": ev_df[ev_df["bno_agree"] == 1],
        "bno_disagree": ev_df[ev_df["bno_agree"] == 0],
        "uga_agree": ev_df[ev_df["uga_agree"] == 1],
        "uga_disagree": ev_df[ev_df["uga_agree"] == 0],
        "xop_agree": ev_df[ev_df["xop_agree"] == 1],
        "xop_disagree": ev_df[ev_df["xop_agree"] == 0],
        "all3_agree": ev_df[ev_df["n_agree"] == 3],
        "two_agree": ev_df[ev_df["n_agree"] == 2],
        "divergent_le1_agree": ev_df[ev_df["n_agree"] <= 1],
        "regime_trend": ev_df[ev_df["is_trend"]],
        "regime_chop": ev_df[ev_df["is_chop"]],
        "all3_agree_and_trend": ev_df[(ev_df["n_agree"] == 3) & (ev_df["is_trend"])],
        "all3_agree_and_chop": ev_df[(ev_df["n_agree"] == 3) & (ev_df["is_chop"])],
        "divergent_and_chop": ev_df[(ev_df["n_agree"] <= 1) & (ev_df["is_chop"])],
        "shock_ge10_and_all3_agree": ev_df[(ev_df["abs_z"] >= 1.0) & (ev_df["n_agree"] == 3)],
        "pre_2020_05": ev_df[ev_df["is_post20"] == 0],
        "post_2020_05": ev_df[ev_df["is_post20"] == 1],
        "post_2020_05_all3_agree": ev_df[(ev_df["is_post20"] == 1) & (ev_df["n_agree"] == 3)],
    }

    wed_0_rng = _safe_float(eia_wed[eia_wed["mins_since_eia"] == 0.0]["bar_range_bps"].mean())
    base_1030_rng = _safe_float(non_eia_1030["bar_range_bps"].mean(), default=1.0)
    thu_0_rng = _safe_float(eia_thu[eia_thu["mins_since_eia"] == 0.0]["bar_range_bps"].mean())
    base_1100_rng = _safe_float(non_eia_1100["bar_range_bps"].mean(), default=1.0)

    return {
        "n_eia_events_dev": int(len(ev_df)),
        "release_bar_surge_vs_non_eia": {
            "wed_1030_eia_range_bps": wed_0_rng,
            "non_eia_1030_range_bps": base_1030_rng,
            "wed_1030_range_ratio": wed_0_rng / max(base_1030_rng, 1e-6),
            "thu_1100_eia_range_bps": thu_0_rng,
            "non_eia_1100_range_bps": base_1100_rng,
            "thu_1100_range_ratio": thu_0_rng / max(base_1100_rng, 1e-6),
            "wed_1030_rel_vol": _safe_float(eia_wed[eia_wed["mins_since_eia"] == 0.0]["rel_vol_m15"].mean()),
            "non_eia_1030_rel_vol": _safe_float(non_eia_1030["rel_vol_m15"].mean()),
            "thu_1100_rel_vol": _safe_float(eia_thu[eia_thu["mins_since_eia"] == 0.0]["rel_vol_m15"].mean()),
            "non_eia_1100_rel_vol": _safe_float(non_eia_1100["rel_vol_m15"].mean()),
        },
        "bar_by_bar_profile_all_eia": _bar_profile(eia_all),
        "bar_by_bar_profile_wed_1030": _bar_profile(eia_wed),
        "bar_by_bar_profile_thu_1100": _bar_profile(eia_thu),
        "post_15m_conditional_hit_rates": {k: _ev_stats(v) for k, v in buckets.items()},
    }


# ---------------------------------------------------------------------------
# Section 5: Live USO 80h Baseline & TP1/TP2/TP3 Benchmark (2014..2024-06 Dev)
# ---------------------------------------------------------------------------

def benchmark_uso_80h_baseline(h1_all_dev: pd.DataFrame, fri_ref_dev: pd.DataFrame) -> dict[str, Any]:
    """
    Replicates live `trading/cross_asset_80h_breakout_bot.py` USO parameters on 2014-01-01..2024-06-30 Dev:
      - Donchian 24-bar prior channel breakout + `uso_80h_trend_z > 0.30` (long) / `< -0.30` (short)
      - Mon-Thu entries only (`next_bar ny_wd < 4`)
      - 2.5x ATR14 initial stop, NO breakeven, Friday 15:45 NY auto-liquidation
      - Compares 18% vs 50% notional cap, 4x ATR Chandelier trail vs 3-tier TP1/TP2/TP3 (1R/2R/3R)
        and TP1/TP2 + Chandelier runner (1R/2R/Runner), at BOTH 1x (5 bps) and 2x (10 bps) cost!
    """
    bench = h1_all_dev[(h1_all_dev["ny_date"] >= BENCH_START_DATE) & (h1_all_dev["ny_date"] <= "2024-06-30")].copy().reset_index(drop=True)
    assert bench["time"].max() < DEV_CUTOFF_UTC, "Holdout leak in USO 80h benchmark slice!"

    c = bench["close"].to_numpy(dtype=np.float64)
    hi_ch = bench["donch_24_hi"].to_numpy(dtype=np.float64)
    lo_ch = bench["donch_24_lo"].to_numpy(dtype=np.float64)
    tr_z = bench["uso_80h_trend_z"].to_numpy(dtype=np.float64)
    ny_wd = bench["ny_wd"].to_numpy(dtype=np.int32)

    # Next-bar weekday check so entries occur strictly Mon-Thu (matching live bot)
    next_wd = np.empty_like(ny_wd)
    next_wd[:-1] = ny_wd[1:]
    next_wd[-1] = 4  # block final bar

    sigs = np.zeros(len(bench), dtype=np.int8)
    long_m = np.isfinite(hi_ch) & np.isfinite(tr_z) & (c > hi_ch) & (tr_z > 0.30) & (next_wd < 4)
    short_m = np.isfinite(lo_ch) & np.isfinite(tr_z) & (c < lo_ch) & (tr_z < -0.30) & (next_wd < 4)
    sigs[long_m] = 1
    sigs[short_m] = -1

    md = prepare_uso_market_data(bench, timeframe="H1", atr_col="atr14", fri_1545_ref=fri_ref_dev)

    variants = [
        ("live_18pct_r08_trail4",       dict(risk_pct=0.008, max_notional_frac=0.18, tp_tiers=None, trail_mult=4.0)),
        ("live_18pct_r10_trail4",       dict(risk_pct=0.010, max_notional_frac=0.18, tp_tiers=None, trail_mult=4.0)),
        ("notional_50pct_trail4",       dict(risk_pct=0.010, max_notional_frac=0.50, tp_tiers=None, trail_mult=4.0)),
        ("notional_50pct_tp123_pure",   dict(risk_pct=0.010, max_notional_frac=0.50, tp_tiers=[(1.0, 0.34), (2.0, 0.33), (3.0, 0.33)], trail_mult=None)),
        ("notional_50pct_tp123_trail4", dict(risk_pct=0.010, max_notional_frac=0.50, tp_tiers=[(1.0, 0.34), (2.0, 0.33), (3.0, 0.33)], trail_mult=4.0)),
        ("notional_50pct_tp12_runner4", dict(risk_pct=0.010, max_notional_frac=0.50, tp_tiers=[(1.0, 0.34), (2.0, 0.33), (None, 0.33)], trail_mult=4.0)),
        ("notional_18pct_tp123_pure",   dict(risk_pct=0.010, max_notional_frac=0.18, tp_tiers=[(1.0, 0.34), (2.0, 0.33), (3.0, 0.33)], trail_mult=None)),
        ("notional_18pct_tp12_runner4", dict(risk_pct=0.010, max_notional_frac=0.18, tp_tiers=[(1.0, 0.34), (2.0, 0.33), (None, 0.33)], trail_mult=4.0)),
    ]

    results_by_cost: dict[str, Any] = {}
    trade_regime_diagnostics: dict[str, Any] = {}

    # Index decision-bar regime context by entry_time (bar t+1) for trade diagnostics
    ctx_by_entry_time = pd.DataFrame({
        "entry_time": bench["time"].iloc[1:].to_numpy(),
        "dec_er_20": bench["er_20"].iloc[:-1].to_numpy(),
        "dec_adx_14": bench["adx_14"].iloc[:-1].to_numpy(),
        "dec_chop_14": bench["chop_14"].iloc[:-1].to_numpy(),
        "dec_ny_date": bench["ny_date"].iloc[:-1].to_numpy(),
    })

    for cost_lbl, cost_mult in [("cost_1x_5bps", 1.0), ("cost_2x_10bps", 2.0)]:
        results_by_cost[cost_lbl] = {}
        for v_name, cfg in variants:
            sim = simulate_uso(
                md,
                sigs,
                sl_atr_mult=2.5,
                cost_mult=cost_mult,
                init_equity=100000.0,
                intraday_flat=False,
                **cfg,
            )
            assert sim["reconcile_diff"] < 1e-5, f"Ledger reconcile mismatch on {v_name}: {sim['reconcile_diff']}"
            m = dict(sim["metrics"])
            m["reconcile_diff"] = float(sim["reconcile_diff"])
            results_by_cost[cost_lbl][v_name] = m

            if cost_mult == 1.0 and v_name in ("notional_50pct_trail4", "notional_50pct_tp123_pure", "notional_50pct_tp12_runner4"):
                tdf = sim["trades_df"].merge(ctx_by_entry_time, on="entry_time", how="left")
                if not tdf.empty:
                    t_trend = (tdf["dec_er_20"] > 0.35) | (tdf["dec_adx_14"] > 25.0)
                    t_chop = (tdf["dec_er_20"] < 0.25) | (tdf["dec_chop_14"] > 55.0)

                    def _tr_slice(sub: pd.DataFrame) -> dict[str, Any]:
                        if sub.empty:
                            return {"trades": 0, "win_rate_pct": 0.0, "pf": 0.0, "net_r": 0.0, "avg_r": 0.0, "net_pnl_usd": 0.0}
                        pnls = sub["net_pnl"].to_numpy(dtype=np.float64)
                        gp = float(pnls[pnls > 0].sum())
                        gl = float(-pnls[pnls < 0].sum())
                        return {
                            "trades": int(len(sub)),
                            "win_rate_pct": float((pnls > 0).mean() * 100.0),
                            "pf": float(gp / gl) if gl > 1e-12 else (999.0 if gp > 0 else 0.0),
                            "net_r": float(sub["r_mult"].sum()),
                            "avg_r": float(sub["r_mult"].mean()),
                            "net_pnl_usd": float(pnls.sum()),
                        }

                    trade_regime_diagnostics[v_name] = {
                        "entered_in_trend": _tr_slice(tdf[t_trend]),
                        "entered_in_chop": _tr_slice(tdf[t_chop]),
                        "entered_in_pure_trend": _tr_slice(tdf[t_trend & (~t_chop)]),
                        "entered_in_pure_chop": _tr_slice(tdf[t_chop & (~t_trend)]),
                        "pre_2020_05": _tr_slice(tdf[tdf["entry_ny_date"] < SPLIT_DATE_POST20]),
                        "post_2020_05": _tr_slice(tdf[tdf["entry_ny_date"] >= SPLIT_DATE_POST20]),
                        "exit_reason_counts": {str(k): int(v) for k, v in tdf["exit_reason"].value_counts().head(10).items()},
                    }

    return {
        "eval_span": f"{bench['ny_date'].iloc[0]}..{bench['ny_date'].iloc[-1]}",
        "n_bars": int(len(bench)),
        "raw_signal_bars": int(np.sum(sigs != 0)),
        "variants_by_cost": results_by_cost,
        "trade_regime_diagnostics_1x": trade_regime_diagnostics,
    }


def main():
    t0 = time.time()
    print("=" * 112, flush=True)
    print("PHASE 4A: USO DEV ANATOMY, REGIME STRUCTURE, FEATURE ICs, EIA MICROSTRUCTURE & USO 80H BASELINE", flush=True)
    print("STRICT HOLDOUT FIREWALL: time < 2024-07-01 UTC (2024-07-01 .. 2026-11-25 SEALED)", flush=True)
    print("=" * 112, flush=True)

    # 1. Load causally truncated strictly to <= 2024-06-30 AND assert firewall BEFORE any calculations
    h1_full_dev = build_uso_h1_features(DEFAULT_DATA_DIR, end_utc=DEV_END_STR)
    m15_full_dev = build_uso_m15_features(DEFAULT_DATA_DIR, end_utc=DEV_END_STR)
    fri_ref_raw = pd.read_parquet(DEFAULT_DATA_DIR / "uso_fri_1545_ref.parquet")

    h1_full_dev = h1_full_dev[h1_full_dev["time"] < DEV_CUTOFF_UTC].copy().reset_index(drop=True)
    m15_full_dev = m15_full_dev[m15_full_dev["time"] < DEV_CUTOFF_UTC].copy().reset_index(drop=True)
    fri_ref_dev = fri_ref_raw[fri_ref_raw["ny_date"] <= "2024-06-30"].copy().reset_index(drop=True)

    # MANDATORY HOLDOUT FIREWALL ASSERTIONS
    assert len(h1_full_dev) > 0 and bool((h1_full_dev["time"] < DEV_CUTOFF_UTC).all()), "HOLDOUT FIREWALL VIOLATION: H1!"
    assert len(m15_full_dev) > 0 and bool((m15_full_dev["time"] < DEV_CUTOFF_UTC).all()), "HOLDOUT FIREWALL VIOLATION: M15!"
    assert str(h1_full_dev["ny_date"].max()) <= "2024-06-30", "HOLDOUT FIREWALL VIOLATION: H1 ny_date!"
    assert str(m15_full_dev["ny_date"].max()) <= "2024-06-30", "HOLDOUT FIREWALL VIOLATION: M15 ny_date!"
    assert str(fri_ref_dev["ny_date"].max()) <= "2024-06-30", "HOLDOUT FIREWALL VIOLATION: fri_ref!"

    # Common 2013-01-01 .. 2024-06-30 Dev window for anatomy & IC (so macro/COT/cross-ETFs have full coverage)
    h1_dev = h1_full_dev[h1_full_dev["ny_date"] >= DEV_START_DATE].copy().reset_index(drop=True)
    m15_dev = m15_full_dev[m15_full_dev["ny_date"] >= DEV_START_DATE].copy().reset_index(drop=True)
    print(
        f"Firewall PASS | H1 Dev: {len(h1_dev):,} bars ({h1_dev['ny_date'].iloc[0]}..{h1_dev['ny_date'].iloc[-1]}) "
        f"| M15 Dev: {len(m15_dev):,} bars ({m15_dev['ny_date'].iloc[0]}..{m15_dev['ny_date'].iloc[-1]})",
        flush=True,
    )

    # 2. Run all 5 Dev analyses
    gap_rth = analyze_overnight_vs_rth(h1_dev)
    regimes = analyze_conditional_regimes(h1_dev)
    ics = analyze_feature_ics(h1_dev)
    eia = analyze_eia_microstructure(m15_dev)
    bench = benchmark_uso_80h_baseline(h1_full_dev, fri_ref_dev)

    # 3. Print compact human-readable executive tables
    print("\n--- 1. OVERNIGHT GAP vs RTH VARIANCE & RETURN SPLIT (DEV) ---", flush=True)
    for k in ["full_dev_2013_2024_06", "pre_2020_05_2013_2020_04", "post_2020_05_2020_05_2024_06"]:
        s = gap_rth[k]
        print(
            f"  {k:<30} | Days={s['n_days']:4d} | GapRet={s['gap_ann_ret_pct']:+6.1f}% RTHRet={s['rth_ann_ret_pct']:+6.1f}% "
            f"| GapVar={s['gap_var_share_pct']:4.1f}% RTHVar={s['rth_var_share_pct']:4.1f}% "
            f"| Corr(G,R)={s['gap_rth_pearson']:+.3f} | >50bpFill={s['big_gap_fill_rate_pct']:4.1f}% | >2%Gap={s['gap_gt2pct_rate_pct']:4.1f}%",
            flush=True,
        )

    print("\n--- 2. CONDITIONAL AUTOCORRELATION & VARIANCE RATIO (TREND vs CHOP) ---", flush=True)
    for k in [
        "all_dev", "trend_or_er35_adx25", "chop_or_er25_chop55", "pure_trend", "pure_chop",
        "causal_hmm_oos_2020_2024_06_trend_ge_060", "causal_hmm_oos_2020_2024_06_chop_ge_060",
    ]:
        r = regimes[k]
        print(
            f"  {k:<40} | Bars={r['n_bars']:5d} ({r['pct_of_dev']:4.1f}%) "
            f"| AC(1h/4h/1d/5d)={r['spearman_ac_1h']:+.3f}/{r['spearman_ac_4h']:+.3f}/{r['spearman_ac_1d']:+.3f}/{r['spearman_ac_5d']:+.3f} "
            f"| FwdVR(1d/5d)={r['realized_fwd_vr_1d_1h']:.2f}/{r['realized_fwd_vr_5d_1d']:.2f}",
            flush=True,
        )

    print("\n--- 3. TOP 8 FEATURE ICs (1D FWD VOL-NORM RETURN: TREND vs CHOP) ---", flush=True)
    for mode_lbl, key in [("TREND", "top20_trend"), ("CHOP", "top20_chop")]:
        print(f"  [{mode_lbl} - 1d horizon]", flush=True)
        for item in ics["by_horizon"]["1d"][key][:8]:
            st_lbl = "STABLE" if item["sign_stable"] else "flip"
            print(
                f"    {item['feature']:<26} | Trend={item['ic_trend']:+.4f} (t={item['t_trend']:+5.2f}) "
                f"| Chop={item['ic_chop']:+.4f} (t={item['t_chop']:+5.2f}) "
                f"| Pre20={item['ic_pre20']:+.4f} Post20={item['ic_post20']:+.4f} [{st_lbl}]",
                flush=True,
            )

    print("\n--- 4. EIA RELEASE SURGE & POST-15M CONTINUATION HIT RATES (DEV M15) ---", flush=True)
    sr = eia["release_bar_surge_vs_non_eia"]
    print(
        f"  Wed 10:30 Range: {sr['wed_1030_eia_range_bps']:.1f}bp vs Non-EIA {sr['non_eia_1030_range_bps']:.1f}bp ({sr['wed_1030_range_ratio']:.2f}x) "
        f"| Thu 11:00 Range: {sr['thu_1100_eia_range_bps']:.1f}bp vs {sr['non_eia_1100_range_bps']:.1f}bp ({sr['thu_1100_range_ratio']:.2f}x)",
        flush=True,
    )
    for bk in [
        "all_eia", "shock_abs_z_ge_10", "all3_agree", "divergent_le1_agree",
        "regime_trend", "regime_chop", "all3_agree_and_trend", "divergent_and_chop",
        "shock_ge10_and_all3_agree", "pre_2020_05", "post_2020_05",
    ]:
        b = eia["post_15m_conditional_hit_rates"][bk]
        if b.get("n", 0) > 0:
            print(
                f"  {bk:<28} | N={b['n']:3d} | ContHR(1h/2h/EOD/1d)={b['cont_hr_1h_pct']:4.1f}%/{b['cont_hr_2h_pct']:4.1f}%/{b['cont_hr_eod_pct']:4.1f}%/{b['cont_hr_1d_pct']:4.1f}% "
                f"| SignedRet(EOD/1d)={b['mean_signed_eod_bps']:+5.1f}/{b['mean_signed_1d_bps']:+5.1f}bp",
                flush=True,
            )

    print("\n--- 5. USO 80H BASELINE & TP1/TP2/TP3 BENCHMARK (2014..2024-06 DEV) ---", flush=True)
    for cost_lbl in ["cost_1x_5bps", "cost_2x_10bps"]:
        print(f"  [{cost_lbl}]", flush=True)
        for v_name, m in bench["variants_by_cost"][cost_lbl].items():
            print(
                f"    {v_name:<28} | Tr={m['trades']:3d} WR={m['win_rate_pct']:4.1f}% PF={m['pf']:4.2f} "
                f"NetR={m['net_r']:+6.1f} CAGR={m['cagr_pct']:+5.2f}% MeanWk={m['mean_wk_pct']:+.3f}% "
                f"Sh={m['sharpe']:+4.2f} DD={m['max_dd_pct']:4.1f}% Risk={m['avg_actual_risk_pct']:.2f}% "
                f"TP1/2/3={m['tp1_hit_rate_pct']:.0f}/{m['tp2_hit_rate_pct']:.0f}/{m['tp3_hit_rate_pct']:.0f}%",
                flush=True,
            )

    payload = {
        "firewall": {
            "holdout_sealed_from_utc": DEV_CUTOFF_UTC.isoformat(),
            "h1_dev_span": f"{h1_dev['ny_date'].iloc[0]}..{h1_dev['ny_date'].iloc[-1]}",
            "h1_dev_bars": int(len(h1_dev)),
            "m15_dev_span": f"{m15_dev['ny_date'].iloc[0]}..{m15_dev['ny_date'].iloc[-1]}",
            "m15_dev_bars": int(len(m15_dev)),
            "verified_max_h1_time_utc": h1_full_dev["time"].max().isoformat(),
            "verified_max_m15_time_utc": m15_full_dev["time"].max().isoformat(),
        },
        "overnight_vs_rth": gap_rth,
        "conditional_regimes": regimes,
        "feature_ics": ics,
        "eia_microstructure": eia,
        "uso_80h_baseline_benchmark": bench,
    }

    clean_payload = _sanitize_json(payload)
    json_text = json.dumps(clean_payload, indent=2, allow_nan=False)
    OUT_JSON.write_text(json_text, encoding="utf-8")
    print(f"\nSaved {OUT_JSON} ({len(json_text):,} bytes, allow_nan=False) in {time.time() - t0:.2f}s.", flush=True)


if __name__ == "__main__":
    main()
