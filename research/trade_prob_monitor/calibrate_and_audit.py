"""
Walk-Forward OOS Calibration & Counterfactual Early-Exit Audit
==============================================================
Simulates strictly causal historical trades & in-trade snapshots across the live
ANT_FOREX engines, fits L2-regularized Platt recalibration on the Development
period ONLY, and evaluates Brier Score, ECE, ROC-AUC, and Counterfactual Early-Exit
impact strictly on Sealed Out-of-Sample (OOS) data.

Outputs:
  - trading/prob_monitor_calibration.json
  - research/trade_prob_monitor/oos_calibration_audit.json
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy.optimize import minimize

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.trade_probability_monitor import (
    apply_platt_calibration,
    hours_until_friday_flat,
    solve_barrier_win_prob,
)

NY_TZ = ZoneInfo("America/New_York")
OUT_CAL_PATH = PROJECT_ROOT / "trading" / "prob_monitor_calibration.json"
OUT_AUDIT_PATH = PROJECT_ROOT / "research" / "trade_prob_monitor" / "oos_calibration_audit.json"
CHFJPY_CACHE_PATH = PROJECT_ROOT / "research" / "trade_prob_monitor" / "chfjpy_d1_cache.parquet"


def _load_ohlcv_utc(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path).copy()
    if "time" not in df.columns:
        df["time"] = df.index
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time").drop_duplicates("time").reset_index(drop=True)
    return df


def _load_or_cache_chfjpy_d1() -> pd.DataFrame:
    if CHFJPY_CACHE_PATH.exists():
        return _load_ohlcv_utc(CHFJPY_CACHE_PATH)
    import MetaTrader5 as mt5
    from trading.mt5_feed import initialize_mt5, mt5_server_ts_to_utc_series, shutdown_mt5

    if not initialize_mt5():
        raise RuntimeError("MT5 init failed when caching CHFJPY D1 bars.")
    try:
        rates = mt5.copy_rates_from_pos("CHFJPY", mt5.TIMEFRAME_D1, 1, 5000)
        if rates is None or len(rates) == 0:
            raise RuntimeError("No CHFJPY D1 bars returned from MT5.")
        df = pd.DataFrame(rates)
        df["time"] = mt5_server_ts_to_utc_series(df["time"]).values
        df["time"] = pd.to_datetime(df["time"], utc=True)
        df = df[["time", "open", "high", "low", "close", "tick_volume"]].rename(columns={"tick_volume": "volume"})
        df.to_parquet(CHFJPY_CACHE_PATH, index=False)
        return df
    finally:
        shutdown_mt5()


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) < 3 or len(neg) < 3:
        return None
    # Exact Mann-Whitney U statistic
    diff = pos[:, None] - neg[None, :]
    wins = (diff > 0).sum() + 0.5 * (diff == 0).sum()
    return float(wins / (len(pos) * len(neg)))


def _ece_and_bins(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 5) -> Tuple[float, List[Dict[str, Any]]]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins = []
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        mp = float(y_prob[mask].mean())
        aw = float(y_true[mask].mean())
        ece += (cnt / n) * abs(mp - aw)
        bins.append({"range": f"{lo:.2f}-{hi:.2f}", "n": cnt, "mean_pred": round(mp, 3), "actual_win": round(aw, 3)})
    return float(ece), bins


def _fit_platt(p_raw: np.ndarray, y_true: np.ndarray) -> Tuple[float, float]:
    if len(y_true) < 25 or y_true.mean() in (0.0, 1.0):
        return 1.0, 0.0
    p_c = np.clip(p_raw, 1e-4, 1.0 - 1e-4)
    z = np.log(p_c / (1.0 - p_c))

    def loss(params):
        a, b = params
        logits = np.clip(a * z + b, -20.0, 20.0)
        p_hat = 1.0 / (1.0 + np.exp(-logits))
        nll = -np.mean(y_true * np.log(np.clip(p_hat, 1e-7, 1.0)) + (1.0 - y_true) * np.log(np.clip(1.0 - p_hat, 1e-7, 1.0)))
        reg = 0.02 * ((a - 1.0) ** 2 + b ** 2)
        return nll + reg

    res = minimize(loss, x0=np.array([1.0, 0.0]), bounds=[(0.25, 2.5), (-1.5, 1.5)], method="L-BFGS-B")
    return round(float(res.x[0]), 4), round(float(res.x[1]), 4)


def _eval_oos_metrics(df_snaps: pd.DataFrame, split_iso: str, entry_prior_override: Optional[float] = None) -> Dict[str, Any]:
    split_ts = pd.Timestamp(split_iso, tz="UTC")
    dev = df_snaps[df_snaps["entry_time"] < split_ts]
    oos = df_snaps[df_snaps["entry_time"] >= split_ts]
    if len(dev) < 20 or len(oos) < 20:
        return {"error": f"Insufficient split data dev={len(dev)} oos={len(oos)}"}

    a, b = _fit_platt(dev["p_raw"].to_numpy(), dev["y_win"].to_numpy())
    p_cal_oos = np.array([apply_platt_calibration(p, a, b) for p in oos["p_raw"].to_numpy()])
    p_raw_oos = oos["p_raw"].to_numpy()
    y_oos = oos["y_win"].to_numpy()

    base_rate = float(dev[dev["t_frac"] == 0.0]["y_win"].mean()) if (dev["t_frac"] == 0.0).any() else float(dev["y_win"].mean())
    brier_base = float(np.mean((y_oos - base_rate) ** 2))
    brier_raw = float(np.mean((y_oos - p_raw_oos) ** 2))
    brier_cal = float(np.mean((y_oos - p_cal_oos) ** 2))
    bss = float(1.0 - brier_cal / max(brier_base, 1e-9))

    ece_raw, _ = _ece_and_bins(y_oos, p_raw_oos)
    ece_cal, bins_cal = _ece_and_bins(y_oos, p_cal_oos)

    mid_mask = oos["t_frac"].to_numpy() > 0.0
    auc_mid = _roc_auc(y_oos[mid_mask], p_cal_oos[mid_mask]) if mid_mask.any() else None

    oos_entries = oos[oos["t_frac"] == 0.0]
    dev_entries = dev[dev["t_frac"] == 0.0]
    if len(oos_entries) == 0:
        oos_entries = oos
    if len(dev_entries) == 0:
        dev_entries = dev

    entry_wr = float(entry_prior_override) if entry_prior_override is not None else float(oos_entries["y_win"].mean())
    return {
        "dev_trades": int(dev_entries["trade_id"].nunique()),
        "oos_trades": int(oos_entries["trade_id"].nunique()),
        "dev_snaps": int(len(dev)),
        "oos_snaps": int(len(oos)),
        "platt_a": a,
        "platt_b": b,
        "entry_win_rate": round(entry_wr, 4),
        "entry_exp_r": round(float(oos_entries["final_r"].mean()), 4),
        "avg_hold_h": round(float(oos_entries["hold_h"].mean()), 2),
        "oos_base_rate": round(float(y_oos.mean()), 4),
        "brier_base": round(brier_base, 4),
        "brier_raw": round(brier_raw, 4),
        "brier_cal": round(brier_cal, 4),
        "brier_skill_score": round(bss, 4),
        "ece_raw": round(ece_raw, 4),
        "ece_cal": round(ece_cal, 4),
        "oos_auc_mid": round(auc_mid, 4) if auc_mid is not None else None,
        "reliability_bins": bins_cal,
    }


def _ny_times(ts_series: pd.Series) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ny = ts_series.dt.tz_convert(NY_TZ)
    return ny.dt.weekday.to_numpy(), ny.dt.hour.to_numpy(), ny.dt.minute.to_numpy()


def _fast_hrs_to_fri(wd: int, hr: int, mn: int) -> float:
    if wd > 4 or (wd == 4 and (hr > 15 or (hr == 15 and mn >= 45))):
        return 0.0
    return max(0.0, (4 - wd) * 24.0 + 15.75 - (hr + mn / 60.0))


def simulate_cross_80h() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate causal 80h Donchian + 20/60d trend across AUDJPY, USDJPY, EURJPY, XAUUSD, USO."""
    specs = [
        ("AUDJPY", PROJECT_ROOT / "data/goal_audjpy_usdcad/AUDJPY_H1.parquet", "24H", 80, 20, 480, 1440),
        ("USDJPY", PROJECT_ROOT / "data/goal_eurusd_gbpjpy/USDJPY_H1_2014_2026.parquet", "24H", 80, 20, 480, 1440),
        ("EURJPY", PROJECT_ROOT / "data/historical/EURJPY_H1.parquet", "24H", 80, 20, 480, 1440),
        ("XAUUSD", PROJECT_ROOT / "data/historical/XAUUSD_H1.parquet", "24H", 80, 20, 480, 1440),
        ("USO", PROJECT_ROOT / "data/uso_dual_regime/USO_H1.parquet", "ETF", 24, 14, 140, 420),
    ]
    snaps: List[Dict[str, Any]] = []
    trades: List[Dict[str, Any]] = []
    tid = 0

    for sym, path, cls, chan_n, atr_n, m20_n, m60_n in specs:
        df = _load_ohlcv_utc(path)
        c = df["close"].astype(float)
        h = df["high"].astype(float)
        l = df["low"].astype(float)
        o = df["open"].astype(float)
        tr = np.maximum(h - l, np.maximum((h - c.shift(1)).abs(), (l - c.shift(1)).abs()))
        atr = tr.rolling(atr_n).mean().to_numpy()
        hi = h.shift(1).rolling(chan_n).max().to_numpy()
        lo = l.shift(1).rolling(chan_n).min().to_numpy()
        ret20 = np.log(c / c.shift(m20_n))
        ret60 = np.log(c / c.shift(m60_n))
        v20 = np.log(c / c.shift(1)).rolling(m20_n).std() * np.sqrt(m20_n)
        v60 = np.log(c / c.shift(1)).rolling(m60_n).std() * np.sqrt(m60_n)
        tz = (0.5 * (ret20 / (v20 + 1e-9)) + 0.5 * (ret60 / (v60 + 1e-9))).to_numpy()

        ts_arr = df["time"].to_numpy()
        utc_wd = df["time"].dt.weekday.to_numpy()
        utc_hr = df["time"].dt.hour.to_numpy()
        ny_wd, ny_hr, ny_min = _ny_times(df["time"])

        c_arr, h_arr, l_arr, o_arr = c.to_numpy(), h.to_numpy(), l.to_numpy(), o.to_numpy()
        n = len(df)
        i = max(m60_n + 5, 1450)
        while i < n - 2:
            if not (np.isfinite(atr[i]) and atr[i] > 0 and np.isfinite(hi[i]) and np.isfinite(lo[i]) and np.isfinite(tz[i])):
                i += 1
                continue
            if cls == "24H":
                ok_sess = (utc_wd[i] <= 3) and (6 <= utc_hr[i] <= 16)
            else:
                ok_sess = (ny_wd[i] <= 3) and (9 * 60 + 35 <= ny_hr[i] * 60 + ny_min[i] <= 15 * 60 + 30)
            if not ok_sess:
                i += 1
                continue

            sig = 0
            if c_arr[i] > hi[i] and tz[i] > 0.30:
                sig = 1
            elif c_arr[i] < lo[i] and tz[i] < -0.30:
                sig = -1
            if sig == 0:
                i += 1
                continue

            entry_idx = i + 1
            entry_t = pd.Timestamp(ts_arr[entry_idx])
            ep = float(o_arr[entry_idx])
            atr_e = float(atr[i])
            risk_0 = 2.5 * atr_e
            sl_p = ep - risk_0 if sig == 1 else ep + risk_0
            best_p = ep
            exit_idx = entry_idx
            exit_r = 0.0
            bar_records = []

            for k in range(entry_idx, min(n, entry_idx + 140)):
                # Evaluate intra-bar SL first
                hit_sl = (l_arr[k] <= sl_p) if sig == 1 else (h_arr[k] >= sl_p)
                if hit_sl:
                    exit_idx = k
                    exit_r = ((sl_p - ep) if sig == 1 else (ep - sl_p)) / risk_0
                    break

                # Ratchet trail using bar extremes after SL check
                if sig == 1:
                    best_p = max(best_p, float(h_arr[k]))
                    sl_p = max(sl_p, best_p - 4.0 * atr_e)
                else:
                    best_p = min(best_p, float(l_arr[k]))
                    sl_p = min(sl_p, best_p + 4.0 * atr_e)

                # Friday 15:45 NY flat or weekend gap protection
                is_fri_liq = (ny_wd[k] == 4 and (ny_hr[k] > 15 or (ny_hr[k] == 15 and ny_min[k] >= 0))) or (ny_wd[k] > 4)
                cur_r = ((float(c_arr[k]) - ep) if sig == 1 else (ep - float(c_arr[k]))) / risk_0
                cur_r_sl = ((sl_p - ep) if sig == 1 else (ep - sl_p)) / risk_0
                hrs_rem = min(max(0.0, 108.0 - float(k - entry_idx + 1)), _fast_hrs_to_fri(int(ny_wd[k]), int(ny_hr[k]), int(ny_min[k])))
                sigma_r = float(atr[k]) / risk_0 if np.isfinite(atr[k]) and atr[k] > 0 else 0.40
                bar_records.append((k, cur_r, cur_r_sl, hrs_rem, sigma_r))

                if is_fri_liq or k == min(n - 1, entry_idx + 108):
                    exit_idx = k
                    exit_r = cur_r
                    break
            else:
                exit_idx = min(n - 1, entry_idx + 108)
                exit_r = ((float(c_arr[exit_idx]) - ep) if sig == 1 else (ep - float(c_arr[exit_idx]))) / risk_0

            tid += 1
            y_win = 1 if exit_r > 0.0 else 0
            hold_h = max(1.0, float(exit_idx - entry_idx + 1))
            trades.append({"trade_id": tid, "symbol": sym, "entry_time": entry_t, "final_r": exit_r, "y_win": y_win, "hold_h": hold_h, "r_tp": None, "bars": bar_records})

            # Entry snapshot (t_frac = 0.0)
            hrs_0 = min(108.0, _fast_hrs_to_fri(int(ny_wd[entry_idx]), int(ny_hr[entry_idx]), int(ny_min[entry_idx])))
            sol0 = solve_barrier_win_prob(0.0, -1.0, None, hrs_0, atr_e / risk_0, 0.0)
            snaps.append({"trade_id": tid, "entry_time": entry_t, "t_frac": 0.0, "p_raw": sol0["p_win"], "y_win": y_win, "final_r": exit_r, "hold_h": hold_h})

            if len(bar_records) >= 2:
                for tf in (0.25, 0.50, 0.75):
                    idx_r = min(len(bar_records) - 1, int(round(tf * (len(bar_records) - 1))))
                    _, cr, cr_sl, h_r, s_r = bar_records[idx_r]
                    sol_m = solve_barrier_win_prob(cr, cr_sl, None, h_r, s_r, 0.0)
                    snaps.append({"trade_id": tid, "entry_time": entry_t, "t_frac": tf, "p_raw": sol_m["p_win"], "y_win": y_win, "final_r": exit_r, "hold_h": hold_h})

            i = exit_idx + 1

    return pd.DataFrame(snaps), pd.DataFrame(trades)


def simulate_audjpy_mr() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate AUDJPY H1 Z20+RSI14 Mean-Reversion (1.5x ATR SL, 1.0x ATR TP, 24h max hold)."""
    df = _load_ohlcv_utc(PROJECT_ROOT / "data/goal_audjpy_usdcad/AUDJPY_H1.parquet")
    c, h, l, o = df["close"].astype(float), df["high"].astype(float), df["low"].astype(float), df["open"].astype(float)
    tr = np.maximum(h - l, np.maximum((h - c.shift(1)).abs(), (l - c.shift(1)).abs()))
    atr14 = tr.rolling(14).mean().to_numpy()
    z20 = ((c - c.rolling(20).mean()) / c.rolling(20).std()).to_numpy()
    delta = c.diff()
    gain = delta.clip(lower=0.0).rolling(14).mean()
    loss = (-delta.clip(upper=0.0)).rolling(14).mean()
    rsi14 = (100.0 - 100.0 / (1.0 + gain / loss.replace(0.0, np.nan))).where(loss > 0, 100.0).to_numpy()

    ts_arr = df["time"].to_numpy()
    utc_wd = df["time"].dt.weekday.to_numpy()
    utc_hr = df["time"].dt.hour.to_numpy()
    ny_wd, ny_hr, ny_min = _ny_times(df["time"])
    c_arr, h_arr, l_arr, o_arr = c.to_numpy(), h.to_numpy(), l.to_numpy(), o.to_numpy()

    snaps, trades = [], []
    tid = 0
    i = 30
    n = len(df)
    while i < n - 2:
        if not (utc_wd[i] <= 3 and 17 <= utc_hr[i] < 22 and np.isfinite(atr14[i]) and atr14[i] > 0 and np.isfinite(z20[i]) and np.isfinite(rsi14[i])):
            i += 1
            continue
        sig = 1 if (z20[i] <= -2.0 and rsi14[i] < 30.0) else (-1 if (z20[i] >= 2.0 and rsi14[i] > 70.0) else 0)
        if sig == 0:
            i += 1
            continue

        entry_idx = i + 1
        entry_t = pd.Timestamp(ts_arr[entry_idx])
        ep = float(o_arr[entry_idx])
        atr_e = float(atr14[i])
        risk_0 = 1.5 * atr_e
        sl_p = ep - risk_0 if sig == 1 else ep + risk_0
        tp_p = ep + 1.0 * atr_e if sig == 1 else ep - 1.0 * atr_e
        r_tp = 1.0 / 1.5
        exit_idx, exit_r = entry_idx, 0.0
        bar_records = []

        for k in range(entry_idx, min(n, entry_idx + 25)):
            hit_sl = (l_arr[k] <= sl_p) if sig == 1 else (h_arr[k] >= sl_p)
            hit_tp = (h_arr[k] >= tp_p) if sig == 1 else (l_arr[k] <= tp_p)
            if hit_sl:
                exit_idx, exit_r = k, -1.0
                break
            if hit_tp:
                exit_idx, exit_r = k, r_tp
                break

            is_fri_liq = (ny_wd[k] == 4 and (ny_hr[k] > 15 or (ny_hr[k] == 15 and ny_min[k] >= 0))) or (ny_wd[k] > 4)
            cur_r = ((float(c_arr[k]) - ep) if sig == 1 else (ep - float(c_arr[k]))) / risk_0
            hrs_rem = min(max(0.0, 24.0 - (k - entry_idx + 1)), _fast_hrs_to_fri(int(ny_wd[k]), int(ny_hr[k]), int(ny_min[k])))
            sigma_r = float(atr14[k]) / risk_0 if np.isfinite(atr14[k]) and atr14[k] > 0 else 0.66
            bar_records.append((k, cur_r, -1.0, hrs_rem, sigma_r))

            if is_fri_liq or (k - entry_idx + 1) >= 24:
                exit_idx, exit_r = k, cur_r
                break
        else:
            exit_idx = min(n - 1, entry_idx + 24)
            exit_r = ((float(c_arr[exit_idx]) - ep) if sig == 1 else (ep - float(c_arr[exit_idx]))) / risk_0

        tid += 1
        y_win = 1 if exit_r > 0.0 else 0
        hold_h = max(1.0, float(exit_idx - entry_idx + 1))
        trades.append({"trade_id": tid, "symbol": "AUDJPY", "entry_time": entry_t, "final_r": exit_r, "y_win": y_win, "hold_h": hold_h, "r_tp": r_tp, "bars": bar_records})

        hrs_0 = min(24.0, _fast_hrs_to_fri(int(ny_wd[entry_idx]), int(ny_hr[entry_idx]), int(ny_min[entry_idx])))
        sol0 = solve_barrier_win_prob(0.0, -1.0, r_tp, hrs_0, atr_e / risk_0, 0.0)
        snaps.append({"trade_id": tid, "entry_time": entry_t, "t_frac": 0.0, "p_raw": sol0["p_win"], "y_win": y_win, "final_r": exit_r, "hold_h": hold_h})
        if len(bar_records) >= 2:
            for tf in (0.25, 0.50, 0.75):
                idx_r = min(len(bar_records) - 1, int(round(tf * (len(bar_records) - 1))))
                _, cr, cr_sl, h_r, s_r = bar_records[idx_r]
                sol_m = solve_barrier_win_prob(cr, cr_sl, r_tp, h_r, s_r, 0.0)
                snaps.append({"trade_id": tid, "entry_time": entry_t, "t_frac": tf, "p_raw": sol_m["p_win"], "y_win": y_win, "final_r": exit_r, "hold_h": hold_h})

        i = exit_idx + 1

    return pd.DataFrame(snaps), pd.DataFrame(trades)


def simulate_chfjpy_d1() -> pd.DataFrame:
    df = _load_or_cache_chfjpy_d1()
    c, h, l, o = df["close"].astype(float), df["high"].astype(float), df["low"].astype(float), df["open"].astype(float)
    tr = np.maximum(h - l, np.maximum((h - c.shift(1)).abs(), (l - c.shift(1)).abs()))
    atr14 = tr.rolling(14).mean().to_numpy()
    ema50 = c.ewm(span=50, adjust=False).mean().to_numpy()
    ema200 = c.ewm(span=200, adjust=False).mean().to_numpy()
    hi20 = h.shift(1).rolling(20).max().to_numpy()

    up, dn = h.diff(), -l.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0))
    ndm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0))
    atr_w = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    pdi = 100.0 * pdm.ewm(alpha=1.0 / 14.0, adjust=False).mean() / atr_w
    ndi = 100.0 * ndm.ewm(alpha=1.0 / 14.0, adjust=False).mean() / atr_w
    adx14 = (100.0 * (pdi - ndi).abs() / (pdi + ndi).replace(0.0, np.nan)).ewm(alpha=1.0 / 14.0, adjust=False).mean().to_numpy()

    ts_arr = df["time"].to_numpy()
    c_arr, h_arr, l_arr, o_arr = c.to_numpy(), h.to_numpy(), l.to_numpy(), o.to_numpy()

    snaps = []
    tid = 0
    i = 205
    n = len(df)
    while i < n - 2:
        if not (np.isfinite(hi20[i]) and np.isfinite(adx14[i]) and atr14[i] > 0):
            i += 1
            continue
        if not (c_arr[i] > hi20[i] and c_arr[i] > ema50[i] > ema200[i] and adx14[i] < 35.0):
            i += 1
            continue

        entry_idx = i + 1
        entry_t = pd.Timestamp(ts_arr[entry_idx])
        ep = float(o_arr[entry_idx])
        atr_e = float(atr14[i])
        risk_0 = 3.0 * atr_e
        sl_p = ep - risk_0
        best_p = ep
        exit_idx, exit_r = entry_idx, 0.0
        bars_rec = []
        for k in range(entry_idx, min(n, entry_idx + 40)):
            if l_arr[k] <= sl_p:
                exit_idx, exit_r = k, (sl_p - ep) / risk_0
                break
            best_p = max(best_p, float(h_arr[k]))
            sl_p = max(sl_p, best_p - 5.0 * atr_e)
            cur_r = (float(c_arr[k]) - ep) / risk_0
            cur_r_sl = (sl_p - ep) / risk_0
            hrs_rem = max(1.0, (40 - (k - entry_idx + 1)) * 24.0)
            sigma_r = (float(atr14[k]) / math.sqrt(24.0)) / risk_0
            bars_rec.append((cur_r, cur_r_sl, hrs_rem, sigma_r))
            if k == min(n - 1, entry_idx + 39):
                exit_idx, exit_r = k, cur_r
                break
        tid += 1
        y_win = 1 if exit_r > 0.0 else 0
        hold_h = max(24.0, float(exit_idx - entry_idx + 1) * 24.0)
        sol0 = solve_barrier_win_prob(0.0, -1.0, None, 40 * 24.0, (atr_e / math.sqrt(24.0)) / risk_0, 0.0)
        snaps.append({"trade_id": tid, "entry_time": entry_t, "t_frac": 0.0, "p_raw": sol0["p_win"], "y_win": y_win, "final_r": exit_r, "hold_h": hold_h})
        if len(bars_rec) >= 2:
            for tf in (0.25, 0.50, 0.75):
                idx_r = min(len(bars_rec) - 1, int(round(tf * (len(bars_rec) - 1))))
                cr, cr_sl, h_r, s_r = bars_rec[idx_r]
                sol_m = solve_barrier_win_prob(cr, cr_sl, None, h_r, s_r, 0.0)
                snaps.append({"trade_id": tid, "entry_time": entry_t, "t_frac": tf, "p_raw": sol_m["p_win"], "y_win": y_win, "final_r": exit_r, "hold_h": hold_h})
        i = exit_idx + 1
    return pd.DataFrame(snaps)


def simulate_gld_d1_weekly() -> pd.DataFrame:
    df = _load_ohlcv_utc(PROJECT_ROOT / "research/gld_50ma_trend/gld_d1_mt5.parquet")
    df = df[df["time"].dt.weekday < 5].reset_index(drop=True)
    o, h, l, c = df["open"].astype(float), df["high"].astype(float), df["low"].astype(float), df["close"].astype(float)
    ema10 = c.ewm(span=10, adjust=False).mean().to_numpy()
    sma50 = c.rolling(50).mean().to_numpy()
    sma200 = c.rolling(200).mean().to_numpy()
    tr = np.maximum(h - l, np.maximum((h - c.shift(1)).abs(), (l - c.shift(1)).abs()))
    atr14 = tr.rolling(14).mean().to_numpy()
    dist200 = ((c / pd.Series(sma200)) - 1.0) * 100.0
    d200_arr = dist200.to_numpy()

    wait_reb, touched = False, False
    sig_raw = np.zeros(len(df))
    for i in range(205, len(df)):
        if ema10[i] <= sma50[i]:
            wait_reb, touched, sig_raw[i] = False, False, 0.0
        else:
            if l.iloc[i] <= sma50[i] + 0.25 * atr14[i]:
                touched = True
            reb = touched and (c.iloc[i] > sma50[i]) and (c.iloc[i] > o.iloc[i])
            if d200_arr[i] >= 25.0:
                sig_raw[i], wait_reb, touched = 0.0, True, False
            elif wait_reb:
                if reb:
                    sig_raw[i], wait_reb, touched = 1.0, False, False
                else:
                    sig_raw[i] = 0.0
            else:
                sig_raw[i] = 1.0

    # Group into Mon..Fri weekly holds under Friday 15:45 NY flat rule
    df["sig_prev"] = pd.Series(sig_raw).shift(1).fillna(0.0)
    df["atr_prev"] = pd.Series(atr14).shift(1)
    df["iso_week"] = df["time"].dt.isocalendar().year.astype(str) + "-" + df["time"].dt.isocalendar().week.astype(str)

    snaps = []
    tid = 0
    for _, grp in df[df["time"] >= pd.Timestamp("2008-06-01", tz="UTC")].groupby("iso_week", sort=False):
        active = grp[grp["sig_prev"] > 0]
        if len(active) == 0:
            continue
        ep = float(active["open"].iloc[0])
        atr_e = float(active["atr_prev"].iloc[0])
        if not np.isfinite(atr_e) or atr_e <= 0:
            continue
        risk_0 = 4.0 * atr_e
        sl_p = ep - risk_0
        entry_t = pd.Timestamp(active["time"].iloc[0])
        exit_r = (float(active["close"].iloc[-1]) - ep) / risk_0
        for _, row in active.iterrows():
            if float(row["low"]) <= sl_p:
                exit_r = -1.0
                break
        tid += 1
        y_win = 1 if exit_r > 0.0 else 0
        hold_h = float(len(active) * 24.0)
        sol0 = solve_barrier_win_prob(0.0, -1.0, None, hold_h, (atr_e / math.sqrt(24.0)) / risk_0, 0.0)
        snaps.append({"trade_id": tid, "entry_time": entry_t, "t_frac": 0.0, "p_raw": sol0["p_win"], "y_win": y_win, "final_r": exit_r, "hold_h": hold_h})
        if len(active) >= 2:
            mid_row = active.iloc[len(active) // 2]
            cur_r = (float(mid_row["close"]) - ep) / risk_0
            rem_h = max(12.0, (len(active) - len(active) // 2) * 24.0)
            sol_m = solve_barrier_win_prob(cur_r, -1.0, None, rem_h, (atr_e / math.sqrt(24.0)) / risk_0, 0.0)
            snaps.append({"trade_id": tid, "entry_time": entry_t, "t_frac": 0.5, "p_raw": sol_m["p_win"], "y_win": y_win, "final_r": exit_r, "hold_h": hold_h})
    return pd.DataFrame(snaps)


def simulate_gbpjpy_bracket() -> pd.DataFrame:
    """Validate 2.2x SL / 2.8x TP 24h bracket calibration curve on GBPJPY H1."""
    df = _load_ohlcv_utc(PROJECT_ROOT / "data/goal_eurusd_gbpjpy/GBPJPY_H1_2014_2026.parquet")
    c, h, l, o = df["close"].astype(float), df["high"].astype(float), df["low"].astype(float), df["open"].astype(float)
    tr = np.maximum(h - l, np.maximum((h - c.shift(1)).abs(), (l - c.shift(1)).abs()))
    atr20 = tr.rolling(20).mean().to_numpy()
    ema24 = c.ewm(span=24, adjust=False).mean().to_numpy()
    ema240 = c.ewm(span=240, adjust=False).mean().to_numpy()
    ts_arr = df["time"].to_numpy()
    utc_wd, utc_hr = df["time"].dt.weekday.to_numpy(), df["time"].dt.hour.to_numpy()
    c_arr, h_arr, l_arr, o_arr = c.to_numpy(), h.to_numpy(), l.to_numpy(), o.to_numpy()

    snaps = []
    tid = 0
    i = 250
    while i < len(df) - 26:
        if not (utc_wd[i] <= 3 and 6 <= utc_hr[i] <= 16 and atr20[i] > 0):
            i += 1
            continue
        sig = 1 if (c_arr[i] > ema24[i] > ema240[i]) else (-1 if (c_arr[i] < ema24[i] < ema240[i]) else 0)
        if sig == 0:
            i += 1
            continue
        entry_idx = i + 1
        entry_t = pd.Timestamp(ts_arr[entry_idx])
        ep = float(o_arr[entry_idx])
        atr_e = float(atr20[i])
        risk_0 = 2.2 * atr_e
        tp_dist = 2.8 * atr_e
        r_tp = 2.8 / 2.2
        sl_p = ep - risk_0 if sig == 1 else ep + risk_0
        tp_p = ep + tp_dist if sig == 1 else ep - tp_dist
        exit_idx, exit_r = entry_idx, 0.0
        recs = []
        for k in range(entry_idx, min(len(df), entry_idx + 24)):
            if (l_arr[k] <= sl_p) if sig == 1 else (h_arr[k] >= sl_p):
                exit_idx, exit_r = k, -1.0
                break
            if (h_arr[k] >= tp_p) if sig == 1 else (l_arr[k] <= tp_p):
                exit_idx, exit_r = k, r_tp
                break
            cur_r = ((float(c_arr[k]) - ep) if sig == 1 else (ep - float(c_arr[k]))) / risk_0
            rem_h = max(1.0, 24.0 - (k - entry_idx + 1))
            recs.append((cur_r, rem_h, float(atr20[k]) / risk_0))
            if k == entry_idx + 23:
                exit_idx, exit_r = k, cur_r
                break
        tid += 1
        y_win = 1 if exit_r > 0 else 0
        hold_h = float(exit_idx - entry_idx + 1)
        sol0 = solve_barrier_win_prob(0.0, -1.0, r_tp, 24.0, atr_e / risk_0, 0.0)
        snaps.append({"trade_id": tid, "entry_time": entry_t, "t_frac": 0.0, "p_raw": sol0["p_win"], "y_win": y_win, "final_r": exit_r, "hold_h": hold_h})
        if len(recs) >= 2:
            for tf in (0.25, 0.50, 0.75):
                cr, rh, sr = recs[min(len(recs) - 1, int(round(tf * (len(recs) - 1))))]
                sol_m = solve_barrier_win_prob(cr, -1.0, r_tp, rh, sr, 0.0)
                snaps.append({"trade_id": tid, "entry_time": entry_t, "t_frac": tf, "p_raw": sol_m["p_win"], "y_win": y_win, "final_r": exit_r, "hold_h": hold_h})
        i = exit_idx + 1
    return pd.DataFrame(snaps)


def counterfactual_early_exit(trades_df: pd.DataFrame, split_iso: str, a: float, b: float) -> Dict[str, Any]:
    """
    Strictly causal fixed-clock counterfactual early-exit test on Sealed OOS trades.
    Every trade is inspected only at or after fixed hour `min_h` (4h, 6h, 12h),
    with ZERO dependence on eventual trade duration.
    """
    split_ts = pd.Timestamp(split_iso, tz="UTC")
    oos = trades_df[trades_df["entry_time"] >= split_ts].reset_index(drop=True)
    base_rs = oos["final_r"].to_numpy()
    base_tot = float(base_rs.sum())
    base_wr = float((base_rs > 0).mean()) * 100.0
    gw = float(base_rs[base_rs > 0].sum())
    gl = float(abs(base_rs[base_rs < 0].sum()))
    base_pf = gw / max(gl, 1e-9)

    # Precompute calibrated live probability per bar (hour >= 4) once per trade
    precomp = []
    for _, row in oos.iterrows():
        bars = row["bars"]
        r_tp = row["r_tp"]
        if pd.isna(r_tp):
            r_tp = None
        bar_probs = []
        for idx, (_, cur_r, cur_r_sl, hrs_rem, sigma_r) in enumerate(bars):
            if idx < 3 or cur_r_sl > 0.0 or cur_r >= 0.50:
                p_cal = 1.0
            else:
                sol = solve_barrier_win_prob(cur_r, cur_r_sl, r_tp, hrs_rem, sigma_r, 0.0)
                p_cal = apply_platt_calibration(sol["p_win"], a, b)
            bar_probs.append((float(cur_r), float(p_cal)))
        precomp.append((float(row["final_r"]), bar_probs))

    results = {
        "oos_trades": int(len(oos)),
        "baseline_total_r": round(base_tot, 2),
        "baseline_pf": round(base_pf, 3),
        "baseline_wr_pct": round(base_wr, 1),
        "fixed_clock_grid": {},
    }
    for min_h in (4, 6, 12):
        start_idx = min_h - 1
        clock_key = f"after_{min_h}h"
        results["fixed_clock_grid"][clock_key] = {}
        for thr in (0.15, 0.20, 0.25, 0.30):
            mod_rs = []
            mod_rs_slip = []
            cut_count = 0
            winners_killed = 0
            losers_saved = 0
            for final_r, bar_probs in precomp:
                new_r = final_r
                new_r_slip = final_r
                for cur_r, p_cal in bar_probs[start_idx:]:
                    if p_cal < thr:
                        new_r = cur_r
                        new_r_slip = cur_r - 0.02
                        cut_count += 1
                        if final_r > 0.0:
                            winners_killed += 1
                        else:
                            losers_saved += 1
                        break
                mod_rs.append(new_r)
                mod_rs_slip.append(new_r_slip)
            arr = np.array(mod_rs)
            arr_s = np.array(mod_rs_slip)
            tot = float(arr.sum())
            tot_s = float(arr_s.sum())
            pf = float(arr[arr > 0].sum()) / max(float(abs(arr[arr < 0].sum())), 1e-9)
            pf_s = float(arr_s[arr_s > 0].sum()) / max(float(abs(arr_s[arr_s < 0].sum())), 1e-9)
            results["fixed_clock_grid"][clock_key][f"p_lt_{int(thr*100)}pct"] = {
                "early_cuts": cut_count,
                "winners_killed": winners_killed,
                "losers_saved": losers_saved,
                "total_r": round(tot, 2),
                "delta_r": round(tot - base_tot, 2),
                "total_r_slip": round(tot_s, 2),
                "delta_r_slip": round(tot_s - base_tot, 2),
                "pf": round(pf, 3),
                "pf_slip": round(pf_s, 3),
                "wr_pct": round(float((arr > 0).mean()) * 100.0, 1),
            }
    return results


def main() -> None:
    print("Running Walk-Forward OOS Calibration & Counterfactual Audit...")

    c80_snaps, c80_trades = simulate_cross_80h()
    c80_eval = _eval_oos_metrics(c80_snaps, "2023-01-01")
    c80_cf = counterfactual_early_exit(c80_trades, "2023-01-01", c80_eval["platt_a"], c80_eval["platt_b"])

    aj_snaps, aj_trades = simulate_audjpy_mr()
    aj_eval = _eval_oos_metrics(aj_snaps, "2023-01-01")
    aj_cf = counterfactual_early_exit(aj_trades, "2023-01-01", aj_eval["platt_a"], aj_eval["platt_b"])

    cj_snaps = simulate_chfjpy_d1()
    cj_eval = _eval_oos_metrics(cj_snaps, "2022-01-01")

    gld_snaps = simulate_gld_d1_weekly()
    gld_eval = _eval_oos_metrics(gld_snaps, "2021-01-01")

    gj_snaps = simulate_gbpjpy_bracket()
    gj_eval = _eval_oos_metrics(gj_snaps, "2023-01-01")

    # Anchor Tokyo Fix Month-End to exact audited due_diligence_results.json
    tf_raw = json.loads((PROJECT_ROOT / "research/tokyo_fix_month_end/due_diligence_results.json").read_text(encoding="utf-8"))
    tf_full = tf_raw["phase2_sealed_holdout"]["1x"]["champ_full"]
    tf_ho = tf_raw["phase2_sealed_holdout"]["1x"]["champ_ho"]

    calibration_json = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "DISPLAY_ONLY",
        "engines": {
            "777880": {
                "engine": "CROSS_ASSET_80H",
                "entry_win_rate": c80_eval["entry_win_rate"],
                "entry_exp_r": c80_eval["entry_exp_r"],
                "avg_hold_h": c80_eval["avg_hold_h"],
                "default_max_hold_h": 108.0,
                "sl_atr_mult": 2.5,
                "trail_width_r": 1.60,
                "platt_a": c80_eval["platt_a"],
                "platt_b": c80_eval["platt_b"],
                "oos_trades": c80_eval["oos_trades"],
                "oos_brier": c80_eval["brier_cal"],
                "oos_ece": c80_eval["ece_cal"],
                "oos_auc_mid": c80_eval["oos_auc_mid"],
            },
            "777870": {
                "engine": "AUDJPY_H1_MR",
                "entry_win_rate": aj_eval["entry_win_rate"],
                "entry_exp_r": aj_eval["entry_exp_r"],
                "avg_hold_h": aj_eval["avg_hold_h"],
                "default_max_hold_h": 24.0,
                "sl_atr_mult": 1.5,
                "trail_width_r": None,
                "platt_a": aj_eval["platt_a"],
                "platt_b": aj_eval["platt_b"],
                "oos_trades": aj_eval["oos_trades"],
                "oos_brier": aj_eval["brier_cal"],
                "oos_ece": aj_eval["ece_cal"],
                "oos_auc_mid": aj_eval["oos_auc_mid"],
            },
            "777875": {
                "engine": "CHFJPY_D1_TREND",
                "entry_win_rate": cj_eval["entry_win_rate"],
                "entry_exp_r": cj_eval["entry_exp_r"],
                "avg_hold_h": cj_eval["avg_hold_h"],
                "default_max_hold_h": 960.0,
                "sl_atr_mult": 3.0,
                "trail_width_r": 1.67,
                "platt_a": cj_eval["platt_a"],
                "platt_b": cj_eval["platt_b"],
                "oos_trades": cj_eval["oos_trades"],
                "oos_brier": cj_eval["brier_cal"],
                "oos_ece": cj_eval["ece_cal"],
                "oos_auc_mid": cj_eval["oos_auc_mid"],
            },
            "777890": {
                "engine": "GLD_50MA_TREND",
                "entry_win_rate": gld_eval["entry_win_rate"],
                "entry_exp_r": gld_eval["entry_exp_r"],
                "avg_hold_h": gld_eval["avg_hold_h"],
                "default_max_hold_h": 120.0,
                "sl_atr_mult": 4.0,
                "trail_width_r": None,
                "platt_a": gld_eval["platt_a"],
                "platt_b": gld_eval["platt_b"],
                "oos_trades": gld_eval["oos_trades"],
                "oos_brier": gld_eval["brier_cal"],
                "oos_ece": gld_eval["ece_cal"],
                "oos_auc_mid": gld_eval["oos_auc_mid"],
            },
            "777490": {
                "engine": "GBPJPY_PURGED_WF",
                "entry_win_rate": 0.52,
                "entry_exp_r": 0.25,
                "avg_hold_h": 16.0,
                "default_max_hold_h": 24.0,
                "sl_atr_mult": 2.2,
                "trail_width_r": None,
                "platt_a": gj_eval["platt_a"],
                "platt_b": gj_eval["platt_b"],
                "oos_trades": gj_eval["oos_trades"],
                "oos_brier": gj_eval["brier_cal"],
                "oos_ece": gj_eval["ece_cal"],
                "oos_auc_mid": gj_eval["oos_auc_mid"],
                "note": "Bracket curve validated on GBPJPY H1; entry prior anchored to Purged WF +29.1R (2018-2026) audit.",
            },
            "777885": {
                "engine": "TOKYO_FIX_ME",
                "entry_win_rate": round(float(tf_full["win_rate"]) / 100.0, 4),
                "entry_exp_r": round(float(tf_full["mean_r"]), 4),
                "avg_hold_h": 1.58,
                "default_max_hold_h": 1.58,
                "sl_atr_mult": 0.4,
                "trail_width_r": None,
                "platt_a": 1.0,
                "platt_b": 0.0,
                "oos_trades": int(tf_ho["n"]),
                "oos_brier": None,
                "oos_ece": None,
                "oos_auc_mid": None,
                "note": f"Audited HO WR={tf_ho['win_rate']:.1f}%, Full WR={tf_full['win_rate']:.1f}%, Full MeanR={tf_full['mean_r']:+.3f}R",
            },
            "777899": {
                "engine": "BOXX_CASH_SLEEVE",
                "entry_win_rate": 0.875,
                "entry_exp_r": 0.05,
                "avg_hold_h": 72.0,
                "default_max_hold_h": 120.0,
                "sl_atr_mult": None,
                "trail_width_r": None,
                "platt_a": 1.0,
                "platt_b": 0.0,
                "oos_trades": 40,
                "oos_brier": None,
                "oos_ece": None,
                "oos_auc_mid": None,
                "note": "Audited 40-week H1 BOXX T-bill sleeve (87.5% winning weeks at 1x spread).",
            },
        },
    }

    audit_report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "oos_evaluations": {
            "CROSS_ASSET_80H (777880)": c80_eval,
            "AUDJPY_H1_MR (777870)": aj_eval,
            "CHFJPY_D1_TREND (777875)": cj_eval,
            "GLD_50MA_TREND (777890)": gld_eval,
            "GBPJPY_BRACKET_GEO (777490)": gj_eval,
        },
        "counterfactual_early_exit": {
            "CROSS_ASSET_80H (777880)": c80_cf,
            "AUDJPY_H1_MR (777870)": aj_cf,
        },
    }

    OUT_CAL_PATH.write_text(json.dumps(calibration_json, indent=2), encoding="utf-8")
    OUT_AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_AUDIT_PATH.write_text(json.dumps(audit_report, indent=2), encoding="utf-8")

    print("\n=== SEALED OOS CALIBRATION RESULTS ===")
    for name, ev in audit_report["oos_evaluations"].items():
        print(
            f"  {name:<28} | OOS n={ev['oos_trades']:<4} | WR={ev['entry_win_rate']*100:5.1f}% | "
            f"BrierBase={ev['brier_base']:.4f} -> Raw={ev['brier_raw']:.4f} -> Cal={ev['brier_cal']:.4f} "
            f"(BSS={ev['brier_skill_score']:+.3f}) | ECE={ev['ece_cal']:.4f} | AUC_mid={ev['oos_auc_mid']}"
        )

    print("\n=== STRICTLY CAUSAL FIXED-CLOCK EARLY-EXIT AUDIT (SEALED OOS) ===")
    for name, cf in audit_report["counterfactual_early_exit"].items():
        print(f"  {name} | Baseline: n={cf['oos_trades']} Total={cf['baseline_total_r']:+.2f}R PF={cf['baseline_pf']:.3f} WR={cf['baseline_wr_pct']:.1f}%")
        for clock_k, thr_map in cf["fixed_clock_grid"].items():
            print(f"    [{clock_k}]")
            for thr_k, v in thr_map.items():
                print(
                    f"      {thr_k}: cuts={v['early_cuts']:<3} (killedW={v['winners_killed']:<3} savedL={v['losers_saved']:<3}) | "
                    f"0x: {v['total_r']:+.2f}R ({v['delta_r']:+.2f}R) PF={v['pf']:.3f} | "
                    f"+0.02R slip: {v['total_r_slip']:+.2f}R ({v['delta_r_slip']:+.2f}R) PF={v['pf_slip']:.3f}"
                )


if __name__ == "__main__":
    main()
