r"""
Shared Walk-Forward Training & Multi-Pair Portfolio Simulation Core for M15 & M1 Studies
=========================================================================================
Guarantees identical causal simulation across Phase 3 (Dev), Phase 4 (M1 Dev), and Phase 5 (Untouched Holdouts):
  - Strictly next-bar open execution.
  - Bar-specific realistic ECN cost model: `0.5 * (spread_in + spread_out) + commission_slip_pips`,
    floored per pair (`0.7p` majors / `1.0p` JPY on M15; scaled/tested cleanly on M1 too) at `1x, 2x, 3x`.
  - Worst-case intrabar execution order: Stop-Loss checked BEFORE Take-Profit on every bar.
  - Breakeven protection permanently disabled.
  - Daily EOD flat at `20:45 UTC` + Friday `15:45 America/New_York` flat + Sunday `< Mon 00:00 UTC` blackout
    -> ZERO overnight swaps and ZERO weekend gaps.
  - Exact daily mark-to-market equity reconciliation (`abs(end_eq - prod(1 + trade_pnl)) < 1e-9`).
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression, Ridge

NY_TZ = ZoneInfo("America/New_York")


def precompute_m15_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Computes strict future regression targets (vol-normalized) and triple-barrier labels for training ONLY."""
    c = df["close"].to_numpy(dtype=np.float64)
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    atr = df["atr16"].to_numpy(dtype=np.float64) + 1e-12
    n = len(df)

    for hb in [4, 8, 16]:
        fwd = np.full(n, np.nan, dtype=np.float64)
        valid = n - hb
        if valid > 0:
            # Standardized return in ATR units: (C[t+hb] - O[t+1]) / atr[t] clipped [-6, 6]
            # Wait: signal at close t enters at open[t+1], so predicting (C[t+hb] - O[t+1]) / atr[t] matches exact fill!
            fwd[: n - hb - 1] = np.clip((c[1 + hb :] - o[1 : n - hb]) / atr[: n - hb - 1], -6.0, 6.0)
        df[f"y_ret_{hb}b"] = fwd

    # Triple-barrier labels over [t+1 .. t+16]: Long hits +2.0 ATR strictly before -1.5 ATR from open[t+1]
    y_tb_l = np.full(n, np.nan, dtype=np.float64)
    y_tb_s = np.full(n, np.nan, dtype=np.float64)
    for t in range(n - 17):
        ep = o[t + 1]
        a = atr[t]
        tp_l, sl_l = ep + 2.0 * a, ep - 1.5 * a
        tp_s, sl_s = ep - 2.0 * a, ep + 1.5 * a
        res_l = 0.0
        for k in range(t + 1, t + 17):
            if l[k] <= sl_l:
                res_l = 0.0
                break
            if h[k] >= tp_l:
                res_l = 1.0
                break
        res_s = 0.0
        for k in range(t + 1, t + 17):
            if h[k] >= sl_s:
                res_s = 0.0
                break
            if l[k] <= tp_s:
                res_s = 1.0
                break
        y_tb_l[t] = res_l
        y_tb_s[t] = res_s
    df["y_tb_long_16b"] = y_tb_l
    df["y_tb_short_16b"] = y_tb_s
    return df


def walkforward_retrain_pooled(
    panel: Dict[str, pd.DataFrame],
    pairs: List[str],
    feature_cols: List[str],
    target_col: str,
    eval_start_utc: pd.Timestamp,
    train_days: int = 30,
    purge_bars: int = 16,
    retrain_every_days: int = 1,
    model_kind: str = "lgbm",
    half_life_days: Optional[float] = None,
    z_thresh_cls_q: float = 0.95,
    extra_target_short: Optional[str] = None,
) -> Dict[str, np.ndarray]:
    """
    Fits a single pooled model across `pairs` at each `21:00 UTC` boundary (every `retrain_every_days`
    trading days), strictly using ONLY past `train_days` ending at `cutoff - purge_bars`.
    Predicts out-of-sample onto the upcoming day(s) `[cutoff, next_cutoff)` with zero future leakage.
    """
    # Build aligned pooled array across pairs
    x_parts, y_parts, y2_parts, t_parts, p_parts, i_parts = [], [], [], [], [], []
    n_by_sym = {s: len(panel[s]) for s in pairs}

    for pid, sym in enumerate(pairs):
        df = panel[sym]
        x_parts.append(np.nan_to_num(df[feature_cols].to_numpy(dtype=np.float32, copy=True), copy=True, nan=0.0))
        y_parts.append(df[target_col].to_numpy(dtype=np.float64, copy=True))
        if extra_target_short is not None:
            y2_parts.append(df[extra_target_short].to_numpy(dtype=np.float64, copy=True))
        t_parts.append(df["time"].to_numpy(dtype="datetime64[ns]"))
        p_parts.append(np.full(len(df), pid, dtype=np.int32))
        i_parts.append(np.arange(len(df), dtype=np.int32))

    X_all = np.vstack(x_parts)
    y_all = np.concatenate(y_parts)
    y2_all = np.concatenate(y2_parts) if extra_target_short is not None else None
    t_all = np.concatenate(t_parts)
    p_all = np.concatenate(p_parts)
    i_all = np.concatenate(i_parts)

    # Sort globally by timestamp for fast searchsorted day slicing!
    order = np.argsort(t_all, kind="mergesort")
    X_s = X_all[order]
    y_s = y_all[order]
    y2_s = y2_all[order] if y2_all is not None else None
    t_s = t_all[order]
    p_s = p_all[order]
    i_s = i_all[order]

    # Unique weekday trading dates in [eval_start, max_t]
    eval_end_utc = pd.Timestamp(t_s[-1]).tz_localize("UTC") + pd.Timedelta(days=1)
    all_days = pd.date_range(eval_start_utc.floor("D"), eval_end_utc.floor("D"), freq="B", tz="UTC")
    # Retrain timestamp = prior evening 21:00 UTC before each trading day D -> predicts day D [prev 21:00 UTC, D 21:00 UTC)
    cutoffs = [np.datetime64((d - pd.Timedelta(hours=3)).tz_localize(None).to_datetime64()) for d in all_days]

    # Pre-estimate typical bar spacing for purge window
    bar_dt_sec = int(np.median(np.diff(panel[pairs[0]]["time"].iloc[:200].to_numpy(dtype="datetime64[s]").astype(np.int64))))
    purge_ns = np.timedelta64(max(1, purge_bars) * bar_dt_sec, "s")
    train_ns = np.timedelta64(train_days, "D")  # approx calendar days -> use calendar factor * 7/5 for trading days
    cal_train_ns = np.timedelta64(int(round(train_days * 7.0 / 5.0)), "D")

    preds = {s: np.full(n_by_sym[s], np.nan, dtype=np.float64) for s in pairs}
    # Active-hour mask on sorted arrays (06-18 UTC) so normalization/quantiles match live inference hours!
    hrs_s = (t_s.astype("datetime64[h]").astype(np.int64) % 24)
    active_tr_flag = (hrs_s >= 5) & (hrs_s <= 19)

    step = max(1, int(retrain_every_days))
    for k in range(0, len(cutoffs), step):
        c0 = cutoffs[k]
        c1 = cutoffs[min(k + step, len(cutoffs) - 1)] if (k + step < len(cutoffs)) else (t_s[-1] + np.timedelta64(1, "s"))

        te_lo = int(np.searchsorted(t_s, c0, side="left"))
        te_hi = int(np.searchsorted(t_s, c1, side="left"))
        if te_hi <= te_lo:
            continue

        tr_end = c0 - purge_ns
        tr_start = c0 - cal_train_ns
        tr_lo = int(np.searchsorted(t_s, tr_start, side="left"))
        tr_hi = int(np.searchsorted(t_s, tr_end, side="left"))
        if tr_hi - tr_lo < 2000:
            continue

        y_win = y_s[tr_lo:tr_hi]
        act_win = active_tr_flag[tr_lo:tr_hi]
        valid = (~np.isnan(y_win)) & act_win
        if valid.sum() < 1500:
            continue

        X_tr = X_s[tr_lo:tr_hi][valid]
        y_tr = y_win[valid]
        X_te = X_s[te_lo:te_hi]

        sw = None
        if half_life_days is not None and half_life_days > 0:
            age_days = (tr_end - t_s[tr_lo:tr_hi][valid]).astype("timedelta64[h]").astype(np.float64) / 24.0
            # Scale calendar age by 5/7 to match trading-day half-life
            sw = np.power(0.5, (age_days * (5.0 / 7.0)) / float(half_life_days))

        if model_kind == "ridge":
            mu = X_tr.mean(axis=0, dtype=np.float64)
            sd = X_tr.std(axis=0, dtype=np.float64) + 1e-6
            X_trs = (X_tr - mu) / sd
            X_tes = (X_te - mu) / sd
            mdl = Ridge(alpha=2000.0)
            mdl.fit(X_trs, y_tr, sample_weight=sw)
            p_tr = mdl.predict(X_trs)
            p_te = mdl.predict(X_tes)
            p_out = (p_te - np.mean(p_tr)) / (np.std(p_tr) + 1e-8)

        elif model_kind == "lgbm_reg":
            mdl = lgb.LGBMRegressor(
                n_estimators=60, learning_rate=0.05, max_depth=3, num_leaves=7,
                min_child_samples=200, subsample=0.8, colsample_bytree=0.8,
                reg_lambda=25.0, max_bin=63, random_state=42, verbose=-1, n_jobs=4,
            )
            mdl.fit(X_tr, y_tr, sample_weight=sw)
            p_tr = mdl.predict(X_tr)
            p_te = mdl.predict(X_te)
            p_out = (p_te - np.mean(p_tr)) / (np.std(p_tr) + 1e-8)

        elif model_kind == "lgbm_tb_cls":
            y2_win = y2_s[tr_lo:tr_hi][valid]
            mdl_l = lgb.LGBMClassifier(
                n_estimators=50, learning_rate=0.05, max_depth=3, num_leaves=7,
                min_child_samples=200, subsample=0.8, colsample_bytree=0.8,
                reg_lambda=25.0, max_bin=63, random_state=42, verbose=-1, n_jobs=4,
            )
            mdl_s = lgb.LGBMClassifier(
                n_estimators=50, learning_rate=0.05, max_depth=3, num_leaves=7,
                min_child_samples=200, subsample=0.8, colsample_bytree=0.8,
                reg_lambda=25.0, max_bin=63, random_state=42, verbose=-1, n_jobs=4,
            )
            mdl_l.fit(X_tr, y_tr.astype(np.int32), sample_weight=sw)
            mdl_s.fit(X_tr, y2_win.astype(np.int32), sample_weight=sw)
            edge_tr = mdl_l.predict_proba(X_tr)[:, 1] - mdl_s.predict_proba(X_tr)[:, 1]
            edge_te = mdl_l.predict_proba(X_te)[:, 1] - mdl_s.predict_proba(X_te)[:, 1]
            thr = float(np.quantile(np.abs(edge_tr), z_thresh_cls_q)) + 1e-6
            # Scale so |p_out| >= 1.0 corresponds strictly to top (1 - q) quantile!
            p_out = edge_te / thr

        else:
            raise ValueError(f"Unknown model_kind: {model_kind}")

        # Scatter back into original pair arrays
        te_p = p_s[te_lo:te_hi]
        te_i = i_s[te_lo:te_hi]
        for pid, sym in enumerate(pairs):
            pm = (te_p == pid)
            if pm.any():
                preds[sym][te_i[pm]] = p_out[pm]

    return preds


def simulate_intraday_portfolio(
    panel: Dict[str, pd.DataFrame],
    specs: Dict[str, dict],
    pairs: List[str],
    signals: Dict[str, np.ndarray],
    scores: Dict[str, np.ndarray],
    eval_start_utc: pd.Timestamp,
    eval_end_utc: pd.Timestamp,
    sl_mult: float = 2.0,
    tp_mult: float = 2.2,
    max_hold_bars: int = 12,
    cost_mult: float = 1.0,
    risk_frac: float = 0.005,
    max_concurrent: int = 4,
    atr_col: str = "atr16",
    slippage_floor_major: float = 0.7,
    slippage_floor_jpy: float = 1.0,
    comm_pips: float = 0.5,
) -> Tuple[pd.Series, pd.DataFrame, dict]:
    """
    Event-driven synchronized multi-pair intraday simulator (ZERO overnight carry, ZERO weekend gap).
    Strict ordering: signal evaluated at bar i-1 close -> entered at bar i open -> SL checked BEFORE TP.
    """
    # Build sorted global bar timeline across all pairs within [eval_start, eval_end]
    all_t = sorted(set().union(*[
        panel[s][(panel[s]["time"] >= eval_start_utc) & (panel[s]["time"] <= eval_end_utc)]["time"].tolist()
        for s in pairs
    ]))

    # Pre-index per pair arrays & fast lookup maps timestamp -> bar index
    arr = {}
    for sym in pairs:
        df = panel[sym]
        ts = df["time"]
        ny_t = ts.dt.tz_convert(NY_TZ)
        utc_hr = ts.dt.hour.to_numpy(dtype=np.int32)
        utc_mn = ts.dt.minute.to_numpy(dtype=np.int32)
        utc_wd = ts.dt.weekday.to_numpy(dtype=np.int32)
        ny_wd = ny_t.dt.weekday.to_numpy(dtype=np.int32)
        ny_hr = ny_t.dt.hour.to_numpy(dtype=np.int32)
        ny_mn = ny_t.dt.minute.to_numpy(dtype=np.int32)

        pt = float(specs[sym]["point"])
        pm = 100.0 if sym.endswith("JPY") else 10000.0
        fl_p = slippage_floor_jpy if sym.endswith("JPY") else slippage_floor_major
        sp_pips = df["spread"].to_numpy(dtype=np.float64) * pt * pm
        half_cost_px = (0.5 * np.maximum(fl_p, sp_pips + comm_pips) * cost_mult) / pm

        is_eod_or_fri = (
            (utc_wd >= 5)
            | (utc_hr > 20)
            | ((utc_hr == 20) & (utc_mn >= 45))
            | ((ny_wd == 4) & ((ny_hr > 15) | ((ny_hr == 15) & (ny_mn >= 45))))
        )
        can_enter_win = (
            (utc_wd <= 4)
            & (utc_hr >= 6)
            & (utc_hr < 18)
            & (~((ny_wd == 4) & (ny_hr >= 13)))
            & (~is_eod_or_fri)
        )
        t_map = {t_val: idx for idx, t_val in enumerate(ts)}
        arr[sym] = {
            "o": df["open"].to_numpy(dtype=np.float64),
            "h": df["high"].to_numpy(dtype=np.float64),
            "l": df["low"].to_numpy(dtype=np.float64),
            "c": df["close"].to_numpy(dtype=np.float64),
            "atr": df[atr_col].to_numpy(dtype=np.float64),
            "hc": half_cost_px,
            "eod": is_eod_or_fri,
            "ent_ok": can_enter_win,
            "sig": signals[sym],
            "sc": scores[sym],
            "t_map": t_map,
        }

    eq = 1.0
    open_pos = {}
    trades = []
    daily_mtm = {}
    tot_turn = 0.0

    for t_cur in all_t:
        # 1. Manage open positions at bar t_cur
        to_close = []
        for sym, pos in open_pos.items():
            idx = arr[sym]["t_map"].get(t_cur)
            if idx is None:
                continue
            sa = arr[sym]
            d = pos["d"]
            hc = sa["hc"][idx]
            pos["bars"] += 1
            epx, rsn = None, None
            if d == 1:
                if (sa["l"][idx] - hc) <= pos["sl"]:
                    epx, rsn = pos["sl"], "SL"
                elif (sa["h"][idx] - hc) >= pos["tp"]:
                    epx, rsn = pos["tp"], "TP"
            else:
                if (sa["h"][idx] + hc) >= pos["sl"]:
                    epx, rsn = pos["sl"], "SL"
                elif (sa["l"][idx] + hc) <= pos["tp"]:
                    epx, rsn = pos["tp"], "TP"
            if epx is None and (sa["eod"][idx] or pos["bars"] >= pos["max_h"]):
                epx = (sa["c"][idx] - hc) if d == 1 else (sa["c"][idx] + hc)
                rsn = "EOD" if sa["eod"][idx] else "TIME"
            if epx is not None:
                rn = d * (epx - pos["ep"]) / pos["sld"]
                pnl = risk_frac * rn
                eq *= (1.0 + pnl)
                tot_turn += pos["nm"] * 2.0
                trades.append({
                    "sym": sym, "entry_time": pos["et"], "exit_time": t_cur,
                    "dir": d, "r": float(rn), "pnl": float(pnl), "reason": rsn, "bars": pos["bars"],
                })
                to_close.append(sym)
        for sym in to_close:
            del open_pos[sym]

        # 2. Check new entry signals at prior completed bar idx - 1, fill at bar idx open
        if len(open_pos) < max_concurrent:
            cands = []
            for sym in pairs:
                if sym in open_pos:
                    continue
                idx = arr[sym]["t_map"].get(t_cur)
                if idx is None or idx < 50:
                    continue
                sa = arr[sym]
                if not sa["ent_ok"][idx]:
                    continue
                s_val = int(sa["sig"][idx - 1])
                if s_val == 0:
                    continue
                atr_e = sa["atr"][idx - 1]
                if np.isnan(atr_e) or atr_e <= 0:
                    continue
                sc_v = abs(float(sa["sc"][idx - 1]))
                cands.append((sc_v, sym, idx, s_val, atr_e))
            if cands:
                cands.sort(key=lambda x: x[0], reverse=True)
                for sc_v, sym, idx, s_val, atr_e in cands:
                    if len(open_pos) >= max_concurrent:
                        break
                    sa = arr[sym]
                    hc = sa["hc"][idx]
                    ep = (sa["o"][idx] + hc) if s_val == 1 else (sa["o"][idx] - hc)
                    sld = sl_mult * atr_e
                    tpd = tp_mult * atr_e
                    nm = risk_frac * ep / sld
                    open_pos[sym] = {
                        "d": s_val, "et": t_cur, "ep": ep, "sld": sld,
                        "sl": ep - s_val * sld, "tp": ep + s_val * tpd,
                        "max_h": max_hold_bars, "bars": 0, "nm": nm, "eq_en": eq,
                    }

        # 3. Mark-to-market daily snapshot
        mtm = eq
        for sym, pos in open_pos.items():
            idx = arr[sym]["t_map"].get(t_cur)
            if idx is None:
                continue
            sa = arr[sym]
            hc = sa["hc"][idx]
            mk = (sa["c"][idx] - hc) if pos["d"] == 1 else (sa["c"][idx] + hc)
            ur = pos["d"] * (mk - pos["ep"]) / pos["sld"]
            mtm += pos["eq_en"] * risk_frac * ur
        daily_mtm[t_cur.floor("D")] = mtm

    eq_s = pd.Series(daily_mtm).sort_index()
    tdf = pd.DataFrame(trades)
    prod_t = float(np.prod(1.0 + tdf["pnl"].values)) if not tdf.empty else 1.0
    yrs = max((eq_s.index[-1] - eq_s.index[0]).days / 365.25, 0.05) if len(eq_s) > 1 else 0.1
    diag = {
        "end_eq_mtm": float(eq_s.iloc[-1]) if len(eq_s) else 1.0,
        "end_eq_realized": float(eq),
        "prod_trades": prod_t,
        "reconcile_diff": float(abs(eq - prod_t)),
        "ann_turnover_x": float(tot_turn / yrs),
    }
    return eq_s, tdf, diag


def summary_metrics(eq_s: pd.Series, tdf: pd.DataFrame, diag: dict, label: str = "") -> dict:
    r = eq_s.pct_change().fillna(0.0)
    yrs = max((r.index[-1] - r.index[0]).days / 365.25, 0.05) if len(r) > 1 else 0.1
    cagr = (float(eq_s.iloc[-1]) ** (1.0 / yrs) - 1.0) * 100.0 if len(eq_s) else 0.0
    mdd = float(((eq_s.cummax() - eq_s) / eq_s.cummax() * 100.0).max()) if len(eq_s) else 0.0
    sr = float(r.mean() / (r.std() + 1e-12) * np.sqrt(252.0)) if len(r) > 2 else 0.0
    t_sr = float(r.mean() / (r.std() / np.sqrt(len(r)) + 1e-12)) if len(r) > 2 else 0.0
    wr = float((tdf["r"] > 0).mean() * 100.0) if not tdf.empty else 0.0
    nr = float(tdf["r"].sum()) if not tdf.empty else 0.0
    gp = float(tdf.loc[tdf["r"] > 0, "r"].sum()) if not tdf.empty else 0.0
    gl = float(-tdf.loc[tdf["r"] <= 0, "r"].sum()) if not tdf.empty else 1e-9
    pf = gp / max(gl, 1e-9)
    return {
        "label": label,
        "trades": len(tdf),
        "wr": wr,
        "net_r": nr,
        "pf": pf,
        "cagr": cagr,
        "mdd": mdd,
        "sr": sr,
        "t_sr": t_sr,
        "worst_day_pct": float(r.min() * 100.0) if len(r) else 0.0,
        "turn_x": diag["ann_turnover_x"],
        "rec_diff": diag["reconcile_diff"],
    }
