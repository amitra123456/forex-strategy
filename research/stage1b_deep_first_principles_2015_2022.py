r"""
Stage 1B — Deep First-Principles Mechanism Exploration STRICTLY on 2015-01-01 -> 2022-12-31.
2023-2026 remains 100% unloaded and untouched.
Every single trial is counted and reported (continuing from Trial #11 in Stage 1A).

Tests 4 distinct peer-reviewed / physical market mechanisms on 2015-2022:
  M1. Slower Structural Breakout Horizons (80h / 120h = weekly channel + wider 3x H1 ATR stop + 4.5x trail)
  M2. Volatility Squeeze Expansion (Bollinger/ATR compression in bottom 20% of prior 60d + 20h breakout)
  M3. Intraday Microstructure Mean Reversion & Fixing Reversal:
      - M3a: Extreme VWAP/Bollinger Stretch Fade during Low-Trend Regimes (fade >2.2 sigma in Asian/late-London when 20d trend is flat)
      - M3b: WMR 16:00 London Fix & Tokyo Fix Post-Shock Reversal (Krohn, Mueller & Whelan 2024 J. Finance: when 4h move into 16:00 London [15:00/16:00 UTC] > 1.8x H1 ATR, fade post-fix for 4-8 hours)
      - M3c: Diurnal Session Drift (Breedon & Ranaldo 2013)
  M4. Expanding Walk-Forward ML (Refitted strictly annually on 2014..Y-1 with 1-week purge, tested on Year Y
      for Y = 2017..2022; compares Logistic Regression L2 vs Shallow Depth-3 LightGBM vs No-ML Base).
"""

import sys
import gc
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from research.stage1_self_correction_and_is_design import UNIVERSE, load_clean_h1_panel


def enrich_mechanisms_past_only(panel):
    """Computes strictly causal past-only features for M1, M2, M3, M4."""
    for sym, h1 in panel.items():
        c = h1["close"]
        h = h1["high"]
        l = h1["low"]

        # Slower 80h (~3.5d) and 120h (1 full trading week) Donchian channels (prior bars only)
        h1["donch_hi_80"] = h.shift(1).rolling(80, min_periods=80).max()
        h1["donch_lo_80"] = l.shift(1).rolling(80, min_periods=80).min()
        h1["donch_hi_120"] = h.shift(1).rolling(120, min_periods=120).max()
        h1["donch_lo_120"] = l.shift(1).rolling(120, min_periods=120).min()

        # Volatility squeeze: 24h range / atr120 percentile over past 1440 hours (60 days), past-only
        rng_24h = h.rolling(24, min_periods=24).max() - l.rolling(24, min_periods=24).min()
        norm_rng24 = rng_24h / (h1["atr120"] + 1e-12)
        # Fast causal percentile rank against rolling 720h (30d) median/quantiles
        q20_past = norm_rng24.shift(1).rolling(720, min_periods=240).quantile(0.20)
        h1["is_vol_squeeze"] = (norm_rng24.shift(1) <= q20_past).astype(np.int32)

        # Intraday Bollinger / Z-score stretch over 24h (past-only)
        ma24 = c.rolling(24, min_periods=24).mean()
        sd24 = c.rolling(24, min_periods=24).std()
        h1["z_24h"] = (c - ma24) / (sd24 + 1e-12)

        # 4-hour signed move (in H1 ATR units) for WMR London 16:00 Fix shock reversal
        h1["move_4h_atr"] = (c - c.shift(4)) / (h1["atr20"] + 1e-12)

        # Per-pair asset class flag (Metals/JPY vs G10 USD majors)
        h1["sin_hr"] = np.sin(2.0 * np.pi * h1["utc_hour"] / 24.0)
        h1["cos_hr"] = np.cos(2.0 * np.pi * h1["utc_hour"] / 24.0)
    return panel


def run_mechanism_sim(panel, cfg, cost_mult=1.0, start_utc="2015-01-01", end_utc="2023-01-01"):
    t0 = pd.Timestamp(start_utc, tz="UTC")
    t1 = pd.Timestamp(end_utc, tz="UTC")
    syms = cfg.get("syms", list(UNIVERSE.keys()))

    all_times = set()
    for sym in syms:
        df = panel[sym]
        all_times.update(df.loc[(df["time"] >= t0) & (df["time"] < t1), "time"].tolist())
    timeline = sorted(all_times)
    n_steps = len(timeline)
    time_idx = pd.Index(timeline, name="time")

    arr = {}
    for sym in syms:
        df = panel[sym]
        sub = df[(df["time"] >= t0) & (df["time"] < t1)].set_index("time").reindex(time_idx)
        arr[sym] = {
            "present": (~sub["close"].isna()).values,
            "open": sub["open"].values.astype(np.float64),
            "high": sub["high"].values.astype(np.float64),
            "low": sub["low"].values.astype(np.float64),
            "close": sub["close"].values.astype(np.float64),
            "fri_close": sub["fri_close"].values.astype(np.float64),
            "is_fri": sub["is_friday_exit_bar"].fillna(False).values.astype(bool),
            "wd": sub["utc_weekday"].fillna(-1).values.astype(np.int32),
            "hr": sub["utc_hour"].fillna(-1).values.astype(np.int32),
            "atr20": sub["atr20"].values.astype(np.float64),
            "vol_ratio": sub["vol_ratio"].values.astype(np.float64),
            "mom_5d_z": sub["mom_5d_z"].values.astype(np.float64),
            "mom_20d_z": sub["mom_20d_z"].values.astype(np.float64),
            "mom_60d_z": sub["mom_60d_z"].values.astype(np.float64),
            "donch_hi_20": sub["donch_hi_20"].values.astype(np.float64),
            "donch_lo_20": sub["donch_lo_20"].values.astype(np.float64),
            "donch_hi_40": sub["donch_hi_40"].values.astype(np.float64),
            "donch_lo_40": sub["donch_lo_40"].values.astype(np.float64),
            "donch_hi_80": sub["donch_hi_80"].values.astype(np.float64),
            "donch_lo_80": sub["donch_lo_80"].values.astype(np.float64),
            "donch_hi_120": sub["donch_hi_120"].values.astype(np.float64),
            "donch_lo_120": sub["donch_lo_120"].values.astype(np.float64),
            "is_sqz": sub["is_vol_squeeze"].fillna(0).values.astype(np.int32),
            "z_24h": sub["z_24h"].values.astype(np.float64),
            "move_4h_atr": sub["move_4h_atr"].values.astype(np.float64),
            "rsi14": sub["rsi14"].values.astype(np.float64),
            "cs_diff": sub["cs_diff"].values.astype(np.float64),
            "cvd_16h": sub["cvd_16h"].values.astype(np.float64),
        }

    mode = cfg["mode"]
    sl_atr = cfg.get("sl_atr", 2.5)
    tp_r = cfg.get("tp_r", 0.0)
    trail_atr = cfg.get("trail_atr", 4.0)
    max_hold_h = cfg.get("max_hold_h", 999)
    max_open = cfg.get("max_open", 4)
    max_per_ccy = cfg.get("max_per_ccy", 2)

    open_positions = {}
    pending_signals = []
    closed_trades = []
    equity = 1.0
    daily_eq = {}

    for i in range(n_steps):
        ts = timeline[i]
        if pending_signals:
            pending_signals.sort(key=lambda x: x[0], reverse=True)
            for prio, sym, direction, sl_dist, feat_vec in pending_signals:
                if sym in open_positions or len(open_positions) >= max_open:
                    continue
                sa = arr[sym]
                if not sa["present"][i] or sa["is_fri"][i]:
                    continue
                b_c, q_c = UNIVERSE[sym]["base"], UNIVERSE[sym]["quote"]
                ccy_load = sum(
                    1 for s_open in open_positions
                    if b_c in (UNIVERSE[s_open]["base"], UNIVERSE[s_open]["quote"])
                    or q_c in (UNIVERSE[s_open]["base"], UNIVERSE[s_open]["quote"])
                )
                if ccy_load >= max_per_ccy:
                    continue
                half_cost = (UNIVERSE[sym]["cost_1x"] * cost_mult / UNIVERSE[sym]["pip"]) / 2.0
                entry_p = sa["open"][i] + half_cost if direction == 1 else sa["open"][i] - half_cost
                if sl_dist <= 0 or np.isnan(sl_dist):
                    continue
                open_positions[sym] = {
                    "sym": sym, "dir": direction, "entry_time": ts, "entry_idx": i,
                    "entry_p": entry_p, "sl_dist": sl_dist,
                    "sl_p": entry_p - direction * sl_dist,
                    "tp_p": entry_p + direction * (sl_dist * tp_r) if tp_r > 0 else np.nan,
                    "best_p": entry_p,
                    "atr_entry": sa["atr20"][i] if not np.isnan(sa["atr20"][i]) else sl_dist / sl_atr,
                    "nights_held": 0, "equity_at_entry": equity, "feat": feat_vec,
                }
            pending_signals.clear()

        to_close = []
        for sym, pos in open_positions.items():
            sa = arr[sym]
            if not sa["present"][i]:
                continue
            half_cost = (UNIVERSE[sym]["cost_1x"] * cost_mult / UNIVERSE[sym]["pip"]) / 2.0
            d = pos["dir"]
            h_px, l_px, c_px = sa["high"][i], sa["low"][i], sa["close"][i]
            if sa["hr"][i] == 21:
                pos["nights_held"] += 1

            exit_reason, exit_p = None, None
            if d == 1:
                if (l_px - half_cost) <= pos["sl_p"]:
                    exit_reason, exit_p = "SL", pos["sl_p"]
                elif not np.isnan(pos["tp_p"]) and (h_px - half_cost) >= pos["tp_p"]:
                    exit_reason, exit_p = "TP", pos["tp_p"]
                else:
                    if h_px > pos["best_p"]:
                        pos["best_p"] = h_px
                    if trail_atr > 0:
                        ns = pos["best_p"] - trail_atr * pos["atr_entry"]
                        if ns > pos["sl_p"]:
                            pos["sl_p"] = ns
            else:
                if (h_px + half_cost) >= pos["sl_p"]:
                    exit_reason, exit_p = "SL", pos["sl_p"]
                elif not np.isnan(pos["tp_p"]) and (l_px + half_cost) <= pos["tp_p"]:
                    exit_reason, exit_p = "TP", pos["tp_p"]
                else:
                    if l_px < pos["best_p"]:
                        pos["best_p"] = l_px
                    if trail_atr > 0:
                        ns = pos["best_p"] + trail_atr * pos["atr_entry"]
                        if ns < pos["sl_p"]:
                            pos["sl_p"] = ns

            if exit_reason is None and (i - pos["entry_idx"]) >= max_hold_h:
                exit_p = (c_px - half_cost) if d == 1 else (c_px + half_cost)
                exit_reason = "TIME"

            if exit_reason is None and sa["is_fri"][i]:
                fc = sa["fri_close"][i]
                liq_mid = fc if not np.isnan(fc) else c_px
                exit_p = liq_mid - half_cost if d == 1 else liq_mid + half_cost
                exit_reason = "FRI_LIQ"

            if exit_reason is not None:
                raw_r = d * (exit_p - pos["entry_p"]) / pos["sl_dist"]
                net_r = raw_r - 0.015 * pos["nights_held"]
                equity *= (1.0 + 0.01 * net_r)
                closed_trades.append({
                    "sym": sym, "entry_time": pos["entry_time"], "exit_time": ts,
                    "dir": d, "r": net_r, "reason": exit_reason, "feat": pos["feat"],
                })
                to_close.append(sym)

        for sym in to_close:
            del open_positions[sym]

        day_key = ts.floor("D")
        mtm_eq = equity
        for sym, pos in open_positions.items():
            sa = arr[sym]
            if sa["present"][i]:
                c_px = sa["close"][i]
                half_cost = (UNIVERSE[sym]["cost_1x"] * cost_mult / UNIVERSE[sym]["pip"]) / 2.0
                ex_px = (c_px - half_cost) if pos["dir"] == 1 else (c_px + half_cost)
                mtm_eq += pos["equity_at_entry"] * 0.01 * (pos["dir"] * (ex_px - pos["entry_p"]) / pos["sl_dist"] - 0.015 * pos["nights_held"])
        daily_eq[day_key] = mtm_eq

        if i < 2:
            continue

        for sym in syms:
            if sym in open_positions:
                continue
            sa = arr[sym]
            if not sa["present"][i] or not sa["present"][i - 1]:
                continue
            wd, hr = sa["wd"][i], sa["hr"][i]
            atr = sa["atr20"][i]
            if np.isnan(atr) or atr <= 0:
                continue
            c_px = sa["close"][i]
            sig, prio = 0, 0.0
            sl_dist = sl_atr * atr

            if mode == "M1_DONCH_80":
                if wd <= 3 and 6 <= hr <= 16 and not np.isnan(sa["mom_60d_z"][i]):
                    m_tr = 0.5 * sa["mom_20d_z"][i] + 0.5 * sa["mom_60d_z"][i]
                    if c_px > sa["donch_hi_80"][i] and m_tr > 0.3:
                        sig, prio = 1, m_tr
                    elif c_px < sa["donch_lo_80"][i] and m_tr < -0.3:
                        sig, prio = -1, abs(m_tr)

            elif mode == "M1_DONCH_120":
                if wd <= 3 and 6 <= hr <= 16 and not np.isnan(sa["mom_60d_z"][i]):
                    m_tr = 0.5 * sa["mom_20d_z"][i] + 0.5 * sa["mom_60d_z"][i]
                    if c_px > sa["donch_hi_120"][i] and m_tr > 0.25:
                        sig, prio = 1, m_tr
                    elif c_px < sa["donch_lo_120"][i] and m_tr < -0.25:
                        sig, prio = -1, abs(m_tr)

            elif mode == "M1_TREND_ASSETS_ONLY":
                # Test hypothesis that JPY crosses + Gold are structural trend assets while EURUSD/USDCAD/AUDUSD mean-revert
                if wd <= 3 and 6 <= hr <= 16 and not np.isnan(sa["mom_20d_z"][i]):
                    m20 = sa["mom_20d_z"][i]
                    if c_px > sa["donch_hi_40"][i] and m20 > 0.3:
                        sig, prio = 1, m20
                    elif c_px < sa["donch_lo_40"][i] and m20 < -0.3:
                        sig, prio = -1, abs(m20)

            elif mode == "M2_VOL_SQUEEZE_BREAKOUT":
                if wd <= 3 and 6 <= hr <= 16 and sa["is_sqz"][i] == 1 and not np.isnan(sa["mom_20d_z"][i]):
                    m20 = sa["mom_20d_z"][i]
                    if c_px > sa["donch_hi_20"][i] and m20 > 0.2:
                        sig, prio = 1, m20 + 1.0
                    elif c_px < sa["donch_lo_20"][i] and m20 < -0.2:
                        sig, prio = -1, abs(m20) + 1.0

            elif mode == "M3A_ASIAN_MEAN_REV":
                # Fade >2.2 sigma stretch during quiet Asian/early-rollover hours (22:00-05:00 UTC) on range regimes
                z = sa["z_24h"][i]
                m20 = sa["mom_20d_z"][i]
                if wd <= 3 and (hr <= 5) and not np.isnan(z) and not np.isnan(m20):
                    if abs(m20) < 1.0:  # not a runaway macro trend
                        if z < -2.2 and c_px > sa["close"][i - 1]:
                            sig, prio = 1, abs(z)
                        elif z > 2.2 and c_px < sa["close"][i - 1]:
                            sig, prio = -1, abs(z)

            elif mode == "M3B_WMR_FIX_REVERSAL":
                # Krohn, Mueller & Whelan (2024 J. Finance): WMR 16:00 London Fix (15:00 UTC summer / 16:00 UTC winter)
                # When 4-hour move into fix exceeds 2.0 H1 ATR, institutional benchmark order imbalance mean-reverts post-fix
                mv = sa["move_4h_atr"][i]
                if wd <= 3 and hr in (15, 16) and not np.isnan(mv):
                    if mv > 2.2:
                        sig, prio = -1, abs(mv)
                    elif mv < -2.2:
                        sig, prio = 1, abs(mv)

            elif mode == "M3C_DIURNAL_FLOW":
                # Breedon & Ranaldo (2013): Buy EUR/GBP/AUD/XAU vs USD at 07:00 UTC London open (hold 5h), Sell at 13:00 UTC NY (hold 5h)
                if wd <= 3 and UNIVERSE[sym]["quote"] == "USD" and not np.isnan(sa["mom_20d_z"][i]):
                    m20 = sa["mom_20d_z"][i]
                    if hr == 7 and m20 > 0.0:
                        sig, prio = 1, abs(m20) + 0.1
                    elif hr == 13 and m20 < 0.0:
                        sig, prio = -1, abs(m20) + 0.1

            if sig != 0:
                feat_vec = [
                    float(sa["mom_5d_z"][i]) * sig if not np.isnan(sa["mom_5d_z"][i]) else 0.0,
                    float(sa["mom_20d_z"][i]) * sig if not np.isnan(sa["mom_20d_z"][i]) else 0.0,
                    float(sa["mom_60d_z"][i]) * sig if not np.isnan(sa["mom_60d_z"][i]) else 0.0,
                    float(sa["vol_ratio"][i]) if not np.isnan(sa["vol_ratio"][i]) else 1.0,
                    float(sa["cs_diff"][i]) * sig if not np.isnan(sa["cs_diff"][i]) else 0.0,
                    float(sa["cvd_16h"][i]) * sig if not np.isnan(sa["cvd_16h"][i]) else 0.0,
                    float(sa["rsi14"][i] - 50.0) * sig / 25.0 if not np.isnan(sa["rsi14"][i]) else 0.0,
                    1.0 if sym == "XAUUSD" else (0.5 if "JPY" in sym else 0.0),
                ]
                pending_signals.append((prio, sym, sig, sl_dist, feat_vec))

    df_tr = pd.DataFrame(closed_trades)
    eq_s = pd.Series(daily_eq).sort_index()
    if df_tr.empty or len(eq_s) < 10:
        return {"trades": 0, "wr": 0.0, "pf": 0.0, "net_r": 0.0, "r_per_mo": 0.0, "cagr": 0.0, "max_dd_pct": 0.0, "sharpe": 0.0, "pos_mo": 0.0}, df_tr

    n_years = (eq_s.index[-1] - eq_s.index[0]).days / 365.25
    n_months = n_years * 12.0
    net_r = float(df_tr["r"].sum())
    cagr = (float(eq_s.iloc[-1] / eq_s.iloc[0]) ** (1.0 / max(n_years, 0.25)) - 1.0) * 100.0
    max_dd = float(((eq_s.cummax() - eq_s) / eq_s.cummax() * 100.0).max())
    d_ret = eq_s.pct_change().dropna()
    sharpe = float(d_ret.mean() / (d_ret.std() + 1e-12) * np.sqrt(252.0))
    wins = df_tr[df_tr["r"] > 0]["r"].sum()
    losses = abs(df_tr[df_tr["r"] <= 0]["r"].sum())
    pf = float(wins / losses) if losses > 0 else 99.0
    wr = float((df_tr["r"] > 0).mean() * 100.0)
    mo_ret = eq_s.resample("ME").last().pct_change().dropna()
    pos_mo = float((mo_ret > 0).mean() * 100.0) if len(mo_ret) > 0 else 0.0
    return {
        "trades": len(df_tr), "wr": round(wr, 1), "pf": round(pf, 2),
        "net_r": round(net_r, 1), "r_per_mo": round(net_r / n_months, 2),
        "cagr": round(cagr, 2), "max_dd_pct": round(max_dd, 2),
        "sharpe": round(sharpe, 2), "pos_mo": round(pos_mo, 1),
    }, df_tr


def evaluate_walk_forward_ml_meta(df_tr, label_name):
    """
    Tests whether an expanding-window walk-forward ML Meta-Filter (2015..Y-1 -> Year Y for Y=2017..2022)
    improves expectancy over the raw structural rule on 2017-2022.
    """
    if len(df_tr) < 200:
        return
    df_tr = df_tr.sort_values("entry_time").reset_index(drop=True)
    X = np.array(df_tr["feat"].tolist(), dtype=np.float64)
    y = (df_tr["r"].values > 0.0).astype(np.int32)
    r_vals = df_tr["r"].values
    years = df_tr["entry_time"].dt.year.values

    base_r, lr_r, lgb_r = [], [], []
    for test_yr in range(2017, 2023):
        # Purge 7 days before Jan 1 of test_yr
        cutoff_tr = pd.Timestamp(f"{test_yr}-01-01", tz="UTC") - pd.Timedelta(days=7)
        tr_idx = (df_tr["exit_time"] < cutoff_tr).values
        te_idx = (years == test_yr)
        if tr_idx.sum() < 100 or te_idx.sum() < 10:
            continue

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(np.nan_to_num(X[tr_idx], 0.0))
        X_te = scaler.transform(np.nan_to_num(X[te_idx], 0.0))

        lr = LogisticRegression(C=0.2, class_weight="balanced", random_state=42)
        lr.fit(X_tr, y[tr_idx])
        p_lr = lr.predict_proba(X_te)[:, 1]

        clf = lgb.LGBMClassifier(
            n_estimators=60, max_depth=2, num_leaves=4, min_child_samples=40,
            learning_rate=0.04, reg_lambda=5.0, class_weight="balanced", random_state=42, verbose=-1
        )
        clf.fit(X_tr, y[tr_idx])
        p_lgb = clf.predict_proba(X_te)[:, 1]

        base_r.extend(r_vals[te_idx].tolist())
        lr_r.extend(r_vals[te_idx][p_lr >= 0.52].tolist())
        lgb_r.extend(r_vals[te_idx][p_lgb >= 0.52].tolist())

    def _stat(arr_r):
        a = np.array(arr_r)
        if len(a) == 0:
            return "n=0"
        gp = a[a > 0].sum()
        gl = abs(a[a <= 0].sum())
        pf = gp / gl if gl > 0 else 99.0
        return f"n={len(a):4d} | NetR={a.sum():+7.1f} | R/mo={a.sum()/72.0:+5.2f} | AvgR={a.mean():+5.3f} | PF={pf:4.2f}"

    print(f"\nWalk-Forward ML Meta-Filter Check (2017-2022, 72 months) on [{label_name}]:")
    print(f"  Unfiltered Structural Base : {_stat(base_r)}")
    print(f"  + Walk-Forward L2 Logistic : {_stat(lr_r)}")
    print(f"  + Walk-Forward Shallow LGB : {_stat(lgb_r)}")


def main():
    panel = load_clean_h1_panel(end_exclusive_utc="2023-01-01")
    panel = enrich_mechanisms_past_only(panel)

    configs = [
        {"id": "T12", "name": "M1a: 80h Donchian + 20d/60d Trend (SL 2.5, Trail 4.0)",  "mode": "M1_DONCH_80",           "sl_atr": 2.5, "trail_atr": 4.0, "tp_r": 0.0},
        {"id": "T13", "name": "M1b: 120h Weekly Breakout + Trend (SL 3.0, Trail 4.5)",  "mode": "M1_DONCH_120",          "sl_atr": 3.0, "trail_atr": 4.5, "tp_r": 0.0},
        {"id": "T14", "name": "M1c: 40h Breakout on Trend Assets (XAU + JPY Crosses)",  "mode": "M1_TREND_ASSETS_ONLY",  "sl_atr": 2.0, "trail_atr": 3.5, "tp_r": 0.0, "syms": ["XAUUSD", "USDJPY", "EURJPY", "GBPJPY"]},
        {"id": "T15", "name": "M1d: 80h Breakout on Trend Assets (XAU + JPY Crosses)",  "mode": "M1_DONCH_80",           "sl_atr": 2.5, "trail_atr": 4.0, "tp_r": 0.0, "syms": ["XAUUSD", "USDJPY", "EURJPY", "GBPJPY"]},
        {"id": "T16", "name": "M2a: 60d Vol-Squeeze (<20th pct) + 20h Breakout",        "mode": "M2_VOL_SQUEEZE_BREAKOUT","sl_atr": 1.8, "trail_atr": 3.5, "tp_r": 0.0},
        {"id": "T17", "name": "M3a: Asian Session 2.2-Sigma Mean Reversion (TP 1.5R)",  "mode": "M3A_ASIAN_MEAN_REV",    "sl_atr": 1.8, "trail_atr": 0.0, "tp_r": 1.5, "max_hold_h": 12, "syms": ["EURUSD", "GBPUSD", "AUDUSD", "USDCAD"]},
        {"id": "T18", "name": "M3b: WMR 16:00 London Fix Shock Reversal (Hold 6h)",     "mode": "M3B_WMR_FIX_REVERSAL",  "sl_atr": 1.8, "trail_atr": 0.0, "tp_r": 2.0, "max_hold_h": 6},
        {"id": "T19", "name": "M3c: Breedon-Ranaldo Diurnal Session Drift (Hold 5h)",   "mode": "M3C_DIURNAL_FLOW",      "sl_atr": 1.8, "trail_atr": 0.0, "tp_r": 2.0, "max_hold_h": 5},
    ]

    print("=" * 118)
    print("STAGE 1B: MECHANISM EXPLORATION ON 2015-2022 DEV SET (Trials #12-#19; 2023-2026 UNTOUCHED)")
    print("=" * 118)
    print(f"{'ID':<4} | {'MECHANISM':<52} | {'TRADES':>6} | {'WR%':>5} | {'PF':>5} | {'NET R':>8} | {'R/MO':>6} | {'CAGR%':>7} | {'MAXDD%':>6} | {'SHARPE':>6} | {'+MO%':>5}")
    print("-" * 118)

    best_trades = None
    best_name = ""
    best_sharpe = -99.0

    for c in configs:
        res, df_tr = run_mechanism_sim(panel, c, cost_mult=1.0, start_utc="2015-01-01", end_utc="2023-01-01")
        print(
            f"{c['id']:<4} | {c['name']:<52} | {res['trades']:6d} | {res['wr']:5.1f} | {res['pf']:5.2f} | "
            f"{res['net_r']:+8.1f} | {res['r_per_mo']:+6.2f} | {res['cagr']:+7.2f} | "
            f"{res['max_dd_pct']:6.2f} | {res['sharpe']:6.2f} | {res['pos_mo']:5.1f}"
        )
        if res["sharpe"] > best_sharpe and res["trades"] >= 200:
            best_sharpe = res["sharpe"]
            best_trades = df_tr
            best_name = c["name"]

    # Also print per-symbol breakdown on M1b (120h Weekly Breakout across all 8 pairs) in 2015-2022
    _, df_m1b = run_mechanism_sim(panel, configs[1], cost_mult=1.0, start_utc="2015-01-01", end_utc="2023-01-01")
    print("\nPer-Symbol Breakdown on M1b (120h Weekly Breakout, 2015-2022 Dev Set):")
    for sym, grp in df_m1b.groupby("sym"):
        gp = grp[grp["r"] > 0]["r"].sum()
        gl = abs(grp[grp["r"] <= 0]["r"].sum())
        pf = gp / gl if gl > 0 else 99.0
        print(f"  {sym:<8}: n={len(grp):4d} | WR={(grp['r']>0).mean()*100:5.1f}% | PF={pf:4.2f} | NetR={grp['r'].sum():+7.1f}")

    if best_trades is not None:
        evaluate_walk_forward_ml_meta(best_trades, best_name)


if __name__ == "__main__":
    main()
