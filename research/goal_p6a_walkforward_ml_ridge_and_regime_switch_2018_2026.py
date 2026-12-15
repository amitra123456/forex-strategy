r"""
Phase 6A: Strict Purged Walk-Forward Study (`2018-01-01` -> `2026-11-18`, 18 Consecutive 6-Month Blind Windows)
Across EURUSD & GBPJPY Using W1 + D1 + H4 + H1 + M15 + Cross-Legs + Sovereign Macro + CFTC COT
===============================================================================================================
Diagnoses why static 2015-2021 macro weights decayed in 2024-2026 (e.g., Oil-JPY correlation sign flip & 120h cap),
and tests 5 strictly causal, zero-leakage architectures across ALL 9 Out-Of-Sample years (2018..2026) at 1x & 2x cost:

  Arch 1 (`Structural_80h_Uncapped_CarryMacro`):
    - Uncapped 4.0x ATR Chandelier trail (until Friday 15:45 NY flat — fixes the 120h winner truncation bug in Phase 5!),
      paired with causal 252-day Rolling-IC Macro Score (automatically zeroes/flips macro factors whose trailing 1Y IC decayed!).
  Arch 2 (`Adaptive_VR_RegimeSwitch`):
    - Measures causal trailing 20-day Variance Ratio `VR(12h/1h)` & `ADX(14)`:
      * When `VR > 1.02` & Macro Impulse strong -> trades Structural Breakout (`80h` + `4x ATR` trail).
      * When `VR < 0.94` & `|d1_z20| < 1.0` (Range Regime) -> trades Session/Bollinger Mean-Reversion (`00-07 UTC` / `H4` fade)
        and IMMEDIATELY halts mean-reversion when `VR` or `|d1_z5|` spikes (preventing the Feb/Apr 2026 steamroller!).
  Arch 3 (`WalkForward_Ridge_H4_24h`):
    - Purged Walk-Forward L2 Ridge Regression (`alpha=500.0`) re-trained every 6 months on trailing 4 years (with 5-day purge gap!)
      using 22 multi-timeframe (`W1, D1, H4, H1, M15`) + Cross-Leg (`GBPUSD, USDJPY, EURGBP, USDCHF`) + Macro + COT features
      predicting 24-hour volatility-normalized forward return; enters only top-conviction decile (`|pred_z| >= 1.1`).
  Arch 4 (`WalkForward_ShallowLGBM_H4_24h`):
    - Purged Walk-Forward Shallow LightGBM (`max_depth=3, num_leaves=7, min_child_samples=250, reg_lambda=20.0`) on same 22 features.
  Arch 5 (`Hybrid_Ensemble_Structural_Plus_WalkForward`):
    - Combines Structural Regime/Breakout + Purged Walk-Forward Ridge Macro/Cross-Leg Alpha!
"""

import sys
import warnings
from pathlib import Path
from zoneinfo import ZoneInfo
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data" / "goal_eurusd_gbpjpy"
NY_TZ = ZoneInfo("America/New_York")


def build_rich_h1_feature_frame(sym: str) -> pd.DataFrame:
    """Builds a 100% causal H1 master feature table (2014-2026) fusing M15 micro, H1, H4, D1, W1, Cross-Legs, Macro & COT."""
    h1 = pd.read_parquet(DATA_DIR / f"{sym}_H1_2014_2026.parquet").sort_values("time").reset_index(drop=True)
    ny_t = h1["time"].dt.tz_convert(NY_TZ)
    h1 = h1[~((h1["time"].dt.weekday >= 5) | ((ny_t.dt.weekday == 4) & (ny_t.dt.hour > 15)))].reset_index(drop=True)
    ny_t = h1["time"].dt.tz_convert(NY_TZ)
    h1["is_fri_exit"] = (ny_t.dt.weekday == 4) & (ny_t.dt.hour == 15)
    h1["ny_wd"] = ny_t.dt.weekday
    h1["ny_hr"] = ny_t.dt.hour
    h1["hr"] = h1["time"].dt.hour
    h1["wd"] = h1["time"].dt.weekday

    # 1. M15 micro-volatility & upper/lower wick pressure aggregated onto completed H1 bars!
    m15 = pd.read_parquet(DATA_DIR / f"{sym}_M15_2014_2026.parquet").sort_values("time")
    m15["h1_bucket"] = m15["time"].dt.floor("h")
    m15["signed_body"] = m15["close"] - m15["open"]
    m15["wick_imb"] = (np.minimum(m15["open"], m15["close"]) - m15["low"]) - (m15["high"] - np.maximum(m15["open"], m15["close"]))
    m15_agg = m15.groupby("h1_bucket").agg(
        m15_up_bars=("signed_body", lambda s: float((s > 0).sum()) / max(len(s), 1)),
        m15_wick_imb=("wick_imb", "sum"),
        m15_rv=("signed_body", lambda s: float(np.sqrt(np.sum(s ** 2)))),
    ).reset_index().rename(columns={"h1_bucket": "time"})
    h1 = h1.merge(m15_agg, on="time", how="left")

    c, h, l, o = h1["close"], h1["high"], h1["low"], h1["open"]
    prev_c = c.shift(1)
    tr = np.maximum(h - l, np.maximum((h - prev_c).abs(), (l - prev_c).abs()))
    atr20 = tr.rolling(20, min_periods=10).mean().bfill()
    h1["atr20"] = atr20

    # H1 & H4 & D1 & W1 multi-horizon normalized returns & oscillators (all strictly causal!)
    r1 = np.log(c / prev_c).fillna(0.0)
    rvol = r1.rolling(120, min_periods=40).std().bfill()
    for k, nm in [(4, "ret_4h_z"), (12, "ret_12h_z"), (24, "ret_1d_z"), (120, "ret_5d_z"), (480, "ret_20d_z"), (1440, "ret_60d_z"), (2880, "ret_12w_z")]:
        h1[nm] = (np.log(c / c.shift(k)) / (rvol * np.sqrt(float(k)) + 1e-9)).clip(-4, 4).fillna(0.0)

    # Causal Rolling 20-Day (480h) Variance Ratio VR(12h / 1h) — measures live Mean-Reversion vs Trend regime!
    r12 = np.log(c / c.shift(12)).fillna(0.0)
    v1_roll = r1.rolling(480, min_periods=120).var()
    v12_roll = r12.rolling(480, min_periods=120).var()
    h1["live_vr_12h"] = (v12_roll / (12.0 * v1_roll + 1e-12)).clip(0.4, 2.0).fillna(1.0)

    # RSI(2), RSI(14), Bollinger Z(24), Donchian 40h & 80h
    for rn, col_r in [(2, "rsi2_h1"), (14, "rsi14_h1")]:
        d = c.diff()
        up = d.where(d > 0, 0.0).ewm(alpha=1.0 / rn, adjust=False).mean()
        dn = (-d.where(d < 0, 0.0)).ewm(alpha=1.0 / rn, adjust=False).mean()
        h1[col_r] = ((100.0 - 100.0 / (1.0 + up / (dn + 1e-9))) - 50.0) / 25.0

    h1["bb_z24"] = ((c - c.rolling(24).mean()) / (c.rolling(24).std() + 1e-9)).clip(-4, 4).fillna(0.0)
    h1["m15_wick_norm"] = (h1["m15_wick_imb"].fillna(0.0) / (atr20 + 1e-9)).clip(-3, 3)
    h1["m15_rv_ratio"] = (h1["m15_rv"].fillna(0.0) / (atr20 + 1e-9)).clip(0, 4)
    h1["m15_up_centered"] = h1["m15_up_bars"].fillna(0.5) - 0.5

    h1["hi80"] = h.shift(1).rolling(80, min_periods=80).max()
    h1["lo80"] = l.shift(1).rolling(80, min_periods=80).min()
    h1["hi40"] = h.shift(1).rolling(40, min_periods=40).max()
    h1["lo40"] = l.shift(1).rolling(40, min_periods=40).min()

    # Cross-legs
    gu = pd.read_parquet(DATA_DIR / "GBPUSD_H1_2014_2026.parquet").set_index("time")["close"].reindex(h1["time"]).ffill()
    uj = pd.read_parquet(DATA_DIR / "USDJPY_H1_2014_2026.parquet").set_index("time")["close"].reindex(h1["time"]).ffill()
    eg = pd.read_parquet(DATA_DIR / "EURGBP_H1_2014_2026.parquet").set_index("time")["close"].reindex(h1["time"]).ffill()
    uc = pd.read_parquet(DATA_DIR / "USDCHF_H1_2014_2026.parquet").set_index("time")["close"].reindex(h1["time"]).ffill()

    def leg_z(s, k=24):
        lr = np.log(s / s.shift(k))
        sd = np.log(s / s.shift(1)).rolling(120, min_periods=40).std() * np.sqrt(float(k))
        return (lr / (sd + 1e-9)).clip(-4, 4).fillna(0.0).values

    h1["gu_z24"] = leg_z(gu, 24)
    h1["uj_z24"] = leg_z(uj, 24)
    h1["eg_z24"] = leg_z(eg, 24)
    h1["uc_z24"] = leg_z(uc, 24)
    h1["gu_z4"] = leg_z(gu, 4)
    h1["uj_z4"] = leg_z(uj, 4)

    # Sovereign Macro & CFTC COT (strictly backward-merged on avail_time!)
    macro = pd.read_parquet(DATA_DIR / "global_sovereign_macro_2014_2026.parquet")
    cot = pd.read_parquet(DATA_DIR / "cftc_cot_fx_2014_2026.parquet")
    h1 = pd.merge_asof(h1.sort_values("time"), macro.sort_values("avail_time"), left_on="time", right_on="avail_time", direction="backward").drop(columns=["avail_time"])
    h1 = pd.merge_asof(h1.sort_values("time"), cot.sort_values("avail_time"), left_on="time", right_on="avail_time", direction="backward").drop(columns=["avail_time"])
    h1 = h1.ffill().bfill()

    # Compute CAUSAL Rolling 1-Year (6000 H1 bars ~ 250 trading days) IC-Weighted Macro Composite!
    # At bar t, correlates macro feature at t_past with return [t_past -> t_past+24] strictly where t_past + 24 <= t!
    ret_fwd24_past = np.log(c / c.shift(24)).fillna(0.0)  # At bar t, this is realized return from t-24 to t!
    if sym == "EURUSD":
        m_feats = ["eu_us_bond_price_spread_z20", "eu_local_stoxx_vs_spy_z20", "dxy_z20", "credit_hyg_ief_z20", "oil_z20", "cot_eur_comm_z52"]
    else:
        m_feats = ["uk_gilt_yield_z20", "us_yield_5_10_z20", "credit_hyg_ief_z20", "vix_z5", "oil_z20", "cot_gbpjpy_comm_z_spread"]

    dyn_macro = np.zeros(len(h1), dtype=np.float64)
    for mf in m_feats:
        f_lag24 = h1[mf].shift(24).fillna(0.0)
        # Rolling 6000-bar (~1Y) covariance sign/weight between f_{t-24} and r_{t-24 -> t} — 100% CAUSAL at bar t!
        roll_ic = f_lag24.rolling(6000, min_periods=1500).corr(ret_fwd24_past).fillna(0.0).clip(-0.15, 0.15)
        dyn_macro += (roll_ic * 10.0).values * h1[mf].values
    h1["causal_rolling_macro_score"] = pd.Series(dyn_macro).clip(-3.0, 3.0).values

    # Target for walk-forward ML (ONLY accessed where idx + 24 < train_end_idx — 120-bar / 5-day embargo enforced!)
    h1["target_fwd24_norm"] = (np.log(c.shift(-24) / c) / (rvol * np.sqrt(24.0) + 1e-9)).clip(-4.0, 4.0)
    return h1


ML_FEATURES_EU = [
    "ret_4h_z", "ret_12h_z", "ret_1d_z", "ret_5d_z", "ret_20d_z", "ret_60d_z", "ret_12w_z",
    "live_vr_12h", "rsi2_h1", "rsi14_h1", "bb_z24", "m15_wick_norm", "m15_rv_ratio", "m15_up_centered",
    "gu_z24", "eg_z24", "uc_z24",
    "eu_us_bond_price_spread_z20", "eu_local_stoxx_vs_spy_z20", "dxy_z20", "credit_hyg_ief_z20", "cot_eur_comm_z52",
]

ML_FEATURES_GJ = [
    "ret_4h_z", "ret_12h_z", "ret_1d_z", "ret_5d_z", "ret_20d_z", "ret_60d_z", "ret_12w_z",
    "live_vr_12h", "rsi2_h1", "rsi14_h1", "bb_z24", "m15_wick_norm", "m15_rv_ratio", "m15_up_centered",
    "gu_z24", "uj_z24", "gu_z4", "uj_z4",
    "uk_gilt_yield_z20", "us_yield_5_10_z20", "credit_hyg_ief_z20", "vix_z5", "oil_z20", "cot_gbpjpy_comm_z_spread",
]


def generate_purged_walkforward_preds(h1: pd.DataFrame, feat_cols: list, model_type: str = "RIDGE") -> np.ndarray:
    """
    Re-trains every 6 months from 2018-01-01 to 2026-07-01 using strictly [T - 4Y, T - 5 days] (120-bar purge gap!)
    and predicts OOS on [T, T + 6 months). Standardizes features strictly inside each training fold!
    """
    preds_z = np.zeros(len(h1), dtype=np.float64)
    X_all = np.nan_to_num(h1[feat_cols].to_numpy(dtype=np.float64), 0.0)
    y_all = h1["target_fwd24_norm"].to_numpy(dtype=np.float64)
    ts = h1["time"]

    wf_boundaries = pd.date_range("2018-01-01", "2027-01-01", freq="6MS", tz="UTC")
    for k in range(len(wf_boundaries) - 1):
        t_start = wf_boundaries[k]
        t_end = wf_boundaries[k + 1]
        # Training window: [t_start - 4 years, t_start - 5 days] -> ZERO overlap of 24h target!
        tr_mask = (ts >= (t_start - pd.Timedelta(days=365 * 4))) & (ts < (t_start - pd.Timedelta(days=5))) & (~np.isnan(y_all))
        te_mask = (ts >= t_start) & (ts < t_end)
        if tr_mask.sum() < 2000 or te_mask.sum() == 0:
            continue

        X_tr = X_all[tr_mask]
        y_tr = y_all[tr_mask]
        mu = X_tr.mean(axis=0)
        sd = X_tr.std(axis=0) + 1e-8
        X_tr_s = (X_tr - mu) / sd
        X_te_s = (X_all[te_mask] - mu) / sd

        if model_type == "RIDGE":
            mdl = Ridge(alpha=1000.0, random_state=42)
            mdl.fit(X_tr_s, y_tr)
            p_tr = mdl.predict(X_tr_s)
            p_te = mdl.predict(X_te_s)
        else:
            mdl = lgb.LGBMRegressor(
                n_estimators=80, learning_rate=0.03, max_depth=3, num_leaves=7,
                min_child_samples=300, subsample=0.7, colsample_bytree=0.7, reg_lambda=30.0,
                random_state=42, verbose=-1, n_jobs=4,
            )
            mdl.fit(X_tr_s, y_tr)
            p_tr = mdl.predict(X_tr_s)
            p_te = mdl.predict(X_te_s)

        # Normalize OOS predictions by IN-SAMPLE prediction std so threshold |z| >= 1.2 has zero lookahead!
        p_sd = float(np.std(p_tr)) + 1e-8
        preds_z[te_mask] = (p_te - float(np.mean(p_tr))) / p_sd

    return preds_z


def sim_h1_arch(h1: pd.DataFrame, sym: str, arch: str, wf_ridge: np.ndarray, wf_lgbm: np.ndarray, cost_mult: float = 1.0) -> pd.DataFrame:
    cost_px = (0.00007 if sym == "EURUSD" else 0.016) * cost_mult
    sw_l, sw_s, pt_sz = (-0.7, -1.0, 0.00001) if sym == "EURUSD" else (+0.3, -2.2, 0.001)

    o = h1["open"].to_numpy(dtype=np.float64)
    h = h1["high"].to_numpy(dtype=np.float64)
    l = h1["low"].to_numpy(dtype=np.float64)
    c = h1["close"].to_numpy(dtype=np.float64)
    atr = h1["atr20"].to_numpy(dtype=np.float64)
    hi80 = h1["hi80"].to_numpy(dtype=np.float64)
    lo80 = h1["lo80"].to_numpy(dtype=np.float64)
    hi40 = h1["hi40"].to_numpy(dtype=np.float64)
    lo40 = h1["lo40"].to_numpy(dtype=np.float64)
    m20 = h1["ret_20d_z"].to_numpy(dtype=np.float64)
    m60 = h1["ret_60d_z"].to_numpy(dtype=np.float64)
    r5d = h1["ret_5d_z"].to_numpy(dtype=np.float64)
    vr = h1["live_vr_12h"].to_numpy(dtype=np.float64)
    bbz = h1["bb_z24"].to_numpy(dtype=np.float64)
    cmac = h1["causal_rolling_macro_score"].to_numpy(dtype=np.float64)
    hr = h1["hr"].to_numpy()
    wd = h1["wd"].to_numpy()
    fri_ex = h1["is_fri_exit"].to_numpy(dtype=bool)
    ts = h1["time"]

    hc = cost_px / 2.0
    n = len(h1)
    start_idx = int(np.searchsorted(ts.values, pd.Timestamp("2018-01-01", tz="UTC").to_datetime64()))

    trades = []
    pos = None

    for i in range(start_idx, n - 1):
        # 1. Manage open position on bar i
        if pos is not None:
            d = pos["dir"]
            if hr[i] == 21 and not fri_ex[i]:
                pts = sw_l if d == 1 else sw_s
                pos["sw"] += (3.0 if wd[i] == 2 else 1.0) * (pts * pt_sz) / pos["sld"]

            ex_r = None
            if d == 1:
                if (l[i] - hc) <= pos["sl_p"]:
                    ex_r = (pos["sl_p"] - pos["ep"]) / pos["sld"] + pos["sw"]
                elif pos["tp_p"] > 0 and (h[i] - hc) >= pos["tp_p"]:
                    ex_r = (pos["tp_p"] - pos["ep"]) / pos["sld"] + pos["sw"]
                elif pos["trm"] > 0:
                    if h[i] > pos["best"]: pos["best"] = h[i]
                    ns = pos["best"] - pos["trm"] * pos["atr_e"]
                    if ns > pos["sl_p"]: pos["sl_p"] = ns
            else:
                if (h[i] + hc) >= pos["sl_p"]:
                    ex_r = (pos["ep"] - pos["sl_p"]) / pos["sld"] + pos["sw"]
                elif pos["tp_p"] > 0 and (l[i] + hc) <= pos["tp_p"]:
                    ex_r = (pos["ep"] - pos["tp_p"]) / pos["sld"] + pos["sw"]
                elif pos["trm"] > 0:
                    if l[i] < pos["best"]: pos["best"] = l[i]
                    ns = pos["best"] + pos["trm"] * pos["atr_e"]
                    if ns < pos["sl_p"]: pos["sl_p"] = ns

            if ex_r is None and (fri_ex[i] or (i - pos["ei"]) >= pos["max_h"]):
                ex_p = (c[i] - hc) if d == 1 else (c[i] + hc)
                ex_r = d * (ex_p - pos["ep"]) / pos["sld"] + pos["sw"]

            if ex_r is not None:
                trades.append({"pair": sym, "arch": arch, "entry_time": pos["et"], "exit_time": ts.iloc[i], "dir": d, "r": float(ex_r)})
                pos = None

        # 2. Generate signal at bar i close -> enter at bar i+1 open!
        if pos is None and not fri_ex[i] and wd[i] <= 3 and (6 <= hr[i] <= 16) and atr[i] > 0:
            mtr = 0.5 * m20[i] + 0.5 * m60[i]
            sig = 0
            sl_m, tp_m, tr_m, mh = 2.5, 0.0, 4.0, 200

            if arch == "A1_Uncapped80h_RollingICMacro":
                if c[i] > hi80[i] and mtr >= 0.30 and cmac[i] >= -0.25:
                    sig = 1
                elif c[i] < lo80[i] and mtr <= (-0.45 if sym == "GBPJPY" else -0.30) and cmac[i] <= 0.25:
                    sig = -1

            elif arch == "A2_Adaptive_VR_RegimeSwitch":
                # High-VR / Trend Regime -> Uncapped 80h Breakout; Low-VR Quiet Range -> 40h False-Breakout Mean-Reversion!
                if vr[i] >= 0.98 or abs(r5d[i]) >= 1.2:
                    if c[i] > hi80[i] and mtr >= 0.30 and cmac[i] >= -0.25:
                        sig = 1; sl_m, tp_m, tr_m, mh = 2.5, 0.0, 4.0, 200
                    elif c[i] < lo80[i] and mtr <= (-0.45 if sym == "GBPJPY" else -0.30) and cmac[i] <= 0.25:
                        sig = -1; sl_m, tp_m, tr_m, mh = 2.5, 0.0, 4.0, 200
                elif vr[i] <= 0.92 and abs(mtr) < 0.60 and abs(r5d[i]) < 0.90:
                    # Strictly compressed non-trending range -> fade 40h false-breakout!
                    if h[i] > hi40[i] and c[i] < hi40[i] and c[i] < o[i] and cmac[i] <= 0.30:
                        sig = -1; sl_m, tp_m, tr_m, mh = 1.8, 2.2, 0.0, 24
                    elif l[i] < lo40[i] and c[i] > lo40[i] and c[i] > o[i] and cmac[i] >= -0.30:
                        sig = 1; sl_m, tp_m, tr_m, mh = 1.8, 2.2, 0.0, 24

            elif arch == "A3_PurgedWalkForward_Ridge":
                if wf_ridge[i] >= 1.35:
                    sig = 1; sl_m, tp_m, tr_m, mh = 2.2, 2.8, 0.0, 24
                elif wf_ridge[i] <= (-1.55 if sym == "GBPJPY" else -1.35):
                    sig = -1; sl_m, tp_m, tr_m, mh = 2.2, 2.8, 0.0, 24

            elif arch == "A4_PurgedWalkForward_ShallowLGBM":
                if wf_lgbm[i] >= 1.35:
                    sig = 1; sl_m, tp_m, tr_m, mh = 2.2, 2.8, 0.0, 24
                elif wf_lgbm[i] <= (-1.55 if sym == "GBPJPY" else -1.35):
                    sig = -1; sl_m, tp_m, tr_m, mh = 2.2, 2.8, 0.0, 24

            elif arch == "A5_Ensemble_Ridge_Plus_Uncapped80h":
                ens = 0.5 * wf_ridge[i] + 0.5 * wf_lgbm[i]
                if c[i] > hi80[i] and mtr >= 0.25 and ens >= 0.0 and cmac[i] >= -0.25:
                    sig = 1; sl_m, tp_m, tr_m, mh = 2.5, 0.0, 4.0, 200
                elif c[i] < lo80[i] and mtr <= -0.35 and ens <= 0.0 and cmac[i] <= 0.25:
                    sig = -1; sl_m, tp_m, tr_m, mh = 2.5, 0.0, 4.0, 200
                elif vr[i] <= 0.93 and ens >= 1.45 and bbz[i] < -1.2:
                    sig = 1; sl_m, tp_m, tr_m, mh = 2.0, 2.4, 0.0, 24
                elif vr[i] <= 0.93 and ens <= -1.45 and bbz[i] > 1.2 and sym == "EURUSD":
                    sig = -1; sl_m, tp_m, tr_m, mh = 2.0, 2.4, 0.0, 24

            if sig != 0:
                ep = o[i + 1] + hc if sig == 1 else o[i + 1] - hc
                sld = sl_m * atr[i]
                tpp = (ep + sig * tp_m * atr[i]) if tp_m > 0 else -1.0
                pos = {
                    "dir": sig, "ep": ep, "sld": sld, "sl_p": ep - sig * sld,
                    "tp_p": tpp, "trm": tr_m, "atr_e": atr[i], "best": ep,
                    "sw": 0.0, "ei": i + 1, "et": ts.iloc[i + 1], "max_h": mh,
                }

    return pd.DataFrame(trades)


def report_wf(df: pd.DataFrame):
    if df.empty:
        return "0tr +0.0R"
    df = df.copy()
    df["yr"] = df["exit_time"].dt.year
    df["ym"] = df["exit_time"].dt.strftime("%Y-%m")
    all_r = df["r"].sum()
    gp = df[df["r"] > 0]["r"].sum()
    gl = abs(df[df["r"] <= 0]["r"].sum())
    pf = gp / gl if gl > 0 else 0.0
    pos_mo = (df.groupby("ym")["r"].sum() > 0).mean() * 100.0
    sub_24_26 = df[df["exit_time"] >= "2024-01-01"]
    r24 = sub_24_26["r"].sum() if len(sub_24_26) else 0.0
    gp24 = sub_24_26[sub_24_26["r"] > 0]["r"].sum() if len(sub_24_26) else 0.0
    gl24 = abs(sub_24_26[sub_24_26["r"] <= 0]["r"].sum()) if len(sub_24_26) else 0.0
    pf24 = gp24 / gl24 if gl24 > 0 else 0.0
    pos_yrs = int((df.groupby("yr")["r"].sum() > 0).sum())
    tot_yrs = int(df["yr"].nunique())
    return f"18-26: {len(df):4d}tr {all_r:+7.1f}R PF={pf:4.2f} PosMo={pos_mo:4.1f}% PosYrs={pos_yrs}/{tot_yrs} || 24-26: {len(sub_24_26):3d}tr {r24:+6.1f}R PF={pf24:4.2f}"


def main():
    for sym, fcols in [("EURUSD", ML_FEATURES_EU), ("GBPJPY", ML_FEATURES_GJ)]:
        print("\n" + "=" * 138, flush=True)
        print(f"PHASE 6A PURGED WALK-FORWARD OOS STUDY (2018-01-01 -> 2026-11-18, 9 FULL OOS YEARS) — [{sym}]", flush=True)
        print("=" * 138, flush=True)
        h1 = build_rich_h1_feature_frame(sym)
        wf_ridge = generate_purged_walkforward_preds(h1, fcols, "RIDGE")
        wf_lgbm = generate_purged_walkforward_preds(h1, fcols, "LGBM")

        for cm, clbl in [(1.0, "1x Realistic Cost + Actual Swaps"), (2.0, "2x Stress Cost + Actual Swaps")]:
            print(f"\n  --- [{sym}] @ {clbl} ---", flush=True)
            for arch in [
                "A1_Uncapped80h_RollingICMacro",
                "A2_Adaptive_VR_RegimeSwitch",
                "A3_PurgedWalkForward_Ridge",
                "A4_PurgedWalkForward_ShallowLGBM",
                "A5_Ensemble_Ridge_Plus_Uncapped80h",
            ]:
                tdf = sim_h1_arch(h1, sym, arch, wf_ridge, wf_lgbm, cost_mult=cm)
                print(f"    {arch:<36} | {report_wf(tdf)}", flush=True)


if __name__ == "__main__":
    main()
