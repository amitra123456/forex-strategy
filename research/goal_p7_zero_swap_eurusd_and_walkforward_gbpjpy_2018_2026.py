r"""
Phase 7: Pair-Specific Zero-Swap Intraday EURUSD + Purged Walk-Forward Non-Linear GBPJPY Audit
Across ALL 9 Out-Of-Sample Years (`2018-01-01` -> `2026-11-18`, 107 Consecutive Months, Purged 5-Day Gap)
=========================================================================================================
Tests the exact pair-specific structural insight discovered in Phases 2-6:
  1. Why EURUSD lost overnight in Phase 6A:
     - EURUSD has NEGATIVE broker swap on BOTH Long (-0.7 pts) and Short (-1.0 pts, 3x Wed),
       AND H1 Variance Ratio drops from `0.999` at `4h` to `0.940` at `24h` (overnight mean-reversion!).
     - Solution (`EURUSD Zero-Swap Session Engine`):
       * Sub-Engine A (`EU_WF_Intraday8h`): Purged Walk-Forward Shallow LightGBM (`W1+D1+H4+H1+M15+CrossLegs+US-EU Bonds+COT`)
         trained strictly on [T-4Y, T-5d] predicting `8-hour` London/NY return (`07:00-12:00 UTC` entry -> flat <= `20:00 UTC`, ZERO SWAP!).
       * Sub-Engine B (`EU_VolClimax_M15`): Tick-Volume Climax (`>2.5x avg vol`) + Bollinger `>2.3 SD` + `>40%` Wick Rejection
         (`07:00-16:00 UTC` -> flat <= `20:00 UTC`, ZERO SWAP — validated on M5 in Phase 6B, now tested across full 2018-2026 M15!).
       * Sub-Engine C (`EU_AsianCounterNY`): `01:00->08:00 UTC` Zero-Swap Reversion when NY moved `>0.45x Daily ATR` against rolling macro.

  2. Why GBPJPY thrived in Phase 6A (`A4_PurgedWalkForward_ShallowLGBM`: `60.6%` Positive Months, `6/9` Positive Years, `+23.9R` 2024-26):
     - GBPJPY has POSITIVE Long swap (`+0.3` pts) vs punitive Short swap (`-2.2` pts) and non-linear Carry vs VIX-Crash regimes (`VR_D1 = 1.079`).
     - Tests `GJ_WF_24h` (`A4` Purged Walk-Forward Shallow LGBM) + `GJ_VIX_Unwind` (`VIX/Credit` crash short) with asymmetric short hurdle
       so `-2.2` short swap is only paid on high-conviction VIX/dual-leg unwinds!

Evaluated across `1x`, `2x`, and `3x` realistic broker cost across:
  - Full 9-Year Purged Walk-Forward OOS (`2018-01` -> `2026-11`, 107 months)
  - Recent 3-Year Window (`2024-01` -> `2026-11`, 35 months)
  - Year-by-year table (`2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026`) & Month-by-month consistency!
"""

import sys
import warnings
from pathlib import Path
from zoneinfo import ZoneInfo
import lightgbm as lgb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.goal_p6a_walkforward_ml_ridge_and_regime_switch_2018_2026 import (
    DATA_DIR,
    ML_FEATURES_EU,
    ML_FEATURES_GJ,
    NY_TZ,
    build_rich_h1_feature_frame,
)


def fit_purged_wf_lgbm_custom_horizon(h1: pd.DataFrame, feat_cols: list, fwd_hours: int = 8, london_only_train: bool = False) -> np.ndarray:
    """
    Purged 6-month walk-forward Shallow LightGBM (`2018-01` -> `2026-11`) with 5-day embargo gap!
    """
    c = h1["close"]
    r1 = np.log(c / c.shift(1)).fillna(0.0)
    rvol = r1.rolling(120, min_periods=40).std().bfill()
    y_all = ((np.log(c.shift(-fwd_hours) / c) / (rvol * np.sqrt(float(fwd_hours)) + 1e-9)).clip(-4.0, 4.0)).to_numpy(dtype=np.float64)

    X_all = np.nan_to_num(h1[feat_cols].to_numpy(dtype=np.float64), 0.0)
    ts = h1["time"]
    hrs = h1["hr"].to_numpy()
    preds_z = np.zeros(len(h1), dtype=np.float64)

    wf_bounds = pd.date_range("2018-01-01", "2027-01-01", freq="6MS", tz="UTC")
    for k in range(len(wf_bounds) - 1):
        t0, t1 = wf_bounds[k], wf_bounds[k + 1]
        tr_m = (ts >= (t0 - pd.Timedelta(days=365 * 4))) & (ts < (t0 - pd.Timedelta(days=5))) & (~np.isnan(y_all))
        if london_only_train:
            tr_m = tr_m & (hrs >= 6) & (hrs <= 13)
        te_m = (ts >= t0) & (ts < t1)
        if tr_m.sum() < 1000 or te_m.sum() == 0:
            continue

        X_tr, y_tr = X_all[tr_m], y_all[tr_m]
        mu = X_tr.mean(axis=0)
        sd = X_tr.std(axis=0) + 1e-8
        mdl = lgb.LGBMRegressor(
            n_estimators=80, learning_rate=0.03, max_depth=3, num_leaves=7,
            min_child_samples=250 if not london_only_train else 120,
            subsample=0.7, colsample_bytree=0.7, reg_lambda=30.0,
            random_state=42, verbose=-1, n_jobs=4,
        )
        mdl.fit((X_tr - mu) / sd, y_tr)
        p_tr = mdl.predict((X_tr - mu) / sd)
        p_te = mdl.predict((X_all[te_m] - mu) / sd)
        preds_z[te_m] = (p_te - float(np.mean(p_tr))) / (float(np.std(p_tr)) + 1e-8)

    return preds_z


def generate_eurusd_m15_vol_climax_trades(cost_mult: float = 1.0) -> list:
    """
    Tests M15 Tick-Volume Climax Wick Exhaustion (`vol > 2.5x 24-bar avg` + `>2.3 SD` BB32 + `>40%` rejection wick,
    `07:00-16:00 UTC`, flattened <= `20:00 UTC` so ZERO overnight rollover swap!) across full 2018-2026!
    """
    m15 = pd.read_parquet(DATA_DIR / "EURUSD_M15_2014_2026.parquet").sort_values("time").reset_index(drop=True)
    m15 = m15[m15["time"] >= "2017-10-01"].reset_index(drop=True)
    ny_t = m15["time"].dt.tz_convert(NY_TZ)
    wd = m15["time"].dt.weekday
    m15 = m15[~((wd >= 5) | ((ny_t.dt.weekday == 4) & (ny_t.dt.hour > 15)) | ((ny_t.dt.weekday == 4) & (ny_t.dt.hour == 15) & (ny_t.dt.minute >= 45)))].reset_index(drop=True)
    ny_t = m15["time"].dt.tz_convert(NY_TZ)
    fri_ex = ((ny_t.dt.weekday == 4) & (ny_t.dt.hour == 15) & (ny_t.dt.minute >= 30)).to_numpy()

    o, h, l, c, v = m15["open"].values, m15["high"].values, m15["low"].values, m15["close"].values, m15["volume"].values
    ts = m15["time"]
    hr = ts.dt.hour.values

    tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
    atr = pd.Series(tr).rolling(20).mean().bfill().values
    vol_r = v / (pd.Series(v).rolling(24).mean().bfill().values + 1e-6)
    ma32 = pd.Series(c).rolling(32).mean().bfill().values
    sd32 = pd.Series(c).rolling(32).std().bfill().values
    bbz = (c - ma32) / (sd32 + 1e-9)
    rng = np.maximum(h - l, 1e-9)
    uw = (h - np.maximum(o, c)) / rng
    lw = (np.minimum(o, c) - l) / rng

    cost_px = 0.00007 * cost_mult
    hc = cost_px / 2.0
    n = len(m15)
    start_i = int(np.searchsorted(ts.values, pd.Timestamp("2018-01-01", tz="UTC").to_datetime64()))

    trades = []
    nxt = start_i
    for i in range(start_i, n - 2):
        if i < nxt or fri_ex[i] or not (7 <= hr[i] <= 16):
            continue
        sig = 0
        if vol_r[i] > 2.5 and bbz[i] < -2.3 and lw[i] > 0.40 and atr[i] >= 0.0006:
            sig = 1
        elif vol_r[i] > 2.5 and bbz[i] > 2.3 and uw[i] > 0.40 and atr[i] >= 0.0006:
            sig = -1
        if sig == 0:
            continue

        ep = o[i + 1] + hc if sig == 1 else o[i + 1] - hc
        sld = max(2.0 * atr[i], 0.0012)  # Min 12p stop so 0.7p-1.4p spread is <= 6-11% of 1R!
        tpd = 2.4 * atr[i]
        tpd = max(tpd, 1.15 * sld)
        rv = None
        ex_i = min(n - 1, i + 20)
        for k in range(i + 1, min(n, i + 21)):
            # Flatten strictly at 20:00 UTC (zero overnight rollover swap!) or Friday 15:30 NY
            if fri_ex[k] or hr[k] >= 20:
                ex_p = (c[k] - hc) if sig == 1 else (c[k] + hc)
                rv = sig * (ex_p - ep) / sld; ex_i = k; break
            if sig == 1:
                if (l[k] - hc) <= ep - sld: rv = -1.0; ex_i = k; break
                if (h[k] - hc) >= ep + tpd: rv = tpd / sld; ex_i = k; break
            else:
                if (h[k] + hc) >= ep + sld: rv = -1.0; ex_i = k; break
                if (l[k] + hc) <= ep - tpd: rv = tpd / sld; ex_i = k; break
        if rv is None:
            ex_p = (c[ex_i] - hc) if sig == 1 else (c[ex_i] + hc)
            rv = sig * (ex_p - ep) / sld
        trades.append({"pair": "EURUSD", "sleeve": "EU_VolClimax_M15_ZeroSwap", "entry_time": ts.iloc[i + 1], "exit_time": ts.iloc[ex_i], "dir": sig, "r": float(rv), "prio": 2})
        nxt = ex_i + 1
    return trades


def sim_eurusd_zero_swap_h1_sleeves(eu_h1: pd.DataFrame, wf_8h_z: np.ndarray, cost_mult: float = 1.0):
    cost_px = 0.00007 * cost_mult
    hc = cost_px / 2.0
    o, h, l, c = eu_h1["open"].values, eu_h1["high"].values, eu_h1["low"].values, eu_h1["close"].values
    atr = eu_h1["atr20"].values
    hr = eu_h1["hr"].values
    wd = eu_h1["wd"].values
    fri_ex = eu_h1["is_fri_exit"].values
    cmac = eu_h1["causal_rolling_macro_score"].values
    ny_mv11 = pd.Series(c).diff(11).fillna(0.0).values
    ts = eu_h1["time"]
    start_i = int(np.searchsorted(ts.values, pd.Timestamp("2018-01-01", tz="UTC").to_datetime64()))
    n = len(eu_h1)

    wf_trades, asian_trades = [], []

    # Sleeve 1: Purged Walk-Forward 8h London/NY Intraday LGBM (07-12 UTC -> flat <= 20:00 UTC, ZERO SWAP!)
    nxt = start_i
    for i in range(start_i, n - 2):
        if i < nxt or fri_ex[i] or not (7 <= hr[i] <= 12):
            continue
        sig = 1 if wf_8h_z[i] >= 1.35 else (-1 if wf_8h_z[i] <= -1.35 else 0)
        if sig == 0:
            continue
        ep = o[i + 1] + hc if sig == 1 else o[i + 1] - hc
        sld = max(1.8 * atr[i], 0.0015)
        tpd = 2.2 * atr[i]
        rv = None; ex_i = min(n - 1, i + 9)
        for k in range(i + 1, min(n, i + 10)):
            if fri_ex[k] or hr[k] >= 20:
                ex_p = (c[k] - hc) if sig == 1 else (c[k] + hc)
                rv = sig * (ex_p - ep) / sld; ex_i = k; break
            if sig == 1:
                if (l[k] - hc) <= ep - sld: rv = -1.0; ex_i = k; break
                if (h[k] - hc) >= ep + tpd: rv = tpd / sld; ex_i = k; break
            else:
                if (h[k] + hc) >= ep + sld: rv = -1.0; ex_i = k; break
                if (l[k] + hc) <= ep - tpd: rv = tpd / sld; ex_i = k; break
        if rv is None:
            ex_p = (c[ex_i] - hc) if sig == 1 else (c[ex_i] + hc)
            rv = sig * (ex_p - ep) / sld
        wf_trades.append({"pair": "EURUSD", "sleeve": "EU_WF_Intraday8h_ZeroSwap", "entry_time": ts.iloc[i + 1], "exit_time": ts.iloc[ex_i], "dir": sig, "r": float(rv), "prio": 3})
        nxt = ex_i + 1

    # Sleeve 2: Asian Counter-NY Reversion (00:00 UTC -> 01:00-08:00 UTC, ZERO SWAP, using Causal Rolling Macro!)
    nxt = start_i
    for i in range(start_i, n - 2):
        if i < nxt or hr[i] != 0 or wd[i] > 4:
            continue
        sig = 0
        if cmac[i] >= 0.20 and ny_mv11[i] <= -2.2 * atr[i]:
            sig = 1
        elif cmac[i] <= -0.20 and ny_mv11[i] >= 2.2 * atr[i]:
            sig = -1
        if sig == 0:
            continue
        ep = o[i + 1] + hc if sig == 1 else o[i + 1] - hc
        sld = max(1.8 * atr[i], 0.0014)
        tpd = 1.8 * atr[i]
        rv = None; ex_i = min(n - 1, i + 7)
        for k in range(i + 1, min(n, i + 8)):
            if sig == 1:
                if (l[k] - hc) <= ep - sld: rv = -1.0; ex_i = k; break
                if (h[k] - hc) >= ep + tpd: rv = tpd / sld; ex_i = k; break
            else:
                if (h[k] + hc) >= ep + sld: rv = -1.0; ex_i = k; break
                if (l[k] + hc) <= ep - tpd: rv = tpd / sld; ex_i = k; break
        if rv is None:
            ex_p = (c[ex_i] - hc) if sig == 1 else (c[ex_i] + hc)
            rv = sig * (ex_p - ep) / sld
        asian_trades.append({"pair": "EURUSD", "sleeve": "EU_AsianCounterNY_ZeroSwap", "entry_time": ts.iloc[i + 1], "exit_time": ts.iloc[ex_i], "dir": sig, "r": float(rv), "prio": 1})
        nxt = ex_i + 1

    return wf_trades, asian_trades


def sim_gbpjpy_wf_plus_vix_unwind(gj_h1: pd.DataFrame, wf_24h_z: np.ndarray, cost_mult: float = 1.0):
    cost_px = 0.016 * cost_mult
    hc = cost_px / 2.0
    o, h, l, c = gj_h1["open"].values, gj_h1["high"].values, gj_h1["low"].values, gj_h1["close"].values
    atr = gj_h1["atr20"].values
    hr = gj_h1["hr"].values
    wd = gj_h1["wd"].values
    fri_ex = gj_h1["is_fri_exit"].values
    vx5 = gj_h1["vix_z5"].values
    cr5 = gj_h1["credit_hyg_ief_z5"].values
    gu4 = gj_h1["gu_z4"].values
    uj4 = gj_h1["uj_z4"].values
    lo24 = pd.Series(l).shift(1).rolling(24).min().bfill().values
    ts = gj_h1["time"]
    start_i = int(np.searchsorted(ts.values, pd.Timestamp("2018-01-01", tz="UTC").to_datetime64()))
    n = len(gj_h1)

    trades = []
    pos = None
    for i in range(start_i, n - 2):
        if pos is not None:
            d = pos["dir"]
            if hr[i] == 21 and not fri_ex[i]:
                pts = +0.30 if d == 1 else -2.20
                pos["sw"] += (3.0 if wd[i] == 2 else 1.0) * (pts * 0.001) / pos["sld"]
            ex_r = None
            if d == 1:
                if (l[i] - hc) <= pos["sl_p"]: ex_r = -1.0 + pos["sw"]
                elif (h[i] - hc) >= pos["tp_p"]: ex_r = (pos["tp_p"] - pos["ep"]) / pos["sld"] + pos["sw"]
            else:
                if (h[i] + hc) >= pos["sl_p"]: ex_r = -1.0 + pos["sw"]
                elif (l[i] + hc) <= pos["tp_p"]: ex_r = (pos["ep"] - pos["tp_p"]) / pos["sld"] + pos["sw"]
            if ex_r is None and (fri_ex[i] or (i - pos["ei"]) >= pos["mh"]):
                ex_p = (c[i] - hc) if d == 1 else (c[i] + hc)
                ex_r = d * (ex_p - pos["ep"]) / pos["sld"] + pos["sw"]
            if ex_r is not None:
                trades.append({"pair": "GBPJPY", "sleeve": pos["slv"], "entry_time": pos["et"], "exit_time": ts.iloc[i], "dir": d, "r": float(ex_r), "prio": 2})
                pos = None

        if pos is None and not fri_ex[i] and wd[i] <= 3 and (6 <= hr[i] <= 16) and atr[i] > 0:
            sig = 0; sl_m = 2.2; tp_m = 2.8; mh = 24; slv = ""
            # Priority 1: VIX / Credit Risk-Off Carry Unwind Short (fast 20h velocity overcomes -2.2 swap!)
            if (vx5[i] > 1.0 or cr5[i] < -1.0) and c[i] < lo24[i] and gu4[i] < 0 and uj4[i] < 0:
                sig = -1; sl_m = 2.0; tp_m = 3.5; mh = 20; slv = "GJ_VIX_Credit_Unwind"
            # Priority 2: Purged Walk-Forward Shallow LGBM (`+1.30z` Long earning `+0.3` swap; `-1.60z` Asymmetric Short hurdle!)
            elif wf_24h_z[i] >= 1.30:
                sig = 1; sl_m = 2.2; tp_m = 2.8; mh = 24; slv = "GJ_WF_ShallowLGBM"
            elif wf_24h_z[i] <= -1.60:
                sig = -1; sl_m = 2.2; tp_m = 2.8; mh = 20; slv = "GJ_WF_ShallowLGBM"

            if sig != 0:
                ep = o[i + 1] + hc if sig == 1 else o[i + 1] - hc
                sld = sl_m * atr[i]
                pos = {"dir": sig, "ep": ep, "sld": sld, "sl_p": ep - sig * sld, "tp_p": ep + sig * tp_m * atr[i], "sw": 0.0, "ei": i + 1, "et": ts.iloc[i + 1], "mh": mh, "slv": slv}

    return trades


def mutex_merge(trade_lists: list) -> pd.DataFrame:
    all_t = sorted([t for lst in trade_lists for t in lst], key=lambda x: (x["entry_time"], -x["prio"]))
    out = []
    free_t = pd.Timestamp("2000-01-01", tz="UTC")
    for t in all_t:
        if t["entry_time"] >= free_t:
            out.append(t)
            free_t = t["exit_time"] + pd.Timedelta(minutes=15)
    return pd.DataFrame(out)


def print_summary_row(lbl: str, df: pd.DataFrame):
    if df.empty:
        print(f"  {lbl:<38} | EMPTY", flush=True); return
    df = df.copy()
    df["yr"] = df["exit_time"].dt.year
    df["ym"] = df["exit_time"].dt.strftime("%Y-%m")
    r_all = df["r"].sum()
    gp = df[df["r"] > 0]["r"].sum(); gl = abs(df[df["r"] <= 0]["r"].sum())
    pf = gp / gl if gl > 0 else 0.0
    pm = (df.groupby("ym")["r"].sum() > 0).mean() * 100.0
    py = int((df.groupby("yr")["r"].sum() > 0).sum()); ty = int(df["yr"].nunique())

    s24 = df[df["exit_time"] >= "2024-01-01"]
    r24 = s24["r"].sum() if len(s24) else 0.0
    gp24 = s24[s24["r"] > 0]["r"].sum() if len(s24) else 0.0
    gl24 = abs(s24[s24["r"] <= 0]["r"].sum()) if len(s24) else 0.0
    pf24 = gp24 / gl24 if gl24 > 0 else 0.0
    pm24 = (s24.groupby("ym")["r"].sum() > 0).mean() * 100.0 if len(s24) else 0.0
    print(
        f"  {lbl:<38} | 18-26: {len(df):4d}tr {r_all:+7.1f}R PF={pf:4.2f} PosMo={pm:4.1f}% PosYrs={py}/{ty} || "
        f"24-26: {len(s24):3d}tr {r24:+6.1f}R PF={pf24:4.2f} PosMo={pm24:4.1f}%",
        flush=True,
    )


def main():
    print("Building 2014-2026 causal H1+M15+H4+D1+W1+Macro+COT frames for EURUSD & GBPJPY...", flush=True)
    eu_h1 = build_rich_h1_feature_frame("EURUSD")
    gj_h1 = build_rich_h1_feature_frame("GBPJPY")

    print("Running Purged 6-Month Walk-Forward Shallow LightGBM (5-Day Embargo Gap, 2018-2026)...", flush=True)
    eu_wf8 = fit_purged_wf_lgbm_custom_horizon(eu_h1, ML_FEATURES_EU, fwd_hours=8, london_only_train=True)
    gj_wf24 = fit_purged_wf_lgbm_custom_horizon(gj_h1, ML_FEATURES_GJ, fwd_hours=24, london_only_train=False)

    print("\n" + "=" * 142, flush=True)
    print("PHASE 7: ZERO-SWAP INTRADAY EURUSD + PURGED WALK-FORWARD GBPJPY ACROSS 9 OOS YEARS (2018-2026) AT 1x, 2x, 3x COST", flush=True)
    print("=" * 142, flush=True)

    best_eu_1x, best_gj_1x = None, None
    for cm in (1.0, 2.0, 3.0):
        print(f"\n--- COST TIER: {cm:.0f}x REALISTIC BROKER SPREAD+SLIPPAGE + ACTUAL MT5 SWAPS ---", flush=True)
        eu_vc = generate_eurusd_m15_vol_climax_trades(cost_mult=cm)
        eu_wf, eu_as = sim_eurusd_zero_swap_h1_sleeves(eu_h1, eu_wf8, cost_mult=cm)
        eu_comb = mutex_merge([eu_vc, eu_wf, eu_as])
        gj_comb = pd.DataFrame(sim_gbpjpy_wf_plus_vix_unwind(gj_h1, gj_wf24, cost_mult=cm))
        both = pd.concat([eu_comb, gj_comb], ignore_index=True)

        if cm == 1.0:
            best_eu_1x, best_gj_1x = eu_comb, gj_comb
            print("  [EURUSD Individual Zero-Swap Sub-Sleeves @ 1x]:", flush=True)
            print_summary_row("    -> EU_VolClimax_M15_ZeroSwap", pd.DataFrame(eu_vc))
            print_summary_row("    -> EU_WF_Intraday8h_ZeroSwap", pd.DataFrame(eu_wf))
            print_summary_row("    -> EU_AsianCounterNY_ZeroSwap", pd.DataFrame(eu_as))
            print("  [GBPJPY Individual Sub-Sleeves @ 1x]:", flush=True)
            for slv_nm, g_s in gj_comb.groupby("sleeve"):
                print_summary_row(f"    -> {slv_nm}", g_s)
            print("  " + "-" * 136, flush=True)

        print_summary_row("EURUSD Zero-Swap Triad", eu_comb)
        print_summary_row("GBPJPY WF + VIX-Unwind Pair Engine", gj_comb)
        print_summary_row("COMBINED EURUSD + GBPJPY PORTFOLIO", both)

    # Print Year-by-Year Table (2018..2026) at 1x Cost
    both_1x = pd.concat([best_eu_1x, best_gj_1x], ignore_index=True)
    both_1x["yr"] = both_1x["exit_time"].dt.year
    print("\n=== YEAR-BY-YEAR WALK-FORWARD OOS LEDGER (2018 - 2026, 1x Realistic Cost + Actual MT5 Swaps) ===", flush=True)
    for yr in range(2018, 2027):
        se = best_eu_1x[best_eu_1x["exit_time"].dt.year == yr]
        sg = best_gj_1x[best_gj_1x["exit_time"].dt.year == yr]
        sb = both_1x[both_1x["yr"] == yr]
        sb_m = sb.groupby(sb["exit_time"].dt.strftime("%Y-%m"))["r"].sum()
        pos_m = int((sb_m > 0).sum()); tot_m = len(sb_m)
        print(
            f"  {yr} | EURUSD: {len(se):3d}tr {se['r'].sum():+6.2f}R | GBPJPY: {len(sg):3d}tr {sg['r'].sum():+6.2f}R | "
            f"COMBINED: {len(sb):3d}tr {sb['r'].sum():+6.2f}R ({pos_m}/{tot_m} Winning Active Months)",
            flush=True,
        )


if __name__ == "__main__":
    main()
