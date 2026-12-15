r"""
Phase 4: GBPJPY Pair-Specific Multi-Timeframe (M15, H1, H4, D1, W1) + UK Gilt / US Yield / Oil / VIX Macro
+ Dual-Leg (GBPUSD & USDJPY) + Session Fix Discovery (`IS 2015-2021` -> `VAL 2022-2023`)
===========================================================================================================
STRICT ZERO-LEAKAGE VAULT: `2024-01-01` -> `2026-11-18` is COMPLETELY EXCLUDED!
Tested at:
  - 1x Realistic Cost = 1.6 pips (`0.016`, vs `0.9p` live MT5 spread) + Actual MT5 Swaps (`+0.3` Long, `-2.2` Short, `3x` Wed)
  - 2x Stress Cost    = 3.2 pips (`0.032`) + Actual MT5 Swaps
  - Mandatory Friday 15:45 NY Auto-Liquidation & Global Sunday Blackout.

Tests 8 Economically Distinct GBPJPY Archetypes Grounded in Phase 2 Physics:
  GJ_01: London Open (07-10 UTC) Asian-Box Breakout + Dual-Leg (GBPUSD & USDJPY) + UK Gilt/Oil/Yield Macro
  GJ_02: Tokyo Corporate Gotobi (5/10/15/20/25/30) Post-Fix (01:00->05:00 UTC) Short Unwind (Zero Overnight Swap!)
  GJ_03: London 16:00 WMR Fix (15:00->19:45 UTC) Overextension (>0.85 Daily ATR) Mean-Reversion (Zero Overnight Swap!)
  GJ_04: Positive-Carry H1/H4 Connors RSI(2)/RSI(14) Dip-Buyer in Bullish W1/D1 + UK Gilt/Yield/Credit Regime (+0.3 Swap!)
  GJ_05: H1 80h Donchian + 20/60d Trend + GBPJPY Specific Macro (UK Gilt + US Yield + Oil + Credit - VIX) + Carry Gate
  GJ_06: Risk-Off Carry-Unwind Velocity Short (VIX Spike / Credit Widening + Dual-Leg GBPUSD & USDJPY Breakdown, 18h Hold)
  GJ_07: H4 Trend-Pullback Resumption (D1 Bull/Bear + Macro Aligned + H4 Pullback to EMA20 Turning With Dual-Leg Harmony)
  GJ_08: H4 RSI(2) Extreme Pullback With Macro + Positive-Carry Asymmetry (Buy RSI2<12 in Bull; Sell RSI2>92 in VIX/Bear)
"""

import sys
import warnings
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "goal_eurusd_gbpjpy"
NY_TZ = ZoneInfo("America/New_York")
CUTOFF_BLIND_OOS = pd.Timestamp("2024-01-01", tz="UTC")


def load_gbpjpy_pre2024_universe():
    m15 = pd.read_parquet(DATA_DIR / "GBPJPY_M15_2014_2026.parquet")
    m15 = m15[(m15["time"] >= "2014-06-01") & (m15["time"] < CUTOFF_BLIND_OOS)].copy()
    ny_t = m15["time"].dt.tz_convert(NY_TZ)
    wd = m15["time"].dt.weekday
    m15 = m15[~((wd >= 5) | ((ny_t.dt.weekday == 4) & (ny_t.dt.hour > 15)) | ((ny_t.dt.weekday == 4) & (ny_t.dt.hour == 15) & (ny_t.dt.minute >= 45)))].reset_index(drop=True)
    ny_t = m15["time"].dt.tz_convert(NY_TZ)
    m15["is_fri_exit"] = (ny_t.dt.weekday == 4) & (ny_t.dt.hour == 15) & (ny_t.dt.minute >= 30)

    # Dual legs M15
    gu_m15 = pd.read_parquet(DATA_DIR / "GBPUSD_M15_2014_2026.parquet")
    gu_m15 = gu_m15[gu_m15["time"] < CUTOFF_BLIND_OOS].set_index("time")["close"].reindex(m15["time"]).ffill()
    uj_m15 = pd.read_parquet(DATA_DIR / "USDJPY_M15_2014_2026.parquet")
    uj_m15 = uj_m15[uj_m15["time"] < CUTOFF_BLIND_OOS].set_index("time")["close"].reindex(m15["time"]).ffill()
    m15["gu_ret4"] = gu_m15.pct_change(4).fillna(0.0).values
    m15["uj_ret4"] = uj_m15.pct_change(4).fillna(0.0).values

    h1 = pd.read_parquet(DATA_DIR / "GBPJPY_H1_2014_2026.parquet")
    h1 = h1[(h1["time"] >= "2014-06-01") & (h1["time"] < CUTOFF_BLIND_OOS)].copy()
    ny_h = h1["time"].dt.tz_convert(NY_TZ)
    h1 = h1[~((h1["time"].dt.weekday >= 5) | ((ny_h.dt.weekday == 4) & (ny_h.dt.hour > 15)))].reset_index(drop=True)
    ny_h = h1["time"].dt.tz_convert(NY_TZ)
    h1["is_fri_exit"] = (ny_h.dt.weekday == 4) & (ny_h.dt.hour == 15)
    h1["ny_wd"] = ny_h.dt.weekday
    h1["ny_hr"] = ny_h.dt.hour

    gu_h1 = pd.read_parquet(DATA_DIR / "GBPUSD_H1_2014_2026.parquet")
    gu_h1 = gu_h1[gu_h1["time"] < CUTOFF_BLIND_OOS].set_index("time")["close"].reindex(h1["time"]).ffill()
    uj_h1 = pd.read_parquet(DATA_DIR / "USDJPY_H1_2014_2026.parquet")
    uj_h1 = uj_h1[uj_h1["time"] < CUTOFF_BLIND_OOS].set_index("time")["close"].reindex(h1["time"]).ffill()
    h1["gu_ret4"] = gu_h1.pct_change(4).fillna(0.0).values
    h1["uj_ret4"] = uj_h1.pct_change(4).fillna(0.0).values
    h1["gu_ret24"] = gu_h1.pct_change(24).fillna(0.0).values
    h1["uj_ret24"] = uj_h1.pct_change(24).fillna(0.0).values

    # D1 & W1 & H4 from H1
    d1 = h1.set_index("time").resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
    dc, dh, dl = d1["close"], d1["high"], d1["low"]
    dtr = np.maximum(dh - dl, np.maximum((dh - dc.shift(1)).abs(), (dl - dc.shift(1)).abs()))
    d1["d1_atr14"] = dtr.rolling(14).mean()
    d1["d1_ema20"] = dc.ewm(span=20, adjust=False).mean()
    d1["d1_ema60"] = dc.ewm(span=60, adjust=False).mean()
    d1["d1_trend_dir"] = np.where(d1["d1_ema20"] > d1["d1_ema60"], 1, -1)
    d1["avail_time"] = d1["time"] + pd.Timedelta(days=1)

    macro = pd.read_parquet(DATA_DIR / "global_sovereign_macro_2014_2026.parquet")
    cot = pd.read_parquet(DATA_DIR / "cftc_cot_fx_2014_2026.parquet")

    h1 = pd.merge_asof(h1.sort_values("time"), d1[["avail_time", "d1_atr14", "d1_trend_dir"]].sort_values("avail_time"), left_on="time", right_on="avail_time", direction="backward").drop(columns=["avail_time"])
    h1 = pd.merge_asof(h1.sort_values("time"), macro.sort_values("avail_time"), left_on="time", right_on="avail_time", direction="backward").drop(columns=["avail_time"])
    h1 = pd.merge_asof(h1.sort_values("time"), cot[["avail_time", "cot_gbpjpy_idx_spread", "cot_jpy_idx52"]].sort_values("avail_time"), left_on="time", right_on="avail_time", direction="backward").drop(columns=["avail_time"])
    h1 = h1.ffill().bfill()

    # Composite GBPJPY Macro Score from Phase 2 positive-IC macro drivers:
    # +0.35 * UK Gilt Yield + 0.25 * US 5/10Y Yield + 0.25 * WTI Oil + 0.25 * Credit HYG/IEF - 0.30 * VIX 5d shock!
    h1["macro_gj_score"] = (
        0.35 * h1["uk_gilt_yield_z20"]
        + 0.25 * h1["us_yield_5_10_z20"]
        + 0.25 * h1["oil_z20"]
        + 0.25 * h1["credit_hyg_ief_z20"]
        - 0.30 * h1["vix_z5"]
    )

    h4 = h1.set_index("time").resample("4h").agg({
        "open": "first", "high": "max", "low": "min", "close": "last",
        "is_fri_exit": "max", "d1_atr14": "last", "d1_trend_dir": "last",
        "macro_gj_score": "last", "vix_z5": "last", "credit_hyg_ief_z5": "last",
        "gu_ret4": "last", "uj_ret4": "last",
    }).dropna(subset=["close"]).reset_index()

    h1_for_m15 = h1[["time", "d1_atr14", "d1_trend_dir", "macro_gj_score", "vix_z5", "credit_hyg_ief_z5"]].copy()
    h1_for_m15["t_done"] = h1_for_m15["time"] + pd.Timedelta(hours=1)
    m15 = pd.merge_asof(m15.sort_values("time"), h1_for_m15.drop(columns=["time"]).sort_values("t_done"), left_on="time", right_on="t_done", direction="backward").drop(columns=["t_done"]).ffill().bfill()

    return m15, h1, h4


def sim_gj(df, signals, sl_dists, tp_dists, trail_mults, max_hold_bars, cost_px):
    """Causal GBPJPY simulator with actual MT5 swaps (+0.3 Long, -2.2 Short, 3x Wed) & Fri 15:45 NY flat."""
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    ts = df["time"]
    hrs = ts.dt.hour.to_numpy()
    wds = ts.dt.weekday.to_numpy()
    fri_ex = df["is_fri_exit"].to_numpy(dtype=bool)
    hc = cost_px / 2.0
    n = len(df)

    trades = []
    next_i = 0
    for i in range(200, n - 2):
        if i < next_i or signals[i] == 0 or fri_ex[i]:
            continue
        d = int(signals[i])
        ep = o[i + 1] + hc if d == 1 else o[i + 1] - hc
        sld = float(sl_dists[i])
        tpd = float(tp_dists[i])
        trm = float(trail_mults[i])
        if sld <= 0 or np.isnan(sld):
            continue

        sl_p = ep - d * sld
        best_p = ep
        atr_u = sld / 2.5
        sw_r = 0.0
        rv = None
        ex_idx = min(n - 1, i + 1 + max_hold_bars)
        prev_roll_day = -1

        for k in range(i + 1, min(n, i + 1 + max_hold_bars)):
            # Rollover check (works on M15, H1, or H4 crossing 21:00 UTC)
            if (hrs[k] == 21 or (hrs[k] >= 20 and (ts.iloc[k] - ts.iloc[k - 1]).total_seconds() >= 14400)) and ts.iloc[k].day != prev_roll_day:
                prev_roll_day = ts.iloc[k].day
                pts = +0.30 if d == 1 else -2.20
                mult = 3.0 if wds[k] == 2 else 1.0
                sw_r += mult * (pts * 0.001) / sld

            if fri_ex[k]:
                ex_p = (c[k] - hc) if d == 1 else (c[k] + hc)
                rv = d * (ex_p - ep) / sld + sw_r
                ex_idx = k; break

            if d == 1:
                if (l[k] - hc) <= sl_p:
                    rv = (sl_p - ep) / sld + sw_r; ex_idx = k; break
                if tpd > 0 and (h[k] - hc) >= ep + tpd:
                    rv = tpd / sld + sw_r; ex_idx = k; break
                if trm > 0:
                    if h[k] > best_p: best_p = h[k]
                    ns = best_p - trm * atr_u
                    if ns > sl_p: sl_p = ns
            else:
                if (h[k] + hc) >= sl_p:
                    rv = (ep - sl_p) / sld + sw_r; ex_idx = k; break
                if tpd > 0 and (l[k] + hc) <= ep - tpd:
                    rv = tpd / sld + sw_r; ex_idx = k; break
                if trm > 0:
                    if l[k] < best_p: best_p = l[k]
                    ns = best_p + trm * atr_u
                    if ns < sl_p: sl_p = ns

        if rv is None:
            ex_p = (c[ex_idx] - hc) if d == 1 else (c[ex_idx] + hc)
            rv = d * (ex_p - ep) / sld + sw_r

        if ts.iloc[ex_idx] >= pd.Timestamp("2015-01-01", tz="UTC"):
            trades.append({"entry_time": ts.iloc[i + 1], "exit_time": ts.iloc[ex_idx], "dir": d, "r": rv})
        next_i = ex_idx + 1
    return trades


def eval_split(trades):
    if not trades:
        return (0, 0.0, 0.0, 0.0), (0, 0.0, 0.0, 0.0)
    df = pd.DataFrame(trades)
    df["ym"] = df["exit_time"].dt.strftime("%Y-%m")
    out = []
    for cond in [df["exit_time"] < "2022-01-01", df["exit_time"] >= "2022-01-01"]:
        sub = df[cond]
        if len(sub) == 0:
            out.append((0, 0.0, 0.0, 0.0)); continue
        nr = float(sub["r"].sum())
        gp = float(sub[sub["r"] > 0]["r"].sum())
        gl = abs(float(sub[sub["r"] <= 0]["r"].sum()))
        pf = gp / gl if gl > 0 else 0.0
        pm = float((sub.groupby("ym")["r"].sum() > 0).mean() * 100.0)
        out.append((len(sub), nr, pf, pm))
    return out[0], out[1]


def build_gbpjpy_candidates(m15: pd.DataFrame, h1: pd.DataFrame, h4: pd.DataFrame):
    cands = {}

    # --- M15 indicators ---
    mc, mh, ml, mo = m15["close"].values, m15["high"].values, m15["low"].values, m15["open"].values
    mtr = np.maximum(mh - ml, np.maximum(np.abs(mh - np.roll(mc, 1)), np.abs(ml - np.roll(mc, 1))))
    matr = pd.Series(mtr).rolling(14).mean().bfill().values
    m_hr = m15["time"].dt.hour.values
    m_mn = m15["time"].dt.minute.values
    m_dt = m15["time"].dt.date.values
    m_dom = m15["time"].dt.day.values
    m_wd = m15["time"].dt.weekday.values

    tmp_a = pd.DataFrame({"date": m_dt, "hr": m_hr, "high": mh, "low": ml, "open": mo})
    asian = tmp_a[tmp_a["hr"] < 7].groupby("date").agg(ahi=("high", "max"), alo=("low", "min"))
    lon07 = tmp_a[tmp_a["hr"] == 7].groupby("date").agg(o07=("open", "first"))
    ahi_m = pd.Series(m_dt).map(asian["ahi"]).values
    alo_m = pd.Series(m_dt).map(asian["alo"]).values
    o07_m = pd.Series(m_dt).map(lon07["o07"]).values
    arng_m = ahi_m - alo_m

    # GJ_01: London Open (07:00-09:45 UTC) Asian-Box Breakout + Dual-Leg Harmony + Macro Non-Adverse (Intraday to 16:00 UTC)
    sig1 = np.zeros(len(m15), dtype=np.int32)
    gu4 = m15["gu_ret4"].values; uj4 = m15["uj_ret4"].values
    mgj_m = m15["macro_gj_score"].values
    d1a_m = m15["d1_atr14"].values
    used1 = set()
    for i in range(200, len(m15)):
        if not (7 <= m_hr[i] < 10) or m_dt[i] in used1 or np.isnan(arng_m[i]):
            continue
        if not (0.18 * d1a_m[i] <= arng_m[i] <= 0.65 * d1a_m[i]):
            continue
        if mc[i] > ahi_m[i] and gu4[i] > 0 and uj4[i] > -0.0005 and mgj_m[i] > -0.25:
            sig1[i] = 1; used1.add(m_dt[i])
        elif mc[i] < alo_m[i] and gu4[i] < 0 and uj4[i] < 0.0005 and mgj_m[i] < 0.25:
            sig1[i] = -1; used1.add(m_dt[i])
    z_m = np.zeros(len(m15))
    cands["GJ_01_London_AsianBox_Breakout_DualLeg_M15"] = (m15, sig1, np.maximum(0.8 * arng_m, 1.8 * matr), 2.5 * np.maximum(0.8 * arng_m, 1.8 * matr), z_m, 32)

    # GJ_02: Tokyo Corporate Gotobi (5/10/15/20/25/30) Post-Fix (00:45 close = 01:00 UTC entry -> 4h hold, ZERO SWAP!)
    sig2 = np.zeros(len(m15), dtype=np.int32)
    for i in range(200, len(m15)):
        if m_hr[i] == 0 and m_mn[i] == 45:
            dom = m_dom[i]; wd = m_wd[i]
            is_gotobi = (dom % 5 == 0) or (wd == 4 and ((dom + 1) % 5 == 0 or (dom + 2) % 5 == 0))
            # Short post-fix when Macro is not strongly runaway bullish (< +0.8) or after pre-fix ramp!
            if is_gotobi and mgj_m[i] < 0.80:
                sig2[i] = -1
    cands["GJ_02_Tokyo_Gotobi_PostFix_Short_01_05UTC"] = (m15, sig2, 2.2 * matr, 2.8 * matr, z_m, 16)

    # GJ_03: London 16:00 WMR Fix Overextension (>0.85x Daily ATR from 07:00 UTC) Mean-Reversion (15:00->19:30 UTC, ZERO SWAP!)
    sig3 = np.zeros(len(m15), dtype=np.int32)
    used3 = set()
    for i in range(200, len(m15)):
        if m_hr[i] == 14 and m_mn[i] == 45 and m_dt[i] not in used3 and not np.isnan(o07_m[i]):
            mv = mc[i] - o07_m[i]
            if mv >= 0.85 * d1a_m[i]:
                sig3[i] = -1; used3.add(m_dt[i])
            elif mv <= -0.85 * d1a_m[i]:
                sig3[i] = 1; used3.add(m_dt[i])
    cands["GJ_03_London_WMR_Fix_Overext_Fade_15_19UTC"] = (m15, sig3, 2.0 * matr, 2.5 * matr, z_m, 18)

    # --- H1 indicators ---
    hc, hh, hl, ho = h1["close"].values, h1["high"].values, h1["low"].values, h1["open"].values
    htr = np.maximum(hh - hl, np.maximum(np.abs(hh - np.roll(hc, 1)), np.abs(hl - np.roll(hc, 1))))
    hatr = pd.Series(htr).rolling(20).mean().bfill().values
    h_hr = h1["time"].dt.hour.values
    h_wd = h1["time"].dt.weekday.values
    mgj_h = h1["macro_gj_score"].values
    d1d_h = h1["d1_trend_dir"].values

    # Connors RSI(2) & RSI(14) on H1
    hd2 = pd.Series(hc).diff()
    rsi2_h = (100.0 - 100.0 / (1.0 + hd2.where(hd2 > 0, 0.0).rolling(2).mean().bfill() / ((-hd2.where(hd2 < 0, 0.0)).rolling(2).mean().bfill() + 1e-9))).values

    # GJ_04: Positive-Carry Bullish Dip-Buyer on H1 (D1 Bull + Macro >= 0 -> Buy H1 RSI(2)<10 turn up, earning +0.3 Swap!)
    sig4 = np.zeros(len(h1), dtype=np.int32)
    for i in range(250, len(h1)):
        if not (6 <= h_hr[i] <= 16) or h_wd[i] > 3:
            continue
        if d1d_h[i] == 1 and mgj_h[i] >= 0.0 and rsi2_h[i - 1] < 10.0 and hc[i] > ho[i]:
            sig4[i] = 1
    z_h = np.zeros(len(h1))
    cands["GJ_04_PositiveCarry_Bull_RSI2_DipBuyer_H1"] = (h1, sig4, 2.2 * hatr, 3.0 * hatr, z_h, 48)

    # GJ_05: H1 80h Donchian + 20/60d Trend + GBPJPY Specific Macro (UK Gilt + US Yield + Oil + Credit - VIX) + Dual-Leg Harmony
    rvol = pd.Series(np.log(hc / np.roll(hc, 1))).rolling(100, min_periods=40).std().bfill().values
    m20 = np.log(hc / pd.Series(hc).shift(480).bfill().values) / (rvol * np.sqrt(480.0) + 1e-9)
    m60 = np.log(hc / pd.Series(hc).shift(1440).bfill().values) / (rvol * np.sqrt(1440.0) + 1e-9)
    mtr_z = 0.5 * m20 + 0.5 * m60
    hi80 = pd.Series(hh).shift(1).rolling(80).max().bfill().values
    lo80 = pd.Series(hl).shift(1).rolling(80).min().bfill().values
    gu24 = h1["gu_ret24"].values; uj24 = h1["uj_ret24"].values

    sig5 = np.zeros(len(h1), dtype=np.int32)
    for i in range(1500, len(h1)):
        if not (6 <= h_hr[i] <= 16) or h_wd[i] > 3:
            continue
        # Long: positive swap (+0.3), require trend_z >= 0.30 & macro_gj >= -0.20 & neither leg crashing
        if hc[i] > hi80[i] and mtr_z[i] >= 0.30 and mgj_h[i] >= -0.20 and (gu24[i] + uj24[i]) > 0:
            sig5[i] = 1
        # Short: faces -2.2 negative swap! Require STRONGER trend_z <= -0.50 AND bearish Macro (< 0.0) so we only short genuine unwinds!
        elif hc[i] < lo80[i] and mtr_z[i] <= -0.50 and mgj_h[i] <= 0.0 and gu24[i] < 0 and uj24[i] < 0:
            sig5[i] = -1
    cands["GJ_05_H1_80h_Donchian_UKGilt_Oil_DualLeg"] = (h1, sig5, 2.5 * hatr, z_h, np.full(len(h1), 4.0), 120)

    # GJ_06: Risk-Off Carry-Unwind Crash Velocity Short (VIX z5 > +1.0 or Credit z5 < -1.0 + 24h Low Break + Dual-Leg Down, Fast 20h Hold)
    lo24 = pd.Series(hl).shift(1).rolling(24).min().bfill().values
    vx5 = h1["vix_z5"].values; cr5 = h1["credit_hyg_ief_z5"].values
    sig6 = np.zeros(len(h1), dtype=np.int32)
    for i in range(300, len(h1)):
        if not (6 <= h_hr[i] <= 17):
            continue
        if (vx5[i] > 1.0 or cr5[i] < -1.0) and hc[i] < lo24[i] and h1["gu_ret4"].iloc[i] < 0 and h1["uj_ret4"].iloc[i] < 0:
            sig6[i] = -1
    cands["GJ_06_RiskOff_VIX_Credit_Unwind_Short_H1"] = (h1, sig6, 2.0 * hatr, 3.5 * hatr, z_h, 20)

    # --- H4 indicators ---
    c4, h4h, l4, o4 = h4["close"].values, h4["high"].values, h4["low"].values, h4["open"].values
    tr4 = np.maximum(h4h - l4, np.maximum(np.abs(h4h - np.roll(c4, 1)), np.abs(l4 - np.roll(c4, 1))))
    atr4 = pd.Series(tr4).rolling(14).mean().bfill().values
    ema20_4 = pd.Series(c4).ewm(span=20, adjust=False).mean().values
    d4 = pd.Series(c4).diff()
    rsi2_4 = (100.0 - 100.0 / (1.0 + d4.where(d4 > 0, 0.0).rolling(2).mean().bfill() / ((-d4.where(d4 < 0, 0.0)).rolling(2).mean().bfill() + 1e-9))).values
    z_4 = np.zeros(len(h4))

    # GJ_07: H4 Trend-Pullback Resumption (D1 + Macro Aligned + Touch EMA20 & Bull/Bear Engulfing Close)
    sig7 = np.zeros(len(h4), dtype=np.int32)
    for i in range(100, len(h4)):
        if h4["time"].iloc[i].weekday() > 3:
            continue
        if h4["d1_trend_dir"].iloc[i] == 1 and h4["macro_gj_score"].iloc[i] > 0.10 and l4[i] <= ema20_4[i] and c4[i] > ema20_4[i] and c4[i] > h4h[i - 1]:
            sig7[i] = 1
        elif h4["d1_trend_dir"].iloc[i] == -1 and h4["macro_gj_score"].iloc[i] < -0.25 and h4h[i] >= ema20_4[i] and c4[i] < ema20_4[i] and c4[i] < l4[i - 1]:
            sig7[i] = -1
    cands["GJ_07_H4_Macro_EMA20_Pullback_Resumption"] = (h4, sig7, 2.0 * atr4, z_4, np.full(len(h4), 3.5), 24)

    # GJ_08: H4 Connors RSI(2) Asymmetric Pullback (Long RSI2<15 in Bull D1+Macro; Short RSI2>90 ONLY in VIX/Macro Bear)
    sig8 = np.zeros(len(h4), dtype=np.int32)
    for i in range(100, len(h4)):
        if h4["time"].iloc[i].weekday() > 3:
            continue
        if h4["d1_trend_dir"].iloc[i] == 1 and h4["macro_gj_score"].iloc[i] >= -0.10 and rsi2_4[i] < 15.0:
            sig8[i] = 1
        elif h4["d1_trend_dir"].iloc[i] == -1 and h4["macro_gj_score"].iloc[i] <= -0.30 and rsi2_4[i] > 90.0:
            sig8[i] = -1
    cands["GJ_08_H4_RSI2_Asymmetric_Carry_Pullback"] = (h4, sig8, 2.0 * atr4, 2.4 * atr4, z_4, 15)

    return cands


def main():
    print("Loading strictly pre-2024 GBPJPY M15/H1/H4/D1 + UK Gilt/Oil/Yield/VIX Macro + Dual-Leg GBPUSD/USDJPY...", flush=True)
    m15, h1, h4 = load_gbpjpy_pre2024_universe()
    cands = build_gbpjpy_candidates(m15, h1, h4)

    print("\n" + "=" * 136, flush=True)
    print("PHASE 4: GBPJPY PAIR-SPECIFIC STRATEGY DISCOVERY (IS: 2015-2021 | VAL: 2022-2023 | BLIND OOS 2024-2026 VAULTED)", flush=True)
    print("=" * 136, flush=True)
    for cost_lbl, cost_px in [("1x Cost (1.6p + Actual Swaps)", 0.016), ("2x Stress (3.2p + Actual Swaps)", 0.032)]:
        print(f"\n--- {cost_lbl} ---", flush=True)
        print(f"  {'Strategy Candidate':<44} | {'IS(15-21) Tr / NetR / PF / %PosMo':<36} | {'VAL(22-23) Tr / NetR / PF / %PosMo'}", flush=True)
        print("  " + "-" * 126, flush=True)
        for name, (df_tf, sig, sld, tpd, trm, mh) in cands.items():
            tr = sim_gj(df_tf, sig, sld, tpd, trm, mh, cost_px)
            (ni, ri, pfi, pmi), (nv, rv, pfv, pmv) = eval_split(tr)
            print(
                f"  {name:<44} | {ni:4d}tr / {ri:+7.1f}R / {pfi:4.2f} / {pmi:4.1f}%  | "
                f"{nv:4d}tr / {rv:+7.1f}R / {pfv:4.2f} / {pmv:4.1f}%",
                flush=True,
            )


if __name__ == "__main__":
    main()
