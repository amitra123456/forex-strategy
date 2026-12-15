r"""
Phase 3: EURUSD Pair-Specific Multi-Timeframe (M15, H1, H4, D1, W1) + Sovereign Macro + CFTC COT
+ Triangular USDCHF Strategy Discovery & Validation (`IS 2015-2021` -> `VAL 2022-2023`)
=================================================================================================
STRICT ZERO-LEAKAGE VAULT: `2024-01-01` -> `2026-11-18` is COMPLETELY EXCLUDED from this script!
Every candidate is tested at:
  - 1x Realistic Cost = 0.7 pips (`0.00007`, vs 0.4p live MT5 spread) + Actual MT5 Swap (-0.7/-1.0 pts, 3x Wed)
  - 2x Stress Cost    = 1.4 pips (`0.00014`) + Actual MT5 Swap
  - Mandatory Friday 15:45 America/New_York Auto-Liquidation & Global Sunday Blackout.

Tests 8 Economically Distinct EURUSD Archetypes Derived From Phase 2 Variance-Ratio & Macro Physics:
  EU_01: London Judas False-Sweep of Asian Box (07:00-10:15 UTC M15 sweep & close-inside + USDCHF/Macro filter)
  EU_02: Intraday M15 Bollinger/ATR Exhaustion Mean-Reversion (07:00-15:30 UTC, VR=0.939, gated by H4/Macro non-shock)
  EU_03: Transatlantic Yield/Equity/COT Macro Trend-Pullback (Buy H1 RSI<35 dip in Bull Macro+D1; Sell RSI>65 rally in Bear)
  EU_04: Multi-Week D1/W1 + COT Commercial Hedger Extreme Reversal (VR_4w=0.796: fade 20d +-1.8z when Commercials oppose!)
  EU_05: EURUSD vs Inverse-USDCHF (Swiss Franc) 24h Statistical Dislocation Mean-Reversion (H1)
  EU_06: Coiled Asian Compression (<0.35x Daily ATR) London Breakout WITH Macro + D1 Alignment (M15/H1)
  EU_07: Post-NY Overextension Overnight Asian Mean-Reversion (00:00-06:00 UTC fade after >1.1x Daily ATR NY move)
  EU_08: Scheduled FOMC (14:00 NY) + ECB Rate-Decision Thursdays (12:00-14:00 UTC) Bond-Confirmed EURUSD Drift
"""

import sys
import warnings
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.audit_macro_drivers_and_event_drift import FOMC_DATES

DATA_DIR = PROJECT_ROOT / "data" / "goal_eurusd_gbpjpy"
NY_TZ = ZoneInfo("America/New_York")
CUTOFF_BLIND_OOS = pd.Timestamp("2024-01-01", tz="UTC")


def load_eurusd_pre2024_universe():
    # 1. M15 EURUSD (< 2024-01-01 ONLY!)
    m15 = pd.read_parquet(DATA_DIR / "EURUSD_M15_2014_2026.parquet")
    m15 = m15[(m15["time"] >= "2014-06-01") & (m15["time"] < CUTOFF_BLIND_OOS)].copy()
    ny_t = m15["time"].dt.tz_convert(NY_TZ)
    wd = m15["time"].dt.weekday
    m15 = m15[~((wd >= 5) | ((ny_t.dt.weekday == 4) & (ny_t.dt.hour > 15)) | ((ny_t.dt.weekday == 4) & (ny_t.dt.hour == 15) & (ny_t.dt.minute >= 45)))].reset_index(drop=True)
    ny_t = m15["time"].dt.tz_convert(NY_TZ)
    m15["is_fri_exit"] = (ny_t.dt.weekday == 4) & (ny_t.dt.hour == 15) & (ny_t.dt.minute >= 30)

    # 2. H1 EURUSD & USDCHF & EURGBP (< 2024-01-01 ONLY!)
    h1 = pd.read_parquet(DATA_DIR / "EURUSD_H1_2014_2026.parquet")
    h1 = h1[(h1["time"] >= "2014-06-01") & (h1["time"] < CUTOFF_BLIND_OOS)].copy()
    ny_h = h1["time"].dt.tz_convert(NY_TZ)
    h1 = h1[~((h1["time"].dt.weekday >= 5) | ((ny_h.dt.weekday == 4) & (ny_h.dt.hour > 15)))].reset_index(drop=True)
    ny_h = h1["time"].dt.tz_convert(NY_TZ)
    h1["is_fri_exit"] = (ny_h.dt.weekday == 4) & (ny_h.dt.hour == 15)
    h1["ny_wd"] = ny_h.dt.weekday
    h1["ny_hr"] = ny_h.dt.hour
    h1["ny_date"] = ny_h.dt.date

    uchf = pd.read_parquet(DATA_DIR / "USDCHF_H1_2014_2026.parquet")
    uchf = uchf[uchf["time"] < CUTOFF_BLIND_OOS].set_index("time")["close"].reindex(h1["time"]).ffill()
    h1["uchf_close"] = uchf.values

    egbp = pd.read_parquet(DATA_DIR / "EURGBP_H1_2014_2026.parquet")
    egbp = egbp[egbp["time"] < CUTOFF_BLIND_OOS].set_index("time")["close"].reindex(h1["time"]).ffill()
    h1["egbp_close"] = egbp.values

    # 3. Causal Macro & COT aligned onto H1 & M15
    macro = pd.read_parquet(DATA_DIR / "global_sovereign_macro_2014_2026.parquet")
    cot = pd.read_parquet(DATA_DIR / "cftc_cot_fx_2014_2026.parquet")

    # Compute D1 & W1 causal structural features from H1 (completed prior D1/W1 bars!)
    d1 = h1.set_index("time").resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
    dc, dh, dl = d1["close"], d1["high"], d1["low"]
    dtr = np.maximum(dh - dl, np.maximum((dh - dc.shift(1)).abs(), (dl - dc.shift(1)).abs()))
    d1["d1_atr14"] = dtr.rolling(14).mean()
    d1["d1_ema20"] = dc.ewm(span=20, adjust=False).mean()
    d1["d1_ema60"] = dc.ewm(span=60, adjust=False).mean()
    d1["d1_trend_dir"] = np.where(d1["d1_ema20"] > d1["d1_ema60"], 1, -1)
    rvol = np.log(dc / dc.shift(1)).rolling(60, min_periods=20).std()
    d1["d1_z20"] = np.log(dc / dc.shift(20)) / (rvol * np.sqrt(20.0) + 1e-9)
    d1["d1_day_move_atr"] = (dc - d1["open"]) / (d1["d1_atr14"] + 1e-9)
    d1["avail_time"] = d1["time"] + pd.Timedelta(days=1)

    w1 = h1.set_index("time").resample("1W").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
    wc = w1["close"]
    w1["w1_z8"] = (wc - wc.rolling(8).mean()) / (wc.rolling(8).std() + 1e-9)
    w1["w1_ema13"] = wc.ewm(span=13, adjust=False).mean()
    w1["avail_time"] = w1["time"] + pd.Timedelta(days=1)

    # Merge D1, W1, Macro, COT onto H1
    h1 = pd.merge_asof(h1.sort_values("time"), d1[["avail_time", "d1_atr14", "d1_trend_dir", "d1_z20", "d1_day_move_atr"]].sort_values("avail_time"), left_on="time", right_on="avail_time", direction="backward").drop(columns=["avail_time"])
    h1 = pd.merge_asof(h1.sort_values("time"), w1[["avail_time", "w1_z8", "w1_ema13"]].sort_values("avail_time"), left_on="time", right_on="avail_time", direction="backward").drop(columns=["avail_time"])
    h1 = pd.merge_asof(h1.sort_values("time"), macro.sort_values("avail_time"), left_on="time", right_on="avail_time", direction="backward").drop(columns=["avail_time"])
    h1 = pd.merge_asof(h1.sort_values("time"), cot[["avail_time", "cot_eur_idx52", "cot_eur_comm_z52", "cot_eur_nc_pct"]].sort_values("avail_time"), left_on="time", right_on="avail_time", direction="backward").drop(columns=["avail_time"])
    h1 = h1.ffill().bfill()

    # Composite EURUSD Macro Score: US-EU 10Y Bond Spread + EuroStoxx/SPY + COT Spec Trend
    h1["macro_eu_score"] = (
        0.40 * h1["eu_us_bond_price_spread_z20"]
        + 0.30 * h1["eu_local_stoxx_vs_spy_z20"]
        + 0.30 * ((h1["cot_eur_idx52"] - 50.0) / 25.0)
    )

    # Also merge H1-level macro/D1/uchf onto M15 causally (`time_h1_done = time + 1h`)
    h1_for_m15 = h1[["time", "d1_atr14", "d1_trend_dir", "d1_z20", "d1_day_move_atr", "w1_z8", "macro_eu_score", "cot_eur_comm_z52", "uchf_close"]].copy()
    h1_for_m15["t_done"] = h1_for_m15["time"] + pd.Timedelta(hours=1)
    m15 = pd.merge_asof(m15.sort_values("time"), h1_for_m15.drop(columns=["time"]).sort_values("t_done"), left_on="time", right_on="t_done", direction="backward").drop(columns=["t_done"]).ffill().bfill()

    return m15, h1


def eval_trades(trades: list):
    if not trades:
        return (0, 0.0, 0.0, 0.0), (0, 0.0, 0.0, 0.0)
    df = pd.DataFrame(trades)
    df["ym"] = df["exit_time"].dt.strftime("%Y-%m")
    out = []
    for cond in [df["exit_time"] < "2022-01-01", df["exit_time"] >= "2022-01-01"]:
        sub = df[cond]
        if len(sub) == 0:
            out.append((0, 0.0, 0.0, 0.0))
            continue
        nr = float(sub["r"].sum())
        gp = float(sub[sub["r"] > 0]["r"].sum())
        gl = abs(float(sub[sub["r"] <= 0]["r"].sum()))
        pf = gp / gl if gl > 0 else 0.0
        m_grp = sub.groupby("ym")["r"].sum()
        pct_pos_m = float((m_grp > 0).mean() * 100.0) if len(m_grp) else 0.0
        out.append((len(sub), nr, pf, pct_pos_m))
    return out[0], out[1]


def run_bar_sim(df, signals, sl_dists, tp_dists, max_hold_bars, cost_px):
    """Generic causal next-bar-open simulator with MT5 EURUSD swaps (-0.7/-1.0 pts) and Fri 15:45 NY flat."""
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
    for i in range(100, n - 2):
        if i < next_i or signals[i] == 0 or fri_ex[i]:
            continue
        d = int(signals[i])
        ep = o[i + 1] + hc if d == 1 else o[i + 1] - hc
        sld = float(sl_dists[i])
        tpd = float(tp_dists[i])
        if sld <= 0 or np.isnan(sld):
            continue

        sw_r = 0.0
        rv = None
        ex_idx = min(n - 1, i + 1 + max_hold_bars)
        prev_roll_day = -1
        for k in range(i + 1, min(n, i + 1 + max_hold_bars)):
            if hrs[k] == 21 and ts.iloc[k].day != prev_roll_day:
                prev_roll_day = ts.iloc[k].day
                pts = -0.7 if d == 1 else -1.0
                mult = 3.0 if wds[k] == 2 else 1.0
                sw_r += mult * (pts * 0.00001) / sld

            if fri_ex[k]:
                ex_p = (c[k] - hc) if d == 1 else (c[k] + hc)
                rv = d * (ex_p - ep) / sld + sw_r
                ex_idx = k; break
            if d == 1:
                if (l[k] - hc) <= ep - sld:
                    rv = -1.0 + sw_r; ex_idx = k; break
                if tpd > 0 and (h[k] - hc) >= ep + tpd:
                    rv = tpd / sld + sw_r; ex_idx = k; break
            else:
                if (h[k] + hc) >= ep + sld:
                    rv = -1.0 + sw_r; ex_idx = k; break
                if tpd > 0 and (l[k] + hc) <= ep - tpd:
                    rv = tpd / sld + sw_r; ex_idx = k; break

        if rv is None:
            ex_p = (c[ex_idx] - hc) if d == 1 else (c[ex_idx] + hc)
            rv = d * (ex_p - ep) / sld + sw_r

        if ts.iloc[ex_idx] >= pd.Timestamp("2015-01-01", tz="UTC"):
            trades.append({"entry_time": ts.iloc[i + 1], "exit_time": ts.iloc[ex_idx], "dir": d, "r": rv})
        next_i = ex_idx + 1
    return trades


def build_all_eurusd_candidates(m15: pd.DataFrame, h1: pd.DataFrame):
    cands = {}

    # Precompute M15 indicators
    mc, mh, ml, mo = m15["close"].values, m15["high"].values, m15["low"].values, m15["open"].values
    mtr = np.maximum(mh - ml, np.maximum(np.abs(mh - np.roll(mc, 1)), np.abs(ml - np.roll(mc, 1))))
    matr = pd.Series(mtr).rolling(14).mean().bfill().values
    m_hr = m15["time"].dt.hour.values
    m_dt = m15["time"].dt.date.values

    # Asian box mapped onto M15
    m15_tmp = pd.DataFrame({"date": m_dt, "hr": m_hr, "high": mh, "low": ml})
    asian = m15_tmp[m15_tmp["hr"] < 7].groupby("date").agg(ahi=("high", "max"), alo=("low", "min"))
    ahi_arr = pd.Series(m_dt).map(asian["ahi"]).values
    alo_arr = pd.Series(m_dt).map(asian["alo"]).values
    arng_arr = ahi_arr - alo_arr

    # EU_01: London Open Judas False-Sweep of Asian Box (07:00-10:00 UTC) + Macro non-adverse
    sig1 = np.zeros(len(m15), dtype=np.int32)
    sl1 = np.zeros(len(m15)); tp1 = np.zeros(len(m15))
    msc_m = m15["macro_eu_score"].values
    d1_atr_m = m15["d1_atr14"].values
    used_day1 = set()
    for i in range(200, len(m15)):
        if not (7 <= m_hr[i] < 10) or m_dt[i] in used_day1 or np.isnan(arng_arr[i]):
            continue
        if not (0.20 * d1_atr_m[i] <= arng_arr[i] <= 0.65 * d1_atr_m[i]):
            continue
        # Sweep above Asian high & close back inside (and not fighting strong bullish macro > +0.8)
        if mh[i] > ahi_arr[i] + 0.00020 and mc[i] < ahi_arr[i] and mc[i] < mo[i] and msc_m[i] < 0.80:
            sig1[i] = -1
            sl1[i] = max(mh[i] - mc[i] + 0.0003, 1.2 * matr[i])
            tp1[i] = 1.8 * sl1[i]
            used_day1.add(m_dt[i])
        elif ml[i] < alo_arr[i] - 0.00020 and mc[i] > alo_arr[i] and mc[i] > mo[i] and msc_m[i] > -0.80:
            sig1[i] = 1
            sl1[i] = max(mc[i] - ml[i] + 0.0003, 1.2 * matr[i])
            tp1[i] = 1.8 * sl1[i]
            used_day1.add(m_dt[i])
    cands["EU_01_London_Judas_Asian_Sweep_M15"] = (m15, sig1, sl1, tp1, 20)

    # EU_02: Intraday M15 Bollinger/RSI Exhaustion Mean-Reversion (07:00-15:00 UTC, non-runaway D1)
    ma32 = pd.Series(mc).rolling(32).mean().bfill().values
    sd32 = pd.Series(mc).rolling(32).std().bfill().values
    mdlt = pd.Series(mc).diff()
    mr_up = mdlt.where(mdlt > 0, 0.0).rolling(14).mean().bfill()
    mr_dn = (-mdlt.where(mdlt < 0, 0.0)).rolling(14).mean().bfill()
    mrsi = (100.0 - 100.0 / (1.0 + mr_up / (mr_dn + 1e-9))).values
    d1z_m = m15["d1_z20"].values
    sig2 = np.zeros(len(m15), dtype=np.int32)
    for i in range(200, len(m15)):
        if not (7 <= m_hr[i] <= 15) or abs(d1z_m[i]) > 1.8:
            continue
        z_bb = (mc[i] - ma32[i]) / (sd32[i] + 1e-9)
        # Reversal bar after >2.2 SD stretch
        if z_bb < -2.0 and mc[i - 1] < ma32[i - 1] - 2.2 * sd32[i - 1] and mrsi[i] < 30 and mc[i] > mo[i] and msc_m[i] > -0.6:
            sig2[i] = 1
        elif z_bb > 2.0 and mc[i - 1] > ma32[i - 1] + 2.2 * sd32[i - 1] and mrsi[i] > 70 and mc[i] < mo[i] and msc_m[i] < 0.6:
            sig2[i] = -1
    cands["EU_02_M15_BB_RSI_MeanRev_MacroGated"] = (m15, sig2, 1.5 * matr, 1.8 * matr, 16)

    # Precompute H1 indicators
    hc, hh, hl, ho = h1["close"].values, h1["high"].values, h1["low"].values, h1["open"].values
    htr = np.maximum(hh - hl, np.maximum(np.abs(hh - np.roll(hc, 1)), np.abs(hl - np.roll(hc, 1))))
    hatr = pd.Series(htr).rolling(14).mean().bfill().values
    hdlt = pd.Series(hc).diff()
    hup = hdlt.where(hdlt > 0, 0.0).rolling(14).mean().bfill()
    hdn = (-hdlt.where(hdlt < 0, 0.0)).rolling(14).mean().bfill()
    hrsi = (100.0 - 100.0 / (1.0 + hup / (hdn + 1e-9))).values
    h_hr = h1["time"].dt.hour.values
    msc_h = h1["macro_eu_score"].values
    d1_dir_h = h1["d1_trend_dir"].values

    # EU_03: Transatlantic Yield/Equity/COT Macro Trend-Pullback on H1 (Buy RSI<35 turn in Bull Macro; Sell RSI>65 turn in Bear)
    sig3 = np.zeros(len(h1), dtype=np.int32)
    for i in range(200, len(h1)):
        if not (6 <= h_hr[i] <= 16):
            continue
        if msc_h[i] >= 0.35 and d1_dir_h[i] == 1 and hrsi[i - 1] < 35 and hrsi[i] > hrsi[i - 1] and hc[i] > ho[i]:
            sig3[i] = 1
        elif msc_h[i] <= -0.35 and d1_dir_h[i] == -1 and hrsi[i - 1] > 65 and hrsi[i] < hrsi[i - 1] and hc[i] < ho[i]:
            sig3[i] = -1
    cands["EU_03_H1_Macro_Yield_COT_DipBuyer"] = (h1, sig3, 1.8 * hatr, 2.4 * hatr, 36)

    # EU_04: D1/W1 + COT Commercial Hedger Extreme Mean-Reversion (VR_4w = 0.796!)
    sig4 = np.zeros(len(h1), dtype=np.int32)
    d1z_h = h1["d1_z20"].values
    comm_z = h1["cot_eur_comm_z52"].values
    lo12 = pd.Series(hl).shift(1).rolling(12).min().bfill().values
    hi12 = pd.Series(hh).shift(1).rolling(12).max().bfill().values
    for i in range(200, len(h1)):
        if not (7 <= h_hr[i] <= 16):
            continue
        # Euro stretched +1.6z over 20d AND Commercial Hedgers heavily net short (comm_z < -0.6) -> fade on 12h structure break!
        if d1z_h[i] > 1.5 and comm_z[i] < -0.60 and hc[i] < lo12[i]:
            sig4[i] = -1
        elif d1z_h[i] < -1.5 and comm_z[i] > 0.60 and hc[i] > hi12[i]:
            sig4[i] = 1
    cands["EU_04_W1_D1_COT_Commercial_Extreme_Rev"] = (h1, sig4, 2.2 * hatr, 3.3 * hatr, 72)

    # EU_05: EURUSD vs Inverse-USDCHF (Swiss Franc) 24h Statistical Arbitrage Dislocation Fade (H1)
    r_eu24 = pd.Series(np.log(hc)).diff(24)
    r_ch24 = pd.Series(np.log(h1["uchf_close"].values)).diff(24)
    # EURCHF 24h synthetic change = log(EURUSD) + log(USDCHF)! When EURCHF z-score stretches > 2.2 SD without EU-US yield shock, fade EURUSD!
    eurchf_24 = r_eu24 + r_ch24
    ec_z = ((eurchf_24 - eurchf_24.rolling(240).mean()) / (eurchf_24.rolling(240).std() + 1e-9)).fillna(0.0).values
    b5 = h1["eu_us_bond_price_spread_z5"].values
    sig5 = np.zeros(len(h1), dtype=np.int32)
    for i in range(300, len(h1)):
        if not (6 <= h_hr[i] <= 16) or abs(b5[i]) > 1.5:
            continue
        if ec_z[i] > 2.2 and hc[i] < ho[i]:
            sig5[i] = -1
        elif ec_z[i] < -2.2 and hc[i] > ho[i]:
            sig5[i] = 1
    cands["EU_05_EURUSD_vs_USDCHF_StatArb_H1"] = (h1, sig5, 1.6 * hatr, 1.8 * hatr, 24)

    # EU_06: Coiled Asian Compression (<0.35x Daily ATR) London Breakout WITH Macro + D1 Alignment (M15)
    sig6 = np.zeros(len(m15), dtype=np.int32)
    used_day6 = set()
    for i in range(200, len(m15)):
        if not (7 <= m_hr[i] < 10) or m_dt[i] in used_day6 or np.isnan(arng_arr[i]):
            continue
        if arng_arr[i] > 0.35 * d1_atr_m[i] or arng_arr[i] < 0.0008:
            continue
        if mc[i] > ahi_arr[i] and msc_m[i] >= 0.30 and m15["d1_trend_dir"].iloc[i] == 1:
            sig6[i] = 1; used_day6.add(m_dt[i])
        elif mc[i] < alo_arr[i] and msc_m[i] <= -0.30 and m15["d1_trend_dir"].iloc[i] == -1:
            sig6[i] = -1; used_day6.add(m_dt[i])
    cands["EU_06_Coiled_Asian_Macro_Breakout_M15"] = (m15, sig6, 1.8 * matr, 2.7 * matr, 32)

    # EU_07: Asian Session Post-NY Overextension Fade (00:00-02:00 UTC H1 entry -> 6h hold after >1.1x Daily ATR prior day!)
    sig7 = np.zeros(len(h1), dtype=np.int32)
    dmv = h1["d1_day_move_atr"].values
    used_d7 = set()
    for i in range(200, len(h1)):
        if h_hr[i] != 0 or h1["ny_date"].iloc[i] in used_d7:
            continue
        if dmv[i] > 1.15 and msc_h[i] < 0.50:
            sig7[i] = -1; used_d7.add(h1["ny_date"].iloc[i])
        elif dmv[i] < -1.15 and msc_h[i] > -0.50:
            sig7[i] = 1; used_d7.add(h1["ny_date"].iloc[i])
    cands["EU_07_Asian_PostNY_Overextension_Fade_H1"] = (h1, sig7, 1.4 * hatr, 1.4 * hatr, 7)

    # EU_08: FOMC (14:00 NY) + ECB Rate-Decision Thursdays (12:00-14:00 UTC >1.3x H1 ATR impulse) Drift
    fomc_set = set(pd.to_datetime(FOMC_DATES).date)
    sig8 = np.zeros(len(h1), dtype=np.int32)
    for i in range(200, len(h1)):
        is_fomc = (h1["ny_date"].iloc[i] in fomc_set) and (h1["ny_hr"].iloc[i] == 14)
        is_ecb_thu = (h1["time"].iloc[i].weekday() == 3) and (h_hr[i] in (12, 13))
        if is_fomc or is_ecb_thu:
            body = hc[i] - ho[i]
            req = 0.8 * hatr[i] if is_fomc else 1.5 * hatr[i]
            if abs(body) >= req:
                sig8[i] = 1 if body > 0 else -1
    cands["EU_08_FOMC_ECB_Impulse_Drift_H1"] = (h1, sig8, 1.8 * hatr, 3.0 * hatr, 36)

    return cands


def main():
    print("Loading strictly pre-2024 EURUSD M15/H1/D1/W1 + Sovereign Macro + COT + USDCHF...", flush=True)
    m15, h1 = load_eurusd_pre2024_universe()
    cands = build_all_eurusd_candidates(m15, h1)

    print("\n" + "=" * 134, flush=True)
    print("PHASE 3: EURUSD PAIR-SPECIFIC STRATEGY DISCOVERY (IS: 2015-2021 | VAL: 2022-2023 | BLIND OOS 2024-2026 VAULTED)", flush=True)
    print("=" * 134, flush=True)
    for cost_lbl, cost_px in [("1x Cost (0.7p + Swaps)", 0.00007), ("2x Stress (1.4p + Swaps)", 0.00014)]:
        print(f"\n--- {cost_lbl} ---", flush=True)
        print(f"  {'Strategy Candidate':<44} | {'IS(15-21) Tr / NetR / PF / %PosMo':<36} | {'VAL(22-23) Tr / NetR / PF / %PosMo'}", flush=True)
        print("  " + "-" * 124, flush=True)
        for name, (df_tf, sig, sld, tpd, mh) in cands.items():
            tr = run_bar_sim(df_tf, sig, sld, tpd, mh, cost_px)
            (ni, ri, pfi, pmi), (nv, rv, pfv, pmv) = eval_trades(tr)
            print(
                f"  {name:<44} | {ni:4d}tr / {ri:+7.1f}R / {pfi:4.2f} / {pmi:4.1f}%  | "
                f"{nv:4d}tr / {rv:+7.1f}R / {pfv:4.2f} / {pmv:4.1f}%",
                flush=True,
            )


if __name__ == "__main__":
    main()
