r"""
Phase 3B: EURUSD Deep H1 / H4 / D1 / W1 + Cross-Rate (GBPUSD, USDCHF, EURGBP) + Sovereign Macro/COT Discovery
(`IS 2015-2021` -> `VAL 2022-2023` — Zero Peek at `2024-2026` Blind Holdout!)
=============================================================================================================
Why Phase 3A showed M15 EURUSD strategies lose at 2x spread: M15 ATR is 6-9 pips, so 1.4p spread eats 15-20% of 1R!
Phase 3B moves up to H1, H4, D1, and W1 structural & cross-rate horizons (stops = 25 to 90 pips -> spread < 2-3% of 1R)
aligned with Phase 2's two mathematical EURUSD laws:
  Law 1: `VR < 1.0` on H1(24-80h), H4(24h-5d), D1(20d=0.81), and W1(4w=0.796) -> False-breakouts & stretched swings MEAN-REVERT!
  Law 2: Short 2-4 day catalyst impulses (`D1 q=3 VR=1.003`) persist ONLY when US-EU 10Y Bond Spread (`IEF/EXVM.DE`),
         EuroStoxx/SPY, and CFTC Euro COT align!

Tests 8 Deeper EURUSD H1 / H4 / W1 Candidates (`IS 2015-2021` & `VAL 2022-2023`, 1x=0.7p & 2x=1.4p + MT5 Swaps + Fri 15:45 NY Flat):
  EU_09: H4 Bollinger/RSI Mean-Reversion in Non-Shock Regimes (`VR_H4 = 0.919`, 45-70p stops!)
  EU_10: H1 40h Donchian FALSE-Breakout Rejection (`Pierce 40h High/Low & Close Back Inside` when `|trend_z| < 0.6`!)
  EU_11: H4 Transatlantic Macro + D1 Regime Breakout (`40-bar H4` breakout ONLY when `|macro_eu_score| >= 0.45`, 3.5x ATR trail)
  EU_12: European Bloc Cross-Rate Convergence (`EURUSD` vs `0.5*GBPUSD - 0.5*USDCHF` 24h Z-score > 2.0 SD reversion on H1)
  EU_13: Turn-of-Week Monday/Tuesday Mean-Reversion of Stretched Prior-Week (`W1`) Move (`VR_W1 = 0.796`!)
  EU_14: H4 Connors RSI(2) Pullback Inside Macro + D1 Regime (`Buy H4 RSI2 < 12` in Bull Macro+D1; `Sell RSI2 > 88` in Bear)
  EU_15: NY Overlap (`12:00-15:00 UTC`) Breakout of London Morning Box (`07-12 UTC`) Confirmed by US-EU Bond Spread + D1
  EU_16: Quiet Asian Drift (`00:00->06:00 UTC` Long/Short With `macro_eu_score` — Zero Overnight Rollover Swap!)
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

from research.goal_p3_eurusd_strategy_discovery import (
    CUTOFF_BLIND_OOS,
    DATA_DIR,
    NY_TZ,
    eval_trades,
    load_eurusd_pre2024_universe,
)


def sim_eu_with_trail(df, signals, sl_dists, tp_dists, trail_mults, max_hold_bars, cost_px):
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
    for i in range(120, n - 2):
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
        atr_u = sld / 2.0
        sw_r = 0.0
        rv = None
        ex_idx = min(n - 1, i + 1 + max_hold_bars)
        prev_roll_day = -1

        for k in range(i + 1, min(n, i + 1 + max_hold_bars)):
            if (hrs[k] == 21 or (hrs[k] >= 20 and (ts.iloc[k] - ts.iloc[k - 1]).total_seconds() >= 14400)) and ts.iloc[k].day != prev_roll_day:
                prev_roll_day = ts.iloc[k].day
                pts = -0.7 if d == 1 else -1.0
                mult = 3.0 if wds[k] == 2 else 1.0
                sw_r += mult * (pts * 0.00001) / sld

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


def main():
    _, h1 = load_eurusd_pre2024_universe()
    gu_h1 = pd.read_parquet(DATA_DIR / "GBPUSD_H1_2014_2026.parquet")
    gu_h1 = gu_h1[gu_h1["time"] < CUTOFF_BLIND_OOS].set_index("time")["close"].reindex(h1["time"]).ffill()
    h1["gu_close"] = gu_h1.values

    # Build H4 from H1
    h4 = h1.set_index("time").resample("4h").agg({
        "open": "first", "high": "max", "low": "min", "close": "last",
        "is_fri_exit": "max", "d1_atr14": "last", "d1_trend_dir": "last",
        "d1_z20": "last", "w1_z8": "last", "macro_eu_score": "last",
        "eu_us_bond_price_spread_z20": "last", "cot_eur_comm_z52": "last",
    }).dropna(subset=["close"]).reset_index()

    # Compute prior completed Weekly (`W1`) return in ATRs mapped onto H1
    w1_df = h1.set_index("time").resample("1W").agg({"open": "first", "close": "last", "high": "max", "low": "min"}).dropna().reset_index()
    w_rng = (w1_df["high"] - w1_df["low"]).rolling(13).mean().bfill()
    w1_df["prev_wk_stretch"] = (w1_df["close"] - w1_df["open"]) / (w_rng + 1e-9)
    w1_df["avail_t"] = w1_df["time"] + pd.Timedelta(hours=2)
    h1 = pd.merge_asof(h1.sort_values("time"), w1_df[["avail_t", "prev_wk_stretch"]].sort_values("avail_t"), left_on="time", right_on="avail_t", direction="backward").drop(columns=["avail_t"]).ffill().bfill()

    hc, hh, hl, ho = h1["close"].values, h1["high"].values, h1["low"].values, h1["open"].values
    htr = np.maximum(hh - hl, np.maximum(np.abs(hh - np.roll(hc, 1)), np.abs(hl - np.roll(hc, 1))))
    hatr = pd.Series(htr).rolling(20).mean().bfill().values
    h_hr = h1["time"].dt.hour.values
    h_wd = h1["time"].dt.weekday.values
    msc_h = h1["macro_eu_score"].values
    d1z_h = h1["d1_z20"].values
    z_h = np.zeros(len(h1))

    c4, h4h, l4, o4 = h4["close"].values, h4["high"].values, h4["low"].values, h4["open"].values
    tr4 = np.maximum(h4h - l4, np.maximum(np.abs(h4h - np.roll(c4, 1)), np.abs(l4 - np.roll(c4, 1))))
    atr4 = pd.Series(tr4).rolling(14).mean().bfill().values
    z_4 = np.zeros(len(h4))

    cands = {}

    # EU_09: H4 Bollinger (20, 2.0 SD) Exhaustion Mean-Reversion in Non-Runaway Macro (`|macro_eu_score| < 0.75`)
    ma20_4 = pd.Series(c4).rolling(20).mean().bfill().values
    sd20_4 = pd.Series(c4).rolling(20).std().bfill().values
    sig9 = np.zeros(len(h4), dtype=np.int32)
    for i in range(120, len(h4)):
        if h4["time"].iloc[i].weekday() > 3 or abs(h4["macro_eu_score"].iloc[i]) > 0.75:
            continue
        if l4[i] < ma20_4[i] - 2.1 * sd20_4[i] and c4[i] > o4[i] and c4[i] > ma20_4[i] - 2.0 * sd20_4[i]:
            sig9[i] = 1
        elif h4h[i] > ma20_4[i] + 2.1 * sd20_4[i] and c4[i] < o4[i] and c4[i] < ma20_4[i] + 2.0 * sd20_4[i]:
            sig9[i] = -1
    cands["EU_09_H4_Bollinger_MeanRev_NonShock"] = (h4, sig9, 1.8 * atr4, 2.0 * atr4, z_4, 18)

    # EU_10: H1 40h Donchian FALSE-Breakout Rejection (Inverse of 80h Breakout on Mean-Reverting EURUSD!)
    hi40 = pd.Series(hh).shift(1).rolling(40).max().bfill().values
    lo40 = pd.Series(hl).shift(1).rolling(40).min().bfill().values
    sig10 = np.zeros(len(h1), dtype=np.int32)
    for i in range(200, len(h1)):
        if not (7 <= h_hr[i] <= 16) or h_wd[i] > 3 or abs(d1z_h[i]) > 1.2:
            continue
        if hh[i] > hi40[i] and hc[i] < hi40[i] and hc[i] < ho[i] and msc_h[i] < 0.50:
            sig10[i] = -1
        elif hl[i] < lo40[i] and hc[i] > lo40[i] and hc[i] > ho[i] and msc_h[i] > -0.50:
            sig10[i] = 1
    cands["EU_10_H1_40h_Donchian_FalseBreak_Fade"] = (h1, sig10, 2.0 * hatr, 2.4 * hatr, z_h, 30)

    # EU_11: H4 Transatlantic Sovereign Yield/Equity/COT Macro Regime Breakout (`30-bar H4` + `|macro_eu_score| >= 0.45`)
    hi30_4 = pd.Series(h4h).shift(1).rolling(30).max().bfill().values
    lo30_4 = pd.Series(l4).shift(1).rolling(30).min().bfill().values
    sig11 = np.zeros(len(h4), dtype=np.int32)
    for i in range(120, len(h4)):
        if h4["time"].iloc[i].weekday() > 3:
            continue
        if c4[i] > hi30_4[i] and h4["macro_eu_score"].iloc[i] >= 0.45 and h4["d1_trend_dir"].iloc[i] == 1:
            sig11[i] = 1
        elif c4[i] < lo30_4[i] and h4["macro_eu_score"].iloc[i] <= -0.45 and h4["d1_trend_dir"].iloc[i] == -1:
            sig11[i] = -1
    cands["EU_11_H4_SovereignMacro_30b_Trend_Trail"] = (h4, sig11, 2.2 * atr4, z_4, np.full(len(h4), 3.5), 30)

    # EU_12: European Currency Bloc Relative-Value StatArb (`EURUSD` vs Synthetic `0.5*GBPUSD - 0.5*USDCHF` 24h Z > 2.0)
    r_eu = pd.Series(np.log(hc)).diff(24)
    r_syn = 0.5 * pd.Series(np.log(h1["gu_close"].values)).diff(24) - 0.5 * pd.Series(np.log(h1["uchf_close"].values)).diff(24)
    spread24 = r_eu - r_syn
    sp_z = ((spread24 - spread24.rolling(240).mean()) / (spread24.rolling(240).std() + 1e-9)).fillna(0.0).values
    sig12 = np.zeros(len(h1), dtype=np.int32)
    for i in range(300, len(h1)):
        if not (6 <= h_hr[i] <= 16) or h_wd[i] > 3:
            continue
        if sp_z[i] > 2.0 and hc[i] < ho[i] and msc_h[i] < 0.60:
            sig12[i] = -1
        elif sp_z[i] < -2.0 and hc[i] > ho[i] and msc_h[i] > -0.60:
            sig12[i] = 1
    cands["EU_12_EuroBloc_GBP_CHF_StatArb_H1"] = (h1, sig12, 2.0 * hatr, 2.2 * hatr, z_h, 28)

    # EU_13: Turn-of-Week Monday/Tuesday Reversal of Stretched Prior-Week (`W1`) Candle (`VR_W1 = 0.796`!)
    wk_st = h1["prev_wk_stretch"].values
    sig13 = np.zeros(len(h1), dtype=np.int32)
    used_wk = set()
    for i in range(200, len(h1)):
        iso_yw = h1["time"].iloc[i].isocalendar()[:2]
        if h_wd[i] in (0, 1) and (7 <= h_hr[i] <= 12) and iso_yw not in used_wk:
            if wk_st[i] > 1.15 and hc[i] < ho[i] and msc_h[i] < 0.60:
                sig13[i] = -1; used_wk.add(iso_yw)
            elif wk_st[i] < -1.15 and hc[i] > ho[i] and msc_h[i] > -0.60:
                sig13[i] = 1; used_wk.add(iso_yw)
    cands["EU_13_TurnOfWeek_W1_Overextension_Rev_H1"] = (h1, sig13, 2.5 * hatr, 3.0 * hatr, z_h, 60)

    # EU_14: H4 Connors RSI(2) Pullback Inside Transatlantic Macro + D1 Trend
    d4 = pd.Series(c4).diff()
    rsi2_4 = (100.0 - 100.0 / (1.0 + d4.where(d4 > 0, 0.0).rolling(2).mean().bfill() / ((-d4.where(d4 < 0, 0.0)).rolling(2).mean().bfill() + 1e-9))).values
    sig14 = np.zeros(len(h4), dtype=np.int32)
    for i in range(120, len(h4)):
        if h4["time"].iloc[i].weekday() > 3:
            continue
        if h4["d1_trend_dir"].iloc[i] == 1 and h4["macro_eu_score"].iloc[i] >= 0.25 and rsi2_4[i] < 12.0:
            sig14[i] = 1
        elif h4["d1_trend_dir"].iloc[i] == -1 and h4["macro_eu_score"].iloc[i] <= -0.25 and rsi2_4[i] > 88.0:
            sig14[i] = -1
    cands["EU_14_H4_Connors_RSI2_Macro_Pullback"] = (h4, sig14, 2.0 * atr4, 2.2 * atr4, z_4, 15)

    # EU_15: NY Overlap (12-15 UTC) Breakout of London Morning Range (07-11 UTC) Confirmed by US-EU Bond Spread + D1
    h_dt = h1["time"].dt.date.values
    tmp_l = pd.DataFrame({"date": h_dt, "hr": h_hr, "high": hh, "low": hl})
    lon_box = tmp_l[(tmp_l["hr"] >= 7) & (tmp_l["hr"] <= 11)].groupby("date").agg(lhi=("high", "max"), llo=("low", "min"))
    lhi_h = pd.Series(h_dt).map(lon_box["lhi"]).values
    llo_h = pd.Series(h_dt).map(lon_box["llo"]).values
    sig15 = np.zeros(len(h1), dtype=np.int32)
    used15 = set()
    for i in range(200, len(h1)):
        if h_hr[i] in (12, 13, 14) and h_wd[i] <= 3 and h_dt[i] not in used15 and not np.isnan(lhi_h[i]):
            if hc[i] > lhi_h[i] and msc_h[i] >= 0.35 and h1["d1_trend_dir"].iloc[i] == 1:
                sig15[i] = 1; used15.add(h_dt[i])
            elif hc[i] < llo_h[i] and msc_h[i] <= -0.35 and h1["d1_trend_dir"].iloc[i] == -1:
                sig15[i] = -1; used15.add(h_dt[i])
    cands["EU_15_NY_Overlap_BondSpread_Breakout_H1"] = (h1, sig15, 2.0 * hatr, 3.0 * hatr, z_h, 28)

    # EU_16: Quiet Asian Session Macro-Aligned Drift (00:00->06:00 UTC Long when Macro>0.3, Zero Rollover Swap!)
    sig16 = np.zeros(len(h1), dtype=np.int32)
    for i in range(200, len(h1)):
        if h_hr[i] == 0 and h_wd[i] <= 4:
            if msc_h[i] >= 0.40 and d1z_h[i] < 1.5:
                sig16[i] = 1
            elif msc_h[i] <= -0.40 and d1z_h[i] > -1.5:
                sig16[i] = -1
    cands["EU_16_Asian_00_06UTC_Macro_Drift_ZeroSwap"] = (h1, sig16, 1.8 * hatr, 2.0 * hatr, z_h, 6)

    print("=" * 134, flush=True)
    print("PHASE 3B: EURUSD DEEP H1 / H4 / W1 + CROSS-RATE + MACRO DISCOVERY (IS: 2015-2021 | VAL: 2022-2023 | 2024-26 VAULTED)", flush=True)
    print("=" * 134, flush=True)
    for cost_lbl, cost_px in [("1x Cost (0.7p + Swaps)", 0.00007), ("2x Stress (1.4p + Swaps)", 0.00014)]:
        print(f"\n--- {cost_lbl} ---", flush=True)
        print(f"  {'Strategy Candidate':<44} | {'IS(15-21) Tr / NetR / PF / %PosMo':<36} | {'VAL(22-23) Tr / NetR / PF / %PosMo'}", flush=True)
        print("  " + "-" * 124, flush=True)
        for name, (df_tf, sig, sld, tpd, trm, mh) in cands.items():
            tr = sim_eu_with_trail(df_tf, sig, sld, tpd, trm, mh, cost_px)
            (ni, ri, pfi, pmi), (nv, rv, pfv, pmv) = eval_trades(tr)
            print(
                f"  {name:<44} | {ni:4d}tr / {ri:+7.1f}R / {pfi:4.2f} / {pmi:4.1f}%  | "
                f"{nv:4d}tr / {rv:+7.1f}R / {pfv:4.2f} / {pmv:4.1f}%",
                flush=True,
            )


if __name__ == "__main__":
    main()
