r"""
Phase 3C: Pre-2024 Structural & Macro Refinement on EURUSD & GBPJPY
(`IS: 2015-2021` | `VAL: 2022-2023` | `BLIND OOS 2024-2026` 100% UNTOUCHED!)
============================================================================
Tests high-consistency structural exits (Connors `Close > SMA(5)` dynamic mean-reversion exit)
and Sovereign Bond-Leads-FX Convergence where spread is < 1.5% of 1R (surviving 1x, 2x, AND 3x cost!):

EURUSD Candidates:
  EU_C1: H4 RSI(2) < 15 / > 85 Macro+D1 Pullback WITH Dynamic `Close >/< SMA(5)` Exit (Hard 2.5x ATR Stop)
  EU_C2: D1 RSI(2) < 20 / > 80 Pullback Inside Transatlantic Macro (`IEF/EXVM.DE` + EuroStoxx/SPY + COT), `Close >/< SMA(5)` Exit
  EU_C3: Isolated-Euro StatArb (`EURCHF` = `EURUSD*USDCHF` AND `EURGBP` both stretched > 1.8z 24h without USD shock -> H1 SMA(8) Exit)
  EU_C4: Asian Zero-Swap Counter-NY Reversion (`00:00->07:00 UTC` when NY moved >0.5x Daily ATR AGAINST `macro_eu_score`)
  EU_C5: Bond-Leads-FX Macro Convergence (`|US-EU 10Y Bond Spread z20| >= 0.9` leading lagging `EURUSD`, H4 entry, Fri Flat)
  EU_C6: H1 Connors RSI(2) < 8 / > 92 in Liquid 07-16 UTC Inside `Macro + H4 EMA50` With `Close >/< SMA(5)` Exit

GBPJPY Candidates (Alongside Validated GJ_03, GJ_05, GJ_06):
  GJ_C1: London Open (07-10 UTC) Asian-Box Breakout With Min 35p SL + Dual-Leg + UK Gilt/Oil/Yield Macro + 3x Trail
  GJ_C2: Positive-Carry Long-Only H4 RSI(2) < 18 in Bullish D1 + Macro (`>= -0.15`) With `Close > SMA(5)` Exit (+0.3 Swap!)
  GJ_C3: D1 RSI(2) < 22 Positive-Carry Bullish Dip-Buyer (`Mon-Wed` Entry -> `Close > SMA(5)` or `Fri 15:45 NY` Exit)
"""

import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.goal_p3_eurusd_strategy_discovery import (
    CUTOFF_BLIND_OOS,
    DATA_DIR,
    eval_trades,
    load_eurusd_pre2024_universe,
)
from research.goal_p4_gbpjpy_strategy_discovery import load_gbpjpy_pre2024_universe


def sim_dynamic_exit(
    df, signals, sl_dists, tp_dists, sma_exit_arr, trail_mults, max_hold_bars,
    cost_px, swap_l_pts, swap_s_pts, pt_size
):
    """
    Causal bar simulator supporting:
      - Hard broker-side SL (`ep -/+ sl_dist`)
      - Optional fixed TP (`tp_dist > 0`)
      - Optional Connors Dynamic Mean-Reversion Exit: bar `k` closes across `sma_exit_arr[k]` -> exit at bar `k+1` open!
      - Optional Chandelier trailing stop (`trail_mult > 0`)
      - Exact MT5 21:00 UTC rollover swap (incl. 3x Wednesday) & Mandatory Friday 15:45 NY flat!
    """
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
    for i in range(60, n - 3):
        if i < next_i or signals[i] == 0 or fri_ex[i]:
            continue
        d = int(signals[i])
        ep = o[i + 1] + hc if d == 1 else o[i + 1] - hc
        sld = float(sl_dists[i])
        tpd = float(tp_dists[i]) if tp_dists is not None else 0.0
        trm = float(trail_mults[i]) if trail_mults is not None else 0.0
        if sld <= 0 or np.isnan(sld):
            continue

        sl_p = ep - d * sld
        best_p = ep
        atr_u = sld / 2.5
        sw_r = 0.0
        rv = None
        ex_idx = min(n - 1, i + 1 + max_hold_bars)
        prev_roll_date = None

        for k in range(i + 1, min(n - 1, i + 1 + max_hold_bars)):
            cur_dt = ts.iloc[k].date()
            bar_sec = (ts.iloc[k] - ts.iloc[k - 1]).total_seconds()
            if (hrs[k] == 21 or (bar_sec >= 14400 and hrs[k] >= 20) or bar_sec >= 80000) and cur_dt != prev_roll_date:
                if not fri_ex[k]:
                    prev_roll_date = cur_dt
                    pts = swap_l_pts if d == 1 else swap_s_pts
                    mult = 3.0 if wds[k] == 2 else 1.0
                    sw_r += mult * (pts * pt_size) / sld

            # 1. Hard SL / Fixed TP check on bar k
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

            # 2. Friday 15:45 NY flat
            if fri_ex[k]:
                ex_p = (c[k] - hc) if d == 1 else (c[k] + hc)
                rv = d * (ex_p - ep) / sld + sw_r
                ex_idx = k; break

            # 3. Causal Connors Dynamic SMA Exit: bar k closes across SMA -> exit at bar k+1 OPEN!
            if sma_exit_arr is not None and not np.isnan(sma_exit_arr[k]):
                if (d == 1 and c[k] > sma_exit_arr[k]) or (d == -1 and c[k] < sma_exit_arr[k]):
                    ex_p = (o[k + 1] - hc) if d == 1 else (o[k + 1] + hc)
                    rv = d * (ex_p - ep) / sld + sw_r
                    ex_idx = k + 1; break

        if rv is None:
            ex_p = (c[ex_idx] - hc) if d == 1 else (c[ex_idx] + hc)
            rv = d * (ex_p - ep) / sld + sw_r

        if ts.iloc[ex_idx] >= pd.Timestamp("2015-01-01", tz="UTC"):
            trades.append({"entry_time": ts.iloc[i + 1], "exit_time": ts.iloc[ex_idx], "dir": d, "r": rv})
        next_i = ex_idx + 1
    return trades


def calc_rsi(c: np.ndarray, n: int = 2) -> np.ndarray:
    d = pd.Series(c).diff()
    up = d.where(d > 0, 0.0).ewm(alpha=1.0 / n, adjust=False).mean()
    dn = (-d.where(d < 0, 0.0)).ewm(alpha=1.0 / n, adjust=False).mean()
    return (100.0 - 100.0 / (1.0 + up / (dn + 1e-9))).bfill().to_numpy()


def main():
    _, eu_h1 = load_eurusd_pre2024_universe()
    gj_m15, gj_h1, gj_h4 = load_gbpjpy_pre2024_universe()

    # Build EURUSD H4 & NY-Day D1 from eu_h1
    eu_h4 = eu_h1.set_index("time").resample("4h").agg({
        "open": "first", "high": "max", "low": "min", "close": "last",
        "is_fri_exit": "max", "d1_atr14": "last", "d1_trend_dir": "last",
        "d1_z20": "last", "macro_eu_score": "last", "eu_us_bond_price_spread_z20": "last",
    }).dropna(subset=["close"]).reset_index()

    eu_d1 = eu_h1.groupby("ny_date", as_index=False).agg(
        time=("time", "last"), open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
        is_fri_exit=("is_fri_exit", "max"), d1_trend_dir=("d1_trend_dir", "last"),
        macro_eu_score=("macro_eu_score", "last"), bond_z20=("eu_us_bond_price_spread_z20", "last"),
    ).sort_values("time").reset_index(drop=True)

    # --- EURUSD CANDIDATES ---
    eu_cands = {}

    # EU_C1: H4 Wilder RSI(2) < 15 / > 85 Inside Macro+D1 Trend, Exit at Close >/< SMA(5), Hard 2.5x ATR Stop
    c4, h4h, l4 = eu_h4["close"].values, eu_h4["high"].values, eu_h4["low"].values
    tr4 = np.maximum(h4h - l4, np.maximum(np.abs(h4h - np.roll(c4, 1)), np.abs(l4 - np.roll(c4, 1))))
    atr4 = pd.Series(tr4).rolling(14).mean().bfill().values
    sma5_4 = pd.Series(c4).rolling(5).mean().values
    rsi2_4 = calc_rsi(c4, 2)
    ema50_4 = pd.Series(c4).ewm(span=50, adjust=False).mean().values
    sig_c1 = np.zeros(len(eu_h4), dtype=np.int32)
    for i in range(60, len(eu_h4)):
        if eu_h4["time"].iloc[i].weekday() > 3: continue
        if c4[i] > ema50_4[i] and eu_h4["macro_eu_score"].iloc[i] >= 0.15 and rsi2_4[i] < 15.0:
            sig_c1[i] = 1
        elif c4[i] < ema50_4[i] and eu_h4["macro_eu_score"].iloc[i] <= -0.15 and rsi2_4[i] > 85.0:
            sig_c1[i] = -1
    eu_cands["EU_C1_H4_WilderRSI2_Macro_SMA5Exit"] = (eu_h4, sig_c1, 2.5 * atr4, None, sma5_4, None, 18)

    # EU_C2: D1 Wilder RSI(2) < 20 / > 80 Inside Macro + EMA50, Mon-Wed Entry, SMA(5) or Fri 15:45 Exit
    cd, hd, ld = eu_d1["close"].values, eu_d1["high"].values, eu_d1["low"].values
    trd = np.maximum(hd - ld, np.maximum(np.abs(hd - np.roll(cd, 1)), np.abs(ld - np.roll(cd, 1))))
    atrd = pd.Series(trd).rolling(14).mean().bfill().values
    sma5_d = pd.Series(cd).rolling(5).mean().values
    ema50_d = pd.Series(cd).ewm(span=50, adjust=False).mean().values
    rsi2_d = calc_rsi(cd, 2)
    sig_c2 = np.zeros(len(eu_d1), dtype=np.int32)
    for i in range(60, len(eu_d1)):
        if eu_d1["time"].iloc[i].weekday() > 2: continue  # Mon-Wed close -> Tue-Thu open!
        if cd[i] > ema50_d[i] and eu_d1["macro_eu_score"].iloc[i] >= 0.10 and rsi2_d[i] < 20.0:
            sig_c2[i] = 1
        elif cd[i] < ema50_d[i] and eu_d1["macro_eu_score"].iloc[i] <= -0.10 and rsi2_d[i] > 80.0:
            sig_c2[i] = -1
    eu_cands["EU_C2_D1_WilderRSI2_Macro_SMA5Exit"] = (eu_d1, sig_c2, 2.2 * atrd, None, sma5_d, None, 5)

    # EU_C3: Isolated-Euro StatArb (`EURCHF` & `EURGBP` BOTH stretched > 1.6z over 24h -> EURUSD isolated spike fade to H1 SMA(10)!)
    hc, hh, hl, ho = eu_h1["close"].values, eu_h1["high"].values, eu_h1["low"].values, eu_h1["open"].values
    htr = np.maximum(hh - hl, np.maximum(np.abs(hh - np.roll(hc, 1)), np.abs(hl - np.roll(hc, 1))))
    hatr = pd.Series(htr).rolling(20).mean().bfill().values
    sma10_h = pd.Series(hc).rolling(10).mean().values
    euchf_r = pd.Series(np.log(hc * eu_h1["uchf_close"].values)).diff(24)
    eugbp_r = pd.Series(np.log(eu_h1["egbp_close"].values)).diff(24)
    z_echf = ((euchf_r - euchf_r.rolling(240).mean()) / (euchf_r.rolling(240).std() + 1e-9)).fillna(0.0).values
    z_egbp = ((eugbp_r - eugbp_r.rolling(240).mean()) / (eugbp_r.rolling(240).std() + 1e-9)).fillna(0.0).values
    h_hr = eu_h1["time"].dt.hour.values
    h_wd = eu_h1["time"].dt.weekday.values
    sig_c3 = np.zeros(len(eu_h1), dtype=np.int32)
    for i in range(260, len(eu_h1)):
        if not (6 <= h_hr[i] <= 16) or h_wd[i] > 3: continue
        if z_echf[i] > 1.6 and z_egbp[i] > 1.2 and hc[i] < sma10_h[i] + 3.0 * hatr[i] and hc[i] < ho[i]:
            sig_c3[i] = -1
        elif z_echf[i] < -1.6 and z_egbp[i] < -1.2 and hc[i] > sma10_h[i] - 3.0 * hatr[i] and hc[i] > ho[i]:
            sig_c3[i] = 1
    eu_cands["EU_C3_IsolatedEuro_CHF_GBP_StatArb_SMA10"] = (eu_h1, sig_c3, 2.2 * hatr, None, sma10_h, None, 24)

    # EU_C4: Asian Zero-Swap Counter-NY Reversion (00:00->07:00 UTC when NY 13-21 UTC moved >0.5x Daily ATR AGAINST Macro!)
    ny_mv8 = pd.Series(hc).diff(8).fillna(0.0).values  # At 00:00 UTC, diff(8) = 16:00->00:00 UTC NY move; diff(11) = 13:00->00:00 UTC!
    ny_mv11 = pd.Series(hc).diff(11).fillna(0.0).values
    d1a_h = eu_h1["d1_atr14"].values
    msc_h = eu_h1["macro_eu_score"].values
    sig_c4 = np.zeros(len(eu_h1), dtype=np.int32)
    for i in range(200, len(eu_h1)):
        if h_hr[i] == 0 and h_wd[i] <= 4:
            # Macro bullish (>= +0.25), yet NY dumped EURUSD by > 0.45x Daily ATR -> Buy Asian reversion 01:00->07:00 UTC!
            if msc_h[i] >= 0.25 and ny_mv11[i] <= -0.45 * d1a_h[i]:
                sig_c4[i] = 1
            elif msc_h[i] <= -0.25 and ny_mv11[i] >= 0.45 * d1a_h[i]:
                sig_c4[i] = -1
    eu_cands["EU_C4_Asian_CounterNY_MacroReversion_00_07"] = (eu_h1, sig_c4, 1.8 * hatr, 1.8 * hatr, None, None, 7)

    # EU_C5: Bond-Leads-FX Macro Convergence (`US-EU 10Y Bond Spread` moved strongly, `EURUSD` lagged behind!)
    bz20 = eu_h4["eu_us_bond_price_spread_z20"].values
    ez20 = eu_h4["d1_z20"].values
    hi12_4 = pd.Series(h4h).shift(1).rolling(12).max().bfill().values
    lo12_4 = pd.Series(l4).shift(1).rolling(12).min().bfill().values
    sig_c5 = np.zeros(len(eu_h4), dtype=np.int32)
    for i in range(100, len(eu_h4)):
        if eu_h4["time"].iloc[i].weekday() > 3: continue
        # US-EU bond spread strongly bullish EUR (bz20 >= +0.85), EURUSD hasn't caught up yet (ez20 < +0.60), breaks 12-bar H4 high
        if bz20[i] >= 0.85 and ez20[i] < 0.60 and c4[i] > hi12_4[i]:
            sig_c5[i] = 1
        elif bz20[i] <= -0.85 and ez20[i] > -0.60 and c4[i] < lo12_4[i]:
            sig_c5[i] = -1
    eu_cands["EU_C5_BondLeadsFX_Convergence_H4"] = (eu_h4, sig_c5, 2.2 * atr4, 3.0 * atr4, None, None, 20)

    # EU_C6: H1 Wilder RSI(2) < 8 / > 92 in 07-16 UTC Inside `Macro + H4 EMA50` With `Close >/< SMA(6)` Exit
    ema200_h = pd.Series(hc).ewm(span=200, adjust=False).mean().values  # 200 H1 = 50 H4!
    rsi2_h = calc_rsi(hc, 2)
    sma6_h = pd.Series(hc).rolling(6).mean().values
    sig_c6 = np.zeros(len(eu_h1), dtype=np.int32)
    for i in range(220, len(eu_h1)):
        if not (7 <= h_hr[i] <= 16) or h_wd[i] > 3: continue
        if hc[i] > ema200_h[i] and msc_h[i] >= 0.20 and rsi2_h[i] < 8.0:
            sig_c6[i] = 1
        elif hc[i] < ema200_h[i] and msc_h[i] <= -0.20 and rsi2_h[i] > 92.0:
            sig_c6[i] = -1
    eu_cands["EU_C6_H1_WilderRSI2_Macro_SMA6Exit"] = (eu_h1, sig_c6, 2.5 * hatr, None, sma6_h, None, 30)

    print("=" * 136, flush=True)
    print("PHASE 3C — EURUSD REFINED DISCOVERY (IS: 2015-2021 | VAL: 2022-2023 | 2024-26 VAULTED | 1x=0.7p, 2x=1.4p, 3x=2.1p)", flush=True)
    print("=" * 136, flush=True)
    for clbl, cpx in [("1x (0.7p)", 0.00007), ("2x (1.4p)", 0.00014), ("3x (2.1p)", 0.00021)]:
        print(f"\n--- EURUSD @ {clbl} + Actual MT5 Swaps ---", flush=True)
        for nm, (df_t, sg, sld, tpd, sma_e, trm, mh) in eu_cands.items():
            tr = sim_dynamic_exit(df_t, sg, sld, tpd, sma_e, trm, mh, cpx, -0.7, -1.0, 0.00001)
            (ni, ri, pfi, pmi), (nv, rv, pfv, pmv) = eval_trades(tr)
            print(f"  {nm:<44} | IS: {ni:4d}tr {ri:+7.1f}R PF={pfi:4.2f} PosMo={pmi:4.1f}% || VAL: {nv:3d}tr {rv:+6.1f}R PF={pfv:4.2f} PosMo={pmv:4.1f}%", flush=True)

    # --- GBPJPY ADDITIONAL POSITIVE-CARRY & H1 LONDON BREAKOUT REFINEMENTS ---
    gj_cands = {}
    gc4, gh4, gl4 = gj_h4["close"].values, gj_h4["high"].values, gj_h4["low"].values
    gtr4 = np.maximum(gh4 - gl4, np.maximum(np.abs(gh4 - np.roll(gc4, 1)), np.abs(gl4 - np.roll(gc4, 1))))
    gatr4 = pd.Series(gtr4).rolling(14).mean().bfill().values
    gsma5_4 = pd.Series(gc4).rolling(5).mean().values
    gema50_4 = pd.Series(gc4).ewm(span=50, adjust=False).mean().values
    grsi2_4 = calc_rsi(gc4, 2)

    # GJ_C1: H1 London Open (07-09 UTC) Breakout of Asian Box (Min SL 0.35 = 35p!) + Dual-Leg + Macro
    ghc, ghh, ghl, gho = gj_h1["close"].values, gj_h1["high"].values, gj_h1["low"].values, gj_h1["open"].values
    ghtr = np.maximum(ghh - ghl, np.maximum(np.abs(ghh - np.roll(ghc, 1)), np.abs(ghl - np.roll(ghc, 1))))
    ghatr = pd.Series(ghtr).rolling(20).mean().bfill().values
    gh_dt = gj_h1["time"].dt.date.values
    gh_hr = gj_h1["time"].dt.hour.values
    tmp_ga = pd.DataFrame({"date": gh_dt, "hr": gh_hr, "high": ghh, "low": ghl})
    g_as = tmp_ga[tmp_ga["hr"] < 7].groupby("date").agg(ahi=("high", "max"), alo=("low", "min"))
    gahi = pd.Series(gh_dt).map(g_as["ahi"]).values
    galo = pd.Series(gh_dt).map(g_as["alo"]).values
    garng = gahi - galo
    sig_gj1 = np.zeros(len(gj_h1), dtype=np.int32)
    used_gj1 = set()
    for i in range(200, len(gj_h1)):
        if gh_hr[i] in (7, 8, 9) and gh_dt[i] not in used_gj1 and not np.isnan(garng[i]):
            if not (0.20 * gj_h1["d1_atr14"].iloc[i] <= garng[i] <= 0.65 * gj_h1["d1_atr14"].iloc[i]):
                continue
            if ghc[i] > gahi[i] and gj_h1["gu_ret4"].iloc[i] > 0 and gj_h1["uj_ret4"].iloc[i] > -0.0005 and gj_h1["macro_gj_score"].iloc[i] > -0.20:
                sig_gj1[i] = 1; used_gj1.add(gh_dt[i])
            elif ghc[i] < galo[i] and gj_h1["gu_ret4"].iloc[i] < 0 and gj_h1["uj_ret4"].iloc[i] < 0.0005 and gj_h1["macro_gj_score"].iloc[i] < 0.0:
                sig_gj1[i] = -1; used_gj1.add(gh_dt[i])
    sl_gj1 = np.maximum(0.35, np.maximum(0.85 * garng, 1.8 * ghatr))
    gj_cands["GJ_C1_H1_London_AsianBreak_Min35pSL"] = (gj_h1, sig_gj1, sl_gj1, 2.5 * sl_gj1, None, None, 10)

    # GJ_C2: Positive-Carry Long-Only H4 Wilder RSI(2) < 18 in Bull EMA50 + Macro, Exit at Close > SMA(5) (+0.3 Swap!)
    sig_gj2 = np.zeros(len(gj_h4), dtype=np.int32)
    for i in range(60, len(gj_h4)):
        if gj_h4["time"].iloc[i].weekday() > 3: continue
        if gc4[i] > gema50_4[i] and gj_h4["macro_gj_score"].iloc[i] >= -0.15 and grsi2_4[i] < 18.0:
            sig_gj2[i] = 1
    gj_cands["GJ_C2_H4_LongOnly_PositiveCarry_RSI2_SMA5"] = (gj_h4, sig_gj2, 2.5 * gatr4, None, gsma5_4, None, 18)

    print("\n" + "=" * 136, flush=True)
    print("PHASE 4B — GBPJPY REFINED DISCOVERY (IS: 2015-2021 | VAL: 2022-2023 | 2024-26 VAULTED | 1x=1.6p, 2x=3.2p, 3x=4.8p)", flush=True)
    print("=" * 136, flush=True)
    for clbl, cpx in [("1x (1.6p)", 0.016), ("2x (3.2p)", 0.032), ("3x (4.8p)", 0.048)]:
        print(f"\n--- GBPJPY @ {clbl} + Actual MT5 Swaps (+0.3/-2.2) ---", flush=True)
        for nm, (df_t, sg, sld, tpd, sma_e, trm, mh) in gj_cands.items():
            tr = sim_dynamic_exit(df_t, sg, sld, tpd, sma_e, trm, mh, cpx, +0.3, -2.2, 0.001)
            (ni, ri, pfi, pmi), (nv, rv, pfv, pmv) = eval_trades(tr)
            print(f"  {nm:<44} | IS: {ni:4d}tr {ri:+7.1f}R PF={pfi:4.2f} PosMo={pmi:4.1f}% || VAL: {nv:3d}tr {rv:+6.1f}R PF={pfv:4.2f} PosMo={pmv:4.1f}%", flush=True)


if __name__ == "__main__":
    main()
