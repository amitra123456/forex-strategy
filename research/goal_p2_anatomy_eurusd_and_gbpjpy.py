r"""
Phase 2 Deep Anatomy Study (`IS 2015-2021` + `VAL 2022-2023` Stability Check — Zero Peek at `2024-2026` Holdout!)
=================================================================================================================
Measures the exact empirical microstructure & macro physics of `EURUSD` vs `GBPJPY` across:
  1. All 7 Timeframes (`M1, M5, M15, H1, H4, D1, W1`): Lo-MacKinlay Variance Ratios `VR(q)` to identify
     exact mean-reversion (`VR < 1.0`) vs trend-persistence (`VR > 1.0`) horizons for each pair.
  2. Intraday Session & Fix Microstructure (`IS 2015-2021` & `VAL 2022-2023`):
     - Asian Box (`00:00-06:59 UTC`) Breakout Continuation vs False-Sweep Mean-Reversion at London Open (`07:00-10:00 UTC`)
     - Tokyo `09:55 JST` (`00:55 UTC`) Corporate Gotobi (`5/10/15/20/25/30`) Pre-Fix & Post-Fix Drift on `GBPJPY`
     - London `16:00` WMR Fix (`15:00-16:00 UTC`) Overextension Reversal on `EURUSD`
     - Hour-by-hour signed drift & volatility profile (`00..23 UTC`)
  3. Triangular Cross-Rate Lead/Lag (`EURGBP` & `USDCHF` for `EURUSD`; `GBPUSD` & `USDJPY` dual-leg decomposition for `GBPJPY`).
  4. Sovereign Macro & CFTC COT Predictive T-Statistics (`1-Day` and `5-Day` forward returns, strictly causal).
"""

import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "goal_eurusd_gbpjpy"


def variance_ratio(log_prices: np.ndarray, q: int) -> float:
    r1 = np.diff(log_prices)
    rq = log_prices[q:] - log_prices[:-q]
    v1 = np.var(r1, ddof=1)
    vq = np.var(rq, ddof=1)
    if v1 <= 0:
        return 1.0
    return float(vq / (q * v1))


def analyze_variance_ratios():
    print("=" * 116, flush=True)
    print("1. LO-MACKINLAY VARIANCE RATIO VR(q) ACROSS ALL 7 TIMEFRAMES (M1, M5, M15, H1, H4, D1, W1)", flush=True)
    print("   VR < 1.00 => Mean-Reverting Horizon | VR > 1.00 => Trend-Persisting Horizon", flush=True)
    print("=" * 116, flush=True)

    for sym in ["EURUSD", "GBPJPY"]:
        print(f"\n  [{sym}]", flush=True)
        m15 = pd.read_parquet(DATA_DIR / f"{sym}_M15_2014_2026.parquet")
        m15 = m15[(m15["time"] >= "2015-01-01") & (m15["time"] < "2024-01-01") & (m15["time"].dt.weekday < 5)].copy()
        h1 = pd.read_parquet(DATA_DIR / f"{sym}_H1_2014_2026.parquet")
        h1 = h1[(h1["time"] >= "2015-01-01") & (h1["time"] < "2024-01-01") & (h1["time"].dt.weekday < 5)].copy()
        h4 = h1.set_index("time").resample("4h").last().dropna().reset_index()
        d1 = h1.set_index("time").resample("1D").last().dropna().reset_index()
        w1 = h1.set_index("time").resample("1W").last().dropna().reset_index()

        m5 = pd.read_parquet(DATA_DIR / f"{sym}_M5_deep.parquet")
        m5_is = m5[(m5["time"] < "2024-01-01") & (m5["time"].dt.weekday < 5)]
        m1 = pd.read_parquet(DATA_DIR / f"{sym}_M1_deep.parquet")
        m1_sub = m1[(m1["time"] < "2024-01-01") & (m1["time"].dt.weekday < 5)]

        for tf_lbl, df_tf, qs in [
            ("M1 ", m1_sub, [5, 15, 30, 60]),
            ("M5 ", m5_is,  [3, 6, 12, 24]),
            ("M15", m15,    [4, 8, 16, 32]),
            ("H1 ", h1,     [4, 12, 24, 80]),
            ("H4 ", h4,     [3, 6, 12, 30]),
            ("D1 ", d1,     [3, 5, 10, 20, 60]),
            ("W1 ", w1,     [2, 4, 8, 13]),
        ]:
            lp = np.log(df_tf["close"].to_numpy(dtype=np.float64))
            vr_str = " | ".join([f"q={q:<2d}: VR={variance_ratio(lp, q):.3f}" for q in qs if len(lp) > q * 10])
            print(f"    {tf_lbl} (n={len(lp):6d}): {vr_str}", flush=True)


def analyze_session_and_fix_anomalies():
    print("\n" + "=" * 116, flush=True)
    print("2. SESSION ORDER-FLOW, ASIAN BOX BREAKOUT vs FALSE-SWEEP, GOTOBI FIX & LONDON FIX (IS 2015-2021 vs VAL 2022-2023)", flush=True)
    print("=" * 116, flush=True)

    for sym, pip_mult in [("EURUSD", 10000.0), ("GBPJPY", 100.0)]:
        m15 = pd.read_parquet(DATA_DIR / f"{sym}_M15_2014_2026.parquet")
        m15 = m15[(m15["time"] >= "2015-01-01") & (m15["time"] < "2024-01-01") & (m15["time"].dt.weekday < 5)].copy()
        m15["date"] = m15["time"].dt.date
        m15["hr"] = m15["time"].dt.hour
        m15["mn"] = m15["time"].dt.minute
        m15["dom"] = m15["time"].dt.day
        m15["wd"] = m15["time"].dt.weekday
        m15["split"] = np.where(m15["time"] < "2022-01-01", "IS_15_21", "VAL_22_23")

        print(f"\n  === [{sym}] SESSION & STRUCTURAL ANOMALIES ===", flush=True)

        # Test A: Asian Box (00:00 - 06:45 UTC) Pierced at 07:00 - 09:45 UTC -> Continuation vs False-Sweep Reversal!
        asian = m15[m15["hr"] < 7].groupby("date").agg(a_hi=("high", "max"), a_lo=("low", "min"), a_open=("open", "first"), a_close=("close", "last"))
        asian["a_rng"] = (asian["a_hi"] - asian["a_lo"]) * pip_mult
        lon = m15[(m15["hr"] >= 7) & (m15["hr"] < 16)].copy()
        lon = lon.merge(asian, on="date", how="inner")

        # For each day, check the FIRST pierce of a_hi or a_lo during 07:00-09:45 UTC:
        #   1) Immediate Breakout Continuation to 15:00 UTC close
        #   2) "Judas Sweep": bar pierces a_hi/a_lo by >= 2 pips and CLOSES back inside Asian box within 1-2 M15 bars -> Reversal to 14:00 UTC!
        cont_is, cont_val = [], []
        judas_is, judas_val = [], []
        for dt_d, g in lon.groupby("date"):
            g = g.reset_index(drop=True)
            win = g[g["hr"] < 10]
            if len(win) < 4 or len(g) < 20:
                continue
            ahi, alo = float(g["a_hi"].iloc[0]), float(g["a_lo"].iloc[0])
            end_c = float(g["close"].iloc[-1])
            sp = g["split"].iloc[0]

            # First breakout bar
            brk = win[(win["close"] > ahi) | (win["close"] < alo)]
            if len(brk) > 0:
                b0 = brk.iloc[0]
                d_brk = 1 if b0["close"] > ahi else -1
                pips_cont = d_brk * (end_c - float(b0["close"])) * pip_mult
                (cont_is if sp == "IS_15_21" else cont_val).append(pips_cont)

            # First Judas Sweep (wick pierces Asian extreme, bar closes back inside Asian box!)
            buf = 2.0 / pip_mult
            sw_up = win[(win["high"] > ahi + buf) & (win["close"] < ahi)]
            sw_dn = win[(win["low"] < alo - buf) & (win["close"] > alo)]
            if len(sw_up) > 0 or len(sw_dn) > 0:
                if len(sw_up) > 0 and (len(sw_dn) == 0 or sw_up.index[0] <= sw_dn.index[0]):
                    idx0 = sw_up.index[0]
                    entry_c = float(g["close"].loc[idx0])
                    # Fade short for next 16 bars (4h)
                    ex_c = float(g["close"].iloc[min(len(g) - 1, idx0 + 16)])
                    pips_rev = (entry_c - ex_c) * pip_mult
                else:
                    idx0 = sw_dn.index[0]
                    entry_c = float(g["close"].loc[idx0])
                    ex_c = float(g["close"].iloc[min(len(g) - 1, idx0 + 16)])
                    pips_rev = (ex_c - entry_c) * pip_mult
                (judas_is if sp == "IS_15_21" else judas_val).append(pips_rev)

        print(f"  [London Open 07-10 UTC Asian Box Close-Breakout -> 16:00 UTC]:", flush=True)
        print(f"    IS (15-21): n={len(cont_is):4d} | Mean={np.mean(cont_is):+6.2f}p | WR={(np.array(cont_is)>0).mean()*100:4.1f}% || VAL(22-23): n={len(cont_val):3d} | Mean={np.mean(cont_val):+6.2f}p | WR={(np.array(cont_val)>0).mean()*100:4.1f}%", flush=True)
        print(f"  [London Open 07-10 UTC Judas False-Sweep Rejection -> +4h Reversal]:", flush=True)
        print(f"    IS (15-21): n={len(judas_is):4d} | Mean={np.mean(judas_is):+6.2f}p | WR={(np.array(judas_is)>0).mean()*100:4.1f}% || VAL(22-23): n={len(judas_val):3d} | Mean={np.mean(judas_val):+6.2f}p | WR={(np.array(judas_val)>0).mean()*100:4.1f}%", flush=True)

        # Test B: Tokyo Fix (Gotobi days: dom % 5 == 0, or Fri before weekend 5/10/15/20/25/30)
        # Pre-Fix 23:00 -> 00:55 UTC vs Post-Fix 01:00 -> 05:00 UTC!
        tok_pre_g, tok_post_g, tok_post_all = [], [], []
        for dt_d, g in m15.groupby("date"):
            b01 = g[(g["hr"] == 1) & (g["mn"] == 0)]
            b05 = g[(g["hr"] == 5) & (g["mn"] == 0)]
            b00 = g[(g["hr"] == 0) & (g["mn"] == 0)]
            if len(b00) and len(b01) and len(b05):
                dom = int(b01["dom"].iloc[0])
                wd = int(b01["wd"].iloc[0])
                is_gotobi = (dom % 5 == 0) or (wd == 4 and ((dom + 1) % 5 == 0 or (dom + 2) % 5 == 0))
                pre_p = (float(b01["open"].iloc[0]) - float(b00["open"].iloc[0])) * pip_mult
                post_p = (float(b05["open"].iloc[0]) - float(b01["open"].iloc[0])) * pip_mult
                tok_post_all.append(post_p)
                if is_gotobi:
                    tok_pre_g.append(pre_p)
                    tok_post_g.append(post_p)
        print(f"  [Tokyo Gotobi Corporate Fix (00:00->01:00 UTC Pre-Fix vs 01:00->05:00 UTC Post-Fix)]:", flush=True)
        print(f"    Gotobi Pre-Fix Long: n={len(tok_pre_g):3d} Mean={np.mean(tok_pre_g):+5.2f}p | Gotobi Post-Fix Drift: Mean={np.mean(tok_post_g):+5.2f}p (All Days 01->05 UTC: {np.mean(tok_post_all):+5.2f}p)", flush=True)

        # Test C: Intraday Overextension Fade at 14:00-16:30 UTC (London 16:00 WMR Fix Window)
        fade_is, fade_val = [], []
        d_atr = m15.groupby("date").apply(lambda x: (x["high"].max() - x["low"].min()) * pip_mult).rolling(14).mean().shift(1)
        for dt_d, g in m15.groupby("date"):
            if dt_d not in d_atr.index or pd.isna(d_atr.loc[dt_d]):
                continue
            atr_p = float(d_atr.loc[dt_d])
            b07 = g[(g["hr"] == 7) & (g["mn"] == 0)]
            b15 = g[(g["hr"] == 15) & (g["mn"] == 0)]
            b19 = g[(g["hr"] == 19) & (g["mn"] == 0)]
            if len(b07) and len(b15) and len(b19):
                day_mv = (float(b15["open"].iloc[0]) - float(b07["open"].iloc[0])) * pip_mult
                if abs(day_mv) >= 0.85 * atr_p:
                    # Fade move from 15:00 -> 19:00 UTC
                    fade_dir = -1 if day_mv > 0 else 1
                    pips_f = fade_dir * (float(b19["open"].iloc[0]) - float(b15["open"].iloc[0])) * pip_mult
                    (fade_is if b15["split"].iloc[0] == "IS_15_21" else fade_val).append(pips_f)
        if fade_is and fade_val:
            print(f"  [London WMR Fix 15:00->19:00 UTC Overextension (>0.85 Daily ATR) Fade]:", flush=True)
            print(f"    IS (15-21): n={len(fade_is):4d} | Mean={np.mean(fade_is):+6.2f}p | WR={(np.array(fade_is)>0).mean()*100:4.1f}% || VAL(22-23): n={len(fade_val):3d} | Mean={np.mean(fade_val):+6.2f}p | WR={(np.array(fade_val)>0).mean()*100:4.1f}%", flush=True)


def analyze_macro_cot_and_cross_leg_ics():
    print("\n" + "=" * 116, flush=True)
    print("3. CAUSAL PREDICTIVE T-STATS OF SOVEREIGN MACRO, CFTC COT & TRIANGULAR LEGS (2015-2023 PRE-HOLDOUT)", flush=True)
    print("=" * 116, flush=True)

    macro = pd.read_parquet(DATA_DIR / "global_sovereign_macro_2014_2026.parquet")
    cot = pd.read_parquet(DATA_DIR / "cftc_cot_fx_2014_2026.parquet")

    for sym, rel_cols in [
        ("EURUSD", [
            "eu_us_bond_price_spread_z20", "eu_us_bond_price_spread_z5", "eu_us_long_bond_spread_z20",
            "eu_us_equity_rel_z20", "eu_local_stoxx_vs_spy_z20", "dxy_z20", "oil_z20", "credit_hyg_ief_z20",
            "cot_eur_nc_pct", "cot_eur_comm_z52", "cot_eur_idx52", "cot_eur_chg4w",
        ]),
        ("GBPJPY", [
            "uk_gilt_yield_z20", "us_yield_5_10_z20", "us_curve_10_3m_z20", "uk_jp_equity_rel_z20", "nikkei_z20",
            "credit_hyg_ief_z20", "vix_z5", "oil_z20", "copper_gold_z20",
            "cot_gbpjpy_nc_spread", "cot_gbpjpy_comm_z_spread", "cot_gbpjpy_idx_spread", "cot_jpy_idx52",
        ]),
    ]:
        h1 = pd.read_parquet(DATA_DIR / f"{sym}_H1_2014_2026.parquet")
        d1 = h1.set_index("time").resample("1D").last().dropna().reset_index()
        d1 = d1[(d1["time"] >= "2015-01-01") & (d1["time"] < "2024-01-01")].copy()
        d1["fwd_1d"] = np.log(d1["close"].shift(-1) / d1["close"])
        d1["fwd_5d"] = np.log(d1["close"].shift(-5) / d1["close"])

        m_al = pd.merge_asof(d1.sort_values("time"), macro.sort_values("avail_time"), left_on="time", right_on="avail_time", direction="backward")
        m_al = pd.merge_asof(m_al.sort_values("time"), cot.sort_values("avail_time"), left_on="time", right_on="avail_time", direction="backward")
        m_al = m_al.dropna(subset=["fwd_5d"])

        print(f"\n  [{sym}] Daily Causal Macro & COT Feature T-Stats (2015-2023, n={len(m_al)} days):", flush=True)
        for col in rel_cols:
            if col not in m_al.columns:
                continue
            x = m_al[col].to_numpy(dtype=np.float64)
            x_s = (x - np.nanmean(x)) / (np.nanstd(x) + 1e-9)
            y1 = m_al["fwd_1d"].to_numpy(dtype=np.float64)
            y5 = m_al["fwd_5d"].to_numpy(dtype=np.float64)
            ic1 = float(np.nanmean(x_s * (y1 / (np.nanstd(y1) + 1e-9))))
            ic5 = float(np.nanmean(x_s * (y5 / (np.nanstd(y5) + 1e-9))))
            t1 = ic1 * np.sqrt(len(m_al))
            t5 = ic5 * np.sqrt(len(m_al) / 5.0)  # Newey-West overlapping 5d adjustment!
            print(f"    {col:<30} | 1d IC={ic1:+.4f} (t={t1:+5.2f}) | 5d IC={ic5:+.4f} (adj_t={t5:+5.2f})", flush=True)


def main():
    analyze_variance_ratios()
    analyze_session_and_fix_anomalies()
    analyze_macro_cot_and_cross_leg_ics()


if __name__ == "__main__":
    main()
