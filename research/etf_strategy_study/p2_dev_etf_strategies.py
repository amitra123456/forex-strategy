r"""
Phase 2: Dev Feature Anatomy & All 8 Pre-Registered US ETF Strategies (12 Dev ETFs, 2013-01 -> 2022-12)
========================================================================================================
Strictly truncates all data at <= 2022-12-31 and loads ONLY the 12 Dev ETFs BEFORE computing anything!
Evaluates:
  - Signal-to-cost geometry across all 12 Dev ETFs
  - 4 Family A Intra-Week Swing Strategies (A1..A4, flat Friday 15:45 NY)
  - 4 Family B Pure M15 Intraday Strategies (B1..B4, flat daily 15:45 NY)
  - Benchmarks: VOO Total Return B&H, EW 12-Dev Total Return B&H, Exposure-Matched VOO, Vol-Targeted VOO
  - Cost robustness across 0x (diag), 1x (7 bps RT), 2x (14 bps RT), and 3x (21 bps RT)

Locks top Family A and top Family B candidates strictly from Dev results -> phase2_etf_dev_summary.json.
"""

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.etf_strategy_study.etf_sim_core import (
    AlignedETFSimulator,
    DATA_DIR,
    DEV_ETFS,
    build_causal_daily_decision_table,
    build_total_return_benchmarks,
    load_etf_universe,
    summary_metrics,
)
from research.etf_strategy_study.etf_signals import (
    build_a1_signals,
    build_a2_signals,
    build_a3_xs_signals,
    build_a4_ml_signals,
    build_b1_gap_fade_signals,
    build_b2_first30m_mom_signals,
    build_b3_orb30_vwap_signals,
    build_b4_late_day_mom_signals,
    map_events_to_simulator,
)

DEV_START = "2013-01-02"
DEV_END = "2022-12-31"
A4_START = "2015-01-02"


def bench_row(r: pd.Series, ref_r: pd.Series, name: str) -> dict:
    r_al, b_al = r.align(ref_r, join="inner")
    eq = (1.0 + r_al).cumprod()
    yrs = max((eq.index[-1] - eq.index[0]).days / 365.25, 0.05)
    cagr = (float(eq.iloc[-1]) ** (1.0 / yrs) - 1.0) * 100.0
    mdd = float(((eq.cummax() - eq) / eq.cummax() * 100.0).max())
    sr = float(r_al.mean() / (r_al.std() + 1e-12) * np.sqrt(252.0))
    t_sr = float(r_al.mean() / (r_al.std() / np.sqrt(len(r_al)) + 1e-12))
    cov = np.cov(r_al.values, b_al.values, ddof=1)
    beta = float(cov[0, 1] / cov[1, 1]) if b_al.var() > 1e-12 else 0.0
    resid = r_al - beta * b_al
    alpha = float(resid.mean() * 252.0 * 100.0)
    t_al = float(resid.mean() / (resid.std(ddof=1) / np.sqrt(len(resid)) + 1e-12))
    return {
        "name": name, "cagr": cagr, "mdd": mdd, "sr": sr, "t_sr": t_sr,
        "beta": beta, "alpha_ann": alpha, "t_alpha": t_al,
    }


def main():
    t0 = time.time()
    print("=" * 134, flush=True)
    print("PHASE 2: DEV ETF ANATOMY & 8 PRE-REGISTERED STRATEGIES (12 DEV ETFs | 2013-01-02 -> 2022-12-31 ONLY)", flush=True)
    print("=" * 134, flush=True)

    # Load STRICTLY DEV_ETFS and STRICTLY <= 2022-12-31!
    bars_m15, divs_map, vix_df, specs = load_etf_universe(DEV_ETFS, tf="M15", max_date_ny=DEV_END)
    daily_tables = build_causal_daily_decision_table(bars_m15, vix_df, DEV_ETFS)

    # 1. Signal-to-Cost Geometry
    print("\n--- 1. SIGNAL-TO-COST GEOMETRY ACROSS 12 DEV ETFs (2013-01 -> 2022-12 | 1x RT Cost >= 7.0 bps) ---", flush=True)
    print(f"  {'ETF':<5} | {'Days':>5} | {'MedD1_ATR%':>10} | {'MedM15_TR%':>10} | {'1x_RT_Cost':>10} | {'Cost/D1_ATR':>11} | {'Cost/M15_TR':>11}", flush=True)
    print("  " + "-" * 80, flush=True)
    for sym in DEV_ETFS:
        tab = daily_tables[sym].loc[DEV_START:DEV_END]
        d1_atr_pct = float((tab["atr14_prev"] / tab["d_close"]).median() * 100.0)
        df = bars_m15[sym]
        df_sub = df[(df["ny_date"] >= DEV_START) & (df["ny_date"] <= DEV_END)]
        m15_tr_pct = float(((df_sub["high"] - df_sub["low"]) / df_sub["close"]).median() * 100.0)
        pt = float(specs[sym]["point"])
        sp_bps = (df_sub["spread"].to_numpy(dtype=np.float64) * pt / np.maximum(df_sub["close"].to_numpy(dtype=np.float64), 1e-9)) * 10000.0
        rt_bps = float(np.median(2.0 * (np.maximum(1.5, 0.5 * sp_bps) + 2.0)))
        c_d1 = (rt_bps / 100.0) / max(d1_atr_pct, 1e-9) * 100.0
        c_m15 = (rt_bps / 100.0) / max(m15_tr_pct, 1e-9) * 100.0
        print(
            f"  {sym:<5} | {len(tab):5d} | {d1_atr_pct:9.3f}% | {m15_tr_pct:9.3f}% | {rt_bps:7.2f}bps | {c_d1:10.2f}% | {c_m15:10.2f}%",
            flush=True,
        )

    # 2. Build simulators for 2013-2022 & matched 2015-2022 (for A4 expanding ML)
    sim_dev = AlignedETFSimulator(bars_m15, divs_map, specs, DEV_ETFS, DEV_START, DEV_END, daily_tables)
    sim_a4 = AlignedETFSimulator(bars_m15, divs_map, specs, DEV_ETFS, A4_START, DEV_END, daily_tables)

    bench_1322 = build_total_return_benchmarks(DEV_ETFS, DEV_START, DEV_END, DEV_END, cost_mult=1.0)
    bench_1522 = build_total_return_benchmarks(DEV_ETFS, A4_START, DEV_END, DEV_END, cost_mult=1.0)
    voo_1322 = bench_1322["voo_r"]
    ew_1322 = bench_1322["ew_r"]
    voo_1522 = bench_1522["voo_r"]

    builders = [
        ("A1_RSI2_TREND_PULLBACK",      "A", sim_dev, voo_1322, build_a1_signals(bars_m15, daily_tables, DEV_ETFS)),
        ("A2_IBS_PULLBACK_LONG",        "A", sim_dev, voo_1322, build_a2_signals(bars_m15, daily_tables, DEV_ETFS)),
        ("A3_XS_SECTOR_REVERSAL_LS",    "A", sim_dev, voo_1322, build_a3_xs_signals(bars_m15, daily_tables, DEV_ETFS)),
        ("A4_ML_PULLBACK_FILTER_1522",  "A", sim_a4,  voo_1522, build_a4_ml_signals(bars_m15, daily_tables, DEV_ETFS)),
        ("A1_RSI2_MATCHED_1522",        "REF", sim_a4, voo_1522, build_a1_signals(bars_m15, daily_tables, DEV_ETFS)),
        ("B1_GAP_FADE_M15",             "B", sim_dev, voo_1322, build_b1_gap_fade_signals(bars_m15, daily_tables, DEV_ETFS)),
        ("B2_FIRST30M_MOMENTUM_M15",    "B", sim_dev, voo_1322, build_b2_first30m_mom_signals(bars_m15, daily_tables, DEV_ETFS)),
        ("B3_ORB30_VWAP_TREND_M15",     "B", sim_dev, voo_1322, build_b3_orb30_vwap_signals(bars_m15, daily_tables, DEV_ETFS)),
        ("B4_LATE_DAY_INTRADAY_MOM",    "B", sim_dev, voo_1322, build_b4_late_day_mom_signals(bars_m15, daily_tables, DEV_ETFS)),
    ]

    print("\n" + "=" * 144, flush=True)
    print("PHASE 2 DEV RESULTS TABLE (12 DEV ETFs | UNLEVERED <= 1.0x GROSS | FRIDAY 15:45 NY FLAT | 0x/1x/2x/3x ECN + DIVS + BORROW)", flush=True)
    print("=" * 144, flush=True)
    print(
        f"  {'Strategy':<28} | {'Tr':>5} | {'WR':>5} | {'PF':>4} | {'0xCAGR':>7} | {'1xCAGR':>7} | {'2xCAGR':>7} | {'3xCAGR':>7} | "
        f"{'MDD':>6} | {'SR(1x)':>6} ({'t':>5}) | {'Beta':>5} | {'Alpha(t)':>13} | {'Exp%':>5} | {'Turn':>6}",
        flush=True,
    )
    print("  " + "-" * 138, flush=True)

    dev_records = []
    best_eq_1x = {}
    for nm, fam, sim_obj, voo_ref, (ent, ex, meta) in builders:
        arrays = map_events_to_simulator(ent, ex, sim_obj)
        e_sig, x_sig, sl_px, tp_px, sl_dt, tp_dt, p_sc = arrays
        kw = dict(
            max_hold_days=meta["max_hold_days"],
            intraday_only=meta["intraday_only"],
            max_concurrent=meta["max_concurrent"],
            slot_weight=meta["slot_weight"],
            priority_scores=p_sc,
        )
        eq0, t0_df, d0 = sim_obj.simulate(e_sig, x_sig, sl_px, tp_px, sl_dt, tp_dt, cost_mult=0.0, **kw)
        eq1, t1_df, d1 = sim_obj.simulate(e_sig, x_sig, sl_px, tp_px, sl_dt, tp_dt, cost_mult=1.0, **kw)
        eq2, t2_df, d2 = sim_obj.simulate(e_sig, x_sig, sl_px, tp_px, sl_dt, tp_dt, cost_mult=2.0, **kw)
        eq3, t3_df, d3 = sim_obj.simulate(e_sig, x_sig, sl_px, tp_px, sl_dt, tp_dt, cost_mult=3.0, **kw)

        m0 = summary_metrics(eq0, t0_df, d0, voo_ref, nm)
        m1 = summary_metrics(eq1, t1_df, d1, voo_ref, nm)
        m2 = summary_metrics(eq2, t2_df, d2, voo_ref, nm)
        m3 = summary_metrics(eq3, t3_df, d3, voo_ref, nm)
        assert m1["rec_diff"] < 1e-8, f"{nm} NAV diff mismatch: {m1['rec_diff']}"
        assert m0["rec_diff"] < 1e-8 and m2["rec_diff"] < 1e-8 and m3["rec_diff"] < 1e-8

        print(
            f"  {nm:<28} | {m1['trades']:5d} | {m1['wr']:4.1f}% | {m1['pf']:4.2f} | "
            f"{m0['cagr']:+6.2f}% | {m1['cagr']:+6.2f}% | {m2['cagr']:+6.2f}% | {m3['cagr']:+6.2f}% | "
            f"{m1['mdd']:5.2f}% | {m1['sr']:+6.2f} ({m1['t_sr']:+5.2f}) | {m1['beta']:+5.2f} | "
            f"{m1['alpha_ann']:+5.2f}%({m1['t_alpha']:+4.2f}) | {m1['avg_exp_pct']:4.1f}% | {m1['turn_x']:5.1f}x",
            flush=True,
        )
        dev_records.append({"name": nm, "family": fam, "m0": m0, "m1": m1, "m2": m2, "m3": m3})
        best_eq_1x[nm] = (eq1, m1, voo_ref)

    # Lock top Family A and top Family B by 1x Sharpe (breaking ties with 2x SR) strictly on Dev
    fam_a = [r for r in dev_records if r["family"] == "A"]
    fam_b = [r for r in dev_records if r["family"] == "B"]
    best_a = max(fam_a, key=lambda r: (r["m1"]["sr"], r["m2"]["sr"]))
    best_b = max(fam_b, key=lambda r: (r["m1"]["sr"], r["m2"]["sr"]))

    print("\n--- DEV BENCHMARK COMPARISONS (TOTAL RETURN WITH DIVIDENDS) ---", flush=True)
    for b_obj in [
        bench_row(voo_1322, voo_1322, "VOO Total Return B&H (2013-2022)"),
        bench_row(ew_1322,  voo_1322, "EW 12-Dev ETF Total Return B&H (2013-2022)"),
        bench_row(voo_1522, voo_1522, "VOO Total Return B&H (2015-2022 for A4)"),
    ]:
        print(
            f"  {b_obj['name']:<44} | CAGR={b_obj['cagr']:+6.2f}% | MDD={b_obj['mdd']:5.2f}% | "
            f"SR={b_obj['sr']:+5.2f} (t={b_obj['t_sr']:+5.2f}) | Beta={b_obj['beta']:+5.2f} | Alpha={b_obj['alpha_ann']:+5.2f}%",
            flush=True,
        )

    for top_rec in [best_a, best_b]:
        tnm = top_rec["name"]
        eq_s, m1, v_ref = best_eq_1x[tnm]
        r_s = eq_s.pct_change().fillna(0.0)
        v_al = v_ref.reindex(r_s.index).fillna(0.0)
        exp_frac = max(0.01, m1["avg_exp_pct"] / 100.0)
        r_exp_voo = v_al * exp_frac
        rv20 = v_al.rolling(20, min_periods=10).std().shift(1).bfill() * np.sqrt(252.0)
        s_vol = float(r_s.std() * np.sqrt(252.0))
        r_vol_voo = v_al * (s_vol / (rv20 + 1e-9)).clip(0.0, 1.5)
        for bo in [
            bench_row(r_exp_voo, v_al, f"Exp-Matched VOO ({m1['avg_exp_pct']:.1f}% exp for {tnm})"),
            bench_row(r_vol_voo, v_al, f"Vol-Targeted VOO ({s_vol*100:.1f}% vol for {tnm})"),
        ]:
            print(
                f"  {bo['name']:<62} | CAGR={bo['cagr']:+6.2f}% | MDD={bo['mdd']:5.2f}% | "
                f"SR={bo['sr']:+5.2f} (t={bo['t_sr']:+5.2f}) | Beta={bo['beta']:+5.2f}",
                flush=True,
            )

    out_summary = {
        "dev_window": [DEV_START, DEV_END],
        "locked_best_family_a": best_a["name"],
        "locked_best_family_b": best_b["name"],
        "trials_count": 8,
        "dev_records": dev_records,
    }
    with open(DATA_DIR / "phase2_etf_dev_summary.json", "w", encoding="utf-8") as f:
        json.dump(out_summary, f, indent=2)

    print(
        f"\nLOCKED CANDIDATES FROM DEV -> Family A: {best_a['name']} (1x SR={best_a['m1']['sr']:+.2f}, CAGR={best_a['m1']['cagr']:+.2f}%) | "
        f"Family B: {best_b['name']} (1x SR={best_b['m1']['sr']:+.2f}, CAGR={best_b['m1']['cagr']:+.2f}%)",
        flush=True,
    )
    print(f"Phase 2 finished cleanly in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
