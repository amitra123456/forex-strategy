r"""
Phase 3: Unlock Untouched ETF Holdouts ONCE & Complete Due-Diligence Audit Protocol
====================================================================================
Unlocks the 10 Holdout ETFs (VTI, VTV, VUG, VFH, VIS, VCR, SOXX, TIP, SLV, EWJ) and the
2023-01-01 -> 2026-11-19 out-of-time window ONCE with ZERO parameter tuning.

Evaluates locked Phase 2 candidates (Family A & Family B) across:
  1. All 4 Dev & Holdout slices at 0x, 1x, 2x, 3x costs + 2013-2019 / 2020 COVID / 2022 Bear / 2023-2026 regimes
  2. Exact Cash+Shares NAV bookkeeping reconciliation (assert < 1e-8)
  3. Exact M5 intrabar verification (~2021-10 -> 2026-11)
  4. Full OLS factor attribution vs VOO B&H, EW 12-ETF B&H, Exposure-Matched VOO, Vol-Targeted VOO
  5. Deflated Sharpe Ratio (N=8 trials) with skew & kurtosis adjustment
  6. Parameter sensitivity (+-20%), SMA200 removal, Friday 15:45 flat removal, & L/S decomposition
  7. 50x Circular Shift, 50x Random Long-Only Entry, and 50x Random Sign-Flip Placebos
  8. Tail risk, best-10-days removal, per-ETF concentration, & 5%/yr overnight financing sensitivity
"""

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.etf_strategy_study.etf_sim_core import (
    AlignedETFSimulator,
    DATA_DIR,
    DEV_ETFS,
    HOLDOUT_ETFS,
    build_causal_daily_decision_table,
    build_total_return_benchmarks,
    load_etf_universe,
    summary_metrics,
)
from research.etf_strategy_study.etf_signals import (
    build_a1_signals,
    build_a3_xs_signals,
    build_b2_first30m_mom_signals,
    map_events_to_simulator,
)

DEV_START = "2013-01-02"
DEV_END = "2022-12-31"
HO_START = "2023-01-01"
HO_END = "2026-11-19"


def subperiod_bench_metrics(r_strat: pd.Series, r_voo: pd.Series, name: str, s_dt: str, e_dt: str) -> dict:
    rs = r_strat.loc[s_dt:e_dt]
    rb = r_voo.reindex(rs.index).fillna(0.0)
    eq = (1.0 + rs).cumprod()
    yrs = max((eq.index[-1] - eq.index[0]).days / 365.25, 0.05) if len(eq) > 1 else 0.1
    cagr = (float(eq.iloc[-1]) ** (1.0 / yrs) - 1.0) * 100.0 if len(eq) else 0.0
    mdd = float(((eq.cummax() - eq) / eq.cummax() * 100.0).max()) if len(eq) else 0.0
    sr = float(rs.mean() / (rs.std() + 1e-12) * np.sqrt(252.0)) if len(rs) > 2 else 0.0
    t_sr = float(rs.mean() / (rs.std() / np.sqrt(len(rs)) + 1e-12)) if len(rs) > 2 else 0.0
    cov = np.cov(rs.values, rb.values, ddof=1) if len(rs) > 10 else np.zeros((2, 2))
    beta = float(cov[0, 1] / cov[1, 1]) if rb.var() > 1e-12 else 0.0
    resid = rs - beta * rb
    alpha = float(resid.mean() * 252.0 * 100.0)
    t_al = float(resid.mean() / (resid.std(ddof=1) / np.sqrt(len(resid)) + 1e-12)) if len(resid) > 5 else 0.0
    print(
        f"    {name:<38} | CAGR={cagr:+6.2f}% | MDD={mdd:5.2f}% | SR={sr:+5.2f} (t={t_sr:+5.2f}) | "
        f"Beta={beta:+5.2f} | Alpha={alpha:+6.2f}% (t={t_al:+5.2f})",
        flush=True,
    )
    return {"name": name, "cagr": cagr, "mdd": mdd, "sr": sr, "t_sr": t_sr, "beta": beta, "alpha": alpha, "t_alpha": t_al}


def build_locked_events(cand_name: str, bars_m15: dict, daily_tables: dict, etfs: list):
    if cand_name == "A1_RSI2_TREND_PULLBACK":
        return build_a1_signals(bars_m15, daily_tables, etfs)
    elif cand_name == "B2_FIRST30M_MOMENTUM_M15":
        return build_b2_first30m_mom_signals(bars_m15, daily_tables, etfs)
    else:
        raise ValueError(f"Unexpected locked candidate: {cand_name}")


def main():
    t0_all = time.time()
    print("=" * 136, flush=True)
    print("PHASE 3: UNLOCKING UNTOUCHED ETF HOLDOUTS ONCE & COMPLETE DUE-DILIGENCE AUDIT", flush=True)
    print("=" * 136, flush=True)

    with open(DATA_DIR / "phase2_etf_dev_summary.json", "r", encoding="utf-8") as f:
        p2_meta = json.load(f)
    cand_a = p2_meta["locked_best_family_a"]
    cand_b = p2_meta["locked_best_family_b"]
    print(f"Locked from Phase 2 -> Family A: {cand_a} | Family B: {cand_b}", flush=True)

    # Load Dev & Holdout universes strictly separated
    bars_dev_15, divs_dev, vix_full, specs = load_etf_universe(DEV_ETFS, tf="M15", max_date_ny=HO_END)
    daily_dev = build_causal_daily_decision_table(bars_dev_15, vix_full, DEV_ETFS)

    bars_ho_15, divs_ho, _, _ = load_etf_universe(HOLDOUT_ETFS, tf="M15", max_date_ny=HO_END)
    daily_ho = build_causal_daily_decision_table(bars_ho_15, vix_full, HOLDOUT_ETFS)

    bench_dev_full = build_total_return_benchmarks(DEV_ETFS, DEV_START, HO_END, HO_END, cost_mult=1.0)
    bench_ho_full = build_total_return_benchmarks(HOLDOUT_ETFS, DEV_START, HO_END, HO_END, cost_mult=1.0)
    voo_full_r = bench_dev_full["voo_r"]
    ew_dev_r = bench_dev_full["ew_r"]
    ew_ho_r = bench_ho_full["ew_r"]

    # Build simulators per slice
    slices = [
        ("12 Dev ETFs | 2023-01..2026-11 (Time Hold)",     DEV_ETFS,     bars_dev_15, divs_dev, daily_dev, HO_START,  HO_END,  voo_full_r),
        ("10 Untouched ETFs | 2013-01..2022-12 (Pair Hold)", HOLDOUT_ETFS, bars_ho_15,  divs_ho,  daily_ho,  DEV_START, DEV_END, voo_full_r),
        ("10 Untouched ETFs | 2023-01..2026-11 (Dbl Hold)",  HOLDOUT_ETFS, bars_ho_15,  divs_ho,  daily_ho,  HO_START,  HO_END,  voo_full_r),
        ("12 Dev ETFs | Full 2013-01..2026-11 (Combined)",   DEV_ETFS,     bars_dev_15, divs_dev, daily_dev, DEV_START, HO_END,  voo_full_r),
    ]
    sim_cache = {}
    for s_nm, etf_l, bm, dm, dtb, s_dt, e_dt, _ in slices:
        sim_cache[s_nm] = AlignedETFSimulator(bm, dm, specs, etf_l, s_dt, e_dt, dtb)

    print("\n--- PART 1: UNTOUCHED HOLDOUT EVALUATIONS (0x / 1x / 2x / 3x ECN + DIVS + BORROW, ZERO TUNING) ---", flush=True)
    holdout_results = {}
    eq_a1_dev_full = {}
    t_a1_full_1x = None

    for cname in [cand_a, cand_b]:
        print(f"\n  [Locked Candidate: {cname}]", flush=True)
        ent_dev, ex_dev, meta_dev = build_locked_events(cname, bars_dev_15, daily_dev, DEV_ETFS)
        ent_ho, ex_ho, meta_ho = build_locked_events(cname, bars_ho_15, daily_ho, HOLDOUT_ETFS)

        for s_nm, etf_l, _, _, _, s_dt, e_dt, v_ref in slices:
            sim_obj = sim_cache[s_nm]
            ent = ent_dev if etf_l is DEV_ETFS else ent_ho
            ex = ex_dev if etf_l is DEV_ETFS else ex_ho
            meta = meta_dev if etf_l is DEV_ETFS else meta_ho
            e_sig, x_sig, sl_px, tp_px, sl_dt, tp_dt, p_sc = map_events_to_simulator(ent, ex, sim_obj)
            kw = dict(
                max_hold_days=meta["max_hold_days"],
                intraday_only=meta["intraday_only"],
                max_concurrent=meta["max_concurrent"],
                slot_weight=meta["slot_weight"],
                priority_scores=p_sc,
            )
            eq0, t0, d0 = sim_obj.simulate(e_sig, x_sig, sl_px, tp_px, sl_dt, tp_dt, cost_mult=0.0, **kw)
            eq1, t1, d1 = sim_obj.simulate(e_sig, x_sig, sl_px, tp_px, sl_dt, tp_dt, cost_mult=1.0, **kw)
            eq2, t2, d2 = sim_obj.simulate(e_sig, x_sig, sl_px, tp_px, sl_dt, tp_dt, cost_mult=2.0, **kw)
            eq3, t3, d3 = sim_obj.simulate(e_sig, x_sig, sl_px, tp_px, sl_dt, tp_dt, cost_mult=3.0, **kw)

            m0 = summary_metrics(eq0, t0, d0, v_ref)
            m1 = summary_metrics(eq1, t1, d1, v_ref)
            m2 = summary_metrics(eq2, t2, d2, v_ref)
            m3 = summary_metrics(eq3, t3, d3, v_ref)
            assert m1["rec_diff"] < 1e-8 and m0["rec_diff"] < 1e-8

            print(
                f"    {s_nm:<48} | Tr={m1['trades']:4d} WR={m1['wr']:4.1f}% PF={m1['pf']:4.2f} | "
                f"CAGR(0x/1x/2x/3x)=({m0['cagr']:+6.2f}%/{m1['cagr']:+6.2f}%/{m2['cagr']:+6.2f}%/{m3['cagr']:+6.2f}%) | "
                f"MDD={m1['mdd']:5.1f}% | SR={m1['sr']:+5.2f}(t={m1['t_sr']:+4.2f}) Alpha={m1['alpha_ann']:+5.2f}%",
                flush=True,
            )
            holdout_results[f"{cname}__{s_nm}"] = {"m0": m0, "m1": m1, "m2": m2, "m3": m3}

            if cname == cand_a and "Full 2013-01..2026-11" in s_nm:
                eq_a1_dev_full = {0: eq0, 1: eq1, 2: eq2, 3: eq3}
                t_a1_full_1x = t1
                d_a1_full_1x = d1
                m_a1_full_1x = m1

    # PART 2: EXACT M5 INTRABAR REPLAY VERIFICATION (overlapping M5 history on 12 Dev ETFs)
    print("\n--- PART 2: EXACT M5 INTRABAR VERIFICATION (OVERLAPPING M5 SPAN ACROSS ALL 12 DEV ETFs) ---", flush=True)
    m5_start_common = max(specs[s]["m5_start"] for s in DEV_ETFS)
    # Bump 1 calendar day to avoid partial boundary day
    m5_start_dt = (pd.Timestamp(m5_start_common) + pd.Timedelta(days=2)).strftime("%Y-%m-%d")
    bars_dev_m5, _, _, _ = load_etf_universe(DEV_ETFS, tf="M5", max_date_ny=HO_END)
    sim_15_ov = AlignedETFSimulator(bars_dev_15, divs_dev, specs, DEV_ETFS, m5_start_dt, HO_END, daily_dev)
    sim_5_ov = AlignedETFSimulator(bars_dev_m5, divs_dev, specs, DEV_ETFS, m5_start_dt, HO_END, daily_dev)

    m5_checks = {}
    for cname in [cand_a, cand_b]:
        ent, ex, meta = build_locked_events(cname, bars_dev_15, daily_dev, DEV_ETFS)
        kw = dict(max_hold_days=meta["max_hold_days"], intraday_only=meta["intraday_only"], max_concurrent=meta["max_concurrent"], slot_weight=meta["slot_weight"])
        e15, x15, slp15, tpp15, sld15, tpd15, sc15 = map_events_to_simulator(ent, ex, sim_15_ov)
        e5, x5, slp5, tpp5, sld5, tpd5, sc5 = map_events_to_simulator(ent, ex, sim_5_ov)
        eq15, tr15, dg15 = sim_15_ov.simulate(e15, x15, slp15, tpp15, sld15, tpd15, cost_mult=1.0, priority_scores=sc15, **kw)
        eq5, tr5, dg5 = sim_5_ov.simulate(e5, x5, slp5, tpp5, sld5, tpd5, cost_mult=1.0, priority_scores=sc5, **kw)
        mm15 = summary_metrics(eq15, tr15, dg15, voo_full_r)
        mm5 = summary_metrics(eq5, tr5, dg5, voo_full_r)
        print(
            f"  {cname:<26} ({m5_start_dt}..{HO_END}) | M15: Tr={mm15['trades']:4d} WR={mm15['wr']:4.1f}% CAGR={mm15['cagr']:+6.2f}% SR={mm15['sr']:+5.2f} Diff={mm15['rec_diff']:.1e} "
            f"|| M5: Tr={mm5['trades']:4d} WR={mm5['wr']:4.1f}% CAGR={mm5['cagr']:+6.2f}% SR={mm5['sr']:+5.2f} Diff={mm5['rec_diff']:.1e}",
            flush=True,
        )
        m5_checks[cname] = {"window": [m5_start_dt, HO_END], "m15": mm15, "m5": mm5}

    # PART 3: DUE-DILIGENCE AUDIT ON LOCKED FAMILY A CANDIDATE (`A1_RSI2_TREND_PULLBACK`, Full 2013-2026)
    print(f"\n--- PART 3: COMPLETE DUE-DILIGENCE AUDIT ON {cand_a} (12 DEV ETFs, 2013-01 -> 2026-11) ---", flush=True)
    print(
        f"  Bookkeeping Reconciliation (1x): EndMTM={d_a1_full_1x['end_nav_mtm']:.6f} | "
        f"Realized={d_a1_full_1x['end_realized_eq']:.6f} | ReconciledTrades={d_a1_full_1x['reconciled_from_trades']:.6f} | "
        f"Diff={d_a1_full_1x['reconcile_diff']:.2e} | Fees={d_a1_full_1x['tot_fees']:.4f} | Divs={d_a1_full_1x['tot_div_cash']:+.4f}",
        flush=True,
    )

    r_a1 = {c: eq_a1_dev_full[c].pct_change().fillna(0.0) for c in [0, 1, 2, 3]}
    exp_frac_a1 = max(0.01, m_a1_full_1x["avg_exp_pct"] / 100.0)
    r_exp_voo = voo_full_r * exp_frac_a1
    s_vol_a1 = float(r_a1[1].std() * np.sqrt(252.0))
    rv20_voo = voo_full_r.rolling(20, min_periods=10).std().shift(1).bfill() * np.sqrt(252.0)
    r_vol_voo = voo_full_r * (s_vol_a1 / (rv20_voo + 1e-9)).clip(0.0, 1.5)

    bench_tables = {}
    for reg_nm, s_dt, e_dt in [
        ("FULL 2013-01..2026-11 (13.9 Yrs)", DEV_START, HO_END),
        ("SUB-1 DEV 2013-01..2022-12",       DEV_START, DEV_END),
        ("SUB-2 2020 COVID CRASH/RECOVERY",  "2020-01-01", "2020-12-31"),
        ("SUB-3 2022 EQUITY+BOND BEAR",      "2022-01-01", "2022-12-31"),
        ("SUB-4 HOLDOUT 2023-01..2026-11",   HO_START, HO_END),
    ]:
        print(f"\n  === BENCHMARKS: {reg_nm} ===", flush=True)
        rows_b = []
        for b_lbl, b_ser in [
            (f"{cand_a} (0x Diag)", r_a1[0]),
            (f"{cand_a} (1x ECN)",  r_a1[1]),
            (f"{cand_a} (2x ECN)",  r_a1[2]),
            (f"{cand_a} (3x ECN)",  r_a1[3]),
            ("Bench: VOO Total Return B&H", voo_full_r),
            ("Bench: EW 12-Dev ETF Total Ret B&H", ew_dev_r),
            (f"Base: Exp-Matched VOO ({m_a1_full_1x['avg_exp_pct']:.1f}% exp)", r_exp_voo),
            (f"Base: Vol-Targeted VOO ({s_vol_a1*100:.1f}% vol)", r_vol_voo),
        ]:
            rows_b.append(subperiod_bench_metrics(b_ser, voo_full_r, b_lbl, s_dt, e_dt))
        bench_tables[reg_nm] = rows_b

    # Deflated Sharpe Ratio across N = 8 trials (A1..A4, B1..B4)
    r1_d = r_a1[1]
    sr_ann = float(r1_d.mean() / (r1_d.std() + 1e-12) * np.sqrt(252.0))
    sr_d = sr_ann / np.sqrt(252.0)
    skew_v = float(stats.skew(r1_d.values))
    kurt_v = float(stats.kurtosis(r1_d.values, fisher=False))
    N_trials = 8
    emc = 0.5772156649
    sr0_d = np.sqrt(1.0 / len(r1_d)) * ((1 - emc) * stats.norm.ppf(1.0 - 1.0 / N_trials) + emc * stats.norm.ppf(1.0 - 1.0 / (N_trials * np.e)))
    dsr_z = (sr_d - sr0_d) * np.sqrt(len(r1_d) - 1) / np.sqrt(max(1.0 - skew_v * sr_d + ((kurt_v - 1.0) / 4.0) * (sr_d ** 2), 1e-9))
    dsr_prob = float(stats.norm.cdf(dsr_z) * 100.0)
    print(f"\n  [DEFLATED SHARPE (N={N_trials} trials)]: Obs SR={sr_ann:+.3f} vs Expected Max Null SR={sr0_d*np.sqrt(252):+.3f} | Skew={skew_v:+.2f} Kurt={kurt_v:.1f} | DSR Z={dsr_z:+.3f} -> Prob={dsr_prob:.1f}%", flush=True)

    # PART 4: PARAMETER SENSITIVITY, COMPONENT ABLATIONS & FRIDAY FLAT DIAGNOSTIC
    print(f"\n--- PART 4: PARAMETER SENSITIVITY & ABLATIONS ({cand_a} & A3 DECOMP, 12 DEV ETFs, 1x COST) ---", flush=True)
    sim_full = sim_cache["12 Dev ETFs | Full 2013-01..2026-11 (Combined)"]
    sim_dev_only = AlignedETFSimulator(bars_dev_15, divs_dev, specs, DEV_ETFS, DEV_START, DEV_END, daily_dev)
    sim_ho_only = sim_cache["12 Dev ETFs | 2023-01..2026-11 (Time Hold)"]

    ab_configs = [
        ("A1 Base (RSI<15, Ex>70, SMA200, FriFlat)", dict(fn="a1", rsi_entry=15.0, rsi_exit=70.0, use_sma200=True, disable_fri=False)),
        ("A1 Entry Tighter (-20%: RSI<12)",         dict(fn="a1", rsi_entry=12.0, rsi_exit=70.0, use_sma200=True, disable_fri=False)),
        ("A1 Entry Wider   (+20%: RSI<18)",         dict(fn="a1", rsi_entry=18.0, rsi_exit=70.0, use_sma200=True, disable_fri=False)),
        ("A1 Exit Faster   (RSI>60)",               dict(fn="a1", rsi_entry=15.0, rsi_exit=60.0, use_sma200=True, disable_fri=False)),
        ("A1 Exit Slower   (RSI>80)",               dict(fn="a1", rsi_entry=15.0, rsi_exit=80.0, use_sma200=True, disable_fri=False)),
        ("A1 Remove SMA200 Filter",                 dict(fn="a1", rsi_entry=15.0, rsi_exit=70.0, use_sma200=False, disable_fri=False)),
        ("A1 Diag: Allow Weekend Hold (No FriFlat)",dict(fn="a1", rsi_entry=15.0, rsi_exit=70.0, use_sma200=True, disable_fri=True)),
        ("A1 + 5%/yr Overnight Long CFD Financing", dict(fn="a1", rsi_entry=15.0, rsi_exit=70.0, use_sma200=True, disable_fri=False, fin_rate=0.05)),
        ("A3 L/S Sector Reversal (Full L+S)",       dict(fn="a3", long_only=False, short_only=False)),
        ("A3 Long-Only Bottom-2 Leg",               dict(fn="a3", long_only=True,  short_only=False)),
        ("A3 Short-Only Top-2 Leg",                 dict(fn="a3", long_only=False, short_only=True)),
    ]
    ablation_records = []
    for lbl, cfg in ab_configs:
        if cfg["fn"] == "a1":
            ent, ex, meta = build_a1_signals(bars_dev_15, daily_dev, DEV_ETFS, rsi_entry=cfg["rsi_entry"], rsi_exit=cfg["rsi_exit"], use_sma200=cfg["use_sma200"])
            dis_fri = cfg.get("disable_fri", False)
            fin_r = cfg.get("fin_rate", 0.0)
        else:
            ent, ex, meta = build_a3_xs_signals(bars_dev_15, daily_dev, DEV_ETFS, long_only=cfg["long_only"], short_only=cfg["short_only"])
            dis_fri, fin_r = False, 0.0

        kw_sim = dict(max_hold_days=meta["max_hold_days"], intraday_only=meta["intraday_only"], max_concurrent=meta["max_concurrent"], slot_weight=meta["slot_weight"], disable_friday_flat=dis_fri, long_fin_ann_rate=fin_r)
        ed, td, dd = sim_dev_only.simulate(*map_events_to_simulator(ent, ex, sim_dev_only)[:6], cost_mult=1.0, priority_scores=map_events_to_simulator(ent, ex, sim_dev_only)[6], **kw_sim)
        ef, tf, df_ = sim_full.simulate(*map_events_to_simulator(ent, ex, sim_full)[:6], cost_mult=1.0, priority_scores=map_events_to_simulator(ent, ex, sim_full)[6], **kw_sim)
        eh, th, dh = sim_ho_only.simulate(*map_events_to_simulator(ent, ex, sim_ho_only)[:6], cost_mult=1.0, priority_scores=map_events_to_simulator(ent, ex, sim_ho_only)[6], **kw_sim)
        md = summary_metrics(ed, td, dd, voo_full_r)
        mf = summary_metrics(ef, tf, df_, voo_full_r)
        mh = summary_metrics(eh, th, dh, voo_full_r)
        assert mf["rec_diff"] < 1e-8
        print(
            f"  {lbl:<42} | Dev13-22: {md['cagr']:+6.2f}% (SR={md['sr']:+5.2f}) | "
            f"Hold23-26: {mh['cagr']:+6.2f}% (SR={mh['sr']:+5.2f}) | Full: Tr={mf['trades']:4d} CAGR={mf['cagr']:+6.2f}% Alpha={mf['alpha_ann']:+5.2f}% SR={mf['sr']:+5.2f}",
            flush=True,
        )
        ablation_records.append({"name": lbl, "dev": md, "holdout": mh, "full": mf})

    # PART 5: PLACEBO TESTS (50x Circular Shift, 50x Random Long-Only Entry, 50x Sign-Flip) ON FULL 2013-2026 1x
    print(f"\n--- PART 5: PLACEBO TESTS ON {cand_a} (FULL 2013-2026, 1x COST) ---", flush=True)
    ent_a1, ex_a1, meta_a1 = build_a1_signals(bars_dev_15, daily_dev, DEV_ETFS)
    e_real, x_real, slp_r, tpp_r, sld_r, tpd_r, sc_r = map_events_to_simulator(ent_a1, ex_a1, sim_full)
    kw_real = dict(max_hold_days=meta_a1["max_hold_days"], intraday_only=False, max_concurrent=4, slot_weight=0.25)

    # Identify Mon-Thu 15:45 NY execution indices (`~2,700` rows out of 91,000) so circular shifts land ONLY at valid execution timestamps!
    exec_rows = np.where((sim_full.ny_mins == 945) & (sim_full.ny_wd <= 3))[0]
    e_sub = e_real[exec_rows, :]
    x_sub = x_real[exec_rows, :]
    s_sub = sld_r[exec_rows, :]
    c_sub = sc_r[exec_rows, :]
    # Default catastrophe SL distance for any bar-pair when randomized onto arbitrary valid rows: 3.0 * atr_d1
    atr_sub = 3.0 * sim_full.atr_d1[exec_rows, :]
    n_exec = len(exec_rows)

    rng = np.random.default_rng(42)
    shift_srs, rand_long_srs, flip_srs = [], [], []

    n_placebo = 50
    # Flatten valid entry pool probabilities for Random Long-Only equal-frequency draws
    n_tot_entries = int((e_sub == 1).sum())
    valid_exec_mask = sim_full.present[exec_rows, :]
    valid_flat_idx = np.where(valid_exec_mask.ravel())[0]

    for _ in range(n_placebo):
        # 1. Circular time shift on execution rows
        sh = int(rng.integers(50, n_exec - 50))
        e_sh = np.zeros_like(e_real); x_sh = np.zeros_like(x_real); sld_sh = np.zeros_like(sld_r); sc_sh = np.zeros_like(sc_r)
        e_sh[exec_rows, :] = np.roll(e_sub, sh, axis=0)
        x_sh[exec_rows, :] = np.roll(x_sub, sh, axis=0)
        # Keep ATR scaling matched to local volatility at shifted day
        sld_sh[exec_rows, :] = np.where(e_sh[exec_rows, :] != 0, atr_sub, 0.0)
        sc_sh[exec_rows, :] = np.roll(c_sub, sh, axis=0)
        eq_p, _, _ = sim_full.simulate(e_sh, x_sh, slp_r, tpp_r, sld_sh, tpd_r, cost_mult=1.0, priority_scores=sc_sh, **kw_real)
        rp = eq_p.pct_change().fillna(0.0)
        shift_srs.append(float(rp.mean() / (rp.std() + 1e-12) * np.sqrt(252.0)))

        # 2. Random Long-Only Equal-Frequency Entry Dates (keeps ~20% long beta!)
        chosen = rng.choice(valid_flat_idx, size=min(n_tot_entries, len(valid_flat_idx)), replace=False)
        rl_flat = np.zeros(valid_exec_mask.size, dtype=np.int32)
        rl_flat[chosen] = 1
        e_rl = np.zeros_like(e_real); sld_rl = np.zeros_like(sld_r); sc_rl = np.zeros_like(sc_r)
        rl_mat = rl_flat.reshape(e_sub.shape)
        e_rl[exec_rows, :] = rl_mat
        sld_rl[exec_rows, :] = np.where(rl_mat != 0, atr_sub, 0.0)
        sc_rl[exec_rows, :] = np.where(rl_mat != 0, rng.random(e_sub.shape), 0.0)
        eq_rl, _, _ = sim_full.simulate(e_rl, x_sh, slp_r, tpp_r, sld_rl, tpd_r, cost_mult=1.0, priority_scores=sc_rl, **kw_real)
        rrl = eq_rl.pct_change().fillna(0.0)
        rand_long_srs.append(float(rrl.mean() / (rrl.std() + 1e-12) * np.sqrt(252.0)))

        # 3. Random Sign-Flip (+1/-1) at exact A1 signal timestamps
        flips = rng.choice([-1, 1], size=e_sub.shape).astype(np.int32)
        e_fl = e_real.copy()
        e_fl[exec_rows, :] = e_sub * flips
        eq_fl, _, _ = sim_full.simulate(e_fl, x_real, slp_r, tpp_r, sld_r, tpd_r, cost_mult=1.0, priority_scores=sc_r, **kw_real)
        rfl = eq_fl.pct_change().fillna(0.0)
        flip_srs.append(float(rfl.mean() / (rfl.std() + 1e-12) * np.sqrt(252.0)))

    p_shift = float(np.mean(np.array(shift_srs) >= sr_ann))
    p_rl = float(np.mean(np.array(rand_long_srs) >= sr_ann))
    p_flip = float(np.mean(np.array(flip_srs) >= sr_ann))
    print(f"  Real {cand_a} SR (Full 2013-2026, 1x) : {sr_ann:+.3f}", flush=True)
    print(f"  50x Circular Time-Shift Placebo        : Mean={np.mean(shift_srs):+.3f} | Max={np.max(shift_srs):+.3f} | Emp p={p_shift:.3f}", flush=True)
    print(f"  50x Random Long-Only Equal-Freq Placebo: Mean={np.mean(rand_long_srs):+.3f} | Max={np.max(rand_long_srs):+.3f} | Emp p={p_rl:.3f}", flush=True)
    print(f"  50x Random Sign-Flip Placebo           : Mean={np.mean(flip_srs):+.3f} | Max={np.max(flip_srs):+.3f} | Emp p={p_flip:.3f}", flush=True)

    # PART 6: TAIL RISK & CONCENTRATION
    eq1_s = eq_a1_dev_full[1]
    r1_s = eq1_s.pct_change().fillna(0.0)
    r_w = eq1_s.resample("W").last().pct_change().dropna()
    r_m = eq1_s.resample("ME").last().pct_change().dropna()
    uw = eq1_s < eq1_s.cummax()
    max_uw = 0
    cs = None
    for dti, u in uw.items():
        if u:
            if cs is None:
                cs = dti
            max_uw = max(max_uw, (dti - cs).days)
        else:
            cs = None
    r_no10 = r1_s.copy()
    r_no10.loc[r1_s.nlargest(10).index] = 0.0
    cum_all = (float(eq1_s.iloc[-1]) - 1.0) * 100.0
    cum_no10 = (float((1.0 + r_no10).cumprod().iloc[-1]) - 1.0) * 100.0
    per_etf_pnl = t_a1_full_1x.groupby("sym")["net_pnl"].agg(["count", lambda x: (x > 0).mean() * 100.0, "sum"]).rename(columns={"<lambda_0>": "wr", "sum": "net_pnl"}) if not t_a1_full_1x.empty else pd.DataFrame()
    per_etf_dict = {sym: {"trades": int(row["count"]), "wr": round(float(row["wr"]), 1), "net_pnl_pct": round(float(row["net_pnl"]) * 100.0, 2)} for sym, row in per_etf_pnl.iterrows()} if not per_etf_pnl.empty else {}

    print(
        f"\n--- PART 6: TAIL RISK & CONCENTRATION ({cand_a}, FULL 2013-2026, 1x COST) ---\n"
        f"  WorstDay={r1_s.min()*100:+.2f}% | WorstWeek={r_w.min()*100:+.2f}% | WorstMonth={r_m.min()*100:+.2f}% | LongestUW={max_uw} days\n"
        f"  Full CumRet={cum_all:+.2f}% | Removing Best 10 Days={cum_no10:+.2f}%\n"
        f"  Per-ETF Net PnL (% of init eq): " + ", ".join([f"{k}: {v['net_pnl_pct']:+.2f}%({v['trades']}tr,{v['wr']:.0f}%WR)" for k, v in per_etf_dict.items()]),
        flush=True,
    )

    out_summary = {
        "locked_family_a": cand_a,
        "locked_family_b": cand_b,
        "holdout_results": holdout_results,
        "m5_intrabar_verification": m5_checks,
        "benchmark_tables": bench_tables,
        "dsr": {"trials": N_trials, "obs_sr": sr_ann, "exp_max_null_sr": float(sr0_d * np.sqrt(252)), "skew": skew_v, "kurt": kurt_v, "dsr_z": float(dsr_z), "dsr_prob_pct": dsr_prob},
        "ablations": ablation_records,
        "placebos": {
            "real_sr": sr_ann,
            "shift_mean": float(np.mean(shift_srs)), "shift_max": float(np.max(shift_srs)), "shift_p": p_shift,
            "rand_long_mean": float(np.mean(rand_long_srs)), "rand_long_max": float(np.max(rand_long_srs)), "rand_long_p": p_rl,
            "flip_mean": float(np.mean(flip_srs)), "flip_max": float(np.max(flip_srs)), "flip_p": p_flip,
        },
        "tail_risk": {
            "worst_day_pct": float(r1_s.min() * 100.0),
            "worst_week_pct": float(r_w.min() * 100.0),
            "worst_month_pct": float(r_m.min() * 100.0),
            "longest_uw_days": int(max_uw),
            "full_cum_pct": cum_all,
            "ex_best10_cum_pct": cum_no10,
            "per_etf": per_etf_dict,
        },
        "runtime_sec": round(time.time() - t0_all, 1),
    }
    with open(DATA_DIR / "phase3_etf_audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(out_summary, f, indent=2)
    print(f"\nPhase 3 finished cleanly in {time.time() - t0_all:.1f}s -> {DATA_DIR / 'phase3_etf_audit_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
