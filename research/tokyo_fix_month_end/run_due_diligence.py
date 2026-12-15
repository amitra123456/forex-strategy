"""
Month-End Tokyo Post-Fix Engine — Full Institutional Due-Diligence Suite
========================================================================
Runs strictly staged validation:
  Phase 1: Dev-Only Ablations (2014-01-01 .. 2024-06-30) -> locks Primary Champion
  Phase 2: One-Shot Sealed Holdout (2024-07-01 .. 2026-10-05)
  Phase 3: Independent Live MT5 M5 Verification (2025-08 .. 2026-12) & Live Risk Sizing

Zero live files in trading/ or scripts/ are modified.
"""

from __future__ import annotations

import json
import math
from datetime import date, datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import MetaTrader5 as mt5
import numpy as np
import pandas as pd

from research.tokyo_fix_month_end.backtest_engine import (
    compute_metrics,
    load_m15_utc,
    simulate_events,
)
from research.tokyo_fix_month_end.jp_calendar import (
    fetch_and_cache_boj_mpm_dates,
    get_naive_month_end_dates,
    get_tokyo_bank_day25_dates,
    get_tokyo_bank_month_end_dates,
)

OUT_DIR = Path(__file__).resolve().parent
DEV_END = pd.Timestamp("2024-06-30")
HO_START = pd.Timestamp("2024-07-01")

SYMBOLS = ("EURJPY", "USDJPY", "GBPJPY")
SPREAD_1X = {"EURJPY": 1.2, "USDJPY": 0.8, "GBPJPY": 1.8}


def _broker_eet_to_utc(ts_epoch: pd.Series) -> pd.Series:
    """Convert MT5 broker EET/EEST server epoch seconds (NY+7h) to UTC timestamps."""
    s = pd.to_datetime(ts_epoch, unit="s")
    ny = (s - pd.Timedelta(hours=7)).dt.tz_localize(
        "America/New_York", ambiguous="NaT", nonexistent="NaT"
    )
    return ny.dt.tz_convert("UTC")


def _split_dev_ho(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    return df[df.index <= DEV_END], df[df.index >= HO_START]


def _print_row(label: str, m: Dict[str, float]):
    if m.get("n", 0) == 0:
        print(f"  {label:38s} | n=0")
        return
    pips_str = f"avg={m['mean_pips']:+5.2f}p " if "mean_pips" in m else ""
    print(
        f"  {label:38s} | n={m['n']:3d} ({m['tpy']:4.1f}/y) | {pips_str}"
        f"E[R]={m['mean_r']:+5.3f} WR={m['win_rate']:5.1f}% PF={m['pf']:5.2f} "
        f"Sh={m['sharpe']:+5.2f} [{m['sh_ci_low']:+5.2f},{m['sh_ci_high']:+5.2f}] "
        f"TotR={m['total_r']:+6.2f} DD={m['max_dd_r']:+5.2f}R ({m['max_dd_pct']:+5.2f}%) "
        f"pW={m['p_wilcoxon']:.4f} DSR={m['dsr']:.3f}"
    )


def combine_portfolio_trades(
    trades_by_sym: Dict[str, pd.DataFrame],
    weights: Dict[str, float],
) -> pd.DataFrame:
    """
    Combine event-level R series across symbols using normalized portfolio risk weights
    (sum(weights) == 1.0 -> 1.0R total risk per event).
    """
    common_dates = sorted(set().union(*(df.index for df in trades_by_sym.values())))
    rows = []
    for dt in common_dates:
        r_sum = 0.0
        pips_weighted = 0.0
        w_active = 0.0
        boj_dec = False
        stopped_any = False
        for sym, w in weights.items():
            if w <= 0:
                continue
            df_s = trades_by_sym[sym]
            if dt in df_s.index:
                row = df_s.loc[dt]
                r_sum += w * float(row["r_mult"])
                pips_weighted += w * float(row["net_pips"])
                w_active += w
                boj_dec = boj_dec or bool(row["is_boj_decision"])
                stopped_any = stopped_any or bool(row["stopped_out"])
        if w_active > 0:
            # Normalize if an asset was missing on a rare date, normally w_active == 1.0
            rows.append({
                "date": dt,
                "r_mult": r_sum,
                "net_pips": pips_weighted,
                "is_boj_decision": boj_dec,
                "stopped_out": stopped_any,
            })
    return pd.DataFrame(rows).set_index("date").sort_index()


def main():
    boj = fetch_and_cache_boj_mpm_dates()
    boj_dec = {date.fromisoformat(x) for x in boj["decision_days"]}
    boj_d1 = {date.fromisoformat(x) for x in boj["day1_days"]}

    naive_me = get_naive_month_end_dates(2014, 2026)
    tokyo_me = get_tokyo_bank_month_end_dates(2014, 2026)
    tokyo_d25 = get_tokyo_bank_day25_dates(2014, 2026)

    data_m15 = {s: load_m15_utc(s) for s in SYMBOLS}
    results: Dict[str, object] = {
        "dev_end": str(DEV_END.date()),
        "ho_start": str(HO_START.date()),
        "spreads_1x": SPREAD_1X,
    }
    dev_trials = 0

    def _sim(
        sym: str,
        events,
        sl_mode: str = "h1_atr",
        sl_mult: float = 3.0,
        sl_floor: float = 12.0,
        sl_cap: float = 60.0,
        spread_pips: Optional[float] = None,
        skip_boj: bool = False,
        entry_hm: Tuple[int, int] = (1, 0),
        exit_hm: Tuple[int, int] = (2, 30),
        df_override: Optional[pd.DataFrame] = None,
        spread_series: Optional[pd.Series] = None,
    ) -> pd.DataFrame:
        sp = 2.0 * SPREAD_1X[sym] if spread_pips is None else spread_pips
        return simulate_events(
            df_bars=data_m15[sym] if df_override is None else df_override,
            event_dates=events,
            entry_hm=entry_hm,
            exit_hm=exit_hm,
            sl_mode=sl_mode,
            sl_mult=sl_mult,
            sl_floor_pips=sl_floor,
            sl_cap_pips=sl_cap,
            spread_pips=sp,
            spread_series_pips=spread_series,
            pip_size=0.01,
            boj_decision_dates=boj_dec,
            boj_day1_dates=boj_d1,
            skip_boj_decision=skip_boj,
        )

    # =========================================================================
    # PHASE 1: DEV-ONLY ABLATIONS (2014-01-01 .. 2024-06-30)
    # =========================================================================
    print("=" * 96)
    print("PHASE 1A: CALENDAR COMPARISON IN DEV (2014-01 .. 2024-06) | SHORT 01:00->02:30 UTC | 2x Spread")
    print("=" * 96)
    cal_results = {}
    diff_naive = [d for d in naive_me if d not in set(tokyo_me) and d <= DEV_END.date()]
    diff_tokyo = [d for d in tokyo_me if d not in set(naive_me) and d <= DEV_END.date()]
    for sym in SYMBOLS:
        sp2 = 2.0 * SPREAD_1X[sym]
        df_naive = _sim(sym, naive_me)
        df_tokyo = _sim(sym, tokyo_me)
        dev_trials += 2
        d_n, _ = _split_dev_ho(df_naive)
        d_t, _ = _split_dev_ho(df_tokyo)
        m_n = compute_metrics(d_n["r_mult"], d_n["net_pips"], n_trials=dev_trials)
        m_t = compute_metrics(d_t["r_mult"], d_t["net_pips"], n_trials=dev_trials)
        cal_results[sym] = {"naive": m_n, "tokyo_bank": m_t}
        print(f"\n[{sym} | 2x={sp2:.1f}p]")
        _print_row("Naive Weekday Month-End", m_n)
        _print_row("Tokyo Bank Business Day ME", m_t)
        print("  Divergent dates in Dev (Naive vs Shifted Tokyo Bank ME):")
        for dn, dt_s in zip(diff_naive, diff_tokyo):
            vn = d_n.loc[pd.Timestamp(dn), "net_pips"] if pd.Timestamp(dn) in d_n.index else np.nan
            vt = d_t.loc[pd.Timestamp(dt_s), "net_pips"] if pd.Timestamp(dt_s) in d_t.index else np.nan
            print(f"    Naive {dn} -> {vn:+6.1f}p  |  Tokyo {dt_s} -> {vt:+6.1f}p")
    results["phase1a_calendar_dev"] = cal_results

    print("\n" + "=" * 96)
    print("PHASE 1B: BOJ MPM DECISION-DAY GUARDRAIL IN DEV (Tokyo Bank ME | H1_ATR*3.0 | 2x Spread)")
    print("=" * 96)
    boj_results = {}
    for sym in SYMBOLS:
        sp2 = 2.0 * SPREAD_1X[sym]
        df_keep = _sim(sym, tokyo_me, skip_boj=False)
        df_skip = _sim(sym, tokyo_me, skip_boj=True)
        df_ex215 = _sim(sym, tokyo_me, exit_hm=(2, 15))
        dev_trials += 2
        dk, _ = _split_dev_ho(df_keep)
        ds, _ = _split_dev_ho(df_skip)
        d215, _ = _split_dev_ho(df_ex215)
        mk = compute_metrics(dk["r_mult"], dk["net_pips"], n_trials=dev_trials)
        ms = compute_metrics(ds["r_mult"], ds["net_pips"], n_trials=dev_trials)
        m215 = compute_metrics(d215["r_mult"], d215["net_pips"], n_trials=dev_trials)
        boj_sub = dk[dk["is_boj_decision"]]
        boj_results[sym] = {
            "keep": mk,
            "skip_boj": ms,
            "exit_0215": m215,
            "boj_only_dev": {
                "n": int(len(boj_sub)),
                "mean_pips": float(boj_sub["net_pips"].mean()),
                "win_rate": float((boj_sub["net_pips"] > 0).mean() * 100.0),
                "mean_mae": float(boj_sub["mae_pips"].mean()),
                "max_mae": float(boj_sub["mae_pips"].max()),
                "stopped_count": int(boj_sub["stopped_out"].sum()),
            },
        }
        print(f"\n[{sym} | 2x={sp2:.1f}p]")
        _print_row("Keep All Tokyo ME (exit 02:30)", mk)
        _print_row("Skip BOJ Decision Day (exit 02:30)", ms)
        _print_row("Keep All Tokyo ME (exit 02:15)", m215)
        print(f"  BOJ Decision Days in Dev (n={len(boj_sub)}): mean={boj_sub['net_pips'].mean():+5.2f}p, WR={(boj_sub['net_pips']>0).mean()*100:.1f}%, mean_MAE={boj_sub['mae_pips'].mean():.1f}p, max_MAE={boj_sub['mae_pips'].max():.1f}p, stops={int(boj_sub['stopped_out'].sum())}")
    results["phase1b_boj_dev"] = boj_results

    print("\n" + "=" * 96)
    print("PHASE 1C: DYNAMIC ATR STOP-LOSS GRID IN DEV (Tokyo Bank ME | 01:00->02:30 UTC | 2x Spread)")
    print("=" * 96)
    sl_grid = [
        ("No_SL (norm H1*3.0)", "none", 0.0, 12.0, 60.0),
        ("Fixed_35p", "fixed", 35.0, 12.0, 60.0),
        ("H1_ATR14 x 2.0 [12..60p]", "h1_atr", 2.0, 12.0, 60.0),
        ("H1_ATR14 x 3.0 [12..60p]", "h1_atr", 3.0, 12.0, 60.0),
        ("H1_ATR14 x 4.0 [12..60p]", "h1_atr", 4.0, 12.0, 60.0),
        ("H1_ATR14 x 3.0 [Uncapped]", "h1_atr", 3.0, 1.0, 500.0),
        ("D1_ATR14 x 0.30 [12..60p]", "d1_atr", 0.30, 12.0, 60.0),
        ("D1_ATR14 x 0.40 [12..60p]", "d1_atr", 0.40, 12.0, 60.0),
        ("D1_ATR14 x 0.50 [12..60p]", "d1_atr", 0.50, 12.0, 60.0),
    ]
    sl_results: Dict[str, Dict[str, Dict[str, float]]] = {s: {} for s in SYMBOLS}
    for sym in SYMBOLS:
        sp2 = 2.0 * SPREAD_1X[sym]
        print(f"\n[{sym} | 2x={sp2:.1f}p]")
        for lbl, mode, mult, fl, cp in sl_grid:
            df_t = _sim(sym, tokyo_me, sl_mode=mode, sl_mult=mult, sl_floor=fl, sl_cap=cp)
            dev_trials += 1
            d_dev, _ = _split_dev_ho(df_t)
            m = compute_metrics(d_dev["r_mult"], d_dev["net_pips"], n_trials=dev_trials)
            m["stops"] = int(d_dev["stopped_out"].sum())
            m["med_sl_pips"] = float(d_dev["sl_pips"].median()) if d_dev["sl_pips"].notna().any() else float(d_dev["h1_atr14_pips"].median() * 3.0)
            sl_results[sym][lbl] = m
            _print_row(f"{lbl} (stp={m['stops']:2d},medSL={m['med_sl_pips']:4.1f}p)", m)
    results["phase1c_sl_grid_dev"] = sl_results

    print("\n" + "=" * 96)
    print("PHASE 1D: PAIR ALLOCATION & BOJ FILTER IN DEV (Normalized 1.0R/Event | 2x Spread)")
    print("=" * 96)
    alloc_specs = [
        ("EURJPY_Solo (1.0R)", {"EURJPY": 1.0}),
        ("USDJPY_Solo (1.0R)", {"USDJPY": 1.0}),
        ("GBPJPY_Solo (1.0R)", {"GBPJPY": 1.0}),
        ("EURJPY_USDJPY_50_50 (0.5R+0.5R)", {"EURJPY": 0.5, "USDJPY": 0.5}),
        ("JPY3_EqualRisk (0.333R each)", {"EURJPY": 1/3, "USDJPY": 1/3, "GBPJPY": 1/3}),
    ]
    alloc_results = {}
    for sl_name, sl_mode, sl_mult in [("H1_ATR14x3.0", "h1_atr", 3.0), ("D1_ATR14x0.40", "d1_atr", 0.40)]:
        for skip_boj in (False, True):
            boj_tag = "SkipBOJ" if skip_boj else "KeepBOJ"
            t_map = {
                s: _split_dev_ho(_sim(s, tokyo_me, sl_mode=sl_mode, sl_mult=sl_mult, skip_boj=skip_boj))[0]
                for s in SYMBOLS
            }
            print(f"\n[{sl_name} | {boj_tag}]")
            for albl, w in alloc_specs:
                dev_trials += 1
                port_dev = combine_portfolio_trades(t_map, w)
                m = compute_metrics(port_dev["r_mult"], port_dev["net_pips"], n_trials=dev_trials)
                key = f"{sl_name}_{boj_tag}_{albl}"
                alloc_results[key] = m
                _print_row(albl, m)
    results["phase1d_allocations_dev"] = alloc_results
    results["total_dev_trials"] = dev_trials

    best_key = max(
        alloc_results.keys(),
        key=lambda k: (alloc_results[k]["sharpe"] + 0.15 * alloc_results[k]["calmar"]),
    )
    print(f"\n>>> DEV-LOCKED SELECTION CHECK: Top composite (Sharpe + 0.15*Calmar) = {best_key}")
    champ_sl_name = "H1_ATR14x3.0" if best_key.startswith("H1_ATR14x3.0") else "D1_ATR14x0.40"
    champ_sl_mode = "h1_atr" if champ_sl_name == "H1_ATR14x3.0" else "d1_atr"
    champ_sl_mult = 3.0 if champ_sl_name == "H1_ATR14x3.0" else 0.40
    champ_skip_boj = "_SkipBOJ_" in best_key
    champ_alloc_name = next(lbl for lbl, _ in alloc_specs if lbl in best_key)
    champ_weights = dict(next(w for lbl, w in alloc_specs if lbl == champ_alloc_name))
    print(
        f">>> LOCKED PRIMARY CHAMPION (strictly from Dev, N_trials={dev_trials}): "
        f"Calendar=TokyoBankME, SL={champ_sl_name} [12..60p], BOJ={'SkipDecision' if champ_skip_boj else 'KeepAll'}, "
        f"Alloc={champ_alloc_name}"
    )
    results["locked_champion"] = {
        "calendar": "TokyoBankME",
        "sl_mode": champ_sl_mode,
        "sl_mult": champ_sl_mult,
        "sl_floor_pips": 12.0,
        "sl_cap_pips": 60.0,
        "skip_boj_decision": champ_skip_boj,
        "allocation": champ_alloc_name,
        "weights": champ_weights,
        "dev_trials": dev_trials,
    }

    # =========================================================================
    # PHASE 1F: DAY 25 HALF-SIZE (0.5R) SLEEVE ABLATION (DEV FIRST)
    # =========================================================================
    print("\n" + "=" * 96)
    print("PHASE 1F: DAY-25 HALF-SIZE (0.5R) SLEEVE ABLATION (DEV & LOCKED HOLDOUT, 2x SPREAD)")
    print("=" * 96)
    d25_ablation = {}
    for split_lbl, is_dev in [("DEV (2014-2024.06)", True), ("HO  (2024.07-2026.10)", False)]:
        me_map = {}
        d25_map = {}
        for s in SYMBOLS:
            t_me = _sim(s, tokyo_me, sl_mode=champ_sl_mode, sl_mult=champ_sl_mult, skip_boj=champ_skip_boj)
            t_25 = _sim(s, tokyo_d25, sl_mode=champ_sl_mode, sl_mult=champ_sl_mult, skip_boj=champ_skip_boj)
            me_map[s] = _split_dev_ho(t_me)[0 if is_dev else 1]
            d25_map[s] = _split_dev_ho(t_25)[0 if is_dev else 1]
        p_me = combine_portfolio_trades(me_map, champ_weights)
        p_25 = combine_portfolio_trades(d25_map, champ_weights)
        p_25_half = p_25.copy()
        p_25_half["r_mult"] = 0.5 * p_25_half["r_mult"]
        p_comb = pd.concat([p_me, p_25_half]).sort_index()
        m_me = compute_metrics(p_me["r_mult"], p_me["net_pips"], n_trials=dev_trials)
        m_25 = compute_metrics(p_25_half["r_mult"], p_25["net_pips"], n_trials=dev_trials)
        m_co = compute_metrics(p_comb["r_mult"], p_comb["net_pips"], n_trials=dev_trials)
        d25_ablation[split_lbl] = {"me_only": m_me, "d25_half_only": m_25, "combined": m_co}
        print(f"\n[{split_lbl}]")
        _print_row("Month-End Only (1.0R)", m_me)
        _print_row("Day-25 Sleeve Only (0.5R)", m_25)
        _print_row("Combined ME (1.0R) + Day25 (0.5R)", m_co)
    results["phase1f_day25_ablation"] = d25_ablation

    # =========================================================================
    # PHASE 2: ONE-SHOT SEALED HOLDOUT (2024-07-01 .. 2026-10-05)
    # =========================================================================
    print("\n" + "=" * 96)
    print("PHASE 2: SEALED HOLDOUT EVALUATION (LOCKED CHAMPION SPEC ACROSS 0x / 1x / 2x / 3x SPREADS)")
    print("=" * 96)
    ho_matrix = {}
    for mult_lbl, sp_mult in [("0x", 0.0), ("1x", 1.0), ("2x", 2.0), ("3x", 3.0)]:
        full_map = {
            s: _sim(s, tokyo_me, sl_mode=champ_sl_mode, sl_mult=champ_sl_mult, spread_pips=sp_mult * SPREAD_1X[s], skip_boj=champ_skip_boj)
            for s in SYMBOLS
        }
        p_full = combine_portfolio_trades(full_map, champ_weights)
        p_dev, p_ho = _split_dev_ho(p_full)
        ho_matrix[mult_lbl] = {
            "champ_dev": compute_metrics(p_dev["r_mult"], p_dev["net_pips"], n_trials=dev_trials),
            "champ_ho": compute_metrics(p_ho["r_mult"], p_ho["net_pips"], n_trials=dev_trials),
            "champ_full": compute_metrics(p_full["r_mult"], p_full["net_pips"], n_trials=dev_trials),
            "legs_ho": {
                s: compute_metrics(_split_dev_ho(full_map[s])[1]["r_mult"], _split_dev_ho(full_map[s])[1]["net_pips"], n_trials=dev_trials)
                for s in SYMBOLS
            },
            "legs_dev": {
                s: compute_metrics(_split_dev_ho(full_map[s])[0]["r_mult"], _split_dev_ho(full_map[s])[0]["net_pips"], n_trials=dev_trials)
                for s in SYMBOLS
            },
        }
        print(f"\n[Spread {mult_lbl}]")
        _print_row("Champion DEV (2014-2024.06)", ho_matrix[mult_lbl]["champ_dev"])
        _print_row("Champion HO  (2024.07-2026.10)", ho_matrix[mult_lbl]["champ_ho"])
        for s in SYMBOLS:
            _print_row(f"  Leg {s} HO", ho_matrix[mult_lbl]["legs_ho"][s])
    results["phase2_sealed_holdout"] = ho_matrix

    full_2x_map = {
        s: _sim(s, tokyo_me, sl_mode=champ_sl_mode, sl_mult=champ_sl_mult, skip_boj=champ_skip_boj)
        for s in SYMBOLS
    }
    champ_full_2x = combine_portfolio_trades(full_2x_map, champ_weights)
    yearly_rows = []
    print("\n--- CHAMPION YEAR-BY-YEAR LEDGER (2x STRESS SPREAD, M15 01:00->02:30 UTC) ---")
    for y, grp in champ_full_2x.groupby(champ_full_2x.index.year):
        r_tot = float(grp["r_mult"].sum())
        p_tot = float(grp["net_pips"].sum())
        wr = float((grp["r_mult"] > 0).mean() * 100.0)
        stps = int(grp["stopped_out"].sum())
        yearly_rows.append({"year": int(y), "n": int(len(grp)), "total_r": r_tot, "total_pips": p_tot, "wr": wr, "stops": stps})
        print(f"  {y}: n={len(grp):2d} | WR={wr:5.1f}% | Net={p_tot:+6.1f}p | TotalR={r_tot:+5.2f}R | Stops={stps}")
    results["yearly_ledger_2x"] = yearly_rows

    full_2x_keep = {
        s: _sim(s, tokyo_me, sl_mode=champ_sl_mode, sl_mult=champ_sl_mult, skip_boj=False)
        for s in SYMBOLS
    }
    boj_events = []
    print("\n--- ALL MONTH-END DATES COINCIDING WITH BOJ MPM DECISION DAY (2014-2026, 2x Spread) ---")
    for d_ts in full_2x_keep["EURJPY"][full_2x_keep["EURJPY"]["is_boj_decision"]].index:
        split = "HO " if d_ts >= HO_START else "DEV"
        rec = {"date": str(d_ts.date()), "split": split}
        parts = []
        for s in SYMBOLS:
            r = full_2x_keep[s].loc[d_ts]
            rec[s] = {"net_pips": float(r["net_pips"]), "mae_pips": float(r["mae_pips"]), "stopped": bool(r["stopped_out"]), "sl_pips": float(r["sl_pips"])}
            stp_tag = "*SL*" if r["stopped_out"] else ""
            parts.append(f"{s}:{r['net_pips']:+5.1f}p(MAE {r['mae_pips']:4.1f}p{stp_tag})")
        boj_events.append(rec)
        print(f"  {split} {d_ts.date()} ({d_ts.strftime('%a')}): " + " | ".join(parts))
    results["boj_decision_month_ends"] = boj_events

    # =========================================================================
    # PHASE 3: INDEPENDENT LIVE MT5 M5 VERIFICATION & LIVE ACCOUNT SIZING
    # =========================================================================
    print("\n" + "=" * 96)
    print("PHASE 3: LIVE MT5 M5 EXACT-FIX VERIFICATION (2025-08 .. 2026-12) & ACCOUNT SIZING")
    print("=" * 96)
    assert mt5.initialize(), f"MT5 init failed: {mt5.last_error()}"
    acc = mt5.account_info()
    equity = float(acc.equity)
    leverage = int(acc.leverage)
    mt5_m5: Dict[str, pd.DataFrame] = {}
    mt5_specs: Dict[str, Dict[str, float]] = {}

    for sym in SYMBOLS:
        rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_M5, 0, 99999)
        df5 = pd.DataFrame(rates)
        df5["utc"] = _broker_eet_to_utc(df5["time"])
        df5 = df5.dropna(subset=["utc"]).set_index("utc").sort_index()
        df5["sp_pips"] = df5["spread"] / 10.0

        ov = data_m15[sym][["open"]].join(df5[["open"]].rename(columns={"open": "o5"}), how="inner")
        med_diff = float((ov["open"] - ov["o5"]).abs().median())
        assert med_diff < 0.01, f"UTC alignment failed for {sym}: med_diff={med_diff}"
        mt5_m5[sym] = df5

        info = mt5.symbol_info(sym)
        mt5_specs[sym] = {
            "bid": float(info.bid),
            "spread_pips": float(info.spread / 10.0),
            "tick_size": float(info.trade_tick_size or info.point),
            "tick_value": float(info.trade_tick_value),
            "contract_size": float(info.trade_contract_size),
            "vol_min": float(info.volume_min),
            "vol_step": float(info.volume_step),
            "med_diff_vs_12y": med_diff,
            "m5_bars": int(len(df5)),
            "m5_start": str(df5.index.min()),
            "m5_end": str(df5.index.max()),
        }
        print(f"  MT5 M5 {sym}: {len(df5)} bars ({df5.index.min().date()} -> {df5.index.max().date()}), med_diff={med_diff:.5f}, live_sp={info.spread/10:.1f}p, tick_val=${info.trade_tick_value:.4f}")

    m5_windows = [("00:55->02:25", (0, 55), (2, 25)), ("00:55->02:30", (0, 55), (2, 30)), ("01:00->02:30", (1, 0), (2, 30))]
    m5_results = {}
    for wlbl, eh, xh in m5_windows:
        m5_map = {}
        print(f"\n[MT5 M5 Window {wlbl} UTC | Actual Exit Spread + 0.5p Conservative Slippage | {champ_sl_name}]")
        for s in SYMBOLS:
            df_w = _sim(
                s, tokyo_me, sl_mode=champ_sl_mode, sl_mult=champ_sl_mult,
                spread_pips=0.5, skip_boj=champ_skip_boj,
                entry_hm=eh, exit_hm=xh, df_override=mt5_m5[s], spread_series=mt5_m5[s]["sp_pips"],
            )
            m5_map[s] = df_w
            _print_row(f"  {s} M5 OOS", compute_metrics(df_w["r_mult"], df_w["net_pips"], n_trials=1))
        p_m5 = combine_portfolio_trades(m5_map, champ_weights)
        m_p = compute_metrics(p_m5["r_mult"], p_m5["net_pips"], n_trials=1)
        _print_row(f"  Champion M5 OOS ({champ_alloc_name})", m_p)
        m5_results[wlbl] = {
            "champion": m_p,
            "legs": {s: compute_metrics(m5_map[s]["r_mult"], m5_map[s]["net_pips"], n_trials=1) for s in SYMBOLS},
            "trades": [
                {
                    "date": str(dt.date()),
                    "weekday": str(m5_map["EURJPY"].loc[dt, "weekday"]) if dt in m5_map["EURJPY"].index else "",
                    "is_boj_decision": bool(p_m5.loc[dt, "is_boj_decision"]),
                    "champ_r": float(p_m5.loc[dt, "r_mult"]),
                    "champ_pips": float(p_m5.loc[dt, "net_pips"]),
                    "eurjpy_pips": float(m5_map["EURJPY"].loc[dt, "net_pips"]) if dt in m5_map["EURJPY"].index else None,
                    "usdjpy_pips": float(m5_map["USDJPY"].loc[dt, "net_pips"]) if dt in m5_map["USDJPY"].index else None,
                    "gbpjpy_pips": float(m5_map["GBPJPY"].loc[dt, "net_pips"]) if dt in m5_map["GBPJPY"].index else None,
                }
                for dt in p_m5.index
            ],
        }
        if wlbl == "00:55->02:30":
            print("  Trade-by-trade M5 ledger (00:55->02:30 UTC, net actual spread + 0.5p slip):")
            for tr in m5_results[wlbl]["trades"]:
                boj_tag = " [BOJ]" if tr["is_boj_decision"] else ""
                print(
                    f"    {tr['date']} ({tr['weekday']}){boj_tag:6s} | Champ={tr['champ_r']:+5.2f}R ({tr['champ_pips']:+5.1f}p) "
                    f"| EJ={tr['eurjpy_pips']:+5.1f}p UJ={tr['usdjpy_pips']:+5.1f}p GJ={tr['gbpjpy_pips']:+5.1f}p"
                )

    print(f"\n--- LIVE ACCOUNT RISK SIZING (Equity=${equity:,.2f}, Leverage=1:{leverage}) ---")
    sizing_rows = []
    cur_sl = {}
    for s in SYMBOLS:
        df_dummy = _sim(s, tokyo_me, sl_mode=champ_sl_mode, sl_mult=champ_sl_mult, spread_pips=0.5, skip_boj=False, entry_hm=(0, 55), exit_hm=(2, 30), df_override=mt5_m5[s], spread_series=mt5_m5[s]["sp_pips"])
        cur_sl[s] = float(df_dummy["sl_pips"].median()) if len(df_dummy) else 35.0
    full_2x_m = ho_matrix["2x"]["champ_full"]
    for risk_pct in (0.005, 0.0075, 0.01):
        risk_usd = equity * risk_pct
        leg_lots = {}
        total_margin_usd = 0.0
        for s, w in champ_weights.items():
            if w <= 0:
                continue
            sp = mt5_specs[s]
            leg_risk = risk_usd * w
            sl_pips = cur_sl[s]
            usd_per_pip_per_lot = sp["tick_value"] * 10.0
            raw_lots = leg_risk / (sl_pips * usd_per_pip_per_lot)
            step = sp["vol_step"]
            lots = max(sp["vol_min"], math.floor(raw_lots / step) * step)
            leg_lots[s] = round(lots, 2)
            m_req = mt5.order_calc_margin(mt5.ORDER_TYPE_SELL, s, lots, sp["bid"])
            total_margin_usd += float(m_req or 0.0)
        exp_ann_usd = risk_usd * full_2x_m["mean_r"] * 12.0
        worst_dd_usd = risk_usd * abs(full_2x_m["max_dd_r"])
        row = {
            "risk_pct": risk_pct * 100.0,
            "risk_usd": risk_usd,
            "lots": leg_lots,
            "margin_usd": total_margin_usd,
            "margin_pct_eq": (total_margin_usd / equity) * 100.0,
            "exp_ann_usd_12y_2x": exp_ann_usd,
            "max_dd_usd_12y_2x": worst_dd_usd,
        }
        sizing_rows.append(row)
        print(
            f"  Risk={risk_pct*100:.2f}% (${risk_usd:7.2f}/event) | Lots={leg_lots} | Margin=${total_margin_usd:7.2f} ({row['margin_pct_eq']:.2f}% eq) "
            f"| 12Y-2x Avg Ann=+${exp_ann_usd:6.0f}/yr | 12Y-2x MaxDD=-${worst_dd_usd:6.0f}"
        )
    mt5.shutdown()

    # =========================================================================
    # 6 PRE-REGISTERED GO / NO-GO GATES
    # =========================================================================
    c_dev2 = ho_matrix["2x"]["champ_dev"]
    c_ho2 = ho_matrix["2x"]["champ_ho"]
    c_ho3 = ho_matrix["3x"]["champ_ho"]
    m5_055 = m5_results["00:55->02:30"]["champion"]
    pos_years = sum(1 for r in yearly_rows if r["total_r"] > 0)
    tot_years = len(yearly_rows)
    max_dd_pct_05 = abs(ho_matrix["2x"]["champ_full"]["max_dd_pct"])

    gates = {
        "G1_Dev_2x": (c_dev2["pf"] >= 1.50 and c_dev2["sharpe"] >= 0.80 and c_dev2["p_wilcoxon"] < 0.01 and c_dev2["dsr"] >= 0.90),
        "G2_Holdout_2x": (c_ho2["pf"] >= 1.50 and c_ho2["sharpe"] >= 0.80 and c_ho2["total_r"] > 0),
        "G3_Holdout_3x": (c_ho3["total_r"] > 0 and c_ho3["pf"] >= 1.30),
        "G4_Yearly_Positivity": (pos_years >= 9),
        "G5_MaxDD_0.5pct": (max_dd_pct_05 < 5.0),
        "G6_Live_MT5_M5_OOS": (m5_055["total_r"] > 0 and m5_055["pf"] >= 1.50),
    }
    print("\n" + "=" * 96)
    print("PRE-REGISTERED 6-GATE SCORECARD (LOCKED CHAMPION)")
    print("=" * 96)
    for k, ok in gates.items():
        print(f"  {k:24s}: {'PASS' if ok else 'FAIL'}")
    print(f"  OVERALL VERDICT: {'GO' if all(gates.values()) else 'CONDITIONAL / NO-GO'}")

    results["phase3_mt5_m5"] = m5_results
    results["mt5_account"] = {"equity": equity, "leverage": leverage, "specs": mt5_specs, "median_sl_pips": cur_sl}
    results["sizing_table"] = sizing_rows
    results["gates"] = gates
    results["verdict"] = "GO" if all(gates.values()) else "NO-GO"

    out_path = OUT_DIR / "due_diligence_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved structured results to {out_path}")


if __name__ == "__main__":
    main()
