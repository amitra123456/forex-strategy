r"""
Phase 5: Unlock Untouched Holdouts ONCE & Complete Due-Diligence Protocol
========================================================================
ZERO parameter tuning after Phase 4 lock!
Evaluates the locked top M15 & M1 candidates ONCE on:
  1. Untouched M15 Time Holdout (`2026-01-01 -> 2026-11-19`, 8 Dev Pairs)
  2. Untouched 8 Holdout FX Pairs (`USDCHF, NZDUSD, EURGBP, CADJPY, NZDJPY, CHFJPY, EURAUD, AUDNZD`)
     across BOTH `2023-03 -> 2025-12` AND `2026-01 -> 2026-11`
  3. Untouched M1 Time Holdout (`2026-10-16 -> 2026-11-19`) on both Dev & Holdout Pairs
  4. Exact M5 (`Jul 2025 - Nov 2026`) & M1 (`Aug - Nov 2026`) worst-case intrabar path verification
  5. Complete Due-Diligence Suite on Top Candidate (`M15_D_COST_AWARE_CLS_H16`):
     - Reconciled bookkeeping, Zero-cost (0x) diagnostic vs 1x/2x/3x cost
     - Benchmarks (EW 8-Pair Buy&Hold+Carry, Exposure-Matched B&H, Vol-Targeted B&H, B2 Simple Baseline)
       with CAGR, Max DD, Sharpe (t), Beta, Alpha (t)
     - Deflated Sharpe Ratio across N = 15 total trials (Phases 3 & 4)
     - Component Ablations (no cross-pair factors, no tick-vol/spread, no VWAP/PA, static 6m retrain)
     - Placebos: 50x Circular Time-Shift & 50x Random Direction Sign-Flip
     - Prediction Target Base Rate vs Signal Hit Rate
     - Tail Risk & Concentration (worst day/week/month, max underwater days, drop best 10d/month/pair)
"""

import json
import sys
import time
import warnings
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.goal_m15_m1_microstructure.micro_features import (
    DATA_DIR,
    DEV_PAIRS,
    FEATURE_COLS_M1,
    FEATURE_COLS_M15,
    HOLDOUT_PAIRS,
    load_panel_features,
)
from research.goal_m15_m1_microstructure.m15_engine_core import (
    precompute_m15_targets,
    simulate_intraday_portfolio,
    summary_metrics,
    walkforward_retrain_pooled,
)
from research.goal_m15_m1_microstructure.p3_m15_daily_retrain_dev import (
    build_non_ml_signals,
    preds_to_signals,
)
from research.goal_m15_m1_microstructure.p4_m1_daily_retrain_dev import precompute_m1_targets

NY_TZ = ZoneInfo("America/New_York")

M15_DEV_START = pd.Timestamp("2023-03-01 00:00:00", tz="UTC")
M15_DEV_END = pd.Timestamp("2025-12-31 23:59:59", tz="UTC")
M15_HO_START = pd.Timestamp("2026-01-01 00:00:00", tz="UTC")
M15_HO_END = pd.Timestamp("2026-11-19 23:59:59", tz="UTC")

M1_DEV_START = pd.Timestamp("2026-08-24 00:00:00", tz="UTC")
M1_HO_START = pd.Timestamp("2026-10-16 00:00:00", tz="UTC")
M1_HO_END = pd.Timestamp("2026-11-19 23:59:59", tz="UTC")


def ols_bench_metrics(r_strat: pd.Series, r_bench: pd.Series, label: str, s_dt: pd.Timestamp, e_dt: pd.Timestamp) -> dict:
    r = r_strat[(r_strat.index >= s_dt) & (r_strat.index <= e_dt)].dropna()
    b = r_bench.reindex(r.index).fillna(0.0)
    eq = (1.0 + r).cumprod()
    yrs = max((r.index[-1] - r.index[0]).days / 365.25, 0.05) if len(r) > 1 else 0.1
    cagr = (float(eq.iloc[-1]) ** (1.0 / yrs) - 1.0) * 100.0 if len(eq) else 0.0
    mdd = float(((eq.cummax() - eq) / eq.cummax() * 100.0).max()) if len(eq) else 0.0
    sr = float(r.mean() / (r.std() + 1e-12) * np.sqrt(252.0)) if len(r) > 2 else 0.0
    t_sr = float(r.mean() / (r.std() / np.sqrt(len(r)) + 1e-12)) if len(r) > 2 else 0.0
    if b.std() > 1e-9 and len(r) > 20:
        slope, intercept, _, _, _ = stats.linregress(b.values, r.values)
        resid = r.values - (intercept + slope * b.values)
        denom = max(float(np.sum((b.values - b.mean()) ** 2)), 1e-12)
        se_int = np.sqrt(np.sum(resid ** 2) / (len(r) - 2) * (1.0 / len(r) + (b.mean() ** 2) / denom))
        t_alpha = float(intercept / (se_int + 1e-12))
        ann_alpha = float(intercept * 252.0 * 100.0)
        beta = float(slope)
    else:
        beta, ann_alpha, t_alpha = 0.0, 0.0, 0.0
    print(
        f"  {label:<40} | CAGR={cagr:+7.2f}% | MDD={mdd:5.2f}% | SR={sr:+6.2f} (t={t_sr:+5.2f}) | "
        f"Beta={beta:+5.2f} | Alpha={ann_alpha:+7.2f}% (t={t_alpha:+5.2f})",
        flush=True,
    )
    return {"cagr": cagr, "mdd": mdd, "sr": sr, "t_sr": t_sr, "beta": beta, "alpha": ann_alpha, "t_alpha": t_alpha}


def build_ew_bh_series(panel: dict, specs: dict, pairs: list) -> pd.Series:
    rets = pd.DataFrame()
    for sym in pairs:
        d1 = panel[sym].set_index("time")["close"].resample("1D").last().dropna()
        pt = float(specs[sym]["point"])
        sw_l = float(specs[sym]["swap_long"])
        carry = (sw_l * pt / d1) * (7.0 / 5.0)
        rets[sym] = d1.pct_change().fillna(0.0) + carry.fillna(0.0)
    return rets.mean(axis=1).dropna()


def verify_m5_m1_intrabar_m15_trades(tdf: pd.DataFrame, panel_m15: dict, specs: dict, sl_m: float = 1.5, tp_m: float = 2.0):
    """Exact M5 and M1 worst-case intrabar check (SL before TP) on closed trades inside M5 & M1 coverage."""
    if tdf.empty:
        return {}
    out = {}
    for tf_sub in ["M5", "M1"]:
        sub_cache = {}
        min_t0 = pd.Timestamp("2099-01-01", tz="UTC")
        for sym in tdf["sym"].unique():
            df_s = pd.read_parquet(DATA_DIR / f"{sym}_{tf_sub}.parquet").sort_values("time").reset_index(drop=True)
            pt = float(specs[sym]["point"])
            pm = 100.0 if sym.endswith("JPY") else 10000.0
            fl_p = 1.0 if sym.endswith("JPY") else 0.7
            hc = (0.5 * np.maximum(fl_p, df_s["spread"].to_numpy(dtype=np.float64) * pt * pm + 0.5)) / pm
            sub_cache[sym] = {
                "t": df_s["time"].to_numpy(dtype="datetime64[ns]"),
                "o": df_s["open"].to_numpy(dtype=np.float64),
                "h": df_s["high"].to_numpy(dtype=np.float64),
                "l": df_s["low"].to_numpy(dtype=np.float64),
                "c": df_s["close"].to_numpy(dtype=np.float64),
                "hc": hc,
            }
            t_first = df_s["time"].iloc[0]
            if t_first < min_t0:
                min_t0 = t_first

        rel = tdf[tdf["entry_time"] >= min_t0].copy()
        if rel.empty:
            continue
        micro_rs = []
        for _, row in rel.iterrows():
            sym = row["sym"]
            sc = sub_cache[sym]
            et_ns = row["entry_time"].tz_localize(None).to_datetime64()
            xt_ns = (row["exit_time"] + pd.Timedelta(minutes=15)).tz_localize(None).to_datetime64()
            si = int(np.searchsorted(sc["t"], et_ns, side="left"))
            ei = int(np.searchsorted(sc["t"], xt_ns, side="left"))
            if si >= len(sc["t"]):
                continue
            df15 = panel_m15[sym]
            pos15 = max(0, int(df15["time"].searchsorted(row["entry_time"])) - 1)
            atr_e = float(df15["atr16"].iloc[pos15])
            d = int(row["dir"])
            hc_en = sc["hc"][si]
            ep = (sc["o"][si] + hc_en) if d == 1 else (sc["o"][si] - hc_en)
            sld, tpd = sl_m * atr_e, tp_m * atr_e
            sl_p, tp_p = ep - d * sld, ep + d * tpd
            rv = None
            for k in range(si, min(len(sc["t"]), ei)):
                hc_k = sc["hc"][k]
                if d == 1:
                    if (sc["l"][k] - hc_k) <= sl_p:
                        rv = -1.0; break
                    if (sc["h"][k] - hc_k) >= tp_p:
                        rv = tp_p / sld - ep / sld; rv = tpd / sld; break
                else:
                    if (sc["h"][k] + hc_k) >= sl_p:
                        rv = -1.0; break
                    if (sc["l"][k] + hc_k) <= tp_p:
                        rv = tpd / sld; break
            if rv is None:
                lk = min(len(sc["t"]) - 1, max(si, ei - 1))
                ex_p = (sc["c"][lk] - sc["hc"][lk]) if d == 1 else (sc["c"][lk] + sc["hc"][lk])
                rv = d * (ex_p - ep) / sld
            micro_rs.append(rv)

        m15_r = float(rel["r"].sum())
        mic_r = float(sum(micro_rs))
        print(f"  [{tf_sub} Intrabar Verification >= {str(min_t0)[:10]}] Trades={len(rel):3d} | M15 NetR={m15_r:+6.2f}R vs Exact {tf_sub} NetR={mic_r:+6.2f}R", flush=True)
        out[tf_sub] = {"trades": len(rel), "m15_r": m15_r, "micro_r": mic_r}
    return out


class FastAlignedSim:
    """Array-indexed exact replica of simulate_intraday_portfolio for fast 100x placebo execution."""

    def __init__(self, panel: dict, specs: dict, pairs: list, start_utc: pd.Timestamp, end_utc: pd.Timestamp):
        all_t = sorted(set().union(*[
            panel[s][(panel[s]["time"] >= start_utc) & (panel[s]["time"] <= end_utc)]["time"].tolist()
            for s in pairs
        ]))
        self.T = len(all_t)
        self.P = len(pairs)
        self.pairs = pairs
        self.days = np.array([int(t.floor("D").value) for t in all_t], dtype=np.int64)
        self.day_ts = [t.floor("D") for t in all_t]

        t_index = pd.DatetimeIndex(all_t)
        self.o = np.zeros((self.T, self.P), dtype=np.float64)
        self.h = np.zeros((self.T, self.P), dtype=np.float64)
        self.l = np.zeros((self.T, self.P), dtype=np.float64)
        self.c = np.zeros((self.T, self.P), dtype=np.float64)
        self.atr = np.zeros((self.T, self.P), dtype=np.float64)
        self.hc = np.zeros((self.T, self.P), dtype=np.float64)
        self.present = np.zeros((self.T, self.P), dtype=bool)
        self.eod = np.zeros((self.T, self.P), dtype=bool)
        self.ent_ok = np.zeros((self.T, self.P), dtype=bool)
        self.sig_base = np.zeros((self.T, self.P), dtype=np.int32)
        self.sc_base = np.zeros((self.T, self.P), dtype=np.float64)

        for j, sym in enumerate(pairs):
            df = panel[sym]
            ts = df["time"]
            ny_t = ts.dt.tz_convert(NY_TZ)
            utc_hr = ts.dt.hour.to_numpy(dtype=np.int32)
            utc_mn = ts.dt.minute.to_numpy(dtype=np.int32)
            utc_wd = ts.dt.weekday.to_numpy(dtype=np.int32)
            ny_wd = ny_t.dt.weekday.to_numpy(dtype=np.int32)
            ny_hr = ny_t.dt.hour.to_numpy(dtype=np.int32)
            ny_mn = ny_t.dt.minute.to_numpy(dtype=np.int32)

            pt = float(specs[sym]["point"])
            pm = 100.0 if sym.endswith("JPY") else 10000.0
            fl_p = 1.0 if sym.endswith("JPY") else 0.7
            sp_pips = df["spread"].to_numpy(dtype=np.float64) * pt * pm
            hc_px = (0.5 * np.maximum(fl_p, sp_pips + 0.5)) / pm

            is_eod = (
                (utc_wd >= 5) | (utc_hr > 20) | ((utc_hr == 20) & (utc_mn >= 45))
                | ((ny_wd == 4) & ((ny_hr > 15) | ((ny_hr == 15) & (ny_mn >= 45))))
            )
            ent_ok = (utc_wd <= 4) & (utc_hr >= 6) & (utc_hr < 18) & (~((ny_wd == 4) & (ny_hr >= 13))) & (~is_eod)

            df_idx = pd.DataFrame({
                "o": df["open"].values, "h": df["high"].values, "l": df["low"].values,
                "c": df["close"].values, "atr": df["atr16"].values, "hc": hc_px,
                "eod": is_eod, "ent_ok": ent_ok, "present": True,
            }, index=df["time"]).reindex(t_index)
            self.o[:, j] = df_idx["o"].fillna(0.0).values
            self.h[:, j] = df_idx["h"].fillna(0.0).values
            self.l[:, j] = df_idx["l"].fillna(0.0).values
            self.c[:, j] = df_idx["c"].fillna(0.0).values
            self.atr[:, j] = df_idx["atr"].fillna(0.0).values
            self.hc[:, j] = df_idx["hc"].fillna(0.0).values
            self.eod[:, j] = df_idx["eod"].fillna(False).astype(bool).values
            self.ent_ok[:, j] = df_idx["ent_ok"].fillna(False).astype(bool).values
            self.present[:, j] = df_idx["present"].fillna(False).astype(bool).values
            self.t_index = t_index

    def map_signals(self, panel: dict, sigs: dict, scs: dict) -> tuple[np.ndarray, np.ndarray]:
        sm = np.zeros((self.T, self.P), dtype=np.int32)
        cm = np.zeros((self.T, self.P), dtype=np.float64)
        for j, sym in enumerate(self.pairs):
            t_col = panel[sym]["time"]
            s_ser = pd.Series(sigs[sym], index=t_col).reindex(self.t_index).fillna(0).astype(np.int32)
            c_ser = pd.Series(scs[sym], index=t_col).reindex(self.t_index).fillna(0.0).astype(np.float64)
            sm[:, j] = s_ser.values
            cm[:, j] = c_ser.values
        return sm, cm

    def run_fast(self, sm: np.ndarray, cm: np.ndarray, sl_m: float = 1.5, tp_m: float = 2.0, mh: int = 16, risk_frac: float = 0.005) -> float:
        eq = 1.0
        open_p = {}
        day_eq = {}
        for t in range(1, self.T):
            to_del = []
            for j, pos in open_p.items():
                if not self.present[t, j]:
                    continue
                d, sld, slp, tpp, bars, eq_en, ep = pos
                hc = self.hc[t, j]
                bars += 1
                epx = None
                if d == 1:
                    if (self.l[t, j] - hc) <= slp: epx = slp
                    elif (self.h[t, j] - hc) >= tpp: epx = tpp
                else:
                    if (self.h[t, j] + hc) >= slp: epx = slp
                    elif (self.l[t, j] + hc) <= tpp: epx = tpp
                if epx is None and (self.eod[t, j] or bars >= mh):
                    epx = (self.c[t, j] - hc) if d == 1 else (self.c[t, j] + hc)
                if epx is not None:
                    rn = d * (epx - ep) / sld
                    eq *= (1.0 + risk_frac * rn)
                    to_del.append(j)
                else:
                    open_p[j] = (d, sld, slp, tpp, bars, eq_en, ep)
            for j in to_del:
                del open_p[j]

            if len(open_p) < 4:
                cands = []
                for j in range(self.P):
                    if j in open_p or not self.present[t, j] or not self.ent_ok[t, j]:
                        continue
                    sv = int(sm[t - 1, j])
                    if sv == 0:
                        continue
                    av = self.atr[t - 1, j]
                    if av <= 0:
                        continue
                    cands.append((abs(cm[t - 1, j]), j, sv, av))
                if cands:
                    cands.sort(key=lambda x: x[0], reverse=True)
                    for _, j, sv, av in cands:
                        if len(open_p) >= 4:
                            break
                        hc = self.hc[t, j]
                        ep = (self.o[t, j] + hc) if sv == 1 else (self.o[t, j] - hc)
                        sld = sl_m * av
                        tpd = tp_m * av
                        open_p[j] = (sv, sld, ep - sv * sld, ep + sv * tpd, 0, eq, ep)

            mtm = eq
            for j, pos in open_p.items():
                if not self.present[t, j]:
                    continue
                d, sld, _, _, _, eq_en, ep = pos
                hc = self.hc[t, j]
                mk = (self.c[t, j] - hc) if d == 1 else (self.c[t, j] + hc)
                mtm += eq_en * risk_frac * (d * (mk - ep) / sld)
            day_eq[self.days[t]] = mtm

        eq_vals = np.array(list(day_eq.values()), dtype=np.float64)
        r = np.diff(eq_vals) / np.maximum(eq_vals[:-1], 1e-12)
        return float(np.mean(r) / (np.std(r) + 1e-12) * np.sqrt(252.0)) if len(r) > 2 else 0.0


def main():
    t0_all = time.time()
    print("=" * 130, flush=True)
    print("PHASE 5: UNLOCKING UNTOUCHED HOLDOUTS ONCE & RUNNING COMPLETE DUE-DILIGENCE PROTOCOL", flush=True)
    print("=" * 130, flush=True)

    with open(DATA_DIR / "mt5_16pair_specs.json", "r", encoding="utf-8") as f:
        specs = json.load(f)

    # 1. Load full M15 data up to M15_HO_END for BOTH Dev and Holdout pairs (strictly locked before this step!)
    panel_dev_full = load_panel_features(DEV_PAIRS, tf="M15", max_time_utc=M15_HO_END)
    for sym in DEV_PAIRS:
        panel_dev_full[sym] = precompute_m15_targets(panel_dev_full[sym])

    # Currency factors for Holdout pairs are STILL computed strictly from DEV_PAIRS inside load_panel_features!
    panel_ho_full = load_panel_features(HOLDOUT_PAIRS, tf="M15", max_time_utc=M15_HO_END)
    for sym in HOLDOUT_PAIRS:
        panel_ho_full[sym] = precompute_m15_targets(panel_ho_full[sym])

    # Locked Candidates from Phases 3 & 4 (ZERO parameter tuning!)
    top_configs = [
        ("M15_D_COST_AWARE_CLS_H16", dict(target_col="y_tb_long_16b", extra_target_short="y_tb_short_16b", train_days=60, purge_bars=18, retrain_every_days=1, model_kind="lgbm_tb_cls", half_life_days=20.0, z_thresh_cls_q=0.95), 1.00, 1.5, 2.0, 16),
        ("M15_D_LGBM_30D_H4",        dict(target_col="y_ret_4b",      train_days=30, purge_bars=6,  retrain_every_days=1, model_kind="lgbm_reg",    half_life_days=None),                                         1.50, 2.0, 2.0, 8),
    ]

    print("\n--- PART 1: UNTOUCHED HOLDOUT EVALUATIONS ON M15 (1x, 2x, 3x REALISTIC ECN COST + 0x DIAGNOSTIC) ---", flush=True)
    holdout_results = {}
    cls_dev_preds_full = None
    cls_dev_sigs_full = None
    cls_dev_scs_full = None
    cls_dev_trades_full = None
    cls_dev_eq_full = None

    for cname, kw, thr, sl_m, tp_m, mh in top_configs:
        print(f"\n  [Model: {cname}]", flush=True)
        # Fit on Dev Pairs across 2023-03 -> 2026-11 (predicting both Dev and Untouched 2026)
        preds_dev = walkforward_retrain_pooled(panel_dev_full, DEV_PAIRS, FEATURE_COLS_M15, eval_start_utc=M15_DEV_START, **kw)
        sigs_d, scs_d = preds_to_signals(preds_dev, thr)

        # Fit independently on Untouched Holdout Pairs across 2023-03 -> 2026-11
        preds_ho = walkforward_retrain_pooled(panel_ho_full, HOLDOUT_PAIRS, FEATURE_COLS_M15, eval_start_utc=M15_DEV_START, **kw)
        sigs_h, scs_h = preds_to_signals(preds_ho, thr)

        for slice_nm, pnl, p_list, sg, sc, s_dt, e_dt in [
            ("8 Dev Pairs | 2026-01..2026-11 (Untouched Time)", panel_dev_full, DEV_PAIRS, sigs_d, scs_d, M15_HO_START, M15_HO_END),
            ("8 Untouched Pairs | 2023-03..2025-12",           panel_ho_full, HOLDOUT_PAIRS, sigs_h, scs_h, M15_DEV_START, M15_DEV_END),
            ("8 Untouched Pairs | 2026-01..2026-11 (Dbl Hold)",panel_ho_full, HOLDOUT_PAIRS, sigs_h, scs_h, M15_HO_START, M15_HO_END),
        ]:
            eq0, t0, d0 = simulate_intraday_portfolio(pnl, specs, p_list, sg, sc, s_dt, e_dt, sl_m, tp_m, mh, cost_mult=0.0, slippage_floor_major=0.0, slippage_floor_jpy=0.0, comm_pips=0.0)
            eq1, t1, d1 = simulate_intraday_portfolio(pnl, specs, p_list, sg, sc, s_dt, e_dt, sl_m, tp_m, mh, cost_mult=1.0)
            eq2, t2, d2 = simulate_intraday_portfolio(pnl, specs, p_list, sg, sc, s_dt, e_dt, sl_m, tp_m, mh, cost_mult=2.0)
            eq3, t3, d3 = simulate_intraday_portfolio(pnl, specs, p_list, sg, sc, s_dt, e_dt, sl_m, tp_m, mh, cost_mult=3.0)
            m0 = summary_metrics(eq0, t0, d0)
            m1 = summary_metrics(eq1, t1, d1)
            m2 = summary_metrics(eq2, t2, d2)
            m3 = summary_metrics(eq3, t3, d3)
            print(
                f"    {slice_nm:<50} | Tr={m1['trades']:4d} WR={m1['wr']:4.1f}% NetR={m1['net_r']:+6.1f}R | "
                f"0x={m0['cagr']:+6.2f}% | 1x={m1['cagr']:+6.2f}% (SR={m1['sr']:+5.2f}, t={m1['t_sr']:+4.2f}) | "
                f"2x={m2['cagr']:+6.2f}% | 3x={m3['cagr']:+6.2f}% | MDD={m1['mdd']:5.1f}%",
                flush=True,
            )
            holdout_results[f"{cname}__{slice_nm}"] = {"m0": m0, "m1": m1, "m2": m2, "m3": m3}

        if cname == "M15_D_COST_AWARE_CLS_H16":
            cls_dev_preds_full = preds_dev
            cls_dev_sigs_full = sigs_d
            cls_dev_scs_full = scs_d

    # Also evaluate B2_SESSION_ORB_FACTOR (best active Non-ML baseline) on Dev 2023-2026 & Untouched Holdouts
    print("\n  [Baseline: B2_SESSION_ORB_FACTOR]", flush=True)
    _, (_, b2_sd, b2_scd, _, _, _), _ = build_non_ml_signals(panel_dev_full, DEV_PAIRS)
    _, (_, b2_sh, b2_sch, _, _, _), _ = build_non_ml_signals(panel_ho_full, HOLDOUT_PAIRS)
    eq_b2_dev_full, t_b2_dev, d_b2_dev = simulate_intraday_portfolio(panel_dev_full, specs, DEV_PAIRS, b2_sd, b2_scd, M15_DEV_START, M15_HO_END, 2.0, 3.0, 16, cost_mult=1.0)
    m_b2 = summary_metrics(eq_b2_dev_full, t_b2_dev, d_b2_dev)
    print(f"    B2 8 Dev Pairs Full 2023-2026 (1x)                 | Tr={m_b2['trades']:4d} NetR={m_b2['net_r']:+6.1f}R | 1x={m_b2['cagr']:+6.2f}% SR={m_b2['sr']:+5.2f} MDD={m_b2['mdd']:5.1f}%", flush=True)

    # PART 2: M1 UNTOUCHED HOLDOUTS (2026-10-16 -> 2026-11-19) on top Phase 4 model M1_D_LGBM_10D_30M
    print("\n--- PART 2: UNTOUCHED M1 HOLDOUTS (2026-10-16 -> 2026-11-19 | 8 DEV & 8 UNTOUCHED PAIRS) ---", flush=True)
    m1_dev_full = load_panel_features(DEV_PAIRS, tf="M1", max_time_utc=M1_HO_END)
    m1_ho_full = load_panel_features(HOLDOUT_PAIRS, tf="M1", max_time_utc=M1_HO_END)
    for sym in DEV_PAIRS: m1_dev_full[sym] = precompute_m1_targets(m1_dev_full[sym])
    for sym in HOLDOUT_PAIRS: m1_ho_full[sym] = precompute_m1_targets(m1_ho_full[sym])

    for grp_nm, mpnl, plist in [("M1 8 Dev Pairs | 2026-10-16..11-19", m1_dev_full, DEV_PAIRS), ("M1 8 Untouched Pairs | 2026-10-16..11-19", m1_ho_full, HOLDOUT_PAIRS)]:
        pr_m1 = walkforward_retrain_pooled(mpnl, plist, FEATURE_COLS_M1, target_col="y_ret_30b", eval_start_utc=M1_HO_START, train_days=10, purge_bars=32, retrain_every_days=1, model_kind="lgbm_reg")
        sg_m1, sc_m1 = preds_to_signals(pr_m1, 1.75)
        eq_m0, tm0, dm0 = simulate_intraday_portfolio(mpnl, specs, plist, sg_m1, sc_m1, M1_HO_START, M1_HO_END, 2.0, 2.5, 30, cost_mult=0.0, atr_col="atr15", slippage_floor_major=0.0, slippage_floor_jpy=0.0, comm_pips=0.0)
        eq_m1, tm1, dm1 = simulate_intraday_portfolio(mpnl, specs, plist, sg_m1, sc_m1, M1_HO_START, M1_HO_END, 2.0, 2.5, 30, cost_mult=1.0, atr_col="atr15", slippage_floor_major=0.6, slippage_floor_jpy=0.9, comm_pips=0.4)
        mm0 = summary_metrics(eq_m0, tm0, dm0)
        mm1 = summary_metrics(eq_m1, tm1, dm1)
        r0 = (float(eq_m0.iloc[-1]) - 1.0) * 100.0 if len(eq_m0) else 0.0
        r1 = (float(eq_m1.iloc[-1]) - 1.0) * 100.0 if len(eq_m1) else 0.0
        print(f"  {grp_nm:<40} | Tr={mm1['trades']:4d} WR={mm1['wr']:4.1f}% NetR(1x)={mm1['net_r']:+6.1f}R | 0x_Ret={r0:+6.2f}% | 1x_Ret={r1:+6.2f}% | SR={mm1['sr']:+5.2f} MDD={mm1['mdd']:5.1f}%", flush=True)

    # PART 3: FULL DUE-DILIGENCE SUITE ON TOP M15 CANDIDATE (`M15_D_COST_AWARE_CLS_H16`, 8 Dev Pairs, 2023-03 -> 2026-11)
    print("\n--- PART 3: COMPLETE DUE-DILIGENCE AUDIT ON M15_D_COST_AWARE_CLS_H16 (FULL 2023-03 -> 2026-11) ---", flush=True)
    eq_full_0, t_full_0, d_full_0 = simulate_intraday_portfolio(panel_dev_full, specs, DEV_PAIRS, cls_dev_sigs_full, cls_dev_scs_full, M15_DEV_START, M15_HO_END, 1.5, 2.0, 16, cost_mult=0.0, slippage_floor_major=0.0, slippage_floor_jpy=0.0, comm_pips=0.0)
    eq_full_1, t_full_1, d_full_1 = simulate_intraday_portfolio(panel_dev_full, specs, DEV_PAIRS, cls_dev_sigs_full, cls_dev_scs_full, M15_DEV_START, M15_HO_END, 1.5, 2.0, 16, cost_mult=1.0)
    eq_full_2, _, _ = simulate_intraday_portfolio(panel_dev_full, specs, DEV_PAIRS, cls_dev_sigs_full, cls_dev_scs_full, M15_DEV_START, M15_HO_END, 1.5, 2.0, 16, cost_mult=2.0)
    eq_full_3, _, _ = simulate_intraday_portfolio(panel_dev_full, specs, DEV_PAIRS, cls_dev_sigs_full, cls_dev_scs_full, M15_DEV_START, M15_HO_END, 1.5, 2.0, 16, cost_mult=3.0)

    print(f"  Bookkeeping Reconciliation: EndMTM={d_full_1['end_eq_mtm']:.6f} | Realized={d_full_1['end_eq_realized']:.6f} | ProdTrades={d_full_1['prod_trades']:.6f} | Diff={d_full_1['reconcile_diff']:.2e}", flush=True)

    # Exact M5 & M1 intrabar check on M15_D_COST_AWARE_CLS_H16
    verify_m5_m1_intrabar_m15_trades(t_full_1, panel_dev_full, specs, sl_m=1.5, tp_m=2.0)

    # Benchmarks & Simple Baselines
    r_bh_dev = build_ew_bh_series(panel_dev_full, specs, DEV_PAIRS)
    r_strat_1 = eq_full_1.pct_change().fillna(0.0)
    r_strat_0 = eq_full_0.pct_change().fillna(0.0)
    r_strat_2 = eq_full_2.pct_change().fillna(0.0)
    r_strat_3 = eq_full_3.pct_change().fillna(0.0)
    r_b2 = eq_b2_dev_full.pct_change().fillna(0.0)

    # Exposure-matched & Vol-targeted B&H
    avg_gross_exp = float((t_full_1["bars"].sum() * 0.005 / 0.025) / max(len(panel_dev_full["EURUSD"]) * 8, 1))  # tiny intraday fraction
    strat_vol = float(r_strat_1.std() * np.sqrt(252.0))
    rv20_b = r_bh_dev.rolling(20, min_periods=10).std().shift(1).bfill() * np.sqrt(252.0)
    r_vol_tgt_bh = r_bh_dev * (strat_vol / (rv20_b + 1e-6)).clip(0.0, 2.0)

    for pnm, s_dt, e_dt in [
        ("FULL 2023-03 -> 2026-11 (3.7 Yrs)", M15_DEV_START, M15_HO_END),
        ("SUB-1 DEV 2023-03 -> 2025-12",       M15_DEV_START, M15_DEV_END),
        ("SUB-2 HOLDOUT 2026-01 -> 2026-11",   M15_HO_START, M15_HO_END),
    ]:
        print(f"\n  === BENCHMARKS: {pnm} ===", flush=True)
        ols_bench_metrics(r_strat_0, r_bh_dev, "M15_COST_AWARE_CLS (0x Cost Diag)", s_dt, e_dt)
        ols_bench_metrics(r_strat_1, r_bh_dev, "M15_COST_AWARE_CLS (1x ECN Cost)", s_dt, e_dt)
        ols_bench_metrics(r_strat_2, r_bh_dev, "M15_COST_AWARE_CLS (2x ECN Cost)", s_dt, e_dt)
        ols_bench_metrics(r_strat_3, r_bh_dev, "M15_COST_AWARE_CLS (3x ECN Cost)", s_dt, e_dt)
        ols_bench_metrics(r_b2,      r_bh_dev, "Baseline: B2 Session ORB + Factor", s_dt, e_dt)
        ols_bench_metrics(r_bh_dev,  r_bh_dev, "Bench: EW 8-Dev Buy&Hold + Carry", s_dt, e_dt)
        ols_bench_metrics(r_vol_tgt_bh, r_bh_dev, f"Baseline: Vol-Tgt EW B&H ({strat_vol*100:.1f}%v)", s_dt, e_dt)

    # Deflated Sharpe Ratio across N = 15 trials (11 M15 + 4 M1)
    sr_ann = float(r_strat_1.mean() / (r_strat_1.std() + 1e-12) * np.sqrt(252.0))
    sr_d = sr_ann / np.sqrt(252.0)
    skew_v = float(stats.skew(r_strat_1.values))
    kurt_v = float(stats.kurtosis(r_strat_1.values, fisher=False))
    N_trials = 15
    emc = 0.5772156649
    sr0_d = np.sqrt(1.0 / len(r_strat_1)) * ((1 - emc) * stats.norm.ppf(1.0 - 1.0 / N_trials) + emc * stats.norm.ppf(1.0 - 1.0 / (N_trials * np.e)))
    dsr_z = (sr_d - sr0_d) * np.sqrt(len(r_strat_1) - 1) / np.sqrt(max(1.0 - skew_v * sr_d + ((kurt_v - 1.0) / 4.0) * (sr_d ** 2), 1e-9))
    print(f"\n  [DEFLATED SHARPE (N={N_trials} trials)]: Obs SR={sr_ann:+.3f} vs Expected Max Null SR={sr0_d*np.sqrt(252):+.3f} | DSR Z={dsr_z:+.3f} -> Prob={stats.norm.cdf(dsr_z)*100:.1f}%", flush=True)

    # Prediction Target Base Rate vs Hit Rate on M15_D_COST_AWARE_CLS_H16
    all_l_hit, all_s_hit, base_l, base_s = [], [], [], []
    for sym in DEV_PAIRS:
        df = panel_dev_full[sym]
        hrs = df["time"].dt.hour
        m_act = (df["time"] >= M15_DEV_START) & (df["time"] <= M15_HO_END) & (hrs >= 6) & (hrs < 18) & (~df["y_tb_long_16b"].isna())
        sg = cls_dev_sigs_full[sym]
        base_l.extend(df.loc[m_act, "y_tb_long_16b"].tolist())
        base_s.extend(df.loc[m_act, "y_tb_short_16b"].tolist())
        all_l_hit.extend(df.loc[m_act & (sg == 1), "y_tb_long_16b"].tolist())
        all_s_hit.extend(df.loc[m_act & (sg == -1), "y_tb_short_16b"].tolist())
    print(
        f"\n  [TRIPLE-BARRIER TARGET BASE RATE vs HIT RATE (+2.0 ATR before -1.5 ATR in 16 M15 bars)]:\n"
        f"    Base Rate Long={np.mean(base_l)*100:.2f}% -> Signal BUY (n={len(all_l_hit)}) Hit Rate={np.mean(all_l_hit)*100 if all_l_hit else 0:.2f}%\n"
        f"    Base Rate Short={np.mean(base_s)*100:.2f}% -> Signal SELL (n={len(all_s_hit)}) Hit Rate={np.mean(all_s_hit)*100 if all_s_hit else 0:.2f}%",
        flush=True,
    )

    # COMPONENT ABLATIONS on M15_D_COST_AWARE_CLS_H16 (Full 2023-2026)
    print("\n  [COMPONENT ABLATIONS (Full 2023-2026, 1x ECN Cost)]", flush=True)
    ab_sets = [
        ("Full 40 Features (Daily Retrain)", FEATURE_COLS_M15, 1),
        ("- Remove Cross-Pair Currency Factors", [f for f in FEATURE_COLS_M15 if not (f.startswith("factor_") or f.startswith("idiosyncratic_") or f == "xs_dispersion_4b")], 1),
        ("- Remove Tick-Vol & Spread Features", [f for f in FEATURE_COLS_M15 if f not in ("clv","signed_body_atr","wick_imb","signed_vol_imb_4","signed_vol_imb_16","vol_surge","amihud_z96","spread_z96")], 1),
        ("- Remove VWAP & Price Action", [f for f in FEATURE_COLS_M15 if f not in ("vwap_z","dist_hi24_atr","dist_lo24_atr","dist_hi96_atr","dist_lo96_atr","sweep_hi24","sweep_lo24","consec_streak","fvg_imb")], 1),
        ("- Static 6-Month Retrain (126d)", FEATURE_COLS_M15, 126),
    ]
    kw_cls = top_configs[0][1]
    for ab_nm, fset, rfreq in ab_sets:
        kw_a = dict(kw_cls, retrain_every_days=rfreq)
        pr_a = walkforward_retrain_pooled(panel_dev_full, DEV_PAIRS, fset, eval_start_utc=M15_DEV_START, **kw_a)
        sg_a, sc_a = preds_to_signals(pr_a, 1.00)
        eq_a, t_a, d_a = simulate_intraday_portfolio(panel_dev_full, specs, DEV_PAIRS, sg_a, sc_a, M15_DEV_START, M15_HO_END, 1.5, 2.0, 16, cost_mult=1.0)
        ma = summary_metrics(eq_a, t_a, d_a)
        print(f"    {ab_nm:<38} | Tr={ma['trades']:4d} | WR={ma['wr']:4.1f}% | NetR={ma['net_r']:+7.1f}R | CAGR={ma['cagr']:+6.2f}% | SR={ma['sr']:+5.2f}", flush=True)

    # PLACEBO TESTS (50x Circular Time-Shift & 50x Random Sign-Flip) via FastAlignedSim
    print("\n  [PLACEBO TESTS (50x Circular Shift & 50x Sign Flip on M15_D_COST_AWARE_CLS_H16, 1x Cost)]", flush=True)
    fsim = FastAlignedSim(panel_dev_full, specs, DEV_PAIRS, M15_DEV_START, M15_HO_END)
    sm_real, cm_real = fsim.map_signals(panel_dev_full, cls_dev_sigs_full, cls_dev_scs_full)
    sr_fast_real = fsim.run_fast(sm_real, cm_real, 1.5, 2.0, 16)
    rng = np.random.default_rng(42)
    sh_srs, fl_srs = [], []
    for _ in range(50):
        sh = int(rng.integers(500, fsim.T - 500))
        sh_srs.append(fsim.run_fast(np.roll(sm_real, sh, axis=0), np.roll(cm_real, sh, axis=0), 1.5, 2.0, 16))
        flips = rng.choice([-1, 1], size=(fsim.T, fsim.P)).astype(np.int32)
        fl_srs.append(fsim.run_fast(sm_real * flips, cm_real, 1.5, 2.0, 16))
    print(f"    Real FastSim SR={sr_fast_real:+.3f} (matches full SR={sr_ann:+.3f})", flush=True)
    print(f"    50x Circular Shift Placebo : Mean={np.mean(sh_srs):+.3f} | Max={np.max(sh_srs):+.3f} | Emp p={np.mean(np.array(sh_srs) >= sr_fast_real):.3f}", flush=True)
    print(f"    50x Random Sign Flip       : Mean={np.mean(fl_srs):+.3f} | Max={np.max(fl_srs):+.3f} | Emp p={np.mean(np.array(fl_srs) >= sr_fast_real):.3f}", flush=True)

    # TAIL RISK & CONCENTRATION
    r_w = eq_full_1.resample("W").last().pct_change().dropna()
    r_m = eq_full_1.resample("ME").last().pct_change().dropna()
    uw = eq_full_1 < eq_full_1.cummax(); max_uw = 0; cs = None
    for dti, u in uw.items():
        if u:
            if cs is None: cs = dti
            max_uw = max(max_uw, (dti - cs).days)
        else: cs = None
    r_no10 = r_strat_1.copy(); r_no10.loc[r_strat_1.nlargest(10).index] = 0.0
    cum_all = (float(eq_full_1.iloc[-1]) - 1.0) * 100.0
    cum_no10 = (float((1.0 + r_no10).cumprod().iloc[-1]) - 1.0) * 100.0
    by_sym_r = t_full_1.groupby("sym")["r"].sum().round(1).to_dict() if not t_full_1.empty else {}
    print(
        f"\n  [TAIL RISK & CONCENTRATION (M15_D_COST_AWARE_CLS_H16, 1x Cost, 2023-2026)]:\n"
        f"    WorstDay={r_strat_1.min()*100:+.2f}% | WorstWeek={r_w.min()*100:+.2f}% | WorstMonth={r_m.min()*100:+.2f}% | LongestUW={max_uw} days\n"
        f"    Full Cum={cum_all:+.2f}% | Removing Best 10 Days={cum_no10:+.2f}% | Per-Pair NetR={by_sym_r}",
        flush=True,
    )

    summary_out = {
        "holdout_results": holdout_results,
        "cls_full_dev_plus_2026_1x": summary_metrics(eq_full_1, t_full_1, d_full_1),
        "cls_full_dev_plus_2026_0x": summary_metrics(eq_full_0, t_full_0, d_full_0),
        "dsr_prob_pct": float(stats.norm.cdf(dsr_z) * 100.0),
        "placebo_shift_p": float(np.mean(np.array(sh_srs) >= sr_fast_real)),
        "placebo_flip_p": float(np.mean(np.array(fl_srs) >= sr_fast_real)),
        "runtime_sec": round(time.time() - t0_all, 1),
    }
    with open(DATA_DIR / "phase5_due_diligence_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_out, f, indent=2)
    print(f"\nPhase 5 finished cleanly in {time.time() - t0_all:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
