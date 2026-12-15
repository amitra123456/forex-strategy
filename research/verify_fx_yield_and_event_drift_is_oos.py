r"""
Skeptical IS -> OOS Verification of:
  A. JPY Rate-Differential & Credit-Spread Macro Gate (`USDJPY, EURJPY, GBPJPY, AUDJPY` ONLY — no broken textbook real-yield veto on Gold!)
  B. Scheduled FOMC (14:00 NY) + Morning 08:30 NY Macro Shock Drift (NFP / CPI captured causally at 09:30-10:00 NY when IEF 10Y Treasury ETF gaps >= 0.30% AND XAUUSD/USDJPY confirm!)
Evaluated strictly on 2015-2022 IS first, then 2023-2026 OOS and Last 1Y at 1x, 2x, 3x cost.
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

from trading.mt5_feed import initialize_mt5
from scripts.audit_last_1year_deployed_portfolio import DEPLOYED_10_ASSETS, load_xauusd_eei_trades
from research.audit_macro_drivers_and_event_drift import (
    FOMC_DATES,
    build_or_load_external_macro,
    compute_macro_alignment_score,
    load_full_2015_h1_panel,
    load_intraday_bond_dxy_mt5,
    cagr_mdd_sr,
)

NY_TZ = ZoneInfo("America/New_York")


def sim_targeted_macro(
    panel, swap_pts, point_sz, eei_df, macro_df, bond_h1,
    cost_mult=1.0, jpy_macro_gate=False, jpy_macro_tilt=False, fomc_drift=False, morning_0830_shock_drift=False
):
    syms = list(DEPLOYED_10_ASSETS.keys())
    all_times = sorted(set().union(*[set(panel[s]["time"]) for s in syms]))
    timeline = [ts for ts in all_times if ts >= pd.Timestamp("2015-01-01", tz="UTC")]
    t_idx = pd.Index(timeline, name="time")

    t_frame = pd.DataFrame({"time": timeline})
    m_aligned = pd.merge_asof(
        t_frame, macro_df.sort_values("avail_time"),
        left_on="time", right_on="avail_time", direction="backward"
    ).ffill().bfill()
    m_cols = ["us_yield_z20", "real_yield_z20", "breakeven_z20", "credit_risk_on_z20", "vix_level", "vix_shock_z5", "dxy_z20", "cyclical_cu_au_z20"]
    m_arr = {c: m_aligned[c].to_numpy(dtype=np.float64) for c in m_cols}

    # Intraday IEF H1 shock (both 1-bar return for 14:00 NY FOMC AND overnight gap return at 09:00/10:00 NY RTH open capturing 08:30 NY CPI/NFP!)
    ief_df = bond_h1["IEF"].copy()
    ief_df["gap_from_prev_close"] = ief_df["close"] / ief_df["close"].shift(1) - 1.0
    ief_r1 = ief_df["gap_from_prev_close"].reindex(t_idx).fillna(0.0).to_numpy(dtype=np.float64)
    uup_df = bond_h1["UUP"].copy()
    uup_df["gap_from_prev_close"] = uup_df["close"] / uup_df["close"].shift(1) - 1.0
    uup_r1 = uup_df["gap_from_prev_close"].reindex(t_idx).fillna(0.0).to_numpy(dtype=np.float64)

    fomc_set = set(pd.to_datetime(FOMC_DATES).date)

    arr = {}
    for s in syms:
        sub = panel[s].set_index("time").reindex(t_idx)
        arr[s] = {
            "present": (~sub["close"].isna()).values,
            "open": sub["open"].values.astype(np.float64),
            "high": sub["high"].values.astype(np.float64),
            "low": sub["low"].values.astype(np.float64),
            "close": sub["close"].values.astype(np.float64),
            "close_ffill": sub["close"].ffill().bfill().values.astype(np.float64),
            "is_fri": sub["is_friday_exit_bar"].fillna(False).values.astype(bool),
            "ny_wd": sub["ny_wd"].fillna(-1).values.astype(np.int32),
            "ny_hr": sub["ny_hr"].fillna(-1).values.astype(np.int32),
            "wd": sub["utc_weekday"].fillna(-1).values.astype(np.int32),
            "hr": sub["utc_hour"].fillna(-1).values.astype(np.int32),
            "atr": sub["atr"].values.astype(np.float64),
            "m20": sub["mom_20d_z"].values.astype(np.float64),
            "m60": sub["mom_60d_z"].values.astype(np.float64),
            "hi": sub["donch_hi"].values.astype(np.float64),
            "lo": sub["donch_lo"].values.astype(np.float64),
        }

    ny_dt_idx = pd.DatetimeIndex(timeline).tz_convert(NY_TZ)
    ny_dates = ny_dt_idx.date
    ny_hrs = ny_dt_idx.hour.to_numpy()
    ny_wds = ny_dt_idx.weekday.to_numpy()

    eei_by_h1_enter = {}
    if eei_df is not None and not eei_df.empty:
        for _, row in eei_df.iterrows():
            eei_by_h1_enter.setdefault(row["entry_time"].floor("h"), []).append(row.to_dict())

    open_e2, pending_e2, all_closed = {}, [], []
    active_eei = None
    equity = 1.0
    daily_eq = {}

    def est_swap_r_per_night(sym, direction, sl_dist):
        sw_l, sw_s, sw_mode = swap_pts[sym]
        if sw_mode != 1 or sl_dist <= 0:
            return 0.0
        return ((sw_l if direction == 1 else sw_s) * point_sz[sym]) / sl_dist

    for i, ts in enumerate(timeline):
        mrow = {c: m_arr[c][i] for c in m_cols}

        if active_eei is not None and active_eei["exit_time"] <= ts + pd.Timedelta(hours=1):
            equity *= (1.0 + 0.01 * active_eei["r"])
            all_closed.append(active_eei)
            active_eei = None

        if pending_e2:
            pending_e2.sort(key=lambda x: x[0], reverse=True)
            rem = []
            for item in pending_e2:
                prio, sym, direction, sl_dist, sig_step, risk_mult, tag = item
                if sym in open_e2 or (i - sig_step) > 4:
                    continue
                if sym == "XAUUSD" and active_eei is not None:
                    continue
                sa = arr[sym]
                if not sa["present"][i]:
                    rem.append(item); continue
                if len(open_e2) >= 5 or sa["is_fri"][i]:
                    continue
                if tag == "80H" and (sa["ny_wd"][i] == 4 and sa["ny_hr"][i] >= 12):
                    continue

                grp = DEPLOYED_10_ASSETS[sym]["grp"]
                if sum(1 for so in open_e2 if DEPLOYED_10_ASSETS[so]["grp"] == grp) >= DEPLOYED_10_ASSETS[sym]["gmax"]:
                    continue

                used_mrg = sum(p["margin_frac"] for p in open_e2.values()) + (0.04 if active_eei else 0.0)
                ev_cost_pen = 1.5 if tag != "80H" else 1.0
                half_cost = (DEPLOYED_10_ASSETS[sym]["cost_px"] * cost_mult * ev_cost_pen) / 2.0
                entry_p = sa["open"][i] + half_cost if direction == 1 else sa["open"][i] - half_cost
                if sl_dist <= 0 or np.isnan(sl_dist):
                    continue

                target_rf = 0.01 * risk_mult
                raw_nf = target_rf * entry_p / sl_dist
                if DEPLOYED_10_ASSETS[sym]["cls"] == "ETF":
                    nf = min(raw_nf, 0.18)
                    rf = nf * (sl_dist / entry_p)
                    mf = nf
                else:
                    rf = target_rf
                    mf = raw_nf * DEPLOYED_10_ASSETS[sym]["margin_rate"]

                if used_mrg + mf > 0.60:
                    continue

                open_e2[sym] = {
                    "sym": sym, "dir": direction, "entry_time": ts, "entry_p": entry_p,
                    "sl_dist": sl_dist, "sl_p": entry_p - direction * sl_dist,
                    "best_p": entry_p, "atr_entry": sl_dist / (2.0 if tag != "80H" else 2.5),
                    "risk_frac": rf, "margin_frac": mf, "swap_r": 0.0, "eq_entry": equity, "tag": tag,
                }
            pending_e2 = rem

        if ts in eei_by_h1_enter:
            for cand_eei in eei_by_h1_enter[ts]:
                if active_eei is not None or "XAUUSD" in open_e2:
                    continue
                used_mrg = sum(p["margin_frac"] for p in open_e2.values())
                if used_mrg + 0.04 > 0.60:
                    continue
                active_eei = cand_eei.copy()
                if active_eei["exit_time"] <= ts + pd.Timedelta(hours=1):
                    equity *= (1.0 + 0.01 * active_eei["r"])
                    all_closed.append(active_eei)
                    active_eei = None

        to_c = []
        for sym, pos in open_e2.items():
            sa = arr[sym]
            if not sa["present"][i]:
                continue
            half_cost = (DEPLOYED_10_ASSETS[sym]["cost_px"] * cost_mult) / 2.0
            d = pos["dir"]
            h_px, l_px, c_px = sa["high"][i], sa["low"][i], sa["close"][i]
            if sa["hr"][i] == 21:
                pos["swap_r"] += (3.0 if sa["wd"][i] == 2 else 1.0) * est_swap_r_per_night(sym, d, pos["sl_dist"])

            ex_r, ex_p = None, None
            tr_mult = 3.0 if pos["tag"] != "80H" else 4.0
            if d == 1:
                if (l_px - half_cost) <= pos["sl_p"]:
                    ex_r, ex_p = "SL", pos["sl_p"]
                else:
                    if h_px > pos["best_p"]: pos["best_p"] = h_px
                    ns = pos["best_p"] - tr_mult * pos["atr_entry"]
                    if ns > pos["sl_p"]: pos["sl_p"] = ns
            else:
                if (h_px + half_cost) >= pos["sl_p"]:
                    ex_r, ex_p = "SL", pos["sl_p"]
                else:
                    if l_px < pos["best_p"]: pos["best_p"] = l_px
                    ns = pos["best_p"] + tr_mult * pos["atr_entry"]
                    if ns < pos["sl_p"]: pos["sl_p"] = ns

            if ex_r is None and sa["is_fri"][i]:
                ex_p = (c_px - half_cost) if d == 1 else (c_px + half_cost)
                ex_r = "FRI_LIQ"

            if ex_r is not None:
                raw_r = d * (ex_p - pos["entry_p"]) / pos["sl_dist"] + pos["swap_r"]
                acct_r = raw_r * (pos["risk_frac"] / 0.01)
                equity *= (1.0 + 0.01 * acct_r)
                all_closed.append({
                    "engine": pos["tag"], "sym": sym, "grp": DEPLOYED_10_ASSETS[sym]["grp"],
                    "entry_time": pos["entry_time"], "exit_time": ts, "dir": d, "r": float(acct_r), "reason": ex_r,
                })
                to_c.append(sym)
        for sym in to_c:
            del open_e2[sym]

        mtm_eq = equity
        for sym, pos in open_e2.items():
            sa = arr[sym]
            cp = sa["close"][i] if sa["present"][i] else sa["close_ffill"][i]
            hc = (DEPLOYED_10_ASSETS[sym]["cost_px"] * cost_mult) / 2.0
            exp = (cp - hc) if pos["dir"] == 1 else (cp + hc)
            mtm_eq += pos["eq_entry"] * pos["risk_frac"] * (pos["dir"] * (exp - pos["entry_p"]) / pos["sl_dist"] + pos["swap_r"])
        daily_eq[ts.floor("D")] = mtm_eq

        # A. Scheduled FOMC 14:00 NY Bond-Confirmed Drift
        if fomc_drift and (ny_dates[i] in fomc_set) and (ny_hrs[i] == 14):
            ief_shock = ief_r1[i]
            uup_shock = uup_r1[i]
            if abs(ief_shock) >= 0.0018:
                dovish = ief_shock > 0
                for ev_sym, ev_dir in [("XAUUSD", 1 if dovish else -1), ("USDJPY", -1 if dovish else 1)]:
                    if ev_sym in open_e2 or any(p[1] == ev_sym for p in pending_e2): continue
                    sa = arr[ev_sym]
                    if not sa["present"][i] or np.isnan(sa["atr"][i]) or sa["atr"][i] <= 0: continue
                    if (sa["close"][i] - sa["open"][i]) * ev_dir < 0.60 * sa["atr"][i]: continue
                    if uup_shock != 0.0 and ((dovish and uup_shock > 0.0015) or ((not dovish) and uup_shock < -0.0015)): continue
                    pending_e2.append((5.0, ev_sym, ev_dir, 2.0 * sa["atr"][i], i, 1.0, "FOMC_DRIFT"))

        # B. 08:30 NY CPI / NFP / Retail-Sales Bond-Shock Drift (Causally observed at 09:00-10:00 NY RTH open of IEF!)
        # When 10Y Treasury ETF `IEF` gaps >= 0.35% from yesterday's close at 09:30-10:00 NY (`ny_hrs == 9`),
        # AND XAUUSD / USDJPY 2-hour move since 08:00 NY >= 1.0x H1 ATR in the same direction!
        if morning_0830_shock_drift and (ny_hrs[i] == 9) and (ny_wds[i] <= 4) and i >= 2:
            ief_gap = ief_r1[i]
            uup_gap = uup_r1[i]
            if abs(ief_gap) >= 0.0035:
                dovish = ief_gap > 0
                for ev_sym, ev_dir in [("XAUUSD", 1 if dovish else -1), ("USDJPY", -1 if dovish else 1)]:
                    if ev_sym in open_e2 or any(p[1] == ev_sym for p in pending_e2): continue
                    sa = arr[ev_sym]
                    if not sa["present"][i] or not sa["present"][i - 1] or np.isnan(sa["atr"][i]) or sa["atr"][i] <= 0: continue
                    move_2h = (sa["close"][i] - sa["open"][i - 1]) * ev_dir
                    if move_2h < 1.0 * sa["atr"][i]: continue
                    if uup_gap != 0.0 and ((dovish and uup_gap > 0.0015) or ((not dovish) and uup_gap < -0.0015)): continue
                    pending_e2.append((4.5, ev_sym, ev_dir, 2.0 * sa["atr"][i], i, 1.0, "MACRO_0830_DRIFT"))

        # C. Cross-Asset 80h Breakout + Targeted JPY Yield/Credit Macro Filter
        for sym in syms:
            if sym in open_e2 or any(p[1] == sym for p in pending_e2): continue
            sa = arr[sym]
            if not sa["present"][i]: continue
            if sa["wd"][i] >= 5 or (sa["ny_wd"][i] == 4 and sa["ny_hr"][i] >= 12): continue
            if DEPLOYED_10_ASSETS[sym]["cls"] == "24H" and not (6 <= sa["hr"][i] <= 16): continue

            m20, m60, av, hi, lo, cs = sa["m20"][i], sa["m60"][i], sa["atr"][i], sa["hi"][i], sa["lo"][i], sa["close"][i]
            if np.isnan(m20) or np.isnan(m60) or np.isnan(av) or np.isnan(hi) or av <= 0: continue
            mtr = 0.5 * m20 + 0.5 * m60
            sig = 1 if (cs > hi and mtr >= 0.30) else (-1 if (cs < lo and mtr <= -0.30) else 0)
            if sig == 0: continue

            sl_d = 2.5 * av
            sw_r = est_swap_r_per_night(sym, sig, sl_d)
            if sw_r < -0.020 and abs(mtr) < 1.25: continue

            is_jpy = DEPLOYED_10_ASSETS[sym]["grp"] == "JPY"
            m_sc = compute_macro_alignment_score(sym, sig, mrow) if (jpy_macro_gate and is_jpy) else 0.0
            if jpy_macro_gate and is_jpy and m_sc < -0.20:
                continue

            risk_mult = 1.0
            if jpy_macro_tilt and is_jpy:
                if m_sc >= 0.40:
                    risk_mult = 1.25
                elif m_sc < 0.05:
                    risk_mult = 0.70

            prio = abs(mtr) + 15.0 * sw_r + (0.75 * m_sc if (jpy_macro_gate and is_jpy) else 0.0)
            pending_e2.append((prio, sym, sig, sl_d, i, risk_mult, "80H"))

    return pd.Series(daily_eq).sort_index(), pd.DataFrame(all_closed)


def main():
    initialize_mt5()
    macro_df = build_or_load_external_macro(force=False)
    panel, swap_pts, point_sz = load_full_2015_h1_panel()
    bond_h1 = load_intraday_bond_dxy_mt5()

    variants = [
        ("0. Baseline: Price-Only Core (80h + Swap + EEI)",                  dict(jpy_macro_gate=False, jpy_macro_tilt=False, fomc_drift=False, morning_0830_shock_drift=False)),
        ("1. + JPY Yield/Credit/DXY Macro Gate Only",                        dict(jpy_macro_gate=True,  jpy_macro_tilt=False, fomc_drift=False, morning_0830_shock_drift=False)),
        ("2. + FOMC (14:00 NY) Bond-Confirmed Drift Only",                   dict(jpy_macro_gate=False, jpy_macro_tilt=False, fomc_drift=True,  morning_0830_shock_drift=False)),
        ("3. + FOMC + 08:30 NY CPI/NFP Bond-Gap Drift Only",                 dict(jpy_macro_gate=False, jpy_macro_tilt=False, fomc_drift=True,  morning_0830_shock_drift=True)),
        ("4. COMBINED: JPY Yield/Credit Gate + FOMC & 08:30 Bond-Gap Drift", dict(jpy_macro_gate=True,  jpy_macro_tilt=True,  fomc_drift=True,  morning_0830_shock_drift=True)),
    ]

    print("=" * 138, flush=True)
    print("TARGETED MACRO AUDIT: JPY YIELD/CREDIT GATE + FOMC & 08:30 NY CPI/NFP BOND-CONFIRMED DRIFT (IS 2015-2022 -> OOS 2023-2026 -> LAST 1Y)", flush=True)
    print("=" * 138, flush=True)

    for cm in (1.0, 2.0, 3.0):
        eei_df = load_xauusd_eei_trades(cost_mult=cm)
        print(f"\n--- COST TIER: {cm:.0f}x BROKER SPREAD/SLIPPAGE + ACTUAL MT5 SWAPS ---", flush=True)
        print(f"  {'Configuration':<64} | {'IS(15-22) CAGR/MDD/SR':<25} | {'OOS(23-26) CAGR/MDD/SR':<26} | {'Last 1Y Ret / MDD / SR'}", flush=True)
        print("  " + "-" * 134, flush=True)
        for lbl, kw in variants:
            eq, tr = sim_targeted_macro(panel, swap_pts, point_sz, eei_df, macro_df, bond_h1, cost_mult=cm, **kw)
            _, _, cg_i, dd_i, sr_i = cagr_mdd_sr(eq, tr, "2015-01-01", "2022-11-01", ann=True)
            _, _, cg_o, dd_o, sr_o = cagr_mdd_sr(eq, tr, "2023-01-01", "2026-11-18", ann=True)
            nt_1, _, rt_1, dd_1, sr_1 = cagr_mdd_sr(eq, tr, "2025-11-18", "2026-11-18", ann=False)
            print(
                f"  {lbl:<64} | {cg_i:+6.2f}% / {dd_i:4.1f}% / {sr_i:+5.2f} | "
                f"{cg_o:+6.2f}% / {dd_o:4.1f}% / {sr_o:+5.2f} | {rt_1:+6.2f}% / {dd_1:4.1f}% / {sr_1:+5.2f} ({nt_1:3d}tr)",
                flush=True,
            )

    eei_1x = load_xauusd_eei_trades(cost_mult=1.0)
    _, tr_comb = sim_targeted_macro(
        panel, swap_pts, point_sz, eei_1x, macro_df, bond_h1, cost_mult=1.0,
        jpy_macro_gate=True, jpy_macro_tilt=True, fomc_drift=True, morning_0830_shock_drift=True
    )
    print("\n=== EVENT DRIFT SUB-ENGINE BREAKDOWN (1.5x News Slippage Included) ===", flush=True)
    for k in ["FOMC_DRIFT", "MACRO_0830_DRIFT"]:
        si = tr_comb[(tr_comb["engine"] == k) & (tr_comb["exit_time"] < "2023-01-01")]
        so = tr_comb[(tr_comb["engine"] == k) & (tr_comb["exit_time"] >= "2023-01-01")]
        s1 = tr_comb[(tr_comb["engine"] == k) & (tr_comb["exit_time"] >= "2025-11-18")]
        print(f"  {k:<18} | IS(15-22): {len(si):3d}tr {si['r'].sum():+6.2f}R | OOS(23-26): {len(so):3d}tr {so['r'].sum():+6.2f}R | Last 1Y: {len(s1):2d}tr {s1['r'].sum():+5.2f}R", flush=True)


if __name__ == "__main__":
    main()
