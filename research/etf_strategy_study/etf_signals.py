r"""
Signal Generators for All 8 Pre-Registered US ETF Strategies (Family A Swing & Family B Intraday M15)
=====================================================================================================
Generates execution events strictly aligned to causal decision completion timestamps and next-bar
execution timestamps (`t_exec_utc`), allowing exact identical evaluation on both M15 and M5 intrabar replay.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _init_event_store() -> dict:
    # Returns per-symbol lists of tuples:
    # entry: (t_exec_utc, dir, sl_px, tp_px, sl_dist, tp_dist, score)
    # exit : (t_exec_utc,)
    return {}


def _build_day_bar_index(df: pd.DataFrame) -> dict:
    """Fast lookup map ny_date -> (start_idx, end_idx_excl, mins_arr, ts_arr, o, h, l, c, v)."""
    dates = df["ny_date"].to_numpy()
    mins = df["ny_mins"].to_numpy(dtype=np.int32)
    ts = df["time"].tolist()
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    v = np.maximum(df["tick_volume"].to_numpy(dtype=np.float64), 1.0)

    out = {}
    n = len(dates)
    i = 0
    while i < n:
        d = dates[i]
        j = i + 1
        while j < n and dates[j] == d:
            j += 1
        out[d] = (i, j)
        i = j
    return {
        "bounds": out, "mins": mins, "ts": ts,
        "o": o, "h": h, "l": l, "c": c, "v": v,
    }


def _map_1545_exec_ts(bars_m15: Dict[str, pd.DataFrame], etfs: List[str]) -> Dict[str, dict]:
    res = {}
    for sym in etfs:
        df = bars_m15[sym]
        sub = df[df["ny_mins"] == 945]
        res[sym] = dict(zip(sub["ny_date"].tolist(), sub["time"].tolist()))
    return res


def build_a1_signals(
    bars_m15: Dict[str, pd.DataFrame],
    daily_tables: Dict[str, pd.DataFrame],
    etfs: List[str],
    rsi_entry: float = 15.0,
    rsi_exit: float = 70.0,
    use_sma200: bool = True,
    sl_atr_mult: float = 3.0,
) -> Tuple[dict, dict, dict]:
    ts_1545 = _map_1545_exec_ts(bars_m15, etfs)
    entries = {s: [] for s in etfs}
    exits = {s: [] for s in etfs}

    for sym in etfs:
        tab = daily_tables[sym]
        t_map = ts_1545[sym]
        for ny_date, row in tab.iterrows():
            if not bool(row["can_trade_1545"]):
                continue
            tex = t_map.get(ny_date)
            if tex is None:
                continue
            atr = float(row["atr14_prev"])
            sig_c = float(row["sig_close"])
            sma200 = float(row["sma200_1530"]) if pd.notna(row["sma200_1530"]) else np.nan
            rsi2 = float(row["rsi2_1530"])
            prev_hi = float(row["prev_high"]) if pd.notna(row["prev_high"]) else np.nan
            if np.isnan(atr) or atr <= 0 or np.isnan(prev_hi):
                continue

            if (sig_c > prev_hi) or (rsi2 > rsi_exit):
                exits[sym].append(tex)

            trend_ok = (not use_sma200) or (pd.notna(sma200) and sig_c > sma200)
            if trend_ok and (rsi2 < rsi_entry):
                entries[sym].append((tex, 1, 0.0, 0.0, sl_atr_mult * atr, 0.0, 100.0 - rsi2))

    meta = {"max_hold_days": 4, "intraday_only": False, "max_concurrent": 4, "slot_weight": 0.25}
    return entries, exits, meta


def build_a2_signals(
    bars_m15: Dict[str, pd.DataFrame],
    daily_tables: Dict[str, pd.DataFrame],
    etfs: List[str],
    ibs_entry: float = 0.20,
    ibs_exit: float = 0.75,
    ret2d_atr: float = -0.50,
    use_sma200: bool = True,
    sl_atr_mult: float = 3.0,
) -> Tuple[dict, dict, dict]:
    ts_1545 = _map_1545_exec_ts(bars_m15, etfs)
    entries = {s: [] for s in etfs}
    exits = {s: [] for s in etfs}

    for sym in etfs:
        tab = daily_tables[sym]
        t_map = ts_1545[sym]
        for ny_date, row in tab.iterrows():
            if not bool(row["can_trade_1545"]):
                continue
            tex = t_map.get(ny_date)
            if tex is None:
                continue
            atr = float(row["atr14_prev"])
            sig_c = float(row["sig_close"])
            sma200 = float(row["sma200_1530"]) if pd.notna(row["sma200_1530"]) else np.nan
            ibs = float(row["ibs_1530"])
            r2d = float(row["ret_2d_px"]) if pd.notna(row["ret_2d_px"]) else np.nan
            prev_hi = float(row["prev_high"]) if pd.notna(row["prev_high"]) else np.nan
            if np.isnan(atr) or atr <= 0 or np.isnan(prev_hi) or np.isnan(r2d):
                continue

            if (ibs > ibs_exit) or (sig_c > prev_hi):
                exits[sym].append(tex)

            trend_ok = (not use_sma200) or (pd.notna(sma200) and sig_c > sma200)
            if trend_ok and (ibs < ibs_entry) and (r2d < ret2d_atr * atr):
                entries[sym].append((tex, 1, 0.0, 0.0, sl_atr_mult * atr, 0.0, 1.0 - ibs))

    meta = {"max_hold_days": 4, "intraday_only": False, "max_concurrent": 4, "slot_weight": 0.25}
    return entries, exits, meta


def build_a3_xs_signals(
    bars_m15: Dict[str, pd.DataFrame],
    daily_tables: Dict[str, pd.DataFrame],
    etfs: List[str],
    top_n: int = 2,
    long_only: bool = False,
    short_only: bool = False,
    sl_atr_mult: float = 3.0,
) -> Tuple[dict, dict, dict]:
    ts_1545 = _map_1545_exec_ts(bars_m15, etfs)
    entries = {s: [] for s in etfs}
    exits = {s: [] for s in etfs}

    all_dates = sorted(set().union(*[daily_tables[s].index.tolist() for s in etfs]))
    prev_dir = {s: 0 for s in etfs}

    for dt in all_dates:
        # Check weekday from any available ETF on dt
        avail = []
        wd = None
        for s in etfs:
            if dt not in daily_tables[s].index:
                continue
            row = daily_tables[s].loc[dt]
            wd = int(row["ny_wd"])
            if not bool(row["can_trade_1545"]):
                continue
            tex = ts_1545[s].get(dt)
            r3 = row["ret_3d_z"]
            atr = row["atr14_prev"]
            if tex is not None and pd.notna(r3) and pd.notna(atr) and atr > 0:
                avail.append((float(r3), s, tex, float(atr)))

        if wd == 4:
            # Friday: simulator auto-liquidates at 15:45 NY, so target resets to 0
            prev_dir = {s: 0 for s in etfs}
            continue

        if len(avail) < 2 * top_n + 2:
            continue

        avail.sort(key=lambda x: x[0])
        new_targets = {s: 0 for s in etfs}
        scores = {}
        atrs = {}
        tex_map = {}

        if not short_only:
            for r3, s, tex, atr in avail[:top_n]:
                new_targets[s] = 1
                scores[s] = abs(r3)
                atrs[s] = atr
                tex_map[s] = tex
        if not long_only:
            for r3, s, tex, atr in avail[-top_n:]:
                new_targets[s] = -1
                scores[s] = abs(r3)
                atrs[s] = atr
                tex_map[s] = tex

        for _, s, tex, atr in avail:
            nd = new_targets[s]
            pd_old = prev_dir[s]
            if pd_old != 0 and nd != pd_old:
                exits[s].append(tex)
            if nd != 0 and nd != pd_old:
                entries[s].append((tex, nd, 0.0, 0.0, sl_atr_mult * atr, 0.0, scores[s]))
            prev_dir[s] = nd

    meta = {"max_hold_days": 999, "intraday_only": False, "max_concurrent": 2 * top_n, "slot_weight": 0.25}
    return entries, exits, meta


def build_a4_ml_signals(
    bars_m15: Dict[str, pd.DataFrame],
    daily_tables: Dict[str, pd.DataFrame],
    etfs: List[str],
    prob_thresh: float = 0.55,
    c_reg: float = 0.2,
    use_sma200: bool = False,
    sl_atr_mult: float = 3.0,
) -> Tuple[dict, dict, dict]:
    ts_1545 = _map_1545_exec_ts(bars_m15, etfs)
    entries = {s: [] for s in etfs}
    exits = {s: [] for s in etfs}

    # Precompute cross-sectional 3d return rank strictly across provided `etfs` per day
    r3_panel = pd.concat([daily_tables[s]["ret_3d_z"].rename(s) for s in etfs], axis=1)
    xs_rank_panel = r3_panel.rank(axis=1, pct=True).fillna(0.5)

    # Assemble candidate dataframe across ETFs
    rows = []
    for sym in etfs:
        tab = daily_tables[sym].copy()
        tab["xs_ret_rank"] = xs_rank_panel[sym]
        # Purely training target (only used strictly inside purged historical train years <= cutoff)
        tab["fwd_2d_close"] = tab["d_close"].shift(-2)
        tab["fwd_2d_date"] = pd.Series(tab.index, index=tab.index).shift(-2)
        tab["sym"] = sym
        t_map = ts_1545[sym]

        for ny_date, r in tab.iterrows():
            if not bool(r["can_trade_1545"]):
                continue
            tex = t_map.get(ny_date)
            if tex is None:
                continue
            atr = float(r["atr14_prev"])
            sig_c = float(r["sig_close"])
            prev_hi = float(r["prev_high"]) if pd.notna(r["prev_high"]) else np.nan
            rsi2 = float(r["rsi2_1530"])
            if np.isnan(atr) or atr <= 0 or np.isnan(prev_hi):
                continue

            if (sig_c > prev_hi) or (rsi2 > 70.0):
                exits[sym].append(tex)

            if (rsi2 < 25.0) or (float(r["ibs_1530"]) < 0.25):
                if use_sma200 and (pd.isna(r["sma200_1530"]) or sig_c <= float(r["sma200_1530"])):
                    continue
                op1545 = float(r["open_1545"])
                f2c = float(r["fwd_2d_close"]) if pd.notna(r["fwd_2d_close"]) else np.nan
                y_val = 1 if (not np.isnan(f2c) and op1545 > 0 and ((f2c - op1545) / op1545) > 0.0007) else 0
                rows.append({
                    "sym": sym,
                    "ny_date": ny_date,
                    "year": int(ny_date[:4]),
                    "tex": tex,
                    "atr": atr,
                    "fwd_2d_date": str(r["fwd_2d_date"]) if pd.notna(r["fwd_2d_date"]) else "9999-12-31",
                    "has_label": 0 if np.isnan(f2c) else 1,
                    "y": y_val,
                    "rsi2": rsi2 / 100.0,
                    "ibs": float(r["ibs_1530"]),
                    "ret_3d_z": float(r["ret_3d_z"]) if pd.notna(r["ret_3d_z"]) else 0.0,
                    "dist_sma200_atr": float(r["dist_sma200_atr"]) if pd.notna(r["dist_sma200_atr"]) else 0.0,
                    "vix_lvl": float(r["vix_prev_close"]) / 20.0,
                    "vix_5d_chg": float(r["vix_prev_5d_chg"]),
                    "atr_pct_ratio": float(r["atr_pct_ratio"]) if pd.notna(r["atr_pct_ratio"]) else 1.0,
                    "overnight_gap_z": float(r["overnight_gap_z"]) if pd.notna(r["overnight_gap_z"]) else 0.0,
                    "xs_ret_rank": float(r["xs_ret_rank"]),
                    "dow": float(r["ny_wd"]),
                })

    cdf = pd.DataFrame(rows)
    if cdf.empty:
        return entries, exits, {"max_hold_days": 4, "intraday_only": False, "max_concurrent": 4, "slot_weight": 0.25}

    feat_cols = [
        "rsi2", "ibs", "ret_3d_z", "dist_sma200_atr", "vix_lvl",
        "vix_5d_chg", "atr_pct_ratio", "overnight_gap_z", "xs_ret_rank", "dow",
    ]
    years = sorted(cdf["year"].unique().tolist())
    first_yr = years[0]

    for yr in years:
        # Expanding window: predict starting yr >= first_yr + 2 (so 2015 when series starts 2013)
        if yr < first_yr + 2:
            continue
        cutoff_str = f"{yr - 1}-12-15"  # >= 10 trading-day purge gap before Jan 1 of `yr`
        tr = cdf[(cdf["ny_date"] <= cutoff_str) & (cdf["fwd_2d_date"] < f"{yr}-01-01") & (cdf["has_label"] == 1)]
        te = cdf[cdf["year"] == yr]
        if len(tr) < 100 or len(te) == 0 or tr["y"].nunique() < 2:
            continue

        X_tr = np.nan_to_num(tr[feat_cols].to_numpy(dtype=np.float64), copy=True, nan=0.0)
        y_tr = tr["y"].to_numpy(dtype=np.int32)
        X_te = np.nan_to_num(te[feat_cols].to_numpy(dtype=np.float64), copy=True, nan=0.0)

        pipe = Pipeline([
            ("sc", StandardScaler()),
            ("lr", LogisticRegression(C=c_reg, max_iter=1000, random_state=42)),
        ])
        pipe.fit(X_tr, y_tr)
        probs = pipe.predict_proba(X_te)[:, 1]

        for idx_row, p in zip(te.itertuples(), probs):
            if p >= prob_thresh:
                entries[idx_row.sym].append((idx_row.tex, 1, 0.0, 0.0, sl_atr_mult * idx_row.atr, 0.0, float(p)))

    meta = {"max_hold_days": 4, "intraday_only": False, "max_concurrent": 4, "slot_weight": 0.25}
    return entries, exits, meta


def build_b1_gap_fade_signals(
    bars_m15: Dict[str, pd.DataFrame],
    daily_tables: Dict[str, pd.DataFrame],
    etfs: List[str],
    min_gap_atr: float = 0.40,
    max_gap_atr: float = 1.80,
    max_exp_atr: float = 0.50,
    fill_frac: float = 0.80,
    sl_atr: float = 1.00,
) -> Tuple[dict, dict, dict]:
    entries = {s: [] for s in etfs}
    exits = {s: [] for s in etfs}

    for sym in etfs:
        df = bars_m15[sym]
        idx_info = _build_day_bar_index(df)
        tab = daily_tables[sym]
        mins = idx_info["mins"]
        ts = idx_info["ts"]
        o, c = idx_info["o"], idx_info["c"]

        for dt, (i0, i1) in idx_info["bounds"].items():
            if i1 - i0 < 3 or dt not in tab.index:
                continue
            if mins[i0] != 570 or mins[i0 + 1] != 585:
                continue
            r = tab.loc[dt]
            prev_c = r["prev_close"]
            atr = r["atr14_prev"]
            if pd.isna(prev_c) or pd.isna(atr) or atr <= 0:
                continue
            prev_c, atr = float(prev_c), float(atr)

            gap = o[i0] - prev_c
            agap = abs(gap) / atr
            if agap < min_gap_atr or agap > max_gap_atr:
                continue

            d = -1 if gap > 0 else 1
            exp_bar1 = (c[i0] - o[i0]) if gap > 0 else (o[i0] - c[i0])
            if exp_bar1 > max_exp_atr * atr:
                continue

            tp_px = prev_c + (1.0 - fill_frac) * gap
            # Ensure remaining fill ahead at 09:30 close
            if d * (tp_px - c[i0]) <= 0.15 * atr:
                continue

            tex = pd.Timestamp(ts[i0 + 1]).tz_localize("UTC") if pd.Timestamp(ts[i0 + 1]).tzinfo is None else pd.Timestamp(ts[i0 + 1])
            entries[sym].append((tex, d, 0.0, tp_px, sl_atr * atr, 0.0, agap))

    meta = {"max_hold_days": 1, "intraday_only": True, "max_concurrent": 4, "slot_weight": 0.25}
    return entries, exits, meta


def build_b2_first30m_mom_signals(
    bars_m15: Dict[str, pd.DataFrame],
    daily_tables: Dict[str, pd.DataFrame],
    etfs: List[str],
    min_r30_atr: float = 0.50,
    clv_thresh: float = 0.70,
    sl_atr: float = 1.00,
) -> Tuple[dict, dict, dict]:
    entries = {s: [] for s in etfs}
    exits = {s: [] for s in etfs}

    for sym in etfs:
        df = bars_m15[sym]
        idx_info = _build_day_bar_index(df)
        tab = daily_tables[sym]
        mins = idx_info["mins"]
        ts = idx_info["ts"]
        h, l, c = idx_info["h"], idx_info["l"], idx_info["c"]

        for dt, (i0, i1) in idx_info["bounds"].items():
            if i1 - i0 < 4 or dt not in tab.index:
                continue
            if mins[i0] != 570 or mins[i0 + 1] != 585 or mins[i0 + 2] != 600:
                continue
            r = tab.loc[dt]
            prev_c, atr = r["prev_close"], r["atr14_prev"]
            if pd.isna(prev_c) or pd.isna(atr) or atr <= 0:
                continue
            prev_c, atr = float(prev_c), float(atr)

            r30 = c[i0 + 1] - prev_c
            hi30 = max(h[i0], h[i0 + 1])
            lo30 = min(l[i0], l[i0 + 1])
            clv30 = (c[i0 + 1] - lo30) / (hi30 - lo30 + 1e-9)

            d = 0
            if r30 >= min_r30_atr * atr and clv30 >= clv_thresh:
                d = 1
            elif r30 <= -min_r30_atr * atr and clv30 <= (1.0 - clv_thresh):
                d = -1
            if d == 0:
                continue

            tex = pd.Timestamp(ts[i0 + 2]).tz_localize("UTC") if pd.Timestamp(ts[i0 + 2]).tzinfo is None else pd.Timestamp(ts[i0 + 2])
            entries[sym].append((tex, d, 0.0, 0.0, sl_atr * atr, 0.0, abs(r30) / atr))

    meta = {"max_hold_days": 1, "intraday_only": True, "max_concurrent": 4, "slot_weight": 0.25}
    return entries, exits, meta


def build_b3_orb30_vwap_signals(
    bars_m15: Dict[str, pd.DataFrame],
    daily_tables: Dict[str, pd.DataFrame],
    etfs: List[str],
    sl_min_atr: float = 0.50,
    sl_max_atr: float = 1.20,
    tp_rr: float = 2.0,
) -> Tuple[dict, dict, dict]:
    entries = {s: [] for s in etfs}
    exits = {s: [] for s in etfs}

    for sym in etfs:
        df = bars_m15[sym]
        idx_info = _build_day_bar_index(df)
        tab = daily_tables[sym]
        mins = idx_info["mins"]
        ts = idx_info["ts"]
        h, l, c, v = idx_info["h"], idx_info["l"], idx_info["c"], idx_info["v"]

        for dt, (i0, i1) in idx_info["bounds"].items():
            if i1 - i0 < 5 or dt not in tab.index:
                continue
            if mins[i0] != 570 or mins[i0 + 1] != 585:
                continue
            atr = tab.loc[dt, "atr14_prev"]
            if pd.isna(atr) or atr <= 0:
                continue
            atr = float(atr)

            orb_hi = max(h[i0], h[i0 + 1])
            orb_lo = min(l[i0], l[i0 + 1])
            cum_tpv = 0.0
            cum_v = 0.0
            for k in range(i0, i1 - 1):
                tp_b = (h[k] + l[k] + c[k]) / 3.0
                cum_tpv += tp_b * v[k]
                cum_v += v[k]
                vwap = cum_tpv / cum_v
                if 600 <= mins[k] <= 825:  # 10:00..13:45 bar closes -> fill 10:15..14:00 open
                    d = 0
                    if c[k] > orb_hi and c[k] > vwap:
                        d = 1
                        opp = orb_lo
                    elif c[k] < orb_lo and c[k] < vwap:
                        d = -1
                        opp = orb_hi
                    if d != 0:
                        sl_dist = float(np.clip(abs(c[k] - opp), sl_min_atr * atr, sl_max_atr * atr))
                        tp_dist = tp_rr * sl_dist
                        tex = pd.Timestamp(ts[k + 1]).tz_localize("UTC") if pd.Timestamp(ts[k + 1]).tzinfo is None else pd.Timestamp(ts[k + 1])
                        entries[sym].append((tex, d, 0.0, 0.0, sl_dist, tp_dist, abs(c[k] - vwap) / atr))
                        break

    meta = {"max_hold_days": 1, "intraday_only": True, "max_concurrent": 4, "slot_weight": 0.25}
    return entries, exits, meta


def build_b4_late_day_mom_signals(
    bars_m15: Dict[str, pd.DataFrame],
    daily_tables: Dict[str, pd.DataFrame],
    etfs: List[str],
    min_r_atr: float = 0.30,
    sl_atr: float = 0.75,
) -> Tuple[dict, dict, dict]:
    entries = {s: [] for s in etfs}
    exits = {s: [] for s in etfs}

    for sym in etfs:
        df = bars_m15[sym]
        idx_info = _build_day_bar_index(df)
        tab = daily_tables[sym]
        mins = idx_info["mins"]
        ts = idx_info["ts"]
        c = idx_info["c"]

        for dt, (i0, i1) in idx_info["bounds"].items():
            if i1 - i0 < 20 or dt not in tab.index:
                continue
            r = tab.loc[dt]
            prev_c, atr = r["prev_close"], r["atr14_prev"]
            if pd.isna(prev_c) or pd.isna(atr) or atr <= 0:
                continue
            prev_c, atr = float(prev_c), float(atr)

            # Locate 09:45 bar (closes 10:00), 14:15 bar (closes 14:30), and 14:30 fill bar
            day_m = mins[i0:i1]
            p_0945 = np.where(day_m == 585)[0]
            p_1415 = np.where(day_m == 855)[0]
            p_1430 = np.where(day_m == 870)[0]
            p_1545 = np.where(day_m == 945)[0]
            if len(p_0945) == 0 or len(p_1415) == 0 or len(p_1430) == 0 or len(p_1545) == 0:
                continue
            c_1000 = c[i0 + int(p_0945[0])]
            c_1430 = c[i0 + int(p_1415[0])]
            r1 = c_1000 - prev_c
            r2 = c_1430 - c_1000

            d = 0
            if r1 >= min_r_atr * atr and r2 >= min_r_atr * atr:
                d = 1
            elif r1 <= -min_r_atr * atr and r2 <= -min_r_atr * atr:
                d = -1
            if d == 0:
                continue

            tex = pd.Timestamp(ts[i0 + int(p_1430[0])])
            if tex.tzinfo is None:
                tex = tex.tz_localize("UTC")
            entries[sym].append((tex, d, 0.0, 0.0, sl_atr * atr, 0.0, (abs(r1) + abs(r2)) / atr))

    meta = {"max_hold_days": 1, "intraday_only": True, "max_concurrent": 4, "slot_weight": 0.25}
    return entries, exits, meta


def map_events_to_simulator(
    entries: dict,
    exits: dict,
    sim,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Maps timestamped strategy events onto an AlignedETFSimulator grid (works identically for M15 and M5!).
    Uses exact timestamp match or earliest same-day M5 bar >= t_exec_utc.
    """
    T, K = sim.T, sim.K
    e_sig = np.zeros((T, K), dtype=np.int32)
    x_sig = np.zeros((T, K), dtype=np.int32)
    sl_px = np.zeros((T, K), dtype=np.float64)
    tp_px = np.zeros((T, K), dtype=np.float64)
    sl_dt = np.zeros((T, K), dtype=np.float64)
    tp_dt = np.zeros((T, K), dtype=np.float64)
    p_sc = np.zeros((T, K), dtype=np.float64)

    all_ns = sim.all_t.asi8

    def _find_t(tex_ts: pd.Timestamp, sym_j: int) -> int:
        ts_u = tex_ts.tz_convert("UTC") if tex_ts.tzinfo is not None else tex_ts.tz_localize("UTC")
        idx = sim.ts_to_t.get(ts_u)
        if idx is not None and sim.present[idx, sym_j]:
            return idx
        pos = int(np.searchsorted(all_ns, ts_u.value, side="left"))
        # Compare in NY date to avoid cross-day drift
        ny_d_target = int(ts_u.tz_convert("America/New_York").strftime("%Y%m%d"))
        while pos < T and sim.ny_date_int[pos] == ny_d_target:
            if sim.present[pos, sym_j]:
                return pos
            pos += 1
        return -1

    for sym, ev_list in entries.items():
        j = sim.sym_to_j[sym]
        for tex, d, slp, tpp, sld, tpd, sc in ev_list:
            t = _find_t(tex, j)
            if t >= 0:
                e_sig[t, j] = int(d)
                sl_px[t, j] = float(slp)
                tp_px[t, j] = float(tpp)
                sl_dt[t, j] = float(sld)
                tp_dt[t, j] = float(tpd)
                p_sc[t, j] = float(sc)

    for sym, ex_list in exits.items():
        j = sim.sym_to_j[sym]
        for tex in ex_list:
            t = _find_t(tex, j)
            if t >= 0:
                x_sig[t, j] = 1

    return e_sig, x_sig, sl_px, tp_px, sl_dt, tp_dt, p_sc
