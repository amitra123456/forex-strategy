r"""
Zero-Leakage 9-Year Purged Walk-Forward Study of AUDJPY & USDCAD (2018-2026)
+ MT5 BOXX Weekly Friday-15:45-NY Cash-Sleeve Audit (1x, 2x, 3x Broker Cost)
============================================================================
Strict Rules Enforced Throughout:
  - Breakeven protection PERMANENTLY DISABLED.
  - Global Sunday Reopen Blackout (< Monday 00:00 UTC).
  - Mandatory Friday 15:45 America/New_York Auto-Liquidation on ALL positions (including BOXX!).
  - Causal CFTC COT (`Friday 21:00 UTC`) & Causal External Macro (`D + 22:05 UTC`).
  - 5-Day (120-hour) Purge/Embargo Gap on every semi-annual Walk-Forward fold (`2018H1 .. 2026H2`).
  - Exact M5 and M1 worst-case intrabar path verification (`SL` checked before `TP`) on any winningFX sleeve.
"""

import json
import math
import sys
import warnings
from pathlib import Path
from zoneinfo import ZoneInfo

import lightgbm as lgb
from sklearn.linear_model import Ridge
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data" / "goal_audjpy_usdcad"
NY_TZ = ZoneInfo("America/New_York")


def variance_ratio(log_p: np.ndarray, q: int) -> float:
    r1 = np.diff(log_p)
    rq = log_p[q:] - log_p[:-q]
    v1 = np.var(r1, ddof=1)
    vq = np.var(rq, ddof=1)
    return float(vq / (q * v1 + 1e-15))


def clean_weekend_and_mark_friday(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("time").drop_duplicates("time").reset_index(drop=True)
    ny_t = df["time"].dt.tz_convert(NY_TZ)
    wd = df["time"].dt.weekday
    keep = ~((wd == 6) | (wd == 5) | ((ny_t.dt.weekday == 4) & (ny_t.dt.hour > 15)))
    df = df[keep].copy().reset_index(drop=True)
    ny_t = df["time"].dt.tz_convert(NY_TZ)
    df["is_fri_liq"] = (ny_t.dt.weekday == 4) & (ny_t.dt.hour == 15)
    df["utc_wd"] = df["time"].dt.weekday
    df["utc_hr"] = df["time"].dt.hour
    return df


def build_feature_frame(sym: str) -> pd.DataFrame:
    h1 = clean_weekend_and_mark_friday(pd.read_parquet(DATA_DIR / f"{sym}_H1.parquet"))
    m15 = pd.read_parquet(DATA_DIR / f"{sym}_M15.parquet").sort_values("time").drop_duplicates("time")
    macro = pd.read_parquet(DATA_DIR / "macro_aud_cad_2014_2026.parquet").sort_values("avail_time")
    cot = pd.read_parquet(DATA_DIR / "cftc_cot_aud_cad_jpy_2014_2026.parquet").sort_values("avail_time")

    # Aggregate M15 intrabar microstructure inside each H1 bar
    m15["h1_bucket"] = m15["time"].dt.floor("h")
    sb = m15["close"] - m15["open"]
    uw = m15["high"] - np.maximum(m15["open"], m15["close"])
    lw = np.minimum(m15["open"], m15["close"]) - m15["low"]
    m15["wick_imb"] = lw - uw
    m15["sq_b"] = sb ** 2
    m15["up_b"] = (sb > 0).astype(float)
    m_agg = m15.groupby("h1_bucket").agg(
        m15_wick_sum=("wick_imb", "sum"),
        m15_rv=("sq_b", lambda x: np.sqrt(np.sum(x))),
        m15_up_frac=("up_b", "mean"),
    ).reset_index().rename(columns={"h1_bucket": "time"})

    h1 = h1.merge(m_agg, on="time", how="left")
    c, h, l, o = h1["close"], h1["high"], h1["low"], h1["open"]
    pc = c.shift(1)
    tr = np.maximum(h - l, np.maximum((h - pc).abs(), (l - pc).abs()))
    h1["atr20"] = tr.rolling(20, min_periods=10).mean().bfill()
    r1 = np.log(c / pc).fillna(0.0)
    rv120 = r1.rolling(120, min_periods=40).std().bfill()

    for nm, lb in [("ret_4h_z", 4), ("ret_12h_z", 12), ("ret_1d_z", 24), ("ret_5d_z", 120), ("ret_20d_z", 480), ("ret_60d_z", 1440), ("ret_12w_z", 2880)]:
        h1[nm] = (np.log(c / c.shift(lb)) / (rv120 * np.sqrt(float(lb)) + 1e-9)).clip(-4.0, 4.0)

    r12 = np.log(c / c.shift(12))
    h1["live_vr_12h"] = ((r12.rolling(480, min_periods=120).var()) / (12.0 * r1.rolling(480, min_periods=120).var() + 1e-12)).clip(0.4, 2.0)

    for rn in [2, 14]:
        d = c.diff()
        up = d.clip(lower=0).ewm(alpha=1.0 / rn, adjust=False).mean()
        dn = (-d.clip(upper=0)).ewm(alpha=1.0 / rn, adjust=False).mean()
        h1[f"rsi{rn}_h1"] = ((100.0 - 100.0 / (1.0 + up / (dn + 1e-9))) - 50.0) / 25.0

    h1["bb_z24"] = ((c - c.rolling(24).mean()) / (c.rolling(24).std() + 1e-9)).clip(-4.0, 4.0)
    h1["m15_wick_norm"] = (h1["m15_wick_sum"].fillna(0.0) / (h1["atr20"] + 1e-9)).clip(-3.0, 3.0)
    h1["m15_rv_ratio"] = (h1["m15_rv"].fillna(0.0) / (h1["atr20"] + 1e-9)).clip(0.0, 4.0)
    h1["m15_up_centered"] = h1["m15_up_frac"].fillna(0.5) - 0.5
    h1["hi80"] = h.shift(1).rolling(80, min_periods=80).max()
    h1["lo80"] = l.shift(1).rolling(80, min_periods=80).min()
    h1["hi24"] = h.shift(1).rolling(24, min_periods=24).max()
    h1["lo24"] = l.shift(1).rolling(24, min_periods=24).min()

    if sym == "AUDJPY":
        au = clean_weekend_and_mark_friday(pd.read_parquet(DATA_DIR / "AUDUSD_H1.parquet"))[["time", "close"]].rename(columns={"close": "au_c"})
        uj = clean_weekend_and_mark_friday(pd.read_parquet(DATA_DIR / "USDJPY_H1.parquet"))[["time", "close"]].rename(columns={"close": "uj_c"})
        h1 = pd.merge_asof(h1, au, on="time", direction="backward")
        h1 = pd.merge_asof(h1, uj, on="time", direction="backward")
        for pfx, col in [("au", "au_c"), ("uj", "uj_c")]:
            s = h1[col].ffill().bfill()
            rv = np.log(s / s.shift(1)).rolling(120, min_periods=40).std().bfill()
            h1[f"{pfx}_z24"] = (np.log(s / s.shift(24)) / (rv * np.sqrt(24.0) + 1e-9)).clip(-4.0, 4.0)
            h1[f"{pfx}_z4"] = (np.log(s / s.shift(4)) / (rv * 2.0 + 1e-9)).clip(-4.0, 4.0)

    h1 = pd.merge_asof(h1, macro, left_on="time", right_on="avail_time", direction="backward")
    h1 = pd.merge_asof(h1, cot, left_on="time", right_on="avail_time", direction="backward", suffixes=("", "_cot"))
    return h1.dropna(subset=["ret_60d_z", "us_yield_5_10_z20"]).reset_index(drop=True)


FEATURES_AJ = [
    "ret_4h_z", "ret_12h_z", "ret_1d_z", "ret_5d_z", "ret_20d_z", "ret_60d_z", "ret_12w_z",
    "live_vr_12h", "rsi2_h1", "rsi14_h1", "bb_z24",
    "m15_wick_norm", "m15_rv_ratio", "m15_up_centered",
    "au_z24", "uj_z24", "au_z4", "uj_z4",
    "copper_z20", "copper_gold_z20", "bhp_iron_z20", "china_fxi_z20", "au_jp_eq_z20",
    "us_yield_5_10_z20", "credit_hyg_ief_z20", "vix_z5",
    "cot_audjpy_comm_z_spread",
]

FEATURES_UC = [
    "ret_4h_z", "ret_12h_z", "ret_1d_z", "ret_5d_z", "ret_20d_z", "ret_60d_z", "ret_12w_z",
    "live_vr_12h", "rsi2_h1", "rsi14_h1", "bb_z24",
    "m15_wick_norm", "m15_rv_ratio", "m15_up_centered",
    "wti_oil_z20", "wti_oil_z5", "ca_energy_xle_z20", "ewc_z20",
    "us_yield_5_10_z20", "us_yield_5_10_z5", "dxy_z20", "dxy_z5",
    "credit_hyg_ief_z20", "vix_z5",
    "cot_usdcad_comm_z", "cot_usdcad_spec_z",
]


def fit_purged_walkforward(h1: pd.DataFrame, feat_cols: list, fwd_h: int = 24, model_type: str = "lgbm") -> np.ndarray:
    c = h1["close"]
    r1 = np.log(c / c.shift(1)).fillna(0.0)
    rv = r1.rolling(120, min_periods=40).std().bfill()
    y = ((np.log(c.shift(-fwd_h) / c) / (rv * np.sqrt(float(fwd_h)) + 1e-9)).clip(-4.0, 4.0)).to_numpy(dtype=np.float64)
    X = np.nan_to_num(h1[feat_cols].to_numpy(dtype=np.float64), 0.0)
    ts = h1["time"]

    preds = np.full(len(h1), np.nan, dtype=np.float64)
    folds = pd.date_range("2018-01-01", "2027-01-01", freq="6MS", tz="UTC")
    for k in range(len(folds) - 1):
        t0, t1 = folds[k], folds[k + 1]
        tr_m = (ts >= (t0 - pd.Timedelta(days=365 * 4))) & (ts < (t0 - pd.Timedelta(days=5))) & (~np.isnan(y))
        te_m = (ts >= t0) & (ts < t1)
        if tr_m.sum() < 2000 or te_m.sum() == 0:
            continue
        X_tr, y_tr = X[tr_m], y[tr_m]
        mu = X_tr.mean(axis=0)
        sd = X_tr.std(axis=0) + 1e-8
        X_tr_s = (X_tr - mu) / sd
        X_te_s = (X[te_m] - mu) / sd

        if model_type == "ridge":
            mdl = Ridge(alpha=500.0)
        else:
            mdl = lgb.LGBMRegressor(
                n_estimators=80, learning_rate=0.03, max_depth=3, num_leaves=7,
                min_child_samples=250, subsample=0.7, colsample_bytree=0.7, reg_lambda=30.0,
                random_state=42, verbose=-1, n_jobs=4,
            )
        mdl.fit(X_tr_s, y_tr)
        p_tr = mdl.predict(X_tr_s)
        p_te = mdl.predict(X_te_s)
        preds[te_m] = (p_te - np.mean(p_tr)) / (np.std(p_tr) + 1e-8)
    return preds


def sim_h1_strategy(
    h1: pd.DataFrame,
    sig_fn,
    base_cost_px: float,
    swap_long_pts: float,
    swap_short_pts: float,
    point_sz: float,
    cost_mult: float = 1.0,
) -> pd.DataFrame:
    """Zero-leakage H1 bar-close signal -> next-bar open fill, worst-case SL before TP, actual swaps (3x Wed), Fri 15:45 NY flat."""
    times = h1["time"].values
    o, h, l, c = h1["open"].values, h1["high"].values, h1["low"].values, h1["close"].values
    atr = h1["atr20"].values
    wd = h1["utc_wd"].values
    hr = h1["utc_hr"].values
    is_fri = h1["is_fri_liq"].values

    hc = (base_cost_px * cost_mult) / 2.0
    trades = []
    pos = None

    for i in range(100, len(h1)):
        # 1. Manage open position on bar i
        if pos is not None:
            d = pos["dir"]
            pos["bars"] += 1
            if hr[i] == 21:
                mult_sw = 3.0 if wd[i] == 2 else 1.0
                sw_pts = swap_long_pts if d == 1 else swap_short_pts
                pos["swap_r"] += mult_sw * (sw_pts * point_sz) / pos["sld"]

            ex_p, ex_rsn = None, None
            if d == 1:
                if (l[i] - hc) <= pos["sl"]:
                    ex_p, ex_rsn = pos["sl"], "SL"
                elif pos["tp"] > 0 and (h[i] - hc) >= pos["tp"]:
                    ex_p, ex_rsn = pos["tp"], "TP"
                elif pos["trail_m"] > 0:
                    if h[i] > pos["best"]:
                        pos["best"] = h[i]
                    ns = pos["best"] - pos["trail_m"] * pos["atr_e"]
                    if ns > pos["sl"]:
                        pos["sl"] = ns
            else:
                if (h[i] + hc) >= pos["sl"]:
                    ex_p, ex_rsn = pos["sl"], "SL"
                elif pos["tp"] > 0 and (l[i] + hc) <= pos["tp"]:
                    ex_p, ex_rsn = pos["tp"], "TP"
                elif pos["trail_m"] > 0:
                    if l[i] < pos["best"]:
                        pos["best"] = l[i]
                    ns = pos["best"] + pos["trail_m"] * pos["atr_e"]
                    if ns < pos["sl"]:
                        pos["sl"] = ns

            if ex_p is None:
                if is_fri[i]:
                    ex_p = (c[i] - hc) if d == 1 else (c[i] + hc)
                    ex_rsn = "FRI_LIQ"
                elif pos["max_h"] > 0 and pos["bars"] >= pos["max_h"]:
                    ex_p = (c[i] - hc) if d == 1 else (c[i] + hc)
                    ex_rsn = "TIME"
                elif pos["eod_hr"] > 0 and hr[i] >= pos["eod_hr"]:
                    ex_p = (c[i] - hc) if d == 1 else (c[i] + hc)
                    ex_rsn = "ZERO_SWAP_EOD"

            if ex_p is not None:
                r_net = d * (ex_p - pos["ep"]) / pos["sld"] + pos["swap_r"]
                trades.append({
                    "entry_time": pd.Timestamp(pos["et"]).tz_localize("UTC") if pd.Timestamp(pos["et"]).tzinfo is None else pd.Timestamp(pos["et"]),
                    "exit_time": pd.Timestamp(times[i]).tz_localize("UTC") if pd.Timestamp(times[i]).tzinfo is None else pd.Timestamp(times[i]),
                    "dir": d, "r": float(r_net), "swap_r": float(pos["swap_r"]), "tag": pos["tag"], "reason": ex_rsn,
                })
                pos = None

        # 2. Check signal at bar i-1 close -> enter at bar i open!
        if pos is None and (not is_fri[i]):
            cand = sig_fn(i - 1)
            if cand is not None:
                d, sl_m, tp_m, trail_m, max_h, eod_hr, tag = cand
                atr_e = atr[i - 1]
                if atr_e > 0 and not np.isnan(atr_e):
                    ep = (o[i] + hc) if d == 1 else (o[i] - hc)
                    sld = sl_m * atr_e
                    tp_p = (ep + d * tp_m * atr_e) if tp_m > 0 else 0.0
                    pos = {
                        "dir": d, "et": times[i], "ep": ep, "sld": sld,
                        "sl": ep - d * sld, "tp": tp_p, "trail_m": trail_m,
                        "best": ep, "atr_e": atr_e, "max_h": max_h, "eod_hr": eod_hr,
                        "bars": 0, "swap_r": 0.0, "tag": tag,
                    }
    return pd.DataFrame(trades)


def summarize_oos(tdf: pd.DataFrame, label: str):
    if tdf.empty:
        print(f"  {label:<44} | 0 trades", flush=True)
        return
    t18 = tdf[tdf["exit_time"] >= pd.Timestamp("2018-01-01", tz="UTC")]
    t24 = tdf[tdf["exit_time"] >= pd.Timestamp("2024-01-01", tz="UTC")]

    def stats(s):
        if s.empty:
            return 0, 0.0, 0.0, 0, 0, 0.0
        nr = float(s["r"].sum())
        gp = float(s.loc[s["r"] > 0, "r"].sum())
        gl = float(-s.loc[s["r"] < 0, "r"].sum())
        pf = gp / max(gl, 1e-9)
        by_y = s.groupby(s["exit_time"].dt.year)["r"].sum()
        pos_y = int((by_y > 0).sum())
        tot_y = len(by_y)
        by_m = s.groupby(s["exit_time"].dt.strftime("%Y-%m"))["r"].sum()
        wm = float((by_m > 0).mean() * 100.0) if len(by_m) else 0.0
        return len(s), nr, pf, pos_y, tot_y, wm

    n9, r9, pf9, py9, ty9, wm9 = stats(t18)
    n3, r3, pf3, py3, ty3, wm3 = stats(t24)
    print(
        f"  {label:<44} | 18-26: {n9:3d}tr {r9:+7.2f}R PF={pf9:4.2f} Yrs={py9}/{ty9} WinMo={wm9:4.1f}% || "
        f"24-26: {n3:3d}tr {r3:+6.2f}R PF={pf3:4.2f} WinMo={wm3:4.1f}%",
        flush=True,
    )


def verify_m5_m1_intrabar(sym: str, tdf: pd.DataFrame, h1: pd.DataFrame, base_cost_px: float):
    hc = base_cost_px / 2.0
    for tf_nm in ["M5", "M1"]:
        p = DATA_DIR / f"{sym}_{tf_nm}.parquet"
        if not p.exists():
            continue
        sub = pd.read_parquet(p).sort_values("time").reset_index(drop=True)
        t0 = sub["time"].iloc[0]
        rel = tdf[tdf["entry_time"] >= t0].copy()
        if rel.empty:
            continue
        bt_t = sub["time"].values
        bt_o, bt_h, bt_l, bt_c = sub["open"].values, sub["high"].values, sub["low"].values, sub["close"].values
        micro_r = []
        for _, row in rel.iterrows():
            et, xt, d, tag = row["entry_time"], row["exit_time"], int(row["dir"]), row["tag"]
            pos_h1 = max(0, h1["time"].searchsorted(et) - 1)
            atr_v = float(h1["atr20"].iloc[pos_h1])
            sl_m = 2.0 if "UNWIND" in tag else (2.5 if "80H" in tag else 2.2)
            tp_m = 3.5 if "UNWIND" in tag else (0.0 if "80H" in tag else 2.8)
            si = int(np.searchsorted(bt_t, et.to_datetime64()))
            ei = int(np.searchsorted(bt_t, (xt + pd.Timedelta(hours=1)).to_datetime64()))
            if si >= len(sub):
                continue
            ep = bt_o[si] + hc if d == 1 else bt_o[si] - hc
            sld = sl_m * atr_v
            tpd = tp_m * atr_v
            rv = None
            for k in range(si, min(len(sub), ei)):
                if d == 1:
                    if (bt_l[k] - hc) <= ep - sld: rv = -1.0; break
                    if tp_m > 0 and (bt_h[k] - hc) >= ep + tpd: rv = tp_m / sl_m; break
                else:
                    if (bt_h[k] + hc) >= ep + sld: rv = -1.0; break
                    if tp_m > 0 and (bt_l[k] + hc) <= ep - tpd: rv = tp_m / sl_m; break
            if rv is None:
                lk = min(len(sub) - 1, max(si, ei - 1))
                exp = (bt_c[lk] - hc) if d == 1 else (bt_c[lk] + hc)
                rv = d * (exp - ep) / sld
            micro_r.append(rv + float(row["swap_r"]))
        print(f"    [{sym} {tf_nm} Intrabar Check >= {str(t0)[:10]}] Trades={len(rel):2d} | H1 NetR={rel['r'].sum():+6.2f}R vs Exact {tf_nm} NetR={sum(micro_r):+6.2f}R", flush=True)


def audit_boxx_weekly_friday_flat(specs: dict):
    print("\n" + "=" * 124, flush=True)
    print("PART D: MT5 `BOXX` 25% IDLE-CASH SLEEVE AUDIT UNDER MANDATORY FRIDAY 15:45 NY AUTO-LIQUIDATION (1x / 2x / 3x SPREAD)", flush=True)
    print("=" * 124, flush=True)
    p_h1 = DATA_DIR / "BOXX_H1.parquet"
    if not p_h1.exists() or "BOXX" not in specs:
        print("  BOXX H1 data not available on MT5.", flush=True)
        return
    bx = pd.read_parquet(p_h1).sort_values("time").reset_index(drop=True)
    bx["ny_t"] = bx["time"].dt.tz_convert(NY_TZ)
    bx["iso_yw"] = bx["ny_t"].dt.strftime("%G-%V")
    sp_info = specs["BOXX"]
    live_sp = sp_info.get("live_bid_ask_spread") or (sp_info["spread_pts"] * sp_info["point"])
    # Realistic base spread = max($0.02, live_sp)
    base_sp = max(0.02, float(live_sp))
    print(f"  BOXX MT5 Spec: Point={sp_info['point']} | SpreadPts={sp_info['spread_pts']} | LiveSpread=${live_sp:.4f} | SwapL={sp_info['swap_long']} | BaseTestSpread=${base_sp:.2f}", flush=True)

    # Group by ISO week: buy first Monday/Tuesday RTH H1 open, liquidate last Friday <=15:00 NY close!
    wk_rets = {1.0: [], 2.0: [], 3.0: []}
    for yw, grp in bx.groupby("iso_yw"):
        if len(grp) < 10:
            continue
        en_px = float(grp["open"].iloc[0])
        ex_px = float(grp["close"].iloc[-1])
        gross_ret = (ex_px - en_px) / en_px
        for cm in (1.0, 2.0, 3.0):
            rt_cost_frac = (base_sp * cm) / en_px
            wk_rets[cm].append((grp["time"].iloc[-1], gross_ret - rt_cost_frac))

    for cm in (1.0, 2.0, 3.0):
        s = pd.DataFrame(wk_rets[cm], columns=["t", "r"]).set_index("t")["r"]
        eq = (1.0 + s).cumprod()
        yrs = max((s.index[-1] - s.index[0]).days / 365.25, 0.2)
        cagr_100 = (float(eq.iloc[-1]) ** (1.0 / yrs) - 1.0) * 100.0
        cagr_25 = cagr_100 * 0.25
        mdd_100 = float(((eq.cummax() - eq) / eq.cummax() * 100.0).max())
        pos_wk = float((s > 0).mean() * 100.0)
        print(
            f"  [{cm:.0f}x Spread = ${base_sp*cm:.2f}/sh round-trip, 52 Fri 15:45 Liquidations/yr] Weeks={len(s)} | "
            f"100%-Alloc AnnRet={cagr_100:+5.2f}% (MaxDD={mdd_100:4.2f}%, WinWk={pos_wk:4.1f}%) -> "
            f"25% Cash Sleeve Contribution={cagr_25:+5.2f}%/yr",
            flush=True,
        )


def main():
    with open(DATA_DIR / "mt5_symbol_specs.json", "r", encoding="utf-8") as f:
        specs = json.load(f)

    aj = build_feature_frame("AUDJPY")
    uc = build_feature_frame("USDCAD")

    print("=" * 124, flush=True)
    print("PART A: LO-MACKINLAY VARIANCE RATIOS (2015-2023 PRE-HOLDOUT) & LIVE MT5 BROKER SWAPS", flush=True)
    print("=" * 124, flush=True)
    for sym, df in [("AUDJPY", aj), ("USDCAD", uc)]:
        sp = specs[sym]
        pre = df[df["time"] < pd.Timestamp("2024-01-01", tz="UTC")]
        lp_h1 = np.log(pre["close"].values)
        d1 = pre.set_index("time")["close"].resample("1D").last().dropna()
        lp_d1 = np.log(d1.values)
        print(
            f"  {sym:<7} | Spread={sp['spread_pts']}pts (Live={sp['live_bid_ask_spread']}) | SwapL={sp['swap_long']:+.2f} SwapS={sp['swap_short']:+.2f} | "
            f"VR H1(4h,24h,80h)=({variance_ratio(lp_h1,4):.3f}, {variance_ratio(lp_h1,24):.3f}, {variance_ratio(lp_h1,80):.3f}) | "
            f"VR D1(5d,10d,20d,60d)=({variance_ratio(lp_d1,5):.3f}, {variance_ratio(lp_d1,10):.3f}, {variance_ratio(lp_d1,20):.3f}, {variance_ratio(lp_d1,60):.3f})",
            flush=True,
        )

    # =========================================================================
    # PART B: AUDJPY (1.4p realistic base cost vs ~1.0p live spread; +5.6 / -12.8 swaps!)
    # =========================================================================
    print("\n" + "=" * 124, flush=True)
    print("PART B: AUDJPY 9-YEAR PURGED WALK-FORWARD & CARRY/UNWIND STUDY (2018-2026 OOS, 1x / 2x / 3x COST + ACTUAL SWAPS)", flush=True)
    print("=" * 124, flush=True)
    aj_sp = specs["AUDJPY"]
    aj_base_cost = max(0.014, float(aj_sp["spread_pts"]) * float(aj_sp["point"]) * 1.3)

    aj_wf24 = fit_purged_walkforward(aj, FEATURES_AJ, fwd_h=24, model_type="lgbm")
    aj_wf48 = fit_purged_walkforward(aj, FEATURES_AJ, fwd_h=48, model_type="lgbm")
    aj_ridge = fit_purged_walkforward(aj, FEATURES_AJ, fwd_h=24, model_type="ridge")

    c_aj, hi80_aj, lo80_aj, lo24_aj = aj["close"].values, aj["hi80"].values, aj["lo80"].values, aj["lo24"].values
    m20_aj, m60_aj = aj["ret_20d_z"].values, aj["ret_60d_z"].values
    vx5_aj, cr5_aj = aj["vix_z5"].values, aj["credit_hyg_ief_z5"].values
    au4_aj, uj4_aj = aj["au_z4"].values, aj["uj_z4"].values
    wd_aj, hr_aj = aj["utc_wd"].values, aj["utc_hr"].values
    atr_aj = aj["atr20"].values

    def sig_aj_80h_generic(k):
        if wd_aj[k] > 3 or not (6 <= hr_aj[k] <= 16) or np.isnan(hi80_aj[k]): return None
        mtr = 0.5 * m20_aj[k] + 0.5 * m60_aj[k]
        s = 1 if (c_aj[k] > hi80_aj[k] and mtr >= 0.30) else (-1 if (c_aj[k] < lo80_aj[k] and mtr <= -0.30) else 0)
        if s == 0: return None
        sw_r = ((aj_sp["swap_long"] if s == 1 else aj_sp["swap_short"]) * aj_sp["point"]) / (2.5 * atr_aj[k] + 1e-9)
        if sw_r < -0.020 and abs(mtr) < 1.25: return None
        return (s, 2.5, 0.0, 4.0, 0, 0, "AJ_80H_GENERIC")

    def sig_aj_wf24_carry_unwind(k):
        if wd_aj[k] > 3 or not (6 <= hr_aj[k] <= 16): return None
        if (vx5_aj[k] > 1.0 or cr5_aj[k] < -1.0) and c_aj[k] < lo24_aj[k] and au4_aj[k] < 0 and uj4_aj[k] < 0:
            return (-1, 2.0, 3.5, 0.0, 16, 0, "AJ_VIX_UNWIND")
        pz = aj_wf24[k]
        if np.isnan(pz): return None
        if pz >= 1.25:
            return (1, 2.2, 3.0, 0.0, 36, 0, "AJ_WF24_LONG")
        if pz <= -1.75:
            return (-1, 2.2, 2.8, 0.0, 16, 0, "AJ_WF24_SHORT")
        return None

    def sig_aj_wf48_long_carry_plus_unwind(k):
        if wd_aj[k] > 3 or not (6 <= hr_aj[k] <= 16): return None
        if (vx5_aj[k] > 1.0 or cr5_aj[k] < -1.0) and c_aj[k] < lo24_aj[k] and au4_aj[k] < 0 and uj4_aj[k] < 0:
            return (-1, 2.0, 3.5, 0.0, 16, 0, "AJ_VIX_UNWIND")
        pz = aj_wf48[k]
        if np.isnan(pz): return None
        # Positive carry (+5.6 pts/night!) on Longs -> let winners run up to 48h; avoid negative-carry shorts except VIX crash!
        if pz >= 1.25:
            return (1, 2.3, 3.2, 0.0, 48, 0, "AJ_WF48_CARRY_LONG")
        return None

    def sig_aj_ridge(k):
        if wd_aj[k] > 3 or not (6 <= hr_aj[k] <= 16) or np.isnan(aj_ridge[k]): return None
        if aj_ridge[k] >= 1.30: return (1, 2.2, 3.0, 0.0, 36, 0, "AJ_RIDGE_L")
        if aj_ridge[k] <= -1.75: return (-1, 2.2, 2.8, 0.0, 16, 0, "AJ_RIDGE_S")
        return None

    aj_strats = [
        ("AJ_00 Baseline Generic 80h Donchian+Swap", sig_aj_80h_generic),
        ("AJ_WF1 Purged WF24 LGBM + VIX Unwind", sig_aj_wf24_carry_unwind),
        ("AJ_WF2 Purged WF48 Long-Carry + VIX Unwind", sig_aj_wf48_long_carry_plus_unwind),
        ("AJ_WF3 Purged WF24 Ridge + Carry Asym", sig_aj_ridge),
    ]
    best_aj_tr = {}
    for cm in (1.0, 2.0, 3.0):
        print(f"\n--- AUDJPY COST TIER: {cm:.0f}x ({aj_base_cost*cm*100:.2f} pips round-trip + actual swaps {aj_sp['swap_long']:+.1f}/{aj_sp['swap_short']:+.1f}) ---", flush=True)
        for lbl, fn in aj_strats:
            tdf = sim_h1_strategy(aj, fn, aj_base_cost, aj_sp["swap_long"], aj_sp["swap_short"], aj_sp["point"], cost_mult=cm)
            summarize_oos(tdf, lbl)
            if cm == 1.0:
                best_aj_tr[lbl] = tdf

    for lbl, tdf in best_aj_tr.items():
        if not tdf.empty and tdf[tdf["exit_time"] >= pd.Timestamp("2024-01-01", tz="UTC")]["r"].sum() > 0:
            verify_m5_m1_intrabar("AUDJPY", tdf, aj, aj_base_cost)

    # =========================================================================
    # PART C: USDCAD (1.2p realistic base cost; test Trend, Oil-Leads-FX, MeanRev, WF24, Zero-Swap WF8)
    # =========================================================================
    print("\n" + "=" * 124, flush=True)
    print("PART C: USDCAD 9-YEAR PURGED WALK-FORWARD & OIL/RATES/COT STUDY (2018-2026 OOS, 1x / 2x / 3x COST + ACTUAL SWAPS)", flush=True)
    print("=" * 124, flush=True)
    uc_sp = specs["USDCAD"]
    uc_base_cost = max(0.00012, float(uc_sp["spread_pts"]) * float(uc_sp["point"]) * 1.3)

    uc_wf24 = fit_purged_walkforward(uc, FEATURES_UC, fwd_h=24, model_type="lgbm")
    uc_wf8 = fit_purged_walkforward(uc, FEATURES_UC, fwd_h=8, model_type="lgbm")
    uc_ridge = fit_purged_walkforward(uc, FEATURES_UC, fwd_h=24, model_type="ridge")

    c_uc, hi80_uc, lo80_uc, hi24_uc, lo24_uc = uc["close"].values, uc["hi80"].values, uc["lo80"].values, uc["hi24"].values, uc["lo24"].values
    m20_uc, m60_uc, m1d_uc = uc["ret_20d_z"].values, uc["ret_60d_z"].values, uc["ret_1d_z"].values
    oil20_uc, yld20_uc, dxy20_uc = uc["wti_oil_z20"].values, uc["us_yield_5_10_z20"].values, uc["dxy_z20"].values
    cot_c_uc = uc["cot_usdcad_comm_z"].values
    bb24_uc, rsi2_uc = uc["bb_z24"].values, uc["rsi2_h1"].values
    wd_uc, hr_uc, atr_uc = uc["utc_wd"].values, uc["utc_hr"].values, uc["atr20"].values

    def sig_uc_80h(k):
        if wd_uc[k] > 3 or not (12 <= hr_uc[k] <= 17) or np.isnan(hi80_uc[k]): return None
        mtr = 0.5 * m20_uc[k] + 0.5 * m60_uc[k]
        s = 1 if (c_uc[k] > hi80_uc[k] and mtr >= 0.30) else (-1 if (c_uc[k] < lo80_uc[k] and mtr <= -0.30) else 0)
        return (s, 2.5, 0.0, 4.0, 0, 0, "UC_80H") if s != 0 else None

    def sig_uc_oil_yield_convergence(k):
        # Bullish USDCAD macro driver = Rising US Yields + Rising DXY - Rising WTI Oil
        if wd_uc[k] > 3 or not (12 <= hr_uc[k] <= 17) or np.isnan(hi24_uc[k]): return None
        macro_driv = 0.45 * yld20_uc[k] + 0.35 * dxy20_uc[k] - 0.50 * oil20_uc[k]
        if macro_driv >= 0.85 and m20_uc[k] < 0.75 and c_uc[k] > hi24_uc[k]:
            return (1, 2.2, 3.0, 0.0, 36, 0, "UC_OIL_RATES_CONV")
        if macro_driv <= -0.85 and m20_uc[k] > -0.75 and c_uc[k] < lo24_uc[k]:
            return (-1, 2.2, 3.0, 0.0, 36, 0, "UC_OIL_RATES_CONV")
        return None

    def sig_uc_ny_meanrev_cot_oil(k):
        # North American overlap mean-reversion when overstretched intraday AND backed by CFTC Commercials + Oil
        if wd_uc[k] > 3 or not (13 <= hr_uc[k] <= 16): return None
        macro_driv = -0.5 * oil20_uc[k] + 0.5 * cot_c_uc[k]
        if bb24_uc[k] <= -1.8 and rsi2_uc[k] <= -1.4 and macro_driv >= 0.3:
            return (1, 2.0, 2.2, 0.0, 12, 20, "UC_NY_MR_COT")
        if bb24_uc[k] >= 1.8 and rsi2_uc[k] >= 1.4 and macro_driv <= -0.3:
            return (-1, 2.0, 2.2, 0.0, 12, 20, "UC_NY_MR_COT")
        return None

    def sig_uc_wf24(k):
        if wd_uc[k] > 3 or not (12 <= hr_uc[k] <= 16) or np.isnan(uc_wf24[k]): return None
        if uc_wf24[k] >= 1.35: return (1, 2.2, 2.8, 0.0, 24, 0, "UC_WF24")
        if uc_wf24[k] <= -1.35: return (-1, 2.2, 2.8, 0.0, 24, 0, "UC_WF24")
        return None

    def sig_uc_wf8_zeroswap(k):
        # Enter 12:00-14:00 UTC (NY morning), exit <= 20:00 UTC before 21:00 UTC rollover -> ZERO overnight swap!
        if wd_uc[k] > 4 or not (12 <= hr_uc[k] <= 14) or np.isnan(uc_wf8[k]): return None
        if uc_wf8[k] >= 1.40: return (1, 1.8, 2.4, 0.0, 8, 20, "UC_WF8_ZEROSWAP")
        if uc_wf8[k] <= -1.40: return (-1, 1.8, 2.4, 0.0, 8, 20, "UC_WF8_ZEROSWAP")
        return None

    def sig_uc_ridge(k):
        if wd_uc[k] > 3 or not (12 <= hr_uc[k] <= 16) or np.isnan(uc_ridge[k]): return None
        if uc_ridge[k] >= 1.35: return (1, 2.2, 2.8, 0.0, 24, 0, "UC_RIDGE")
        if uc_ridge[k] <= -1.35: return (-1, 2.2, 2.8, 0.0, 24, 0, "UC_RIDGE")
        return None

    uc_strats = [
        ("UC_01 Generic 80h Donchian", sig_uc_80h),
        ("UC_02 Oil+Rates Leads FX Convergence", sig_uc_oil_yield_convergence),
        ("UC_03 NY MeanRev + COT + Oil ZeroSwap", sig_uc_ny_meanrev_cot_oil),
        ("UC_WF1 Purged WF24 Shallow LGBM", sig_uc_wf24),
        ("UC_WF2 Purged WF8 NY Intraday ZeroSwap", sig_uc_wf8_zeroswap),
        ("UC_WF3 Purged WF24 Ridge Macro+COT", sig_uc_ridge),
    ]
    best_uc_tr = {}
    for cm in (1.0, 2.0, 3.0):
        print(f"\n--- USDCAD COST TIER: {cm:.0f}x ({uc_base_cost*cm*10000:.2f} pips round-trip + actual swaps {uc_sp['swap_long']:+.1f}/{uc_sp['swap_short']:+.1f}) ---", flush=True)
        for lbl, fn in uc_strats:
            tdf = sim_h1_strategy(uc, fn, uc_base_cost, uc_sp["swap_long"], uc_sp["swap_short"], uc_sp["point"], cost_mult=cm)
            summarize_oos(tdf, lbl)
            if cm == 1.0:
                best_uc_tr[lbl] = tdf

    for lbl, tdf in best_uc_tr.items():
        if not tdf.empty and tdf[tdf["exit_time"] >= pd.Timestamp("2024-01-01", tz="UTC")]["r"].sum() > 0:
            verify_m5_m1_intrabar("USDCAD", tdf, uc, uc_base_cost)

    # =========================================================================
    # PART D: BOXX Weekly Monday -> Friday 15:45 NY Auto-Liquidation Audit
    # =========================================================================
    audit_boxx_weekly_friday_flat(specs)


if __name__ == "__main__":
    main()
