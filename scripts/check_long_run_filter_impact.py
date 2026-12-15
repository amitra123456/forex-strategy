r"""
1. Checks Asymmetric Swing Priority (EEI swing closes stale M1_M3 scalp, M1_M3/SM1 cannot fight open EEI)
   on this week's 38 live trades.
2. Evaluates long-run trade-count and P/L effect (on 2024-2026 M15 data with 1x realistic spread and bar-open fills,
   using strictly pre-2024 trained models so zero training-window leakage) of:
   - Baseline M1+M3
   - Engineering Fixes Only (+ 21-23 UTC rollover deadzone)
   - Everything Except Filter A (+ H1 EMA200 / 20d Trend Filter B + 35m Post-Loss Cooldown Filter C, keeping 24h sessions)
"""

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import lightgbm as lgb

from scripts.simulate_combined_fixes_impact import load_week_trades_and_m1


def check_asymmetric_eei_week():
    tdf, m1_map = load_week_trades_and_m1()
    active, closed = [], []
    for _, tr in tdf.iterrows():
        t_now = tr["in_utc"]
        sym = tr["sym"]
        hr = t_now.hour
        still = []
        for a in active:
            if a["out_utc"] <= t_now:
                closed.append(a)
            else:
                still.append(a)
        active = still

        # Fix 2: 21-23 UTC rollover deadzone
        if hr in (21, 22, 23):
            continue
        # Fix 4b: USDCAD NY session [12, 17) UTC
        if sym == "USDCAD" and tr["magic"] == 777601 and not (12 <= hr < 17):
            continue

        same_sym = [a for a in active if a["sym"] == sym]
        same_dir = [a for a in same_sym if a["sgn"] == tr["sgn"]]
        opp_dir = [a for a in same_sym if a["sgn"] != tr["sgn"]]

        # Fix 1: No duplicate same-dir stacking
        if len(same_dir) > 0:
            continue

        is_eei = str(tr["magic"]).endswith("85")
        if len(opp_dir) > 0:
            if is_eei and all(not str(a["magic"]).endswith("85") for a in opp_dir):
                # EEI expansion swing closes stale M15 scalp at market and reverses
                m1 = m1_map[sym]
                pip_mult = 1.0 if "XAU" in sym else (100.0 if "JPY" in sym else 10000.0)
                b_now = m1[m1["time_utc"] <= t_now]
                px_now = float(b_now.iloc[-1]["close"]) if len(b_now) > 0 else tr["ep"]
                new_act = []
                for a in active:
                    if a["sym"] == sym and a["sgn"] != tr["sgn"]:
                        half_sp = (0.4 if sym == "EURUSD" else 0.5) / pip_mult
                        ex_p = (px_now - half_sp) if a["sgn"] == 1 else (px_now + half_sp)
                        p_new = a["sgn"] * (ex_p - a["ep"]) * pip_mult
                        ac = a.copy()
                        ac["out_utc"] = t_now
                        ac["pips"] = p_new
                        ac["net_usd"] = p_new * a["usd_per_pip"]
                        closed.append(ac)
                    else:
                        new_act.append(a)
                active = new_act
            else:
                # Lower-timeframe M1_M3/SM1 cannot open against an active position
                continue

        rec = tr.to_dict()
        rec["out_utc"] = tr["out_240m"]
        rec["pips"] = tr["pips_240m"]
        rec["net_usd"] = tr["pnl_240m"]
        active.append(rec)

    closed.extend(active)
    cdf = pd.DataFrame(closed).sort_values("out_utc")
    w = int((cdf["net_usd"] > 0).sum())
    gp = cdf[cdf["net_usd"] > 0]["net_usd"].sum()
    gl = abs(cdf[cdf["net_usd"] <= 0]["net_usd"].sum())
    cum = cdf["net_usd"].cumsum()
    mdd = (cum.cummax() - cum).max()
    print(
        f"3c. All 4 Bug Fixes (Asymmetric EEI>M1_M3 Priority) | TR={len(cdf)} | W/L={w}/{len(cdf)-w} | "
        f"WR={w/len(cdf)*100:.1f}% | PF={gp/gl:.2f} | Pips={cdf['pips'].sum():+.1f} | Net=${cdf['net_usd'].sum():+,.2f} | MaxDD=${mdd:,.2f}"
    )


def check_multiyear_purged_oos():
    """
    Tests 3 representative pairs (USDJPY, EURUSD, XAUUSD) over 2024-2026 (33 months untouched OOS,
    with M1 LightGBM trained strictly < 2024-01-01, bar-open fills, and 1x realistic spread) to quantify
    the LONG-RUN trade-count reduction and profitability effect of:
      (A) Unfiltered M1 baseline (no Filter A)
      (B) + Rollover Deadzone (21-23 UTC) only
      (C) + Rollover Deadzone + Filter B (H1 EMA200 + 20d Trend) + Filter C (35m Post-Loss Cooldown) [Everything except Filter A]
    """
    from models.train_pair_ecosystem import build_primary_features, compute_sample_weights

    pairs = [
        ("USDJPY", "data/processed/usdjpy_12y_mtf_features.parquet", 100.0,   1.0, 0.54, 0.46, 1.6, 1.92),
        ("EURUSD", "data/processed/eurusd_12y_mtf_features.parquet", 10000.0, 0.8, 0.56, 0.44, 1.2, 1.50),
        ("XAUUSD", "data/processed/xauusd_mtf_features_12y.parquet", 1.0,     0.45,0.56, 0.44, 1.5, 2.40),
    ]

    agg = {k: {"tr": 0, "net_r": 0.0, "wins": 0} for k in ("BASE", "ROLLOVER_ONLY", "ALL_EXCEPT_FILTER_A")}

    print("\n=== MULTI-YEAR PURGED OOS CHECK (2024-2026, 33 Months, Pre-2024 Trained M1, 1x Cost, Bar-Open Fills) ===")
    for sym, pq_rel, pip_m, sp_cost, l_thr, s_thr, sl_m, tp_m in pairs:
        df = pd.read_parquet(ROOT / pq_rel)
        df["time"] = pd.to_datetime(df["time"], utc=True)
        df = df.sort_values("time").reset_index(drop=True)
        feat, cols = build_primary_features(df, sym)

        cut = int(np.where(df["time"] < pd.Timestamp("2024-01-01", tz="UTC"))[0][-1]) - 24
        c_all = df["close"].values
        y = np.zeros(len(c_all), dtype=np.int32)
        y[:-8] = (c_all[8:] > c_all[:-8]).astype(np.int32)
        w = compute_sample_weights(df["time"].iloc[:cut], 180.0)

        clf = lgb.LGBMClassifier(
            n_estimators=180, max_depth=4, num_leaves=15, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.8, min_child_samples=80, reg_lambda=2.5, random_state=42, n_jobs=-1, verbose=-1
        )
        clf.fit(feat.iloc[300:cut][cols], y[300:cut], sample_weight=w[300:])

        # Precompute H1 EMA200 & 20d return causally on full df
        df["ret_20d"] = np.log(df["close"] / df["close"].shift(96 * 20))
        h1_e200 = df["h1_ema200"].values if "h1_ema200" in df.columns else pd.Series(c_all).ewm(span=800, adjust=False).mean().values

        oos_mask = (df["time"] >= pd.Timestamp("2024-01-01", tz="UTC")).values
        probs = clf.predict_proba(feat.loc[oos_mask, cols])[:, 1]
        sub = df.loc[oos_mask].reset_index(drop=True)
        h1_e200_oos = h1_e200[oos_mask]

        times = sub["time"].values
        opens = sub["open"].values
        highs = sub["high"].values
        lows = sub["low"].values
        closes = sub["close"].values
        atrs = sub["atr_15"].values
        r20s = sub["ret_20d"].values
        hrs = sub["time"].dt.hour.values
        wds = sub["time"].dt.weekday.values
        half_c = (sp_cost / pip_m) / 2.0

        for mode_k in ("BASE", "ROLLOVER_ONLY", "ALL_EXCEPT_FILTER_A"):
            in_pos = False
            p_dir, p_ep, p_sl, p_tp, p_sld, p_idx = 0, 0.0, 0.0, 0.0, 0.0, 0
            last_loss_ts = None
            rs = []

            for i in range(1, len(sub)):
                ts = pd.Timestamp(times[i])
                if in_pos:
                    bh = i - p_idx
                    is_fri = (wds[i] == 4 and hrs[i] >= 20)
                    ex_p = None
                    if p_dir == 1:
                        if (lows[i] - half_c) <= p_sl:
                            ex_p = p_sl
                        elif (highs[i] - half_c) >= p_tp:
                            ex_p = p_tp
                    else:
                        if (highs[i] + half_c) >= p_sl:
                            ex_p = p_sl
                        elif (lows[i] + half_c) <= p_tp:
                            ex_p = p_tp
                    if ex_p is None and (is_fri or bh >= 16):
                        ex_p = (closes[i] - half_c) if p_dir == 1 else (closes[i] + half_c)
                    if ex_p is not None:
                        r_val = p_dir * (ex_p - p_ep) / p_sld
                        rs.append(r_val)
                        if r_val <= 0:
                            last_loss_ts = ts
                        in_pos = False

                if not in_pos:
                    if wds[i] >= 5 or (wds[i] == 4 and hrs[i] >= 20):
                        continue
                    if mode_k in ("ROLLOVER_ONLY", "ALL_EXCEPT_FILTER_A") and hrs[i] in (21, 22, 23):
                        continue
                    if mode_k == "ALL_EXCEPT_FILTER_A" and last_loss_ts is not None:
                        if (ts - last_loss_ts) <= pd.Timedelta(minutes=35):
                            continue

                    pr = probs[i - 1]
                    sig = 1 if pr >= l_thr else (-1 if pr <= s_thr else 0)
                    if sig == 0:
                        continue

                    if mode_k == "ALL_EXCEPT_FILTER_A":
                        c_prev = closes[i - 1]
                        e200 = h1_e200_oos[i - 1]
                        r20 = r20s[i - 1]
                        if np.isnan(e200) or np.isnan(r20):
                            continue
                        if sig == 1 and not (c_prev >= e200 and r20 > 0):
                            continue
                        if sig == -1 and not (c_prev <= e200 and r20 < 0):
                            continue

                    atr_v = atrs[i - 1]
                    if np.isnan(atr_v) or atr_v <= 0:
                        continue
                    sld = atr_v * sl_m
                    tpd = atr_v * tp_m
                    ep = opens[i] + half_c if sig == 1 else opens[i] - half_c
                    in_pos = True
                    p_dir, p_ep, p_sld, p_idx = sig, ep, sld, i
                    p_sl = ep - sig * sld
                    p_tp = ep + sig * tpd

            arr_r = np.array(rs)
            n_t = len(arr_r)
            net_r = float(arr_r.sum()) if n_t > 0 else 0.0
            wins = int((arr_r > 0).sum()) if n_t > 0 else 0
            agg[mode_k]["tr"] += n_t
            agg[mode_k]["net_r"] += net_r
            agg[mode_k]["wins"] += wins
            print(f"  {sym:<6} | {mode_k:<20} | Trades={n_t:4d} | WR={(wins/n_t*100 if n_t else 0):5.1f}% | NetR={net_r:+7.1f}R | AvgR={(net_r/n_t if n_t else 0):+6.3f}R")

    print("\n  3-PAIR COMBINED 2024-2026 SUMMARY:")
    base_tr = agg["BASE"]["tr"]
    for k, d in agg.items():
        pct_tr = (d["tr"] / base_tr - 1.0) * 100.0 if base_tr else 0.0
        wr = d["wins"] / d["tr"] * 100.0 if d["tr"] else 0.0
        avg_r = d["net_r"] / d["tr"] if d["tr"] else 0.0
        print(f"    {k:<20}: Trades={d['tr']:5d} ({pct_tr:+5.1f}%) | WR={wr:5.1f}% | NetR={d['net_r']:+8.1f}R | AvgR={avg_r:+6.3f}R")


if __name__ == "__main__":
    check_asymmetric_eei_week()
    check_multiyear_purged_oos()
