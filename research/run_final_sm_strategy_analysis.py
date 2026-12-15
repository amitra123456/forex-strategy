"""
EUR/USD: Final Institutional Validation & Forensics of SM1 & SM3 Strategy
========================================================================
Analyzes the Champion SM Strategy and the Synergistic SM Portfolio:
1. Strategy 1 (SM_Sweep_Champ): T3 Dual-TF Trend Sweep + Candle Anatomy + SM1 + SM3
2. Strategy 2 (SM_Pullback_Champ): T4 Combo 2 Inflection Turn + SM3 Expansion Gate
3. Strategy 3 (SM_Ensemble_Champ): Non-correlated execution of both strategies

Performs:
- In-Sample (0 to 70k bars) vs Out-of-Sample Holdout (70.5k to 100k bars, 500-bar embargo)
- Yearly breakdown (2022 to 2026)
- Trade-by-trade analytics (Win Rate, Profit Factor, Net R, Max Drawdown, Sharpe, Recovery Factor)
- Monte Carlo stress test (1,000 reshuffled paths to evaluate 95% worst-case drawdown)
"""

import sys
from pathlib import Path
import json
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from research.analyze_4atr_moves_and_sniper_combos import load_data_and_features
from research.train_and_prune_sm_models import compute_clean_sm_features

PIP_MULT = 10000.0
SPREAD_PIPS = 1.2
SPREAD_VAL = SPREAD_PIPS / PIP_MULT

def run_simulation(df, sig_l, sig_s, sl_mult, tp_mult, max_hold=32, name="Strategy"):
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr_15"].values
    times = df["time"].values
    n = len(df)

    trades = []
    i = 0
    while i < n - max_hold - 2:
        is_l = sig_l[i]
        is_s = sig_s[i]

        if not is_l and not is_s:
            i += 1
            continue
        if is_l and is_s:
            i += 1
            continue

        side = 1 if is_l else -1
        e_bar = i + 1
        p_open = opens[e_bar]
        cur_atr = atrs[i] if (atrs[i] > 0.0001 and not np.isnan(atrs[i])) else 0.00067

        sl_dist = sl_mult * cur_atr
        tp_dist = tp_mult * cur_atr

        if side == 1:
            mkt_entry = p_open + SPREAD_VAL
            mkt_sl = mkt_entry - sl_dist
            mkt_tp = mkt_entry + tp_dist
        else:
            mkt_entry = p_open
            mkt_sl = mkt_entry + sl_dist + SPREAD_VAL
            mkt_tp = mkt_entry - tp_dist + SPREAD_VAL

        mkt_r = 0.0
        exit_bar = e_bar + max_hold
        exit_reason = "EXPIRY"

        for b in range(e_bar, min(e_bar + max_hold, n)):
            cur_h = highs[b]
            cur_l = lows[b]

            if side == 1:
                if cur_l <= mkt_sl:
                    mkt_r = -1.0
                    exit_bar = b
                    exit_reason = "SL"
                    break
                elif cur_h >= mkt_tp:
                    mkt_r = tp_mult / sl_mult
                    exit_bar = b
                    exit_reason = "TP"
                    break
            else:
                if (cur_h + SPREAD_VAL) >= mkt_sl:
                    mkt_r = -1.0
                    exit_bar = b
                    exit_reason = "SL"
                    break
                elif (cur_l + SPREAD_VAL) <= mkt_tp:
                    mkt_r = tp_mult / sl_mult
                    exit_bar = b
                    exit_reason = "TP"
                    break
        else:
            final_c = closes[exit_bar - 1]
            diff = (final_c - mkt_entry) if side == 1 else (mkt_entry - (final_c + SPREAD_VAL))
            mkt_r = diff / sl_dist

        trades.append({
            "entry_time": str(times[e_bar]),
            "exit_time": str(times[exit_bar]),
            "entry_bar": e_bar,
            "exit_bar": exit_bar,
            "bars_held": exit_bar - e_bar,
            "side": "BUY" if side == 1 else "SELL",
            "entry_price": round(mkt_entry, 5),
            "sl_price": round(mkt_sl, 5),
            "tp_price": round(mkt_tp, 5),
            "net_r": round(mkt_r, 4),
            "pips": round(mkt_r * sl_dist * PIP_MULT, 2),
            "win": 1 if mkt_r > 0 else 0,
            "reason": exit_reason
        })
        i = exit_bar + 1

    tdf = pd.DataFrame(trades)
    if tdf.empty:
        return {"name": name, "trades": 0, "tdf": tdf}

    tdf["cum_r"] = tdf["net_r"].cumsum()
    tdf["peak_r"] = tdf["cum_r"].cummax()
    tdf["dd_r"] = tdf["cum_r"] - tdf["peak_r"]

    w = tdf[tdf["net_r"] > 0]["net_r"].sum()
    l = abs(tdf[tdf["net_r"] < 0]["net_r"].sum())
    pf = round(w / l, 2) if l > 0 else (99.0 if w > 0 else 0.0)
    wr = round(tdf["win"].mean() * 100, 1)
    net_r = round(tdf["net_r"].sum(), 2)
    net_pips = round(tdf["pips"].sum(), 1)
    max_dd = round(abs(tdf["dd_r"].min()), 2)
    sharpe = round(tdf["net_r"].mean() / (tdf["net_r"].std() + 1e-6) * np.sqrt(252 * 2), 2)
    recovery = round(net_r / max_dd, 2) if max_dd > 0 else 99.0

    return {
        "name": name,
        "trades": len(tdf),
        "win_rate": wr,
        "pf": pf,
        "net_r": net_r,
        "net_pips": net_pips,
        "max_dd": max_dd,
        "sharpe": sharpe,
        "recovery_factor": recovery,
        "tdf": tdf
    }

def monte_carlo(returns, runs=1000):
    if len(returns) < 5:
        return {"p5_net_r": 0.0, "p50_net_r": 0.0, "p95_net_r": 0.0, "p95_dd": 0.0}
    r = np.array(returns)
    n = len(r)
    final_rets = []
    max_dds = []

    for _ in range(runs):
        sim_r = np.random.choice(r, size=n, replace=True)
        cum = np.cumsum(sim_r)
        peak = np.maximum.accumulate(cum)
        dd = np.max(peak - cum)
        final_rets.append(cum[-1])
        max_dds.append(dd)

    return {
        "p5_net_r": round(float(np.percentile(final_rets, 5)), 2),
        "p50_net_r": round(float(np.percentile(final_rets, 50)), 2),
        "p95_net_r": round(float(np.percentile(final_rets, 95)), 2),
        "p95_dd": round(float(np.percentile(max_dds, 95)), 2)
    }

def main():
    print("=" * 95)
    print("🏁 INSTITUTIONAL VALIDATION OF CHAMPION SM1 & SM3 STRATEGIES")
    print("=" * 95)

    df = load_data_and_features()
    df = compute_clean_sm_features(df)
    n = len(df)
    oos_start = 70500

    # Load SM bundle
    sm_bundle = joblib.load(PROJECT_ROOT / "research" / "models" / "EURUSD_SM_models_research.joblib")
    clf_sm1 = sm_bundle["sm1_model"]
    clf_sm3 = sm_bundle["sm3_model"]
    sm1_cols = sm_bundle["sm1_features"]
    sm3_cols = sm_bundle["sm3_features"]

    p_sm1 = clf_sm1.predict_proba(df[sm1_cols])
    p_sm3 = clf_sm3.predict_proba(df[sm3_cols])[:, 1]
    df["p_sm1_l"] = p_sm1[:, 1]
    df["p_sm1_s"] = p_sm1[:, 2]
    df["p_sm3"] = p_sm3

    hours = df["time"].dt.hour.values
    active = (hours >= 6) & (hours < 18)

    d1_bull = (df["p_d1"].values >= 0.50)
    h4_bull = (df["p_h4"].values >= 0.50)
    h1_bull = (df["p_h1"].values >= 0.50)
    m15_bull = (df["p_m15"].values >= 0.50)

    prev_m15 = np.zeros(n, dtype=bool)
    prev_m15[1:] = m15_bull[:-1]
    turn_l = (~prev_m15) & m15_bull
    turn_s = prev_m15 & (~m15_bull)

    closes = df["close"].values
    opens = df["open"].values
    candle_green = closes > opens
    candle_red = closes < opens
    close_loc = df["close_loc"].values

    sweeps_l = (df["is_long_sweep"].values == 1)
    sweeps_s = (df["is_short_sweep"].values == 1)

    # 1. Strategy 1: SM Pro-Trend Sweep Alpha Champion (SL 1.2x / TP 1.7x)
    s1_l = (sweeps_l & d1_bull & h4_bull & candle_green & (close_loc >= 0.50) & active & (df["p_sm1_l"].values >= 0.42) & (df["p_sm3"].values >= 0.41))
    s1_s = (sweeps_s & (~d1_bull) & (~h4_bull) & candle_red & (close_loc <= 0.50) & active & (df["p_sm1_s"].values >= 0.42) & (df["p_sm3"].values >= 0.41))

    # 1b. Strategy 1b: SM Pro-Trend Sweep Wide Geometry (SL 2.0x / TP 3.0x)
    s1b_l = s1_l
    s1b_s = s1_s

    # 2. Strategy 2: SM Pullback Inflection Champion (SL 2.0x / TP 3.0x)
    s2_l = (d1_bull & h4_bull & (~h1_bull) & turn_l & candle_green & active & (df["p_sm3"].values >= 0.41))
    s2_s = ((~d1_bull) & (~h4_bull) & h1_bull & turn_s & candle_red & active & (df["p_sm3"].values >= 0.41))

    # 3. Strategy 3: Multi-Engine Synergistic Portfolio
    s3_l = s1_l | s2_l
    s3_s = s1_s | s2_s

    configs = [
        ("SM_Trend_Sweep_1.7TP", s1_l, s1_s, 1.2, 1.7, 32),
        ("SM_Trend_Sweep_3.0TP", s1b_l, s1b_s, 2.0, 3.0, 36),
        ("SM_Pullback_Inflection_3.0TP", s2_l, s2_s, 2.0, 3.0, 36),
        ("SM_Dual_Engine_Portfolio_3.0TP", s3_l, s3_s, 2.0, 3.0, 36)
    ]

    all_summaries = {}

    for name, sig_l, sig_s, sl, tp, max_h in configs:
        print(f"\n=======================================================")
        print(f"📊 EVALUATING: {name}")
        print(f"   Geometry: SL {sl}x ATR | TP {tp}x ATR | Horizon {max_h} bars")
        print(f"=======================================================")

        res_all = run_simulation(df, sig_l, sig_s, sl, tp, max_h, name)
        tdf_all = res_all["tdf"]

        # In-sample subset
        tdf_is = tdf_all[tdf_all["entry_bar"] < 70000].copy()
        # Out-of-sample subset
        tdf_oos = tdf_all[tdf_all["entry_bar"] >= 70500].copy()

        def compute_sub_metrics(sub_tdf):
            if sub_tdf.empty:
                return {"trades": 0, "win_rate": 0.0, "pf": 0.0, "net_r": 0.0, "max_dd": 0.0, "sharpe": 0.0}
            w = sub_tdf[sub_tdf["net_r"] > 0]["net_r"].sum()
            l = abs(sub_tdf[sub_tdf["net_r"] < 0]["net_r"].sum())
            pf = round(w / l, 2) if l > 0 else (99.0 if w > 0 else 0.0)
            wr = round(sub_tdf["win"].mean() * 100, 1)
            net_r = round(sub_tdf["net_r"].sum(), 2)
            cum = sub_tdf["net_r"].cumsum()
            max_dd = round(abs((cum - cum.cummax()).min()), 2)
            sharpe = round(sub_tdf["net_r"].mean() / (sub_tdf["net_r"].std() + 1e-6) * np.sqrt(252 * 2), 2)
            return {"trades": len(sub_tdf), "win_rate": wr, "pf": pf, "net_r": net_r, "max_dd": max_dd, "sharpe": sharpe}

        m_is = compute_sub_metrics(tdf_is)
        m_oos = compute_sub_metrics(tdf_oos)

        # Yearly breakdown
        tdf_all["year"] = pd.to_datetime(tdf_all["entry_time"]).dt.year
        yearly = {}
        for y, grp in tdf_all.groupby("year"):
            yearly[int(y)] = compute_sub_metrics(grp)

        # Monte Carlo
        mc = monte_carlo(tdf_all["net_r"].values, runs=1000)

        print(f"  • ALL DATA (100k Bars):")
        print(f"    - Trades: {res_all['trades']} | Win Rate: {res_all['win_rate']}% | PF: {res_all['pf']} | Net R: {res_all['net_r']:+.2f}R | Net Pips: {res_all['net_pips']:+.1f}")
        print(f"    - Max DD: {res_all['max_dd']:.2f}R | Sharpe: {res_all['sharpe']} | Recovery: {res_all['recovery_factor']}")
        print(f"  • IN-SAMPLE (0 to 70k):")
        print(f"    - Trades: {m_is['trades']} | Win Rate: {m_is['win_rate']}% | PF: {m_is['pf']} | Net R: {m_is['net_r']:+.2f}R | Max DD: {m_is['max_dd']:.2f}R")
        print(f"  • OUT-OF-SAMPLE HOLDOUT (70.5k to 100k - Blind):")
        print(f"    - Trades: {m_oos['trades']} | Win Rate: {m_oos['win_rate']}% | PF: {m_oos['pf']} | Net R: {m_oos['net_r']:+.2f}R | Max DD: {m_oos['max_dd']:.2f}R")
        print(f"  • MONTE CARLO STRESS (1,000 runs):")
        print(f"    - 95% Worst DD: {mc['p95_dd']:.2f}R | 50% Median Return: {mc['p50_net_r']:+.2f}R | 5% Conservative Return: {mc['p5_net_r']:+.2f}R")
        print(f"  • YEARLY BREAKDOWN:")
        for y, ym in yearly.items():
            print(f"    - {y}: {ym['trades']} trades | WR {ym['win_rate']}% | PF {ym['pf']} | Net R {ym['net_r']:+.2f}R")

        all_summaries[name] = {
            "sl_mult": sl, "tp_mult": tp, "max_hold": max_h,
            "all": res_all,
            "in_sample": m_is,
            "oos_holdout": m_oos,
            "yearly": yearly,
            "monte_carlo": mc
        }

    # Save detailed JSON
    json_path = PROJECT_ROOT / "research" / "features" / "eurusd_sm_strategy_champion_deep_audit.json"
    # Clean tdf out of serializable json
    serializable = {}
    for k, v in all_summaries.items():
        serializable[k] = {
            "sl_mult": v["sl_mult"], "tp_mult": v["tp_mult"], "max_hold": v["max_hold"],
            "all_trades": v["all"]["trades"], "all_wr": v["all"]["win_rate"], "all_pf": v["all"]["pf"],
            "all_net_r": v["all"]["net_r"], "all_pips": v["all"]["net_pips"], "all_dd": v["all"]["max_dd"], "all_sharpe": v["all"]["sharpe"], "recovery": v["all"]["recovery_factor"],
            "in_sample": v["in_sample"],
            "oos_holdout": v["oos_holdout"],
            "yearly": v["yearly"],
            "monte_carlo": v["monte_carlo"]
        }

    with open(json_path, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"\nSaved deep audit JSON to: {json_path}")

    # Also save trade logs for top strategy
    top_trades_csv = PROJECT_ROOT / "research" / "features" / "eurusd_sm_trend_sweep_trades.csv"
    all_summaries["SM_Trend_Sweep_1.7TP"]["all"]["tdf"].to_csv(top_trades_csv, index=False)
    print(f"Saved Champion trade log to: {top_trades_csv}")

if __name__ == "__main__":
    main()
