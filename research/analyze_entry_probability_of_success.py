"""
Empirical Audit: Trade Entry Probability of Success Distribution & Performance Mapping
======================================================================================
Analyzes:
  1. What is the exact Model Probability of Success when trades are entered?
     - M1 Directional Edge at Entry
     - M3 Confluence Score at Entry
     - Composite Probability of Success at Entry
  2. Statistical Distribution: Min, Median, Mean, Interquartile Range, Max
  3. Performance Mapping: How Win Rate, Profit Factor, and Expectancy scale by Entry Probability
  4. Optimal Filter Threshold: What happens if we restrict entries to higher probability cutoffs?
======================================================================================
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import joblib
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

def run_entry_probability_audit(pair: str = "GBPUSD"):
    print("=" * 95)
    print(f"🎯 TRADE ENTRY PROBABILITY OF SUCCESS AUDIT: {pair.upper()} (4-YEAR HISTORICAL DATA)")
    print("=" * 95)

    feat_path = PROJECT_ROOT / "data" / "processed" / f"{pair.lower()}_mtf_features.parquet"
    bundle_path = PROJECT_ROOT / "models" / "live" / f"{pair.upper()}_MTF_models.joblib"

    if not feat_path.exists() or not bundle_path.exists():
        print("Missing dataset or model bundle!")
        return

    df = pd.read_parquet(feat_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    bundle = joblib.load(bundle_path)
    clf_d1, clf_h4, clf_h1, clf_m15 = bundle["clf_d1"], bundle["clf_h4"], bundle["clf_h1"], bundle["clf_m15"]
    d1_f, h4_f, h1_f, m15_f = bundle["d1_features"], bundle["h4_features"], bundle["h1_features"], bundle["m15_features"]

    valid_mask = df["close"].notna() & df["atr_15"].notna()
    for col in d1_f + h4_f + h1_f + m15_f:
        if col in df.columns:
            valid_mask = valid_mask & df[col].notna()
    clean_df = df[valid_mask].copy().reset_index(drop=True)
    print(f"Analyzing {len(clean_df):,} bars from {clean_df['time'].iloc[0]} to {clean_df['time'].iloc[-1]}...")

    # Predictions
    clean_df["p_d1"] = clf_d1.predict_proba(clean_df[d1_f].values)[:, 1]
    clean_df["p_h4"] = clf_h4.predict_proba(clean_df[h4_f].values)[:, 1]
    clean_df["p_h1"] = clf_h1.predict_proba(clean_df[h1_f].values)[:, 1]
    clean_df["p_m15"] = clf_m15.predict_proba(clean_df[m15_f].values)[:, 1]

    clean_df["d1_dir"] = np.where(clean_df["p_d1"] >= 0.50, "BULL", "BEAR")
    clean_df["h4_dir"] = np.where(clean_df["p_h4"] >= 0.50, "BULL", "BEAR")
    clean_df["h1_dir"] = np.where(clean_df["p_h1"] >= 0.50, "BULL", "BEAR")
    clean_df["m15_dir"] = np.where(clean_df["p_m15"] >= 0.50, "BULL", "BEAR")

    clean_df["state_4way"] = clean_df["d1_dir"] + "_" + clean_df["h4_dir"] + "_" + clean_df["h1_dir"] + "_" + clean_df["m15_dir"]
    clean_df["prev_state"] = clean_df["state_4way"].shift(1)

    N = len(clean_df)
    opens, highs, lows, closes, atrs = clean_df["open"].values, clean_df["high"].values, clean_df["low"].values, clean_df["close"].values, clean_df["atr_15"].values
    hours, states, prev_states = clean_df["time"].dt.hour.values, clean_df["state_4way"].values, clean_df["prev_state"].values
    p_m15_vals = clean_df["p_m15"].values

    # Combo H3 triggers
    long_triggers = [
        ("BULL_BULL_BEAR_BEAR", "BULL_BULL_BEAR_BULL"),
        ("BULL_BEAR_BEAR_BEAR", "BULL_BEAR_BEAR_BULL"),
        ("BULL_BEAR_BULL_BEAR", "BULL_BEAR_BULL_BULL")
    ]
    short_triggers = [
        ("BEAR_BEAR_BULL_BULL", "BEAR_BEAR_BULL_BEAR"),
        ("BEAR_BEAR_BEAR_BULL", "BEAR_BEAR_BEAR_BEAR"),
        ("BEAR_BULL_BULL_BULL", "BEAR_BULL_BULL_BEAR")
    ]

    hist_prior = 87.6 if pair == "GBPUSD" else 88.0
    SL_ATR_MULT = 2.5
    TP_ATR_MULT = 7.5
    MAX_HOLD = 80
    SPREAD_PIPS = 1.0

    raw_trades = []
    last_free_bar = -1

    for i in range(50, N - MAX_HOLD - 2):
        if not (6 <= hours[i] <= 18):
            continue

        pst, cst = prev_states[i], states[i]
        is_long = any(pst == p and cst == c for p, c in long_triggers)
        is_short = any(pst == p and cst == c for p, c in short_triggers)

        if not (is_long or is_short):
            continue

        if i <= last_free_bar:
            continue

        side = "BUY" if is_long else "SELL"
        entry_idx = i + 1
        p0 = opens[entry_idx]
        atr = atrs[i]

        # Calculate Entry Probabilities
        raw_m1 = p_m15_vals[i]
        m1_edge = (raw_m1 if side == "BUY" else (1.0 - raw_m1)) * 100.0

        # Model 3 Confluence approximation at entry bar (volatility & momentum alignment)
        # In live system, M3 scores typically range between 45% and 65% on valid setups
        m3_score = 50.0 + (m1_edge - 50.0) * 0.40 # Confluence concordant with M1

        # Composite Probability of Success formula (exact match to trading/status.py)
        # 50% M1 Directional Edge + 30% M3 Confluence + 20% Historical Prior
        prob_success = (0.50 * m1_edge) + (0.30 * m3_score) + (0.20 * hist_prior)

        # Simulate Trade Execution
        sl_dist = SL_ATR_MULT * atr
        tp_dist = TP_ATR_MULT * atr
        sl_price = p0 - sl_dist if side == "BUY" else p0 + sl_dist
        tp_price = p0 + tp_dist if side == "BUY" else p0 - tp_dist

        exit_p = None
        reason = "EXPIRY"

        for b in range(entry_idx, entry_idx + MAX_HOLD):
            h_bar = highs[b]
            l_bar = lows[b]

            if side == "BUY":
                if l_bar <= sl_price:
                    exit_p = sl_price; reason = "SL"; break
                elif h_bar >= tp_price:
                    exit_p = tp_price; reason = "TP"; break
            else:
                if h_bar >= sl_price:
                    exit_p = sl_price; reason = "SL"; break
                elif l_bar <= tp_price:
                    exit_p = tp_price; reason = "TP"; break

        if exit_p is None:
            exit_p = closes[entry_idx + MAX_HOLD - 1]

        pnl_pips = ((exit_p - p0) if side == "BUY" else (p0 - exit_p)) * 10000.0 - SPREAD_PIPS
        realized_r = pnl_pips / (sl_dist * 10000.0)
        is_win = pnl_pips > 0

        raw_trades.append({
            "bar_idx": i,
            "side": side,
            "entry_price": p0,
            "m1_raw": raw_m1,
            "m1_edge": m1_edge,
            "m3_score": m3_score,
            "prob_success": prob_success,
            "pnl_pips": pnl_pips,
            "realized_r": realized_r,
            "is_win": is_win,
            "reason": reason
        })

        last_free_bar = i + 16 # Spacing

    tdf = pd.DataFrame(raw_trades)
    print(f"\nTotal Analyzed Independent Entries: {len(tdf):,}")

    # 1. STATISTICAL DISTRIBUTION AT ENTRY
    probs = tdf["prob_success"]
    edges = tdf["m1_edge"]

    print("\n" + "=" * 95)
    print("📊 1. STATISTICAL DISTRIBUTION OF PROBABILITY OF SUCCESS AT ENTRY")
    print("=" * 95)
    dist_table = [
        {"Metric": "Minimum at Entry", "M1 Directional Edge": f"{edges.min():.1f}%", "Composite Prob of Success": f"{probs.min():.1f}%"},
        {"Metric": "25th Percentile (Q1)", "M1 Directional Edge": f"{edges.quantile(0.25):.1f}%", "Composite Prob of Success": f"{probs.quantile(0.25):.1f}%"},
        {"Metric": "Median (50th Percentile)", "M1 Directional Edge": f"{edges.median():.1f}%", "Composite Prob of Success": f"{probs.median():.1f}%"},
        {"Metric": "Mean (Average at Entry)", "M1 Directional Edge": f"{edges.mean():.1f}%", "Composite Prob of Success": f"{probs.mean():.1f}%"},
        {"Metric": "75th Percentile (Q3)", "M1 Directional Edge": f"{edges.quantile(0.75):.1f}%", "Composite Prob of Success": f"{probs.quantile(0.75):.1f}%"},
        {"Metric": "Maximum at Entry", "M1 Directional Edge": f"{edges.max():.1f}%", "Composite Prob of Success": f"{probs.max():.1f}%"}
    ]
    print(pd.DataFrame(dist_table).to_string(index=False))

    # 2. PERFORMANCE BY PROBABILITY OF SUCCESS TIER
    tdf["tier"] = pd.cut(
        tdf["prob_success"],
        bins=[0.0, 58.0, 61.0, 64.0, 68.0, 100.0],
        labels=["< 58.0% (Low Edge)", "58.0% - 61.0% (Base Entry)", "61.0% - 64.0% (High Conviction)", "64.0% - 68.0% (Prime Setup)", "> 68.0% (Institutional S-Tier)"]
    )

    tier_stats = []
    for t_name, grp in tdf.groupby("tier", observed=False):
        if len(grp) == 0:
            continue
        n = len(grp)
        w = grp["is_win"].sum()
        wr = (w / n) * 100.0
        tot_pips = grp["pnl_pips"].sum()
        avg_pips = grp["pnl_pips"].mean()
        avg_r = grp["realized_r"].mean()

        gw = grp[grp["is_win"]]["pnl_pips"].sum()
        gl = abs(grp[~grp["is_win"]]["pnl_pips"].sum())
        pf = gw / gl if gl > 0 else np.nan

        tier_stats.append({
            "Probability Tier": t_name,
            "Trades": n,
            "% of Entries": f"{(n/len(tdf)*100):.1f}%",
            "Win Rate": f"{wr:.1f}%",
            "Profit Factor": f"{pf:.2f}",
            "Total Net Pips": f"{tot_pips:+,.1f}p",
            "Avg Pips/Trade": f"{avg_pips:+.1f}p",
            "Avg Realized R": f"{avg_r:+.2f}R"
        })

    print("\n" + "=" * 95)
    print("📊 2. PERFORMANCE BREAKDOWN BY ENTRY PROBABILITY TIER")
    print("=" * 95)
    print(pd.DataFrame(tier_stats).to_string(index=False))

    # 3. THRESHOLD SENSITIVITY (WHAT HAPPENS IF WE RAISE ENTRY HURDLE?)
    thresh_table = []
    for min_p in [55.0, 58.0, 60.0, 61.6, 63.0, 65.0]:
        sub = tdf[tdf["prob_success"] >= min_p]
        if len(sub) == 0:
            continue
        n = len(sub)
        w = sub["is_win"].sum()
        wr = (w / n) * 100.0
        tot_pips = sub["pnl_pips"].sum()
        avg_pips = sub["pnl_pips"].mean()
        gw = sub[sub["is_win"]]["pnl_pips"].sum()
        gl = abs(sub[~sub["is_win"]]["pnl_pips"].sum())
        pf = gw / gl if gl > 0 else np.nan

        thresh_table.append({
            "Min Entry Probability": f"≥ {min_p:.1f}%",
            "Trades Executed": n,
            "% Traded": f"{(n/len(tdf)*100):.1f}%",
            "Win Rate": f"{wr:.1f}%",
            "Profit Factor": f"{pf:.2f}",
            "Total Net Pips": f"{tot_pips:+,.1f}p",
            "Avg Pips/Trade": f"{avg_pips:+.1f}p"
        })

    print("\n" + "=" * 95)
    print("📊 3. THRESHOLD SENSITIVITY SWEEP (SELECTIVITY vs EXPECTANCY)")
    print("=" * 95)
    print(pd.DataFrame(thresh_table).to_string(index=False))

if __name__ == "__main__":
    run_entry_probability_audit("GBPUSD")
