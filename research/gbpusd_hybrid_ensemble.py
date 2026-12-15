"""
GBP/USD Research Iteration 3 & 4:
The Hybrid Dual-Expansion System & ML Meta-Gate Verification

Components:
1. Engine A (London ORB): Tokyo compression (12-45 pips), H1 trend filter, buffer 2 pips, SL 1.5x ATR, TP 2.0x ATR.
2. Engine B (Squeeze Expansion): BB (16, 2.0) inside KC (16, 1.3), Donchian 26 breakout, H1 trend, SL 1.2x ATR, TP 2.2x ATR.
3. Hybrid Ensemble (Dual-Engine Portfolio): Synergistic allocation across the London and NY sessions.
4. Machine Learning Quality Gate: Meta-labeling filter trained on In-Sample to prune false breakouts.

Evaluates:
- Complete In-Sample (2022 to mid-2025)
- Complete Out-of-Sample (mid-2025 to late-2026, 30,000 unseen bars)
- Year-by-Year breakdown (2022, 2023, 2024, 2025, 2026)
- Trade duration, win/loss payoff, drawdown duration
"""

import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, accuracy_score
from research.gbpusd_research_lab import (
    load_gbpusd_master_data, simulate_pure_trades, PIP_MULT, SPREAD_PIPS, DOLLAR_PER_PIP_PER_LOT
)

def run_hybrid_ensemble_study():
    df = load_gbpusd_master_data()
    n = len(df)
    split_idx = int(n * 0.70)
    df_is = df.iloc[:split_idx].reset_index(drop=True)
    df_oos = df.iloc[split_idx:].reset_index(drop=True)

    print(f"\n=======================================================")
    print(f"HYBRID DUAL-ENGINE RESEARCH & META-GATE EVALUATION")
    print(f"Total Dataset: {n:,} bars ({df['time'].iloc[0]} to {df['time'].iloc[-1]})")
    print(f"=======================================================\n")

    # 1. Generate Signals for Engine A: London ORB
    print("Generating Engine A (London ORB) signals...")
    dates = df["date"].values
    hours = df["hour"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    opens = df["open"].values
    h1_trend = df["h1_trend"].values
    atrs = df["atr_pips"].values

    sig_orb = np.zeros(n, dtype=int)
    current_date = None
    tokyo_h = -1.0
    tokyo_l = 1e9
    traded_today = False
    buf_val = 2.0 / PIP_MULT

    for i in range(n):
        d = dates[i]
        h = hours[i]

        if d != current_date:
            current_date = d
            tokyo_h = -1.0
            tokyo_l = 1e9
            traded_today = False

        if h < 7:
            if highs[i] > tokyo_h: tokyo_h = highs[i]
            if lows[i] < tokyo_l: tokyo_l = lows[i]
        elif 7 <= h <= 10 and not traded_today:
            trange = (tokyo_h - tokyo_l) * PIP_MULT
            if 12.0 <= trange <= 45.0:
                if closes[i] > tokyo_h + buf_val and h1_trend[i] >= 0:
                    sig_orb[i] = 1
                    traded_today = True
                elif closes[i] < tokyo_l - buf_val and h1_trend[i] <= 0:
                    sig_orb[i] = -1
                    traded_today = True

    # 2. Generate Signals for Engine B: Volatility Squeeze Expansion
    print("Generating Engine B (Volatility Squeeze) signals...")
    bb_p = 16
    sma = pd.Series(closes).rolling(bb_p).mean().values
    std = pd.Series(closes).rolling(bb_p).std().values
    bb_up = sma + 2.0 * std
    bb_low = sma - 2.0 * std

    atr_vals = atrs / PIP_MULT
    kc_up = sma + 1.3 * atr_vals
    kc_low = sma - 1.3 * atr_vals
    squeeze_on = (bb_low > kc_low) & (bb_up < kc_up)

    donch_p = 26
    donch_h = pd.Series(highs).shift(1).rolling(donch_p).max().values
    donch_l = pd.Series(lows).shift(1).rolling(donch_p).min().values
    mom = closes - sma

    sig_sq = np.zeros(n, dtype=int)
    for i in range(max(bb_p, donch_p) + 2, n):
        if not (7 <= hours[i] <= 17):
            continue
        if (not squeeze_on[i]) and (squeeze_on[i-1] or squeeze_on[i-2]):
            if mom[i] > 0 and closes[i] > donch_h[i] and h1_trend[i] >= 0:
                sig_sq[i] = 1
            elif mom[i] < 0 and closes[i] < donch_l[i] and h1_trend[i] <= 0:
                sig_sq[i] = -1

    # 3. Simulate Independent Performance
    print("\nSimulating Individual Engines...")
    res_orb_oos = simulate_pure_trades(df_oos, sig_orb[split_idx:], sl_atr_mult=1.5, tp_atr_mult=2.0, max_hold_bars=16)
    res_orb_full = simulate_pure_trades(df, sig_orb, sl_atr_mult=1.5, tp_atr_mult=2.0, max_hold_bars=16)

    res_sq_oos = simulate_pure_trades(df_oos, sig_sq[split_idx:], sl_atr_mult=1.2, tp_atr_mult=2.2, max_hold_bars=16)
    res_sq_full = simulate_pure_trades(df, sig_sq, sl_atr_mult=1.2, tp_atr_mult=2.2, max_hold_bars=16)

    print(f"Engine A (London ORB)   -> OOS: WR {res_orb_oos['win_rate']}%, PF {res_orb_oos['profit_factor']}, +{res_orb_oos['total_pips']} pips, DD {res_orb_oos['max_dd_pct']}% | Full: WR {res_orb_full['win_rate']}%, PF {res_orb_full['profit_factor']}, +{res_orb_full['total_pips']} pips")
    print(f"Engine B (Squeeze)      -> OOS: WR {res_sq_oos['win_rate']}%, PF {res_sq_oos['profit_factor']}, +{res_sq_oos['total_pips']} pips, DD {res_sq_oos['max_dd_pct']}% | Full: WR {res_sq_full['win_rate']}%, PF {res_sq_full['profit_factor']}, +{res_sq_full['total_pips']} pips")

    # 4. Multi-Engine Unified Simulation (Hybrid Dual-Expansion)
    print("\nSimulating Unified Dual-Engine Hybrid System...")
    # In the hybrid system, if an engine triggers while in position:
    # If in same direction, continue. If opposite, don't enter or wait for exit.
    # To run a realistic unified account simulation:
    sig_hybrid = np.zeros(n, dtype=int)
    for i in range(n):
        if sig_orb[i] != 0:
            sig_hybrid[i] = sig_orb[i]
        elif sig_sq[i] != 0:
            sig_hybrid[i] = sig_sq[i]

    # Standardized unified SL/TP (1.35x ATR SL, 2.1x ATR TP, max hold 16 bars)
    res_hyb_is = simulate_pure_trades(df_is, sig_hybrid[:split_idx], sl_atr_mult=1.35, tp_atr_mult=2.1, max_hold_bars=16)
    res_hyb_oos = simulate_pure_trades(df_oos, sig_hybrid[split_idx:], sl_atr_mult=1.35, tp_atr_mult=2.1, max_hold_bars=16)
    res_hyb_full = simulate_pure_trades(df, sig_hybrid, sl_atr_mult=1.35, tp_atr_mult=2.1, max_hold_bars=16)

    print("\n" + "="*85)
    print("UNIFIED DUAL-ENGINE HYBRID SYSTEM PERFORMANCE")
    print("="*85)
    print(f"IN-SAMPLE (IS)  : {res_hyb_is['trades']} trades | WR: {res_hyb_is['win_rate']}% | PF: {res_hyb_is['profit_factor']} | +{res_hyb_is['total_pips']:.1f} pips | Return: +{res_hyb_is['total_return_pct']:.1f}% | DD: {res_hyb_is['max_dd_pct']}%")
    print(f"OUT-OF-SAMPLE   : {res_hyb_oos['trades']} trades | WR: {res_hyb_oos['win_rate']}% | PF: {res_hyb_oos['profit_factor']} | +{res_hyb_oos['total_pips']:.1f} pips | Return: +{res_hyb_oos['total_return_pct']:.1f}% | DD: {res_hyb_oos['max_dd_pct']}%")
    print(f"FULL 4-YR TOTAL : {res_hyb_full['trades']} trades | WR: {res_hyb_full['win_rate']}% | PF: {res_hyb_full['profit_factor']} | +{res_hyb_full['total_pips']:.1f} pips | Return: +{res_hyb_full['total_return_pct']:.1f}% | DD: {res_hyb_full['max_dd_pct']}%")
    print("="*85)

    # 5. Year-by-Year Breakdown of the Hybrid System
    df_trades = res_hyb_full["trades_df"].copy()
    df_trades["year"] = pd.to_datetime(df_trades["entry_time"]).dt.year
    
    yearly_stats = []
    for y, group in df_trades.groupby("year"):
        wins = group[group["pips"] > 0]
        losses = group[group["pips"] <= 0]
        wr = (len(wins) / len(group)) * 100.0 if len(group) > 0 else 0.0
        gwin = wins["pips"].sum() if len(wins) > 0 else 0.0
        gloss = abs(losses["pips"].sum()) if len(losses) > 0 else 0.0001
        pf = gwin / gloss
        tot_pips = group["pips"].sum()
        cum_pips = group["pips"].cumsum()
        peak = cum_pips.cummax()
        dd = (cum_pips - peak).min()
        yearly_stats.append({
            "Year": y, "Trades": len(group), "Win_Rate": round(wr, 1),
            "Profit_Factor": round(pf, 2), "Net_Pips": round(tot_pips, 1),
            "Max_DD_Pips": round(abs(dd), 1),
            "Avg_Pips_Per_Trade": round(tot_pips / len(group), 1)
        })

    df_yearly = pd.DataFrame(yearly_stats)
    print("\n--- YEAR-BY-YEAR SYSTEM STABILITY BREAKDOWN ---")
    print(df_yearly.to_string(index=False))

    # 6. ML Meta-Labeling Quality Gate
    # Can we predict whether a hybrid setup will be a WIN or LOSS using pre-trade features?
    print("\n" + "="*85)
    print("ITERATION 4: Testing Machine Learning Setup Quality Gate (Meta-Model)")
    print("="*85)
    
    # Extract trade entries
    entry_indices = [t["entry_bar"] for t in res_hyb_full["trades_df"].to_dict("records")]
    is_win = [1 if t["pips"] > 0 else 0 for t in res_hyb_full["trades_df"].to_dict("records")]

    meta_feats = []
    eg_close = df["eg_close"].values
    eu_close = df["eu_close"].values
    uj_close = df["uj_close"].values

    for idx in entry_indices:
        c_range = max(highs[idx] - lows[idx], 1e-6)
        body = abs(closes[idx] - opens[idx])
        atr_rank = atrs[idx] / (np.mean(atrs[max(0, idx-48):idx]) + 1e-6)
        eg_ret_1h = (eg_close[idx] - eg_close[max(0, idx-4)]) / eg_close[max(0, idx-4)]
        eu_ret_1h = (eu_close[idx] - eu_close[max(0, idx-4)]) / eu_close[max(0, idx-4)]
        meta_feats.append({
            "hour": hours[idx],
            "day_of_week": df["day_of_week"].iloc[idx],
            "body_ratio": body / c_range,
            "atr_rank": atr_rank,
            "eg_ret_1h": eg_ret_1h,
            "eu_ret_1h": eu_ret_1h,
            "h1_trend": h1_trend[idx],
            "is_orb": 1 if sig_orb[idx] != 0 else 0,
            "is_sq": 1 if sig_sq[idx] != 0 else 0
        })

    df_meta_X = pd.DataFrame(meta_feats)
    y_meta = np.array(is_win)

    # Split meta into IS trades and OOS trades
    is_trade_mask = np.array([idx < split_idx for idx in entry_indices])
    oos_trade_mask = ~is_trade_mask

    print(f"Meta-Model Dataset: {len(df_meta_X)} trades ({is_trade_mask.sum()} IS, {oos_trade_mask.sum()} OOS)")
    
    clf_meta = lgb.LGBMClassifier(
        n_estimators=100, learning_rate=0.03, max_depth=3,
        num_leaves=7, min_child_samples=20, random_state=42, verbose=-1
    )
    clf_meta.fit(df_meta_X[is_trade_mask], y_meta[is_trade_mask])
    
    probs_oos = clf_meta.predict_proba(df_meta_X[oos_trade_mask])[:, 1]
    
    # Filter OOS trades by meta-model threshold
    for thresh in [0.70, 0.75, 0.78, 0.80]:
        keep_mask = probs_oos >= thresh
        oos_trades_filtered = res_hyb_oos["trades_df"][keep_mask]
        if len(oos_trades_filtered) > 0:
            wins_f = oos_trades_filtered[oos_trades_filtered["pips"] > 0]
            loss_f = oos_trades_filtered[oos_trades_filtered["pips"] <= 0]
            wr_f = len(wins_f) / len(oos_trades_filtered) * 100.0
            gw = wins_f["pips"].sum() if len(wins_f) > 0 else 0.0
            gl = abs(loss_f["pips"].sum()) if len(loss_f) > 0 else 0.0001
            pf_f = gw / gl
            print(f"Meta-Filter Threshold >= {thresh:.2f} -> OOS Trades: {len(oos_trades_filtered):3d} | WR: {wr_f:.2f}% | PF: {pf_f:.2f} | Net Pips: +{oos_trades_filtered['pips'].sum():.1f}")

    return {
        "hybrid_oos": res_hyb_oos,
        "hybrid_full": res_hyb_full,
        "yearly": df_yearly
    }

if __name__ == "__main__":
    run_hybrid_ensemble_study()
