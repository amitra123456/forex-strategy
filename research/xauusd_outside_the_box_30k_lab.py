"""
XAU/USD "Outside the Box" High-Frequency 2-ATR Capture Laboratory
================================================================
Investigates the 30,740 independent clean 2-ATR episodes (2,561/year, ~10/day)
and develops novel, unconstrained architectures to capture 20% to 30% of them
(500 to 800 trades/year) with solid profitability.

Analyzes:
1. Exact Feature Distributions of the 30,740 Winning Episodes vs The Losing/Choppy Bars.
2. Novel Trigger Paradigms (Beyond fixed transition states):
   - Paradigm 1: Dynamic Volatility Expansion Bands (ATR Channel Breakouts with Volatility Gating)
   - Paradigm 2: Momentum Impulse Continuation (1st bar of multi-bar velocity)
   - Paradigm 3: Machine Learning Classifier trained specifically to predict the 30,740 episodes
3. Strict 12-Year Backtesting (2014-2021 Train, 2022-2026 Blind OOS).
"""

from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPREAD_VAL = 0.25 # $0.25 = 2.5 pips fixed spread on Gold

def run_lab():
    print("=" * 115)
    print("XAU/USD 'OUTSIDE THE BOX' HIGH-FREQUENCY 2-ATR CAPTURE LABORATORY")
    print("=" * 115)

    data_path = PROJECT_ROOT / "data" / "processed" / "xauusd_5tier_normalized_12y.parquet"
    df = pd.read_parquet(data_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    N = len(df)
    train_mask = (df["year"] <= 2021).values
    test_mask = (df["year"] >= 2022).values

    c = df["close"].values
    o = df["open"].values
    h = df["high"].values
    l = df["low"].values
    atr = df["atr_15"].values
    hours = df["time"].dt.hour.values
    dows = df["time"].dt.dayofweek.values

    # Step 1: Label Every Bar with Exact Independent 2-ATR Outcome
    # Target: Clean Bullish (+1), Clean Bearish (-1), Failed / Noise (0)
    print("\nAuditing Every Bar for Clean 2-ATR Capture (TP=2.0x ATR, SL=1.5x ATR, 16-bar window)...")
    clean_bull = np.zeros(N, dtype=bool)
    clean_bear = np.zeros(N, dtype=bool)

    for i in range(100, N - 18):
        cur_atr = atr[i]
        if cur_atr <= 0.5: continue
        e_p = o[i+1]
        
        # Bullish: Reaches +2.0 ATR before -1.5 ATR
        tp_b = e_p + 2.0 * cur_atr
        sl_b = e_p - 1.5 * cur_atr
        for k in range(i+1, min(i+17, N)):
            if l[k] <= sl_b: break
            if h[k] >= tp_b: clean_bull[i] = True; break

        # Bearish: Reaches -2.0 ATR before +1.5 ATR
        tp_s = e_p - 2.0 * cur_atr
        sl_s = e_p + 1.5 * cur_atr
        for k in range(i+1, min(i+17, N)):
            if h[k] >= sl_s: break
            if l[k] <= tp_s: clean_bear[i] = True; break

    print(f"Total Bars: {N:,d}")
    print(f"Bars Launching Clean Bullish 2-ATR: {clean_bull.sum():,d} ({clean_bull.mean()*100:.1f}%)")
    print(f"Bars Launching Clean Bearish 2-ATR: {clean_bear.sum():,d} ({clean_bear.mean()*100:.1f}%)")

    # Step 2: Session Distribution of Clean 2-ATR Expansions
    print("\nWhere do these 2-ATR Expansions Occur by Session?")
    asian_mask = (hours >= 0) & (hours < 7)
    london_mask = (hours >= 7) & (hours < 12)
    ny_overlap_mask = (hours >= 12) & (hours < 17)
    ny_close_mask = (hours >= 17) & (hours < 22)

    for s_name, s_mask in [("Asian (00-07 UTC)", asian_mask), ("London Core (07-12 UTC)", london_mask), 
                           ("NY Overlap (12-17 UTC)", ny_overlap_mask), ("NY Evening (17-22 UTC)", ny_close_mask)]:
        tot_s = s_mask.sum()
        bull_s = (clean_bull & s_mask).sum()
        bear_s = (clean_bear & s_mask).sum()
        print(f"  * {s_name:<25}: {tot_s:,d} bars | Bull 2-ATR: {bull_s:,d} ({bull_s/tot_s*100:.1f}%) | Bear 2-ATR: {bear_s:,d} ({bear_s/tot_s*100:.1f}%)")

    # Step 3: Test New Unconstrained Paradigm 1: DYNAMIC ADAPTIVE REGIME ENGINE
    # Rather than waiting for complex multi-tier transitions, look at immediate structural energy:
    # 1. Price crosses above/below EMA20 with momentum (norm_ret_1b > 0.8)
    # 2. H1 trend confirms direction (h1_norm_ema_spread > 0)
    # 3. Volatility is not exhausted (atr_ratio < 1.3)
    print("\n" + "=" * 115)
    print("PARADIGM 1: DYNAMIC MOMENTUM EXPANSION ENGINE (HIGH FREQUENCY)")
    print("=" * 115)

    p1_trades = []
    last_exit = -1
    for i in range(100, N - 18):
        if i <= last_exit: continue
        # Trading hours: London and NY (07:00 to 18:00 UTC)
        if not (7 <= hours[i] <= 18): continue
        if dows[i] == 6 or (dows[i] == 4 and hours[i] >= 19): continue
        cur_atr = atr[i]
        if cur_atr <= 0.5: continue

        sig = None
        # Bullish: M15 breaks above EMA20, strong body, H1 EMA spread positive, ATR ratio < 1.3
        if (c[i] > df["ema_20"].iloc[i] and c[i-1] <= df["ema_20"].iloc[i-1] and 
            df["norm_ret_1b"].iloc[i] > 0.4 and df["h1_norm_ema_spread_20_50"].iloc[i] > 0 and 
            df["atr_ratio"].iloc[i] < 1.3):
            sig = "BUY"
        # Bearish: M15 breaks below EMA20, strong body, H1 EMA spread negative, ATR ratio < 1.3
        elif (c[i] < df["ema_20"].iloc[i] and c[i-1] >= df["ema_20"].iloc[i-1] and 
              df["norm_ret_1b"].iloc[i] < -0.4 and df["h1_norm_ema_spread_20_50"].iloc[i] < 0 and 
              df["atr_ratio"].iloc[i] < 1.3):
            sig = "SELL"

        if sig is None: continue

        e_bar = i + 1
        sl_dist = 1.5 * cur_atr
        tp_dist = 2.0 * cur_atr
        p_open = o[e_bar]
        entry_p = p_open + SPREAD_VAL if sig == "BUY" else p_open
        sl_p = entry_p - sl_dist if sig == "BUY" else entry_p + sl_dist + SPREAD_VAL
        tp_p = entry_p + tp_dist if sig == "BUY" else entry_p - tp_dist + SPREAD_VAL

        exit_idx = None
        unscaled_r = 0.0

        for k in range(e_bar, min(e_bar + 16, N)):
            cur_h = h[k]; cur_l = l[k]
            if dows[k] == 4 and hours[k] >= 19:
                diff = (c[k] - entry_p) if sig == "BUY" else (entry_p - (c[k] + SPREAD_VAL))
                unscaled_r = diff / sl_dist; exit_idx = k; break
            if sig == "BUY":
                if cur_l <= sl_p: unscaled_r = -1.0; exit_idx = k; break
                elif cur_h >= tp_p: unscaled_r = 2.0 / 1.5; exit_idx = k; break
            else:
                if (cur_h + SPREAD_VAL) >= sl_p: unscaled_r = -1.0; exit_idx = k; break
                elif (cur_l + SPREAD_VAL) <= tp_p: unscaled_r = 2.0 / 1.5; exit_idx = k; break
        else:
            exit_idx = min(e_bar + 15, N - 1)
            diff = (c[exit_idx] - entry_p) if sig == "BUY" else (entry_p - (c[exit_idx] + SPREAD_VAL))
            unscaled_r = diff / sl_dist

        p1_trades.append({"is_oos": test_mask[e_bar], "net_r": unscaled_r})
        last_exit = exit_idx

    tdf1 = pd.DataFrame(p1_trades)
    oos1 = tdf1[tdf1["is_oos"]]
    wo1 = oos1[oos1["net_r"] > 0]["net_r"].sum()
    lo1 = abs(oos1[oos1["net_r"] <= 0]["net_r"].sum())
    pfo1 = wo1 / lo1 if lo1 > 0 else 99.0
    wro1 = (oos1["net_r"] > 0).mean() * 100.0
    print(f"Paradigm 1 12Y Trades: {len(tdf1):,d} (Net R: {tdf1['net_r'].sum():+.1f}, PF: {tdf1[tdf1['net_r']>0]['net_r'].sum()/abs(tdf1[tdf1['net_r']<=0]['net_r'].sum()):.2f}, WR: {(tdf1['net_r']>0).mean()*100:.1f}%)")
    print(f"Paradigm 1 OOS Trades: {len(oos1):,d} (~{len(oos1)/4.5:.0f}/year) | Net R: {oos1['net_r'].sum():+.1f} | OOS PF: {pfo1:.2f} | OOS WR: {wro1:.1f}%")

    # Step 4: Test Paradigm 2: MACHINE LEARNING DISCRIMINATOR on ALL 30k CANDIDATES
    print("\n" + "=" * 115)
    print("PARADIGM 2: MACHINE LEARNING DISCRIMINATOR (TARGETING 500-1000 TRADES/YEAR)")
    print("=" * 115)
    
    # Candidate pool: ANY bar in London/NY that has a clear momentum turn (norm_ret_1b != 0)
    cand_indices = []
    cand_sigs = []
    for i in range(100, N - 18):
        if not (7 <= hours[i] <= 18): continue
        if dows[i] == 6 or (dows[i] == 4 and hours[i] >= 19): continue
        if atr[i] <= 0.5: continue
        
        # Bull candidate: close > open and close > ema20
        if c[i] > o[i] and c[i] > df["ema_20"].iloc[i]:
            cand_indices.append(i)
            cand_sigs.append("BUY")
        elif c[i] < o[i] and c[i] < df["ema_20"].iloc[i]:
            cand_indices.append(i)
            cand_sigs.append("SELL")

    print(f"Total High-Frequency Momentum Candidates: {len(cand_indices):,d} ({sum(1 for idx in cand_indices if test_mask[idx]):,d} in OOS)")

    # Ground truth: Did this candidate achieve +2.0 ATR before -1.5 ATR?
    cand_y = []
    for i, sig in zip(cand_indices, cand_sigs):
        e_bar = i + 1
        cur_atr = atr[i]
        e_p = o[e_bar]
        sl_p = e_p - 1.5 * cur_atr if sig == "BUY" else e_p + 1.5 * cur_atr
        tp_p = e_p + 2.0 * cur_atr if sig == "BUY" else e_p - 2.0 * cur_atr
        
        hit = 0
        for k in range(e_bar, min(e_bar + 16, N)):
            if sig == "BUY":
                if l[k] <= sl_p: hit = 0; break
                if h[k] >= tp_p: hit = 1; break
            else:
                if h[k] >= sl_p: hit = 0; break
                if l[k] <= tp_p: hit = 1; break
        cand_y.append(hit)

    cand_y = np.array(cand_y)
    cand_idx_arr = np.array(cand_indices)
    tr_cand = train_mask[cand_idx_arr]
    te_cand = test_mask[cand_idx_arr]

    print(f"Candidate Base Win Rate: Train={cand_y[tr_cand].mean()*100:.1f}% | OOS={cand_y[te_cand].mean()*100:.1f}%")

    features = [
        "norm_ret_1b", "norm_ret_3b", "norm_ret_8b", "norm_dist_ema20", "norm_dist_ema50", "norm_dist_ema200",
        "norm_ema_spread_20_50", "norm_body", "norm_upper_wick", "norm_lower_wick", "close_loc",
        "atr_ratio", "bb_width_norm", "rsi_norm", "macd_norm",
        "h1_norm_ret_1b", "h1_norm_ret_4b", "h1_norm_dist_ema20", "h1_norm_ema_spread_20_50", "h1_rsi_norm",
        "h4_norm_ret_1b", "h4_norm_dist_ema50", "h4_norm_ema_spread_20_50", "h4_rsi_norm",
        "d1_norm_dist_ema50", "d1_norm_dist_ema200", "d1_norm_ema_spread_20_50", "d1_rsi_norm",
        "hour", "dayofweek"
    ]

    X_cand = df.loc[cand_idx_arr, features].fillna(0).values

    print("\nTraining LightGBM High-Capacity Discriminator...")
    clf_hf = lgb.LGBMClassifier(
        n_estimators=150, max_depth=4, learning_rate=0.03, num_leaves=12,
        subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=-1
    )
    clf_hf.fit(X_cand[tr_cand], cand_y[tr_cand])
    p_tr_hf = clf_hf.predict_proba(X_cand[tr_cand])[:, 1]
    p_te_hf = clf_hf.predict_proba(X_cand[te_cand])[:, 1]
    p_full_hf = clf_hf.predict_proba(X_cand)[:, 1]

    print(f"Discriminator AUC: Train={roc_auc_score(cand_y[tr_cand], p_tr_hf):.4f} | Blind OOS={roc_auc_score(cand_y[te_cand], p_te_hf):.4f}")

    # Evaluate across probability thresholds to see trade counts and profit factors
    print("\n" + "=" * 125)
    print("BACKTESTING HIGH-FREQUENCY ML DISCRIMINATOR ON 2022-2026 BLIND OOS")
    print("=" * 125)
    print(f"{'ML Probability Cutoff':<25} | {'OOS Trds':<9} | {'Trds/Year':<11} | {'OOS Net R':<10} | {'OOS PF':<7} | {'OOS WR':<7} | {'12Y Trds':<9} | {'12Y Net R':<10} | {'12Y PF'}")
    print("-" * 125)

    for p_cut in [0.42, 0.44, 0.46, 0.48, 0.50, 0.52, 0.54, 0.56]:
        trades = []
        last_exit = -1
        for (i, sig), p_val in zip(zip(cand_indices, cand_sigs), p_full_hf):
            if p_val < p_cut: continue
            if i <= last_exit: continue

            e_bar = i + 1
            cur_atr = atr[i]
            sl_dist = 1.5 * cur_atr
            tp_dist = 2.0 * cur_atr
            p_open = o[e_bar]
            entry_p = p_open + SPREAD_VAL if sig == "BUY" else p_open
            sl_p = entry_p - sl_dist if sig == "BUY" else entry_p + sl_dist + SPREAD_VAL
            tp_p = entry_p + tp_dist if sig == "BUY" else entry_p - tp_dist + SPREAD_VAL

            exit_idx = None
            unscaled_r = 0.0

            for k in range(e_bar, min(e_bar + 16, N)):
                cur_h = h[k]; cur_l = l[k]
                if dows[k] == 4 and hours[k] >= 19:
                    diff = (c[k] - entry_p) if sig == "BUY" else (entry_p - (c[k] + SPREAD_VAL))
                    unscaled_r = diff / sl_dist; exit_idx = k; break
                if sig == "BUY":
                    if cur_l <= sl_p: unscaled_r = -1.0; exit_idx = k; break
                    elif cur_h >= tp_p: unscaled_r = 2.0 / 1.5; exit_idx = k; break
                else:
                    if (cur_h + SPREAD_VAL) >= sl_p: unscaled_r = -1.0; exit_idx = k; break
                    elif (cur_l + SPREAD_VAL) <= tp_p: unscaled_r = 2.0 / 1.5; exit_idx = k; break
            else:
                exit_idx = min(e_bar + 15, N - 1)
                diff = (c[exit_idx] - entry_p) if sig == "BUY" else (entry_p - (c[exit_idx] + SPREAD_VAL))
                unscaled_r = diff / sl_dist

            trades.append({"is_oos": test_mask[e_bar], "net_r": unscaled_r})
            last_exit = exit_idx

        tdf = pd.DataFrame(trades)
        if len(tdf) > 0:
            oos = tdf[tdf["is_oos"]]
            wo = oos[oos["net_r"] > 0]["net_r"].sum() if len(oos) > 0 else 0
            lo = abs(oos[oos["net_r"] <= 0]["net_r"].sum()) if len(oos) > 0 else 1
            wro = (oos["net_r"] > 0).mean() * 100.0 if len(oos) > 0 else 0
            pfo = wo / lo if lo > 0 else 99.0
            net_o = oos["net_r"].sum() if len(oos) > 0 else 0

            w12 = tdf[tdf["net_r"] > 0]["net_r"].sum()
            l12 = abs(tdf[tdf["net_r"] <= 0]["net_r"].sum())
            wr12 = (tdf["net_r"] > 0).mean() * 100.0
            pf12 = w12 / l12 if l12 > 0 else 99.0
            net_12 = tdf["net_r"].sum()
            
            print(f"Prob >= {p_cut:<17.2f} | {len(oos):<9d} | {len(oos)/4.5:<11.0f} | {net_o:<+10.1f} | {pfo:<7.2f} | {wro:<6.1f}% | {len(tdf):<9d} | {net_12:<+10.1f} | {pf12:<7.2f}")

if __name__ == "__main__":
    run_lab()
