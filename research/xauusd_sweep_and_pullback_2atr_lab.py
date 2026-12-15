"""
XAU/USD Liquidity Sweep & Trend Pullback 2-ATR Laboratory (2014-2026)
====================================================================
Tests why Gold 3-ATR moves originate from Liquidity Sweeps and Pullback Turns
rather than chasing raw breakouts.

Investigates:
1. Setup 1: Liquidity Sweep Rejection (Turtle Soup / Stop Run)
   - Price breaches 16-bar High/Low but closes inside with rejection wick (False Breakout).
2. Setup 2: Dynamic EMA20 Trend Pullback
   - Price pulls back to EMA20 within strong H1/H4 trend and bounces.
3. Setup 3: Multi-Timeframe State Transitions (The 8 Elite Sniper Discoveries)

Applies LightGBM gating on 2014-2021 Train, evaluates on 2022-2026 Blind OOS.
Target: 2.0x ATR TP vs 1.5x ATR SL (16-bar max hold).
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
    print("XAU/USD LIQUIDITY SWEEP & TREND PULLBACK 2-ATR MACHINE LEARNING LAB")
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

    # Rolling 16-bar highs and lows (strictly prior bars, shift 1)
    h_s = pd.Series(h)
    l_s = pd.Series(l)
    prev_h16 = h_s.shift(1).rolling(16).max().values
    prev_l16 = l_s.shift(1).rolling(16).min().values

    # 1. SETUP 1: LIQUIDITY SWEEP & REJECTION (TURTLE SOUP)
    # Price tests above 16-bar high, but closes below it with upper wick >= 0.3 ATR
    # Price tests below 16-bar low, but closes above it with lower wick >= 0.3 ATR
    sweep_setups = []
    for i in range(50, N - 20):
        if not (7 <= hours[i] <= 17): continue
        if dows[i] == 6 or (dows[i] == 4 and hours[i] >= 19): continue
        if atr[i] <= 0.5: continue

        # Bull trap (Sell signal): High breached 16-bar high, but close closed back inside
        if h[i] > prev_h16[i] and c[i] < prev_h16[i] and df["norm_upper_wick"].iloc[i] >= 0.3 and df["close_loc"].iloc[i] <= 0.45:
            sweep_setups.append((i, "SELL", "SWEEP_BEAR"))
        # Bear trap (Buy signal): Low breached 16-bar low, but close closed back inside
        elif l[i] < prev_l16[i] and c[i] > prev_l16[i] and df["norm_lower_wick"].iloc[i] >= 0.3 and df["close_loc"].iloc[i] >= 0.55:
            sweep_setups.append((i, "BUY", "SWEEP_BULL"))

    print(f"Total Liquidity Sweep Setups: {len(sweep_setups)} ({sum(1 for idx, _, _ in sweep_setups if test_mask[idx])} in OOS)")

    # 2. SETUP 2: DYNAMIC EMA20 TREND PULLBACK
    # H1 and D1 trending, M15 touches/approaches EMA20 and closes away
    pullback_setups = []
    dist_ema20 = df["norm_dist_ema20"].values
    d1_spread = df["d1_norm_ema_spread_20_50"].values
    h1_spread = df["h1_norm_ema_spread_20_50"].values

    for i in range(50, N - 20):
        if not (7 <= hours[i] <= 17): continue
        if dows[i] == 6 or (dows[i] == 4 and hours[i] >= 19): continue
        if atr[i] <= 0.5: continue

        # Bullish Pullback: D1 > 0, H1 > 0, low touched near EMA20 (|dist| < 0.4 ATR), close > open
        if d1_spread[i] > 0 and h1_spread[i] > 0:
            if abs(dist_ema20[i]) <= 0.5 and c[i] > o[i] and df["norm_lower_wick"].iloc[i] >= 0.2:
                pullback_setups.append((i, "BUY", "PULLBACK_BULL"))

        # Bearish Pullback: D1 < 0, H1 < 0, high touched near EMA20 (|dist| < 0.4 ATR), close < open
        elif d1_spread[i] < 0 and h1_spread[i] < 0:
            if abs(dist_ema20[i]) <= 0.5 and c[i] < o[i] and df["norm_upper_wick"].iloc[i] >= 0.2:
                pullback_setups.append((i, "SELL", "PULLBACK_BEAR"))

    print(f"Total Trend Pullback Setups: {len(pullback_setups)} ({sum(1 for idx, _, _ in pullback_setups if test_mask[idx])} in OOS)")

    # 3. SETUP 3: 8 ELITE SNIPER TRANSITIONS
    elite_map = {
        "BEAR_BULL_BEAR -> BEAR_BULL_BULL": "SELL",
        "BEAR_BEAR_BULL -> BEAR_BULL_BULL": "SELL",
        "BEAR_BULL_BEAR -> BEAR_BEAR_BEAR": "SELL",
        "BULL_BULL_BEAR -> BULL_BULL_BULL": "BUY",
        "BEAR_BEAR_BULL -> BEAR_BEAR_BEAR": "SELL",
        "BULL_BULL_BULL -> BULL_BULL_BEAR": "SELL",
        "BULL_BULL_BEAR -> BULL_BEAR_BEAR": "BUY",
        "BEAR_BEAR_BEAR -> BEAR_BEAR_BULL": "SELL"
    }

    df["d1_bull"] = df["d1_norm_ema_spread_20_50"] > 0
    df["h4_bull"] = df["h4_norm_ema_spread_20_50"] > 0
    df["h1_bull"] = df["h1_norm_ema_spread_20_50"] > 0
    df["state_3tier"] = (
        np.where(df["d1_bull"], "BULL", "BEAR") + "_" +
        np.where(df["h4_bull"], "BULL", "BEAR") + "_" +
        np.where(df["h1_bull"], "BULL", "BEAR")
    )
    df["prev_state_3tier"] = df["state_3tier"].shift(1)
    st_arr = df["state_3tier"].values
    pst_arr = df["prev_state_3tier"].values

    sniper_setups = []
    for i in range(50, N - 20):
        if not (7 <= hours[i] <= 17): continue
        if dows[i] == 6 or (dows[i] == 4 and hours[i] >= 19): continue
        t_key = f"{pst_arr[i]} -> {st_arr[i]}"
        if t_key in elite_map:
            sniper_setups.append((i, elite_map[t_key], "SNIPER_TRANSITION"))

    print(f"Total Elite Sniper Setups: {len(sniper_setups)} ({sum(1 for idx, _, _ in sniper_setups if test_mask[idx])} in OOS)")

    # -------------------------------------------------------------
    # Train Machine Learning Models on Each Setup Class
    # -------------------------------------------------------------
    feature_pool = [
        "norm_ret_1b", "norm_ret_3b", "norm_ret_8b", "norm_dist_ema20", "norm_dist_ema50", "norm_dist_ema200",
        "norm_ema_spread_20_50", "close_loc", "norm_body", "norm_upper_wick", "norm_lower_wick",
        "atr_ratio", "bb_width_norm", "rsi_norm", "macd_norm",
        "h1_norm_ret_1b", "h1_norm_ret_4b", "h1_norm_dist_ema20", "h1_norm_ema_spread_20_50", "h1_rsi_norm", "h1_close_loc",
        "h4_norm_ret_1b", "h4_norm_ret_4b", "h4_norm_dist_ema50", "h4_norm_ema_spread_20_50", "h4_rsi_norm",
        "d1_norm_dist_ema50", "d1_norm_dist_ema200", "d1_norm_ema_spread_20_50", "d1_rsi_norm"
    ]

    all_setups = [
        ("Setup 1: Liquidity Sweep Reversal", sweep_setups),
        ("Setup 2: Dynamic EMA20 Trend Pullback", pullback_setups),
        ("Setup 3: Elite Sniper Transitions", sniper_setups)
    ]

    print("\n" + "=" * 125)
    print("BACKTESTING 2-ATR TARGET (TP=2.0x ATR, SL=1.5x ATR, 16-BAR HORIZON) WITH ML GATING")
    print("=" * 125)
    print(f"{'Setup Strategy':<38} | {'Gate Mode':<14} | {'OOS Trds':<9} | {'OOS Net R':<10} | {'OOS PF':<7} | {'OOS WR':<7} | {'12Y Trds':<9} | {'12Y Net R':<10} | {'12Y PF'}")
    print("-" * 125)

    for setup_name, setups in all_setups:
        # 1. Compute ground truth target for this setup: Does it hit 2.0 TP before 1.5 SL within 16 bars?
        y_setup = []
        indices = []
        for i, sig, _ in setups:
            e_bar = i + 1
            cur_atr = atr[i]
            entry_p = o[e_bar] + SPREAD_VAL if sig == "BUY" else o[e_bar]
            sl_p = entry_p - 1.5 * cur_atr if sig == "BUY" else entry_p + 1.5 * cur_atr + SPREAD_VAL
            tp_p = entry_p + 2.0 * cur_atr if sig == "BUY" else entry_p - 2.0 * cur_atr + SPREAD_VAL

            hit_tp = 0
            for k in range(e_bar, min(e_bar + 16, N)):
                if sig == "BUY":
                    if l[k] <= sl_p: hit_tp = 0; break
                    if h[k] >= tp_p: hit_tp = 1; break
                else:
                    if (h[k] + SPREAD_VAL) >= sl_p: hit_tp = 0; break
                    if (l[k] + SPREAD_VAL) <= tp_p: hit_tp = 1; break
            
            y_setup.append(hit_tp)
            indices.append(i)

        y_arr = np.array(y_setup)
        idx_arr = np.array(indices)
        setup_train = train_mask[idx_arr]
        setup_test = test_mask[idx_arr]

        # Raw Ungated Performance
        def evaluate_trades(sel_indices, p_signals):
            trades = []
            last_exit = -1
            for (i, sig, _), is_sel in zip(setups, sel_indices):
                if not is_sel: continue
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
            if len(tdf) == 0: return 0, 0.0, 0.0, 0.0, 0, 0.0, 0.0, 0.0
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
            return len(oos), net_o, pfo, wro, len(tdf), net_12, pf12, wr12

        # 1. Raw Ungated
        no_g, neto_g, pfo_g, wro_g, n12_g, net12_g, pf12_g, wr12_g = evaluate_trades([True]*len(setups), None)
        print(f"{setup_name:<38} | {'Raw Ungated':<14} | {no_g:<9d} | {neto_g:<+10.1f} | {pfo_g:<7.2f} | {wro_g:<6.1f}% | {n12_g:<9d} | {net12_g:<+10.1f} | {pf12_g:<7.2f}")

        # 2. Train LightGBM model to predict 2-ATR success
        X_setup = df.loc[idx_arr, feature_pool].fillna(0).values
        clf = lgb.LGBMClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.03, num_leaves=8,
            subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=-1
        )
        clf.fit(X_setup[setup_train], y_arr[setup_train])
        p_setup = clf.predict_proba(X_setup)[:, 1]

        # Top 40% Confidence Gate
        thresh_p60 = np.percentile(p_setup[setup_train], 60)
        sel_p60 = p_setup >= thresh_p60
        no_m, neto_m, pfo_m, wro_m, n12_m, net12_m, pf12_m, wr12_m = evaluate_trades(sel_p60, p_setup)
        print(f"{setup_name:<38} | {'ML Gate (Top40%)':<14} | {no_m:<9d} | {neto_m:<+10.1f} | {pfo_m:<7.2f} | {wro_m:<6.1f}% | {n12_m:<9d} | {net12_m:<+10.1f} | {pf12_m:<7.2f}")

        # Top 20% Confidence Gate
        thresh_p80 = np.percentile(p_setup[setup_train], 80)
        sel_p80 = p_setup >= thresh_p80
        no_h, neto_h, pfo_h, wro_h, n12_h, net12_h, pf12_h, wr12_h = evaluate_trades(sel_p80, p_setup)
        print(f"{setup_name:<38} | {'ML Gate (Top20%)':<14} | {no_h:<9d} | {neto_h:<+10.1f} | {pfo_h:<7.2f} | {wro_h:<6.1f}% | {n12_h:<9d} | {net12_h:<+10.1f} | {pf12_h:<7.2f}")

if __name__ == "__main__":
    run_lab()
