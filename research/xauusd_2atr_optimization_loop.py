"""
XAU/USD 2-ATR Capture Iterative Optimization Loop
=================================================
Investigates 3 distinct archetypes to capture 2 ATR out of 3 ATR expansions:
1. Archetype A: The Volatility Squeeze Breakout (Compression -> Range Expansion)
2. Archetype B: Session Liquidity Ignition (Asian Range Breakout at London / NY Core)
3. Archetype C: Multi-Timeframe Trend Continuation (H4/D1 Trend + M15 Pullback Ignition)

For each archetype:
- Screen features
- Train LightGBM gating models (2014-2021 Train, 2022-2026 Blind OOS)
- Evaluate Net Alpha (R), Win Rate %, Profit Factor, and Trade Count
"""

from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPREAD_VAL = 0.25 # 2.5 pips fixed spread on Gold

def run_loop():
    print("=" * 115)
    print("XAU/USD 2-ATR CAPTURE ITERATIVE OPTIMIZATION LOOP")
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

    # Pre-calculate rolling ranges
    h_s = pd.Series(h)
    l_s = pd.Series(l)
    atr_s = pd.Series(atr)
    
    # 8-bar and 16-bar range normalized by ATR
    range_8b = (h_s.rolling(8).max() - l_s.rolling(8).min()) / (atr_s + 1e-6)
    range_16b = (h_s.rolling(16).max() - l_s.rolling(16).min()) / (atr_s + 1e-6)
    
    # Prior 8-bar high/low (strictly shift 1 to avoid lookahead)
    prev_h8 = h_s.shift(1).rolling(8).max().values
    prev_l8 = l_s.shift(1).rolling(8).min().values

    # -------------------------------------------------------------
    # ARCHETYPE A: VOLATILITY SQUEEZE BREAKOUT
    # Compression: Prior range_8b <= 2.5x ATR, then Bar Close breaks out
    # -------------------------------------------------------------
    print("\n--- ARCHETYPE A: VOLATILITY SQUEEZE BREAKOUT ---")
    squeeze_cand = []
    for i in range(50, N - 20):
        # Time filter: London & NY (07:00 to 17:00 UTC)
        if not (7 <= hours[i] <= 17): continue
        if dows[i] == 6 or (dows[i] == 4 and hours[i] >= 19): continue
        if atr[i] <= 0.5: continue

        # Squeeze condition: 8 bars had low total range (< 2.5 ATR)
        if range_8b.iloc[i-1] > 2.5: continue
        
        # Breakout condition on bar i
        if c[i] > prev_h8[i] and c[i] > o[i]:
            squeeze_cand.append((i, "BUY"))
        elif c[i] < prev_l8[i] and c[i] < o[i]:
            squeeze_cand.append((i, "SELL"))

    print(f"Total Squeeze Breakout Setups: {len(squeeze_cand)} ({sum(1 for idx, _ in squeeze_cand if test_mask[idx])} in OOS)")

    # -------------------------------------------------------------
    # ARCHETYPE B: ASIAN RANGE LIQUIDITY IGNITION (07:00 - 10:00 UTC)
    # Asian Session (00:00 - 06:45 UTC) High/Low Breakout at London Open
    # -------------------------------------------------------------
    print("\n--- ARCHETYPE B: ASIAN SESSION BREAKOUT AT LONDON OPEN ---")
    df["date"] = df["time"].dt.date
    # Compute Asian High and Low for each day (00:00 to 06:45 UTC)
    asian_mask = (hours >= 0) & (hours < 7)
    asian_h = df[asian_mask].groupby("date")["high"].max().to_dict()
    asian_l = df[asian_mask].groupby("date")["low"].min().to_dict()

    asian_cand = []
    dates = df["date"].values

    for i in range(50, N - 20):
        hr = hours[i]
        # London open window: 07:00 to 10:00 UTC
        if not (7 <= hr <= 10): continue
        dt = dates[i]
        if dt not in asian_h or dt not in asian_l: continue
        ah = asian_h[dt]; al = asian_l[dt]
        cur_atr = atr[i]
        if cur_atr <= 0.5: continue

        # Breakout of Asian High
        if c[i] > ah and c[i-1] <= ah and c[i] > o[i]:
            asian_cand.append((i, "BUY"))
        elif c[i] < al and c[i-1] >= al and c[i] < o[i]:
            asian_cand.append((i, "SELL"))

    print(f"Total Asian Breakout Setups: {len(asian_cand)} ({sum(1 for idx, _ in asian_cand if test_mask[idx])} in OOS)")

    # -------------------------------------------------------------
    # ARCHETYPE C: HTF TREND CONTINUATION IMPULSE (H4 + D1 Alignment)
    # H4 and D1 EMAs aligned + M15 Momentum Turn
    # -------------------------------------------------------------
    print("\n--- ARCHETYPE C: MULTI-TIMEFRAME TREND CONTINUATION ---")
    htf_cand = []
    for i in range(50, N - 20):
        if not (7 <= hours[i] <= 17): continue
        if dows[i] == 6 or (dows[i] == 4 and hours[i] >= 19): continue
        if atr[i] <= 0.5: continue

        # MTF Trend: H4 and D1 EMA spreads aligned
        h4_spread = df["h4_norm_ema_spread_20_50"].iloc[i]
        d1_spread = df["d1_norm_ema_spread_20_50"].iloc[i]
        m15_spread = df["norm_ema_spread_20_50"].iloc[i]

        # Bullish: D1 > 0, H4 > 0, and M15 turning positive after pullback
        if d1_spread > 0.5 and h4_spread > 0.5 and df["norm_dist_ema20"].iloc[i] > 0 and df["norm_ret_1b"].iloc[i] > 0.5:
            htf_cand.append((i, "BUY"))
        elif d1_spread < -0.5 and h4_spread < -0.5 and df["norm_dist_ema20"].iloc[i] < 0 and df["norm_ret_1b"].iloc[i] < -0.5:
            htf_cand.append((i, "SELL"))

    print(f"Total MTF Trend Continuation Setups: {len(htf_cand)} ({sum(1 for idx, _ in htf_cand if test_mask[idx])} in OOS)")

    # -------------------------------------------------------------
    # Evaluate All Archetypes on 2.0 ATR Target (with 1.5x SL, 16 bars)
    # -------------------------------------------------------------
    print("\n" + "=" * 115)
    print("BACKTESTING ARCHETYPES ON 2.0x ATR TARGET (1.5x SL, 16-BAR HORIZON)")
    print("=" * 115)
    print(f"{'Archetype':<35} | {'12Y Trds':<9} | {'12Y Net R':<10} | {'12Y PF':<7} | {'12Y WR':<7} | {'OOS Trds':<9} | {'OOS Net R':<10} | {'OOS PF':<7} | {'OOS WR'}")
    print("-" * 115)

    archetypes = [
        ("Archetype A (Squeeze Breakout)", squeeze_cand),
        ("Archetype B (Asian Breakout)", asian_cand),
        ("Archetype C (MTF Trend Impulse)", htf_cand)
    ]

    for name, cand_list in archetypes:
        trades = []
        last_exit = -1

        for i, sig in cand_list:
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

            trades.append({
                "time": df["time"].iloc[e_bar],
                "net_r": unscaled_r,
                "is_oos": test_mask[e_bar]
            })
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
            
            print(f"{name:<35} | {len(tdf):<9d} | {net_12:<+10.1f} | {pf12:<7.2f} | {wr12:<6.1f}% | {len(oos):<9d} | {net_o:<+10.1f} | {pfo:<7.2f} | {wro:<6.1f}%")
        else:
            print(f"{name:<35} | 0 trades")

if __name__ == "__main__":
    run_loop()
