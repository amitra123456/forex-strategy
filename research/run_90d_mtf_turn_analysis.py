"""
Comprehensive Analysis of the New Window-Only (90d Decay Model) Trades:
Overlaying D1 / H4 / H1 / M15 Multi-Timeframe Alignment & M15 Direction Turn Trigger.
====================================================================================
Analyzes:
1. The exact 84 trades (57.1% Win Rate, 48 Wins vs 36 Losses) produced by the 90d Window model.
2. The D1, H4, H1, and M15 structural & ML state distribution for WINS vs LOSSES.
3. What happened on the 36 losing trades (43% loss rate) from an MTF pullback & M15 turn perspective.
4. The exact impact of enforcing:
   a) M15 candle turning in the direction of the trade (Candle color flip: Red -> Green for BUY, Green -> Red for SELL).
   b) M15 candle crossing the 20 EMA in the trade direction (Structural EMA turn).
   c) D1/H4/H1 Pullback Alignment (Classic: Bull-Bull-Bear -> Bull Turn; Deep Value: Bull-Bear-Bear -> Bull Turn).
5. Comprehensive metrics: Trades, Win Rate, Profit Factor, Net R, Net Pips, Max Drawdown.
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
data_path = PROJECT_ROOT / "data" / "processed" / "usdcad_model_ready_features.parquet"
df = pd.read_parquet(data_path)

m1_bundle = joblib.load(PROJECT_ROOT / "models" / "live" / "USDCAD_M1.joblib")
m3_bundle = joblib.load(PROJECT_ROOT / "models" / "live" / "USDCAD_M3.joblib")

clf_m1 = m1_bundle["model"]
m1_features = m1_bundle["feature_cols"]
clf_m3 = m3_bundle["model"]
m3_features = m3_bundle["feature_cols"]

# Trading window strictly: Hours 12, 13, 15, 16, 17 (New York Trading Windows)
window_mask = df["hour"].isin([12, 13, 15, 16, 17]) & (~df["is_blackout"]) & (~df["is_ny_deadzone_18utc"])
test_df = df[(df["split_set"] == "TEST_30") & window_mask].copy().reset_index(drop=True)

# Generate M1 probabilities
p_m1 = clf_m1.predict_proba(test_df[m1_features].values)[:, 1]
test_df["p_m1"] = p_m1
test_df["m1_direction"] = np.where(p_m1 >= 0.50, 1, -1)
test_df["oil_tailwind"] = test_df["m1_direction"] * (-test_df["wti_ret_16b"])
test_df["gold_tailwind"] = test_df["m1_direction"] * (-test_df["gold_ret_16b"])
test_df["rate_spread_tailwind"] = test_df["m1_direction"] * test_df["us_ca_2y_chg_4b"]
test_df["usd_leg_tailwind"] = test_df["m1_direction"] * test_df["usd_ex_cad_ret_4b"]
test_df["driver_concordance"] = test_df["m1_direction"] * test_df["cad_vs_usd_driver"]
test_df["anti_chase_dist_ema20"] = -test_df["m1_direction"] * test_df["dist_m15_ema20_atr"]
test_df["anti_chase_dist_ema50"] = -test_df["m1_direction"] * test_df["dist_m15_ema50_atr"]

# Generate M3 probabilities
p_m3 = clf_m3.predict_proba(test_df[m3_features].values)[:, 1]
test_df["p_m3"] = p_m3

# MTF states (ML TrendNets & Structural EMAs)
d1_bull_ml = (test_df["p_d1"] >= 0.50).values
h4_bull_ml = (test_df["p_h4"] >= 0.50).values
h1_bull_ml = (test_df["p_h1"] >= 0.50).values

d1_bull_st = (test_df["close"] > test_df["d1_ema50"]).values
h4_bull_st = (test_df["close"] > test_df["h4_ema50"]).values
h1_bull_st = (test_df["close"] > test_df["h1_ema50"]).values

# M15 Turns
prev_c = test_df["close"].shift(1).values
cur_c = test_df["close"].values
prev_o = test_df["open"].shift(1).values
cur_o = test_df["open"].values
prev_ema20 = test_df["m15_ema20"].shift(1).values
cur_ema20 = test_df["m15_ema20"].values

# 1. EMA 20 Cross Turn
ema20_turn_l = (prev_c <= prev_ema20) & (cur_c > cur_ema20)
ema20_turn_s = (prev_c >= prev_ema20) & (cur_c < cur_ema20)

# 2. Candle Color Direction Turn: Current candle turns green for long, red for short
candle_turn_l = (cur_c > cur_o) & (prev_c <= prev_o)  # Red to Green candle turn
candle_turn_s = (cur_c < cur_o) & (prev_c >= prev_o)  # Green to Red candle turn

# 3. Simple Candle Color in Direction of Trade
candle_green = (cur_c > cur_o)
candle_red = (cur_c < cur_o)

# Base 90d window model signal triggers
sl_mult = 2.0
tp_mult = 2.8
max_hold_bars = 16
long_thr = 0.54
short_thr = 0.46
m3_thr = 0.48
min_short_oil_tw = 0.001

raw_longs = (p_m1 >= long_thr) & (p_m3 >= m3_thr) & (test_df["oil_tailwind"] >= 0.0) & (test_df["p_h4"] >= 0.50) & (test_df["p_d1"] >= 0.50)
raw_shorts = (p_m1 <= short_thr) & (p_m3 >= m3_thr) & (test_df["oil_tailwind"] >= min_short_oil_tw) & (test_df["p_h4"] <= 0.50) & (test_df["p_d1"] <= 0.50)

n = len(test_df)
signals = np.zeros(n, dtype=int)
signals[raw_longs] = 1
signals[raw_shorts] = -1

opens = test_df["open"].values
highs = test_df["high"].values
lows = test_df["low"].values
closes = test_df["close"].values
atrs = test_df["atr_15"].values
times = pd.to_datetime(test_df["time"], utc=True)

PIP_MULT = 10000.0
SPREAD_VAL = 1.2 / PIP_MULT

all_trades = []
i = 0
while i < n - max_hold_bars - 2:
    sig = signals[i]
    if sig == 0:
        i += 1
        continue
    side = sig
    e_bar = i + 1
    p_open = opens[e_bar]
    cur_atr = atrs[i] if (atrs[i] > 0 and not np.isnan(atrs[i])) else 0.00078
    sl_dist = sl_mult * cur_atr
    tp_dist = tp_mult * cur_atr
    sl_pips = sl_dist * PIP_MULT

    if side == 1:
        entry_p = p_open + SPREAD_VAL
        sl_p = entry_p - sl_dist
        tp_p = entry_p + tp_dist
    else:
        entry_p = p_open
        sl_p = entry_p + sl_dist + SPREAD_VAL
        tp_p = entry_p - tp_dist + SPREAD_VAL

    pnl_r = 0.0
    exit_bar = e_bar + max_hold_bars
    exit_reason = "MAX_HOLD"
    mfe_r = 0.0
    mae_r = 0.0

    for b in range(e_bar, min(e_bar + max_hold_bars, n)):
        cur_h = highs[b]
        cur_l = lows[b]
        if side == 1:
            cur_mfe = (cur_h - entry_p) / sl_dist
            cur_mae = (entry_p - cur_l) / sl_dist
        else:
            cur_mfe = (entry_p - (cur_l + SPREAD_VAL)) / sl_dist
            cur_mae = ((cur_h + SPREAD_VAL) - entry_p) / sl_dist
        mfe_r = max(mfe_r, cur_mfe)
        mae_r = max(mae_r, cur_mae)

        if side == 1:
            if cur_l <= sl_p:
                pnl_r = -1.0
                exit_bar = b
                exit_reason = "SL"
                break
            elif cur_h >= tp_p:
                pnl_r = tp_mult / sl_mult
                exit_bar = b
                exit_reason = "TP"
                break
        else:
            if (cur_h + SPREAD_VAL) >= sl_p:
                pnl_r = -1.0
                exit_bar = b
                exit_reason = "SL"
                break
            elif (cur_l + SPREAD_VAL) <= tp_p:
                pnl_r = tp_mult / sl_mult
                exit_bar = b
                exit_reason = "TP"
                break
    else:
        final_c = closes[exit_bar - 1]
        diff = (final_c - entry_p) if side == 1 else (entry_p - (final_c + SPREAD_VAL))
        pnl_r = diff / sl_dist

    # Record MTF status at signal bar i
    d1_dir = "Bull" if d1_bull_ml[i] else "Bear"
    h4_dir = "Bull" if h4_bull_ml[i] else "Bear"
    h1_dir = "Bull" if h1_bull_ml[i] else "Bear"

    d1_st_dir = "Bull" if d1_bull_st[i] else "Bear"
    h4_st_dir = "Bull" if h4_bull_st[i] else "Bear"
    h1_st_dir = "Bull" if h1_bull_st[i] else "Bear"

    is_turn_ema20 = bool(ema20_turn_l[i] if side == 1 else ema20_turn_s[i])
    is_candle_flip = bool(candle_turn_l[i] if side == 1 else candle_turn_s[i])
    is_candle_in_dir = bool(candle_green[i] if side == 1 else candle_red[i])

    all_trades.append({
        "signal_bar": i,
        "entry_bar": e_bar,
        "entry_time": str(times.iloc[e_bar]),
        "hour": times.iloc[e_bar].hour,
        "day": times.iloc[e_bar].day_name(),
        "side": "BUY" if side == 1 else "SELL",
        "win": 1 if pnl_r > 0 else 0,
        "net_r": round(pnl_r, 2),
        "pips": round(pnl_r * sl_pips, 1),
        "exit_reason": exit_reason,
        "bars_held": exit_bar - e_bar,
        "mfe_r": round(mfe_r, 2),
        "mae_r": round(mae_r, 2),
        "d1_ml": d1_dir,
        "h4_ml": h4_dir,
        "h1_ml": h1_dir,
        "mtf_seq_ml": f"{d1_dir}-{h4_dir}-{h1_dir}",
        "d1_st": d1_st_dir,
        "h4_st": h4_st_dir,
        "h1_st": h1_st_dir,
        "mtf_seq_st": f"{d1_st_dir}-{h4_st_dir}-{h1_st_dir}",
        "ema20_turn": is_turn_ema20,
        "candle_flip": is_candle_flip,
        "candle_in_dir": is_candle_in_dir,
        "dist_ema20_atr": round(test_df["dist_m15_ema20_atr"].iloc[i], 2),
        "dist_ema50_atr": round(test_df["dist_m15_ema50_atr"].iloc[i], 2),
        "p_m1": round(p_m1[i], 3),
        "p_m3": round(p_m3[i], 3),
        "oil_tw": round(test_df["oil_tailwind"].iloc[i], 4)
    })
    i = exit_bar + 1

tdf = pd.DataFrame(all_trades)
tdf.to_csv(PROJECT_ROOT / "research" / "exact_84_trades_90d_decay.csv", index=False)

wins_df = tdf[tdf["win"] == 1]
losses_df = tdf[tdf["win"] == 0]

print("=" * 90)
print(f"EXACT 90-DAY WINDOW-ONLY MODEL BENCHMARK (TOTAL TRADES: {len(tdf)})")
print(f"Wins: {len(wins_df)} ({len(wins_df)/len(tdf)*100:.1f}%) | Losses: {len(losses_df)} ({len(losses_df)/len(tdf)*100:.1f}%)")
w_r = wins_df["net_r"].sum()
l_r = abs(losses_df["net_r"].sum())
print(f"Profit Factor: {w_r/l_r:.2f} | Net Return: {tdf['net_r'].sum():+.2f} R | Net Pips: {tdf['pips'].sum():+.1f} pips")
print("=" * 90)

print("\n--- 1. MTF SEQUENCE BREAKDOWN: WINS VS LOSSES ---")
print("ML MTF Sequence [D1-H4-H1]:")
seq_grp = tdf.groupby(["mtf_seq_ml", "side"]).agg(
    total=("win", "count"),
    wins=("win", "sum"),
    net_r=("net_r", "sum"),
    pips=("pips", "sum")
).reset_index()
seq_grp["losses"] = seq_grp["total"] - seq_grp["wins"]
seq_grp["win_rate"] = (seq_grp["wins"] / seq_grp["total"] * 100).round(1)
print(seq_grp.to_string(index=False))

print("\nStructural EMA MTF Sequence [D1-H4-H1]:")
seq_grp_st = tdf.groupby(["mtf_seq_st", "side"]).agg(
    total=("win", "count"),
    wins=("win", "sum"),
    net_r=("net_r", "sum"),
    pips=("pips", "sum")
).reset_index()
seq_grp_st["losses"] = seq_grp_st["total"] - seq_grp_st["wins"]
seq_grp_st["win_rate"] = (seq_grp_st["wins"] / seq_grp_st["total"] * 100).round(1)
print(seq_grp_st.to_string(index=False))

print("\n--- 2. M15 CANDLE & TURN TRIGGER ANALYSIS ---")
print("A. M15 Candle in Direction of Trade (Candle is Green for BUY / Red for SELL):")
in_dir_grp = tdf.groupby("candle_in_dir").agg(
    total=("win", "count"),
    wins=("win", "sum"),
    net_r=("net_r", "sum"),
    pips=("pips", "sum")
).reset_index()
in_dir_grp["losses"] = in_dir_grp["total"] - in_dir_grp["wins"]
in_dir_grp["win_rate"] = (in_dir_grp["wins"] / in_dir_grp["total"] * 100).round(1)
print(in_dir_grp.to_string(index=False))

print("\nB. M15 Candle Color Flip (Prior candle opposite, Current candle turns in trade direction):")
flip_grp = tdf.groupby("candle_flip").agg(
    total=("win", "count"),
    wins=("win", "sum"),
    net_r=("net_r", "sum"),
    pips=("pips", "sum")
).reset_index()
flip_grp["losses"] = flip_grp["total"] - flip_grp["wins"]
flip_grp["win_rate"] = (flip_grp["wins"] / flip_grp["total"] * 100).round(1)
print(flip_grp.to_string(index=False))

print("\nC. M15 EMA 20 Turn Trigger (Price crosses EMA 20 in trade direction):")
ema_turn_grp = tdf.groupby("ema20_turn").agg(
    total=("win", "count"),
    wins=("win", "sum"),
    net_r=("net_r", "sum"),
    pips=("pips", "sum")
).reset_index()
ema_turn_grp["losses"] = ema_turn_grp["total"] - ema_turn_grp["wins"]
ema_turn_grp["win_rate"] = (ema_turn_grp["wins"] / ema_turn_grp["total"] * 100).round(1)
print(ema_turn_grp.to_string(index=False))

print("\n--- 3. DETAILED AUTOPSY: WHY DID THE 36 LOSING TRADES FAIL? ---")
print(f"Total Losses: {len(losses_df)}")
print(f"• Losses entering Counter to M15 Candle (Entered BUY on Red candle or SELL on Green candle): {len(losses_df[~losses_df['candle_in_dir']])} / {len(losses_df)} ({len(losses_df[~losses_df['candle_in_dir']])/len(losses_df)*100:.1f}%)")
print(f"• Losses in Over-extended Chasing (|dist_ema20| > 1.0 ATR): {len(losses_df[abs(losses_df['dist_ema20_atr']) > 1.0])} / {len(losses_df)} ({len(losses_df[abs(losses_df['dist_ema20_atr']) > 1.0])/len(losses_df)*100:.1f}%)")
print(f"• Losses in Full Triple Trend Chasing (Bull-Bull-Bull for Longs, Bear-Bear-Bear for Shorts): {len(losses_df[losses_df['mtf_seq_ml'].isin(['Bull-Bull-Bull', 'Bear-Bear-Bear'])])} / {len(losses_df)} ({len(losses_df[losses_df['mtf_seq_ml'].isin(['Bull-Bull-Bull', 'Bear-Bear-Bear'])])/len(losses_df)*100:.1f}%)")
print(f"• Losses with H1 Pullback (Bull-Bull-Bear for Longs, Bear-Bear-Bull for Shorts): {len(losses_df[losses_df['mtf_seq_ml'].isin(['Bull-Bull-Bear', 'Bear-Bear-Bull'])])} / {len(losses_df)} ({len(losses_df[losses_df['mtf_seq_ml'].isin(['Bull-Bull-Bear', 'Bear-Bear-Bull'])])/len(losses_df)*100:.1f}%)")

print("\n--- 4. SIMULATING ENHANCED FILTERS ON THE 90-DAY MODEL ---")

configs = [
    ("1. Raw 90d Decay Model (Unfiltered Baseline)", tdf),
    ("2. 90d Model + Enter Strictly when M15 Candle is in Trade Direction", tdf[tdf["candle_in_dir"]]),
    ("3. 90d Model + Enter on M15 Reversal Candle Color Flip", tdf[tdf["candle_flip"]]),
    ("4. 90d Model + Enter on M15 EMA20 Turn Trigger", tdf[tdf["ema20_turn"]]),
    ("5. 90d Model + H1 Pullback Only (Bull-Bull-Bear / Bear-Bear-Bull)", tdf[tdf["mtf_seq_ml"].isin(["Bull-Bull-Bear", "Bear-Bear-Bull"])]),
    ("6. 90d Model + Avoid Triple Trend Chasing (Eliminate Bull-Bull-Bull / Bear-Bear-Bear)", tdf[~tdf["mtf_seq_ml"].isin(["Bull-Bull-Bull", "Bear-Bear-Bear"])]),
    ("7. 90d Model + M15 Candle In Direction + Anti-Chase (|dist_ema20| <= 1.0 ATR)", tdf[tdf["candle_in_dir"] & (abs(tdf["dist_ema20_atr"]) <= 1.0)]),
    ("8. 90d Model + H1 Pullback + M15 Candle In Direction", tdf[tdf["mtf_seq_ml"].isin(["Bull-Bull-Bear", "Bear-Bear-Bull"]) & tdf["candle_in_dir"]]),
]

records = []
for label, sub in configs:
    if len(sub) == 0:
        continue
    w_cnt = sub["win"].sum()
    l_cnt = len(sub) - w_cnt
    wr = round(w_cnt / len(sub) * 100, 1)
    w_sum = sub[sub["net_r"] > 0]["net_r"].sum()
    l_sum = abs(sub[sub["net_r"] < 0]["net_r"].sum())
    pf = round(w_sum / l_sum, 2) if l_sum > 0 else 99.0
    net_r = round(sub["net_r"].sum(), 2)
    net_pips = round(sub["pips"].sum(), 1)
    cum = sub["net_r"].cumsum()
    max_dd = round(abs((cum - cum.cummax()).min()), 2)
    records.append({
        "Configuration": label,
        "Trades": len(sub),
        "Wins": w_cnt,
        "Losses": l_cnt,
        "Win Rate": f"{wr}%",
        "PF": pf,
        "Net R": f"{net_r:+.2f}R",
        "Net Pips": f"{net_pips:+.1f}p",
        "Max DD": f"-{max_dd}R"
    })

res_summary = pd.DataFrame(records)
print(res_summary.to_string(index=False))
res_summary.to_csv(PROJECT_ROOT / "research" / "90d_model_mtf_enhancements_comparison.csv", index=False)
