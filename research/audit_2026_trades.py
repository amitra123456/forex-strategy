import sys
from pathlib import Path
import pandas as pd
import numpy as np
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from research.analyze_4atr_moves_and_sniper_combos import load_data_and_features
from research.train_and_prune_sm_models import compute_clean_sm_features
from research.run_requested_atr_geometries_test import simulate_trades

df = load_data_and_features()
df = compute_clean_sm_features(df)
n = len(df)

sm_bundle = joblib.load(PROJECT_ROOT / "research" / "models" / "EURUSD_SM_models_research.joblib")
p_sm1 = sm_bundle["sm1_model"].predict_proba(df[sm_bundle["sm1_features"]])
p_sm3 = sm_bundle["sm3_model"].predict_proba(df[sm_bundle["sm3_features"]])[:, 1]
df["p_sm1_l"] = p_sm1[:, 1]
df["p_sm1_s"] = p_sm1[:, 2]
df["p_sm3"] = p_sm3

opens = df["open"].values
highs = df["high"].values
lows = df["low"].values
closes = df["close"].values
atrs = df["atr_15"].values
times = df["time"].values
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

candle_green = closes > opens
candle_red = closes < opens
close_loc = df["close_loc"].values

sweeps_l = (df["is_long_sweep"].values == 1)
sweeps_s = (df["is_short_sweep"].values == 1)

# T3 Sweep
t3_l = sweeps_l & d1_bull & h4_bull & candle_green & (close_loc >= 0.50) & active & (df["p_sm1_l"] >= 0.42) & (df["p_sm3"] >= 0.41)
t3_s = sweeps_s & (~d1_bull) & (~h4_bull) & candle_red & (close_loc <= 0.50) & active & (df["p_sm1_s"] >= 0.42) & (df["p_sm3"] >= 0.41)

# T4 Pullback
t4_l = d1_bull & h4_bull & (~h1_bull) & turn_l & candle_green & active & (df["p_sm3"] >= 0.41)
t4_s = (~d1_bull) & (~h4_bull) & h1_bull & turn_s & candle_red & active & (df["p_sm3"] >= 0.41)

portfolio_l = t3_l | t4_l
portfolio_s = t3_s | t4_s

res = simulate_trades(opens, highs, lows, closes, atrs, times, portfolio_l, portfolio_s, 2.2, 3.2, 40, n)
tdf = res["tdf"]
tdf["entry_time"] = pd.to_datetime(tdf["entry_time"])
tdf["year"] = tdf["entry_time"].dt.year

df_2026 = tdf[tdf["year"] == 2026].copy()

origins = []
for idx, r in df_2026.iterrows():
    b = r["entry_bar"] - 1
    is_t3 = (r["side"] == "BUY" and t3_l[b]) or (r["side"] == "SELL" and t3_s[b])
    is_t4 = (r["side"] == "BUY" and t4_l[b]) or (r["side"] == "SELL" and t4_s[b])
    if is_t3 and is_t4:
        origins.append("Both (T3+T4)")
    elif is_t3:
        origins.append("T3 Sweep")
    elif is_t4:
        origins.append("T4 MTF Turn")
    else:
        origins.append("Unknown")
df_2026["engine"] = origins

print("=== 2026 YEAR-TO-DATE AUDIT (2.2x SL / 3.2x TP Champion Portfolio) ===")
print(f"Total Trades in 2026: {len(df_2026)}")
wins = (df_2026["win"] == 1).sum()
losses = len(df_2026) - wins
wr = wins / len(df_2026) * 100
w_r = df_2026[df_2026["net_r"] > 0]["net_r"].sum()
l_r = abs(df_2026[df_2026["net_r"] < 0]["net_r"].sum())
pf = w_r / l_r if l_r > 0 else 99.0
net_r = df_2026["net_r"].sum()
net_pips = df_2026["pips"].sum()

print(f"Wins: {wins}, Losses: {losses}, Win Rate: {wr:.1f}%")
print(f"Profit Factor: {pf:.2f}")
print(f"Net Return: {net_r:+.2f} R ({net_pips:+.1f} pips)")
print("\nEngine Breakdown in 2026:")
print(df_2026["engine"].value_counts().to_string())

print("\nMonthly Distribution in 2026:")
df_2026["month"] = df_2026["entry_time"].dt.strftime("%Y-%m (%B)")
month_grp = df_2026.groupby("month").agg(
    trades=("win", "count"),
    wins=("win", "sum"),
    net_r=("net_r", "sum"),
    net_pips=("pips", "sum")
)
month_grp["win_rate"] = (month_grp["wins"] / month_grp["trades"] * 100).round(1)
print(month_grp[["trades", "wins", "win_rate", "net_r", "net_pips"]].to_string())

print("\nTrade Log for 2026:")
for _, r in df_2026.iterrows():
    t_str = r["entry_time"].strftime("%Y-%m-%d %H:%M")
    print(f"{t_str} | {r['engine']:<12} | {r['side']} | Entry: {r['entry_price']:.5f} | SL: {r['sl_price']:.5f} | TP: {r['tp_price']:.5f} | Net R: {r['net_r']:+6.2f}R | Pips: {r['pips']:+6.1f} | Result: {r['reason']}")
