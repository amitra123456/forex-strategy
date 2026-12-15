import sys
import time
from pathlib import Path
import joblib
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.mt5_feed import initialize_mt5, shutdown_mt5, fetch_candles
import MetaTrader5 as mt5

SYMBOL = "EURJPY"
PIP_MULT = 100.0

if not initialize_mt5():
    print("MT5 init failed")
    sys.exit(1)

bundle = joblib.load(PROJECT_ROOT / "models" / "live" / "EURJPY_MTF_models.joblib")
base_df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "eurjpy_mtf_features.parquet")
base_df["time"] = pd.to_datetime(base_df["time"], utc=True)
base_df.sort_values("time", inplace=True)
base_df.reset_index(drop=True, inplace=True)
print(f"Base parquet loaded: {len(base_df):,} bars. Last time: {base_df['time'].iloc[-1]}")

# Fetch live candles
live_m15 = fetch_candles(SYMBOL, timeframe=mt5.TIMEFRAME_M15, count=100)
print(f"Live M15 fetched: {len(live_m15) if live_m15 is not None else 0} bars.")

df = base_df.tail(2000).copy().reset_index(drop=True)
if live_m15 is not None and len(live_m15) > 0:
    live_m15["time"] = pd.to_datetime(live_m15["time"], utc=True)
    last_base_t = df["time"].iloc[-1]
    new_bars = live_m15[live_m15["time"] > last_base_t]
    if len(new_bars) > 0:
        print(f"Appending {len(new_bars)} live bars...")
        for _, r in new_bars.iterrows():
            last_row = df.iloc[-1].copy()
            last_row["time"] = r["time"]
            last_row["open"] = r["open"]
            last_row["high"] = r["high"]
            last_row["low"] = r["low"]
            last_row["close"] = r["close"]
            last_row["volume"] = r["volume"]
            df = pd.concat([df, pd.DataFrame([last_row])], ignore_index=True)

# Resample HTF Indicators
h1 = df.set_index("time").resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
h1["h1_ema20"] = h1["close"].ewm(span=20, adjust=False).mean()
h1["h1_ema50"] = h1["close"].ewm(span=50, adjust=False).mean()
h1["h1_ema200"] = h1["close"].ewm(span=200, adjust=False).mean()
h1_tr = np.maximum(h1["high"] - h1["low"], np.maximum(abs(h1["high"] - h1["close"].shift(1)), abs(h1["low"] - h1["close"].shift(1))))
h1["h1_atr14"] = h1_tr.rolling(14).mean()
h1_delta = h1["close"].diff()
h1_gain = (h1_delta.where(h1_delta > 0, 0)).rolling(14).mean()
h1_loss = (-h1_delta.where(h1_delta < 0, 0)).rolling(14).mean()
h1["h1_rsi14"] = 100 - (100 / (1 + (h1_gain / (h1_loss + 1e-9))))
h1_macd = h1["close"].ewm(span=12, adjust=False).mean() - h1["close"].ewm(span=26, adjust=False).mean()
h1["h1_macd_hist"] = h1_macd - h1_macd.ewm(span=9, adjust=False).mean()
h1["h1_ret_4b"] = (h1["close"] / h1["close"].shift(4)) - 1.0
h1["h1_time_completed"] = h1["time"] + pd.Timedelta(hours=1)

h4 = df.set_index("time").resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
h4["h4_ema20"] = h4["close"].ewm(span=20, adjust=False).mean()
h4["h4_ema50"] = h4["close"].ewm(span=50, adjust=False).mean()
h4["h4_ema200"] = h4["close"].ewm(span=200, adjust=False).mean()
h4_tr = np.maximum(h4["high"] - h4["low"], np.maximum(abs(h4["high"] - h4["close"].shift(1)), abs(h4["low"] - h4["close"].shift(1))))
h4["h4_atr14"] = h4_tr.rolling(14).mean()
h4_delta = h4["close"].diff()
h4_gain = (h4_delta.where(h4_delta > 0, 0)).rolling(14).mean()
h4_loss = (-h4_delta.where(h4_delta < 0, 0)).rolling(14).mean()
h4["h4_rsi14"] = 100 - (100 / (1 + (h4_gain / (h4_loss + 1e-9))))
h4_macd = h4["close"].ewm(span=12, adjust=False).mean() - h4["close"].ewm(span=26, adjust=False).mean()
h4["h4_macd_hist"] = h4_macd - h4_macd.ewm(span=9, adjust=False).mean()
h4["h4_ret_6b"] = (h4["close"] / h4["close"].shift(6)) - 1.0
h4["h4_time_completed"] = h4["time"] + pd.Timedelta(hours=4)

d1 = df.set_index("time").resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
d1["d1_ema20"] = d1["close"].ewm(span=20, adjust=False).mean()
d1["d1_ema50"] = d1["close"].ewm(span=50, adjust=False).mean()
d1["d1_ema200"] = d1["close"].ewm(span=200, adjust=False).mean()
d1_tr = np.maximum(d1["high"] - d1["low"], np.maximum(abs(d1["high"] - d1["close"].shift(1)), abs(d1["low"] - d1["close"].shift(1))))
d1["d1_atr14"] = d1_tr.rolling(14).mean()
d1_delta = d1["close"].diff()
d1_gain = (d1_delta.where(d1_delta > 0, 0)).rolling(14).mean()
d1_loss = (-d1_delta.where(d1_delta < 0, 0)).rolling(14).mean()
d1["d1_rsi14"] = 100 - (100 / (1 + (d1_gain / (d1_loss + 1e-9))))
d1_macd = d1["close"].ewm(span=12, adjust=False).mean() - d1["close"].ewm(span=26, adjust=False).mean()
d1["d1_macd_hist"] = d1_macd - d1_macd.ewm(span=9, adjust=False).mean()
d1["d1_ret_5d"] = (d1["close"] / d1["close"].shift(5)) - 1.0
d1["d1_ret_20d"] = (d1["close"] / d1["close"].shift(20)) - 1.0
d1["d1_time_completed"] = d1["time"] + pd.Timedelta(days=1)

w1 = df.set_index("time").resample("1W-SUN").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
w1["w1_ema20"] = w1["close"].ewm(span=20, adjust=False).mean()
w1["w1_ema50"] = w1["close"].ewm(span=50, adjust=False).mean()
w1["w1_ema200"] = w1["close"].ewm(span=200, adjust=False).mean()
w1_tr = np.maximum(w1["high"] - w1["low"], np.maximum(abs(w1["high"] - w1["close"].shift(1)), abs(w1["low"] - w1["close"].shift(1))))
w1["w1_atr14"] = w1_tr.rolling(14).mean()
w1_delta = w1["close"].diff()
w1_gain = (w1_delta.where(w1_delta > 0, 0)).rolling(14).mean()
w1_loss = (-w1_delta.where(w1_delta < 0, 0)).rolling(14).mean()
w1["w1_rsi14"] = 100 - (100 / (1 + (w1_gain / (w1_loss + 1e-9))))
w1_macd = w1["close"].ewm(span=12, adjust=False).mean() - w1["close"].ewm(span=26, adjust=False).mean()
w1["w1_macd_hist"] = w1_macd - w1_macd.ewm(span=9, adjust=False).mean()
w1["w1_time_completed"] = w1["time"] + pd.Timedelta(days=7)

tail_m15 = df.tail(100).copy()
h1_cols = ["h1_time_completed", "h1_ema20", "h1_ema50", "h1_ema200", "h1_atr14", "h1_rsi14", "h1_macd_hist", "h1_ret_4b"]
h4_cols = ["h4_time_completed", "h4_ema20", "h4_ema50", "h4_ema200", "h4_atr14", "h4_rsi14", "h4_macd_hist", "h4_ret_6b"]
d1_cols = ["d1_time_completed", "d1_ema20", "d1_ema50", "d1_ema200", "d1_atr14", "d1_rsi14", "d1_macd_hist", "d1_ret_5d", "d1_ret_20d"]
w1_cols = ["w1_time_completed", "w1_ema20", "w1_ema50", "w1_ema200", "w1_atr14", "w1_rsi14", "w1_macd_hist"]

cols_to_drop = [c for c in (h1_cols + h4_cols + d1_cols + w1_cols) if c in tail_m15.columns and c != "time"]
tail_m15 = tail_m15.drop(columns=cols_to_drop, errors="ignore")

h1["h1_time_completed"] = h1["h1_time_completed"].astype(tail_m15["time"].dtype)
h4["h4_time_completed"] = h4["h4_time_completed"].astype(tail_m15["time"].dtype)
d1["d1_time_completed"] = d1["d1_time_completed"].astype(tail_m15["time"].dtype)
w1["w1_time_completed"] = w1["w1_time_completed"].astype(tail_m15["time"].dtype)

# Backward merge
df = pd.merge_asof(tail_m15.sort_values("time"), h1[h1_cols], left_on="time", right_on="h1_time_completed", direction="backward")
df = pd.merge_asof(df.sort_values("time"), h4[h4_cols], left_on="time", right_on="h4_time_completed", direction="backward")
df = pd.merge_asof(df.sort_values("time"), d1[d1_cols], left_on="time", right_on="d1_time_completed", direction="backward")
df = pd.merge_asof(df.sort_values("time"), w1[w1_cols], left_on="time", right_on="w1_time_completed", direction="backward")

c_val = df["close"]
df["dist_ema20_atr"] = (c_val - df["close"].ewm(span=20).mean()) / (df["h1_atr14"] / 4.0 + 1e-6)
df["dist_ema50_atr"] = (c_val - df["close"].ewm(span=50).mean()) / (df["h1_atr14"] / 4.0 + 1e-6)
df["dist_ema200_atr"] = (c_val - df["close"].ewm(span=200).mean()) / (df["h1_atr14"] / 4.0 + 1e-6)
df["ema_spread_20_50"] = (df["close"].ewm(span=20).mean() - df["close"].ewm(span=50).mean()) / (df["h1_atr14"] / 4.0 + 1e-6)
df["atr_ratio"] = df["h1_atr14"] / (df["d1_atr14"] / 4.0 + 1e-6)
df["candle_body_ratio"] = abs(df["close"] - df["open"]) / (df["high"] - df["low"] + 1e-6)
df["upper_wick_ratio"] = (df["high"] - np.maximum(df["open"], df["close"])) / (df["high"] - df["low"] + 1e-6)
df["lower_wick_ratio"] = (np.minimum(df["open"], df["close"]) - df["low"]) / (df["high"] - df["low"] + 1e-6)
df["close_loc"] = (df["close"] - df["low"]) / (df["high"] - df["low"] + 1e-6)
df["ret_1"] = df["close"].pct_change(1)
df["ret_3"] = df["close"].pct_change(3)
df["ret_5"] = df["close"].pct_change(5)
df["ret_8"] = df["close"].pct_change(8)

df["dist_h1_ema50_atr"] = (c_val - df["h1_ema50"]) / (df["h1_atr14"] + 1e-6)
df["dist_h1_ema200_atr"] = (c_val - df["h1_ema200"]) / (df["h1_atr14"] + 1e-6)
df["h1_ema_spread_20_50"] = (df["h1_ema20"] - df["h1_ema50"]) / (df["h1_atr14"] + 1e-6)

df["dist_h4_ema50_atr"] = (c_val - df["h4_ema50"]) / (df["h4_atr14"] + 1e-6)
df["dist_h4_ema200_atr"] = (c_val - df["h4_ema200"]) / (df["h4_atr14"] + 1e-6)
df["h4_ema_spread_20_50"] = (df["h4_ema20"] - df["h4_ema50"]) / (df["h4_atr14"] + 1e-6)

df["dist_d1_ema50_atr"] = (c_val - df["d1_ema50"]) / (df["d1_atr14"] + 1e-6)
df["dist_d1_ema200_atr"] = (c_val - df["d1_ema200"]) / (df["d1_atr14"] + 1e-6)
df["d1_ema_spread_20_50"] = (df["d1_ema20"] - df["d1_ema50"]) / (df["d1_atr14"] + 1e-6)

df["dist_w1_ema50_atr"] = (c_val - df["w1_ema50"]) / (df["w1_atr14"] + 1e-6)

latest_row = df.iloc[-1]
p_d1 = float(bundle["clf_d1"].predict_proba(latest_row[bundle["d1_features"]].fillna(0.0).values.reshape(1, -1))[0, 1])
p_h4 = float(bundle["clf_h4"].predict_proba(latest_row[bundle["h4_features"]].fillna(0.0).values.reshape(1, -1))[0, 1])
p_h1 = float(bundle["clf_h1"].predict_proba(latest_row[bundle["h1_features"]].fillna(0.0).values.reshape(1, -1))[0, 1])
p_m15 = float(bundle["clf_m15"].predict_proba(latest_row[bundle["m15_features"]].fillna(0.0).values.reshape(1, -1))[0, 1])

print(f"Calculated Predictions on latest bar ({latest_row['time']}):")
print(f"  P(D1) = {p_d1:.3f} ({'BULL' if p_d1 >= 0.50 else 'BEAR'})")
print(f"  P(H4) = {p_h4:.3f} ({'BULL' if p_h4 >= 0.50 else 'BEAR'})")
print(f"  P(H1) = {p_h1:.3f} ({'BULL' if p_h1 >= 0.50 else 'BEAR'})")
print(f"  P(M15) = {p_m15:.3f} ({'BULL' if p_m15 >= 0.50 else 'BEAR'})")
print("SUCCESS: 5-Tier predictions completed with 0 errors!")

shutdown_mt5()
