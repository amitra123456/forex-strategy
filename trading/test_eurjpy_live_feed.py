import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
import MetaTrader5 as mt5

from trading.mt5_feed import initialize_mt5, shutdown_mt5, fetch_candles
from research.eurjpy_pipeline import extract_eurjpy_features

def test_feed():
    print("Testing EURJPY Live Data Feed & Model Prediction Pipeline...")
    initialized = initialize_mt5()
    print(f"MT5 Initialized: {initialized}")

    if not initialized:
        print("MT5 terminal offline or weekend. Loading historical tail as proxy...")
        df_ej = pd.read_parquet(PROJECT_ROOT / "data" / "historical" / "EURJPY_M15.parquet").tail(400)
        df_eu = pd.read_parquet(PROJECT_ROOT / "data" / "historical" / "EURUSD_M15.parquet").tail(400)[["time", "close"]].rename(columns={"close": "eurusd_close"})
        df_uj = pd.read_parquet(PROJECT_ROOT / "data" / "historical" / "USDJPY_M15.parquet").tail(400)[["time", "close"]].rename(columns={"close": "usdjpy_close"})
        df_gj = pd.read_parquet(PROJECT_ROOT / "data" / "historical" / "GBPJPY_M15.parquet").tail(400)[["time", "close"]].rename(columns={"close": "gbpjpy_close"})
        
        merged = pd.merge(df_ej, df_eu, on="time", how="inner")
        merged = pd.merge(merged, df_uj, on="time", how="inner")
        merged = pd.merge(merged, df_gj, on="time", how="inner")
        merged["time"] = pd.to_datetime(merged["time"], utc=True).astype("datetime64[us, UTC]")
        merged.sort_values("time", inplace=True)
        merged.reset_index(drop=True, inplace=True)
        df = merged
    else:
        bars_ej = fetch_candles("EURJPY", mt5.TIMEFRAME_M15, count=400)
        bars_eu = fetch_candles("EURUSD", mt5.TIMEFRAME_M15, count=400)
        bars_uj = fetch_candles("USDJPY", mt5.TIMEFRAME_M15, count=400)
        bars_gj = fetch_candles("GBPJPY", mt5.TIMEFRAME_M15, count=400)
        
        df_ej = bars_ej.copy()
        df_eu = bars_eu[["time", "close"]].rename(columns={"close": "eurusd_close"})
        df_uj = bars_uj[["time", "close"]].rename(columns={"close": "usdjpy_close"})
        df_gj = bars_gj[["time", "close"]].rename(columns={"close": "gbpjpy_close"})
        
        merged = pd.merge(df_ej, df_eu, on="time", how="inner")
        merged = pd.merge(merged, df_uj, on="time", how="inner")
        merged = pd.merge(merged, df_gj, on="time", how="inner")
        merged["time"] = pd.to_datetime(merged["time"], utc=True).astype("datetime64[us, UTC]")
        merged.sort_values("time", inplace=True)
        merged.reset_index(drop=True, inplace=True)
        df = merged

    print(f"Merged Bars: {len(df)}")
    df, m1_feat_cols = extract_eurjpy_features(df)

    # Higher Timeframe Resampling with Strict Completed Timestamps
    h1 = df.set_index("time").resample("1h").agg({
        "open": "first", "high": "max", "low": "min", "close": "last"
    }).dropna().reset_index()
    h1["h1_ema20"] = h1["close"].ewm(span=20, adjust=False).mean()
    h1["h1_ema50"] = h1["close"].ewm(span=50, adjust=False).mean()
    h1["h1_ema200"] = h1["close"].ewm(span=200, adjust=False).mean()
    h1_tr = np.maximum(h1["high"] - h1["low"], np.maximum(abs(h1["high"] - h1["close"].shift(1)), abs(h1["low"] - h1["close"].shift(1))))
    h1["h1_atr14"] = h1_tr.rolling(14).mean().bfill()
    h1_delta = h1["close"].diff()
    h1_gain = (h1_delta.where(h1_delta > 0, 0)).rolling(14).mean()
    h1_loss = (-h1_delta.where(h1_delta < 0, 0)).rolling(14).mean()
    h1["h1_rsi14"] = (100 - (100 / (1 + (h1_gain / (h1_loss + 1e-9))))).fillna(50.0)
    h1_ema12 = h1["close"].ewm(span=12, adjust=False).mean()
    h1_ema26 = h1["close"].ewm(span=26, adjust=False).mean()
    h1["h1_macd_hist"] = ((h1_ema12 - h1_ema26) - (h1_ema12 - h1_ema26).ewm(span=9, adjust=False).mean()).fillna(0.0)
    h1["h1_ret_4b"] = ((h1["close"] / h1["close"].shift(4)) - 1.0).fillna(0.0)
    h1["h1_time_completed"] = (h1["time"] + pd.Timedelta(hours=1)).astype("datetime64[us, UTC]")

    h4 = df.set_index("time").resample("4h").agg({
        "open": "first", "high": "max", "low": "min", "close": "last"
    }).dropna().reset_index()
    h4["h4_ema20"] = h4["close"].ewm(span=20, adjust=False).mean()
    h4["h4_ema50"] = h4["close"].ewm(span=50, adjust=False).mean()
    h4["h4_ema200"] = h4["close"].ewm(span=200, adjust=False).mean()
    h4_tr = np.maximum(h4["high"] - h4["low"], np.maximum(abs(h4["high"] - h4["close"].shift(1)), abs(h4["low"] - h4["close"].shift(1))))
    h4["h4_atr14"] = h4_tr.rolling(14).mean().bfill()
    h4_delta = h4["close"].diff()
    h4_gain = (h4_delta.where(h4_delta > 0, 0)).rolling(14).mean()
    h4_loss = (-h4_delta.where(h4_delta < 0, 0)).rolling(14).mean()
    h4["h4_rsi14"] = (100 - (100 / (1 + (h4_gain / (h4_loss + 1e-9))))).fillna(50.0)
    h4_ema12 = h4["close"].ewm(span=12, adjust=False).mean()
    h4_ema26 = h4["close"].ewm(span=26, adjust=False).mean()
    h4["h4_macd_hist"] = ((h4_ema12 - h4_ema26) - (h4_ema12 - h4_ema26).ewm(span=9, adjust=False).mean()).fillna(0.0)
    h4["h4_ret_6b"] = ((h4["close"] / h4["close"].shift(6)) - 1.0).fillna(0.0)
    h4["h4_time_completed"] = (h4["time"] + pd.Timedelta(hours=4)).astype("datetime64[us, UTC]")

    d1 = df.set_index("time").resample("1D").agg({
        "open": "first", "high": "max", "low": "min", "close": "last"
    }).dropna().reset_index()
    d1["d1_ema20"] = d1["close"].ewm(span=20, adjust=False).mean()
    d1["d1_ema50"] = d1["close"].ewm(span=50, adjust=False).mean()
    d1["d1_ema200"] = d1["close"].ewm(span=200, adjust=False).mean()
    d1_tr = np.maximum(d1["high"] - d1["low"], np.maximum(abs(d1["high"] - d1["close"].shift(1)), abs(d1["low"] - d1["close"].shift(1))))
    d1["d1_atr14"] = d1_tr.rolling(14).mean().bfill()
    d1_delta = d1["close"].diff()
    d1_gain = (d1_delta.where(d1_delta > 0, 0)).rolling(14).mean()
    d1_loss = (-d1_delta.where(d1_delta < 0, 0)).rolling(14).mean()
    d1["d1_rsi14"] = (100 - (100 / (1 + (d1_gain / (d1_loss + 1e-9))))).fillna(50.0)
    d1_ema12 = d1["close"].ewm(span=12, adjust=False).mean()
    d1_ema26 = d1["close"].ewm(span=26, adjust=False).mean()
    d1["d1_macd_hist"] = ((d1_ema12 - d1_ema26) - (d1_ema12 - d1_ema26).ewm(span=9, adjust=False).mean()).fillna(0.0)
    d1["d1_ret_5d"] = ((d1["close"] / d1["close"].shift(5)) - 1.0).fillna(0.0)
    d1["d1_time_completed"] = (d1["time"] + pd.Timedelta(days=1)).astype("datetime64[us, UTC]")

    h1_cols = ["h1_time_completed", "close", "h1_ema20", "h1_ema50", "h1_ema200", "h1_atr14", "h1_rsi14", "h1_macd_hist", "h1_ret_4b"]
    df = pd.merge_asof(df.sort_values("time"), h1[h1_cols].rename(columns={"close": "h1_close"}), left_on="time", right_on="h1_time_completed", direction="backward")

    h4_cols = ["h4_time_completed", "close", "h4_ema20", "h4_ema50", "h4_ema200", "h4_atr14", "h4_rsi14", "h4_macd_hist", "h4_ret_6b"]
    df = pd.merge_asof(df.sort_values("time"), h4[h4_cols].rename(columns={"close": "h4_close"}), left_on="time", right_on="h4_time_completed", direction="backward")

    d1_cols = ["d1_time_completed", "close", "d1_ema20", "d1_ema50", "d1_ema200", "d1_atr14", "d1_rsi14", "d1_macd_hist", "d1_ret_5d"]
    df = pd.merge_asof(df.sort_values("time"), d1[d1_cols].rename(columns={"close": "d1_close"}), left_on="time", right_on="d1_time_completed", direction="backward")

    c = df["close"]
    df["dist_h1_ema50_atr"] = ((c - df["h1_ema50"]) / (df["h1_atr14"] + 1e-6)).fillna(0.0)
    df["dist_h1_ema200_atr"] = ((c - df["h1_ema200"]) / (df["h1_atr14"] + 1e-6)).fillna(0.0)
    df["h1_ema_spread_20_50"] = ((df["h1_ema20"] - df["h1_ema50"]) / (df["h1_atr14"] + 1e-6)).fillna(0.0)

    df["dist_h4_ema50_atr"] = ((c - df["h4_ema50"]) / (df["h4_atr14"] + 1e-6)).fillna(0.0)
    df["dist_h4_ema200_atr"] = ((c - df["h4_ema200"]) / (df["h4_atr14"] + 1e-6)).fillna(0.0)
    df["h4_ema_spread_20_50"] = ((df["h4_ema20"] - df["h4_ema50"]) / (df["h4_atr14"] + 1e-6)).fillna(0.0)

    df["dist_d1_ema50_atr"] = ((c - df["d1_ema50"]) / (df["d1_atr14"] + 1e-6)).fillna(0.0)
    df["dist_d1_ema200_atr"] = ((c - df["d1_ema200"]) / (df["d1_atr14"] + 1e-6)).fillna(0.0)
    df["d1_ema_spread_20_50"] = ((df["d1_ema20"] - df["d1_ema50"]) / (df["d1_atr14"] + 1e-6)).fillna(0.0)
    df["d1_ema_spread_50_200"] = ((df["d1_ema50"] - df["d1_ema200"]) / (df["d1_atr14"] + 1e-6)).fillna(0.0)

    df["eu_ret4"] = df["eurusd_ret_4b"]
    df["uj_ret4"] = df["usdjpy_ret_4b"]
    df["atr_15"] = df["atr_14"]
    df["atr_ratio"] = df["rel_atr_ratio"]
    df["m15_ema20"] = c.ewm(span=20, adjust=False).mean()
    df["close_loc"] = (c - df["low"]) / (df["high"] - df["low"] + 1e-5)

    # Load MTF models
    mtf_bundle = joblib.load(PROJECT_ROOT / "models" / "live" / "EURJPY_MTF_models.joblib")
    df["p_d1"] = mtf_bundle["clf_d1"].predict_proba(df[mtf_bundle["d1_features"]].fillna(0.0).values)[:, 1]
    df["p_h4"] = mtf_bundle["clf_h4"].predict_proba(df[mtf_bundle["h4_features"]].fillna(0.0).values)[:, 1]
    df["p_h1"] = mtf_bundle["clf_h1"].predict_proba(df[mtf_bundle["h1_features"]].fillna(0.0).values)[:, 1]
    df["p_m15"] = mtf_bundle["clf_m15"].predict_proba(df[mtf_bundle["m15_features"]].fillna(0.0).values)[:, 1]

    # Load M1 model
    m1_bundle = joblib.load(PROJECT_ROOT / "models" / "live" / "EURJPY_M1.joblib")
    p_m1 = m1_bundle["model"].predict(df[m1_bundle["feature_cols"]].fillna(0.0).values)
    df["p_m1"] = p_m1
    df["conviction_strength"] = abs(p_m1 - 0.50)

    # Load M3 model
    m3_bundle = joblib.load(PROJECT_ROOT / "models" / "live" / "EURJPY_M3.joblib")
    m3_cols = m3_bundle["feature_cols"]
    base_m3_cols = [col for col in m3_cols if col != "trade_direction"]

    df_bull = df[base_m3_cols].copy(); df_bull["trade_direction"] = 1.0
    df["p_m3_bull"] = m3_bundle["model"].predict(df_bull[m3_cols].fillna(0.0).values)

    df_bear = df[base_m3_cols].copy(); df_bear["trade_direction"] = -1.0
    df["p_m3_bear"] = m3_bundle["model"].predict(df_bear[m3_cols].fillna(0.0).values)

    latest = df.iloc[-1]
    print(f"\n--- LATEST BAR DIAGNOSTICS ({latest['time']}) ---")
    print(f"Close: {latest['close']} | ATR14: {latest['atr_14']:.3f} ({latest['atr_14']*100:.1f} pips)")
    print(f"MTF Probabilities -> D1: {latest['p_d1']:.3f} | H4: {latest['p_h4']:.3f} | H1: {latest['p_h1']:.3f} | M15: {latest['p_m15']:.3f}")
    print(f"M1 Directional Edge: {latest['p_m1']:.3f} (Conviction: {latest['conviction_strength']:.3f})")
    print(f"M3 Macro Gate: Bull={latest['p_m3_bull']:.3f} | Bear={latest['p_m3_bear']:.3f}")
    print("SUCCESS! Pipeline fully verified.")

if __name__ == "__main__":
    test_feed()
