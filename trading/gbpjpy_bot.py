"""
GBPJPY Autonomous Production Trading Engine (Triple Engine Portfolio)
======================================================================
Sub-Engines Configured:
  1. M1 + M3 Momentum Engine (Magic: 777401 | Standby)
  2. SM1 Swing Alpha Engine (Magic: 777402 | Standby)
  3. M15 Sniper Engine - Architecture 2 (Magic: 777450 Market / 777451 Limit | PRODUCTION DEPLOYED)
     - Core Structure: Deep Pullbacks (D1+ H4- H1-) & Counter-Daily Swings (D1- H4+ H1+)
     - Overlays:
         * M3 Macro Gate >= 0.45 (UK Gilts, SONIA, VIX Macro Regime)
         * SM1 Swing Alpha >= 0.35 (Institutional Liquidity Absorption)
         * SM3 Swing Expansion Gate >= 0.35 (Intraday Volatility Alignment)
         * Session Gate: 07:00 to 17:00 UTC (London Core & NY Overlap)
     - Aggressive Split Entry:
         * Tranche 1: 0.5% Market Order (SL: 25p, TP: 75p - 1:3.0 R:R)
         * Tranche 2: 0.5% Limit Order -15p (SL: 10p, TP: 90p - 1:9.0 R:R)
         * Limit Expiry: 16 bars (4h) | Runaway Cancel: +50p | Max Hold: 80 bars (20h)
     - 1-Year Out-Of-Sample Verified:
         * Win Rate: 67.6% | Profit Factor: 7.88 | Net Return: +67.53 R (+2,026 pips) | Max DD: 2.00 R

Rules & Safeguards:
  - Breakeven Protection: PERMANENTLY DISABLED BY DESIGN (Rule GEMINI.md)
  - 1-Bar Post-Exit Cooldown strictly enforced (15 minutes)
  - Next-bar open execution logic
======================================================================
"""

import os
import sys
import time
import json
import joblib
import pickle
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import MetaTrader5 as mt5

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from trading.mt5_feed import initialize_mt5, shutdown_mt5, fetch_candles, get_position_elapsed_seconds
from trading.bot_manager import get_filling_mode, close_mt5_position, send_guarded_entry_order
from trading.cooldown_manager import (
    get_cooldown_expiry_timestamp,
    is_in_cooldown,
    activate_cooldown,
    get_remaining_cooldown
)
from trading.market_hours import is_market_open, is_friday_pre_liquidation_cutoff
from trading.telemetry_writer import (
    write_telemetry_file, evaluate_m1_m3_diagnostics,
    evaluate_sniper_diagnostics, evaluate_sm1_diagnostics
)
from analysis.simulation_engine import compute_ml_probabilities, compute_model3_probabilities
from trading.gbpjpy_early_expansion_detector import GBPJPYEarlyExpansionDetector

SYMBOL = "GBPJPY"
PIP_MULT = 100.0   # 1 pip = 0.01 for GBP/JPY

MAGIC_M1M3 = 777401
MAGIC_SM1_MKT = 777402
MAGIC_SM1_LMT = 777403
MAGIC_SNIPER_MKT = 777450
MAGIC_SNIPER_LMT = 777451
MAGIC_EEI = 777485

ALL_MAGICS = [MAGIC_M1M3, MAGIC_SM1_MKT, MAGIC_SM1_LMT, MAGIC_SNIPER_MKT, MAGIC_SNIPER_LMT, MAGIC_EEI]

CONFIG_PATH = PROJECT_ROOT / "trading" / "dual_config.json"
TELEMETRY_PATH = PROJECT_ROOT / "trading" / "telemetry_GBPJPY.json"
LOG_PATH = PROJECT_ROOT / "logs" / "gbpjpy_bot.log"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

def log(msg: str):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] [GBPJPY] {msg}"
    print(line)
    try:
        with open(LOG_PATH, "a", encoding="utf-8", errors="replace") as f:
            f.write(line + "\n")
    except Exception:
        pass

class GBPJPYQuadEngine:
    def __init__(self):
        log("Initializing GBP/JPY Autonomous Quad-Engine Portfolio (M1_M3, SM1, SNIPER, EEI)...")
        self.load_models()
        self.last_evaluated_bar_time = None
        self.prev_sniper_state = None
        self.active_sniper_setup = None
        self.active_sm1_setup = None
        now_ts = time.time()
        self.cooldowns = {
            "M1_M3": get_cooldown_expiry_timestamp(SYMBOL, MAGIC_M1M3, 900.0, "M1_M3"),
            "SM1": get_cooldown_expiry_timestamp(SYMBOL, [MAGIC_SM1_MKT, MAGIC_SM1_LMT], 900.0, "SM1"),
            "SNIPER": get_cooldown_expiry_timestamp(SYMBOL, [MAGIC_SNIPER_MKT, MAGIC_SNIPER_LMT], 900.0, "SNIPER"),
            "EEI": get_cooldown_expiry_timestamp(SYMBOL, [MAGIC_EEI], 900.0, "EEI")
        }
        for eng, exp in self.cooldowns.items():
            if exp > now_ts:
                rem = exp - now_ts
                log(f"🛡️ Restored persistent cooldown for {eng}: {rem:.1f}s remaining.")

        self.active_tickets = {
            "M1_M3": None,
            "SM1": None,
            "SNIPER": None,
            "EEI": None
        }

    def load_models(self):
        log("Loading GBP/JPY Models & Configs from models/live/...")
        models_dir = PROJECT_ROOT / "models" / "live"

        # 1. 5-Tier Hybrid MTF Bundle & Processed Historical Dataset
        self.mtf_bundle = joblib.load(models_dir / "GBPJPY_MTF_models.joblib")
        parquet_path = PROJECT_ROOT / "data" / "processed" / "gbpjpy_mtf_features.parquet"
        self.base_df = pd.read_parquet(parquet_path)
        self.base_df["time"] = pd.to_datetime(self.base_df["time"], utc=True)
        self.base_df.sort_values("time", inplace=True)
        self.base_df.reset_index(drop=True, inplace=True)

        # 2. Option 1 (Upgraded M1 + Zero-Overlap Challenger Veto, retiring old M3)
        from analysis.simulation_engine import Option1PassthroughModel
        self.m1_bundle = {"model": Option1PassthroughModel(), "feature_cols": ["_opt1_p_m1"]}
        self.m3_bundle = {"model": Option1PassthroughModel(), "feature_cols": ["_opt1_p_m3"]}

        # 3. SM1 Swing Alpha Models
        self.sm1_long = pickle.load(open(models_dir / "GBPJPY_SM1_LONG.pkl", "rb"))
        self.sm1_short = pickle.load(open(models_dir / "GBPJPY_SM1_SHORT.pkl", "rb"))
        self.sm1_cfg = pickle.load(open(models_dir / "GBPJPY_SM1_config.pkl", "rb"))

        # 4. SM3 32-Bar Swing Expansion Gate
        self.sm3_bundle = joblib.load(models_dir / "GBPJPY_SM3.joblib")

        # 5. Early Expansion Ignition (EEI) Choice A Detector
        self.eei_detector = GBPJPYEarlyExpansionDetector(threshold=0.20, m1_edge_threshold=60.0)

        log(f"✅ All GBP/JPY Models successfully loaded (including EEI Choice A). Base MTF dataset: {len(self.base_df):,} bars.")

    def get_config(self) -> dict:
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                cfg = json.load(f)
                return cfg.get("GBPJPY", {})
        except Exception as e:
            log(f"⚠️ Error reading dual_config.json: {e}")
            return {}

    def compute_latest_features(self) -> pd.DataFrame:
        """Fetches live MT5 candles, builds indicators, HTFs, macro, and Tokyo range metrics."""
        bars_gj = fetch_candles(SYMBOL, timeframe=mt5.TIMEFRAME_M15, count=350)
        bars_gu = fetch_candles("GBPUSD", timeframe=mt5.TIMEFRAME_M15, count=350)
        bars_uj = fetch_candles("USDJPY", timeframe=mt5.TIMEFRAME_M15, count=350)

        if bars_gj is None or len(bars_gj) < 100:
            return None

        df = bars_gj.copy()
        df["time"] = pd.to_datetime(df["time"], utc=True).astype("datetime64[ns, UTC]")

        if bars_gu is not None and len(bars_gu) > 0:
            df_gu = bars_gu[["time", "close"]].rename(columns={"close": "gu_close"}).copy()
            df_gu["time"] = pd.to_datetime(df_gu["time"], utc=True).astype("datetime64[ns, UTC]")
            df = pd.merge_asof(df.sort_values("time"), df_gu.sort_values("time"), on="time", direction="backward")
        else:
            df["gu_close"] = 1.32

        if bars_uj is not None and len(bars_uj) > 0:
            df_uj = bars_uj[["time", "close"]].rename(columns={"close": "uj_close"}).copy()
            df_uj["time"] = pd.to_datetime(df_uj["time"], utc=True).astype("datetime64[ns, UTC]")
            df = pd.merge_asof(df.sort_values("time"), df_uj.sort_values("time"), on="time", direction="backward")
        else:
            df["uj_close"] = 158.0

        # Macro lagged data
        macro_path = PROJECT_ROOT / "15m_system" / "data" / "raw" / "macro_daily.csv"
        macro_cols = ["gilt10y", "uk_2y", "sonia_12m", "vix", "spx", "ftse", "dxy", "ust10y"]
        if macro_path.exists():
            df_macro = pd.read_csv(macro_path)
            df_macro["Date"] = pd.to_datetime(df_macro["Date"], utc=True).astype("datetime64[ns, UTC]")
            df_macro.sort_values("Date", inplace=True)
            df_macro["Date_lag"] = (df_macro["Date"] + pd.Timedelta(days=1)).astype("datetime64[ns, UTC]")
            available_cols = [c for c in macro_cols if c in df_macro.columns]
            df = pd.merge_asof(df, df_macro[["Date_lag"] + available_cols], left_on="time", right_on="Date_lag", direction="backward")
            for c in available_cols:
                df[c] = df[c].ffill().bfill()
        else:
            for c in macro_cols:
                df[c] = 0.0

        high = df["high"].values
        low = df["low"].values
        close = df["close"].values
        opens = df["open"].values
        bar_rng = np.maximum(high - low, 1e-5)

        df["m15_ema20"] = df["close"].ewm(span=20, adjust=False).mean()
        df["m15_ema50"] = df["close"].ewm(span=50, adjust=False).mean()
        df["m15_ema200"] = df["close"].ewm(span=200, adjust=False).mean()

        tr = np.maximum(high[1:] - low[1:], np.maximum(np.abs(high[1:] - close[:-1]), np.abs(low[1:] - close[:-1])))
        df["atr_15"] = pd.Series(index=df.index[1:], data=tr).rolling(14).mean().bfill()
        df["atr_ratio"] = df["atr_15"] / (df["atr_15"].rolling(96).mean() + 1e-6)
        df["candle_body_ratio"] = np.abs(close - opens) / bar_rng
        df["upper_wick_ratio"] = (high - np.maximum(opens, close)) / bar_rng
        df["lower_wick_ratio"] = (np.minimum(opens, close) - low) / bar_rng
        df["close_loc"] = (close - low) / bar_rng
        df["synth_diff"] = (df["close"] - (df["gu_close"] * df["uj_close"])) / (df["atr_15"] + 1e-6)
        df["gu_ret4"] = (df["gu_close"] / df["gu_close"].shift(4)) - 1.0
        df["uj_ret4"] = (df["uj_close"] / df["uj_close"].shift(4)) - 1.0
        df["triangular_flow"] = np.sign(df["gu_ret4"]) * np.sign(df["uj_ret4"])
        df["m15_ema20"] = df["close"].ewm(span=20, adjust=False).mean()

        # HTF Resampling
        h1 = df.set_index("time").resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
        h1["h1_ema20"] = h1["close"].ewm(span=20, adjust=False).mean()
        h1["h1_ema50"] = h1["close"].ewm(span=50, adjust=False).mean()
        h1["h1_ema200"] = h1["close"].ewm(span=200, adjust=False).mean()
        h1["h1_ret_4b"] = (h1["close"] / h1["close"].shift(4)) - 1.0
        h1["h1_rsi14"] = 50.0
        h1["h1_macd_hist"] = 0.0
        h1["h1_time_completed"] = (h1["time"] + pd.Timedelta(hours=1)).astype("datetime64[ns, UTC]")

        h4 = df.set_index("time").resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
        h4["h4_ema20"] = h4["close"].ewm(span=20, adjust=False).mean()
        h4["h4_ema50"] = h4["close"].ewm(span=50, adjust=False).mean()
        h4["h4_ema200"] = h4["close"].ewm(span=200, adjust=False).mean()
        h4["h4_ret_6b"] = (h4["close"] / h4["close"].shift(6)) - 1.0
        h4["h4_rsi14"] = 50.0
        h4["h4_macd_hist"] = 0.0
        h4["h4_time_completed"] = (h4["time"] + pd.Timedelta(hours=4)).astype("datetime64[ns, UTC]")

        d1 = df.set_index("time").resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
        d1["d1_ema20"] = d1["close"].ewm(span=20, adjust=False).mean()
        d1["d1_ema50"] = d1["close"].ewm(span=50, adjust=False).mean()
        d1["d1_ema200"] = d1["close"].ewm(span=200, adjust=False).mean()
        d1["d1_ret_5b"] = (d1["close"] / d1["close"].shift(5)) - 1.0
        d1["d1_rsi14"] = 50.0
        d1["d1_macd_hist"] = 0.0
        d1["d1_time_completed"] = (d1["time"] + pd.Timedelta(days=1)).astype("datetime64[ns, UTC]")

        df = pd.merge_asof(df.sort_values("time"), h1[["h1_time_completed", "h1_ema20", "h1_ema50", "h1_ema200", "h1_ret_4b", "h1_rsi14", "h1_macd_hist"]], left_on="time", right_on="h1_time_completed", direction="backward")
        df = pd.merge_asof(df.sort_values("time"), h4[["h4_time_completed", "h4_ema20", "h4_ema50", "h4_ema200", "h4_ret_6b", "h4_rsi14", "h4_macd_hist"]], left_on="time", right_on="h4_time_completed", direction="backward")
        df = pd.merge_asof(df.sort_values("time"), d1[["d1_time_completed", "d1_ema20", "d1_ema50", "d1_ema200", "d1_ret_5b", "d1_rsi14", "d1_macd_hist"]], left_on="time", right_on="d1_time_completed", direction="backward")

        h1_tr = np.maximum(df["high"] - df["low"], np.abs(df["high"] - df["close"].shift(1)))
        df["h1_atr14"] = h1_tr.rolling(14 * 4).mean().bfill()
        c_val = df["close"].values

        df["dist_h1_ema50_atr"] = (c_val - df["h1_ema50"]) / (df["h1_atr14"] + 1e-6)
        df["dist_h1_ema200_atr"] = (c_val - df["h1_ema200"]) / (df["h1_atr14"] + 1e-6)
        df["dist_h4_ema50_atr"] = (c_val - df["h4_ema50"]) / (df["h1_atr14"] * 2.0 + 1e-6)
        df["dist_h4_ema200_atr"] = (c_val - df["h4_ema200"]) / (df["h1_atr14"] * 2.0 + 1e-6)
        df["dist_d1_ema50_atr"] = (c_val - df["d1_ema50"]) / (df["h1_atr14"] * 4.0 + 1e-6)
        df["dist_d1_ema200_atr"] = (c_val - df["d1_ema200"]) / (df["h1_atr14"] * 4.0 + 1e-6)
        df["d1_ema_spread_50_200"] = (df["d1_ema50"] - df["d1_ema200"]) / (df["h1_atr14"] * 4.0 + 1e-6)

        # Asian Tokyo Session Metrics
        df["date"] = df["time"].dt.date
        tokyo_bars = df[df["time"].dt.hour < 7]
        tokyo_ranges = tokyo_bars.groupby("date").agg(tokyo_high=("high", "max"), tokyo_low=("low", "min"))
        tokyo_ranges["tokyo_range_pips"] = (tokyo_ranges["tokyo_high"] - tokyo_ranges["tokyo_low"]) * PIP_MULT
        df = df.merge(tokyo_ranges, on="date", how="left")
        df["tokyo_high"] = df["tokyo_high"].ffill().bfill()
        df["tokyo_low"] = df["tokyo_low"].ffill().bfill()
        df["tokyo_range_pips"] = df["tokyo_range_pips"].ffill().bfill()
        df["asian_compressed"] = np.where((df["tokyo_range_pips"] >= 20.0) & (df["tokyo_range_pips"] <= 75.0), 1, 0)
        df["asian_range_pips"] = df["tokyo_range_pips"]
        df["sweep_high_reject"] = ((df["high"] >= df["tokyo_high"] - 0.05) & (df["close"] < df["tokyo_high"])).astype(int)
        df["sweep_low_reject"] = ((df["low"] <= df["tokyo_low"] + 0.05) & (df["close"] > df["tokyo_low"])).astype(int)

        from research.causal_diff_feature_engine import (
            enrich_live_df_for_differentiated_m1,
            enrich_live_df_for_orthogonal_m3,
        )
        df = enrich_live_df_for_differentiated_m1(df, SYMBOL)
        p_m1_arr = compute_ml_probabilities(df, SYMBOL, "M15")
        p_m3_l_arr = compute_model3_probabilities(df, SYMBOL, direction=1, timeframe="M15")
        p_m3_s_arr = compute_model3_probabilities(df, SYMBOL, direction=-1, timeframe="M15")
        df["_opt1_p_m1"] = p_m1_arr
        df["_opt1_p_m3"] = np.where(p_m1_arr >= 0.50, p_m3_l_arr, p_m3_s_arr)
        df = enrich_live_df_for_orthogonal_m3(df, SYMBOL, p_m1_arr, trade_direction=None)
        return df

    def compute_mtf_live_slice(self) -> pd.DataFrame:
        """Constructs fresh multi-timeframe feature slice merging live MT5 candles."""
        df = self.base_df.copy()
        live_m15 = fetch_candles(SYMBOL, timeframe=mt5.TIMEFRAME_M15, count=100)
        if live_m15 is not None and len(live_m15) > 0:
            live_m15["time"] = pd.to_datetime(live_m15["time"], utc=True)
            last_base_t = df["time"].iloc[-1]
            new_bars = live_m15[live_m15["time"] > last_base_t]
            if len(new_bars) > 0:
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
        w1_macd = (w1["close"].ewm(span=12, adjust=False).mean() - w1["close"].ewm(span=26, adjust=False).mean()) - (w1["close"].ewm(span=12, adjust=False).mean() - w1["close"].ewm(span=26, adjust=False).mean()).ewm(span=9, adjust=False).mean()
        w1["w1_macd_hist"] = w1_macd
        w1["w1_ret_4w"] = (w1["close"] / w1["close"].shift(4)) - 1.0
        w1["w1_time_completed"] = w1["time"] + pd.Timedelta(days=7)

        tail_m15 = df.tail(100).copy()
        h1_cols = ["h1_time_completed", "h1_ema20", "h1_ema50", "h1_ema200", "h1_atr14", "h1_rsi14", "h1_macd_hist", "h1_ret_4b"]
        h4_cols = ["h4_time_completed", "h4_ema20", "h4_ema50", "h4_ema200", "h4_atr14", "h4_rsi14", "h4_macd_hist", "h4_ret_6b"]
        d1_cols = ["d1_time_completed", "d1_ema20", "d1_ema50", "d1_ema200", "d1_atr14", "d1_rsi14", "d1_macd_hist", "d1_ret_5d", "d1_ret_20d"]
        w1_cols = ["w1_time_completed", "w1_ema20", "w1_ema50", "w1_ema200", "w1_atr14", "w1_rsi14", "w1_macd_hist", "w1_ret_4w"]

        cols_to_drop = [c for c in (h1_cols + h4_cols + d1_cols + w1_cols) if c in tail_m15.columns and c != "time"]
        tail_m15 = tail_m15.drop(columns=cols_to_drop, errors="ignore")

        h1["h1_time_completed"] = h1["h1_time_completed"].astype(tail_m15["time"].dtype)
        h4["h4_time_completed"] = h4["h4_time_completed"].astype(tail_m15["time"].dtype)
        d1["d1_time_completed"] = d1["d1_time_completed"].astype(tail_m15["time"].dtype)
        w1["w1_time_completed"] = w1["w1_time_completed"].astype(tail_m15["time"].dtype)

        merged = pd.merge_asof(tail_m15.sort_values("time"), h1[h1_cols].sort_values("h1_time_completed"), left_on="time", right_on="h1_time_completed", direction="backward")
        merged = pd.merge_asof(merged.sort_values("time"), h4[h4_cols].sort_values("h4_time_completed"), left_on="time", right_on="h4_time_completed", direction="backward")
        merged = pd.merge_asof(merged.sort_values("time"), d1[d1_cols].sort_values("d1_time_completed"), left_on="time", right_on="d1_time_completed", direction="backward")
        merged = pd.merge_asof(merged.sort_values("time"), w1[w1_cols].sort_values("w1_time_completed"), left_on="time", right_on="w1_time_completed", direction="backward")

        c = merged["close"].values
        atr15 = merged["atr_15"].values + 1e-6
        merged["dist_h1_ema50_atr"] = (c - merged["h1_ema50"].values) / (merged["h1_atr14"].values + 1e-6)
        merged["dist_h1_ema200_atr"] = (c - merged["h1_ema200"].values) / (merged["h1_atr14"].values + 1e-6)
        merged["h1_ema_spread_20_50"] = (merged["h1_ema20"].values - merged["h1_ema50"].values) / (merged["h1_atr14"].values + 1e-6)

        merged["dist_h4_ema50_atr"] = (c - merged["h4_ema50"].values) / (merged["h4_atr14"].values + 1e-6)
        merged["dist_h4_ema200_atr"] = (c - merged["h4_ema200"].values) / (merged["h4_atr14"].values + 1e-6)
        merged["h4_ema_spread_20_50"] = (merged["h4_ema20"].values - merged["h4_ema50"].values) / (merged["h4_atr14"].values + 1e-6)

        merged["dist_d1_ema50_atr"] = (c - merged["d1_ema50"].values) / (merged["d1_atr14"].values + 1e-6)
        merged["dist_d1_ema200_atr"] = (c - merged["d1_ema200"].values) / (merged["d1_atr14"].values + 1e-6)
        merged["d1_ema_spread_20_50"] = (merged["d1_ema20"].values - merged["d1_ema50"].values) / (merged["d1_atr14"].values + 1e-6)
        merged["d1_ema_spread_50_200"] = (merged["d1_ema50"].values - merged["d1_ema200"].values) / (merged["d1_atr14"].values + 1e-6)

        merged["dist_w1_ema50_atr"] = (c - merged["w1_ema50"].values) / (merged["w1_atr14"].values + 1e-6)
        merged["dist_w1_ema200_atr"] = (c - merged["w1_ema200"].values) / (merged["w1_atr14"].values + 1e-6)
        merged["w1_ema_spread_20_50"] = (merged["w1_ema20"].values - merged["w1_ema50"].values) / (merged["w1_atr14"].values + 1e-6)

        return merged

    def manage_m1_m3(self, df: pd.DataFrame = None):
        """Monitors active M1/M3 Core positions for max-hold expiry, alpha exit, and cooldown."""
        cfg = self.get_config().get("M1_M3", {})
        positions = [p for p in (mt5.positions_get(symbol=SYMBOL) or []) if p.magic == MAGIC_M1M3]

        cd_bars = int(cfg.get("POST_EXIT_COOLDOWN_BARS", 1))
        cooldown_sec = cd_bars * 900
        max_hold = int(cfg.get("MAX_HOLD_BARS", 48))

        if positions:
            self.active_tickets["M1_M3"] = positions[0].ticket
            tick = mt5.symbol_info_tick(SYMBOL)
            cur_ts = tick.time if (tick and tick.time > 0) else time.time()
            for p in positions:
                elapsed_sec = get_position_elapsed_seconds(p, cur_ts)
                bars_held = int(elapsed_sec // 900)

                # 1. Max-Hold Expiry (48 bars / 12h)
                if bars_held >= max_hold:
                    log(f"[M1+M3 MAX-HOLD EXIT] Position #{p.ticket} reached {bars_held}/{max_hold} bars (12h). Liquidating at market.")
                    close_mt5_position(p.ticket)
                    self.cooldowns["M1_M3"] = activate_cooldown(SYMBOL, "M1_M3", cooldown_sec)
                    self.active_tickets["M1_M3"] = None
                    continue

                # 2. Conservative Alpha Exit: floating profit >= 1.2R (+36p) and M1 conviction flips adverse (Evaluated every 60s)
                if cfg.get("ENABLE_ALPHA_EXIT", True) and df is not None and (cur_ts - getattr(self, "last_m1_exit_eval_ts", 0) >= 60):
                    self.last_m1_exit_eval_ts = cur_ts
                    is_buy = (p.type == mt5.ORDER_TYPE_BUY)
                    gain_pips = (p.price_current - p.price_open) * PIP_MULT if is_buy else (p.price_open - p.price_current) * PIP_MULT
                    init_risk_pips = abs(p.price_open - p.sl) * PIP_MULT if p.sl > 0 else float(cfg.get("SL_PIPS", 30.0))
                    float_r = gain_pips / init_risk_pips if init_risk_pips > 0 else 0.0
                    min_r = float(cfg.get("ALPHA_EXIT_MIN_R", 1.2))

                    if float_r >= min_r:
                        from analysis.simulation_engine import compute_ml_probabilities
                        p_m1_curr = float(compute_ml_probabilities(df, SYMBOL, "M15")[-1])
                        flip_thr = float(cfg.get("ALPHA_EXIT_FLIP_THR", 0.48))
                        if (is_buy and p_m1_curr <= flip_thr) or ((not is_buy) and p_m1_curr >= (1.0 - flip_thr)):
                            log(f"🎯 [M1+M3 ALPHA EXIT] Position #{p.ticket} secured +{gain_pips:.1f}p (+{float_r:.2f}R). M1 conviction flipped adverse (P={p_m1_curr:.3f}). Liquidating to lock profit.")
                            close_mt5_position(p.ticket)
                            self.cooldowns["M1_M3"] = activate_cooldown(SYMBOL, "M1_M3", cooldown_sec)
                            self.active_tickets["M1_M3"] = None
                            continue
        else:
            if self.active_tickets.get("M1_M3") is not None:
                closed_ticket = self.active_tickets["M1_M3"]
                self.cooldowns["M1_M3"] = activate_cooldown(SYMBOL, "M1_M3", cooldown_sec)
                expiry_t = datetime.fromtimestamp(self.cooldowns["M1_M3"]).strftime("%H:%M:%S")
                log(f"⏸️ [M1+M3 COOLDOWN ACTIVATED] Position #{closed_ticket} closed (TP/SL). Post-exit cooldown active until {expiry_t}.")
                self.active_tickets["M1_M3"] = None

    def manage_sniper_setup(self, p_m1_curr: float = 0.50):
        """Monitors active sniper market positions, limits, 32-bar max-hold, and rolling alpha exits."""
        cfg = self.get_config().get("M15_SNIPER", {})
        positions = [p for p in (mt5.positions_get(symbol=SYMBOL) or []) if p.magic in [MAGIC_SNIPER_MKT, MAGIC_SNIPER_LMT]]
        pending_limits = [o for o in (mt5.orders_get(symbol=SYMBOL) or []) if o.magic == MAGIC_SNIPER_LMT]

        tick = mt5.symbol_info_tick(SYMBOL)
        cur_price = tick.bid if tick else 0.0

        # 1. Manage Pending Limit Order
        if self.active_sniper_setup and pending_limits:
            p0 = self.active_sniper_setup["p0"]
            side = self.active_sniper_setup.get("side", "BUY")
            elapsed_sec = time.time() - self.active_sniper_setup["start_time"]
            bars_waited = elapsed_sec // 900
            runaway_limit = float(cfg.get("RUNAWAY_CANCEL_PIPS", 50.0))
            max_wait_bars = int(cfg.get("LIMIT_MAX_WAIT_BARS", 16))

            dist_pips = (cur_price - p0) * PIP_MULT if side == "BUY" else (p0 - cur_price) * PIP_MULT
            if dist_pips >= runaway_limit:
                log(f"[SNIPER RUNAWAY CANCEL] Price moved +{dist_pips:.1f}p favorably. Cancelling Limit Order #{pending_limits[0].ticket}.")
                mt5.order_send({"action": mt5.TRADE_ACTION_REMOVE, "order": pending_limits[0].ticket})
                self.active_sniper_setup = None
            elif bars_waited >= max_wait_bars:
                log(f"[SNIPER LIMIT EXPIRED] Pending limit order waited {bars_waited}/{max_wait_bars} bars. Cancelling Limit #{pending_limits[0].ticket}.")
                mt5.order_send({"action": mt5.TRADE_ACTION_REMOVE, "order": pending_limits[0].ticket})
                self.active_sniper_setup = None

        # 2. Manage Active Positions (32-Bar Max Hold & Rolling Alpha Exit)
        cd_bars = int(cfg.get("POST_EXIT_COOLDOWN_BARS", 1))
        cooldown_sec = cd_bars * 900

        if positions:
            self.active_tickets["SNIPER"] = positions[0].ticket
            max_hold = int(cfg.get("MAX_HOLD_BARS", 32))
            cur_ts = tick.time if (tick and tick.time > 0) else time.time()
            for p in positions:
                elapsed_sec = get_position_elapsed_seconds(p, cur_ts)
                bars_held = int(elapsed_sec // 900)
                is_buy = (p.type == mt5.ORDER_TYPE_BUY)
                gain_pips = (p.price_current - p.price_open) * PIP_MULT if is_buy else (p.price_open - p.price_current) * PIP_MULT
                init_risk_pips = abs(p.price_open - p.sl) * PIP_MULT if p.sl > 0 else 30.0
                float_r = gain_pips / init_risk_pips if init_risk_pips > 0 else 0.0

                if bars_held >= max_hold:
                    log(f"[SNIPER MAX-HOLD EXIT] Position #{p.ticket} reached {bars_held}/{max_hold} bars (8h). Liquidating at market.")
                    close_mt5_position(p.ticket)
                    self.cooldowns["SNIPER"] = activate_cooldown(SYMBOL, "SNIPER", cooldown_sec)
                    self.active_tickets["SNIPER"] = None
                    return

                # Rolling Alpha Conviction Exit (10-minute grace period, Evaluated every 60s)
                grace_sec = float(cfg.get("ROLLING_ALPHA_GRACE_SEC", 600))
                if cfg.get("ENABLE_ROLLING_ALPHA_EXIT", True) and elapsed_sec > grace_sec and (cur_ts - getattr(self, "last_sniper_exit_eval_ts", 0) >= 60):
                    self.last_sniper_exit_eval_ts = cur_ts
                    adverse_alpha = (p_m1_curr < 0.40) if is_buy else (p_m1_curr > 0.60)
                    if adverse_alpha and float_r <= -0.5:
                        log(f"[SNIPER ALPHA EXIT] Closing adverse conviction position #{p.ticket} (P_M1: {p_m1_curr:.3f}, PnL: {float_r:.2f}R).")
                        close_mt5_position(p.ticket)
                        self.cooldowns["SNIPER"] = activate_cooldown(SYMBOL, "SNIPER", cooldown_sec)
                        self.active_tickets["SNIPER"] = None
                        return
        else:
            if self.active_tickets.get("SNIPER") is not None:
                closed_ticket = self.active_tickets["SNIPER"]
                self.cooldowns["SNIPER"] = activate_cooldown(SYMBOL, "SNIPER", cooldown_sec)
                expiry_t = datetime.fromtimestamp(self.cooldowns["SNIPER"]).strftime("%H:%M:%S")
                log(f"⏸️ [SNIPER COOLDOWN ACTIVATED] Position #{closed_ticket} closed (TP/SL). Post-exit cooldown active until {expiry_t}.")
                self.active_tickets["SNIPER"] = None
            if self.active_sniper_setup and not pending_limits:
                self.active_sniper_setup = None

    def manage_sm1_setup(self):
        """Monitors active SM1 swing market positions, limit orders, and max-hold horizon."""
        cfg = self.get_config().get("SM1", {})
        positions = [p for p in (mt5.positions_get(symbol=SYMBOL) or []) if p.magic in [MAGIC_SM1_MKT, MAGIC_SM1_LMT]]
        pending_limits = [o for o in (mt5.orders_get(symbol=SYMBOL) or []) if o.magic == MAGIC_SM1_LMT]

        # 1. Manage Pending Limit Order
        if self.active_sm1_setup and pending_limits:
            elapsed_sec = time.time() - self.active_sm1_setup["start_time"]
            bars_waited = elapsed_sec // 900
            max_wait_bars = int(cfg.get("LIMIT_MAX_WAIT_BARS", 16))

            if bars_waited >= max_wait_bars:
                log(f"[SM1 LIMIT EXPIRED] Pending limit order waited {bars_waited}/{max_wait_bars} bars (4h). Cancelling Limit #{pending_limits[0].ticket}.")
                mt5.order_send({"action": mt5.TRADE_ACTION_REMOVE, "order": pending_limits[0].ticket})
                self.active_sm1_setup = None

        # 2. Manage Active Positions (Max-Hold Expiry: 32 bars / 8h)
        cd_bars = int(cfg.get("POST_EXIT_COOLDOWN_BARS", 1))
        cooldown_sec = cd_bars * 900

        if positions:
            self.active_tickets["SM1"] = positions[0].ticket
            max_hold = int(cfg.get("MAX_HOLD_BARS", 32))
            tick = mt5.symbol_info_tick(SYMBOL)
            cur_ts = tick.time if (tick and tick.time > 0) else time.time()
            for p in positions:
                elapsed_sec = get_position_elapsed_seconds(p, cur_ts)
                bars_held = int(elapsed_sec // 900)
                if bars_held >= max_hold:
                    log(f"[SM1 MAX-HOLD EXIT] Position #{p.ticket} reached {bars_held}/{max_hold} bars (8h). Liquidating at market.")
                    close_mt5_position(p.ticket)
                    self.cooldowns["SM1"] = activate_cooldown(SYMBOL, "SM1", cooldown_sec)
                    self.active_tickets["SM1"] = None
        else:
            if self.active_tickets.get("SM1") is not None:
                closed_ticket = self.active_tickets["SM1"]
                self.cooldowns["SM1"] = activate_cooldown(SYMBOL, "SM1", cooldown_sec)
                expiry_t = datetime.fromtimestamp(self.cooldowns["SM1"]).strftime("%H:%M:%S")
                log(f"⏸️ [SM1 COOLDOWN ACTIVATED] Position #{closed_ticket} closed (TP/SL). Post-exit cooldown active until {expiry_t}.")
                self.active_tickets["SM1"] = None
            if self.active_sm1_setup and not pending_limits:
                self.active_sm1_setup = None

    def _get_live_p_h4(self, latest_row_df: pd.DataFrame) -> float:
        """Resolves H4 TrendNet probability from MTF slice or cached loop value without KeyError."""
        h4_feats = self.mtf_bundle["h4_features"]
        if all(f in latest_row_df.columns for f in h4_feats):
            return float(self.mtf_bundle["clf_h4"].predict_proba(latest_row_df[h4_feats].values)[0, 1])
        if getattr(self, "_latest_p_h4", None) is not None:
            return float(self._latest_p_h4)
        mtf_row = self.compute_mtf_live_slice().iloc[-1:]
        return float(self.mtf_bundle["clf_h4"].predict_proba(mtf_row[h4_feats].values)[0, 1])

    def evaluate_m1_m3(self, df: pd.DataFrame, now_utc: datetime):
        """Evaluates M1/M3 Core Momentum with H4 Strong TrendNet + SM1 >= 0.38 Composite Overlays."""
        cfg = self.get_config().get("M1_M3", {})
        if not cfg.get("ENABLED", False):
            return

        # Check existing positions or cooldown
        has_pos = len([p for p in (mt5.positions_get(symbol=SYMBOL) or []) if p.magic == MAGIC_M1M3]) > 0
        if has_pos or (time.time() < self.cooldowns["M1_M3"]):
            return

        # Market Hours Guard: Weekend / Closed
        is_open, mkt_reason, _ = is_market_open(SYMBOL, now_utc)
        if not is_open:
            return

        # Surgical Session Gate: 23:00 to 19:00 UTC (Tokyo, London & NY Active Flow)
        # Bypasses 19:00 NY floor close & 21:00-22:00 daily rollover spread widening
        h_utc = now_utc.hour
        blackout_hours = cfg.get("SESSION_BLACKOUT_HOURS", [19, 21, 22])
        if h_utc in blackout_hours:
            log(f"[M1+M3 FILTER] Signal blocked by Blackout Gate: Hour {h_utc} in {blackout_hours} UTC.")
            return

        latest_row_df = df.iloc[-1:]

        # 1. M1 Momentum Conviction: P(M1) >= 0.54 for Long, <= 0.46 for Short
        from analysis.simulation_engine import compute_ml_probabilities, compute_model3_probabilities
        p_m1 = float(compute_ml_probabilities(df, SYMBOL, "M15")[-1])
        long_thr = float(cfg.get("LONG_THRESH", 0.54))
        short_thr = float(cfg.get("SHORT_THRESH", 0.46))

        long_candidate = (p_m1 >= long_thr)
        short_candidate = (p_m1 <= short_thr)

        if not (long_candidate or short_candidate):
            return

        side = "BUY" if long_candidate else "SELL"

        # 2. M3 Macro Gate >= 0.50 (Option 1 Zero-Overlap Challenger Veto)
        trade_dir = 1 if long_candidate else -1
        p_m3 = float(compute_model3_probabilities(df, SYMBOL, direction=trade_dir, timeframe="M15")[-1])
        m3_thr = float(cfg.get("M3_GATE_THRESH", 0.50))
        if p_m3 < m3_thr:
            log(f"[M1+M3 FILTER] {side} signal blocked by M3 Macro Gate: P(M3)={p_m3:.3f} < {m3_thr:.2f}")
            return

        # 3. Overlay 1: H4 Strong TrendNet (P(H4) >= 0.53 for Long, <= 0.47 for Short)
        if cfg.get("ENABLE_H4_SNIPER_OVERLAY", True):
            p_h4 = self._get_live_p_h4(latest_row_df)
            h4_bull_thr = float(cfg.get("H4_BULL_THRESH", 0.53))
            h4_bear_thr = float(cfg.get("H4_BEAR_THRESH", 0.47))
            if side == "BUY" and p_h4 < h4_bull_thr:
                log(f"[M1+M3 FILTER] BUY signal vetoed by H4 TrendNet: P(H4)={p_h4:.3f} < {h4_bull_thr:.2f}")
                return
            if side == "SELL" and p_h4 > h4_bear_thr:
                log(f"[M1+M3 FILTER] SELL signal vetoed by H4 TrendNet: P(H4)={p_h4:.3f} > {h4_bear_thr:.2f}")
                return

        # 4. Overlay 2: SM1 Swing Alpha >= 0.38
        if cfg.get("ENABLE_SM1_OVERLAY", True):
            p_sm1_l = float(self.sm1_long.predict_proba(latest_row_df[self.sm1_cfg["sm1_features"]].values)[0, 1])
            p_sm1_s = float(self.sm1_short.predict_proba(latest_row_df[self.sm1_cfg["sm1_features"]].values)[0, 1])
            p_sm1 = p_sm1_l if side == "BUY" else p_sm1_s
            sm1_thr = float(cfg.get("SM1_THRESH", 0.38))
            if p_sm1 < sm1_thr:
                log(f"[M1+M3 FILTER] {side} signal vetoed by SM1 Swing Alpha: P(SM1)={p_sm1:.3f} < {sm1_thr:.2f}")
                return

        # 5. Overlay 3: Dynamic Drag Filter (USDJPY Synthetic Cross Momentum Gate)
        if cfg.get("ENABLE_UJ_MOMENTUM_FILTER", True):
            uj_ret4 = float(latest_row_df.get("uj_ret4", pd.Series([0.0])).iloc[0])
            uj_thr = float(cfg.get("UJ_MOMENTUM_THR", -0.0005))
            if side == "BUY" and uj_ret4 < uj_thr:
                log(f"[M1+M3 FILTER] BUY signal vetoed by USDJPY Drag: uj_ret4={uj_ret4:.5f} < {uj_thr:.5f}")
                return
            elif side == "SELL" and uj_ret4 > -uj_thr:
                log(f"[M1+M3 FILTER] SELL signal vetoed by USDJPY Drag: uj_ret4={uj_ret4:.5f} > {-uj_thr:.5f}")
                return

        # 6. Overlay 4: Master Anti-Falling-Knife & Macro Structural Shield (Remedy 2)
        if cfg.get("ENABLE_FALLING_KNIFE_GUARD", True):
            dist_h1 = float(latest_row_df.get("dist_h1_ema50_atr", pd.Series([0.0])).iloc[0])
            dist_d1 = float(latest_row_df.get("dist_d1_ema50_atr", pd.Series([0.0])).iloc[0])
            max_h1_dist = float(cfg.get("MAX_H1_EMA50_DIST_ATR", -2.0))
            max_d1_dist = float(cfg.get("MAX_D1_EMA50_DIST_ATR", -1.5))

            if side == "BUY":
                if dist_h1 < max_h1_dist:
                    log(f"[M1+M3 FILTER] BUY signal vetoed by H1 Falling-Knife Guard: dist_h1={dist_h1:.2f} < {max_h1_dist:.2f} ATR")
                    return
                if dist_d1 < max_d1_dist:
                    log(f"[M1+M3 FILTER] BUY signal vetoed by D1 Macro Trend Shield: dist_d1={dist_d1:.2f} < {max_d1_dist:.2f} ATR")
                    return
            elif side == "SELL":
                if dist_h1 > -max_h1_dist:
                    log(f"[M1+M3 FILTER] SELL signal vetoed by H1 Overextension Guard: dist_h1={dist_h1:.2f} > {-max_h1_dist:.2f} ATR")
                    return
                if dist_d1 > -max_d1_dist:
                    log(f"[M1+M3 FILTER] SELL signal vetoed by D1 Macro Trend Shield: dist_d1={dist_d1:.2f} > {-max_d1_dist:.2f} ATR")
                    return

        # =====================================================================
        # ALL GATES PASSED: EXECUTE M1/M3 ORDER (SL: 30p, TP: 60p - 1:2.0 R:R)
        # =====================================================================
        tick = mt5.symbol_info_tick(SYMBOL)
        sym_info = mt5.symbol_info(SYMBOL)
        acc = mt5.account_info()
        if not tick or not sym_info or not acc:
            return

        equity = float(acc.equity)
        pip_val = (sym_info.trade_tick_value / sym_info.trade_tick_size) * 0.01

        target_mode = cfg.get("TARGET_MODE", "DYNAMIC_ATR")
        if target_mode == "DYNAMIC_ATR":
            atr_val = float(df["atr_15"].iloc[-1]) if "atr_15" in df else 0.15
            sl_mult = float(cfg.get("SL_ATR_MULT", 2.5))
            tp_mult = float(cfg.get("TP_ATR_MULT", 5.0))
            min_sl_pips = float(cfg.get("MIN_SL_PIPS", 45.0))
            sl_pips = max(min_sl_pips, round(sl_mult * atr_val * PIP_MULT, 1))
            tp_pips = max(round(min_sl_pips * (tp_mult / max(sl_mult, 0.1)), 1), round(tp_mult * atr_val * PIP_MULT, 1))
        else:
            sl_pips = float(cfg.get("SL_PIPS", 30.0))
            tp_pips = float(cfg.get("TP_PIPS", 60.0))
        risk_pct = float(cfg.get("RISK_PCT", 1.0))

        lot = round(max(0.01, min((equity * (risk_pct / 100.0)) / (sl_pips * pip_val), 10.0)), 2)

        p0 = tick.ask if side == "BUY" else tick.bid
        order_type = mt5.ORDER_TYPE_BUY if side == "BUY" else mt5.ORDER_TYPE_SELL

        if side == "BUY":
            sl = round(p0 - (sl_pips / PIP_MULT), 3)
            tp = round(p0 + (tp_pips / PIP_MULT), 3)
        else:
            sl = round(p0 + (sl_pips / PIP_MULT), 3)
            tp = round(p0 - (tp_pips / PIP_MULT), 3)

        log(f"⚡ [M1+M3 TRIGGER CONFIRMED] {side} | P(M1): {p_m1:.3f} | P(M3): {p_m3:.3f} | Lot: {lot}")

        req = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": SYMBOL,
            "volume": float(lot),
            "type": order_type,
            "price": p0,
            "sl": sl,
            "tp": tp,
            "deviation": 10,
            "magic": MAGIC_M1M3,
            "comment": f"ANT GBPJPY M1M3 ({risk_pct}%)",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": get_filling_mode(SYMBOL),
        }
        if not is_open:
            log(f"[MARKET GUARD] Blocked {side} order execution: {mkt_reason}")
            return
        res = send_guarded_entry_order(req, log)
        ticket = res.order if (res and res.retcode == mt5.TRADE_RETCODE_DONE) else None
        if ticket:
            log(f"   ✅ M1+M3 {side} Order FILLED! Ticket #{ticket} @ {p0:.3f} | SL: {sl:.3f} | TP: {tp:.3f} (1:2.0 R:R)")
            self.active_tickets["M1_M3"] = ticket
        else:
            log(f"   ❌ M1+M3 {side} Order FAILED: {getattr(res, 'comment', 'Unknown')}")

    # =========================================================================
    # 3. SUB-ENGINE 3: 5-TIER HYBRID MTF SNIPER (SYMMETRIC ELITE 4 + WALL SHIELD ON)
    # =========================================================================
    def evaluate_sniper(self, row: pd.Series, p0: float, p_m1: float, now_utc: datetime, equity: float):
        cfg = self.get_config().get("M15_SNIPER", {})
        if not cfg.get("ENABLED", True):
            return

        b = self.mtf_bundle
        p_d1 = float(b["clf_d1"].predict_proba(row[b["d1_features"]].values.reshape(1, -1))[0, 1])
        p_h4 = float(b["clf_h4"].predict_proba(row[b["h4_features"]].values.reshape(1, -1))[0, 1])
        p_h1 = float(b["clf_h1"].predict_proba(row[b["h1_features"]].values.reshape(1, -1))[0, 1])
        p_m15 = float(b["clf_m15"].predict_proba(row[b["m15_features"]].values.reshape(1, -1))[0, 1])

        d1_dir = "BULL" if p_d1 >= 0.50 else "BEAR"
        h4_dir = "BULL" if p_h4 >= 0.50 else "BEAR"
        h1_dir = "BULL" if p_h1 >= 0.50 else "BEAR"
        m15_dir = "BULL" if p_m15 >= 0.50 else "BEAR"
        current_state = f"{d1_dir}_{h4_dir}_{h1_dir}_{m15_dir}"

        # Manage existing active sniper limits & positions with rolling alpha
        self.manage_sniper_setup(p_m1)

        has_open_sniper = len([p for p in (mt5.positions_get(symbol=SYMBOL) or []) if p.magic in [MAGIC_SNIPER_MKT, MAGIC_SNIPER_LMT]]) > 0
        has_pending_sniper = len([o for o in (mt5.orders_get(symbol=SYMBOL) or []) if o.magic == MAGIC_SNIPER_LMT]) > 0

        if has_open_sniper or has_pending_sniper or (time.time() < self.cooldowns["SNIPER"]):
            self.prev_sniper_state = current_state
            return

        is_open, mkt_reason, _ = is_market_open(SYMBOL, now_utc)
        if not is_open:
            self.prev_sniper_state = current_state
            return

        # Check Transition Triggers (Configurable 5-Tier MTF Symmetric Elite 4 Engine)
        trig_bull_bull_bull = (self.prev_sniper_state == "BULL_BULL_BULL_BEAR" and current_state == "BULL_BULL_BULL_BULL") and cfg.get("ENABLE_BULL_BULL_BULL_LONG", True)
        trig_bear_bear_bear = (self.prev_sniper_state == "BEAR_BEAR_BEAR_BULL" and current_state == "BEAR_BEAR_BEAR_BEAR") and cfg.get("ENABLE_BEAR_BEAR_BEAR_SHORT", True)
        trig_bull_bull_bear = (self.prev_sniper_state == "BULL_BULL_BEAR_BEAR" and current_state == "BULL_BULL_BEAR_BULL") and cfg.get("ENABLE_BULL_BULL_BEAR_LONG", True)
        trig_bear_bear_bull = (self.prev_sniper_state == "BEAR_BEAR_BULL_BULL" and current_state == "BEAR_BEAR_BULL_BEAR") and cfg.get("ENABLE_BEAR_BEAR_BULL_SHORT", True)

        trade_side = None
        sig_name = None

        if trig_bull_bull_bull:
            trade_side = "BUY"
            sig_name = "M15 Turn Long: BULL_BULL_BULL (Full Trend Alignment Long)"
        elif trig_bear_bear_bear:
            trade_side = "SELL"
            sig_name = "M15 Turn Short: BEAR_BEAR_BEAR (Full Trend Alignment Short)"
        elif trig_bull_bull_bear:
            trade_side = "BUY"
            sig_name = "M15 Turn Long: BULL_BULL_BEAR (H1 Pullback Bull Resumption - Top Performer +55.6R OOS)"
        elif trig_bear_bear_bull:
            trade_side = "SELL"
            sig_name = "M15 Turn Short: BEAR_BEAR_BULL (H1 Pullback Bear Resumption)"

        if trade_side:
            log(f"🎯 GBP/JPY 5-TIER SNIPER SIGNAL DETECTED: {sig_name}")

            # 1. Global Sunday Reopen Blackout (Until Monday 00:00:00 UTC)
            dow = now_utc.weekday()
            if dow == 6 or (dow == 0 and now_utc.hour < 0):
                log(f"[SNIPER VETO] Global Sunday Reopen Blackout Active")
                return

            # 2. Friday Pre-Liquidation Cutoff (15:30 NY)
            if is_friday_pre_liquidation_cutoff(now_utc):
                log(f"[SNIPER VETO] Friday Pre-Liquidation Cutoff (>= 15:30 NY)")
                return

            # 3. Session Gate: 07:00 to 16:30 UTC
            h_utc = now_utc.hour
            m_utc = now_utc.minute
            time_decimal = h_utc + m_utc / 60.0
            session_start = float(cfg.get("SESSION_START_UTC", 7))
            session_end = float(cfg.get("SESSION_END_UTC", 16)) + float(cfg.get("SESSION_END_MIN_UTC", 30)) / 60.0
            session_pass = (session_start <= time_decimal <= session_end)

            # 4. High Conviction M1 Filter: BUY >= 0.60 / SELL <= 0.40
            m1_long_thr = float(cfg.get("M1_LONG_MIN_PROB", 0.60))
            m1_short_thr = float(cfg.get("M1_SHORT_MAX_PROB", 0.40))
            m1_pass = (p_m1 >= m1_long_thr) if trade_side == "BUY" else (p_m1 <= m1_short_thr)

            # 5. Daily 200 EMA Wall Shield (ENABLED by default on GBP/JPY with 1.0 ATR buffer)
            d1_200_dist = float(row.get("dist_d1_ema200_atr", 0.0))
            shield_enabled = cfg.get("D1_200_EMA_WALL_SHIELD", True)
            wall_buf = float(cfg.get("D1_200_EMA_WALL_BUFFER_ATR", 1.0))
            shield_block = False
            if shield_enabled:
                if trade_side == "BUY" and (-wall_buf <= d1_200_dist <= 0.0):
                    shield_block = True
                elif trade_side == "SELL" and (0.0 <= d1_200_dist <= wall_buf):
                    shield_block = True

            if not session_pass:
                log(f"[SNIPER VETO] Outside active session window ({h_utc:02d}:{m_utc:02d} UTC - Allowed: 07:00-16:30 UTC)")
            elif not m1_pass:
                log(f"[SNIPER VETO] M1 High Conviction filter failed: P(M1)={p_m1:.3f} (Required: {'≥ 0.60' if trade_side=='BUY' else '≤ 0.40'})")
            elif shield_block:
                log(f"[SNIPER VETO] Daily 200 EMA Wall Shield Block: dist={d1_200_dist:.2f} ATR (Shield active on GBPJPY to avoid mean-reversion rejections)")
            else:
                atr_val = float(row.get("atr_15", 0.15))
                self.execute_sniper_split_entry(p0, trade_side, sig_name, equity, cfg, atr_val=atr_val)

        self.prev_sniper_state = current_state

    def execute_sniper_split_entry(self, p0: float, side: str, sig_name: str, equity: float, cfg: dict, atr_val: float = 0.15):
        tick = mt5.symbol_info_tick(SYMBOL)
        if not tick:
            return

        target_mode = cfg.get("TARGET_MODE", "DYNAMIC_ATR")
        if target_mode == "DYNAMIC_ATR":
            atr_pips = atr_val * PIP_MULT
            sl_mult = float(cfg.get("SL_ATR_MULT", 1.5))
            tp_mult = float(cfg.get("TP_ATR_MULT", 4.5))
            lmt_mult = float(cfg.get("LIMIT_ATR_MULT", 0.3))
            sl_pips_mkt = max(10.0, round(sl_mult * atr_pips, 1))
            tp_pips_mkt = max(30.0, round(tp_mult * atr_pips, 1))
            sl_pips_lmt = max(8.0, round((sl_mult * 0.85) * atr_pips, 1))
            tp_pips_lmt = max(30.0, round((tp_mult * 1.05) * atr_pips, 1))
            lmt_offset = max(3.0, round(lmt_mult * atr_pips, 1))
        else:
            sl_pips_mkt = float(cfg.get("SL_PIPS_MKT", 25.0))
            tp_pips_mkt = float(cfg.get("TP_PIPS_MKT", 75.0))
            sl_pips_lmt = float(cfg.get("SL_PIPS_LMT", 15.0))
            tp_pips_lmt = float(cfg.get("TP_PIPS_LMT", 85.0))
            lmt_offset = float(cfg.get("LIMIT_OFFSET_PIPS", 10.0))

        risk_mkt_dollars = equity * (float(cfg.get("TRANCHE_1_RISK_PCT", 1.0)) / 100.0)
        risk_lmt_dollars = equity * (float(cfg.get("TRANCHE_2_RISK_PCT", 1.0)) / 100.0)

        sym_info = mt5.symbol_info(SYMBOL)
        pip_val = (sym_info.trade_tick_value / sym_info.trade_tick_size) * 0.01 if sym_info else 6.5
        lot_mkt = round(max(0.01, min(risk_mkt_dollars / (sl_pips_mkt * pip_val), 10.0)), 2)
        lot_lmt = round(max(0.01, min(risk_lmt_dollars / (sl_pips_lmt * pip_val), 10.0)), 2)

        # Cap Max Split Volume on Sniper (Restrict total combined volume to max 1.0 lot)
        max_combined_lots = float(cfg.get("MAX_COMBINED_LOTS", 1.00))
        if (lot_mkt + lot_lmt) > max_combined_lots:
            scale = max_combined_lots / (lot_mkt + lot_lmt)
            lot_mkt = round(max(0.01, lot_mkt * scale), 2)
            lot_lmt = round(max(0.01, lot_lmt * scale), 2)
            while (lot_mkt + lot_lmt) > max_combined_lots and lot_lmt > 0.01:
                lot_lmt = round(lot_lmt - 0.01, 2)
            log(f"   🛡️ [VOLUME CAP] Sniper split volume capped to max {max_combined_lots}L (Mkt: {lot_mkt}L, Lmt: {lot_lmt}L)")

        is_buy = (side == "BUY")
        sl_price = round(p0 - (sl_pips_mkt / PIP_MULT), 3) if is_buy else round(p0 + (sl_pips_mkt / PIP_MULT), 3)
        tp_price = round(p0 + (tp_pips_mkt / PIP_MULT), 3) if is_buy else round(p0 - (tp_pips_mkt / PIP_MULT), 3)
        lmt_price = round(p0 - (lmt_offset / PIP_MULT), 3) if is_buy else round(p0 + (lmt_offset / PIP_MULT), 3)

        log(f"⚡ FIRING GBP/JPY 5-TIER SNIPER SPLIT ENTRY: {sig_name}")
        log(f"   Side: {side} | P0: {p0:.3f} | Unified SL: {sl_price:.3f} ({sl_pips_mkt:.1f}p) | Unified TP: {tp_price:.3f} ({tp_pips_mkt:.1f}p)")

        is_open, mkt_reason, _ = is_market_open(SYMBOL)
        if not is_open:
            log(f"[MARKET GUARD] Blocked Sniper order execution: {mkt_reason}")
            return

        # Tranche 1: Market Order (1.0% Risk)
        mkt_type = mt5.ORDER_TYPE_BUY if is_buy else mt5.ORDER_TYPE_SELL
        mkt_price = tick.ask if is_buy else tick.bid
        mkt_req = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": SYMBOL,
            "volume": float(lot_mkt),
            "type": mkt_type,
            "price": mkt_price,
            "sl": sl_price,
            "tp": tp_price,
            "deviation": 10,
            "magic": MAGIC_SNIPER_MKT,
            "comment": "ANT GJ Sniper Mkt (1%)",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": get_filling_mode(SYMBOL),
        }
        res_mkt = send_guarded_entry_order(mkt_req, log)
        mkt_ticket = res_mkt.order if (res_mkt and res_mkt.retcode == mt5.TRADE_RETCODE_DONE) else None
        if mkt_ticket:
            log(f"   ✅ Sniper Tranche 1 (Market 1%) FILLED! Ticket #{mkt_ticket} @ {mkt_price:.3f}")
        else:
            log(f"   ❌ Sniper Tranche 1 FAILED: {getattr(res_mkt, 'comment', 'Unknown')}")

        # Tranche 2: Limit Order (1.0% Risk, Pullback)
        lmt_type = mt5.ORDER_TYPE_BUY_LIMIT if is_buy else mt5.ORDER_TYPE_SELL_LIMIT
        lmt_req = {
            "action": mt5.TRADE_ACTION_PENDING,
            "symbol": SYMBOL,
            "volume": float(lot_lmt),
            "type": lmt_type,
            "price": lmt_price,
            "sl": sl_price,
            "tp": tp_price,
            "deviation": 10,
            "magic": MAGIC_SNIPER_LMT,
            "comment": "ANT GJ Sniper Lmt (1%)",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": get_filling_mode(SYMBOL),
        }
        res_lmt = send_guarded_entry_order(lmt_req, log)
        lmt_ticket = res_lmt.order if (res_lmt and res_lmt.retcode == mt5.TRADE_RETCODE_DONE) else None
        if lmt_ticket:
            log(f"   🎯 Sniper Tranche 2 ({side} Limit 1%) PLACED! Order #{lmt_ticket} @ {lmt_price:.3f}")
        else:
            log(f"   ❌ Sniper Tranche 2 FAILED: {getattr(res_lmt, 'comment', 'Unknown')}")

        self.active_sniper_setup = {
            "p0": p0,
            "side": side,
            "start_time": time.time(),
            "lmt_ticket": lmt_ticket,
            "mkt_ticket": mkt_ticket
        }

    def evaluate_sm1(self, df: pd.DataFrame, now_utc: datetime):
        """Evaluates Option A Peak Precision Asian Breakout + H4 Strong TrendNet + M15 Momentum Bias."""
        cfg = self.get_config().get("SM1", {})
        if not cfg.get("ENABLED", False):
            return

        # Cooldown check
        if time.time() < self.cooldowns["SM1"]:
            return

        # Active position / pending order check
        positions = [p for p in (mt5.positions_get(symbol=SYMBOL) or []) if p.magic in [MAGIC_SM1_MKT, MAGIC_SM1_LMT]]
        limits = [o for o in (mt5.orders_get(symbol=SYMBOL) or []) if o.magic == MAGIC_SM1_LMT]
        if positions or limits:
            return

        # Market Hours Guard: Weekend / Closed
        is_open, mkt_reason, _ = is_market_open(SYMBOL, now_utc)
        if not is_open:
            return

        # 1. London Session Window (07:00 - 12:00 UTC)
        start_utc = int(cfg.get("SESSION_START_UTC", 7))
        end_utc = int(cfg.get("SESSION_END_UTC", 12))
        h_utc = now_utc.hour
        if not (start_utc <= h_utc < end_utc):
            return

        latest_row = df.iloc[-1]
        latest_row_df = df.iloc[-1:]
        cur_close = float(latest_row["close"])

        # 2. Asian Range Compression Check (20p <= range <= 75p)
        min_asian = float(cfg.get("ASIAN_RANGE_MIN_PIPS", 20.0))
        max_asian = float(cfg.get("ASIAN_RANGE_MAX_PIPS", 75.0))
        asian_range = float(latest_row.get("tokyo_range_pips", 50.0))
        if not (min_asian <= asian_range <= max_asian):
            return

        # 3. SM1 Swing Alpha Predictions
        p_sm1_l = float(self.sm1_long.predict_proba(latest_row_df[self.sm1_cfg["sm1_features"]].values)[0, 1])
        p_sm1_s = float(self.sm1_short.predict_proba(latest_row_df[self.sm1_cfg["sm1_features"]].values)[0, 1])
        sm1_thr = float(cfg.get("SM1_THRESH", 0.52))

        long_cand = (p_sm1_l >= sm1_thr)
        short_cand = (p_sm1_s >= sm1_thr)

        if not (long_cand or short_cand):
            return

        side = "BUY" if long_cand else "SELL"
        p_sm1 = p_sm1_l if side == "BUY" else p_sm1_s

        # 4. Macro Gate Check (M3 >= 0.45)
        p_m3 = float(self.m3_bundle["model"].predict_proba(latest_row_df[self.m3_bundle["feature_cols"]].values)[0, 1])
        m3_thr = float(cfg.get("M3_GATE_THRESH", 0.45))
        if p_m3 < m3_thr:
            log(f"[SM1 FILTER] {side} signal vetoed by Macro Gate: P(M3)={p_m3:.3f} < {m3_thr:.2f}")
            return

        # 5. H4 Strong TrendNet Directional Gate
        p_h4 = self._get_live_p_h4(latest_row_df)
        h4_bull_thr = float(cfg.get("H4_BULL_THRESH", 0.53))
        h4_bear_thr = float(cfg.get("H4_BEAR_THRESH", 0.47))
        if side == "BUY" and p_h4 < h4_bull_thr:
            log(f"[SM1 FILTER] Long signal vetoed by H4 Strong TrendNet: P(H4)={p_h4:.3f} < {h4_bull_thr:.2f}")
            return
        if side == "SELL" and p_h4 > h4_bear_thr:
            log(f"[SM1 FILTER] Short signal vetoed by H4 Strong TrendNet: P(H4)={p_h4:.3f} > {h4_bear_thr:.2f}")
            return

        # 6. M15 Momentum Bias Gate (Close > EMA20 for Buy, Close < EMA20 for Sell)
        m15_ema20 = float(latest_row["m15_ema20"])
        if side == "BUY" and cur_close <= m15_ema20:
            log(f"[SM1 FILTER] Long signal vetoed: Close {cur_close:.3f} <= M15 EMA20 {m15_ema20:.3f}")
            return
        if side == "SELL" and cur_close >= m15_ema20:
            log(f"[SM1 FILTER] Short signal vetoed: Close {cur_close:.3f} >= M15 EMA20 {m15_ema20:.3f}")
            return

        # 7. Execute Split Entry
        atr_val = float(latest_row["atr_15"]) if "atr_15" in latest_row else 0.15
        self.execute_sm1_split_entry(side, cur_close, cfg, p_sm1, p_m3, p_h4, atr_val=atr_val)

    def execute_sm1_split_entry(self, side: str, p0: float, cfg: dict, p_sm1: float, p_m3: float, p_h4: float, atr_val: float = 0.15):
        """Executes Option A Split Entry with Dynamic ATR or Fixed Fallbacks."""
        acc = mt5.account_info()
        sym_info = mt5.symbol_info(SYMBOL)
        tick = mt5.symbol_info_tick(SYMBOL)

        if not (acc and sym_info and tick):
            return

        equity = float(acc.equity)
        pip_val = (sym_info.trade_tick_value / sym_info.trade_tick_size) * 0.01

        target_mode = cfg.get("TARGET_MODE", "DYNAMIC_ATR")
        if target_mode == "DYNAMIC_ATR":
            sl_mult = float(cfg.get("SL_ATR_MULT", 1.7))
            tp_mult = float(cfg.get("TP_ATR_MULT", 4.2))
            lmt_mult = float(cfg.get("LIMIT_ATR_MULT", 0.7))
            sl_pips_mkt = max(10.0, round(sl_mult * atr_val * PIP_MULT, 1))
            tp_pips_mkt = max(25.0, round(tp_mult * atr_val * PIP_MULT, 1))
            sl_pips_lmt = max(8.0, round((sl_mult * 0.7) * atr_val * PIP_MULT, 1))
            tp_pips_lmt = max(30.0, round((tp_mult * 1.1) * atr_val * PIP_MULT, 1))
            lmt_offset_pips = max(5.0, round(lmt_mult * atr_val * PIP_MULT, 1))
        else:
            sl_pips_mkt = float(cfg.get("SL_PIPS_MKT", 25.0))
            tp_pips_mkt = float(cfg.get("TP_PIPS_MKT", 62.5))
            sl_pips_lmt = float(cfg.get("SL_PIPS_LMT", 15.0))
            tp_pips_lmt = float(cfg.get("TP_PIPS_LMT", 72.5))
            lmt_offset_pips = float(cfg.get("LIMIT_OFFSET_PIPS", 10.0))

        risk_pct_mkt = float(cfg.get("RISK_PCT_MKT", 0.5))
        risk_pct_lmt = float(cfg.get("RISK_PCT_LMT", 0.5))

        lot_mkt = round(max(0.01, min((equity * (risk_pct_mkt / 100.0)) / (sl_pips_mkt * pip_val), 10.0)), 2)
        lot_lmt = round(max(0.01, min((equity * (risk_pct_lmt / 100.0)) / (sl_pips_lmt * pip_val), 10.0)), 2)

        p_entry = tick.ask if side == "BUY" else tick.bid
        mkt_order_type = mt5.ORDER_TYPE_BUY if side == "BUY" else mt5.ORDER_TYPE_SELL
        lmt_order_type = mt5.ORDER_TYPE_BUY_LIMIT if side == "BUY" else mt5.ORDER_TYPE_SELL_LIMIT

        if side == "BUY":
            mkt_sl = round(p_entry - (sl_pips_mkt / PIP_MULT), 3)
            mkt_tp = round(p_entry + (tp_pips_mkt / PIP_MULT), 3)
            lmt_price = round(p_entry - (lmt_offset_pips / PIP_MULT), 3)
            lmt_sl = round(lmt_price - (sl_pips_lmt / PIP_MULT), 3)
            lmt_tp = round(lmt_price + (tp_pips_lmt / PIP_MULT), 3)
        else:
            mkt_sl = round(p_entry + (sl_pips_mkt / PIP_MULT), 3)
            mkt_tp = round(p_entry - (tp_pips_mkt / PIP_MULT), 3)
            lmt_price = round(p_entry + (lmt_offset_pips / PIP_MULT), 3)
            lmt_sl = round(lmt_price + (sl_pips_lmt / PIP_MULT), 3)
            lmt_tp = round(lmt_price - (tp_pips_lmt / PIP_MULT), 3)

        log(f"⚡ [SM1 SWING TRIGGER CONFIRMED] {side} | P(SM1): {p_sm1:.3f} | P(M3): {p_m3:.3f} | P(H4): {p_h4:.3f}")

        is_open, mkt_reason, _ = is_market_open(SYMBOL)
        if not is_open:
            log(f"[MARKET GUARD] Blocked SM1 order execution: {mkt_reason}")
            return

        # Send Tranche 1: Market Order
        mkt_req = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": SYMBOL,
            "volume": float(lot_mkt),
            "type": mkt_order_type,
            "price": p_entry,
            "sl": mkt_sl,
            "tp": mkt_tp,
            "deviation": 10,
            "magic": MAGIC_SM1_MKT,
            "comment": f"ANT GBPJPY SM1 Mkt ({risk_pct_mkt}%)",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": get_filling_mode(SYMBOL),
        }
        res_mkt = send_guarded_entry_order(mkt_req, log)
        mkt_ticket = res_mkt.order if (res_mkt and res_mkt.retcode == mt5.TRADE_RETCODE_DONE) else None
        if mkt_ticket:
            log(f"   ✅ SM1 Tranche 1 (Market {risk_pct_mkt}%) FILLED! Ticket #{mkt_ticket} @ {p_entry:.3f} | SL: {mkt_sl:.3f} | TP: {mkt_tp:.3f} (R:R 1:2.5)")
        else:
            log(f"   ❌ SM1 Tranche 1 FAILED: {getattr(res_mkt, 'comment', 'Unknown')}")

        # Send Tranche 2: Limit Order (-10p pullback limit)
        lmt_req = {
            "action": mt5.TRADE_ACTION_PENDING,
            "symbol": SYMBOL,
            "volume": float(lot_lmt),
            "type": lmt_order_type,
            "price": lmt_price,
            "sl": lmt_sl,
            "tp": lmt_tp,
            "deviation": 10,
            "magic": MAGIC_SM1_LMT,
            "comment": f"ANT GBPJPY SM1 Lmt ({risk_pct_lmt}%)",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": get_filling_mode(SYMBOL),
        }
        res_lmt = send_guarded_entry_order(lmt_req, log)
        lmt_ticket = res_lmt.order if (res_lmt and res_lmt.retcode == mt5.TRADE_RETCODE_DONE) else None
        if lmt_ticket:
            log(f"   🎯 SM1 Tranche 2 (Limit {risk_pct_lmt}%) PLACED! Order #{lmt_ticket} @ {lmt_price:.3f} | SL: {lmt_sl:.3f} | TP: {lmt_tp:.3f} (R:R 1:4.8)")
        else:
            log(f"   ❌ SM1 Tranche 2 FAILED: {getattr(res_lmt, 'comment', 'Unknown')}")

        self.active_sm1_setup = {
            "p0": p_entry,
            "side": side,
            "start_time": time.time(),
            "lmt_ticket": lmt_ticket
        }

    # =========================================================================
    # 4. SUB-ENGINE 4: EARLY EXPANSION IGNITION (EEI) CHOICE A (MAGIC: 777485)
    # =========================================================================
    def evaluate_eei(self, bars: pd.DataFrame, now_utc: datetime, equity: float):
        cfg = self.get_config().get("EEI_EARLY_IGNITION", {})
        if not cfg.get("ENABLED", True):
            return

        # [NEW] NY Afternoon Deadzone Block (16:00 - 19:00 UTC)
        if 16 <= now_utc.hour < 19:
            return
            
        # [NEW] Mean-Reversion Guard (Block if distance from M15 EMA50 > 0.8 ATR)
        if len(bars) > 50:
            import numpy as np
            last_c = float(bars['close'].iloc[-1])
            ema50 = float(bars['close'].ewm(span=50).mean().iloc[-1])
            tr = np.maximum(bars['high'] - bars['low'], np.maximum(abs(bars['high'] - bars['close'].shift()), abs(bars['low'] - bars['close'].shift())))
            atr14 = float(tr.rolling(14).mean().iloc[-1])
            dist_atr = abs(last_c - ema50) / (atr14 + 1e-9)
            if dist_atr > 0.8:
                return


        # Check existing positions with MAGIC_EEI
        positions = [p for p in (mt5.positions_get(symbol=SYMBOL) or []) if p.magic == MAGIC_EEI]
        if positions:
            pos = positions[0]
            self.active_tickets["EEI"] = pos.ticket
            tick = mt5.symbol_info_tick(SYMBOL)
            cur_ts = tick.time if (tick and tick.time > 0) else time.time()
            elapsed_sec = get_position_elapsed_seconds(pos, cur_ts)
            bars_held = int(elapsed_sec // 900)
            max_hold = int(cfg.get("MAX_HOLD_BARS", 24))

            cd_bars = int(cfg.get("POST_EXIT_COOLDOWN_BARS", 1))
            cooldown_sec = cd_bars * 900

            # Max-hold expiry exit (24 bars = 6 hours)
            if bars_held >= max_hold:
                log(f"[EEI EXPIRY] Ticket #{pos.ticket} held {bars_held}/{max_hold} bars ({bars_held*15//60}h). Liquidating at market.")
                close_mt5_position(pos.ticket)
                self.cooldowns["EEI"] = activate_cooldown(SYMBOL, "EEI", cooldown_sec)
                self.active_tickets["EEI"] = None
                return
            return
        elif self.active_tickets.get("EEI") is not None:
            # Position was closed by TP or SL
            closed_ticket = self.active_tickets["EEI"]
            cd_bars = int(cfg.get("POST_EXIT_COOLDOWN_BARS", 1))
            cooldown_sec = cd_bars * 900
            self.cooldowns["EEI"] = activate_cooldown(SYMBOL, "EEI", cooldown_sec)
            expiry_t = datetime.fromtimestamp(self.cooldowns["EEI"]).strftime("%H:%M:%S")
            log(f"⏸️ [EEI COOLDOWN ACTIVATED] Position #{closed_ticket} closed (TP/SL). Post-exit cooldown active for {cd_bars} bar ({cooldown_sec//60} min) until {expiry_t}.")
            self.active_tickets["EEI"] = None

        # Cooldown check
        cd_rem = max(0.0, self.cooldowns["EEI"] - time.time())
        if cd_rem > 0:
            return

        # Market Hours Guard
        is_open, mkt_reason, _ = is_market_open(SYMBOL, now_utc)
        if not is_open:
            return

        # Global Sunday Reopen Blackout (Until Monday 00:00:00 UTC)
        dow = now_utc.weekday()
        if dow == 6 or (dow == 0 and now_utc.hour < 0):
            return

        # Friday Pre-Liquidation cutoff (15:30 NY prior to 15:45 NY auto-liquidation)
        if is_friday_pre_liquidation_cutoff(now_utc):
            return

        cut = float(cfg.get("MODEL_CUTOFF", 0.20))
        self.eei_detector.enable_h4_filter = cfg.get("ENABLE_H4_TRENDNET_FILTER", True)
        self.eei_detector.h4_bull_thresh = float(cfg.get("H4_BULL_THRESH", 0.50))
        self.eei_detector.h4_bear_thresh = float(cfg.get("H4_BEAR_THRESH", 0.50))
        self.eei_detector.m1_edge_threshold = float(cfg.get("M1_EDGE_CUTOFF", 60.0))
        eval_res = self.eei_detector.evaluate_live_candle(bars, now_utc, threshold_override=cut)

        sig = eval_res.get("signal")
        if sig in ["BUY", "SELL"]:
            side = sig
            p0 = eval_res["current_price"]
            sl = eval_res["suggested_sl"]
            tp = eval_res["suggested_tp"]
            sl_dist = eval_res["sl_dist"]
            tp_dist = eval_res["tp_dist"]

            tick = mt5.symbol_info_tick(SYMBOL)
            if not tick:
                return

            is_buy = (side == "BUY")
            entry_price = tick.ask if is_buy else tick.bid

            # Sizing: 1.0% Risk of Equity
            risk_pct = float(cfg.get("RISK_PCT", 1.0))
            risk_dollars = equity * (risk_pct / 100.0)
            sl_pips = max(5.0, sl_dist * PIP_MULT)
            sym_info = mt5.symbol_info(SYMBOL)
            pip_val = (sym_info.trade_tick_value / sym_info.trade_tick_size) * 0.01 if sym_info else 6.5
            lot = round(max(0.01, min(risk_dollars / (sl_pips * pip_val), 10.0)), 2)

            order_type = mt5.ORDER_TYPE_BUY if is_buy else mt5.ORDER_TYPE_SELL

            req = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": SYMBOL,
                "volume": float(lot),
                "type": order_type,
                "price": entry_price,
                "sl": sl,
                "tp": tp,
                "deviation": 10,
                "magic": MAGIC_EEI,
                "comment": f"ANT GJ EEI ({risk_pct}%)",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": get_filling_mode(SYMBOL),
            }

            res = send_guarded_entry_order(req, log)
            if res and res.retcode == mt5.TRADE_RETCODE_DONE:
                log(f"⚡ EXECUTION SUCCESS [EEI]: {side} {lot} lots @ {entry_price:.3f} | SL: {sl:.3f} ({sl_pips:.1f}p) | TP: {tp:.3f} | P(4.5ATR)={eval_res['prob']:.3f} | M1 Edge={eval_res['m1_edge']:.1f}% | Ticket #{res.order}")
                self.active_tickets["EEI"] = res.order
                self.eei_detector.mark_swing_signaled(eval_res["swing_origin_time"])
            else:
                err = res.comment if res else mt5.last_error()
                log(f"❌ EXECUTION FAILED [EEI]: {err}")

    def update_telemetry(self, df: pd.DataFrame, p_m3: float, p_sm1_l: float, p_sm1_s: float, p_sm3: float, state_str: str):
        try:
            positions = [p for p in (mt5.positions_get(symbol=SYMBOL) or []) if p.magic in ALL_MAGICS]
            m1m3_pos = [p for p in positions if p.magic == MAGIC_M1M3]
            sniper_pos = [p for p in positions if p.magic in [MAGIC_SNIPER_MKT, MAGIC_SNIPER_LMT]]
            sm1_pos = [p for p in positions if p.magic in [MAGIC_SM1_MKT, MAGIC_SM1_LMT]]
            eei_pos = [p for p in positions if p.magic == MAGIC_EEI]
            sniper_limits = [o for o in (mt5.orders_get(symbol=SYMBOL) or []) if o.magic == MAGIC_SNIPER_LMT]
            sm1_limits = [o for o in (mt5.orders_get(symbol=SYMBOL) or []) if o.magic == MAGIC_SM1_LMT]

            open_positions_list = []
            for p in positions:
                is_b = (p.type == 0)
                gain_p = (p.price_current - p.price_open) * PIP_MULT if is_b else (p.price_open - p.price_current) * PIP_MULT
                open_positions_list.append({
                    "ticket": p.ticket, "magic": p.magic, "side": "BUY" if is_b else "SELL",
                    "lots": p.volume, "volume": p.volume, "price_open": p.price_open,
                    "price_current": p.price_current, "sl": p.sl, "tp": p.tp,
                    "profit": round(p.profit, 2), "gain_pips": round(gain_p, 1), "pips": round(gain_p, 1)
                })

            now_utc = datetime.now(timezone.utc)
            cfg = self.get_config()
            cd_m1_rem = max(max(0.0, self.cooldowns["M1_M3"] - time.time()), get_remaining_cooldown(SYMBOL, MAGIC_M1M3, 900.0, "M1_M3"))
            cd_m1 = cd_m1_rem > 0
            cd_sn_rem = max(max(0.0, self.cooldowns["SNIPER"] - time.time()), get_remaining_cooldown(SYMBOL, [MAGIC_SNIPER_MKT, MAGIC_SNIPER_LMT], 900.0, "SNIPER"))
            cd_sn = cd_sn_rem > 0
            cd_sm_rem = max(max(0.0, self.cooldowns["SM1"] - time.time()), get_remaining_cooldown(SYMBOL, [MAGIC_SM1_MKT, MAGIC_SM1_LMT], 900.0, "SM1"))
            cd_sm = cd_sm_rem > 0
            cd_eei_rem = max(max(0.0, self.cooldowns["EEI"] - time.time()), get_remaining_cooldown(SYMBOL, [MAGIC_EEI], 900.0, "EEI"))
            cd_eei = cd_eei_rem > 0

            pos_m1_dict = [{"ticket": p.ticket, "side": "BUY" if p.type == 0 else "SELL", "lots": p.volume, "profit": p.profit, "pips": (p.price_current - p.price_open)*PIP_MULT if p.type == 0 else (p.price_open - p.price_current)*PIP_MULT} for p in m1m3_pos]
            pos_sn_dict = [{"ticket": p.ticket, "side": "BUY" if p.type == 0 else "SELL", "lots": p.volume, "profit": p.profit, "pips": (p.price_current - p.price_open)*PIP_MULT if p.type == 0 else (p.price_open - p.price_current)*PIP_MULT} for p in sniper_pos]
            pos_sm_dict = [{"ticket": p.ticket, "side": "BUY" if p.type == 0 else "SELL", "lots": p.volume, "profit": p.profit, "pips": (p.price_current - p.price_open)*PIP_MULT if p.type == 0 else (p.price_open - p.price_current)*PIP_MULT} for p in sm1_pos]
            pos_eei_dict = [{"ticket": p.ticket, "side": "BUY" if p.type == 0 else "SELL", "lots": p.volume, "profit": p.profit, "pips": (p.price_current - p.price_open)*PIP_MULT if p.type == 0 else (p.price_open - p.price_current)*PIP_MULT} for p in eei_pos]

            orders_sn_dict = [{"ticket": o.ticket, "side": "BUY LIMIT" if o.type == 2 else "SELL LIMIT", "price_open": o.price_open} for o in sniper_limits]

            # Compute M1 prob
            latest_row_df = df.iloc[-1:]
            try:
                p_m1 = float(self.m1_bundle["model"].predict_proba(latest_row_df[self.m1_bundle["feature_cols"]].values)[0, 1])
            except Exception:
                p_m1 = 0.50

            diag_m1 = evaluate_m1_m3_diagnostics(
                SYMBOL, cfg.get("M1_M3", {}), now_utc, p_m1, p_m3,
                cooldown_active=cd_m1, cooldown_rem_sec=cd_m1_rem, open_pos=pos_m1_dict
            )
            diag_sniper = evaluate_sniper_diagnostics(
                SYMBOL, cfg.get("M15_SNIPER", {}), now_utc, state_str,
                cooldown_active=cd_sn, cooldown_rem_sec=cd_sn_rem, open_pos=pos_sn_dict,
                pending_orders=orders_sn_dict
            )
            diag_sm1 = evaluate_sm1_diagnostics(
                SYMBOL, cfg.get("SM1", {}), now_utc, p_sm1_l=p_sm1_l, p_sm1_s=p_sm1_s, p_sm3=p_sm3,
                is_l_sweep=False, is_s_sweep=False, cooldown_active=cd_sm, cooldown_rem_sec=cd_sm_rem,
                open_pos=pos_sm_dict
            )

            # EEI Choice A Diagnostics
            eval_eei = self.eei_detector.evaluate_live_candle(df, now_utc)
            diag_eei = {
                "engine": "EEI_EARLY_IGNITION",
                "strategy": "EARLY_EXPANSION_IGNITION_CHOICE_A",
                "enabled": cfg.get("EEI_EARLY_IGNITION", {}).get("ENABLED", False),
                "magic": MAGIC_EEI,
                "prob_4_5atr": round(eval_eei.get("prob", 0.0), 4),
                "model_cutoff": float(cfg.get("EEI_EARLY_IGNITION", {}).get("MODEL_CUTOFF", 0.20)),
                "m1_edge": round(eval_eei.get("m1_edge", 0.0), 1),
                "m1_edge_min": float(cfg.get("EEI_EARLY_IGNITION", {}).get("M1_EDGE_CUTOFF", 60.0)),
                "in_detection_zone": eval_eei.get("in_zone", False),
                "dist_from_origin_atr": round(eval_eei.get("dist_atr", 0.0), 2),
                "bars_from_origin": eval_eei.get("bars_from_origin", 0),
                "swing_direction": eval_eei.get("direction", "NONE"),
                "signal": eval_eei.get("signal"),
                "reason": eval_eei.get("reason"),
                "sl_atr_mult": float(cfg.get("EEI_EARLY_IGNITION", {}).get("SL_ATR_MULT", 1.10)),
                "tp_atr_mult": float(cfg.get("EEI_EARLY_IGNITION", {}).get("TP_ATR_MULT", 3.50)),
                "cooldown_active": cd_eei,
                "cooldown_rem_sec": round(cd_eei_rem, 1),
                "open_position": pos_eei_dict[0] if pos_eei_dict else None
            }

            tick = mt5.symbol_info_tick(SYMBOL)
            spot = tick.bid if tick else float(df["close"].iloc[-1])
            atr_pips = float(df["m15_atr"].iloc[-1]) * PIP_MULT if "m15_atr" in df.columns else 12.0

            data = {
                "timestamp": now_utc.isoformat(),
                "symbol": SYMBOL,
                "spot": round(spot, 3),
                "atr_pips": round(atr_pips, 1),
                "mtf_state": state_str,
                "engines": {
                    "M1_M3": diag_m1,
                    "M15_SNIPER": diag_sniper,
                    "SM1": diag_sm1,
                    "EEI": diag_eei
                },
                "open_positions": open_positions_list,
                "breakeven_protection": "PERMANENTLY_DISABLED_BY_DESIGN"
            }
            write_telemetry_file(SYMBOL, data)
        except Exception:
            pass

    def run(self):
        log("=================================================================")
        log("🚀 GBP/JPY QUAD-ENGINE PRODUCTION TRADING PORTFOLIO ACTIVE")
        log("   Engine 1: M1/M3 Core Momentum (H4 Strong + SM1 >= 0.38 Overlay)")
        log("   Engine 2: 5-Tier Hybrid MTF Calibrated Elite 4 (Shielded)")
        log("             Setups: BULL_BULL_BULL, BEAR_BEAR_BEAR, BULL_BULL_BEAR, BEAR_BEAR_BULL")
        log("             High Conviction Gate: P(M1) >= 0.60 / <= 0.40")
        log("             Daily 200 EMA Wall Shield: ENABLED (1.0x ATR buffer)")
        log("             Target Geometry: 1.5x SL / 4.5x TP / 32-bar max hold")
        log("   Engine 3: SM1 Swing Alpha Engine (Asian Breakout + H4 Strong + M15)")
        log("   Engine 4: Early Expansion Ignition Choice A (Magic: 777485 | 1.10x SL / 3.50x TP)")
        log("   Breakeven Protection: PERMANENTLY DISABLED BY DESIGN")
        log("=================================================================")

        is_first_run = True
        while True:
            try:
                cfg = self.get_config()
                if not cfg.get("DEPLOYED", False):
                    time.sleep(10)
                    continue

                quick_bars = fetch_candles(SYMBOL, timeframe=mt5.TIMEFRAME_M15, count=2)
                if quick_bars is None or len(quick_bars) < 2:
                    time.sleep(10)
                    continue

                latest_bar_time = quick_bars.iloc[-1]["time"]
                is_new_bar = (self.last_evaluated_bar_time != latest_bar_time) or is_first_run

                if is_new_bar:
                    is_first_run = False
                    self.last_evaluated_bar_time = latest_bar_time

                    df = self.compute_latest_features()
                    if df is None or len(df) < 20:
                        time.sleep(10)
                        continue

                    self.cached_df = df
                    latest_row = df.iloc[-1]
                    cur_close = float(latest_row["close"])
                    now_utc = datetime.now(timezone.utc)
                    acc = mt5.account_info()
                    equity = float(acc.equity) if acc else 10000.0

                    # Compute M1 Microstructure Momentum
                    p_m1_arr = compute_ml_probabilities(df, SYMBOL, "M15")
                    p_m1 = float(p_m1_arr[-1]) if len(p_m1_arr) > 0 else 0.50

                    # Compute Multi-Timeframe Slice & 5-Tier State Predictions
                    mtf_df = self.compute_mtf_live_slice()
                    latest_mtf_row = mtf_df.iloc[-1]
                    p_d1 = float(self.mtf_bundle["clf_d1"].predict_proba(latest_mtf_row[self.mtf_bundle["d1_features"]].values.reshape(1, -1))[0, 1])
                    p_h4 = float(self.mtf_bundle["clf_h4"].predict_proba(latest_mtf_row[self.mtf_bundle["h4_features"]].values.reshape(1, -1))[0, 1])
                    self._latest_p_h4 = p_h4
                    p_h1 = float(self.mtf_bundle["clf_h1"].predict_proba(latest_mtf_row[self.mtf_bundle["h1_features"]].values.reshape(1, -1))[0, 1])
                    p_m15 = float(self.mtf_bundle["clf_m15"].predict_proba(latest_mtf_row[self.mtf_bundle["m15_features"]].values.reshape(1, -1))[0, 1])

                    d1_b = "BULL" if p_d1 >= 0.50 else "BEAR"
                    h4_b = "BULL" if p_h4 >= 0.50 else "BEAR"
                    h1_b = "BULL" if p_h1 >= 0.50 else "BEAR"
                    m15_b = "BULL" if p_m15 >= 0.50 else "BEAR"
                    state_str = f"{d1_b}_{h4_b}_{h1_b}_{m15_b}"

                    # Predictions for telemetry
                    latest_row_df = df.iloc[-1:]
                    p_m3 = float(self.m3_bundle["model"].predict_proba(latest_row_df[self.m3_bundle["feature_cols"]].values)[0, 1])
                    p_sm1_l = float(self.sm1_long.predict_proba(latest_row_df[self.sm1_cfg["sm1_features"]].values)[0, 1])
                    p_sm1_s = float(self.sm1_short.predict_proba(latest_row_df[self.sm1_cfg["sm1_features"]].values)[0, 1])
                    p_sm3 = float(self.sm3_bundle["model"].predict_proba(latest_row_df[self.sm3_bundle["feature_cols"]].values)[0, 1])

                    log(f"Bar {str(latest_bar_time)[:19]} Closed @ {cur_close:.3f} | MTF: {state_str} (D1:{p_d1:.2f} H4:{p_h4:.2f} H1:{p_h1:.2f} M15:{p_m15:.2f}) | M1: {p_m1:.3f} | SM1(L): {p_sm1_l:.3f} | SM1(S): {p_sm1_s:.3f} | SM3: {p_sm3:.3f}")

                    # Evaluate all engines on bar close
                    self.evaluate_m1_m3(df, now_utc)
                    self.evaluate_sniper(latest_mtf_row, cur_close, p_m1, now_utc, equity)
                    self.evaluate_sm1(df, now_utc)
                    self.evaluate_eei(df, now_utc, equity)

                    self._cached_telemetry = (df, p_m3, p_sm1_l, p_sm1_s, p_sm3, state_str, p_m1)
                else:
                    # Intrabar fast position management
                    if hasattr(self, "cached_df") and self.cached_df is not None and getattr(self, "_cached_telemetry", None) is not None:
                        p_m1 = self._cached_telemetry[6]
                        self.manage_m1_m3(self.cached_df)
                        self.manage_sniper_setup(p_m1)
                        self.manage_sm1_setup()

                # Telemetry Stream
                if hasattr(self, "_cached_telemetry"):
                    c = self._cached_telemetry
                    self.update_telemetry(c[0], c[1], c[2], c[3], c[4], c[5])

                time.sleep(10)

            except Exception as e:
                import traceback
                log(f"Exception in GBPJPY engine loop: {e}")
                traceback.print_exc()
                time.sleep(10)

GBPJPYTripleEngine = GBPJPYQuadEngine

def main():
    if not initialize_mt5():
        print("[CRITICAL] Failed to connect to MetaTrader 5.")
        return
    engine = GBPJPYQuadEngine()
    try:
        engine.run()
    finally:
        shutdown_mt5()

if __name__ == "__main__":
    main()
