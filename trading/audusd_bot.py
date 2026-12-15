"""
AUDUSD Autonomous Production Trading Engine (Quad Engine Portfolio)
======================================================================
Sub-Engines Configured:
  1. M1 + M3 Momentum Engine (Magic: 777501 | Split Entry 0.5% + 0.5%)
     - Core Structure: M1 Momentum (P >= 0.60 / <= 0.40) + M3 Macro Gate >= 0.40
     - Overlays: H4 Strong TrendNet (P >= 0.53 / <= 0.47) + SM1 Swing Alpha >= 0.38
     - Geometry: SL 15.0p, TP 37.5p (1:2.5 R:R), Limit Offset -6.0p, Max Hold 32 bars (8h)
     - 1-Year OOS: 55.7% WR, 2.73 PF, +31.88 R (+349.8 pips), Max DD 3.89 R

  2. M15 Sniper Engine - Architecture 1 (Magic: 777550 Market / 777551 Limit | Split Entry)
     - Core Structure: Shallow Pullback (D1+ H4+ H1- M15 Turn / D1- H4- H1+ M15 Turn)
     - Overlays: M3 Macro Gate >= 0.40 + SM1 Precision Gate >= 0.38
     - Geometry: SL 25.0p, TP 75.0p (1:3.0 R:R), Limit Offset -12.0p, Max Hold 80 bars (20h)
     - 1-Year OOS: 51.1% WR, 2.13 PF, +21.42 R (+352.8 pips), Max DD 4.09 R

  3. SM1 Swing Alpha Engine (Magic: 777502 Market / 777503 Limit | Split Entry)
     - Core Structure: Tokyo Asian Sweep Rejection + SM1 Conviction >= 0.52
     - Overlays: M3 Macro Gate >= 0.40 + H4 Strong TrendNet (P >= 0.53 / <= 0.47)
     - Geometry: SL 25.0p, TP 62.5p (1:2.5 R:R), Limit Offset -10.0p, Max Hold 48 bars (12h)
     - 1-Year OOS: 80.6% WR, 5.21 PF, +23.54 R (+478.8 pips), Max DD 2.19 R

  4. Early Expansion Ignition (EEI) Option A (Magic: 777585 Market | 1.0% Risk)
     - Core Structure: Early Detection Zone (0.35x - 1.50x ATR, <= 8 bars)
     - Overlays: Layer 6 Dual Confluence (D1 + H4 Aligned: P_D1 >= 0.50 & P_H4 >= 0.50 BUY / <= 0.50 SELL)
     - Geometry: SL 1.10x ATR, TP 4.50x ATR (1 : 4.09 R:R), Cutoff >= 0.25, M1 Edge >= 60.0%, Max Hold 24 bars (6h)
     - Blind OOS (2022-2026): 3.76 Profit Factor, 53.7% Win Rate, 94.0 trades/yr, 8.0 R Max DD, +559.9 R Net Alpha

Rules & Safeguards:
  - Breakeven Protection: PERMANENTLY DISABLED BY DESIGN (Rule GEMINI.md)
  - 1-Bar Post-Exit Cooldown strictly enforced (15 minutes)
  - Next-bar open execution logic
  - Limit Order Runaway & Time Expiry Canceller
  - Telemetry broadcast to trading/telemetry_AUDUSD.json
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
from trading.audusd_early_expansion_detector import AUDUSDEarlyExpansionDetector

SYMBOL = "AUDUSD"
PIP_MULT = 10000.0   # 1 pip = 0.0001 for AUD/USD

MAGIC_M1M3_MKT = 777501
MAGIC_M1M3_LMT = 777504
MAGIC_SM1_MKT = 777502
MAGIC_SM1_LMT = 777503
MAGIC_SNIPER_MKT = 777550
MAGIC_SNIPER_LMT = 777551
MAGIC_EEI = 777585

ALL_MAGICS = [MAGIC_M1M3_MKT, MAGIC_M1M3_LMT, MAGIC_SM1_MKT, MAGIC_SM1_LMT, MAGIC_SNIPER_MKT, MAGIC_SNIPER_LMT, MAGIC_EEI]

CONFIG_PATH = PROJECT_ROOT / "trading" / "dual_config.json"
TELEMETRY_PATH = PROJECT_ROOT / "trading" / "telemetry_AUDUSD.json"
LOG_PATH = PROJECT_ROOT / "logs" / "audusd_bot.log"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

def log(msg: str):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] [AUDUSD] {msg}"
    try:
        print(line)
    except Exception:
        try:
            print(line.encode("ascii", errors="replace").decode("ascii"))
        except Exception:
            pass
    try:
        with open(LOG_PATH, "a", encoding="utf-8", errors="replace") as f:
            f.write(line + "\n")
    except Exception:
        pass

class AUDUSDQuadEngine:
    def __init__(self):
        log("Initializing AUD/USD Autonomous Quad-Engine Portfolio (including EEI)...")
        self.load_models()
        self.prev_sniper_state = None
        self.last_evaluated_bar_time = None
        self.active_setups = {
            "M1_M3": None,
            "SNIPER": None,
            "SM1": None,
            "EEI": None
        }
        now_ts = time.time()
        self.cooldowns = {
            "M1_M3": get_cooldown_expiry_timestamp(SYMBOL, [MAGIC_M1M3_MKT, MAGIC_M1M3_LMT], 900.0, "M1_M3"),
            "SNIPER": get_cooldown_expiry_timestamp(SYMBOL, [MAGIC_SNIPER_MKT, MAGIC_SNIPER_LMT], 900.0, "SNIPER"),
            "SM1": get_cooldown_expiry_timestamp(SYMBOL, [MAGIC_SM1_MKT, MAGIC_SM1_LMT], 900.0, "SM1"),
            "EEI": get_cooldown_expiry_timestamp(SYMBOL, [MAGIC_EEI], 900.0, "EEI")
        }
        for eng, exp in self.cooldowns.items():
            if exp > now_ts:
                rem = exp - now_ts
                log(f"🛡️ Restored persistent cooldown for {eng}: {rem:.1f}s remaining.")

        self.active_tickets = {
            "M1_M3": None,
            "SNIPER": None,
            "SM1": None,
            "EEI": None
        }
        self.cached_df = None

    def load_models(self):
        log("Loading AUD/USD Models & Configs from models/live/...")
        models_dir = PROJECT_ROOT / "models" / "live"
        data_dir = PROJECT_ROOT / "data" / "processed"

        # 1. MTF TrendNet Models (D1, H4, H1, M15)
        self.mtf_bundle = joblib.load(models_dir / "AUDUSD_MTF_models.joblib")

        parquet_path = data_dir / "audusd_mtf_features.parquet"
        if not parquet_path.exists():
            parquet_path = data_dir / "audusd_mtf_features_12y.parquet"
        self.base_df = pd.read_parquet(parquet_path)
        self.base_df["time"] = pd.to_datetime(self.base_df["time"], utc=True)
        self.base_df.sort_values("time", inplace=True)
        self.base_df.reset_index(drop=True, inplace=True)

        # 2. Option 1 (Upgraded M1 + Zero-Overlap Challenger Veto, retiring old M3)
        from analysis.simulation_engine import Option1PassthroughModel
        self.m1_bundle = {"model": Option1PassthroughModel(), "feature_cols": ["_opt1_p_m1"]}
        self.m3_bundle = {"model": Option1PassthroughModel(), "feature_cols": ["_opt1_p_m3"]}

        # 3. SM1 Swing Alpha Models
        self.sm1_long = pickle.load(open(models_dir / "AUDUSD_SM1_LONG.pkl", "rb"))
        self.sm1_short = pickle.load(open(models_dir / "AUDUSD_SM1_SHORT.pkl", "rb"))
        self.sm1_cfg = pickle.load(open(models_dir / "AUDUSD_SM1_config.pkl", "rb"))

        # 4. SM3 32-Bar Swing Expansion Gate
        self.sm3_bundle = joblib.load(models_dir / "AUDUSD_SM3.joblib")

        # 5. Early Expansion Ignition (EEI) Option A Detector
        self.eei_detector = AUDUSDEarlyExpansionDetector(threshold=0.25, m1_edge_threshold=60.0)

        log(f"✅ All AUD/USD Models successfully loaded (including EEI Option A). Base MTF dataset: {len(self.base_df):,} bars.")

    def get_config(self) -> dict:
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                cfg = json.load(f)
                return cfg.get("AUDUSD", {})
        except Exception as e:
            log(f"⚠️ Error reading dual_config.json: {e}")
            return {}

    def compute_mtf_live_slice(self) -> pd.DataFrame:
        """Constructs fresh multi-timeframe feature slice merging live MT5 candles with base 12Y parquet."""
        df = self.base_df.tail(2000).copy().reset_index(drop=True)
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

    def compute_latest_features(self) -> pd.DataFrame:
        """Fetches live MT5 candles, builds cross-assets, macro, technicals, and Asian range metrics."""
        bars_au = fetch_candles(SYMBOL, timeframe=mt5.TIMEFRAME_M15, count=350)
        bars_cnh = fetch_candles("USDCNH", timeframe=mt5.TIMEFRAME_M15, count=350)
        bars_an = fetch_candles("AUDNZD", timeframe=mt5.TIMEFRAME_M15, count=350)
        bars_nu = fetch_candles("NZDUSD", timeframe=mt5.TIMEFRAME_M15, count=350)
        bars_xu = fetch_candles("XAUUSD", timeframe=mt5.TIMEFRAME_M15, count=350)
        bars_eu = fetch_candles("EURUSD", timeframe=mt5.TIMEFRAME_M15, count=350)
        bars_uj = fetch_candles("USDJPY", timeframe=mt5.TIMEFRAME_M15, count=350)

        if bars_au is None or len(bars_au) < 100:
            return None

        df = bars_au.copy()
        df["time"] = pd.to_datetime(df["time"], utc=True).astype("datetime64[ns, UTC]")

        # 1. USDCNH Inverted returns
        if bars_cnh is not None and len(bars_cnh) > 0:
            df_cnh = bars_cnh[["time", "close"]].rename(columns={"close": "cnh_close"}).copy()
            df_cnh["time"] = pd.to_datetime(df_cnh["time"], utc=True).astype("datetime64[ns, UTC]")
            df = pd.merge_asof(df.sort_values("time"), df_cnh.sort_values("time"), on="time", direction="backward")
            df["cnh_close"] = df["cnh_close"].ffill().bfill()
            df["cnh_ret_4b"] = -((df["cnh_close"] - df["cnh_close"].shift(4)) / (df["cnh_close"].shift(4) + 1e-6))
            df["cnh_ret_16b"] = -((df["cnh_close"] - df["cnh_close"].shift(16)) / (df["cnh_close"].shift(16) + 1e-6))
        else:
            df["cnh_ret_4b"] = 0.0
            df["cnh_ret_16b"] = 0.0

        # 2. AUDNZD & NZDUSD
        if bars_an is not None and len(bars_an) > 0:
            df_an = bars_an[["time", "close"]].rename(columns={"close": "audnzd_close"}).copy()
            df_an["time"] = pd.to_datetime(df_an["time"], utc=True).astype("datetime64[ns, UTC]")
            df = pd.merge_asof(df.sort_values("time"), df_an.sort_values("time"), on="time", direction="backward")
            df["audnzd_close"] = df["audnzd_close"].ffill().bfill()
            df["audnzd_ret_4b"] = (df["audnzd_close"] - df["audnzd_close"].shift(4)) / (df["audnzd_close"].shift(4) + 1e-6)
        else:
            df["audnzd_ret_4b"] = 0.0

        if bars_nu is not None and len(bars_nu) > 0:
            df_nu = bars_nu[["time", "close"]].rename(columns={"close": "nzd_close"}).copy()
            df_nu["time"] = pd.to_datetime(df_nu["time"], utc=True).astype("datetime64[ns, UTC]")
            df = pd.merge_asof(df.sort_values("time"), df_nu.sort_values("time"), on="time", direction="backward")
            df["nzd_close"] = df["nzd_close"].ffill().bfill()
            df["nzd_ret_4b"] = (df["nzd_close"] - df["nzd_close"].shift(4)) / (df["nzd_close"].shift(4) + 1e-6)
        else:
            df["nzd_ret_4b"] = 0.0

        # 3. Synthetic DXY
        if bars_eu is not None and bars_uj is not None and len(bars_eu) > 0 and len(bars_uj) > 0:
            df_eu = bars_eu[["time", "close"]].rename(columns={"close": "eur_close"}).copy()
            df_uj = bars_uj[["time", "close"]].rename(columns={"close": "uj_close"}).copy()
            df_eu["time"] = pd.to_datetime(df_eu["time"], utc=True).astype("datetime64[ns, UTC]")
            df_uj["time"] = pd.to_datetime(df_uj["time"], utc=True).astype("datetime64[ns, UTC]")
            df = pd.merge_asof(df.sort_values("time"), df_eu.sort_values("time"), on="time", direction="backward")
            df = pd.merge_asof(df.sort_values("time"), df_uj.sort_values("time"), on="time", direction="backward")
            df["eur_close"] = df["eur_close"].ffill().bfill()
            df["uj_close"] = df["uj_close"].ffill().bfill()
            eur_ret4 = (df["eur_close"] - df["eur_close"].shift(4)) / (df["eur_close"].shift(4) + 1e-6)
            uj_ret4 = (df["uj_close"] - df["uj_close"].shift(4)) / (df["uj_close"].shift(4) + 1e-6)
            df["dxy_ret_4b"] = -0.576 * eur_ret4 + 0.136 * uj_ret4
        else:
            df["dxy_ret_4b"] = 0.0

        # 4. Macro Fundamentals (Strictly Lagged by +24 hours)
        macro_parquet = PROJECT_ROOT / "data" / "cache" / "macro_daily.parquet"
        if macro_parquet.exists():
            df_m1 = pd.read_parquet(macro_parquet).reset_index()
            if "index" in df_m1.columns:
                df_m1.rename(columns={"index": "Date"}, inplace=True)
            df_m1["Date"] = pd.to_datetime(df_m1["Date"], utc=True).astype("datetime64[ns, UTC]")
            df_m1.sort_values("Date", inplace=True)
            df_m1["Date_lag"] = (df_m1["Date"] + pd.Timedelta(days=1)).astype("datetime64[ns, UTC]")
            cols_m1 = ["copper_ret_1d", "copper_ret_5d", "iron_ore_ret_1d", "iron_ore_ret_5d",
                       "commodity_basket_momentum", "risk_sentiment", "us10y_diff_1d", "vix_diff_1d"]
            avail_m1 = [c for c in cols_m1 if c in df_m1.columns]
            df = pd.merge_asof(df, df_m1[["Date_lag"] + avail_m1], left_on="time", right_on="Date_lag", direction="backward")
            df.drop(columns=["Date_lag"], inplace=True, errors="ignore")
            for c in avail_m1:
                df[c] = df[c].ffill().bfill()

        macro_csv = PROJECT_ROOT / "15m_system" / "data" / "raw" / "macro_daily.csv"
        if macro_csv.exists():
            df_m2 = pd.read_csv(macro_csv)
            df_m2["Date"] = pd.to_datetime(df_m2["Date"], utc=True).astype("datetime64[ns, UTC]")
            df_m2.sort_values("Date", inplace=True)
            df_m2["Date_lag"] = (df_m2["Date"] + pd.Timedelta(days=1)).astype("datetime64[ns, UTC]")
            cols_m2 = ["us_2y", "us_10y", "vix", "spx", "hy_oas"]
            avail_m2 = [c for c in cols_m2 if c in df_m2.columns]
            df = pd.merge_asof(df, df_m2[["Date_lag"] + avail_m2], left_on="time", right_on="Date_lag", direction="backward")
            df.drop(columns=["Date_lag"], inplace=True, errors="ignore")
            for c in avail_m2:
                df[c] = df[c].ffill().bfill()

        # 5. Technicals & Microstructure
        high = df["high"].values
        low = df["low"].values
        close = df["close"].values
        opens = df["open"].values

        tr = np.maximum(high[1:] - low[1:], np.maximum(np.abs(high[1:] - close[:-1]), np.abs(low[1:] - close[:-1])))
        atr_14 = pd.Series(index=df.index[1:], data=tr).rolling(14).mean().bfill()
        df["atr_15"] = atr_14
        atr_96 = pd.Series(index=df.index[1:], data=tr).rolling(96).mean().bfill()
        df["atr_ratio"] = df["atr_15"] / (atr_96 + 1e-6)

        bar_rng = np.maximum(high - low, 1e-6)
        df["candle_body_ratio"] = np.abs(close - opens) / bar_rng
        df["upper_wick_ratio"] = (high - np.maximum(opens, close)) / bar_rng
        df["lower_wick_ratio"] = (np.minimum(opens, close) - low) / bar_rng
        df["close_loc"] = (close - low) / bar_rng

        c_s = pd.Series(close)
        df["ret_1"] = c_s.pct_change(1).fillna(0.0)
        df["ret_4"] = c_s.pct_change(4).fillna(0.0)
        df["ret_16"] = c_s.pct_change(16).fillna(0.0)

        df["aud_nzd_diff"] = df["ret_4"] - df.get("nzd_ret_4b", 0.0)
        df["aud_vs_dxy_flow"] = df["ret_4"] + df.get("dxy_ret_4b", 0.0)

        df["m15_ema20"] = c_s.ewm(span=20, adjust=False).mean()
        df["m15_ema50"] = c_s.ewm(span=50, adjust=False).mean()
        df["m15_ema200"] = c_s.ewm(span=200, adjust=False).mean()
        df["dist_m15_ema20_atr"] = (close - df["m15_ema20"]) / (df["atr_15"] + 1e-6)
        df["dist_m15_ema50_atr"] = (close - df["m15_ema50"]) / (df["atr_15"] + 1e-6)
        df["dist_m15_ema200_atr"] = (close - df["m15_ema200"]) / (df["atr_15"] + 1e-6)

        delta = c_s.diff()
        gain = delta.clip(lower=0).ewm(span=14, adjust=False).mean()
        loss = (-delta.clip(upper=0)).ewm(span=14, adjust=False).mean()
        df["rsi_14"] = (100.0 - (100.0 / (1.0 + (gain / (loss + 1e-10))))).fillna(50.0)

        macd_fast = c_s.ewm(span=12, adjust=False).mean()
        macd_slow = c_s.ewm(span=26, adjust=False).mean()
        macd_line = macd_fast - macd_slow
        macd_sig = macd_line.ewm(span=9, adjust=False).mean()
        df["macd_hist"] = (macd_line - macd_sig) / (df["atr_15"] + 1e-6)

        bb_mid = c_s.rolling(20, min_periods=1).mean()
        bb_std = c_s.rolling(20, min_periods=1).std().fillna(1e-6)
        df["bb_pct_b"] = (close - (bb_mid - 2.0 * bb_std)) / (4.0 * bb_std + 1e-8)

        # 6. Multi-Timeframe Alignment
        h1 = df.set_index("time").resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
        h1["h1_ema20"] = h1["close"].ewm(span=20, adjust=False).mean()
        h1["h1_ema50"] = h1["close"].ewm(span=50, adjust=False).mean()
        h1["h1_ema200"] = h1["close"].ewm(span=200, adjust=False).mean()
        h1["h1_ret_4b"] = (h1["close"] / h1["close"].shift(4)) - 1.0
        h1["h1_time_completed"] = (h1["time"] + pd.Timedelta(hours=1)).astype("datetime64[ns, UTC]")

        h4 = df.set_index("time").resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
        h4["h4_ema20"] = h4["close"].ewm(span=20, adjust=False).mean()
        h4["h4_ema50"] = h4["close"].ewm(span=50, adjust=False).mean()
        h4["h4_ema200"] = h4["close"].ewm(span=200, adjust=False).mean()
        h4["h4_ret_6b"] = (h4["close"] / h4["close"].shift(6)) - 1.0
        h4["h4_time_completed"] = (h4["time"] + pd.Timedelta(hours=4)).astype("datetime64[ns, UTC]")

        d1 = df.set_index("time").resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
        d1["d1_ema20"] = d1["close"].ewm(span=20, adjust=False).mean()
        d1["d1_ema50"] = d1["close"].ewm(span=50, adjust=False).mean()
        d1["d1_ema200"] = d1["close"].ewm(span=200, adjust=False).mean()
        d1["d1_ret_5b"] = (d1["close"] / d1["close"].shift(5)) - 1.0
        d1["d1_time_completed"] = (d1["time"] + pd.Timedelta(days=1)).astype("datetime64[ns, UTC]")

        df = pd.merge_asof(df.sort_values("time"), h1[["h1_time_completed", "h1_ema20", "h1_ema50", "h1_ema200", "h1_ret_4b"]], left_on="time", right_on="h1_time_completed", direction="backward")
        df = pd.merge_asof(df.sort_values("time"), h4[["h4_time_completed", "h4_ema20", "h4_ema50", "h4_ema200", "h4_ret_6b"]], left_on="time", right_on="h4_time_completed", direction="backward")
        df = pd.merge_asof(df.sort_values("time"), d1[["d1_time_completed", "d1_ema20", "d1_ema50", "d1_ema200", "d1_ret_5b"]], left_on="time", right_on="d1_time_completed", direction="backward")

        h1_tr = np.maximum(df["high"] - df["low"], np.abs(df["high"] - df["close"].shift(1)))
        df["h1_atr14"] = h1_tr.rolling(14 * 4).mean().bfill()
        c_arr = df["close"].values
        df["dist_h1_ema50_atr"] = (c_arr - df["h1_ema50"]) / (df["h1_atr14"] + 1e-6)
        df["dist_h1_ema200_atr"] = (c_arr - df["h1_ema200"]) / (df["h1_atr14"] + 1e-6)
        df["dist_h4_ema50_atr"] = (c_arr - df["h4_ema50"]) / (df["h1_atr14"] * 2.0 + 1e-6)
        df["dist_h4_ema200_atr"] = (c_arr - df["h4_ema200"]) / (df["h1_atr14"] * 2.0 + 1e-6)
        df["dist_d1_ema50_atr"] = (c_arr - df["d1_ema50"]) / (df["h1_atr14"] * 4.0 + 1e-6)
        df["dist_d1_ema200_atr"] = (c_arr - df["d1_ema200"]) / (df["h1_atr14"] * 4.0 + 1e-6)
        df["d1_ema_spread_50_200"] = (df["d1_ema50"] - df["d1_ema200"]) / (df["h1_atr14"] * 4.0 + 1e-6)

        # 7. Diurnal & Asian Session Range Metrics
        hours = df["time"].dt.hour.values
        dow = df["time"].dt.dayofweek.values
        time_frac = hours + (df["time"].dt.minute.values / 60.0)

        df["sin_time"] = np.sin(2.0 * np.pi * time_frac / 24.0)
        df["cos_time"] = np.cos(2.0 * np.pi * time_frac / 24.0)
        df["hour_of_week"] = dow * 24 + hours
        df["aud_hours_drift"] = df.groupby("hour_of_week")["ret_1"].transform(lambda s: s.shift(1).expanding(min_periods=10).mean()).fillna(0.0)

        # Asian Session Causal Range: Sydney & Tokyo (22:00 to 07:00 UTC)
        # Strictly causal: Completed session runs 22:00 UTC (day T-1) to 07:00 UTC (day T)
        # Locked at 07:00 UTC for London & NY sessions, merged backward via merge_asof
        session_date = np.where(hours >= 22, (df["time"] + pd.Timedelta(days=1)).dt.date, df["time"].dt.date)
        df["session_date"] = session_date

        asian_mask = (hours >= 22) | (hours < 7)
        completed_sessions = df[asian_mask].groupby("session_date").agg(
            comp_asian_high=("high", "max"),
            comp_asian_low=("low", "min")
        ).reset_index()

        completed_sessions["comp_asian_range_pips"] = (completed_sessions["comp_asian_high"] - completed_sessions["comp_asian_low"]) * PIP_MULT
        completed_sessions["asian_completed_time"] = pd.to_datetime(completed_sessions["session_date"].astype(str) + " 07:00:00", utc=True).astype("datetime64[ns, UTC]")

        df = pd.merge_asof(
            df.sort_values("time"),
            completed_sessions.sort_values("asian_completed_time"),
            left_on="time",
            right_on="asian_completed_time",
            direction="backward"
        )

        df["tokyo_high"] = df["comp_asian_high"].ffill().bfill()
        df["tokyo_low"] = df["comp_asian_low"].ffill().bfill()
        df["tokyo_range_pips"] = df["comp_asian_range_pips"].ffill().bfill()
        df["asian_range_pips"] = df["tokyo_range_pips"]
        df["asian_compressed"] = np.where((df["asian_range_pips"] >= 15.0) & (df["asian_range_pips"] <= 55.0), 1, 0)

        # Sweeps are ONLY evaluated during active European/US session (07:00 to 18:00 UTC) against the finalized morning Asian range
        active_session = (df["time"].dt.hour >= 7) & (df["time"].dt.hour <= 18)
        df["sweep_high_reject"] = (
            active_session & 
            (df["high"] >= df["tokyo_high"] - 0.0003) & 
            (df["close"] < df["tokyo_high"]) & 
            (df["upper_wick_ratio"] >= 0.20)
        ).astype(int)

        df["sweep_low_reject"] = (
            active_session & 
            (df["low"] <= df["tokyo_low"] + 0.0003) & 
            (df["close"] > df["tokyo_low"]) & 
            (df["lower_wick_ratio"] >= 0.20)
        ).astype(int)

        from research.causal_diff_feature_engine import (
            enrich_live_df_for_differentiated_m1,
            enrich_live_df_for_orthogonal_m3,
        )
        from analysis.simulation_engine import compute_ml_probabilities, compute_model3_probabilities
        df = enrich_live_df_for_differentiated_m1(df, SYMBOL)
        p_m1_arr = compute_ml_probabilities(df, SYMBOL, "M15")
        p_m3_l_arr = compute_model3_probabilities(df, SYMBOL, direction=1, timeframe="M15")
        p_m3_s_arr = compute_model3_probabilities(df, SYMBOL, direction=-1, timeframe="M15")
        df["_opt1_p_m1"] = p_m1_arr
        df["_opt1_p_m3"] = np.where(p_m1_arr >= 0.50, p_m3_l_arr, p_m3_s_arr)
        df = enrich_live_df_for_orthogonal_m3(df, SYMBOL, p_m1_arr, trade_direction=None)
        return df

    def manage_orders_and_positions(self, df: pd.DataFrame = None):
        """Monitors active positions, cancels expired or runaway limit orders, enforces max hold and cooldowns."""
        cfg = self.get_config()
        tick = mt5.symbol_info_tick(SYMBOL)
        cur_ts = tick.time if (tick and tick.time > 0) else time.time()
        cur_p = tick.bid if tick else 0.0

        for eng_name, mkt_magic, lmt_magic, max_hold_default, runaway_default in [
            ("M1_M3", MAGIC_M1M3_MKT, MAGIC_M1M3_LMT, 32, 20.0),
            ("SNIPER", MAGIC_SNIPER_MKT, MAGIC_SNIPER_LMT, 32, 20.0),
            ("SM1", MAGIC_SM1_MKT, MAGIC_SM1_LMT, 48, 30.0)
        ]:
            eng_cfg = cfg.get(eng_name, {})
            max_hold = int(eng_cfg.get("MAX_HOLD_BARS", max_hold_default))
            runaway_pips = float(eng_cfg.get("RUNAWAY_CANCEL_PIPS", runaway_default))
            max_wait_bars = int(eng_cfg.get("LIMIT_MAX_WAIT_BARS", 16))
            cd_bars = int(eng_cfg.get("POST_EXIT_COOLDOWN_BARS", 1))
            cooldown_sec = cd_bars * 900

            positions = [p for p in (mt5.positions_get(symbol=SYMBOL) or []) if p.magic in [mkt_magic, lmt_magic]]
            pending_limits = [o for o in (mt5.orders_get(symbol=SYMBOL) or []) if o.magic == lmt_magic]

            # 1. Manage Pending Limit Tranches
            if self.active_setups[eng_name] and pending_limits:
                setup = self.active_setups[eng_name]
                elapsed_sec = cur_ts - setup["start_time"]
                bars_waited = elapsed_sec // 900

                # Time Expiry Check
                if bars_waited >= max_wait_bars:
                    log(f"[{eng_name} LIMIT EXPIRED] Order waited {bars_waited}/{max_wait_bars} bars. Cancelling Limit #{pending_limits[0].ticket}.")
                    mt5.order_send({"action": mt5.TRADE_ACTION_REMOVE, "order": pending_limits[0].ticket})
                    self.active_setups[eng_name] = None

                # Runaway Cancel Check
                elif cur_p > 0:
                    entry_p = setup["market_entry_price"]
                    side = setup["side"]
                    gain_pips = ((cur_p - entry_p) * PIP_MULT) if side == "BUY" else ((entry_p - cur_p) * PIP_MULT)
                    if gain_pips >= runaway_pips:
                        log(f"[{eng_name} RUNAWAY CANCEL] Market tranche moved +{gain_pips:.1f}p in favor (>= +{runaway_pips}p). Purging Limit #{pending_limits[0].ticket}.")
                        mt5.order_send({"action": mt5.TRADE_ACTION_REMOVE, "order": pending_limits[0].ticket})
                        self.active_setups[eng_name] = None

            # 2. Manage Active Positions (Max-Hold Expiry & Rolling Alpha Exit)
            if positions:
                self.active_tickets[eng_name] = positions[0].ticket
                for p in positions:
                    elapsed_sec = get_position_elapsed_seconds(p, cur_ts)
                    bars_held = int(elapsed_sec // 900)
                    if bars_held >= max_hold:
                        log(f"[{eng_name} MAX-HOLD EXIT] Position #{p.ticket} reached {bars_held}/{max_hold} bars. Liquidating at market.")
                        close_mt5_position(p.ticket)
                        self.cooldowns[eng_name] = activate_cooldown(SYMBOL, eng_name, cooldown_sec)
                        self.active_tickets[eng_name] = None
                        continue

                    # Rolling Alpha Conviction Exit (for SNIPER: elapsed >= 4 bars / 1 hour, Evaluated every 60s)
                    if eng_name == "SNIPER" and bars_held >= 4 and eng_cfg.get("ENABLE_ROLLING_ALPHA_EXIT", True) and (cur_ts - getattr(self, "last_m1_exit_eval_ts", 0) >= 60):
                        self.last_m1_exit_eval_ts = cur_ts
                        latest_row = df.iloc[-1:] if df is not None and len(df) > 0 else None
                        if latest_row is not None:
                            from analysis.simulation_engine import compute_ml_probabilities
                            p_m1 = float(compute_ml_probabilities(df, SYMBOL, "M15")[-1])
                            is_buy = (p.type == mt5.ORDER_TYPE_BUY)
                            if (is_buy and p_m1 < 0.40) or (not is_buy and p_m1 > 0.60):
                                log(f"⚠️ ROLLING ALPHA HEALTH EXIT: Sniper Position #{p.ticket} M1 conviction flipped to {p_m1:.3f} against {('BUY' if is_buy else 'SELL')}. Closing at market.")
                                close_mt5_position(p.ticket)
                                self.cooldowns[eng_name] = activate_cooldown(SYMBOL, eng_name, cooldown_sec)
                                self.active_tickets[eng_name] = None
                                continue
            else:
                if self.active_tickets.get(eng_name) is not None:
                    closed_ticket = self.active_tickets[eng_name]
                    self.cooldowns[eng_name] = activate_cooldown(SYMBOL, eng_name, cooldown_sec)
                    expiry_t = datetime.fromtimestamp(self.cooldowns[eng_name]).strftime("%H:%M:%S")
                    log(f"⏸️ [{eng_name} COOLDOWN ACTIVATED] Position #{closed_ticket} closed. Cooldown active until {expiry_t}.")
                    self.active_tickets[eng_name] = None
                if self.active_setups[eng_name] and not pending_limits:
                    self.active_setups[eng_name] = None

        # 3. Manage EEI Active Positions (Max-Hold Expiry 24 bars = 6 hours)
        eei_positions = [p for p in (mt5.positions_get(symbol=SYMBOL) or []) if p.magic == MAGIC_EEI]
        if eei_positions:
            pos = eei_positions[0]
            self.active_tickets["EEI"] = pos.ticket
            elapsed_sec = get_position_elapsed_seconds(pos, cur_ts)
            bars_held = int(elapsed_sec // 900)
            eei_cfg = cfg.get("EEI_EARLY_IGNITION", {})
            max_hold_eei = int(eei_cfg.get("MAX_HOLD_BARS", 24))
            cd_bars = int(eei_cfg.get("POST_EXIT_COOLDOWN_BARS", 1))
            cooldown_sec = cd_bars * 900
            if bars_held >= max_hold_eei:
                log(f"[EEI MAX-HOLD EXIT] Position #{pos.ticket} held {bars_held}/{max_hold_eei} bars. Liquidating at market.")
                close_mt5_position(pos.ticket)
                self.cooldowns["EEI"] = activate_cooldown(SYMBOL, "EEI", cooldown_sec)
                self.active_tickets["EEI"] = None
        else:
            if self.active_tickets.get("EEI") is not None:
                closed_ticket = self.active_tickets["EEI"]
                eei_cfg = cfg.get("EEI_EARLY_IGNITION", {})
                cd_bars = int(eei_cfg.get("POST_EXIT_COOLDOWN_BARS", 1))
                cooldown_sec = cd_bars * 900
                self.cooldowns["EEI"] = activate_cooldown(SYMBOL, "EEI", cooldown_sec)
                expiry_t = datetime.fromtimestamp(self.cooldowns["EEI"]).strftime("%H:%M:%S")
                log(f"⏸️ [EEI COOLDOWN ACTIVATED] Position #{closed_ticket} closed. Cooldown active until {expiry_t}.")
                self.active_tickets["EEI"] = None

    def execute_split_entry(self, engine_name: str, side: str, mkt_magic: int, lmt_magic: int,
                            sl_pips_mkt: float, tp_pips_mkt: float,
                            offset_pips: float, sl_pips_lmt: float, tp_pips_lmt: float,
                            risk_pct_mkt: float = 0.5, risk_pct_lmt: float = 0.5):
        """Executes a split-entry order: Tranche 1 (Market) + Tranche 2 (Limit Pullback)."""
        tick = mt5.symbol_info_tick(SYMBOL)
        sym_info = mt5.symbol_info(SYMBOL)
        acc = mt5.account_info()
        if not tick or not sym_info or not acc:
            return

        is_open, mkt_reason, _ = is_market_open(SYMBOL)
        if not is_open:
            log(f"[MARKET GUARD] Blocked {engine_name} order execution: {mkt_reason}")
            return

        equity = float(acc.equity)
        # For AUDUSD: tick_value / tick_size * 0.0001 = $10.00 per pip per lot
        pip_val = (sym_info.trade_tick_value / sym_info.trade_tick_size) * (1.0 / PIP_MULT)

        # 1. Tranche 1: Market Order
        lot_mkt = round(max(0.01, min((equity * (risk_pct_mkt / 100.0)) / (sl_pips_mkt * pip_val), 10.0)), 2)
        p0 = tick.ask if side == "BUY" else tick.bid
        order_type_mkt = mt5.ORDER_TYPE_BUY if side == "BUY" else mt5.ORDER_TYPE_SELL

        if side == "BUY":
            sl_mkt = round(p0 - (sl_pips_mkt / PIP_MULT), 5)
            tp_mkt = round(p0 + (tp_pips_mkt / PIP_MULT), 5)
        else:
            sl_mkt = round(p0 + (sl_pips_mkt / PIP_MULT), 5)
            tp_mkt = round(p0 - (tp_pips_mkt / PIP_MULT), 5)

        log(f"⚡ [{engine_name} TRIGGER] {side} | Mkt Lot: {lot_mkt} | Price: {p0:.5f} | SL: {sl_mkt:.5f} | TP: {tp_mkt:.5f}")

        req_mkt = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": SYMBOL,
            "volume": float(lot_mkt),
            "type": order_type_mkt,
            "price": p0,
            "sl": sl_mkt,
            "tp": tp_mkt,
            "deviation": 10,
            "magic": mkt_magic,
            "comment": f"ANT AU {engine_name} Mkt ({risk_pct_mkt}%)",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": get_filling_mode(SYMBOL),
        }
        res_mkt = send_guarded_entry_order(req_mkt, log)
        mkt_ticket = res_mkt.order if (res_mkt and res_mkt.retcode == mt5.TRADE_RETCODE_DONE) else None

        if mkt_ticket:
            log(f"   ✅ {engine_name} Tranche 1 (Market) FILLED! Ticket #{mkt_ticket} @ {p0:.5f}")
            self.active_tickets[engine_name] = mkt_ticket
        else:
            log(f"   ❌ {engine_name} Tranche 1 FAILED: {getattr(res_mkt, 'comment', 'Unknown')}")

        # 2. Tranche 2: Limit Order (-offset_pips)
        lot_lmt = round(max(0.01, min((equity * (risk_pct_lmt / 100.0)) / (sl_pips_lmt * pip_val), 10.0)), 2)
        if side == "BUY":
            p_lmt = round(p0 - (offset_pips / PIP_MULT), 5)
            sl_lmt = round(sl_mkt, 5)  # Unified stop anchor
            tp_lmt = round(p_lmt + (tp_pips_lmt / PIP_MULT), 5)
            order_type_lmt = mt5.ORDER_TYPE_BUY_LIMIT
        else:
            p_lmt = round(p0 + (offset_pips / PIP_MULT), 5)
            sl_lmt = round(sl_mkt, 5)
            tp_lmt = round(p_lmt - (tp_pips_lmt / PIP_MULT), 5)
            order_type_lmt = mt5.ORDER_TYPE_SELL_LIMIT

        req_lmt = {
            "action": mt5.TRADE_ACTION_PENDING,
            "symbol": SYMBOL,
            "volume": float(lot_lmt),
            "type": order_type_lmt,
            "price": p_lmt,
            "sl": sl_lmt,
            "tp": tp_lmt,
            "deviation": 10,
            "magic": lmt_magic,
            "comment": f"ANT AU {engine_name} Lmt ({risk_pct_lmt}%)",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": get_filling_mode(SYMBOL),
        }
        res_lmt = send_guarded_entry_order(req_lmt, log)
        lmt_ticket = res_lmt.order if (res_lmt and res_lmt.retcode == mt5.TRADE_RETCODE_DONE) else None

        if lmt_ticket:
            log(f"   🎯 {engine_name} Tranche 2 (Limit -{offset_pips:.0f}p) PLACED! Ticket #{lmt_ticket} @ {p_lmt:.5f} | SL: {sl_lmt:.5f} | TP: {tp_lmt:.5f}")
        else:
            log(f"   ⚠️ {engine_name} Tranche 2 Limit PLACEMENT FAILED: {getattr(res_lmt, 'comment', 'Unknown')}")

        self.active_setups[engine_name] = {
            "market_ticket": mkt_ticket,
            "limit_ticket": lmt_ticket,
            "market_entry_price": p0,
            "side": side,
            "start_time": time.time()
        }

    def evaluate_m1_m3(self, df: pd.DataFrame, now_utc: datetime):
        """Engine 1: M1/M3 Core Momentum with H4 Strong TrendNet + SM1 Overlays."""
        cfg = self.get_config().get("M1_M3", {})
        if not cfg.get("ENABLED", False):
            return

        has_pos = len([p for p in (mt5.positions_get(symbol=SYMBOL) or []) if p.magic in [MAGIC_M1M3_MKT, MAGIC_M1M3_LMT]]) > 0
        has_lmt = len([o for o in (mt5.orders_get(symbol=SYMBOL) or []) if o.magic == MAGIC_M1M3_LMT]) > 0
        if has_pos or has_lmt or (time.time() < self.cooldowns["M1_M3"]):
            return

        # Market Hours Guard: Weekend / Closed
        is_open, mkt_reason, _ = is_market_open(SYMBOL, now_utc)
        if not is_open:
            return

        start_h = int(cfg.get("SESSION_START_UTC", 0))
        end_h = int(cfg.get("SESSION_END_UTC", 18))
        if not (start_h <= now_utc.hour <= end_h):
            return

        # US Macro News Pause (Veto new entries during 14:00 - 15:59 UTC to avoid news whipsaws)
        if cfg.get("ENABLE_US_NEWS_PAUSE", True):
            pause_start = int(cfg.get("US_NEWS_PAUSE_START_UTC", 14))
            pause_end = int(cfg.get("US_NEWS_PAUSE_END_UTC", 15))
            if pause_start <= now_utc.hour <= pause_end:
                log(f"[M1+M3 US NEWS PAUSE] New entries paused during US Macro News window ({pause_start:02d}:00-{pause_end+1:02d}:00 UTC). Current hour: {now_utc.hour:02d}:00 UTC.")
                return

        latest_row = df.iloc[-1:]

        # 1. M1 Momentum Conviction: P(M1) >= 0.55 (Long) / <= 0.45 (Short)
        from analysis.simulation_engine import compute_ml_probabilities, compute_model3_probabilities
        p_m1 = float(compute_ml_probabilities(df, SYMBOL, "M15")[-1])
        long_thr = float(cfg.get("M1_LONG_THRESH", 0.55))
        short_thr = float(cfg.get("M1_SHORT_THRESH", 0.45))

        long_candidate = (p_m1 >= long_thr)
        short_candidate = (p_m1 <= short_thr)

        if not (long_candidate or short_candidate):
            return

        side = "BUY" if long_candidate else "SELL"

        # 2. M3 Macro Gate >= 0.45 (Option 1 Zero-Overlap Challenger Veto)
        trade_dir = 1 if long_candidate else -1
        p_m3 = float(compute_model3_probabilities(df, SYMBOL, direction=trade_dir, timeframe="M15")[-1])
        m3_thr = float(cfg.get("M3_GATE_THRESH", 0.45))
        if p_m3 < m3_thr:
            log(f"[M1+M3 FILTER] {side} blocked by M3 Macro Gate: P(M3)={p_m3:.3f} < {m3_thr:.2f}")
            return

        # 3. Dual Power Core Overlay (Bu-Bu-Bu + Br-Bu-Bu: H4 & H1 aligned with trade + M15 Turn)
        if cfg.get("ENABLE_DUAL_POWER_CORE_OVERLAY", False):
            p_h4 = getattr(self, "latest_p_h4", 0.50)
            p_h1 = getattr(self, "latest_p_h1", 0.50)

            h4_bull = float(cfg.get("H4_BULL_THRESH", 0.50))
            h4_bear = float(cfg.get("H4_BEAR_THRESH", 0.50))
            h1_bull = float(cfg.get("H1_BULL_THRESH", 0.50))
            h1_bear = float(cfg.get("H1_BEAR_THRESH", 0.50))

            if side == "BUY" and p_h4 < h4_bull:
                log(f"[DUAL POWER CORE] BUY vetoed: H4 not Bullish (P={p_h4:.3f} < {h4_bull:.2f})")
                return
            if side == "SELL" and p_h4 > h4_bear:
                log(f"[DUAL POWER CORE] SELL vetoed: H4 not Bearish (P={p_h4:.3f} > {h4_bear:.2f})")
                return

            if side == "BUY" and p_h1 < h1_bull:
                log(f"[DUAL POWER CORE] BUY vetoed: H1 not Bullish (P={p_h1:.3f} < {h1_bull:.2f})")
                return
            if side == "SELL" and p_h1 > h1_bear:
                log(f"[DUAL POWER CORE] SELL vetoed: H1 not Bearish (P={p_h1:.3f} > {h1_bear:.2f})")
                return

            turn_mode = cfg.get("M15_TURN_TRIGGER_MODE", "EXACT_TURN")
            p_m15_curr = getattr(self, "latest_p_m15", 0.50)
            p_m15_prev = getattr(self, "prev_p_m15", p_m15_curr)

            if turn_mode == "EXACT_TURN":
                if side == "BUY" and not (p_m15_prev < 0.50 and p_m15_curr >= 0.50):
                    log(f"[DUAL POWER CORE] BUY vetoed: M15 did not flip Bull on current bar (prev={p_m15_prev:.3f}, curr={p_m15_curr:.3f})")
                    return
                if side == "SELL" and not (p_m15_prev >= 0.50 and p_m15_curr < 0.50):
                    log(f"[DUAL POWER CORE] SELL vetoed: M15 did not flip Bear on current bar (prev={p_m15_prev:.3f}, curr={p_m15_curr:.3f})")
                    return
            else:
                if side == "BUY" and p_m15_curr < 0.50:
                    log(f"[DUAL POWER CORE] BUY vetoed: M15 not Bullish (P={p_m15_curr:.3f} < 0.50)")
                    return
                if side == "SELL" and p_m15_curr >= 0.50:
                    log(f"[DUAL POWER CORE] SELL vetoed: M15 not Bearish (P={p_m15_curr:.3f} >= 0.50)")
                    return

        # 4. H4 Strong TrendNet (Legacy standalone toggle)
        elif cfg.get("ENABLE_H4_SNIPER_OVERLAY", False):
            p_h4 = getattr(self, "latest_p_h4", 0.50)
            h4_bull = float(cfg.get("H4_BULL_THRESH", 0.53))
            h4_bear = float(cfg.get("H4_BEAR_THRESH", 0.47))
            if side == "BUY" and p_h4 < h4_bull:
                log(f"[M1+M3 FILTER] BUY vetoed by H4 TrendNet: P(H4)={p_h4:.3f} < {h4_bull:.2f}")
                return
            if side == "SELL" and p_h4 > h4_bear:
                log(f"[M1+M3 FILTER] SELL vetoed by H4 TrendNet: P(H4)={p_h4:.3f} > {h4_bear:.2f}")
                return

        # 5. SM1 Swing Alpha Overlay >= 0.38
        if cfg.get("ENABLE_SM1_OVERLAY", False):
            p_sm1 = float(self.sm1_long.predict_proba(latest_row[self.sm1_cfg["sm1_features"]].values)[0, 1]) if side == "BUY" else float(self.sm1_short.predict_proba(latest_row[self.sm1_cfg["sm1_features"]].values)[0, 1])
            sm1_thr = float(cfg.get("SM1_THRESH", 0.38))
            if p_sm1 < sm1_thr:
                log(f"[M1+M3 FILTER] {side} vetoed by SM1 Swing Alpha: P(SM1)={p_sm1:.3f} < {sm1_thr:.2f}")
                return

        # Execute Split Entry
        target_mode = cfg.get("TARGET_MODE", "FIXED_PIPS")
        if target_mode == "DYNAMIC_ATR":
            atr_pips = float(latest_row["atr_pips"].values[0]) if "atr_pips" in latest_row.columns else 5.8
            sl_atr = float(cfg.get("SL_ATR_MULT", 2.0))
            tp_atr = float(cfg.get("TP_ATR_MULT", 4.5))
            offset_atr = float(cfg.get("LIMIT_OFFSET_ATR", 0.8))

            sl_mkt = max(6.0, round(sl_atr * atr_pips, 1))
            tp_mkt = round(tp_atr * atr_pips, 1)
            offset = max(3.0, round(offset_atr * atr_pips, 1))
            sl_lmt = max(5.0, sl_mkt - offset)
            tp_lmt = tp_mkt + offset
            log(f"[M1+M3 DYNAMIC ATR] ATR={atr_pips:.1f}p -> Mkt SL:{sl_mkt:.1f}p TP:{tp_mkt:.1f}p | Lmt Offset:-{offset:.1f}p SL:{sl_lmt:.1f}p TP:{tp_lmt:.1f}p")
        else:
            sl_mkt = float(cfg.get("SL_PIPS_MKT", 15.0))
            tp_mkt = float(cfg.get("TP_PIPS_MKT", 37.5))
            sl_lmt = float(cfg.get("SL_PIPS_LMT", 9.0))
            tp_lmt = float(cfg.get("TP_PIPS_LMT", 43.5))
            offset = float(cfg.get("LIMIT_OFFSET_PIPS", 6.0))

        risk_mkt = float(cfg.get("RISK_PCT_MKT", 0.5))
        risk_lmt = float(cfg.get("RISK_PCT_LMT", 0.5))

        self.execute_split_entry("M1_M3", side, MAGIC_M1M3_MKT, MAGIC_M1M3_LMT,
                                 sl_mkt, tp_mkt, offset, sl_lmt, tp_lmt, risk_mkt, risk_lmt)

    def evaluate_sniper(self, df: pd.DataFrame, now_utc: datetime):
        """Engine 2: 5-Tier Hybrid Symmetric Elite 4 State Transitions with High Conviction M1 Filter."""
        cfg = self.get_config().get("M15_SNIPER", {})
        if not cfg.get("ENABLED", False):
            return

        has_pos = len([p for p in (mt5.positions_get(symbol=SYMBOL) or []) if p.magic in [MAGIC_SNIPER_MKT, MAGIC_SNIPER_LMT]]) > 0
        has_lmt = len([o for o in (mt5.orders_get(symbol=SYMBOL) or []) if o.magic == MAGIC_SNIPER_LMT]) > 0
        if has_pos or has_lmt or (time.time() < self.cooldowns["SNIPER"]):
            return

        # 1. Market Hours Guard: Weekend / Closed
        is_open, mkt_reason, _ = is_market_open(SYMBOL, now_utc)
        if not is_open:
            return

        # 2. Global Sunday Reopen Blackout (Until Monday 00:00:00 UTC)
        dow = now_utc.weekday()
        if dow == 6 or (dow == 0 and now_utc.hour < 0):
            log(f"[SNIPER VETO] Global Sunday Reopen Blackout Active")
            return

        # 3. Friday Pre-Liquidation Cutoff (15:30 NY)
        if is_friday_pre_liquidation_cutoff(now_utc):
            log(f"[SNIPER VETO] Friday Pre-Liquidation Cutoff (>= 15:30 NY)")
            return

        # 4. Session Gate: 07:00 to 16:30 UTC
        h_utc = now_utc.hour
        m_utc = now_utc.minute
        time_decimal = h_utc + m_utc / 60.0
        session_start = float(cfg.get("SESSION_START_UTC", 0))
        session_end = float(cfg.get("SESSION_END_UTC", 16)) + float(cfg.get("SESSION_END_MIN_UTC", 30)) / 60.0
        if not (session_start <= time_decimal <= session_end):
            return

        # MTF Probabilities from 5-Tier Hybrid Live Slice
        mtf_df = self.compute_mtf_live_slice()
        latest = mtf_df.iloc[-1]
        b = self.mtf_bundle

        p_d1 = float(b["clf_d1"].predict_proba(latest[b["d1_features"]].fillna(0.0).values.reshape(1, -1))[0, 1])
        p_h4 = float(b["clf_h4"].predict_proba(latest[b["h4_features"]].fillna(0.0).values.reshape(1, -1))[0, 1])
        p_h1 = float(b["clf_h1"].predict_proba(latest[b["h1_features"]].fillna(0.0).values.reshape(1, -1))[0, 1])
        p_m15 = float(b["clf_m15"].predict_proba(latest[b["m15_features"]].fillna(0.0).values.reshape(1, -1))[0, 1])

        d1_dir = "BULL" if p_d1 >= 0.50 else "BEAR"
        h4_dir = "BULL" if p_h4 >= 0.50 else "BEAR"
        h1_dir = "BULL" if p_h1 >= 0.50 else "BEAR"
        m15_dir = "BULL" if p_m15 >= 0.50 else "BEAR"
        current_state = f"{d1_dir}_{h4_dir}_{h1_dir}_{m15_dir}"

        if self.prev_sniper_state is None:
            self.prev_sniper_state = current_state
            return

        # Check Transition Triggers (5-Tier MTF Symmetric Elite 4 Engine)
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
            sig_name = "M15 Turn Long: BULL_BULL_BEAR (H1 Pullback Bull Resumption)"
        elif trig_bear_bear_bull:
            trade_side = "SELL"
            sig_name = "M15 Turn Short: BEAR_BEAR_BULL (H1 Pullback Bear Resumption)"

        if trade_side:
            log(f"🎯 AUD/USD 5-TIER SNIPER SIGNAL DETECTED: {sig_name}")

            # Calculate M1 Momentum Conviction Probability
            latest_row = df.iloc[-1:]
            p_m1 = float(self.m1_bundle["model"].predict_proba(latest_row[self.m1_bundle["feature_cols"]].values)[0, 1])

            # High Conviction M1 Filter: BUY >= 0.60 / SELL <= 0.40
            m1_long_thr = float(cfg.get("M1_LONG_MIN_PROB", 0.60))
            m1_short_thr = float(cfg.get("M1_SHORT_MAX_PROB", 0.40))
            m1_pass = (p_m1 >= m1_long_thr) if trade_side == "BUY" else (p_m1 <= m1_short_thr)

            # Daily 200 EMA Wall Shield (False by default for AUDUSD: Neutral/Negative edge)
            d1_200_dist = float(latest.get("dist_d1_ema200_atr", 0.0))
            shield_enabled = cfg.get("D1_200_EMA_WALL_SHIELD", False)
            wall_buf = float(cfg.get("D1_200_EMA_WALL_BUFFER_ATR", 1.0))
            shield_block = False
            if shield_enabled:
                if trade_side == "BUY" and (-wall_buf <= d1_200_dist <= 0.0):
                    shield_block = True
                elif trade_side == "SELL" and (0.0 <= d1_200_dist <= wall_buf):
                    shield_block = True

            if not m1_pass:
                log(f"[SNIPER VETO] M1 High Conviction filter failed: P(M1)={p_m1:.3f} (Required: {'≥ 0.60' if trade_side=='BUY' else '≤ 0.40'})")
            elif shield_block:
                log(f"[SNIPER VETO] Daily 200 EMA Wall Shield Block: dist={d1_200_dist:.2f} ATR")
            else:
                atr_val = float(df["atr_15"].iloc[-1]) if "atr_15" in df.columns else 0.00045
                atr_pips = atr_val * PIP_MULT
                sl_mult = float(cfg.get("SL_ATR_MULT", 1.5))
                tp_mult = float(cfg.get("TP_ATR_MULT", 4.5))
                lmt_mult = float(cfg.get("LIMIT_ATR_MULT", 0.3))

                sl_pips_mkt = max(6.0, round(sl_mult * atr_pips, 1))
                tp_pips_mkt = max(18.0, round(tp_mult * atr_pips, 1))
                sl_pips_lmt = max(5.0, round((sl_mult * 0.85) * atr_pips, 1))
                tp_pips_lmt = max(18.0, round((tp_mult * 1.05) * atr_pips, 1))
                lmt_offset = max(2.5, round(lmt_mult * atr_pips, 1))

                risk_mkt = float(cfg.get("TRANCHE_1_RISK_PCT", 1.0))
                risk_lmt = float(cfg.get("TRANCHE_2_RISK_PCT", 1.0))

                log(f"🚀 EXECUTING AUD/USD 5-TIER SNIPER SPLIT ENTRY: {trade_side} | ATR={atr_pips:.1f}p | M1={p_m1:.3f}")
                self.execute_split_entry("SNIPER", trade_side, MAGIC_SNIPER_MKT, MAGIC_SNIPER_LMT,
                                         sl_pips_mkt, tp_pips_mkt, lmt_offset, sl_pips_lmt, tp_pips_lmt,
                                         risk_mkt, risk_lmt)

        self.prev_sniper_state = current_state

    def evaluate_sm1(self, df: pd.DataFrame, now_utc: datetime):
        """Engine 3: SM1 Swing Alpha + SM3 Swing Expansion + H4 TrendNet."""
        cfg = self.get_config().get("SM1", {})
        if not cfg.get("ENABLED", False):
            return

        has_pos = len([p for p in (mt5.positions_get(symbol=SYMBOL) or []) if p.magic in [MAGIC_SM1_MKT, MAGIC_SM1_LMT]]) > 0
        has_lmt = len([o for o in (mt5.orders_get(symbol=SYMBOL) or []) if o.magic == MAGIC_SM1_LMT]) > 0
        if has_pos or has_lmt or (time.time() < self.cooldowns["SM1"]):
            return

        # Market Hours Guard: Weekend / Closed
        is_open, mkt_reason, _ = is_market_open(SYMBOL, now_utc)
        if not is_open:
            return

        start_h = int(cfg.get("SESSION_START_UTC", 0))
        end_h = int(cfg.get("SESSION_END_UTC", 18))
        if not (start_h <= now_utc.hour <= end_h):
            return

        if cfg.get("ENABLE_US_NEWS_PAUSE", True):
            news_start = int(cfg.get("US_NEWS_PAUSE_START_UTC", 14))
            news_end = int(cfg.get("US_NEWS_PAUSE_END_UTC", 15))
            if news_start <= now_utc.hour <= news_end:
                return

        paradigm = str(cfg.get("PARADIGM", "PURE_SM1_SM3")).upper()
        latest = df.iloc[-1]
        latest_row = df.iloc[-1:]

        # 1. Probabilities
        p_sm1_l = float(self.sm1_long.predict_proba(latest_row[self.sm1_cfg["sm1_features"]].values)[0, 1])
        p_sm1_s = float(self.sm1_short.predict_proba(latest_row[self.sm1_cfg["sm1_features"]].values)[0, 1])
        p_sm3 = float(self.sm3_bundle["model"].predict_proba(latest_row[self.sm3_bundle["feature_cols"]].values)[0, 1])
        p_m3 = float(self.m3_bundle["model"].predict_proba(latest_row[self.m3_bundle["feature_cols"]].values)[0, 1])
        p_h4 = getattr(self, "latest_p_h4", 0.50)

        sm1_thr = float(cfg.get("SM1_THRESH", 0.48))
        sm3_thr = float(cfg.get("SM3_THRESH", 0.55))
        m3_thr = float(cfg.get("M3_GATE_THRESH", 0.40))
        h4_enabled = cfg.get("ENABLE_H4_TREND_OVERLAY", True)
        h4_bull = float(cfg.get("H4_BULL_THRESH", 0.50))
        h4_bear = float(cfg.get("H4_BEAR_THRESH", 0.50))

        side = None
        if "PURE_SM1_SM3" in paradigm:
            buy_valid = (p_sm1_l >= sm1_thr) and (p_sm3 >= sm3_thr) and (p_m3 >= m3_thr)
            sell_valid = (p_sm1_s >= sm1_thr) and (p_sm3 >= sm3_thr) and (p_m3 >= m3_thr)

            if h4_enabled:
                buy_valid = buy_valid and (p_h4 >= h4_bull)
                sell_valid = sell_valid and (p_h4 <= h4_bear)

            if buy_valid and sell_valid:
                side = "BUY" if p_sm1_l >= p_sm1_s else "SELL"
            elif buy_valid:
                side = "BUY"
            elif sell_valid:
                side = "SELL"
            else:
                return

            log(f"[SM1 PURE TRIGGER] {side} Signal Triggered: P(SM1)={'%.3f' % (p_sm1_l if side == 'BUY' else p_sm1_s)} >= {sm1_thr:.2f}, P(SM3)={p_sm3:.3f} >= {sm3_thr:.2f}, P(M3)={p_m3:.3f} >= {m3_thr:.2f}, P(H4)={p_h4:.3f}")

        else:
            # Tokyo Trend Sweep fallback
            sweep_low = int(latest.get("sweep_low_reject", 0)) == 1
            sweep_high = int(latest.get("sweep_high_reject", 0)) == 1
            if not (sweep_low or sweep_high):
                return
            cand_side = "BUY" if sweep_low else "SELL"
            p_sm1 = p_sm1_l if cand_side == "BUY" else p_sm1_s
            if p_sm1 < sm1_thr or p_m3 < m3_thr:
                return
            if h4_enabled:
                if cand_side == "BUY" and p_h4 < h4_bull:
                    return
                if cand_side == "SELL" and p_h4 > h4_bear:
                    return
            side = cand_side

        # Execute Split Entry
        target_mode = cfg.get("TARGET_MODE", "DYNAMIC_ATR")
        if target_mode == "DYNAMIC_ATR":
            atr_val = float(latest["atr_15"]) if "atr_15" in latest else 0.00045
            atr_pips = atr_val * PIP_MULT
            sl_mult = float(cfg.get("SL_ATR_MULT", 2.0))
            tp_mult = float(cfg.get("TP_ATR_MULT", 6.0))
            lmt_mult = float(cfg.get("LIMIT_ATR_MULT", 0.5))
            sl_mkt = max(6.0, round(sl_mult * atr_pips, 1))
            tp_mkt = max(18.0, round(tp_mult * atr_pips, 1))
            sl_lmt = max(5.0, round((sl_mult * 0.6) * atr_pips, 1))
            tp_lmt = max(18.0, round((tp_mult * 1.1) * atr_pips, 1))
            offset = max(2.5, round(lmt_mult * atr_pips, 1))
        else:
            sl_mkt = float(cfg.get("SL_PIPS_MKT", 25.0))
            tp_mkt = float(cfg.get("TP_PIPS_MKT", 75.0))
            sl_lmt = float(cfg.get("SL_PIPS_LMT", 13.0))
            tp_lmt = float(cfg.get("TP_PIPS_LMT", 87.0))
            offset = float(cfg.get("LIMIT_OFFSET_PIPS", 12.0))
        risk_mkt = float(cfg.get("RISK_PCT_MKT", 0.5))
        risk_lmt = float(cfg.get("RISK_PCT_LMT", 0.5))

        self.execute_split_entry("SM1", side, MAGIC_SM1_MKT, MAGIC_SM1_LMT,
                                 sl_mkt, tp_mkt, offset, sl_lmt, tp_lmt, risk_mkt, risk_lmt)

    def evaluate_eei(self, df: pd.DataFrame, now_utc: datetime):
        """Engine 4: Early Expansion Ignition (EEI) Option A with Layer 6 Dual Confluence."""
        cfg = self.get_config().get("EEI_EARLY_IGNITION", {})
        if not cfg.get("ENABLED", True):
            return

        # [NEW] NY Afternoon Deadzone Block (16:00 - 19:00 UTC)
        if 16 <= now_utc.hour < 19:
            return
            
        # [NEW] Mean-Reversion Guard (Block if distance from M15 EMA50 > 0.8 ATR)
        if len(df) > 50:
            import numpy as np
            last_c = float(df['close'].iloc[-1])
            ema50 = float(df['close'].ewm(span=50).mean().iloc[-1])
            tr = np.maximum(df['high'] - df['low'], np.maximum(abs(df['high'] - df['close'].shift()), abs(df['low'] - df['close'].shift())))
            atr14 = float(tr.rolling(14).mean().iloc[-1])
            dist_atr = abs(last_c - ema50) / (atr14 + 1e-9)
            if dist_atr > 0.8:
                return


        positions = [p for p in (mt5.positions_get(symbol=SYMBOL) or []) if p.magic == MAGIC_EEI]
        if positions or (time.time() < self.cooldowns["EEI"]):
            return

        # Market Hours Guard: Weekend / Closed
        is_open, mkt_reason, _ = is_market_open(SYMBOL, now_utc)
        if not is_open:
            return

        # Global Sunday Reopen Blackout (Until Monday 00:00:00 UTC)
        dow = now_utc.weekday()
        if dow == 6 or (dow == 0 and now_utc.hour < 0):
            return

        # Friday Pre-Liquidation Window (15:30 NY prior to 15:45 NY auto-liquidation)
        if is_friday_pre_liquidation_cutoff(now_utc):
            return

        # Session Hours Gate (Default 00:00 - 23:59 UTC)
        start_h = int(cfg.get("SESSION_START_UTC", 0))
        end_h = int(cfg.get("SESSION_END_UTC", 23))
        if not (start_h <= now_utc.hour <= end_h):
            return

        cut = float(cfg.get("MODEL_CUTOFF", 0.25))
        self.eei_detector.threshold = cut
        self.eei_detector.m1_edge_threshold = float(cfg.get("M1_EDGE_CUTOFF", 60.0))
        self.eei_detector.enable_dual_confluence = bool(cfg.get("ENABLE_DUAL_CONFLUENCE", True))
        self.eei_detector.d1_thresh = float(cfg.get("D1_THRESH", 0.50))
        self.eei_detector.h4_thresh = float(cfg.get("H4_THRESH", 0.50))
        self.eei_detector.sl_mult = float(cfg.get("SL_ATR_MULT", 1.10))
        self.eei_detector.tp_mult = float(cfg.get("TP_ATR_MULT", 4.50))

        eval_res = self.eei_detector.evaluate_live_candle(df, now_utc, threshold_override=cut)
        sig = eval_res.get("signal")
        if sig in ["BUY", "SELL"]:
            side = sig
            tick = mt5.symbol_info_tick(SYMBOL)
            sym_info = mt5.symbol_info(SYMBOL)
            acc = mt5.account_info()
            if not tick or not sym_info or not acc:
                return

            equity = float(acc.equity)
            sl_dist = eval_res["sl_dist"]
            sl_pips = max(4.0, sl_dist * PIP_MULT)

            pip_val = (sym_info.trade_tick_value / sym_info.trade_tick_size) * (1.0 / PIP_MULT)
            risk_pct = float(cfg.get("RISK_PCT", 1.0))
            lot = round(max(0.01, min((equity * (risk_pct / 100.0)) / (sl_pips * pip_val), 10.0)), 2)

            order_type = mt5.ORDER_TYPE_BUY if side == "BUY" else mt5.ORDER_TYPE_SELL
            entry_price = tick.ask if side == "BUY" else tick.bid

            # Recalculate SL/TP based on actual fill ask/bid
            if side == "BUY":
                sl_price = round(entry_price - sl_dist, 5)
                tp_price = round(entry_price + eval_res["tp_dist"], 5)
            else:
                sl_price = round(entry_price + sl_dist, 5)
                tp_price = round(entry_price - eval_res["tp_dist"], 5)

            req = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": SYMBOL,
                "volume": float(lot),
                "type": order_type,
                "price": entry_price,
                "sl": sl_price,
                "tp": tp_price,
                "deviation": 10,
                "magic": MAGIC_EEI,
                "comment": f"ANT AU EEI ({risk_pct}%)",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": get_filling_mode(SYMBOL),
            }

            res = send_guarded_entry_order(req, log)
            if res and res.retcode == mt5.TRADE_RETCODE_DONE:
                log(f"⚡ EXECUTION SUCCESS [EEI Option A]: {side} {lot} lots @ {entry_price:.5f} | SL: {sl_price:.5f} ({sl_pips:.1f}p) | TP: {tp_price:.5f} | P(3.5ATR)={eval_res['prob']:.3f} | M1 Edge={eval_res['m1_edge']:.1f}% | Ticket #{res.order}")
                self.active_tickets["EEI"] = res.order
                self.eei_detector.mark_swing_signaled(eval_res["swing_origin_time"])
            else:
                err = res.comment if res else mt5.last_error()
                log(f"❌ EXECUTION FAILED [EEI]: {err}")

    def write_telemetry(self, df: pd.DataFrame, now_utc: datetime):
        """Broadcasts live model probabilities, positions, and engine states to telemetry_AUDUSD.json."""
        try:
            if df is None or len(df) == 0:
                return

            latest_row = df.iloc[-1:]
            p_m1 = float(self.m1_bundle["model"].predict_proba(latest_row[self.m1_bundle["feature_cols"]].values)[0, 1])
            p_m3 = float(self.m3_bundle["model"].predict_proba(latest_row[self.m3_bundle["feature_cols"]].values)[0, 1])
            p_sm3 = float(self.sm3_bundle["model"].predict_proba(latest_row[self.sm3_bundle["feature_cols"]].values)[0, 1])

            # Predict MTF TrendNet probabilities from MTF slice
            mtf_df = self.compute_mtf_live_slice()
            latest_mtf = mtf_df.iloc[-1]
            b = self.mtf_bundle
            p_d1 = float(b["clf_d1"].predict_proba(latest_mtf[b["d1_features"]].fillna(0.0).values.reshape(1, -1))[0, 1])
            p_h4 = float(b["clf_h4"].predict_proba(latest_mtf[b["h4_features"]].fillna(0.0).values.reshape(1, -1))[0, 1])
            p_h1 = float(b["clf_h1"].predict_proba(latest_mtf[b["h1_features"]].fillna(0.0).values.reshape(1, -1))[0, 1])
            p_m15 = float(b["clf_m15"].predict_proba(latest_mtf[b["m15_features"]].fillna(0.0).values.reshape(1, -1))[0, 1])

            p_sm1_l = float(self.sm1_long.predict_proba(latest_row[self.sm1_cfg["sm1_features"]].values)[0, 1])
            p_sm1_s = float(self.sm1_short.predict_proba(latest_row[self.sm1_cfg["sm1_features"]].values)[0, 1])

            positions = mt5.positions_get(symbol=SYMBOL) or []
            orders = mt5.orders_get(symbol=SYMBOL) or []

            active_trades = []
            for p in positions:
                if p.magic in ALL_MAGICS:
                    eng = "M1_M3" if p.magic in [MAGIC_M1M3_MKT, MAGIC_M1M3_LMT] else ("SNIPER" if p.magic in [MAGIC_SNIPER_MKT, MAGIC_SNIPER_LMT] else ("SM1" if p.magic in [MAGIC_SM1_MKT, MAGIC_SM1_LMT] else "EEI"))
                    active_trades.append({
                        "ticket": p.ticket,
                        "engine": eng,
                        "magic": p.magic,
                        "type": "BUY" if p.type == mt5.ORDER_TYPE_BUY else "SELL",
                        "volume": p.volume,
                        "price_open": p.price_open,
                        "price_current": p.price_current,
                        "sl": p.sl,
                        "tp": p.tp,
                        "profit": p.profit
                    })

            d1_s = "BULL" if p_d1 >= 0.50 else "BEAR"
            h4_s = "BULL" if p_h4 >= 0.50 else "BEAR"
            h1_s = "BULL" if p_h1 >= 0.50 else "BEAR"
            m15_s = "BULL" if p_m15 >= 0.50 else "BEAR"
            mtf_state = f"{d1_s}_{h4_s}_{h1_s}_{m15_s}"

            cfg = self.get_config()
            cd_m1_rem = max(max(0.0, self.cooldowns["M1_M3"] - time.time()), get_remaining_cooldown(SYMBOL, [MAGIC_M1M3_MKT, MAGIC_M1M3_LMT], 900.0, "M1_M3"))
            cd_m1 = cd_m1_rem > 0
            cd_sn_rem = max(max(0.0, self.cooldowns["SNIPER"] - time.time()), get_remaining_cooldown(SYMBOL, [MAGIC_SNIPER_MKT, MAGIC_SNIPER_LMT], 900.0, "SNIPER"))
            cd_sn = cd_sn_rem > 0
            cd_sm_rem = max(max(0.0, self.cooldowns["SM1"] - time.time()), get_remaining_cooldown(SYMBOL, [MAGIC_SM1_MKT, MAGIC_SM1_LMT], 900.0, "SM1"))
            cd_sm = cd_sm_rem > 0
            cd_eei_rem = max(max(0.0, self.cooldowns["EEI"] - time.time()), get_remaining_cooldown(SYMBOL, [MAGIC_EEI], 900.0, "EEI"))
            cd_eei = cd_eei_rem > 0

            pos_m1 = [p for p in active_trades if p["engine"] == "M1_M3"]
            pos_sn = [p for p in active_trades if p["engine"] == "SNIPER"]
            pos_sm = [p for p in active_trades if p["engine"] == "SM1"]
            pos_eei = [p for p in active_trades if p["engine"] == "EEI" or p.get("magic") == MAGIC_EEI]
            orders_sn = [o for o in orders if o.magic in [MAGIC_SNIPER_LMT]]

            diag_m1 = evaluate_m1_m3_diagnostics(
                SYMBOL, cfg.get("M1_M3", {}), now_utc, p_m1, p_m3,
                cooldown_active=cd_m1, cooldown_rem_sec=cd_m1_rem, open_pos=pos_m1
            )
            diag_sniper = evaluate_sniper_diagnostics(
                SYMBOL, cfg.get("M15_SNIPER", {}), now_utc, mtf_state, p_h1=p_h1, p_h4=p_h4,
                cooldown_active=cd_sn, cooldown_rem_sec=cd_sn_rem, open_pos=pos_sn,
                pending_orders=orders_sn
            )
            diag_sm1 = evaluate_sm1_diagnostics(
                SYMBOL, cfg.get("SM1", {}), now_utc, p_sm1_l=p_sm1_l, p_sm1_s=p_sm1_s, p_sm3=p_sm3,
                is_l_sweep=False, is_s_sweep=False, cooldown_active=cd_sm, cooldown_rem_sec=cd_sm_rem,
                open_pos=pos_sm
            )

            eval_eei = self.eei_detector.evaluate_live_candle(df, now_utc)
            diag_eei = {
                "name": f"{SYMBOL} EEI Early Ignition (Option A)",
                "engine": "EEI_EARLY_IGNITION",
                "enabled": cfg.get("EEI_EARLY_IGNITION", {}).get("ENABLED", True),
                "magic": MAGIC_EEI,
                "status": "IN_POSITION" if pos_eei else ("COOLDOWN" if cd_eei else ("ARMED" if bool(eval_eei.get("in_zone", False)) else "SCANNING")),
                "primary_blocker": f"In Position #{pos_eei[0]['ticket']}" if pos_eei else (f"Post-exit cooldown active ({cd_eei_rem:.0f}s)" if cd_eei else str(eval_eei.get("reason", "Scanning"))),
                "prob_3_5atr": round(float(eval_eei.get("prob", 0.0)), 4),
                "model_cutoff": float(cfg.get("EEI_EARLY_IGNITION", {}).get("MODEL_CUTOFF", 0.25)),
                "m1_edge": round(float(eval_eei.get("m1_edge", 0.0)), 1),
                "m1_edge_min": float(cfg.get("EEI_EARLY_IGNITION", {}).get("M1_EDGE_CUTOFF", 60.0)),
                "p_d1": round(float(eval_eei.get("p_d1", 0.5)), 4) if eval_eei.get("p_d1") is not None else None,
                "p_h4": round(float(eval_eei.get("p_h4", 0.5)), 4) if eval_eei.get("p_h4") is not None else None,
                "in_detection_zone": bool(eval_eei.get("in_zone", False)),
                "dist_from_origin_atr": round(float(eval_eei.get("dist_atr", 0.0)), 2),
                "bars_from_origin": int(eval_eei.get("bars_from_origin", 0)),
                "swing_direction": str(eval_eei.get("direction", "NONE")),
                "signal": eval_eei.get("signal"),
                "reason": str(eval_eei.get("reason", "")),
                "sl_atr_mult": float(cfg.get("EEI_EARLY_IGNITION", {}).get("SL_ATR_MULT", 1.10)),
                "tp_atr_mult": float(cfg.get("EEI_EARLY_IGNITION", {}).get("TP_ATR_MULT", 4.50)),
                "cooldown_active": bool(cd_eei),
                "cooldown_rem_sec": round(float(cd_eei_rem), 1),
                "open_position": pos_eei[0] if pos_eei else None
            }

            tick = mt5.symbol_info_tick(SYMBOL)
            spot = tick.bid if tick else float(latest_row["close"].iloc[0])
            atr_pips = float(latest_row["m15_atr"].iloc[0]) * PIP_MULT if "m15_atr" in latest_row else 5.0

            telemetry = {
                "timestamp": now_utc.isoformat(),
                "symbol": SYMBOL,
                "spot": round(float(spot), 5),
                "atr_pips": round(float(atr_pips), 1),
                "mtf_state": mtf_state,
                "engines": {
                    "M1_M3": diag_m1,
                    "M15_SNIPER": diag_sniper,
                    "SM1": diag_sm1,
                    "EEI": diag_eei
                },
                "open_positions": active_trades,
                "breakeven_protection": "PERMANENTLY_DISABLED_BY_DESIGN"
            }
            write_telemetry_file(SYMBOL, telemetry)
        except Exception as e:
            log(f"⚠️ Error in write_telemetry: {e}")

    def run_cycle(self):
        """Performs a single evaluation cycle with M15 bar caching."""
        quick_bars = fetch_candles(SYMBOL, timeframe=mt5.TIMEFRAME_M15, count=2)
        if quick_bars is None or len(quick_bars) < 2:
            return

        latest_bar_time = quick_bars["time"].iloc[-1]
        is_new_bar = (self.last_evaluated_bar_time is None) or (latest_bar_time > self.last_evaluated_bar_time) or (self.cached_df is None)

        now_utc = datetime.now(timezone.utc)

        if is_new_bar:
            df = self.compute_latest_features()
            if df is None or len(df) < 50:
                return
            self.cached_df = df
            self.last_evaluated_bar_time = latest_bar_time

            # Compute live MTF and M1 status for bar announcement
            try:
                mtf_df = self.compute_mtf_live_slice()
                latest_mtf = mtf_df.iloc[-1]
                b = self.mtf_bundle
                p_d1 = float(b["clf_d1"].predict_proba(latest_mtf[b["d1_features"]].fillna(0.0).values.reshape(1, -1))[0, 1])
                p_h4 = float(b["clf_h4"].predict_proba(latest_mtf[b["h4_features"]].fillna(0.0).values.reshape(1, -1))[0, 1])
                p_h1 = float(b["clf_h1"].predict_proba(latest_mtf[b["h1_features"]].fillna(0.0).values.reshape(1, -1))[0, 1])
                p_m15 = float(b["clf_m15"].predict_proba(latest_mtf[b["m15_features"]].fillna(0.0).values.reshape(1, -1))[0, 1])
                self.prev_p_m15 = getattr(self, "latest_p_m15", p_m15)
                self.latest_p_d1 = p_d1
                self.latest_p_h4 = p_h4
                self.latest_p_h1 = p_h1
                self.latest_p_m15 = p_m15
                p_m1 = float(self.m1_bundle["model"].predict_proba(df.iloc[-1:][self.m1_bundle["feature_cols"]].values)[0, 1])
                d1_s = "BULL" if p_d1 >= 0.50 else "BEAR"
                h4_s = "BULL" if p_h4 >= 0.50 else "BEAR"
                h1_s = "BULL" if p_h1 >= 0.50 else "BEAR"
                m15_s = "BULL" if p_m15 >= 0.50 else "BEAR"
                log(f"⏰ New M15 Bar: {latest_bar_time.strftime('%Y-%m-%d %H:%M:%S')} UTC | AU: {df['close'].iloc[-1]:.5f} | MTF: {d1_s}_{h4_s}_{h1_s}_{m15_s} (D1:{p_d1:.2f} H4:{p_h4:.2f} H1:{p_h1:.2f} M15:{p_m15:.2f}) | M1: {p_m1:.3f}")
            except Exception as e:
                log(f"⏰ New M15 Bar: {latest_bar_time.strftime('%Y-%m-%d %H:%M:%S')} UTC | AU: {df['close'].iloc[-1]:.5f}")

            self.manage_orders_and_positions(df)
            # Evaluate each engine sequentially
            self.evaluate_m1_m3(df, now_utc)
            self.evaluate_sniper(df, now_utc)
            self.evaluate_sm1(df, now_utc)
            self.evaluate_eei(df, now_utc)
            self.write_telemetry(df, now_utc)
        else:
            # Intrabar fast path: position monitoring & telemetry (<1ms, 0% CPU)
            self.manage_orders_and_positions(self.cached_df)
            self.write_telemetry(self.cached_df, now_utc)

AUDUSDTripleEngine = AUDUSDQuadEngine

def main():
    log("=== AUD/USD AUTONOMOUS QUAD-ENGINE BOT STARTING ===")
    if not initialize_mt5():
        log("❌ MT5 Initialization failed. Exiting.")
        return

    engine = AUDUSDQuadEngine()
    log("🚀 AUD/USD Quad-Engine Portfolio Active. Monitoring M15 bars...")

    try:
        while True:
            try:
                engine.run_cycle()
            except Exception as e:
                log(f"⚠️ Exception in run_cycle: {e}")
            time.sleep(10)
    except KeyboardInterrupt:
        log("Bot stopped by user.")
    finally:
        shutdown_mt5()

if __name__ == "__main__":
    main()
