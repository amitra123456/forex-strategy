"""
USD/JPY Autonomous Production Trading Engine (Triple Engine Portfolio)
======================================================================
Sub-Engines Active:
  1. M1 + M3 Momentum Engine (Magic: 777101)
     - Trend Momentum (M1) backed by Macro Cross-Asset Gate (M3)
     - Dyn ATR SL: 2.0x + 1.5p | Dyn ATR TP: 2.8x | Max Hold: 16b (4h) | Alpha Exit >= 0.8R
  2. SM1 + SM3 Swing Alpha Engine (Magic: 777102)
     - Swing Rejection / Absorption (SM1) gated by Expansion Engine (SM3)
     - Dyn ATR SL: 1.5x + 4.5p | Dyn ATR TP: 2.0x | Max Hold: 36b (9h)
  3. M15 Sniper Pullback Engine (Magic: 777150 Market / 777151 Limit)
     - Multi-Timeframe Trend Classifiers (D1, H4, H1, M15) Combo 1 & 2
     - Option 4 Split Entry (Unified Targets):
         * Tranche 1: 1% Market Order (35p SL / 120p TP)
         * Tranche 2: 1% Buy Limit -5p (30p SL / 125p TP - R:R 1:4.17)
         * Limit Timeout: 16b (4h) | Runaway Cancel: +40p | Max Hold: 96b (24h)
All Engines:
  - Breakeven Protection: PERMANENTLY DISABLED BY DESIGN
  - Single-Position Discipline per sub-engine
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
from analysis.simulation_engine import compute_ml_probabilities
from trading.usdjpy_early_expansion_detector import USDJPYEarlyExpansionDetector
from trading.telemetry_writer import (
    write_telemetry_file, evaluate_m1_m3_diagnostics,
    evaluate_sniper_diagnostics, evaluate_sm1_diagnostics
)

SYMBOL = "USDJPY"
MAGIC_M1M3 = 777101
MAGIC_SM1SM3 = 777102
MAGIC_SNIPER_MKT = 777150
MAGIC_SNIPER_LMT = 777151
MAGIC_EEI = 777185
ALL_MAGICS = [MAGIC_M1M3, MAGIC_SM1SM3, MAGIC_SNIPER_MKT, MAGIC_SNIPER_LMT, MAGIC_EEI]

CONFIG_PATH = PROJECT_ROOT / "trading" / "dual_config.json"
TELEMETRY_PATH = PROJECT_ROOT / "trading" / "telemetry_USDJPY.json"
LOG_PATH = PROJECT_ROOT / "logs" / "usdjpy_bot.log"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

def log(msg: str):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] [USDJPY] {msg}"
    print(line)
    try:
        with open(LOG_PATH, "a", encoding="utf-8", errors="replace") as f:
            f.write(line + "\n")
    except Exception:
        pass

class USDJPYQuadEngine:
    def __init__(self):
        log("Initializing USD/JPY Autonomous Quad-Engine Portfolio (M1_M3, SM1_SM3, SNIPER, EEI)...")
        self.load_models()
        self.last_evaluated_bar_time = None
        self.prev_sniper_state = None
        self.active_sniper_setup = None
        self.latest_mtf_row = None
        self.latest_state_4way = "BEAR_BEAR_BEAR_BEAR"

        now_ts = time.time()
        self.cooldowns = {
            "M1_M3": get_cooldown_expiry_timestamp(SYMBOL, MAGIC_M1M3, 900.0, "M1_M3"),
            "SM1_SM3": get_cooldown_expiry_timestamp(SYMBOL, MAGIC_SM1SM3, 900.0, "SM1_SM3"),
            "SNIPER": get_cooldown_expiry_timestamp(SYMBOL, [MAGIC_SNIPER_MKT, MAGIC_SNIPER_LMT], 900.0, "SNIPER"),
            "EEI": get_cooldown_expiry_timestamp(SYMBOL, [MAGIC_EEI], 900.0, "EEI")
        }
        for eng, exp in self.cooldowns.items():
            if exp > now_ts:
                rem = exp - now_ts
                log(f"🛡️ Restored persistent cooldown for {eng}: {rem:.1f}s remaining.")

        self.active_tickets = {
            "M1_M3": None,
            "SM1_SM3": None,
            "SNIPER": None,
            "EEI": None
        }

    def load_models(self):
        log("Loading Production Models & Feature Matrices...")
        models_dir = PROJECT_ROOT / "models" / "live"

        # 1. Option 1 (Upgraded M1 + Zero-Overlap Challenger Veto, retiring old M3)
        from analysis.simulation_engine import Option1PassthroughModel
        self.m1_dict = {"model": Option1PassthroughModel(), "feature_cols": ["_opt1_p_m1"]}
        self.m3_dict = {"model": Option1PassthroughModel(), "feature_cols": ["_opt1_p_m3"]}

        # 2. SM1 & SM3 Models
        self.sm1_long = joblib.load(models_dir / "USDJPY_SM1_LONG.pkl")
        self.sm1_short = joblib.load(models_dir / "USDJPY_SM1_SHORT.pkl")
        self.sm3_model = joblib.load(models_dir / "USDJPY_SM3.pkl")
        with open(models_dir / "USDJPY_SM1_config.pkl", "rb") as f:
            self.sm1_cfg = pickle.load(f)

        self.sm1_features = [
            "candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_loc", "atr_ratio",
            "sweep_high_reject", "sweep_low_reject",
            "tokyo_fix_reversal_short", "gotobi_pre_fix_long", "zone_short_setup",
            "dist_ema50_atr", "dist_ema200_atr", "round_number_dist", "dist_to_zone", "zone_regime",
            "pre_tokyo_fix_ret", "mins_to_tokyo_fix", "gotobi_day"
        ]
        self.sm3_features = [
            "us_10y", "yield_curve_2_10", "us10y_diff_1d", "yield_curve_diff_1d",
            "vix", "vix_diff_1d", "sofr_12m", "us_surprise",
            "atr_ratio", "zone_regime", "mins_since_spike", "jpy_broad_ret_4b"
        ]

        # 3. MTF 5-Tier Hybrid Bundle for Sniper (12Y Trained)
        self.mtf_bundle = joblib.load(models_dir / "USDJPY_MTF_models.joblib")

        # 4. Base Historical Features for Dynamic MTF Resampling
        parquet_path = PROJECT_ROOT / "data" / "processed" / "usdjpy_mtf_features.parquet"
        self.base_df = pd.read_parquet(parquet_path)
        self.base_df["time"] = pd.to_datetime(self.base_df["time"], utc=True)
        self.base_df.sort_values("time", inplace=True)
        self.base_df.reset_index(drop=True, inplace=True)

        # 5. Daily Macro Dataset (Lagged for zero-lookahead)
        macro_path = PROJECT_ROOT / "15m_system" / "data" / "raw" / "macro_daily.csv"
        macro_df = pd.read_csv(macro_path)
        macro_df["Date"] = pd.to_datetime(macro_df["Date"], utc=True)
        macro_df.sort_values("Date", inplace=True)
        macro_df.set_index("Date", inplace=True)
        macro_df["us10y_diff_1d"] = macro_df["us_10y"].diff()
        macro_df["us2y_diff_1d"] = macro_df["us_2y"].diff()
        macro_df["yield_curve_2_10"] = macro_df["us_10y"] - macro_df["us_2y"]
        macro_df["yield_curve_diff_1d"] = macro_df["yield_curve_2_10"].diff()
        macro_df["vix_diff_1d"] = macro_df["vix"].diff()
        macro_df["dxy_diff_1d"] = macro_df["dxy"].pct_change()
        self.macro_lagged = macro_df.shift(1).ffill().bfill()
        self.macro_cols = [
            "us_10y", "us_2y", "us10y_diff_1d", "us2y_diff_1d",
            "yield_curve_2_10", "yield_curve_diff_1d", "vix", "vix_diff_1d",
            "dxy", "dxy_diff_1d", "sofr_12m", "us_surprise"
        ]

        # 6. EEI Option 2 + H4 Shield Detector
        self.eei_detector = USDJPYEarlyExpansionDetector(
            threshold=0.35, m1_edge_threshold=60.0, enable_h4_shield=True, h4_bull_min=0.40, h4_bear_max=0.60
        )
        log(f"All models, macro series, and EEI Option 2 Detector loaded successfully. Base dataset: {len(self.base_df):,} bars.")

    def get_config(self) -> dict:
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                return json.load(f).get("USDJPY", {})
        except Exception as e:
            log(f"Config read error: {e}")
            return {}

    def compute_mtf_live_slice(self) -> pd.DataFrame:
        """Constructs fresh 5-tier multi-timeframe feature slice merging live MT5 candles with base 12Y dataset."""
        df = self.base_df.copy()
        live_m15 = fetch_candles(SYMBOL, timeframe=mt5.TIMEFRAME_M15, count=100)
        if live_m15 is not None and len(live_m15) > 0:
            live_m15["time"] = pd.to_datetime(live_m15["time"], utc=True)
            if "volume" not in live_m15.columns and "tick_volume" in live_m15.columns:
                live_m15["volume"] = live_m15["tick_volume"]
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
                tr = np.maximum(df["high"] - df["low"], np.maximum(abs(df["high"] - df["close"].shift(1)), abs(df["low"] - df["close"].shift(1))))
                df["atr_15"] = tr.rolling(14).mean().bfill()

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
        h1["d1_h1_rsi_4b"] = h1["h1_rsi14"].diff(4).fillna(0.0)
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
        h4["d1_h4_rsi_4b"] = h4["h4_rsi14"].diff(4).fillna(0.0)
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
        d1["d1_d1_rsi_4b"] = d1["d1_rsi14"].diff(4).fillna(0.0)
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

        tail_m15 = df.tail(350).copy().reset_index(drop=True)
        m15_c = tail_m15["close"]
        m15_h = tail_m15["high"]
        m15_l = tail_m15["low"]
        m15_o = tail_m15["open"]
        m15_tr = np.maximum(m15_h - m15_l, np.maximum((m15_h - m15_c.shift(1)).abs(), (m15_l - m15_c.shift(1)).abs()))
        m15_atr = m15_tr.rolling(14).mean().bfill()
        m15_delta = m15_c.diff()
        m15_gain = (m15_delta.where(m15_delta > 0, 0)).rolling(14).mean()
        m15_loss = (-m15_delta.where(m15_delta < 0, 0)).rolling(14).mean()
        tail_m15["rsi_14"] = (100.0 - (100.0 / (1.0 + (m15_gain / (m15_loss + 1e-9))))).fillna(50.0)
        for sp in [20, 50, 200]:
            tail_m15[f"dist_ema{sp}_atr"] = (m15_c - m15_c.ewm(span=sp, adjust=False).mean()) / (m15_atr + 1e-6)
        tail_m15["ema_spread_20_50"] = tail_m15["dist_ema20_atr"] - tail_m15["dist_ema50_atr"]
        tail_m15["d1_rsi_1b"] = tail_m15["rsi_14"].diff(1).fillna(0.0)
        tail_m15["d1_rsi_3b"] = tail_m15["rsi_14"].diff(3).fillna(0.0)
        tail_m15["d2_rsi_1b"] = tail_m15["d1_rsi_1b"].diff(1).fillna(0.0)
        tail_m15["d1_ema_sp_3b"] = tail_m15["ema_spread_20_50"].diff(3).fillna(0.0)
        tail_m15 = tail_m15.tail(100).copy()

        h1_cols = ["h1_time_completed", "h1_ema20", "h1_ema50", "h1_ema200", "h1_atr14", "h1_rsi14", "h1_macd_hist", "h1_ret_4b", "d1_h1_rsi_4b"]
        h4_cols = ["h4_time_completed", "h4_ema20", "h4_ema50", "h4_ema200", "h4_atr14", "h4_rsi14", "h4_macd_hist", "h4_ret_6b", "d1_h4_rsi_4b"]
        d1_cols = ["d1_time_completed", "d1_ema20", "d1_ema50", "d1_ema200", "d1_atr14", "d1_rsi14", "d1_macd_hist", "d1_ret_5d", "d1_ret_20d", "d1_d1_rsi_4b"]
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

        merged["dist_w1_ema50_atr"] = (c - merged["w1_ema50"].values) / (merged["w1_atr14"].values + 1e-6)
        merged["dist_w1_ema200_atr"] = (c - merged["w1_ema200"].values) / (merged["w1_atr14"].values + 1e-6)
        merged["w1_ema_spread_20_50"] = (merged["w1_ema20"].values - merged["w1_ema50"].values) / (merged["w1_atr14"].values + 1e-6)

        return merged

    def compute_latest_features(self):
        """Constructs fresh multi-timeframe feature slice merging MT5 candles."""
        bars_uj = fetch_candles(SYMBOL, timeframe=mt5.TIMEFRAME_M15, count=400)
        bars_ej = fetch_candles("EURJPY", timeframe=mt5.TIMEFRAME_M15, count=400)
        bars_gj = fetch_candles("GBPJPY", timeframe=mt5.TIMEFRAME_M15, count=400)
        bars_aj = fetch_candles("AUDJPY", timeframe=mt5.TIMEFRAME_M15, count=400)
        bars_eu = fetch_candles("EURUSD", timeframe=mt5.TIMEFRAME_M15, count=400)
        bars_gu = fetch_candles("GBPUSD", timeframe=mt5.TIMEFRAME_M15, count=400)

        if bars_uj is None or len(bars_uj) < 100:
            return None

        df = bars_uj.copy()
        df["time"] = pd.to_datetime(df["time"], utc=True).astype("datetime64[us, UTC]")

        for b_sym, b_df in [("close_eurjpy", bars_ej), ("close_gbpjpy", bars_gj),
                            ("close_audjpy", bars_aj), ("close_eurusd", bars_eu),
                            ("close_gbpusd", bars_gu)]:
            if b_df is not None and len(b_df) > 0:
                tmp = b_df[["time", "close"]].rename(columns={"close": b_sym}).copy()
                tmp["time"] = pd.to_datetime(tmp["time"], utc=True).astype("datetime64[us, UTC]")
                df = df.merge(tmp, on="time", how="left")
            else:
                df[b_sym] = np.nan
            df[b_sym] = df[b_sym].ffill().bfill()

        # ATR
        close, high, low, open_p = df["close"], df["high"], df["low"], df["open"]
        tr1 = high - low
        tr2 = (high - close.shift(1)).abs()
        tr3 = (low - close.shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(14).mean().bfill()
        df["atr"] = atr
        df["atr_pips"] = atr * 100.0
        df["atr_ratio"] = atr / (atr.rolling(96).mean().bfill() + 1e-6)

        # Returns & Momentum
        for w in [1, 2, 3, 5, 8, 12, 16]:
            df[f"ret_{w}"] = close.pct_change(w).fillna(0.0)

        # RSI 14
        delta = close.diff()
        gain14 = delta.clip(lower=0).rolling(14).mean()
        loss14 = (-delta.clip(upper=0)).rolling(14).mean()
        df["rsi_14"] = (100.0 - (100.0 / (1.0 + (gain14 / (loss14 + 1e-10))))).fillna(50.0)

        # EMA Distances
        for span in [20, 50, 100, 200]:
            ema = close.ewm(span=span, adjust=False).mean()
            df[f"dist_ema{span}_atr"] = (close - ema) / (atr + 1e-6)

        df["ema_spread_20_50"] = df["dist_ema20_atr"] - df["dist_ema50_atr"]
        df["ema_spread_50_200"] = df["dist_ema50_atr"] - df["dist_ema200_atr"]

        # Candlestick Anatomy
        bar_range = (high - low).replace(0, 1e-6)
        df["candle_body_ratio"] = (close - open_p).abs() / bar_range
        df["upper_wick_ratio"] = (high - df[["open", "close"]].max(axis=1)) / bar_range
        df["lower_wick_ratio"] = (df[["open", "close"]].min(axis=1) - low) / bar_range
        df["close_loc"] = (close - low) / bar_range

        # Cross-asset Baskets & Drivers
        df["jpy_broad_ret_4b"] = ((df["close_eurjpy"].pct_change(4) + df["close_gbpjpy"].pct_change(4) + df["close_audjpy"].pct_change(4)) / 3.0).fillna(0.0)
        df["dxy_ex_jpy_ret_4b"] = (-(df["close_eurusd"].pct_change(4) * 0.6 + df["close_gbpusd"].pct_change(4) * 0.4)).fillna(0.0)
        df["usd_vs_jpy_driver"] = df["dxy_ex_jpy_ret_4b"] - df["jpy_broad_ret_4b"]

        # Tokyo Fix & Gotobi
        utc_hours = df["time"].dt.hour
        utc_mins = df["time"].dt.minute
        total_utc_mins = utc_hours * 60 + utc_mins
        fix_utc_min = 55
        mins_to_fix = np.where(total_utc_mins <= fix_utc_min, fix_utc_min - total_utc_mins, (1440 - total_utc_mins) + fix_utc_min)
        df["mins_to_tokyo_fix"] = np.clip(mins_to_fix, 0, 720)

        jst_time = df["time"] + pd.Timedelta(hours=9)
        jst_day = jst_time.dt.day
        jst_dow = jst_time.dt.dayofweek
        is_gotobi_raw = jst_day.isin([5, 10, 15, 20, 25, 30])
        is_fri_before_sat_gotobi = (jst_dow == 4) & ((jst_day + 1).isin([5, 10, 15, 20, 25, 30]))
        is_fri_before_sun_gotobi = (jst_dow == 4) & ((jst_day + 2).isin([5, 10, 15, 20, 25, 30]))
        df["gotobi_day"] = (is_gotobi_raw | is_fri_before_sat_gotobi | is_fri_before_sun_gotobi).astype(int)

        df["pre_tokyo_fix_ret"] = ((close - close.shift(16)) / (atr + 1e-6)).fillna(0.0)
        round_50p = np.round(close / 0.50) * 0.50
        df["round_number_dist"] = (close - round_50p).abs() * 100.0

        # Intervention Zone Dynamics
        df["dist_to_zone"] = (158.00 - close) / (atr + 1e-6)
        df["zone_regime"] = np.where(close >= 157.00, 1, 0)

        two_bar_drop = (close.shift(2) - close) / (atr + 1e-6)
        df["jpy_spike_flag"] = (two_bar_drop >= 3.0).astype(int)
        spike_indices = np.where(df["jpy_spike_flag"] == 1)[0]
        mins_since_spike = np.full(len(df), 1440.0)
        for idx in spike_indices:
            end_idx = min(len(df), idx + 96)
            elapsed = np.arange(0, end_idx - idx) * 15.0
            mins_since_spike[idx:end_idx] = np.minimum(mins_since_spike[idx:end_idx], elapsed)
        df["mins_since_spike"] = mins_since_spike

        df["sin_hour"] = np.sin(2 * np.pi * utc_hours / 24.0)
        df["cos_hour"] = np.cos(2 * np.pi * utc_hours / 24.0)
        df["day_of_week"] = df["time"].dt.dayofweek

        df["asian_high"] = high.rolling(32).max().shift(1)
        df["asian_low"] = low.rolling(32).min().shift(1)
        df["dist_to_asian_high_atr"] = ((high - df["asian_high"]) / (atr + 1e-6)).fillna(0.0)
        df["dist_to_asian_low_atr"] = ((low - df["asian_low"]) / (atr + 1e-6)).fillna(0.0)

        # SM1 Sweeps & Setups
        swing_len = 20
        df["swing_high_20"] = high.rolling(swing_len).max().shift(1)
        df["swing_low_20"] = low.rolling(swing_len).min().shift(1)
        df["sweep_high_reject"] = np.where((high > df["swing_high_20"]) & (close < df["swing_high_20"]), 1, 0)
        df["sweep_low_reject"] = np.where((low < df["swing_low_20"]) & (close > df["swing_low_20"]), 1, 0)
        is_post_fix_window = (utc_hours.isin([1, 2]))
        df["tokyo_fix_reversal_short"] = np.where(is_post_fix_window & (df["pre_tokyo_fix_ret"] >= 1.5), 1, 0)
        is_pre_fix_window = ((utc_hours == 22) | (utc_hours == 23) | ((utc_hours == 0) & (utc_mins <= 45)))
        df["gotobi_pre_fix_long"] = np.where((df["gotobi_day"] == 1) & is_pre_fix_window, 1, 0)
        df["zone_short_setup"] = np.where((df["zone_regime"] == 1) & (df["upper_wick_ratio"] > 0.4), 1, 0)

        # Macro lagged features
        for mc in self.macro_cols:
            df[mc] = self.macro_lagged[mc].iloc[-1]

        # Resample HTF Indicators
        h1 = df.set_index("time").resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
        h1["h1_ema20"] = h1["close"].ewm(span=20, adjust=False).mean()
        h1["h1_ema50"] = h1["close"].ewm(span=50, adjust=False).mean()
        h1["h1_ema200"] = h1["close"].ewm(span=200, adjust=False).mean()
        h1_tr = np.maximum(h1["high"] - h1["low"], np.maximum(abs(h1["high"] - h1["close"].shift(1)), abs(h1["low"] - h1["close"].shift(1))))
        h1["h1_atr14"] = h1_tr.rolling(14).mean().bfill()
        h1_delta = h1["close"].diff()
        h1_gain = (h1_delta.where(h1_delta > 0, 0)).rolling(14).mean()
        h1_loss = (-h1_delta.where(h1_delta < 0, 0)).rolling(14).mean()
        h1["h1_rsi14"] = (100 - (100 / (1 + (h1_gain / (h1_loss + 1e-9))))).fillna(50.0)
        h1_macd = h1["close"].ewm(span=12, adjust=False).mean() - h1["close"].ewm(span=26, adjust=False).mean()
        h1["h1_macd_hist"] = (h1_macd - h1_macd.ewm(span=9, adjust=False).mean()).fillna(0.0)
        h1["h1_ret_4b"] = ((h1["close"] / h1["close"].shift(4)) - 1.0).fillna(0.0)
        h1["d1_h1_rsi_4b"] = h1["h1_rsi14"].diff(4).fillna(0.0)
        h1["h1_time_completed"] = (h1["time"] + pd.Timedelta(hours=1)).astype("datetime64[us, UTC]")

        h4 = df.set_index("time").resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
        h4["h4_ema20"] = h4["close"].ewm(span=20, adjust=False).mean()
        h4["h4_ema50"] = h4["close"].ewm(span=50, adjust=False).mean()
        h4["h4_ema200"] = h4["close"].ewm(span=200, adjust=False).mean()
        h4_tr = np.maximum(h4["high"] - h4["low"], np.maximum(abs(h4["high"] - h4["close"].shift(1)), abs(h4["low"] - h4["close"].shift(1))))
        h4["h4_atr14"] = h4_tr.rolling(14).mean().bfill()
        h4_delta = h4["close"].diff()
        h4_gain = (h4_delta.where(h4_delta > 0, 0)).rolling(14).mean()
        h4_loss = (-h4_delta.where(h4_delta < 0, 0)).rolling(14).mean()
        h4["h4_rsi14"] = (100 - (100 / (1 + (h4_gain / (h4_loss + 1e-9))))).fillna(50.0)
        h4_macd = h4["close"].ewm(span=12, adjust=False).mean() - h4["close"].ewm(span=26, adjust=False).mean()
        h4["h4_macd_hist"] = (h4_macd - h4_macd.ewm(span=9, adjust=False).mean()).fillna(0.0)
        h4["h4_ret_6b"] = ((h4["close"] / h4["close"].shift(6)) - 1.0).fillna(0.0)
        h4["d1_h4_rsi_4b"] = h4["h4_rsi14"].diff(4).fillna(0.0)
        h4["h4_time_completed"] = (h4["time"] + pd.Timedelta(hours=4)).astype("datetime64[us, UTC]")

        d1 = df.set_index("time").resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
        d1["d1_ema20"] = d1["close"].ewm(span=20, adjust=False).mean()
        d1["d1_ema50"] = d1["close"].ewm(span=50, adjust=False).mean()
        d1["d1_ema200"] = d1["close"].ewm(span=200, adjust=False).mean()
        d1_tr = np.maximum(d1["high"] - d1["low"], np.maximum(abs(d1["high"] - d1["close"].shift(1)), abs(d1["low"] - d1["close"].shift(1))))
        d1["d1_atr14"] = d1_tr.rolling(14).mean().bfill()
        d1_delta = d1["close"].diff()
        d1_gain = (d1_delta.where(d1_delta > 0, 0)).rolling(14).mean()
        d1_loss = (-d1_delta.where(d1_delta < 0, 0)).rolling(14).mean()
        d1["d1_rsi14"] = (100 - (100 / (1 + (d1_gain / (d1_loss + 1e-9))))).fillna(50.0)
        d1_macd = d1["close"].ewm(span=12, adjust=False).mean() - d1["close"].ewm(span=26, adjust=False).mean()
        d1["d1_macd_hist"] = (d1_macd - d1_macd.ewm(span=9, adjust=False).mean()).fillna(0.0)
        d1["d1_ret_5d"] = ((d1["close"] / d1["close"].shift(5)) - 1.0).fillna(0.0)
        d1["d1_ret_20d"] = ((d1["close"] / d1["close"].shift(20)) - 1.0).fillna(0.0)
        d1["d1_d1_rsi_4b"] = d1["d1_rsi14"].diff(4).fillna(0.0)
        d1["d1_time_completed"] = (d1["time"] + pd.Timedelta(days=1)).astype("datetime64[us, UTC]")

        h1_cols = ["h1_time_completed", "h1_ema20", "h1_ema50", "h1_ema200", "h1_atr14", "h1_rsi14", "h1_macd_hist", "h1_ret_4b", "d1_h1_rsi_4b"]
        h4_cols = ["h4_time_completed", "h4_ema20", "h4_ema50", "h4_ema200", "h4_atr14", "h4_rsi14", "h4_macd_hist", "h4_ret_6b", "d1_h4_rsi_4b"]
        d1_cols = ["d1_time_completed", "d1_ema20", "d1_ema50", "d1_ema200", "d1_atr14", "d1_rsi14", "d1_macd_hist", "d1_ret_5d", "d1_ret_20d", "d1_d1_rsi_4b"]

        merged = pd.merge_asof(df.sort_values("time"), h1[h1_cols].sort_values("h1_time_completed"), left_on="time", right_on="h1_time_completed", direction="backward")
        merged = pd.merge_asof(merged.sort_values("time"), h4[h4_cols].sort_values("h4_time_completed"), left_on="time", right_on="h4_time_completed", direction="backward")
        merged = pd.merge_asof(merged.sort_values("time"), d1[d1_cols].sort_values("d1_time_completed"), left_on="time", right_on="d1_time_completed", direction="backward")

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

        # Alpha Lab Differentiated Velocity (d1) & Acceleration (d2) Features
        merged["d1_rsi_1b"] = merged["rsi_14"].diff(1).fillna(0.0)
        merged["d1_rsi_3b"] = merged["rsi_14"].diff(3).fillna(0.0)
        merged["d2_rsi_1b"] = merged["d1_rsi_1b"].diff(1).fillna(0.0)
        merged["d1_ema_sp_3b"] = merged["ema_spread_20_50"].diff(3).fillna(0.0)
        merged["d1_atr_ratio_3b"] = merged["atr_ratio"].diff(3).fillna(0.0)
        merged["d1_usd_jpy_drv_2b"] = merged["usd_vs_jpy_driver"].diff(2).fillna(0.0)
        merged["d1_jpy_broad_2b"] = merged["jpy_broad_ret_4b"].diff(2).fillna(0.0)

        from research.causal_diff_feature_engine import (
            enrich_live_df_for_differentiated_m1,
            enrich_live_df_for_orthogonal_m3,
        )
        from analysis.simulation_engine import compute_model3_probabilities
        merged = enrich_live_df_for_differentiated_m1(merged, SYMBOL)
        p_m1_arr = compute_ml_probabilities(merged, SYMBOL, "M15")
        p_m3_l_arr = compute_model3_probabilities(merged, SYMBOL, direction=1, timeframe="M15")
        p_m3_s_arr = compute_model3_probabilities(merged, SYMBOL, direction=-1, timeframe="M15")
        merged["_opt1_p_m1"] = p_m1_arr
        merged["_opt1_p_m3"] = np.where(p_m1_arr >= 0.50, p_m3_l_arr, p_m3_s_arr)
        merged = enrich_live_df_for_orthogonal_m3(merged, SYMBOL, p_m1_arr, trade_direction=None)
        return merged

    def check_common_shields(self, now_utc: datetime) -> tuple:
        h = now_utc.hour
        m = now_utc.minute
        # London Fix Shield: 14:00 - 16:45 UTC
        is_london_fix = (h == 14 or h == 15 or (h == 16 and m < 45))
        # Friday Pre-Liquidation Cutoff: >= 15:30 NY (per GEMINI.md, full Friday trading permitted until 15:45 NY liquidation)
        is_friday_derisk = is_friday_pre_liquidation_cutoff(now_utc)
        # Market Hours Guard: Weekend / Closed
        is_open, mkt_reason, _ = is_market_open(SYMBOL, now_utc)
        return is_london_fix, is_friday_derisk, (not is_open), mkt_reason

    # =========================================================================
    # 1. SUB-ENGINE 1: M1 + M3 MOMENTUM ENGINE
    # =========================================================================
    def evaluate_m1_m3(self, row: pd.Series, p0: float, atr: float, now_utc: datetime, equity: float):
        cfg = self.get_config().get("M1_M3", {})

        # Check existing positions with MAGIC_M1M3 first so exits run uninterrupted even when new entries are disabled
        positions = [p for p in (mt5.positions_get(symbol=SYMBOL) or []) if p.magic == MAGIC_M1M3]
        if positions:
            # Active trade management: Max-hold & Alpha Exit
            pos = positions[0]
            self.active_tickets["M1_M3"] = pos.ticket
            cur_ts = time.time()
            elapsed_sec = get_position_elapsed_seconds(pos, cur_ts)
            bars_held = int(elapsed_sec // 900)
            max_hold = int(cfg.get("MAX_HOLD_BARS", 16))

            pip_mult = 100.0
            is_buy = (pos.type == mt5.ORDER_TYPE_BUY)
            gain_pips = (pos.price_current - pos.price_open) * pip_mult if is_buy else (pos.price_open - pos.price_current) * pip_mult
            init_risk_pips = abs(pos.price_open - pos.sl) * pip_mult if pos.sl > 0 else 15.0
            float_r = gain_pips / init_risk_pips if init_risk_pips > 0 else 0.0

            cd_bars = int(cfg.get("POST_EXIT_COOLDOWN_BARS", 1))
            cooldown_sec = cd_bars * 900

            # Rule: Max Hold (16 bars / 4 hours)
            if bars_held >= max_hold:
                log(f"[M1+M3 EXPIRY] Ticket #{pos.ticket} held {bars_held}/{max_hold} bars. Liquidating at market.")
                close_mt5_position(pos.ticket)
                self.cooldowns["M1_M3"] = activate_cooldown(SYMBOL, "M1_M3", cooldown_sec)
                self.active_tickets["M1_M3"] = None
                return

            # Rule: Alpha Exit & Early Cut-Loss (Evaluated every 60s)
            now_ts = time.time()
            if now_ts - getattr(self, "last_m1_exit_eval_ts", 0) >= 60:
                self.last_m1_exit_eval_ts = now_ts
                from analysis.simulation_engine import compute_ml_probabilities
                df_exit = getattr(self, "_latest_feat_df", None)
                if df_exit is None or len(df_exit) < 50:
                    df_exit = fetch_candles(SYMBOL, timeframe=mt5.TIMEFRAME_M15, count=450)
                p_m1_arr = compute_ml_probabilities(df_exit, SYMBOL, "M15") if df_exit is not None else None
                p_m1_curr = float(p_m1_arr[-1]) if (p_m1_arr is not None and len(p_m1_arr) > 0) else 0.50
                m1_dir_edge = p_m1_curr if is_buy else (1.0 - p_m1_curr)
                comp_exit_prob = m1_dir_edge

                # Calibrated Pure Option 1 M1 Early Cut-Loss (< 0.40)
                if cfg.get("ENABLE_EARLY_CUT_LOSS", True) and float_r <= float(cfg.get("CUT_LOSS_MIN_R", -0.10)) and bars_held >= 1:
                    cut_thresh = float(cfg.get("CUT_LOSS_M1_THRESH", 0.40))
                    if comp_exit_prob < cut_thresh:
                        log(f"[OPTION1 EARLY CUT LOSS] Ticket #{pos.ticket} at {float_r:+.2f}R. Pure M1 Directional Edge collapsed to {comp_exit_prob:.1%} (< {cut_thresh:.1%}). Amputating trade early to preserve equity.")
                        close_mt5_position(pos.ticket)
                        self.cooldowns["M1_M3"] = activate_cooldown(SYMBOL, "M1_M3", cooldown_sec)
                        self.active_tickets["M1_M3"] = None
                        return

                # Alpha Profit Lock (>= +0.8R and composite fading < 0.50)
                if cfg.get("ENABLE_ALPHA_EXIT", True) and float_r >= float(cfg.get("ALPHA_EXIT_MIN_R", 0.8)):
                    if comp_exit_prob < 0.50:
                        log(f"[M1+M3 ALPHA EXIT] Ticket #{pos.ticket} secured +{float_r:.2f}R (+{gain_pips:.1f}p). Composite faded to {comp_exit_prob:.1%}. Liquidating to lock profit.")
                        close_mt5_position(pos.ticket)
                        self.cooldowns["M1_M3"] = activate_cooldown(SYMBOL, "M1_M3", cooldown_sec)
                        self.active_tickets["M1_M3"] = None
                        return
            return

        if self.active_tickets.get("M1_M3") is not None:
            closed_ticket = self.active_tickets["M1_M3"]
            cd_bars = int(cfg.get("POST_EXIT_COOLDOWN_BARS", 1))
            cooldown_sec = cd_bars * 900
            self.cooldowns["M1_M3"] = activate_cooldown(SYMBOL, "M1_M3", cooldown_sec)
            expiry_t = datetime.fromtimestamp(self.cooldowns["M1_M3"]).strftime("%H:%M:%S")
            log(f"⏸️ [M1+M3 COOLDOWN ACTIVATED] Position #{closed_ticket} closed (TP/SL). Post-exit cooldown active for {cd_bars} bar ({cooldown_sec//60} min) until {expiry_t}.")
            self.active_tickets["M1_M3"] = None

        if not cfg.get("ENABLED", True):
            return

        if time.time() < self.cooldowns["M1_M3"]:
            return

        is_open, mkt_reason, _ = is_market_open(SYMBOL, now_utc)
        if not is_open:
            return

        # Inference (use full 400+ bar cross-asset DataFrame when available; fallback to 450 bars)
        from analysis.simulation_engine import compute_ml_probabilities, compute_model3_probabilities
        bars = getattr(self, "_latest_feat_df", None)
        if bars is None or len(bars) < 200:
            bars = fetch_candles(SYMBOL, timeframe=mt5.TIMEFRAME_M15, count=450)
        p_m1 = float(compute_ml_probabilities(bars, SYMBOL, "M15")[-1]) if bars is not None else 0.50
        p_m3_l = float(compute_model3_probabilities(bars, SYMBOL, direction=1, timeframe="M15")[-1]) if bars is not None else 0.50
        p_m3_s = float(compute_model3_probabilities(bars, SYMBOL, direction=-1, timeframe="M15")[-1]) if bars is not None else 0.50

        is_fix, is_fri, is_mkt_closed, mkt_reason = self.check_common_shields(now_utc)
        is_tokyo_post = (now_utc.hour == 1 or (now_utc.hour == 2 and now_utc.minute <= 30))

        long_sig = (p_m1 >= float(cfg.get("LONG_THRESH", 0.54))) and (p_m3_l >= float(cfg.get("M3_GATE_THRESH", 0.50)))
        short_sig = (p_m1 <= float(cfg.get("SHORT_THRESH", 0.46))) and (p_m3_s >= float(cfg.get("M3_GATE_THRESH", 0.50)))

        if long_sig or short_sig:
            side = "BUY" if long_sig else "SELL"
            log(f"⚡ M1+M3 SIGNAL DETECTED: {side} | P(M1): {p_m1:.3f} | P(M3): {p_m3_l if long_sig else p_m3_s:.3f}")

            if is_mkt_closed:
                log(f"[M1+M3 VETO] Blocked {side} by Market Hours Guard: {mkt_reason}")
                return
            if is_fix and cfg.get("RULE_1_LONDON_FIX", True):
                log(f"[M1+M3 VETO] Blocked by Rule 1 (London Fix 14:00-16:45 UTC)")
                return
            if long_sig and is_tokyo_post and cfg.get("RULE_2_TOKYO_POSTFIX", True):
                log(f"[M1+M3 VETO] Blocked BUY by Rule 2 (Tokyo Post-Fix 01:00-02:30 UTC)")
                return
            if is_fri:
                log(f"[M1+M3 VETO] Blocked by Friday Pre-Liquidation Cutoff (>= 15:30 NY)")
                return
            if now_utc.hour in {21, 22, 23}:
                log(f"[M1+M3 VETO] Blocked {side} during Rollover Deadzone ({now_utc.hour:02d}:{now_utc.minute:02d} UTC)")
                return
            mtf_st = getattr(self, "latest_state_4way", "")
            if short_sig and mtf_st == "BULL_BULL_BULL_BULL":
                log(f"[M1+M3 VETO] Blocked SELL against 4-Tier Full Bullish Alignment (MTF={mtf_st})")
                return
            if long_sig and mtf_st == "BEAR_BEAR_BEAR_BEAR":
                log(f"[M1+M3 VETO] Blocked BUY against 4-Tier Full Bearish Alignment (MTF={mtf_st})")
                return

            tick = mt5.symbol_info_tick(SYMBOL)
            if not tick:
                return

            pip_val = 1000.0 / p0
            sl_pips = max(8.0, round(float(cfg.get("SL_ATR_MULT", 2.0)) * atr * 100.0 + float(cfg.get("SL_BUFFER_PIPS", 1.5)), 1))
            tp_pips = max(15.0, round(float(cfg.get("TP_ATR_MULT", 2.8)) * atr * 100.0, 1))

            risk_dollars = equity * (float(cfg.get("RISK_PCT", 1.0)) / 100.0)
            lot = round(max(0.01, min(risk_dollars / (sl_pips * pip_val), 10.0)), 2)

            order_type = mt5.ORDER_TYPE_BUY if long_sig else mt5.ORDER_TYPE_SELL
            price = tick.ask if long_sig else tick.bid
            sl = round(price - (sl_pips / 100.0), 3) if long_sig else round(price + (sl_pips / 100.0), 3)
            tp = round(price + (tp_pips / 100.0), 3) if long_sig else round(price - (tp_pips / 100.0), 3)

            req = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": SYMBOL,
                "volume": float(lot),
                "type": order_type,
                "price": price,
                "sl": sl,
                "tp": tp,
                "deviation": 10,
                "magic": MAGIC_M1M3,
                "comment": "ANT USDJPY M1+M3",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": get_filling_mode(SYMBOL),
            }
            if is_mkt_closed:
                log(f"[MARKET GUARD] Blocked {side} order execution: {mkt_reason}")
                return
            res = send_guarded_entry_order(req, log)
            if res and res.retcode == mt5.TRADE_RETCODE_DONE:
                log(f"✅ M1+M3 {side} Order FILLED! Ticket #{res.order} | Lots: {lot} @ {price:.3f} | SL: {sl:.3f} | TP: {tp:.3f}")
            else:
                err = res.comment if res else mt5.last_error()
                log(f"❌ M1+M3 {side} Order FAILED: {err}")

    # =========================================================================
    # 2. SUB-ENGINE 2: SM1 + SM3 SWING ALPHA ENGINE
    # =========================================================================
    def evaluate_sm1_sm3(self, row: pd.Series, p0: float, atr: float, now_utc: datetime, equity: float):
        cfg = self.get_config().get("SM1_SM3", {})
        if not cfg.get("ENABLED", True):
            return

        positions = [p for p in (mt5.positions_get(symbol=SYMBOL) or []) if p.magic == MAGIC_SM1SM3]
        if positions:
            pos = positions[0]
            self.active_tickets["SM1_SM3"] = pos.ticket
            cur_ts = time.time()
            elapsed_sec = get_position_elapsed_seconds(pos, cur_ts)
            bars_held = int(elapsed_sec // 900)
            max_hold = int(cfg.get("MAX_HOLD_BARS", 36))

            if bars_held >= max_hold:
                log(f"[SM1+SM3 EXPIRY] Ticket #{pos.ticket} held {bars_held}/{max_hold} bars (9h). Liquidating at market.")
                close_mt5_position(pos.ticket)
                cd_bars = int(cfg.get("POST_EXIT_COOLDOWN_BARS", 1))
                cooldown_sec = cd_bars * 900
                self.cooldowns["SM1_SM3"] = activate_cooldown(SYMBOL, "SM1_SM3", cooldown_sec)
                self.active_tickets["SM1_SM3"] = None
            return

        if self.active_tickets.get("SM1_SM3") is not None:
            closed_ticket = self.active_tickets["SM1_SM3"]
            cd_bars = int(cfg.get("POST_EXIT_COOLDOWN_BARS", 1))
            cooldown_sec = cd_bars * 900
            self.cooldowns["SM1_SM3"] = activate_cooldown(SYMBOL, "SM1_SM3", cooldown_sec)
            expiry_t = datetime.fromtimestamp(self.cooldowns["SM1_SM3"]).strftime("%H:%M:%S")
            log(f"⏸️ [SM1+SM3 COOLDOWN ACTIVATED] Position #{closed_ticket} closed (TP/SL). Post-exit cooldown active for {cd_bars} bar ({cooldown_sec//60} min) until {expiry_t}.")
            self.active_tickets["SM1_SM3"] = None

        if time.time() < self.cooldowns["SM1_SM3"]:
            return

        is_open, mkt_reason, _ = is_market_open(SYMBOL, now_utc)
        if not is_open:
            return

        p_sm1_l = float(self.sm1_long.predict_proba(row[self.sm1_features].values.reshape(1, -1))[0, 1])
        p_sm1_s = float(self.sm1_short.predict_proba(row[self.sm1_features].values.reshape(1, -1))[0, 1])
        p_sm3 = float(self.sm3_model.predict_proba(row[self.sm3_features].values.reshape(1, -1))[0, 1])

        sm3_gate_th = float(cfg.get("SM3_GATE_THRESH", 0.55))
        sm1_th = float(cfg.get("SM1_LONG_THRESH", 0.70))
        in_zone = int(row.get("zone_regime", 0))

        long_sig = (p_sm1_l >= sm1_th) and (p_sm3 >= sm3_gate_th) and (in_zone == 0)
        short_sig = (p_sm1_s >= sm1_th) and (p_sm3 >= sm3_gate_th) and (in_zone == 0)

        if long_sig or short_sig:
            side = "BUY" if long_sig else "SELL"
            log(f"🎯 SM1+SM3 SWING SIGNAL: {side} | P(SM1): {p_sm1_l if long_sig else p_sm1_s:.3f} | P(SM3 Gate): {p_sm3:.3f}")

            # Parabolic Guard
            if cfg.get("ENABLE_PARABOLIC_GUARD", True):
                dist_ema200 = abs(float(row.get("dist_ema200_atr", 0.0)))
                max_ema = float(cfg.get("MAX_EMA200_DIST_ATR", 13.0))
                if dist_ema200 > max_ema:
                    log(f"[SM1+SM3 VETO] Parabolic Guard: Dist to EMA200 ({dist_ema200:.1f} ATR) > {max_ema:.1f}")
                    return

            is_fix, is_fri, is_mkt_closed, mkt_reason = self.check_common_shields(now_utc)
            if is_mkt_closed:
                log(f"[SM1+SM3 VETO] Blocked: {mkt_reason}")
                return
            if is_fix and cfg.get("ENABLE_LONDON_FIX_SHIELD", True):
                log(f"[SM1+SM3 VETO] London Fix Shield Active (14:00-16:45 UTC)")
                return
            if is_fri:
                log(f"[SM1+SM3 VETO] Friday De-Risk Shield Active (>= 12:00 UTC)")
                return

            tick = mt5.symbol_info_tick(SYMBOL)
            if not tick:
                return

            pip_val = 1000.0 / p0
            sl_pips = max(8.0, round(float(cfg.get("SL_ATR_MULT", 1.5)) * atr * 100.0 + float(cfg.get("SL_BUFFER_PIPS", 4.5)), 1))
            tp_pips = max(15.0, round(float(cfg.get("TP_ATR_MULT", 2.0)) * atr * 100.0, 1))

            risk_dollars = equity * (float(cfg.get("RISK_PCT", 1.0)) / 100.0)
            lot = round(max(0.01, min(risk_dollars / (sl_pips * pip_val), 10.0)), 2)

            order_type = mt5.ORDER_TYPE_BUY if long_sig else mt5.ORDER_TYPE_SELL
            price = tick.ask if long_sig else tick.bid
            sl = round(price - (sl_pips / 100.0), 3) if long_sig else round(price + (sl_pips / 100.0), 3)
            tp = round(price + (tp_pips / 100.0), 3) if long_sig else round(price - (tp_pips / 100.0), 3)

            req = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": SYMBOL,
                "volume": float(lot),
                "type": order_type,
                "price": price,
                "sl": sl,
                "tp": tp,
                "deviation": 10,
                "magic": MAGIC_SM1SM3,
                "comment": "ANT USDJPY SM1+SM3",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": get_filling_mode(SYMBOL),
            }
            is_open, mkt_reason, _ = is_market_open(SYMBOL, now_utc)
            if not is_open:
                log(f"[MARKET GUARD] Blocked SM1+SM3 {side} order execution: {mkt_reason}")
                return
            res = send_guarded_entry_order(req, log)
            if res and res.retcode == mt5.TRADE_RETCODE_DONE:
                log(f"✅ SM1+SM3 {side} Order FILLED! Ticket #{res.order} | Lots: {lot} @ {price:.3f} | SL: {sl:.3f} | TP: {tp:.3f}")
            else:
                err = res.comment if res else mt5.last_error()
                log(f"❌ SM1+SM3 {side} Order FAILED: {err}")

    # =========================================================================
    # =========================================================================
    # 3. SUB-ENGINE 3: M15 SNIPER PULLBACK ENGINE (5-TIER HYBRID ASYMMETRIC ELITE 3)
    # =========================================================================
    def evaluate_sniper(self, row: pd.Series, p0: float, now_utc: datetime, equity: float, p_m1: float):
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

        # Manage existing Sniper setup
        self.manage_sniper_setup(row, p_m1)

        has_open_sniper = len([p for p in (mt5.positions_get(symbol=SYMBOL) or []) if p.magic in [MAGIC_SNIPER_MKT, MAGIC_SNIPER_LMT]]) > 0
        has_pending_sniper = len([o for o in (mt5.orders_get(symbol=SYMBOL) or []) if o.magic == MAGIC_SNIPER_LMT]) > 0

        if has_open_sniper or has_pending_sniper or (time.time() < self.cooldowns["SNIPER"]):
            self.prev_sniper_state = current_state
            return

        is_open, mkt_reason, _ = is_market_open(SYMBOL, now_utc)
        if not is_open:
            self.prev_sniper_state = current_state
            return

        # Setup Detection: 5-Tier Asymmetric Elite 3
        # 1. BULL_BULL_BULL -> M15 turn to BULL (Full Bullish Trend Alignment - Core Long)
        trig_bull_bull_bull = (self.prev_sniper_state == "BULL_BULL_BULL_BEAR" and current_state == "BULL_BULL_BULL_BULL") and cfg.get("ENABLE_BULL_BULL_BULL_LONG", True)

        # 2. BEAR_BEAR_BEAR -> M15 turn to BEAR (Full Bearish Trend Alignment - Core Short)
        trig_bear_bear_bear = (self.prev_sniper_state == "BEAR_BEAR_BEAR_BULL" and current_state == "BEAR_BEAR_BEAR_BEAR") and cfg.get("ENABLE_BEAR_BEAR_BEAR_SHORT", True)

        # 3. BEAR_BEAR_BULL -> M15 turn to BEAR (Bear Trend Hourly Bounce Short - Short Dip)
        trig_bear_bear_bull = (self.prev_sniper_state == "BEAR_BEAR_BULL_BULL" and current_state == "BEAR_BEAR_BULL_BEAR") and cfg.get("ENABLE_BEAR_BEAR_BULL_SHORT", True)

        trade_side = None
        sig_name = None

        if trig_bull_bull_bull:
            trade_side = "BUY"
            sig_name = "M15 Turn Long: BULL_BULL_BULL (Full Trend Alignment Long)"
        elif trig_bear_bear_bear:
            trade_side = "SELL"
            sig_name = "M15 Turn Short: BEAR_BEAR_BEAR (Full Trend Alignment Short)"
        elif trig_bear_bear_bull:
            trade_side = "SELL"
            sig_name = "M15 Turn Short: BEAR_BEAR_BULL (Bear Trend Hourly Dip Short)"

        if trade_side:
            log(f"🎯 USD/JPY 5-TIER M15 SNIPER REVERSAL DETECTED: {sig_name}")

            # 1. Global Sunday Reopen Blackout (Until Monday 00:00:00 UTC)
            dow = now_utc.weekday()
            if dow == 6 or (dow == 0 and now_utc.hour < 0):
                log(f"[SNIPER VETO] Global Sunday Reopen Blackout Active")
                return

            # 2. Friday Pre-Liquidation Cutoff (15:30 NY)
            if is_friday_pre_liquidation_cutoff(now_utc):
                log(f"[SNIPER VETO] Friday Pre-Liquidation Cutoff (>= 15:30 NY)")
                return

            # 3. Session Gate: 07:00 to 16:30 UTC (Trimmed Post-London Lull)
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

            # 5. Daily 200 EMA Wall Shield (Default False for USD/JPY)
            d1_200_dist = float(row.get("dist_d1_ema200_atr", 0.0))
            shield_enabled = cfg.get("D1_200_EMA_WALL_SHIELD", False)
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
                log(f"[SNIPER VETO] Daily 200 EMA Shield Block: dist={d1_200_dist:.2f} ATR")
            else:
                atr_val = float(row.get("atr_15", row.get("atr", 0.15)))
                self.execute_sniper_split_entry(p0, trade_side, sig_name, equity, cfg, atr_val=atr_val)

        self.prev_sniper_state = current_state

    def execute_sniper_split_entry(self, p0: float, side: str, sig_name: str, equity: float, cfg: dict, atr_val: float = 0.15):
        tick = mt5.symbol_info_tick(SYMBOL)
        if not tick:
            return

        atr_pips = atr_val * 100.0
        sl_mult = float(cfg.get("SL_ATR_MULT", 1.5))
        tp_mult = float(cfg.get("TP_ATR_MULT", 4.5))
        lmt_mult = float(cfg.get("LIMIT_ATR_MULT", 0.3))

        sl_pips_mkt = max(8.0, round(sl_mult * atr_pips, 1))
        tp_pips_mkt = max(24.0, round(tp_mult * atr_pips, 1))
        sl_pips_lmt = max(7.0, round((sl_mult * 0.85) * atr_pips, 1))
        tp_pips_lmt = max(24.0, round((tp_mult * 1.05) * atr_pips, 1))
        lmt_offset = max(2.0, round(lmt_mult * atr_pips, 1))

        risk_mkt_dollars = equity * (float(cfg.get("TRANCHE_1_RISK_PCT", 1.0)) / 100.0)
        risk_lmt_dollars = equity * (float(cfg.get("TRANCHE_2_RISK_PCT", 1.0)) / 100.0)

        pip_val = 1000.0 / p0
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
        sl_price = round(p0 - (sl_pips_mkt / 100.0), 3) if is_buy else round(p0 + (sl_pips_mkt / 100.0), 3)
        tp_price = round(p0 + (tp_pips_mkt / 100.0), 3) if is_buy else round(p0 - (tp_pips_mkt / 100.0), 3)
        lmt_price = round(p0 - (lmt_offset / 100.0), 3) if is_buy else round(p0 + (lmt_offset / 100.0), 3)

        log(f"⚡ FIRING USD/JPY 5-TIER SNIPER OPTION 4 SPLIT ENTRY: {sig_name}")
        log(f"   Side: {side} | P0: {p0:.3f} | Unified SL: {sl_price:.3f} ({sl_pips_mkt:.1f}p) | Unified TP: {tp_price:.3f} ({tp_pips_mkt:.1f}p)")

        is_open, mkt_reason, _ = is_market_open(SYMBOL)
        if not is_open:
            log(f"[MARKET GUARD] Blocked Sniper order execution: {mkt_reason}")
            return

        # Tranche 1: Market Order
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
            "comment": "ANT UJ Sniper Mkt (1%)",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": get_filling_mode(SYMBOL),
        }
        res_mkt = send_guarded_entry_order(mkt_req, log)
        mkt_ticket = res_mkt.order if (res_mkt and res_mkt.retcode == mt5.TRADE_RETCODE_DONE) else None
        if mkt_ticket:
            log(f"   ✅ Sniper Tranche 1 (Market 1%) FILLED! Ticket #{mkt_ticket} @ {mkt_price:.3f}")
        else:
            log(f"   ❌ Sniper Tranche 1 FAILED: {getattr(res_mkt, 'comment', 'Unknown')}")
            return

        # Tranche 2: Limit Order (-0.3 ATR Pullback)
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
            "comment": "ANT UJ Sniper Lmt (1%)",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": get_filling_mode(SYMBOL),
        }
        res_lmt = send_guarded_entry_order(lmt_req, log)
        lmt_ticket = res_lmt.order if (res_lmt and res_lmt.retcode == mt5.TRADE_RETCODE_DONE) else None
        if lmt_ticket:
            log(f"   🎯 Sniper Tranche 2 ({side} Limit 1%) PLACED! Order #{lmt_ticket} @ {lmt_price:.3f} (R:R 1:4.17)")
        else:
            log(f"   ❌ Sniper Tranche 2 FAILED: {getattr(res_lmt, 'comment', 'Unknown')}")

        self.active_sniper_setup = {
            "p0": p0,
            "side": side,
            "start_time": time.time(),
            "lmt_ticket": lmt_ticket,
            "mkt_ticket": mkt_ticket
        }

    def manage_sniper_setup(self, row: pd.Series, p_m1_curr: float = 0.50):
        cfg = self.get_config().get("M15_SNIPER", {})
        positions = [p for p in (mt5.positions_get(symbol=SYMBOL) or []) if p.magic in [MAGIC_SNIPER_MKT, MAGIC_SNIPER_LMT]]
        pending_limits = [o for o in (mt5.orders_get(symbol=SYMBOL) or []) if o.magic == MAGIC_SNIPER_LMT]

        tick = mt5.symbol_info_tick(SYMBOL)
        cur_price = tick.bid if tick else 0.0

        # Limit Order Expiration & Runaway Cancel
        if self.active_sniper_setup and pending_limits:
            p0 = self.active_sniper_setup["p0"]
            side = self.active_sniper_setup.get("side", "BUY")
            elapsed_sec = time.time() - self.active_sniper_setup["start_time"]
            bars_waited = elapsed_sec // 900
            runaway_pips = (cur_price - p0) * 100.0 if side == "BUY" else (p0 - cur_price) * 100.0

            if runaway_pips >= float(cfg.get("RUNAWAY_CANCEL_PIPS", 40.0)):
                log(f"[SNIPER CANCEL LIMIT] Price surged +{runaway_pips:.1f}p toward TP. Cancelling Limit #{pending_limits[0].ticket}.")
                mt5.order_send({"action": mt5.TRADE_ACTION_REMOVE, "order": pending_limits[0].ticket})
            elif bars_waited >= int(cfg.get("LIMIT_MAX_WAIT_BARS", 16)):
                log(f"[SNIPER EXPIRE LIMIT] Limit waited {bars_waited}/16 bars. Cancelling Limit #{pending_limits[0].ticket}.")
                mt5.order_send({"action": mt5.TRADE_ACTION_REMOVE, "order": pending_limits[0].ticket})

        # Active Positions: 32-Bar Max-Hold & 5m Rolling Alpha Exit
        cd_bars = int(cfg.get("POST_EXIT_COOLDOWN_BARS", 1))
        cooldown_sec = cd_bars * 900

        if positions:
            self.active_tickets["SNIPER"] = positions[0].ticket
            cur_ts = time.time()
            for p in positions:
                elapsed_sec = get_position_elapsed_seconds(p, cur_ts)
                bars_held = int(elapsed_sec // 900)
                max_hold = int(cfg.get("MAX_HOLD_BARS", 32))

                if bars_held >= max_hold:
                    log(f"[SNIPER MAX-HOLD] Position #{p.ticket} reached {bars_held}/{max_hold} bars (8h). Liquidating.")
                    close_mt5_position(p.ticket)
                    self.cooldowns["SNIPER"] = activate_cooldown(SYMBOL, "SNIPER", cooldown_sec)
                    self.active_tickets["SNIPER"] = None
                    continue

                grace_sec = int(cfg.get("ROLLING_ALPHA_GRACE_SEC", 600))
                now_ts = time.time()
                if elapsed_sec >= grace_sec and cfg.get("ENABLE_ROLLING_ALPHA_EXIT", True) and (now_ts - getattr(self, "last_sniper_exit_eval_ts", 0) >= 60):
                    self.last_sniper_exit_eval_ts = now_ts
                    pos_is_buy = (p.type == mt5.ORDER_TYPE_BUY)
                    flipped = (p_m1_curr < 0.50) if pos_is_buy else (p_m1_curr > 0.50)
                    if flipped:
                        log(f"[SNIPER ALPHA EXIT] Position #{p.ticket} M1 conviction flipped adverse ({p_m1_curr:.1%}). Liquidating.")
                        close_mt5_position(p.ticket)
                        self.cooldowns["SNIPER"] = activate_cooldown(SYMBOL, "SNIPER", cooldown_sec)
                        self.active_tickets["SNIPER"] = None
                        continue
        else:
            if self.active_tickets.get("SNIPER") is not None:
                closed_ticket = self.active_tickets["SNIPER"]
                self.cooldowns["SNIPER"] = activate_cooldown(SYMBOL, "SNIPER", cooldown_sec)
                expiry_t = datetime.fromtimestamp(self.cooldowns["SNIPER"]).strftime("%H:%M:%S")
                log(f"⏸️ [SNIPER COOLDOWN ACTIVATED] Position #{closed_ticket} closed (TP/SL). Post-exit cooldown active for {cd_bars} bar ({cooldown_sec//60} min) until {expiry_t}.")
                self.active_tickets["SNIPER"] = None
            if self.active_sniper_setup and not pending_limits:
                self.active_sniper_setup = None
                self.cooldowns["SNIPER"] = activate_cooldown(SYMBOL, "SNIPER", cooldown_sec)

    # =========================================================================
    # 4. SUB-ENGINE 4: EARLY EXPANSION IGNITION (EEI) OPTION 2 (MAGIC: 777185)
    # =========================================================================
    def evaluate_eei(self, bars: pd.DataFrame, now_utc: datetime, equity: float):
        cfg = self.get_config().get("EEI_EARLY_IGNITION", {})
        if not cfg.get("ENABLED", True):
            return

        # Check existing positions with MAGIC_EEI first so expiry exits run uninterrupted
        positions = [p for p in (mt5.positions_get(symbol=SYMBOL) or []) if p.magic == MAGIC_EEI]
        if positions:
            pos = positions[0]
            self.active_tickets["EEI"] = pos.ticket
            cur_ts = time.time()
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

        cut = float(cfg.get("MODEL_CUTOFF", 0.35))
        self.eei_detector.enable_h4_shield = cfg.get("ENABLE_H4_SHIELD", True)
        self.eei_detector.h4_bull_min = float(cfg.get("H4_BULL_MIN", 0.40))
        self.eei_detector.h4_bear_max = float(cfg.get("H4_BEAR_MAX", 0.60))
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
            sl_pips = max(5.0, sl_dist * 100.0)
            sym_info = mt5.symbol_info(SYMBOL)
            pip_val = (sym_info.trade_tick_value / sym_info.trade_tick_size) * 0.01 if sym_info else 6.5
            lot = round(max(0.01, min(risk_dollars / (sl_pips * pip_val), 10.0)), 2)

            order_type = mt5.ORDER_TYPE_BUY if is_buy else mt5.ORDER_TYPE_SELL

            req = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": SYMBOL,
                "volume": float(lot),
                "type": order_type,
                "price": float(entry_price),
                "sl": float(sl),
                "tp": float(tp),
                "deviation": 20,
                "magic": MAGIC_EEI,
                "comment": "USDJPY_EEI_IGNITION",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": get_filling_mode(SYMBOL),
            }

            res = send_guarded_entry_order(req, log)
            if res and res.retcode == mt5.TRADE_RETCODE_DONE:
                log(f"🚀 [EEI ENTRY SUCCESS] {side} {lot}L @ {entry_price:.3f} | SL: {sl:.3f} ({sl_pips:.1f}p) | TP: {tp:.3f} ({(tp_dist*100.0):.1f}p) | Ticket: #{res.order}")
                self.active_tickets["EEI"] = res.order
                self.eei_detector.mark_swing_signaled(eval_res["swing_origin_time"])
            else:
                rc = res.retcode if res else "None"
                err = res.comment if res else mt5.last_error()
                log(f"⚠️ [EEI ENTRY REJECTED] {side} order failed. Retcode: {rc} ({err})")

    def update_telemetry(self, row: pd.Series, p_m1: float, p_sm1: float, p_sm3: float, state_4way: str):
        try:
            positions = mt5.positions_get(symbol=SYMBOL) or []
            orders = mt5.orders_get(symbol=SYMBOL) or []

            m1m3_pos = [p for p in positions if p.magic == MAGIC_M1M3]
            sm1sm3_pos = [p for p in positions if p.magic == MAGIC_SM1SM3]
            sniper_pos = [p for p in positions if p.magic in [MAGIC_SNIPER_MKT, MAGIC_SNIPER_LMT]]
            pending_limits = [o for o in orders if o.magic == MAGIC_SNIPER_LMT]

            open_positions_list = []
            for p in positions:
                is_b = (p.type == 0)
                gain_p = (p.price_current - p.price_open) * 100.0 if is_b else (p.price_open - p.price_current) * 100.0
                open_positions_list.append({
                    "ticket": p.ticket, "magic": p.magic, "side": "BUY" if is_b else "SELL",
                    "lots": p.volume, "volume": p.volume, "price_open": p.price_open,
                    "price_current": p.price_current, "sl": p.sl, "tp": p.tp,
                    "profit": round(p.profit, 2), "gain_pips": round(gain_p, 1), "pips": round(gain_p, 1)
                })

            now_utc = datetime.now(timezone.utc)
            cfg = self.get_config()
            cd_m1_rem = max(max(0.0, self.cooldowns.get("M1_M3", 0.0) - time.time()), get_remaining_cooldown(SYMBOL, MAGIC_M1M3, 900.0, "M1_M3"))
            cd_m1 = cd_m1_rem > 0
            cd_sn_rem = max(max(0.0, self.cooldowns.get("SNIPER", 0.0) - time.time()), get_remaining_cooldown(SYMBOL, [MAGIC_SNIPER_MKT, MAGIC_SNIPER_LMT], 900.0, "SNIPER"))
            cd_sn = cd_sn_rem > 0
            sm_cd_val = self.cooldowns.get("SM1", self.cooldowns.get("SM1_SM3", 0.0))
            cd_sm_rem = max(max(0.0, sm_cd_val - time.time()), get_remaining_cooldown(SYMBOL, MAGIC_SM1SM3, 900.0, "SM1_SM3"))
            cd_sm = cd_sm_rem > 0

            pos_m1_dict = [{"ticket": p.ticket, "side": "BUY" if p.type == 0 else "SELL", "lots": p.volume, "profit": p.profit, "pips": (p.price_current - p.price_open)*100.0 if p.type == 0 else (p.price_open - p.price_current)*100.0} for p in m1m3_pos]
            pos_sn_dict = [{"ticket": p.ticket, "side": "BUY" if p.type == 0 else "SELL", "lots": p.volume, "profit": p.profit, "pips": (p.price_current - p.price_open)*100.0 if p.type == 0 else (p.price_open - p.price_current)*100.0} for p in sniper_pos]
            pos_sm_dict = [{"ticket": p.ticket, "side": "BUY" if p.type == 0 else "SELL", "lots": p.volume, "profit": p.profit, "pips": (p.price_current - p.price_open)*100.0 if p.type == 0 else (p.price_open - p.price_current)*100.0} for p in sm1sm3_pos]

            orders_sn_dict = [{"ticket": o.ticket, "side": "BUY LIMIT" if o.type == 2 else "SELL LIMIT", "price_open": o.price_open} for o in pending_limits]

            diag_m1 = evaluate_m1_m3_diagnostics(
                SYMBOL, cfg.get("M1_M3", {}), now_utc, p_m1, p_sm3,
                cooldown_active=cd_m1, cooldown_rem_sec=cd_m1_rem, open_pos=pos_m1_dict
            )
            diag_sniper = evaluate_sniper_diagnostics(
                SYMBOL, cfg.get("M15_SNIPER", {}), now_utc, state_4way,
                cooldown_active=cd_sn, cooldown_rem_sec=cd_sn_rem, open_pos=pos_sn_dict,
                pending_orders=orders_sn_dict
            )
            diag_sm1 = evaluate_sm1_diagnostics(
                SYMBOL, cfg.get("SM1_SM3", {}), now_utc, p_sm1_l=p_sm1, p_sm1_s=1.0-p_sm1, p_sm3=p_sm3,
                is_l_sweep=False, is_s_sweep=False, cooldown_active=cd_sm, cooldown_rem_sec=cd_sm_rem,
                open_pos=pos_sm_dict, strategy_suffix=" (SM1+SM3)"
            )

            tick = mt5.symbol_info_tick(SYMBOL)
            spot = tick.bid if tick else float(row.get("close", 0.0))
            atr_pips = float(row.get("m15_atr", 0.15)) * 100.0

            eei_pos = [p for p in positions if p.magic == MAGIC_EEI]
            cd_eei_rem = max(0.0, self.cooldowns.get("EEI", 0.0) - time.time())
            diag_eei = {
                "name": "USDJPY EEI Early Expansion",
                "status": "IN_POSITION" if eei_pos else ("COOLDOWN" if cd_eei_rem > 0 else "SCANNING"),
                "primary_blocker": f"Cooldown ({int(cd_eei_rem)}s)" if cd_eei_rem > 0 else ("Scanning M15 Closes" if not eei_pos else f"In Position #{eei_pos[0].ticket}")
            }

            data = {
                "timestamp": now_utc.isoformat(),
                "symbol": SYMBOL,
                "spot": round(spot, 3),
                "atr_pips": round(atr_pips, 1),
                "mtf_state": state_4way,
                "engines": {
                    "M1_M3": diag_m1,
                    "M15_SNIPER": diag_sniper,
                    "SM1_SM3": diag_sm1,
                    "EEI": diag_eei
                },
                "open_positions": open_positions_list,
                "breakeven_protection": "PERMANENTLY_DISABLED_BY_DESIGN"
            }
            write_telemetry_file(SYMBOL, data)
        except Exception as e:
            import traceback
            traceback.print_exc()

    def run(self):
        log("=================================================================")
        log("🚀 USD/JPY QUAD-ENGINE PORTFOLIO IS LIVE & OPERATIONAL")
        log("   1. M1 + M3 Momentum Engine (Magic: 777101 | 1.0% Risk)")
        log("   2. SM1 + SM3 Swing Alpha Engine (Magic: 777102 | 1.0% Risk)")
        log("   3. M15 Sniper Pullback Engine (Magic: 777150/777151 | 2.0% Risk)")
        log("   4. EEI Option 2 Engine (Magic: 777185 | H4 Shield | 1.0% Risk)")
        log("   Breakeven Protection: PERMANENTLY DISABLED BY DESIGN")
        log("=================================================================")

        is_first_run = True
        while True:
            try:
                quick_bars = fetch_candles(SYMBOL, timeframe=mt5.TIMEFRAME_M15, count=2)
                if quick_bars is None or len(quick_bars) < 2:
                    time.sleep(10)
                    continue

                latest_bar_time = quick_bars.iloc[-1]["time"]
                is_new_bar = (self.last_evaluated_bar_time != latest_bar_time) or is_first_run

                if is_new_bar:
                    is_first_run = False
                    self.last_evaluated_bar_time = latest_bar_time

                    feat_df = self.compute_latest_features()
                    if feat_df is None or len(feat_df) < 5:
                        time.sleep(10)
                        continue
                    self._latest_feat_df = feat_df

                    latest_row = feat_df.iloc[-1]
                    p0 = float(latest_row["close"])
                    atr = float(latest_row.get("atr_ratio", 1.0)) * 0.15  # baseline approx ATR
                    now_utc = datetime.now(timezone.utc)

                    acc = mt5.account_info()
                    equity = float(acc.equity) if acc else 10000.0

                    # Compute core probabilities
                    p_m1 = float(self.m1_dict["model"].predict_proba(latest_row[self.m1_dict["feature_cols"]].values.reshape(1, -1))[0, 1])
                    p_sm1 = float(self.sm1_long.predict_proba(latest_row[self.sm1_features].values.reshape(1, -1))[0, 1])
                    p_sm3 = float(self.sm3_model.predict_proba(latest_row[self.sm3_features].values.reshape(1, -1))[0, 1])

                    # 5-Tier MTF Features & Inference
                    mtf_df = self.compute_mtf_live_slice()
                    self.latest_mtf_row = mtf_df.iloc[-1]
                    b = self.mtf_bundle
                    p_d1 = float(b["clf_d1"].predict_proba(self.latest_mtf_row[b["d1_features"]].values.reshape(1, -1))[0, 1])
                    p_h4 = float(b["clf_h4"].predict_proba(self.latest_mtf_row[b["h4_features"]].values.reshape(1, -1))[0, 1])
                    p_h1 = float(b["clf_h1"].predict_proba(self.latest_mtf_row[b["h1_features"]].values.reshape(1, -1))[0, 1])
                    p_m15 = float(b["clf_m15"].predict_proba(self.latest_mtf_row[b["m15_features"]].values.reshape(1, -1))[0, 1])
                    self.latest_state_4way = f"{'BULL' if p_d1>=0.5 else 'BEAR'}_{'BULL' if p_h4>=0.5 else 'BEAR'}_{'BULL' if p_h1>=0.5 else 'BEAR'}_{'BULL' if p_m15>=0.5 else 'BEAR'}"

                    log(f"Bar {str(latest_bar_time)[:19]} Closed @ {p0:.3f} | M1: {p_m1:.3f} | SM1: {p_sm1:.3f} | SM3: {p_sm3:.3f} | MTF: {self.latest_state_4way}")

                    # 1. Evaluate Engine 1: M1 + M3
                    self.evaluate_m1_m3(latest_row, p0, atr, now_utc, equity)

                    # 2. Evaluate Engine 2: SM1 + SM3
                    self.evaluate_sm1_sm3(latest_row, p0, atr, now_utc, equity)

                    # 3. Evaluate Engine 3: M15 Sniper Pullback
                    self.evaluate_sniper(self.latest_mtf_row, p0, now_utc, equity, p_m1)

                    # 4. Evaluate Engine 4: Early Expansion Ignition (Option 2 + H4 Shield)
                    bars_m15 = fetch_candles(SYMBOL, timeframe=mt5.TIMEFRAME_M15, count=350)
                    if bars_m15 is not None and len(bars_m15) > 50:
                        self.evaluate_eei(bars_m15, now_utc, equity)

                    self._cached_telemetry = (latest_row, p_m1, p_sm1, p_sm3, self.latest_state_4way)
                else:
                    # Intrabar fast position management
                    if hasattr(self, "_cached_telemetry") and any(self.active_tickets.values()):
                        latest_row = self._cached_telemetry[0]
                        p0 = float(latest_row["close"])
                        atr = float(latest_row.get("atr_ratio", 1.0)) * 0.15
                        now_utc = datetime.now(timezone.utc)
                        acc = mt5.account_info()
                        equity = float(acc.equity) if acc else 10000.0
                        self.evaluate_m1_m3(latest_row, p0, atr, now_utc, equity)
                        self.evaluate_sm1_sm3(latest_row, p0, atr, now_utc, equity)

                # 5. Telemetry Stream
                if hasattr(self, "_cached_telemetry"):
                    self.update_telemetry(*self._cached_telemetry)

                time.sleep(10)

            except Exception as e:
                import traceback
                log(f"Exception in loop: {e}")
                traceback.print_exc()
                time.sleep(10)

USDJPYTripleEngine = USDJPYQuadEngine

def main():
    if not initialize_mt5():
        print("[CRITICAL] Failed to connect to MetaTrader 5.")
        return
    engine = USDJPYQuadEngine()
    try:
        engine.run()
    finally:
        shutdown_mt5()

if __name__ == "__main__":
    main()
