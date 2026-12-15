"""
EUR/JPY Autonomous Production Trading Engine (Triple-Engine Portfolio)
======================================================================
Sub-Engines Configured:
  1. M1 + M3 Momentum Core Engine (Magic: 777701 | 24/7 Directional Core)
     - Long: M1 >= 0.60 + M3 Bull >= 0.50
     - Short: M1 <= 0.40 + M3 Bear >= 0.50
     - Dynamic ATR Geometry: SL 1.8x ATR, TP 2.5x ATR, Max Hold 16 bars (4h)
     - 4-Year Verified: 69.0% WR | PF 2.91 | +18,353.6 pips (+1,017.8 R) | Max DD: 217.3 pips

  2. M15 Sniper Overlay Portfolio Engine (Magic: 777750 | Multi-Setup MTF Core)
     - Dynamic ATR Geometry: SL 2.0x ATR, TP 2.8x ATR, Max Hold 16 bars (4h)
     - Top 5 Validated Configurations Deployed:
         * C8 Dual Momentum (T0 Immediate): H4-Bu H1-Bu + M1 55/45 + M3 >= 0.50 (PF 3.81, +4,324.4p)
         * C5 Counter-Daily Expansion (T0 Immediate): Br-Bu-Bu + M1 55/45 + M3 >= 0.50 (PF 4.27, +1,859.3p, MaxDD 47.8p)
         * C5 Counter-Daily Expansion (T+1 Delay): Br-Bu-Bu + M1 62/38 (PF 4.59, OOS PF 2.41, +1,315.0p)
         * C4 Pullback Wave Resumption (T+2 Delay): Bu-Br-Bu + M1 58/42 + M3 >= 0.50 (OOS WR 77.3%, OOS PF 2.54)
         * C3 Triple Trend Momentum (T0 Immediate): Bu-Bu-Bu + M1 56/44 + M3 >= 0.52 (PF 4.33, +2,280.6p)

  3. SM1 Swing Alpha Portfolio Engine (Magic: 777702 | Zero-Leakage Triple-Swing)
     - Session: Tokyo Direct Core Window (00:00, 02:00-03:00 UTC)
     - Verified 4-Year Stats: 417 trades | 71.2% WR | PF 3.59 | OOS PF 3.08 | +5,210.4 pips | MaxDD: 105.9p
     - 3 Complementary Swing Horizons:
         * C4 Pullback Swing (8h Hold / 32 bars): SL 2.0x ATR, TP 3.5x ATR (OOS PF 3.79, Full PF 3.48)
         * C5 Expansion Swing (6h Hold / 24 bars): SL 2.2x ATR, TP 3.2x ATR (OOS PF 3.00, Full PF 3.80)
         * P3 Core Swing (4h Hold / 16 bars): SL 1.8x ATR, TP 2.8x ATR (OOS PF 2.88, Full PF 3.54)

Rules & Safeguards:
  - Breakeven Protection: PERMANENTLY DISABLED BY DESIGN (Rule GEMINI.md)
  - 1-Bar Post-Exit Cooldown strictly enforced (15 minutes)
  - Next-bar open execution logic
  - Telemetry broadcast to trading/telemetry_EURJPY.json
======================================================================
"""

import os
import sys
import time
import json
import pickle
import joblib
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
    evaluate_sniper_diagnostics, format_gate
)
from research.eurjpy_pipeline import extract_eurjpy_features
from trading.eurjpy_early_expansion_detector import EURJPYEarlyExpansionDetector

SYMBOL = "EURJPY"
PIP_MULT = 100.0   # 1 pip = 0.01 for EUR/JPY

MAGIC_M1M3 = 777701
MAGIC_SNIPER_MKT = 777750
MAGIC_SNIPER_LMT = 777751
MAGIC_SNIPER = 777750
MAGIC_SM = 777702
MAGIC_EEI = 777785
ALL_MAGICS = [MAGIC_M1M3, MAGIC_SNIPER_MKT, MAGIC_SNIPER_LMT, MAGIC_SM, MAGIC_EEI]

CONFIG_PATH = PROJECT_ROOT / "trading" / "dual_config.json"
TELEMETRY_PATH = PROJECT_ROOT / "trading" / "telemetry_EURJPY.json"
LOG_PATH = PROJECT_ROOT / "logs" / "eurjpy_bot.log"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

def log(msg: str):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] [EURJPY] {msg}"
    print(line, flush=True)
    try:
        with open(LOG_PATH, "a", encoding="utf-8", errors="replace") as f:
            f.write(line + "\n")
    except Exception:
        pass

class EURJPYQuadEngine:
    def __init__(self):
        log("Initializing EUR/JPY Autonomous Quad-Engine Portfolio (including EEI)...")
        self.load_models()
        self.last_evaluated_bar_time = None
        self.pending_delayed_setups = []  # Stores setups awaiting T+1 or T+2 execution
        self.prev_sniper_state = None
        self.active_sniper_setup = None

        # Persistent Cooldown Restoration across Restarts & Reboots
        now_ts = time.time()
        self.cooldowns = {
            "M1_M3": get_cooldown_expiry_timestamp(SYMBOL, MAGIC_M1M3, 900.0, "M1_M3"),
            "SNIPER": get_cooldown_expiry_timestamp(SYMBOL, MAGIC_SNIPER, 900.0, "SNIPER"),
            "SM1": get_cooldown_expiry_timestamp(SYMBOL, MAGIC_SM, 900.0, "SM1"),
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
        log("Loading EUR/JPY Production Models & Feature Matrices...")
        models_dir = PROJECT_ROOT / "models" / "live"
        data_dir = PROJECT_ROOT / "data" / "processed"

        self.m1_bundle = joblib.load(models_dir / "EURJPY_M1.joblib")
        self.m3_bundle = joblib.load(models_dir / "EURJPY_M3.joblib")
        self.mtf_bundle = joblib.load(models_dir / "EURJPY_MTF_models.joblib")

        parquet_path = data_dir / "eurjpy_mtf_features.parquet"
        if not parquet_path.exists():
            parquet_path = data_dir / "eurjpy_mtf_features_12y.parquet"
        self.base_df = pd.read_parquet(parquet_path)
        self.base_df["time"] = pd.to_datetime(self.base_df["time"], utc=True)
        self.base_df.sort_values("time", inplace=True)
        self.base_df.reset_index(drop=True, inplace=True)

        # SM Models (Zero Data Leakage Retrained)
        with open(models_dir / "EURJPY_SM1_LONG.pkl", "rb") as f:
            self.sm1_long = pickle.load(f)
        with open(models_dir / "EURJPY_SM1_SHORT.pkl", "rb") as f:
            self.sm1_short = pickle.load(f)
        with open(models_dir / "EURJPY_SM1_config.pkl", "rb") as f:
            self.sm1_config = pickle.load(f)
        self.sm3_bundle = joblib.load(models_dir / "EURJPY_SM3.joblib")
        # 4. Early Expansion Ignition (EEI) Option A Detector
        self.eei_detector = EURJPYEarlyExpansionDetector(threshold=0.25, m1_edge_threshold=60.0)

        log(f"✅ All EUR/JPY Models successfully loaded (including EEI Option A). Base MTF dataset: {len(self.base_df):,} bars.")


    def get_config(self) -> dict:
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                cfg = json.load(f)
                return cfg.get("EURJPY", {})
        except Exception as e:
            log(f"⚠️ Error reading dual_config.json: {e}")
            return {}

    def fetch_live_feature_dataset(self) -> pd.DataFrame:
        """Fetches live MT5 candles, synchronizes intermarket legs, and computes full causal features."""
        bars_ej = fetch_candles(SYMBOL, mt5.TIMEFRAME_M15, count=400)
        bars_eu = fetch_candles("EURUSD", mt5.TIMEFRAME_M15, count=400)
        bars_uj = fetch_candles("USDJPY", mt5.TIMEFRAME_M15, count=400)
        bars_gj = fetch_candles("GBPJPY", mt5.TIMEFRAME_M15, count=400)

        if bars_ej is None or len(bars_ej) < 100:
            return None

        df_ej = bars_ej.copy()
        df_eu = bars_eu[["time", "close"]].rename(columns={"close": "eurusd_close"}) if bars_eu is not None else pd.DataFrame()
        df_uj = bars_uj[["time", "close"]].rename(columns={"close": "usdjpy_close"}) if bars_uj is not None else pd.DataFrame()
        df_gj = bars_gj[["time", "close"]].rename(columns={"close": "gbpjpy_close"}) if bars_gj is not None else pd.DataFrame()

        merged = pd.merge(df_ej, df_eu, on="time", how="left") if not df_eu.empty else df_ej
        merged = pd.merge(merged, df_uj, on="time", how="left") if not df_uj.empty else merged
        merged = pd.merge(merged, df_gj, on="time", how="left") if not df_gj.empty else merged

        merged["time"] = pd.to_datetime(merged["time"], utc=True).astype("datetime64[us, UTC]")
        merged.sort_values("time", inplace=True)
        merged.reset_index(drop=True, inplace=True)

        # Impute missing if market just opened or partial feed
        if "eurusd_close" not in merged.columns or merged["eurusd_close"].isna().all():
            merged["eurusd_close"] = 1.09
        else:
            merged["eurusd_close"] = merged["eurusd_close"].ffill().bfill()

        if "usdjpy_close" not in merged.columns or merged["usdjpy_close"].isna().all():
            merged["usdjpy_close"] = 158.0
        else:
            merged["usdjpy_close"] = merged["usdjpy_close"].ffill().bfill()

        if "gbpjpy_close" not in merged.columns or merged["gbpjpy_close"].isna().all():
            merged["gbpjpy_close"] = 195.0
        else:
            merged["gbpjpy_close"] = merged["gbpjpy_close"].ffill().bfill()

        df, _ = extract_eurjpy_features(merged)

        # Higher Timeframe Resampling with Completed Bar Timestamps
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

        # MTF Probabilities from 5-Tier Hybrid Live Slice
        mtf_slice = self.compute_mtf_live_slice()
        latest_mtf = mtf_slice.iloc[-1]
        mtf = self.mtf_bundle
        p_d1 = float(mtf["clf_d1"].predict_proba(latest_mtf[mtf["d1_features"]].fillna(0.0).values.reshape(1, -1))[0, 1])
        p_h4 = float(mtf["clf_h4"].predict_proba(latest_mtf[mtf["h4_features"]].fillna(0.0).values.reshape(1, -1))[0, 1])
        p_h1 = float(mtf["clf_h1"].predict_proba(latest_mtf[mtf["h1_features"]].fillna(0.0).values.reshape(1, -1))[0, 1])
        p_m15 = float(mtf["clf_m15"].predict_proba(latest_mtf[mtf["m15_features"]].fillna(0.0).values.reshape(1, -1))[0, 1])

        df["p_d1"] = p_d1
        df["p_h4"] = p_h4
        df["p_h1"] = p_h1
        df["p_m15"] = p_m15

        # Model 1 Differentiated Multi-Horizon Directional Probability (75 stationary features)
        from research.causal_diff_feature_engine import (
            enrich_live_df_for_differentiated_m1,
            enrich_live_df_for_orthogonal_m3,
        )
        from analysis.simulation_engine import compute_ml_probabilities, compute_model3_probabilities
        df = enrich_live_df_for_differentiated_m1(df, SYMBOL)
        p_m1 = compute_ml_probabilities(df, SYMBOL, "M15")
        df["p_m1"] = p_m1
        df["conviction_strength"] = abs(p_m1 - 0.50)

        # Option 1 Zero-Overlap Challenger Veto (replaces M3)
        m3 = self.m3_bundle
        m3_cols = m3["feature_cols"]
        df_bull = enrich_live_df_for_orthogonal_m3(df, SYMBOL, p_m1, trade_direction=1.0)
        df["p_m3_bull"] = compute_model3_probabilities(df, SYMBOL, direction=1, timeframe="M15")
        df["p_m3_bear"] = compute_model3_probabilities(df, SYMBOL, direction=-1, timeframe="M15")
        for _c in m3_cols:
            df[_c] = df_bull[_c].values

        # Asian Session & Liquidity Metrics for SM Models
        df["date"] = df["time"].dt.date
        tokyo_bars = df[df["time"].dt.hour < 7]
        tokyo_ranges = tokyo_bars.groupby("date").agg(tokyo_high=("high", "max"), tokyo_low=("low", "min"))
        tokyo_ranges["tokyo_range_pips"] = (tokyo_ranges["tokyo_high"] - tokyo_ranges["tokyo_low"]) * 100.0
        df = df.merge(tokyo_ranges, on="date", how="left")
        df["tokyo_high"] = df["tokyo_high"].ffill().bfill()
        df["tokyo_low"] = df["tokyo_low"].ffill().bfill()
        df["tokyo_range_pips"] = df["tokyo_range_pips"].ffill().bfill()
        df["asian_compressed"] = np.where((df["tokyo_range_pips"] >= 20.0) & (df["tokyo_range_pips"] <= 75.0), 1, 0)

        rolling_high_20 = df["high"].rolling(20).max().shift(1)
        rolling_low_20 = df["low"].rolling(20).min().shift(1)
        df["sweep_high_reject"] = ((df["high"] > rolling_high_20) & (df["close"] < rolling_high_20) & (df["upper_wick_ratio"] >= 0.20)).astype(int)
        df["sweep_low_reject"] = ((df["low"] < rolling_low_20) & (df["close"] > rolling_low_20) & (df["lower_wick_ratio"] >= 0.20)).astype(int)

        # SM1 & SM3 Predictions
        sm_feats = self.sm1_config["sm1_features"]
        df["p_sm1_l"] = self.sm1_long.predict_proba(df[sm_feats].fillna(0.0).values)[:, 1]
        df["p_sm1_s"] = self.sm1_short.predict_proba(df[sm_feats].fillna(0.0).values)[:, 1]
        df["p_sm3"] = self.sm3_bundle["model"].predict_proba(df[sm_feats].fillna(0.0).values)[:, 1]

        return df

    def compute_mtf_live_slice(self) -> pd.DataFrame:
        """Constructs fresh multi-timeframe feature slice merging live MT5 candles with base 12Y parquet."""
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

    def calculate_lot_size(self, sl_dist_pips: float, risk_pct: float = 1.0) -> float:
        """Computes institutional risk lot size ensuring precise risk budgeting."""
        acc = mt5.account_info()
        if not acc:
            return 0.01

        equity = acc.equity
        risk_cash = equity * (risk_pct / 100.0)

        sym_info = mt5.symbol_info(SYMBOL)
        if not sym_info:
            return 0.01

        tick_size = sym_info.trade_tick_size
        tick_value = sym_info.trade_tick_value
        if tick_size <= 0 or tick_value <= 0:
            pip_val_per_lot = 6.50  # Fallback for EURJPY on USD account
        else:
            pip_val_per_lot = (0.01 / tick_size) * tick_value

        sl_dist_pips = max(5.0, sl_dist_pips)
        raw_lot = risk_cash / (sl_dist_pips * pip_val_per_lot)

        vol_min = sym_info.volume_min
        vol_max = sym_info.volume_max
        vol_step = sym_info.volume_step

        clamped = max(vol_min, min(vol_max, raw_lot))
        steps = round((clamped - vol_min) / vol_step)
        final_lot = round(vol_min + steps * vol_step, 2)
        return final_lot

    def send_market_order(self, side: str, magic: int, sl_atr_mult: float, tp_atr_mult: float, cur_atr: float, setup_name: str) -> bool:
        """Executes market order with strict ATR-based SL/TP boundaries and NO breakeven."""
        is_open, mkt_reason, _ = is_market_open(SYMBOL)
        if not is_open:
            log(f"⏸️ [MARKET GUARD] Blocked {side} order execution: {mkt_reason}")
            return False

        tick = mt5.symbol_info_tick(SYMBOL)
        if not tick:
            log(f"❌ Failed to get tick for {SYMBOL}")
            return False

        min_sl_pips = float(self.get_config().get("M1_M3", {}).get("MIN_SL_PIPS", 14.0)) if magic == MAGIC_M1M3 else 12.0
        sl_pips = max(sl_atr_mult * cur_atr * PIP_MULT, min_sl_pips)
        sl_dist = sl_pips / PIP_MULT
        tp_dist = max(tp_atr_mult * cur_atr, sl_dist * (tp_atr_mult / max(sl_atr_mult, 0.1)))

        lot = self.calculate_lot_size(sl_pips, risk_pct=1.0)

        if side == "BUY":
            order_type = mt5.ORDER_TYPE_BUY
            entry_p = tick.ask
            sl_p = entry_p - sl_dist
            tp_p = entry_p + tp_dist
        else:
            order_type = mt5.ORDER_TYPE_SELL
            entry_p = tick.bid
            sl_p = entry_p + sl_dist
            tp_p = entry_p - tp_dist

        sl_p = round(sl_p, 3)
        tp_p = round(tp_p, 3)

        fill_mode = get_filling_mode(SYMBOL)

        req = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": SYMBOL,
            "volume": lot,
            "type": order_type,
            "price": entry_p,
            "sl": sl_p,
            "tp": tp_p,
            "deviation": 20,
            "magic": magic,
            "comment": f"{setup_name[:20]}",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": fill_mode
        }

        res = send_guarded_entry_order(req, log)
        if res and res.retcode == mt5.TRADE_RETCODE_DONE:
            log(f"🚀 EXECUTION SUCCESS [{setup_name}]: {side} {lot} lots @ {entry_p} | SL: {sl_p} (-{sl_dist*PIP_MULT:.1f}p) | TP: {tp_p} (+{tp_dist*PIP_MULT:.1f}p) | Ticket #{res.order}")
            return True
        else:
            err = res.comment if res else "Unknown Error"
            log(f"❌ EXECUTION FAILED [{setup_name}]: RetCode={res.retcode if res else 'None'}, Error={err}")
            return False

    def manage_active_positions(self, df: pd.DataFrame):
        """Monitors open EURJPY positions for expiry, rolling alpha exit, and cooldown."""
        positions = mt5.positions_get(symbol=SYMBOL)
        cur_time = time.time()
        cur_ts = cur_time

        open_magics = set()
        if positions:
            for p in positions:
                open_magics.add(p.magic)
                elapsed_bars = int(get_position_elapsed_seconds(p, cur_time) // 900)

                # 1. M1/M3 Core Expiry (16 bars = 4h)
                if p.magic == MAGIC_M1M3:
                    if elapsed_bars >= 16:
                        log(f"⏰ TIME EXPIRY TRIGGERED: M1/M3 Position #{p.ticket} held {elapsed_bars} bars >= 16. Closing at market.")
                        close_mt5_position(p.ticket, SYMBOL)
                        continue

                    # NEW HARD ALPHA CUT LOSS LOGIC (elapsed >= 1 bar / 15m, Evaluated every 60s)
                    if elapsed_bars >= 1 and p.profit < 0 and (cur_ts - getattr(self, "last_m1_exit_eval_ts", 0) >= 60):
                        self.last_m1_exit_eval_ts = cur_ts
                        try:
                            latest = df.iloc[-1]
                            p_m1 = latest.get("p_m1", 0.50)
                            is_buy = (p.type == mt5.ORDER_TYPE_BUY)
                            if (is_buy and p_m1 < 0.40) or (not is_buy and p_m1 > 0.60):
                                log(f"[M1 ALPHA CUT LOSS] Ticket #{p.ticket} bleeding at 15m mark. M1 conviction collapsed ({p_m1:.3f}). Amputating trade early.")
                                close_mt5_position(p.ticket, SYMBOL)
                                continue
                        except Exception:
                            pass
                    # Rolling Alpha Conviction Exit (elapsed >= 4 bars, Evaluated every 60s)
                    if elapsed_bars >= 4 and (cur_ts - getattr(self, "last_m1_exit_eval_ts", 0) >= 60):
                        self.last_m1_exit_eval_ts = cur_ts
                        latest = df.iloc[-1]
                        p_m1 = latest["p_m1"]
                        is_buy = (p.type == mt5.ORDER_TYPE_BUY)
                        if (is_buy and p_m1 < 0.42) or (not is_buy and p_m1 > 0.58):
                            log(f"⚠️ ROLLING ALPHA HEALTH EXIT: Position #{p.ticket} M1 conviction flipped to {p_m1:.3f} against {('BUY' if is_buy else 'SELL')}. Closing at market.")
                            close_mt5_position(p.ticket, SYMBOL)
                            continue

                # 2. 5-Tier Hybrid Sniper Overlay Expiry (32 bars = 8h)
                elif p.magic in [MAGIC_SNIPER, MAGIC_SNIPER_MKT, MAGIC_SNIPER_LMT]:
                    if elapsed_bars >= 32:
                        log(f"⏰ TIME EXPIRY TRIGGERED: Sniper Position #{p.ticket} held {elapsed_bars} bars >= 32. Closing at market.")
                        close_mt5_position(p.ticket, SYMBOL)
                        continue
                    # Rolling Alpha Conviction Exit (elapsed >= 4 bars / 1 hour, Evaluated every 60s)
                    if elapsed_bars >= 4 and (cur_ts - getattr(self, "last_sniper_exit_eval_ts", 0) >= 60):
                        self.last_sniper_exit_eval_ts = cur_ts
                        latest = df.iloc[-1]
                        p_m1 = latest.get("p_m1", 0.50)
                        is_buy = (p.type == mt5.ORDER_TYPE_BUY)
                        if (is_buy and p_m1 < 0.40) or (not is_buy and p_m1 > 0.60):
                            log(f"⚠️ ROLLING ALPHA HEALTH EXIT: Sniper Position #{p.ticket} M1 conviction flipped to {p_m1:.3f} against {('BUY' if is_buy else 'SELL')}. Closing at market.")
                            close_mt5_position(p.ticket, SYMBOL)
                            continue

                # 3. SM1 Swing Portfolio Expiry (16, 24, or 32 bars depending on comment)
                elif p.magic == MAGIC_SM:
                    comment = getattr(p, "comment", "")
                    if "C4" in comment:
                        max_h = 32 # 8 hours
                    elif "C5" in comment:
                        max_h = 24 # 6 hours
                    else:
                        max_h = 16 # 4 hours (P3 Core)

                    if elapsed_bars >= max_h:
                        log(f"⏰ TIME EXPIRY TRIGGERED: SM1 Position #{p.ticket} ({comment}) held {elapsed_bars} bars >= {max_h}. Closing at market.")
                        close_mt5_position(p.ticket, SYMBOL)
                        continue

                # 4. EEI Early Expansion Ignition Expiry (24 bars = 6 hours)
                elif p.magic == MAGIC_EEI:
                    if elapsed_bars >= 24:
                        log(f"⏰ TIME EXPIRY TRIGGERED: EEI Position #{p.ticket} held {elapsed_bars} bars >= 24. Closing at market.")
                        close_mt5_position(p.ticket, SYMBOL)
                        continue

        # Cancel stale pending limit orders past 16 bars
        pending_limits = [o for o in (mt5.orders_get(symbol=SYMBOL) or []) if o.magic == MAGIC_SNIPER_LMT]
        if self.active_sniper_setup and pending_limits:
            elapsed_sec = cur_time - self.active_sniper_setup["start_time"]
            bars_waited = elapsed_sec // 900
            if bars_waited >= 16:
                log(f"[SNIPER LIMIT EXPIRED] Pending limit #{pending_limits[0].ticket} waited {bars_waited} bars >= 16. Cancelling.")
                mt5.order_send({"action": mt5.TRADE_ACTION_REMOVE, "order": pending_limits[0].ticket})
                self.active_sniper_setup = None

        # Manage cooldowns when positions close
        has_sniper_active = (MAGIC_SNIPER in open_magics or MAGIC_SNIPER_MKT in open_magics or MAGIC_SNIPER_LMT in open_magics or len(pending_limits) > 0)
        for eng, is_active in [
            ("M1_M3", MAGIC_M1M3 in open_magics),
            ("SNIPER", has_sniper_active),
            ("SM1", MAGIC_SM in open_magics),
            ("EEI", MAGIC_EEI in open_magics)
        ]:
            if is_active:
                self.active_tickets[eng] = True
            else:
                if self.active_tickets[eng]:
                    log(f"🔒 Cooldown activated for {eng} (1-bar / 15-minute protection).")
                    self.cooldowns[eng] = activate_cooldown(SYMBOL, eng, 900.0)
                    self.active_tickets[eng] = None

    def evaluate_signals_and_execute(self, df: pd.DataFrame):
        """Evaluates Engine 1 (M1/M3 Core), Engine 2 (M15 Sniper), and Engine 3 (SM1 Swing Alpha)."""
        cfg = self.get_config()
        if not cfg:
            return

        is_open, mkt_reason, _ = is_market_open(SYMBOL)
        if not is_open:
            return

        cur_time = time.time()
        now_utc = datetime.now(timezone.utc)
        is_tokyo_post = (now_utc.hour == 1 or (now_utc.hour == 2 and now_utc.minute <= 30))

        latest = df.iloc[-1]
        prior = df.iloc[-2]
        cur_atr = latest["atr_15"]

        positions = mt5.positions_get(symbol=SYMBOL) or []
        active_magics = {p.magic for p in positions}

        d1_ml = latest["p_d1"] >= 0.50
        h4_ml = latest["p_h4"] >= 0.50
        h1_ml = latest["p_h1"] >= 0.50

        m15_turn_long = (prior["p_m15"] < 0.50) and (latest["p_m15"] >= 0.50)
        m15_turn_short = (prior["p_m15"] >= 0.50) and (latest["p_m15"] < 0.50)

        p_m1 = latest["p_m1"]
        p_m3_bull = latest["p_m3_bull"]
        p_m3_bear = latest["p_m3_bear"]

        # ---------------------------------------------------------------------
        # 1. EVALUATE ENGINE 1: M1/M3 CORE MOMENTUM (Magic: 777701)
        # ---------------------------------------------------------------------
        m1_cfg = cfg.get("M1_M3", {})
        if m1_cfg.get("ENABLED", True) and MAGIC_M1M3 not in active_magics:
            in_cd_m1, rem_cd_m1 = is_in_cooldown(SYMBOL, MAGIC_M1M3, 900.0, "M1_M3")
            if in_cd_m1 or cur_time < self.cooldowns["M1_M3"]:
                rem = max(rem_cd_m1, self.cooldowns["M1_M3"] - cur_time)
                self.cooldowns["M1_M3"] = cur_time + rem
            else:
                p_h1_val = float(latest.get("p_h1", 0.50))
                p_h4_val = float(latest.get("p_h4", 0.50))
                p_m15_val = float(latest.get("p_m15", 0.50))

                enable_h1_filter = m1_cfg.get("ENABLE_H1_FILTER", True)
                h1_bull_ok = (not enable_h1_filter) or (p_h1_val >= float(m1_cfg.get("H1_BULL_THRESH", 0.50)))
                h1_bear_ok = (not enable_h1_filter) or (p_h1_val <= float(m1_cfg.get("H1_BEAR_THRESH", 0.50)))

                # -------------------------------------------------------------
                # Auction Microstructure: Daily Anchored VWAP & Delta (CVD)
                # -------------------------------------------------------------
                enable_auction = m1_cfg.get("ENABLE_AUCTION_FILTER", True)
                vwap_bull_ok = True
                vwap_bear_ok = True
                delta_bull_ok = True
                delta_bear_ok = True
                norm_delta = 0.0

                if enable_auction and len(df) >= 20:
                    times = pd.to_datetime(df["time"], utc=True)
                    today_mask = (times.dt.date == now_utc.date())
                    vol_col = "tick_volume" if "tick_volume" in df.columns else ("volume" if "volume" in df.columns else None)
                    
                    if today_mask.sum() >= 1 and vol_col:
                        tp_series = (df["high"] + df["low"] + df["close"]) / 3.0
                        vol_series = df[vol_col].replace(0, 1.0)
                        cum_pv = (tp_series[today_mask] * vol_series[today_mask]).sum()
                        cum_vol = vol_series[today_mask].sum()
                        daily_vwap = (cum_pv / cum_vol) if cum_vol > 0 else float(latest["close"])
                        vwap_bull_ok = (float(latest["close"]) >= daily_vwap)
                        vwap_bear_ok = (float(latest["close"]) <= daily_vwap)
                        
                    if vol_col:
                        tail_df = df.tail(16)
                        rng = np.maximum(tail_df["high"] - tail_df["low"], 0.001)
                        clv = ((tail_df["close"] - tail_df["low"]) - (tail_df["high"] - tail_df["close"])) / rng
                        v_tail = tail_df[vol_col].replace(0, 1.0)
                        norm_delta = float((clv * v_tail).sum() / (v_tail.sum() + 1e-6))
                        p_diff_16 = float(tail_df["close"].iloc[-1]) - float(tail_df["close"].iloc[0])
                        b_abs = (p_diff_16 < 0) and (norm_delta > 0.10)
                        s_abs = (p_diff_16 > 0) and (norm_delta < -0.10)
                        delta_bull_ok = (norm_delta >= -0.05) or b_abs
                        delta_bear_ok = (norm_delta <= 0.05) or s_abs

                    # TPO Market Profile (Prior Day POC, VAH, VAL)
                    tpo_buy_ok = True
                    tpo_sell_ok = True
                    tpo_val = 0.0
                    tpo_vah = 0.0
                    try:
                        rates_d1 = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_D1, 0, 3)
                        if rates_d1 is not None and len(rates_d1) >= 2:
                            y = rates_d1[-2]
                            y_high, y_low, y_close = float(y["high"]), float(y["low"]), float(y["close"])
                            poc = (y_high + y_low + y_close) / 3.0
                            tpo_vah = poc + 0.70 * (y_high - poc)
                            tpo_val = poc - 0.70 * (poc - y_low)
                            cur_c = float(latest["close"])
                            val_dist = (cur_c - tpo_val) / (cur_atr + 1e-6)
                            vah_dist = (cur_c - tpo_vah) / (cur_atr + 1e-6)
                            
                            # Veto Longs deep below VAL unless reclaiming
                            if val_dist < -0.8 and cur_c < tpo_val:
                                tpo_buy_ok = False
                            # Veto Shorts deep above VAH unless rejecting
                            if vah_dist > 0.8 and cur_c > tpo_vah:
                                tpo_sell_ok = False
                    except Exception:
                        pass

                long_edge = (p_m1 >= m1_cfg.get("LONG_THRESH", 0.55)) and (p_m3_bull >= m1_cfg.get("M3_GATE_THRESH", 0.42)) and h1_bull_ok
                short_edge = (p_m1 <= m1_cfg.get("SHORT_THRESH", 0.46)) and (p_m3_bear >= m1_cfg.get("M3_GATE_THRESH", 0.42)) and h1_bear_ok

                # Filter with Auction Checks (VWAP + Delta + TPO)
                auction_veto_buy = (long_edge and enable_auction and not (vwap_bull_ok and delta_bull_ok and tpo_buy_ok))
                auction_veto_sell = (short_edge and enable_auction and not (vwap_bear_ok and delta_bear_ok and tpo_sell_ok))
                if auction_veto_buy:
                    long_edge = False
                if auction_veto_sell:
                    short_edge = False

                deadzone_hours = set(m1_cfg.get("ROLLOVER_DEADZONE_HOURS_UTC", [21, 22, 23]))
                is_rollover_deadzone = (now_utc.hour in deadzone_hours)

                h4_bull_breakout = (p_h4_val >= float(m1_cfg.get("H4_ANTI_SHORT_THRESH", 0.55))) and (p_m15_val >= 0.50)
                h4_bear_breakout = (p_h4_val <= float(m1_cfg.get("H4_ANTI_LONG_THRESH", 0.45))) and (p_m15_val < 0.50)
                h1_bear_breakout = (p_h1_val <= 0.45) and (p_m15_val < 0.50)
                h1_bull_breakout = (p_h1_val >= 0.55) and (p_m15_val >= 0.50)

                if (long_edge or short_edge) and is_rollover_deadzone:
                    side_str = "BUY" if long_edge else "SELL"
                    log(f"🛡️ [M1+M3 VETO] Blocked EUR/JPY {side_str} during Rollover Deadzone ({now_utc.hour:02d}:{now_utc.minute:02d} UTC)")
                elif auction_veto_buy:
                    log(f"🛡️ [AUCTION VETO] Blocked EUR/JPY BUY: VWAP_OK={vwap_bull_ok}, DELTA_OK={delta_bull_ok}, TPO_OK={tpo_buy_ok} (VAL={tpo_val:.3f}, CVD={norm_delta:.2f})")
                elif auction_veto_sell:
                    log(f"🛡️ [AUCTION VETO] Blocked EUR/JPY SELL: VWAP_OK={vwap_bear_ok}, DELTA_OK={delta_bear_ok}, TPO_OK={tpo_sell_ok} (VAH={tpo_vah:.3f}, CVD={norm_delta:.2f})")
                elif long_edge and is_tokyo_post and m1_cfg.get("RULE_2_TOKYO_POSTFIX", True):
                    log(f"🛡️ [M1+M3 VETO] Blocked EUR/JPY BUY by Tokyo Post-Fix Long Shield (01:00-02:30 UTC)")
                elif long_edge and (h4_bear_breakout or h1_bear_breakout):
                    log(f"🛡️ [M1+M3 VETO] Blocked EUR/JPY BUY against Bearish Breakout (H4={p_h4_val:.2f}, H1={p_h1_val:.2f}, M15={p_m15_val:.2f})")
                elif short_edge and (h4_bull_breakout or h1_bull_breakout):
                    log(f"🛡️ [M1+M3 VETO] Blocked EUR/JPY SELL against Bullish Breakout (H4={p_h4_val:.2f}, H1={p_h1_val:.2f}, M15={p_m15_val:.2f})")
                elif long_edge:
                    self.send_market_order("BUY", MAGIC_M1M3, m1_cfg.get("SL_ATR_MULT", 1.2), m1_cfg.get("TP_ATR_MULT", 1.5), cur_atr, "EURJPY_M1M3_CORE")
                elif short_edge:
                    self.send_market_order("SELL", MAGIC_M1M3, m1_cfg.get("SL_ATR_MULT", 1.2), m1_cfg.get("TP_ATR_MULT", 1.5), cur_atr, "EURJPY_M1M3_CORE")

        # ---------------------------------------------------------------------
        # ---------------------------------------------------------------------
        # 2. EVALUATE ENGINE 2: 5-TIER HYBRID CALIBRATED ELITE 4 (Magic: 777750 / 777751)
        # ---------------------------------------------------------------------
        sniper_cfg = cfg.get("M15_SNIPER", {})
        has_sniper_pos = len([p for p in positions if p.magic in [MAGIC_SNIPER_MKT, MAGIC_SNIPER_LMT]]) > 0
        has_sniper_order = len([o for o in (mt5.orders_get(symbol=SYMBOL) or []) if o.magic == MAGIC_SNIPER_LMT]) > 0

        if sniper_cfg.get("ENABLED", True) and not (has_sniper_pos or has_sniper_order):
            in_cd_sn, rem_cd_sn = is_in_cooldown(SYMBOL, MAGIC_SNIPER, 900.0, "SNIPER")
            if in_cd_sn or cur_time < self.cooldowns["SNIPER"]:
                rem = max(rem_cd_sn, self.cooldowns["SNIPER"] - cur_time)
                self.cooldowns["SNIPER"] = cur_time + rem
            else:
                self.evaluate_sniper(df, sniper_cfg, cur_atr, p_m1, now_utc)

        # ---------------------------------------------------------------------
        # 3. EVALUATE ENGINE 3: SM1 SWING ALPHA PORTFOLIO (Magic: 777702)
        # ---------------------------------------------------------------------
        sm_cfg = cfg.get("SM1", {})
        if sm_cfg.get("ENABLED", True) and MAGIC_SM not in active_magics:
            in_cd_sm, rem_cd_sm = is_in_cooldown(SYMBOL, MAGIC_SM, 900.0, "SM1")
            if in_cd_sm or cur_time < self.cooldowns["SM1"]:
                rem = max(rem_cd_sm, self.cooldowns["SM1"] - cur_time)
                self.cooldowns["SM1"] = cur_time + rem
            else:
                allowed_hours = sm_cfg.get("ALLOWED_HOURS_UTC", [0, 2, 3])
                cur_hour = latest["time"].hour

                if cur_hour in allowed_hours:
                    p_sm1_l = latest["p_sm1_l"]
                    p_sm1_s = latest["p_sm1_s"]
                    p_sm3 = latest["p_sm3"]

                    # SETUP 1: C4 Pullback Swing (8h Hold / 32 bars) | Bu-Br-Bu / Br-Bu-Br | SM1 >= 0.45, SM3 >= 0.50
                    if (d1_ml and not h4_ml and h1_ml and m15_turn_long and p_sm1_l >= 0.45 and p_sm3 >= 0.50):
                        if is_tokyo_post and sm_cfg.get("RULE_2_TOKYO_POSTFIX", True):
                            log(f"🛡️ [SM1 VETO] Blocked EUR/JPY BUY by Tokyo Post-Fix Long Shield (01:00-02:30 UTC)")
                        else:
                            self.send_market_order("BUY", MAGIC_SM, 2.0, 3.5, cur_atr, "SM1_C4_PULLBACK_8H")
                    elif (not d1_ml and h4_ml and not h1_ml and m15_turn_short and p_sm1_s >= 0.45 and p_sm3 >= 0.50):
                        self.send_market_order("SELL", MAGIC_SM, 2.0, 3.5, cur_atr, "SM1_C4_PULLBACK_8H")

                    # SETUP 2: C5 Expansion Swing (6h Hold / 24 bars) | Br-Bu-Bu / Bu-Br-Br | SM1 >= 0.52, SM3 >= 0.45
                    elif (not d1_ml and h4_ml and h1_ml and m15_turn_long and p_sm1_l >= 0.52 and p_sm3 >= 0.45):
                        if is_tokyo_post and sm_cfg.get("RULE_2_TOKYO_POSTFIX", True):
                            log(f"🛡️ [SM1 VETO] Blocked EUR/JPY BUY by Tokyo Post-Fix Long Shield (01:00-02:30 UTC)")
                        else:
                            self.send_market_order("BUY", MAGIC_SM, 2.2, 3.2, cur_atr, "SM1_C5_EXPANSION_6H")
                    elif (d1_ml and not h4_ml and not h1_ml and m15_turn_short and p_sm1_s >= 0.52 and p_sm3 >= 0.45):
                        self.send_market_order("SELL", MAGIC_SM, 2.2, 3.2, cur_atr, "SM1_C5_EXPANSION_6H")

                    # SETUP 3: P3 Dual M1 + SM1 Core Swing (4h Hold / 16 bars) | M1 55/45 + H1 + M15 turn | SM1 >= 0.58, SM3 >= 0.50
                    elif (p_m1 >= 0.55 and h1_ml and m15_turn_long and p_sm1_l >= 0.58 and p_sm3 >= 0.50):
                        if is_tokyo_post and sm_cfg.get("RULE_2_TOKYO_POSTFIX", True):
                            log(f"🛡️ [SM1 VETO] Blocked EUR/JPY BUY by Tokyo Post-Fix Long Shield (01:00-02:30 UTC)")
                        else:
                            self.send_market_order("BUY", MAGIC_SM, 1.8, 2.8, cur_atr, "SM1_P3_CORE_4H")
                    elif (p_m1 <= 0.45 and not h1_ml and m15_turn_short and p_sm1_s >= 0.58 and p_sm3 >= 0.50):
                        self.send_market_order("SELL", MAGIC_SM, 1.8, 2.8, cur_atr, "SM1_P3_CORE_4H")

        # ---------------------------------------------------------------------
        # 4. EVALUATE ENGINE 4: EARLY EXPANSION IGNITION (EEI) (Magic: 777785)
        # ---------------------------------------------------------------------
        eei_cfg = cfg.get("EEI_EARLY_IGNITION", {})
        if eei_cfg.get("ENABLED", True) and MAGIC_EEI not in active_magics:
            in_cd_eei, rem_cd_eei = is_in_cooldown(SYMBOL, MAGIC_EEI, 900.0, "EEI")
            if in_cd_eei or cur_time < self.cooldowns["EEI"]:
                rem = max(rem_cd_eei, self.cooldowns["EEI"] - cur_time)
                self.cooldowns["EEI"] = cur_time + rem
            else:
                self.evaluate_eei(df, eei_cfg, cur_atr, now_utc)

    def evaluate_eei(self, df: pd.DataFrame, cfg: dict, cur_atr: float, now_utc: datetime):
        """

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
Evaluates Option A Early Expansion Ignition (EEI) with Layer 3 H4 High Conviction Overlay."""
        cut = float(cfg.get("MODEL_CUTOFF", 0.25))
        m1_edge_min = float(cfg.get("M1_EDGE_CUTOFF", 60.0))
        h4_filter = cfg.get("ENABLE_H4_CONVICTION_FILTER", True)
        h4_bull = float(cfg.get("H4_BULL_THRESH", 0.53))
        h4_bear = float(cfg.get("H4_BEAR_THRESH", 0.47))

        self.eei_detector.threshold = cut
        self.eei_detector.m1_edge_threshold = m1_edge_min
        self.eei_detector.enable_h4_filter = h4_filter
        self.eei_detector.h4_bull_thresh = h4_bull
        self.eei_detector.h4_bear_thresh = h4_bear
        self.eei_detector.sl_mult = float(cfg.get("SL_ATR_MULT", 1.10))
        self.eei_detector.tp_mult = float(cfg.get("TP_ATR_MULT", 4.00))

        eval_res = self.eei_detector.evaluate_live_candle(df, now_utc, threshold_override=cut)

        sig = eval_res.get("signal")
        if sig in ["BUY", "SELL"]:
            sl_mult = self.eei_detector.sl_mult
            tp_mult = self.eei_detector.tp_mult
            ok = self.send_market_order(sig, MAGIC_EEI, sl_mult, tp_mult, cur_atr, f"EEI_OPT_A_{sig}")
            if ok:
                self.active_tickets["EEI"] = True
                self.eei_detector.mark_swing_signaled(eval_res["swing_origin_time"])

    def evaluate_sniper(self, df: pd.DataFrame, cfg: dict, cur_atr: float, p_m1: float, now_utc: datetime):
        """Evaluates 5-Tier Hybrid Symmetric Elite 4 state transitions with High Conviction M1 filter."""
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
            log(f"🎯 EUR/JPY 5-TIER SNIPER SIGNAL DETECTED: {sig_name}")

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

            # 5. Daily 200 EMA Wall Shield (DISABLED by default on EUR/JPY: Breakout Asset)
            d1_200_dist = float(latest.get("dist_d1_ema200_atr", 0.0))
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
                log(f"[SNIPER VETO] Daily 200 EMA Wall Shield Block: dist={d1_200_dist:.2f} ATR")
            else:
                self.execute_sniper_split_entry(trade_side, sig_name, cfg, cur_atr)

        self.prev_sniper_state = current_state

    def execute_sniper_split_entry(self, side: str, sig_name: str, cfg: dict, cur_atr: float):
        tick = mt5.symbol_info_tick(SYMBOL)
        acc = mt5.account_info()
        if not tick or not acc:
            return

        equity = acc.equity
        p0 = tick.ask if side == "BUY" else tick.bid
        atr_pips = cur_atr * PIP_MULT

        sl_mult = float(cfg.get("SL_ATR_MULT", 1.5))
        tp_mult = float(cfg.get("TP_ATR_MULT", 4.5))
        lmt_mult = float(cfg.get("LIMIT_ATR_MULT", 0.3))

        sl_pips_mkt = max(10.0, round(sl_mult * atr_pips, 1))
        tp_pips_mkt = max(30.0, round(tp_mult * atr_pips, 1))
        sl_pips_lmt = max(8.0, round((sl_mult * 0.85) * atr_pips, 1))
        tp_pips_lmt = max(30.0, round((tp_mult * 1.05) * atr_pips, 1))
        lmt_offset = max(3.0, round(lmt_mult * atr_pips, 1))

        risk_mkt_dollars = equity * (float(cfg.get("TRANCHE_1_RISK_PCT", 1.0)) / 100.0)
        risk_lmt_dollars = equity * (float(cfg.get("TRANCHE_2_RISK_PCT", 1.0)) / 100.0)

        sym_info = mt5.symbol_info(SYMBOL)
        pip_val = (sym_info.trade_tick_value / sym_info.trade_tick_size) * 0.01 if sym_info else 6.50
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

        log(f"⚡ FIRING EUR/JPY 5-TIER SNIPER SPLIT ENTRY: {sig_name}")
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
            "comment": "ANT EJ Sniper Mkt (1%)",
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
            "comment": "ANT EJ Sniper Lmt (1%)",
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

    def update_telemetry(self, df: pd.DataFrame):
        """Writes live institutional telemetry to trading/telemetry_EURJPY.json."""
        latest = df.iloc[-1]
        cur_time = time.time()

        positions = mt5.positions_get(symbol=SYMBOL) or []
        pos_list = []
        for p in positions:
            is_buy = (p.type == mt5.ORDER_TYPE_BUY)
            pip_diff = (p.price_current - p.price_open) * PIP_MULT if is_buy else (p.price_open - p.price_current) * PIP_MULT
            pos_list.append({
                "ticket": p.ticket,
                "magic": p.magic,
                "side": "BUY" if is_buy else "SELL",
                "volume": p.volume,
                "open_price": p.price_open,
                "current_price": p.price_current,
                "sl": p.sl,
                "tp": p.tp,
                "profit": p.profit,
                "gain_pips": round(pip_diff, 1),
                "bars_held": int(get_position_elapsed_seconds(p, cur_time) // 900),
                "comment": getattr(p, "comment", "")
            })

        now_utc = datetime.now(timezone.utc)
        d1_s = "BULL" if float(latest["p_d1"]) >= 0.50 else "BEAR"
        h4_s = "BULL" if float(latest["p_h4"]) >= 0.50 else "BEAR"
        h1_s = "BULL" if float(latest["p_h1"]) >= 0.50 else "BEAR"
        m15_s = "BULL" if float(latest["p_m15"]) >= 0.50 else "BEAR"
        mtf_state = f"{d1_s}_{h4_s}_{h1_s}_{m15_s}"

        cfg = self.get_config()
        cd_m1_rem = max(max(0.0, self.cooldowns["M1_M3"] - cur_time), get_remaining_cooldown(SYMBOL, MAGIC_M1M3, 900.0, "M1_M3"))
        cd_m1 = cd_m1_rem > 0
        cd_sn_rem = max(max(0.0, self.cooldowns["SNIPER"] - cur_time), get_remaining_cooldown(SYMBOL, MAGIC_SNIPER, 900.0, "SNIPER"))
        cd_sn = cd_sn_rem > 0
        cd_sm_rem = max(max(0.0, self.cooldowns["SM1"] - cur_time), get_remaining_cooldown(SYMBOL, MAGIC_SM, 900.0, "SM1"))
        cd_sm = cd_sm_rem > 0
        cd_eei_rem = max(max(0.0, self.cooldowns["EEI"] - cur_time), get_remaining_cooldown(SYMBOL, MAGIC_EEI, 900.0, "EEI"))
        cd_eei = cd_eei_rem > 0

        pos_m1 = [p for p in pos_list if p.get("magic") == MAGIC_M1M3]
        pos_sn = [p for p in pos_list if p.get("magic") == MAGIC_SNIPER]
        pos_sm = [p for p in pos_list if p.get("magic") == MAGIC_SM]
        pos_eei = [p for p in pos_list if p.get("magic") == MAGIC_EEI]

        p_m1 = float(latest["p_m1"])
        p_m3 = float(latest["p_m3_bull"]) if p_m1 >= 0.50 else float(latest["p_m3_bear"])

        diag_m1 = evaluate_m1_m3_diagnostics(
            SYMBOL, cfg.get("M1_M3", {}), now_utc, p_m1, p_m3,
            cooldown_active=cd_m1, cooldown_rem_sec=cd_m1_rem, open_pos=pos_m1
        )
        diag_sniper = evaluate_sniper_diagnostics(
            SYMBOL, cfg.get("M15_SNIPER", {}), now_utc, mtf_state,
            p_h1=float(latest["p_h1"]), p_h4=float(latest["p_h4"]),
            cooldown_active=cd_sn, cooldown_rem_sec=cd_sn_rem, open_pos=pos_sn
        )

        is_open, mkt_reason, _ = is_market_open(SYMBOL, now_utc)
        in_sess = is_open and (now_utc.hour in cfg.get("SM1", {}).get("ALLOWED_HOURS_UTC", [0, 2, 3]))
        sm1_blocker = f"In Position #{pos_sm[0]['ticket']}" if pos_sm else (
            f"Post-exit cooldown active ({cd_sm_rem:.0f}s rem)" if cd_sm else (
                mkt_reason if not is_open else (
                    "Scanning Triple-Swing Setups (C4 Pullback, C5 Expansion, P3 Core)" if in_sess else
                    f"Outside Trading Session ({cfg.get('SM1', {}).get('ALLOWED_HOURS_UTC', [0, 2, 3])} UTC)"
                )
            )
        )
        diag_sm1 = {
            "name": f"{SYMBOL} SM1 Swing Alpha",
            "engine": "SM1_SWING_ALPHA",
            "magic": MAGIC_SM,
            "status": "IN_POSITION" if pos_sm else ("COOLDOWN" if cd_sm else ("ARMED" if in_sess else "SCANNING")),
            "primary_blocker": sm1_blocker,
            "open_positions": len(pos_sm),
            "allowed_hours_utc": cfg.get("SM1", {}).get("ALLOWED_HOURS_UTC", [0, 2, 3]),
            "current_hour_utc": now_utc.hour,
            "in_session": in_sess,
            "market_open": is_open,
            "p_sm1_long": round(float(latest["p_sm1_l"]), 3),
            "p_sm1_short": round(float(latest["p_sm1_s"]), 3),
            "p_sm3_expansion": round(float(latest["p_sm3"]), 3),
            "cooldown_active": cd_sm,
            "cooldown_rem_sec": round(cd_sm_rem, 1)
        }

        # EEI Option A Diagnostics
        eval_eei = self.eei_detector.evaluate_live_candle(df, now_utc)
        diag_eei = {
            "name": f"{SYMBOL} EEI Early Ignition (Option A)",
            "engine": "EEI_EARLY_IGNITION",
            "strategy": "EARLY_EXPANSION_IGNITION_OPTION_A_H4_CONVICTION",
            "enabled": cfg.get("EEI_EARLY_IGNITION", {}).get("ENABLED", True),
            "magic": MAGIC_EEI,
            "status": "IN_POSITION" if pos_eei else ("COOLDOWN" if cd_eei else ("ARMED" if eval_eei.get("in_zone") else "SCANNING")),
            "primary_blocker": f"In Position #{pos_eei[0]['ticket']}" if pos_eei else (f"Post-exit cooldown active ({cd_eei_rem:.0f}s rem)" if cd_eei else eval_eei.get("reason")),
            "prob_4_0atr": round(eval_eei.get("prob", 0.0), 4),
            "model_cutoff": float(cfg.get("EEI_EARLY_IGNITION", {}).get("MODEL_CUTOFF", 0.25)),
            "m1_edge": round(eval_eei.get("m1_edge", 0.0), 1),
            "m1_edge_min": float(cfg.get("EEI_EARLY_IGNITION", {}).get("M1_EDGE_CUTOFF", 60.0)),
            "p_h4": eval_eei.get("p_h4"),
            "in_detection_zone": eval_eei.get("in_zone", False),
            "dist_from_origin_atr": round(eval_eei.get("dist_atr", 0.0), 2),
            "bars_from_origin": eval_eei.get("bars_from_origin", 0),
            "swing_direction": eval_eei.get("direction", "NONE"),
            "signal": eval_eei.get("signal"),
            "reason": eval_eei.get("reason"),
            "sl_atr_mult": float(cfg.get("EEI_EARLY_IGNITION", {}).get("SL_ATR_MULT", 1.10)),
            "tp_atr_mult": float(cfg.get("EEI_EARLY_IGNITION", {}).get("TP_ATR_MULT", 4.00)),
            "cooldown_active": cd_eei,
            "cooldown_rem_sec": round(cd_eei_rem, 1),
            "open_position": pos_eei[0] if pos_eei else None
        }

        telemetry_data = {
            "symbol": SYMBOL,
            "timestamp": now_utc.isoformat(),
            "close": latest["close"],
            "spot": latest["close"],
            "atr_15_pips": round(latest["atr_15"] * PIP_MULT, 1),
            "mtf_state": mtf_state,
            "engines": {
                "M1_M3": diag_m1,
                "M15_SNIPER": diag_sniper,
                "SM1_SWING": diag_sm1,
                "EEI": diag_eei
            },
            "mtf_probabilities": {
                "d1_bull": round(float(latest["p_d1"]), 3),
                "h4_bull": round(float(latest["p_h4"]), 3),
                "h1_bull": round(float(latest["p_h1"]), 3),
                "m15_bull": round(float(latest["p_m15"]), 3)
            },
            "model_1": {
                "p_m1": round(float(latest["p_m1"]), 3),
                "conviction_strength": round(float(latest["conviction_strength"]), 3),
                "directional_bias": "BULLISH" if latest["p_m1"] >= 0.50 else "BEARISH"
            },
            "model_3": {
                "p_m3_bull": round(float(latest["p_m3_bull"]), 3),
                "p_m3_bear": round(float(latest["p_m3_bear"]), 3)
            },
            "swing_models": {
                "p_sm1_long": round(float(latest["p_sm1_l"]), 3),
                "p_sm1_short": round(float(latest["p_sm1_s"]), 3),
                "p_sm3_expansion": round(float(latest["p_sm3"]), 3)
            },
            "cooldowns": {
                "m1_m3_rem_sec": max(0.0, round(self.cooldowns["M1_M3"] - cur_time, 1)),
                "sniper_rem_sec": max(0.0, round(self.cooldowns["SNIPER"] - cur_time, 1)),
                "sm1_rem_sec": max(0.0, round(self.cooldowns["SM1"] - cur_time, 1)),
                "eei_rem_sec": max(0.0, round(self.cooldowns["EEI"] - cur_time, 1))
            },
            "pending_delayed_sniper_setups": self.pending_delayed_setups,
            "open_positions": pos_list,
            "breakeven_protection": "PERMANENTLY_DISABLED_BY_DESIGN"
        }

        write_telemetry_file(SYMBOL, telemetry_data)

    def run_cycle(self):
        """Executes a single processing loop cycle with M15 bar caching."""
        # Lightweight check: fetch 2 M15 bars to check if a new bar has formed
        quick_bars = fetch_candles(SYMBOL, timeframe=mt5.TIMEFRAME_M15, count=2)
        if quick_bars is None or len(quick_bars) < 2:
            return

        latest_bar_time = quick_bars.iloc[-1]["time"]
        is_new_bar = (self.last_evaluated_bar_time != latest_bar_time) or (self.cached_df is None)

        if is_new_bar:
            df = self.fetch_live_feature_dataset()
            if df is None or len(df) < 50:
                log("⚠️ Failed to build live feature dataset. Retrying...")
                return
            self.cached_df = df

            mtf_df = self.compute_mtf_live_slice()
            latest_mtf = mtf_df.iloc[-1]
            b = self.mtf_bundle
            p_d1 = float(b["clf_d1"].predict_proba(latest_mtf[b["d1_features"]].fillna(0.0).values.reshape(1, -1))[0, 1])
            p_h4 = float(b["clf_h4"].predict_proba(latest_mtf[b["h4_features"]].fillna(0.0).values.reshape(1, -1))[0, 1])
            p_h1 = float(b["clf_h1"].predict_proba(latest_mtf[b["h1_features"]].fillna(0.0).values.reshape(1, -1))[0, 1])
            p_m15 = float(b["clf_m15"].predict_proba(latest_mtf[b["m15_features"]].fillna(0.0).values.reshape(1, -1))[0, 1])

            d1_b = "BULL" if p_d1 >= 0.50 else "BEAR"
            h4_b = "BULL" if p_h4 >= 0.50 else "BEAR"
            h1_b = "BULL" if p_h1 >= 0.50 else "BEAR"
            m15_b = "BULL" if p_m15 >= 0.50 else "BEAR"
            mtf_state_str = f"{d1_b}_{h4_b}_{h1_b}_{m15_b}"

            log(f"🔔 NEW M15 CANDLE DETECTED: {latest_bar_time} | Close: {df.iloc[-1]['close']} | ATR: {df.iloc[-1]['atr_15']*PIP_MULT:.1f}p")
            log(f"   MTF: {mtf_state_str} (D1:{p_d1:.2f} H4:{p_h4:.2f} H1:{p_h1:.2f} M15:{p_m15:.2f}) | M1: {df.iloc[-1]['p_m1']:.3f} | M3: Bull={df.iloc[-1]['p_m3_bull']:.3f}, Bear={df.iloc[-1]['p_m3_bear']:.3f}")
            log(f"   SM Alpha: Long={df.iloc[-1]['p_sm1_l']:.3f}, Short={df.iloc[-1]['p_sm1_s']:.3f} | SM3 Exp: {df.iloc[-1]['p_sm3']:.3f}")

            self.manage_active_positions(df)
            self.evaluate_signals_and_execute(df)
            self.last_evaluated_bar_time = latest_bar_time
            self.update_telemetry(df)
        else:
            # Fast intrabar path: reuse cached dataset for position management & telemetry (<1ms, 0% CPU)
            self.manage_active_positions(self.cached_df)
            self.update_telemetry(self.cached_df)

EURJPYTripleEngine = EURJPYQuadEngine  # Backward compatibility alias

def main():
    log("=== STARTING EUR/JPY PRODUCTION TRADING BOT (QUAD-ENGINE) ===")
    if not initialize_mt5():
        log("❌ FATAL: Could not initialize MetaTrader 5.")
        return

    engine = EURJPYQuadEngine()
    log("Running EUR/JPY Real-Time Autonomous Quad-Engine Portfolio (including EEI Option A)...")

    try:
        while True:
            engine.run_cycle()
            time.sleep(10)  # 10-second heartbeat
    except KeyboardInterrupt:
        log("Terminating EUR/JPY engine gracefully...")
    finally:
        shutdown_mt5()

if __name__ == "__main__":
    main()
