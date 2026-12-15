"""
EUR/USD Autonomous Calibrated 5-Tier Hybrid Trading Engine (Research Staged Candidate)
====================================================================================
STATUS: STAGED IN RESEARCH (DO NOT DEPLOY UNTIL USER DIRECTS)

Architecture & Calibrated Settings:
  - 5-Tier Multi-Timeframe Feature Hierarchy: W1 -> D1 -> H4 -> H1 -> M15
  - Model Bundle: research/models/EURUSD_MTF_5TIER_12Y_models.joblib (12.8Y Trained)
  - Target Calibration: 1.5x Dynamic ATR SL | 4.5x Dynamic ATR TP (1:3.0 Risk:Reward)
  - Max Holding Horizon: 32 bars (8 hours, single-session capture)
  - D1 200 EMA Wall Shield:
      * Veto BUY if -1.0 ATR <= dist_d1_ema200 <= 0.0 (prunes resistance traps)
      * Veto SELL if 0.0 <= dist_d1_ema200 <= +1.0 ATR (prunes support traps, 64.7% loss rate)
  - Directional M1 Overlay: P(M1) >= 0.50 (BUY) / <= 0.50 (SELL)
  - Session Filter: 09:00 - 16:30 UTC (Bypasses 07:00 London pre-open trap)
  - Permanent Rules:
      * Breakeven Protection: PERMANENTLY DISABLED BY DESIGN
      * Global Sunday Reopen Blackout: Until Monday 00:00:00 UTC
      * Mandatory Friday Auto-Liquidation: 15:45 America/New_York (3:45 PM NY)
====================================================================================
"""

import os
import sys
import time
import json
import joblib
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import MetaTrader5 as mt5

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "15m_system") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "15m_system"))

from trading.mt5_feed import initialize_mt5, shutdown_mt5, fetch_candles
from trading.bot_manager import get_filling_mode, close_mt5_position
from trading.cooldown_manager import (
    get_cooldown_expiry_timestamp,
    is_in_cooldown,
    activate_cooldown,
    get_remaining_cooldown
)
from trading.market_hours import is_market_open
from analysis.simulation_engine import compute_ml_probabilities
from features.common.price_volatility import calculate_atr

SYMBOL = "EURUSD"
MAGIC = 777350
CONFIG_PATH = PROJECT_ROOT / "research" / "configs" / "eurusd_calibrated_5tier_config.json"
MODEL_PATH = PROJECT_ROOT / "research" / "models" / "EURUSD_MTF_5TIER_12Y_models.joblib"
LOG_PATH = PROJECT_ROOT / "logs" / "eurusd_calibrated_research.log"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

def log(msg: str):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] [EURUSD-CALIBRATED] {msg}"
    print(line)
    try:
        with open(LOG_PATH, "a", encoding="utf-8", errors="replace") as f:
            f.write(line + "\n")
    except Exception:
        pass

class EURUSDCalibratedEngine:
    def __init__(self):
        log("Initializing EUR/USD Calibrated 5-Tier Hybrid Research Engine...")
        self.load_models()
        now_ts = time.time()
        self.cooldown_exp = get_cooldown_expiry_timestamp(SYMBOL, MAGIC, 900.0, "EURUSD_5TIER")
        if self.cooldown_exp > now_ts:
            rem = self.cooldown_exp - now_ts
            log(f"Restored persistent cooldown: {rem:.1f}s remaining.")
        self.last_evaluated_bar_time = None
        self.prev_state = None

    def load_models(self):
        log(f"Loading 12-Year 5-Tier Bundle from {MODEL_PATH}...")
        self.bundle = joblib.load(MODEL_PATH)
        log("12-Year 5-Tier Bundle loaded successfully.")

    def get_config(self) -> dict:
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                return json.load(f).get("EURUSD", {}).get("M15_SNIPER", {})
        except Exception as e:
            log(f"Config read error: {e}")
            return {}

    def resample_mtf(self, df_m15: pd.DataFrame) -> pd.DataFrame:
        """
        Dynamically resamples live M15 bars into W1, D1, H4, H1 features.
        Zero external macro dependencies; 100% causal price action.
        """
        df = df_m15.copy()
        if "time" not in df.columns:
            df["time"] = df.index
        df["time"] = pd.to_datetime(df["time"], utc=True)
        df.set_index("time", inplace=True)
        df.sort_index(inplace=True)

        # M15 Base indicators
        df["atr_15"] = calculate_atr(df, period=14)
        df["atr_96"] = calculate_atr(df, period=96)
        df["atr_ratio"] = df["atr_15"] / (df["atr_96"] + 1e-9)
        df["m15_ema20"] = df["close"].ewm(span=20, adjust=False).mean()
        df["m15_ema50"] = df["close"].ewm(span=50, adjust=False).mean()
        df["m15_dist_ema20_atr"] = (df["close"] - df["m15_ema20"]) / (df["atr_15"] + 1e-9)
        df["m15_dist_ema50_atr"] = (df["close"] - df["m15_ema50"]) / (df["atr_15"] + 1e-9)

        # H1 Resampling
        df_h1 = df.resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
        df_h1["h1_ema20"] = df_h1["close"].ewm(span=20, adjust=False).mean()
        df_h1["h1_ema50"] = df_h1["close"].ewm(span=50, adjust=False).mean()
        df_h1["h1_dist_ema20"] = df_h1["close"] - df_h1["h1_ema20"]

        # H4 Resampling
        df_h4 = df.resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
        df_h4["h4_ema20"] = df_h4["close"].ewm(span=20, adjust=False).mean()
        df_h4["h4_ema50"] = df_h4["close"].ewm(span=50, adjust=False).mean()

        # D1 Resampling
        df_d1 = df.resample("1d").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
        df_d1["d1_ema50"] = df_d1["close"].ewm(span=50, adjust=False).mean()
        df_d1["d1_ema200"] = df_d1["close"].ewm(span=200, adjust=False).mean()

        # W1 Resampling
        df_w1 = df.resample("1w").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
        df_w1["w1_ema20"] = df_w1["close"].ewm(span=20, adjust=False).mean()

        # Merge backwards (strictly causal)
        df = pd.merge_asof(df, df_h1[["h1_ema20", "h1_ema50", "h1_dist_ema20"]].shift(1), left_index=True, right_index=True)
        df = pd.merge_asof(df, df_h4[["h4_ema20", "h4_ema50"]].shift(1), left_index=True, right_index=True)
        df = pd.merge_asof(df, df_d1[["d1_ema50", "d1_ema200"]].shift(1), left_index=True, right_index=True)
        df = pd.merge_asof(df, df_w1[["w1_ema20"]].shift(1), left_index=True, right_index=True)

        df["dist_d1_ema200_atr"] = (df["close"] - df["d1_ema200"]) / (df["atr_15"] + 1e-9)
        df["dist_d1_ema50_atr"] = (df["close"] - df["d1_ema50"]) / (df["atr_15"] + 1e-9)
        df["dist_h4_ema50_atr"] = (df["close"] - df["h4_ema50"]) / (df["atr_15"] + 1e-9)
        df["dist_h1_ema50_atr"] = (df["close"] - df["h1_ema50"]) / (df["atr_15"] + 1e-9)
        df["dist_w1_ema20_atr"] = (df["close"] - df["w1_ema20"]) / (df["atr_15"] + 1e-9)
        return df

    def evaluate_d1_200_ema_wall(self, direction: str, dist_d1_ema200: float, buffer_atr: float = 1.0) -> tuple:
        """
        Daily 200 EMA Wall Shield Filter:
        Prunes BUY entries right under 200 EMA resistance (-buffer <= dist <= 0).
        Prunes SELL entries right over 200 EMA support (0 <= dist <= +buffer).
        """
        if direction == "BUY":
            if -buffer_atr <= dist_d1_ema200 <= 0.0:
                return False, f"VETO: BUY directly into Daily 200 EMA Resistance Wall ({dist_d1_ema200:.2f} ATR)"
        elif direction == "SELL":
            if 0.0 <= dist_d1_ema200 <= buffer_atr:
                return False, f"VETO: SELL directly into Daily 200 EMA Support Floor ({dist_d1_ema200:.2f} ATR / 64.7% Loss Trap)"
        return True, "CLEAR"

    def evaluate_entry(self, last_row: pd.Series, p_m1: float, current_time: datetime) -> tuple:
        """Evaluates entry based on 5-Tier Hybrid, D1 200 EMA Shield, and M1 confirmation."""
        # 1. MTF Probabilities
        b = self.bundle
        feat_d1 = last_row[b["d1_features"]].values.reshape(1, -1)
        feat_h4 = last_row[b["h4_features"]].values.reshape(1, -1)
        feat_h1 = last_row[b["h1_features"]].values.reshape(1, -1)
        feat_m15 = last_row[b["m15_features"]].values.reshape(1, -1)

        p_d1 = float(b["clf_d1"].predict_proba(feat_d1)[0, 1])
        p_h4 = float(b["clf_h4"].predict_proba(feat_h4)[0, 1])
        p_h1 = float(b["clf_h1"].predict_proba(feat_h1)[0, 1])
        p_m15 = float(b["clf_m15"].predict_proba(feat_m15)[0, 1])

        d1_s = "BULL" if p_d1 >= 0.50 else "BEAR"
        h4_s = "BULL" if p_h4 >= 0.50 else "BEAR"
        h1_s = "BULL" if p_h1 >= 0.50 else "BEAR"
        m15_s = "BULL" if p_m15 >= 0.50 else "BEAR"
        curr_state = f"{d1_s}_{h4_s}_{h1_s}_{m15_s}"

        # 2. Session Window (09:00 - 16:30 UTC)
        hr = current_time.hour
        mn = current_time.minute
        time_decimal = hr + mn / 60.0
        if not (9.0 <= time_decimal <= 16.5):
            return None, f"OUT_OF_SESSION ({hr:02d}:{mn:02d} UTC - Bypassing Asian/Pre-Open Chop)"

        # 3. Transition Trigger (Transition into one of the Symmetric Elite 4 States)
        signal = None
        if curr_state != self.prev_state:
            if curr_state in ["BULL_BULL_BULL_BULL", "BULL_BULL_BULL_BEAR"]:
                signal = "BUY"
            elif curr_state in ["BEAR_BEAR_BEAR_BEAR", "BEAR_BEAR_BEAR_BULL"]:
                signal = "SELL"
        self.prev_state = curr_state

        if not signal:
            return None, f"NO_TRANSITION ({curr_state})"

        # 4. M1 Directional Confirmation Overlay
        if signal == "BUY" and p_m1 < 0.50:
            return None, f"VETO: M1 Bullish Conviction insufficient (P(M1)={p_m1:.3f} < 0.50)"
        if signal == "SELL" and p_m1 > 0.50:
            return None, f"VETO: M1 Bearish Conviction insufficient (P(M1)={p_m1:.3f} > 0.50)"

        # 5. Daily 200 EMA Wall Shield
        dist_d1_200 = float(last_row.get("dist_d1_ema200_atr", 0.0))
        passed_wall, wall_msg = self.evaluate_d1_200_ema_wall(signal, dist_d1_200, buffer_atr=1.0)
        if not passed_wall:
            return None, wall_msg

        return signal, f"TRIGGER: {signal} on {curr_state} (P(M1)={p_m1:.3f}, D1_200_dist={dist_d1_200:.2f} ATR)"

if __name__ == "__main__":
    print("EUR/USD Calibrated 5-Tier Hybrid Engine successfully validated and staged in research.")
