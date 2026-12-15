"""
GBP/USD Autonomous Production Trading Engine (Triple Engine Portfolio)
======================================================================
Sub-Engines Active:
  1. M1 + M3 Momentum Engine (Magic: 777201)
     - Fast trend continuation / breakout on M15
     - Signal: P(M1) >= 0.55 (Bull) / <= 0.45 (Bear) gated by M3 Macro Gate (>= 0.40)
     - Continuous 2-Bar M5 Momentum Slope confirmation
     - Session Window: 09:00 - 15:00 UTC (London Core & NY Overlap)
     - Dyn ATR SL: 1.85x | Dyn ATR TP: 2.85x | Max Hold: 16 bars (4h)
     - Risk: 2.0%
  2. SM1 Swing Alpha Engine (Magic: 777202)
     - Patient liquidity sweep sniper on M15
     - Signal: 20-bar extreme sweep (>= 0.06 ATR depth) + Rejection candle (>= 30% wick)
               + P(SM1) >= 0.43 + SM3 Macro Gate >= 0.40
     - Valuation: VWAP discount gate (<= +0.20 ATR Long / >= -0.20 ATR Short)
     - Active Hours: 06:00 - 18:30 UTC (London + NY Core)
     - Dyn ATR SL: 1.0x + 2.0p | Dyn ATR TP: 3.0x (1:3 R:R) | Max Hold: 80 bars (20h)
     - Risk: 1.0%
  3. M15 Sniper Pullback Engine (Combo H3 - Magic: 777250 Mkt / 777251 Lmt)
     - Multi-Timeframe Trend Classifiers (D1, H4, H1, M15) Combo 1 & 2 Transitions
     - Overlays: M1 Trend Directional Match (P>=0.50) + Dual Macro (M3 >= 0.40, SM3 >= 0.40)
     - Option 4 Split Entry (Unified Targets):
         * Tranche 1: 1.0% Market Order (30p SL / 90p TP - R:R 1:3.0)
         * Tranche 2: 1.0% Buy/Sell Limit -5p Offset (25p SL / 95p TP - R:R 1:3.8)
     - Limit Timeout: 16 bars (4h) | Runaway Cancel: +30p | Max Hold: 80 bars (20h)
All Engines:
  - Breakeven Protection: PERMANENTLY DISABLED BY DESIGN
  - Single-Position Discipline per sub-engine (isolated by Magic Numbers)
  - Telemetry streamed to trading/telemetry_GBPUSD.json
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
from analysis.simulation_engine import compute_ml_probabilities, compute_model3_probabilities
from trading.telemetry_writer import (
    write_telemetry_file, evaluate_m1_m3_diagnostics,
    evaluate_sniper_diagnostics, evaluate_sm1_diagnostics
)
from trading.gbpusd_early_expansion_detector import GBPUSDEarlyExpansionDetector

SYMBOL = "GBPUSD"
MAGIC_M1M3 = 777201
MAGIC_SM1 = 777202
MAGIC_SNIPER_MKT = 777250
MAGIC_SNIPER_LMT = 777251
MAGIC_EEI = 777285

ALL_MAGICS = [MAGIC_M1M3, MAGIC_SM1, MAGIC_SNIPER_MKT, MAGIC_SNIPER_LMT, MAGIC_EEI]

CONFIG_PATH = PROJECT_ROOT / "trading" / "dual_config.json"
TELEMETRY_PATH = PROJECT_ROOT / "trading" / "telemetry_GBPUSD.json"
LOG_PATH = PROJECT_ROOT / "logs" / "gbpusd_bot.log"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

def log(msg: str):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] [GBPUSD] {msg}"
    print(line)
    try:
        with open(LOG_PATH, "a", encoding="utf-8", errors="replace") as f:
            f.write(line + "\n")
    except Exception:
        pass

class GBPUSDQuadEngine:
    def __init__(self):
        log("Initializing GBP/USD Autonomous Quad-Engine Portfolio (M1_M3, SM1, SNIPER, EEI)...")
        self.load_models()
        now_ts = time.time()
        self.cooldowns = {
            "M1_M3": get_cooldown_expiry_timestamp(SYMBOL, MAGIC_M1M3, 900.0, "M1_M3"),
            "SM1": get_cooldown_expiry_timestamp(SYMBOL, MAGIC_SM1, 900.0, "SM1"),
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
        self.last_evaluated_bar_time = None
        self.prev_sniper_state = None
        self.active_sniper_setup = None

    def load_models(self):
        log("Loading Production Models & Configuration...")
        models_dir = PROJECT_ROOT / "models" / "live"

        # 1. SM1 Swing Models
        self.sm1_long = joblib.load(models_dir / "GBPUSD_SM1_LONG.pkl")
        self.sm1_short = joblib.load(models_dir / "GBPUSD_SM1_SHORT.pkl")
        self.sm1_cfg = joblib.load(models_dir / "GBPUSD_SM1_config.pkl")
        self.sm1_features = self.sm1_cfg.get("features", [
            'lower_wick_ratio', 'upper_wick_ratio', 'body_ratio', 'close_loc',
            'long_sweep_depth', 'short_sweep_depth', 'atr_ratio',
            'dist_ema_50', 'dist_ema_200', 'mtf_mom_1h', 'mtf_mom_4h',
            'rsi_14', 'dist_daily_vwap', 'cvd_16', 'vol_z',
            'dist_asian_hi', 'dist_asian_lo', 'hour_sin', 'hour_cos',
            'is_london', 'is_ny', 'is_asia', 'dxy_ret_1d', 'us_2y_z252', 'vix_z'
        ])

        # 2. SM3 Macro Model
        sm3_path = PROJECT_ROOT / "15m_system" / "models" / "live" / "m3_gbpusd.pkl"
        self.sm3_model = joblib.load(sm3_path)
        self.sm3_features = ['us_de_2y_spread_z252', 'dxy_ret_1d', 'vix_z']

        # 3. MTF Classifiers for M15 Sniper
        mtf_bundle_path = models_dir / "GBPUSD_MTF_models.joblib"
        self.mtf_bundle = joblib.load(mtf_bundle_path)

        # 4. Base Historical Features for MTF Resampling
        parquet_path = PROJECT_ROOT / "data" / "processed" / "gbpusd_mtf_features.parquet"
        self.base_df = pd.read_parquet(parquet_path)
        self.base_df["time"] = pd.to_datetime(self.base_df["time"], utc=True)
        self.base_df.sort_values("time", inplace=True)
        self.base_df.reset_index(drop=True, inplace=True)

        # 5. Early Expansion Ignition (EEI) Active Mode Engine (Cutoff >= 0.30, M1 Edge >= 52%)
        self.eei_detector = GBPUSDEarlyExpansionDetector(threshold=0.30, m1_edge_threshold=52.0)

        log(f"All models loaded successfully (including EEI). Base historical dataset: {len(self.base_df):,} bars.")

    def get_config(self) -> dict:
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                return json.load(f).get("GBPUSD", {})
        except Exception as e:
            log(f"Config read error: {e}")
            return {}

    def compute_sm1_features(self, df_m15: pd.DataFrame) -> pd.DataFrame:
        """Computes the full 25-feature matrix required for SM1 swing model inference."""
        df = df_m15.copy()
        h = df['high'].values
        l = df['low'].values
        c = df['close'].values
        o = df['open'].values
        v = df['volume'].values

        bar_range = np.maximum(h - l, 1e-9)
        body = np.abs(c - o)
        upper_wick = h - np.maximum(o, c)
        lower_wick = np.minimum(o, c) - l

        df['body_ratio'] = body / bar_range
        df['upper_wick_ratio'] = upper_wick / bar_range
        df['lower_wick_ratio'] = lower_wick / bar_range
        df['close_loc'] = (c - l) / bar_range

        # ATR 14
        tr = np.maximum(h[1:] - l[1:], np.maximum(abs(h[1:] - c[:-1]), abs(l[1:] - c[:-1])))
        df['atr_15'] = pd.Series(tr, index=df.index[1:]).rolling(14).mean().bfill()
        df['atr_ratio'] = df['atr_15'] / df['atr_15'].rolling(96).mean().bfill()

        # Moving Averages
        df['ema_50'] = df['close'].ewm(span=50, adjust=False).mean()
        df['ema_200'] = df['close'].ewm(span=200, adjust=False).mean()
        df['dist_ema_50'] = (df['close'] - df['ema_50']) / (df['atr_15'] + 1e-9)
        df['dist_ema_200'] = (df['close'] - df['ema_200']) / (df['atr_15'] + 1e-9)

        # MTF Momentum
        df['mtf_mom_1h'] = (df['close'] - df['close'].shift(4)) / (df['atr_15'] + 1e-9)
        df['mtf_mom_4h'] = (df['close'] - df['close'].shift(16)) / (df['atr_15'] + 1e-9)

        # RSI 14
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        df['rsi_14'] = 100 - (100 / (1 + gain / (loss + 1e-9)))

        # Daily VWAP (rolling 96 bars = 24 hours)
        typ_price = (h + l + c) / 3.0
        pv = typ_price * v
        df['vwap'] = pd.Series(pv, index=df.index).rolling(96).sum() / (pd.Series(v, index=df.index).rolling(96).sum() + 1e-9)
        df['dist_daily_vwap'] = (df['close'] - df['vwap']) / (df['atr_15'] + 1e-9)

        # CVD-16 & Volume Z
        delta_vol = np.where(c >= o, v, -v)
        df['cvd_16'] = pd.Series(delta_vol, index=df.index).rolling(16).sum() / (pd.Series(v, index=df.index).rolling(16).sum() + 1e-9)
        df['vol_z'] = (df['volume'] - df['volume'].rolling(96).mean()) / (df['volume'].rolling(96).std() + 1e-9)

        # Asian Range (rolling 32 bars)
        df['asian_high'] = df['high'].rolling(32).max()
        df['asian_low'] = df['low'].rolling(32).min()
        df['dist_asian_hi'] = (df['asian_high'] - df['close']) / (df['atr_15'] + 1e-9)
        df['dist_asian_lo'] = (df['close'] - df['asian_low']) / (df['atr_15'] + 1e-9)

        # Time & Session
        hours = df['time'].dt.hour.values if hasattr(df['time'], 'dt') else pd.to_datetime(df['time']).dt.hour.values
        df['hour_sin'] = np.sin(2 * np.pi * hours / 24.0)
        df['hour_cos'] = np.cos(2 * np.pi * hours / 24.0)
        df['is_london'] = ((hours >= 7) & (hours < 16)).astype(int)
        df['is_ny'] = ((hours >= 12) & (hours < 21)).astype(int)
        df['is_asia'] = ((hours >= 0) & (hours < 8)).astype(int)

        # Liquidity Sweep Detection (20-bar rolling extremes)
        rolling_high_20 = pd.Series(h, index=df.index).shift(1).rolling(20).max()
        rolling_low_20 = pd.Series(l, index=df.index).shift(1).rolling(20).min()

        df['long_sweep_depth'] = np.maximum(0.0, (rolling_low_20 - l) / (df['atr_15'] + 1e-9))
        df['is_long_sweep'] = ((l < rolling_low_20) & (c > rolling_low_20) & (df['long_sweep_depth'] >= 0.06)).astype(int)

        df['short_sweep_depth'] = np.maximum(0.0, (h - rolling_high_20) / (df['atr_15'] + 1e-9))
        df['is_short_sweep'] = ((h > rolling_high_20) & (c < rolling_high_20) & (df['short_sweep_depth'] >= 0.06)).astype(int)

        # Macro Features
        try:
            macro_path = PROJECT_ROOT / '15m_system' / 'data' / 'raw' / 'macro_daily.csv'
            df_daily = pd.read_csv(macro_path, index_col='Date', parse_dates=True)
            dxy_1d = float(df_daily['dxy'].pct_change().iloc[-1])
            us2y = float(df_daily['us_2y'].iloc[-1])
            us2y_mean = float(df_daily['us_2y'].rolling(252).mean().iloc[-1])
            us2y_std = float(df_daily['us_2y'].rolling(252).std().iloc[-1])
            us2y_z = (us2y - us2y_mean) / (us2y_std + 1e-9)
            vix = float(df_daily['vix'].iloc[-1])
            vix_mean = float(df_daily['vix'].rolling(252).mean().iloc[-1])
            vix_std = float(df_daily['vix'].rolling(252).std().iloc[-1])
            vix_z = (vix - vix_mean) / (vix_std + 1e-9)
        except Exception:
            dxy_1d = 0.0
            us2y_z = 0.0
            vix_z = 0.0

        df['dxy_ret_1d'] = dxy_1d
        df['us_2y_z252'] = us2y_z
        df['vix_z'] = vix_z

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

        # Recompute live M15 indicators on recent tail so newly appended live bars are up-to-date
        tail_m15 = df.tail(350).copy().reset_index(drop=True)
        m15_c = tail_m15["close"]
        m15_h = tail_m15["high"]
        m15_l = tail_m15["low"]
        m15_o = tail_m15["open"]
        m15_tr = np.maximum(m15_h - m15_l, np.maximum((m15_h - m15_c.shift(1)).abs(), (m15_l - m15_c.shift(1)).abs()))
        m15_atr = m15_tr.rolling(14).mean().bfill()
        tail_m15["atr_pips"] = m15_atr * 10000.0
        tail_m15["atr_ratio"] = m15_atr / (m15_atr.rolling(96).mean().bfill() + 1e-6)
        for w in [1, 2, 4, 8]:
            tail_m15[f"ret_{w}"] = m15_c.pct_change(w).fillna(0.0)
        m15_delta = m15_c.diff()
        m15_gain = (m15_delta.where(m15_delta > 0, 0)).rolling(14).mean()
        m15_loss = (-m15_delta.where(m15_delta < 0, 0)).rolling(14).mean()
        tail_m15["rsi_14"] = (100.0 - (100.0 / (1.0 + (m15_gain / (m15_loss + 1e-9))))).fillna(50.0)
        for sp in [20, 50, 200]:
            tail_m15[f"dist_ema{sp}_atr"] = (m15_c - m15_c.ewm(span=sp, adjust=False).mean()) / (m15_atr + 1e-6)
        tail_m15["ema_spread_20_50"] = tail_m15["dist_ema20_atr"] - tail_m15["dist_ema50_atr"]
        m15_rng = (m15_h - m15_l).replace(0, 1e-6)
        tail_m15["candle_body_ratio"] = (m15_c - m15_o).abs() / m15_rng
        tail_m15["upper_wick_ratio"] = (m15_h - tail_m15[["open", "close"]].max(axis=1)) / m15_rng
        tail_m15["lower_wick_ratio"] = (tail_m15[["open", "close"]].min(axis=1) - m15_l) / m15_rng
        tail_m15["close_loc"] = (m15_c - m15_l) / m15_rng
        m15_hrs = tail_m15["time"].dt.hour
        tail_m15["sin_hour"] = np.sin(2 * np.pi * m15_hrs / 24.0)
        tail_m15["cos_hour"] = np.cos(2 * np.pi * m15_hrs / 24.0)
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
        merged["d1_ema_spread_50_200"] = (merged["d1_ema50"].values - merged["d1_ema200"].values) / (merged["d1_atr14"].values + 1e-6)

        merged["dist_w1_ema50_atr"] = (c - merged["w1_ema50"].values) / (merged["w1_atr14"].values + 1e-6)
        merged["dist_w1_ema200_atr"] = (c - merged["w1_ema200"].values) / (merged["w1_atr14"].values + 1e-6)
        merged["w1_ema_spread_20_50"] = (merged["w1_ema20"].values - merged["w1_ema50"].values) / (merged["w1_atr14"].values + 1e-6)

        return merged

    # =========================================================================
    # 1. SUB-ENGINE 1: M1 + M3 MOMENTUM ENGINE
    # =========================================================================
    def evaluate_m1_m3(self, bars: pd.DataFrame, atr_pips: float, now_utc: datetime, equity: float, p_m15: float = 0.50):
        cfg = self.get_config()
        m1_cfg = cfg.get("M1_M3", {}) if isinstance(cfg.get("M1_M3"), dict) else {}
        is_active = m1_cfg.get("ENABLED", cfg.get("M1_ACTIVE", True))
        if not is_active:
            return

        # Check existing positions with MAGIC_M1M3
        positions = [p for p in (mt5.positions_get(symbol=SYMBOL) or []) if p.magic == MAGIC_M1M3]
        if positions:
            pos = positions[0]
            self.active_tickets["M1_M3"] = pos.ticket
            tick = mt5.symbol_info_tick(SYMBOL)
            cur_ts = tick.time if (tick and tick.time > 0) else time.time()
            elapsed_sec = get_position_elapsed_seconds(pos, cur_ts)
            bars_held = int(elapsed_sec // 900)
            max_hold = int(m1_cfg.get("MAX_HOLD_BARS", 16))

            pip_mult = 10000.0
            is_buy = (pos.type == mt5.ORDER_TYPE_BUY)
            gain_pips = (pos.price_current - pos.price_open) * pip_mult if is_buy else (pos.price_open - pos.price_current) * pip_mult
            init_risk_pips = abs(pos.price_open - pos.sl) * pip_mult if pos.sl > 0 else 15.0
            float_r = gain_pips / init_risk_pips if init_risk_pips > 0 else 0.0

            cd_bars = int(m1_cfg.get("POST_EXIT_COOLDOWN_BARS", 1))
            cooldown_sec = cd_bars * 900

            # Max-hold expiry exit
            if bars_held >= max_hold:
                log(f"[M1+M3 EXPIRY] Ticket #{pos.ticket} held {bars_held}/{max_hold} bars ({bars_held*15//60}h). Liquidating at market.")
                close_mt5_position(pos.ticket)
                self.cooldowns["M1_M3"] = activate_cooldown(SYMBOL, "M1_M3", cooldown_sec)
                self.active_tickets["M1_M3"] = None
                return

            # 2-Tier Enhanced Rolling Alpha Conviction Exit (Evaluated every 60s)
            now_ts = time.time()
            if m1_cfg.get("ENABLE_ALPHA_EXIT", True) and (now_ts - getattr(self, "last_m1_exit_eval_ts", 0) >= 60):
                self.last_m1_exit_eval_ts = now_ts
                p_m1_arr = compute_ml_probabilities(bars, SYMBOL, timeframe="M15")
                latest_p_m1 = float(p_m1_arr[-1]) if len(p_m1_arr) > 0 else 0.50
                
                # NEW HARD ALPHA CUT LOSS LOGIC (DECOUPLED FROM HISTORICAL/M3)
                if float_r < 0 and bars_held >= 1: # After 1 bar grace period (15 min)
                    if (is_buy and latest_p_m1 < 0.40) or ((not is_buy) and latest_p_m1 > 0.60):
                        log(f"[M1 ALPHA CUT LOSS] Ticket #{pos.ticket} at {float_r:.2f}R. Pure M1 conviction collapsed ({latest_p_m1:.1%}). Decoupling from composite to amputate bleeding trade early.")
                        close_mt5_position(pos.ticket)
                        self.active_tickets["M1_M3"] = None
                        return

                # Tier 2: Enhanced Alpha Decay Exit (when floating profit >= +1.0R and conviction decays towards neutral)
                decay_min_r = float(m1_cfg.get("ALPHA_DECAY_MIN_R", 1.0))
                long_decay_thr = float(m1_cfg.get("ALPHA_DECAY_LONG_THR", 0.52))
                short_decay_thr = float(m1_cfg.get("ALPHA_DECAY_SHORT_THR", 0.48))

                if float_r >= decay_min_r and ((is_buy and latest_p_m1 < long_decay_thr) or ((not is_buy) and latest_p_m1 > short_decay_thr)):
                    log(f"[M1+M3 ALPHA DECAY EXIT] Ticket #{pos.ticket} secured +{float_r:.2f}R (+{gain_pips:.1f}p). M1 conviction decayed to neutral ({latest_p_m1:.1%}). Liquidating to de-risk.")
                    close_mt5_position(pos.ticket)
                    self.cooldowns["M1_M3"] = activate_cooldown(SYMBOL, "M1_M3", cooldown_sec)
                    self.active_tickets["M1_M3"] = None
                    return

                # Tier 1: Alpha Flip Exit (when floating profit >= +0.8R and conviction flips adverse across 0.50)
                flip_min_r = float(m1_cfg.get("ALPHA_EXIT_MIN_R", 0.8))
                if float_r >= flip_min_r and ((is_buy and latest_p_m1 < 0.50) or ((not is_buy) and latest_p_m1 > 0.50)):
                    log(f"[M1+M3 ALPHA FLIP EXIT] Ticket #{pos.ticket} secured +{float_r:.2f}R (+{gain_pips:.1f}p). M1 conviction flipped adverse ({latest_p_m1:.1%}). Liquidating to lock profit.")
                    close_mt5_position(pos.ticket)
                    self.cooldowns["M1_M3"] = activate_cooldown(SYMBOL, "M1_M3", cooldown_sec)
                    self.active_tickets["M1_M3"] = None
                    return
            return

        # If position was open and is now closed (TP, SL, or manual close):
        if self.active_tickets.get("M1_M3") is not None:
            closed_ticket = self.active_tickets["M1_M3"]
            cd_bars = int(m1_cfg.get("POST_EXIT_COOLDOWN_BARS", 1))
            cooldown_sec = cd_bars * 900
            self.cooldowns["M1_M3"] = activate_cooldown(SYMBOL, "M1_M3", cooldown_sec)
            expiry_t = datetime.fromtimestamp(self.cooldowns["M1_M3"]).strftime("%H:%M:%S")
            log(f"⏸️ [M1+M3 COOLDOWN ACTIVATED] Position #{closed_ticket} closed (TP/SL). Post-exit cooldown active for {cd_bars} bar ({cooldown_sec//60} min) until {expiry_t}.")
            self.active_tickets["M1_M3"] = None

        if time.time() < self.cooldowns["M1_M3"]:
            return

        # Market Hours Guard: Weekend / Closed
        is_open, mkt_reason, _ = is_market_open(SYMBOL, now_utc)
        if not is_open:
            return

        # Session Gate & London Cash Open Filter
        h_utc = now_utc.hour
        long_thr = float(m1_cfg.get("LONG_THRESH", 0.55))
        short_thr = float(m1_cfg.get("SHORT_THRESH", 0.45))

        # Surgical Session Gate: 00:00 - 08:00 + 09:00 - 19:00 UTC (Bypasses 08:00 churn & 19:00-23:00 deadzone)
        if h_utc == 8:
            log("[M1+M3 LONDON OPEN FILTER] Skipping 08:00 UTC London Cash Open auction churn.")
            return
        if 19 <= h_utc <= 22 or h_utc == 1:
            return
        if not ((0 <= h_utc < 19) or h_utc == 23):
            return

        # Compute M1 & M3 probabilities
        p_m1_arr = compute_ml_probabilities(bars, SYMBOL, timeframe="M15")
        latest_p_m1 = float(p_m1_arr[-1]) if len(p_m1_arr) > 0 else 0.50

        m3_thr = float(m1_cfg.get("M3_GATE_THRESH", 0.40))

        long_candidate = latest_p_m1 >= long_thr
        short_candidate = latest_p_m1 <= short_thr

        if not (long_candidate or short_candidate):
            return

        # Optional 2-Bar M5 Momentum Slope confirmation (disabled by default)
        if m1_cfg.get("REQUIRE_M5_MONOTONIC", False):
            try:
                m5_bars = fetch_candles(SYMBOL, timeframe=mt5.TIMEFRAME_M5, count=12)
                if m5_bars is not None and len(m5_bars) >= 4:
                    m5_probs = compute_ml_probabilities(m5_bars, symbol=SYMBOL, timeframe="M5")
                    if len(m5_probs) >= 3:
                        c0 = float(m5_probs[-1])
                        c_m5 = float(m5_probs[-2])
                        c_m10 = float(m5_probs[-3])
                        if long_candidate and not (c0 >= c_m5 >= c_m10):
                            log(f"[M1+M3 VETO] Continuous 2-Bar rise not met: {c_m10:.2f} -> {c_m5:.2f} -> {c0:.2f}")
                            return
                        elif short_candidate and not (c0 <= c_m5 <= c_m10):
                            log(f"[M1+M3 VETO] Continuous 2-Bar descent not met: {c_m10:.2f} -> {c_m5:.2f} -> {c0:.2f}")
                            return
            except Exception:
                pass

        trade_dir = 1 if long_candidate else -1
        p_m3_arr = compute_model3_probabilities(bars, SYMBOL, direction=trade_dir, timeframe="M15")
        latest_p_m3 = float(p_m3_arr[-1]) if len(p_m3_arr) > 0 else 0.50

        if latest_p_m3 < m3_thr:
            log(f"[M1+M3 VETO] Signal vetoed by M3 Macro Gate: P(M3)={latest_p_m3:.3f} < {m3_thr:.2f}")
            return

        # Multi-Timeframe M15 Sniper Overlay Gate from Config/DB (Conservative P >= 0.52 for Long / P <= 0.48 for Short)
        if m1_cfg.get("ENABLE_M15_SNIPER_OVERLAY", True):
            m15_bull_thr = float(m1_cfg.get("M15_BULL_THRESH", 0.52))
            m15_bear_thr = float(m1_cfg.get("M15_BEAR_THRESH", 0.48))
            if long_candidate and p_m15 < m15_bull_thr:
                log(f"[M1+M3 VETO] Long momentum vetoed by M15 Sniper Overlay: P(M15)={p_m15:.3f} < {m15_bull_thr:.2f}")
                return
            if short_candidate and p_m15 > m15_bear_thr:
                log(f"[M1+M3 VETO] Short momentum vetoed by M15 Sniper Overlay: P(M15)={p_m15:.3f} > {m15_bear_thr:.2f}")
                return

        side = "BUY" if long_candidate else "SELL"
        log(f"⚡ M1+M3 MOMENTUM TRIGGER: {side} | P(M1): {latest_p_m1:.3f} | P(M3): {latest_p_m3:.3f} | P(M15): {p_m15:.3f}")

        tick = mt5.symbol_info_tick(SYMBOL)
        if not tick:
            return

        sl_mult = max(1.2, float(m1_cfg.get("SL_ATR_MULT", 1.85)))
        tp_mult = float(m1_cfg.get("TP_ATR_MULT", 2.85))
        min_sl_pips = float(m1_cfg.get("MIN_SL_PIPS", 11.0))
        sl_pips = max(min_sl_pips, round(atr_pips * sl_mult, 1))
        tp_pips = max(8.0, round(atr_pips * tp_mult, 1))

        risk_pct = float(m1_cfg.get("RISK_PCT", cfg.get("RISK_M1", 2.0)))
        risk_dollars = equity * (risk_pct / 100.0)
        pip_val_per_lot = 10.0
        lot = round(max(0.01, min(risk_dollars / (sl_pips * pip_val_per_lot), 10.0)), 2)

        order_type = mt5.ORDER_TYPE_BUY if long_candidate else mt5.ORDER_TYPE_SELL
        price = tick.ask if long_candidate else tick.bid
        sl = round(price - (sl_pips / 10000.0), 5) if long_candidate else round(price + (sl_pips / 10000.0), 5)
        tp = round(price + (tp_pips / 10000.0), 5) if long_candidate else round(price - (tp_pips / 10000.0), 5)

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
            "comment": "ANT GBPUSD M1+M3",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": get_filling_mode(SYMBOL),
        }
        if not is_open:
            log(f"[MARKET GUARD] Blocked {side} order execution: {mkt_reason}")
            return
        res = send_guarded_entry_order(req, log)
        if res and res.retcode == mt5.TRADE_RETCODE_DONE:
            log(f"✅ M1+M3 {side} Order FILLED! Ticket #{res.order} | Lots: {lot} @ {price:.5f} | SL: {sl:.5f} | TP: {tp:.5f}")
        else:
            err = res.comment if res else mt5.last_error()
            log(f"❌ M1+M3 {side} Order FAILED: {err}")

    # =========================================================================
    # 2. SUB-ENGINE 2: SM1 SWING ALPHA ENGINE
    # =========================================================================
    def evaluate_sm1(self, df_sm1: pd.DataFrame, atr_pips: float, now_utc: datetime, equity: float, p_h1: float = 0.50):
        cfg = self.get_config()
        sm1_cfg = cfg.get("SM1", {}) if isinstance(cfg.get("SM1"), dict) else {}
        is_active = sm1_cfg.get("ENABLED", cfg.get("SM1_ACTIVE", True))
        if not is_active:
            return

        positions = [p for p in (mt5.positions_get(symbol=SYMBOL) or []) if p.magic == MAGIC_SM1]
        if positions:
            pos = positions[0]
            self.active_tickets["SM1"] = pos.ticket
            tick = mt5.symbol_info_tick(SYMBOL)
            cur_ts = tick.time if (tick and tick.time > 0) else time.time()
            elapsed_sec = get_position_elapsed_seconds(pos, cur_ts)
            bars_held = int(elapsed_sec // 900)
            max_hold = int(sm1_cfg.get("MAX_HOLD_BARS", self.sm1_cfg.get("horizon_bars", 80)))

            if bars_held >= max_hold:
                log(f"[SM1 EXPIRY] Ticket #{pos.ticket} held {bars_held}/{max_hold} bars (20h). Liquidating at market.")
                close_mt5_position(pos.ticket)
                cd_bars = int(sm1_cfg.get("POST_EXIT_COOLDOWN_BARS", 1))
                cooldown_sec = cd_bars * 900
                self.cooldowns["SM1"] = activate_cooldown(SYMBOL, "SM1", cooldown_sec)
                self.active_tickets["SM1"] = None
            return

        if self.active_tickets.get("SM1") is not None:
            closed_ticket = self.active_tickets["SM1"]
            cd_bars = int(sm1_cfg.get("POST_EXIT_COOLDOWN_BARS", 1))
            cooldown_sec = cd_bars * 900
            self.cooldowns["SM1"] = activate_cooldown(SYMBOL, "SM1", cooldown_sec)
            expiry_t = datetime.fromtimestamp(self.cooldowns["SM1"]).strftime("%H:%M:%S")
            log(f"⏸️ [SM1 COOLDOWN ACTIVATED] Position #{closed_ticket} closed (TP/SL). Post-exit cooldown active for {cd_bars} bar ({cooldown_sec//60} min) until {expiry_t}.")
            self.active_tickets["SM1"] = None

        if time.time() < self.cooldowns["SM1"]:
            return

        is_open, mkt_reason, _ = is_market_open(SYMBOL, now_utc)
        if not is_open:
            return

        last_row = df_sm1.iloc[[-1]]
        last_s = df_sm1.iloc[-1]

        is_l_sweep = bool(last_s.get('is_long_sweep', 0))
        is_s_sweep = bool(last_s.get('is_short_sweep', 0))

        if not (is_l_sweep or is_s_sweep):
            return

        min_wick = float(sm1_cfg.get("MIN_REJECTION_WICK_RATIO", 0.30))
        low_wick = float(last_s.get('lower_wick_ratio', 0.0))
        up_wick = float(last_s.get('upper_wick_ratio', 0.0))

        X_bar = last_row[self.sm1_features]
        prob_long = float(self.sm1_long.predict(X_bar)[0])
        prob_short = float(self.sm1_short.predict(X_bar)[0])

        df_m3 = pd.DataFrame({
            'us_de_2y_spread_z252': [float(last_s.get('us_2y_z252', 0.0))],
            'dxy_ret_1d': [float(last_s.get('dxy_ret_1d', 0.0))],
            'vix_z': [float(last_s.get('vix_z', 0.0))]
        })
        m3_prob = float(self.sm3_model.predict_proba(df_m3[self.sm3_features])[0, 1])

        thr_sm1 = float(sm1_cfg.get("SM1_THRESH", 0.43))
        thr_m3 = float(sm1_cfg.get("M3_GATE_THRESH", 0.40))
        vwap_dist = float(last_s.get('dist_daily_vwap', 0.0))
        h_utc = now_utc.hour

        session_valid = (6 <= h_utc <= 18)

        long_sig = (is_l_sweep and prob_long >= thr_sm1 and m3_prob >= thr_m3 and
                    low_wick >= min_wick and vwap_dist <= 0.20 and session_valid)
        short_sig = (is_s_sweep and prob_short >= thr_sm1 and m3_prob >= thr_m3 and
                     up_wick >= min_wick and vwap_dist >= -0.20 and session_valid)

        if not (long_sig or short_sig):
            return

        # D1 Counter-Trend Exhaustion Fade Overlay (Buy sweeps when D1 is BEAR, Sell sweeps when D1 is BULL)
        if sm1_cfg.get("ENABLE_D1_EXHAUSTION_OVERLAY", True):
            b = self.mtf_bundle
            p_d1 = float(b["clf_d1"].predict_proba(last_row[b["d1_features"]].values.reshape(1, -1))[0, 1])
            d1_dir = "BULL" if p_d1 >= 0.50 else "BEAR"
            if long_sig and d1_dir != "BEAR":
                log(f"[SM1 VETO] Long sweep vetoed: D1 Trend is {d1_dir} (Exhaustion fade requires D1 BEAR).")
                return
            if short_sig and d1_dir != "BULL":
                log(f"[SM1 VETO] Short sweep vetoed: D1 Trend is {d1_dir} (Exhaustion fade requires D1 BULL).")
                return

        # Conservative H1 Directional Sniper Overlay Gate (P >= 0.52 for Long / P <= 0.48 for Short)
        if sm1_cfg.get("ENABLE_H1_SNIPER_OVERLAY", False):
            h1_bull_thr = float(sm1_cfg.get("H1_BULL_THRESH", 0.52))
            h1_bear_thr = float(sm1_cfg.get("H1_BEAR_THRESH", 0.48))
            if long_sig and p_h1 < h1_bull_thr:
                log(f"[SM1 VETO] Long sweep vetoed by H1 Sniper: P(H1)={p_h1:.3f} < {h1_bull_thr:.2f}")
                return
            if short_sig and p_h1 > h1_bear_thr:
                log(f"[SM1 VETO] Short sweep vetoed by H1 Sniper: P(H1)={p_h1:.3f} > {h1_bear_thr:.2f}")
                return

        side = "BUY" if long_sig else "SELL"
        log(f"🎯 SM1 SWING SIGNAL DETECTED: {side} | P(SM1): {prob_long if long_sig else prob_short:.3f} | P(SM3): {m3_prob:.3f} | P(H1): {p_h1:.3f} | Wick: {(low_wick if long_sig else up_wick)*100:.1f}%")

        tick = mt5.symbol_info_tick(SYMBOL)
        if not tick:
            return

        sl_mult = max(1.2, float(sm1_cfg.get("SL_ATR_MULT", 1.0)))
        sl_buf = float(sm1_cfg.get("SL_BUFFER_PIPS", 2.0))
        tp_mult = float(sm1_cfg.get("TP_ATR_MULT", 3.0))
        min_sl_pips = float(sm1_cfg.get("MIN_SL_PIPS", 11.0))

        sl_pips = max(min_sl_pips, round(atr_pips * sl_mult + sl_buf, 1))
        tp_pips = max(10.0, round(atr_pips * tp_mult, 1))

        risk_pct = float(sm1_cfg.get("RISK_PCT", cfg.get("RISK_SM1", 1.0)))
        risk_dollars = equity * (risk_pct / 100.0)
        pip_val_per_lot = 10.0
        lot = round(max(0.01, min(risk_dollars / (sl_pips * pip_val_per_lot), 10.0)), 2)

        order_type = mt5.ORDER_TYPE_BUY if long_sig else mt5.ORDER_TYPE_SELL
        price = tick.ask if long_sig else tick.bid
        sl = round(price - (sl_pips / 10000.0), 5) if long_sig else round(price + (sl_pips / 10000.0), 5)
        tp = round(price + (tp_pips / 10000.0), 5) if long_sig else round(price - (tp_pips / 10000.0), 5)

        req = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": SYMBOL,
            "volume": float(lot),
            "type": order_type,
            "price": price,
            "sl": sl,
            "tp": tp,
            "deviation": 10,
            "magic": MAGIC_SM1,
            "comment": "ANT GBPUSD SM1 Swing",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": get_filling_mode(SYMBOL),
        }
        if not is_open:
            log(f"[MARKET GUARD] Blocked SM1 {side} order execution: {mkt_reason}")
            return
        res = send_guarded_entry_order(req, log)
        if res and res.retcode == mt5.TRADE_RETCODE_DONE:
            log(f"✅ SM1 {side} Order FILLED! Ticket #{res.order} | Lots: {lot} @ {price:.5f} | SL: {sl:.5f} | TP: {tp:.5f}")
        else:
            err = res.comment if res else mt5.last_error()
            log(f"❌ SM1 {side} Order FAILED: {err}")

    # =========================================================================
    # 3. SUB-ENGINE 3: M15 SNIPER PULLBACK ENGINE (COMBO H3 - OPTION 4 SPLIT ENTRY)
    # =========================================================================
    def evaluate_sniper(self, row: pd.Series, p0: float, p_m1: float, p_m3_l: float, p_m3_s: float, p_sm3: float, now_utc: datetime, equity: float):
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

        # Manage existing active sniper limits & positions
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
        # 1. BULL_BULL_BULL -> M15 turn to BULL (Full Bullish Trend Alignment - Rank #1: 70.9% WR, 4.76 PF)
        trig_bull_bull_bull = (self.prev_sniper_state == "BULL_BULL_BULL_BEAR" and current_state == "BULL_BULL_BULL_BULL") and cfg.get("ENABLE_BULL_BULL_BULL_LONG", True)

        # 2. BEAR_BEAR_BEAR -> M15 turn to BEAR (Full Bearish Trend Alignment - Rank #2: 68.9% WR, 4.99 PF)
        trig_bear_bear_bear = (self.prev_sniper_state == "BEAR_BEAR_BEAR_BULL" and current_state == "BEAR_BEAR_BEAR_BEAR") and cfg.get("ENABLE_BEAR_BEAR_BEAR_SHORT", True)

        # 3. BULL_BULL_BEAR -> M15 turn to BULL (Shallow H1 Momentum Dip - Rank #3: 56.7% WR, 2.59 PF)
        trig_bull_bull_bear = (self.prev_sniper_state == "BULL_BULL_BEAR_BEAR" and current_state == "BULL_BULL_BEAR_BULL") and cfg.get("ENABLE_BULL_BULL_BEAR_LONG", True)

        # 4. BEAR_BEAR_BULL -> M15 turn to BEAR (Bear Trend Hourly Dip - Rank #4: 61.8% WR, 3.56 PF)
        trig_bear_bear_bull = (self.prev_sniper_state == "BEAR_BEAR_BULL_BULL" and current_state == "BEAR_BEAR_BULL_BEAR") and cfg.get("ENABLE_BEAR_BEAR_BULL_SHORT", True)

        trade_side = None
        sig_name = None

        if trig_bull_bull_bull:
            trade_side = "BUY"
            sig_name = "M15 Turn Long: BULL_BULL_BULL (Full Trend Alignment Long - Rank #1)"
        elif trig_bear_bear_bear:
            trade_side = "SELL"
            sig_name = "M15 Turn Short: BEAR_BEAR_BEAR (Full Trend Alignment Short - Rank #2)"
        elif trig_bull_bull_bear:
            trade_side = "BUY"
            sig_name = "M15 Turn Long: BULL_BULL_BEAR (Shallow H1 Dip Long - Rank #3)"
        elif trig_bear_bear_bull:
            trade_side = "SELL"
            sig_name = "M15 Turn Short: BEAR_BEAR_BULL (Bear Trend Hourly Dip Short - Rank #4)"

        if trade_side:
            log(f"🎯 GBP/USD 5-TIER SNIPER SIGNAL DETECTED: {sig_name}")

            # 1. Global Sunday Reopen Blackout (Until Monday 00:00:00 UTC)
            dow = now_utc.weekday()
            if dow == 6 or (dow == 0 and now_utc.hour < 0):
                log(f"[SNIPER VETO] Global Sunday Reopen Blackout Active")
                return

            # 2. Friday Pre-Liquidation Cutoff (15:30 NY)
            if is_friday_pre_liquidation_cutoff(now_utc):
                log(f"[SNIPER VETO] Friday Pre-Liquidation Cutoff (>= 15:30 NY)")
                return

            # 3. Session Gate: 07:00 to 16:30 UTC (Trimmed Late-NY Tail)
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

            # 5. Daily 200 EMA Wall Shield (Default False for GBP/USD)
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
                atr_val = float(row.get("atr_15", 0.00080))
                self.execute_sniper_split_entry(p0, trade_side, sig_name, equity, cfg, atr_val=atr_val)

        self.prev_sniper_state = current_state

    def execute_sniper_split_entry(self, p0: float, side: str, sig_name: str, equity: float, cfg: dict, atr_val: float = 0.00080):
        tick = mt5.symbol_info_tick(SYMBOL)
        if not tick:
            return

        target_mode = cfg.get("TARGET_MODE", "DYNAMIC_ATR")
        min_sl_pips = float(cfg.get("MIN_SL_PIPS", 11.0))
        if target_mode == "DYNAMIC_ATR":
            atr_pips = atr_val * 10000.0
            sl_mult = max(1.2, float(cfg.get("SL_ATR_MULT", 1.5)))
            tp_mult = float(cfg.get("TP_ATR_MULT", 4.5))
            lmt_mult = float(cfg.get("LIMIT_ATR_MULT", 0.3))
            sl_pips_mkt = max(min_sl_pips, round(sl_mult * atr_pips, 1))
            tp_pips_mkt = max(18.0, round(tp_mult * atr_pips, 1))
            sl_pips_lmt = max(min_sl_pips, round(max(1.2, sl_mult * 0.85) * atr_pips, 1))
            tp_pips_lmt = max(18.0, round((tp_mult * 1.05) * atr_pips, 1))
            lmt_offset = max(2.0, round(lmt_mult * atr_pips, 1))
        else:
            sl_pips_mkt = max(min_sl_pips, float(cfg.get("SL_PIPS_MKT", 20.0)))
            tp_pips_mkt = float(cfg.get("TP_PIPS_MKT", 60.0))
            sl_pips_lmt = max(min_sl_pips, float(cfg.get("SL_PIPS_LMT", 17.0)))
            tp_pips_lmt = float(cfg.get("TP_PIPS_LMT", 63.0))
            lmt_offset = float(cfg.get("LIMIT_OFFSET_PIPS", 4.0))

        risk_mkt_dollars = equity * (float(cfg.get("TRANCHE_1_RISK_PCT", 1.0)) / 100.0)
        risk_lmt_dollars = equity * (float(cfg.get("TRANCHE_2_RISK_PCT", 1.0)) / 100.0)

        pip_val = 10.0 # Standard lot pip value for GBP/USD is $10.00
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
        sl_price_mkt = round(p0 - (sl_pips_mkt / 10000.0), 5) if is_buy else round(p0 + (sl_pips_mkt / 10000.0), 5)
        tp_price = round(p0 + (tp_pips_mkt / 10000.0), 5) if is_buy else round(p0 - (tp_pips_mkt / 10000.0), 5)
        lmt_price = round(p0 - (lmt_offset / 10000.0), 5) if is_buy else round(p0 + (lmt_offset / 10000.0), 5)
        # Limit order gets its own calibrated stop maintaining at least min_sl_pips from lmt_price
        sl_price_lmt = round(lmt_price - (sl_pips_lmt / 10000.0), 5) if is_buy else round(lmt_price + (sl_pips_lmt / 10000.0), 5)

        log(f"⚡ FIRING GBP/USD 5-TIER SNIPER OPTION 4 SPLIT ENTRY: {sig_name}")
        log(f"   Side: {side} | P0: {p0:.5f} | Mkt SL: {sl_price_mkt:.5f} ({sl_pips_mkt:.1f}p) | Lmt SL: {sl_price_lmt:.5f} ({sl_pips_lmt:.1f}p) | Unified TP: {tp_price:.5f} ({tp_pips_mkt:.1f}p)")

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
            "sl": sl_price_mkt,
            "tp": tp_price,
            "deviation": 10,
            "magic": MAGIC_SNIPER_MKT,
            "comment": "ANT GBP Sniper Mkt (1%)",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": get_filling_mode(SYMBOL),
        }
        res_mkt = send_guarded_entry_order(mkt_req, log)
        mkt_ticket = res_mkt.order if (res_mkt and res_mkt.retcode == mt5.TRADE_RETCODE_DONE) else None
        if mkt_ticket:
            log(f"   ✅ Sniper Tranche 1 (Market 1%) FILLED! Ticket #{mkt_ticket} @ {mkt_price:.5f}")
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
            "sl": sl_price_lmt,
            "tp": tp_price,
            "deviation": 10,
            "magic": MAGIC_SNIPER_LMT,
            "comment": "ANT GBP Sniper Lmt (1%)",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": get_filling_mode(SYMBOL),
        }
        res_lmt = send_guarded_entry_order(lmt_req, log)
        lmt_ticket = res_lmt.order if (res_lmt and res_lmt.retcode == mt5.TRADE_RETCODE_DONE) else None
        if lmt_ticket:
            log(f"   🎯 Sniper Tranche 2 ({side} Limit 1%) PLACED! Order #{lmt_ticket} @ {lmt_price:.5f} (R:R 1:4.17)")
        else:
            log(f"   ❌ Sniper Tranche 2 FAILED: {getattr(res_lmt, 'comment', 'Unknown')}")

        self.active_sniper_setup = {
            "p0": p0,
            "side": side,
            "start_time": time.time(),
            "lmt_ticket": lmt_ticket,
            "mkt_ticket": mkt_ticket
        }

    def manage_sniper_setup(self, p_m1_curr: float = 0.50):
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
            runaway_pips = (cur_price - p0) * 10000.0 if side == "BUY" else (p0 - cur_price) * 10000.0

            runaway_thr = float(cfg.get("RUNAWAY_CANCEL_PIPS", 40.0))
            max_wait_bars = int(cfg.get("LIMIT_MAX_WAIT_BARS", 16))

            if runaway_pips >= runaway_thr:
                log(f"[SNIPER CANCEL LIMIT] Price surged +{runaway_pips:.1f}p toward TP. Cancelling Limit #{pending_limits[0].ticket}.")
                mt5.order_send({"action": mt5.TRADE_ACTION_REMOVE, "order": pending_limits[0].ticket})
            elif bars_waited >= max_wait_bars:
                log(f"[SNIPER EXPIRE LIMIT] Limit waited {bars_waited}/{max_wait_bars} bars without fill. Cancelling Limit #{pending_limits[0].ticket}.")
                mt5.order_send({"action": mt5.TRADE_ACTION_REMOVE, "order": pending_limits[0].ticket})

        # Max-Hold Position Management (32 bars / 8 hours) & Rolling Alpha Exit
        max_hold = int(cfg.get("MAX_HOLD_BARS", 32))
        cd_bars = int(cfg.get("POST_EXIT_COOLDOWN_BARS", 1))

        if positions:
            self.active_tickets["SNIPER"] = positions[0].ticket
            tick = mt5.symbol_info_tick(SYMBOL)
            cur_ts = tick.time if (tick and tick.time > 0) else time.time()
            for pos in positions:
                elapsed_sec = get_position_elapsed_seconds(pos, cur_ts)
                bars_held = int(elapsed_sec // 900)
                if bars_held >= max_hold:
                    log(f"[SNIPER MAX-HOLD] Position #{pos.ticket} held {bars_held}/{max_hold} bars (8h). Liquidating at market.")
                    close_mt5_position(pos.ticket)
                    cooldown_sec = cd_bars * 900
                    self.cooldowns["SNIPER"] = activate_cooldown(SYMBOL, "SNIPER", cooldown_sec)
                    self.active_tickets["SNIPER"] = None
                    continue

                grace_sec = int(cfg.get("ROLLING_ALPHA_GRACE_SEC", 600))
                now_ts = time.time()
                if elapsed_sec >= grace_sec and cfg.get("ENABLE_ROLLING_ALPHA_EXIT", True) and (now_ts - getattr(self, "last_sniper_exit_eval_ts", 0) >= 60):
                    self.last_sniper_exit_eval_ts = now_ts
                    pos_is_buy = (pos.type == mt5.ORDER_TYPE_BUY)
                    flipped = (p_m1_curr < 0.50) if pos_is_buy else (p_m1_curr > 0.50)
                    if flipped:
                        log(f"[SNIPER ALPHA EXIT] Position #{pos.ticket} M1 conviction flipped adverse ({p_m1_curr:.1%}). Liquidating.")
                        close_mt5_position(pos.ticket)
                        cooldown_sec = cd_bars * 900
                        self.cooldowns["SNIPER"] = activate_cooldown(SYMBOL, "SNIPER", cooldown_sec)
                        self.active_tickets["SNIPER"] = None
                        continue
        elif self.active_tickets.get("SNIPER") is not None:
            closed_ticket = self.active_tickets["SNIPER"]
            cooldown_sec = cd_bars * 900
            self.cooldowns["SNIPER"] = activate_cooldown(SYMBOL, "SNIPER", cooldown_sec)
            expiry_t = datetime.fromtimestamp(self.cooldowns["SNIPER"]).strftime("%H:%M:%S")
            log(f"⏸️ [SNIPER COOLDOWN ACTIVATED] Position #{closed_ticket} closed (TP/SL). Post-exit cooldown active for {cd_bars} bar ({cooldown_sec//60} min) until {expiry_t}.")
            self.active_tickets["SNIPER"] = None

    # =========================================================================
    # 4. SUB-ENGINE 4: EARLY EXPANSION IGNITION (EEI) ACTIVE ENGINE (MAGIC: 777285)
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

        cut = float(cfg.get("MODEL_CUTOFF", 0.30))
        self.eei_detector.enable_dual_shield = bool(cfg.get("ENABLE_DUAL_SHIELD", True))
        self.eei_detector.d1_min = float(cfg.get("D1_MIN", 0.40))
        self.eei_detector.h4_min = float(cfg.get("H4_MIN", 0.40))
        self.eei_detector.d1_max = float(cfg.get("D1_MAX", 0.60))
        self.eei_detector.h4_max = float(cfg.get("H4_MAX", 0.60))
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
            sl_pips = max(5.0, sl_dist * 10000.0)
            pip_val_per_lot = 10.0 # $10 per pip per lot on GBPUSD
            lot = round(max(0.01, min(risk_dollars / (sl_pips * pip_val_per_lot), 10.0)), 2)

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
                "comment": f"ANT GBP EEI ({risk_pct}%)",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": get_filling_mode(SYMBOL),
            }

            res = send_guarded_entry_order(req, log)
            if res and res.retcode == mt5.TRADE_RETCODE_DONE:
                log(f"⚡ EXECUTION SUCCESS [EEI]: {side} {lot} lots @ {entry_price:.5f} | SL: {sl:.5f} ({sl_pips:.1f}p) | TP: {tp:.5f} | P(5ATR)={eval_res['prob']:.3f} | M1 Edge={eval_res['m1_edge']:.1f}% | Ticket #{res.order}")
                self.active_tickets["EEI"] = res.order
                self.eei_detector.mark_swing_signaled(eval_res["swing_origin_time"])
            else:
                err = res.comment if res else mt5.last_error()
                log(f"❌ EXECUTION FAILED [EEI]: {err}")

    # =========================================================================
    # TELEMETRY EXPORT
    # =========================================================================
    def export_telemetry(self, bars: pd.DataFrame, p_m1: float, p_m3: float, p_sm1_l: float, p_sm1_s: float,
                         p_sm3: float, p_h1: float, p_m15: float, atr_pips: float, is_l_sweep: bool, is_s_sweep: bool,
                         mtf_state: str, p_d1: float = 0.50, p_h4: float = 0.50):
        try:
            positions = mt5.positions_get(symbol=SYMBOL) or []
            orders = mt5.orders_get(symbol=SYMBOL) or []
            open_data = []
            tick = mt5.symbol_info_tick(SYMBOL)
            cur_ts = tick.time if (tick and tick.time > 0) else time.time()

            for p in positions:
                is_buy = (p.type == mt5.ORDER_TYPE_BUY)
                gain_pips = (p.price_current - p.price_open) * 10000.0 if is_buy else (p.price_open - p.price_current) * 10000.0
                if p.magic == MAGIC_M1M3:
                    e_name = "M1+M3 Momentum"
                elif p.magic == MAGIC_SM1:
                    e_name = "SM1 Swing Alpha"
                elif p.magic == MAGIC_SNIPER_MKT:
                    e_name = "Sniper Market"
                elif p.magic == MAGIC_SNIPER_LMT:
                    e_name = "Sniper Limit"
                elif p.magic == MAGIC_EEI:
                    e_name = "Early Expansion Ignition"
                else:
                    e_name = f"Magic {p.magic}"

                open_data.append({
                    "ticket": p.ticket,
                    "magic": p.magic,
                    "engine": e_name,
                    "side": "BUY" if is_buy else "SELL",
                    "lots": p.volume,
                    "open_price": p.price_open,
                    "sl": p.sl,
                    "tp": p.tp,
                    "profit": round(p.profit, 2),
                    "gain_pips": round(gain_pips, 1),
                    "bars_held": int(get_position_elapsed_seconds(p, cur_ts) // 900)
                })

            for o in orders:
                if o.magic == MAGIC_SNIPER_LMT:
                    open_data.append({
                        "ticket": o.ticket,
                        "magic": o.magic,
                        "engine": "Sniper Buy/Sell Limit (Pending)",
                        "side": "BUY LIMIT" if o.type == mt5.ORDER_TYPE_BUY_LIMIT else "SELL LIMIT",
                        "lots": o.volume_current,
                        "open_price": o.price_open,
                        "sl": o.sl,
                        "tp": o.tp,
                        "profit": 0.0,
                        "gain_pips": 0.0,
                        "bars_held": int((time.time() - o.time_setup) // 900)
                    })

            now_utc = datetime.now(timezone.utc)
            cfg = self.get_config()
            cd_m1_rem = max(max(0.0, self.cooldowns["M1_M3"] - time.time()), get_remaining_cooldown(SYMBOL, MAGIC_M1M3, 900.0, "M1_M3"))
            cd_m1 = cd_m1_rem > 0
            cd_sn_rem = max(max(0.0, self.cooldowns["SNIPER"] - time.time()), get_remaining_cooldown(SYMBOL, [MAGIC_SNIPER_MKT, MAGIC_SNIPER_LMT], 900.0, "SNIPER"))
            cd_sn = cd_sn_rem > 0
            cd_sm_rem = max(max(0.0, self.cooldowns["SM1"] - time.time()), get_remaining_cooldown(SYMBOL, MAGIC_SM1, 900.0, "SM1"))
            cd_sm = cd_sm_rem > 0
            cd_eei_rem = max(max(0.0, self.cooldowns["EEI"] - time.time()), get_remaining_cooldown(SYMBOL, MAGIC_EEI, 900.0, "EEI"))
            cd_eei = cd_eei_rem > 0

            pos_m1 = [p for p in open_data if p.get("magic") == MAGIC_M1M3]
            pos_sn = [p for p in open_data if p.get("magic") in [MAGIC_SNIPER_MKT, MAGIC_SNIPER_LMT]]
            pos_sm = [p for p in open_data if p.get("magic") == MAGIC_SM1]
            pos_eei = [p for p in open_data if p.get("magic") == MAGIC_EEI]
            orders_sn = [o for o in open_data if o.get("magic") == MAGIC_SNIPER_LMT]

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
                is_l_sweep=is_l_sweep, is_s_sweep=is_s_sweep, cooldown_active=cd_sm, cooldown_rem_sec=cd_sm_rem,
                open_pos=pos_sm
            )

            eval_eei = self.eei_detector.evaluate_live_candle(bars, now_utc)
            eei_status = "IN_POSITION" if pos_eei else ("COOLDOWN" if cd_eei else ("READY" if eval_eei.get("signal") else "SCANNING"))
            eei_blocker = f"In Position #{pos_eei[0]['ticket']}" if pos_eei else (f"Post-Exit Cooldown ({cd_eei_rem:.0f}s)" if cd_eei else (eval_eei.get("reason", "Scanning M15 Closes") if eval_eei.get("reason") else "Scanning M15 Closes"))

            diag_eei = {
                "name": "GBPUSD EEI Early Expansion",
                "engine": "EEI_EARLY_IGNITION",
                "status": eei_status,
                "primary_blocker": eei_blocker,
                "enabled": cfg.get("EEI_EARLY_IGNITION", {}).get("ENABLED", True),
                "magic": MAGIC_EEI,
                "prob_5atr": round(eval_eei.get("prob", 0.0), 4),
                "model_cutoff": float(cfg.get("EEI_EARLY_IGNITION", {}).get("MODEL_CUTOFF", 0.30)),
                "m1_edge": round(eval_eei.get("m1_edge", 0.0), 1),
                "m1_edge_threshold": float(cfg.get("EEI_EARLY_IGNITION", {}).get("M1_EDGE_CUTOFF", 52.0)),
                "in_detection_zone": eval_eei.get("in_zone", False),
                "dist_from_origin_atr": round(eval_eei.get("dist_from_origin_atr", 0.0), 2),
                "bars_from_origin": eval_eei.get("bars_from_origin", 0),
                "swing_direction": eval_eei.get("swing_dir", "NONE"),
                "signal": eval_eei.get("signal"),
                "reason": eval_eei.get("reason"),
                "sl_atr_mult": float(cfg.get("EEI_EARLY_IGNITION", {}).get("SL_ATR_MULT", 1.20)),
                "tp_atr_mult": float(cfg.get("EEI_EARLY_IGNITION", {}).get("TP_ATR_MULT", 3.00)),
                "cooldown_active": cd_eei,
                "cooldown_rem_sec": round(cd_eei_rem, 1),
                "open_position": pos_eei[0] if pos_eei else None
            }

            telemetry = {
                "timestamp": now_utc.isoformat(),
                "symbol": SYMBOL,
                "spot": mt5.symbol_info_tick(SYMBOL).bid if mt5.symbol_info_tick(SYMBOL) else 0.0,
                "atr_pips": round(atr_pips, 1),
                "mtf_state": mtf_state,
                "mtf_probs": {
                    "p_d1": round(p_d1, 3),
                    "p_h4": round(p_h4, 3),
                    "p_h1": round(p_h1, 3),
                    "p_m15": round(p_m15, 3)
                },
                "engines": {
                    "M1_M3": diag_m1,
                    "M15_SNIPER": diag_sniper,
                    "SM1": diag_sm1,
                    "EEI": diag_eei
                },
                "open_positions": open_data,
                "breakeven_protection": "PERMANENTLY_DISABLED_BY_DESIGN"
            }
            write_telemetry_file(SYMBOL, telemetry)
        except Exception as e:
            pass

    # =========================================================================
    # MAIN EXECUTION LOOP
    # =========================================================================
    def run(self):
        log("=================================================================")
        log("🚀 GBP/USD QUAD-ENGINE PORTFOLIO IS LIVE & OPERATIONAL")
        log("   1. M1 + M3 Momentum Engine (Magic: 777201 | 2.0% Risk)")
        log("   2. SM1 Swing Alpha Engine (Magic: 777202 | 1.0% Risk | Conservative H1 Gate P>=0.52/<=0.48)")
        log("   3. M15 Sniper Pullback Engine (Combo H3 | Magic: 777250/777251 | 2.0% Risk)")
        log("   4. Early Expansion Ignition (EEI) Engine (Magic: 777285 | 1.0% Risk | Cutoff >= 0.30, M1 Edge >= 52%)")
        log("   Breakeven Protection: PERMANENTLY DISABLED BY DESIGN")
        log("=================================================================")

        if not initialize_mt5():
            log("CRITICAL: Failed to connect to MetaTrader 5.")
            return

        is_first_run = True
        while True:
            try:
                now_utc = datetime.now(timezone.utc)
                quick_bars = fetch_candles(SYMBOL, timeframe=mt5.TIMEFRAME_M15, count=2)
                if quick_bars is None or len(quick_bars) < 2:
                    time.sleep(10)
                    continue

                quick_bars['time'] = pd.to_datetime(quick_bars['time'], utc=True)
                latest_bar_t = quick_bars['time'].iloc[-1]
                is_new_bar = (latest_bar_t != self.last_evaluated_bar_time) or is_first_run

                if is_new_bar:
                    is_first_run = False
                    self.last_evaluated_bar_time = latest_bar_t

                    bars = fetch_candles(SYMBOL, timeframe=mt5.TIMEFRAME_M15, count=450)
                    if bars is None or len(bars) < 60:
                        time.sleep(10)
                        continue

                    bars['time'] = pd.to_datetime(bars['time'], utc=True)

                    # ATR 14 in pips
                    tr = np.maximum(bars['high'] - bars['low'], np.maximum(abs(bars['high'] - bars['close'].shift(1)), abs(bars['low'] - bars['close'].shift(1))))
                    atr_pips = float(tr.rolling(14).mean().iloc[-1] * 10000.0)

                    acc = mt5.account_info()
                    equity = float(acc.equity) if acc else 10000.0
                    spot_price = bars['close'].iloc[-1]

                    # Compute SM1 full features
                    df_sm1 = self.compute_sm1_features(bars)
                    last_s = df_sm1.iloc[-1]
                    X_bar_sm1 = df_sm1.iloc[[-1]][self.sm1_features]

                    prob_long = float(self.sm1_long.predict(X_bar_sm1)[0])
                    prob_short = float(self.sm1_short.predict(X_bar_sm1)[0])

                    df_m3 = pd.DataFrame({
                        'us_de_2y_spread_z252': [float(last_s.get('us_2y_z252', 0.0))],
                        'dxy_ret_1d': [float(last_s.get('dxy_ret_1d', 0.0))],
                        'vix_z': [float(last_s.get('vix_z', 0.0))]
                    })
                    m3_macro_prob = float(self.sm3_model.predict_proba(df_m3[self.sm3_features])[0, 1])

                    p_m1_arr = compute_ml_probabilities(bars, SYMBOL, timeframe="M15")
                    p_m1 = float(p_m1_arr[-1]) if len(p_m1_arr) > 0 else 0.50
                    p_m3_l_arr = compute_model3_probabilities(bars, SYMBOL, direction=1, timeframe="M15")
                    p_m3_l = float(p_m3_l_arr[-1]) if len(p_m3_l_arr) > 0 else 0.50
                    p_m3_s_arr = compute_model3_probabilities(bars, SYMBOL, direction=-1, timeframe="M15")
                    p_m3_s = float(p_m3_s_arr[-1]) if len(p_m3_s_arr) > 0 else 0.50

                    is_l_sweep = bool(last_s.get('is_long_sweep', 0))
                    is_s_sweep = bool(last_s.get('is_short_sweep', 0))

                    # Compute Multi-Timeframe Features for Sniper
                    mtf_df = self.compute_mtf_live_slice()
                    latest_mtf_row = mtf_df.iloc[-1]

                    p_d1 = float(self.mtf_bundle["clf_d1"].predict_proba(latest_mtf_row[self.mtf_bundle["d1_features"]].values.reshape(1, -1))[0, 1])
                    p_h4 = float(self.mtf_bundle["clf_h4"].predict_proba(latest_mtf_row[self.mtf_bundle["h4_features"]].values.reshape(1, -1))[0, 1])
                    p_h1 = float(self.mtf_bundle["clf_h1"].predict_proba(latest_mtf_row[self.mtf_bundle["h1_features"]].values.reshape(1, -1))[0, 1])
                    p_m15 = float(self.mtf_bundle["clf_m15"].predict_proba(latest_mtf_row[self.mtf_bundle["m15_features"]].values.reshape(1, -1))[0, 1])

                    d1_dir = "BULL" if p_d1 >= 0.50 else "BEAR"
                    h4_dir = "BULL" if p_h4 >= 0.50 else "BEAR"
                    h1_dir = "BULL" if p_h1 >= 0.50 else "BEAR"
                    m15_dir = "BULL" if p_m15 >= 0.50 else "BEAR"
                    mtf_state = f"{d1_dir}_{h4_dir}_{h1_dir}_{m15_dir}"

                    self._cached_telemetry = (bars, p_m1, p_m3_l, prob_long, prob_short, m3_macro_prob, p_h1, p_m15, atr_pips, is_l_sweep, is_s_sweep, mtf_state, p_d1, p_h4)
                    self._cached_bars = bars

                    log(f"Bar {latest_bar_t.strftime('%H:%M')} | Spot: {spot_price:.5f} | ATR: {atr_pips:.1f}p | M1: {p_m1:.3f} | SM1 L:{prob_long:.3f} S:{prob_short:.3f} | MTF: {mtf_state}")

                    # 1. Evaluate M1+M3 Momentum Engine (Conservative M15 Sniper Gate P>=0.52/<=0.48)
                    self.evaluate_m1_m3(bars, atr_pips, now_utc, equity, p_m15)

                    # 2. Evaluate SM1 Swing Alpha Engine (Conservative H1 Gate P>=0.52/<=0.48)
                    self.evaluate_sm1(df_sm1, atr_pips, now_utc, equity, p_h1)

                    # 3. Evaluate M15 Sniper Pullback Engine (Combo H3 Option 4)
                    self.evaluate_sniper(latest_mtf_row, spot_price, p_m1, p_m3_l, p_m3_s, m3_macro_prob, now_utc, equity)

                    # 4. Evaluate Early Expansion Ignition (EEI) Active Engine (Cutoff >= 0.30, M1 Edge >= 52%)
                    self.evaluate_eei(bars, now_utc, equity)
                else:
                    # Intrabar fast position check
                    if hasattr(self, "_cached_bars") and any(self.active_tickets.values()):
                        acc = mt5.account_info()
                        equity = float(acc.equity) if acc else 10000.0
                        atr_pips = self._cached_telemetry[8]
                        p_m15 = self._cached_telemetry[7]
                        self.evaluate_m1_m3(self._cached_bars, atr_pips, now_utc, equity, p_m15)

                # Export Telemetry
                if hasattr(self, "_cached_telemetry"):
                    c = self._cached_telemetry
                    self.export_telemetry(c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10], c[11], p_d1=c[12], p_h4=c[13])

                time.sleep(10)

            except Exception as e:
                log(f"Loop Exception: {e}")
                time.sleep(10)

GBPUSDTripleEngine = GBPUSDQuadEngine

if __name__ == "__main__":
    bot = GBPUSDQuadEngine()
    bot.run()
