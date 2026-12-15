"""
EUR/USD Autonomous Production Trading Engine (Triple Engine Portfolio)
======================================================================
Sub-Engines Active:
  1. M1 + M3 Momentum Engine (Magic: 777301)
     - Fast trend continuation / breakout on M15
     - Signal: P(M1) >= 0.55 (Bull) / <= 0.45 (Bear) gated by M3 Macro Gate (>= 0.40)
     - Session Window: 08:00 - 16:00 UTC (London Core & NY Overlap)
     - Dyn ATR SL: 1.5x | Dyn ATR TP: 2.5x | Max Hold: 16 bars (4h)
     - Risk: 1.0%
  2. SM1 Swing Alpha Engine (Magic: 777302)
     - Institutional swing expansion on M15
     - Signal: 20-bar extreme sweep + P(SM1) >= 0.20 + SM3 Macro Gate >= 0.50
     - Active Hours: 06:00 - 18:00 UTC (London + NY Core)
     - Dyn ATR SL: 1.2x + 2.0p | Dyn ATR TP: 1.7x | Max Hold: 32 bars (8h)
     - Risk: 1.0%
  3. M15 Sniper Pullback Engine (Combo H3 - Magic: 777350 Mkt / 777351 Lmt)
     - Multi-Timeframe Trend Classifiers (D1, H4, H1, M15) Combo 1 & 2 Transitions
     - Overlays: M1 Trend Directional Match (P>=0.50) + Dual Macro (M3 >= 0.40, SM3 >= 0.50)
     - Option 4 Split Entry (Unified Targets):
         * Tranche 1: 1.0% Market Order (25p SL / 75p TP - R:R 1:3.0)
         * Tranche 2: 1.0% Buy/Sell Limit -3p Offset (22p SL / 78p TP - R:R 1:3.55)
     - Limit Timeout: 16 bars (4h) | Runaway Cancel: +25p | Max Hold: 80 bars (20h)
All Engines:
  - Breakeven Protection: PERMANENTLY DISABLED BY DESIGN
  - Single-Position Discipline per sub-engine (isolated by Magic Numbers)
  - Telemetry streamed to trading/telemetry_EURUSD.json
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
sys.path.insert(0, str(PROJECT_ROOT / "15m_system"))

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
from features.pairs.eurusd_features import calculate_eurusd_gate_regimes
from features.common.price_volatility import calculate_atr
from features.common.time_session import add_time_and_session_features, add_fix_countdowns
from features.gbpusd.swing_features import calculate_vwap
from trading.telemetry_writer import (
    write_telemetry_file, evaluate_m1_m3_diagnostics,
    evaluate_sniper_diagnostics, evaluate_sm1_diagnostics
)
from trading.eurusd_early_expansion_detector import EURUSDEarlyExpansionDetector
from trading.eurusd_liquidity_vacuum_strategy import (
    EURUSDLiquidityVacuumConfig,
    evaluate_live_eurusd_rates
)

SYMBOL = "EURUSD"
MAGIC_M1M3 = 777301
MAGIC_SM1 = 777302
MAGIC_SNIPER_MKT = 777350
MAGIC_SNIPER_LMT = 777351
MAGIC_EEI = 777385
MAGIC_VACUUM = 777390

ALL_MAGICS = [MAGIC_M1M3, MAGIC_SM1, MAGIC_SNIPER_MKT, MAGIC_SNIPER_LMT, MAGIC_EEI, MAGIC_VACUUM]

CONFIG_PATH = PROJECT_ROOT / "trading" / "dual_config.json"
TELEMETRY_PATH = PROJECT_ROOT / "trading" / "telemetry_EURUSD.json"
LOG_PATH = PROJECT_ROOT / "logs" / "eurusd_bot.log"
MACRO_PATH = PROJECT_ROOT / "15m_system" / "data" / "raw" / "macro_daily.csv"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

def log(msg: str):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] [EURUSD] {msg}"
    print(line)
    try:
        with open(LOG_PATH, "a", encoding="utf-8", errors="replace") as f:
            f.write(line + "\n")
    except Exception:
        pass

class EURUSDQuadEngine:
    def __init__(self):
        log("Initializing EUR/USD Autonomous Quint-Engine Portfolio (M1_M3, SM1, SNIPER, EEI, LIQUIDITY_VACUUM)...")
        self.load_models()
        now_ts = time.time()
        self.cooldowns = {
            "M1_M3": get_cooldown_expiry_timestamp(SYMBOL, MAGIC_M1M3, 900.0, "M1_M3"),
            "SM1": get_cooldown_expiry_timestamp(SYMBOL, MAGIC_SM1, 900.0, "SM1"),
            "SNIPER": get_cooldown_expiry_timestamp(SYMBOL, [MAGIC_SNIPER_MKT, MAGIC_SNIPER_LMT], 900.0, "SNIPER"),
            "EEI": get_cooldown_expiry_timestamp(SYMBOL, [MAGIC_EEI], 900.0, "EEI"),
            "VACUUM": get_cooldown_expiry_timestamp(SYMBOL, [MAGIC_VACUUM], 900.0, "VACUUM")
        }
        for eng, exp in self.cooldowns.items():
            if exp > now_ts:
                rem = exp - now_ts
                log(f"🛡️ Restored persistent cooldown for {eng}: {rem:.1f}s remaining.")

        self.active_tickets = {
            "M1_M3": None,
            "SM1": None,
            "SNIPER": None,
            "EEI": None,
            "VACUUM": None
        }
        self.last_evaluated_bar_time = None
        self.prev_sniper_state = None
        self.active_sniper_setup = None
        self.last_vacuum_diag = {}

    def load_models(self):
        log("Loading Production Models & Configuration...")
        models_dir = PROJECT_ROOT / "models" / "live"

        # 1. SM1 Swing Model & SM3 Gate Model
        sm1_path = PROJECT_ROOT / "15m_system" / "models" / "live" / "sm1_eurusd_17atr.pkl"
        sm3_path = PROJECT_ROOT / "15m_system" / "models" / "live" / "sm3_eurusd_gate.pkl"
        cfg_path = PROJECT_ROOT / "15m_system" / "models" / "live" / "eurusd_sm1_sm3_config.pkl"

        self.sm1_model = pickle.load(open(sm1_path, "rb"))
        self.sm3_model = pickle.load(open(sm3_path, "rb"))
        self.sm_config = pickle.load(open(cfg_path, "rb"))
        self.sm1_features = self.sm_config["sm1_features"]
        self.sm3_features = self.sm_config["sm3_features"]

        # 2. MTF 5-Tier Hybrid Classifiers for M15 Sniper (12Y Trained)
        mtf_bundle_path = models_dir / "EURUSD_MTF_models.joblib"
        self.mtf_bundle = joblib.load(mtf_bundle_path)

        # 3. Base Historical Features for Dynamic MTF Resampling
        parquet_path = PROJECT_ROOT / "data" / "processed" / "eurusd_mtf_features.parquet"
        self.base_df = pd.read_parquet(parquet_path)
        self.base_df["time"] = pd.to_datetime(self.base_df["time"], utc=True)
        self.base_df.sort_values("time", inplace=True)
        self.base_df.reset_index(drop=True, inplace=True)

        # 4. Early Expansion Ignition (EEI) Active Mode Engine (Cutoff >= 0.30, M1 Edge >= 52%)
        self.eei_detector = EURUSDEarlyExpansionDetector(threshold=0.30, m1_edge_threshold=52.0)

        # 5. First-Principles Post-Fix Liquidity Vacuum & 3-Part Exhaustion Config (73.8% WR, 2.07 PF)
        self.vacuum_cfg = EURUSDLiquidityVacuumConfig()

        log(f"All models loaded successfully (including EEI & Liquidity Vacuum). Base 5-Tier dataset: {len(self.base_df):,} bars.")

    def get_config(self) -> dict:
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                return json.load(f).get("EURUSD", {})
        except Exception as e:
            log(f"Config read error: {e}")
            return {}

    def compute_sm_features(self, df_m15: pd.DataFrame) -> pd.DataFrame:
        """Computes SM1 and SM3 institutional features for EUR/USD."""
        df = df_m15.copy()
        df.rename(columns={
            "time": "Time", "open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"
        }, inplace=True)
        if "Volume" not in df.columns and "tick_volume" in df.columns:
            df["Volume"] = df["tick_volume"]
        df.set_index("Time", inplace=True)

        df_daily = pd.read_csv(MACRO_PATH, index_col='Date', parse_dates=True)
        df_daily.index = pd.to_datetime(df_daily.index, utc=True).astype(df.index.dtype)
        df_daily = calculate_eurusd_gate_regimes(df_daily)
        df_daily_lagged = df_daily.shift(1)
        df_daily_lagged.index = df_daily_lagged.index.astype(df.index.dtype)

        macro_cols = ['us_de_2y_spread_z252', 'us_de_2y_spread_chg20', 'policy_path_gap', 'surprise_gap']
        df_merged = pd.merge_asof(df, df_daily_lagged[macro_cols], left_index=True, right_index=True, direction='backward')
        df_merged[macro_cols] = df_merged[macro_cols].ffill().fillna(0)

        df_merged['atr_15'] = calculate_atr(df_merged, period=14)
        df_merged['atr_ratio'] = df_merged['atr_15'] / (df_merged['atr_15'].rolling(96).mean() + 1e-9)
        df_merged['atr_4h'] = df_merged['High'].rolling(16).max() - df_merged['Low'].rolling(16).min()
        df_merged['volatility_ratio'] = df_merged['atr_15'] / (df_merged['atr_4h'] + 1e-9)

        rolling_mean = df_merged['Close'].rolling(20).mean()
        rolling_std = df_merged['Close'].rolling(20).std()
        upper_bb = rolling_mean + (2 * rolling_std)
        lower_bb = rolling_mean - (2 * rolling_std)
        df_merged['bb_width'] = (upper_bb - lower_bb) / (rolling_mean + 1e-9)
        df_merged['bb_width_z'] = (df_merged['bb_width'] - df_merged['bb_width'].rolling(100).mean()) / (df_merged['bb_width'].rolling(100).std() + 1e-9)
        df_merged['is_compressed'] = np.where(df_merged['bb_width_z'] < -1.2, 1, 0)

        df_merged['ema_200'] = df_merged['Close'].ewm(span=200, adjust=False).mean()
        df_merged['dist_ema_200'] = (df_merged['Close'] - df_merged['ema_200']) / (df_merged['atr_15'] + 1e-9)

        df_merged['asian_high'] = df_merged['High'].rolling(32).max()
        df_merged['asian_low'] = df_merged['Low'].rolling(32).min()
        asian_range = df_merged['asian_high'] - df_merged['asian_low']
        df_merged['asian_range_z'] = (asian_range - asian_range.rolling(96 * 30, min_periods=10).mean()) / (asian_range.rolling(96 * 30, min_periods=10).std() + 1e-9)

        df_merged = add_time_and_session_features(df_merged)
        df_merged = add_fix_countdowns(df_merged)

        bar_range = (df_merged['High'] - df_merged['Low']).replace(0, 1e-9)
        body = abs(df_merged['Close'] - df_merged['Open'])
        upper_wick = df_merged['High'] - df_merged[['Open', 'Close']].max(axis=1)
        lower_wick = df_merged[['Open', 'Close']].min(axis=1) - df_merged['Low']

        df_merged['lower_wick_ratio'] = lower_wick / bar_range
        df_merged['upper_wick_ratio'] = upper_wick / bar_range
        df_merged['body_ratio'] = body / bar_range
        df_merged['close_loc'] = (df_merged['Close'] - df_merged['Low']) / bar_range

        df_merged['swing_high_20'] = df_merged['High'].rolling(20).max().shift(1)
        df_merged['swing_low_20'] = df_merged['Low'].rolling(20).min().shift(1)
        df_merged['sweep_high_reject'] = np.where((df_merged['High'] > df_merged['swing_high_20']) & (df_merged['Close'] < df_merged['swing_high_20']), 1, 0)
        df_merged['sweep_low_reject'] = np.where((df_merged['Low'] < df_merged['swing_low_20']) & (df_merged['Close'] > df_merged['swing_low_20']), 1, 0)

        df_merged['dist_daily_vwap'] = calculate_vwap(df_merged)

        delta = df_merged['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        df_merged['rsi_14'] = 100 - (100 / (1 + gain / (loss + 1e-9)))

        df_merged['mtf_momentum_1h'] = (df_merged['Close'] - df_merged['Close'].shift(4)) / (df_merged['atr_15'] + 1e-9)
        df_merged['mtf_momentum_4h'] = (df_merged['Close'] - df_merged['Close'].shift(16)) / (df_merged['atr_15'] + 1e-9)

        direction = np.sign(df_merged['Close'] - df_merged['Open'])
        vol_press = direction * df_merged['Volume']
        df_merged['cvd_ratio'] = vol_press.rolling(16).sum() / (df_merged['Volume'].rolling(16).sum() + 1e-9)

        df_merged['dist_asian_hi'] = (df_merged['asian_high'] - df_merged['Close']) / (df_merged['atr_15'] + 1e-9)
        df_merged['dist_asian_lo'] = (df_merged['Close'] - df_merged['asian_low']) / (df_merged['atr_15'] + 1e-9)

        return df_merged

    def compute_mtf_live_slice(self) -> pd.DataFrame:
        """Constructs fresh multi-timeframe feature slice merging live MT5 candles with base 12Y dataset."""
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
    def evaluate_m1_m3(self, bars: pd.DataFrame, atr_pips: float, now_utc: datetime, equity: float, p_h1: float = 0.50):
        cfg = self.get_config()
        m1_cfg = cfg.get("M1_M3", {}) if isinstance(cfg.get("M1_M3"), dict) else {}
        is_active = m1_cfg.get("ENABLED", cfg.get("M1_ACTIVE", False))
        if not is_active:
            return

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

            if bars_held >= max_hold:
                log(f"[M1+M3 EXPIRY] Ticket #{pos.ticket} held {bars_held}/{max_hold} bars. Liquidating at market.")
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
                        
                tier2_exit = False
                if m1_cfg.get("ENABLE_ENHANCED_ALPHA_EXIT", True) and float_r >= float(m1_cfg.get("ALPHA_EXIT_TIER2_FLOAT_R", 1.0)):
                    buy_thr = float(m1_cfg.get("ALPHA_EXIT_TIER2_BUY_THR", 0.52))
                    sell_thr = float(m1_cfg.get("ALPHA_EXIT_TIER2_SELL_THR", 0.48))
                    if (is_buy and latest_p_m1 < buy_thr) or ((not is_buy) and latest_p_m1 > sell_thr):
                        tier2_exit = True
                        log(f"[M1+M3 ALPHA EXIT TIER 2] Ticket #{pos.ticket} secured +{float_r:.2f}R (+{gain_pips:.1f}p). M1 conviction decayed ({latest_p_m1:.1%}). Liquidating to secure gains.")

                tier1_exit = False
                if not tier2_exit and float_r >= float(m1_cfg.get("ALPHA_EXIT_MIN_R", 0.8)):
                    if (is_buy and latest_p_m1 < 0.50) or ((not is_buy) and latest_p_m1 > 0.50):
                        tier1_exit = True
                        log(f"[M1+M3 ALPHA EXIT TIER 1] Ticket #{pos.ticket} secured +{float_r:.2f}R (+{gain_pips:.1f}p). M1 conviction flipped adverse ({latest_p_m1:.1%}). Liquidating to lock profit.")

                if tier2_exit or tier1_exit:
                    close_mt5_position(pos.ticket)
                    self.cooldowns["M1_M3"] = activate_cooldown(SYMBOL, "M1_M3", cooldown_sec)
                    self.active_tickets["M1_M3"] = None
                    return
            return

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

        # Surgical Session Gate: 00:00 - 01:00 (Tokyo Open) + 05:00 - 16:30 (European / NY)
        # Bypasses 01:00-05:00 Asian mid-session chop and 08:00 London open auction churn
        h_utc = now_utc.hour
        if 1 <= h_utc <= 4 or h_utc == 8:
            return
        if not (h_utc == 0 or 5 <= h_utc <= 16):
            return

        # Extended US Macro News & NY Cash Open Blackout (12:15 - 13:30 UTC / 8:15 - 9:30 AM NY)
        if (h_utc == 12 and now_utc.minute >= 15) or (h_utc == 13 and now_utc.minute <= 30):
            return

        # Friday Pre-Liquidation Cutoff (15:30 NY prior to 15:45 NY auto-liquidation)
        if is_friday_pre_liquidation_cutoff(now_utc):
            return

        raw_cols = ["time", "open", "high", "low", "close", "volume"]
        bars_slice = bars[raw_cols].tail(450).copy()
        p_m1_arr = compute_ml_probabilities(bars_slice, SYMBOL, "M15")
        latest_p_m1 = float(p_m1_arr[-1]) if len(p_m1_arr) > 0 else 0.50

        long_thr = float(m1_cfg.get("LONG_THRESH", 0.55))
        short_thr = float(m1_cfg.get("SHORT_THRESH", 0.45))
        m3_thr = float(m1_cfg.get("M3_GATE_THRESH", 0.40))

        # Market Hours Guard: Weekend / Closed
        is_open, mkt_reason, _ = is_market_open(SYMBOL, now_utc)
        if not is_open:
            return

        long_candidate = (latest_p_m1 >= long_thr)
        short_candidate = (latest_p_m1 <= short_thr)

        if not (long_candidate or short_candidate):
            return

        trade_dir = 1 if long_candidate else -1
        p_m3_arr = compute_model3_probabilities(bars_slice, SYMBOL, direction=trade_dir, timeframe="M15")
        latest_p_m3 = float(p_m3_arr[-1]) if len(p_m3_arr) > 0 else 0.50

        if latest_p_m3 < m3_thr:
            log(f"[M1+M3 VETO] Vetoed by M3 Macro Gate: P(M3)={latest_p_m3:.3f} < {m3_thr:.2f}")
            return

        # Conservative H1 Directional Sniper Overlay Gate (P >= 0.52 for Long / P <= 0.48 for Short)
        if m1_cfg.get("ENABLE_H1_SNIPER_OVERLAY", True):
            h1_bull_thr = float(m1_cfg.get("H1_BULL_THRESH", 0.52))
            h1_bear_thr = float(m1_cfg.get("H1_BEAR_THRESH", 0.48))
            if long_candidate and p_h1 < h1_bull_thr:
                log(f"[M1+M3 VETO] Long momentum vetoed by H1 Sniper: P(H1)={p_h1:.3f} < {h1_bull_thr:.2f}")
                return
            if short_candidate and p_h1 > h1_bear_thr:
                log(f"[M1+M3 VETO] Short momentum vetoed by H1 Sniper: P(H1)={p_h1:.3f} > {h1_bear_thr:.2f}")
                return

        side = "BUY" if long_candidate else "SELL"
        log(f"⚡ M1+M3 MOMENTUM TRIGGER: {side} | P(M1): {latest_p_m1:.3f} | P(M3): {latest_p_m3:.3f} | P(H1): {p_h1:.3f}")

        tick = mt5.symbol_info_tick(SYMBOL)
        if not tick:
            return

        sl_mult = float(m1_cfg.get("SL_ATR_MULT", 1.5))
        tp_mult = float(m1_cfg.get("TP_ATR_MULT", 2.5))
        sl_pips = max(5.0, round(atr_pips * sl_mult, 1))
        tp_pips = max(8.0, round(atr_pips * tp_mult, 1))

        risk_pct = float(m1_cfg.get("RISK_PCT", cfg.get("RISK_M1", 1.0)))
        risk_dollars = equity * (risk_pct / 100.0)
        pip_val = 10.0
        lot = round(max(0.01, min(risk_dollars / (sl_pips * pip_val), 10.0)), 2)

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
            "comment": "ANT EURUSD M1+M3",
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
    def evaluate_sm1(self, df_sm: pd.DataFrame, atr_pips: float, now_utc: datetime, equity: float, p_h1: float = 0.50, p_h4: float = 0.50):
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
            max_hold = int(sm1_cfg.get("MAX_HOLD_BARS", 32))

            if bars_held >= max_hold:
                log(f"[SM1 EXPIRY] Ticket #{pos.ticket} held {bars_held}/{max_hold} bars (8h). Liquidating at market.")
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

        # Extended US Macro News & NY Cash Open Blackout (12:15 - 13:30 UTC / 8:15 - 9:30 AM NY)
        if (now_utc.hour == 12 and now_utc.minute >= 15) or (now_utc.hour == 13 and now_utc.minute <= 30):
            return

        last_row = df_sm.iloc[[-1]]
        last_s = df_sm.iloc[-1]

        is_l_sweep = bool(last_s.get('sweep_low_reject', 0))
        is_s_sweep = bool(last_s.get('sweep_high_reject', 0))

        if not (is_l_sweep or is_s_sweep):
            return

        # Inference for SM1 (3-class)
        X_bar = last_row[self.sm1_features].values
        p_sm1_all = self.sm1_model.predict(X_bar)[0]
        prob_long = float(p_sm1_all[1])
        prob_short = float(p_sm1_all[2])

        # Inference for SM3 (Expansion gate)
        X_sm3 = last_row[self.sm3_features].values
        sm3_prob = float(self.sm3_model.predict(X_sm3)[0])

        thr_sm1 = float(sm1_cfg.get("SM1_THRESH", 0.20))
        thr_sm3 = float(sm1_cfg.get("SM3_GATE_THRESH", 0.50))
        h_utc = now_utc.hour
        session_valid = (6 <= h_utc <= 18)
        if is_friday_pre_liquidation_cutoff(now_utc):
            session_valid = False

        long_sig = (is_l_sweep and prob_long >= thr_sm1 and sm3_prob >= thr_sm3 and session_valid)
        short_sig = (is_s_sweep and prob_short >= thr_sm1 and sm3_prob >= thr_sm3 and session_valid)

        if not (long_sig or short_sig):
            return

        # Dual Sniper Overlay Gate (H4 Leader + H1 Match)
        if sm1_cfg.get("ENABLE_DUAL_SNIPER_OVERLAY", True):
            h4_bull_thr = float(sm1_cfg.get("H4_BULL_THRESH", 0.52))
            h4_bear_thr = float(sm1_cfg.get("H4_BEAR_THRESH", 0.48))
            h1_bull_thr = float(sm1_cfg.get("H1_BULL_THRESH", 0.50))
            h1_bear_thr = float(sm1_cfg.get("H1_BEAR_THRESH", 0.50))

            if long_sig and (p_h4 < h4_bull_thr or p_h1 < h1_bull_thr):
                log(f"[SM1 VETO] Long sweep vetoed by Dual Sniper: P(H4)={p_h4:.3f} (Req >={h4_bull_thr:.2f}), P(H1)={p_h1:.3f} (Req >={h1_bull_thr:.2f})")
                return
            if short_sig and (p_h4 > h4_bear_thr or p_h1 > h1_bear_thr):
                log(f"[SM1 VETO] Short sweep vetoed by Dual Sniper: P(H4)={p_h4:.3f} (Req <={h4_bear_thr:.2f}), P(H1)={p_h1:.3f} (Req <={h1_bear_thr:.2f})")
                return

        side = "BUY" if long_sig else "SELL"
        log(f"🎯 SM1 SWING SIGNAL DETECTED: {side} | P(SM1): {prob_long if long_sig else prob_short:.3f} | P(SM3): {sm3_prob:.3f} | P(H4): {p_h4:.3f} | P(H1): {p_h1:.3f}")

        tick = mt5.symbol_info_tick(SYMBOL)
        if not tick:
            return

        sl_mult = float(sm1_cfg.get("SL_ATR_MULT", 1.2))
        sl_buf = float(sm1_cfg.get("SL_BUFFER_PIPS", 2.0))
        tp_mult = float(sm1_cfg.get("TP_ATR_MULT", 1.7))

        sl_pips = max(5.0, round(atr_pips * sl_mult + sl_buf, 1))
        tp_pips = max(8.0, round(atr_pips * tp_mult, 1))

        risk_pct = float(sm1_cfg.get("RISK_PCT", cfg.get("RISK_SM1", 1.0)))
        risk_dollars = equity * (risk_pct / 100.0)
        pip_val = 10.0
        lot = round(max(0.01, min(risk_dollars / (sl_pips * pip_val), 10.0)), 2)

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
            "comment": "ANT EURUSD SM1 Swing",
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

        # Manage active sniper limits & positions
        self.manage_sniper_setup()

        has_open_sniper = len([p for p in (mt5.positions_get(symbol=SYMBOL) or []) if p.magic in [MAGIC_SNIPER_MKT, MAGIC_SNIPER_LMT]]) > 0
        has_pending_sniper = len([o for o in (mt5.orders_get(symbol=SYMBOL) or []) if o.magic == MAGIC_SNIPER_LMT]) > 0

        if has_open_sniper or has_pending_sniper or (time.time() < self.cooldowns["SNIPER"]):
            self.prev_sniper_state = current_state
            return

        is_open, mkt_reason, _ = is_market_open(SYMBOL, now_utc)
        if not is_open:
            self.prev_sniper_state = current_state
            return

        # Extended US Macro News & NY Cash Open Blackout (12:15 - 13:30 UTC / 8:15 - 9:30 AM NY)
        if (now_utc.hour == 12 and now_utc.minute >= 15) or (now_utc.hour == 13 and now_utc.minute <= 30):
            self.prev_sniper_state = current_state
            return

        # Check Transition Triggers (Symmetric Elite 4 Engine)
        # 1. BULL_BULL_BULL -> M15 turn to BULL (Full Bullish Trend Alignment - Rank #1)
        trig_bull_bull_bull = (self.prev_sniper_state == "BULL_BULL_BULL_BEAR" and current_state == "BULL_BULL_BULL_BULL") and cfg.get("ENABLE_BULL_BULL_BULL_LONG", True)

        # 2. BEAR_BEAR_BEAR -> M15 turn to BEAR (Full Bearish Trend Alignment - Rank #2)
        trig_bear_bear_bear = (self.prev_sniper_state == "BEAR_BEAR_BEAR_BULL" and current_state == "BEAR_BEAR_BEAR_BEAR") and cfg.get("ENABLE_BEAR_BEAR_BEAR_SHORT", True)

        # 3. BULL_BULL_BEAR -> M15 turn to BULL (Shallow H1 Momentum Dip - Rank #3)
        trig_bull_bull_bear = (self.prev_sniper_state == "BULL_BULL_BEAR_BEAR" and current_state == "BULL_BULL_BEAR_BULL") and cfg.get("ENABLE_BULL_BULL_BEAR_LONG", True)

        # 4. BEAR_BEAR_BULL -> M15 turn to BEAR (Bear Trend Hourly Dip - Rank #4)
        trig_bear_bear_bull = (self.prev_sniper_state == "BEAR_BEAR_BULL_BULL" and current_state == "BEAR_BEAR_BULL_BEAR") and cfg.get("ENABLE_BEAR_BEAR_BULL_SHORT", True)

        # Unfavorable Knife Catching Transitions (Permanently Disabled)
        trig_bull_bear_bear = (self.prev_sniper_state == "BULL_BEAR_BEAR_BEAR" and current_state == "BULL_BEAR_BEAR_BULL") and cfg.get("ENABLE_BULL_BEAR_BEAR_LONG", False)
        trig_bear_bull_bull = (self.prev_sniper_state == "BEAR_BULL_BULL_BULL" and current_state == "BEAR_BULL_BULL_BEAR") and cfg.get("ENABLE_BEAR_BULL_BULL_SHORT", False)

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
        elif trig_bull_bear_bear:
            trade_side = "BUY"
            sig_name = "M15 Turn Long: BULL_BEAR_BEAR (Deep Daily Dip)"
        elif trig_bear_bull_bull:
            trade_side = "SELL"
            sig_name = "M15 Turn Short: BEAR_BULL_BULL (Bear Exhaustion Fade)"

        if trade_side:
            log(f"🎯 EUR/USD M15 SNIPER REVERSAL DETECTED: {sig_name}")

            # 0. Daily 200 EMA Wall Shield Filter (Prunes low-edge resistance/support traps)
            d1_200_dist = float(row.get("dist_d1_ema200_atr", 0.0))
            if cfg.get("ENABLE_D1_200_EMA_WALL_SHIELD", True):
                wall_buf = float(cfg.get("D1_200_EMA_WALL_BUFFER_ATR", 1.0))
                if trade_side == "BUY" and (-wall_buf <= d1_200_dist <= 0.0):
                    log(f"[SNIPER VETO] Daily 200 EMA Resistance Wall Trap: dist={d1_200_dist:.2f} ATR (pruning resistance trap)")
                    return
                if trade_side == "SELL" and (0.0 <= d1_200_dist <= wall_buf):
                    log(f"[SNIPER VETO] Daily 200 EMA Support Floor Trap: dist={d1_200_dist:.2f} ATR (64.7% Loss Trap)")
                    return

            # 1. Directional M1 Momentum Match: P(M1) >= 0.50 for BUY, <= 0.50 for SELL
            m1_thr = float(cfg.get("M1_MOMENTUM_THR", 0.50))
            m1_pass = (p_m1 >= m1_thr) if trade_side == "BUY" else (p_m1 <= (1.0 - m1_thr))

            # 2. Dual Macro Gates (Optional Confluence)
            m3_thr = float(cfg.get("M3_GATE_THRESH", 0.40))
            sm3_thr = float(cfg.get("SM3_GATE_THRESH", 0.0))
            p_m3 = p_m3_l if trade_side == "BUY" else p_m3_s
            m3_pass = (p_m3 >= m3_thr) and (p_sm3 >= sm3_thr)

            # 3. Session Gate: 09:00 to 16:30 UTC (Bypasses 07:00 London pre-open trap)
            h_utc = now_utc.hour
            m_utc = now_utc.minute
            time_decimal = h_utc + m_utc / 60.0
            session_start = float(cfg.get("SESSION_START_UTC", 9))
            session_end = float(cfg.get("SESSION_END_UTC", 16)) + float(cfg.get("SESSION_END_MIN_UTC", 30)) / 60.0
            session_pass = (session_start <= time_decimal <= session_end)

            if not session_pass:
                log(f"[SNIPER VETO] Outside active session window ({h_utc:02d}:{m_utc:02d} UTC - Core: 09:00-16:30)")
            elif not m1_pass:
                log(f"[SNIPER VETO] M1 Momentum filter failed: P(M1)={p_m1:.3f} (Required: {'≥' if trade_side=='BUY' else '≤'} {m1_thr:.2f})")
            elif not m3_pass:
                log(f"[SNIPER VETO] Dual Macro Gates failed: P(M3)={p_m3:.3f} (Req ≥{m3_thr:.2f}), P(SM3)={p_sm3:.3f} (Req ≥{sm3_thr:.2f})")
            else:
                atr_val = float(row.get("atr_15", 0.00085))
                self.execute_sniper_split_entry(p0, trade_side, sig_name, equity, cfg, atr_val=atr_val)

        self.prev_sniper_state = current_state

    def execute_sniper_split_entry(self, p0: float, side: str, sig_name: str, equity: float, cfg: dict, atr_val: float = 0.00085):
        tick = mt5.symbol_info_tick(SYMBOL)
        if not tick:
            return

        target_mode = cfg.get("TARGET_MODE", "DYNAMIC_ATR")
        if target_mode == "DYNAMIC_ATR":
            atr_pips = atr_val * 10000.0
            sl_mult = float(cfg.get("SL_ATR_MULT", 1.5))
            tp_mult = float(cfg.get("TP_ATR_MULT", 4.5))
            lmt_mult = float(cfg.get("LIMIT_ATR_MULT", 0.5))
            sl_pips_mkt = max(5.0, round(sl_mult * atr_pips, 1))
            tp_pips_mkt = max(15.0, round(tp_mult * atr_pips, 1))
            sl_pips_lmt = max(5.0, round((sl_mult * 0.9) * atr_pips, 1))
            tp_pips_lmt = max(15.0, round((tp_mult * 1.05) * atr_pips, 1))
            lmt_offset = max(2.0, round(lmt_mult * atr_pips, 1))
        else:
            sl_pips_mkt = float(cfg.get("SL_PIPS_MKT", 15.0))
            tp_pips_mkt = float(cfg.get("TP_PIPS_MKT", 45.0))
            sl_pips_lmt = float(cfg.get("SL_PIPS_LMT", 13.0))
            tp_pips_lmt = float(cfg.get("TP_PIPS_LMT", 47.0))
            lmt_offset = float(cfg.get("LIMIT_OFFSET_PIPS", 2.0))
            tp_pips_lmt = float(cfg.get("TP_PIPS_LMT", 78.0))
            lmt_offset = float(cfg.get("LIMIT_OFFSET_PIPS", 3.0))

        risk_mkt_dollars = equity * (float(cfg.get("RISK_PCT_MKT", 1.0)) / 100.0)
        risk_lmt_dollars = equity * (float(cfg.get("RISK_PCT_LMT", 1.0)) / 100.0)

        pip_val = 10.0 # Standard lot pip value for EUR/USD is $10.00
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
        sl_price = round(p0 - (sl_pips_mkt / 10000.0), 5) if is_buy else round(p0 + (sl_pips_mkt / 10000.0), 5)
        tp_price = round(p0 + (tp_pips_mkt / 10000.0), 5) if is_buy else round(p0 - (tp_pips_mkt / 10000.0), 5)
        lmt_price = round(p0 - (lmt_offset / 10000.0), 5) if is_buy else round(p0 + (lmt_offset / 10000.0), 5)

        log(f"⚡ FIRING EUR/USD SNIPER OPTION 4 SPLIT ENTRY (COMBO H3): {sig_name}")
        log(f"   Side: {side} | P0: {p0:.5f} | Unified SL: {sl_price:.5f} | Unified TP: {tp_price:.5f}")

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
            "comment": "ANT EUR Sniper Mkt (1%)",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": get_filling_mode(SYMBOL),
        }
        res_mkt = send_guarded_entry_order(mkt_req, log)
        mkt_ticket = res_mkt.order if (res_mkt and res_mkt.retcode == mt5.TRADE_RETCODE_DONE) else None
        if mkt_ticket:
            log(f"   ✅ Sniper Tranche 1 (Market 1%) FILLED! Ticket #{mkt_ticket} @ {mkt_price:.5f}")
        else:
            log(f"   ❌ Sniper Tranche 1 FAILED: {getattr(res_mkt, 'comment', 'Unknown')}")

        # Tranche 2: Limit Order (1.0% Risk, -3p Pullback)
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
            "comment": "ANT EUR Sniper Lmt (1%)",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": get_filling_mode(SYMBOL),
        }
        res_lmt = send_guarded_entry_order(lmt_req, log)
        lmt_ticket = res_lmt.order if (res_lmt and res_lmt.retcode == mt5.TRADE_RETCODE_DONE) else None
        if lmt_ticket:
            log(f"   🎯 Sniper Tranche 2 ({side} Limit 1%) PLACED! Order #{lmt_ticket} @ {lmt_price:.5f} (R:R 1:3.55)")
        else:
            log(f"   ❌ Sniper Tranche 2 FAILED: {getattr(res_lmt, 'comment', 'Unknown')}")

        self.active_sniper_setup = {
            "p0": p0,
            "side": side,
            "start_time": time.time(),
            "lmt_ticket": lmt_ticket,
            "mkt_ticket": mkt_ticket
        }

    def manage_sniper_setup(self):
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

            runaway_thr = float(cfg.get("RUNAWAY_CANCEL_PIPS", 25.0))
            max_wait_bars = int(cfg.get("LIMIT_MAX_WAIT_BARS", 16))

            if runaway_pips >= runaway_thr:
                log(f"[SNIPER CANCEL LIMIT] Price surged +{runaway_pips:.1f}p toward TP. Cancelling Limit #{pending_limits[0].ticket}.")
                mt5.order_send({"action": mt5.TRADE_ACTION_REMOVE, "order": pending_limits[0].ticket})
            elif bars_waited >= max_wait_bars:
                log(f"[SNIPER EXPIRE LIMIT] Limit waited {bars_waited}/{max_wait_bars} bars without fill. Cancelling Limit #{pending_limits[0].ticket}.")
                mt5.order_send({"action": mt5.TRADE_ACTION_REMOVE, "order": pending_limits[0].ticket})

        # Max-Hold Position Management (80 bars / 20 hours)
        max_hold = int(cfg.get("MAX_HOLD_BARS", 80))
        cd_bars = int(cfg.get("POST_EXIT_COOLDOWN_BARS", 1))

        if positions:
            self.active_tickets["SNIPER"] = positions[0].ticket
            tick = mt5.symbol_info_tick(SYMBOL)
            cur_ts = tick.time if (tick and tick.time > 0) else time.time()
            for pos in positions:
                elapsed_sec = get_position_elapsed_seconds(pos, cur_ts)
                bars_held = int(elapsed_sec // 900)
                if bars_held >= max_hold:
                    log(f"[SNIPER EXPIRY] Position #{pos.ticket} held {bars_held}/{max_hold} bars (20h). Liquidating at market.")
                    close_mt5_position(pos.ticket)
                    cooldown_sec = cd_bars * 900
                    self.cooldowns["SNIPER"] = activate_cooldown(SYMBOL, "SNIPER", cooldown_sec)
                    self.active_tickets["SNIPER"] = None
        elif self.active_tickets.get("SNIPER") is not None:
            closed_ticket = self.active_tickets["SNIPER"]
            cooldown_sec = cd_bars * 900
            self.cooldowns["SNIPER"] = activate_cooldown(SYMBOL, "SNIPER", cooldown_sec)
            expiry_t = datetime.fromtimestamp(self.cooldowns["SNIPER"]).strftime("%H:%M:%S")
            log(f"⏸️ [SNIPER COOLDOWN ACTIVATED] Position #{closed_ticket} closed (TP/SL). Post-exit cooldown active for {cd_bars} bar ({cooldown_sec//60} min) until {expiry_t}.")
            self.active_tickets["SNIPER"] = None

    # =========================================================================
    # 4. SUB-ENGINE 4: EARLY EXPANSION IGNITION (EEI) ACTIVE ENGINE (MAGIC: 777385)
    # =========================================================================
    def evaluate_eei(self, bars: pd.DataFrame, now_utc: datetime, equity: float):
        cfg = self.get_config().get("EEI_EARLY_IGNITION", {})
        if not cfg.get("ENABLED", True):
            return

        # [NEW] NY Afternoon Deadzone Block (16:00 - 19:00 UTC)
        if 16 <= now_utc.hour < 19:
            return

        # [NEW] Extended US Macro News & NY Cash Open Blackout (12:15 - 13:30 UTC / 8:15 - 9:30 AM NY)
        if (now_utc.hour == 12 and now_utc.minute >= 15) or (now_utc.hour == 13 and now_utc.minute <= 30):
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
        self.eei_detector.enable_dual_confluence = bool(cfg.get("ENABLE_DUAL_CONFLUENCE", True))
        self.eei_detector.d1_thresh = float(cfg.get("D1_THRESH", 0.50))
        self.eei_detector.h4_thresh = float(cfg.get("H4_THRESH", 0.50))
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
            pip_val_per_lot = 10.0 # $10 per pip per lot on EURUSD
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
                "comment": f"ANT EUR EEI ({risk_pct}%)",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": get_filling_mode(SYMBOL),
            }

            res = send_guarded_entry_order(req, log)
            if res and res.retcode == mt5.TRADE_RETCODE_DONE:
                log(f"⚡ EXECUTION SUCCESS [EEI]: {side} {lot} lots @ {entry_price:.5f} | SL: {sl:.5f} ({sl_pips:.1f}p) | TP: {tp:.5f} | P(3.5ATR)={eval_res['prob']:.3f} | M1 Edge={eval_res['m1_edge']:.1f}% | Ticket #{res.order}")
                self.active_tickets["EEI"] = res.order
                self.eei_detector.mark_swing_signaled(eval_res["swing_origin_time"])
            else:
                err = res.comment if res else mt5.last_error()
                log(f"❌ EXECUTION FAILED [EEI]: {err}")

    # =========================================================================
    # 5. SUB-ENGINE 5: FIRST-PRINCIPLES POST-FIX LIQUIDITY VACUUM SNIPER (MAGIC: 777390)
    # =========================================================================
    def evaluate_liquidity_vacuum(self, bars: pd.DataFrame, now_utc: datetime, equity: float):
        """
        First-Principles Post-Fix Liquidity Vacuum & 3-Part Exhaustion Strategy
        Validated 2022-2026: 73.8% Win Rate, 2.07 Profit Factor (71.2% WR / 1.97 PF Blind OOS)
        Active Window: Hours 16, 18, 19, 20 UTC | TP: 0.80x ATR14 | SL: 1.15x ATR14 | Max Hold: 16 bars (4h)
        """
        cfg = self.get_config().get("LIQUIDITY_VACUUM", {})
        if not cfg.get("ENABLED", True):
            return

        positions = [p for p in (mt5.positions_get(symbol=SYMBOL) or []) if p.magic == MAGIC_VACUUM]
        cd_bars = int(cfg.get("POST_EXIT_COOLDOWN_BARS", 1))
        cooldown_sec = cd_bars * 900
        max_hold = int(cfg.get("MAX_HOLD_BARS", 16))

        if positions:
            pos = positions[0]
            self.active_tickets["VACUUM"] = pos.ticket
            tick = mt5.symbol_info_tick(SYMBOL)
            cur_ts = tick.time if (tick and tick.time > 0) else time.time()
            elapsed_sec = get_position_elapsed_seconds(pos, cur_ts)
            bars_held = int(elapsed_sec // 900)

            if bars_held >= max_hold:
                log(f"[VACUUM EXPIRY] Ticket #{pos.ticket} held {bars_held}/{max_hold} bars (4h). Liquidating at market.")
                close_mt5_position(pos.ticket)
                self.cooldowns["VACUUM"] = activate_cooldown(SYMBOL, "VACUUM", cooldown_sec)
                self.active_tickets["VACUUM"] = None
            return
        elif self.active_tickets.get("VACUUM") is not None:
            closed_ticket = self.active_tickets["VACUUM"]
            self.cooldowns["VACUUM"] = activate_cooldown(SYMBOL, "VACUUM", cooldown_sec)
            expiry_t = datetime.fromtimestamp(self.cooldowns["VACUUM"]).strftime("%H:%M:%S")
            log(f"⏸️ [VACUUM COOLDOWN ACTIVATED] Position #{closed_ticket} closed (TP/SL). Post-exit cooldown active for {cd_bars} bar ({cooldown_sec//60} min) until {expiry_t}.")
            self.active_tickets["VACUUM"] = None

        if time.time() < self.cooldowns["VACUUM"]:
            return

        is_open, mkt_reason, _ = is_market_open(SYMBOL, now_utc)
        if not is_open:
            return

        # Evaluate 3-Part Exhaustion Law on latest closed M15 bars
        vac_eval = evaluate_live_eurusd_rates(bars, live_spread_pips=None, cfg=self.vacuum_cfg)
        self.last_vacuum_diag = vac_eval

        if not vac_eval.get("has_signal", False):
            return

        side = "BUY" if int(vac_eval.get("direction", 0)) == 1 else "SELL"
        is_buy = (side == "BUY")
        tick = mt5.symbol_info_tick(SYMBOL)
        if not tick:
            return

        entry_price = tick.ask if is_buy else tick.bid
        tp_pips = float(vac_eval.get("tp_pips", 4.5))
        sl_pips = float(vac_eval.get("sl_pips", 6.5))

        risk_pct = float(cfg.get("RISK_PCT", 1.0))
        risk_dollars = equity * (risk_pct / 100.0)
        pip_val_per_lot = 10.0
        lot = round(max(0.01, min(risk_dollars / (max(4.0, sl_pips) * pip_val_per_lot), 10.0)), 2)

        sl = round(entry_price - (sl_pips / 10000.0), 5) if is_buy else round(entry_price + (sl_pips / 10000.0), 5)
        tp = round(entry_price + (tp_pips / 10000.0), 5) if is_buy else round(entry_price - (tp_pips / 10000.0), 5)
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
            "magic": MAGIC_VACUUM,
            "comment": f"ANT EUR Vacuum ({risk_pct}%)",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": get_filling_mode(SYMBOL),
        }

        res = send_guarded_entry_order(req, log)
        if res and res.retcode == mt5.TRADE_RETCODE_DONE:
            log(
                f"⚡ EXECUTION SUCCESS [LIQUIDITY VACUUM]: {side} {lot} lots @ {entry_price:.5f} | "
                f"SL: {sl:.5f} ({sl_pips:.1f}p) | TP: {tp:.5f} ({tp_pips:.1f}p) | "
                f"BB_Z={vac_eval['bb_z']:.2f} RSI3={vac_eval['rsi3']:.1f} Disp8={vac_eval['disp8_atr']:.2f} | Ticket #{res.order}"
            )
            self.active_tickets["VACUUM"] = res.order
        else:
            err = res.comment if res else mt5.last_error()
            log(f"❌ EXECUTION FAILED [LIQUIDITY VACUUM]: {err}")

    # =========================================================================
    # TELEMETRY EXPORT
    # =========================================================================
    def export_telemetry(self, p_m1: float, p_m3_l: float, p_m3_s: float, p_sm1_l: float, p_sm1_s: float,
                         p_sm3: float, p_h1: float, p_h4: float, atr_pips: float, is_l_sweep: bool, is_s_sweep: bool,
                         mtf_state: str):
        try:
            positions = mt5.positions_get(symbol=SYMBOL) or []
            orders = mt5.orders_get(symbol=SYMBOL) or []
            open_data = []
            tick = mt5.symbol_info_tick(SYMBOL)
            cur_ts = tick.time if (tick and tick.time > 0) else time.time()

            for p in positions:
                is_buy = (p.type == mt5.ORDER_TYPE_BUY)
                gain_pips = (p.price_current - p.price_open) * 10000.0 if is_buy else (p.price_open - p.price_current) * 10000.0
                e_name = (
                    "M1+M3 Momentum" if p.magic == MAGIC_M1M3 else
                    ("SM1 Swing Alpha" if p.magic == MAGIC_SM1 else
                    ("Sniper Market" if p.magic == MAGIC_SNIPER_MKT else
                    ("Sniper Limit" if p.magic == MAGIC_SNIPER_LMT else
                    ("EEI Early Expansion" if p.magic == MAGIC_EEI else
                    ("Liquidity Vacuum Sniper" if p.magic == MAGIC_VACUUM else "Other")))))
                )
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
            cd_eei_rem = max(max(0.0, self.cooldowns["EEI"] - time.time()), get_remaining_cooldown(SYMBOL, [MAGIC_EEI], 900.0, "EEI"))
            cd_eei = cd_eei_rem > 0
            cd_vac_rem = max(max(0.0, self.cooldowns["VACUUM"] - time.time()), get_remaining_cooldown(SYMBOL, [MAGIC_VACUUM], 900.0, "VACUUM"))
            cd_vac = cd_vac_rem > 0

            pos_m1 = [p for p in open_data if p.get("magic") == MAGIC_M1M3]
            pos_sn = [p for p in open_data if p.get("magic") in [MAGIC_SNIPER_MKT, MAGIC_SNIPER_LMT]]
            pos_sm = [p for p in open_data if p.get("magic") == MAGIC_SM1]
            pos_eei = [p for p in open_data if p.get("magic") == MAGIC_EEI]
            pos_vac = [p for p in open_data if p.get("magic") == MAGIC_VACUUM]
            orders_sn = [o for o in open_data if o.get("magic") == MAGIC_SNIPER_LMT]

            diag_m1 = evaluate_m1_m3_diagnostics(
                SYMBOL, cfg.get("M1_M3", {}), now_utc, p_m1, max(p_m3_l, p_m3_s),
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
            diag_eei = {
                "name": f"{SYMBOL} EEI Early Expansion",
                "status": "IN_POSITION" if pos_eei else ("COOLDOWN" if cd_eei else "SCANNING"),
                "side": pos_eei[0]["side"] if pos_eei else "FLAT",
                "primary_blocker": f"Active #{pos_eei[0]['ticket']}" if pos_eei else (f"Cooldown active ({int(cd_eei_rem//60)}m rem)" if cd_eei else "Scanning M15 Closes"),
                "active_trade": pos_eei[0] if pos_eei else None
            }
            diag_vac = {
                "name": f"{SYMBOL} Post-Fix Liquidity Vacuum (73.8% WR / 2.07 PF)",
                "status": "IN_POSITION" if pos_vac else ("COOLDOWN" if cd_vac else ("SCANNING" if now_utc.hour in (16, 18, 19, 20) else "OFF_SESSION")),
                "side": pos_vac[0]["side"] if pos_vac else "FLAT",
                "primary_blocker": (
                    f"Active #{pos_vac[0]['ticket']}" if pos_vac else
                    (f"Cooldown active ({int(cd_vac_rem//60)}m rem)" if cd_vac else
                    ("Scanning 3-Part Exhaustion" if now_utc.hour in (16, 18, 19, 20) else "Awaiting Post-Fix Vacuum (16, 18-20 UTC)"))
                ),
                "metrics": self.last_vacuum_diag,
                "active_trade": pos_vac[0] if pos_vac else None
            }

            telemetry = {
                "timestamp": now_utc.isoformat(),
                "symbol": SYMBOL,
                "spot": mt5.symbol_info_tick(SYMBOL).bid if mt5.symbol_info_tick(SYMBOL) else 0.0,
                "atr_pips": round(atr_pips, 1),
                "mtf_state": mtf_state,
                "engines": {
                    "M1_M3": diag_m1,
                    "M15_SNIPER": diag_sniper,
                    "SM1": diag_sm1,
                    "EEI": diag_eei,
                    "LIQUIDITY_VACUUM": diag_vac
                },
                "open_positions": open_data,
                "breakeven_protection": "PERMANENTLY_DISABLED_BY_DESIGN"
            }
            write_telemetry_file(SYMBOL, telemetry)
        except Exception:
            pass

    # =========================================================================
    # MAIN EXECUTION LOOP
    # =========================================================================
    def run(self):
        log("Connecting to MetaTrader 5...")
        if not initialize_mt5():
            log("❌ MT5 Initialization failed!")
            return

        log("🚀 EUR/USD Quint-Engine Autonomous Loop Started (M1+M3, SM1, Sniper, EEI, Liquidity Vacuum).")

        is_first_run = True
        try:
            while True:
                # Continuous monitoring cycle every 10 seconds
                time.sleep(10)

                quick_bars = fetch_candles(SYMBOL, timeframe=mt5.TIMEFRAME_M15, count=2)
                if quick_bars is None or len(quick_bars) < 2:
                    continue

                current_bar_time = quick_bars["time"].iloc[-1]
                is_new_bar = (current_bar_time != self.last_evaluated_bar_time) or is_first_run

                if is_new_bar:
                    is_first_run = False
                    self.last_evaluated_bar_time = current_bar_time

                    # Fetch latest 2500 M15 candles ONLY on new bar
                    bars = fetch_candles(SYMBOL, timeframe=mt5.TIMEFRAME_M15, count=2500)
                    if bars is None or len(bars) < 60:
                        continue

                    if "volume" not in bars.columns and "tick_volume" in bars.columns:
                        bars["volume"] = bars["tick_volume"]

                    p0 = float(bars["close"].iloc[-1])

                    # Compute ATR
                    h = bars["high"].values
                    l = bars["low"].values
                    c = bars["close"].values
                    tr = np.maximum(h[1:] - l[1:], np.maximum(abs(h[1:] - c[:-1]), abs(l[1:] - c[:-1])))
                    atr_15 = float(pd.Series(tr).rolling(14).mean().iloc[-1])
                    atr_pips = atr_15 * 10000.0

                    now_utc = datetime.now(timezone.utc)
                    account_info = mt5.account_info()
                    equity = float(account_info.equity) if account_info else 10000.0

                    # Compute SM1/SM3 features
                    df_sm = self.compute_sm_features(bars)
                    last_sm = df_sm.iloc[[-1]]
                    X_sm1 = last_sm[self.sm1_features].values
                    p_sm1_all = self.sm1_model.predict(X_sm1)[0]
                    p_sm1_l = float(p_sm1_all[1])
                    p_sm1_s = float(p_sm1_all[2])

                    X_sm3 = last_sm[self.sm3_features].values
                    p_sm3 = float(self.sm3_model.predict(X_sm3)[0])

                    is_l_sweep = bool(last_sm['sweep_low_reject'].iloc[-1])
                    is_s_sweep = bool(last_sm['sweep_high_reject'].iloc[-1])

                    # Compute M1 & M3 probabilities using raw columns
                    raw_cols = ["time", "open", "high", "low", "close", "volume"]
                    p_m1_arr = compute_ml_probabilities(bars[raw_cols], SYMBOL, "M15")
                    p_m1 = float(p_m1_arr[-1]) if len(p_m1_arr) > 0 else 0.50

                    p_m3_l_arr = compute_model3_probabilities(bars[raw_cols], SYMBOL, direction=1, timeframe="M15")
                    p_m3_s_arr = compute_model3_probabilities(bars[raw_cols], SYMBOL, direction=-1, timeframe="M15")
                    p_m3_l = float(p_m3_l_arr[-1]) if len(p_m3_l_arr) > 0 else 0.50
                    p_m3_s = float(p_m3_s_arr[-1]) if len(p_m3_s_arr) > 0 else 0.50

                    # Compute Multi-Timeframe Features for 5-Tier Hybrid Sniper
                    mtf_df = self.compute_mtf_live_slice()
                    mtf_row = mtf_df.iloc[-1]
                    b = self.mtf_bundle
                    p_d1 = float(b["clf_d1"].predict_proba(mtf_row[b["d1_features"]].values.reshape(1, -1))[0, 1])
                    p_h4 = float(b["clf_h4"].predict_proba(mtf_row[b["h4_features"]].values.reshape(1, -1))[0, 1])
                    p_h1 = float(b["clf_h1"].predict_proba(mtf_row[b["h1_features"]].values.reshape(1, -1))[0, 1])
                    p_m15 = float(b["clf_m15"].predict_proba(mtf_row[b["m15_features"]].values.reshape(1, -1))[0, 1])

                    d1_s = "BULL" if p_d1 >= 0.50 else "BEAR"
                    h4_s = "BULL" if p_h4 >= 0.50 else "BEAR"
                    h1_s = "BULL" if p_h1 >= 0.50 else "BEAR"
                    m15_s = "BULL" if p_m15 >= 0.50 else "BEAR"
                    mtf_state = f"{d1_s}_{h4_s}_{h1_s}_{m15_s}"

                    self._cached_telemetry = (p_m1, p_m3_l, p_m3_s, p_sm1_l, p_sm1_s, p_sm3, p_h1, p_h4, atr_pips, is_l_sweep, is_s_sweep, mtf_state)
                    self._cached_bars = bars

                    log(f"⏰ NEW M15 BAR [{current_bar_time}] | Price: {p0:.5f} | ATR: {atr_pips:.1f}p | MTF: {mtf_state} | M1: {p_m1:.3f} | SM3: {p_sm3:.3f}")

                    # Evaluate Engines
                    self.evaluate_sniper(mtf_row, p0, p_m1, p_m3_l, p_m3_s, p_sm3, now_utc, equity)
                    self.evaluate_sm1(df_sm, atr_pips, now_utc, equity, p_h1, p_h4)
                    self.evaluate_m1_m3(bars, atr_pips, now_utc, equity, p_h1)
                    self.evaluate_eei(bars, now_utc, equity)
                    self.evaluate_liquidity_vacuum(bars, now_utc, equity)
                else:
                    # Intrabar fast position check (if position is open, evaluate_m1_m3 monitors max-hold & alpha exit)
                    if hasattr(self, "_cached_bars") and self.active_tickets.get("M1_M3"):
                        now_utc = datetime.now(timezone.utc)
                        account_info = mt5.account_info()
                        equity = float(account_info.equity) if account_info else 10000.0
                        atr_pips = self._cached_telemetry[8]
                        p_h1 = self._cached_telemetry[6]
                        self.evaluate_m1_m3(self._cached_bars, atr_pips, now_utc, equity, p_h1)

                # Export Telemetry continuously using cached models (0% CPU)
                if hasattr(self, "_cached_telemetry"):
                    self.export_telemetry(*self._cached_telemetry)

        except KeyboardInterrupt:
            log("Engine stopped by user.")
        except Exception as e:
            import traceback
            log(f"Critical exception in engine loop: {e}\n{traceback.format_exc()}")
        finally:
            shutdown_mt5()

if __name__ == "__main__":
    bot = EURUSDQuadEngine()
    bot.run()
