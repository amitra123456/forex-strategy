"""
XAUUSD Autonomous Production Trading Engine (Quad Engine Portfolio)
======================================================================
Sub-Engines Configured:
  1. M1 Core Momentum + M3 Macro Regime Gate (Magic: 888881 | Market Entry)
     - Core Structure: M1 Directional Alpha + M3 Macro Gate >= 0.45
     - Geometry: SL 1.2x ATR, TP 2.5x ATR, Max Hold 16 bars (4h)

  2. 5-Tier Hybrid M15 Sniper Engine - Symmetric Elite 4 (Magic: 888850 Mkt / 888851 Lmt)
     - Core Structure: 12-Year 5-Tier MTF (W1 -> D1 -> H4 -> H1 -> M15)
     - Setups: BULL_BULL_BULL, BEAR_BEAR_BEAR, BULL_BULL_BEAR, BEAR_BEAR_BULL
     - Gating: High Conviction M1 Filter (P >= 0.60 for BUY / P <= 0.40 for SELL)
     - Geometry: SL 1.5x ATR, TP 4.5x ATR (1:3 R:R), Limit Offset 0.3x ATR, Max Hold 32 bars (8h)
     - 12-Year / OOS Benchmark: 61.5% WR, 3.74 PF, +420.4 R OOS Net Alpha, 6.0 R Max DD

  3. SM1 Swing Alpha Engine (Magic: 888882 | Market Entry)
     - Core Structure: Swing Alpha Rejection + M3 Macro Gate >= 0.15
     - Overlays: H4 TrendNet (P >= 0.50 / <= 0.50) + Bounded VWAP Discount
     - Geometry: SL 1.0x ATR (+buffer), TP 3.0x ATR, Max Hold 48 bars (12h)

  4. Early Expansion Ignition (EEI) Engine (Magic: 888885 | Market Entry)
     - Core Structure: Directionally-Invariant 3.5-ATR Early Detection LightGBM
     - Detection Zone: 0.35x <= Distance from Swing Origin <= 1.20x ATR (Bars <= 8)
     - Confidence Cutoff: P(>= 3.50x ATR) >= 0.40
     - Optimal Baseline Geometry: SL 2.50x ATR, TP 2.75x ATR (1.10 R:R), Max Hold 24 bars (6h)
     - 12-Year / OOS Benchmark: 58.1% WR, 1.52 Blind OOS PF, 6.4 R Max Drawdown

Rules & Safeguards:
  - Breakeven Protection: PERMANENTLY DISABLED BY DESIGN (Rule GEMINI.md)
  - Daily 200 EMA Wall Shield: DISABLED by design for Gold (Empirically verified breakout asset)
  - Global Sunday Reopen Blackout: Active until Monday 00:00:00 UTC
  - Mandatory Friday Auto-Liquidation: Active at 15:45 NY Time (Desk flat for weekend)
  - 1-Bar Post-Exit Cooldown strictly enforced (15 minutes)
  - Telemetry broadcast to trading/telemetry_XAUUSD.json
======================================================================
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
from features.common.price_volatility import calculate_atr
from features.common.time_session import add_time_and_session_features
from features.common.structural import add_structural_features, add_asian_range_features
from features.gbpusd.swing_features import add_swing_capture_features
from features.pairs.xauusd_features import add_xauusd_alpha_features, add_xauusd_gate_regimes
from models.train_pair_ecosystem import build_primary_features
from trading.telemetry_writer import (
    write_telemetry_file, evaluate_m1_m3_diagnostics,
    evaluate_sniper_diagnostics, evaluate_sm1_diagnostics
)
from trading.xauusd_early_expansion_detector import XAUUSDEarlyExpansionDetector

SYMBOL = "XAUUSD"
PIP_MULT = 10.0   # $0.10 per pip on Gold ($1.00 move = 10 pips)

MAGIC_M1M3 = 888881
MAGIC_SM1 = 888882
MAGIC_SNIPER_MKT = 888850
MAGIC_SNIPER_LMT = 888851
MAGIC_EEI = 888885

ALL_MAGICS = [MAGIC_M1M3, MAGIC_SM1, MAGIC_SNIPER_MKT, MAGIC_SNIPER_LMT, MAGIC_EEI]

CONFIG_PATH = PROJECT_ROOT / "trading" / "dual_config.json"
TELEMETRY_PATH = PROJECT_ROOT / "trading" / "telemetry_XAUUSD.json"
LOG_PATH = PROJECT_ROOT / "logs" / "xauusd_bot.log"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

def log(msg: str):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] [XAUUSD] {msg}"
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

def get_xauusd_live_features(symbol="XAUUSD"):
    """Fetches live MT5 candles and extracts alpha, session, structural, and macro features."""
    df = fetch_candles(symbol, timeframe=mt5.TIMEFRAME_M15, count=400)
    if df is None or len(df) < 250:
        return None
    rename_map = {'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close', 'volume': 'Volume', 'time': 'Time'}
    df.rename(columns=rename_map, inplace=True)
    df.set_index('Time', inplace=True)

    df['atr_15'] = calculate_atr(df)

    # Base Structural & Session
    df = add_time_and_session_features(df)
    df = add_structural_features(df)
    df = add_asian_range_features(df, session_col='session')

    # EMA / RSI / Momentum
    df['ema_20'] = df['Close'].ewm(span=20, adjust=False).mean()
    df['ema_50'] = df['Close'].ewm(span=50, adjust=False).mean()
    df['ema_200'] = df['Close'].ewm(span=200, adjust=False).mean()
    df['dist_ema_20'] = (df['Close'] - df['ema_20']) / df['atr_15']
    df['dist_ema_50'] = (df['Close'] - df['ema_50']) / df['atr_15']
    df['dist_ema_200'] = (df['Close'] - df['ema_200']) / df['atr_15']
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    df['rsi_14'] = 100 - (100 / (1 + gain / (loss + 1e-9)))
    df['atr_4h'] = df['High'].rolling(16).max() - df['Low'].rolling(16).min()
    df['volatility_ratio'] = df['atr_15'] / (df['atr_4h'] + 1e-6)

    # London Break State
    if 'asian_high' in df.columns and 'asian_low' in df.columns:
        state = pd.Series(0, index=df.index)
        closed_above = df['Close'] > df['asian_high']
        closed_below = df['Close'] < df['asian_low']
        broke_above = df['High'] > df['asian_high']
        broke_below = df['Low'] < df['asian_low']
        state[closed_above] = 1
        state[closed_below] = -1
        state[broke_above & ~closed_above] = 2
        state[broke_below & ~closed_below] = -2
        if 'session' in df.columns:
            state[df['session'] == 'Asia'] = 0
        df['london_break_state'] = state

    if 'session' in df.columns:
        df['session_idx'] = df['session'].astype('category').cat.codes

    # Alpha Features
    df = add_swing_capture_features(df)
    df = add_xauusd_alpha_features(df)

    # HTF Features for MTF TrendNet (H1 / H4 alignment)
    h1_ema50 = df['Close'].ewm(span=50*4, adjust=False).mean()
    h1_ema200 = df['Close'].ewm(span=200*4, adjust=False).mean()
    df['dist_h1_ema50_atr'] = (df['Close'] - h1_ema50) / (df['atr_15'] + 1e-6)
    df['dist_h1_ema200_atr'] = (df['Close'] - h1_ema200) / (df['atr_15'] + 1e-6)
    df['h1_ema_spread_20_50'] = (df['ema_20'] - df['ema_50']) / (df['atr_15'] + 1e-6)
    df['h1_ret_4b'] = (df['Close'] / df['Close'].shift(4)) - 1.0
    df['dist_h4_ema50_atr'] = (df['Close'] - df['Close'].ewm(span=50*16, adjust=False).mean()) / (df['atr_15'] + 1e-6)
    df['h4_rsi14'] = df['rsi_14']
    df['h1_rsi14'] = df['rsi_14']
    df['h1_macd_hist'] = 0.0
    df['dist_ema200_atr'] = df['dist_ema_200']
    df['atr_ratio'] = df['volatility_ratio']

    # Alpha Lab Differentiated Velocity (d1), Convexity (d2), Stationary FracDiff & Gold Cross-Asset Divergence
    df['d1_rsi_1b'] = df['rsi_14'].diff(1).fillna(0.0)
    df['d1_rsi_3b'] = df['rsi_14'].diff(3).fillna(0.0)
    df['d2_rsi_1b'] = df['d1_rsi_1b'].diff(1).fillna(0.0)
    df['d1_dist_ema20_1b'] = df['dist_ema_20'].diff(1).fillna(0.0)
    df['d2_price_atr_1b'] = ((df['Close'].diff(1).diff(1)) / (df['atr_15'] + 1e-6)).fillna(0.0)
    df['gold_thrust_4b_atr'] = ((df['Close'] - df['Close'].shift(4)) / (df['atr_15'] + 1e-6)).fillna(0.0)
    df['d1_gold_thrust_4b'] = df['gold_thrust_4b_atr'].diff(2).fillna(0.0)
    ret1_s = df['Close'].pct_change(1).fillna(0.0)
    ret16_s = df['Close'].pct_change(16).fillna(0.0)
    df['variance_ratio_16_1'] = (ret16_s.rolling(32).var() / (16.0 * ret1_s.rolling(32).var() + 1e-12)).clip(0.0, 5.0).fillna(1.0)
    log_p = np.log(df['Close'].clip(lower=1e-5)).values
    w_fd = [1.0]
    for k_fd in range(1, 16):
        w_fd.append(-w_fd[-1] * (0.40 - k_fd + 1) / k_fd)
    w_fd = np.array(w_fd[::-1])
    fd_arr = np.zeros(len(log_p))
    if len(log_p) >= 16:
        fd_arr[15:] = np.convolve(log_p, w_fd[::-1], mode="valid")
    df['frac_diff_04'] = fd_arr

    try:
        from data.triangular_features import get_aux_pair_data
        df_t = pd.DataFrame({"time": pd.to_datetime(df.index, utc=True).astype("datetime64[ms, UTC]")})
        eu_aux = get_aux_pair_data("EURUSD", "M15")
        gu_aux = get_aux_pair_data("GBPUSD", "M15")
        uj_aux = get_aux_pair_data("USDJPY", "M15")
        if eu_aux is not None and gu_aux is not None and uj_aux is not None:
            m_aux = pd.merge_asof(df_t, eu_aux, on="time", direction="backward")
            m_aux = pd.merge_asof(m_aux, gu_aux, on="time", direction="backward")
            m_aux = pd.merge_asof(m_aux, uj_aux, on="time", direction="backward")
            usd_b_4 = (-m_aux["eurusd_close"].pct_change(4) - m_aux["gbpusd_close"].pct_change(4) + m_aux["usdjpy_close"].pct_change(4)) / 3.0
            df['xau_vs_dxy_div_4'] = (df['Close'].pct_change(4).values + usd_b_4.values)
            df['xau_vs_dxy_div_4'] = df['xau_vs_dxy_div_4'].fillna(0.0)
            df['d1_xau_dxy_div_2b'] = df['xau_vs_dxy_div_4'].diff(2).fillna(0.0)
        else:
            df['xau_vs_dxy_div_4'] = 0.0
            df['d1_xau_dxy_div_2b'] = 0.0
    except Exception:
        df['xau_vs_dxy_div_4'] = 0.0
        df['d1_xau_dxy_div_2b'] = 0.0

    # Inject Daily Macro Data for M3 Gate (Strict 1-Day Lag to prevent same-day lookahead)
    try:
        macro_path = PROJECT_ROOT / "15m_system" / "data" / "raw" / "xauusd_macro_daily.csv"
        if macro_path.exists():
            df_daily = pd.read_csv(macro_path, index_col='Date', parse_dates=True)
            df_daily = add_xauusd_gate_regimes(df_daily)
            last_macro = df_daily.iloc[-2] if len(df_daily) >= 2 else df_daily.iloc[-1]
            macro_cols = [
                'real_yield_10y', 'real_yield_diff_1d', 'real_yield_chg20', 'real_yield_z252',
                'gld_ret_1d', 'gld_ret_5d', 'gvz_close', 'gvz_diff_1d', 'gvz_z60',
                'dxy', 'dxy_diff_1d', 'vix', 'vix_diff_1d', 'yield_curve_2_10', 'dxy_ret20', 'gld_ret5'
            ]
            for col in macro_cols:
                if col in last_macro:
                    df[col] = float(last_macro[col])
                else:
                    df[col] = 0.0
    except Exception:
        for col in ['real_yield_chg20', 'real_yield_z252', 'dxy_ret20', 'gvz_z60', 'gld_ret5']:
            df[col] = 0.0

    return df

class XAUUSDTripleEngine:
    def __init__(self):
        log("Initializing XAU/USD Autonomous Quad Engine Portfolio (M1_M3, SNIPER, SM1, EEI)...")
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
            "M1_M3": get_cooldown_expiry_timestamp(SYMBOL, [MAGIC_M1M3], 900.0, "M1_M3"),
            "SNIPER": get_cooldown_expiry_timestamp(SYMBOL, [MAGIC_SNIPER_MKT, MAGIC_SNIPER_LMT], 900.0, "SNIPER"),
            "SM1": get_cooldown_expiry_timestamp(SYMBOL, [MAGIC_SM1], 900.0, "SM1"),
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
        log("Loading XAU/USD Production Models & 12Y Feature Matrices...")
        models_dir = PROJECT_ROOT / "models" / "live"
        trad_models_dir = PROJECT_ROOT / "trading" / "models" / "live"
        data_dir = PROJECT_ROOT / "data" / "processed"

        # 1. 12-Year 5-Tier Hybrid MTF Bundle
        self.mtf_bundle = joblib.load(models_dir / "XAUUSD_MTF_models.joblib")

        # 2. 12-Year Base Parquet Feature Matrix
        parquet_path = data_dir / "xauusd_mtf_features.parquet"
        if not parquet_path.exists():
            parquet_path = data_dir / "xauusd_mtf_features_12y.parquet"
        self.base_df = pd.read_parquet(parquet_path)
        self.base_df["time"] = pd.to_datetime(self.base_df["time"], utc=True)
        self.base_df.sort_values("time", inplace=True)
        self.base_df.reset_index(drop=True, inplace=True)

        # 3. High Conviction Stationary M1 & Trade-Relative Orthogonal M3 Models
        self.m1_lgbm = joblib.load(models_dir / "XAUUSD_M1.joblib")
        m3_ortho_path = PROJECT_ROOT / "models" / "lgbm_model3_xauusd_m15.joblib"
        self.m3_lgbm = joblib.load(m3_ortho_path) if m3_ortho_path.exists() else None

        # 4. Upgraded M1, SM1, M3 Models for Engine 1 & Engine 3
        self.m1_model = joblib.load(trad_models_dir / "XAUUSD_M1.pkl")
        self.sm1_model = joblib.load(trad_models_dir / "XAUUSD_SM1.pkl")
        self.m3_model = joblib.load(trad_models_dir / "XAUUSD_M3.pkl")
        self.legacy_cfg = joblib.load(trad_models_dir / "XAUUSD_config.pkl")

        # 5. Early Expansion Ignition (EEI) Engine
        self.eei_detector = XAUUSDEarlyExpansionDetector(threshold=0.25)

        log(f"✅ All XAU/USD Models successfully loaded (including Orthogonal M3 & EEI). Base MTF dataset: {len(self.base_df):,} bars.")

    def get_config(self) -> dict:
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                cfg = json.load(f)
                return cfg.get("XAUUSD", {})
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

    def calculate_lot_size(self, sl_dist: float, risk_pct: float = 0.80, sizing_capital: float = None) -> float:
        """Computes institutional risk lot size ensuring precise risk budgeting on Gold."""
        acc = mt5.account_info()
        if not acc:
            return 0.01

        equity = float(sizing_capital) if (sizing_capital and sizing_capital > 0) else float(acc.equity)
        risk_cash = equity * (risk_pct / 100.0)

        sym_info = mt5.symbol_info(SYMBOL)
        if not sym_info:
            return 0.01

        # BROKER FIX: The broker is misreporting tick_value as 0.1 for Gold.
        # This causes the bot to assume a 10oz micro-contract instead of a 100oz standard contract,
        # multiplying the intended risk by exactly 10x.
        # We bypass the broken MT5 API feed and hardcode the  point value.
        dollar_per_point_per_lot = 100.0

        sl_dist = max(0.50, sl_dist)
        raw_lot = risk_cash / (sl_dist * dollar_per_point_per_lot)

        vol_min = sym_info.volume_min
        vol_max = sym_info.volume_max
        vol_step = sym_info.volume_step

        clamped = max(vol_min, min(vol_max, raw_lot))
        steps = round((clamped - vol_min) / vol_step)
        final_lot = round(vol_min + steps * vol_step, 2)
        return final_lot

    def manage_orders_and_positions(self, df_live: pd.DataFrame = None):
        """Monitors active positions, cancels expired or runaway limit orders, enforces max hold and cooldowns."""
        cfg = self.get_config()
        tick = mt5.symbol_info_tick(SYMBOL)
        cur_ts = time.time()
        cur_p = tick.bid if tick else 0.0

        for eng_name, mkt_magic, lmt_magic, max_hold_default, runaway_default in [
            ("M1_M3", MAGIC_M1M3, MAGIC_M1M3, 16, 20.0),
            ("SNIPER", MAGIC_SNIPER_MKT, MAGIC_SNIPER_LMT, 32, 40.0),
            ("SM1", MAGIC_SM1, MAGIC_SM1, 48, 30.0),
            ("EEI", MAGIC_EEI, MAGIC_EEI, 24, 40.0)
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
                        close_mt5_position(p.ticket, SYMBOL)
                        self.cooldowns[eng_name] = activate_cooldown(SYMBOL, eng_name, cooldown_sec)
                        self.active_tickets[eng_name] = None
                        continue

                    # NEW HARD ALPHA CUT LOSS LOGIC (M1_M3: elapsed >= 1 bar / 15m, Evaluated every 60s)
                    if eng_name == "M1_M3" and bars_held >= 1 and p.profit < 0 and (cur_ts - getattr(self, "last_m1_exit_eval_ts", 0) >= 60):
                        self.last_m1_exit_eval_ts = cur_ts
                        if df_live is not None and len(df_live) > 0:
                            try:
                                from analysis.simulation_engine import compute_ml_probabilities
                                df_std = df_live.reset_index().rename(columns={"Time": "time", "Close": "close", "Open": "open", "High": "high", "Low": "low", "Volume": "volume"})
                                p_m1 = float(compute_ml_probabilities(df_std, SYMBOL, "M15")[-1])
                                is_buy = (p.type == mt5.ORDER_TYPE_BUY)
                                if (is_buy and p_m1 < 0.40) or (not is_buy and p_m1 > 0.60):
                                    log(f"[M1 ALPHA CUT LOSS] Ticket #{p.ticket} bleeding at 15m mark. M1 conviction collapsed ({p_m1:.3f}). Amputating trade early.")
                                    close_mt5_position(p.ticket, SYMBOL)
                                    self.cooldowns[eng_name] = activate_cooldown(SYMBOL, eng_name, cooldown_sec)
                                    self.active_tickets[eng_name] = None
                                    continue
                            except Exception:
                                pass

                    # Rolling Alpha Conviction Exit (for SNIPER: elapsed >= 4 bars / 1 hour, Evaluated every 60s)
                    if eng_name == "SNIPER" and bars_held >= 4 and eng_cfg.get("ENABLE_ROLLING_ALPHA_EXIT", True) and (cur_ts - getattr(self, "last_sniper_exit_eval_ts", 0) >= 60):
                        self.last_sniper_exit_eval_ts = cur_ts
                        if df_live is not None and len(df_live) > 0:
                            from analysis.simulation_engine import compute_ml_probabilities
                            df_std = df_live.reset_index().rename(columns={"Time": "time", "Close": "close", "Open": "open", "High": "high", "Low": "low", "Volume": "volume"})
                            p_m1 = float(compute_ml_probabilities(df_std, SYMBOL, "M15")[-1])
                            is_buy = (p.type == mt5.ORDER_TYPE_BUY)
                            if (is_buy and p_m1 < 0.40) or (not is_buy and p_m1 > 0.60):
                                log(f"⚠️ ROLLING ALPHA HEALTH EXIT: Sniper Position #{p.ticket} M1 conviction flipped to {p_m1:.3f} against {('BUY' if is_buy else 'SELL')}. Closing at market.")
                                close_mt5_position(p.ticket, SYMBOL)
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

    def execute_sniper_split_entry(self, side: str, sig_name: str, cfg: dict, cur_atr: float, p_m1: float):
        """Executes Tranche 1 (Market) and Tranche 2 (Limit Pullback) for 5-Tier Hybrid Sniper."""
        tick = mt5.symbol_info_tick(SYMBOL)
        if not tick:
            return

        is_open, mkt_reason, _ = is_market_open(SYMBOL)
        if not is_open:
            log(f"[MARKET GUARD] Blocked Sniper order execution: {mkt_reason}")
            return

        p0 = tick.ask if side == "BUY" else tick.bid

        sl_mult = float(cfg.get("SL_ATR_MULT", 1.5))
        tp_mult = float(cfg.get("TP_ATR_MULT", 4.5))
        lmt_mult = float(cfg.get("LIMIT_ATR_MULT", 0.3))

        sl_dist = max(1.50, round(sl_mult * cur_atr, 2))
        tp_dist = max(4.50, round(tp_mult * cur_atr, 2))
        lmt_offset = max(0.50, round(lmt_mult * cur_atr, 2))

        risk_mkt = float(cfg.get("TRANCHE_1_RISK_PCT", 1.0))
        risk_lmt = float(cfg.get("TRANCHE_2_RISK_PCT", 1.0))

        lot_mkt = self.calculate_lot_size(sl_dist, risk_mkt)
        lot_lmt = self.calculate_lot_size(sl_dist + lmt_offset, risk_lmt)

        # Cap Max Split Volume on Sniper (Gold cap default 0.15 lots)
        max_combined_lots = float(cfg.get("MAX_COMBINED_LOTS", 0.15))
        if (lot_mkt + lot_lmt) > max_combined_lots:
            scale = max_combined_lots / (lot_mkt + lot_lmt)
            lot_mkt = round(max(0.01, lot_mkt * scale), 2)
            lot_lmt = round(max(0.01, lot_lmt * scale), 2)
            while (lot_mkt + lot_lmt) > max_combined_lots and lot_lmt > 0.01:
                lot_lmt = round(lot_lmt - 0.01, 2)
            log(f"   🛡️ [VOLUME CAP] Sniper split volume capped to max {max_combined_lots}L (Mkt: {lot_mkt}L, Lmt: {lot_lmt}L)")

        # 1. Tranche 1: Market Order
        order_type_mkt = mt5.ORDER_TYPE_BUY if side == "BUY" else mt5.ORDER_TYPE_SELL
        sl_mkt = round(p0 - sl_dist if side == "BUY" else p0 + sl_dist, 2)
        tp_mkt = round(p0 + tp_dist if side == "BUY" else p0 - tp_dist, 2)

        req_mkt = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": SYMBOL,
            "volume": float(lot_mkt),
            "type": order_type_mkt,
            "price": p0,
            "sl": sl_mkt,
            "tp": tp_mkt,
            "deviation": 20,
            "magic": MAGIC_SNIPER_MKT,
            "comment": f"ANT XAU Sniper Mkt ({risk_mkt}%)",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": get_filling_mode(SYMBOL),
        }
        res_mkt = send_guarded_entry_order(req_mkt, log)
        mkt_ticket = res_mkt.order if (res_mkt and res_mkt.retcode == mt5.TRADE_RETCODE_DONE) else None

        if mkt_ticket:
            log(f"🚀 EXECUTION SUCCESS [SNIPER MKT]: {side} {lot_mkt} lots @ {p0:.2f} | SL: {sl_mkt:.2f} (-${sl_dist:.2f}) | TP: {tp_mkt:.2f} (+${tp_dist:.2f}) | Ticket #{mkt_ticket}")
            self.active_tickets["SNIPER"] = mkt_ticket
        else:
            log(f"❌ EXECUTION FAILED [SNIPER MKT]: {getattr(res_mkt, 'comment', 'Unknown')}")
            return

        # 2. Tranche 2: Limit Order (-lmt_offset)
        p_lmt = round(p0 - lmt_offset if side == "BUY" else p0 + lmt_offset, 2)
        sl_lmt = sl_mkt  # Unified stop anchor
        tp_lmt = round(p_lmt + tp_dist if side == "BUY" else p_lmt - tp_dist, 2)
        order_type_lmt = mt5.ORDER_TYPE_BUY_LIMIT if side == "BUY" else mt5.ORDER_TYPE_SELL_LIMIT

        req_lmt = {
            "action": mt5.TRADE_ACTION_PENDING,
            "symbol": SYMBOL,
            "volume": float(lot_lmt),
            "type": order_type_lmt,
            "price": p_lmt,
            "sl": sl_lmt,
            "tp": tp_lmt,
            "deviation": 20,
            "magic": MAGIC_SNIPER_LMT,
            "comment": f"ANT XAU Sniper Lmt ({risk_lmt}%)",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": get_filling_mode(SYMBOL),
        }
        res_lmt = send_guarded_entry_order(req_lmt, log)
        lmt_ticket = res_lmt.order if (res_lmt and res_lmt.retcode == mt5.TRADE_RETCODE_DONE) else None

        if lmt_ticket:
            log(f"🎯 EXECUTION SUCCESS [SNIPER LMT]: {side} {lot_lmt} lots Limit @ {p_lmt:.2f} (-${lmt_offset:.2f}) | SL: {sl_lmt:.2f} | TP: {tp_lmt:.2f} | Ticket #{lmt_ticket}")
        else:
            log(f"⚠️ EXECUTION FAILED [SNIPER LMT]: {getattr(res_lmt, 'comment', 'Unknown')}")

        self.active_setups["SNIPER"] = {
            "market_ticket": mkt_ticket,
            "limit_ticket": lmt_ticket,
            "market_entry_price": p0,
            "side": side,
            "start_time": time.time()
        }

    def evaluate_sniper(self, df_live: pd.DataFrame, now_utc: datetime):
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

        # 1B. Extended US Macro News & NY Cash Open Blackout (12:15 - 13:30 UTC / 8:15 - 9:30 AM NY)
        if (now_utc.hour == 12 and now_utc.minute >= 15) or (now_utc.hour == 13 and now_utc.minute <= 30):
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
        session_start = float(cfg.get("SESSION_START_UTC", 7))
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
            log(f"🎯 XAU/USD 5-TIER SNIPER SIGNAL DETECTED: {sig_name}")

            # Calculate Option 1 M1 Momentum Conviction Probability
            from analysis.simulation_engine import compute_ml_probabilities
            df_std = df_live.reset_index().rename(columns={"Time": "time", "Close": "close", "Open": "open", "High": "high", "Low": "low", "Volume": "volume"})
            p_m1 = float(compute_ml_probabilities(df_std, SYMBOL, "M15")[-1])

            # High Conviction M1 Filter: BUY >= 0.60 / SELL <= 0.40
            m1_long_thr = float(cfg.get("M1_LONG_MIN_PROB", 0.60))
            m1_short_thr = float(cfg.get("M1_SHORT_MAX_PROB", 0.40))
            m1_pass = (p_m1 >= m1_long_thr) if trade_side == "BUY" else (p_m1 <= m1_short_thr)

            # Daily 200 EMA Wall Shield (False by default for Gold: Momentum Breakout Asset)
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
                cur_atr = float(df_live["atr_15"].iloc[-1]) if "atr_15" in df_live.columns else 3.0
                log(f"🚀 EXECUTING XAU/USD 5-TIER SNIPER SPLIT ENTRY: {trade_side} | ATR=${cur_atr:.2f} | M1={p_m1:.3f}")
                self.execute_sniper_split_entry(trade_side, sig_name, cfg, cur_atr, p_m1)

        self.prev_sniper_state = current_state

    def evaluate_m1_m3(self, df_live: pd.DataFrame, now_utc: datetime):
        """Engine 1: Stationary M1 Core Momentum + Trade-Relative Orthogonal M3 Gate (1.75x SL / 2.80x TP)."""
        cfg = self.get_config().get("M1_M3", {})
        if not cfg.get("ENABLED", False):
            return

        has_pos = len([p for p in (mt5.positions_get(symbol=SYMBOL) or []) if p.magic in [MAGIC_M1M3]]) > 0
        if has_pos or (time.time() < self.cooldowns["M1_M3"]):
            return

        is_open, _, _ = is_market_open(SYMBOL, now_utc)
        if not is_open:
            return

        # Global Sunday Reopen Blackout (Until Monday 00:00:00 UTC)
        dow = now_utc.weekday()
        if dow == 6 or (dow == 0 and now_utc.hour < 0):
            return

        # Friday Pre-Liquidation Window (15:30 NY)
        if is_friday_pre_liquidation_cutoff(now_utc):
            return

        # Extended US Macro News & NY Cash Open Blackout (12:15 - 13:30 UTC / 8:15 - 9:30 AM NY)
        if (now_utc.hour == 12 and now_utc.minute >= 15) or (now_utc.hour == 13 and now_utc.minute <= 30):
            return

        from analysis.simulation_engine import compute_ml_probabilities, compute_model3_probabilities
        df_std = df_live.reset_index().rename(columns={"Time": "time", "Close": "close", "Open": "open", "High": "high", "Low": "low", "Volume": "volume"})
        m1_arr = compute_ml_probabilities(df_std, SYMBOL, "M15")
        p_m1 = float(m1_arr[-1])

        long_thr = float(cfg.get("LONG_THRESH", cfg.get("M1_ALPHA_THR", 0.56)))
        short_thr = float(cfg.get("SHORT_THRESH", 1.0 - long_thr))
        m3_thr = float(cfg.get("M3_GATE_THRESH", cfg.get("M3_GATE_THR", 0.53)))

        cand_dir = 0
        if p_m1 >= long_thr:
            cand_dir = 1
        elif p_m1 <= short_thr:
            cand_dir = -1

        p_m3 = 0.50
        if cand_dir != 0:
            p_m3 = float(compute_model3_probabilities(df_std, SYMBOL, direction=cand_dir, timeframe="M15")[-1])
        elif cand_dir != 0:
            gate_cols = self.legacy_cfg['m3_feats']
            for col in gate_cols:
                if col not in df_live.columns:
                    df_live[col] = 0.0
            m3_probs = self.m3_model.predict(df_live[gate_cols].fillna(0.0).iloc[[-1]])[0]
            try:
                p_m3 = float(m3_probs[2])
            except Exception:
                p_m3 = float(np.atleast_1d(m3_probs)[-1])

        trade_side = None
        if cand_dir == 1 and p_m3 >= m3_thr:
            trade_side = "BUY"
        elif cand_dir == -1 and p_m3 >= m3_thr:
            trade_side = "SELL"

        if trade_side:
            tick = mt5.symbol_info_tick(SYMBOL)
            if not tick:
                return
            atr = float(df_live['atr_15'].iloc[-1])
            sl_dist = atr * float(cfg.get("SL_ATR_MULT", 1.75))
            tp_dist = atr * float(cfg.get("TP_ATR_MULT", 2.80))
            risk_pct = float(cfg.get("RISK_PCT", 2.0))
            lot = self.calculate_lot_size(sl_dist, risk_pct)
            p0 = tick.ask if trade_side == "BUY" else tick.bid
            sl = round(p0 - sl_dist if trade_side == "BUY" else p0 + sl_dist, 2)
            tp = round(p0 + tp_dist if trade_side == "BUY" else p0 - tp_dist, 2)

            req = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": SYMBOL,
                "volume": float(lot),
                "type": mt5.ORDER_TYPE_BUY if trade_side == "BUY" else mt5.ORDER_TYPE_SELL,
                "price": p0,
                "sl": sl,
                "tp": tp,
                "deviation": 20,
                "magic": MAGIC_M1M3,
                "comment": f"ANT XAU M1 ({risk_pct}%)",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": get_filling_mode(SYMBOL),
            }
            res = send_guarded_entry_order(req, log)
            if res and res.retcode == mt5.TRADE_RETCODE_DONE:
                log(f"🚀 EXECUTION SUCCESS [M1+M3]: {trade_side} {lot} lots @ {p0:.2f} | SL: {sl:.2f} (-${sl_dist:.2f}) | TP: {tp:.2f} (+${tp_dist:.2f}) | M1={p_m1:.3f} M3={p_m3:.3f} | Ticket #{res.order}")
                self.active_tickets["M1_M3"] = res.order

    def evaluate_sm1(self, df_live: pd.DataFrame, now_utc: datetime):
        """Engine 3: Upgraded SM1 Swing Alpha + VWAP Discount."""
        cfg = self.get_config().get("SM1", {})
        if not cfg.get("ENABLED", False):
            return

        has_pos = len([p for p in (mt5.positions_get(symbol=SYMBOL) or []) if p.magic in [MAGIC_SM1]]) > 0
        if has_pos or (time.time() < self.cooldowns["SM1"]):
            return

        is_open, _, _ = is_market_open(SYMBOL, now_utc)
        if not is_open:
            return

        # Global Sunday Reopen Blackout (Until Monday 00:00:00 UTC)
        dow = now_utc.weekday()
        if dow == 6 or (dow == 0 and now_utc.hour < 0):
            return

        # Friday Pre-Liquidation Window (15:30 NY)
        if is_friday_pre_liquidation_cutoff(now_utc):
            return

        # Extended US Macro News & NY Cash Open Blackout (12:15 - 13:30 UTC / 8:15 - 9:30 AM NY)
        if (now_utc.hour == 12 and now_utc.minute >= 15) or (now_utc.hour == 13 and now_utc.minute <= 30):
            return

        blackout_hours = cfg.get("SESSION_BLACKOUT_HOURS", [13, 14, 15])
        if now_utc.hour in blackout_hours:
            return

        sm1_cols = self.legacy_cfg['sm1_feats']
        gate_cols = self.legacy_cfg['m3_feats']

        for col in sm1_cols + gate_cols:
            if col not in df_live.columns:
                df_live[col] = 0.0

        X_sm1 = df_live[sm1_cols].fillna(0.0).iloc[[-1]]
        sm1_probs = self.sm1_model.predict(X_sm1)[0]
        sm1_up, sm1_dn = sm1_probs[2], sm1_probs[0]

        X_gate = df_live[gate_cols].fillna(0.0).iloc[[-1]]
        m3_probs = self.m3_model.predict(X_gate)[0]
        try:
            m3_success = m3_probs[2]
        except Exception:
            m3_success = float(np.atleast_1d(m3_probs)[-1])

        sm1_thr = float(cfg.get("SM1_ALPHA_THR", 0.33))
        m3_thr = float(cfg.get("SM1_GATE_THR", 0.15))
        vwap = float(df_live['dist_daily_vwap'].iloc[-1])
        min_vwap = float(cfg.get("MIN_VWAP_DISCOUNT", -1.5))
        max_vwap = float(cfg.get("MAX_VWAP_DISCOUNT", 0.3))
        rsi_14 = float(df_live['rsi_14'].iloc[-1])

        trade_side = None
        if (sm1_up >= sm1_thr) and (m3_success >= m3_thr) and (min_vwap <= vwap <= max_vwap) and (rsi_14 < 48):
            trade_side = "BUY"
        elif (sm1_dn >= sm1_thr) and (m3_success >= m3_thr) and (-max_vwap <= vwap <= -min_vwap) and (rsi_14 > 52):
            trade_side = "SELL"

        if trade_side:
            tick = mt5.symbol_info_tick(SYMBOL)
            if not tick:
                return
            atr = float(df_live['atr_15'].iloc[-1])
            sl_dist = atr * float(cfg.get("SL_ATR_MULT", 1.0))
            tp_dist = atr * float(cfg.get("TP_ATR_MULT", 3.0))
            risk_pct = float(cfg.get("RISK_PCT", 1.0))
            lot = self.calculate_lot_size(sl_dist, risk_pct)
            p0 = tick.ask if trade_side == "BUY" else tick.bid
            sl = round(p0 - sl_dist if trade_side == "BUY" else p0 + sl_dist, 2)
            tp = round(p0 + tp_dist if trade_side == "BUY" else p0 - tp_dist, 2)

            req = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": SYMBOL,
                "volume": float(lot),
                "type": mt5.ORDER_TYPE_BUY if trade_side == "BUY" else mt5.ORDER_TYPE_SELL,
                "price": p0,
                "sl": sl,
                "tp": tp,
                "deviation": 20,
                "magic": MAGIC_SM1,
                "comment": f"ANT XAU SM1 ({risk_pct}%)",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": get_filling_mode(SYMBOL),
            }
            res = send_guarded_entry_order(req, log)
            if res and res.retcode == mt5.TRADE_RETCODE_DONE:
                log(f"🚀 EXECUTION SUCCESS [SM1]: {trade_side} {lot} lots @ {p0:.2f} | SL: {sl:.2f} (-${sl_dist:.2f}) | TP: {tp:.2f} (+${tp_dist:.2f}) | Ticket #{res.order}")
                self.active_tickets["SM1"] = res.order

    def evaluate_eei(self, df_live: pd.DataFrame, now_utc: datetime):
        """Engine 4: Early Expansion Ignition (EEI) Baseline Engine."""
        cfg = self.get_config().get("EEI_EARLY_IGNITION", {})
        if not cfg.get("ENABLED", False):
            return

        # [NEW] NY Afternoon Deadzone Block (16:00 - 19:00 UTC)
        if 16 <= now_utc.hour < 19:
            return

        # [NEW] Extended US Macro News & NY Cash Open Blackout (12:15 - 13:30 UTC / 8:15 - 9:30 AM NY)
        if (now_utc.hour == 12 and now_utc.minute >= 15) or (now_utc.hour == 13 and now_utc.minute <= 30):
            return
            
        # [NEW] Mean-Reversion Guard (Block if distance from M15 EMA50 > 0.8 ATR)
        if len(df_live) > 50:
            import numpy as np
            c_col = 'Close' if 'Close' in df_live.columns else 'close'
            h_col = 'High' if 'High' in df_live.columns else 'high'
            l_col = 'Low' if 'Low' in df_live.columns else 'low'
            last_c = float(df_live[c_col].iloc[-1])
            ema50 = float(df_live[c_col].ewm(span=50).mean().iloc[-1])
            tr = np.maximum(df_live[h_col] - df_live[l_col], np.maximum(abs(df_live[h_col] - df_live[c_col].shift()), abs(df_live[l_col] - df_live[c_col].shift())))
            atr14 = float(tr.rolling(14).mean().iloc[-1])
            dist_atr = abs(last_c - ema50) / (atr14 + 1e-9)
            if dist_atr > 0.8:
                return


        has_pos = len([p for p in (mt5.positions_get(symbol=SYMBOL) or []) if p.magic == MAGIC_EEI]) > 0
        if has_pos or (time.time() < self.cooldowns["EEI"]):
            return

        # 1. Market Hours Guard
        is_open, mkt_reason, _ = is_market_open(SYMBOL, now_utc)
        if not is_open:
            return

        # 2. Global Sunday Reopen Blackout (Until Monday 00:00:00 UTC)
        dow = now_utc.weekday()
        if dow == 6 or (dow == 0 and now_utc.hour < 0):
            return

        # 3. Friday Pre-Liquidation Window (15:30 NY)
        if is_friday_pre_liquidation_cutoff(now_utc):
            return

        # 4. Session Gate: 07:00 to 18:00 UTC
        h_utc = now_utc.hour
        session_start = int(cfg.get("SESSION_START_UTC", 7))
        session_end = int(cfg.get("SESSION_END_UTC", 18))
        if not (session_start <= h_utc <= session_end):
            return

        cut = float(cfg.get("MODEL_CUTOFF", 0.25))
        self.eei_detector.enable_h1_filter = bool(cfg.get("ENABLE_H1_FILTER", True))
        self.eei_detector.h1_bull_thresh = float(cfg.get("H1_BULL_THRESH", 0.50))
        self.eei_detector.h1_bear_thresh = float(cfg.get("H1_BEAR_THRESH", 0.50))
        self.eei_detector.sl_mult = float(cfg.get("SL_ATR_MULT", 1.50))
        self.eei_detector.tp_mult = float(cfg.get("TP_ATR_MULT", 3.00))
        self.eei_detector.m1_edge_threshold = float(cfg.get("M1_EDGE_CUTOFF", 50.0))

        # Compute p_h1 from live MTF slice
        try:
            mtf_slice = self.compute_mtf_live_slice()
            latest_mtf = mtf_slice.iloc[-1]
            b = self.mtf_bundle
            p_h1 = float(b["clf_h1"].predict_proba(latest_mtf[b["h1_features"]].fillna(0.0).values.reshape(1, -1))[0, 1])
        except Exception:
            p_h1 = None

        eval_res = self.eei_detector.evaluate_live_candle(df_live, now_utc, threshold_override=cut, p_h1=p_h1)

        trade_side = eval_res.get("signal")
        if trade_side in ["BUY", "SELL"]:
            tick = mt5.symbol_info_tick(SYMBOL)
            if not tick:
                return

            cur_atr = eval_res["atr"]
            sl_dist = eval_res["sl_dist"]
            tp_dist = eval_res["tp_dist"]
            from trading.portfolio_risk_governor import get_governed_risk_state
            gov_state = get_governed_risk_state()
            risk_pct = float(gov_state["effective_risk_pct"]) if gov_state.get("enabled") else float(cfg.get("RISK_PCT", 0.80))
            lot = self.calculate_lot_size(sl_dist, risk_pct, sizing_capital=gov_state.get("sizing_capital"))
            log(f"[EEI RISK GOVERNOR] {gov_state['tier_label']} | EffRisk={risk_pct:.2f}% | SizingCap=${gov_state['sizing_capital']:,.0f} | 20dVol={gov_state['realized_vol_20d_pct']:.1f}% | DD={gov_state['drawdown_pct']:.1f}%")

            p0 = tick.ask if trade_side == "BUY" else tick.bid
            sl = round(p0 - sl_dist if trade_side == "BUY" else p0 + sl_dist, 2)
            tp = round(p0 + tp_dist if trade_side == "BUY" else p0 - tp_dist, 2)

            req = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": SYMBOL,
                "volume": float(lot),
                "type": mt5.ORDER_TYPE_BUY if trade_side == "BUY" else mt5.ORDER_TYPE_SELL,
                "price": p0,
                "sl": sl,
                "tp": tp,
                "deviation": 20,
                "magic": MAGIC_EEI,
                "comment": f"ANT XAU EEI ({risk_pct}%)",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": get_filling_mode(SYMBOL),
            }
            res = send_guarded_entry_order(req, log)
            if res and res.retcode == mt5.TRADE_RETCODE_DONE:
                log(f"🚀 EXECUTION SUCCESS [EEI]: {trade_side} {lot} lots @ {p0:.2f} | SL: {sl:.2f} (-${sl_dist:.2f}) | TP: {tp:.2f} (+${tp_dist:.2f}) | P(3.5ATR)={eval_res['prob']:.3f} | Ticket #{res.order}")
                self.active_tickets["EEI"] = res.order
                self.eei_detector.mark_swing_signaled(eval_res["swing_origin_time"])
            else:
                log(f"❌ EXECUTION FAILED [EEI]: {getattr(res, 'comment', 'Unknown')}")

    def write_telemetry(self, df_live: pd.DataFrame, now_utc: datetime):
        """Broadcasts live model probabilities, positions, and engine states to telemetry_XAUUSD.json."""
        try:
            cfg = self.get_config()
            xau_pos = mt5.positions_get(symbol=SYMBOL) or []
            orders = mt5.orders_get(symbol=SYMBOL) or []

            active_trades = []
            pos_m1 = []
            pos_sm1 = []
            pos_sn = []
            pos_eei = []
            for p in xau_pos:
                if p.magic in ALL_MAGICS:
                    if p.magic == MAGIC_M1M3:
                        eng = "M1_M3"
                    elif p.magic == MAGIC_SM1:
                        eng = "SM1"
                    elif p.magic in [MAGIC_SNIPER_MKT, MAGIC_SNIPER_LMT]:
                        eng = "SNIPER"
                    else:
                        eng = "EEI"
                    p_dict = {
                        "ticket": p.ticket,
                        "engine": eng,
                        "type": "BUY" if p.type == mt5.ORDER_TYPE_BUY else "SELL",
                        "side": "BUY" if p.type == mt5.ORDER_TYPE_BUY else "SELL",
                        "volume": p.volume,
                        "price_open": p.price_open,
                        "price_current": p.price_current,
                        "sl": p.sl,
                        "tp": p.tp,
                        "profit": round(p.profit, 2)
                    }
                    active_trades.append(p_dict)
                    if p.magic == MAGIC_M1M3:
                        pos_m1.append(p_dict)
                    elif p.magic == MAGIC_SM1:
                        pos_sm1.append(p_dict)
                    elif p.magic in [MAGIC_SNIPER_MKT, MAGIC_SNIPER_LMT]:
                        pos_sn.append(p_dict)
                    elif p.magic == MAGIC_EEI:
                        pos_eei.append(p_dict)

            orders_sn = [o for o in orders if o.magic == MAGIC_SNIPER_LMT]

            # MTF state
            mtf_slice = self.compute_mtf_live_slice()
            latest = mtf_slice.iloc[-1]
            b = self.mtf_bundle
            p_d1 = float(b["clf_d1"].predict_proba(latest[b["d1_features"]].fillna(0.0).values.reshape(1, -1))[0, 1])
            p_h4 = float(b["clf_h4"].predict_proba(latest[b["h4_features"]].fillna(0.0).values.reshape(1, -1))[0, 1])
            p_h1 = float(b["clf_h1"].predict_proba(latest[b["h1_features"]].fillna(0.0).values.reshape(1, -1))[0, 1])
            p_m15 = float(b["clf_m15"].predict_proba(latest[b["m15_features"]].fillna(0.0).values.reshape(1, -1))[0, 1])

            d1_s = "BULL" if p_d1 >= 0.50 else "BEAR"
            h4_s = "BULL" if p_h4 >= 0.50 else "BEAR"
            h1_s = "BULL" if p_h1 >= 0.50 else "BEAR"
            m15_s = "BULL" if p_m15 >= 0.50 else "BEAR"
            mtf_state = f"{d1_s}_{h4_s}_{h1_s}_{m15_s}"

            from analysis.simulation_engine import compute_ml_probabilities, compute_model3_probabilities
            df_std = df_live.reset_index().rename(columns={"Time": "time", "Close": "close", "Open": "open", "High": "high", "Low": "low", "Volume": "volume"})
            m1_arr = compute_ml_probabilities(df_std, SYMBOL, "M15")
            p_m1 = float(m1_arr[-1])
            eval_dir = 1 if p_m1 >= 0.50 else -1
            p_m3 = float(compute_model3_probabilities(df_std, SYMBOL, direction=eval_dir, timeframe="M15")[-1])

            p_sm1_l, p_sm1_s, p_sm3 = 0.50, 0.50, 0.50
            try:
                sm1_cols = self.legacy_cfg['sm1_feats']
                gate_cols = self.legacy_cfg['m3_feats']
                for col in sm1_cols + gate_cols:
                    if col not in df_live.columns:
                        df_live[col] = 0.0
                sm1_probs = self.sm1_model.predict(df_live[sm1_cols].fillna(0.0).iloc[[-1]])[0]
                p_sm1_l, p_sm1_s = float(sm1_probs[2]), float(sm1_probs[0])
                m3_probs = self.m3_model.predict(df_live[gate_cols].fillna(0.0).iloc[[-1]])[0]
                p_sm3 = float(m3_probs[2]) if len(np.atleast_1d(m3_probs)) > 2 else float(np.atleast_1d(m3_probs)[-1])
            except Exception:
                pass

            cd_sn_rem = max(max(0.0, self.cooldowns["SNIPER"] - time.time()), get_remaining_cooldown(SYMBOL, [MAGIC_SNIPER_MKT, MAGIC_SNIPER_LMT], 900.0, "SNIPER"))

            diag_sniper = evaluate_sniper_diagnostics(
                SYMBOL, cfg.get("M15_SNIPER", {}), now_utc, mtf_state, p_h1=p_h1, p_h4=p_h4,
                cooldown_active=(cd_sn_rem > 0), cooldown_rem_sec=cd_sn_rem, open_pos=pos_sn,
                pending_orders=orders_sn
            )
            diag_m1 = evaluate_m1_m3_diagnostics(
                SYMBOL, cfg.get("M1_M3", {}), now_utc, p_m1=p_m1, p_m3=p_m3,
                open_pos=pos_m1
            )
            diag_sm1 = evaluate_sm1_diagnostics(
                SYMBOL, cfg.get("SM1", {}), now_utc, p_sm1_l=p_sm1_l, p_sm1_s=p_sm1_s, p_sm3=p_sm3,
                open_pos=pos_sm1
            )

            # EEI Diagnostics
            eval_eei = self.eei_detector.evaluate_live_candle(df_live, now_utc)
            cd_eei_rem = max(0.0, self.cooldowns["EEI"] - time.time())
            diag_eei = {
                "engine": "EEI_EARLY_IGNITION",
                "strategy": "EARLY_EXPANSION_IGNITION_BASELINE",
                "enabled": cfg.get("EEI_EARLY_IGNITION", {}).get("ENABLED", False),
                "magic": MAGIC_EEI,
                "prob_3_5atr": round(eval_eei.get("prob", 0.0), 4),
                "model_cutoff": float(cfg.get("EEI_EARLY_IGNITION", {}).get("MODEL_CUTOFF", 0.40)),
                "in_detection_zone": eval_eei.get("in_zone", False),
                "dist_from_origin_atr": round(eval_eei.get("dist_from_origin_atr", 0.0), 2),
                "bars_from_origin": eval_eei.get("bars_from_origin", 0),
                "swing_direction": eval_eei.get("swing_dir", "NONE"),
                "signal": eval_eei.get("signal"),
                "reason": eval_eei.get("reason"),
                "sl_atr_mult": float(cfg.get("EEI_EARLY_IGNITION", {}).get("SL_ATR_MULT", 2.50)),
                "tp_atr_mult": float(cfg.get("EEI_EARLY_IGNITION", {}).get("TP_ATR_MULT", 2.75)),
                "cooldown_active": (cd_eei_rem > 0),
                "cooldown_rem_sec": round(cd_eei_rem, 1),
                "open_position": pos_eei[0] if pos_eei else None
            }

            tick = mt5.symbol_info_tick(SYMBOL)
            spot = tick.bid if tick else float(df_live['Close'].iloc[-1])
            atr = float(df_live['atr_15'].iloc[-1]) if 'atr_15' in df_live.columns else 3.0

            telemetry = {
                "timestamp": now_utc.isoformat(),
                "symbol": SYMBOL,
                "spot": round(spot, 2),
                "atr_pips": round(atr * PIP_MULT, 1),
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
        except Exception:
            pass

    def run_cycle(self):
        """Performs a single evaluation cycle with M15 bar caching."""
        quick_bars = fetch_candles(SYMBOL, timeframe=mt5.TIMEFRAME_M15, count=2)
        if quick_bars is None or len(quick_bars) < 2:
            return

        latest_bar_time = pd.to_datetime(quick_bars["time"].iloc[-1], utc=True)
        is_new_bar = (self.last_evaluated_bar_time is None) or (latest_bar_time > self.last_evaluated_bar_time) or (self.cached_df is None)

        now_utc = datetime.now(timezone.utc)

        if is_new_bar:
            df_live = get_xauusd_live_features(SYMBOL)
            if df_live is None or len(df_live) < 100:
                return
            self.cached_df = df_live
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
                from analysis.simulation_engine import compute_ml_probabilities
                df_std = df_live.reset_index().rename(columns={"Time": "time", "Close": "close", "Open": "open", "High": "high", "Low": "low", "Volume": "volume"})
                p_m1 = float(compute_ml_probabilities(df_std, SYMBOL, "M15")[-1])
                d1_s = "BULL" if p_d1 >= 0.50 else "BEAR"
                h4_s = "BULL" if p_h4 >= 0.50 else "BEAR"
                h1_s = "BULL" if p_h1 >= 0.50 else "BEAR"
                m15_s = "BULL" if p_m15 >= 0.50 else "BEAR"
                log(f"⏰ New M15 Bar: {latest_bar_time.strftime('%Y-%m-%d %H:%M:%S')} UTC | XAU: {df_live['Close'].iloc[-1]:.2f} | MTF: {d1_s}_{h4_s}_{h1_s}_{m15_s} (D1:{p_d1:.2f} H4:{p_h4:.2f} H1:{p_h1:.2f} M15:{p_m15:.2f}) | M1: {p_m1:.3f}")
            except Exception as e:
                log(f"⏰ New M15 Bar: {latest_bar_time.strftime('%Y-%m-%d %H:%M:%S')} UTC | XAU: {df_live['Close'].iloc[-1]:.2f}")

            self.manage_orders_and_positions(df_live)
            # Evaluate each engine sequentially
            self.evaluate_m1_m3(df_live, now_utc)
            self.evaluate_sniper(df_live, now_utc)
            self.evaluate_sm1(df_live, now_utc)
            self.evaluate_eei(df_live, now_utc)
            self.write_telemetry(df_live, now_utc)
        else:
            # Intrabar fast path: position monitoring & telemetry with cached features (<1ms, 0% CPU)
            self.manage_orders_and_positions(self.cached_df)
            self.write_telemetry(self.cached_df, now_utc)

def main():
    log("=== XAU/USD AUTONOMOUS QUAD-ENGINE BOT STARTING ===")
    if not initialize_mt5():
        log("❌ MT5 Initialization failed. Exiting.")
        return

    engine = XAUUSDTripleEngine()
    log("🚀 XAU/USD Quad-Engine Portfolio Active (M1_M3, SNIPER, SM1, EEI). Monitoring M15 bars...")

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
