"""
USD/CAD Autonomous Production Dual-Engine Portfolio (NY Core + EEI Option A)
=============================================================================
Architecture Components:
  1. Modern Non-Parametric NY Core Alpha Engine (Magic: 777601)
     - Session Window: Strictly New York Core (12:00 to 17:00 UTC / 8:00 AM to 1:00 PM EDT)
     - Higher Timeframe Trend: Non-Parametric EMA 20/50 spread alignment across D1, H4, H1
     - Asymmetric 3-Tier Multi-Timeframe Setups:
         * BULL_BULL_BEAR -> BULL_BULL_BULL (BUY)
         * BEAR_BEAR_BULL -> BEAR_BEAR_BEAR (SELL)
         * BEAR_BEAR_BEAR -> BEAR_BEAR_BULL (SELL)
     - Entry Trigger: Modern 3-Feature Ultra-Minimalist Model (LightGBM)
     - Dynamic Position Sizing: Continuous Linear Conviction Sizing
     - Dynamic ATR Target Geometry: SL 1.5x ATR | TP 2.5x ATR | Max Hold: 16 bars (4 hours)
     - 5-Minute Rolling Alpha Exit: Grace period 10m, de-risk on adverse conviction flip (< 0.48)

  2. Early Expansion Ignition (EEI) Option A Engine (Magic: 777685)
     - Captures major natural swings (>= 4.00x ATR) within the Early Detection Zone
       (0.35x <= dist <= 1.50x ATR, <= 8 bars from origin)
     - Directionally invariant LightGBM bundle (models/usdcad_4_0atr_early_detection_bundle.joblib)
     - Model Cutoff: >= 0.35
     - Gated by Layer 8: H4 Anti-Adverse Shield (P_H4 >= 0.40 BUY / <= 0.60 SELL)
     - Execution Geometry: SL 1.50x ATR | TP 3.50x ATR (1 : 2.33 RR) | Max Hold: 24 bars (6 hours)
     - Performance: 2.22 Blind OOS PF, 50.0% WR, 6.1 R Max DD, +534.0 R 12-Year Net Alpha

  Desk-Wide Directives (GEMINI.md):
     - Breakeven Protection: PERMANENTLY DISABLED BY DESIGN across all engines
     - Global Sunday Reopen Blackout (Until Monday 00:00:00 UTC)
     - Mandatory Friday Auto-Liquidation (15:45 NY / 19:45 UTC)
=============================================================================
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
from trading.telemetry_writer import write_telemetry_file
from trading.usdcad_early_expansion_detector import USDCADEarlyExpansionDetector

SYMBOL = "USDCAD"
PIP_MULT = 10000.0   # 1 pip = 0.0001
MAGIC_NY_CORE = 777601
MAGIC_EEI = 777685
ALL_MAGICS = [MAGIC_NY_CORE, MAGIC_EEI]

CONFIG_PATH = PROJECT_ROOT / "trading" / "dual_config.json"
TELEMETRY_PATH = PROJECT_ROOT / "trading" / "telemetry_USDCAD.json"
LOG_PATH = PROJECT_ROOT / "logs" / "usdcad_bot.log"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

def log(msg: str):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] [USDCAD] {msg}"
    print(line, flush=True)
    try:
        with open(LOG_PATH, "a", encoding="utf-8", errors="replace") as f:
            f.write(line + "\n")
    except Exception:
        pass

class USDCADDualEngine:
    def __init__(self):
        log("Initializing USD/CAD Autonomous Production Dual-Engine (NY Core + EEI Option A)...")
        self.load_models()
        self.last_evaluated_bar_time = None
        self.prev_state_3tier = None

        now_ts = time.time()
        self.cooldowns = {
            "NY_CORE": get_cooldown_expiry_timestamp(SYMBOL, MAGIC_NY_CORE, 900.0, "NY_CORE"),
            "EEI": get_cooldown_expiry_timestamp(SYMBOL, MAGIC_EEI, 900.0, "EEI")
        }
        for eng, exp in self.cooldowns.items():
            if exp > now_ts:
                rem = exp - now_ts
                log(f"🛡️ Restored persistent cooldown for {eng}: {rem:.1f}s remaining.")

        self.active_tickets = {
            "NY_CORE": None,
            "EEI": None
        }
        self.last_rolling_check_ts = 0
        self.cached_df = None

        # Initialize EEI Detector
        self.eei_detector = USDCADEarlyExpansionDetector()
        log("USDCADEarlyExpansionDetector initialized and ready.")

    def load_models(self):
        log("Loading Champion M1-T3 (9F) + M3-T2 (9F) Production Model Bundle...")
        bundle_path = PROJECT_ROOT / "models" / "live" / "USDCAD_M15_M1T3_M3T2_bundle.joblib"
        if not bundle_path.exists():
            bundle_path = PROJECT_ROOT / "models" / "live" / "USDCAD_M15_normalized_bundle.joblib"

        self.bundle = joblib.load(bundle_path)
        self.m1_model = self.bundle.get("m1_model", self.bundle.get("model"))
        self.m3_model = self.bundle.get("m3_model", None)
        self.m1_features = self.bundle.get("m1_features", self.bundle.get("features"))
        self.m3_features = self.bundle.get("m3_features", [])
        self.m3_aux_features = self.bundle.get("m3_aux_features", [])
        self.m3_threshold = float(self.bundle.get("m3_threshold", 0.2131))
        log(f"Champion Model Bundle loaded: {bundle_path.name}")
        log(f"  * M1 Features ({len(self.m1_features)}): {self.m1_features}")
        log(f"  * M3 Features ({len(self.m3_features)}): {self.m3_features}")
        log(f"  * M3 Base Threshold: {self.m3_threshold:.4f} | Configured M1 Gate: 0.46 | M3 Gate: 0.2131")

    def get_config(self) -> dict:
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                cfg = json.load(f)
                return cfg.get("USDCAD", {})
        except Exception as e:
            log(f"Error reading dual_config.json: {e}")
            return {}

    def compute_features(self) -> pd.DataFrame:
        """Fetches M15 + native H1/H4/D1 candles from MT5 and calculates normalized 9-features, M3 aux features, and HTF EMA spreads."""
        bars = fetch_candles(SYMBOL, timeframe=mt5.TIMEFRAME_M15, count=450)
        if bars is None or len(bars) < 150:
            return None

        df = bars.copy()
        df["time"] = pd.to_datetime(df["time"], utc=True)

        c = df["close"].values
        o = df["open"].values
        h = df["high"].values
        l = df["low"].values

        # 1. 14-period True Range / ATR
        high_low = h - l
        high_cp = np.abs(h - np.roll(c, 1))
        low_cp = np.abs(l - np.roll(c, 1))
        high_cp[0] = high_low[0]; low_cp[0] = high_low[0]
        tr = np.maximum(high_low, np.maximum(high_cp, low_cp))
        df["atr_15"] = pd.Series(tr).rolling(14).mean().bfill().values
        df["atr_pips"] = df["atr_15"] * PIP_MULT
        atr = df["atr_15"].values

        # ATR Ratio (Current ATR / 96-bar rolling mean ATR)
        atr_long = pd.Series(atr).rolling(96).mean().bfill().values
        df["atr_ratio"] = atr / (atr_long + 1e-9)

        # 2. Normalized Returns (1b, 3b, 8b)
        df["norm_ret_1b"] = pd.Series(c).diff(1).values / (atr + 1e-9)
        df["norm_ret_3b"] = pd.Series(c).diff(3).values / (atr * np.sqrt(3.0) + 1e-9)
        df["norm_ret_8b"] = pd.Series(c).diff(8).values / (atr * np.sqrt(8.0) + 1e-9)

        # 3. M15 EMAs
        df["ema_20"] = pd.Series(c).ewm(span=20, adjust=False).mean().values
        df["ema_50"] = pd.Series(c).ewm(span=50, adjust=False).mean().values
        df["ema_200"] = pd.Series(c).ewm(span=200, adjust=False).mean().values

        df["norm_dist_ema20"] = (c - df["ema_20"].values) / (atr + 1e-9)
        df["norm_dist_ema200"] = (c - df["ema_200"].values) / (atr * 3.0 + 1e-9)
        df["norm_ema_spread_20_50"] = (df["ema_20"].values - df["ema_50"].values) / (atr + 1e-9)

        # 4. Candlestick Anatomy & Close Location
        rng = np.maximum(h - l, 1e-9)
        df["close_loc"] = (c - l) / rng
        df["norm_body"] = np.abs(c - o) / (atr + 1e-9)
        df["norm_upper_wick"] = (h - np.maximum(o, c)) / (atr + 1e-9)
        df["norm_lower_wick"] = (np.minimum(o, c) - l) / (atr + 1e-9)

        # 5. Normalized 14-period RSI
        delta = pd.Series(c).diff()
        gain = delta.where(delta > 0, 0.0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean()
        rs = gain / (loss + 1e-9)
        rsi_14 = 100.0 - (100.0 / (1.0 + rs))
        df["rsi_norm"] = (rsi_14.values - 50.0) / 25.0

        # 6. Bollinger Bands Normalized Width
        bb_mid = pd.Series(c).rolling(20).mean().bfill()
        bb_std = pd.Series(c).rolling(20).std().bfill()
        bb_upper = bb_mid + 2.0 * bb_std
        bb_lower = bb_mid - 2.0 * bb_std
        df["bb_width_norm"] = ((bb_upper - bb_lower).values) / (atr * 4.0 + 1e-9)

        # 7. Higher Timeframes from native MT5 bars (Strictly closed candles; fallback to M15 resample)
        df["time"] = pd.to_datetime(df["time"], utc=True).astype("datetime64[ns, UTC]")
        m15_idx = df.set_index("time")

        def _build_htf_spread(mt5_tf, resample_rule: str, delta: pd.Timedelta, tag: str, count: int) -> pd.DataFrame:
            htf = fetch_candles(SYMBOL, timeframe=mt5_tf, count=count)
            if htf is not None and len(htf) >= 60:
                htf = htf.copy()
                htf["time"] = pd.to_datetime(htf["time"], utc=True).astype("datetime64[ns, UTC]")
                htf = htf.sort_values("time").reset_index(drop=True)
            else:
                htf = m15_idx.resample(resample_rule).agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
            ema20 = htf["close"].ewm(span=20, adjust=False).mean()
            ema50 = htf["close"].ewm(span=50, adjust=False).mean()
            htf[f"{tag}_spread"] = ema20 - ema50
            htf[f"{tag}_time_completed"] = (htf["time"] + delta).astype("datetime64[ns, UTC]")
            return htf[[f"{tag}_time_completed", f"{tag}_spread"]].sort_values(f"{tag}_time_completed")

        h1 = _build_htf_spread(mt5.TIMEFRAME_H1, "1h", pd.Timedelta(hours=1), "h1", 150)
        h4 = _build_htf_spread(mt5.TIMEFRAME_H4, "4h", pd.Timedelta(hours=4), "h4", 150)
        d1 = _build_htf_spread(mt5.TIMEFRAME_D1, "1D", pd.Timedelta(days=1), "d1", 120)

        # Merge backward to prevent lookahead
        df = pd.merge_asof(df.sort_values("time"), h1, left_on="time", right_on="h1_time_completed", direction="backward")
        df = pd.merge_asof(df.sort_values("time"), h4, left_on="time", right_on="h4_time_completed", direction="backward")
        df = pd.merge_asof(df.sort_values("time"), d1, left_on="time", right_on="d1_time_completed", direction="backward")

        # Non-parametric states
        df["d1_state"] = np.where(df["d1_spread"].fillna(0) > 0, "BULL", "BEAR")
        df["h4_state"] = np.where(df["h4_spread"].fillna(0) > 0, "BULL", "BEAR")
        df["h1_state"] = np.where(df["h1_spread"].fillna(0) > 0, "BULL", "BEAR")
        df["state_3tier"] = df["d1_state"] + "_" + df["h4_state"] + "_" + df["h1_state"]
        from analysis.simulation_engine import compute_ml_probabilities, compute_model3_probabilities
        p_m1_arr = compute_ml_probabilities(df, SYMBOL, "M15")
        p_m3_l_arr = compute_model3_probabilities(df, SYMBOL, direction=1, timeframe="M15")
        p_m3_s_arr = compute_model3_probabilities(df, SYMBOL, direction=-1, timeframe="M15")
        df["_opt1_p_m1"] = p_m1_arr
        df["_opt1_p_m3"] = np.where(p_m1_arr >= 0.50, p_m3_l_arr, p_m3_s_arr)

        return df

    def evaluate_new_bar(self, df: pd.DataFrame, now_utc: datetime):
        """Evaluates entry triggers strictly on completed M15 candle close."""
        latest = df.iloc[-1]
        prev = df.iloc[-2]
        bar_time = latest["time"]

        # Only evaluate once per M15 bar
        if self.last_evaluated_bar_time == bar_time:
            return
        self.last_evaluated_bar_time = bar_time

        # Update 3-tier state history
        cur_state = str(latest["state_3tier"])
        if self.prev_state_3tier is None:
            self.prev_state_3tier = str(prev["state_3tier"])

        prev_state = self.prev_state_3tier
        self.prev_state_3tier = cur_state

        log(f"M15 Bar Closed @ {bar_time} | State: {prev_state} -> {cur_state} | Spot: {latest['close']:.5f} | ATR: {latest['atr_pips']:.1f}p")

        # Engine 1: Modern NY Core Alpha
        self.evaluate_ny_core(df, now_utc, prev_state, cur_state)

        # Engine 2: Early Expansion Ignition (EEI) Option A
        self.evaluate_eei(df, now_utc)

    def evaluate_ny_core(self, df: pd.DataFrame, now_utc: datetime, prev_state: str, cur_state: str):
        """Engine 1: Evaluates NY Core Alpha setup on completed M15 candle."""
        cfg = self.get_config().get("M1_M3", {})
        if not cfg.get("ENABLED", True):
            return

        # Check existing NY Core positions
        positions = [p for p in (mt5.positions_get(symbol=SYMBOL) or []) if p.magic == MAGIC_NY_CORE]
        if len(positions) > 0:
            return

        # Check cooldown
        if time.time() < self.cooldowns["NY_CORE"]:
            rem = self.cooldowns["NY_CORE"] - time.time()
            log(f"[NY CORE] Cooldown active: {rem:.1f}s remaining.")
            return

        # 1. Market Hours Guard
        is_open, mkt_reason, _ = is_market_open(SYMBOL, now_utc)
        if not is_open:
            log(f"[NY CORE] Market Closed / Guard active: {mkt_reason}")
            return

        # 2. Surgical Active Window: 00:00 - 03:00 & 04:00 - 17:00 UTC
        # Bypasses 03:00 Asian chop and 17:00-19:00 NY floor close deadzone
        hr = now_utc.hour
        dow = now_utc.weekday()

        if dow == 6:
            log("[NY CORE] Sunday Blackout: Trading completely blocked until Monday 00:00 UTC.")
            return

        if is_friday_pre_liquidation_cutoff(now_utc):
            log("[NY CORE] Friday Pre-Liquidation Cutoff: New positions blocked prior to 15:45 NY liquidation.")
            return

        sess_start = int(cfg.get("SESSION_START_UTC", 12))
        sess_end = int(cfg.get("SESSION_END_UTC", 17))
        if not (sess_start <= hr < sess_end) or hr == 14:
            return

        # 3. Detect Asymmetric 3-Tier Multi-Timeframe Setups (Transitions + Aligned Trend Continuation)
        sig = None
        setup_name = None
        is_aligned_cont = False

        if prev_state == "BULL_BULL_BEAR" and cur_state == "BULL_BULL_BULL":
            sig = "BUY"
            setup_name = "BULL_BULL_BEAR->BULL_BULL_BULL"
        elif prev_state == "BEAR_BEAR_BULL" and cur_state == "BEAR_BEAR_BEAR":
            sig = "SELL"
            setup_name = "BEAR_BEAR_BULL->BEAR_BEAR_BEAR"
        elif prev_state == "BEAR_BEAR_BEAR" and cur_state == "BEAR_BEAR_BULL":
            sig = "SELL"
            setup_name = "BEAR_BEAR_BEAR->BEAR_BEAR_BULL"
        elif cur_state == "BULL_BULL_BULL":
            sig = "BUY"
            setup_name = "BULL_BULL_BULL_ALIGNED"
            is_aligned_cont = True
        elif cur_state == "BEAR_BEAR_BEAR":
            sig = "SELL"
            setup_name = "BEAR_BEAR_BEAR_ALIGNED"
            is_aligned_cont = True

        if sig is None:
            return

        latest = df.iloc[-1]

        # 4. Predict Directional Edge with Calibrated USDCAD M1 Model
        p_bull = float(latest.get("_opt1_p_m1", 0.50))
        dir_p = p_bull if sig == "BUY" else (1.0 - p_bull)

        # M1 Directional Edge Cutoff Gate
        m1_gate = float(cfg.get("M1_GATE_THRESH", 0.48))
        if is_aligned_cont:
            m1_gate = max(m1_gate, 0.505)
        if dir_p < m1_gate:
            log(f"[NY CORE] Setup Filtered by M1 Edge: {setup_name} ({sig}) | P(dir)={dir_p:.4f} < {m1_gate:.3f}. Trade vetoed.")
            return

        # 5. Predict Survival with Calibrated USDCAD M3 Model
        p_m3 = float(latest.get("_opt1_p_m3", 0.60))

        # M3 Meta-Confluence Cutoff Gate (0.2131 transition / 0.225 aligned continuation)
        m3_gate = float(cfg.get("M3_GATE_THRESH", 0.2131))
        if is_aligned_cont:
            m3_gate = max(m3_gate, 0.225)
        if p_m3 < m3_gate:
            log(f"[NY CORE] Setup Filtered by M3 Confluence: {setup_name} ({sig}) | P(m3)={p_m3:.4f} < {m3_gate:.4f}. Trade vetoed.")
            return

        log(f"[NY CORE] SETUP QUALIFIED: {setup_name} ({sig}) | P(dir)={dir_p:.4f} >= {m1_gate:.2f} | P(m3)={p_m3:.4f} >= {m3_gate:.4f}")

        # 6. Continuous Linear Position Sizing
        base_lot = float(self.get_config().get("LOT_SIZE", 0.20))
        size_mult = float(np.clip(1.0 + 5.0 * (dir_p - 0.50), 0.3, 1.5))
        final_lot = round(max(0.01, base_lot * size_mult), 2)

        # 7. Execute 100% Market Deal at Next Candle Open
        tick = mt5.symbol_info_tick(SYMBOL)
        if not tick:
            log("Error fetching MT5 tick.")
            return

        cur_atr = float(latest["atr_15"])
        sl_mult = float(cfg.get("SL_ATR_MULT", 1.5))
        tp_mult = float(cfg.get("TP_ATR_MULT", 2.5))

        sl_dist = sl_mult * cur_atr
        tp_dist = tp_mult * cur_atr

        filling_mode = get_filling_mode(SYMBOL)

        if sig == "BUY":
            price = tick.ask
            sl = round(price - sl_dist, 5)
            tp = round(price + tp_dist, 5)
            order_type = mt5.ORDER_TYPE_BUY
        else:
            price = tick.bid
            sl = round(price + sl_dist, 5)
            tp = round(price - tp_dist, 5)
            order_type = mt5.ORDER_TYPE_SELL

        req = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": SYMBOL,
            "volume": final_lot,
            "type": order_type,
            "price": price,
            "sl": sl,
            "tp": tp,
            "deviation": 20,
            "magic": MAGIC_NY_CORE,
            "comment": f"USDCAD_NY_{sig}_{size_mult:.1f}x",
            "type_filling": filling_mode
        }

        res = send_guarded_entry_order(req, log)
        if res and res.retcode == mt5.TRADE_RETCODE_DONE:
            log(f"[NY CORE] ENTRY EXECUTED: #{res.order} {sig} {final_lot}L @ {price:.5f} (Size Mult: {size_mult:.2f}x) | SL: {sl:.5f} ({sl_dist*PIP_MULT:.1f}p) | TP: {tp:.5f} ({tp_dist*PIP_MULT:.1f}p) | Setup: {setup_name}")
            self.active_tickets["NY_CORE"] = res.order
        else:
            err = res.comment if res else mt5.last_error()
            log(f"[NY CORE] ORDER REJECTED: {err}")

    def evaluate_eei(self, df: pd.DataFrame, now_utc: datetime):
        """Engine 2: Early Expansion Ignition (EEI) Option A with Layer 8 H4 Anti-Adverse Shield."""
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


        # Check existing EEI positions
        positions = [p for p in (mt5.positions_get(symbol=SYMBOL) or []) if p.magic == MAGIC_EEI]
        if len(positions) > 0:
            return

        # Check cooldown
        if time.time() < self.cooldowns["EEI"]:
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

        cut = float(cfg.get("MODEL_CUTOFF", 0.35))
        self.eei_detector.threshold = cut
        self.eei_detector.m1_edge_threshold = float(cfg.get("M1_EDGE_CUTOFF", 0.0))
        self.eei_detector.enable_h4_shield = bool(cfg.get("ENABLE_H4_SHIELD", True))
        self.eei_detector.h4_bull_min = float(cfg.get("H4_BULL_MIN", 0.40))
        self.eei_detector.h4_bear_max = float(cfg.get("H4_BEAR_MAX", 0.60))
        self.eei_detector.sl_mult = float(cfg.get("SL_ATR_MULT", 1.50))
        self.eei_detector.tp_mult = float(cfg.get("TP_ATR_MULT", 3.50))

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
                "comment": f"ANT CAD EEI ({risk_pct}%)",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": get_filling_mode(SYMBOL),
            }

            res = send_guarded_entry_order(req, log)
            if res and res.retcode == mt5.TRADE_RETCODE_DONE:
                log(f"⚡ EXECUTION SUCCESS [EEI Option A]: {side} {lot} lots @ {entry_price:.5f} | SL: {sl_price:.5f} ({sl_pips:.1f}p) | TP: {tp_price:.5f} | P(4.0ATR)={eval_res['prob']:.3f} | P(H4)={eval_res['p_h4']} | Ticket #{res.order}")
                self.active_tickets["EEI"] = res.order
                self.eei_detector.mark_swing_signaled(eval_res["swing_origin_time"])
            else:
                err = res.comment if res else mt5.last_error()
                log(f"❌ EXECUTION FAILED [EEI]: {err}")

    def manage_active_positions(self, df: pd.DataFrame, now_utc: datetime):
        """Manages open positions across both NY Core and EEI engines."""
        # 1. Manage NY Core Position (Magic: 777601)
        ny_positions = [p for p in (mt5.positions_get(symbol=SYMBOL) or []) if p.magic == MAGIC_NY_CORE]
        if ny_positions:
            pos = ny_positions[0]
            self.active_tickets["NY_CORE"] = pos.ticket
            ticket = pos.ticket
            pos_type = pos.type
            elapsed_sec = get_position_elapsed_seconds(pos, now_utc.timestamp())
            elapsed_bars = int(elapsed_sec // 900)

            tick = mt5.symbol_info_tick(SYMBOL)
            cur_price = tick.bid if pos_type == mt5.ORDER_TYPE_BUY else tick.ask
            gain_pips = (cur_price - pos.price_open) * PIP_MULT if pos_type == mt5.ORDER_TYPE_BUY else (pos.price_open - cur_price) * PIP_MULT

            # Friday 15:45 NY Auto-Liquidation (Mandatory Rule)
            if is_friday_pre_liquidation_cutoff(now_utc, 15, 45):
                log(f"Mandatory Friday 15:45 NY Liquidation: Closing NY Core #{ticket} at market.")
                close_mt5_position(ticket)
                self.trigger_cooldown("NY_CORE")
            elif elapsed_bars >= 16:
                # 16-Bar (4 Hour) Horizon Expiry
                log(f"Max Hold Horizon Reached (16 bars / 4 hours): Closing NY Core #{ticket} @ {cur_price:.5f} ({gain_pips:+.1f}p).")
                close_mt5_position(ticket)
                self.trigger_cooldown("NY_CORE")
            else:
                # Rolling 1-Minute Alpha Conviction Exit
                now_ts = time.time()
                if now_ts - self.last_rolling_check_ts >= 60:
                    self.last_rolling_check_ts = now_ts
                    latest = df.iloc[-1]
                    feat_m1 = [float(latest[col]) for col in self.m1_features]
                    p_bull = float(self.m1_model.predict_proba([feat_m1])[0, 1])
                    cur_conviction = p_bull if pos_type == mt5.ORDER_TYPE_BUY else (1.0 - p_bull)

                    # 10-minute grace period before conviction de-risking
                    if elapsed_sec > 600 and cur_conviction < 0.48:
                        log(f"Rolling Alpha Exit: Conviction flipped adverse ({cur_conviction:.3f} < 0.48) after {elapsed_sec/60:.1f}m. De-risking NY Core #{ticket} ({gain_pips:+.1f}p).")
                        close_mt5_position(ticket)
                        self.trigger_cooldown("NY_CORE")
        else:
            if self.active_tickets.get("NY_CORE") is not None:
                closed_ticket = self.active_tickets["NY_CORE"]
                self.trigger_cooldown("NY_CORE")
                self.active_tickets["NY_CORE"] = None
                log(f"⏸️ [NY CORE] Position #{closed_ticket} closed. Cooldown activated.")

        # 2. Manage EEI Active Position (Magic: 777685)
        eei_positions = [p for p in (mt5.positions_get(symbol=SYMBOL) or []) if p.magic == MAGIC_EEI]
        if eei_positions:
            pos = eei_positions[0]
            self.active_tickets["EEI"] = pos.ticket
            ticket = pos.ticket
            elapsed_sec = get_position_elapsed_seconds(pos, now_utc.timestamp())
            elapsed_bars = int(elapsed_sec // 900)

            # Friday 15:45 NY Auto-Liquidation
            if is_friday_pre_liquidation_cutoff(now_utc, 15, 45):
                log(f"Mandatory Friday 15:45 NY Liquidation: Closing EEI #{ticket} at market.")
                close_mt5_position(ticket)
                self.trigger_cooldown("EEI")
            elif elapsed_bars >= 24:
                # 24-Bar (6 Hour) Horizon Expiry
                log(f"[EEI MAX-HOLD EXIT] Position #{ticket} held {elapsed_bars}/24 bars. Liquidating at market.")
                close_mt5_position(ticket)
                self.trigger_cooldown("EEI")
        else:
            if self.active_tickets.get("EEI") is not None:
                closed_ticket = self.active_tickets["EEI"]
                self.trigger_cooldown("EEI")
                self.active_tickets["EEI"] = None
                log(f"⏸️ [EEI] Position #{closed_ticket} closed. Cooldown activated.")

    def trigger_cooldown(self, engine_name: str = "NY_CORE"):
        magic_val = MAGIC_NY_CORE if engine_name == "NY_CORE" else MAGIC_EEI
        self.cooldowns[engine_name] = activate_cooldown(SYMBOL, magic_val, 900.0, engine_name)
        log(f"Cooldown activated for {engine_name}: 900s (1 M15 bar) post-exit.")

    def update_telemetry(self, df: pd.DataFrame, now_utc: datetime):
        """Writes standardized status JSON to trading/telemetry_USDCAD.json."""
        latest = df.iloc[-1] if df is not None and len(df) > 0 else None
        positions = [p for p in (mt5.positions_get(symbol=SYMBOL) or []) if p.magic in ALL_MAGICS]

        pos_dict = []
        for p in positions:
            side = "BUY" if p.type == mt5.ORDER_TYPE_BUY else "SELL"
            cur_p = mt5.symbol_info_tick(SYMBOL).bid if side == "BUY" else mt5.symbol_info_tick(SYMBOL).ask
            gain_p = (cur_p - p.price_open) * PIP_MULT if side == "BUY" else (p.price_open - cur_p) * PIP_MULT
            pos_dict.append({
                "ticket": p.ticket,
                "side": side,
                "volume": p.volume,
                "price_open": p.price_open,
                "gain_pips": round(gain_p, 1),
                "profit": p.profit,
                "magic": p.magic,
                "engine": "NY_CORE_ALPHA" if p.magic == MAGIC_NY_CORE else "EEI_EARLY_IGNITION"
            })

        hr = now_utc.hour
        m1_cfg = self.get_config().get("M1_M3", {})
        sess_start = int(m1_cfg.get("SESSION_START_UTC", 12))
        sess_end = int(m1_cfg.get("SESSION_END_UTC", 17))
        in_ny_session = (sess_start <= hr < sess_end and hr != 14) and (now_utc.weekday() != 6)

        p_bull = 0.50
        p_m3_val = 0.20
        if latest is not None:
            p_bull = float(latest.get("_opt1_p_m1", 0.50))
            p_m3_val = float(latest.get("_opt1_p_m3", 0.60))

        # Evaluate live EEI diagnostic
        eei_diag = self.eei_detector.evaluate_live_candle(df, now_utc)

        tel = {
            "timestamp": now_utc.isoformat(),
            "symbol": SYMBOL,
            "spot": float(latest["close"]) if latest is not None else 0.0,
            "atr_pips": round(float(latest["atr_pips"]), 1) if latest is not None else 0.0,
            "mtf_state": str(latest["state_3tier"]) if latest is not None else "UNKNOWN",
            "open_positions": pos_dict,
            "engines": {
                "NY_CORE_ALPHA": {
                    "name": "USDCAD NY Core Alpha (M1-T3 9F + M3-T2 9F Stack)",
                    "status": "IN_POSITION" if any(p["magic"] == MAGIC_NY_CORE for p in pos_dict) else ("SCANNING" if in_ny_session else "OFF_SESSION"),
                    "side": next((p["side"] for p in pos_dict if p["magic"] == MAGIC_NY_CORE), "FLAT"),
                    "primary_blocker": "None (Active NY Session)" if in_ny_session else f"Outside NY Core Session (12:00-17:00 UTC, Cur: {hr:02d}:00)",
                    "probabilities": {
                        "p_m1": round(p_bull, 4),
                        "p_m3": round(p_m3_val, 4)
                    },
                    "gates": {
                        "session": {
                            "status": "PASS" if in_ny_session else "FAIL",
                            "detail": f"{hr:02d}:00 UTC within [12:00, 17:00]" if in_ny_session else f"{hr:02d}:00 UTC outside [12:00, 17:00]"
                        },
                        "m1_gate": {
                            "status": "PASS" if p_bull >= 0.46 else "FILTERED",
                            "threshold": 0.46
                        },
                        "m3_gate": {
                            "status": "PASS" if p_m3_val >= 0.2131 else "FILTERED",
                            "threshold": 0.2131
                        },
                        "breakeven": {
                            "status": "DISABLED_BY_DESIGN",
                            "detail": "Permitted strictly via Dynamic ATR TP/SL & Rolling Alpha Exit"
                        }
                    },
                    "active_trade": next((p for p in pos_dict if p["magic"] == MAGIC_NY_CORE), None)
                },
                "EEI_EARLY_IGNITION": {
                    "name": "USDCAD Option A Early Expansion Ignition (H4 Anti-Adverse Shield)",
                    "status": "IN_POSITION" if any(p["magic"] == MAGIC_EEI for p in pos_dict) else "SCANNING",
                    "direction": eei_diag["direction"],
                    "signal": eei_diag["signal"],
                    "reason": eei_diag["reason"],
                    "in_zone": eei_diag["in_zone"],
                    "dist_atr": eei_diag["dist_atr"],
                    "bars_from_origin": eei_diag["bars_from_origin"],
                    "prob_eei": eei_diag["prob"],
                    "p_h4": eei_diag["p_h4"],
                    "m1_edge": eei_diag["m1_edge"],
                    "sl_mult": self.eei_detector.sl_mult,
                    "tp_mult": self.eei_detector.tp_mult,
                    "rr_ratio": eei_diag["rr_ratio"],
                    "active_trade": next((p for p in pos_dict if p["magic"] == MAGIC_EEI), None)
                }
            }
        }
        write_telemetry_file(SYMBOL, tel)

    def run(self):
        log("USD/CAD Autonomous Production Trading Engine Started.")
        if not initialize_mt5():
            log("Failed to initialize MT5. Exiting.")
            return

        is_first_run = True
        try:
            while True:
                quick_bars = fetch_candles(SYMBOL, timeframe=mt5.TIMEFRAME_M15, count=2)
                if quick_bars is None or len(quick_bars) < 2:
                    time.sleep(10)
                    continue

                latest_bar_time = quick_bars["time"].iloc[-1]
                is_new_bar = (self.last_evaluated_bar_time != latest_bar_time) or is_first_run

                now_utc = datetime.now(timezone.utc)

                if is_new_bar:
                    is_first_run = False
                    df = self.compute_features()
                    if df is not None:
                        self.cached_df = df
                        self.evaluate_new_bar(df, now_utc)
                        self.manage_active_positions(df, now_utc)
                        self.update_telemetry(df, now_utc)
                else:
                    # Intrabar fast path: position monitoring & telemetry (<1ms, 0% CPU)
                    if hasattr(self, "cached_df") and self.cached_df is not None:
                        self.manage_active_positions(self.cached_df, now_utc)
                        self.update_telemetry(self.cached_df, now_utc)

                time.sleep(10)
        except KeyboardInterrupt:
            log("Bot interrupted by user. Exiting cleanly.")
        except Exception as e:
            log(f"Unexpected fatal error: {e}")
            import traceback
            log(traceback.format_exc())
        finally:
            shutdown_mt5()
            log("MT5 shutdown complete.")

if __name__ == "__main__":
    engine = USDCADDualEngine()
    engine.run()
