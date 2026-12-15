"""
Centurion Alpha (CFM-100) Live Production Engine
Autonomous multi-pair portfolio execution engine for the 6-pair elite basket:
AUDJPY, GBPJPY, USDCAD, AUDUSD, GBPUSD, EURUSD

Key Architectural Pillars:
1. Dedicated dual-headed LightGBM models per pair (Long + Short)
2. 200-EMA Macro Regime Gatekeeper (No counter-trend exhaustion trades)
3. EMA 9/21 Microstructure Flow Confluence
4. Asymmetric Dynamic ATR TP & SL (TP: 1.3x ATR, SL: 1.0x ATR)
5. Strict Daily Loss Circuit Breaker (-10.0 pips daily loss limit)
6. Daily Profit Target Banking (+100.0 pips)
7. Max 2 Simultaneous Open Portfolio Positions
8. Dedicated Magic Numbers (999010 - 999060) and comments (CFM100:<PAIR>)
9. Strict adherence to GEMINI.md:
   - Breakeven protection PERMANENTLY DISABLED
   - Global Sunday Reopen Blackout until Monday 00:00:00 UTC
   - Mandatory Friday Auto-Liquidation at 15:45 America/New_York
"""

import os
import sys
import time
import json
import logging
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict, List, Optional, Any

import numpy as np
import pandas as pd
import MetaTrader5 as mt5
import joblib

try:
    from zoneinfo import ZoneInfo
except ImportError:
    from backports.zoneinfo import ZoneInfo

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from trading.mt5_feed import initialize_mt5, shutdown_mt5, fetch_candles, mt5_ts_to_utc_epoch
from trading.bot_manager import get_filling_mode, close_mt5_position, send_guarded_entry_order
from trading.market_hours import is_market_open
from research.new_100pips_system.atr_adaptive_engine import engineer_features

# Paths
MODEL_DIR = PROJECT_ROOT / "trading" / "centurion_models"
LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
ENGINE_LOG = LOG_DIR / "centurion_engine.log"
TELEMETRY_FILE = PROJECT_ROOT / "trading" / "telemetry_CENTURION.json"

# Logging setup
logger = logging.getLogger("CenturionEngine")
logger.setLevel(logging.INFO)
file_handler = logging.FileHandler(ENGINE_LOG, encoding="utf-8")
file_handler.setFormatter(logging.Formatter("[%(asctime)s UTC] %(levelname)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
stream_handler = logging.StreamHandler(sys.stdout)
stream_handler.setFormatter(logging.Formatter("[%(asctime)s] %(message)s", datefmt="%H:%M:%S"))
logger.addHandler(file_handler)
logger.addHandler(stream_handler)


def log(msg: str):
    logger.info(msg)


class CenturionPortfolioEngine:
    def __init__(self):
        self.metadata = self._load_metadata()
        self.models = self._load_models()
        self.pairs = list(self.metadata.keys())
        self.last_bar_times = {sym: None for sym in self.pairs}
        self.daily_circuit_breaker_pips = -10.0
        self.daily_profit_target_pips = 100.0
        self.max_concurrent_positions = 2
        self.risk_pct_per_trade = 1.0  # 1.0% equity risk per trade
        log(f"Initialized Centurion Engine with {len(self.pairs)} pairs: {', '.join(self.pairs)}")

    def _load_metadata(self) -> Dict[str, Any]:
        meta_path = MODEL_DIR / "centurion_metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Centurion metadata not found at {meta_path}")
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _load_models(self) -> Dict[str, Dict[str, Any]]:
        models = {}
        for sym in self.metadata.keys():
            l_path = MODEL_DIR / f"{sym}_long.joblib"
            s_path = MODEL_DIR / f"{sym}_short.joblib"
            if not l_path.exists() or not s_path.exists():
                raise FileNotFoundError(f"Missing model files for {sym}: {l_path} or {s_path}")
            models[sym] = {
                "long": joblib.load(l_path),
                "short": joblib.load(s_path),
            }
        return models

    # =========================================================================
    # SCHEDULE & MARKET GUARDS (GEMINI.md Directives)
    # =========================================================================
    def check_market_guards(self) -> Tuple[bool, str]:
        """
        Enforces:
        1. General MT5 market open check
        2. Global Sunday Reopen Blackout (until Monday 00:00:00 UTC)
        3. Mandatory Friday Auto-Liquidation (15:45 America/New_York)
        """
        now_utc = datetime.now(timezone.utc)
        weekday = now_utc.weekday()  # Monday is 0, Sunday is 6

        # 1. Sunday Reopen Blackout (Until Monday 00:00:00 UTC)
        if weekday == 6:
            return False, "Global Sunday Reopen Blackout active until Monday 00:00:00 UTC"

        # 2. Friday Auto-Liquidation Guard (15:45 America/New_York)
        ny_tz = ZoneInfo("America/New_York")
        now_ny = now_utc.astimezone(ny_tz)
        if now_ny.weekday() == 4:  # Friday in New York time
            if now_ny.hour > 15 or (now_ny.hour == 15 and now_ny.minute >= 45):
                self._liquidate_friday_positions()
                return False, "Friday Auto-Liquidation window active (15:45 NY time reached, 100% flat)"

        # 3. Weekend (Saturday or Sunday before 00:00 UTC)
        if now_ny.weekday() == 5:
            return False, "Weekend market closure"

        # 4. Daily Rollover & Reopen Spread Blackout (Mon-Thu 16:45 - 19:00 NY) + Global Market Hours
        is_open, mkt_reason, _ = is_market_open("EURUSD", now_utc)
        if not is_open:
            return False, mkt_reason

        return True, "Market Open & Within Operational Windows"

    def _liquidate_friday_positions(self):
        """Immediately closes any active Centurion positions for the weekend."""
        positions = self.get_active_positions()
        if positions:
            log(f"[FRIDAY 15:45 NY LIQUIDATION] Liquidating {len(positions)} active Centurion positions to cash...")
            for pos in positions:
                ticket = pos["ticket"]
                sym = pos["symbol"]
                ok, err = close_mt5_position(ticket, sym)
                if ok:
                    log(f"   [OK] Liquidated {sym} Ticket #{ticket} at market price.")
                else:
                    log(f"   [ERROR] Failed to liquidate {sym} Ticket #{ticket}: {err}")

    # =========================================================================
    # POSITION & DAILY RISK ACCOUNTING
    # =========================================================================
    def get_active_positions(self) -> List[Dict[str, Any]]:
        """Returns all open MT5 positions belonging to the Centurion engine (magic 999xxx)."""
        if not initialize_mt5():
            return []
        all_positions = mt5.positions_get()
        if not all_positions:
            return []

        active = []
        for p in all_positions:
            if p.magic in [cfg["magic"] for cfg in self.metadata.values()]:
                sym = p.symbol
                pip_m = self.metadata.get(sym, {}).get("pip_mult", 10000.0)
                if p.type == mt5.ORDER_TYPE_BUY:
                    pips = (p.price_current - p.price_open) * pip_m
                else:
                    pips = (p.price_open - p.price_current) * pip_m
                active.append({
                    "ticket": int(p.ticket),
                    "symbol": sym,
                    "direction": "BUY" if p.type == mt5.ORDER_TYPE_BUY else "SELL",
                    "magic": int(p.magic),
                    "volume": float(p.volume),
                    "price_open": float(p.price_open),
                    "price_current": float(p.price_current),
                    "sl": float(p.sl),
                    "tp": float(p.tp),
                    "pips": round(float(pips), 1),
                    "profit": round(float(p.profit), 2),
                    "comment": str(p.comment),
                    "open_time": datetime.fromtimestamp(mt5_ts_to_utc_epoch(p.time), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                })
        return active

    def calculate_daily_realized_pips(self) -> float:
        """Calculates realized pips for all closed Centurion trades today (UTC)."""
        if not initialize_mt5():
            return 0.0
        now_utc = datetime.now(timezone.utc)
        today_start = datetime(now_utc.year, now_utc.month, now_utc.day, tzinfo=timezone.utc)
        start_ts = int(today_start.timestamp())

        # MT5 deal timestamps are stamped in Broker Server Time (UTC+2/+3); pad upper query bound by +4h and filter in True UTC
        deals = mt5.history_deals_get(start_ts - 14400, int(now_utc.timestamp()) + 14400)
        if not deals:
            return 0.0

        daily_pips = 0.0
        magics = set(cfg["magic"] for cfg in self.metadata.values())

        for d in deals:
            if d.magic in magics and d.entry == mt5.DEAL_ENTRY_OUT and mt5_ts_to_utc_epoch(d.time) >= start_ts:
                sym = d.symbol
                pip_m = self.metadata.get(sym, {}).get("pip_mult", 10000.0)
                # Approximate pips from profit and volume
                # If price is available:
                if d.price and d.volume > 0:
                    profit_dollars = d.profit
                    # pip value approx $10 per lot
                    pips = (profit_dollars / (d.volume * 10.0))
                    daily_pips += pips
        return round(daily_pips, 1)

    # =========================================================================
    # LOT SIZING
    # =========================================================================
    def calculate_lot_size(self, symbol: str, sl_pips: float, equity: float) -> float:
        """Calculates lot size based on 1.0% equity risk."""
        risk_dollars = equity * (self.risk_pct_per_trade / 100.0)
        pip_m = self.metadata[symbol]["pip_mult"]

        # Approximate pip value in USD per standard lot
        if "JPY" in symbol:
            pip_val = 6.80  # approx $6.80 per pip on 1 lot JPY pairs
        elif "CAD" in symbol:
            pip_val = 7.30  # approx $7.30 per pip on 1 lot USDCAD
        else:
            pip_val = 10.00  # $10 per pip on EURUSD, GBPUSD, AUDUSD

        raw_lot = risk_dollars / max(sl_pips * pip_val, 1.0)
        lot = round(max(0.01, min(raw_lot, 5.0)), 2)
        return lot

    # =========================================================================
    # SCANNING & EXECUTION
    # =========================================================================
    def scan_and_execute(self):
        """Scans the 6 pairs on completed M15 candles and executes qualifying setups."""
        is_open, guard_reason = self.check_market_guards()
        if not is_open:
            self._write_telemetry(radar=[], status=f"HALTED: {guard_reason}")
            return

        active_positions = self.get_active_positions()
        daily_pips = self.calculate_daily_realized_pips()

        # Check Daily Circuit Breaker
        if daily_pips <= self.daily_circuit_breaker_pips:
            msg = f"CIRCUIT BREAKER TRIGGERED: Daily Realized PnL is {daily_pips} pips (Limit: {self.daily_circuit_breaker_pips}p). Trading halted for today."
            log(f"[RISK GOVERNOR] {msg}")
            self._write_telemetry(radar=[], status=msg, daily_pips=daily_pips, active=active_positions)
            return

        # Check Daily Profit Target Banking
        if daily_pips >= self.daily_profit_target_pips:
            msg = f"PROFIT TARGET BANKED: Daily Realized PnL is +{daily_pips} pips. Target achieved. Desk flat."
            log(f"[RISK GOVERNOR] {msg}")
            self._write_telemetry(radar=[], status=msg, daily_pips=daily_pips, active=active_positions)
            return

        # Check Portfolio Max Concurrent Positions
        can_open = len(active_positions) < self.max_concurrent_positions
        active_symbols = set(p["symbol"] for p in active_positions)

        account = mt5.account_info()
        equity = float(account.equity) if account else 100000.0

        radar = []

        for sym in self.pairs:
            cfg = self.metadata[sym]
            magic = cfg["magic"]
            tp_pips = cfg["tp_pips"]
            sl_pips = cfg["sl_pips"]
            th_long = cfg["threshold_long"]
            th_short = cfg["threshold_short"]
            pip_m = cfg["pip_mult"]

            # Fetch completed M15 candles
            candles = fetch_candles(sym, mt5.TIMEFRAME_M15, count=250, completed_only=True)
            if candles is None or len(candles) < 200:
                continue

            last_bar_time = candles["time"].iloc[-1]
            c_close = candles["close"].iloc[-1]

            # 1. Macro 200-EMA Regime Gatekeeper
            ema200 = candles["close"].ewm(span=200, adjust=False).mean().iloc[-1]
            above_200 = c_close > ema200
            below_200 = c_close < ema200

            # 2. Microstructure EMA 9 / EMA 21 Flow
            ema9 = candles["close"].ewm(span=9, adjust=False).mean().iloc[-1]
            ema21 = candles["close"].ewm(span=21, adjust=False).mean().iloc[-1]
            bull_flow = ema9 > ema21
            bear_flow = ema9 < ema21

            # 3. Model Inference
            X_df = engineer_features(candles, sym)
            X_last = X_df.iloc[-1:].values

            p_long = float(self.models[sym]["long"].predict_proba(X_last)[0, 1])
            p_short = float(self.models[sym]["short"].predict_proba(X_last)[0, 1])

            # Signal Logic
            is_long_signal = (p_long >= th_long and p_long > p_short + 0.02 and above_200 and bull_flow)
            is_short_signal = (p_short >= th_short and p_short > p_long + 0.02 and below_200 and bear_flow)

            radar.append({
                "symbol": sym,
                "p_long": round(p_long, 3),
                "th_long": round(th_long, 3),
                "p_short": round(p_short, 3),
                "th_short": round(th_short, 3),
                "macro_regime": "BULL (Above 200 EMA)" if above_200 else "BEAR (Below 200 EMA)",
                "micro_flow": "BULL (EMA 9>21)" if bull_flow else "BEAR (EMA 9<21)",
                "signal": "BUY" if is_long_signal else ("SELL" if is_short_signal else "NEUTRAL"),
                "bars_time": str(last_bar_time),
            })

            # Execution Gate
            if not can_open or sym in active_symbols:
                continue

            if self.last_bar_times[sym] == last_bar_time:
                continue  # Already processed this candle

            if is_long_signal or is_short_signal:
                is_buy = is_long_signal
                side_str = "BUY" if is_buy else "SELL"
                log(f"[SIGNAL DETECTED] {sym} {side_str} Signal! P(Long)={p_long:.3f} (th={th_long:.3f}), P(Short)={p_short:.3f} (th={th_short:.3f})")

                # Get live tick
                tick = mt5.symbol_info_tick(sym)
                if not tick:
                    log(f"   [ERROR] Cannot get live tick for {sym}")
                    continue

                entry_price = tick.ask if is_buy else tick.bid
                sl_dist = sl_pips / pip_m
                tp_dist = tp_pips / pip_m

                sl_price = round(entry_price - sl_dist, 5 if "JPY" not in sym else 3) if is_buy else round(entry_price + sl_dist, 5 if "JPY" not in sym else 3)
                tp_price = round(entry_price + tp_dist, 5 if "JPY" not in sym else 3) if is_buy else round(entry_price - tp_dist, 5 if "JPY" not in sym else 3)

                lot = self.calculate_lot_size(sym, sl_pips, equity)

                req = {
                    "action": mt5.TRADE_ACTION_DEAL,
                    "symbol": sym,
                    "volume": lot,
                    "type": mt5.ORDER_TYPE_BUY if is_buy else mt5.ORDER_TYPE_SELL,
                    "price": entry_price,
                    "sl": sl_price,
                    "tp": tp_price,
                    "deviation": 10,
                    "magic": magic,
                    "comment": f"CFM100:{sym}",
                    "type_time": mt5.ORDER_TIME_GTC,
                    "type_filling": get_filling_mode(sym),
                }

                res = send_guarded_entry_order(req, log)
                if res and res.retcode == mt5.TRADE_RETCODE_DONE:
                    log(f"   >>> [ORDER EXECUTED] {side_str} {lot} lots of {sym} FILLED @ {entry_price}! SL: {sl_price} ({sl_pips}p), TP: {tp_price} ({tp_pips}p) | Ticket #{res.order}")
                    self.last_bar_times[sym] = last_bar_time
                    active_symbols.add(sym)
                    if len(active_symbols) >= self.max_concurrent_positions:
                        can_open = False
                else:
                    err = res.comment if res else mt5.last_error()
                    log(f"   >>> [ORDER FAILED] {sym} {side_str}: {err}")

        self._write_telemetry(radar=radar, status="ACTIVE: Monitoring Live Market", daily_pips=daily_pips, active=self.get_active_positions())

    def _write_telemetry(self, radar: list, status: str, daily_pips: float = 0.0, active: list = None):
        """Streams real-time state to telemetry_CENTURION.json."""
        if active is None:
            active = []
        payload = {
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "status": status,
            "daily_realized_pips": daily_pips,
            "circuit_breaker_limit": self.daily_circuit_breaker_pips,
            "profit_target_limit": self.daily_profit_target_pips,
            "max_concurrent_positions": self.max_concurrent_positions,
            "active_positions_count": len(active),
            "active_positions": active,
            "radar_pipeline": radar,
        }
        try:
            with open(TELEMETRY_FILE, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=4)
        except Exception as e:
            logger.error(f"Failed to write telemetry: {e}")

    def run_loop(self):
        """Main execution loop running every 15 seconds."""
        log("=" * 80)
        log("CENTURION ALPHA 100-PIPS LIVE PORTFOLIO ENGINE STARTED")
        log("=" * 80)
        try:
            while True:
                if not initialize_mt5():
                    log("[MT5 Feed] Reconnecting to MT5 terminal...")
                    time.sleep(5)
                    continue

                self.scan_and_execute()
                time.sleep(15)
        except KeyboardInterrupt:
            log("Centurion Engine stopped by operator.")
        finally:
            shutdown_mt5()


if __name__ == "__main__":
    engine = CenturionPortfolioEngine()
    engine.run_loop()
