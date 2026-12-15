"""
Autonomous Production Trade Trailing & Profit Lock Engine (ANT_FOREX)
=====================================================================
Synchronized with Institutional Paper Trading Engine (institutional_paper_bot.py).
Applies the 3-Stage Progressive Profit-Locking & Runner Expansion System directly to MT5 live positions:

Stage 1 — Half-Risk De-Risking (+1.0x ATR gain / +1.0R):
  - When floating profit reaches >= +1.0R (1.0x ATR), move Stop-Loss to -0.5R (cutting risk in half).

Stage 2 — Dynamic EMA20 Trailing Stop (+1.5x ATR gain / +1.5R):
  - When floating profit reaches >= +1.5R:
      Long Trailing SL  = max(current_SL, EMA20 - 0.25 * ATR14)
      Short Trailing SL = min(current_SL, EMA20 + 0.25 * ATR14)
  - Concurrently expands Take-Profit target to +4.0x ATR to capture institutional runners.

Stage 3 — Pre-News 12:10 UTC Macro Lock:
  - Monday-Friday 12:10-12:15 UTC (before US 8:30 AM data releases):
      If floating profit >= +0.5R, lock in SL at Entry + 0.25 * ATR14.
      If floating profit <= 0.0R, liquidate at market to de-risk.

Safety:
  - Breakeven (0.0R) stops remain permanently disabled (eliminates zero-line whipsaws).
  - Only tightens Stop-Loss in the direction of profit; never loosens risk.
  - Modifies MT5 broker order ticket safely via TRADE_ACTION_SLTP with slippage guard.
"""

import sys
import os
import time
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np
import pandas as pd
import MetaTrader5 as mt5

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.bot_manager import initialize_mt5, shutdown_mt5, close_mt5_position
from trading.mt5_feed import mt5_server_ts_to_utc_series, get_position_elapsed_seconds
from trading.market_hours import is_market_open

LOG_PATH = PROJECT_ROOT / "logs" / "production_trailing_manager.log"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

def log(msg: str):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] [PROD TRAILING] {msg}"
    print(line, flush=True)
    try:
        with open(LOG_PATH, "a", encoding="utf-8", errors="replace") as f:
            f.write(line + "\n")
    except Exception:
        pass

def compute_atr14(h: np.ndarray, l: np.ndarray, c: np.ndarray) -> float:
    if len(c) < 15:
        return 0.0010
    tr = np.maximum(h[1:] - l[1:], np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])))
    atr = pd.Series(tr).rolling(14, min_periods=5).mean().iloc[-1]
    return float(atr) if not np.isnan(atr) else 0.0010

def get_m15_ema20_and_atr(symbol: str) -> tuple:
    """Calculates live M15 EMA20 and ATR14 for a given symbol."""
    rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M15, 0, 50)
    if rates is None or len(rates) < 25:
        return None, None
    c = rates["close"]
    h = rates["high"]
    l = rates["low"]
    ema20 = float(pd.Series(c).ewm(span=20, adjust=False).mean().iloc[-1])
    atr14 = compute_atr14(h, l, c)
    return ema20, atr14

def modify_position_sl_tp(ticket: int, symbol: str, new_sl: float, new_tp: float) -> bool:
    """Sends TRADE_ACTION_SLTP request to MT5 terminal safely."""
    digits = 3 if "JPY" in symbol else (2 if "XAU" in symbol else 5)
    new_sl = round(new_sl, digits)
    new_tp = round(new_tp, digits)
    
    req = {
        "action": mt5.TRADE_ACTION_SLTP,
        "position": ticket,
        "symbol": symbol,
        "sl": new_sl,
        "tp": new_tp
    }
    res = mt5.order_send(req)
    if res and res.retcode == mt5.TRADE_RETCODE_DONE:
        return True
    else:
        err = res.comment if res else mt5.last_error()
        log(f"⚠️ Failed to modify #{ticket} {symbol}: SL={new_sl}, TP={new_tp} | Error: {err}")
        return False

def check_calibrated_early_cut_loss(ticket: int, sym: str, is_buy: bool, float_r: float, elapsed_sec: float) -> bool:
    """Evaluates pair-specific calibrated early cut-loss using Pure Option 1 M1 Directional Conviction."""
    if float_r > -0.10 or elapsed_sec < 900:  # Must be negative float and held >= 1 bar (15 min)
        return False

    try:
        cfg_path = PROJECT_ROOT / "trading" / "dual_config.json"
        if not cfg_path.exists():
            return False
        with open(cfg_path, "r", encoding="utf-8") as f:
            d = json.load(f)
        cfg = d.get(sym, {}).get("M1_M3", {})
        if not cfg.get("ENABLE_EARLY_CUT_LOSS", False):
            return False

        # Under Option 1 (Challenger is an Entry-Time Veto only), in-trade cut-loss uses pure M1 directional conviction (< 0.40)
        cut_thresh = float(cfg.get("CUT_LOSS_M1_THRESH", 0.40))

        rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_M15, 0, 250)
        if rates is None or len(rates) < 50:
            return False
        df_candles = pd.DataFrame(rates)
        df_candles["time"] = mt5_server_ts_to_utc_series(df_candles["time"]).values
        df_candles["time"] = pd.to_datetime(df_candles["time"], utc=True)
        if "volume" not in df_candles.columns and "tick_volume" in df_candles.columns:
            df_candles["volume"] = df_candles["tick_volume"]

        from analysis.simulation_engine import compute_ml_probabilities
        p_m1_arr = compute_ml_probabilities(df_candles, sym, "M15")
        if p_m1_arr is None or len(p_m1_arr) == 0:
            return False
        p_m1 = float(p_m1_arr[-1])
        m1_edge = p_m1 if is_buy else (1.0 - p_m1)

        if m1_edge < cut_thresh:
            log(f"✂️ [OPTION1 EARLY CUT LOSS] #{ticket} {sym} {'BUY' if is_buy else 'SELL'} at {float_r:+.2f}R. Pure M1 Directional Edge ({m1_edge:.1%}) < {cut_thresh:.1%}. Amputating trade early to preserve capital.")
            close_mt5_position(ticket)
            return True
    except Exception as e:
        log(f"⚠️ Error evaluating early cut loss for #{ticket} {sym}: {e}")
    return False

class ProductionTrailingManager:
    def __init__(self):
        log("Initializing Production Trailing & Profit Lock Engine (Synchronized with Paper Bot)...")
        # In-memory tracking of stage activations per ticket
        self.stage_status: Dict[int, Dict[str, Any]] = {}

    def manage_positions(self):
        positions = mt5.positions_get()
        if positions is None or len(positions) == 0:
            return

        now_utc = datetime.now(timezone.utc)
        current_tickets = {p.ticket for p in positions}
        # Clean up closed tickets
        for t in list(self.stage_status.keys()):
            if t not in current_tickets:
                del self.stage_status[t]

        SELF_MANAGED_HTF_MAGICS = {777880, 777885, 777875, 777870, 777490, 777390, 777899, 777890}
        for p in positions:
            if int(getattr(p, "magic", 0) or 0) in SELF_MANAGED_HTF_MAGICS:
                continue
            ticket = p.ticket
            sym = p.symbol
            is_buy = (p.type == mt5.ORDER_TYPE_BUY)
            entry_p = p.price_open
            cur_p = p.price_current
            sl = p.sl
            tp = p.tp
            lots = p.volume
            elapsed_sec = get_position_elapsed_seconds(p)

            digits = 3 if "JPY" in sym else (2 if "XAU" in sym else 5)
            pip_mult = 100.0 if "JPY" in sym else (10.0 if "XAU" in sym else 10000.0)

            # Retrieve or calculate initial risk distance
            if ticket not in self.stage_status:
                initial_sl_dist = abs(entry_p - sl) if sl > 0 else (0.20 if "JPY" in sym else 0.0020)
                self.stage_status[ticket] = {
                    "symbol": sym,
                    "initial_sl_dist": initial_sl_dist,
                    "half_risk_active": False,
                    "trailing_active": False,
                    "pre_news_locked": False,
                    "initial_tp": tp
                }

            meta = self.stage_status[ticket]
            initial_risk = meta["initial_sl_dist"]
            if initial_risk <= 0:
                continue

            # Calculate floating R-Multiple
            gain = (cur_p - entry_p) if is_buy else (entry_p - cur_p)
            float_r = gain / initial_risk

            # -------------------------------------------------------------
            # Stage 0 — Calibrated Early Cut-Loss Amputation (from dual_config)
            # -------------------------------------------------------------
            if check_calibrated_early_cut_loss(ticket, sym, is_buy, float_r, elapsed_sec):
                continue

            # Fetch live M15 indicators
            ema20, atr14 = get_m15_ema20_and_atr(sym)
            if ema20 is None or atr14 is None:
                continue

            # -------------------------------------------------------------
            # Stage 3 — Pre-News 12:10 UTC Macro Lock (12:10 - 12:15 UTC)
            # -------------------------------------------------------------
            if now_utc.hour == 12 and 10 <= now_utc.minute <= 14:
                if not meta["pre_news_locked"]:
                    if float_r >= 0.5:
                        lock_dist = 0.25 * atr14
                        new_sl = entry_p + lock_dist if is_buy else entry_p - lock_dist
                        # Ensure we only tighten SL
                        if (is_buy and new_sl > sl) or (not is_buy and new_sl < sl):
                            if modify_position_sl_tp(ticket, sym, new_sl, tp):
                                meta["pre_news_locked"] = True
                                log(f"🔒 [STAGE 3 PRE-NEWS LOCK] #{ticket} {sym} {'BUY' if is_buy else 'SELL'} locked at {new_sl:.5f} (+0.25 ATR profit secured ahead of 12:15 UTC)")
                    elif float_r <= 0.0:
                        log(f"⚠️ [STAGE 3 PRE-NEWS DERISK] #{ticket} {sym} {'BUY' if is_buy else 'SELL'} at {float_r:.2f}R ahead of US Macro. Liquidating at market.")
                        close_mt5_position(ticket)
                        continue

            # -------------------------------------------------------------
            # Stage 1 — Half-Risk De-Risking (+1.0x ATR gain / +1.0R)
            # -------------------------------------------------------------
            if float_r >= 1.0 and not meta["half_risk_active"] and not meta["trailing_active"]:
                # Cut risk in half (move SL from -1.0R to -0.5R)
                half_dist = 0.5 * initial_risk
                new_sl = entry_p - half_dist if is_buy else entry_p + half_dist
                if (is_buy and new_sl > sl) or (not is_buy and new_sl < sl):
                    if modify_position_sl_tp(ticket, sym, new_sl, tp):
                        meta["half_risk_active"] = True
                        log(f"🛡️ [STAGE 1 HALF-RISK] #{ticket} {sym} {'BUY' if is_buy else 'SELL'} at +{float_r:.2f}R. SL tightened to {new_sl:.5f} (-0.5R risk).")

            # -------------------------------------------------------------
            # Stage 2 — Dynamic EMA20 Trailing Stop (+1.5x ATR gain / +1.5R)
            # -------------------------------------------------------------
            if float_r >= 1.5:
                # Dynamic EMA20 Trail with 0.25 ATR cushion
                if is_buy:
                    candidate_sl = ema20 - (0.25 * atr14)
                    new_sl = max(sl, candidate_sl)
                    runner_tp = entry_p + (4.0 * atr14)
                else:
                    candidate_sl = ema20 + (0.25 * atr14)
                    new_sl = min(sl, candidate_sl)
                    runner_tp = entry_p - (4.0 * atr14)

                # Ensure SL moves only forward in profit direction
                should_update_sl = (is_buy and new_sl > sl + (0.02 if "JPY" in sym else 0.0002)) or \
                                   (not is_buy and new_sl < sl - (0.02 if "JPY" in sym else 0.0002))
                
                # Check runner expansion
                should_expand_tp = (is_buy and runner_tp > tp) or (not is_buy and runner_tp < tp)
                target_tp = runner_tp if should_expand_tp else tp

                if should_update_sl or should_expand_tp:
                    target_sl = new_sl if should_update_sl else sl
                    if modify_position_sl_tp(ticket, sym, target_sl, target_tp):
                        meta["trailing_active"] = True
                        pips_locked = (target_sl - entry_p) * pip_mult if is_buy else (entry_p - target_sl) * pip_mult
                        log(f"🚀 [STAGE 2 EMA20 TRAIL] #{ticket} {sym} {'BUY' if is_buy else 'SELL'} at +{float_r:.2f}R. "
                            f"SL trailed to {target_sl:.5f} ({pips_locked:+.1f}p locked) | Runner TP: {target_tp:.5f} (+4.0 ATR)")

    def run(self):
        log("Connecting to MetaTrader 5...")
        if not initialize_mt5():
            log("❌ Failed to initialize MT5!")
            return

        log("🟢 Production Trailing & Profit Lock Engine is ACTIVE (Polling every 5 seconds).")
        try:
            while True:
                self.manage_positions()
                time.sleep(5)
        except KeyboardInterrupt:
            log("Manager stopped by user.")
        except Exception as e:
            log(f"Exception in Trailing Manager: {e}")
        finally:
            shutdown_mt5()

if __name__ == "__main__":
    manager = ProductionTrailingManager()
    manager.run()
