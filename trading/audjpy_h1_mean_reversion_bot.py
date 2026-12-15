"""
AUDJPY H1 Z-Score + RSI(14) Mean-Reversion Engine (Magic: 777870)
=================================================================
Production implementation of the audited AUDJPY late-NY mean-reversion strategy:
  - Evaluates strictly on completed H1 bars (signal at bar t close -> entry at bar t+1 open).
  - Entry Window: Monday-Thursday, 17:00-22:00 UTC (respects universal rollover & Friday 15:45 NY rules).
  - Long Signal:  Z20 <= -2.0 AND RSI(14) < 30.0
  - Short Signal: Z20 >= +2.0 AND RSI(14) > 70.0
  - Risk & Brackets:
      * 0.50% account equity risk per trade (volatility-sized from H1 ATR14).
      * SL = 1.50 * H1 ATR(14), TP = 1.00 * H1 ATR(14), Max Hold = 24 hours.
      * Breakeven protection PERMANENTLY DISABLED per GEMINI.md.
  - Execution & Guards:
      * Routed through send_guarded_entry_order (prevents stacking/self-hedging).
      * Single non-overlapping position; telemetry written to trading/telemetry_AUDJPY_H1_MR.json.
"""

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import MetaTrader5 as mt5
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from trading.mt5_feed import initialize_mt5, shutdown_mt5, fetch_candles, mt5_ts_to_utc_epoch
from trading.bot_manager import get_filling_mode, close_mt5_position, send_guarded_entry_order
from trading.market_hours import is_market_open

SYMBOL = "AUDJPY"
MAGIC = 777870
RISK_PCT_PER_TRADE = 0.005  # 0.50% equity risk per trade
SL_ATR_MULT = 1.50
TP_ATR_MULT = 1.00
MAX_HOLD_HOURS = 24
Z_THRESH = 2.0
RSI_OVERSOLD = 30.0
RSI_OVERBOUGHT = 70.0
SESSION_HOURS_UTC = (17, 22)  # [17:00, 22:00) UTC, Mon-Thu

TELEMETRY_PATH = PROJECT_ROOT / "trading" / "telemetry_AUDJPY_H1_MR.json"
LOG_PATH = PROJECT_ROOT / "logs" / "audjpy_h1_mr_bot.log"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)


def log(msg: str):
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    line = f"[{ts}] [AUDJPY_H1_MR] {msg}"
    print(line, flush=True)
    try:
        with open(LOG_PATH, "a", encoding="utf-8", errors="replace") as f:
            f.write(line + "\n")
    except Exception:
        pass


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    c = df["close"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)

    tr = np.maximum(h - l, np.maximum((h - c.shift(1)).abs(), (l - c.shift(1)).abs()))
    atr14 = tr.rolling(14).mean()

    sma20 = c.rolling(20).mean()
    std20 = c.rolling(20).std()
    z20 = (c - sma20) / std20.where(std20 > 1e-12, np.nan)

    delta = c.diff()
    gain = delta.clip(lower=0.0).rolling(14).mean()
    loss = (-delta.clip(upper=0.0)).rolling(14).mean()
    rs = gain / loss.replace(0.0, np.nan)
    rsi14 = 100.0 - (100.0 / (1.0 + rs))
    rsi14 = rsi14.where(loss > 0.0, 100.0)

    out = df.copy()
    out["atr14"] = atr14
    out["z20"] = z20
    out["rsi14"] = rsi14
    return out


def calculate_lot_size(symbol: str, equity: float, risk_pct: float, sl_dist: float) -> float:
    info = mt5.symbol_info(symbol)
    if info is None or sl_dist <= 0:
        return 0.0
    tick_size = float(info.trade_tick_size or info.point or 0.001)
    tick_val = float(info.trade_tick_value or 0.0)
    if tick_size <= 0 or tick_val <= 0:
        return 0.0
    loss_per_lot = (sl_dist / tick_size) * tick_val
    if loss_per_lot <= 0:
        return 0.0
    raw_lot = (equity * risk_pct) / loss_per_lot
    step = float(info.volume_step or 0.01)
    min_v = float(info.volume_min or 0.01)
    max_v = float(info.volume_max or 100.0)
    lot = math.floor(raw_lot / step) * step if step > 0 else raw_lot
    lot = max(min_v, min(max_v, round(lot, 2)))
    return float(lot) if raw_lot >= min_v * 0.5 else 0.0


import math


class AUDJPYH1MeanReversionEngine:
    def __init__(self):
        self.last_eval_bar = None
        log(f"Initialized AUDJPY H1 Z20+RSI14 Mean-Reversion Engine (Magic={MAGIC}, Risk={RISK_PCT_PER_TRADE*100:.2f}%)")

    def write_telemetry(self, now_utc: datetime, status: str, last_close=None, z20=None, rsi14=None, atr14=None):
        payload = {
            "engine": "AUDJPY_H1_MEAN_REVERSION",
            "symbol": SYMBOL,
            "magic": MAGIC,
            "updated_utc": now_utc.strftime("%Y-%m-%d %H:%M:%S UTC"),
            "status": status,
            "risk_pct": RISK_PCT_PER_TRADE * 100.0,
            "last_close": round(float(last_close), 3) if last_close is not None and np.isfinite(last_close) else None,
            "z20": round(float(z20), 3) if z20 is not None and np.isfinite(z20) else None,
            "rsi14": round(float(rsi14), 2) if rsi14 is not None and np.isfinite(rsi14) else None,
            "atr14": round(float(atr14), 4) if atr14 is not None and np.isfinite(atr14) else None,
            "session_utc": f"Mon-Thu {SESSION_HOURS_UTC[0]:02d}:00-{SESSION_HOURS_UTC[1]:02d}:00 UTC",
            "breakeven": "PERMANENTLY_DISABLED_BY_DESIGN",
        }
        try:
            tmp = TELEMETRY_PATH.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp.replace(TELEMETRY_PATH)
        except Exception:
            pass

    def manage_open_positions(self, now_utc: datetime):
        positions = [p for p in (mt5.positions_get(symbol=SYMBOL) or []) if int(p.magic) == MAGIC]
        now_ep = now_utc.timestamp()
        for p in positions:
            open_ep = mt5_ts_to_utc_epoch(p.time)
            elapsed_h = max(0.0, (now_ep - open_ep) / 3600.0)
            if elapsed_h >= MAX_HOLD_HOURS:
                ok, msg = close_mt5_position(p.ticket)
                log(f"[TIME EXPIRY {elapsed_h:.1f}h/{MAX_HOLD_HOURS}h] Closed #{p.ticket} {SYMBOL}: ok={ok} | {msg}")

    def scan_and_execute(self):
        now_utc = datetime.now(timezone.utc)

        # 1. Manage 24h max hold on any active position
        self.manage_open_positions(now_utc)

        # 2. Fetch latest completed H1 bars for indicators & telemetry
        bars = fetch_candles(SYMBOL, mt5.TIMEFRAME_H1, count=100, completed_only=True)
        if bars is None or len(bars) < 30:
            self.write_telemetry(now_utc, "DATA_UNAVAILABLE")
            return

        ind = compute_indicators(bars)
        last = ind.iloc[-1]
        bar_t = pd.Timestamp(last["time"])
        last_close = float(last["close"])
        z20 = float(last["z20"])
        rsi14 = float(last["rsi14"])
        atr14 = float(last["atr14"])

        # 3. Check if already in position
        positions = [p for p in (mt5.positions_get(symbol=SYMBOL) or []) if int(p.magic) == MAGIC]
        if positions:
            self.write_telemetry(now_utc, "IN_POSITION", last_close, z20, rsi14, atr14)
            return

        # 4. Global Sunday blackout, Daily Rollover, Friday 15:45 NY guard
        mkt_ok, mkt_reason, _ = is_market_open(SYMBOL, now_utc)
        if not mkt_ok:
            self.write_telemetry(now_utc, f"BLOCKED: {mkt_reason}", last_close, z20, rsi14, atr14)
            return

        # 5. Mon-Thu & 17:00-22:00 UTC gate
        if now_utc.weekday() >= 4:
            self.write_telemetry(now_utc, "OFF_SESSION (Fri/Weekend)", last_close, z20, rsi14, atr14)
            return
        if not (SESSION_HOURS_UTC[0] <= now_utc.hour < SESSION_HOURS_UTC[1]):
            self.write_telemetry(now_utc, f"OFF_SESSION (Cur {now_utc.hour:02d}:00 UTC)", last_close, z20, rsi14, atr14)
            return

        self.write_telemetry(now_utc, "SCANNING", last_close, z20, rsi14, atr14)

        # Evaluate only once per completed H1 bar
        if self.last_eval_bar == bar_t:
            return
        self.last_eval_bar = bar_t

        if not (np.isfinite(z20) and np.isfinite(rsi14) and np.isfinite(atr14) and atr14 > 0):
            return

        sig = 0
        if z20 <= -Z_THRESH and rsi14 < RSI_OVERSOLD:
            sig = 1
        elif z20 >= Z_THRESH and rsi14 > RSI_OVERBOUGHT:
            sig = -1

        if sig == 0:
            log(f"H1 Close {bar_t.strftime('%m-%d %H:%M')} @ {last_close:.3f} | Z20={z20:+.2f} RSI14={rsi14:.1f} ATR={atr14:.3f} -> NO SIGNAL")
            return

        acc = mt5.account_info()
        info = mt5.symbol_info(SYMBOL)
        tick = mt5.symbol_info_tick(SYMBOL)
        if acc is None or info is None or tick is None:
            return

        is_buy = (sig == 1)
        entry_px = float(tick.ask if is_buy else tick.bid)
        sl_dist = SL_ATR_MULT * atr14
        tp_dist = TP_ATR_MULT * atr14
        lot = calculate_lot_size(SYMBOL, float(acc.equity), RISK_PCT_PER_TRADE, sl_dist)
        if lot <= 0:
            log(f"[SIZE VETO] Computed lot <= 0 for SL dist {sl_dist:.4f}")
            return

        digits = int(info.digits)
        sl_px = round(entry_px - sl_dist if is_buy else entry_px + sl_dist, digits)
        tp_px = round(entry_px + tp_dist if is_buy else entry_px - tp_dist, digits)
        side_str = "BUY" if is_buy else "SELL"

        req = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": SYMBOL,
            "volume": float(lot),
            "type": mt5.ORDER_TYPE_BUY if is_buy else mt5.ORDER_TYPE_SELL,
            "price": entry_px,
            "sl": float(sl_px),
            "tp": float(tp_px),
            "deviation": 20,
            "magic": MAGIC,
            "comment": f"ANT AUDJPY H1 MR ({RISK_PCT_PER_TRADE*100:.2f}%)",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": get_filling_mode(SYMBOL),
        }
        res = send_guarded_entry_order(req, log)
        if res and getattr(res, "retcode", None) == mt5.TRADE_RETCODE_DONE:
            log(
                f"[FILLED] {SYMBOL} {side_str} {lot}L @ {entry_px:.{digits}f} | "
                f"SL={sl_px:.{digits}f} ({SL_ATR_MULT}x ATR) | TP={tp_px:.{digits}f} ({TP_ATR_MULT}x ATR) | "
                f"Z20={z20:+.2f} RSI14={rsi14:.1f} | Ticket=#{res.order}"
            )
            self.write_telemetry(now_utc, "IN_POSITION", last_close, z20, rsi14, atr14)
        else:
            err = getattr(res, "comment", mt5.last_error())
            log(f"[ENTRY REJECTED] {SYMBOL} {side_str}: {err}")


def main():
    if not initialize_mt5():
        log("FATAL: MT5 initialization failed.")
        sys.exit(1)

    engine = AUDJPYH1MeanReversionEngine()
    try:
        while True:
            try:
                engine.scan_and_execute()
            except Exception as e:
                log(f"Cycle error: {e}")
            time.sleep(15)
    except KeyboardInterrupt:
        log("Shutting down cleanly...")
    finally:
        shutdown_mt5()


if __name__ == "__main__":
    main()
