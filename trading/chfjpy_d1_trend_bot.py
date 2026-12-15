"""
CHFJPY D1 Long-Only Donchian(20) + EMA50/200 + ADX<35 Trend Engine (Magic: 777875)
===================================================================================
Production implementation of the audited CHFJPY Daily Long-Only Trend-Following system:
  - Evaluates strictly on completed D1 bars (signal at bar t close -> entry at bar t+1 open).
  - Long-Only Entry: Close > prior 20-day High AND Close > EMA50 AND EMA50 > EMA200 AND ADX(14) < 35.
    (Shorts permanently disabled: 19Y backtest showed Shorts PF=0.61 vs Longs PF=1.62-1.65.)
  - Risk & Exits:
      * 0.50% equity risk per trade (volatility-sized from D1 ATR14).
      * Initial SL = 3.0 * D1 ATR(14), TP = 0.0 (uncapped trend runner).
      * Continuous 5.0 * D1 ATR(14)_entry ratcheting trailing stop (NO breakeven jump).
      * Max Hold = 40 D1 bars (56 calendar days).
      * Breakeven protection PERMANENTLY DISABLED per GEMINI.md.
  - Execution & Guards:
      * Routed through send_guarded_entry_order and is_market_open (Sunday blackout, daily rollover, Friday 15:45 NY).
      * Persists trailing state to trading/chfjpy_d1_state.json and telemetry to trading/telemetry_CHFJPY_D1_TREND.json.
"""

import json
import math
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

SYMBOL = "CHFJPY"
MAGIC = 777875
RISK_PCT_PER_TRADE = 0.005  # 0.50% equity risk per trade
DONCHIAN_N = 20
SL_ATR_MULT = 3.0
TRAIL_ATR_MULT = 5.0
MAX_ADX = 35.0
MAX_HOLD_BARS = 40
MAX_HOLD_CALENDAR_DAYS = 56

STATE_PATH = PROJECT_ROOT / "trading" / "chfjpy_d1_state.json"
TELEMETRY_PATH = PROJECT_ROOT / "trading" / "telemetry_CHFJPY_D1_TREND.json"
LOG_PATH = PROJECT_ROOT / "logs" / "chfjpy_d1_trend_bot.log"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)


def log(msg: str):
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    line = f"[{ts}] [CHFJPY_D1] {msg}"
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
    ema50 = c.ewm(span=50, adjust=False).mean()
    ema200 = c.ewm(span=200, adjust=False).mean()
    hi20 = h.shift(1).rolling(DONCHIAN_N).max()

    up = h.diff()
    dn = -l.diff()
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    ndm = np.where((dn > up) & (dn > 0), dn, 0.0)
    atr_w = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    pdi = 100.0 * pd.Series(pdm, index=df.index).ewm(alpha=1.0 / 14.0, adjust=False).mean() / atr_w
    ndi = 100.0 * pd.Series(ndm, index=df.index).ewm(alpha=1.0 / 14.0, adjust=False).mean() / atr_w
    dx = 100.0 * (pdi - ndi).abs() / (pdi + ndi).replace(0.0, np.nan)
    adx14 = dx.ewm(alpha=1.0 / 14.0, adjust=False).mean()

    out = df.copy()
    out["atr14"] = atr14
    out["ema50"] = ema50
    out["ema200"] = ema200
    out["hi20"] = hi20
    out["adx14"] = adx14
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


class CHFJPYD1TrendEngine:
    def __init__(self):
        self.last_eval_bar = None
        self.state = self.load_state()
        log(f"Initialized CHFJPY D1 Long-Only Trend Engine (Magic={MAGIC}, Risk={RISK_PCT_PER_TRADE*100:.2f}%)")

    def load_state(self) -> dict:
        if STATE_PATH.exists():
            try:
                return json.loads(STATE_PATH.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {}

    def save_state(self):
        try:
            tmp = STATE_PATH.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.state, indent=2), encoding="utf-8")
            tmp.replace(STATE_PATH)
        except Exception:
            pass

    def write_telemetry(self, now_utc: datetime, status: str, last_close=None, hi20=None, ema50=None, ema200=None, adx14=None, atr14=None):
        payload = {
            "engine": "CHFJPY_D1_LONG_ONLY_TREND",
            "symbol": SYMBOL,
            "magic": MAGIC,
            "updated_utc": now_utc.strftime("%Y-%m-%d %H:%M:%S UTC"),
            "status": status,
            "risk_pct": RISK_PCT_PER_TRADE * 100.0,
            "last_close": round(float(last_close), 3) if last_close is not None and np.isfinite(last_close) else None,
            "hi20": round(float(hi20), 3) if hi20 is not None and np.isfinite(hi20) else None,
            "ema50": round(float(ema50), 3) if ema50 is not None and np.isfinite(ema50) else None,
            "ema200": round(float(ema200), 3) if ema200 is not None and np.isfinite(ema200) else None,
            "adx14": round(float(adx14), 2) if adx14 is not None and np.isfinite(adx14) else None,
            "atr14": round(float(atr14), 4) if atr14 is not None and np.isfinite(atr14) else None,
            "breakeven": "PERMANENTLY_DISABLED_BY_DESIGN",
        }
        try:
            tmp = TELEMETRY_PATH.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp.replace(TELEMETRY_PATH)
        except Exception:
            pass

    def manage_open_positions(self, now_utc: datetime, d1_atr: float | None):
        positions = [p for p in (mt5.positions_get(symbol=SYMBOL) or []) if int(p.magic) == MAGIC]
        live_tickets = {str(p.ticket) for p in positions}

        removed = [k for k in list(self.state.keys()) if k not in live_tickets]
        for k in removed:
            del self.state[k]
        if removed:
            self.save_state()

        if not positions:
            return

        mkt_ok, _, _ = is_market_open(SYMBOL, now_utc)
        if not mkt_ok:
            return

        info = mt5.symbol_info(SYMBOL)
        tick = mt5.symbol_info_tick(SYMBOL)
        if info is None or tick is None:
            return

        pt = float(info.point)
        digits = int(info.digits)
        now_ep = now_utc.timestamp()

        for p in positions:
            open_ep = mt5_ts_to_utc_epoch(p.time)
            elapsed_days = max(0.0, (now_ep - open_ep) / 86400.0)
            if elapsed_days >= MAX_HOLD_CALENDAR_DAYS:
                ok, msg = close_mt5_position(p.ticket)
                log(f"[TIME EXPIRY {elapsed_days:.1f}d/{MAX_HOLD_CALENDAR_DAYS}d] Closed #{p.ticket} {SYMBOL}: ok={ok} | {msg}")
                continue

            t_key = str(p.ticket)
            st = self.state.get(t_key)
            if st is None:
                atr_est = float(d1_atr) if (d1_atr and np.isfinite(d1_atr) and d1_atr > 0) else abs(float(p.price_open) - float(p.sl)) / SL_ATR_MULT
                st = {"atr_entry": atr_est, "best_p": max(float(p.price_open), float(tick.bid))}
                self.state[t_key] = st
                self.save_state()

            cur_bid = float(tick.bid)
            if cur_bid > float(st["best_p"]):
                st["best_p"] = cur_bid
                self.save_state()

            new_sl = round(float(st["best_p"]) - TRAIL_ATR_MULT * float(st["atr_entry"]), digits)
            if new_sl > float(p.sl) + 3.0 * pt and new_sl < cur_bid - 5.0 * pt:
                res = mt5.order_send({
                    "action": mt5.TRADE_ACTION_SLTP,
                    "position": p.ticket,
                    "symbol": SYMBOL,
                    "sl": float(new_sl),
                    "tp": float(p.tp),
                })
                if res and res.retcode == mt5.TRADE_RETCODE_DONE:
                    log(f"[TRAIL RATCHET] #{p.ticket} {SYMBOL} BUY SL -> {new_sl:.{digits}f} (Best={st['best_p']:.{digits}f})")

    def scan_and_execute(self):
        now_utc = datetime.now(timezone.utc)

        bars = fetch_candles(SYMBOL, mt5.TIMEFRAME_D1, count=260, completed_only=True)
        if bars is None or len(bars) < 205:
            self.manage_open_positions(now_utc, None)
            self.write_telemetry(now_utc, "DATA_UNAVAILABLE")
            return

        ind = compute_indicators(bars)
        last = ind.iloc[-1]
        bar_t = pd.Timestamp(last["time"])
        last_close = float(last["close"])
        hi20 = float(last["hi20"])
        ema50 = float(last["ema50"])
        ema200 = float(last["ema200"])
        adx14 = float(last["adx14"])
        atr14 = float(last["atr14"])

        self.manage_open_positions(now_utc, atr14)

        positions = [p for p in (mt5.positions_get(symbol=SYMBOL) or []) if int(p.magic) == MAGIC]
        if positions:
            self.write_telemetry(now_utc, "IN_POSITION", last_close, hi20, ema50, ema200, adx14, atr14)
            return

        mkt_ok, mkt_reason, _ = is_market_open(SYMBOL, now_utc)
        if not mkt_ok:
            self.write_telemetry(now_utc, f"BLOCKED: {mkt_reason}", last_close, hi20, ema50, ema200, adx14, atr14)
            return

        self.write_telemetry(now_utc, "SCANNING (Long-Only D1)", last_close, hi20, ema50, ema200, adx14, atr14)

        if self.last_eval_bar == bar_t:
            return
        self.last_eval_bar = bar_t

        if not all(np.isfinite(x) for x in [last_close, hi20, ema50, ema200, adx14, atr14]) or atr14 <= 0:
            return

        long_sig = (last_close > hi20) and (last_close > ema50) and (ema50 > ema200) and (adx14 < MAX_ADX)
        if not long_sig:
            log(
                f"D1 Close {bar_t.strftime('%Y-%m-%d')} @ {last_close:.3f} | "
                f"Hi20={hi20:.3f} EMA50={ema50:.3f} EMA200={ema200:.3f} ADX14={adx14:.1f} -> NO SIGNAL"
            )
            return

        acc = mt5.account_info()
        info = mt5.symbol_info(SYMBOL)
        tick = mt5.symbol_info_tick(SYMBOL)
        if acc is None or info is None or tick is None:
            return

        entry_px = float(tick.ask)
        sl_dist = SL_ATR_MULT * atr14
        lot = calculate_lot_size(SYMBOL, float(acc.equity), RISK_PCT_PER_TRADE, sl_dist)
        if lot <= 0:
            log(f"[SIZE VETO] Computed lot <= 0 for SL dist {sl_dist:.4f}")
            return

        digits = int(info.digits)
        sl_px = round(entry_px - sl_dist, digits)

        req = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": SYMBOL,
            "volume": float(lot),
            "type": mt5.ORDER_TYPE_BUY,
            "price": entry_px,
            "sl": float(sl_px),
            "tp": 0.0,
            "deviation": 20,
            "magic": MAGIC,
            "comment": f"ANT CHFJPY D1 Trend ({RISK_PCT_PER_TRADE*100:.2f}%)",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": get_filling_mode(SYMBOL),
        }
        res = send_guarded_entry_order(req, log)
        if res and getattr(res, "retcode", None) == mt5.TRADE_RETCODE_DONE:
            log(
                f"[FILLED] {SYMBOL} BUY {lot}L @ {entry_px:.{digits}f} | SL={sl_px:.{digits}f} ({SL_ATR_MULT}x ATR) | "
                f"Trail={TRAIL_ATR_MULT}x ATR | ADX14={adx14:.1f} | Ticket=#{res.order}"
            )
            self.state[str(res.order)] = {"atr_entry": float(atr14), "best_p": entry_px}
            self.save_state()
            self.write_telemetry(now_utc, "IN_POSITION", last_close, hi20, ema50, ema200, adx14, atr14)
        else:
            err = getattr(res, "comment", mt5.last_error())
            log(f"[ENTRY REJECTED] {SYMBOL} BUY: {err}")


def main():
    if not initialize_mt5():
        log("FATAL: MT5 initialization failed.")
        sys.exit(1)

    engine = CHFJPYD1TrendEngine()
    try:
        while True:
            try:
                engine.scan_and_execute()
            except Exception as e:
                log(f"Cycle error: {e}")
            time.sleep(30)
    except KeyboardInterrupt:
        log("Shutting down cleanly...")
    finally:
        shutdown_mt5()


if __name__ == "__main__":
    main()
