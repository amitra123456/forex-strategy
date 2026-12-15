"""
Month-End Tokyo Post-Fix Engine (Magic: 777885)
===============================================
Production implementation of the audited Month-End Tokyo Post-Fix JPY Reversal:
  - Trigger Date: Last Tokyo Bank Business Day of each month (Japanese Bank Act Art. 15).
  - Universe & Allocation: 0.75% equity risk per Month-End event split 50/50 (0.375% each)
      * Short EURJPY (weight=0.50, max spread=3.0p)
      * Short USDJPY (weight=0.50, max spread=2.0p)
  - Entry Window: [00:55:00, 00:57:00) UTC (09:55 JST exact Tokyo Fix), Mon-Fri only
      (strictly >= Mon 00:00:00 UTC per GEMINI.md Sunday Reopen Blackout).
  - Stop-Loss & Target:
      * Causal SL = clamp(0.40 * D1_ATR(14)_pips, 12.0p, 60.0p) from completed D1 bars.
      * TP = 0.0 (unconditional time exit at 02:30:00 UTC / 11:30 JST TSE morning close).
      * Breakeven protection PERMANENTLY DISABLED per GEMINI.md.
      * Always flat >= 17h before Friday 15:45 America/New_York.
  - Execution & Guards:
      * Routed through send_guarded_entry_order & is_market_open.
      * State persisted to trading/tokyo_fix_me_state.json (1 entry/symbol/month).
      * Telemetry written to trading/telemetry_TOKYO_FIX_ME.json.
"""

from __future__ import annotations

import json
import math
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Dict, Optional, Set, Tuple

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

from trading.bot_manager import close_mt5_position, get_filling_mode, send_guarded_entry_order
from trading.jp_calendar import get_tokyo_bank_month_end_for_month, next_tokyo_bank_month_end
from trading.market_hours import is_market_open
from trading.mt5_feed import fetch_candles, initialize_mt5, mt5_ts_to_utc_epoch, shutdown_mt5

MAGIC = 777885
RISK_PCT_PER_EVENT = 0.0075  # 0.75% equity risk per Month-End event
SL_D1_ATR_MULT = 0.40
SL_FLOOR_PIPS = 12.0
SL_CAP_PIPS = 60.0
PIP_SIZE = 0.01

ENTRY_START_UTC = (0, 55)
ENTRY_END_UTC = (0, 57)
EXIT_TIME_UTC = (2, 30)
MAX_HOLD_MINUTES = 95.0

LEGS: Dict[str, Dict[str, float]] = {
    "EURJPY": {"weight": 0.50, "max_spread_pips": 3.0},
    "USDJPY": {"weight": 0.50, "max_spread_pips": 2.0},
}

STATE_PATH = PROJECT_ROOT / "trading" / "tokyo_fix_me_state.json"
TELEMETRY_PATH = PROJECT_ROOT / "trading" / "telemetry_TOKYO_FIX_ME.json"
BOJ_CACHE_PATH = PROJECT_ROOT / "research" / "tokyo_fix_month_end" / "boj_mpm_dates_2014_2027.json"
LOG_PATH = PROJECT_ROOT / "logs" / "tokyo_fix_month_end_bot.log"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)


def log(msg: str):
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    line = f"[{ts}] [TOKYO_FIX_ME] {msg}"
    print(line, flush=True)
    try:
        with open(LOG_PATH, "a", encoding="utf-8", errors="replace") as f:
            f.write(line + "\n")
    except Exception:
        pass


def load_boj_decision_dates() -> Set[str]:
    if not BOJ_CACHE_PATH.exists():
        return set()
    try:
        data = json.loads(BOJ_CACHE_PATH.read_text(encoding="utf-8"))
        return set(data.get("decision_days", []))
    except Exception:
        return set()


def compute_causal_d1_atr14_pips(df_d1: pd.DataFrame, pip_size: float = PIP_SIZE) -> Tuple[Optional[float], Optional[float]]:
    """
    Compute SMA(TR, 14) in pips from strictly completed weekday D1 bars.
    Returns (last_close, d1_atr14_pips).
    """
    if df_d1 is None or len(df_d1) < 15:
        return None, None
    work = df_d1.copy()
    if "time" in work.columns:
        t = pd.to_datetime(work["time"], utc=True, errors="coerce")
        work = work[t.dt.weekday < 5]
    if len(work) < 15:
        return None, None

    h = work["high"].astype(float)
    l = work["low"].astype(float)
    c = work["close"].astype(float)
    prev_c = c.shift(1)
    tr = np.maximum(h - l, np.maximum((h - prev_c).abs(), (l - prev_c).abs()))
    atr14 = tr.rolling(14, min_periods=14).mean().iloc[-1]
    if not np.isfinite(atr14) or atr14 <= 0:
        return None, None
    return float(c.iloc[-1]), float(atr14 / pip_size)


def clamp_sl_pips(d1_atr14_pips: float) -> float:
    return float(max(SL_FLOOR_PIPS, min(SL_CAP_PIPS, SL_D1_ATR_MULT * float(d1_atr14_pips))))


def calculate_leg_lot_size(
    equity: float,
    total_risk_pct: float,
    leg_weight: float,
    sl_pips: float,
    tick_size: float,
    tick_value: float,
    vol_min: float,
    vol_step: float,
    vol_max: float,
    pip_size: float = PIP_SIZE,
) -> float:
    """Pure lot calculation (testable without live MT5 struct)."""
    if equity <= 0 or total_risk_pct <= 0 or leg_weight <= 0 or sl_pips <= 0:
        return 0.0
    if tick_size <= 0 or tick_value <= 0:
        return 0.0
    usd_per_pip_per_lot = tick_value * (pip_size / tick_size)
    loss_per_lot = sl_pips * usd_per_pip_per_lot
    if loss_per_lot <= 0:
        return 0.0
    raw_lot = (equity * total_risk_pct * leg_weight) / loss_per_lot
    if raw_lot < vol_min * 0.5:
        return 0.0
    lot = math.floor(raw_lot / vol_step) * vol_step if vol_step > 0 else raw_lot
    lot = max(vol_min, min(vol_max, round(lot, 2)))
    return float(lot)


def is_in_entry_window(now_utc: datetime) -> bool:
    """True iff today UTC is Tokyo Bank Month-End (Mon-Fri) and time is in [00:55, 00:57) UTC."""
    d = now_utc.date()
    if d.weekday() >= 5:
        return False
    if d != get_tokyo_bank_month_end_for_month(d.year, d.month):
        return False
    hm = (now_utc.hour, now_utc.minute)
    return ENTRY_START_UTC <= hm < ENTRY_END_UTC


def should_time_exit(now_utc: datetime, open_utc: datetime) -> bool:
    """
    True when unconditional post-fix exit at 02:30:00 UTC is reached on the entry date,
    or if position elapsed time exceeds MAX_HOLD_MINUTES (95m safety ceiling).
    """
    elapsed_min = max(0.0, (now_utc.timestamp() - open_utc.timestamp()) / 60.0)
    if elapsed_min >= MAX_HOLD_MINUTES:
        return True
    if now_utc.date() > open_utc.date():
        return True
    if now_utc.date() == open_utc.date() and (now_utc.hour, now_utc.minute) >= EXIT_TIME_UTC:
        return True
    return False


class TokyoFixMonthEndEngine:
    def __init__(self):
        self.state = self.load_state()
        self.boj_decision_dates = load_boj_decision_dates()
        log(
            f"Initialized Month-End Tokyo Post-Fix Engine "
            f"(Magic={MAGIC}, EventRisk={RISK_PCT_PER_EVENT*100:.2f}%, Legs={list(LEGS.keys())})"
        )

    def load_state(self) -> dict:
        if STATE_PATH.exists():
            try:
                return json.loads(STATE_PATH.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {"executed_months": {}}

    def save_state(self):
        try:
            tmp = STATE_PATH.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.state, indent=2), encoding="utf-8")
            tmp.replace(STATE_PATH)
        except Exception as e:
            log(f"State save error: {e}")

    def write_telemetry(self, now_utc: datetime, status: str, legs_diag: Dict[str, dict]):
        today = now_utc.date()
        next_me = next_tokyo_bank_month_end(today)
        next_me_iso = next_me.isoformat()
        payload = {
            "engine": "TOKYO_FIX_MONTH_END",
            "magic": MAGIC,
            "updated_utc": now_utc.strftime("%Y-%m-%d %H:%M:%S UTC"),
            "status": status,
            "risk_pct": round(RISK_PCT_PER_EVENT * 100.0, 3),
            "next_tokyo_me_date": next_me_iso,
            "days_until_next": int((next_me - today).days),
            "next_is_boj_decision": next_me_iso in self.boj_decision_dates,
            "entry_window_utc": "00:55-00:57 UTC -> Exit 02:30 UTC",
            "sl_rule": f"{SL_D1_ATR_MULT:.2f}*D1_ATR14 [{SL_FLOOR_PIPS:.0f}..{SL_CAP_PIPS:.0f}p]",
            "legs": legs_diag,
            "breakeven": "PERMANENTLY_DISABLED_BY_DESIGN",
        }
        try:
            tmp = TELEMETRY_PATH.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp.replace(TELEMETRY_PATH)
        except Exception:
            pass

    def _active_positions(self):
        all_pos = mt5.positions_get() or []
        return [p for p in all_pos if int(getattr(p, "magic", 0) or 0) == MAGIC]

    def manage_exits(self, now_utc: datetime) -> int:
        positions = self._active_positions()
        remaining = 0
        for p in positions:
            open_ep = mt5_ts_to_utc_epoch(p.time)
            open_utc = datetime.fromtimestamp(open_ep, tz=timezone.utc)
            if should_time_exit(now_utc, open_utc):
                elapsed_min = max(0.0, (now_utc.timestamp() - open_ep) / 60.0)
                ok, msg = close_mt5_position(p.ticket)
                log(f"[TIME EXIT 02:30 UTC | elapsed={elapsed_min:.1f}m] Close #{p.ticket} {p.symbol}: ok={ok} | {msg}")
                if not ok:
                    remaining += 1
            else:
                remaining += 1
        return remaining

    def _collect_leg_diagnostics(self) -> Dict[str, Tuple[Optional[float], Optional[float], Optional[float]]]:
        """Return {sym: (last_close, d1_atr14_pips, live_spread_pips)}."""
        diag = {}
        for sym in LEGS:
            bars_d1 = fetch_candles(sym, mt5.TIMEFRAME_D1, count=30, completed_only=True)
            last_close, d1_atr_p = compute_causal_d1_atr14_pips(bars_d1, pip_size=PIP_SIZE)
            tick = mt5.symbol_info_tick(sym)
            sp_pips = float((tick.ask - tick.bid) / PIP_SIZE) if (tick and tick.ask > 0 and tick.bid > 0) else None
            diag[sym] = (last_close, d1_atr_p, sp_pips)
        return diag

    def scan_and_execute(self) -> bool:
        """Run one scan cycle. Returns True if inside active fast-poll window."""
        now_utc = datetime.now(timezone.utc)
        open_count = self.manage_exits(now_utc)

        raw_diag = self._collect_leg_diagnostics()
        legs_telemetry: Dict[str, dict] = {}
        month_key = now_utc.strftime("%Y-%m")
        exec_months = self.state.setdefault("executed_months", {})

        for sym, cfg in LEGS.items():
            last_close, d1_atr_p, sp_pips = raw_diag[sym]
            sl_p = clamp_sl_pips(d1_atr_p) if d1_atr_p is not None else None
            legs_telemetry[sym] = {
                "weight": cfg["weight"],
                "last_close": round(last_close, 3) if last_close is not None else None,
                "d1_atr14_pips": round(d1_atr_p, 1) if d1_atr_p is not None else None,
                "planned_sl_pips": round(sl_p, 1) if sl_p is not None else None,
                "live_spread_pips": round(sp_pips, 2) if sp_pips is not None else None,
                "last_month_traded": exec_months.get(sym),
            }

        today = now_utc.date()
        is_me_today = (today == get_tokyo_bank_month_end_for_month(today.year, today.month))
        in_fast_window = is_me_today and ((0, 54) <= (now_utc.hour, now_utc.minute) <= (2, 32))

        if open_count > 0:
            self.write_telemetry(now_utc, "IN_POSITION", legs_telemetry)
            return True

        if is_in_entry_window(now_utc):
            acc = mt5.account_info()
            equity = float(acc.equity) if acc else 0.0
            if equity <= 0:
                self.write_telemetry(now_utc, "EQUITY_UNAVAILABLE", legs_telemetry)
                return True

            if today.isoformat() in self.boj_decision_dates:
                log(f"[BOJ_MPM_DAY] Today {today.isoformat()} is both Tokyo Bank Month-End and a BOJ Decision Day (exits 02:30 UTC / SL cap {SL_CAP_PIPS:.0f}p).")

            for sym, cfg in LEGS.items():
                if exec_months.get(sym) == month_key:
                    continue

                is_open, mkt_reason, _ = is_market_open(sym, now_utc=now_utc)
                if not is_open:
                    log(f"[SKIP] {sym} market closed: {mkt_reason}")
                    continue

                last_close, d1_atr_p, sp_pips = raw_diag[sym]
                if d1_atr_p is None:
                    log(f"[SKIP] {sym} insufficient completed D1 bars for ATR(14).")
                    continue
                if sp_pips is None or sp_pips > cfg["max_spread_pips"]:
                    log(f"[SPREAD GUARD] {sym} spread={sp_pips}p > cap {cfg['max_spread_pips']:.1f}p — retrying inside window.")
                    continue

                info = mt5.symbol_info(sym)
                tick = mt5.symbol_info_tick(sym)
                if info is None or tick is None or tick.bid <= 0:
                    continue

                sl_pips = clamp_sl_pips(d1_atr_p)
                lot = calculate_leg_lot_size(
                    equity=equity,
                    total_risk_pct=RISK_PCT_PER_EVENT,
                    leg_weight=cfg["weight"],
                    sl_pips=sl_pips,
                    tick_size=float(info.trade_tick_size or info.point or 0.001),
                    tick_value=float(info.trade_tick_value or 0.0),
                    vol_min=float(info.volume_min or 0.01),
                    vol_step=float(info.volume_step or 0.01),
                    vol_max=float(info.volume_max or 100.0),
                    pip_size=PIP_SIZE,
                )
                if lot <= 0:
                    log(f"[SKIP] {sym} computed lot <= 0 (equity={equity:.2f}, sl={sl_pips:.1f}p).")
                    continue

                digits = int(info.digits)
                entry_px = float(tick.bid)
                sl_px = round(entry_px + sl_pips * PIP_SIZE, digits)

                req = {
                    "action": mt5.TRADE_ACTION_DEAL,
                    "symbol": sym,
                    "volume": float(lot),
                    "type": mt5.ORDER_TYPE_SELL,
                    "price": entry_px,
                    "sl": float(sl_px),
                    "tp": 0.0,
                    "deviation": 20,
                    "magic": MAGIC,
                    "comment": f"ANT TokyoFix ME ({RISK_PCT_PER_EVENT*cfg['weight']*100:.2f}%)",
                    "type_time": mt5.ORDER_TIME_GTC,
                    "type_filling": get_filling_mode(sym),
                }
                res = send_guarded_entry_order(req, log)
                if res and getattr(res, "retcode", None) == mt5.TRADE_RETCODE_DONE:
                    exec_months[sym] = month_key
                    self.save_state()
                    legs_telemetry[sym]["last_month_traded"] = month_key
                    log(
                        f"[FILLED] {sym} SELL {lot:.2f}L @ {entry_px:.{digits}f} | "
                        f"SL={sl_px:.{digits}f} ({sl_pips:.1f}p = 0.40x D1_ATR {d1_atr_p:.1f}p) | "
                        f"TimeExit=02:30 UTC | Ticket=#{res.order}"
                    )
                else:
                    err = getattr(res, "comment", mt5.last_error())
                    log(f"[ENTRY REJECTED] {sym} SELL: {err}")

            final_open = len(self._active_positions())
            status_str = "IN_POSITION" if final_open > 0 else "ARMED_TODAY"
            self.write_telemetry(now_utc, status_str, legs_telemetry)
            return True

        # Status outside entry window
        all_done = all(exec_months.get(sym) == month_key for sym in LEGS)
        if all_done:
            status_str = "COMPLETED_THIS_MONTH"
        elif is_me_today and (now_utc.hour, now_utc.minute) < ENTRY_START_UTC:
            status_str = "ARMED_TODAY"
        else:
            status_str = "IDLE_WAITING_MONTH_END"

        self.write_telemetry(now_utc, status_str, legs_telemetry)
        return in_fast_window


def main():
    if not initialize_mt5():
        log("FATAL: MT5 initialization failed.")
        sys.exit(1)

    engine = TokyoFixMonthEndEngine()
    try:
        while True:
            fast = False
            try:
                fast = engine.scan_and_execute()
            except Exception as e:
                log(f"Cycle error: {e}")
            time.sleep(2 if fast else 60)
    except KeyboardInterrupt:
        log("Shutting down cleanly...")
    finally:
        shutdown_mt5()


if __name__ == "__main__":
    main()
