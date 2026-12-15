"""
GLD 50-MA Vol-Targeted Trend + Parabolic Extreme Exit Bot (Magic: 777890)
==========================================================================
Production implementation of the audited GLD Variant A2 strategy:
  - Asset & Direction: Long-only GLD (SPDR Gold Shares ETF) with 15% max equity cap.
  - Strictly Causal D1 Signal (completed D1 bars via completed_only=True):
      * Core Trend: EMA(10) > SMA(50). When EMA(10) <= SMA(50), stay 100% flat in cash.
      * Parabolic Extreme Exit: If Close >= +25% above SMA(200), exit to cash and arm
        wait_for_50ma_rebound (avoiding blow-off reversal givebacks).
      * 50-MA Rebound Re-Entry: After an extreme exit, stay in cash until Low pulls back
        within SMA(50) + 0.25 * ATR(14) and closes bullish above SMA(50) (Close > Open & Close > SMA50).
      * Vol-Targeting: target_weight = min(1.0, 12% / max(20d realized vol, 6%)).
  - Risk & Execution Guards:
      * Emergency Hard SL = entry_ask - 4.0 * D1_ATR(14); TP = 0.0.
      * Breakeven protection is PERMANENTLY DISABLED per GEMINI.md.
      * US RTH Entry Window: Mon-Fri 09:45 - 15:30 America/New_York (avoids opening spread).
      * Mandatory Friday 15:45 America/New_York Auto-Liquidation (100% flat for weekend).
      * Global Sunday Reopen Blackout (< Monday 00:00:00 UTC).
      * Routed through send_guarded_entry_order & is_market_open.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from zoneinfo import ZoneInfo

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
from trading.market_hours import is_market_open
from trading.mt5_feed import fetch_candles, initialize_mt5, shutdown_mt5

SYMBOL = "GLD"
MAGIC = 777890
SLEEVE_CAP_FRAC = 0.15  # Max 15% of equity notional (keeps GLD + BOXX <= 40% margin)
TARGET_ANN_VOL = 0.12
MIN_VOL_FLOOR = 0.06
EXTREME_DIST200_PCT = 25.0
REBOUND_ATR_TOL = 0.25
EMERGENCY_SL_ATR_MULT = 4.0
MAX_SPREAD_USD = 0.06

NY_TZ = ZoneInfo("America/New_York")
STATE_PATH = PROJECT_ROOT / "trading" / "gld_50ma_state.json"
TELEMETRY_PATH = PROJECT_ROOT / "trading" / "telemetry_GLD_50MA.json"
LOG_PATH = PROJECT_ROOT / "logs" / "gld_50ma_trend_bot.log"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    line = f"[{ts}] [GLD_50MA] {msg}"
    print(line, flush=True)
    try:
        with open(LOG_PATH, "a", encoding="utf-8", errors="replace") as f:
            f.write(line + "\n")
    except Exception:
        pass


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, path)


def load_state() -> Dict[str, Any]:
    if not STATE_PATH.exists():
        return {}
    try:
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_state(state: Dict[str, Any]) -> None:
    atomic_write_json(STATE_PATH, state)


def is_friday_liquidation_time(now_utc: datetime) -> bool:
    """True on Friday at or after 15:45 America/New_York (mandatory weekend flat)."""
    dt_utc = now_utc if now_utc.tzinfo is not None else now_utc.replace(tzinfo=timezone.utc)
    ny = dt_utc.astimezone(NY_TZ)
    return ny.weekday() == 4 and (ny.hour, ny.minute) >= (15, 45)


def is_us_rth_window(now_utc: datetime, for_entry: bool = True) -> Tuple[bool, str]:
    """Check US RTH execution window while enforcing Sunday blackout and Friday pre-liquidation cutoff."""
    dt_utc = now_utc if now_utc.tzinfo is not None else now_utc.replace(tzinfo=timezone.utc)
    if dt_utc.weekday() == 6:
        return False, "Global Sunday Reopen Blackout (< Mon 00:00 UTC)"

    ny = dt_utc.astimezone(NY_TZ)
    if ny.weekday() >= 5:
        return False, f"Weekend ({ny.strftime('%a %H:%M')} NY)"

    ny_mins = ny.hour * 60 + ny.minute
    if for_entry:
        if 9 * 60 + 45 <= ny_mins < 15 * 60 + 30:
            return True, "US RTH Entry Window (09:45-15:30 NY)"
        return False, f"Outside 09:45-15:30 NY Entry Window ({ny.strftime('%a %H:%M')} NY)"

    if 9 * 60 + 35 <= ny_mins <= 15 * 60 + 55:
        return True, "US RTH Management Window"
    return False, f"Outside 09:35-15:55 NY ({ny.strftime('%a %H:%M')} NY)"


def evaluate_gld_d1_signal(df_d1: Optional[pd.DataFrame]) -> Dict[str, Any]:
    """
    Evaluate strictly completed GLD D1 bars through the deterministic Variant A2 state machine.
    Returns computed indicators, target weight, and state flags.
    """
    if df_d1 is None or len(df_d1) < 205:
        n = 0 if df_d1 is None else len(df_d1)
        return {"valid": False, "reason": f"Insufficient D1 bars ({n} < 205)"}

    work = df_d1.copy()
    if "time" in work.columns:
        t = pd.to_datetime(work["time"], utc=True, errors="coerce")
        work = work[t.dt.weekday < 5].reset_index(drop=True)
    if len(work) < 205:
        return {"valid": False, "reason": f"Insufficient weekday D1 bars ({len(work)} < 205)"}

    o = work["open"].astype(float)
    h = work["high"].astype(float)
    l = work["low"].astype(float)
    c = work["close"].astype(float)

    ema10 = c.ewm(span=10, adjust=False).mean()
    sma50 = c.rolling(50, min_periods=50).mean()
    sma200 = c.rolling(200, min_periods=200).mean()
    prev_c = c.shift(1)
    tr = np.maximum(h - l, np.maximum((h - prev_c).abs(), (l - prev_c).abs()))
    atr14 = tr.rolling(14, min_periods=14).mean()
    vol20 = c.pct_change().rolling(20, min_periods=20).std() * math.sqrt(252.0)
    dist200_pct = (c / sma200 - 1.0) * 100.0

    valid_mask = sma200.notna() & atr14.notna() & vol20.notna()
    if not valid_mask.any():
        return {"valid": False, "reason": "Indicators not finite after lookback warmup"}

    start_idx = int(np.argmax(valid_mask.to_numpy()))
    wait_for_rebound = False
    touched_50ma = False
    target_raw = 0.0

    for i in range(start_idx, len(work)):
        e10 = float(ema10.iloc[i])
        s50 = float(sma50.iloc[i])
        a14 = float(atr14.iloc[i])
        d200 = float(dist200_pct.iloc[i])
        hi_lo = float(l.iloc[i])
        cl = float(c.iloc[i])
        op = float(o.iloc[i])

        if e10 <= s50:
            target_raw = 0.0
            wait_for_rebound = False
            touched_50ma = False
            continue

        if hi_lo <= s50 + REBOUND_ATR_TOL * a14:
            touched_50ma = True
        rebound = touched_50ma and (cl > s50) and (cl > op)

        if d200 >= EXTREME_DIST200_PCT:
            target_raw = 0.0
            wait_for_rebound = True
            touched_50ma = False
        elif wait_for_rebound:
            if rebound:
                target_raw = 1.0
                wait_for_rebound = False
                touched_50ma = False
            else:
                target_raw = 0.0
        else:
            target_raw = 1.0

    last_vol = float(vol20.iloc[-1])
    vol_eff = max(last_vol, MIN_VOL_FLOOR) if np.isfinite(last_vol) else MIN_VOL_FLOOR
    target_weight = min(1.0, TARGET_ANN_VOL / vol_eff) if target_raw > 0.0 else 0.0

    if target_raw > 0.0:
        regime_status = "BULL_ACTIVE"
    elif wait_for_rebound:
        regime_status = "WAITING_50MA_REBOUND"
    else:
        regime_status = "IDLE_BEAR_CASH"

    last_bar_time = None
    if "time" in work.columns:
        last_bar_time = pd.to_datetime(work["time"].iloc[-1], utc=True).isoformat()

    return {
        "valid": True,
        "last_bar_time": last_bar_time,
        "last_close": round(float(c.iloc[-1]), 2),
        "ema10": round(float(ema10.iloc[-1]), 2),
        "sma50": round(float(sma50.iloc[-1]), 2),
        "sma200": round(float(sma200.iloc[-1]), 2),
        "dist200_pct": round(float(dist200_pct.iloc[-1]), 2),
        "vol20_pct": round(float(last_vol * 100.0), 2),
        "d1_atr14": round(float(atr14.iloc[-1]), 2),
        "target_raw": float(target_raw),
        "target_weight": round(float(target_weight), 4),
        "wait_for_50ma_rebound": bool(wait_for_rebound),
        "touched_50ma": bool(touched_50ma),
        "regime_status": regime_status,
    }


def compute_target_shares(
    equity: float,
    ask: float,
    target_weight: float,
    sleeve_cap_frac: float = SLEEVE_CAP_FRAC,
    vol_step: float = 1.0,
    vol_min: float = 1.0,
) -> int:
    """Compute whole-share GLD allocation capped at sleeve_cap_frac of account equity."""
    if target_weight <= 0.0 or equity <= 0.0 or ask <= 0.0 or vol_step <= 0.0:
        return 0
    notional = float(equity) * float(sleeve_cap_frac) * float(target_weight)
    raw = math.floor((notional / float(ask)) / float(vol_step)) * float(vol_step)
    return int(round(raw)) if raw >= float(vol_min) else 0


def compute_emergency_sl(
    ask: float,
    d1_atr14: float,
    digits: int = 2,
    mult: float = EMERGENCY_SL_ATR_MULT,
) -> float:
    """Compute catastrophic 4.0x D1 ATR emergency stop-loss (breakeven disabled by design)."""
    return round(max(0.01, float(ask) - float(mult) * float(d1_atr14)), int(digits))


def _close_all_gld_positions(reason: str) -> int:
    positions = list(mt5.positions_get(symbol=SYMBOL) or [])
    closed = 0
    for p in positions:
        if int(getattr(p, "magic", 0) or 0) == MAGIC:
            ok, msg = close_mt5_position(p.ticket, SYMBOL)
            log(f"[{reason}] Close GLD #{p.ticket}: ok={ok} ({msg})")
            if ok:
                closed += 1
    return closed


def _write_telemetry(
    status: str,
    sig: Dict[str, Any],
    target_shares: int,
    open_shares: float,
    detail: str = "",
) -> None:
    payload = {
        "engine": "GLD_50MA_TREND",
        "magic": MAGIC,
        "symbol": SYMBOL,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "detail": detail,
        "sleeve_cap_pct": round(SLEEVE_CAP_FRAC * 100.0, 1),
        "last_bar_time": sig.get("last_bar_time"),
        "last_close": sig.get("last_close"),
        "ema10": sig.get("ema10"),
        "sma50": sig.get("sma50"),
        "sma200": sig.get("sma200"),
        "dist200_pct": sig.get("dist200_pct"),
        "vol20_pct": sig.get("vol20_pct"),
        "d1_atr14": sig.get("d1_atr14"),
        "target_weight": sig.get("target_weight", 0.0),
        "target_shares": int(target_shares),
        "open_shares": round(float(open_shares), 2),
        "wait_for_50ma_rebound": bool(sig.get("wait_for_50ma_rebound", False)),
        "touched_50ma": bool(sig.get("touched_50ma", False)),
        "breakeven": "PERMANENTLY_DISABLED_BY_DESIGN",
    }
    atomic_write_json(TELEMETRY_PATH, payload)


def run_once(now_utc: Optional[datetime] = None, force_telemetry: bool = True) -> Dict[str, Any]:
    """Single daemon evaluation & execution tick."""
    now_utc = now_utc or datetime.now(timezone.utc)
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)

    mt5.symbol_select(SYMBOL, True)
    df_d1 = fetch_candles(SYMBOL, mt5.TIMEFRAME_D1, count=260, completed_only=True)
    sig = evaluate_gld_d1_signal(df_d1)

    gld_pos = [
        p for p in (mt5.positions_get(symbol=SYMBOL) or [])
        if int(getattr(p, "magic", 0) or 0) == MAGIC
    ]
    open_shares = sum(float(p.volume) for p in gld_pos)

    if now_utc.weekday() == 6:
        if force_telemetry:
            _write_telemetry("SUNDAY_BLACKOUT", sig, 0, open_shares, "Global Sunday Reopen Blackout")
        return {"status": "SUNDAY_BLACKOUT", "open_shares": open_shares}

    if is_friday_liquidation_time(now_utc):
        if gld_pos:
            _close_all_gld_positions("FRIDAY 15:45 NY AUTO-LIQUIDATION")
            gld_pos = [
                p for p in (mt5.positions_get(symbol=SYMBOL) or [])
                if int(getattr(p, "magic", 0) or 0) == MAGIC
            ]
            open_shares = sum(float(p.volume) for p in gld_pos)
        if force_telemetry:
            _write_telemetry("FRIDAY_FLAT", sig, 0, open_shares, "Mandatory Friday 15:45 NY Flat")
        return {"status": "FRIDAY_FLAT", "open_shares": open_shares}

    if not sig.get("valid"):
        reason = str(sig.get("reason", "Signal unavailable"))
        if force_telemetry:
            _write_telemetry("DATA_WAIT", sig, 0, open_shares, reason)
        return {"status": "DATA_WAIT", "detail": reason}

    acc = mt5.account_info()
    info = mt5.symbol_info(SYMBOL)
    tick = mt5.symbol_info_tick(SYMBOL)
    equity = float(acc.equity) if acc is not None else 0.0
    ref_price = float(tick.ask) if (tick is not None and tick.ask > 0) else float(sig["last_close"])
    vol_step = float(info.volume_step) if (info is not None and info.volume_step > 0) else 1.0
    vol_min = float(info.volume_min) if (info is not None and info.volume_min > 0) else 1.0
    digits = int(info.digits) if info is not None else 2

    target_shares = compute_target_shares(
        equity=equity,
        ask=ref_price,
        target_weight=float(sig["target_weight"]),
        sleeve_cap_frac=SLEEVE_CAP_FRAC,
        vol_step=vol_step,
        vol_min=vol_min,
    )

    state = load_state()
    state.update({
        "last_bar_time": sig.get("last_bar_time"),
        "regime_status": sig.get("regime_status"),
        "wait_for_50ma_rebound": sig.get("wait_for_50ma_rebound"),
        "touched_50ma": sig.get("touched_50ma"),
        "target_weight": sig.get("target_weight"),
    })

    # Exit open position if D1 signal turned to 0 (EMA10 <= SMA50 or Dist200 >= +25%)
    if open_shares > 0 and target_shares == 0:
        rth_mgmt, mgmt_msg = is_us_rth_window(now_utc, for_entry=False)
        if rth_mgmt:
            exit_reason = (
                f"EXTREME_EXIT Dist200={sig['dist200_pct']:+.1f}%"
                if sig.get("wait_for_50ma_rebound")
                else f"TREND_EXIT EMA10({sig['ema10']})<=SMA50({sig['sma50']})"
            )
            _close_all_gld_positions(exit_reason)
            open_shares = sum(
                float(p.volume) for p in (mt5.positions_get(symbol=SYMBOL) or [])
                if int(getattr(p, "magic", 0) or 0) == MAGIC
            )
            status = sig["regime_status"] if open_shares == 0 else "EXIT_RETRY"
        else:
            status = "EXIT_PENDING_RTH"
        save_state(state)
        if force_telemetry:
            _write_telemetry(status, sig, target_shares, open_shares, mgmt_msg)
        return {"status": status, "open_shares": open_shares}

    # Hold existing position cleanly through the Mon-Fri week (emergency SL + Fri 15:45 NY protect downside)
    if open_shares > 0:
        save_state(state)
        if force_telemetry:
            _write_telemetry("IN_POSITION", sig, target_shares, open_shares, f"Holding {open_shares:.0f} sh")
        return {"status": "IN_POSITION", "open_shares": open_shares}

    # Flat in GLD and bullish signal active -> enter during US RTH Mon-Fri 09:45-15:30 NY
    if target_shares > 0:
        today_ny_str = now_utc.astimezone(NY_TZ).strftime("%Y-%m-%d")
        if state.get("last_entry_ny_date") == today_ny_str:
            status = "SAME_DAY_COOLDOWN"
            detail = f"Already entered on {today_ny_str} NY; avoiding intraday SL whipsaw"
        else:
            rth_ok, rth_msg = is_us_rth_window(now_utc, for_entry=True)
            mkt_ok, mkt_msg, _ = is_market_open(SYMBOL, now_utc)
            if not rth_ok:
                status, detail = "SIGNAL_PENDING_RTH", rth_msg
            elif not mkt_ok:
                status, detail = "MARKET_CLOSED", mkt_msg
            elif tick is None or tick.ask <= 0 or tick.bid <= 0:
                status, detail = "NO_TICK", "Missing live GLD quote"
            elif (tick.ask - tick.bid) > MAX_SPREAD_USD:
                status = "SPREAD_WAIT"
                detail = f"Spread ${tick.ask - tick.bid:.2f} > ${MAX_SPREAD_USD:.2f}"
            else:
                sl = compute_emergency_sl(tick.ask, float(sig["d1_atr14"]), digits=digits)
                req = {
                    "action": mt5.TRADE_ACTION_DEAL,
                    "symbol": SYMBOL,
                    "volume": float(target_shares),
                    "type": mt5.ORDER_TYPE_BUY,
                    "price": float(tick.ask),
                    "sl": float(sl),
                    "tp": 0.0,
                    "deviation": 20,
                    "magic": MAGIC,
                    "comment": "GLD_50MA_A2",
                    "type_time": mt5.ORDER_TIME_GTC,
                    "type_filling": get_filling_mode(SYMBOL),
                }
                res = send_guarded_entry_order(req, log_fn=log)
                ret = getattr(res, "retcode", None) if res is not None else None
                if ret == mt5.TRADE_RETCODE_DONE:
                    state["last_entry_ny_date"] = today_ny_str
                    open_shares = float(target_shares)
                    status = "IN_POSITION"
                    detail = (
                        f"Entered {target_shares} sh BUY GLD @ ${tick.ask:.2f}, "
                        f"SL=${sl:.2f} (4x ATR={sig['d1_atr14']:.2f}), Wt={sig['target_weight']*100:.1f}%"
                    )
                    log(detail)
                else:
                    cmt = getattr(res, "comment", "Unknown") if res is not None else "None"
                    status = "ENTRY_BLOCKED"
                    detail = f"Order rejected [{ret}]: {cmt}"
                    log(detail)
        save_state(state)
        if force_telemetry:
            _write_telemetry(status, sig, target_shares, open_shares, detail)
        return {"status": status, "open_shares": open_shares, "detail": detail}

    # Flat & signal is flat (IDLE_BEAR_CASH or WAITING_50MA_REBOUND)
    save_state(state)
    detail = f"Close=${sig['last_close']} EMA10=${sig['ema10']} SMA50=${sig['sma50']} SMA200=${sig['sma200']}"
    if force_telemetry:
        _write_telemetry(sig["regime_status"], sig, 0, 0.0, detail)
    return {"status": sig["regime_status"], "open_shares": 0.0}


def main() -> None:
    log("Starting GLD 50-MA Vol-Targeted Trend + Parabolic Extreme Exit Bot (Magic 777890)...")
    if not initialize_mt5():
        log("FATAL: MT5 initialization failed.")
        return

    last_telem_ts = 0.0
    last_status = None
    try:
        while True:
            now_utc = datetime.now(timezone.utc)
            ny = now_utc.astimezone(NY_TZ)
            do_telem = (time.time() - last_telem_ts) >= 30.0
            try:
                res = run_once(now_utc=now_utc, force_telemetry=do_telem)
                cur_status = res.get("status")
                if cur_status != last_status:
                    log(f"State -> {cur_status} (open_shares={res.get('open_shares', 0)})")
                    if not do_telem:
                        run_once(now_utc=now_utc, force_telemetry=True)
                    last_telem_ts = time.time()
                    last_status = cur_status
                elif do_telem:
                    last_telem_ts = time.time()
            except Exception as exc:
                log(f"Loop error: {exc}")

            in_fri_liq = (ny.weekday() == 4 and ny.hour == 15 and ny.minute >= 40)
            time.sleep(5 if in_fri_liq else 15)
    finally:
        shutdown_mt5()


if __name__ == "__main__":
    main()
