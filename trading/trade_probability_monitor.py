"""
Display-Only Calibrated Trade Probability & Live-Expectancy Monitor
====================================================================
Provides calibrated entry win-probability priors, real-time in-trade P(Win),
expected final R (E[Final R]), and P(Hit SL) via a 1D absorbing-barrier Markov
grid with walk-forward out-of-sample Platt recalibration.

Design & Safety:
  - Strictly DISPLAY-ONLY (`mode = "DISPLAY_ONLY"`). Does not modify stops,
    take-profits, or trigger early exits on any live bot.
  - Evaluates remaining horizon capped by Mandatory Friday 15:45 America/New_York
    Auto-Liquidation.
  - If a live trailing stop has already locked SL strictly past entry (r_sl > 0),
    immediately reports 100.0% Profit Locked.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Optional
from zoneinfo import ZoneInfo

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CALIBRATION_PATH = PROJECT_ROOT / "trading" / "prob_monitor_calibration.json"
NY_TZ = ZoneInfo("America/New_York")

# Neutral fallback priors if calibration JSON has not been generated yet
DEFAULT_ENGINE_PRIORS: Dict[int, Dict[str, Any]] = {
    777880: {
        "engine": "CROSS_ASSET_80H",
        "entry_win_rate": 0.43,
        "entry_exp_r": 0.18,
        "avg_hold_h": 28.0,
        "default_max_hold_h": 108.0,
        "sl_atr_mult": 2.5,
        "trail_width_r": 1.60,
        "platt_a": 1.0,
        "platt_b": 0.0,
        "oos_brier": None,
        "oos_ece": None,
    },
    777490: {
        "engine": "GBPJPY_PURGED_WF",
        "entry_win_rate": 0.52,
        "entry_exp_r": 0.25,
        "avg_hold_h": 16.0,
        "default_max_hold_h": 24.0,
        "sl_atr_mult": 2.2,
        "trail_width_r": None,
        "platt_a": 1.0,
        "platt_b": 0.0,
        "oos_brier": None,
        "oos_ece": None,
    },
    777870: {
        "engine": "AUDJPY_H1_MR",
        "entry_win_rate": 0.62,
        "entry_exp_r": 0.12,
        "avg_hold_h": 11.0,
        "default_max_hold_h": 24.0,
        "sl_atr_mult": 1.5,
        "trail_width_r": None,
        "platt_a": 1.0,
        "platt_b": 0.0,
        "oos_brier": None,
        "oos_ece": None,
    },
    777875: {
        "engine": "CHFJPY_D1_TREND",
        "entry_win_rate": 0.45,
        "entry_exp_r": 0.22,
        "avg_hold_h": 180.0,
        "default_max_hold_h": 960.0,
        "sl_atr_mult": 3.0,
        "trail_width_r": 1.67,
        "platt_a": 1.0,
        "platt_b": 0.0,
        "oos_brier": None,
        "oos_ece": None,
    },
    777885: {
        "engine": "TOKYO_FIX_ME",
        "entry_win_rate": 0.64,
        "entry_exp_r": 0.10,
        "avg_hold_h": 1.58,
        "default_max_hold_h": 1.58,
        "sl_atr_mult": 0.4,
        "trail_width_r": None,
        "platt_a": 1.0,
        "platt_b": 0.0,
        "oos_brier": None,
        "oos_ece": None,
    },
    777890: {
        "engine": "GLD_50MA_TREND",
        "entry_win_rate": 0.56,
        "entry_exp_r": 0.15,
        "avg_hold_h": 72.0,
        "default_max_hold_h": 120.0,
        "sl_atr_mult": 4.0,
        "trail_width_r": None,
        "platt_a": 1.0,
        "platt_b": 0.0,
        "oos_brier": None,
        "oos_ece": None,
    },
    777899: {
        "engine": "BOXX_CASH_SLEEVE",
        "entry_win_rate": 0.875,
        "entry_exp_r": 0.05,
        "avg_hold_h": 72.0,
        "default_max_hold_h": 120.0,
        "sl_atr_mult": None,
        "trail_width_r": None,
        "platt_a": 1.0,
        "platt_b": 0.0,
        "oos_brier": None,
        "oos_ece": None,
    },
}


def load_calibration_table(path: Path = CALIBRATION_PATH) -> Dict[int, Dict[str, Any]]:
    """Load OOS Platt calibration parameters and empirical priors per magic number."""
    table: Dict[int, Dict[str, Any]] = {k: dict(v) for k, v in DEFAULT_ENGINE_PRIORS.items()}
    if not path.exists():
        return table
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        engines = raw.get("engines", raw) if isinstance(raw, dict) else {}
        for k_str, vals in engines.items():
            try:
                m = int(k_str)
            except (TypeError, ValueError):
                continue
            if isinstance(vals, dict):
                merged = dict(table.get(m, {}))
                merged.update(vals)
                table[m] = merged
    except Exception:
        pass
    return table


def hours_until_friday_flat(now_utc: Optional[datetime] = None) -> float:
    """Remaining wall-clock hours until Mandatory Friday 15:45 America/New_York Auto-Liquidation."""
    dt_utc = now_utc or datetime.now(timezone.utc)
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=timezone.utc)
    ny = dt_utc.astimezone(NY_TZ)

    wd = ny.weekday()
    if wd == 4 and (ny.hour, ny.minute, ny.second) >= (15, 45, 0):
        return 0.0
    if wd in (5, 6):
        return 0.0

    days_to_fri = (4 - wd) % 7
    fri_date = ny.date() + timedelta(days=days_to_fri)
    fri_liq_ny = datetime(fri_date.year, fri_date.month, fri_date.day, 15, 45, 0, tzinfo=NY_TZ)
    return max(0.0, (fri_liq_ny - ny).total_seconds() / 3600.0)


def apply_platt_calibration(p_raw: float, a: float = 1.0, b: float = 0.0) -> float:
    """Apply logit-space Platt recalibration P_cal = sigmoid(a * logit(p_raw) + b)."""
    p_clamped = min(max(float(p_raw), 1e-4), 1.0 - 1e-4)
    z = math.log(p_clamped / (1.0 - p_clamped))
    arg = min(max(float(a) * z + float(b), -20.0), 20.0)
    p_cal = 1.0 / (1.0 + math.exp(-arg))
    return min(max(p_cal, 0.01), 0.99)


def solve_barrier_win_prob(
    r_now: float,
    r_sl: float,
    r_tp: Optional[float],
    hours_rem: float,
    sigma_r_per_hour: float,
    drift_r_per_hour: float = 0.0,
) -> Dict[str, Any]:
    """
    Exact 1D absorbing-barrier Markov grid solver in initial-R coordinates.
    Returns uncalibrated P(Win), expected terminal R, P(Hit SL), and profit_locked flag.
    """
    r_now = float(r_now)
    r_sl = float(r_sl)
    r_tp_val = float(r_tp) if r_tp is not None else None
    hours_rem = max(0.0, float(hours_rem))
    sigma = min(max(float(sigma_r_per_hour), 0.02), 2.50)
    mu = min(max(float(drift_r_per_hour), -0.02), 0.02)

    if r_sl > 0.0:
        return {
            "p_win": 1.0,
            "exp_final_r": max(r_now, r_sl),
            "p_hit_sl": 0.0,
            "p_hit_tp": 0.0,
            "profit_locked": True,
        }
    if r_now <= r_sl:
        return {
            "p_win": 0.0,
            "exp_final_r": r_sl,
            "p_hit_sl": 1.0,
            "p_hit_tp": 0.0,
            "profit_locked": False,
        }
    if r_tp_val is not None and r_now >= r_tp_val:
        return {
            "p_win": 1.0,
            "exp_final_r": r_tp_val,
            "p_hit_sl": 0.0,
            "p_hit_tp": 1.0,
            "profit_locked": False,
        }
    if hours_rem <= 0.05:
        return {
            "p_win": 1.0 if r_now > 0.0 else 0.0,
            "exp_final_r": r_now,
            "p_hit_sl": 0.0,
            "p_hit_tp": 0.0,
            "profit_locked": False,
        }

    low = r_sl
    high = r_tp_val if r_tp_val is not None else max(r_now + 4.5 * sigma * math.sqrt(hours_rem), 4.0)
    if high <= low + 1e-6:
        return {
            "p_win": 1.0 if r_now > 0.0 else 0.0,
            "exp_final_r": r_now,
            "p_hit_sl": 0.0,
            "p_hit_tp": 0.0,
            "profit_locked": False,
        }

    # Pick grid spacing & steps guaranteeing nu = sigma^2 * dt / dr^2 <= 0.80 (all probs >= 0)
    n_grid = 81
    dr = (high - low) / (n_grid - 1)
    min_steps_var = math.ceil(hours_rem * (sigma ** 2) / (0.80 * (dr ** 2)))
    if min_steps_var > 450:
        min_dr = sigma * math.sqrt(hours_rem / (0.80 * 450.0))
        n_grid = max(31, min(81, int(math.floor((high - low) / min_dr)) + 1))
        dr = (high - low) / (n_grid - 1)
        min_steps_var = math.ceil(hours_rem * (sigma ** 2) / (0.80 * (dr ** 2)))

    n_steps = int(min(500, max(8, round(hours_rem), min_steps_var)))
    dt = hours_rem / float(n_steps)
    nu = min(0.85, (sigma ** 2) * dt / (dr ** 2))
    drift_ratio = (mu * dt) / dr
    max_drift = 0.85 * nu
    if abs(drift_ratio) > max_drift:
        drift_ratio = math.copysign(max_drift, drift_ratio)

    p_up = 0.5 * (nu + drift_ratio)
    p_dn = 0.5 * (nu - drift_ratio)
    p_mid = 1.0 - nu

    grid = np.linspace(low, high, n_grid)
    v_win = (grid > 0.0).astype(float)
    v_win[0] = 0.0
    v_win[-1] = 1.0

    v_exp = grid.copy()
    v_exp[0] = low
    v_exp[-1] = high

    v_sl = np.zeros(n_grid, dtype=float)
    v_sl[0] = 1.0
    v_sl[-1] = 0.0

    for _ in range(n_steps):
        v_win[1:-1] = p_dn * v_win[:-2] + p_mid * v_win[1:-1] + p_up * v_win[2:]
        v_exp[1:-1] = p_dn * v_exp[:-2] + p_mid * v_exp[1:-1] + p_up * v_exp[2:]
        v_sl[1:-1] = p_dn * v_sl[:-2] + p_mid * v_sl[1:-1] + p_up * v_sl[2:]

    p_win_val = float(np.interp(r_now, grid, v_win))
    exp_r_val = float(np.interp(r_now, grid, v_exp))
    p_sl_val = float(np.interp(r_now, grid, v_sl))

    return {
        "p_win": min(max(p_win_val, 0.005), 0.995),
        "exp_final_r": exp_r_val,
        "p_hit_sl": min(max(p_sl_val, 0.0), 1.0),
        "p_hit_tp": 0.0,
        "profit_locked": False,
    }


def _classify_health(p_win_live: float, exp_final_r: float, profit_locked: bool) -> str:
    if profit_locked:
        return "PROFIT LOCKED (SL > Entry)"
    if p_win_live >= 0.55 or exp_final_r >= 0.15:
        return "FAVORABLE"
    if exp_final_r >= -0.15 and p_win_live >= 0.30:
        return "ON-TRACK / NEUTRAL"
    return "AT RISK / UNDERWATER"


def evaluate_live_position_probability(
    pos: Any,
    now_utc: Optional[datetime] = None,
    atr_1h: Optional[float] = None,
    atr_d1: Optional[float] = None,
    entry_risk_price: Optional[float] = None,
    elapsed_sec: Optional[float] = None,
    calibration_table: Optional[Dict[int, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Evaluate display-only calibrated probability of finishing profitable and E[Final R]
    for an open MT5 position (or duck-typed mock position in tests).
    """
    now_utc = now_utc or datetime.now(timezone.utc)
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)

    table = calibration_table if calibration_table is not None else load_calibration_table()
    magic = int(getattr(pos, "magic", 0) or 0)
    cal = table.get(magic, {})

    is_buy = (int(getattr(pos, "type", 0)) == 0)
    entry_p = float(getattr(pos, "price_open", 0.0))
    cur_p = float(getattr(pos, "price_current", entry_p))
    sl = float(getattr(pos, "sl", 0.0) or 0.0)
    tp = float(getattr(pos, "tp", 0.0) or 0.0)

    # Determine initial R unit (in price terms) carefully even after trailing SL moves past entry
    risk_0 = float(entry_risk_price) if (entry_risk_price is not None and entry_risk_price > 0) else 0.0
    if risk_0 <= 0.0 and sl > 0.0:
        if (is_buy and sl < entry_p) or ((not is_buy) and sl > entry_p):
            risk_0 = abs(entry_p - sl)
    if risk_0 <= 0.0:
        sl_mult = float(cal.get("sl_atr_mult") or 2.0)
        if magic in (777875, 777890) and atr_d1 and atr_d1 > 0:
            risk_0 = sl_mult * float(atr_d1)
        elif magic == 777885 and atr_d1 and atr_d1 > 0:
            risk_0 = 0.40 * float(atr_d1)
        elif atr_1h and atr_1h > 0:
            risk_0 = sl_mult * float(atr_1h)
        elif atr_d1 and atr_d1 > 0:
            risk_0 = sl_mult * float(atr_d1) / math.sqrt(24.0)
        else:
            risk_0 = max(entry_p * 0.01, 1e-4)

    gain_price = (cur_p - entry_p) if is_buy else (entry_p - cur_p)
    r_now = gain_price / risk_0

    if sl > 0.0:
        r_sl = ((sl - entry_p) if is_buy else (entry_p - sl)) / risk_0
    else:
        r_sl = -2.0  # Safety virtual floor for unbracketed cash sleeves (e.g. BOXX)

    if tp > 0.0:
        r_tp = ((tp - entry_p) if is_buy else (entry_p - tp)) / risk_0
    else:
        r_tp = None

    if elapsed_sec is None:
        try:
            from trading.mt5_feed import get_position_elapsed_seconds
            elapsed_h = get_position_elapsed_seconds(pos, now_utc.timestamp()) / 3600.0
        except Exception:
            elapsed_h = 0.0
    else:
        elapsed_h = max(0.0, float(elapsed_sec) / 3600.0)

    max_hold_h = float(cal.get("default_max_hold_h") or 108.0)
    if magic == 777490 and not is_buy:
        max_hold_h = min(max_hold_h, 20.0)
    hrs_to_fri = hours_until_friday_flat(now_utc)
    if magic == 777885:
        # Month-End Tokyo Fix exits unconditionally at 02:30 UTC (max 95m hold)
        exit_today = now_utc.replace(hour=2, minute=30, second=0, microsecond=0)
        if exit_today < now_utc and elapsed_h < 2.0:
            hrs_to_close = 0.0
        else:
            hrs_to_close = max(0.0, (exit_today - now_utc).total_seconds() / 3600.0) if now_utc.hour < 3 else max(0.0, 1.58 - elapsed_h)
        hours_rem = min(max(0.0, max_hold_h - elapsed_h), hrs_to_fri, hrs_to_close)
    else:
        hours_rem = min(max(0.0, max_hold_h - elapsed_h), hrs_to_fri)

    # Estimate per-hour volatility in initial-R units
    if atr_1h is not None and atr_1h > 0:
        sigma_r = float(atr_1h) / risk_0
    elif atr_d1 is not None and atr_d1 > 0:
        sigma_r = (float(atr_d1) / math.sqrt(24.0)) / risk_0
    else:
        sigma_r = 0.15

    # Conservative half-shrunk drift from entry prior expectancy
    entry_exp_r = float(cal.get("entry_exp_r") or 0.0)
    avg_hold_h = max(float(cal.get("avg_hold_h") or 24.0), 2.0)
    drift_r = 0.5 * (entry_exp_r / avg_hold_h)

    raw = solve_barrier_win_prob(
        r_now=r_now,
        r_sl=r_sl,
        r_tp=r_tp,
        hours_rem=hours_rem,
        sigma_r_per_hour=sigma_r,
        drift_r_per_hour=drift_r,
    )

    if raw["profit_locked"]:
        p_win_live = 1.0
    elif hours_rem <= 0.05:
        p_win_live = 1.0 if r_now > 0.0 else 0.0
    else:
        p_win_live = apply_platt_calibration(
            raw["p_win"],
            a=float(cal.get("platt_a", 1.0)),
            b=float(cal.get("platt_b", 0.0)),
        )

    return {
        "engine": str(cal.get("engine", f"MAGIC_{magic}")),
        "magic": magic,
        "entry_prior_win_pct": round(float(cal.get("entry_win_rate", 0.50)) * 100.0, 1),
        "entry_exp_r": round(entry_exp_r, 2),
        "p_win_raw_pct": round(raw["p_win"] * 100.0, 1),
        "p_win_live_pct": round(p_win_live * 100.0, 1),
        "exp_final_r": round(float(raw["exp_final_r"]), 2),
        "p_hit_sl_pct": round(float(raw["p_hit_sl"]) * 100.0, 1),
        "float_r": round(r_now, 2),
        "locked_r": round(r_sl, 2),
        "hours_rem": round(hours_rem, 1),
        "profit_locked": bool(raw["profit_locked"]),
        "health_tag": _classify_health(p_win_live, float(raw["exp_final_r"]), bool(raw["profit_locked"])),
        "oos_ece": cal.get("oos_ece"),
        "oos_brier": cal.get("oos_brier"),
        "mode": "DISPLAY_ONLY",
    }
