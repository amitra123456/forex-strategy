"""
Production Unit Tests for GLD 50-MA Vol-Targeted Trend + Extreme Exit Bot (Magic 777890)
=========================================================================================
"""

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from trading.bot_manager import get_engine_family
from trading.gld_50ma_trend_bot import (
    MAGIC,
    SLEEVE_CAP_FRAC,
    compute_emergency_sl,
    compute_target_shares,
    evaluate_gld_d1_signal,
    is_friday_liquidation_time,
    is_us_rth_window,
)
from trading.status import MAGIC_ENGINE_MAP


def _make_d1_df(closes, opens=None, lows=None, highs=None) -> pd.DataFrame:
    n = len(closes)
    dates = pd.bdate_range("2025-01-01", periods=n, tz="UTC")
    c = np.asarray(closes, dtype=float)
    o = c.copy() if opens is None else np.asarray(opens, dtype=float)
    l = np.minimum(o, c) - 0.5 if lows is None else np.asarray(lows, dtype=float)
    h = np.maximum(o, c) + 0.5 if highs is None else np.asarray(highs, dtype=float)
    return pd.DataFrame({"time": dates, "open": o, "high": h, "low": l, "close": c, "volume": 1000})


def test_magic_777890_wiring_no_vacuum_collision():
    assert get_engine_family(MAGIC) == "GLD_50MA_TREND"
    assert get_engine_family(777790) == "VACUUM"
    assert MAGIC in MAGIC_ENGINE_MAP

    trailing_src = Path("trading/production_trailing_manager.py").read_text(encoding="utf-8")
    assert "777890" in trailing_src


def test_d1_signal_bear_and_normal_bull():
    # Pure downtrend -> EMA10 <= SMA50 -> IDLE_BEAR_CASH
    bear_closes = np.linspace(300.0, 220.0, 240)
    res_bear = evaluate_gld_d1_signal(_make_d1_df(bear_closes))
    assert res_bear["valid"] is True
    assert res_bear["target_raw"] == 0.0
    assert res_bear["target_weight"] == 0.0
    assert res_bear["regime_status"] == "IDLE_BEAR_CASH"

    # Steady gradual uptrend (< +25% above SMA200) -> BULL_ACTIVE
    bull_closes = np.linspace(200.0, 240.0, 240) + np.sin(np.arange(240) * 0.4) * 1.2
    res_bull = evaluate_gld_d1_signal(_make_d1_df(bull_closes))
    assert res_bull["valid"] is True
    assert res_bull["dist200_pct"] < 25.0
    assert res_bull["target_raw"] == 1.0
    assert 0.0 < res_bull["target_weight"] <= 1.0
    assert res_bull["regime_status"] == "BULL_ACTIVE"


def test_d1_signal_extreme_exit_rebound_and_bear_reset():
    # Warm up steady base then spike >= +25% above SMA200
    base = np.linspace(200.0, 220.0, 220)
    spike = np.linspace(222.0, 295.0, 15)  # sharp parabolic rally well over +25% above SMA200
    closes = np.concatenate([base, spike])
    res_ext = evaluate_gld_d1_signal(_make_d1_df(closes))
    assert res_ext["dist200_pct"] >= 25.0
    assert res_ext["target_raw"] == 0.0
    assert res_ext["target_weight"] == 0.0
    assert res_ext["wait_for_50ma_rebound"] is True
    assert res_ext["regime_status"] == "WAITING_50MA_REBOUND"

    # Add gentle drift still above SMA50 while below +25% threshold, without touching SMA50 -> still waiting
    mid = np.linspace(294.0, 275.0, 8)
    closes_mid = np.concatenate([closes, mid])
    df_mid = _make_d1_df(closes_mid)
    res_mid = evaluate_gld_d1_signal(df_mid)
    if res_mid["ema10"] > res_mid["sma50"]:
        assert res_mid["wait_for_50ma_rebound"] is True
        assert res_mid["target_raw"] == 0.0

    # Force a clean pullback bar that touches SMA50 and closes bullish above SMA50 while EMA10 > SMA50
    df_reb = df_mid.copy()
    last_sma50 = res_mid["sma50"]
    last_i = len(df_reb) - 1
    df_reb.loc[last_i, "open"] = last_sma50 + 0.2
    df_reb.loc[last_i, "low"] = last_sma50 - 0.5
    df_reb.loc[last_i, "close"] = last_sma50 + 3.0
    df_reb.loc[last_i, "high"] = last_sma50 + 3.5
    res_reb = evaluate_gld_d1_signal(df_reb)
    assert res_reb["ema10"] > res_reb["sma50"]
    assert res_reb["target_raw"] == 1.0
    assert res_reb["wait_for_50ma_rebound"] is False
    assert res_reb["regime_status"] == "BULL_ACTIVE"

    # Now append deep drop so EMA10 <= SMA50 -> resets wait_for_rebound and returns IDLE_BEAR_CASH
    drop = np.linspace(last_sma50 - 5.0, 180.0, 30)
    res_reset = evaluate_gld_d1_signal(_make_d1_df(np.concatenate([closes_mid, drop])))
    assert res_reset["wait_for_50ma_rebound"] is False
    assert res_reset["target_raw"] == 0.0
    assert res_reset["regime_status"] == "IDLE_BEAR_CASH"


def test_rth_windows_sunday_blackout_and_friday_liquidation():
    # Sunday blackout (< Mon 00:00 UTC)
    sun = datetime(2026, 12, 13, 18, 0, tzinfo=timezone.utc)
    ok_sun, _ = is_us_rth_window(sun, for_entry=True)
    assert ok_sun is False

    # Monday 09:44 NY (14:44 UTC in Dec EST) -> entry blocked; 09:45 NY -> allowed
    mon_pre = datetime(2026, 12, 14, 14, 44, tzinfo=timezone.utc)
    mon_open = datetime(2026, 12, 14, 14, 45, tzinfo=timezone.utc)
    assert is_us_rth_window(mon_pre, for_entry=True)[0] is False
    assert is_us_rth_window(mon_open, for_entry=True)[0] is True

    # Friday 15:35 NY (20:35 UTC in Dec EST) -> entry blocked, management allowed, not yet 15:45 liquidation
    fri_late = datetime(2026, 12, 11, 20, 35, tzinfo=timezone.utc)
    assert is_us_rth_window(fri_late, for_entry=True)[0] is False
    assert is_us_rth_window(fri_late, for_entry=False)[0] is True
    assert is_friday_liquidation_time(fri_late) is False

    # Friday 15:45 NY (20:45 UTC in Dec EST) -> mandatory auto-liquidation True
    fri_liq = datetime(2026, 12, 11, 20, 45, tzinfo=timezone.utc)
    assert is_friday_liquidation_time(fri_liq) is True


def test_share_sizing_and_emergency_sl():
    # $100,000 equity * 15% cap * 0.75 weight = $11,250 -> floor(11250 / 336.50) = 33 shares
    shares = compute_target_shares(equity=100000.0, ask=336.50, target_weight=0.75, sleeve_cap_frac=SLEEVE_CAP_FRAC)
    assert shares == 33
    assert compute_target_shares(equity=100000.0, ask=336.50, target_weight=0.0) == 0

    # 4.0x D1 ATR emergency stop loss
    sl = compute_emergency_sl(ask=340.00, d1_atr14=6.25, digits=2)
    assert sl == 315.00
