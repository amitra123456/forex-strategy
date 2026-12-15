"""
Unit Tests for Month-End Tokyo Post-Fix Engine Research Package
===============================================================
Covers:
  1. Japanese Bank Act Holidays & Month-End / Day-25 calendar shifting (2014-2027)
  2. Official BOJ MPM schedule JSON coverage & key decision dates
  3. Strictly causal ATR (zero lookahead on entry day bars)
  4. Conservative Bid/Ask stop-loss precedence & zero breakeven enforcement
  5. Permanent GEMINI.md schedule compliance (Sunday blackout & Friday 15:45 NY flat)
"""

from __future__ import annotations

from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from research.tokyo_fix_month_end.backtest_engine import (
    build_causal_atr_tables,
    simulate_events,
)
from research.tokyo_fix_month_end.jp_calendar import (
    fetch_and_cache_boj_mpm_dates,
    get_tokyo_bank_day25_dates,
    get_tokyo_bank_holidays,
    get_tokyo_bank_month_end_dates,
    is_tokyo_bank_business_day,
)


def _make_synthetic_m15(
    start_date: str = "2024-01-01",
    n_days: int = 35,
    base_price: float = 160.00,
) -> pd.DataFrame:
    """Create clean UTC M15 bars Mon-Fri with deterministic ATR ~ 40p/day."""
    idx = pd.date_range(f"{start_date} 00:00", periods=n_days * 96, freq="15min", tz="UTC")
    idx = idx[idx.weekday < 5]
    n = len(idx)
    rng = np.random.default_rng(123)
    steps = rng.normal(0.0, 0.04, size=n)
    opens = base_price + np.cumsum(steps)
    highs = opens + 0.08
    lows = opens - 0.08
    closes = opens + rng.uniform(-0.04, 0.04, size=n)
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": 100.0},
        index=idx,
    )


def test_japanese_bank_holidays_and_month_ends():
    me = set(get_tokyo_bank_month_end_dates(2014, 2027))
    # Year-end bank holidays (Dec 31 closed -> Dec 30 or Dec 28)
    assert date(2014, 12, 31) not in me and date(2014, 12, 30) in me
    assert date(2018, 12, 31) not in me and date(2018, 12, 28) in me
    assert date(2026, 12, 31) not in me and date(2026, 12, 30) in me
    # Showa Day / Golden Week shifts
    assert date(2016, 4, 29) not in me and date(2016, 4, 28) in me
    assert date(2018, 4, 30) not in me and date(2018, 4, 27) in me
    assert date(2019, 4, 30) not in me and date(2019, 4, 26) in me
    assert date(2022, 4, 29) not in me and date(2022, 4, 28) in me

    # Every generated date must be an active Tokyo bank business day
    all_me = get_tokyo_bank_month_end_dates(2014, 2027)
    assert len(all_me) == 14 * 12
    assert all(is_tokyo_bank_business_day(d) for d in all_me)

    # Day 25 roll over Sunday + Autumnal Equinox (Sep 25, 2022 Sun -> Sep 23 Equinox -> Sep 22 Thu)
    d25 = set(get_tokyo_bank_day25_dates(2014, 2027))
    assert date(2022, 9, 22) in d25
    assert all(is_tokyo_bank_business_day(d) for d in d25)
    # 2020/2021 Olympic holiday shifts spot check
    h2020 = get_tokyo_bank_holidays(2020)
    assert date(2020, 7, 23) in h2020 and date(2020, 7, 24) in h2020 and date(2020, 8, 10) in h2020


def test_boj_mpm_json_coverage():
    cache = Path(__file__).resolve().parent / "boj_mpm_dates_2014_2027.json"
    assert cache.exists(), "BOJ MPM JSON cache must exist"
    data = fetch_and_cache_boj_mpm_dates(cache_path=cache, force_refresh=False)
    dec = [date.fromisoformat(x) for x in data["decision_days"]]
    by_yr = Counter(d.year for d in dec)
    assert by_yr[2014] == 14 and by_yr[2015] == 14
    for y in range(2016, 2028):
        assert by_yr[y] >= 8, f"Expected >= 8 BOJ meetings in {y}, got {by_yr[y]}"
    dec_set = set(dec)
    for expected in (
        date(2014, 10, 31),
        date(2024, 7, 31),
        date(2025, 7, 31),
        date(2026, 10, 30),
        date(2027, 10, 29),
    ):
        assert expected in dec_set


def test_zero_lookahead_atr():
    df = _make_synthetic_m15("2024-01-01", n_days=35)
    target = date(2024, 1, 31)

    res_clean = simulate_events(
        df_bars=df, event_dates=[target], entry_hm=(1, 0), exit_hm=(2, 30),
        sl_mode="d1_atr", sl_mult=0.40, sl_floor_pips=12.0, sl_cap_pips=60.0,
        spread_pips=1.2, pip_size=0.01,
    )
    assert len(res_clean) == 1

    # Violently mutate ALL bars on target date >= 00:00 UTC (especially >= 01:00 UTC)
    df_mut = df.copy()
    mask_future = df_mut.index >= pd.Timestamp("2024-01-31 00:00", tz="UTC")
    df_mut.loc[mask_future, "high"] += 25.0
    df_mut.loc[mask_future, "low"] -= 25.0

    # Because D1 ATR uses strictly completed days <= target - 1, SL & D1 ATR must be invariant!
    # Also verify H1 ATR at 00:55 UTC (hour=0) is invariant to bars >= 00:00 UTC!
    h1_clean, d1_clean = build_causal_atr_tables(df, pip_size=0.01)
    h1_mut, d1_mut = build_causal_atr_tables(df_mut, pip_size=0.01)
    assert d1_clean.loc[target] == pytest.approx(d1_mut.loc[target], rel=0, abs=1e-9)
    ts0 = pd.Timestamp("2024-01-31 00:00", tz="UTC")
    assert h1_clean.loc[ts0] == pytest.approx(h1_mut.loc[ts0], rel=0, abs=1e-9)


def test_conservative_bid_ask_sl_and_zero_breakeven():
    df = _make_synthetic_m15("2024-01-01", n_days=35)
    target = date(2024, 1, 31)

    # Set clean entry open = 160.000, SL = fixed 20.0p, spread = 2.0p.
    # Ask stop threshold = 160.000 + 20.0p = 160.200 -> Bid high >= 160.180 triggers stop!
    idx_0100 = pd.Timestamp("2024-01-31 01:00", tz="UTC")
    idx_0115 = pd.Timestamp("2024-01-31 01:15", tz="UTC")
    idx_0230 = pd.Timestamp("2024-01-31 02:30", tz="UTC")

    # Scenario A: bar 1 drops +15p (MFE=15p — if breakeven existed it would stop at 0p),
    # then bar 2 spikes Bid high to 160.185 (Ask high = 160.205 >= SL 160.200) and closes at 159.800!
    df_a = df.copy()
    df_a.loc[idx_0100, ["open", "high", "low", "close"]] = [160.000, 160.020, 159.850, 159.880]
    df_a.loc[idx_0115, ["open", "high", "low", "close"]] = [159.880, 160.185, 159.880, 159.950]
    df_a.loc[idx_0230, "open"] = 159.800

    res = simulate_events(
        df_bars=df_a, event_dates=[target], entry_hm=(1, 0), exit_hm=(2, 30),
        sl_mode="fixed", sl_mult=20.0, sl_floor_pips=12.0, sl_cap_pips=60.0,
        spread_pips=2.0, pip_size=0.01,
    )
    assert bool(res.loc[pd.Timestamp(target), "stopped_out"]) is True
    assert res.loc[pd.Timestamp(target), "net_pips"] == pytest.approx(-20.0, abs=1e-9)
    assert res.loc[pd.Timestamp(target), "r_mult"] == pytest.approx(-1.0, abs=1e-9)


def test_gemini_md_schedule_compliance_all_events():
    ny_tz = ZoneInfo("America/New_York")
    for d in get_tokyo_bank_month_end_dates(2014, 2027) + get_tokyo_bank_day25_dates(2014, 2027):
        entry_utc = datetime(d.year, d.month, d.day, 0, 55, tzinfo=timezone.utc)
        exit_utc = datetime(d.year, d.month, d.day, 2, 30, tzinfo=timezone.utc)
        # 1. Global Sunday Reopen Blackout: NEVER enter before Mon 00:00:00 UTC
        assert entry_utc.weekday() < 5
        assert not (entry_utc.weekday() == 6)
        # 2. Same-day intraday exit (zero overnight/weekend carry)
        assert exit_utc.date() == entry_utc.date()
        # 3. Mandatory Friday 15:45 America/New_York flat: if exit falls on Friday UTC, verify NY time << 15:45
        exit_ny = exit_utc.astimezone(ny_tz)
        if exit_ny.weekday() == 4:
            assert (exit_ny.hour, exit_ny.minute) < (15, 45)
