"""
Production Unit Tests for Month-End Tokyo Post-Fix Bot (Magic: 777885)
========================================================================
Tests:
  1. get_engine_family(777885) == "TOKYO_FIX_ME" (must not collide with EEI % 100 == 85).
  2. 777885 whitelisted in production_trailing_manager.SELF_MANAGED_HTF_MAGICS & status.MAGIC_ENGINE_MAP.
  3. Production Japanese calendar next-date lookup (2026-12-08 -> 2026-12-30).
  4. Causal D1 ATR(14) & [12p, 60p] SL clamp + lot sizing rounding.
  5. Entry window gating [00:55, 00:57) UTC & time exit >= 02:30 UTC (or >= 95m) + zero breakeven.
"""

from __future__ import annotations

import ast
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trading.bot_manager import get_engine_family
from trading.jp_calendar import get_tokyo_bank_month_end_for_month, next_tokyo_bank_month_end
from trading.status import MAGIC_ENGINE_MAP
from trading.tokyo_fix_month_end_bot import (
    MAGIC,
    calculate_leg_lot_size,
    clamp_sl_pips,
    compute_causal_d1_atr14_pips,
    is_in_entry_window,
    should_time_exit,
)


def test_magic_registration_and_no_eei_collision():
    assert MAGIC == 777885
    assert get_engine_family(777885) == "TOKYO_FIX_ME"
    # Verify genuine EEI numbers still map to EEI
    assert get_engine_family(777785) == "EEI"
    assert 777885 in MAGIC_ENGINE_MAP

    trailing_src = Path("trading/production_trailing_manager.py").read_text(encoding="utf-8")
    tree = ast.parse(trailing_src)
    found_777885 = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "SELF_MANAGED_HTF_MAGICS":
                    vals = ast.literal_eval(node.value)
                    assert 777885 in vals
                    found_777885 = True
    assert found_777885, "SELF_MANAGED_HTF_MAGICS missing from production_trailing_manager.py"


def test_production_calendar_and_entry_exit_gates():
    assert next_tokyo_bank_month_end(date(2026, 12, 8)) == date(2026, 12, 30)
    assert get_tokyo_bank_month_end_for_month(2026, 12) == date(2026, 12, 30)
    assert next_tokyo_bank_month_end(date(2026, 12, 31)) == date(2027, 1, 29)

    # Entry window: [00:55, 00:57) UTC strictly on Tokyo Bank Month-End
    assert is_in_entry_window(datetime(2026, 12, 30, 0, 54, 59, tzinfo=timezone.utc)) is False
    assert is_in_entry_window(datetime(2026, 12, 30, 0, 55, 0, tzinfo=timezone.utc)) is True
    assert is_in_entry_window(datetime(2026, 12, 30, 0, 56, 59, tzinfo=timezone.utc)) is True
    assert is_in_entry_window(datetime(2026, 12, 30, 0, 57, 0, tzinfo=timezone.utc)) is False
    # Dec 31 is bank holiday -> blocked!
    assert is_in_entry_window(datetime(2026, 12, 31, 0, 55, 30, tzinfo=timezone.utc)) is False
    # Regular non-ME weekday -> blocked!
    assert is_in_entry_window(datetime(2026, 12, 8, 0, 55, 30, tzinfo=timezone.utc)) is False

    # Exit gating
    open_dt = datetime(2026, 12, 30, 0, 55, 5, tzinfo=timezone.utc)
    assert should_time_exit(datetime(2026, 12, 30, 2, 29, 59, tzinfo=timezone.utc), open_dt) is False
    assert should_time_exit(datetime(2026, 12, 30, 2, 30, 0, tzinfo=timezone.utc), open_dt) is True
    assert should_time_exit(datetime(2026, 12, 30, 2, 30, 5, tzinfo=timezone.utc), open_dt) is True
    # Safety ceiling >95m even if clock weird
    open_early = datetime(2026, 12, 30, 0, 40, 0, tzinfo=timezone.utc)
    assert should_time_exit(datetime(2026, 12, 30, 2, 16, 0, tzinfo=timezone.utc), open_early) is True


def test_causal_d1_atr_clamp_and_lot_sizing():
    # 20 weekday D1 bars with fixed True Range = 100p (1.00 JPY)
    dates = pd.bdate_range("2026-11-01", periods=20, tz="UTC")
    df_d1 = pd.DataFrame({
        "time": dates,
        "open": 170.0,
        "high": 170.50,
        "low": 169.50,
        "close": 170.0,
    })
    last_c, atr_p = compute_causal_d1_atr14_pips(df_d1, pip_size=0.01)
    assert last_c == pytest.approx(170.0)
    assert atr_p == pytest.approx(100.0)
    assert clamp_sl_pips(atr_p) == pytest.approx(40.0)
    assert clamp_sl_pips(20.0) == pytest.approx(12.0)
    assert clamp_sl_pips(200.0) == pytest.approx(60.0)

    # Lot sizing check: $103,276.97 * 0.75% * 0.50 = $387.29 risk; SL=40p, tick_val=$0.6221 ($6.221/pip)
    # raw_lot = 387.29 / (40 * 6.221) = 1.556 -> floored 1.55
    lots = calculate_leg_lot_size(
        equity=103276.97,
        total_risk_pct=0.0075,
        leg_weight=0.50,
        sl_pips=40.0,
        tick_size=0.001,
        tick_value=0.6221,
        vol_min=0.01,
        vol_step=0.01,
        vol_max=100.0,
    )
    assert lots == pytest.approx(1.55, abs=1e-9)
