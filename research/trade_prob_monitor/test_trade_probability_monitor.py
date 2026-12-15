"""
Unit Tests for Display-Only Calibrated Trade Probability & Live-Expectancy Monitor
====================================================================================
"""

from datetime import datetime, timezone
from types import SimpleNamespace

from trading.trade_probability_monitor import (
    apply_platt_calibration,
    evaluate_live_position_probability,
    hours_until_friday_flat,
    solve_barrier_win_prob,
)


def test_barrier_symmetry_and_profit_lock():
    # Fair symmetric bracket: entry at 0, SL at -1, TP at +1, 0 drift -> P(Win) ~ 50%
    sym_res = solve_barrier_win_prob(
        r_now=0.0,
        r_sl=-1.0,
        r_tp=1.0,
        hours_rem=40.0,
        sigma_r_per_hour=0.25,
        drift_r_per_hour=0.0,
    )
    assert 0.48 <= sym_res["p_win"] <= 0.52
    assert sym_res["profit_locked"] is False

    # Trailing stop locked strictly above entry (r_sl > 0) -> immediate 100% locked win
    lock_res = solve_barrier_win_prob(
        r_now=1.8,
        r_sl=0.25,
        r_tp=None,
        hours_rem=24.0,
        sigma_r_per_hour=0.30,
        drift_r_per_hour=0.0,
    )
    assert lock_res["p_win"] == 1.0
    assert lock_res["profit_locked"] is True
    assert lock_res["exp_final_r"] >= 1.8


def test_barrier_monotonicity():
    vals = []
    for r_now in (-0.6, 0.0, 0.6):
        res = solve_barrier_win_prob(
            r_now=r_now,
            r_sl=-1.0,
            r_tp=1.5,
            hours_rem=24.0,
            sigma_r_per_hour=0.20,
            drift_r_per_hour=0.0,
        )
        vals.append((res["p_win"], res["exp_final_r"]))
    assert vals[0][0] < vals[1][0] < vals[2][0]
    assert vals[0][1] < vals[1][1] < vals[2][1]


def test_platt_identity_and_bounds():
    for p in (0.05, 0.25, 0.50, 0.75, 0.95):
        p_id = apply_platt_calibration(p, a=1.0, b=0.0)
        assert abs(p_id - p) < 1e-6
        p_shifted = apply_platt_calibration(p, a=1.3, b=-0.4)
        assert 0.01 <= p_shifted <= 0.99


def test_hours_until_friday_flat():
    # Friday 14:45 NY (19:45 UTC in Dec EST) -> exactly 1.0 hour left
    fri_1445 = datetime(2026, 12, 11, 19, 45, tzinfo=timezone.utc)
    assert abs(hours_until_friday_flat(fri_1445) - 1.0) < 1e-4

    # Friday 16:00 NY (21:00 UTC in Dec EST) -> 0.0 hours
    fri_1600 = datetime(2026, 12, 11, 21, 0, tzinfo=timezone.utc)
    assert hours_until_friday_flat(fri_1600) == 0.0

    # Thursday 15:45 NY (20:45 UTC in Dec EST) -> 24.0 hours
    thu_1545 = datetime(2026, 12, 10, 20, 45, tzinfo=timezone.utc)
    assert abs(hours_until_friday_flat(thu_1545) - 24.0) < 1e-4

    # Monday 10:45 NY (15:45 UTC in Dec EST) -> 101.0 hours (4d * 24 + 5)
    mon_1045 = datetime(2026, 12, 14, 15, 45, tzinfo=timezone.utc)
    assert abs(hours_until_friday_flat(mon_1045) - 101.0) < 1e-4


def test_evaluate_live_position_all_active_magics():
    now_utc = datetime(2026, 12, 14, 16, 0, tzinfo=timezone.utc)
    # Test every active engine magic (Long and Short styles)
    cases = [
        (777880, "AUDJPY", 1, 104.60, 104.50, 105.04, 0.0, 0.18, None, 0.44),
        (777490, "GBPJPY", 0, 208.00, 208.40, 207.10, 209.10, 0.40, None, 0.90),
        (777870, "AUDJPY", 0, 104.00, 104.12, 103.70, 104.20, 0.20, None, 0.30),
        (777875, "CHFJPY", 0, 188.00, 189.20, 185.00, 0.0, None, 1.00, 3.00),
        (777885, "EURJPY", 1, 174.00, 173.92, 174.40, 0.0, None, 1.00, 0.40),
        (777890, "GLD", 0, 340.00, 343.00, 304.00, 0.0, None, 9.00, 36.00),
        (777899, "BOXX", 0, 119.42, 119.43, 0.0, 0.0, None, None, None),
    ]
    for magic, sym, p_type, op, cur, sl, tp, a1, ad, risk0 in cases:
        pos = SimpleNamespace(
            magic=magic,
            symbol=sym,
            type=p_type,
            price_open=op,
            price_current=cur,
            sl=sl,
            tp=tp,
            volume=1.0,
        )
        out = evaluate_live_position_probability(
            pos,
            now_utc=now_utc,
            atr_1h=a1,
            atr_d1=ad,
            entry_risk_price=risk0,
            elapsed_sec=7200.0,
        )
        assert out["mode"] == "DISPLAY_ONLY"
        assert 0.0 <= out["p_win_live_pct"] <= 100.0
        assert 0.0 < out["entry_prior_win_pct"] <= 100.0
        assert isinstance(out["health_tag"], str)
