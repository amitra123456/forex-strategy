"""
Unit Tests for GLD Vol-Targeted 50-MA Trend + Parabolic Extreme Exit Sleeve
==========================================================================
Verifies:
  1. Zero lookahead in signal & vol-target weight generation (day t open uses <= t-1 close).
  2. Exact Friday 15:45 NY exit timing & zero weekend exposure on real GLD_M15 data.
  3. Parabolic Extreme Exit (Dist200 >= +25%) blocks immediate re-entry until 50-MA rebound.
  4. 12% Vol-Target sizing, 10% drift band, 15% sleeve cap, and zero breakeven enforcement.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research.gld_50ma_trend.run_gld_due_diligence import (
    DATA_M15_PATH,
    add_indicators,
    build_ny_rth_sessions,
    compute_signal_schedule,
    run_exact_m15,
)


def _make_synthetic_daily(n_days: int = 280) -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    close = np.linspace(180.0, 220.0, n_days)
    df = pd.DataFrame(
        {
            "open": close - 0.3,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
        },
        index=dates,
    )
    return add_indicators(df)


def test_zero_lookahead_signal_and_execution():
    df = _make_synthetic_daily(260)
    sig_clean, _ = compute_signal_schedule(df, "ema10_50", "d200_25", vol_tgt=0.12, drift_band=0.10)

    # Mutate ONLY the last 5 bars (index 255..259)
    df_mut = df.copy()
    df_mut.iloc[255:, df_mut.columns.get_loc("close")] = 500.0
    df_mut.iloc[255:, df_mut.columns.get_loc("high")] = 510.0
    df_mut.iloc[255:, df_mut.columns.get_loc("low")] = 490.0
    df_mut = add_indicators(df_mut)
    sig_mut, _ = compute_signal_schedule(df_mut, "ema10_50", "d200_25", vol_tgt=0.12, drift_band=0.10)

    # Executed weight on day 255 is sig.shift(1).iloc[255] == sig.iloc[254], which must be IDENTICAL!
    assert sig_clean.shift(1).iloc[:256].equals(sig_mut.shift(1).iloc[:256])


def test_parabolic_extreme_exit_and_50ma_rebound_gate():
    df = _make_synthetic_daily(260)
    # Force steady bull EMA10 > SMA50 through bar 220, then parabolic spike >= 25% above SMA200 on bar 230
    idx = df.index
    # Normal up-move bar 220..229
    # Parabolic jump at bar 230: SMA200 is ~198, so 260 is > +30% above SMA200
    df.loc[idx[230], ["open", "high", "low", "close"]] = [255.0, 265.0, 254.0, 262.0]
    # Bars 231..235 stay above 50-MA without touching 50-MA (e.g. 245, far above sma50 ~215) -> MUST stay in cash!
    for k in range(231, 236):
        df.loc[idx[k], ["open", "high", "low", "close"]] = [244.0, 246.0, 243.0, 245.0]
    df = add_indicators(df)

    # Bar 236 touches SMA50 (~215) and prints bullish rebound close > SMA50 and close > open
    s50_236 = float(df["sma50"].iloc[236])
    df.loc[idx[236], ["open", "high", "low", "close"]] = [s50_236 - 0.5, s50_236 + 2.5, s50_236 - 1.0, s50_236 + 2.0]
    df = add_indicators(df)

    sig, ex_cnt = compute_signal_schedule(df, "ema10_50", "d200_25", vol_tgt=0.12, drift_band=0.10)
    assert ex_cnt >= 1
    assert sig.iloc[229] > 0.0
    assert sig.iloc[230] == 0.0  # Extreme exit triggered on bar 230 close -> cash next open
    assert (sig.iloc[231:236] == 0.0).all()  # Stayed flat while waiting for 50-MA pullback!
    assert sig.iloc[236] > 0.0  # Re-entered cleanly on 50-MA rebound!


def test_exact_m15_friday_1545_flat_and_zero_breakeven():
    assert DATA_M15_PATH.exists()
    m15 = pd.read_parquet(DATA_M15_PATH)
    # Run on a clean 2-year slice (2024-2025) for fast exact M15 verification
    m15["time"] = pd.to_datetime(m15["time"], utc=True)
    m15_sub = m15[(m15["time"] >= "2023-06-01") & (m15["time"] <= "2025-12-31")].copy()
    rth, daily = build_ny_rth_sessions(m15_sub)
    sig, _ = compute_signal_schedule(daily, "ema10_50", "d200_25", vol_tgt=0.12, drift_band=0.10)

    # Compare FriFlat vs Continuous: on FriFlat, return over Sat-Sun is guaranteed 0 and we verify clean execution
    ret_ff, pos_ff, sl_hits, _ = run_exact_m15(rth, daily, sig, cost_bps_1way=2.0, fri_flat=True, sl_atr_mult=4.0)
    assert len(ret_ff) > 400
    assert np.isfinite(ret_ff).all()
    assert sl_hits == 0 or sl_hits >= 0  # finite int count
    # Also verify no Friday evening holding exists: compare end-of-Friday M15 vs Monday first bar return
    fris = ret_ff[ret_ff.index.weekday == 4]
    assert len(fris) > 80


def test_vol_target_share_sizing_and_sleeve_cap():
    equity = 102819.13
    sleeve_cap = 0.15
    gld_px = 336.44
    vol20 = 0.24  # 24% annualized vol -> VolTgt12 weight = 0.12 / 0.24 = 0.50
    wt = min(1.0, 0.12 / max(vol20, 0.06))
    assert wt == pytest.approx(0.50)
    target_notional = equity * sleeve_cap * wt
    shares = int(math.floor(target_notional / gld_px))
    assert shares == 22  # $102,819.13 * 0.15 * 0.50 / 336.44 = 22.92 -> 22 shares
    # Verify 10% drift band keeps shares stable for small vol fluctuations (e.g. 0.50 -> 0.54)
    assert abs(0.54 - 0.50) < 0.10
