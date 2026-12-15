r"""
Known-Answer Unit Tests for USD Mean-Reversion Simulator & Statistical/MC Suite
===============================================================================
Verifies:
  1. Worst-case SL-before-TP intrabar tie-break & gap-through SL fills.
  2. Exact MT5 3x Wednesday 21:00 UTC swap math & 1x Mon/Tue/Thu + USDCAD CAD->USD conversion.
  3. Zero-swap `intraday_flat_utc=20` flattening before 21:00 UTC rollover.
  4. Zero Breakeven (BE) on multi-tier 1R/2R/3R TPs + Chandelier runner trail.
  5. Global Sunday Blackout (< Mon 00:00 UTC) & Mon-Thu 21:00-22:00 UTC rollover block.
  6. Mandatory Friday 15:45 America/New_York auto-liquidation (H1 fri_1545_ref + M15) with 0 weekend crossings.
  7. Shared $100k multi-pair portfolio Net-USD Exposure Cap (<= 2 same-side USD legs),
     exact equity reconciliation (< 1e-5), Pre/Post-2020 split, and M5 sub-bar parity (>= 95%).
  8. Exact Bailey & Lopez de Prado (2014) DSR monotonicity in `n_trials`.
  9. Circular block bootstrap determinism, Trade MC (bootstrap + permutation),
     circular-shift permutation test, and thread-safe JSONL trial logging (`allow_nan=False`).

Run:
    python research/usd_mean_reversion/test_sim_and_mc.py
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from usd_sim_core import (  # noqa: E402
    CONTRACT_SIZE,
    NY_TZ,
    PAIR_SPECS,
    PT,
    simulate_fx_pair,
    simulate_usd_portfolio,
    verify_trades_on_sub_bars,
)
from usd_stats_mc import (  # noqa: E402
    circular_block_bootstrap,
    circular_shift_permutation_test,
    count_trial_records,
    deflated_sharpe_ratio,
    log_trial_record,
    read_trial_records,
    trade_monte_carlo,
)


def _make_utc_bars(
    utc_timestamps: Sequence[str],
    ohlc: Sequence[Tuple[float, float, float, float]],
    atr_val: float = 0.0010,
) -> pd.DataFrame:
    ts = [pd.Timestamp(s, tz="UTC") for s in utc_timestamps]
    return pd.DataFrame({
        "time": ts,
        "open": [float(x[0]) for x in ohlc],
        "high": [float(x[1]) for x in ohlc],
        "low": [float(x[2]) for x in ohlc],
        "close": [float(x[3]) for x in ohlc],
        "atr14": [float(atr_val)] * len(ohlc),
    })


def _make_ny_bars(
    ny_timestamps: Sequence[str],
    ohlc: Sequence[Tuple[float, float, float, float]],
    atr_val: float = 0.0010,
) -> pd.DataFrame:
    ts = [pd.Timestamp(s, tz=NY_TZ).tz_convert("UTC") for s in ny_timestamps]
    return pd.DataFrame({
        "time": ts,
        "open": [float(x[0]) for x in ohlc],
        "high": [float(x[1]) for x in ohlc],
        "low": [float(x[2]) for x in ohlc],
        "close": [float(x[3]) for x in ohlc],
        "atr14": [float(atr_val)] * len(ohlc),
    })


# ---------------------------------------------------------------------------
# Test 1: SL-before-TP tie-break & gap-through SL
# ---------------------------------------------------------------------------

def test_sl_before_tp_and_gap() -> None:
    # Tuesday 2023-05-09 UTC: ATR = 0.0010, sl_atr_mult = 2.0 -> SL dist = 0.0020 (20 pips)
    df = _make_utc_bars(
        [
            "2023-05-09 09:00",
            "2023-05-09 10:00",
            "2023-05-09 11:00",
            "2023-05-09 12:00",
            "2023-05-09 13:00",
            "2023-05-09 14:00",
            "2023-05-09 15:00",
        ],
        [
            (1.1000, 1.1002, 1.0998, 1.1000),  # t=0 BUY signal
            (1.1000, 1.1070, 1.0970, 1.1060),  # t=1 touches BOTH SL (1.0980) and TP3 (1.1060) -> MUST fill SL!
            (1.1000, 1.1002, 1.0998, 1.1000),  # t=2 SELL signal
            (1.1000, 1.1030, 1.0930, 1.0940),  # t=3 touches BOTH SL (1.1020) and TP3 (1.0940) -> MUST fill SL!
            (1.1000, 1.1002, 1.0998, 1.1000),  # t=4 BUY signal for gap-SL test
            (1.1000, 1.1005, 1.0995, 1.1000),  # t=5 enter BUY at 1.1000 (SL=1.0980)
            (1.0940, 1.0950, 1.0935, 1.0945),  # t=6 gaps DOWN at open to 1.0940 (< SL 1.0980) -> -3.0R!
        ],
        atr_val=0.0010,
    )
    sigs = np.array([1, 0, -1, 0, 1, 0, 0], dtype=np.int8)
    res = simulate_fx_pair(
        df, sigs, "EURUSD",
        sl_atr_mult=2.0,
        tp_tiers=[(1.0, 0.34), (2.0, 0.33), (3.0, 0.33)],
        cost_mult=0.0,
        swap_mult=0.0,
        fri_1545_ref=None,
    )
    tdf = res["trades_df"]
    assert len(tdf) == 3, f"Expected 3 trades, got {len(tdf)}"
    assert tdf.iloc[0]["exit_reason"] == "SL" and not tdf.iloc[0]["tp1_hit"]
    assert abs(tdf.iloc[0]["r_mult"] + 1.0) < 1e-8
    assert tdf.iloc[1]["exit_reason"] == "SL" and not tdf.iloc[1]["tp1_hit"]
    assert abs(tdf.iloc[1]["r_mult"] + 1.0) < 1e-8
    assert tdf.iloc[2]["exit_reason"] == "SL_GAP"
    assert abs(tdf.iloc[2]["avg_exit_px"] - 1.0940) < 1e-8
    assert abs(tdf.iloc[2]["r_mult"] + 3.0) < 1e-8
    assert res["reconcile_diff"] < 1e-8
    print("  [PASS] (1) SL-before-TP tie-break (BUY & SELL) & gap-through SL fills")


# ---------------------------------------------------------------------------
# Test 2: Exact 3x Wednesday 21:00 UTC Swap Math & 1x Mon/Tue/Thu + USDCAD
# ---------------------------------------------------------------------------

def test_exact_3x_wednesday_swap() -> None:
    # Wednesday 2023-05-10 19:00 UTC -> Thursday 2023-05-11 02:00 UTC (crosses Wed 21:00 UTC once -> 3x!)
    # AUDUSD: swap_long_pts = +6.3, swap_short_pts = -14.8, pt = 1e-5
    # With risk_pct=0.0075 on $100k ($750 risk) and sl_dist = 0.0025 -> units = 300,000 (3.00 lots)
    # Wed 3x Long swap = 300,000 * (6.3 * 1e-5) * 3 = +$56.70
    # Wed 3x Short swap = 300,000 * (-14.8 * 1e-5) * 3 = -$133.20
    df_wed = _make_utc_bars(
        [
            "2023-05-10 19:00",  # Wed 19:00 signal
            "2023-05-10 20:00",  # Wed 20:00 enter at 0.6700
            "2023-05-10 21:00",  # Wed 21:00 rollover -> 3x swap!
            "2023-05-10 22:00",  # Wed 22:00 exit signal
            "2023-05-10 23:00",  # Wed 23:00 flat at 0.6700 (zero price PnL -> net_pnl == swap_usd!)
        ],
        [(0.6700, 0.6705, 0.6695, 0.6700)] * 5,
        atr_val=0.00125,
    )
    sigs = np.array([1, 0, 0, 0, 0], dtype=np.int8)
    ex_sigs = np.array([0, 0, 0, 1, 0], dtype=np.int8)

    res_long = simulate_fx_pair(
        df_wed, sigs, "AUDUSD",
        sl_atr_mult=2.0,  # sl_dist = 0.0025
        tp_tiers=[(5.0, 1.0)],
        exit_signals=ex_sigs,
        risk_pct=0.0075,
        cost_mult=0.0,
        swap_mult=1.0,
        fri_1545_ref=None,
    )
    row_l = res_long["trades_df"].iloc[0]
    assert int(row_l["total_units"]) == 300000
    assert int(row_l["roll_nights"]) == 3
    assert abs(row_l["swap_usd"] - 56.70) < 1e-8, f"Expected +56.70, got {row_l['swap_usd']}"
    assert abs(row_l["net_pnl"] - 56.70) < 1e-8
    assert res_long["reconcile_diff"] < 1e-8

    res_short = simulate_fx_pair(
        df_wed, -sigs, "AUDUSD",
        sl_atr_mult=2.0,
        tp_tiers=[(5.0, 1.0)],
        exit_signals=ex_sigs,
        risk_pct=0.0075,
        cost_mult=0.0,
        swap_mult=1.0,
        fri_1545_ref=None,
    )
    row_s = res_short["trades_df"].iloc[0]
    assert int(row_s["roll_nights"]) == 3
    assert abs(row_s["swap_usd"] - (-133.20)) < 1e-8, f"Expected -133.20, got {row_s['swap_usd']}"
    assert res_short["reconcile_diff"] < 1e-8

    # Tuesday -> Wednesday -> Thursday (1x Tue + 3x Wed = 4 nights total) on USDCAD
    # USDCAD Long: swap_long_pts = -0.8, price = 1.3500
    df_tue_thu = _make_utc_bars(
        [
            "2023-05-09 19:00",  # Tue 19:00 signal
            "2023-05-09 20:00",  # Tue 20:00 enter
            "2023-05-09 21:00",  # Tue 21:00 rollover (+1x)
            "2023-05-10 21:00",  # Wed 21:00 rollover (+3x)
            "2023-05-11 08:00",  # Thu 08:00 exit
        ],
        [(1.3500, 1.3505, 1.3495, 1.3500)] * 5,
        atr_val=0.0010,
    )
    res_uc = simulate_fx_pair(
        df_tue_thu, np.array([1, 0, 0, 0, 0], dtype=np.int8), "USDCAD",
        sl_atr_mult=2.0,
        tp_tiers=[(5.0, 1.0)],
        risk_pct=0.0075,
        cost_mult=0.0,
        swap_mult=1.0,
        fri_1545_ref=None,
    )
    row_uc = res_uc["trades_df"].iloc[0]
    exp_uc_swap = float(row_uc["total_units"]) * (-0.8 * PT) * 4.0 / 1.3500
    assert int(row_uc["roll_nights"]) == 4
    assert abs(row_uc["swap_usd"] - exp_uc_swap) < 1e-8
    assert res_uc["reconcile_diff"] < 1e-8
    print("  [PASS] (2) Exact 3x Wednesday 21:00 UTC swap & 1x Mon/Tue/Thu + USDCAD CAD->USD conversion")


# ---------------------------------------------------------------------------
# Test 3: Zero-Swap `intraday_flat_utc=20`
# ---------------------------------------------------------------------------

def test_zero_swap_intraday_flat_utc_20() -> None:
    df = _make_utc_bars(
        [
            "2023-05-10 09:00",  # Wed 09:00 BUY signal
            "2023-05-10 10:00",  # Wed 10:00 enter at 0.6700
            "2023-05-10 19:00",  # Wed 19:00 hold (also test signal at 19:00 -> 20:00 entry MUST be blocked!)
            "2023-05-10 20:00",  # Wed 20:00 open -> INTRA_UTC closes before 21:00 rollover!
            "2023-05-10 21:00",  # Wed 21:00 rollover
            "2023-05-10 22:00",
        ],
        [(0.6700, 0.6705, 0.6695, 0.6700)] * 6,
        atr_val=0.0010,
    )
    res = simulate_fx_pair(
        df, np.array([1, 0, 1, 0, 0, 0], dtype=np.int8), "AUDUSD",
        sl_atr_mult=2.0,
        tp_tiers=[(5.0, 1.0)],
        intraday_flat_utc=20,
        cost_mult=1.0,
        swap_mult=1.0,
        fri_1545_ref=None,
    )
    tdf = res["trades_df"]
    assert len(tdf) == 1, f"Expected 1 trade (20:00 UTC entry blocked), got {len(tdf)}"
    r0 = tdf.iloc[0]
    assert r0["exit_reason"] == "INTRA_UTC"
    assert float(r0["swap_usd"]) == 0.0
    assert int(r0["roll_nights"]) == 0
    assert res["reconcile_diff"] < 1e-8
    print("  [PASS] (3) Zero-swap intraday_flat_utc=20 flattens before 21:00 UTC rollover")


# ---------------------------------------------------------------------------
# Test 4: Zero Breakeven + Multi-Tier 1R/2R/3R + Chandelier Runner
# ---------------------------------------------------------------------------

def test_zero_breakeven_and_tiers_and_trail() -> None:
    # EURUSD BUY at 1.1000, ATR=0.0010, sl_atr_mult=2.0 -> sl_dist=0.0020 (SL=1.0980)
    # TP1=1.1020 (+1R), TP2=1.1040 (+2R), TP3=1.1060 (+3R)
    # Bar 3 drops through 1.1000 entry to 1.0985 -> MUST survive (Zero Breakeven!)
    # Bar 4 hits original SL=1.0980.
    df = _make_utc_bars(
        [
            "2023-05-08 09:00",
            "2023-05-08 10:00",
            "2023-05-08 11:00",
            "2023-05-08 12:00",
            "2023-05-08 13:00",
        ],
        [
            (1.1000, 1.1004, 1.0996, 1.1000),  # signal
            (1.1000, 1.1025, 1.0995, 1.1020),  # enter 1.1000, hit TP1 (1.1020)
            (1.1020, 1.1045, 1.1015, 1.1040),  # hit TP2 (1.1040), miss TP3 (1.1060)
            (1.1040, 1.1042, 1.0985, 1.0990),  # drops THROUGH entry 1.1000 to 1.0985! Must NOT stop!
            (1.0990, 1.0995, 1.0975, 1.0980),  # stops remaining Tier 3 at original SL = 1.0980
        ],
        atr_val=0.0010,
    )
    res = simulate_fx_pair(
        df, np.array([1, 0, 0, 0, 0], dtype=np.int8), "EURUSD",
        sl_atr_mult=2.0,
        tp_tiers=[(1.0, 0.34), (2.0, 0.33), (3.0, 0.33)],
        trail_mult=None,
        risk_pct=0.01,
        cost_mult=0.0,
        swap_mult=0.0,
        fri_1545_ref=None,
    )
    row = res["trades_df"].iloc[0]
    assert row["exit_reason"] == "TP1+TP2+SL", f"Got {row['exit_reason']}"
    assert abs(row["sl_px"] - 1.0980) < 1e-9 and abs(row["final_sl_px"] - 1.0980) < 1e-9
    assert int(row["hold_bars"]) == 4
    assert res["reconcile_diff"] < 1e-8

    # Chandelier runner test: [(1.0, 0.34), (2.0, 0.33), (None, 0.33)] + trail_mult=3.0
    df_r = _make_utc_bars(
        [
            "2023-05-08 09:00",
            "2023-05-08 10:00",
            "2023-05-08 11:00",
            "2023-05-08 12:00",
        ],
        [
            (1.1000, 1.1002, 1.0998, 1.1000),  # signal
            (1.1000, 1.1025, 1.0995, 1.1022),  # TP1 hit; best=1.1025, EOB trail=1.0995
            (1.1022, 1.1090, 1.1010, 1.1085),  # TP2 hit; best=1.1090, EOB trail=1.1060
            (1.1080, 1.1082, 1.1055, 1.1058),  # stops runner at 1.1060 (TRAIL)
        ],
        atr_val=0.0010,
    )
    res_r = simulate_fx_pair(
        df_r, np.array([1, 0, 0, 0], dtype=np.int8), "EURUSD",
        sl_atr_mult=2.0,
        tp_tiers=[(1.0, 0.34), (2.0, 0.33), (None, 0.33)],
        trail_mult=3.0,
        cost_mult=0.0,
        swap_mult=0.0,
        fri_1545_ref=None,
    )
    rr = res_r["trades_df"].iloc[0]
    assert rr["exit_reason"] == "TP1+TP2+TRAIL", f"Got {rr['exit_reason']}"
    assert abs(rr["final_sl_px"] - 1.1060) < 1e-8
    assert res_r["reconcile_diff"] < 1e-8
    print("  [PASS] (4) Zero Breakeven on 1R/2R/3R TPs & Chandelier runner trail")


# ---------------------------------------------------------------------------
# Test 5: Sunday Blackout & Mon-Thu 21:00-22:00 UTC Rollover Block
# ---------------------------------------------------------------------------

def test_sunday_and_rollover_blackouts() -> None:
    df = _make_utc_bars(
        [
            "2023-05-07 21:00",  # Sun 21:00 signal -> tries Mon? Wait: Sun 22:00 open is Sun!
            "2023-05-07 22:00",  # Sun 22:00 UTC open -> BLOCKED (Sunday blackout!)
            "2023-05-07 23:00",  # Sun 23:00 UTC open -> BLOCKED (Sunday blackout!)
            "2023-05-08 20:00",  # Mon 20:00 signal -> tries Mon 21:00 open!
            "2023-05-08 21:00",  # Mon 21:00 UTC open -> BLOCKED (21:00-22:00 rollover block!)
            "2023-05-08 22:00",  # Mon 22:00 signal -> enters Tue 00:00 or Mon 23:00
            "2023-05-08 23:00",  # Mon 23:00 UTC open -> ALLOWED!
            "2023-05-09 00:00",
        ],
        [(1.1000, 1.1005, 1.0995, 1.1000)] * 8,
        atr_val=0.0010,
    )
    # Signals on bars 0, 1, 3 (all blocked at t+1 open!), and bar 5 (allowed at bar 6 = 23:00 UTC!)
    sigs = np.array([1, 1, 0, 1, 0, 1, 0, 0], dtype=np.int8)
    res = simulate_fx_pair(
        df, sigs, "EURUSD",
        sl_atr_mult=2.0,
        tp_tiers=[(2.0, 1.0)],
        cost_mult=1.0,
        fri_1545_ref=None,
    )
    tdf = res["trades_df"]
    assert len(tdf) == 1, f"Expected exactly 1 allowed trade at 23:00 UTC, got {len(tdf)}"
    assert pd.Timestamp(tdf.iloc[0]["entry_time"]) == pd.Timestamp("2023-05-08 23:00", tz="UTC")
    print("  [PASS] (5) Global Sunday blackout (< Mon 00:00 UTC) & Mon-Thu 21:00-22:00 UTC rollover block")


# ---------------------------------------------------------------------------
# Test 6: Friday 15:45 NY Auto-Liquidation (H1 ref + M15) & 0 Weekend Crossings
# ---------------------------------------------------------------------------

def test_friday_1545_ny_auto_flat() -> None:
    # H1 Friday test with exact fri_1545_ref = 1.1035 (distinct from H1 close 1.1010 and high 1.1050)
    df_h1 = _make_ny_bars(
        [
            "2023-05-05 12:00",  # Fri signal
            "2023-05-05 13:00",  # Fri enter at 1.1000
            "2023-05-05 14:00",  # Fri hold
            "2023-05-05 15:00",  # Fri 15:00 NY -> liquidate at fri_1545_ref=1.1035 (NOT TP=1.1040!)
            "2023-05-08 09:00",  # Next Monday
        ],
        [
            (1.1000, 1.1004, 1.0996, 1.1000),
            (1.1000, 1.1012, 1.0995, 1.1010),
            (1.1010, 1.1022, 1.1008, 1.1018),
            (1.1018, 1.1050, 1.1005, 1.1010),
            (1.1010, 1.1015, 1.1005, 1.1010),
        ],
        atr_val=0.0010,
    )
    res_h1 = simulate_fx_pair(
        df_h1, np.array([1, 0, 0, 0, 0], dtype=np.int8), "EURUSD",
        sl_atr_mult=2.0,
        tp_tiers=[(2.0, 1.0)],
        cost_mult=0.0,
        fri_1545_ref={"EURUSD": {"2023-05-05": 1.1035}},
        timeframe="H1",
    )
    t_h1 = res_h1["trades_df"]
    assert len(t_h1) == 1
    assert t_h1.iloc[0]["exit_reason"] == "FRI_1545"
    assert abs(t_h1.iloc[0]["avg_exit_px"] - 1.1035) < 1e-8
    assert res_h1["weekend_crossings"] == 0

    # M15 Friday 15:45 NY bar open liquidation
    df_m15 = _make_ny_bars(
        [
            "2023-05-05 15:00",
            "2023-05-05 15:15",
            "2023-05-05 15:30",
            "2023-05-05 15:45",
        ],
        [
            (1.1000, 1.1002, 1.0998, 1.1000),
            (1.1000, 1.1008, 1.0998, 1.1005),
            (1.1005, 1.1012, 1.1004, 1.1011),
            (1.1024, 1.1050, 1.1020, 1.1040),  # 15:45 open=1.1024 -> liquidates at 1.1024!
        ],
        atr_val=0.0010,
    )
    res_m15 = simulate_fx_pair(
        df_m15, np.array([1, 0, 1, 0], dtype=np.int8), "EURUSD",
        sl_atr_mult=2.0,
        tp_tiers=[(2.0, 1.0)],
        cost_mult=0.0,
        timeframe="M15",
    )
    t_m15 = res_m15["trades_df"]
    assert len(t_m15) == 1
    assert t_m15.iloc[0]["exit_reason"] == "FRI_1545"
    assert abs(t_m15.iloc[0]["avg_exit_px"] - 1.1024) < 1e-8
    assert res_m15["weekend_crossings"] == 0
    print("  [PASS] (6) Friday 15:45 NY auto-liquidation (H1 fri_1545_ref + M15) with 0 weekend crossings")


# ---------------------------------------------------------------------------
# Test 7: Portfolio Net-USD Cap <= 2, Reconciliation < 1e-5, Pre/Post-2020, M5 Parity
# ---------------------------------------------------------------------------

def test_portfolio_usd_cap_reconcile_split_and_m5_parity() -> None:
    # Span across 2020-05-01 split: Pre-2020 trade (2020-04-28) & Post-2020 trade (2020-05-05)
    ts_list = [
        "2020-04-28 09:00",  # Pre-2020 signal
        "2020-04-28 10:00",  # Enter all eligible
        "2020-04-28 11:00",  # Hold / TP1
        "2020-04-28 12:00",  # Exit TP
        "2020-05-05 09:00",  # Post-2020 signal
        "2020-05-05 10:00",  # Enter
        "2020-05-05 11:00",  # Exit TP
        "2020-05-05 12:00",
    ]
    df_eu = _make_utc_bars(
        ts_list,
        [
            (1.1000, 1.1002, 1.0998, 1.1000),
            (1.1000, 1.1012, 1.0996, 1.1010),
            (1.1010, 1.1030, 1.1008, 1.1025),
            (1.1025, 1.1045, 1.1020, 1.1040),
            (1.1000, 1.1002, 1.0998, 1.1000),
            (1.1000, 1.1045, 1.0996, 1.1040),
            (1.1040, 1.1045, 1.1035, 1.1040),
            (1.1040, 1.1042, 1.1038, 1.1040),
        ],
        atr_val=0.0010,
    )
    df_gu = _make_utc_bars(
        ts_list,
        [
            (1.2500, 1.2502, 1.2498, 1.2500),
            (1.2500, 1.2512, 1.2496, 1.2510),
            (1.2510, 1.2530, 1.2508, 1.2525),
            (1.2525, 1.2545, 1.2520, 1.2540),
            (1.2500, 1.2502, 1.2498, 1.2500),
            (1.2500, 1.2545, 1.2496, 1.2540),
            (1.2540, 1.2545, 1.2535, 1.2540),
            (1.2540, 1.2542, 1.2538, 1.2540),
        ],
        atr_val=0.0010,
    )
    df_au = _make_utc_bars(
        ts_list,
        [
            (0.6500, 0.6502, 0.6498, 0.6500),
            (0.6500, 0.6512, 0.6496, 0.6510),
            (0.6510, 0.6530, 0.6508, 0.6525),
            (0.6525, 0.6545, 0.6520, 0.6540),
            (0.6500, 0.6502, 0.6498, 0.6500),
            (0.6500, 0.6545, 0.6496, 0.6540),
            (0.6540, 0.6545, 0.6535, 0.6540),
            (0.6540, 0.6542, 0.6538, 0.6540),
        ],
        atr_val=0.0010,
    )
    df_uc = _make_utc_bars(
        ts_list,
        [
            (1.4000, 1.4002, 1.3998, 1.4000),
            (1.4000, 1.4025, 1.3996, 1.4020),  # hits TP1, stays open for Step 4 check!
            (1.4020, 1.4045, 1.4018, 1.4040),  # hits TP2 on bar 2
            (1.4040, 1.4042, 1.4038, 1.4040),
            (1.4000, 1.4002, 1.3998, 1.4000),
            (1.4000, 1.4045, 1.3996, 1.4040),
            (1.4040, 1.4045, 1.4035, 1.4040),
            (1.4040, 1.4042, 1.4038, 1.4040),
        ],
        atr_val=0.0010,
    )

    # On Pre-2020 bar 0: EURUSD=+1 (Short USD), GBPUSD=+1 (Short USD), AUDUSD=+1 (Short USD) -> 3rd MUST be blocked!
    # Meanwhile USDCAD=+1 (Long USD) -> opposite side USD -> MUST BE ALLOWED!
    # On Post-2020 bar 4: EURUSD=+1, GBPUSD=+1, AUDUSD=+1, USDCAD=-1 (Short USD) -> max 2 Short USD legs!
    sigs = {
        "EURUSD": np.array([1, 0, 0, 0, 1, 0, 0, 0], dtype=np.int8),
        "GBPUSD": np.array([1, 0, 0, 0, 1, 0, 0, 0], dtype=np.int8),
        "AUDUSD": np.array([1, 0, 0, 0, 1, 0, 0, 0], dtype=np.int8),
        "USDCAD": np.array([1, 0, 0, 0, -1, 0, 0, 0], dtype=np.int8),
    }
    res_pf = simulate_usd_portfolio(
        {"EURUSD": df_eu, "GBPUSD": df_gu, "AUDUSD": df_au, "USDCAD": df_uc},
        sigs,
        sl_atr_mult=2.0,
        tp_tiers=[(1.0, 0.5), (2.0, 0.5)],
        risk_pct=0.0075,
        max_same_side_usd_legs=2,
        init_equity=100000.0,
        cost_mult=1.0,
        swap_mult=1.0,
        fri_1545_ref=None,
        timeframe="H1",
    )
    assert res_pf["max_short_usd_legs"] == 2, f"Expected max 2 Short USD legs, got {res_pf['max_short_usd_legs']}"
    assert res_pf["max_long_usd_legs"] == 1
    assert res_pf["blocked_usd_cap_entries"] == 3, f"Expected 3 blocked Short-USD entries (1 pre + 2 post), got {res_pf['blocked_usd_cap_entries']}"
    assert res_pf["reconcile_diff"] < 1e-5, f"Reconcile diff too high: {res_pf['reconcile_diff']}"
    assert res_pf["weekend_crossings"] == 0
    assert res_pf["metrics"]["pre_2020"]["trades"] == 3  # EU + GU + UC
    assert res_pf["metrics"]["post_2020"]["trades"] == 2  # EU + GU

    # Build M5 sub-bars from the exact H1 bars and verify >= 95% (here 100%) parity!
    def _expand_h1_to_m5(df_h1: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for r in df_h1.itertuples():
            t0 = pd.Timestamp(r.time)
            for m in range(0, 60, 5):
                # First M5 bar opens at H1 open, last M5 bar reaches H1 high/low/close cleanly
                if m == 0:
                    o5, h5, l5, c5 = r.open, max(r.open, (r.open + r.high) * 0.5), min(r.open, (r.open + r.low) * 0.5), (r.open + r.close) * 0.5
                elif m == 30:
                    o5, h5, l5, c5 = (r.open + r.close) * 0.5, r.high, r.low, r.close
                else:
                    o5, h5, l5, c5 = r.close, r.close, r.close, r.close
                rows.append((t0 + pd.Timedelta(minutes=m), o5, h5, l5, c5))
        return pd.DataFrame(rows, columns=["time", "open", "high", "low", "close"])

    sub_dfs = {
        "EURUSD": _expand_h1_to_m5(df_eu),
        "GBPUSD": _expand_h1_to_m5(df_gu),
        "AUDUSD": _expand_h1_to_m5(df_au),
        "USDCAD": _expand_h1_to_m5(df_uc),
    }
    ver = verify_trades_on_sub_bars(res_pf["trades_df"], sub_dfs, cost_mult=1.0, swap_mult=1.0)
    assert ver["summary"]["covered_trades"] == len(res_pf["trades_df"])
    assert ver["pct_trade_agreement"] >= 95.0, f"M5 parity < 95%: {ver['pct_trade_agreement']}"
    print(f"  [PASS] (7) Portfolio Net-USD cap <= 2, reconcile={res_pf['reconcile_diff']:.2e}, Pre/Post-2020 split, M5 parity={ver['pct_trade_agreement']:.1f}%")


# ---------------------------------------------------------------------------
# Test 8: DSR Monotonicity in n_trials
# ---------------------------------------------------------------------------

def test_dsr_monotonicity() -> None:
    rng = np.random.default_rng(123)
    # 1000 daily returns with positive drift (~Sharpe 1.2 annualized)
    daily_rets = rng.normal(loc=0.00075, scale=0.010, size=1000)

    trial_grid = [1, 10, 100, 1000, 10000]
    dsrs = [deflated_sharpe_ratio(daily_rets, n_trials=n)["dsr"] for n in trial_grid]
    for i in range(len(dsrs) - 1):
        assert dsrs[i] > dsrs[i + 1], f"DSR not strictly decreasing: n={trial_grid[i]}->{dsrs[i]} vs n={trial_grid[i+1]}->{dsrs[i+1]}"
    assert 0.0 < dsrs[-1] < dsrs[0] < 1.0
    # Verify PSR parity at n_trials=1
    r1 = deflated_sharpe_ratio(daily_rets, n_trials=1)
    assert abs(r1["dsr"] - r1["psr"]) < 1e-12
    print(f"  [PASS] (8) DSR strictly monotonic in n_trials: {[round(x, 4) for x in dsrs]}")


# ---------------------------------------------------------------------------
# Test 9: Bootstrap Determinism, Trade MC, Circular-Shift Perm, Safe JSONL
# ---------------------------------------------------------------------------

def test_bootstrap_mc_perm_and_jsonl() -> None:
    rng = np.random.default_rng(7)
    daily_rets = rng.normal(loc=0.0005, scale=0.008, size=600)

    b1 = circular_block_bootstrap(daily_rets, n_boot=500, block_len=20, seed=42)
    b2 = circular_block_bootstrap(daily_rets, n_boot=500, block_len=20, seed=42)
    assert b1 == b2, "circular_block_bootstrap must be strictly deterministic for fixed seed!"
    assert b1["sharpe_p05"] < b1["sharpe_p50"] < b1["sharpe_p95"]
    assert 0.0 <= b1["p_sharpe_le_0"] <= 1.0

    r_mults = np.array([1.5, -1.0, 2.0, -1.0, 0.8, 1.2, -1.0, 2.5, -1.0, 1.0] * 10, dtype=np.float64)
    mc1 = trade_monte_carlo(r_mults, risk_pct=0.0075, n_sims=1000, seed=42)
    mc2 = trade_monte_carlo(r_mults, risk_pct=0.0075, n_sims=1000, seed=42)
    assert mc1 == mc2, "trade_monte_carlo must be strictly deterministic!"
    assert abs(mc1["permutation"]["net_r"] - mc1["obs_net_r"]) < 1e-8
    assert mc1["bootstrap"]["max_dd_pct_p99"] >= mc1["bootstrap"]["max_dd_pct_p95"] >= mc1["bootstrap"]["max_dd_pct_p50"]
    assert mc1["bootstrap"]["net_r_p025"] < mc1["bootstrap"]["net_r_p50"] < mc1["bootstrap"]["net_r_p975"]

    # Circular-shift permutation test on a trending synthetic series where aligned signal has edge
    n_bars = 240
    times = [pd.Timestamp("2023-05-01 00:00", tz="UTC") + pd.Timedelta(hours=i) for i in range(n_bars)]
    # Create alternating 10-bar up/down waves (avoiding weekends by wrapping inside Mon-Fri? Simple sim_fn is fine)
    prices = 1.1000 + 0.0010 * np.sin(np.arange(n_bars) * (2.0 * np.pi / 24.0))
    df_p = pd.DataFrame({"time": times, "close": prices})
    # Signal buys before upward slope and sells before downward slope
    sig_p = np.where(np.cos(np.arange(n_bars) * (2.0 * np.pi / 24.0)) > 0, 1, -1).astype(np.int8)

    def _fast_wave_sim(df_in: pd.DataFrame, s_in: np.ndarray) -> float:
        rets = np.diff(df_in["close"].to_numpy()) * s_in[:-1]
        sd = float(np.std(rets, ddof=1))
        return float((np.mean(rets) / sd) * math.sqrt(252.0 * 24.0)) if sd > 1e-12 else 0.0

    perm_res = circular_shift_permutation_test(df_p, sig_p, _fast_wave_sim, n_perm=200, seed=42, min_shift=4)
    assert perm_res["obs_sharpe"] > 1.0
    assert 0.0 <= perm_res["p_val"] <= 0.15, f"Expected low p-val on aligned wave, got {perm_res['p_val']}"

    # Thread-safe JSONL logging + allow_nan=False enforcement
    with tempfile.TemporaryDirectory() as tmpd:
        jpath = Path(tmpd) / "trials.jsonl"
        try:
            log_trial_record(jpath, {"trial": 0, "sharpe": float("nan")})
            raise AssertionError("Expected ValueError on NaN with allow_nan=False")
        except ValueError:
            pass

        def _worker(idx: int) -> None:
            log_trial_record(jpath, {"trial": idx, "sharpe": float(idx) * 0.1})

        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(_worker, range(40)))

        recs = read_trial_records(jpath)
        assert len(recs) == 40 and count_trial_records(jpath) == 40
        assert {r["trial"] for r in recs} == set(range(40))

    print("  [PASS] (9) Block-bootstrap determinism, Trade MC, Circular-Shift Perm, & Safe JSONL logger")


def main() -> None:
    print("=" * 80)
    print("USD MEAN-REVERSION SIM CORE & STATS/MC -- UNIT TEST SUITE")
    print("=" * 80)
    test_sl_before_tp_and_gap()
    test_exact_3x_wednesday_swap()
    test_zero_swap_intraday_flat_utc_20()
    test_zero_breakeven_and_tiers_and_trail()
    test_sunday_and_rollover_blackouts()
    test_friday_1545_ny_auto_flat()
    test_portfolio_usd_cap_reconcile_split_and_m5_parity()
    test_dsr_monotonicity()
    test_bootstrap_mc_perm_and_jsonl()
    print("=" * 80)
    print("ALL UNIT TESTS PASSED (9/9) -- ZERO BREAKEVEN, RECONCILE < 1e-5, 0 WKND CROSSINGS")
    print("=" * 80)


if __name__ == "__main__":
    main()
