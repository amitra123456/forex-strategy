r"""
Round 2 — Stage 1B (STRICTLY IN-SAMPLE 2015-01-01 to 2022-12-31 ONLY; 2023-2026 & Unseen Assets NOT Loaded)
============================================================================================================
Tests 5 focused structural refinements around C5b (240h Breakout + 3.0x atr120 SL + 5.0x atr120 Trail)
under BOTH financing models (Real Policy-Rate Carry AND Flat -0.015R/night) and 1x/2x/3x cost:
  - C8 : C5b under harsh flat -0.015R/night financing (verifies edge is not a carry artifact)
  - C9 : C5b + 3-Horizon Trend (equal weight 20d + 60d + 120d z-score > 0.30, adding 6-month secular trend)
  - C10: C5b + Signed Currency Cap (|net_ccy| <= 2, max_open = 5)
  - C11: Dual-Speed Slow Ensemble: 0.50% risk on 120h (1-wk, 2.5x/4.5x atr120) + 0.50% risk on 240h (2-wk, 3.0x/5.0x atr120),
         capped at <= 1.0% combined risk per pair (diversifies breakout lookback timing without adding parameters)
  - C12: Slower 360h (3-week / 15-trading-day) Breakout + 3.0x atr120 SL / 5.0x Trail (checks plateau beyond 240h)
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.round2_stage1_is_improvements_2015_2022 import (
    UNIVERSE_8, load_strict_is_h1_panel, simulate_variant, summarize_is
)


def add_extra_channels(arr):
    for sym, sa in arr.items():
        h = pd.Series(sa["high"])
        l = pd.Series(sa["low"])
        sa["donch_hi_120"] = h.shift(1).rolling(120, min_periods=120).max().values
        sa["donch_lo_120"] = l.shift(1).rolling(120, min_periods=120).min().values
        sa["donch_hi_360"] = h.shift(1).rolling(360, min_periods=360).max().values
        sa["donch_lo_360"] = l.shift(1).rolling(360, min_periods=360).min().values


def simulate_with_120d_opt(arr, timeline, universe, cfg: dict, cost_mult: float = 1.0):
    if not cfg.get("use_3horizon_trend", False):
        return simulate_variant(arr, timeline, universe, cfg, cost_mult=cost_mult)
    # Temporarily blend mom_20d_z, mom_60d_z, mom_120d_z equally via overriding mom_20d_z/mom_60d_z in a shallow copy
    arr_mod = {}
    for sym, sa in arr.items():
        sc = dict(sa)
        m3 = (sa["mom_20d_z"] + sa["mom_60d_z"] + sa["mom_120d_z"]) / 3.0
        sc["mom_20d_z"] = m3
        sc["mom_60d_z"] = m3
        arr_mod[sym] = sc
    return simulate_variant(arr_mod, timeline, universe, cfg, cost_mult=cost_mult)


def pos_months_pct(eq_df, start_s="2015-01-01", end_s="2023-01-01"):
    sub = eq_df[(eq_df.index >= pd.Timestamp(start_s, tz="UTC")) & (eq_df.index < pd.Timestamp(end_s, tz="UTC"))]["eq_excess"]
    mo = sub.resample("ME").last().pct_change().dropna()
    return float((mo > 0).mean() * 100.0)


def main():
    arr, timeline = load_strict_is_h1_panel()
    add_extra_channels(arr)

    variants = [
        ("C0 : T12 Baseline (80h, atr20, Real Carry)",        dict(real_carry_swap=True)),
        ("C0f: T12 Baseline (80h, atr20, Flat -0.015R/n)",    dict(real_carry_swap=False)),
        ("C5b: 240h (3.0x SL / 5.0x Trail, atr120, Carry)",   dict(use_atr120=True, sleeves=[("S240", 240, 3.0, 5.0, 0.01)], real_carry_swap=True)),
        ("C8 : 240h (3.0x SL / 5.0x Trail, Flat -0.015R/n)",  dict(use_atr120=True, sleeves=[("S240", 240, 3.0, 5.0, 0.01)], real_carry_swap=False)),
        ("C9 : 240h + 3-Horizon Trend (20d+60d+120d)",        dict(use_atr120=True, sleeves=[("S240", 240, 3.0, 5.0, 0.01)], use_3horizon_trend=True)),
        ("C10: 240h + Signed Ccy Cap (max_open=5, |ccy|<=2)", dict(use_atr120=True, sleeves=[("S240", 240, 3.0, 5.0, 0.01)], signed_ccy=True, max_open=5, max_per_ccy=2)),
        ("C11: Dual-Speed 120h(0.5%)+240h(0.5%), atr120",     dict(use_atr120=True, sleeves=[("S120", 120, 2.5, 4.5, 0.005), ("S240", 240, 3.0, 5.0, 0.005)])),
        ("C12: 360h (3-wk, 3.0x SL / 5.0x Trail, atr120)",    dict(use_atr120=True, sleeves=[("S360", 360, 3.0, 5.0, 0.01)])),
    ]

    print("=" * 136)
    print("STAGE 1B FOCUSED SLOW-HORIZON CHECK ON 2015-2022 IN-SAMPLE ONLY")
    print("=" * 136)
    print(f"{'Variant':<50} | {'Tr':>4} | {'Turn/y':>6} | {'CAGR 1x':>7} | {'MDD 1x':>6} | {'SR 1x':>5} | {'SR 2x':>5} | {'SR 3x':>5} | {'15-18':>5} | {'19-22':>5} | {'PosMo%':>6}")
    print("-" * 136)

    for lbl, cfg in variants:
        eq1, tr1 = simulate_with_120d_opt(arr, timeline, UNIVERSE_8, cfg, cost_mult=1.0)
        eq2, tr2 = simulate_with_120d_opt(arr, timeline, UNIVERSE_8, cfg, cost_mult=2.0)
        eq3, tr3 = simulate_with_120d_opt(arr, timeline, UNIVERSE_8, cfg, cost_mult=3.0)
        m1 = summarize_is(eq1, tr1, "2015-01-01", "2023-01-01")
        m2 = summarize_is(eq2, tr2, "2015-01-01", "2023-01-01")
        m3 = summarize_is(eq3, tr3, "2015-01-01", "2023-01-01")
        mh1 = summarize_is(eq1, tr1, "2015-01-01", "2019-01-01")
        mh2 = summarize_is(eq1, tr1, "2019-01-01", "2023-01-01")
        pm = pos_months_pct(eq1)
        print(
            f"{lbl:<50} | {m1['tr']:4d} | {m1['turn']:6.0f} | {m1['cagr']:+6.2f}% | {m1['mdd']:5.1f}% | "
            f"{m1['sr']:+5.2f} | {m2['sr']:+5.2f} | {m3['sr']:+5.2f} | {mh1['sr']:+5.2f} | {mh2['sr']:+5.2f} | {pm:5.1f}%"
        )


if __name__ == "__main__":
    main()
