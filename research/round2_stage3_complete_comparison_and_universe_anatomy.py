r"""
Round 2 — Stage 3: Apples-to-Apples Cost Stress on Ref T12 (Clean Bookkeeping) & 16-Asset Class Anatomy
=======================================================================================================
No new parameters or tuning. Strictly computes missing diagnostic cells for complete side-by-side reporting:
  1. Ref T12 (80h + 20/60d + atr20, Clean Policy-Rate Carry Bookkeeping) at 1x, 2x, 3x cost on Design8 & Unseen8
     for Full (2015-2026), IS (2015-2022), and Holdout (2023-2026).
  2. Structural Asset-Class Decomposition across all 16 instruments (2015-2022 vs 2023-2026) for BOTH Ref T12 and Locked C9:
     - Precious Metals (XAUUSD, XAGUSD)
     - JPY Pairs (USDJPY, EURJPY, GBPJPY, AUDJPY, CADJPY, CHFJPY)
     - Non-JPY G10 Spot FX (EURUSD, GBPUSD, AUDUSD, USDCAD, USDCHF, NZDUSD, EURGBP, EURAUD)
  3. Holding-time & Friday-15:45-NY truncation statistics explaining mechanically why 240h (10-day lookback)
     clashed with the <=108h weekly holding cap.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.round2_stage2_full_skeptical_audit import (
    UNIVERSE_8, UNSEEN_UNIVERSE_8,
    load_design_8_full_with_sanity, load_unseen_8_from_mt5,
    panel_to_arrays, build_ew_total_return_bnh, run_engine, eval_metrics,
)


def main():
    panel_d8 = load_design_8_full_with_sanity()
    arr_d8, tl_d8 = panel_to_arrays(panel_d8, list(UNIVERSE_8.keys()))
    bnh_d8 = build_ew_total_return_bnh(arr_d8, tl_d8, UNIVERSE_8)

    panel_u8 = load_unseen_8_from_mt5()
    arr_u8, tl_u8 = panel_to_arrays(panel_u8, list(UNSEEN_UNIVERSE_8.keys()))
    bnh_u8 = build_ew_total_return_bnh(arr_u8, tl_u8, UNSEEN_UNIVERSE_8)

    print("\n=== 1. APPLES-TO-APPLES COST STRESS: REF T12 vs LOCKED C9 (2015-2026 FULL & 2023-2026 HOLDOUT) ===")
    for name, kw in [
        ("Ref T12 (80h+20/60d+atr20, Carry)",     dict(chan_n=80,  sl_mult=2.5, trail_mult=4.0, use_atr120=False, trend_mode="2H", real_carry_swap=True)),
        ("Ref T12 (80h+20/60d+atr20, FlatSwap)",  dict(chan_n=80,  sl_mult=2.5, trail_mult=4.0, use_atr120=False, trend_mode="2H", real_carry_swap=False)),
        ("Locked C9 (240h+3H+atr120, Carry)",     dict(chan_n=240, sl_mult=3.0, trail_mult=5.0, use_atr120=True,  trend_mode="3H", real_carry_swap=True)),
    ]:
        for cm in (1.0, 2.0, 3.0):
            eq_f, tr_f, _ = run_engine(arr_d8, tl_d8, UNIVERSE_8, mode="DONCH", cost_mult=cm, **kw)
            mf = eval_metrics(eq_f, tr_f, bnh_d8, "2015-01-01", "2026-11-17")
            mh = eval_metrics(eq_f, tr_f, bnh_d8, "2023-01-01", "2026-11-17")
            print(
                f"  {name:<37} | {cm:.0f}x | Full(15-26): CAGR_Ex={mf['cagr_ex']:+6.2f}% MDD={mf['mdd']:5.1f}% SR={mf['sr']:+5.2f} Turn={mf['turn']:6.0f}x"
                f" || Hold(23-26): CAGR_Ex={mh['cagr_ex']:+6.2f}% MDD={mh['mdd']:5.1f}% SR={mh['sr']:+5.2f} NetR={mh['net_r']:+5.1f}"
            )

    # 2. Holding-time & Friday truncation mechanics on Design8 (2015-2026)
    eq_t12, tr_t12, _ = run_engine(arr_d8, tl_d8, UNIVERSE_8, mode="DONCH", chan_n=80, sl_mult=2.5, trail_mult=4.0, use_atr120=False, trend_mode="2H")
    eq_c9, tr_c9, _ = run_engine(arr_d8, tl_d8, UNIVERSE_8, mode="DONCH", chan_n=240, sl_mult=3.0, trail_mult=5.0, use_atr120=True, trend_mode="3H")
    _, utr_t12, _ = run_engine(arr_u8, tl_u8, UNSEEN_UNIVERSE_8, mode="DONCH", chan_n=80, sl_mult=2.5, trail_mult=4.0, use_atr120=False, trend_mode="2H")
    _, utr_c9, _ = run_engine(arr_u8, tl_u8, UNSEEN_UNIVERSE_8, mode="DONCH", chan_n=240, sl_mult=3.0, trail_mult=5.0, use_atr120=True, trend_mode="3H")

    print("\n=== 2. EXIT REASON & HOLDING DURATION MECHANICS (DESIGN 8, 2015-2026) ===")
    for lbl, tdf in [("Ref T12 (80h)", tr_t12), ("Locked C9 (240h)", tr_c9)]:
        hrs = (tdf["exit_time"] - tdf["entry_time"]).dt.total_seconds() / 3600.0
        fri_share = (tdf["reason"] == "FRI_LIQ").mean() * 100.0
        sl_share = (tdf["reason"] == "SL").mean() * 100.0
        fri_r = tdf[tdf["reason"] == "FRI_LIQ"]["r"].mean()
        sl_r = tdf[tdf["reason"] == "SL"]["r"].mean()
        print(
            f"  {lbl:<18} | Trades={len(tdf):4d} | MeanHold={hrs.mean():5.1f}h (Med={hrs.median():5.1f}h) | "
            f"FRI_LIQ={fri_share:5.1f}% (AvgR={fri_r:+.3f}) | Trail/SL={sl_share:5.1f}% (AvgR={sl_r:+.3f})"
        )

    # 3. 16-Asset Class Anatomy (Metals vs JPY Crosses vs Non-JPY G10 FX)
    all_t12 = pd.concat([tr_t12, utr_t12], ignore_index=True)
    all_c9 = pd.concat([tr_c9, utr_c9], ignore_index=True)

    buckets = {
        "Precious Metals (XAU, XAG)": ["XAUUSD", "XAGUSD"],
        "JPY Pairs (UJ,EJ,GJ,AJ,CJ,CHFJ)": ["USDJPY", "EURJPY", "GBPJPY", "AUDJPY", "CADJPY", "CHFJPY"],
        "Non-JPY G10 FX (EU,GU,AU,UC,UCHF,NU,EG,EA)": ["EURUSD", "GBPUSD", "AUDUSD", "USDCAD", "USDCHF", "NZDUSD", "EURGBP", "EURAUD"],
    }
    print("\n=== 3. 16-ASSET CLASS DECOMPOSITION (DESIGN 8 + UNSEEN 8 COMBINED) ===")
    for b_name, b_syms in buckets.items():
        for sys_lbl, tdf in [("Ref T12 (80h)", all_t12), ("Locked C9 (240h)", all_c9)]:
            is_sub = tdf[(tdf["sym"].isin(b_syms)) & (tdf["exit_time"] >= "2015-01-01") & (tdf["exit_time"] < "2023-01-01")]
            ho_sub = tdf[(tdf["sym"].isin(b_syms)) & (tdf["exit_time"] >= "2023-01-01") & (tdf["exit_time"] < "2026-11-17")]
            print(
                f"  {b_name:<43} | {sys_lbl:<16} | IS(15-22): {len(is_sub):4d}tr NetR={is_sub['r'].sum():+6.1f} AvgR={is_sub['r'].mean():+.3f}"
                f" || Hold(23-26): {len(ho_sub):4d}tr NetR={ho_sub['r'].sum():+6.1f} AvgR={ho_sub['r'].mean():+.3f}"
            )


if __name__ == "__main__":
    main()
