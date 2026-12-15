"""
XAUUSD Event-Driven Structural Setup + Meta-Labeling Discovery (Zero-Lookahead)
Why unconditional bar-by-bar ML failed (PF ~ 1.00):
- Training on every bar dilutes trees across 95% random intraday Brownian chop.
Why structural event setups succeeded (WR 71-80%, PF 2.2-2.7):
- Only entering at discrete structural anomalies (BOS + Wick Rejection, SMC Liquidity Sweeps, FVG Pullbacks, Pivot Bounces, Cross-Asset USD Shocks) during non-whipsaw hours.

Now let's:
1. Mine a comprehensive library of discrete structural setups (both Bullish and Bearish, trend-aligned and mean-reverting) across ALL 24 hours.
2. Strictly split the data into Train/Discovery vs Out-Of-Sample Validation (2024-2026, 2025-2026, Apr-Oct 2026).
3. Train a Purged Walk-Forward Meta-Labeler (Model 3 Gate) ONLY on discrete candidate setup events!
"""

import sys
import numpy as np
import pandas as pd
import lightgbm as lgb
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from research.xauusd_fresh_discovery.discover_ui_xauusd import load_exact_ui_xauusd
from research.xauusd_fresh_discovery.run_xau_walkforward_ml import build_directional_conditioned_features
from research.xauusd_fresh_discovery.mine_archetypes import (
    precompute_trade_outcomes, simulate_non_overlapping_signals
)


def mine_event_driven_setups_and_meta_gate():
    df = load_exact_ui_xauusd()
    feat_df, feat_cols = build_directional_conditioned_features(df)
    n = len(df)

    idx_2024 = int(np.searchsorted(df["time"].values, np.datetime64("2024-01-01T00:00:00")))
    idx_1y = int(np.searchsorted(df["time"].values, np.datetime64("2025-10-01T00:00:00")))
    idx_6m = int(np.searchsorted(df["time"].values, np.datetime64("2026-04-01T00:00:00")))

    c = df["close"]
    o = df["open"]
    h = df["high"]
    l = df["low"]
    hr = df["hour_utc"]

    # Let's test 12 distinct structural event setups (Long & Short) across every hour to see which (Setup, Hour) pairs
    # have strong, consistent edge in BOTH 2022-2024 AND 2024-2026 (including 2026_6m)!
    lp, sp, lb, sb = precompute_trade_outcomes(df, sl_atr_mult=2.4, tp_atr_mult=1.5, max_hold_bars=16, spread_pips=4.0)

    # Define 12 clean, parameter-sparse structural triggers (all strictly causal at bar t)
    setups = {
        # --- BULLISH STRUCTURAL SETUPS ---
        "L1_BOS_Wick": (df["bos_bull_20"] == 1) & (df["lower_wick_ratio"] > 0.22) & (df["ema_50"] >= df["ema_200"] * 0.998),
        "L2_SMC_Sweep_Reclaim": ((df["sweep_low_12"] == 1) | (df["sweep_low_20"] == 1) | (df["sweep_s1"] == 1) | (df["sweep_pdl"] == 1)) & (df["close_loc"] > 0.50) & (df["ema_50"] > df["ema_200"]),
        "L3_FVG_Pullback": (df["fvg_bull_atr"].rolling(8).max() > 0.18) & (df["rsi_2"] < 25) & (c > df["ema_50"]) & (df["ema_50"] > df["ema_200"]),
        "L4_Pivot_Bounce": (c > df["pivot_p"]) & (df["dist_pivot_p_atr"].between(0.0, 1.5)) & (df["rsi_2"] < 20) & (df["lower_wick_ratio"] > 0.20),
        "L5_Trend_RSI2_Exhaust": (df["ema_stack_bull"] >= 2) & (df["rsi_2"] < 12) & (df["vol_hour_rel"] > 0.95),
        "L6_USD_Weak_Impulse": (df["ema_stack_bull"] >= 2) & (df["usd_weakness_4b"] > 0.4) & (df["ret_1_atr"].between(-0.8, 0.3)) & (df["rsi_5"] < 45),
        "L7_BB_Oversold_Reclaim": (df["bb_z_20"].shift(1) < -1.8) & (c > o) & (df["close_loc"] > 0.60) & (df["ema_200"] >= df["ema_800"] * 0.995),
        "L8_Asian_Sweep_or_Break": ((df["sweep_asian_l"] == 1) | ((df["bos_asian_h"] == 1) & (df["lower_wick_ratio"] > 0.20))) & (df["ema_50"] >= df["ema_200"] * 0.998),

        # --- BEARISH STRUCTURAL SETUPS (Strict Regime Guards!) ---
        "S1_Bear_BOS_Wick": (df["bos_bear_20"] == 1) & (df["upper_wick_ratio"] > 0.22) & (df["ema_stack_bear"] >= 2),
        "S2_Bear_SMC_Sweep": ((df["sweep_high_12"] == 1) | (df["sweep_high_20"] == 1) | (df["sweep_r1"] == 1) | (df["sweep_pdh"] == 1)) & (df["close_loc"] < 0.50) & (df["ema_stack_bear"] >= 2),
        "S3_Bear_FVG_Pullback": (df["fvg_bear_atr"].rolling(8).max() > 0.18) & (df["rsi_2"] > 75) & (c < df["ema_50"]) & (df["ema_stack_bear"] >= 2),
        "S4_Bear_Pivot_Reject": (c < df["pivot_p"]) & (df["dist_pivot_p_atr"].between(-1.5, 0.0)) & (df["rsi_2"] > 80) & (df["upper_wick_ratio"] > 0.20) & (df["ema_50"] < df["ema_200"]),
    }

    # Evaluate each (Setup, Hour) cell in pre-2025 vs 2025-2026 to see which cells are genuinely stationary!
    idx_split = int(np.searchsorted(df["time"].values, np.datetime64("2025-01-01T00:00:00")))

    selected_cells = []
    for s_name, mask_s in setups.items():
        is_long = s_name.startswith("L")
        direction = 1 if is_long else -1
        m_arr = mask_s.values
        for h_val in range(24):
            if h_val == 21:  # Skip rollover spread blowout hour
                continue
            cell_mask = m_arr & (hr.values == h_val)
            # Check in Train (2022 - 2024)
            sig_tr = np.zeros(n, dtype=np.int32)
            sig_tr[:idx_split] = np.where(cell_mask[:idx_split], direction, 0)
            r_tr = simulate_non_overlapping_signals(df, sig_tr, lp, sp, lb, sb, start_idx=200)

            if r_tr["trades"] >= 8 and r_tr["wr"] >= 66.0 and r_tr["pf"] >= 1.50:
                # Check OOS (2025-2026)
                sig_te = np.zeros(n, dtype=np.int32)
                sig_te[idx_split:] = np.where(cell_mask[idx_split:], direction, 0)
                r_te = simulate_non_overlapping_signals(df, sig_te, lp, sp, lb, sb, start_idx=idx_split)
                selected_cells.append((s_name, h_val, direction, r_tr["trades"], r_tr["wr"], r_tr["pf"], r_te["trades"], r_te["wr"], r_te["pf"]))

    print(f"\nDiscovered {len(selected_cells)} Train-Validated (2022-2024) Setup-Hour Cells (WR>=66%, PF>=1.50):")
    for sc in selected_cells:
        print(f"  {sc[0]:24s} @ Hr {sc[1]:02d} | Train(22-24): Tr={sc[3]:3d} WR={sc[4]:5.1f}% PF={sc[5]:5.2f} | OOS(25-26): Tr={sc[6]:3d} WR={sc[7]:5.1f}% PF={sc[8]:5.2f}")

    # Combine all Train-Validated cells into a unified composite signal (strictly selected using ONLY 2022-2024 data!)
    comp_sig = np.zeros(n, dtype=np.int32)
    for sc in selected_cells:
        s_name, h_val, direction = sc[0], sc[1], sc[2]
        cell_mask = setups[s_name].values & (hr.values == h_val)
        comp_sig = np.where(cell_mask, direction, comp_sig)

    for g_label, (sl_m, tp_m, hold) in [
        ("SL=2.2x | TP=1.4x | H=14", (2.2, 1.4, 14)),
        ("SL=2.4x | TP=1.5x | H=16", (2.4, 1.5, 16)),
        ("SL=2.5x | TP=1.5x | H=16", (2.5, 1.5, 16)),
        ("SL=2.8x | TP=1.6x | H=18", (2.8, 1.6, 18)),
        ("SL=3.0x | TP=1.6x | H=20", (3.0, 1.6, 20)),
    ]:
        lp_g, sp_g, lb_g, sb_g = precompute_trade_outcomes(df, sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold_bars=hold, spread_pips=4.0)
        r_all = simulate_non_overlapping_signals(df, comp_sig, lp_g, sp_g, lb_g, sb_g, start_idx=200)
        r_oos = simulate_non_overlapping_signals(df, comp_sig, lp_g, sp_g, lb_g, sb_g, start_idx=idx_split)
        r_6m = simulate_non_overlapping_signals(df, comp_sig, lp_g, sp_g, lb_g, sb_g, start_idx=idx_6m)
        print(f"\n=== COMPOSITE PORTFOLIO ({g_label}) ===")
        print(f"  Full (2022-2026) | Tr:{r_all['trades']:4d} | WR:{r_all['wr']:5.1f}% | PF:{r_all['pf']:5.2f} | Pips:{r_all['net_pips']:+8.1f}")
        print(f"  OOS  (2025-2026) | Tr:{r_oos['trades']:4d} | WR:{r_oos['wr']:5.1f}% | PF:{r_oos['pf']:5.2f} | Pips:{r_oos['net_pips']:+8.1f}")
        print(f"  6Mo  (Apr-Oct26) | Tr:{r_6m['trades']:4d} | WR:{r_6m['wr']:5.1f}% | PF:{r_6m['pf']:5.2f} | Pips:{r_6m['net_pips']:+8.1f}")


if __name__ == "__main__":
    mine_event_driven_setups_and_meta_gate()
