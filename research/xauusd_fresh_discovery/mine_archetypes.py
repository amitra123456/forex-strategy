"""
XAUUSD Fresh-Slate Strategy Archetype & Barrier Geometry Discovery
Mines across:
1. Pure Rule-Based Archetypes (SMC/FVG, Pivot/PDH/PDL Reversions, Asian Box Sweeps, Institutional Trend Pullbacks, Momentum Continuations)
2. Barrier Geometries (SL x ATR, TP x ATR, Max Hold Bars) with NO Breakeven, 4.0 pips spread, Sunday blackout, Friday 15:45 NY close.
3. Purged Walk-Forward ML + Structural Confluence to achieve >= 70% Win Rate and >= 1.75 Profit Factor Out-Of-Sample.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

from xauusd_feature_miner import build_comprehensive_xau_dataset, engineer_all_features


def precompute_trade_outcomes(
    df: pd.DataFrame,
    sl_atr_mult: float = 2.0,
    tp_atr_mult: float = 1.6,
    max_hold_bars: int = 12,
    spread_pips: float = 4.0
):
    """
    Precomputes exact net-of-spread pip outcomes for entering LONG or SHORT at bar i's OPEN
    (triggered by signal at bar i-1's CLOSE).
    Strictly enforces:
    - No Breakeven (disabled by design)
    - Conservative same-bar check (SL checked before TP)
    - Mandatory Friday 15:45 America/New_York liquidation
    """
    pip_mult = 10.0
    n = len(df)
    o = df["open"].values
    h = df["high"].values
    l = df["low"].values
    c = df["close"].values
    atr_pips = np.maximum(df["atr14_pips"].values, 10.0)
    dow_ny = df["dow_ny"].values
    hr_ny = df["hour_ny"].values
    min_ny = df["min_ny"].values

    long_pips = np.zeros(n, dtype=np.float64)
    short_pips = np.zeros(n, dtype=np.float64)
    long_bars = np.ones(n, dtype=np.int32)
    short_bars = np.ones(n, dtype=np.int32)

    for i in range(1, n - max_hold_bars - 1):
        ep = o[i]
        cur_atr = atr_pips[i - 1]  # Strictly causal ATR from signal bar i-1!
        sl_p = cur_atr * sl_atr_mult
        tp_p = cur_atr * tp_atr_mult
        sl_d = sl_p / pip_mult
        tp_d = tp_p / pip_mult

        # --- LONG OUTCOME ---
        sl_lvl = ep - sl_d
        tp_lvl = ep + tp_d
        out_l = None
        bh_l = max_hold_bars
        for k in range(i, i + max_hold_bars):
            # Friday 15:45 NY Auto-Liquidation
            if dow_ny[k] == 4 and (hr_ny[k] > 15 or (hr_ny[k] == 15 and min_ny[k] >= 45)):
                out_l = (c[k] - ep) * pip_mult - spread_pips
                bh_l = max(1, k - i + 1)
                break
            if l[k] <= sl_lvl:
                out_l = -sl_p - spread_pips
                bh_l = max(1, k - i + 1)
                break
            if h[k] >= tp_lvl:
                out_l = tp_p - spread_pips
                bh_l = max(1, k - i + 1)
                break
        if out_l is None:
            k_end = i + max_hold_bars - 1
            out_l = (c[k_end] - ep) * pip_mult - spread_pips
        long_pips[i] = out_l
        long_bars[i] = bh_l

        # --- SHORT OUTCOME ---
        sl_lvl_s = ep + sl_d
        tp_lvl_s = ep - tp_d
        out_s = None
        bh_s = max_hold_bars
        for k in range(i, i + max_hold_bars):
            if dow_ny[k] == 4 and (hr_ny[k] > 15 or (hr_ny[k] == 15 and min_ny[k] >= 45)):
                out_s = (ep - c[k]) * pip_mult - spread_pips
                bh_s = max(1, k - i + 1)
                break
            if h[k] >= sl_lvl_s:
                out_s = -sl_p - spread_pips
                bh_s = max(1, k - i + 1)
                break
            if l[k] <= tp_lvl_s:
                out_s = tp_p - spread_pips
                bh_s = max(1, k - i + 1)
                break
        if out_s is None:
            k_end = i + max_hold_bars - 1
            out_s = (ep - c[k_end]) * pip_mult - spread_pips
        short_pips[i] = out_s
        short_bars[i] = bh_s

    return long_pips, short_pips, long_bars, short_bars


def simulate_non_overlapping_signals(
    df: pd.DataFrame,
    sig_arr: np.ndarray,
    long_pips: np.ndarray,
    short_pips: np.ndarray,
    long_bars: np.ndarray,
    short_bars: np.ndarray,
    start_idx: int = 800
):
    """
    Steps through bars sequentially (1 position at a time, no overlapping trades).
    Signal at bar i-1 triggers entry at bar i's OPEN.
    Enforces Sunday blackout and Friday 15:45 NY cutoff.
    """
    n = len(df)
    dow_utc = df["dow_utc"].values
    dow_ny = df["dow_ny"].values
    hr_ny = df["hour_ny"].values
    min_ny = df["min_ny"].values

    pnls = []
    entry_indices = []
    i = start_idx
    while i < n - 25:
        # Sunday blackout
        if dow_utc[i] == 6:
            i += 1
            continue
        # Friday >= 15:00 NY no new entries (auto-liquidation at 15:45 NY)
        if dow_ny[i] == 4 and hr_ny[i] >= 15:
            i += 1
            continue

        s = sig_arr[i - 1]
        if s == 1:
            pnls.append(long_pips[i])
            entry_indices.append(i)
            i += max(1, int(long_bars[i]))
        elif s == -1:
            pnls.append(short_pips[i])
            entry_indices.append(i)
            i += max(1, int(short_bars[i]))
        else:
            i += 1

    if not pnls:
        return {"trades": 0, "wr": 0.0, "pf": 0.0, "net_pips": 0.0}

    pnls = np.array(pnls)
    wins = pnls[pnls > 0]
    losses = pnls[pnls <= 0]
    wr = (len(wins) / len(pnls)) * 100.0
    gp = wins.sum() if len(wins) > 0 else 0.0
    gl = abs(losses.sum()) if len(losses) > 0 else 1e-6
    pf = gp / gl
    return {
        "trades": len(pnls),
        "wr": wr,
        "pf": pf,
        "net_pips": pnls.sum(),
        "avg_win": wins.mean() if len(wins) > 0 else 0.0,
        "avg_loss": abs(losses.mean()) if len(losses) > 0 else 0.0,
        "pnls": pnls,
        "entry_indices": entry_indices
    }


def mine_pure_archetypes(df: pd.DataFrame):
    print("\n=====================================================================")
    print("STAGE 1: MINING PURE STRUCTURAL, SMC, PIVOT & MICROSTRUCTURE ARCHETYPES")
    print("=====================================================================")

    # Build candidate signals on df (signal at row t is evaluated for entry at t+1)
    hr_utc = df["hour_utc"]
    active_sess = hr_utc.between(7, 16)  # London & NY core liquidity
    asia_london_ny = hr_utc.between(1, 19)

    archetypes = {}

    # 1. Trend + Microstructure Pullback Reclaim (EMA Stack + Oversold Dip + Bullish Close / Wick)
    l_trend_pb = (
        active_sess
        & (df["ema_stack_bull"] >= 2)
        & (df["rsi_2"] < 25)
        & (df["lower_wick_ratio"] > 0.25)
        & (df["dist_ema200_atr"] > 0.2)
    )
    s_trend_pb = (
        active_sess
        & (df["ema_stack_bear"] >= 2)
        & (df["rsi_2"] > 75)
        & (df["upper_wick_ratio"] > 0.25)
        & (df["dist_ema200_atr"] < -0.2)
    )
    archetypes["A1_Trend_RSI2_Wick_Pullback"] = np.where(l_trend_pb, 1, np.where(s_trend_pb, -1, 0))

    # 2. Trend Pullback + Bullish Turn (Previous bar dipped, current bar closes strong in trend direction)
    l_turn = (
        active_sess
        & (df["ema_stack_bull"] == 3)
        & (df["rsi_5"].shift(1) < 35)
        & (df["close"] > df["open"])
        & (df["close_loc"] > 0.65)
        & (df["usd_weakness_4b"] > 0)
    )
    s_turn = (
        active_sess
        & (df["ema_stack_bear"] == 3)
        & (df["rsi_5"].shift(1) > 65)
        & (df["close"] < df["open"])
        & (df["close_loc"] < 0.35)
        & (df["usd_weakness_4b"] < 0)
    )
    archetypes["A2_HTF_Stack_Dip_Turn_USD_Aligned"] = np.where(l_turn, 1, np.where(s_turn, -1, 0))

    # 3. SMC Liquidity Sweep (20-bar or Asian/Pivot sweep) aligned with Macro Trend
    l_smc_sweep = (
        asia_london_ny
        & (df["ema_200"] > df["ema_800"])
        & ((df["sweep_low_20"] == 1) | (df["sweep_asian_l"] == 1) | (df["sweep_s1"] == 1) | (df["sweep_pdl"] == 1))
        & (df["close_loc"] > 0.55)
    )
    s_smc_sweep = (
        asia_london_ny
        & (df["ema_200"] < df["ema_800"])
        & ((df["sweep_high_20"] == 1) | (df["sweep_asian_h"] == 1) | (df["sweep_r1"] == 1) | (df["sweep_pdh"] == 1))
        & (df["close_loc"] < 0.45)
    )
    archetypes["A3_SMC_Liquidity_Sweep_Trend_Aligned"] = np.where(l_smc_sweep, 1, np.where(s_smc_sweep, -1, 0))

    # 4. SMC Fair Value Gap (FVG) + BOS Impulse Continuation with Cross-Asset USD Tailwind
    l_fvg_bos = (
        active_sess
        & (df["ema_stack_bull"] >= 2)
        & (df["fvg_bull_atr"] > 0.15)
        & (df["bos_bull_12"] == 1)
        & (df["usd_weakness_4b"] > 0.2)
        & (df["bb_z_20"] < 2.2)  # Not ultra-overextended
    )
    s_fvg_bos = (
        active_sess
        & (df["ema_stack_bear"] >= 2)
        & (df["fvg_bear_atr"] > 0.15)
        & (df["bos_bear_12"] == 1)
        & (df["usd_weakness_4b"] < -0.2)
        & (df["bb_z_20"] > -2.2)
    )
    archetypes["A4_SMC_FVG_BOS_USD_Impulse"] = np.where(l_fvg_bos, 1, np.where(s_fvg_bos, -1, 0))

    # 5. Daily Pivot / Support-Resistance Bounce in Trend
    # Price above Daily Pivot P, pulls back near Pivot P or EMA50, bounces with bullish candle
    l_piv = (
        active_sess
        & (df["ema_50"] > df["ema_200"])
        & (df["close"] > df["pivot_p"])
        & (df["dist_pivot_p_atr"].between(0.0, 1.5) | df["dist_ema50_atr"].between(-0.5, 0.8))
        & (df["rsi_2"].shift(1) < 25)
        & (df["close"] > df["high"].shift(1))
    )
    s_piv = (
        active_sess
        & (df["ema_50"] < df["ema_200"])
        & (df["close"] < df["pivot_p"])
        & (df["dist_pivot_p_atr"].between(-1.5, 0.0) | df["dist_ema50_atr"].between(-0.8, 0.5))
        & (df["rsi_2"].shift(1) > 75)
        & (df["close"] < df["low"].shift(1))
    )
    archetypes["A5_Pivot_EMA50_Structural_Bounce"] = np.where(l_piv, 1, np.where(s_piv, -1, 0))

    # 6. Extreme Bollinger / Keltner Mean-Reversion at Support/Resistance in Low-ADX / Range Regime
    l_mr = (
        asia_london_ny
        & (df["bb_z_20"] < -2.0)
        & (df["rsi_2"] < 10)
        & (df["lower_wick_ratio"] > 0.30)
        & (df["ema_200"] >= df["ema_800"] * 0.998)  # Don't catch falling knives in severe bear crash
    )
    s_mr = (
        asia_london_ny
        & (df["bb_z_20"] > 2.0)
        & (df["rsi_2"] > 90)
        & (df["upper_wick_ratio"] > 0.30)
        & (df["ema_200"] <= df["ema_800"] * 1.002)  # Don't short parabolic bull breakouts
    )
    archetypes["A6_Extreme_BB_Wick_Exhaustion"] = np.where(l_mr, 1, np.where(s_mr, -1, 0))

    # Test across multiple SL / TP / Hold geometries
    geometries = [
        (2.0, 1.4, 12),
        (2.2, 1.5, 12),
        (2.5, 1.6, 16),
        (2.5, 1.8, 16),
        (1.8, 1.8, 12),
        (2.0, 2.0, 16),
        (3.0, 1.8, 16),
        (3.0, 2.0, 20),
    ]

    for sl_m, tp_m, hold in geometries:
        print(f"\n--- Geometry: SL={sl_m:.1f}x ATR | TP={tp_m:.1f}x ATR | MaxHold={hold} bars ---")
        lp, sp, lb, sb = precompute_trade_outcomes(df, sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold_bars=hold, spread_pips=4.0)
        for name, sig in archetypes.items():
            res = simulate_non_overlapping_signals(df, sig, lp, sp, lb, sb)
            if res["trades"] > 0:
                print(f"  {name:38s} | Trades: {res['trades']:4d} | WR: {res['wr']:5.1f}% | PF: {res['pf']:5.2f} | NetPips: {res['net_pips']:+8.1f}")


if __name__ == "__main__":
    df = build_comprehensive_xau_dataset(start_year=2022)
    df = engineer_all_features(df)
    mine_pure_archetypes(df)
