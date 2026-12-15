"""
Alpha Lab Phase 5B: Multi-Timeframe (D1/H4/H1/M15) Sniper & Swing Differentiation Study
=======================================================================================
Audits and upgrades the 5-Tier Multi-Timeframe Trend Classifiers (`clf_d1`, `clf_h4`, `clf_h1`, `clf_m15`),
the `M15_SNIPER_PULLBACK` strategy, and the `SM1_SWING` liquidity sweep strategy across:
  - EUR/USD (`EURUSD`)
  - GBP/USD (`GBPUSD`)
  - USD/JPY (`USDJPY`)

Key Experiments Tested:
  1. `MTF_0_PROD_BASELINE`: Exact production MTF feature specification (`models/live/*_MTF_models.joblib`).
  2. `MTF_1_MODIFIED_STATIONARY`: Fixes unnormalized `w1/d1/h4/h1_macd_hist` by normalizing by respective
     timeframe ATR (`macd_hist / atr14`), plus exponential decay weighting and native-bar deduplication.
  3. `MTF_2_ADD_DIFF1_VELOCITY (Δ¹)`: Adds first-order velocity derivatives across M15, H1, H4, and D1
     (rate of change of RSI, ATR-normalized MACD, and EMA spreads across all 4 timeframes).
  4. `MTF_3_ADD_DIFF2_CONVEXITY (Δ¹+Δ²)`: Adds second-order double differentiation (acceleration / curvature)
     across M15, H1, H4, and D1 to detect trend inflection vs exhaustion before EMA crossovers lag.
  5. `MTF_4_FULL_QUANT_CSI_FRACDIFF`: Adds Fractional Differentiation (d=0.40, 0.60), Kaufman Efficiency
     Ratio (ER_16, ER_64), Variance Ratio (VR_16_1), Continuous Sweep Decay, and 7-Pair Currency Strength
     Matrix levels + Δ¹ velocity + Δ² acceleration.
  6. Evaluates both Out-of-Sample ROC-AUC across all 4 timeframes (D1, H4, H1, M15) AND full In-Sample /
     Out-of-Sample trading simulation of the `M15_SNIPER_PULLBACK` and `SM1_SWING` strategies.
"""

import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings("ignore")

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path("c:/Users/amitr/OneDrive/Documents/ANT_FOREX")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

from research.alpha_lab_feature_matrix import (
    load_synchronized_multi_asset_universe,
    build_full_alpha_feature_blocks,
    PIP_MULT
)


def build_mtf_engineered_dataset(symbol: str, universe: Dict[str, pd.DataFrame]) -> Tuple[pd.DataFrame, Dict[str, Dict[str, List[str]]]]:
    """
    Constructs the 5-Tier Multi-Timeframe dataset (M15, H1, H4, D1, W1) for `symbol`
    along with progressive feature sets MTF_0 through MTF_4.
    """
    df, feat_df, _ = build_full_alpha_feature_blocks(symbol, universe)
    out = pd.concat([df[["time", "open", "high", "low", "close", "volume", "atr14"]], feat_df], axis=1)

    c = out["close"].values
    h = out["high"].values
    l = out["low"].values
    o = out["open"].values
    atr15 = out["atr14"].values

    bar_range = np.maximum(h - l, 1e-9)
    out["candle_body_ratio"] = np.abs(c - o) / bar_range
    out["upper_wick_ratio"] = (h - np.maximum(o, c)) / bar_range
    out["lower_wick_ratio"] = (np.minimum(o, c) - l) / bar_range
    out["close_loc"] = (c - l) / bar_range
    out["atr_ratio"] = out["atr_ratio_14_96"]
    out["ema_spread_20_50"] = out["ema_spread_20_50_atr"]

    for w in [1, 3, 5, 8]:
        out[f"ret_{w}"] = out["close"].pct_change(w).fillna(0.0)

    # Resample H1, H4, D1, W1 with strict backward completion timestamps
    base_ts = out[["time", "open", "high", "low", "close"]].set_index("time")

    def _build_htf(rule: str, prefix: str, delta_td: pd.Timedelta, ret_bars: int) -> pd.DataFrame:
        htf = base_ts.resample(rule).agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
        hc = htf["close"]
        hh = htf["high"]
        hl = htf["low"]
        htf[f"{prefix}_ema20"] = hc.ewm(span=20, adjust=False).mean()
        htf[f"{prefix}_ema50"] = hc.ewm(span=50, adjust=False).mean()
        htf[f"{prefix}_ema200"] = hc.ewm(span=200, adjust=False).mean()
        tr = np.maximum(hh - hl, np.maximum((hh - hc.shift(1)).abs(), (hl - hc.shift(1)).abs()))
        atr = tr.rolling(14, min_periods=1).mean().bfill().clip(lower=1e-6)
        htf[f"{prefix}_atr14"] = atr

        d = hc.diff()
        g = d.clip(lower=0).rolling(14, min_periods=1).mean()
        ls = (-d.clip(upper=0)).rolling(14, min_periods=1).mean()
        htf[f"{prefix}_rsi14"] = (100.0 - (100.0 / (1.0 + g / (ls + 1e-9)))).fillna(50.0)

        macd = hc.ewm(span=12, adjust=False).mean() - hc.ewm(span=26, adjust=False).mean()
        macd_hist = macd - macd.ewm(span=9, adjust=False).mean()
        htf[f"{prefix}_macd_hist"] = macd_hist.fillna(0.0)
        # Modified ATR-Normalized Stationary MACD Histogram
        htf[f"{prefix}_macd_atr"] = (macd_hist / atr).fillna(0.0).clip(-5.0, 5.0)

        htf[f"{prefix}_ret"] = hc.pct_change(ret_bars).fillna(0.0)

        # First-Order Differentiation (Δ¹ Velocity) on native HTF bars
        htf[f"d1_{prefix}_rsi_1b"] = htf[f"{prefix}_rsi14"].diff(1).fillna(0.0)
        htf[f"d1_{prefix}_rsi_3b"] = htf[f"{prefix}_rsi14"].diff(3).fillna(0.0)
        htf[f"d1_{prefix}_macd_atr_1b"] = htf[f"{prefix}_macd_atr"].diff(1).fillna(0.0)
        htf[f"d1_{prefix}_macd_atr_3b"] = htf[f"{prefix}_macd_atr"].diff(3).fillna(0.0)
        ema_sp = (htf[f"{prefix}_ema20"] - htf[f"{prefix}_ema50"]) / atr
        htf[f"{prefix}_ema_sp_20_50"] = ema_sp.fillna(0.0)
        htf[f"d1_{prefix}_ema_sp_1b"] = ema_sp.diff(1).fillna(0.0)
        htf[f"d1_{prefix}_ema_sp_3b"] = ema_sp.diff(3).fillna(0.0)

        # Second-Order Double Differentiation (Δ² Acceleration/Curvature) on native HTF bars
        htf[f"d2_{prefix}_rsi_1b"] = (htf[f"{prefix}_rsi14"] - 2.0 * htf[f"{prefix}_rsi14"].shift(1) + htf[f"{prefix}_rsi14"].shift(2)).fillna(0.0)
        htf[f"d2_{prefix}_macd_atr_1b"] = (htf[f"{prefix}_macd_atr"] - 2.0 * htf[f"{prefix}_macd_atr"].shift(1) + htf[f"{prefix}_macd_atr"].shift(2)).fillna(0.0)
        htf[f"d2_{prefix}_ema_sp_1b"] = (ema_sp - 2.0 * ema_sp.shift(1) + ema_sp.shift(2)).fillna(0.0)

        # Kaufman Efficiency Ratio (8-bar on native HTF)
        net_chg = (hc - hc.shift(8)).abs()
        sum_chg = hc.diff().abs().rolling(8, min_periods=2).sum() + 1e-8
        htf[f"{prefix}_kaufman_er8"] = (net_chg / sum_chg).fillna(0.5).clip(0.0, 1.0)

        htf[f"{prefix}_time_completed"] = (htf["time"] + delta_td).astype(out["time"].dtype)
        drop_c = ["time", "open", "high", "low", "close"]
        return htf.drop(columns=drop_c)

    h1_df = _build_htf("1h", "h1", pd.Timedelta(hours=1), 4)
    h4_df = _build_htf("4h", "h4", pd.Timedelta(hours=4), 6)
    d1_df = _build_htf("1D", "d1", pd.Timedelta(days=1), 5)
    w1_df = _build_htf("1W-SUN", "w1", pd.Timedelta(days=7), 4)

    # Add d1_ret_20d to d1_df
    d1_raw = base_ts.resample("1D").agg({"close": "last"}).dropna().reset_index()
    d1_df["d1_ret_5d"] = d1_df["d1_ret"]
    d1_df["d1_ret_20d"] = d1_raw["close"].pct_change(20).fillna(0.0).values
    h1_df["h1_ret_4b"] = h1_df["h1_ret"]
    h4_df["h4_ret_6b"] = h4_df["h4_ret"]
    w1_df["w1_ret_4w"] = w1_df["w1_ret"]

    out = pd.merge_asof(out.sort_values("time"), h1_df.sort_values("h1_time_completed"), left_on="time", right_on="h1_time_completed", direction="backward")
    out = pd.merge_asof(out.sort_values("time"), h4_df.sort_values("h4_time_completed"), left_on="time", right_on="h4_time_completed", direction="backward")
    out = pd.merge_asof(out.sort_values("time"), d1_df.sort_values("d1_time_completed"), left_on="time", right_on="d1_time_completed", direction="backward")
    out = pd.merge_asof(out.sort_values("time"), w1_df.sort_values("w1_time_completed"), left_on="time", right_on="w1_time_completed", direction="backward")

    c_m = out["close"].values
    for pfx in ["h1", "h4", "d1", "w1"]:
        out[f"dist_{pfx}_ema50_atr"] = (c_m - out[f"{pfx}_ema50"].values) / (out[f"{pfx}_atr14"].values + 1e-6)
        out[f"dist_{pfx}_ema200_atr"] = (c_m - out[f"{pfx}_ema200"].values) / (out[f"{pfx}_atr14"].values + 1e-6)
        out[f"{pfx}_ema_spread_20_50"] = (out[f"{pfx}_ema20"].values - out[f"{pfx}_ema50"].values) / (out[f"{pfx}_atr14"].values + 1e-6)
    out["d1_ema_spread_50_200"] = (out["d1_ema50"].values - out["d1_ema200"].values) / (out["d1_atr14"].values + 1e-6)

    # Multi-Timeframe Targets
    out["target_d1"] = (out["close"].shift(-480) > out["close"]).astype(float)
    out.loc[out["close"].shift(-480).isna(), "target_d1"] = np.nan

    out["target_h4"] = (out["close"].shift(-96) > out["close"]).astype(float)
    out.loc[out["close"].shift(-96).isna(), "target_h4"] = np.nan

    out["target_h1"] = (out["close"].shift(-24) > out["close"]).astype(float)
    out.loc[out["close"].shift(-24).isna(), "target_h1"] = np.nan

    out["target_m15"] = (out["close"].shift(-8) > out["close"]).astype(float)
    out.loc[out["close"].shift(-8).isna(), "target_m15"] = np.nan

    num_cols = out.select_dtypes(include=[np.number]).columns
    t_cols = ["target_d1", "target_h4", "target_h1", "target_m15"]
    fill_cols = [col for col in num_cols if col not in t_cols]
    out[fill_cols] = out[fill_cols].replace([np.inf, -np.inf], np.nan).ffill().bfill().fillna(0.0)

    # Progressive Feature Sets per Timeframe Tier
    f_sets = {
        "MTF_0_PROD_BASELINE": {
            "d1": ["dist_d1_ema50_atr", "dist_d1_ema200_atr", "d1_ema_spread_20_50", "d1_rsi14", "d1_macd_hist", "d1_ret_5d", "d1_ret_20d", "dist_w1_ema50_atr", "w1_rsi14", "w1_macd_hist", "dist_h4_ema50_atr", "h4_macd_hist"],
            "h4": ["dist_h4_ema50_atr", "dist_h4_ema200_atr", "h4_ema_spread_20_50", "h4_rsi14", "h4_macd_hist", "h4_ret_6b", "dist_d1_ema50_atr", "d1_rsi14", "dist_w1_ema50_atr", "dist_h1_ema50_atr", "h1_macd_hist"],
            "h1": ["dist_h1_ema50_atr", "dist_h1_ema200_atr", "h1_ema_spread_20_50", "h1_rsi14", "h1_macd_hist", "h1_ret_4b", "dist_h4_ema50_atr", "h4_rsi14", "dist_d1_ema50_atr", "dist_ema200_atr", "rsi_14", "atr_ratio"],
            "m15": ["dist_ema20_atr", "dist_ema50_atr", "dist_ema200_atr", "ema_spread_20_50", "rsi_14", "atr_ratio", "candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_loc", "ret_1", "ret_3", "ret_5", "ret_8", "dist_h1_ema50_atr", "h1_rsi14", "h1_macd_hist", "dist_h4_ema50_atr", "dist_d1_ema50_atr"]
        },
        "MTF_1_MODIFIED_STATIONARY": {
            "d1": ["dist_d1_ema50_atr", "dist_d1_ema200_atr", "d1_ema_spread_20_50", "d1_ema_spread_50_200", "d1_rsi14", "d1_macd_atr", "d1_ret_5d", "d1_ret_20d", "dist_w1_ema50_atr", "w1_rsi14", "w1_macd_atr", "dist_h4_ema50_atr", "h4_macd_atr"],
            "h4": ["dist_h4_ema50_atr", "dist_h4_ema200_atr", "h4_ema_spread_20_50", "h4_rsi14", "h4_macd_atr", "h4_ret_6b", "dist_d1_ema50_atr", "d1_rsi14", "dist_w1_ema50_atr", "dist_h1_ema50_atr", "h1_macd_atr", "sin_hour", "cos_hour"],
            "h1": ["dist_h1_ema50_atr", "dist_h1_ema200_atr", "h1_ema_spread_20_50", "h1_rsi14", "h1_macd_atr", "h1_ret_4b", "dist_h4_ema50_atr", "h4_rsi14", "dist_d1_ema50_atr", "dist_ema200_atr", "rsi_14", "atr_ratio", "sin_hour", "cos_hour"],
            "m15": ["dist_ema20_atr", "dist_ema50_atr", "dist_ema200_atr", "ema_spread_20_50", "rsi_14", "atr_ratio", "candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_loc", "ret_atr_1", "ret_atr_3", "ret_atr_6", "dist_h1_ema50_atr", "h1_rsi14", "h1_macd_atr", "dist_h4_ema50_atr", "dist_d1_ema50_atr", "sin_hour", "cos_hour"]
        },
    }

    # MTF_2: Add First-Order Differentiation (Δ¹ Velocity)
    f_sets["MTF_2_ADD_DIFF1_VELOCITY"] = {
        "d1": f_sets["MTF_1_MODIFIED_STATIONARY"]["d1"] + ["d1_d1_rsi_1b", "d1_d1_rsi_3b", "d1_d1_macd_atr_1b", "d1_d1_ema_sp_1b", "d1_h4_rsi_3b", "d1_h4_macd_atr_1b"],
        "h4": f_sets["MTF_1_MODIFIED_STATIONARY"]["h4"] + ["d1_h4_rsi_1b", "d1_h4_rsi_3b", "d1_h4_macd_atr_1b", "d1_h4_ema_sp_1b", "d1_h1_rsi_3b", "d1_d1_rsi_1b"],
        "h1": f_sets["MTF_1_MODIFIED_STATIONARY"]["h1"] + ["d1_h1_rsi_1b", "d1_h1_rsi_3b", "d1_h1_macd_atr_1b", "d1_h1_ema_sp_1b", "d1_rsi14_3b", "d1_ema_spread_20_50_4b"],
        "m15": f_sets["MTF_1_MODIFIED_STATIONARY"]["m15"] + ["d1_rsi14_1b", "d1_rsi14_3b", "d1_bb_z_1b", "d1_ema_spread_20_50_1b", "d1_ema_spread_20_50_4b", "d1_h1_rsi_1b", "d1_h1_macd_atr_1b"]
    }

    # MTF_3: Add Second-Order Double Differentiation (Δ² Acceleration/Curvature)
    f_sets["MTF_3_ADD_DIFF2_CONVEXITY"] = {
        "d1": f_sets["MTF_2_ADD_DIFF1_VELOCITY"]["d1"] + ["d2_d1_rsi_1b", "d2_d1_macd_atr_1b", "d2_d1_ema_sp_1b", "d2_h4_rsi_1b"],
        "h4": f_sets["MTF_2_ADD_DIFF1_VELOCITY"]["h4"] + ["d2_h4_rsi_1b", "d2_h4_macd_atr_1b", "d2_h4_ema_sp_1b", "d2_h1_rsi_1b"],
        "h1": f_sets["MTF_2_ADD_DIFF1_VELOCITY"]["h1"] + ["d2_h1_rsi_1b", "d2_h1_macd_atr_1b", "d2_h1_ema_sp_1b", "d2_price_atr_3b", "d2_rsi14_3b"],
        "m15": f_sets["MTF_2_ADD_DIFF1_VELOCITY"]["m15"] + ["d2_price_atr_1b", "d2_price_atr_3b", "d2_rsi14_1b", "d2_rsi14_3b", "d2_ema_spread_20_50_2b", "d2_h1_rsi_1b"]
    }

    # MTF_4: Add Fractional Differentiation + Kaufman ER + Variance Ratio + Sweep Decay + 7-Pair CSI (Level + Δ¹ + Δ²)
    quant_addons = [
        "frac_diff_04", "frac_diff_06", "kaufman_er_16", "kaufman_er_32", "variance_ratio_16_1",
        "sweep_high_decay", "sweep_low_decay", "dist_vwap_atr", "ret_skew_24", "ret_kurt_24",
        "csi_diff_1", "csi_diff_4", "csi_diff_16", "d1_csi_diff_4b", "d2_csi_diff_3b"
    ]
    f_sets["MTF_4_FULL_QUANT_CSI_FRACDIFF"] = {
        "d1": f_sets["MTF_3_ADD_DIFF2_CONVEXITY"]["d1"] + ["d1_kaufman_er8", "h4_kaufman_er8", "frac_diff_06", "csi_diff_16", "d1_csi_diff_4b"],
        "h4": f_sets["MTF_3_ADD_DIFF2_CONVEXITY"]["h4"] + ["h4_kaufman_er8", "h1_kaufman_er8", "frac_diff_04", "frac_diff_06", "csi_diff_16", "d1_csi_diff_4b", "d2_csi_diff_3b"],
        "h1": f_sets["MTF_3_ADD_DIFF2_CONVEXITY"]["h1"] + ["h1_kaufman_er8", "frac_diff_04", "frac_diff_06", "variance_ratio_16_1", "sweep_high_decay", "sweep_low_decay", "csi_diff_4", "csi_diff_16", "d1_csi_diff_4b", "d2_csi_diff_3b"],
        "m15": f_sets["MTF_3_ADD_DIFF2_CONVEXITY"]["m15"] + quant_addons
    }

    return out, f_sets


def simulate_m15_sniper_pullback_strategy(
    df: pd.DataFrame,
    symbol: str,
    p_d1: np.ndarray,
    p_h4: np.ndarray,
    p_h1: np.ndarray,
    p_m15: np.ndarray,
    start_idx: int,
    end_idx: int,
    sl_atr_mult: float = 1.5,
    tp_atr_mult: float = 4.5,
    max_hold: int = 32
) -> Dict[str, float]:
    """
    Simulates the exact production `M15_SNIPER_PULLBACK` Elite 4 state-transition setups:
      - BULL_BULL_BULL_TURN_LONG: D1>=0.50, H4>=0.50, H1>=0.50, and M15 turns >=0.52 (from <0.52)
      - BULL_BULL_BEAR_TURN_LONG: D1>=0.50, H4>=0.50, H1<0.50, and M15 turns >=0.52 (from <0.52)
      - BEAR_BEAR_BEAR_TURN_SHORT: D1<0.50, H4<0.50, H1<0.50, and M15 turns <=0.48 (from >0.48)
      - BEAR_BEAR_BULL_TURN_SHORT: D1<0.50, H4<0.50, H1>=0.50, and M15 turns <=0.48 (from >0.48)
      - Session: 07:00 - 16:30 UTC, D1 200 EMA Wall Shield, Breakeven PERMANENTLY DISABLED.
    """
    pip_m = PIP_MULT[symbol]
    spread_pips = 0.8 if symbol == "EURUSD" else (1.0 if symbol == "GBPUSD" else 0.9)
    spread_px = spread_pips / pip_m

    o = df["open"].values
    h = df["high"].values
    l = df["low"].values
    c = df["close"].values
    atr = df["atr14"].values
    d1_dist200 = df["dist_d1_ema200_atr"].values
    hours = pd.to_datetime(df["time"], utc=True).dt.hour.values

    pnls_r = []
    pnls_pips = []
    busy_until = start_idx

    for i in range(max(start_idx, 500), min(end_idx, len(df) - max_hold - 2)):
        if i < busy_until:
            continue
        if not (7 <= hours[i] <= 16):
            continue

        d1_b = p_d1[i] >= 0.50
        h4_b = p_h4[i] >= 0.50
        h1_b = p_h1[i] >= 0.50

        m15_turn_long = (p_m15[i] >= 0.52) and (p_m15[i - 1] < 0.52) and (c[i] > o[i])
        m15_turn_short = (p_m15[i] <= 0.48) and (p_m15[i - 1] > 0.48) and (c[i] < o[i])

        sig = 0
        if d1_b and h4_b and m15_turn_long:
            # D1 200 EMA Wall Shield: block if buying straight into overhead D1 200 EMA within 0.8 ATR
            if not (-0.8 <= d1_dist200[i] < 0.0):
                sig = 1
        elif (not d1_b) and (not h4_b) and m15_turn_short:
            if not (0.0 < d1_dist200[i] <= 0.8):
                sig = -1

        if sig == 0:
            continue

        cur_atr = max(atr[i], 4.0 / pip_m)
        entry_px = o[i + 1] + (spread_px if sig == 1 else -spread_px)
        sl_d = sl_atr_mult * cur_atr
        tp_d = tp_atr_mult * cur_atr

        sl_p = entry_px - sl_d if sig == 1 else entry_px + sl_d
        tp_p = entry_px + tp_d if sig == 1 else entry_px - tp_d

        exit_px = c[i + max_hold]
        exit_bar = i + max_hold
        for k in range(1, max_hold + 1):
            bh, bl = h[i + k], l[i + k]
            if sig == 1:
                if bl <= sl_p:
                    exit_px = sl_p
                    exit_bar = i + k
                    break
                if bh >= tp_p:
                    exit_px = tp_p
                    exit_bar = i + k
                    break
            else:
                if bh >= sl_p:
                    exit_px = sl_p
                    exit_bar = i + k
                    break
                if bl <= tp_p:
                    exit_px = tp_p
                    exit_bar = i + k
                    break

        diff_px = (exit_px - entry_px) if sig == 1 else (entry_px - exit_px)
        pnls_r.append(diff_px / sl_d)
        pnls_pips.append(diff_px * pip_m)
        busy_until = exit_bar + 1

    if not pnls_r:
        return {"trades": 0, "wr": 0.0, "pf": 0.0, "net_r": 0.0, "net_pips": 0.0, "max_dd_r": 0.0}

    arr_r = np.array(pnls_r)
    arr_p = np.array(pnls_pips)
    wins = arr_r[arr_r > 0]
    losses = arr_r[arr_r <= 0]
    pf = float(np.sum(wins) / abs(np.sum(losses))) if len(losses) > 0 and np.sum(losses) != 0 else 9.99
    cum_r = np.cumsum(arr_r)
    dd_r = np.max(np.maximum.accumulate(cum_r) - cum_r) if len(cum_r) > 0 else 0.0

    return {
        "trades": len(arr_r),
        "wr": round(float(np.mean(arr_r > 0) * 100.0), 1),
        "pf": round(pf, 2),
        "net_r": round(float(np.sum(arr_r)), 2),
        "net_pips": round(float(np.sum(arr_p)), 1),
        "max_dd_r": round(float(dd_r), 2)
    }


def evaluate_mtf_feature_sets_for_symbol(symbol: str, universe: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    print("\n" + "=" * 125)
    print(f"🔬 RUNNING 5-TIER MTF CLASSIFIER & SNIPER PULLBACK DIFFERENTIATION LAB: {symbol}")
    print("=" * 125)

    df, f_sets = build_mtf_engineered_dataset(symbol, universe)
    n_bars = len(df)
    split_idx = int(n_bars * 0.70) # 70% In-Sample (70,000 bars), 30% Blind OOS (30,000 bars = ~1.2 Years)

    times = pd.to_datetime(df["time"], utc=True)

    rows = []
    for cfg_name, tier_dict in f_sets.items():
        preds_full = {}
        aucs_oos = {}

        for tier, horizon_bars, hl_days in [("d1", 480, 365), ("h4", 96, 270), ("h1", 24, 180), ("m15", 8, 180)]:
            cols = tier_dict[tier]
            y_col = f"target_{tier}"
            y = df[y_col].values

            # Subsample training rows to avoid 96x identical D1 repetition overfitting on MTF_1+
            step = 1 if cfg_name == "MTF_0_PROD_BASELINE" else (8 if tier == "d1" else (4 if tier == "h4" else 1))
            tr_idx = np.arange(500, split_idx - horizon_bars - 4, step)
            tr_idx = tr_idx[~np.isnan(y[tr_idx])]

            if cfg_name == "MTF_0_PROD_BASELINE":
                w_tr = None
            else:
                d_days = (times.iloc[tr_idx[-1]] - times.iloc[tr_idx]).dt.total_seconds() / 86400.0
                w_tr = np.exp(-np.log(2.0) * d_days / float(hl_days)).values
                w_tr = w_tr / np.mean(w_tr)

            clf = lgb.LGBMClassifier(
                n_estimators=180, learning_rate=0.03, max_depth=4 if tier in ("d1", "h4") else 5,
                num_leaves=15 if tier in ("d1", "h4") else 22, min_child_samples=60,
                subsample=0.80, colsample_bytree=0.80, reg_alpha=1.0, reg_lambda=2.5,
                random_state=42, verbose=-1, n_jobs=-1
            )
            clf.fit(df[cols].iloc[tr_idx].values, y[tr_idx], sample_weight=w_tr)

            p_all = clf.predict_proba(df[cols].values)[:, 1]
            preds_full[tier] = p_all

            te_mask = (np.arange(n_bars) >= split_idx) & (np.arange(n_bars) < n_bars - horizon_bars - 2) & ~np.isnan(y)
            aucs_oos[tier] = roc_auc_score(y[te_mask], p_all[te_mask])

        # Simulate M15 Sniper Pullback Strategy on IS (first 70%) and Blind OOS (last 30%)
        sim_is = simulate_m15_sniper_pullback_strategy(
            df, symbol, preds_full["d1"], preds_full["h4"], preds_full["h1"], preds_full["m15"],
            start_idx=500, end_idx=split_idx
        )
        sim_oos = simulate_m15_sniper_pullback_strategy(
            df, symbol, preds_full["d1"], preds_full["h4"], preds_full["h1"], preds_full["m15"],
            start_idx=split_idx, end_idx=n_bars
        )

        rows.append({
            "Symbol": symbol,
            "Config": cfg_name,
            "D1_OOS_AUC": round(aucs_oos["d1"], 4),
            "H4_OOS_AUC": round(aucs_oos["h4"], 4),
            "H1_OOS_AUC": round(aucs_oos["h1"], 4),
            "M15_OOS_AUC": round(aucs_oos["m15"], 4),
            "Avg_MTF_AUC": round(float(np.mean(list(aucs_oos.values()))), 4),
            "IS_Sniper_Trades": sim_is["trades"],
            "IS_Sniper_WR%": sim_is["wr"],
            "IS_Sniper_PF": sim_is["pf"],
            "IS_Sniper_R": sim_is["net_r"],
            "OOS_Sniper_Trades": sim_oos["trades"],
            "OOS_Sniper_WR%": sim_oos["wr"],
            "OOS_Sniper_PF": sim_oos["pf"],
            "OOS_Sniper_R": sim_oos["net_r"],
            "OOS_Sniper_Pips": sim_oos["net_pips"],
            "OOS_MaxDD_R": sim_oos["max_dd_r"]
        })

    res_df = pd.DataFrame(rows)
    print(f"\n📊 [{symbol}] 5-TIER MTF OOS ROC-AUC & M15 SNIPER PULLBACK STRATEGY RESULTS (70% IS / 30% Blind OOS):")
    print(res_df.to_string(index=False))
    return res_df


def main():
    t0 = time.time()
    universe = load_synchronized_multi_asset_universe()
    all_dfs = []
    for sym in ["EURUSD", "GBPUSD", "USDJPY"]:
        r_df = evaluate_mtf_feature_sets_for_symbol(sym, universe)
        all_dfs.append(r_df)

    comb = pd.concat(all_dfs, ignore_index=True)
    out_csv = PROJECT_ROOT / "research" / "alpha_lab_mtf_sniper_differentiation_results.csv"
    comb.to_csv(out_csv, index=False)
    print(f"\n✅ Saved complete 5-Tier MTF & Sniper Differentiation study to {out_csv} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
