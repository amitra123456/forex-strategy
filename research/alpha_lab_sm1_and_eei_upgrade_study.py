"""
Alpha Lab Phase 5C: SM1 Liquidity Sweep Swing & EEI Early Expansion Ignition Differentiation Study
==================================================================================================
Systematically tests feature engineering, first-order differentiation (Δ¹ velocity),
second-order double differentiation (Δ² acceleration/convexity), fractional differentiation,
efficiency/variance ratios, and intraday 7-pair Currency Strength (CSI) derivatives on:
  1. Sub-Engine 2: `SM1 + SM3` Institutional Liquidity Sweep Swing Engine (EURUSD, GBPUSD, USDJPY)
  2. Sub-Engine 4: `EEI` Early Expansion Ignition Engine (EURUSD, GBPUSD, USDJPY)

Evaluates both In-Sample (70%) and strict Unseen Out-of-Sample Holdout (30% = ~30,000 M15 bars, ~1.2 Years)
with realistic spreads and `enable_breakeven=False` (permanently disabled by design).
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


def extract_sm1_sweep_episodes(
    df: pd.DataFrame,
    feat_df: pd.DataFrame,
    symbol: str,
    sl_atr_mult: float,
    tp_atr_mult: float,
    max_hold: int
) -> pd.DataFrame:
    """
    Identifies all 20-bar liquidity sweep rejection candidates (Long & Short) across the M15 dataset,
    attaches direction-signed features (Base, Δ¹ Velocity, Δ² Convexity, Quant/CSI), and computes
    exact spread-adjusted Triple-Barrier outcomes (R-multiple and pips).
    """
    pip_m = PIP_MULT[symbol]
    spread_pips = 2.5 if symbol == "XAUUSD" else (0.8 if symbol == "EURUSD" else (1.0 if symbol == "GBPUSD" else 0.9))
    spread_px = spread_pips / pip_m

    h = df["high"].values
    l = df["low"].values
    c = df["close"].values
    o = df["open"].values
    v = df["volume"].values
    atr = df["atr14"].values
    hours = pd.to_datetime(df["time"], utc=True).dt.hour.values

    roll_h20 = df["high"].shift(1).rolling(20, min_periods=10).max().values
    roll_l20 = df["low"].shift(1).rolling(20, min_periods=10).min().values

    rng = np.maximum(h - l, 1e-8)
    u_wick = (h - np.maximum(o, c)) / rng
    l_wick = (np.minimum(o, c) - l) / rng
    body_rat = np.abs(c - o) / rng
    close_loc = (c - l) / rng

    records = []
    n = len(df)
    for i in range(250, n - max_hold - 2):
        # Active London + NY Core window (06:00 - 18:00 UTC for EURUSD/GBPUSD, all non-rollover for USDJPY)
        if symbol in ("EURUSD", "GBPUSD") and not (6 <= hours[i] <= 18):
            continue
        if hours[i] in (21, 22, 23):
            continue

        cur_atr = max(atr[i], 4.0 / pip_m)
        long_sweep = (l[i] < roll_l20[i]) and (c[i] > roll_l20[i]) and (l_wick[i] >= 0.22)
        short_sweep = (h[i] > roll_h20[i]) and (c[i] < roll_h20[i]) and (u_wick[i] >= 0.22)

        if not (long_sweep or short_sweep):
            continue

        d = 1 if long_sweep else -1
        sweep_depth = ((roll_l20[i] - l[i]) / cur_atr) if d == 1 else ((h[i] - roll_h20[i]) / cur_atr)

        entry_px = o[i + 1] + (spread_px if d == 1 else -spread_px)
        sl_d = sl_atr_mult * cur_atr
        tp_d = tp_atr_mult * cur_atr
        sl_p = entry_px - sl_d if d == 1 else entry_px + sl_d
        tp_p = entry_px + tp_d if d == 1 else entry_px - tp_d

        win = 0
        exit_px = c[i + max_hold]
        exit_bar = i + max_hold
        for k in range(1, max_hold + 1):
            bh, bl = h[i + k], l[i + k]
            if d == 1:
                if bl <= sl_p:
                    win = 0
                    exit_px = sl_p
                    exit_bar = i + k
                    break
                if bh >= tp_p:
                    win = 1
                    exit_px = tp_p
                    exit_bar = i + k
                    break
            else:
                if bh >= sl_p:
                    win = 0
                    exit_px = sl_p
                    exit_bar = i + k
                    break
                if bl <= tp_p:
                    win = 1
                    exit_px = tp_p
                    exit_bar = i + k
                    break

        pnl_px = (exit_px - entry_px) if d == 1 else (entry_px - exit_px)
        pnl_r = pnl_px / sl_d
        pnl_pips = pnl_px * pip_m

        records.append({
            "bar_idx": i,
            "exit_bar": exit_bar,
            "direction": d,
            "target": win,
            "pnl_r": pnl_r,
            "pnl_pips": pnl_pips,
            # Direction-invariant SM1 Base Features (signed by sweep direction d)
            "rej_wick_ratio": l_wick[i] if d == 1 else u_wick[i],
            "opp_wick_ratio": u_wick[i] if d == 1 else l_wick[i],
            "body_ratio_abs": body_rat[i],
            "dir_close_loc": close_loc[i] if d == 1 else (1.0 - close_loc[i]),
            "sweep_depth_atr": sweep_depth,
            "atr_ratio": feat_df["atr_ratio_14_96"].iloc[i],
            "dir_dist_ema50": -d * feat_df["dist_ema50_atr"].iloc[i],     # Positive = oversold below EMA50 in sweep dir
            "dir_dist_ema200": -d * feat_df["dist_ema200_atr"].iloc[i],
            "dir_mom_1h": -d * feat_df["ret_atr_3"].iloc[i],              # Stretch into the sweep
            "dir_mom_4h": -d * feat_df["ret_atr_12"].iloc[i],
            "dir_rsi14_stretch": -d * (feat_df["rsi_14"].iloc[i] - 50.0),
            "dir_rsi2_stretch": -d * (feat_df["rsi_2"].iloc[i] - 50.0),
            "dir_vwap_discount": -d * feat_df["dist_vwap_atr"].iloc[i],   # Positive = buying below VWAP / selling above VWAP
            "vol_ratio_20": feat_df["vol_ratio_20"].iloc[i],
            "dir_dist_asian": feat_df["dist_asian_l_atr"].iloc[i] if d == 1 else -feat_df["dist_asian_h_atr"].iloc[i],
            "sin_hour": feat_df["sin_hour"].iloc[i],
            "cos_hour": feat_df["cos_hour"].iloc[i],
            # First-Order Differentiation (Δ¹ Velocity) aligned with reversal direction d
            "d1_dir_rsi14_1b": d * feat_df["d1_rsi14_1b"].iloc[i],
            "d1_dir_rsi14_3b": d * feat_df["d1_rsi14_3b"].iloc[i],
            "d1_dir_rsi5_2b": d * feat_df["d1_rsi5_2b"].iloc[i],
            "d1_dir_bb_z_1b": d * feat_df["d1_bb_z_1b"].iloc[i],
            "d1_dir_ema_sp_1b": d * feat_df["d1_ema_spread_20_50_1b"].iloc[i],
            "d1_atr_ratio_2b": feat_df["d1_atr_ratio_2b"].iloc[i],
            "d1_bb_width_2b": feat_df["d1_bb_width_3b"].iloc[i],
            "d1_dir_vwap_1b": d * feat_df["d1_dist_vwap_2b"].iloc[i],
            "d1_dir_csi_1b": d * feat_df["d1_csi_diff_1b"].iloc[i],
            "d1_dir_csi_4b": d * feat_df["d1_csi_diff_4b"].iloc[i],
            # Second-Order Double Differentiation (Δ² Convexity / Climax Inflection)
            "d2_dir_price_1b": d * feat_df["d2_price_atr_1b"].iloc[i],
            "d2_dir_price_3b": d * feat_df["d2_price_atr_3b"].iloc[i],
            "d2_dir_rsi14_1b": d * feat_df["d2_rsi14_1b"].iloc[i],
            "d2_dir_rsi14_3b": d * feat_df["d2_rsi14_3b"].iloc[i],
            "d2_dir_bb_z_1b": d * feat_df["d2_bb_z_2b"].iloc[i],
            "d2_dir_vwap_1b": d * feat_df["d2_dist_vwap_2b"].iloc[i],
            "d2_dir_csi_2b": d * feat_df["d2_csi_diff_3b"].iloc[i],
            "d2_atr_ratio_2b": feat_df["d2_atr_ratio_2b"].iloc[i],
            # Advanced Quant / Regime / Microstructure
            "dir_frac_diff_04": d * feat_df["frac_diff_04"].iloc[i],
            "dir_frac_diff_06": d * feat_df["frac_diff_06"].iloc[i],
            "kaufman_er_16": feat_df["kaufman_er_16"].iloc[i],
            "kaufman_er_32": feat_df["kaufman_er_32"].iloc[i],
            "variance_ratio_16_1": feat_df["variance_ratio_16_1"].iloc[i],
            "gk_vs_atr_ratio": feat_df["gk_vs_atr_ratio"].iloc[i],
            "dir_ret_skew_24": d * feat_df["ret_skew_24"].iloc[i],
            "ret_kurt_24": feat_df["ret_kurt_24"].iloc[i],
            "dir_csi_diff_4": d * feat_df["csi_diff_4"].iloc[i],
            "dir_csi_diff_16": d * feat_df["csi_diff_16"].iloc[i],
            "dir_xau_ret_4": (d if "JPY" not in symbol else -d) * feat_df["xau_ret_4"].iloc[i],
            "inter_vwap_inflection": d * feat_df["inter_vwap_inflection"].iloc[i],
        })

    return pd.DataFrame(records)


def extract_eei_ignition_episodes(
    df: pd.DataFrame,
    feat_df: pd.DataFrame,
    symbol: str,
    sl_atr_mult: float,
    tp_atr_mult: float,
    max_hold: int
) -> pd.DataFrame:
    """
    Identifies Early Expansion Ignition (EEI) episodes where price has broken out 0.35x to 1.25x ATR
    from a recent 12-bar swing low/high with strong impulse candle anatomy, and labels whether the
    expansion reaches `tp_atr_mult` (e.g., 2.5x-3.0x ATR) before `sl_atr_mult` (1.2x-1.4x ATR).
    """
    pip_m = PIP_MULT[symbol]
    spread_pips = 2.5 if symbol == "XAUUSD" else (0.8 if symbol == "EURUSD" else (1.0 if symbol == "GBPUSD" else 0.9))
    spread_px = spread_pips / pip_m

    h = df["high"].values
    l = df["low"].values
    c = df["close"].values
    o = df["open"].values
    atr = df["atr14"].values
    hours = pd.to_datetime(df["time"], utc=True).dt.hour.values

    roll_l12 = df["low"].shift(1).rolling(12, min_periods=6).min().values
    roll_h12 = df["high"].shift(1).rolling(12, min_periods=6).max().values

    rng = np.maximum(h - l, 1e-8)
    body_signed = (c - o) / rng
    close_loc = (c - l) / rng

    records = []
    n = len(df)
    for i in range(250, n - max_hold - 2):
        if symbol in ("EURUSD", "GBPUSD") and not (7 <= hours[i] <= 18):
            continue
        if hours[i] in (21, 22, 23):
            continue

        cur_atr = max(atr[i], 4.0 / pip_m)
        dist_from_low = (c[i] - roll_l12[i]) / cur_atr
        dist_from_high = (roll_h12[i] - c[i]) / cur_atr

        long_eei = (0.35 <= dist_from_low <= 1.25) and (body_signed[i] >= 0.40) and (feat_df["ret_atr_2"].iloc[i] >= 0.30)
        short_eei = (0.35 <= dist_from_high <= 1.25) and (body_signed[i] <= -0.40) and (feat_df["ret_atr_2"].iloc[i] <= -0.30)

        if not (long_eei or short_eei):
            continue

        d = 1 if long_eei else -1
        dist_origin = dist_from_low if d == 1 else dist_from_high

        entry_px = o[i + 1] + (spread_px if d == 1 else -spread_px)
        sl_d = sl_atr_mult * cur_atr
        tp_d = tp_atr_mult * cur_atr
        sl_p = entry_px - sl_d if d == 1 else entry_px + sl_d
        tp_p = entry_px + tp_d if d == 1 else entry_px - tp_d

        win = 0
        exit_px = c[i + max_hold]
        exit_bar = i + max_hold
        for k in range(1, max_hold + 1):
            bh, bl = h[i + k], l[i + k]
            if d == 1:
                if bl <= sl_p:
                    win = 0
                    exit_px = sl_p
                    exit_bar = i + k
                    break
                if bh >= tp_p:
                    win = 1
                    exit_px = tp_p
                    exit_bar = i + k
                    break
            else:
                if bh >= sl_p:
                    win = 0
                    exit_px = sl_p
                    exit_bar = i + k
                    break
                if bl <= tp_p:
                    win = 1
                    exit_px = tp_p
                    exit_bar = i + k
                    break

        pnl_px = (exit_px - entry_px) if d == 1 else (entry_px - exit_px)
        pnl_r = pnl_px / sl_d
        pnl_pips = pnl_px * pip_m

        records.append({
            "bar_idx": i,
            "exit_bar": exit_bar,
            "direction": d,
            "target": win,
            "pnl_r": pnl_r,
            "pnl_pips": pnl_pips,
            # Base EEI Features (direction-signed)
            "dist_origin_atr": dist_origin,
            "dir_ret_1b": d * feat_df["ret_atr_1"].iloc[i],
            "dir_ret_2b": d * feat_df["ret_atr_2"].iloc[i],
            "dir_ret_4b": d * feat_df["ret_atr_3"].iloc[i],
            "dir_body": d * body_signed[i],
            "dir_close_loc": close_loc[i] if d == 1 else (1.0 - close_loc[i]),
            "dir_dist_ema20": d * feat_df["dist_ema20_atr"].iloc[i],
            "dir_dist_ema50": d * feat_df["dist_ema50_atr"].iloc[i],
            "dir_dist_ema200": d * feat_df["dist_ema200_atr"].iloc[i],
            "dir_ema_sp_20_50": d * feat_df["ema_spread_20_50_atr"].iloc[i],
            "dir_ema_sp_50_200": d * feat_df["ema_spread_50_200_atr"].iloc[i],
            "vol_ratio_20": feat_df["vol_ratio_20"].iloc[i],
            "atr_ratio": feat_df["atr_ratio_14_96"].iloc[i],
            "bb_width_atr": feat_df["bb_width_atr"].iloc[i],
            "dir_rsi14": d * (feat_df["rsi_14"].iloc[i] - 50.0),
            "dir_htf_h1_rsi": d * (feat_df["htf_h1_rsi"].iloc[i] - 50.0),
            "sin_hour": feat_df["sin_hour"].iloc[i],
            "cos_hour": feat_df["cos_hour"].iloc[i],
            # First-Order Differentiation (Δ¹ Velocity)
            "d1_dir_rsi14_1b": d * feat_df["d1_rsi14_1b"].iloc[i],
            "d1_dir_rsi14_3b": d * feat_df["d1_rsi14_3b"].iloc[i],
            "d1_dir_bb_z_1b": d * feat_df["d1_bb_z_1b"].iloc[i],
            "d1_dir_ema_sp_1b": d * feat_df["d1_ema_spread_20_50_1b"].iloc[i],
            "d1_dir_ema_sp_4b": d * feat_df["d1_ema_spread_20_50_4b"].iloc[i],
            "d1_atr_ratio_2b": feat_df["d1_atr_ratio_2b"].iloc[i],
            "d1_bb_width_2b": feat_df["d1_bb_width_3b"].iloc[i],
            "d1_adx_3b": feat_df["d1_adx14_2b"].iloc[i],
            "d1_dir_di_sp_3b": d * feat_df["d1_di_spread_2b"].iloc[i],
            "d1_dir_h1_rsi_4b": d * feat_df["d1_htf_h1_rsi_4b"].iloc[i],
            "d1_dir_csi_1b": d * feat_df["d1_csi_diff_1b"].iloc[i],
            "d1_dir_csi_4b": d * feat_df["d1_csi_diff_4b"].iloc[i],
            # Second-Order Double Differentiation (Δ² Ignition Acceleration)
            "d2_dir_price_1b": d * feat_df["d2_price_atr_1b"].iloc[i],
            "d2_dir_price_3b": d * feat_df["d2_price_atr_3b"].iloc[i],
            "d2_dir_rsi14_1b": d * feat_df["d2_rsi14_1b"].iloc[i],
            "d2_dir_rsi14_3b": d * feat_df["d2_rsi14_3b"].iloc[i],
            "d2_dir_ema_sp_2b": d * feat_df["d2_ema_spread_20_50_2b"].iloc[i],
            "d2_atr_ratio_2b": feat_df["d2_atr_ratio_2b"].iloc[i],
            "d2_dir_csi_2b": d * feat_df["d2_csi_diff_3b"].iloc[i],
            "d2_dir_h1_rsi_4b": d * feat_df["d2_htf_h1_rsi_4b"].iloc[i],
            # Advanced Quant / Efficiency / CSI
            "dir_frac_diff_04": d * feat_df["frac_diff_04"].iloc[i],
            "dir_frac_diff_06": d * feat_df["frac_diff_06"].iloc[i],
            "kaufman_er_16": feat_df["kaufman_er_16"].iloc[i],
            "d1_kaufman_er_16_4b": feat_df["d1_kaufman_er_16_4b"].iloc[i],
            "variance_ratio_16_1": feat_df["variance_ratio_16_1"].iloc[i],
            "gk_vs_atr_ratio": feat_df["gk_vs_atr_ratio"].iloc[i],
            "dir_csi_diff_1": d * feat_df["csi_diff_1"].iloc[i],
            "dir_csi_diff_4": d * feat_df["csi_diff_4"].iloc[i],
            "dir_fvg_net_8b": d * feat_df["fvg_net_8b"].iloc[i],
            "inter_csi_vel_x_er16": d * feat_df["inter_csi_vel_x_er16"].iloc[i],
            "inter_price_accel_x_vol": d * feat_df["inter_price_accel_x_vol"].iloc[i],
            "inter_squeeze_break_vel": d * feat_df["inter_squeeze_break_vel"].iloc[i],
        })

    return pd.DataFrame(records)


def evaluate_episode_configs(
    ep_df: pd.DataFrame,
    symbol: str,
    engine_name: str,
    config_dict: Dict[str, List[str]],
    split_bar_idx: int,
    top_quantile: float = 0.65
) -> pd.DataFrame:
    """
    Trains LightGBM on In-Sample episodes (`bar_idx < split_bar_idx - 32`) and evaluates
    on both In-Sample and Unseen Out-of-Sample (`bar_idx >= split_bar_idx`) episodes,
    enforcing single-position non-overlapping execution.
    """
    is_mask = ep_df["bar_idx"] < (split_bar_idx - 32)
    oos_mask = ep_df["bar_idx"] >= split_bar_idx

    y_is = ep_df.loc[is_mask, "target"].values
    y_oos = ep_df.loc[oos_mask, "target"].values

    rows = []
    for c_name, cols in config_dict.items():
        clf = lgb.LGBMClassifier(
            n_estimators=160, learning_rate=0.03, max_depth=4, num_leaves=15,
            min_child_samples=40, subsample=0.80, colsample_bytree=0.80,
            reg_alpha=1.0, reg_lambda=2.5, random_state=42, verbose=-1, n_jobs=-1
        )
        clf.fit(ep_df.loc[is_mask, cols].values, y_is)

        p_is = clf.predict_proba(ep_df.loc[is_mask, cols].values)[:, 1]
        p_oos = clf.predict_proba(ep_df.loc[oos_mask, cols].values)[:, 1]

        oos_auc = roc_auc_score(y_oos, p_oos) if len(np.unique(y_oos)) > 1 else 0.50
        thr = float(np.quantile(p_is, top_quantile))

        def _sim_non_overlapping(sub_df: pd.DataFrame, probs: np.ndarray, cutoff: float):
            r_list, p_list = [], []
            busy_until = -1
            for idx_pos, (_, row) in enumerate(sub_df.iterrows()):
                if probs[idx_pos] < cutoff:
                    continue
                if row["bar_idx"] < busy_until:
                    continue
                r_list.append(row["pnl_r"])
                p_list.append(row["pnl_pips"])
                busy_until = row["exit_bar"] + 1
            if not r_list:
                return {"trades": 0, "wr": 0.0, "pf": 0.0, "net_r": 0.0, "net_pips": 0.0, "max_dd_r": 0.0}
            ar = np.array(r_list)
            ap = np.array(p_list)
            w = ar[ar > 0]
            l = ar[ar <= 0]
            pf = float(np.sum(w) / abs(np.sum(l))) if len(l) > 0 and np.sum(l) != 0 else 9.99
            cum = np.cumsum(ar)
            dd = np.max(np.maximum.accumulate(cum) - cum) if len(cum) > 0 else 0.0
            return {
                "trades": len(ar),
                "wr": round(float(np.mean(ar > 0) * 100.0), 1),
                "pf": round(pf, 2),
                "net_r": round(float(np.sum(ar)), 2),
                "net_pips": round(float(np.sum(ap)), 1),
                "max_dd_r": round(float(dd), 2)
            }

        sim_is = _sim_non_overlapping(ep_df.loc[is_mask], p_is, thr)
        sim_oos = _sim_non_overlapping(ep_df.loc[oos_mask], p_oos, thr)

        rows.append({
            "Symbol": symbol,
            "Engine": engine_name,
            "Config": c_name,
            "Feats": len(cols),
            "OOS_AUC": round(oos_auc, 4),
            "IS_Trades": sim_is["trades"],
            "IS_WR%": sim_is["wr"],
            "IS_PF": sim_is["pf"],
            "IS_NetR": sim_is["net_r"],
            "OOS_Trades": sim_oos["trades"],
            "OOS_WR%": sim_oos["wr"],
            "OOS_PF": sim_oos["pf"],
            "OOS_NetR": sim_oos["net_r"],
            "OOS_Pips": sim_oos["net_pips"],
            "OOS_MaxDD_R": sim_oos["max_dd_r"]
        })

    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    universe = load_synchronized_multi_asset_universe()
    all_dfs = []

    sm1_base = [
        "rej_wick_ratio", "opp_wick_ratio", "body_ratio_abs", "dir_close_loc",
        "sweep_depth_atr", "atr_ratio", "dir_dist_ema50", "dir_dist_ema200",
        "dir_mom_1h", "dir_mom_4h", "dir_rsi14_stretch", "dir_rsi2_stretch",
        "dir_vwap_discount", "vol_ratio_20", "dir_dist_asian", "sin_hour", "cos_hour"
    ]
    sm1_d1 = [
        "d1_dir_rsi14_1b", "d1_dir_rsi14_3b", "d1_dir_rsi5_2b", "d1_dir_bb_z_1b",
        "d1_dir_ema_sp_1b", "d1_atr_ratio_2b", "d1_bb_width_2b", "d1_dir_vwap_1b",
        "d1_dir_csi_1b", "d1_dir_csi_4b"
    ]
    sm1_d2 = [
        "d2_dir_price_1b", "d2_dir_price_3b", "d2_dir_rsi14_1b", "d2_dir_rsi14_3b",
        "d2_dir_bb_z_1b", "d2_dir_vwap_1b", "d2_dir_csi_2b", "d2_atr_ratio_2b"
    ]
    sm1_quant = [
        "dir_frac_diff_04", "dir_frac_diff_06", "kaufman_er_16", "kaufman_er_32",
        "variance_ratio_16_1", "gk_vs_atr_ratio", "dir_ret_skew_24", "ret_kurt_24",
        "dir_csi_diff_4", "dir_csi_diff_16", "dir_xau_ret_4", "inter_vwap_inflection"
    ]

    eei_base = [
        "dist_origin_atr", "dir_ret_1b", "dir_ret_2b", "dir_ret_4b", "dir_body",
        "dir_close_loc", "dir_dist_ema20", "dir_dist_ema50", "dir_dist_ema200",
        "dir_ema_sp_20_50", "dir_ema_sp_50_200", "vol_ratio_20", "atr_ratio",
        "bb_width_atr", "dir_rsi14", "dir_htf_h1_rsi", "sin_hour", "cos_hour"
    ]
    eei_d1 = [
        "d1_dir_rsi14_1b", "d1_dir_rsi14_3b", "d1_dir_bb_z_1b", "d1_dir_ema_sp_1b",
        "d1_dir_ema_sp_4b", "d1_atr_ratio_2b", "d1_bb_width_2b", "d1_adx_3b",
        "d1_dir_di_sp_3b", "d1_dir_h1_rsi_4b", "d1_dir_csi_1b", "d1_dir_csi_4b"
    ]
    eei_d2 = [
        "d2_dir_price_1b", "d2_dir_price_3b", "d2_dir_rsi14_1b", "d2_dir_rsi14_3b",
        "d2_dir_ema_sp_2b", "d2_atr_ratio_2b", "d2_dir_csi_2b", "d2_dir_h1_rsi_4b"
    ]
    eei_quant = [
        "dir_frac_diff_04", "dir_frac_diff_06", "kaufman_er_16", "d1_kaufman_er_16_4b",
        "variance_ratio_16_1", "gk_vs_atr_ratio", "dir_csi_diff_1", "dir_csi_diff_4",
        "dir_fvg_net_8b", "inter_csi_vel_x_er16", "inter_price_accel_x_vol", "inter_squeeze_break_vel"
    ]

    for sym in ["EURUSD", "GBPUSD", "USDJPY"]:
        print("\n" + "=" * 125)
        print(f"🔬 RUNNING SM1 SWING & EEI EARLY EXPANSION IGNITION DIFFERENTIATION LAB: {sym}")
        print("=" * 125)

        df, feat_df, _ = build_full_alpha_feature_blocks(sym, universe)
        split_idx = int(len(df) * 0.70)

        # 1. SM1 Liquidity Sweep Swing Engine
        sm_sl, sm_tp, sm_hold = (1.2, 2.0, 32) if sym == "EURUSD" else ((1.1, 2.8, 48) if sym == "GBPUSD" else (1.5, 2.2, 36))
        sm1_ep = extract_sm1_sweep_episodes(df, feat_df, sym, sl_atr_mult=sm_sl, tp_atr_mult=sm_tp, max_hold=sm_hold)

        sm1_configs = {
            "1. SM1_0_PROD_BASELINE": sm1_base,
            "2. SM1_1_ADD_DIFF1_VELOCITY (Δ¹)": sm1_base + sm1_d1,
            "3. SM1_2_ADD_DIFF2_CONVEXITY (Δ¹+Δ²)": sm1_base + sm1_d1 + sm1_d2,
            "4. SM1_3_FULL_QUANT_CSI_FRACDIFF": sm1_base + sm1_d1 + sm1_d2 + sm1_quant,
        }
        sm1_res = evaluate_episode_configs(sm1_ep, sym, "SM1_SWING", sm1_configs, split_idx, top_quantile=0.65)
        print(f"\n📊 [{sym}] SM1 SWING ENGINE ABLATION & DIFFERENTIATION RESULTS (70% IS / 30% Blind OOS):")
        print(sm1_res.to_string(index=False))
        all_dfs.append(sm1_res)

        # 2. EEI Early Expansion Ignition Engine
        eei_sl, eei_tp, eei_hold = (1.2, 2.0, 24) if sym == "EURUSD" else ((1.2, 3.0, 24) if sym == "GBPUSD" else (1.4, 3.5, 24))
        eei_ep = extract_eei_ignition_episodes(df, feat_df, sym, sl_atr_mult=eei_sl, tp_atr_mult=eei_tp, max_hold=eei_hold)

        eei_configs = {
            "1. EEI_0_PROD_BASELINE": eei_base,
            "2. EEI_1_ADD_DIFF1_VELOCITY (Δ¹)": eei_base + eei_d1,
            "3. EEI_2_ADD_DIFF2_ACCELERATION (Δ¹+Δ²)": eei_base + eei_d1 + eei_d2,
            "4. EEI_3_FULL_QUANT_CSI_FRACDIFF": eei_base + eei_d1 + eei_d2 + eei_quant,
        }
        eei_res = evaluate_episode_configs(eei_ep, sym, "EEI_IGNITION", eei_configs, split_idx, top_quantile=0.68)
        print(f"\n📊 [{sym}] EEI EARLY EXPANSION IGNITION ABLATION & DIFFERENTIATION RESULTS (70% IS / 30% Blind OOS):")
        print(eei_res.to_string(index=False))
        all_dfs.append(eei_res)

    comb = pd.concat(all_dfs, ignore_index=True)
    out_csv = PROJECT_ROOT / "research" / "alpha_lab_sm1_eei_differentiation_results.csv"
    comb.to_csv(out_csv, index=False)
    print(f"\n✅ Saved complete SM1 & EEI Differentiation study to {out_csv} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
