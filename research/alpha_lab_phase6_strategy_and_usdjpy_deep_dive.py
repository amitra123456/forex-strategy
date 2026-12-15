"""
Alpha Lab Phase 6: Dedicated USD/JPY Live Model Upgrade & Strategy Execution Layer Optimization
===============================================================================================
1. Audits and upgrades the exact live `USDJPY_M1.joblib` (38 features) and `USDJPY_M3.joblib` (28 features)
   used in `trading/usdjpy_bot.py`:
   - Removes non-stationary raw levels (`us_10y`, `us_2y`, `vix`, `dxy`) and dead features (`sofr_12m`, `us_surprise`)
   - Modifies unsigned M3 features into direction-signed tailwinds (`dir * usd_vs_jpy_driver`, `dir * us10y_diff_1d`)
   - Adds First-Order (Δ¹ Velocity) and Second-Order Double Differentiation (Δ² Acceleration) of `usd_vs_jpy_driver`,
     `jpy_broad_ret_4b`, RSI, EMA spreads, plus Fractional Differentiation (`frac_diff_04`, `frac_diff_06`),
     Variance Ratio (`variance_ratio_16_1`), and Intraday Risk-Carry (`intraday_risk_carry_96`).
2. Executes the Phase 6 Strategy & Execution Layer Ablation across EURUSD, GBPUSD, and USDJPY:
   - Compares Raw M1+M3 vs. + Differentiated M1 Velocity Gate (Δ¹ P_M1 >= 0) vs. + Differentiated H1/H4 MTF
     Overlay vs. + Session Microstructure Shield vs. + 2-Tier Rolling Alpha Conviction Exit (with
     `enable_breakeven=False` permanently enforced).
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
from sklearn.metrics import roc_auc_score, accuracy_score

from research.alpha_lab_feature_matrix import (
    load_synchronized_multi_asset_universe,
    build_full_alpha_feature_blocks,
    build_orthogonal_m3_features,
    PIP_MULT
)
from research.alpha_lab_causal_m1_m3_walkforward import (
    add_intraday_synthetic_macro_and_derivatives,
    get_causal_prod_baseline_features,
    build_triple_barrier_labels
)


def build_usdjpy_live_bot_features(df: pd.DataFrame, feat_df: pd.DataFrame, synth_df: pd.DataFrame, universe: Dict[str, pd.DataFrame]) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    """
    Reconstructs the exact 38-feature `USDJPY_M1` and 28-feature `USDJPY_M3` matrix from `trading/usdjpy_bot.py`
    and builds progressive pruned, modified, and differentiated (Δ¹ + Δ²) upgrades.
    """
    out = pd.DataFrame(index=df.index)
    t_grid = pd.DataFrame({"time": df["time"]}, index=df.index)

    def _align_c(sym_name: str) -> pd.Series:
        if sym_name not in universe:
            return pd.Series(df["close"].values, index=df.index)
        sub = universe[sym_name][["time", "close"]].sort_values("time")
        return pd.merge_asof(t_grid, sub, on="time", direction="backward")["close"].ffill().bfill()

    c = df["close"]
    h = df["high"]
    l = df["low"]
    o = df["open"]
    atr = df["atr14"].clip(lower=0.03)

    c_ej = _align_c("EURJPY")
    c_gj = _align_c("GBPJPY")
    c_eu = _align_c("EURUSD")
    c_gu = _align_c("GBPUSD")
    c_au = _align_c("AUDUSD")
    c_aj = c_au * c  # Synthetic AUDJPY = AUDUSD * USDJPY

    for w in [1, 2, 3, 5, 8, 12, 16]:
        out[f"ret_{w}"] = c.pct_change(w).fillna(0.0)

    out["rsi_14"] = feat_df["rsi_14"]
    for span in [20, 50, 100, 200]:
        out[f"dist_ema{span}_atr"] = feat_df[f"dist_ema{span}_atr"]
    out["ema_spread_20_50"] = feat_df["ema_spread_20_50_atr"]
    out["ema_spread_50_200"] = feat_df["ema_spread_50_200_atr"]

    rng = (h - l).clip(lower=1e-6)
    out["candle_body_ratio"] = (c - o).abs() / rng
    out["upper_wick_ratio"] = (h - np.maximum(o, c)) / rng
    out["lower_wick_ratio"] = (np.minimum(o, c) - l) / rng
    out["close_loc"] = (c - l) / rng
    out["atr_ratio"] = feat_df["atr_ratio_14_96"]
    out["sin_hour"] = feat_df["sin_hour"]
    out["cos_hour"] = feat_df["cos_hour"]
    out["day_of_week"] = feat_df["day_of_week"]

    # Cross-asset JPY & USD Baskets
    out["jpy_broad_ret_4b"] = ((c_ej.pct_change(4) + c_gj.pct_change(4) + c_aj.pct_change(4)) / 3.0).fillna(0.0)
    out["dxy_ex_jpy_ret_4b"] = (-(c_eu.pct_change(4) * 0.6 + c_gu.pct_change(4) * 0.4)).fillna(0.0)
    out["usd_vs_jpy_driver"] = out["dxy_ex_jpy_ret_4b"] - out["jpy_broad_ret_4b"]

    # Tokyo Fix & Gotobi
    dt = pd.to_datetime(df["time"], utc=True)
    utc_hours = dt.dt.hour
    utc_mins = dt.dt.minute
    total_utc_mins = utc_hours * 60 + utc_mins
    fix_utc_min = 55
    mins_to_fix = np.where(total_utc_mins <= fix_utc_min, fix_utc_min - total_utc_mins, (1440 - total_utc_mins) + fix_utc_min)
    out["mins_to_tokyo_fix"] = np.clip(mins_to_fix, 0, 720)

    jst_time = dt + pd.Timedelta(hours=9)
    jst_day = jst_time.dt.day
    jst_dow = jst_time.dt.dayofweek
    is_gotobi = jst_day.isin([5, 10, 15, 20, 25, 30]) | ((jst_dow == 4) & (jst_day + 1).isin([5, 10, 15, 20, 25, 30])) | ((jst_dow == 4) & (jst_day + 2).isin([5, 10, 15, 20, 25, 30]))
    out["gotobi_day"] = is_gotobi.astype(int)
    out["pre_tokyo_fix_ret"] = ((c - c.shift(16)) / atr).fillna(0.0)

    round_50p = np.round(c / 0.50) * 0.50
    out["round_number_dist"] = (c - round_50p).abs() * 100.0
    out["dist_to_zone"] = (158.00 - c) / atr
    out["zone_regime"] = np.where(c >= 157.00, 1, 0)

    two_bar_drop = (c.shift(2) - c) / atr
    jpy_spike = (two_bar_drop >= 3.0).astype(int).values
    spike_indices = np.where(jpy_spike == 1)[0]
    mins_since_spike = np.full(len(df), 1440.0)
    for idx in spike_indices:
        end_idx = min(len(df), idx + 96)
        elapsed = np.arange(0, end_idx - idx) * 15.0
        mins_since_spike[idx:end_idx] = np.minimum(mins_since_spike[idx:end_idx], elapsed)
    out["mins_since_spike"] = mins_since_spike

    # Strict 1-day lagged daily macro from 15m_system/data/raw/macro_daily.csv
    macro_path = PROJECT_ROOT / "15m_system" / "data" / "raw" / "macro_daily.csv"
    if macro_path.exists():
        m_df = pd.read_csv(macro_path)
        m_df["Date"] = pd.to_datetime(m_df["Date"], utc=True)
        m_df.sort_values("Date", inplace=True)
        m_df["us10y_diff_1d"] = m_df["us_10y"].diff()
        m_df["us2y_diff_1d"] = m_df["us_2y"].diff()
        m_df["yield_curve_2_10"] = m_df["us_10y"] - m_df["us_2y"]
        m_df["yield_curve_diff_1d"] = m_df["yield_curve_2_10"].diff()
        m_df["vix_diff_1d"] = m_df["vix"].diff()
        m_df["dxy_diff_1d"] = m_df["dxy"].pct_change()
        # Stationary 60-day Z-scores instead of raw non-stationary levels
        m_df["us10y_z60"] = (m_df["us_10y"] - m_df["us_10y"].rolling(60, min_periods=10).mean()) / (m_df["us_10y"].rolling(60, min_periods=10).std() + 1e-6)
        m_df["yc_2_10_z60"] = (m_df["yield_curve_2_10"] - m_df["yield_curve_2_10"].rolling(60, min_periods=10).mean()) / (m_df["yield_curve_2_10"].rolling(60, min_periods=10).std() + 1e-6)
        m_df["vix_z60"] = (m_df["vix"] - m_df["vix"].rolling(60, min_periods=10).mean()) / (m_df["vix"].rolling(60, min_periods=10).std() + 1e-6)
        m_df["m_time"] = (m_df["Date"] + pd.Timedelta(days=1)).astype(df["time"].dtype)
        m_cols = ["m_time", "us_10y", "us_2y", "us10y_diff_1d", "us2y_diff_1d", "yield_curve_2_10", "yield_curve_diff_1d", "vix", "vix_diff_1d", "dxy", "dxy_diff_1d", "us10y_z60", "yc_2_10_z60", "vix_z60"]
        m_merged = pd.merge_asof(t_grid.sort_values("time"), m_df[m_cols].sort_values("m_time"), left_on="time", right_on="m_time", direction="backward")
        for mc in m_cols[1:]:
            out[mc] = m_merged[mc].ffill().bfill().fillna(0.0).values
    else:
        for mc in ["us_10y", "us_2y", "us10y_diff_1d", "us2y_diff_1d", "yield_curve_2_10", "yield_curve_diff_1d", "vix", "vix_diff_1d", "dxy", "dxy_diff_1d", "us10y_z60", "yc_2_10_z60", "vix_z60"]:
            out[mc] = 0.0

    # First-Order (Δ¹ Velocity) & Second-Order Double Differentiation (Δ² Acceleration) of USDJPY Drivers
    out["d1_usd_jpy_driver_1b"] = out["usd_vs_jpy_driver"].diff(1).fillna(0.0)
    out["d1_usd_jpy_driver_4b"] = out["usd_vs_jpy_driver"].diff(4).fillna(0.0)
    out["d1_jpy_broad_4b"] = out["jpy_broad_ret_4b"].diff(4).fillna(0.0)
    out["d2_usd_jpy_driver_2b"] = (out["usd_vs_jpy_driver"] - 2.0 * out["usd_vs_jpy_driver"].shift(2) + out["usd_vs_jpy_driver"].shift(4)).fillna(0.0)
    out["d2_jpy_broad_2b"] = (out["jpy_broad_ret_4b"] - 2.0 * out["jpy_broad_ret_4b"].shift(2) + out["jpy_broad_ret_4b"].shift(4)).fillna(0.0)

    # Combine with engineered blocks from feat_df & synth_df
    for col in feat_df.columns:
        if col not in out.columns:
            out[col] = feat_df[col].values
    for col in synth_df.columns:
        if col not in out.columns:
            out[col] = synth_df[col].values

    prod_38 = [
        'ret_1', 'ret_2', 'ret_3', 'ret_5', 'ret_8', 'ret_12', 'ret_16', 'rsi_14',
        'dist_ema20_atr', 'dist_ema50_atr', 'dist_ema100_atr', 'dist_ema200_atr',
        'ema_spread_20_50', 'ema_spread_50_200', 'candle_body_ratio', 'upper_wick_ratio',
        'lower_wick_ratio', 'close_loc', 'atr_ratio', 'sin_hour', 'cos_hour', 'day_of_week',
        'jpy_broad_ret_4b', 'dxy_ex_jpy_ret_4b', 'usd_vs_jpy_driver', 'mins_to_tokyo_fix',
        'gotobi_day', 'pre_tokyo_fix_ret', 'round_number_dist', 'dist_to_zone', 'zone_regime',
        'mins_since_spike', 'us_10y', 'us_2y', 'us10y_diff_1d', 'us2y_diff_1d', 'yield_curve_2_10', 'vix'
    ]
    # Remove raw non-stationary levels ('us_10y', 'us_2y', 'yield_curve_2_10', 'vix', 'dist_to_zone') and replace with stationary Z-scores
    pruned_stationary_35 = [
        c for c in prod_38 if c not in ('us_10y', 'us_2y', 'yield_curve_2_10', 'vix', 'dist_to_zone')
    ] + ['us10y_z60', 'yc_2_10_z60', 'vix_z60']

    diff1_addons = [
        "d1_usd_jpy_driver_1b", "d1_usd_jpy_driver_4b", "d1_jpy_broad_4b",
        "d1_rsi14_1b", "d1_rsi14_3b", "d1_ema_spread_20_50_4b", "d1_atr_ratio_2b",
        "d1_csi_diff_4b", "d1_synth_dxy_4b", "d1_risk_carry_4b"
    ]
    diff2_addons = [
        "d2_usd_jpy_driver_2b", "d2_jpy_broad_2b", "d2_price_atr_1b", "d2_price_atr_3b",
        "d2_rsi14_3b", "d2_ema_spread_20_50_2b", "d2_csi_diff_3b", "d2_synth_dxy_2b"
    ]
    quant_addons = [
        "frac_diff_04", "frac_diff_06", "variance_ratio_16_1", "kaufman_er_16", "kaufman_er_32",
        "intraday_risk_carry_96", "synth_dxy_ret_96", "fx_vs_synth_dxy_div_16",
        "sweep_high_decay", "sweep_low_decay", "dist_vwap_atr", "gk_vs_atr_ratio", "ret_skew_24"
    ]

    specs = {
        "1. USDJPY_LIVE_PROD_38 (Raw Macro Levels)": prod_38,
        "2. USDJPY_PRUNED_STATIONARY_36 (Remove Raw Levels)": pruned_stationary_35,
        "3. USDJPY_STATIONARY + DIFF1_VELOCITY (Δ¹)": pruned_stationary_35 + diff1_addons,
        "4. USDJPY_STATIONARY + DIFF1 + DIFF2 (Δ¹+Δ²)": pruned_stationary_35 + diff1_addons + diff2_addons,
        "5. USDJPY_FULL_CHAMPION (Δ¹+Δ²+FracDiff+RiskCarry)": pruned_stationary_35 + diff1_addons + diff2_addons + quant_addons,
    }
    return out, specs


def simulate_enhanced_strategy_execution(
    df: pd.DataFrame,
    feat_df: pd.DataFrame,
    symbol: str,
    p_m1: np.ndarray,
    p_m3_l: np.ndarray,
    p_m3_s: np.ndarray,
    start_idx: int,
    end_idx: int,
    sl_atr_mult: float,
    tp_atr_mult: float,
    max_hold: int,
    long_thr: float,
    short_thr: float,
    m3_thr: float,
    require_m1_vel_rise: bool = False,
    require_htf_trend_shield: bool = False,
    require_session_shield: bool = False,
    enable_2tier_alpha_exit: bool = False
) -> Dict[str, float]:
    """
    Simulates M1 + Orthogonal M3 trading with progressive execution-layer enhancements:
      1. Pre-entry M1 Conviction Velocity filter (`Δ¹ P_M1 >= 0` in trade direction)
      2. Differentiated H1/H4 Trend & Exhaustion Shield
      3. Session Microstructure Shield (London Cash Open / Fix / Rollover guards)
      4. 2-Tier Rolling Alpha Conviction Exit & Hard Alpha Cut-Loss (`enable_breakeven=False` ALWAYS)
    """
    pip_m = PIP_MULT[symbol]
    spread_pips = 0.8 if symbol == "EURUSD" else (1.0 if symbol == "GBPUSD" else 0.9)
    spread_px = spread_pips / pip_m

    o = df["open"].values
    h = df["high"].values
    l = df["low"].values
    c = df["close"].values
    atr = df["atr14"].values
    hours = pd.to_datetime(df["time"], utc=True).dt.hour.values

    ema50 = feat_df["dist_ema50_atr"].values
    ema200 = feat_df["dist_ema200_atr"].values
    h1_rsi = feat_df["htf_h1_rsi"].values
    d1_h1_rsi = feat_df["d1_htf_h1_rsi_4b"].values
    csi_vel = feat_df["d1_csi_diff_4b"].values

    pnls_r, pnls_pips = [], []
    busy_until = start_idx

    for i in range(max(start_idx, 300), min(end_idx, len(df) - max_hold - 2)):
        if i < busy_until:
            continue

        hr = hours[i]
        # Global rollover blackout
        if hr in (21, 22, 23):
            continue

        if require_session_shield:
            if symbol == "EURUSD" and not (7 <= hr <= 16):
                continue
            elif symbol == "GBPUSD":
                if not (7 <= hr <= 16) or hr == 8:  # Skip 08:00 UTC London Cash Open churn
                    continue
            elif symbol == "USDJPY":
                if hr in (14, 15, 1):  # Skip London Fix & Tokyo Post-Fix churn
                    continue

        prob = p_m1[i]
        sig = 1 if prob >= long_thr else (-1 if prob <= short_thr else 0)
        if sig == 0:
            continue

        m3_p = p_m3_l[i] if sig == 1 else p_m3_s[i]
        if m3_p < m3_thr:
            continue

        # Enhancement 1: Pre-Entry M1 Probability Velocity (Δ¹ P_M1) & CSI Velocity Concordance
        if require_m1_vel_rise:
            dp_1 = (prob - p_m1[i - 1]) * sig
            dp_2 = (prob - p_m1[i - 2]) * sig
            if dp_1 < -0.005 or (dp_2 < 0 and csi_vel[i] * sig < 0):
                continue

        # Enhancement 2: Differentiated H1/EMA200 Anti-Adverse Trend & Exhaustion Shield
        if require_htf_trend_shield:
            # Block counter-trend entries when H1 RSI is strongly opposing AND accelerating against us
            if sig == 1 and (h1_rsi[i] < 44.0 and d1_h1_rsi[i] < 0) and ema200[i] < -1.0:
                continue
            if sig == -1 and (h1_rsi[i] > 56.0 and d1_h1_rsi[i] > 0) and ema200[i] > 1.0:
                continue
            # Anti-chase guard: block buying extreme overextension (> +2.8 ATR from EMA50)
            if sig * ema50[i] > 2.8:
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
            bh, bl, bc = h[i + k], l[i + k], c[i + k]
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

            # Enhancement 4: 2-Tier Rolling Alpha Conviction Exit & Hard Alpha Cut-Loss (Zero Breakeven!)
            if enable_2tier_alpha_exit and k >= 1:
                cur_pnl_px = (bc - entry_px) if sig == 1 else (entry_px - bc)
                float_r = cur_pnl_px / sl_d
                cur_p_m1 = p_m1[i + k]

                # Hard Alpha Cut-Loss if pure M1 conviction collapses (<0.41 Long / >0.59 Short) while underwater
                if float_r < -0.15 and ((sig == 1 and cur_p_m1 < 0.41) or (sig == -1 and cur_p_m1 > 0.59)):
                    exit_px = bc
                    exit_bar = i + k
                    break
                # Tier 1 Profit Lock: >= +0.80R and M1 flips adverse across 0.50
                if float_r >= 0.80 and ((sig == 1 and cur_p_m1 < 0.50) or (sig == -1 and cur_p_m1 > 0.50)):
                    exit_px = bc
                    exit_bar = i + k
                    break
                # Tier 2 Profit Decay Lock: >= +1.10R and M1 decays below 0.52 / above 0.48
                if float_r >= 1.10 and ((sig == 1 and cur_p_m1 < 0.52) or (sig == -1 and cur_p_m1 > 0.48)):
                    exit_px = bc
                    exit_bar = i + k
                    break

        diff_px = (exit_px - entry_px) if sig == 1 else (entry_px - exit_px)
        pnls_r.append(diff_px / sl_d)
        pnls_pips.append(diff_px * pip_m)
        busy_until = exit_bar + 1  # 1-bar post-exit cooldown

    if not pnls_r:
        return {"trades": 0, "wr": 0.0, "pf": 0.0, "net_r": 0.0, "net_pips": 0.0, "max_dd_r": 0.0, "sharpe": 0.0}

    ar = np.array(pnls_r)
    ap = np.array(pnls_pips)
    w = ar[ar > 0]
    ls = ar[ar <= 0]
    pf = float(np.sum(w) / abs(np.sum(ls))) if len(ls) > 0 and np.sum(ls) != 0 else 9.99
    cum = np.cumsum(ar)
    dd = np.max(np.maximum.accumulate(cum) - cum) if len(cum) > 0 else 0.0
    sharpe = float(np.mean(ar) / (np.std(ar) + 1e-9) * np.sqrt(min(len(ar), 252)))

    return {
        "trades": len(ar),
        "wr": round(float(np.mean(ar > 0) * 100.0), 1),
        "pf": round(pf, 2),
        "net_r": round(float(np.sum(ar)), 2),
        "net_pips": round(float(np.sum(ap)), 1),
        "max_dd_r": round(float(dd), 2),
        "sharpe": round(sharpe, 2)
    }


def main():
    t0 = time.time()
    universe = load_synchronized_multi_asset_universe()

    # =========================================================================
    # PART 1: DEDICATED USDJPY LIVE PRODUCTION MODEL UPGRADE (Walk-Forward OOS)
    # =========================================================================
    print("\n" + "=" * 125)
    print("🔬 PART 1: DEDICATED USD/JPY LIVE PRODUCTION MODEL (`USDJPY_M1.joblib`) PRUNING & DIFFERENTIATION")
    print("=" * 125)

    df_uj, feat_uj, blocks_uj = build_full_alpha_feature_blocks("USDJPY", universe)
    synth_uj, synth_cols_uj = add_intraday_synthetic_macro_and_derivatives(df_uj, feat_uj, "USDJPY", universe)
    uj_df, uj_specs = build_usdjpy_live_bot_features(df_uj, feat_uj, synth_uj, universe)

    n_uj = len(df_uj)
    oos_start = 60000
    step_size = 10000
    fwd_uj = df_uj["close"].shift(-8) - df_uj["close"]
    y_uj = (fwd_uj > 0).astype(float).to_numpy(copy=True)
    y_uj[np.isnan(fwd_uj)] = np.nan
    times_uj = pd.to_datetime(df_uj["time"], utc=True)

    uj_rows = []
    for c_name, cols in uj_specs.items():
        X_mat = uj_df[cols].values
        p_full = np.full(n_uj, 0.50)
        folds = [(oos_start + k * step_size, min(oos_start + (k + 1) * step_size, n_uj)) for k in range(4)]
        for f_i, (ts, te) in enumerate(folds):
            tr_idx = np.arange(300, ts - 32)
            tr_idx = tr_idx[~np.isnan(y_uj[tr_idx])]
            d_days = (times_uj.iloc[tr_idx[-1]] - times_uj.iloc[tr_idx]).dt.total_seconds() / 86400.0
            w_tr = np.exp(-np.log(2.0) * d_days / 180.0).to_numpy(copy=True)
            w_tr = w_tr / np.mean(w_tr)
            clf = lgb.LGBMClassifier(
                n_estimators=220, learning_rate=0.03, max_depth=5, num_leaves=22,
                min_child_samples=80, subsample=0.8, colsample_bytree=0.8,
                reg_alpha=1.0, reg_lambda=2.5, random_state=42, verbose=-1, n_jobs=-1
            ).fit(X_mat[tr_idx], y_uj[tr_idx], sample_weight=w_tr)
            if f_i == 0:
                p_full[:oos_start] = clf.predict_proba(X_mat[:oos_start])[:, 1]
            p_full[ts:te] = clf.predict_proba(X_mat[ts:te])[:, 1]

        mask_oos = (np.arange(n_uj) >= oos_start) & (np.arange(n_uj) < n_uj - 10) & ~np.isnan(y_uj)
        auc_oos = roc_auc_score(y_uj[mask_oos], p_full[mask_oos])
        hc_m = (p_full[mask_oos] >= 0.56) | (p_full[mask_oos] <= 0.44)
        hc_acc = float(accuracy_score(y_uj[mask_oos][hc_m], (p_full[mask_oos][hc_m] >= 0.50).astype(int))) * 100.0

        uj_rows.append({
            "Config": c_name,
            "Feats": len(cols),
            "WalkForward_OOS_AUC": round(auc_oos, 4),
            "OOS_HighConv_Acc%": round(hc_acc, 2)
        })

    print(pd.DataFrame(uj_rows).to_string(index=False))

    # =========================================================================
    # PART 2: PHASE 6 STRATEGY & EXECUTION LAYER ABLATION (EURUSD, GBPUSD, USDJPY)
    # =========================================================================
    strat_rows = []
    pair_cfgs = {
        "EURUSD": {"horizon": 10, "hl": 180, "sl": 1.5, "tp": 2.5, "hold": 16, "l_thr": 0.55, "s_thr": 0.45, "m3_thr": 0.52},
        "GBPUSD": {"horizon": 8,  "hl": 180, "sl": 1.85, "tp": 2.85, "hold": 16, "l_thr": 0.55, "s_thr": 0.45, "m3_thr": 0.52},
        "USDJPY": {"horizon": 8,  "hl": 180, "sl": 2.0, "tp": 2.8, "hold": 16, "l_thr": 0.56, "s_thr": 0.44, "m3_thr": 0.52},
    }

    for sym in ["EURUSD", "GBPUSD", "USDJPY"]:
        print("\n" + "=" * 125)
        print(f"🚀 PART 2: PHASE 6 STRATEGY & EXECUTION LAYER OPTIMIZATION: {sym}")
        print("=" * 125)

        cfg = pair_cfgs[sym]
        df, feat_df, blocks = build_full_alpha_feature_blocks(sym, universe)
        synth_df, synth_cols = add_intraday_synthetic_macro_and_derivatives(df, feat_df, sym, universe)
        m3_l_df, m3_cols = build_orthogonal_m3_features(feat_df, direction=1)
        m3_s_df, _ = build_orthogonal_m3_features(feat_df, direction=-1)

        if sym == "USDJPY":
            comb_df, uj_sp = build_usdjpy_live_bot_features(df, feat_df, synth_df, universe)
            base_cols = uj_sp["1. USDJPY_LIVE_PROD_38 (Raw Macro Levels)"]
            champ_cols = uj_sp["5. USDJPY_FULL_CHAMPION (Δ¹+Δ²+FracDiff+RiskCarry)"]
        else:
            prod_df, prod_cols = get_causal_prod_baseline_features(df, sym)
            prod_pref = [f"prod_{c}" for c in prod_cols]
            prod_df.columns = prod_pref
            comb_df = pd.concat([feat_df, synth_df, prod_df], axis=1)
            base_cols = prod_pref
            # Champion feature set: Causal Prod + Top Differentiated & Advanced Quant features
            champ_addons = [
                "frac_diff_04", "frac_diff_06", "variance_ratio_16_1", "kaufman_er_16", "kaufman_er_32",
                "intraday_risk_carry_96", "synth_dxy_ret_96", "fx_vs_synth_dxy_div_16",
                "sweep_high_decay", "sweep_low_decay", "dist_vwap_atr", "gk_vs_atr_ratio",
                "ret_skew_24", "ret_kurt_24", "d1_rsi14_3b", "d1_ema_spread_20_50_4b",
                "d1_csi_diff_4b", "d1_synth_dxy_4b", "d2_price_atr_3b", "d2_rsi14_3b", "d2_csi_diff_3b"
            ]
            champ_cols = list(dict.fromkeys(prod_pref + champ_addons))

        n_bars = len(df)
        fwd = df["close"].shift(-cfg["horizon"]) - df["close"]
        y_m1 = (fwd > 0).astype(float).to_numpy(copy=True)
        y_m1[np.isnan(fwd)] = np.nan
        times = pd.to_datetime(df["time"], utc=True)

        def _get_walkforward_probs(cols_use: List[str]):
            X_m = comb_df[cols_use].values
            p_m1_f = np.full(n_bars, 0.50)
            folds = [(oos_start + k * step_size, min(oos_start + (k + 1) * step_size, n_bars)) for k in range(4)]
            for f_i, (ts, te) in enumerate(folds):
                tr_i = np.arange(300, ts - 32)
                tr_i = tr_i[~np.isnan(y_m1[tr_i])]
                dd = (times.iloc[tr_i[-1]] - times.iloc[tr_i]).dt.total_seconds() / 86400.0
                w = np.exp(-np.log(2.0) * dd / float(cfg["hl"])).to_numpy(copy=True)
                w = w / np.mean(w)
                clf = lgb.LGBMClassifier(
                    n_estimators=220, learning_rate=0.03, max_depth=5, num_leaves=22,
                    min_child_samples=80, subsample=0.8, colsample_bytree=0.8,
                    reg_alpha=1.0, reg_lambda=2.5, random_state=42, verbose=-1, n_jobs=-1
                ).fit(X_m[tr_i], y_m1[tr_i], sample_weight=w)
                if f_i == 0:
                    p_m1_f[:oos_start] = clf.predict_proba(X_m[:oos_start])[:, 1]
                p_m1_f[ts:te] = clf.predict_proba(X_m[ts:te])[:, 1]

            t_idx, t_lbl, t_dir = build_triple_barrier_labels(
                df, sym, p_m1_f, long_thr=0.52, short_thr=0.48,
                sl_atr_mult=cfg["sl"], tp_atr_mult=cfg["tp"], max_hold=cfg["hold"]
            )
            l_v = m3_l_df[m3_cols].values
            s_v = m3_s_df[m3_cols].values
            m3_m = np.zeros((len(t_idx), len(m3_cols)))
            for kp, (bi, dv) in enumerate(zip(t_idx, t_dir)):
                m3_m[kp] = l_v[bi] if dv == 1 else s_v[bi]

            p_m3_l_f = np.full(n_bars, 0.50)
            p_m3_s_f = np.full(n_bars, 0.50)
            for f_i, (ts, te) in enumerate(folds):
                tr_m = t_idx < (ts - 32)
                tt = times.iloc[t_idx[tr_m]]
                dd = (tt.max() - tt).dt.total_seconds() / 86400.0
                w3 = np.exp(-np.log(2.0) * dd / float(cfg["hl"])).to_numpy(copy=True)
                w3 = w3 / np.mean(w3)
                clf3 = lgb.LGBMClassifier(
                    n_estimators=160, learning_rate=0.03, max_depth=4, num_leaves=15,
                    min_child_samples=60, subsample=0.8, colsample_bytree=0.8,
                    reg_alpha=1.2, reg_lambda=3.0, random_state=42, verbose=-1, n_jobs=-1
                ).fit(m3_m[tr_m], t_lbl[tr_m], sample_weight=w3)
                if f_i == 0:
                    p_m3_l_f[:oos_start] = clf3.predict_proba(l_v[:oos_start])[:, 1]
                    p_m3_s_f[:oos_start] = clf3.predict_proba(s_v[:oos_start])[:, 1]
                p_m3_l_f[ts:te] = clf3.predict_proba(l_v[ts:te])[:, 1]
                p_m3_s_f[ts:te] = clf3.predict_proba(s_v[ts:te])[:, 1]

            return p_m1_f, p_m3_l_f, p_m3_s_f

        p_m1_base, p_m3_l_base, p_m3_s_base = _get_walkforward_probs(base_cols)
        p_m1_champ, p_m3_l_champ, p_m3_s_champ = _get_walkforward_probs(champ_cols)

        stages = [
            ("1. S0_CAUSAL_PROD_BASELINE (Raw 24/5)", p_m1_base, p_m3_l_base, p_m3_s_base, False, False, False, False),
            ("2. S1_CHAMPION_FEATURES (Δ¹+Δ²+Quant+SynthMacro)", p_m1_champ, p_m3_l_champ, p_m3_s_champ, False, False, False, False),
            ("3. S2_ADD_SESSION_MICROSTRUCTURE_SHIELD", p_m1_champ, p_m3_l_champ, p_m3_s_champ, False, False, True, False),
            ("4. S3_ADD_M1_VELOCITY_GATE (Δ¹ P_M1 >= 0)", p_m1_champ, p_m3_l_champ, p_m3_s_champ, True, False, True, False),
            ("5. S4_ADD_HTF_TREND_AND_ANTI_CHASE_SHIELD", p_m1_champ, p_m3_l_champ, p_m3_s_champ, True, True, True, False),
            ("6. S5_FULL_CHAMPION (+ 2-Tier Rolling Alpha Exit)", p_m1_champ, p_m3_l_champ, p_m3_s_champ, True, True, True, True),
        ]

        sym_s_rows = []
        for s_name, pm1, pm3l, pm3s, v_gate, htf_sh, sess_sh, a_exit in stages:
            sim_is = simulate_enhanced_strategy_execution(
                df, feat_df, sym, pm1, pm3l, pm3s, 300, oos_start,
                cfg["sl"], cfg["tp"], cfg["hold"], cfg["l_thr"], cfg["s_thr"], cfg["m3_thr"],
                require_m1_vel_rise=v_gate, require_htf_trend_shield=htf_sh,
                require_session_shield=sess_sh, enable_2tier_alpha_exit=a_exit
            )
            sim_oos = simulate_enhanced_strategy_execution(
                df, feat_df, sym, pm1, pm3l, pm3s, oos_start, n_bars,
                cfg["sl"], cfg["tp"], cfg["hold"], cfg["l_thr"], cfg["s_thr"], cfg["m3_thr"],
                require_m1_vel_rise=v_gate, require_htf_trend_shield=htf_sh,
                require_session_shield=sess_sh, enable_2tier_alpha_exit=a_exit
            )
            row_d = {
                "Symbol": sym,
                "Stage": s_name,
                "IS_Trades": sim_is["trades"],
                "IS_WR%": sim_is["wr"],
                "IS_PF": sim_is["pf"],
                "IS_NetR": sim_is["net_r"],
                "IS_Pips": sim_is["net_pips"],
                "OOS_Trades": sim_oos["trades"],
                "OOS_WR%": sim_oos["wr"],
                "OOS_PF": sim_oos["pf"],
                "OOS_NetR": sim_oos["net_r"],
                "OOS_Pips": sim_oos["net_pips"],
                "OOS_MaxDD_R": sim_oos["max_dd_r"],
                "OOS_Sharpe": sim_oos["sharpe"]
            }
            sym_s_rows.append(row_d)
            strat_rows.append(row_d)

        print(pd.DataFrame(sym_s_rows).to_string(index=False))

    out_csv = PROJECT_ROOT / "research" / "alpha_lab_phase6_strategy_results.csv"
    pd.DataFrame(strat_rows).to_csv(out_csv, index=False)
    print(f"\n✅ Saved Phase 6 Strategy & USDJPY Deep-Dive results to {out_csv} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
