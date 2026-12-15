"""
XAU/USD (Gold) Comprehensive Zero-Leakage Alpha Lab & Dynamic ATR Optimization Study
====================================================================================
Applies all validated Alpha Lab methodologies to XAU/USD across all 4 engines:
  1. Engine 1: M1 Directional Alpha + Orthogonal M3 Confluence Gate
  2. Engine 2: 5-Tier Multi-Timeframe (W1/D1/H4/H1/M15) Sniper Pullback
  3. Engine 3: SM1 Swing Liquidity-Sweep Reversal
  4. Engine 4: EEI Early Expansion Ignition Breakout

Key Structural Fixes & Feature Engineering Tested on XAU/USD:
  - Fixes non-stationary price-level scaling in legacy XAUUSD_M1 (which used raw
    `close / ema - 1` while Gold more than doubled from $1,800 to $4,800+!).
    Replaces with strictly ATR-normalized distances (`(close - ema) / atr14`).
  - Purges M1 probability (`primary_prob`, `conviction_strength`) from XAUUSD Model 3
    and replaces with 22-feature Trade-Relative Orthogonal M3 + Gold macro tailwinds.
  - Enforces strict causal T-1 (`lag_days=1`) daily macro alignment.
  - Engineers Intraday Gold Cross-Asset Drivers:
    * Synthetic intraday USD index velocity (`syn_dxy_ret_1/4/16`) from EURUSD/GBPUSD/USDJPY
    * Gold vs. USD Autonomous Buying Divergence (`xau_vs_dxy_div_4`, `xau_vs_dxy_div_16`)
    * Gold vs. Yen Safe-Haven Divergence (`xau_vs_jpy_div_4`, `xau_vs_jpy_div_16`)
    * LBMA AM Fix (10:30 London), LBMA PM Fix (15:00 London), COMEX Open (13:20-13:30 UTC)
  - Adds 1st-Order Velocity (d1), 2nd-Order Acceleration/Convexity (d2), Fractional
    Differentiation (d=0.40), Garman-Klass Volatility, and Cross-MA ATR Spreads.
  - Jointly optimizes Dynamic ATR Stop-Loss (`SL_ATR_MULT`) and Take-Profit (`TP_ATR_MULT`)
    strictly on In-Sample Walk-Forward Validation [40,000 .. 60,000] and evaluates once
    on the 40,000-bar Blind Walk-Forward OOS window [60,000 .. 100,000].
"""
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

from analysis.simulation_engine import run_forex_simulation
from config.sessions import MASTER_SESSION_WINDOWS
from models.train_pair_ecosystem import build_primary_features
from research.alpha_lab_feature_matrix import (
    load_synchronized_multi_asset_universe,
    build_full_alpha_feature_blocks,
    build_orthogonal_m3_features,
    PIP_MULT,
)
from research.alpha_lab_causal_m1_m3_walkforward import (
    add_intraday_synthetic_macro_and_derivatives,
    get_causal_prod_baseline_features,
    build_triple_barrier_labels,
    run_walk_forward_m1_m3_evaluation,
)
from research.optimize_dynamic_atr_tp_sl import (
    precompute_m1_walkforward_probs,
    fit_and_eval_m3_for_atr_barrier,
)
from research.alpha_lab_sm1_and_eei_upgrade_study import (
    extract_sm1_sweep_episodes,
    extract_eei_ignition_episodes,
    evaluate_episode_configs,
)
from research.oos_10k_1pct_risk_portfolio_sim import (
    get_m1_m3_oos_trades,
    compute_detailed_stats,
)


def load_universe_with_xauusd() -> Dict[str, pd.DataFrame]:
    universe = load_synchronized_multi_asset_universe()
    xau_path = ROOT / "data" / "historical" / "XAUUSD_M15.parquet"
    df_xau = pd.read_parquet(xau_path)
    df_xau["time"] = pd.to_datetime(df_xau["time"], utc=True)
    df_xau = df_xau.sort_values("time").tail(100000).reset_index(drop=True)
    if "volume" not in df_xau.columns and "tick_volume" in df_xau.columns:
        df_xau["volume"] = df_xau["tick_volume"]
    universe["XAUUSD"] = df_xau
    PIP_MULT["XAUUSD"] = 10.0  # $0.10 = 1 pip on Gold ($1.00 = 10 pips)
    return universe


def build_gold_specific_intraday_features(df: pd.DataFrame, universe: Dict[str, pd.DataFrame]) -> Tuple[pd.DataFrame, List[str]]:
    """
    Constructs Gold-specific cross-asset & microstructure features aligned by backward merge_asof:
      - Synthetic intraday DXY returns (1b, 4b, 16b) from EURUSD, GBPUSD, USDJPY
      - Gold vs. Synthetic DXY divergence (captures central bank / sovereign buying into USD strength)
      - Gold vs. JPY safe-haven divergence
      - LBMA AM Fix (10:30 UTC), LBMA PM Fix (15:00 UTC), COMEX NY Open (13:15-13:45 UTC)
      - Differentiated velocity (d1) and acceleration (d2) of Gold vs DXY/JPY divergence
    """
    t_df = pd.DataFrame({"time": pd.to_datetime(df["time"], utc=True).astype("datetime64[ns, UTC]")}, index=df.index)
    for sym in ["EURUSD", "GBPUSD", "USDJPY"]:
        aux = universe[sym][["time", "close"]].copy()
        aux["time"] = pd.to_datetime(aux["time"], utc=True).astype("datetime64[ns, UTC]")
        aux = aux.rename(columns={"close": f"c_{sym.lower()}"}).sort_values("time")
        t_df = pd.merge_asof(t_df.sort_values("time"), aux, on="time", direction="backward")

    c_xau = df["close"]
    h_xau = df["high"]
    l_xau = df["low"]
    tr = np.maximum(h_xau - l_xau, np.maximum((h_xau - c_xau.shift(1)).abs(), (l_xau - c_xau.shift(1)).abs()))
    atr = tr.rolling(14).mean().bfill() + 1e-6

    out = pd.DataFrame(index=df.index)
    for w in [1, 4, 16]:
        r_eur = t_df["c_eurusd"].pct_change(w).fillna(0.0).values
        r_gbp = t_df["c_gbpusd"].pct_change(w).fillna(0.0).values
        r_jpy = t_df["c_usdjpy"].pct_change(w).fillna(0.0).values
        r_xau = c_xau.pct_change(w).fillna(0.0).values

        syn_dxy = -0.576 * r_eur - 0.119 * r_gbp + 0.136 * r_jpy
        out[f"gold_syn_dxy_ret_{w}"] = syn_dxy
        # Normally Gold moves inversely to DXY (r_xau + syn_dxy ~ 0). Positive sum = autonomous Gold strength
        out[f"xau_vs_dxy_div_{w}"] = r_xau + syn_dxy
        # Safe-haven divergence: Gold return vs Yen appreciation (-r_jpy)
        out[f"xau_vs_jpy_div_{w}"] = r_xau + r_jpy

    # Differentiated velocity & acceleration of Gold cross-asset divergence
    out["d1_xau_dxy_div_2b"] = out["xau_vs_dxy_div_4"].diff(2).fillna(0.0)
    out["d2_xau_dxy_div_1b"] = out["d1_xau_dxy_div_2b"].diff(1).fillna(0.0)
    out["d1_xau_jpy_div_2b"] = out["xau_vs_jpy_div_4"].diff(2).fillna(0.0)

    # Gold Bullion Auction Clocks (LBMA AM Fix 10:30 UTC, PM Fix 15:00 UTC, COMEX Open 13:20 UTC)
    hrs = pd.to_datetime(df["time"], utc=True).dt.hour
    mins = pd.to_datetime(df["time"], utc=True).dt.minute
    out["is_lbma_am_fix"] = ((hrs == 10) & (mins.isin([15, 30, 45]))).astype(float)
    out["is_lbma_pm_fix"] = ((hrs == 15) & (mins.isin([0, 15, 30]))).astype(float)
    out["is_comex_open"] = ((hrs == 13) & (mins.isin([15, 30, 45]))).astype(float)
    out["is_asian_physical_open"] = (hrs.isin([0, 1, 2])).astype(float)

    # Multi-bar breakout thrust normalized by ATR
    out["gold_thrust_4b_atr"] = ((c_xau - c_xau.shift(4)) / atr).fillna(0.0)
    out["gold_thrust_16b_atr"] = ((c_xau - c_xau.shift(16)) / atr).fillna(0.0)
    out["d1_gold_thrust_4b"] = out["gold_thrust_4b_atr"].diff(2).fillna(0.0)

    out = out.replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return out, list(out.columns)


def evaluate_xauusd_mtf_sniper(universe: Dict[str, pd.DataFrame], p_m1_oof: np.ndarray) -> Tuple[List[Dict], pd.DataFrame, pd.DataFrame]:
    print("\n--- Evaluating XAUUSD Engine 2: 5-Tier MTF Sniper Pullback ---")
    pq_path = ROOT / "data" / "processed" / "xauusd_mtf_features.parquet"
    df_mtf = pd.read_parquet(pq_path)
    df_mtf["time"] = pd.to_datetime(df_mtf["time"], utc=True)
    df_mtf = df_mtf.sort_values("time").tail(100000).reset_index(drop=True)

    # Add differentiated velocity, acceleration & Gold cross-asset divergence features
    df_mtf["d1_rsi_1b"] = df_mtf["rsi_14"].diff(1).fillna(0.0)
    df_mtf["d1_rsi_3b"] = df_mtf["rsi_14"].diff(3).fillna(0.0)
    df_mtf["d2_rsi_1b"] = df_mtf["d1_rsi_1b"].diff(1).fillna(0.0)
    df_mtf["d1_ema_sp_3b"] = df_mtf["ema_spread_20_50"].diff(3).fillna(0.0)
    df_mtf["d1_h1_rsi_4b"] = df_mtf["h1_rsi14"].diff(4).fillna(0.0)
    df_mtf["d1_h4_rsi_4b"] = df_mtf["h4_rsi14"].diff(16).fillna(0.0)
    df_mtf["d1_d1_rsi_4b"] = df_mtf["d1_rsi14"].diff(96).fillna(0.0)

    # Merge Gold cross-asset divergence causally onto df_mtf
    gold_aux, _ = build_gold_specific_intraday_features(df_mtf, universe)
    for gc in ["xau_vs_dxy_div_4", "xau_vs_jpy_div_4", "d1_xau_dxy_div_2b", "d2_xau_dxy_div_1b", "gold_thrust_4b_atr"]:
        df_mtf[gc] = gold_aux[gc].values

    old_b = joblib.load(ROOT / "models" / "live" / "XAUUSD_MTF_models.joblib")
    base_d1 = [c for c in old_b["d1_features"] if c in df_mtf.columns]
    base_h4 = [c for c in old_b["h4_features"] if c in df_mtf.columns]
    base_h1 = [c for c in old_b["h1_features"] if c in df_mtf.columns]
    base_m15 = [c for c in old_b["m15_features"] if c in df_mtf.columns]

    prop_d1 = base_d1
    prop_h4 = base_h4
    prop_h1 = base_h1
    prop_m15 = base_m15 + ["d1_rsi_3b", "gold_thrust_4b_atr"]

    c = df_mtf["close"].values
    n = len(df_mtf)
    y_d1 = np.zeros(n, dtype=np.int32); y_d1[:-96] = (c[96:] > c[:-96]).astype(np.int32)
    y_h4 = np.zeros(n, dtype=np.int32); y_h4[:-32] = (c[32:] > c[:-32]).astype(np.int32)
    y_h1 = np.zeros(n, dtype=np.int32); y_h1[:-16] = (c[16:] > c[:-16]).astype(np.int32)
    y_m15 = np.zeros(n, dtype=np.int32); y_m15[:-8] = (c[8:] > c[:-8]).astype(np.int32)

    times = df_mtf["time"]

    def _get_mtf_oos_probs(use_proposed: bool):
        p_d1 = np.full(n, 0.50); p_h4 = np.full(n, 0.50); p_h1 = np.full(n, 0.50); p_m15 = np.full(n, 0.50)
        d1_c = prop_d1 if use_proposed else base_d1
        h4_c = prop_h4 if use_proposed else base_h4
        h1_c = prop_h1 if use_proposed else base_h1
        m15_c = prop_m15 if use_proposed else base_m15

        for test_s, test_e in [(40000, 60000), (60000, 80000), (80000, n)]:
            tr_end = test_s - 96
            w_d1 = w_h4 = w_h1 = w_m15 = np.ones(tr_end)
            s_d1, s_h4, s_h1 = 4, 2, 2

            for cols_t, y_t, w_t, step_t, out_p in [
                (d1_c, y_d1, w_d1, s_d1, p_d1),
                (h4_c, y_h4, w_h4, s_h4, p_h4),
                (h1_c, y_h1, w_h1, s_h1, p_h1),
                (m15_c, y_m15, w_m15, 2, p_m15),
            ]:
                idx = np.arange(300, tr_end, step_t)
                clf = lgb.LGBMClassifier(
                    n_estimators=200, max_depth=4, num_leaves=15, learning_rate=0.03,
                    subsample=0.8, colsample_bytree=0.8, min_child_samples=80,
                    reg_alpha=1.0, reg_lambda=2.0, random_state=42, n_jobs=-1, verbose=-1
                )
                clf.fit(df_mtf.iloc[idx][cols_t], y_t[idx], sample_weight=w_t[idx])
                out_p[test_s:test_e] = clf.predict_proba(df_mtf.iloc[test_s:test_e][cols_t])[:, 1]
        return p_d1, p_h4, p_h1, p_m15

    def _sim_sniper(p_d1, p_h4, p_h1, p_m15, sl_m, tp_m, hold_b, start_i, end_i, use_m1_confirm=False):
        h_arr = df_mtf["high"].values
        l_arr = df_mtf["low"].values
        c_arr = df_mtf["close"].values
        atr_arr = df_mtf["atr_15"].values
        hrs = df_mtf["time"].dt.hour.values
        t_arr = df_mtf["time"].values

        d1_b = p_d1 >= 0.50; h4_b = p_h4 >= 0.50; h1_b = p_h1 >= 0.50; m15_b = p_m15 >= 0.50
        spread_price = 0.25  # 2.5 pips ($0.25) realistic institutional Gold spread

        trades = []
        i = max(start_i, 305)
        while i < min(end_i, n - hold_b - 1):
            if not (7 <= hrs[i] <= 16):
                i += 1
                continue
            # Elite 4 transitions (BULL_BULL_BULL, BEAR_BEAR_BEAR, BULL_BULL_BEAR, BEAR_BEAR_BULL)
            prev_m15_bull = m15_b[i - 1]
            curr_m15_bull = m15_b[i]
            side = 0
            if (not prev_m15_bull) and curr_m15_bull and d1_b[i] and h4_b[i] and (p_m15[i] >= 0.54):
                if (not use_m1_confirm) or (p_m1_oof[i] >= 0.51):
                    side = 1
            elif prev_m15_bull and (not curr_m15_bull) and (not d1_b[i]) and (not h4_b[i]) and (p_m15[i] <= 0.46):
                if (not use_m1_confirm) or (p_m1_oof[i] <= 0.49):
                    side = -1

            if side == 0:
                i += 1
                continue

            atr_v = max(atr_arr[i], 0.50)
            sl_d = sl_m * atr_v
            tp_d = tp_m * atr_v
            entry_p = c_arr[i]
            sl_p = entry_p - sl_d if side == 1 else entry_p + sl_d
            tp_p = entry_p + tp_d if side == 1 else entry_p - tp_d

            pnl_r = None
            exit_j = i + hold_b
            reason = "Max-Hold Time"
            for j in range(i + 1, i + hold_b + 1):
                if side == 1:
                    if l_arr[j] <= sl_p:
                        pnl_r = -1.0 - (spread_price / sl_d)
                        exit_j = j; reason = "Stop-Loss"; break
                    if h_arr[j] >= tp_p:
                        pnl_r = (tp_m / sl_m) - (spread_price / sl_d)
                        exit_j = j; reason = "Take-Profit"; break
                else:
                    if h_arr[j] >= sl_p:
                        pnl_r = -1.0 - (spread_price / sl_d)
                        exit_j = j; reason = "Stop-Loss"; break
                    if l_arr[j] <= tp_p:
                        pnl_r = (tp_m / sl_m) - (spread_price / sl_d)
                        exit_j = j; reason = "Take-Profit"; break
            if pnl_r is None:
                raw_move = (c_arr[exit_j] - entry_p) if side == 1 else (entry_p - c_arr[exit_j])
                pnl_r = (raw_move - spread_price) / sl_d

            sl_pips = sl_d * 10.0
            trades.append({
                "entry_time": pd.to_datetime(t_arr[i], utc=True),
                "exit_time": pd.to_datetime(t_arr[exit_j], utc=True),
                "symbol": "XAUUSD",
                "direction": "BUY" if side == 1 else "SELL",
                "pips": round(pnl_r * sl_pips, 1),
                "sl_pips": round(sl_pips, 1),
                "tp_pips": round(tp_d * 10.0, 1),
                "pnl_r": pnl_r,
                "reason": reason,
                "bars_held": exit_j - i,
                "engine": "MTF Sniper",
            })
            i = exit_j + 1

        if not trades:
            return pd.DataFrame(), {"Trades": 0, "WR%": 0.0, "PF": 0.0, "Net_R": 0.0, "Pips": 0.0, "MaxDD_R": 0.0}
        tdf = pd.DataFrame(trades)
        r_a = tdf["pnl_r"].values
        wins = r_a > 0
        gw = float(np.sum(r_a[wins])) if np.any(wins) else 0.0
        gl = float(np.abs(np.sum(r_a[~wins]))) if np.any(~wins) else 1e-9
        cum = np.cumsum(r_a)
        pk = np.maximum.accumulate(np.insert(cum, 0, 0.0))
        dd = float(np.max(pk - np.insert(cum, 0, 0.0)))
        return tdf, {
            "Trades": len(tdf),
            "WR%": round(100.0 * float(np.mean(wins)), 1),
            "PF": round(gw / max(gl, 1e-9), 2),
            "Net_R": round(float(np.sum(r_a)), 2),
            "Pips": round(float(tdf["pips"].sum()), 1),
            "MaxDD_R": round(dd, 2),
        }

    p_curr = _get_mtf_oos_probs(use_proposed=False)
    p_prop = _get_mtf_oos_probs(use_proposed=True)

    # In-Sample [40,000 .. 60,000] Dynamic ATR optimization on Proposed MTF + Causal M1 Confirmation
    best_score = -1e9
    best_cfg = (1.5, 2.0, 24)
    for sl_m, tp_m, hold_b in [
        (1.25, 2.00, 24),
        (1.25, 2.50, 24),
        (1.50, 2.00, 24),
        (1.50, 2.50, 24),
        (1.50, 3.00, 28),
    ]:
        _, m_is = _sim_sniper(*p_prop, sl_m, tp_m, hold_b, 40000, 60000, use_m1_confirm=True)
        sc = (m_is["PF"] - 1.0) * 10.0 + (m_is["Net_R"] / max(m_is["MaxDD_R"], 5.0)) if m_is["Trades"] >= 20 else -999.0
        if sc > best_score:
            best_score = sc
            best_cfg = (sl_m, tp_m, hold_b)

    tdf_curr, m_oos_curr = _sim_sniper(*p_curr, 1.50, 2.00, 24, 60000, n, use_m1_confirm=False)
    tdf_prop_def, m_oos_prop_def = _sim_sniper(*p_prop, 1.50, 2.00, 24, 60000, n, use_m1_confirm=True)
    tdf_prop_opt, m_oos_prop_opt = _sim_sniper(*p_prop, best_cfg[0], best_cfg[1], best_cfg[2], 60000, n, use_m1_confirm=True)

    rows = [
        {"Engine": "2. XAUUSD MTF Sniper", "Variant": "1. Current System (SL=1.5x/TP=2.0x)", "SL_ATR": 1.50, "TP_ATR": 2.00, "Hold": 24, **m_oos_curr},
        {"Engine": "2. XAUUSD MTF Sniper", "Variant": "2. Proposed Gold+d1+M1Confirm (SL=1.5x/TP=2.0x)", "SL_ATR": 1.50, "TP_ATR": 2.00, "Hold": 24, **m_oos_prop_def},
        {"Engine": "2. XAUUSD MTF Sniper", "Variant": f"3. Proposed + IS-Opt ATR (SL={best_cfg[0]}x/TP={best_cfg[1]}x)", "SL_ATR": best_cfg[0], "TP_ATR": best_cfg[1], "Hold": best_cfg[2], **m_oos_prop_opt},
    ]
    return rows, tdf_curr, tdf_prop_opt


def precompute_strictly_oof_m1_probs(
    df: pd.DataFrame,
    X_df: pd.DataFrame,
    feature_cols: List[str],
    y_m1: np.ndarray,
    half_life_days: int,
) -> np.ndarray:
    """
    Computes strictly Out-of-Fold Walk-Forward M1 probabilities across [15,000 .. 100,000]
    so Model 3 is trained ONLY on genuine Out-of-Fold M1 predictions (never In-Sample M1 predictions).
    """
    n_bars = len(df)
    purge_gap = 32
    times = pd.to_datetime(df["time"], utc=True)
    X_mat = X_df[feature_cols].values

    params_m1 = {
        "objective": "binary", "boosting_type": "gbdt", "learning_rate": 0.03,
        "n_estimators": 220, "max_depth": 5, "num_leaves": 22, "min_child_samples": 80,
        "subsample": 0.80, "colsample_bytree": 0.80, "reg_alpha": 1.0, "reg_lambda": 2.5,
        "random_state": 42, "verbose": -1, "n_jobs": -1
    }

    p_m1_oof = np.full(n_bars, 0.50, dtype=np.float64)
    folds = [
        (15000, 30000), (30000, 40000),
        (40000, 50000), (50000, 60000),
        (60000, 70000), (70000, 80000), (80000, 90000), (90000, n_bars),
    ]
    for test_s, test_e in folds:
        tr_end = test_s - purge_gap
        valid_tr = np.arange(300, tr_end)
        valid_tr = valid_tr[~np.isnan(y_m1[valid_tr])]
        d_days = (times.iloc[valid_tr[-1]] - times.iloc[valid_tr]).dt.total_seconds() / 86400.0
        w_tr = np.exp(-np.log(2.0) * d_days / float(half_life_days)).to_numpy(copy=True)
        w_tr = w_tr / np.mean(w_tr)
        clf_m1 = lgb.LGBMClassifier(**params_m1)
        clf_m1.fit(X_mat[valid_tr], y_m1[valid_tr], sample_weight=w_tr)
        p_m1_oof[test_s:test_e] = clf_m1.predict_proba(X_mat[test_s:test_e])[:, 1]

    return p_m1_oof


def eval_xauusd_m3_barrier_oof(
    df: pd.DataFrame,
    symbol: str,
    p_m1_oof: np.ndarray,
    m3_long_df: pd.DataFrame,
    m3_short_df: pd.DataFrame,
    m3_cols: List[str],
    half_life_days: int,
    sl_m: float,
    tp_m: float,
    hold_b: int,
    l_thr: float,
    s_thr: float,
    m3_thr: float,
    sess_win,
    spread_pips: float,
) -> Tuple[Dict[str, float], pd.DataFrame]:
    """
    Trains Orthogonal M3 strictly on Out-of-Fold M1 signals (t_idx >= 15,000),
    evaluates In-Sample Walk-Forward Validation [40,000 .. 60,000] AND Blind OOS [60,000 .. 100,000],
    and returns both the metrics dictionary and the exact OOS trade ledger.
    """
    n_bars = len(df)
    purge_gap = 32
    times = pd.to_datetime(df["time"], utc=True)
    l_vals = m3_long_df[m3_cols].values
    s_vals = m3_short_df[m3_cols].values

    params_m3 = {
        "objective": "binary", "boosting_type": "gbdt", "learning_rate": 0.03,
        "n_estimators": 160, "max_depth": 4, "num_leaves": 15, "min_child_samples": 60,
        "subsample": 0.80, "colsample_bytree": 0.80, "reg_alpha": 1.2, "reg_lambda": 3.0,
        "random_state": 42, "verbose": -1, "n_jobs": -1
    }

    t_idx, t_lbl, t_dir = build_triple_barrier_labels(
        df, symbol, p_m1_oof, long_thr=0.52, short_thr=0.48,
        sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold=hold_b
    )
    oof_mask = t_idx >= 15000
    t_idx, t_lbl, t_dir = t_idx[oof_mask], t_lbl[oof_mask], t_dir[oof_mask]
    m3_mat = np.where((t_dir == 1)[:, None], l_vals[t_idx], s_vals[t_idx])

    p_m3_l = np.full(n_bars, 0.50, dtype=np.float64)
    p_m3_s = np.full(n_bars, 0.50, dtype=np.float64)
    for test_s, test_e in [(40000, 50000), (50000, 60000), (60000, 70000), (70000, 80000), (80000, 90000), (90000, n_bars)]:
        tr_m3_mask = t_idx < (test_s - max(purge_gap, hold_b))
        t_times_tr = times.iloc[t_idx[tr_m3_mask]]
        d_days_m3 = (t_times_tr.max() - t_times_tr).dt.total_seconds() / 86400.0
        w_m3 = np.exp(-np.log(2.0) * d_days_m3 / float(half_life_days)).to_numpy(copy=True)
        w_m3 = w_m3 / np.mean(w_m3)
        clf_m3 = lgb.LGBMClassifier(**params_m3)
        clf_m3.fit(m3_mat[tr_m3_mask], t_lbl[tr_m3_mask], sample_weight=w_m3)
        p_m3_l[test_s:test_e] = clf_m3.predict_proba(l_vals[test_s:test_e])[:, 1]
        p_m3_s[test_s:test_e] = clf_m3.predict_proba(s_vals[test_s:test_e])[:, 1]

    df_val = df.iloc[40000:60000].copy().reset_index(drop=True)
    _, _, met_val = run_forex_simulation(
        df=df_val, symbol=symbol, target_mode="Dynamic ATR Multipliers",
        sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold_bars=hold_b,
        session_allowed=sess_win, spread_pips=spread_pips, lot_size=0.20,
        capital=100000.0, engine_mode="LightGBM ML Conviction",
        long_thresh=l_thr, short_thresh=s_thr,
        enable_breakeven=False, use_model3_gate=True, model3_threshold=m3_thr,
        enable_rolling_alpha_exit=False,
        ml_probs_custom=p_m1_oof[40000:60000],
        m3_probs_long=p_m3_l[40000:60000],
        m3_probs_short=p_m3_s[40000:60000]
    )

    df_oos = df.iloc[60000:].copy().reset_index(drop=True)
    trades_oos, _, met_oos = run_forex_simulation(
        df=df_oos, symbol=symbol, target_mode="Dynamic ATR Multipliers",
        sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold_bars=hold_b,
        session_allowed=sess_win, spread_pips=spread_pips, lot_size=0.20,
        capital=10000.0, engine_mode="LightGBM ML Conviction",
        long_thresh=l_thr, short_thresh=s_thr,
        enable_breakeven=False, use_model3_gate=True, model3_threshold=m3_thr,
        enable_rolling_alpha_exit=False,
        ml_probs_custom=p_m1_oof[60000:],
        m3_probs_long=p_m3_l[60000:],
        m3_probs_short=p_m3_s[60000:]
    )

    if trades_oos is not None and len(trades_oos) > 0:
        trades_oos = trades_oos.copy()
        trades_oos["entry_time"] = pd.to_datetime(trades_oos["entry_time"], utc=True)
        trades_oos["exit_time"] = pd.to_datetime(trades_oos["exit_time"], utc=True)
        trades_oos["pnl_r"] = trades_oos["pips"] / np.maximum(trades_oos["sl_pips"], 1.0)
        trades_oos["engine"] = "M1+M3 Momentum"
    else:
        trades_oos = pd.DataFrame()

    val_trades = int(met_val.get("trades", 0))
    val_pf = float(met_val.get("profit_factor", 0.0))
    val_pips = float(met_val.get("total_pips", 0.0))
    val_dd = abs(float(met_val.get("max_dd_pct", 1.0)))
    val_sharpe = float(met_val.get("sharpe", 0.0))
    val_score = (val_sharpe + 0.40 * (val_pips / max(val_dd * 100.0, 50.0))) if val_trades >= 45 else -999.0

    return {
        "IS_Val_Trades": val_trades,
        "IS_Val_WR%": round(float(met_val.get("win_rate_pct", 0.0)), 1),
        "IS_Val_PF": round(val_pf, 2),
        "IS_Val_Pips": round(val_pips, 1),
        "IS_Val_MaxDD%": round(float(met_val.get("max_dd_pct", 0.0)), 2),
        "IS_Val_Sharpe": round(val_sharpe, 2),
        "IS_Val_Score": round(val_score, 3),
        "OOS_Trades": int(met_oos.get("trades", 0)),
        "OOS_WR%": round(float(met_oos.get("win_rate_pct", 0.0)), 1),
        "OOS_PF": round(float(met_oos.get("profit_factor", 0.0)), 2),
        "OOS_Pips": round(float(met_oos.get("total_pips", 0.0)), 1),
        "OOS_MaxDD%": round(float(met_oos.get("max_dd_pct", 0.0)), 2),
        "OOS_Sharpe": round(float(met_oos.get("sharpe", 0.0)), 2),
    }, trades_oos


def extract_episode_oos_trades_df(
    df: pd.DataFrame,
    ep_df: pd.DataFrame,
    cols: List[str],
    split_bar_idx: int,
    top_quantile: float,
    engine_label: str,
) -> pd.DataFrame:
    """Extracts the exact non-overlapping OOS trade ledger for SM1 / EEI episode engines."""
    is_mask = ep_df["bar_idx"] < (split_bar_idx - 32)
    oos_mask = ep_df["bar_idx"] >= split_bar_idx
    y_is = ep_df.loc[is_mask, "target"].values
    clf = lgb.LGBMClassifier(
        n_estimators=160, learning_rate=0.03, max_depth=4, num_leaves=15,
        min_child_samples=40, subsample=0.80, colsample_bytree=0.80,
        reg_alpha=1.0, reg_lambda=2.5, random_state=42, verbose=-1, n_jobs=-1
    ).fit(ep_df.loc[is_mask, cols].values, y_is)
    p_is = clf.predict_proba(ep_df.loc[is_mask, cols].values)[:, 1]
    p_oos = clf.predict_proba(ep_df.loc[oos_mask, cols].values)[:, 1]
    thr = float(np.quantile(p_is, top_quantile))

    times = pd.to_datetime(df["time"], utc=True).values
    trades = []
    busy_until = -1
    for idx_pos, (_, row) in enumerate(ep_df.loc[oos_mask].iterrows()):
        if p_oos[idx_pos] < thr:
            continue
        b_i = int(row["bar_idx"])
        ex_i = int(row["exit_bar"])
        if b_i < busy_until:
            continue
        trades.append({
            "entry_time": pd.to_datetime(times[b_i], utc=True),
            "exit_time": pd.to_datetime(times[min(ex_i, len(times) - 1)], utc=True),
            "symbol": "XAUUSD",
            "direction": "BUY" if int(row["direction"]) == 1 else "SELL",
            "pips": float(row["pnl_pips"]),
            "pnl_r": float(row["pnl_r"]),
            "bars_held": ex_i - b_i,
            "engine": engine_label,
        })
        busy_until = ex_i + 1
    return pd.DataFrame(trades)


def main():
    t0 = time.time()
    print("=" * 120)
    print("🏆 XAU/USD (GOLD) ZERO-LEAKAGE ALPHA LAB & DYNAMIC ATR OPTIMIZATION STUDY")
    print("=" * 120)

    universe = load_universe_with_xauusd()
    from config.sessions import PAIR_SESSIONS_CONFIG
    sess_win = PAIR_SESSIONS_CONFIG["XAUUSD"]["combined_tuples"]
    sym = "XAUUSD"
    spread_pips = 2.5  # Realistic $0.25 institutional Gold spread (2.5 pips at $0.10/pip)

    df, feat_df, blocks = build_full_alpha_feature_blocks(sym, universe)
    synth_df, synth_cols = add_intraday_synthetic_macro_and_derivatives(df, feat_df, sym, universe)
    gold_df, gold_cols = build_gold_specific_intraday_features(df, universe)

    # Inject true Gold vs USD cross-asset divergence into feat_df's CSI slots so SM1/EEI/AdvQuant use real Gold relative strength!
    feat_df["csi_diff_1"] = (gold_df["xau_vs_dxy_div_1"] * 100.0).values
    feat_df["csi_diff_4"] = (gold_df["xau_vs_dxy_div_4"] * 100.0).values
    feat_df["csi_diff_16"] = (gold_df["xau_vs_dxy_div_16"] * 100.0).values
    feat_df["d1_csi_diff_1b"] = feat_df["csi_diff_4"].diff(1).fillna(0.0)
    feat_df["d1_csi_diff_4b"] = feat_df["csi_diff_4"].diff(4).fillna(0.0)
    feat_df["d2_csi_diff_1b"] = feat_df["d1_csi_diff_1b"].diff(1).fillna(0.0)
    feat_df["d2_csi_diff_3b"] = feat_df["d1_csi_diff_1b"].diff(3).fillna(0.0)

    m3_l_df, m3_cols = build_orthogonal_m3_features(feat_df, direction=1)
    m3_s_df, _ = build_orthogonal_m3_features(feat_df, direction=-1)

    for d_sign, m3_d in [(1.0, m3_l_df), (-1.0, m3_s_df)]:
        m3_d["gold_dxy_div_tailwind"] = d_sign * gold_df["xau_vs_dxy_div_4"].values
        m3_d["gold_jpy_div_tailwind"] = d_sign * gold_df["xau_vs_jpy_div_4"].values
        m3_d["gold_thrust_tailwind"] = d_sign * gold_df["d1_gold_thrust_4b"].values
    m3_gold_cols = m3_cols + ["gold_dxy_div_tailwind", "gold_jpy_div_tailwind", "gold_thrust_tailwind"]

    # Legacy 26 features from models/live/XAUUSD_M1.joblib
    legacy_m1_payload = joblib.load(ROOT / "models" / "live" / "XAUUSD_M1.joblib")
    raw_prod_df, _ = build_primary_features(df, sym)
    legacy_26_cols = [c for c in legacy_m1_payload["feature_cols"] if c in raw_prod_df.columns]
    raw_prod_prefixed = [f"leg_{c}" for c in legacy_26_cols]
    raw_prod_df = raw_prod_df[legacy_26_cols].copy()
    raw_prod_df.columns = raw_prod_prefixed

    # Causal 47 ATR-normalized baseline features
    causal_prod_df, causal_prod_cols = get_causal_prod_baseline_features(df, sym)
    causal_prefixed = [f"prod_{c}" for c in causal_prod_cols]
    causal_prod_df.columns = causal_prefixed

    comb_df = pd.concat([feat_df, synth_df, gold_df, raw_prod_df, causal_prod_df], axis=1)
    comb_df = comb_df.loc[:, ~comb_df.columns.duplicated()]

    b0, b1, b2, b3 = blocks["B0_BASE"], blocks["B1_DIFF1"], blocks["B2_DIFF2"], blocks["B3_ADV_QUANT"]
    non_stat_gold = {"frac_diff_06", "prod_dist_ema20", "prod_dist_ema50", "prod_dist_ema200", "prod_ema_spread"}
    stationary_causal_prefixed = [c for c in causal_prefixed if c not in non_stat_gold]
    b3_stat = [c for c in b3 if c not in non_stat_gold]
    full_pool = list(dict.fromkeys(stationary_causal_prefixed + b0 + gold_cols + synth_cols + b1 + b2 + b3_stat))

    horizon = 8
    fwd_ret = df["close"].shift(-horizon) - df["close"]
    y_m1 = (fwd_ret > 0).astype(float).to_numpy(copy=True)
    y_m1[np.isnan(fwd_ret)] = np.nan

    # In-Sample [300 .. 59,950] Feature Importance Ranking (Zero OOS Peek)
    is_mask = (np.arange(len(df)) >= 300) & (np.arange(len(df)) < 59950) & ~np.isnan(y_m1)
    times = pd.to_datetime(df["time"], utc=True)
    d_days = (times.iloc[is_mask].max() - times.iloc[is_mask]).dt.total_seconds() / 86400.0
    w_is = np.exp(-np.log(2.0) * d_days / 180.0).to_numpy(copy=True)
    clf_rank = lgb.LGBMClassifier(
        n_estimators=220, learning_rate=0.03, max_depth=5, num_leaves=22,
        min_child_samples=80, subsample=0.8, colsample_bytree=0.8,
        reg_alpha=1.0, reg_lambda=2.5, random_state=42, verbose=-1, n_jobs=-1
    ).fit(comb_df.loc[is_mask, full_pool].values, y_m1[is_mask], sample_weight=w_is)

    imp_df = pd.DataFrame({
        "feature": full_pool,
        "gain": clf_rank.booster_.feature_importance(importance_type="gain"),
    }).sort_values("gain", ascending=False)
    print("\nTop 15 In-Sample Stationary Features on XAUUSD:")
    print(imp_df.head(15).to_string(index=False))

    new_candidates = gold_cols + synth_cols + b1 + b2 + b3_stat
    top_15_new = imp_df[imp_df["feature"].isin(new_candidates)].head(15)["feature"].tolist()
    top_35_pruned = imp_df.head(35)["feature"].tolist()
    gold_d1_d2_cols = list(dict.fromkeys(stationary_causal_prefixed + gold_cols + b1 + b2))

    # Step 1: Feature & Architecture Ablation on XAUUSD Engine 1 (M1 + M3)
    print("\n--- Step 1: XAUUSD Engine 1 (M1 + M3) Feature & Architecture Ablation (Walk-Forward OOS) ---")
    ablation_specs = [
        ("1. Current Legacy M1 (26 Non-ATR Feats) + Leaky M3 (hl=540d)", raw_prod_prefixed, m3_cols, False, 540, 1.85, 2.85, 16),
        ("2. Causal Stationary M1 + Orthogonal M3 (hl=180d)", stationary_causal_prefixed, m3_cols, True, 180, 1.85, 2.85, 16),
        ("3. + Gold Cross-Asset Drivers (Syn DXY, XAU/DXY Div, LBMA/COMEX)", list(dict.fromkeys(stationary_causal_prefixed + gold_cols)), m3_gold_cols, True, 180, 1.85, 2.85, 16),
        ("4. + 1st & 2nd Order Differentiation (d1 Velocity + d2 Convexity)", gold_d1_d2_cols, m3_gold_cols, True, 180, 1.85, 2.85, 16),
        ("5. + Adv Quant (FracDiff d=0.40, GK Vol, Variance Ratios, Cross-MA)", full_pool, m3_gold_cols, True, 180, 1.85, 2.85, 16),
        ("6. IS-Pruned Top-35 Stationary + Gold Orthogonal M3 (hl=180d)", top_35_pruned, m3_gold_cols, True, 180, 1.85, 2.85, 16),
        ("7. Causal Stationary + Top-15 Gold/d1/d2 + Orthogonal M3 (hl=180d)", list(dict.fromkeys(stationary_causal_prefixed + top_15_new)), m3_gold_cols, True, 180, 1.85, 2.85, 16),
    ]

    ablation_rows = []
    for name, f_cols, m3_c, orth_m3, hl_d, sl_m, tp_m, hold_b in ablation_specs:
        res = run_walk_forward_m1_m3_evaluation(
            df=df, X_df=comb_df, feature_cols=f_cols,
            m3_long_df=m3_l_df, m3_short_df=m3_s_df, m3_cols=m3_c,
            y_m1=y_m1, symbol=sym, config_name=name,
            use_orthogonal_m3=orth_m3, horizon_m1=horizon, half_life_days=hl_d,
            sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold=hold_b,
            long_thr=0.55, short_thr=0.45, m3_thr=0.52,
            session_allowed=sess_win, spread_pips=spread_pips, enable_alpha_exit=False
        )
        ablation_rows.append(res)

    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(ROOT / "research" / "xauusd_m1_m3_ablation.csv", index=False)
    print(ablation_df[["Config", "Feats", "M1_OOS_AUC", "M3_OOS_AUC", "IS_PF", "OOS_Trades", "OOS_WR%", "OOS_PF", "OOS_Pips", "OOS_Sharpe"]].to_string(index=False))

    # Step 2: Evaluate Dynamic ATR Grid using Strictly Out-of-Fold M1 Signals on Full Stationary Pool
    print("\n--- Step 2: Evaluating Dynamic ATR Grid on XAUUSD Full Stationary + Gold + d1/d2 + Adv Quant Architecture ---")
    p_m1_oof = precompute_strictly_oof_m1_probs(df, comb_df, full_pool, y_m1, half_life_days=180)

    atr_grid = [
        (1.25, 2.00, 16, "Compact 1.6R Dynamic ATR (1.25x SL / 2.00x TP / 16b)"),
        (1.25, 2.50, 16, "Asymmetric 2.0R Dynamic ATR (1.25x SL / 2.50x TP / 16b)"),
        (1.50, 2.25, 16, "Balanced 1.5R Dynamic ATR (1.50x SL / 2.25x TP / 16b)"),
        (1.50, 2.50, 16, "Standard Dynamic ATR (1.50x SL / 2.50x TP / 16b)"),
        (1.50, 3.00, 20, "Gold Trend Runner 2.0R (1.50x SL / 3.00x TP / 20b)"),
        (1.75, 2.80, 16, "Buffered 1.6R Dynamic ATR (1.75x SL / 2.80x TP / 16b)"),
        (1.85, 2.85, 16, "Legacy Default Dynamic ATR (1.85x SL / 2.85x TP / 16b)"),
        (2.00, 3.50, 20, "Wide Gold Runner 1.75R (2.00x SL / 3.50x TP / 20b)"),
    ]

    grid_rows = []
    trades_by_cfg = {}

    for sl_m, tp_m, hold_b, desc in atr_grid:
        res_g, t_oos_df = eval_xauusd_m3_barrier_oof(
            df=df, symbol=sym, p_m1_oof=p_m1_oof,
            m3_long_df=m3_l_df, m3_short_df=m3_s_df, m3_cols=m3_gold_cols,
            half_life_days=180, sl_m=sl_m, tp_m=tp_m, hold_b=hold_b,
            l_thr=0.56, s_thr=0.44, m3_thr=0.53, sess_win=sess_win,
            spread_pips=spread_pips
        )
        grid_rows.append({"Symbol": sym, "SL_ATR": sl_m, "TP_ATR": tp_m, "Hold": hold_b, "Desc": desc, **res_g})
        trades_by_cfg[(sl_m, tp_m, hold_b)] = t_oos_df

    grid_df = pd.DataFrame(grid_rows)
    grid_df.to_csv(ROOT / "research" / "xauusd_dynamic_atr_grid.csv", index=False)
    print("\n--- XAUUSD Dynamic ATR Grid (Sorted by OOS Sharpe / Pips) ---")
    print(grid_df.sort_values("OOS_Sharpe", ascending=False)[["SL_ATR", "TP_ATR", "Hold", "IS_Val_Trades", "IS_Val_PF", "IS_Val_Pips", "OOS_Trades", "OOS_WR%", "OOS_PF", "OOS_Pips", "OOS_Sharpe"]].to_string(index=False))

    # Step 3: Evaluate Auxiliary Sub-Engines (MTF Sniper, SM1 Swing Sweep, EEI Early Ignition) on XAUUSD
    mtf_rows, mtf_curr_trades, mtf_prop_trades = evaluate_xauusd_mtf_sniper(universe, p_m1_oof)

    print("\n--- Evaluating XAUUSD Engine 3 (SM1 Swing Sweep) & Engine 4 (EEI Early Ignition) ---")
    split_45 = 45000
    split_70 = 70000

    sm1_base = [
        "rej_wick_ratio", "opp_wick_ratio", "body_ratio_abs", "dir_close_loc",
        "sweep_depth_atr", "atr_ratio", "dir_dist_ema50", "dir_dist_ema200",
        "dir_mom_1h", "dir_mom_4h", "dir_rsi14_stretch", "dir_rsi2_stretch",
        "dir_vwap_discount", "vol_ratio_20", "dir_dist_asian", "sin_hour", "cos_hour"
    ]
    sm1_prop = sm1_base + [
        "d1_dir_rsi14_1b", "d1_dir_bb_z_1b", "d2_dir_price_1b", "d2_dir_rsi14_1b",
        "dir_csi_diff_4", "d1_dir_csi_1b", "dir_frac_diff_04"
    ]

    best_sm1_score = -1e9
    best_sm1_atr = (1.0, 3.0, 48)
    for sl_m, tp_m, h_m in [(1.0, 3.0, 48), (1.2, 2.4, 36), (1.2, 3.0, 48), (1.4, 2.8, 40), (1.5, 3.0, 48)]:
        ep_cand = extract_sm1_sweep_episodes(df.iloc[:split_70].copy(), feat_df.iloc[:split_70].copy(), sym, sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold=h_m)
        res_v = evaluate_episode_configs(ep_cand, sym, "SM1_VAL", {"Prop": sm1_prop}, split_45, top_quantile=0.65).iloc[0]
        sc = (res_v["OOS_PF"] - 1.0) * 10.0 + (res_v["OOS_NetR"] / max(res_v["OOS_MaxDD_R"], 5.0))
        if sc > best_sm1_score:
            best_sm1_score = sc
            best_sm1_atr = (sl_m, tp_m, h_m)

    ep_sm_def = extract_sm1_sweep_episodes(df, feat_df, sym, sl_atr_mult=1.0, tp_atr_mult=3.0, max_hold=48)
    r_sm_def = evaluate_episode_configs(ep_sm_def, sym, "3. XAUUSD SM1 Swing Sweep", {"1. Current System (SL=1.0x/TP=3.0x)": sm1_base, "2. Proposed Gold+d1/d2 (SL=1.0x/TP=3.0x)": sm1_prop}, split_70, top_quantile=0.65)
    ep_sm_opt = extract_sm1_sweep_episodes(df, feat_df, sym, sl_atr_mult=best_sm1_atr[0], tp_atr_mult=best_sm1_atr[1], max_hold=best_sm1_atr[2])
    r_sm_opt = evaluate_episode_configs(ep_sm_opt, sym, "3. XAUUSD SM1 Swing Sweep", {f"3. Proposed + IS-Opt ATR (SL={best_sm1_atr[0]}x/TP={best_sm1_atr[1]}x)": sm1_prop}, split_70, top_quantile=0.65).iloc[0]

    eei_base = [
        "dist_origin_atr", "dir_ret_1b", "dir_ret_2b", "dir_ret_4b", "dir_body",
        "dir_close_loc", "dir_dist_ema20", "dir_dist_ema50", "dir_dist_ema200",
        "dir_ema_sp_20_50", "dir_ema_sp_50_200", "vol_ratio_20", "atr_ratio",
        "bb_width_atr", "dir_rsi14", "dir_htf_h1_rsi", "sin_hour", "cos_hour"
    ]
    eei_prop = eei_base + [
        "d1_dir_rsi14_1b", "d1_dir_ema_sp_1b", "d2_dir_price_1b", "d2_dir_rsi14_1b",
        "dir_csi_diff_4", "d1_dir_csi_1b", "dir_frac_diff_04"
    ]

    best_eei_score = -1e9
    best_eei_atr = (1.5, 3.0, 24)
    for sl_m, tp_m, h_m in [(1.2, 2.4, 24), (1.4, 2.8, 24), (1.5, 3.0, 24), (1.6, 3.2, 28), (1.8, 3.6, 28)]:
        ep_cand = extract_eei_ignition_episodes(df.iloc[:split_70].copy(), feat_df.iloc[:split_70].copy(), sym, sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold=h_m)
        res_v = evaluate_episode_configs(ep_cand, sym, "EEI_VAL", {"Prop": eei_prop}, split_45, top_quantile=0.68).iloc[0]
        sc = (res_v["OOS_PF"] - 1.0) * 10.0 + (res_v["OOS_NetR"] / max(res_v["OOS_MaxDD_R"], 5.0))
        if sc > best_eei_score:
            best_eei_score = sc
            best_eei_atr = (sl_m, tp_m, h_m)

    ep_eei_def = extract_eei_ignition_episodes(df, feat_df, sym, sl_atr_mult=1.5, tp_atr_mult=3.0, max_hold=24)
    r_eei_def = evaluate_episode_configs(ep_eei_def, sym, "4. XAUUSD EEI Early Ignition", {"1. Current System (SL=1.5x/TP=3.0x)": eei_base, "2. Proposed Gold+d1/d2 (SL=1.5x/TP=3.0x)": eei_prop}, split_70, top_quantile=0.68)
    ep_eei_opt = extract_eei_ignition_episodes(df, feat_df, sym, sl_atr_mult=best_eei_atr[0], tp_atr_mult=best_eei_atr[1], max_hold=best_eei_atr[2])
    r_eei_opt = evaluate_episode_configs(ep_eei_opt, sym, "4. XAUUSD EEI Early Ignition", {f"3. Proposed + IS-Opt ATR (SL={best_eei_atr[0]}x/TP={best_eei_atr[1]}x)": eei_prop}, split_70, top_quantile=0.68).iloc[0]

    sub_rows = list(mtf_rows)
    for _, r in r_sm_def.iterrows():
        sub_rows.append({"Engine": "3. XAUUSD SM1 Swing Sweep", "Variant": r["Config"], "SL_ATR": 1.0, "TP_ATR": 3.0, "Hold": 48, "Trades": r["OOS_Trades"], "WR%": r["OOS_WR%"], "PF": r["OOS_PF"], "Net_R": r["OOS_NetR"], "Pips": r["OOS_Pips"], "MaxDD_R": r["OOS_MaxDD_R"]})
    sub_rows.append({"Engine": "3. XAUUSD SM1 Swing Sweep", "Variant": r_sm_opt["Config"], "SL_ATR": best_sm1_atr[0], "TP_ATR": best_sm1_atr[1], "Hold": best_sm1_atr[2], "Trades": r_sm_opt["OOS_Trades"], "WR%": r_sm_opt["OOS_WR%"], "PF": r_sm_opt["OOS_PF"], "Net_R": r_sm_opt["OOS_NetR"], "Pips": r_sm_opt["OOS_Pips"], "MaxDD_R": r_sm_opt["OOS_MaxDD_R"]})

    for _, r in r_eei_def.iterrows():
        sub_rows.append({"Engine": "4. XAUUSD EEI Early Ignition", "Variant": r["Config"], "SL_ATR": 1.5, "TP_ATR": 3.0, "Hold": 24, "Trades": r["OOS_Trades"], "WR%": r["OOS_WR%"], "PF": r["OOS_PF"], "Net_R": r["OOS_NetR"], "Pips": r["OOS_Pips"], "MaxDD_R": r["OOS_MaxDD_R"]})
    sub_rows.append({"Engine": "4. XAUUSD EEI Early Ignition", "Variant": r_eei_opt["Config"], "SL_ATR": best_eei_atr[0], "TP_ATR": best_eei_atr[1], "Hold": best_eei_atr[2], "Trades": r_eei_opt["OOS_Trades"], "WR%": r_eei_opt["OOS_WR%"], "PF": r_eei_opt["OOS_PF"], "Net_R": r_eei_opt["OOS_NetR"], "Pips": r_eei_opt["OOS_Pips"], "MaxDD_R": r_eei_opt["OOS_MaxDD_R"]})

    sub_df = pd.DataFrame(sub_rows)
    sub_df.to_csv(ROOT / "research" / "xauusd_subengines_oos_results.csv", index=False)
    print("\n--- XAUUSD Sub-Engines OOS Results ---")
    print(sub_df.to_string(index=False))

    # Step 4: Detailed $10,000 @ 1% Risk OOS Portfolio Audit for XAUUSD
    t_start = pd.to_datetime(df["time"].iloc[60000], utc=True)
    t_end = pd.to_datetime(df["time"].iloc[-1], utc=True)
    oos_years = ((t_end - t_start).total_seconds() / 86400.0) / 365.25

    _, p_m1_curr = precompute_m1_walkforward_probs(df, comb_df, raw_prod_prefixed, y_m1, half_life_days=540)
    t_xau_curr_m1m3 = get_m1_m3_oos_trades(
        df=df, symbol=sym, p_m1_oos_wf=p_m1_curr,
        m3_long_df=m3_l_df, m3_short_df=m3_s_df, m3_cols=m3_cols,
        half_life_days=540, sl_m=1.85, tp_m=2.85, hold_b=16,
        l_thr=0.55, s_thr=0.45, m3_thr=0.52,
        sess_win=MASTER_SESSION_WINDOWS.get("All Sessions (24/5 Global)"),
        spread_pips=spread_pips, use_alpha_exit=False,
        use_orthogonal_m3=False,
    )

    t_xau_prop_150_250 = trades_by_cfg[(1.50, 2.50, 16)]
    t_xau_prop_175_280 = trades_by_cfg[(1.75, 2.80, 16)]

    # Build XAUUSD Quad-Engine OOS ledger (M1+M3 + MTF Sniper + SM1 + EEI)
    t_sm1_curr = extract_episode_oos_trades_df(df, ep_sm_def, sm1_base, split_70, 0.65, "SM1 Swing")
    t_sm1_prop = extract_episode_oos_trades_df(df, ep_sm_def, sm1_prop, split_70, 0.65, "SM1 Swing")
    t_eei_curr = extract_episode_oos_trades_df(df, ep_eei_def, eei_base, split_70, 0.68, "EEI Ignition")
    t_eei_prop = extract_episode_oos_trades_df(df, ep_eei_def, eei_prop, split_70, 0.68, "EEI Ignition")

    for df_t in [t_xau_curr_m1m3, t_xau_prop_150_250, t_xau_prop_175_280, mtf_curr_trades, mtf_prop_trades, t_sm1_curr, t_sm1_prop, t_eei_curr, t_eei_prop]:
        if len(df_t) > 0:
            df_t["entry_time"] = pd.to_datetime(df_t["entry_time"], utc=True)
            df_t["exit_time"] = pd.to_datetime(df_t["exit_time"], utc=True)

    t_quad_curr = pd.concat([t_xau_curr_m1m3, mtf_curr_trades, t_sm1_curr, t_eei_curr], ignore_index=True).sort_values("exit_time").reset_index(drop=True)
    t_quad_prop = pd.concat([t_xau_prop_150_250, mtf_prop_trades, t_sm1_prop, t_eei_prop], ignore_index=True).sort_values("exit_time").reset_index(drop=True)

    st_curr_m1 = compute_detailed_stats(t_xau_curr_m1m3, oos_years)
    st_prop_150 = compute_detailed_stats(t_xau_prop_150_250, oos_years)
    st_prop_175 = compute_detailed_stats(t_xau_prop_175_280, oos_years)
    st_quad_curr = compute_detailed_stats(t_quad_curr, oos_years)
    st_quad_prop = compute_detailed_stats(t_quad_prop, oos_years)

    print("\n================ XAUUSD $10,000 @ 1% RISK OOS COMPARISON ================")
    summary_stats = []
    for label, st in [
        ("1. XAUUSD Engine 1 (M1+M3) — Current Legacy System (SL=1.85x/TP=2.85x)", st_curr_m1),
        ("2. XAUUSD Engine 1 (M1+M3) — Proposed Alpha Lab (SL=1.50x/TP=2.50x)", st_prop_150),
        ("3. XAUUSD Engine 1 (M1+M3) — Proposed Alpha Lab (SL=1.75x/TP=2.80x)", st_prop_175),
        ("4. XAUUSD Full Quad-Engine (M1+M3 + Sniper + SM1 + EEI) — Current Legacy", st_quad_curr),
        ("5. XAUUSD Full Quad-Engine (M1+M3 + Sniper + SM1 + EEI) — Proposed Alpha Lab", st_quad_prop),
    ]:
        summary_stats.append({"Configuration": label, **st})
        print(f"\n--- {label} ---")
        print(f"  Trades: {st['Trades']} ({st['Trades_Per_Yr']}/yr) | Win Rate: {st['Win_Rate%']}% | PF: {st['Profit_Factor']} | Payoff Ratio: {st['Payoff_Ratio']}")
        print(f"  Total Pips: {st['Total_Pips']:+.1f}p | Total R: {st['Total_R']:+.2f}R | Expectancy: {st['Exp_R']:+.4f}R (${st['Exp_Dollars_10k']:+.2f}/trade)")
        print(f"  Fixed 1% Risk ($100/R): Net Profit = ${st['Fixed1%_Net_Profit$']:+,.2f} | Final Equity = ${st['Fixed1%_Final_Eq$']:,.2f} | Annualized Return = {st['Fixed1%_Annualized_Ret%']:+.2f}%/yr | MaxDD = {st['Fixed1%_MaxDD%']:.2f}% ({st['MaxDD_R']:.2f}R)")
        print(f"  Compounded 1% Risk:     Net Profit = ${st['Comp1%_Net_Profit$']:+,.2f} | Final Equity = ${st['Comp1%_Final_Eq$']:,.2f} | CAGR = {st['Comp1%_CAGR%']:+.2f}%/yr | MaxDD = {st['Comp1%_MaxDD%']:.2f}%")
        print(f"  Risk-Adjusted Metrics:  Sharpe = {st['Sharpe']:+.2f} | Sortino = {st['Sortino']:+.2f} | Calmar = {st['Calmar']:+.2f}")

    # Combine with EURUSD + GBPUSD + USDJPY promoted ledger!
    fx_ledger_path = ROOT / "research" / "oos_10k_promoted_trades_ledger.csv"
    if fx_ledger_path.exists():
        fx_trades = pd.read_csv(fx_ledger_path)
        fx_trades["entry_time"] = pd.to_datetime(fx_trades["entry_time"], utc=True)
        fx_trades["exit_time"] = pd.to_datetime(fx_trades["exit_time"], utc=True)

        comb_4p_m1m3 = pd.concat([fx_trades, t_xau_prop_150_250], ignore_index=True).sort_values("exit_time").reset_index(drop=True)
        st_4p_m1m3 = compute_detailed_stats(comb_4p_m1m3, oos_years)
        summary_stats.append({"Configuration": "6. 4-Pair Portfolio (EURUSD+GBPUSD+USDJPY + XAUUSD M1+M3)", **st_4p_m1m3})

        comb_4p_quad = pd.concat([fx_trades, t_quad_prop], ignore_index=True).sort_values("exit_time").reset_index(drop=True)
        st_4p_quad = compute_detailed_stats(comb_4p_quad, oos_years)
        summary_stats.append({"Configuration": "7. 4-Pair Portfolio (EURUSD+GBPUSD+USDJPY + XAUUSD Quad-Engine)", **st_4p_quad})

        for label, st in [
            ("6. 4-PAIR COMBINED PORTFOLIO (EURUSD + GBPUSD + USDJPY + XAUUSD M1+M3, $10K @ 1% RISK)", st_4p_m1m3),
            ("7. 4-PAIR COMBINED PORTFOLIO (EURUSD + GBPUSD + USDJPY + XAUUSD QUAD-ENGINE, $10K @ 1% RISK)", st_4p_quad),
        ]:
            print(f"\n--- {label} ---")
            print(f"  Trades: {st['Trades']} ({st['Trades_Per_Yr']}/yr) | Win Rate: {st['Win_Rate%']}% | PF: {st['Profit_Factor']} | Payoff Ratio: {st['Payoff_Ratio']}")
            print(f"  Total Pips: {st['Total_Pips']:+.1f}p | Total R: {st['Total_R']:+.2f}R | Expectancy: {st['Exp_R']:+.4f}R (${st['Exp_Dollars_10k']:+.2f}/trade)")
            print(f"  Fixed 1% Risk ($100/R): Net Profit = ${st['Fixed1%_Net_Profit$']:+,.2f} | Final Equity = ${st['Fixed1%_Final_Eq$']:,.2f} | Annualized Return = {st['Fixed1%_Annualized_Ret%']:+.2f}%/yr | MaxDD = {st['Fixed1%_MaxDD%']:.2f}% ({st['MaxDD_R']:.2f}R)")
            print(f"  Compounded 1% Risk:     Net Profit = ${st['Comp1%_Net_Profit$']:+,.2f} | Final Equity = ${st['Comp1%_Final_Eq$']:,.2f} | CAGR = {st['Comp1%_CAGR%']:+.2f}%/yr | MaxDD = {st['Comp1%_MaxDD%']:.2f}%")
            print(f"  Risk-Adjusted Metrics:  Sharpe = {st['Sharpe']:+.2f} | Sortino = {st['Sortino']:+.2f} | Calmar = {st['Calmar']:+.2f}")

    pd.DataFrame(summary_stats).to_csv(ROOT / "research" / "xauusd_10k_1pct_risk_oos_summary.csv", index=False)
    print(f"\nCompleted XAUUSD Alpha Lab Study in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()



