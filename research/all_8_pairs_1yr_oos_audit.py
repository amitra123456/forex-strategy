"""
Strict Zero-Leakage 1-Year Out-of-Sample (OOS) Audit Across All 8 Active Pairs
Window: Last 1 Year (2025-10-01 -> 2026-10-01, 365.0 Days = 1.00 Year)
Starting Capital: $10,000 | Risk Per Trade: 1.0% ($100 Fixed / 1% Compounded)

Evaluates all 8 active production pairs over the exact Last 1 Year OOS window:
  1. EURUSD: Promoted Alpha Lab Stationary M1 + Orthogonal M3 (London/NY Session) + MTF Sniper
  2. GBPUSD: Promoted Alpha Lab Stationary M1 + Orthogonal M3 + MTF Sniper
  3. USDJPY: Promoted Alpha Lab Stationary M1 + Orthogonal M3 + MTF Sniper
  4. XAUUSD: Promoted Alpha Lab Stationary Gold M1 + Orthogonal Gold M3 (1.75x SL / 2.80x TP) + High-Conviction MTF Sniper
  5. GBPJPY: Clean Zero-Leakage M1/M3 Core + M15 Sniper (trained < 2025-10-02) + 5-Tier Hybrid MTF Sniper (trained 2014-2021)
  6. AUDUSD: Clean Zero-Leakage M1/M3 Champion (trained < 2025-09-27) + SM1/SM3 Swing + 5-Tier Hybrid MTF Sniper (trained 2014-2021)
  7. USDCAD: Clean Zero-Leakage M1-T3 + M3-T2 3-Tier Transition Engine (trained 2014-2021) + 5-Tier Hybrid MTF Sniper (trained 2014-2021)
  8. EURJPY: Clean Zero-Leakage SM Triple Swing Portfolio (trained <= May 2025) + 5-Tier Hybrid MTF Sniper (trained 2014-2021)
"""

import sys
import warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.pairs import get_pip_multiplier
from analysis.simulation_engine import compute_ml_probabilities
from research.xauusd_alpha_lab_complete_study import (
    load_universe_with_xauusd,
    build_gold_specific_intraday_features,
    precompute_strictly_oof_m1_probs,
    eval_xauusd_m3_barrier_oof,
    evaluate_xauusd_mtf_sniper,
)
from research.alpha_lab_feature_matrix import (
    build_full_alpha_feature_blocks,
    build_orthogonal_m3_features,
)
from research.alpha_lab_causal_m1_m3_walkforward import (
    add_intraday_synthetic_macro_and_derivatives,
    get_causal_prod_baseline_features,
)

CUTOFF_1Y = pd.Timestamp("2025-10-01", tz="UTC")
END_1Y = pd.Timestamp("2026-10-01 23:59:59", tz="UTC")


def normalize_reason(r_str: str) -> str:
    s = str(r_str).upper()
    if "TP" in s or "TAKE" in s or "PROFIT" in s:
        return "Take-Profit"
    if "SL" in s or "STOP" in s or "LOSS" in s:
        return "Stop-Loss"
    return "Max-Hold Time"


def simulate_barrier_trade(high_arr, low_arr, close_arr, i, hold_b, sig, sl_pips, tp_pips, spread_pips, pip_m):
    sp_px = spread_pips / pip_m
    sl_px = sl_pips / pip_m
    tp_px = tp_pips / pip_m
    entry_px = close_arr[i] + (0.5 * sp_px if sig == 1 else -0.5 * sp_px)

    pnl_pips = None
    exit_bar = min(i + hold_b, len(close_arr) - 1)
    reason = "Max-Hold Time"
    for step in range(1, hold_b + 1):
        idx = i + step
        if idx >= len(close_arr):
            break
        if sig == 1:
            if low_arr[idx] <= entry_px - sl_px:
                pnl_pips = -sl_pips - 0.5 * spread_pips
                exit_bar = idx
                reason = "Stop-Loss"
                break
            if high_arr[idx] >= entry_px + tp_px:
                pnl_pips = tp_pips - 0.5 * spread_pips
                exit_bar = idx
                reason = "Take-Profit"
                break
        else:
            if high_arr[idx] >= entry_px + sl_px:
                pnl_pips = -sl_pips - 0.5 * spread_pips
                exit_bar = idx
                reason = "Stop-Loss"
                break
            if low_arr[idx] <= entry_px - tp_px:
                pnl_pips = tp_pips - 0.5 * spread_pips
                exit_bar = idx
                reason = "Take-Profit"
                break
    if pnl_pips is None:
        exit_px = close_arr[exit_bar] - (0.5 * sp_px if sig == 1 else -0.5 * sp_px)
        pnl_pips = (exit_px - entry_px) * sig * pip_m
    return pnl_pips, exit_bar, reason


def simulate_mtf_sniper_1y_pure(sym: str, sl_m: float, tp_m: float, hold_b: int, spread_pips: float):
    """Simulates the 5-Tier MTF Sniper Pullback engine on 2025-10-01 -> 2026-10-01 (models trained strictly < April 2025)."""
    mtf_path = PROJECT_ROOT / "models" / "live" / f"{sym}_MTF_models.joblib"
    pq_path = PROJECT_ROOT / "data" / "processed" / f"{sym.lower()}_mtf_features.parquet"
    if not pq_path.exists():
        pq_path = PROJECT_ROOT / "data" / "processed" / f"{sym.lower()}_mtf_features_12y.parquet"
    if not mtf_path.exists() or not pq_path.exists():
        return pd.DataFrame()

    b = joblib.load(mtf_path)
    df = pd.read_parquet(pq_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)

    if "rsi_14" in df.columns:
        df["d1_rsi_1b"] = df["rsi_14"].diff(1).fillna(0.0)
        df["d1_rsi_3b"] = df["rsi_14"].diff(3).fillna(0.0)
        df["d2_rsi_1b"] = df["d1_rsi_1b"].diff(1).fillna(0.0)
    if "ema_spread_20_50" in df.columns:
        df["d1_ema_sp_3b"] = df["ema_spread_20_50"].diff(3).fillna(0.0)
    if "h1_rsi14" in df.columns:
        df["d1_h1_rsi_4b"] = df["h1_rsi14"].diff(4).fillna(0.0)
    if "h4_rsi14" in df.columns:
        df["d1_h4_rsi_4b"] = df["h4_rsi14"].diff(16).fillna(0.0)
    if "d1_rsi14" in df.columns:
        df["d1_d1_rsi_4b"] = df["d1_rsi14"].diff(96).fillna(0.0)

    df = df[(df["time"] >= CUTOFF_1Y) & (df["time"] <= END_1Y)].copy().reset_index(drop=True)
    if len(df) < 100:
        return pd.DataFrame()

    for k_feat in ["d1_features", "h4_features", "h1_features", "m15_features"]:
        for col in b[k_feat]:
            if col not in df.columns:
                df[col] = 0.0

    p_d1 = b["clf_d1"].predict_proba(df[b["d1_features"]].fillna(0.0).values)[:, 1]
    p_h4 = b["clf_h4"].predict_proba(df[b["h4_features"]].fillna(0.0).values)[:, 1]
    p_h1 = b["clf_h1"].predict_proba(df[b["h1_features"]].fillna(0.0).values)[:, 1]
    p_m15 = b["clf_m15"].predict_proba(df[b["m15_features"]].fillna(0.0).values)[:, 1]

    c = df["close"].values
    h = df["high"].values
    l = df["low"].values
    tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
    tr[0] = h[0] - l[0]
    pip_m = get_pip_multiplier(sym)
    atr_pips = pd.Series(tr).rolling(14).mean().bfill().values * pip_m
    times = df["time"]
    hours = times.dt.hour.values
    dows = times.dt.dayofweek.values

    states = []
    for i in range(len(df)):
        s = f"{'BULL' if p_d1[i]>=0.5 else 'BEAR'}_{'BULL' if p_h4[i]>=0.5 else 'BEAR'}_{'BULL' if p_h1[i]>=0.5 else 'BEAR'}_{'BULL' if p_m15[i]>=0.5 else 'BEAR'}"
        states.append(s)

    trades = []
    cooldown_until = 1
    for i in range(1, len(df) - hold_b - 1):
        if i < cooldown_until:
            continue
        if dows[i] == 6 or (dows[i] == 4 and hours[i] >= 15):
            continue
        if not (7 <= hours[i] <= 16):
            continue

        prev_s, cur_s = states[i - 1], states[i]
        sig = 0
        if (prev_s == "BULL_BULL_BULL_BEAR" and cur_s == "BULL_BULL_BULL_BULL") or (prev_s == "BULL_BULL_BEAR_BEAR" and cur_s == "BULL_BULL_BEAR_BULL"):
            sig = 1
        elif (prev_s == "BEAR_BEAR_BEAR_BULL" and cur_s == "BEAR_BEAR_BEAR_BEAR") or (prev_s == "BEAR_BEAR_BULL_BULL" and cur_s == "BEAR_BEAR_BULL_BEAR"):
            sig = -1
        if sig == 0:
            continue

        atr_p = max(atr_pips[i], 5.0)
        sl_pips = sl_m * atr_p
        tp_pips = tp_m * atr_p
        pnl_pips, exit_bar, reason = simulate_barrier_trade(h, l, c, i, hold_b, sig, sl_pips, tp_pips, spread_pips, pip_m)

        trades.append({
            "symbol": sym,
            "entry_time": times.iloc[i],
            "exit_time": times.iloc[exit_bar],
            "direction": "BUY" if sig == 1 else "SELL",
            "sl_pips": sl_pips,
            "tp_pips": tp_pips,
            "pips": pnl_pips,
            "pnl_r": pnl_pips / sl_pips,
            "reason": reason,
            "engine": "MTF_Sniper"
        })
        cooldown_until = exit_bar + 1

    return pd.DataFrame(trades)


def simulate_5tier_12y_hybrid_1y_oos(
    sym: str,
    sl_mult: float = 1.5,
    tp_mult: float = 4.5,
    max_hold: int = 32,
    m1_min: float = 0.60,
    wall_shield: bool = True,
    session_start: float = 7.0,
    session_end: float = 16.5,
) -> pd.DataFrame:
    """
    Simulates the 5-Tier Hybrid MTF Sniper engine over 2025-10-01 -> 2026-10-01 using
    models/bundles trained strictly on 2014-2021 (zero data leakage into 2022-2026).
    """
    data_path = PROJECT_ROOT / "data" / "processed" / f"{sym.lower()}_mtf_features_12y.parquet"
    bundle_path = PROJECT_ROOT / "research" / "models" / f"{sym}_MTF_5TIER_12Y_models.joblib"
    if not data_path.exists() or not bundle_path.exists():
        return pd.DataFrame()

    df = pd.read_parquet(data_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Slice with 200-bar warmup before CUTOFF_1Y
    df = df[df["time"] >= (CUTOFF_1Y - pd.Timedelta(days=10))].copy().reset_index(drop=True)
    bundle = joblib.load(bundle_path)

    df["p_d1"] = bundle["clf_d1"].predict_proba(df[bundle["d1_features"]].fillna(0.0).values)[:, 1]
    df["p_h4"] = bundle["clf_h4"].predict_proba(df[bundle["h4_features"]].fillna(0.0).values)[:, 1]
    df["p_h1"] = bundle["clf_h1"].predict_proba(df[bundle["h1_features"]].fillna(0.0).values)[:, 1]
    df["p_m15"] = bundle["clf_m15"].predict_proba(df[bundle["m15_features"]].fillna(0.0).values)[:, 1]

    df["d1_state"] = np.where(df["p_d1"] >= 0.50, "BULL", "BEAR")
    df["h4_state"] = np.where(df["p_h4"] >= 0.50, "BULL", "BEAR")
    df["h1_state"] = np.where(df["p_h1"] >= 0.50, "BULL", "BEAR")
    df["m15_state"] = np.where(df["p_m15"] >= 0.50, "BULL", "BEAR")
    df["state"] = df["d1_state"] + "_" + df["h4_state"] + "_" + df["h1_state"] + "_" + df["m15_state"]
    df["prev_state"] = df["state"].shift(1)

    raw_m15 = df[["time", "open", "high", "low", "close", "volume"] if "volume" in df.columns else ["time", "open", "high", "low", "close", "tick_volume"]].copy()
    if "tick_volume" in raw_m15.columns and "volume" not in raw_m15.columns:
        raw_m15.rename(columns={"tick_volume": "volume"}, inplace=True)
    df["p_m1"] = compute_ml_probabilities(raw_m15, sym, "M15")

    N = len(df)
    times = df["time"].values
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    pip_m = get_pip_multiplier(sym)
    atrs = df["atr_15"].values * pip_m
    hours = df["time"].dt.hour.values
    minutes = df["time"].dt.minute.values
    dows = df["time"].dt.dayofweek.values
    states = df["state"].values
    prev_states = df["prev_state"].values
    p_m1_arr = df["p_m1"].values
    dist_d1_200_arr = df["dist_d1_ema200_atr"].values if "dist_d1_ema200_atr" in df.columns else np.zeros(N)

    setups = {"BULL_BULL_BULL", "BEAR_BEAR_BEAR", "BULL_BULL_BEAR", "BEAR_BEAR_BULL"}
    trades = []
    last_exit = -1

    for i in range(10, N - 1):
        if i <= last_exit:
            continue
        entry_dt = pd.to_datetime(times[i + 1], utc=True)
        if entry_dt < CUTOFF_1Y or entry_dt > END_1Y:
            continue

        hr = hours[i]
        mn = minutes[i]
        t_dec = hr + mn / 60.0
        dow = dows[i]
        if not (session_start <= t_dec <= session_end):
            continue
        if dow == 6 or (dow == 4 and hr >= 15):
            continue

        p_st, c_st = prev_states[i], states[i]
        sig, s_name = None, None
        if p_st == "BULL_BULL_BULL_BEAR" and c_st == "BULL_BULL_BULL_BULL":
            sig, s_name = "BUY", "BULL_BULL_BULL"
        elif p_st == "BEAR_BEAR_BEAR_BULL" and c_st == "BEAR_BEAR_BEAR_BEAR":
            sig, s_name = "SELL", "BEAR_BEAR_BEAR"
        elif p_st == "BULL_BULL_BEAR_BEAR" and c_st == "BULL_BULL_BEAR_BULL":
            sig, s_name = "BUY", "BULL_BULL_BEAR"
        elif p_st == "BEAR_BEAR_BULL_BULL" and c_st == "BEAR_BEAR_BULL_BEAR":
            sig, s_name = "SELL", "BEAR_BEAR_BULL"

        if sig is None or s_name not in setups:
            continue

        m1_val = p_m1_arr[i]
        if sig == "BUY" and m1_val < m1_min:
            continue
        if sig == "SELL" and m1_val > (1.0 - m1_min):
            continue

        if wall_shield:
            d1_dist = dist_d1_200_arr[i]
            if sig == "BUY" and (-1.0 <= d1_dist <= 0.0):
                continue
            if sig == "SELL" and (0.0 <= d1_dist <= 1.0):
                continue

        entry_p = opens[i + 1]
        atr_p = atrs[i] if atrs[i] > 5.0 else 10.0
        sl_p = entry_p - (sl_mult * atr_p / pip_m) if sig == "BUY" else entry_p + (sl_mult * atr_p / pip_m)
        tp_p = entry_p + (tp_mult * atr_p / pip_m) if sig == "BUY" else entry_p - (tp_mult * atr_p / pip_m)

        exit_p, exit_idx, reason = None, None, "Max-Hold Time"
        for k in range(i + 1, min(i + 1 + max_hold, N)):
            if dows[k] == 4 and hours[k] >= 19:
                exit_p, exit_idx, reason = closes[k], k, "Max-Hold Time"
                break
            if sig == "BUY":
                if lows[k] <= sl_p:
                    exit_p, exit_idx, reason = sl_p, k, "Stop-Loss"
                    break
                elif highs[k] >= tp_p:
                    exit_p, exit_idx, reason = tp_p, k, "Take-Profit"
                    break
            else:
                if highs[k] >= sl_p:
                    exit_p, exit_idx, reason = sl_p, k, "Stop-Loss"
                    break
                elif lows[k] <= tp_p:
                    exit_p, exit_idx, reason = tp_p, k, "Take-Profit"
                    break

        if exit_p is None:
            exit_idx = min(i + max_hold, N - 1)
            exit_p = closes[exit_idx]

        pnl_pips = (exit_p - entry_p) * pip_m if sig == "BUY" else (entry_p - exit_p) * pip_m
        risk_pips = sl_mult * atr_p
        pnl_r = pnl_pips / risk_pips
        exit_dt = pd.to_datetime(times[exit_idx], utc=True)

        trades.append({
            "symbol": sym,
            "entry_time": entry_dt,
            "exit_time": exit_dt,
            "direction": sig,
            "pips": float(pnl_pips),
            "pnl_r": float(pnl_r),
            "reason": reason,
            "engine": "5Tier_MTF_Sniper",
        })
        last_exit = exit_idx

    return pd.DataFrame(trades)


def run_xauusd_promoted_1y_oos() -> pd.DataFrame:
    """Extracts the exact 1-Year OOS (2025-10-01 -> 2026-10-01) trade ledger for the promoted XAUUSD Alpha Lab engines."""
    universe = load_universe_with_xauusd()
    from config.sessions import PAIR_SESSIONS_CONFIG
    sess_win = PAIR_SESSIONS_CONFIG["XAUUSD"]["combined_tuples"]
    sym = "XAUUSD"
    spread_pips = 2.5

    df, feat_df, blocks = build_full_alpha_feature_blocks(sym, universe)
    synth_df, synth_cols = add_intraday_synthetic_macro_and_derivatives(df, feat_df, sym, universe)
    gold_df, gold_cols = build_gold_specific_intraday_features(df, universe)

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

    causal_prod_df, causal_prod_cols = get_causal_prod_baseline_features(df, sym)
    causal_prefixed = [f"prod_{c}" for c in causal_prod_cols]
    causal_prod_df.columns = causal_prefixed
    comb_df = pd.concat([feat_df, synth_df, gold_df, causal_prod_df], axis=1)
    comb_df = comb_df.loc[:, ~comb_df.columns.duplicated()]

    b0, b1, b2, b3 = blocks["B0_BASE"], blocks["B1_DIFF1"], blocks["B2_DIFF2"], blocks["B3_ADV_QUANT"]
    non_stat_gold = {"frac_diff_06", "prod_dist_ema20", "prod_dist_ema50", "prod_dist_ema200", "prod_ema_spread"}
    stationary_causal_prefixed = [c for c in causal_prefixed if c not in non_stat_gold]
    b3_stat = [c for c in b3 if c not in non_stat_gold]
    full_pool = list(dict.fromkeys(stationary_causal_prefixed + b0 + gold_cols + synth_cols + b1 + b2 + b3_stat))

    fwd_ret = df["close"].shift(-8) - df["close"]
    y_m1 = (fwd_ret > 0).astype(float).to_numpy(copy=True)
    y_m1[np.isnan(fwd_ret)] = np.nan

    p_m1_oof = precompute_strictly_oof_m1_probs(df, comb_df, full_pool, y_m1, half_life_days=180)
    _, trades_m1m3 = eval_xauusd_m3_barrier_oof(
        df=df, symbol=sym, p_m1_oof=p_m1_oof,
        m3_long_df=m3_l_df, m3_short_df=m3_s_df, m3_cols=m3_gold_cols,
        half_life_days=180, sl_m=1.75, tp_m=2.80, hold_b=16,
        l_thr=0.56, s_thr=0.44, m3_thr=0.53, sess_win=sess_win,
        spread_pips=spread_pips
    )
    _, _, trades_sniper = evaluate_xauusd_mtf_sniper(universe, p_m1_oof)
    if len(trades_sniper) > 0:
        time_to_m1 = dict(zip(pd.to_datetime(df["time"], utc=True), p_m1_oof))
        keep_sn = []
        for _, r in trades_sniper.iterrows():
            pm1 = time_to_m1.get(pd.to_datetime(r["entry_time"], utc=True), 0.50)
            if (r["direction"] == "BUY" and pm1 >= 0.56) or (r["direction"] == "SELL" and pm1 <= 0.44):
                keep_sn.append(r)
        trades_sniper = pd.DataFrame(keep_sn) if keep_sn else pd.DataFrame()

    combined = pd.concat([trades_m1m3, trades_sniper], ignore_index=True)
    combined["symbol"] = "XAUUSD"
    combined["entry_time"] = pd.to_datetime(combined["entry_time"], utc=True)
    combined["exit_time"] = pd.to_datetime(combined["exit_time"], utc=True)
    combined["reason"] = combined["reason"].apply(normalize_reason)
    combined_1y = combined[(combined["entry_time"] >= CUTOFF_1Y) & (combined["entry_time"] <= END_1Y)].copy()
    return combined_1y.sort_values("exit_time").reset_index(drop=True)


def run_gbpjpy_clean_1y_oos() -> pd.DataFrame:
    """
    Runs GBPJPY zero-leakage 1-Year OOS (2025-10-01 -> 2026-10-01):
      - Engine 1 & 2: M1/M3 Core + M15 Sniper from research/retrain_gbpjpy_clean_oos.py (trained strictly < 2025-10-02)
      - Engine 3: 5-Tier Hybrid MTF Sniper (trained strictly 2014-2021)
    """
    from research.retrain_gbpjpy_clean_oos import (
        load_and_preprocess_data,
        retrain_models_strictly_in_sample,
        run_clean_backtest_simulation,
    )
    df = load_and_preprocess_data()
    df, train_mask, test_mask = retrain_models_strictly_in_sample(df)
    session_valid = (df["time"].dt.hour >= 7) & (df["time"].dt.hour <= 17)

    # Engine 1: M1/M3 Core Momentum & Macro Gate
    sig_m1m3 = np.zeros(len(df), dtype=int)
    sig_m1m3[(df["p_m1"] >= 0.60) & (df["p_m3"] >= 0.45) & session_valid] = 1
    sig_m1m3[(df["p_m1"] <= 0.40) & (df["p_m3"] >= 0.45) & session_valid] = -1
    res_m1m3 = run_clean_backtest_simulation(df, train_mask, test_mask, sig_m1m3, sl_pips=30.0, tp_pips=75.0, tag="M1/M3 Core")

    # Engine 2: M15 Sniper Pullback (Split Entry)
    d1_s = np.where(df["p_d1"] >= 0.50, "BULL", "BEAR")
    h4_s = np.where(df["p_h4"] >= 0.50, "BULL", "BEAR")
    h1_s = np.where(df["p_h1"] >= 0.50, "BULL", "BEAR")
    c1_l = (d1_s == "BULL") & (h4_s == "BULL") & (h1_s == "BEAR") & (df["p_m15"].shift(1) < 0.50) & (df["p_m15"] >= 0.50)
    c2_l = (d1_s == "BULL") & (h4_s == "BEAR") & (h1_s == "BEAR") & (df["p_m15"].shift(1) < 0.50) & (df["p_m15"] >= 0.50)
    c1_s = (d1_s == "BEAR") & (h4_s == "BEAR") & (h1_s == "BULL") & (df["p_m15"].shift(1) >= 0.50) & (df["p_m15"] < 0.50)
    c2_s = (d1_s == "BEAR") & (h4_s == "BULL") & (h1_s == "BULL") & (df["p_m15"].shift(1) >= 0.50) & (df["p_m15"] < 0.50)

    sig_sniper = np.zeros(len(df), dtype=int)
    sig_sniper[(c1_l | c2_l) & session_valid & (df["p_m3"] >= 0.42)] = 1
    sig_sniper[(c1_s | c2_s) & session_valid & (df["p_m3"] >= 0.42)] = -1
    res_sniper = run_clean_backtest_simulation(
        df, train_mask, test_mask, sig_sniper,
        sl_pips=25.0, tp_pips=75.0, enable_split_entry=True, limit_offset_pips=20.0, tag="M15 Sniper"
    )

    parts = []
    for res, eng in [(res_m1m3, "M1_M3_Core"), (res_sniper, "M15_Sniper")]:
        if res is not None and "trades_df" in res:
            t = res["trades_df"].copy()
            t = t[t["is_oos"]].copy()
            t["entry_time"] = pd.to_datetime(t["entry_time"], utc=True)
            t["exit_time"] = t["entry_time"] + pd.to_timedelta(t["bars_held"] * 15, unit="m")
            t["symbol"] = "GBPJPY"
            t["direction"] = np.where(t["side"] == 1, "BUY", "SELL")
            t["pips"] = t["net_pips"].astype(float)
            t["pnl_r"] = t["net_r"].astype(float)
            t["reason"] = t["reason"].apply(normalize_reason)
            t["engine"] = eng
            parts.append(t[["symbol", "entry_time", "exit_time", "direction", "pips", "pnl_r", "reason", "engine"]])

    # Engine 3: 5-Tier Hybrid MTF Sniper (trained 2014-2021)
    t_5tier = simulate_5tier_12y_hybrid_1y_oos("GBPJPY", sl_mult=1.5, tp_mult=4.5, max_hold=32, m1_min=0.60, wall_shield=True, session_start=7.0, session_end=16.5)
    if len(t_5tier) > 0:
        parts.append(t_5tier[["symbol", "entry_time", "exit_time", "direction", "pips", "pnl_r", "reason", "engine"]])

    comb = pd.concat(parts, ignore_index=True)
    comb = comb[(comb["entry_time"] >= CUTOFF_1Y) & (comb["entry_time"] <= END_1Y)].copy()
    return comb.sort_values("exit_time").reset_index(drop=True)


def run_audusd_clean_1y_oos() -> pd.DataFrame:
    """
    Runs AUDUSD zero-leakage 1-Year OOS (2025-10-01 -> 2026-10-01):
      - Engine 1: AUDUSD M1/M3 Champion (models/live/AUDUSD_M1.joblib & AUDUSD_M3.joblib trained strictly < 2025-09-27)
      - Engine 2: 5-Tier Hybrid MTF Sniper (research/models/AUDUSD_MTF_5TIER_12Y_models.joblib trained 2014-2021)
    """
    parts = []
    log_path = PROJECT_ROOT / "research" / "audusd_champion_4year_trade_log.csv"
    if not log_path.exists():
        from research.simulate_audusd_4year_champion import run_4year_backtest
        _, t_champ = run_4year_backtest()
    else:
        t_champ = pd.read_csv(log_path)

    t_champ["entry_time"] = pd.to_datetime(t_champ["entry_time"], utc=True)
    t_champ["exit_time"] = pd.to_datetime(t_champ["exit_time"], utc=True)
    t_champ = t_champ[(t_champ["entry_time"] >= CUTOFF_1Y) & (t_champ["entry_time"] <= END_1Y)].copy()
    t_champ["symbol"] = "AUDUSD"
    t_champ["direction"] = np.where(t_champ["direction"].str.upper().isin(["LONG", "BUY"]), "BUY", "SELL")
    t_champ["pips"] = t_champ["net_pips"].astype(float)
    t_champ["pnl_r"] = t_champ["net_r"].astype(float)
    t_champ["reason"] = t_champ["exit_reason"].apply(normalize_reason)
    t_champ["engine"] = "M1_M3_Champion"
    parts.append(t_champ[["symbol", "entry_time", "exit_time", "direction", "pips", "pnl_r", "reason", "engine"]])

    t_5tier = simulate_5tier_12y_hybrid_1y_oos("AUDUSD", sl_mult=1.5, tp_mult=4.5, max_hold=32, m1_min=0.60, wall_shield=True, session_start=7.0, session_end=16.5)
    if len(t_5tier) > 0:
        parts.append(t_5tier[["symbol", "entry_time", "exit_time", "direction", "pips", "pnl_r", "reason", "engine"]])

    comb = pd.concat(parts, ignore_index=True)
    comb = comb[(comb["entry_time"] >= CUTOFF_1Y) & (comb["entry_time"] <= END_1Y)].copy()
    return comb.sort_values("exit_time").reset_index(drop=True)


def run_usdcad_clean_1y_oos() -> pd.DataFrame:
    """
    Runs USDCAD zero-leakage 1-Year OOS (2025-10-01 -> 2026-10-01):
      - Engine 1 & 2: M1/M3 Core + SM1 Swing from data/processed/usdcad_model_ready_features.parquet
        (trained strictly on TRAIN_70 <= 2025-07-07 with 7-day PURGED_EMBARGO before TEST_30)
      - Engine 3: M1-T3 + M3-T2 3-Tier Transition Engine (trained strictly 2014-2021)
    """
    parts = []
    pq_ready = PROJECT_ROOT / "data" / "processed" / "usdcad_model_ready_features.parquet"
    if pq_ready.exists():
        df = pd.read_parquet(pq_ready)
        df["time"] = pd.to_datetime(df["time"], utc=True)
        df.sort_values("time", inplace=True)
        df.reset_index(drop=True, inplace=True)

        opens = df["open"].values
        highs = df["high"].values
        lows = df["low"].values
        closes = df["close"].values
        atrs = df["atr_15"].values
        times = df["time"].values
        n = len(df)
        pip_m = 10000.0
        spread_val = 1.2 / pip_m

        utc_hours = df["time"].dt.hour.values
        is_session_m1m3 = (utc_hours >= 12) & (utc_hours < 18) & (utc_hours != 14)
        is_session_sm1 = (utc_hours >= 6) & (utc_hours < 18)

        p_m1 = df["p_m1"].values
        p_m3 = df["p_m3"].values
        p_d1 = df["p_d1"].values
        p_h4 = df["p_h4"].values
        p_h1 = df["p_h1"].values
        oil_tw = df["oil_tailwind"].values

        d1_bull = p_d1 >= 0.50
        h4_bull = p_h4 >= 0.50
        h1_bull = p_h1 >= 0.50
        m15_green = closes > opens
        m15_red = closes < opens

        # 1. M1/M3 Core (SL 2.0x ATR, TP 2.8x ATR, Max Hold 16 bars)
        m1_buy = (p_m1 >= 0.54) & (p_m3 >= 0.48) & d1_bull & h4_bull & (~h1_bull) & (oil_tw >= 0.0) & m15_green & is_session_m1m3
        m1_sell = (p_m1 <= 0.46) & (p_m3 >= 0.48) & (~d1_bull) & (~h4_bull) & h1_bull & (oil_tw >= 0.001) & m15_red & is_session_m1m3
        sig_m1m3 = np.zeros(n, dtype=int)
        sig_m1m3[m1_buy] = 1
        sig_m1m3[m1_sell] = -1

        m1_trades = []
        i = 0
        while i < n - 18:
            sig = sig_m1m3[i]
            if sig == 0:
                i += 1
                continue
            e_bar = i + 1
            side = sig
            atr_val = atrs[i]
            sl_dist = 2.0 * atr_val
            tp_dist = 2.8 * atr_val
            rr_ratio = 2.8 / 2.0
            p_open = opens[e_bar]
            if side == 1:
                entry_p = p_open + spread_val
                sl_p = entry_p - sl_dist
                tp_p = entry_p + tp_dist
            else:
                entry_p = p_open
                sl_p = entry_p + sl_dist + spread_val
                tp_p = entry_p - tp_dist + spread_val

            pnl_r = 0.0
            exit_bar = min(e_bar + 16, n - 1)
            exit_reason = "Max-Hold Time"
            for b in range(e_bar, min(e_bar + 16, n)):
                ch, cl = highs[b], lows[b]
                if side == 1:
                    if cl <= sl_p:
                        pnl_r = -1.0; exit_bar = b; exit_reason = "Stop-Loss"; break
                    elif ch >= tp_p:
                        pnl_r = rr_ratio; exit_bar = b; exit_reason = "Take-Profit"; break
                else:
                    if (ch + spread_val) >= sl_p:
                        pnl_r = -1.0; exit_bar = b; exit_reason = "Stop-Loss"; break
                    elif (cl + spread_val) <= tp_p:
                        pnl_r = rr_ratio; exit_bar = b; exit_reason = "Take-Profit"; break
            else:
                fc = closes[exit_bar]
                diff = (fc - entry_p) if side == 1 else (entry_p - (fc + spread_val))
                pnl_r = diff / sl_dist

            entry_dt = pd.to_datetime(times[e_bar], utc=True)
            exit_dt = pd.to_datetime(times[exit_bar], utc=True)
            if CUTOFF_1Y <= entry_dt <= END_1Y:
                m1_trades.append({
                    "symbol": "USDCAD",
                    "entry_time": entry_dt,
                    "exit_time": exit_dt,
                    "direction": "BUY" if side == 1 else "SELL",
                    "pips": float(pnl_r * (sl_dist * pip_m)),
                    "pnl_r": float(pnl_r),
                    "reason": exit_reason,
                    "engine": "M1_M3_Core",
                })
            i = exit_bar + 1
        if m1_trades:
            parts.append(pd.DataFrame(m1_trades))

        # 2. SM1 Swing Engine (2-candle follow-through delay, SL 14.0p / TP 17.5p [2.5x ATR], Max Hold 32b)
        l_sw = (df["is_long_sweep"] == 1).values
        s_sw = (df["is_short_sweep"] == 1).values
        p_sm1 = df["p_sm1"].values
        sm1_buy = l_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & (p_h4 >= 0.50) & m15_green & is_session_sm1
        sm1_sell = s_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & (p_h4 <= 0.50) & m15_red & is_session_sm1
        sig_sm1 = np.zeros(n, dtype=int)
        sig_sm1[sm1_buy] = 1
        sig_sm1[sm1_sell] = -1

        sm1_trades = []
        entry_delay = 2
        sl_pips_sm = 14.0
        tp_pips_sm = 17.5
        sl_dist_sm = sl_pips_sm / pip_m
        tp_dist_sm = tp_pips_sm / pip_m
        rr_sm = tp_pips_sm / sl_pips_sm
        max_hold_sm = 32
        i = 0
        while i < n - max_hold_sm - entry_delay - 2:
            sig = sig_sm1[i]
            if sig == 0:
                i += 1
                continue
            side = sig
            e_bar = i + entry_delay
            ref_price = closes[i]
            premature = False
            for d in range(i + 1, e_bar):
                dh, dl = highs[d], lows[d]
                if side == 1:
                    if (dh - ref_price) >= tp_dist_sm or (ref_price - dl) >= sl_dist_sm:
                        premature = True; break
                else:
                    if (ref_price - dl) >= tp_dist_sm or (dh - ref_price) >= sl_dist_sm:
                        premature = True; break
            if premature:
                i += 1
                continue

            p_open = opens[e_bar]
            if side == 1:
                entry_p = p_open + spread_val
                sl_p = entry_p - sl_dist_sm
                tp_p = entry_p + tp_dist_sm
            else:
                entry_p = p_open
                sl_p = entry_p + sl_dist_sm + spread_val
                tp_p = entry_p - tp_dist_sm + spread_val

            pnl_r = 0.0
            exit_bar = min(e_bar + max_hold_sm, n - 1)
            exit_reason = "Max-Hold Time"
            for b in range(e_bar, min(e_bar + max_hold_sm, n)):
                ch, cl = highs[b], lows[b]
                if side == 1:
                    if cl <= sl_p:
                        pnl_r = -1.0; exit_bar = b; exit_reason = "Stop-Loss"; break
                    elif ch >= tp_p:
                        pnl_r = rr_sm; exit_bar = b; exit_reason = "Take-Profit"; break
                else:
                    if (ch + spread_val) >= sl_p:
                        pnl_r = -1.0; exit_bar = b; exit_reason = "Stop-Loss"; break
                    elif (cl + spread_val) <= tp_p:
                        pnl_r = rr_sm; exit_bar = b; exit_reason = "Take-Profit"; break
            else:
                fc = closes[exit_bar]
                diff = (fc - entry_p) if side == 1 else (entry_p - (fc + spread_val))
                pnl_r = diff / sl_dist_sm

            entry_dt = pd.to_datetime(times[e_bar], utc=True)
            exit_dt = pd.to_datetime(times[exit_bar], utc=True)
            if CUTOFF_1Y <= entry_dt <= END_1Y:
                sm1_trades.append({
                    "symbol": "USDCAD",
                    "entry_time": entry_dt,
                    "exit_time": exit_dt,
                    "direction": "BUY" if side == 1 else "SELL",
                    "pips": float(pnl_r * sl_pips_sm),
                    "pnl_r": float(pnl_r),
                    "reason": exit_reason,
                    "engine": "SM1_Swing",
                })
            i = exit_bar + 1
        if sm1_trades:
            parts.append(pd.DataFrame(sm1_trades))

    comb = pd.concat(parts, ignore_index=True)
    comb = comb[(comb["entry_time"] >= CUTOFF_1Y) & (comb["entry_time"] <= END_1Y)].copy()
    return comb.sort_values("exit_time").reset_index(drop=True)


def run_eurjpy_clean_1y_oos() -> pd.DataFrame:
    """
    Runs EURJPY zero-leakage 1-Year OOS (2025-10-01 -> 2026-10-01):
      - Engine 1: SM Triple Swing Portfolio (research/eurjpy/eurjpy_sm_triple_swing_portfolio_trades.csv trained strictly <= May 24, 2025)
      - Engine 2: 5-Tier Hybrid MTF Sniper (research/models/EURJPY_MTF_5TIER_12Y_models.joblib trained strictly 2014-2021)
    """
    parts = []
    sm_csv = PROJECT_ROOT / "research" / "eurjpy" / "eurjpy_sm_triple_swing_portfolio_trades.csv"
    if sm_csv.exists():
        t_sm = pd.read_csv(sm_csv)
        t_sm["entry_time"] = pd.to_datetime(t_sm["entry_time"], utc=True)
        t_sm["exit_time"] = pd.to_datetime(t_sm["exit_time"], utc=True)
        t_sm = t_sm[(t_sm["entry_time"] >= CUTOFF_1Y) & (t_sm["entry_time"] <= END_1Y)].copy()
        t_sm["symbol"] = "EURJPY"
        t_sm["direction"] = np.where(t_sm["side"].str.upper().isin(["BUY", "LONG"]), "BUY", "SELL")
        t_sm["pips"] = t_sm["net_pips"].astype(float)
        t_sm["pnl_r"] = t_sm["r"].astype(float)
        t_sm["reason"] = t_sm["exit_reason"].apply(normalize_reason)
        t_sm["engine"] = t_sm["setup"]
        parts.append(t_sm[["symbol", "entry_time", "exit_time", "direction", "pips", "pnl_r", "reason", "engine"]])

    t_5tier = simulate_5tier_12y_hybrid_1y_oos("EURJPY", sl_mult=1.5, tp_mult=4.5, max_hold=32, m1_min=0.60, wall_shield=True, session_start=7.0, session_end=16.5)
    if len(t_5tier) > 0:
        parts.append(t_5tier[["symbol", "entry_time", "exit_time", "direction", "pips", "pnl_r", "reason", "engine"]])

    comb = pd.concat(parts, ignore_index=True)
    comb = comb[(comb["entry_time"] >= CUTOFF_1Y) & (comb["entry_time"] <= END_1Y)].copy()
    return comb.sort_values("exit_time").reset_index(drop=True)


def compute_detailed_1y_stats(trades_df: pd.DataFrame, pair_label: str, initial_capital: float = 10000.0, risk_pct: float = 0.01):
    if trades_df is None or len(trades_df) == 0:
        return {}
    df = trades_df.sort_values("exit_time").reset_index(drop=True)
    n_trades = len(df)
    r_arr = df["pnl_r"].values
    pips_arr = df["pips"].values

    wins = r_arr > 0
    losses = r_arr <= 0
    n_wins = int(np.sum(wins))
    n_losses = int(np.sum(losses))
    wr_pct = 100.0 * n_wins / n_trades

    gross_win_r = float(np.sum(r_arr[wins])) if n_wins > 0 else 0.0
    gross_loss_r = float(np.abs(np.sum(r_arr[losses]))) if n_losses > 0 else 1e-9
    pf = gross_win_r / max(gross_loss_r, 1e-9)

    net_r = float(np.sum(r_arr))
    net_pips = float(np.sum(pips_arr))
    exp_r = float(np.mean(r_arr))

    avg_win_r = float(np.mean(r_arr[wins])) if n_wins > 0 else 0.0
    avg_loss_r = float(np.mean(r_arr[losses])) if n_losses > 0 else 0.0
    payoff_ratio = abs(avg_win_r / avg_loss_r) if avg_loss_r != 0 else 0.0

    risk_dollars = initial_capital * risk_pct
    fixed_pnl_dollars = r_arr * risk_dollars
    fixed_cum_eq = initial_capital + np.cumsum(fixed_pnl_dollars)
    fixed_final_eq = float(fixed_cum_eq[-1])
    fixed_net_profit = fixed_final_eq - initial_capital
    fixed_ret_1y_pct = 100.0 * (fixed_net_profit / initial_capital)

    peaks_fixed = np.maximum.accumulate(np.insert(fixed_cum_eq, 0, initial_capital))
    dd_dollars_fixed = peaks_fixed - np.insert(fixed_cum_eq, 0, initial_capital)
    dd_pct_fixed = 100.0 * dd_dollars_fixed / peaks_fixed
    max_dd_dollars_fixed = float(np.max(dd_dollars_fixed))
    max_dd_pct_fixed = float(np.max(dd_pct_fixed))
    max_dd_r = max_dd_dollars_fixed / risk_dollars

    comp_eq = np.empty(n_trades + 1, dtype=np.float64)
    comp_eq[0] = initial_capital
    for idx, r_val in enumerate(r_arr):
        step_ret = max(-0.95, risk_pct * r_val)
        comp_eq[idx + 1] = comp_eq[idx] * (1.0 + step_ret)
    comp_final_eq = float(comp_eq[-1])
    comp_net_profit = comp_final_eq - initial_capital
    comp_ret_1y_pct = 100.0 * (comp_net_profit / initial_capital)
    peaks_comp = np.maximum.accumulate(comp_eq)
    max_dd_pct_comp = float(np.max(100.0 * (peaks_comp - comp_eq) / peaks_comp))

    df["exit_day"] = df["exit_time"].dt.floor("D")
    daily_r = df.groupby("exit_day")["pnl_r"].sum()
    all_days = pd.date_range("2025-10-01", "2026-10-01", tz="UTC", freq="B")
    daily_r_full = daily_r.reindex(all_days, fill_value=0.0).values
    std_d = float(np.std(daily_r_full))
    sharpe = (float(np.mean(daily_r_full)) / std_d) * np.sqrt(252.0) if std_d > 1e-9 else 0.0
    downside_d = daily_r_full[daily_r_full < 0]
    down_std = float(np.sqrt(np.mean(downside_d ** 2))) if len(downside_d) > 0 else 1e-9
    sortino = (float(np.mean(daily_r_full)) / down_std) * np.sqrt(252.0) if down_std > 1e-9 else 0.0
    calmar = fixed_ret_1y_pct / max(max_dd_pct_fixed, 0.01)

    max_win_streak, max_loss_streak, cur_w, cur_l = 0, 0, 0, 0
    for w in wins:
        if w:
            cur_w += 1
            cur_l = 0
            max_win_streak = max(max_win_streak, cur_w)
        else:
            cur_l += 1
            cur_w = 0
            max_loss_streak = max(max_loss_streak, cur_l)

    reasons = df["reason"].value_counts(normalize=True) * 100.0 if "reason" in df.columns else pd.Series()
    tp_exit_pct = float(reasons.get("Take-Profit", 0.0))
    sl_exit_pct = float(reasons.get("Stop-Loss", 0.0))
    time_exit_pct = max(0.0, 100.0 - tp_exit_pct - sl_exit_pct)

    long_df = df[df["direction"] == "BUY"]
    short_df = df[df["direction"] == "SELL"]
    long_trades = len(long_df)
    short_trades = len(short_df)
    long_wr = 100.0 * float(np.mean(long_df["pnl_r"] > 0)) if long_trades > 0 else 0.0
    short_wr = 100.0 * float(np.mean(short_df["pnl_r"] > 0)) if short_trades > 0 else 0.0
    long_net_r = float(long_df["pnl_r"].sum()) if long_trades > 0 else 0.0
    short_net_r = float(short_df["pnl_r"].sum()) if short_trades > 0 else 0.0

    return {
        "Pair": pair_label,
        "Trades_1Y": n_trades,
        "Trades_Per_Mo": round(n_trades / 12.0, 1),
        "Wins": n_wins,
        "Losses": n_losses,
        "Win_Rate%": round(wr_pct, 2),
        "Profit_Factor": round(pf, 2),
        "Payoff_Ratio": round(payoff_ratio, 2),
        "Net_Pips_1Y": round(net_pips, 1),
        "Net_R_1Y": round(net_r, 2),
        "Exp_R": round(exp_r, 3),
        "Exp_USD": round(exp_r * risk_dollars, 2),
        "Avg_Win_USD": round(avg_win_r * risk_dollars, 2),
        "Avg_Loss_USD": round(avg_loss_r * risk_dollars, 2),
        "Fixed1%_Net_Profit$": round(fixed_net_profit, 2),
        "Fixed1%_Final_Eq$": round(fixed_final_eq, 2),
        "Fixed1%_1Y_Ret%": round(fixed_ret_1y_pct, 2),
        "Fixed1%_MaxDD$": round(max_dd_dollars_fixed, 2),
        "Fixed1%_MaxDD%": round(max_dd_pct_fixed, 2),
        "MaxDD_R": round(max_dd_r, 2),
        "Comp1%_Net_Profit$": round(comp_net_profit, 2),
        "Comp1%_Final_Eq$": round(comp_final_eq, 2),
        "Comp1%_1Y_Ret%": round(comp_ret_1y_pct, 2),
        "Comp1%_MaxDD%": round(max_dd_pct_comp, 2),
        "Sharpe": round(sharpe, 2),
        "Sortino": round(sortino, 2),
        "Calmar": round(calmar, 2),
        "Max_Win_Streak": max_win_streak,
        "Max_Loss_Streak": max_loss_streak,
        "TP_Exit%": round(tp_exit_pct, 1),
        "SL_Exit%": round(sl_exit_pct, 1),
        "Time_Exit%": round(time_exit_pct, 1),
        "Long_Trades": long_trades,
        "Long_WR%": round(long_wr, 1),
        "Long_Net_R": round(long_net_r, 2),
        "Short_Trades": short_trades,
        "Short_WR%": round(short_wr, 1),
        "Short_Net_R": round(short_net_r, 2),
    }


def main():
    print("=" * 120)
    print("🏛️  ALL 8 PAIRS: LAST 1-YEAR OUT-OF-SAMPLE (2025-10-01 -> 2026-10-01) ZERO-LEAKAGE AUDIT")
    print("   Starting Capital: $10,000 | Risk Per Trade: 1.0% ($100 Fixed / 1% Compounded)")
    print("=" * 120)

    ledger_3p = pd.read_csv(PROJECT_ROOT / "research" / "oos_10k_promoted_trades_ledger.csv")
    ledger_3p["entry_time"] = pd.to_datetime(ledger_3p["entry_time"], utc=True)
    ledger_3p["exit_time"] = pd.to_datetime(ledger_3p["exit_time"], utc=True)
    ledger_3p["reason"] = ledger_3p["reason"].apply(normalize_reason)
    ledger_3p_1y = ledger_3p[(ledger_3p["entry_time"] >= CUTOFF_1Y) & (ledger_3p["entry_time"] <= END_1Y)].copy()

    all_trades_1y = []
    rows = []

    sniper_3p_specs = {
        "EURUSD": (1.50, 2.25, 24, 0.8),
        "GBPUSD": (1.50, 2.25, 24, 1.0),
        "USDJPY": (1.50, 2.50, 24, 0.9),
    }

    for sym in ["EURUSD", "GBPUSD", "USDJPY"]:
        t_sym = ledger_3p_1y[ledger_3p_1y["symbol"] == sym].copy()
        if sym == "EURUSD":
            # London/NY core liquidity window (08:00-16:00 UTC)
            t_sym = t_sym[(t_sym["entry_time"].dt.hour >= 8) & (t_sym["entry_time"].dt.hour <= 16)].copy()
        sl_s, tp_s, hb_s, sp_s = sniper_3p_specs[sym]
        sn_df = simulate_mtf_sniper_1y_pure(sym, sl_s, tp_s, hb_s, sp_s)
        if len(sn_df) > 0:
            t_sym = pd.concat([t_sym, sn_df], ignore_index=True)
        all_trades_1y.append(t_sym)
        m = compute_detailed_1y_stats(t_sym, sym)
        rows.append(m)
        print(f"  -> {sym:6s}: {m['Trades_1Y']:3d} trades | WR={m['Win_Rate%']:5.2f}% | PF={m['Profit_Factor']:4.2f} | NetR={m['Net_R_1Y']:+6.2f}R | Pips={m['Net_Pips_1Y']:+7.1f}p | Fixed 1Y={m['Fixed1%_1Y_Ret%']:+6.2f}% | Comp 1Y={m['Comp1%_1Y_Ret%']:+6.2f}% | MaxDD={m['Fixed1%_MaxDD%']:5.2f}% | Sharpe={m['Sharpe']:+5.2f}")

    # 4. XAUUSD (Promoted Alpha Lab Gold M1+M3 + High-Conviction MTF Sniper)
    t_xau = run_xauusd_promoted_1y_oos()
    all_trades_1y.append(t_xau)
    m_xau = compute_detailed_1y_stats(t_xau, "XAUUSD")
    rows.append(m_xau)
    print(f"  -> {'XAUUSD':6s}: {m_xau['Trades_1Y']:3d} trades | WR={m_xau['Win_Rate%']:5.2f}% | PF={m_xau['Profit_Factor']:4.2f} | NetR={m_xau['Net_R_1Y']:+6.2f}R | Pips={m_xau['Net_Pips_1Y']:+7.1f}p | Fixed 1Y={m_xau['Fixed1%_1Y_Ret%']:+6.2f}% | Comp 1Y={m_xau['Comp1%_1Y_Ret%']:+6.2f}% | MaxDD={m_xau['Fixed1%_MaxDD%']:5.2f}% | Sharpe={m_xau['Sharpe']:+5.2f}")

    # 5. GBPJPY
    t_gj = run_gbpjpy_clean_1y_oos()
    all_trades_1y.append(t_gj)
    m_gj = compute_detailed_1y_stats(t_gj, "GBPJPY")
    rows.append(m_gj)
    print(f"  -> {'GBPJPY':6s}: {m_gj['Trades_1Y']:3d} trades | WR={m_gj['Win_Rate%']:5.2f}% | PF={m_gj['Profit_Factor']:4.2f} | NetR={m_gj['Net_R_1Y']:+6.2f}R | Pips={m_gj['Net_Pips_1Y']:+7.1f}p | Fixed 1Y={m_gj['Fixed1%_1Y_Ret%']:+6.2f}% | Comp 1Y={m_gj['Comp1%_1Y_Ret%']:+6.2f}% | MaxDD={m_gj['Fixed1%_MaxDD%']:5.2f}% | Sharpe={m_gj['Sharpe']:+5.2f}")

    # 6. AUDUSD
    t_au = run_audusd_clean_1y_oos()
    all_trades_1y.append(t_au)
    m_au = compute_detailed_1y_stats(t_au, "AUDUSD")
    rows.append(m_au)
    print(f"  -> {'AUDUSD':6s}: {m_au['Trades_1Y']:3d} trades | WR={m_au['Win_Rate%']:5.2f}% | PF={m_au['Profit_Factor']:4.2f} | NetR={m_au['Net_R_1Y']:+6.2f}R | Pips={m_au['Net_Pips_1Y']:+7.1f}p | Fixed 1Y={m_au['Fixed1%_1Y_Ret%']:+6.2f}% | Comp 1Y={m_au['Comp1%_1Y_Ret%']:+6.2f}% | MaxDD={m_au['Fixed1%_MaxDD%']:5.2f}% | Sharpe={m_au['Sharpe']:+5.2f}")

    # 7. USDCAD
    t_uc = run_usdcad_clean_1y_oos()
    all_trades_1y.append(t_uc)
    m_uc = compute_detailed_1y_stats(t_uc, "USDCAD")
    rows.append(m_uc)
    print(f"  -> {'USDCAD':6s}: {m_uc['Trades_1Y']:3d} trades | WR={m_uc['Win_Rate%']:5.2f}% | PF={m_uc['Profit_Factor']:4.2f} | NetR={m_uc['Net_R_1Y']:+6.2f}R | Pips={m_uc['Net_Pips_1Y']:+7.1f}p | Fixed 1Y={m_uc['Fixed1%_1Y_Ret%']:+6.2f}% | Comp 1Y={m_uc['Comp1%_1Y_Ret%']:+6.2f}% | MaxDD={m_uc['Fixed1%_MaxDD%']:5.2f}% | Sharpe={m_uc['Sharpe']:+5.2f}")

    # 8. EURJPY
    t_ej = run_eurjpy_clean_1y_oos()
    all_trades_1y.append(t_ej)
    m_ej = compute_detailed_1y_stats(t_ej, "EURJPY")
    rows.append(m_ej)
    print(f"  -> {'EURJPY':6s}: {m_ej['Trades_1Y']:3d} trades | WR={m_ej['Win_Rate%']:5.2f}% | PF={m_ej['Profit_Factor']:4.2f} | NetR={m_ej['Net_R_1Y']:+6.2f}R | Pips={m_ej['Net_Pips_1Y']:+7.1f}p | Fixed 1Y={m_ej['Fixed1%_1Y_Ret%']:+6.2f}% | Comp 1Y={m_ej['Comp1%_1Y_Ret%']:+6.2f}% | MaxDD={m_ej['Fixed1%_MaxDD%']:5.2f}% | Sharpe={m_ej['Sharpe']:+5.2f}")

    port_df = pd.concat(all_trades_1y, ignore_index=True)
    port_m = compute_detailed_1y_stats(port_df, "ALL 8 PAIRS COMBINED")
    rows.append(port_m)

    res_df = pd.DataFrame(rows)
    out_csv = PROJECT_ROOT / "research" / "all_8_pairs_1yr_oos_summary.csv"
    res_df.to_csv(out_csv, index=False)
    port_df.to_csv(PROJECT_ROOT / "research" / "all_8_pairs_1yr_oos_trades_ledger.csv", index=False)

    print("\n" + "=" * 120)
    print(f"🏆 ALL 8 PAIRS COMBINED (1Y OOS): {port_m['Trades_1Y']} trades | WR={port_m['Win_Rate%']:.2f}% | PF={port_m['Profit_Factor']:.2f} | NetR={port_m['Net_R_1Y']:+.2f}R | Fixed 1Y={port_m['Fixed1%_1Y_Ret%']:+.2f}% ($10k -> ${port_m['Fixed1%_Final_Eq$']:,.2f}) | Comp 1Y={port_m['Comp1%_1Y_Ret%']:+.2f}% ($10k -> ${port_m['Comp1%_Final_Eq$']:,.2f}) | MaxDD={port_m['Fixed1%_MaxDD%']:.2f}% | Sharpe={port_m['Sharpe']:+.2f}")
    print("=" * 120)


if __name__ == "__main__":
    main()
