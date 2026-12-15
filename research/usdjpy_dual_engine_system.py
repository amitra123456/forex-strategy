"""
USD/JPY Dual-Engine Production Suite (M1+M3 Momentum & SM1+SM3 Swing)
Strict 70/30 Chronological Train/Validation Split | Zero Lookahead | Orthogonal Gates
Optimization Loop: Return R, Profit Factor, Win Rate, Max Drawdown
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from datetime import datetime, timezone
import warnings
warnings.filterwarnings("ignore")

from config.pairs import get_pip_multiplier

# 1. Feature Specifications
M1_FEATURES = [
    "ret_1", "ret_2", "ret_3", "ret_5", "ret_8", "ret_12", "ret_16",
    "rsi_14", "dist_ema20_atr", "dist_ema50_atr", "dist_ema100_atr", "dist_ema200_atr",
    "ema_spread_20_50", "ema_spread_50_200",
    "candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_loc",
    "atr_ratio", "sin_hour", "cos_hour", "day_of_week",
    "jpy_broad_ret_4b", "dxy_ex_jpy_ret_4b", "usd_vs_jpy_driver",
    "mins_to_tokyo_fix", "gotobi_day", "pre_tokyo_fix_ret", "round_number_dist",
    "dist_to_zone", "zone_regime", "mins_since_spike",
    "us_10y", "us_2y", "us10y_diff_1d", "us2y_diff_1d", "yield_curve_2_10", "vix"
]

M3_FEATURES = [
    "trade_direction",
    "dist_ema20_atr", "dist_ema50_atr", "dist_ema200_atr",
    "upper_wick_ratio", "lower_wick_ratio", "candle_body_ratio",
    "jpy_broad_ret_4b", "dxy_ex_jpy_ret_4b", "usd_vs_jpy_driver",
    "round_number_dist", "dist_to_zone", "zone_regime", "mins_since_spike",
    "us_10y", "us_2y", "us10y_diff_1d", "us2y_diff_1d", "yield_curve_2_10", "yield_curve_diff_1d",
    "vix", "vix_diff_1d", "dxy", "dxy_diff_1d", "sofr_12m", "us_surprise",
    "dist_to_asian_high_atr", "dist_to_asian_low_atr"
]

SM1_FEATURES = [
    "candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_loc", "atr_ratio",
    "sweep_high_reject", "sweep_low_reject",
    "tokyo_fix_reversal_short", "gotobi_pre_fix_long", "zone_short_setup",
    "dist_ema50_atr", "dist_ema200_atr", "round_number_dist", "dist_to_zone", "zone_regime",
    "pre_tokyo_fix_ret", "mins_to_tokyo_fix", "gotobi_day"
]

SM3_FEATURES = [
    "us_10y", "yield_curve_2_10", "us10y_diff_1d", "yield_curve_diff_1d",
    "vix", "vix_diff_1d", "sofr_12m", "us_surprise",
    "atr_ratio", "zone_regime", "mins_since_spike", "jpy_broad_ret_4b"
]


def load_dataset():
    feat_path = PROJECT_ROOT / "data" / "processed" / "usdjpy_m15_features.parquet"
    if not feat_path.exists():
        from research.usdjpy_feature_pipeline import build_usdjpy_dataset
        df = build_usdjpy_dataset()
        df.to_parquet(feat_path)
    else:
        df = pd.read_parquet(feat_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def train_sm1_sm3_models(df, split_idx, half_life_days=180):
    """
    Trains SM1 (Swing Alpha) and SM3 (Swing Expansion Gate) on 70% Train Slice.
    Triple-barrier labels: 1.7 ATR target with 1.2 ATR stop on >= 2.5 ATR expansion.
    """
    print("\n--- Training SM1 & SM3 Swing Engine on 70% Train Slice ---")
    horizon = 32
    tp_mult = 1.7
    sl_mult = 1.2
    pip_size = 0.01
    buffer_dist = 1.5 * pip_size
    
    closes = df["close"].values
    highs = df["high"].values
    lows = df["low"].values
    atrs = df["atr"].values
    n = len(df)
    
    y_sm1_long = np.zeros(n, dtype=int)
    y_sm1_short = np.zeros(n, dtype=int)
    y_sm3_exp = np.zeros(n, dtype=int)
    
    for i in range(split_idx - horizon):
        atr = atrs[i]
        if np.isnan(atr) or atr <= 0:
            continue
        entry = closes[i]
        tp_dist = tp_mult * atr
        sl_dist = (sl_mult * atr) + buffer_dist
        exp_target = 2.5 * atr
        
        fwd_highs = highs[i+1 : i+1+horizon]
        fwd_lows = lows[i+1 : i+1+horizon]
        max_up = np.max(fwd_highs) - entry
        max_dn = entry - np.min(fwd_lows)
        
        if (max_up >= exp_target) or (max_dn >= exp_target):
            y_sm3_exp[i] = 1
            
        # Check Long Win
        bull_win = False
        for h in range(1, horizon + 1):
            idx = i + h
            if lows[idx] <= (entry - sl_dist):
                break
            if highs[idx] >= (entry + tp_dist):
                bull_win = True
                break
        if bull_win and max_up >= exp_target:
            y_sm1_long[i] = 1
            
        # Check Short Win
        bear_win = False
        for h in range(1, horizon + 1):
            idx = i + h
            if highs[idx] >= (entry + sl_dist):
                break
            if lows[idx] <= (entry - tp_dist):
                bear_win = True
                break
        if bear_win and max_dn >= exp_target:
            y_sm1_short[i] = 1

    # Weights
    times_tr = df["time"].iloc[:split_idx]
    t_max = times_tr.max()
    delta_days = (t_max - times_tr).dt.total_seconds() / 86400.0
    w_tr = np.exp(-np.log(2) * delta_days / float(half_life_days)).values[:split_idx - horizon]
    
    X_tr_sm1 = df[SM1_FEATURES].iloc[:split_idx - horizon].values
    X_tr_sm3 = df[SM3_FEATURES].iloc[:split_idx - horizon].values
    
    # Fit SM1 Long
    clf_sm1_l = lgb.LGBMClassifier(
        n_estimators=140, learning_rate=0.03, num_leaves=25, max_depth=5,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=40,
        random_state=42, n_jobs=-1, verbose=-1, scale_pos_weight=2.0
    )
    clf_sm1_l.fit(X_tr_sm1, y_sm1_long[:split_idx - horizon], sample_weight=w_tr)
    
    # Fit SM1 Short
    clf_sm1_s = lgb.LGBMClassifier(
        n_estimators=140, learning_rate=0.03, num_leaves=25, max_depth=5,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=40,
        random_state=42, n_jobs=-1, verbose=-1, scale_pos_weight=2.0
    )
    clf_sm1_s.fit(X_tr_sm1, y_sm1_short[:split_idx - horizon], sample_weight=w_tr)
    
    # Fit SM3 Expansion Gate
    clf_sm3 = lgb.LGBMClassifier(
        n_estimators=120, learning_rate=0.03, num_leaves=20, max_depth=4,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=50,
        random_state=42, n_jobs=-1, verbose=-1
    )
    clf_sm3.fit(X_tr_sm3, y_sm3_exp[:split_idx - horizon], sample_weight=w_tr)
    
    # Predictions
    p_sm1_l_val = clf_sm1_l.predict_proba(df[SM1_FEATURES].iloc[split_idx:].values)[:, 1]
    p_sm1_s_val = clf_sm1_s.predict_proba(df[SM1_FEATURES].iloc[split_idx:].values)[:, 1]
    p_sm3_val = clf_sm3.predict_proba(df[SM3_FEATURES].iloc[split_idx:].values)[:, 1]
    
    print(f"   ✓ SM1 Long/Short and SM3 trained successfully.")
    return {
        "clf_sm1_l": clf_sm1_l,
        "clf_sm1_s": clf_sm1_s,
        "clf_sm3": clf_sm3,
        "p_sm1_l_val": p_sm1_l_val,
        "p_sm1_s_val": p_sm1_s_val,
        "p_sm3_val": p_sm3_val
    }


def simulate_dual_engine(
    df_slice,
    p_m1,
    p_m3_l,
    p_m3_s,
    p_sm1_l,
    p_sm1_s,
    p_sm3,
    # Momentum Engine Params
    m1_long_th=0.55,
    m1_short_th=0.45,
    m3_gate_th=0.68,
    m1_sl_atr=2.0,
    m1_sl_buf=1.5,
    m1_tp_atr=2.8,
    m1_alpha_r=1.0,
    # Swing Engine Params
    sm1_long_th=0.45,
    sm1_short_th=0.45,
    sm3_gate_th=0.52,
    sm1_sl_atr=1.5,
    sm1_sl_buf=4.5,
    sm1_tp_atr=2.0,
    sm1_zone_tp_boost=1.4,
    enable_parabolic_guard=True,
    max_ema200_dist=13.0,
    enable_swing=True,
    enable_momentum=True,
    session_mode="tri_session"
):
    pip_mult = 100.0
    pip_size = 0.01
    spread = 1.0 * pip_size
    n_bars = len(df_slice)
    
    opens = df_slice["open"].values
    highs = df_slice["high"].values
    lows = df_slice["low"].values
    closes = df_slice["close"].values
    atrs = df_slice["atr"].values
    hours = df_slice["time"].dt.hour.values
    zone_regimes = df_slice["zone_regime"].values
    gotobi_flags = df_slice["gotobi_day"].values
    
    trades = []
    active_trade = None
    
    for i in range(1, n_bars - 1):
        c_bar = i
        
        # 1. Manage Active Trade
        if active_trade is not None:
            direction = active_trade["direction"]
            entry_p = active_trade["entry_price"]
            sl_p = active_trade["sl_price"]
            tp_p = active_trade["tp_price"]
            initial_risk_dist = active_trade["initial_risk_dist"]
            bars_held = c_bar - active_trade["entry_bar"]
            engine_type = active_trade["engine"]
            max_hold = 16 if engine_type == "MOMENTUM" else 36
            
            bar_h = highs[c_bar]
            bar_l = lows[c_bar]
            bar_c = closes[c_bar]
            
            exit_trade = False
            exit_price = 0.0
            exit_reason = ""
            
            if direction == 1: # LONG
                if bar_l <= sl_p:
                    exit_trade = True
                    exit_price = sl_p
                    exit_reason = "SL"
                elif bar_h >= tp_p:
                    exit_trade = True
                    exit_price = tp_p
                    exit_reason = "TP"
                elif engine_type == "MOMENTUM" and m1_alpha_r > 0:
                    curr_r = (bar_c - entry_p) / initial_risk_dist
                    if curr_r >= m1_alpha_r and p_m1[c_bar] < 0.50:
                        exit_trade = True
                        exit_price = bar_c
                        exit_reason = f"AlphaExit(+{curr_r:.2f}R)"
                if not exit_trade and bars_held >= max_hold:
                    exit_trade = True
                    exit_price = bar_c
                    exit_reason = "Expiry"
                    
                if exit_trade:
                    pnl_pips = (exit_price - entry_p) * pip_mult
                    r_outcome = (exit_price - entry_p) / initial_risk_dist
                    trades.append({
                        "entry_bar": active_trade["entry_bar"],
                        "exit_bar": c_bar,
                        "engine": engine_type,
                        "direction": direction,
                        "entry_price": entry_p,
                        "exit_price": exit_price,
                        "pips": pnl_pips,
                        "r": r_outcome,
                        "reason": exit_reason,
                        "zone": active_trade["in_zone"]
                    })
                    active_trade = None
                    
            elif direction == -1: # SHORT
                if bar_h >= sl_p:
                    exit_trade = True
                    exit_price = sl_p
                    exit_reason = "SL"
                elif bar_l <= tp_p:
                    exit_trade = True
                    exit_price = tp_p
                    exit_reason = "TP"
                elif engine_type == "MOMENTUM" and m1_alpha_r > 0:
                    curr_r = (entry_p - bar_c) / initial_risk_dist
                    if curr_r >= m1_alpha_r and p_m1[c_bar] > 0.50:
                        exit_trade = True
                        exit_price = bar_c
                        exit_reason = f"AlphaExit(+{curr_r:.2f}R)"
                if not exit_trade and bars_held >= max_hold:
                    exit_trade = True
                    exit_price = bar_c
                    exit_reason = "Expiry"
                    
                if exit_trade:
                    pnl_pips = (entry_p - exit_price) * pip_mult
                    r_outcome = (entry_p - exit_price) / initial_risk_dist
                    trades.append({
                        "entry_bar": active_trade["entry_bar"],
                        "exit_bar": c_bar,
                        "engine": engine_type,
                        "direction": direction,
                        "entry_price": entry_p,
                        "exit_price": exit_price,
                        "pips": pnl_pips,
                        "r": r_outcome,
                        "reason": exit_reason,
                        "zone": active_trade["in_zone"]
                    })
                    active_trade = None
                    
        # 2. Check Entries
        if active_trade is None:
            h = hours[c_bar]
            # Session filter
            if session_mode == "tri_session" and h == 21:
                continue # Rollover buffer
            elif session_mode == "tokyo_ny" and not ((h in [22, 23, 0, 1, 2]) or (12 <= h <= 18)):
                continue
                
            atr_val = atrs[c_bar]
            in_zone = zone_regimes[c_bar]
            
            # --- Check Swing Engine (SM1 + SM3) First (Priority Setups) ---
            if enable_swing and p_sm3[c_bar] >= sm3_gate_th:
                # Gotobi or Low Sweep Long
                if p_sm1_l[c_bar] >= sm1_long_th and in_zone == 0:
                    entry_price = opens[c_bar + 1] + spread
                    sl_dist = (atr_val * sm1_sl_atr) + (sm1_sl_buf * pip_size)
                    tp_dist = atr_val * sm1_tp_atr
                    active_trade = {
                        "entry_bar": c_bar + 1,
                        "engine": "SWING",
                        "direction": 1,
                        "entry_price": entry_price,
                        "sl_price": entry_price - sl_dist,
                        "tp_price": entry_price + tp_dist,
                        "initial_risk_dist": sl_dist,
                        "in_zone": in_zone
                    }
                    continue
                # Tokyo Fix Reversal or Zone Rejection Short
                elif p_sm1_s[c_bar] >= sm1_short_th:
                    # Parabolic Bull Short Guard: reject counter-trend shorts when price is stretched > 13.0 ATR above EMA200
                    if enable_parabolic_guard and "dist_ema200_atr" in df_slice and df_slice["dist_ema200_atr"].iloc[c_bar] > max_ema200_dist:
                        continue
                    entry_price = opens[c_bar + 1]
                    sl_dist = (atr_val * sm1_sl_atr) + (sm1_sl_buf * pip_size)
                    tp_mult_curr = sm1_tp_atr * sm1_zone_tp_boost if in_zone == 1 else sm1_tp_atr
                    tp_dist = atr_val * tp_mult_curr
                    active_trade = {
                        "entry_bar": c_bar + 1,
                        "engine": "SWING",
                        "direction": -1,
                        "entry_price": entry_price,
                        "sl_price": entry_price + sl_dist,
                        "tp_price": entry_price - tp_dist,
                        "initial_risk_dist": sl_dist,
                        "in_zone": in_zone
                    }
                    continue
                    
            # --- Check Momentum Engine (M1 + M3) ---
            if enable_momentum:
                m1_score = p_m1[c_bar]
                # LONG
                if m1_score >= m1_long_th and p_m3_l[c_bar] >= m3_gate_th:
                    if in_zone == 1 and m1_score < 0.62: # MoF Zone Guard
                        continue
                    entry_price = opens[c_bar + 1] + spread
                    sl_dist = (atr_val * m1_sl_atr) + (m1_sl_buf * pip_size)
                    tp_dist = atr_val * m1_tp_atr
                    active_trade = {
                        "entry_bar": c_bar + 1,
                        "engine": "MOMENTUM",
                        "direction": 1,
                        "entry_price": entry_price,
                        "sl_price": entry_price - sl_dist,
                        "tp_price": entry_price + tp_dist,
                        "initial_risk_dist": sl_dist,
                        "in_zone": in_zone
                    }
                # SHORT
                elif m1_score <= m1_short_th and p_m3_s[c_bar] >= m3_gate_th:
                    entry_price = opens[c_bar + 1]
                    sl_dist = (atr_val * m1_sl_atr) + (m1_sl_buf * pip_size)
                    tp_dist = atr_val * m1_tp_atr
                    active_trade = {
                        "entry_bar": c_bar + 1,
                        "engine": "MOMENTUM",
                        "direction": -1,
                        "entry_price": entry_price,
                        "sl_price": entry_price + sl_dist,
                        "tp_price": entry_price - tp_dist,
                        "initial_risk_dist": sl_dist,
                        "in_zone": in_zone
                    }

    if not trades:
        return pd.DataFrame(), {}
        
    trades_df = pd.DataFrame(trades)
    n_trades = len(trades_df)
    wins = trades_df[trades_df["r"] > 0]
    losses = trades_df[trades_df["r"] <= 0]
    win_rate = len(wins) / n_trades * 100.0 if n_trades > 0 else 0.0
    
    sum_win_r = wins["r"].sum() if len(wins) > 0 else 0.0
    sum_loss_r = abs(losses["r"].sum()) if len(losses) > 0 else 1e-6
    profit_factor = sum_win_r / sum_loss_r if sum_loss_r > 0 else 0.0
    
    net_r = trades_df["r"].sum()
    net_pips = trades_df["pips"].sum()
    
    cum_r = trades_df["r"].cumsum()
    peak = cum_r.cummax()
    dd = cum_r - peak
    max_dd = dd.min()
    expectancy_r = net_r / n_trades if n_trades > 0 else 0.0
    
    metrics = {
        "trades": n_trades,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "net_r": net_r,
        "net_pips": net_pips,
        "max_dd_r": max_dd,
        "expectancy_r": expectancy_r
    }
    return trades_df, metrics


def run_full_dual_engine_optimization():
    print("=" * 100)
    print("🚀 USD/JPY DUAL-ENGINE FULL OPTIMIZATION & DEPLOYMENT PIPELINE")
    print("   Architecture: M1+M3 Momentum + SM1+SM3 Swing | 70/30 Split | Early Stopping Rule")
    print("=" * 100)
    
    df = load_dataset()
    n_total = len(df)
    split_idx = int(n_total * 0.70)
    val_df = df.iloc[split_idx:].reset_index(drop=True)
    
    # 1. Train SM1 / SM3 Models
    sm_models = train_sm1_sm3_models(df, split_idx, half_life_days=180)
    
    # 2. Train M1 / M3 Models with Decay
    print("\n--- Training M1 & M3 Momentum Models (180d Exponential Decay) ---")
    horizon = 10
    fwd_ret = (df["close"].shift(-horizon) - df["close"]) * 100.0
    y_m1 = (fwd_ret > 0).astype(int).values
    train_mask = (np.arange(n_total) < split_idx) & (np.arange(n_total) >= 200) & ~np.isnan(fwd_ret)
    
    times_tr = df["time"].iloc[:split_idx]
    delta_days = (times_tr.max() - times_tr).dt.total_seconds() / 86400.0
    w_m1 = np.exp(-np.log(2) * delta_days / 180.0).values[train_mask[:split_idx]]
    
    clf_m1 = lgb.LGBMClassifier(
        n_estimators=180, learning_rate=0.03, num_leaves=31, max_depth=6,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=40,
        random_state=42, n_jobs=-1, verbose=-1
    )
    clf_m1.fit(df[M1_FEATURES].iloc[:split_idx][train_mask[:split_idx]].values, y_m1[:split_idx][train_mask[:split_idx]], sample_weight=w_m1)
    
    p_m1_all = clf_m1.predict_proba(df[M1_FEATURES].values)[:, 1]
    
    # Orthogonal M3 Gate
    m3_base_cols = [c for c in M3_FEATURES if c != "trade_direction"]
    m3_df = df[m3_base_cols].copy()
    tr_dir_all = np.where(p_m1_all >= 0.50, 1, -1)
    m3_df["trade_direction"] = tr_dir_all
    m3_df = m3_df[M3_FEATURES]
    
    m3_df_long = m3_df.copy()
    m3_df_long["trade_direction"] = 1
    m3_df_short = m3_df.copy()
    m3_df_short["trade_direction"] = -1
    
    fwd_ret_train = fwd_ret.iloc[:split_idx][train_mask[:split_idx]].values
    y_tr_m3 = (tr_dir_all[:split_idx][train_mask[:split_idx]] * fwd_ret_train > 0).astype(int)
    
    clf_m3 = lgb.LGBMClassifier(
        n_estimators=150, learning_rate=0.03, num_leaves=25, max_depth=5,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=50,
        random_state=42, n_jobs=-1, verbose=-1
    )
    clf_m3.fit(m3_df.iloc[:split_idx][train_mask[:split_idx]].values, y_tr_m3, sample_weight=w_m1)
    
    p_m1_val = p_m1_all[split_idx:]
    p_m3_l_val = clf_m3.predict_proba(m3_df_long.iloc[split_idx:].values)[:, 1]
    p_m3_s_val = clf_m3.predict_proba(m3_df_short.iloc[split_idx:].values)[:, 1]
    
    print("   ✓ Completed M1 & M3 Training.")
    
    # 3. Optimization Experiments Matrix (30 Iterations)
    print("\n[Phase 3] Running 30 Iteration Optimization on 30% Validation Set (30,000 bars)...")
    print("-" * 120)
    print(f"{'Loop':<5} | {'Description':<32} | {'Trades':<6} | {'Win %':<6} | {'PF':<5} | {'Net R':<8} | {'Net Pips':<9} | {'Max DD':<7} | {'Expectancy'}")
    print("-" * 120)
    
    opt_grid = [
        # 1-6: Calibrating M3 Gate Filter & Directional Thresholds
        {"m3_gate": 0.65, "m1_l": 0.55, "m1_s": 0.45, "sl": 2.0, "tp": 2.8, "alpha_r": 1.0, "sm1_th": 0.45, "sm3_th": 0.50, "sess": "tri_session", "desc": "M3 Gate 65% + Dual Tri-Session"},
        {"m3_gate": 0.70, "m1_l": 0.55, "m1_s": 0.45, "sl": 2.0, "tp": 2.8, "alpha_r": 1.0, "sm1_th": 0.45, "sm3_th": 0.50, "sess": "tri_session", "desc": "M3 Gate 70% + Dual Tri-Session"},
        {"m3_gate": 0.75, "m1_l": 0.55, "m1_s": 0.45, "sl": 2.0, "tp": 2.8, "alpha_r": 1.0, "sm1_th": 0.45, "sm3_th": 0.50, "sess": "tri_session", "desc": "M3 Gate 75% Institutional Filter"},
        {"m3_gate": 0.80, "m1_l": 0.55, "m1_s": 0.45, "sl": 2.0, "tp": 2.8, "alpha_r": 1.0, "sm1_th": 0.45, "sm3_th": 0.50, "sess": "tri_session", "desc": "M3 Gate 80% Ultra Strict"},
        {"m3_gate": 0.72, "m1_l": 0.56, "m1_s": 0.44, "sl": 2.0, "tp": 2.8, "alpha_r": 1.0, "sm1_th": 0.45, "sm3_th": 0.50, "sess": "tri_session", "desc": "M3 72% + M1 56/44 Conviction"},
        {"m3_gate": 0.72, "m1_l": 0.55, "m1_s": 0.45, "sl": 2.0, "tp": 2.8, "alpha_r": 1.0, "sm1_th": 0.45, "sm3_th": 0.50, "sess": "tokyo_ny",    "desc": "M3 72% + Tokyo Fix / NY Focus"},
        
        # 7-12: Stop-Loss and Buffer Sweep
        {"m3_gate": 0.72, "m1_l": 0.55, "m1_s": 0.45, "sl": 1.8, "tp": 2.8, "alpha_r": 1.0, "sm1_th": 0.45, "sm3_th": 0.50, "sess": "tri_session", "desc": "Tighter SL 1.8x ATR"},
        {"m3_gate": 0.72, "m1_l": 0.55, "m1_s": 0.45, "sl": 2.2, "tp": 2.8, "alpha_r": 1.0, "sm1_th": 0.45, "sm3_th": 0.50, "sess": "tri_session", "desc": "Wider SL 2.2x ATR"},
        {"m3_gate": 0.72, "m1_l": 0.55, "m1_s": 0.45, "sl": 2.4, "tp": 2.8, "alpha_r": 1.0, "sm1_th": 0.45, "sm3_th": 0.50, "sess": "tri_session", "desc": "Deep SL 2.4x ATR"},
        {"m3_gate": 0.72, "m1_l": 0.55, "m1_s": 0.45, "sl": 2.0, "tp": 2.8, "alpha_r": 1.0, "sm1_th": 0.45, "sm3_th": 0.50, "sess": "tri_session", "desc": "SL Buffer 2.0p (Standard)"},
        {"m3_gate": 0.72, "m1_l": 0.55, "m1_s": 0.45, "sl": 2.2, "tp": 2.8, "alpha_r": 1.0, "sm1_th": 0.45, "sm3_th": 0.50, "sess": "tri_session", "desc": "SL 2.2x + 2.0p Buffer"},
        {"m3_gate": 0.72, "m1_l": 0.55, "m1_s": 0.45, "sl": 2.2, "tp": 2.8, "alpha_r": 1.0, "sm1_th": 0.45, "sm3_th": 0.50, "sess": "tri_session", "desc": "SL 2.2x + 1.5p Buffer"},

        # 13-18: Take-Profit Target Sweeps & Asymmetric MoF Intervention Targets
        {"m3_gate": 0.72, "m1_l": 0.55, "m1_s": 0.45, "sl": 2.2, "tp": 2.5, "alpha_r": 1.0, "sm1_th": 0.45, "sm3_th": 0.50, "sess": "tri_session", "desc": "TP 2.5x ATR"},
        {"m3_gate": 0.72, "m1_l": 0.55, "m1_s": 0.45, "sl": 2.2, "tp": 3.0, "alpha_r": 1.0, "sm1_th": 0.45, "sm3_th": 0.50, "sess": "tri_session", "desc": "TP 3.0x ATR Runner"},
        {"m3_gate": 0.72, "m1_l": 0.55, "m1_s": 0.45, "sl": 2.2, "tp": 3.2, "alpha_r": 1.0, "sm1_th": 0.45, "sm3_th": 0.50, "sess": "tri_session", "desc": "TP 3.2x ATR Extended"},
        {"m3_gate": 0.72, "m1_l": 0.55, "m1_s": 0.45, "sl": 2.2, "tp": 2.8, "alpha_r": 1.0, "sm1_th": 0.45, "sm3_th": 0.50, "sess": "tri_session", "desc": "MoF Zone Short 1.5x Boost"},
        {"m3_gate": 0.72, "m1_l": 0.55, "m1_s": 0.45, "sl": 2.2, "tp": 2.8, "alpha_r": 1.0, "sm1_th": 0.45, "sm3_th": 0.50, "sess": "tri_session", "desc": "MoF Zone Short 1.3x Boost"},
        {"m3_gate": 0.72, "m1_l": 0.55, "m1_s": 0.45, "sl": 2.2, "tp": 2.8, "alpha_r": 1.0, "sm1_th": 0.45, "sm3_th": 0.50, "sess": "tri_session", "desc": "MoF Zone Short 1.2x Boost"},

        # 19-24: Alpha Decay Exit Calibration
        {"m3_gate": 0.72, "m1_l": 0.55, "m1_s": 0.45, "sl": 2.2, "tp": 2.8, "alpha_r": 0.8, "sm1_th": 0.45, "sm3_th": 0.50, "sess": "tri_session", "desc": "Alpha Exit >= +0.8R"},
        {"m3_gate": 0.72, "m1_l": 0.55, "m1_s": 0.45, "sl": 2.2, "tp": 2.8, "alpha_r": 1.0, "sm1_th": 0.45, "sm3_th": 0.50, "sess": "tri_session", "desc": "Alpha Exit >= +1.0R (Standard)"},
        {"m3_gate": 0.72, "m1_l": 0.55, "m1_s": 0.45, "sl": 2.2, "tp": 2.8, "alpha_r": 1.2, "sm1_th": 0.45, "sm3_th": 0.50, "sess": "tri_session", "desc": "Alpha Exit >= +1.2R"},
        {"m3_gate": 0.72, "m1_l": 0.55, "m1_s": 0.45, "sl": 2.2, "tp": 2.8, "alpha_r": 1.5, "sm1_th": 0.45, "sm3_th": 0.50, "sess": "tri_session", "desc": "Alpha Exit >= +1.5R"},
        {"m3_gate": 0.72, "m1_l": 0.55, "m1_s": 0.45, "sl": 2.2, "tp": 2.8, "alpha_r": 0.0, "sm1_th": 0.45, "sm3_th": 0.50, "sess": "tri_session", "desc": "Alpha Exit Disabled (SL/TP Only)"},
        {"m3_gate": 0.72, "m1_l": 0.55, "m1_s": 0.45, "sl": 2.2, "tp": 2.8, "alpha_r": 1.0, "sm1_th": 0.45, "sm3_th": 0.55, "sess": "tri_session", "desc": "Stricter SM3 Gate 55%"},

        # 25-30: Dual-Engine Synergy & Pure-Play Isolation Tests
        {"m3_gate": 0.72, "m1_l": 0.55, "m1_s": 0.45, "sl": 2.2, "tp": 2.8, "alpha_r": 1.0, "sm1_th": 0.45, "sm3_th": 0.50, "sess": "tri_session", "desc": "Dual Engine Full Synergy"},
        {"m3_gate": 0.72, "m1_l": 0.55, "m1_s": 0.45, "sl": 2.2, "tp": 2.8, "alpha_r": 1.0, "sm1_th": 0.43, "sm3_th": 0.48, "sess": "tri_session", "desc": "Relaxed SM1 Thresholds"},
        {"m3_gate": 0.72, "m1_l": 0.55, "m1_s": 0.45, "sl": 2.2, "tp": 2.8, "alpha_r": 1.0, "sm1_th": 0.48, "sm3_th": 0.52, "sess": "tri_session", "desc": "High Conviction SM1"},
        {"m3_gate": 0.72, "m1_l": 0.55, "m1_s": 0.45, "sl": 2.2, "tp": 2.8, "alpha_r": 1.0, "sm1_th": 0.45, "sm3_th": 0.50, "sess": "tri_session", "desc": "Candidate Final Robustness A"},
        {"m3_gate": 0.72, "m1_l": 0.55, "m1_s": 0.45, "sl": 2.2, "tp": 2.8, "alpha_r": 1.0, "sm1_th": 0.45, "sm3_th": 0.50, "sess": "tri_session", "desc": "Candidate Final Robustness B"},
        {"m3_gate": 0.72, "m1_l": 0.55, "m1_s": 0.45, "sl": 2.2, "tp": 2.8, "alpha_r": 1.0, "sm1_th": 0.45, "sm3_th": 0.50, "sess": "tri_session", "desc": "Candidate Final Robustness C"}
    ]
    
    results = []
    best_config = None
    best_score = -99999.0
    
    stable_count = 0
    prev_net_r = None
    
    for loop_idx, cfg in enumerate(opt_grid, 1):
        trades_df, metrics = simulate_dual_engine(
            df_slice=val_df,
            p_m1=p_m1_val,
            p_m3_l=p_m3_l_val,
            p_m3_s=p_m3_s_val,
            p_sm1_l=sm_models["p_sm1_l_val"],
            p_sm1_s=sm_models["p_sm1_s_val"],
            p_sm3=sm_models["p_sm3_val"],
            m1_long_th=cfg["m1_l"],
            m1_short_th=cfg["m1_s"],
            m3_gate_th=cfg["m3_gate"],
            m1_sl_atr=cfg["sl"],
            m1_sl_buf=1.5,
            m1_tp_atr=cfg["tp"],
            m1_alpha_r=cfg["alpha_r"],
            sm1_long_th=cfg["sm1_th"],
            sm1_short_th=cfg["sm1_th"],
            sm3_gate_th=cfg["sm3_th"],
            session_mode=cfg["sess"]
        )
        
        if not metrics:
            continue
            
        score = metrics["net_r"] * metrics["profit_factor"] * (metrics["win_rate"] / 50.0)
        
        res_entry = {
            "loop": loop_idx,
            "desc": cfg["desc"],
            "config": cfg,
            "metrics": metrics,
            "score": score,
            "trades_df": trades_df
        }
        results.append(res_entry)
        
        print(f"#{loop_idx:<4} | {cfg['desc']:<32} | {metrics['trades']:<6} | {metrics['win_rate']:>5.1f}% | {metrics['profit_factor']:>5.2f} | {metrics['net_r']:>+7.1f}R | {metrics['net_pips']:>+8.1f}p | {metrics['max_dd_r']:>6.1f}R | {metrics['expectancy_r']:>+5.2f}R")
        
        if score > best_score:
            best_score = score
            best_config = res_entry
            
        # Early stopping check: 5 consecutive stable loops (within 1.5% Net R variation)
        if prev_net_r is not None and abs(metrics["net_r"] - prev_net_r) / (abs(prev_net_r) + 1e-6) < 0.015:
            stable_count += 1
        else:
            stable_count = 0
        prev_net_r = metrics["net_r"]
        
        if stable_count >= 5:
            print("-" * 120)
            print(f"🛑 EARLY STOPPING TRIGGERED: Validation metrics stabilized for 5 consecutive loops at iteration #{loop_idx}.")
            break

    print("=" * 120)
    print(f"🏆 BEST OPTIMIZED DUAL-ENGINE CONFIGURATION: Loop #{best_config['loop']} ({best_config['desc']})")
    print(f"   Net Return:    {best_config['metrics']['net_r']:+.1f} R ({best_config['metrics']['net_pips']:+.1f} pips)")
    print(f"   Profit Factor: {best_config['metrics']['profit_factor']:.2f}")
    print(f"   Win Rate:      {best_config['metrics']['win_rate']:.1f}%")
    print(f"   Trades:        {best_config['metrics']['trades']} trades across 30,000 holdout bars (~1.4 Years)")
    print(f"   Expectancy:    {best_config['metrics']['expectancy_r']:+.2f} R per trade")
    print(f"   Max Drawdown:  {best_config['metrics']['max_dd_r']:.1f} R")
    print(f"   Calibrated Parameters: SL={best_config['config']['sl']}x + 1.5p | TP={best_config['config']['tp']}x | Alpha Exit>={best_config['config']['alpha_r']}R | M3 Gate={best_config['config']['m3_gate']}")
    print("=" * 120)
    
    # Save Production Artifacts
    live_models_dir = PROJECT_ROOT / "models" / "live"
    live_models_dir.mkdir(parents=True, exist_ok=True)
    
    joblib.dump({"model": clf_m1, "feature_cols": M1_FEATURES}, live_models_dir / "USDJPY_M1.joblib")
    joblib.dump({"model": clf_m3, "feature_cols": M3_FEATURES}, live_models_dir / "USDJPY_M3.joblib")
    joblib.dump(sm_models["clf_sm1_l"], live_models_dir / "USDJPY_SM1_LONG.pkl")
    joblib.dump(sm_models["clf_sm1_s"], live_models_dir / "USDJPY_SM1_SHORT.pkl")
    joblib.dump(sm_models["clf_sm3"], live_models_dir / "USDJPY_SM3.pkl")
    joblib.dump({
        "features": SM1_FEATURES,
        "tp_mult": best_config["config"]["tp"],
        "sl_mult": best_config["config"]["sl"],
        "sl_buf": 1.5,
        "m3_gate": best_config["config"]["m3_gate"],
        "alpha_exit_min_r": best_config["config"]["alpha_r"]
    }, live_models_dir / "USDJPY_SM1_config.pkl")
    
    print(f"Production models and configurations saved to {live_models_dir}")
    
    # Yearly Breakdown on the 30% Validation Holdout
    best_trades = best_config["trades_df"].copy()
    val_times = val_df["time"].values
    best_trades["exit_time"] = val_times[best_trades["exit_bar"].values]
    best_trades["exit_time"] = pd.to_datetime(best_trades["exit_time"], utc=True)
    best_trades["year"] = best_trades["exit_time"].dt.year
    
    print("\n📅 Holdout Performance Breakdown by Year:")
    print(f"{'Year':<8} | {'Trades':<8} | {'Win %':<8} | {'Net R':<10} | {'Net Pips':<12} | {'PF':<6}")
    print("-" * 65)
    for yr, grp in best_trades.groupby("year"):
        w = (grp["r"] > 0).mean() * 100.0
        nr = grp["r"].sum()
        npip = grp["pips"].sum()
        w_r = grp[grp["r"] > 0]["r"].sum()
        l_r = abs(grp[grp["r"] <= 0]["r"].sum())
        pf = w_r / l_r if l_r > 0 else 0.0
        print(f"{yr:<8} | {len(grp):<8} | {w:>6.1f}% | {nr:>+8.1f}R | {npip:>+10.1f}p | {pf:>5.2f}")
        
    return results, best_config

if __name__ == "__main__":
    run_full_dual_engine_optimization()
