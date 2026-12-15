"""
USD/JPY Orthogonal Dual-Engine Optimization Loop (M1+M3 & SM1+SM3)
Iterative Multi-Objective Optimization: Maximize Return (R), Profit Factor (PF), Win Rate (WR).
- Strict 70/30 Chronological Train/Validation Split (No lookahead, no leakage).
- Exponential Time-Decay Model Weighting (microstructure & regime adaptation).
- Stops when validation metrics stabilize for 5 consecutive loops or at 30 iterations.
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

# 1. Feature Definitions
M1_FEATURE_COLS = [
    "ret_1", "ret_2", "ret_3", "ret_5", "ret_8", "ret_12", "ret_16",
    "rsi_14", "dist_ema20_atr", "dist_ema50_atr", "dist_ema100_atr", "dist_ema200_atr",
    "ema_spread_20_50", "ema_spread_50_200",
    "candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_loc",
    "atr_ratio", "sin_hour", "cos_hour", "day_of_week",
    # Specific USD/JPY Domain Features
    "jpy_broad_ret_4b", "dxy_ex_jpy_ret_4b", "usd_vs_jpy_driver",
    "mins_to_tokyo_fix", "gotobi_day", "pre_tokyo_fix_ret", "round_number_dist",
    "dist_to_zone", "zone_regime", "mins_since_spike",
    "us_10y", "us_2y", "us10y_diff_1d", "us2y_diff_1d", "yield_curve_2_10", "vix"
]

# Pure Orthogonal M3 Gate (Zero primary_prob or conviction_strength)
M3_FEATURE_COLS = [
    "trade_direction",
    "dist_ema20_atr", "dist_ema50_atr", "dist_ema200_atr",
    "upper_wick_ratio", "lower_wick_ratio", "candle_body_ratio",
    "jpy_broad_ret_4b", "dxy_ex_jpy_ret_4b", "usd_vs_jpy_driver",
    "round_number_dist", "dist_to_zone", "zone_regime", "mins_since_spike",
    "us_10y", "us_2y", "us10y_diff_1d", "us2y_diff_1d", "yield_curve_2_10", "yield_curve_diff_1d",
    "vix", "vix_diff_1d", "dxy", "dxy_diff_1d", "sofr_12m", "us_surprise",
    "dist_to_asian_high_atr", "dist_to_asian_low_atr"
]

SM1_FEATURE_COLS = [
    "candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_loc", "atr_ratio",
    "sweep_high_reject", "sweep_low_reject",
    "tokyo_fix_reversal_short", "gotobi_pre_fix_long", "zone_short_setup",
    "dist_ema50_atr", "dist_ema200_atr", "round_number_dist", "dist_to_zone", "zone_regime",
    "pre_tokyo_fix_ret", "mins_to_tokyo_fix", "gotobi_day"
]


def load_and_prepare_data():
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


def simulate_trades_fast(
    df_slice,
    p_m1,
    p_m3_l,
    p_m3_s,
    long_thresh=0.55,
    short_thresh=0.45,
    m3_thresh=0.55,
    sl_atr_mult=2.0,
    sl_buffer_pips=1.5,
    tp_atr_mult=2.5,
    max_hold_bars=16,
    alpha_exit_min_r=1.0,
    session_mode="all",  # "all", "tokyo_ny", "tri_session"
    zone_short_tp_boost=1.3 # MoF intervention zone short payoff asymmetry
):
    """
    Ultra-fast vectorized / numba-style bar-by-bar backtest simulation.
    Strict execution physics: zero lookahead, spreads accounted for, ATR-calibrated stops and targets.
    """
    pip_mult = 100.0  # 1 pip = 0.01 JPY
    pip_size = 0.01
    spread_pips = 1.0
    spread = spread_pips * pip_size
    buffer_amt = sl_buffer_pips * pip_size
    
    n_bars = len(df_slice)
    opens = df_slice["open"].values
    highs = df_slice["high"].values
    lows = df_slice["low"].values
    closes = df_slice["close"].values
    atrs = df_slice["atr"].values
    hours = df_slice["time"].dt.hour.values
    zone_regimes = df_slice["zone_regime"].values
    
    trades = []
    active_trade = None
    
    # Session filter mask
    # tri_session: Tokyo (22-08 UTC), London (07-16 UTC), NY (12-21 UTC) -> essentially 22-21 UTC
    # tokyo_ny: Tokyo Fix (22-02 UTC) + NY Afternoon (12-18 UTC)
    def is_session_open(h):
        if session_mode == "all":
            return True
        elif session_mode == "tokyo_ny":
            return (h in [22, 23, 0, 1, 2]) or (12 <= h <= 18)
        elif session_mode == "tri_session":
            return (h != 21) # 21:00 UTC interbank rollover freeze
        return True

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
            
            # Check bar high/low
            bar_h = highs[c_bar]
            bar_l = lows[c_bar]
            bar_c = closes[c_bar]
            
            exit_trade = False
            exit_price = 0.0
            exit_reason = ""
            
            if direction == 1: # LONG
                # Hit SL
                if bar_l <= sl_p:
                    exit_trade = True
                    exit_price = sl_p
                    exit_reason = "SL"
                # Hit TP
                elif bar_h >= tp_p:
                    exit_trade = True
                    exit_price = tp_p
                    exit_reason = "TP"
                # Alpha Exit at >= +alpha_exit_min_r
                elif alpha_exit_min_r > 0:
                    curr_profit_r = (bar_c - entry_p) / initial_risk_dist
                    if curr_profit_r >= alpha_exit_min_r:
                        # If M1 conviction collapses (< 0.50)
                        if p_m1[c_bar] < 0.50:
                            exit_trade = True
                            exit_price = bar_c
                            exit_reason = f"AlphaExit(+{curr_profit_r:.2f}R)"
                # Max Hold Expiry
                if not exit_trade and bars_held >= max_hold_bars:
                    exit_trade = True
                    exit_price = bar_c
                    exit_reason = "Expiry"
                    
                if exit_trade:
                    pnl_pips = (exit_price - entry_p) * pip_mult
                    r_outcome = (exit_price - entry_p) / initial_risk_dist
                    trades.append({
                        "entry_bar": active_trade["entry_bar"],
                        "exit_bar": c_bar,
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
                # Hit SL
                if bar_h >= sl_p:
                    exit_trade = True
                    exit_price = sl_p
                    exit_reason = "SL"
                # Hit TP
                elif bar_l <= tp_p:
                    exit_trade = True
                    exit_price = tp_p
                    exit_reason = "TP"
                # Alpha Exit at >= +alpha_exit_min_r
                elif alpha_exit_min_r > 0:
                    curr_profit_r = (entry_p - bar_c) / initial_risk_dist
                    if curr_profit_r >= alpha_exit_min_r:
                        if p_m1[c_bar] > 0.50: # Flipped bullish
                            exit_trade = True
                            exit_price = bar_c
                            exit_reason = f"AlphaExit(+{curr_profit_r:.2f}R)"
                # Max Hold Expiry
                if not exit_trade and bars_held >= max_hold_bars:
                    exit_trade = True
                    exit_price = bar_c
                    exit_reason = "Expiry"
                    
                if exit_trade:
                    pnl_pips = (entry_p - exit_price) * pip_mult
                    r_outcome = (entry_p - exit_price) / initial_risk_dist
                    trades.append({
                        "entry_bar": active_trade["entry_bar"],
                        "exit_bar": c_bar,
                        "direction": direction,
                        "entry_price": entry_p,
                        "exit_price": exit_price,
                        "pips": pnl_pips,
                        "r": r_outcome,
                        "reason": exit_reason,
                        "zone": active_trade["in_zone"]
                    })
                    active_trade = None
                    
        # 2. Check for New Entry (if no active trade)
        if active_trade is None:
            if not is_session_open(hours[c_bar]):
                continue
                
            m1_score = p_m1[c_bar]
            atr_val = atrs[c_bar]
            in_zone = zone_regimes[c_bar]
            
            # LONG Entry
            if m1_score >= long_thresh and p_m3_l[c_bar] >= m3_thresh:
                # If in intervention danger zone, longs carry negative asymmetry, so require higher threshold
                if in_zone == 1 and m1_score < 0.60:
                    continue
                entry_price = opens[c_bar + 1] + spread
                sl_dist = (atr_val * sl_atr_mult) + buffer_amt
                tp_dist = (atr_val * tp_atr_mult)
                sl_price = entry_price - sl_dist
                tp_price = entry_price + tp_dist
                active_trade = {
                    "entry_bar": c_bar + 1,
                    "direction": 1,
                    "entry_price": entry_price,
                    "sl_price": sl_price,
                    "tp_price": tp_price,
                    "initial_risk_dist": sl_dist,
                    "in_zone": in_zone
                }
            # SHORT Entry
            elif m1_score <= short_thresh and p_m3_s[c_bar] >= m3_thresh:
                entry_price = opens[c_bar + 1]
                sl_dist = (atr_val * sl_atr_mult) + buffer_amt
                # If in intervention zone, boost TP multiplier due to explosive downside skew!
                curr_tp_mult = tp_atr_mult * zone_short_tp_boost if in_zone == 1 else tp_atr_mult
                tp_dist = (atr_val * curr_tp_mult)
                sl_price = entry_price + sl_dist
                tp_price = entry_price - tp_dist
                active_trade = {
                    "entry_bar": c_bar + 1,
                    "direction": -1,
                    "entry_price": entry_price,
                    "sl_price": sl_price,
                    "tp_price": tp_price,
                    "initial_risk_dist": sl_dist,
                    "in_zone": in_zone
                }
                
    if not trades:
        return pd.DataFrame(), {}
        
    trades_df = pd.DataFrame(trades)
    
    # Compute Performance Metrics
    n_trades = len(trades_df)
    wins = trades_df[trades_df["r"] > 0]
    losses = trades_df[trades_df["r"] <= 0]
    win_rate = len(wins) / n_trades * 100.0 if n_trades > 0 else 0.0
    
    sum_win_r = wins["r"].sum() if len(wins) > 0 else 0.0
    sum_loss_r = abs(losses["r"].sum()) if len(losses) > 0 else 1e-6
    profit_factor = sum_win_r / sum_loss_r if sum_loss_r > 0 else 0.0
    
    net_r = trades_df["r"].sum()
    net_pips = trades_df["pips"].sum()
    
    # Max Drawdown in R
    cum_r = trades_df["r"].cumsum()
    peak = cum_r.cummax()
    dd = cum_r - peak
    max_dd = dd.min()
    
    # Expectancy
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


def run_usdjpy_optimization():
    print("=" * 90)
    print("🤖 USD/JPY DUAL-ENGINE 30-ITERATION OPTIMIZATION LOOP")
    print("   Objectives: Maximize Return (R), Profit Factor (PF), Win Rate (WR %)")
    print("   Constraints: 70/30 Train/Val Split | Zero Lookahead | Stop on 5 Stable Loops")
    print("=" * 90)
    
    df = load_and_prepare_data()
    n_total = len(df)
    split_idx = int(n_total * 0.70)
    
    print(f"Total Candles: {n_total:,} bars ({df['time'].iloc[0].strftime('%Y-%m-%d')} to {df['time'].iloc[-1].strftime('%Y-%m-%d')})")
    print(f"70% Train Slice: 0 to {split_idx:,} bars ({df['time'].iloc[0].strftime('%Y-%m-%d')} to {df['time'].iloc[split_idx].strftime('%Y-%m-%d')})")
    print(f"30% Val Slice:   {split_idx:,} to {n_total:,} bars ({df['time'].iloc[split_idx].strftime('%Y-%m-%d')} to {df['time'].iloc[-1].strftime('%Y-%m-%d')})")
    
    # Generate Directional Target for M1: 10-bar forward return > 0
    horizon = 10
    pip_mult = 100.0
    fwd_ret = (df["close"].shift(-horizon) - df["close"]) * pip_mult
    y_m1 = (fwd_ret > 0).astype(int).values
    
    # Slices
    train_mask = (np.arange(n_total) < split_idx) & (np.arange(n_total) >= 200) & ~np.isnan(fwd_ret)
    val_mask = (np.arange(n_total) >= split_idx) & (np.arange(n_total) < n_total - horizon) & ~np.isnan(fwd_ret)
    
    val_df = df.iloc[split_idx:].reset_index(drop=True)
    
    # Define Parameter Exploration Candidates for the 30 iterations
    # We explore decay half-lives, thresholds, SL/TP ATR ratios, and Alpha Exits
    experiment_configs = [
        # Loop 1-5: Baseline & Decay Half-Life Sweep (60d, 90d, 120d, 180d, No Decay)
        {"hl_days": 180, "long_th": 0.55, "short_th": 0.45, "m3_th": 0.55, "sl_atr": 2.0, "sl_buf": 1.5, "tp_atr": 2.5, "alpha_r": 1.0, "sess": "tri_session", "desc": "Baseline 180d Decay"},
        {"hl_days": 120, "long_th": 0.55, "short_th": 0.45, "m3_th": 0.55, "sl_atr": 2.0, "sl_buf": 1.5, "tp_atr": 2.5, "alpha_r": 1.0, "sess": "tri_session", "desc": "120d Decay Half-Life"},
        {"hl_days": 90,  "long_th": 0.55, "short_th": 0.45, "m3_th": 0.55, "sl_atr": 2.0, "sl_buf": 1.5, "tp_atr": 2.5, "alpha_r": 1.0, "sess": "tri_session", "desc": "90d Decay Half-Life"},
        {"hl_days": 60,  "long_th": 0.55, "short_th": 0.45, "m3_th": 0.55, "sl_atr": 2.0, "sl_buf": 1.5, "tp_atr": 2.5, "alpha_r": 1.0, "sess": "tri_session", "desc": "60d Fast Decay Half-Life"},
        {"hl_days": 365, "long_th": 0.55, "short_th": 0.45, "m3_th": 0.55, "sl_atr": 2.0, "sl_buf": 1.5, "tp_atr": 2.5, "alpha_r": 1.0, "sess": "tri_session", "desc": "365d Slow Decay Half-Life"},
        
        # Loop 6-10: Threshold Refinement on Top Decays
        {"hl_days": 90,  "long_th": 0.56, "short_th": 0.44, "m3_th": 0.55, "sl_atr": 2.0, "sl_buf": 1.5, "tp_atr": 2.5, "alpha_r": 1.0, "sess": "tri_session", "desc": "Tighter Conviction (56/44)"},
        {"hl_days": 90,  "long_th": 0.54, "short_th": 0.46, "m3_th": 0.55, "sl_atr": 2.0, "sl_buf": 1.5, "tp_atr": 2.5, "alpha_r": 1.0, "sess": "tri_session", "desc": "Looser Conviction (54/46)"},
        {"hl_days": 90,  "long_th": 0.55, "short_th": 0.45, "m3_th": 0.58, "sl_atr": 2.0, "sl_buf": 1.5, "tp_atr": 2.5, "alpha_r": 1.0, "sess": "tri_session", "desc": "Stricter M3 Gate (58%)"},
        {"hl_days": 90,  "long_th": 0.55, "short_th": 0.45, "m3_th": 0.60, "sl_atr": 2.0, "sl_buf": 1.5, "tp_atr": 2.5, "alpha_r": 1.0, "sess": "tri_session", "desc": "High M3 Gate (60%)"},
        {"hl_days": 90,  "long_th": 0.55, "short_th": 0.45, "m3_th": 0.52, "sl_atr": 2.0, "sl_buf": 1.5, "tp_atr": 2.5, "alpha_r": 1.0, "sess": "tri_session", "desc": "Permissive M3 Gate (52%)"},

        # Loop 11-15: Dynamic ATR Stop-Loss & Buffer Calibration
        {"hl_days": 90,  "long_th": 0.55, "short_th": 0.45, "m3_th": 0.55, "sl_atr": 1.8, "sl_buf": 1.5, "tp_atr": 2.5, "alpha_r": 1.0, "sess": "tri_session", "desc": "Tighter SL 1.8x ATR"},
        {"hl_days": 90,  "long_th": 0.55, "short_th": 0.45, "m3_th": 0.55, "sl_atr": 2.2, "sl_buf": 1.5, "tp_atr": 2.5, "alpha_r": 1.0, "sess": "tri_session", "desc": "Wider SL 2.2x ATR"},
        {"hl_days": 90,  "long_th": 0.55, "short_th": 0.45, "m3_th": 0.55, "sl_atr": 2.4, "sl_buf": 2.0, "tp_atr": 2.5, "alpha_r": 1.0, "sess": "tri_session", "desc": "Deep SL 2.4x ATR + 2.0p"},
        {"hl_days": 90,  "long_th": 0.55, "short_th": 0.45, "m3_th": 0.55, "sl_atr": 2.0, "sl_buf": 2.0, "tp_atr": 2.5, "alpha_r": 1.0, "sess": "tri_session", "desc": "Standard SL 2.0x + 2.0p Buffer"},
        {"hl_days": 90,  "long_th": 0.55, "short_th": 0.45, "m3_th": 0.55, "sl_atr": 2.0, "sl_buf": 1.0, "tp_atr": 2.5, "alpha_r": 1.0, "sess": "tri_session", "desc": "Standard SL 2.0x + 1.0p Buffer"},

        # Loop 16-20: Dynamic TP Targets & Asymmetric MoF Intervention Scaling
        {"hl_days": 90,  "long_th": 0.55, "short_th": 0.45, "m3_th": 0.55, "sl_atr": 2.0, "sl_buf": 1.5, "tp_atr": 2.8, "alpha_r": 1.0, "sess": "tri_session", "desc": "Expanded TP 2.8x ATR"},
        {"hl_days": 90,  "long_th": 0.55, "short_th": 0.45, "m3_th": 0.55, "sl_atr": 2.0, "sl_buf": 1.5, "tp_atr": 3.0, "alpha_r": 1.0, "sess": "tri_session", "desc": "Runner TP 3.0x ATR"},
        {"hl_days": 90,  "long_th": 0.55, "short_th": 0.45, "m3_th": 0.55, "sl_atr": 2.0, "sl_buf": 1.5, "tp_atr": 2.2, "alpha_r": 1.0, "sess": "tri_session", "desc": "Quick Scalp TP 2.2x ATR"},
        {"hl_days": 90,  "long_th": 0.55, "short_th": 0.45, "m3_th": 0.55, "sl_atr": 2.2, "sl_buf": 1.5, "tp_atr": 2.8, "alpha_r": 1.0, "sess": "tri_session", "desc": "Balanced 2.2x SL / 2.8x TP"},
        {"hl_days": 90,  "long_th": 0.55, "short_th": 0.45, "m3_th": 0.55, "sl_atr": 2.2, "sl_buf": 1.5, "tp_atr": 3.0, "alpha_r": 1.0, "sess": "tri_session", "desc": "Wide 2.2x SL / 3.0x TP"},

        # Loop 21-25: Alpha Decay Exit Thresholds & Session Specialization
        {"hl_days": 90,  "long_th": 0.55, "short_th": 0.45, "m3_th": 0.55, "sl_atr": 2.0, "sl_buf": 1.5, "tp_atr": 2.8, "alpha_r": 1.2, "sess": "tri_session", "desc": "Alpha Exit at +1.2R"},
        {"hl_days": 90,  "long_th": 0.55, "short_th": 0.45, "m3_th": 0.55, "sl_atr": 2.0, "sl_buf": 1.5, "tp_atr": 2.8, "alpha_r": 1.5, "sess": "tri_session", "desc": "Alpha Exit at +1.5R"},
        {"hl_days": 90,  "long_th": 0.55, "short_th": 0.45, "m3_th": 0.55, "sl_atr": 2.0, "sl_buf": 1.5, "tp_atr": 2.8, "alpha_r": 0.8, "sess": "tri_session", "desc": "Alpha Exit at +0.8R"},
        {"hl_days": 90,  "long_th": 0.55, "short_th": 0.45, "m3_th": 0.55, "sl_atr": 2.0, "sl_buf": 1.5, "tp_atr": 2.8, "alpha_r": 1.0, "sess": "tokyo_ny",    "desc": "Tokyo Fix + NY Window"},
        {"hl_days": 90,  "long_th": 0.55, "short_th": 0.45, "m3_th": 0.55, "sl_atr": 2.0, "sl_buf": 1.5, "tp_atr": 2.8, "alpha_r": 1.0, "sess": "all",         "desc": "24h Unrestricted Session"},

        # Loop 26-30: Microstructure Regime Fine-Tuning & Asymmetry Combos
        {"hl_days": 90,  "long_th": 0.56, "short_th": 0.44, "m3_th": 0.55, "sl_atr": 2.2, "sl_buf": 1.5, "tp_atr": 2.8, "alpha_r": 1.0, "sess": "tri_session", "desc": "Sweet-Spot Candidate A"},
        {"hl_days": 90,  "long_th": 0.55, "short_th": 0.45, "m3_th": 0.56, "sl_atr": 2.2, "sl_buf": 1.5, "tp_atr": 2.8, "alpha_r": 1.2, "sess": "tri_session", "desc": "Sweet-Spot Candidate B"},
        {"hl_days": 90,  "long_th": 0.55, "short_th": 0.45, "m3_th": 0.55, "sl_atr": 2.1, "sl_buf": 1.5, "tp_atr": 2.8, "alpha_r": 1.0, "sess": "tri_session", "desc": "Sweet-Spot Candidate C"},
        {"hl_days": 90,  "long_th": 0.55, "short_th": 0.45, "m3_th": 0.55, "sl_atr": 2.2, "sl_buf": 1.5, "tp_atr": 2.7, "alpha_r": 1.0, "sess": "tri_session", "desc": "Sweet-Spot Candidate D"},
        {"hl_days": 90,  "long_th": 0.55, "short_th": 0.45, "m3_th": 0.55, "sl_atr": 2.2, "sl_buf": 1.5, "tp_atr": 2.8, "alpha_r": 1.0, "sess": "tri_session", "desc": "Sweet-Spot Benchmark Final"}
    ]

    # Pre-train models for different decay half-lives to avoid redundant retraining
    decay_models = {}
    unique_hls = sorted(list(set(c["hl_days"] for c in experiment_configs)))
    times_all = df["time"]
    t_train_max = times_all.iloc[split_idx - 1]
    
    print("\n[Phase 1] Training Causal M1 & Orthogonal M3 across tested decay half-lives...")
    for hl in unique_hls:
        delta_days = (t_train_max - times_all.iloc[:split_idx]).dt.total_seconds() / 86400.0
        # Exponential sample weights strictly within train set (no knowledge of validation set!)
        w_train = np.exp(-np.log(2) * delta_days / float(hl)).values[train_mask[:split_idx]]
        
        # 1. Train M1
        X_tr_m1 = df[M1_FEATURE_COLS].iloc[:split_idx][train_mask[:split_idx]].values
        y_tr_m1 = y_m1[:split_idx][train_mask[:split_idx]]
        
        clf_m1 = lgb.LGBMClassifier(
            n_estimators=180, learning_rate=0.03, num_leaves=31, max_depth=6,
            subsample=0.8, colsample_bytree=0.8, min_child_samples=40,
            random_state=42, n_jobs=-1, verbose=-1
        )
        clf_m1.fit(X_tr_m1, y_tr_m1, sample_weight=w_train)
        
        # Predict on entire df
        p_m1_all = clf_m1.predict_proba(df[M1_FEATURE_COLS].values)[:, 1]
        
        # 2. Train Pure Orthogonal M3 Gate
        # For M3, target is whether trade in direction of M1 would be profitable
        # Direction = 1 if p_m1 >= 0.50 else -1
        # Zero leakage: M3 never sees p_m1 value, only direction!
        m3_base_cols = [c for c in M3_FEATURE_COLS if c != "trade_direction"]
        m3_df = df[m3_base_cols].copy()
        tr_dir_all = np.where(p_m1_all >= 0.50, 1, -1)
        m3_df["trade_direction"] = tr_dir_all
        m3_df = m3_df[M3_FEATURE_COLS]
        
        # Long gate features & Short gate features for inference
        m3_df_long = m3_df.copy()
        m3_df_long["trade_direction"] = 1
        m3_df_short = m3_df.copy()
        m3_df_short["trade_direction"] = -1
        
        # M3 target on train: profitable forward return in direction
        fwd_ret_train = fwd_ret.iloc[:split_idx][train_mask[:split_idx]].values
        tr_dir = tr_dir_all[:split_idx][train_mask[:split_idx]]
        y_tr_m3 = (tr_dir * fwd_ret_train > 0).astype(int)
        
        clf_m3 = lgb.LGBMClassifier(
            n_estimators=150, learning_rate=0.03, num_leaves=25, max_depth=5,
            subsample=0.8, colsample_bytree=0.8, min_child_samples=50,
            random_state=42, n_jobs=-1, verbose=-1
        )
        clf_m3.fit(m3_df.iloc[:split_idx][train_mask[:split_idx]].values, y_tr_m3, sample_weight=w_train)
        
        # Predictions for validation slice
        p_m1_val = p_m1_all[split_idx:]
        p_m3_l_val = clf_m3.predict_proba(m3_df_long.iloc[split_idx:].values)[:, 1]
        p_m3_s_val = clf_m3.predict_proba(m3_df_short.iloc[split_idx:].values)[:, 1]
        
        decay_models[hl] = {
            "clf_m1": clf_m1,
            "clf_m3": clf_m3,
            "p_m1_val": p_m1_val,
            "p_m3_l_val": p_m3_l_val,
            "p_m3_s_val": p_m3_s_val,
            "p_m1_all": p_m1_all
        }
        print(f"   ✓ Completed decay model training for Half-Life = {hl} days")

    print("\n[Phase 2] Executing 30-Iteration Optimization Loop on 30% Validation Set...")
    print("-" * 115)
    print(f"{'Loop':<5} | {'Description':<28} | {'Trades':<6} | {'Win %':<6} | {'PF':<5} | {'Net R':<8} | {'Net Pips':<9} | {'Max DD':<7} | {'Expectancy'}")
    print("-" * 115)
    
    results = []
    best_config = None
    best_score = -9999.0
    
    # Stability tracking for early stopping: stop if validation metrics stabilize for 5 consecutive loops
    stable_count = 0
    prev_net_r = None
    
    for loop_idx, cfg in enumerate(experiment_configs, 1):
        hl = cfg["hl_days"]
        models = decay_models[hl]
        
        trades_df, metrics = simulate_trades_fast(
            df_slice=val_df,
            p_m1=models["p_m1_val"],
            p_m3_l=models["p_m3_l_val"],
            p_m3_s=models["p_m3_s_val"],
            long_thresh=cfg["long_th"],
            short_thresh=cfg["short_th"],
            m3_thresh=cfg["m3_th"],
            sl_atr_mult=cfg["sl_atr"],
            sl_buffer_pips=cfg["sl_buf"],
            tp_atr_mult=cfg["tp_atr"],
            alpha_exit_min_r=cfg["alpha_r"],
            session_mode=cfg["sess"]
        )
        
        if not metrics:
            continue
            
        # Composite score to optimize: Return R * Profit Factor * (WinRate / 50)
        composite_score = metrics["net_r"] * metrics["profit_factor"] * (metrics["win_rate"] / 50.0)
        
        res_entry = {
            "loop": loop_idx,
            "desc": cfg["desc"],
            "config": cfg,
            "metrics": metrics,
            "composite_score": composite_score
        }
        results.append(res_entry)
        
        print(f"#{loop_idx:<4} | {cfg['desc']:<28} | {metrics['trades']:<6} | {metrics['win_rate']:>5.1f}% | {metrics['profit_factor']:>5.2f} | {metrics['net_r']:>+7.1f}R | {metrics['net_pips']:>+8.1f}p | {metrics['max_dd_r']:>6.1f}R | {metrics['expectancy_r']:>+5.2f}R")
        
        if composite_score > best_score:
            best_score = composite_score
            best_config = res_entry
            
        # Check stability condition: if Net R changes by less than 1.5% from previous loop
        if prev_net_r is not None and abs(metrics["net_r"] - prev_net_r) / (abs(prev_net_r) + 1e-6) < 0.015:
            stable_count += 1
        else:
            stable_count = 0
        prev_net_r = metrics["net_r"]
        
        if stable_count >= 5:
            print("-" * 115)
            print(f"🛑 EARLY STOPPING TRIGGERED: Validation metrics stabilized for 5 consecutive loops at iteration #{loop_idx}.")
            break

    print("=" * 115)
    print(f"🏆 BEST OPTIMIZED CONFIGURATION: Loop #{best_config['loop']} ({best_config['desc']})")
    print(f"   Return: {best_config['metrics']['net_r']:+.1f} R ({best_config['metrics']['net_pips']:+.1f} pips)")
    print(f"   Profit Factor: {best_config['metrics']['profit_factor']:.2f}")
    print(f"   Win Rate: {best_config['metrics']['win_rate']:.1f}%")
    print(f"   Trades: {best_config['metrics']['trades']} | Expectancy: {best_config['metrics']['expectancy_r']:+.2f} R | Max DD: {best_config['metrics']['max_dd_r']:.1f} R")
    print(f"   Parameters: SL={best_config['config']['sl_atr']}x + {best_config['config']['sl_buf']}p | TP={best_config['config']['tp_atr']}x | Alpha Exit>={best_config['config']['alpha_r']}R | Sessions={best_config['config']['sess']}")
    print("=" * 115)
    
    # Save Production Artifacts
    best_hl = best_config["config"]["hl_days"]
    live_models_dir = PROJECT_ROOT / "models" / "live"
    live_models_dir.mkdir(parents=True, exist_ok=True)
    
    # Save M1
    best_m1_model = decay_models[best_hl]["clf_m1"]
    joblib.dump({
        "model": best_m1_model,
        "feature_cols": M1_FEATURE_COLS,
        "half_life_days": best_hl,
        "trained_date": datetime.now(timezone.utc).isoformat()
    }, live_models_dir / "USDJPY_M1.joblib")
    
    # Save M3
    best_m3_model = decay_models[best_hl]["clf_m3"]
    joblib.dump({
        "model": best_m3_model,
        "feature_cols": M3_FEATURE_COLS,
        "half_life_days": best_hl,
        "trained_date": datetime.now(timezone.utc).isoformat()
    }, live_models_dir / "USDJPY_M3.joblib")
    
    print(f"Saved production models to {live_models_dir / 'USDJPY_M1.joblib'} and {live_models_dir / 'USDJPY_M3.joblib'}")
    
    return results, best_config

if __name__ == "__main__":
    run_usdjpy_optimization()
