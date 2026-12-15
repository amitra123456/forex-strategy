"""
Side-by-Side Comprehensive Comparison:
Current Production System vs. System E (Champion Triple-Barrier Alpha Engine) for AUD/USD
Evaluated across:
1. In-Sample (IS: 70% | Sept 2022 – mid-2025 | ~70,000 bars)
2. Out-of-Sample (OOS: 30% | mid-2025 – Sept 2026 | ~30,000 bars)

Outputs all required metrics:
- Trades count & Trades/year
- Win Rate (%)
- Profit Factor (PF)
- Sharpe Ratio
- Average Win ($ and pips)
- Average Loss ($ and pips)
- Payoff Ratio (Avg Win / Avg Loss)
- Net Return ($ and %)
- Net Pips
- Max Drawdown (% and $)
"""

import sys
import os
import time
from pathlib import Path
from typing import Dict, Any
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from data.data_loader import get_pip_multiplier
from data.db_manager import get_pair_parameters
from analysis.simulation_engine import run_forex_simulation
from config.sessions import MASTER_SESSION_WINDOWS

from research.audusd_alpha_redesign.features import load_audusd_m15, build_audusd_features
from research.audusd_alpha_redesign.labeling import compute_triple_barrier_labels
from research.audusd_alpha_redesign.model_trainer import compute_sample_weights, train_lgbm_model, predict_probabilities
from research.audusd_alpha_redesign.phase3_precision_tuning import simulate_precision_trading


def calculate_metrics(trades_df: pd.DataFrame, initial_capital: float = 100000.0, total_bars: int = 30000) -> Dict[str, Any]:
    if trades_df.empty:
        return {
            "trades": 0, "trades_per_year": 0.0, "win_rate": 0.0, "profit_factor": 0.0,
            "sharpe": 0.0, "avg_win_dollar": 0.0, "avg_loss_dollar": 0.0,
            "avg_win_pips": 0.0, "avg_loss_pips": 0.0, "payoff_ratio": 0.0,
            "net_dollar": 0.0, "return_pct": 0.0, "net_pips": 0.0,
            "max_dd_pct": 0.0, "max_dd_dollar": 0.0
        }

    pnl = trades_df["pnl"].values
    pips = trades_df["pips"].values
    n = len(trades_df)

    wins = pnl > 0
    losses = pnl <= 0
    n_wins = int(np.sum(wins))
    n_losses = int(np.sum(losses))

    win_rate = (n_wins / n) * 100.0 if n > 0 else 0.0

    gross_profit = float(np.sum(pnl[wins])) if n_wins > 0 else 0.0
    gross_loss = float(np.abs(np.sum(pnl[losses]))) if n_losses > 0 else 1e-4
    pf = gross_profit / gross_loss if gross_loss > 0 else (10.0 if gross_profit > 0 else 0.0)

    avg_win_d = float(np.mean(pnl[wins])) if n_wins > 0 else 0.0
    avg_loss_d = float(np.abs(np.mean(pnl[losses]))) if n_losses > 0 else 0.0
    avg_win_p = float(np.mean(pips[wins])) if n_wins > 0 else 0.0
    avg_loss_p = float(np.abs(np.mean(pips[losses]))) if n_losses > 0 else 0.0
    payoff = avg_win_p / avg_loss_p if avg_loss_p > 0 else 0.0

    net_dollar = float(np.sum(pnl))
    return_pct = (net_dollar / initial_capital) * 100.0
    net_pips = float(np.sum(pips))

    # Equity and Drawdown
    equity = initial_capital + np.cumsum(pnl)
    peak = np.maximum.accumulate(equity)
    dd_dollar = peak - equity
    dd_pct = (dd_dollar / peak) * 100.0
    max_dd_pct = float(np.max(dd_pct)) if len(dd_pct) > 0 else 0.0
    max_dd_dollar = float(np.max(dd_dollar)) if len(dd_dollar) > 0 else 0.0

    # Sharpe ratio
    years = total_bars / 24000.0
    t_per_year = n / max(years, 0.1)
    ret_std = float(np.std(pnl))
    sharpe = float((np.mean(pnl) / (ret_std + 1e-5)) * np.sqrt(t_per_year)) if ret_std > 0 else 0.0

    return {
        "trades": n,
        "trades_per_year": round(t_per_year, 1),
        "win_rate": round(win_rate, 2),
        "profit_factor": round(pf, 2),
        "sharpe": round(sharpe, 2),
        "avg_win_dollar": round(avg_win_d, 2),
        "avg_loss_dollar": round(avg_loss_d, 2),
        "avg_win_pips": round(avg_win_p, 1),
        "avg_loss_pips": round(avg_loss_p, 1),
        "payoff_ratio": round(payoff, 2),
        "net_dollar": round(net_dollar, 2),
        "return_pct": round(return_pct, 2),
        "net_pips": round(net_pips, 1),
        "max_dd_pct": round(max_dd_pct, 2),
        "max_dd_dollar": round(max_dd_dollar, 2)
    }


def main():
    print("=" * 115)
    print("🔬 COMPREHENSIVE SIDE-BY-SIDE EVALUATION: CURRENT PRODUCTION SYSTEM VS. SYSTEM E")
    print("=" * 115)

    symbol = "AUDUSD"
    p = get_pair_parameters(symbol)
    lot_size = 0.20  # Standardized institutional comparison lot
    spread_pips = 1.0
    capital = 100000.0

    # 1. Load Data
    df_raw = load_audusd_m15()
    n_total = len(df_raw)
    n_split = int(n_total * 0.70)
    df_is = df_raw.iloc[:n_split].copy().reset_index(drop=True)
    df_oos = df_raw.iloc[n_split:].copy().reset_index(drop=True)

    print(f"Data Split: IS = {len(df_is):,} bars ({df_is['time'].iloc[0].date()} to {df_is['time'].iloc[-1].date()})")
    print(f"            OOS = {len(df_oos):,} bars ({df_oos['time'].iloc[0].date()} to {df_oos['time'].iloc[-1].date()})")

    # =========================================================================
    # PART 1: EVALUATE CURRENT PRODUCTION SYSTEM
    # =========================================================================
    print("\n[1/2] Simulating Current System (M1 + M3 Gate + Continuous Slope + Tri-Session)...")
    sess_choice = p.get("session_window", "All Sessions (24/5 Global)")
    session_allowed = MASTER_SESSION_WINDOWS.get(sess_choice, [(0, 24)])
    long_slope = p.get("long_slope_filter", "Continuous 2-Bar (-10m <= -5m <= T0)")
    short_slope = p.get("short_slope_filter", "Continuous 2-Bar (-10m >= -5m >= T0)")

    # Run Current System on IS
    trades_curr_is, eq_curr_is, m_curr_is = run_forex_simulation(
        df=df_is, symbol=symbol, target_mode=p.get("target_mode", "Dynamic ATR Multipliers"),
        sl_atr_mult=float(p.get("sl_atr_mult", 1.7)), sl_buffer_pips=0.0,
        tp_atr_mult=float(p.get("tp_atr_mult", 2.5)), max_hold_bars=int(p.get("max_hold_bars", 10)),
        session_allowed=session_allowed, spread_pips=spread_pips, lot_size=lot_size, capital=capital,
        engine_mode="LightGBM ML Conviction", long_thresh=float(p.get("long_thresh", 0.55)),
        short_thresh=float(p.get("short_thresh", 0.45)), enable_breakeven=False, enable_trailing=False,
        use_model3_gate=True, model3_threshold=float(p.get("model3_threshold", 0.80)),
        long_slope_mode=long_slope, short_slope_mode=short_slope,
        enable_rolling_alpha_exit=True, enable_rolling_grace_10m=True
    )
    res_curr_is = calculate_metrics(trades_curr_is, capital, len(df_is))

    # Run Current System on OOS
    trades_curr_oos, eq_curr_oos, m_curr_oos = run_forex_simulation(
        df=df_oos, symbol=symbol, target_mode=p.get("target_mode", "Dynamic ATR Multipliers"),
        sl_atr_mult=float(p.get("sl_atr_mult", 1.7)), sl_buffer_pips=0.0,
        tp_atr_mult=float(p.get("tp_atr_mult", 2.5)), max_hold_bars=int(p.get("max_hold_bars", 10)),
        session_allowed=session_allowed, spread_pips=spread_pips, lot_size=lot_size, capital=capital,
        engine_mode="LightGBM ML Conviction", long_thresh=float(p.get("long_thresh", 0.55)),
        short_thresh=float(p.get("short_thresh", 0.45)), enable_breakeven=False, enable_trailing=False,
        use_model3_gate=True, model3_threshold=float(p.get("model3_threshold", 0.80)),
        long_slope_mode=long_slope, short_slope_mode=short_slope,
        enable_rolling_alpha_exit=True, enable_rolling_grace_10m=True
    )
    res_curr_oos = calculate_metrics(trades_curr_oos, capital, len(df_oos))

    # =========================================================================
    # PART 2: EVALUATE SYSTEM E (CHAMPION TRIPLE-BARRIER ALPHA ENGINE)
    # =========================================================================
    print("[2/2] Training and Simulating System E (61 Features + Asymmetric TBM + Anti-Chase)...")
    df_feat, all_cols = build_audusd_features(df_raw)
    labels = compute_triple_barrier_labels(
        close=df_feat["close"].values, high=df_feat["high"].values, low=df_feat["low"].values,
        atr=df_feat["atr_14"].values, tp_mult=2.5, sl_mult=1.5, horizon=16
    )
    y_is = labels[:n_split]
    valid_is = ~np.isnan(y_is) & (np.arange(len(y_is)) >= 50)
    weights_365 = compute_sample_weights(df_feat.iloc[:n_split].loc[valid_is, "time"], 365.0)

    clf = train_lgbm_model(
        X_train=df_feat.iloc[:n_split].loc[valid_is, all_cols],
        y_train=y_is[valid_is],
        weights_train=weights_365,
        n_estimators=240, learning_rate=0.03, max_depth=5, num_leaves=24
    )

    probs_is = np.full(n_split, np.nan)
    probs_is[valid_is] = predict_probabilities(clf, df_feat.iloc[:n_split].loc[valid_is, all_cols])
    probs_oos = predict_probabilities(clf, df_feat.iloc[n_split:][all_cols])

    # System E Config B (Ultra Precision: Thresh 0.70 / 0.30)
    res_e_is = simulate_precision_trading(
        df=df_feat.iloc[:n_split].reset_index(drop=True), probs=probs_is,
        long_thresh=0.70, short_thresh=0.30, tp_atr_mult=2.5, sl_atr_mult=1.5, max_hold_bars=16,
        lot_size=lot_size, spread_pips=spread_pips, capital=capital, session_mode="All",
        use_pullback_filter=True, use_conviction_exit=True
    )

    res_e_oos = simulate_precision_trading(
        df=df_feat.iloc[n_split:].reset_index(drop=True), probs=probs_oos,
        long_thresh=0.70, short_thresh=0.30, tp_atr_mult=2.5, sl_atr_mult=1.5, max_hold_bars=16,
        lot_size=lot_size, spread_pips=spread_pips, capital=capital, session_mode="All",
        use_pullback_filter=True, use_conviction_exit=True
    )

    # Save summary dictionary for easy inspection
    summary = {
        "Current_IS": res_curr_is,
        "Current_OOS": res_curr_oos,
        "System_E_IS": res_e_is,
        "System_E_OOS": res_e_oos
    }

    import json
    with open("research/audusd_alpha_redesign/side_by_side_results.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 115)
    print("📊 SIDE-BY-SIDE SUMMARY TABLE (Standardized at 0.20 lots, $100k capital, 1.0 pip spread)")
    print("=" * 115)
    header = f"{'Metric':<25} | {'Current IS':<18} | {'System E IS':<18} | {'Current OOS':<18} | {'System E OOS':<18}"
    print(header)
    print("-" * 115)

    metrics_list = [
        ("Total Trades", "trades", "trades", "d"),
        ("Trades / Year", "trades_per_year", "trades_per_year", ".1f"),
        ("Win Rate (%)", "win_rate", "win_rate", ".2f"),
        ("Profit Factor (PF)", "profit_factor", "profit_factor", ".2f"),
        ("Sharpe Ratio", "sharpe", "sharpe", ".2f"),
        ("Avg Win ($)", "avg_win_dollar", "avg_win_dollar", ".2f"),
        ("Avg Loss ($)", "avg_loss_dollar", "avg_loss_dollar", ".2f"),
        ("Avg Win (Pips)", "avg_win_pips", "avg_win_pips", ".1f"),
        ("Avg Loss (Pips)", "avg_loss_pips", "avg_loss_pips", ".1f"),
        ("Payoff Ratio (W/L)", "payoff_ratio", "payoff_ratio", ".2f"),
        ("Net Return ($)", "net_dollar", "net_profit", ".2f"),
        ("Return (% on $100k)", "return_pct", "return_pct", ".2f"),
        ("Net Pips", "net_pips", "total_pips", ".1f"),
        ("Max Drawdown (%)", "max_dd_pct", "max_dd_pct", ".2f"),
    ]

    for label, curr_k, e_k, fmt in metrics_list:
        c_is_val = res_curr_is.get(curr_k, 0.0)
        e_is_val = res_e_is.get(e_k, (res_e_is.get("net_profit", 0.0)/1000.0 if e_k == "return_pct" else 0.0))
        c_oos_val = res_curr_oos.get(curr_k, 0.0)
        e_oos_val = res_e_oos.get(e_k, (res_e_oos.get("net_profit", 0.0)/1000.0 if e_k == "return_pct" else 0.0))

        if fmt == "d":
            c_is_str = f"{int(c_is_val):,}"
            e_is_str = f"{int(e_is_val):,}"
            c_oos_str = f"{int(c_oos_val):,}"
            e_oos_str = f"{int(e_oos_val):,}"
        elif "$" in label:
            c_is_str = f"${c_is_val:,.2f}"
            e_is_str = f"${e_is_val:,.2f}"
            c_oos_str = f"${c_oos_val:,.2f}"
            e_oos_str = f"${e_oos_val:,.2f}"
        elif "%" in label:
            c_is_str = f"{c_is_val:.2f}%"
            e_is_str = f"{e_is_val:.2f}%"
            c_oos_str = f"{c_oos_val:.2f}%"
            e_oos_str = f"{e_oos_val:.2f}%"
        elif "Pips" in label:
            c_is_str = f"{c_is_val:,.1f} p"
            e_is_str = f"{e_is_val:,.1f} p"
            c_oos_str = f"{c_oos_val:,.1f} p"
            e_oos_str = f"{e_oos_val:,.1f} p"
        else:
            c_is_str = f"{c_is_val:.2f}"
            e_is_str = f"{e_is_val:.2f}"
            c_oos_str = f"{c_oos_val:.2f}"
            e_oos_str = f"{e_oos_val:.2f}"

        print(f"{label:<25} | {c_is_str:<18} | {e_is_str:<18} | {c_oos_str:<18} | {e_oos_str:<18}")


if __name__ == "__main__":
    main()
