"""
Head-to-Head Comparison: 180-Day Decay vs 365-Day Decay Models for EUR/USD
Simulates both models across:
1. Full Multi-Year History (100,603 bars)
2. Last 6 Months (Apr–Sep 2026) with 1% Compounding Risk
3. Month-by-month 2026 breakdown
"""

import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timezone

from config.pairs import get_pip_multiplier
from config.sessions import MASTER_SESSION_WINDOWS
from data.db_manager import get_pair_parameters
from analysis.simulation_engine import run_forex_simulation, clear_model_cache
from research.causal_feature_pipeline import (
    extract_causal_m1_features,
    extract_causal_m3_features
)

def run_comparison():
    print("=" * 95)
    print("⚔️ HEAD-TO-HEAD BENCHMARK: EUR/USD 180-DAY DECAY vs 365-DAY DECAY")
    print("=" * 95)

    symbol = "EURUSD"
    pip_mult = get_pip_multiplier(symbol)

    df = pd.read_parquet(root_dir / "data" / "historical" / "EURUSD_M15.parquet")
    if "time" not in df.columns:
        df["time"] = df.index
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    cutoff_6m = pd.Timestamp("2026-04-01", tz="UTC")
    mask_6m = df["time"] >= cutoff_6m
    df_6m = df[mask_6m].copy().reset_index(drop=True)

    sess_str = "🗽 EUR/USD Best: NY Afternoon & London Fix (11:00 AM – 4:00 PM NY)"
    sess_allowed = MASTER_SESSION_WINDOWS.get(sess_str, [(15, 20)])

    def evaluate_1pct_risk(trades_df, initial_balance=10000.0, risk_pct=0.01):
        if trades_df.empty:
            return initial_balance, 0.0, 0.0
        bal = initial_balance
        equity_curve = [bal]
        for _, t in trades_df.iterrows():
            sl_pips = abs(t.get("sl_pips", 14.3))
            if sl_pips <= 0.1:
                sl_pips = 14.3
            risk_amount = bal * risk_pct
            dollar_per_pip = risk_amount / sl_pips
            pnl_pips = t["pips"]
            trade_pnl = pnl_pips * dollar_per_pip
            bal += trade_pnl
            bal = max(bal, 100.0)
            equity_curve.append(bal)
        equity_curve = np.array(equity_curve)
        peak = np.maximum.accumulate(equity_curve)
        dd = (peak - equity_curve) / peak * 100.0
        max_dd = np.max(dd) if len(dd) > 0 else 0.0
        ret_pct = ((bal - initial_balance) / initial_balance) * 100.0
        return bal, ret_pct, max_dd

    results = {}

    for hl in [180, 365]:
        clear_model_cache()
        m1_pkg = joblib.load(root_dir / "models" / f"lgbm_m1_eurusd_hl{hl}d.joblib")
        m3_pkg = joblib.load(root_dir / "models" / f"lgbm_model3_eurusd_hl{hl}d.joblib")

        feat_m1 = extract_causal_m1_features(df, symbol)
        p_m1 = m1_pkg["model"].predict_proba(feat_m1[m1_pkg["feature_cols"]].values)[:, 1]

        df_long = extract_causal_m3_features(df, symbol, p_m1, direction=1)
        df_short = extract_causal_m3_features(df, symbol, p_m1, direction=-1)
        p_m3_l = m3_pkg["model"].predict_proba(df_long[m3_pkg["feature_cols"]].values)[:, 1]
        p_m3_s = m3_pkg["model"].predict_proba(df_short[m3_pkg["feature_cols"]].values)[:, 1]

        # 4Y
        t_4y, _, met_4y = run_forex_simulation(
            df=df, symbol=symbol, target_mode="Dynamic ATR Multipliers",
            sl_atr_mult=2.3, sl_buffer_pips=1.5, tp_atr_mult=2.6, max_tp_pips_cap=24.0,
            enable_long_macro_wick_armor=True, enable_asian_range_filter=True, asian_range_max_atr=4.0,
            enable_london_fix_filter=False, long_slope_mode="Off", short_slope_mode="Off",
            max_hold_bars=16, session_allowed=sess_allowed, spread_pips=1.2, lot_size=0.20,
            long_thresh=0.55, short_thresh=0.45, enable_breakeven=False, use_model3_gate=True,
            model3_threshold=0.70, ml_probs_custom=p_m1, m3_probs_long=p_m3_l, m3_probs_short=p_m3_s
        )

        # 6M
        p_m1_6m = p_m1[mask_6m]
        p_m3_l_6m = p_m3_l[mask_6m]
        p_m3_s_6m = p_m3_s[mask_6m]

        t_6m, _, met_6m = run_forex_simulation(
            df=df_6m, symbol=symbol, target_mode="Dynamic ATR Multipliers",
            sl_atr_mult=2.3, sl_buffer_pips=1.5, tp_atr_mult=2.6, max_tp_pips_cap=24.0,
            enable_long_macro_wick_armor=True, enable_asian_range_filter=True, asian_range_max_atr=4.0,
            enable_london_fix_filter=False, long_slope_mode="Off", short_slope_mode="Off",
            max_hold_bars=16, session_allowed=sess_allowed, spread_pips=1.2, lot_size=0.20,
            long_thresh=0.55, short_thresh=0.45, enable_breakeven=False, use_model3_gate=True,
            model3_threshold=0.70, ml_probs_custom=p_m1_6m, m3_probs_long=p_m3_l_6m, m3_probs_short=p_m3_s_6m
        )

        bal_6m, ret_6m, dd_6m = evaluate_1pct_risk(t_6m, 10000.0, 0.01)

        # Monthly breakdown
        t_4y["exit_time"] = pd.to_datetime(t_4y["exit_time"], utc=True)
        t_4y["year_month"] = t_4y["exit_time"].dt.to_period("M")
        m_df = t_4y[t_4y["exit_time"] >= pd.Timestamp("2026-01-01", tz="UTC")].groupby("year_month").agg(
            trades=("pips", "count"),
            wins=("pips", lambda x: (x > 0).sum()),
            losses=("pips", lambda x: (x <= 0).sum()),
            win_rate=("pips", lambda x: (x > 0).mean() * 100.0),
            net_pips=("pips", "sum")
        ).reset_index()

        results[hl] = {
            "m1_auc": m1_pkg.get("oos_auc", 0.0),
            "m3_auc": m3_pkg.get("oos_auc", 0.0),
            "4y_trades": met_4y.get("trades", 0),
            "4y_wr": met_4y.get("win_rate_pct", 0.0),
            "4y_pf": met_4y.get("profit_factor", 0.0),
            "4y_pips": met_4y.get("total_pips", 0.0),
            "4y_dd": met_4y.get("max_dd_pct", 0.0),
            "6m_trades": met_6m.get("trades", 0),
            "6m_wr": met_6m.get("win_rate_pct", 0.0),
            "6m_pf": met_6m.get("profit_factor", 0.0),
            "6m_pips": met_6m.get("total_pips", 0.0),
            "6m_dd": met_6m.get("max_dd_pct", 0.0),
            "6m_ret_1pct": ret_6m,
            "6m_bal_1pct": bal_6m,
            "6m_dd_1pct": dd_6m,
            "monthly": m_df
        }

    print("\n" + "=" * 80)
    print("📊 COMPARATIVE SUMMARY TABLE: 180-DAY VS 365-DAY EXPONENTIAL DECAY")
    print("=" * 80)
    summary_data = [
        ("Model 1 Holdout OOS AUC", f"{results[180]['m1_auc']:.4f}", f"{results[365]['m1_auc']:.4f}"),
        ("Model 3 Holdout OOS AUC", f"{results[180]['m3_auc']:.4f}", f"{results[365]['m3_auc']:.4f}"),
        ("4-Year Total Trades", f"{results[180]['4y_trades']}", f"{results[365]['4y_trades']}"),
        ("4-Year Win Rate", f"{results[180]['4y_wr']:.1f}%", f"{results[365]['4y_wr']:.1f}%"),
        ("4-Year Profit Factor", f"{results[180]['4y_pf']:.2f}", f"{results[365]['4y_pf']:.2f}"),
        ("4-Year Total Net Pips", f"{results[180]['4y_pips']:+.1f} pips", f"{results[365]['4y_pips']:+.1f} pips"),
        ("4-Year Max Drawdown", f"{results[180]['4y_dd']:.2f}%", f"{results[365]['4y_dd']:.2f}%"),
        ("---", "---", "---"),
        ("Last 6M Total Trades", f"{results[180]['6m_trades']}", f"{results[365]['6m_trades']}"),
        ("Last 6M Monthly Frequency", f"{results[180]['6m_trades']/6.0:.1f} trades/mo", f"{results[365]['6m_trades']/6.0:.1f} trades/mo"),
        ("Last 6M Win Rate", f"{results[180]['6m_wr']:.1f}%", f"{results[365]['6m_wr']:.1f}%"),
        ("Last 6M Profit Factor", f"{results[180]['6m_pf']:.2f}", f"{results[365]['6m_pf']:.2f}"),
        ("Last 6M Net Pips", f"{results[180]['6m_pips']:+.1f} pips", f"{results[365]['6m_pips']:+.1f} pips"),
        ("1% Risk Compounded Return (6M)", f"{results[180]['6m_ret_1pct']:+.2f}%", f"{results[365]['6m_ret_1pct']:+.2f}%"),
        ("1% Risk Ending Equity ($10k)", f"${results[180]['6m_bal_1pct']:,.2f}", f"${results[365]['6m_bal_1pct']:,.2f}"),
        ("1% Risk Max Drawdown (6M)", f"{results[180]['6m_dd_1pct']:.2f}%", f"{results[365]['6m_dd_1pct']:.2f}%"),
    ]
    df_sum = pd.DataFrame(summary_data, columns=["Performance Metric", "180-Day Half-Life Decay", "365-Day Half-Life Decay"])
    print(df_sum.to_string(index=False))

    print("\n" + "=" * 80)
    print("📅 2026 MONTH-BY-MONTH NET PIPS: 180d vs 365d")
    print("=" * 80)
    m180 = results[180]["monthly"].rename(columns={"net_pips": "net_pips_180d", "trades": "trades_180d", "win_rate": "wr_180d"})
    m365 = results[365]["monthly"].rename(columns={"net_pips": "net_pips_365d", "trades": "trades_365d", "win_rate": "wr_365d"})
    m_comp = pd.merge(m180[["year_month", "trades_180d", "wr_180d", "net_pips_180d"]],
                      m365[["year_month", "trades_365d", "wr_365d", "net_pips_365d"]],
                      on="year_month")
    print(m_comp.to_string(index=False))

if __name__ == "__main__":
    run_comparison()
