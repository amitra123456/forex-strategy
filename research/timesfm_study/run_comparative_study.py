"""
Comparative Study Runner: TimesFM 3.0 H1 Macro Drift vs. Original 3-Model Ecosystem (ANT_FOREX Research)
Executes a 1-year head-to-head backtest comparing:
1. System A: Original 3-Model Ecosystem (EUR/USD M15)
2. System B: Standalone TimesFM 3.0 Model (EUR/USD H1)
3. System C: Integrated 4-Tier Hybrid Model (EUR/USD M15 3-Tier + H1 TimesFM Macro Drift Gate)
Generates comprehensive comparative tables, month-by-month breakdowns, and research artifacts.
"""

import sys
import os
import json
import time
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from data.data_loader import load_candles
from data.db_manager import get_pair_parameters
from research.timesfm_study.timesfm_engine import TimesFMEngine
from research.timesfm_study.hybrid_simulator import (
    run_system_a_3model,
    run_system_b_standalone_timesfm_h1,
    run_system_c_4tier_hybrid
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def get_monthly_breakdown(trades_df: pd.DataFrame) -> dict:
    if trades_df.empty:
        return {}
    tdf = trades_df.copy()
    tdf["month"] = pd.to_datetime(tdf["entry_time"], utc=True).dt.to_period("M").astype(str)
    monthly = {}
    for m, grp in tdf.groupby("month"):
        n_t = len(grp)
        wins = (grp["pips"] > 0).sum()
        wr = (wins / n_t * 100.0) if n_t > 0 else 0.0
        gw = grp.loc[grp["pips"] > 0, "pips"].sum()
        gl = abs(grp.loc[grp["pips"] <= 0, "pips"].sum())
        pf = (gw / gl) if gl > 0 else (25.0 if gw > 0 else 0.0)
        net_pips = grp["pips"].sum()
        monthly[m] = {
            "trades": n_t,
            "win_rate": round(wr, 1),
            "pf": round(pf, 2),
            "pips": round(net_pips, 1)
        }
    return monthly


def run_comparative_study(symbol: str = "EURUSD", date_range: str = "1 Year"):
    print("\n" + "=" * 100)
    print(f"🔬 [RESEARCH BENCHMARK] TimesFM 3.0 H1 Macro Drift vs. Original 3-Model Ecosystem")
    print(f"   Symbol: {symbol} | Evaluation Horizon: {date_range} | Platform: ANT_FOREX Isolated Sandbox")
    print("=" * 100)

    # 1. Load Data
    print(f"\n📥 1. Loading historical market data...")
    df_m15 = load_candles(symbol, timeframe_str="M15", date_range=date_range)
    if len(df_m15) < 5000:
        df_m15 = load_candles(symbol, timeframe_str="M15", date_range="All History").tail(25000).copy()

    df_h1 = load_candles(symbol, timeframe_str="H1", date_range=date_range)
    if len(df_h1) < 1000:
        df_h1 = load_candles(symbol, timeframe_str="H1", date_range="All History").tail(6000).copy()

    df_m15["time"] = pd.to_datetime(df_m15["time"], utc=True)
    df_m15.sort_values("time", inplace=True)
    df_m15.reset_index(drop=True, inplace=True)

    df_h1["time"] = pd.to_datetime(df_h1["time"], utc=True)
    df_h1.sort_values("time", inplace=True)
    df_h1.reset_index(drop=True, inplace=True)

    print(f"   • M15 Candles: {len(df_m15):,} bars ({df_m15['time'].min().strftime('%Y-%m-%d')} to {df_m15['time'].max().strftime('%Y-%m-%d')})")
    print(f"   • H1  Candles: {len(df_h1):,} bars ({df_h1['time'].min().strftime('%Y-%m-%d')} to {df_h1['time'].max().strftime('%Y-%m-%d')})")

    # 2. Retrieve TimesFM 3.0 H1 Forecasts
    print(f"\n🤖 2. Fetching Google TimesFM 3.0 H1 Forecasts...")
    engine = TimesFMEngine()
    tfm_df = engine.get_or_compute_h1_forecasts(symbol, date_range=date_range)

    # Filter M15 to match the timeframe where TimesFM forecasts exist
    min_tfm_time = tfm_df["time"].min()
    df_m15_eval = df_m15[df_m15["time"] >= min_tfm_time].copy().reset_index(drop=True)
    df_h1_eval = df_h1[df_h1["time"] >= min_tfm_time].copy().reset_index(drop=True)

    params = get_pair_parameters(symbol)

    # 3. Execute System A: Original 3-Model Ecosystem
    print(f"\n⚙️ 3. Simulating System A: Original 3-Model Ecosystem (M15)...")
    t0 = time.time()
    trades_a, eq_a, m_a = run_system_a_3model(df_m15_eval, symbol=symbol, params=params)
    print(f"   ✅ System A completed in {time.time()-t0:.2f}s: {len(trades_a)} trades, {m_a.get('win_rate_pct', 0):.1f}% WR, {m_a.get('profit_factor', 0):.2f} PF, {m_a.get('total_pips', 0):+.1f}p")

    # 4. Execute System B: Standalone TimesFM 3.0 (H1)
    print(f"\n⚙️ 4. Simulating System B: Standalone TimesFM 3.0 Model (H1)...")
    t0 = time.time()
    trades_b, eq_b, m_b = run_system_b_standalone_timesfm_h1(
        df_h1_eval,
        tfm_df,
        symbol=symbol,
        sl_atr_mult=3.5,
        tp_atr_mult=5.0,
        max_hold_bars=8,
        min_drift_pips=0.5,
        spread_pips=float(params.get("spread_pips", 1.0))
    )
    print(f"   ✅ System B completed in {time.time()-t0:.2f}s: {len(trades_b)} trades, {m_b.get('win_rate_pct', 0):.1f}% WR, {m_b.get('profit_factor', 0):.2f} PF, {m_b.get('total_pips', 0):+.1f}p")

    # 5. Execute System C: Integrated 4-Tier Hybrid Model (M15 + TimesFM H1 Gate)
    print(f"\n⚙️ 5. Simulating System C: Integrated 4-Tier Hybrid Model (M15 + H1 TFM Gate)...")
    t0 = time.time()
    trades_c, eq_c, m_c = run_system_c_4tier_hybrid(
        df_m15_eval,
        tfm_df,
        symbol=symbol,
        params=params,
        drift_tolerance_pips=0.0
    )
    print(f"   ✅ System C completed in {time.time()-t0:.2f}s: {len(trades_c)} trades, {m_c.get('win_rate_pct', 0):.1f}% WR, {m_c.get('profit_factor', 0):.2f} PF, {m_c.get('total_pips', 0):+.1f}p")

    # 6. Monthly Comparative Breakdown (System A vs. System C)
    monthly_a = get_monthly_breakdown(trades_a)
    monthly_c = get_monthly_breakdown(trades_c)
    all_months = sorted(list(set(list(monthly_a.keys()) + list(monthly_c.keys()))))

    # 7. Print Comparative Tables
    print("\n" + "=" * 110)
    print("🏆 THREE-WAY ARCHITECTURAL BENCHMARK: EUR/USD (1-YEAR HORIZON)")
    print("=" * 110)
    print(f"{'Strategy Architecture':<38} | {'Trades':<8} | {'Win Rate':<10} | {'Profit Factor':<14} | {'Total Pips':<12} | {'Max DD Pips'}")
    print("-" * 110)
    print(f"{'1. Original 3-Model Ecosystem (M15)':<38} | {len(trades_a):<8d} | {m_a.get('win_rate_pct', 0):6.2f}%    | {m_a.get('profit_factor', 0):6.2f}         | {m_a.get('total_pips', 0):+9.1f}p    | {m_a.get('max_drawdown_pips', 0):6.1f}p")
    print(f"{'2. Standalone TimesFM 3.0 Model (H1)':<38} | {len(trades_b):<8d} | {m_b.get('win_rate_pct', 0):6.2f}%    | {m_b.get('profit_factor', 0):6.2f}         | {m_b.get('total_pips', 0):+9.1f}p    | {m_b.get('max_dd_pips', 0):6.1f}p")
    print(f"{'3. Integrated 4-Tier Hybrid Model (M15+H1)':<38} | {len(trades_c):<8d} | {m_c.get('win_rate_pct', 0):6.2f}%    | {m_c.get('profit_factor', 0):6.2f}         | {m_c.get('total_pips', 0):+9.1f}p    | {m_c.get('max_dd_pips', 0):6.1f}p")
    print("=" * 110)

    print("\n" + "=" * 125)
    print("📊 MONTH-BY-MONTH COMPARATIVE BREAKDOWN: ORIGINAL 3-TIER (A) vs. 4-TIER HYBRID WITH TIMESFM (C)")
    print("=" * 125)
    print(f"{'Month':<10} | {'Sys A Tr':<9} {'Sys A WR':<10} {'Sys A PF':<9} {'Sys A Pips':<12} | {'Sys C Tr':<9} {'Sys C WR':<10} {'Sys C PF':<9} {'Sys C Pips':<12} | {'Delta Pips':<12} {'Verdict'}")
    print("-" * 125)

    tot_a_pips, tot_c_pips = 0.0, 0.0
    for m in all_months:
        a = monthly_a.get(m, {"trades": 0, "win_rate": 0.0, "pf": 0.0, "pips": 0.0})
        c = monthly_c.get(m, {"trades": 0, "win_rate": 0.0, "pf": 0.0, "pips": 0.0})
        tot_a_pips += a["pips"]
        tot_c_pips += c["pips"]
        delta = c["pips"] - a["pips"]
        verdict = "TimesFM Superior" if delta >= 0 else "Baseline Ahead"
        if a["trades"] == 0 and c["trades"] == 0:
            verdict = "No Activity"
        print(f"{m:<10} | {a['trades']:<9d} {a['win_rate']:6.1f}%    {a['pf']:6.2f}   {a['pips']:+8.1f}p     | {c['trades']:<9d} {c['win_rate']:6.1f}%    {c['pf']:6.2f}   {c['pips']:+8.1f}p     | {delta:+9.1f}p    {verdict}")

    print("=" * 125)
    print(f"{'TOTAL':<10} | {len(trades_a):<9d} {m_a.get('win_rate_pct', 0):6.1f}%    {m_a.get('profit_factor', 0):6.2f}   {tot_a_pips:+8.1f}p     | {len(trades_c):<9d} {m_c.get('win_rate_pct', 0):6.1f}%    {m_c.get('profit_factor', 0):6.2f}   {tot_c_pips:+8.1f}p     | {tot_c_pips - tot_a_pips:+9.1f}p")
    print("=" * 125 + "\n")

    # 8. Save structured results
    out_payload = {
        "symbol": symbol,
        "date_range": date_range,
        "system_a_3model": {
            "trades": len(trades_a),
            "win_rate_pct": m_a.get("win_rate_pct", 0),
            "profit_factor": m_a.get("profit_factor", 0),
            "total_pips": m_a.get("total_pips", 0),
            "max_drawdown_pips": m_a.get("max_drawdown_pips", 0)
        },
        "system_b_standalone_tfm": {
            "trades": len(trades_b),
            "win_rate_pct": m_b.get("win_rate_pct", 0),
            "profit_factor": m_b.get("profit_factor", 0),
            "total_pips": m_b.get("total_pips", 0),
            "max_dd_pips": m_b.get("max_dd_pips", 0)
        },
        "system_c_4tier_hybrid": {
            "trades": len(trades_c),
            "win_rate_pct": m_c.get("win_rate_pct", 0),
            "profit_factor": m_c.get("profit_factor", 0),
            "total_pips": m_c.get("total_pips", 0),
            "max_dd_pips": m_c.get("max_dd_pips", 0)
        },
        "monthly_comparison": {
            m: {
                "system_a": monthly_a.get(m, {}),
                "system_c": monthly_c.get(m, {})
            }
            for m in all_months
        }
    }

    out_file = RESULTS_DIR / f"comparative_study_{symbol.lower()}_1year.json"
    with open(out_file, "w") as f:
        json.dump(out_payload, f, indent=2, default=str)
    print(f"💾 Saved full benchmark report to: {out_file.relative_to(PROJECT_ROOT)}")

    return out_payload


if __name__ == "__main__":
    run_comparative_study()
