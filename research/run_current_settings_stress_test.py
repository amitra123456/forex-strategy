"""
Comprehensive Stress Test Across All Active Pairs with Current DB Settings
Evaluates:
  1. Real In-Sample (IS: 70% | ~Sept 2022 – mid 2025)
  2. Real Out-of-Sample (OOS: 30% | mid 2025 – Sept 2026)
  3. Synthetic In-Sample (Student-t df=4 fat tails)
  4. Synthetic Out-of-Sample (Student-t df=4 fat tails)

Pulls live parameters dynamically from forex_params.db for all active assets:
  EURUSD, GBPUSD, USDJPY, AUDUSD, GBPJPY, EURJPY, USDCAD, XAUUSD, AUDNZD, EURGBP
"""

import sys
import os
import time
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any
import numpy as np
import pandas as pd

PROJECT_ROOT = Path("c:/Users/amitr/OneDrive/Documents/ANT_FOREX")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from data.data_loader import get_pip_multiplier
from data.db_manager import get_pair_parameters
from analysis.simulation_engine import run_forex_simulation
from config.sessions import MASTER_SESSION_WINDOWS

DATA_DIR = PROJECT_ROOT / "data" / "historical"
CACHE_DIR = PROJECT_ROOT / "data" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def generate_synthetic_path(df_base: pd.DataFrame, seed: int = 42, scale: float = 0.00008, vol_wobble: float = 0.02) -> pd.DataFrame:
    """
    Generates a synthetic market path retaining diurnal session structure,
    injecting Student-t fat-tail return perturbations while maintaining continuous OHLC geometry.
    """
    rng = np.random.default_rng(seed)
    n = len(df_base)
    o = df_base["open"].values
    h = df_base["high"].values
    l = df_base["low"].values
    c = df_base["close"].values

    r_oc = np.log(c / o)
    h_ex = np.log(h / np.maximum(o, c))
    l_def = np.log(np.minimum(o, c) / l)
    g = np.zeros(n)
    g[1:] = np.log(o[1:] / c[:-1])

    vol_mult = 1.0 + rng.normal(0, vol_wobble)
    noise = rng.standard_t(df=4, size=n) * scale * vol_mult
    r_oc_pert = r_oc + noise

    o_s = np.zeros(n)
    c_s = np.zeros(n)
    h_s = np.zeros(n)
    l_s = np.zeros(n)
    o_s[0], c_s[0], h_s[0], l_s[0] = o[0], c[0], h[0], l[0]

    for t in range(1, n):
        o_s[t] = c_s[t - 1] * np.exp(g[t])
        c_s[t] = o_s[t] * np.exp(r_oc_pert[t])
        h_s[t] = max(o_s[t], c_s[t]) * np.exp(h_ex[t])
        l_s[t] = min(o_s[t], c_s[t]) * np.exp(-l_def[t])

    res = df_base.copy()
    res["open"] = o_s
    res["high"] = h_s
    res["low"] = l_s
    res["close"] = c_s
    return res


def run_stress_test_for_symbol(symbol: str) -> Dict[str, Any]:
    p = get_pair_parameters(symbol)
    
    long_slope = p.get("long_slope_filter", "Continuous 2-Bar (-10m <= -5m <= T0)")
    short_slope = p.get("short_slope_filter", "Continuous 2-Bar (-10m >= -5m >= T0)")
    enable_rolling = bool(p.get("enable_rolling_15m", False))
    
    # Enforce rolling constraint: ONLY for XAUUSD
    if symbol.upper() != "XAUUSD":
        enable_rolling = False
    else:
        enable_rolling = True

    sess_choice = p.get("session_window", "All Sessions (24/5 Global)")
    session_allowed = MASTER_SESSION_WINDOWS.get(sess_choice, [(0, 24)])
    lot_size = float(p.get("lot_size", 0.20))
    spread_pips = float(p.get("spread_pips", 1.0))

    enable_be = bool(p.get("enable_breakeven", False))
    be_trig_atr = float(p.get("breakeven_trigger_atr_mult", 0.65))
    be_offset = float(p.get("breakeven_offset_pips", 0.5))

    print("\n" + "="*115)
    print(f"🔬 STRESS TEST FOR {symbol} | Slope: {long_slope[:25]} | Rolling15m: {enable_rolling} | BE: {enable_be}")
    print("="*115)
    print(f"SL: {p.get('sl_atr_mult')}x ATR (+{p.get('sl_buffer_pips')}p) | TP: {p.get('tp_atr_mult')}x ATR | Hold: {p.get('max_hold_bars')} bars")
    print(f"M1 Long/Short: {p.get('long_thresh')}/{p.get('short_thresh')} | M3 Gate: >={p.get('model3_threshold')} | Midpoint: {p.get('enable_midpoint_check')}")
    print(f"Session: {sess_choice[:45]}... | Lot: {lot_size} | Spread: {spread_pips}p")
    print("-" * 115)

    p_path = DATA_DIR / f"{symbol}_M15.parquet"
    if not p_path.exists():
        print(f"[ERROR] Missing file: {p_path}")
        return {}

    df_raw = pd.read_parquet(p_path)
    df_raw["time"] = pd.to_datetime(df_raw["time"], utc=True)
    df_raw = df_raw.sort_values("time").reset_index(drop=True)

    n_total = len(df_raw)
    n_split = int(n_total * 0.70)

    df_is = df_raw.iloc[:n_split].copy().reset_index(drop=True)
    df_oos = df_raw.iloc[n_split:].copy().reset_index(drop=True)

    scale = 0.00012 if "XAU" in symbol else 0.00008
    synth_is = generate_synthetic_path(df_is, seed=42, scale=scale)
    synth_oos = generate_synthetic_path(df_oos, seed=1042, scale=scale)

    quadrants = [
        ("1. Real In-Sample (IS: 70% | 2022-2025)", df_is, "Real", "IS"),
        ("2. Real Out-of-Sample (OOS: 30% | 2025-2026)", df_oos, "Real", "OOS"),
        ("3. Synthetic In-Sample (Student-t Shocks)", synth_is, "Synthetic", "IS"),
        ("4. Synthetic Out-of-Sample (Alt Reality)", synth_oos, "Synthetic", "OOS"),
    ]

    results = []

    for label, df_data, data_type, split_type in quadrants:
        t0 = time.time()
        trades_df, eq_series, m = run_forex_simulation(
            df=df_data,
            symbol=symbol,
            target_mode=p.get("target_mode", "Dynamic ATR Multipliers"),
            sl_atr_mult=float(p.get("sl_atr_mult", 2.0)),
            sl_buffer_pips=float(p.get("sl_buffer_pips", 0.0)),
            tp_atr_mult=float(p.get("tp_atr_mult", 3.0)),
            sl_pips=float(p.get("sl_pips", 20.0)),
            tp_pips=float(p.get("tp_pips", 40.0)),
            max_hold_bars=int(p.get("max_hold_bars", 12)),
            filter_chop=bool(p.get("filter_chop", False)),
            filter_smc=bool(p.get("filter_smc", False)),
            session_allowed=session_allowed,
            spread_pips=spread_pips,
            lot_size=lot_size,
            capital=100000.0,
            engine_mode=str(p.get("engine_mode", "LightGBM ML Conviction")),
            long_thresh=float(p.get("long_thresh", 0.53)),
            short_thresh=float(p.get("short_thresh", 0.47)),
            enable_breakeven=enable_be,
            breakeven_trigger_pips=float(p.get("breakeven_trigger_pips", 10.0)),
            breakeven_trigger_atr_mult=be_trig_atr,
            breakeven_offset_pips=be_offset,
            enable_trailing=bool(p.get("enable_trailing", False)),
            trail_dist_pips=float(p.get("trail_dist_pips", 10.0)),
            use_meta_model=bool(p.get("use_meta_model", False)),
            meta_threshold=float(p.get("meta_threshold", 0.0)),
            use_model3_gate=bool(p.get("use_model3", True)),
            model3_threshold=float(p.get("model3_threshold", 0.50)),
            timeframe=str(p.get("timeframe", "M15")),
            enable_midpoint_check=bool(p.get("enable_midpoint_check", False)),
            midpoint_tp_pct=float(p.get("midpoint_tp_pct", 0.50)),
            block_rollover=bool(p.get("block_rollover", True)),
            enable_china_macro_pause=bool(p.get("enable_china_macro_pause", False)),
            max_spread_pips=float(p.get("max_spread_pips", 2.0)) if bool(p.get("enable_spread_armor", True)) else None,
            long_slope_mode=long_slope,
            short_slope_mode=short_slope,
            entry_delay_min=int(p.get("entry_delay_min", 0)),
            enable_rolling_15m=enable_rolling,
            enable_rolling_alpha_exit=bool(p.get("enable_rolling_alpha_exit", False)),
            enable_rolling_grace_10m=bool(p.get("enable_rolling_grace_10m", True))
        )
        elapsed = time.time() - t0

        buys = trades_df[trades_df["direction"] == "BUY"] if not trades_df.empty else pd.DataFrame()
        sells = trades_df[trades_df["direction"] == "SELL"] if not trades_df.empty else pd.DataFrame()
        b_wr = float((buys["pnl"] > 0).mean() * 100) if len(buys) > 0 else 0.0
        s_wr = float((sells["pnl"] > 0).mean() * 100) if len(sells) > 0 else 0.0
        b_pf = float(buys[buys["pnl"] > 0]["pnl"].sum() / max(abs(buys[buys["pnl"] <= 0]["pnl"].sum()), 1e-4)) if len(buys) > 0 else 0.0
        s_pf = float(sells[sells["pnl"] > 0]["pnl"].sum() / max(abs(sells[sells["pnl"] <= 0]["pnl"].sum()), 1e-4)) if len(sells) > 0 else 0.0

        reasons = trades_df["reason"].value_counts().to_dict() if not trades_df.empty else {}
        tp_cnt = int(reasons.get("Take-Profit", 0))
        sl_cnt = int(reasons.get("Stop-Loss", 0))
        # Account for all alpha conviction / midpoint exits
        mp_cnt = sum(int(cnt) for reason_k, cnt in reasons.items() if "Midpoint" in reason_k or "Conviction" in reason_k or "Rolling" in reason_k)
        mh_cnt = int(reasons.get("Max-Hold Time", 0))

        results.append({
            "quadrant": label,
            "data_type": data_type,
            "split": split_type,
            "bars": len(df_data),
            "trades": m.get("trades", 0),
            "win_rate_pct": round(m.get("win_rate_pct", 0.0), 2),
            "profit_factor": round(m.get("profit_factor", 0.0), 2),
            "net_pnl": round(m.get("final_equity", 100000.0) - 100000.0, 2),
            "net_pips": round(m.get("total_pips", 0.0), 1),
            "max_dd_pct": round(m.get("max_dd_pct", 0.0), 2),
            "sharpe": round(m.get("sharpe", 0.0), 2),
            "win_loss_payoff": round(m.get("win_loss_payoff", 0.0), 2),
            "buy_trades": len(buys),
            "buy_wr": round(b_wr, 1),
            "buy_pf": round(b_pf, 2),
            "sell_trades": len(sells),
            "sell_wr": round(s_wr, 1),
            "sell_pf": round(s_pf, 2),
            "tp_count": tp_cnt,
            "sl_count": sl_cnt,
            "midpoint_count": mp_cnt,
            "max_hold_count": mh_cnt,
            "elapsed_sec": round(elapsed, 2)
        })

    print(f"{'Quadrant':<45} | {'Trades':<6} | {'WR%':<7} | {'PF':<5} | {'Net PnL ($)':<14} | {'Net Pips':<10} | {'Max DD':<7} | {'Sharpe'}")
    print("-" * 115)
    for r in results:
        print(f"{r['quadrant']:<45} | {r['trades']:<6d} | {r['win_rate_pct']:<6.1f}% | {r['profit_factor']:<5.2f} | ${r['net_pnl']:<13,.2f} | {r['net_pips']:<9.1f}p | {r['max_dd_pct']:<6.2f}% | {r['sharpe']:<6.2f}")

    return {
        "symbol": symbol,
        "parameters": {k: str(v) if isinstance(v, (datetime, Path)) else v for k, v in p.items()},
        "quadrants": results
    }


def main():
    t_global_start = time.time()
    # 9 Active Live Trading Pairs + 1 Research Pair
    pairs = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "GBPJPY", "EURJPY", "USDCAD", "XAUUSD", "AUDNZD", "EURGBP"]

    print("=" * 115)
    print(f"🚀 INITIATING EXTENSIVE ALL-PAIRS IS/OOS REAL & SYNTHETIC STRESS LAB")
    print(f"Universe ({len(pairs)} Assets): {pairs}")
    print(f"Engine Settings: Dynamically Queried Fresh from SQLite (data/forex_params.db)")
    print("=" * 115)

    all_pair_results = {}
    for sym in pairs:
        res = run_stress_test_for_symbol(sym)
        all_pair_results[sym] = res

    # Consolidated Portfolio Metrics across Quadrants
    quadrant_totals = {
        "1. Real In-Sample (IS: 70% | 2022-2025)": {"trades": 0, "wins": 0, "net_pnl": 0.0, "net_pips": 0.0, "gross_win": 0.0, "gross_loss": 0.0, "tp_cnt": 0, "sl_cnt": 0, "mp_cnt": 0, "mh_cnt": 0},
        "2. Real Out-of-Sample (OOS: 30% | 2025-2026)": {"trades": 0, "wins": 0, "net_pnl": 0.0, "net_pips": 0.0, "gross_win": 0.0, "gross_loss": 0.0, "tp_cnt": 0, "sl_cnt": 0, "mp_cnt": 0, "mh_cnt": 0},
        "3. Synthetic In-Sample (Student-t Shocks)": {"trades": 0, "wins": 0, "net_pnl": 0.0, "net_pips": 0.0, "gross_win": 0.0, "gross_loss": 0.0, "tp_cnt": 0, "sl_cnt": 0, "mp_cnt": 0, "mh_cnt": 0},
        "4. Synthetic Out-of-Sample (Alt Reality)": {"trades": 0, "wins": 0, "net_pnl": 0.0, "net_pips": 0.0, "gross_win": 0.0, "gross_loss": 0.0, "tp_cnt": 0, "sl_cnt": 0, "mp_cnt": 0, "mh_cnt": 0},
    }

    # Aggregate
    for sym, p_data in all_pair_results.items():
        for q in p_data.get("quadrants", []):
            q_name = q["quadrant"]
            if q_name in quadrant_totals:
                t = q["trades"]
                wr = q["win_rate_pct"] / 100.0
                wins = int(round(t * wr))
                pnl = q["net_pnl"]
                pips = q["net_pips"]
                pf = q["profit_factor"]
                # Approximate gross win / loss from PF and Net PnL
                if pf > 1.0 and pnl > 0:
                    gross_loss = pnl / (pf - 1.0)
                    gross_win = pf * gross_loss
                elif pf > 0:
                    gross_loss = abs(pnl) / (1.0 - pf)
                    gross_win = pf * gross_loss
                else:
                    gross_loss = abs(pnl)
                    gross_win = 0.0

                quadrant_totals[q_name]["trades"] += t
                quadrant_totals[q_name]["wins"] += wins
                quadrant_totals[q_name]["net_pnl"] += pnl
                quadrant_totals[q_name]["net_pips"] += pips
                quadrant_totals[q_name]["gross_win"] += gross_win
                quadrant_totals[q_name]["gross_loss"] += gross_loss
                quadrant_totals[q_name]["tp_cnt"] += q.get("tp_count", 0)
                quadrant_totals[q_name]["sl_cnt"] += q.get("sl_count", 0)
                quadrant_totals[q_name]["mp_cnt"] += q.get("midpoint_count", 0)
                quadrant_totals[q_name]["mh_cnt"] += q.get("max_hold_count", 0)

    summary_rows = []
    for q_name, stats in quadrant_totals.items():
        tr = stats["trades"]
        wr = (stats["wins"] / tr * 100.0) if tr > 0 else 0.0
        pf = (stats["gross_win"] / max(stats["gross_loss"], 1e-4)) if stats["gross_loss"] > 0 else 0.0
        summary_rows.append({
            "quadrant": q_name,
            "trades": tr,
            "win_rate_pct": round(wr, 1),
            "profit_factor": round(pf, 2),
            "net_pnl": round(stats["net_pnl"], 2),
            "net_pips": round(stats["net_pips"], 1),
            "tp_count": stats["tp_cnt"],
            "sl_count": stats["sl_cnt"],
            "midpoint_count": stats["mp_cnt"],
            "max_hold_count": stats["mh_cnt"]
        })

    payload = {
        "timestamp_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "pairs_tested": pairs,
        "quadrant_summary": summary_rows,
        "pair_details": all_pair_results
    }

    out_file = CACHE_DIR / "all_pairs_current_settings_stress_test_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\n" + "=" * 115)
    print("🏆 PORTFOLIO AGGREGATE STRESS TEST RESULTS ACROSS ALL 4 QUADRANTS")
    print("=" * 115)
    print(f"{'Quadrant':<45} | {'Trades':<6} | {'WR%':<7} | {'PF':<5} | {'Net PnL ($)':<15} | {'Net Pips':<12}")
    print("-" * 115)
    for sr in summary_rows:
        print(f"{sr['quadrant']:<45} | {sr['trades']:<6d} | {sr['win_rate_pct']:<6.1f}% | {sr['profit_factor']:<5.2f} | ${sr['net_pnl']:<14,.2f} | {sr['net_pips']:<11.1f}p")

    print("\n" + "=" * 115)
    print(f"🎉 ALL {len(pairs)} PAIRS TESTED IN {time.time() - t_global_start:.1f}s")
    print(f"📁 Results saved to: {out_file}")
    print("=" * 115)


if __name__ == "__main__":
    main()
