"""
Comprehensive In-Sample (70%) vs Out-of-Sample (30%) & Real vs Synthetic Stress Test
Evaluates all 8 currency pairs & Gold with:
- Continuous 2-Bar Slope Filter active on all pairs (-10m <= -5m <= T0 for Long, -10m >= -5m >= T0 for Short)
- Rolling 15m Cadence active ONLY for XAUUSD
- Latest calibrated DB parameters (Dynamic ATR, Model 3 gates, Midpoint Alpha, Tri-Session Windows)
"""

import sys
import time
import json
from pathlib import Path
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
    
    # Enforce active configuration according to user request
    long_slope = p.get("long_slope_filter", "Continuous 2-Bar (-10m <= -5m <= T0)")
    short_slope = p.get("short_slope_filter", "Continuous 2-Bar (-10m >= -5m >= T0)")
    enable_rolling = bool(p.get("enable_rolling_15m", False))
    
    # Double check rolling constraint: ONLY for XAUUSD
    if symbol.upper() != "XAUUSD":
        enable_rolling = False
    else:
        enable_rolling = True

    print("\n" + "="*115)
    print(f"🔬 STRESS TEST FOR {symbol} | Slope: {long_slope[:20]} | Rolling15m: {enable_rolling}")
    print("="*115)
    print(f"SL: {p.get('sl_atr_mult')}x ATR (+{p.get('sl_buffer_pips')}p) | TP: {p.get('tp_atr_mult')}x ATR | Hold: {p.get('max_hold_bars')} bars")
    print(f"M1 Long/Short: {p.get('long_thresh')}/{p.get('short_thresh')} | M3 Cutoff: >={p.get('model3_threshold')} | Midpoint: {p.get('enable_midpoint_check')}")
    print(f"Session: {p.get('session_window')[:45]}... | Lot: {p.get('lot_size')} | Spread: {p.get('spread_pips')}p")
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

    sess_choice = p.get("session_window", "All Sessions (24/5 Global)")
    session_allowed = MASTER_SESSION_WINDOWS.get(sess_choice, [(0, 24)])
    lot_size = float(p.get("lot_size", 0.20))
    spread_pips = float(p.get("spread_pips", 1.0))

    results = []
    trades_dict = {}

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
            enable_breakeven=bool(p.get("enable_breakeven", False)),
            breakeven_trigger_pips=float(p.get("breakeven_trigger_pips", 10.0)),
            enable_trailing=bool(p.get("enable_trailing", False)),
            trail_dist_pips=float(p.get("trail_dist_pips", 10.0)),
            use_meta_model=bool(p.get("use_meta_model", False)),
            meta_threshold=float(p.get("meta_threshold", 0.0)),
            use_model3_gate=bool(p.get("use_model3", True)),
            model3_threshold=float(p.get("model3_threshold", 0.50)),
            timeframe=str(p.get("timeframe", "M15")),
            enable_midpoint_check=bool(p.get("enable_midpoint_check", True)),
            midpoint_tp_pct=float(p.get("midpoint_tp_pct", 0.50)),
            block_rollover=bool(p.get("block_rollover", True)),
            enable_china_macro_pause=bool(p.get("enable_china_macro_pause", False)),
            max_spread_pips=float(p.get("max_spread_pips", 2.0)) if bool(p.get("enable_spread_armor", True)) else None,
            long_slope_mode=long_slope,
            short_slope_mode=short_slope,
            entry_delay_min=int(p.get("entry_delay_min", 0)),
            enable_rolling_15m=enable_rolling
        )
        elapsed = time.time() - t0
        trades_dict[label] = trades_df

        buys = trades_df[trades_df["direction"] == "BUY"] if not trades_df.empty else pd.DataFrame()
        sells = trades_df[trades_df["direction"] == "SELL"] if not trades_df.empty else pd.DataFrame()
        b_wr = float((buys["pnl"] > 0).mean() * 100) if len(buys) > 0 else 0.0
        s_wr = float((sells["pnl"] > 0).mean() * 100) if len(sells) > 0 else 0.0
        b_pf = float(buys[buys["pnl"] > 0]["pnl"].sum() / max(abs(buys[buys["pnl"] <= 0]["pnl"].sum()), 1e-4)) if len(buys) > 0 else 0.0
        s_pf = float(sells[sells["pnl"] > 0]["pnl"].sum() / max(abs(sells[sells["pnl"] <= 0]["pnl"].sum()), 1e-4)) if len(sells) > 0 else 0.0

        reasons = trades_df["reason"].value_counts().to_dict() if not trades_df.empty else {}
        tp_cnt = int(reasons.get("Take-Profit", 0))
        sl_cnt = int(reasons.get("Stop-Loss", 0))
        mp_cnt = int(reasons.get("Midpoint-Alpha-Exit", 0))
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

    # Print pair summary
    print(f"{'Quadrant':<45} | {'Trades':<6} | {'WR%':<7} | {'PF':<5} | {'Net PnL ($)':<14} | {'Net Pips':<10} | {'Max DD':<7} | {'Sharpe'}")
    print("-" * 115)
    for r in results:
        print(f"{r['quadrant']:<45} | {r['trades']:<6d} | {r['win_rate_pct']:<6.1f}% | {r['profit_factor']:<5.2f} | ${r['net_pnl']:<13,.2f} | {r['net_pips']:<9.1f}p | {r['max_dd_pct']:<6.2f}% | {r['sharpe']:<6.2f}")

    return {
        "symbol": symbol,
        "parameters": p,
        "quadrants": results
    }


def main():
    t_global_start = time.time()
    pairs = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "GBPJPY", "EURJPY", "USDCAD", "XAUUSD"]

    print("=" * 115)
    print(f"🚀 INITIATING EXTENSIVE 8-PAIR IS/OOS REAL & SYNTHETIC STRESS LAB")
    print(f"Universe: {pairs}")
    print(f"Rule Set: Continuous 2-Bar Pre-Signal Slope ON ALL PAIRS | Rolling 15m ON XAUUSD ONLY")
    print("=" * 115)

    all_pair_results = {}
    for sym in pairs:
        res = run_stress_test_for_symbol(sym)
        all_pair_results[sym] = res

    # Save to JSON
    out_file = CACHE_DIR / "all_8pairs_is_oos_stress_test_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(all_pair_results, f, indent=2)

    print("\n" + "=" * 115)
    print(f"🎉 ALL 8 PAIRS TESTED SUCCESSFULLY IN {time.time() - t_global_start:.1f}s")
    print(f"📁 Full audit database saved to: {out_file}")
    print("=" * 115)


if __name__ == "__main__":
    main()
