"""
In-Sample vs. Out-of-Sample & Real vs. Synthetic Stress Test for EURJPY & XAUUSD
Picks up latest active parameters from SQLite Database (forex_params.db).
Splits data into:
- In-Sample (IS): First 70% of data (~3 years, mid-2022 to mid-2025)
- Out-of-Sample (OOS): Last 30% unseen data (~1.25 years, mid-2025 to Sept 2026)
Generates:
- Synthetic IS and Synthetic OOS market paths via Student-t fat-tailed stochastic perturber
Outputs institutional comparison tables across all 4 quadrants per asset.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import time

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

def run_test_for_symbol(symbol: str):
    p = get_pair_parameters(symbol)
    print("\n" + "="*110)
    print(f"🔬 RUNNING TEST FOR {symbol} WITH LATEST DB PARAMETERS")
    print("="*110)
    print(f"Timeframe: {p.get('timeframe')} | Target Mode: {p.get('target_mode')}")
    print(f"SL: {p.get('sl_atr_mult')}x ATR (+{p.get('sl_buffer_pips')}p) | TP: {p.get('tp_atr_mult')}x ATR | Hold: {p.get('max_hold_bars')} bars")
    print(f"Long Thresh: {p.get('long_thresh')} | Short Thresh: {p.get('short_thresh')}")
    print(f"Model 3 Gate: {p.get('use_model3')} (Cutoff >= {p.get('model3_threshold')})")
    print(f"Midpoint Alpha: {p.get('enable_midpoint_check')} ({int(float(p.get('midpoint_tp_pct', 0.5))*100)}% TP)")
    print(f"Long Slope: {p.get('long_slope_filter')} | Short Slope: {p.get('short_slope_filter')}")
    print(f"Rolling 15m Cadence: {p.get('enable_rolling_15m')} | Entry Delay: +{p.get('entry_delay_min')}m")
    print(f"Session Window: {p.get('session_window')}")
    print(f"Lot Size: {p.get('lot_size')} Lots | Spread Buffer: {p.get('spread_pips')} pips")
    print("-" * 110)

    # Load 15m dataset
    p_path = DATA_DIR / f"{symbol}_M15.parquet"
    if not p_path.exists():
        print(f"Missing data file: {p_path}")
        return

    df_raw = pd.read_parquet(p_path)
    df_raw["time"] = pd.to_datetime(df_raw["time"], utc=True)
    df_raw = df_raw.sort_values("time").reset_index(drop=True)

    n_total = len(df_raw)
    n_split = int(n_total * 0.70)

    df_is = df_raw.iloc[:n_split].copy().reset_index(drop=True)
    df_oos = df_raw.iloc[n_split:].copy().reset_index(drop=True)

    # Generate Synthetic IS and OOS
    scale = 0.00012 if "XAU" in symbol else 0.00008
    synth_is = generate_synthetic_path(df_is, seed=42, scale=scale)
    synth_oos = generate_synthetic_path(df_oos, seed=1042, scale=scale)

    quadrants = [
        ("1. Real In-Sample (IS: 70% | 2022-2025)", df_is, "Real", "IS"),
        ("2. Real Out-of-Sample (OOS: 30% | 2025-2026)", df_oos, "Real", "OOS"),
        ("3. Synthetic In-Sample (Student-t Fat Tails)", synth_is, "Synthetic", "IS"),
        ("4. Synthetic Out-of-Sample (Alternative Reality)", synth_oos, "Synthetic", "OOS"),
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
            long_slope_mode=str(p.get("long_slope_filter", "Off")),
            short_slope_mode=str(p.get("short_slope_filter", "Off")),
            entry_delay_min=int(p.get("entry_delay_min", 0)),
            enable_rolling_15m=bool(p.get("enable_rolling_15m", False))
        )
        elapsed = time.time() - t0
        trades_dict[label] = trades_df

        results.append({
            "Quadrant": label,
            "Type": data_type,
            "Split": split_type,
            "Bars": len(df_data),
            "Trades": m["trades"],
            "Win Rate": f"{m['win_rate_pct']:.1f}%",
            "Profit Factor": f"{m['profit_factor']:.2f}",
            "Net PnL ($)": f"${m['final_equity'] - 100000.0:+,.2f}",
            "Net Pips": f"{m['total_pips']:+.1f} p",
            "Max DD": f"{m['max_dd_pct']:.2f}%",
            "Sharpe": f"{m['sharpe']:.2f}",
            "Win/Loss Payoff": f"{m['win_loss_payoff']:.2f}x",
            "Time": f"{elapsed:.2f}s",
            "_raw_m": m
        })

    # Print Summary Table
    print(f"{'Quadrant / Test Path':<50} | {'Trades':<6} | {'Win Rate':<8} | {'PF':<5} | {'Net PnL ($)':<15} | {'Net Pips':<11} | {'Max DD':<7} | {'Sharpe'}")
    print("-" * 125)
    for r in results:
        print(f"{r['Quadrant']:<50} | {r['Trades']:<6} | {r['Win Rate']:<8} | {r['Profit Factor']:<5} | {r['Net PnL ($)']:<15} | {r['Net Pips']:<11} | {r['Max DD']:<7} | {r['Sharpe']}")

    # Detailed Directional & Exit Diagnostics
    print("\n" + "-" * 110)
    print(f"📊 {symbol} DETAILED DIRECTIONAL & EXIT BREAKDOWN")
    print("-" * 110)
    for label, t_df in trades_dict.items():
        if t_df.empty:
            continue
        buys = t_df[t_df["direction"] == "BUY"]
        sells = t_df[t_df["direction"] == "SELL"]
        b_wr = (buys["pnl"] > 0).mean() * 100 if len(buys) > 0 else 0
        s_wr = (sells["pnl"] > 0).mean() * 100 if len(sells) > 0 else 0
        b_pf = buys[buys["pnl"] > 0]["pnl"].sum() / max(abs(buys[buys["pnl"] <= 0]["pnl"].sum()), 1e-4) if len(buys) > 0 else 0
        s_pf = sells[sells["pnl"] > 0]["pnl"].sum() / max(abs(sells[sells["pnl"] <= 0]["pnl"].sum()), 1e-4) if len(sells) > 0 else 0
        
        reasons = t_df["reason"].value_counts().to_dict()
        tp_cnt = reasons.get("Take-Profit", 0)
        sl_cnt = reasons.get("Stop-Loss", 0)
        mp_cnt = reasons.get("Midpoint-Alpha-Exit", 0)
        mh_cnt = reasons.get("Max-Hold Time", 0)

        print(f"[{label}]")
        print(f"  🟢 BUYS:  {len(buys):3d} trades | WR: {b_wr:5.1f}% | PF: {b_pf:5.2f} | Net: ${buys['pnl'].sum():+,.2f}")
        print(f"  🔴 SELLS: {len(sells):3d} trades | WR: {s_wr:5.1f}% | PF: {s_pf:5.2f} | Net: ${sells['pnl'].sum():+,.2f}")
        print(f"  🚪 EXITS: TP: {tp_cnt} ({tp_cnt/len(t_df)*100:.1f}%) | SL: {sl_cnt} ({sl_cnt/len(t_df)*100:.1f}%) | Midpoint Alpha: {mp_cnt} ({mp_cnt/len(t_df)*100:.1f}%) | Max Hold: {mh_cnt} ({mh_cnt/len(t_df)*100:.1f}%)\n")

    return results

if __name__ == "__main__":
    t_start = time.time()
    res_eurjpy = run_test_for_symbol("EURJPY")
    res_xauusd = run_test_for_symbol("XAUUSD")
    print("\n" + "="*110)
    print(f"✅ ALL TESTS COMPLETED IN {time.time()-t_start:.1f}s")
    print("="*110)
