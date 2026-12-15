"""
Synthetic Market Generator & Multi-Pair Monte Carlo Stress Lab (ANT_FOREX)
Preserves:
1. Diurnal Volatility (intraday session cycle)
2. Fat Tails (Student-t leptokurtic return shocks)
3. ATR Distribution & Candle Geometry (continuous OHLC bounds)
4. Macro Leading Indicators & Model 3 Cross-Asset Confluence
Runs parallel simulations across CPU cores to compute:
- Empirical Win Rate Distribution & 95% Confidence Intervals
- Worst-Case Drawdown across N alternative realities
- Risk of Ruin (% paths exceeding 5%, 8%, 10% drawdown)
"""

import sys
import time
import json
from pathlib import Path
from typing import Dict, List, Any, Tuple
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.simulation_engine import run_forex_simulation
from data.db_manager import get_pair_parameters, DEFAULT_PROFILES

DATA_DIR = PROJECT_ROOT / "data" / "historical"
OUTPUT_DIR = PROJECT_ROOT / "data" / "cache"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def generate_synthetic_path(
    df_base: pd.DataFrame,
    seed: int,
    scale: float = 0.00008,
    vol_wobble: float = 0.03
) -> pd.DataFrame:
    """
    Generates a single synthetic 1-year market path:
    - Retains original timestamp and session order (100% diurnal vol preservation)
    - Injects heavy-tailed Student-t shocks into intra-bar returns (fat tails)
    - Reconstructs continuous OHLC candle geometry without artificial price gaps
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

    # Fat-tail Student-t shocks (degrees of freedom = 4)
    # Plus subtle random walk in volatility amplitude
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


ECN_SPREADS = {
    "EURUSD": 0.8,
    "GBPUSD": 1.0,
    "USDJPY": 0.8,
    "AUDUSD": 0.9,
    "GBPJPY": 1.4,
    "EURJPY": 1.2,
    "USDCAD": 1.1,
    "XAUUSD": 2.0
}


def _simulate_single_path_worker(args: Tuple[pd.DataFrame, str, Dict[str, Any], int, float]) -> Dict[str, Any]:
    """Worker function executed inside multiprocessing pool."""
    df_base, symbol, p, seed, scale = args
    synth_df = generate_synthetic_path(df_base, seed=seed, scale=scale, vol_wobble=0.0)

    spread = ECN_SPREADS.get(symbol.upper(), 1.0)
    l_th = float(p.get("long_thresh", 0.53))
    s_th = float(p.get("short_thresh", 0.47))
    m3_th = float(p.get("model3_threshold", 0.65))
    use_m3 = bool(p.get("use_model3", True))
    sl_atr = float(p.get("sl_atr_mult", 2.2 if symbol.upper() == "AUDUSD" else 2.0))
    tp_atr = float(p.get("tp_atr_mult", 2.8 if symbol.upper() == "AUDUSD" else 3.0))
    max_hold = int(p.get("max_hold_bars", 10 if symbol.upper() == "AUDUSD" else 12))
    mp_pct = float(p.get("midpoint_tp_pct", 0.50))
    max_sp = float(p.get("max_spread_pips", 1.5)) if bool(p.get("enable_spread_armor", True)) else None
    china_pause = bool(p.get("enable_china_macro_pause", symbol.upper() == "AUDUSD"))

    trades, eq, m = run_forex_simulation(
        df=synth_df,
        symbol=symbol,
        target_mode=p.get("target_mode", "Dynamic ATR Multipliers"),
        sl_atr_mult=sl_atr,
        tp_atr_mult=tp_atr,
        sl_pips=float(p.get("sl_pips", 15.0)),
        tp_pips=float(p.get("tp_pips", 30.0)),
        max_hold_bars=max_hold,
        filter_chop=bool(p.get("filter_chop", False)),
        filter_smc=bool(p.get("filter_smc", False)),
        session_allowed=[(0, 24)],
        spread_pips=spread,
        lot_size=0.20,
        capital=100000.0,
        engine_mode=str(p.get("engine_mode", "LightGBM ML Conviction")),
        long_thresh=l_th,
        short_thresh=s_th,
        timeframe="M15",
        use_model3_gate=use_m3,
        model3_threshold=m3_th,
        enable_midpoint_check=bool(p.get("enable_midpoint_check", True)),
        midpoint_tp_pct=mp_pct,
        block_rollover=bool(p.get("block_rollover", True)),
        enable_china_macro_pause=china_pause,
        max_spread_pips=max_sp
    )

    return {
        "seed": seed,
        "trades": m.get("trades", 0),
        "win_rate_pct": round(m.get("win_rate_pct", 0.0), 2),
        "profit_factor": round(m.get("profit_factor", 0.0), 2),
        "max_dd_pct": round(m.get("max_dd_pct", 0.0), 2),
        "total_pips": round(m.get("total_pips", 0.0), 1),
        "net_return_pct": round(m.get("net_return_pct", 0.0), 2)
    }


def run_monte_carlo_for_pair(
    symbol: str,
    n_paths: int = 500,
    n_bars: int = 25000,
    max_workers: int = 8,
    scale: float = 0.00008
) -> Dict[str, Any]:
    """Runs N synthetic 1-year simulations for a single pair using parallel processes."""
    p_path = DATA_DIR / f"{symbol}_M15.parquet"
    if not p_path.exists():
        print(f"[ERROR] Historical data missing for {symbol}: {p_path}")
        return {}

    df_raw = pd.read_parquet(p_path)
    df_raw["time"] = pd.to_datetime(df_raw["time"], utc=True)
    df_raw = df_raw.sort_values("time").reset_index(drop=True)
    df_1y = df_raw.iloc[-n_bars:].copy().reset_index(drop=True)

    params = get_pair_parameters(symbol)
    print(f"\n{'='*70}")
    print(f"[*] [MONTE CARLO] Starting {n_paths} Synthetic Realities for {symbol}")
    print(f"    Baseline Bars: {len(df_1y):,} | Workers: {max_workers} | SL: {params.get('sl_atr_mult')} ATR | TP: {params.get('tp_atr_mult')} ATR")
    print(f"{'='*70}")

    tasks = [(df_1y, symbol, params, 1000 + i * 7, scale) for i in range(n_paths)]
    results = []
    t0 = time.time()

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_simulate_single_path_worker, task): i for i, task in enumerate(tasks)}
        completed = 0
        for fut in as_completed(futures):
            res = fut.result()
            results.append(res)
            completed += 1
            if completed % 100 == 0 or completed == n_paths:
                elapsed = time.time() - t0
                rate = completed / elapsed
                print(f"   [{symbol}] Progress: {completed}/{n_paths} paths ({completed/n_paths*100:.1f}%) | Speed: {rate:.1f} paths/sec")

    t_total = time.time() - t0

    # Statistical Aggregations
    wr_vals = [r["win_rate_pct"] for r in results]
    pf_vals = [r["profit_factor"] for r in results]
    dd_vals = [abs(r["max_dd_pct"]) for r in results]
    pips_vals = [r["total_pips"] for r in results]
    trades_vals = [r["trades"] for r in results]

    wr_p5, wr_median, wr_p95 = np.percentile(wr_vals, [5, 50, 95])
    pf_p5, pf_median, pf_p95 = np.percentile(pf_vals, [5, 50, 95])
    pips_p5, pips_median, pips_p95 = np.percentile(pips_vals, [5, 50, 95])
    worst_case_dd = max(dd_vals)
    dd_p95 = np.percentile(dd_vals, 95)

    # Risk of Ruin metrics (drawdown exceeding thresholds)
    ruin_5 = sum(1 for d in dd_vals if d >= 5.0) / len(dd_vals) * 100.0
    ruin_8 = sum(1 for d in dd_vals if d >= 8.0) / len(dd_vals) * 100.0
    ruin_10 = sum(1 for d in dd_vals if d >= 10.0) / len(dd_vals) * 100.0

    summary = {
        "symbol": symbol,
        "n_paths": n_paths,
        "elapsed_seconds": round(t_total, 2),
        "avg_trades": round(float(np.mean(trades_vals)), 1),
        "win_rate": {
            "mean": round(float(np.mean(wr_vals)), 2),
            "median": round(float(wr_median), 2),
            "std": round(float(np.std(wr_vals)), 2),
            "ci_95_low": round(float(wr_p5), 2),
            "ci_95_high": round(float(wr_p95), 2),
            "min": round(float(min(wr_vals)), 2),
            "max": round(float(max(wr_vals)), 2)
        },
        "profit_factor": {
            "median": round(float(pf_median), 2),
            "ci_95_low": round(float(pf_p5), 2),
            "ci_95_high": round(float(pf_p95), 2)
        },
        "drawdown": {
            "worst_case_max_dd": round(float(worst_case_dd), 2),
            "p95_dd": round(float(dd_p95), 2),
            "median_dd": round(float(np.median(dd_vals)), 2)
        },
        "risk_of_ruin": {
            "exceed_5pct": round(float(ruin_5), 2),
            "exceed_8pct": round(float(ruin_8), 2),
            "exceed_10pct": round(float(ruin_10), 2)
        },
        "annual_pips": {
            "median": round(float(pips_median), 1),
            "ci_95_low": round(float(pips_p5), 1),
            "ci_95_high": round(float(pips_p95), 1)
        },
        "raw_paths": results
    }

    print(f"\n[+] [{symbol} SUMMARY ACROSS {n_paths} SYNTHETIC PATHS]")
    print(f"   Win Rate 95% CI: [{summary['win_rate']['ci_95_low']}% - {summary['win_rate']['ci_95_high']}%] (Median: {summary['win_rate']['median']}%)")
    print(f"   Profit Factor: Median {summary['profit_factor']['median']} (95% CI: [{summary['profit_factor']['ci_95_low']} - {summary['profit_factor']['ci_95_high']}])")
    print(f"   Worst-Case Max Drawdown: {summary['drawdown']['worst_case_max_dd']}%")
    print(f"   Risk of Ruin (DD > 10%): {summary['risk_of_ruin']['exceed_10pct']}%")
    print(f"   Annual Net Pips (Median): {summary['annual_pips']['median']:+,.1f} pips")
    print(f"   Completed in {t_total:.1f}s ({n_paths / t_total:.1f} paths/sec)")
    return summary


def run_all_pairs_monte_carlo(
    symbols: Optional[List[str]] = None,
    n_paths: int = 500,
    max_workers: int = 8
) -> Dict[str, Any]:
    """Runs the synthetic stress test across all requested pairs."""
    if symbols is None:
        symbols = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "GBPJPY", "EURJPY", "USDCAD", "XAUUSD"]

    all_summaries = {}
    master_t0 = time.time()

    for sym in symbols:
        try:
            summary = run_monte_carlo_for_pair(
                symbol=sym,
                n_paths=n_paths,
                max_workers=max_workers
            )
            all_summaries[sym] = summary
        except Exception as e:
            print(f"[ERROR] Failed running Monte Carlo for {sym}: {e}")

    master_elapsed = time.time() - master_t0

    # Save to disk
    save_path = OUTPUT_DIR / "monte_carlo_synthetic_results.json"
    with open(save_path, "w") as f:
        # Strip raw paths for compact JSON
        clean_save = {}
        for s, d in all_summaries.items():
            cd = {k: v for k, v in d.items() if k != "raw_paths"}
            clean_save[s] = cd
        json.dump(clean_save, f, indent=2)

    print(f"\n{'='*80}")
    print(f"[COMPLETE] ALL {len(symbols)} PAIRS COMPLETED IN {master_elapsed/60:.2f} MINUTES")
    print(f"[SAVED] Results saved to: {save_path}")
    print(f"{'='*80}\n")
    return all_summaries


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Multi-Pair Synthetic Stress Lab")
    parser.add_argument("--symbols", type=str, default="EURUSD,GBPUSD,USDJPY,AUDUSD,GBPJPY,EURJPY,USDCAD,XAUUSD", help="Comma-separated symbols")
    parser.add_argument("--paths", type=int, default=500, help="Number of synthetic paths per pair")
    parser.add_argument("--workers", type=int, default=8, help="Number of parallel worker processes")
    args = parser.parse_args()

    sym_list = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    run_all_pairs_monte_carlo(symbols=sym_list, n_paths=args.paths, max_workers=args.workers)
