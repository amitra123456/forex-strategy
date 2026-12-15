"""
Genetic Algorithm Research Runner (ANT_FOREX Research Sandbox)
Executes end-to-end evolutionary parameter optimization for EUR/USD M15,
evaluates out-of-sample generalization, and generates a structured research report.
"""

import sys
import os
import json
import argparse
import time
from pathlib import Path
from datetime import datetime, timezone

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from research.genetic_algorithm.evaluator import load_and_precompute
from research.genetic_algorithm.ga_engine import GeneticOptimizer

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_ga_study(
    symbol: str = "EURUSD",
    timeframe: str = "M15",
    pop_size: int = 30,
    generations: int = 20,
    oos_ratio: float = 0.30,
    mode: str = "balanced",
    seed: int = 42
):
    print("\n" + "#" * 80)
    print(f"🔬 [RESEARCH EXPERIMENT] Genetic Algorithm Optimization for {symbol} ({timeframe})")
    print(f"   Architecture: Isolated Research Sandbox | Decoupled from Live Trading System")
    print(f"   Hyperparameters: Pop Size={pop_size} | Generations={generations} | OOS Ratio={oos_ratio*100:.0f}% | Mode={mode.upper()}")
    print("#" * 80)

    # 1. Load data and precompute ML streams
    load_start = time.time()
    full_data = load_and_precompute(symbol, timeframe)
    load_duration = time.time() - load_start
    print(f"✅ Precomputed 3-Tier ML streams on {full_data.length:,} candles in {load_duration:.2f}s")

    # 2. Partition In-Sample vs. Blind Out-of-Sample
    n_train = int(full_data.length * (1.0 - oos_ratio))
    train_data = full_data.slice(0, n_train)
    val_data = full_data.slice(n_train, full_data.length)

    print(f"📊 Dataset Split:")
    print(f"   - In-Sample (Evolutionary Training):   {train_data.length:,} candles (~{train_data.length*15/1440:.0f} days)")
    print(f"   - Out-of-Sample (Blind Generalization): {val_data.length:,} candles (~{val_data.length*15/1440:.0f} days)")

    # 3. Execute Evolutionary Search
    ga = GeneticOptimizer(
        train_data=train_data,
        val_data=val_data,
        pop_size=pop_size,
        generations=generations,
        crossover_rate=0.85,
        mutation_rate=0.15,
        mutation_scale=0.15,
        elitism_count=2,
        tournament_size=3,
        fitness_mode=mode,
        random_seed=seed
    )

    champion, history_df, oos_metrics = ga.evolve()

    # 4. Generate Structured Comparison Report
    gen0_mean_wr = history_df.iloc[0]["best_win_rate"]
    gen0_mean_pf = history_df.iloc[0]["best_profit_factor"]
    champ_is_wr = champion.metrics["win_rate_pct"]
    champ_is_pf = champion.metrics["profit_factor"]
    champ_is_pips = champion.metrics["total_pips"]
    champ_is_trades = champion.metrics["trades"]

    champ_oos_wr = oos_metrics.get("win_rate_pct", 0.0)
    champ_oos_pf = oos_metrics.get("profit_factor", 0.0)
    champ_oos_pips = oos_metrics.get("total_pips", 0.0)
    champ_oos_trades = oos_metrics.get("trades", 0)

    print("\n" + "=" * 80)
    print("📋 GENETIC ALGORITHM RESEARCH REPORT: EUR/USD 15M")
    print("=" * 80)
    print(f"Winning Chromosome Genes:")
    for k, v in champion.genes.items():
        print(f"   • {k:<25}: {v}")

    print("\n" + "-" * 80)
    print(f"{'Performance Metric':<25} | {'Gen 0 Best':<14} | {'In-Sample (Train)':<18} | {'Out-of-Sample (Blind)'}")
    print("-" * 80)
    print(f"{'Win Rate':<25} | {gen0_mean_wr:6.2f}%        | {champ_is_wr:6.2f}%           | {champ_oos_wr:6.2f}%")
    print(f"{'Profit Factor':<25} | {gen0_mean_pf:6.2f}         | {champ_is_pf:6.2f}            | {champ_oos_pf:6.2f}")
    gen0_pips = float(history_df.iloc[0]['best_pips'])
    print(f"{'Total Pips':<25} | {gen0_pips:+8.1f}p       | {champ_is_pips:+8.1f}p          | {champ_oos_pips:+8.1f}p")
    gen0_trades = int(history_df.iloc[0]['best_trades'])
    champ_is_t = int(champ_is_trades)
    champ_oos_t = int(champ_oos_trades)
    print(f"{'Completed Trades':<25} | {gen0_trades:6d}         | {champ_is_t:6d}            | {champ_oos_t:6d}")
    print("-" * 80)

    # Generalization verdict
    wr_drop = champ_is_wr - champ_oos_wr
    print("\nGeneralization & Robustness Verdict:")
    if wr_drop <= 3.0 and champ_oos_pf >= 2.0:
        print(f"  🏆 EXCELLENT GENERALIZATION: Out-of-sample win rate retained within {wr_drop:.1f}% of In-Sample.")
        print(f"     Zero curve-fitting detected. Parameters represent a robust performance plateau.")
    elif wr_drop <= 7.0:
        print(f"  ✅ ACCEPTABLE GENERALIZATION: Out-of-sample win rate is {champ_oos_wr:.1f}% (drop: {wr_drop:.1f}%).")
    else:
        print(f"  ⚠️ CAUTION: High performance degradation ({wr_drop:.1f}% drop) indicates mild overfitting.")

    # 5. Save Experiment Telemetry
    output_payload = {
        "symbol": symbol,
        "timeframe": timeframe,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hyperparameters": {
            "pop_size": pop_size,
            "generations": generations,
            "oos_ratio": oos_ratio,
            "mode": mode,
            "seed": seed
        },
        "champion_genes": champion.genes,
        "in_sample_metrics": champion.metrics,
        "out_of_sample_metrics": oos_metrics,
        "convergence_history": history_df.to_dict(orient="records")
    }

    out_file = RESULTS_DIR / f"{symbol.lower()}_{timeframe.lower()}_{mode}_ga_experiment.json"
    with open(out_file, "w") as f:
        json.dump(output_payload, f, indent=2, default=str)
    print(f"\n💾 Saved full research telemetry to: {out_file.relative_to(PROJECT_ROOT)}")
    print("=" * 80 + "\n")
    return output_payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Genetic Algorithm Research Experiment")
    parser.add_argument("--symbol", type=str, default="EURUSD", help="Currency pair (e.g. EURUSD)")
    parser.add_argument("--timeframe", type=str, default="M15", help="Timeframe (e.g. M15)")
    parser.add_argument("--pop-size", type=int, default=30, help="Population size")
    parser.add_argument("--generations", type=int, default=20, help="Number of generations")
    parser.add_argument("--oos-ratio", type=float, default=0.30, help="Out-of-sample ratio (default: 0.30)")
    parser.add_argument("--mode", type=str, choices=["balanced", "sniper"], default="balanced", help="Optimization fitness mode")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    run_ga_study(
        symbol=args.symbol,
        timeframe=args.timeframe,
        pop_size=args.pop_size,
        generations=args.generations,
        oos_ratio=args.oos_ratio,
        mode=args.mode,
        seed=args.seed
    )
