"""
Genetic Algorithm Optimizer for M1 + Unified M3 Architecture (EUR/USD M15)
Integrates M2 execution environment into M3, eliminates M2, and evolves
the sweet spot parameters targeting maximum win rate, profit factor, and robustness.
"""

import sys
import os
import json
import time
import random
import copy
import argparse
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import roc_auc_score

# Ensure project root is on sys.path
PROJECT_ROOT = Path("c:/Users/amitr/OneDrive/Documents/ANT_FOREX")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from data.data_loader import load_candles
from models.hmm_detector import get_pair_model
from models.meta_model import build_meta_features
from data.triangular_features import build_triangular_features
from analysis.simulation_engine import compute_ml_probabilities

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Parameter Search Space for M1 + Unified M3
GENE_BOUNDS = {
    "sl_atr_mult": {"min": 1.5, "max": 4.5, "type": float, "decimals": 2},
    "tp_atr_mult": {"min": 2.0, "max": 6.5, "type": float, "decimals": 2},
    "max_hold_bars": {"min": 8, "max": 32, "type": int},
    "long_thresh": {"min": 0.54, "max": 0.66, "type": float, "decimals": 3},
    "short_thresh": {"min": 0.34, "max": 0.46, "type": float, "decimals": 3},
    "unified_threshold": {"min": 0.40, "max": 0.65, "type": float, "decimals": 3},
    "breakeven_trigger_pips": {"min": 4.0, "max": 20.0, "type": float, "decimals": 1},
    "enable_breakeven": {"values": [True, False], "type": bool}
}


class PrecomputedUnifiedData:
    def __init__(
        self,
        times: np.ndarray,
        opens: np.ndarray,
        highs: np.ndarray,
        lows: np.ndarray,
        closes: np.ndarray,
        atr: np.ndarray,
        p_m1: np.ndarray,
        p_unified_long: np.ndarray,
        p_unified_short: np.ndarray,
        is_chop: np.ndarray,
        pip_mult: float = 10000.0,
        spread_pips: float = 0.8
    ):
        self.times = times
        self.opens = opens
        self.highs = highs
        self.lows = lows
        self.closes = closes
        self.atr = atr
        self.p_m1 = p_m1
        self.p_unified_long = p_unified_long
        self.p_unified_short = p_unified_short
        self.is_chop = is_chop
        self.pip_mult = pip_mult
        self.spread_pips = spread_pips
        self.length = len(closes)

    def slice(self, start_idx: int, end_idx: int) -> "PrecomputedUnifiedData":
        return PrecomputedUnifiedData(
            times=self.times[start_idx:end_idx],
            opens=self.opens[start_idx:end_idx],
            highs=self.highs[start_idx:end_idx],
            lows=self.lows[start_idx:end_idx],
            closes=self.closes[start_idx:end_idx],
            atr=self.atr[start_idx:end_idx],
            p_m1=self.p_m1[start_idx:end_idx],
            p_unified_long=self.p_unified_long[start_idx:end_idx],
            p_unified_short=self.p_unified_short[start_idx:end_idx],
            is_chop=self.is_chop[start_idx:end_idx],
            pip_mult=self.pip_mult,
            spread_pips=self.spread_pips
        )


def fast_backtest_unified(data: PrecomputedUnifiedData, genes: dict) -> dict:
    """High-speed vectorized backtest optimized for High Win Rate."""
    sl_atr_mult = float(genes["sl_atr_mult"])
    tp_atr_mult = float(genes["tp_atr_mult"])
    max_hold_bars = int(genes["max_hold_bars"])
    long_thresh = float(genes["long_thresh"])
    short_thresh = float(genes["short_thresh"])
    unified_threshold = float(genes["unified_threshold"])
    enable_breakeven = bool(genes.get("enable_breakeven", False))
    breakeven_trigger_pips = float(genes.get("breakeven_trigger_pips", 8.0))

    pip_mult = data.pip_mult
    spread = data.spread_pips / pip_mult
    be_trigger = breakeven_trigger_pips / pip_mult
    be_buffer = 1.0 / pip_mult

    opens = data.opens
    highs = data.highs
    lows = data.lows
    closes = data.closes
    atrs = data.atr
    p_m1 = data.p_m1
    p_u_long = data.p_unified_long
    p_u_short = data.p_unified_short
    is_chop = data.is_chop
    n = data.length

    pips_list = []
    i = 50

    while i < n - max_hold_bars - 2:
        if is_chop[i]:
            i += 1
            continue

        m1_val = p_m1[i]
        if m1_val >= long_thresh:
            direction = 1
            if p_u_long[i] < unified_threshold:
                i += 1
                continue
        elif m1_val <= short_thresh:
            direction = -1
            if p_u_short[i] < unified_threshold:
                i += 1
                continue
        else:
            i += 1
            continue

        entry_idx = i + 1
        entry_price = opens[entry_idx]
        cur_atr = max(atrs[i], 3.0)
        sl_dist = (sl_atr_mult * cur_atr) / pip_mult
        tp_dist = (tp_atr_mult * cur_atr) / pip_mult

        if direction == 1:
            sl_price = entry_price - sl_dist - spread
            tp_price = entry_price + tp_dist
        else:
            sl_price = entry_price + sl_dist + spread
            tp_price = entry_price - tp_dist

        breakeven_activated = False
        exit_pips = 0.0
        held_bars = max_hold_bars

        for h in range(1, max_hold_bars + 1):
            bar = entry_idx + h
            h_p = highs[bar]
            l_p = lows[bar]

            if direction == 1:
                if enable_breakeven and not breakeven_activated:
                    if (h_p - entry_price) >= be_trigger:
                        sl_price = entry_price + be_buffer
                        breakeven_activated = True

                if l_p <= sl_price:
                    exit_pips = (sl_price - entry_price) * pip_mult - data.spread_pips
                    held_bars = h
                    break
                elif h_p >= tp_price:
                    exit_pips = (tp_price - entry_price) * pip_mult - data.spread_pips
                    held_bars = h
                    break
            else:
                if enable_breakeven and not breakeven_activated:
                    if (entry_price - l_p) >= be_trigger:
                        sl_price = entry_price - be_buffer
                        breakeven_activated = True

                if h_p >= sl_price:
                    exit_pips = (entry_price - sl_price) * pip_mult - data.spread_pips
                    held_bars = h
                    break
                elif l_p <= tp_price:
                    exit_pips = (entry_price - tp_price) * pip_mult - data.spread_pips
                    held_bars = h
                    break
        else:
            timeout_bar = entry_idx + max_hold_bars
            if direction == 1:
                exit_pips = (closes[timeout_bar] - entry_price) * pip_mult - data.spread_pips
            else:
                exit_pips = (entry_price - closes[timeout_bar]) * pip_mult - data.spread_pips

        pips_list.append(exit_pips)
        i = entry_idx + held_bars

    trades = len(pips_list)
    if trades == 0:
        return {
            "trades": 0, "win_rate_pct": 0.0, "profit_factor": 0.0,
            "total_pips": 0.0, "max_dd_pct": 100.0, "fitness": -999.0
        }

    pips_arr = np.array(pips_list)
    wins = np.sum(pips_arr > 0)
    win_rate = (wins / trades) * 100.0
    gross_win = np.sum(pips_arr[pips_arr > 0])
    gross_loss = np.abs(np.sum(pips_arr[pips_arr <= 0]))
    total_pips = float(np.sum(pips_arr))

    if gross_loss > 0:
        profit_factor = gross_win / gross_loss
    else:
        profit_factor = 50.0 if gross_win > 0 else 0.0

    # Drawdown
    cum_pips = np.cumsum(pips_arr)
    running_max = np.maximum.accumulate(cum_pips)
    dd_pips = running_max - cum_pips
    max_dd_pips = float(np.max(dd_pips)) if len(dd_pips) > 0 else 0.0
    max_dd_pct = (max_dd_pips / 500.0) * 100.0
    dd_factor = max(0.01, 1.0 - (max_dd_pct / 100.0))

    # High Win % Fitness Formulation:
    # Strongly rewards win rate (power of 2.2), requires minimum trade activity
    target_min_trades = max(20, int(n * 0.001))  # ~70 trades minimum on 70k bars
    volume_factor = min(1.0, trades / float(target_min_trades))
    pip_score = (max(0.0, total_pips) / 100.0) ** 0.5
    win_score = (win_rate / 10.0) ** 2.2
    pf_capped = min(profit_factor, 40.0)

    fitness = win_score * pf_capped * pip_score * dd_factor * volume_factor

    if trades < target_min_trades * 0.40 or profit_factor < 1.5 or total_pips <= 0:
        fitness = -1000.0 + (trades * 0.1)

    return {
        "trades": trades,
        "win_rate_pct": round(win_rate, 2),
        "profit_factor": round(profit_factor, 2),
        "total_pips": round(total_pips, 1),
        "max_dd_pips": round(max_dd_pips, 1),
        "max_dd_pct": round(max_dd_pct, 2),
        "fitness": round(fitness, 3)
    }


class ChromosomeUnified:
    def __init__(self, genes: dict = None):
        self.genes = genes or {}
        self.fitness = -999999.0
        self.metrics = {}

    @classmethod
    def random(cls):
        genes = {}
        for gene_name, spec in GENE_BOUNDS.items():
            if spec["type"] is bool:
                genes[gene_name] = random.choice(spec["values"])
            elif spec["type"] is int:
                genes[gene_name] = random.randint(spec["min"], spec["max"])
            elif spec["type"] is float:
                val = random.uniform(spec["min"], spec["max"])
                genes[gene_name] = round(val, spec.get("decimals", 2))
        return cls(genes=genes)

    def clamp(self):
        for gene_name, spec in GENE_BOUNDS.items():
            if spec["type"] is bool:
                self.genes[gene_name] = bool(self.genes[gene_name])
            elif spec["type"] is int:
                self.genes[gene_name] = int(round(max(spec["min"], min(spec["max"], self.genes[gene_name]))))
            elif spec["type"] is float:
                val = max(spec["min"], min(spec["max"], self.genes[gene_name]))
                self.genes[gene_name] = round(float(val), spec.get("decimals", 2))

    def crossover(self, partner: "ChromosomeUnified", alpha: float = 0.2):
        c1_genes = {}
        c2_genes = {}
        for gene_name, spec in GENE_BOUNDS.items():
            p1_val = self.genes[gene_name]
            p2_val = partner.genes[gene_name]

            if spec["type"] is bool:
                c1_genes[gene_name] = p1_val if random.random() < 0.5 else p2_val
                c2_genes[gene_name] = p2_val if random.random() < 0.5 else p1_val
            elif spec["type"] in (float, int):
                min_v, max_v = min(p1_val, p2_val), max(p1_val, p2_val)
                diff = max_v - min_v
                l_bound = min_v - alpha * diff
                u_bound = max_v + alpha * diff
                val1 = random.uniform(l_bound, u_bound)
                val2 = random.uniform(l_bound, u_bound)

                if spec["type"] is int:
                    c1_genes[gene_name] = int(round(val1))
                    c2_genes[gene_name] = int(round(val2))
                else:
                    c1_genes[gene_name] = round(val1, spec.get("decimals", 2))
                    c2_genes[gene_name] = round(val2, spec.get("decimals", 2))

        c1 = ChromosomeUnified(c1_genes)
        c2 = ChromosomeUnified(c2_genes)
        c1.clamp()
        c2.clamp()
        return c1, c2

    def mutate(self, mutation_rate: float = 0.15, mutation_scale: float = 0.15):
        mutated_genes = copy.deepcopy(self.genes)
        for gene_name, spec in GENE_BOUNDS.items():
            if random.random() < mutation_rate:
                if spec["type"] is bool:
                    mutated_genes[gene_name] = not mutated_genes[gene_name]
                elif spec["type"] in (float, int):
                    span = spec["max"] - spec["min"]
                    delta = random.gauss(0, span * mutation_scale)
                    new_val = mutated_genes[gene_name] + delta
                    if spec["type"] is int:
                        mutated_genes[gene_name] = int(round(new_val))
                    else:
                        mutated_genes[gene_name] = round(new_val, spec.get("decimals", 2))
        mutant = ChromosomeUnified(mutated_genes)
        mutant.clamp()
        return mutant


def train_and_precompute_unified(symbol: str = "EURUSD", oos_ratio: float = 0.30):
    """Trains Unified M3 on In-Sample data, precomputes ML streams across entire dataset."""
    print("Step 1: Loading 100,603 candles of EUR/USD M15 data...")
    df = load_candles(symbol, "M15", date_range="All History")
    n_total = len(df)
    n_train = int(n_total * (1.0 - oos_ratio))

    print(f"Data Split: In-Sample = {n_train:,} candles | Out-of-Sample = {n_total - n_train:,} candles")

    # Model 1 probabilities across full series
    print("Step 2: Precomputing Model 1 probabilities...")
    p_m1 = compute_ml_probabilities(df, symbol, timeframe="M15")

    # HMM Regimes
    hmm = get_pair_model(symbol)
    regimes = hmm.predict(df) if hmm else None
    if hmm:
        chop_labels = [k for k, v in hmm.state_labels.items() if "chop" in str(v).lower()]
        is_chop = np.isin(regimes, chop_labels)
    else:
        is_chop = np.zeros(n_total, dtype=bool)

    # Build M2 and M3 features
    print("Step 3: Constructing Unified Feature Space (11 M2 + 19 M3)...")
    meta_df, m2_cols = build_meta_features(df, symbol, p_m1, regimes)
    tri_df, m3_cols = build_triangular_features(df, symbol=symbol, timeframe="M15")
    unified_df = pd.concat([meta_df[m2_cols], tri_df], axis=1)

    # Train Unified Model strictly on IN-SAMPLE data
    print("Step 4: Extracting candidate training trades from In-Sample slice...")
    pip_mult = 10000.0
    close_arr = df["close"].values
    high_arr = df["high"].values
    low_arr = df["low"].values
    atr_series = ((df["high"] - df["low"]) * pip_mult).rolling(14).mean().fillna(10.0).values

    trade_indices = []
    trade_labels = []
    trade_directions = []

    for i in range(50, n_train - 25):
        prob = p_m1[i]
        if prob >= 0.58:
            direction = 1
        elif prob <= 0.42:
            direction = -1
        else:
            continue

        entry_price = close_arr[i]
        cur_atr = max(atr_series[i], 3.0)
        sl_dist = (3.5 * cur_atr) / pip_mult
        tp_dist = (5.5 * cur_atr) / pip_mult

        if direction == 1:
            sl_price = entry_price - sl_dist
            tp_price = entry_price + tp_dist
        else:
            sl_price = entry_price + sl_dist
            tp_price = entry_price - tp_dist

        win = 0
        for h in range(1, 24):
            bar_h = high_arr[i + h]
            bar_l = low_arr[i + h]
            if direction == 1:
                if bar_l <= sl_price:
                    win = 0
                    break
                elif bar_h >= tp_price:
                    win = 1
                    break
            else:
                if bar_h >= sl_price:
                    win = 0
                    break
                elif bar_l <= tp_price:
                    win = 1
                    break

        trade_indices.append(i)
        trade_labels.append(win)
        trade_directions.append(direction)

    X_train_cand = unified_df.iloc[trade_indices].copy()
    X_train_cand["trade_direction"] = trade_directions
    y_train_cand = np.array(trade_labels)
    feature_cols = list(X_train_cand.columns)

    print(f"Training Unified M3 on {len(y_train_cand):,} In-Sample setups (Base Win Rate: {np.mean(y_train_cand)*100:.1f}%)...")
    lgb_params = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "learning_rate": 0.03,
        "num_leaves": 31,
        "max_depth": 5,
        "feature_fraction": 0.8,
        "verbose": -1,
        "random_state": 42
    }
    train_set = lgb.Dataset(X_train_cand[feature_cols], label=y_train_cand)
    unified_model = lgb.train(lgb_params, train_set, num_boost_round=250)

    # Step 5: Precompute predictions across entire dataset for Long (+1) and Short (-1)
    print("Step 5: Precomputing Unified Gate directional streams...")
    X_full_long = unified_df.copy()
    X_full_long["trade_direction"] = 1
    p_unified_long = unified_model.predict(X_full_long[feature_cols])

    X_full_short = unified_df.copy()
    X_full_short["trade_direction"] = -1
    p_unified_short = unified_model.predict(X_full_short[feature_cols])

    full_data = PrecomputedUnifiedData(
        times=df["time"].values,
        opens=df["open"].values,
        highs=df["high"].values,
        lows=df["low"].values,
        closes=df["close"].values,
        atr=atr_series,
        p_m1=p_m1,
        p_unified_long=p_unified_long,
        p_unified_short=p_unified_short,
        is_chop=is_chop,
        pip_mult=pip_mult,
        spread_pips=0.8
    )

    return full_data, unified_model, feature_cols, n_train


def run_unified_ga_study(pop_size: int = 40, generations: int = 25, seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)

    print("\n" + "#" * 80)
    print("🧬 GENETIC ALGORITHM FOR M1 + UNIFIED M3 ARCHITECTURE")
    print("   Target Objective: High Win % & Institutional Profit Factor")
    print(f"   Population: {pop_size} | Generations: {generations} | Seed: {seed}")
    print("#" * 80 + "\n")

    t0 = time.time()
    full_data, unified_model, feature_cols, n_train = train_and_precompute_unified("EURUSD", oos_ratio=0.30)
    print(f"✅ Data & Precomputed ML streams initialized in {time.time() - t0:.2f}s\n")

    train_data = full_data.slice(0, n_train)
    val_data = full_data.slice(n_train, full_data.length)

    # Evolutionary Loop
    population = [ChromosomeUnified.random() for _ in range(pop_size)]
    for ind in population:
        ind.metrics = fast_backtest_unified(train_data, ind.genes)
        ind.fitness = float(ind.metrics["fitness"])
    population.sort(key=lambda x: x.fitness, reverse=True)

    champion = copy.deepcopy(population[0])
    history = []

    print("=" * 80)
    print(f"   In-Sample: {train_data.length:,} candles | Out-of-Sample: {val_data.length:,} candles")
    print("=" * 80)

    for gen in range(generations + 1):
        gen_start = time.time()
        best = population[0]
        mean_fit = np.mean([p.fitness for p in population])

        if best.fitness > champion.fitness:
            champion = copy.deepcopy(best)

        m = best.metrics
        print(f"  Gen {gen:02d}/{generations:02d} | Fit: {best.fitness:8.2f} (mean {mean_fit:7.2f}) | WR: {m['win_rate_pct']:5.1f}% | PF: {m['profit_factor']:5.2f} | Pips: {m['total_pips']:+8.1f} | Trades: {m['trades']:4d} | ({time.time() - gen_start:.2f}s)")

        history.append({
            "gen": gen,
            "best_fitness": best.fitness,
            "best_win_rate": m["win_rate_pct"],
            "best_pf": m["profit_factor"],
            "best_pips": m["total_pips"],
            "best_trades": m["trades"]
        })

        if gen == generations:
            break

        # Breed next generation
        new_pop = [copy.deepcopy(population[0]), copy.deepcopy(population[1])]  # Elitism = 2
        while len(new_pop) < pop_size:
            # Tournament selection
            s1 = random.sample(population, 3)
            s1.sort(key=lambda x: x.fitness, reverse=True)
            p1 = s1[0]

            s2 = random.sample(population, 3)
            s2.sort(key=lambda x: x.fitness, reverse=True)
            p2 = s2[0]

            if random.random() < 0.85:
                c1, c2 = p1.crossover(p2)
            else:
                c1, c2 = copy.deepcopy(p1), copy.deepcopy(p2)

            new_pop.append(c1.mutate(mutation_rate=0.15, mutation_scale=0.15))
            if len(new_pop) < pop_size:
                new_pop.append(c2.mutate(mutation_rate=0.15, mutation_scale=0.15))

        for ind in new_pop:
            ind.metrics = fast_backtest_unified(train_data, ind.genes)
            ind.fitness = float(ind.metrics["fitness"])
        new_pop.sort(key=lambda x: x.fitness, reverse=True)
        population = new_pop

    # Out of Sample Test
    oos_metrics = fast_backtest_unified(val_data, champion.genes)

    print("\n" + "=" * 80)
    print("🎯 BLIND OUT-OF-SAMPLE TEST: CHAMPION CHROMOSOME ON UNSEEN 30% SLICE")
    print("=" * 80)
    print(f"  In-Sample (Train)  : WR: {champion.metrics['win_rate_pct']}% | PF: {champion.metrics['profit_factor']} | Pips: {champion.metrics['total_pips']:+8.1f}p | Trades: {champion.metrics['trades']}")
    print(f"  Blind Out-of-Sample: WR: {oos_metrics['win_rate_pct']}% | PF: {oos_metrics['profit_factor']} | Pips: {oos_metrics['total_pips']:+8.1f}p | Trades: {oos_metrics['trades']}")
    print("=" * 80)

    print("\n" + "=" * 80)
    print("📋 EVOLVED CHAMPION PARAMETERS (M1 + UNIFIED M3 ARCHITECTURE)")
    print("=" * 80)
    for k, v in champion.genes.items():
        print(f"   • {k:<25}: {v}")

    # Save Results
    res_payload = {
        "architecture": "M1 + Unified M3 (M2 merged into M3)",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "champion_genes": champion.genes,
        "in_sample_metrics": champion.metrics,
        "out_of_sample_metrics": oos_metrics,
        "history": history
    }
    out_file = RESULTS_DIR / "eurusd_m15_unified_m1_m3_ga_experiment.json"
    with open(out_file, "w") as f:
        json.dump(res_payload, f, indent=2)
    print(f"\n💾 Saved research telemetry to: {out_file.relative_to(PROJECT_ROOT)}")

    # Step 6: 1-Year Production Simulation Breakdown
    print("\n" + "=" * 80)
    print("📊 1-YEAR MONTH-BY-MONTH BREAKDOWN (CHAMPION CONFIGURATION)")
    print("=" * 80)

    # Run on last 24,820 candles (~1 Year)
    data_1y = full_data.slice(full_data.length - 24820, full_data.length)
    m1y = fast_backtest_unified(data_1y, champion.genes)
    print(f"1-Year Total Trades: {m1y['trades']}")
    print(f"1-Year Win Rate:     {m1y['win_rate_pct']}%")
    print(f"1-Year Profit Factor: {m1y['profit_factor']}")
    print(f"1-Year Total Pips:   {m1y['total_pips']:+.1f}p")
    print(f"1-Year Max Drawdown: {m1y['max_dd_pips']}p ({m1y['max_dd_pct']}%)")
    print("=" * 80 + "\n")

    return res_payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pop-size", type=int, default=40)
    parser.add_argument("--generations", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_unified_ga_study(pop_size=args.pop_size, generations=args.generations, seed=args.seed)
