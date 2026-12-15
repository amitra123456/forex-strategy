"""
Genetic Algorithm Engine (ANT_FOREX Research)
Manages population evolution, tournament selection, elitism preservation,
and In-Sample vs. Out-of-Sample validation tracking.
"""

import sys
import time
import copy
import random
from typing import List, Dict, Any, Tuple, Optional, Callable
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from research.genetic_algorithm.chromosome import Chromosome
from research.genetic_algorithm.evaluator import PrecomputedData, fast_backtest


class GeneticOptimizer:
    """Evolutionary parameter search engine for multi-model Forex trading systems."""

    def __init__(
        self,
        train_data: PrecomputedData,
        val_data: Optional[PrecomputedData] = None,
        pop_size: int = 30,
        generations: int = 20,
        crossover_rate: float = 0.85,
        mutation_rate: float = 0.15,
        mutation_scale: float = 0.15,
        elitism_count: int = 2,
        tournament_size: int = 3,
        fitness_mode: str = "balanced",
        random_seed: Optional[int] = 42
    ):
        self.train_data = train_data
        self.val_data = val_data
        self.pop_size = pop_size
        self.generations = generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.mutation_scale = mutation_scale
        self.elitism_count = elitism_count
        self.tournament_size = tournament_size
        self.fitness_mode = fitness_mode

        if random_seed is not None:
            random.seed(random_seed)
            np.random.seed(random_seed)

        self.population: List[Chromosome] = []
        self.champion: Optional[Chromosome] = None
        self.history: List[Dict[str, Any]] = []

    def _evaluate_individual(self, ind: Chromosome, data: PrecomputedData):
        res = fast_backtest(data, ind.genes, fitness_mode=self.fitness_mode)
        ind.fitness = float(res["fitness"])
        ind.metrics = res

    def _evaluate_population(self, population: List[Chromosome], data: PrecomputedData):
        for ind in population:
            self._evaluate_individual(ind, data)
        # Sort descending by fitness
        population.sort(key=lambda x: x.fitness, reverse=True)

    def _tournament_select(self, population: List[Chromosome]) -> Chromosome:
        sample = random.sample(population, self.tournament_size)
        sample.sort(key=lambda x: x.fitness, reverse=True)
        return sample[0]

    def evolve(self, callback: Optional[Callable[[Dict[str, Any]], None]] = None) -> Tuple[Chromosome, pd.DataFrame, Dict[str, Any]]:
        """
        Executes the full evolutionary cycle.
        Returns:
            - Champion chromosome
            - Evolutionary history DataFrame
            - Out-of-Sample validation metrics
        """
        start_time = time.time()
        print(f"\n{'='*80}")
        val_bars = self.val_data.length if self.val_data else 0
        print(f"   In-Sample Bars: {self.train_data.length:,} | Out-of-Sample Bars: {val_bars:,}")
        print(f"{'='*80}")

        # 1. Generation 0 (Random Initialization)
        self.population = [Chromosome.random() for _ in range(self.pop_size)]
        self._evaluate_population(self.population, self.train_data)
        self.champion = copy.deepcopy(self.population[0])

        gen0_stats = self._record_generation_stats(0, time.time() - start_time)
        self._print_generation_summary(0, gen0_stats)
        if callback:
            callback(gen0_stats)

        # 2. Generational Evolution Loop
        for gen in range(1, self.generations + 1):
            gen_start = time.time()
            next_generation: List[Chromosome] = []

            # Elitism: Preserve the top performers unchanged
            for e_idx in range(self.elitism_count):
                next_generation.append(copy.deepcopy(self.population[e_idx]))

            # Breed offspring to fill the remainder of the population
            while len(next_generation) < self.pop_size:
                p1 = self._tournament_select(self.population)
                p2 = self._tournament_select(self.population)

                if random.random() < self.crossover_rate:
                    c1, c2 = p1.crossover(p2, alpha=0.2)
                else:
                    c1, c2 = copy.deepcopy(p1), copy.deepcopy(p2)

                c1 = c1.mutate(self.mutation_rate, self.mutation_scale)
                c2 = c2.mutate(self.mutation_rate, self.mutation_scale)

                next_generation.append(c1)
                if len(next_generation) < self.pop_size:
                    next_generation.append(c2)

            # Evaluate new generation on In-Sample data
            self._evaluate_population(next_generation, self.train_data)
            self.population = next_generation

            # Update all-time champion
            if self.population[0].fitness > self.champion.fitness:
                self.champion = copy.deepcopy(self.population[0])

            gen_stats = self._record_generation_stats(gen, time.time() - gen_start)
            self._print_generation_summary(gen, gen_stats)
            if callback:
                callback(gen_stats)

        total_elapsed = time.time() - start_time
        history_df = pd.DataFrame(self.history)

        # 3. Blind Out-of-Sample Validation on the Champion
        oos_results = {}
        if self.val_data:
            print(f"\n{'='*80}")
            print(f"🎯 [BLIND OUT-OF-SAMPLE TEST] Evaluating Champion Chromosome on Unseen 30% Slice")
            print(f"{'='*80}")
            oos_results = fast_backtest(self.val_data, self.champion.genes, fitness_mode=self.fitness_mode)
            print(f"  In-Sample Champion:  Fitness: {self.champion.fitness:.2f} | WR: {self.champion.metrics['win_rate_pct']:.1f}% | PF: {self.champion.metrics['profit_factor']:.2f} | Pips: {self.champion.metrics['total_pips']:+.1f} | Trades: {self.champion.metrics['trades']}")
            print(f"  Blind Out-of-Sample: Fitness: {oos_results['fitness']:.2f} | WR: {oos_results['win_rate_pct']:.1f}% | PF: {oos_results['profit_factor']:.2f} | Pips: {oos_results['total_pips']:+.1f} | Trades: {oos_results['trades']}")
            print(f"{'='*80}")

        print(f"🏁 [COMPLETE] Evolutionary search concluded in {total_elapsed:.2f}s\n")
        return self.champion, history_df, oos_results

    def _record_generation_stats(self, gen: int, gen_duration: float) -> Dict[str, Any]:
        fits = [ind.fitness for ind in self.population]
        top = self.population[0]
        stats = {
            "generation": gen,
            "best_fitness": round(float(top.fitness), 3),
            "mean_fitness": round(float(np.mean(fits)), 3),
            "best_win_rate": top.metrics.get("win_rate_pct", 0.0),
            "best_profit_factor": top.metrics.get("profit_factor", 0.0),
            "best_pips": top.metrics.get("total_pips", 0.0),
            "best_trades": top.metrics.get("trades", 0),
            "best_max_dd_pct": top.metrics.get("max_dd_pct", 0.0),
            "duration_s": round(gen_duration, 3)
        }
        self.history.append(stats)
        return stats

    def _print_generation_summary(self, gen: int, s: Dict[str, Any]):
        gen_str = f"Gen {gen:02d}/{self.generations:02d}"
        fit_str = f"Fit: {s['best_fitness']:6.2f} (mean {s['mean_fitness']:6.2f})"
        wr_str = f"WR: {s['best_win_rate']:5.1f}%"
        pf_str = f"PF: {s['best_profit_factor']:5.2f}"
        pips_str = f"Pips: {s['best_pips']:+8.1f}"
        trades_str = f"Trades: {s['best_trades']:4d}"
        time_str = f"({s['duration_s']:.2f}s)"
        print(f"  {gen_str} | {fit_str} | {wr_str} | {pf_str} | {pips_str} | {trades_str} | {time_str}")
