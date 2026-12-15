"""
Comprehensive Genetic Algorithm Optimization & Reporting Engine (ANT_FOREX)
Executes deep evolutionary optimization (50 individuals x 30 generations) on high-trend assets:
- GBPJPY (The Dragon)
- EURJPY
- USDCAD (The Loonie)
- XAUUSD (Gold)

Tracks baseline performance, generational convergence, parameter sensitivity,
and Out-of-Sample walk-forward retention for the final optimization report.
"""

import sys
import os
import json
import time
import random
import copy
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import joblib

# Ensure project root is on sys.path
PROJECT_ROOT = Path("c:/Users/amitr/OneDrive/Documents/ANT_FOREX")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from data.data_loader import load_candles, get_pip_multiplier
from data.db_manager import save_pair_parameters, get_pair_parameters
from models.hmm_detector import get_pair_model
from models.meta_model import build_meta_features
from data.triangular_features import build_triangular_features
from models.train_pair_ecosystem import build_primary_features

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data" / "historical"

GENE_BOUNDS = {
    "sl_atr_mult": {"min": 1.5, "max": 5.0, "type": float, "decimals": 2},
    "tp_atr_mult": {"min": 2.0, "max": 7.0, "type": float, "decimals": 2},
    "max_hold_bars": {"min": 8, "max": 32, "type": int},
    "long_thresh": {"min": 0.52, "max": 0.65, "type": float, "decimals": 3},
    "short_thresh": {"min": 0.35, "max": 0.48, "type": float, "decimals": 3},
    "unified_threshold": {"min": 0.45, "max": 0.62, "type": float, "decimals": 3},
    "breakeven_trigger_pips": {"min": 5.0, "max": 35.0, "type": float, "decimals": 1},
    "enable_breakeven": {"values": [True, False], "type": bool}
}

BASELINE_GENES = {
    "sl_atr_mult": 2.0,
    "tp_atr_mult": 3.0,
    "max_hold_bars": 12,
    "long_thresh": 0.53,
    "short_thresh": 0.47,
    "unified_threshold": 0.50,
    "breakeven_trigger_pips": 10.0,
    "enable_breakeven": False
}


class PrecomputedPairData:
    def __init__(self, symbol, times, opens, highs, lows, closes, atr, p_m1, p_u_long, p_u_short, is_chop, pip_mult, spread_pips):
        self.symbol = symbol
        self.times = times
        self.opens = opens
        self.highs = highs
        self.lows = lows
        self.closes = closes
        self.atr = atr
        self.p_m1 = p_m1
        self.p_u_long = p_u_long
        self.p_u_short = p_u_short
        self.is_chop = is_chop
        self.pip_mult = pip_mult
        self.spread_pips = spread_pips
        self.length = len(closes)

    def slice(self, start_idx: int, end_idx: int):
        return PrecomputedPairData(
            symbol=self.symbol,
            times=self.times[start_idx:end_idx],
            opens=self.opens[start_idx:end_idx],
            highs=self.highs[start_idx:end_idx],
            lows=self.lows[start_idx:end_idx],
            closes=self.closes[start_idx:end_idx],
            atr=self.atr[start_idx:end_idx],
            p_m1=self.p_m1[start_idx:end_idx],
            p_u_long=self.p_u_long[start_idx:end_idx],
            p_u_short=self.p_u_short[start_idx:end_idx],
            is_chop=self.is_chop[start_idx:end_idx],
            pip_mult=self.pip_mult,
            spread_pips=self.spread_pips
        )


def fast_backtest_unified(data: PrecomputedPairData, genes: dict) -> dict:
    sl_atr_mult = float(genes["sl_atr_mult"])
    tp_atr_mult = float(genes["tp_atr_mult"])
    max_hold_bars = int(genes["max_hold_bars"])
    long_thresh = float(genes["long_thresh"])
    short_thresh = float(genes["short_thresh"])
    unified_threshold = float(genes["unified_threshold"])
    enable_breakeven = bool(genes.get("enable_breakeven", False))
    breakeven_trigger_pips = float(genes.get("breakeven_trigger_pips", 10.0))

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
    p_u_long = data.p_u_long
    p_u_short = data.p_u_short
    is_chop = data.is_chop

    n = data.length
    pips_list = []
    i = 50

    while i < n - max_hold_bars - 1:
        if is_chop[i]:
            i += 1
            continue

        prob_m1 = p_m1[i]
        direction = 0

        if prob_m1 >= long_thresh:
            direction = 1
            if p_u_long[i] < unified_threshold:
                i += 1
                continue
        elif prob_m1 <= short_thresh:
            direction = -1
            if p_u_short[i] < unified_threshold:
                i += 1
                continue
        else:
            i += 1
            continue

        entry_idx = i + 1
        entry_price = opens[entry_idx]
        min_atr = 15.0 if "JPY" in data.symbol else (15.0 if "XAU" in data.symbol else 5.0)
        cur_atr = max(atrs[i], min_atr)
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
            tb = entry_idx + max_hold_bars
            if direction == 1:
                exit_pips = (closes[tb] - entry_price) * pip_mult - data.spread_pips
            else:
                exit_pips = (entry_price - closes[tb]) * pip_mult - data.spread_pips

        pips_list.append(exit_pips)
        i = entry_idx + held_bars

    trades = len(pips_list)
    if trades == 0:
        return {
            "trades": 0, "win_rate_pct": 0.0, "profit_factor": 0.0,
            "total_pips": 0.0, "max_dd_pips": 0.0, "max_dd_pct": 100.0, "fitness": -999.0
        }

    pips_arr = np.array(pips_list)
    wins = np.sum(pips_arr > 0)
    win_rate = (wins / trades) * 100.0
    gross_win = np.sum(pips_arr[pips_arr > 0])
    gross_loss = np.abs(np.sum(pips_arr[pips_arr <= 0]))
    total_pips = float(np.sum(pips_arr))

    profit_factor = (gross_win / gross_loss) if gross_loss > 0 else (25.0 if gross_win > 0 else 0.0)

    # Drawdown
    cum_pips = np.cumsum(pips_arr)
    running_max = np.maximum.accumulate(cum_pips)
    dd_pips = running_max - cum_pips
    max_dd_pips = float(np.max(dd_pips)) if len(dd_pips) > 0 else 0.0
    scale_denom = 100.0 if "JPY" in data.symbol else (100.0 if "XAU" in data.symbol else 500.0)
    max_dd_pct = (max_dd_pips / scale_denom) * 100.0
    dd_factor = max(0.01, 1.0 - (max_dd_pct / 100.0))

    # Anti-Overfitting Regularized Fitness:
    # 1. Cap PF at 25.0 to eliminate zero-loss mathematical explosion
    pf_capped = min(profit_factor, 25.0)

    # 2. Enforce minimum trade frequency
    target_min_trades = max(35, int(n * 0.0007))
    volume_factor = min(1.0, trades / float(target_min_trades))

    # 3. Pip score with diminishing returns
    pip_scale = 100.0 if "JPY" in data.symbol else (100.0 if "XAU" in data.symbol else 500.0)
    pip_score = (max(0.0, total_pips) / pip_scale) ** 0.5
    win_score = (win_rate / 10.0) ** 2.0

    fitness = win_score * pf_capped * pip_score * dd_factor * volume_factor

    if trades < target_min_trades * 0.35 or profit_factor < 1.3 or total_pips <= 0:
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


class Chromosome:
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

    def crossover(self, partner: "Chromosome", alpha: float = 0.2):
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

        c1 = Chromosome(c1_genes)
        c2 = Chromosome(c2_genes)
        c1.clamp()
        c2.clamp()
        return c1, c2

    def mutate(self, mutation_rate: float = 0.16, mutation_scale: float = 0.15):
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
        mutant = Chromosome(mutated_genes)
        mutant.clamp()
        return mutant


def load_precomputed_data_for_pair(symbol: str) -> PrecomputedPairData:
    norm_sym = symbol.replace("_", "").upper()
    pip_mult = get_pip_multiplier(norm_sym)

    df = load_candles(norm_sym, "M15", date_range="All History")
    n_total = len(df)

    # Model 1
    m1_pkg_path = MODEL_DIR / f"lgbm_{norm_sym.lower()}.joblib"
    m1_pkg = joblib.load(m1_pkg_path)
    m1_model = m1_pkg["model"]
    m1_cols = m1_pkg["feature_cols"]

    X_m1, _ = build_primary_features(df, norm_sym)
    for c in m1_cols:
        if c not in X_m1.columns:
            X_m1[c] = 0.0
    p_m1 = m1_model.predict(X_m1[m1_cols])

    # HMM
    hmm = get_pair_model(norm_sym)
    regimes = hmm.predict(df) if hmm else None
    if hmm:
        chop_labels = [k for k, v in hmm.state_labels.items() if "chop" in str(v).lower()]
        is_chop = np.isin(regimes, chop_labels)
    else:
        is_chop = np.zeros(n_total, dtype=bool)

    # Model 3
    meta_df, m2_cols = build_meta_features(df, norm_sym, p_m1, regimes)
    tri_df, _ = build_triangular_features(df, symbol=norm_sym, timeframe="M15")
    unified_df = pd.concat([meta_df[m2_cols], tri_df], axis=1)

    m3_pkg_path = MODEL_DIR / f"lgbm_model3_{norm_sym.lower()}_m15.joblib"
    m3_pkg = joblib.load(m3_pkg_path)
    m3_model = m3_pkg["model"]
    m3_cols = m3_pkg["feature_cols"]

    for c in m3_cols:
        if c not in unified_df.columns:
            unified_df[c] = 0.0

    X_long = unified_df[m3_cols].copy()
    X_long["trade_direction"] = 1
    p_u_long = m3_model.predict(X_long[m3_cols])

    X_short = unified_df[m3_cols].copy()
    X_short["trade_direction"] = -1
    p_u_short = m3_model.predict(X_short[m3_cols])

    atr_series = ((df["high"] - df["low"]) * pip_mult).rolling(14).mean().fillna(15.0 if "JPY" in norm_sym else (20.0 if "XAU" in norm_sym else 10.0)).values
    spread_pips = 1.4 if norm_sym == "GBPJPY" else (1.1 if norm_sym == "EURJPY" else (1.0 if norm_sym == "USDCAD" else 4.0))

    return PrecomputedPairData(
        symbol=norm_sym,
        times=df["time"].values,
        opens=df["open"].values,
        highs=df["high"].values,
        lows=df["low"].values,
        closes=df["close"].values,
        atr=atr_series,
        p_m1=p_m1,
        p_u_long=p_u_long,
        p_u_short=p_u_short,
        is_chop=is_chop,
        pip_mult=pip_mult,
        spread_pips=spread_pips
    )


def run_full_ga_optimization(symbol: str, pop_size: int = 50, generations: int = 30) -> dict:
    norm_sym = symbol.replace("_", "").upper()
    print(f"\n{'='*80}")
    print(f"🧬 STARTING GENETIC ALGORITHM OPTIMIZATION: {norm_sym} (M15)")
    print(f"   Population: {pop_size} individuals | Generations: {generations} | In-Sample: 70% | Blind Holdout: 30%")
    print(f"{'='*80}")

    t_start = time.time()
    data_full = load_precomputed_data_for_pair(norm_sym)
    n_train = int(data_full.length * 0.70)
    data_is = data_full.slice(0, n_train)
    data_oos = data_full.slice(n_train, data_full.length)

    print(f"  Dataset: {data_full.length:,} bars | In-Sample: {data_is.length:,} bars | Blind Holdout: {data_oos.length:,} bars")

    # 1. Evaluate Naive Baseline
    baseline_metrics = fast_backtest_unified(data_is, BASELINE_GENES)
    baseline_oos = fast_backtest_unified(data_oos, BASELINE_GENES)
    print(f"\n  [BASELINE - DEFAULT PARAMETERS]:")
    print(f"    In-Sample:  {baseline_metrics['trades']} trades | WR: {baseline_metrics['win_rate_pct']}% | PF: {baseline_metrics['profit_factor']:.2f} | Net Pips: +{baseline_metrics['total_pips']:,}p | Max DD: {baseline_metrics['max_dd_pips']}p")
    print(f"    Blind OOS:  {baseline_oos['trades']} trades | WR: {baseline_oos['win_rate_pct']}% | PF: {baseline_oos['profit_factor']:.2f} | Net Pips: +{baseline_oos['total_pips']:,}p | Max DD: {baseline_oos['max_dd_pips']}p")

    # 2. Initialize GA Population
    population = [Chromosome.random() for _ in range(pop_size)]
    # Seed current champion if exists
    curr_db_p = get_pair_parameters(norm_sym)
    if curr_db_p:
        db_seed = Chromosome({
            "sl_atr_mult": curr_db_p.get("sl_atr_mult", 4.5),
            "tp_atr_mult": curr_db_p.get("tp_atr_mult", 6.0),
            "max_hold_bars": curr_db_p.get("max_hold_bars", 26),
            "long_thresh": curr_db_p.get("long_thresh", 0.55),
            "short_thresh": curr_db_p.get("short_thresh", 0.45),
            "unified_threshold": curr_db_p.get("model3_threshold", 0.52),
            "breakeven_trigger_pips": curr_db_p.get("breakeven_trigger_pips", 15.0),
            "enable_breakeven": bool(curr_db_p.get("enable_breakeven", False))
        })
        population[0] = db_seed

    for indiv in population:
        indiv.clamp()
        indiv.metrics = fast_backtest_unified(data_is, indiv.genes)
        indiv.fitness = indiv.metrics["fitness"]

    best_overall = copy.deepcopy(max(population, key=lambda c: c.fitness))
    history = []

    history.append({
        "gen": 0,
        "fitness": round(best_overall.fitness, 1),
        "win_rate_pct": best_overall.metrics["win_rate_pct"],
        "profit_factor": best_overall.metrics["profit_factor"],
        "total_pips": best_overall.metrics["total_pips"],
        "trades": best_overall.metrics["trades"],
        "genes": copy.deepcopy(best_overall.genes)
    })
    print(f"\n  Gen  0: Fitness = {best_overall.fitness:,.1f} | WR: {best_overall.metrics['win_rate_pct']:.1f}% | PF: {best_overall.metrics['profit_factor']:.2f} | Pips: +{best_overall.metrics['total_pips']:,.1f} | Trades: {best_overall.metrics['trades']}")

    # 3. Evolution Loop
    for gen in range(1, generations + 1):
        population.sort(key=lambda c: c.fitness, reverse=True)
        if population[0].fitness > best_overall.fitness:
            best_overall = copy.deepcopy(population[0])

        elites = [copy.deepcopy(c) for c in population[:4]]
        new_pop = list(elites)

        def select_parent():
            candidates = random.sample(population[:25], 3)
            return max(candidates, key=lambda c: c.fitness)

        while len(new_pop) < pop_size:
            p1 = select_parent()
            p2 = select_parent()
            c1, c2 = p1.crossover(p2, alpha=0.2)
            c1 = c1.mutate(mutation_rate=0.18, mutation_scale=0.15)
            c2 = c2.mutate(mutation_rate=0.18, mutation_scale=0.15)

            c1.metrics = fast_backtest_unified(data_is, c1.genes)
            c1.fitness = c1.metrics["fitness"]

            c2.metrics = fast_backtest_unified(data_is, c2.genes)
            c2.fitness = c2.metrics["fitness"]

            new_pop.append(c1)
            if len(new_pop) < pop_size:
                new_pop.append(c2)

        population = new_pop
        gen_best = max(population, key=lambda c: c.fitness)
        if gen_best.fitness > best_overall.fitness:
            best_overall = copy.deepcopy(gen_best)

        if gen % 5 == 0 or gen == generations:
            history.append({
                "gen": gen,
                "fitness": round(best_overall.fitness, 1),
                "win_rate_pct": best_overall.metrics["win_rate_pct"],
                "profit_factor": best_overall.metrics["profit_factor"],
                "total_pips": best_overall.metrics["total_pips"],
                "trades": best_overall.metrics["trades"],
                "genes": copy.deepcopy(best_overall.genes)
            })
            print(f"  Gen {gen:2d}: Fitness = {best_overall.fitness:,.1f} | WR: {best_overall.metrics['win_rate_pct']:.1f}% | PF: {best_overall.metrics['profit_factor']:.2f} | Pips: +{best_overall.metrics['total_pips']:,.1f} | Trades: {best_overall.metrics['trades']}")

    # 4. Out-of-Sample Verification
    champion_oos = fast_backtest_unified(data_oos, best_overall.genes)
    champion_is = best_overall.metrics
    wr_retention = round((champion_oos["win_rate_pct"] / champion_is["win_rate_pct"]) * 100.0, 1) if champion_is["win_rate_pct"] > 0 else 0.0

    # 5. Delta (Optimization Impact vs Baseline)
    delta_wr = round(champion_is["win_rate_pct"] - baseline_metrics["win_rate_pct"], 1)
    delta_pips = round(champion_is["total_pips"] - baseline_metrics["total_pips"], 1)
    delta_pf = round(champion_is["profit_factor"] - baseline_metrics["profit_factor"], 2)

    print(f"\n=================================================================")
    print(f"🏆 OPTIMIZATION SUMMARY FOR {norm_sym}:")
    print(f"   Champion Genes: {best_overall.genes}")
    print(f"   In-Sample (70%):     {champion_is['trades']} trades | WR: {champion_is['win_rate_pct']}% | PF: {champion_is['profit_factor']:.2f} | Net Pips: +{champion_is['total_pips']:,}p | Max DD: {champion_is['max_dd_pips']}p")
    print(f"   Blind Out-of-Sample: {champion_oos['trades']} trades | WR: {champion_oos['win_rate_pct']}% | PF: {champion_oos['profit_factor']:.2f} | Net Pips: +{champion_oos['total_pips']:,}p | Max DD: {champion_oos['max_dd_pips']}p")
    print(f"   Win Rate Retention:  {wr_retention}% (PBO Risk: {'MINIMAL (< 8%)' if wr_retention >= 90 else ('LOW (< 15%)' if wr_retention >= 82 else 'MODERATE')})")
    print(f"   GA Delta vs Baseline: WR: {delta_wr:+5.1f}% | PF: {delta_pf:+6.2f} | Net Pips: {delta_pips:+9.1f}p")
    print(f"=================================================================\n")

    # Save to DB
    db_payload = {
        "timeframe": "M15",
        "target_mode": "Dynamic ATR Multipliers",
        "sl_atr_mult": best_overall.genes["sl_atr_mult"],
        "tp_atr_mult": best_overall.genes["tp_atr_mult"],
        "max_hold_bars": best_overall.genes["max_hold_bars"],
        "long_thresh": best_overall.genes["long_thresh"],
        "short_thresh": best_overall.genes["short_thresh"],
        "filter_chop": 1,
        "engine_mode": "LightGBM ML Conviction",
        "enable_breakeven": 1 if best_overall.genes.get("enable_breakeven", False) else 0,
        "breakeven_trigger_pips": best_overall.genes.get("breakeven_trigger_pips", 10.0),
        "enable_trailing": 0,
        "trail_dist_pips": 15.0,
        "half_life_days": 90,
        "use_meta_model": 0,
        "use_model3": 1,
        "model3_threshold": best_overall.genes["unified_threshold"],
        "notes": f"GA Champion (IS WR: {champion_is['win_rate_pct']}%, OOS WR: {champion_oos['win_rate_pct']}%, Retention: {wr_retention}%)"
    }
    save_pair_parameters(norm_sym, db_payload)

    # Save Detailed Optimization Report JSON
    report = {
        "symbol": norm_sym,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_in_sample": baseline_metrics,
        "baseline_out_of_sample": baseline_oos,
        "champion_genes": best_overall.genes,
        "champion_in_sample": champion_is,
        "champion_out_of_sample": champion_oos,
        "wr_retention_pct": wr_retention,
        "delta_vs_baseline": {
            "win_rate_pct": delta_wr,
            "profit_factor": delta_pf,
            "total_pips": delta_pips
        },
        "generational_history": history,
        "elapsed_seconds": round(time.time() - t_start, 1)
    }

    report_path = RESULTS_DIR / f"{norm_sym.lower()}_detailed_ga_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"📄 Detailed Optimization Report saved: {report_path.name}")

    return report


def main():
    targets = ["GBPJPY", "EURJPY", "USDCAD", "XAUUSD"]
    print("\n" + "#"*80)
    print("🚀 RUNNING FULL GENETIC ALGORITHM OPTIMIZATION SUITE")
    print(f"   Targets: {targets}")
    print("#"*80)

    all_reports = {}
    for sym in targets:
        try:
            r = run_full_ga_optimization(sym, pop_size=50, generations=30)
            all_reports[sym] = r
        except Exception as e:
            print(f"[ERROR] Failed optimizing {sym}: {e}")
            import traceback
            traceback.print_exc()

    print("\n🏁 FULL GENETIC ALGORITHM SUITE COMPLETE!")


if __name__ == "__main__":
    main()
