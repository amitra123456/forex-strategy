"""
Multi-Pair Unified M3 Development & Genetic Algorithm Optimizer (ANT_FOREX)
Trains the Unified Execution & Confluence Gate ($M_{2+3}$) and evolves the sweet-spot
parameters for high win rate on GBPUSD, USDJPY, AUDUSD, and EURGBP (M15 timeframe).
"""

import sys
import os
import json
import time
import random
import copy
import shutil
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

import joblib
from data.data_loader import load_candles
from data.db_manager import get_pair_parameters, save_pair_parameters
from models.hmm_detector import get_pair_model
from models.meta_model import build_meta_features
from data.triangular_features import build_triangular_features
from analysis.simulation_engine import compute_ml_probabilities, run_forex_simulation

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR = PROJECT_ROOT / "models"

GENE_BOUNDS = {
    "sl_atr_mult": {"min": 1.5, "max": 5.0, "type": float, "decimals": 2},
    "tp_atr_mult": {"min": 2.0, "max": 7.0, "type": float, "decimals": 2},
    "max_hold_bars": {"min": 8, "max": 32, "type": int},
    "long_thresh": {"min": 0.52, "max": 0.68, "type": float, "decimals": 3},
    "short_thresh": {"min": 0.32, "max": 0.48, "type": float, "decimals": 3},
    "unified_threshold": {"min": 0.40, "max": 0.65, "type": float, "decimals": 3},
    "breakeven_trigger_pips": {"min": 4.0, "max": 25.0, "type": float, "decimals": 1},
    "enable_breakeven": {"values": [True, False], "type": bool}
}


class PrecomputedPairData:
    def __init__(
        self,
        symbol: str,
        times: np.ndarray,
        opens: np.ndarray,
        highs: np.ndarray,
        lows: np.ndarray,
        closes: np.ndarray,
        atr: np.ndarray,
        p_m1: np.ndarray,
        p_u_long: np.ndarray,
        p_u_short: np.ndarray,
        is_chop: np.ndarray,
        pip_mult: float,
        spread_pips: float
    ):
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

    def slice(self, start_idx: int, end_idx: int) -> "PrecomputedPairData":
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
    breakeven_trigger_pips = float(genes.get("breakeven_trigger_pips", 8.0))

    pip_mult = data.pip_mult
    spread = data.spread_pips / pip_mult
    be_trigger = breakeven_trigger_pips / pip_mult
    be_buffer = (0.1 if "JPY" in data.symbol else 1.0) / pip_mult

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
        cur_atr = max(atrs[i], 3.0 if "JPY" not in data.symbol else 0.05)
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
            "total_pips": 0.0, "max_dd_pct": 100.0, "fitness": -999.0
        }

    pips_arr = np.array(pips_list)
    wins = np.sum(pips_arr > 0)
    win_rate = (wins / trades) * 100.0
    gross_win = np.sum(pips_arr[pips_arr > 0])
    gross_loss = np.abs(np.sum(pips_arr[pips_arr <= 0]))
    total_pips = float(np.sum(pips_arr))

    profit_factor = (gross_win / gross_loss) if gross_loss > 0 else (50.0 if gross_win > 0 else 0.0)

    # Drawdown
    cum_pips = np.cumsum(pips_arr)
    running_max = np.maximum.accumulate(cum_pips)
    dd_pips = running_max - cum_pips
    max_dd_pips = float(np.max(dd_pips)) if len(dd_pips) > 0 else 0.0
    scale_denom = 50.0 if "JPY" in data.symbol else 500.0
    max_dd_pct = (max_dd_pips / scale_denom) * 100.0
    dd_factor = max(0.01, 1.0 - (max_dd_pct / 100.0))

    # Multi-Objective High Win % Fitness
    target_min_trades = max(20, int(n * 0.001))
    volume_factor = min(1.0, trades / float(target_min_trades))
    pip_scale = 10.0 if "JPY" in data.symbol else 100.0
    pip_score = (max(0.0, total_pips) / pip_scale) ** 0.5
    win_score = (win_rate / 10.0) ** 2.2
    pf_capped = min(profit_factor, 40.0)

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
        mutant = Chromosome(mutated_genes)
        mutant.clamp()
        return mutant


def train_unified_m3_for_pair(symbol: str, oos_ratio: float = 0.30):
    norm_sym = symbol.replace("_", "").upper()
    pip_mult = 100.0 if "JPY" in norm_sym else 10000.0

    print(f"\n{'='*75}")
    print(f"🚀 [STEP 1/3] Developing Unified Model 3 Gate for {norm_sym} (M15)")
    print(f"{'='*75}")

    df = load_candles(norm_sym, "M15", date_range="All History")
    n_total = len(df)
    n_train = int(n_total * (1.0 - oos_ratio))

    print(f"Loading candles: {n_total:,} bars (In-Sample: {n_train:,} | Blind Holdout: {n_total - n_train:,})")

    p_m1 = compute_ml_probabilities(df, norm_sym, timeframe="M15")
    hmm = get_pair_model(norm_sym)
    regimes = hmm.predict(df) if hmm else None
    if hmm:
        chop_labels = [k for k, v in hmm.state_labels.items() if "chop" in str(v).lower()]
        is_chop = np.isin(regimes, chop_labels)
    else:
        is_chop = np.zeros(n_total, dtype=bool)

    meta_df, m2_cols = build_meta_features(df, norm_sym, p_m1, regimes)
    tri_df, m3_cols = build_triangular_features(df, symbol=norm_sym, timeframe="M15")
    unified_df = pd.concat([meta_df[m2_cols], tri_df], axis=1)

    close_arr = df["close"].values
    high_arr = df["high"].values
    low_arr = df["low"].values
    atr_series = ((df["high"] - df["low"]) * pip_mult).rolling(14).mean().fillna(10.0 if "JPY" not in norm_sym else 0.15).values

    # Extract training trades on IN-SAMPLE portion
    trade_indices = []
    trade_labels = []
    trade_directions = []

    for i in range(50, n_train - 25):
        prob = p_m1[i]
        if prob >= 0.55:
            direction = 1
        elif prob <= 0.45:
            direction = -1
        else:
            continue

        entry_price = close_arr[i]
        cur_atr = max(atr_series[i], 3.0 if "JPY" not in norm_sym else 0.05)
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

    print(f"Training Unified M3 Classifier on {len(y_train_cand):,} setups (Base WR: {np.mean(y_train_cand)*100:.1f}%)...")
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
    train_data = lgb.Dataset(X_train_cand[feature_cols], label=y_train_cand)
    unified_model = lgb.train(lgb_params, train_data, num_boost_round=250)

    # Backup existing M3 model if exists
    m3_out_path = MODEL_DIR / f"lgbm_model3_{norm_sym.lower()}_m15.joblib"
    legacy_path = MODEL_DIR / f"lgbm_model3_{norm_sym.lower()}_m15_legacy.joblib"
    if m3_out_path.exists() and not legacy_path.exists():
        shutil.copyfile(m3_out_path, legacy_path)

    # Save Unified M3 payload
    payload = {
        "model": unified_model,
        "feature_cols": feature_cols,
        "symbol": norm_sym,
        "timeframe": "M15",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "architecture": "Unified Execution & Confluence Gate (M2+M3)"
    }
    joblib.dump(payload, m3_out_path)
    print(f"✅ Saved Unified Model 3 to: {m3_out_path.name} ({len(feature_cols)} features)")

    # Precompute directional streams across the full dataset
    print(f"Precomputing directional streams for entire series...")
    X_full_long = unified_df.copy()
    X_full_long["trade_direction"] = 1
    p_u_long = unified_model.predict(X_full_long[feature_cols])

    X_full_short = unified_df.copy()
    X_full_short["trade_direction"] = -1
    p_u_short = unified_model.predict(X_full_short[feature_cols])

    spread = float(get_pair_parameters(norm_sym).get("spread_pips", 1.0))
    full_data = PrecomputedPairData(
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
        spread_pips=spread
    )
    return full_data, n_train


def run_pair_ga(symbol: str, pop_size: int = 40, generations: int = 25, seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)

    full_data, n_train = train_unified_m3_for_pair(symbol, oos_ratio=0.30)
    train_data = full_data.slice(0, n_train)
    val_data = full_data.slice(n_train, full_data.length)

    print(f"\n{'='*75}")
    print(f"🧬 [STEP 2/3] Evolutionary Parameter Search for {symbol} (M15)")
    print(f"   Objective: High Win % & Institutional Profit Factor")
    print(f"{'='*75}")

    population = [Chromosome.random() for _ in range(pop_size)]
    for ind in population:
        ind.metrics = fast_backtest_unified(train_data, ind.genes)
        ind.fitness = float(ind.metrics["fitness"])
    population.sort(key=lambda x: x.fitness, reverse=True)

    champion = copy.deepcopy(population[0])

    for gen in range(generations + 1):
        best = population[0]
        mean_fit = np.mean([p.fitness for p in population])
        if best.fitness > champion.fitness:
            champion = copy.deepcopy(best)

        m = best.metrics
        print(f"  Gen {gen:02d}/{generations:02d} | Fit: {best.fitness:8.2f} (mean {mean_fit:7.2f}) | WR: {m['win_rate_pct']:5.1f}% | PF: {m['profit_factor']:5.2f} | Pips: {m['total_pips']:+8.1f} | Trades: {m['trades']:4d}")

        if gen == generations:
            break

        new_pop = [copy.deepcopy(population[0]), copy.deepcopy(population[1])]
        while len(new_pop) < pop_size:
            s1 = random.sample(population, 3)
            s1.sort(key=lambda x: x.fitness, reverse=True)
            p1 = s1[0]

            s2 = random.sample(population, 3)
            s2.sort(key=lambda x: x.fitness, reverse=True)
            p2 = s2[0]

            c1, c2 = p1.crossover(p2, alpha=0.2) if random.random() < 0.85 else (copy.deepcopy(p1), copy.deepcopy(p2))
            new_pop.append(c1.mutate(mutation_rate=0.15, mutation_scale=0.15))
            if len(new_pop) < pop_size:
                new_pop.append(c2.mutate(mutation_rate=0.15, mutation_scale=0.15))

        for ind in new_pop:
            ind.metrics = fast_backtest_unified(train_data, ind.genes)
            ind.fitness = float(ind.metrics["fitness"])
        new_pop.sort(key=lambda x: x.fitness, reverse=True)
        population = new_pop

    oos_metrics = fast_backtest_unified(val_data, champion.genes)

    print(f"\n🎯 OUT-OF-SAMPLE VALIDATION ({symbol}):")
    print(f"   In-Sample (Train)  : WR: {champion.metrics['win_rate_pct']}% | PF: {champion.metrics['profit_factor']} | Pips: {champion.metrics['total_pips']:+8.1f}p | Trades: {champion.metrics['trades']}")
    print(f"   Blind Holdout (30%): WR: {oos_metrics['win_rate_pct']}% | PF: {oos_metrics['profit_factor']} | Pips: {oos_metrics['total_pips']:+8.1f}p | Trades: {oos_metrics['trades']}")

    # Apply to database
    print(f"\n{'='*75}")
    print(f"💾 [STEP 3/3] Synchronizing Champion to Live Database for {symbol}")
    print(f"{'='*75}")
    g = champion.genes
    current_params = get_pair_parameters(symbol)
    current_params["target_mode"] = "Dynamic ATR Multipliers"
    current_params["sl_atr_mult"] = float(g["sl_atr_mult"])
    current_params["tp_atr_mult"] = float(g["tp_atr_mult"])
    current_params["max_hold_bars"] = int(g["max_hold_bars"])
    current_params["long_thresh"] = float(g["long_thresh"])
    current_params["short_thresh"] = float(g["short_thresh"])
    current_params["use_meta_model"] = False
    current_params["use_model3"] = True
    current_params["model3_threshold"] = float(g["unified_threshold"])
    current_params["meta_threshold"] = float(g["unified_threshold"])
    current_params["enable_breakeven"] = bool(g["enable_breakeven"])
    current_params["breakeven_trigger_pips"] = float(g["breakeven_trigger_pips"])
    current_params["notes"] = f"M1 + Unified M3 Champion (IS WR: {champion.metrics['win_rate_pct']}%, OOS WR: {oos_metrics['win_rate_pct']}%)"

    saved = save_pair_parameters(symbol, current_params)
    print(f"✅ Saved parameters to SQLite database for {symbol}: {saved}")
    for k in ["sl_atr_mult", "tp_atr_mult", "max_hold_bars", "long_thresh", "short_thresh", "model3_threshold", "breakeven_trigger_pips", "enable_breakeven"]:
        print(f"   • {k:<25}: {current_params[k]}")

    # Run verification with simulation engine
    print(f"\nRunning 1-Year production simulation for {symbol}...")
    df_1y = load_candles(symbol, "M15", date_range="1 Year")
    _, _, m1y = run_forex_simulation(
        df=df_1y,
        symbol=symbol,
        target_mode=current_params["target_mode"],
        sl_atr_mult=current_params["sl_atr_mult"],
        tp_atr_mult=current_params["tp_atr_mult"],
        max_hold_bars=current_params["max_hold_bars"],
        long_thresh=current_params["long_thresh"],
        short_thresh=current_params["short_thresh"],
        use_meta_model=current_params["use_meta_model"],
        use_model3_gate=current_params["use_model3"],
        model3_threshold=current_params["model3_threshold"],
        enable_breakeven=current_params["enable_breakeven"],
        breakeven_trigger_pips=current_params["breakeven_trigger_pips"],
        timeframe="M15"
    )
    print(f"  ⭐ 1-Year Result: {m1y['trades']} Trades | {m1y['win_rate_pct']}% Win Rate | PF {m1y['profit_factor']} | {m1y['total_pips']:+.1f} Pips | DD {m1y['max_dd_pct']}%")

    out_file = RESULTS_DIR / f"{symbol.lower()}_m15_unified_m1_m3_ga_experiment.json"
    with open(out_file, "w") as f:
        json.dump({
            "symbol": symbol,
            "architecture": "M1 + Unified M3",
            "champion_genes": champion.genes,
            "in_sample": champion.metrics,
            "out_of_sample": oos_metrics,
            "one_year_verification": m1y
        }, f, indent=2)

    return {
        "symbol": symbol,
        "champion_genes": champion.genes,
        "is_metrics": champion.metrics,
        "oos_metrics": oos_metrics,
        "one_year": m1y
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", nargs="+", default=["GBPUSD", "USDJPY", "AUDUSD", "EURGBP"])
    parser.add_argument("--pop-size", type=int, default=40)
    parser.add_argument("--generations", type=int, default=25)
    args = parser.parse_args()

    all_results = {}
    print("\n" + "#" * 80)
    print(f"🌍 MULTI-PAIR UNIFIED M3 PIPELINE & GENETIC ALGORITHM SEARCH")
    print(f"   Target Pairs: {args.pairs}")
    print(f"   Timeframe: M15 | Pop Size: {args.pop_size} | Generations: {args.generations}")
    print("#" * 80)

    for p in args.pairs:
        res = run_pair_ga(p, pop_size=args.pop_size, generations=args.generations)
        all_results[p] = res

    print("\n" + "=" * 80)
    print("🏆 MULTI-PAIR UNIFIED M1+M3 OPTIMIZATION SUMMARY")
    print("=" * 80)
    print(f"{'Pair':<10} | {'SL (xATR)':<10} | {'TP (xATR)':<10} | {'Hold':<6} | {'Hurdles (L/S)':<15} | {'Gate Cutoff':<12} | {'1Y Win Rate':<12} | {'1Y PF':<8} | {'1Y Pips'}")
    print("-" * 105)
    for p, r in all_results.items():
        g = r["champion_genes"]
        y1 = r["one_year"]
        print(f"{p:<10} | {g['sl_atr_mult']:<10.2f} | {g['tp_atr_mult']:<10.2f} | {g['max_hold_bars']:<6d} | {g['long_thresh']:.3f} / {g['short_thresh']:.3f}   | {g['unified_threshold']:<12.3f} | {y1['win_rate_pct']:<11.1f}% | {y1['profit_factor']:<8.2f} | {y1['total_pips']:+.1f}p")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
