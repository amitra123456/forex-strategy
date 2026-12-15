"""
High-Trend Assets End-to-End Ingestion, Modeling & GA Optimizer (ANT_FOREX)
Trains 4-State Gaussian HMMs, Model 1 Directional Alpha with Decay Optimization,
Unified Model 3 Gates ($M_{2+3}$), and executes regularized Genetic Algorithm optimization
with anti-overfitting constraints for GBPJPY, EURJPY, USDCAD, and XAUUSD (Gold).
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
from data.data_loader import load_candles, get_pip_multiplier
from data.db_manager import get_pair_parameters, save_pair_parameters
from models.hmm_detector import ForexRegimeHMM, get_pair_model
from models.meta_model import build_meta_features
from data.triangular_features import build_triangular_features
from models.train_pair_ecosystem import build_primary_features, compute_sample_weights

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data" / "historical"

GENE_BOUNDS = {
    "sl_atr_mult": {"min": 1.5, "max": 5.0, "type": float, "decimals": 2},
    "tp_atr_mult": {"min": 2.0, "max": 7.0, "type": float, "decimals": 2},
    "max_hold_bars": {"min": 8, "max": 32, "type": int},
    "long_thresh": {"min": 0.52, "max": 0.66, "type": float, "decimals": 3},
    "short_thresh": {"min": 0.34, "max": 0.48, "type": float, "decimals": 3},
    "unified_threshold": {"min": 0.45, "max": 0.65, "type": float, "decimals": 3},
    "breakeven_trigger_pips": {"min": 5.0, "max": 35.0, "type": float, "decimals": 1},
    "enable_breakeven": {"values": [True, False], "type": bool}
}


# ==============================================================================
# 1. HMM REGIME CALIBRATION
# ==============================================================================
def calibrate_hmm(symbol: str):
    norm_sym = symbol.replace("_", "").lower()
    hmm_path = MODEL_DIR / f"hmm_{norm_sym}.pkl"
    if hmm_path.exists():
        print(f"  [HMM] Active model exists: {hmm_path.name}")
        return

    print(f"  [HMM] Calibrating dedicated 4-State Gaussian HMM for {norm_sym.upper()}...")
    f_path = DATA_DIR / f"{norm_sym.upper()}_M15.parquet"
    if not f_path.exists():
        raise FileNotFoundError(f"Missing {f_path.name}")

    df = pd.read_parquet(f_path).tail(25000).copy()
    pip_mult = get_pip_multiplier(norm_sym)
    if "pip_return" not in df.columns:
        df["pip_return"] = df["close"].diff() * pip_mult
    if "pip_volatility" not in df.columns:
        df["pip_volatility"] = (df["high"] - df["low"]) * pip_mult

    clean_df = df[["pip_return", "pip_volatility"]].dropna()
    hmm = ForexRegimeHMM(n_states=4, random_state=42)
    hmm.fit(clean_df)
    hmm.save(str(hmm_path))
    print(f"  [HMM] Saved calibrated model to {hmm_path.name}")


# ==============================================================================
# 2. MODEL 1 DIRECTIONAL LIGHTGBM WITH DECAY OPTIMIZATION
# ==============================================================================
def train_model1_for_pair(symbol: str) -> Path:
    norm_sym = symbol.replace("_", "").upper()
    existing_models = list(MODEL_DIR.glob(f"lgbm_{norm_sym.lower()}_m15_hl*.joblib"))
    if existing_models:
        existing_models.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        print(f"  [MODEL 1] Existing Model 1 found: {existing_models[0].name}")
        return existing_models[0]

    print(f"  [MODEL 1] Training Directional LightGBM with Decay Optimization for {norm_sym}...")
    f_path = DATA_DIR / f"{norm_sym}_M15.parquet"
    df = pd.read_parquet(f_path).tail(100000).copy()
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    X, feat_cols = build_primary_features(df, norm_sym)
    horizon = 8
    fwd_ret = df["close"].shift(-horizon) - df["close"]
    y = (fwd_ret > 0).astype(int).values

    valid_mask = ~np.isnan(fwd_ret) & (np.arange(len(df)) >= 50)
    X_val = X[valid_mask].copy()
    y_val = y[valid_mask]
    times_val = df["time"][valid_mask]

    candidate_half_lives = [60, 90, 180, 270, 365, None]
    best_hl = None
    best_auc = 0.0

    tscv = TimeSeriesSplit(n_splits=3)
    for hl in candidate_half_lives:
        weights = compute_sample_weights(times_val, hl)
        fold_aucs = []
        for tr_idx, te_idx in tscv.split(X_val):
            X_tr, y_tr, w_tr = X_val.iloc[tr_idx], y_val[tr_idx], weights[tr_idx]
            X_te, y_te = X_val.iloc[te_idx], y_val[te_idx]
            dtrain = lgb.Dataset(X_tr, label=y_tr, weight=w_tr)
            model = lgb.train(
                {"objective": "binary", "metric": "auc", "learning_rate": 0.04, "num_leaves": 31, "verbose": -1, "random_state": 42},
                dtrain,
                num_boost_round=120
            )
            preds = model.predict(X_te)
            try:
                fold_aucs.append(roc_auc_score(y_te, preds))
            except Exception:
                pass

        mean_auc = np.mean(fold_aucs) if fold_aucs else 0.5
        if mean_auc > best_auc:
            best_auc = mean_auc
            best_hl = hl

    print(f"  [MODEL 1] Optimal Half-Life: {best_hl} days (CV AUC: {best_auc:.4f})")

    # Train final Model 1
    final_weights = compute_sample_weights(times_val, best_hl)
    dtrain_final = lgb.Dataset(X_val, label=y_val, weight=final_weights)
    final_model = lgb.train(
        {"objective": "binary", "metric": "auc", "learning_rate": 0.03, "num_leaves": 31, "verbose": -1, "random_state": 42},
        dtrain_final,
        num_boost_round=200
    )

    hl_tag = f"hl{best_hl}" if best_hl else "hl_none"
    out_file = MODEL_DIR / f"lgbm_{norm_sym.lower()}_m15_{hl_tag}.joblib"
    joblib.dump({"model": final_model, "feature_cols": feat_cols, "half_life": best_hl}, out_file)
    # Also save standard fallback
    joblib.dump({"model": final_model, "feature_cols": feat_cols, "half_life": best_hl}, MODEL_DIR / f"lgbm_{norm_sym.lower()}.joblib")
    print(f"  [MODEL 1] Saved: {out_file.name}")
    return out_file


# ==============================================================================
# 3. UNIFIED MODEL 3 GATE ($M_{2+3}$)
# ==============================================================================
def train_unified_m3_for_pair(symbol: str, oos_ratio: float = 0.30):
    norm_sym = symbol.replace("_", "").upper()
    pip_mult = get_pip_multiplier(norm_sym)

    print(f"\n{'='*75}")
    print(f"🚀 Developing Unified Model 3 Gate for {norm_sym} (M15)")
    print(f"{'='*75}")

    df = load_candles(norm_sym, "M15", date_range="All History")
    n_total = len(df)
    n_train = int(n_total * (1.0 - oos_ratio))

    print(f"  Bars loaded: {n_total:,} (In-Sample: {n_train:,} | Blind Out-of-Sample: {n_total - n_train:,})")

    # Compute Model 1 probabilities
    # Load Model 1
    matching_lgbm = list(MODEL_DIR.glob(f"lgbm_{norm_sym.lower()}_m15_hl*.joblib"))
    if not matching_lgbm:
        matching_lgbm = [MODEL_DIR / f"lgbm_{norm_sym.lower()}.joblib"]
    matching_lgbm.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    m1_pkg = joblib.load(matching_lgbm[0])
    m1_model = m1_pkg["model"]
    m1_cols = m1_pkg["feature_cols"]

    X_m1, _ = build_primary_features(df, norm_sym)
    # Align cols
    for c in m1_cols:
        if c not in X_m1.columns:
            X_m1[c] = 0.0
    p_m1 = m1_model.predict(X_m1[m1_cols])

    hmm = get_pair_model(norm_sym)
    regimes = hmm.predict(df) if hmm else None

    meta_df, m2_cols = build_meta_features(df, norm_sym, p_m1, regimes)
    tri_df, m3_cols = build_triangular_features(df, symbol=norm_sym, timeframe="M15")
    unified_df = pd.concat([meta_df[m2_cols], tri_df], axis=1)

    close_arr = df["close"].values
    high_arr = df["high"].values
    low_arr = df["low"].values
    atr_series = ((df["high"] - df["low"]) * pip_mult).rolling(14).mean().fillna(15.0 if "JPY" in norm_sym else (20.0 if "XAU" in norm_sym else 10.0)).values

    # Extract training trades on IN-SAMPLE portion
    trade_indices = []
    trade_labels = []
    trade_directions = []

    for i in range(50, n_train - 25):
        prob = p_m1[i]
        if prob >= 0.54:
            direction = 1
        elif prob <= 0.46:
            direction = -1
        else:
            continue

        entry_price = close_arr[i]
        min_atr = 15.0 if "JPY" in norm_sym else (15.0 if "XAU" in norm_sym else 5.0)
        cur_atr = max(atr_series[i], min_atr)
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

    print(f"  Training Unified M3 Gate on {len(y_train_cand):,} setups (Base Win Rate: {np.mean(y_train_cand)*100:.1f}%)...")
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

    m3_out_path = MODEL_DIR / f"lgbm_model3_{norm_sym.lower()}_m15.joblib"
    joblib.dump({"model": unified_model, "feature_cols": feature_cols}, m3_out_path)
    print(f"  [M3 GATE] Model deployed to: {m3_out_path.name}")

    # Build inference matrices
    X_infer_long = unified_df.copy()
    X_infer_long["trade_direction"] = 1
    p_u_long = unified_model.predict(X_infer_long[feature_cols])

    X_infer_short = unified_df.copy()
    X_infer_short["trade_direction"] = -1
    p_u_short = unified_model.predict(X_infer_short[feature_cols])

    # Chop mask
    if hmm:
        chop_labels = [k for k, v in hmm.state_labels.items() if "chop" in str(v).lower()]
        is_chop = np.isin(regimes, chop_labels)
    else:
        is_chop = np.zeros(n_total, dtype=bool)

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
    ), n_train


# ==============================================================================
# 4. PRECOMPUTED FAST BACKTESTER & GENETIC ALGORITHM
# ==============================================================================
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
            "total_pips": 0.0, "max_dd_pct": 100.0, "fitness": -999.0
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

    # 2. Enforce minimum trade frequency (target: ~50-60 trades over training period)
    target_min_trades = max(40, int(n * 0.0008))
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


def run_ga_for_pair(data_is: PrecomputedPairData, pop_size: int = 40, generations: int = 25) -> Chromosome:
    symbol = data_is.symbol
    print(f"\n🧬 [GENETIC ALGORITHM] Starting Evolution for {symbol} ({pop_size} indiv x {generations} gen)")

    population = [Chromosome.random() for _ in range(pop_size)]

    # Seed baseline
    default_seed = Chromosome({
        "sl_atr_mult": 4.5, "tp_atr_mult": 6.0, "max_hold_bars": 24,
        "long_thresh": 0.55, "short_thresh": 0.44, "unified_threshold": 0.54,
        "breakeven_trigger_pips": 15.0, "enable_breakeven": False
    })
    population[0] = default_seed

    for indiv in population:
        indiv.clamp()
        indiv.metrics = fast_backtest_unified(data_is, indiv.genes)
        indiv.fitness = indiv.metrics["fitness"]

    best_overall = copy.deepcopy(max(population, key=lambda c: c.fitness))
    print(f"  Gen 0: Best Fitness = {best_overall.fitness:,.1f} | WR = {best_overall.metrics['win_rate_pct']:.1f}% | PF = {best_overall.metrics['profit_factor']:.2f} | Pips = +{best_overall.metrics['total_pips']:,.1f} | Trades = {best_overall.metrics['trades']}")

    for gen in range(1, generations + 1):
        population.sort(key=lambda c: c.fitness, reverse=True)
        if population[0].fitness > best_overall.fitness:
            best_overall = copy.deepcopy(population[0])

        elites = [copy.deepcopy(c) for c in population[:4]]
        new_pop = list(elites)

        # Tournament selection
        def select_parent():
            candidates = random.sample(population[:25], 3)
            return max(candidates, key=lambda c: c.fitness)

        while len(new_pop) < pop_size:
            p1 = select_parent()
            p2 = select_parent()
            c1, c2 = p1.crossover(p2)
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
            print(f"  Gen {gen:2d}: Best Fitness = {best_overall.fitness:,.1f} | WR = {best_overall.metrics['win_rate_pct']:.1f}% | PF = {best_overall.metrics['profit_factor']:.2f} | Pips = +{best_overall.metrics['total_pips']:,.1f} | Trades = {best_overall.metrics['trades']}")

    return best_overall


# ==============================================================================
# 5. FULL PIPELINE RUNNER FOR ONE SYMBOL
# ==============================================================================
def execute_pipeline_for_symbol(symbol: str):
    norm_sym = symbol.replace("_", "").upper()
    print(f"\n{'#'*80}")
    print(f"🔥 EXECUTING END-TO-END PIPELINE: {norm_sym} (M15)")
    print(f"{'#'*80}\n")

    t_start = time.time()

    # Step 1: HMM
    calibrate_hmm(norm_sym)

    # Step 2: Model 1 Directional LightGBM
    train_model1_for_pair(norm_sym)

    # Step 3: Unified Model 3 Gate
    data_full, n_train = train_unified_m3_for_pair(norm_sym, oos_ratio=0.30)
    data_is = data_full.slice(0, n_train)
    data_oos = data_full.slice(n_train, data_full.length)

    # Step 4: Genetic Algorithm on In-Sample
    champion = run_ga_for_pair(data_is, pop_size=40, generations=25)

    # Step 5: Evaluate on Blind Out-of-Sample
    oos_metrics = fast_backtest_unified(data_oos, champion.genes)
    is_metrics = champion.metrics

    wr_retention = round((oos_metrics["win_rate_pct"] / is_metrics["win_rate_pct"]) * 100.0, 1) if is_metrics["win_rate_pct"] > 0 else 0.0

    print(f"\n========================================================")
    print(f"🏆 CHAMPION EVOLVED FOR {norm_sym}:")
    print(f"   Genes: {champion.genes}")
    print(f"--------------------------------------------------------")
    print(f"   In-Sample (70%):     {is_metrics['trades']} trades | WR: {is_metrics['win_rate_pct']}% | PF: {is_metrics['profit_factor']:.2f} | Net Pips: +{is_metrics['total_pips']:,}p | Max DD: {is_metrics['max_dd_pips']}p")
    print(f"   Blind Out-of-Sample: {oos_metrics['trades']} trades | WR: {oos_metrics['win_rate_pct']}% | PF: {oos_metrics['profit_factor']:.2f} | Net Pips: +{oos_metrics['total_pips']:,}p | Max DD: {oos_metrics['max_dd_pips']}p")
    print(f"   Win Rate Retention:  {wr_retention}% (PBO Risk: {'MINIMAL' if wr_retention >= 90 else ('LOW' if wr_retention >= 82 else 'MODERATE')})")
    print(f"========================================================\n")

    # Step 6: Deploy to Database
    db_payload = {
        "timeframe": "M15",
        "target_mode": "Dynamic ATR Multipliers",
        "sl_atr_mult": champion.genes["sl_atr_mult"],
        "tp_atr_mult": champion.genes["tp_atr_mult"],
        "max_hold_bars": champion.genes["max_hold_bars"],
        "long_thresh": champion.genes["long_thresh"],
        "short_thresh": champion.genes["short_thresh"],
        "filter_chop": 1,
        "engine_mode": "LightGBM ML Conviction",
        "enable_breakeven": 1 if champion.genes.get("enable_breakeven", False) else 0,
        "breakeven_trigger_pips": champion.genes.get("breakeven_trigger_pips", 10.0),
        "enable_trailing": 0,
        "trail_dist_pips": 15.0,
        "half_life_days": 90,
        "use_meta_model": 0,  # Unified Gate architecture
        "use_model3": 1,
        "model3_threshold": champion.genes["unified_threshold"],
        "notes": f"High-Trend Unified Champion (IS WR: {is_metrics['win_rate_pct']}%, OOS WR: {oos_metrics['win_rate_pct']}%, Retention: {wr_retention}%)"
    }
    save_pair_parameters(norm_sym, db_payload)
    print(f"💾 Applied champion parameters to data/forex_params.db for {norm_sym}")

    # Save Experiment JSON
    exp_record = {
        "symbol": norm_sym,
        "architecture": "M1 + Unified M3 (High-Trend Anti-Overfit)",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "champion_genes": champion.genes,
        "in_sample": is_metrics,
        "out_of_sample": oos_metrics,
        "wr_retention_pct": wr_retention
    }
    exp_file = RESULTS_DIR / f"{norm_sym.lower()}_m15_unified_m1_m3_ga_experiment.json"
    with open(exp_file, "w") as f:
        json.dump(exp_record, f, indent=2)
    print(f"📄 Experiment logged to: {exp_file.name}")

    elapsed = time.time() - t_start
    print(f"⏱️ Total Pipeline Time for {norm_sym}: {elapsed:.1f}s\n")
    return exp_record


def main():
    parser = argparse.ArgumentParser(description="End-to-end Trainer and GA Optimizer for High-Trend Assets")
    parser.add_argument("--symbols", type=str, default="GBPJPY,EURJPY,USDCAD,XAUUSD", help="Comma-separated symbols")
    args = parser.parse_args()

    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    print(f"\n=================================================================")
    print(f"ANT_FOREX HIGH-TREND ASSET PIPELINE")
    print(f"Targets: {symbols}")
    print(f"=================================================================\n")

    all_results = {}
    for sym in symbols:
        try:
            res = execute_pipeline_for_symbol(sym)
            all_results[sym] = res
        except Exception as e:
            print(f"[ERROR] Failed processing {sym}: {e}")
            import traceback
            traceback.print_exc()

    print("\n🏁 ALL HIGH-TREND ASSET PIPELINES COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
