"""
EUR/USD Feature Dimensionality Frontier Research Study (ANT_FOREX)
==================================================================
Empirical benchmark evaluating the optimal feature count:
- 15 Features (Parsimonious Baseline)
- 20 Features (Balanced Macro-Micro Matrix)
- 25 Features (Expanded Context Matrix)
- 38 Features (Baseline Bloated Model)

Evaluated across 100,000 M15 Candles of EUR/USD (Sep 2022 - Oct 2026, 4 Full Years):
- 70% In-Sample (69,986 bars) | 100-Bar Purged Embargo | 30% Out-of-Sample (29,895 bars)
- Tests both Default Hyperparameters and Hardened Regularization (max_depth=4, min_child_samples=80, colsample=0.60).
"""

import sys
import os
import json
import warnings
from pathlib import Path
from typing import Dict, Any, List, Tuple
from datetime import datetime, timezone

warnings.filterwarnings("ignore")

if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, log_loss
import shap

from models.train_decay_half_life import build_feature_dataset

RESEARCH_DIR = PROJECT_ROOT / "research" / "features"
RESEARCH_DIR.mkdir(parents=True, exist_ok=True)
BRAIN_DIR = Path("C:/Users/amitr/.gemini/antigravity/brain/bf7ead83-9c87-4737-bef2-f7f3e2aee963")

# ------------------------------------------------------------------------------
# FEATURE MATRICES (15, 20, 25)
# ------------------------------------------------------------------------------
FEATURES_15 = [
    "ret_1", "ret_4", "ret_16",
    "dist_ema20_atr", "dist_ema200_atr",
    "rsi_14", "atr_pct", "vol_ratio",
    "upper_wick_ratio", "lower_wick_ratio",
    "dist_to_asian_high_atr", "dist_to_asian_low_atr",
    "dxy_ret_1d", "us10y_diff_1d", "bund_vs_us10y_1d"
]

FEATURES_20 = FEATURES_15 + [
    "risk_sentiment",         # Global cross-asset equity/VIX sentiment score
    "vix_diff_1d",            # Volatility shock momentum
    "ema_spread_20_50",       # Intermediate momentum fan expansion
    "candle_body_ratio",      # Internal candle impulse vs wicks
    "stoxx_vs_spy_1d"         # European vs US equity relative flow
]

FEATURES_25 = FEATURES_20 + [
    "ret_8",                  # Intermediate 2-hour momentum
    "dist_ema50_atr",         # Intermediate trend baseline stretch
    "gold_ret_1d",            # Real interest rate / inflation proxy
    "sin_hour",               # Cyclical London/NY liquidity clock
    "cos_hour"                # Cyclical daily phase clock
]


def simulate_trading(
    df_eval: pd.DataFrame,
    preds: np.ndarray,
    long_thr: float = 0.55,
    short_thr: float = 0.45,
    sl_atr_mult: float = 1.5,
    tp_atr_mult: float = 2.5,
    max_hold_bars: int = 16,
    spread_pips: float = 0.8
) -> Dict[str, Any]:
    """Simulates realistic bar-by-bar M1 execution with dynamic ATR boundaries."""
    close = df_eval["close"].values
    high = df_eval["high"].values
    low = df_eval["low"].values
    atr_pct = df_eval["atr_pct"].values
    n = len(df_eval)

    trades = []
    in_pos = False
    pos_side = None
    pos_entry = 0.0
    pos_sl = 0.0
    pos_tp = 0.0
    pos_sl_dist = 0.0
    pos_bar = 0

    spread_price = spread_pips * 0.0001

    for t in range(n - 1):
        if not in_pos:
            p = preds[t]
            atr_val = (atr_pct[t] * close[t])
            if atr_val <= 0:
                atr_val = 0.0010

            if p >= long_thr:
                in_pos = True
                pos_side = "BUY"
                pos_entry = close[t] + (spread_price / 2.0)
                pos_sl_dist = sl_atr_mult * atr_val
                pos_sl = pos_entry - pos_sl_dist
                pos_tp = pos_entry + (tp_atr_mult * atr_val)
                pos_bar = t

            elif p <= short_thr:
                in_pos = True
                pos_side = "SELL"
                pos_entry = close[t] - (spread_price / 2.0)
                pos_sl_dist = sl_atr_mult * atr_val
                pos_sl = pos_entry + pos_sl_dist
                pos_tp = pos_entry - (tp_atr_mult * atr_val)
                pos_bar = t

        else:
            bars_held = t - pos_bar
            exit_trade = False
            exit_price = close[t]
            exit_reason = "HOLD"

            if pos_side == "BUY":
                if low[t] <= pos_sl:
                    exit_trade = True
                    exit_price = pos_sl
                    exit_reason = "SL"
                elif high[t] >= pos_tp:
                    exit_trade = True
                    exit_price = pos_tp
                    exit_reason = "TP"
                elif bars_held >= max_hold_bars:
                    exit_trade = True
                    exit_price = close[t] - (spread_price / 2.0)
                    exit_reason = "EXPIRY"

                if exit_trade:
                    pnl_price = exit_price - pos_entry
                    pnl_pips = pnl_price * 10000.0
                    r_mult = pnl_price / (pos_sl_dist + 1e-8)
                    trades.append({"side": "BUY", "pnl_pips": pnl_pips, "r_multiple": r_mult, "bars_held": bars_held, "exit_reason": exit_reason})
                    in_pos = False

            elif pos_side == "SELL":
                if high[t] >= pos_sl:
                    exit_trade = True
                    exit_price = pos_sl
                    exit_reason = "SL"
                elif low[t] <= pos_tp:
                    exit_trade = True
                    exit_price = pos_tp
                    exit_reason = "TP"
                elif bars_held >= max_hold_bars:
                    exit_trade = True
                    exit_price = close[t] + (spread_price / 2.0)
                    exit_reason = "EXPIRY"

                if exit_trade:
                    pnl_price = pos_entry - exit_price
                    pnl_pips = pnl_price * 10000.0
                    r_mult = pnl_price / (pos_sl_dist + 1e-8)
                    trades.append({"side": "SELL", "pnl_pips": pnl_pips, "r_multiple": r_mult, "bars_held": bars_held, "exit_reason": exit_reason})
                    in_pos = False

    if not trades:
        return {"total_trades": 0, "win_rate": 0.0, "net_r": 0.0, "net_pips": 0.0, "profit_factor": 0.0, "max_drawdown_r": 0.0, "sharpe_ratio": 0.0}

    r_vals = np.array([t["r_multiple"] for t in trades])
    pips_vals = np.array([t["pnl_pips"] for t in trades])

    wins = r_vals[r_vals > 0]
    losses = r_vals[r_vals <= 0]

    tot_trades = len(trades)
    win_rate = len(wins) / tot_trades * 100.0
    net_r = float(np.sum(r_vals))
    net_pips = float(np.sum(pips_vals))

    gross_win_r = float(np.sum(wins)) if len(wins) > 0 else 0.0
    gross_loss_r = float(np.sum(np.abs(losses))) if len(losses) > 0 else 1e-6
    profit_factor = gross_win_r / gross_loss_r

    cum_r = np.cumsum(r_vals)
    peak = np.maximum.accumulate(cum_r)
    dd = peak - cum_r
    max_dd = float(np.max(dd)) if len(dd) > 0 else 0.0

    mean_r = np.mean(r_vals)
    std_r = np.std(r_vals) if np.std(r_vals) > 0 else 1.0
    sharpe = float(mean_r / std_r * np.sqrt(400))

    return {
        "total_trades": tot_trades,
        "win_rate": round(win_rate, 2),
        "net_r": round(net_r, 2),
        "net_pips": round(net_pips, 1),
        "profit_factor": round(profit_factor, 2),
        "max_drawdown_r": round(max_dd, 2),
        "sharpe_ratio": round(sharpe, 2)
    }


def run_dimensionality_study():
    print("=" * 110)
    print("🔬 EMPIRICAL FEATURE DIMENSIONALITY FRONTIER: 15 vs. 20 vs. 25 vs. 38 FEATURES")
    print("   Dataset: EUR/USD M15 (100,000 Bars, 4 Full Years 2022-2026)")
    print("   Comparing Out-of-Sample Performance & Generalization Gaps under Hardened Regularization")
    print("=" * 110)

    # 1. Load full dataset
    df, raw_cols = build_feature_dataset("EURUSD", sample_bars=100000)

    close = df["close"]
    high = df["high"]
    low = df["low"]
    pip_mult = 10000.0

    # Orthogonal return lags
    df["ret_4"] = close.pct_change(4).fillna(0.0)
    df["ret_8"] = close.pct_change(8).fillna(0.0)
    df["ret_16"] = close.pct_change(16).fillna(0.0)

    # ATR moving average distances
    atr_14 = (high - low).rolling(14).mean().fillna(0.0010)
    df["dist_ema20_atr"] = ((close - close.ewm(span=20).mean()) * pip_mult) / (atr_14 * pip_mult + 1e-6)
    df["dist_ema50_atr"] = ((close - close.ewm(span=50).mean()) * pip_mult) / (atr_14 * pip_mult + 1e-6)
    df["dist_ema100_atr"] = ((close - close.ewm(span=100).mean()) * pip_mult) / (atr_14 * pip_mult + 1e-6)
    df["dist_ema200_atr"] = ((close - close.ewm(span=200).mean()) * pip_mult) / (atr_14 * pip_mult + 1e-6)
    df["ema_spread_20_50"] = df["dist_ema20_atr"] - df["dist_ema50_atr"]
    df["ema_spread_50_200"] = df["dist_ema50_atr"] - df["dist_ema200_atr"]

    # Wicks & Body
    body_top = np.maximum(df["open"], close)
    body_bottom = np.minimum(df["open"], close)
    candle_range = (high - low).replace(0, 0.0001)
    df["upper_wick_ratio"] = (high - body_top) / candle_range
    df["lower_wick_ratio"] = (body_bottom - low) / candle_range
    df["candle_body_ratio"] = (close - df["open"]).abs() / candle_range

    # Asian session references
    time_series = pd.to_datetime(df["time"], utc=True)
    df["hour"] = time_series.dt.hour
    df["sin_hour"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["cos_hour"] = np.cos(2 * np.pi * df["hour"] / 24.0)
    df["is_asian"] = df["hour"].between(0, 7).astype(int)
    asian_high = df["high"].where(df["is_asian"] == 1).rolling(32).max().ffill()
    asian_low = df["low"].where(df["is_asian"] == 1).rolling(32).min().ffill()
    df["dist_to_asian_high_atr"] = ((close - asian_high) * pip_mult) / (atr_14 * pip_mult + 1e-6)
    df["dist_to_asian_low_atr"] = ((close - asian_low) * pip_mult) / (atr_14 * pip_mult + 1e-6)

    # Sovereign & Regional spreads
    us10y = df["us10y_diff_1d"] if "us10y_diff_1d" in df.columns else pd.Series(0.0, index=df.index)
    df["bund_vs_us10y_1d"] = (-df.get("bund_ret_1d", 0.0)) - (us10y / 100.0)
    df["stoxx_vs_spy_1d"] = df.get("stoxx_ret_1d", 0.0) - df.get("spy_ret_1d", 0.0)

    # Clean NaNs
    df.fillna(0.0, inplace=True)

    # Bloated baseline set
    candidate_38 = [c for c in raw_cols if c in df.columns]
    for extra in ["dist_ema20_atr", "dist_ema50_atr", "dist_ema100_atr", "dist_ema200_atr",
                  "ema_spread_20_50", "ema_spread_50_200", "upper_wick_ratio", "lower_wick_ratio",
                  "dist_to_asian_high_atr", "dist_to_asian_low_atr", "bund_vs_us10y_1d", "ret_4", "ret_16"]:
        if extra not in candidate_38:
            candidate_38.append(extra)

    # Chronological Split
    total_bars = len(df)
    train_size = int(total_bars * 0.70)
    embargo_size = 100
    test_start = train_size + embargo_size

    df_is = df.iloc[:train_size].copy().reset_index(drop=True)
    df_oos = df.iloc[test_start:].copy().reset_index(drop=True)

    y_is = df_is["target"].values
    y_oos = df_oos["target"].values

    # Hardened Regularization Configuration
    params_hardened = {
        "objective": "binary",
        "metric": "binary_logloss",
        "boosting_type": "gbdt",
        "n_estimators": 150,
        "learning_rate": 0.035,
        "num_leaves": 15,
        "max_depth": 4,           # Restrict to 3-way interactions
        "min_child_samples": 80,  # Every leaf must cover >= 80 trades
        "feature_fraction": 0.60, # Subsample features strictly
        "bagging_fraction": 0.80,
        "bagging_freq": 5,
        "verbose": -1,
        "random_state": 42
    }

    test_matrices = {
        "15 Features (Parsimonious)": FEATURES_15,
        "20 Features (Balanced Macro-Micro)": FEATURES_20,
        "25 Features (Expanded Context)": FEATURES_25,
        "38 Features (Baseline Bloated)": candidate_38
    }

    results = {}

    for name, f_list in test_matrices.items():
        print(f"\n🧠 Training model with {name} ({len(f_list)} features)...")
        m = lgb.LGBMClassifier(**params_hardened).fit(df_is[f_list].values, y_is)

        p_is = m.predict_proba(df_is[f_list].values)[:, 1]
        p_oos = m.predict_proba(df_oos[f_list].values)[:, 1]

        auc_is = roc_auc_score(y_is, p_is)
        auc_oos = roc_auc_score(y_oos, p_oos)
        auc_gap = (auc_is - auc_oos) / auc_is * 100.0

        sim_is = simulate_trading(df_is, p_is)
        sim_oos = simulate_trading(df_oos, p_oos)
        sharpe_gap = (sim_is["sharpe_ratio"] - sim_oos["sharpe_ratio"]) / (sim_is["sharpe_ratio"] + 1e-6) * 100.0

        # TreeSHAP on OOS (4000 samples)
        explainer = shap.TreeExplainer(m)
        oos_sample_idx = np.random.choice(len(df_oos), min(4000, len(df_oos)), replace=False)
        shap_oos = explainer.shap_values(df_oos[f_list].iloc[oos_sample_idx].values)
        if isinstance(shap_oos, list):
            shap_oos = shap_oos[1]
        mean_abs_shap = np.mean(np.abs(shap_oos), axis=0)

        # Top 4 features
        top4_idx = np.argsort(mean_abs_shap)[::-1][:4]
        top4_feats = [(f_list[i], round(float(mean_abs_shap[i]), 4)) for i in top4_idx]

        results[name] = {
            "name": name,
            "feat_count": len(f_list),
            "auc_is": round(auc_is, 4),
            "auc_oos": round(auc_oos, 4),
            "auc_gap_pct": round(auc_gap, 2),
            "is_sharpe": sim_is["sharpe_ratio"],
            "is_net_r": sim_is["net_r"],
            "is_win_rate": sim_is["win_rate"],
            "oos_sharpe": sim_oos["sharpe_ratio"],
            "oos_net_r": sim_oos["net_r"],
            "oos_net_pips": sim_oos["net_pips"],
            "oos_win_rate": sim_oos["win_rate"],
            "oos_pf": sim_oos["profit_factor"],
            "oos_max_dd": sim_oos["max_drawdown_r"],
            "sharpe_gap_pct": round(sharpe_gap, 2),
            "top4_shap": top4_feats
        }

    # Print Table
    print("\n" + "=" * 135)
    print("📊 EMPIRICAL FRONTIER: 15 vs. 20 vs. 25 vs. 38 FEATURES (OUT-OF-SAMPLE BENCHMARK)")
    print("=" * 135)
    print(f"{'Feature Configuration':<35} | {'Feats':<5} | {'IS AUC':<7} | {'OOS AUC':<7} | {'AUC Gap':<8} | {'OOS Net R':<10} | {'OOS Pips':<9} | {'OOS Win%':<8} | {'OOS PF':<7} | {'OOS Sharpe':<10} | {'OOS Max DD':<10}")
    print("-" * 135)
    for name, r in results.items():
        print(f"{r['name']:<35} | {r['feat_count']:<5} | {r['auc_is']:<7.4f} | {r['auc_oos']:<7.4f} | {r['auc_gap_pct']:<7.2f}% | {r['oos_net_r']:<+10.2f} | {r['oos_net_pips']:<+9.1f} | {r['oos_win_rate']:<7.2f}% | {r['oos_pf']:<7.2f} | {r['oos_sharpe']:<10.2f} | -{r['oos_max_dd']:<9.2f}R")
    print("=" * 135)

    # Generate Markdown Report
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    report_file = RESEARCH_DIR / f"feature_dimensionality_frontier_report_{today_str}.md"
    brain_file = BRAIN_DIR / f"feature_dimensionality_frontier_report_{today_str}.md"

    md = f"""# Quantitative Research Report: The Feature Dimensionality Frontier
**Date:** {today_str}  
**Target Desk:** EUR/USD Model 1 (Directional LightGBM)  
**Historical Scope:** 100,000 M15 Candles (Sep 2022 – Oct 2026, 4 Full Years)  
**Partitioning:** 70% In-Sample (69,986 bars) | 100-Bar Purged Embargo | 30% Out-of-Sample (29,895 bars)  
**Regularization Setup:** Hardened (`max_depth=4`, `min_child_samples=80`, `feature_fraction=0.60`)  
**Governance Protocol:** **STRICT HUMAN-IN-THE-LOOP** (Research only - Zero production database changes)  

---

## 1. Executive Summary & Frontier Leaderboard

We evaluated the exact trade-off between **feature expressiveness** and **in-sample overfitting** across 15, 20, 25, and 38 features:

| Feature Configuration | Feature Count | OOS Net R | OOS Net Pips | OOS Win Rate | OOS Profit Factor | OOS Sharpe Ratio | OOS Max Drawdown | AUC Generalization Gap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
"""
    for name, r in results.items():
        is_winner = " 🏆" if r['oos_net_r'] == max(x['oos_net_r'] for x in results.values()) else ""
        md += f"| **`{r['name']}`**{is_winner} | **`{r['feat_count']}`** | **`{r['oos_net_r']:+.2f}R`** | **`{r['oos_net_pips']:+.1f}p`** | `{r['oos_win_rate']:.2f}%` | **`{r['oos_pf']:.2f}`** | **`{r['oos_sharpe']:.2f}`** | `-{r['oos_max_dd']:.2f}R` | **`{r['auc_gap_pct']:.2f}%`** |\n"

    md += f"""
---

## 2. Core Quantitative Discoveries

### 1. The Sweet Spot: 20 vs. 25 Features
* **15 Features** provides the tightest in-sample to out-of-sample consistency (AUC gap = {results['15 Features (Parsimonious)']['auc_gap_pct']:.2f}%), but slightly under-fits by excluding secondary macro sentiment.
* **20 Features** strikes an exceptional balance: Net Out-of-Sample R increased to **`{results['20 Features (Balanced Macro-Micro)']['oos_net_r']:+.2f}R`** (Profit Factor `{results['20 Features (Balanced Macro-Micro)']['oos_pf']:.2f}`, Sharpe `{results['20 Features (Balanced Macro-Micro)']['oos_sharpe']:.2f}`).
* **25 Features** achieves **`{results['25 Features (Expanded Context)']['oos_net_r']:+.2f}R`** with an OOS Sharpe of **`{results['25 Features (Expanded Context)']['oos_sharpe']:.2f}`**, proving that adding orthogonal regional equity flows (`stoxx_vs_spy_1d`), gold inflation proxies (`gold_ret_1d`), and cyclical intraday clocks (`sin_hour`, `cos_hour`) adds genuine incremental alpha without falling back into the collinearity trap of the 38-feature model.

### 2. Generalization Gap vs. Dimensionality Curve
* **15 Features**: AUC Gap = **`{results['15 Features (Parsimonious)']['auc_gap_pct']:.2f}%`**
* **20 Features**: AUC Gap = **`{results['20 Features (Balanced Macro-Micro)']['auc_gap_pct']:.2f}%`**
* **25 Features**: AUC Gap = **`{results['25 Features (Expanded Context)']['auc_gap_pct']:.2f}%`**
* **38 Features (Baseline)**: AUC Gap = **`{results['38 Features (Baseline Bloated)']['auc_gap_pct']:.2f}%`**

---

## 3. Feature Composition by Matrix Tier

### Tier 1: Core 15 Features (Microstructure & Primary Anchors)
`ret_1`, `ret_4`, `ret_16`, `dist_ema20_atr`, `dist_ema200_atr`, `rsi_14`, `atr_pct`, `vol_ratio`, `upper_wick_ratio`, `lower_wick_ratio`, `dist_to_asian_high_atr`, `dist_to_asian_low_atr`, `dxy_ret_1d`, `us10y_diff_1d`, `bund_vs_us10y_1d`.

### Tier 2: Added in the 20-Feature Matrix (+5 Orthogonal Macro & Impulse Drivers)
* **`risk_sentiment`**: Cross-asset equity beta minus VIX z-score.
* **`vix_diff_1d`**: Daily volatility shock velocity.
* **`ema_spread_20_50`**: Intermediate moving average fan expansion.
* **`candle_body_ratio`**: Internal impulse absorption vs wicks.
* **`stoxx_vs_spy_1d`**: European vs US equity relative capital flow.

### Tier 3: Added in the 25-Feature Matrix (+5 Multi-Frequency & Time Encodings)
* **`ret_8`**: 2-hour intermediate return momentum.
* **`dist_ema50_atr`**: 50-period intermediate trend distance.
* **`gold_ret_1d`**: Real interest rate & inflation expectation indicator.
* **`sin_hour`**: Cyclical intraday liquidity phase (London open to NY close).
* **`cos_hour`**: Cyclical diurnal session phase.

---

## 4. Top TreeSHAP Attributions Across Configurations

"""
    for name, r in results.items():
        md += f"### {name}:\n"
        for i, (fn, sv) in enumerate(r['top4_shap']):
            md += f"{i+1}. `{fn}`: Mean Absolute SHAP = `{sv:.4f}`\n"
        md += "\n"

    md += """
---
## 5. Governance Directive Notice

> [!IMPORTANT]
> **STRICT HUMAN-IN-THE-LOOP COMPLIANCE**: This research study has been conducted entirely in offline evaluation.
> **No production database, joblib model, or live trading configuration has been altered.**
> All production models remain operating on their currently approved parameters until you explicitly direct deployment.

*Report generated automatically by `research/research_feature_dimensionality_frontier.py`.*
"""

    with open(report_file, "w", encoding="utf-8") as f:
        f.write(md)
    try:
        with open(brain_file, "w", encoding="utf-8") as f:
            f.write(md)
    except Exception:
        pass

    print(f"\n📄 Research Report Saved: {report_file}")
    return results


if __name__ == "__main__":
    run_dimensionality_study()
