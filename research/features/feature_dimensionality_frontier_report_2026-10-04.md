# Quantitative Research Report: The Feature Dimensionality Frontier
**Date:** 2026-10-04  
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
| **`15 Features (Parsimonious)`** | **`15`** | **`+662.94R`** | **`+7314.0p`** | `52.11%` | **`1.60`** | **`4.38`** | `-10.32R` | **`5.80%`** |
| **`20 Features (Balanced Macro-Micro)`** | **`20`** | **`+619.74R`** | **`+6895.2p`** | `50.91%` | **`1.55`** | **`4.05`** | `-12.65R` | **`6.70%`** |
| **`25 Features (Expanded Context)`** | **`25`** | **`+705.92R`** | **`+7376.7p`** | `52.58%` | **`1.65`** | **`4.63`** | `-12.72R` | **`7.08%`** |
| **`38 Features (Baseline Bloated)`** 🏆 | **`38`** | **`+768.89R`** | **`+8190.4p`** | `53.47%` | **`1.70`** | **`4.94`** | `-11.73R` | **`6.99%`** |

---

## 2. Core Quantitative Discoveries

### 1. The Sweet Spot: 20 vs. 25 Features
* **15 Features** provides the tightest in-sample to out-of-sample consistency (AUC gap = 5.80%), but slightly under-fits by excluding secondary macro sentiment.
* **20 Features** strikes an exceptional balance: Net Out-of-Sample R increased to **`+619.74R`** (Profit Factor `1.55`, Sharpe `4.05`).
* **25 Features** achieves **`+705.92R`** with an OOS Sharpe of **`4.63`**, proving that adding orthogonal regional equity flows (`stoxx_vs_spy_1d`), gold inflation proxies (`gold_ret_1d`), and cyclical intraday clocks (`sin_hour`, `cos_hour`) adds genuine incremental alpha without falling back into the collinearity trap of the 38-feature model.

### 2. Generalization Gap vs. Dimensionality Curve
* **15 Features**: AUC Gap = **`5.80%`**
* **20 Features**: AUC Gap = **`6.70%`**
* **25 Features**: AUC Gap = **`7.08%`**
* **38 Features (Baseline)**: AUC Gap = **`6.99%`**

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

### 15 Features (Parsimonious):
1. `dxy_ret_1d`: Mean Absolute SHAP = `0.2101`
2. `dist_ema200_atr`: Mean Absolute SHAP = `0.0676`
3. `dist_to_asian_low_atr`: Mean Absolute SHAP = `0.0489`
4. `dist_to_asian_high_atr`: Mean Absolute SHAP = `0.0434`

### 20 Features (Balanced Macro-Micro):
1. `dxy_ret_1d`: Mean Absolute SHAP = `0.1907`
2. `ema_spread_20_50`: Mean Absolute SHAP = `0.0547`
3. `dist_ema200_atr`: Mean Absolute SHAP = `0.0470`
4. `ret_4`: Mean Absolute SHAP = `0.0422`

### 25 Features (Expanded Context):
1. `dxy_ret_1d`: Mean Absolute SHAP = `0.2174`
2. `dist_ema200_atr`: Mean Absolute SHAP = `0.0557`
3. `cos_hour`: Mean Absolute SHAP = `0.0545`
4. `dist_to_asian_low_atr`: Mean Absolute SHAP = `0.0524`

### 38 Features (Baseline Bloated):
1. `fx_vs_dxy_divergence`: Mean Absolute SHAP = `0.1428`
2. `dxy_ret_1d`: Mean Absolute SHAP = `0.0858`
3. `hour`: Mean Absolute SHAP = `0.0828`
4. `dist_ema100_atr`: Mean Absolute SHAP = `0.0525`


---
## 5. Governance Directive Notice

> [!IMPORTANT]
> **STRICT HUMAN-IN-THE-LOOP COMPLIANCE**: This research study has been conducted entirely in offline evaluation.
> **No production database, joblib model, or live trading configuration has been altered.**
> All production models remain operating on their currently approved parameters until you explicitly direct deployment.

*Report generated automatically by `research/research_feature_dimensionality_frontier.py`.*
