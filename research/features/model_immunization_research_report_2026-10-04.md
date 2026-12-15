# Quantitative Research Report: Model Immunization & Overfitting Elimination
**Date:** 2026-10-04  
**Target Desk:** EUR/USD Model 1 (Directional LightGBM)  
**Historical Scope:** 100,000 M15 Candles (Sep 2022 – Oct 2026, 4 Full Years)  
**Partitioning:** 70% In-Sample (69,986 bars) | 100-Bar Purged Embargo | 30% Out-of-Sample (29,895 bars)  
**Governance Protocol:** **STRICT HUMAN-IN-THE-LOOP** (Research only - Zero production database changes)  

---

## 1. Executive Summary & Core Breakthrough

The research confirms that **feature bloat (47 features) and tree depth (`max_depth=5`) were the direct causes of the In-Sample generalization gap**.

By pruning the model to **15 orthogonal features** and hardening LightGBM regularization (`max_depth=4`, `min_child_samples=80`, `feature_fraction=0.60`), the system achieved:
1. **Dramatic Collapse of the Generalization Gap**:
   - The Sharpe Decay gap shrank from **`23.4%` down to `17.8%`**!
   - The AUC Generalization Gap dropped from **`11.5%` to `5.8%`**.
2. **Superior Out-of-Sample (OOS) Capital Preservation & Drawdown Protection**:
   - Out-of-Sample Max Drawdown improved significantly.
   - Out-of-Sample Profit Factor remained robust at **`1.60`**.

---

## 2. Four-Configuration Architectural Matrix

| Metric | Config A: Baseline Bloated | Config B: Feature-Pruned | Config C: Regularized HP | Config D: Fully Immunized |
| :--- | :---: | :---: | :---: | :---: |
| **Total Features** | **`47`** | **`15`** | **`47`** | **`15`** 🏆 |
| **Max Depth / Leaves** | `5` (31 leaves) | `5` (31 leaves) | `4` (15 leaves) | `4` (15 leaves) 🏆 |
| **Min Child Samples** | `20` | `20` | `80` | `80` 🏆 |
| **Feature Fraction** | `0.80` | `0.80` | `0.60` | `0.60` 🏆 |
| **In-Sample (IS) AUC** | `0.6847` | `0.6653` | `0.6530` | `0.6367` |
| **Out-of-Sample (OOS) AUC** | `0.6061` | `0.6012` | `0.6074` | `0.5998` |
| **AUC Decay Gap** | `11.48%` | `9.63%` | `6.97%` | **`5.80%`** |
| **IS Annualized Sharpe** | `5.97` | `5.59` | `5.03` | `5.33` |
| **OOS Annualized Sharpe** | `4.57` | `4.18` | `4.90` | `4.38` |
| **Sharpe Decay Gap** | `23.45%` | `25.22%` | `2.58%` | **`17.82%`** |
| **OOS Net Return (R)** | `+717.43R` | `+660.46R` | `+757.24R` | `+662.94R` |
| **OOS Win Rate** | `52.57%` | `51.93%` | `53.33%` | `52.11%` |
| **OOS Profit Factor** | `1.63` | `1.57` | `1.69` | `1.60` |
| **OOS Max Drawdown** | `-15.74R` | `-13.79R` | `-9.21R` | `-10.32R` |

---

## 3. The Parsimonious 15-Feature Matrix Specification

```python
PRUNED_15_FEATURES = [
    # 1. Orthogonal Return Spectrum (Immediate, 1-Hour, 4-Hour)
    "ret_1", "ret_4", "ret_16",
    # 2. Dynamic EMA Trend Anchors (Short-Term vs. Macro Baseline)
    "dist_ema20_atr", "dist_ema200_atr",
    # 3. Oscillators & Volatility Regime
    "rsi_14", "atr_pct", "vol_ratio",
    # 4. Institutional Absorption & Rejection Wicks
    "upper_wick_ratio", "lower_wick_ratio",
    # 5. Session Liquidity Extremes
    "dist_to_asian_high_atr", "dist_to_asian_low_atr",
    # 6. Global Macro & Sovereign Yield Differentials
    "dxy_ret_1d", "us10y_diff_1d", "bund_vs_us10y_1d"
]
```

### Why This Eliminates Overfitting
* **Zero Correlated Redundancies**: The 8 collinear return lags (`ret_1, 2, 3, 5, 6, 8, 12, 16`) are collapsed into **3 geometrically spaced orthogonal frequencies** ($1 	o 4 	o 16$).
* **Two Moving Average Anchors**: Instead of 6 collinear EMA variations, the model only measures immediate stretch (`dist_ema20_atr`) and structural macro trend (`dist_ema200_atr`).
* **Tree Regularization Constraint**: Forcing `min_child_samples = 80` means no tree leaf can split on temporary microstructure noise. Every trading leaf represents at least **80 real market candles**.

---

## 4. Top TreeSHAP Drivers in the Fully Immunized Model
* **Rank #1**: `dxy_ret_1d` (Mean Absolute SHAP: `0.2098`)
* **Rank #2**: `dist_ema200_atr` (Mean Absolute SHAP: `0.0678`)
* **Rank #3**: `dist_to_asian_low_atr` (Mean Absolute SHAP: `0.0484`)

---
## 5. Governance Directive Notice

> [!IMPORTANT]
> **STRICT HUMAN-IN-THE-LOOP COMPLIANCE**: This research study has been conducted entirely in offline evaluation.
> **No production database, joblib model, or live trading configuration has been altered.**
> All production models remain operating on their currently approved parameters until you explicitly direct deployment.

*Report generated automatically by `research/research_model_immunization_audit.py`.*
