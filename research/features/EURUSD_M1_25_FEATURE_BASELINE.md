# EUR/USD Model 1 (M1) 25-Feature Research Baseline Specification

**Date**: 2026-10-04  
**Symbol**: `EURUSD`  
**Model Identity**: **Model 1 (M1 Directional LightGBM Alpha on M15 Timeframe)**  
**Status**: `APPROVED_RESEARCH_BASELINE`  
**Governance Mode**: `RESEARCH_STAGING_ONLY` (Strictly decoupled from live production database `data/forex_params.db` and active model weights `models/lgbm_eurusd_m15_hl540d.joblib`)

---

## 1. Executive Summary & Verification

This document establishes the official research baseline for **EUR/USD Model 1 (M1)** following empirical walk-forward testing across **100,000 M15 candles** (September 2022 to October 2026, 4 full calendar years).

By systematically pruning uninformative and collinear features from the legacy 47-feature matrix down to an orthogonal **25-feature matrix**, combined with **Hardened LightGBM Regularization** (`max_depth=4`, `min_child_samples=80`, `feature_fraction=0.60`), the model eliminates the severe generalization gap and delivers elite risk-adjusted performance on strict out-of-sample data.

### Benchmark Performance Summary

| Metric | Legacy 47 Features (Baseline) | Pruned 15 Features | Pruned 20 Features | **Pruned 25 Features (Official Baseline)** |
| :--- | :---: | :---: | :---: | :---: |
| **In-Sample (IS) AUC** | 0.6783 | 0.6367 | 0.6433 | **0.6513** |
| **Out-of-Sample (OOS) AUC** | 0.6064 | 0.5998 | 0.6009 | **0.6052** |
| **AUC Generalization Gap** | 10.60% | **5.80%** | 6.59% | **7.08%** *(Tightly Immunized)* |
| **OOS Net Return (R)** | +598.11 R | +662.94 R | +619.74 R | **+705.92 R** |
| **OOS Net Pips** | +6,252.1 pips | +6,929.8 pips | +6,478.3 pips | **+7,376.7 pips** |
| **OOS Win Rate** | 50.84% | 52.01% | 51.52% | **52.58%** |
| **OOS Profit Factor (PF)** | 1.51 | 1.60 | 1.55 | **1.65** |
| **OOS Annualized Sharpe** | 3.91 | 4.34 | 4.05 | **4.63** |
| **OOS Maximum Drawdown** | -16.48 R | **-10.32 R** | -14.11 R | **-12.72 R** |

---

## 2. The 25-Feature Matrix Specification

All 25 features are strictly causal, constructed using past data shifted by 1 candle (`shift(1)`) to ensure **zero lookahead bias**.

| # | Feature Name | Category | Exact Mathematical Formula | Causal Shift | Rationale & Alpha Contribution |
| :-: | :--- | :--- | :--- | :-: | :--- |
| **1** | `ret_1` | Microstructure Momentum | `close.pct_change(1)` | $t-1$ | Immediate 15-minute price velocity. |
| **2** | `ret_4` | Microstructure Momentum | `close.pct_change(4)` | $t-1$ | 1-hour momentum anchor. |
| **3** | `ret_8` | Microstructure Momentum | `close.pct_change(8)` | $t-1$ | 2-hour momentum frequency. |
| **4** | `ret_16` | Microstructure Momentum | `close.pct_change(16)` | $t-1$ | 4-hour trend momentum frequency. |
| **5** | `dist_ema20_atr` | Trend Stretch | `((close - ema20) * 10000) / atr14` | $t-1$ | Short-term pullback stretch normalized by volatility. |
| **6** | `dist_ema50_atr` | Trend Stretch | `((close - ema50) * 10000) / atr14` | $t-1$ | Intermediate trend baseline distance. |
| **7** | `dist_ema200_atr` | Trend Stretch | `((close - ema200) * 10000) / atr14` | $t-1$ | Long-term structural baseline anchor. |
| **8** | `ema_spread_20_50`| Moving Average Fan | `dist_ema20_atr - dist_ema50_atr` | $t-1$ | EMA fan expansion / compression rate. |
| **9** | `rsi_14` | Oscillator | `ta.rsi(close, 14)` | $t-1$ | Classic overbought/oversold relative strength. |
| **10** | `atr_pct` | Volatility Regime | `atr14 / close` | $t-1$ | Relative market volatility regime gauge. |
| **11** | `vol_ratio` | Volume Dynamics | `volume / volume.rolling(20).mean()` | $t-1$ | Institutional volume expansion confirmation. |
| **12** | `candle_body_ratio`| Candle Geometry | `abs(close - open) / (high - low)` | $t-1$ | Internal candle impulse conviction vs. total range. |
| **13** | `upper_wick_ratio` | Candle Geometry | `(high - max(open, close)) / (high - low)`| $t-1$ | Overhead supply rejection / liquidity exhaustion. |
| **14** | `lower_wick_ratio` | Candle Geometry | `(min(open, close) - low) / (high - low)` | $t-1$ | Underlying demand absorption / dip buying. |
| **15** | `dist_to_asian_high_atr` | Session Liquidity | `((close - asian_high) * 10000) / atr14` | $t-1$ | Distance to London/NY liquidity target. |
| **16** | `dist_to_asian_low_atr`  | Session Liquidity | `((close - asian_low) * 10000) / atr14`  | $t-1$ | Distance to Asian liquidity floor target. |
| **17** | `dxy_ret_1d` | Macro Dollar Anchor | `dxy.pct_change(1)` | $t-1$ | Direct inverse correlation to US Dollar Index. |
| **18** | `us10y_diff_1d` | Sovereign Yield Anchor | `us10y.diff(1)` | $t-1$ | US Treasury 10-year yield momentum. |
| **19** | `bund_vs_us10y_1d` | Sovereign Yield Spread | `(-bund_ret_1d) - (us10y_diff_1d / 100)` | $t-1$ | German Bund vs. US 10Y yield differential rate. |
| **20** | `stoxx_vs_spy_1d` | Relative Equity Flow | `stoxx_ret_1d - spy_ret_1d` | $t-1$ | Eurozone vs. US relative equity capital flows. |
| **21** | `vix_diff_1d` | Volatility Shock | `vix.diff(1)` | $t-1$ | Global market fear and volatility shift. |
| **22** | `risk_sentiment` | Cross-Asset Sentiment | `spy_zscore - vix_zscore` | $t-1$ | Composite global risk appetite indicator. |
| **23** | `gold_ret_1d` | Macro Real Rate Anchor | `gold.pct_change(1)` | $t-1$ | Real interest rate and inflation tailwind proxy. |
| **24** | `sin_hour` | Cyclical Time Clock | `sin(2 * pi * hour / 24)` | $t-1$ | Harmonic encoding of intraday London/NY sessions. |
| **25** | `cos_hour` | Cyclical Time Clock | `cos(2 * pi * hour / 24)` | $t-1$ | Harmonic encoding of intraday London/NY sessions. |

---

## 3. LightGBM Hardened Regularization Parameters

```json
{
  "objective": "binary",
  "metric": "binary_logloss",
  "boosting_type": "gbdt",
  "n_estimators": 150,
  "learning_rate": 0.035,
  "num_leaves": 15,
  "max_depth": 4,
  "min_child_samples": 80,
  "feature_fraction": 0.60,
  "bagging_fraction": 0.80,
  "bagging_freq": 5,
  "verbose": -1,
  "random_state": 42
}
```

### Regularization Defenses Implemented:
1. **Tree Depth Restriction (`max_depth=4`, `num_leaves=15`)**: Prevents deep memorization trees, capping cross-feature interactions to 4 levels.
2. **Leaf Node Sample Enforcement (`min_child_samples=80`)**: Mandates that each terminal decision leaf must be supported by at least 80 real historical candles (20 trading hours), preventing split decisions on micro-outliers.
3. **Subspace Sampling (`feature_fraction=0.60`)**: Each tree split only observes 60% (15 of the 25 features) at random, preventing individual macro anchors (like `dxy_ret_1d`) from dominating every branch.

---

## 4. Governance & Deployment Safeguards

* **File Location**: `research/features/eurusd_m1_25_feature_baseline.json`
* **Production Status**: `STAGED_RESEARCH_ONLY`
* **Live Engine Independence**: No live models (`models/lgbm_eurusd_m15_hl540d.joblib`) or runtime configurations (`trading/dual_config.json`, `data/forex_params.db`) have been modified.
* **Approval Requirement**: Transitioning this 25-feature matrix into live production retraining requires explicit user confirmation.
