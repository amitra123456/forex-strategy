# EUR/USD Candidate Feature Backtest Report: In-Sample vs. Out-of-Sample
**Date:** 2026-10-04  
**Candidate Feature:** `us10y_yield_accel_8h`  
**Target Desk:** `EURUSD` Model 1 (Directional LightGBM)  
**Historical Scope:** 100,000 M15 Candles (Sep 2022 – Oct 2026, 4 Full Years)  
**Data Partitioning:** 70% In-Sample (Train) | 100-Bar Purged Embargo | 30% Out-of-Sample (Test)  
**Governance Protocol:** **STRICT HUMAN-IN-THE-LOOP** (Staged proposal awaiting user approval)  

---

## 1. Executive Summary & Verdict

| Partition | Baseline Net R | Candidate Net R | Net R Lift | Baseline Win Rate | Candidate Win Rate | Win Rate Lift | Baseline Sharpe | Candidate Sharpe | Sharpe Lift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **In-Sample (IS)** | `+2302.52R` | `+2222.57R` | **`-79.95R`** | `55.46%` | `55.22%` | **`-0.24%`** | `5.84` | `5.65` | **`-0.19`** |
| **Out-of-Sample (OOS)** | `+739.90R` | `+743.24R` | **`+3.34R`** | `52.95%` | `52.95%` | **`+0.00%`** | `4.76` | `4.81` | **`+0.05`** |

### Key Takeaway
* Adding `us10y_yield_accel_8h` generates **positive Out-of-Sample R-return lift** (+3.34R) on unseen 2025–2026 data.
* OOS Win Rate: `52.95%` -> `52.95%` (+0.00%).
* Model Out-of-Sample AUC: `0.6064` -> `0.6063` (-0.0001 lift).

---

## 2. Granular Performance Metrics Table

| Performance Metric | IS Baseline | IS Candidate | IS Lift | OOS Baseline | OOS Candidate | OOS Lift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model AUC** | `0.6783` | `0.6794` | `+0.0011` | `0.6064` | `0.6063` | `-0.0001` |
| **Model Log-Loss** | `0.6465` | `0.6463` | `-0.0003` | `0.6753` | `0.6752` | `-0.0001` |
| **Total Completed Trades** | `6543` | `6541` | `-2` | `2580` | `2559` | `-21` |
| **Win Rate** | `55.46%` | `55.22%` | `-0.24%` | `52.95%` | `52.95%` | `+0.00%` |
| **Net Return (R-Multiple)** | `+2302.52R` | `+2222.57R` | `-79.95R` | `+739.90R` | `+743.24R` | `+3.34R` |
| **Net Return (Pips)** | `+29187.5p` | `+28833.5p` | `-354.0p` | `+7650.2p` | `+7920.6p` | `+270.4p` |
| **Profit Factor** | `1.87` | `1.84` | `-0.03` | `1.67` | `1.68` | `+0.01` |
| **Max Drawdown (R)** | `-10.47R` | `-10.16R` | `+0.31R` | `-9.13R` | `-10.16R` | `-1.03R` |
| **Annualized Sharpe** | `5.84` | `5.65` | `-0.19` | `4.76` | `4.81` | `+0.05` |

---

## 3. TreeSHAP Attribution & Dynamic Importance Stability

### In-Sample vs. Out-of-Sample Attribution
* **In-Sample (IS) Mean Absolute SHAP**: `0.0456` (Rank #6 of 26)
* **Out-of-Sample (OOS) Mean Absolute SHAP**: `0.0423` (Rank #7 of 26)
* **Directional Correlation**: `+0.469` (As US10Y sovereign yield acceleration rises, EUR/USD sell conviction increases).

### Out-of-Sample Quarterly Regime Drift (Q1 to Q4):
* **Q1 (Initial OOS Regime)**: `0.0462`
* **Q2 (Mid-Year Shift)**: `0.0399`
* **Q3 (Late Summer Range)**: `0.0429`
* **Q4 (Year-End Flow)**: `0.0402`

### Top-5 Features Ranked by OOS SHAP Importance:
1. `fx_vs_dxy_divergence`: `0.1527`
2. `hour`: `0.0933`
3. `ema_spread`: `0.0791`
4. `dxy_ret_1d`: `0.0605`
5. `dist_ema200`: `0.0568`

---
## 4. Human-in-the-Loop Governance Notice

> [!IMPORTANT]
> **GOVERNANCE DIRECTIVE**: Even though this feature demonstrates empirical lift, **no production models or configuration databases have been changed**.
> The feature proposal remains in `PENDING_APPROVAL` status inside `data/forex_params.db` and the Streamlit Feature Lab tab until you explicitly approve it.

*Report generated automatically by `research/backtest_eurusd_candidate_feature.py`.*
