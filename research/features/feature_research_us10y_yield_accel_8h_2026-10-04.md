# Autonomous Feature Research & TreeSHAP Attribution Report
**Date:** 2026-10-04  
**Hypothesis:** US10Y Yield Acceleration Momentum (`us10y_yield_accel_8h`)  
**Target Desk:** `EURUSD` (Model 1 (Directional LightGBM))  
**Governance Status:** **STRICT HUMAN-IN-THE-LOOP** (Proposal Staged - Awaiting User Approval)  

---

## 1. Executive Summary & Verdict

| Metric | Baseline Model | Candidate (+ Feature) | Net Lift | Verdict |
| :--- | :---: | :---: | :---: | :--- |
| **OOS AUC** | `0.5958` | `0.5993` | **`+0.0035`** | ✅ Alpha Accretive |
| **Annualized Sharpe** | `15.02` | `14.35` | **`-0.67`** | Flat |
| **Mean TreeSHAP Attribution** | — | `0.0201` | **Rank #14 of 26** | Secondary Contributor |
| **SHAP Regime Stability** | — | `MODERATE (Regime-Resilient)` | Q1-Q4 Trajectory | Steady |

---

## 2. Hypothesis Formulation & Causal Logic

* **Category**: `Sovereign Carry Flow`
* **Mathematical Formula**:
```python
(us10y_diff_1d.diff(8) - dxy_ret_1d).shift(1)
```
* **Economic & Microstructure Rationale**:
Transatlantic sovereign bond yield velocity acts as an institutional forward lead for cross-border currency allocation.

* **Zero-Leakage Causal Guarantee**:
  - Strict `shift(1)` applied to all underlying series.
  - Zero peeking into forward returns $t+1$.
  - Target correlation verified safe at `0.001`.

---

## 3. TreeSHAP Attribution & Dynamic Importance Drift

Unlike traditional GBDT split counts, TreeSHAP measures the **exact marginal log-odds contribution** of each feature per trade decision.

### Top-10 Features by Out-of-Sample SHAP Importance:
| Rank | Feature Name | Mean Absolute SHAP Value | Relative Importance |
| :---: | :--- | :---: | :---: |
| #1 | `fx_vs_dxy_divergence` | `0.1618` | 100.0% |
| #2 | `ema_spread` | `0.1285` | 79.4% |
| #3 | `dxy_ret_1d` | `0.1189` | 73.5% |
| #4 | `hour` | `0.0535` | 33.0% |
| #5 | `rsi_14` | `0.0470` | 29.0% |
| #6 | `dist_ema50` | `0.0348` | 21.5% |
| #7 | `vol_ratio` | `0.0330` | 20.4% |
| #8 | `ret_12` | `0.0308` | 19.0% |
| #9 | `us10y_diff_1d` | `0.0287` | 17.7% |
| #10 | `candle_body_ratio` | `0.0261` | 16.1% |

### Quarterly SHAP Trajectory (Out-of-Sample Market Regimes):
* **Q1 (Initial Regime)**: `0.0212`
* **Q2 (Mid-Year Shift)**: `0.0200`
* **Q3 (Late Summer)**: `0.0189`
* **Q4 (Year-End Flow)**: `0.0204`
* **Directional Attribution**: Higher values strictly increase SELL probability. (Pearson $\rho = -0.474$)

---

## 4. Governance Staging Proposal

> [!IMPORTANT]
> **GOVERNANCE DIRECTIVE**: This feature has **NOT** been added to production models. It is queued in `feature_production_proposals` with status `PENDING_APPROVAL`.
> You can inspect, approve, or reject this feature via the Streamlit Feature Lab tab or CLI.

*Report generated automatically by `trading/feature_research_engine.py`.*
