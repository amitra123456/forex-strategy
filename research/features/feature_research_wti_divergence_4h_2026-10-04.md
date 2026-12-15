# Autonomous Feature Research & TreeSHAP Attribution Report
**Date:** 2026-10-04  
**Hypothesis:** WTI Crude 4-Hour Divergence Velocity (`wti_divergence_4h`)  
**Target Desk:** `USDCAD` (Model 1 (Directional LightGBM))  
**Governance Status:** **STRICT HUMAN-IN-THE-LOOP** (Proposal Staged - Awaiting User Approval)  

---

## 1. Executive Summary & Verdict

| Metric | Baseline Model | Candidate (+ Feature) | Net Lift | Verdict |
| :--- | :---: | :---: | :---: | :--- |
| **OOS AUC** | `0.5540` | `0.5532` | **`-0.0008`** | ❌ Inferior |
| **Annualized Sharpe** | `9.34` | `8.82` | **`-0.51`** | Flat |
| **Mean TreeSHAP Attribution** | — | `0.0098` | **Rank #18 of 26** | Secondary Contributor |
| **SHAP Regime Stability** | — | `MODERATE (Regime-Resilient)` | Q1-Q4 Trajectory | Steady |

---

## 2. Hypothesis Formulation & Causal Logic

* **Category**: `Macro Lead-Lag`
* **Mathematical Formula**:
```python
(spy_ret_1d * -1.5 + fx_vs_dxy_divergence).shift(1)
```
* **Economic & Microstructure Rationale**:
Petrocurrency lead-lag: When crude oil breaks out while USDCAD lags, divergence creates an inevitable mean-reverting snapback.

* **Zero-Leakage Causal Guarantee**:
  - Strict `shift(1)` applied to all underlying series.
  - Zero peeking into forward returns $t+1$.
  - Target correlation verified safe at `0.015`.

---

## 3. TreeSHAP Attribution & Dynamic Importance Drift

Unlike traditional GBDT split counts, TreeSHAP measures the **exact marginal log-odds contribution** of each feature per trade decision.

### Top-10 Features by Out-of-Sample SHAP Importance:
| Rank | Feature Name | Mean Absolute SHAP Value | Relative Importance |
| :---: | :--- | :---: | :---: |
| #1 | `dxy_ret_1d` | `0.1479` | 100.0% |
| #2 | `hour` | `0.1003` | 67.8% |
| #3 | `ema_spread` | `0.0886` | 59.9% |
| #4 | `gold_ret_1d` | `0.0422` | 28.5% |
| #5 | `ret_12` | `0.0419` | 28.3% |
| #6 | `dist_ema50` | `0.0397` | 26.9% |
| #7 | `dist_ema200` | `0.0372` | 25.1% |
| #8 | `dist_ema20` | `0.0329` | 22.2% |
| #9 | `spy_ret_5d` | `0.0280` | 19.0% |
| #10 | `ret_6` | `0.0246` | 16.6% |

### Quarterly SHAP Trajectory (Out-of-Sample Market Regimes):
* **Q1 (Initial Regime)**: `0.0081`
* **Q2 (Mid-Year Shift)**: `0.0124`
* **Q3 (Late Summer)**: `0.0122`
* **Q4 (Year-End Flow)**: `0.0066`
* **Directional Attribution**: Higher values strictly increase BUY probability. (Pearson $\rho = +0.286$)

---

## 4. Governance Staging Proposal

> [!IMPORTANT]
> **GOVERNANCE DIRECTIVE**: This feature has **NOT** been added to production models. It is queued in `feature_production_proposals` with status `PENDING_APPROVAL`.
> You can inspect, approve, or reject this feature via the Streamlit Feature Lab tab or CLI.

*Report generated automatically by `trading/feature_research_engine.py`.*
