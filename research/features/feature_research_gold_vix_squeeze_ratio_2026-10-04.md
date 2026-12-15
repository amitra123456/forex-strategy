# Autonomous Feature Research & TreeSHAP Attribution Report
**Date:** 2026-10-04  
**Hypothesis:** Gold Bullion vs VIX Real Rate Squeeze (`gold_vix_squeeze_ratio`)  
**Target Desk:** `XAUUSD` (Model 1 (Directional LightGBM))  
**Governance Status:** **STRICT HUMAN-IN-THE-LOOP** (Proposal Staged - Awaiting User Approval)  

---

## 1. Executive Summary & Verdict

| Metric | Baseline Model | Candidate (+ Feature) | Net Lift | Verdict |
| :--- | :---: | :---: | :---: | :--- |
| **OOS AUC** | `0.6095` | `0.6088` | **`-0.0007`** | ❌ Inferior |
| **Annualized Sharpe** | `15.31` | `14.64` | **`-0.68`** | Flat |
| **Mean TreeSHAP Attribution** | — | `0.1171` | **Rank #2 of 26** | 🔥 Top-Tier Alpha Driver |
| **SHAP Regime Stability** | — | `HIGH_STABLE (Expanding Alpha)` | Q1-Q4 Trajectory | Steady |

---

## 2. Hypothesis Formulation & Causal Logic

* **Category**: `Macro Safe-Haven Elasticity`
* **Mathematical Formula**:
```python
(gold_ret_1d / (vix_diff_1d.abs() + 0.1)).shift(1)
```
* **Economic & Microstructure Rationale**:
Gold upside acceleration when volatility remains suppressed signals strong institutional central-bank accumulation.

* **Zero-Leakage Causal Guarantee**:
  - Strict `shift(1)` applied to all underlying series.
  - Zero peeking into forward returns $t+1$.
  - Target correlation verified safe at `0.093`.

---

## 3. TreeSHAP Attribution & Dynamic Importance Drift

Unlike traditional GBDT split counts, TreeSHAP measures the **exact marginal log-odds contribution** of each feature per trade decision.

### Top-10 Features by Out-of-Sample SHAP Importance:
| Rank | Feature Name | Mean Absolute SHAP Value | Relative Importance |
| :---: | :--- | :---: | :---: |
| #1 | `gold_ret_1d` | `0.1999` | 100.0% |
| #2 | **`gold_vix_squeeze_ratio`** 🌟 | `0.1171` | 58.6% |
| #3 | `ema_spread` | `0.0824` | 41.2% |
| #4 | `dist_ema50` | `0.0809` | 40.5% |
| #5 | `dist_ema200` | `0.0494` | 24.7% |
| #6 | `hour` | `0.0393` | 19.6% |
| #7 | `dist_ema20` | `0.0354` | 17.7% |
| #8 | `vol_ratio` | `0.0249` | 12.5% |
| #9 | `spy_ret_1d` | `0.0242` | 12.1% |
| #10 | `ret_3` | `0.0236` | 11.8% |

### Quarterly SHAP Trajectory (Out-of-Sample Market Regimes):
* **Q1 (Initial Regime)**: `0.1151`
* **Q2 (Mid-Year Shift)**: `0.1102`
* **Q3 (Late Summer)**: `0.1219`
* **Q4 (Year-End Flow)**: `0.1213`
* **Directional Attribution**: Higher values strictly increase BUY probability. (Pearson $\rho = +0.698$)

---

## 4. Governance Staging Proposal

> [!IMPORTANT]
> **GOVERNANCE DIRECTIVE**: This feature has **NOT** been added to production models. It is queued in `feature_production_proposals` with status `PENDING_APPROVAL`.
> You can inspect, approve, or reject this feature via the Streamlit Feature Lab tab or CLI.

*Report generated automatically by `trading/feature_research_engine.py`.*
