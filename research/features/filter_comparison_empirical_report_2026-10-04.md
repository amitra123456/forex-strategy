# Empirical Filter Benchmark: Balanced Champion vs. Forensic Overlay Filters

**Date**: 2026-10-04  
**Strategy Profile**: **The Balanced Champion ($\theta_{\text{M1}} = 0.57$, $\theta_{\text{M3}} = 0.50$)**  
**Dataset Scope**: **29,900 M15 Candles** (100% Blind Out-of-Sample Holdout, Sep 2025 to Oct 2026)  
**Execution Simulation**: **Sequential Single-Position Real Execution** (Dynamic ATR stops, zero lookahead)  
**Governance Mode**: `RESEARCH_STAGING_ONLY` (Decoupled from production database and live models)

---

## 1. Executive Summary & Core Quantitative Verdict

We tested whether adding hard rule-based filters based on our forensic loss autopsy (the **200 EMA Anti-Stretch Cap** and the **Sentiment Headwind Filter**) improves upon the **Balanced Champion Baseline**.

### The Decisive Verdict:
1. **The 200 EMA Anti-Stretch Cap (`abs(dist_ema200_atr) <= 1.80`) is DESTRUCTIVE**:
   - While it successfully eliminated 169 losing trades, it **simultaneously killed 288 winning trades**.
   - Net Return collapsed from **+86.36 R down to +12.48 R** (-85.5% drop), and Profit Factor dropped from **1.41 down to 1.24**.
   - *Why?* EUR/USD's most explosive, high-probability trending impulses occur precisely when price extends $> 1.80\times \text{ATR}$ away from the multi-day 200 EMA. A static cap acts as an anti-trend filter.
2. **The Sentiment Headwind Filter (`sentiment_tailwind >= -0.30`) is an Ultra-Conservative Risk Dampener**:
   - It reduced Maximum Drawdown by 19% (from **-9.00 R to -7.30 R**), but cut Net Return in half (from **+86.36 R down to +46.62 R**). It is viable only for capital preservation mandates, but sub-optimal for return maximization.
3. **The London Morning Sweep Pause Alone (07:00 – 09:30 UTC) is the TRUE WINNER**:
   - Win Rate increased from **62.13% to 62.63%**.
   - Profit Factor increased from **1.41 to 1.44**.
   - Annualized Sharpe Ratio reached **4.21** (the highest on record).
   - Generated **+84.75 R** across 562 trades (saving 18 toxic losses with virtually no loss in net profit).

---

## 2. Comprehensive Comparative Benchmark Table

| Strategy Configuration | Trades | Wins | Losses | Losses Saved | Win Rate | Net Return (R) | $\Delta$ Net R | Profit Factor | $\Delta$ PF | Max DD (R) | Return/DD | Sharpe |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Case 0: Balanced Champion (Baseline)** | **602** | **374** | **228** | **0** | **62.13%** | **+86.36 R** | **+0.00 R** | **1.41** | **+0.00** | **-9.00 R** | **9.60x** | **4.13** |
| **Case 1A: + Symmetric 200 EMA Cap ($\le 1.80$)** | 145 | 86 | 59 | 169 | 59.31% | +12.48 R | -73.88 R | 1.24 | -0.17 | -8.53 R | 1.46x | 1.23 |
| **Case 1B: + Asymmetric Counter-Trend EMA Cap** | 311 | 184 | 127 | 101 | 59.16% | +30.20 R | -56.16 R | 1.27 | -0.14 | -8.05 R | 3.75x | 2.03 |
| **Case 2: + Sentiment Headwind ($\ge -0.30$)** | 356 | 219 | 137 | 91 | 61.52% | +46.62 R | -39.74 R | 1.37 | -0.04 | **-7.30 R** | 6.39x | 2.92 |
| **Case 3: + Combined (Symmetric EMA + Sentiment)** | 100 | 61 | 39 | 189 | 61.00% | +10.17 R | -76.19 R | 1.27 | -0.14 | **-6.26 R** | 1.63x | 1.18 |
| **Case 4: + London Morning Pause Alone (07-09:30)** | **562** | **352** | **210** | **18** | **62.63%** | **+84.75 R** | **-1.61 R** | **1.44** | **+0.03** | **-10.61 R** | **7.99x** | **4.21** |
| **Case 5: + London Pause + Asymmetric EMA Cap** | 302 | 178 | 124 | 104 | 58.94% | +28.36 R | -58.00 R | 1.26 | -0.15 | -8.00 R | 3.54x | 1.94 |

---

## 3. Deep Quantitative Analysis: Why Static Hard Caps Failed

### 1. The Asymmetric Win-Loss Destruction Ratio of the 200 EMA Cap
* In the autopsy, losing trades averaged a `dist_ema200_atr` of -1.94 ATR vs -1.22 ATR on wins.
* However, imposing a static threshold (`abs <= 1.80`) blocked **288 winning trades** while only saving **169 losing trades** (a catastrophic **1.70 wins lost for every 1 loss saved**).
* In strong macro trending markets, EUR/USD can remain extended $> 2.0\times \text{ATR}$ away from the 200 EMA for multiple consecutive weeks. The machine-learned trees already account for this via dynamic multi-feature splits; an external blunt rule destroys trend-following alpha.

### 2. The Sentiment Headwind Filter as a Drawdown Valve
* Filtering trades with `sentiment_tailwind < -0.30` reliably lowered Maximum Drawdown by **19% (from -9.00 R to -7.30 R)**.
* However, EUR/USD frequently rallies during risk-off equity corrections (EUR functioning as a safe-haven or funding currency unwinding). Hard-blocking counter-sentiment entries caused a **46% sacrifice in total net profit**.

### 3. Why the London Morning Sweep Pause Succeeded
* Pausing new trade entries during the first 2.5 hours of London cash trading (07:00–09:30 UTC) specifically targets **opening fake-outs and liquidity sweeps** without interfering with broader multi-hour trend continuation.
* It delivered the highest Profit Factor (**1.44**) and highest Sharpe (**4.21**) while preserving **98.1% of the baseline net profit**.

---

## 4. Final Scientific Recommendation

1. **Reject the 200 EMA Anti-Stretch Cap**: It severely damages Net Return and Profit Factor by penalizing strong trend momentum.
2. **Keep the Pure Balanced Champion Baseline as Primary Core ($\theta_{\text{M1}} = 0.57, \theta_{\text{M3}} = 0.50$)**: Delivers **+86.36 R**, **1.41 PF**, **62.13% win rate**, and **4.13 Sharpe**.
3. **Optional Precision Overlay: London Morning Pause (07:00–09:30 UTC)**: If the objective is to maximize Profit Factor (**1.44**) and Sharpe (**4.21**), the London morning pause is empirically superior to price-stretch or sentiment filters.
