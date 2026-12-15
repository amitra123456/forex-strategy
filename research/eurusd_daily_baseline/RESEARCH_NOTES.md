# EUR/USD Daily Two-Model System (Baseline V1)
**Status:** Archived as Research
**Date:** September 2026

## Overview
This folder contains the baseline implementation of the EUR/USD Two-Model Trading System, as specified in `EURUSD_Two_Model_Build_Guide.md`. 
It separates the trading logic into two distinct machine learning models:
1. **Alpha Model (LightGBM):** Predicts 5-day directional returns using fast features (momentum, short-term vol, broad dollar).
2. **Gate Model (Logistic/LightGBM):** Acts as a meta-labeling filter, predicting if the Alpha model's trade will hit a 1.5 ATR Take-Profit before a 1.0 ATR Stop-Loss, using slow macro features (Rate spreads, VIX, Brent, Volatility compression regimes).

## Architecture & Codebase
* `scripts/eurusd_data_pull.py`: Connects to MetaTrader 5 (15 years of D1 data) and FRED API (US 2Y/10Y, Broad USD, VIX, Brent). Enforces strict Point-in-Time 1-day lags for macro data.
* `scripts/eurusd_feature_builder.py`: Computes 36 alpha and gate features including dead-zone labels and the April 2026 volatility compression proxies.
* `scripts/eurusd_alpha_model.py`: Uses Purged Walk-Forward CV (5-day embargo) to train LightGBM and output Out-Of-Sample (OOS) probabilities.
* `scripts/eurusd_gate_model.py`: Generates Triple-Barrier meta-labels (1.5 TP / 1.0 SL / 5-day horizon) purely on Alpha OOS signals, trains the Gate model on macro features, and outputs dynamic sizing.

## Quantitative Findings
1. **The Threshold Problem:** The originally specified 0.55 absolute probability threshold for the Alpha model was too restrictive (only generated 26 trades in 10 years). Lowering the trigger threshold to 0.40 yielded an optimal ~4.5 setups per month.
2. **The Base Rate Reality:** The raw Alpha model operating on Daily momentum features produced a **24.9% Base Win Rate** against the strict 1.5x TP / 1.0x SL barrier.
3. **Gate Model Filtering:** The Gate model successfully learned the toxic environments. It blocked 56% of setups and raised the win rate of approved trades to **26.1%** (while rejected trades fell to 22.3%).
4. **Conclusion:** While the Two-Model architecture and Gate filtering mechanics work flawlessly, the underlying Daily feature set does not possess enough directional edge in modern EUR/USD markets to achieve a positive expectancy under a 1.5:1 Risk/Reward ratio (which requires a >40% win rate).

## Path Forward (Production Goal: 4-7% Monthly)
To build a model capable of the 4-7% monthly return target, the production system must pivot to **Intraday Microstructure Alpha**. 
Daily moving averages and momentum are too slow. Future iterations will inject:
* **London Open / NY Session Liquidity Sweeps** (H1/M15 timeframe).
* **Options Event Premium** (crush around CPI/ECB).
* **Fair Value Gaps (FVG)** and microstructure imbalances.
