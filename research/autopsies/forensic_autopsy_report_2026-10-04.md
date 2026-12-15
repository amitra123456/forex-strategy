# Automated Trade Loss Autopsy & Forensic Diagnostics Report
**Date:** 2026-10-04  
**Scope:** Closed Trading Positions (Last 14 Days)  
**Governance Protocol:** **STRICT HUMAN-IN-THE-LOOP** (Zero autonomous policy changes)  
**Total Losses Analyzed:** 35 Trades | **Net Loss:** $-3,102.13 (-30.65R)  

---

## 1. Executive Summary & Failure Mode Distribution

The automated forensic engine analyzed all completed losing round-trips from MT5 deal history and classified root failure causes:

| Failure Classification | Trade Count | Percentage | Primary Risk Driver |
| :--- | :---: | :---: | :--- |
| **`STATISTICAL_STOP`** | **30** | 85.7% | Categorized by market liquidity & time | 
| **`ROLLOVER_LIQUIDITY_DRAIN`** | **3** | 8.6% | Categorized by market liquidity & time | 
| **`US_MACRO_NEWS_PAUSE`** | **2** | 5.7% | Categorized by market liquidity & time | 

---

## 2. Policy Recommendations Awaiting Human Approval

> [!IMPORTANT]
> **GOVERNANCE DIRECTIVE**: None of the following policy changes have been applied. They are stored in `data/forex_params.db` with status `PENDING_APPROVAL` and will only execute upon your explicit approval via the Streamlit Forensic Dashboard or CLI.

### 🛡️ Proposal: Harden Daily Rollover Spread Blackout (21:00-22:00 UTC)
* **Target Symbol & Engine**: `PORTFOLIO` (All Desks)
* **Issue Detected**: 3 trades across ['GBPUSD', 'XAUUSD', 'AUDUSD'] stopped out during 21:00-22:00 UTC rollover (-2.29R / -$271.37 lost).
* **Proposed Parameter Update**:
```json
{
  "ENABLE_NY_CLOSE_SHIELD": true,
  "ROLLOVER_START_UTC": 21,
  "ROLLOVER_END_UTC": 22
}
```
* **Current Config Setting**:
```json
{
  "ENABLE_NY_CLOSE_SHIELD": false
}
```
* **Quantitative Rationale**: Widening interbank spreads during the 5:00 PM NY settlement window consistently penetrate stop levels across currency pairs. Restricting new order entry during hour 21 eliminates this recurring vulnerability.
* **Status**: `🟡 PENDING_APPROVAL (Awaiting User Consent)`

---
### 🛡️ Proposal: Enforce US Morning High-Impact Data Pause (14:00-15:00 UTC)
* **Target Symbol & Engine**: `USD-PAIRS` (Core Momentum & Swing)
* **Issue Detected**: 2 trades in ['AUDNZD'] suffered stops during 14:00 UTC economic data releases (-1.09R lost).
* **Proposed Parameter Update**:
```json
{
  "ENABLE_US_NEWS_PAUSE": true,
  "NEWS_PAUSE_START_UTC": 14,
  "NEWS_PAUSE_END_UTC": 15
}
```
* **Current Config Setting**:
```json
{
  "ENABLE_US_NEWS_PAUSE": false
}
```
* **Quantitative Rationale**: US 10:00 AM EDT economic releases (EIA Oil, CPI, NFP, BOC) create violent two-way whipsaws that violate momentum trends.
* **Status**: `🟡 PENDING_APPROVAL (Awaiting User Consent)`

---
## 3. Individual Trade Forensic Diagnostic Cards (Recent 15 Losses)

| Pos # | Pair | Side | Open Time (UTC) | Close Time (UTC) | PnL ($) | R-Multiple | Exit Reason | Slippage | Failure Cause |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `58640680277` | **XAUUSD** | BUY | 09-28T01:47 | 09-28T03:31 | $-107.66 | -1.00R | `STOP_LOSS` | 0.0p | `STATISTICAL_STOP` |
| `58659064166` | **XAUUSD** | BUY | 09-28T17:50 | 09-28T17:50 | $-3.68 | -0.61R | `MANUAL_CLOSE` | 0.0p | `STATISTICAL_STOP` |
| `58663158330` | **XAUUSD** | BUY | 09-28T21:00 | 09-29T01:00 | $-110.73 | -1.00R | `STOP_LOSS` | 0.0p | `ROLLOVER_LIQUIDITY_DRAIN` |
| `58665039503` | **USDCAD** | SELL | 09-29T01:15 | 09-29T03:05 | $-71.99 | -1.00R | `STOP_LOSS` | 0.0p | `STATISTICAL_STOP` |
| `58665309555` | **USDJPY** | SELL | 09-29T02:15 | 09-29T03:46 | $-101.89 | -1.00R | `STOP_LOSS` | 0.0p | `STATISTICAL_STOP` |
| `58665527778` | **EURJPY** | BUY | 09-29T03:00 | 09-29T04:03 | $-116.28 | -1.00R | `STOP_LOSS` | 0.0p | `STATISTICAL_STOP` |
| `58681473470` | **EURUSD** | BUY | 09-29T19:35 | 09-29T19:58 | $-102.51 | -1.00R | `STOP_LOSS` | 0.0p | `STATISTICAL_STOP` |
| `58684144430` | **XAUUSD** | SELL | 09-29T22:00 | 09-30T01:00 | $-91.50 | -1.00R | `STOP_LOSS` | 0.0p | `STATISTICAL_STOP` |
| `58689117206` | **EURUSD** | SELL | 09-30T09:00 | 09-30T09:26 | $-103.00 | -1.00R | `STOP_LOSS` | 0.0p | `STATISTICAL_STOP` |
| `58689805110` | **GBPUSD** | SELL | 09-30T09:50 | 09-30T10:13 | $-102.00 | -1.00R | `STOP_LOSS` | 0.0p | `STATISTICAL_STOP` |
| `58690330465` | **GBPUSD** | SELL | 09-30T10:14 | 09-30T12:57 | $-100.04 | -1.00R | `STOP_LOSS` | 0.0p | `STATISTICAL_STOP` |
| `58690978342` | **EURUSD** | SELL | 09-30T10:49 | 09-30T11:58 | $-101.76 | -1.00R | `STOP_LOSS` | 0.0p | `STATISTICAL_STOP` |
| `58692417840` | **EURUSD** | SELL | 09-30T12:00 | 09-30T15:30 | $-100.17 | -1.00R | `STOP_LOSS` | 0.0p | `STATISTICAL_STOP` |
| `58693653232` | **GBPUSD** | SELL | 09-30T12:58 | 09-30T15:30 | $-99.50 | -1.00R | `STOP_LOSS` | 0.0p | `STATISTICAL_STOP` |
| `58697601800` | **AUDNZD** | BUY | 09-30T15:45 | 09-30T16:28 | $-56.59 | -1.00R | `STOP_LOSS` | 0.0p | `US_MACRO_NEWS_PAUSE` |

---

### Individual Trade Deep-Dive Cards

#### Position #58640680277 (XAUUSD BUY)
* **Engine**: Magic 123456
* **Entry Price**: 4259.98 -> **Exit Price**: 4244.6 (Nominal SL: 4244.6)
* **PnL**: $-107.66 (-1.00R) | **Bars Held**: 6 bars
* **Trading Session**: Tokyo Post-Fix Drift (01:00-02:30 UTC)
* **Slippage**: 0.0 pips
* **Diagnostic Root Cause**: Standard statistical stop-loss within calibrated ATR risk boundaries. Setup followed entry rules but encountered ordinary price fluctuation.
* **External Context**: Closed via MT5 deal #58259906887 [[sl 4244.60]]


#### Position #58659064166 (XAUUSD BUY)
* **Engine**: Magic 123456
* **Entry Price**: 4118.73 -> **Exit Price**: 4117.81 (Nominal SL: 0.0)
* **PnL**: $-3.68 (-0.61R) | **Bars Held**: 1 bars
* **Trading Session**: NY Afternoon Session (16:00-21:00 UTC)
* **Slippage**: 0.0 pips
* **Diagnostic Root Cause**: Standard statistical stop-loss within calibrated ATR risk boundaries. Setup followed entry rules but encountered ordinary price fluctuation.
* **External Context**: Closed via MT5 deal #58276775732 [ANT_FOREX Manual Close]


#### Position #58663158330 (XAUUSD BUY)
* **Engine**: Magic 123456
* **Entry Price**: 4134.39 -> **Exit Price**: 4112.37 (Nominal SL: 4112.37)
* **PnL**: $-110.73 (-1.00R) | **Bars Held**: 15 bars
* **Trading Session**: Daily Rollover / NY Close (21:00-22:00 UTC)
* **Slippage**: 0.0 pips
* **Diagnostic Root Cause**: Trade occurred during the 21:00-22:00 UTC NY Close rollover break when interbank liquidity drains and spreads spike.
* **External Context**: Closed via MT5 deal #58282477640 [[sl 4112.37]]


#### Position #58665039503 (USDCAD SELL)
* **Engine**: Magic 123456
* **Entry Price**: 1.41733 -> **Exit Price**: 1.4181599999999999 (Nominal SL: 1.41816)
* **PnL**: $-71.99 (-1.00R) | **Bars Held**: 7 bars
* **Trading Session**: Tokyo Post-Fix Drift (01:00-02:30 UTC)
* **Slippage**: 0.0 pips
* **Diagnostic Root Cause**: Standard statistical stop-loss within calibrated ATR risk boundaries. Setup followed entry rules but encountered ordinary price fluctuation.
* **External Context**: Closed via MT5 deal #58283100313 [[sl 1.41816]]


#### Position #58665309555 (USDJPY SELL)
* **Engine**: Magic 123456
* **Entry Price**: 157.419 -> **Exit Price**: 157.526 (Nominal SL: 157.526)
* **PnL**: $-101.89 (-1.00R) | **Bars Held**: 6 bars
* **Trading Session**: Tokyo Post-Fix Drift (01:00-02:30 UTC)
* **Slippage**: 0.0 pips
* **Diagnostic Root Cause**: Standard statistical stop-loss within calibrated ATR risk boundaries. Setup followed entry rules but encountered ordinary price fluctuation.
* **External Context**: Closed via MT5 deal #58283427181 [[sl 157.526]]


#### Position #58665527778 (EURJPY BUY)
* **Engine**: Magic 123456
* **Entry Price**: 178.915 -> **Exit Price**: 178.788 (Nominal SL: 178.788)
* **PnL**: $-116.28 (-1.00R) | **Bars Held**: 4 bars
* **Trading Session**: Asian Session (22:00-07:00 UTC)
* **Slippage**: 0.0 pips
* **Diagnostic Root Cause**: Standard statistical stop-loss within calibrated ATR risk boundaries. Setup followed entry rules but encountered ordinary price fluctuation.
* **External Context**: Closed via MT5 deal #58283593264 [[sl 178.788]]


#### Position #58681473470 (EURUSD BUY)
* **Engine**: Magic 123456
* **Entry Price**: 1.1329500000000001 -> **Exit Price**: 1.13142 (Nominal SL: 1.13142)
* **PnL**: $-102.51 (-1.00R) | **Bars Held**: 1 bars
* **Trading Session**: NY Afternoon Session (16:00-21:00 UTC)
* **Slippage**: 0.0 pips
* **Diagnostic Root Cause**: Standard statistical stop-loss within calibrated ATR risk boundaries. Setup followed entry rules but encountered ordinary price fluctuation.
* **External Context**: Closed via MT5 deal #58299024624 [[sl 1.13142]]


#### Position #58684144430 (XAUUSD SELL)
* **Engine**: Magic 123456
* **Entry Price**: 4170.71 -> **Exit Price**: 4193.54 (Nominal SL: 4193.54)
* **PnL**: $-91.50 (-1.00R) | **Bars Held**: 11 bars
* **Trading Session**: Asian Session (22:00-07:00 UTC)
* **Slippage**: 0.0 pips
* **Diagnostic Root Cause**: Standard statistical stop-loss within calibrated ATR risk boundaries. Setup followed entry rules but encountered ordinary price fluctuation.
* **External Context**: Closed via MT5 deal #58302093449 [[sl 4193.54]]

---
*Report generated automatically by `trading/autopsy_engine.py`.*
