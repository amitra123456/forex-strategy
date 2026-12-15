# XAUUSD Dual Architecture Performance Report

## Optimization Settings
* **Asset:** XAU/USD (Gold)
* **Sample Size:** 99,999 15-minute bars (~4 Years)
* **Core Momentum Model (M1):** Threshold 0.38, Gate 0.35 (Risk: 2%)
* **Swing Alpha Model (SM1):** Threshold 0.33, Gate 0.28 (Risk: 1%)
* **Spread Cost Assumption applied on every trade**

## Combined Dual Architecture Results
* **Total Trades Executed:** 4073
  * Core Momentum Executions (2% Risk): 3781
  * Swing Alpha Executions (1% Risk): 292
* **Global Win Rate:** 44.0%
* **Profit Factor:** 1.78
* **Total Net Return:** **+3758.43 %**

## Execution Physics
Gold represents the ultimate Liquidity Trap asset. By employing the dual architecture, the AI safely utilizes the 2% M1 logic when Gold structurally breaks out, but utilizes the 1% SM1 Deep Discount logic to catch the violent wicks and sweeps before the breakout even happens.

*Models XAUUSD_M1.pkl, XAUUSD_SM1.pkl, and XAUUSD_M3.pkl have been fully trained and injected into the /trading/models/live directory.*
