# EUR/USD Session Feature Study: The Clock vs. Alpha Dilemma
**Directory**: `research/session_feature_study/`  
**Status**: Completed & Archived (Isolated Lab Research)

## Overview
Compares Model 1 directional classifiers on EUR/USD:
1. `models/model_A_baseline.joblib`: 25 features including raw integer `hour`.
2. `models/model_B_session_only.joblib`: 21 features with raw `hour` removed.
3. `models/model_C_recommended.joblib`: 28 features replacing raw `hour` with continuous cyclical harmonics ($\sin / \cos$), relative volatility expansion ($\text{ATR}_{14} / \text{ATR}_{96}$), volume momentum, and session phase flags.

## Results Summary (2026 Walk-Forward Out-of-Sample)
* **Model A (Raw Hour)**: 63.6% Win Rate, 2.26 PF, +3,138.7 pips, Max DD: 155.1 pips.
* **Model B (No Hour)**: 62.4% Win Rate, 2.23 PF, +2,935.1 pips, Max DD: 149.1 pips.
* **Model C (Cyclic + Microstructure)**: 62.4% Win Rate, 2.20 PF, +3,069.8 pips, **Max DD: 139.1 pips (-10.3% risk)**.

See full metrics in `results.json` and artifact `eurusd_session_feature_ab_study.md`.
