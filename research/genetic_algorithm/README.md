# Genetic Algorithm Research Sandbox (ANT_FOREX)

This package contains an isolated, decoupled **Genetic Algorithm (GA) Parameter Optimizer** designed to explore and identify optimal parameter configurations for Forex multi-model trading systems without touching or interfering with the production trading environment.

---

## 1. Directory Structure

```
research/genetic_algorithm/
├── __init__.py           # Package marker
├── chromosome.py         # Gene bounds, chromosome encoding, BLX-alpha crossover, Gaussian mutation
├── evaluator.py          # Precomputed ML stream loader & ultra-fast NumPy backtest engine
├── ga_engine.py          # Evolutionary loop, tournament selection, elitism, telemetry
├── run_experiment.py     # Main CLI experiment runner
├── results/              # Output JSON telemetry and experiment logs
└── README.md             # Research documentation
```

---

## 2. Key Architectural Features

1. **Strict Production Decoupling:**
   * Does **not** modify `app.py`, `analysis/simulation_engine.py`, `data/forex_params.db`, or `trading/execution_loop.py`.
   * Reads historical parquets and trained LightGBM models in **read-only** mode.

2. **Ultra-Fast Precomputed Inference:**
   * Runs Model 1 (Directional LightGBM), Model 2 (Meta-Gate), Model 3 (Triangular Gate), and HMM inference **once** upfront (~1.5s).
   * Executes backtests directly on contiguous NumPy arrays in **~10–15 milliseconds per 100,000-candle simulation**.

3. **In-Sample vs. Out-of-Sample Generalization:**
   * **70% In-Sample (~70,000 M15 candles):** The evolutionary search breeds, crosses, and mutates chromosomes exclusively on this training horizon.
   * **30% Blind Out-of-Sample (~30,000 M15 candles):** The final winning champion is validated against unseen data to verify real-world generalization and prevent curve-fitting.

4. **Multi-Objective Robust Fitness:**
   $$\text{Fitness} = \text{Profit Factor} \times \left(\frac{\text{Win Rate}}{10}\right) \times \left(1 - \frac{\text{Max DD \%}}{100}\right) \times \min\left(1.0, \frac{N_{\text{trades}}}{50}\right)$$
   Penalizes small trade counts to eliminate lucky single-trade outliers.

---

## 3. How to Run an Experiment

From the project root:

```bash
# Default: EUR/USD M15, 30 individuals, 20 generations, 30% blind test
python research/genetic_algorithm/run_experiment.py

# Custom experiment:
python research/genetic_algorithm/run_experiment.py --symbol EURUSD --timeframe M15 --pop-size 40 --generations 25 --oos-ratio 0.30
```
