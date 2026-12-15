"""
H1 Strategy Unified Pipeline Runner (EUR/USD)
Executes end-to-end data download, feature generation, Model 1 decay optimization,
Model 2 Meta-Gate training, Model 3 Confluence training, and final backtest audit.
"""

import sys
import os
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

H1_DIR = Path(__file__).resolve().parent
if str(H1_DIR) not in sys.path:
    sys.path.insert(0, str(H1_DIR))

import data_pipeline
import model1_trainer
import model2_trainer
import model3_trainer
import h1_system


def run_complete_pipeline():
    total_start = time.time()
    print("=" * 80)
    print("🚀 [START] EUR/USD H1 3-TIER STRATEGY COMPLETE TRAINING & BENCHMARK PIPELINE")
    print("=" * 80)

    # Step 1: Data Pipeline
    print("\n>>> STEP 1/5: INGESTING MAXIMUM H1 DATA FROM MT5...")
    data_pipeline.download_max_h1_data()

    # Step 2: Model 1 Decay Optimization
    print("\n>>> STEP 2/5: EXECUTING MODEL 1 EXPONENTIAL DECAY GRID SEARCH...")
    model1_trainer.main()

    # Step 3: Model 2 Meta-Gate Training
    print("\n>>> STEP 3/5: SIMULATING TRADES & TRAINING MODEL 2 META-GATE...")
    model2_trainer.main()

    # Step 4: Model 3 Confluence Gate Training
    print("\n>>> STEP 4/5: EXTRACTING CROSS-ASSET FLOW & TRAINING MODEL 3...")
    model3_trainer.main()

    # Step 5: System Benchmark & Audit
    print("\n>>> STEP 5/5: EXECUTING PRODUCTION BENCHMARK (1-YEAR & 9.7-YEAR)...")
    h1_system.run_benchmark()

    elapsed = time.time() - total_start
    print("\n" + "=" * 80)
    print(f"🎉 [COMPLETE] Entire H1 Strategy Ecosystem Pipeline Finished in {elapsed:.1f}s!")
    print("=" * 80)


if __name__ == "__main__":
    run_complete_pipeline()
