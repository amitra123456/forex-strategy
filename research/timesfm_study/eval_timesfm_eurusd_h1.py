"""
TimesFM 3.0 H1 Macro Drift Evaluation for EUR/USD (ANT_FOREX Research Sandbox)
Tests Google TimesFM 3.0 on rolling 96-bar H1 context windows across the last 1 month of EUR/USD data,
evaluating 4-hour and 8-hour forward price trajectory predictions, directional accuracy,
correlation, error against random-walk baselines, and trading simulation metrics.
"""

import sys
import os
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from data.data_loader import load_candles
import timesfm

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_timesfm_1month_study(
    symbol: str = "EURUSD",
    timeframe: str = "H1",
    context_len: int = 96,
    horizon: int = 8,
    eval_bars: int = 500  # ~1 month of H1 bars (21 trading days * 24h = ~504 bars)
):
    print("\n" + "=" * 90)
    print(f"🧠 [TIMESFM 3.0 RESEARCH STUDY] Rolling H1 Forecast Evaluation on {symbol}")
    print(f"   Context Length: {context_len} bars (4 days) | Horizon: {horizon} bars (8 hours)")
    print(f"   Evaluation Sample: Last {eval_bars} H1 candles (~1 calendar month)")
    print("=" * 90)

    # 1. Load H1 Historical Candles
    print("📥 Loading H1 candles...")
    df = load_candles(symbol, timeframe_str="H1", date_range="1 Year")
    if len(df) < context_len + eval_bars + horizon:
        raise ValueError(f"Insufficient H1 data: need at least {context_len + eval_bars + horizon}, got {len(df)}")

    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    pip_mult = 10000.0 if "JPY" not in symbol else 100.0

    # Total window required: eval_bars + context_len + horizon
    total_needed = eval_bars + context_len + horizon
    sub_df = df.iloc[-total_needed:].copy().reset_index(drop=True)
    
    eval_start_idx = context_len
    eval_end_idx = len(sub_df) - horizon
    actual_eval_bars = eval_end_idx - eval_start_idx

    eval_start_time = sub_df.loc[eval_start_idx, "time"]
    eval_end_time = sub_df.loc[eval_end_idx - 1, "time"]
    print(f"✅ Prepared dataset: {actual_eval_bars} evaluation bars from {eval_start_time.strftime('%Y-%m-%d %H:%M UTC')} to {eval_end_time.strftime('%Y-%m-%d %H:%M UTC')}")

    # 2. Initialize TimesFM 3.0 Forecaster
    print("\n🤖 Loading Google TimesFM 3.0 PyTorch Forecaster...")
    load_t0 = time.time()
    model = timesfm.TimesFM3Forecaster.from_pretrained("google/timesfm-3.0-pytorch", device="cpu")
    print(f"✅ TimesFM 3.0 model initialized in {time.time() - load_t0:.2f}s")

    # 3. Construct rolling context arrays
    print(f"\n⚡ Extracting {actual_eval_bars} rolling context windows (96 bars each)...")
    closes = sub_df["close"].values
    times = sub_df["time"].values

    contexts = []
    current_prices = []
    actual_1h = []
    actual_4h = []
    actual_8h = []
    bar_indices = []

    for i in range(eval_start_idx, eval_end_idx):
        ctx = closes[i - context_len: i]
        contexts.append(ctx)
        current_prices.append(closes[i])
        actual_1h.append(closes[i + 1])
        actual_4h.append(closes[i + 4])
        actual_8h.append(closes[i + 8])
        bar_indices.append(i)

    # 4. Batch Inference with TimesFM 3.0
    print(f"🚀 Running batched transformer inference on {len(contexts)} rolling windows...")
    infer_t0 = time.time()
    
    # Process in chunks of 50 for optimal memory throughput
    chunk_size = 50
    all_outputs = []
    for c_start in range(0, len(contexts), chunk_size):
        chunk = contexts[c_start : c_start + chunk_size]
        outs = list(model.predict_batch(chunk, horizon=horizon, return_quantiles=True))
        all_outputs.extend(outs)
        progress = min(len(contexts), c_start + chunk_size)
        if progress % 100 == 0 or progress == len(contexts):
            print(f"   Processed {progress}/{len(contexts)} bars ({progress/len(contexts)*100:.0f}%) in {time.time()-infer_t0:.1f}s...")

    infer_duration = time.time() - infer_t0
    print(f"✅ Finished {len(all_outputs)} multi-horizon forecasts in {infer_duration:.2f}s ({infer_duration/len(contexts)*1000:.1f} ms/bar)")

    # 5. Extract Predictions and Compute Metrics
    current_prices = np.array(current_prices)
    actual_1h = np.array(actual_1h)
    actual_4h = np.array(actual_4h)
    actual_8h = np.array(actual_8h)

    pred_1h = np.array([o.forecast[0] for o in all_outputs])
    pred_4h = np.array([o.forecast[3] for o in all_outputs])
    pred_8h = np.array([o.forecast[7] for o in all_outputs])

    # Returns in pips
    act_ret_1h = (actual_1h - current_prices) * pip_mult
    act_ret_4h = (actual_4h - current_prices) * pip_mult
    act_ret_8h = (actual_8h - current_prices) * pip_mult

    pred_ret_1h = (pred_1h - current_prices) * pip_mult
    pred_ret_4h = (pred_4h - current_prices) * pip_mult
    pred_ret_8h = (pred_8h - current_prices) * pip_mult

    # Directional Accuracies (Hit Rates)
    hit_1h = np.sign(pred_ret_1h) == np.sign(act_ret_1h)
    hit_4h = np.sign(pred_ret_4h) == np.sign(act_ret_4h)
    hit_8h = np.sign(pred_ret_8h) == np.sign(act_ret_8h)

    acc_1h = np.mean(hit_1h) * 100.0
    acc_4h = np.mean(hit_4h) * 100.0
    acc_8h = np.mean(hit_8h) * 100.0

    # Pearson & Spearman Correlations
    r_1h, p_1h = stats.pearsonr(pred_ret_1h, act_ret_1h)
    r_4h, p_4h = stats.pearsonr(pred_ret_4h, act_ret_4h)
    r_8h, p_8h = stats.pearsonr(pred_ret_8h, act_ret_8h)

    rho_4h, p_rho_4h = stats.spearmanr(pred_ret_4h, act_ret_4h)
    rho_8h, p_rho_8h = stats.spearmanr(pred_ret_8h, act_ret_8h)

    # Error Metrics (in Pips)
    mae_1h_tfm = np.mean(np.abs(pred_1h - actual_1h)) * pip_mult
    mae_4h_tfm = np.mean(np.abs(pred_4h - actual_4h)) * pip_mult
    mae_8h_tfm = np.mean(np.abs(pred_8h - actual_8h)) * pip_mult

    # Baselines: Naive Persistence (predicting price = current price)
    mae_1h_naive = np.mean(np.abs(current_prices - actual_1h)) * pip_mult
    mae_4h_naive = np.mean(np.abs(current_prices - actual_4h)) * pip_mult
    mae_8h_naive = np.mean(np.abs(current_prices - actual_8h)) * pip_mult

    # Baseline: Momentum Extrapolation (extrapolating last 4h drift into future)
    mom_4h = np.array([closes[i] - closes[i - 4] for i in bar_indices]) * pip_mult
    hit_mom_4h = np.sign(mom_4h) == np.sign(act_ret_4h)
    acc_mom_4h = np.mean(hit_mom_4h) * 100.0

    mom_8h = np.array([closes[i] - closes[i - 8] for i in bar_indices]) * pip_mult
    hit_mom_8h = np.sign(mom_8h) == np.sign(act_ret_8h)
    acc_mom_8h = np.mean(hit_mom_8h) * 100.0

    # 6. Directional Accuracy by Conviction Thresholds
    thresholds = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
    conviction_analysis = []
    for th in thresholds:
        mask_4h = np.abs(pred_ret_4h) >= th
        count_4h = np.sum(mask_4h)
        wr_4h = np.mean(hit_4h[mask_4h]) * 100.0 if count_4h > 0 else 0.0

        mask_8h = np.abs(pred_ret_8h) >= th
        count_8h = np.sum(mask_8h)
        wr_8h = np.mean(hit_8h[mask_8h]) * 100.0 if count_8h > 0 else 0.0

        conviction_analysis.append({
            "threshold_pips": th,
            "count_4h": int(count_4h),
            "pct_bars_4h": round(count_4h / len(pred_ret_4h) * 100.0, 1),
            "win_rate_4h": round(wr_4h, 2),
            "count_8h": int(count_8h),
            "pct_bars_8h": round(count_8h / len(pred_ret_8h) * 100.0, 1),
            "win_rate_8h": round(wr_8h, 2)
        })

    # 7. Quantile Volatility Envelope Analysis (10th to 90th percentile)
    q10_4h = np.array([o.quantiles[3, 0] for o in all_outputs])
    q90_4h = np.array([o.quantiles[3, 8] for o in all_outputs])
    inside_q_4h = (actual_4h >= q10_4h) & (actual_4h <= q90_4h)
    coverage_4h = np.mean(inside_q_4h) * 100.0
    avg_spread_4h_pips = np.mean((q90_4h - q10_4h) * pip_mult)

    q10_8h = np.array([o.quantiles[7, 0] for o in all_outputs])
    q90_8h = np.array([o.quantiles[7, 8] for o in all_outputs])
    inside_q_8h = (actual_8h >= q10_8h) & (actual_8h <= q90_8h)
    coverage_8h = np.mean(inside_q_8h) * 100.0
    avg_spread_8h_pips = np.mean((q90_8h - q10_8h) * pip_mult)

    # 8. Hypothetical Trading Simulation (Following 4h & 8h Drift)
    # Trade every 4 hours based on 4h drift signal
    sim_trades_4h = []
    for idx in range(0, len(pred_ret_4h), 4):
        drift = pred_ret_4h[idx]
        actual = act_ret_4h[idx]
        if abs(drift) >= 0.5:
            direction = 1 if drift > 0 else -1
            trade_pips = direction * actual - 1.0  # 1.0 pip spread deduction
            sim_trades_4h.append(trade_pips)

    sim_trades_4h = np.array(sim_trades_4h)
    trades_4h_count = len(sim_trades_4h)
    trades_4h_wr = (np.sum(sim_trades_4h > 0) / trades_4h_count * 100.0) if trades_4h_count > 0 else 0.0
    gross_win_4h = np.sum(sim_trades_4h[sim_trades_4h > 0])
    gross_loss_4h = abs(np.sum(sim_trades_4h[sim_trades_4h <= 0]))
    pf_4h = (gross_win_4h / gross_loss_4h) if gross_loss_4h > 0 else (25.0 if gross_win_4h > 0 else 0.0)
    net_pips_4h = np.sum(sim_trades_4h) if trades_4h_count > 0 else 0.0

    # 9. Print Structured Benchmark Report
    print("\n" + "=" * 90)
    print("📊 TIMESFM 3.0 H1 EVALUATION REPORT: EUR/USD (LAST 1 MONTH)")
    print("=" * 90)

    print(f"\n1. DIRECTIONAL ACCURACY (HIT RATE vs RANDOM CHANCE 50.0%):")
    print("-" * 90)
    print(f"{'Forecast Horizon':<20} | {'TimesFM Accuracy':<18} | {'Naive Momentum Baseline':<25} | {'Correlation (r)':<15} | {'p-value'}")
    print("-" * 90)
    print(f"{'1-Hour Forward':<20} | {acc_1h:6.2f}%            | {'—':<25} | {r_1h:+6.3f}          | {p_1h:.4f}")
    print(f"{'4-Hour Forward':<20} | {acc_4h:6.2f}%            | {acc_mom_4h:6.2f}%                   | {r_4h:+6.3f}          | {p_4h:.4f}")
    print(f"{'8-Hour Forward':<20} | {acc_8h:6.2f}%            | {acc_mom_8h:6.2f}%                   | {r_8h:+6.3f}          | {p_8h:.4f}")
    print("-" * 90)

    print(f"\n2. FORECAST ACCURACY (MAE IN PIPS vs NAIVE RANDOM WALK):")
    print("-" * 90)
    print(f"{'Forecast Horizon':<20} | {'TimesFM MAE':<15} | {'Random Walk (Naive) MAE':<25} | {'Improvement over Random Walk'}")
    print("-" * 90)
    print(f"{'1-Hour Forward':<20} | {mae_1h_tfm:6.2f} pips      | {mae_1h_naive:6.2f} pips               | {mae_1h_naive - mae_1h_tfm:+6.2f} pips")
    print(f"{'4-Hour Forward':<20} | {mae_4h_tfm:6.2f} pips      | {mae_4h_naive:6.2f} pips               | {mae_4h_naive - mae_4h_tfm:+6.2f} pips")
    print(f"{'8-Hour Forward':<20} | {mae_8h_tfm:6.2f} pips      | {mae_8h_naive:6.2f} pips               | {mae_8h_naive - mae_8h_tfm:+6.2f} pips")
    print("-" * 90)

    print(f"\n3. CONVICTION FILTERING (WHAT HAPPENS WHEN TIMESFM PREDICTS A LARGER MOVE?):")
    print("-" * 90)
    print(f"{'Hurdle (|Drift| >=)':<20} | {'4h Tradeable Bars':<20} | {'4h Win Rate':<15} | {'8h Tradeable Bars':<20} | {'8h Win Rate'}")
    print("-" * 90)
    for c in conviction_analysis:
        print(f"{c['threshold_pips']:>4.1f} pips            | {c['count_4h']:4d} ({c['pct_bars_4h']:4.1f}%)        | {c['win_rate_4h']:6.2f}%        | {c['count_8h']:4d} ({c['pct_bars_8h']:4.1f}%)        | {c['win_rate_8h']:6.2f}%")
    print("-" * 90)

    print(f"\n4. QUANTILE ENVELOPE (EXPECTED REALIZED RANGE 10%–90%):")
    print("-" * 90)
    print(f"  • 4-Hour Volatility Band: Avg Width = {avg_spread_4h_pips:.1f} pips | Actual Price stayed inside band: {coverage_4h:.1f}% of the time (Target: 80%)")
    print(f"  • 8-Hour Volatility Band: Avg Width = {avg_spread_4h_pips:.1f} pips | Actual Price stayed inside band: {coverage_8h:.1f}% of the time (Target: 80%)")
    print("-" * 90)

    print(f"\n5. HYPOTHETICAL 4-HOUR MACRO DRIFT TRADING PERFORMANCE:")
    print("-" * 90)
    print(f"  • Total Executed Drift Trades (Every 4 Hours): {trades_4h_count}")
    print(f"  • Trade Win Rate:                              {trades_4h_wr:.2f}%")
    print(f"  • Profit Factor:                               {pf_4h:.2f}")
    print(f"  • Net Accumulated Pips (Spread Deducted):      {net_pips_4h:+6.1f} pips")
    print("=" * 90 + "\n")

    # 10. Save Telemetry
    payload = {
        "symbol": symbol,
        "timeframe": timeframe,
        "eval_bars": actual_eval_bars,
        "eval_start": str(eval_start_time),
        "eval_end": str(eval_end_time),
        "directional_accuracy": {
            "1h": round(acc_1h, 2),
            "4h": round(acc_4h, 2),
            "8h": round(acc_8h, 2)
        },
        "correlations": {
            "1h_r": round(float(r_1h), 4),
            "4h_r": round(float(r_4h), 4),
            "8h_r": round(float(r_8h), 4)
        },
        "mae_pips": {
            "tfm_1h": round(float(mae_1h_tfm), 2),
            "naive_1h": round(float(mae_1h_naive), 2),
            "tfm_4h": round(float(mae_4h_tfm), 2),
            "naive_4h": round(float(mae_4h_naive), 2),
            "tfm_8h": round(float(mae_8h_tfm), 2),
            "naive_8h": round(float(mae_8h_naive), 2)
        },
        "conviction_analysis": conviction_analysis,
        "quantile_coverage": {
            "coverage_4h_pct": round(float(coverage_4h), 2),
            "coverage_8h_pct": round(float(coverage_8h), 2),
            "avg_width_4h_pips": round(float(avg_spread_4h_pips), 2),
            "avg_width_8h_pips": round(float(avg_spread_8h_pips), 2)
        },
        "trading_simulation_4h": {
            "trades": trades_4h_count,
            "win_rate_pct": round(float(trades_4h_wr), 2),
            "profit_factor": round(float(pf_4h), 2),
            "net_pips": round(float(net_pips_4h), 1)
        }
    }

    out_file = RESULTS_DIR / f"timesfm_{symbol.lower()}_h1_1month_study.json"
    with open(out_file, "w") as f:
        json.dump(payload, f, indent=2, default=str)
    print(f"💾 Full research results saved to: {out_file.relative_to(PROJECT_ROOT)}")

    return payload


if __name__ == "__main__":
    run_timesfm_1month_study()
