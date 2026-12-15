"""
TimesFM 3.0 Engine & Caching Manager (ANT_FOREX Research Sandbox)
Handles loading, batched rolling inference, and persistent parquet caching of
Google TimesFM 3.0 multi-step forecasts for Forex time series.
"""

import sys
import os
import time
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from data.data_loader import load_candles
import timesfm

CACHE_DIR = Path(__file__).resolve().parent / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


class TimesFMEngine:
    """Manages TimesFM 3.0 PyTorch model inference and rolling forecast caching."""

    def __init__(self, model_name: str = "google/timesfm-3.0-pytorch", device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            print(f"🤖 Loading TimesFM 3.0 from {self.model_name} on {self.device}...")
            t0 = time.time()
            self._model = timesfm.TimesFM3Forecaster.from_pretrained(self.model_name, device=self.device)
            print(f"✅ TimesFM 3.0 loaded in {time.time() - t0:.2f}s")

    def get_or_compute_h1_forecasts(
        self,
        symbol: str = "EURUSD",
        date_range: str = "1 Year",
        context_len: int = 96,
        horizon: int = 8,
        batch_size: int = 64,
        force_recompute: bool = False
    ) -> pd.DataFrame:
        """
        Retrieves cached H1 forecasts or executes rolling multi-horizon inference
        across the specified historical dataset.
        """
        norm_sym = symbol.replace("_", "").upper()
        cache_path = CACHE_DIR / f"{norm_sym.lower()}_h1_timesfm_forecasts_{date_range.replace(' ', '_').lower()}.parquet"

        if cache_path.exists() and not force_recompute:
            print(f"📁 Loading cached TimesFM forecasts from {cache_path.name}...")
            df_cached = pd.read_parquet(cache_path)
            df_cached["time"] = pd.to_datetime(df_cached["time"], utc=True)
            print(f"✅ Loaded {len(df_cached):,} precomputed H1 forecasts ({df_cached['time'].min().strftime('%Y-%m-%d')} to {df_cached['time'].max().strftime('%Y-%m-%d')})")
            return df_cached

        print(f"\n⚡ Precomputing TimesFM 3.0 H1 rolling forecasts for {norm_sym} ({date_range})...")
        df_h1 = load_candles(norm_sym, timeframe_str="H1", date_range=date_range)
        if len(df_h1) < context_len + horizon + 20:
            df_h1 = load_candles(norm_sym, timeframe_str="H1", date_range="All History").tail(6000).copy()

        df_h1["time"] = pd.to_datetime(df_h1["time"], utc=True)
        df_h1.sort_values("time", inplace=True)
        df_h1.reset_index(drop=True, inplace=True)

        pip_mult = 100.0 if "JPY" in norm_sym else 10000.0
        closes = df_h1["close"].values
        times = df_h1["time"].values
        n_total = len(closes)

        # Build context arrays
        contexts = []
        valid_indices = []
        for i in range(context_len, n_total - horizon):
            ctx = closes[i - context_len : i]
            contexts.append(ctx)
            valid_indices.append(i)

        print(f"   Generated {len(contexts):,} rolling context windows of length {context_len}")
        self._ensure_model()

        t_start = time.time()
        all_outputs = []
        for c_start in range(0, len(contexts), batch_size):
            chunk = contexts[c_start : c_start + batch_size]
            outs = list(self._model.predict_batch(chunk, horizon=horizon, return_quantiles=True))
            all_outputs.extend(outs)
            progress = min(len(contexts), c_start + batch_size)
            if progress % 500 == 0 or progress == len(contexts):
                elapsed = time.time() - t_start
                rate = progress / elapsed if elapsed > 0 else 0
                print(f"   Forecasted {progress:,}/{len(contexts):,} bars ({progress/len(contexts)*100:.1f}%) | {rate:.1f} bars/sec | Elapsed: {elapsed:.1f}s")

        print(f"✅ Completed rolling inference in {time.time() - t_start:.2f}s")

        # Parse outputs into structured dataframe
        records = []
        for idx, out in zip(valid_indices, all_outputs):
            bar_time = times[idx]
            curr_c = closes[idx]
            p1 = float(out.forecast[0])
            p4 = float(out.forecast[3])
            p8 = float(out.forecast[7])

            # Quantiles: 10th percentile = col 0, 90th percentile = col 8
            q10_4 = float(out.quantiles[3, 0])
            q90_4 = float(out.quantiles[3, 8])
            q10_8 = float(out.quantiles[7, 0])
            q90_8 = float(out.quantiles[7, 8])

            d1_pips = (p1 - curr_c) * pip_mult
            d4_pips = (p4 - curr_c) * pip_mult
            d8_pips = (p8 - curr_c) * pip_mult

            records.append({
                "time": bar_time,
                "close": curr_c,
                "tfm_pred_1h": p1,
                "tfm_pred_4h": p4,
                "tfm_pred_8h": p8,
                "tfm_drift_1h_pips": round(d1_pips, 2),
                "tfm_drift_4h_pips": round(d4_pips, 2),
                "tfm_drift_8h_pips": round(d8_pips, 2),
                "tfm_q10_4h": q10_4,
                "tfm_q90_4h": q90_4,
                "tfm_vol_spread_4h_pips": round((q90_4 - q10_4) * pip_mult, 2),
                "tfm_vol_spread_8h_pips": round((q90_8 - q10_8) * pip_mult, 2),
            })

        forecast_df = pd.DataFrame(records)
        forecast_df.to_parquet(cache_path, index=False)
        print(f"💾 Saved {len(forecast_df):,} cached forecasts to {cache_path.name}")
        return forecast_df


if __name__ == "__main__":
    engine = TimesFMEngine()
    df_fc = engine.get_or_compute_h1_forecasts("EURUSD", date_range="1 Year")
    print(df_fc.head())
