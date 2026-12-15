import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path("c:/Users/amitr/OneDrive/Documents/ANT_FOREX")
df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "audusd_mtf_features.parquet")
df["time"] = pd.to_datetime(df["time"], utc=True)
models_dir = PROJECT_ROOT / "models" / "live"

# We can evaluate on 1-Year Holdout (or full history). Let's evaluate on the 1-Year Holdout (and report full history as well)
holdout_cutoff = df["time"].iloc[-1] - pd.Timedelta(days=365)
test_mask = (df["time"] >= holdout_cutoff).values

m1 = joblib.load(models_dir / "AUDUSD_M1.joblib")
m3 = joblib.load(models_dir / "AUDUSD_M3.joblib")

p_m1 = m1["model"].predict_proba(df[m1["feature_cols"]].ffill().bfill().values)[:, 1]
p_m3 = m3["model"].predict_proba(df[m3["feature_cols"]].ffill().bfill().values)[:, 1]

atr = df["atr_15"].values
c = df["close"].values
h = df["high"].values
l = df["low"].values
n = len(df)

# Forward Maximum Favorable Excursion (MFE) over 16 bars (4 hours)
# For Longs: (max(high[t+1..t+16]) - close[t]) / atr[t]
# For Shorts: (close[t] - min(low[t+1..t+16])) / atr[t]
N = 16
high_s = pd.Series(h)
low_s = pd.Series(l)

# Use rolling on reversed series to get future max/min
fwd_max_high = high_s.iloc[::-1].rolling(N).max().iloc[::-1].shift(-1).values
fwd_min_low = low_s.iloc[::-1].rolling(N).min().iloc[::-1].shift(-1).values

mfe_long = (fwd_max_high - c) / (atr + 1e-6)
mfe_short = (c - fwd_min_low) / (atr + 1e-6)

# Also Net close-to-close move over 16 bars in ATR
fwd_close = pd.Series(c).shift(-N).values
net_move_long = (fwd_close - c) / (atr + 1e-6)
net_move_short = (c - fwd_close) / (atr + 1e-6)

# Focus on active trading session (07:00 - 18:00 UTC) during the 1-Year Holdout
hours = df["time"].dt.hour.values
active_mask = (hours >= 7) & (hours <= 18)
eval_mask = test_mask & active_mask

# Define M1 and M3 threshold combinations
m1_thresholds = [0.55, 0.58, 0.60, 0.62, 0.64, 0.66, 0.68, 0.70]
m3_thresholds = [0.35, 0.40, 0.45, 0.50]

records = []

for m1_th in m1_thresholds:
    m1_short_th = round(1.0 - m1_th, 2)
    for m3_th in m3_thresholds:
        # Long signals
        long_idx = np.where(eval_mask & (p_m1 >= m1_th) & (p_m3 >= m3_th))[0]
        # Short signals
        short_idx = np.where(eval_mask & (p_m1 <= m1_short_th) & (p_m3 >= m3_th))[0]
        
        # Combine MFE values for all valid directional moves
        mfe_vals = []
        net_vals = []
        if len(long_idx) > 0:
            mfe_vals.extend(mfe_long[long_idx])
            net_vals.extend(net_move_long[long_idx])
        if len(short_idx) > 0:
            mfe_vals.extend(mfe_short[short_idx])
            net_vals.extend(net_move_short[short_idx])
            
        mfe_arr = np.array([x for x in mfe_vals if not np.isnan(x)])
        net_arr = np.array([x for x in net_vals if not np.isnan(x)])
        
        total_signals = len(mfe_arr)
        if total_signals == 0:
            continue
            
        # Also compute distinct non-overlapping trade episodes (clustering collapse)
        # Sort indices
        all_indices = sorted(list(long_idx) + list(short_idx))
        distinct_moves = 0
        last_bar = -999
        for b in all_indices:
            if b >= last_bar + 16:  # new move after 16 bars
                distinct_moves += 1
                last_bar = b
                
        records.append({
            "m1_long": m1_th,
            "m1_short": m1_short_th,
            "m3_thresh": m3_th,
            "total_signal_bars": total_signals,
            "distinct_moves": distinct_moves,
            "mean_mfe_atr": np.mean(mfe_arr),
            "p30_mfe": np.percentile(mfe_arr, 30),
            "p40_mfe": np.percentile(mfe_arr, 40),
            "p50_mfe": np.percentile(mfe_arr, 50),
            "p60_mfe": np.percentile(mfe_arr, 60),
            "p70_mfe": np.percentile(mfe_arr, 70),
            "p80_mfe": np.percentile(mfe_arr, 80),
            "mean_net_atr": np.mean(net_arr),
            "p50_net_atr": np.percentile(net_arr, 50),
        })

res_df = pd.DataFrame(records)
print("=== EXPECTED FORWARD ATR MOVE (16-BAR / 4-HOUR HORIZON) ===")
print("Data: AUD/USD 1-Year Holdout (Oct 2025 - Oct 2026), Active Session (07:00-18:00 UTC)")
print("No overlays (Pure M1/M3)")
print(res_df.to_string())

# Save to CSV
out_csv = PROJECT_ROOT / "research" / "m1_m3_expected_atr_percentiles.csv"
res_df.to_csv(out_csv, index=False)
print(f"\nSaved to {out_csv}")
