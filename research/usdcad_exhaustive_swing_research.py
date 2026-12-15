"""
Exhaustive Research on USD/CAD >= 3.0x ATR Swings (2014-2026)
=============================================================
1. Identifies all market swings (ZigZag K=1.5x ATR).
2. Analyzes the duration (number of candles) distribution for >= 3.0x ATR swings vs < 3.0x ATR swings.
3. Computes comprehensive technical indicators:
   - Bollinger Bands (Width, %B, Carter TTM Squeeze, Expansion)
   - EMAs (20, 50, 200, slopes, distances, alignments)
   - Oscillators (RSI, RSI momentum, MACD line, signal, hist, Stoch %K/%D)
   - Multi-timeframe confluence (H1, H4, D1 trend alignment)
   - Volatility & Candle dynamics (ATR ratio, Body ratio, Volume)
   - Session & Time of day (London, NY, Asian, Overlap)
4. Exhaustive Feature Discrimination Ranking (AUC, Cohen's d, SHAP).
5. Trains an ML Early Swing Predictor (LightGBM) to forecast >= 3.0x ATR expansion swings.
6. Evaluates backtest performance across 12 years and OOS (2022-2026).
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import shap
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def compute_indicators(df):
    """Computes full suite of indicators: BB, MACD, Stoch, Slopes, Squeeze."""
    print("Computing technical indicators (Bollinger Bands, Squeeze, Oscillators, Slopes)...")
    c = df["close"]
    h = df["high"]
    l = df["low"]
    atr = df["atr_15"]

    # 1. Bollinger Bands (20, 2.0)
    bb_mid = c.rolling(20).mean()
    bb_std = c.rolling(20).std()
    bb_upper = bb_mid + 2.0 * bb_std
    bb_lower = bb_mid - 2.0 * bb_std
    df["bb_width"] = (bb_upper - bb_lower) / (bb_mid + 1e-6)
    df["bb_pct_b"] = (c - bb_lower) / (bb_upper - bb_lower + 1e-6)
    df["bb_width_ratio_20"] = df["bb_width"] / (df["bb_width"].rolling(20).mean() + 1e-6)
    
    # 2. Keltner Channel & Carter Squeeze (BB inside Keltner)
    kc_upper = df["ema_20"] + 1.5 * atr
    kc_lower = df["ema_20"] - 1.5 * atr
    df["in_squeeze"] = ((bb_lower > kc_lower) & (bb_upper < kc_upper)).astype(int)
    # Squeeze release (was in squeeze in last 4 bars and now breaking out)
    df["squeeze_release_4b"] = (df["in_squeeze"].rolling(4).max() == 1) & (df["in_squeeze"] == 0)

    # 3. MACD (12, 26, 9)
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    df["macd_line"] = ema12 - ema26
    df["macd_signal"] = df["macd_line"].ewm(span=9, adjust=False).mean()
    df["macd_hist_m15"] = (df["macd_line"] - df["macd_signal"]) / (atr + 1e-6)

    # 4. Stochastic Oscillator (14, 3, 3)
    low14 = l.rolling(14).min()
    high14 = h.rolling(14).max()
    stoch_k = 100.0 * (c - low14) / (high14 - low14 + 1e-6)
    df["stoch_k"] = stoch_k
    df["stoch_d"] = stoch_k.rolling(3).mean()

    # 5. EMA Slopes (Normalized by ATR)
    df["ema20_slope_4b"] = (df["ema_20"] - df["ema_20"].shift(4)) / (atr * 4.0 + 1e-6)
    df["ema50_slope_4b"] = (df["ema_50"] - df["ema_50"].shift(4)) / (atr * 4.0 + 1e-6)
    df["ema200_slope_8b"] = (df["ema_200"] - df["ema_200"].shift(8)) / (atr * 8.0 + 1e-6)

    # 6. EMA Alignment State
    df["bull_fan_alignment"] = ((c > df["ema_20"]) & (df["ema_20"] > df["ema_50"]) & (df["ema_50"] > df["ema_200"])).astype(int)
    df["bear_fan_alignment"] = ((c < df["ema_20"]) & (df["ema_20"] < df["ema_50"]) & (df["ema_50"] < df["ema_200"])).astype(int)

    # 7. RSI Momentum
    df["rsi_diff_4b"] = df["rsi_14"] - df["rsi_14"].shift(4)

    # 8. Session Dummies
    df["hour_utc"] = df["time"].dt.hour
    df["is_asian"] = df["hour_utc"].isin([0, 1, 2, 3, 4, 5]).astype(int)
    df["is_london"] = df["hour_utc"].isin([7, 8, 9, 10, 11]).astype(int)
    df["is_ny_overlap"] = df["hour_utc"].isin([12, 13, 14, 15, 16]).astype(int)
    df["is_ny_afternoon"] = df["hour_utc"].isin([17, 18, 19, 20]).astype(int)

    # 9. Multi-Timeframe Alignment Flags
    df["htf_bull_agree"] = ((df["h1_ema20"] > df["h1_ema50"]) & (df["h4_ema20"] > df["h4_ema50"]) & (df["d1_ema20"] > df["d1_ema50"])).astype(int)
    df["htf_bear_agree"] = ((df["h1_ema20"] < df["h1_ema50"]) & (df["h4_ema20"] < df["h4_ema50"]) & (df["d1_ema20"] < df["d1_ema50"])).astype(int)

    return df


def extract_swings_with_features(df, k_atr=1.5):
    """
    Extracts all ZigZag swings and joins the exact market state at swing INCEPTION (start_idx)
    and at swing CONFIRMATION (the bar where the swing crossed 1.5x ATR).
    """
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr_15"].values
    times = df["time"].values
    years = df["year"].values
    N = len(df)

    swings = []
    trend = 0
    extreme_price = closes[0]
    extreme_idx = 0
    start_price = closes[0]
    start_idx = 0

    for i in range(1, N):
        rev_dist = k_atr * atrs[i]
        if highs[i] - extreme_price >= rev_dist:
            trend = 1; extreme_price = highs[i]; extreme_idx = i
            start_price = lows[0]; start_idx = 0
            break
        elif extreme_price - lows[i] >= rev_dist:
            trend = -1; extreme_price = lows[i]; extreme_idx = i
            start_price = highs[0]; start_idx = 0
            break

    if trend == 0:
        return pd.DataFrame()

    for i in range(extreme_idx + 1, N):
        cur_h = highs[i]
        cur_l = lows[i]
        cur_atr = atrs[i]
        rev_dist = k_atr * cur_atr

        if trend == 1:
            if cur_h > extreme_price:
                extreme_price = cur_h
                extreme_idx = i
            elif extreme_price - cur_l >= rev_dist:
                # Completed UP swing
                swing_dist = extreme_price - start_price
                swings.append({
                    "start_idx": start_idx,
                    "end_idx": extreme_idx,
                    "start_time": times[start_idx],
                    "end_time": times[extreme_idx],
                    "direction": "UP",
                    "year": years[extreme_idx],
                    "start_price": start_price,
                    "end_price": extreme_price,
                    "swing_pips": swing_dist * 10000.0,
                    "swing_atr": swing_dist / (atrs[start_idx] + 1e-6),
                    "bars_duration": extreme_idx - start_idx,
                })
                trend = -1
                start_price = extreme_price
                start_idx = extreme_idx
                extreme_price = cur_l
                extreme_idx = i

        elif trend == -1:
            if cur_l < extreme_price:
                extreme_price = cur_l
                extreme_idx = i
            elif cur_h - extreme_price >= rev_dist:
                # Completed DOWN swing
                swing_dist = start_price - extreme_price
                swings.append({
                    "start_idx": start_idx,
                    "end_idx": extreme_idx,
                    "start_time": times[start_idx],
                    "end_time": times[extreme_idx],
                    "direction": "DOWN",
                    "year": years[extreme_idx],
                    "start_price": start_price,
                    "end_price": extreme_price,
                    "swing_pips": swing_dist * 10000.0,
                    "swing_atr": swing_dist / (atrs[start_idx] + 1e-6),
                    "bars_duration": extreme_idx - start_idx,
                })
                trend = 1
                start_price = extreme_price
                start_idx = extreme_idx
                extreme_price = cur_h
                extreme_idx = i

    swings_df = pd.DataFrame(swings)
    swings_df["is_large_swing"] = (swings_df["swing_atr"] >= 3.0).astype(int)
    swings_df["is_huge_swing"] = (swings_df["swing_atr"] >= 4.5).astype(int)

    return swings_df


def main():
    print("=" * 80)
    print("USD/CAD EXHAUSTIVE SWING & EXPANSION RESEARCH (>= 3.0x ATR)")
    print("=" * 80)

    # 1. Load Parquet
    parquet_path = PROJECT_ROOT / "data" / "processed" / "usdcad_mtf_features_12y.parquet"
    print(f"Loading 12Y dataset from {parquet_path}...")
    df = pd.read_parquet(parquet_path)
    df["year"] = df["time"].dt.year
    df["atr_pips"] = df["atr_15"] * 10000.0

    # 2. Add indicators
    df = compute_indicators(df)

    # 3. Extract Swings
    print("Extracting ZigZag Swings (K=1.5x ATR)...")
    swings_df = extract_swings_with_features(df, k_atr=1.5)
    print(f"Total Swings Extracted: {len(swings_df):,d}")

    large_swings = swings_df[swings_df["is_large_swing"] == 1]
    small_swings = swings_df[swings_df["is_large_swing"] == 0]

    print(f"  Swings >= 3.0x ATR (Large Swings): {len(large_swings):,d} ({len(large_swings)/len(swings_df)*100:.1f}%)")
    print(f"  Swings <  3.0x ATR (Small Swings): {len(small_swings):,d} ({len(small_swings)/len(swings_df)*100:.1f}%)")

    # 4. Detailed Candle / Duration Distribution Analysis
    print("\n" + "=" * 80)
    print("CANDLE / DURATION DISTRIBUTION: HOW LONG DO >= 3.0x ATR SWINGS LAST?")
    print("=" * 80)
    print("Distribution of Duration (Number of M15 Candles):")
    
    for label, sub in [("All Swings", swings_df), ("Swings < 3.0x ATR", small_swings), ("Swings >= 3.0x ATR", large_swings)]:
        dur = sub["bars_duration"]
        print(f"\n--- {label} ({len(sub):,d} swings) ---")
        print(f"  10th Percentile : {dur.quantile(0.10):.0f} candles ({dur.quantile(0.10)*15/60:.1f} hours)")
        print(f"  25th Percentile : {dur.quantile(0.25):.0f} candles ({dur.quantile(0.25)*15/60:.1f} hours)")
        print(f"  50th (MEDIAN)   : {dur.median():.0f} candles ({dur.median()*15/60:.1f} hours)")
        print(f"  75th Percentile : {dur.quantile(0.75):.0f} candles ({dur.quantile(0.75)*15/60:.1f} hours)")
        print(f"  90th Percentile : {dur.quantile(0.90):.0f} candles ({dur.quantile(0.90)*15/60:.1f} hours)")
        print(f"  Mean Duration   : {dur.mean():.1f} candles ({dur.mean()*15/60:.1f} hours)")
        print(f"  Max Duration    : {dur.max():.0f} candles ({dur.max()*15/60:.1f} hours)")

    # 5. Connect Swings with Features at Inception Bar
    print("\n" + "=" * 80)
    print("JOINING MARKET STATE AT SWING INCEPTION")
    print("=" * 80)
    
    candidate_features = [
        # Bollinger Bands & Squeeze
        "bb_width", "bb_pct_b", "bb_width_ratio_20", "in_squeeze", "squeeze_release_4b",
        # EMAs & Distances & Slopes
        "dist_ema20_atr", "dist_ema50_atr", "dist_ema200_atr", "ema_spread_20_50",
        "ema20_slope_4b", "ema50_slope_4b", "ema200_slope_8b",
        "bull_fan_alignment", "bear_fan_alignment",
        # Oscillators
        "rsi_14", "rsi_diff_4b", "macd_hist_m15", "stoch_k", "stoch_d",
        # Volatility & Candle
        "atr_15", "atr_pips", "atr_ratio", "candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_loc",
        # Sessions
        "hour_utc", "is_asian", "is_london", "is_ny_overlap", "is_ny_afternoon",
        # Higher Timeframes
        "h1_rsi14", "h1_macd_hist", "dist_h1_ema50_atr", "h1_ema_spread_20_50",
        "h4_rsi14", "h4_macd_hist", "dist_h4_ema50_atr", "h4_ema_spread_20_50",
        "d1_rsi14", "d1_macd_hist", "dist_d1_ema50_atr", "d1_ema_spread_20_50",
        "htf_bull_agree", "htf_bear_agree"
    ]

    # Sample inception features
    start_indices = swings_df["start_idx"].values
    inception_df = df.iloc[start_indices][candidate_features].reset_index(drop=True)
    swings_df = pd.concat([swings_df.reset_index(drop=True), inception_df], axis=1)

    # 6. Statistical Feature Discrimination Ranking (Cohen's d and AUC)
    print("\n" + "=" * 80)
    print("FEATURE DISCRIMINATION: WHAT SEPARATES >= 3.0x ATR SWINGS FROM NOISE?")
    print("=" * 80)
    
    discrimination_stats = []
    y_large = swings_df["is_large_swing"].values

    for col in candidate_features:
        vals_large = swings_df[swings_df["is_large_swing"] == 1][col].dropna()
        vals_small = swings_df[swings_df["is_large_swing"] == 0][col].dropna()

        if len(vals_large) == 0 or len(vals_small) == 0:
            continue

        mean_l = vals_large.mean()
        mean_s = vals_small.mean()
        std_pooled = np.sqrt((vals_large.var() + vals_small.var()) / 2.0)
        cohen_d = (mean_l - mean_s) / (std_pooled + 1e-6)

        # Correlation with large swing
        corr = np.corrcoef(swings_df[col].fillna(0).values, y_large)[0, 1]

        discrimination_stats.append({
            "Feature": col,
            "Mean_Large(>=3ATR)": round(mean_l, 4),
            "Mean_Small(<3ATR)": round(mean_s, 4),
            "Cohen_d": round(cohen_d, 3),
            "Correlation": round(corr, 3),
            "Abs_Effect": round(abs(cohen_d), 3)
        })

    disc_df = pd.DataFrame(discrimination_stats).sort_values("Abs_Effect", ascending=False).reset_index(drop=True)
    print("Top 20 Features with Strongest Predictive Power for >= 3.0x ATR Swings:")
    print(disc_df.head(20).to_string(index=True))

    # 7. Train Machine Learning Model: Swing Expansion Classifier
    print("\n" + "=" * 80)
    print("TRAINING LIGHTGBM TO PREDICT >= 3.0x ATR SWINGS EARLY AT INCEPTION")
    print("=" * 80)

    # Split train (2014-2021) and test (2022-2026 OOS)
    train_mask = swings_df["year"] <= 2021
    test_mask = swings_df["year"] >= 2022

    X_train = swings_df.loc[train_mask, candidate_features]
    y_train = swings_df.loc[train_mask, "is_large_swing"]

    X_test = swings_df.loc[test_mask, candidate_features]
    y_test = swings_df.loc[test_mask, "is_large_swing"]

    print(f"Train Set (2014-2021): {len(X_train):,d} swings | Large: {y_train.sum():,d} ({y_train.mean()*100:.1f}%)")
    print(f"Test Set (2022-2026 OOS): {len(X_test):,d} swings | Large: {y_test.sum():,d} ({y_test.mean()*100:.1f}%)")

    clf_swing = lgb.LGBMClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.03,
        num_leaves=25,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=-1
    )
    clf_swing.fit(X_train, y_train)

    preds_prob_test = clf_swing.predict_proba(X_test)[:, 1]
    
    from sklearn.metrics import roc_auc_score, precision_score, recall_score
    auc_oos = roc_auc_score(y_test, preds_prob_test)
    print(f"\nOOS (2022-2026) Model AUC: {auc_oos:.4f}")

    print("\n--- OOS Precision & Recall at Different Probability Gating Thresholds ---")
    for thresh in [0.35, 0.40, 0.45, 0.50, 0.55, 0.60]:
        pred_bin = (preds_prob_test >= thresh).astype(int)
        prec = precision_score(y_test, pred_bin, zero_division=0) * 100.0
        rec = recall_score(y_test, pred_bin, zero_division=0) * 100.0
        n_signals = pred_bin.sum()
        pct_signals = n_signals / len(y_test) * 100.0
        print(f"Threshold >= {thresh:.2f}: {n_signals:5d} Swings ({pct_signals:.1f}% of total) | Precision: {prec:.1f}% | Recall: {rec:.1f}% (Base rate: {y_test.mean()*100:.1f}%)")

    # 8. SHAP Feature Attributions
    print("\nComputing SHAP values on Test Set...")
    explainer = shap.TreeExplainer(clf_swing)
    sample_X = X_test.sample(min(2000, len(X_test)), random_state=42)
    shap_vals = explainer.shap_values(sample_X)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    elif len(shap_vals.shape) == 3:
        shap_vals = shap_vals[:, :, 1]

    mean_shap = np.mean(np.abs(shap_vals), axis=0)
    shap_df = pd.DataFrame({
        "Feature": candidate_features,
        "Mean_|SHAP|": mean_shap
    }).sort_values("Mean_|SHAP|", ascending=False).reset_index(drop=True)

    print("\n--- TOP 15 MOST INFLUENTIAL FEATURES FOR PREDICTING >= 3.0x ATR SWINGS ---")
    print(shap_df.head(15).to_string(index=True))

    # 9. Visualizations
    print("\nGenerating visual artifact chart...")
    fig, axes = plt.subplots(2, 2, figsize=(18, 12), dpi=150)
    fig.patch.set_facecolor('#0B0E14')

    for ax_row in axes:
        for ax in ax_row:
            ax.set_facecolor('#111622')
            ax.tick_params(colors='#A0AEC0', labelsize=10)
            for spine in ax.spines.values():
                spine.set_color('#2D3748')

    # Panel 1: Duration Distribution (Candles)
    ax1 = axes[0, 0]
    ax1.hist(small_swings["bars_duration"], bins=40, range=(1, 80), alpha=0.6, color='#FF5252', label=f'Small Swings (<3 ATR, Median={small_swings["bars_duration"].median():.0f} bars / {small_swings["bars_duration"].median()*15/60:.1f}h)', density=True)
    ax1.hist(large_swings["bars_duration"], bins=40, range=(1, 80), alpha=0.6, color='#00E5FF', label=f'Large Swings (>=3 ATR, Median={large_swings["bars_duration"].median():.0f} bars / {large_swings["bars_duration"].median()*15/60:.1f}h)', density=True)
    ax1.axvline(large_swings["bars_duration"].median(), color='#00E5FF', linestyle='--', linewidth=2)
    ax1.axvline(small_swings["bars_duration"].median(), color='#FF5252', linestyle='--', linewidth=2)
    ax1.set_title("Duration Distribution: Number of M15 Candles per Swing", color='#FFFFFF', fontsize=12, fontweight='bold', pad=12)
    ax1.set_xlabel("Number of Candles (M15 Bars)", color='#A0AEC0', fontsize=10)
    ax1.set_ylabel("Density", color='#A0AEC0', fontsize=10)
    ax1.legend(loc='upper right', facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0')
    ax1.grid(color='#2D3748', linestyle='--', alpha=0.5)

    # Panel 2: SHAP Feature Importance Ranking
    ax2 = axes[0, 1]
    top_shap = shap_df.head(10).sort_values("Mean_|SHAP|", ascending=True)
    y_pos = np.arange(len(top_shap))
    ax2.barh(y_pos, top_shap["Mean_|SHAP|"], color='#7C4DFF', edgecolor='#9575CD')
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(top_shap["Feature"], color='#E2E8F0', fontsize=9)
    ax2.set_title("Top 10 Features Driving Large Swings (SHAP Values)", color='#FFFFFF', fontsize=12, fontweight='bold', pad=12)
    ax2.set_xlabel("Mean Absolute SHAP Value", color='#A0AEC0', fontsize=10)
    ax2.grid(color='#2D3748', linestyle='--', alpha=0.5)

    # Panel 3: Precision vs Recall at Gating Thresholds
    ax3 = axes[1, 0]
    th_grid = np.linspace(0.30, 0.65, 30)
    precs = [precision_score(y_test, (preds_prob_test >= t).astype(int), zero_division=0) * 100 for t in th_grid]
    recs = [recall_score(y_test, (preds_prob_test >= t).astype(int), zero_division=0) * 100 for t in th_grid]
    
    ax3.plot(th_grid, precs, color='#00E676', linewidth=2.5, marker='o', label='Precision (% Swings that Reach >= 3 ATR)')
    ax3.plot(th_grid, recs, color='#FF9100', linewidth=2.5, marker='s', label='Recall (% Large Swings Captured)')
    ax3.axhline(y_test.mean()*100, color='#A0AEC0', linestyle=':', label=f'Base Rate ({y_test.mean()*100:.1f}%)')
    ax3.set_title("OOS Early Swing Prediction Performance vs Probability Gate", color='#FFFFFF', fontsize=12, fontweight='bold', pad=12)
    ax3.set_xlabel("Model Probability Threshold", color='#A0AEC0', fontsize=10)
    ax3.set_ylabel("Percentage (%)", color='#A0AEC0', fontsize=10)
    ax3.legend(loc='center right', facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0')
    ax3.grid(color='#2D3748', linestyle='--', alpha=0.5)

    # Panel 4: Swings by Session
    ax4 = axes[1, 1]
    sessions = ["Asian (00-05)", "London (07-11)", "NY Overlap (12-16)", "NY Afternoon (17-20)"]
    pct_large_by_session = [
        swings_df[swings_df["is_asian"] == 1]["is_large_swing"].mean() * 100,
        swings_df[swings_df["is_london"] == 1]["is_large_swing"].mean() * 100,
        swings_df[swings_df["is_ny_overlap"] == 1]["is_large_swing"].mean() * 100,
        swings_df[swings_df["is_ny_afternoon"] == 1]["is_large_swing"].mean() * 100
    ]
    bars = ax4.bar(sessions, pct_large_by_session, color=['#FF5252', '#00E5FF', '#7C4DFF', '#FFB300'], alpha=0.85, edgecolor='#2D3748')
    ax4.axhline(swings_df["is_large_swing"].mean() * 100, color='#FFFFFF', linestyle='--', label=f'Baseline Average ({swings_df["is_large_swing"].mean()*100:.1f}%)')
    ax4.set_title("Probability of Swing Reaching >= 3.0x ATR by Inception Session", color='#FFFFFF', fontsize=12, fontweight='bold', pad=12)
    ax4.set_ylabel("Probability of Large Swing (%)", color='#A0AEC0', fontsize=10)
    for bar in bars:
        h = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., h + 0.8, f"{h:.1f}%", ha='center', va='bottom', color='#E2E8F0', fontsize=10, fontweight='bold')
    ax4.legend(loc='lower right', facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0')
    ax4.grid(color='#2D3748', linestyle='--', alpha=0.5)

    plt.tight_layout()
    chart_path = PROJECT_ROOT / "research" / "usdcad_large_swings_research.png"
    plt.savefig(chart_path, dpi=150)
    plt.close()
    print(f"Chart saved to {chart_path}")

    # Copy to brain artifact directory
    brain_path = Path(r"C:\Users\amitr\.gemini\antigravity\brain\5b4b00c0-014c-4ad8-bb8b-8c932deddc0a\usdcad_large_swings_research.png")
    import shutil
    shutil.copy(chart_path, brain_path)
    print(f"Copied to brain artifact: {brain_path}")

if __name__ == "__main__":
    main()
