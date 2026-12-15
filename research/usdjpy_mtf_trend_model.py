"""
RESEARCH PROJECT: USD/JPY Multi-Timeframe Trend Prediction Engine (MTF-TrendNet)
Predicts directional trend regime (Bullish Long vs Bearish Short) across:
1. Daily (D1) - 5-Day Horizon
2. 4-Hour (H4) - 24-Hour Horizon
3. 1-Hour (H1) - 6-Hour Horizon

Strictly a Research Project (Not Deployed to Production).
Models saved exclusively in models/research/.
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import json
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, confusion_matrix
import warnings
warnings.filterwarnings("ignore")

def build_mtf_features():
    print("\n[Phase 1] Loading base M15 dataset and engineering MTF indicators...")
    feat_path = PROJECT_ROOT / "data" / "processed" / "usdjpy_m15_features.parquet"
    df = pd.read_parquet(feat_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # 1. H1 Resampling & Indicators
    print("   • Engineering H1 Indicators...")
    h1 = df.set_index("time").resample("1h").agg({
        "open": "first", "high": "max", "low": "min", "close": "last"
    }).dropna().reset_index()
    h1["h1_ema20"] = h1["close"].ewm(span=20, adjust=False).mean()
    h1["h1_ema50"] = h1["close"].ewm(span=50, adjust=False).mean()
    h1["h1_ema200"] = h1["close"].ewm(span=200, adjust=False).mean()
    h1_tr = np.maximum(h1["high"] - h1["low"], np.maximum(abs(h1["high"] - h1["close"].shift(1)), abs(h1["low"] - h1["close"].shift(1))))
    h1["h1_atr14"] = h1_tr.rolling(14).mean()
    h1_delta = h1["close"].diff()
    h1_gain = (h1_delta.where(h1_delta > 0, 0)).rolling(14).mean()
    h1_loss = (-h1_delta.where(h1_delta < 0, 0)).rolling(14).mean()
    h1["h1_rsi14"] = 100 - (100 / (1 + (h1_gain / (h1_loss + 1e-9))))
    h1_ema12 = h1["close"].ewm(span=12, adjust=False).mean()
    h1_ema26 = h1["close"].ewm(span=26, adjust=False).mean()
    h1_macd = h1_ema12 - h1_ema26
    h1_sig = h1_macd.ewm(span=9, adjust=False).mean()
    h1["h1_macd_hist"] = h1_macd - h1_sig
    h1["h1_ret_4b"] = (h1["close"] / h1["close"].shift(4)) - 1.0
    h1["h1_time_completed"] = h1["time"] + pd.Timedelta(hours=1)

    # 2. H4 Resampling & Indicators
    print("   • Engineering H4 Indicators...")
    h4 = df.set_index("time").resample("4h").agg({
        "open": "first", "high": "max", "low": "min", "close": "last"
    }).dropna().reset_index()
    h4["h4_ema20"] = h4["close"].ewm(span=20, adjust=False).mean()
    h4["h4_ema50"] = h4["close"].ewm(span=50, adjust=False).mean()
    h4["h4_ema200"] = h4["close"].ewm(span=200, adjust=False).mean()
    h4_tr = np.maximum(h4["high"] - h4["low"], np.maximum(abs(h4["high"] - h4["close"].shift(1)), abs(h4["low"] - h4["close"].shift(1))))
    h4["h4_atr14"] = h4_tr.rolling(14).mean()
    h4_delta = h4["close"].diff()
    h4_gain = (h4_delta.where(h4_delta > 0, 0)).rolling(14).mean()
    h4_loss = (-h4_delta.where(h4_delta < 0, 0)).rolling(14).mean()
    h4["h4_rsi14"] = 100 - (100 / (1 + (h4_gain / (h4_loss + 1e-9))))
    h4_ema12 = h4["close"].ewm(span=12, adjust=False).mean()
    h4_ema26 = h4["close"].ewm(span=26, adjust=False).mean()
    h4_macd = h4_ema12 - h4_ema26
    h4_sig = h4_macd.ewm(span=9, adjust=False).mean()
    h4["h4_macd_hist"] = h4_macd - h4_sig
    h4["h4_ret_6b"] = (h4["close"] / h4["close"].shift(6)) - 1.0
    h4["h4_time_completed"] = h4["time"] + pd.Timedelta(hours=4)

    # 3. D1 Resampling & Indicators
    print("   • Engineering Daily (D1) Indicators...")
    d1 = df.set_index("time").resample("1D").agg({
        "open": "first", "high": "max", "low": "min", "close": "last"
    }).dropna().reset_index()
    d1["d1_ema20"] = d1["close"].ewm(span=20, adjust=False).mean()
    d1["d1_ema50"] = d1["close"].ewm(span=50, adjust=False).mean()
    d1["d1_ema200"] = d1["close"].ewm(span=200, adjust=False).mean()
    d1_tr = np.maximum(d1["high"] - d1["low"], np.maximum(abs(d1["high"] - d1["close"].shift(1)), abs(d1["low"] - d1["close"].shift(1))))
    d1["d1_atr14"] = d1_tr.rolling(14).mean()
    d1_delta = d1["close"].diff()
    d1_gain = (d1_delta.where(d1_delta > 0, 0)).rolling(14).mean()
    d1_loss = (-d1_delta.where(d1_delta < 0, 0)).rolling(14).mean()
    d1["d1_rsi14"] = 100 - (100 / (1 + (d1_gain / (d1_loss + 1e-9))))
    d1_ema12 = d1["close"].ewm(span=12, adjust=False).mean()
    d1_ema26 = d1["close"].ewm(span=26, adjust=False).mean()
    d1_macd = d1_ema12 - d1_ema26
    d1_sig = d1_macd.ewm(span=9, adjust=False).mean()
    d1["d1_macd_hist"] = d1_macd - d1_sig
    d1["d1_ret_5d"] = (d1["close"] / d1["close"].shift(5)) - 1.0
    d1["d1_ret_20d"] = (d1["close"] / d1["close"].shift(20)) - 1.0
    d1["d1_time_completed"] = d1["time"] + pd.Timedelta(days=1)

    # 4. Strict Backward Temporal Merge (Zero Lookahead Bias)
    print("   • Merging HTF indicators into M15 base strictly via backward temporal alignment...")
    h1_cols = ["h1_time_completed", "h1_ema20", "h1_ema50", "h1_ema200", "h1_atr14", "h1_rsi14", "h1_macd_hist", "h1_ret_4b"]
    h4_cols = ["h4_time_completed", "h4_ema20", "h4_ema50", "h4_ema200", "h4_atr14", "h4_rsi14", "h4_macd_hist", "h4_ret_6b"]
    d1_cols = ["d1_time_completed", "d1_ema20", "d1_ema50", "d1_ema200", "d1_atr14", "d1_rsi14", "d1_macd_hist", "d1_ret_5d", "d1_ret_20d"]

    merged = pd.merge_asof(df.sort_values("time"), h1[h1_cols].sort_values("h1_time_completed"), left_on="time", right_on="h1_time_completed", direction="backward")
    merged = pd.merge_asof(merged.sort_values("time"), h4[h4_cols].sort_values("h4_time_completed"), left_on="time", right_on="h4_time_completed", direction="backward")
    merged = pd.merge_asof(merged.sort_values("time"), d1[d1_cols].sort_values("d1_time_completed"), left_on="time", right_on="d1_time_completed", direction="backward")

    # 5. Relative Distance & Spread Metrics
    print("   • Computing multi-timeframe normalized distance & spread metrics...")
    c = merged["close"].values
    merged["dist_h1_ema50_atr"] = (c - merged["h1_ema50"].values) / (merged["h1_atr14"].values + 1e-6)
    merged["dist_h1_ema200_atr"] = (c - merged["h1_ema200"].values) / (merged["h1_atr14"].values + 1e-6)
    merged["h1_ema_spread_20_50"] = (merged["h1_ema20"].values - merged["h1_ema50"].values) / (merged["h1_atr14"].values + 1e-6)

    merged["dist_h4_ema50_atr"] = (c - merged["h4_ema50"].values) / (merged["h4_atr14"].values + 1e-6)
    merged["dist_h4_ema200_atr"] = (c - merged["h4_ema200"].values) / (merged["h4_atr14"].values + 1e-6)
    merged["h4_ema_spread_20_50"] = (merged["h4_ema20"].values - merged["h4_ema50"].values) / (merged["h4_atr14"].values + 1e-6)

    merged["dist_d1_ema50_atr"] = (c - merged["d1_ema50"].values) / (merged["d1_atr14"].values + 1e-6)
    merged["dist_d1_ema200_atr"] = (c - merged["d1_ema200"].values) / (merged["d1_atr14"].values + 1e-6)
    merged["d1_ema_spread_20_50"] = (merged["d1_ema20"].values - merged["d1_ema50"].values) / (merged["d1_atr14"].values + 1e-6)
    merged["d1_ema_spread_50_200"] = (merged["d1_ema50"].values - merged["d1_ema200"].values) / (merged["d1_atr14"].values + 1e-6)

    # 6. Construct Forward Trend Targets
    print("   • Constructing forward multi-horizon trend targets...")
    # H1 Target: Direction 6 hours later (24 M15 bars)
    merged["target_h1"] = (merged["close"].shift(-24) > merged["close"]).astype(int)
    # H4 Target: Direction 24 hours later (96 M15 bars)
    merged["target_h4"] = (merged["close"].shift(-96) > merged["close"]).astype(int)
    # D1 Target: Direction 5 days later (480 M15 bars)
    merged["target_d1"] = (merged["close"].shift(-480) > merged["close"]).astype(int)

    return merged

def train_and_evaluate():
    df = build_mtf_features()

    # Define Feature Sets for Each Horizon
    macro_features = [
        "us_10y", "us_2y", "us10y_diff_1d", "us2y_diff_1d", "yield_curve_2_10", "yield_curve_diff_1d",
        "vix", "vix_diff_1d", "dxy", "dxy_diff_1d", "sofr_12m", "us_surprise",
        "jpy_broad_ret_4b", "dxy_ex_jpy_ret_4b", "usd_vs_jpy_driver",
        "mins_to_tokyo_fix", "gotobi_day", "dist_to_zone", "zone_regime"
    ]

    h1_features = macro_features + [
        "dist_h1_ema50_atr", "dist_h1_ema200_atr", "h1_ema_spread_20_50",
        "h1_rsi14", "h1_macd_hist", "h1_ret_4b",
        "dist_h4_ema50_atr", "h4_rsi14",
        "dist_ema200_atr", "rsi_14", "atr_ratio"
    ]

    h4_features = macro_features + [
        "dist_h4_ema50_atr", "dist_h4_ema200_atr", "h4_ema_spread_20_50",
        "h4_rsi14", "h4_macd_hist", "h4_ret_6b",
        "dist_d1_ema50_atr", "d1_rsi14",
        "dist_h1_ema50_atr", "h1_macd_hist"
    ]

    d1_features = macro_features + [
        "dist_d1_ema50_atr", "dist_d1_ema200_atr", "d1_ema_spread_20_50", "d1_ema_spread_50_200",
        "d1_rsi14", "d1_macd_hist", "d1_ret_5d", "d1_ret_20d",
        "dist_h4_ema50_atr", "h4_macd_hist"
    ]

    # Split: Train (< 2025-10-01) vs Out-of-Sample Holdout (>= 2025-10-01)
    split_date = "2025-10-01"
    train_mask = (df["time"] < split_date) & df["target_d1"].notna() & df["d1_ema200"].notna()
    test_mask = (df["time"] >= split_date) & (df["time"] <= "2026-10-01") & df["target_d1"].notna()

    train_df = df[train_mask].copy().reset_index(drop=True)
    test_df = df[test_mask].copy().reset_index(drop=True)

    print(f"\n[Phase 2] Train / Test Dataset Split:")
    print(f"   • Train Set (2022-2025): {len(train_df)} M15 bars (~3 Years)")
    print(f"   • Test Set  (2025-2026): {len(test_df)} M15 bars (~1-Year Holdout)")

    # -------------------------------------------------------------------------
    # 1. Train Daily (D1) Trend Model
    # -------------------------------------------------------------------------
    print("\n" + "=" * 90)
    print("🤖 TRAINING MODEL 1: DAILY (D1) TREND CLASSIFIER (5-DAY FORWARD HORIZON)")
    print("=" * 90)
    X_tr_d1 = train_df[d1_features].values
    y_tr_d1 = train_df["target_d1"].values
    X_te_d1 = test_df[d1_features].values
    y_te_d1 = test_df["target_d1"].values

    clf_d1 = lgb.LGBMClassifier(
        n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=50,
        random_state=42, n_jobs=-1, verbose=-1
    )
    clf_d1.fit(X_tr_d1, y_tr_d1)

    p_d1_prob = clf_d1.predict_proba(X_te_d1)[:, 1]
    p_d1_pred = (p_d1_prob >= 0.50).astype(int)

    acc_d1 = accuracy_score(y_te_d1, p_d1_pred) * 100
    auc_d1 = roc_auc_score(y_te_d1, p_d1_prob)
    prec_d1 = precision_score(y_te_d1, p_d1_pred) * 100
    rec_d1 = recall_score(y_te_d1, p_d1_pred) * 100
    cm_d1 = confusion_matrix(y_te_d1, p_d1_pred)

    print(f"Daily Model Out-of-Sample Results:")
    print(f"   • Accuracy          : {acc_d1:.2f}%")
    print(f"   • ROC-AUC Score     : {auc_d1:.4f}")
    print(f"   • Bullish Precision : {prec_d1:.2f}% (Recall: {rec_d1:.2f}%)")
    print(f"   • Confusion Matrix  : [Bear Correct: {cm_d1[0,0]}, Bear False: {cm_d1[0,1]} | Bull False: {cm_d1[1,0]}, Bull Correct: {cm_d1[1,1]}]")

    # -------------------------------------------------------------------------
    # 2. Train 4-Hour (H4) Trend Model
    # -------------------------------------------------------------------------
    print("\n" + "=" * 90)
    print("🤖 TRAINING MODEL 2: 4-HOUR (H4) TREND CLASSIFIER (24-HOUR HORIZON)")
    print("=" * 90)
    X_tr_h4 = train_df[h4_features].values
    y_tr_h4 = train_df["target_h4"].values
    X_te_h4 = test_df[h4_features].values
    y_te_h4 = test_df["target_h4"].values

    clf_h4 = lgb.LGBMClassifier(
        n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=50,
        random_state=42, n_jobs=-1, verbose=-1
    )
    clf_h4.fit(X_tr_h4, y_tr_h4)

    p_h4_prob = clf_h4.predict_proba(X_te_h4)[:, 1]
    p_h4_pred = (p_h4_prob >= 0.50).astype(int)

    acc_h4 = accuracy_score(y_te_h4, p_h4_pred) * 100
    auc_h4 = roc_auc_score(y_te_h4, p_h4_prob)
    prec_h4 = precision_score(y_te_h4, p_h4_pred) * 100
    rec_h4 = recall_score(y_te_h4, p_h4_pred) * 100
    cm_h4 = confusion_matrix(y_te_h4, p_h4_pred)

    print(f"H4 Model Out-of-Sample Results:")
    print(f"   • Accuracy          : {acc_h4:.2f}%")
    print(f"   • ROC-AUC Score     : {auc_h4:.4f}")
    print(f"   • Bullish Precision : {prec_h4:.2f}% (Recall: {rec_h4:.2f}%)")
    print(f"   • Confusion Matrix  : [Bear Correct: {cm_h4[0,0]}, Bear False: {cm_h4[0,1]} | Bull False: {cm_h4[1,0]}, Bull Correct: {cm_h4[1,1]}]")

    # -------------------------------------------------------------------------
    # 3. Train 1-Hour (H1) Trend Model
    # -------------------------------------------------------------------------
    print("\n" + "=" * 90)
    print("🤖 TRAINING MODEL 3: 1-HOUR (H1) TREND CLASSIFIER (6-HOUR HORIZON)")
    print("=" * 90)
    X_tr_h1 = train_df[h1_features].values
    y_tr_h1 = train_df["target_h1"].values
    X_te_h1 = test_df[h1_features].values
    y_te_h1 = test_df["target_h1"].values

    clf_h1 = lgb.LGBMClassifier(
        n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=50,
        random_state=42, n_jobs=-1, verbose=-1
    )
    clf_h1.fit(X_tr_h1, y_tr_h1)

    p_h1_prob = clf_h1.predict_proba(X_te_h1)[:, 1]
    p_h1_pred = (p_h1_prob >= 0.50).astype(int)

    acc_h1 = accuracy_score(y_te_h1, p_h1_pred) * 100
    auc_h1 = roc_auc_score(y_te_h1, p_h1_prob)
    prec_h1 = precision_score(y_te_h1, p_h1_pred) * 100
    rec_h1 = recall_score(y_te_h1, p_h1_pred) * 100
    cm_h1 = confusion_matrix(y_te_h1, p_h1_pred)

    print(f"H1 Model Out-of-Sample Results:")
    print(f"   • Accuracy          : {acc_h1:.2f}%")
    print(f"   • ROC-AUC Score     : {auc_h1:.4f}")
    print(f"   • Bullish Precision : {prec_h1:.2f}% (Recall: {rec_h1:.2f}%)")
    print(f"   • Confusion Matrix  : [Bear Correct: {cm_h1[0,0]}, Bear False: {cm_h1[0,1]} | Bull False: {cm_h1[1,0]}, Bull Correct: {cm_h1[1,1]}]")

    # -------------------------------------------------------------------------
    # 4. Feature Importance Dissection (Top 8 for each timeframe)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 90)
    print("🏆 TOP FEATURE IMPORTANCES BY TIMEFRAME")
    print("=" * 90)

    for clf, feats, name in [(clf_d1, d1_features, "Daily (D1)"), (clf_h4, h4_features, "4-Hour (H4)"), (clf_h1, h1_features, "1-Hour (H1)")]:
        imp = pd.Series(clf.feature_importances_, index=feats).sort_values(ascending=False)
        print(f"\nTop 8 Features for {name} Model:")
        for rank, (feat, score) in enumerate(imp.head(8).items(), 1):
            print(f"   {rank}. {feat:<26} : {score:>5d} splits ({score/imp.sum()*100:>5.1f}%)")

    # -------------------------------------------------------------------------
    # 5. Composite Multi-Timeframe Alignment Matrix
    # -------------------------------------------------------------------------
    print("\n" + "=" * 90)
    print("🧩 COMPOSITE MULTI-TIMEFRAME ALIGNMENT POWER (1-YEAR HOLDOUT)")
    print("=" * 90)

    test_df["p_d1"] = p_d1_prob
    test_df["p_h4"] = p_h4_prob
    test_df["p_h1"] = p_h1_prob

    test_df["d1_dir"] = np.where(test_df["p_d1"] >= 0.50, "BULL", "BEAR")
    test_df["h4_dir"] = np.where(test_df["p_h4"] >= 0.50, "BULL", "BEAR")
    test_df["h1_dir"] = np.where(test_df["p_h1"] >= 0.50, "BULL", "BEAR")

    # Forward 24-hour return in pips
    test_df["fwd_24h_pips"] = (test_df["close"].shift(-96) - test_df["close"]) * 100.0

    # Composite States
    test_df["mtf_state"] = test_df["d1_dir"] + "_" + test_df["h4_dir"] + "_" + test_df["h1_dir"]

    print(f"{'MTF Alignment State':<26} | {'Bars':<6} | {'% Time':<7} | {'Avg 24h PnL':<12} | {'Bull 24h Win %':<15} | {'Edge Description'}")
    print("-" * 105)

    for state, name in [
        ("BULL_BULL_BULL", "Triple-Aligned Bull (D1+H4+H1)"),
        ("BULL_BULL_BEAR", "Bull Trend H1 Pullback"),
        ("BULL_BEAR_BEAR", "D1 Bull Deep H4/H1 Correction"),
        ("BEAR_BULL_BULL", "D1 Bear Strong H4/H1 Bounce"),
        ("BEAR_BEAR_BULL", "D1 Bear H1 Relief Bounce"),
        ("BEAR_BEAR_BEAR", "Triple-Aligned Bear (D1+H4+H1)")
    ]:
        sub = test_df[test_df["mtf_state"] == state]
        if len(sub) == 0:
            continue
        pct = len(sub) / len(test_df) * 100
        avg_pips = sub["fwd_24h_pips"].mean()
        win_bull = (sub["fwd_24h_pips"] > 0).mean() * 100
        print(f"{state:<26} | {len(sub):<6d} | {pct:>5.1f}% | {avg_pips:>+9.1f}p    | {win_bull:>13.1f}% | {name}")

    # -------------------------------------------------------------------------
    # 6. Save Research Models (Strictly in models/research/)
    # -------------------------------------------------------------------------
    res_dir = PROJECT_ROOT / "models" / "research"
    res_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump({"model": clf_d1, "features": d1_features, "acc": acc_d1, "auc": auc_d1}, res_dir / "USDJPY_MTF_D1.joblib")
    joblib.dump({"model": clf_h4, "features": h4_features, "acc": acc_h4, "auc": auc_h4}, res_dir / "USDJPY_MTF_H4.joblib")
    joblib.dump({"model": clf_h1, "features": h1_features, "acc": acc_h1, "auc": auc_h1}, res_dir / "USDJPY_MTF_H1.joblib")

    meta = {
        "pair": "USDJPY",
        "description": "Multi-Timeframe Trend Prediction Models (D1, H4, H1)",
        "train_period": "2022-09-22 to 2025-09-30",
        "holdout_period": "2025-10-01 to 2026-10-01",
        "d1_metrics": {"accuracy": acc_d1, "roc_auc": auc_d1, "precision": prec_d1, "recall": rec_d1},
        "h4_metrics": {"accuracy": acc_h4, "roc_auc": auc_h4, "precision": prec_h4, "recall": rec_h4},
        "h1_metrics": {"accuracy": acc_h1, "roc_auc": auc_h1, "precision": prec_h1, "recall": rec_h1},
        "features": {
            "d1": d1_features,
            "h4": h4_features,
            "h1": h1_features
        }
    }
    with open(res_dir / "USDJPY_MTF_metadata.json", "w") as f:
        json.dump(meta, f, indent=4)

    print("\n" + "=" * 90)
    print("💾 RESEARCH MODELS & METADATA PRESERVED IN models/research/")
    print(f"   • {res_dir / 'USDJPY_MTF_D1.joblib'}")
    print(f"   • {res_dir / 'USDJPY_MTF_H4.joblib'}")
    print(f"   • {res_dir / 'USDJPY_MTF_H1.joblib'}")
    print(f"   • {res_dir / 'USDJPY_MTF_metadata.json'}")
    print("   [NOTE: Strictly isolated in research. Zero live production changes.]")
    print("=" * 90)

if __name__ == "__main__":
    train_and_evaluate()
