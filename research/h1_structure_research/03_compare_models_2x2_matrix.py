"""
2x2 Matrix Comparative Evaluation for EUR/USD (ANT_FOREX)
Evaluates 4 configurations on out-of-sample data:
1. Baseline: Base M1 + Base M3 (Current Production)
2. Config A:  Base M1 + New M3
3. Config B:  New M1  + Base M3
4. Config C:  New M1  + New M3
Computes Win%, Return%, Total Pips, Net PnL, Profit Factor, Max Drawdown.
"""

import sys
import os
from pathlib import Path
from typing import Dict, Any, List, Tuple
from datetime import datetime, timezone

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb

from data.data_loader import load_candles, get_pip_multiplier
from data.db_manager import get_pair_parameters
from data.macro_data_loader import align_macro_features
from research.h1_structure_research.h1_features import compute_h1_structural_features
from analysis.simulation_engine import (
    run_forex_simulation, compute_ml_probabilities, compute_model3_probabilities
)

DATA_PATH = PROJECT_ROOT / "data" / "historical" / "EURUSD_M15.parquet"
MODEL_DIR = PROJECT_ROOT / "models"
OUT_DIR = PROJECT_ROOT / "research" / "h1_structure_research"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def compute_new_m1_probabilities(df: pd.DataFrame) -> np.ndarray:
    """Computes probabilities using New Model 1 with H1 Structure and Anti-Chase features."""
    m1_new_payload = joblib.load(MODEL_DIR / "lgbm_eurusd_m1_new.joblib")
    model = m1_new_payload["model"]
    feature_cols = m1_new_payload["feature_cols"]

    # Build features
    df_feat = compute_h1_structural_features(df, symbol="EURUSD")
    df_feat = align_macro_features(df_feat, "EURUSD")

    close = df_feat["close"]
    high = df_feat["high"]
    low = df_feat["low"]
    vol = df_feat["volume"]

    df_feat["ret_1"] = close.pct_change(1)
    df_feat["ret_3"] = close.pct_change(3)
    df_feat["ret_6"] = close.pct_change(6)
    df_feat["ret_12"] = close.pct_change(12)

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df_feat["rsi_14"] = 100 - (100 / (1 + (gain / (loss + 1e-10))))

    df_feat["dist_ema20"] = (close / close.ewm(span=20).mean()) - 1
    df_feat["dist_ema50"] = (close / close.ewm(span=50).mean()) - 1
    df_feat["dist_ema200"] = (close / close.ewm(span=200).mean()) - 1
    df_feat["ema_spread"] = (close.ewm(span=20).mean() / close.ewm(span=50).mean()) - 1

    df_feat["atr_pct"] = ((high - low) / close).rolling(14).mean()
    df_feat["vol_ratio"] = vol / (vol.rolling(20).mean() + 1e-5)
    df_feat["candle_body_ratio"] = (close - df_feat["open"]).abs() / (high - low + 1e-5)

    time_series = pd.to_datetime(df_feat["time"], utc=True)
    df_feat["hour"] = time_series.dt.hour
    df_feat["day_of_week"] = time_series.dt.dayofweek

    # Fill NaNs
    for c in feature_cols:
        if c not in df_feat.columns:
            df_feat[c] = 0.0
        df_feat[c] = df_feat[c].ffill().bfill().fillna(0.0)

    X = df_feat[feature_cols].values
    probs = model.predict_proba(X)[:, 1]
    return probs


def compute_new_m3_probabilities(df: pd.DataFrame, m1_probs: np.ndarray, direction: int = 1) -> np.ndarray:
    """Computes probabilities using New Model 3 with H1 Structural Headroom."""
    m3_new_payload = joblib.load(MODEL_DIR / "lgbm_eurusd_m3_new.joblib")
    model = m3_new_payload["model"]
    feature_cols = m3_new_payload["feature_cols"]

    df_feat = compute_h1_structural_features(df, symbol="EURUSD")
    df_feat = align_macro_features(df_feat, "EURUSD")

    # Synthetic triangular cross
    try:
        eurjpy = pd.read_parquet(PROJECT_ROOT / "data" / "historical" / "EURJPY_M15.parquet")
        usdjpy = pd.read_parquet(PROJECT_ROOT / "data" / "historical" / "USDJPY_M15.parquet")
        eurjpy_ret = eurjpy["close"].pct_change(3).values
        usdjpy_ret = usdjpy["close"].pct_change(3).values
        synthetic_eurusd_ret = eurjpy_ret - usdjpy_ret
        if len(synthetic_eurusd_ret) == len(df):
            tri_mom = synthetic_eurusd_ret
        else:
            tri_mom = df["close"].pct_change(3).values
    except Exception:
        tri_mom = df["close"].pct_change(3).values

    dxy_mom = df_feat["dxy_ret_1d"].values if "dxy_ret_1d" in df_feat.columns else np.zeros(len(df))
    us10y_mom = df_feat["us10y_diff_1d"].values if "us10y_diff_1d" in df_feat.columns else np.zeros(len(df))
    risk_mom = df_feat["risk_sentiment"].values if "risk_sentiment" in df_feat.columns else np.zeros(len(df))

    headroom = df_feat["h1_headroom_buy"].values if direction == 1 else df_feat["h1_headroom_sell"].values
    h1_struct = df_feat["h1_structure_state"].values
    struct_concordance = direction * h1_struct

    m3_input = pd.DataFrame({
        "trade_direction": np.full(len(df), direction),
        "primary_prob": m1_probs,
        "conviction_strength": np.abs(m1_probs - 0.50),
        "dxy_tailwind": direction * (-dxy_mom),
        "yield_tailwind": direction * (-us10y_mom),
        "risk_sentiment_tailwind": direction * risk_mom,
        "triangular_tailwind": direction * tri_mom,
        "h1_headroom_ratio": headroom,
        "h1_structure_concordance": struct_concordance,
        "h1_trend_slope_aligned": direction * df_feat["h1_trend_slope"].values,
        "h1_dist_to_mean_aligned": direction * (-df_feat["h1_dist_to_mean"].values)
    })

    for c in feature_cols:
        if c not in m3_input.columns:
            m3_input[c] = 0.0
        m3_input[c] = m3_input[c].ffill().bfill().fillna(0.0)

    X = m3_input[feature_cols].values
    probs = model.predict_proba(X)[:, 1]
    return probs


def run_comparative_matrix():
    print(f"\n=======================================================")
    print(f"📊 EUR/USD 2x2 ARCHITECTURAL MATRIX COMPARISON")
    print(f"=======================================================\n")

    # Load 1-Year Out-of-Sample Evaluation Dataset
    df_eval = load_candles("EURUSD", timeframe_str="M15", date_range="1 Year")
    print(f"Evaluation Dataset: {len(df_eval):,} M15 bars ({df_eval['time'].min()} to {df_eval['time'].max()})")

    # Parameters from production DB
    params = get_pair_parameters("EURUSD")
    sl_atr = float(params.get("sl_atr_mult", 1.85))
    tp_atr = float(params.get("tp_atr_mult", 2.98))
    hold_bars = int(params.get("max_hold_bars", 14))
    capital = 10000.0
    lot_size = 0.10

    print(f"Calibrated Risk Profile: SL {sl_atr}x ATR | TP {tp_atr}x ATR | Max Hold: {hold_bars} bars\n")

    # 1. Precalculate Probabilities
    print("Computing Baseline M1 Probabilities...")
    p_m1_base = compute_ml_probabilities(df_eval, "EURUSD", timeframe="M15")

    print("Computing New M1 (H1 Structure + Anti-Chase) Probabilities...")
    p_m1_new = compute_new_m1_probabilities(df_eval)

    print("Computing Baseline M3 Probabilities...")
    p_m3_base_long = compute_model3_probabilities(df_eval, "EURUSD", direction=1, timeframe="M15")
    p_m3_base_short = compute_model3_probabilities(df_eval, "EURUSD", direction=-1, timeframe="M15")

    print("Computing New M3 (H1 Headroom + Confluence) Probabilities...")
    p_m3_new_long = compute_new_m3_probabilities(df_eval, p_m1_new, direction=1)
    p_m3_new_short = compute_new_m3_probabilities(df_eval, p_m1_new, direction=-1)

    configurations = [
        {
            "name": "1. Current: Base M1 + Base M3",
            "m1_probs": p_m1_base,
            "m3_long": p_m3_base_long,
            "m3_short": p_m3_base_short,
            "use_m3": True,
            "m3_thresh": 0.65
        },
        {
            "name": "2. Config A: Base M1 + New M3 (Headroom)",
            "m1_probs": p_m1_base,
            "m3_long": p_m3_new_long,
            "m3_short": p_m3_new_short,
            "use_m3": True,
            "m3_thresh": 0.65
        },
        {
            "name": "3. Config B: New M1 (H1 Struct) + Base M3",
            "m1_probs": p_m1_new,
            "m3_long": p_m3_base_long,
            "m3_short": p_m3_base_short,
            "use_m3": True,
            "m3_thresh": 0.65
        },
        {
            "name": "4. Config C: New M1 + New M3 (Unified H1)",
            "m1_probs": p_m1_new,
            "m3_long": p_m3_new_long,
            "m3_short": p_m3_new_short,
            "use_m3": True,
            "m3_thresh": 0.65
        }
    ]

    results = []

    for cfg in configurations:
        print(f"\nSimulating: {cfg['name']}...")
        # Inject precalculated M1 into df for simulator
        df_sim = df_eval.copy()
        
        # Run simulation
        tdf, eq_series, metrics = run_forex_simulation(
            df=df_sim,
            symbol="EURUSD",
            target_mode="ATR Multipliers",
            sl_atr_mult=sl_atr,
            tp_atr_mult=tp_atr,
            max_hold_bars=hold_bars,
            filter_chop=True,
            spread_pips=0.8,
            lot_size=lot_size,
            capital=capital,
            engine_mode="LightGBM ML Conviction",
            long_thresh=0.53,
            short_thresh=0.47,
            enable_breakeven=True,
            breakeven_trigger_pips=10.0,
            use_model3_gate=cfg["use_m3"],
            model3_threshold=cfg["m3_thresh"],
            ml_probs_custom=cfg["m1_probs"],
            m3_probs_long=cfg["m3_long"],
            m3_probs_short=cfg["m3_short"]
        )

        n_trades = len(tdf)
        wins = int((tdf["pnl"] > 0).sum()) if n_trades > 0 else 0
        wr = (wins / n_trades * 100.0) if n_trades > 0 else 0.0
        pnl = float(tdf["pnl"].sum()) if n_trades > 0 else 0.0
        pips = float(tdf["pips"].sum()) if n_trades > 0 else 0.0
        ret_pct = (pnl / capital) * 100.0
        
        gw = float(tdf[tdf["pnl"] > 0]["pnl"].sum()) if wins > 0 else 0.0
        gl = abs(float(tdf[tdf["pnl"] < 0]["pnl"].sum())) if (n_trades - wins) > 0 else 0.0
        pf = (gw / gl) if gl > 0 else (99.9 if gw > 0 else 0.0)
        avg_pip = (pips / n_trades) if n_trades > 0 else 0.0

        # Max drawdown
        if not eq_series.empty:
            peak = eq_series.cummax()
            dd = (eq_series - peak) / peak
            max_dd = abs(float(dd.min())) * 100.0
        else:
            max_dd = 0.0

        results.append({
            "Configuration": cfg["name"],
            "Trades": n_trades,
            "Wins": wins,
            "Win Rate (%)": round(wr, 1),
            "Profit Factor": round(pf, 2),
            "Net Pips": round(pips, 1),
            "Net PnL ($)": round(pnl, 2),
            "Return (%)": round(ret_pct, 2),
            "Avg Pip/Tr": round(avg_pip, 1),
            "Max DD (%)": round(max_dd, 2)
        })

    res_df = pd.DataFrame(results)
    res_df.to_csv(OUT_DIR / "eurusd_2x2_matrix_comparison.csv", index=False)

    print("\n=======================================================")
    print("🏆 FINAL 2x2 COMPARATIVE MATRIX AUDIT RESULTS")
    print("=======================================================")
    print(res_df.to_string(index=False))


if __name__ == "__main__":
    run_comparative_matrix()
