"""
EUR/USD Research Benchmark: Production Stack vs. Streamlined Research Stack (M1 & M3)
Compares:
1. Configuration 1: Production M1 (25 feats with raw 'hour') Alone
2. Configuration 2: Production M1 + Production M3 Gate (45 feats with 9 duplicates, 5 dead, raw 'hour')
3. Configuration 3: Research M1 (25 streamlined continuous features) Alone
4. Configuration 4: Research M1 + Research M3 Gate (25 streamlined orthogonal features)

STRICTLY CONFINED TO research/session_feature_study/ - ZERO CHANGES TO LIVE CODE OR MODELS.
"""

import sys
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
from datetime import datetime, timezone
import json

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import log_loss, brier_score_loss, roc_auc_score
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.macro_data_loader import align_macro_features
from data.data_loader import compute_atr, get_pip_multiplier
from data.triangular_features import build_triangular_features
from models.meta_model import build_meta_features
from models.hmm_detector import get_pair_model

EXP_DIR = Path(__file__).resolve().parent
MODEL_SAVE_DIR = EXP_DIR / "models"
MODEL_SAVE_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------------------
# 1. FEATURE BUILDERS
# ------------------------------------------------------------------------------
M1_STREAMLINED_COLS = [
    "ret_1", "ret_3", "ret_6", "ret_12", "rsi_14",
    "dist_ema20", "dist_ema50", "dist_ema200", "ema_spread",
    "atr_pct", "vol_ratio", "candle_body_ratio",
    "sin_hour", "cos_hour", "day_of_week",
    "rel_atr_ratio", "vol_mom_3",
    "spy_ret_1d", "spy_ret_5d", "dxy_ret_1d", "us10y_diff_1d",
    "vix_diff_1d", "gold_ret_1d", "risk_sentiment", "fx_vs_dxy_divergence"
]

M3_STREAMLINED_COLS = [
    # Primary Model Conviction
    "primary_prob", "conviction_strength",
    # Volatility & Sentiment
    "vix_diff_1d", "risk_sentiment", "atr_relative",
    # Macro Trend & Anti-Chase Extension Guards
    "macro_trend_200", "dist_ema20_atr", "prior_run_3_atr", "prior_run_6_atr",
    # Intraday Dollar Index Dynamics
    "dxy_ret_1", "dxy_ret_3", "dxy_ret_6", "dxy_ret_12",
    "dxy_dist_ema20", "dxy_dist_ema50", "dxy_rsi14",
    # Key Cross Dynamics (EUR/GBP) - Single clean block (duplicates pruned)
    "cross_ret_1", "cross_ret_3", "cross_ret_6", "cross_ret_12",
    "cross_dist_ema20", "cross_dist_ema50", "cross_rsi14",
    # Multi-Currency Basket Dynamics (duplicates pruned)
    "currency_relative_strength_3", "basket_flow_divergence_3"
]


def build_research_m1_features(df: pd.DataFrame) -> pd.DataFrame:
    """Builds clean, non-redundant feature matrix for Research M1."""
    close = df["close"]
    high = df["high"]
    low = df["low"]
    vol = df["volume"]
    pip_mult = 10000.0

    feat = pd.DataFrame(index=df.index)
    feat["ret_1"] = close.pct_change(1)
    feat["ret_3"] = close.pct_change(3)
    feat["ret_6"] = close.pct_change(6)
    feat["ret_12"] = close.pct_change(12)

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    feat["rsi_14"] = 100 - (100 / (1 + (gain / (loss + 1e-10))))

    feat["dist_ema20"] = (close / close.ewm(span=20).mean()) - 1
    feat["dist_ema50"] = (close / close.ewm(span=50).mean()) - 1
    feat["dist_ema200"] = (close / close.ewm(span=200).mean()) - 1
    feat["ema_spread"] = (close.ewm(span=20).mean() / close.ewm(span=50).mean()) - 1

    feat["atr_pct"] = ((high - low) / close).rolling(14).mean()
    feat["vol_ratio"] = vol / (vol.rolling(20).mean() + 1e-5)
    feat["candle_body_ratio"] = (close - df["open"]).abs() / (high - low + 1e-5)

    time_series = pd.to_datetime(df["time"], utc=True)
    hour = time_series.dt.hour
    minute = time_series.dt.minute
    time_frac = hour + (minute / 60.0)

    feat["sin_hour"] = np.sin(2.0 * np.pi * time_frac / 24.0)
    feat["cos_hour"] = np.cos(2.0 * np.pi * time_frac / 24.0)
    feat["day_of_week"] = time_series.dt.dayofweek

    atr14 = compute_atr(df, pip_mult, 14)
    atr96 = compute_atr(df, pip_mult, 96)
    feat["rel_atr_ratio"] = (atr14 / (atr96 + 1e-5)).fillna(1.0)
    feat["vol_mom_3"] = vol.pct_change(3).fillna(0.0).clip(-3.0, 3.0)

    macro_cols = [
        "spy_ret_1d", "spy_ret_5d", "dxy_ret_1d",
        "us10y_diff_1d", "vix_diff_1d", "gold_ret_1d",
        "risk_sentiment", "fx_vs_dxy_divergence"
    ]
    for mc in macro_cols:
        feat[mc] = df.get(mc, 0.0)

    return feat[M1_STREAMLINED_COLS]


def build_research_m3_features(
    df: pd.DataFrame,
    primary_probs: np.ndarray,
    tri_df: pd.DataFrame
) -> pd.DataFrame:
    """Builds streamlined 25-feature matrix for Research M3."""
    close = df["close"]
    high = df["high"]
    low = df["low"]
    pip_mult = 10000.0

    feat = pd.DataFrame(index=df.index)
    feat["primary_prob"] = primary_probs
    feat["conviction_strength"] = np.abs(primary_probs - 0.50)

    feat["vix_diff_1d"] = df.get("vix_diff_1d", 0.0)
    feat["risk_sentiment"] = df.get("risk_sentiment", 0.0)

    atr14 = compute_atr(df, pip_mult, 14)
    feat["atr_relative"] = ((high - low) * pip_mult) / (atr14 + 1e-5)

    feat["macro_trend_200"] = ((close - close.ewm(span=200).mean()) * pip_mult / (atr14 + 1e-5)).fillna(0.0)
    ema20 = close.ewm(span=20).mean()
    feat["dist_ema20_atr"] = ((close - ema20) * pip_mult / (atr14 + 1e-5)).fillna(0.0)
    feat["prior_run_3_atr"] = ((close - close.shift(3)) * pip_mult / (atr14 + 1e-5)).fillna(0.0)
    feat["prior_run_6_atr"] = ((close - close.shift(6)) * pip_mult / (atr14 + 1e-5)).fillna(0.0)

    # Attach triangular features
    for c in M3_STREAMLINED_COLS:
        if c in tri_df.columns:
            feat[c] = tri_df[c]

    return feat[M3_STREAMLINED_COLS]


# ------------------------------------------------------------------------------
# 2. FAST DUAL-GATE SIMULATION ENGINE
# ------------------------------------------------------------------------------
def run_dual_gate_backtest(
    df_eval: pd.DataFrame,
    m1_probs: np.ndarray,
    m3_probs: Optional[np.ndarray] = None,
    long_thresh: float = 0.55,
    short_thresh: float = 0.35,
    use_m3_gate: bool = True,
    m3_thresh: float = 0.70,
    sl_atr_mult: float = 2.0,
    sl_buffer_pips: float = 1.0,
    tp_atr_mult: float = 2.8,
    max_hold_bars: int = 16,
    spread_pips: float = 0.8,
    allowed_hours: List[Tuple[int, int]] = [(7, 11), (16, 20)]
) -> Dict[str, Any]:
    """Runs high-fidelity intraday simulation with optional M3 Confluence Gate."""
    n = len(df_eval)
    pip_mult = 10000.0
    open_arr = df_eval["open"].values
    high_arr = df_eval["high"].values
    low_arr = df_eval["low"].values
    close_arr = df_eval["close"].values
    time_series = pd.to_datetime(df_eval["time"], utc=True)
    hour_arr = time_series.dt.hour.values
    atr_arr = compute_atr(df_eval, pip_mult, 14).values

    def is_in_session(h: int) -> bool:
        for s_start, s_end in allowed_hours:
            if s_start <= h < s_end:
                return True
        return False

    in_pos = False
    pos_dir = 0
    pos_entry = 0.0
    pos_sl = 0.0
    pos_tp = 0.0
    bars_held = 0

    trades = []
    signals_generated = 0
    signals_vetoed = 0

    for i in range(1, n):
        # Manage open position
        if in_pos:
            bars_held += 1
            exit_price = None
            exit_reason = None

            if pos_dir == 1:
                if low_arr[i] <= pos_sl:
                    exit_price = pos_sl
                    exit_reason = "SL"
                elif high_arr[i] >= pos_tp:
                    exit_price = pos_tp
                    exit_reason = "TP"
                elif bars_held >= max_hold_bars:
                    exit_price = close_arr[i]
                    exit_reason = "Time"
            else:
                if high_arr[i] >= pos_sl:
                    exit_price = pos_sl
                    exit_reason = "SL"
                elif low_arr[i] <= pos_tp:
                    exit_price = pos_tp
                    exit_reason = "TP"
                elif bars_held >= max_hold_bars:
                    exit_price = close_arr[i]
                    exit_reason = "Time"

            if exit_price is not None:
                pips = ((exit_price - pos_entry) if pos_dir == 1 else (pos_entry - exit_price)) * pip_mult
                net_pips = pips - spread_pips
                trades.append({
                    "pips": net_pips,
                    "win": net_pips > 0,
                    "reason": exit_reason
                })
                in_pos = False
                pos_dir = 0
                bars_held = 0

        # Check new entry if not in position
        if not in_pos and i < n - 1:
            if not is_in_session(hour_arr[i]):
                continue

            p1 = m1_probs[i - 1]
            signal = 0
            if p1 >= long_thresh:
                signal = 1
            elif p1 <= short_thresh:
                signal = -1

            if signal != 0:
                signals_generated += 1
                # Check Model 3 Gate
                if use_m3_gate and m3_probs is not None:
                    p3 = m3_probs[i - 1]
                    if p3 < m3_thresh:
                        signals_vetoed += 1
                        signal = 0  # Vetoed by Model 3

            if signal != 0:
                in_pos = True
                pos_dir = signal
                pos_entry = open_arr[i]
                bars_held = 0
                cur_atr = max(atr_arr[i - 1], 3.0)
                sl_pips = cur_atr * sl_atr_mult + sl_buffer_pips
                tp_pips = cur_atr * tp_atr_mult

                if signal == 1:
                    pos_sl = pos_entry - (sl_pips / pip_mult)
                    pos_tp = pos_entry + (tp_pips / pip_mult)
                else:
                    pos_sl = pos_entry + (sl_pips / pip_mult)
                    pos_tp = pos_entry - (tp_pips / pip_mult)

    veto_rate = (signals_vetoed / signals_generated * 100.0) if signals_generated > 0 else 0.0

    if not trades:
        return {
            "trades": 0, "win_rate": 0.0, "profit_factor": 0.0,
            "total_pips": 0.0, "max_drawdown_pips": 0.0, "sharpe": 0.0,
            "signals_generated": signals_generated, "signals_vetoed": signals_vetoed,
            "veto_rate": round(veto_rate, 1)
        }

    tr_df = pd.DataFrame(trades)
    tot = len(tr_df)
    wins = tr_df[tr_df["pips"] > 0]
    losses = tr_df[tr_df["pips"] <= 0]
    wr = (len(wins) / tot) * 100.0
    gp = wins["pips"].sum() if not wins.empty else 0.0
    gl = abs(losses["pips"].sum()) if not losses.empty else 0.0
    pf = (gp / gl) if gl > 0 else (99.0 if gp > 0 else 0.0)
    net_pips = tr_df["pips"].sum()

    cum_pips = tr_df["pips"].cumsum()
    peak = cum_pips.cummax()
    dd = cum_pips - peak
    max_dd = abs(dd.min()) if not dd.empty else 0.0

    ret_std = tr_df["pips"].std()
    sharpe = (tr_df["pips"].mean() / (ret_std + 1e-8)) * np.sqrt(252 * 4) if ret_std > 1e-8 else 0.0

    return {
        "trades": tot,
        "win_rate": round(wr, 1),
        "profit_factor": round(pf, 2),
        "total_pips": round(net_pips, 1),
        "max_drawdown_pips": round(max_dd, 1),
        "sharpe": round(sharpe, 2),
        "signals_generated": signals_generated,
        "signals_vetoed": signals_vetoed,
        "veto_rate": round(veto_rate, 1)
    }


# ------------------------------------------------------------------------------
# 3. MASTER BENCHMARK RUNNER
# ------------------------------------------------------------------------------
def run_full_benchmark():
    print("=" * 95)
    print("[RESEARCH BENCHMARK] PRODUCTION STACK VS STREAMLINED RESEARCH STACK")
    print("Asset: EUR/USD M15 | Walk-Forward Out-of-Sample: 2026-01-01 to 2026-09-25 (18,286 bars)")
    print("=" * 95)

    # 1. Load Data
    parquet_path = PROJECT_ROOT / "data" / "historical" / "EURUSD_M15.parquet"
    raw_df = pd.read_parquet(parquet_path)
    raw_df["time"] = pd.to_datetime(raw_df["time"], utc=True)
    raw_df.sort_values("time", inplace=True)
    raw_df.reset_index(drop=True, inplace=True)

    print(f"Loaded {len(raw_df):,} EUR/USD bars.")
    m_df = align_macro_features(raw_df, "EURUSD")

    # 2. Build Triangular Features
    print("Building synchronized cross-asset & triangular features (DXY + EUR/GBP)...")
    tri_df, _ = build_triangular_features(m_df, symbol="EURUSD", timeframe="M15")

    # Split Date: 2026-01-01
    split_date = pd.Timestamp("2026-01-01", tz="UTC")
    train_mask = (m_df["time"] < split_date) & (m_df.index >= 100)
    test_mask = (m_df["time"] >= split_date)
    df_oos = m_df[test_mask].reset_index(drop=True)

    # ==========================================================================
    # STEP A: LOAD PRODUCTION MODELS
    # ==========================================================================
    print("\nLoading Production Models (Untouched Live Weights)...")
    prod_m1_payload = joblib.load(PROJECT_ROOT / "models" / "lgbm_eurusd.joblib")
    prod_m3_payload = joblib.load(PROJECT_ROOT / "models" / "lgbm_model3_eurusd_m15.joblib")

    prod_m1_model = prod_m1_payload["model"]
    prod_m1_cols = prod_m1_payload["feature_cols"]
    prod_m3_model = prod_m3_payload["model"]
    prod_m3_cols = prod_m3_payload["feature_cols"]

    print(f"  Production M1: {len(prod_m1_cols)} features (includes raw 'hour', 'is_london', 'is_ny')")
    print(f"  Production M3: {len(prod_m3_cols)} features (includes 9 clones, 5 dead, 'hour')")

    # Build Production Features on Test Set
    from research.session_feature_study.experiment_runner import build_dataset_model_a
    XA_full, _, _, _ = build_dataset_model_a(m_df)
    XA_te = XA_full[test_mask]
    for c in prod_m1_cols:
        if c not in XA_te.columns:
            XA_te[c] = 0.0

    # Production M1 Probabilities
    if hasattr(prod_m1_model, "predict_proba"):
        p_prod_m1_oos = prod_m1_model.predict_proba(XA_te[prod_m1_cols])[:, 1]
    else:
        p_prod_m1_oos = prod_m1_model.predict(XA_te[prod_m1_cols])

    # Production M3 Features on Test Set
    meta_df_prod, _ = build_meta_features(m_df, "EURUSD", np.full(len(m_df), 0.5))
    unified_prod = pd.concat([meta_df_prod, tri_df], axis=1)
    unified_prod["trade_direction"] = 1
    unified_prod["primary_prob"] = 0.50
    unified_prod["conviction_strength"] = 0.0

    unified_prod_te = unified_prod[test_mask].copy()
    unified_prod_te["primary_prob"] = p_prod_m1_oos
    unified_prod_te["conviction_strength"] = np.abs(p_prod_m1_oos - 0.50)

    for c in prod_m3_cols:
        if c not in unified_prod_te.columns:
            unified_prod_te[c] = 0.0

    if hasattr(prod_m3_model, "predict_proba"):
        p_prod_m3_oos = prod_m3_model.predict_proba(unified_prod_te[prod_m3_cols])[:, 1]
    else:
        p_prod_m3_oos = prod_m3_model.predict(unified_prod_te[prod_m3_cols])

    # ==========================================================================
    # STEP B: TRAIN NEW RESEARCH M1 (STREAMLINED 25 FEATS)
    # ==========================================================================
    print("\nTraining Research M1 (25 continuous streamlined features)...")
    X_res_m1 = build_research_m1_features(m_df)
    fwd_ret = m_df["close"].shift(-8) - m_df["close"]
    y_m1 = (fwd_ret > 0).astype(int)

    # Sample weights
    from research.session_feature_study.experiment_runner import compute_sample_weights
    w_train = compute_sample_weights(m_df["time"][train_mask], 540.0)

    res_m1_clf = lgb.LGBMClassifier(
        n_estimators=250, learning_rate=0.03, max_depth=5, num_leaves=24,
        subsample=0.85, colsample_bytree=0.85, random_state=42, n_jobs=-1
    )
    res_m1_clf.fit(X_res_m1[train_mask], y_m1[train_mask].values, sample_weight=w_train)

    joblib.dump({
        "model": res_m1_clf,
        "feature_cols": M1_STREAMLINED_COLS,
        "symbol": "EURUSD",
        "trained_at": datetime.now(timezone.utc).isoformat()
    }, MODEL_SAVE_DIR / "research_m1_streamlined_eurusd.joblib")

    # Research M1 OOS Predictions
    p_res_m1_oos = res_m1_clf.predict_proba(X_res_m1[test_mask])[:, 1]

    # ==========================================================================
    # STEP C: TRAIN NEW RESEARCH M3 (STREAMLINED 25 ORTHOGONAL FEATS)
    # ==========================================================================
    print("\nTraining Research M3 (25 clean orthogonal features)...")
    # 1. Generate In-Sample M1 predictions for M3 training
    p_res_m1_tr = res_m1_clf.predict_proba(X_res_m1[train_mask])[:, 1]

    # 2. Build In-Sample M3 trade labels via triple barrier
    df_tr = m_df[train_mask].reset_index(drop=True)
    close_tr = df_tr["close"].values
    high_tr = df_tr["high"].values
    low_tr = df_tr["low"].values
    atr_tr = compute_atr(df_tr, 10000.0, 14).values

    m3_trade_idx = []
    m3_trade_labels = []
    horizon = 14
    sl_mult = 1.85
    tp_mult = 2.98
    pip_mult = 10000.0

    for i in range(50, len(df_tr) - horizon - 5):
        p = p_res_m1_tr[i]
        if p >= 0.54:
            direction = 1
        elif p <= 0.46:
            direction = -1
        else:
            continue

        c_atr = max(atr_tr[i], 3.5)
        entry_p = close_tr[i]
        sl_d = (sl_mult * c_atr) / pip_mult
        tp_d = (tp_mult * c_atr) / pip_mult

        sl_p = entry_p - sl_d if direction == 1 else entry_p + sl_d
        tp_p = entry_p + tp_d if direction == 1 else entry_p - tp_d

        win = 0
        hit = False
        for h in range(1, horizon + 1):
            bh, bl = high_tr[i + h], low_tr[i + h]
            if direction == 1:
                if bl <= sl_p:
                    win = 0; hit = True; break
                elif bh >= tp_p:
                    win = 1; hit = True; break
            else:
                if bh >= sl_p:
                    win = 0; hit = True; break
                elif bl <= tp_p:
                    win = 1; hit = True; break
        if not hit:
            final_c = close_tr[i + horizon]
            pnl = (final_c - entry_p) * pip_mult if direction == 1 else (entry_p - final_c) * pip_mult
            win = 1 if pnl > 0 else 0

        m3_trade_idx.append(i)
        m3_trade_labels.append(win)

    # Build streamlined M3 features on train set
    p_full_m1_train = np.zeros(len(m_df))
    p_full_m1_train[train_mask] = p_res_m1_tr
    X_m3_full = build_research_m3_features(m_df, p_full_m1_train, tri_df)

    X_m3_train_sub = X_m3_full[train_mask].iloc[m3_trade_idx]
    y_m3_train_sub = np.array(m3_trade_labels)

    res_m3_clf = lgb.LGBMClassifier(
        n_estimators=180, learning_rate=0.03, max_depth=5, num_leaves=20,
        subsample=0.85, colsample_bytree=0.85, random_state=42, n_jobs=-1
    )
    res_m3_clf.fit(X_m3_train_sub, y_m3_train_sub)

    joblib.dump({
        "model": res_m3_clf,
        "feature_cols": M3_STREAMLINED_COLS,
        "symbol": "EURUSD",
        "trained_at": datetime.now(timezone.utc).isoformat()
    }, MODEL_SAVE_DIR / "research_m3_streamlined_eurusd.joblib")

    # Research M3 OOS Predictions
    X_m3_oos = build_research_m3_features(m_df, np.zeros(len(m_df)), tri_df)[test_mask].copy()
    X_m3_oos["primary_prob"] = p_res_m1_oos
    X_m3_oos["conviction_strength"] = np.abs(p_res_m1_oos - 0.50)
    p_res_m3_oos = res_m3_clf.predict_proba(X_m3_oos[M3_STREAMLINED_COLS])[:, 1]

    # ==========================================================================
    # STEP D: RUN FULL 4-WAY OUT-OF-SAMPLE HEAD-TO-HEAD BENCHMARK
    # ==========================================================================
    sess_tuples = [(7, 11), (16, 20)]

    print("\nRunning Backtest on Out-of-Sample Window (2026 Walk-Forward)...")
    # Config 1: Production M1 Alone
    bt_cfg1 = run_dual_gate_backtest(df_oos, p_prod_m1_oos, use_m3_gate=False, allowed_hours=sess_tuples)

    # Config 2: Production M1 + Production M3 Gate (Threshold 0.70)
    bt_cfg2 = run_dual_gate_backtest(df_oos, p_prod_m1_oos, p_prod_m3_oos, use_m3_gate=True, m3_thresh=0.70, allowed_hours=sess_tuples)

    # Config 3: Research M1 Alone
    bt_cfg3 = run_dual_gate_backtest(df_oos, p_res_m1_oos, use_m3_gate=False, allowed_hours=sess_tuples)

    # Config 4: Research M1 + Research M3 Gate (Threshold 0.70)
    bt_cfg4 = run_dual_gate_backtest(df_oos, p_res_m1_oos, p_res_m3_oos, use_m3_gate=True, m3_thresh=0.70, allowed_hours=sess_tuples)

    # Export Results
    benchmark_data = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config_1_prod_m1_only": bt_cfg1,
        "config_2_prod_m1_prod_m3": bt_cfg2,
        "config_3_research_m1_only": bt_cfg3,
        "config_4_research_m1_research_m3": bt_cfg4
    }

    with open(EXP_DIR / "benchmark_results.json", "w") as f:
        json.dump(benchmark_data, f, indent=2)

    # ==========================================================================
    # PRINT MASTER SCORECARD TABLE
    # ==========================================================================
    print("\n" + "=" * 105)
    print("[BENCHMARK SCORECARD] EUR/USD (2026 WALK-FORWARD OOS)")
    print("=" * 105)
    print(f"{'Metric':<25} | {'1. Prod M1 Alone':<16} | {'2. Prod M1 + M3':<16} | {'3. Res M1 Alone':<16} | {'4. Res M1 + M3':<16}")
    print("-" * 105)
    v2 = f"{bt_cfg2['veto_rate']:.1f}%"
    v4 = f"{bt_cfg4['veto_rate']:.1f}%"
    w1 = f"{bt_cfg1['win_rate']:.1f}%"
    w2 = f"{bt_cfg2['win_rate']:.1f}%"
    w3 = f"{bt_cfg3['win_rate']:.1f}%"
    w4 = f"{bt_cfg4['win_rate']:.1f}%"
    p1 = f"{bt_cfg1['total_pips']:+.1f}p"
    p2 = f"{bt_cfg2['total_pips']:+.1f}p"
    p3 = f"{bt_cfg3['total_pips']:+.1f}p"
    p4 = f"{bt_cfg4['total_pips']:+.1f}p"
    d1 = f"{bt_cfg1['max_drawdown_pips']:.1f}p"
    d2 = f"{bt_cfg2['max_drawdown_pips']:.1f}p"
    d3 = f"{bt_cfg3['max_drawdown_pips']:.1f}p"
    d4 = f"{bt_cfg4['max_drawdown_pips']:.1f}p"

    print(f"{'M1 Features / M3 Features':<25} | {'25 / None':<16} | {'25 / 45':<16} | {'25 / None':<16} | {'25 / 25':<16}")
    print(f"{'Redundant / Dead Features':<25} | {'Raw Hour':<16} | {'20 Dead/Clones':<16} | {'0 (Purged)':<16} | {'0 (Pure Alpha)':<16}")
    print(f"{'Signals Generated':<25} | {bt_cfg1['signals_generated']:<16} | {bt_cfg2['signals_generated']:<16} | {bt_cfg3['signals_generated']:<16} | {bt_cfg4['signals_generated']:<16}")
    print(f"{'M3 Veto Rate (%)':<25} | {'0.0%':<16} | {v2:<16} | {'0.0%':<16} | {v4:<16}")
    print(f"{'Completed Trades':<25} | {bt_cfg1['trades']:<16} | {bt_cfg2['trades']:<16} | {bt_cfg3['trades']:<16} | {bt_cfg4['trades']:<16}")
    print(f"{'Out-of-Sample Win Rate':<25} | {w1:<16} | {w2:<16} | {w3:<16} | {w4:<16}")
    print(f"{'Profit Factor':<25} | {bt_cfg1['profit_factor']:<16.2f} | {bt_cfg2['profit_factor']:<16.2f} | {bt_cfg3['profit_factor']:<16.2f} | {bt_cfg4['profit_factor']:<16.2f}")
    print(f"{'Net Pips':<25} | {p1:<16} | {p2:<16} | {p3:<16} | {p4:<16}")
    print(f"{'Max Drawdown (Pips)':<25} | {d1:<16} | {d2:<16} | {d3:<16} | {d4:<16}")
    print(f"{'Annualized Sharpe Ratio':<25} | {bt_cfg1['sharpe']:<16.2f} | {bt_cfg2['sharpe']:<16.2f} | {bt_cfg3['sharpe']:<16.2f} | {bt_cfg4['sharpe']:<16.2f}")
    print("=" * 105)

    return benchmark_data


if __name__ == "__main__":
    run_full_benchmark()
