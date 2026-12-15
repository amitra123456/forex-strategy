"""
Research Experiment: Retraining USD/JPY M1+M3 Models Exclusively on Allowed Trading Window
Strict Zero Data Leakage Architecture | 1-Year Holdout (Oct 1, 2025 to Oct 1, 2026)
"""

import sys
import os
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from datetime import datetime, timezone
import warnings
warnings.filterwarnings("ignore")

from research.usdjpy_dual_engine_system import load_dataset, M1_FEATURES, M3_FEATURES


def get_allowed_window_mask(df: pd.DataFrame) -> pd.Series:
    """
    Returns boolean Series indicating candles where trade entry is legally permitted.
    Allowed:
      - Tokyo session: 22, 23, 0, 1, 2 UTC
      - NY session: 12 to 18 UTC
      - Exclude Rule 1 (London 4 PM Fix & NY Noise): 14:00 to 16:45 UTC
      - Exclude Friday afternoon de-risking: Friday >= 12:00 UTC
      - Exclude Post-London liquidity void: Hour 17 UTC
    Note: Rule 2 (Tokyo Post-Fix Buy Shield) is direction-specific and applied during simulation.
    """
    times = pd.to_datetime(df["time"], utc=True)
    h = times.dt.hour
    m = times.dt.minute
    dow = times.dt.day_name()

    is_session = (h.isin([22, 23, 0, 1, 2])) | ((h >= 12) & (h <= 18))
    is_not_london_fix = ~((h == 14) | (h == 15) | ((h == 16) & (m < 45)))
    is_not_fri_afternoon = ~((dow == "Friday") & (h >= 12))
    is_not_h17 = (h != 17)

    return is_session & is_not_london_fix & is_not_fri_afternoon & is_not_h17


def compute_sample_weights(timestamps: pd.Series, half_life_days: float = 180.0) -> np.ndarray:
    """
    Exponential decay sample weights strictly relative to the maximum training timestamp.
    Zero future leakage into holdout.
    """
    if half_life_days is None:
        return np.ones(len(timestamps), dtype=float)
    ts = pd.to_datetime(timestamps, utc=True)
    t_max = ts.max()
    age_days = (t_max - ts).dt.total_seconds() / 86400.0
    return np.exp(-np.log(2) * age_days / float(half_life_days)).values


def train_m1_m3_pair(
    df: pd.DataFrame,
    train_mask: np.ndarray,
    half_life_days: float = 180.0,
    horizon: int = 10,
    experiment_name: str = "Window_Retrained"
):
    """
    Trains M1 and M3 models strictly on the masked training slice with zero data leakage.
    """
    print(f"\nTraining [{experiment_name}] on {train_mask.sum():,} masked bars (Half-Life: {half_life_days}d)...")

    # Target calculation
    fwd_ret = (df["close"].shift(-horizon) - df["close"]) * 100.0
    y_m1 = (fwd_ret > 0).astype(int).values

    # Training timestamps and weights
    times_tr = df["time"][train_mask]
    w_tr = compute_sample_weights(times_tr, half_life_days)

    # 1. Train Model 1 (Directional Conviction)
    X_tr_m1 = df[M1_FEATURES][train_mask].values
    y_tr_m1 = y_m1[train_mask]

    clf_m1 = lgb.LGBMClassifier(
        n_estimators=180, learning_rate=0.03, num_leaves=31, max_depth=6,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=40,
        random_state=42, n_jobs=-1, verbose=-1
    )
    clf_m1.fit(X_tr_m1, y_tr_m1, sample_weight=w_tr)

    # In-sample M1 probabilities to establish proposed trade directions for M3
    p_m1_tr = clf_m1.predict_proba(X_tr_m1)[:, 1]
    tr_dir_tr = np.where(p_m1_tr >= 0.50, 1, -1)

    # 2. Train Model 3 (Orthogonal Confluence Gate)
    m3_base_cols = [c for c in M3_FEATURES if c != "trade_direction"]
    m3_df_tr = df[m3_base_cols][train_mask].copy()
    m3_df_tr["trade_direction"] = tr_dir_tr
    X_tr_m3 = m3_df_tr[M3_FEATURES].values

    fwd_ret_tr = fwd_ret[train_mask].values
    y_tr_m3 = (tr_dir_tr * fwd_ret_tr > 0).astype(int)

    clf_m3 = lgb.LGBMClassifier(
        n_estimators=150, learning_rate=0.03, num_leaves=25, max_depth=5,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=50,
        random_state=42, n_jobs=-1, verbose=-1
    )
    clf_m3.fit(X_tr_m3, y_tr_m3, sample_weight=w_tr)

    return clf_m1, clf_m3


def simulate_holdout(
    df_holdout: pd.DataFrame,
    clf_m1,
    clf_m3,
    m1_long_th: float = 0.64,
    m1_short_th: float = 0.36,
    m3_gate_th: float = 0.68,
    sl_atr_mult: float = 2.0,
    tp_atr_mult: float = 2.8,
    max_hold_bars: int = 16,
    alpha_exit_threshold: float = 0.8,
    spread_pips: float = 1.0,
    buffer_pips: float = 1.5
):
    """
    Executes identical production backtest on 1-year holdout data.
    """
    pip_mult = 100.0
    pip_size = 0.01
    spread = spread_pips * pip_size
    buffer_amt = buffer_pips * pip_size

    # Feature extraction & inference
    p_m1 = clf_m1.predict_proba(df_holdout[M1_FEATURES].values)[:, 1]

    m3_base_cols = [c for c in M3_FEATURES if c != "trade_direction"]
    m3_df = df_holdout[m3_base_cols].copy()

    m3_df_long = m3_df.copy(); m3_df_long["trade_direction"] = 1
    m3_df_short = m3_df.copy(); m3_df_short["trade_direction"] = -1

    p_m3_l = clf_m3.predict_proba(m3_df_long[M3_FEATURES].values)[:, 1]
    p_m3_s = clf_m3.predict_proba(m3_df_short[M3_FEATURES].values)[:, 1]

    opens = df_holdout["open"].values
    highs = df_holdout["high"].values
    lows = df_holdout["low"].values
    closes = df_holdout["close"].values
    atrs = df_holdout["atr"].values
    times = pd.to_datetime(df_holdout["time"], utc=True)
    hours_utc = times.dt.hour.values
    minutes_utc = times.dt.minute.values
    dows = times.dt.day_name().values

    n_bars = len(df_holdout)
    trades = []
    active = None

    for i in range(1, n_bars - 1):
        if active is not None:
            d = active["direction"]
            ep = active["entry_price"]
            sl = active["sl_price"]
            tp = active["tp_price"]
            ir = active["initial_risk_dist"]
            bh = i - active["entry_bar"]

            bh_h = highs[i]
            bh_l = lows[i]
            bh_c = closes[i]

            exit_tr = False
            xp = 0.0
            reason = ""

            if d == 1:
                if bh_l <= sl:
                    exit_tr = True; xp = sl; reason = "SL"
                elif bh_h >= tp:
                    exit_tr = True; xp = tp; reason = "TP"
                elif alpha_exit_threshold > 0 and (bh_c - ep) / ir >= alpha_exit_threshold and p_m1[i] < 0.50:
                    exit_tr = True; xp = bh_c; reason = "AlphaExit"
                elif bh >= max_hold_bars:
                    exit_tr = True; xp = bh_c; reason = "Expiry"

                if exit_tr:
                    trades.append({
                        "direction": "BUY", "dir_int": 1,
                        "entry_bar": active["entry_bar"], "exit_bar": i,
                        "entry_time": times[active["entry_bar"]], "exit_time": times[i],
                        "r": (xp - ep) / ir, "pips": (xp - ep) * pip_mult,
                        "reason": reason, "month": times[active["entry_bar"]].strftime("%Y-%m")
                    })
                    active = None
            else:
                if bh_h >= sl:
                    exit_tr = True; xp = sl; reason = "SL"
                elif bh_l <= tp:
                    exit_tr = True; xp = tp; reason = "TP"
                elif alpha_exit_threshold > 0 and (ep - bh_c) / ir >= alpha_exit_threshold and p_m1[i] > 0.50:
                    exit_tr = True; xp = bh_c; reason = "AlphaExit"
                elif bh >= max_hold_bars:
                    exit_tr = True; xp = bh_c; reason = "Expiry"

                if exit_tr:
                    trades.append({
                        "direction": "SELL", "dir_int": -1,
                        "entry_bar": active["entry_bar"], "exit_bar": i,
                        "entry_time": times[active["entry_bar"]], "exit_time": times[i],
                        "r": (ep - xp) / ir, "pips": (ep - xp) * pip_mult,
                        "reason": reason, "month": times[active["entry_bar"]].strftime("%Y-%m")
                    })
                    active = None

        if active is None:
            h = hours_utc[i]
            m = minutes_utc[i]
            dow = dows[i]

            # Master Allowed Window Constraints
            if not ((h in [22, 23, 0, 1, 2]) or (12 <= h <= 18)):
                continue
            if (h == 14 or h == 15 or (h == 16 and m < 45)):
                continue
            if dow == "Friday" and h >= 12:
                continue
            if h == 17:
                continue

            atr_v = atrs[i]
            m1_s = p_m1[i]

            # Long Signal
            if m1_s >= m1_long_th and p_m3_l[i] >= m3_gate_th:
                # Rule 2: Tokyo Post-Fix Long Exhaustion Shield (01:00 to 02:30 UTC)
                if h == 1 or (h == 2 and m <= 30):
                    continue
                ep = opens[i + 1] + spread
                sd = (atr_v * sl_atr_mult) + buffer_amt
                td = atr_v * tp_atr_mult
                active = {
                    "entry_bar": i + 1, "direction": 1,
                    "entry_price": ep, "sl_price": ep - sd, "tp_price": ep + td,
                    "initial_risk_dist": sd
                }

            # Short Signal
            elif m1_s <= m1_short_th and p_m3_s[i] >= m3_gate_th:
                ep = opens[i + 1]
                sd = (atr_v * sl_atr_mult) + buffer_amt
                td = atr_v * tp_atr_mult
                active = {
                    "entry_bar": i + 1, "direction": -1,
                    "entry_price": ep, "sl_price": ep + sd, "tp_price": ep - td,
                    "initial_risk_dist": sd
                }

    tdf = pd.DataFrame(trades)
    return tdf, p_m1, p_m3_l, p_m3_s


def compute_metrics(tdf: pd.DataFrame) -> dict:
    if len(tdf) == 0:
        return {"trades": 0, "win_rate": 0.0, "loss_rate": 0.0, "pf": 0.0, "net_r": 0.0, "net_pips": 0.0, "max_dd": 0.0, "expectancy": 0.0, "green_months": 0, "total_months": 0}

    n = len(tdf)
    wins = tdf[tdf["r"] > 0]
    losses = tdf[tdf["r"] <= 0]
    cum = tdf["r"].cumsum()
    dd = (cum - cum.cummax()).min()
    w_r = wins["r"].sum()
    l_r = abs(losses["r"].sum())
    pf = w_r / l_r if l_r > 0 else 99.0
    net_r = tdf["r"].sum()
    net_pips = tdf["pips"].sum()

    monthly = tdf.groupby("month")["r"].sum()
    green_m = (monthly > 0).sum()
    tot_m = len(monthly)

    return {
        "trades": n,
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": len(wins) / n * 100.0,
        "loss_rate": len(losses) / n * 100.0,
        "pf": pf,
        "net_r": net_r,
        "net_pips": net_pips,
        "max_dd": dd,
        "expectancy": net_r / n,
        "green_months": green_m,
        "total_months": tot_m
    }


def run_experiment():
    print("=" * 90)
    print("🔬 RESEARCH EXPERIMENT: RETRAINING USD/JPY ON ALLOWED TRADING WINDOW ONLY")
    print("   Zero Data Leakage | Chronological Split at 2025-10-01 | Full 1-Year Holdout")
    print("=" * 90)

    # 1. Load full continuous dataset
    print("Loading continuous 100,000-candle dataset...")
    df = load_dataset()
    n_total = len(df)
    times = pd.to_datetime(df["time"], utc=True)

    split_time = "2025-10-01"
    split_idx = (times < split_time).sum()
    horizon = 10
    embargo_idx = split_idx - horizon

    print(f"Total candles: {n_total:,}")
    print(f"Chronological split at: {split_time} (Index: {split_idx:,})")
    print(f"Embargo applied: Candles [{embargo_idx:,} to {split_idx:,}] masked to prevent boundary leakage.")

    # 2. Window Mask
    is_allowed = get_allowed_window_mask(df)
    print(f"Allowed Window Candles: {is_allowed.sum():,} ({is_allowed.mean()*100:.1f}% of entire history)")

    # 3. Create Training Masks
    train_mask_base = (np.arange(n_total) < embargo_idx) & (np.arange(n_total) >= 200)
    train_mask_all = train_mask_base.copy()
    train_mask_window = train_mask_base & is_allowed.values

    print(f"Training Candidates (All Bars):     {train_mask_all.sum():,} candles")
    print(f"Training Candidates (Allowed Only): {train_mask_window.sum():,} candles (Strict Window Mask)")

    # 4. Holdout Set
    df_holdout = df[times >= split_time].copy().reset_index(drop=True)
    print(f"Holdout Slice (Oct 1, 2025 - Oct 1, 2026): {len(df_holdout):,} candles")

    # 5. Load Current Production Live Models as Benchmark Control
    live_dir = PROJECT_ROOT / "models" / "live"
    live_m1_payload = joblib.load(live_dir / "USDJPY_M1.joblib")
    live_m3_payload = joblib.load(live_dir / "USDJPY_M3.joblib")
    clf_live_m1 = live_m1_payload["model"]
    clf_live_m3 = live_m3_payload["model"]

    # 6. Train Models for Experiments
    experiments = {}

    # Exp 0: Current Live Models (Trained on 24/5 data with 180d decay)
    print("\n--- [Control] Evaluating Current Production Live Models (24/5 Trained) ---")
    tdf_live, _, _, _ = simulate_holdout(df_holdout, clf_live_m1, clf_live_m3, m1_long_th=0.64, m1_short_th=0.36, m3_gate_th=0.68)
    met_live = compute_metrics(tdf_live)
    experiments["Control_Production_24_5"] = {"clf_m1": clf_live_m1, "clf_m3": clf_live_m3, "tdf": tdf_live, "metrics": met_live}

    # Exp 1: Window-Retrained with 180d Decay (Exact Match to Production Half-Life)
    clf_w180_m1, clf_w180_m3 = train_m1_m3_pair(df, train_mask_window, half_life_days=180.0, horizon=horizon, experiment_name="Window_180d_Decay")
    tdf_w180, _, _, _ = simulate_holdout(df_holdout, clf_w180_m1, clf_w180_m3, m1_long_th=0.64, m1_short_th=0.36, m3_gate_th=0.68)
    met_w180 = compute_metrics(tdf_w180)
    experiments["Window_180d_Decay"] = {"clf_m1": clf_w180_m1, "clf_m3": clf_w180_m3, "tdf": tdf_w180, "metrics": met_w180}

    # Exp 2: Window-Retrained with 365d Decay (1-Year Memory)
    clf_w365_m1, clf_w365_m3 = train_m1_m3_pair(df, train_mask_window, half_life_days=365.0, horizon=horizon, experiment_name="Window_365d_Decay")
    tdf_w365, _, _, _ = simulate_holdout(df_holdout, clf_w365_m1, clf_w365_m3, m1_long_th=0.64, m1_short_th=0.36, m3_gate_th=0.68)
    met_w365 = compute_metrics(tdf_w365)
    experiments["Window_365d_Decay"] = {"clf_m1": clf_w365_m1, "clf_m3": clf_w365_m3, "tdf": tdf_w365, "metrics": met_w365}

    # Exp 3: Window-Retrained Uniform (No Decay, Full Sample Balance)
    clf_w_uni_m1, clf_w_uni_m3 = train_m1_m3_pair(df, train_mask_window, half_life_days=None, horizon=horizon, experiment_name="Window_Uniform_NoDecay")
    tdf_w_uni, _, _, _ = simulate_holdout(df_holdout, clf_w_uni_m1, clf_w_uni_m3, m1_long_th=0.64, m1_short_th=0.36, m3_gate_th=0.68)
    met_w_uni = compute_metrics(tdf_w_uni)
    experiments["Window_Uniform_NoDecay"] = {"clf_m1": clf_w_uni_m1, "clf_m3": clf_w_uni_m3, "tdf": tdf_w_uni, "metrics": met_w_uni}

    # Exp 4: Control Re-trained on All Bars (180d Decay) strictly to Oct 1, 2025
    clf_all180_m1, clf_all180_m3 = train_m1_m3_pair(df, train_mask_all, half_life_days=180.0, horizon=horizon, experiment_name="AllBars_180d_Decay")
    tdf_all180, _, _, _ = simulate_holdout(df_holdout, clf_all180_m1, clf_all180_m3, m1_long_th=0.64, m1_short_th=0.36, m3_gate_th=0.68)
    met_all180 = compute_metrics(tdf_all180)
    experiments["AllBars_180d_Decay"] = {"clf_m1": clf_all180_m1, "clf_m3": clf_all180_m3, "tdf": tdf_all180, "metrics": met_all180}

    # 7. Print Comparative Table
    print("\n" + "=" * 125)
    print("📊 HEAD-TO-HEAD COMPARISON: CONTROL (24/5 TRAINED) VS. ALLOWED WINDOW RETRAINED (1-YEAR HOLDOUT)")
    print("   Test Slice: Oct 1, 2025 to Oct 1, 2026 | Active Thresholds: M1 0.64/0.36, M3 0.68 | Dynamic SL 2.0x, TP 2.8x")
    print("=" * 125)
    print(f"{'Model Strategy':<26} | {'Trades':<6} | {'Win %':<6} | {'Loss %':<6} | {'PF':<5} | {'Net R':<8} | {'Net Pips':<9} | {'Max DD':<7} | {'Expectancy':<10} | {'Green Mos'}")
    print("-" * 125)

    for name, exp in experiments.items():
        m = exp["metrics"]
        print(f"{name:<26} | {m['trades']:<6} | {m['win_rate']:>5.1f}% | {m['loss_rate']:>5.1f}% | {m['pf']:>5.2f} | {m['net_r']:>+7.1f}R | {m['net_pips']:>+8.1f}p | {m['max_dd']:>6.1f}R | {m['expectancy']:>+6.3f}R/t | {m['green_months']}/{m['total_months']}")

    # 8. Run 2D Threshold Optimization Grid for Best Window Model
    print("\n" + "=" * 125)
    print("🔍 2D THRESHOLD SENSITIVITY GRID FOR BEST WINDOW RETRAINED MODEL")
    print("=" * 125)

    best_win_name = "Window_180d_Decay"
    best_m1 = experiments[best_win_name]["clf_m1"]
    best_m3 = experiments[best_win_name]["clf_m3"]

    grid_results = []
    for m1_l, m1_s in [(0.58, 0.42), (0.60, 0.40), (0.62, 0.38), (0.64, 0.36), (0.66, 0.34), (0.68, 0.32)]:
        for m3_g in [0.65, 0.68, 0.70, 0.72]:
            t_grid, _, _, _ = simulate_holdout(df_holdout, best_m1, best_m3, m1_long_th=m1_l, m1_short_th=m1_s, m3_gate_th=m3_g)
            m_g = compute_metrics(t_grid)
            grid_results.append({
                "m1_pair": f"{m1_l:.2f}/{m1_s:.2f}",
                "m3_gate": m3_g,
                "trades": m_g["trades"],
                "win_rate": m_g["win_rate"],
                "loss_rate": m_g["loss_rate"],
                "pf": m_g["pf"],
                "net_r": m_g["net_r"],
                "net_pips": m_g["net_pips"],
                "max_dd": m_g["max_dd"],
                "expectancy": m_g["expectancy"],
                "green_mos": f"{m_g['green_months']}/{m_g['total_months']}"
            })

    grid_df = pd.DataFrame(grid_results)
    print(grid_df.to_string(index=False))

    # 9. Feature Importance Dissection (Window Model vs. Control Model)
    print("\n" + "=" * 90)
    print("🧬 FEATURE IMPORTANCE SHIFT: CONTROL (24/5) VS WINDOW RETRAINED (ALLOWED ONLY)")
    print("=" * 90)

    imp_live = pd.Series(clf_live_m1.feature_importances_, index=M1_FEATURES, name="Live_24_5_Gain")
    imp_win = pd.Series(best_m1.feature_importances_, index=M1_FEATURES, name="Window_Retrained_Gain")
    imp_comp = pd.concat([imp_live, imp_win], axis=1)
    imp_comp["Diff"] = imp_comp["Window_Retrained_Gain"] - imp_comp["Live_24_5_Gain"]
    imp_comp.sort_values(by="Window_Retrained_Gain", ascending=False, inplace=True)
    print("\nTop 15 Most Important M1 Features in Window Retrained Model:")
    print(imp_comp.head(15).to_string())

    # Save models to research directory
    research_model_dir = PROJECT_ROOT / "models" / "research"
    research_model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": best_m1, "feature_cols": M1_FEATURES}, research_model_dir / "USDJPY_M1_window.joblib")
    joblib.dump({"model": best_m3, "feature_cols": M3_FEATURES}, research_model_dir / "USDJPY_M3_window.joblib")
    print(f"\n💾 Saved best window-retrained models to: {research_model_dir}")

    return experiments, grid_df, imp_comp


if __name__ == "__main__":
    run_experiment()
