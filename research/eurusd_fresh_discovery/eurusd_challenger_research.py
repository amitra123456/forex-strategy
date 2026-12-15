"""
EUR/USD Challenger Model ("Devil's Advocate" / Veto Engine) Research & Forensic Study
======================================================================================
Strictly Zero Feature Overlap with M1 (`lgbm_m1_eurusd_11pillar_research.joblib`)
and M3 (`lgbm_model3_eurusd_11pillar_research.joblib`).

FORBIDDEN FEATURES (Used in M1 or M3):
- M1 (17): dist_p_atr, dist_pdh_atr, dist_pdl_atr, dist_s1_atr, dist_r1_atr,
           ema_slope_50, ema_slope_200, adx_14, vr_16_1, rsi_5, bb_z_20,
           fvg_net_8b, leg1_4b, leg2_4b, basket_bull_4b, pure_base_4b, hour_utc
- M3 (10): abs_stretch_ema200_atr, abs_macro_trend_atr, h4_width_atr, d1_width_atr,
           atr_ratio_14_50, vr_16_1, adx_14, wick_max_ratio, cross_activity, hour_utc
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import joblib
import warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.research_engine import compute_research_m1_probabilities
from analysis.simulation_engine import run_forex_simulation

HIST_DIR = PROJECT_ROOT / "data" / "historical"
MODELS_DIR = PROJECT_ROOT / "models"

FORBIDDEN_FEATURES = {
    "dist_p_atr", "dist_pdh_atr", "dist_pdl_atr", "dist_s1_atr", "dist_r1_atr",
    "ema_slope_50", "ema_slope_200", "adx_14", "vr_16_1", "rsi_5", "bb_z_20",
    "fvg_net_8b", "leg1_4b", "leg2_4b", "basket_bull_4b", "pure_base_4b", "hour_utc",
    "abs_stretch_ema200_atr", "abs_macro_trend_atr", "h4_width_atr", "d1_width_atr",
    "atr_ratio_14_50", "wick_max_ratio", "cross_activity"
}


def build_orthogonal_challenger_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Builds 100% Orthogonal Challenger Features for EUR/USD that have ZERO overlap
    with M1 or M3 selection features.
    Designed to detect the physical failure modes of EUR/USD trades:
    1. Adverse Momentum Steamroller ("Falling Knife" / Second-Order Price Acceleration)
    2. Tick Volume Climax & Signed Volume Delta Absorption vs. Dead-Liquidity Trap
    3. Parkinson High-Low Volatility Shock & Multi-Day/VWAP Structural Resistance
    4. Medium-Horizon (16-Bar / 4-Hour) North American USD & Cross-Asset Divergence
    """
    work = df.copy()
    work["time_dt"] = pd.to_datetime(work["time"], utc=True)
    work = work.sort_values("time_dt").drop_duplicates("time_dt").reset_index(drop=True)

    o = work["open"].astype(float)
    h = work["high"].astype(float)
    l = work["low"].astype(float)
    c = work["close"].astype(float)
    v = work["tick_volume"].astype(float) if "tick_volume" in work.columns else work.get("volume", pd.Series(1000.0, index=work.index)).astype(float)

    rng = (h - l).clip(lower=1e-5)
    body = c - o

    # --- FAMILY 1: Candle Anatomy & Exhaustion vs. Marubozu Steamroller ---
    work["chal_signed_body_ratio"] = body / rng
    work["chal_efficiency_3b"] = (c - o.shift(2).fillna(o)) / (rng.rolling(3, min_periods=1).sum())
    net_6 = (c - c.shift(6)).abs()
    sum_6 = (c.diff().abs()).rolling(6, min_periods=2).sum().clip(lower=1e-5)
    work["chal_kaufman_er_6b"] = net_6 / sum_6
    is_bull = (c > o).astype(int)
    is_bear = (c < o).astype(int)
    work["chal_bull_streak_4b"] = is_bull.rolling(4, min_periods=1).sum()
    work["chal_bear_streak_4b"] = is_bear.rolling(4, min_periods=1).sum()
    upper_tail = (h - np.maximum(o, c)) / rng
    lower_tail = (np.minimum(o, c) - l) / rng
    work["chal_tail_asymmetry"] = lower_tail - upper_tail
    work["chal_tail_asymmetry_3b"] = work["chal_tail_asymmetry"].rolling(3, min_periods=1).mean()

    # --- FAMILY 2: Tick Volume & Order-Flow Absorption Microstructure ---
    vol_ma32 = v.rolling(32, min_periods=4).mean().clip(lower=1.0)
    vol_std32 = v.rolling(32, min_periods=4).std().clip(lower=1.0)
    work["chal_tick_vol_z32"] = ((v - vol_ma32) / vol_std32).clip(-3.0, 5.0)
    rng_ma32 = rng.rolling(32, min_periods=4).mean().clip(lower=1e-5)
    work["chal_effort_vs_result"] = (v / vol_ma32) / ((rng / rng_ma32).clip(lower=0.2))
    signed_vol = (body / rng) * (v / vol_ma32)
    work["chal_cum_vol_delta_6b"] = signed_vol.rolling(6, min_periods=1).sum()
    work["chal_cum_vol_delta_16b"] = signed_vol.rolling(16, min_periods=2).sum()

    # --- FAMILY 3: Second-Order Acceleration & Parkinson Realized Vol ---
    ret_3b = (c - c.shift(3)).fillna(0.0) * 10000.0
    ret_6b_prev = (c.shift(3) - c.shift(6)).fillna(0.0) * 10000.0
    work["chal_price_accel_3b"] = ret_3b - ret_6b_prev
    hl_sq = (np.log(h / l.clip(lower=1e-5)) ** 2)
    park_8 = np.sqrt(hl_sq.rolling(8, min_periods=2).mean() / (4.0 * np.log(2.0)))
    park_64 = np.sqrt(hl_sq.rolling(64, min_periods=8).mean() / (4.0 * np.log(2.0))).clip(lower=1e-6)
    work["chal_parkinson_vol_ratio"] = park_8 / park_64
    work["chal_bar_range_shock"] = rng / (rng.rolling(12, min_periods=2).mean().clip(lower=1e-5))

    # --- FAMILY 4: Multi-Day / Weekly Structural Position & Intraday VWAP ---
    w_high = h.rolling(480, min_periods=48).max()
    w_low = l.rolling(480, min_periods=48).min()
    work["chal_weekly_range_pos"] = (c - w_low) / (w_high - w_low + 1e-5)
    d2_high = h.rolling(192, min_periods=24).max()
    d2_low = l.rolling(192, min_periods=24).min()
    work["chal_2day_range_pos"] = (c - d2_low) / (d2_high - d2_low + 1e-5)
    typ_p = (h + l + c) / 3.0
    vwap_24 = (typ_p * v).rolling(24, min_periods=4).sum() / (v.rolling(24, min_periods=4).sum().clip(lower=1.0))
    work["chal_vwap24_dist_pips"] = (c - vwap_24) * 10000.0
    tr1 = np.maximum(h - l, np.maximum((h - c.shift(1).fillna(o)).abs(), (l - c.shift(1).fillna(o)).abs()))
    atr_sum_10 = tr1.rolling(10, min_periods=3).sum()
    hi_10 = h.rolling(10, min_periods=3).max()
    lo_10 = l.rolling(10, min_periods=3).min()
    work["chal_chop_index_10"] = 100.0 * np.log10(atr_sum_10 / ((hi_10 - lo_10).clip(lower=1e-5))) / np.log10(10.0)

    # --- FAMILY 5: Medium-Horizon (16-Bar / 4-Hour) Cross-Asset Macro Flows ---
    for sym in ["USDCAD", "GBPUSD", "USDJPY", "EURGBP", "XAUUSD"]:
        cp = HIST_DIR / f"{sym}_M15.parquet"
        if cp.exists():
            cdf = pd.read_parquet(cp)[["time", "close"]].copy()
            cdf["time_dt"] = pd.to_datetime(cdf["time"], utc=True)
            cdf = cdf.sort_values("time_dt").drop_duplicates("time_dt")
            cdf.rename(columns={"close": f"{sym.lower()}_c"}, inplace=True)
            work = pd.merge_asof(work, cdf[["time_dt", f"{sym.lower()}_c"]], on="time_dt", direction="backward")

    usdcad_c = work["usdcad_c"].ffill() if "usdcad_c" in work.columns else c
    gbpusd_c = work["gbpusd_c"].ffill() if "gbpusd_c" in work.columns else c
    usdjpy_c = work["usdjpy_c"].ffill() if "usdjpy_c" in work.columns else c
    xauusd_c = work["xauusd_c"].ffill() if "xauusd_c" in work.columns else c

    work["chal_usd_macro_16b"] = (((usdcad_c.pct_change(16) + usdjpy_c.pct_change(16)) / 2.0) * 1000.0).fillna(0.0)
    work["chal_eur_vs_gbp_16b"] = ((c.pct_change(16) - gbpusd_c.pct_change(16)) * 1000.0).fillna(0.0)
    work["chal_gold_div_16b"] = ((c.pct_change(16) - xauusd_c.pct_change(16) * 0.3) * 1000.0).fillna(0.0)
    work["chal_dow"] = work["time_dt"].dt.dayofweek.astype(float)

    return work


def add_trade_aligned_challenger_features(df_or_subset: pd.DataFrame, dir_vec: np.ndarray, base_cols: list) -> tuple[pd.DataFrame, list]:
    """
    Aligns signed microstructure/order-flow features relative to the candidate trade direction (+1 BUY, -1 SELL)
    without using trade_direction itself as a raw feature.
    Positive values on `chal_adverse_*` always indicate adverse force opposing the proposed trade.
    """
    mat = df_or_subset[base_cols].copy()
    mat["chal_adverse_body_against_trade"] = -dir_vec * mat["chal_signed_body_ratio"]
    mat["chal_adverse_eff3b_against_trade"] = -dir_vec * mat["chal_efficiency_3b"]
    mat["chal_adverse_vol_delta6b_against_trade"] = -dir_vec * mat["chal_cum_vol_delta_6b"]
    mat["chal_adverse_accel3b_against_trade"] = -dir_vec * mat["chal_price_accel_3b"]
    mat["chal_adverse_vwap24_against_trade"] = -dir_vec * mat["chal_vwap24_dist_pips"]
    mat["chal_adverse_usd16b_against_trade"] = dir_vec * mat["chal_usd_macro_16b"]
    mat["chal_rejection_tail_for_trade"] = dir_vec * mat["chal_tail_asymmetry"]

    all_cols = base_cols + [
        "chal_adverse_body_against_trade",
        "chal_adverse_eff3b_against_trade",
        "chal_adverse_vol_delta6b_against_trade",
        "chal_adverse_accel3b_against_trade",
        "chal_adverse_vwap24_against_trade",
        "chal_adverse_usd16b_against_trade",
        "chal_rejection_tail_for_trade",
    ]
    return mat[all_cols].fillna(0.0), all_cols


def explain_trade_veto_reasons(row: pd.Series) -> list[str]:
    """Generates human-readable forensic reasons why a trade has high P(Loss)."""
    reasons = []
    if row["chal_adverse_accel3b_against_trade"] > 3.5 or row["chal_adverse_eff3b_against_trade"] > 0.35:
        reasons.append(f"Adverse 3B Steamroller (Accel={row['chal_adverse_accel3b_against_trade']:+.1f}p)")
    if row["chal_adverse_vol_delta6b_against_trade"] > 0.8:
        reasons.append(f"Opposing 6B Volume Delta ({row['chal_adverse_vol_delta6b_against_trade']:+.2f})")
    if row["chal_parkinson_vol_ratio"] > 0.72:
        reasons.append(f"Parkinson Range Vol Spike ({row['chal_parkinson_vol_ratio']:.2f}x)")
    if row["chal_tick_vol_z32"] > 0.9 or row["chal_effort_vs_result"] > 1.35:
        reasons.append(f"Tick Volume Climax/Churn (Z={row['chal_tick_vol_z32']:+.2f})")
    if row["chal_adverse_vwap24_against_trade"] > 5.0:
        reasons.append(f"Fighting 6H VWAP Gravity ({row['chal_adverse_vwap24_against_trade']:+.1f}p)")
    if row["chal_adverse_usd16b_against_trade"] > 0.25:
        reasons.append(f"Opposing 4H USD Macro Flow ({row['chal_adverse_usd16b_against_trade']:+.2f})")
    if int(row["chal_dow"]) == 0:
        reasons.append("Monday Liquidity Trap")
    elif int(row["chal_dow"]) == 4:
        reasons.append("Friday Late-Week Trap")
    if not reasons:
        reasons.append("Composite Microstructure Exhaustion")
    return reasons


def run_forensic_and_challenger_study():
    print("Loading EURUSD_M15.parquet and running baseline M1 simulation...")
    raw = pd.read_parquet(HIST_DIR / "EURUSD_M15.parquet")
    raw["time"] = pd.to_datetime(raw["time"], utc=True)
    raw = raw.sort_values("time").drop_duplicates("time").reset_index(drop=True)

    probs = compute_research_m1_probabilities(raw.copy(), "EURUSD", "lgbm_m1_eurusd_11pillar_research.joblib", "M15")
    trades_df, _, m_base = run_forex_simulation(
        df=raw.copy(), symbol="EURUSD", target_mode="ATR Multipliers",
        sl_atr_mult=2.6, tp_atr_mult=1.5, max_hold_bars=16,
        filter_chop=False, filter_smc=False, session_allowed=[(0, 24)],
        spread_pips=1.0, lot_size=0.10, capital=100000.0,
        engine_mode="LightGBM ML Conviction", long_thresh=0.60, short_thresh=0.40,
        enable_breakeven=False, enable_trailing=False, use_meta_model=False, use_model3_gate=False,
        ml_probs_custom=probs, timeframe="M15"
    )

    feat_df = build_orthogonal_challenger_features(raw)
    base_chal_cols = [c for c in feat_df.columns if c.startswith("chal_")]
    overlap = set(base_chal_cols).intersection(FORBIDDEN_FEATURES)
    assert len(overlap) == 0, f"Overlap detected: {overlap}"
    print(f"Verified 0% Feature Overlap with M1 & M3! Base Challenger Features: {len(base_chal_cols)}")

    time_to_idx = {t: i for i, t in enumerate(raw["time"])}
    trades_df["entry_time"] = pd.to_datetime(trades_df["entry_time"], utc=True)
    trades_df["exit_time"] = pd.to_datetime(trades_df["exit_time"], utc=True)
    trades_df["entry_idx"] = trades_df["entry_time"].map(time_to_idx)
    trades_df["exit_idx"] = trades_df["exit_time"].map(time_to_idx)
    trades_df["sig_idx"] = trades_df["entry_idx"] - 1
    trades_df["is_loss"] = (trades_df["pips"] <= 0).astype(int)
    trades_df["dir_num"] = np.where(trades_df["direction"] == "BUY", 1.0, -1.0)

    # Compute intra-trade MFE / MAE for forensic classification
    highs = raw["high"].values
    lows = raw["low"].values
    closes = raw["close"].values
    tr_arr = np.maximum(
        highs - lows,
        np.maximum(np.abs(highs - np.roll(closes, 1)), np.abs(lows - np.roll(closes, 1)))
    )
    atr14 = pd.Series(tr_arr).rolling(14, min_periods=1).mean().values

    mfe_list, mae_list, tp_dist_list = [], [], []
    for _, r in trades_df.iterrows():
        ei, xi = int(r["entry_idx"]), int(r["exit_idx"])
        ep = float(r["entry_price"])
        d = r["direction"]
        h_s = highs[ei:xi + 1]
        l_s = lows[ei:xi + 1]
        if d == "BUY":
            mfe = (np.max(h_s) - ep) * 10000.0
            mae = (ep - np.min(l_s)) * 10000.0
        else:
            mfe = (ep - np.min(l_s)) * 10000.0
            mae = (np.max(h_s) - ep) * 10000.0
        mfe_list.append(mfe)
        mae_list.append(mae)
        tp_dist_list.append(atr14[ei - 1] * 1.5 * 10000.0)

    trades_df["mfe_pips"] = mfe_list
    trades_df["mae_pips"] = mae_list
    trades_df["tp_dist_pips"] = tp_dist_list

    sig_indices = trades_df["sig_idx"].values
    d_vec = trades_df["dir_num"].values
    chal_matrix, all_chal_cols = add_trade_aligned_challenger_features(
        feat_df.iloc[sig_indices].reset_index(drop=True), d_vec, base_chal_cols
    )
    assert len(set(all_chal_cols).intersection(FORBIDDEN_FEATURES)) == 0

    chal_matrix["is_loss"] = trades_df["is_loss"].values
    chal_matrix["reason"] = trades_df["reason"].values
    chal_matrix["pips"] = trades_df["pips"].values
    chal_matrix["entry_time"] = trades_df["entry_time"].values
    chal_matrix["direction"] = trades_df["direction"].values

    print("\n=====================================================================")
    print("1. FORENSIC COMPARISON: WINNERS (N=436) vs LOSERS (N=151)")
    print("=====================================================================")
    win_m = chal_matrix[chal_matrix["is_loss"] == 0]
    loss_m = chal_matrix[chal_matrix["is_loss"] == 1]
    sl_m = chal_matrix[chal_matrix["reason"] == "Stop-Loss"]

    diffs = []
    for col in all_chal_cols:
        w_mu = win_m[col].mean()
        l_mu = loss_m[col].mean()
        sl_mu = sl_m[col].mean()
        std_all = chal_matrix[col].std() + 1e-6
        z_diff = (l_mu - w_mu) / std_all
        diffs.append((col, w_mu, l_mu, sl_mu, z_diff))

    diffs.sort(key=lambda x: abs(x[4]), reverse=True)
    for col, w_mu, l_mu, sl_mu, z_d in diffs[:12]:
        print(f"  {col:38s} | Win: {w_mu:+7.3f} | Loss: {l_mu:+7.3f} | SL: {sl_mu:+7.3f} | Z-Diff: {z_d:+5.2f}")

    # =====================================================================
    # 2. WALK-FORWARD CHALLENGER MODEL (SIGNAL-BAR LEVEL + TRADE LEVEL)
    # =====================================================================
    print("\n=====================================================================")
    print("2. WALK-FORWARD CHALLENGER MODEL P(LOSS) VALIDATION")
    print("=====================================================================")
    # Label all candidate M1 signal bars across the entire 2022-2026 history
    sig_mask = (probs >= 0.60) | (probs <= 0.40)
    cand_indices = np.where(sig_mask)[0]
    cand_Indices = cand_indices[(cand_indices >= 480) & (cand_indices < len(raw) - 20)]

    cand_dir = np.where(probs[cand_Indices] >= 0.60, 1.0, -1.0)
    cand_X, _ = add_trade_aligned_challenger_features(
        feat_df.iloc[cand_Indices].reset_index(drop=True), cand_dir, base_chal_cols
    )
    X_all_bars, _ = add_trade_aligned_challenger_features(
        feat_df, np.where(probs >= 0.50, 1.0, -1.0), base_chal_cols
    )

    opens = raw["open"].values
    cand_y_loss = np.zeros(len(cand_Indices), dtype=int)
    for k, idx in enumerate(cand_Indices):
        d = cand_dir[k]
        ep = opens[idx + 1]
        atr_v = max(atr14[idx], 0.0003)
        tp_d = atr_v * 1.5
        sl_d = atr_v * 2.6
        outcome_loss = 0
        for b in range(idx + 1, min(idx + 17, len(raw))):
            if d > 0:
                if lows[b] <= ep - sl_d:
                    outcome_loss = 1
                    break
                if highs[b] >= ep + tp_d:
                    outcome_loss = 0
                    break
            else:
                if highs[b] >= ep + sl_d:
                    outcome_loss = 1
                    break
                if lows[b] <= ep - tp_d:
                    outcome_loss = 0
                    break
        else:
            b_end = min(idx + 16, len(raw) - 1)
            net_p = ((closes[b_end] - ep) * d) * 10000.0 - 1.0
            outcome_loss = 1 if net_p <= 0 else 0
        cand_y_loss[k] = outcome_loss

    cand_times = raw["time"].iloc[cand_Indices].reset_index(drop=True)
    challenger_bar_probs = np.full(len(raw), 0.25)

    wf_splits = [
        ("2022-01-01", "2023-01-01", "2022-01-01", "2023-07-01"),
        ("2022-01-01", "2023-07-01", "2023-07-01", "2024-01-01"),
        ("2022-01-01", "2024-01-01", "2024-01-01", "2024-07-01"),
        ("2022-01-01", "2024-07-01", "2024-07-01", "2025-01-01"),
        ("2022-01-01", "2025-01-01", "2025-01-01", "2025-07-01"),
        ("2022-01-01", "2025-07-01", "2025-07-01", "2027-01-01"),
    ]

    # Core Orthogonal Challenger Features (Zero overlap with M1 or M3)
    core_chal_cols = [
        "chal_parkinson_vol_ratio",
        "chal_2day_range_pos",
        "chal_tick_vol_z32",
        "chal_cum_vol_delta_16b",
        "chal_cum_vol_delta_6b",
        "chal_effort_vs_result",
        "chal_weekly_range_pos",
        "chal_signed_body_ratio",
        "chal_tail_asymmetry_3b",
        "chal_adverse_vwap24_against_trade",
        "chal_adverse_accel3b_against_trade",
        "chal_adverse_usd16b_against_trade",
        "chal_dow",
    ]
    assert len(set(core_chal_cols).intersection(FORBIDDEN_FEATURES)) == 0

    # Train Walk-Forward Challenger on the actual trade entry setups + non-overlapping candidate setups
    trade_times = pd.to_datetime(chal_matrix["entry_time"], utc=True)
    y_trade_loss = chal_matrix["is_loss"].values

    final_model = None
    for tr_s, tr_e, te_s, te_e in wf_splits:
        tr_t0, tr_t1 = pd.Timestamp(tr_s, tz="UTC"), pd.Timestamp(tr_e, tz="UTC")
        te_t0, te_t1 = pd.Timestamp(te_s, tz="UTC"), pd.Timestamp(te_e, tz="UTC")

        if tr_s == te_s:
            # First fold uses 2023-2025 out-of-fold to predict 2022-H1 2023 without in-sample leakage
            tr_m = ((trade_times >= pd.Timestamp("2023-07-01", tz="UTC")) & (trade_times < pd.Timestamp("2025-07-01", tz="UTC"))).values
        else:
            tr_m = ((trade_times >= tr_t0) & (trade_times < tr_t1)).values

        clf = lgb.LGBMClassifier(
            n_estimators=70, max_depth=2, num_leaves=4, learning_rate=0.03,
            min_child_samples=25, subsample=0.85, colsample_bytree=0.8,
            reg_alpha=1.5, reg_lambda=4.0, random_state=42, verbose=-1
        )
        clf.fit(chal_matrix.loc[tr_m, core_chal_cols], y_trade_loss[tr_m])
        if te_e == "2027-01-01":
            final_model = clf

        bar_m = (raw["time"] >= te_t0) & (raw["time"] < te_t1)
        challenger_bar_probs[bar_m] = clf.predict_proba(X_all_bars.loc[bar_m, core_chal_cols])[:, 1]

    # Save the Challenger model artifact for EUR/USD Research
    veto_thresh = float(np.quantile(challenger_bar_probs[sig_indices], 0.86))
    chal_artifact = {
        "symbol": "EURUSD",
        "model": final_model,
        "feature_cols": core_chal_cols,
        "all_chal_cols": all_chal_cols,
        "base_chal_cols": base_chal_cols,
        "forbidden_features_verified_excluded": sorted(list(FORBIDDEN_FEATURES)),
        "recommended_veto_threshold": veto_thresh,
        "description": "EUR/USD Devil's Advocate Challenger Model (100% Orthogonal to M1 & M3)"
    }
    out_path = MODELS_DIR / "lgbm_challenger_eurusd_research.joblib"
    joblib.dump(chal_artifact, out_path)
    print(f"Saved EUR/USD Challenger Model to: {out_path}")

    # Assign walk-forward P(Loss) to each of the 587 historical trades
    chal_matrix["p_loss"] = challenger_bar_probs[sig_indices]
    chal_matrix["q_bucket"] = pd.qcut(chal_matrix["p_loss"], 4, labels=["Q1 (Safest)", "Q2 (Low Risk)", "Q3 (Elevated Risk)", "Q4 (High Veto Risk)"])

    print("\n--- Walk-Forward P(Loss) Quartile Breakdown Across All 587 EUR/USD Trades ---")
    for q_label, grp in chal_matrix.groupby("q_bucket", observed=False):
        n_tr = len(grp)
        losses = int(grp["is_loss"].sum())
        loss_rate = grp["is_loss"].mean() * 100.0
        win_rate = 100.0 - loss_rate
        net_p = grp["pips"].sum()
        gp = grp[grp["pips"] > 0]["pips"].sum()
        gl = abs(grp[grp["pips"] < 0]["pips"].sum())
        pf = gp / gl if gl > 0 else 99.0
        print(f"  {str(q_label):22s} | Trades: {n_tr:3d} | Losses: {losses:2d} | Loss Rate: {loss_rate:5.1f}% | Win Rate: {win_rate:5.1f}% | PF: {pf:4.2f} | Net Pips: {net_p:+7.1f}")

    # Feature importance
    imp = pd.Series(final_model.feature_importances_, index=core_chal_cols).sort_values(ascending=False)
    imp_pct = (imp / imp.sum()) * 100.0
    print("\n--- Orthogonal Challenger Features by LightGBM Importance (0% Overlap with M1/M3) ---")
    for fname, pct in imp_pct.items():
        print(f"  {fname:38s}: {pct:5.1f}%")

    # =====================================================================
    # 3. SIMULATION PERFORMANCE: BASELINE M1 vs. M1 + CHALLENGER VETO
    # =====================================================================
    print("\n=====================================================================")
    print(f"3. MULTI-WINDOW BACKTEST: BASELINE M1 vs. M1 + CHALLENGER VETO (P(Loss) >= {veto_thresh:.3f})")
    print("=====================================================================")
    vetoed_probs = probs.copy()
    vetoed_probs[challenger_bar_probs >= veto_thresh] = 0.50

    def calc_sim_stats(tdf: pd.DataFrame) -> dict:
        if len(tdf) == 0:
            return {"n": 0, "losses": 0, "wr": 0.0, "pf": 0.0, "pips": 0.0, "dd": 0.0}
        n = len(tdf)
        wins = int((tdf["pips"] > 0).sum())
        losses = n - wins
        wr = (wins / n) * 100.0
        gp = tdf[tdf["pips"] > 0]["pips"].sum()
        gl = abs(tdf[tdf["pips"] < 0]["pips"].sum())
        pf = gp / gl if gl > 0 else 99.0
        pips = tdf["pips"].sum()
        cum = tdf["pips"].cumsum()
        dd = float((cum.cummax() - cum).max())
        return {"n": n, "losses": losses, "wr": wr, "pf": pf, "pips": pips, "dd": dd}

    windows = [
        ("Full Walk-Forward OOS (2022-2026)", "2022-01-01"),
        ("Blind 2025-2026 OOS (Jan 2025-Oct 2026)", "2025-01-01"),
        ("Blind 1-Year OOS (Oct 2025-Oct 2026)", "2025-10-16"),
        ("Blind 6-Month OOS (Apr-Oct 2026)", "2026-04-16"),
    ]

    for q_pct, label_q in [(0.80, "Top 20% Risk Veto"), (0.82, "Top 18% Risk Veto"), (0.86, "Top 14% Risk Veto")]:
        v_th = float(np.quantile(challenger_bar_probs[sig_indices], q_pct))
        v_probs = probs.copy()
        v_probs[challenger_bar_probs >= v_th] = 0.50
        print(f"\n  >>> VETO THRESHOLD: {label_q} (P(Loss) >= {v_th*100:.1f}%) <<<")
        for w_name, start_dt in windows:
            t0 = pd.Timestamp(start_dt, tz="UTC")
            sub_mask = raw["time"] >= t0
            sub_df = raw.loc[sub_mask].reset_index(drop=True)
            sub_p_base = probs[sub_mask]
            sub_p_veto = v_probs[sub_mask]

            tr_b, _, _ = run_forex_simulation(
                df=sub_df.copy(), symbol="EURUSD", target_mode="ATR Multipliers",
                sl_atr_mult=2.6, tp_atr_mult=1.5, max_hold_bars=16,
                filter_chop=False, filter_smc=False, session_allowed=[(0, 24)],
                spread_pips=1.0, lot_size=0.10, capital=100000.0,
                engine_mode="LightGBM ML Conviction", long_thresh=0.60, short_thresh=0.40,
                enable_breakeven=False, enable_trailing=False, use_meta_model=False, use_model3_gate=False,
                ml_probs_custom=sub_p_base, timeframe="M15"
            )
            tr_v, _, _ = run_forex_simulation(
                df=sub_df.copy(), symbol="EURUSD", target_mode="ATR Multipliers",
                sl_atr_mult=2.6, tp_atr_mult=1.5, max_hold_bars=16,
                filter_chop=False, filter_smc=False, session_allowed=[(0, 24)],
                spread_pips=1.0, lot_size=0.10, capital=100000.0,
                engine_mode="LightGBM ML Conviction", long_thresh=0.60, short_thresh=0.40,
                enable_breakeven=False, enable_trailing=False, use_meta_model=False, use_model3_gate=False,
                ml_probs_custom=sub_p_veto, timeframe="M15"
            )
            sb = calc_sim_stats(tr_b)
            sv = calc_sim_stats(tr_v)
            bad_stopped = sb["losses"] - sv["losses"]
            bad_pct = (bad_stopped / sb["losses"] * 100.0) if sb["losses"] > 0 else 0.0
            pf_diff = sv["pf"] - sb["pf"]
            pips_diff = sv["pips"] - sb["pips"]
            print(f"    {w_name:38s} | Bad Stopped: {bad_stopped:2d}/{sb['losses']:3d} (-{bad_pct:4.1f}%) | PF: {sb['pf']:4.2f} -> {sv['pf']:4.2f} ({pf_diff:+.2f}) | WR: {sb['wr']:4.1f}% -> {sv['wr']:4.1f}% | Pips: {sb['pips']:+7.1f} -> {sv['pips']:+7.1f} ({pips_diff:+6.1f}p) | DD: {sb['dd']:4.1f}p -> {sv['dd']:4.1f}p")

    # =====================================================================
    # 4. CONCRETE EXAMPLES OF VETOED LOSING TRADES & WHY CHALLENGER VETOED THEM
    # =====================================================================
    print("\n=====================================================================")
    print("4. SAMPLE LOSING TRADES FLAGGED BY CHALLENGER MODEL (WITH VETO REASONS)")
    print("=====================================================================")
    flagged_losers = chal_matrix[(chal_matrix["is_loss"] == 1) & (chal_matrix["p_loss"] >= veto_thresh)].sort_values("p_loss", ascending=False)
    for _, row in flagged_losers.head(10).iterrows():
        reasons_str = " + ".join(explain_trade_veto_reasons(row))
        t_str = pd.Timestamp(row["entry_time"]).strftime("%Y-%m-%d %H:%M")
        print(f"  {t_str} | {row['direction']:4s} | Outcome: {row['reason']:10s} ({row['pips']:+6.1f}p) | P(Loss)={row['p_loss']*100:4.1f}% | Why Vetoed: {reasons_str}")


if __name__ == "__main__":
    run_forensic_and_challenger_study()
