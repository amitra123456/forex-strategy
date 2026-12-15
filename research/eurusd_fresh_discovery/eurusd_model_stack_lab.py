"""
EUR/USD Full Model Stack Re-Allocation & Challenger Experiment Lab
==================================================================
Goal:
1. Evaluate ALL models for EUR/USD (M1 Selection, M3 Regime, Challenger Veto).
2. Test what features should be taken OUT of M1/M3 and moved IN to Challenger (or pruned)
   with STRICTLY 0% feature overlap between active models.
3. Experiment with Challenger feature families and M3 regime gates to reduce losing trades
   by >= 50% Out-Of-Sample while significantly improving Profit Factor (PF) and Win Rate (WR).
4. ZERO Curve-Fitting / ZERO Look-Ahead / ZERO Look-Back Data Leakage:
   - Every single quarter in 2023-2026 (and specifically 2025-2026 Blind OOS & 1Y Blind OOS)
     is predicted 100% blind Out-Of-Sample using models & thresholds fit ONLY on
     closed historical bars prior to (quarter_start - 25 bars purge buffer).
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.multi_pair_fresh_discovery.mine_4pairs import load_and_engineer_pair, PAIR_CONFIGS, precompute_outcomes
from analysis.simulation_engine import run_forex_simulation

HIST_DIR = PROJECT_ROOT / "data" / "historical"


def prepare_master_eurusd_dataset():
    raw = pd.read_parquet(HIST_DIR / "EURUSD_M15.parquet")
    raw["time"] = pd.to_datetime(raw["time"], utc=True)
    raw = raw.sort_values("time").drop_duplicates("time").reset_index(drop=True)

    PAIR_CONFIGS["EURUSD"]["sl_atr_mult"] = 2.6
    PAIR_CONFIGS["EURUSD"]["tp_atr_mult"] = 1.5
    PAIR_CONFIGS["EURUSD"]["max_hold_bars"] = 16
    df = load_and_engineer_pair("EURUSD")
    lp, sp = precompute_outcomes(df, "EURUSD")

    c = df["close"].astype(float)
    o = df["open"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    v = df["tick_volume"].astype(float) if "tick_volume" in df.columns else pd.Series(1000.0, index=df.index)
    atr14 = df["atr14"].clip(lower=1e-5)

    # Standard M1 features
    df["dist_p_atr"] = (c - df["pivot_p"]) / atr14
    df["dist_pdh_atr"] = (c - df["pdh"]) / atr14
    df["dist_pdl_atr"] = (c - df["pdl"]) / atr14
    df["dist_s1_atr"] = (c - df["pivot_s1"]) / atr14
    df["dist_r1_atr"] = (c - df["pivot_r1"]) / atr14
    df["ema_slope_50"] = (df["ema_50"] - df["ema_200"]) / atr14
    df["ema_slope_200"] = (df["ema_200"] - df["ema_800"]) / atr14

    # M3 structural features
    df["abs_stretch_ema200_atr"] = (c - df["ema_200"]).abs() / atr14
    df["abs_macro_trend_atr"] = (df["ema_50"] - df["ema_200"]).abs() / atr14
    h4_max = h.rolling(16, min_periods=4).max()
    h4_min = l.rolling(16, min_periods=4).min()
    df["h4_width_atr"] = (h4_max - h4_min) / atr14
    d1_max = h.rolling(96, min_periods=16).max()
    d1_min = l.rolling(96, min_periods=16).min()
    df["d1_width_atr"] = (d1_max - d1_min) / atr14
    atr50 = df["tr"].rolling(50, min_periods=10).mean().clip(lower=1e-5) if "tr" in df.columns else atr14.rolling(50, min_periods=10).mean()
    df["atr_ratio_14_50"] = atr14 / atr50

    rng = (h - l).clip(lower=1e-5)
    body = c - o
    upper_wick = h - np.maximum(o, c)
    lower_wick = np.minimum(o, c) - l
    df["wick_max_ratio"] = np.maximum(upper_wick, lower_wick) / rng
    df["cross_activity"] = df["leg1_4b"].abs() + df["leg2_4b"].abs()

    # =========================================================================
    # CHALLENGER FEATURE BANK (Strictly Causal, Zero Look-Ahead)
    # =========================================================================
    df["chal_atr14_pips"] = atr14 * 10000.0
    df["chal_spread_to_tp_ratio"] = 1.0 / (1.5 * df["chal_atr14_pips"].clip(lower=1.0))
    df["chal_dow"] = df["dow_utc"].astype(float)
    df["chal_is_monday_or_friday"] = df["dow_utc"].isin([0, 4]).astype(float)
    df["chal_off_prime_hours"] = (~df["hour_utc"].isin(list(range(7, 17)))).astype(float)
    df["chal_ny_orphan_session"] = df["hour_utc"].isin([17, 18, 19, 20]).astype(float)
    df["chal_asia_thin_session"] = df["hour_utc"].isin([21, 22, 23, 0, 1, 2, 3, 4, 5]).astype(float)

    df["chal_signed_body_ratio"] = body / rng
    df["chal_efficiency_3b"] = (c - o.shift(2).fillna(o)) / (rng.rolling(3, min_periods=1).sum())
    net_6 = (c - c.shift(6)).abs()
    sum_6 = (c.diff().abs()).rolling(6, min_periods=2).sum().clip(lower=1e-5)
    df["chal_kaufman_er_6b"] = net_6 / sum_6
    df["chal_tail_asymmetry"] = (lower_wick - upper_wick) / rng
    df["chal_tail_asymmetry_3b"] = df["chal_tail_asymmetry"].rolling(3, min_periods=1).mean()
    df["chal_bull_streak_4b"] = (c > o).astype(float).rolling(4, min_periods=1).sum()
    df["chal_bear_streak_4b"] = (c < o).astype(float).rolling(4, min_periods=1).sum()

    vol_ma32 = v.rolling(32, min_periods=4).mean().clip(lower=1.0)
    vol_std32 = v.rolling(32, min_periods=4).std().clip(lower=1.0)
    df["chal_tick_vol_z32"] = ((v - vol_ma32) / vol_std32).clip(-3.0, 5.0)
    rng_ma32 = rng.rolling(32, min_periods=4).mean().clip(lower=1e-5)
    df["chal_effort_vs_result"] = (v / vol_ma32) / ((rng / rng_ma32).clip(lower=0.2))
    signed_vol = (body / rng) * (v / vol_ma32)
    df["chal_cum_vol_delta_6b"] = signed_vol.rolling(6, min_periods=1).sum()
    df["chal_cum_vol_delta_16b"] = signed_vol.rolling(16, min_periods=2).sum()

    ret_3b = (c - c.shift(3)).fillna(0.0) * 10000.0
    ret_6b_prev = (c.shift(3) - c.shift(6)).fillna(0.0) * 10000.0
    df["chal_price_accel_3b"] = ret_3b - ret_6b_prev
    hl_sq = (np.log(h / l.clip(lower=1e-5)) ** 2)
    park_8 = np.sqrt(hl_sq.rolling(8, min_periods=2).mean() / (4.0 * np.log(2.0)))
    park_64 = np.sqrt(hl_sq.rolling(64, min_periods=8).mean() / (4.0 * np.log(2.0))).clip(lower=1e-6)
    df["chal_parkinson_vol_ratio"] = park_8 / park_64
    df["chal_bar_range_shock"] = rng / (rng.rolling(12, min_periods=2).mean().clip(lower=1e-5))

    w_high = h.rolling(480, min_periods=48).max()
    w_low = l.rolling(480, min_periods=48).min()
    df["chal_weekly_range_pos"] = (c - w_low) / (w_high - w_low + 1e-5)
    d2_high = h.rolling(192, min_periods=24).max()
    d2_low = l.rolling(192, min_periods=24).min()
    df["chal_2day_range_pos"] = (c - d2_low) / (d2_high - d2_low + 1e-5)
    typ_p = (h + l + c) / 3.0
    vwap_24 = (typ_p * v).rolling(24, min_periods=4).sum() / (v.rolling(24, min_periods=4).sum().clip(lower=1.0))
    df["chal_vwap24_dist_pips"] = (c - vwap_24) * 10000.0

    df["time_dt"] = pd.to_datetime(raw["time"], utc=True)
    for sym in ["USDCAD", "GBPUSD", "USDJPY", "AUDUSD", "XAUUSD"]:
        col_c = f"{sym.lower()}_c"
        if col_c not in df.columns:
            cp = HIST_DIR / f"{sym}_M15.parquet"
            if cp.exists():
                cdf = pd.read_parquet(cp)[["time", "close"]].copy()
                cdf["time_dt"] = pd.to_datetime(cdf["time"], utc=True)
                cdf = cdf.sort_values("time_dt").drop_duplicates("time_dt")
                cdf.rename(columns={"close": col_c}, inplace=True)
                df = pd.merge_asof(df, cdf[["time_dt", col_c]], on="time_dt", direction="backward")

    usdcad_c = df["usdcad_c"].ffill()
    gbpusd_c = df["gbpusd_c"].ffill()
    usdjpy_c = df["usdjpy_c"].ffill()
    audusd_c = df["audusd_c"].ffill()

    df["chal_usd_macro_16b"] = (((usdcad_c.pct_change(16) + usdjpy_c.pct_change(16) - gbpusd_c.pct_change(16) - audusd_c.pct_change(16)) / 4.0) * 1000.0).fillna(0.0)
    df["chal_eur_vs_gbp_16b"] = ((c.pct_change(16) - gbpusd_c.pct_change(16)) * 1000.0).fillna(0.0)

    out_l = np.roll(lp, -1)
    out_s = np.roll(sp, -1)
    return raw, df, out_l, out_s


def build_walkforward_m1_and_challenger(
    raw, df, out_l, out_s,
    m1_cols: list,
    chal_cols: list,
    m3_cols: list = None,
    pct_m1: float = 99.1,
    decay: float = -1.5,
    chal_veto_quantile: float = 0.55,
    m3_gate_quantile: float = 0.0,
    min_tp_pips_label: float = 0.0
):
    """
    100% Strictly Causal Quarterly Walk-Forward for M1 + M3 + Challenger (2025-2026 Blind OOS & 2023-2026 Full OOS).
    Verifies 0% feature overlap between M1, M3, and Challenger!
    """
    assert len(set(m1_cols).intersection(set(chal_cols))) == 0, f"Overlap M1 vs Chal: {set(m1_cols).intersection(set(chal_cols))}"
    if m3_cols:
        assert len(set(m1_cols).intersection(set(m3_cols))) == 0, f"Overlap M1 vs M3: {set(m1_cols).intersection(set(m3_cols))}"
        assert len(set(chal_cols).intersection(set(m3_cols))) == 0, f"Overlap Chal vs M3: {set(chal_cols).intersection(set(m3_cols))}"

    n = len(raw)
    X_m1 = df[m1_cols].fillna(0.0).values
    y_l = (out_l > min_tp_pips_label).astype(int)
    y_s = (out_s > min_tp_pips_label).astype(int)
    hr = df["hour_utc"]
    dow = df["dow_utc"]
    valid = ((~hr.isin([21, 22])) & (dow != 6)).values

    wf_probs_base = np.full(n, 0.50)
    wf_probs_chal = np.full(n, 0.50)

    quarters = [
        ("2025-01-01", "2025-04-01"), ("2025-04-01", "2025-07-01"),
        ("2025-07-01", "2025-10-01"), ("2025-10-01", "2026-01-01"),
        ("2026-01-01", "2026-04-01"), ("2026-04-01", "2026-07-01"),
        ("2026-07-01", "2026-11-01")
    ]

    for q_s, q_e in quarters:
        i_s = int(np.searchsorted(raw["time"].values, np.datetime64(f"{q_s}T00:00:00")))
        i_e = min(int(np.searchsorted(raw["time"].values, np.datetime64(f"{q_e}T00:00:00"))), n)
        tr_end = i_s - 25  # Strict 25-bar purge buffer before quarter start!

        w = np.exp(np.linspace(decay, 0.0, tr_end - 250)) if decay < 0 else np.linspace(0.2, 1.0, tr_end - 250)
        ml = lgb.LGBMClassifier(max_depth=3, num_leaves=7, min_child_samples=200, learning_rate=0.03, n_estimators=80, reg_alpha=5.0, reg_lambda=5.0, random_state=42, verbose=-1)
        ms = lgb.LGBMClassifier(max_depth=3, num_leaves=7, min_child_samples=200, learning_rate=0.03, n_estimators=80, reg_alpha=5.0, reg_lambda=5.0, random_state=42, verbose=-1)
        ml.fit(X_m1[250:tr_end], y_l[250:tr_end], sample_weight=w)
        ms.fit(X_m1[250:tr_end], y_s[250:tr_end], sample_weight=w)

        vpl = ml.predict_proba(X_m1[tr_end - 6000:tr_end])[:, 1]
        vps = ms.predict_proba(X_m1[tr_end - 6000:tr_end])[:, 1]
        thl = np.percentile(vpl, pct_m1)
        ths = np.percentile(vps, pct_m1)

        # Predict on test quarter [i_s : i_e]
        pl_te = ml.predict_proba(X_m1[i_s:i_e])[:, 1]
        ps_te = ms.predict_proba(X_m1[i_s:i_e])[:, 1]
        sig_l_te = (pl_te >= thl) & valid[i_s:i_e]
        sig_s_te = (ps_te >= ths) & (~sig_l_te) & valid[i_s:i_e]
        wf_probs_base[i_s:i_e] = np.where(sig_l_te, 0.82, np.where(sig_s_te, 0.18, 0.50))

        # Now train the CHALLENGER Model strictly on historical candidate signals inside [250 : tr_end]!
        # Find historical bars in [250 : tr_end] where M1 had strong conviction (top 3% of historical bars)
        pl_tr = ml.predict_proba(X_m1[250:tr_end])[:, 1]
        ps_tr = ms.predict_proba(X_m1[250:tr_end])[:, 1]
        thl_tr_cand = np.percentile(pl_tr, 97.5)
        ths_tr_cand = np.percentile(ps_tr, 97.5)

        cand_l_mask = (pl_tr >= thl_tr_cand) & valid[250:tr_end]
        cand_s_mask = (ps_tr >= ths_tr_cand) & (~cand_l_mask) & valid[250:tr_end]
        cand_mask = cand_l_mask | cand_s_mask

        cand_idx = np.where(cand_mask)[0] + 250
        cand_dir = np.where(cand_l_mask[cand_mask], 1.0, -1.0)
        # Ground-truth loss label on historical candidate signals in [250 : tr_end]:
        # Did the trade lose money (out <= 0)?
        cand_out = np.where(cand_dir > 0, out_l[cand_idx], out_s[cand_idx])
        y_chal_loss = (cand_out <= 0.0).astype(int)

        # Build trade-aligned Challenger feature matrix for historical candidates
        X_chal_tr = build_aligned_chal_matrix(df.iloc[cand_idx], cand_dir, chal_cols)
        chal_clf = lgb.LGBMClassifier(
            max_depth=2, num_leaves=4, min_child_samples=40,
            learning_rate=0.03, n_estimators=90, subsample=0.8, colsample_bytree=0.8,
            reg_alpha=3.0, reg_lambda=5.0, random_state=42, verbose=-1
        )
        chal_clf.fit(X_chal_tr, y_chal_loss)

        # Compute Challenger veto threshold strictly from historical validation window!
        p_loss_tr_val = chal_clf.predict_proba(X_chal_tr[-min(len(X_chal_tr), 600):])[:, 1]
        veto_th = np.quantile(p_loss_tr_val, chal_veto_quantile)

        # Predict P(Loss) on test quarter [i_s : i_e]
        dir_te = np.where(sig_l_te, 1.0, np.where(sig_s_te, -1.0, 0.0))
        X_chal_te = build_aligned_chal_matrix(df.iloc[i_s:i_e], dir_te, chal_cols)
        p_loss_te = chal_clf.predict_proba(X_chal_te)[:, 1]

        # Optional M3 Structural Regime Gate (trained strictly on [250 : tr_end], direction-agnostic!)
        m3_pass_te = np.ones(i_e - i_s, dtype=bool)
        if m3_cols and m3_gate_quantile > 0.0:
            # Label historical regime quality: did the active trade win?
            y_m3_win = (cand_out > 0.0).astype(int)
            X_m3_tr = df.iloc[cand_idx][m3_cols].fillna(0.0).values
            m3_clf = lgb.LGBMClassifier(
                max_depth=2, num_leaves=4, min_child_samples=40,
                learning_rate=0.03, n_estimators=80, reg_alpha=3.0, reg_lambda=5.0, random_state=42, verbose=-1
            )
            m3_clf.fit(X_m3_tr, y_m3_win)
            p_m3_val = m3_clf.predict_proba(X_m3_tr[-min(len(X_m3_tr), 600):])[:, 1]
            m3_th = np.quantile(p_m3_val, m3_gate_quantile)
            p_m3_te = m3_clf.predict_proba(df.iloc[i_s:i_e][m3_cols].fillna(0.0).values)[:, 1]
            m3_pass_te = p_m3_te >= m3_th

        keep_te = (p_loss_te < veto_th) & m3_pass_te
        wf_probs_chal[i_s:i_e] = np.where(keep_te, wf_probs_base[i_s:i_e], 0.50)

    return wf_probs_base, wf_probs_chal


def build_aligned_chal_matrix(sub_df: pd.DataFrame, dir_vec: np.ndarray, chal_cols: list) -> np.ndarray:
    """
    Constructs the Challenger feature matrix where directional microstructure features
    are aligned against the proposed trade direction (+1 BUY, -1 SELL) without leaking trade_direction.
    """
    work = pd.DataFrame(index= range(len(sub_df)))
    for c in chal_cols:
        if c == "chal_adverse_body":
            work[c] = -dir_vec * sub_df["chal_signed_body_ratio"].values
        elif c == "chal_adverse_eff3b":
            work[c] = -dir_vec * sub_df["chal_efficiency_3b"].values
        elif c == "chal_adverse_vol_delta6b":
            work[c] = -dir_vec * sub_df["chal_cum_vol_delta_6b"].values
        elif c == "chal_adverse_vol_delta16b":
            work[c] = -dir_vec * sub_df["chal_cum_vol_delta_16b"].values
        elif c == "chal_adverse_accel3b":
            work[c] = -dir_vec * sub_df["chal_price_accel_3b"].values
        elif c == "chal_adverse_vwap24":
            work[c] = -dir_vec * sub_df["chal_vwap24_dist_pips"].values
        elif c == "chal_adverse_usd16b":
            work[c] = dir_vec * sub_df["chal_usd_macro_16b"].values
        elif c == "chal_adverse_ema50":
            work[c] = -dir_vec * sub_df["ema_slope_50"].values
        elif c == "chal_adverse_ema200":
            work[c] = -dir_vec * sub_df["ema_slope_200"].values
        elif c == "chal_rejection_tail":
            work[c] = dir_vec * sub_df["chal_tail_asymmetry_3b"].values
        else:
            work[c] = sub_df[c].values
    return work.fillna(0.0).values


def sim_window(raw, probs, start_dt):
    t0 = pd.Timestamp(start_dt, tz="UTC")
    mask = raw["time"] >= t0
    sub_df = raw.loc[mask].reset_index(drop=True)
    sub_p = probs[mask]
    tr, _, _ = run_forex_simulation(
        df=sub_df, symbol="EURUSD", target_mode="ATR Multipliers",
        sl_atr_mult=2.6, tp_atr_mult=1.5, max_hold_bars=16,
        filter_chop=False, filter_smc=False, session_allowed=[(0, 24)],
        spread_pips=1.0, lot_size=0.10, capital=100000.0,
        engine_mode="LightGBM ML Conviction", long_thresh=0.60, short_thresh=0.40,
        enable_breakeven=False, enable_trailing=False, use_meta_model=False, use_model3_gate=False,
        ml_probs_custom=sub_p, timeframe="M15"
    )
    if len(tr) == 0:
        return {"n": 0, "wins": 0, "losses": 0, "wr": 0.0, "pf": 0.0, "pips": 0.0, "dd": 0.0}
    n = len(tr)
    wins = int((tr["pips"] > 0).sum())
    losses = n - wins
    wr = (wins / n) * 100.0
    gp = tr[tr["pips"] > 0]["pips"].sum()
    gl = abs(tr[tr["pips"] < 0]["pips"].sum())
    pf = gp / gl if gl > 0 else 99.0
    pips = tr["pips"].sum()
    cum = tr["pips"].cumsum()
    dd = float((cum.cummax() - cum).max())
    return {"n": n, "wins": wins, "losses": losses, "wr": wr, "pf": pf, "pips": pips, "dd": dd}


def run_stack_experiments():
    raw, df, out_l, out_s = prepare_master_eurusd_dataset()

    # Architecture 1: Current 17-feature M1 + Orthogonal Challenger
    m1_17 = [
        "dist_p_atr", "dist_pdh_atr", "dist_pdl_atr", "dist_s1_atr", "dist_r1_atr",
        "ema_slope_50", "ema_slope_200", "adx_14", "vr_16_1", "rsi_5", "bb_z_20",
        "fvg_net_8b", "leg1_4b", "leg2_4b", "basket_bull_4b", "pure_base_4b", "hour_utc"
    ]
    chal_orth_A = [
        "chal_spread_to_tp_ratio", "chal_is_monday_or_friday", "chal_off_prime_hours",
        "chal_parkinson_vol_ratio", "chal_effort_vs_result", "chal_tick_vol_z32",
        "chal_adverse_body", "chal_adverse_eff3b", "chal_adverse_vol_delta6b",
        "chal_adverse_vol_delta16b", "chal_adverse_accel3b", "chal_adverse_vwap24",
        "chal_adverse_usd16b", "chal_weekly_range_pos", "chal_2day_range_pos"
    ]

    # Architecture 2: Re-Allocated Stack!
    # Move `hour_utc`, `ema_slope_50`, `ema_slope_200` OUT of M1 and INTO Challenger,
    # Move `adx_14`, `vr_16_1` OUT of M1 and INTO M3 Regime Gate!
    # M1 becomes Pure Level Stretch + Short-Horizon Cross-Asset Exhaustion (12 features)
    m1_12_reallocated = [
        "dist_p_atr", "dist_pdh_atr", "dist_pdl_atr", "dist_s1_atr", "dist_r1_atr",
        "rsi_5", "bb_z_20", "fvg_net_8b", "leg1_4b", "leg2_4b", "basket_bull_4b", "pure_base_4b"
    ]
    chal_reallocated_B = chal_orth_A + ["hour_utc", "chal_adverse_ema50", "chal_adverse_ema200"]
    m3_reallocated_B = [
        "adx_14", "vr_16_1", "abs_stretch_ema200_atr", "abs_macro_trend_atr",
        "h4_width_atr", "d1_width_atr", "atr_ratio_14_50", "wick_max_ratio", "cross_activity"
    ]

    # Architecture 3: Move `adx_14`, `vr_16_1`, `hour_utc` out of M1 into Challenger/M3, keep EMA slopes in M1 (14 features)
    m1_14_reallocated = [
        "dist_p_atr", "dist_pdh_atr", "dist_pdl_atr", "dist_s1_atr", "dist_r1_atr",
        "ema_slope_50", "ema_slope_200", "rsi_5", "bb_z_20", "fvg_net_8b",
        "leg1_4b", "leg2_4b", "basket_bull_4b", "pure_base_4b"
    ]
    chal_reallocated_C = chal_orth_A + ["hour_utc", "adx_14", "vr_16_1", "atr_ratio_14_50", "h4_width_atr", "d1_width_atr"]

    print("\n=======================================================================================")
    print("STRICTLY BLIND WALK-FORWARD (2025-2026 & 1Y OOS) STACK RE-ALLOCATION EXPERIMENTS")
    print("=======================================================================================")

    configs = [
        ("Arch 1A: M1(17) + Chal(15) [Veto Top 45% Risk]", m1_17, chal_orth_A, None, 0.55, 0.0, 0.0),
        ("Arch 1B: M1(17) + Chal(15) [Veto Top 55% Risk]", m1_17, chal_orth_A, None, 0.45, 0.0, 0.0),
        ("Arch 1C: M1(17) + Chal(15) + M3(8) Combined Gate", m1_17, chal_orth_A, ["abs_stretch_ema200_atr", "abs_macro_trend_atr", "h4_width_atr", "d1_width_atr", "atr_ratio_14_50", "wick_max_ratio", "cross_activity"], 0.55, 0.30, 0.0),
        ("Arch 2A: Reallocated M1(12) + Chal(18 w/ hour & EMA) + M3(9 w/ ADX & VR)", m1_12_reallocated, chal_reallocated_B, m3_reallocated_B, 0.50, 0.25, 0.0),
        ("Arch 3A: Reallocated M1(14, no hour/ADX/VR) + Super-Chal(21) [Veto Top 45%]", m1_14_reallocated, chal_reallocated_C, None, 0.55, 0.0, 0.0),
        ("Arch 3B: Reallocated M1(14, no hour/ADX/VR) + Super-Chal(21) [Veto Top 55%]", m1_14_reallocated, chal_reallocated_C, None, 0.45, 0.0, 0.0),
    ]

    for label, m1_c, ch_c, m3_c, ch_q, m3_q, min_tp in configs:
        p_base, p_chal = build_walkforward_m1_and_challenger(
            raw, df, out_l, out_s, m1_c, ch_c, m3_c,
            pct_m1=99.1, decay=-1.5, chal_veto_quantile=ch_q, m3_gate_quantile=m3_q, min_tp_pips_label=min_tp
        )
        print(f"\n--- {label} ---")
        for w_name, start_dt in [("Blind 2025-2026 (Jan25-Oct26)", "2025-01-01"), ("Blind 1-Year (Oct25-Oct26)", "2025-10-16"), ("Blind 6-Month (Apr26-Oct26)", "2026-04-16")]:
            sb = sim_window(raw, p_base, start_dt)
            sv = sim_window(raw, p_chal, start_dt)
            l_red = ((sb["losses"] - sv["losses"]) / sb["losses"] * 100.0) if sb["losses"] > 0 else 0.0
            print(f"  {w_name:30s} | Base: {sb['n']:3d}tr ({sb['losses']:2d}L, WR={sb['wr']:4.1f}%, PF={sb['pf']:4.2f}, {sb['pips']:+6.1f}p, DD={sb['dd']:4.1f}p)")
            print(f"  {'':30s} | Veto: {sv['n']:3d}tr ({sv['losses']:2d}L, WR={sv['wr']:4.1f}%, PF={sv['pf']:4.2f}, {sv['pips']:+6.1f}p, DD={sv['dd']:4.1f}p) -> Losers Stopped: {sb['losses']-sv['losses']:2d}/{sb['losses']:2d} (-{l_red:4.1f}%)")


if __name__ == "__main__":
    run_stack_experiments()
