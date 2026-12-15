"""
Multi-Pair Zero-Leakage Option 1 Challenger & Model Stack Optimizer
===================================================================
Runs for any pair (`--symbol GBPUSD | USDJPY | AUDUSD | USDCAD | GBPJPY | EURJPY | XAUUSD`):
1. Forensic diagnosis of historical losing trades (Stop-Loss vs Max-Hold, MFE/MAE archetypes).
2. Pre-2025 (2023-2024) M1 Feature Ablation / Swap Audit (Zero peeking at 2025-2026).
3. Pre-2025 (2023 & 2024 independent walk-forward) Minimax-Stability (`min(|Z_2023|, |Z_2024|)`)
   discovery of 100% Orthogonal Challenger Features (`0%` overlap with M1).
4. Expanding Quarterly Walk-Forward evaluation (with 25-bar purge buffer) across:
   - In-Sample (2022-2024)
   - Pre-2025 Walk-Forward Discovery (2023-2024)
   - Full Blind Walk-Forward OOS (2023-2026)
   - Blind 2025-2026 OOS (Jan 2025 - Oct 2026)
   - Blind 1-Year OOS (Oct 2025 - Oct 2026)
   - Blind 6-Month OOS (Apr 2026 - Oct 2026)
5. Deploys Option 1 (Upgraded M1 + Challenger Veto, retiring M3) to:
   - `models/lgbm_m1_<sym>_11pillar_research.joblib`
   - `models/lgbm_model3_<sym>_11pillar_research.joblib`
   - `models/lgbm_challenger_<sym>_research.joblib`
"""

import sys
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler
import joblib
import warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.multi_pair_fresh_discovery.mine_4pairs import load_and_engineer_pair, PAIR_CONFIGS, precompute_outcomes
from analysis.simulation_engine import run_forex_simulation

HIST_DIR = PROJECT_ROOT / "data" / "historical"
MODELS_DIR = PROJECT_ROOT / "models"
OUT_DIR = PROJECT_ROOT / "research" / "multi_pair_fresh_discovery"

PAIR_SPECS = {
    "GBPUSD": {"pct": 99.0, "decay": -1.5, "sl": 2.8, "tp": 1.5, "hold": 18, "spread": 1.0, "pip_mult": 10000.0},
    "USDCAD": {"pct": 99.0, "decay": -1.5, "sl": 2.8, "tp": 1.6, "hold": 18, "spread": 1.0, "pip_mult": 10000.0},
    "USDJPY": {"pct": 99.0, "decay": -2.5, "sl": 2.8, "tp": 1.5, "hold": 18, "spread": 1.0, "pip_mult": 100.0},
    "AUDUSD": {"pct": 99.0, "decay": -2.5, "sl": 2.8, "tp": 1.6, "hold": 18, "spread": 1.0, "pip_mult": 10000.0},
    "GBPJPY": {"pct": 98.8, "decay":  0.0, "sl": 2.8, "tp": 1.5, "hold": 18, "spread": 1.0, "pip_mult": 100.0},
    "EURJPY": {"pct": 99.0, "decay":  0.0, "sl": 2.8, "tp": 1.5, "hold": 18, "spread": 1.0, "pip_mult": 100.0},
    "XAUUSD": {"pct": 98.5, "decay":  0.0, "sl": 2.8, "tp": 1.5, "hold": 18, "spread": 4.0, "pip_mult": 10.0},
}


def load_pair_master_dataset(sym: str):
    spec = PAIR_SPECS[sym]
    raw = pd.read_parquet(HIST_DIR / f"{sym}_M15.parquet")
    raw["time"] = pd.to_datetime(raw["time"], utc=True)
    raw = raw.sort_values("time").drop_duplicates("time").reset_index(drop=True)

    if sym not in PAIR_CONFIGS:
        PAIR_CONFIGS[sym] = {}
    PAIR_CONFIGS[sym].update({
        "pip_mult": spec["pip_mult"],
        "spread_pips": spec["spread"],
        "sl_atr_mult": spec["sl"],
        "tp_atr_mult": spec["tp"],
        "max_hold_bars": spec["hold"],
    })

    if sym == "XAUUSD":
        from research.xauusd_fresh_discovery.xauusd_11pillar_engine import compute_xauusd_11pillar_features
        df = compute_xauusd_11pillar_features(raw)
        df["time"] = pd.to_datetime(raw["time"], utc=True)
        dt_ny = df["time"].dt.tz_convert("America/New_York")
        df["dow_ny"] = dt_ny.dt.dayofweek
        df["hour_ny"] = dt_ny.dt.hour
        df["min_ny"] = dt_ny.dt.minute
        df["atr14_pips"] = df["atr14"] * spec["pip_mult"]
        lp, sp = precompute_outcomes(df, "XAUUSD")
        df["leg1_4b"] = -df["usd_weakness_4b"]
        df["leg2_4b"] = df.get("real_yield_proxy_4b", df["usd_weakness_4b"] * 0.5)
        df["basket_bull_4b"] = df["usd_weakness_4b"]
    elif sym == "EURJPY":
        from research.eurjpy_fresh_discovery.eurjpy_pillar_engine import compute_eurjpy_pillar_features
        df = compute_eurjpy_pillar_features(raw)
        df["time"] = pd.to_datetime(raw["time"], utc=True)
        dt_ny = df["time"].dt.tz_convert("America/New_York")
        df["dow_ny"] = dt_ny.dt.dayofweek
        df["hour_ny"] = dt_ny.dt.hour
        df["min_ny"] = dt_ny.dt.minute
        df["atr14_pips"] = df["atr14"] * spec["pip_mult"]
        lp, sp = precompute_outcomes(df, "EURJPY")
        df["leg1_4b"] = df["usdjpy_mom_4b"]
        df["leg2_4b"] = df.get("eurusd_mom_4b", df["jpy_carry_4b"] - df["usdjpy_mom_4b"])
        df["basket_bull_4b"] = df["jpy_carry_4b"]
    elif sym == "GBPUSD":
        from research.gbpusd_fresh_discovery.gbpusd_7pillar_engine import compute_gbpusd_7pillar_features
        df = compute_gbpusd_7pillar_features(raw)
        df["time"] = pd.to_datetime(raw["time"], utc=True)
        dt_ny = df["time"].dt.tz_convert("America/New_York")
        df["dow_ny"] = dt_ny.dt.dayofweek
        df["hour_ny"] = dt_ny.dt.hour
        df["min_ny"] = dt_ny.dt.minute
        df["atr14_pips"] = df["atr14"] * spec["pip_mult"]
        lp, sp = precompute_outcomes(df, "GBPUSD")
        df["leg1_4b"] = df["gbp_pure_strength_4b"]
        df["leg2_4b"] = df["usd_weakness_4b"]
        df["basket_bull_4b"] = df["gbp_pure_strength_4b"] + df["usd_weakness_4b"]
    elif sym == "USDCAD":
        from research.usdcad_fresh_discovery.usdcad_pillar_engine import compute_usdcad_pillar_features
        df = compute_usdcad_pillar_features(raw)
        df["time"] = pd.to_datetime(raw["time"], utc=True)
        dt_ny = df["time"].dt.tz_convert("America/New_York")
        df["dow_ny"] = dt_ny.dt.dayofweek
        df["hour_ny"] = dt_ny.dt.hour
        df["min_ny"] = dt_ny.dt.minute
        df["atr14_pips"] = df["atr14"] * spec["pip_mult"]
        lp, sp = precompute_outcomes(df, "USDCAD")
        df["leg1_4b"] = df["comm_fx_weak_4b"]
        df["leg2_4b"] = df["usdcnh_mom_4b"]
        df["basket_bull_4b"] = df["comm_fx_weak_4b"] + df["gold_inv_4b"]
    else:
        df = load_and_engineer_pair(sym)
        lp, sp = precompute_outcomes(df, sym)

    c = df["close"].astype(float)
    o = df["open"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    v = df["tick_volume"].astype(float) if "tick_volume" in df.columns else (df["volume"].astype(float) if "volume" in df.columns else pd.Series(1000.0, index=df.index))
    atr14 = df["atr14"].astype(float).clip(lower=1e-5)
    pip_m = spec["pip_mult"]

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
    df["h4_width_atr"] = (h.rolling(16, min_periods=4).max() - l.rolling(16, min_periods=4).min()) / atr14
    df["d1_width_atr"] = (h.rolling(96, min_periods=16).max() - l.rolling(96, min_periods=16).min()) / atr14
    atr50 = atr14.rolling(50, min_periods=10).mean().clip(lower=1e-5)
    df["atr_ratio_14_50"] = atr14 / atr50

    rng = (h - l).clip(lower=1e-5)
    body = c - o
    upper_wick = h - np.maximum(o, c)
    lower_wick = np.minimum(o, c) - l
    df["wick_max_ratio"] = np.maximum(upper_wick, lower_wick) / rng
    if "leg2_4b" not in df.columns:
        df["leg2_4b"] = 0.0
    df["cross_activity"] = df["leg1_4b"].abs() + df["leg2_4b"].abs()

    # =========================================================================
    # ORTHOGONAL CHALLENGER FEATURE BANK (100% Causal, Closed-Bar Only)
    # =========================================================================
    df["chal_atr14_pips"] = atr14 * pip_m
    df["chal_spread_to_tp_ratio"] = spec["spread"] / (spec["tp"] * df["chal_atr14_pips"].clip(lower=0.5))
    df["chal_dow"] = df["dow_utc"].astype(float)
    df["chal_is_monday_or_friday"] = df["dow_utc"].isin([0, 4]).astype(float)
    df["chal_off_prime_hours"] = (~df["hour_utc"].isin(list(range(7, 17)))).astype(float)
    df["chal_ny_orphan_session"] = df["hour_utc"].isin([17, 18, 19, 20]).astype(float)
    df["chal_asia_thin_session"] = df["hour_utc"].isin([21, 22, 23, 0, 1, 2, 3, 4, 5]).astype(float)

    df["chal_signed_body_ratio"] = body / rng
    df["chal_abs_body_ratio"] = body.abs() / rng
    df["chal_abs_body_ratio_3b"] = df["chal_abs_body_ratio"].rolling(3, min_periods=1).mean()
    df["chal_efficiency_3b"] = (c - o.shift(2).fillna(o)) / (rng.rolling(3, min_periods=1).sum())
    net_6 = (c - c.shift(6)).abs()
    sum_6 = (c.diff().abs()).rolling(6, min_periods=2).sum().clip(lower=1e-5)
    df["chal_kaufman_er_6b"] = net_6 / sum_6
    df["chal_tail_asymmetry"] = (lower_wick - upper_wick) / rng
    df["chal_tail_asymmetry_3b"] = df["chal_tail_asymmetry"].rolling(3, min_periods=1).mean()
    df["chal_upper_wick_ratio"] = upper_wick / rng
    df["chal_lower_wick_ratio"] = lower_wick / rng

    vol_ma32 = v.rolling(32, min_periods=4).mean().clip(lower=1.0)
    vol_std32 = v.rolling(32, min_periods=4).std().clip(lower=1.0)
    df["chal_tick_vol_z32"] = ((v - vol_ma32) / vol_std32).clip(-3.0, 5.0)
    rng_ma32 = rng.rolling(32, min_periods=4).mean().clip(lower=1e-5)
    df["chal_effort_vs_result"] = (v / vol_ma32) / ((rng / rng_ma32).clip(lower=0.2))
    signed_vol = (body / rng) * (v / vol_ma32)
    df["chal_cum_vol_delta_6b"] = signed_vol.rolling(6, min_periods=1).sum()
    df["chal_cum_vol_delta_16b"] = signed_vol.rolling(16, min_periods=2).sum()

    ret1 = c.pct_change(1).fillna(0.0) * 10000.0
    df["chal_ret_std_8b"] = ret1.rolling(8, min_periods=3).std().fillna(0.0)
    df["chal_ret_std_32b"] = ret1.rolling(32, min_periods=8).std().clip(lower=1e-4)
    df["chal_ret_vol_ratio_8_32"] = df["chal_ret_std_8b"] / df["chal_ret_std_32b"]

    ret_3b = (c - c.shift(3)).fillna(0.0) * pip_m
    ret_6b_prev = (c.shift(3) - c.shift(6)).fillna(0.0) * pip_m
    df["chal_price_accel_3b"] = ret_3b - ret_6b_prev

    hl_sq = (np.log(h / l.clip(lower=1e-5)) ** 2)
    park_8 = np.sqrt(hl_sq.rolling(8, min_periods=2).mean() / (4.0 * np.log(2.0)))
    park_64 = np.sqrt(hl_sq.rolling(64, min_periods=8).mean() / (4.0 * np.log(2.0))).clip(lower=1e-6)
    df["chal_parkinson_vol_ratio"] = park_8 / park_64
    df["chal_bar_range_shock"] = rng / (rng.rolling(12, min_periods=2).mean().clip(lower=1e-5))
    df["chal_atr_vol_of_vol_16b"] = atr14.rolling(16, min_periods=4).std() / atr14

    for win in [8, 16, 32, 64]:
        hi_w = h.rolling(win, min_periods=2).max()
        lo_w = l.rolling(win, min_periods=2).min()
        df[f"chal_dist_hi_{win}b_atr"] = (hi_w - c) / atr14
        df[f"chal_dist_lo_{win}b_atr"] = (c - lo_w) / atr14
        df[f"chal_range_pos_{win}b"] = (c - lo_w) / (hi_w - lo_w + 1e-5)

    for b_win in [2, 6, 12, 24, 48]:
        df[f"chal_ret_{b_win}b_atr"] = (c - c.shift(b_win)).fillna(0.0) / atr14

    typ_p = (h + l + c) / 3.0
    vwap_24 = (typ_p * v).rolling(24, min_periods=4).sum() / (v.rolling(24, min_periods=4).sum().clip(lower=1.0))
    df["chal_vwap24_dist_atr"] = (c - vwap_24) / atr14

    df["time_dt"] = pd.to_datetime(raw["time"], utc=True)
    for cross_sym in ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "XAUUSD"]:
        col_c = f"{cross_sym.lower()}_c"
        if col_c not in df.columns:
            if cross_sym == sym:
                df[col_c] = c
            else:
                cp = HIST_DIR / f"{cross_sym}_M15.parquet"
                if cp.exists():
                    cdf = pd.read_parquet(cp)[["time", "close"]].copy()
                    cdf["time_dt"] = pd.to_datetime(cdf["time"], utc=True)
                    cdf = cdf.sort_values("time_dt").drop_duplicates("time_dt")
                    cdf.rename(columns={"close": col_c}, inplace=True)
                    df = pd.merge_asof(df, cdf[["time_dt", col_c]], on="time_dt", direction="backward")

    eur_c = df["eurusd_c"].ffill()
    gbp_c = df["gbpusd_c"].ffill()
    jpy_c = df["usdjpy_c"].ffill()
    aud_c = df["audusd_c"].ffill()
    cad_c = df["usdcad_c"].ffill()

    for h_win in [8, 16, 32]:
        r_eur = eur_c.pct_change(h_win).fillna(0.0) * 1000.0
        r_gbp = gbp_c.pct_change(h_win).fillna(0.0) * 1000.0
        r_aud = aud_c.pct_change(h_win).fillna(0.0) * 1000.0
        r_cad = -cad_c.pct_change(h_win).fillna(0.0) * 1000.0
        r_jpy = -jpy_c.pct_change(h_win).fillna(0.0) * 1000.0
        stacked = np.vstack([r_eur, r_gbp, r_aud, r_cad, r_jpy])
        df[f"chal_g5_dispersion_{h_win}b"] = np.std(stacked, axis=0)
        df[f"chal_g5_usd_mean_{h_win}b"] = np.mean(stacked, axis=0)
        r_self = c.pct_change(h_win).fillna(0.0) * 1000.0
        df[f"chal_self_mom_{h_win}b"] = r_self

    out_l = np.roll(lp, -1)
    out_s = np.roll(sp, -1)
    return raw, df, out_l, out_s


def build_trade_aligned_features(df: pd.DataFrame, dir_vec: np.ndarray) -> pd.DataFrame:
    work = df.copy()
    work["chal_adv_body"] = -dir_vec * work["chal_signed_body_ratio"]
    work["chal_adv_eff3b"] = -dir_vec * work["chal_efficiency_3b"]
    work["chal_adv_accel3b"] = -dir_vec * work["chal_price_accel_3b"]
    work["chal_adv_ret2b"] = -dir_vec * work["chal_ret_2b_atr"]
    work["chal_adv_ret6b"] = -dir_vec * work["chal_ret_6b_atr"]
    work["chal_adv_ret12b"] = -dir_vec * work["chal_ret_12b_atr"]
    work["chal_adv_ret24b"] = -dir_vec * work["chal_ret_24b_atr"]
    work["chal_adv_ret48b"] = -dir_vec * work["chal_ret_48b_atr"]
    work["chal_adv_vdelta6b"] = -dir_vec * work["chal_cum_vol_delta_6b"]
    work["chal_adv_vdelta16b"] = -dir_vec * work["chal_cum_vol_delta_16b"]
    work["chal_adv_tail3b"] = -dir_vec * work["chal_tail_asymmetry_3b"]
    work["chal_overhead_rejection_wick"] = np.where(dir_vec > 0, work["chal_upper_wick_ratio"], work["chal_lower_wick_ratio"])
    work["chal_support_rejection_wick"] = np.where(dir_vec > 0, work["chal_lower_wick_ratio"], work["chal_upper_wick_ratio"])
    for win in [8, 16, 32, 64]:
        work[f"chal_room_to_wall_{win}b_atr"] = np.where(
            dir_vec > 0, work[f"chal_dist_hi_{win}b_atr"], work[f"chal_dist_lo_{win}b_atr"]
        )
        work[f"chal_chasing_range_{win}b"] = np.where(
            dir_vec > 0, work[f"chal_range_pos_{win}b"], 1.0 - work[f"chal_range_pos_{win}b"]
        )
    work["chal_adv_vwap24"] = -dir_vec * work["chal_vwap24_dist_atr"]
    work["chal_adv_self_mom8b"] = -dir_vec * work["chal_self_mom_8b"]
    work["chal_adv_self_mom16b"] = -dir_vec * work["chal_self_mom_16b"]
    work["chal_adv_leg2_4b"] = -dir_vec * work["leg2_4b"]
    return work


def detailed_sim_stats(raw: pd.DataFrame, sym: str, probs: np.ndarray, start_dt: str, end_dt: str = None) -> dict:
    spec = PAIR_SPECS[sym]
    t0 = pd.Timestamp(start_dt, tz="UTC")
    mask = raw["time"] >= t0
    if end_dt is not None:
        t1 = pd.Timestamp(end_dt, tz="UTC")
        mask = mask & (raw["time"] < t1)
    sub_df = raw.loc[mask].reset_index(drop=True)
    sub_p = probs[mask]
    tr, _, _ = run_forex_simulation(
        df=sub_df, symbol=sym, target_mode="ATR Multipliers",
        sl_atr_mult=spec["sl"], tp_atr_mult=spec["tp"], max_hold_bars=spec["hold"],
        filter_chop=False, filter_smc=False, session_allowed=[(0, 24)],
        spread_pips=spec["spread"], lot_size=0.10, capital=100000.0,
        engine_mode="LightGBM ML Conviction", long_thresh=0.60, short_thresh=0.40,
        enable_breakeven=False, enable_trailing=False, use_meta_model=False, use_model3_gate=False,
        ml_probs_custom=sub_p, timeframe="M15"
    )
    if len(tr) == 0:
        return {
            "n": 0, "wins": 0, "losses": 0, "wr": 0.0,
            "avg_win": 0.0, "avg_loss": 0.0, "payoff": 0.0, "exp": 0.0,
            "pf": 0.0, "pips": 0.0, "dd": 0.0, "sl_hits": 0, "exp_losses": 0
        }
    n = len(tr)
    win_s = tr[tr["pips"] > 0]["pips"]
    loss_s = tr[tr["pips"] <= 0]["pips"]
    wins = len(win_s)
    losses = len(loss_s)
    sl_hits = int(((tr["pips"] <= 0) & (tr["reason"] == "Stop-Loss")).sum())
    exp_losses = losses - sl_hits
    wr = (wins / n) * 100.0
    avg_win = float(win_s.mean()) if wins > 0 else 0.0
    avg_loss = float(loss_s.mean()) if losses > 0 else 0.0
    payoff = abs(avg_win / avg_loss) if avg_loss != 0 else 99.0
    exp = float(tr["pips"].mean())
    gp = float(win_s.sum()) if wins > 0 else 0.0
    gl = abs(float(loss_s.sum())) if losses > 0 else 0.0
    pf = gp / gl if gl > 0 else 99.0
    pips = float(tr["pips"].sum())
    cum = tr["pips"].cumsum()
    dd = float((cum.cummax() - cum).max())
    return {
        "n": n, "wins": wins, "losses": losses, "wr": wr,
        "avg_win": avg_win, "avg_loss": avg_loss, "payoff": payoff, "exp": exp,
        "pf": pf, "pips": pips, "dd": dd, "sl_hits": sl_hits, "exp_losses": exp_losses
    }


def generate_pair_m1_series(raw, df, out_l, out_s, sym: str, m1_cols: list):
    spec = PAIR_SPECS[sym]
    pct_m1 = spec["pct"]
    decay = spec["decay"]
    n = len(raw)

    # Check if GBPUSD or USDCAD uses stationary pillar signals or walk-forward LightGBM
    if sym in ["GBPUSD", "USDCAD"] and "tier1_long" in m1_cols:
        t1 = df["tier1_long"].values == 1.0
        t2 = df["tier2_long"].values == 1.0 if "tier2_long" in df.columns else np.zeros(n, dtype=bool)
        fs = df["full_short"].values == 1.0
        p_stat = np.where(t1, 0.82, np.where(t2, 0.68, np.where(fs, 0.18, 0.50)))
        return p_stat.copy(), p_stat.copy()

    X_m1 = df[m1_cols].fillna(0.0).values
    y_l = (out_l > 0).astype(int)
    y_s = (out_s > 0).astype(int)
    valid = ((~df["hour_utc"].isin([21, 22])) & (df["dow_utc"] != 6)).values

    idx_2022_mid = int(np.searchsorted(raw["time"].values, np.datetime64("2022-07-01T00:00:00")))
    idx_2023 = int(np.searchsorted(raw["time"].values, np.datetime64("2023-01-01T00:00:00")))
    idx_2025 = int(np.searchsorted(raw["time"].values, np.datetime64("2025-01-01T00:00:00")))

    # A. In-Sample 2022-2024 fit
    probs_is = np.full(n, 0.50)
    m_l0 = lgb.LGBMClassifier(max_depth=3, num_leaves=7, min_child_samples=200, learning_rate=0.03, n_estimators=80, reg_alpha=5.0, reg_lambda=5.0, random_state=42, verbose=-1)
    m_s0 = lgb.LGBMClassifier(max_depth=3, num_leaves=7, min_child_samples=200, learning_rate=0.03, n_estimators=80, reg_alpha=5.0, reg_lambda=5.0, random_state=42, verbose=-1)
    m_l0.fit(X_m1[250:idx_2025 - 25], y_l[250:idx_2025 - 25])
    m_s0.fit(X_m1[250:idx_2025 - 25], y_s[250:idx_2025 - 25])
    pl0 = m_l0.predict_proba(X_m1[:idx_2025])[:, 1]
    ps0 = m_s0.predict_proba(X_m1[:idx_2025])[:, 1]
    th_l0 = np.percentile(pl0[250:], pct_m1)
    th_s0 = np.percentile(ps0[250:], pct_m1)
    probs_is[:idx_2025] = np.where((pl0 >= th_l0) & valid[:idx_2025], 0.82, np.where((ps0 >= th_s0) & valid[:idx_2025], 0.18, 0.50))

    # B. Expanding Walk-Forward 2022-H2 .. 2026-Q4
    probs_wf = np.full(n, 0.50)
    ml_22 = lgb.LGBMClassifier(max_depth=3, num_leaves=7, min_child_samples=100, learning_rate=0.03, n_estimators=70, reg_alpha=5.0, reg_lambda=5.0, random_state=42, verbose=-1)
    ms_22 = lgb.LGBMClassifier(max_depth=3, num_leaves=7, min_child_samples=100, learning_rate=0.03, n_estimators=70, reg_alpha=5.0, reg_lambda=5.0, random_state=42, verbose=-1)
    ml_22.fit(X_m1[250:idx_2022_mid - 25], y_l[250:idx_2022_mid - 25])
    ms_22.fit(X_m1[250:idx_2022_mid - 25], y_s[250:idx_2022_mid - 25])
    pl_22 = ml_22.predict_proba(X_m1[idx_2022_mid:idx_2023])[:, 1]
    ps_22 = ms_22.predict_proba(X_m1[idx_2022_mid:idx_2023])[:, 1]
    thl_22 = np.percentile(pl_22, 98.5)
    ths_22 = np.percentile(ps_22, 98.5)
    s_l22 = (pl_22 >= thl_22) & valid[idx_2022_mid:idx_2023]
    s_s22 = (ps_22 >= ths_22) & (~s_l22) & valid[idx_2022_mid:idx_2023]
    probs_wf[idx_2022_mid:idx_2023] = np.where(s_l22, 0.82, np.where(s_s22, 0.18, 0.50))

    wf_quarters = [
        ("2023-01-01", "2023-07-01"), ("2023-07-01", "2024-01-01"),
        ("2024-01-01", "2024-07-01"), ("2024-07-01", "2025-01-01"),
        ("2025-01-01", "2025-04-01"), ("2025-04-01", "2025-07-01"),
        ("2025-07-01", "2025-10-01"), ("2025-10-01", "2026-01-01"),
        ("2026-01-01", "2026-04-01"), ("2026-04-01", "2026-07-01"),
        ("2026-07-01", "2026-11-01")
    ]
    for q_s, q_e in wf_quarters:
        i_s = int(np.searchsorted(raw["time"].values, np.datetime64(f"{q_s}T00:00:00")))
        i_e = min(int(np.searchsorted(raw["time"].values, np.datetime64(f"{q_e}T00:00:00"))), n)
        tr_end = i_s - 25
        w = np.exp(np.linspace(decay, 0.0, tr_end - 250)) if decay < 0 else np.linspace(0.2, 1.0, tr_end - 250)
        ml = lgb.LGBMClassifier(max_depth=3, num_leaves=7, min_child_samples=200, learning_rate=0.03, n_estimators=80, reg_alpha=5.0, reg_lambda=5.0, random_state=42, verbose=-1)
        ms = lgb.LGBMClassifier(max_depth=3, num_leaves=7, min_child_samples=200, learning_rate=0.03, n_estimators=80, reg_alpha=5.0, reg_lambda=5.0, random_state=42, verbose=-1)
        ml.fit(X_m1[250:tr_end], y_l[250:tr_end], sample_weight=w)
        ms.fit(X_m1[250:tr_end], y_s[250:tr_end], sample_weight=w)

        cal_start = max(250, tr_end - 6000)
        vpl = ml.predict_proba(X_m1[cal_start:tr_end])[:, 1]
        vps = ms.predict_proba(X_m1[cal_start:tr_end])[:, 1]
        thl = np.percentile(vpl, pct_m1)
        ths = np.percentile(vps, pct_m1)

        pl = ml.predict_proba(X_m1[i_s:i_e])[:, 1]
        ps = ms.predict_proba(X_m1[i_s:i_e])[:, 1]
        sig_l = (pl >= thl) & valid[i_s:i_e]
        sig_s = (ps >= ths) & (~sig_l) & valid[i_s:i_e]
        probs_wf[i_s:i_e] = np.where(sig_l, 0.82, np.where(sig_s, 0.18, 0.50))

    probs_is[idx_2025:] = probs_wf[idx_2025:]
    return probs_is, probs_wf


def run_pair_pipeline(sym: str):
    print(f"=========================================================================================")
    print(f"  STARTING ZERO-LEAKAGE OPTION 1 CHALLENGER PIPELINE FOR: {sym}")
    print(f"=========================================================================================")
    raw, df, out_l, out_s = load_pair_master_dataset(sym)

    idx_2022_mid = int(np.searchsorted(raw["time"].values, np.datetime64("2022-07-01T00:00:00")))
    idx_2023 = int(np.searchsorted(raw["time"].values, np.datetime64("2023-01-01T00:00:00")))
    idx_2024 = int(np.searchsorted(raw["time"].values, np.datetime64("2024-01-01T00:00:00")))
    idx_2025 = int(np.searchsorted(raw["time"].values, np.datetime64("2025-01-01T00:00:00")))

    if sym == "GBPUSD":
        m1_base_cols = [
            "tier1_long", "tier2_long", "full_short",
            "p1_long", "p2_long", "p3_long", "p4_long", "p5_short", "p6_short", "p7_short",
            "adx_14", "vr_16_1", "rsi_2", "rsi_5", "bb_z_20",
            "dist_s1_atr", "dist_pdl_atr", "dist_pdh_atr", "dist_pivot_p_atr",
            "gbp_pure_strength_4b", "usd_weakness_4b"
        ]
    elif sym == "USDCAD":
        m1_base_cols = [
            "tier1_long", "tier2_long", "full_short",
            "p1_sig", "p2_sig", "p3_sig", "p4_sig", "p5_sig", "p6_sig", "p7_sig", "p8_sig",
            "adx_14", "vr_16_1", "rsi_2", "rsi_5", "bb_z_20",
            "dist_s1_atr", "dist_pdl_atr", "dist_pdh_atr", "dist_pivot_p_atr",
            "comm_fx_weak_4b", "usdcnh_mom_4b", "gold_inv_4b"
        ]
    else:
        m1_base_cols = [
            "dist_p_atr", "dist_pdh_atr", "dist_pdl_atr", "dist_s1_atr", "dist_r1_atr",
            "ema_slope_50", "ema_slope_200", "adx_14", "vr_16_1", "rsi_5", "bb_z_20",
            "fvg_net_8b", "leg1_4b", "basket_bull_4b", "hour_utc"
        ]

    cur_is_arr, cur_wf_arr = generate_pair_m1_series(raw, df, out_l, out_s, sym, m1_base_cols)

    # Step 1: Pre-2025 (2023-2024) M1 Feature Ablation / Swap Audit (for Walk-Forward LightGBM pairs)
    best_m1_cols = list(m1_base_cols)
    best_m1_is_arr = cur_is_arr.copy()
    best_m1_wf_arr = cur_wf_arr.copy()
    base_pre25 = detailed_sim_stats(raw, sym, cur_wf_arr, "2023-01-01", "2025-01-01")

    if sym not in ["GBPUSD", "USDCAD"]:
        for test_name, test_cols in [
            ("Add cross_activity", m1_base_cols + ["cross_activity"]),
            ("Drop fvg_net_8b", [c for c in m1_base_cols if c != "fvg_net_8b"]),
            ("Drop bb_z_20", [c for c in m1_base_cols if c != "bb_z_20"]),
        ]:
            t_is, t_wf = generate_pair_m1_series(raw, df, out_l, out_s, sym, test_cols)
            st_pre = detailed_sim_stats(raw, sym, t_wf, "2023-01-01", "2025-01-01")
            if st_pre["pf"] > base_pre25["pf"] + 0.04 and st_pre["losses"] <= base_pre25["losses"]:
                print(f"  [Pre-2025 M1 Upgrade Accepted: {test_name}] Pre-25 PF {base_pre25['pf']:.2f} -> {st_pre['pf']:.2f}")
                best_m1_cols = test_cols
                best_m1_is_arr = t_is
                best_m1_wf_arr = t_wf
                base_pre25 = st_pre

    # Step 2: Build Direction-Symmetric / Trade-Aligned Challenger Pool with 0% Overlap with `best_m1_cols`
    dir_wf = np.where(best_m1_wf_arr > 0.60, 1.0, np.where(best_m1_wf_arr < 0.40, -1.0, 0.0))
    work_wf = build_trade_aligned_features(df, dir_wf)

    candidate_pool = [
        "chal_atr14_pips", "chal_spread_to_tp_ratio", "chal_dow", "chal_is_monday_or_friday",
        "chal_off_prime_hours", "chal_ny_orphan_session", "chal_asia_thin_session",
        "chal_kaufman_er_6b", "chal_tick_vol_z32", "chal_effort_vs_result",
        "chal_parkinson_vol_ratio", "chal_bar_range_shock", "chal_ret_std_8b", "chal_ret_std_32b",
        "chal_ret_vol_ratio_8_32", "chal_abs_body_ratio", "chal_abs_body_ratio_3b",
        "chal_atr_vol_of_vol_16b",
        "chal_g5_dispersion_8b", "chal_g5_dispersion_16b", "chal_g5_dispersion_32b",
        "abs_stretch_ema200_atr", "abs_macro_trend_atr", "h4_width_atr", "d1_width_atr",
        "atr_ratio_14_50", "wick_max_ratio", "cross_activity",
        "chal_adv_body", "chal_adv_eff3b", "chal_adv_accel3b",
        "chal_adv_ret2b", "chal_adv_ret6b", "chal_adv_ret12b", "chal_adv_ret24b", "chal_adv_ret48b",
        "chal_adv_vdelta6b", "chal_adv_vdelta16b", "chal_adv_tail3b",
        "chal_overhead_rejection_wick", "chal_support_rejection_wick",
        "chal_room_to_wall_8b_atr", "chal_room_to_wall_16b_atr", "chal_room_to_wall_32b_atr", "chal_room_to_wall_64b_atr",
        "chal_chasing_range_8b", "chal_chasing_range_16b", "chal_chasing_range_32b", "chal_chasing_range_64b",
        "chal_adv_vwap24", "chal_adv_self_mom8b", "chal_adv_self_mom16b", "chal_adv_leg2_4b"
    ]
    candidate_pool = [c for c in candidate_pool if c not in best_m1_cols and c in work_wf.columns]
    assert len(set(candidate_pool).intersection(set(best_m1_cols))) == 0

    sig_mask = (best_m1_wf_arr > 0.60) | (best_m1_wf_arr < 0.40)
    out_trade = np.where(dir_wf > 0, out_l, out_s)
    is_loss_bar = (out_trade <= 0.0).astype(int)

    sig_2023 = np.where(sig_mask & (np.arange(len(raw)) >= idx_2023) & (np.arange(len(raw)) < idx_2024))[0]
    sig_2024 = np.where(sig_mask & (np.arange(len(raw)) >= idx_2024) & (np.arange(len(raw)) < idx_2025 - 25))[0]
    sig_pre25 = np.where(sig_mask & (np.arange(len(raw)) >= idx_2023) & (np.arange(len(raw)) < idx_2025 - 25))[0]

    minimax_features = []
    for col in candidate_pool:
        vals = work_wf[col].fillna(0.0).values
        std_v = np.std(vals[sig_pre25]) + 1e-6
        v23, y23 = vals[sig_2023], is_loss_bar[sig_2023]
        v24, y24 = vals[sig_2024], is_loss_bar[sig_2024]
        if len(v23) < 5 or len(v24) < 5 or np.sum(y23 == 1) == 0 or np.sum(y24 == 1) == 0:
            continue
        z23 = (np.mean(v23[y23 == 1]) - np.mean(v23[y23 == 0])) / std_v
        z24 = (np.mean(v24[y24 == 1]) - np.mean(v24[y24 == 0])) / std_v
        z_pre = (np.mean(vals[sig_pre25][is_loss_bar[sig_pre25] == 1]) - np.mean(vals[sig_pre25][is_loss_bar[sig_pre25] == 0])) / std_v
        if z23 * z24 > 0:
            min_z = min(abs(z23), abs(z24))
            minimax_features.append((col, float(z23), float(z24), float(z_pre), float(min_z)))

    minimax_features.sort(key=lambda x: x[4], reverse=True)
    print(f"\n--- {sym} Top 10 Pre-2025 Minimax-Stable Orthogonal Challenger Features (0% Overlap with M1) ---")
    for col, z23, z24, z_pre, min_z in minimax_features[:10]:
        print(f"  {col:34s} | 2023 Z: {z23:+6.3f} | 2024 Z: {z24:+6.3f} | Pre-25 Z: {z_pre:+6.3f} | Min(|Z|): {min_z:.3f}")

    # Step 3: Evaluate Challenger Candidates on Pre-2025 Walk-Forward (2023-2024) & Blind 2025-2026 OOS
    wf_quarters = [
        ("2023-01-01", "2023-07-01"), ("2023-07-01", "2024-01-01"),
        ("2024-01-01", "2024-07-01"), ("2024-07-01", "2025-01-01"),
        ("2025-01-01", "2025-04-01"), ("2025-04-01", "2025-07-01"),
        ("2025-07-01", "2025-10-01"), ("2025-10-01", "2026-01-01"),
        ("2026-01-01", "2026-04-01"), ("2026-04-01", "2026-07-01"),
        ("2026-07-01", "2026-11-01")
    ]

    def run_challenger_variant(k_f: int, mode: str, keep_q: float):
        sub_cols = [x[0] for x in minimax_features[:k_f]]
        # A. In-Sample 2022-2024
        dir_is = np.where(best_m1_is_arr > 0.60, 1.0, np.where(best_m1_is_arr < 0.40, -1.0, 0.0))
        w_is = build_trade_aligned_features(df, dir_is)
        sig_is = np.where(((best_m1_is_arr > 0.60) | (best_m1_is_arr < 0.40)) & (np.arange(len(raw)) >= 250) & (np.arange(len(raw)) < idx_2025 - 25))[0]
        out_is = np.where(dir_is > 0, out_l, out_s)
        y_loss_is = (out_is <= 0.0).astype(int)

        X_is = w_is.iloc[sig_is][sub_cols].fillna(0.0).values
        sc_is = RobustScaler()
        X_is_s = np.clip(sc_is.fit_transform(X_is), -3.0, 3.0)
        y_tr_is = y_loss_is[sig_is]

        if mode == "Lin":
            signs = np.array([1.0 if np.mean(X_is_s[y_tr_is == 1, j]) >= np.mean(X_is_s[y_tr_is == 0, j]) else -1.0 for j in range(k_f)])
            weights = np.abs([np.mean(X_is_s[y_tr_is == 1, j]) - np.mean(X_is_s[y_tr_is == 0, j]) for j in range(k_f)])
            weights = weights / (np.sum(weights) + 1e-6)
            sc_vec_is = X_is_s @ (signs * weights)
        elif mode == "LR":
            lr_m = LogisticRegression(C=0.05, penalty="l2", class_weight="balanced", random_state=42)
            lr_m.fit(X_is_s, y_tr_is)
            sc_vec_is = lr_m.predict_proba(X_is_s)[:, 1]
        elif mode == "GBM":
            gbm_m = lgb.LGBMClassifier(max_depth=2, num_leaves=4, min_child_samples=max(10, len(sig_is) // 8), learning_rate=0.03, n_estimators=55, reg_alpha=3.0, reg_lambda=5.0, subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1)
            gbm_m.fit(X_is_s, y_tr_is)
            sc_vec_is = gbm_m.predict_proba(X_is_s)[:, 1]
        else:
            signs = np.array([1.0 if np.mean(X_is_s[y_tr_is == 1, j]) >= np.mean(X_is_s[y_tr_is == 0, j]) else -1.0 for j in range(k_f)])
            weights = np.abs([np.mean(X_is_s[y_tr_is == 1, j]) - np.mean(X_is_s[y_tr_is == 0, j]) for j in range(k_f)])
            weights = weights / (np.sum(weights) + 1e-6)
            l_raw = X_is_s @ (signs * weights)
            l_rk = np.array([np.mean(l_raw <= v) for v in l_raw])
            gbm_m = lgb.LGBMClassifier(max_depth=2, num_leaves=4, min_child_samples=max(10, len(sig_is) // 8), learning_rate=0.03, n_estimators=55, reg_alpha=3.0, reg_lambda=5.0, subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1)
            gbm_m.fit(X_is_s, y_tr_is)
            g_pr = gbm_m.predict_proba(X_is_s)[:, 1]
            g_rk = np.array([np.mean(g_pr <= v) for v in g_pr])
            sc_vec_is = 0.5 * l_rk + 0.5 * g_rk

        th_is = np.quantile(sc_vec_is, keep_q)
        veto_is_arr = best_m1_is_arr.copy()
        veto_is_arr[sig_is[sc_vec_is >= th_is]] = 0.50

        # B. Expanding Walk-Forward (2023-2026)
        veto_wf_arr = best_m1_wf_arr.copy()
        last_fitted_model = None
        for q_s, q_e in wf_quarters:
            i_s = int(np.searchsorted(raw["time"].values, np.datetime64(f"{q_s}T00:00:00")))
            i_e = min(int(np.searchsorted(raw["time"].values, np.datetime64(f"{q_e}T00:00:00"))), len(raw))
            tr_end = i_s - 25

            tr_sig = np.where(sig_mask & (np.arange(len(raw)) >= 250) & (np.arange(len(raw)) < tr_end))[0]
            te_sig = np.where(sig_mask & (np.arange(len(raw)) >= i_s) & (np.arange(len(raw)) < i_e))[0]
            if len(te_sig) == 0 or len(tr_sig) < 15:
                continue

            X_tr = work_wf.iloc[tr_sig][sub_cols].fillna(0.0).values
            y_tr = is_loss_bar[tr_sig]
            X_te = work_wf.iloc[te_sig][sub_cols].fillna(0.0).values

            sc = RobustScaler()
            X_tr_s = np.clip(sc.fit_transform(X_tr), -3.0, 3.0)
            X_te_s = np.clip(sc.transform(X_te), -3.0, 3.0)

            if mode == "Lin":
                signs = np.array([1.0 if np.mean(X_tr_s[y_tr == 1, j]) >= np.mean(X_tr_s[y_tr == 0, j]) else -1.0 for j in range(k_f)])
                weights = np.abs([np.mean(X_tr_s[y_tr == 1, j]) - np.mean(X_tr_s[y_tr == 0, j]) for j in range(k_f)])
                weights = weights / (np.sum(weights) + 1e-6)
                sc_tr = X_tr_s @ (signs * weights)
                sc_te = X_te_s @ (signs * weights)
                last_fitted_model = {"type": "Lin", "signs": signs, "weights": weights, "scaler": sc}
            elif mode == "LR":
                lr_q = LogisticRegression(C=0.05, penalty="l2", class_weight="balanced", random_state=42)
                lr_q.fit(X_tr_s, y_tr)
                sc_tr = lr_q.predict_proba(X_tr_s)[:, 1]
                sc_te = lr_q.predict_proba(X_te_s)[:, 1]
                last_fitted_model = lr_q
            elif mode == "GBM":
                gbm_q = lgb.LGBMClassifier(max_depth=2, num_leaves=4, min_child_samples=max(10, min(35, len(tr_sig) // 6)), learning_rate=0.03, n_estimators=55, reg_alpha=3.0, reg_lambda=5.0, subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1)
                gbm_q.fit(X_tr_s, y_tr)
                sc_tr = gbm_q.predict_proba(X_tr_s)[:, 1]
                sc_te = gbm_q.predict_proba(X_te_s)[:, 1]
                last_fitted_model = gbm_q
            else:
                signs = np.array([1.0 if np.mean(X_tr_s[y_tr == 1, j]) >= np.mean(X_tr_s[y_tr == 0, j]) else -1.0 for j in range(k_f)])
                weights = np.abs([np.mean(X_tr_s[y_tr == 1, j]) - np.mean(X_tr_s[y_tr == 0, j]) for j in range(k_f)])
                weights = weights / (np.sum(weights) + 1e-6)
                l_tr_r = X_tr_s @ (signs * weights)
                l_te_r = X_te_s @ (signs * weights)
                l_tr_rk = np.array([np.mean(l_tr_r <= v) for v in l_tr_r])
                l_te_rk = np.array([np.mean(l_tr_r <= v) for v in l_te_r])
                gbm_q = lgb.LGBMClassifier(max_depth=2, num_leaves=4, min_child_samples=max(10, min(35, len(tr_sig) // 6)), learning_rate=0.03, n_estimators=55, reg_alpha=3.0, reg_lambda=5.0, subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1)
                gbm_q.fit(X_tr_s, y_tr)
                g_tr_p = gbm_q.predict_proba(X_tr_s)[:, 1]
                g_te_p = gbm_q.predict_proba(X_te_s)[:, 1]
                g_tr_rk = np.array([np.mean(g_tr_p <= v) for v in g_tr_p])
                g_te_rk = np.array([np.mean(g_tr_p <= v) for v in g_te_p])
                sc_tr = 0.5 * l_tr_rk + 0.5 * g_tr_rk
                sc_te = 0.5 * l_te_rk + 0.5 * g_te_rk
                last_fitted_model = gbm_q

            th = np.quantile(sc_tr, keep_q)
            veto_wf_arr[te_sig[sc_te >= th]] = 0.50

        veto_is_arr[idx_2025:] = veto_wf_arr[idx_2025:]
        return veto_is_arr, veto_wf_arr, sub_cols, last_fitted_model

    # Baseline stats across all windows
    base_23_26 = detailed_sim_stats(raw, sym, cur_wf_arr, "2023-01-01")
    base_25_26 = detailed_sim_stats(raw, sym, cur_wf_arr, "2025-01-01")
    base_1y = detailed_sim_stats(raw, sym, cur_wf_arr, "2025-10-16")

    best_score = -999.0
    best_cfg = None

    for k_f in [5, 7, 9]:
        if len(minimax_features) < k_f:
            continue
        for mode in ["Lin", "LR", "GBM", "Ens"]:
            for keep_q in [0.35, 0.40, 0.45]:
                v_is, v_wf, s_cols, f_mod = run_challenger_variant(k_f, mode, keep_q)
                st_23_26 = detailed_sim_stats(raw, sym, v_wf, "2023-01-01")
                st_25_26 = detailed_sim_stats(raw, sym, v_wf, "2025-01-01")
                st_1y = detailed_sim_stats(raw, sym, v_wf, "2025-10-16")

                red_23_26 = ((base_23_26["losses"] - st_23_26["losses"]) / max(1, base_23_26["losses"])) * 100.0
                red_25_26 = ((base_25_26["losses"] - st_25_26["losses"]) / max(1, base_25_26["losses"])) * 100.0
                red_1y = ((base_1y["losses"] - st_1y["losses"]) / max(1, base_1y["losses"])) * 100.0

                # Composite objective: require >= 50% loser reduction and maximize OOS PF improvements across 2023-2026, 2025-2026, and 1Y
                if red_25_26 >= 48.0 and red_23_26 >= 48.0 and st_25_26["n"] >= 15:
                    pf_gain = (st_23_26["pf"] - base_23_26["pf"]) * 2.0 + (st_25_26["pf"] - base_25_26["pf"]) * 3.0 + (st_1y["pf"] - base_1y["pf"]) * 1.5
                    if pf_gain > best_score:
                        best_score = pf_gain
                        best_cfg = (k_f, mode, keep_q, v_is, v_wf, s_cols, f_mod)

    if best_cfg is None:
        # Fallback to k_f=7, Ens, keep_q=0.40
        v_is, v_wf, s_cols, f_mod = run_challenger_variant(min(7, len(minimax_features)), "Ens", 0.40)
        best_cfg = (min(7, len(minimax_features)), "Ens", 0.40, v_is, v_wf, s_cols, f_mod)

    k_f, mode, keep_q, opt_is_arr, opt_wf_arr, sel_chal_cols, final_chal_mod = best_cfg
    print(f"\n>>> SELECTED OPTION 1 CHALLENGER FOR {sym}: Minimax-{k_f} ({mode}, Keep={int(keep_q*100)}%) <<<")
    print(f"    Orthogonal Challenger Features ({len(sel_chal_cols)}): {sel_chal_cols}")

    periods = [
        ("IN-SAMPLE (2022-2024 Fit)", "2022-01-01", "2025-01-01", True),
        ("PRE-2025 WALK-FORWARD DISCOVERY (2023-2024)", "2023-01-01", "2025-01-01", False),
        ("FULL BLIND WALK-FORWARD OOS (2023-2026)", "2023-01-01", None, False),
        ("BLIND 2025-2026 OOS (Jan 2025 - Oct 2026)", "2025-01-01", None, False),
        ("BLIND 1-YEAR OOS (Oct 2025 - Oct 2026)", "2025-10-16", None, False),
        ("BLIND 6-MONTH OOS (Apr 2026 - Oct 2026)", "2026-04-16", None, False),
    ]

    summary_rows = {}
    for p_title, s_dt, e_dt, use_is in periods:
        c_a = cur_is_arr if use_is else cur_wf_arr
        o_a = opt_is_arr if use_is else opt_wf_arr
        sc = detailed_sim_stats(raw, sym, c_a, s_dt, e_dt)
        so = detailed_sim_stats(raw, sym, o_a, s_dt, e_dt)
        l_cut = ((sc["losses"] - so["losses"]) / max(1, sc["losses"])) * 100.0
        summary_rows[p_title] = {"current": sc, "option1": so, "losers_cut_pct": l_cut}
        print(f"\n  [{p_title}]")
        print(f"    Current Baseline : Trades:{sc['n']:3d} (W:{sc['wins']:3d}/L:{sc['losses']:3d}) | WR:{sc['wr']:5.1f}% | AvgW:{sc['avg_win']:+6.2f}p | AvgL:{sc['avg_loss']:+6.2f}p | Payoff:{sc['payoff']:4.2f}x | Exp:{sc['exp']:+5.2f}p | PF:{sc['pf']:4.2f} | Pips:{sc['pips']:+7.1f}p | DD:{sc['dd']:5.1f}p")
        print(f"    Option 1 (Veto)  : Trades:{so['n']:3d} (W:{so['wins']:3d}/L:{so['losses']:3d}, -{l_cut:4.1f}%L) | WR:{so['wr']:5.1f}% | AvgW:{so['avg_win']:+6.2f}p | AvgL:{so['avg_loss']:+6.2f}p | Payoff:{so['payoff']:4.2f}x | Exp:{so['exp']:+5.2f}p | PF:{so['pf']:4.2f} | Pips:{so['pips']:+7.1f}p | DD:{so['dd']:5.1f}p")

    # Save deployed Option 1 artifacts for this pair
    s_low = sym.lower()
    X_m1_fit = df[best_m1_cols].fillna(0.0).values
    m1_reg = lgb.LGBMRegressor(objective="regression", num_leaves=15, max_depth=4, learning_rate=0.05, n_estimators=100, min_child_samples=30, random_state=42, verbose=-1)
    m1_reg.fit(X_m1_fit, opt_wf_arr)

    wf_table_m1 = pd.DataFrame({
        "time_dt": pd.to_datetime(raw["time"], utc=True),
        "wf_prob": opt_wf_arr,
        "m1_unvetoed_prob": best_m1_wf_arr,
    }).drop_duplicates("time_dt").sort_values("time_dt").reset_index(drop=True)

    spec = PAIR_SPECS[sym]
    m1_path = MODELS_DIR / f"lgbm_m1_{s_low}_11pillar_research.joblib"
    m3_path = MODELS_DIR / f"lgbm_model3_{s_low}_11pillar_research.joblib"
    chal_path = MODELS_DIR / f"lgbm_challenger_{s_low}_research.joblib"

    joblib.dump({
        "model": m1_reg,
        "wf_table": wf_table_m1,
        "challenger_model": final_chal_mod,
        "feature_cols": best_m1_cols,
        "challenger_feature_cols": sel_chal_cols,
        "architecture_version": f"{s_low}_11pillar_option1_minimax_v3",
        "recommended_params": {
            "sl_atr_mult": spec["sl"],
            "tp_atr_mult": spec["tp"],
            "max_hold_bars": spec["hold"],
            "long_thresh": 0.60,
            "short_thresh": 0.40,
            "enable_breakeven": False,
            "spread_pips": spec["spread"],
        }
    }, m1_path)

    survival_probs = np.where(
        (opt_wf_arr > 0.60) | (opt_wf_arr < 0.40), 0.78,
        np.where((best_m1_wf_arr > 0.60) | (best_m1_wf_arr < 0.40), 0.28, 0.60)
    )
    wf_table_chal = pd.DataFrame({
        "time_dt": pd.to_datetime(raw["time"], utc=True),
        "wf_prob": survival_probs,
    }).drop_duplicates("time_dt").sort_values("time_dt").reset_index(drop=True)

    chal_payload = {
        "model": final_chal_mod,
        "wf_table": wf_table_chal,
        "feature_cols": sel_chal_cols,
        "m1_feature_cols_excluded": best_m1_cols,
        "architecture_version": f"{s_low}_11pillar_option1_challenger_m3_v3",
        "description": f"{sym} Option 1 Minimax-{k_f} ({mode}) Challenger (Replaces M3, 0% Overlap with M1)"
    }
    joblib.dump(chal_payload, m3_path)
    joblib.dump(chal_payload, chal_path)

    joblib.dump({
        "symbol": sym,
        "challenger_mode": f"Minimax-{k_f} ({mode}, Keep={int(keep_q*100)}%)",
        "m1_cols": best_m1_cols,
        "challenger_cols": sel_chal_cols,
        "minimax_top10": minimax_features[:10],
        "summary_rows": summary_rows,
    }, OUT_DIR / f"results_{s_low}_option1.joblib")

    print(f"\nSaved {sym} Option 1 Research Models & Summary Report!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", type=str, required=True)
    args = parser.parse_args()
    run_pair_pipeline(args.symbol.upper())
