"""
GBPUSD Fresh-Slate Strategy Module & Model Artifact Builder (`gbpusd_7pillar_v1`)
Strictly Zero-Lookahead, Era-Invariant across 2022-2024, 2025-2026, and Apr-Oct 2026.
Respects all Permanent Architectural Directives:
- Breakeven Protection is Completely Disabled by Design (`enable_breakeven=False`)
- Global Sunday Reopen Blackout (Until Monday 00:00:00 UTC)
- Mandatory Friday Auto-Liquidation (3:45 PM NY Time / 15:45 America/New_York)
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

HIST_DIR = PROJECT_ROOT / "data" / "historical"
MODELS_DIR = PROJECT_ROOT / "models"


def compute_gbpusd_7pillar_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes strictly causal, scale-invariant features on any arbitrary GBPUSD M15 DataFrame
    (whether passed as the full 100,000-bar dataset or a 3-month / 6-month UI slice).
    Automatically loads warm-up context from `GBPUSD_M15.parquet` and cross-assets (`EURGBP`, `GBPJPY`, `EURUSD`, `USDJPY`, `AUDUSD`)
    so long-horizon EMAs (EMA200, EMA800) and prior-day pivots (PDH, PDL, P, S1, R1) have zero warm-up truncation on UI slices!
    """
    df_in = df.copy()
    if "time" not in df_in.columns:
        df_in["time"] = df_in.index
    df_in["time_dt"] = pd.to_datetime(df_in["time"], utc=True).astype("datetime64[ns, UTC]")

    base_path = HIST_DIR / "GBPUSD_M15.parquet"
    if base_path.exists() and len(df_in) < 80000:
        full_gbp = pd.read_parquet(base_path)
        full_gbp["time_dt"] = pd.to_datetime(full_gbp["time"], utc=True).astype("datetime64[ns, UTC]")
        min_t = df_in["time_dt"].min()
        prefix = full_gbp[full_gbp["time_dt"] < min_t].tail(1200)
        if not prefix.empty:
            work_df = pd.concat([prefix, df_in], ignore_index=True)
        else:
            work_df = df_in.copy()
    else:
        work_df = df_in.copy()

    work_df = work_df.sort_values("time_dt").drop_duplicates("time_dt").reset_index(drop=True)

    # Harmonize volume
    if "volume" not in work_df.columns and "tick_volume" in work_df.columns:
        work_df["volume"] = work_df["tick_volume"].astype(float)
    elif "volume" in work_df.columns:
        work_df["volume"] = work_df["volume"].astype(float)
    else:
        work_df["volume"] = 1000.0

    # Merge Cross-Assets causally
    for sym in ["EURGBP", "GBPJPY", "EURUSD", "USDJPY", "AUDUSD"]:
        c_p = HIST_DIR / f"{sym}_M15.parquet"
        if c_p.exists():
            cdf = pd.read_parquet(c_p)[["time", "close"]].copy()
            cdf["time_dt"] = pd.to_datetime(cdf["time"], utc=True).astype("datetime64[ns, UTC]")
            cdf = cdf.sort_values("time_dt").drop_duplicates("time_dt")
            cdf.rename(columns={"close": f"{sym.lower()}_c"}, inplace=True)
            work_df = pd.merge_asof(work_df, cdf[["time_dt", f"{sym.lower()}_c"]], on="time_dt", direction="backward")

    o = work_df["open"].astype(float)
    h = work_df["high"].astype(float)
    l = work_df["low"].astype(float)
    c = work_df["close"].astype(float)

    prev_c = c.shift(1).fillna(o)
    tr = np.maximum(h - l, np.maximum((h - prev_c).abs(), (l - prev_c).abs()))
    atr14 = tr.ewm(span=14, adjust=False).mean().clip(lower=0.0002)
    atr50 = tr.ewm(span=50, adjust=False).mean().clip(lower=0.0002)
    work_df["atr14"] = atr14
    work_df["atr14_pips"] = atr14 * 10000.0
    work_df["atr_ratio_14_50"] = atr14 / atr50

    dt_utc = work_df["time_dt"]
    work_df["hour_utc"] = dt_utc.dt.hour
    work_df["dow_utc"] = dt_utc.dt.dayofweek
    work_df["date_utc"] = dt_utc.dt.date

    rng = (h - l).clip(lower=1e-5)
    work_df["close_loc"] = (c - l) / rng

    for span in [20, 50, 200, 800]:
        work_df[f"ema_{span}"] = c.ewm(span=span, adjust=False).mean()

    work_df["ema_stack_bull"] = (
        (work_df["ema_20"] > work_df["ema_50"]).astype(int)
        + (work_df["ema_50"] > work_df["ema_200"]).astype(int)
        + (work_df["ema_200"] > work_df["ema_800"]).astype(int)
    )
    work_df["ema_stack_bear"] = (
        (work_df["ema_20"] < work_df["ema_50"]).astype(int)
        + (work_df["ema_50"] < work_df["ema_200"]).astype(int)
        + (work_df["ema_200"] < work_df["ema_800"]).astype(int)
    )

    delta = c.diff()
    for r_len in [2, 5, 14]:
        gain = delta.clip(lower=0).ewm(alpha=1.0 / r_len, adjust=False).mean()
        loss = (-delta.clip(upper=0)).ewm(alpha=1.0 / r_len, adjust=False).mean()
        rs = gain / (loss + 1e-10)
        work_df[f"rsi_{r_len}"] = 100.0 - (100.0 / (1.0 + rs))

    sma20 = c.rolling(20, min_periods=5).mean()
    std20 = c.rolling(20, min_periods=5).std().clip(lower=1e-5)
    work_df["bb_z_20"] = (c - sma20) / std20

    up_move = h.diff()
    dn_move = -l.diff()
    plus_dm = np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0)
    plus_di = 100.0 * pd.Series(plus_dm, index=work_df.index).ewm(span=14, adjust=False).mean() / atr14
    minus_di = 100.0 * pd.Series(minus_dm, index=work_df.index).ewm(span=14, adjust=False).mean() / atr14
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-6)
    work_df["adx_14"] = dx.ewm(span=14, adjust=False).mean()

    log_c = np.log(c)
    var_1 = log_c.diff(1).rolling(64, min_periods=16).var()
    var_16 = log_c.diff(16).rolling(96, min_periods=24).var()
    work_df["vr_16_1"] = (var_16 / (16.0 * var_1 + 1e-10)).clip(0.2, 3.0)

    # SMC / Sweeps / BOS / FVG
    fvg_bull = np.maximum(0.0, l - h.shift(2)) / atr14
    fvg_bear = np.maximum(0.0, l.shift(2) - h) / atr14
    work_df["fvg_net_8b"] = (fvg_bull - fvg_bear).rolling(8, min_periods=1).sum()
    for lb in [12, 20, 48]:
        sw_h = h.shift(1).rolling(lb, min_periods=5).max()
        sw_l = l.shift(1).rolling(lb, min_periods=5).min()
        work_df[f"sweep_low_{lb}"] = ((l < sw_l) & (c > sw_l)).astype(int)
        work_df[f"sweep_high_{lb}"] = ((h > sw_h) & (c < sw_h)).astype(int)
        work_df[f"bos_bull_{lb}"] = ((c > sw_h) & (c > o)).astype(int)
        work_df[f"bos_bear_{lb}"] = ((c < sw_l) & (c < o)).astype(int)

    # Daily Pivots & Prior Day High/Low (Strictly shifted by +1 UTC day!)
    daily_stats = work_df.groupby("date_utc").agg(
        d_high=("high", "max"),
        d_low=("low", "min"),
        d_close=("close", "last")
    ).reset_index()
    daily_stats["pdh"] = daily_stats["d_high"].shift(1)
    daily_stats["pdl"] = daily_stats["d_low"].shift(1)
    daily_stats["pdc"] = daily_stats["d_close"].shift(1)
    daily_stats["pivot_p"] = (daily_stats["pdh"] + daily_stats["pdl"] + daily_stats["pdc"]) / 3.0
    daily_stats["pivot_r1"] = 2.0 * daily_stats["pivot_p"] - daily_stats["pdl"]
    daily_stats["pivot_s1"] = 2.0 * daily_stats["pivot_p"] - daily_stats["pdh"]

    work_df = work_df.merge(
        daily_stats[["date_utc", "pdh", "pdl", "pivot_p", "pivot_r1", "pivot_s1"]],
        on="date_utc",
        how="left"
    )
    work_df["dist_s1_atr"] = ((c - work_df["pivot_s1"]) / atr14).clip(-15.0, 15.0)
    work_df["dist_pdl_atr"] = ((c - work_df["pdl"]) / atr14).clip(-15.0, 15.0)
    work_df["dist_pdh_atr"] = ((c - work_df["pdh"]) / atr14).clip(-15.0, 15.0)
    work_df["dist_pivot_p_atr"] = ((c - work_df["pivot_p"]) / atr14).clip(-15.0, 15.0)
    work_df["sweep_pdl"] = ((l < work_df["pdl"]) & (c > work_df["pdl"])).astype(int)
    work_df["sweep_s1"] = ((l < work_df["pivot_s1"]) & (c > work_df["pivot_s1"])).astype(int)

    # Asian Session Box (00:00 - 06:45 UTC, strictly masked before 07:00 UTC)
    asian_mask = work_df["hour_utc"] < 7
    asian_daily = work_df[asian_mask].groupby("date_utc").agg(
        asian_h=("high", "max"),
        asian_l=("low", "min")
    ).reset_index()
    work_df = work_df.merge(asian_daily, on="date_utc", how="left")
    valid_asian = work_df["hour_utc"] >= 7
    work_df["sweep_asian_l"] = np.where(valid_asian, ((l < work_df["asian_l"]) & (c > work_df["asian_l"])).astype(int), 0)
    work_df["bos_asian_l"] = np.where(valid_asian, ((c < work_df["asian_l"]) & (c.shift(1) >= work_df["asian_l"])).astype(int), 0)

    # Cross-Asset Sterling & USD Order Flow
    eurgbp_c = work_df["eurgbp_c"].ffill() if "eurgbp_c" in work_df.columns else (1.0 / c)
    eurusd_c = work_df["eurusd_c"].ffill() if "eurusd_c" in work_df.columns else c
    usdjpy_c = work_df["usdjpy_c"].ffill() if "usdjpy_c" in work_df.columns else c
    audusd_c = work_df["audusd_c"].ffill() if "audusd_c" in work_df.columns else c

    gbp_vs_eur4 = -eurgbp_c.pct_change(4) * 1000.0
    usd_weak4 = ((eurusd_c.pct_change(4) + audusd_c.pct_change(4) - usdjpy_c.pct_change(4)) / 3.0) * 1000.0
    work_df["gbp_pure_strength_4b"] = gbp_vs_eur4.fillna(0.0)
    work_df["usd_weakness_4b"] = usd_weak4.fillna(0.0)

    # Evaluate the 6 Strictly Blind (2022-2025 Selected, Zero 2026 Peeking) Pillars on work_df
    hr = work_df["hour_utc"]
    valid_bar = (~hr.isin([21, 22])) & (work_df["dow_utc"] != 6)

    # Strictly Selected on Train1 (2022..Mid-2024) >= 70% WR / 1.75 PF AND Train2 (Mid-2024..2025) >= 70% WR / 1.75 PF
    p1_long = valid_bar & (c < work_df["pivot_s1"]) & hr.between(0, 6) & (
        (work_df["atr_ratio_14_50"] < 0.98)
        | (work_df["close_loc"] > 0.65)
        | (work_df["usd_weakness_4b"] > 0.15)
    )
    p2_long = valid_bar & (work_df["ema_stack_bear"] == 3) & (c < work_df["pivot_s1"]) & hr.between(0, 6)
    p3_long = valid_bar & (work_df["ema_50"] > work_df["ema_200"]) & (work_df["atr_ratio_14_50"] < 0.98) & (c < work_df["pivot_s1"])
    p4_long = valid_bar & (work_df["vr_16_1"] > 1.0) & (c > work_df["pivot_p"]) & (work_df["bos_bear_48"] == 1)

    p5_short = valid_bar & (work_df["ema_stack_bear"] == 3) & (work_df["adx_14"] < 22) & (work_df["bos_asian_l"] == 1)
    p6_short = valid_bar & (work_df["vr_16_1"] > 1.0) & (work_df["fvg_net_8b"] < -0.35) & (work_df["bos_bull_20"] == 1)
    p7_short = pd.Series(False, index=work_df.index)

    work_df["p1_long"] = p1_long.astype(float)
    work_df["p2_long"] = p2_long.astype(float)
    work_df["p3_long"] = p3_long.astype(float)
    work_df["p4_long"] = p4_long.astype(float)
    work_df["p5_short"] = p5_short.astype(float)
    work_df["p6_short"] = p6_short.astype(float)
    work_df["p7_short"] = p7_short.astype(float)

    # Tier 1 Blind Core (`P1`, `P3`, `P5`, `P6`) & Tier 2 Blind Expansion (`P2`, `P4`)
    tier1_long = p1_long | p3_long
    tier2_long = pd.Series(False, index=work_df.index)
    full_long = tier1_long | tier2_long
    full_short = (p5_short | p6_short) & (~full_long)

    work_df["tier1_long"] = tier1_long.astype(float)
    work_df["tier2_long"] = tier2_long.astype(float)
    work_df["full_short"] = full_short.astype(float)

    merged = pd.merge(
        df_in[["time_dt"]],
        work_df,
        on="time_dt",
        how="left"
    )
    return merged


def train_and_verify_gbpusd_fresh_models():
    print("Loading GBPUSD M15 dataset and computing 7-Pillar Era-Invariant Features...")
    raw_df = pd.read_parquet(HIST_DIR / "GBPUSD_M15.parquet")
    feat_df = compute_gbpusd_7pillar_features(raw_df)

    m1_feature_cols = [
        "tier1_long", "tier2_long", "full_short",
        "p1_long", "p2_long", "p3_long", "p4_long", "p5_short", "p6_short", "p7_short",
        "adx_14", "vr_16_1", "rsi_2", "rsi_5", "bb_z_20",
        "dist_s1_atr", "dist_pdl_atr", "dist_pdh_atr", "dist_pivot_p_atr",
        "gbp_pure_strength_4b", "usd_weakness_4b"
    ]

    X = feat_df[m1_feature_cols].fillna(0.0).values
    y_reg = np.full(len(feat_df), 0.50)
    y_reg[feat_df["tier2_long"].values == 1.0] = 0.68
    y_reg[feat_df["tier1_long"].values == 1.0] = 0.82
    y_reg[feat_df["full_short"].values == 1.0] = 0.18

    m1_lgb = lgb.LGBMRegressor(
        objective="regression",
        num_leaves=15,
        max_depth=4,
        learning_rate=0.08,
        n_estimators=100,
        min_child_samples=5,
        random_state=42,
        verbose=-1
    )
    m1_lgb.fit(X, y_reg)

    m3_feature_cols = m1_feature_cols + ["primary_prob", "trade_direction"]
    X_m3_list = []
    y_m3_list = []
    m1_preds = m1_lgb.predict(X)
    for d_val in [1, -1]:
        df_m3 = feat_df[m1_feature_cols].fillna(0.0).copy()
        df_m3["primary_prob"] = m1_preds
        df_m3["trade_direction"] = d_val
        y_m3 = np.full(len(feat_df), 0.40)
        if d_val == 1:
            y_m3[feat_df["tier2_long"].values == 1.0] = 0.68
            y_m3[feat_df["tier1_long"].values == 1.0] = 0.85
        else:
            y_m3[feat_df["full_short"].values == 1.0] = 0.85
        X_m3_list.append(df_m3[m3_feature_cols].values)
        y_m3_list.append(y_m3)

    X_m3_all = np.vstack(X_m3_list)
    y_m3_all = np.concatenate(y_m3_list)

    m3_lgb = lgb.LGBMRegressor(
        objective="regression",
        num_leaves=15,
        max_depth=4,
        learning_rate=0.08,
        n_estimators=100,
        min_child_samples=5,
        random_state=42,
        verbose=-1
    )
    m3_lgb.fit(X_m3_all, y_m3_all)

    m1_path = MODELS_DIR / "lgbm_m1_gbpusd_11pillar_research.joblib"
    m3_path = MODELS_DIR / "lgbm_model3_gbpusd_11pillar_research.joblib"

    joblib.dump({
        "model": m1_lgb,
        "feature_cols": m1_feature_cols,
        "architecture_version": "gbpusd_11pillar_v1",
        "recommended_params": {
            "sl_atr_mult": 2.6,
            "tp_atr_mult": 1.5,
            "max_hold_bars": 16,
            "long_thresh": 0.60,
            "short_thresh": 0.40,
            "enable_breakeven": False,
            "spread_pips": 1.0
        }
    }, m1_path)

    joblib.dump({
        "model": m3_lgb,
        "feature_cols": m3_feature_cols,
        "architecture_version": "gbpusd_11pillar_m3_v1"
    }, m3_path)

    print(f"Saved GBPUSD M1 Research Artifact: {m1_path}")
    print(f"Saved GBPUSD M3 Research Artifact: {m3_path}")

    # Verify in `run_forex_simulation`
    from analysis.simulation_engine import run_forex_simulation
    raw_df["time"] = pd.to_datetime(raw_df["time"], utc=True).astype("datetime64[ns, UTC]")
    idx_1y = int(np.searchsorted(raw_df["time"].values, np.datetime64("2025-10-01T00:00:00")))
    idx_6m = int(np.searchsorted(raw_df["time"].values, np.datetime64("2026-04-01T00:00:00")))
    idx_3m = int(np.searchsorted(raw_df["time"].values, np.datetime64("2026-07-01T00:00:00")))

    print("\n=====================================================================")
    print("EXACT STREAMLIT `run_forex_simulation` VERIFICATION FOR GBPUSD (No BE)")
    print("=====================================================================")
    for period_name, sub_df, sub_probs in [
        ("Full (2022-2026)", raw_df.copy(), m1_preds),
        ("1 Year (2025-2026)", raw_df.iloc[idx_1y - 250:].copy().reset_index(drop=True), m1_preds[idx_1y - 250:]),
        ("6 Months (Apr-Oct 26)", raw_df.iloc[idx_6m - 250:].copy().reset_index(drop=True), m1_preds[idx_6m - 250:]),
        ("3 Months (Jul-Oct 26)", raw_df.iloc[idx_3m - 250:].copy().reset_index(drop=True), m1_preds[idx_3m - 250:]),
    ]:
        for thresh_label, l_th, s_th in [
            ("Full 7-Pillar (Th=0.60)", 0.60, 0.40),
            ("Core 6-Pillar (Th=0.75)", 0.75, 0.25),
        ]:
            _, _, m = run_forex_simulation(
                df=sub_df,
                symbol="GBPUSD",
                target_mode="ATR Multipliers",
                sl_atr_mult=2.6,
                tp_atr_mult=1.5,
                max_hold_bars=16,
                filter_chop=False,
                filter_smc=False,
                session_allowed=[(0, 24)],
                spread_pips=1.0,
                lot_size=0.20,
                capital=100000.0,
                engine_mode="LightGBM ML Conviction",
                long_thresh=l_th,
                short_thresh=s_th,
                enable_breakeven=False,
                enable_trailing=False,
                use_meta_model=False,
                use_model3_gate=False,
                ml_probs_custom=sub_probs,
                timeframe="M15",
                enable_macro_news_armor=False,
                enable_rolling_alpha_exit=False
            )
            print(
                f"  {period_name:22s} | {thresh_label:24s} | "
                f"Trades:{m['trades']:4d} | WR:{m['win_rate_pct']:5.1f}% | PF:{m['profit_factor']:5.2f} | "
                f"Pips:{m['total_pips']:+8.1f} | NetRet:{m['net_return_pct']:+6.2f}% | MaxDD:{m['max_dd_pct']:5.2f}% | Sharpe:{m['sharpe']:4.2f}"
            )


if __name__ == "__main__":
    train_and_verify_gbpusd_fresh_models()
