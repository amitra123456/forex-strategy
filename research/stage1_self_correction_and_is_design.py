r"""
Stage 1 — Skeptical Quant Audit:
1. Self-Correction on GBPUSD M15 (retraining strictly < 2024-01-01 with 24-bar purge, testing on 2024-2026
   with bar-open execution and 1x/2x/3x spread to quantify earlier in-sample leakage).
2. First-Principles Strategy Design Tournament STRICTLY on 2014-01-01 -> 2022-12-31 (9.0 Years).
   2023-2026 is NOT loaded or touched in Stage 1, guaranteeing 2023-2026 remains 100% untouched OOS for Stage 2.
"""

import sys
import gc
from pathlib import Path
from zoneinfo import ZoneInfo

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

NY_TZ = ZoneInfo("America/New_York")

UNIVERSE = {
    "EURUSD": {"file": "data/processed/eurusd_12y_mtf_features.parquet", "pip": 10000.0, "cost_1x": 0.8,  "base": "EUR", "quote": "USD"},
    "GBPUSD": {"file": "data/processed/gbpusd_mtf_features_12y.parquet", "pip": 10000.0, "cost_1x": 1.2,  "base": "GBP", "quote": "USD"},
    "USDJPY": {"file": "data/processed/usdjpy_12y_mtf_features.parquet", "pip": 100.0,   "cost_1x": 1.0,  "base": "USD", "quote": "JPY"},
    "EURJPY": {"file": "data/processed/eurjpy_mtf_features_12y.parquet", "pip": 100.0,   "cost_1x": 1.5,  "base": "EUR", "quote": "JPY"},
    "GBPJPY": {"file": "data/processed/gbpjpy_mtf_features_12y.parquet", "pip": 100.0,   "cost_1x": 2.0,  "base": "GBP", "quote": "JPY"},
    "AUDUSD": {"file": "data/processed/audusd_mtf_features_12y.parquet", "pip": 10000.0, "cost_1x": 1.0,  "base": "AUD", "quote": "USD"},
    "USDCAD": {"file": "data/processed/usdcad_mtf_features_12y.parquet", "pip": 10000.0, "cost_1x": 1.2,  "base": "USD", "quote": "CAD"},
    "XAUUSD": {"file": "data/processed/xauusd_mtf_features_12y.parquet", "pip": 1.0,     "cost_1x": 0.45, "base": "XAU", "quote": "USD"},
}


def run_gbpusd_self_correction():
    print("=" * 95)
    print("PART A: SELF-CORRECTION OF EARLIER GBPUSD M15 AUDIT (Purging 2024-2026 Training Leakage)")
    print("=" * 95)
    from models.train_pair_ecosystem import build_primary_features, compute_sample_weights
    from research.alpha_lab_causal_m1_m3_walkforward import build_triple_barrier_labels
    from research.causal_feature_pipeline import extract_causal_m3_features, ORTHOGONAL_M3_COLS
    from research.eurjpy_microstructure_vwap_tpo_lab import (
        add_vwap_features, add_delta_profile_features, add_tpo_market_profile_features
    )
    from research.quant_auditor_framework import run_audited_backtest

    df = pd.read_parquet(PROJECT_ROOT / "data/processed/gbpusd_mtf_features_12y.parquet")
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time").reset_index(drop=True)

    feat_m1, m1_cols = build_primary_features(df, "GBPUSD")
    train_mask = df["time"] < pd.Timestamp("2024-01-01", tz="UTC")
    valid_end = int(np.where(train_mask)[0][-1]) - 24  # 24-bar purge before 2024-01-01

    c = df["close"].values
    y_m1 = np.zeros(len(c), dtype=np.int32)
    y_m1[:-8] = (c[8:] > c[:-8]).astype(np.int32)
    w_m1 = compute_sample_weights(df["time"].iloc[:valid_end], 180.0)

    clf_m1 = lgb.LGBMClassifier(
        n_estimators=220, max_depth=5, num_leaves=22, learning_rate=0.03,
        subsample=0.80, colsample_bytree=0.80, min_child_samples=80,
        reg_alpha=1.0, reg_lambda=2.5, random_state=42, n_jobs=-1, verbose=-1
    )
    clf_m1.fit(feat_m1.iloc[300:valid_end][m1_cols], y_m1[300:valid_end], sample_weight=w_m1[300:])
    p_m1_all = clf_m1.predict_proba(feat_m1[m1_cols])[:, 1]

    tr_s = np.maximum(df["high"] - df["low"], np.maximum((df["high"] - df["close"].shift(1)).abs(), (df["low"] - df["close"].shift(1)).abs()))
    df["atr14"] = tr_s.rolling(14).mean().bfill()
    t_idx, t_lbl, t_dir = build_triple_barrier_labels(
        df.iloc[:valid_end], "GBPUSD", p_m1_all[:valid_end],
        long_thr=0.52, short_thr=0.48, sl_atr_mult=1.25, tp_atr_mult=2.25, max_hold=16
    )
    m3_long_tr = extract_causal_m3_features(df.iloc[:valid_end].reset_index(drop=True), "GBPUSD", p_m1_all[:valid_end], direction=1)
    m3_short_tr = extract_causal_m3_features(df.iloc[:valid_end].reset_index(drop=True), "GBPUSD", p_m1_all[:valid_end], direction=-1)
    m3_cols = list(ORTHOGONAL_M3_COLS)
    X_m3 = np.where((t_dir == 1)[:, None], m3_long_tr[m3_cols].values[t_idx], m3_short_tr[m3_cols].values[t_idx])
    clf_m3 = lgb.LGBMClassifier(
        n_estimators=160, max_depth=4, num_leaves=15, learning_rate=0.03,
        subsample=0.80, colsample_bytree=0.80, min_child_samples=60,
        reg_alpha=1.2, reg_lambda=3.0, random_state=42, n_jobs=-1, verbose=-1
    )
    clf_m3.fit(pd.DataFrame(X_m3, columns=m3_cols), t_lbl, sample_weight=w_m1[t_idx])

    # Compute OOS features strictly causally from 2023-10-01 buffer
    buf_mask = df["time"] >= pd.Timestamp("2023-10-01", tz="UTC")
    df_buf = df.loc[buf_mask].copy().reset_index(drop=True)
    p1_buf = p_m1_all[buf_mask]
    m3_l_buf = extract_causal_m3_features(df_buf, "GBPUSD", p1_buf, direction=1)
    m3_s_buf = extract_causal_m3_features(df_buf, "GBPUSD", p1_buf, direction=-1)
    p3b_buf = clf_m3.predict_proba(m3_l_buf[m3_cols])[:, 1]
    p3s_buf = clf_m3.predict_proba(m3_s_buf[m3_cols])[:, 1]

    df_buf = add_vwap_features(df_buf)
    df_buf = add_delta_profile_features(df_buf)
    df_buf = add_tpo_market_profile_features(df_buf)

    oos_sub = (df_buf["time"] >= pd.Timestamp("2024-01-01", tz="UTC")).values
    df_oos = df_buf.loc[oos_sub].reset_index(drop=True)
    p1_oos = p1_buf[oos_sub]
    p3b_oos = p3b_buf[oos_sub]
    p3s_oos = p3s_buf[oos_sub]
    ph1_oos = np.where(df_oos["close"].values >= df_oos["ema_50"].values, 0.55, 0.45)

    for mult in [1.0, 2.0, 3.0]:
        sp = 1.0 * mult
        r = run_audited_backtest(df_oos, p1_oos, p3b_oos, p3s_oos, ph1_oos, spread_pips=sp, sl_mult=1.2, tp_mult=1.8, pip_mult=10000.0)
        print(
            f"Purged OOS GBPUSD ({mult:.0f}x Spread = {sp:.1f}p) | Tr: {r['trades']:4d} | WR: {r['win_rate']:5.1f}% | "
            f"PF: {r['profit_factor']:4.2f} | Net: {r['net_pips']:+8.1f}p | MaxDD: {r['max_dd']:6.1f}p | Avg: {r['avg_trade']:+5.2f}p"
        )

    del df, feat_m1, m3_long_tr, m3_short_tr, df_buf, df_oos
    gc.collect()


def load_clean_h1_panel(end_exclusive_utc: str = "2023-01-01"):
    """
    Loads ONLY raw M15 OHLCV before end_exclusive_utc and resamples causally to H1 bars.
    Each H1 row has `time` = bar OPEN time (UTC), so bar closes at `time + 1h`, and any signal
    computed from bar i's close executes at bar i+1's OPEN (`open[i+1]`).
    Also tags exact DST-aware Friday 15:45 America/New_York liquidation on the M15 bar inside that hour!
    """
    cutoff = pd.Timestamp(end_exclusive_utc, tz="UTC")
    panel = {}
    for sym, meta in UNIVERSE.items():
        tbl = pq.read_table(
            PROJECT_ROOT / meta["file"],
            columns=["time", "open", "high", "low", "close", "volume"],
            filters=[("time", "<", cutoff)]
        )
        m15 = tbl.to_pandas()
        del tbl
        m15["time"] = pd.to_datetime(m15["time"], utc=True)
        m15 = m15.sort_values("time").drop_duplicates("time").reset_index(drop=True)

        # Convert timestamps to NY local time to enforce exact Friday 15:45 NY flat rule & Sunday blackout
        ny_times = m15["time"].dt.tz_convert(NY_TZ)
        ny_wd = ny_times.dt.weekday
        ny_hr = ny_times.dt.hour
        ny_mn = ny_times.dt.minute

        # Drop any bars after Friday 15:45 NY or on Saturday, or Sunday before Monday 00:00 UTC
        utc_wd = m15["time"].dt.weekday
        is_sun_utc = (utc_wd == 6)
        is_sat_utc = (utc_wd == 5)
        is_after_fri_liq = (ny_wd == 4) & ((ny_hr > 15) | ((ny_hr == 15) & (ny_mn >= 45)))
        is_fri_liq_bar = (ny_wd == 4) & (ny_hr == 15) & (ny_mn == 30)  # closes at 15:45 NY!

        m15["fri_liq_price"] = np.where(is_fri_liq_bar, m15["close"], np.nan)
        valid_m15 = m15[~(is_sun_utc | is_sat_utc | is_after_fri_liq)].copy()

        # Resample to H1 (bar open time in UTC)
        valid_m15["h1_open_time"] = valid_m15["time"].dt.floor("1h")
        # Order delta proxy at M15 level aggregated to H1
        rng = (valid_m15["high"] - valid_m15["low"]).replace(0, np.nan)
        clv = (((valid_m15["close"] - valid_m15["low"]) - (valid_m15["high"] - valid_m15["close"])) / rng).fillna(0.0)
        valid_m15["vol_clean"] = valid_m15["volume"].clip(lower=1.0)
        valid_m15["vdelta"] = clv * valid_m15["vol_clean"]

        h1 = valid_m15.groupby("h1_open_time", as_index=False).agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("vol_clean", "sum"),
            vdelta=("vdelta", "sum"),
            fri_close=("fri_liq_price", "last"),
        ).rename(columns={"h1_open_time": "time"})

        ny_h1 = h1["time"].dt.tz_convert(NY_TZ)
        h1["is_friday_exit_bar"] = (ny_h1.dt.weekday == 4) & (ny_h1.dt.hour == 15)
        h1["utc_hour"] = h1["time"].dt.hour
        h1["utc_weekday"] = h1["time"].dt.weekday

        # Strictly causal past-only features computed up to bar i close:
        c = h1["close"]
        h = h1["high"]
        l = h1["low"]
        prev_c = c.shift(1)
        tr = np.maximum(h - l, np.maximum((h - prev_c).abs(), (l - prev_c).abs()))
        h1["atr20"] = tr.rolling(20, min_periods=20).mean()
        h1["atr120"] = tr.rolling(120, min_periods=120).mean()
        h1["vol_ratio"] = h1["atr20"] / (h1["atr120"] + 1e-12)

        # Multi-horizon trend (24h = 1d, 120h = 5d, 480h = 20d, 1440h = 60d, 4800h = 200d)
        h1["ret_24h"] = np.log(c / c.shift(24))
        h1["ret_120h"] = np.log(c / c.shift(120))
        h1["ret_480h"] = np.log(c / c.shift(480))
        h1["ret_1440h"] = np.log(c / c.shift(1440))
        h1["sma_200d"] = c.rolling(4800, min_periods=2400).mean()
        h1["ema_120h"] = c.ewm(span=120, adjust=False).mean()
        h1["ema_480h"] = c.ewm(span=480, adjust=False).mean()

        # Volatility-normalized momentum scores (past-only)
        hourly_vol = np.log(c / c.shift(1)).rolling(120, min_periods=60).std()
        h1["mom_5d_z"] = h1["ret_120h"] / (hourly_vol * np.sqrt(120.0) + 1e-9)
        h1["mom_20d_z"] = h1["ret_480h"] / (hourly_vol * np.sqrt(480.0) + 1e-9)
        h1["mom_60d_z"] = h1["ret_1440h"] / (hourly_vol * np.sqrt(1440.0) + 1e-9)

        # Donchian prior N-hour channels (shifted by 1 so bar i compares close[i] against high[i-N:i-1])
        h1["donch_hi_20"] = h.shift(1).rolling(20, min_periods=20).max()
        h1["donch_lo_20"] = l.shift(1).rolling(20, min_periods=20).min()
        h1["donch_hi_40"] = h.shift(1).rolling(40, min_periods=40).max()
        h1["donch_lo_40"] = l.shift(1).rolling(40, min_periods=40).min()

        # Asian session range (00:00-06:59 UTC today, available at 07:00+ UTC)
        h1["utc_date"] = h1["time"].dt.floor("D")
        asian = h1[h1["utc_hour"] < 7].groupby("utc_date").agg(
            asian_hi=("high", "max"),
            asian_lo=("low", "min"),
        )
        h1 = h1.merge(asian, on="utc_date", how="left")

        # RSI 14h for pullback family
        dlt = c.diff()
        up = dlt.clip(lower=0.0).rolling(14, min_periods=14).mean()
        dn = (-dlt.clip(upper=0.0)).rolling(14, min_periods=14).mean()
        h1["rsi14"] = 100.0 - 100.0 / (1.0 + up / (dn + 1e-12))

        # Rolling 16h normalized volume delta
        h1["cvd_16h"] = h1["vdelta"].rolling(16, min_periods=8).sum() / (h1["volume"].rolling(16, min_periods=8).sum() + 1e-9)

        # Daily VWAP up to current H1 bar
        tp = (h + l + c) / 3.0
        pv = tp * h1["volume"]
        h1["daily_vwap"] = pv.groupby(h1["utc_date"]).cumsum() / h1["volume"].groupby(h1["utc_date"]).cumsum()

        panel[sym] = h1
        del m15, valid_m15
        gc.collect()

    # Synchronize cross-sectional currency dispersion across the 8 pairs on common H1 grid
    all_times = sorted(set().union(*[set(df["time"]) for df in panel.values()]))
    time_idx = pd.Index(all_times, name="time")

    # Build currency strength matrix from 5d + 20d z-scored returns
    currencies = ["USD", "EUR", "GBP", "JPY", "AUD", "CAD", "XAU"]
    cs_sum = {cur: np.zeros(len(time_idx), dtype=np.float64) for cur in currencies}
    cs_cnt = {cur: np.zeros(len(time_idx), dtype=np.float64) for cur in currencies}

    for sym, meta in UNIVERSE.items():
        s_df = panel[sym].set_index("time").reindex(time_idx)
        score = (0.5 * s_df["mom_5d_z"] + 0.5 * s_df["mom_20d_z"]).values
        valid = ~np.isnan(score)
        s_clean = np.where(valid, score, 0.0)
        b_cur, q_cur = meta["base"], meta["quote"]
        cs_sum[b_cur] += s_clean
        cs_cnt[b_cur] += valid.astype(float)
        cs_sum[q_cur] -= s_clean
        cs_cnt[q_cur] += valid.astype(float)

    cs_avg = {cur: np.where(cs_cnt[cur] > 0, cs_sum[cur] / np.maximum(cs_cnt[cur], 1.0), np.nan) for cur in currencies}
    cs_df = pd.DataFrame(cs_avg, index=time_idx)
    # Rank currencies 1 (weakest) to 7 (strongest) at each timestamp
    cs_rank = cs_df.rank(axis=1, method="average")

    for sym, meta in UNIVERSE.items():
        b_cur, q_cur = meta["base"], meta["quote"]
        rel_diff = (cs_df[b_cur] - cs_df[q_cur]).rename("cs_diff")
        b_rk = cs_rank[b_cur].rename("base_rank")
        q_rk = cs_rank[q_cur].rename("quote_rank")
        panel[sym] = panel[sym].merge(
            pd.concat([rel_diff, b_rk, q_rk], axis=1),
            left_on="time", right_index=True, how="left"
        )

    return panel


def simulate_portfolio_strategy(panel, variant, cost_mult=1.0, start_utc="2015-01-01", end_utc="2023-01-01"):
    """
    Event-driven synchronized multi-asset portfolio simulator:
    - Risk per trade: strictly 1.0% of equity (also tracks uncompounded R-multiples).
    - Execution: Signal on H1 bar t close -> fills at bar t+1 OPEN +/- half round-turn cost.
    - Overnight financing drag: deducts 0.015R per night held across 21:00 UTC rollover (~3-4%/yr carry/lease friction).
    - Permanent directives:
      * No breakeven stop moves.
      * Mandatory Friday 15:45 NY market liquidation (`is_friday_exit_bar`).
      * No Sunday trading.
    - Portfolio risk guard: max `max_open` simultaneous positions & max `max_per_ccy` per currency
      so correlated USD bets cannot stack into hidden 5% risk!
    """
    t0 = pd.Timestamp(start_utc, tz="UTC")
    t1 = pd.Timestamp(end_utc, tz="UTC")

    # Build aligned NumPy arrays on union timeline within [t0, t1) for fast simulation
    syms = list(UNIVERSE.keys())
    all_times = set()
    for sym in syms:
        df = panel[sym]
        all_times.update(df.loc[(df["time"] >= t0) & (df["time"] < t1), "time"].tolist())
    timeline = sorted(all_times)
    n_steps = len(timeline)
    time_idx = pd.Index(timeline, name="time")

    arr = {}
    for sym in syms:
        df = panel[sym]
        sub = df[(df["time"] >= t0) & (df["time"] < t1)].set_index("time").reindex(time_idx)
        arr[sym] = {
            "present": (~sub["close"].isna()).values,
            "open": sub["open"].values.astype(np.float64),
            "high": sub["high"].values.astype(np.float64),
            "low": sub["low"].values.astype(np.float64),
            "close": sub["close"].values.astype(np.float64),
            "fri_close": sub["fri_close"].values.astype(np.float64),
            "is_fri": sub["is_friday_exit_bar"].fillna(False).values.astype(bool),
            "wd": sub["utc_weekday"].fillna(-1).values.astype(np.int32),
            "hr": sub["utc_hour"].fillna(-1).values.astype(np.int32),
            "atr20": sub["atr20"].values.astype(np.float64),
            "sma_200d": sub["sma_200d"].values.astype(np.float64),
            "mom_20d_z": sub["mom_20d_z"].values.astype(np.float64),
            "mom_60d_z": sub["mom_60d_z"].values.astype(np.float64),
            "donch_hi_20": sub["donch_hi_20"].values.astype(np.float64),
            "donch_lo_20": sub["donch_lo_20"].values.astype(np.float64),
            "donch_hi_40": sub["donch_hi_40"].values.astype(np.float64),
            "donch_lo_40": sub["donch_lo_40"].values.astype(np.float64),
            "asian_hi": sub["asian_hi"].values.astype(np.float64),
            "asian_lo": sub["asian_lo"].values.astype(np.float64),
            "rsi14": sub["rsi14"].values.astype(np.float64),
            "cs_diff": sub["cs_diff"].values.astype(np.float64),
            "base_rank": sub["base_rank"].values.astype(np.float64),
            "quote_rank": sub["quote_rank"].values.astype(np.float64),
        }

    fam = variant["family"]
    sl_atr = variant.get("sl_atr", 1.5)
    tp_r = variant.get("tp_r", 3.0)
    trail_atr = variant.get("trail_atr", 0.0)
    max_open = variant.get("max_open", 4)
    max_per_ccy = variant.get("max_per_ccy", 2)
    chan_n = variant.get("chan_n", 20)
    rk_gap = variant.get("rk_gap", 3.5)

    open_positions = {}
    pending_signals = []
    closed_trades = []

    equity = 1.0
    daily_eq = {}

    for i in range(n_steps):
        ts = timeline[i]
        # 1. Execute pending signals from PREVIOUS bar i-1 close at THIS bar i OPEN
        if pending_signals:
            pending_signals.sort(key=lambda x: x[0], reverse=True)
            for prio, sym, direction, sl_dist in pending_signals:
                if sym in open_positions or len(open_positions) >= max_open:
                    continue
                sa = arr[sym]
                if not sa["present"][i]:
                    continue
                if sa["is_fri"][i] or (sa["wd"][i] >= 4 and sa["hr"][i] >= 16):
                    continue

                b_c, q_c = UNIVERSE[sym]["base"], UNIVERSE[sym]["quote"]
                ccy_load = sum(
                    1 for s_open in open_positions
                    if b_c in (UNIVERSE[s_open]["base"], UNIVERSE[s_open]["quote"])
                    or q_c in (UNIVERSE[s_open]["base"], UNIVERSE[s_open]["quote"])
                )
                if ccy_load >= max_per_ccy:
                    continue

                half_cost = (UNIVERSE[sym]["cost_1x"] * cost_mult / UNIVERSE[sym]["pip"]) / 2.0
                raw_open = sa["open"][i]
                entry_p = raw_open + half_cost if direction == 1 else raw_open - half_cost
                if sl_dist <= 0 or np.isnan(sl_dist):
                    continue

                sl_p = entry_p - direction * sl_dist
                tp_p = entry_p + direction * (sl_dist * tp_r) if tp_r > 0 else np.nan
                atr_e = sa["atr20"][i]
                open_positions[sym] = {
                    "sym": sym,
                    "dir": direction,
                    "entry_time": ts,
                    "entry_p": entry_p,
                    "sl_dist": sl_dist,
                    "sl_p": sl_p,
                    "tp_p": tp_p,
                    "best_p": entry_p,
                    "atr_entry": atr_e if not np.isnan(atr_e) else sl_dist / sl_atr,
                    "nights_held": 0,
                    "equity_at_entry": equity,
                }
            pending_signals.clear()

        # 2. Update & exit active positions during bar i
        to_close = []
        for sym, pos in open_positions.items():
            sa = arr[sym]
            if not sa["present"][i]:
                continue
            half_cost = (UNIVERSE[sym]["cost_1x"] * cost_mult / UNIVERSE[sym]["pip"]) / 2.0
            d = pos["dir"]
            h_px, l_px, c_px = sa["high"][i], sa["low"][i], sa["close"][i]

            if sa["hr"][i] == 21:
                pos["nights_held"] += 1

            exit_reason = None
            exit_p = None

            if d == 1:
                bid_l = l_px - half_cost
                bid_h = h_px - half_cost
                if bid_l <= pos["sl_p"]:
                    exit_reason = "SL"
                    exit_p = pos["sl_p"]
                elif not np.isnan(pos["tp_p"]) and bid_h >= pos["tp_p"]:
                    exit_reason = "TP"
                    exit_p = pos["tp_p"]
                else:
                    if h_px > pos["best_p"]:
                        pos["best_p"] = h_px
                    if trail_atr > 0:
                        new_sl = pos["best_p"] - trail_atr * pos["atr_entry"]
                        if new_sl > pos["sl_p"]:
                            pos["sl_p"] = new_sl
            else:
                ask_h = h_px + half_cost
                ask_l = l_px + half_cost
                if ask_h >= pos["sl_p"]:
                    exit_reason = "SL"
                    exit_p = pos["sl_p"]
                elif not np.isnan(pos["tp_p"]) and ask_l <= pos["tp_p"]:
                    exit_reason = "TP"
                    exit_p = pos["tp_p"]
                else:
                    if l_px < pos["best_p"]:
                        pos["best_p"] = l_px
                    if trail_atr > 0:
                        new_sl = pos["best_p"] + trail_atr * pos["atr_entry"]
                        if new_sl < pos["sl_p"]:
                            pos["sl_p"] = new_sl

            if exit_reason is None and sa["is_fri"][i]:
                fc = sa["fri_close"][i]
                liq_mid = fc if not np.isnan(fc) else c_px
                exit_p = liq_mid - half_cost if d == 1 else liq_mid + half_cost
                exit_reason = "FRI_LIQ"

            if exit_reason is not None:
                raw_r = d * (exit_p - pos["entry_p"]) / pos["sl_dist"]
                net_r = raw_r - 0.015 * pos["nights_held"]
                equity *= (1.0 + 0.01 * net_r)
                closed_trades.append({
                    "sym": sym,
                    "entry_time": pos["entry_time"],
                    "exit_time": ts,
                    "dir": d,
                    "r": net_r,
                    "reason": exit_reason,
                })
                to_close.append(sym)

        for sym in to_close:
            del open_positions[sym]

        day_key = ts.floor("D")
        mtm_eq = equity
        for sym, pos in open_positions.items():
            sa = arr[sym]
            if sa["present"][i]:
                c_px = sa["close"][i]
                half_cost = (UNIVERSE[sym]["cost_1x"] * cost_mult / UNIVERSE[sym]["pip"]) / 2.0
                ex_px = (c_px - half_cost) if pos["dir"] == 1 else (c_px + half_cost)
                floating_r = pos["dir"] * (ex_px - pos["entry_p"]) / pos["sl_dist"] - 0.015 * pos["nights_held"]
                mtm_eq += pos["equity_at_entry"] * 0.01 * floating_r
        daily_eq[day_key] = mtm_eq

        if i < 1:
            continue

        # 3. Generate new signals at bar i CLOSE (to fill at bar i+1 OPEN)
        for sym in syms:
            if sym in open_positions:
                continue
            sa = arr[sym]
            if not sa["present"][i] or not sa["present"][i - 1]:
                continue

            wd = sa["wd"][i]
            hr = sa["hr"][i]
            atr = sa["atr20"][i]
            if np.isnan(atr) or atr <= 0:
                continue

            if fam != "B2_SMA200_WEEKLY" and fam != "B3_TSMOM_WEEKLY":
                if wd > 3 or (wd == 3 and hr > 16):
                    continue

            sig = 0
            prio = 0.0
            sl_dist = sl_atr * atr
            c_px = sa["close"][i]

            if fam == "B2_SMA200_WEEKLY":
                s200 = sa["sma_200d"][i]
                if wd == 0 and hr == 0 and not np.isnan(s200):
                    sig = 1 if c_px > s200 else -1
                    prio = abs(c_px - s200) / atr
                    sl_dist = 3.0 * atr

            elif fam == "B3_TSMOM_WEEKLY":
                m20, m60 = sa["mom_20d_z"][i], sa["mom_60d_z"][i]
                if wd == 0 and hr == 0 and not np.isnan(m20) and not np.isnan(m60):
                    m_comb = 0.5 * m20 + 0.5 * m60
                    if abs(m_comb) > 0.25:
                        sig = 1 if m_comb > 0 else -1
                        prio = abs(m_comb)
                        sl_dist = 3.0 * atr

            elif fam == "F1_H1_DONCHIAN_TREND":
                m20 = sa["mom_20d_z"][i]
                if 7 <= hr <= 16 and not np.isnan(m20):
                    hi_ch = sa[f"donch_hi_{chan_n}"][i]
                    lo_ch = sa[f"donch_lo_{chan_n}"][i]
                    if c_px > hi_ch and m20 > 0.3:
                        sig = 1
                        prio = m20
                    elif c_px < lo_ch and m20 < -0.3:
                        sig = -1
                        prio = abs(m20)

            elif fam == "F2_LONDON_ORB_TREND":
                a_hi, a_lo, m20 = sa["asian_hi"][i], sa["asian_lo"][i], sa["mom_20d_z"][i]
                if 7 <= hr <= 10 and not np.isnan(a_hi) and not np.isnan(m20):
                    a_rng = a_hi - a_lo
                    prev_c = sa["close"][i - 1]
                    if 0.5 * atr <= a_rng <= 3.5 * atr:
                        if c_px > a_hi and prev_c <= a_hi and m20 > 0.25:
                            sig = 1
                            prio = m20
                            sl_dist = max(a_rng, sl_atr * atr)
                        elif c_px < a_lo and prev_c >= a_lo and m20 < -0.25:
                            sig = -1
                            prio = abs(m20)
                            sl_dist = max(a_rng, sl_atr * atr)

            elif fam == "F3_DISPERSION_BREAKOUT":
                b_rk, q_rk, cs_d = sa["base_rank"][i], sa["quote_rank"][i], sa["cs_diff"][i]
                if 6 <= hr <= 16 and not np.isnan(b_rk) and not np.isnan(q_rk):
                    hi_20, lo_20 = sa["donch_hi_20"][i], sa["donch_lo_20"][i]
                    if (b_rk - q_rk) >= rk_gap and c_px > hi_20 and cs_d > 0.5:
                        sig = 1
                        prio = cs_d
                    elif (q_rk - b_rk) >= rk_gap and c_px < lo_20 and cs_d < -0.5:
                        sig = -1
                        prio = abs(cs_d)

            elif fam == "F4_DISPERSION_PULLBACK":
                cs_d, rsi_prev = sa["cs_diff"][i], sa["rsi14"][i - 1]
                if 6 <= hr <= 16 and not np.isnan(cs_d) and not np.isnan(rsi_prev):
                    hi_prev, lo_prev = sa["high"][i - 1], sa["low"][i - 1]
                    if cs_d > 0.8 and rsi_prev < 42.0 and c_px > hi_prev:
                        sig = 1
                        prio = cs_d
                    elif cs_d < -0.8 and rsi_prev > 58.0 and c_px < lo_prev:
                        sig = -1
                        prio = abs(cs_d)

            if sig != 0:
                pending_signals.append((prio, sym, sig, sl_dist))

    df_tr = pd.DataFrame(closed_trades)
    eq_s = pd.Series(daily_eq).sort_index()
    if df_tr.empty or len(eq_s) < 10:
        return {"trades": 0, "net_r": 0.0, "r_per_mo": 0.0, "cagr": 0.0, "max_dd_pct": 0.0, "sharpe": 0.0, "pf": 0.0, "wr": 0.0, "pos_months_pct": 0.0}

    n_years = (eq_s.index[-1] - eq_s.index[0]).days / 365.25
    n_months = n_years * 12.0
    net_r = float(df_tr["r"].sum())
    r_per_mo = net_r / max(n_months, 1.0)
    cagr = (float(eq_s.iloc[-1] / eq_s.iloc[0]) ** (1.0 / max(n_years, 0.25)) - 1.0) * 100.0
    dd_s = (eq_s.cummax() - eq_s) / eq_s.cummax() * 100.0
    max_dd_pct = float(dd_s.max())

    daily_ret = eq_s.pct_change().dropna()
    sharpe = float(daily_ret.mean() / (daily_ret.std() + 1e-12) * np.sqrt(252.0))

    wins = df_tr[df_tr["r"] > 0]["r"].sum()
    losses = abs(df_tr[df_tr["r"] <= 0]["r"].sum())
    pf = float(wins / losses) if losses > 0 else 99.0
    wr = float((df_tr["r"] > 0).mean() * 100.0)

    mo_eq = eq_s.resample("ME").last()
    mo_ret = mo_eq.pct_change().dropna()
    pos_mo = float((mo_ret > 0).mean() * 100.0) if len(mo_ret) > 0 else 0.0

    return {
        "trades": len(df_tr),
        "wr": round(wr, 1),
        "pf": round(pf, 2),
        "net_r": round(net_r, 1),
        "r_per_mo": round(r_per_mo, 2),
        "cagr": round(cagr, 2),
        "max_dd_pct": round(max_dd_pct, 2),
        "sharpe": round(sharpe, 2),
        "pos_months_pct": round(pos_mo, 1),
    }


def run_is_tournament():
    print("\n" + "=" * 110)
    print("PART B: FIRST-PRINCIPLES DESIGN TOURNAMENT STRICTLY ON 2015-01-01 -> 2022-12-31 (8.0 Years = 96 Months)")
    print("NOTE: 2014 used as 200-day warmup buffer; 2023-2026 NOT LOADED (0% OOS contamination)")
    print("=" * 110)

    panel = load_clean_h1_panel(end_exclusive_utc="2023-01-01")

    variants = [
        {"name": "Baseline 2: 200d SMA Weekly (Mon->Fri)",          "family": "B2_SMA200_WEEKLY",      "tp_r": 0.0, "trail_atr": 0.0, "max_open": 8, "max_per_ccy": 4},
        {"name": "Baseline 3: TSMOM 20d+60d Weekly (Mon->Fri)",     "family": "B3_TSMOM_WEEKLY",       "tp_r": 0.0, "trail_atr": 0.0, "max_open": 6, "max_per_ccy": 3},
        {"name": "F1a: H1 20h Donchian + 20d Trend (TP 3R)",        "family": "F1_H1_DONCHIAN_TREND",  "chan_n": 20, "sl_atr": 1.5, "tp_r": 3.0, "trail_atr": 0.0, "max_open": 4, "max_per_ccy": 2},
        {"name": "F1b: H1 20h Donchian + 20d Trend (Trail 3xATR)",  "family": "F1_H1_DONCHIAN_TREND",  "chan_n": 20, "sl_atr": 1.5, "tp_r": 0.0, "trail_atr": 3.0, "max_open": 4, "max_per_ccy": 2},
        {"name": "F1c: H1 40h Donchian + 20d Trend (Trail 3xATR)",  "family": "F1_H1_DONCHIAN_TREND",  "chan_n": 40, "sl_atr": 2.0, "tp_r": 0.0, "trail_atr": 3.5, "max_open": 4, "max_per_ccy": 2},
        {"name": "F2a: London Asian-Range Breakout (TP 2.5R)",      "family": "F2_LONDON_ORB_TREND",   "sl_atr": 1.5, "tp_r": 2.5, "trail_atr": 0.0, "max_open": 4, "max_per_ccy": 2},
        {"name": "F2b: London Asian-Range Breakout (Trail 3xATR)",  "family": "F2_LONDON_ORB_TREND",   "sl_atr": 1.5, "tp_r": 0.0, "trail_atr": 3.0, "max_open": 4, "max_per_ccy": 2},
        {"name": "F3a: Currency Dispersion Breakout (Gap>=3.5, 3R)","family": "F3_DISPERSION_BREAKOUT","rk_gap": 3.5, "sl_atr": 1.5, "tp_r": 3.0, "trail_atr": 0.0, "max_open": 4, "max_per_ccy": 2},
        {"name": "F3b: Currency Dispersion Breakout (Trail 3xATR)", "family": "F3_DISPERSION_BREAKOUT","rk_gap": 3.5, "sl_atr": 1.8, "tp_r": 0.0, "trail_atr": 3.0, "max_open": 4, "max_per_ccy": 2},
        {"name": "F4a: Currency Dispersion H1 RSI Pullback (2.5R)", "family": "F4_DISPERSION_PULLBACK","sl_atr": 1.5, "tp_r": 2.5, "trail_atr": 0.0, "max_open": 4, "max_per_ccy": 2},
        {"name": "F4b: Currency Dispersion H1 RSI Pullback (Trail)","family": "F4_DISPERSION_PULLBACK","sl_atr": 1.8, "tp_r": 0.0, "trail_atr": 3.0, "max_open": 4, "max_per_ccy": 2},
    ]

    print(f"Total Variants Evaluated on 2015-2022 Dev Set: {len(variants)} (All reported below per Rule 35)")
    print("-" * 118)
    print(f"{'VARIANT':<48} | {'TRADES':>6} | {'WR%':>5} | {'PF':>5} | {'NET R':>8} | {'R/MO':>6} | {'CAGR%':>7} | {'MAXDD%':>6} | {'SHARPE':>6} | {'+MO%':>5}")
    print("-" * 118)

    for v in variants:
        res = simulate_portfolio_strategy(panel, v, cost_mult=1.0, start_utc="2015-01-01", end_utc="2023-01-01")
        print(
            f"{v['name']:<48} | {res['trades']:6d} | {res['wr']:5.1f} | {res['pf']:5.2f} | "
            f"{res['net_r']:+8.1f} | {res['r_per_mo']:+6.2f} | {res['cagr']:+7.2f} | "
            f"{res['max_dd_pct']:6.2f} | {res['sharpe']:6.2f} | {res['pos_months_pct']:5.1f}"
        )


if __name__ == "__main__":
    run_gbpusd_self_correction()
    run_is_tournament()
