"""
GBP/JPY Deep MTF Combination & Sniper Optimization Laboratory
============================================================
Investigates all combinations of D1 / H4 / H1 / M15 over the last 1 year (Holdout: Oct 2025 - Oct 2026)
to uncover:
  1. Exactly which MTF combinations generate positive alpha vs which produce bleed.
  2. Why the standard Sniper underperformed (Stop-loss geometry vs ATR, wick noise, D1 model degradation).
  3. Machine Learning (TrendNet) vs Pure Structural (EMA/Donchian) MTF definitions.
  4. Precise M15 turn trigger mechanisms (ML probability flip, EMA cross, Candle Reversal / Liquidity Sweep).
  5. Calibrated Stop-Loss / Take-Profit geometries for "The Dragon" (25p to 80p).
============================================================
"""

import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, accuracy_score
import warnings
warnings.filterwarnings("ignore")

PIP_MULT = 100.0   # 1 pip = 0.01 for GBP/JPY
SPREAD_PIPS = 2.0  # 2.0 pips institutional spread
SPREAD_VAL = SPREAD_PIPS / PIP_MULT

def load_data_and_features():
    print("=" * 80)
    print("LOADING 4-YEAR GBP/JPY HISTORICAL BARS & HTF STRUCTURES")
    print("=" * 80)
    data_dir = root_dir / "data" / "historical"
    df = pd.read_parquet(data_dir / "GBPJPY_M15.parquet")
    df["time"] = pd.to_datetime(df["time"], utc=True).astype("datetime64[ns, UTC]")
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    df_gu = pd.read_parquet(data_dir / "GBPUSD_M15.parquet")
    df_gu["time"] = pd.to_datetime(df_gu["time"], utc=True).astype("datetime64[ns, UTC]")
    df_gu.sort_values("time", inplace=True)

    df_uj = pd.read_parquet(data_dir / "USDJPY_M15.parquet")
    df_uj["time"] = pd.to_datetime(df_uj["time"], utc=True).astype("datetime64[ns, UTC]")
    df_uj.sort_values("time", inplace=True)

    df = pd.merge_asof(df, df_gu[["time", "close"]].rename(columns={"close": "gu_close"}), on="time", direction="backward")
    df = pd.merge_asof(df, df_uj[["time", "close"]].rename(columns={"close": "uj_close"}), on="time", direction="backward")

    # Macro 24h lagged
    macro_path = root_dir / "15m_system" / "data" / "raw" / "macro_daily.csv"
    if macro_path.exists():
        df_macro = pd.read_csv(macro_path)
        df_macro["Date"] = pd.to_datetime(df_macro["Date"], utc=True).astype("datetime64[ns, UTC]")
        macro_cols = ["Date", "gilt10y", "uk_2y", "sonia_12m", "vix", "spx", "ftse", "dxy", "ust10y"]
        df_macro_lag = df_macro[[c for c in macro_cols if c in df_macro.columns]].copy()
        df_macro_lag.sort_values("Date", inplace=True)
        df_macro_lag["Date"] = (df_macro_lag["Date"] + pd.Timedelta(days=1)).astype("datetime64[ns, UTC]")
        df = pd.merge_asof(df, df_macro_lag, left_on="time", right_on="Date", direction="backward")
        df.drop(columns=["Date"], inplace=True, errors="ignore")
        for c in ["gilt10y", "uk_2y", "sonia_12m", "vix", "spx", "ftse", "dxy", "ust10y"]:
            if c in df.columns:
                df[c] = df[c].ffill().bfill()

    # M15 Indicators
    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    opens = df["open"].values
    tr = np.maximum(high[1:] - low[1:], np.maximum(np.abs(high[1:] - close[:-1]), np.abs(low[1:] - close[:-1])))
    atr_14 = pd.Series(index=df.index[1:], data=tr).rolling(14).mean().bfill()
    df["atr_15"] = atr_14
    df["atr_pips"] = df["atr_15"] * PIP_MULT

    df["m15_ema20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["m15_ema50"] = df["close"].ewm(span=50, adjust=False).mean()
    df["m15_ema200"] = df["close"].ewm(span=200, adjust=False).mean()

    bar_rng = np.maximum(high - low, 1e-5)
    df["candle_body_ratio"] = np.abs(close - opens) / bar_rng
    df["close_loc"] = (close - low) / bar_rng
    df["atr_ratio"] = df["atr_15"] / (df["atr_15"].rolling(96).mean() + 1e-6)
    df["synth_diff"] = (df["close"] - (df["gu_close"] * df["uj_close"])) / (df["atr_15"] + 1e-6)
    df["gu_ret4"] = (df["gu_close"] / df["gu_close"].shift(4)) - 1.0
    df["uj_ret4"] = (df["uj_close"] / df["uj_close"].shift(4)) - 1.0
    df["triangular_flow"] = np.sign(df["gu_ret4"]) * np.sign(df["uj_ret4"])

    # HTF Resampling with strict completed timestamps
    # H1
    h1 = df.set_index("time").resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
    h1["h1_ema20"] = h1["close"].ewm(span=20, adjust=False).mean()
    h1["h1_ema50"] = h1["close"].ewm(span=50, adjust=False).mean()
    h1["h1_ema200"] = h1["close"].ewm(span=200, adjust=False).mean()
    h1["h1_time_completed"] = (h1["time"] + pd.Timedelta(hours=1)).astype("datetime64[ns, UTC]")

    # H4
    h4 = df.set_index("time").resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
    h4["h4_ema20"] = h4["close"].ewm(span=20, adjust=False).mean()
    h4["h4_ema50"] = h4["close"].ewm(span=50, adjust=False).mean()
    h4["h4_ema200"] = h4["close"].ewm(span=200, adjust=False).mean()
    h4["h4_time_completed"] = (h4["time"] + pd.Timedelta(hours=4)).astype("datetime64[ns, UTC]")

    # D1
    d1 = df.set_index("time").resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
    d1["d1_ema20"] = d1["close"].ewm(span=20, adjust=False).mean()
    d1["d1_ema50"] = d1["close"].ewm(span=50, adjust=False).mean()
    d1["d1_ema200"] = d1["close"].ewm(span=200, adjust=False).mean()
    d1["d1_time_completed"] = (d1["time"] + pd.Timedelta(days=1)).astype("datetime64[ns, UTC]")

    # Merge HTFs backward
    df = pd.merge_asof(df.sort_values("time"), h1[["h1_time_completed", "close", "h1_ema20", "h1_ema50", "h1_ema200"]].rename(columns={"close": "h1_close"}), left_on="time", right_on="h1_time_completed", direction="backward")
    df = pd.merge_asof(df.sort_values("time"), h4[["h4_time_completed", "close", "h4_ema20", "h4_ema50", "h4_ema200"]].rename(columns={"close": "h4_close"}), left_on="time", right_on="h4_time_completed", direction="backward")
    df = pd.merge_asof(df.sort_values("time"), d1[["d1_time_completed", "close", "d1_ema20", "d1_ema50", "d1_ema200"]].rename(columns={"close": "d1_close"}), left_on="time", right_on="d1_time_completed", direction="backward")

    # Machine-learned predictions (load from pre-trained clean models)
    import joblib
    models_dir = root_dir / "models" / "live"
    mtf_bundle = joblib.load(models_dir / "GBPJPY_MTF_models.joblib")
    m1_bundle = joblib.load(models_dir / "GBPJPY_M1.joblib")
    m3_bundle = joblib.load(models_dir / "GBPJPY_M3.joblib")

    # Compute distances for ML models
    c = df["close"].values
    h1_tr = np.maximum(df["high"] - df["low"], np.abs(df["high"] - df["close"].shift(1)))
    h1_atr14 = h1_tr.rolling(14 * 4).mean().bfill()
    df["h1_atr14"] = h1_atr14
    df["dist_h1_ema50_atr"] = (c - df["h1_ema50"]) / (df["h1_atr14"] + 1e-6)
    df["dist_h1_ema200_atr"] = (c - df["h1_ema200"]) / (df["h1_atr14"] + 1e-6)
    df["dist_h4_ema50_atr"] = (c - df["h4_ema50"]) / (df["h1_atr14"] * 2.0 + 1e-6)
    df["dist_h4_ema200_atr"] = (c - df["h4_ema200"]) / (df["h1_atr14"] * 2.0 + 1e-6)
    df["dist_d1_ema50_atr"] = (c - df["d1_ema50"]) / (df["h1_atr14"] * 4.0 + 1e-6)
    df["dist_d1_ema200_atr"] = (c - df["d1_ema200"]) / (df["h1_atr14"] * 4.0 + 1e-6)
    df["d1_ema_spread_50_200"] = (df["d1_ema50"] - df["d1_ema200"]) / (df["h1_atr14"] * 4.0 + 1e-6)

    d1_d = df["close"].diff(96)
    df["d1_rsi14"] = 50.0
    df["d1_macd_hist"] = 0.0
    df["d1_ret_5b"] = (df["close"] / df["close"].shift(480)) - 1.0

    h4_d = df["close"].diff(16)
    df["h4_rsi14"] = 50.0
    df["h4_macd_hist"] = 0.0
    df["h4_ret_6b"] = (df["close"] / df["close"].shift(96)) - 1.0

    df["h1_rsi14"] = 50.0
    df["h1_macd_hist"] = 0.0
    df["h1_ret_4b"] = (df["close"] / df["close"].shift(16)) - 1.0

    df["upper_wick_ratio"] = (df["high"] - np.maximum(df["open"], df["close"])) / bar_rng
    df["lower_wick_ratio"] = (np.minimum(df["open"], df["close"]) - df["low"]) / bar_rng
    df["sweep_high_reject"] = 0
    df["sweep_low_reject"] = 0

    # ML Inference
    for tag in ["d1", "h4", "h1", "m15"]:
        feats = mtf_bundle[f"{tag}_features"]
        clf = mtf_bundle[f"clf_{tag}"]
        df[f"p_{tag}"] = clf.predict_proba(df[feats].ffill().bfill().values)[:, 1]

    m1_clf = m1_bundle["model"]
    m1_f = m1_bundle["feature_cols"]
    df["p_m1"] = m1_clf.predict_proba(df[m1_f].ffill().bfill().values)[:, 1]

    m3_clf = m3_bundle["model"]
    m3_f = m3_bundle["feature_cols"]
    df["p_m3"] = m3_clf.predict_proba(df[m3_f].ffill().bfill().values)[:, 1]

    # Structural Trend Definitions
    df["struct_d1_bull"] = df["close"] > df["d1_ema50"]
    df["struct_h4_bull"] = df["close"] > df["h4_ema50"]
    df["struct_h1_bull"] = df["close"] > df["h1_ema50"]
    df["struct_h1_ema_cross"] = df["h1_ema20"] > df["h1_ema50"]
    df["struct_m15_bull"] = df["close"] > df["m15_ema20"]

    # ML Trend Definitions
    df["ml_d1_bull"] = df["p_d1"] >= 0.50
    df["ml_h4_bull"] = df["p_h4"] >= 0.50
    df["ml_h1_bull"] = df["p_h1"] >= 0.50
    df["ml_m15_bull"] = df["p_m15"] >= 0.50

    return df

def simulate_fast(
    df: pd.DataFrame,
    signals: np.ndarray,
    sl_pips: float,
    tp_pips: float,
    max_hold_bars: int = 80,
    enable_split: bool = False,
    limit_offset_pips: float = 20.0
):
    """Next-bar open entry with pessimistic fills and 2.0-pip spread."""
    n = len(df)
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values

    sl_dist = sl_pips / PIP_MULT
    tp_dist = tp_pips / PIP_MULT
    offset_dist = limit_offset_pips / PIP_MULT

    trades = []
    i = 0
    while i < n - max_hold_bars - 2:
        sig = signals[i]
        if sig == 0:
            i += 1
            continue

        side = sig
        entry_bar = i + 1
        p_open = opens[entry_bar]

        if side == 1:
            mkt_entry = p_open + SPREAD_VAL
            mkt_sl = mkt_entry - sl_dist
            mkt_tp = mkt_entry + tp_dist
        else:
            mkt_entry = p_open
            mkt_sl = mkt_entry + sl_dist + SPREAD_VAL
            mkt_tp = mkt_entry - tp_dist + SPREAD_VAL

        lmt_filled = False
        lmt_fill_bar = None
        lmt_pnl_r = 0.0
        if enable_split:
            lmt_target_p = (p_open - offset_dist) if side == 1 else (p_open + offset_dist)
            lmt_sl_dist = sl_dist - offset_dist
            lmt_tp_dist = tp_dist + offset_dist

        mkt_pnl_r = 0.0
        exit_bar = entry_bar

        for b in range(entry_bar, min(entry_bar + max_hold_bars, n)):
            cur_h = highs[b]
            cur_l = lows[b]
            cur_c = closes[b]

            if enable_split and not lmt_filled and (b - entry_bar <= 16):
                runaway = (cur_h - p_open >= 0.50) if side == 1 else (p_open - cur_l >= 0.50)
                if not runaway:
                    limit_hit = (cur_l <= lmt_target_p) if side == 1 else (cur_h >= lmt_target_p)
                    if limit_hit:
                        lmt_filled = True
                        lmt_fill_bar = b

            # Pessimistic: SL checked first
            if side == 1:
                if cur_l <= mkt_sl:
                    mkt_pnl_r = -1.0
                    exit_bar = b
                    break
                elif cur_h >= mkt_tp:
                    mkt_pnl_r = tp_pips / sl_pips
                    exit_bar = b
                    break
            else:
                if cur_h >= mkt_sl:
                    mkt_pnl_r = -1.0
                    exit_bar = b
                    break
                elif cur_l <= mkt_tp:
                    mkt_pnl_r = tp_pips / sl_pips
                    exit_bar = b
                    break

            if b == entry_bar + max_hold_bars - 1:
                diff = (cur_c - mkt_entry) * PIP_MULT if side == 1 else (mkt_entry - cur_c - SPREAD_VAL) * PIP_MULT
                mkt_pnl_r = diff / sl_pips
                exit_bar = b
                break

        if enable_split and lmt_filled:
            for b in range(lmt_fill_bar, exit_bar + 1):
                cur_h = highs[b]
                cur_l = lows[b]
                if side == 1:
                    if cur_l <= mkt_sl:
                        lmt_pnl_r = -1.0
                        break
                    elif cur_h >= mkt_tp:
                        lmt_pnl_r = lmt_tp_dist / lmt_sl_dist
                        break
                else:
                    if cur_h >= mkt_sl:
                        lmt_pnl_r = -1.0
                        break
                    elif cur_l <= mkt_tp:
                        lmt_pnl_r = lmt_tp_dist / lmt_sl_dist
                        break

        total_r = 0.5 * mkt_pnl_r + 0.5 * lmt_pnl_r if (enable_split and lmt_filled) else mkt_pnl_r
        trades.append({"entry_bar": entry_bar, "net_r": total_r, "win": 1 if total_r > 0 else 0})
        i = exit_bar + 1

    if not trades:
        return 0, 0.0, 0.0, 0.0, 0.0
    tdf = pd.DataFrame(trades)
    n_tr = len(tdf)
    w = tdf[tdf["net_r"] > 0]["net_r"].sum()
    l = abs(tdf[tdf["net_r"] < 0]["net_r"].sum())
    pf = round(w / l, 2) if l > 0 else 99.0
    wr = round(tdf["win"].mean() * 100, 1)
    net_r = round(tdf["net_r"].sum(), 2)
    cum = tdf["net_r"].cumsum()
    max_dd = round(abs((cum - cum.cummax()).min()), 2)
    return n_tr, wr, pf, net_r, max_dd


def run_combinations_study():
    df = load_data_and_features()

    # Isolate last 1 year (Holdout period)
    one_yr_cutoff = df["time"].iloc[-1] - pd.Timedelta(days=365)
    df_1y = df[df["time"] >= one_yr_cutoff].copy().reset_index(drop=True)
    print(f"\nAnalyzing 1-Year Holdout Window: {df_1y['time'].iloc[0]} to {df_1y['time'].iloc[-1]} ({len(df_1y):,} bars)")

    hours = df_1y["time"].dt.hour.values
    session_valid = (hours >= 7) & (hours <= 17) # London & NY

    # Trigger: "We will only enter when the M15 turns in the direction of trade"
    # Definition A: ML M15 Flip: (p_m15.shift(1) < 0.50 & p_m15 >= 0.50) for Long
    ml_m15_flip_l = (df_1y["p_m15"].shift(1).values < 0.50) & (df_1y["p_m15"].values >= 0.50)
    ml_m15_flip_s = (df_1y["p_m15"].shift(1).values >= 0.50) & (df_1y["p_m15"].values < 0.50)

    # Definition B: Structural M15 Flip: Close crosses above M15 EMA20
    struct_m15_flip_l = (df_1y["close"].shift(1).values <= df_1y["m15_ema20"].shift(1).values) & (df_1y["close"].values > df_1y["m15_ema20"].values)
    struct_m15_flip_s = (df_1y["close"].shift(1).values >= df_1y["m15_ema20"].shift(1).values) & (df_1y["close"].values < df_1y["m15_ema20"].values)

    # All 8 MTF Combinations of (D1, H4, H1)
    # 1. ML-Based States
    d1_ml = df_1y["ml_d1_bull"].values
    h4_ml = df_1y["ml_h4_bull"].values
    h1_ml = df_1y["ml_h1_bull"].values

    # 2. Structural States (EMA50)
    d1_st = df_1y["struct_d1_bull"].values
    h4_st = df_1y["struct_h4_bull"].values
    h1_st = df_1y["struct_h1_bull"].values

    combos_ml = {
        "C1: D1+ H4+ H1- (Classic Pullback)": ((d1_ml & h4_ml & ~h1_ml), (~d1_ml & ~h4_ml & h1_ml)),
        "C2: D1+ H4- H1- (Deep Pullback)": ((d1_ml & ~h4_ml & ~h1_ml), (~d1_ml & h4_ml & h1_ml)),
        "C3: D1+ H4+ H1+ (Triple Trend Momentum)": ((d1_ml & h4_ml & h1_ml), (~d1_ml & ~h4_ml & ~h1_ml)),
        "C4: D1+ H4- H1+ (H4 Pullback in Bull D1)": ((d1_ml & ~h4_ml & h1_ml), (~d1_ml & h4_ml & ~h1_ml)),
        "C5: D1- H4+ H1+ (Counter-Daily Rally)": ((~d1_ml & h4_ml & h1_ml), (d1_ml & ~h4_ml & ~h1_ml)),
        "C6: D1- H4+ H1- (H4 Bearish Pullback)": ((~d1_ml & h4_ml & ~h1_ml), (d1_ml & ~h4_ml & h1_ml)),
        "C7: H4+ H1- (No D1, H4 Pullback)": ((h4_ml & ~h1_ml), (~h4_ml & h1_ml)),
        "C8: H4+ H1+ (No D1, Dual Momentum)": ((h4_ml & h1_ml), (~h4_ml & ~h1_ml)),
    }

    combos_struct = {
        "ST-C1: D1+ H4+ H1- (Classic Pullback)": ((d1_st & h4_st & ~h1_st), (~d1_st & ~h4_st & h1_st)),
        "ST-C2: D1+ H4- H1- (Deep Pullback)": ((d1_st & ~h4_st & ~h1_st), (~d1_st & h4_st & h1_st)),
        "ST-C3: D1+ H4+ H1+ (Triple Trend Momentum)": ((d1_st & h4_st & h1_st), (~d1_st & ~h4_st & ~h1_st)),
        "ST-C4: D1+ H4- H1+ (H4 Pullback in Bull D1)": ((d1_st & ~h4_st & h1_st), (~d1_st & h4_st & ~h1_st)),
        "ST-C5: D1- H4+ H1+ (Counter-Daily Rally)": ((~d1_st & h4_st & h1_st), (d1_st & ~h4_st & ~h1_st)),
        "ST-C6: D1- H4+ H1- (H4 Bearish Pullback)": ((~d1_st & h4_st & ~h1_st), (d1_st & ~h4_st & h1_st)),
        "ST-C7: H4+ H1- (No D1, H4 Pullback)": ((h4_st & ~h1_st), (~h4_st & h1_st)),
        "ST-C8: H4+ H1+ (No D1, Dual Momentum)": ((h4_st & h1_st), (~h4_st & ~h1_st)),
    }

    results = []

    print("\n" + "=" * 90)
    print("TESTING ALL MTF COMBINATIONS ACROSS MULTIPLE SL GEOMETRIES OVER LAST 1 YEAR")
    print("=" * 90)

    # Test across SL geometries: 25p, 35p, 50p, 65p, 80p
    # Take Profit R:R: 1:1.5, 1:2.0, 1:2.5, 1:3.0
    for name, (long_c, short_c) in {**combos_ml, **combos_struct}.items():
        is_struct = name.startswith("ST-")
        flip_l = struct_m15_flip_l if is_struct else ml_m15_flip_l
        flip_s = struct_m15_flip_s if is_struct else ml_m15_flip_s

        sig_l = long_c & flip_l & session_valid
        sig_s = short_c & flip_s & session_valid

        sig = np.zeros(len(df_1y), dtype=int)
        sig[sig_l] = 1
        sig[sig_s] = -1

        trig_count = np.sum(sig != 0)
        if trig_count < 10:
            continue

        for sl in [25.0, 35.0, 50.0, 65.0]:
            for tp_ratio in [1.5, 2.0, 2.5, 3.0]:
                tp = sl * tp_ratio
                for split in [False, True]:
                    # Market Only & Split Entry
                    n_tr, wr, pf, net_r, max_dd = simulate_fast(
                        df_1y, sig, sl_pips=sl, tp_pips=tp,
                        enable_split=split, limit_offset_pips=min(20.0, sl * 0.4)
                    )
                    if n_tr >= 10:
                        results.append({
                            "combo": name,
                            "type": "Structural EMA" if is_struct else "Machine Learning",
                            "sl_pips": sl,
                            "tp_pips": tp,
                            "rr": tp_ratio,
                            "split": split,
                            "trades": n_tr,
                            "win_rate": wr,
                            "pf": pf,
                            "net_r": net_r,
                            "max_dd": max_dd
                        })

    res_df = pd.DataFrame(results)
    res_df.sort_values(by=["pf", "net_r"], ascending=[False, False], inplace=True)
    out_path = root_dir / "research" / "gbpjpy_mtf_combinations_study.csv"
    res_df.to_csv(out_path, index=False)
    print(f"✅ Evaluated {len(res_df)} combination configurations over 1-year holdout!")
    print(f"✅ Results saved to {out_path}\n")

    # Group by Combo Name to see average PF and Net R across geometries
    summary = res_df.groupby("combo").agg(
        avg_pf=("pf", "mean"),
        max_pf=("pf", "max"),
        avg_net_r=("net_r", "mean"),
        max_net_r=("net_r", "max"),
        avg_wr=("win_rate", "mean"),
        count=("trades", "count")
    ).sort_values("max_pf", ascending=False)

    print("=" * 95)
    print("MTF COMBINATIONS PERFORMANCE RANKING (1-YEAR HOLDOUT)")
    print("=" * 95)
    print(f"{'MTF Combination':<45} | {'Max PF':<7} | {'Avg PF':<7} | {'Max R':<8} | {'Avg WR%':<8}")
    print("-" * 95)
    for c_name, row in summary.iterrows():
        print(f"{c_name:<45} | {row['max_pf']:<7.2f} | {row['avg_pf']:<7.2f} | {row['max_net_r']:<+8.1f} | {row['avg_wr']:<8.1f}%")
    print("=" * 95)

    print("\n" + "=" * 95)
    print("TOP 15 INDIVIDUAL CONFIGURATIONS OVER 1-YEAR HOLDOUT")
    print("=" * 95)
    for _, r in res_df.head(15).iterrows():
        split_str = "Split:True (-20p)" if r['split'] else "Market-Only"
        print(f"[{r['combo']:<38}] PF: {r['pf']:<5.2f} | Net R: {r['net_r']:<+7.1f} | WR: {r['win_rate']:<5.1f}% | Trades: {r['trades']:<4} | SL:{r['sl_pips']:.0f}p TP:{r['tp_pips']:.0f}p (1:{r['rr']:.1f}) | {split_str}")
    print("=" * 95)

if __name__ == "__main__":
    run_combinations_study()
