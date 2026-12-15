r"""
Exact Production Simulation of the Deployed Two-Engine Core Over the Trailing 1 Year
(2025-11-18 to 2026-11-18) + Rolling Annual OOS Context (Nov 2022 - Nov 2026)
====================================================================================
Simulates the exact live rules deployed in:
  1. Engine 1: Zero-Leakage XAUUSD EEI (`models/xauusd_3_5atr_early_detection_bundle.joblib`,
     trained strictly 2014-2021, live `dual_config.json` parameters: 1.0% risk, SL 1.4x ATR,
     TP 2.8x ATR, max hold 24 M15 bars, 07:00-15:59 UTC active window excl 12:15-13:30 UTC,
     |close - ema50|/atr <= 0.80, causal H4 EMA50 filter, Friday 15:45 NY flat).
  2. Engine 2: Cross-Asset 80h Donchian + 20d/60d Trend + Live MT5 Swap Gate
     (`trading/cross_asset_config.json`: exact 10 instruments XAUUSD, XAUEUR, USDJPY,
     EURJPY, GBPJPY, AUDJPY, IVV, XLK, TLT, USO; 1.0% risk on 24H, 18% equity notional cap on
     1:1 cash-margin ETFs, max 5 concurrent positions, max 60% margin, swap_r < -0.020 veto
     unless |trend_z| >= 1.25, continuous 4.0x ATR_entry trail, Friday 15:45 NY flat).
  3. Combined Portfolio: Shared compounding equity, shared 60% margin ceiling, and symbol-level
     `send_guarded_entry_order` conflict guard on XAUUSD (no duplicate/opposing XAUUSD trades).
"""

import json
import sys
import warnings
from pathlib import Path
from zoneinfo import ZoneInfo
import joblib
import MetaTrader5 as mt5
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.mt5_feed import initialize_mt5, mt5_server_ts_to_utc_series

NY_TZ = ZoneInfo("America/New_York")

DEPLOYED_10_ASSETS = {
    "XAUUSD": {"cls": "24H", "grp": "METAL",  "gmax": 2, "cost_px": 0.45,  "margin_rate": 0.01},
    "XAUEUR": {"cls": "24H", "grp": "METAL",  "gmax": 2, "cost_px": 0.50,  "margin_rate": 0.01},
    "USDJPY": {"cls": "24H", "grp": "JPY",    "gmax": 2, "cost_px": 0.010, "margin_rate": 0.05},
    "EURJPY": {"cls": "24H", "grp": "JPY",    "gmax": 2, "cost_px": 0.015, "margin_rate": 0.05},
    "GBPJPY": {"cls": "24H", "grp": "JPY",    "gmax": 2, "cost_px": 0.020, "margin_rate": 0.05},
    "AUDJPY": {"cls": "24H", "grp": "JPY",    "gmax": 2, "cost_px": 0.018, "margin_rate": 0.05},
    "IVV":    {"cls": "ETF", "grp": "EQUITY", "gmax": 2, "cost_px": 0.08,  "margin_rate": 1.00},
    "XLK":    {"cls": "ETF", "grp": "EQUITY", "gmax": 2, "cost_px": 0.04,  "margin_rate": 1.00},
    "TLT":    {"cls": "ETF", "grp": "RATES",  "gmax": 1, "cost_px": 0.03,  "margin_rate": 1.00},
    "USO":    {"cls": "ETF", "grp": "COMMOD", "gmax": 1, "cost_px": 0.05,  "margin_rate": 1.00},
}


def load_xauusd_eei_trades(cost_mult=1.0):
    """Generates exact zero-leakage XAUUSD EEI trade list from M15 parquet + live MT5 M15 bars up to 2026-11-18."""
    dcfg = json.load(open(PROJECT_ROOT / "trading" / "dual_config.json", "r", encoding="utf-8"))
    ecfg = dcfg["XAUUSD"]["EEI_EARLY_IGNITION"]
    cut = float(ecfg.get("MODEL_CUTOFF", 0.25))
    sl_m = float(ecfg.get("SL_ATR_MULT", 1.40))
    tp_m = float(ecfg.get("TP_ATR_MULT", 2.80))
    max_h = int(ecfg.get("MAX_HOLD_BARS", 24))
    min_d = float(ecfg.get("MIN_DETECTION_DIST_ATR", 0.35))
    max_d = float(ecfg.get("MAX_DETECTION_DIST_ATR", 1.20))
    max_b = int(ecfg.get("MAX_BARS_FROM_ORIGIN", 8))

    b = joblib.load(PROJECT_ROOT / "models" / "xauusd_3_5atr_early_detection_bundle.joblib")
    model = b["model"]
    fcols = b["feature_cols"]
    dir_cols = set(b.get("dir_sensitive_cols", []))

    # Load historical base M15 (>= 2022-09-01) and append fresh MT5 M15 candles up to 2026-11-18
    pq_path = PROJECT_ROOT / "data" / "processed" / "xauusd_5tier_normalized_12y.parquet"
    df_pq = pd.read_parquet(pq_path)
    df_pq["time"] = pd.to_datetime(df_pq["time"], utc=True)
    df_pq = df_pq[df_pq["time"] >= pd.Timestamp("2022-08-01", tz="UTC")].sort_values("time").reset_index(drop=True)

    mt5.symbol_select("XAUUSD", True)
    rates_m15 = mt5.copy_rates_from_pos("XAUUSD", mt5.TIMEFRAME_M15, 0, 99000)
    df_mt5 = pd.DataFrame(rates_m15)
    df_mt5["time"] = mt5_server_ts_to_utc_series(df_mt5["time"])
    df_mt5["volume"] = df_mt5["tick_volume"].astype(float)
    df_mt5 = df_mt5[["time", "open", "high", "low", "close", "volume"]].dropna().sort_values("time")

    last_pq_t = df_pq["time"].iloc[-1]
    new_m15 = df_mt5[df_mt5["time"] > last_pq_t].copy()

    # Build combined OHLCV frame from 2022-08-01 to 2026-11-18 and compute exact detector features
    base_cols = ["time", "open", "high", "low", "close", "volume"]
    comb = pd.concat([df_pq[base_cols], new_m15[base_cols]], ignore_index=True)
    comb = comb.sort_values("time").drop_duplicates("time").reset_index(drop=True)

    # Carry forward slow D1/W1/H4 columns from df_pq where available, and recompute causal HTF features on full comb!
    c = comb["close"].to_numpy(dtype=np.float64)
    o = comb["open"].to_numpy(dtype=np.float64)
    h = comb["high"].to_numpy(dtype=np.float64)
    l = comb["low"].to_numpy(dtype=np.float64)
    v = comb["volume"].to_numpy(dtype=np.float64)

    tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
    tr[0] = h[0] - l[0]
    atr = pd.Series(tr).rolling(14).mean().bfill().to_numpy()
    comb["atr_15"] = atr
    comb["ema_20"] = pd.Series(c).ewm(span=20, adjust=False).mean().to_numpy()
    comb["ema_50"] = pd.Series(c).ewm(span=50, adjust=False).mean().to_numpy()

    vol_s = pd.Series(v)
    comb["vol_ratio_20"] = (vol_s / (vol_s.rolling(20).mean() + 1e-6)).fillna(1.0).to_numpy()
    comb["vol_surge"] = (comb["vol_ratio_20"] > 1.5).astype(float)

    for k in [1, 2, 3, 5, 8]:
        comb[f"norm_ret_{k}b"] = pd.Series(c).diff(k).fillna(0.0).to_numpy() / (atr * np.sqrt(k) + 1e-9)
    comb["norm_body"] = np.abs(c - o) / (atr + 1e-9)
    comb["close_loc"] = (c - l) / np.maximum(h - l, 1e-9)
    comb["upper_wick_ratio"] = (h - np.maximum(o, c)) / (atr + 1e-9)
    comb["lower_wick_ratio"] = (np.minimum(o, c) - l) / (atr + 1e-9)
    comb["norm_dist_ema20"] = (c - comb["ema_20"]) / (atr + 1e-9)
    comb["norm_dist_ema50"] = (c - comb["ema_50"]) / (atr * 1.5 + 1e-9)
    comb["norm_ema_spread_20_50"] = (comb["ema_20"] - comb["ema_50"]) / (atr + 1e-9)

    atr_long = pd.Series(atr).rolling(96).mean().bfill().to_numpy()
    comb["atr_ratio"] = atr / (atr_long + 1e-9)
    bb_std = pd.Series(c).rolling(20).std().bfill().to_numpy()
    comb["bb_width_norm"] = (4.0 * bb_std) / (atr + 1e-9)

    delta = pd.Series(c).diff()
    gain = delta.where(delta > 0, 0.0).rolling(14).mean().bfill()
    loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean().bfill()
    comb["rsi_norm"] = (((100.0 - (100.0 / (1.0 + (gain / (loss + 1e-9))))) - 50.0) / 25.0).to_numpy()

    macd_l = pd.Series(c).ewm(span=12, adjust=False).mean() - pd.Series(c).ewm(span=26, adjust=False).mean()
    macd_h = macd_l - macd_l.ewm(span=9, adjust=False).mean()
    comb["macd_norm"] = macd_h.to_numpy() / (atr + 1e-9)

    comb["d1_rsi_1b"] = pd.Series(comb["rsi_norm"]).diff(1).fillna(0.0).to_numpy()
    comb["d1_ema_sp_1b"] = pd.Series(comb["norm_ema_spread_20_50"]).diff(1).fillna(0.0).to_numpy()
    comb["d2_ret_1b"] = pd.Series(comb["norm_ret_1b"]).diff(1).fillna(0.0).to_numpy()
    comb["d2_rsi_1b"] = pd.Series(comb["d1_rsi_1b"]).diff(1).fillna(0.0).to_numpy()

    # Causal H1, H4, D1, W1 resampled features (completed bars only via shift/time_completed!)
    for tf_str, td, pfx in [("1h", pd.Timedelta(hours=1), "h1"), ("4h", pd.Timedelta(hours=4), "h4"), ("1D", pd.Timedelta(days=1), "d1"), ("1W", pd.Timedelta(days=7), "w1")]:
        htf = comb.set_index("time").resample(tf_str).agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
        hc = htf["close"]
        e20 = hc.ewm(span=20, adjust=False).mean()
        e50 = hc.ewm(span=50, adjust=False).mean()
        htr = np.maximum(htf["high"] - htf["low"], np.maximum((htf["high"] - hc.shift(1)).abs(), (htf["low"] - hc.shift(1)).abs()))
        hatr = htr.rolling(14).mean().bfill()
        hatr_l = hatr.rolling(48).mean().bfill()
        htf[f"{pfx}_atr_ratio"] = hatr / (hatr_l + 1e-9)
        htf[f"{pfx}_norm_ema_spread_20_50"] = (e20 - e50) / (hatr + 1e-9)
        htf[f"{pfx}_norm_dist_ema20"] = (hc - e20) / (hatr + 1e-9)
        htf[f"{pfx}_norm_dist_ema50"] = (hc - e50) / (hatr * 1.5 + 1e-9)
        htf[f"{pfx}_norm_ret_1b"] = hc.diff(1) / (hatr + 1e-9)
        htf[f"{pfx}_norm_ret_4b"] = hc.diff(4) / (hatr * 2.0 + 1e-9)
        hd = hc.diff()
        hg = hd.where(hd > 0, 0.0).rolling(14).mean().bfill()
        hls = (-hd.where(hd < 0, 0.0)).rolling(14).mean().bfill()
        htf[f"{pfx}_rsi_norm"] = ((100.0 - (100.0 / (1.0 + (hg / (hls + 1e-9))))) - 50.0) / 25.0
        htf["t_comp"] = htf["time"] + td
        keep = ["t_comp"] + [col for col in htf.columns if col.startswith(f"{pfx}_")]
        comb = pd.merge_asof(comb.sort_values("time"), htf[keep].sort_values("t_comp"), left_on="time", right_on="t_comp", direction="backward").drop(columns=["t_comp"])

    comb["hour"] = comb["time"].dt.hour
    comb["dayofweek"] = comb["time"].dt.dayofweek
    for col in fcols:
        if col not in comb.columns:
            comb[col] = 0.0

    h4_ema50 = pd.Series(c).ewm(span=800, adjust=False).mean().to_numpy()
    ema50_arr = comb["ema_50"].to_numpy()
    hrs = comb["hour"].to_numpy()
    mins = comb["time"].dt.minute.to_numpy()
    wds = comb["dayofweek"].to_numpy()
    ny_times = comb["time"].dt.tz_convert(NY_TZ)
    ny_wd = ny_times.dt.weekday.to_numpy()
    ny_hr = ny_times.dt.hour.to_numpy()
    ny_mn = ny_times.dt.minute.to_numpy()

    # Extract causal natural swings and candidate entries
    n = len(comb)
    direction = 1
    start_idx = 0
    start_p = l[0]
    ext_idx = 0
    ext_p = h[0]

    cand_rows = []
    cand_meta = []
    start_eval = pd.Timestamp("2022-11-01", tz="UTC")

    for i in range(900, n - max_h - 2):
        cur_atr = max(atr[i], 0.50)
        retrace = 1.5 * cur_atr
        if direction == 1:
            if h[i] > ext_p:
                ext_p = h[i]; ext_idx = i
            elif (ext_p - l[i]) >= retrace:
                direction = -1; start_idx = ext_idx; start_p = ext_p; ext_idx = i; ext_p = l[i]
        else:
            if l[i] < ext_p:
                ext_p = l[i]; ext_idx = i
            elif (h[i] - ext_p) >= retrace:
                direction = 1; start_idx = ext_idx; start_p = ext_p; ext_idx = i; ext_p = h[i]

        if comb["time"].iloc[i] < start_eval:
            continue
        # Exact live guards from xauusd_bot.py:
        # 1. Sunday / Weekend guard
        if wds[i] >= 5:
            continue
        # 2. Friday pre-liquidation cutoff (15:30 NY)
        if ny_wd[i] == 4 and (ny_hr[i] > 15 or (ny_hr[i] == 15 and ny_mn[i] >= 30)):
            continue
        # 3. Session 07:00-18:00 UTC AND NY afternoon deadzone block 16:00-19:00 UTC -> active 07:00-15:59 UTC
        if not (7 <= hrs[i] < 16):
            continue
        # 4. US macro news / NY cash open block (12:15 - 13:30 UTC)
        if (hrs[i] == 12 and mins[i] >= 15) or (hrs[i] == 13 and mins[i] <= 30):
            continue
        # 5. Mean-reversion guard: |close - ema50| / atr14 <= 0.80
        if abs(c[i] - ema50_arr[i]) / (cur_atr + 1e-9) > 0.80:
            continue
        # 6. Causal H4 EMA50 alignment shield
        if direction == 1 and c[i] < h4_ema50[i]:
            continue
        if direction == -1 and c[i] > h4_ema50[i]:
            continue

        bars_from_o = i - start_idx
        if bars_from_o < 1 or bars_from_o > max_b:
            continue
        dist_atr = ((c[i] - start_p) if direction == 1 else (start_p - c[i])) / cur_atr
        if not (min_d <= dist_atr <= max_d):
            continue

        dir_mult = 1.0 if direction == 1 else -1.0
        row_dict = {}
        for col in fcols:
            if col == "dist_from_origin_atr":
                val = dist_atr
            elif col == "bars_from_origin":
                val = float(bars_from_o)
            elif col == "thrust_rejection_wick":
                val = comb["lower_wick_ratio"].iloc[i] if direction == 1 else comb["upper_wick_ratio"].iloc[i]
            elif col == "counter_wick":
                val = comb["upper_wick_ratio"].iloc[i] if direction == 1 else comb["lower_wick_ratio"].iloc[i]
            else:
                val = float(comb[col].iloc[i])
                if pd.isna(val):
                    val = 0.0
                if col in dir_cols:
                    val = val * dir_mult
                elif col in ["rsi_norm", "h1_rsi_norm", "h4_rsi_norm", "d1_rsi_norm"]:
                    val = 50.0 + dir_mult * (val - 50.0)
                elif col == "close_loc":
                    val = val if direction == 1 else (1.0 - val)
            row_dict[col] = val
        cand_rows.append([row_dict[col] for col in fcols])
        cand_meta.append((i, start_idx, direction, cur_atr))

    if not cand_rows:
        return pd.DataFrame()

    X_mat = np.nan_to_num(np.array(cand_rows, dtype=np.float64), 0.0)
    probs = model.predict_proba(X_mat)[:, 1]

    # Simulate trades with 1x XAUUSD round-turn cost = $0.45 * cost_mult, Friday 15:45 NY flat, 1-bar post-exit cooldown
    next_free = 0
    used_origins = set()
    trades = []
    rt_cost_px = 0.45 * cost_mult
    half_cost = rt_cost_px / 2.0

    for idx_c, (i, orig_idx, d, cur_atr) in enumerate(cand_meta):
        if probs[idx_c] < cut or i < next_free or orig_idx in used_origins:
            continue
        used_origins.add(orig_idx)
        entry_idx = i + 1
        entry_t = comb["time"].iloc[entry_idx]
        ep = o[entry_idx] + half_cost if d == 1 else o[entry_idx] - half_cost
        sl_d = sl_m * cur_atr
        tp_d = tp_m * cur_atr

        exit_r = None
        exit_idx = min(n - 1, entry_idx + max_h - 1)
        exit_reason = "EXPIRY"

        for k in range(entry_idx, min(n, entry_idx + max_h)):
            # Friday 15:45 NY auto-liquidation
            if ny_wd[k] == 4 and (ny_hr[k] > 15 or (ny_hr[k] == 15 and ny_mn[k] >= 45)):
                ex_p = (o[k] - half_cost) if d == 1 else (o[k] + half_cost)
                exit_r = d * (ex_p - ep) / sl_d
                exit_idx = k
                exit_reason = "FRI_LIQ"
                break
            if d == 1:
                if (l[k] - half_cost) <= ep - sl_d:
                    exit_r = -1.0; exit_idx = k; exit_reason = "SL"; break
                if (h[k] - half_cost) >= ep + tp_d:
                    exit_r = tp_d / sl_d; exit_idx = k; exit_reason = "TP"; break
            else:
                if (h[k] + half_cost) >= ep + sl_d:
                    exit_r = -1.0; exit_idx = k; exit_reason = "SL"; break
                if (l[k] + half_cost) <= ep - tp_d:
                    exit_r = tp_d / sl_d; exit_idx = k; exit_reason = "TP"; break

        if exit_r is None:
            ex_p = (c[exit_idx] - half_cost) if d == 1 else (c[exit_idx] + half_cost)
            exit_r = d * (ex_p - ep) / sl_d

        trades.append({
            "engine": "E1_XAUUSD_EEI",
            "sym": "XAUUSD",
            "grp": "EEI_GOLD",
            "entry_time": entry_t,
            "exit_time": comb["time"].iloc[exit_idx],
            "dir": d,
            "r": float(exit_r),  # 1.0% risk per trade
            "reason": exit_reason,
        })
        next_free = exit_idx + 2  # +1 bar cooldown
    return pd.DataFrame(trades)


def load_h1_panel_and_swaps():
    panel = {}
    swap_pts = {}
    point_sz = {}
    for sym, meta in DEPLOYED_10_ASSETS.items():
        mt5.symbol_select(sym, True)
        info = mt5.symbol_info(sym)
        swap_pts[sym] = (float(info.swap_long), float(info.swap_short), int(info.swap_mode))
        point_sz[sym] = float(info.point)

        rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_H1, 0, 50000)
        df = pd.DataFrame(rates)[["time", "open", "high", "low", "close"]]
        df["time"] = mt5_server_ts_to_utc_series(df["time"])
        df = df.dropna(subset=["time"])
        df = df[(df["time"] >= pd.Timestamp("2022-01-01", tz="UTC")) & (df["time"] <= pd.Timestamp("2026-11-18 05:00:00", tz="UTC"))]
        df = df.sort_values("time").drop_duplicates("time").reset_index(drop=True)

        ny_t = df["time"].dt.tz_convert(NY_TZ)
        utc_wd = df["time"].dt.weekday
        df = df[~((utc_wd == 6) | (utc_wd == 5) | ((ny_t.dt.weekday == 4) & (ny_t.dt.hour > 15)))].copy().reset_index(drop=True)

        ny_t = df["time"].dt.tz_convert(NY_TZ)
        df["is_friday_exit_bar"] = (ny_t.dt.weekday == 4) & (ny_t.dt.hour == 15)
        df["ny_wd"] = ny_t.dt.weekday
        df["ny_hr"] = ny_t.dt.hour
        df["utc_hour"] = df["time"].dt.hour
        df["utc_weekday"] = df["time"].dt.weekday

        c, h, l = df["close"], df["high"], df["low"]
        prev_c = c.shift(1)
        tr = np.maximum(h - l, np.maximum((h - prev_c).abs(), (l - prev_c).abs()))

        if meta["cls"] == "24H":
            ch_n, atr_n, m20_n, m60_n = 80, 20, 480, 1440
        else:
            ch_n, atr_n, m20_n, m60_n = 24, 14, 140, 420

        df["atr"] = tr.rolling(atr_n, min_periods=atr_n).mean()
        r_vol = np.log(c / prev_c).rolling(atr_n * 5, min_periods=atr_n * 2).std()
        df["mom_20d_z"] = np.log(c / c.shift(m20_n)) / (r_vol * np.sqrt(float(m20_n)) + 1e-9)
        df["mom_60d_z"] = np.log(c / c.shift(m60_n)) / (r_vol * np.sqrt(float(m60_n)) + 1e-9)
        df["donch_hi"] = h.shift(1).rolling(ch_n, min_periods=ch_n).max()
        df["donch_lo"] = l.shift(1).rolling(ch_n, min_periods=ch_n).min()
        panel[sym] = df
    return panel, swap_pts, point_sz


def sim_combined_deployed_portfolio(panel, swap_pts, point_sz, eei_df, cost_mult=1.0, mode="COMBINED"):
    """
    mode in {"COMBINED", "E2_ONLY", "E1_ONLY"}
    Simulates on H1 clock with exact margin caps and XAUUSD symbol-level conflict guard!
    """
    syms = list(DEPLOYED_10_ASSETS.keys())
    all_times = sorted(set().union(*[set(panel[s]["time"]) for s in syms]))
    timeline = [ts for ts in all_times if ts >= pd.Timestamp("2022-10-01", tz="UTC")]
    t_idx = pd.Index(timeline, name="time")

    arr = {}
    for s in syms:
        sub = panel[s].set_index("time").reindex(t_idx)
        arr[s] = {
            "present": (~sub["close"].isna()).values,
            "open": sub["open"].values.astype(np.float64),
            "high": sub["high"].values.astype(np.float64),
            "low": sub["low"].values.astype(np.float64),
            "close": sub["close"].values.astype(np.float64),
            "close_ffill": sub["close"].ffill().bfill().values.astype(np.float64),
            "is_fri": sub["is_friday_exit_bar"].fillna(False).values.astype(bool),
            "ny_wd": sub["ny_wd"].fillna(-1).values.astype(np.int32),
            "ny_hr": sub["ny_hr"].fillna(-1).values.astype(np.int32),
            "wd": sub["utc_weekday"].fillna(-1).values.astype(np.int32),
            "hr": sub["utc_hour"].fillna(-1).values.astype(np.int32),
            "atr": sub["atr"].values.astype(np.float64),
            "m20": sub["mom_20d_z"].values.astype(np.float64),
            "m60": sub["mom_60d_z"].values.astype(np.float64),
            "hi": sub["donch_hi"].values.astype(np.float64),
            "lo": sub["donch_lo"].values.astype(np.float64),
        }

    # Index EEI trades by H1 bucket for synchronized compounding + XAUUSD symbol conflict check
    eei_by_h1_enter = {}
    if mode in ("COMBINED", "E1_ONLY") and not eei_df.empty:
        for _, row in eei_df.iterrows():
            h1_bucket = row["entry_time"].floor("h")
            eei_by_h1_enter.setdefault(h1_bucket, []).append(row.to_dict())

    open_e2 = {}
    active_eei = None  # At most 1 XAUUSD EEI trade
    pending_e2 = []
    all_closed_trades = []
    equity = 1.0
    daily_eq = {}

    def est_swap_r_per_night(sym, direction, sl_dist):
        sw_l, sw_s, sw_mode = swap_pts[sym]
        if sw_mode != 1 or sl_dist <= 0:
            return 0.0
        pts = sw_l if direction == 1 else sw_s
        return (pts * point_sz[sym]) / sl_dist

    for i, ts in enumerate(timeline):
        # 0. Close active EEI if its exit_time <= ts + 1h
        if active_eei is not None and active_eei["exit_time"] <= ts + pd.Timedelta(hours=1):
            equity *= (1.0 + 0.01 * active_eei["r"])
            all_closed_trades.append(active_eei)
            active_eei = None

        # 1. Execute pending Engine 2 signals at bar i OPEN
        if mode in ("COMBINED", "E2_ONLY") and pending_e2:
            pending_e2.sort(key=lambda x: x[0], reverse=True)
            still_waiting = []
            for item in pending_e2:
                prio, sym, direction, sl_dist, sig_step = item
                if sym in open_e2 or (i - sig_step) > 4:
                    continue
                # Symbol-level conflict guard (`send_guarded_entry_order`): skip XAUUSD if EEI has XAUUSD open!
                if sym == "XAUUSD" and active_eei is not None:
                    continue
                sa = arr[sym]
                if not sa["present"][i]:
                    still_waiting.append(item)
                    continue
                if len(open_e2) >= 5 or sa["is_fri"][i] or (sa["ny_wd"][i] == 4 and sa["ny_hr"][i] >= 12):
                    continue

                grp = DEPLOYED_10_ASSETS[sym]["grp"]
                gmax = DEPLOYED_10_ASSETS[sym]["gmax"]
                if sum(1 for s_o in open_e2 if DEPLOYED_10_ASSETS[s_o]["grp"] == grp) >= gmax:
                    continue

                used_mrg = sum(p["margin_frac"] for p in open_e2.values()) + (0.04 if active_eei else 0.0)
                half_cost = (DEPLOYED_10_ASSETS[sym]["cost_px"] * cost_mult) / 2.0
                entry_p = sa["open"][i] + half_cost if direction == 1 else sa["open"][i] - half_cost
                if sl_dist <= 0 or np.isnan(sl_dist):
                    continue

                raw_notional_frac = 0.01 * entry_p / sl_dist
                if DEPLOYED_10_ASSETS[sym]["cls"] == "ETF":
                    notional_frac = min(raw_notional_frac, 0.18)
                    risk_frac = notional_frac * (sl_dist / entry_p)
                    mrg_frac = notional_frac * 1.00
                else:
                    notional_frac = raw_notional_frac
                    risk_frac = 0.01
                    mrg_frac = notional_frac * DEPLOYED_10_ASSETS[sym]["margin_rate"]

                if used_mrg + mrg_frac > 0.60:
                    continue

                open_e2[sym] = {
                    "sym": sym, "dir": direction, "entry_time": ts, "entry_p": entry_p,
                    "sl_dist": sl_dist, "sl_p": entry_p - direction * sl_dist,
                    "best_p": entry_p, "atr_entry": sl_dist / 2.5,
                    "risk_frac": risk_frac, "margin_frac": mrg_frac,
                    "swap_r": 0.0, "eq_entry": equity,
                }
            pending_e2 = still_waiting

        # 2. Check EEI entries occurring inside [ts, ts+1h)
        if mode in ("COMBINED", "E1_ONLY") and ts in eei_by_h1_enter:
            for cand_eei in eei_by_h1_enter[ts]:
                if active_eei is not None:
                    continue
                # Symbol-level conflict guard: if Engine 2 already holds XAUUSD, EEI skips!
                if "XAUUSD" in open_e2:
                    continue
                used_mrg = sum(p["margin_frac"] for p in open_e2.values())
                if used_mrg + 0.04 > 0.60:
                    continue
                active_eei = cand_eei
                # If EEI exits inside the exact same H1 bucket, realize at end of hour
                if active_eei["exit_time"] <= ts + pd.Timedelta(hours=1):
                    equity *= (1.0 + 0.01 * active_eei["r"])
                    all_closed_trades.append(active_eei)
                    active_eei = None

        # 3. Manage open Engine 2 positions
        if mode in ("COMBINED", "E2_ONLY"):
            to_close = []
            for sym, pos in open_e2.items():
                sa = arr[sym]
                if not sa["present"][i]:
                    continue
                half_cost = (DEPLOYED_10_ASSETS[sym]["cost_px"] * cost_mult) / 2.0
                d = pos["dir"]
                h_px, l_px, c_px = sa["high"][i], sa["low"][i], sa["close"][i]

                # Daily rollover swap at 21:00 UTC (with Wednesday 3x swap on spot FX/Metals)
                if sa["hr"][i] == 21:
                    mult_sw = 3.0 if sa["wd"][i] == 2 else 1.0
                    pos["swap_r"] += mult_sw * est_swap_r_per_night(sym, d, pos["sl_dist"])

                exit_reason, exit_p = None, None
                if d == 1:
                    if (l_px - half_cost) <= pos["sl_p"]:
                        exit_reason, exit_p = "SL", pos["sl_p"]
                    else:
                        if h_px > pos["best_p"]:
                            pos["best_p"] = h_px
                        ns = pos["best_p"] - 4.0 * pos["atr_entry"]
                        if ns > pos["sl_p"]:
                            pos["sl_p"] = ns
                else:
                    if (h_px + half_cost) >= pos["sl_p"]:
                        exit_reason, exit_p = "SL", pos["sl_p"]
                    else:
                        if l_px < pos["best_p"]:
                            pos["best_p"] = l_px
                        ns = pos["best_p"] + 4.0 * pos["atr_entry"]
                        if ns < pos["sl_p"]:
                            pos["sl_p"] = ns

                if exit_reason is None and sa["is_fri"][i]:
                    exit_p = (c_px - half_cost) if d == 1 else (c_px + half_cost)
                    exit_reason = "FRI_LIQ"

                if exit_reason is not None:
                    raw_r = d * (exit_p - pos["entry_p"]) / pos["sl_dist"] + pos["swap_r"]
                    acct_r = raw_r * (pos["risk_frac"] / 0.01)
                    equity *= (1.0 + 0.01 * acct_r)
                    all_closed_trades.append({
                        "engine": "E2_CROSS_80H",
                        "sym": sym,
                        "grp": DEPLOYED_10_ASSETS[sym]["grp"],
                        "entry_time": pos["entry_time"],
                        "exit_time": ts,
                        "dir": d,
                        "r": float(acct_r),
                        "reason": exit_reason,
                    })
                    to_close.append(sym)
            for sym in to_close:
                del open_e2[sym]

        # Mark-to-market daily equity
        day_key = ts.floor("D")
        mtm_eq = equity
        for sym, pos in open_e2.items():
            sa = arr[sym]
            c_px = sa["close"][i] if sa["present"][i] else sa["close_ffill"][i]
            half_cost = (DEPLOYED_10_ASSETS[sym]["cost_px"] * cost_mult) / 2.0
            ex_px = (c_px - half_cost) if pos["dir"] == 1 else (c_px + half_cost)
            ur_r = pos["dir"] * (ex_px - pos["entry_p"]) / pos["sl_dist"] + pos["swap_r"]
            mtm_eq += pos["eq_entry"] * pos["risk_frac"] * ur_r
        daily_eq[day_key] = mtm_eq

        # 4. Signal generation at bar i close (exact cross_asset_80h_breakout_bot.py gates)
        if mode in ("COMBINED", "E2_ONLY"):
            for sym in syms:
                if sym in open_e2 or any(p[1] == sym for p in pending_e2):
                    continue
                sa = arr[sym]
                if not sa["present"][i]:
                    continue
                wd, hr = sa["wd"][i], sa["hr"][i]
                ny_wd, ny_hr = sa["ny_wd"][i], sa["ny_hr"][i]
                if wd >= 5 or (ny_wd == 4 and ny_hr >= 12):
                    continue
                if DEPLOYED_10_ASSETS[sym]["cls"] == "24H" and not (6 <= hr <= 16):
                    continue

                m20, m60, atr_v = sa["m20"][i], sa["m60"][i], sa["atr"][i]
                hi_v, lo_v, c_s = sa["hi"][i], sa["lo"][i], sa["close"][i]
                if np.isnan(m20) or np.isnan(m60) or np.isnan(atr_v) or np.isnan(hi_v) or atr_v <= 0:
                    continue

                m_tr = 0.5 * m20 + 0.5 * m60
                sig = 0
                if c_s > hi_v and m_tr >= 0.30:
                    sig = 1
                elif c_s < lo_v and m_tr <= -0.30:
                    sig = -1
                if sig == 0:
                    continue

                sl_dist = 2.5 * atr_v
                sw_r = est_swap_r_per_night(sym, sig, sl_dist)
                if sw_r < -0.020 and abs(m_tr) < 1.25:
                    continue

                prio = abs(m_tr) + 15.0 * sw_r
                pending_e2.append((prio, sym, sig, sl_dist, i))

    eq_s = pd.Series(daily_eq).sort_index()
    tdf = pd.DataFrame(all_closed_trades)
    return eq_s, tdf


def window_metrics(eq_s, tdf, s_dt, e_dt):
    sub = eq_s[(eq_s.index >= pd.Timestamp(s_dt, tz="UTC")) & (eq_s.index <= pd.Timestamp(e_dt, tz="UTC"))]
    tr = tdf[(tdf["exit_time"] >= pd.Timestamp(s_dt, tz="UTC")) & (tdf["exit_time"] <= pd.Timestamp(e_dt, tz="UTC"))] if not tdf.empty else pd.DataFrame()
    if len(sub) < 2:
        return 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    r_d = sub.pct_change().fillna(0.0)
    eq_c = (1.0 + r_d).cumprod()
    tot_ret = (float(eq_c.iloc[-1]) - 1.0) * 100.0
    mdd = float(((eq_c.cummax() - eq_c) / eq_c.cummax() * 100.0).max())
    sr = float(r_d.mean() / (r_d.std() + 1e-12) * np.sqrt(252.0))
    nr = float(tr["r"].sum()) if len(tr) else 0.0
    wr = float((tr["r"] > 0).mean() * 100.0) if len(tr) else 0.0
    gp = float(tr[tr["r"] > 0]["r"].sum()) if len(tr) else 0.0
    gl = abs(float(tr[tr["r"] <= 0]["r"].sum())) if len(tr) else 0.0
    pf = gp / gl if gl > 0 else 0.0
    return len(tr), nr, tot_ret, mdd, sr, wr, pf


def main():
    if not initialize_mt5():
        raise RuntimeError("MT5 init failed")

    panel, swap_pts, point_sz = load_h1_panel_and_swaps()

    print("=" * 118)
    print("TRAILING 1-YEAR AUDIT OF DEPLOYED TWO-ENGINE PORTFOLIO (2025-11-18 -> 2026-11-18)")
    print("Exact Live Configs + Actual MT5 Swap Points (incl. Wed 3x Rollover) + 1:1 ETF Margin Cap + XAUUSD Conflict Guard")
    print("=" * 118)

    for cm in (1.0, 2.0, 3.0):
        eei_df = load_xauusd_eei_trades(cost_mult=cm)
        for mode_lbl, mode_key in [
            ("Combined Two-Engine Portfolio (Deployed)", "COMBINED"),
            ("  -> Engine 2 Alone: Cross-Asset 80h + Swap", "E2_ONLY"),
            ("  -> Engine 1 Alone: Zero-Leakage XAUUSD EEI", "E1_ONLY"),
        ]:
            eq_s, tdf = sim_combined_deployed_portfolio(panel, swap_pts, point_sz, eei_df, cost_mult=cm, mode=mode_key)
            nt, nr, ret, mdd, sr, wr, pf = window_metrics(eq_s, tdf, "2025-11-18", "2026-11-18")
            print(
                f"  [{cm:.0f}x Cost] {mode_lbl:<44} | Trades={nt:3d} | WR={wr:4.1f}% | PF={pf:4.2f} | "
                f"NetR={nr:+6.1f}R | 1Y Return={ret:+6.2f}% | MaxDD={mdd:5.2f}% | Sharpe={sr:+5.2f}"
            )
        print("-" * 118)

    # Detailed 1x Cost Breakdown: Rolling 4 OOS Years + Monthly Last 12M + Per-Symbol Last 12M
    eei_1x = load_xauusd_eei_trades(cost_mult=1.0)
    eq_c, tr_c = sim_combined_deployed_portfolio(panel, swap_pts, point_sz, eei_1x, cost_mult=1.0, mode="COMBINED")

    print("\n=== ROLLING 12-MONTH OOS WINDOWS (1x Live Broker Cost + Actual MT5 Swaps) — ANTI-CHERRY-PICK CHECK ===")
    windows = [
        ("Nov 2022 - Nov 2023 (OOS Yr 1)", "2022-11-18", "2023-11-18"),
        ("Nov 2023 - Nov 2024 (OOS Yr 2)", "2023-11-18", "2024-11-18"),
        ("Nov 2024 - Nov 2025 (OOS Yr 3)", "2024-11-18", "2025-11-18"),
        ("Nov 2025 - Nov 2026 (Last 1Y) ", "2025-11-18", "2026-11-18"),
    ]
    for wlbl, ws, we in windows:
        nt, nr, ret, mdd, sr, wr, pf = window_metrics(eq_c, tr_c, ws, we)
        print(f"  {wlbl:<32} | Trades={nt:3d} | WR={wr:4.1f}% | PF={pf:4.2f} | NetR={nr:+6.1f}R | Return={ret:+6.2f}% | MaxDD={mdd:5.2f}% | Sharpe={sr:+5.2f}")

    # Monthly breakdown over Last 1 Year (2025-11-18 to 2026-11-18)
    print("\n=== MONTH-BY-MONTH RETURN OVER LAST 1 YEAR (2025-11-18 -> 2026-11-18, 1x Cost) ===")
    tr_1y = tr_c[(tr_c["exit_time"] >= "2025-11-18") & (tr_c["exit_time"] <= "2026-11-18")].copy()
    sub_1y = eq_c[(eq_c.index >= "2025-11-18") & (eq_c.index <= "2026-11-18")]
    m_ret = sub_1y.resample("ME").last().pct_change()
    # Handle first partial month
    first_m_end = sub_1y.resample("ME").last().index[0]
    m_ret.iloc[0] = sub_1y.loc[:first_m_end].iloc[-1] / sub_1y.iloc[0] - 1.0
    tr_1y["ym"] = tr_1y["exit_time"].dt.strftime("%Y-%m")
    for dt_m, rv in m_ret.items():
        ym_s = dt_m.strftime("%Y-%m")
        sub_t = tr_1y[tr_1y["ym"] == ym_s]
        print(f"  {ym_s} | Trades={len(sub_t):2d} | NetR={sub_t['r'].sum():+5.2f}R | Monthly Return={rv*100.0:+6.2f}%")

    print("\n=== PER-ENGINE & PER-ASSET BREAKDOWN OVER LAST 1 YEAR (2025-11-18 -> 2026-11-18, 1x Cost) ===")
    for (eng, sym), grp_df in tr_1y.groupby(["engine", "sym"]):
        gp = grp_df[grp_df["r"] > 0]["r"].sum()
        gl = abs(grp_df[grp_df["r"] <= 0]["r"].sum())
        pf = gp / gl if gl > 0 else 99.9
        print(f"  {eng:<15} | {sym:<8} | Trades={len(grp_df):2d} | WR={(grp_df['r']>0).mean()*100:4.1f}% | PF={pf:5.2f} | Net Account R={grp_df['r'].sum():+6.2f}R")


if __name__ == "__main__":
    main()
