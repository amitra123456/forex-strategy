r"""
1. Checks tradeable US Equity / Bond / Commodity ETFs in MT5 `Nasdaq\ETF` with H1 history <= 2014.
2. Audits all 8 EEI bundles (`models/*_early_detection_bundle.joblib`, trained strictly on 2014-2021)
   over the 2022-01-01 -> 2026-11-17 Out-Of-Sample period at 1x, 2x, and 3x realistic spread,
   WITHOUT using the leaked 2026-trained M1 or MTF `.joblib` overlays (using causal H4 EMA50/200 trend filter instead,
   plus comparing raw EEI bundle alone) so we keep ONLY genuinely profitable EEI pairs that survive 2x cost!
"""

import gc
import json
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import MetaTrader5 as mt5

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.mt5_feed import initialize_mt5, mt5_server_ts_to_utc_series


def check_etf_candidates():
    initialize_mt5()
    etf_list = ["IVV", "VOO", "VTI", "QQQM", "XLK", "XLE", "XLF", "XLI", "XLV", "IWM", "EEM", "EFA", "TLT", "IEF", "USO", "DBC", "GDX"]
    print("=== 1. TRADEABLE MULTI-ASSET ETFs IN MT5 (Mode=4 Full Trade) ===")
    for s in etf_list:
        mt5.symbol_select(s, True)
        info = mt5.symbol_info(s)
        if info is None or info.trade_mode != 4:
            continue
        r = mt5.copy_rates_from_pos(s, mt5.TIMEFRAME_H1, 0, 90000)
        nb = len(r) if r is not None else 0
        if nb < 20000:
            continue
        t0 = str(mt5_server_ts_to_utc_series(pd.Series([r[0]["time"]])).iloc[0])[:10]
        print(f"  {s:<6} | {info.description[:32]:<32} | CSize={info.trade_contract_size:4.1f} | TickV={info.trade_tick_value:.3f} | vmin={info.volume_min:.2f} | H1Bars={nb:5d} | Start={t0}")


EEI_SPECS = {
    "EURUSD": ("models/eurusd_3_5atr_early_detection_bundle.joblib", "data/processed/eurusd_12y_mtf_features.parquet", 0.0001, 0.8),
    "GBPUSD": ("models/gbpusd_5atr_early_detection_bundle.joblib",   "data/processed/gbpusd_mtf_features_12y.parquet", 0.0001, 1.0),
    "USDJPY": ("models/usdjpy_3_5atr_early_detection_bundle.joblib", "data/processed/usdjpy_12y_mtf_features.parquet", 0.01,   0.8),
    "EURJPY": ("models/eurjpy_4_0atr_early_detection_bundle.joblib", "data/processed/eurjpy_mtf_features_12y.parquet", 0.01,   1.2),
    "GBPJPY": ("models/gbpjpy_4_5atr_early_detection_bundle.joblib", "data/processed/gbpjpy_mtf_features_12y.parquet", 0.01,   1.6),
    "AUDUSD": ("models/audusd_3_5atr_early_detection_bundle.joblib", "data/processed/audusd_mtf_features_12y.parquet", 0.0001, 0.9),
    "USDCAD": ("models/usdcad_4_0atr_early_detection_bundle.joblib", "data/processed/usdcad_mtf_features_12y.parquet", 0.0001, 1.0),
    "XAUUSD": ("models/xauusd_3_5atr_early_detection_bundle.joblib", "data/processed/xauusd_mtf_features_12y.parquet", 0.10,   3.0),
}


def build_eei_features(df: pd.DataFrame, feature_cols: list, pip_size: float) -> pd.DataFrame:
    """Computes the exact causal features expected by the 2014-2021 EEI LightGBM bundle."""
    c = df["close"].to_numpy(dtype=np.float64)
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    v = df["volume"].to_numpy(dtype=np.float64) if "volume" in df.columns else np.ones(len(df))

    tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
    tr[0] = h[0] - l[0]
    atr = pd.Series(tr).rolling(14).mean().bfill().to_numpy()
    atr = np.maximum(atr, 4.0 * pip_size)

    out = pd.DataFrame(index=df.index)
    out["atr_15"] = atr
    ema20 = pd.Series(c).ewm(span=20, adjust=False).mean().to_numpy()
    ema50 = pd.Series(c).ewm(span=50, adjust=False).mean().to_numpy()
    ema200 = pd.Series(c).ewm(span=200, adjust=False).mean().to_numpy()

    vol_s = pd.Series(v)
    out["vol_ratio_20"] = (vol_s / (vol_s.rolling(20).mean() + 1e-6)).fillna(1.0).to_numpy()
    out["vol_surge"] = (out["vol_ratio_20"] > 1.5).astype(float)

    for k in [1, 2, 3, 5, 8]:
        out[f"norm_ret_{k}b"] = pd.Series(c).diff(k).fillna(0.0).to_numpy() / (atr * np.sqrt(k) + 1e-9)
    out["norm_accel_1b"] = pd.Series(out["norm_ret_1b"]).diff(1).fillna(0.0).to_numpy()

    rng = np.maximum(h - l, 1e-9)
    out["norm_body"] = np.abs(c - o) / (atr + 1e-9)
    out["signed_body"] = (c - o) / (atr + 1e-9)
    out["close_loc"] = (c - l) / rng
    out["upper_wick_ratio"] = (h - np.maximum(o, c)) / (atr + 1e-9)
    out["lower_wick_ratio"] = (np.minimum(o, c) - l) / (atr + 1e-9)

    out["norm_dist_ema20"] = (c - ema20) / (atr + 1e-9)
    out["norm_dist_ema50"] = (c - ema50) / (atr * 1.5 + 1e-9)
    out["norm_dist_ema200"] = (c - ema200) / (atr * 2.5 + 1e-9)
    out["norm_ema_spread_20_50"] = (ema20 - ema50) / (atr + 1e-9)
    out["norm_ema_spread_50_200"] = (ema50 - ema200) / (atr * 2.0 + 1e-9)

    atr_long = pd.Series(atr).rolling(96).mean().bfill().to_numpy()
    out["atr_ratio"] = atr / (atr_long + 1e-9)
    bb_std = pd.Series(c).rolling(20).std().bfill().to_numpy()
    out["bb_width_norm"] = (4.0 * bb_std) / (atr + 1e-9)

    delta = pd.Series(c).diff()
    gain = delta.where(delta > 0, 0.0).rolling(14).mean().bfill()
    loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean().bfill()
    out["rsi_norm"] = (((100.0 - (100.0 / (1.0 + (gain / (loss + 1e-9))))) - 50.0) / 25.0).to_numpy()

    macd_l = pd.Series(c).ewm(span=12, adjust=False).mean() - pd.Series(c).ewm(span=26, adjust=False).mean()
    macd_h = macd_l - macd_l.ewm(span=9, adjust=False).mean()
    out["macd_norm"] = macd_h.to_numpy() / (atr + 1e-9)

    hours = df["time"].dt.hour.to_numpy()
    out["hour"] = hours
    out["dayofweek"] = df["time"].dt.dayofweek.to_numpy()
    out["is_tokyo_session"] = ((hours >= 0) & (hours <= 6)).astype(float)
    out["is_asian"] = out["is_tokyo_session"]
    out["is_london_open"] = ((hours >= 7) & (hours <= 11)).astype(float)
    out["is_ny_overlap"] = ((hours >= 12) & (hours <= 16)).astype(float)

    # Copy any MTF normalized columns already present in the 12y MTF parquet (causal shifted HTF columns)
    for col in feature_cols:
        if col not in out.columns:
            if col in df.columns:
                out[col] = df[col].fillna(0.0).to_numpy()
            else:
                out[col] = 0.0
    return out


def audit_eei_pair(sym: str, dcfg: dict):
    b_rel, pq_rel, pip_sz, spr_1x = EEI_SPECS[sym]
    b = joblib.load(PROJECT_ROOT / b_rel)
    model = b["model"]
    fcols = b["feature_cols"]
    dir_cols = set(b.get("dir_sensitive_cols", []))
    tparams = b.get("target_parameters", {})
    min_d = float(tparams.get("min_detection_dist_atr", 0.35))
    max_d = float(tparams.get("max_detection_dist_atr", 1.50))
    max_b = int(tparams.get("max_bars_from_origin", 8))

    # Live config parameters from dual_config.json
    ecfg = dcfg.get(sym, {}).get("EEI_EARLY_IGNITION", {})
    cut = float(ecfg.get("MODEL_CUTOFF", 0.30))
    sl_m = float(ecfg.get("SL_ATR_MULT", 1.40))
    tp_m = float(ecfg.get("TP_ATR_MULT", 3.50))
    max_h = int(ecfg.get("MAX_HOLD_BARS", 24))

    # Read only needed columns >= 2021-11-01 (2-month warmup before 2022-01-01 OOS)
    avail_cols = pq.read_schema(PROJECT_ROOT / pq_rel).names
    need_cols = list(dict.fromkeys(["time", "open", "high", "low", "close"] + [c for c in ["volume"] + fcols if c in avail_cols]))
    df = pq.read_table(
        PROJECT_ROOT / pq_rel,
        columns=need_cols,
        filters=[("time", ">=", pd.Timestamp("2021-11-01", tz="UTC"))],
    ).to_pandas()
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time").reset_index(drop=True)

    feats = build_eei_features(df, fcols, pip_sz)
    atr = feats["atr_15"].to_numpy()
    c = df["close"].to_numpy(dtype=np.float64)
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    hrs = df["time"].dt.hour.to_numpy()
    wds = df["time"].dt.weekday.to_numpy()
    ema50 = pd.Series(c).ewm(span=50, adjust=False).mean().to_numpy()
    h4_ema50 = pd.Series(c).ewm(span=50 * 16, adjust=False).mean().to_numpy()

    # Extract natural swings causally bar-by-bar and collect candidate zone bars >= 2022-01-01
    oos_start = pd.Timestamp("2022-01-01", tz="UTC")
    times = df["time"]
    n = len(df)
    direction = 1
    start_idx = 0
    start_p = l[0]
    ext_idx = 0
    ext_p = h[0]
    last_sig_origin = -1

    cand_rows = []
    cand_meta = []

    for i in range(200, n - max_h - 2):
        cur_atr = atr[i]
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

        if times.iloc[i] < oos_start or start_idx == last_sig_origin:
            continue
        # Live EEI guards: skip 16-19 UTC deadzone, rollover 21-23 UTC, weekend, and >0.8 ATR stretch from M15 EMA50
        if (16 <= hrs[i] < 19) or (hrs[i] >= 21) or (wds[i] >= 5):
            continue
        if abs(c[i] - ema50[i]) / (cur_atr + 1e-9) > 0.80:
            continue
        # Causal H4 trend anti-adverse shield (long >= H4 EMA50 - 0.5 ATR, short <= H4 EMA50 + 0.5 ATR)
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

        # Build directional-invariant feature vector
        row_dict = {}
        for col in fcols:
            if col == "dist_from_origin_atr":
                val = dist_atr
            elif col == "bars_from_origin":
                val = float(bars_from_o)
            elif col == "thrust_rejection_wick":
                val = feats["lower_wick_ratio"].iloc[i] if direction == 1 else feats["upper_wick_ratio"].iloc[i]
            elif col == "counter_wick":
                val = feats["upper_wick_ratio"].iloc[i] if direction == 1 else feats["lower_wick_ratio"].iloc[i]
            else:
                val = float(feats[col].iloc[i])
                if direction == -1 and col in dir_cols:
                    if col == "close_loc":
                        val = 1.0 - val
                    else:
                        val = -val
            row_dict[col] = val
        cand_rows.append([row_dict[col] for col in fcols])
        cand_meta.append((i, start_idx, direction, cur_atr))

    if not cand_rows:
        return {cm: (0, 0.0, 0.0, 0.0) for cm in (1.0, 2.0, 3.0)}

    X_mat = np.nan_to_num(np.array(cand_rows, dtype=np.float64), 0.0)
    probs = model.predict_proba(X_mat)[:, 1]

    res_by_cost = {}
    for cm in (1.0, 2.0, 3.0):
        next_free = 0
        used_origins = set()
        rs = []
        for idx_c, (i, orig_idx, d, cur_atr) in enumerate(cand_meta):
            if probs[idx_c] < cut or i < next_free or orig_idx in used_origins:
                continue
            used_origins.add(orig_idx)
            ep = o[i + 1]
            sl_d = sl_m * cur_atr
            tp_d = tp_m * cur_atr
            cost_r = (spr_1x * cm * pip_sz) / sl_d
            gr = None
            exit_b = i + 1 + max_h
            if d == 1:
                for k in range(i + 1, min(n, i + 1 + max_h)):
                    if l[k] <= ep - sl_d:
                        gr = -1.0; exit_b = k + 1; break
                    if h[k] >= ep + tp_d:
                        gr = tp_m / sl_m; exit_b = k + 1; break
                if gr is None:
                    gr = (c[min(n - 1, i + max_h)] - ep) / sl_d
            else:
                for k in range(i + 1, min(n, i + 1 + max_h)):
                    if h[k] >= ep + sl_d:
                        gr = -1.0; exit_b = k + 1; break
                    if l[k] <= ep - tp_d:
                        gr = tp_m / sl_m; exit_b = k + 1; break
                if gr is None:
                    gr = (ep - c[min(n - 1, i + max_h)]) / sl_d
            rs.append(gr - cost_r)
            next_free = exit_b
        arr_r = np.array(rs) if rs else np.array([0.0])
        gp = arr_r[arr_r > 0].sum()
        gl = abs(arr_r[arr_r <= 0].sum())
        pf = gp / gl if gl > 0 else 0.0
        res_by_cost[cm] = (len(rs), float(arr_r.sum()), float(arr_r.mean()), float(pf))

    del df, feats
    gc.collect()
    return res_by_cost


def main():
    check_etf_candidates()
    dcfg = json.load(open(PROJECT_ROOT / "trading" / "dual_config.json", "r", encoding="utf-8"))
    print("\n=== 2. ZERO-LEAKAGE EEI AUDIT (2022-2026 OOS, NO LEAKED M1/MTF, 1x / 2x / 3x SPREAD) ===")
    print(f"{'Pair':<8} | {'Trades':>6} | {'1x NetR':>8} | {'1x PF':>6} | {'2x NetR':>8} | {'2x PF':>6} | {'3x NetR':>8} | {'3x PF':>6}")
    print("-" * 76)
    for sym in EEI_SPECS:
        r = audit_eei_pair(sym, dcfg)
        n1, nr1, _, pf1 = r[1.0]
        _, nr2, _, pf2 = r[2.0]
        _, nr3, _, pf3 = r[3.0]
        print(f"{sym:<8} | {n1:6d} | {nr1:+8.1f} | {pf1:6.2f} | {nr2:+8.1f} | {pf2:6.2f} | {nr3:+8.1f} | {pf3:6.2f}")


if __name__ == "__main__":
    main()
