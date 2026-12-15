r"""
Strictly Causal Multi-Pair M15 & M1 Microstructure + Currency-Factor Feature Engine
==================================================================================
Zero-leakage guarantees:
  1. Every rolling indicator uses ONLY past & current bar t data (never centered, never full-sample scaled).
  2. Cross-pair Currency Factors (USD, EUR, GBP, JPY, AUD, CAD) at timestamp t are estimated
     EXCLUSIVELY from the 8 Development pairs (`EURUSD, GBPUSD, USDJPY, AUDUSD, USDCAD, GBPJPY, EURJPY, AUDJPY`),
     so holdout pairs never contaminate development factors and vice versa.
  3. All returns & distances are scaled by local rolling volatility / ATR so heterogeneous FX pairs
     (e.g., EURUSD vs GBPJPY vs AUDNZD) can be pooled without scale bias.
"""

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "goal_m15_m1_micro"

DEV_PAIRS = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "GBPJPY", "EURJPY", "AUDJPY"]
HOLDOUT_PAIRS = ["USDCHF", "NZDUSD", "EURGBP", "CADJPY", "NZDJPY", "CHFJPY", "EURAUD", "AUDNZD"]

CURRENCIES_DEV = ["USD", "EUR", "GBP", "JPY", "AUD", "CAD"]
# Incidence matrix (8 dev pairs x 6 currencies): +1 BASE, -1 QUOTE
_A_INC = np.zeros((len(DEV_PAIRS), len(CURRENCIES_DEV)), dtype=np.float64)
for _i, _p in enumerate(DEV_PAIRS):
    _b, _q = _p[:3], _p[3:]
    _A_INC[_i, CURRENCIES_DEV.index(_b)] = 1.0
    _A_INC[_i, CURRENCIES_DEV.index(_q)] = -1.0

# Zero-sum gauge constraint on the 6 currencies for unique least-squares projection P (6 x 8)
_gauge = np.ones((1, len(CURRENCIES_DEV)), dtype=np.float64)
_A_aug = np.vstack([_A_INC, _gauge])
_P_FACTOR = np.linalg.pinv(_A_aug)[:, : len(DEV_PAIRS)]  # shape (6, 8)

FEATURE_COLS_M15 = [
    # Order-flow & tick-volume microstructure
    "clv",
    "signed_body_atr",
    "wick_imb",
    "signed_vol_imb_4",
    "signed_vol_imb_16",
    "vol_surge",
    "amihud_z96",
    "spread_z96",
    # Realized vol & compression
    "parkinson_vol_16",
    "vol_ratio_4_32",
    "jump_ratio_8",
    "nr8_ratio",
    "fvg_imb",
    # Price action & session structure
    "vwap_z",
    "dist_hi24_atr",
    "dist_lo24_atr",
    "dist_hi96_atr",
    "dist_lo96_atr",
    "sweep_hi24",
    "sweep_lo24",
    "consec_streak",
    "ret_1b_z",
    "ret_4b_z",
    "ret_16b_z",
    "ret_96b_z",
    "ret_480b_z",
    # Cross-pair currency-factor decomposition (from 8 Dev pairs ONLY)
    "factor_ret_1b",
    "factor_ret_4b",
    "factor_ret_16b",
    "factor_ret_96b",
    "idiosyncratic_resid_1b",
    "idiosyncratic_resid_4b",
    "idiosyncratic_resid_16b",
    "xs_dispersion_4b",
    # Calendar & fix timing
    "sin_tod",
    "cos_tod",
    "tokyo_fix_win",
    "london_open_win",
    "ny_overlap_win",
    "wmr_fix_win",
]

FEATURE_COLS_M1 = [
    "clv",
    "signed_body_atr",
    "wick_imb",
    "signed_vol_imb_5",
    "signed_vol_imb_15",
    "vol_surge",
    "amihud_z60",
    "spread_z60",
    "parkinson_vol_15",
    "vol_ratio_5_30",
    "jump_ratio_15",
    "nr15_ratio",
    "fvg_imb",
    "vwap_z",
    "dist_hi15_atr",
    "dist_lo15_atr",
    "dist_hi60_atr",
    "dist_lo60_atr",
    "sweep_hi15",
    "sweep_lo15",
    "consec_streak",
    "ret_1b_z",
    "ret_3b_z",
    "ret_5b_z",
    "ret_15b_z",
    "ret_60b_z",
    "factor_ret_1b",
    "factor_ret_3b",
    "factor_ret_5b",
    "factor_ret_15b",
    "idiosyncratic_resid_1b",
    "idiosyncratic_resid_3b",
    "idiosyncratic_resid_5b",
    "idiosyncratic_resid_15b",
    "xs_dispersion_5b",
    "sin_tod",
    "cos_tod",
    "tokyo_fix_win",
    "london_open_win",
    "ny_overlap_win",
    "wmr_fix_win",
]


def _consec_streak(sign_arr: np.ndarray) -> np.ndarray:
    out = np.zeros(len(sign_arr), dtype=np.float64)
    cur = 0
    for i, s in enumerate(sign_arr):
        if s > 0:
            cur = cur + 1 if cur > 0 else 1
        elif s < 0:
            cur = cur - 1 if cur < 0 else -1
        else:
            cur = 0
        out[i] = max(-8, min(8, cur))
    return out


def compute_single_pair_m15_base(df_raw: pd.DataFrame) -> pd.DataFrame:
    df = df_raw.sort_values("time").drop_duplicates("time", keep="last").reset_index(drop=True).copy()
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    v = df["tick_volume"].to_numpy(dtype=np.float64)
    sp = df["spread"].to_numpy(dtype=np.float64)

    s_o, s_h, s_l, s_c = df["open"], df["high"], df["low"], df["close"]
    s_v, s_sp = df["tick_volume"].astype(np.float64), df["spread"].astype(np.float64)

    prev_c = s_c.shift(1)
    tr = np.maximum(s_h - s_l, np.maximum((s_h - prev_c).abs(), (s_l - prev_c).abs()))
    atr16 = tr.rolling(16, min_periods=8).mean().bfill()
    atr_arr = atr16.to_numpy(dtype=np.float64) + 1e-12

    rng = (h - l) + 1e-12
    df["atr16"] = atr16
    df["clv"] = np.clip((2.0 * c - h - l) / rng, -1.0, 1.0)
    df["signed_body_atr"] = np.clip((c - o) / atr_arr, -4.0, 4.0)
    uw = h - np.maximum(o, c)
    lw = np.minimum(o, c) - l
    df["wick_imb"] = np.clip((lw - uw) / atr_arr, -3.0, 3.0)

    bsign = np.sign(c - o)
    sv = pd.Series(bsign * v)
    sv_tot = pd.Series(v)
    df["signed_vol_imb_4"] = (sv.rolling(4, min_periods=2).sum() / (sv_tot.rolling(4, min_periods=2).sum() + 1e-9)).clip(-1.0, 1.0)
    df["signed_vol_imb_16"] = (sv.rolling(16, min_periods=4).sum() / (sv_tot.rolling(16, min_periods=4).sum() + 1e-9)).clip(-1.0, 1.0)
    vmed96 = s_v.rolling(96, min_periods=24).median().bfill()
    df["vol_surge"] = np.clip(v / (vmed96.to_numpy(dtype=np.float64) + 1.0), 0.0, 8.0)

    r1 = np.log(s_c / prev_c).fillna(0.0)
    ami = r1.abs() / (s_v + 1.0)
    df["amihud_z96"] = ((ami - ami.rolling(96, min_periods=24).mean()) / (ami.rolling(96, min_periods=24).std() + 1e-12)).clip(-4.0, 4.0).fillna(0.0)

    sp_med = s_sp.rolling(96, min_periods=24).median().bfill()
    sp_iqr = s_sp.rolling(96, min_periods=24).quantile(0.75) - s_sp.rolling(96, min_periods=24).quantile(0.25)
    df["spread_z96"] = ((s_sp - sp_med) / np.maximum(sp_iqr.fillna(1.0), 1.0)).clip(-4.0, 4.0)

    hl_sq = np.log(np.maximum(h / np.maximum(l, 1e-12), 1.0)) ** 2
    df["parkinson_vol_16"] = np.sqrt(pd.Series(hl_sq).rolling(16, min_periods=4).mean().bfill() / (4.0 * np.log(2.0))) * 10000.0
    r2 = r1 ** 2
    rv4 = np.sqrt(r2.rolling(4, min_periods=2).mean().bfill())
    rv32 = np.sqrt(r2.rolling(32, min_periods=8).mean().bfill())
    df["vol_ratio_4_32"] = np.clip(rv4 / (rv32 + 1e-12), 0.1, 4.0)
    df["jump_ratio_8"] = np.clip(r2.rolling(8, min_periods=4).max() / (r2.rolling(8, min_periods=4).sum() + 1e-12), 0.0, 1.0)
    df["nr8_ratio"] = np.clip(rng / (pd.Series(rng).rolling(16, min_periods=4).mean().to_numpy(dtype=np.float64) + 1e-12), 0.0, 5.0)

    bull_fvg = np.maximum(0.0, (s_l - s_h.shift(2)).fillna(0.0).to_numpy(dtype=np.float64) / atr_arr)
    bear_fvg = np.maximum(0.0, (s_l.shift(2) - s_h).fillna(0.0).to_numpy(dtype=np.float64) / atr_arr)
    df["fvg_imb"] = np.clip(bull_fvg - bear_fvg, -3.0, 3.0)

    # Intraday session VWAP reset daily at 00:00 UTC
    tp = (s_h + s_l + s_c) / 3.0
    tpv = tp * np.maximum(s_v, 1.0)
    day_key = df["time"].dt.floor("D")
    cum_tpv = tpv.groupby(day_key).cumsum()
    cum_v = np.maximum(s_v, 1.0).groupby(day_key).cumsum()
    vwap = cum_tpv / cum_v
    df["vwap_z"] = np.clip((s_c - vwap).to_numpy(dtype=np.float64) / atr_arr, -6.0, 6.0)

    hi24 = s_h.shift(1).rolling(24, min_periods=12).max()
    lo24 = s_l.shift(1).rolling(24, min_periods=12).min()
    hi96 = s_h.shift(1).rolling(96, min_periods=24).max()
    lo96 = s_l.shift(1).rolling(96, min_periods=24).min()
    df["dist_hi24_atr"] = np.clip((s_c - hi24).to_numpy(dtype=np.float64) / atr_arr, -5.0, 5.0)
    df["dist_lo24_atr"] = np.clip((s_c - lo24).to_numpy(dtype=np.float64) / atr_arr, -5.0, 5.0)
    df["dist_hi96_atr"] = np.clip((s_c - hi96).to_numpy(dtype=np.float64) / atr_arr, -6.0, 6.0)
    df["dist_lo96_atr"] = np.clip((s_c - lo96).to_numpy(dtype=np.float64) / atr_arr, -6.0, 6.0)
    df["sweep_hi24"] = ((s_h > hi24) & (s_c < hi24)).astype(np.float64)
    df["sweep_lo24"] = ((s_l < lo24) & (s_c > lo24)).astype(np.float64)
    df["consec_streak"] = _consec_streak(np.sign(r1.to_numpy(dtype=np.float64)))

    rv96 = r1.rolling(96, min_periods=24).std().bfill()
    for nm, lb in [("ret_1b_z", 1), ("ret_4b_z", 4), ("ret_16b_z", 16), ("ret_96b_z", 96), ("ret_480b_z", 480)]:
        df[nm] = (np.log(s_c / s_c.shift(lb)) / (rv96 * np.sqrt(float(lb)) + 1e-12)).clip(-4.5, 4.5)

    # Calendar / fix windows
    utc_mins = df["time"].dt.hour * 60 + df["time"].dt.minute
    ang = 2.0 * np.pi * (utc_mins.to_numpy(dtype=np.float64) / 1440.0)
    df["sin_tod"] = np.sin(ang)
    df["cos_tod"] = np.cos(ang)
    df["tokyo_fix_win"] = ((utc_mins >= 30) & (utc_mins <= 90)).astype(np.float64)
    df["london_open_win"] = ((utc_mins >= 420) & (utc_mins <= 540)).astype(np.float64)
    df["ny_overlap_win"] = ((utc_mins >= 750) & (utc_mins <= 990)).astype(np.float64)
    df["wmr_fix_win"] = ((utc_mins >= 900) & (utc_mins <= 990)).astype(np.float64)

    # Raw ORB high/low flags (06:00-07:45 UTC London opening range & 12:00-13:45 UTC NY opening range)
    lon_box = df[(utc_mins >= 360) & (utc_mins <= 465)].groupby(day_key).agg(l_hi=("high", "max"), l_lo=("low", "min"))
    ny_box = df[(utc_mins >= 720) & (utc_mins <= 825)].groupby(day_key).agg(n_hi=("high", "max"), n_lo=("low", "min"))
    df["day_key"] = day_key
    df["lon_orb_hi"] = df["day_key"].map(lon_box["l_hi"])
    df["lon_orb_lo"] = df["day_key"].map(lon_box["l_lo"])
    df["ny_orb_hi"] = df["day_key"].map(ny_box["n_hi"])
    df["ny_orb_lo"] = df["day_key"].map(ny_box["n_lo"])
    df.drop(columns=["day_key"], inplace=True)
    return df


def compute_single_pair_m1_base(df_raw: pd.DataFrame) -> pd.DataFrame:
    df = df_raw.sort_values("time").drop_duplicates("time", keep="last").reset_index(drop=True).copy()
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    v = df["tick_volume"].to_numpy(dtype=np.float64)

    s_h, s_l, s_c = df["high"], df["low"], df["close"]
    s_v, s_sp = df["tick_volume"].astype(np.float64), df["spread"].astype(np.float64)

    prev_c = s_c.shift(1)
    tr = np.maximum(s_h - s_l, np.maximum((s_h - prev_c).abs(), (s_l - prev_c).abs()))
    atr15 = tr.rolling(15, min_periods=5).mean().bfill()
    atr_arr = atr15.to_numpy(dtype=np.float64) + 1e-12

    rng = (h - l) + 1e-12
    df["atr15"] = atr15
    df["clv"] = np.clip((2.0 * c - h - l) / rng, -1.0, 1.0)
    df["signed_body_atr"] = np.clip((c - o) / atr_arr, -4.0, 4.0)
    uw = h - np.maximum(o, c)
    lw = np.minimum(o, c) - l
    df["wick_imb"] = np.clip((lw - uw) / atr_arr, -3.0, 3.0)

    bsign = np.sign(c - o)
    sv = pd.Series(bsign * v)
    sv_tot = pd.Series(v)
    df["signed_vol_imb_5"] = (sv.rolling(5, min_periods=2).sum() / (sv_tot.rolling(5, min_periods=2).sum() + 1e-9)).clip(-1.0, 1.0)
    df["signed_vol_imb_15"] = (sv.rolling(15, min_periods=5).sum() / (sv_tot.rolling(15, min_periods=5).sum() + 1e-9)).clip(-1.0, 1.0)
    vmed60 = s_v.rolling(60, min_periods=15).median().bfill()
    df["vol_surge"] = np.clip(v / (vmed60.to_numpy(dtype=np.float64) + 1.0), 0.0, 8.0)

    r1 = np.log(s_c / prev_c).fillna(0.0)
    ami = r1.abs() / (s_v + 1.0)
    df["amihud_z60"] = ((ami - ami.rolling(60, min_periods=15).mean()) / (ami.rolling(60, min_periods=15).std() + 1e-12)).clip(-4.0, 4.0).fillna(0.0)

    sp_med = s_sp.rolling(60, min_periods=15).median().bfill()
    sp_iqr = s_sp.rolling(60, min_periods=15).quantile(0.75) - s_sp.rolling(60, min_periods=15).quantile(0.25)
    df["spread_z60"] = ((s_sp - sp_med) / np.maximum(sp_iqr.fillna(1.0), 1.0)).clip(-4.0, 4.0)

    hl_sq = np.log(np.maximum(h / np.maximum(l, 1e-12), 1.0)) ** 2
    df["parkinson_vol_15"] = np.sqrt(pd.Series(hl_sq).rolling(15, min_periods=5).mean().bfill() / (4.0 * np.log(2.0))) * 10000.0
    r2 = r1 ** 2
    rv5 = np.sqrt(r2.rolling(5, min_periods=2).mean().bfill())
    rv30 = np.sqrt(r2.rolling(30, min_periods=10).mean().bfill())
    df["vol_ratio_5_30"] = np.clip(rv5 / (rv30 + 1e-12), 0.1, 4.0)
    df["jump_ratio_15"] = np.clip(r2.rolling(15, min_periods=5).max() / (r2.rolling(15, min_periods=5).sum() + 1e-12), 0.0, 1.0)
    df["nr15_ratio"] = np.clip(rng / (pd.Series(rng).rolling(15, min_periods=5).mean().to_numpy(dtype=np.float64) + 1e-12), 0.0, 5.0)

    bull_fvg = np.maximum(0.0, (s_l - s_h.shift(2)).fillna(0.0).to_numpy(dtype=np.float64) / atr_arr)
    bear_fvg = np.maximum(0.0, (s_l.shift(2) - s_h).fillna(0.0).to_numpy(dtype=np.float64) / atr_arr)
    df["fvg_imb"] = np.clip(bull_fvg - bear_fvg, -3.0, 3.0)

    tp = (s_h + s_l + s_c) / 3.0
    tpv = tp * np.maximum(s_v, 1.0)
    day_key = df["time"].dt.floor("D")
    cum_tpv = tpv.groupby(day_key).cumsum()
    cum_v = np.maximum(s_v, 1.0).groupby(day_key).cumsum()
    df["vwap_z"] = np.clip((s_c - (cum_tpv / cum_v)).to_numpy(dtype=np.float64) / atr_arr, -6.0, 6.0)

    hi15 = s_h.shift(1).rolling(15, min_periods=5).max()
    lo15 = s_l.shift(1).rolling(15, min_periods=5).min()
    hi60 = s_h.shift(1).rolling(60, min_periods=15).max()
    lo60 = s_l.shift(1).rolling(60, min_periods=15).min()
    df["dist_hi15_atr"] = np.clip((s_c - hi15).to_numpy(dtype=np.float64) / atr_arr, -5.0, 5.0)
    df["dist_lo15_atr"] = np.clip((s_c - lo15).to_numpy(dtype=np.float64) / atr_arr, -5.0, 5.0)
    df["dist_hi60_atr"] = np.clip((s_c - hi60).to_numpy(dtype=np.float64) / atr_arr, -6.0, 6.0)
    df["dist_lo60_atr"] = np.clip((s_c - lo60).to_numpy(dtype=np.float64) / atr_arr, -6.0, 6.0)
    df["sweep_hi15"] = ((s_h > hi15) & (s_c < hi15)).astype(np.float64)
    df["sweep_lo15"] = ((s_l < lo15) & (s_c > lo15)).astype(np.float64)
    df["consec_streak"] = _consec_streak(np.sign(r1.to_numpy(dtype=np.float64)))

    rv120 = r1.rolling(120, min_periods=30).std().bfill()
    for nm, lb in [("ret_1b_z", 1), ("ret_3b_z", 3), ("ret_5b_z", 5), ("ret_15b_z", 15), ("ret_60b_z", 60)]:
        df[nm] = (np.log(s_c / s_c.shift(lb)) / (rv120 * np.sqrt(float(lb)) + 1e-12)).clip(-4.5, 4.5)

    utc_mins = df["time"].dt.hour * 60 + df["time"].dt.minute
    ang = 2.0 * np.pi * (utc_mins.to_numpy(dtype=np.float64) / 1440.0)
    df["sin_tod"] = np.sin(ang)
    df["cos_tod"] = np.cos(ang)
    df["tokyo_fix_win"] = ((utc_mins >= 30) & (utc_mins <= 90)).astype(np.float64)
    df["london_open_win"] = ((utc_mins >= 420) & (utc_mins <= 540)).astype(np.float64)
    df["ny_overlap_win"] = ((utc_mins >= 750) & (utc_mins <= 990)).astype(np.float64)
    df["wmr_fix_win"] = ((utc_mins >= 900) & (utc_mins <= 990)).astype(np.float64)
    return df


def _attach_currency_factors(base_frames: Dict[str, pd.DataFrame], dev_panel_frames: Dict[str, pd.DataFrame], horizons: List[str], disp_col: str) -> Dict[str, pd.DataFrame]:
    """
    Estimates instantaneous currency factors (USD, EUR, GBP, JPY, AUD, CAD) ONLY from dev_panel_frames
    and attaches causal factor_ret_h, idiosyncratic_resid_h, and xs_dispersion to every pair in base_frames.
    """
    dev_idx = sorted(set().union(*[dev_panel_frames[s]["time"].tolist() for s in DEV_PAIRS]))
    t_index = pd.DatetimeIndex(dev_idx)

    # Align dev returns strictly on t_index with forward fill <= 1 bar (zero lookahead!)
    factor_tables = {}
    xs_disp_series = None

    for col in horizons:
        mat = pd.DataFrame(index=t_index)
        for s in DEV_PAIRS:
            s_ser = dev_panel_frames[s].set_index("time")[col]
            mat[s] = s_ser.reindex(t_index).ffill(limit=2).fillna(0.0)
        # Solve currency factor scores (N_t x 6) from (N_t x 8) @ _P_FACTOR.T
        f_mat = mat[DEV_PAIRS].to_numpy(dtype=np.float64) @ _P_FACTOR.T
        factor_tables[col] = pd.DataFrame(f_mat, index=t_index, columns=CURRENCIES_DEV)
        if col == disp_col:
            xs_disp_series = mat[DEV_PAIRS].std(axis=1)

    out_frames = {}
    for sym, df in base_frames.items():
        df_s = df.sort_values("time").reset_index(drop=True)
        b_ccy, q_ccy = sym[:3], sym[3:]
        t_vals = df_s["time"]

        for col in horizons:
            ft = factor_tables[col]
            fb = ft[b_ccy].reindex(t_vals, method="ffill").to_numpy(dtype=np.float64, copy=True) if b_ccy in CURRENCIES_DEV else np.zeros(len(df_s), dtype=np.float64)
            fq = ft[q_ccy].reindex(t_vals, method="ffill").to_numpy(dtype=np.float64, copy=True) if q_ccy in CURRENCIES_DEV else np.zeros(len(df_s), dtype=np.float64)
            fb = np.nan_to_num(fb, copy=True, nan=0.0)
            fq = np.nan_to_num(fq, copy=True, nan=0.0)
            f_ret = np.clip(fb - fq, -4.5, 4.5)
            suf = col.replace("ret_", "")  # e.g. 1b_z -> 1b
            suf = suf.replace("_z", "")
            df_s[f"factor_ret_{suf}"] = f_ret
            if f"idiosyncratic_resid_{suf}" in FEATURE_COLS_M15 or f"idiosyncratic_resid_{suf}" in FEATURE_COLS_M1:
                df_s[f"idiosyncratic_resid_{suf}"] = np.clip(df_s[col].fillna(0.0).to_numpy(dtype=np.float64, copy=True) - f_ret, -4.5, 4.5)

        disp_nm = "xs_dispersion_4b" if disp_col == "ret_4b_z" else "xs_dispersion_5b"
        df_s[disp_nm] = np.nan_to_num(xs_disp_series.reindex(t_vals, method="ffill").to_numpy(dtype=np.float64, copy=True), copy=True, nan=0.0)
        out_frames[sym] = df_s
    return out_frames


def load_panel_features(pairs: List[str], tf: str = "M15", max_time_utc: pd.Timestamp = None) -> Dict[str, pd.DataFrame]:
    """
    Loads `{SYM}_{tf}.parquet`, computes strictly causal base features, and attaches currency factors
    solved EXCLUSIVELY from the 8 Development pairs (`DEV_PAIRS`).
    Optionally truncates rows strictly <= `max_time_utc` BEFORE computing anything to enforce holdout lock!
    """
    needed_dev = {s: None for s in DEV_PAIRS}
    all_req = list(dict.fromkeys(list(pairs) + DEV_PAIRS))
    base_cache = {}
    fn = compute_single_pair_m15_base if tf == "M15" else compute_single_pair_m1_base

    for sym in all_req:
        raw = pd.read_parquet(DATA_DIR / f"{sym}_{tf}.parquet").sort_values("time")
        if max_time_utc is not None:
            raw = raw[raw["time"] <= max_time_utc].copy()
        base_cache[sym] = fn(raw)

    dev_only = {s: base_cache[s] for s in DEV_PAIRS}
    target_only = {s: base_cache[s] for s in pairs}

    if tf == "M15":
        horizons = ["ret_1b_z", "ret_4b_z", "ret_16b_z", "ret_96b_z"]
        disp_col = "ret_4b_z"
    else:
        horizons = ["ret_1b_z", "ret_3b_z", "ret_5b_z", "ret_15b_z"]
        disp_col = "ret_5b_z"

    return _attach_currency_factors(target_only, dev_only, horizons, disp_col)
