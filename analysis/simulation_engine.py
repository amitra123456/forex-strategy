"""
Forex Intraday Backtest & Simulation Engine (ANT_FOREX)
Evaluates ML-Guided and HMM-Filtered strategies across historical MT5 bars with:
- Dedicated LightGBM Directional Probability Engine
- Multi-Factor Pullback & Trend Continuation
- Dynamic Breakeven & Trailing Stops
- Strict Pip-based Risk Guards
"""

from typing import Tuple, Dict, Any, List, Optional
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from data.data_loader import compute_atr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"

_LOADED_LGBM = {}
_LOADED_MODEL3: Dict[str, Any] = {}
_LOADED_META: Dict[str, Any] = {}
_M5_DATA_CACHE: Dict[str, Any] = {}
_ROLLING_CACHE: Dict[str, Any] = {}


class Option1PassthroughModel:
    """Thin passthrough estimator so bot .predict() / .predict_proba() calls read precomputed Option 1 probabilities."""
    def predict(self, X):
        import numpy as np
        return np.asarray(X, dtype=float).reshape(-1)
    def predict_proba(self, X):
        import numpy as np
        arr = np.asarray(X, dtype=float).reshape(-1, 1)
        return np.hstack([1.0 - arr, arr])

def clear_model_cache():
    """Clears all cached in-memory ML models so newly trained weights on disk reload immediately."""
    _LOADED_LGBM.clear()
    _LOADED_MODEL3.clear()
    _LOADED_META.clear()
    _M5_DATA_CACHE.clear()
    _ROLLING_CACHE.clear()

def get_m5_telemetry(symbol: str) -> Optional[Dict[str, Any]]:
    norm_sym = symbol.replace("_", "").upper()
    if norm_sym in _M5_DATA_CACHE:
        return _M5_DATA_CACHE[norm_sym]
    m5_path = PROJECT_ROOT / "data" / "historical" / f"{norm_sym}_M5.parquet"
    if not m5_path.exists():
        return None
    try:
        df_m5 = pd.read_parquet(m5_path)
        df_m5["time"] = pd.to_datetime(df_m5["time"], utc=True)
        df_m5.sort_values("time", inplace=True)
        df_m5.reset_index(drop=True, inplace=True)
        m5_probs = compute_ml_probabilities(df_m5, symbol, timeframe="M5")
        res = {
            "times": df_m5["time"].values,
            "open": df_m5["open"].values,
            "high": df_m5["high"].values,
            "low": df_m5["low"].values,
            "close": df_m5["close"].values,
            "m1_probs": m5_probs,
            "len": len(df_m5)
        }
        _M5_DATA_CACHE[norm_sym] = res
        return res
    except Exception:
        return None

def _build_usdcad_9f_features(df: pd.DataFrame) -> pd.DataFrame:
    """Computes normalized 9-feature M1 + 9-feature M3 inputs matching USDCAD_M15_M1T3_M3T2_bundle.joblib."""
    out = df.copy()
    c = out["close"].astype(float).values
    o = out["open"].astype(float).values
    h = out["high"].astype(float).values
    l = out["low"].astype(float).values

    high_low = h - l
    prev_c = np.roll(c, 1)
    high_cp = np.abs(h - prev_c)
    low_cp = np.abs(l - prev_c)
    high_cp[0] = high_low[0]
    low_cp[0] = high_low[0]
    tr = np.maximum(high_low, np.maximum(high_cp, low_cp))
    atr = pd.Series(tr).rolling(14).mean().bfill().values
    atr_long = pd.Series(atr).rolling(96).mean().bfill().values
    out["atr_ratio"] = atr / (atr_long + 1e-9)

    out["norm_ret_1b"] = pd.Series(c).diff(1).fillna(0.0).values / (atr + 1e-9)
    out["norm_ret_3b"] = pd.Series(c).diff(3).fillna(0.0).values / (atr * np.sqrt(3.0) + 1e-9)
    out["norm_ret_8b"] = pd.Series(c).diff(8).fillna(0.0).values / (atr * np.sqrt(8.0) + 1e-9)

    ema_20 = pd.Series(c).ewm(span=20, adjust=False).mean().values
    ema_50 = pd.Series(c).ewm(span=50, adjust=False).mean().values
    ema_200 = pd.Series(c).ewm(span=200, adjust=False).mean().values

    out["norm_dist_ema20"] = (c - ema_20) / (atr + 1e-9)
    out["norm_dist_ema200"] = (c - ema_200) / (atr * 3.0 + 1e-9)
    out["norm_ema_spread_20_50"] = (ema_20 - ema_50) / (atr + 1e-9)

    rng = np.maximum(h - l, 1e-9)
    out["close_loc"] = (c - l) / rng
    out["norm_body"] = np.abs(c - o) / (atr + 1e-9)
    out["norm_upper_wick"] = (h - np.maximum(o, c)) / (atr + 1e-9)
    out["norm_lower_wick"] = (np.minimum(o, c) - l) / (atr + 1e-9)

    delta = pd.Series(c).diff()
    gain = delta.where(delta > 0, 0.0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean()
    rs = gain / (loss + 1e-9)
    rsi_14 = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)
    out["rsi_norm"] = (rsi_14.values - 50.0) / 25.0

    bb_std = pd.Series(c).rolling(20).std().bfill().values
    out["bb_width_norm"] = (4.0 * bb_std) / (atr * 4.0 + 1e-9)
    return out


def get_lgbm_model(symbol: str, timeframe: str = "M15", half_life: Optional[int] = None):
    """Loads and caches the LightGBM directional classifier for the symbol and timeframe."""
    norm_sym = symbol.replace("_", "").lower()
    sym_up = norm_sym.upper()
    tf_str = str(timeframe).lower()
    explicit_hl = half_life is not None
    if "15" in tf_str:
        tf_tags = ["15min", "m15"]
    elif "5" in tf_str:
        tf_tags = ["5min", "m5"]
    else:
        tf_tags = ["15min", "m15"]

    # Priority -3: Authoritative Live Causal Models (checked BEFORE SQLite half_life lookup)
    if not explicit_hl and "15" in tf_str:
        live_candidate = None
        if sym_up in {"EURUSD", "EURJPY", "USDJPY", "GBPJPY", "AUDUSD", "XAUUSD"}:
            p = MODEL_DIR / "live" / f"{sym_up}_M1.joblib"
            if p.exists():
                live_candidate = (p, f"live/{p.name}", None)
        elif sym_up == "GBPUSD":
            for gp in (MODEL_DIR / "lgbm_gbpusd_m15_hl180d.joblib", MODEL_DIR / "lgbm_gbpusd.joblib"):
                if gp.exists():
                    live_candidate = (gp, gp.name, None)
                    break
        elif sym_up == "USDCAD":
            uc_p = MODEL_DIR / "live" / "USDCAD_M15_M1T3_M3T2_bundle.joblib"
            if uc_p.exists():
                live_candidate = (uc_p, f"live/{uc_p.name}", "usdcad_9f")

        if live_candidate is not None:
            cand_p, cand_name, special = live_candidate
            live_key = f"{norm_sym}_live_m1"
            mtime = cand_p.stat().st_mtime
            if live_key in _LOADED_LGBM:
                cached_item = _LOADED_LGBM[live_key]
                if isinstance(cached_item, tuple) and cached_item[1] == mtime:
                    return cached_item[0]
            try:
                raw_payload = joblib.load(cand_p)
                if special == "usdcad_9f" and isinstance(raw_payload, dict):
                    payload = {
                        "model": raw_payload.get("m1_model", raw_payload.get("model")),
                        "feature_cols": raw_payload.get("m1_features", []),
                        "architecture_version": "usdcad_m1t3_m3t2_9f",
                        "model_filename": cand_name,
                        "m3_threshold": raw_payload.get("m3_threshold", 0.2131),
                    }
                else:
                    payload = raw_payload
                    if isinstance(payload, dict):
                        payload["model_filename"] = cand_name
                _LOADED_LGBM[live_key] = (payload, mtime)
                return payload
            except Exception:
                pass

    if half_life is None:
        try:
            from data.db_manager import get_pair_parameters
            p = get_pair_parameters(norm_sym)
            if p and "half_life_days" in p and p["half_life_days"]:
                half_life = int(p["half_life_days"])
        except Exception:
            pass

    hl_tag = f"_hl{half_life}" if half_life else ""
    cache_key = f"{norm_sym}_{tf_tags[0]}{hl_tag}"

    # Priority -1: Option 1 Upgraded M1 Proposer (11-Pillar Era-Invariant Research Stack)
    if "15" in tf_str:
        opt1_m1_p = MODEL_DIR / f"lgbm_m1_{norm_sym}_11pillar_research.joblib"
        if opt1_m1_p.exists():
            mtime = opt1_m1_p.stat().st_mtime
            if cache_key in _LOADED_LGBM:
                cached_item = _LOADED_LGBM[cache_key]
                if isinstance(cached_item, tuple) and cached_item[1] == mtime:
                    return cached_item[0]
            try:
                payload = joblib.load(opt1_m1_p)
                if isinstance(payload, dict):
                    payload["model_filename"] = opt1_m1_p.name
                _LOADED_LGBM[cache_key] = (payload, mtime)
                return payload
            except Exception:
                pass

    # Priority 0: Authoritative Live Differentiated M1 Bundle (EURJPY, USDJPY, GBPJPY, AUDUSD)
    if half_life is None and "15" in tf_str and norm_sym.upper() in {"EURJPY", "USDJPY", "GBPJPY", "AUDUSD"}:
        live_m1_p = MODEL_DIR / "live" / f"{norm_sym.upper()}_M1.joblib"
        if live_m1_p.exists():
            mtime = live_m1_p.stat().st_mtime
            if cache_key in _LOADED_LGBM:
                cached_item = _LOADED_LGBM[cache_key]
                if isinstance(cached_item, tuple) and cached_item[1] == mtime:
                    return cached_item[0]
            try:
                payload = joblib.load(live_m1_p)
                if isinstance(payload, dict):
                    payload["model_filename"] = f"live/{live_m1_p.name}"
                _LOADED_LGBM[cache_key] = (payload, mtime)
                return payload
            except Exception:
                pass

    # Priority 1: Check for explicit half-life model if requested
    if half_life:
        for tag in tf_tags:
            specific_p = MODEL_DIR / f"lgbm_{norm_sym}_{tag}_hl{half_life}d.joblib"
            if specific_p.exists():
                mtime = specific_p.stat().st_mtime
                if cache_key in _LOADED_LGBM:
                    c_payload, c_mtime = _LOADED_LGBM[cache_key]
                    if c_mtime == mtime:
                        return c_payload
                try:
                    payload = joblib.load(specific_p)
                    if isinstance(payload, dict):
                        payload["model_filename"] = specific_p.name
                    _LOADED_LGBM[cache_key] = (payload, mtime)
                    return payload
                except Exception:
                    pass

    # Check for dedicated timeframe model with half-life tag
    for tag in tf_tags:
        tf_matches = list(MODEL_DIR.glob(f"lgbm_{norm_sym}_{tag}_hl*.joblib"))
        if tf_matches:
            tf_matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            target_p = tf_matches[0]
            mtime = target_p.stat().st_mtime
            if cache_key in _LOADED_LGBM:
                c_payload, c_mtime = _LOADED_LGBM[cache_key]
                if c_mtime == mtime:
                    return c_payload
            try:
                payload = joblib.load(target_p)
                if isinstance(payload, dict):
                    payload["model_filename"] = target_p.name
                _LOADED_LGBM[cache_key] = (payload, mtime)
                return payload
            except Exception:
                pass

    # Check for exact timeframe model
    for tag in tf_tags:
        tf_path = MODEL_DIR / f"lgbm_{norm_sym}_{tag}.joblib"
        if tf_path.exists():
            try:
                payload = joblib.load(tf_path)
                if isinstance(payload, dict):
                    payload["model_filename"] = tf_path.name
                _LOADED_LGBM[cache_key] = payload
                return payload
            except Exception:
                pass

    # Fallback to symbol-level default model
    model_path = MODEL_DIR / f"lgbm_{norm_sym}.joblib"
    if model_path.exists():
        try:
            payload = joblib.load(model_path)
            if isinstance(payload, dict):
                payload["model_filename"] = model_path.name
            _LOADED_LGBM[cache_key] = payload
            return payload
        except Exception:
            pass
    return None


def get_pip_multiplier(symbol: str) -> float:
    s = symbol.upper()
    if "XAU" in s or "GOLD" in s:
        return 10.0
    return 100.0 if "JPY" in s else 10000.0


def get_dollar_per_pip(symbol: str, lot_size: float = 0.1) -> float:
    """Standard lot (1.0) = ~$10/pip on USD quotes, 0.1 lot = $1/pip."""
    return 10.0 * lot_size


from data.macro_data_loader import align_macro_features
from models.meta_model import get_meta_model, build_meta_features

def compute_ml_probabilities(df: pd.DataFrame, symbol: str, timeframe: str = "M15", half_life: Optional[int] = None) -> np.ndarray:
    """Computes real-time or historical bullish probabilities from the pair's LightGBM model."""
    payload = get_lgbm_model(symbol, timeframe=timeframe, half_life=half_life)
    if payload is None:
        return np.full(len(df), 0.50)

    model = payload["model"]
    feature_cols = payload["feature_cols"]

    arch = str(payload.get("architecture_version", ""))
    arch_low = arch.lower()
    if "11pillar" in arch_low or "option1" in arch_low:
        from analysis.research_engine import compute_research_m1_probabilities
        m_fname = payload.get("model_filename", f"lgbm_m1_{symbol.replace('_', '').lower()}_11pillar_research.joblib")
        return compute_research_m1_probabilities(df, symbol, m_fname, timeframe=timeframe)
    if arch_low == "usdcad_m1t3_m3t2_9f":
        feat_df = _build_usdcad_9f_features(df)
    elif arch_low == "v6_differentiated_multi_horizon_m1" or len(feature_cols) == 75:
        from research.causal_diff_feature_engine import enrich_live_df_for_differentiated_m1
        feat_df = enrich_live_df_for_differentiated_m1(df, symbol)
    elif len(feature_cols) == 47 or arch_low == "v6_causal_47f" or "causal" in arch_low:
        from research.causal_feature_pipeline import extract_causal_m1_features
        feat_df = extract_causal_m1_features(df, symbol)
    else:
        from models.train_pair_ecosystem import build_primary_features
        feat_df, _ = build_primary_features(df, symbol)

    for c in feature_cols:
        if c not in feat_df.columns:
            feat_df[c] = 0.0

    X_in = feat_df[feature_cols]
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_in)[:, 1]
    else:
        probs = model.predict(X_in)
    return probs


def compute_meta_probabilities(df: pd.DataFrame, symbol: str, primary_probs: np.ndarray, regimes: np.ndarray) -> np.ndarray:
    """Precalculates secondary meta-model trade execution probabilities."""
    meta_payload = get_meta_model(symbol)
    if meta_payload is None:
        return np.full(len(df), 0.60)

    model = meta_payload["model"]
    feature_cols = meta_payload["feature_cols"]

    meta_df, _ = build_meta_features(df, symbol, primary_probs, regimes)
    for c in feature_cols:
        if c not in meta_df.columns:
            meta_df[c] = 0.0

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(meta_df[feature_cols])[:, 1]
    else:
        probs = model.predict(meta_df[feature_cols])
    return probs


_LOADED_MODEL3: Dict[str, Any] = {}

def get_model3_model(symbol: str, timeframe: str = "M15", half_life: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """Loads calibrated Model 3 Cross-Asset Confluence Gate with auto-reload on file update."""
    norm_sym = symbol.replace("_", "").lower()
    sym_up = norm_sym.upper()
    tf_str = "m15" if "15" in str(timeframe).lower() else "m5"
    explicit_hl = half_life is not None

    # Priority -3: Authoritative Live Causal M3 Models (checked BEFORE SQLite half_life lookup)
    if not explicit_hl and tf_str == "m15":
        live_candidate = None
        if sym_up in {"EURUSD", "EURJPY", "USDJPY", "GBPJPY", "AUDUSD", "XAUUSD"}:
            p = MODEL_DIR / "live" / f"{sym_up}_M3.joblib"
            if p.exists():
                live_candidate = (p, f"live/{p.name}", None)
        elif sym_up == "GBPUSD":
            for gp in (MODEL_DIR / "lgbm_model3_gbpusd_m15_hl180d.joblib", MODEL_DIR / "lgbm_model3_gbpusd_m15.joblib"):
                if gp.exists():
                    live_candidate = (gp, gp.name, None)
                    break
        elif sym_up == "USDCAD":
            uc_p = MODEL_DIR / "live" / "USDCAD_M15_M1T3_M3T2_bundle.joblib"
            if uc_p.exists():
                live_candidate = (uc_p, f"live/{uc_p.name}", "usdcad_9f")

        if live_candidate is not None:
            cand_p, cand_name, special = live_candidate
            live_key = f"{norm_sym}_live_m3"
            mtime = cand_p.stat().st_mtime
            if live_key in _LOADED_MODEL3:
                c_payload, c_mtime = _LOADED_MODEL3[live_key]
                if c_mtime == mtime:
                    return c_payload
            try:
                raw_payload = joblib.load(cand_p)
                if special == "usdcad_9f" and isinstance(raw_payload, dict):
                    payload = {
                        "model": raw_payload.get("m3_model"),
                        "feature_cols": raw_payload.get("m3_features", []),
                        "architecture_version": "usdcad_m1t3_m3t2_9f",
                        "m3_threshold": raw_payload.get("m3_threshold", 0.2131),
                        "model_filename": cand_name,
                    }
                else:
                    payload = raw_payload
                    if isinstance(payload, dict):
                        payload["model_filename"] = cand_name
                _LOADED_MODEL3[live_key] = (payload, mtime)
                return payload
            except Exception:
                pass

    if half_life is None:
        try:
            from data.db_manager import get_pair_parameters
            p = get_pair_parameters(norm_sym)
            if p and "half_life_days" in p and p["half_life_days"]:
                half_life = int(p["half_life_days"])
        except Exception:
            pass

    hl_tag = f"_hl{half_life}" if half_life else ""
    cache_key = f"{norm_sym}_{tf_str}{hl_tag}"

    # Priority -2: Option 1 Zero-Overlap Challenger Veto (11-Pillar Era-Invariant Research Stack)
    if tf_str == "m15":
        opt1_m3_p = MODEL_DIR / f"lgbm_model3_{norm_sym}_11pillar_research.joblib"
        if opt1_m3_p.exists():
            mtime = opt1_m3_p.stat().st_mtime
            if cache_key in _LOADED_MODEL3:
                c_payload, c_mtime = _LOADED_MODEL3[cache_key]
                if c_mtime == mtime:
                    return c_payload
            try:
                payload = joblib.load(opt1_m3_p)
                if isinstance(payload, dict):
                    payload["model_filename"] = opt1_m3_p.name
                _LOADED_MODEL3[cache_key] = (payload, mtime)
                return payload
            except Exception:
                pass

    # Priority -1: Authoritative Live 28F Orthogonal M3 Bundle (EURJPY, USDJPY, GBPJPY, AUDUSD)
    if half_life is None and tf_str == "m15" and norm_sym.upper() in {"EURJPY", "USDJPY", "GBPJPY", "AUDUSD"}:
        live_m3_p = MODEL_DIR / "live" / f"{norm_sym.upper()}_M3.joblib"
        if live_m3_p.exists():
            mtime = live_m3_p.stat().st_mtime
            if cache_key in _LOADED_MODEL3:
                c_payload, c_mtime = _LOADED_MODEL3[cache_key]
                if c_mtime == mtime:
                    return c_payload
            try:
                payload = joblib.load(live_m3_p)
                if isinstance(payload, dict):
                    payload["model_filename"] = f"live/{live_m3_p.name}"
                _LOADED_MODEL3[cache_key] = (payload, mtime)
                return payload
            except Exception:
                pass

    # Priority 0: Explicit half-life Model 3 artifact if requested
    if half_life:
        specific_m3 = MODEL_DIR / f"lgbm_model3_{norm_sym}_{tf_str}_hl{half_life}d.joblib"
        if specific_m3.exists():
            mtime = specific_m3.stat().st_mtime
            if cache_key in _LOADED_MODEL3:
                c_payload, c_mtime = _LOADED_MODEL3[cache_key]
                if c_mtime == mtime:
                    return c_payload
            try:
                payload = joblib.load(specific_m3)
                if isinstance(payload, dict):
                    payload["model_filename"] = specific_m3.name
                _LOADED_MODEL3[cache_key] = (payload, mtime)
                return payload
            except Exception:
                pass

    # Priority 1: Standard production LightGBM model artifact
    prod_path = MODEL_DIR / f"lgbm_model3_{norm_sym}_{tf_str}.joblib"
    if prod_path.exists():
        model_path = prod_path
    else:
        # Priority 2: Decay-tagged artifacts
        matches = list(MODEL_DIR.glob(f"lgbm_model3_{norm_sym}_{tf_str}_*d.joblib"))
        if not matches:
            matches = list(MODEL_DIR.glob(f"*model3_{norm_sym}_{tf_str}*.joblib"))
        if matches:
            matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            model_path = matches[0]
        else:
            model_path = prod_path

    if model_path.exists():
        mtime = model_path.stat().st_mtime
        if cache_key in _LOADED_MODEL3:
            c_payload, c_mtime = _LOADED_MODEL3[cache_key]
            if c_mtime == mtime:
                return c_payload
        try:
            payload = joblib.load(model_path)
            if isinstance(payload, dict):
                payload["model_filename"] = model_path.name
            _LOADED_MODEL3[cache_key] = (payload, mtime)
            return payload
        except Exception:
            pass
    return None


def compute_model3_probabilities(
    df: pd.DataFrame,
    symbol: str,
    direction: int = 1,
    timeframe: str = "M15",
    half_life: Optional[int] = None
) -> np.ndarray:
    """Precalculates Model 3 Cross-Asset & Triangular Confluence probabilities."""
    m3_payload = get_model3_model(symbol, timeframe=timeframe, half_life=half_life)
    if m3_payload is None:
        return np.full(len(df), 0.60)

    model = m3_payload["model"]
    feature_cols = m3_payload["feature_cols"]

    arch = str(m3_payload.get("architecture_version", ""))
    arch_low = arch.lower()
    if "11pillar" in arch_low or "option1" in arch_low:
        from analysis.research_engine import compute_research_m3_probabilities
        p_m1 = compute_ml_probabilities(df, symbol, timeframe=timeframe, half_life=half_life)
        m3_fname = m3_payload.get("model_filename", f"lgbm_model3_{symbol.replace('_', '').lower()}_11pillar_research.joblib")
        return compute_research_m3_probabilities(df, symbol, m3_fname, p_m1, direction=direction, timeframe=timeframe, apply_calibration=False)
    if arch_low == "usdcad_m1t3_m3t2_9f":
        p_m1 = compute_ml_probabilities(df, symbol, timeframe=timeframe, half_life=half_life)
        m3_df = _build_usdcad_9f_features(df)
        m3_df["p_m1"] = p_m1
        m3_df["m1_conviction"] = np.abs(p_m1 - 0.50)
        for c in feature_cols:
            if c not in m3_df.columns:
                m3_df[c] = 0.0
        X_m3 = m3_df[feature_cols].fillna(0.0)
        return model.predict_proba(X_m3)[:, 1] if hasattr(model, "predict_proba") else model.predict(X_m3)
    if "orthogonal_diff_m3" in arch_low or "28f_zero_overlap" in arch_low or len(feature_cols) == 28:
        from research.causal_diff_feature_engine import (
            enrich_live_df_for_differentiated_m1,
            enrich_live_df_for_orthogonal_m3,
        )
        p_m1 = compute_ml_probabilities(df, symbol, timeframe=timeframe, half_life=half_life)
        m1_df = enrich_live_df_for_differentiated_m1(df, symbol)
        m3_df = enrich_live_df_for_orthogonal_m3(m1_df, symbol, p_m1, trade_direction=float(direction))
        for c in feature_cols:
            if c not in m3_df.columns:
                m3_df[c] = 0.0
        X_m3 = m3_df[feature_cols].copy()
        if hasattr(model, "predict_proba"):
            return model.predict_proba(X_m3)[:, 1]
        else:
            return model.predict(X_m3)

    if "v6" in arch_low or "decay" in arch_low or "orthogonal_m3" in arch_low or len(feature_cols) in (22, 30):
        from research.causal_feature_pipeline import extract_causal_m3_features
        p_m1 = compute_ml_probabilities(df, symbol, timeframe=timeframe, half_life=half_life)
        m3_df = extract_causal_m3_features(df, symbol, p_m1, direction=direction)
        for c in feature_cols:
            if c not in m3_df.columns:
                m3_df[c] = 0.0
        X_m3 = m3_df[feature_cols].copy()
        if hasattr(model, "predict_proba"):
            return model.predict_proba(X_m3)[:, 1]
        else:
            return model.predict(X_m3)

    from data.triangular_features import build_triangular_features
    tri_df, _ = build_triangular_features(df, symbol=symbol, timeframe=timeframe)
    tri_df["trade_direction"] = direction

    # If Unified M3 model requires M2 execution features, dynamically build and merge them
    if any(c in feature_cols for c in ["primary_prob", "conviction_strength", "atr_relative", "is_chop", "is_bull", "is_bear", "is_expansion"]):
        from models.meta_model import build_meta_features
        from models.hmm_detector import get_pair_model
        p_m1 = compute_ml_probabilities(df, symbol, timeframe=timeframe)
        hmm = get_pair_model(symbol)
        df_hmm = df.copy()
        if "pip_return" not in df_hmm.columns:
            pm = get_pip_multiplier(symbol)
            df_hmm["pip_return"] = df_hmm["close"].diff() * pm
            df_hmm["pip_volatility"] = df_hmm["pip_return"].rolling(14).std().fillna(1.0)
        regimes = hmm.predict(df_hmm) if hmm else None
        meta_df, _ = build_meta_features(df, symbol, p_m1, regimes)
        for c in meta_df.columns:
            if c in feature_cols:
                tri_df[c] = meta_df[c]

    # Ensure Trade-Relative Orthogonal Interactions are aligned with direction
    norm_sym = symbol.replace("_", "").upper()
    trade_dir = direction

    if norm_sym == "AUDNZD":
        try:
            from research.audnzd_alpha_redesign.features import build_audnzd_features
            aud_df, _ = build_audnzd_features(df)
            for c in aud_df.columns:
                tri_df[c] = aud_df[c].values
            p_m1 = compute_ml_probabilities(df, symbol, timeframe=timeframe)
            tri_df["m1_prob"] = p_m1
            tri_df["trade_direction"] = direction
            if "h1_trend_slope" in tri_df.columns:
                tri_df["h1_slope_tailwind"] = direction * tri_df["h1_trend_slope"]
            if "tri_accel" in tri_df.columns:
                tri_df["tri_accel_tailwind"] = direction * tri_df["tri_accel"]
        except Exception:
            pass

    dxy_r = tri_df.get("dxy_ret_1d", pd.Series(0.0, index=tri_df.index))
    us10y_d = tri_df.get("us10y_diff_1d", pd.Series(0.0, index=tri_df.index))
    vix_d = tri_df.get("vix_diff_1d", pd.Series(0.0, index=tri_df.index))
    risk_s = tri_df.get("risk_sentiment", pd.Series(0.0, index=tri_df.index))

    if norm_sym == "USDCAD":
        crude_1d = tri_df.get("crude_ret_1d", pd.Series(0.0, index=tri_df.index))
        crude_5d = tri_df.get("crude_ret_5d", pd.Series(0.0, index=tri_df.index))
        tri_df["crude_tailwind_1d"] = trade_dir * (-crude_1d)
        tri_df["crude_tailwind_5d"] = trade_dir * (-crude_5d)
        tri_df["dxy_tailwind"] = trade_dir * dxy_r
        tri_df["yield_tailwind"] = trade_dir * us10y_d
        tri_df["sentiment_alignment"] = trade_dir * (-risk_s)
    elif norm_sym in ("EURJPY", "GBPJPY"):
        tri_df["carry_tailwind"] = trade_dir * us10y_d
        tri_df["dxy_tailwind"] = trade_dir * (-dxy_r)
        tri_df["sentiment_alignment"] = trade_dir * risk_s
    elif norm_sym == "AUDUSD":
        comm_mom = tri_df.get("commodity_basket_momentum", pd.Series(0.0, index=tri_df.index))
        copper_1d = tri_df.get("copper_ret_1d", pd.Series(0.0, index=tri_df.index))
        iron_ore_1d = tri_df.get("iron_ore_ret_1d", pd.Series(0.0, index=tri_df.index))
        tri_df["commodity_basket_tailwind"] = trade_dir * comm_mom
        tri_df["copper_tailwind"] = trade_dir * copper_1d
        tri_df["iron_ore_tailwind"] = trade_dir * iron_ore_1d
        tri_df["dxy_tailwind"] = trade_dir * (-dxy_r)
        tri_df["yield_tailwind"] = trade_dir * (-us10y_d)
        tri_df["sentiment_alignment"] = trade_dir * risk_s
    else:  # XAUUSD, etc.
        tri_df["dxy_tailwind"] = trade_dir * (-dxy_r)
        tri_df["yield_tailwind"] = trade_dir * (-us10y_d)
        tri_df["sentiment_alignment"] = trade_dir * risk_s

    tri_df["vix_shock_magnitude"] = vix_d.abs()

    # Guarantee full feature set alignment for model input
    for col in feature_cols:
        if col not in tri_df.columns:
            if col.startswith("eurgbp_") and col.replace("eurgbp_", "cross_") in tri_df.columns:
                tri_df[col] = tri_df[col.replace("eurgbp_", "cross_")]
            elif col.startswith("cross_") and col.replace("cross_", "eurgbp_") in tri_df.columns:
                tri_df[col] = tri_df[col.replace("cross_", "eurgbp_")]
            elif col == "eur_relative_strength_3" and "currency_relative_strength_3" in tri_df.columns:
                tri_df[col] = tri_df["currency_relative_strength_3"]
            elif col == "fx_vs_basket_divergence_3" and "basket_flow_divergence_3" in tri_df.columns:
                tri_df[col] = tri_df["basket_flow_divergence_3"]
            elif col in df.columns:
                tri_df[col] = df[col]
            elif col in ["uk_vs_us_yield_spread_1d", "gbp_vs_gilt_divergence", "london_breakout_momentum", "us10y_diff_1d", "usdjpy_carry_divergence"]:
                from data.macro_data_loader import align_macro_features
                m_df = align_macro_features(df, symbol)
                if col in m_df.columns:
                    tri_df[col] = m_df[col]
                elif col == "london_breakout_momentum":
                    ret_3 = df["close"].pct_change(3)
                    is_lon_morn = pd.to_datetime(df["time"], utc=True).dt.hour.between(7, 10).astype(int)
                    tri_df[col] = ret_3 * is_lon_morn
                else:
                    tri_df[col] = 0.0
            else:
                tri_df[col] = 0.0

    X_m3 = tri_df[feature_cols].copy()
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_m3)[:, 1]
    else:
        probs = model.predict(X_m3)
    return probs


def _build_simulation_metrics(
    trades: List[Dict[str, Any]],
    capital: float,
    lot_size: float,
    spread_pips: float,
    dollar_per_pip: float
) -> Tuple[pd.DataFrame, pd.Series, Dict[str, Any]]:
    """Builds consistent equity series and institutional performance metrics from trade logs."""
    if not trades:
        empty_trades = pd.DataFrame(columns=[
            "entry_time", "exit_time", "symbol", "direction", "entry_price", "exit_price",
            "pips", "pnl", "return", "reason", "bars_held", "date", "sl_pips", "tp_pips"
        ])
        eq_series = pd.Series([capital], index=[pd.Timestamp.now(tz="UTC")])
        metrics = {
            "net_return_pct": 0.0, "total_pips": 0.0, "sharpe": 0.0, "max_dd_pct": 0.0,
            "win_rate_pct": 0.0, "profit_factor": 0.0, "trades": 0, "final_equity": capital,
            "total_traded_dollar": 0.0, "avg_trade_notional": 0.0,
            "win_count": 0, "loss_count": 0, "avg_win_dollar": 0.0, "avg_loss_dollar": 0.0,
            "win_loss_payoff": 0.0,
            "total_slippage_cost": 0.0,
            "spread_pips": spread_pips
        }
        return empty_trades, eq_series, metrics

    trades_df = pd.DataFrame(trades)
    trades_df["cum_pnl"] = trades_df["pnl"].cumsum()
    trades_df["equity"] = capital + trades_df["cum_pnl"]

    eq_series = pd.Series(
        trades_df["equity"].values,
        index=pd.to_datetime(trades_df["exit_time"])
    )

    tot_trades = len(trades_df)
    wins = trades_df[trades_df["pnl"] > 0]
    losses = trades_df[trades_df["pnl"] <= 0]
    win_rate = (len(wins) / tot_trades) * 100.0

    gp = wins["pnl"].sum() if not wins.empty else 0.0
    gl = abs(losses["pnl"].sum()) if not losses.empty else 0.0
    pf = (gp / gl) if gl > 0 else (99.0 if gp > 0 else 0.0)

    avg_win_dollar = float(wins["pnl"].mean()) if not wins.empty else 0.0
    avg_loss_dollar = float(abs(losses["pnl"].mean())) if not losses.empty else 0.0
    win_loss_payoff = (avg_win_dollar / avg_loss_dollar) if avg_loss_dollar > 0 else 0.0

    peaks = eq_series.cummax()
    dds = (eq_series - peaks) / peaks
    max_dd = dds.min() * 100.0

    daily_pnl = trades_df.groupby("date")["pnl"].sum()
    sharpe = (daily_pnl.mean() / (daily_pnl.std() + 1e-8)) * np.sqrt(252) if daily_pnl.std() > 1e-8 else 0.0

    total_pips = trades_df["pips"].sum()
    cur_capital = capital + trades_df["pnl"].sum()
    net_ret = ((cur_capital - capital) / capital) * 100.0

    if not trades_df.empty:
        total_traded_dollar = float((trades_df["entry_price"] * lot_size * 100000.0).sum())
        avg_trade_notional = float(trades_df["entry_price"].mean() * lot_size * 100000.0)
    else:
        total_traded_dollar = 0.0
        avg_trade_notional = 0.0

    metrics = {
        "net_return_pct": round(net_ret, 2),
        "total_pips": round(total_pips, 1),
        "sharpe": round(sharpe, 2),
        "max_dd_pct": round(max_dd, 2),
        "win_rate_pct": round(win_rate, 1),
        "profit_factor": round(pf, 2),
        "trades": tot_trades,
        "final_equity": round(cur_capital, 2),
        "total_traded_dollar": round(total_traded_dollar, 2),
        "avg_trade_notional": round(avg_trade_notional, 2),
        "win_count": len(wins),
        "loss_count": len(losses),
        "avg_win_dollar": round(avg_win_dollar, 2),
        "avg_loss_dollar": round(avg_loss_dollar, 2),
        "win_loss_payoff": round(win_loss_payoff, 2),
        "total_slippage_cost": round(float(tot_trades * spread_pips * dollar_per_pip), 2),
        "spread_pips": spread_pips
    }

    return trades_df, eq_series, metrics


def get_rolling_15m_telemetry(symbol: str) -> Optional[Dict[str, Any]]:
    """Loads and caches synthetic 15-minute rolling candles sampled across 3 interleaved phases every 5 minutes."""
    norm_sym = symbol.replace("_", "").upper()
    cache_file = PROJECT_ROOT / "data" / "cache" / f"{norm_sym.lower()}_m5_rolling_telemetry.parquet"
    m5_path = PROJECT_ROOT / "data" / "historical" / f"{norm_sym}_M5.parquet"
    if not m5_path.exists() and not cache_file.exists():
        return None

    mtime = m5_path.stat().st_mtime if m5_path.exists() else 0.0
    if norm_sym in _ROLLING_CACHE:
        cached_res, cached_mtime = _ROLLING_CACHE[norm_sym]
        if cached_mtime == mtime:
            return cached_res

    if cache_file.exists():
        try:
            df5 = pd.read_parquet(cache_file)
            df5["time"] = pd.to_datetime(df5["time"], utc=True)
            pip_mult = get_pip_multiplier(symbol)
            atr14 = compute_atr(df5, pip_mult, 14).values
            res = {
                "df": df5,
                "times": df5["time"].values,
                "hours_utc": pd.to_datetime(df5["time"]).dt.hour.values,
                "minutes_utc": pd.to_datetime(df5["time"]).dt.minute.values,
                "open": df5["open"].values,
                "high": df5["high"].values,
                "low": df5["low"].values,
                "close": df5["close"].values,
                "atr14": atr14,
                "m1_probs": df5["m1_probs"].values,
                "m3_long": df5["m3_long"].values,
                "m3_short": df5["m3_short"].values,
                "n_total": len(df5)
            }
            _ROLLING_CACHE[norm_sym] = (res, mtime)
            return res
        except Exception:
            pass

    try:
        df5 = pd.read_parquet(m5_path)
        df5["time"] = pd.to_datetime(df5["time"], utc=True)
        df5.sort_values("time", inplace=True)
        df5.reset_index(drop=True, inplace=True)
        n_total = len(df5)

        m1_continuous_rolling = np.zeros(n_total, dtype=float)
        m3_long_continuous = np.zeros(n_total, dtype=float)
        m3_short_continuous = np.zeros(n_total, dtype=float)

        for phase in range(3):
            indices = np.arange(phase, n_total - 2, 3)
            sub_records = []
            for start_idx in indices:
                end_idx = start_idx + 2
                sub_records.append({
                    "time": df5["time"].iloc[end_idx],
                    "open": df5["open"].iloc[start_idx],
                    "high": df5["high"].iloc[start_idx:end_idx+1].max(),
                    "low": df5["low"].iloc[start_idx:end_idx+1].min(),
                    "close": df5["close"].iloc[end_idx],
                    "volume": df5["volume"].iloc[start_idx:end_idx+1].sum() if "volume" in df5.columns else 100.0,
                    "end_idx": end_idx
                })
            sub_df = pd.DataFrame(sub_records)
            sub_m1 = compute_ml_probabilities(sub_df, symbol, timeframe="M15")
            sub_m3_l = compute_model3_probabilities(sub_df, symbol, direction=1, timeframe="M15")
            sub_m3_s = compute_model3_probabilities(sub_df, symbol, direction=-1, timeframe="M15")

            end_indices = sub_df["end_idx"].values
            m1_continuous_rolling[end_indices] = sub_m1
            m3_long_continuous[end_indices] = sub_m3_l
            m3_short_continuous[end_indices] = sub_m3_s

        # Fill leading zeros
        for arr in [m1_continuous_rolling, m3_long_continuous, m3_short_continuous]:
            mask = arr == 0.0
            idx = np.where(~mask, np.arange(mask.shape[0]), 0)
            np.maximum.accumulate(idx, out=idx)
            arr[:] = arr[idx]

        pip_mult = get_pip_multiplier(symbol)
        atr14 = compute_atr(df5, pip_mult, 14).values

        res = {
            "df": df5,
            "times": df5["time"].values,
            "hours_utc": pd.to_datetime(df5["time"]).dt.hour.values,
            "minutes_utc": pd.to_datetime(df5["time"]).dt.minute.values,
            "open": df5["open"].values,
            "high": df5["high"].values,
            "low": df5["low"].values,
            "close": df5["close"].values,
            "atr14": atr14,
            "m1_probs": m1_continuous_rolling,
            "m3_long": m3_long_continuous,
            "m3_short": m3_short_continuous,
            "n_total": n_total
        }
        _ROLLING_CACHE[norm_sym] = (res, mtime)
        return res
    except Exception:
        return None


def run_rolling_15m_simulation(
    df: Optional[pd.DataFrame],
    symbol: str,
    target_mode: str = "ATR Multipliers",
    sl_atr_mult: float = 1.5,
    sl_buffer_pips: float = 0.0,
    tp_atr_mult: float = 3.0,
    sl_pips: float = 15.0,
    tp_pips: float = 30.0,
    max_hold_bars: int = 12,
    filter_chop: bool = True,
    filter_smc: bool = False,
    session_allowed: Optional[List[Tuple[int, int]]] = None,
    spread_pips: float = 1.0,
    lot_size: float = 0.20,
    capital: float = 100000.0,
    engine_mode: str = "LightGBM ML Conviction",
    long_thresh: float = 0.53,
    short_thresh: float = 0.47,
    enable_breakeven: bool = False,
    breakeven_trigger_pips: float = 10.0,
    breakeven_trigger_atr_mult: float = 0.65,
    breakeven_offset_pips: float = 0.5,
    enable_trailing: bool = False,
    trail_dist_pips: float = 10.0,
    use_meta_model: bool = False,
    meta_threshold: float = 0.08,
    use_model3_gate: bool = False,
    model3_threshold: float = 0.50,
    timeframe: str = "M15",
    enable_midpoint_check: bool = False,
    midpoint_tp_pct: float = 0.50,
    m1_exit_weight: float = 1.0,
    m3_exit_weight: float = 0.0,
    block_rollover: bool = False,
    enable_china_macro_pause: bool = False,
    enable_macro_news_armor: bool = True,
    max_spread_pips: Optional[float] = None,
    long_slope_mode: str = "Off",
    short_slope_mode: str = "Off",
    entry_delay_min: int = 0,
    enable_rolling_alpha_exit: bool = False,
    enable_rolling_grace_10m: bool = True,
    enable_london_fix_filter: bool = False,
    enable_asian_range_filter: bool = False,
    asian_range_max_atr: float = 3.5,
    enable_long_macro_wick_armor: bool = False,
    max_tp_pips_cap: Optional[float] = None,
    enable_anti_chase_pullback: bool = False,
    enable_london_pause: bool = False,
    enable_us_data_armor: bool = False,
    enable_short_overextension_guard: bool = False
) -> Tuple[pd.DataFrame, pd.Series, Dict[str, Any]]:
    """Simulates rolling 15-minute candles evaluated every 5 minutes across 3 interleaved phases."""
    pip_mult = get_pip_multiplier(symbol)
    dollar_per_pip = get_dollar_per_pip(symbol, lot_size)

    tel = get_rolling_15m_telemetry(symbol)
    if tel is None:
        return run_forex_simulation(
            df=df, symbol=symbol, target_mode=target_mode, sl_atr_mult=sl_atr_mult,
            sl_buffer_pips=sl_buffer_pips, tp_atr_mult=tp_atr_mult, sl_pips=sl_pips,
            tp_pips=tp_pips, max_hold_bars=max_hold_bars, filter_chop=filter_chop,
            filter_smc=filter_smc, session_allowed=session_allowed, spread_pips=spread_pips,
            lot_size=lot_size, capital=capital, engine_mode=engine_mode,
            long_thresh=long_thresh, short_thresh=short_thresh, enable_breakeven=enable_breakeven,
            breakeven_trigger_pips=breakeven_trigger_pips,
            breakeven_trigger_atr_mult=breakeven_trigger_atr_mult,
            breakeven_offset_pips=breakeven_offset_pips,
            enable_trailing=enable_trailing,
            trail_dist_pips=trail_dist_pips, use_meta_model=use_meta_model,
            meta_threshold=meta_threshold, use_model3_gate=use_model3_gate,
            model3_threshold=model3_threshold, timeframe=timeframe,
            enable_midpoint_check=enable_midpoint_check, midpoint_tp_pct=midpoint_tp_pct,
            m1_exit_weight=m1_exit_weight, m3_exit_weight=m3_exit_weight,
            block_rollover=block_rollover, enable_china_macro_pause=enable_china_macro_pause,
            enable_macro_news_armor=enable_macro_news_armor,
            max_spread_pips=max_spread_pips, long_slope_mode=long_slope_mode,
            short_slope_mode=short_slope_mode, entry_delay_min=entry_delay_min,
            enable_rolling_15m=False,
            enable_rolling_alpha_exit=enable_rolling_alpha_exit,
            enable_rolling_grace_10m=enable_rolling_grace_10m,
            enable_london_fix_filter=enable_london_fix_filter,
            enable_asian_range_filter=enable_asian_range_filter,
            asian_range_max_atr=asian_range_max_atr,
            enable_long_macro_wick_armor=enable_long_macro_wick_armor,
            max_tp_pips_cap=max_tp_pips_cap,
            enable_anti_chase_pullback=enable_anti_chase_pullback,
            enable_london_pause=enable_london_pause,
            enable_us_data_armor=enable_us_data_armor,
            enable_short_overextension_guard=enable_short_overextension_guard
        )

    n_total = tel["n_total"]
    m5_times = tel["times"]
    m5_open = tel["open"]
    m5_high = tel["high"]
    m5_low = tel["low"]
    m5_close = tel["close"]
    m5_atr14 = tel["atr14"]
    m1_probs = tel["m1_probs"]
    m3_long = tel["m3_long"]
    m3_short = tel["m3_short"]
    hours_utc = tel["hours_utc"]
    minutes_utc = tel["minutes_utc"]

    # Date range window filter if df provided
    start_dt = None
    end_dt = None
    if df is not None and not df.empty:
        start_dt = pd.to_datetime(df["time"].iloc[0], utc=True)
        end_dt = pd.to_datetime(df["time"].iloc[-1], utc=True)

    max_hold_m5 = max_hold_bars * 3
    mid_start_m5 = 3 * max(2, (max_hold_bars // 2) - 2)
    mid_end_m5 = 3 * min(max_hold_bars - 2, (max_hold_bars // 2) + 2)

    trades = []
    in_pos = False
    pos_dir = 0
    pos_entry = 0.0
    pos_entry_idx = 0
    pos_entry_time = None
    pos_sl = 0.0
    pos_tp = 0.0
    pos_tp_pips = 0.0
    pos_sl_pips = 0.0
    pos_be_trigger = 10.0
    trailing_peak = 0.0

    start_idx = 100
    if start_dt is not None:
        idx_match = np.searchsorted(m5_times, np.datetime64(start_dt))
        start_idx = max(100, int(idx_match))

    for i in range(start_idx, n_total - 1):
        curr_time = m5_times[i]
        curr_dt = pd.to_datetime(curr_time, utc=True)
        if end_dt is not None and curr_dt > end_dt and not in_pos:
            break

        curr_hour = hours_utc[i]
        curr_minute = minutes_utc[i]
        curr_date = curr_dt.date()

        if in_pos:
            bars_held = i - pos_entry_idx
            hp = m5_high[i]
            lp = m5_low[i]
            cp = m5_close[i]
            exit_price = None
            exit_reason = None

            # Breakeven adjustment
            if enable_breakeven:
                if pos_dir == 1 and (hp - pos_entry) * pip_mult >= pos_be_trigger:
                    be_level = pos_entry + (breakeven_offset_pips / pip_mult)
                    if be_level > pos_sl:
                        pos_sl = be_level
                elif pos_dir == -1 and (pos_entry - lp) * pip_mult >= pos_be_trigger:
                    be_level = pos_entry - (breakeven_offset_pips / pip_mult)
                    if be_level < pos_sl:
                        pos_sl = be_level

            # Trailing stop adjustment
            if enable_trailing:
                if pos_dir == 1:
                    if hp > trailing_peak:
                        trailing_peak = hp
                        new_sl = trailing_peak - (trail_dist_pips / pip_mult)
                        if new_sl > pos_sl:
                            pos_sl = new_sl
                else:
                    if lp < trailing_peak:
                        trailing_peak = lp
                        new_sl = trailing_peak + (trail_dist_pips / pip_mult)
                        if new_sl < pos_sl:
                            pos_sl = new_sl

            # Position Exit Evaluation
            if pos_dir == 1:
                if lp <= pos_sl:
                    exit_price = pos_sl
                    exit_reason = "Stop-Loss"
                elif hp >= pos_tp:
                    exit_price = pos_tp
                    exit_reason = "Take-Profit"
                elif enable_rolling_alpha_exit and (bars_held >= (2 if enable_rolling_grace_10m else 0)):
                    m1_p = m1_probs[i]
                    if m1_p < 0.50:
                        exit_price = cp
                        exit_reason = "Rolling Conviction Exit"
                elif bars_held >= max_hold_m5:
                    exit_price = cp
                    exit_reason = "Max-Hold Time"
            else:
                if hp >= pos_sl:
                    exit_price = pos_sl
                    exit_reason = "Stop-Loss"
                elif lp <= pos_tp:
                    exit_price = pos_tp
                    exit_reason = "Take-Profit"
                elif enable_rolling_alpha_exit and (bars_held >= (2 if enable_rolling_grace_10m else 0)):
                    m1_p = 1.0 - m1_probs[i]
                    if m1_p < 0.50:
                        exit_price = cp
                        exit_reason = "Rolling Conviction Exit"
                elif bars_held >= max_hold_m5:
                    exit_price = cp
                    exit_reason = "Max-Hold Time"

            if exit_price is not None:
                raw_pips = (exit_price - pos_entry) * pip_mult if pos_dir == 1 else (pos_entry - exit_price) * pip_mult
                net_pips = raw_pips - spread_pips
                dollar_pnl = net_pips * dollar_per_pip
                ret_pct = dollar_pnl / capital
                trades.append({
                    "entry_time": pos_entry_time,
                    "exit_time": curr_time,
                    "symbol": symbol,
                    "direction": "BUY" if pos_dir == 1 else "SELL",
                    "entry_price": pos_entry,
                    "exit_price": exit_price,
                    "pips": round(net_pips, 1),
                    "pnl": round(dollar_pnl, 2),
                    "return": ret_pct,
                    "reason": exit_reason,
                    "bars_held": bars_held // 3,
                    "date": curr_date,
                    "sl_pips": round(pos_sl_pips, 1),
                    "tp_pips": round(pos_tp_pips, 1)
                })
                in_pos = False
                pos_dir = 0
            continue

        # Evaluate Signal Candle: sig_bar = i - 1
        sig_bar = i - 1

        # Session Filter
        if session_allowed:
            in_session = any(start <= curr_hour < end for start, end in session_allowed)
            if not in_session:
                continue

        # Rollover Filter
        if block_rollover and (curr_hour == 21 or curr_hour == 22):
            continue

        # China Macro Pause
        if enable_china_macro_pause:
            if (curr_hour == 1 and curr_minute >= 15) or (curr_hour == 2 and curr_minute <= 30):
                continue

        # Macro News Armor Filter (Block 11:00 & 14:00 UTC)
        if enable_macro_news_armor:
            if curr_hour in [11, 14]:
                continue

        # London 4:00 PM WMR Fix Filter (Block 15:45 to 16:15 UTC; for USDJPY: 14:00 to 16:45 UTC)
        if enable_london_fix_filter or norm_sym == "USDJPY":
            if norm_sym == "USDJPY":
                if (curr_hour == 14 or curr_hour == 15 or (curr_hour == 16 and curr_minute < 45)):
                    continue
            elif enable_london_fix_filter:
                if (curr_hour == 15 and curr_minute >= 45) or (curr_hour == 16 and curr_minute <= 15):
                    continue

        # Friday Afternoon De-risking (Block Friday >= 12:00 UTC for USDJPY)
        if norm_sym == "USDJPY" and curr_dt.weekday() == 4 and curr_hour >= 12:
            continue

        # Post-London NY Liquidity Shield (Block Hour 17:00 UTC for USDJPY)
        if norm_sym == "USDJPY" and curr_hour == 17:
            continue

        # Spread Armor Filter
        if max_spread_pips is not None:
            bar_rng = (m5_high[i] - m5_low[i]) * pip_mult
            cur_atr = max(float(m5_atr14[i]), 1.0)
            vol_mult = 1.0
            if bar_rng > 1.8 * cur_atr:
                vol_mult += min(3.0, (bar_rng - 1.8 * cur_atr) / cur_atr)
            if curr_hour == 21:
                vol_mult *= 3.0
            candle_spread = spread_pips * vol_mult
            if candle_spread > max_spread_pips:
                continue

        # Signal Discovery
        signal = 0
        if "LightGBM" in engine_mode:
            p_m1 = m1_probs[sig_bar]
            if p_m1 >= long_thresh:
                signal = 1
            elif p_m1 <= short_thresh:
                signal = -1

        # Tokyo Post-Fix Long Exhaustion Shield (Ban BUY 01:00 to 02:30 UTC for JPY pairs)
        if signal == 1 and "JPY" in norm_sym:
            if curr_hour == 1 or (curr_hour == 2 and curr_minute <= 30):
                signal = 0

        # Model 3 Gate
        if signal != 0 and use_model3_gate:
            if signal == 1 and m3_long[sig_bar] < model3_threshold:
                signal = 0
            elif signal == -1 and m3_short[sig_bar] < model3_threshold:
                signal = 0

        # Pre-Signal Conviction Slope Gate
        if signal != 0 and (long_slope_mode != "Off" or short_slope_mode != "Off"):
            c0 = m1_probs[sig_bar]
            c_m5 = m1_probs[sig_bar - 1]
            c_m10 = m1_probs[sig_bar - 2]

            if signal == 1 and long_slope_mode != "Off":
                if "T-5m" in long_slope_mode and c0 < c_m5:
                    signal = 0
                elif "T-10m" in long_slope_mode and c0 < c_m10:
                    signal = 0
                elif "Both" in long_slope_mode and (c0 < c_m5 or c0 < c_m10):
                    signal = 0
                elif "Continuous 2-Bar" in long_slope_mode and not (c0 >= c_m5 >= c_m10):
                    signal = 0
            elif signal == -1 and short_slope_mode != "Off":
                if "T-5m" in short_slope_mode and c0 > c_m5:
                    signal = 0
                elif "T-10m" in short_slope_mode and c0 > c_m10:
                    signal = 0
                elif "Both" in short_slope_mode and (c0 > c_m5 or c0 > c_m10):
                    signal = 0
                elif "Continuous 2-Bar" in short_slope_mode and not (c0 <= c_m5 <= c_m10):
                    signal = 0

        # Confirmation Entry Timing / Delay
        if signal != 0:
            entry_idx_eff = i
            if entry_delay_min > 0:
                entry_idx_eff = i + (entry_delay_min // 5)
                if entry_idx_eff >= n_total - 1:
                    continue

            in_pos = True
            pos_dir = signal
            pos_entry_idx = entry_idx_eff
            pos_entry = m5_open[entry_idx_eff]
            pos_entry_time = m5_times[entry_idx_eff]
            trailing_peak = pos_entry

            if "ATR" in target_mode:
                curr_atr = max(m5_atr14[sig_bar] * 1.732, 5.0)
                curr_sl = max(round(curr_atr * sl_atr_mult + sl_buffer_pips, 1), 3.5)
                curr_tp = max(round(curr_atr * tp_atr_mult, 1), 6.0)
                if max_tp_pips_cap is not None and max_tp_pips_cap > 0:
                    curr_tp = min(curr_tp, float(max_tp_pips_cap))
                curr_be = max(round(curr_atr * breakeven_trigger_atr_mult, 1), 3.0)
            else:
                curr_sl = sl_pips + sl_buffer_pips
                curr_tp = tp_pips
                if max_tp_pips_cap is not None and max_tp_pips_cap > 0:
                    curr_tp = min(curr_tp, float(max_tp_pips_cap))
                curr_be = breakeven_trigger_pips

            pos_sl_pips = curr_sl
            pos_tp_pips = curr_tp
            pos_be_trigger = curr_be

            sl_d = curr_sl / pip_mult
            tp_d = curr_tp / pip_mult

            pos_sl = pos_entry - sl_d if pos_dir == 1 else pos_entry + sl_d
            pos_tp = pos_entry + tp_d if pos_dir == 1 else pos_entry - tp_d

    return _build_simulation_metrics(trades, capital, lot_size, spread_pips, dollar_per_pip)


def run_forex_simulation(
    df: pd.DataFrame,
    symbol: str,
    target_mode: str = "ATR Multipliers",
    sl_atr_mult: float = 1.5,
    sl_buffer_pips: float = 0.0,
    tp_atr_mult: float = 3.0,
    sl_pips: float = 15.0,
    tp_pips: float = 30.0,
    max_hold_bars: int = 12,
    filter_chop: bool = True,
    filter_smc: bool = False,
    session_allowed: Optional[List[Tuple[int, int]]] = None,
    spread_pips: float = 0.8,
    lot_size: float = 0.20,
    capital: float = 100000.0,
    engine_mode: str = "LightGBM ML Conviction",
    long_thresh: float = 0.53,
    short_thresh: float = 0.47,
    enable_breakeven: bool = True,
    breakeven_trigger_pips: float = 10.0,
    breakeven_trigger_atr_mult: float = 0.65,
    breakeven_offset_pips: float = 0.5,
    enable_trailing: bool = False,
    trail_dist_pips: float = 10.0,
    use_meta_model: bool = True,
    meta_threshold: float = 0.08,
    use_model3_gate: bool = False,
    model3_threshold: float = 0.50,
    ml_probs_custom: Optional[np.ndarray] = None,
    m3_probs_long: Optional[np.ndarray] = None,
    m3_probs_short: Optional[np.ndarray] = None,
    timeframe: str = "M15",
    enable_midpoint_check: bool = False,
    midpoint_tp_pct: float = 0.50,
    m1_exit_weight: float = 1.0,
    m3_exit_weight: float = 0.0,
    block_rollover: bool = False,
    enable_china_macro_pause: bool = False,
    enable_macro_news_armor: bool = True,
    max_spread_pips: Optional[float] = None,
    long_slope_mode: str = "Off",
    short_slope_mode: str = "Off",
    entry_delay_min: int = 0,
    enable_rolling_15m: bool = False,
    enable_rolling_alpha_exit: bool = False,
    enable_rolling_grace_10m: bool = True,
    enable_london_fix_filter: bool = False,
    enable_asian_range_filter: bool = False,
    asian_range_max_atr: float = 3.5,
    enable_long_macro_wick_armor: bool = False,
    max_tp_pips_cap: Optional[float] = None,
    enable_anti_chase_pullback: bool = False,
    enable_london_pause: bool = False,
    enable_us_data_armor: bool = False,
    enable_short_overextension_guard: bool = False
) -> Tuple[pd.DataFrame, pd.Series, Dict[str, Any]]:
    """Fast step-through simulator for Forex intraday bars."""
    
    if engine_mode == "Advanced M1/M3 Pipeline" and symbol.upper() == "GBPUSD":
        try:
            import os
            parquet_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "15m_system", "data", "gbpusd_m1m3_matrix.parquet")
            if not os.path.exists(parquet_path):
                # Fallback check
                parquet_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "gbpusd_m1m3_matrix.parquet")
                
            if os.path.exists(parquet_path):
                p_df = pd.read_parquet(parquet_path)
                
                # Slicing the dataframe to match the UI's selected date range!
                # The UI passes `df` which is already sliced. We need to match `p_df` to `df`'s index range!
                if not df.empty:
                    start_dt = pd.to_datetime(df['time'].iloc[0], utc=True)
                    end_dt = pd.to_datetime(df['time'].iloc[-1], utc=True)
                    
                    # Convert p_df index to timezone aware UTC if it isn't
                    if p_df.index.tz is None:
                        p_df.index = p_df.index.tz_localize('UTC')
                    
                    p_df = p_df[(p_df.index >= start_dt) & (p_df.index <= end_dt)]
                
                # Filter interactively by sliders
                # Use m1_prob_up and m1_prob_dn if available, otherwise fallback to argmax
                if 'm1_prob_up' in p_df.columns:
                    valid_longs = (p_df['m1_prob_up'] >= long_thresh) & (p_df['gate_success_prob'] >= model3_threshold)
                    valid_shorts = (p_df['m1_prob_dn'] >= (1.0 - short_thresh)) & (p_df['gate_success_prob'] >= model3_threshold)
                else:
                    valid_longs = (p_df['alpha_oos_prediction'] == 1) & (p_df['gate_success_prob'] >= model3_threshold)
                    valid_shorts = (p_df['alpha_oos_prediction'] == -1) & (p_df['gate_success_prob'] >= model3_threshold)
                
                # Apply structural rules
                ny_chop_mask = (p_df['session'] == 'NY_Overlap') & (p_df['london_break_state'] == 0)
                compressed_mask = (p_df['asian_range_z'] < 0) & (p_df['london_break_state'] == 0)
                long_fvg_miss = (p_df['london_break_state'] == 0) & (p_df['fvg_up'] != 1)
                short_fvg_miss = (p_df['london_break_state'] == 0) & (p_df['fvg_dn'] != 1)
                
                valid_longs = valid_longs & ~ny_chop_mask & ~compressed_mask & ~long_fvg_miss
                valid_shorts = valid_shorts & ~ny_chop_mask & ~compressed_mask & ~short_fvg_miss
                
                # Determine executed trades
                p_df['ui_trade'] = 0
                p_df.loc[valid_longs, 'ui_trade'] = 1
                p_df.loc[valid_shorts, 'ui_trade'] = -1
                
                trades = []
                exec_df = p_df[p_df['ui_trade'] != 0].copy()
                
                pip_mult = get_pip_multiplier(symbol)
                dollar_per_pip = get_dollar_per_pip(symbol, lot_size)
                
                for idx, row in exec_df.iterrows():
                    direction = "BUY" if row['ui_trade'] == 1 else "SELL"
                    entry_p = row['Close']
                    
                    if direction == "BUY":
                        if row['gate_label_long'] == 1:
                            pnl_r = row['dynamic_tp_mult']
                            r_reason = "TP Hit"
                        elif row['gate_label_long'] == -1:
                            pnl_r = -1.0 # sl_mult is 1.0
                            r_reason = "SL Hit"
                        else:
                            pnl_r = row['target_ret_16b'] * (entry_p / row['atr_15'])
                            r_reason = "Time Stop"
                    else:
                        if row['gate_label_short'] == 1:
                            pnl_r = row['dynamic_tp_mult']
                            r_reason = "TP Hit"
                        elif row['gate_label_short'] == -1:
                            pnl_r = -1.0
                            r_reason = "SL Hit"
                        else:
                            pnl_r = -row['target_ret_16b'] * (entry_p / row['atr_15'])
                            r_reason = "Time Stop"
                            
                    # Subtract spread
                    pnl_r -= (row['sim_spread'] / row['atr_15'])
                    
                    # Convert to dollar PnL
                    # atr in pips:
                    atr_pips = row['atr_15'] * pip_mult
                    pnl_pips = pnl_r * atr_pips
                    trade_pnl = pnl_pips * dollar_per_pip
                    
                    trades.append({
                        "entry_time": idx,
                        "exit_time": idx + pd.Timedelta(hours=4),
                        "symbol": symbol,
                        "direction": direction,
                        "entry_price": entry_p,
                        "exit_price": entry_p + (pnl_pips / pip_mult) if direction=="BUY" else entry_p - (pnl_pips / pip_mult),
                        "pips": pnl_pips,
                        "pnl": trade_pnl,
                        "return": pnl_r * 100, # Represent % return as R * 1% risk
                        "reason": r_reason,
                        "bars_held": 16,
                        "date": idx.date(),
                        "sl_pips": atr_pips,
                        "tp_pips": atr_pips * row['dynamic_tp_mult']
                    })
                    
                return _build_simulation_metrics(trades, capital, lot_size, spread_pips, dollar_per_pip)
        except Exception as e:
            print(f"Error loading advanced pipeline: {e}")

    if enable_rolling_15m:
        return run_rolling_15m_simulation(
            df=df,
            symbol=symbol,
            target_mode=target_mode,
            sl_atr_mult=sl_atr_mult,
            sl_buffer_pips=sl_buffer_pips,
            tp_atr_mult=tp_atr_mult,
            sl_pips=sl_pips,
            tp_pips=tp_pips,
            max_hold_bars=max_hold_bars,
            filter_chop=filter_chop,
            filter_smc=filter_smc,
            session_allowed=session_allowed,
            spread_pips=spread_pips,
            lot_size=lot_size,
            capital=capital,
            engine_mode=engine_mode,
            long_thresh=long_thresh,
            short_thresh=short_thresh,
            enable_breakeven=enable_breakeven,
            breakeven_trigger_pips=breakeven_trigger_pips,
            breakeven_trigger_atr_mult=breakeven_trigger_atr_mult,
            breakeven_offset_pips=breakeven_offset_pips,
            enable_trailing=enable_trailing,
            trail_dist_pips=trail_dist_pips,
            use_meta_model=use_meta_model,
            meta_threshold=meta_threshold,
            use_model3_gate=use_model3_gate,
            model3_threshold=model3_threshold,
            timeframe=timeframe,
            enable_midpoint_check=enable_midpoint_check,
            midpoint_tp_pct=midpoint_tp_pct,
            m1_exit_weight=m1_exit_weight,
            m3_exit_weight=m3_exit_weight,
            block_rollover=block_rollover,
            enable_china_macro_pause=enable_china_macro_pause,
            enable_macro_news_armor=enable_macro_news_armor,
            max_spread_pips=max_spread_pips,
            long_slope_mode=long_slope_mode,
            short_slope_mode=short_slope_mode,
            entry_delay_min=entry_delay_min,
            enable_rolling_alpha_exit=enable_rolling_alpha_exit,
            enable_rolling_grace_10m=enable_rolling_grace_10m,
            enable_london_fix_filter=enable_london_fix_filter,
            enable_asian_range_filter=enable_asian_range_filter,
            asian_range_max_atr=asian_range_max_atr,
            enable_long_macro_wick_armor=enable_long_macro_wick_armor,
            max_tp_pips_cap=max_tp_pips_cap,
            enable_anti_chase_pullback=enable_anti_chase_pullback,
            enable_london_pause=enable_london_pause,
            enable_us_data_armor=enable_us_data_armor,
            enable_short_overextension_guard=enable_short_overextension_guard
        )

    if df is None or len(df) < 10:
        empty_trades = pd.DataFrame(columns=[
            "entry_time", "exit_time", "symbol", "direction", "entry_price", "exit_price",
            "pips", "pnl", "return", "reason", "bars_held", "date", "sl_pips", "tp_pips"
        ])
        eq_series = pd.Series([capital], index=[pd.Timestamp.now(tz="UTC")])
        metrics = {
            "net_return_pct": 0.0, "total_pips": 0.0, "sharpe": 0.0, "max_dd_pct": 0.0,
            "win_rate_pct": 0.0, "profit_factor": 0.0, "trades": 0, "final_equity": capital,
            "total_traded_dollar": 0.0, "avg_trade_notional": 0.0,
            "win_count": 0, "loss_count": 0, "avg_win_dollar": 0.0, "avg_loss_dollar": 0.0,
            "win_loss_payoff": 0.0
        }
        return empty_trades, eq_series, metrics

    pip_mult = get_pip_multiplier(symbol)
    norm_sym = symbol.replace("m", "").replace(".", "").upper()
    dollar_per_pip = get_dollar_per_pip(symbol, lot_size)

    time_arr = pd.to_datetime(df["time"]).values
    open_arr = df["open"].values
    high_arr = df["high"].values
    low_arr = df["low"].values
    close_arr = df["close"].values
    regimes = df["regime"].values if "regime" in df.columns else np.array(["London Trend"] * len(df))

    # Precalculate ATR (14) array in pips
    if "atr_14" in df.columns:
        atr_arr = df["atr_14"].values
    else:
        prev_c = np.roll(close_arr, 1)
        prev_c[0] = open_arr[0]
        tr = np.maximum(high_arr - low_arr, np.maximum(np.abs(high_arr - prev_c), np.abs(low_arr - prev_c))) * pip_mult
        atr_arr = pd.Series(tr).ewm(span=14, adjust=False).mean().values

    times_dt = pd.to_datetime(df["time"], utc=True)
    times_ny = times_dt.dt.tz_convert("America/New_York")
    hours_ny = times_ny.dt.hour.values
    minutes_ny = times_ny.dt.minute.values
    hours_utc = times_dt.dt.hour.values
    dows_utc = times_dt.dt.weekday.values
    dates = times_ny.dt.date.values

    # Precalculate technical indicators for Multi-Factor & SMC modes
    ema20 = pd.Series(close_arr).ewm(span=20).mean().values
    ema50 = pd.Series(close_arr).ewm(span=50).mean().values
    ema200 = pd.Series(close_arr).ewm(span=200).mean().values

    # Smart Money Concepts: 20-bar Swing High/Low Liquidity Pools & Imbalances
    swing_h20 = pd.Series(high_arr).rolling(20).max().shift(2).bfill().values
    swing_l20 = pd.Series(low_arr).rolling(20).min().shift(2).bfill().values

    c_ser = pd.Series(close_arr)
    o_ser = pd.Series(open_arr)
    h_ser = pd.Series(high_arr)
    l_ser = pd.Series(low_arr)
    rng_ser = np.maximum(h_ser - l_ser, 1e-5)
    lower_wick_ser = np.minimum(c_ser, o_ser) - l_ser
    upper_wick_ser = h_ser - np.maximum(c_ser, o_ser)
    upper_wick_ratio_arr = (upper_wick_ser / rng_ser).values

    swept_low_arr = ((l_ser < swing_l20) & (c_ser > swing_l20) & ((lower_wick_ser / rng_ser) >= 0.25)).values
    swept_high_arr = ((h_ser > swing_h20) & (c_ser < swing_h20) & ((upper_wick_ser / rng_ser) >= 0.25)).values

    fvg_bull_arr = np.zeros(len(df), dtype=bool)
    fvg_bear_arr = np.zeros(len(df), dtype=bool)
    if len(df) >= 3:
        fvg_bull_arr[2:] = l_ser.values[2:] > h_ser.values[:-2]
        fvg_bear_arr[2:] = h_ser.values[2:] < l_ser.values[:-2]

    # MACD (12, 26, 9)
    fast_ema = pd.Series(close_arr).ewm(span=12).mean()
    slow_ema = pd.Series(close_arr).ewm(span=26).mean()
    macd_line = fast_ema - slow_ema
    macd_signal = macd_line.ewm(span=9).mean()
    macd_hist = (macd_line - macd_signal).values

    # Precalculate ML probabilities if LightGBM mode
    ml_probs = None
    meta_probs = None
    if "LightGBM" in engine_mode:
        if ml_probs_custom is not None:
            ml_probs = ml_probs_custom
        else:
            ml_probs = compute_ml_probabilities(df, symbol, timeframe=timeframe)
        if use_meta_model:
            meta_probs = compute_meta_probabilities(df, symbol, ml_probs, regimes)
        if use_model3_gate or m3_exit_weight > 0.0:
            if m3_probs_long is None:
                m3_probs_long = compute_model3_probabilities(df, symbol, direction=1, timeframe=timeframe)
            if m3_probs_short is None:
                m3_probs_short = compute_model3_probabilities(df, symbol, direction=-1, timeframe=timeframe)

    # Precompute Research Defensive Arrays (Zero-Lookahead Causal Guards)
    asian_range_arr = None
    if enable_asian_range_filter:
        if "asian_range_vs_atr" in df.columns:
            asian_range_arr = df["asian_range_vs_atr"].values
        else:
            try:
                dt_utc = pd.to_datetime(df["time"], utc=True)
                df_date_only = dt_utc.dt.date
                asian_mask = dt_utc.dt.hour.between(0, 6)
                asian_h = df[asian_mask].groupby(df_date_only)["high"].max().rename("ah")
                asian_l = df[asian_mask].groupby(df_date_only)["low"].min().rename("al")
                df_asian = pd.DataFrame({"_d": df_date_only}).merge(pd.concat([asian_h, asian_l], axis=1), left_on="_d", right_index=True, how="left")
                ah = df_asian["ah"].ffill().values
                al = df_asian["al"].ffill().values
                cur_atr = np.maximum(atr_arr, 1.0)
                asian_range_arr = (ah - al) * pip_mult / cur_atr
            except Exception:
                asian_range_arr = None

    bund_ret_arr = None
    if enable_long_macro_wick_armor:
        if "bund_ret_1d" in df.columns:
            bund_ret_arr = df["bund_ret_1d"].values
        else:
            try:
                from data.macro_data_loader import fetch_europe_macro_history
                eu_m = fetch_europe_macro_history()
                if "bund_ret_1d" in eu_m.columns:
                    eu_lagged = eu_m[["bund_ret_1d"]].shift(1).reset_index().rename(columns={"Date": "_date", "index": "_date"})
                    common_m_dt = "datetime64[ms, UTC]"
                    eu_lagged["_date"] = pd.to_datetime(eu_lagged["_date"], utc=True).dt.normalize().astype(common_m_dt)
                    df_m_temp = pd.DataFrame({"time": pd.to_datetime(df["time"], utc=True)})
                    df_m_temp["_date"] = df_m_temp["time"].dt.normalize().astype(common_m_dt)
                    merged_bund = pd.merge_asof(df_m_temp.sort_values("_date"), eu_lagged.sort_values("_date"), on="_date", direction="backward")
                    bund_ret_arr = merged_bund["bund_ret_1d"].fillna(0.0).values
            except Exception:
                bund_ret_arr = None

    # Anti-chase microstructure indicators (RSI-2 and BB %B)
    rsi2_arr = None
    bb_pct_b_arr = None
    if enable_anti_chase_pullback:
        if "rsi_2" in df.columns:
            rsi2_arr = df["rsi_2"].values
        else:
            delta = c_ser.diff()
            g = delta.clip(lower=0).ewm(span=2, adjust=False).mean()
            l = (-delta.clip(upper=0)).ewm(span=2, adjust=False).mean()
            rsi2_arr = (100.0 - (100.0 / (1.0 + g / (l + 1e-10)))).values
        if "bb_pct_b" in df.columns:
            bb_pct_b_arr = df["bb_pct_b"].values
        else:
            sma20 = c_ser.rolling(20, min_periods=1).mean()
            std20 = c_ser.rolling(20, min_periods=1).std().fillna(1e-5)
            bb_pct_b_arr = ((c_ser - (sma20 - 2.0 * std20)) / (4.0 * std20 + 1e-8)).values

    # Short-side overextension guard (dist_ema200 and copper momentum)
    dist_ema200_arr = None
    copper_ret_arr = None
    if enable_short_overextension_guard:
        if "dist_ema200_atr" in df.columns:
            dist_ema200_arr = df["dist_ema200_atr"].values
        else:
            e200_s = c_ser.ewm(span=200, adjust=False).mean()
            c_atr_s = np.maximum(atr_arr / pip_mult, 1e-5)
            dist_ema200_arr = ((c_ser - e200_s) / c_atr_s).values
        if "copper_ret_1d" in df.columns:
            copper_ret_arr = df["copper_ret_1d"].values

    trades = []
    in_pos = False
    pos_dir = 0  # +1 for BUY, -1 for SELL
    pos_entry = 0.0
    pos_entry_time = None
    pos_entry_idx = 0
    pos_sl = 0.0
    pos_tp = 0.0
    pos_be_trigger = 0.0
    pos_sl_pips_curr = 0.0
    pos_tp_pips_curr = 0.0
    trailing_peak = 0.0

    n_bars = len(df)
    start_idx = 205 if len(df) > 250 else max(5, min(20, len(df) // 4))

    for i in range(start_idx, n_bars - 1):
        curr_time = time_arr[i]
        curr_date = dates[i]
        curr_regime = regimes[i]
        curr_hour = hours_ny[i]
        curr_minute = minutes_ny[i]
        curr_hour_utc = hours_utc[i]

        # 1. Manage Active Position
        if in_pos:
            bars_held = i - pos_entry_idx
            high_price = high_arr[i]
            low_price = low_arr[i]
            exit_price = None
            exit_reason = None

            # Breakeven Stop Adjustment
            if enable_breakeven:
                if pos_dir == 1:
                    gain_pips = (high_price - pos_entry) * pip_mult
                    if gain_pips >= pos_be_trigger and pos_sl < pos_entry:
                        pos_sl = pos_entry + (breakeven_offset_pips / pip_mult)
                else:
                    gain_pips = (pos_entry - low_price) * pip_mult
                    if gain_pips >= pos_be_trigger and pos_sl > pos_entry:
                        pos_sl = pos_entry - (breakeven_offset_pips / pip_mult)

            # Trailing Stop Adjustment
            if enable_trailing:
                if pos_dir == 1:
                    if high_price > trailing_peak:
                        trailing_peak = high_price
                        new_sl = trailing_peak - (trail_dist_pips / pip_mult)
                        if new_sl > pos_sl:
                            pos_sl = new_sl
                else:
                    if low_price < trailing_peak:
                        trailing_peak = low_price
                        new_sl = trailing_peak + (trail_dist_pips / pip_mult)
                        if new_sl < pos_sl:
                            pos_sl = new_sl

            # Check Stop Loss / Take Profit / Time Expiry
            if pos_dir == 1:  # LONG
                if low_price <= pos_sl:
                    exit_price = pos_sl
                    exit_reason = "Stop-Loss"
                elif high_price >= pos_tp:
                    exit_price = pos_tp
                    exit_reason = "Take-Profit"
                elif enable_rolling_alpha_exit and (bars_held >= (1 if enable_rolling_grace_10m else 0)):
                    m1_p = ml_probs[i - 1] if ml_probs is not None else 0.50
                    if m1_p < 0.50:
                        exit_price = close_arr[i]
                        exit_reason = "Rolling Conviction Exit"
                elif bars_held >= max_hold_bars:
                    exit_price = close_arr[i]
                    exit_reason = "Max-Hold Time"
            else:  # SHORT
                if high_price >= pos_sl:
                    exit_price = pos_sl
                    exit_reason = "Stop-Loss"
                elif low_price <= pos_tp:
                    exit_price = pos_tp
                    exit_reason = "Take-Profit"
                elif enable_rolling_alpha_exit and (bars_held >= (1 if enable_rolling_grace_10m else 0)):
                    m1_p = (1.0 - ml_probs[i - 1]) if ml_probs is not None else 0.50
                    if m1_p < 0.50:
                        exit_price = close_arr[i]
                        exit_reason = "Rolling Conviction Exit"
                elif bars_held >= max_hold_bars:
                    exit_price = close_arr[i]
                    exit_reason = "Max-Hold Time"

            if exit_price is not None:
                if pos_dir == 1:
                    raw_pips = (exit_price - pos_entry) * pip_mult
                else:
                    raw_pips = (pos_entry - exit_price) * pip_mult

                net_pips = raw_pips - spread_pips
                dollar_pnl = net_pips * dollar_per_pip
                ret_pct = dollar_pnl / capital

                trades.append({
                    "entry_time": pos_entry_time if pos_entry_time is not None else time_arr[pos_entry_idx],
                    "exit_time": curr_time,
                    "symbol": symbol,
                    "direction": "BUY" if pos_dir == 1 else "SELL",
                    "entry_price": pos_entry,
                    "exit_price": exit_price,
                    "pips": round(net_pips, 1),
                    "pnl": round(dollar_pnl, 2),
                    "return": ret_pct,
                    "reason": exit_reason,
                    "bars_held": bars_held,
                    "date": curr_date,
                    "sl_pips": round(pos_sl_pips_curr, 1),
                    "tp_pips": round(pos_tp_pips_curr, 1)
                })
                in_pos = False
                pos_dir = 0
            continue

        # 2. Check Session Filter (Focus on London 07-11 UTC & NY 12-17 UTC)
        if session_allowed:
            in_session = any(start <= curr_hour < end for start, end in session_allowed)
            if not in_session:
                continue
        else:
            # Default institutional session window: 07:00 to 17:00 UTC
            if not (7 <= curr_hour <= 17):
                continue

        # 2b. Rollover Filter (Block 16:45 to 17:30 ET -> 21:00 UTC)
        if block_rollover and (curr_hour == 17 or curr_hour_utc == 21 or (curr_hour == 16 and curr_minute >= 45)):
            continue

        # 2c. China Macroeconomic Release Pause (01:15 to 02:30 UTC Asian Morning)
        if enable_china_macro_pause:
            # Pauses trade entries 15m before China Caixin Manufacturing PMI / GDP releases
            if (curr_hour_utc == 1 and curr_minute >= 15) or (curr_hour_utc == 2 and curr_minute <= 30):
                continue

        # 2d. Macro News Armor Filter (Block 11:00 UTC / 7:00 AM NY & 14:00 UTC / 10:00 AM NY)
        if enable_macro_news_armor:
            if curr_hour_utc in [11, 14] or curr_hour in [7, 10]:
                continue

        # 2e. London 4 PM Fix Filter (Block 15:45 to 16:15 UTC; for USDJPY: 14:00 to 16:45 UTC)
        if enable_london_fix_filter or norm_sym == "USDJPY":
            if norm_sym == "USDJPY":
                if (curr_hour_utc == 14 or curr_hour_utc == 15 or (curr_hour_utc == 16 and curr_minute < 45)):
                    continue
            elif enable_london_fix_filter:
                if (curr_hour_utc == 15 and curr_minute >= 45) or (curr_hour_utc == 16 and curr_minute <= 15):
                    continue

        # Friday Afternoon De-risking (Block Friday >= 12:00 UTC for USDJPY)
        if norm_sym == "USDJPY" and dows_utc[i] == 4 and curr_hour_utc >= 12:
            continue

        # Post-London NY Liquidity Shield (Block Hour 17:00 UTC for USDJPY)
        if norm_sym == "USDJPY" and curr_hour_utc == 17:
            continue

        # 2f. Asian Range Overextension Armor
        if enable_asian_range_filter and asian_range_arr is not None:
            if asian_range_arr[i - 1] > asian_range_max_atr:
                continue

        # 2g. London Open Pause (06:45 to 07:15 UTC Liquidity Sweeps)
        if enable_london_pause:
            if (curr_hour_utc == 6 and curr_minute >= 45) or (curr_hour_utc == 7 and curr_minute <= 15):
                continue

        # 2h. US High-Impact Macro Data Armor (12:15 to 13:45 UTC CPI/NFP Whipsaws)
        if enable_us_data_armor:
            t_min_utc = curr_hour_utc * 60 + curr_minute
            if 735 <= t_min_utc <= 825:
                continue

        # 2d. Spread Armor Filter
        if max_spread_pips is not None:
            if "spread" in df.columns:
                candle_spread = float(df["spread"].iloc[i])
            else:
                bar_range_pips = (high_arr[i] - low_arr[i]) * pip_mult
                cur_atr = max(float(atr_arr[i]), 1.0)
                vol_mult = 1.0
                if bar_range_pips > 1.8 * cur_atr:
                    # Volatility expansion shock (e.g. CPI/NFP news candle) expands broker spread
                    vol_mult += min(3.0, (bar_range_pips - 1.8 * cur_atr) / cur_atr)
                if curr_hour == 21:
                    vol_mult *= 3.0  # Interbank rollover liquidity gap
                candle_spread = spread_pips * vol_mult

            if candle_spread > max_spread_pips:
                continue

        # 3. Check HMM Regime Filter (4 States: Chop, Bull Trend, Bear Trend, Expansion)
        if filter_chop and "Chop" in str(curr_regime):
            continue

        # 4. Entry Signals Generator (Alpha Engine)
        signal = 0

        if "LightGBM" in engine_mode and ml_probs is not None:
            # Engine 1: LightGBM High-Conviction Probability
            prob = ml_probs[i - 1]
            if prob >= long_thresh:
                # Disallow buying directly against a strong Bear Trend (if HMM filter enabled)
                if not filter_chop or "Bear" not in str(curr_regime):
                    signal = 1
            elif prob <= short_thresh:
                # Disallow selling directly against a strong Bull Trend (if HMM filter enabled)
                if not filter_chop or "Bull" not in str(curr_regime):
                    signal = -1

            # Long Macro Wick Rejection Armor (Block BUY when bund yields falling & upper rejection wick printed)
            if signal == 1 and enable_long_macro_wick_armor:
                bund_val = bund_ret_arr[i - 1] if bund_ret_arr is not None else 0.0
                wick_val = upper_wick_ratio_arr[i - 1] if upper_wick_ratio_arr is not None else 0.0
                if bund_val <= 0.0 and wick_val > 0.20:
                    signal = 0

            # Anti-Chase Microstructure Pullback Filter (RSI-2 / BB %B)
            if signal != 0 and enable_anti_chase_pullback:
                if rsi2_arr is not None and bb_pct_b_arr is not None:
                    r2 = rsi2_arr[i - 1]
                    bp = bb_pct_b_arr[i - 1]
                    if signal == 1 and not (r2 < 45 or bp < 0.45):
                        signal = 0  # Chasing overbought highs
                    elif signal == -1 and not (r2 > 55 or bp > 0.55):
                        signal = 0  # Chasing oversold lows

            # Short-Side Overextension Guard (dist_ema200 < -0.80 & copper momentum >= -0.003)
            if signal == -1 and enable_short_overextension_guard:
                if dist_ema200_arr is not None:
                    d200 = dist_ema200_arr[i - 1]
                    cop_ret = copper_ret_arr[i - 1] if copper_ret_arr is not None else 0.0
                    if d200 < -0.80 and cop_ret >= -0.003:
                        signal = 0  # Stretched >0.8x ATR below EMA200 without copper breakdown
        elif "Multi-Factor" in engine_mode:
            # Engine 2: Multi-Factor Trend & Pullback Alignment
            c0, o0 = close_arr[i - 1], open_arr[i - 1]
            c1, o1 = close_arr[i - 2], open_arr[i - 2]
            e20, e50, e200 = ema20[i - 1], ema50[i - 1], ema200[i - 1]
            
            # Long: Above 200 EMA, EMA20 > EMA50, previous bar finished pullback, now breaking up
            if c0 > e200 and e20 > e50 and c1 < o1 and c0 > high_arr[i - 2] and c0 > e20:
                if not filter_chop or "Bear" not in str(curr_regime):
                    signal = 1
            # Short: Below 200 EMA, EMA20 < EMA50, previous bar bounced, now breaking down
            elif c0 < e200 and e20 < e50 and c1 > o1 and c0 < low_arr[i - 2] and c0 < e20:
                if not filter_chop or "Bull" not in str(curr_regime):
                    signal = -1
        else:
            # Fallback if standalone SMC engine is explicitly requested
            if swept_low_arr[i - 1] or fvg_bull_arr[i - 1]:
                if close_arr[i - 1] > ema20[i - 1] and macd_hist[i - 1] > 0 and (not filter_chop or "Bear" not in str(curr_regime)):
                    signal = 1
            elif swept_high_arr[i - 1] or fvg_bear_arr[i - 1]:
                if close_arr[i - 1] < ema20[i - 1] and macd_hist[i - 1] < 0 and (not filter_chop or "Bull" not in str(curr_regime)):
                    signal = -1

        # 5. Smart Money Concepts (SMC & Sweeps) Institutional Confluence Gate
        if signal != 0 and filter_smc:
            lb = max(0, i - 5)
            recent_bull_sweep = np.any(swept_low_arr[lb:i])
            recent_bear_sweep = np.any(swept_high_arr[lb:i])
            recent_fvg_bull = np.any(fvg_bull_arr[lb:i])
            recent_fvg_bear = np.any(fvg_bear_arr[lb:i])

            c0 = close_arr[i - 1]
            if signal == 1:
                smc_bull_ok = (recent_bull_sweep or recent_fvg_bull) and (c0 > ema20[i - 1]) and (macd_hist[i - 1] > 0)
                if not smc_bull_ok:
                    signal = 0  # Filtered by SMC
            elif signal == -1:
                smc_bear_ok = (recent_bear_sweep or recent_fvg_bear) and (c0 < ema20[i - 1]) and (macd_hist[i - 1] < 0)
                if not smc_bear_ok:
                    signal = 0  # Filtered by SMC

        # Rule 2: Tokyo Post-Fix Long Exhaustion Shield (Ban BUY 01:00 to 02:30 UTC for JPY pairs)
        if signal == 1 and "JPY" in norm_sym:
            if curr_hour_utc == 1 or (curr_hour_utc == 2 and curr_minute <= 30):
                signal = 0

        # 6. Secondary Meta-Model Execution Gate
        if signal != 0 and meta_probs is not None:
            p_meta = meta_probs[i - 1]
            if p_meta < meta_threshold:
                signal = 0  # Signal vetoed by Meta-Model due to low trade success probability

        # 7. Model 3 Cross-Asset & Triangular Confluence Gate
        if signal != 0 and use_model3_gate:
            if signal == 1 and m3_probs_long is not None:
                p_m3 = m3_probs_long[i - 1]
                if p_m3 < model3_threshold:
                    signal = 0  # Signal vetoed by Model 3 Cross-Asset Confluence
            elif signal == -1 and m3_probs_short is not None:
                p_m3 = m3_probs_short[i - 1]
                if p_m3 < model3_threshold:
                    signal = 0  # Signal vetoed by Model 3 Cross-Asset Confluence

        # 8. Pre-Signal Slope Gate (M1 Conviction Velocity at T-5m / T-10m)
        if signal != 0 and (long_slope_mode != "Off" or short_slope_mode != "Off"):
            c0, c_m5, c_m10 = None, None, None
            if "15" in str(timeframe).lower():
                m5_tel = get_m5_telemetry(symbol)
                if m5_tel is not None:
                    m5_idx = np.searchsorted(m5_tel["times"], curr_time)
                    t0 = m5_idx - 1
                    if t0 >= 2 and t0 < m5_tel["len"]:
                        c0 = m5_tel["m1_probs"][t0]
                        c_m5 = m5_tel["m1_probs"][t0 - 1]
                        c_m10 = m5_tel["m1_probs"][t0 - 2]
            elif "5" in str(timeframe).lower() and ml_probs is not None:
                t0 = i - 1
                if t0 >= 2:
                    c0 = ml_probs[t0]
                    c_m5 = ml_probs[t0 - 1]
                    c_m10 = ml_probs[t0 - 2]

            if c0 is not None and c_m5 is not None and c_m10 is not None:
                if signal == 1 and long_slope_mode != "Off":
                    if "T-5m" in long_slope_mode and c0 < c_m5:
                        signal = 0
                    elif "T-10m" in long_slope_mode and c0 < c_m10:
                        signal = 0
                    elif "Both" in long_slope_mode and (c0 < c_m5 or c0 < c_m10):
                        signal = 0
                    elif "Continuous 2-Bar" in long_slope_mode and not (c0 >= c_m5 >= c_m10):
                        signal = 0
                elif signal == -1 and short_slope_mode != "Off":
                    # For SELL, bearish conviction rising means raw M1 probability is dropping
                    if "T-5m" in short_slope_mode and c0 > c_m5:
                        signal = 0
                    elif "T-10m" in short_slope_mode and c0 > c_m10:
                        signal = 0
                    elif "Both" in short_slope_mode and (c0 > c_m5 or c0 > c_m10):
                        signal = 0
                    elif "Continuous 2-Bar" in short_slope_mode and not (c0 <= c_m5 <= c_m10):
                        signal = 0

        # 9. Confirmation Entry Timing / Delay (T+0, T+5m, T+10m, T+15m)
        entry_price_eff = open_arr[i]
        entry_time_eff = curr_time
        if signal != 0 and entry_delay_min > 0:
            if "15" in str(timeframe).lower():
                m5_tel = get_m5_telemetry(symbol)
                if m5_tel is not None:
                    m5_idx = np.searchsorted(m5_tel["times"], curr_time)
                    delay_bars = entry_delay_min // 5
                    delayed_idx = m5_idx + delay_bars
                    if delayed_idx < m5_tel["len"]:
                        entry_price_eff = m5_tel["open"][delayed_idx]
                        entry_time_eff = m5_tel["times"][delayed_idx]
            elif "5" in str(timeframe).lower():
                delay_bars = entry_delay_min // 5
                delayed_i = i + delay_bars
                if delayed_i < len(df):
                    entry_price_eff = open_arr[delayed_i]
                    entry_time_eff = time_arr[delayed_i]

        if signal != 0:
            in_pos = True
            pos_dir = signal
            pos_entry = entry_price_eff
            pos_entry_time = entry_time_eff
            pos_entry_idx = i
            trailing_peak = pos_entry

            if "ATR" in target_mode:
                curr_atr = atr_arr[i - 1] if not np.isnan(atr_arr[i - 1]) and atr_arr[i - 1] > 0 else 10.0
                curr_sl = max(round(curr_atr * sl_atr_mult + sl_buffer_pips, 1), 3.5)
                curr_tp = max(round(curr_atr * tp_atr_mult, 1), 6.0)
                if max_tp_pips_cap is not None and max_tp_pips_cap > 0:
                    curr_tp = min(curr_tp, float(max_tp_pips_cap))
                curr_be = max(round(curr_atr * breakeven_trigger_atr_mult, 1), 3.0)
            else:
                curr_sl = sl_pips + sl_buffer_pips
                curr_tp = tp_pips
                if max_tp_pips_cap is not None and max_tp_pips_cap > 0:
                    curr_tp = min(curr_tp, float(max_tp_pips_cap))
                curr_be = breakeven_trigger_pips

            pos_sl_pips_curr = curr_sl
            pos_tp_pips_curr = curr_tp
            pos_be_trigger = curr_be

            if signal == 1:
                pos_sl = pos_entry - (curr_sl / pip_mult)
                pos_tp = pos_entry + (curr_tp / pip_mult)
            else:
                pos_sl = pos_entry + (curr_sl / pip_mult)
                pos_tp = pos_entry - (curr_tp / pip_mult)

    return _build_simulation_metrics(trades, capital, lot_size, spread_pips, dollar_per_pip)


def optimize_parameters(
    df: pd.DataFrame,
    symbol: str,
    target_mode: str = "ATR Multipliers",
    date_range: str = "3 Months",
    lot_size: float = 0.20,
    capital: float = 100000.0,
    spread_pips: float = 1.0,
    top_n: int = 5
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Runs a parameter search across candidate geometries and risk guards, ranking by profit factor & pips."""
    from data.db_manager import record_optimization_run

    pip_mult = get_pip_multiplier(symbol)
    candidates = []

    if "ATR" in target_mode:
        for sl_mult in [1.0, 1.5, 2.0, 3.0, 4.0, 5.0]:
            for tp_mult in [1.5, 2.5, 3.5, 5.0, 7.0, 10.0]:
                if tp_mult >= sl_mult:
                    candidates.append({
                        "target_mode": "ATR Multipliers",
                        "sl_atr_mult": sl_mult,
                        "tp_atr_mult": tp_mult,
                        "max_hold_bars": 12,
                        "enable_breakeven": True,
                        "use_meta_model": True,
                        "meta_threshold": 0.08
                    })
                    candidates.append({
                        "target_mode": "ATR Multipliers",
                        "sl_atr_mult": sl_mult,
                        "tp_atr_mult": tp_mult,
                        "max_hold_bars": 14,
                        "enable_breakeven": True,
                        "use_meta_model": True,
                        "meta_threshold": 0.12
                    })
        candidates.append({
            "target_mode": "ATR Multipliers",
            "sl_atr_mult": 1.5,
            "tp_atr_mult": 3.0,
            "max_hold_bars": 12,
            "enable_breakeven": False,
            "use_meta_model": True,
            "meta_threshold": 0.08
        })
    else:
        avg_candle_range = float((df["high"] - df["low"]).mean() * pip_mult) if not df.empty else 8.0
        if avg_candle_range < 5.0:
            sl_levels = [6.0, 8.0, 10.0, 12.0]
        elif avg_candle_range < 12.0:
            sl_levels = [10.0, 12.0, 15.0, 18.0]
        else:
            sl_levels = [18.0, 22.0, 28.0, 35.0]

        for sl in sl_levels:
            for rr in [1.5, 2.0, 2.5]:
                tp = round(sl * rr, 1)
                be_trig = round(sl * 0.65, 1)
                candidates.append({
                    "target_mode": "Fixed Pips",
                    "sl_pips": sl,
                    "tp_pips": tp,
                    "max_hold_bars": 12,
                    "enable_breakeven": True,
                    "breakeven_trigger_pips": be_trig,
                    "use_meta_model": True,
                    "meta_threshold": 0.08
                })
                candidates.append({
                    "target_mode": "Fixed Pips",
                    "sl_pips": sl,
                    "tp_pips": tp,
                    "max_hold_bars": 14,
                    "enable_breakeven": True,
                    "breakeven_trigger_pips": be_trig,
                    "use_meta_model": True,
                    "meta_threshold": 0.12
                })
        candidates.append({
            "target_mode": "Fixed Pips",
            "sl_pips": sl_levels[1],
            "tp_pips": round(sl_levels[1] * 2.0, 1),
            "max_hold_bars": 12,
            "enable_breakeven": False,
            "breakeven_trigger_pips": round(sl_levels[1] * 0.65, 1),
            "use_meta_model": True,
            "meta_threshold": 0.08
        })

    records = []
    for p in candidates:
        trades_df, eq_series, m = run_forex_simulation(
            df=df,
            symbol=symbol,
            target_mode=p.get("target_mode", "ATR Multipliers"),
            sl_atr_mult=p.get("sl_atr_mult", 1.5),
            tp_atr_mult=p.get("tp_atr_mult", 3.0),
            sl_pips=p.get("sl_pips", 15.0),
            tp_pips=p.get("tp_pips", 30.0),
            max_hold_bars=p["max_hold_bars"],
            enable_breakeven=p["enable_breakeven"],
            breakeven_trigger_pips=p.get("breakeven_trigger_pips", 10.0),
            spread_pips=spread_pips,
            use_meta_model=p["use_meta_model"],
            meta_threshold=p["meta_threshold"],
            long_thresh=p.get("long_thresh", 0.53),
            short_thresh=p.get("short_thresh", 0.47),
            filter_smc=p.get("filter_smc", False),
            lot_size=lot_size,
            capital=capital
        )
        if "ATR" in target_mode:
            sl_label = f"{p['sl_atr_mult']:.1f}x ATR"
            tp_label = f"{p['tp_atr_mult']:.1f}x ATR"
            be_label = "Auto (+0.65x)" if p["enable_breakeven"] else "Off"
        else:
            sl_label = f"{p['sl_pips']}p"
            tp_label = f"{p['tp_pips']}p"
            be_label = f"+{p.get('breakeven_trigger_pips', 10.0)}p" if p["enable_breakeven"] else "Off"

        records.append({
            "SL Target": sl_label,
            "TP Target": tp_label,
            "Hold": p["max_hold_bars"],
            "BE": be_label,
            "Meta": f">{p['meta_threshold']}",
            "Win Rate": f"{m['win_rate_pct']:.1f}%",
            "Profit Factor": m["profit_factor"],
            "Total Pips": m["total_pips"],
            "Trades": m["trades"],
            "Net Return": f"{m['net_return_pct']:+.2f}%",
            "_raw_pf": m["profit_factor"],
            "_raw_wr": m["win_rate_pct"],
            "_raw_pips": m["total_pips"],
            "_raw_ret": m["net_return_pct"],
            "_params": p
        })

    ranked_df = pd.DataFrame(records).sort_values(by=["_raw_pf", "_raw_pips"], ascending=False)
    best_candidate = ranked_df.iloc[0]["_params"]

    # Record to DB history
    try:
        best_row = ranked_df.iloc[0]
        record_optimization_run(
            symbol=symbol,
            date_range=date_range,
            best_params=best_candidate,
            win_rate=float(best_row["_raw_wr"]),
            profit_factor=float(best_row["_raw_pf"]),
            net_return=float(best_row["_raw_ret"]),
            total_pips=float(best_row["_raw_pips"]),
            trades_count=int(best_row["Trades"])
        )
    except Exception:
        pass

    display_df = ranked_df.drop(columns=["_raw_pf", "_raw_wr", "_raw_pips", "_raw_ret", "_params"]).head(top_n).reset_index(drop=True)
    return display_df, best_candidate
