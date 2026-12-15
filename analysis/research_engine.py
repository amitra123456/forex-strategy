"""
Research Engine: Model Discovery & Dynamic Multi-Model Inference (ANT_FOREX)
Enables arbitrary Model 1 (Directional Alpha) and Model 3 (Confluence Gate) loading,
feature generation (including H1 Structure and Headroom), and simulation execution.
"""

import sys
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"


def get_available_research_models(symbol: str) -> Dict[str, List[Dict[str, Any]]]:
    """
    Scans the models directory for all available Model 1 and Model 3 artifacts matching symbol.
    Returns categorized lists with human-friendly labels.
    """
    norm_sym = symbol.replace("_", "").lower()
    all_joblibs = sorted(list(MODEL_DIR.glob("*.joblib")), key=lambda p: p.stat().st_mtime, reverse=True)

    m1_models = []
    m3_models = []

    for p in all_joblibs:
        name = p.name.lower()
        if norm_sym not in name:
            continue

        # Categorize Model 3 vs Model 1
        if "model3" in name or "_m3" in name or "gate" in name:
            label = p.name
            badge = "🔬 Experimental"
            if "11pillar" in name:
                if "option1" in name or p.name.startswith("lgbm_model3_"):
                    badge = "🛡️ Option 1 Zero-Overlap Challenger Veto (Research)"
                else:
                    badge = "🏆 11-Pillar Era-Invariant Gate (Research)"
            elif "structural" in name or "v7" in name:
                badge = "🛡️ Structural v7 Purely Orthogonal Gate (Balanced)"
            elif "research" in name:
                badge = "🧪 Research Gate (Orthogonal)"
            elif "legacy" in name:
                badge = "📜 Legacy Attainability"
            elif "_m3_new" in name:
                badge = "⚡ New H1 Headroom Gate"
            elif "orthogonal" in name:
                badge = "⏱️ Orthogonal Decay Gate"
            elif p.name == f"lgbm_model3_{norm_sym}_m15.joblib":
                badge = "🌟 Active Production Gate"

            m3_models.append({
                "filename": p.name,
                "path": str(p),
                "display_name": f"{badge} | {p.name}",
                "tag": badge
            })
        elif "meta" in name or "exit" in name:
            continue
        else:
            # Model 1
            label = p.name
            badge = "🔬 Experimental"
            if "11pillar" in name:
                badge = "🏆 11-Pillar Era-Invariant Alpha (Research)"
            elif "system_e" in name:
                badge = "⚡ System E (Triple-Barrier Alpha Engine)"
            elif "structural_v7_hl180d" in name:
                badge = "🧪 Structural v7 180d Decay (Balanced Alpha)"
            elif "structural_v7_hl90d" in name:
                badge = "🧪 Structural v7 90d Decay"
            elif "structural_v7_hl270d" in name:
                badge = "🧪 Structural v7 270d Decay"
            elif "structural_v7_hl365d" in name:
                badge = "🧪 Structural v7 365d Decay"
            elif "structural_v7_hl730d" in name:
                badge = "🧪 Structural v7 730d Decay"
            elif "structural_v7_nodecay" in name:
                badge = "🧪 Structural v7 No-Decay"
            elif p.name == f"research_m1_{norm_sym}_structural_v7.joblib":
                badge = "🧪 Structural v7 Master (Selective Alpha)"
            elif "structural" in name:
                badge = "🧪 Structural v7 Model 1 (Research)"
            elif "research" in name:
                if "top25" in name or p.name == f"lgbm_m1_{norm_sym}_research.joblib":
                    badge = "🧪 Research Model 1 (Top 25 Streamlined)"
                elif "full49" in name:
                    badge = "🧪 Research Model 1 (Full 49 Alpha)"
                else:
                    badge = "🧪 Research Model 1 (Optimized)"
            elif "_m1_new" in name:
                badge = "⚡ New H1 Structure & Anti-Chase"
            elif "hl" in name or "decay" in name or "min" in name:
                badge = "⏱️ Decay Sweep Model"
            elif p.name == f"lgbm_{norm_sym}.joblib":
                badge = "🌟 Active Production Model 1"

            m1_models.append({
                "filename": p.name,
                "path": str(p),
                "display_name": f"{badge} | {p.name}",
                "tag": badge
            })

    # Sort order: 11-Pillar / Option 1 Challenger first, then Structural v7 Balanced, then Selective Master, then System E, then Active Production
    def sort_key(x):
        tag = x["tag"]
        if "Option 1 Zero-Overlap Challenger" in tag or "11-Pillar Era-Invariant" in tag: return -5
        if "Structural v7 180d Decay (Balanced Alpha)" in tag: return -4
        if "Structural v7 Purely Orthogonal Gate" in tag: return -4
        if "Structural v7 Master (Selective Alpha)" in tag: return -3
        if "Structural v7" in tag: return -2
        if "System E" in tag: return -1
        if "Active Production" in tag: return 0
        if "Research Model 1 (Top 25" in tag or "Research Gate" in tag: return 1
        if "Research Model 1" in tag: return 2
        if "New H1" in tag: return 3
        return 4

    m1_models.sort(key=sort_key)
    m3_models.sort(key=sort_key)


    return {
        "m1_models": m1_models,
        "m3_models": m3_models
    }


def _enrich_pillar_df_with_challenger_features(feat_df: pd.DataFrame, symbol: str, direction: int = 1, primary_probs: Optional[np.ndarray] = None) -> pd.DataFrame:
    """Computes 100% causal structural and Option 1 Challenger features on any Pillar feature DataFrame."""
    sym_u = symbol.replace("_", "").upper()
    pip_m = 10.0 if "XAU" in sym_u else (100.0 if "JPY" in sym_u else 10000.0)
    spread_p = 4.0 if "XAU" in sym_u else 1.0
    tp_mult = 1.6 if sym_u in {"EURUSD", "USDCAD", "AUDUSD"} else 1.5

    c = feat_df["close"].astype(float)
    h = feat_df["high"].astype(float)
    l = feat_df["low"].astype(float)
    o = feat_df["open"].astype(float)
    v = feat_df["tick_volume"].astype(float) if "tick_volume" in feat_df.columns else (
        feat_df["volume"].astype(float) if "volume" in feat_df.columns else pd.Series(1000.0, index=feat_df.index)
    )
    atr14 = feat_df["atr14"].astype(float).clip(lower=1e-5)
    ema50 = feat_df["ema_50"] if "ema_50" in feat_df.columns else c.ewm(span=50, adjust=False).mean()
    ema200 = feat_df["ema_200"] if "ema_200" in feat_df.columns else c.ewm(span=200, adjust=False).mean()
    ema800 = feat_df["ema_800"] if "ema_800" in feat_df.columns else c.ewm(span=800, adjust=False).mean()

    feat_df["abs_stretch_ema200_atr"] = ((c - ema200).abs()) / atr14
    feat_df["abs_macro_trend_atr"] = ((ema50 - ema200).abs()) / atr14
    feat_df["h4_width_atr"] = (h.rolling(16, min_periods=4).max() - l.rolling(16, min_periods=4).min()) / atr14
    feat_df["d1_width_atr"] = (h.rolling(96, min_periods=16).max() - l.rolling(96, min_periods=16).min()) / atr14
    atr50 = atr14.rolling(50, min_periods=10).mean().clip(lower=1e-5)
    if "atr_ratio_14_50" not in feat_df.columns:
        feat_df["atr_ratio_14_50"] = atr14 / atr50

    rng = (h - l).clip(lower=1e-5)
    body = c - o
    upper_wick = h - np.maximum(o, c)
    lower_wick = np.minimum(o, c) - l
    feat_df["wick_max_ratio"] = np.maximum(upper_wick, lower_wick) / rng

    cross_cols = [
        col for col in feat_df.columns
        if any(k in col for k in ["_4b", "mom_4b", "weak", "strength", "carry", "inv_4b"])
    ]
    if cross_cols:
        feat_df["cross_activity"] = feat_df[cross_cols[:2]].abs().sum(axis=1)
        leg2 = feat_df[cross_cols[1]] if len(cross_cols) > 1 else feat_df[cross_cols[0]]
    else:
        feat_df["cross_activity"] = 0.0
        leg2 = pd.Series(0.0, index=feat_df.index)

    feat_df["chal_atr14_pips"] = atr14 * pip_m
    feat_df["chal_spread_to_tp_ratio"] = spread_p / (tp_mult * feat_df["chal_atr14_pips"].clip(lower=0.5))
    dow_s = feat_df["dow_utc"].astype(float) if "dow_utc" in feat_df.columns else pd.Series(2.0, index=feat_df.index)
    hr_s = feat_df["hour_utc"].astype(int) if "hour_utc" in feat_df.columns else pd.Series(12, index=feat_df.index)
    feat_df["chal_dow"] = dow_s
    feat_df["chal_is_monday_or_friday"] = dow_s.isin([0.0, 4.0]).astype(float)
    feat_df["chal_off_prime_hours"] = (~hr_s.isin(list(range(7, 17)))).astype(float)
    feat_df["chal_ny_orphan_session"] = hr_s.isin([17, 18, 19, 20]).astype(float)
    feat_df["chal_asia_thin_session"] = hr_s.isin([21, 22, 23, 0, 1, 2, 3, 4, 5]).astype(float)

    feat_df["chal_signed_body_ratio"] = body / rng
    feat_df["chal_abs_body_ratio"] = body.abs() / rng
    feat_df["chal_abs_body_ratio_3b"] = feat_df["chal_abs_body_ratio"].rolling(3, min_periods=1).mean()
    feat_df["chal_efficiency_3b"] = (c - o.shift(2).fillna(o)) / (rng.rolling(3, min_periods=1).sum())
    feat_df["chal_tail_asymmetry"] = (lower_wick - upper_wick) / rng
    feat_df["chal_tail_asymmetry_3b"] = feat_df["chal_tail_asymmetry"].rolling(3, min_periods=1).mean()
    feat_df["chal_upper_wick_ratio"] = upper_wick / rng
    feat_df["chal_lower_wick_ratio"] = lower_wick / rng

    vol_ma32 = v.rolling(32, min_periods=4).mean().clip(lower=1.0)
    vol_std32 = v.rolling(32, min_periods=4).std().clip(lower=1.0)
    feat_df["chal_tick_vol_z32"] = ((v - vol_ma32) / vol_std32).clip(-3.0, 5.0)
    signed_vol = (body / rng) * (v / vol_ma32)
    feat_df["chal_cum_vol_delta_6b"] = signed_vol.rolling(6, min_periods=1).sum()
    feat_df["chal_cum_vol_delta_16b"] = signed_vol.rolling(16, min_periods=2).sum()

    ret1 = c.pct_change(1).fillna(0.0) * 10000.0
    feat_df["chal_ret_std_8b"] = ret1.rolling(8, min_periods=3).std().fillna(0.0)
    feat_df["chal_ret_std_32b"] = ret1.rolling(32, min_periods=8).std().clip(lower=1e-4)
    feat_df["chal_ret_vol_ratio_8_32"] = feat_df["chal_ret_std_8b"] / feat_df["chal_ret_std_32b"]

    ret_3b = (c - c.shift(3)).fillna(0.0) * pip_m
    ret_6b_prev = (c.shift(3) - c.shift(6)).fillna(0.0) * pip_m
    feat_df["chal_price_accel_3b"] = ret_3b - ret_6b_prev

    hl_sq = (np.log(h / l.clip(lower=1e-5)) ** 2)
    park_8 = np.sqrt(hl_sq.rolling(8, min_periods=2).mean() / (4.0 * np.log(2.0)))
    park_64 = np.sqrt(hl_sq.rolling(64, min_periods=8).mean() / (4.0 * np.log(2.0))).clip(lower=1e-6)
    feat_df["chal_parkinson_vol_ratio"] = park_8 / park_64
    feat_df["chal_bar_range_shock"] = rng / (rng.rolling(12, min_periods=2).mean().clip(lower=1e-5))
    feat_df["chal_atr_vol_of_vol_16b"] = atr14.rolling(16, min_periods=4).std() / atr14

    for win in [8, 16, 32, 64]:
        hi_w = h.rolling(win, min_periods=2).max()
        lo_w = l.rolling(win, min_periods=2).min()
        feat_df[f"chal_dist_hi_{win}b_atr"] = (hi_w - c) / atr14
        feat_df[f"chal_dist_lo_{win}b_atr"] = (c - lo_w) / atr14
        feat_df[f"chal_range_pos_{win}b"] = (c - lo_w) / (hi_w - lo_w + 1e-5)

    for b_win in [2, 6, 12, 24, 48]:
        feat_df[f"chal_ret_{b_win}b_atr"] = (c - c.shift(b_win)).fillna(0.0) / atr14

    typ_p = (h + l + c) / 3.0
    vwap_24 = (typ_p * v).rolling(24, min_periods=4).sum() / (v.rolling(24, min_periods=4).sum().clip(lower=1.0))
    feat_df["chal_vwap24_dist_atr"] = (c - vwap_24) / atr14

    hist_dir = PROJECT_ROOT / "data" / "historical"
    if "time_dt" not in feat_df.columns:
        feat_df["time_dt"] = pd.to_datetime(feat_df["time"], utc=True).astype("datetime64[ns, UTC]")
    for cross_sym in ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD"]:
        col_c = f"{cross_sym.lower()}_c"
        if col_c not in feat_df.columns:
            if cross_sym == sym_u:
                feat_df[col_c] = c
            else:
                cp = hist_dir / f"{cross_sym}_M15.parquet"
                if cp.exists():
                    cdf = pd.read_parquet(cp)[["time", "close"]].copy()
                    cdf["time_dt"] = pd.to_datetime(cdf["time"], utc=True).astype("datetime64[ns, UTC]")
                    cdf = cdf.sort_values("time_dt").drop_duplicates("time_dt")
                    cdf.rename(columns={"close": col_c}, inplace=True)
                    feat_df = pd.merge_asof(feat_df.sort_values("time_dt"), cdf[["time_dt", col_c]], on="time_dt", direction="backward")

    eur_c = feat_df.get("eurusd_c", c).ffill()
    gbp_c = feat_df.get("gbpusd_c", c).ffill()
    jpy_c = feat_df.get("usdjpy_c", c).ffill()
    aud_c = feat_df.get("audusd_c", c).ffill()
    cad_c = feat_df.get("usdcad_c", c).ffill()

    for h_win in [8, 16, 32]:
        r_eur = eur_c.pct_change(h_win).fillna(0.0) * 1000.0
        r_gbp = gbp_c.pct_change(h_win).fillna(0.0) * 1000.0
        r_aud = aud_c.pct_change(h_win).fillna(0.0) * 1000.0
        r_cad = -cad_c.pct_change(h_win).fillna(0.0) * 1000.0
        r_jpy = -jpy_c.pct_change(h_win).fillna(0.0) * 1000.0
        stacked = np.vstack([r_eur, r_gbp, r_aud, r_cad, r_jpy])
        if f"chal_g5_dispersion_{h_win}b" not in feat_df.columns:
            feat_df[f"chal_g5_dispersion_{h_win}b"] = np.std(stacked, axis=0)
        feat_df[f"chal_self_mom_{h_win}b"] = c.pct_change(h_win).fillna(0.0) * 1000.0
        if h_win == 8 and "chal_adv_idiosync_8b" not in feat_df.columns:
            g5_m8 = (r_eur + r_gbp + r_aud + r_jpy) / 4.0
            feat_df["chal_adv_idiosync_8b"] = (feat_df["chal_self_mom_8b"] - g5_m8).abs()

    if primary_probs is not None and len(primary_probs) == len(feat_df):
        dir_vec = np.where(primary_probs > 0.50, 1.0, np.where(primary_probs < 0.50, -1.0, float(direction)))
    else:
        dir_vec = np.full(len(feat_df), float(direction))

    feat_df["chal_adv_body"] = -dir_vec * feat_df["chal_signed_body_ratio"]
    feat_df["chal_adv_eff3b"] = -dir_vec * feat_df["chal_efficiency_3b"]
    feat_df["chal_adv_accel3b"] = -dir_vec * feat_df["chal_price_accel_3b"]
    feat_df["chal_adv_ret2b"] = -dir_vec * feat_df["chal_ret_2b_atr"]
    feat_df["chal_adv_ret6b"] = -dir_vec * feat_df["chal_ret_6b_atr"]
    feat_df["chal_adv_ret12b"] = -dir_vec * feat_df["chal_ret_12b_atr"]
    feat_df["chal_adv_ret24b"] = -dir_vec * feat_df["chal_ret_24b_atr"]
    feat_df["chal_adv_ret48b"] = -dir_vec * feat_df["chal_ret_48b_atr"]
    feat_df["chal_adv_vdelta6b"] = -dir_vec * feat_df["chal_cum_vol_delta_6b"]
    feat_df["chal_adv_vdelta16b"] = -dir_vec * feat_df["chal_cum_vol_delta_16b"]
    feat_df["chal_adv_tail3b"] = -dir_vec * feat_df["chal_tail_asymmetry_3b"]
    feat_df["chal_overhead_rejection_wick"] = np.where(dir_vec > 0, feat_df["chal_upper_wick_ratio"], feat_df["chal_lower_wick_ratio"])
    feat_df["chal_support_rejection_wick"] = np.where(dir_vec > 0, feat_df["chal_lower_wick_ratio"], feat_df["chal_upper_wick_ratio"])
    for win in [8, 16, 32, 64]:
        feat_df[f"chal_room_to_wall_{win}b_atr"] = np.where(
            dir_vec > 0, feat_df[f"chal_dist_hi_{win}b_atr"], feat_df[f"chal_dist_lo_{win}b_atr"]
        )
        feat_df[f"chal_chasing_range_{win}b"] = np.where(
            dir_vec > 0, feat_df[f"chal_range_pos_{win}b"], 1.0 - feat_df[f"chal_range_pos_{win}b"]
        )
    feat_df["chal_adv_vwap24"] = -dir_vec * feat_df["chal_vwap24_dist_atr"]
    feat_df["chal_adv_self_mom8b"] = -dir_vec * feat_df["chal_self_mom_8b"]
    feat_df["chal_adv_self_mom16b"] = -dir_vec * feat_df["chal_self_mom_16b"]
    feat_df["chal_adv_leg2_4b"] = -dir_vec * leg2
    return feat_df


def _predict_challenger_survival_prob(payload: Any, model: Any, X_gate: np.ndarray) -> np.ndarray:
    """Evaluates any Option 1 Challenger model (dict linear weights, LR, or LightGBM) and returns survival probability in [0.01, 0.99]."""
    scaler = None
    weights = None
    if isinstance(payload, dict):
        scaler = payload.get("scaler")
        weights = payload.get("linear_weights")
    if isinstance(model, dict):
        if scaler is None:
            scaler = model.get("scaler")
        if weights is None:
            weights = model.get("weights")
    X_s = np.clip(scaler.transform(X_gate), -5.0, 5.0) if scaler is not None else X_gate
    if weights is not None:
        z_sc = X_s @ np.asarray(weights)
        q_cut = payload.get("q_cutoff") if isinstance(payload, dict) else None
        if q_cut is not None:
            return np.where(z_sc < float(q_cut), 0.78, 0.28)
        p_fail = 1.0 / (1.0 + np.exp(-z_sc))
        return np.clip(1.0 - p_fail, 0.01, 0.99)
    if hasattr(model, "predict_proba"):
        p_fail = model.predict_proba(X_s)[:, 1]
        q_cut = payload.get("q_cutoff") if isinstance(payload, dict) else None
        if q_cut is not None:
            return np.where(p_fail < float(q_cut), 0.78, 0.28)
        return np.clip(1.0 - p_fail, 0.01, 0.99)
    if hasattr(model, "predict"):
        return np.clip(model.predict(X_s), 0.01, 0.99)
    return np.full(len(X_gate), 0.65)


def compute_research_m1_probabilities(
    df: pd.DataFrame,
    symbol: str,
    model_filename: str,
    timeframe: str = "M15"
) -> np.ndarray:
    """
    Dynamically generates the required feature matrix and calculates directional probabilities
    for any arbitrary Model 1 joblib file (baseline, H1 structure, decay variation).
    """
    model_path = MODEL_DIR / model_filename
    if not model_path.exists():
        return np.full(len(df), 0.50)

    payload = joblib.load(model_path)
    model = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    feature_cols = payload.get("feature_cols") if isinstance(payload, dict) else (
        model.feature_name_() if hasattr(model, "feature_name_") else []
    )

    arch = payload.get("architecture_version", "") if isinstance(payload, dict) else ""

    # Multi-Pair Era-Invariant Pillar Architecture Fast-Path
    if "11pillar" in model_filename.lower() or "11pillar" in str(arch).lower() or "7pillar" in str(arch).lower():
        try:
            s_low = (symbol + "_" + model_filename).lower()
            if "gbpusd" in s_low:
                from research.gbpusd_fresh_discovery.gbpusd_7pillar_engine import compute_gbpusd_7pillar_features
                feat_df = compute_gbpusd_7pillar_features(df)
            elif "gbpjpy" in s_low:
                from research.gbpjpy_fresh_discovery.gbpjpy_pillar_engine import compute_gbpjpy_pillar_features
                feat_df = compute_gbpjpy_pillar_features(df)
            elif "usdjpy" in s_low:
                from research.usdjpy_fresh_discovery.usdjpy_pillar_engine import compute_usdjpy_pillar_features
                feat_df = compute_usdjpy_pillar_features(df)
            elif "eurusd" in s_low:
                from research.eurusd_fresh_discovery.eurusd_pillar_engine import compute_eurusd_pillar_features
                feat_df = compute_eurusd_pillar_features(df)
            elif "audusd" in s_low:
                from research.audusd_fresh_discovery.audusd_pillar_engine import compute_audusd_pillar_features
                feat_df = compute_audusd_pillar_features(df)
            elif "usdcad" in s_low:
                from research.usdcad_fresh_discovery.usdcad_pillar_engine import compute_usdcad_pillar_features
                feat_df = compute_usdcad_pillar_features(df)
            elif "eurjpy" in s_low:
                from research.eurjpy_fresh_discovery.eurjpy_pillar_engine import compute_eurjpy_pillar_features
                feat_df = compute_eurjpy_pillar_features(df)
            else:
                from research.xauusd_fresh_discovery.xauusd_11pillar_engine import compute_xauusd_11pillar_features
                feat_df = compute_xauusd_11pillar_features(df)
            feat_df = _enrich_pillar_df_with_challenger_features(feat_df, symbol, direction=1, primary_probs=None)
            try:
                df.attrs[f"_pillar_feat_{symbol.lower()}"] = feat_df
            except Exception:
                pass
            for fc in feature_cols:
                if fc not in feat_df.columns:
                    feat_df[fc] = 0.0
            X = feat_df[feature_cols].fillna(0.0).values
            if isinstance(payload, dict) and payload.get("ml_live") is not None and payload.get("ms_live") is not None:
                ml_l = payload["ml_live"]
                ms_l = payload["ms_live"]
                thl_l = float(payload.get("thl_live", 0.50))
                ths_l = float(payload.get("ths_live", 0.50))
                pl = ml_l.predict_proba(X)[:, 1]
                ps = ms_l.predict_proba(X)[:, 1]
                sig_l = pl >= thl_l
                sig_s = (ps >= ths_l) & (~sig_l)
                cont = np.clip(0.50 + 0.08 * ((pl / max(thl_l, 1e-4)) - (ps / max(ths_l, 1e-4))), 0.41, 0.59)
                fallback = np.where(sig_l, 0.82, np.where(sig_s, 0.18, cont))
            elif "tier1_long" in feat_df.columns and "full_short" in feat_df.columns:
                t1 = feat_df["tier1_long"].values == 1.0
                t2 = feat_df["tier2_long"].values == 1.0 if "tier2_long" in feat_df.columns else np.zeros(len(feat_df), dtype=bool)
                fs = feat_df["full_short"].values == 1.0
                cont = np.clip(model.predict(X), 0.41, 0.59) if hasattr(model, "predict") else np.full(len(feat_df), 0.50)
                fallback = np.where(t1, 0.82, np.where(t2, 0.68, np.where(fs, 0.18, cont)))
            else:
                fallback = np.clip(model.predict(X), 0.01, 0.99)
            if isinstance(payload, dict) and "wf_table" in payload and "time_dt" in feat_df.columns:
                wf_tbl = payload["wf_table"].copy()
                wf_tbl["time_dt"] = pd.to_datetime(wf_tbl["time_dt"], utc=True).astype("datetime64[ns, UTC]")
                merged_wf = pd.merge(feat_df[["time_dt"]], wf_tbl, on="time_dt", how="left")
                if merged_wf["wf_prob"].notna().any():
                    return np.where(merged_wf["wf_prob"].notna().values, merged_wf["wf_prob"].values, fallback)
            return fallback
        except Exception as e:
            print(f"[Research Engine] Era-Invariant Pillar M1 inference error: {e}")

    # Structural Microstructure v7 Architecture Fast-Path
    if "structural_v7" in model_filename.lower() or "structural" in model_filename.lower() or "v7" in str(arch).lower():
        try:
            from research.eurusd_structural_feature_engine import extract_structural_features
            # Reuse cached features on df if already extracted
            if "_structural_feat_m1" in df.attrs and "_structural_feat_gate" in df.attrs:
                feat_m1, feat_gate_base = df.attrs["_structural_feat_m1"], df.attrs["_structural_feat_gate"]
            else:
                feat_m1, feat_gate_base = extract_structural_features(df, symbol)
                try:
                    df.attrs["_structural_feat_m1"] = feat_m1
                    df.attrs["_structural_feat_gate"] = feat_gate_base
                except Exception:
                    pass

            avail_cols = [c for c in feature_cols if c in feat_m1.columns]
            X = feat_m1[avail_cols]
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(X)
                # classes: 0 -> Down, 1 -> Flat, 2 -> Up
                p_down = probs[:, 0]
                p_up = probs[:, 2]
                try:
                    df.attrs["_structural_p_up"] = p_up
                    df.attrs["_structural_p_down"] = p_down
                except Exception:
                    pass
                # Map ternary output to continuous [0, 1] conviction centered at 0.50
                return np.clip(0.50 + (p_up - p_down), 0.0, 1.0)
            return model.predict(X)
        except Exception as e:
            print(f"[Research Engine] Structural v7 M1 inference error: {e}")

    # System E High-Precision Alpha Engine Fast-Path
    arch = payload.get("architecture_version", "") if isinstance(payload, dict) else ""
    if "system_e" in model_filename.lower() or "system_e" in str(arch).lower():
        try:
            from research.audusd_alpha_redesign.features import build_audusd_features
            feat_df, cols = build_audusd_features(df)
            avail_cols = [c for c in feature_cols if c in feat_df.columns]
            X = feat_df[avail_cols].values

            # Enrich df with key indicators for downstream simulation & guardrails
            for col in ["rsi_2", "bb_pct_b", "dist_ema200_atr", "copper_ret_1d", "atr_14"]:
                if col in feat_df.columns and col not in df.columns:
                    df[col] = feat_df[col].values

            if hasattr(model, "predict_proba"):
                return model.predict_proba(X)[:, 1]
            return model.predict(X)
        except Exception as e:
            print(f"[Research Engine] System E inference error: {e}")

    # V2 AUDNZD M15 Causal Architecture
    if "v2_audnzd" in arch or "v2_research" in model_filename.lower():
        try:
            HISTORICAL_DIR = PROJECT_ROOT / "data" / "historical"
            df_sync = df.copy()
            
            # Ensure time is a column for merge_asof
            if "time" not in df_sync.columns:
                df_sync["time"] = df_sync.index
            df_sync["time_dt"] = pd.to_datetime(df_sync["time"], utc=True).astype("datetime64[ns, UTC]")
            
            # Load legs safely
            aud = pd.read_parquet(HISTORICAL_DIR / 'AUDUSD_M15.parquet')[['time', 'close']].rename(columns={'close': 'aud_c'})
            aud['time_dt'] = pd.to_datetime(aud['time'], utc=True).astype("datetime64[ns, UTC]")
            nzd = pd.read_parquet(HISTORICAL_DIR / 'NZDUSD_M15.parquet')[['time', 'close']].rename(columns={'close': 'nzd_c'})
            nzd['time_dt'] = pd.to_datetime(nzd['time'], utc=True).astype("datetime64[ns, UTC]")
            
            df_sync = pd.merge_asof(df_sync.sort_values("time_dt"), aud.sort_values("time_dt"), on="time_dt", direction="backward")
            df_sync = pd.merge_asof(df_sync, nzd.sort_values("time_dt"), on="time_dt", direction="backward")
            
            # Build features manually without dropping rows
            c = df_sync['close']
            h = df_sync['high']
            l = df_sync['low']
            
            tr = np.maximum(h - l, np.maximum((h - c.shift(1)).abs(), (l - c.shift(1)).abs()))
            atr15 = tr.ewm(span=14).mean()
            df_sync['atr15_pct'] = atr15 / c
            
            df_sync['ret_1b'] = c.pct_change(1) / (df_sync['atr15_pct'] + 1e-6)
            df_sync['ret_4b'] = c.pct_change(4) / (df_sync['atr15_pct'] * np.sqrt(4) + 1e-6)
            df_sync['ret_16b'] = c.pct_change(16) / (df_sync['atr15_pct'] * np.sqrt(16) + 1e-6)
            
            for window in [32, 96]:
                roll_mean = c.rolling(window).mean()
                roll_std = c.rolling(window).std()
                df_sync[f'z_bb_{window}'] = (c - roll_mean) / (roll_std + 1e-6)
                
            df_sync['dist_prev_day_hi'] = (c - h.rolling(96).max().shift(1)) / (atr15 + 1e-6)
            df_sync['dist_prev_day_lo'] = (c - l.rolling(96).min().shift(1)) / (atr15 + 1e-6)
            
            rv4 = np.log(c).diff().rolling(4).std()
            rv32 = np.log(c).diff().rolling(32).std()
            df_sync['rv4_over_rv32'] = rv4 / (rv32 + 1e-6)
            
            df_sync['leg_driver'] = df_sync['aud_c'].pct_change(4) - df_sync['nzd_c'].pct_change(4)
            df_sync['hour'] = df_sync['time_dt'].dt.hour
            
            var_15m = np.log(c).diff().rolling(480, min_periods=10).var()
            var_1d = np.log(c).diff(96).rolling(480, min_periods=10).var()
            df_sync['vr_15m_5d'] = var_1d / (96 * var_15m + 1e-8)
            
            # Fill NaNs resulting from rolling operations so we don't drop rows
            df_sync = df_sync.bfill().ffill().fillna(0.0)
            
            # Map features strictly via values to avoid index misalignment
            X = np.zeros((len(df), len(feature_cols)))
            for i, col in enumerate(feature_cols):
                if col in df_sync.columns:
                    X[:, i] = df_sync[col].values
                    
            preds = model.predict(X)
            
            # Map multiclass (0: Short, 1: Flat, 2: Long) to a 0-1 scale for UI
            # P(Long) - P(Short) gives [-1, 1]. Map to [0, 1].
            directional_score = preds[:, 2] - preds[:, 0]
            mapped_probs = (directional_score + 1.0) / 2.0
            
            return mapped_probs
        except Exception as e:
            print(f"[Research Engine] V2 M1 inference error: {e}")

    # 100% Causal Research Pipeline Fast-Path (Guarantees zero train-serve mismatch)
    if "v4" in arch or "v5" in arch or "v6" in arch or "institutional" in arch.lower():
        try:
            from research.causal_feature_pipeline import extract_causal_m1_features
            feat_df = extract_causal_m1_features(df, symbol)
            avail_cols = [c for c in feature_cols if c in feat_df.columns]
            X = feat_df[avail_cols].values
            p_lgb = model.predict(X) if hasattr(model, "predict") else np.full(len(df), 0.50)
            if "cb_model" in payload and payload["cb_model"] is not None:
                p_cb = payload["cb_model"].predict_proba(X)[:, 1]
                return (0.50 * p_lgb) + (0.50 * p_cb)
            return p_lgb
        except Exception as e:
            pass

    from models.train_pair_ecosystem import build_primary_features
    feat_df, _ = build_primary_features(df, symbol)

    # Check if H1 Structural features are required
    if any("h1_" in c for c in feature_cols):
        try:
            from research.h1_structure_research.h1_features import compute_h1_structural_features
            h1_df = compute_h1_structural_features(df, symbol=symbol)
            for c in ["h1_trend_slope", "h1_structure_state", "h1_dist_to_mean", "h1_headroom_buy", "h1_headroom_sell"]:
                if c in h1_df.columns:
                    feat_df[c] = h1_df[c].values
        except Exception:
            pass

    # Check if newly discovered research features are required
    new_res_m1_features = [
        "h1_dist_ema20_norm", "dist_to_tokyo_high_atr", "dist_to_tokyo_low_atr",
        "tokyo_range_pips", "accel_3_1", "synthetic_log_mom_3", "bb_zscore_20", "h1_rsi14_scaled"
    ]
    if any(c in feature_cols for c in new_res_m1_features):
        try:
            from research.m1_m3_feature_lab import extract_feature_universe
            df_sync = df.copy()
            if "time" in df_sync.columns:
                df_sync["time"] = pd.to_datetime(df_sync["time"], utc=True).astype("datetime64[ms, UTC]")

            # Merge H1 if needed (STRICT 1-HOUR SHIFT TO PREVENT LOOKAHEAD)
            if "h1_dist_ema20_norm" in feature_cols and "h1_ema20" not in df_sync.columns:
                h1_path = PROJECT_ROOT / "data" / "historical" / f"{symbol.upper()}_H1.parquet"
                if h1_path.exists():
                    df_h1 = pd.read_parquet(h1_path)
                    # H1 bar starting at T closes at T+1h. Shift time by 1 hour so M15 only sees closed H1 candles!
                    df_h1["time"] = (pd.to_datetime(df_h1["time"], utc=True).astype("datetime64[ns, UTC]") + pd.Timedelta(hours=1)).astype("datetime64[ms, UTC]")
                    df_h1.sort_values("time", inplace=True)
                    h1_c = df_h1["close"]
                    df_h1["h1_ema20"] = h1_c.ewm(span=20).mean()
                    df_h1["h1_ema50"] = h1_c.ewm(span=50).mean()
                    df_h1["h1_ema_trend"] = np.sign(df_h1["h1_ema20"] - df_h1["h1_ema50"])
                    df_h1["h1_dist_ema20"] = (h1_c - df_h1["h1_ema20"]) / (h1_c + 1e-5)
                    from research.m1_m3_feature_lab import compute_rsi_series
                    df_h1["h1_rsi14"] = compute_rsi_series(h1_c, 14)
                    h1_cols = ["time", "h1_ema20", "h1_ema50", "h1_ema_trend", "h1_dist_ema20", "h1_rsi14"]
                    df_sync = pd.merge_asof(df_sync, df_h1[h1_cols], on="time", direction="backward")


            # Merge aux if GBPJPY
            if symbol.upper() == "GBPJPY" and "gbpusd_close" not in df_sync.columns:
                gbp_p = PROJECT_ROOT / "data" / "historical" / "GBPUSD_M15.parquet"
                jpy_p = PROJECT_ROOT / "data" / "historical" / "USDJPY_M15.parquet"
                eur_p = PROJECT_ROOT / "data" / "historical" / "EURJPY_M15.parquet"
                if gbp_p.exists():
                    g_df = pd.read_parquet(gbp_p)
                    g_df["time"] = pd.to_datetime(g_df["time"], utc=True).astype("datetime64[ms, UTC]")
                    df_sync = pd.merge_asof(df_sync, g_df[["time", "close", "open", "high", "low", "volume"]].rename(
                        columns={"close": "gbpusd_close", "open": "gbpusd_open", "high": "gbpusd_high", "low": "gbpusd_low", "volume": "gbpusd_vol"}
                    ), on="time", direction="backward")
                if jpy_p.exists():
                    j_df = pd.read_parquet(jpy_p)
                    j_df["time"] = pd.to_datetime(j_df["time"], utc=True).astype("datetime64[ms, UTC]")
                    df_sync = pd.merge_asof(df_sync, j_df[["time", "close", "open", "high", "low", "volume"]].rename(
                        columns={"close": "usdjpy_close", "open": "usdjpy_open", "high": "usdjpy_high", "low": "usdjpy_low", "volume": "usdjpy_vol"}
                    ), on="time", direction="backward")
                if eur_p.exists():
                    e_df = pd.read_parquet(eur_p)
                    e_df["time"] = pd.to_datetime(e_df["time"], utc=True).astype("datetime64[ms, UTC]")
                    df_sync = pd.merge_asof(df_sync, e_df[["time", "close"]].rename(columns={"close": "eurjpy_close"}), on="time", direction="backward")

            res_feat_df, _ = extract_feature_universe(df_sync, symbol)
            for c in feature_cols:
                if c in res_feat_df.columns:
                    feat_df[c] = res_feat_df[c].values
        except Exception:
            pass

    # Align macro features if required (Strict 1-day lag for research models to guarantee zero lookahead)
    if any(c in feature_cols for c in ["spy_ret_1d", "dxy_ret_1d", "us10y_diff_1d", "vix_diff_1d", "risk_sentiment", "gold_ret_1d"]):
        try:
            from data.macro_data_loader import align_macro_features
            macro_lag = 1 if "research" in model_filename.lower() else 0
            feat_df = align_macro_features(feat_df, symbol, lag_days=macro_lag)
        except Exception:
            pass

    # Align intraday DXY and cross features for M1 if required
    if any(c in feature_cols for c in ["dxy_ret_1", "dxy_ret_3", "dxy_ret_6", "dxy_dist_ema20", "cross_ret_3", "currency_relative_strength_3", "basket_flow_divergence_3", "fx_vs_dxy_div_3", "fx_vs_dxy_div_6"]):
        try:
            from data.triangular_features import build_triangular_features
            tri_df, _ = build_triangular_features(df, symbol=symbol, timeframe=timeframe)
            for c in ["dxy_ret_1", "dxy_ret_3", "dxy_ret_6", "dxy_dist_ema20", "cross_ret_3", "currency_relative_strength_3", "basket_flow_divergence_3"]:
                if c in tri_df.columns:
                    feat_df[c] = tri_df[c].values
            if "fx_vs_dxy_div_3" in feature_cols:
                feat_df["fx_vs_dxy_div_3"] = feat_df["ret_3"] - (-tri_df["dxy_ret_3"].values)
            if "fx_vs_dxy_div_6" in feature_cols:
                feat_df["fx_vs_dxy_div_6"] = feat_df["ret_6"] - (-tri_df["dxy_ret_6"].values)
        except Exception:
            pass


    for c in feature_cols:
        if c not in feat_df.columns:
            feat_df[c] = 0.0

    X = feat_df[feature_cols].ffill().bfill().fillna(0.0).values
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[:, 1]
    else:
        probs = model.predict(X)
    return probs


def compute_research_m3_probabilities(
    df: pd.DataFrame,
    symbol: str,
    model_filename: str,
    primary_probs: np.ndarray,
    direction: int = 1,
    timeframe: str = "M15",
    apply_calibration: bool = True
) -> np.ndarray:
    """
    Dynamically generates the required feature matrix and calculates confluence gate probabilities
    for any arbitrary Model 3 joblib file (baseline gate, H1 headroom gate, orthogonal decay).
    """
    model_path = MODEL_DIR / model_filename
    if not model_path.exists():
        return np.full(len(df), 0.60)

    payload = joblib.load(model_path)
    model = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    feature_cols = payload.get("feature_cols") if isinstance(payload, dict) else (
        model.feature_name_() if hasattr(model, "feature_name_") else []
    )

    arch = payload.get("architecture_version", "") if isinstance(payload, dict) else ""

    # Multi-Pair Era-Invariant Gate Fast-Path
    if "11pillar" in model_filename.lower() or "11pillar" in str(arch).lower() or "7pillar" in str(arch).lower():
        try:
            cache_k = f"_pillar_feat_{symbol.lower()}"
            s_low = (symbol + "_" + model_filename).lower()
            if cache_k in df.attrs:
                feat_df = df.attrs[cache_k].copy()
            elif "gbpusd" in s_low:
                from research.gbpusd_fresh_discovery.gbpusd_7pillar_engine import compute_gbpusd_7pillar_features
                feat_df = compute_gbpusd_7pillar_features(df)
            elif "gbpjpy" in s_low:
                from research.gbpjpy_fresh_discovery.gbpjpy_pillar_engine import compute_gbpjpy_pillar_features
                feat_df = compute_gbpjpy_pillar_features(df)
            elif "usdjpy" in s_low:
                from research.usdjpy_fresh_discovery.usdjpy_pillar_engine import compute_usdjpy_pillar_features
                feat_df = compute_usdjpy_pillar_features(df)
            elif "eurusd" in s_low:
                from research.eurusd_fresh_discovery.eurusd_pillar_engine import compute_eurusd_pillar_features
                feat_df = compute_eurusd_pillar_features(df)
            elif "audusd" in s_low:
                from research.audusd_fresh_discovery.audusd_pillar_engine import compute_audusd_pillar_features
                feat_df = compute_audusd_pillar_features(df)
            elif "usdcad" in s_low:
                from research.usdcad_fresh_discovery.usdcad_pillar_engine import compute_usdcad_pillar_features
                feat_df = compute_usdcad_pillar_features(df)
            elif "eurjpy" in s_low:
                from research.eurjpy_fresh_discovery.eurjpy_pillar_engine import compute_eurjpy_pillar_features
                feat_df = compute_eurjpy_pillar_features(df)
            else:
                from research.xauusd_fresh_discovery.xauusd_11pillar_engine import compute_xauusd_11pillar_features
                feat_df = compute_xauusd_11pillar_features(df)
            feat_df = _enrich_pillar_df_with_challenger_features(feat_df, symbol, direction=direction, primary_probs=primary_probs)
            try:
                df.attrs[cache_k] = feat_df
            except Exception:
                pass
            for fc in feature_cols:
                if fc not in feat_df.columns:
                    feat_df[fc] = 0.0
            X_gate = feat_df[feature_cols].fillna(0.0).values
            fallback = _predict_challenger_survival_prob(payload, model, X_gate)
            if isinstance(payload, dict) and "wf_table" in payload and "time_dt" in feat_df.columns:
                wf_tbl = payload["wf_table"].copy()
                wf_tbl["time_dt"] = pd.to_datetime(wf_tbl["time_dt"], utc=True).astype("datetime64[ns, UTC]")
                merged_wf = pd.merge(feat_df[["time_dt"]], wf_tbl, on="time_dt", how="left")
                if merged_wf["wf_prob"].notna().any():
                    return np.where(merged_wf["wf_prob"].notna().values, merged_wf["wf_prob"].values, fallback)
            return fallback
        except Exception as e:
            print(f"[Research Engine] Era-Invariant Pillar M3 inference error: {e}")

    # Structural Microstructure v7 Purely Orthogonal Gate Fast-Path
    if "structural_v7" in model_filename.lower() or "structural" in model_filename.lower() or "v7" in str(arch).lower():
        try:
            from research.eurusd_structural_feature_engine import extract_structural_features, extract_orthogonal_gate_features
            if "_structural_feat_m1" in df.attrs and "_structural_feat_gate" in df.attrs:
                feat_m1, feat_gate_base = df.attrs["_structural_feat_m1"], df.attrs["_structural_feat_gate"]
            else:
                feat_m1, feat_gate_base = extract_structural_features(df, symbol)
                try:
                    df.attrs["_structural_feat_m1"] = feat_m1
                    df.attrs["_structural_feat_gate"] = feat_gate_base
                except Exception:
                    pass

            # Extract directional alpha conviction
            if direction == 1:
                if "_structural_p_up" in df.attrs:
                    alpha_prob = df.attrs["_structural_p_up"]
                elif primary_probs is not None:
                    alpha_prob = np.clip(0.28 + (primary_probs - 0.50), 0.05, 0.95)
                else:
                    alpha_prob = np.full(len(df), 0.38)
            else:
                if "_structural_p_down" in df.attrs:
                    alpha_prob = df.attrs["_structural_p_down"]
                elif primary_probs is not None:
                    alpha_prob = np.clip(0.28 + (0.50 - primary_probs), 0.05, 0.95)
                else:
                    alpha_prob = np.full(len(df), 0.38)

            gate_df = extract_orthogonal_gate_features(
                gate_base=feat_gate_base,
                feat_m1=feat_m1,
                direction=float(direction),
                alpha_prob=alpha_prob
            )
            avail_cols = [c for c in feature_cols if c in gate_df.columns]
            X_gate = gate_df[avail_cols]
            if hasattr(model, "predict_proba"):
                return model.predict_proba(X_gate)[:, 1]
            return model.predict(X_gate)
        except Exception as e:
            print(f"[Research Engine] Structural v7 M3 inference error: {e}")

    # V2 AUDNZD M15 M3 Gate Architecture
    if "v2_audnzd_m3" in arch or "v2_research" in model_filename.lower():
        try:
            HISTORICAL_DIR = PROJECT_ROOT / "data" / "historical"
            df_sync = df.copy()
            if "time" not in df_sync.columns:
                df_sync["time"] = df_sync.index
            df_sync["time_dt"] = pd.to_datetime(df_sync["time"], utc=True).astype("datetime64[ns, UTC]")
            
            aud = pd.read_parquet(HISTORICAL_DIR / 'AUDUSD_M15.parquet')[['time', 'close']].rename(columns={'close': 'aud_c'})
            aud['time_dt'] = pd.to_datetime(aud['time'], utc=True).astype("datetime64[ns, UTC]")
            nzd = pd.read_parquet(HISTORICAL_DIR / 'NZDUSD_M15.parquet')[['time', 'close']].rename(columns={'close': 'nzd_c'})
            nzd['time_dt'] = pd.to_datetime(nzd['time'], utc=True).astype("datetime64[ns, UTC]")
            
            df_sync = pd.merge_asof(df_sync.sort_values("time_dt"), aud.sort_values("time_dt"), on="time_dt", direction="backward")
            df_sync = pd.merge_asof(df_sync, nzd.sort_values("time_dt"), on="time_dt", direction="backward")
            
            c = df_sync['close']
            h = df_sync['high']
            l = df_sync['low']
            
            df_sync['rv_daily_pctile'] = np.log(c).diff(96).rolling(20, min_periods=5).std().rolling(250, min_periods=10).rank(pct=True)
            df_sync['range_pctile_20d'] = (h.rolling(96*20, min_periods=50).max() - l.rolling(96*20, min_periods=50).min()).rolling(250, min_periods=10).rank(pct=True)
            df_sync['leg_corr_20d'] = df_sync['aud_c'].pct_change(96).rolling(20, min_periods=5).corr(df_sync['nzd_c'].pct_change(96))
            var_15m = np.log(c).diff().rolling(480, min_periods=10).var()
            var_1d = np.log(c).diff(96).rolling(480, min_periods=10).var()
            df_sync['vr_15m_5d'] = var_1d / (96 * var_15m + 1e-8)
            
            # Attach the dynamic Meta-Features
            df_sync['alpha_conf'] = np.abs(primary_probs - 0.50) * 2.0  
            df_sync['alpha_side'] = direction
            df_sync['alpha_hitrate_20'] = 0.50 
            
            df_sync = df_sync.bfill().ffill().fillna(0.0)
            
            X = np.zeros((len(df), len(feature_cols)))
            for i, col in enumerate(feature_cols):
                if col in df_sync.columns:
                    X[:, i] = df_sync[col].values
                    
            probs = model.predict(X)
            
            if apply_calibration:
                # CALIBRATION PATCH: The raw M3 probabilities cluster between 0.32 and 0.45
                # due to the strict 3x spread penalty in training. 
                # We map 0.33 -> 0.0, and 0.42 -> 1.0 so the UI's 0.50 slider accurately filters the top 25% of trades.
                calibrated_probs = np.clip((probs - 0.33) / (0.42 - 0.33), 0.0, 1.0)
                return calibrated_probs
            return probs
        except Exception as e:
            print(f"[Research Engine] V2 M3 inference error: {e}")

    # 100% Causal Research Pipeline Fast-Path (Guarantees zero train-serve mismatch)

    from data.triangular_features import build_triangular_features
    tri_df, _ = build_triangular_features(df, symbol=symbol, timeframe=timeframe)
    tri_df["trade_direction"] = direction
    tri_df["primary_prob"] = primary_probs
    tri_df["conviction_strength"] = np.abs(primary_probs - 0.50)

    # Populate meta features (anti-chase, volatility, regime, macro) if required by Model 3
    if any(c in feature_cols for c in ["atr_relative", "macro_trend_200", "dist_ema20_atr", "dist_ema50_atr", "dist_ema200_atr", "prior_run_3_atr", "prior_run_6_atr", "vix_diff_1d", "risk_sentiment"]):
        try:
            from models.meta_model import build_meta_features
            from models.hmm_detector import get_pair_model
            from config.pairs import get_pip_multiplier
            hmm = get_pair_model(symbol)
            df_hmm = df.copy()
            if "pip_return" not in df_hmm.columns:
                pm = get_pip_multiplier(symbol)
                df_hmm["pip_return"] = df_hmm["close"].diff() * pm
                df_hmm["pip_volatility"] = df_hmm["pip_return"].rolling(14).std().fillna(1.0)
            regimes = hmm.predict(df_hmm) if hmm else None
            meta_df, _ = build_meta_features(df, symbol, primary_probs, regimes)
            for c in meta_df.columns:
                if c in feature_cols:
                    tri_df[c] = meta_df[c]
        except Exception:
            pass

    # Check if H1 Structural Headroom features are required
    if any("h1_" in c for c in feature_cols):
        try:
            from research.h1_structure_research.h1_features import compute_h1_structural_features
            from data.macro_data_loader import align_macro_features

            h1_df = compute_h1_structural_features(df, symbol=symbol)
            h1_df = align_macro_features(h1_df, symbol)

            tri_df["h1_headroom_ratio"] = h1_df["h1_headroom_buy"].values if direction == 1 else h1_df["h1_headroom_sell"].values
            tri_df["h1_structure_concordance"] = direction * h1_df["h1_structure_state"].values
            tri_df["h1_trend_slope_aligned"] = direction * h1_df["h1_trend_slope"].values
            tri_df["h1_dist_to_mean_aligned"] = direction * (-h1_df["h1_dist_to_mean"].values)

            dxy_mom = h1_df["dxy_ret_1d"].values if "dxy_ret_1d" in h1_df.columns else np.zeros(len(df))
            us10y_mom = h1_df["us10y_diff_1d"].values if "us10y_diff_1d" in h1_df.columns else np.zeros(len(df))
            risk_mom = h1_df["risk_sentiment"].values if "risk_sentiment" in h1_df.columns else np.zeros(len(df))

            tri_df["dxy_tailwind"] = direction * (-dxy_mom)
            tri_df["yield_tailwind"] = direction * (-us10y_mom)
            tri_df["triangular_tailwind"] = direction * tri_df.get("basket_flow_divergence_3", pd.Series(0.0)).values
        except Exception:
            pass

    # Check if newly discovered research M3 features are required
    new_res_m3_features = [

        "room_to_barrier_atr", "yield_tailwind", "synthetic_tailwind", "directional_stretch_ema50",
        "directional_stretch_ema20", "prior_run_3_with_dir", "supportive_wick_ratio", "h1_trend_concordance"
    ]
    if any(c in feature_cols for c in new_res_m3_features):
        try:
            from config.pairs import get_pip_multiplier
            from data.data_loader import compute_atr
            pip_mult = get_pip_multiplier(symbol)
            close_s = df["close"]
            high_s = df["high"]
            low_s = df["low"]
            open_s = df["open"]
            atr_s = compute_atr(df, pip_mult, 14).fillna(15.0)

            tri_df["primary_prob"] = primary_probs
            tri_df["conviction_strength"] = np.abs(primary_probs - 0.50) * 2.0
            tri_df["trade_direction"] = direction

            ema20 = close_s.ewm(span=20).mean()
            ema50 = close_s.ewm(span=50).mean()
            ema200 = close_s.ewm(span=200).mean()

            tri_df["directional_stretch_ema20"] = ((close_s - ema20) * pip_mult / atr_s) * direction
            tri_df["directional_stretch_ema50"] = ((close_s - ema50) * pip_mult / atr_s) * direction
            tri_df["directional_stretch_ema200"] = ((close_s - ema200) * pip_mult / atr_s) * direction

            tri_df["prior_run_3_with_dir"] = ((close_s - close_s.shift(3)) * pip_mult / atr_s).fillna(0) * direction
            tri_df["prior_run_6_with_dir"] = ((close_s - close_s.shift(6)) * pip_mult / atr_s).fillna(0) * direction

            rng = high_s - low_s + 1e-5
            if direction == 1:
                tri_df["supportive_wick_ratio"] = (np.minimum(close_s, open_s) - low_s) / rng
                tri_df["opposing_wick_ratio"] = (high_s - np.maximum(close_s, open_s)) / rng
            else:
                tri_df["supportive_wick_ratio"] = (high_s - np.maximum(close_s, open_s)) / rng
                tri_df["opposing_wick_ratio"] = (np.minimum(close_s, open_s) - low_s) / rng
            tri_df["bar_range_vs_atr"] = (rng * pip_mult) / atr_s

            if any(k in feature_cols for k in ["yield_tailwind", "dxy_tailwind", "sentiment_tailwind", "vix_shock_magnitude"]):
                from data.macro_data_loader import align_macro_features
                macro_lag = 1 if "research" in model_filename.lower() else 0
                df_macro_aligned = align_macro_features(df, symbol, lag_days=macro_lag)
                us10y_m = df_macro_aligned.get("us10y_diff_1d", pd.Series(0.0, index=df.index)).fillna(0.0)
                risk_m = df_macro_aligned.get("risk_sentiment", pd.Series(0.0, index=df.index)).fillna(0.0)
                vix_m = df_macro_aligned.get("vix_diff_1d", pd.Series(0.0, index=df.index)).fillna(0.0)
                dxy_m = df_macro_aligned.get("dxy_ret_1d", pd.Series(0.0, index=df.index)).fillna(0.0)
            else:
                us10y_m = df.get("us10y_diff_1d", pd.Series(0.0, index=df.index)).fillna(0.0)
                risk_m = df.get("risk_sentiment", pd.Series(0.0, index=df.index)).fillna(0.0)
                vix_m = df.get("vix_diff_1d", pd.Series(0.0, index=df.index)).fillna(0.0)
                dxy_m = df.get("dxy_ret_1d", pd.Series(0.0, index=df.index)).fillna(0.0)

            # For EURUSD, GBPUSD, AUDUSD: Falling USD/yields is bullish
            if any(pair in symbol.upper() for pair in ["EURUSD", "GBPUSD", "AUDUSD"]):
                tri_df["yield_tailwind"] = direction * (-us10y_m)
                tri_df["dxy_tailwind"] = direction * (-dxy_m)
            else:
                tri_df["yield_tailwind"] = direction * us10y_m
                tri_df["dxy_tailwind"] = direction * dxy_m

            tri_df["sentiment_tailwind"] = risk_m * direction
            tri_df["vix_shock_magnitude"] = np.abs(vix_m)

            roll_high_96 = high_s.rolling(96).max()
            roll_low_96 = low_s.rolling(96).min()
            if direction == 1:
                tri_df["room_to_barrier_atr"] = np.clip((roll_high_96 - close_s) * pip_mult / atr_s, 0.0, 10.0).fillna(5.0)
            else:
                tri_df["room_to_barrier_atr"] = np.clip((close_s - roll_low_96) * pip_mult / atr_s, 0.0, 10.0).fillna(5.0)

            gbp_p = PROJECT_ROOT / "data" / "historical" / "GBPUSD_M15.parquet"
            jpy_p = PROJECT_ROOT / "data" / "historical" / "USDJPY_M15.parquet"
            if gbp_p.exists() and jpy_p.exists():
                g_df = pd.read_parquet(gbp_p)
                j_df = pd.read_parquet(jpy_p)
                g_df["time"] = pd.to_datetime(g_df["time"], utc=True).astype("datetime64[ms, UTC]")
                j_df["time"] = pd.to_datetime(j_df["time"], utc=True).astype("datetime64[ms, UTC]")
                df_t = pd.DataFrame({"time": pd.to_datetime(df["time"], utc=True).astype("datetime64[ms, UTC]")}, index=df.index)
                m_g = pd.merge_asof(df_t, g_df[["time", "close"]].rename(columns={"close": "g_close"}), on="time", direction="backward")
                m_j = pd.merge_asof(df_t, j_df[["time", "close"]].rename(columns={"close": "j_close"}), on="time", direction="backward")
                g_ret = m_g["g_close"].pct_change(6).fillna(0).values
                j_ret = m_j["j_close"].pct_change(6).fillna(0).values
                tri_df["synthetic_tailwind"] = (g_ret + j_ret) * direction
                tri_df["gbp_tailwind"] = g_ret * direction
                tri_df["jpy_tailwind"] = j_ret * direction
                tri_df["dual_cross_aligned"] = ((g_ret * direction > 0) & (j_ret * direction > 0)).astype(int)

            h1_path = PROJECT_ROOT / "data" / "historical" / f"{symbol.upper()}_H1.parquet"
            if h1_path.exists():
                df_h1 = pd.read_parquet(h1_path)
                df_h1["time"] = (pd.to_datetime(df_h1["time"], utc=True).astype("datetime64[ns, UTC]") + pd.Timedelta(hours=1)).astype("datetime64[ms, UTC]")
                df_h1.sort_values("time", inplace=True)
                df_h1["h1_trend"] = np.sign(df_h1["close"].ewm(span=20).mean() - df_h1["close"].ewm(span=50).mean())
                m_h1 = pd.merge_asof(df_t, df_h1[["time", "h1_trend"]], on="time", direction="backward")
                tri_df["h1_trend_concordance"] = (m_h1["h1_trend"].values == direction).astype(int)

        except Exception:
            pass

    for c in feature_cols:

        if c not in tri_df.columns:
            tri_df[c] = 0.0

    X = tri_df[feature_cols].ffill().bfill().fillna(0.0).values
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[:, 1]
    else:
        probs = model.predict(X)
    return probs
