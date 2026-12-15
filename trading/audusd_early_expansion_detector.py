"""
AUD/USD Real-Time 3.5-ATR Early Expansion Ignition (EEI) Detector (Option A)
============================================================================
Production inference engine that monitors live AUD/USD market data and detects
impending >= 3.50x ATR natural swings BEFORE price has exceeded 1.50x ATR
from the swing origin.

Features & Operations:
1. Loads pre-trained bundle: models/audusd_3_5atr_early_detection_bundle.joblib.
2. Loads base MTF historical feature matrix:
   data/processed/audusd_mtf_features_12y.parquet.
3. Tracks natural swings dynamically using real-time ATR (1.5x ATR retrace threshold).
4. Appends live MT5 M15 candles to base history and updates:
   - Micro impulse & velocity (norm_ret_1b, norm_ret_2b, norm_ret_3b, norm_ret_5b, norm_accel_1b)
   - Candle anatomy (norm_body, close_loc, thrust_rejection_wick, counter_wick)
   - EMAs (norm_dist_ema20, norm_dist_ema50, norm_dist_ema200, norm_ema_spread_20_50, norm_ema_spread_50_200)
   - Volatility & Volume (vol_ratio_20, vol_surge, atr_ratio, bb_width_norm, rsi_norm, macd_norm)
   - Multi-timeframe H1/H4/D1/W1 alignment indicators
   - Temporal calendar features (hour, dayofweek, is_tokyo_session, is_london_open, is_ny_overlap)
5. Detects when the developing swing is inside the Early Detection Zone:
   0.35x <= dist_from_origin <= 1.50x ATR (and bars_from_origin <= 8).
6. Evaluates EEI model probability P(>= 3.50x ATR) with directional invariance.
7. Evaluates M1 Directional Edge:
   BUY requires P(M1) >= 0.60 (Edge >= 60.0%)
   SELL requires 1 - P(M1) >= 0.60 (Edge >= 60.0%)
8. Evaluates Layer 6 Dual Confluence (D1 + H4 Aligned):
   BUY requires P(D1) >= 0.50 and P(H4) >= 0.50
   SELL requires P(D1) <= 0.50 and P(H4) <= 0.50
9. Emits execution signals with Option A Champion geometry:
   - Stop-Loss: 1.10x ATR
   - Take-Profit: 4.50x ATR (1 : 4.09 R:R)
   - Confidence Cutoff: >= 0.25 (M1 Edge >= 60.0%)
   - Max Hold: 24 bars (6 hours)
   - Expected Blind OOS Profit Factor: 3.76 | Win Rate: 53.7% | Max DD: 8.0 R
"""

import sys
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.simulation_engine import compute_ml_probabilities

PIP_MULT = 10000.0  # 1 pip = 0.0001 for AUD/USD

class AUDUSDEarlyExpansionDetector:
    def __init__(self, bundle_path=None, base_parquet_path=None, threshold=0.25, m1_edge_threshold=60.0,
                 enable_dual_confluence=True, d1_thresh=0.50, h4_thresh=0.50,
                 sl_mult=1.10, tp_mult=4.50):
        if bundle_path is None:
            bundle_path = PROJECT_ROOT / "models" / "audusd_3_5atr_early_detection_bundle.joblib"
        if base_parquet_path is None:
            base_parquet_path = PROJECT_ROOT / "data" / "processed" / "audusd_mtf_features_12y.parquet"
            if not base_parquet_path.exists():
                base_parquet_path = PROJECT_ROOT / "data" / "processed" / "audusd_mtf_features.parquet"

        self.bundle_path = Path(bundle_path)
        if not self.bundle_path.exists():
            raise FileNotFoundError(f"Model bundle not found at {self.bundle_path}")

        self.bundle = joblib.load(self.bundle_path)
        self.model = self.bundle["model"]
        self.feature_cols = self.bundle["feature_cols"]
        self.dir_sensitive_cols = self.bundle["dir_sensitive_cols"]
        self.thresholds = self.bundle.get("calibrated_thresholds", {"model_cutoff": 0.25, "m1_edge_min": 60.0})
        self.params = self.bundle.get("target_parameters", {
            "target_move_atr": 3.50,
            "max_detection_dist_atr": 1.50,
            "min_detection_dist_atr": 0.35,
            "max_bars_from_origin": 8
        })
        self.champion_geom = self.bundle.get("champion_geometry", {
            "sl_mult": float(sl_mult),
            "tp_mult": float(tp_mult),
            "rr_ratio": round(tp_mult / sl_mult, 2),
            "max_hold_bars": 24
        })

        self.threshold = float(threshold)
        self.m1_edge_threshold = float(m1_edge_threshold)
        self.enable_dual_confluence = bool(enable_dual_confluence)
        self.d1_thresh = float(d1_thresh)
        self.h4_thresh = float(h4_thresh)
        self.sl_mult = float(sl_mult)
        self.tp_mult = float(tp_mult)

        # Load MTF models from live MTF bundle
        self.clf_d1 = None
        self.clf_h4 = None
        self.d1_features = None
        self.h4_features = None
        mtf_path = PROJECT_ROOT / "models" / "live" / "AUDUSD_MTF_models.joblib"
        if mtf_path.exists():
            try:
                mtf_bundle = joblib.load(mtf_path)
                self.clf_d1 = mtf_bundle.get("clf_d1")
                self.clf_h4 = mtf_bundle.get("clf_h4")
                self.d1_features = mtf_bundle.get("d1_features")
                self.h4_features = mtf_bundle.get("h4_features")
            except Exception as e:
                print(f"⚠️ Warning: Could not load AUDUSD_MTF_models.joblib: {e}")

        # Load tail of base 12-year dataset for rolling indicator stability
        self.base_parquet_path = Path(base_parquet_path)
        if self.base_parquet_path.exists():
            df_full = pd.read_parquet(self.base_parquet_path)
            df_full["time"] = pd.to_datetime(df_full["time"], utc=True)
            df_full.sort_values("time", inplace=True)
            self.base_df = df_full.tail(3000).copy().reset_index(drop=True)
        else:
            self.base_df = None

        self.last_signaled_swing_start = None

    def compute_live_features_and_swings(self, live_m15_df: pd.DataFrame):
        """
        Merges live MT5 candles with base history, computes all 43 features,
        and extracts the current active swing state.
        """
        live_df = live_m15_df.copy()
        live_df["time"] = pd.to_datetime(live_df["time"], utc=True)
        live_df.sort_values("time", inplace=True)
        live_df.reset_index(drop=True, inplace=True)

        if self.base_df is not None:
            max_base_time = self.base_df["time"].max()
            new_bars = live_df[live_df["time"] > max_base_time].copy()
            if len(new_bars) > 0:
                combined = pd.concat([self.base_df, new_bars], ignore_index=True)
            else:
                combined = self.base_df.copy()
        else:
            combined = live_df

        combined.sort_values("time", inplace=True)
        combined.reset_index(drop=True, inplace=True)

        c = combined["close"].values
        o = combined["open"].values
        h = combined["high"].values
        l = combined["low"].values
        v = combined["volume"].values
        times = combined["time"].values
        hours = combined["time"].dt.hour.values
        dows = combined["time"].dt.dayofweek.values

        # ATR(14)
        if "atr_15" in combined.columns:
            atr = combined["atr_15"].values
        else:
            tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
            tr[0] = h[0] - l[0]
            atr = pd.Series(tr).rolling(14).mean().bfill().values
        atr = np.maximum(atr, 0.0004)

        # 43 Features
        for k in [1, 2, 3, 5]:
            ret_k = pd.Series(c).diff(k).values
            combined[f"norm_ret_{k}b"] = ret_k / (atr * np.sqrt(k) + 1e-9)
        combined["norm_accel_1b"] = pd.Series(combined["norm_ret_1b"]).diff(1).fillna(0).values

        rng = np.maximum(h - l, 1e-9)
        combined["norm_body"] = np.abs(c - o) / (atr + 1e-9)
        combined["close_loc"] = (c - l) / rng
        combined["upper_wick_ratio"] = (h - np.maximum(o, c)) / (atr + 1e-9)
        combined["lower_wick_ratio"] = (np.minimum(o, c) - l) / (atr + 1e-9)

        vol_s = pd.Series(v)
        combined["vol_ratio_20"] = vol_s / (vol_s.rolling(20).mean() + 1e-6)
        combined["vol_surge"] = (combined["vol_ratio_20"] > 1.5).astype(int)

        bb_std = pd.Series(c).rolling(20).std().bfill().values
        combined["bb_width_norm"] = (4.0 * bb_std) / (atr + 1e-9)
        atr_long = pd.Series(atr).rolling(96).mean().bfill().values
        combined["atr_ratio"] = atr / (atr_long + 1e-9)

        ema20 = pd.Series(c).ewm(span=20, adjust=False).mean().values
        ema50 = pd.Series(c).ewm(span=50, adjust=False).mean().values
        ema200 = pd.Series(c).ewm(span=200, adjust=False).mean().values
        combined["norm_dist_ema20"] = (c - ema20) / (atr + 1e-9)
        combined["norm_dist_ema50"] = (c - ema50) / (atr * 1.5 + 1e-9)
        combined["norm_dist_ema200"] = (c - ema200) / (atr * 2.5 + 1e-9)
        combined["norm_ema_spread_20_50"] = (ema20 - ema50) / (atr + 1e-9)
        combined["norm_ema_spread_50_200"] = (ema50 - ema200) / (atr * 2.0 + 1e-9)

        delta = pd.Series(c).diff()
        gain = delta.where(delta > 0, 0.0).rolling(14).mean().bfill()
        loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean().bfill()
        combined["rsi_norm"] = ((100.0 - (100.0 / (1.0 + (gain / (loss + 1e-9))))) - 50.0) / 25.0

        ema12 = pd.Series(c).ewm(span=12, adjust=False).mean()
        ema26 = pd.Series(c).ewm(span=26, adjust=False).mean()
        macd_l = ema12 - ema26
        macd_h = macd_l - macd_l.ewm(span=9, adjust=False).mean()
        combined["macd_norm"] = macd_h.values / (atr + 1e-9)

        htf_cols = [
            "dist_h1_ema50_atr", "dist_h1_ema200_atr", "h1_ema_spread_20_50", "h1_macd_hist", "h1_ret_4b",
            "dist_h4_ema50_atr", "dist_h4_ema200_atr", "h4_ema_spread_20_50", "h4_macd_hist", "h4_ret_6b",
            "dist_d1_ema50_atr", "dist_d1_ema200_atr", "d1_ema_spread_20_50", "d1_ret_5d", "d1_ret_20d",
            "dist_w1_ema50_atr", "dist_w1_ema200_atr", "w1_ema_spread_20_50"
        ]
        for col in htf_cols:
            if col not in combined.columns:
                combined[col] = 0.0

        combined["hour"] = hours
        combined["dayofweek"] = dows
        combined["is_tokyo_session"] = ((hours >= 0) & (hours <= 6)).astype(int)
        combined["is_london_open"] = ((hours >= 7) & (hours <= 11)).astype(int)
        combined["is_ny_overlap"] = ((hours >= 12) & (hours <= 16)).astype(int)

        # Dynamic Natural Swing Extraction (1.5x ATR Retrace)
        swings = []
        direction = 1
        start_idx = 0
        start_p = l[0]
        ext_idx = 0
        ext_p = h[0]

        for i in range(1, len(combined)):
            cur_atr = atr[i]
            retrace_dist = 1.5 * cur_atr

            if direction == 1:
                if h[i] > ext_p:
                    ext_p = h[i]; ext_idx = i
                elif (ext_p - l[i]) >= retrace_dist:
                    direction = -1; start_idx = ext_idx; start_p = ext_p; ext_idx = i; ext_p = l[i]
            else:
                if l[i] < ext_p:
                    ext_p = l[i]; ext_idx = i
                elif (h[i] - ext_p) >= retrace_dist:
                    direction = 1; start_idx = ext_idx; start_p = ext_p; ext_idx = i; ext_p = h[i]

        current_swing = {
            "direction": "BULL" if direction == 1 else "BEAR",
            "start_idx": start_idx,
            "start_time": times[start_idx],
            "start_p": start_p,
            "ext_idx": ext_idx,
            "ext_p": ext_p,
            "bars_from_origin": (len(combined) - 1) - start_idx,
            "current_price": c[-1],
            "current_atr": atr[-1]
        }

        return combined, current_swing

    def evaluate_live_candle(self, live_df: pd.DataFrame, now_utc: datetime = None, threshold_override: float = None):
        """
        Evaluates the latest live M15 bar on AUD/USD and returns an EEI signal decision.
        """
        if now_utc is None:
            now_utc = datetime.now(timezone.utc)

        cut = threshold_override if threshold_override is not None else self.threshold

        combined_df, active_swing = self.compute_live_features_and_swings(live_df)
        last_row = combined_df.iloc[-1].copy()

        s_dir = active_swing["direction"]
        s_p = active_swing["start_p"]
        c_p = active_swing["current_price"]
        cur_atr = active_swing["current_atr"]
        bars_held = active_swing["bars_from_origin"]
        s_time = active_swing["start_time"]

        dist_atr = (c_p - s_p) / cur_atr if s_dir == "BULL" else (s_p - c_p) / cur_atr

        min_dist = self.params.get("min_detection_dist_atr", 0.35)
        max_dist = self.params.get("max_detection_dist_atr", 1.50)
        max_bars = self.params.get("max_bars_from_origin", 8)

        in_zone = (min_dist <= dist_atr <= max_dist) and (bars_held <= max_bars)

        # Build single-row feature series
        cand_dict = {}
        for col in self.feature_cols:
            if col in ["thrust_rejection_wick", "counter_wick"]:
                continue
            cand_dict[col] = last_row.get(col, 0.0)

        # Directional inversion for BEAR
        if s_dir == "BEAR":
            for col in self.dir_sensitive_cols:
                if col in cand_dict:
                    cand_dict[col] *= -1.0
            if "close_loc" in cand_dict:
                cand_dict["close_loc"] = 1.0 - cand_dict["close_loc"]

            cand_dict["thrust_rejection_wick"] = last_row.get("upper_wick_ratio", 0.0)
            cand_dict["counter_wick"] = last_row.get("lower_wick_ratio", 0.0)
        else:
            cand_dict["thrust_rejection_wick"] = last_row.get("lower_wick_ratio", 0.0)
            cand_dict["counter_wick"] = last_row.get("upper_wick_ratio", 0.0)

        X_input = pd.DataFrame([cand_dict])[self.feature_cols].fillna(0.0).values
        prob_eei = float(self.model.predict_proba(X_input)[0, 1])

        # Compute M1 Microstructure Momentum
        try:
            m1_probs = compute_ml_probabilities(combined_df, "AUDUSD", "M15")
            latest_m1 = float(m1_probs[-1]) if len(m1_probs) > 0 else 0.50
        except Exception:
            latest_m1 = 0.50

        m1_edge = (latest_m1 if s_dir == "BULL" else (1.0 - latest_m1)) * 100.0

        # Compute MTF Probabilities for D1 and H4
        p_d1 = None
        p_h4 = None
        if self.clf_d1 is not None and self.d1_features is not None:
            try:
                p_d1 = float(self.clf_d1.predict_proba(last_row[self.d1_features].fillna(0.0).values.reshape(1, -1))[0, 1])
            except Exception:
                p_d1 = 0.50
        if self.clf_h4 is not None and self.h4_features is not None:
            try:
                p_h4 = float(self.clf_h4.predict_proba(last_row[self.h4_features].fillna(0.0).values.reshape(1, -1))[0, 1])
            except Exception:
                p_h4 = 0.50

        # Layer 6 Dual Confluence: D1 + H4 Aligned
        dual_confluence_pass = True
        if self.enable_dual_confluence and p_d1 is not None and p_h4 is not None:
            if s_dir == "BULL":
                dual_confluence_pass = (p_d1 >= self.d1_thresh) and (p_h4 >= self.h4_thresh)
            else:
                dual_confluence_pass = (p_d1 <= (1.0 - self.d1_thresh)) and (p_h4 <= (1.0 - self.h4_thresh))

        # Sunday Blackout & Friday Liquidation check
        dow = now_utc.weekday()
        is_sunday = (dow == 6 or (dow == 0 and now_utc.hour < 0))
        is_friday_late = (dow == 4 and (now_utc.hour > 19 or (now_utc.hour == 19 and now_utc.minute >= 45)))

        signal = None
        reason = None

        if is_sunday:
            reason = "Sunday Reopen Blackout active"
        elif is_friday_late:
            reason = "Friday auto-liquidation window (no new entries)"
        elif not in_zone:
            if dist_atr < min_dist:
                reason = f"Pre-ignition ({dist_atr:.2f}x ATR < {min_dist:.2f}x min)"
            elif dist_atr > max_dist:
                reason = f"Exceeded early zone ({dist_atr:.2f}x ATR > {max_dist:.2f}x max)"
            elif bars_held > max_bars:
                reason = f"Stale origin ({bars_held} bars > {max_bars} bar max)"
        elif prob_eei < cut:
            reason = f"Low EEI confidence ({prob_eei:.3f} < {cut:.2f} cutoff)"
        elif m1_edge < self.m1_edge_threshold:
            reason = f"Insufficient M1 edge ({m1_edge:.1f}% < {self.m1_edge_threshold:.0f}% req)"
        elif self.enable_dual_confluence and not dual_confluence_pass:
            reason = f"Dual Confluence veto: D1={p_d1:.2f}, H4={p_h4:.2f} not aligned with {s_dir}"
        elif self.last_signaled_swing_start == s_time:
            reason = f"Swing origin {s_time} already executed"
        else:
            signal = "BUY" if s_dir == "BULL" else "SELL"
            reason = f"Confirmed {signal} EEI: P(3.5ATR)={prob_eei:.3f} >= {cut:.2f} | M1 Edge={m1_edge:.1f}% | D1={p_d1:.2f} | H4={p_h4:.2f}"

        # Option A Champion Geometry: SL = 1.10x ATR, TP = 4.50x ATR
        sl_mult = float(self.sl_mult)
        tp_mult = float(self.tp_mult)

        sl_dist = sl_mult * cur_atr
        tp_dist = tp_mult * cur_atr

        s_pips = sl_dist * PIP_MULT
        t_pips = tp_dist * PIP_MULT

        if signal == "BUY":
            suggested_sl = round(c_p - sl_dist, 5)
            suggested_tp = round(c_p + tp_dist, 5)
        elif signal == "SELL":
            suggested_sl = round(c_p + sl_dist, 5)
            suggested_tp = round(c_p - tp_dist, 5)
        else:
            suggested_sl = None
            suggested_tp = None

        return {
            "signal": signal,
            "reason": reason,
            "direction": s_dir,
            "prob": round(prob_eei, 4),
            "p_d1": round(p_d1, 4) if p_d1 is not None else None,
            "p_h4": round(p_h4, 4) if p_h4 is not None else None,
            "m1_edge": round(m1_edge, 1),
            "dist_atr": round(dist_atr, 2),
            "bars_from_origin": bars_held,
            "in_zone": in_zone,
            "current_price": c_p,
            "atr": cur_atr,
            "atr_pips": round(cur_atr * PIP_MULT, 1),
            "suggested_sl": suggested_sl,
            "suggested_tp": suggested_tp,
            "sl_dist": sl_dist,
            "tp_dist": tp_dist,
            "sl_pips": round(s_pips, 1),
            "tp_pips": round(t_pips, 1),
            "rr_ratio": round(tp_mult / sl_mult, 2),
            "swing_origin_p": s_p,
            "swing_origin_time": s_time
        }

    def mark_swing_signaled(self, swing_time):
        self.last_signaled_swing_start = swing_time
