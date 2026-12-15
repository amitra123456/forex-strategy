"""
GBP/USD Real-Time 5-ATR Early Expansion Ignition (EEI) Detector
================================================================
Production inference engine that monitors live GBP/USD market data and detects
impending >= 5.00x ATR natural swings BEFORE price has exceeded 1.50x ATR
from the swing origin.

Features & Operations:
1. Loads pre-trained bundle: models/gbpusd_5atr_early_detection_bundle.joblib.
2. Loads base MTF historical feature matrix:
   data/processed/gbpusd_mtf_features_12y.parquet.
3. Tracks natural swings dynamically using real-time ATR (1.5x ATR retrace threshold).
4. Appends live MT5 M15 candles to base history and updates:
   - Micro impulse & velocity (norm_ret_1b, norm_ret_2b, norm_ret_3b, norm_ret_5b, norm_accel_1b)
   - Candle anatomy (norm_body, close_loc, thrust_rejection_wick, counter_wick)
   - EMAs (norm_dist_ema20, norm_dist_ema50, norm_dist_ema200, norm_ema_spread_20_50, norm_ema_spread_50_200)
   - Volatility & Volume (vol_ratio_20, vol_surge, atr_ratio, bb_width_norm, rsi_norm, macd_norm)
   - Multi-timeframe H1/H4/D1/W1 alignment indicators
   - Temporal calendar features (hour, dayofweek, is_london_open, is_ny_overlap, is_asian)
5. Detects when the developing swing is inside the Early Detection Zone:
   0.35x <= dist_from_origin <= 1.50x ATR (and bars_from_origin <= 8).
6. Evaluates EEI model probability P(>= 5.00x ATR) with directional invariance.
7. Evaluates M1 Directional Edge:
   BUY requires P(M1) >= 0.52 (Edge >= 52%)
   SELL requires 1 - P(M1) >= 0.52 (Edge >= 52%)
8. Emits execution signals with calibrated Active Mode geometry:
   - Stop-Loss: 1.20x ATR
   - Take-Profit: 3.00x ATR (1 : 2.50 R:R)
   - Confidence Cutoff: >= 0.30 (M1 Edge >= 52%)
   - Max Hold: 24 bars (6 hours)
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

class GBPUSDEarlyExpansionDetector:
    def __init__(self, bundle_path=None, base_parquet_path=None, threshold=0.30, m1_edge_threshold=52.0,
                 enable_dual_shield=True, d1_min=0.40, h4_min=0.40, d1_max=0.60, h4_max=0.60):
        if bundle_path is None:
            bundle_path = PROJECT_ROOT / "models" / "gbpusd_5atr_early_detection_bundle.joblib"
        if base_parquet_path is None:
            base_parquet_path = PROJECT_ROOT / "data" / "processed" / "gbpusd_mtf_features_12y.parquet"

        self.bundle_path = Path(bundle_path)
        if not self.bundle_path.exists():
            raise FileNotFoundError(f"Model bundle not found at {self.bundle_path}")

        self.bundle = joblib.load(self.bundle_path)
        self.model = self.bundle["model"]
        self.feature_cols = self.bundle["feature_cols"]
        self.dir_sensitive_cols = self.bundle["dir_sensitive_cols"]
        self.thresholds = self.bundle.get("calibrated_thresholds", {"high_conviction": 0.38, "active_mode": 0.30})
        self.params = self.bundle.get("target_parameters", {
            "target_move_atr": 5.00,
            "max_detection_dist_atr": 1.50,
            "min_detection_dist_atr": 0.35,
            "max_bars_from_origin": 8
        })

        self.threshold = float(threshold)
        self.m1_edge_threshold = float(m1_edge_threshold)
        self.enable_dual_shield = bool(enable_dual_shield)
        self.d1_min = float(d1_min)
        self.h4_min = float(h4_min)
        self.d1_max = float(d1_max)
        self.h4_max = float(h4_max)

        # Load live MTF models for Dual Anti-Adverse Shield (D1 + H4)
        self.clf_d1 = None
        self.d1_features = None
        self.clf_h4 = None
        self.h4_features = None
        mtf_path = PROJECT_ROOT / "models" / "live" / "GBPUSD_MTF_models.joblib"
        if not mtf_path.exists():
            mtf_path = PROJECT_ROOT / "models" / "live" / "GBPUSD_MTF_5TIER_models.joblib"
        if mtf_path.exists():
            try:
                mtf_bundle = joblib.load(mtf_path)
                self.clf_d1 = mtf_bundle.get("clf_d1")
                self.d1_features = mtf_bundle.get("d1_features")
                self.clf_h4 = mtf_bundle.get("clf_h4")
                self.h4_features = mtf_bundle.get("h4_features")
            except Exception as e:
                print(f"⚠️ Warning: Could not load GBPUSD MTF models: {e}")

        # Load tail of base 12-year dataset for rolling stability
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
        Merges live MT5 candles with base history, computes all features,
        and extracts the current active swing state.
        """
        if self.base_df is None or len(self.base_df) == 0:
            return None, None

        df = self.base_df.copy()
        live_m15 = live_m15_df.copy()

        rename_map = {'open': 'open', 'high': 'high', 'low': 'low', 'close': 'close', 'volume': 'volume', 'time': 'time',
                      'Open': 'open', 'High': 'high', 'Low': 'low', 'Close': 'close', 'Volume': 'volume', 'Time': 'time'}
        live_m15.rename(columns=rename_map, inplace=True)

        if "time" in live_m15.columns:
            live_m15["time"] = pd.to_datetime(live_m15["time"], utc=True)
        else:
            live_m15["time"] = pd.to_datetime(live_m15.index, utc=True)

        live_m15.sort_values("time", inplace=True)

        last_base_t = df["time"].iloc[-1]
        new_bars = live_m15[live_m15["time"] > last_base_t]

        if len(new_bars) > 0:
            for _, r in new_bars.iterrows():
                last_row = df.iloc[-1].copy()
                last_row["time"] = r["time"]
                last_row["open"] = float(r["open"])
                last_row["high"] = float(r["high"])
                last_row["low"] = float(r["low"])
                last_row["close"] = float(r["close"])
                last_row["volume"] = float(r.get("volume", 100.0))
                df = pd.concat([df, pd.DataFrame([last_row])], ignore_index=True)

        c = df["close"].values
        o = df["open"].values
        h = df["high"].values
        l = df["low"].values
        v = df["volume"].values

        # 1. M15 ATR(14)
        tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
        tr[0] = h[0] - l[0]
        atr = pd.Series(tr).rolling(14).mean().bfill().values
        atr = np.maximum(atr, 0.0004) # 4 pip floor
        df["atr_15"] = atr

        # 2. EMAs
        df["ema_20"] = pd.Series(c).ewm(span=20, adjust=False).mean().values
        df["ema_50"] = pd.Series(c).ewm(span=50, adjust=False).mean().values
        df["ema_200"] = pd.Series(c).ewm(span=200, adjust=False).mean().values

        # 3. Volume Surge
        vol_s = pd.Series(v)
        df["vol_ratio_20"] = vol_s / (vol_s.rolling(20).mean() + 1e-6)
        df["vol_surge"] = (df["vol_ratio_20"] > 1.5).astype(int)

        # 4. Normalized Returns & Velocity
        for k in [1, 2, 3, 5]:
            df[f"norm_ret_{k}b"] = pd.Series(c).diff(k).values / (atr * np.sqrt(k) + 1e-9)
        df["norm_accel_1b"] = pd.Series(df["norm_ret_1b"]).diff(1).fillna(0).values

        # 5. Candle Anatomy
        rng = np.maximum(h - l, 1e-9)
        df["norm_body"] = np.abs(c - o) / (atr + 1e-9)
        df["close_loc"] = (c - l) / rng
        df["upper_wick_ratio"] = (h - np.maximum(o, c)) / (atr + 1e-9)
        df["lower_wick_ratio"] = (np.minimum(o, c) - l) / (atr + 1e-9)

        # 6. Distances & Spreads
        df["norm_dist_ema20"] = (c - df["ema_20"]) / (atr + 1e-9)
        df["norm_dist_ema50"] = (c - df["ema_50"]) / (atr * 1.5 + 1e-9)
        df["norm_dist_ema200"] = (c - df["ema_200"]) / (atr * 2.5 + 1e-9)
        df["norm_ema_spread_20_50"] = (df["ema_20"] - df["ema_50"]) / (atr + 1e-9)
        df["norm_ema_spread_50_200"] = (df["ema_50"] - df["ema_200"]) / (atr * 2.0 + 1e-9)

        # 7. Volatility & Oscillators
        atr_long = pd.Series(atr).rolling(96).mean().bfill().values
        df["atr_ratio"] = atr / (atr_long + 1e-9)

        bb_std = pd.Series(c).rolling(20).std().bfill().values
        df["bb_width_norm"] = (4.0 * bb_std) / (atr + 1e-9)

        delta = pd.Series(c).diff()
        gain = delta.where(delta > 0, 0.0).rolling(14).mean().bfill()
        loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean().bfill()
        df["rsi_norm"] = ((100.0 - (100.0 / (1.0 + (gain / (loss + 1e-9))))) - 50.0) / 25.0

        ema12 = pd.Series(c).ewm(span=12, adjust=False).mean()
        ema26 = pd.Series(c).ewm(span=26, adjust=False).mean()
        macd_l = ema12 - ema26
        macd_h = macd_l - macd_l.ewm(span=9, adjust=False).mean()
        df["macd_norm"] = macd_h.values / (atr + 1e-9)

        # 8. Session & Temporal
        hours = df["time"].dt.hour.values
        dows = df["time"].dt.dayofweek.values
        df["hour"] = hours
        df["dayofweek"] = dows
        df["is_london_open"] = ((hours >= 7) & (hours <= 10)).astype(int)
        df["is_ny_overlap"] = ((hours >= 12) & (hours <= 16)).astype(int)
        df["is_asian"] = ((hours >= 0) & (hours <= 6)).astype(int)

        # 9. Natural Swing Extraction (1.5x ATR Retrace)
        N = len(df)
        times_arr = df["time"].values
        direction = 1
        start_idx = 0
        start_p = l[0]
        ext_idx = 0
        ext_p = h[0]

        for i in range(1, N):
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

        active_swing = {
            "dir": "BULL" if direction == 1 else "BEAR",
            "start_idx": start_idx,
            "start_time": times_arr[start_idx],
            "start_p": float(start_p),
            "current_p": float(c[-1]),
            "atr": float(atr[-1]),
            "bars_from_start": N - 1 - start_idx
        }

        return df, active_swing

    def evaluate_live_candle(self, live_m15_df: pd.DataFrame, now_utc: datetime = None, threshold_override: float = None):
        """
        Evaluates the current closed M15 bar against EEI criteria and M1 Directional Edge.
        Returns comprehensive diagnostic dictionary and actionable trade signal.
        """
        cut = threshold_override if threshold_override is not None else self.threshold
        df, active_swing = self.compute_live_features_and_swings(live_m15_df)

        if df is None or active_swing is None:
            return {
                "signal": None,
                "in_zone": False,
                "prob": 0.0,
                "m1_edge": 0.0,
                "reason": "Feature or swing calculation unavailable"
            }

        s_dir = active_swing["dir"]
        s_p = active_swing["start_p"]
        c_p = active_swing["current_p"]
        cur_atr = max(active_swing["atr"], 0.0004)
        bars_held = active_swing["bars_from_start"]
        s_time = active_swing["start_time"]

        dist_atr = (c_p - s_p) / cur_atr if s_dir == "BULL" else (s_p - c_p) / cur_atr

        min_dist = float(self.params.get("min_detection_dist_atr", 0.35))
        max_dist = float(self.params.get("max_detection_dist_atr", 1.50))
        max_bars = int(self.params.get("max_bars_from_origin", 8))

        in_zone = (min_dist <= dist_atr <= max_dist) and (bars_held <= max_bars)

        # Build directionally invariant feature vector
        latest_row = df.iloc[-1]
        dir_mult = 1.0 if s_dir == "BULL" else -1.0
        row_dict = {}

        for col in self.feature_cols:
            if col in ["thrust_rejection_wick", "counter_wick"]:
                continue
            val = latest_row.get(col, 0.0)
            if pd.isna(val):
                val = 0.0
            if col in self.dir_sensitive_cols:
                val = val * dir_mult
            elif col == "rsi_norm":
                val = val * dir_mult
            elif col == "close_loc":
                val = val if s_dir == "BULL" else (1.0 - val)
            row_dict[col] = float(val)

        # Wick features
        upper_w = float(latest_row.get("upper_wick_ratio", 0.0))
        lower_w = float(latest_row.get("lower_wick_ratio", 0.0))
        row_dict["thrust_rejection_wick"] = lower_w if s_dir == "BULL" else upper_w
        row_dict["counter_wick"] = upper_w if s_dir == "BULL" else lower_w

        df_eval = pd.DataFrame([row_dict])[self.feature_cols].fillna(0.0)
        prob_eei = float(self.model.predict_proba(df_eval.values)[0, 1])

        # Compute M1 Directional Edge
        try:
            m1_probs = compute_ml_probabilities(df.tail(100), "GBPUSD", "M15")
            latest_m1 = float(m1_probs[-1]) if len(m1_probs) > 0 else 0.50
            m1_edge = (latest_m1 if s_dir == "BULL" else (1.0 - latest_m1)) * 100.0
        except Exception:
            latest_m1 = 0.50
            m1_edge = 50.0

        # Compute Dual Anti-Adverse Shield (D1 + H4)
        p_d1 = None
        p_h4 = None
        shield_pass = True
        if self.enable_dual_shield and self.clf_d1 is not None and self.clf_h4 is not None:
            try:
                d1_row = df[self.d1_features].iloc[-1:].values
                h4_row = df[self.h4_features].iloc[-1:].values
                p_d1 = float(self.clf_d1.predict_proba(d1_row)[0, 1])
                p_h4 = float(self.clf_h4.predict_proba(h4_row)[0, 1])

                if s_dir == "BULL" and (p_d1 < self.d1_min or p_h4 < self.h4_min):
                    shield_pass = False
                elif s_dir == "BEAR" and (p_d1 > self.d1_max or p_h4 > self.h4_max):
                    shield_pass = False
            except Exception:
                p_d1 = 0.50
                p_h4 = 0.50
                shield_pass = True

        signal = None
        reason = None

        # Check session time: London & NY Overlap (07:00 - 18:00 UTC)
        cur_hour = latest_row.get("hour", 12)
        cur_dow = latest_row.get("dayofweek", 2)
        session_valid = (7 <= cur_hour <= 18) and not (cur_dow == 6 or (cur_dow == 4 and cur_hour >= 19))

        if not session_valid:
            reason = f"Outside active trading window (Hour {cur_hour}:00 UTC)"
        elif not in_zone:
            if dist_atr < min_dist:
                reason = f"Move too small ({dist_atr:.2f} < {min_dist:.2f} ATR)"
            elif dist_atr > max_dist:
                reason = f"Move already expanded ({dist_atr:.2f} > {max_dist:.2f} ATR)"
            else:
                reason = f"Too many bars since origin ({bars_held} > {max_bars})"
        elif s_time == self.last_signaled_swing_start:
            reason = f"Swing origin {s_time} already signaled"
        elif prob_eei < cut:
            reason = f"EEI confidence sub-threshold: P={prob_eei:.3f} < {cut:.2f}"
        elif m1_edge < self.m1_edge_threshold:
            reason = f"M1 Directional Edge sub-threshold: {m1_edge:.1f}% < {self.m1_edge_threshold:.1f}%"
        elif self.enable_dual_shield and not shield_pass:
            reason = f"Dual Anti-Adverse Shield veto (P_D1={p_d1:.3f}, P_H4={p_h4:.3f} adverse to {s_dir})"
        else:
            signal = "BUY" if s_dir == "BULL" else "SELL"
            reason = f"EEI Ignition Confirmed: P={prob_eei:.3f} >= {cut:.2f} | M1 Edge={m1_edge:.1f}% | D1={p_d1:.3f} H4={p_h4:.3f} ({dist_atr:.2f} ATR)"

        # Option A Active Geometry: SL = 1.20x ATR, TP = 3.00x ATR
        sl_mult = 1.20
        tp_mult = 3.00
        sl_dist = round(sl_mult * cur_atr, 5)
        tp_dist = round(tp_mult * cur_atr, 5)

        sl_price = round(c_p - sl_dist if signal == "BUY" else c_p + sl_dist, 5) if signal else None
        tp_price = round(c_p + tp_dist if signal == "BUY" else c_p - tp_dist, 5) if signal else None

        return {
            "signal": signal,
            "side": signal,
            "prob": float(prob_eei),
            "p_d1": round(p_d1, 4) if p_d1 is not None else None,
            "p_h4": round(p_h4, 4) if p_h4 is not None else None,
            "threshold": float(cut),
            "m1_edge": float(m1_edge),
            "m1_edge_threshold": float(self.m1_edge_threshold),
            "in_zone": bool(in_zone),
            "dist_from_origin_atr": float(dist_atr),
            "bars_from_origin": int(bars_held),
            "swing_dir": str(s_dir),
            "swing_origin_p": float(s_p),
            "swing_origin_time": str(s_time),
            "current_price": float(c_p),
            "atr": float(cur_atr),
            "suggested_sl": sl_price,
            "suggested_tp": tp_price,
            "sl_dist": float(sl_dist),
            "tp_dist": float(tp_dist),
            "rr_ratio": round(tp_mult / sl_mult, 2),
            "reason": reason
        }

    def mark_swing_signaled(self, swing_origin_time: str):
        """Marks a swing origin as signaled to prevent duplicate re-entries on same wave."""
        self.last_signaled_swing_start = swing_origin_time
