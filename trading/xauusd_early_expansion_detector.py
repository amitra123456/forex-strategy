"""
XAU/USD Real-Time 3.5-ATR Early Expansion Ignition (EEI) Detector
================================================================
Production inference engine that monitors live Gold market data and detects
impending >= 3.50x ATR natural swings BEFORE price has exceeded 1.20x ATR
from the swing origin.

Features & Operations:
1. Loads pre-trained bundle: models/xauusd_3_5atr_early_detection_bundle.joblib.
2. Loads base 5-tier normalized historical feature matrix:
   data/processed/xauusd_5tier_normalized_12y.parquet.
3. Tracks natural swings dynamically using real-time ATR (1.5x ATR retrace threshold).
4. Slices live MT5 M15 candles, appends them to base history, and updates:
   - Micro impulse & velocity (norm_ret_1b, norm_ret_2b, norm_ret_3b, norm_body, close_loc)
   - EMAs (norm_dist_ema20, norm_dist_ema50, norm_ema_spread_20_50)
   - Volatility & Volume (vol_ratio_20, vol_surge, atr_ratio, bb_width_norm, rsi_norm, macd_norm)
   - Multi-timeframe H1/H4/D1/W1 alignment indicators
   - Temporal calendar features (hour, dayofweek)
5. Detects when the developing swing is inside the Early Detection Zone:
   0.35x <= dist_from_origin <= 1.20x ATR (and bars_from_origin <= 8).
6. Evaluates model probability P(>= 3.50x ATR) with directional invariance.
7. Emits execution signals with optimal baseline geometry:
   - Stop-Loss: 2.50x ATR
   - Take-Profit: 2.75x ATR (1.10 R:R)
   - Confidence Cutoff: >= 0.40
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

class XAUUSDEarlyExpansionDetector:
    def __init__(self, bundle_path=None, base_parquet_path=None, threshold=0.25, m1_edge_threshold=50.0,
                 enable_h1_filter=True, h1_bull_thresh=0.50, h1_bear_thresh=0.50,
                 sl_mult=1.50, tp_mult=3.00):
        if bundle_path is None:
            bundle_path = PROJECT_ROOT / "models" / "xauusd_3_5atr_early_detection_bundle.joblib"
        if base_parquet_path is None:
            base_parquet_path = PROJECT_ROOT / "data" / "processed" / "xauusd_5tier_normalized_12y.parquet"

        self.bundle_path = Path(bundle_path)
        if not self.bundle_path.exists():
            raise FileNotFoundError(f"Model bundle not found at {self.bundle_path}")

        self.bundle = joblib.load(self.bundle_path)
        self.model = self.bundle["model"]
        self.feature_cols = self.bundle["feature_cols"]
        self.dir_sensitive_cols = self.bundle["dir_sensitive_cols"]
        self.thresholds = self.bundle.get("calibrated_thresholds", {"high_frequency": 0.25, "high_conviction": 0.35})
        self.params = self.bundle.get("target_parameters", {
            "target_move_atr": 3.50,
            "max_detection_dist_atr": 1.20,
            "min_detection_dist_atr": 0.35,
            "sl_origin_buffer_atr": 0.30
        })

        self.threshold = float(threshold)
        self.m1_edge_threshold = float(m1_edge_threshold)
        self.enable_h1_filter = bool(enable_h1_filter)
        self.h1_bull_thresh = float(h1_bull_thresh)
        self.h1_bear_thresh = float(h1_bear_thresh)
        self.sl_mult = float(sl_mult)
        self.tp_mult = float(tp_mult)

        # Load live MTF models for Layer 4 H1 TrendNet Overlay
        self.clf_h1 = None
        self.h1_features = None
        mtf_path = PROJECT_ROOT / "models" / "live" / "XAUUSD_MTF_models.joblib"
        if mtf_path.exists():
            try:
                mtf_bundle = joblib.load(mtf_path)
                self.clf_h1 = mtf_bundle.get("clf_h1")
                self.h1_features = mtf_bundle.get("h1_features")
            except Exception as e:
                print(f"⚠️ Warning: Could not load XAUUSD MTF models: {e}")

        # Load tail of base 5-tier dataset for live feature synthesis
        self.base_parquet_path = Path(base_parquet_path)
        if self.base_parquet_path.exists():
            # Load last 3000 rows to ensure full rolling window support (e.g. 96-bar ATR, 200 EMAs)
            df_full = pd.read_parquet(self.base_parquet_path)
            df_full["time"] = pd.to_datetime(df_full["time"], utc=True)
            df_full.sort_values("time", inplace=True)
            self.base_df = df_full.tail(3000).copy().reset_index(drop=True)
        else:
            self.base_df = None

        self.last_signaled_swing_start = None

    def compute_live_features_and_swings(self, live_m15_df: pd.DataFrame):
        """
        Merges live MT5 candles with base 5-tier history, computes all 34 features,
        and extracts the current active swing state.
        """
        if self.base_df is None or len(self.base_df) == 0:
            return None, None

        df = self.base_df.copy()
        live_m15 = live_m15_df.copy()

        # Normalize column names in live feed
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
        df["atr_15"] = atr

        # 2. EMAs
        df["ema_20"] = pd.Series(c).ewm(span=20, adjust=False).mean().values
        df["ema_50"] = pd.Series(c).ewm(span=50, adjust=False).mean().values

        # 3. Volume Surge
        vol_s = pd.Series(v)
        df["vol_ratio_20"] = vol_s / (vol_s.rolling(20).mean() + 1e-6)
        df["vol_surge"] = (df["vol_ratio_20"] > 1.5).astype(int)

        # 4. M15 Normalized Features
        for k in [1, 2, 3]:
            df[f"norm_ret_{k}b"] = pd.Series(c).diff(k).values / (atr * np.sqrt(k) + 1e-9)
        df["norm_body"] = np.abs(c - o) / (atr + 1e-9)
        df["close_loc"] = (c - l) / (np.maximum(h - l, 1e-9))
        df["norm_dist_ema20"] = (c - df["ema_20"]) / (atr + 1e-9)
        df["norm_dist_ema50"] = (c - df["ema_50"]) / (atr * 1.5 + 1e-9)
        df["norm_ema_spread_20_50"] = (df["ema_20"] - df["ema_50"]) / (atr + 1e-9)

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

        # Alpha Lab Ignition Velocity (d1) & Acceleration (d2) Features
        df["d1_rsi_1b"] = df["rsi_norm"].diff(1).fillna(0.0)
        df["d1_ema_sp_1b"] = df["norm_ema_spread_20_50"].diff(1).fillna(0.0)
        df["d2_ret_1b"] = df["norm_ret_1b"].diff(1).fillna(0.0)
        df["d2_rsi_1b"] = df["d1_rsi_1b"].diff(1).fillna(0.0)

        # 5. Resample HTF H1 for fresh bars
        h1 = df.set_index("time").resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
        h1["h1_c"] = h1["close"]
        h1["h1_ema20"] = h1["h1_c"].ewm(span=20, adjust=False).mean()
        h1["h1_ema50"] = h1["h1_c"].ewm(span=50, adjust=False).mean()
        h1_tr = np.maximum(h1["high"] - h1["low"], np.maximum(abs(h1["high"] - h1["h1_c"].shift(1)), abs(h1["low"] - h1["h1_c"].shift(1))))
        h1["h1_atr14"] = h1_tr.rolling(14).mean().bfill()
        h1_atr_l = h1["h1_atr14"].rolling(48).mean().bfill()
        h1["h1_atr_ratio"] = h1["h1_atr14"] / (h1_atr_l + 1e-9)
        h1["h1_norm_ema_spread_20_50"] = (h1["h1_ema20"] - h1["h1_ema50"]) / (h1["h1_atr14"] + 1e-9)
        h1["h1_norm_dist_ema20"] = (h1["h1_c"] - h1["h1_ema20"]) / (h1["h1_atr14"] + 1e-9)
        h1["h1_norm_ret_1b"] = h1["h1_c"].diff(1) / (h1["h1_atr14"] + 1e-9)
        h1["h1_norm_ret_4b"] = h1["h1_c"].diff(4) / (h1["h1_atr14"] * 2.0 + 1e-9)
        h1_d = h1["h1_c"].diff()
        h1_g = h1_d.where(h1_d > 0, 0.0).rolling(14).mean().bfill()
        h1_ls = (-h1_d.where(h1_d < 0, 0.0)).rolling(14).mean().bfill()
        h1["h1_rsi_norm"] = ((100.0 - (100.0 / (1.0 + (h1_g / (h1_ls + 1e-9))))) - 50.0) / 25.0
        h1["h1_time_completed"] = h1["time"] + pd.Timedelta(hours=1)

        h1_cols = ["h1_time_completed", "h1_norm_ema_spread_20_50", "h1_norm_dist_ema20", "h1_norm_ret_1b", "h1_norm_ret_4b", "h1_rsi_norm", "h1_atr_ratio"]
        df = pd.merge_asof(
            df.drop(columns=[col for col in h1_cols if col in df.columns and col != "time"]),
            h1[h1_cols].sort_values("h1_time_completed"),
            left_on="time",
            right_on="h1_time_completed",
            direction="backward"
        )

        df["hour"] = df["time"].dt.hour
        df["dayofweek"] = df["time"].dt.dayofweek

        # 6. Natural Swing Extraction (1.5x ATR Retrace)
        N = len(df)
        times_arr = df["time"].values
        direction = 1
        start_idx = 0
        start_p = l[0]
        ext_idx = 0
        ext_p = h[0]

        for i in range(1, N):
            cur_atr = atr[i] if atr[i] > 0.5 else 1.5
            retrace_dist = 1.5 * cur_atr
            if direction == 1:
                if h[i] > ext_p:
                    ext_p = h[i]
                    ext_idx = i
                elif (ext_p - l[i]) >= retrace_dist:
                    direction = -1
                    start_idx = ext_idx
                    start_p = ext_p
                    ext_idx = i
                    ext_p = l[i]
            else:
                if l[i] < ext_p:
                    ext_p = l[i]
                    ext_idx = i
                elif (h[i] - ext_p) >= retrace_dist:
                    direction = 1
                    start_idx = ext_idx
                    start_p = ext_p
                    ext_idx = i
                    ext_p = h[i]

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

    def evaluate_live_candle(self, live_m15_df: pd.DataFrame, now_utc: datetime = None, threshold_override: float = None, p_h1: float = None):
        """
        Evaluates the current closed M15 bar against EEI criteria, M1 Directional Edge, and Layer 4 H1 TrendNet.
        Returns full diagnostic dictionary and actionable signal if criteria are satisfied.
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
        cur_atr = max(active_swing["atr"], 0.50)
        bars_held = active_swing["bars_from_start"]
        s_time = active_swing["start_time"]

        dist_atr = (c_p - s_p) / cur_atr if s_dir == "BULL" else (s_p - c_p) / cur_atr

        min_dist = float(self.params.get("min_detection_dist_atr", 0.35))
        max_dist = float(self.params.get("max_detection_dist_atr", 1.20))
        max_bars = 8

        in_zone = (min_dist <= dist_atr <= max_dist) and (bars_held <= max_bars)

        # Build directionally invariant feature vector
        latest_row = df.iloc[-1]
        dir_mult = 1.0 if s_dir == "BULL" else -1.0
        row_dict = {}

        for col in self.feature_cols:
            val = latest_row.get(col, 0.0)
            if pd.isna(val):
                val = 0.0
            if col in self.dir_sensitive_cols:
                val = val * dir_mult
            elif col in ["rsi_norm", "h1_rsi_norm", "h4_rsi_norm", "d1_rsi_norm"]:
                val = 50.0 + dir_mult * (val - 50.0)
            elif col == "close_loc":
                val = val if s_dir == "BULL" else (1.0 - val)
            row_dict[col] = float(val)

        df_eval = pd.DataFrame([row_dict])[self.feature_cols].fillna(0.0)
        prob = float(self.model.predict_proba(df_eval.values)[0, 1])

        # Compute M1 Directional Edge
        try:
            m1_probs = compute_ml_probabilities(df.tail(100), "XAUUSD", "M15")
            latest_m1 = float(m1_probs[-1]) if len(m1_probs) > 0 else 0.50
            m1_edge = (latest_m1 if s_dir == "BULL" else (1.0 - latest_m1)) * 100.0
        except Exception:
            latest_m1 = 0.50
            m1_edge = 50.0

        # Compute or verify p_h1
        if p_h1 is None and self.clf_h1 is not None and self.h1_features is not None:
            try:
                missing = [c for c in self.h1_features if c not in df.columns]
                if not missing:
                    h1_row = df[self.h1_features].iloc[-1:].values
                    p_h1 = float(self.clf_h1.predict_proba(h1_row)[0, 1])
            except Exception:
                p_h1 = None

        h1_pass = True
        if self.enable_h1_filter and p_h1 is not None:
            if s_dir == "BULL" and p_h1 < self.h1_bull_thresh:
                h1_pass = False
            elif s_dir == "BEAR" and p_h1 > self.h1_bear_thresh:
                h1_pass = False

        # Causal Zero-Leakage H4 EMA50 Trend Alignment Shield (50 H4 bars = 800 M15 bars)
        h4_ema50 = float(pd.Series(df["close"].values).ewm(span=800, adjust=False).mean().iloc[-1])
        causal_h4_ok = (c_p >= h4_ema50) if s_dir == "BULL" else (c_p <= h4_ema50)

        signal = None
        reason = None

        if not in_zone:
            if dist_atr < min_dist:
                reason = f"Move too small ({dist_atr:.2f} < {min_dist:.2f} ATR)"
            elif dist_atr > max_dist:
                reason = f"Move already expanded ({dist_atr:.2f} > {max_dist:.2f} ATR)"
            else:
                reason = f"Too many bars since origin ({bars_held} > {max_bars})"
        elif s_time == self.last_signaled_swing_start:
            reason = f"Swing origin {s_time} already signaled"
        elif not causal_h4_ok:
            reason = f"Causal H4 EMA50 trend shield veto (Spot {c_p:.2f} vs H4_EMA50 {h4_ema50:.2f} for {s_dir})"
        elif prob < cut:
            reason = f"Confidence sub-threshold: P={prob:.3f} < {cut:.2f}"
        elif m1_edge < self.m1_edge_threshold:
            reason = f"M1 Directional Edge sub-threshold: {m1_edge:.1f}% < {self.m1_edge_threshold:.1f}%"
        elif self.enable_h1_filter and not h1_pass:
            reason = f"Layer 4 H1 TrendNet veto (P_H1={p_h1:.3f} adverse to {s_dir})"
        else:
            signal = "BUY" if s_dir == "BULL" else "SELL"
            reason = f"EEI Ignition Confirmed: P={prob:.3f} >= {cut:.2f} | M1 Edge={m1_edge:.1f}% | H1={p_h1 if p_h1 is not None else 0.50:.3f} ({dist_atr:.2f} ATR)"

        # Layer 4 Sweet Spot Geometry: SL = 1.50x ATR, TP = 3.00x ATR
        sl_mult = float(getattr(self, "sl_mult", 1.50))
        tp_mult = float(getattr(self, "tp_mult", 3.00))
        sl_dist = round(sl_mult * cur_atr, 2)
        tp_dist = round(tp_mult * cur_atr, 2)

        sl_price = round(c_p - sl_dist if signal == "BUY" else c_p + sl_dist, 2) if signal else None
        tp_price = round(c_p + tp_dist if signal == "BUY" else c_p - tp_dist, 2) if signal else None

        return {
            "signal": signal,
            "side": signal,
            "prob": float(prob),
            "p_h1": round(p_h1, 4) if p_h1 is not None else None,
            "m1_edge": float(m1_edge),
            "threshold": float(cut),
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

    def evaluate(self, current_features_dict, swing_info):
        """Legacy evaluate method for backward compatibility."""
        cur_atr = max(swing_info.get("atr", 1.5), 0.5)
        s_dir = swing_info.get("dir", "BULL")
        s_p = swing_info.get("start_price", 0.0)
        c_p = swing_info.get("current_price", 0.0)

        dist_atr = (c_p - s_p) / cur_atr if s_dir == "BULL" else (s_p - c_p) / cur_atr

        min_dist = self.params.get("min_detection_dist_atr", 0.35)
        max_dist = self.params.get("max_detection_dist_atr", 1.20)
        in_zone = (min_dist <= dist_atr <= max_dist)

        dir_mult = 1.0 if s_dir == "BULL" else -1.0
        row = {}
        for col in self.feature_cols:
            val = current_features_dict.get(col, 0.0)
            if col in self.dir_sensitive_cols:
                val = val * dir_mult
            elif col in ["rsi_norm", "h1_rsi_norm", "h4_rsi_norm", "d1_rsi_norm"]:
                val = 50.0 + dir_mult * (val - 50.0)
            elif col == "close_loc":
                val = val if s_dir == "BULL" else (1.0 - val)
            row[col] = float(val)

        df_in = pd.DataFrame([row])[self.feature_cols].fillna(0).values
        prob = float(self.model.predict_proba(df_in)[0, 1])

        signal = None
        if in_zone and prob >= self.threshold:
            signal = "BUY" if s_dir == "BULL" else "SELL"

        sl_dist = 2.50 * cur_atr
        tp_dist = 2.75 * cur_atr
        sl_price = c_p - sl_dist if signal == "BUY" else c_p + sl_dist
        tp_price = c_p + tp_dist if signal == "BUY" else c_p - tp_dist

        return {
            "is_in_detection_zone": bool(in_zone),
            "dist_from_origin_atr": float(dist_atr),
            "prob_3_5atr": prob,
            "signal": signal,
            "threshold_used": self.threshold,
            "suggested_sl": float(sl_price) if signal else None,
            "suggested_tp": float(tp_price) if signal else None,
            "risk_atr": 2.50,
            "reward_atr": 2.75,
            "rr_ratio": 1.10
        }

if __name__ == "__main__":
    detector = XAUUSDEarlyExpansionDetector()
    print("XAUUSD Early Expansion Ignition Detector initialized successfully!")
    print(f"Features: {len(detector.feature_cols)} | Default Cutoff: {detector.threshold}")
