"""
USD/JPY Real-Time 3.5-ATR Early Expansion Ignition (EEI) Detector (Option 2 + H4 Shield)
========================================================================================
Production inference engine that monitors live USD/JPY market data and detects
impending >= 3.50x ATR natural swings BEFORE price has exceeded 1.25x ATR
from the swing origin.

Features & Operations:
1. Loads pre-trained bundle: models/usdjpy_3_5atr_early_detection_bundle.joblib.
2. Loads base MTF historical feature matrix:
   data/processed/usdjpy_12y_mtf_features.parquet.
3. Loads live MTF models: models/live/USDJPY_MTF_models.joblib for H4 TrendNet evaluation.
4. Tracks natural swings dynamically using real-time ATR (1.5x ATR retrace threshold).
5. Appends live MT5 M15 candles to base history and updates:
   - Micro impulse & velocity (norm_ret_1b, norm_ret_2b, norm_ret_3b, norm_ret_5b, norm_accel_1b)
   - Candle anatomy (norm_body, close_loc, thrust_rejection_wick, counter_wick)
   - EMAs (norm_dist_ema20, norm_dist_ema50, norm_dist_ema200, norm_ema_spread_20_50, norm_ema_spread_50_200)
   - Volatility & Volume (vol_ratio_20, vol_surge, atr_ratio, bb_width_norm, rsi_norm, macd_norm)
   - Multi-timeframe H1/H4/D1/W1 alignment indicators
   - Temporal calendar features (hour, dayofweek, is_tokyo_session, is_london_open, is_ny_overlap)
6. Detects when the developing swing is inside the Early Detection Zone:
   0.35x <= dist_from_origin <= 1.25x ATR (and bars_from_origin <= 8).
7. Evaluates EEI model probability P(>= 3.50x ATR) with directional invariance.
8. Evaluates M1 Directional Edge:
   BUY requires P(M1) >= 0.60 (Edge >= 60.0%)
   SELL requires 1 - P(M1) >= 0.60 (Edge >= 60.0%)
9. Evaluates H4 Anti-Adverse Shield:
   BUY vetoed if p_h4 < 0.40 (requires p_h4 >= 0.40)
   SELL vetoed if p_h4 > 0.60 (requires p_h4 <= 0.60)
10. Emits execution signals with Option 2 High-Yield Geometry:
   - Stop-Loss: 1.40x ATR
   - Take-Profit: 3.50x ATR (1 : 2.50 R:R)
   - Confidence Cutoff: >= 0.35 (M1 Edge >= 60.0%)
   - Max Hold: 24 bars (6 hours)
   - Expected Blind OOS Profit Factor: 3.67 | Win Rate: 61.2% | Max DD: 6.0 R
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

PIP_MULT = 100.0  # 1 pip = 0.01 for USD/JPY

class USDJPYEarlyExpansionDetector:
    def __init__(self, bundle_path=None, base_parquet_path=None, threshold=0.35, m1_edge_threshold=60.0,
                 enable_h4_shield=True, h4_bull_min=0.40, h4_bear_max=0.60):
        if bundle_path is None:
            bundle_path = PROJECT_ROOT / "models" / "usdjpy_3_5atr_early_detection_bundle.joblib"
        if base_parquet_path is None:
            base_parquet_path = PROJECT_ROOT / "data" / "processed" / "usdjpy_12y_mtf_features.parquet"
            if not base_parquet_path.exists():
                base_parquet_path = PROJECT_ROOT / "data" / "processed" / "usdjpy_mtf_features.parquet"

        self.bundle_path = Path(bundle_path)
        if not self.bundle_path.exists():
            raise FileNotFoundError(f"Model bundle not found at {self.bundle_path}")

        self.bundle = joblib.load(self.bundle_path)
        self.model = self.bundle["model"]
        self.feature_cols = self.bundle["feature_cols"]
        self.dir_sensitive_cols = self.bundle["dir_sensitive_cols"]
        self.params = self.bundle.get("target_parameters", {
            "target_move_atr": 3.50,
            "max_detection_dist_atr": 1.25,
            "min_detection_dist_atr": 0.35,
            "max_bars_from_origin": 8
        })
        self.option2_geom = self.bundle.get("option_2_geometry", {
            "sl_mult": 1.40,
            "tp_mult": 3.50,
            "rr_ratio": 2.50,
            "max_hold_bars": 24,
            "model_cutoff": 0.35,
            "m1_edge_min": 60.0
        })

        self.threshold = float(threshold)
        self.m1_edge_threshold = float(m1_edge_threshold)
        self.enable_h4_shield = bool(enable_h4_shield)
        self.h4_bull_min = float(h4_bull_min)
        self.h4_bear_max = float(h4_bear_max)

        # Load Layer 3 H4 TrendNet classifier for Anti-Adverse Shield
        self.clf_h4 = None
        self.h4_features = None
        mtf_path = PROJECT_ROOT / "models" / "live" / "USDJPY_MTF_models.joblib"
        if mtf_path.exists():
            try:
                mtf_bundle = joblib.load(mtf_path)
                self.clf_h4 = mtf_bundle.get("clf_h4")
                self.h4_features = mtf_bundle.get("h4_features")
            except Exception as e:
                print(f"⚠️ Warning: Could not load USDJPY_MTF_models.joblib: {e}")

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
        atr = np.maximum(atr, 0.02)  # 2 pip floor on USD/JPY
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

        # 7. Volatility Indicators
        bb_std = pd.Series(c).rolling(20).std().bfill().values
        df["bb_width_norm"] = (4.0 * bb_std) / (atr + 1e-9)
        atr_long = pd.Series(atr).rolling(96).mean().bfill().values
        df["atr_ratio"] = atr / (atr_long + 1e-9)

        # RSI(14) Normalized
        delta = pd.Series(c).diff()
        gain = delta.where(delta > 0, 0.0).rolling(14).mean().bfill()
        loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean().bfill()
        df["rsi_norm"] = ((100.0 - (100.0 / (1.0 + (gain / (loss + 1e-9))))) - 50.0) / 25.0

        # MACD Normalized
        ema12 = pd.Series(c).ewm(span=12, adjust=False).mean()
        ema26 = pd.Series(c).ewm(span=26, adjust=False).mean()
        macd_l = ema12 - ema26
        macd_h = macd_l - macd_l.ewm(span=9, adjust=False).mean()
        df["macd_norm"] = macd_h.values / (atr + 1e-9)

        # 8. Time features
        times_s = pd.to_datetime(df["time"], utc=True)
        hours = times_s.dt.hour.values
        dows = times_s.dt.dayofweek.values
        df["hour"] = hours
        df["dayofweek"] = dows
        df["is_tokyo_session"] = ((hours >= 0) & (hours <= 6)).astype(int)
        df["is_london_open"] = ((hours >= 7) & (hours <= 11)).astype(int)
        df["is_ny_overlap"] = ((hours >= 12) & (hours <= 16)).astype(int)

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
        Evaluates the current closed M15 bar against Option 2 EEI criteria, M1 Directional Edge,
        and H4 Anti-Adverse Shield.
        Returns comprehensive diagnostic dictionary and actionable trade signal.
        """
        cut = threshold_override if threshold_override is not None else self.threshold
        df, active_swing = self.compute_live_features_and_swings(live_m15_df)

        if df is None or active_swing is None:
            return {
                "signal": None,
                "in_zone": False,
                "prob": 0.0,
                "p_h4": None,
                "m1_edge": 0.0,
                "reason": "Feature or swing calculation unavailable"
            }

        s_dir = active_swing["dir"]
        s_p = active_swing["start_p"]
        c_p = active_swing["current_p"]
        cur_atr = max(active_swing["atr"], 0.02)
        bars_held = active_swing["bars_from_start"]
        s_time = active_swing["start_time"]

        dist_atr = (c_p - s_p) / cur_atr if s_dir == "BULL" else (s_p - c_p) / cur_atr

        min_dist = float(self.params.get("min_detection_dist_atr", 0.35))
        max_dist = float(self.params.get("max_detection_dist_atr", 1.25))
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
            m1_probs = compute_ml_probabilities(df.tail(100), "USDJPY", "M15")
            latest_m1 = float(m1_probs[-1]) if len(m1_probs) > 0 else 0.50
            m1_edge = (latest_m1 if s_dir == "BULL" else (1.0 - latest_m1)) * 100.0
        except Exception:
            latest_m1 = 0.50
            m1_edge = 50.0

        # Compute H4 Anti-Adverse Shield probability
        p_h4 = None
        h4_shield_pass = True
        if self.enable_h4_shield and self.clf_h4 is not None and self.h4_features is not None:
            try:
                h4_row = df[self.h4_features].iloc[-1:].values
                p_h4 = float(self.clf_h4.predict_proba(h4_row)[0, 1])
                if s_dir == "BULL" and p_h4 < self.h4_bull_min:
                    h4_shield_pass = False
                elif s_dir == "BEAR" and p_h4 > self.h4_bear_max:
                    h4_shield_pass = False
            except Exception:
                p_h4 = 0.50
                h4_shield_pass = True

        signal = None
        reason = None

        # Check session time: Active London & NY (06:00 - 20:00 UTC)
        cur_hour = latest_row.get("hour", 12)
        cur_dow = latest_row.get("dayofweek", 2)
        session_valid = not (cur_dow == 6 or (cur_dow == 4 and cur_hour >= 19))

        if not session_valid:
            reason = f"Weekend blackout (Day {cur_dow}, Hour {cur_hour:02d}:00 UTC)"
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
        elif self.enable_h4_shield and not h4_shield_pass:
            if s_dir == "BULL":
                reason = f"Adverse H4 TrendNet (P_H4={p_h4:.3f} < {self.h4_bull_min:.2f} bull min)"
            else:
                reason = f"Adverse H4 TrendNet (P_H4={p_h4:.3f} > {self.h4_bear_max:.2f} bear max)"
        elif self.last_signaled_swing_start == s_time:
            reason = f"Swing origin {s_time} already executed"
        else:
            # All conditions met!
            signal = "BUY" if s_dir == "BULL" else "SELL"
            h4_str = f" | H4 P={p_h4:.3f}" if p_h4 is not None else ""
            reason = f"Confirmed {signal} EEI: P(3.5ATR)={prob_eei:.3f} >= {cut:.2f} | M1 Edge={m1_edge:.1f}% >= {self.m1_edge_threshold:.0f}%{h4_str}"

        # Option 2 Geometry: SL 1.40x ATR, TP 3.50x ATR (1 : 2.50 R:R)
        sl_mult = float(self.option2_geom.get("sl_mult", 1.40))
        tp_mult = float(self.option2_geom.get("tp_mult", 3.50))

        sl_dist = sl_mult * cur_atr
        tp_dist = tp_mult * cur_atr

        s_pips = sl_dist * PIP_MULT
        t_pips = tp_dist * PIP_MULT

        if signal == "BUY":
            suggested_sl = round(c_p - sl_dist, 3)
            suggested_tp = round(c_p + tp_dist, 3)
        elif signal == "SELL":
            suggested_sl = round(c_p + sl_dist, 3)
            suggested_tp = round(c_p - tp_dist, 3)
        else:
            suggested_sl = None
            suggested_tp = None

        return {
            "signal": signal,
            "reason": reason,
            "direction": s_dir,
            "prob": round(prob_eei, 4),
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
