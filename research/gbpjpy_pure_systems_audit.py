"""
GBPJPY Pure Quantitative Systems Audit
Strict simulation compliance:
- NO breakeven moving (strictly follows GEMINI.md directive)
- Pessimistic intra-bar fills (if bar reaches both TP and SL, assume SL hit first)
- 2.0 pips broker spread on GBP/JPY
- Out-of-Sample verification on the most recent 180 days
"""

import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

PIP_MULT = 100.0
SPREAD_PIPS = 2.0

def load_data() -> pd.DataFrame:
    df_gj = pd.read_parquet("data/historical/GBPJPY_M15.parquet")
    df_gu = pd.read_parquet("data/historical/GBPUSD_M15.parquet")
    df_uj = pd.read_parquet("data/historical/USDJPY_M15.parquet")

    df_gj["time"] = pd.to_datetime(df_gj["time"])
    df_gu["time"] = pd.to_datetime(df_gu["time"])
    df_uj["time"] = pd.to_datetime(df_uj["time"])

    df_gj = df_gj.set_index("time").sort_index()
    df_gu = df_gu.set_index("time").sort_index()
    df_uj = df_uj.set_index("time").sort_index()

    common_idx = df_gj.index.intersection(df_gu.index).intersection(df_uj.index)
    df = df_gj.loc[common_idx].copy()
    df["gu_close"] = df_gu.loc[common_idx, "close"]
    df["uj_close"] = df_uj.loc[common_idx, "close"]

    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    tr = np.maximum(high[1:] - low[1:], np.maximum(np.abs(high[1:] - close[:-1]), np.abs(low[1:] - close[:-1])))
    atr_series = pd.Series(index=df.index[1:], data=tr).rolling(14).mean()
    df["atr_pips"] = atr_series * PIP_MULT
    df["atr_pips"] = df["atr_pips"].bfill()

    df["hour"] = df.index.hour
    df["minute"] = df.index.minute
    df["day_of_week"] = df.index.dayofweek
    df["date"] = df.index.date

    return df.reset_index()


def simulate_pure_trades(
    df: pd.DataFrame,
    signals: np.ndarray,
    sl_atr_mult: float,
    tp_atr_mult: float,
    max_hold_bars: int = 12,
    spread_pips: float = 2.0
) -> Dict[str, Any]:
    """Pessimistic fill simulator: if both hit in same bar, SL is executed."""
    n = len(df)
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr_pips"].values

    trades = []
    in_pos = False
    pos_dir = 0
    pos_entry = 0.0
    pos_sl = 0.0
    pos_tp = 0.0
    pos_bar = 0

    for i in range(1, n):
        if in_pos:
            bars_held = i - pos_bar
            bar_h = highs[i]
            bar_l = lows[i]
            bar_c = closes[i]

            exit_price = None
            exit_reason = None

            if pos_dir == 1: # LONG
                # Pessimistic: check SL first
                if bar_l <= pos_sl:
                    exit_price = pos_sl
                    exit_reason = "SL"
                elif bar_h >= pos_tp:
                    exit_price = pos_tp
                    exit_reason = "TP"
                elif bars_held >= max_hold_bars:
                    exit_price = bar_c
                    exit_reason = "TIME"
            else: # SHORT
                # Pessimistic: check SL first
                if bar_h >= pos_sl:
                    exit_price = pos_sl
                    exit_reason = "SL"
                elif bar_l <= pos_tp:
                    exit_price = pos_tp
                    exit_reason = "TP"
                elif bars_held >= max_hold_bars:
                    exit_price = bar_c
                    exit_reason = "TIME"

            if exit_price is not None:
                if pos_dir == 1:
                    raw_pips = (exit_price - pos_entry) * PIP_MULT
                else:
                    raw_pips = (pos_entry - exit_price) * PIP_MULT

                net_pips = raw_pips - spread_pips
                trades.append({
                    "entry_bar": pos_bar,
                    "exit_bar": i,
                    "direction": pos_dir,
                    "pips": net_pips,
                    "reason": exit_reason,
                    "bars_held": bars_held
                })
                in_pos = False
                continue

        if not in_pos and signals[i] != 0:
            pos_dir = signals[i]
            pos_entry = opens[i]
            pos_bar = i
            in_pos = True

            atr_val = atrs[i] / PIP_MULT
            sl_dist = atr_val * sl_atr_mult
            tp_dist = atr_val * tp_atr_mult

            if pos_dir == 1:
                pos_sl = pos_entry - sl_dist
                pos_tp = pos_entry + tp_dist
            else:
                pos_sl = pos_entry + sl_dist
                pos_tp = pos_entry - tp_dist

    if len(trades) == 0:
        return {"trades": 0, "win_rate": 0.0, "profit_factor": 0.0, "total_pips": 0.0, "max_dd_pips": 0.0, "score": 0.0}

    df_t = pd.DataFrame(trades)
    wins = df_t[df_t["pips"] > 0]
    losses = df_t[df_t["pips"] <= 0]

    win_rate = (len(wins) / len(df_t)) * 100.0
    gross_win = wins["pips"].sum() if len(wins) > 0 else 0.0
    gross_loss = abs(losses["pips"].sum()) if len(losses) > 0 else 0.0001
    profit_factor = gross_win / gross_loss
    total_pips = df_t["pips"].sum()

    cum_pips = df_t["pips"].cumsum()
    peak = cum_pips.cummax()
    dd = cum_pips - peak
    max_dd = abs(dd.min()) if len(dd) > 0 else 1.0

    score = (win_rate / 100.0) * np.log1p(min(profit_factor, 10.0)) * (total_pips / max(max_dd, 10.0))

    return {
        "trades": len(df_t),
        "win_rate": round(win_rate, 2),
        "profit_factor": round(profit_factor, 2),
        "total_pips": round(total_pips, 1),
        "max_dd_pips": round(max_dd, 1),
        "score": round(score, 2),
        "trades_df": df_t
    }


# ==============================================================================
# SYSTEM 1: LONDON OPEN RANGE BREAKOUT (ORB)
# ==============================================================================
def generate_london_breakout_signals(
    df: pd.DataFrame,
    min_range_pips: float = 25.0,
    max_range_pips: float = 85.0,
    buffer_pips: float = 3.0
) -> np.ndarray:
    n = len(df)
    signals = np.zeros(n, dtype=int)
    dates = df["date"].values
    hours = df["hour"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    
    current_date = None
    tokyo_high = -1.0
    tokyo_low = 1e9
    traded_today = False
    
    for i in range(n):
        d = dates[i]
        h = hours[i]
        if d != current_date:
            current_date = d
            tokyo_high = -1.0
            tokyo_low = 1e9
            traded_today = False
            
        if h < 7:
            if highs[i] > tokyo_high: tokyo_high = highs[i]
            if lows[i] < tokyo_low: tokyo_low = lows[i]
        elif 7 <= h <= 10 and not traded_today:
            tokyo_range = (tokyo_high - tokyo_low) * PIP_MULT
            if min_range_pips <= tokyo_range <= max_range_pips:
                buf = buffer_pips / PIP_MULT
                if closes[i] > tokyo_high + buf:
                    signals[i] = 1
                    traded_today = True
                elif closes[i] < tokyo_low - buf:
                    signals[i] = -1
                    traded_today = True
    return signals


# ==============================================================================
# SYSTEM 2: DUAL-CROSS CONCORDANCE & PULLBACK ENGINE
# ==============================================================================
def generate_concordance_pullback_signals(
    df: pd.DataFrame,
    lookback_bars: int = 4,
    rsi_period: int = 9,
    rsi_oversold: float = 40.0,
    rsi_overbought: float = 60.0
) -> np.ndarray:
    n = len(df)
    signals = np.zeros(n, dtype=int)
    close_gj = df["close"].values
    close_gu = df["gu_close"].values
    close_uj = df["uj_close"].values
    
    ema21 = pd.Series(close_gj).ewm(span=21, adjust=False).mean().values
    ema55 = pd.Series(close_gj).ewm(span=55, adjust=False).mean().values
    
    delta = pd.Series(close_gj).diff()
    gain = delta.clip(lower=0).rolling(rsi_period).mean()
    loss = (-delta.clip(upper=0)).rolling(rsi_period).mean()
    rs = gain / (loss + 1e-9)
    rsi = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0).values
    
    gu_ret = pd.Series(close_gu).pct_change(lookback_bars).fillna(0.0).values
    uj_ret = pd.Series(close_uj).pct_change(lookback_bars).fillna(0.0).values
    hours = df["hour"].values
    
    for i in range(55, n):
        if not (6 <= hours[i] <= 18):
            continue
        bull_concordance = (gu_ret[i] > 0.0005) and (uj_ret[i] > 0.0005)
        bear_concordance = (gu_ret[i] < -0.0005) and (uj_ret[i] < -0.0005)
        
        if bull_concordance and (ema21[i] > ema55[i]):
            if rsi[i] <= rsi_oversold:
                signals[i] = 1
        elif bear_concordance and (ema21[i] < ema55[i]):
            if rsi[i] >= rsi_overbought:
                signals[i] = -1
    return signals


# ==============================================================================
# SYSTEM 3: ASYMMETRIC SESSION ENGINE (TOKYO FADE + LONDON TREND)
# ==============================================================================
def generate_asymmetric_session_signals(
    df: pd.DataFrame,
    bb_window: int = 20,
    bb_std: float = 2.2,
    donchian_window: int = 16
) -> np.ndarray:
    n = len(df)
    signals = np.zeros(n, dtype=int)
    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    hours = df["hour"].values
    
    rolling_mean = pd.Series(close).rolling(bb_window).mean().values
    rolling_std = pd.Series(close).rolling(bb_window).std().values
    bb_upper = rolling_mean + (bb_std * rolling_std)
    bb_lower = rolling_mean - (bb_std * rolling_std)
    
    donch_high = pd.Series(high).shift(1).rolling(donchian_window).max().values
    donch_low = pd.Series(low).shift(1).rolling(donchian_window).min().values
    
    delta = pd.Series(close).diff()
    gain = delta.clip(lower=0).rolling(7).mean()
    loss = (-delta.clip(upper=0)).rolling(7).mean()
    rs = gain / (loss + 1e-9)
    rsi7 = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0).values
    
    for i in range(max(bb_window, donchian_window), n):
        h = hours[i]
        if 1 <= h <= 6:
            if close[i] < bb_lower[i] and rsi7[i] < 28.0:
                signals[i] = 1
            elif close[i] > bb_upper[i] and rsi7[i] > 72.0:
                signals[i] = -1
        elif 7 <= h <= 16:
            if close[i] > donch_high[i]:
                signals[i] = 1
            elif close[i] < donch_low[i]:
                signals[i] = -1
    return signals


# ==============================================================================
# SYSTEM 4: HIGH-WINRATE LIGHTGBM MICROSTRUCTURE & ROUND-LEVEL ENGINE
# ==============================================================================
def train_and_predict_microstructure_lgbm(
    df: pd.DataFrame,
    is_mask: np.ndarray,
    oos_mask: np.ndarray,
    target_tp_mult: float = 1.2,
    target_sl_mult: float = 1.2,
    prob_threshold: float = 0.55
) -> np.ndarray:
    feat_df = pd.DataFrame(index=df.index)
    close = df["close"].values
    open_p = df["open"].values
    high = df["high"].values
    low = df["low"].values
    atr = df["atr_pips"].values
    
    candle_range = np.maximum(high - low, 1e-5)
    feat_df["body_ratio"] = np.abs(close - open_p) / candle_range
    feat_df["upper_wick"] = (high - np.maximum(open_p, close)) / candle_range
    feat_df["lower_wick"] = (np.minimum(open_p, close) - low) / candle_range
    feat_df["direction_sign"] = np.sign(close - open_p)
    
    dist_round_50 = np.abs((close * 100) % 50.0 - 25.0) / 25.0
    feat_df["dist_round_50"] = dist_round_50
    dist_round_100 = np.abs((close * 100) % 100.0 - 50.0) / 50.0
    feat_df["dist_round_100"] = dist_round_100
    
    gu = df["gu_close"].values
    uj = df["uj_close"].values
    feat_df["synth_mom_1b"] = (pd.Series(gu).pct_change(1) + pd.Series(uj).pct_change(1)).fillna(0).values
    feat_df["synth_mom_4b"] = (pd.Series(gu).pct_change(4) + pd.Series(uj).pct_change(4)).fillna(0).values
    feat_df["synth_mom_16b"] = (pd.Series(gu).pct_change(16) + pd.Series(uj).pct_change(16)).fillna(0).values
    
    feat_df["atr_ratio"] = atr / pd.Series(atr).rolling(96).mean().bfill().values
    
    h = df["hour"].values
    feat_df["is_tokyo"] = ((h >= 0) & (h < 7)).astype(int)
    feat_df["is_london"] = ((h >= 7) & (h < 12)).astype(int)
    feat_df["is_overlap"] = ((h >= 12) & (h < 16)).astype(int)
    feat_df["is_ny_late"] = ((h >= 16) & (h < 22)).astype(int)
    feat_df["day_of_week"] = df["day_of_week"].values
    
    ema21 = pd.Series(close).ewm(span=21).mean().values
    ema55 = pd.Series(close).ewm(span=55).mean().values
    feat_df["ema_diff_pips"] = (ema21 - ema55) * PIP_MULT
    
    labels_buy = np.zeros(len(df), dtype=int)
    labels_sell = np.zeros(len(df), dtype=int)
    horizon = 12
    for i in range(len(df) - horizon):
        entry = close[i]
        c_atr = atr[i] / PIP_MULT
        tp_long = entry + (c_atr * target_tp_mult)
        sl_long = entry - (c_atr * target_sl_mult)
        tp_short = entry - (c_atr * target_tp_mult)
        sl_short = entry + (c_atr * target_sl_mult)
        
        fut_highs = high[i+1 : i+1+horizon]
        fut_lows = low[i+1 : i+1+horizon]
        
        hit_tp_long = np.where(fut_highs >= tp_long)[0]
        hit_sl_long = np.where(fut_lows <= sl_long)[0]
        first_tp_long = hit_tp_long[0] if len(hit_tp_long) > 0 else 999
        first_sl_long = hit_sl_long[0] if len(hit_sl_long) > 0 else 999
        if first_tp_long < first_sl_long:
            labels_buy[i] = 1
            
        hit_tp_short = np.where(fut_lows <= tp_short)[0]
        hit_sl_short = np.where(fut_highs >= sl_short)[0]
        first_tp_short = hit_tp_short[0] if len(hit_tp_short) > 0 else 999
        first_sl_short = hit_sl_short[0] if len(hit_sl_short) > 0 else 999
        if first_tp_short < first_sl_short:
            labels_sell[i] = 1

    feature_cols = list(feat_df.columns)
    X_is = feat_df[is_mask][feature_cols]
    y_buy_is = labels_buy[is_mask]
    y_sell_is = labels_sell[is_mask]
    X_all = feat_df[feature_cols]
    
    clf_buy = lgb.LGBMClassifier(
        n_estimators=80, max_depth=4, num_leaves=14, learning_rate=0.04,
        subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1
    )
    clf_buy.fit(X_is, y_buy_is)
    
    clf_sell = lgb.LGBMClassifier(
        n_estimators=80, max_depth=4, num_leaves=14, learning_rate=0.04,
        subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1
    )
    clf_sell.fit(X_is, y_sell_is)
    
    prob_buy = clf_buy.predict_proba(X_all)[:, 1]
    prob_sell = clf_sell.predict_proba(X_all)[:, 1]
    
    signals = np.zeros(len(df), dtype=int)
    for i in range(len(df)):
        if 3 <= df["hour"].iloc[i] <= 19:
            if prob_buy[i] >= prob_threshold and prob_buy[i] > prob_sell[i]:
                signals[i] = 1
            elif prob_sell[i] >= prob_threshold and prob_sell[i] > prob_buy[i]:
                signals[i] = -1
                
    return signals


def run_pure_experiment():
    df = load_data()
    max_time = df["time"].max()
    oos_start = max_time - pd.Timedelta(days=180)
    is_start = max_time - pd.Timedelta(days=540)
    
    is_mask = (df["time"] >= is_start) & (df["time"] < oos_start)
    oos_mask = (df["time"] >= oos_start)
    
    df_is = df[is_mask].reset_index(drop=True)
    df_oos = df[oos_mask].reset_index(drop=True)
    
    print("\n" + "="*80)
    print(f"🔬 GBP/JPY PURE SYSTEMS AUDIT (NO BREAKEVEN | PESSIMISTIC FILLS)")
    print(f"In-Sample:  {is_start.strftime('%Y-%m-%d')} to {oos_start.strftime('%Y-%m-%d')} ({is_mask.sum():,} bars)")
    print(f"Out-Sample: {oos_start.strftime('%Y-%m-%d')} to {max_time.strftime('%Y-%m-%d')} ({oos_mask.sum():,} bars)")
    print("="*80 + "\n")
    
    results = []
    
    # 1. London Breakout (ORB)
    print("Testing London Breakout (ORB)...")
    for min_r, max_r in [(20.0, 70.0), (25.0, 80.0), (30.0, 90.0)]:
        for buf in [0.0, 3.0, 5.0]:
            sig_full = generate_london_breakout_signals(df, min_range_pips=min_r, max_range_pips=max_r, buffer_pips=buf)
            sig_is = sig_full[is_mask]
            sig_oos = sig_full[oos_mask]
            
            for sl_m, tp_m in [(1.0, 1.2), (1.2, 1.5), (1.5, 1.5), (1.5, 2.0), (1.8, 2.2)]:
                res_is = simulate_pure_trades(df_is, sig_is, sl_m, tp_m, max_hold_bars=12)
                if res_is["trades"] < 25 or res_is["profit_factor"] < 1.0: continue
                res_oos = simulate_pure_trades(df_oos, sig_oos, sl_m, tp_m, max_hold_bars=12)
                if res_oos["trades"] < 15: continue
                
                results.append({
                    "paradigm": "London Breakout (ORB)",
                    "config": f"R:{min_r}-{max_r}p|Buf:{buf}p|SL:{sl_m}|TP:{tp_m}",
                    "is_trades": res_is["trades"],
                    "is_win_rate": res_is["win_rate"],
                    "is_pf": res_is["profit_factor"],
                    "is_pips": res_is["total_pips"],
                    "oos_trades": res_oos["trades"],
                    "oos_win_rate": res_oos["win_rate"],
                    "oos_pf": res_oos["profit_factor"],
                    "oos_pips": res_oos["total_pips"],
                    "oos_max_dd": res_oos["max_dd_pips"],
                    "balance_score": round(res_oos["win_rate"] * np.log1p(min(res_oos["profit_factor"], 10.0)) * (res_oos["total_pips"] / max(res_oos["max_dd_pips"], 10.0)), 1)
                })

    # 2. Dual-Cross Concordance
    print("Testing Dual-Cross Concordance...")
    for lookback in [2, 4, 8]:
        for rsi_os, rsi_ob in [(40.0, 60.0), (45.0, 55.0)]:
            sig_full = generate_concordance_pullback_signals(df, lookback_bars=lookback, rsi_oversold=rsi_os, rsi_overbought=rsi_ob)
            sig_is = sig_full[is_mask]
            sig_oos = sig_full[oos_mask]
            
            for sl_m, tp_m in [(1.0, 1.2), (1.2, 1.5), (1.5, 1.5), (1.5, 2.0)]:
                res_is = simulate_pure_trades(df_is, sig_is, sl_m, tp_m, max_hold_bars=12)
                if res_is["trades"] < 30 or res_is["profit_factor"] < 1.0: continue
                res_oos = simulate_pure_trades(df_oos, sig_oos, sl_m, tp_m, max_hold_bars=12)
                if res_oos["trades"] < 15: continue
                
                results.append({
                    "paradigm": "Dual-Cross Concordance",
                    "config": f"Lookback:{lookback}b|RSI:{rsi_os}-{rsi_ob}|SL:{sl_m}|TP:{tp_m}",
                    "is_trades": res_is["trades"],
                    "is_win_rate": res_is["win_rate"],
                    "is_pf": res_is["profit_factor"],
                    "is_pips": res_is["total_pips"],
                    "oos_trades": res_oos["trades"],
                    "oos_win_rate": res_oos["win_rate"],
                    "oos_pf": res_oos["profit_factor"],
                    "oos_pips": res_oos["total_pips"],
                    "oos_max_dd": res_oos["max_dd_pips"],
                    "balance_score": round(res_oos["win_rate"] * np.log1p(min(res_oos["profit_factor"], 10.0)) * (res_oos["total_pips"] / max(res_oos["max_dd_pips"], 10.0)), 1)
                })

    # 3. Asymmetric Session Engine
    print("Testing Asymmetric Dual-Session...")
    for bb_s in [2.0, 2.2, 2.5]:
        for donch in [12, 16, 20]:
            sig_full = generate_asymmetric_session_signals(df, bb_std=bb_s, donchian_window=donch)
            sig_is = sig_full[is_mask]
            sig_oos = sig_full[oos_mask]
            
            for sl_m, tp_m in [(1.0, 1.2), (1.2, 1.5), (1.5, 1.5), (1.5, 2.0)]:
                res_is = simulate_pure_trades(df_is, sig_is, sl_m, tp_m, max_hold_bars=10)
                if res_is["trades"] < 40 or res_is["profit_factor"] < 1.0: continue
                res_oos = simulate_pure_trades(df_oos, sig_oos, sl_m, tp_m, max_hold_bars=10)
                if res_oos["trades"] < 20: continue
                
                results.append({
                    "paradigm": "Asymmetric Dual-Session",
                    "config": f"BB_Std:{bb_s}|Donch:{donch}|SL:{sl_m}|TP:{tp_m}",
                    "is_trades": res_is["trades"],
                    "is_win_rate": res_is["win_rate"],
                    "is_pf": res_is["profit_factor"],
                    "is_pips": res_is["total_pips"],
                    "oos_trades": res_oos["trades"],
                    "oos_win_rate": res_oos["win_rate"],
                    "oos_pf": res_oos["profit_factor"],
                    "oos_pips": res_oos["total_pips"],
                    "oos_max_dd": res_oos["max_dd_pips"],
                    "balance_score": round(res_oos["win_rate"] * np.log1p(min(res_oos["profit_factor"], 10.0)) * (res_oos["total_pips"] / max(res_oos["max_dd_pips"], 10.0)), 1)
                })

    # 4. Microstructure LightGBM
    print("Testing Microstructure LightGBM Classifier...")
    for target_tp, target_sl in [(1.2, 1.2), (1.5, 1.2), (1.0, 1.0)]:
        for p_thresh in [0.52, 0.54, 0.56, 0.58, 0.60]:
            sig_full = train_and_predict_microstructure_lgbm(
                df, is_mask, oos_mask, target_tp_mult=target_tp, target_sl_mult=target_sl, prob_threshold=p_thresh
            )
            sig_is = sig_full[is_mask]
            sig_oos = sig_full[oos_mask]
            
            for sl_m, tp_m in [(target_sl, target_tp), (1.2, 1.5)]:
                res_is = simulate_pure_trades(df_is, sig_is, sl_m, tp_m, max_hold_bars=12)
                if res_is["trades"] < 30 or res_is["profit_factor"] < 1.0: continue
                res_oos = simulate_pure_trades(df_oos, sig_oos, sl_m, tp_m, max_hold_bars=12)
                if res_oos["trades"] < 20: continue
                
                results.append({
                    "paradigm": "Microstructure LightGBM",
                    "config": f"TgtTP:{target_tp}|TgtSL:{target_sl}|P_Thresh:{p_thresh}|SL:{sl_m}|TP:{tp_m}",
                    "is_trades": res_is["trades"],
                    "is_win_rate": res_is["win_rate"],
                    "is_pf": res_is["profit_factor"],
                    "is_pips": res_is["total_pips"],
                    "oos_trades": res_oos["trades"],
                    "oos_win_rate": res_oos["win_rate"],
                    "oos_pf": res_oos["profit_factor"],
                    "oos_pips": res_oos["total_pips"],
                    "oos_max_dd": res_oos["max_dd_pips"],
                    "balance_score": round(res_oos["win_rate"] * np.log1p(min(res_oos["profit_factor"], 10.0)) * (res_oos["total_pips"] / max(res_oos["max_dd_pips"], 10.0)), 1)
                })

    res_df = pd.DataFrame(results)
    if len(res_df) == 0:
        print("No configurations passed the filters.")
        return
        
    res_df = res_df[(res_df["oos_trades"] >= 20) & (res_df["oos_pf"] > 1.05)]
    res_df = res_df.sort_values(by="balance_score", ascending=False).reset_index(drop=True)
    
    print("\n" + "="*110)
    print("🏆 GBP/JPY PURE SYSTEMS LEADERBOARD (STRICT PESSIMISTIC FILLS & NO BE)")
    print("="*110)
    print(f"{'Paradigm':<26} | {'IS Win%':<8} | {'IS PF':<6} | {'OOS Win%':<9} | {'OOS PF':<7} | {'OOS Pips':<9} | {'OOS DD':<8} | {'Score':<8}")
    print("-"*110)
    
    for i in range(min(25, len(res_df))):
        row = res_df.iloc[i]
        print(f"{row['paradigm']:<26} | {row['is_win_rate']:>7.1f}% | {row['is_pf']:>6.2f} | {row['oos_win_rate']:>8.1f}% | {row['oos_pf']:>7.2f} | {row['oos_pips']:>8.1f}p | {row['oos_max_dd']:>7.1f}p | {row['balance_score']:>8.1f}")
        print(f"   └─ Config: {row['config']} (IS Trades: {row['is_trades']} | OOS Trades: {row['oos_trades']})")
        
    print("="*110 + "\n")
    
    out_path = Path("data/cache/gbpjpy_pure_systems_leaderboard.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    res_df.head(30).to_json(str(out_path), orient="records", indent=2)
    print(f"Leaderboard saved to: {out_path}")

if __name__ == "__main__":
    run_pure_experiment()
